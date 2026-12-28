//! The entries of `quad_demod` and `fm_mod`.

use std::hint::black_box;

use cref_sys::{GrFrequencyModulatorFc, GrQuadratureDemodCf, cmsis_dsp};
use sdrk_core::Reference;
use sdrk_kernels::kernels::demod::{QuadDemod, QuadDemodState};
use sdrk_kernels::kernels::modulate::{FmMod, FmModState};
use sdrk_kernels::{C32, CQ15, ComplexSample, Q15, Rate, Scalar, Sdrk};

use super::{
    Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32, c32_floats, c32_floats_mut, c32_pairs,
    c32_pairs_ref, c32s, cmsis_osc_q15, cq15_pairs_mut, cq15s, describe_cmsis, describe_kfr_ops,
    describe_sleef, describe_volk_generic, f32s, q15_raw, quad_sleef_kfr, snr_db,
};

/// `quad_demod` `C32`. Two entries on the same input: `quad_demod` (our kernel against VOLK) and
/// `quad_demod_scalar` (our scalar against the scalar loop of GNU Radio's
/// `quadrature_demod_cf`, CMSIS-DSP's generic C as information).
pub(crate) struct QuadK {
    /// One sample more than the output: VOLK conjugate-multiplies `input[i + 1]` by `input[i]`.
    input: Aligned<C32>,
    tmp: Aligned<C32>,
    /// The conjugates of CMSIS-DSP's chain.
    conj: Aligned<C32>,
    out: Aligned<f32>,
    /// The entry: `quad_demod_scalar`.
    scalar_entry: bool,
}

/// The gain of the `quad_demod` measurements.
const QUAD_GAIN: f32 = 1.0;

/// CMSIS-DSP's chain for `quad_demod` `C32`: `arm_cmplx_conj_f32` of the previous samples,
/// `arm_cmplx_mult_cmplx_f32` with the new ones, `arm_atan2_f32` of every product and
/// `arm_scale_f32` with the gain (in place), the raw functions without the length checks of
/// the wrappers. `input` holds the previous sample and then the `out.len()` new ones.
fn cmsis_quad_demod_c32(input: &[C32], conj: &mut [C32], prod: &mut [C32], out: &mut [f32]) {
    let n = out.len();
    assert!(input.len() == n + 1 && conj.len() == n && prod.len() == n);
    let len = u32::try_from(n).expect("block");
    // SAFETY: every buffer holds `n` samples (the input `n + 1`); the scale runs in place,
    // which CMSIS-DSP allows.
    unsafe {
        cmsis_dsp::ffi::arm_cmplx_conj_f32(input.as_ptr().cast(), conj.as_mut_ptr().cast(), len);
        cmsis_dsp::ffi::arm_cmplx_mult_cmplx_f32(
            input.as_ptr().add(1).cast(),
            conj.as_ptr().cast(),
            prod.as_mut_ptr().cast(),
            len,
        );
        cmsis_dsp::ffi::sdrk_cmsis_atan2_f32_n(prod.as_ptr().cast(), out.as_mut_ptr(), len);
        cmsis_dsp::ffi::arm_scale_f32(out.as_ptr(), QUAD_GAIN, out.as_mut_ptr(), len);
    }
}

impl QuadK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, scalar_entry: bool) -> Self {
        // A frequency-modulated carrier, so that the arguments cover the whole range.
        let mut phase = 0.0f64;
        let mut input = Aligned::<C32>::skewed(layout.n + 1, layout.skew_before(8, 1));
        for s in input.iter_mut() {
            phase += 0.6 * f64::from(rng.unit());
            *s = C32::new((0.8 * phase.cos()) as f32, (0.8 * phase.sin()) as f32);
        }
        QuadK {
            input,
            tmp: Aligned::skewed(layout.n, layout.skew(8)),
            conj: Aligned::skewed(layout.n, layout.skew(8)),
            out: Aligned::skewed(layout.n, layout.skew(4)),
            scalar_entry,
        }
    }
}

#[inline(never)]
fn quad_demod<B: QuadDemod<C32>>(
    backend: &B,
    state: &mut QuadDemodState<C32>,
    input: &[C32],
    out: &mut [f32],
) {
    let _ = black_box(backend.quad_demod(state, black_box(input), out, QUAD_GAIN));
}

impl Kernel for QuadK {
    fn run(&mut self, which: Impl, k: usize) {
        let n = self.out.len();
        let mut state = QuadDemodState::<C32>::new();
        let mut gr = GrQuadratureDemodCf::new(QUAD_GAIN);
        for _ in 0..k {
            match which {
                Impl::Ours => quad_demod(&Sdrk, &mut state, &self.input[1..], &mut self.out),
                Impl::Scalar => {
                    quad_demod(&Scalar, &mut state, &self.input[1..], &mut self.out);
                }
                // SAFETY: all buffers hold `n` samples (the input one more).
                Impl::Volk => unsafe {
                    volk_sys::volk_32fc_x2_multiply_conjugate_32fc(
                        self.tmp.as_mut_ptr().cast(),
                        self.input.as_ptr().add(1).cast(),
                        self.input.as_ptr().cast(),
                        n as u32,
                    );
                    volk_sys::volk_32fc_s32f_atan2_32f(
                        self.out.as_mut_ptr(),
                        self.tmp.as_ptr().cast(),
                        1.0,
                        n as u32,
                    );
                },
                Impl::GnuRadio => gr
                    .as_mut()
                    .expect("gnuradio")
                    .work(c32_pairs_ref(&self.input), &mut self.out),
                Impl::Cmsis => {
                    cmsis_quad_demod_c32(&self.input, &mut self.conj, &mut self.tmp, &mut self.out);
                }
                // KFR's `carg(a cconj(b)) * gain` of the level.
                Impl::Kfr => cref_sys::kfr_ops::quad_demod(
                    c32_floats(&self.input[1..]),
                    c32_floats(&self.input[..n]),
                    &mut self.out,
                    QUAD_GAIN,
                ),
                // The conjugate product of a SIMD library of the level (KFR's at `sse2`, where
                // VOLK's is `generic`; VOLK's dispatch elsewhere), then SLEEF's `atan2f` of the
                // level.
                Impl::Sleef => {
                    if quad_sleef_kfr() {
                        cref_sys::kfr_ops::multiply_conjugate(
                            c32_floats(&self.input[1..]),
                            c32_floats(&self.input[..n]),
                            c32_floats_mut(&mut self.tmp),
                        );
                    } else {
                        // SAFETY: all buffers hold `n` samples (the input one more).
                        unsafe {
                            volk_sys::volk_32fc_x2_multiply_conjugate_32fc(
                                self.tmp.as_mut_ptr().cast(),
                                self.input.as_ptr().add(1).cast(),
                                self.input.as_ptr().cast(),
                                n as u32,
                            );
                        }
                    }
                    cref_sys::sleef::atan2_32fc(c32_floats(&self.tmp), &mut self.out, QUAD_GAIN);
                }
                // VOLK's `generic` conjugate product and `atan2f` of libm, compiled for the
                // level.
                Impl::VolkGeneric => {
                    cref_sys::volk_generic::multiply_conjugate(
                        c32_pairs_ref(&self.input[1..]),
                        c32_pairs_ref(&self.input[..n]),
                        c32_pairs(&mut self.tmp),
                    );
                    cref_sys::volk_generic::atan2(
                        c32_pairs_ref(&self.tmp),
                        1.0 / QUAD_GAIN,
                        &mut self.out,
                    );
                }
                other => unreachable!("quad_demod has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let n = self.out.len();
        // The first output has no predecessor in the kernel's state, so it is left out.
        let want: Vec<f64> = (0..n)
            .map(|i| {
                let (a, b) = (self.input[i + 1], self.input[i]);
                let re = f64::from(a.re) * f64::from(b.re) + f64::from(a.im) * f64::from(b.im);
                let im = f64::from(a.im) * f64::from(b.re) - f64::from(a.re) * f64::from(b.im);
                im.atan2(re)
            })
            .collect();
        snr_db(&want[1..], &f32s(&self.out)[1..])
    }

    fn supports(&self, which: Impl) -> bool {
        match (self.scalar_entry, which) {
            (false, Impl::Ours) | (_, Impl::Scalar) => true,
            (false, Impl::Volk) => volk_sys::AVAILABLE,
            (false, Impl::Kfr) => cref_sys::kfr_ops::AVAILABLE,
            (false, Impl::Sleef) => {
                cref_sys::sleef::AVAILABLE
                    && (if quad_sleef_kfr() {
                        cref_sys::kfr_ops::AVAILABLE
                    } else {
                        volk_sys::AVAILABLE
                    })
            }
            (true, Impl::GnuRadio) => GrQuadratureDemodCf::new(QUAD_GAIN).is_some(),
            (true, Impl::Cmsis) => cmsis_dsp::AVAILABLE,
            (true, Impl::VolkGeneric) => cref_sys::volk_generic::AVAILABLE,
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_ops("carg(a * cconj(b)) * gain"),
            Impl::Sleef if quad_sleef_kfr() => describe_sleef(
                "atan2f_u10 of the conjugate product of KFR 7.2.0 (a * cconj(b), benches/refs/kfr-ops.cpp), * gain",
            ),
            Impl::Sleef => describe_sleef(
                "atan2f_u10 of the conjugate product of VOLK's dispatch (volk_32fc_x2_multiply_conjugate_32fc), * gain",
            ),
            Impl::VolkGeneric => describe_volk_generic(
                "volk_32fc_x2_multiply_conjugate_32fc_generic + volk_32fc_s32f_atan2_32f_generic (atan2f of libm)",
            ),
            Impl::Volk => "volk_32fc_x2_multiply_conjugate_32fc + volk_32fc_s32f_atan2_32f",
            Impl::GnuRadio => {
                "GNU Radio quadrature_demod_cf (gr-analog, fast_atan2f, generic compiler flags)"
            }
            Impl::Cmsis => {
                "CMSIS-DSP arm_cmplx_conj_f32 + arm_cmplx_mult_cmplx_f32 + arm_atan2_f32 + arm_scale_f32 (generic C)"
            }
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if self.scalar_entry {
            return &[];
        }
        &[
            "volk_32fc_x2_multiply_conjugate_32fc",
            "volk_32fc_s32f_atan2_32f",
        ]
    }
}

/// `quad_demod` of CQ15 samples into Q15. The input is the carrier of [`QuadK`] at the same
/// amplitude, quantised to Q15; the gain is 1, so the output is the argument divided by pi. Two
/// entries: `quad_demod_cq15` (our kernel; no established SIMD library has it, so our scalar
/// is the comparison, as information) and `quad_demod_cq15_scalar` (our scalar against
/// CMSIS-DSP's generic C).
pub(crate) struct QuadQ15K {
    input: Aligned<CQ15>,
    out: Aligned<Q15>,
    /// The conjugated previous samples and the products of CMSIS-DSP's chain.
    conj: Aligned<CQ15>,
    prod: Aligned<CQ15>,
    /// The entry: `quad_demod_cq15_scalar`.
    scalar_entry: bool,
}

/// CMSIS-DSP's chain for `quad_demod` `CQ15` with the gain `Q15::MAX` of the measurement: the
/// conjugates of the previous samples (`arm_cmplx_conj_q15` with its saturating negation, not
/// in the build, so a plain loop here; the sample before the first is zero, as in the state of
/// a new kernel), `arm_cmplx_mult_cmplx_q15` (Q3.13), `arm_atan2_q15` (Q2.13 radians) and
/// `arm_scale_q15` in place with `4 / pi` times the gain (`20860 * 2^-15`, shift 1) into the
/// unit of the kernel (phase / pi in Q15).
fn cmsis_quad_demod_cq15(input: &[CQ15], conj: &mut [CQ15], prod: &mut [CQ15], out: &mut [Q15]) {
    let n = out.len();
    assert!(input.len() == n && conj.len() == n && prod.len() == n && n > 0);
    conj[0] = CQ15::default();
    for (c, x) in conj[1..].iter_mut().zip(input) {
        *c = CQ15::new(x.re, Q15(x.im.0.saturating_neg()));
    }
    let len = u32::try_from(n).expect("block");
    // SAFETY: every buffer holds `n` samples; the scale runs in place, which CMSIS-DSP allows.
    unsafe {
        cmsis_dsp::ffi::arm_cmplx_mult_cmplx_q15(
            input.as_ptr().cast(),
            conj.as_ptr().cast(),
            prod.as_mut_ptr().cast(),
            len,
        );
        cmsis_dsp::ffi::sdrk_cmsis_atan2_q15_n(prod.as_ptr().cast(), out.as_mut_ptr().cast(), len);
        cmsis_dsp::ffi::arm_scale_q15(out.as_ptr().cast(), 20860, 1, out.as_mut_ptr().cast(), len);
    }
}

impl QuadQ15K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, scalar_entry: bool) -> Self {
        let mut phase = 0.0f64;
        let mut input = Aligned::<CQ15>::skewed(layout.n, layout.skew(4));
        for s in input.iter_mut() {
            phase += 0.6 * f64::from(rng.unit());
            let q = |v: f64| Q15((0.8 * 32768.0 * v).round() as i16);
            *s = CQ15::new(q(phase.cos()), q(phase.sin()));
        }
        QuadQ15K {
            input,
            out: Aligned::skewed(layout.n, layout.skew(2)),
            conj: Aligned::skewed(layout.n, layout.skew(4)),
            prod: Aligned::skewed(layout.n, layout.skew(4)),
            scalar_entry,
        }
    }
}

#[inline(never)]
fn quad_demod_q15<B: QuadDemod<CQ15>>(
    backend: &B,
    state: &mut QuadDemodState<CQ15>,
    input: &[CQ15],
    out: &mut [Q15],
) {
    let _ = black_box(backend.quad_demod(state, black_box(input), out, Q15::MAX));
}

impl Kernel for QuadQ15K {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = QuadDemodState::<CQ15>::new();
        for _ in 0..k {
            match which {
                Impl::Ours => quad_demod_q15(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => {
                    quad_demod_q15(&Scalar, &mut state, &self.input, &mut self.out);
                }
                Impl::Cmsis => cmsis_quad_demod_cq15(
                    &self.input,
                    &mut self.conj,
                    &mut self.prod,
                    &mut self.out,
                ),
                other => unreachable!("quad_demod_cq15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        // The argument of `x[i] conj(x[i - 1])` divided by pi, in Q15 units of the output (gain
        // `Q15::MAX`, 1 - 2^-15); the first output has no predecessor in the state.
        let gain = f64::from(Q15::MAX.0) / 32768.0;
        let want: Vec<f64> = self
            .input
            .windows(2)
            .map(|w| {
                let (b, a) = (w[0], w[1]);
                let (ar, ai) = (f64::from(a.re.0), f64::from(a.im.0));
                let (br, bi) = (f64::from(b.re.0), f64::from(b.im.0));
                let arg = (ai * br - ar * bi).atan2(ar * br + ai * bi);
                arg / std::f64::consts::PI * 32768.0 * gain
            })
            .collect();
        let got: Vec<f64> = self.out[1..].iter().map(|q| f64::from(q.0)).collect();
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        match (self.scalar_entry, which) {
            (false, Impl::Ours) | (_, Impl::Scalar) => true,
            (true, Impl::Cmsis) => cmsis_dsp::AVAILABLE,
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Cmsis => {
                "CMSIS-DSP arm_cmplx_mult_cmplx_q15 + arm_atan2_q15 + arm_scale_q15 (generic C), conjugate in a plain loop"
            }
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// `fm_mod` (`C32`): no SIMD library has an FM modulator, so the SIMD entry is information
/// against GNU Radio's scalar `frequency_modulator_fc` and our scalar; the entry
/// `fm_mod_scalar` runs our scalar against GNU Radio's block.
pub(crate) struct FmModK {
    input: Aligned<f32>,
    out: Aligned<C32>,
    entry: BiquadEntry,
}

/// The deviation and the rate of the `fm_mod` measurements.
const FM_DEVIATION_HZ: f64 = 75_000.0;

const FM_RATE_HZ: u64 = 240_000;

impl FmModK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut input = Aligned::<f32>::skewed(layout.n, layout.skew(4));
        for s in input.iter_mut() {
            *s = rng.unit();
        }
        FmModK {
            input,
            out: Aligned::skewed(layout.n, layout.skew(8)),
            entry,
        }
    }

    fn state() -> FmModState {
        FmModState::new(FM_DEVIATION_HZ, Rate::hz(FM_RATE_HZ).expect("rate")).expect("deviation")
    }

    /// GNU Radio's `frequency_modulator_fc` with the same deviation: the sensitivity
    /// `2 pi deviation / rate` in radians per sample per unit input.
    fn gr() -> Option<GrFrequencyModulatorFc> {
        let sensitivity = 2.0 * std::f64::consts::PI * FM_DEVIATION_HZ / FM_RATE_HZ as f64;
        GrFrequencyModulatorFc::new(sensitivity as f32)
    }
}

#[inline(never)]
fn fm_mod<B: FmMod<C32>>(backend: &B, state: &mut FmModState, input: &[f32], out: &mut [C32]) {
    let _ = black_box(backend.fm_mod(state, black_box(input), out));
}

impl Kernel for FmModK {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        let mut gr = (which == Impl::GnuRadio).then(Self::gr).flatten();
        for _ in 0..k {
            match which {
                Impl::Ours => fm_mod(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => fm_mod(&Scalar, &mut state, &self.input, &mut self.out),
                Impl::GnuRadio => gr
                    .as_mut()
                    .expect("gnuradio")
                    .work(&self.input, c32_pairs(&mut self.out)),
                other => unreachable!("fm_mod has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let mut want = vec![C32::default(); self.input.len()];
        let _ = Reference.fm_mod(&mut Self::state(), &self.input, &mut want);
        snr_db(&c32s(&want), &c32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::GnuRadio => Self::gr().is_some(),
            _ => self.entry.supports(which, false, false),
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::GnuRadio => {
                "GNU Radio frequency_modulator_fc (f32 phase folded with fmodf, gr::fxpt sincos; gr-fm-mod.c, generic compiler flags)"
            }
            _ => "sdrk",
        }
    }
}

/// `fm_mod` of Q15 input to CQ15. No established library has a fixed-point FM modulator: the
/// SIMD entry is compared with our scalar (information), CMSIS-DSP's building blocks as
/// information too; the entry `fm_mod_cq15_scalar` runs our scalar against those building
/// blocks ([`cmsis_fm_mod_q15`]).
pub(crate) struct FmModQ15K {
    input: Aligned<Q15>,
    out: Aligned<CQ15>,
    entry: BiquadEntry,
}

impl FmModQ15K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut input = Aligned::<Q15>::skewed(layout.n, layout.skew(2));
        for s in input.iter_mut() {
            *s = Q15((rng.unit() * 32767.0) as i16);
        }
        FmModQ15K {
            input,
            out: Aligned::skewed(layout.n, layout.skew(4)),
            entry,
        }
    }

    /// The phase step per `Q15` unit of input, `deviation / rate * 2^32 / 2^15` (an integer for
    /// the measured deviation and rate: 40960).
    fn step_per_unit() -> i32 {
        (FmModK::state().scale() / 32768.0).round() as i32
    }
}

/// The `CQ15` FM modulator as a CMSIS-DSP user composes it (CMSIS-DSP has no NCO): per sample
/// the 32-bit phase advances by `x k` in integers and the oscillator is
/// `(arm_cos_q15, arm_sin_q15)` of its top 15 bits.
#[inline(never)]
fn cmsis_fm_mod_q15(phase: &mut u32, k: i32, x: &[i16], y: &mut [[i16; 2]]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *phase = phase.wrapping_add(i32::from(x).wrapping_mul(k) as u32);
        *y = cmsis_osc_q15(*phase);
    }
}

#[inline(never)]
fn fm_mod_cq15<B: FmMod<CQ15>>(
    backend: &B,
    state: &mut FmModState,
    input: &[Q15],
    out: &mut [CQ15],
) {
    let _ = black_box(backend.fm_mod(state, black_box(input), out));
}

impl Kernel for FmModQ15K {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = FmModK::state();
        let (mut phase, step) = (0u32, Self::step_per_unit());
        for _ in 0..k {
            match which {
                Impl::Ours => fm_mod_cq15(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => fm_mod_cq15(&Scalar, &mut state, &self.input, &mut self.out),
                Impl::Cmsis => cmsis_fm_mod_q15(
                    &mut phase,
                    step,
                    q15_raw(&self.input),
                    cq15_pairs_mut(&mut self.out),
                ),
                other => unreachable!("fm_mod_cq15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        // `q / 32768` is exact in f32, so the C32 reference has the same phases; its unit
        // vector is scaled to the CQ15 amplitude `1 - 2^-15` in Q15 units.
        let input: Vec<f32> = self
            .input
            .iter()
            .map(|q| f32::from(q.0) / 32768.0)
            .collect();
        let mut want = vec![C32::default(); input.len()];
        let _ = Reference.fm_mod(&mut FmModK::state(), &input, &mut want);
        let want: Vec<f64> = c32s(&want).iter().map(|v| v * 32767.0).collect();
        snr_db(&want, &cq15s(&self.out, 1.0))
    }

    fn supports(&self, which: Impl) -> bool {
        self.entry.supports(which, false, cmsis_dsp::AVAILABLE)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Cmsis => describe_cmsis(
                "arm_cos_q15 + arm_sin_q15 per sample of an integer phase accumulator",
            ),
            _ => "sdrk",
        }
    }
}
