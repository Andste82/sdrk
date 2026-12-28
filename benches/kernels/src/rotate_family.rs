//! The entries of `rotate`.

use std::hint::black_box;

use cref_sys::{GrRotator, cmsis_dsp};
use sdrk_core::Reference;
use sdrk_kernels::kernels::mix::{Nco, Rotate};
use sdrk_kernels::{C32, CQ15, ComplexSample, Scalar, Sdrk};
use volk_sys::lv_32fc_t;

use super::{
    Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32, c32_pairs, c32_pairs_ref, c32s,
    cmsis_osc_q15, cq15_as_c32, cq15_pairs, cq15_pairs_mut, cq15s, describe_cmsis, noise_c32,
    noise_cq15, snr_db,
};

/// The phase increment of the `rotate` measurements (about 0.0045 cycles per sample).
pub(crate) const NCO_INCREMENT: u32 = 0x0123_4567;

/// `rotate` (`C32`): our kernel against VOLK's `rotator2`; the entry `rotate_scalar` runs our
/// scalar against GNU Radio's scalar `gr::blocks::rotator`.
pub(crate) struct RotateK {
    input: Aligned<C32>,
    out: Aligned<C32>,
    entry: BiquadEntry,
}

impl RotateK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        RotateK {
            input: noise_c32(rng, layout.n, 0.9, layout.skew(8)),
            out: Aligned::skewed(layout.n, layout.skew(8)),
            entry,
        }
    }

    /// `e^{j theta}` of the phase increment, the step of VOLK's and GNU Radio's rotators.
    pub(crate) fn increment() -> [f32; 2] {
        let theta = 2.0 * std::f64::consts::PI * f64::from(NCO_INCREMENT) / 4_294_967_296.0;
        [theta.cos() as f32, theta.sin() as f32]
    }

    /// GNU Radio's rotator from the phase 0 with the increment of the measurement.
    pub(crate) fn gr() -> Option<GrRotator> {
        GrRotator::new([1.0, 0.0], Self::increment())
    }
}

#[inline(never)]
fn rotate<T: ComplexSample, B: Rotate<T>>(backend: &B, nco: &mut Nco, input: &[T], out: &mut [T]) {
    let _ = black_box(backend.rotate(nco, black_box(input), out));
}

impl Kernel for RotateK {
    fn run(&mut self, which: Impl, k: usize) {
        let mut nco = Nco::from_increment(NCO_INCREMENT);
        let [re, im] = Self::increment();
        let inc = lv_32fc_t { re, im };
        let mut phase = lv_32fc_t { re: 1.0, im: 0.0 };
        let mut gr = (which == Impl::GnuRadio).then(Self::gr).flatten();
        for _ in 0..k {
            match which {
                Impl::Ours => rotate(&Sdrk, &mut nco, &self.input, &mut self.out),
                Impl::GnuRadio => gr
                    .as_mut()
                    .expect("gnuradio")
                    .rotate_n(c32_pairs_ref(&self.input), c32_pairs(&mut self.out)),
                Impl::Scalar => rotate(&Scalar, &mut nco, &self.input, &mut self.out),
                // SAFETY: input and output hold `n` samples.
                Impl::Volk => unsafe {
                    volk_sys::volk_32fc_s32fc_x2_rotator2_32fc(
                        self.out.as_mut_ptr().cast(),
                        self.input.as_ptr().cast(),
                        &inc,
                        &mut phase,
                        self.input.len() as u32,
                    );
                },
                other => unreachable!("rotate has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let mut nco = Nco::from_increment(NCO_INCREMENT);
        let mut want = vec![C32::default(); self.input.len()];
        let _ = Reference.rotate(&mut nco, &self.input, &mut want);
        snr_db(&c32s(&want), &c32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        match (self.entry, which) {
            (BiquadEntry::Simd, Impl::Ours) | (_, Impl::Scalar) => true,
            (BiquadEntry::Simd, Impl::Volk) => volk_sys::AVAILABLE,
            (BiquadEntry::Scalar, Impl::GnuRadio) => Self::gr().is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Volk => "volk_32fc_s32fc_x2_rotator2_32fc",
            Impl::GnuRadio => {
                "GNU Radio gr::blocks::rotator::rotate (scalar, renormalised every 512 samples; gr-rotator.c, generic compiler flags)"
            }
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        &["volk_32fc_s32fc_x2_rotator2_32fc"]
    }
}

/// `rotate` of CQ15 samples. No library has a 16-bit complex oscillator: the SIMD entry is
/// compared with our scalar (information), CMSIS-DSP's building blocks as information too;
/// the entry `rotate_cq15_scalar` runs our scalar against those building blocks
/// ([`cmsis_rotate_q15`]).
pub(crate) struct RotateQ15K {
    input: Aligned<CQ15>,
    out: Aligned<CQ15>,
    entry: BiquadEntry,
}

impl RotateQ15K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        RotateQ15K {
            input: noise_cq15(rng, layout.n, 23_000.0, layout.skew(4)),
            out: Aligned::skewed(layout.n, layout.skew(4)),
            entry,
        }
    }
}

/// Samples per run of the CMSIS-DSP compositions [`cmsis_rotate_q15`] and [`cmsis_fm_mod_q15`].
const CMSIS_RUN: usize = 64;

/// `arm_shift_q15(.., 2)` in place: the `Q3.13` products of `arm_cmplx_mult_cmplx_q15` back to
/// `Q15`, saturating.
#[inline(always)]
fn cmsis_shift_q15_by_2(v: &mut [[i16; 2]]) {
    for s in v.iter_mut().flatten() {
        *s = (i32::from(*s) << 2).clamp(-32768, 32767) as i16;
    }
}

/// The `CQ15` rotation as a CMSIS-DSP user composes it (CMSIS-DSP has no NCO): per run of
/// [`CMSIS_RUN`] samples the oscillator from `arm_cos_q15`/`arm_sin_q15` of the running phase,
/// `arm_cmplx_mult_cmplx_q15` (`Q3.13`, truncating) and the shift back to `Q15`.
#[inline(never)]
pub(crate) fn cmsis_rotate_q15(phase: &mut u32, inc: u32, x: &[[i16; 2]], y: &mut [[i16; 2]]) {
    let mut osc = [[0i16; 2]; CMSIS_RUN];
    for (xr, yr) in x.chunks(CMSIS_RUN).zip(y.chunks_mut(CMSIS_RUN)) {
        let osc = &mut osc[..xr.len()];
        for o in osc.iter_mut() {
            *o = cmsis_osc_q15(*phase);
            *phase = phase.wrapping_add(inc);
        }
        cmsis_dsp::cmplx_mult_cmplx_q15(xr, osc, yr);
        cmsis_shift_q15_by_2(yr);
    }
}

impl Kernel for RotateQ15K {
    fn run(&mut self, which: Impl, k: usize) {
        let mut nco = Nco::from_increment(NCO_INCREMENT);
        let mut phase = 0u32;
        for _ in 0..k {
            match which {
                Impl::Ours => rotate(&Sdrk, &mut nco, &self.input, &mut self.out),
                Impl::Scalar => rotate(&Scalar, &mut nco, &self.input, &mut self.out),
                Impl::Cmsis => cmsis_rotate_q15(
                    &mut phase,
                    NCO_INCREMENT,
                    cq15_pairs(&self.input),
                    cq15_pairs_mut(&mut self.out),
                ),
                other => unreachable!("rotate_cq15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        // The C32 reference of the same input in Q15 units is exact to about 140 dB.
        let mut nco = Nco::from_increment(NCO_INCREMENT);
        let input = cq15_as_c32(&self.input);
        let mut want = vec![C32::default(); input.len()];
        let _ = Reference.rotate(&mut nco, &input, &mut want);
        snr_db(&c32s(&want), &cq15s(&self.out, 1.0))
    }

    fn supports(&self, which: Impl) -> bool {
        self.entry.supports(which, false, cmsis_dsp::AVAILABLE)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Cmsis => describe_cmsis(
                "arm_cos_q15 + arm_sin_q15 per sample, arm_cmplx_mult_cmplx_q15 and the shift to Q15 per 64 samples",
            ),
            _ => "sdrk",
        }
    }
}
