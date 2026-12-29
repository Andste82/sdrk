//! The fused kernels `ddc`, `duc` and `fm_demod` of `C32` and `CQ15`: their scalar entries and
//! their SIMD entries, which measure the chain as the facade runs it (the dispatched SIMD
//! kernels of the parts).
//!
//! | entry | measured | comparison |
//! | --- | --- | --- |
//! | `ddc` | ours | VOLK's `rotator2`, then VOLK's dot product as GNU Radio's decimating `fir_filter_ccf` calls it |
//! | `ddc_cq15` | ours | our scalar (judged by check B against the opponent of `ddc_cq15_scalar`) |
//! | `duc` | ours | VOLK's dot product as GNU Radio's `interp_fir_filter_ccf` calls it, then VOLK's `rotator2` |
//! | `duc_cq15` | ours | our scalar (judged by check B against the opponent of `duc_cq15_scalar`) |
//! | `fm_demod` | ours | the judged opponent of `quad_demod` at the level (VOLK, SLEEF or KFR), then KFR's one-section `iir` of `deemphasis` |
//! | `fm_demod_cq15` | ours | our scalar (`info`: no foreign opponent) |
//! | `ddc_scalar` | our scalar | GNU Radio's rotator, then `arm_fir_decimate_f32` per channel |
//! | `ddc_cq15_scalar` | our scalar | CMSIS-DSP's rotation, then `arm_fir_decimate_q15` per channel |
//! | `duc_scalar` | our scalar | `arm_fir_interpolate_f32` per channel, then GNU Radio's rotator |
//! | `duc_cq15_scalar` | our scalar | `arm_fir_interpolate_q15` per channel, then CMSIS-DSP's rotation |
//! | `fm_demod_scalar` | our scalar | VOLK's `generic` conjugate product and `atan2`, then GNU Radio's `fm_deemph` |
//! | `fm_demod_cq15_scalar` | our scalar | our scalar (`info`, ratio 1) |
//!
//! The fused kernels are chains of single kernels (`rotate` and `fir_decimate`, `fir_interpolate`
//! and `rotate`, `quad_demod` and `deemphasis`; [`sdrk_kernels::fused`]); no library has the fused
//! chain as one function. The opponents are composed of the opponents of the parts on the
//! microcontroller proxy `scalar-a72` (the gates of `rotate_scalar`, `rotate_cq15_scalar`,
//! `fir_decimate_scalar`, `fir_decimate_cq15_scalar`, `fir_interpolate_scalar`,
//! `fir_interpolate_cq15_scalar`, `quad_demod_scalar` and `deemphasis_scalar`), the plain C a
//! user of those libraries writes. CMSIS-DSP's filters run on one channel, so
//! the composition splits the complex samples into channels and merges them back, and that
//! work is counted: the chain hands complex samples from one part to the next. `fm_demod`
//! `CQ15` has no composition (no library of the proxy has a `Q15` de-emphasis), so it stays
//! information against our scalar.
//!
//! The composed opponents of the SIMD entries chain the judged opponents of the parts at the level:
//! the opponents of `rotate` and `fir_decimate` / `fir_interpolate` (VOLK as GNU Radio
//! calls it, the history of the filter in front of its input as in GNU Radio's buffers), and of
//! `quad_demod` and `deemphasis` (KFR's `iir` with the `alpha` of ours, the same filter).
//!
//! The workloads are those of the single entries: `ddc` mixes noise of 0.9 by the oscillator of
//! `rotate` (`NCO_INCREMENT`) and decimates it by 10 with the 127 taps of `fir_decimate` (`n`
//! input samples); `duc` interpolates noise of 0.9 by 2 with the 128 taps of `fir_interpolate`
//! and mixes the `n` outputs by the same oscillator; `fm_demod` demodulates the
//! frequency-modulated carrier of `quad_demod` (gain 1, `Q15::MAX` for `CQ15`) and de-emphasises
//! it with the 75 us of the `deemphasis` entries at 48 kHz (`n` samples).

use std::hint::black_box;

use sdrk_core::Reference;
use sdrk_kernels::kernels::decim::FirDecimState;
use sdrk_kernels::kernels::decim::work_len;
use sdrk_kernels::kernels::demod::{DeemphasisState, QuadDemodState};
use sdrk_kernels::kernels::fused::{Ddc, Duc, FmDemod};
use sdrk_kernels::kernels::interp::FirInterpState;
use sdrk_kernels::kernels::mix::Nco;
use sdrk_kernels::{C32, CQ15, ComplexSample, Q15, Rate, Scalar, Sdrk};

use cref_sys::cmsis_dsp;

use super::fir_family::{
    CmsisRaw, DECIM, DECIM_TAPS, FamSample, GrFir, GrPoly, INTERP, INTERP_TAPS, Mode,
};
use super::onepole_family::{DEEMPH_FS, DEEMPH_TAU, DeemphasisK, gr_deemph, gr_deemph_model};
use super::rotate_family::{NCO_INCREMENT, RotateK, cmsis_rotate_q15};
use super::{
    Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32, c32_floats, c32_floats_mut, c32_pairs,
    c32_pairs_ref, cq15_pairs, cq15_pairs_mut, describe_cmsis, describe_kfr_iir1, describe_kfr_ops,
    describe_sleef, describe_volk_generic, quad_sleef_kfr, snr_db,
};
use volk_sys::lv_32fc_t;

/// A rotation (or a filter of one channel) of a composed opponent: input, output.
type Stage<T> = Box<dyn FnMut(&[T], &mut [T])>;

/// A complex sample type of the fused entries: `C32` or `CQ15`.
pub(crate) trait FusedSample:
    FamSample<Tap = <Self as ComplexSample>::Real> + ComplexSample
{
    /// The sample of amplitude 0.8 at `phase`.
    fn carrier(phase: f64) -> Self;
    /// The gain of `fm_demod`: 1.
    fn gain() -> Self::Real;
    /// The real samples as `f64` (Q15 in units of 1).
    fn real_values(x: &[Self::Real]) -> Vec<f64>;
    /// The rotation of the composed opponents: the opponent of the scalar `rotate` entry on the
    /// proxy, from the phase 0 with [`NCO_INCREMENT`]; `None` without its library.
    fn mixer() -> Option<Stage<Self>>;
    /// The text of [`FusedSample::mixer`] in [`Kernel::describe`].
    const MIXER: &'static str;
    /// Whether the samples are `CQ15`.
    const Q15: bool;
    /// The composed opponent of `fm_demod` for `n` outputs (its input holds the previous
    /// sample, then the `n` new ones); `None` for `CQ15` or without the libraries.
    fn fm_opponent(n: usize) -> Option<FmOpponent<Self>>;
    /// The composed SIMD opponent of `ddc` for `n` input samples: `None` for `CQ15` or
    /// without VOLK.
    fn simd_ddc(taps: &[Self::Real], n: usize, layout: Layout) -> Option<Stage<Self>>;
    /// The composed SIMD opponent of `duc`: its input holds the history of the interpolator,
    /// then the new samples; `None` for `CQ15` or without VOLK.
    fn simd_duc(taps: &[Self::Real], outputs: usize, layout: Layout) -> Option<DucOpponent<Self>>;
    /// The composed SIMD opponent of `fm_demod` for `n` outputs with the opponent of
    /// `quad_demod` that `which` names: `None` for `CQ15` or without the libraries.
    fn simd_fm(which: Impl, n: usize) -> Option<FmOpponent<Self>>;
}

/// The composed SIMD opponent of `duc`: the input with the history in front, the output.
type DucOpponent<T> = Box<dyn FnMut(&Aligned<T>, &mut [T])>;

/// VOLK's `rotator2` from the phase 1 with the increment of `rotate`.
struct VolkRotator {
    inc: lv_32fc_t,
    phase: lv_32fc_t,
}

impl VolkRotator {
    fn new() -> Self {
        let [re, im] = RotateK::increment();
        VolkRotator {
            inc: lv_32fc_t { re, im },
            phase: lv_32fc_t { re: 1.0, im: 0.0 },
        }
    }

    /// Rotates the `n` samples at `x` into `y`.
    ///
    /// # Safety
    /// `x` and `y` point at `n` samples each.
    unsafe fn rotate(&mut self, y: *mut C32, x: *const C32, n: usize) {
        // SAFETY: the caller's contract.
        unsafe {
            volk_sys::volk_32fc_s32fc_x2_rotator2_32fc(
                y.cast(),
                x.cast(),
                &self.inc,
                &mut self.phase,
                n as u32,
            );
        }
    }
}

/// The polyphase stage of the `duc` opponent, kept out of line as its records were measured
/// with its own copy of the loop so that `PolyK` keeps its inlined one.
#[inline(never)]
fn duc_interpolate(poly: &mut GrPoly, x: &Aligned<C32>, up: &mut [C32]) {
    poly.filter::<{ GrPoly::SITE_DUC }>(x, up);
}

/// The `alpha` of the `deemphasis` state of the entries.
fn deemph_alpha() -> f32 {
    DeemphasisState::<f32>::new(DEEMPH_TAU, Rate::hz(DEEMPH_FS as u64).expect("rate"))
        .expect("deemphasis")
        .alpha()
}

/// The composed `fm_demod` opponent: the input with its previous sample in front, the output.
type FmOpponent<T> = Box<dyn FnMut(&[T], &mut [<T as ComplexSample>::Real])>;

impl FusedSample for C32 {
    fn carrier(phase: f64) -> C32 {
        C32::new((0.8 * phase.cos()) as f32, (0.8 * phase.sin()) as f32)
    }

    fn gain() -> f32 {
        1.0
    }

    fn real_values(x: &[f32]) -> Vec<f64> {
        x.iter().map(|&v| f64::from(v)).collect()
    }

    fn mixer() -> Option<Stage<C32>> {
        let mut gr = RotateK::gr()?;
        Some(Box::new(move |x: &[C32], y: &mut [C32]| {
            gr.rotate_n(c32_pairs_ref(x), c32_pairs(y));
        }))
    }

    const MIXER: &'static str = "GNU Radio gr::blocks::rotator::rotate (gr-rotator.c)";
    const Q15: bool = false;

    fn fm_opponent(n: usize) -> Option<FmOpponent<C32>> {
        if !cref_sys::volk_generic::AVAILABLE {
            return None;
        }
        let mut deemph = gr_deemph()?;
        let mut prod = vec![[0.0f32; 2]; n];
        let mut angle = vec![0.0f32; n];
        Some(Box::new(move |x: &[C32], y: &mut [f32]| {
            let n = y.len();
            cref_sys::volk_generic::multiply_conjugate(
                c32_pairs_ref(&x[1..]),
                c32_pairs_ref(&x[..n]),
                &mut prod[..n],
            );
            cref_sys::volk_generic::atan2(&prod[..n], 1.0, &mut angle[..n]);
            deemph.work(&angle[..n], y);
        }))
    }

    fn simd_ddc(taps: &[f32], n: usize, layout: Layout) -> Option<Stage<C32>> {
        if !volk_sys::AVAILABLE {
            return None;
        }
        // GNU Radio's decimating filter reads the history in front of its input in the
        // scheduler's buffer: the rotator writes behind it.
        let hist = taps.len() - 1;
        let mut buf = Aligned::<C32>::skewed(hist + n, layout.skew_before(8, hist));
        let mut fir = GrFir::new(taps);
        let mut rot = VolkRotator::new();
        Some(Box::new(move |x: &[C32], y: &mut [C32]| {
            assert!(x.len() <= n, "ddc opponent: input too long");
            // SAFETY: `buf` holds `hist + n` samples, `x` at most `n`.
            unsafe { rot.rotate(buf.as_mut_ptr().add(hist), x.as_ptr(), x.len()) };
            fir.filter(&buf, y, DECIM);
        }))
    }

    fn simd_duc(taps: &[f32], outputs: usize, layout: Layout) -> Option<DucOpponent<C32>> {
        if !volk_sys::AVAILABLE {
            return None;
        }
        let mut up = Aligned::<C32>::skewed(outputs, layout.skew(8));
        let mut poly = GrPoly::new(taps, INTERP, 1);
        let mut rot = VolkRotator::new();
        Some(Box::new(move |x: &Aligned<C32>, y: &mut [C32]| {
            let n = y.len().min(outputs);
            duc_interpolate(&mut poly, x, &mut up[..n]);
            // SAFETY: `up` and `y` hold at least `n` samples.
            unsafe { rot.rotate(y.as_mut_ptr(), up.as_ptr(), n) };
        }))
    }

    fn simd_fm(which: Impl, n: usize) -> Option<FmOpponent<C32>> {
        let quad = match which {
            Impl::Volk => volk_sys::AVAILABLE,
            Impl::Kfr => cref_sys::kfr_ops::AVAILABLE,
            Impl::Sleef => {
                cref_sys::sleef::AVAILABLE
                    && (if quad_sleef_kfr() {
                        cref_sys::kfr_ops::AVAILABLE
                    } else {
                        volk_sys::AVAILABLE
                    })
            }
            _ => false,
        };
        if !quad {
            return None;
        }
        let mut iir = DeemphasisK::<f32>::kfr()?;
        let mut prod = Aligned::<C32>::new(n);
        let mut angle = Aligned::<f32>::new(n);
        Some(Box::new(move |x: &[C32], y: &mut [f32]| {
            let n = y.len();
            let (new, old) = (&x[1..=n], &x[..n]);
            match which {
                // SAFETY: `prod` and `angle` hold `n` samples, `x` holds `n + 1`.
                Impl::Volk => unsafe {
                    volk_sys::volk_32fc_x2_multiply_conjugate_32fc(
                        prod.as_mut_ptr().cast(),
                        new.as_ptr().cast(),
                        old.as_ptr().cast(),
                        n as u32,
                    );
                    volk_sys::volk_32fc_s32f_atan2_32f(
                        angle.as_mut_ptr(),
                        prod.as_ptr().cast(),
                        1.0,
                        n as u32,
                    );
                },
                Impl::Kfr => cref_sys::kfr_ops::quad_demod(
                    c32_floats(new),
                    c32_floats(old),
                    &mut angle[..n],
                    1.0,
                ),
                _ => {
                    if quad_sleef_kfr() {
                        cref_sys::kfr_ops::multiply_conjugate(
                            c32_floats(new),
                            c32_floats(old),
                            c32_floats_mut(&mut prod[..n]),
                        );
                    } else {
                        // SAFETY: `prod` holds `n` samples, `x` holds `n + 1`.
                        unsafe {
                            volk_sys::volk_32fc_x2_multiply_conjugate_32fc(
                                prod.as_mut_ptr().cast(),
                                new.as_ptr().cast(),
                                old.as_ptr().cast(),
                                n as u32,
                            );
                        }
                    }
                    cref_sys::sleef::atan2_32fc(c32_floats(&prod[..n]), &mut angle[..n], 1.0);
                }
            }
            iir.run(&angle[..n], y);
        }))
    }
}

impl FusedSample for CQ15 {
    fn carrier(phase: f64) -> CQ15 {
        let q = |v: f64| Q15((0.8 * 32768.0 * v).round() as i16);
        CQ15::new(q(phase.cos()), q(phase.sin()))
    }

    fn gain() -> Q15 {
        Q15::MAX
    }

    fn real_values(x: &[Q15]) -> Vec<f64> {
        x.iter().map(|v| f64::from(v.0) / 32768.0).collect()
    }

    fn mixer() -> Option<Stage<CQ15>> {
        let mut phase = 0u32;
        cmsis_dsp::AVAILABLE.then(|| -> Stage<CQ15> {
            Box::new(move |x: &[CQ15], y: &mut [CQ15]| {
                cmsis_rotate_q15(&mut phase, NCO_INCREMENT, cq15_pairs(x), cq15_pairs_mut(y));
            })
        })
    }

    const MIXER: &'static str = "the CMSIS-DSP rotation of rotate_cq15_scalar (arm_cos_q15, arm_sin_q15, arm_cmplx_mult_cmplx_q15 and the shift back per 64 samples)";

    const Q15: bool = true;

    fn fm_opponent(_n: usize) -> Option<FmOpponent<CQ15>> {
        None
    }

    fn simd_ddc(_taps: &[Q15], _n: usize, _layout: Layout) -> Option<Stage<CQ15>> {
        None
    }

    fn simd_duc(_taps: &[Q15], _outputs: usize, _layout: Layout) -> Option<DucOpponent<CQ15>> {
        None
    }

    fn simd_fm(_which: Impl, _n: usize) -> Option<FmOpponent<CQ15>> {
        None
    }
}

/// The CMSIS-DSP filter of `mode` on the channels of a composed opponent, with the planar
/// buffers of `block` inputs (`outputs` outputs) per channel.
struct Channels<T: FusedSample> {
    filters: Vec<Stage<T::Raw>>,
    input: [Vec<T::Raw>; 2],
    output: [Vec<T::Raw>; 2],
}

impl<T: FusedSample> Channels<T> {
    fn new(mode: Mode, taps: &[T::Real], block: usize, outputs: usize) -> Option<Self> {
        let raw = T::raw_taps(taps);
        let filters = (0..2)
            .map(|_| T::Raw::filter(mode, &raw, block.max(1)))
            .collect::<Option<Vec<_>>>()?;
        Some(Channels {
            filters,
            input: [
                vec![T::Raw::default(); block],
                vec![T::Raw::default(); block],
            ],
            output: [
                vec![T::Raw::default(); outputs],
                vec![T::Raw::default(); outputs],
            ],
        })
    }

    /// Splits `x` into the channels, filters each and merges the outputs into `y`.
    fn run(&mut self, x: &[T], y: &mut [T]) {
        let [re, im] = &mut self.input;
        for ((s, r), i) in x.iter().zip(re.iter_mut()).zip(im.iter_mut()) {
            *r = s.channel(0);
            *i = s.channel(1);
        }
        for ((f, i), o) in self
            .filters
            .iter_mut()
            .zip(&self.input)
            .zip(&mut self.output)
        {
            f(i, o);
        }
        let [re, im] = &self.output;
        for ((d, &r), &i) in y.iter_mut().zip(re).zip(im) {
            *d = T::join(r, i);
        }
    }
}

/// The decimator of `ddc`.
type Decim<T> = FirDecimState<T, Vec<<T as ComplexSample>::Real>, Vec<T>>;
/// The interpolator of `duc`.
type Interp<T> =
    FirInterpState<T, Vec<<T as ComplexSample>::Real>, Vec<T>, Vec<<T as ComplexSample>::Real>>;

/// The text of a composed opponent in [`Kernel::describe`]: the two parts in the order of the
/// chain (`rotate_first`), and for a filter per channel (`channels`) the split and the merge
/// counted.
fn composed(mixer: &str, filter: &str, rotate_first: bool, channels: bool) -> &'static str {
    let (first, second) = if rotate_first {
        (mixer, filter)
    } else {
        (filter, mixer)
    };
    let split = if channels {
        "; the split into channels and the merge counted"
    } else {
        ""
    };
    Box::leak(
        format!("composed of the proxy opponents of the parts: {first}, then {second}{split}")
            .into_boxed_str(),
    )
}

/// The text of a composed SIMD opponent in [`Kernel::describe`]: the judged opponents of
/// the parts at the level, in the order of the chain.
fn simd_composed(first: &str, second: impl std::fmt::Display) -> &'static str {
    Box::leak(
        format!(
            "composed of the judged opponents of the parts at the level: {first}, then {second}"
        )
        .into_boxed_str(),
    )
}

/// The SNR of `got` against `want` (the reference's samples) over the shorter of both.
fn complex_snr<T: FamSample>(want: &[T], got: &[T]) -> f64 {
    let len = want.len().min(got.len());
    snr_db(&T::values(&want[..len]), &T::values(&got[..len]))
}

// ---------------------------------------------------------------------------------------------
// ddc

/// `ddc` of `n` input samples (see the module documentation).
pub(crate) struct DdcK<T: FusedSample> {
    taps: Vec<T::Real>,
    input: Aligned<T>,
    out: Aligned<T>,
    scratch: Vec<T>,
    layout: Layout,
    entry: BiquadEntry,
}

impl<T: FusedSample> DdcK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let size = std::mem::size_of::<T>();
        let (taps, input) = T::draw(rng, DECIM_TAPS, layout.n, layout.skew(size));
        DdcK {
            taps,
            input,
            out: Aligned::skewed(layout.n.div_ceil(DECIM), layout.skew(size)),
            scratch: vec![T::default(); layout.n],
            layout,
            entry,
        }
    }

    /// The composed SIMD opponent.
    fn simd_opponent(&self) -> Option<Stage<T>> {
        T::simd_ddc(&self.taps, self.input.len(), self.layout)
    }

    /// The input samples of the composed opponent: CMSIS-DSP's decimator takes whole multiples
    /// of the factor (4090 of 4096, as `fir_decimate_scalar`).
    fn opponent_block(&self) -> usize {
        self.input.len() - self.input.len() % DECIM
    }

    /// The composed opponent: the rotation, then CMSIS-DSP's decimator per channel.
    fn opponent(&self) -> Option<(Stage<T>, Channels<T>)> {
        let block = self.opponent_block();
        Some((
            T::mixer()?,
            Channels::new(Mode::Decimate, &self.taps, block, block / DECIM)?,
        ))
    }

    fn state(&self) -> (Nco, Decim<T>) {
        let hist = vec![T::default(); self.taps.len() - 1];
        (
            Nco::from_increment(NCO_INCREMENT),
            FirDecimState::new(self.taps.clone(), hist, DECIM).expect("taps"),
        )
    }
}

#[inline(never)]
fn ddc<T: ComplexSample, B: Ddc<T>>(
    backend: &B,
    nco: &mut Nco,
    fir: &mut Decim<T>,
    input: &[T],
    out: &mut [T],
    scratch: &mut [T],
) {
    let _ = black_box(backend.ddc(nco, fir, black_box(input), out, scratch));
}

impl<T: FusedSample> Kernel for DdcK<T>
where
    Sdrk: Ddc<T>,
    Scalar: Ddc<T>,
    Reference: Ddc<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        let (mut nco, mut fir) = self.state();
        let mut opponent = (which == Impl::Cmsis).then(|| self.opponent().expect("opponent"));
        let mut simd = (which == Impl::Volk).then(|| self.simd_opponent().expect("opponent"));
        let block = self.opponent_block();
        for _ in 0..k {
            match which {
                Impl::Cmsis => {
                    let (mix, channels) = opponent.as_mut().expect("opponent");
                    mix(black_box(&self.input[..block]), &mut self.scratch[..block]);
                    channels.run(&self.scratch[..block], &mut self.out[..block / DECIM]);
                }
                Impl::Volk => {
                    let f = simd.as_mut().expect("opponent");
                    f(black_box(&self.input), &mut self.out);
                }
                Impl::Ours => ddc(
                    &Sdrk,
                    &mut nco,
                    &mut fir,
                    &self.input,
                    &mut self.out,
                    &mut self.scratch,
                ),
                Impl::Scalar => ddc(
                    &Scalar,
                    &mut nco,
                    &mut fir,
                    &self.input,
                    &mut self.out,
                    &mut self.scratch,
                ),
                other => unreachable!("ddc has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let (mut nco, mut fir) = self.state();
        let mut want = vec![T::default(); self.out.len()];
        let mut scratch = vec![T::default(); self.input.len()];
        let p = Reference
            .ddc(&mut nco, &mut fir, &self.input, &mut want, &mut scratch)
            .expect("reference");
        // The composed SIMD opponent produces the outputs of ours from rest (its history is
        // zero, as the state of ours).
        let produced = if which == Impl::Cmsis {
            self.opponent_block() / DECIM
        } else {
            p.produced
        };
        complex_snr(&want[..produced], &self.out[..produced])
    }

    fn supports(&self, which: Impl) -> bool {
        match (self.entry, which) {
            (_, Impl::Scalar) | (BiquadEntry::Simd, Impl::Ours) => true,
            (BiquadEntry::Simd, Impl::Volk) => self.simd_opponent().is_some(),
            (BiquadEntry::Scalar, Impl::Cmsis) => self.opponent().is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Cmsis => composed(
                T::MIXER,
                describe_cmsis(if T::Q15 {
                    "arm_fir_decimate_q15 per channel (block 4090 of 4096)"
                } else {
                    "arm_fir_decimate_f32 per channel (block 4090 of 4096)"
                }),
                true,
                true,
            ),
            Impl::Volk => simd_composed(
                "volk_32fc_s32fc_x2_rotator2_32fc (the opponent of rotate)",
                "volk_32fc_32f_dot_prod_32fc_a per output as GNU Radio's fir_filter_ccf (filterNdec) calls it (the opponent of fir_decimate), the history in front of the input as in GNU Radio's buffer",
            ),
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if self.entry == BiquadEntry::Scalar || T::Q15 {
            return &[];
        }
        &[
            "volk_32fc_s32fc_x2_rotator2_32fc",
            "volk_32fc_32f_dot_prod_32fc",
        ]
    }
}

// ---------------------------------------------------------------------------------------------
// duc

/// `duc` into `n` output samples (see the module documentation).
pub(crate) struct DucK<T: FusedSample> {
    taps: Vec<T::Real>,
    input: Aligned<T>,
    /// The history of the composed SIMD opponent (zero), then the input.
    simd_input: Aligned<T>,
    out: Aligned<T>,
    scratch: Vec<T>,
    layout: Layout,
    entry: BiquadEntry,
}

impl<T: FusedSample> DucK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let size = std::mem::size_of::<T>();
        let (taps, input) = T::draw(rng, INTERP_TAPS, layout.n / INTERP, layout.skew(size));
        let hist = INTERP_TAPS / INTERP - 1;
        let mut simd_input =
            Aligned::<T>::skewed(hist + input.len(), layout.skew_before(size, hist));
        simd_input[hist..].copy_from_slice(&input);
        DucK {
            taps,
            input,
            simd_input,
            out: Aligned::skewed(layout.n, layout.skew(size)),
            scratch: vec![T::default(); layout.n],
            layout,
            entry,
        }
    }

    /// The composed SIMD opponent.
    fn simd_opponent(&self) -> Option<DucOpponent<T>> {
        T::simd_duc(&self.taps, self.out.len(), self.layout)
    }

    /// The composed opponent: CMSIS-DSP's interpolator per channel, then the rotation.
    fn opponent(&self) -> Option<(Channels<T>, Stage<T>)> {
        let block = self.input.len();
        Some((
            Channels::new(Mode::Interpolate, &self.taps, block, block * INTERP)?,
            T::mixer()?,
        ))
    }

    fn state(&self) -> (Interp<T>, Nco) {
        let hist = vec![T::default(); self.taps.len().div_ceil(INTERP)];
        (
            FirInterpState::new(
                self.taps.clone(),
                hist,
                vec![T::Real::default(); work_len::<T>(self.taps.len(), INTERP)],
                INTERP,
            )
            .expect("taps"),
            Nco::from_increment(NCO_INCREMENT),
        )
    }
}

#[inline(never)]
fn duc<T: ComplexSample, B: Duc<T>>(
    backend: &B,
    fir: &mut Interp<T>,
    nco: &mut Nco,
    input: &[T],
    out: &mut [T],
    scratch: &mut [T],
) {
    let _ = black_box(backend.duc(fir, nco, black_box(input), out, scratch));
}

impl<T: FusedSample> Kernel for DucK<T>
where
    Sdrk: Duc<T>,
    Scalar: Duc<T>,
    Reference: Duc<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        let (mut fir, mut nco) = self.state();
        let mut opponent = (which == Impl::Cmsis).then(|| self.opponent().expect("opponent"));
        let mut simd = (which == Impl::Volk).then(|| self.simd_opponent().expect("opponent"));
        let outputs = self.input.len() * INTERP;
        for _ in 0..k {
            match which {
                Impl::Cmsis => {
                    let (channels, mix) = opponent.as_mut().expect("opponent");
                    channels.run(black_box(&self.input), &mut self.scratch[..outputs]);
                    mix(&self.scratch[..outputs], &mut self.out[..outputs]);
                }
                Impl::Volk => {
                    let f = simd.as_mut().expect("opponent");
                    f(black_box(&self.simd_input), &mut self.out[..outputs]);
                }
                Impl::Ours => duc(
                    &Sdrk,
                    &mut fir,
                    &mut nco,
                    &self.input,
                    &mut self.out,
                    &mut self.scratch,
                ),
                Impl::Scalar => duc(
                    &Scalar,
                    &mut fir,
                    &mut nco,
                    &self.input,
                    &mut self.out,
                    &mut self.scratch,
                ),
                other => unreachable!("duc has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let (mut fir, mut nco) = self.state();
        let mut want = vec![T::default(); self.out.len()];
        let mut scratch = vec![T::default(); self.out.len()];
        let p = Reference
            .duc(&mut fir, &mut nco, &self.input, &mut want, &mut scratch)
            .expect("reference");
        complex_snr(&want[..p.produced], &self.out[..p.produced])
    }

    fn supports(&self, which: Impl) -> bool {
        match (self.entry, which) {
            (_, Impl::Scalar) | (BiquadEntry::Simd, Impl::Ours) => true,
            (BiquadEntry::Simd, Impl::Volk) => self.simd_opponent().is_some(),
            (BiquadEntry::Scalar, Impl::Cmsis) => self.opponent().is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Cmsis => composed(
                T::MIXER,
                describe_cmsis(if T::Q15 {
                    "arm_fir_interpolate_q15 by 2 per channel"
                } else {
                    "arm_fir_interpolate_f32 by 2 per channel"
                }),
                false,
                true,
            ),
            Impl::Volk => simd_composed(
                "volk_32fc_32f_dot_prod_32fc_a per output as GNU Radio's interp_fir_filter_ccf calls it (the opponent of fir_interpolate), the history in front of the input as in GNU Radio's buffer",
                "volk_32fc_s32fc_x2_rotator2_32fc (the opponent of rotate)",
            ),
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if self.entry == BiquadEntry::Scalar || T::Q15 {
            return &[];
        }
        &[
            "volk_32fc_32f_dot_prod_32fc",
            "volk_32fc_s32fc_x2_rotator2_32fc",
        ]
    }
}

// ---------------------------------------------------------------------------------------------
// fm_demod

/// `fm_demod` of `n` samples (see the module documentation).
pub(crate) struct FmDemodK<T: FusedSample> {
    input: Aligned<T>,
    /// The previous sample of the composed opponent (zero), then the input.
    opponent_input: Aligned<T>,
    out: Aligned<T::Real>,
    scratch: Vec<T::Real>,
    entry: BiquadEntry,
}

impl<T: FusedSample> FmDemodK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        // The frequency-modulated carrier of `quad_demod`.
        let mut phase = 0.0f64;
        let mut input = Aligned::<T>::skewed(layout.n, layout.skew(std::mem::size_of::<T>()));
        for s in input.iter_mut() {
            phase += 0.6 * f64::from(rng.unit());
            *s = T::carrier(phase);
        }
        let size = std::mem::size_of::<T>();
        let mut opponent_input = Aligned::<T>::skewed(layout.n + 1, layout.skew_before(size, 1));
        opponent_input[1..].copy_from_slice(&input);
        FmDemodK {
            input,
            opponent_input,
            out: Aligned::skewed(layout.n, layout.skew(std::mem::size_of::<T::Real>())),
            scratch: vec![T::Real::default(); layout.n],
            entry,
        }
    }

    fn state() -> (QuadDemodState<T>, DeemphasisState<T::Real>) {
        (
            QuadDemodState::<T>::new(),
            DeemphasisState::new(DEEMPH_TAU, Rate::hz(DEEMPH_FS as u64).expect("rate"))
                .expect("deemphasis"),
        )
    }
}

#[inline(never)]
fn fm_demod<T: ComplexSample, B: FmDemod<T>>(
    backend: &B,
    quad: &mut QuadDemodState<T>,
    deemph: &mut DeemphasisState<T::Real>,
    input: &[T],
    out: &mut [T::Real],
    scratch: &mut [T::Real],
    gain: T::Real,
) {
    let _ = black_box(backend.fm_demod(quad, deemph, black_box(input), out, scratch, gain));
}

impl<T: FusedSample> Kernel for FmDemodK<T>
where
    Sdrk: FmDemod<T>,
    Scalar: FmDemod<T>,
    Reference: FmDemod<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        let (mut quad, mut deemph) = Self::state();
        let mut opponent = match which {
            Impl::VolkGeneric => Some(T::fm_opponent(self.out.len()).expect("opponent")),
            Impl::Volk | Impl::Kfr | Impl::Sleef => {
                Some(T::simd_fm(which, self.out.len()).expect("opponent"))
            }
            _ => None,
        };
        for _ in 0..k {
            match which {
                Impl::VolkGeneric | Impl::Volk | Impl::Kfr | Impl::Sleef => {
                    let f = opponent.as_mut().expect("opponent");
                    f(black_box(&self.opponent_input), &mut self.out);
                }
                Impl::Ours => fm_demod(
                    &Sdrk,
                    &mut quad,
                    &mut deemph,
                    &self.input,
                    &mut self.out,
                    &mut self.scratch,
                    T::gain(),
                ),
                Impl::Scalar => fm_demod(
                    &Scalar,
                    &mut quad,
                    &mut deemph,
                    &self.input,
                    &mut self.out,
                    &mut self.scratch,
                    T::gain(),
                ),
                other => unreachable!("fm_demod has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        if which == Impl::VolkGeneric {
            return self.opponent_accuracy();
        }
        // The composed SIMD opponents run the filter of ours: they are compared with
        // the reference of ours, without the first output (the phase difference to the zero
        // sample in front).
        let skip = usize::from(matches!(which, Impl::Volk | Impl::Kfr | Impl::Sleef));
        let (mut quad, mut deemph) = Self::state();
        let mut want = vec![T::Real::default(); self.out.len()];
        let mut scratch = vec![T::Real::default(); self.out.len()];
        Reference
            .fm_demod(
                &mut quad,
                &mut deemph,
                &self.input,
                &mut want,
                &mut scratch,
                T::gain(),
            )
            .expect("reference");
        snr_db(
            &T::real_values(&want[skip..]),
            &T::real_values(&self.out[skip..]),
        )
    }

    fn supports(&self, which: Impl) -> bool {
        match (self.entry, which) {
            (_, Impl::Scalar) | (BiquadEntry::Simd, Impl::Ours) => true,
            (BiquadEntry::Simd, Impl::Volk | Impl::Kfr | Impl::Sleef) => {
                T::simd_fm(which, 0).is_some()
            }
            (BiquadEntry::Scalar, Impl::VolkGeneric) => T::fm_opponent(0).is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::VolkGeneric => composed(
                describe_volk_generic(
                    "volk_32fc_x2_multiply_conjugate_32fc_generic and volk_32fc_s32f_atan2_32f_generic",
                ),
                "GNU Radio fm_deemph (iir_filter_ffd with the bilinear taps of fm_emph.py)",
                true,
                false,
            ),
            Impl::Volk => simd_composed(
                "volk_32fc_x2_multiply_conjugate_32fc + volk_32fc_s32f_atan2_32f (the opponent of quad_demod)",
                fm_deemph_kfr(),
            ),
            Impl::Kfr => simd_composed(
                describe_kfr_ops("carg(a * cconj(b)) * gain (the opponent of quad_demod)"),
                fm_deemph_kfr(),
            ),
            Impl::Sleef if quad_sleef_kfr() => simd_composed(
                describe_sleef(
                    "atan2f_u10 of the conjugate product of KFR 7.2.0 (a * cconj(b), benches/refs/kfr-ops.cpp), * gain (the opponent of quad_demod)",
                ),
                fm_deemph_kfr(),
            ),
            Impl::Sleef => simd_composed(
                describe_sleef(
                    "atan2f_u10 of the conjugate product of VOLK's dispatch (volk_32fc_x2_multiply_conjugate_32fc), * gain (the opponent of quad_demod)",
                ),
                fm_deemph_kfr(),
            ),
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if self.entry == BiquadEntry::Scalar || T::Q15 {
            return &[];
        }
        &[
            "volk_32fc_x2_multiply_conjugate_32fc",
            "volk_32fc_s32f_atan2_32f",
        ]
    }
}

/// The de-emphasis part of the composed SIMD opponents of `fm_demod`: the opponent of
/// `deemphasis` with the `alpha` of ours.
fn fm_deemph_kfr() -> String {
    format!(
        "{} with alpha = {} of ours (the opponent of deemphasis)",
        describe_kfr_iir1("[alpha, 0, 0; alpha - 1, 0]"),
        deemph_alpha()
    )
}

impl<T: FusedSample> FmDemodK<T> {
    /// The SNR of the composed opponent against its own model in `f64`: the phase difference of
    /// the samples, then GNU Radio's filter with its taps (the filter is not ours: it has the
    /// zero of the bilinear transform). The first output, the difference to the zero sample in
    /// front, is left out.
    fn opponent_accuracy(&self) -> f64 {
        let x = T::values(&self.opponent_input);
        let angle: Vec<f32> = x
            .as_chunks::<2>()
            .0
            .windows(2)
            .map(|w| {
                let (b, a) = (w[0], w[1]);
                let re = a[0] * b[0] + a[1] * b[1];
                let im = a[1] * b[0] - a[0] * b[1];
                im.atan2(re) as f32
            })
            .collect();
        let want = gr_deemph_model(gr_deemph().expect("gnuradio").taps(), &angle);
        let got = T::real_values(&self.out);
        snr_db(&want[1..], &got[1..])
    }
}
