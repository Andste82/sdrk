//! The scalar entries of the fused kernels (O6c step 3, IO6-11): `ddc`, `duc` and `fm_demod`
//! of `C32` and `CQ15`.
//!
//! | entry | measured | comparison |
//! | --- | --- | --- |
//! | `ddc_scalar`, `ddc_cq15_scalar` | our scalar | our scalar (`info`, ratio 1) |
//! | `duc_scalar`, `duc_cq15_scalar` | our scalar | our scalar (`info`, ratio 1) |
//! | `fm_demod_scalar`, `fm_demod_cq15_scalar` | our scalar | our scalar (`info`, ratio 1) |
//!
//! The fused kernels are chains of single kernels (`rotate` and `fir_decimate`, `fir_interpolate`
//! and `rotate`, `quad_demod` and `deemphasis`; [`sdrk::fused`]); no library has the fused
//! chain as one function, and their parts are judged by the scalar entries of the single kernels
//! against their libraries. These entries give the fused scalar code its gain of the
//! vectorisation (`avx2-novec`, `neon-novec`) and its cycles on the microcontroller proxy
//! `scalar-a72`, as information.
//!
//! The workloads are those of the single entries: `ddc` mixes noise of 0.9 by the oscillator of
//! `rotate` (`NCO_INCREMENT`) and decimates it by 10 with the 127 taps of `fir_decimate` (`n`
//! input samples); `duc` interpolates noise of 0.9 by 2 with the 128 taps of `fir_interpolate`
//! and mixes the `n` outputs by the same oscillator; `fm_demod` demodulates the
//! frequency-modulated carrier of `quad_demod` (gain 1, `Q15::MAX` for `CQ15`) and de-emphasises
//! it with the 75 us of the `deemphasis` entries at 48 kHz (`n` samples).

use std::hint::black_box;

use sdrk::kernels::decim::FirDecimState;
use sdrk::kernels::demod::{DeemphasisState, QuadDemodState};
use sdrk::kernels::fused::{Ddc, Duc, FmDemod};
use sdrk::kernels::interp::FirInterpState;
use sdrk::kernels::mix::Nco;
use sdrk::{C32, CQ15, ComplexSample, Q15, Rate, Scalar, Sdrk};
use sdrk_core::Reference;

use super::fir_family::FamSample;
use super::{
    Aligned, DECIM, DECIM_TAPS, DEEMPH_FS, DEEMPH_TAU, INTERP, INTERP_TAPS, Impl, Kernel, Layout,
    NCO_INCREMENT, Pcg32, snr_db,
};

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
}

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
}

/// The decimator of `ddc`.
type Decim<T> = FirDecimState<T, Vec<<T as ComplexSample>::Real>, Vec<T>>;
/// The interpolator of `duc`.
type Interp<T> = FirInterpState<T, Vec<<T as ComplexSample>::Real>, Vec<T>>;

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
}

impl<T: FusedSample> DdcK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let size = std::mem::size_of::<T>();
        let (taps, input) = T::draw(rng, DECIM_TAPS, layout.n, layout.skew(size));
        DdcK {
            taps,
            input,
            out: Aligned::skewed(layout.n.div_ceil(DECIM), layout.skew(size)),
            scratch: vec![T::default(); layout.n],
        }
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
        for _ in 0..k {
            match which {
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
        complex_snr(&want[..p.produced], &self.out[..p.produced])
    }

    fn supports(&self, which: Impl) -> bool {
        matches!(which, Impl::Ours | Impl::Scalar)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

// ---------------------------------------------------------------------------------------------
// duc

/// `duc` into `n` output samples (see the module documentation).
pub(crate) struct DucK<T: FusedSample> {
    taps: Vec<T::Real>,
    input: Aligned<T>,
    out: Aligned<T>,
    scratch: Vec<T>,
}

impl<T: FusedSample> DucK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let size = std::mem::size_of::<T>();
        let (taps, input) = T::draw(rng, INTERP_TAPS, layout.n / INTERP, layout.skew(size));
        DucK {
            taps,
            input,
            out: Aligned::skewed(layout.n, layout.skew(size)),
            scratch: vec![T::default(); layout.n],
        }
    }

    fn state(&self) -> (Interp<T>, Nco) {
        let hist = vec![T::default(); self.taps.len().div_ceil(INTERP)];
        (
            FirInterpState::new(self.taps.clone(), hist, INTERP).expect("taps"),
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
        for _ in 0..k {
            match which {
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
        matches!(which, Impl::Ours | Impl::Scalar)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

// ---------------------------------------------------------------------------------------------
// fm_demod

/// `fm_demod` of `n` samples (see the module documentation).
pub(crate) struct FmDemodK<T: FusedSample> {
    input: Aligned<T>,
    out: Aligned<T::Real>,
    scratch: Vec<T::Real>,
}

impl<T: FusedSample> FmDemodK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        // The frequency-modulated carrier of `quad_demod`.
        let mut phase = 0.0f64;
        let mut input = Aligned::<T>::skewed(layout.n, layout.skew(std::mem::size_of::<T>()));
        for s in input.iter_mut() {
            phase += 0.6 * f64::from(rng.unit());
            *s = T::carrier(phase);
        }
        FmDemodK {
            input,
            out: Aligned::skewed(layout.n, layout.skew(std::mem::size_of::<T::Real>())),
            scratch: vec![T::Real::default(); layout.n],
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
        for _ in 0..k {
            match which {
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
        snr_db(&T::real_values(&want), &T::real_values(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        matches!(which, Impl::Ours | Impl::Scalar)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}
