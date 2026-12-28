//! The entries of the recursions of one pole: `dc_block`, `dc_block_real`, `deemphasis` and
//! `preemph_limit`.

use std::hint::black_box;

use cref_sys::{GrFmDeemph, LiquidDcBlocker, LiquidDcBlockerCrcf};
use sdrk_core::Reference;
use sdrk_kernels::kernels::demod::{
    DcBlock, DcBlockReal, DcBlockRealState, DcBlockState, Deemphasis, DeemphasisState,
};
use sdrk_kernels::kernels::preemph_limit::{PreemphLimit, PreemphLimitState};
use sdrk_kernels::{C32, CQ15, ComplexSample, Q15, Rate, Scalar, Sdrk};

use super::{
    Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32, RealNoise, c32_pairs, c32_pairs_ref, c32s,
    cq15s, describe_kfr_iir1, planar_of, snr_db,
};

/// `dc_block_real` (`f32`: the `f64` block scan of the SIMD backend, for which no SIMD library
/// has an equivalent, so the entry is `info` against our scalar), `dc_block_real_q15` (the
/// scalar through the facade, `info`) and `dc_block_real_scalar` (our scalar against
/// liquid-dsp's DC blocker, the same pole and zero in direct form II, on the same input).
pub(crate) struct DcBlockRealK<T: RealNoise> {
    input: Aligned<T>,
    out: Aligned<T>,
    entry: BiquadEntry,
}

/// liquid-dsp's real DC blocker with SDRk's pole `r` (`alpha = 1 - r` is exact in `f32` for
/// `0.5 <= r < 1`) and gain 1.
fn liquid_dc_real(r: f32) -> Option<LiquidDcBlocker> {
    let mut q = LiquidDcBlocker::new(1.0 - r)?;
    q.set_scale(1.0);
    Some(q)
}

/// The complex variant of [`liquid_dc_real`].
fn liquid_dc_complex(r: f32) -> Option<LiquidDcBlockerCrcf> {
    let mut q = LiquidDcBlockerCrcf::new(1.0 - r)?;
    q.set_scale(1.0);
    Some(q)
}

/// The DC blocker `y[n] = x[n] - x[n-1] + r y[n-1]` in `f64` from rest (`stride` interleaved
/// components): the accuracy model of every `f32`/`C32` implementation of the `dc_block`
/// entries, as the golden of the accuracy policy.
fn dc_block_model(r: f32, x: &[f32], stride: usize) -> Vec<f64> {
    let r = f64::from(r);
    let mut y = vec![0.0f64; x.len()];
    for c in 0..stride {
        let (mut xp, mut yp) = (0.0f64, 0.0f64);
        for i in (c..x.len()).step_by(stride) {
            let v = f64::from(x[i]) - xp + r * yp;
            y[i] = v;
            xp = f64::from(x[i]);
            yp = v;
        }
    }
    y
}

/// The implementations of the `dc_block`/`deemphasis` entries: our kernel and scalar for the
/// facade entries, our scalar and `reference` (where this build has it) for a scalar entry.
fn recursion_supports(entry: BiquadEntry, which: Impl, reference: Impl, has: bool) -> bool {
    match (entry, which) {
        (BiquadEntry::Simd, Impl::Ours) | (_, Impl::Scalar) => true,
        (BiquadEntry::Scalar, w) if w == reference => has,
        _ => false,
    }
}

impl<T: RealNoise> DcBlockRealK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut input = Aligned::<T>::skewed(layout.n, layout.skew(core::mem::size_of::<T>()));
        for s in input.iter_mut() {
            *s = T::noise(rng, 0.2, 0.3);
        }
        DcBlockRealK {
            input,
            out: Aligned::skewed(layout.n, layout.skew(core::mem::size_of::<T>())),
            entry,
        }
    }

    fn state() -> DcBlockRealState<T> {
        DcBlockRealState::new(T::pole()).expect("dc_block_real")
    }
}

#[inline(never)]
fn dc_block_real<T: sdrk_core::RealSample, B: DcBlockReal<T>>(
    backend: &B,
    state: &mut DcBlockRealState<T>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.dc_block_real(state, black_box(input), out));
}

impl<T: RealNoise> Kernel for DcBlockRealK<T>
where
    Sdrk: DcBlockReal<T>,
    Scalar: DcBlockReal<T>,
    Reference: DcBlockReal<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        let mut liquid = T::as_f32(&[T::pole()])
            .filter(|_| which == Impl::Liquid)
            .and_then(|r| liquid_dc_real(r[0]));
        let mut kfr = T::as_f32(&[T::pole()])
            .filter(|_| which == Impl::Kfr)
            .and_then(|r| kfr_dc_block(r[0]));
        for _ in 0..k {
            match which {
                Impl::Ours => dc_block_real(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => dc_block_real(&Scalar, &mut state, &self.input, &mut self.out),
                // KFR's one-section `iir`.
                Impl::Kfr => {
                    let input = T::as_f32(&self.input).expect("f32");
                    let out = T::as_f32_mut(&mut self.out).expect("f32");
                    kfr.as_mut().expect("kfr").run(black_box(input), out);
                }
                Impl::Liquid => {
                    let input = T::as_f32(&self.input).expect("f32");
                    let out = T::as_f32_mut(&mut self.out).expect("f32");
                    liquid
                        .as_mut()
                        .expect("liquid")
                        .execute_block(black_box(input), out);
                }
                other => unreachable!("dc_block_real has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let got: Vec<f64> = self.out.iter().map(|v| v.as_f64()).collect();
        if let (Some(x), Some(r)) = (T::as_f32(&self.input), T::as_f32(&[T::pole()])) {
            return snr_db(&dc_block_model(r[0], x, 1), &got);
        }
        let mut want = vec![self.out[0]; self.out.len()];
        let _ = Reference.dc_block_real(&mut Self::state(), &self.input, &mut want);
        let want: Vec<f64> = want.iter().map(|v| v.as_f64()).collect();
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return self.entry == BiquadEntry::Simd
                && T::as_f32(&[T::pole()]).is_some_and(|r| kfr_dc_block(r[0]).is_some());
        }
        let has = T::as_f32(&[T::pole()]).is_some_and(|r| liquid_dc_real(r[0]).is_some());
        recursion_supports(self.entry, which, Impl::Liquid, has)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_iir1("[1, -1, 0; -r, 0]"),
            Impl::Scalar => "sdrk scalar",
            Impl::Liquid => {
                "liquid-dsp 1.8.3 iirfilt_rrrf_create_dc_blocker (direct form II, portable dot product, -O3)"
            }
            _ => "sdrk",
        }
    }
}

/// `deemphasis` (`f32`: the `f64` block scan of the SIMD backend, `info` against our scalar;
/// `Q15`: the scalar through the facade, `info`) and `deemphasis_scalar` (our scalar
/// against the IIR loop of GNU Radio's `fm_deemph` with the same time constant: a first-order
/// filter with one more tap, the zero of the bilinear transform, so the work per sample is
/// comparable but the filter is not the same). The input is noise of 0.5, the time constant
/// 75 us at 48 kHz (`alpha` about 0.24).
pub(crate) struct DeemphasisK<T: RealNoise> {
    input: Aligned<T>,
    out: Aligned<T>,
    entry: BiquadEntry,
}

/// The sample rate and time constant of the `deemphasis` entries.
pub(crate) const DEEMPH_FS: f64 = 48_000.0;

/// See [`DEEMPH_FS`].
pub(crate) const DEEMPH_TAU: f64 = 75e-6;

/// GNU Radio's `fm_deemph` for the entries.
pub(crate) fn gr_deemph() -> Option<GrFmDeemph> {
    GrFmDeemph::new(DEEMPH_FS, DEEMPH_TAU)
}

/// The one-pole `y = y + alpha (x - y)` in `f64` from rest with the `f32` `alpha` of the state:
/// the accuracy model of our `f32` implementations.
fn deemphasis_model(alpha: f32, x: &[f32]) -> Vec<f64> {
    let a = f64::from(alpha);
    let mut y = 0.0f64;
    x.iter()
        .map(|&v| {
            y += a * (f64::from(v) - y);
            y
        })
        .collect()
}

/// GNU Radio's filter `y = b0 x + b1 x1 + a1 y1` in `f64` from rest with its own (double) taps:
/// the accuracy model of [`Impl::GnuRadio`].
pub(crate) fn gr_deemph_model(taps: [f64; 3], x: &[f32]) -> Vec<f64> {
    let [b0, b1, a1] = taps;
    let (mut x1, mut y1) = (0.0f64, 0.0f64);
    x.iter()
        .map(|&v| {
            let v = f64::from(v);
            let y = b0 * v + b1 * x1 + a1 * y1;
            x1 = v;
            y1 = y;
            y
        })
        .collect()
}

impl<T: RealNoise> DeemphasisK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut input = Aligned::<T>::skewed(layout.n, layout.skew(core::mem::size_of::<T>()));
        for s in input.iter_mut() {
            *s = T::noise(rng, 0.5, 0.0);
        }
        DeemphasisK {
            input,
            out: Aligned::skewed(layout.n, layout.skew(core::mem::size_of::<T>())),
            entry,
        }
    }

    fn state() -> DeemphasisState<T> {
        DeemphasisState::new(DEEMPH_TAU, Rate::hz(DEEMPH_FS as u64).expect("rate"))
            .expect("deemphasis")
    }

    /// KFR's one-section `iir` of the one-pole `y = alpha x + (1 - alpha) y1` with the `f32`
    /// `alpha` of our state; `None` for `Q15` or without KFR.
    pub(crate) fn kfr() -> Option<cref_sys::KfrIir1> {
        let alpha = *T::as_f32(&[Self::state().alpha()])?.first()?;
        cref_sys::KfrIir1::new([alpha, 0.0, 0.0, alpha - 1.0, 0.0])
    }
}

#[inline(never)]
fn deemphasis<T: sdrk_core::RealSample, B: Deemphasis<T>>(
    backend: &B,
    state: &mut DeemphasisState<T>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.deemphasis(state, black_box(input), out));
}

impl<T: RealNoise> Kernel for DeemphasisK<T>
where
    Sdrk: Deemphasis<T>,
    Scalar: Deemphasis<T>,
    Reference: Deemphasis<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        let mut gr = (which == Impl::GnuRadio).then(gr_deemph).flatten();
        let mut kfr = (which == Impl::Kfr).then(Self::kfr).flatten();
        for _ in 0..k {
            match which {
                Impl::Ours => deemphasis(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => deemphasis(&Scalar, &mut state, &self.input, &mut self.out),
                // KFR's one-section `iir`.
                Impl::Kfr => {
                    let input = T::as_f32(&self.input).expect("f32");
                    let out = T::as_f32_mut(&mut self.out).expect("f32");
                    kfr.as_mut().expect("kfr").run(black_box(input), out);
                }
                Impl::GnuRadio => {
                    let input = T::as_f32(&self.input).expect("f32");
                    let out = T::as_f32_mut(&mut self.out).expect("f32");
                    gr.as_mut().expect("gnuradio").work(black_box(input), out);
                }
                other => unreachable!("deemphasis has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let got: Vec<f64> = self.out.iter().map(|v| v.as_f64()).collect();
        if let Some(x) = T::as_f32(&self.input) {
            let want = if which == Impl::GnuRadio {
                gr_deemph_model(gr_deemph().expect("gnuradio").taps(), x)
            } else {
                let alpha = Self::state().alpha();
                deemphasis_model(
                    *T::as_f32(&[alpha]).expect("f32").first().expect("alpha"),
                    x,
                )
            };
            return snr_db(&want, &got);
        }
        let mut want = vec![self.out[0]; self.out.len()];
        let _ = Reference.deemphasis(&mut Self::state(), &self.input, &mut want);
        let want: Vec<f64> = want.iter().map(|v| v.as_f64()).collect();
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return self.entry == BiquadEntry::Simd && Self::kfr().is_some();
        }
        let has = T::as_f32(&self.input).is_some() && gr_deemph().is_some();
        recursion_supports(self.entry, which, Impl::GnuRadio, has)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_iir1("[alpha, 0, 0; alpha - 1, 0]"),
            Impl::Scalar => "sdrk scalar",
            Impl::GnuRadio => {
                "GNU Radio fm_deemph: iir_filter_ffd with the bilinear taps of fm_emph.py (double taps and accumulator, generic compiler flags)"
            }
            _ => "sdrk",
        }
    }
}

/// `preemph_limit` (`f32`) and `preemph_limit_q15` (`Q15`): the scalar through the facade,
/// `info` against our own scalar (the kernel is not accelerated: the pre-emphasis and the
/// envelope are recursions over the previous sample). The workload follows the golden case
/// `limit_f32`: 4096 samples at 48 kHz, pre-emphasis of 50 us, limit 0.5, hold 20 ms, release
/// 200 ms, quiet noise (the limiter idles) with two tone bursts above the limit (attack, hold,
/// release), so that all three limiter states are visited. The Q15 input is the same signal
/// quantised. `preemph_limit_scalar` and `preemph_limit_q15_scalar` run the scalar on the same
/// workload.
pub(crate) struct PreemphK<T: RealNoise> {
    input: Aligned<T>,
    out: Aligned<T>,
}

impl<T: RealNoise> PreemphK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let n = layout.n;
        let mut input = Aligned::<T>::skewed(n, layout.skew(core::mem::size_of::<T>()));
        for (i, s) in input.iter_mut().enumerate() {
            let burst =
                (n / 8..n / 8 + n / 4).contains(&i) || (5 * n / 8..11 * n / 16).contains(&i);
            let tone = if burst {
                0.9 * (2.0 * core::f64::consts::PI * 3000.0 / 48_000.0 * i as f64).sin()
            } else {
                0.0
            };
            // `noise` with amplitude 0 and offset `v` is the quantisation of `v`.
            let v = (tone + f64::from(rng.unit()) * 0.05) as f32;
            *s = T::noise(rng, 0.0, v);
        }
        PreemphK {
            input,
            out: Aligned::skewed(n, layout.skew(core::mem::size_of::<T>())),
        }
    }

    fn state() -> PreemphLimitState<T> {
        let coefs = sdrk_blocks::design::preemphasis_coefs(50e-6, 48_000.0).expect("preemphasis");
        PreemphLimitState::new(coefs, 0.5, 0.02, 0.2, Rate::hz(48_000).expect("rate"))
            .expect("preemph_limit")
    }
}

#[inline(never)]
fn preemph_limit<T: sdrk_core::RealSample, B: PreemphLimit<T>>(
    backend: &B,
    state: &mut PreemphLimitState<T>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.preemph_limit(state, black_box(input), out));
}

impl<T: RealNoise> Kernel for PreemphK<T>
where
    Sdrk: PreemphLimit<T>,
    Scalar: PreemphLimit<T>,
    Reference: PreemphLimit<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        for _ in 0..k {
            match which {
                Impl::Ours => preemph_limit(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => preemph_limit(&Scalar, &mut state, &self.input, &mut self.out),
                other => unreachable!("preemph_limit has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let mut want = vec![self.out[0]; self.out.len()];
        let _ = Reference.preemph_limit(&mut Self::state(), &self.input, &mut want);
        let want: Vec<f64> = want.iter().map(|v| v.as_f64()).collect();
        let got: Vec<f64> = self.out.iter().map(|v| v.as_f64()).collect();
        snr_db(&want, &got)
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

/// A complex sample for the `dc_block` measurements.
pub(crate) trait DcNoise: ComplexSample {
    /// Noise of the given amplitude as a fraction of full scale, plus the offset `(0.3, -0.2)`.
    fn noise(rng: &mut Pcg32, amplitude: f32) -> Self;
    /// The pole `0.999`.
    fn pole() -> Self::Real;
    /// The components as f64.
    fn flat(x: &[Self]) -> Vec<f64>;
    /// The pole as `f32` (the value of [`DcNoise::pole`] for `C32`; unused for `CQ15`).
    fn pole_f32() -> f32;
    /// `x` as interleaved `f32` pairs if `Self` is `C32`.
    fn as_f32(x: &[Self]) -> Option<&[[f32; 2]]>;
    /// `x` as interleaved `f32` pairs if `Self` is `C32`.
    fn as_f32_mut(x: &mut [Self]) -> Option<&mut [[f32; 2]]>;
}

impl DcNoise for C32 {
    fn noise(rng: &mut Pcg32, amplitude: f32) -> Self {
        C32::new(rng.unit() * amplitude + 0.3, rng.unit() * amplitude - 0.2)
    }

    fn pole() -> f32 {
        0.999
    }

    fn flat(x: &[Self]) -> Vec<f64> {
        c32s(x)
    }

    fn pole_f32() -> f32 {
        0.999
    }

    fn as_f32(x: &[Self]) -> Option<&[[f32; 2]]> {
        Some(c32_pairs_ref(x))
    }

    fn as_f32_mut(x: &mut [Self]) -> Option<&mut [[f32; 2]]> {
        Some(c32_pairs(x))
    }
}

impl DcNoise for CQ15 {
    fn noise(rng: &mut Pcg32, amplitude: f32) -> Self {
        CQ15 {
            re: <Q15 as RealNoise>::noise(rng, amplitude, 0.3),
            im: <Q15 as RealNoise>::noise(rng, amplitude, -0.2),
        }
    }

    fn pole() -> Q15 {
        Q15(32_735)
    }

    fn flat(x: &[Self]) -> Vec<f64> {
        cq15s(x, 1.0)
    }

    fn pole_f32() -> f32 {
        0.999
    }

    fn as_f32(_: &[Self]) -> Option<&[[f32; 2]]> {
        None
    }

    fn as_f32_mut(_: &mut [Self]) -> Option<&mut [[f32; 2]]> {
        None
    }
}

/// `dc_block` (`C32`: the `f64` block scan of the SIMD backend, `info` against our scalar;
/// `CQ15`: the scalar through the facade, `info`) and `dc_block_scalar` (our scalar
/// against liquid-dsp's complex DC blocker on the same input).
pub(crate) struct DcBlockK<T: DcNoise> {
    input: Aligned<T>,
    out: Aligned<T>,
    entry: BiquadEntry,
    /// The planar `re` and `im` of a `C32` input for KFR (prepared once, not counted, as for the
    /// biquads), and KFR's planar outputs; empty for `CQ15`.
    planar_in: [Aligned<f32>; 2],
    planar_out: [Aligned<f32>; 2],
}

/// KFR's one-section `iir` of the DC blocker with the pole `r` (`y = x - x1 + r y1`).
fn kfr_dc_block(r: f32) -> Option<cref_sys::KfrIir1> {
    cref_sys::KfrIir1::new([1.0, -1.0, 0.0, -r, 0.0])
}

impl<T: DcNoise> DcBlockK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut input = Aligned::<T>::skewed(layout.n, layout.skew(core::mem::size_of::<T>()));
        for s in input.iter_mut() {
            *s = T::noise(rng, 0.2);
        }
        let (planar_in, planar_out) = match T::as_f32(&input) {
            Some(x) => {
                let (re, im) = planar_of(layout.n, layout.skew(4), x.iter().map(|v| (v[0], v[1])));
                (
                    [re, im],
                    [
                        Aligned::skewed(layout.n, layout.skew(4)),
                        Aligned::skewed(layout.n, layout.skew(4)),
                    ],
                )
            }
            None => (
                [Aligned::new(0), Aligned::new(0)],
                [Aligned::new(0), Aligned::new(0)],
            ),
        };
        DcBlockK {
            input,
            out: Aligned::skewed(layout.n, layout.skew(core::mem::size_of::<T>())),
            entry,
            planar_in,
            planar_out,
        }
    }

    fn state() -> DcBlockState<T> {
        DcBlockState::new(T::pole()).expect("dc_block")
    }
}

#[inline(never)]
fn dc_block<T: ComplexSample, B: DcBlock<T>>(
    backend: &B,
    state: &mut DcBlockState<T>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.dc_block(state, black_box(input), out));
}

impl<T: DcNoise> Kernel for DcBlockK<T>
where
    Sdrk: DcBlock<T>,
    Scalar: DcBlock<T>,
    Reference: DcBlock<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        let mut liquid = T::as_f32(&self.input)
            .filter(|_| which == Impl::Liquid)
            .and_then(|_| liquid_dc_complex(T::pole_f32()));
        let mut kfr = (which == Impl::Kfr)
            .then(|| [kfr_dc_block(T::pole_f32()), kfr_dc_block(T::pole_f32())]);
        for _ in 0..k {
            match which {
                Impl::Ours => dc_block(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => dc_block(&Scalar, &mut state, &self.input, &mut self.out),
                // KFR's one-section `iir` on the planar `re` and `im`.
                Impl::Kfr => {
                    for ((f, i), o) in kfr
                        .as_mut()
                        .expect("kfr")
                        .iter_mut()
                        .zip(&self.planar_in)
                        .zip(&mut self.planar_out)
                    {
                        f.as_mut().expect("kfr").run(black_box(i), o);
                        black_box(&*o);
                    }
                }
                Impl::Liquid => {
                    let input = T::as_f32(&self.input).expect("cf32");
                    let out = T::as_f32_mut(&mut self.out).expect("cf32");
                    liquid
                        .as_mut()
                        .expect("liquid")
                        .execute_block(black_box(input), out);
                }
                other => unreachable!("dc_block has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        if let Some(x) = T::as_f32(&self.input) {
            let x: &[f32] = x.as_flattened();
            let got: Vec<f64> = if which == Impl::Kfr {
                self.planar_out[0]
                    .iter()
                    .zip(self.planar_out[1].iter())
                    .flat_map(|(&r, &i)| [f64::from(r), f64::from(i)])
                    .collect()
            } else {
                T::flat(&self.out)
            };
            return snr_db(&dc_block_model(T::pole_f32(), x, 2), &got);
        }
        let mut want = vec![self.out[0]; self.out.len()];
        let _ = Reference.dc_block(&mut Self::state(), &self.input, &mut want);
        snr_db(&T::flat(&want), &T::flat(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return self.entry == BiquadEntry::Simd
                && T::as_f32(&self.input).is_some()
                && kfr_dc_block(T::pole_f32()).is_some();
        }
        let has = T::as_f32(&self.input).is_some() && liquid_dc_complex(T::pole_f32()).is_some();
        recursion_supports(self.entry, which, Impl::Liquid, has)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_iir1(
                "[1, -1, 0; -r, 0] on the planar re and im (two calls), the planar copies prepared once",
            ),
            Impl::Scalar => "sdrk scalar",
            Impl::Liquid => {
                "liquid-dsp 1.8.3 iirfilt_crcf_create_dc_blocker (direct form II, portable dot product, -O3)"
            }
            _ => "sdrk",
        }
    }
}
