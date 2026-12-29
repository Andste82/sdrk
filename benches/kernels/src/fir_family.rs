//! The FIR family entries that compare with CMSIS-DSP and the `CQ15` entries of the FIR
//! family.
//!
//! - `fir_cq15`, `fir_decimate_cq15`, `fir_interpolate_cq15`, `resample_cq15`: our kernel
//!   through the facade against our scalar. No SIMD library has a `CQ15` FIR with real `Q15`
//!   taps on our levels (VOLK's 16-bit dot product takes complex taps and saturates in 16 bits),
//!   so they are information and the branch is judged by its efficiency (R006).
//! - `<kernel>_scalar` of `fir`, `fir_decimate`, `fir_interpolate`, `resample` (C32 and CQ15),
//!   `fir_interpolate_real` and `resample_real` (f32 and Q15): our scalar against CMSIS-DSP
//!   1.18.0 generic C (`arm_fir_*`), compiled for the level.
//!
//! The work of CMSIS-DSP, per output sample:
//!
//! - complex signals: CMSIS-DSP filters real signals, so it runs twice, on the planar `re` and
//!   `im` of the same input (the same filter with real taps on I and Q, the same multiplies and
//!   adds); the deinterleaving is done once at preparation and not counted (the best case for
//!   CMSIS-DSP);
//! - `fir`: `arm_fir_*` on the `n` input samples (`n` outputs);
//! - `fir_decimate` by 10: `arm_fir_decimate_*` on the largest multiple of 10 not above `n`
//!   (409 outputs for 4096 input samples, ours produces 410: CMSIS-DSP does 0.2 % less);
//! - `fir_interpolate` by 2: `arm_fir_interpolate_*` by 2 on `n / 2` samples (`n` outputs, the
//!   64-tap branch dot product per output of ours);
//! - `resample` by 3/2: CMSIS-DSP has no rational resampler. `arm_fir_interpolate_*` by 3 on
//!   `n / 3` samples gives `n - 1` outputs of the same 192 taps, each a 64-tap branch dot
//!   product, the work of one output of ours; the selection of every second output (ours
//!   skips the others) is not part of it. The comparison is per output sample, information
//!   next to liquid-dsp.
//!
//! `resample_scalar` and `resample_real_scalar` are judged against liquid-dsp 1.8.3's
//! rational-rate resamplers `rresamp_crcf` / `rresamp_rrrf` with the portable dot product:
//! `rresamp_*_create(3, 2, 32, h)` with the same 192 taps, `Q = 2` inputs to `P = 3`
//! outputs per block, a filter bank of three 64-tap branches over liquid's window buffer, from
//! zero history. 1365 blocks give 4095 of the 4096 outputs of ours (0.02 % less work).

use std::hint::black_box;

use cref_sys::cmsis_dsp::{
    CmsisFirDecimateF32, CmsisFirDecimateQ15, CmsisFirF32, CmsisFirInterpolateF32,
    CmsisFirInterpolateQ15, CmsisFirQ15,
};
use sdrk_core::Reference;
use sdrk_kernels::kernels::decim::work_len;
use sdrk_kernels::kernels::decim::{
    FirDecimState, FirDecimate, Resample, ResampleReal, ResampleRealState, ResampleState,
};
use sdrk_kernels::kernels::filter::{Fir, FirState};
use sdrk_kernels::kernels::interp::{
    FirInterpRealState, FirInterpState, FirInterpolate, FirInterpolateReal,
};
use sdrk_kernels::{C32, CQ15, ComplexSample, Q15, Scalar, Sdrk};
use volk_sys::lv_32fc_t;

use super::{
    Aligned, Impl, Kernel, LEAD, Layout, Pcg32, RealNoise, SquelchSample, c32s, describe_cmsis,
    noise_c32, snr_db, taps,
};

/// The filter of a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `fir`, 64 taps.
    Fir,
    /// `fir_decimate` by 10, 127 taps.
    Decimate,
    /// `fir_interpolate` by 2, 128 taps (64 per branch).
    Interpolate,
    /// `fir_interpolate` by 8, 80 taps (10 per branch): the short-branch form (K-fir_interpolate-1).
    InterpolateShort,
    /// `resample` by 3/2, 192 taps (64 per branch).
    Resample,
}

impl Mode {
    fn taps(self) -> usize {
        match self {
            Mode::Fir => FIR_TAPS,
            Mode::Decimate => DECIM_TAPS,
            Mode::Interpolate => INTERP_TAPS,
            Mode::InterpolateShort => INTERP_SHORT_TAPS,
            Mode::Resample => RESAMPLE_TAPS,
        }
    }

    /// `(L, M)`.
    fn ratio(self) -> (usize, usize) {
        match self {
            Mode::Fir => (1, 1),
            Mode::Decimate => (1, DECIM),
            Mode::Interpolate => (INTERP, 1),
            Mode::InterpolateShort => (INTERP_SHORT, 1),
            Mode::Resample => (RESAMPLE_UP, RESAMPLE_DOWN),
        }
    }

    /// Samples in front of the input in the buffer (as the VOLK entries keep them).
    fn lead(self) -> usize {
        let (up, _) = self.ratio();
        self.taps() / up - 1
    }

    /// Input samples and outputs of our call for `n`.
    fn ours(self, n: usize) -> (usize, usize) {
        match self {
            Mode::Fir => (n, n),
            Mode::Decimate => (n, n.div_ceil(DECIM)),
            // Enough input for `n` outputs from any phase counter.
            Mode::Interpolate | Mode::InterpolateShort | Mode::Resample => {
                let (up, down) = self.ratio();
                (n * down / up + 2, n)
            }
        }
    }

    /// Input samples and outputs of one CMSIS-DSP call for `n` (see the module documentation).
    fn cmsis(self, n: usize) -> (usize, usize) {
        match self {
            Mode::Fir => (n, n),
            Mode::Decimate => (n - n % DECIM, n / DECIM),
            Mode::Interpolate | Mode::InterpolateShort | Mode::Resample => {
                let (up, _) = self.ratio();
                (n / up, n / up * up)
            }
        }
    }

    /// `(L, M)` of what CMSIS-DSP computes: the resampler's interpolation without the
    /// decimation.
    fn cmsis_ratio(self) -> (usize, usize) {
        match self {
            Mode::Resample => (RESAMPLE_UP, 1),
            other => other.ratio(),
        }
    }

    fn cmsis_name(self, q15: bool) -> &'static str {
        match (self, q15) {
            (Mode::Fir, false) => "arm_fir_f32",
            (Mode::Fir, true) => "arm_fir_q15",
            (Mode::Decimate, false) => "arm_fir_decimate_f32 (block 4090 of 4096)",
            (Mode::Decimate, true) => "arm_fir_decimate_q15 (block 4090 of 4096)",
            (Mode::Interpolate, false) => "arm_fir_interpolate_f32 by 2",
            (Mode::Interpolate, true) => "arm_fir_interpolate_q15 by 2",
            (Mode::InterpolateShort, false) => "arm_fir_interpolate_f32 by 8 (80 taps)",
            (Mode::InterpolateShort, true) => "arm_fir_interpolate_q15 by 8 (80 taps)",
            (Mode::Resample, false) => {
                "arm_fir_interpolate_f32 by 3, the same outputs per sample (no rational resampler)"
            }
            (Mode::Resample, true) => {
                "arm_fir_interpolate_q15 by 3, the same outputs per sample (no rational resampler)"
            }
        }
    }
}

/// A CMSIS-DSP filter on one real channel.
type CmsisRun<R> = Box<dyn FnMut(&[R], &mut [R])>;

/// The sample types of CMSIS-DSP: `f32` and Q15 as `i16`.
pub(crate) trait CmsisRaw: Copy + Default + 'static {
    /// The CMSIS-DSP filter of `mode` with `taps` (SDRk's order) for blocks of `max_block`.
    fn filter(mode: Mode, taps: &[Self], max_block: usize) -> Option<CmsisRun<Self>>;
}

impl CmsisRaw for f32 {
    fn filter(mode: Mode, taps: &[f32], max_block: usize) -> Option<CmsisRun<f32>> {
        let (up, _) = mode.ratio();
        Some(match mode {
            Mode::Fir => {
                let mut f = CmsisFirF32::new(taps, max_block)?;
                Box::new(move |i: &[f32], o: &mut [f32]| f.run(i, o))
            }
            Mode::Decimate => {
                let mut f = CmsisFirDecimateF32::new(taps, DECIM, max_block)?;
                Box::new(move |i: &[f32], o: &mut [f32]| f.run(i, o))
            }
            Mode::Interpolate | Mode::InterpolateShort | Mode::Resample => {
                let mut f = CmsisFirInterpolateF32::new(taps, up, max_block)?;
                Box::new(move |i: &[f32], o: &mut [f32]| f.run(i, o))
            }
        })
    }
}

impl CmsisRaw for i16 {
    fn filter(mode: Mode, taps: &[i16], max_block: usize) -> Option<CmsisRun<i16>> {
        let (up, _) = mode.ratio();
        Some(match mode {
            Mode::Fir => {
                let mut f = CmsisFirQ15::new(taps, max_block)?;
                Box::new(move |i: &[i16], o: &mut [i16]| f.run(i, o))
            }
            Mode::Decimate => {
                let mut f = CmsisFirDecimateQ15::new(taps, DECIM, max_block)?;
                Box::new(move |i: &[i16], o: &mut [i16]| f.run(i, o))
            }
            Mode::Interpolate | Mode::InterpolateShort | Mode::Resample => {
                let mut f = CmsisFirInterpolateQ15::new(taps, up, max_block)?;
                Box::new(move |i: &[i16], o: &mut [i16]| f.run(i, o))
            }
        })
    }
}

/// Our implementations.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Backend {
    Ours,
    Scalar,
}

/// A sample type of the FIR family: `C32`, `CQ15` (complex), `f32`, `Q15` (real).
pub(crate) trait FamSample: Copy + Default + 'static {
    /// Tap type.
    type Tap: Copy;
    /// CMSIS-DSP's sample type.
    type Raw: CmsisRaw;
    /// The state of one of our filters.
    type State;
    /// Channels CMSIS-DSP runs (2 for complex samples).
    const CHANNELS: usize;
    /// Taps, then the buffer of `len` samples, drawn as the existing entries of the type do.
    fn draw(
        rng: &mut Pcg32,
        n_taps: usize,
        len: usize,
        skew: usize,
    ) -> (Vec<Self::Tap>, Aligned<Self>);
    fn state(mode: Mode, taps: &[Self::Tap], up: usize, down: usize) -> Self::State;
    fn run(state: &mut Self::State, backend: Backend, input: &[Self], out: &mut [Self]);
    /// The reference resampler by `up / down` from zero history; returns the outputs.
    fn reference(taps: &[Self::Tap], up: usize, down: usize, input: &[Self], n: usize)
    -> Vec<Self>;
    fn raw_taps(taps: &[Self::Tap]) -> Vec<Self::Raw>;
    /// Channel `c` of the sample.
    fn channel(self, c: usize) -> Self::Raw;
    fn join(re: Self::Raw, im: Self::Raw) -> Self;
    fn values(x: &[Self]) -> Vec<f64>;
}

/// Our complex states.
pub(crate) enum CxState<T: sdrk_kernels::ComplexSample> {
    Fir(FirState<T, Vec<T::Real>, Vec<T>>),
    Decimate(FirDecimState<T, Vec<T::Real>, Vec<T>>),
    Interpolate(FirInterpState<T, Vec<T::Real>, Vec<T>, Vec<T::Real>>),
    Resample(ResampleState<T, Vec<T::Real>, Vec<T>, Vec<T::Real>>),
}

/// Our real states (the real kernels have no `fir` and `fir_decimate`).
pub(crate) enum RealState<T: sdrk_core::RealSample> {
    Interpolate(FirInterpRealState<T, Vec<T>, Vec<T>, Vec<T>>),
    Resample(ResampleRealState<T, Vec<T>, Vec<T>, Vec<T>>),
}

macro_rules! complex_sample {
    ($t:ty, $tap:ty, $raw:ty, $draw_taps:expr, $raw_tap:expr, $part:expr, $join:expr, $value:expr) => {
        impl FamSample for $t {
            type Tap = $tap;
            type Raw = $raw;
            type State = CxState<$t>;
            const CHANNELS: usize = 2;

            fn draw(
                rng: &mut Pcg32,
                n_taps: usize,
                len: usize,
                skew: usize,
            ) -> (Vec<$tap>, Aligned<$t>) {
                let taps: Vec<$tap> = ($draw_taps)(rng, n_taps);
                let mut buf = Aligned::<$t>::skewed(len, skew);
                for s in buf.iter_mut() {
                    *s = <$t as SquelchSample>::noise(rng, 0.9);
                }
                (taps, buf)
            }

            fn state(mode: Mode, taps: &[$tap], up: usize, down: usize) -> CxState<$t> {
                let n = taps.len();
                let t = taps.to_vec();
                let z = <$t>::default();
                let work_1 = vec![<$tap>::default(); work_len::<$t>(t.len(), up)];
                let work = vec![<$tap>::default(); work_len::<$t>(t.len(), up)];
                match mode {
                    Mode::Fir => CxState::Fir(FirState::new(t, vec![z; n - 1]).expect("taps")),
                    Mode::Decimate => CxState::Decimate(
                        FirDecimState::new(t, vec![z; n - 1], down).expect("taps"),
                    ),
                    Mode::Interpolate | Mode::InterpolateShort => CxState::Interpolate(
                        FirInterpState::new(t, vec![z; n.div_ceil(up)], work, up).expect("taps"),
                    ),
                    Mode::Resample => CxState::Resample(
                        ResampleState::new(t, vec![z; n.div_ceil(up)], work_1, up, down)
                            .expect("taps"),
                    ),
                }
            }

            fn run(state: &mut CxState<$t>, backend: Backend, input: &[$t], out: &mut [$t]) {
                match (state, backend) {
                    (CxState::Fir(s), Backend::Ours) => fir(&Sdrk, s, input, out),
                    (CxState::Fir(s), Backend::Scalar) => fir(&Scalar, s, input, out),
                    (CxState::Decimate(s), Backend::Ours) => fir_decimate(&Sdrk, s, input, out),
                    (CxState::Decimate(s), Backend::Scalar) => {
                        fir_decimate(&Scalar, s, input, out);
                    }
                    (CxState::Interpolate(s), Backend::Ours) => {
                        fir_interpolate(&Sdrk, s, input, out);
                    }
                    (CxState::Interpolate(s), Backend::Scalar) => {
                        fir_interpolate(&Scalar, s, input, out);
                    }
                    (CxState::Resample(s), Backend::Ours) => resample(&Sdrk, s, input, out),
                    (CxState::Resample(s), Backend::Scalar) => {
                        resample(&Scalar, s, input, out);
                    }
                }
            }

            fn reference(taps: &[$tap], up: usize, down: usize, input: &[$t], n: usize) -> Vec<$t> {
                let hist = vec![<$t>::default(); taps.len().div_ceil(up)];
                let mut s = ResampleState::new(
                    taps.to_vec(),
                    hist,
                    vec![<$tap>::default(); work_len::<$t>(taps.len(), up)],
                    up,
                    down,
                )
                .expect("taps");
                let mut want = vec![<$t>::default(); n];
                let p = Reference
                    .resample(&mut s, input, &mut want)
                    .expect("reference");
                want.truncate(p.produced);
                want
            }

            fn raw_taps(taps: &[$tap]) -> Vec<$raw> {
                taps.iter().map($raw_tap).collect()
            }

            fn channel(self, c: usize) -> $raw {
                ($part)(self, c)
            }

            fn join(re: $raw, im: $raw) -> $t {
                ($join)(re, im)
            }

            fn values(x: &[$t]) -> Vec<f64> {
                x.iter().flat_map($value).collect()
            }
        }
    };
}

complex_sample!(
    C32,
    f32,
    f32,
    |rng: &mut Pcg32, n| taps(rng, n),
    |h: &f32| *h,
    |x: C32, c| if c == 0 { x.re } else { x.im },
    C32::new,
    |v: &C32| [f64::from(v.re), f64::from(v.im)]
);

complex_sample!(
    CQ15,
    Q15,
    i16,
    |rng: &mut Pcg32, n| {
        taps(rng, n)
            .into_iter()
            .map(|h| Q15((h * 32768.0).round() as i16))
            .collect()
    },
    |h: &Q15| h.0,
    |x: CQ15, c| if c == 0 { x.re.0 } else { x.im.0 },
    |re, im| CQ15 {
        re: Q15(re),
        im: Q15(im)
    },
    |v: &CQ15| [f64::from(v.re.0) / 32768.0, f64::from(v.im.0) / 32768.0]
);

macro_rules! real_sample {
    ($t:ty, $raw:ty, $raw_tap:expr, $part:expr, $join:expr) => {
        impl FamSample for $t {
            type Tap = $t;
            type Raw = $raw;
            type State = RealState<$t>;
            const CHANNELS: usize = 1;

            fn draw(
                rng: &mut Pcg32,
                n_taps: usize,
                len: usize,
                skew: usize,
            ) -> (Vec<$t>, Aligned<$t>) {
                // As `PolyRealK` draws them.
                let scale = 1.0 / (n_taps as f32).sqrt();
                let taps: Vec<$t> = (0..n_taps)
                    .map(|_| <$t as RealNoise>::noise(rng, scale, 0.0))
                    .collect();
                let mut buf = Aligned::<$t>::skewed(len, skew);
                for s in buf.iter_mut() {
                    *s = <$t as RealNoise>::noise(rng, 0.9, 0.0);
                }
                (taps, buf)
            }

            fn state(mode: Mode, taps: &[$t], up: usize, down: usize) -> RealState<$t> {
                let hist = vec![<$t>::default(); taps.len().div_ceil(up)];
                match mode {
                    Mode::Interpolate | Mode::InterpolateShort => RealState::Interpolate(
                        FirInterpRealState::new(
                            taps.to_vec(),
                            hist,
                            vec![<$t>::default(); work_len::<$t>(taps.len(), up)],
                            up,
                        )
                        .expect("taps"),
                    ),
                    Mode::Resample => RealState::Resample(
                        ResampleRealState::new(
                            taps.to_vec(),
                            hist,
                            vec![<$t>::default(); work_len::<$t>(taps.len(), up)],
                            up,
                            down,
                        )
                        .expect("taps"),
                    ),
                    other => unreachable!("no real {other:?}"),
                }
            }

            fn run(state: &mut RealState<$t>, backend: Backend, input: &[$t], out: &mut [$t]) {
                match (state, backend) {
                    (RealState::Interpolate(s), Backend::Ours) => {
                        fir_interpolate_real(&Sdrk, s, input, out);
                    }
                    (RealState::Interpolate(s), Backend::Scalar) => {
                        fir_interpolate_real(&Scalar, s, input, out);
                    }
                    (RealState::Resample(s), Backend::Ours) => {
                        resample_real(&Sdrk, s, input, out);
                    }
                    (RealState::Resample(s), Backend::Scalar) => {
                        resample_real(&Scalar, s, input, out);
                    }
                }
            }

            fn reference(taps: &[$t], up: usize, down: usize, input: &[$t], n: usize) -> Vec<$t> {
                let hist = vec![<$t>::default(); taps.len().div_ceil(up)];
                let mut s = ResampleRealState::new(
                    taps.to_vec(),
                    hist,
                    vec![<$t>::default(); work_len::<$t>(taps.len(), up)],
                    up,
                    down,
                )
                .expect("taps");
                let mut want = vec![<$t>::default(); n];
                let p = Reference
                    .resample_real(&mut s, input, &mut want)
                    .expect("reference");
                want.truncate(p.produced);
                want
            }

            fn raw_taps(taps: &[$t]) -> Vec<$raw> {
                taps.iter().map($raw_tap).collect()
            }

            fn channel(self, _c: usize) -> $raw {
                ($part)(self)
            }

            fn join(re: $raw, _im: $raw) -> $t {
                ($join)(re)
            }

            fn values(x: &[$t]) -> Vec<f64> {
                x.iter().map(|v| v.as_f64()).collect()
            }
        }
    };
}

real_sample!(f32, f32, |h: &f32| *h, |x: f32| x, |x: f32| x);
real_sample!(Q15, i16, |h: &Q15| h.0, |x: Q15| x.0, Q15);

/// Which side of the family an entry measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Entry {
    /// Our kernel through the facade against our scalar (`info`).
    Simd,
    /// Our scalar against CMSIS-DSP.
    Scalar,
}

/// A FIR family measurement (see the module documentation).
pub(crate) struct FirFamK<T: FamSample> {
    /// [`Mode::lead`] samples in front of the input, then the input.
    buf: Aligned<T>,
    taps: Vec<T::Tap>,
    out: Aligned<T>,
    state: T::State,
    mode: Mode,
    entry: Entry,
    /// The planar channels of the CMSIS-DSP input, and its outputs.
    planar_in: Vec<Aligned<T::Raw>>,
    planar_out: Vec<Aligned<T::Raw>>,
    /// A copy of the input for liquid-dsp's resampler, which takes it mutably (and only reads
    /// it), made once.
    liquid_in: Vec<T>,
}

impl<T: FamSample> FirFamK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, mode: Mode, entry: Entry) -> Self {
        let size = std::mem::size_of::<T>();
        let (input, outputs) = mode.ours(layout.n);
        let lead = mode.lead();
        let (taps, buf) = T::draw(
            rng,
            mode.taps(),
            input + lead,
            layout.skew_before(size, lead),
        );
        let (up, down) = mode.ratio();
        let (cm_in, cm_out) = mode.cmsis(layout.n);
        let raw = std::mem::size_of::<T::Raw>();
        let planar_in = (0..T::CHANNELS)
            .map(|c| {
                let mut v = Aligned::<T::Raw>::skewed(cm_in, layout.skew(raw));
                for (d, s) in v.iter_mut().zip(&buf[lead..]) {
                    *d = s.channel(c);
                }
                v
            })
            .collect();
        let planar_out = (0..T::CHANNELS)
            .map(|_| Aligned::<T::Raw>::skewed(cm_out, layout.skew(raw)))
            .collect();
        FirFamK {
            state: T::state(mode, &taps, up, down),
            buf,
            taps,
            out: Aligned::skewed(outputs, layout.skew(size)),
            mode,
            entry,
            planar_in,
            planar_out,
            liquid_in: Vec::new(),
        }
        .with_liquid_input(lead)
    }

    fn with_liquid_input(mut self, lead: usize) -> Self {
        if self.mode == Mode::Resample && self.entry == Entry::Scalar {
            self.liquid_in = self.buf[lead..].to_vec();
        }
        self
    }

    fn cmsis_filters(&self) -> Option<Vec<CmsisRun<T::Raw>>> {
        let taps = T::raw_taps(&self.taps);
        let block = self.planar_in.first()?.len().max(1);
        (0..T::CHANNELS)
            .map(|_| T::Raw::filter(self.mode, &taps, block))
            .collect()
    }
}

impl<T: LiquidResample> Kernel for FirFamK<T> {
    fn run(&mut self, which: Impl, k: usize) {
        let mut cmsis = (which == Impl::Cmsis).then(|| self.cmsis_filters().expect("cmsis"));
        let mut liquid = (which == Impl::Liquid).then(|| {
            let (up, down) = self.mode.ratio();
            T::rresamp(&self.taps, up, down).expect("liquid")
        });
        let liquid_len = liquid_outputs(self.mode, self.out.len());
        let input = &self.buf[self.mode.lead()..];
        for _ in 0..k {
            match which {
                Impl::Ours => T::run(&mut self.state, Backend::Ours, input, &mut self.out),
                Impl::Scalar => T::run(&mut self.state, Backend::Scalar, input, &mut self.out),
                Impl::Cmsis => {
                    let filters = cmsis.as_mut().expect("cmsis");
                    for ((f, i), o) in filters
                        .iter_mut()
                        .zip(&self.planar_in)
                        .zip(&mut self.planar_out)
                    {
                        f(i, o);
                        black_box(&*o);
                    }
                }
                Impl::Liquid => {
                    let f = liquid.as_mut().expect("liquid");
                    f(black_box(&mut self.liquid_in), &mut self.out[..liquid_len]);
                }
                other => unreachable!("the FIR family has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        let lead = self.mode.lead();
        if which == Impl::Cmsis {
            self.run(which, 1);
            let (up, down) = self.mode.cmsis_ratio();
            let got: Vec<T> = (0..self.planar_out[0].len())
                .map(|j| {
                    let re = self.planar_out[0][j];
                    let im = self.planar_out.get(1).map_or(re, |o| o[j]);
                    T::join(re, im)
                })
                .collect();
            let input = &self.buf[lead..lead + self.planar_in[0].len()];
            let want = T::reference(&self.taps, up, down, input, got.len());
            let len = want.len().min(got.len());
            return snr_db(&T::values(&want[..len]), &T::values(&got[..len]));
        }
        let (up, down) = self.mode.ratio();
        self.state = T::state(self.mode, &self.taps, up, down);
        self.run(which, 1);
        let want = T::reference(&self.taps, up, down, &self.buf[lead..], self.out.len());
        let produced = if which == Impl::Liquid {
            liquid_outputs(self.mode, self.out.len())
        } else {
            self.out.len()
        };
        let len = want.len().min(produced);
        snr_db(&T::values(&want[..len]), &T::values(&self.out[..len]))
    }

    fn supports(&self, which: Impl) -> bool {
        match (self.entry, which) {
            (_, Impl::Scalar) | (Entry::Simd, Impl::Ours) => true,
            (Entry::Scalar, Impl::Cmsis) => self.cmsis_filters().is_some(),
            (Entry::Scalar, Impl::Liquid) => {
                let (up, down) = self.mode.ratio();
                self.mode == Mode::Resample && T::rresamp(&self.taps, up, down).is_some()
            }
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Liquid if T::CHANNELS == 2 => {
                "liquid-dsp 1.8.3 rresamp_crcf_create(3, 2, 32, h) and rresamp_crcf_execute_block (firpfb of 3 branches of 64 taps, portable dot product, benches/refs/liquid-rresamp.c, -O3 -ffp-contract=off; 4095 of the 4096 outputs)"
            }
            Impl::Liquid => {
                "liquid-dsp 1.8.3 rresamp_rrrf_create(3, 2, 32, h) and rresamp_rrrf_execute_block (firpfb of 3 branches of 64 taps, portable dot product, benches/refs/liquid-rresamp.c, -O3 -ffp-contract=off; 4095 of the 4096 outputs)"
            }
            Impl::Cmsis => describe_cmsis(self.mode.cmsis_name(is_q15::<T>())),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// liquid-dsp's resampler of a run: the input (read only), the outputs.
type LiquidRun<T> = Box<dyn FnMut(&mut [T], &mut [T])>;

/// The rational-rate resampler of liquid-dsp for a sample type: `rresamp_crcf` for
/// `C32`, `rresamp_rrrf` for `f32`, none for the `Q15` types.
pub(crate) trait LiquidResample: FamSample {
    /// The resampler by `up / down` with `taps` (`2 up m` of them), `None` without it.
    fn rresamp(taps: &[Self::Tap], up: usize, down: usize) -> Option<LiquidRun<Self>>;
}

impl LiquidResample for C32 {
    fn rresamp(taps: &[f32], up: usize, down: usize) -> Option<LiquidRun<C32>> {
        let mut q = cref_sys::LiquidRresampCrcf::new(taps, up, down, taps.len() / (2 * up))?;
        Some(Box::new(move |x: &mut [C32], y: &mut [C32]| {
            q.execute(super::c32_pairs(x), super::c32_pairs(y));
        }))
    }
}

impl LiquidResample for f32 {
    fn rresamp(taps: &[f32], up: usize, down: usize) -> Option<LiquidRun<f32>> {
        let mut q = cref_sys::LiquidRresampRrrf::new(taps, up, down, taps.len() / (2 * up))?;
        Some(Box::new(move |x: &mut [f32], y: &mut [f32]| {
            q.execute(x, y)
        }))
    }
}

impl LiquidResample for CQ15 {
    fn rresamp(_: &[Q15], _: usize, _: usize) -> Option<LiquidRun<CQ15>> {
        None
    }
}

impl LiquidResample for Q15 {
    fn rresamp(_: &[Q15], _: usize, _: usize) -> Option<LiquidRun<Q15>> {
        None
    }
}

/// The outputs liquid's resampler produces for `n` outputs of ours: whole blocks of `up`.
fn liquid_outputs(mode: Mode, n: usize) -> usize {
    let (up, _) = mode.ratio();
    n / up * up
}

/// Whether CMSIS-DSP runs its Q15 functions for `T`.
fn is_q15<T: FamSample>() -> bool {
    std::any::TypeId::of::<T::Raw>() == std::any::TypeId::of::<i16>()
}

const FIR_TAPS: usize = 64;

pub(crate) const DECIM_TAPS: usize = 127;

pub(crate) const DECIM: usize = 10;

/// GNU Radio's `fir_filter_ccf` (`filterN` and `filterNdec`): VOLK's aligned dot product on the
/// input pointer rounded down to VOLK's alignment, with the tap copy that starts with as many
/// zeros as the pointer was rounded down by (`ntaps + al` taps), through the function pointer
/// without an alignment check per call; the single result goes through a separate aligned
/// variable, as in GNU Radio.
pub(crate) struct GrFir {
    /// `taps[al]`: `al` zeros, then the reversed taps.
    taps: Vec<Aligned<f32>>,
    ntaps: usize,
    /// VOLK's alignment in bytes (a power of two, at most [`LEAD`]).
    align: usize,
    result: Aligned<C32>,
}

impl GrFir {
    pub(crate) fn new(taps: &[f32]) -> Self {
        let align = volk_sys::alignment().clamp(1, LEAD);
        let copies = (align / std::mem::size_of::<C32>()).max(1);
        let reversed: Vec<f32> = taps.iter().rev().copied().collect();
        let taps = (0..copies)
            .map(|al| {
                let mut t = Aligned::<f32>::new(reversed.len() + al);
                t[al..].copy_from_slice(&reversed);
                t
            })
            .collect();
        GrFir {
            taps,
            ntaps: reversed.len(),
            align,
            result: Aligned::new(1),
        }
    }

    /// `out[j] = sum_i input[j * step + i] * taps[ntaps - 1 - i]`.
    ///
    /// # Panics
    /// If `input` is too short for `out.len()` outputs, or VOLK is not available.
    pub(crate) fn filter(&mut self, input: &Aligned<C32>, out: &mut [C32], step: usize) {
        assert!(
            out.is_empty() || (out.len() - 1) * step + self.ntaps <= input.len(),
            "GrFir: input too short"
        );
        let dot = volk_sys::dot_prod_a().expect("VOLK is not available");
        for (j, o) in out.iter_mut().enumerate() {
            // SAFETY: the window of output `j` lies in `input` (checked above).
            *o = unsafe { self.dot_at(dot, input.as_ptr().add(j * step)) };
        }
    }

    /// `sum_i window[i] * taps[ntaps - 1 - i]` through the dot product `dot`.
    ///
    /// # Safety
    /// `window` points at `ntaps` samples inside an [`Aligned`] buffer.
    #[inline(always)]
    unsafe fn dot_at(&mut self, dot: volk_sys::DotProd, window: *const C32) -> C32 {
        let result = self.result.as_mut_ptr();
        let p = window as usize;
        let al = (p & (self.align - 1)) / std::mem::size_of::<C32>();
        // SAFETY: the rounded-down pointer `p - al` lies at most `align - 8 < LEAD` bytes before
        // the window, inside the leading padding of the buffer's allocation; the call reads
        // `ntaps + al` samples from it, which end where the window ends (the caller's contract).
        // `al < taps.len()` because `al * 8 < align`, and each tap copy holds `ntaps + al`
        // values. `result` is one aligned sample.
        unsafe {
            dot(
                result.cast::<lv_32fc_t>(),
                window.sub(al).cast::<lv_32fc_t>(),
                self.taps.get_unchecked(al).as_ptr(),
                (self.ntaps + al) as u32,
            );
            *result
        }
    }
}

/// GNU Radio's polyphase filters `interp_fir_filter_ccf` and `rational_resampler_ccf`: one
/// [`GrFir`] per branch (the taps `h[p + L i]`), one aligned dot product per output with the
/// branch of its phase; the phase advances by `M` per output and the input by one sample per
/// `L` of it, as in `rational_resampler_ccf::general_work`.
pub(crate) struct GrPoly {
    branches: Vec<GrFir>,
    up: usize,
    down: usize,
}

impl GrPoly {
    /// The copy of [`GrPoly::filter`] that `PolyK` calls.
    pub(crate) const SITE_POLY: u8 = 0;
    /// The copy of [`GrPoly::filter`] that the opponent of `duc` calls.
    pub(crate) const SITE_DUC: u8 = 1;

    pub(crate) fn new(taps: &[f32], up: usize, down: usize) -> Self {
        assert_eq!(
            taps.len() % up,
            0,
            "GrPoly: the branches must have equal lengths"
        );
        let branches = (0..up)
            .map(|p| {
                let b: Vec<f32> = taps.iter().skip(p).step_by(up).copied().collect();
                GrFir::new(&b)
            })
            .collect();
        GrPoly { branches, up, down }
    }

    /// The `out.len()` outputs from phase 0, the window of the first ending at sample
    /// `ntaps - 1` of `input`.
    ///
    /// # Panics
    /// If `input` is too short, or VOLK is not available.
    ///
    /// `SITE` gives every caller its own copy ([`GrPoly::SITE_POLY`], [`GrPoly::SITE_DUC`]):
    /// the loop is part of the measured opponent, and its code must not depend on how many
    /// entries call it. A copy with one caller is inlined into it; a copy shared by `PolyK` and
    /// the opponent of `duc` was not, which moved the comparison of `fir_interpolate`,
    /// `fir_interpolate_short` and `resample` by up to 11 %.
    pub(crate) fn filter<const SITE: u8>(&mut self, input: &Aligned<C32>, out: &mut [C32]) {
        let ntaps = self.branches[0].ntaps;
        let last = (out.len().saturating_sub(1) * self.down) / self.up;
        assert!(
            out.is_empty() || last + ntaps <= input.len(),
            "GrPoly: input too short"
        );
        let dot = volk_sys::dot_prod_a().expect("VOLK is not available");
        let (mut ctr, mut i) = (0usize, 0usize);
        for o in out.iter_mut() {
            // SAFETY: the window of this output, `ntaps` samples from `i <= last`, lies in
            // `input` (checked above); every branch has `ntaps` taps.
            *o = unsafe {
                self.branches
                    .get_unchecked_mut(ctr)
                    .dot_at(dot, input.as_ptr().add(i))
            };
            ctr += self.down;
            while ctr >= self.up {
                ctr -= self.up;
                i += 1;
            }
        }
    }
}

pub(crate) struct FirK {
    /// 63 history samples, then the input.
    buf: Aligned<C32>,
    taps: Vec<f32>,
    out: Aligned<C32>,
    state: FirState<C32, Vec<f32>, Vec<C32>>,
    gr: GrFir,
    n: usize,
}

impl FirK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let taps = taps(rng, FIR_TAPS);
        let buf = noise_c32(
            rng,
            layout.n + FIR_TAPS - 1,
            0.9,
            layout.skew_before(8, FIR_TAPS - 1),
        );
        let state = FirState::new(taps.clone(), vec![C32::default(); FIR_TAPS - 1]).expect("taps");
        FirK {
            buf,
            gr: GrFir::new(&taps),
            taps,
            out: Aligned::skewed(layout.n, layout.skew(8)),
            state,
            n: layout.n,
        }
    }
}

#[inline(never)]
fn fir<T: ComplexSample, B: Fir<T>>(
    backend: &B,
    state: &mut FirState<T, Vec<T::Real>, Vec<T>>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.fir(state, black_box(input), out));
}

impl Kernel for FirK {
    fn run(&mut self, which: Impl, k: usize) {
        let input = &self.buf[FIR_TAPS - 1..];
        for _ in 0..k {
            match which {
                Impl::Ours => fir(&Sdrk, &mut self.state, input, &mut self.out),
                Impl::Scalar => fir(&Scalar, &mut self.state, input, &mut self.out),
                Impl::Volk => self.gr.filter(&self.buf, &mut self.out, 1),
                other => unreachable!("fir has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.state.reset();
        self.run(which, 1);
        let mut s =
            FirState::<C32, _, _>::new(self.taps.clone(), vec![C32::default(); FIR_TAPS - 1])
                .expect("taps");
        let mut want = vec![C32::default(); self.n];
        let _ = Reference.fir(&mut s, &self.buf[FIR_TAPS - 1..], &mut want);
        // VOLK sees real history samples instead of zeros: compare only past the filter length.
        let skip = FIR_TAPS - 1;
        snr_db(&c32s(&want[skip..]), &c32s(&self.out[skip..]))
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours | Impl::Scalar => true,
            Impl::Volk => volk_sys::AVAILABLE,
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Volk => "volk_32fc_32f_dot_prod_32fc_a as GNU Radio's fir_filter_ccf calls it",
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        &["volk_32fc_32f_dot_prod_32fc"]
    }
}

pub(crate) struct DecimateK {
    /// 126 history samples, then the input.
    buf: Aligned<C32>,
    taps: Vec<f32>,
    out: Aligned<C32>,
    state: FirDecimState<C32, Vec<f32>, Vec<C32>>,
    gr: GrFir,
    n: usize,
}

impl DecimateK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let taps = taps(rng, DECIM_TAPS);
        let buf = noise_c32(
            rng,
            layout.n + DECIM_TAPS - 1,
            0.9,
            layout.skew_before(8, DECIM_TAPS - 1),
        );
        DecimateK {
            buf,
            gr: GrFir::new(&taps),
            state: Self::state(&taps),
            taps,
            out: Aligned::skewed(layout.n.div_ceil(DECIM), layout.skew(8)),
            n: layout.n,
        }
    }

    fn state(taps: &[f32]) -> FirDecimState<C32, Vec<f32>, Vec<C32>> {
        FirDecimState::new(taps.to_vec(), vec![C32::default(); DECIM_TAPS - 1], DECIM)
            .expect("taps")
    }
}

#[inline(never)]
fn fir_decimate<T: ComplexSample, B: FirDecimate<T>>(
    backend: &B,
    state: &mut FirDecimState<T, Vec<T::Real>, Vec<T>>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.fir_decimate(state, black_box(input), out));
}

impl Kernel for DecimateK {
    fn run(&mut self, which: Impl, k: usize) {
        let input = &self.buf[DECIM_TAPS - 1..];
        for _ in 0..k {
            match which {
                Impl::Ours => fir_decimate(&Sdrk, &mut self.state, input, &mut self.out),
                Impl::Scalar => fir_decimate(&Scalar, &mut self.state, input, &mut self.out),
                Impl::Volk => self.gr.filter(&self.buf, &mut self.out, DECIM),
                other => unreachable!("fir_decimate has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.state = Self::state(&self.taps);
        self.run(which, 1);
        let mut s = Self::state(&self.taps);
        let mut want = vec![C32::default(); self.n.div_ceil(DECIM)];
        let p = Reference
            .fir_decimate(&mut s, &self.buf[DECIM_TAPS - 1..], &mut want)
            .expect("decimate");
        let skip = DECIM_TAPS.div_ceil(DECIM);
        let len = p.produced.min(self.n / DECIM);
        snr_db(&c32s(&want[skip..len]), &c32s(&self.out[skip..len]))
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours | Impl::Scalar => true,
            Impl::Volk => volk_sys::AVAILABLE,
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Volk => {
                "volk_32fc_32f_dot_prod_32fc_a as GNU Radio's fir_filter_ccf (filterNdec) calls it"
            }
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        &["volk_32fc_32f_dot_prod_32fc"]
    }
}

/// Taps of the `fir_interpolate` measurement (64 per branch).
pub(crate) const INTERP_TAPS: usize = 128;

pub(crate) const INTERP: usize = 2;

/// Taps of the `fir_interpolate_short` measurements: a pulse shaper by 8 with 10 taps per
/// branch, the short-branch form of K-fir_interpolate-1 (`qam_mod` and `psk_mod` at 8 samples
/// per symbol with span 10 have 81 taps; CMSIS-DSP's interpolator needs a multiple of the
/// factor).
pub(crate) const INTERP_SHORT_TAPS: usize = 80;

pub(crate) const INTERP_SHORT: usize = 8;

/// Taps of the `resample` measurement (64 per branch).
pub(crate) const RESAMPLE_TAPS: usize = 192;

pub(crate) const RESAMPLE_UP: usize = 3;

pub(crate) const RESAMPLE_DOWN: usize = 2;

/// `fir_interpolate` (`down = 1`) or `resample` by `up / down`. `n` is the number of outputs
/// per call, so the counts are per output sample like those of `fir`.
pub(crate) struct PolyK {
    /// `ntaps / up - 1` history samples, then the input.
    buf: Aligned<C32>,
    taps: Vec<f32>,
    out: Aligned<C32>,
    state: PolyState,
    gr: GrPoly,
    up: usize,
    down: usize,
}

/// The state of a [`PolyK`]: the interpolator for `down = 1`, else the resampler.
enum PolyState {
    Interpolate(FirInterpState<C32, Vec<f32>, Vec<C32>, Vec<f32>>),
    Resample(ResampleState<C32, Vec<f32>, Vec<C32>, Vec<f32>>),
}

impl PolyK {
    pub(crate) fn new(
        rng: &mut Pcg32,
        layout: Layout,
        ntaps: usize,
        up: usize,
        down: usize,
    ) -> Self {
        let taps = taps(rng, ntaps);
        let branch = ntaps / up;
        // Enough input for `n` outputs from any phase counter.
        let input = layout.n * down / up + 2;
        let buf = noise_c32(
            rng,
            input + branch - 1,
            0.9,
            layout.skew_before(8, branch - 1),
        );
        PolyK {
            buf,
            gr: GrPoly::new(&taps, up, down),
            state: Self::state(&taps, up, down),
            taps,
            out: Aligned::skewed(layout.n, layout.skew(8)),
            up,
            down,
        }
    }

    fn state(taps: &[f32], up: usize, down: usize) -> PolyState {
        if down == 1 {
            let state = FirInterpState::new(taps.to_vec(), Self::history(taps, up), Vec::new(), up);
            PolyState::Interpolate(state.expect("taps"))
        } else {
            PolyState::Resample(Self::resampler(taps, up, down))
        }
    }

    fn resampler(
        taps: &[f32],
        up: usize,
        down: usize,
    ) -> ResampleState<C32, Vec<f32>, Vec<C32>, Vec<f32>> {
        ResampleState::new(taps.to_vec(), Self::history(taps, up), Vec::new(), up, down)
            .expect("taps")
    }

    /// The empty history of a polyphase filter: one sample per tap of the longest branch.
    fn history(taps: &[f32], up: usize) -> Vec<C32> {
        vec![C32::default(); taps.len().div_ceil(up)]
    }

    fn branch(&self) -> usize {
        self.taps.len() / self.up
    }
}

#[inline(never)]
fn resample<T: ComplexSample, B: Resample<T>>(
    backend: &B,
    state: &mut ResampleState<T, Vec<T::Real>, Vec<T>, Vec<T::Real>>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.resample(state, black_box(input), out));
}

#[inline(never)]
fn fir_interpolate<T: ComplexSample, B: FirInterpolate<T>>(
    backend: &B,
    state: &mut FirInterpState<T, Vec<T::Real>, Vec<T>, Vec<T::Real>>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.fir_interpolate(state, black_box(input), out));
}

impl Kernel for PolyK {
    fn run(&mut self, which: Impl, k: usize) {
        let input = &self.buf[self.branch() - 1..];
        for _ in 0..k {
            let out = &mut self.out;
            match (which, &mut self.state) {
                (Impl::Ours, PolyState::Interpolate(s)) => fir_interpolate(&Sdrk, s, input, out),
                (Impl::Scalar, PolyState::Interpolate(s)) => {
                    fir_interpolate(&Scalar, s, input, out);
                }
                (Impl::Ours, PolyState::Resample(s)) => resample(&Sdrk, s, input, out),
                (Impl::Scalar, PolyState::Resample(s)) => resample(&Scalar, s, input, out),
                (Impl::Volk, _) => self.gr.filter::<{ GrPoly::SITE_POLY }>(&self.buf, out),
                (other, _) => unreachable!("the polyphase filters have no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.state = Self::state(&self.taps, self.up, self.down);
        self.run(which, 1);
        // The interpolator is the resampler with `down = 1`.
        let mut s = Self::resampler(&self.taps, self.up, self.down);
        let mut want = vec![C32::default(); self.out.len()];
        let p = Reference
            .resample(&mut s, &self.buf[self.branch() - 1..], &mut want)
            .expect("resample");
        // VOLK sees real history samples instead of zeros: compare only the outputs whose
        // windows lie in the input.
        let skip = self.branch() * self.up / self.down + 1;
        let len = p.produced;
        snr_db(&c32s(&want[skip..len]), &c32s(&self.out[skip..len]))
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours | Impl::Scalar => true,
            Impl::Volk => volk_sys::AVAILABLE,
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match (which, self.down == 1) {
            (Impl::Volk, true) => {
                "volk_32fc_32f_dot_prod_32fc_a per output as GNU Radio's interp_fir_filter_ccf calls it"
            }
            (Impl::Volk, false) => {
                "volk_32fc_32f_dot_prod_32fc_a per output as GNU Radio's rational_resampler_ccf calls it"
            }
            (Impl::Scalar, _) => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        &["volk_32fc_32f_dot_prod_32fc"]
    }
}

/// GNU Radio's `fir_filter_fff` (`filterN`): [`GrFir`] for real samples, with VOLK's aligned
/// `volk_32f_x2_dot_prod_32f_a` on the input pointer rounded down to VOLK's alignment and the
/// tap copy that starts with as many zeros as the pointer was rounded down by.
struct GrFirReal {
    /// `taps[al]`: `al` zeros, then the reversed taps.
    taps: Vec<Aligned<f32>>,
    ntaps: usize,
    /// VOLK's alignment in bytes (a power of two, at most [`LEAD`]).
    align: usize,
    result: Aligned<f32>,
}

impl GrFirReal {
    pub(crate) fn new(taps: &[f32]) -> Self {
        let align = volk_sys::alignment().clamp(1, LEAD);
        let copies = (align / std::mem::size_of::<f32>()).max(1);
        let reversed: Vec<f32> = taps.iter().rev().copied().collect();
        let taps = (0..copies)
            .map(|al| {
                let mut t = Aligned::<f32>::new(reversed.len() + al);
                t[al..].copy_from_slice(&reversed);
                t
            })
            .collect();
        GrFirReal {
            taps,
            ntaps: reversed.len(),
            align,
            result: Aligned::new(1),
        }
    }

    /// `sum_i window[i] * taps[ntaps - 1 - i]` through the dot product `dot`.
    ///
    /// # Safety
    /// `window` points at `ntaps` samples inside an [`Aligned`] buffer.
    #[inline(always)]
    unsafe fn dot_at(&mut self, dot: volk_sys::DotProdReal, window: *const f32) -> f32 {
        let result = self.result.as_mut_ptr();
        let p = window as usize;
        let al = (p & (self.align - 1)) / std::mem::size_of::<f32>();
        // SAFETY: as in `GrFir::dot_at`: the rounded-down pointer lies inside the leading padding
        // of the buffer's allocation, the call reads `ntaps + al` samples that end where the
        // window ends, `al < taps.len()` and each tap copy holds `ntaps + al` values.
        unsafe {
            dot(
                result,
                window.sub(al),
                self.taps.get_unchecked(al).as_ptr(),
                (self.ntaps + al) as u32,
            );
            *result
        }
    }
}

/// GNU Radio's polyphase filters `interp_fir_filter_fff` and `rational_resampler_fff`: one
/// [`GrFirReal`] per branch, one aligned dot product per output, the bookkeeping of [`GrPoly`].
struct GrPolyReal {
    branches: Vec<GrFirReal>,
    up: usize,
    down: usize,
}

impl GrPolyReal {
    pub(crate) fn new(taps: &[f32], up: usize, down: usize) -> Self {
        assert_eq!(
            taps.len() % up,
            0,
            "GrPolyReal: the branches must have equal lengths"
        );
        let branches = (0..up)
            .map(|p| {
                let b: Vec<f32> = taps.iter().skip(p).step_by(up).copied().collect();
                GrFirReal::new(&b)
            })
            .collect();
        GrPolyReal { branches, up, down }
    }

    /// The `out.len()` outputs from phase 0, the window of the first ending at sample
    /// `ntaps - 1` of `input`, which is the whole of an [`Aligned`] buffer (VOLK reads into its
    /// leading padding).
    ///
    /// # Panics
    /// If `input` is too short, or VOLK's real dot product is not available.
    fn filter(&mut self, input: &[f32], out: &mut [f32]) {
        let ntaps = self.branches[0].ntaps;
        let last = (out.len().saturating_sub(1) * self.down) / self.up;
        assert!(
            out.is_empty() || last + ntaps <= input.len(),
            "GrPolyReal: input too short"
        );
        let dot = volk_sys::dot_prod_real_a().expect("VOLK is not available");
        let (mut ctr, mut i) = (0usize, 0usize);
        for o in out.iter_mut() {
            // SAFETY: the window of this output, `ntaps` samples from `i <= last`, lies in
            // `input` (checked above); every branch has `ntaps` taps.
            *o = unsafe {
                self.branches
                    .get_unchecked_mut(ctr)
                    .dot_at(dot, input.as_ptr().add(i))
            };
            ctr += self.down;
            while ctr >= self.up {
                ctr -= self.up;
                i += 1;
            }
        }
    }
}

/// `fir_interpolate_real` (`down = 1`) or `resample_real` by `up / down` with real samples `T`
/// (`f32` or `Q15`), with the taps and ratios of [`PolyK`]. `n` is the number of outputs per
/// call. `f32` is compared with VOLK as GNU Radio's `fff` polyphase filters call it; `Q15` has no
/// established library (VOLK has no 16-bit real dot product) and is compared with our scalar.
pub(crate) struct PolyRealK<T: RealNoise> {
    /// `ntaps / up - 1` history samples, then the input.
    buf: Aligned<T>,
    taps: Vec<T>,
    out: Aligned<T>,
    state: PolyRealState<T>,
    /// GNU Radio's filter, for `f32` only.
    gr: Option<GrPolyReal>,
    up: usize,
    down: usize,
}

/// The state of a [`PolyRealK`]: the interpolator for `down = 1`, else the resampler.
enum PolyRealState<T: RealNoise> {
    Interpolate(FirInterpRealState<T, Vec<T>, Vec<T>, Vec<T>>),
    Resample(ResampleRealState<T, Vec<T>, Vec<T>, Vec<T>>),
}

impl<T: RealNoise> PolyRealK<T> {
    pub(crate) fn new(
        rng: &mut Pcg32,
        layout: Layout,
        ntaps: usize,
        up: usize,
        down: usize,
    ) -> Self {
        let scale = 1.0 / (ntaps as f32).sqrt();
        let taps: Vec<T> = (0..ntaps).map(|_| T::noise(rng, scale, 0.0)).collect();
        let branch = ntaps / up;
        let size = std::mem::size_of::<T>();
        // Enough input for `n` outputs from any phase counter.
        let input = layout.n * down / up + 2;
        let mut buf =
            Aligned::<T>::skewed(input + branch - 1, layout.skew_before(size, branch - 1));
        for s in buf.iter_mut() {
            *s = T::noise(rng, 0.9, 0.0);
        }
        let gr = T::as_f32(&taps).map(|f| GrPolyReal::new(f, up, down));
        PolyRealK {
            buf,
            state: Self::state(&taps, up, down),
            taps,
            gr,
            out: Aligned::skewed(layout.n, layout.skew(size)),
            up,
            down,
        }
    }

    fn state(taps: &[T], up: usize, down: usize) -> PolyRealState<T> {
        let hist = vec![T::default(); taps.len().div_ceil(up)];
        if down == 1 {
            let state = FirInterpRealState::new(
                taps.to_vec(),
                hist,
                vec![T::default(); work_len::<T>(taps.len(), up)],
                up,
            );
            PolyRealState::Interpolate(state.expect("taps"))
        } else {
            PolyRealState::Resample(Self::resampler(taps, up, down))
        }
    }

    fn resampler(
        taps: &[T],
        up: usize,
        down: usize,
    ) -> ResampleRealState<T, Vec<T>, Vec<T>, Vec<T>> {
        let hist = vec![T::default(); taps.len().div_ceil(up)];
        ResampleRealState::new(
            taps.to_vec(),
            hist,
            vec![T::default(); work_len::<T>(taps.len(), up)],
            up,
            down,
        )
        .expect("taps")
    }

    fn branch(&self) -> usize {
        self.taps.len() / self.up
    }
}

#[inline(never)]
fn resample_real<T: sdrk_core::RealSample, B: ResampleReal<T>>(
    backend: &B,
    state: &mut ResampleRealState<T, Vec<T>, Vec<T>, Vec<T>>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.resample_real(state, black_box(input), out));
}

#[inline(never)]
fn fir_interpolate_real<T: sdrk_core::RealSample, B: FirInterpolateReal<T>>(
    backend: &B,
    state: &mut FirInterpRealState<T, Vec<T>, Vec<T>, Vec<T>>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.fir_interpolate_real(state, black_box(input), out));
}

impl<T: RealNoise> Kernel for PolyRealK<T>
where
    Sdrk: ResampleReal<T> + FirInterpolateReal<T>,
    Scalar: ResampleReal<T> + FirInterpolateReal<T>,
    Reference: ResampleReal<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        let input = &self.buf[self.branch() - 1..];
        for _ in 0..k {
            let out = &mut self.out;
            match (which, &mut self.state) {
                (Impl::Ours, PolyRealState::Interpolate(s)) => {
                    fir_interpolate_real(&Sdrk, s, input, out);
                }
                (Impl::Scalar, PolyRealState::Interpolate(s)) => {
                    fir_interpolate_real(&Scalar, s, input, out);
                }
                (Impl::Ours, PolyRealState::Resample(s)) => resample_real(&Sdrk, s, input, out),
                (Impl::Scalar, PolyRealState::Resample(s)) => {
                    resample_real(&Scalar, s, input, out);
                }
                (Impl::Volk, _) => {
                    let (Some(gr), Some(x), Some(y)) =
                        (self.gr.as_mut(), T::as_f32(&self.buf), T::as_f32_mut(out))
                    else {
                        unreachable!("VOLK compares f32 only");
                    };
                    gr.filter(x, y);
                }
                (other, _) => unreachable!("the real polyphase filters have no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.state = Self::state(&self.taps, self.up, self.down);
        self.run(which, 1);
        // The interpolator is the resampler with `down = 1`.
        let mut s = Self::resampler(&self.taps, self.up, self.down);
        let mut want = vec![T::default(); self.out.len()];
        let p = Reference
            .resample_real(&mut s, &self.buf[self.branch() - 1..], &mut want)
            .expect("resample_real");
        // VOLK sees real history samples instead of zeros: compare only the outputs whose
        // windows lie in the input.
        let skip = self.branch() * self.up / self.down + 1;
        let len = p.produced;
        let f = |x: &[T]| x.iter().map(|v| v.as_f64()).collect::<Vec<f64>>();
        snr_db(&f(&want[skip..len]), &f(&self.out[skip..len]))
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours | Impl::Scalar => true,
            Impl::Volk => self.gr.is_some() && volk_sys::FULL,
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match (which, self.down == 1) {
            (Impl::Volk, true) => {
                "volk_32f_x2_dot_prod_32f_a per output as GNU Radio's interp_fir_filter_fff calls it"
            }
            (Impl::Volk, false) => {
                "volk_32f_x2_dot_prod_32f_a per output as GNU Radio's rational_resampler_fff calls it"
            }
            (Impl::Scalar, _) => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if self.gr.is_some() {
            &["volk_32f_x2_dot_prod_32f"]
        } else {
            &[]
        }
    }
}

// Another family can use this module without the entries of its own.
#[cfg(all(test, feature = "fir"))]
mod tests {
    use super::super::{Impl, Layout, prepare};

    #[test]
    fn the_fir_family_entries_run_every_implementation_they_support() {
        for name in [
            "fir_cq15",
            "fir_decimate_cq15",
            "fir_interpolate_cq15",
            "resample_cq15",
            "fir_scalar",
            "fir_cq15_scalar",
            "fir_decimate_scalar",
            "fir_decimate_cq15_scalar",
            "fir_interpolate_scalar",
            "fir_interpolate_cq15_scalar",
            "resample_scalar",
            "resample_cq15_scalar",
            "fir_interpolate_real_scalar",
            "fir_interpolate_real_q15_scalar",
            "resample_real_scalar",
            "resample_real_q15_scalar",
        ] {
            for misaligned in [false, true] {
                let mut kernel = prepare(name, Layout { n: 512, misaligned }).expect(name);
                for which in Impl::ALL {
                    if kernel.supports(which) {
                        kernel.run(which, 2);
                        let snr = kernel.accuracy(which);
                        assert!(snr > 60.0, "{name} {}: {snr} dB", which.name());
                    }
                }
            }
        }
    }
}
