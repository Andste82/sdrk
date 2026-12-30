//! `noise_floor`: a robust noise floor per bin of spectrum frames, and the floor estimator that
//! `emission_detect` runs too.
//!
//! The estimator has two stages. Stage 1 tracks a quantile of every bin over time (a
//! Robbins–Monro tracker whose gain follows the density of a noise bin of `spectrum`); stage 2
//! takes the lower median of the tracked values per segment of bins, drops the segments that
//! lie more than `occupied_db` above the 0.25 quantile `G` of the frame, and interpolates the
//! rest linearly over the bins. The bias of the quantile against the mean power of a noise bin
//! is taken off at the end (`bias: gamma`).

use sdrk_kernels::{Progress, Rate};

use super::{
    FRAME_FFT_SIZE, FrameCall, MAX_FRAME_LEN, check_count, frame_call, frame_progress,
    frame_timing, unknown,
};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Frame, FrameIn, FrameOut};
use crate::storage::{Plan, Storage};

/// Largest rate of the frames, in Hz: it bounds the length of the records of
/// `emission_detect`.
pub(crate) const MAX_FRAME_RATE_HZ: f64 = 4_294_967_296.0;

/// The parameter `time_quantile` of `noise_floor` and `emission_detect`.
pub(crate) const TIME_QUANTILE: ParamDesc = ParamDesc {
    name: "time_quantile",
    unit: Unit::Ratio,
    kind: ParamKind::F64 {
        min: 0.05,
        max: 0.5,
        default: Some(0.25),
    },
    typical: "0.25",
    mutability: Mutability::Runtime,
    description: "Quantile q that stage 1 tracks per bin over time, 0.05 to 0.5; a signal \
        present in a bin less than 1 - q of the time does not raise its floor.",
};

/// The parameter `time_frames` of `noise_floor` and `emission_detect`.
pub(crate) const TIME_FRAMES: ParamDesc = ParamDesc {
    name: "time_frames",
    unit: Unit::None,
    kind: ParamKind::I64 {
        min: 1,
        max: 65_536,
        default: Some(64),
    },
    typical: "64",
    mutability: Mutability::Runtime,
    description: "Time constant T of stage 1 in frames, 1 to 65536: the gain of the tracker \
        falls as 1 / n over the first T frames and then stays at 1 / T.",
};

/// The parameter `segment_bins` of `noise_floor` and `emission_detect`.
pub(crate) const SEGMENT_BINS: ParamDesc = ParamDesc {
    name: "segment_bins",
    unit: Unit::None,
    kind: ParamKind::I64 {
        min: 8,
        max: 65_536,
        default: Some(16),
    },
    typical: "16",
    mutability: Mutability::Build,
    description: "Bins per segment of stage 2, 8 to 65536: the frame is cut into \
        max(1, floor(fft_size / segment_bins)) segments, and an emission narrower than half a \
        segment does not move the median of its segment.",
};

/// The parameter `occupied_db` of `noise_floor` and `emission_detect`.
pub(crate) const OCCUPIED_DB: ParamDesc = ParamDesc {
    name: "occupied_db",
    unit: Unit::Decibel,
    kind: ParamKind::F64 {
        min: 0.5,
        max: 60.0,
        default: Some(6.0),
    },
    typical: "6",
    mutability: Mutability::Runtime,
    description: "dB above G, the 0.25 quantile of the tracked bins of the frame, at which \
        the median of a segment marks it occupied; the floor there is interpolated from the \
        free segments on both sides.",
};

/// The parameter `bias` of `noise_floor` and `emission_detect`.
pub(crate) const BIAS: ParamDesc = ParamDesc {
    name: "bias",
    unit: Unit::None,
    kind: ParamKind::Choice {
        options: &["gamma", "none"],
        default: 0,
    },
    typical: "gamma for frames of spectrum, none for smoothed, held or reduced frames",
    mutability: Mutability::Build,
    description: "gamma: the floor is the mean power of a noise bin of spectrum, by the model \
        of a gamma distributed bin of averaged windows; none: the tracked quantile itself.",
};

/// What the descriptions of `noise_floor` and `emission_detect` say about the floor.
macro_rules! floor_details {
    () => {
        "Stage 1 tracks the quantile q = time_quantile of every bin over time: with c values \
        seen, m += ((q - [x < m]) / f) / min(c, T) (the first value is taken as it is), where \
        f is the density of the dB value of a noise bin of spectrum at its q quantile (gamma \
        distributed with K = max(1, averaged) windows, from the metadata of the frame) and \
        T = time_frames. Stage 2 cuts the frame into max(1, floor(fft_size / segment_bins)) \
        segments, takes the lower median of the tracked values of each and the 0.25 quantile \
        G of all of them, drops the segments whose median lies more than occupied_db above G, \
        and interpolates the rest linearly over the bins (held constant beyond the first and \
        the last); without a free segment the floor is G. With bias gamma the bias of the \
        quantile against the mean power of a noise bin is taken off. The reference is the \
        frame itself, so a carrier or a station present from the first frame on is no part \
        of its floor, the first frame included. A value that is not finite (NaN, +inf or \
        -inf) means no value and is skipped; the floor of a bin without any value is \
        interpolated as well, and NaN only while no bin has a value. reset clears the \
        tracker, for example after a retune. Pitfalls: the floor follows a rise of the noise \
        at q / (f T) dB per frame and a fall at (1 - q) / (f T) (0.079 and 0.24 dB per frame \
        at K = 1, q = 0.25, T = 64); the correction is calibrated for frames straight from \
        spectrum, so behind spectrum_smooth, spectrum_hold or spectrum_reduce take bias none; \
        the bin positions of a spectrum_reduce frame are off by less than half an output bin. \
        The rate of the frames is that of the samples of the spectrum, at most 2^32 Hz."
    };
}
pub(crate) use floor_details;

/// Description of the `noise_floor` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "noise_floor",
    summary: "Estimates a robust noise floor per bin of spectrum frames (quantile over time, \
        segment medians over frequency).",
    details: concat!(
        "Reads frames of fft_size dB values in the order of spectrum (DC at fft_size / 2) and \
        writes for each a frame of the floor per bin in dB, in the same order; the metadata \
        of the input frame is passed on. ",
        floor_details!(),
        " Storage: 12 fft_size bytes and 4 bytes per segment (12.25 KiB at the defaults)."
    ),
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Frame {
            len_param: "fft_size",
        }],
        description: "Spectrum frames of fft_size dB values, as spectrum writes them.",
    }],
    outputs: &[PortDesc {
        name: "floor",
        types: &[PortType::Frame {
            len_param: "fft_size",
        }],
        description: "The noise floor per bin in dB, one frame per input frame.",
    }],
    params: &[
        FRAME_FFT_SIZE,
        TIME_QUANTILE,
        TIME_FRAMES,
        SEGMENT_BINS,
        OCCUPIED_DB,
        BIAS,
    ],
    required: &[],
};

/// The correction of the floor (`bias`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum NoiseFloorBias {
    /// The mean power of a noise bin, by the gamma model of a bin of `spectrum`.
    #[default]
    Gamma,
    /// The tracked quantile itself.
    None,
}

impl NoiseFloorBias {
    /// The choice index of the description.
    pub const fn index(self) -> u16 {
        match self {
            Self::Gamma => 0,
            Self::None => 1,
        }
    }

    /// The bias of a choice index.
    pub fn from_index(index: u16) -> Result<Self> {
        match index {
            0 => Ok(Self::Gamma),
            1 => Ok(Self::None),
            _ => Err(Error::InvalidParameter {
                name: "bias",
                reason: "unknown choice",
            }),
        }
    }
}

/// Configuration of [`NoiseFloorBlock`]; the floor part of
/// [`EmissionDetectConfig`](crate::EmissionDetectConfig).
///
/// ```
/// use sdrk_blocks::NoiseFloorConfig;
/// let cfg = NoiseFloorConfig { fft_size: 4096, ..NoiseFloorConfig::default() };
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(2_400_000)?).is_ok());
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(5_000_000_000)?).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseFloorConfig {
    /// Values of a frame, 1 to 65536.
    pub fft_size: usize,
    /// Quantile of stage 1, 0.05 to 0.5.
    pub time_quantile: f64,
    /// Time constant of stage 1 in frames, 1 to 65536.
    pub time_frames: usize,
    /// Bins per segment of stage 2, 8 to 65536.
    pub segment_bins: usize,
    /// dB above `G` that mark a segment occupied, 0.5 to 60.
    pub occupied_db: f64,
    /// The correction of the floor.
    pub bias: NoiseFloorBias,
}

impl Default for NoiseFloorConfig {
    fn default() -> Self {
        Self {
            fft_size: 1024,
            time_quantile: 0.25,
            time_frames: 64,
            segment_bins: 16,
            occupied_db: 6.0,
            bias: NoiseFloorBias::Gamma,
        }
    }
}

/// `OutOfRange` unless `min <= v <= max`.
pub(crate) fn check_f64(name: &'static str, v: f64, min: f64, max: f64) -> Result<()> {
    if v >= min && v <= max {
        Ok(())
    } else {
        Err(Error::OutOfRange {
            name,
            min,
            max,
            got: v,
        })
    }
}

impl NoiseFloorConfig {
    /// Checks the configuration and the rate of the frames (at most 2^32 Hz).
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        check_count("fft_size", self.fft_size, 1, MAX_FRAME_LEN)?;
        check_f64("time_quantile", self.time_quantile, 0.05, 0.5)?;
        check_count("time_frames", self.time_frames, 1, 65_536)?;
        check_count("segment_bins", self.segment_bins, 8, 65_536)?;
        check_f64("occupied_db", self.occupied_db, 0.5, 60.0)?;
        check_f64("rate_hz", rate_in.as_f64(), 0.0, MAX_FRAME_RATE_HZ)
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// ```
    /// use sdrk_blocks::{NoiseFloorBias, NoiseFloorConfig, ParamValue};
    /// let mut cfg = NoiseFloorConfig::default();
    /// cfg.set("bias", ParamValue::Choice(1))?;
    /// assert_eq!(cfg.bias, NoiseFloorBias::None);
    /// assert!(cfg.set("segment_bins", ParamValue::I64(4)).is_err());
    /// # Ok::<(), sdrk_blocks::Error>(())
    /// ```
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        self.put(p.name, value)
    }

    /// Writes a checked value.
    pub(crate) fn put(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "fft_size" => self.fft_size = value.as_usize()?,
            "time_quantile" => self.time_quantile = value.as_f64()?,
            "time_frames" => self.time_frames = value.as_usize()?,
            "segment_bins" => self.segment_bins = value.as_usize()?,
            "occupied_db" => self.occupied_db = value.as_f64()?,
            "bias" => self.bias = NoiseFloorBias::from_index(value.as_choice()?)?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "fft_size" => Ok(ParamValue::I64(self.fft_size as i64)),
            "time_quantile" => Ok(ParamValue::F64(self.time_quantile)),
            "time_frames" => Ok(ParamValue::I64(self.time_frames as i64)),
            "segment_bins" => Ok(ParamValue::I64(self.segment_bins as i64)),
            "occupied_db" => Ok(ParamValue::F64(self.occupied_db)),
            "bias" => Ok(ParamValue::Choice(self.bias.index())),
            _ => unknown(),
        }
    }

    /// Number of segments of stage 2.
    pub(crate) fn segments(&self) -> usize {
        (self.fft_size / self.segment_bins).max(1)
    }
}

// ------------------------------------------------------------------------- the model

/// The regularised lower incomplete gamma function `P(a, z)` by its power series, the terms
/// summed until one is below `1e-17` of the sum.
fn gamma_p(a: f64, z: f64) -> f64 {
    if z <= 0.0 {
        return 0.0;
    }
    let mut term = 1.0 / a;
    let mut sum = term;
    let mut d = a;
    // A bound against a series that never ends (it ends long before for every finite input).
    for _ in 0..(1u32 << 26) {
        d += 1.0;
        term *= z / d;
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum * libm::exp(a * libm::log(z) - z - libm::lgamma(a))
}

/// The model of a noise bin with `k` windows averaged, at the quantile `q`: the quantile `x_q`
/// of a gamma variable of mean 1 (64 halvings of `[0, 1]`), and the density of its dB value
/// at `x_q`, per dB.
pub(crate) fn noise_model(k: u32, q: f64) -> (f64, f64) {
    let kf = f64::from(k.max(1));
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..64 {
        let mid = f64::midpoint(lo, hi);
        if gamma_p(kf, kf * mid) < q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let x = f64::midpoint(lo, hi);
    let g = libm::exp(kf * libm::log(kf) + (kf - 1.0) * libm::log(x) - kf * x - libm::lgamma(kf));
    (x, g * x * core::f64::consts::LN_10 / 10.0)
}

/// The constants of stage 1 and of the correction, rounded once to `f32`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Model {
    /// The `K` and `q` they were computed for.
    k: u32,
    q: f64,
    /// The bias in dB (0 for `bias: none`).
    b32: f32,
    /// `1 / f`.
    inv_f32: f32,
    q32: f32,
}

impl Model {
    fn new(k: u32, q: f64, bias: NoiseFloorBias) -> Self {
        let (x_q, density) = noise_model(k, q);
        let bias_db = match bias {
            NoiseFloorBias::Gamma => 10.0 * libm::log10(x_q),
            NoiseFloorBias::None => 0.0,
        };
        Self {
            k,
            q,
            b32: bias_db as f32,
            inv_f32: (1.0 / density) as f32,
            q32: q as f32,
        }
    }
}

// --------------------------------------------------------------------- the estimator

/// The noise floor estimator of `noise_floor` and `emission_detect`: the tracker per bin, the
/// scratch of the order statistics and the segment medians, all in the block's storage.
pub(crate) struct Floor<S: Storage> {
    pub(crate) config: NoiseFloorConfig,
    m: S::Buf<f32>,
    c: S::Buf<u32>,
    /// The scratch of the selections; after [`Floor::update`] free for the caller.
    pub(crate) scratch: S::Buf<f32>,
    mu: S::Buf<f32>,
    model: Option<Model>,
    /// Values of the last frame that were not finite.
    pub(crate) no_value: usize,
}

impl<S: Storage> Floor<S> {
    /// Takes the buffers of the estimator from `storage` (in the order of [`Floor::plan`]).
    pub(crate) fn new(config: &NoiseFloorConfig, storage: &mut S) -> Result<Self> {
        let n = config.fft_size;
        let mut m = storage.alloc::<f32>(n)?;
        m.as_mut().fill(f32::NAN);
        let c = storage.alloc::<u32>(n)?;
        let scratch = storage.alloc::<f32>(n)?;
        let mu = storage.alloc::<f32>(config.segments())?;
        Ok(Self {
            config: *config,
            m,
            c,
            scratch,
            mu,
            model: None,
            no_value: 0,
        })
    }

    /// Adds the buffers of the estimator to `plan`.
    pub(crate) fn plan(config: &NoiseFloorConfig, plan: &mut Plan) -> Result<()> {
        plan.add::<f32>(config.fft_size)?;
        plan.add::<u32>(config.fft_size)?;
        plan.add::<f32>(config.fft_size)?;
        plan.add::<f32>(config.segments())
    }

    /// Clears the tracker; the parameters stay.
    pub(crate) fn reset(&mut self) {
        self.m.as_mut().fill(f32::NAN);
        self.c.as_mut().fill(0);
        self.no_value = 0;
    }

    /// Changes a run-time parameter of the floor (checked by the caller).
    pub(crate) fn set_runtime(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "time_quantile" | "time_frames" | "occupied_db" => self.config.put(name, value),
            _ => unknown(),
        }
    }

    /// Runs both stages on the frame `x` with `averaged` windows per bin and writes the floor
    /// per bin into `out` (`fft_size` values each).
    pub(crate) fn update(&mut self, x: &[f32], averaged: u32, out: &mut [f32]) {
        let k = averaged.max(1);
        let q = self.config.time_quantile;
        let model = match self.model {
            Some(m) if m.k == k && m.q == q => m,
            _ => {
                let m = Model::new(k, q, self.config.bias);
                self.model = Some(m);
                m
            }
        };
        self.track(x, model);
        self.spread(model.b32, out);
    }

    /// Stage 1 over time, per bin.
    fn track(&mut self, x: &[f32], model: Model) {
        let t = self.config.time_frames.min(65_536) as u32;
        let tf = t as f32;
        // The steps at the cap `T`: the expression of every other count, with the same bits.
        let (up, down) = (
            ((model.q32 - 0.0) * model.inv_f32) / tf,
            ((model.q32 - 1.0) * model.inv_f32) / tf,
        );
        let mut no_value = 0usize;
        for ((&v, m), c) in x.iter().zip(self.m.as_mut()).zip(self.c.as_mut()) {
            if !v.is_finite() {
                no_value += 1;
                continue;
            }
            *c = c.saturating_add(1);
            if *c == 1 {
                *m = v;
                continue;
            }
            let below = v < *m;
            let n = (*c).min(t);
            let step = if n == t {
                if below { down } else { up }
            } else {
                let ind = if below { 1.0 } else { 0.0 };
                ((model.q32 - ind) * model.inv_f32) / n as f32
            };
            *m += step;
        }
        self.no_value = no_value;
    }

    /// Stage 2 over frequency: the segment medians, `G`, the occupied segments and the
    /// interpolation, minus the bias `b32`.
    fn spread(&mut self, b32: f32, out: &mut [f32]) {
        let n = self.config.fft_size;
        let segs = self.config.segments();
        // G: the 0.25 quantile of every tracked bin.
        let g = select_finite(self.m.as_ref(), self.scratch.as_mut(), |cnt| (cnt - 1) / 4);
        if g.is_nan() {
            out.fill(f32::NAN);
            return;
        }
        let limit = g + self.config.occupied_db as f32;
        let (m, scratch) = (self.m.as_ref(), self.scratch.as_mut());
        for (j, mu) in self.mu.as_mut().iter_mut().enumerate() {
            let bins = m.get(seg_start(j, n, segs)..seg_start(j + 1, n, segs));
            let med = bins.map_or(f32::NAN, |b| select_finite(b, scratch, |cnt| (cnt - 1) / 2));
            *mu = if med > limit { f32::NAN } else { med };
        }
        interpolate(self.mu.as_ref(), n, g, b32, out);
    }
}

/// The first bin of segment `j` of `segs` over `n` bins: `floor(j n / segs)`.
fn seg_start(j: usize, n: usize, segs: usize) -> usize {
    ((j as u64 * n as u64) / segs.max(1) as u64) as usize
}

/// The order statistic of rank `rank(count)` of the finite values of `values` (NaN without
/// one), selected in place in `scratch` (at least as long as `values`).
pub(crate) fn select_finite(
    values: &[f32],
    scratch: &mut [f32],
    rank: impl FnOnce(usize) -> usize,
) -> f32 {
    let mut cnt = 0;
    for (&v, s) in values
        .iter()
        .filter(|v| v.is_finite())
        .zip(scratch.iter_mut())
    {
        *s = v;
        cnt += 1;
    }
    let Some(finite) = scratch.get_mut(..cnt) else {
        return f32::NAN;
    };
    if cnt == 0 {
        return f32::NAN;
    }
    let r = rank(cnt).min(cnt - 1);
    let (_, v, _) = finite.select_nth_unstable_by(r, f32::total_cmp);
    *v
}

/// Linear interpolation in dB of the finite segment medians `mu` over the centres of their
/// segments, held constant before the first and after the last, minus `b32`; `g - b32`
/// everywhere without a finite median.
fn interpolate(mu: &[f32], n: usize, g: f32, b32: f32, out: &mut [f32]) {
    let segs = mu.len();
    // The finite medians with the first bin at or behind their centre: (centre, median, bin).
    let point = |j: usize| -> Option<(f32, f32, usize)> {
        let v = *mu.get(j)?;
        if v.is_nan() {
            return None;
        }
        let (s0, s1) = (seg_start(j, n, segs), seg_start(j + 1, n, segs));
        Some(((s0 + s1) as f32 * 0.5 - 0.5, v, usize::midpoint(s0, s1)))
    };
    let mut left: Option<(f32, f32, usize)> = None;
    let mut from = 0usize;
    for j in 0..segs {
        let Some(right) = point(j) else {
            continue;
        };
        let bins = out.get_mut(from..right.2.min(n)).unwrap_or_default();
        match left {
            None => bins.fill(right.1 - b32),
            Some((c0, v0, _)) => {
                let slope = (right.1 - v0) / (right.0 - c0);
                for (k, o) in (from..).zip(bins.iter_mut()) {
                    *o = (v0 + slope * (k as f32 - c0)) - b32;
                }
            }
        }
        from = right.2.min(n).max(from);
        left = Some(right);
    }
    let rest = out.get_mut(from..).unwrap_or_default();
    match left {
        Some((_, v, _)) => rest.fill(v - b32),
        None => rest.fill(g - b32),
    }
}

// ------------------------------------------------------------------------- the block

/// The noise floor per bin of spectrum frames.
///
/// ```
/// use sdrk_blocks::{
///     ArenaStorage, Block, FrameIn, FrameMeta, FrameOut, NoiseFloorBlock, NoiseFloorConfig,
/// };
/// use sdrk_kernels::Rate;
/// let cfg = NoiseFloorConfig { fft_size: 64, ..NoiseFloorConfig::default() };
/// let rate = Rate::hz(48_000)?;
/// let bytes = NoiseFloorBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut arena = ArenaStorage::new(&mut mem);
/// let mut block = NoiseFloorBlock::new(&cfg, rate, &mut arena)?;
/// let mut frame = [-80.0f32; 64];
/// frame[20] = -20.0; // a carrier: no part of the floor
/// let meta = FrameMeta { first_sample: 0, averaged: 1, exponent: 0 };
/// let (mut floor, mut out_meta) = ([0.0f32; 64], None);
/// let out = FrameOut { values: &mut floor, meta: &mut out_meta };
/// block.process(FrameIn { values: &frame, meta }, out)?;
/// // -80 dB plus the bias of the 0.25 quantile of a noise bin of one window (5.4 dB)
/// assert!((floor[20] + 74.6).abs() < 0.1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct NoiseFloorBlock<S: Storage> {
    floor: Floor<S>,
}

impl<S: Storage> core::fmt::Debug for NoiseFloorBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NoiseFloorBlock")
            .field("config", &self.floor.config)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> NoiseFloorBlock<S> {
    /// Creates the block; the tracker and the scratch come from `storage`.
    pub fn new(config: &NoiseFloorConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        Ok(Self {
            floor: Floor::new(config, storage)?,
        })
    }

    /// Exact bytes of storage the block needs for an arena that starts at a 16-byte aligned
    /// address.
    pub fn storage_bytes(config: &NoiseFloorConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        Floor::<S>::plan(config, &mut plan)?;
        Ok(plan.bytes())
    }

    /// The frames keep the rate of the samples they came from; this returns the input rate.
    pub fn rate_out(config: &NoiseFloorConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in)
    }

    /// The configuration in use.
    pub fn config(&self) -> &NoiseFloorConfig {
        &self.floor.config
    }
}

impl<S: Storage> Block for NoiseFloorBlock<S> {
    type In = Frame;
    type Out = Frame;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn frame_len(&self) -> usize {
        self.floor.config.fft_size
    }

    fn process(&mut self, input: FrameIn<'_>, output: FrameOut<'_>) -> Result<Progress> {
        let n = self.floor.config.fft_size;
        let Some(FrameCall { x, y, meta }) = frame_call(input, output, n, n)? else {
            return Ok(frame_progress(false));
        };
        self.floor.update(x, input.meta.averaged, y);
        *meta = Some(input.meta);
        Ok(frame_progress(true))
    }

    fn timing(&self) -> BlockTiming {
        frame_timing()
    }

    fn min_input(&self) -> usize {
        1
    }

    fn map_index(&self, rel_in: u64) -> u64 {
        rel_in
    }

    fn reset(&mut self) {
        self.floor.reset();
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        self.floor.set_runtime(name, value)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.floor.config.get(name)
    }
}
