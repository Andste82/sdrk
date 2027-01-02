//! `pulse_describe`: the pulses of the detector of `burst_detect` on one `C32` stream,
//! described by their edges, droop, repetition and the fit of their instantaneous frequency
//! (the engine `freq_fit`), as JSON records.

#![allow(
    clippy::many_single_char_names,
    reason = "the names of the formulas of the specification (m, E, L, p, y, a)"
)]

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_core::kernels::differential::DifferentialDetect;
use sdrk_core::kernels::moving_sum::MovingSum;
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_kernels::{Delay, Progress, Rate, RatioKind, Sdrk};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::burst_detect::{
    BURST_DETECT_MAX_WINDOW, BurstFigures, DETECTOR_PARAMS, NoiseFigures, check_detector,
    check_hysteresis, records_bound,
};
use super::burst_detector::{Derived, Detector, DetectorParams, DetectorSink, Step};
use super::freq_fit::{FIT_MIN_POINTS, FitEngine, FreqModel};
use super::inst_freq_fit::model;
use super::record::{db, num, sci};
use super::{check_count, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// The fewest `points` of the series of a pulse.
pub const PULSE_DESCRIBE_MIN_POINTS: usize = 16;
/// The most `points`.
pub const PULSE_DESCRIBE_MAX_POINTS: usize = 4096;
/// The largest `edge_smooth`.
pub const PULSE_DESCRIBE_MAX_SMOOTH: usize = 64;
/// The largest `edge_span`.
pub const PULSE_DESCRIBE_MAX_SPAN: usize = 4096;

/// The least `snr_db` of a pulse whose edges are measured: the edges lie in the noise below
/// 20 dB, and the SNR of a pulse of 20 dB reads up to 0.3 dB low (its edges lower the mean
/// level, the noise estimate spreads), so 1 dB below (B-pulse_describe-2).
const EDGE_SNR_DB: f64 = 19.0;

/// Pending records of one sample: a pulse that waited for its edges, the pulse that ends and a
/// noise record.
const QUEUE: usize = 3;

/// Description of the `pulse_describe` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "pulse_describe",
    summary: "Describes the pulses of a c32 stream: edges, droop, repetition interval and the fit of their instantaneous frequency.",
    details: "The detector of burst_detect with its parameters: every burst of burst_detect \
        (output records) is a pulse with the same index, len, level_dbfs, snr_db and \
        truncated, and the noise records are those of burst_detect with bursts named pulses. \
        The series of a pulse: from the sample where the detector becomes busy to its end, \
        blocks of D samples (D = 1 at first; when points blocks are full, neighbouring pairs \
        are added and D doubles) of the lag sums Y_j and the powers P_j, fitted by the engine \
        of inst_freq_fit at the end of the pulse (its model and slope). The edges from the raw \
        powers of 2 E + L + 1 samples around the sample where the detector becomes busy and \
        around the tentative end (E = edge_span, L = window): the centred moving mean of m = \
        edge_smooth samples, the amplitude a = sqrt(max(mean - Nz, 0)) against the noise Nz, \
        the levels 0.1 and 0.9 of top = sqrt(max(P_mid - Nz, 0)) (P_mid the mean power of the \
        points centred in the middle half of the pulse), crossings interpolated linearly; rise \
        from the last upward crossing of 0.1 top before the first of 0.9 top, fall from the \
        last downward crossing of 0.9 top to the first of 0.1 top after it. One record per \
        pulse, written once its edges are in (at most E samples after its end, at once when \
        the next pulse begins): {type pulse, len, level_dbfs, snr_db, freq_hz (fs arg(sum Y) \
        / (2 pi), from 6 dB SNR and 2 samples), rise_s, fall_s (from 19 dB SNR, both crossings \
        inside the snapshot; none for a pulse begun after a cut, no fall for a cut pulse), \
        droop_db (10 log10(P_4 / P_1) of the mean powers of the points centred in the first \
        and last quarter of the middle three quarters, from 10 dB SNR and 2 points each), \
        pri_s (from the start of the pulse before), model (null below 16 valid points), \
        slope_hz_s (linear, chirp), truncated}, with the index of its start. With a NaN or an \
        infinity in the pulse every figure but len and truncated is null. The rate is 1 Hz to \
        2^32 - 1 Hz. Storage: that of burst_detect, 24 points + 20 Nf bytes for the series \
        and the engine (Nf = 2^ceil(log2 2 points)), 4 (3 (2 E + L + 1)) bytes for the \
        edges.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "The complex samples, full scale 1.0 per component.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "Pulse and noise records as JSON text packets.",
    }],
    params: &[
        DETECTOR_PARAMS[0],
        DETECTOR_PARAMS[1],
        DETECTOR_PARAMS[2],
        DETECTOR_PARAMS[3],
        DETECTOR_PARAMS[4],
        DETECTOR_PARAMS[5],
        DETECTOR_PARAMS[6],
        ParamDesc {
            name: "points",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: PULSE_DESCRIBE_MIN_POINTS as i64,
                max: PULSE_DESCRIBE_MAX_POINTS as i64,
                default: Some(256),
            },
            typical: "256",
            mutability: Mutability::Build,
            description: "The most points of the series of a pulse, 16 to 4096.",
        },
        ParamDesc {
            name: "edge_smooth",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 1,
                max: PULSE_DESCRIBE_MAX_SMOOTH as i64,
                default: Some(4),
            },
            typical: "4",
            mutability: Mutability::Build,
            description: "m, the moving mean of the power before the edge levels, 1 to 64 \
                samples.",
        },
        ParamDesc {
            name: "edge_span",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 8,
                max: PULSE_DESCRIBE_MAX_SPAN as i64,
                default: Some(64),
            },
            typical: "64",
            mutability: Mutability::Build,
            description: "E, the samples kept on each side of an edge, 8 to 4096.",
        },
    ],
    required: &[],
};

/// Configuration of [`PulseDescribeBlock`]: the detector of `burst_detect` and the
/// description of the pulses.
///
/// ```
/// use sdrk_blocks::PulseDescribeConfig;
/// let cfg = PulseDescribeConfig { points: 1024, ..PulseDescribeConfig::default() };
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(1_000_000)?).is_ok());
/// let bad = PulseDescribeConfig { edge_span: 4, ..PulseDescribeConfig::default() };
/// assert!(bad.validate(sdrk_kernels::Rate::hz(1_000_000)?).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PulseDescribeConfig {
    /// Start of a pulse above the noise in dB, 1 to 60 (runtime).
    pub threshold_db: f64,
    /// The end lies this far below the start level, 0 to `threshold_db` (runtime).
    pub hysteresis_db: f64,
    /// Length `L` of the moving mean in samples, 1 to 1024.
    pub window: usize,
    /// Span of the noise estimate in seconds, 1e-3 to 60.
    pub noise_window_s: f64,
    /// Shortest reported pulse in seconds, 0 to 3600 (runtime).
    pub min_duration_s: f64,
    /// Shortest gap between two pulses in seconds, 0 to 3600 (runtime).
    pub min_gap_s: f64,
    /// Longest pulse in seconds, 1e-6 to 3600, at most `2^40` samples.
    pub max_duration_s: f64,
    /// The most points of the series of a pulse, 16 to 4096.
    pub points: usize,
    /// `m`, the moving mean of the power before the edge levels, 1 to 64 samples.
    pub edge_smooth: usize,
    /// `E`, the samples kept on each side of an edge, 8 to 4096.
    pub edge_span: usize,
}

impl Default for PulseDescribeConfig {
    fn default() -> Self {
        Self {
            threshold_db: 10.0,
            hysteresis_db: 3.0,
            window: 16,
            noise_window_s: 0.1,
            min_duration_s: 0.0,
            min_gap_s: 0.0,
            max_duration_s: 1.0,
            points: 256,
            edge_smooth: 4,
            edge_span: 64,
        }
    }
}

impl PulseDescribeConfig {
    /// Checks the configuration against the input rate (1 Hz to 2^32 - 1 Hz).
    ///
    /// # Errors
    /// `OutOfRange` for a parameter or a rate outside its range, `InvalidParameter` for a
    /// `hysteresis_db` above `threshold_db` or a `max_duration_s` that is not 1 to 2^40
    /// samples.
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        check_count(
            "points",
            self.points,
            PULSE_DESCRIBE_MIN_POINTS,
            PULSE_DESCRIBE_MAX_POINTS,
        )?;
        check_count(
            "edge_smooth",
            self.edge_smooth,
            1,
            PULSE_DESCRIBE_MAX_SMOOTH,
        )?;
        check_count("edge_span", self.edge_span, 8, PULSE_DESCRIBE_MAX_SPAN)?;
        check_detector(&self.detector(), rate_in)
    }

    fn detector(&self) -> DetectorParams {
        DetectorParams {
            threshold_db: self.threshold_db,
            hysteresis_db: self.hysteresis_db,
            window: self.window,
            noise_window_s: self.noise_window_s,
            min_duration_s: self.min_duration_s,
            min_gap_s: self.min_gap_s,
            max_duration_s: self.max_duration_s,
        }
    }

    /// The raw powers of an edge snapshot, `2 E + L + 1`.
    fn snapshot(&self) -> usize {
        2 * self.edge_span + self.window.min(BURST_DETECT_MAX_WINDOW) + 1
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        self.put(p.name, value)
    }

    fn put(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "threshold_db" => self.threshold_db = value.as_f64()?,
            "hysteresis_db" => self.hysteresis_db = value.as_f64()?,
            "window" => self.window = value.as_usize()?,
            "noise_window_s" => self.noise_window_s = value.as_f64()?,
            "min_duration_s" => self.min_duration_s = value.as_f64()?,
            "min_gap_s" => self.min_gap_s = value.as_f64()?,
            "max_duration_s" => self.max_duration_s = value.as_f64()?,
            "points" => self.points = value.as_usize()?,
            "edge_smooth" => self.edge_smooth = value.as_usize()?,
            "edge_span" => self.edge_span = value.as_usize()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        let count = |v: usize| Ok(ParamValue::I64(i64::try_from(v).unwrap_or(i64::MAX)));
        match name {
            "threshold_db" => Ok(ParamValue::F64(self.threshold_db)),
            "hysteresis_db" => Ok(ParamValue::F64(self.hysteresis_db)),
            "window" => count(self.window),
            "noise_window_s" => Ok(ParamValue::F64(self.noise_window_s)),
            "min_duration_s" => Ok(ParamValue::F64(self.min_duration_s)),
            "min_gap_s" => Ok(ParamValue::F64(self.min_gap_s)),
            "max_duration_s" => Ok(ParamValue::F64(self.max_duration_s)),
            "points" => count(self.points),
            "edge_smooth" => count(self.edge_smooth),
            "edge_span" => count(self.edge_span),
            _ => unknown(),
        }
    }
}

/// The figures of one `pulse` record, unrounded; `None` for a figure that is not valid or not
/// finite (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PulseFigures {
    /// The first sample of the pulse (the packet index of its record), as `burst_detect`.
    pub start: u64,
    /// Its length in samples, as `burst_detect`.
    pub len: u64,
    /// `10 log10` of the mean energy over the pulse in dBFS, as `burst_detect`.
    pub level_dbfs: Option<f64>,
    /// The SNR against the noise at its start in dB, as `burst_detect`.
    pub snr_db: Option<f64>,
    /// The noise at its start in dBFS, as `burst_detect`.
    pub noise_dbfs: Option<f64>,
    /// The power-weighted mean frequency of the series in Hz.
    pub freq_hz: Option<f64>,
    /// The 10–90 % time of the rise in seconds.
    pub rise_s: Option<f64>,
    /// The 90–10 % time of the fall in seconds.
    pub fall_s: Option<f64>,
    /// `10 log10(P_4 / P_1)`, the last against the first quarter of the middle three quarters.
    pub droop_db: Option<f64>,
    /// The time from the start of the pulse before in seconds.
    pub pri_s: Option<f64>,
    /// The model of the instantaneous frequency.
    pub model: Option<FreqModel>,
    /// Its slope in Hz/s (`linear`, `chirp`).
    pub slope_hz_s: Option<f64>,
    /// Whether the pulse was cut at `max_duration_s`.
    pub truncated: bool,
}

impl PulseFigures {
    const EMPTY: Self = Self {
        start: 0,
        len: 0,
        level_dbfs: None,
        snr_db: None,
        noise_dbfs: None,
        freq_hz: None,
        rise_s: None,
        fall_s: None,
        droop_db: None,
        pri_s: None,
        model: None,
        slope_hz_s: None,
        truncated: false,
    };

    fn write(&self, j: &mut JsonBuf, d: usize) -> core::fmt::Result {
        let v = |o: Option<f64>| o.unwrap_or(f64::NAN);
        write!(j, "{{\"type\":\"pulse\",\"len\":{},", self.len)?;
        db(j, "level_dbfs", v(self.level_dbfs))?;
        j.write_char(',')?;
        db(j, "snr_db", v(self.snr_db))?;
        j.write_char(',')?;
        num(j, "freq_hz", v(self.freq_hz), d)?;
        j.write_char(',')?;
        sci(j, "rise_s", v(self.rise_s))?;
        j.write_char(',')?;
        sci(j, "fall_s", v(self.fall_s))?;
        j.write_char(',')?;
        db(j, "droop_db", v(self.droop_db))?;
        j.write_char(',')?;
        sci(j, "pri_s", v(self.pri_s))?;
        j.write_char(',')?;
        model(j, "model", self.model)?;
        j.write_char(',')?;
        sci(j, "slope_hz_s", v(self.slope_hz_s))?;
        write!(j, ",\"truncated\":{}}}", self.truncated)
    }
}

/// A record waiting for room in the output: a pulse by its slot, or a noise record.
#[derive(Debug, Clone, Copy)]
enum Rec {
    Pulse(usize),
    Noise(NoiseFigures),
}

/// The open block of a series: its lag sum, its power, its samples, whether one is not
/// finite.
#[derive(Debug, Clone, Copy, Default)]
struct Part {
    re: f64,
    im: f64,
    p: f64,
    n: u64,
}

/// The series at the tentative end: the full points and the open block before it.
#[derive(Debug, Clone, Copy, Default)]
struct Mark {
    points: usize,
    part: Part,
    bad: bool,
}

/// A pulse whose record waits for an edge snapshot, by its slot.
#[derive(Debug, Clone, Copy)]
struct Waiting {
    slot: usize,
    /// The amplitude of the middle half and the noise, for the edge levels.
    top: f64,
    nz: f64,
    /// Whether its rise and fall are measured.
    rise: bool,
    fall: bool,
}

/// The pulses of the block: the sink of the detector.
struct Out<S: Storage> {
    fs: f64,
    decimals: usize,
    max_points: usize,
    smooth: usize,
    span: u64,
    engine: FitEngine<S>,
    /// The series of the pulse in progress: active, its first sample, the samples per point,
    /// the full points, the open block, a non-finite sample, the mark of the tentative end,
    /// whether it began with a rise.
    active: bool,
    on: u64,
    block: u64,
    points: usize,
    part: Part,
    bad: bool,
    mark: Option<Mark>,
    rising: bool,
    /// The last raw powers, the rise and fall snapshots, their lengths and the samples they
    /// are due at.
    ring: S::Buf<f32>,
    rise: S::Buf<f32>,
    fall: S::Buf<f32>,
    rise_len: usize,
    fall_len: usize,
    rise_due: Option<u64>,
    fall_due: Option<u64>,
    waiting: Option<Waiting>,
    /// The figures of the pulses: the waiting one, the queued one and the last queued
    /// (`last`) are at most two (a record is written before the next pulse ends).
    slots: [PulseFigures; 2],
    prev_start: Option<u64>,
    queue: [Option<Rec>; QUEUE],
    last: Option<usize>,
}

/// The kind `pulse_describe`: the `pulse` and `noise` records of
/// `docs/blocks/pulse_describe.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, FreqModel, Packet, PulseDescribeBlock, PulseDescribeConfig};
/// use sdrk_kernels::{C32, Rate};
/// let cfg = PulseDescribeConfig { noise_window_s: 0.001, ..PulseDescribeConfig::default() };
/// let rate = Rate::hz(1_000_000)?;
/// let bytes = PulseDescribeBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut pd = PulseDescribeBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // Quiet noise-free carrier, then a pulse of 500 samples at 20 kHz.
/// let mut x = vec![C32::new(1e-3, 0.0); 20_000];
/// for (n, s) in x[10_000..10_500].iter_mut().enumerate() {
///     let p = core::f64::consts::TAU * 0.02 * n as f64;
///     *s = C32::new(0.1 * p.cos() as f32, 0.1 * p.sin() as f32);
/// }
/// let mut out = vec![Packet::default(); 64];
/// let p = pd.process(&x, &mut out)?;
/// let f = pd.last_pulse().unwrap();
/// assert_eq!((f.start, f.len, f.model), (10_000, 500, Some(FreqModel::Constant)));
/// assert!((f.freq_hz.unwrap() - 20_000.0).abs() < 1.0);
/// assert!(out[..p.produced].iter().any(|r| r.data().starts_with(b"{\"type\":\"pulse\"")));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct PulseDescribeBlock<S: Storage> {
    config: PulseDescribeConfig,
    det: Detector<S>,
    out: Out<S>,
}

impl<S: Storage> core::fmt::Debug for PulseDescribeBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PulseDescribeBlock")
            .field("config", &self.config)
            .field("position", &self.det.position())
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("pulse_describe"))
}

impl<S: Storage> PulseDescribeBlock<S> {
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`PulseDescribeConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &PulseDescribeConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        let det = Detector::new(&config.detector(), rate_in, storage)?;
        let r = config.snapshot();
        let out = Out {
            fs: rate_in.as_f64(),
            decimals: det.d.decimals,
            max_points: config.points,
            smooth: config.edge_smooth,
            span: config.edge_span as u64,
            engine: FitEngine::new(config.points, true, storage)?,
            active: false,
            on: 0,
            block: 1,
            points: 0,
            part: Part::default(),
            bad: false,
            mark: None,
            rising: false,
            ring: storage.alloc::<f32>(r)?,
            rise: storage.alloc::<f32>(r)?,
            fall: storage.alloc::<f32>(r)?,
            rise_len: 0,
            fall_len: 0,
            rise_due: None,
            fall_due: None,
            waiting: None,
            slots: [PulseFigures::EMPTY; 2],
            prev_start: None,
            queue: [None; QUEUE],
            last: None,
        };
        Ok(Self {
            config: *config,
            det,
            out,
        })
    }

    /// Bytes of storage that [`PulseDescribeBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`PulseDescribeConfig::validate`].
    pub fn storage_bytes(config: &PulseDescribeConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        Detector::<S>::plan(config.window, &mut plan)?;
        FitEngine::<S>::plan(config.points, true, &mut plan)?;
        for _ in 0..3 {
            plan.add::<f32>(config.snapshot())?;
        }
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound of `burst_detect`
    /// (`output` `records`).
    ///
    /// # Errors
    /// See [`PulseDescribeConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &PulseDescribeConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        let d = Derived::new(&config.detector(), rate_in.as_f64());
        Ok(rate_in.scale(records_bound(&d, 1))?)
    }

    /// The configuration of the block.
    pub fn config(&self) -> &PulseDescribeConfig {
        &self.config
    }

    /// The noise estimate in linear power (`NaN` before the first segment ended).
    pub fn noise(&self) -> f64 {
        self.det.noise()
    }

    /// The figures of the last pulse whose record was queued, unrounded.
    pub fn last_pulse(&self) -> Option<&PulseFigures> {
        self.out.last.and_then(|k| self.out.slots.get(k))
    }
}

/// The centred moving mean of `m` samples of `v` in place (the edges repeated), then the
/// amplitude `sqrt(max(mean - nz, 0))`.
fn amplitude(v: &mut [f32], m: usize, nz: f64) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let h = m / 2;
    let at = |v: &[f32], i: isize| -> f64 {
        let i = i.clamp(0, n as isize - 1) as usize;
        f64::from(v.get(i).copied().unwrap_or(0.0))
    };
    // The window of sample k covers k - h ..= k - h + m - 1; the originals that leave it lie
    // at most 64 samples back, kept in `old`.
    let mut old = [0.0f64; PULSE_DESCRIBE_MAX_SMOOTH];
    let mut sum = 0.0f64;
    for i in 0..m {
        sum += at(v, i as isize - h as isize);
    }
    let first = at(v, 0);
    for k in 0..n {
        let x = f64::from(v.get(k).copied().unwrap_or(0.0));
        if let Some(o) = old.get_mut(k % PULSE_DESCRIBE_MAX_SMOOTH) {
            *o = x;
        }
        let mean = sum / m as f64;
        if let Some(d) = v.get_mut(k) {
            *d = libm::sqrt((mean - nz).max(0.0)) as f32;
        }
        // Slide: the sample k - h leaves, k - h + m enters.
        let leave = k as isize - h as isize;
        let out = if leave < 0 {
            first
        } else {
            old.get(leave as usize % PULSE_DESCRIBE_MAX_SMOOTH)
                .copied()
                .unwrap_or(0.0)
        };
        // It lies after k (h < m): not yet overwritten, the last one repeated.
        sum += at(v, (k + m - h) as isize) - out;
    }
}

/// The crossing of `l` between `v[k]` and `v[k + 1]`, interpolated, in samples from `v[0]`.
fn cross(v: &[f32], k: usize, l: f64) -> f64 {
    let a = f64::from(v.get(k).copied().unwrap_or(0.0));
    let b = f64::from(v.get(k + 1).copied().unwrap_or(0.0));
    k as f64 + (l - a) / (b - a)
}

/// The 10–90 % time of the rise of the amplitudes `a` to `top`, in samples.
fn rise_time(a: &[f32], top: f64) -> Option<f64> {
    let (l10, l90) = (0.1 * top, 0.9 * top);
    let up = |k: usize, l: f64| {
        let x = f64::from(a.get(k).copied().unwrap_or(0.0));
        let y = f64::from(a.get(k + 1).copied().unwrap_or(0.0));
        x < l && y >= l
    };
    let n = a.len();
    let k90 = (0..n.saturating_sub(1)).find(|&k| up(k, l90))?;
    let t90 = cross(a, k90, l90);
    let k10 = (0..=k90).rev().find(|&k| up(k, l10))?;
    let t10 = cross(a, k10, l10);
    (t10 <= t90).then_some(t90 - t10)
}

/// The 90–10 % time of the fall of the amplitudes `a` from `top`, in samples.
fn fall_time(a: &[f32], top: f64) -> Option<f64> {
    let (l10, l90) = (0.1 * top, 0.9 * top);
    let down = |k: usize, l: f64| {
        let x = f64::from(a.get(k).copied().unwrap_or(0.0));
        let y = f64::from(a.get(k + 1).copied().unwrap_or(0.0));
        x >= l && y < l
    };
    let n = a.len();
    let k90 = (0..n.saturating_sub(1)).rev().find(|&k| down(k, l90))?;
    let t90 = cross(a, k90, l90);
    let k10 = (k90..n.saturating_sub(1)).find(|&k| down(k, l10))?;
    let t10 = cross(a, k10, l10);
    (t10 >= t90).then_some(t10 - t90)
}

impl<S: Storage> Out<S> {
    fn push(&mut self, rec: Rec) {
        if let Some(q) = self.queue.iter_mut().find(|q| q.is_none()) {
            *q = Some(rec);
        }
    }

    /// The `len` raw powers of the ring that end at `n` into `dst`, the oldest first.
    fn copy(ring: &[f32], dst: &mut [f32], n: u64, len: usize) -> usize {
        let w = ring.len() as u64;
        let len = len.min(dst.len()).min(ring.len());
        for (k, d) in dst.iter_mut().take(len).enumerate() {
            let at = n + w - len as u64 + k as u64 + 1;
            *d = ring.get((at % w) as usize).copied().unwrap_or(0.0);
        }
        len
    }

    /// Takes the snapshots due at `n`; with `rise_now`, `fall_now` also that one if it is
    /// still due, shortened to the samples so far.
    fn snapshots(&mut self, n: u64, rise_now: bool, fall_now: bool) {
        let r = self.ring.as_ref().len() as u64;
        if let Some(due) = self.rise_due
            && (due == n || rise_now)
        {
            let len = r.saturating_sub(due.saturating_sub(n)) as usize;
            self.rise_len = Self::copy(self.ring.as_ref(), self.rise.as_mut(), n, len);
            self.rise_due = None;
        }
        if let Some(due) = self.fall_due
            && (due == n || fall_now)
        {
            let len = r.saturating_sub(due.saturating_sub(n)) as usize;
            self.fall_len = Self::copy(self.ring.as_ref(), self.fall.as_mut(), n, len);
            self.fall_due = None;
        }
    }

    /// Queues the waiting pulse once its snapshots are in (all of them with `now`).
    fn release(&mut self, n: u64, now: bool) {
        let Some(w) = self.waiting else {
            return;
        };
        if now {
            // Only its own: the series in progress may wait for a fall of its own.
            self.snapshots(n, w.rise, w.fall);
        }
        if (w.rise && self.rise_due.is_some()) || (w.fall && self.fall_due.is_some()) {
            return;
        }
        let Some(mut fig) = self.slots.get(w.slot).copied() else {
            return;
        };
        let fs = self.fs;
        let m = self.smooth;
        if w.rise {
            let a = self
                .rise
                .as_mut()
                .get_mut(..self.rise_len)
                .unwrap_or_default();
            amplitude(a, m, w.nz);
            fig.rise_s = rise_time(a, w.top).map(|t| t / fs);
        }
        if w.fall {
            let a = self
                .fall
                .as_mut()
                .get_mut(..self.fall_len)
                .unwrap_or_default();
            amplitude(a, m, w.nz);
            fig.fall_s = fall_time(a, w.top).map(|t| t / fs);
        }
        if let Some(s) = self.slots.get_mut(w.slot) {
            *s = fig;
        }
        self.waiting = None;
        self.last = Some(w.slot);
        self.push(Rec::Pulse(w.slot));
    }

    /// A slot for the figures of a new pulse: neither queued nor the last queued (the waiting
    /// pulse is queued before the next ends).
    fn free_slot(&self) -> usize {
        let queued = |k: usize| {
            self.queue
                .iter()
                .any(|q| matches!(q, Some(Rec::Pulse(s)) if *s == k))
        };
        (0..2)
            .find(|&k| !queued(k) && self.last != Some(k))
            .or_else(|| (0..2).find(|&k| !queued(k)))
            .unwrap_or(0)
    }

    /// Starts the series of a pulse at `on`.
    fn begin(&mut self, on: u64, rising: bool) {
        self.active = true;
        self.on = on;
        self.block = 1;
        self.points = 0;
        self.part = Part::default();
        self.bad = false;
        self.mark = None;
        self.rising = rising;
        if rising {
            self.rise_due = Some(on + self.span);
        }
    }

    /// Adds a sample to the series.
    #[inline]
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "one comparison counts infinity and NaN"
    )]
    fn add(&mut self, p: f32, y: C32) {
        let pt = &mut self.part;
        pt.re += f64::from(y.re);
        pt.im += f64::from(y.im);
        pt.p += f64::from(p);
        pt.n += 1;
        self.bad |= !(p <= f32::MAX);
        if pt.n == self.block {
            self.close();
        }
    }

    /// Closes the open block into a point; merges neighbouring pairs when the series is full.
    fn close(&mut self) {
        let j = self.points;
        let pt = self.part;
        self.put(j, pt);
        self.points += 1;
        self.part = Part::default();
        if self.points < self.max_points {
            return;
        }
        // Full: neighbouring pairs add, D doubles; an odd last point opens the next block. The
        // mark of a tentative end merges the same way.
        if let Some(mut mk) = self.mark {
            if mk.points % 2 == 1 {
                let last = self.get(mk.points - 1);
                mk.part = Part {
                    re: last.re + mk.part.re,
                    im: last.im + mk.part.im,
                    p: last.p + mk.part.p,
                    n: self.block + mk.part.n,
                };
            }
            mk.points /= 2;
            self.mark = Some(mk);
        }
        let half = self.points / 2;
        for i in 0..half {
            let (a, b) = (self.get(2 * i), self.get(2 * i + 1));
            self.put(
                i,
                Part {
                    re: a.re + b.re,
                    im: a.im + b.im,
                    p: a.p + b.p,
                    n: 0,
                },
            );
        }
        if self.points % 2 == 1 {
            let last = self.get(self.points - 1);
            self.part = Part {
                n: self.block,
                ..last
            };
        }
        self.points = half;
        self.block *= 2;
    }

    fn get(&self, j: usize) -> Part {
        Part {
            re: self.engine.yre.as_ref().get(j).copied().unwrap_or(0.0),
            im: self.engine.yim.as_ref().get(j).copied().unwrap_or(0.0),
            p: self.engine.pw.as_ref().get(j).copied().unwrap_or(0.0),
            n: 0,
        }
    }

    fn put(&mut self, j: usize, v: Part) {
        if let (Some(a), Some(b), Some(c)) = (
            self.engine.yre.as_mut().get_mut(j),
            self.engine.yim.as_mut().get_mut(j),
            self.engine.pw.as_mut().get_mut(j),
        ) {
            *a = v.re;
            *b = v.im;
            *c = v.p;
        }
    }

    /// The mean power per sample of the points centred in `[lo, hi)` and their count.
    fn mean_power(&self, lo: f64, hi: f64) -> (f64, usize) {
        let d = self.block as f64;
        let (mut p, mut k) = (0.0, 0usize);
        for j in 0..self.points {
            let c = self.on as f64 + j as f64 * d + (d - 1.0) / 2.0;
            if c >= lo && c < hi {
                p += self.get(j).p;
                k += 1;
            }
        }
        (p / (k as f64 * d), k)
    }

    /// The figures of the pulse of the detector figures `b` (cut or not), the noise `nz` at
    /// its start.
    #[inline(never)]
    fn finish(&mut self, b: &BurstFigures, cut: bool, nz: f64) -> Result<Waiting> {
        if !cut && let Some(mk) = self.mark {
            self.points = mk.points;
            self.part = mk.part;
            self.bad = mk.bad;
        }
        self.active = false;
        let start = b.start as f64;
        let len = b.len as f64;
        let snr = b.snr_db.unwrap_or(f64::NEG_INFINITY);
        let (p_mid, _) = self.mean_power(start + len / 4.0, start + 3.0 * len / 4.0);
        let q = 0.75 * len / 4.0;
        let a = start + len / 8.0;
        let (p1, k1) = self.mean_power(a, a + q);
        let (p4, k4) = self.mean_power(a + 3.0 * q, a + 4.0 * q);
        let droop = (snr >= 10.0 && k1 >= 2 && k4 >= 2)
            .then(|| 10.0 * libm::log10(p4 / p1))
            .filter(|v| v.is_finite());
        let fit = self.engine.run(
            self.points,
            usize::try_from(self.block).unwrap_or(usize::MAX),
            self.fs,
            [self.part.re, self.part.im],
        )?;
        let pri = self.prev_start.map(|s| (b.start - s) as f64 / self.fs);
        self.prev_start = Some(b.start);
        let mut fig = PulseFigures {
            start: b.start,
            len: b.len,
            level_dbfs: b.level_dbfs,
            snr_db: b.snr_db,
            noise_dbfs: b.noise_dbfs,
            freq_hz: fit.center.filter(|_| snr >= 6.0 && b.len >= 2),
            rise_s: None,
            fall_s: None,
            droop_db: droop,
            pri_s: pri,
            model: (fit.valid >= FIT_MIN_POINTS).then_some(fit.model),
            slope_hz_s: fit.slope,
            truncated: cut,
        };
        let top = libm::sqrt((p_mid - nz).max(0.0));
        let edges = snr >= EDGE_SNR_DB && top > 0.0 && top.is_finite();
        if self.bad {
            fig = PulseFigures {
                start: b.start,
                len: b.len,
                truncated: cut,
                ..PulseFigures::EMPTY
            };
        }
        let ok = edges && !self.bad;
        let slot = self.free_slot();
        if let Some(s) = self.slots.get_mut(slot) {
            *s = fig;
        }
        Ok(Waiting {
            slot,
            top,
            nz,
            rise: ok && self.rising,
            fall: ok && !cut,
        })
    }

    fn reset(&mut self) {
        self.active = false;
        self.mark = None;
        self.ring.as_mut().fill(0.0);
        self.rise_due = None;
        self.fall_due = None;
        self.waiting = None;
        self.prev_start = None;
        self.queue = [None; QUEUE];
        self.last = None;
    }
}

impl<S: Storage> DetectorSink for Out<S> {
    fn before(&mut self, _n: u64, _active: bool, _d: &Derived) {}

    fn after(&mut self, n: u64, p: f32, y: C32, step: &Step, _nz: f64) {
        let r = self.ring.as_ref().len() as u64;
        if let Some(slot) = self.ring.as_mut().get_mut((n % r) as usize) {
            *slot = p;
        }
        self.snapshots(n, false, false);
        // A pulse that waits for an edge is written at the next pulse, its snapshots short.
        if step.begun || step.ended {
            self.release(n, true);
        } else if self.waiting.is_some() {
            self.release(n, false);
        }
        if step.begun {
            self.begin(n, true);
        }
        if step.off_set {
            self.mark = Some(Mark {
                points: self.points,
                part: self.part,
                bad: self.bad,
            });
            self.fall_due = Some(n + self.span);
        }
        if step.off_cleared {
            self.mark = None;
            self.fall_due = None;
        }
        if self.active {
            self.add(p, y);
        }
        if step.ended {
            if let Some((b, cut)) = step.burst {
                // Cannot fail: the buffers of the engine hold the series.
                if let Ok(w) = self.finish(&b, cut, step.nz) {
                    if !w.rise {
                        self.rise_due = None;
                    }
                    if !w.fall {
                        self.fall_due = None;
                    }
                    self.waiting = Some(w);
                    self.release(n, false);
                }
            } else {
                self.active = false;
                self.rise_due = None;
                self.fall_due = None;
            }
        }
        if step.rebegun {
            self.begin(n + 1, false);
        }
        if let Some(noise) = step.noise {
            self.push(Rec::Noise(noise));
        }
    }

    fn pending(&self) -> bool {
        self.queue.iter().any(Option::is_some)
    }

    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let mut produced = 0usize;
        for k in 0..QUEUE {
            let Some(rec) = self.queue.get(k).copied().flatten() else {
                continue;
            };
            let Some(slot) = out.get_mut(produced) else {
                return Ok(produced);
            };
            let mut j = JsonBuf::new();
            // Cannot fail: the longest records are 236 and 77 bytes (tested).
            let (index, fits) = match rec {
                Rec::Pulse(k) => {
                    let b = self.slots.get(k).ok_or_else(internal)?;
                    (b.start, b.write(&mut j, self.decimals).is_ok())
                }
                Rec::Noise(n) => (n.index, n.write(&mut j, "pulses").is_ok()),
            };
            if !fits {
                return Err(internal());
            }
            *slot = Packet::new(index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)?;
            produced += 1;
            if let Some(q) = self.queue.get_mut(k) {
                *q = None;
            }
        }
        Ok(produced)
    }
}

impl<S: Storage> Block for PulseDescribeBlock<S>
where
    Sdrk: MagSq<C32> + MovingSum<f32> + DifferentialDetect<C32>,
{
    type In = C32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: &mut [Packet]) -> Result<Progress> {
        self.det.process(input, output, &mut self.out)
    }

    fn timing(&self) -> BlockTiming {
        let r = records_bound(&self.det.d, 1);
        BlockTiming {
            ratio: r,
            kind: RatioKind::Packets { max_per_input: r },
            delay: Delay::ZERO,
        }
    }

    fn min_input(&self) -> usize {
        1
    }

    fn reset(&mut self) {
        self.det.reset();
        self.out.reset();
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        let mut c = self.config;
        c.put(name, value)?;
        check_hysteresis(c.threshold_db, c.hysteresis_db)?;
        self.config = c;
        self.det.d.runtime(&c.detector());
        Ok(())
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit tests on the host")]
mod tests {
    use super::*;

    #[test]
    fn the_longest_record_fits_and_parses() {
        let f = PulseFigures {
            start: 0,
            len: 1 << 40,
            level_dbfs: Some(-5000.0),
            snr_db: Some(-5000.0),
            noise_dbfs: Some(-5000.0),
            freq_hz: Some(-2_147_483_648.0),
            rise_s: Some(-1.2345e-300),
            fall_s: Some(-1.2345e-300),
            droop_db: Some(-5000.0),
            pri_s: Some(-1.2345e-300),
            model: Some(FreqModel::Sinusoid),
            slope_hz_s: Some(-1.2345e-300),
            truncated: false,
        };
        let mut j = JsonBuf::new();
        f.write(&mut j, 5).unwrap();
        assert!(j.len() <= 236, "{}", j.len());
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert_eq!(v["type"], "pulse");
        assert_eq!(v["model"], "sinusoid");
    }

    #[test]
    fn the_record_follows_the_figures() {
        let f = PulseFigures {
            start: 0,
            len: 1024,
            level_dbfs: Some(-20.07),
            snr_db: Some(19.94),
            noise_dbfs: Some(-40.0),
            freq_hz: Some(12_503.2),
            rise_s: Some(1.07e-5),
            fall_s: Some(1.05e-5),
            droop_db: Some(-0.1),
            pri_s: Some(1e-3),
            model: Some(FreqModel::Linear),
            slope_hz_s: Some(2.0002e8),
            truncated: false,
        };
        let mut j = JsonBuf::new();
        f.write(&mut j, 0).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"pulse\",\"len\":1024,\"level_dbfs\":-20.1,\"snr_db\":19.9,\
              \"freq_hz\":12503,\"rise_s\":1.0700e-5,\"fall_s\":1.0500e-5,\"droop_db\":-0.1,\
              \"pri_s\":1.0000e-3,\"model\":\"linear\",\"slope_hz_s\":2.0002e8,\
              \"truncated\":false}"
        );
    }

    #[test]
    fn the_moving_mean_repeats_the_edges() {
        let mut v = [0.0f32, 0.0, 4.0, 4.0, 4.0, 4.0, 0.0, 8.0];
        amplitude(&mut v, 4, 0.0);
        // Windows k - 2 ..= k + 1, the edges repeated.
        let want = [0.0f64, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0];
        for (a, w) in v.iter().zip(want) {
            assert!((f64::from(*a) - w.sqrt()).abs() < 1e-6, "{v:?}");
        }
        let mut v = [1.0f32, 9.0, 1.0];
        amplitude(&mut v, 1, 1.0);
        assert_eq!(v, [0.0, 8f32.sqrt(), 0.0]);
    }

    #[test]
    fn the_edge_times_interpolate() {
        let a = [0.0f32, 0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0];
        // 0.1 at 1.2, 0.9 at 2.8; down 0.9 at 5.2, 0.1 at 6.8.
        assert!((rise_time(&a, 1.0).unwrap() - 1.6).abs() < 1e-6);
        assert!((fall_time(&a, 1.0).unwrap() - 1.6).abs() < 1e-6);
        assert_eq!(rise_time(&a, 3.0), None);
    }
}
