//! `burst_detect`: an energy detector with CFAR and hysteresis on one `C32` stream. It
//! measures each burst (start, length, level, SNR, frequency) as a JSON record, or writes the
//! bursts as pulse trains of `sdrk_proto::pulses`.
//!
//! Per chunk of [`BURST_DETECT_CHUNK`] samples (aligned to the sample index) `mag_sq` gives the
//! power `p`, `moving_sum` (length `L`, mean) the energy `e`, and in a chunk in which the
//! detector is busy `differential_detect` (lag 1) the lag products `y`. The noise is the
//! smallest of the last 16 segment means (minimum statistics) with the bias correction of the
//! minimum of 16 Gaussian means. Everything after the kernels runs per sample on the energies,
//! so the records do not depend on how the input is cut.

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_core::num::dot_complex_tree;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};
use sdrk_proto::pulses::{self, Header, MAX_PAIRS, Modulation, Pair};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::noise_floor::check_f64;
use super::record::{db, num, sci};
use super::{HZ_LIMIT, check_count, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// Samples per chunk of the kernels; the chunks are aligned to the sample index.
pub const BURST_DETECT_CHUNK: usize = 1024;

/// Segments of the noise estimate: the noise is the smallest of the last this many segment
/// means.
pub const BURST_DETECT_SEGMENTS: usize = 16;

/// Largest `window`.
pub const BURST_DETECT_MAX_WINDOW: usize = 1024;

/// Largest `max_pulses`.
pub const BURST_DETECT_MAX_PULSES: usize = 65_536;

/// Largest `max_duration_s` in samples, and the largest count of a record.
const MAX_SAMPLES: u64 = 1 << 40;

/// The largest rate in Hz: the rate of a pulse train is a `u32`, and the frequencies of a record
/// fit its 256 bytes.
const MAX_RATE_HZ: f64 = 4_294_967_295.0;

/// The floor of a power, as `power_db` (−200 dB).
const POWER_FLOOR: f64 = 1e-20;

/// The constant of the bias of the minimum of 16 Gaussian means: `E[min] = mu - 1.766 sigma`.
const MIN16_BIAS: f64 = 1.766;

/// Pending records of one sample: a burst and a noise record at most.
const QUEUE: usize = 2;

const OUTPUTS: &[&str] = &["records", "pulses"];

/// Description of the `burst_detect` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "burst_detect",
    summary: "Detects bursts in a c32 stream by energy over a noise estimate (CFAR) with start, length, level, SNR and frequency.",
    details: "Per sample the energy e is the mean power of the last window samples (mag_sq and \
        moving_sum). The noise Nz is the smallest of the means of the last 16 segments of \
        S = window max(1, round(noise_window_s fs / (16 window))) samples, times \
        1 / (1 - 1.766 / sqrt(max(S, 64))), floored at 1e-20; it is updated at every segment \
        end, also during a burst, so a carrier longer than noise_window_s becomes the noise. \
        No burst starts before the first segment ends. A burst starts where e >= Nz \
        10^(threshold_db / 10) and ends at the first sample below Nz 10^((threshold_db - \
        hysteresis_db) / 10), unless e reaches the start level again within max(min_gap, \
        window) samples (the gap then belongs to the burst). Start and length come from the \
        crossings on the rise and the fall of the moving mean of the middle between the noise \
        and the largest energy, and then of the middle between the noise and the mean energy \
        over that length; a burst shorter than window shows the length window. A burst \
        of max_duration_s is cut (truncated true) and a new one starts at the next sample \
        while the energy stays above the end level. output records: one JSON record per burst \
        at its end {type burst, len, dur_s, level_dbfs (the mean energy over the burst), \
        snr_db, noise_dbfs (at its start), freq_hz (the power-weighted mean frequency from the \
        lag products, null below 6 dB SNR or for one sample), truncated}, and per 16 segments \
        {type noise, n, noise_dbfs, bursts (the bursts that started in them)}, with the index \
        of the first sample they describe. output pulses: consecutive bursts with gaps of at \
        most train_gap_s are the pulses of a train of sdrk_proto::pulses (OOK, channel 0, the \
        mean frequency of the bursts, the level and noise of the strongest, rate round(fs)), \
        split into CONTINUED fragments, TRUNCATED after max_pulses pairs or a cut burst. Bursts \
        shorter than min_duration_s are dropped. The rate is 1 Hz to 2^32 - 1 Hz. Storage: \
        16 KiB for the chunk buffers, 4 (8 window + 3) + 8 bytes for the state, the history \
        and the edges, 8 max_pulses bytes for a train.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "The complex samples, full scale 1.0 per component.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "Burst and noise records as JSON text packets, or pulse trains.",
    }],
    params: &[
        ParamDesc {
            name: "threshold_db",
            unit: Unit::Decibel,
            kind: ParamKind::F64 {
                min: 1.0,
                max: 60.0,
                default: Some(10.0),
            },
            typical: "10",
            mutability: Mutability::Runtime,
            description: "A burst starts when the energy is this far above the noise, 1 to 60 dB.",
        },
        ParamDesc {
            name: "hysteresis_db",
            unit: Unit::Decibel,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 60.0,
                default: Some(3.0),
            },
            typical: "3",
            mutability: Mutability::Runtime,
            description: "A burst ends below threshold_db - hysteresis_db, 0 to threshold_db.",
        },
        ParamDesc {
            name: "window",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 1,
                max: BURST_DETECT_MAX_WINDOW as i64,
                default: Some(16),
            },
            typical: "16",
            mutability: Mutability::Build,
            description: "Length L of the moving mean of the power, 1 to 1024 samples.",
        },
        ParamDesc {
            name: "noise_window_s",
            unit: Unit::Seconds,
            kind: ParamKind::F64 {
                min: 1e-3,
                max: 60.0,
                default: Some(0.1),
            },
            typical: "0.1",
            mutability: Mutability::Build,
            description: "Span of the noise estimate (16 segments), 1 ms to 60 s.",
        },
        ParamDesc {
            name: "min_duration_s",
            unit: Unit::Seconds,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 3600.0,
                default: Some(0.0),
            },
            typical: "0",
            mutability: Mutability::Runtime,
            description: "Shorter bursts are dropped, 0 to 3600 s.",
        },
        ParamDesc {
            name: "min_gap_s",
            unit: Unit::Seconds,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 3600.0,
                default: Some(0.0),
            },
            typical: "0",
            mutability: Mutability::Runtime,
            description: "Shorter gaps join their bursts, 0 to 3600 s; the effective gap is at \
                least window samples.",
        },
        ParamDesc {
            name: "max_duration_s",
            unit: Unit::Seconds,
            kind: ParamKind::F64 {
                min: 1e-6,
                max: 3600.0,
                default: Some(1.0),
            },
            typical: "1",
            mutability: Mutability::Build,
            description: "A longer burst is cut (truncated) and a new one starts, 1 us to \
                3600 s, at most 2^40 samples.",
        },
        ParamDesc {
            name: "output",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: OUTPUTS,
                default: 0,
            },
            typical: "records",
            mutability: Mutability::Build,
            description: "records: burst and noise records; pulses: pulse trains of \
                sdrk_proto::pulses for interval_stats.",
        },
        ParamDesc {
            name: "train_gap_s",
            unit: Unit::Seconds,
            kind: ParamKind::F64 {
                min: 1e-6,
                max: 10.0,
                default: Some(0.01),
            },
            typical: "0.01",
            mutability: Mutability::Build,
            description: "pulses: a gap longer than this ends a train, 1 us to 10 s.",
        },
        ParamDesc {
            name: "max_pulses",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: BURST_DETECT_MAX_PULSES as i64,
                default: Some(1200),
            },
            typical: "1200",
            mutability: Mutability::Build,
            description: "pulses: the most pairs of a train, 1 to 65536; a longer one ends \
                flagged TRUNCATED.",
        },
        ParamDesc {
            name: "center_hz",
            unit: Unit::Hz,
            kind: ParamKind::F64 {
                min: -HZ_LIMIT,
                max: HZ_LIMIT,
                default: Some(0.0),
            },
            typical: "433920000",
            mutability: Mutability::Build,
            description: "The RF centre of the capture, metadata of the flow: it changes no \
                packet, which carry the offset from it.",
        },
    ],
    required: &[],
};

/// What [`BurstDetectBlock`] writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum BurstDetectOutput {
    /// One `burst` record per burst and a `noise` record per 16 segments.
    #[default]
    Records,
    /// Pulse trains of `sdrk_proto::pulses`.
    Pulses,
}

/// Configuration of [`BurstDetectBlock`].
///
/// ```
/// use sdrk_blocks::{BurstDetectConfig, BurstDetectOutput};
/// let cfg = BurstDetectConfig { output: BurstDetectOutput::Pulses, ..BurstDetectConfig::default() };
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(1_000_000)?).is_ok());
/// let bad = BurstDetectConfig { hysteresis_db: 20.0, ..BurstDetectConfig::default() };
/// assert!(bad.validate(sdrk_kernels::Rate::hz(1_000_000)?).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurstDetectConfig {
    /// Start of a burst above the noise in dB, 1 to 60 (runtime).
    pub threshold_db: f64,
    /// The end lies this far below the start level, 0 to `threshold_db` (runtime).
    pub hysteresis_db: f64,
    /// Length of the moving mean in samples, 1 to 1024.
    pub window: usize,
    /// Span of the noise estimate in seconds, 1e-3 to 60.
    pub noise_window_s: f64,
    /// Shortest reported burst in seconds, 0 to 3600 (runtime).
    pub min_duration_s: f64,
    /// Shortest gap between two bursts in seconds, 0 to 3600 (runtime).
    pub min_gap_s: f64,
    /// Longest burst in seconds, 1e-6 to 3600, at most `2^40` samples.
    pub max_duration_s: f64,
    /// Records or pulse trains.
    pub output: BurstDetectOutput,
    /// `pulses`: the longest gap inside a train in seconds, 1e-6 to 10.
    pub train_gap_s: f64,
    /// `pulses`: the most pairs of a train, 1 to 65536.
    pub max_pulses: usize,
    /// The RF centre of the capture, metadata of the flow (changes no packet).
    pub center_hz: f64,
}

impl Default for BurstDetectConfig {
    fn default() -> Self {
        Self {
            threshold_db: 10.0,
            hysteresis_db: 3.0,
            window: 16,
            noise_window_s: 0.1,
            min_duration_s: 0.0,
            min_gap_s: 0.0,
            max_duration_s: 1.0,
            output: BurstDetectOutput::Records,
            train_gap_s: 0.01,
            max_pulses: 1200,
            center_hz: 0.0,
        }
    }
}

/// `round(seconds fs)` in samples, saturating.
fn samples(seconds: f64, fs: f64) -> u64 {
    let v = libm::round(seconds * fs);
    if v >= 1.8e19 {
        u64::MAX
    } else {
        v.max(0.0) as u64
    }
}

impl BurstDetectConfig {
    /// Checks the configuration against the input rate (1 Hz to 2^32 - 1 Hz).
    ///
    /// # Errors
    /// `OutOfRange` for a parameter or a rate outside its range, `InvalidParameter` for a
    /// `hysteresis_db` above `threshold_db` or a `max_duration_s` that is not 1 to 2^40
    /// samples.
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        check_f64("threshold_db", self.threshold_db, 1.0, 60.0)?;
        check_f64("hysteresis_db", self.hysteresis_db, 0.0, 60.0)?;
        check_count("window", self.window, 1, BURST_DETECT_MAX_WINDOW)?;
        check_f64("noise_window_s", self.noise_window_s, 1e-3, 60.0)?;
        check_f64("min_duration_s", self.min_duration_s, 0.0, 3600.0)?;
        check_f64("min_gap_s", self.min_gap_s, 0.0, 3600.0)?;
        check_f64("max_duration_s", self.max_duration_s, 1e-6, 3600.0)?;
        check_f64("train_gap_s", self.train_gap_s, 1e-6, 10.0)?;
        check_count("max_pulses", self.max_pulses, 1, BURST_DETECT_MAX_PULSES)?;
        check_f64("center_hz", self.center_hz, -HZ_LIMIT, HZ_LIMIT)?;
        check_hysteresis(self.threshold_db, self.hysteresis_db)?;
        let fs = rate_in.as_f64();
        check_f64("rate_hz", fs, 1.0, MAX_RATE_HZ)?;
        let d = samples(self.max_duration_s, fs);
        if !(1..=MAX_SAMPLES).contains(&d) {
            return Err(Error::InvalidParameter {
                name: "max_duration_s",
                reason: "max_duration_s must be 1 to 2^40 samples at the input rate",
            });
        }
        Ok(())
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
            "output" => {
                self.output = if value.as_choice()? == 1 {
                    BurstDetectOutput::Pulses
                } else {
                    BurstDetectOutput::Records
                };
            }
            "train_gap_s" => self.train_gap_s = value.as_f64()?,
            "max_pulses" => self.max_pulses = value.as_usize()?,
            "center_hz" => self.center_hz = value.as_f64()?,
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
            "output" => Ok(ParamValue::Choice(u16::from(
                self.output == BurstDetectOutput::Pulses,
            ))),
            "train_gap_s" => Ok(ParamValue::F64(self.train_gap_s)),
            "max_pulses" => count(self.max_pulses),
            "center_hz" => Ok(ParamValue::F64(self.center_hz)),
            _ => unknown(),
        }
    }
}

fn check_hysteresis(threshold_db: f64, hysteresis_db: f64) -> Result<()> {
    if hysteresis_db <= threshold_db {
        Ok(())
    } else {
        Err(Error::InvalidParameter {
            name: "hysteresis_db",
            reason: "hysteresis_db must not exceed threshold_db",
        })
    }
}

/// The figures of one burst, unrounded; `None` for a figure that is not valid or not finite
/// (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurstFigures {
    /// The first sample of the burst (the packet index of its record).
    pub start: u64,
    /// Its length in samples.
    pub len: u64,
    /// Its length in seconds, `len / fs`.
    pub dur_s: f64,
    /// `10 log10` of the mean energy over the burst (noise included), in dBFS.
    pub level_dbfs: Option<f64>,
    /// The SNR against the noise at its start, in dB.
    pub snr_db: Option<f64>,
    /// The noise at its start, in dBFS.
    pub noise_dbfs: Option<f64>,
    /// The power-weighted mean frequency in Hz (valid from 6 dB SNR and 2 samples on).
    pub freq_hz: Option<f64>,
    /// Whether the burst was cut at `max_duration_s`.
    pub truncated: bool,
}

/// The figures of one noise record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseFigures {
    /// The first sample of the 16 segments.
    pub index: u64,
    /// Their samples, `16 S`.
    pub n: u64,
    /// The noise at their end in dBFS (`None` before the first segment ended).
    pub noise_dbfs: Option<f64>,
    /// The bursts that started in them.
    pub bursts: u64,
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// `10 log10(max(p, 1e-20))`.
fn power_db(p: f64) -> f64 {
    10.0 * libm::log10(if p > POWER_FLOOR { p } else { POWER_FLOOR })
}

/// [`power_db`] of a finite power, else `None`.
fn dbfs(p: f64) -> Option<f64> {
    p.is_finite().then(|| power_db(p))
}

/// `round(10 v)` as an `i16` (saturating), the floor of a power for a value that is not
/// finite.
fn db10(v: Option<f64>) -> i16 {
    let v = libm::round(10.0 * v.unwrap_or(-200.0));
    v.clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
}

impl BurstFigures {
    /// Writes the `burst` record (`d` the decimals of the frequency).
    fn write(&self, j: &mut JsonBuf, d: usize) -> core::fmt::Result {
        write!(j, "{{\"type\":\"burst\",\"len\":{},", self.len)?;
        sci(j, "dur_s", self.dur_s)?;
        j.write_char(',')?;
        db(j, "level_dbfs", self.level_dbfs.unwrap_or(f64::NAN))?;
        j.write_char(',')?;
        db(j, "snr_db", self.snr_db.unwrap_or(f64::NAN))?;
        j.write_char(',')?;
        db(j, "noise_dbfs", self.noise_dbfs.unwrap_or(f64::NAN))?;
        j.write_char(',')?;
        num(j, "freq_hz", self.freq_hz.unwrap_or(f64::NAN), d)?;
        write!(j, ",\"truncated\":{}}}", self.truncated)
    }
}

impl NoiseFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(j, "{{\"type\":\"noise\",\"n\":{},", self.n)?;
        db(j, "noise_dbfs", self.noise_dbfs.unwrap_or(f64::NAN))?;
        write!(j, ",\"bursts\":{}}}", self.bursts)
    }
}

/// A record waiting for room in the output.
#[derive(Debug, Clone, Copy)]
enum Rec {
    Burst(BurstFigures),
    Noise(NoiseFigures),
}

/// The derived constants (samples) of a configuration.
#[derive(Debug, Clone, Copy)]
struct Derived {
    fs: f64,
    l: usize,
    seg: u64,
    corr: f64,
    max_dur: u64,
    train_gap: u64,
    min_dur: u64,
    min_gap: u64,
    decimals: usize,
    t_on: f64,
    t_off: f64,
}

impl Derived {
    fn new(c: &BurstDetectConfig, rate_in: Rate) -> Result<Self> {
        c.validate(rate_in)?;
        let fs = rate_in.as_f64();
        let l = c.window;
        let k = libm::round(c.noise_window_s * fs / (16.0 * l as f64)).max(1.0);
        let seg = (l as u64).saturating_mul(k as u64);
        let corr = 1.0 / (1.0 - MIN16_BIAS / libm::sqrt((seg as f64).max(64.0)));
        let decimals = libm::ceil(libm::log10(1e5 / fs)).max(0.0) as usize;
        let mut d = Self {
            fs,
            l,
            seg,
            corr,
            max_dur: samples(c.max_duration_s, fs),
            train_gap: samples(c.train_gap_s, fs),
            min_dur: 0,
            min_gap: 0,
            decimals,
            t_on: 0.0,
            t_off: 0.0,
        };
        d.runtime(c);
        Ok(d)
    }

    /// The parameters that change at run time.
    fn runtime(&mut self, c: &BurstDetectConfig) {
        self.min_dur = samples(c.min_duration_s, self.fs);
        self.min_gap = samples(c.min_gap_s, self.fs);
        self.t_on = libm::pow(10.0, c.threshold_db / 10.0);
        self.t_off = libm::pow(10.0, (c.threshold_db - c.hysteresis_db) / 10.0);
    }

    /// Samples after a tentative end that make it the end.
    fn end_after(&self) -> u64 {
        self.min_gap.max(self.l as u64)
    }

    /// The bound of the packets per input sample, `2 / B` (times the fragments of a train).
    fn bound(&self, c: &BurstDetectConfig) -> Ratio {
        let b = (1 + self.end_after())
            .min(self.max_dur)
            .min(BURST_DETECT_SEGMENTS as u64 * self.seg)
            .max(1);
        let frags = match c.output {
            BurstDetectOutput::Records => 1,
            BurstDetectOutput::Pulses => c.max_pulses.div_ceil(MAX_PAIRS) as u64,
        };
        Ratio::new(2 * frags, b).unwrap_or(Ratio::ONE)
    }
}

/// The burst in progress.
#[derive(Debug, Clone, Copy, Default)]
struct Run {
    active: bool,
    /// Its first busy sample: the detection, or the sample after a cut.
    on: u64,
    /// Whether it started by a detection (and has a rise edge).
    rise_edge: bool,
    /// The energies of the rise snapshot, from `on - L` (0 until taken).
    rise_len: usize,
    /// The noise at its start.
    nz: f64,
    sum_e: f64,
    max_e: f64,
    /// The lag products: eight partial sums per component by `n mod 8`, added to `y` at the
    /// end of every chunk.
    yr: [f32; 8],
    yi: [f32; 8],
    y: [f64; 2],
    /// The tentative end and the sums before it.
    off: Option<u64>,
    off_sum_e: f64,
    off_max_e: f64,
    off_y: [f64; 2],
    fall_taken: bool,
}

impl Run {
    fn y_now(&self) -> [f64; 2] {
        [
            self.y[0] + f64::from(dot_complex_tree(self.yr)),
            self.y[1] + f64::from(dot_complex_tree(self.yi)),
        ]
    }

    fn fold(&mut self) {
        self.y = self.y_now();
        self.yr = [0.0; 8];
        self.yi = [0.0; 8];
    }
}

/// A burst that is a pulse of a train.
#[derive(Debug, Clone, Copy, Default)]
struct Pulse {
    start: u64,
    len: u64,
    level: Option<f64>,
    noise: Option<f64>,
    freq: Option<f64>,
    truncated: bool,
}

/// The train being built (`pulses`).
#[derive(Debug, Clone, Copy, Default)]
struct Train {
    count: usize,
    index: u64,
    last_end: u64,
    freq_sum: f64,
    freq_n: u64,
    best: Option<f64>,
    best_noise: Option<f64>,
    /// Finished: its packets are written, `sent` fragments so far.
    closed: bool,
    flags: PacketFlags,
    sent: usize,
    /// A pulse that starts the next train once this one is written.
    carry: Option<Pulse>,
}

/// Energy detector with CFAR and hysteresis on `C32` (the kind `burst_detect`). Storage: the
/// chunk buffers `p`, `e` (`f32`) and `y` (`C32`), the `moving_sum` history and its copy, the
/// last `2 L + 1` energies and the two edge snapshots, and in `pulses` the pairs of a train.
///
/// ```
/// use sdrk_blocks::{AlignedBytes, ArenaStorage, Block, BurstDetectBlock, BurstDetectConfig, Packet};
/// use sdrk_kernels::{C32, Rate};
/// let cfg = BurstDetectConfig { noise_window_s: 0.001, ..BurstDetectConfig::default() };
/// let mut mem = Box::new(AlignedBytes([0u8; 20_480]));
/// let mut arena = ArenaStorage::new(&mut mem.0);
/// let rate = Rate::hz(1_000_000)?;
/// assert!(BurstDetectBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)? <= 20_480);
/// let mut det = BurstDetectBlock::new(&cfg, rate, &mut arena)?;
/// // Noise-free silence, then a burst of 500 samples.
/// let mut x = vec![C32::new(1e-3, 0.0); 20_000];
/// for s in &mut x[10_000..10_500] {
///     *s = C32::new(0.1, 0.0);
/// }
/// let mut out = vec![Packet::default(); 64];
/// let p = det.process(&x, &mut out)?;
/// let burst = out[..p.produced]
///     .iter()
///     .find(|r| r.data().starts_with(b"{\"type\":\"burst\""))
///     .unwrap();
/// assert_eq!((burst.index, det.last_burst().unwrap().len), (10_000, 500));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct BurstDetectBlock<S: Storage> {
    config: BurstDetectConfig,
    d: Derived,
    pos: u64,
    p: S::Buf<f32>,
    e: S::Buf<f32>,
    y: S::Buf<C32>,
    sum: MovingSumState<f32, S::Buf<f32>>,
    /// The `moving_sum` history at the start of the chunk, its position and sum.
    snap: S::Buf<f32>,
    snap_pos: usize,
    snap_sum: f32,
    diff: DifferentialState<S::Buf<C32>>,
    ring: S::Buf<f32>,
    rise: S::Buf<f32>,
    fall: S::Buf<f32>,
    segs: [f64; BURST_DETECT_SEGMENTS],
    segs_n: usize,
    seg_sum: f64,
    nz: f64,
    span_bursts: u64,
    run: Run,
    train: Train,
    pairs: S::Buf<Pair>,
    queue: [Option<Rec>; QUEUE],
    last: Option<BurstFigures>,
    measured: u64,
}

impl<S: Storage> core::fmt::Debug for BurstDetectBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BurstDetectBlock")
            .field("config", &self.config)
            .field("position", &self.pos)
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("burst_detect"))
}

impl<S: Storage> BurstDetectBlock<S> {
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`BurstDetectConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &BurstDetectConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        let d = Derived::new(config, rate_in)?;
        let l = config.window;
        let w = 2 * l + 1;
        let train = match config.output {
            BurstDetectOutput::Records => 0,
            BurstDetectOutput::Pulses => config.max_pulses,
        };
        Ok(Self {
            config: *config,
            d,
            pos: 0,
            p: storage.alloc::<f32>(BURST_DETECT_CHUNK)?,
            e: storage.alloc::<f32>(BURST_DETECT_CHUNK)?,
            y: storage.alloc::<C32>(BURST_DETECT_CHUNK)?,
            sum: MovingSumState::new(l, MovingSumOutput::Mean, 1, storage.alloc::<f32>(l)?)?,
            snap: storage.alloc::<f32>(l)?,
            snap_pos: 0,
            snap_sum: 0.0,
            diff: DifferentialState::new(1, 1, storage.alloc::<C32>(1)?)?,
            ring: storage.alloc::<f32>(w)?,
            rise: storage.alloc::<f32>(w)?,
            fall: storage.alloc::<f32>(w)?,
            segs: [0.0; BURST_DETECT_SEGMENTS],
            segs_n: 0,
            seg_sum: 0.0,
            nz: f64::NAN,
            span_bursts: 0,
            run: Run::default(),
            train: Train::default(),
            pairs: storage.alloc::<Pair>(train)?,
            queue: [None; QUEUE],
            last: None,
            measured: 0,
        })
    }

    /// Bytes of storage that [`BurstDetectBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`BurstDetectConfig::validate`].
    pub fn storage_bytes(config: &BurstDetectConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let l = config.window;
        let mut plan = Plan::default();
        plan.add::<f32>(BURST_DETECT_CHUNK)?;
        plan.add::<f32>(BURST_DETECT_CHUNK)?;
        plan.add::<C32>(BURST_DETECT_CHUNK)?;
        plan.add::<f32>(l)?;
        plan.add::<f32>(l)?;
        plan.add::<C32>(1)?;
        for _ in 0..3 {
            plan.add::<f32>(2 * l + 1)?;
        }
        if config.output == BurstDetectOutput::Pulses {
            plan.add::<Pair>(config.max_pulses)?;
        }
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound of the packets per input
    /// sample.
    ///
    /// # Errors
    /// See [`BurstDetectConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &BurstDetectConfig, rate_in: Rate) -> Result<Rate> {
        let d = Derived::new(config, rate_in)?;
        Ok(rate_in.scale(d.bound(config))?)
    }

    /// The configuration of the block.
    pub fn config(&self) -> &BurstDetectConfig {
        &self.config
    }

    /// The samples of a noise segment, `S`.
    pub fn segment_len(&self) -> u64 {
        self.d.seg
    }

    /// The noise estimate in linear power (`NaN` before the first segment ended).
    pub fn noise(&self) -> f64 {
        self.nz
    }

    /// The figures of the last burst that was measured (in both outputs), unrounded.
    pub fn last_burst(&self) -> Option<&BurstFigures> {
        self.last.as_ref()
    }

    /// The bursts measured since construction or `reset` (those shorter than
    /// `min_duration_s` not counted).
    pub fn bursts_measured(&self) -> u64 {
        self.measured
    }

    fn pending(&self) -> bool {
        self.queue.iter().any(Option::is_some) || self.train.closed
    }

    /// Writes the pending records and train packets into `out`; returns the number written.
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
            // Cannot fail: the longest record is 158 bytes (tested).
            let (index, fits) = match rec {
                Rec::Burst(b) => (b.start, b.write(&mut j, self.d.decimals).is_ok()),
                Rec::Noise(n) => (n.index, n.write(&mut j).is_ok()),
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
        while self.train.closed {
            let n = self.train_packets(out.get_mut(produced..).unwrap_or_default())?;
            produced += n;
            if self.train.closed {
                return Ok(produced);
            }
            if let Some(c) = self.train.carry.take() {
                self.add_pulse(c);
            }
        }
        Ok(produced)
    }

    /// Writes the fragments of the closed train that fit into `out`; reopens the buffer when
    /// all are written.
    fn train_packets(&mut self, out: &mut [Packet]) -> Result<usize> {
        let t = self.train;
        let freq = if t.freq_n > 0 {
            libm::round(t.freq_sum / t.freq_n as f64)
        } else {
            0.0
        };
        let header = Header {
            modulation: Modulation::Ook,
            channel: 0,
            freq_offset_hz: freq.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
            level_db10: db10(t.best),
            noise_db10: db10(t.best_noise),
            rate_hz: libm::round(self.d.fs).min(f64::from(u32::MAX)) as u32,
        };
        let pairs = self.pairs.as_ref().get(..t.count).ok_or_else(internal)?;
        let mut produced = 0usize;
        let mut it = pulses::packets(t.index, t.flags, &header, pairs).skip(t.sent);
        for slot in out.iter_mut() {
            match it.next() {
                Some(p) => {
                    *slot = p?;
                    produced += 1;
                    self.train.sent += 1;
                }
                None => break,
            }
        }
        if it.next().is_none() {
            self.train = Train {
                carry: self.train.carry,
                ..Train::default()
            };
        }
        Ok(produced)
    }

    /// Adds a pulse to the train (closing it first at a longer gap).
    fn add_pulse(&mut self, b: Pulse) {
        let t = &mut self.train;
        if t.closed {
            t.carry = Some(b);
            return;
        }
        if t.count > 0 {
            let gap = b.start.saturating_sub(t.last_end);
            if gap > self.d.train_gap {
                t.closed = true;
                t.flags = PacketFlags::NONE;
                t.carry = Some(b);
                return;
            }
            if let Some(last) = self.pairs.as_mut().get_mut(t.count - 1) {
                last.gap = u32::try_from(gap).unwrap_or(u32::MAX);
            }
        } else {
            t.index = b.start;
        }
        if let Some(slot) = self.pairs.as_mut().get_mut(t.count) {
            *slot = Pair {
                pulse: u32::try_from(b.len).unwrap_or(u32::MAX),
                gap: 0,
            };
            t.count += 1;
        }
        t.last_end = b.start + b.len;
        if let Some(f) = b.freq {
            t.freq_sum += f;
            t.freq_n += 1;
        }
        if let Some(l) = b.level
            && t.best.is_none_or(|m| l > m)
        {
            t.best = Some(l);
            t.best_noise = b.noise;
        }
        if t.best.is_none() && t.best_noise.is_none() {
            t.best_noise = b.noise;
        }
        if b.truncated || t.count >= self.config.max_pulses {
            t.closed = true;
            t.flags = PacketFlags::TRUNCATED;
        }
    }

    fn push(&mut self, rec: Rec) {
        if let Some(q) = self.queue.iter_mut().find(|q| q.is_none()) {
            *q = Some(rec);
        }
    }

    /// The `2 L + 1` energies of the ring that end at `n` into `dst` (`len` of them, the
    /// oldest first).
    fn snapshot(ring: &[f32], dst: &mut [f32], n: u64, len: usize) {
        let w = ring.len() as u64;
        for (k, d) in dst.iter_mut().take(len).enumerate() {
            let at = n + w - len as u64 + k as u64 + 1;
            *d = ring.get((at % w) as usize).copied().unwrap_or(0.0);
        }
    }

    /// The start and the length of the burst in progress for the middle level `mid` (cut at
    /// `n`, or ended at its tentative end).
    fn edges(&self, n: u64, cut: bool, mid: f64) -> (u64, u64) {
        let r = &self.run;
        let l = self.d.l as f64;
        let t_r = if r.rise_edge {
            let base = r.on.saturating_sub(self.d.l as u64) as f64;
            let rise = self.rise.as_ref().get(..r.rise_len).unwrap_or_default();
            rise_crossing(rise, mid).map_or(r.on as f64, |t| base + t)
        } else {
            r.on as f64 + l / 2.0 - 1.0
        };
        let start = if r.rise_edge {
            libm::round(t_r - l / 2.0 + 1.0).max(0.0) as u64
        } else {
            r.on
        };
        let len = if cut {
            (n + 1).saturating_sub(start)
        } else {
            let off = r.off.unwrap_or(n);
            let base = off.saturating_sub(self.d.l as u64) as f64;
            let t_f = fall_crossing(self.fall.as_ref(), mid).map_or(off as f64, |t| base + t);
            libm::round(t_f - t_r).max(0.0) as u64
        };
        (start, len)
    }

    /// Ends the burst in progress: at its tentative end, or cut at `n`.
    fn finish(&mut self, n: u64, cut: bool) {
        let r = self.run;
        let (sum_e, max_e, y) = if cut {
            (r.sum_e, r.max_e, r.y_now())
        } else {
            (r.off_sum_e, r.off_max_e, r.off_y)
        };
        // The edges at the middle between the noise and the largest energy, then once more at
        // the middle between the noise and the mean energy over that length
        // (B-burst_detect-4).
        let first = self.edges(n, cut, f64::midpoint(r.nz, max_e));
        let top = sum_e / first.1.max(1) as f64;
        let (start, len) = if top.is_finite() {
            self.edges(n, cut, f64::midpoint(r.nz, top))
        } else {
            first
        };
        if len < self.d.min_dur {
            return;
        }
        let fs = self.d.fs;
        let level = sum_e / len as f64;
        let level_dbfs = dbfs(level);
        let snr = finite(10.0 * libm::log10((level - r.nz).max(POWER_FLOOR * r.nz) / r.nz));
        let freq = finite(libm::atan2(y[1], y[0]) * fs / core::f64::consts::TAU)
            .filter(|_| snr.is_some_and(|s| s >= 6.0) && len >= 2);
        let fig = BurstFigures {
            start,
            len,
            dur_s: len as f64 / fs,
            level_dbfs,
            snr_db: snr,
            noise_dbfs: dbfs(r.nz),
            freq_hz: freq,
            truncated: cut,
        };
        self.last = Some(fig);
        self.measured += 1;
        match self.config.output {
            BurstDetectOutput::Records => self.push(Rec::Burst(fig)),
            BurstDetectOutput::Pulses => self.add_pulse(Pulse {
                start,
                len,
                level: level_dbfs,
                noise: fig.noise_dbfs,
                freq,
                truncated: cut,
            }),
        }
    }

    fn begin(&mut self, on: u64, rise_edge: bool) {
        self.run = Run {
            active: true,
            on,
            rise_edge,
            nz: self.nz,
            max_e: f64::NEG_INFINITY,
            ..Run::default()
        };
    }

    /// The detector at sample `n` with energy `e` and lag product `y` (zero while idle).
    #[allow(
        clippy::many_single_char_names,
        clippy::too_many_lines,
        reason = "the names of the specification; the state machine of one sample"
    )]
    fn step(&mut self, n: u64, e: f32, y: C32) {
        let d = self.d;
        let l = d.l as u64;
        let w = 2 * l + 1;
        if let Some(r) = self.ring.as_mut().get_mut((n % w) as usize) {
            *r = e;
        }
        let ev = f64::from(e);
        let warm = self.segs_n > 0;
        if !self.run.active && self.config.output == BurstDetectOutput::Pulses {
            let t = &self.train;
            if t.count > 0
                && !t.closed
                && n >= t.last_end.saturating_add(d.train_gap).saturating_add(2 * l)
            {
                self.train.closed = true;
                self.train.flags = PacketFlags::NONE;
            }
        }
        let (t_on, t_off) = (self.nz * d.t_on, self.nz * d.t_off);
        if !self.run.active && warm && ev >= t_on {
            self.begin(n, true);
        }
        if self.run.active {
            if n == self.run.on {
                self.span_bursts += 1;
            }
            let run = &mut self.run;
            if run.off.is_none() && ev < t_off {
                run.off = Some(n);
                run.off_sum_e = run.sum_e;
                run.off_max_e = run.max_e;
                run.off_y = run.y_now();
                run.fall_taken = false;
            }
            run.sum_e += ev;
            if ev > run.max_e {
                run.max_e = ev;
            }
            let k = (n % 8) as usize;
            if let (Some(a), Some(b)) = (run.yr.get_mut(k), run.yi.get_mut(k)) {
                *a += y.re;
                *b += y.im;
            }
            if n % BURST_DETECT_CHUNK as u64 == BURST_DETECT_CHUNK as u64 - 1 {
                run.fold();
            }
            let run = self.run;
            if run.rise_edge && run.rise_len == 0 && n == run.on + l {
                Self::snapshot(self.ring.as_ref(), self.rise.as_mut(), n, w as usize);
                self.run.rise_len = w as usize;
            }
            if let Some(off) = run.off {
                if off != n && ev >= t_on {
                    self.run.off = None;
                } else {
                    if !run.fall_taken && n == off + l {
                        Self::snapshot(self.ring.as_ref(), self.fall.as_mut(), n, w as usize);
                        self.run.fall_taken = true;
                    }
                    if n == off + d.end_after() {
                        self.run.active = false;
                        self.finish(n, false);
                    }
                }
            }
            if self.run.active && n + 1 - self.run.on >= d.max_dur {
                let run = self.run;
                if run.rise_edge && run.rise_len == 0 {
                    let len = (n + 1 - run.on.saturating_sub(l)) as usize;
                    Self::snapshot(self.ring.as_ref(), self.rise.as_mut(), n, len);
                    self.run.rise_len = len;
                }
                self.run.active = false;
                self.finish(n, true);
                if ev >= t_off {
                    self.begin(n + 1, false);
                }
            }
        }
        // The noise: a segment ends every S samples.
        if n % l == l - 1 {
            self.seg_sum += ev;
        }
        if (n + 1).is_multiple_of(d.seg) {
            let mean = self.seg_sum / (d.seg / l) as f64;
            self.seg_sum = 0.0;
            let at = (n / d.seg) as usize % BURST_DETECT_SEGMENTS;
            if let Some(s) = self.segs.get_mut(at) {
                *s = mean;
            }
            self.segs_n = (self.segs_n + 1).min(BURST_DETECT_SEGMENTS);
            let mut m = f64::INFINITY;
            let mut any = false;
            for &v in self.segs.iter().take(self.segs_n) {
                if v < m {
                    m = v;
                }
                any |= !v.is_nan();
            }
            let nz = m * d.corr;
            self.nz = if any {
                if nz > POWER_FLOOR { nz } else { POWER_FLOOR }
            } else {
                f64::NAN
            };
            let span = BURST_DETECT_SEGMENTS as u64 * d.seg;
            if self.config.output == BurstDetectOutput::Records && (n + 1).is_multiple_of(span) {
                let fig = NoiseFigures {
                    index: n + 1 - span,
                    n: span,
                    noise_dbfs: dbfs(self.nz),
                    bursts: self.span_bursts,
                };
                self.span_bursts = 0;
                self.push(Rec::Noise(fig));
            }
        }
    }

    /// Restores the `moving_sum` state of the start of the chunk.
    fn restore(&mut self) {
        let parts = self.sum.parts_mut();
        parts.hist.copy_from_slice(self.snap.as_ref());
        *parts.position = self.snap_pos;
        *parts.sum = self.snap_sum;
    }

    fn save(&mut self) {
        let parts = self.sum.parts_mut();
        self.snap.as_mut().copy_from_slice(parts.hist);
        self.snap_pos = *parts.position;
        self.snap_sum = *parts.sum;
    }
}

/// The first upward crossing of `mid` in `r`, interpolated, in samples from `r[0]`.
fn rise_crossing(r: &[f32], mid: f64) -> Option<f64> {
    r.windows(2).enumerate().find_map(|(k, w)| {
        let (a, b) = (f64::from(*w.first()?), f64::from(*w.get(1)?));
        (a < mid && b >= mid).then_some(k as f64 + (mid - a) / (b - a))
    })
}

/// The last downward crossing of `mid` in `f`, interpolated, in samples from `f[0]`.
fn fall_crossing(f: &[f32], mid: f64) -> Option<f64> {
    f.windows(2).enumerate().rev().find_map(|(k, w)| {
        let (a, b) = (f64::from(*w.first()?), f64::from(*w.get(1)?));
        (a >= mid && b < mid).then_some(k as f64 + (a - mid) / (a - b))
    })
}

impl<S: Storage> BurstDetectBlock<S>
where
    Sdrk: MagSq<C32> + MovingSum<f32> + DifferentialDetect<C32>,
{
    /// The detector over the piece `x` whose kernels have run (`p` and `e` hold its values),
    /// from input position `consumed`: `Some` progress when it stopped for the output room.
    #[allow(
        clippy::many_single_char_names,
        reason = "the names of the specification"
    )]
    fn scan(
        &mut self,
        x: &[C32],
        consumed: usize,
        output: &mut [Packet],
        produced: &mut usize,
    ) -> Result<Option<Progress>> {
        let m = x.len();
        let mut have_y = false;
        for i in 0..m {
            let ev = self.e.as_ref().get(i).copied().ok_or_else(internal)?;
            let busy =
                self.run.active || (self.segs_n > 0 && f64::from(ev) >= self.nz * self.d.t_on);
            if busy && !have_y {
                let y = self.y.as_mut().get_mut(..m).ok_or_else(internal)?;
                Sdrk.differential_detect(&mut self.diff, x, y)?;
                have_y = true;
            }
            let y = if have_y {
                self.y.as_ref().get(i).copied().unwrap_or_default()
            } else {
                C32::default()
            };
            self.step(self.pos, ev, y);
            self.pos += 1;
            if self.pending() {
                *produced += self.flush(output.get_mut(*produced..).unwrap_or_default())?;
                if self.pending() && i + 1 < m {
                    // Stop after this sample: the kernel states go back to it.
                    self.restore();
                    let e = self.e.as_mut().get_mut(..=i).ok_or_else(internal)?;
                    let p = self.p.as_ref().get(..=i).unwrap_or_default();
                    Sdrk.moving_sum(&mut self.sum, p, e)?;
                    self.diff.load(x.get(i..=i).ok_or_else(internal)?)?;
                    return Ok(Some(Progress {
                        consumed: consumed + i + 1,
                        produced: *produced,
                    }));
                }
                if self.pending() {
                    if !have_y {
                        self.diff.load(x.get(m - 1..m).ok_or_else(internal)?)?;
                    }
                    return Ok(Some(Progress {
                        consumed: consumed + m,
                        produced: *produced,
                    }));
                }
            }
        }
        if !have_y {
            self.diff.load(x.get(m - 1..m).ok_or_else(internal)?)?;
        }
        Ok(None)
    }
}

impl<S: Storage> Block for BurstDetectBlock<S>
where
    Sdrk: MagSq<C32> + MovingSum<f32> + DifferentialDetect<C32>,
{
    type In = C32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        if self.pending() {
            return Ok(Progress {
                consumed: 0,
                produced,
            });
        }
        let mut consumed = 0usize;
        while consumed < input.len() {
            let room = BURST_DETECT_CHUNK - (self.pos % BURST_DETECT_CHUNK as u64) as usize;
            let m = (input.len() - consumed).min(room);
            let x = input.get(consumed..consumed + m).ok_or_else(internal)?;
            let p = self.p.as_mut().get_mut(..m).ok_or_else(internal)?;
            Sdrk.mag_sq(x, p)?;
            self.save();
            let e = self.e.as_mut().get_mut(..m).ok_or_else(internal)?;
            Sdrk.moving_sum(
                &mut self.sum,
                self.p.as_ref().get(..m).unwrap_or_default(),
                e,
            )?;
            if let Some(progress) = self.scan(x, consumed, output, &mut produced)? {
                return Ok(progress);
            }
            consumed += m;
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        let r = self.d.bound(&self.config);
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
        self.pos = 0;
        self.sum.reset();
        self.diff.reset();
        self.ring.as_mut().fill(0.0);
        self.segs = [0.0; BURST_DETECT_SEGMENTS];
        self.segs_n = 0;
        self.seg_sum = 0.0;
        self.nz = f64::NAN;
        self.span_bursts = 0;
        self.run = Run::default();
        self.train = Train::default();
        self.queue = [None; QUEUE];
        self.last = None;
        self.measured = 0;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        let mut c = self.config;
        c.put(name, value)?;
        check_hysteresis(c.threshold_db, c.hysteresis_db)?;
        self.config = c;
        self.d.runtime(&c);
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
    fn the_longest_records_fit_and_parse() {
        let b = BurstFigures {
            start: 0,
            len: 1 << 40,
            dur_s: -1.2345e-29,
            level_dbfs: Some(-5000.0),
            snr_db: Some(-5000.0),
            noise_dbfs: Some(-5000.0),
            freq_hz: Some(-2_147_483_648.0),
            truncated: false,
        };
        let mut j = JsonBuf::new();
        b.write(&mut j, 5).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"burst\",\"len\":1099511627776,\"dur_s\":-1.2345e-29,\
              \"level_dbfs\":-999.9,\"snr_db\":-999.9,\"noise_dbfs\":-999.9,\
              \"freq_hz\":-2147483648.00000,\"truncated\":false}"
        );
        assert_eq!(j.len(), 158);
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert_eq!(v["type"], "burst");
        let n = NoiseFigures {
            index: 0,
            n: 1 << 40,
            noise_dbfs: Some(-5000.0),
            bursts: 1 << 40,
        };
        let mut j = JsonBuf::new();
        n.write(&mut j).unwrap();
        assert_eq!(j.len(), 77);
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert_eq!(v["bursts"], 1u64 << 40);
    }

    #[test]
    fn the_records_follow_the_figures() {
        let b = BurstFigures {
            start: 7,
            len: 5000,
            dur_s: 5e-3,
            level_dbfs: Some(-20.07),
            snr_db: Some(19.94),
            noise_dbfs: Some(-40.0),
            freq_hz: Some(12_503.4),
            truncated: true,
        };
        let mut j = JsonBuf::new();
        b.write(&mut j, 0).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"burst\",\"len\":5000,\"dur_s\":5.0000e-3,\"level_dbfs\":-20.1,\
              \"snr_db\":19.9,\"noise_dbfs\":-40.0,\"freq_hz\":12503,\"truncated\":true}"
        );
        let b = BurstFigures {
            freq_hz: None,
            level_dbfs: None,
            ..b
        };
        let mut j = JsonBuf::new();
        b.write(&mut j, 1).unwrap();
        assert!(j.as_bytes().windows(14).any(|w| w == b"\"freq_hz\":null"));
        assert!(
            j.as_bytes()
                .windows(17)
                .any(|w| w == b"\"level_dbfs\":null")
        );
        let n = NoiseFigures {
            index: 0,
            n: 160_000,
            noise_dbfs: None,
            bursts: 3,
        };
        let mut j = JsonBuf::new();
        n.write(&mut j).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"noise\",\"n\":160000,\"noise_dbfs\":null,\"bursts\":3}"
        );
    }

    #[test]
    fn crossings_interpolate() {
        let r = [0.0f32, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0];
        assert_eq!(rise_crossing(&r, 0.5), Some(3.0));
        assert_eq!(rise_crossing(&r, 0.375), Some(2.5));
        let f = [1.0f32, 1.0, 0.75, 0.5, 0.25, 0.0];
        assert_eq!(fall_crossing(&f, 0.5), Some(3.0));
        assert_eq!(fall_crossing(&f, 2.0), None);
    }
}
