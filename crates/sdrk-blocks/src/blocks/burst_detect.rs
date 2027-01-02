//! `burst_detect`: an energy detector with CFAR and hysteresis on one `C32` stream. It
//! measures each burst (start, length, level, SNR, frequency) as a JSON record, or writes the
//! bursts as pulse trains of `sdrk_proto::pulses`.
//!
//! The detector is `burst_detector`, which `pulse_describe` runs too: per chunk of
//! [`BURST_DETECT_CHUNK`] samples `mag_sq`, `moving_sum` and, where it is busy,
//! `differential_detect`, then a step per sample on the energies, so the records do not depend
//! on how the input is cut.

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_core::kernels::differential::DifferentialDetect;
use sdrk_core::kernels::moving_sum::MovingSum;
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};
use sdrk_proto::pulses::{self, Header, MAX_PAIRS, Modulation, Pair};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::burst_detector::{Derived, Detector, DetectorParams, DetectorSink, Step, samples};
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

/// Pending records of one sample: a burst and a noise record at most.
const QUEUE: usize = 2;

const OUTPUTS: &[&str] = &["records", "pulses"];

/// The parameters of the detector, shared with `pulse_describe`.
pub(crate) const DETECTOR_PARAMS: [ParamDesc; 7] = [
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
];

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
        DETECTOR_PARAMS[0],
        DETECTOR_PARAMS[1],
        DETECTOR_PARAMS[2],
        DETECTOR_PARAMS[3],
        DETECTOR_PARAMS[4],
        DETECTOR_PARAMS[5],
        DETECTOR_PARAMS[6],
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

impl BurstDetectConfig {
    /// Checks the configuration against the input rate (1 Hz to 2^32 - 1 Hz).
    ///
    /// # Errors
    /// `OutOfRange` for a parameter or a rate outside its range, `InvalidParameter` for a
    /// `hysteresis_db` above `threshold_db` or a `max_duration_s` that is not 1 to 2^40
    /// samples.
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        check_f64("train_gap_s", self.train_gap_s, 1e-6, 10.0)?;
        check_count("max_pulses", self.max_pulses, 1, BURST_DETECT_MAX_PULSES)?;
        check_f64("center_hz", self.center_hz, -HZ_LIMIT, HZ_LIMIT)?;
        check_detector(&params(self), rate_in)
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

/// Checks the parameters of the detector and the rate (1 Hz to 2^32 - 1 Hz).
pub(crate) fn check_detector(c: &DetectorParams, rate_in: Rate) -> Result<()> {
    check_f64("threshold_db", c.threshold_db, 1.0, 60.0)?;
    check_f64("hysteresis_db", c.hysteresis_db, 0.0, 60.0)?;
    check_count("window", c.window, 1, BURST_DETECT_MAX_WINDOW)?;
    check_f64("noise_window_s", c.noise_window_s, 1e-3, 60.0)?;
    check_f64("min_duration_s", c.min_duration_s, 0.0, 3600.0)?;
    check_f64("min_gap_s", c.min_gap_s, 0.0, 3600.0)?;
    check_f64("max_duration_s", c.max_duration_s, 1e-6, 3600.0)?;
    check_hysteresis(c.threshold_db, c.hysteresis_db)?;
    let fs = rate_in.as_f64();
    check_f64("rate_hz", fs, 1.0, MAX_RATE_HZ)?;
    let d = samples(c.max_duration_s, fs);
    if !(1..=MAX_SAMPLES).contains(&d) {
        return Err(Error::InvalidParameter {
            name: "max_duration_s",
            reason: "max_duration_s must be 1 to 2^40 samples at the input rate",
        });
    }
    Ok(())
}

pub(crate) fn check_hysteresis(threshold_db: f64, hysteresis_db: f64) -> Result<()> {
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
    /// Writes the `noise` record, the count of the bursts under the key `count`.
    pub(crate) fn write(&self, j: &mut JsonBuf, count: &str) -> core::fmt::Result {
        write!(j, "{{\"type\":\"noise\",\"n\":{},", self.n)?;
        db(j, "noise_dbfs", self.noise_dbfs.unwrap_or(f64::NAN))?;
        write!(j, ",\"{count}\":{}}}", self.bursts)
    }
}

/// A record waiting for room in the output.
#[derive(Debug, Clone, Copy)]
enum Rec {
    Burst(BurstFigures),
    Noise(NoiseFigures),
}

/// The detector parameters of a configuration.
fn params(c: &BurstDetectConfig) -> DetectorParams {
    DetectorParams {
        threshold_db: c.threshold_db,
        hysteresis_db: c.hysteresis_db,
        window: c.window,
        noise_window_s: c.noise_window_s,
        min_duration_s: c.min_duration_s,
        min_gap_s: c.min_gap_s,
        max_duration_s: c.max_duration_s,
    }
}

/// The bound of the packets per input sample, `2 / B` (times the fragments of a train).
fn bound(c: &BurstDetectConfig, d: &Derived) -> Ratio {
    let frags = match c.output {
        BurstDetectOutput::Records => 1,
        BurstDetectOutput::Pulses => c.max_pulses.div_ceil(MAX_PAIRS) as u64,
    };
    records_bound(d, frags)
}

/// `2 frags / B`, `B` the fewest samples between two bursts or noise records.
pub(crate) fn records_bound(d: &Derived, frags: u64) -> Ratio {
    let b = (1 + d.end_after())
        .min(d.max_dur)
        .min(BURST_DETECT_SEGMENTS as u64 * d.seg)
        .max(1);
    Ratio::new(2 * frags, b).unwrap_or(Ratio::ONE)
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

/// The records and trains of the block: the sink of the detector.
struct Out<S: Storage> {
    output: BurstDetectOutput,
    max_pulses: usize,
    train_gap: u64,
    fs: f64,
    decimals: usize,
    train: Train,
    pairs: S::Buf<Pair>,
    queue: [Option<Rec>; QUEUE],
    last: Option<BurstFigures>,
    measured: u64,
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
    det: Detector<S>,
    out: Out<S>,
}

impl<S: Storage> core::fmt::Debug for BurstDetectBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BurstDetectBlock")
            .field("config", &self.config)
            .field("position", &self.det.position())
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
        config.validate(rate_in)?;
        let det = Detector::new(&params(config), rate_in, storage)?;
        let train = match config.output {
            BurstDetectOutput::Records => 0,
            BurstDetectOutput::Pulses => config.max_pulses,
        };
        let fs = rate_in.as_f64();
        let out = Out {
            output: config.output,
            max_pulses: config.max_pulses,
            train_gap: samples(config.train_gap_s, fs),
            fs,
            decimals: det.d.decimals,
            train: Train::default(),
            pairs: storage.alloc::<Pair>(train)?,
            queue: [None; QUEUE],
            last: None,
            measured: 0,
        };
        Ok(Self {
            config: *config,
            det,
            out,
        })
    }

    /// Bytes of storage that [`BurstDetectBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`BurstDetectConfig::validate`].
    pub fn storage_bytes(config: &BurstDetectConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        Detector::<S>::plan(config.window, &mut plan)?;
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
        config.validate(rate_in)?;
        let d = Derived::new(&params(config), rate_in.as_f64());
        Ok(rate_in.scale(bound(config, &d))?)
    }

    /// The configuration of the block.
    pub fn config(&self) -> &BurstDetectConfig {
        &self.config
    }

    /// The samples of a noise segment, `S`.
    pub fn segment_len(&self) -> u64 {
        self.det.d.seg
    }

    /// The noise estimate in linear power (`NaN` before the first segment ended).
    pub fn noise(&self) -> f64 {
        self.det.noise()
    }

    /// The figures of the last burst that was measured (in both outputs), unrounded.
    pub fn last_burst(&self) -> Option<&BurstFigures> {
        self.out.last.as_ref()
    }

    /// The bursts measured since construction or `reset` (those shorter than
    /// `min_duration_s` not counted).
    pub fn bursts_measured(&self) -> u64 {
        self.out.measured
    }
}

impl<S: Storage> Out<S> {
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
            rate_hz: libm::round(self.fs).min(f64::from(u32::MAX)) as u32,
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
            if gap > self.train_gap {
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
        if b.truncated || t.count >= self.max_pulses {
            t.closed = true;
            t.flags = PacketFlags::TRUNCATED;
        }
    }

    fn push(&mut self, rec: Rec) {
        if let Some(q) = self.queue.iter_mut().find(|q| q.is_none()) {
            *q = Some(rec);
        }
    }

    fn reset(&mut self) {
        self.train = Train::default();
        self.queue = [None; QUEUE];
        self.last = None;
        self.measured = 0;
    }
}

impl<S: Storage> DetectorSink for Out<S> {
    fn before(&mut self, n: u64, active: bool, d: &Derived) {
        if !active && self.output == BurstDetectOutput::Pulses {
            let t = &self.train;
            if t.count > 0
                && !t.closed
                && n >= t
                    .last_end
                    .saturating_add(self.train_gap)
                    .saturating_add(2 * d.l as u64)
            {
                self.train.closed = true;
                self.train.flags = PacketFlags::NONE;
            }
        }
    }

    fn after(&mut self, _n: u64, _p: f32, _y: C32, step: &Step, _nz: f64) {
        if let Some((fig, cut)) = step.burst {
            self.last = Some(fig);
            self.measured += 1;
            match self.output {
                BurstDetectOutput::Records => self.push(Rec::Burst(fig)),
                BurstDetectOutput::Pulses => self.add_pulse(Pulse {
                    start: fig.start,
                    len: fig.len,
                    level: fig.level_dbfs,
                    noise: fig.noise_dbfs,
                    freq: fig.freq_hz,
                    truncated: cut,
                }),
            }
        }
        if let Some(noise) = step.noise
            && self.output == BurstDetectOutput::Records
        {
            self.push(Rec::Noise(noise));
        }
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
                Rec::Burst(b) => (b.start, b.write(&mut j, self.decimals).is_ok()),
                Rec::Noise(n) => (n.index, n.write(&mut j, "bursts").is_ok()),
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
        self.det.process(input, output, &mut self.out)
    }

    fn timing(&self) -> BlockTiming {
        let r = bound(&self.config, &self.det.d);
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
        self.det.d.runtime(&params(&c));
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
        n.write(&mut j, "bursts").unwrap();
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
        n.write(&mut j, "bursts").unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"noise\",\"n\":160000,\"noise_dbfs\":null,\"bursts\":3}"
        );
    }
}
