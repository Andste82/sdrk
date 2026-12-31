//! `signal_stats`: the level statistics of a `C32` or `CQ15` stream per interval (mean, spread,
//! extremes, PAPR, DC, the shape of the envelope, IQ imbalance, duty cycle and period) and a fast
//! level record for a level bar, as JSON records.
//!
//! The block cuts the input into slices at every boundary of its three grids (the intervals,
//! the steps of the envelope series inside an interval and the level records) and after at most
//! [`IQ_MOMENTS_MAX_LEN`] samples, each cut a function of the sample index alone, and runs the
//! kernel `iq_moments` once per slice; a slice that the end of a call cuts waits in the storage
//! until its last sample arrives, so the records do not depend on how the input is cut. The
//! figures of a slice are added in `f64`.

#![allow(
    clippy::many_single_char_names,
    reason = "the names of the formulas of the specification (N, M, D, K, mu, a, b, c)"
)]

use core::fmt::Write as _;

use sdrk_core::kernels::dot::DotReal;
use sdrk_core::kernels::iq_moments::{
    IQ_MOMENTS_MAX_LEN, IqMoments, IqMomentsParams, IqMomentsSample, IqMomentsSums,
};
use sdrk_core::{C32, CQ15};
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::noise_floor::check_f64;
use super::record::{db, num, sci};
use super::{check_count, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Packets, StreamElem};
use crate::storage::{Plan, Storage};

/// Fewest samples of an interval.
pub const SIGNAL_STATS_MIN_INTERVAL: u64 = 1024;
/// Most samples of an interval.
pub const SIGNAL_STATS_MAX_INTERVAL: u64 = 1 << 40;
/// Fewest samples of a level record.
pub const SIGNAL_STATS_MIN_LEVEL: u64 = 16;
/// Most points of the envelope series of an interval.
pub const SIGNAL_STATS_MAX_POINTS: usize = 4096;

/// The floor of a power in dB: `10 log10(max(p, 1e-20))`.
const POWER_FLOOR: f64 = 1e-20;
/// Below this mean power an interval gives no shift for the next one.
const SHIFT_FLOOR: f64 = 1e-30;
/// The records that end at one sample: `level`, `power`, `shape`.
const QUEUE: usize = 3;

/// Description of the `signal_stats` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "signal_stats",
    summary: "Level statistics of a complex stream per interval (power, shape, IQ imbalance, duty, period) and level records.",
    details: "A sink of the stream. Per interval of N = round(interval_s fs) samples a power \
        record {type power, n, mean_dbfs, std_dbfs (the standard deviation of the power), \
        min_dbfs, max_dbfs (of the power |x|^2), peak_dbfs (20 log10 of the largest |re| or \
        |im|), papr_db, clip, bad} and a shape record {type shape, dc_i, dc_q, dc_db (the DC \
        power against the mean power), cv (std / mean of |x|^2), kurt (the kurtosis of |x|^2, \
        not the excess: 9 for complex Gaussian noise), iq_amp_db and iq_phase_deg (the gain \
        and phase of Q against I of a proper signal), duty (the share of the envelope points \
        at most duty_db below the largest), period_s and period_rho (the period of the \
        envelope by autocorrelation and its correlation)}; per M = round(fs / level_rate_hz) \
        samples a level record {type level, n, peak_dbfs, mean_dbfs, clip, bad}, written \
        before the records of an interval that ends at the same sample. Every record has the \
        index of its first sample. The envelope series has K' = floor(N / D) points of \
        D = ceil(N / period_points) samples. A sample is clipped when |re| or |im| is at least \
        clip_level (cq15: the code ceil(32768 clip_level)), bad when its power is NaN or \
        infinite; with a bad sample every real figure of the interval is null. A figure that \
        is not valid is null: papr_db, dc_db and duty below a mean power of 1e-20, cv with \
        non-finite sums, kurt below a cv of 1e-3, the IQ imbalance for an improper signal \
        (kappa >= 0.5: BPSK-like, real, DC), the period when the envelope does not vary, \
        has no negative correlation in the first half or a correlation at the period below \
        0.5. The moments of an interval are taken about the mean power of the interval before \
        it. interval_s 0: no power and shape records; level_rate_hz 0: no level records \
        (not both). dB to 0.1, the IQ imbalance to 0.01, ratios to 0.0001, other reals \
        {:.4e}. Storage: 4 period_points bytes for the envelope series and the samples of \
        the longest slice (at most 4096) for a slice that a call cuts.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32, PortType::CQ15],
        description: "The complex samples, full scale 1.0 per component.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "Level, power and shape records as JSON text packets.",
    }],
    params: &[
        ParamDesc {
            name: "interval_s",
            unit: Unit::Seconds,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 86_400.0,
                default: Some(1.0),
            },
            typical: "1",
            mutability: Mutability::Build,
            description: "Length of a statistics interval, 0 (none) or 1 ms to 86400 s; \
                1024 to 2^40 samples.",
        },
        ParamDesc {
            name: "level_rate_hz",
            unit: Unit::Hz,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 1000.0,
                default: Some(25.0),
            },
            typical: "25: a level bar",
            mutability: Mutability::Build,
            description: "Rate of the level records, 0 (none) or 0.1 to 1000 Hz; at least 16 \
                samples per record.",
        },
        ParamDesc {
            name: "period_points",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 64,
                max: SIGNAL_STATS_MAX_POINTS as i64,
                default: Some(1024),
            },
            typical: "1024",
            mutability: Mutability::Build,
            description: "The most points of the envelope series of an interval, 64 to 4096.",
        },
        ParamDesc {
            name: "clip_level",
            unit: Unit::Ratio,
            kind: ParamKind::F64 {
                min: 0.5,
                max: 1.0,
                default: Some(0.99),
            },
            typical: "0.99 for 8-bit inputs (both extremes of cu8, ±0.996; -1.0 and ±0.992 of \
                cs8), 0.9999 for 16-bit",
            mutability: Mutability::Runtime,
            description: "A sample is clipped when |re| or |im| is at least this, 0.5 to 1.",
        },
        ParamDesc {
            name: "duty_db",
            unit: Unit::Decibel,
            kind: ParamKind::F64 {
                min: 0.1,
                max: 60.0,
                default: Some(10.0),
            },
            typical: "10",
            mutability: Mutability::Runtime,
            description: "An envelope point is on when it is at most this far below the \
                largest point of the interval, 0.1 to 60 dB.",
        },
    ],
    required: &[],
};

/// Configuration of [`SignalStatsBlock`].
///
/// ```
/// use sdrk_blocks::SignalStatsConfig;
/// let cfg = SignalStatsConfig { interval_s: 0.5, ..SignalStatsConfig::default() };
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(1_000_000)?).is_ok());
/// let none = SignalStatsConfig { interval_s: 0.0, level_rate_hz: 0.0, ..cfg };
/// assert!(none.validate(sdrk_kernels::Rate::hz(1_000_000)?).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalStatsConfig {
    /// Length of an interval in seconds, 0 or 1e-3 to 86400.
    pub interval_s: f64,
    /// Rate of the level records in Hz, 0 or 0.1 to 1000.
    pub level_rate_hz: f64,
    /// The most points of the envelope series, 64 to 4096.
    pub period_points: usize,
    /// The clipping level per component, 0.5 to 1 (runtime).
    pub clip_level: f64,
    /// The on level of the duty cycle below the largest envelope point in dB, 0.1 to 60
    /// (runtime).
    pub duty_db: f64,
}

impl Default for SignalStatsConfig {
    fn default() -> Self {
        Self {
            interval_s: 1.0,
            level_rate_hz: 25.0,
            period_points: 1024,
            clip_level: 0.99,
            duty_db: 10.0,
        }
    }
}

/// `round(v)` in samples, saturating; `None` when it is not finite.
fn samples(v: f64) -> Option<u64> {
    let r = libm::round(v);
    r.is_finite().then(|| {
        if r >= 1.8e19 {
            u64::MAX
        } else {
            r.max(0.0) as u64
        }
    })
}

impl SignalStatsConfig {
    /// Checks the configuration against the input rate.
    ///
    /// # Errors
    /// `OutOfRange` for a parameter outside its range, `InvalidParameter` for `interval_s`
    /// and `level_rate_hz` both 0, an interval that is not 1024 to 2^40 samples or a level
    /// record of fewer than 16 samples.
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        let fs = rate_in.as_f64();
        if self.interval_s != 0.0 {
            check_f64("interval_s", self.interval_s, 1e-3, 86_400.0)?;
        }
        if self.level_rate_hz != 0.0 {
            check_f64("level_rate_hz", self.level_rate_hz, 0.1, 1000.0)?;
        }
        check_count(
            "period_points",
            self.period_points,
            64,
            SIGNAL_STATS_MAX_POINTS,
        )?;
        check_f64("clip_level", self.clip_level, 0.5, 1.0)?;
        check_f64("duty_db", self.duty_db, 0.1, 60.0)?;
        if self.interval_s == 0.0 && self.level_rate_hz == 0.0 {
            return Err(Error::InvalidParameter {
                name: "interval_s",
                reason: "interval_s and level_rate_hz must not both be 0",
            });
        }
        if self.interval_s != 0.0 {
            let n = samples(self.interval_s * fs).unwrap_or(0);
            if !(SIGNAL_STATS_MIN_INTERVAL..=SIGNAL_STATS_MAX_INTERVAL).contains(&n) {
                return Err(Error::InvalidParameter {
                    name: "interval_s",
                    reason: "interval_s must be 1024 to 2^40 samples at the input rate",
                });
            }
        }
        if self.level_rate_hz != 0.0 {
            let m = samples(fs / self.level_rate_hz).unwrap_or(0);
            if !(SIGNAL_STATS_MIN_LEVEL..=SIGNAL_STATS_MAX_INTERVAL).contains(&m) {
                return Err(Error::InvalidParameter {
                    name: "level_rate_hz",
                    reason: "level_rate_hz must give 16 to 2^40 samples per level record",
                });
            }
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
            "interval_s" => self.interval_s = value.as_f64()?,
            "level_rate_hz" => self.level_rate_hz = value.as_f64()?,
            "period_points" => self.period_points = value.as_usize()?,
            "clip_level" => self.clip_level = value.as_f64()?,
            "duty_db" => self.duty_db = value.as_f64()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "interval_s" => Ok(ParamValue::F64(self.interval_s)),
            "level_rate_hz" => Ok(ParamValue::F64(self.level_rate_hz)),
            "period_points" => Ok(ParamValue::I64(
                i64::try_from(self.period_points).unwrap_or(i64::MAX),
            )),
            "clip_level" => Ok(ParamValue::F64(self.clip_level)),
            "duty_db" => Ok(ParamValue::F64(self.duty_db)),
            _ => unknown(),
        }
    }
}

/// The sample types of [`SignalStatsBlock`], `C32` and `CQ15`: the kernel's figures of a slice
/// in units of the full scale.
pub trait SignalStatsSample: IqMomentsSample + StreamElem {
    /// The clipping threshold of the kernel for `clip_level`.
    fn clip(level: f64) -> Self::Abs;
    /// The figures of a slice, full scale 1.0 per component.
    fn figures(s: &IqMomentsSums<Self>) -> Slice;
}

/// The figures of one kernel call, full scale 1.0 per component.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slice {
    /// `sum_i`, `sum_q`, `sum_ii`, `sum_qq`, `sum_iq`.
    pub sums: [f64; 5],
    /// `sum_d1` to `sum_d4`.
    pub d: [f64; 4],
    /// The smallest and largest power and the largest component.
    pub min_p: f64,
    /// See `min_p`.
    pub max_p: f64,
    /// See `min_p`.
    pub max_abs: f64,
    /// The clipped samples.
    pub clip: u64,
    /// The bad samples.
    pub bad: u64,
}

impl SignalStatsSample for C32 {
    fn clip(level: f64) -> f32 {
        level as f32
    }
    fn figures(s: &IqMomentsSums<C32>) -> Slice {
        Slice {
            sums: [s.sum_i, s.sum_q, s.sum_ii, s.sum_qq, s.sum_iq].map(f64::from),
            d: [s.sum_d1, s.sum_d2, s.sum_d3, s.sum_d4].map(f64::from),
            min_p: f64::from(s.min_p),
            max_p: f64::from(s.max_p),
            max_abs: f64::from(s.max_abs),
            clip: u64::from(s.clip),
            bad: u64::from(s.bad),
        }
    }
}

/// `2^-15` and `2^-30`.
const Q15: f64 = 1.0 / 32_768.0;
const Q30: f64 = Q15 * Q15;

impl SignalStatsSample for CQ15 {
    fn clip(level: f64) -> u16 {
        // At most 32768: `clip_level` is at most 1.
        libm::ceil(level * 32_768.0).clamp(0.0, 65_535.0) as u16
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "the sums of a slice are below 2^43, exact in f64"
    )]
    fn figures(s: &IqMomentsSums<CQ15>) -> Slice {
        Slice {
            sums: [
                s.sum_i as f64 * Q15,
                s.sum_q as f64 * Q15,
                s.sum_ii as f64 * Q30,
                s.sum_qq as f64 * Q30,
                s.sum_iq as f64 * Q30,
            ],
            d: [s.sum_d1, s.sum_d2, s.sum_d3, s.sum_d4].map(f64::from),
            min_p: f64::from(s.min_p) * Q30,
            max_p: f64::from(s.max_p) * Q30,
            max_abs: f64::from(s.max_abs) * Q15,
            clip: u64::from(s.clip),
            bad: u64::from(s.bad),
        }
    }
}

/// The figures of a `level` record, unrounded; `None` for a figure that is not valid or not
/// finite (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalLevelFigures {
    /// The first sample of the step (the packet index).
    pub index: u64,
    /// Its samples, `M`.
    pub n: u64,
    /// `20 log10` of the largest `|re|` or `|im|`, in dBFS.
    pub peak_dbfs: Option<f64>,
    /// `10 log10` of the mean power, in dBFS.
    pub mean_dbfs: Option<f64>,
    /// The clipped samples.
    pub clip: u64,
    /// The samples with a NaN or infinite power.
    pub bad: u64,
}

/// The figures of a `power` record, unrounded; `None` for a figure that is not valid or not
/// finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalPowerFigures {
    /// The first sample of the interval (the packet index).
    pub index: u64,
    /// Its samples, `N`.
    pub n: u64,
    /// The mean power, in dBFS.
    pub mean_dbfs: Option<f64>,
    /// The standard deviation of the power, in dBFS.
    pub std_dbfs: Option<f64>,
    /// The smallest power, in dBFS.
    pub min_dbfs: Option<f64>,
    /// The largest power, in dBFS.
    pub max_dbfs: Option<f64>,
    /// `20 log10` of the largest `|re|` or `|im|`, in dBFS.
    pub peak_dbfs: Option<f64>,
    /// The largest power against the mean, in dB.
    pub papr_db: Option<f64>,
    /// The clipped samples.
    pub clip: u64,
    /// The samples with a NaN or infinite power.
    pub bad: u64,
}

/// The figures of a `shape` record, unrounded; `None` for a figure that is not valid or not
/// finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalShapeFigures {
    /// The first sample of the interval (the packet index).
    pub index: u64,
    /// The mean of the real part.
    pub dc_i: Option<f64>,
    /// The mean of the imaginary part.
    pub dc_q: Option<f64>,
    /// The power of the mean against the mean power, in dB.
    pub dc_db: Option<f64>,
    /// The standard deviation of the power over its mean.
    pub cv: Option<f64>,
    /// The kurtosis of the power (not the excess).
    pub kurt: Option<f64>,
    /// The gain of Q against I, in dB.
    pub iq_amp_db: Option<f64>,
    /// The phase of Q against I, in degrees.
    pub iq_phase_deg: Option<f64>,
    /// The share of the envelope points at most `duty_db` below the largest.
    pub duty: Option<f64>,
    /// The period of the envelope, in seconds.
    pub period_s: Option<f64>,
    /// The correlation of the envelope at the period.
    pub period_rho: Option<f64>,
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// `10 log10(max(p, 1e-20))` of a finite power, else `None`.
fn dbfs(p: f64) -> Option<f64> {
    p.is_finite()
        .then(|| 10.0 * libm::log10(if p > POWER_FLOOR { p } else { POWER_FLOOR }))
}

fn nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

impl SignalLevelFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(j, "{{\"type\":\"level\",\"n\":{},", self.n)?;
        db(j, "peak_dbfs", nan(self.peak_dbfs))?;
        j.write_char(',')?;
        db(j, "mean_dbfs", nan(self.mean_dbfs))?;
        write!(j, ",\"clip\":{},\"bad\":{}}}", self.clip, self.bad)
    }
}

impl SignalPowerFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(j, "{{\"type\":\"power\",\"n\":{},", self.n)?;
        for (key, v) in [
            ("mean_dbfs", self.mean_dbfs),
            ("std_dbfs", self.std_dbfs),
            ("min_dbfs", self.min_dbfs),
            ("max_dbfs", self.max_dbfs),
            ("peak_dbfs", self.peak_dbfs),
            ("papr_db", self.papr_db),
        ] {
            db(j, key, nan(v))?;
            j.write_char(',')?;
        }
        write!(j, "\"clip\":{},\"bad\":{}}}", self.clip, self.bad)
    }
}

impl SignalShapeFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        j.write_str("{\"type\":\"shape\",")?;
        sci(j, "dc_i", nan(self.dc_i))?;
        j.write_char(',')?;
        sci(j, "dc_q", nan(self.dc_q))?;
        j.write_char(',')?;
        db(j, "dc_db", nan(self.dc_db))?;
        j.write_char(',')?;
        sci(j, "cv", nan(self.cv))?;
        j.write_char(',')?;
        sci(j, "kurt", nan(self.kurt))?;
        j.write_char(',')?;
        num(
            j,
            "iq_amp_db",
            nan(self.iq_amp_db).clamp(-999.99, 999.99),
            2,
        )?;
        j.write_char(',')?;
        num(j, "iq_phase_deg", nan(self.iq_phase_deg), 2)?;
        j.write_char(',')?;
        num(j, "duty", nan(self.duty), 4)?;
        j.write_char(',')?;
        sci(j, "period_s", nan(self.period_s))?;
        j.write_char(',')?;
        num(j, "period_rho", nan(self.period_rho), 4)?;
        j.write_char('}')
    }
}

/// A record waiting for room in the output.
#[derive(Debug, Clone, Copy)]
enum Rec {
    Level(SignalLevelFigures),
    Power(SignalPowerFigures),
    Shape(SignalShapeFigures),
}

/// The sums of an interval or a level step, `f64`.
#[derive(Debug, Clone, Copy)]
struct Acc {
    n: u64,
    sums: [f64; 5],
    d: [f64; 4],
    /// The sum of the power.
    p: f64,
    min_p: f64,
    max_p: f64,
    max_abs: f64,
    clip: u64,
    bad: u64,
}

impl Acc {
    const EMPTY: Acc = Acc {
        n: 0,
        sums: [0.0; 5],
        d: [0.0; 4],
        p: 0.0,
        min_p: f64::INFINITY,
        max_p: 0.0,
        max_abs: 0.0,
        clip: 0,
        bad: 0,
    };

    fn add(&mut self, len: usize, s: &Slice, p: f64) {
        self.n += len as u64;
        for (a, v) in self.sums.iter_mut().zip(s.sums) {
            *a += v;
        }
        for (a, v) in self.d.iter_mut().zip(s.d) {
            *a += v;
        }
        self.p += p;
        // The select form of the kernel; the kernel's extremes are never NaN.
        self.min_p = if s.min_p < self.min_p {
            s.min_p
        } else {
            self.min_p
        };
        self.max_p = if s.max_p > self.max_p {
            s.max_p
        } else {
            self.max_p
        };
        self.max_abs = if s.max_abs > self.max_abs {
            s.max_abs
        } else {
            self.max_abs
        };
        self.clip += s.clip;
        self.bad += s.bad;
    }
}

/// The derived constants of a configuration, in samples.
#[derive(Debug, Clone, Copy)]
struct Derived {
    fs: f64,
    /// `N`, 0 without intervals.
    n: u64,
    /// `M`, 0 without level records.
    m: u64,
    /// `D`, the samples of an envelope step.
    d: u64,
    /// `K'`, the points of the envelope series.
    k: usize,
    /// The longest slice.
    longest: usize,
}

impl Derived {
    fn new(c: &SignalStatsConfig, rate_in: Rate) -> Result<Self> {
        c.validate(rate_in)?;
        let fs = rate_in.as_f64();
        let n = if c.interval_s == 0.0 {
            0
        } else {
            samples(c.interval_s * fs).unwrap_or(0)
        };
        let m = if c.level_rate_hz == 0.0 {
            0
        } else {
            samples(fs / c.level_rate_hz).unwrap_or(0)
        };
        let (d, k) = if n == 0 {
            (0, 0)
        } else {
            let d = n.div_ceil(c.period_points as u64);
            (d, usize::try_from(n / d).unwrap_or(0))
        };
        let mut longest = IQ_MOMENTS_MAX_LEN as u64;
        if n > 0 {
            longest = longest.min(d);
        }
        if m > 0 {
            longest = longest.min(m);
        }
        Ok(Self {
            fs,
            n,
            m,
            d,
            k,
            longest: usize::try_from(longest).unwrap_or(IQ_MOMENTS_MAX_LEN),
        })
    }

    /// The end of the slice that starts at `s`: the next boundary of a grid, at most
    /// [`IQ_MOMENTS_MAX_LEN`] samples on (the reference of [`Grid`]).
    #[cfg(test)]
    fn cut(&self, s: u64) -> u64 {
        let mut end = s + IQ_MOMENTS_MAX_LEN as u64;
        if self.n > 0 {
            let q = s % self.n;
            end = end.min(s - q + self.n);
            if q < self.k as u64 * self.d {
                end = end.min(s - q + (q / self.d + 1) * self.d);
            }
        }
        if let Some(q) = s.checked_div(self.m) {
            end = end.min((q + 1) * self.m);
        }
        end
    }

    /// `2 / N + 1 / M`, rounded up where the exact fraction does not fit.
    fn bound(&self) -> Ratio {
        let (n, m) = (u128::from(self.n), u128::from(self.m));
        let (num, den) = match (n, m) {
            (0, m) => (1, m),
            (n, 0) => (2, n),
            (n, m) => (2 * m + n, n * m),
        };
        let g = gcd(num, den.max(1));
        let (num, den) = (num / g, den.max(1) / g);
        match (u64::try_from(num), u64::try_from(den)) {
            (Ok(a), Ok(b)) => Ratio::new(a, b).unwrap_or(Ratio::ONE),
            // At most `3 / min(N, M)`.
            _ => Ratio::new(3, self.n.min(self.m).max(1)).unwrap_or(Ratio::ONE),
        }
    }
}

/// The position of the current slice in the three grids, by counters instead of divisions.
#[derive(Debug, Clone, Copy, Default)]
struct Grid {
    /// Samples since the start of the interval.
    in_n: u64,
    /// The envelope step `j` of the interval and the samples since its start.
    j: usize,
    in_d: u64,
    /// Samples since the start of the level step.
    in_m: u64,
}

/// What ends at the end of a slice.
#[derive(Debug, Clone, Copy, Default)]
struct Ends {
    /// The envelope step of this index.
    step: Option<usize>,
    level: bool,
    interval: bool,
}

impl Grid {
    /// The length of the slice from here: to the next boundary of a grid, at most
    /// [`IQ_MOMENTS_MAX_LEN`] samples.
    fn len(&self, d: &Derived) -> u64 {
        let mut len = IQ_MOMENTS_MAX_LEN as u64;
        if d.n > 0 {
            len = len.min(d.n - self.in_n);
            if self.j < d.k {
                len = len.min(d.d - self.in_d);
            }
        }
        if d.m > 0 {
            len = len.min(d.m - self.in_m);
        }
        len
    }

    /// Moves on by a slice of `len` samples; returns what ends with it.
    fn advance(&mut self, d: &Derived, len: u64) -> Ends {
        let mut e = Ends::default();
        if d.n > 0 {
            if self.j < d.k {
                self.in_d += len;
                if self.in_d == d.d {
                    e.step = Some(self.j);
                    self.j += 1;
                    self.in_d = 0;
                }
            }
            self.in_n += len;
            if self.in_n == d.n {
                e.interval = true;
                *self = Grid {
                    in_m: self.in_m,
                    ..Grid::default()
                };
            }
        }
        if d.m > 0 {
            self.in_m += len;
            if self.in_m == d.m {
                e.level = true;
                self.in_m = 0;
            }
        }
        e
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

/// The shift and scale of the moments of an interval.
#[derive(Debug, Clone, Copy)]
struct Centre {
    shift: f32,
    scale: f32,
    /// `false` until the first slice of an interval without the mean of the one before.
    known: bool,
}

impl Centre {
    const NONE: Centre = Centre {
        shift: 0.0,
        scale: 1.0,
        known: false,
    };

    /// The shift of a mean power `mu`, `None` when `mu` is not finite or below `1e-30`.
    fn of(mu: f64) -> Option<Centre> {
        let shift = mu as f32;
        (mu.is_finite() && mu >= SHIFT_FLOOR && shift.is_finite() && shift > 0.0).then_some(
            Centre {
                shift,
                scale: 1.0 / shift,
                known: true,
            },
        )
    }
}

/// The kind `signal_stats` on `C32` or `CQ15` samples: the level, power and shape records of
/// `docs/blocks/signal_stats.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, SignalStatsBlock, SignalStatsConfig};
/// use sdrk_kernels::{C32, Rate};
/// use sdrk_proto::Packet;
/// let cfg = SignalStatsConfig { interval_s: 0.01, level_rate_hz: 1000.0, ..SignalStatsConfig::default() };
/// let rate = Rate::hz(1_000_000)?;
/// let mut mem = vec![0u8; SignalStatsBlock::<C32, ArenaStorage<'_>>::storage_bytes(&cfg, rate)? + 16];
/// let mut arena = ArenaStorage::new(&mut mem);
/// let mut stats = SignalStatsBlock::<C32, _>::new(&cfg, rate, &mut arena)?;
/// let x = vec![C32::new(0.5, 0.0); 10_000];
/// let mut out = vec![Packet::default(); 16];
/// let p = stats.process(&x, &mut out)?;
/// // Ten level records, then the power and shape records of the interval.
/// assert_eq!((p.consumed, p.produced), (10_000, 12));
/// assert!(out[10].data().starts_with(b"{\"type\":\"power\",\"n\":10000,\"mean_dbfs\":-6.0,"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SignalStatsBlock<T: SignalStatsSample, S: Storage> {
    config: SignalStatsConfig,
    d: Derived,
    /// The first sample of the current slice and its end, since construction or `reset`, and
    /// its place in the grids.
    start: u64,
    end: u64,
    grid: Grid,
    /// The samples of the current slice that earlier calls gave; the clipped samples of its
    /// first `counted` samples at the clip levels of their calls, the clip level of the
    /// samples after them.
    carry: S::Buf<T>,
    carry_len: usize,
    carry_clip: u64,
    counted: usize,
    carry_level: f64,
    shift: Centre,
    interval: Acc,
    level: Acc,
    /// The power of the current envelope step.
    step: f64,
    /// The envelope series of the interval.
    env: S::Buf<f32>,
    queue: [Option<Rec>; QUEUE],
    last_level: Option<SignalLevelFigures>,
    last_interval: Option<(SignalPowerFigures, SignalShapeFigures)>,
}

impl<T: SignalStatsSample, S: Storage> core::fmt::Debug for SignalStatsBlock<T, S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SignalStatsBlock")
            .field("config", &self.config)
            .field("position", &self.start)
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("signal_stats"))
}

impl<T: SignalStatsSample, S: Storage> SignalStatsBlock<T, S>
where
    Sdrk: IqMoments<T> + DotReal<f32>,
{
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`SignalStatsConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &SignalStatsConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        let d = Derived::new(config, rate_in)?;
        Ok(Self {
            config: *config,
            d,
            start: 0,
            end: Grid::default().len(&d),
            grid: Grid::default(),
            carry: storage.alloc::<T>(d.longest)?,
            carry_len: 0,
            carry_clip: 0,
            counted: 0,
            carry_level: config.clip_level,
            shift: Centre::NONE,
            interval: Acc::EMPTY,
            level: Acc::EMPTY,
            step: 0.0,
            env: storage.alloc::<f32>(d.k)?,
            queue: [None; QUEUE],
            last_level: None,
            last_interval: None,
        })
    }

    /// Bytes of storage that [`SignalStatsBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`SignalStatsConfig::validate`].
    pub fn storage_bytes(config: &SignalStatsConfig, rate_in: Rate) -> Result<usize> {
        let d = Derived::new(config, rate_in)?;
        let mut plan = Plan::default();
        plan.add::<T>(d.longest)?;
        plan.add::<f32>(d.k)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound of the packets per input
    /// sample, `2 / N + 1 / M`.
    ///
    /// # Errors
    /// See [`SignalStatsConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &SignalStatsConfig, rate_in: Rate) -> Result<Rate> {
        let d = Derived::new(config, rate_in)?;
        Ok(rate_in.scale(d.bound())?)
    }
}

impl<T: SignalStatsSample, S: Storage> SignalStatsBlock<T, S> {
    /// The configuration of the block.
    pub fn config(&self) -> &SignalStatsConfig {
        &self.config
    }

    /// The samples of an interval `N`, of a level record `M` (0 where off), of an envelope
    /// step `D` and the points of the envelope series `K'`.
    pub fn grid(&self) -> (u64, u64, u64, usize) {
        (self.d.n, self.d.m, self.d.d, self.d.k)
    }

    /// The figures of the last level record, unrounded.
    pub fn last_level(&self) -> Option<&SignalLevelFigures> {
        self.last_level.as_ref()
    }

    /// The figures of the last interval, unrounded.
    pub fn last_interval(&self) -> Option<&(SignalPowerFigures, SignalShapeFigures)> {
        self.last_interval.as_ref()
    }

    fn pending(&self) -> bool {
        self.queue.iter().any(Option::is_some)
    }

    fn push(&mut self, rec: Rec) {
        if let Some(q) = self.queue.iter_mut().find(|q| q.is_none()) {
            *q = Some(rec);
        }
    }

    /// Writes the pending records into `out` in order; returns the number written.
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
            // Cannot fail: the longest record is 205 bytes (tested).
            let (index, fits) = match rec {
                Rec::Level(r) => (r.index, r.write(&mut j).is_ok()),
                Rec::Power(r) => (r.index, r.write(&mut j).is_ok()),
                Rec::Shape(r) => (r.index, r.write(&mut j).is_ok()),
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

impl<T: SignalStatsSample, S: Storage> SignalStatsBlock<T, S>
where
    Sdrk: IqMoments<T> + DotReal<f32>,
{
    fn params(&self, shift: f32, scale: f32) -> IqMomentsParams<T> {
        IqMomentsParams {
            shift,
            scale,
            clip: T::clip(self.config.clip_level),
        }
    }

    /// The kernel on the whole slice `x`: its figures, its power and the shift of the
    /// interval after it (the first slice of an interval without a shift runs twice).
    fn moments(&self, x: &[T]) -> Result<(Slice, f64, Centre)> {
        let mut sh = if self.d.n == 0 {
            Centre::NONE
        } else {
            self.shift
        };
        let mut s = T::figures(&Sdrk.iq_moments(x, &self.params(sh.shift, sh.scale))?);
        if self.d.n > 0 && !sh.known {
            let c = s.d[0] / x.len() as f64;
            if let Some(next) = Centre::of(c) {
                s = T::figures(&Sdrk.iq_moments(x, &self.params(next.shift, next.scale))?);
                sh = next;
            }
            sh.known = true;
        }
        let p = f64::from(sh.shift) * x.len() as f64 + s.d[0] / f64::from(sh.scale);
        Ok((s, p, sh))
    }

    /// Adds the part `x` of the current slice of `want` samples to the carried samples: the
    /// figures of the slice once it is whole, else `None`.
    ///
    /// The clipped samples of a part are counted at the clip level of its call (B-signal_stats-2)
    /// without a pass of their own while the level stays: the slice, run whole at that level,
    /// counts them. Only where the level changed are the uncounted samples before the change
    /// counted at their level.
    #[inline(never)]
    fn carried(&mut self, x: &[T], want: usize) -> Result<Option<(Slice, f64, Centre)>> {
        let have = self.carry_len;
        if have == 0 {
            self.carry_level = self.config.clip_level;
        } else if self.carry_level != self.config.clip_level {
            let before = self
                .carry
                .as_ref()
                .get(self.counted..have)
                .ok_or_else(internal)?;
            self.carry_clip += Self::clipped(before, self.carry_level)?;
            self.counted = have;
            self.carry_level = self.config.clip_level;
        }
        let dst = self
            .carry
            .as_mut()
            .get_mut(have..have + x.len())
            .ok_or_else(internal)?;
        dst.copy_from_slice(x);
        self.carry_len += x.len();
        if self.carry_len < want {
            return Ok(None);
        }
        let whole = self.carry.as_ref().get(..want).ok_or_else(internal)?;
        let (mut s, p, sh) = self.moments(whole)?;
        if self.counted > 0 {
            let rest = self
                .carry
                .as_ref()
                .get(self.counted..want)
                .ok_or_else(internal)?;
            s.clip = self.carry_clip + Self::clipped(rest, self.carry_level)?;
        }
        self.carry_len = 0;
        self.carry_clip = 0;
        self.counted = 0;
        Ok(Some((s, p, sh)))
    }

    /// The clipped samples of `x` at the clip level `level`.
    fn clipped(x: &[T], level: f64) -> Result<u64> {
        let p = IqMomentsParams {
            shift: 0.0,
            scale: 1.0,
            clip: T::clip(level),
        };
        Ok(u64::from(Sdrk.iq_moments(x, &p)?.clip))
    }

    /// Adds the figures of the slice `start .. end` and writes the records that end at `end`.
    fn add_slice(&mut self, len: usize, s: &Slice, p: f64, sh: Centre) {
        let end = self.end;
        let inside = self.grid.j < self.d.k;
        let ends = self.grid.advance(&self.d, len as u64);
        if self.d.n > 0 {
            self.shift = sh;
            self.interval.add(len, s, p);
            if inside {
                self.step += p;
            }
            if let Some(j) = ends.step {
                if let Some(e) = self.env.as_mut().get_mut(j) {
                    *e = (self.step / self.d.d as f64) as f32;
                }
                self.step = 0.0;
            }
        }
        if ends.level {
            self.level.add(len, s, p);
            let a = self.level;
            let ok = a.bad == 0;
            let r = SignalLevelFigures {
                index: end - self.d.m,
                n: a.n,
                peak_dbfs: dbfs(a.max_abs * a.max_abs).filter(|_| ok),
                mean_dbfs: dbfs(a.p / a.n as f64).filter(|_| ok),
                clip: a.clip,
                bad: a.bad,
            };
            self.last_level = Some(r);
            self.push(Rec::Level(r));
            self.level = Acc::EMPTY;
        } else if self.d.m > 0 {
            self.level.add(len, s, p);
        }
        if ends.interval {
            let (power, shape, mu) = self.interval_figures(end - self.d.n);
            self.last_interval = Some((power, shape));
            self.push(Rec::Power(power));
            self.push(Rec::Shape(shape));
            self.interval = Acc::EMPTY;
            self.step = 0.0;
            self.shift = Centre::of(mu).unwrap_or(Centre::NONE);
        }
        self.start = end;
        self.end = end + self.grid.len(&self.d);
    }

    /// The figures of the interval that starts at `index`, and its mean power.
    fn interval_figures(&mut self, index: u64) -> (SignalPowerFigures, SignalShapeFigures, f64) {
        let a = self.interval;
        let n = a.n as f64;
        let (shift, s) = (f64::from(self.shift.shift), f64::from(self.shift.scale));
        let [m1, m2, m3, m4] = a.d.map(|v| v / n);
        let mu = shift + m1 / s;
        let mu2 = m2 - m1 * m1;
        let mu4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1 * m1 * m1 * m1;
        let sigma = libm::sqrt(mu2.max(0.0)) / s;
        let ok = a.bad == 0;
        let level = ok && mu >= POWER_FLOOR;
        let ratio = |v: f64| if level { dbfs(v) } else { None };
        let power = SignalPowerFigures {
            index,
            n: a.n,
            mean_dbfs: dbfs(mu).filter(|_| ok),
            std_dbfs: dbfs(sigma).filter(|_| ok),
            min_dbfs: dbfs(a.min_p).filter(|_| ok),
            max_dbfs: dbfs(a.max_p).filter(|_| ok),
            peak_dbfs: dbfs(a.max_abs * a.max_abs).filter(|_| ok),
            papr_db: ratio(a.max_p / mu),
            clip: a.clip,
            bad: a.bad,
        };
        let (dc_i, dc_q) = (a.sums[0] / n, a.sums[1] / n);
        let sums_finite = a.d.iter().all(|v| v.is_finite());
        let cv = (level && sums_finite)
            .then_some(sigma / mu)
            .and_then(finite);
        let kurt = cv
            .filter(|&c| c >= 1e-3)
            .map(|_| mu4 / (mu2 * mu2))
            .and_then(finite);
        let (iq_amp_db, iq_phase_deg) = if ok {
            iq_imbalance(&a, dc_i, dc_q)
        } else {
            (None, None)
        };
        let duty = if level { self.duty() } else { None };
        let (period_s, period_rho) = if ok { self.period() } else { (None, None) };
        let shape = SignalShapeFigures {
            index,
            dc_i: finite(dc_i).filter(|_| ok),
            dc_q: finite(dc_q).filter(|_| ok),
            dc_db: ratio((dc_i * dc_i + dc_q * dc_q) / mu),
            cv,
            kurt,
            iq_amp_db,
            iq_phase_deg,
            duty,
            period_s,
            period_rho,
        };
        (power, shape, mu)
    }

    /// The share of the envelope points at most `duty_db` below the largest.
    fn duty(&self) -> Option<f64> {
        let e = self.env.as_ref().get(..self.d.k)?;
        let max = e.iter().fold(
            0.0f64,
            |m, &v| if f64::from(v) > m { f64::from(v) } else { m },
        );
        let on = max * libm::pow(10.0, -self.config.duty_db / 10.0);
        let count = e.iter().filter(|&&v| f64::from(v) >= on).count();
        finite(count as f64 / self.d.k as f64)
    }

    /// The period of the envelope series and its correlation; centres the series in place.
    fn period(&mut self) -> (Option<f64>, Option<f64>) {
        let k = self.d.k;
        let Some(e) = self.env.as_mut().get_mut(..k) else {
            return (None, None);
        };
        if k < 16 {
            return (None, None);
        }
        let kf = k as f64;
        let mean = e.iter().map(|&v| f64::from(v)).sum::<f64>() / kf;
        for v in e.iter_mut() {
            *v = (f64::from(*v) - mean) as f32;
        }
        let u: &[f32] = e;
        let r = |m: usize| -> f64 {
            match (u.get(..k - m), u.get(m..k)) {
                (Some(a), Some(b)) => Sdrk.dot_real(a, b).map_or(f64::NAN, f64::from),
                _ => f64::NAN,
            }
        };
        let r0 = r(0);
        if r0.is_nan() || r0 <= 1e-12 * kf * mean * mean {
            return (None, None);
        }
        let rho = |m: usize| r(m) * kf / (r0 * (k - m) as f64);
        let half = k / 2;
        let Some(m0) = (1..=half).find(|&m| rho(m) < 0.0) else {
            return (None, None);
        };
        let rho_max = (m0..=half).map(rho).fold(f64::NEG_INFINITY, f64::max);
        let (mut before, mut here) = (rho(m0 - 1), rho(m0));
        for m in m0..=half {
            let after = rho(m + 1);
            if here >= before && here > after && here >= 0.9 * rho_max {
                if here.is_nan() || here < 0.5 {
                    return (None, None);
                }
                let den = before - 2.0 * here + after;
                let delta = if den == 0.0 {
                    0.0
                } else {
                    ((before - after) / (2.0 * den)).clamp(-0.5, 0.5)
                };
                let period = (m as f64 + delta) * self.d.d as f64 / self.d.fs;
                return (finite(period), finite(here));
            }
            (before, here) = (here, after);
        }
        (None, None)
    }
}

/// The IQ imbalance of the model `I = Re(s)`, `Q = g (Im(s) cos phi + Re(s) sin phi)`:
/// `20 log10 g` and `phi` in degrees, valid for at least 1024 samples, `a > 0`, `b > 0` and an
/// improperness below 0.5.
fn iq_imbalance(acc: &Acc, dc_i: f64, dc_q: f64) -> (Option<f64>, Option<f64>) {
    let n = acc.n as f64;
    let a = acc.sums[2] / n - dc_i * dc_i;
    let b = acc.sums[3] / n - dc_q * dc_q;
    let c = acc.sums[4] / n - dc_i * dc_q;
    let kappa = libm::sqrt((a - b) * (a - b) + 4.0 * c * c) / (a + b);
    if !(acc.n >= 1024 && a > 0.0 && b > 0.0 && kappa < 0.5) {
        return (None, None);
    }
    let amp = 10.0 * libm::log10(b / a);
    let phase =
        libm::asin((c / libm::sqrt(a * b)).clamp(-1.0, 1.0)) * 180.0 / core::f64::consts::PI;
    (finite(amp), finite(phase))
}

impl<T: SignalStatsSample, S: Storage> Block for SignalStatsBlock<T, S>
where
    Sdrk: IqMoments<T> + DotReal<f32>,
{
    type In = T;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[T], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        if self.pending() {
            return Ok(Progress {
                consumed: 0,
                produced,
            });
        }
        let mut consumed = 0usize;
        while consumed < input.len() {
            let want = usize::try_from(self.end - self.start).map_err(|_| internal())?;
            let have = self.carry_len;
            let take = (want - have).min(input.len() - consumed);
            let x = input.get(consumed..consumed + take).ok_or_else(internal)?;
            consumed += take;
            let (s, p, sh) = if have == 0 && take == want {
                self.moments(x)?
            } else {
                match self.carried(x, want)? {
                    Some(r) => r,
                    None => break,
                }
            };
            self.add_slice(want, &s, p, sh);
            if self.pending() {
                produced += self.flush(output.get_mut(produced..).unwrap_or_default())?;
                if self.pending() {
                    return Ok(Progress { consumed, produced });
                }
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        let r = self.d.bound();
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
        self.start = 0;
        self.grid = Grid::default();
        self.end = self.grid.len(&self.d);
        self.carry_len = 0;
        self.carry_clip = 0;
        self.counted = 0;
        self.shift = Centre::NONE;
        self.interval = Acc::EMPTY;
        self.level = Acc::EMPTY;
        self.step = 0.0;
        self.env.as_mut().fill(0.0);
        self.queue = [None; QUEUE];
        self.last_level = None;
        self.last_interval = None;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        self.config.put(name, value)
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
        let worst = -1.2345e-30;
        let level = SignalLevelFigures {
            index: 0,
            n: 1 << 40,
            peak_dbfs: Some(-999.9),
            mean_dbfs: Some(-999.9),
            clip: 1 << 40,
            bad: 1 << 40,
        };
        let power = SignalPowerFigures {
            index: 0,
            n: 1 << 40,
            mean_dbfs: Some(-999.9),
            std_dbfs: Some(-999.9),
            min_dbfs: Some(-999.9),
            max_dbfs: Some(-999.9),
            peak_dbfs: Some(-999.9),
            papr_db: Some(-999.9),
            clip: 1 << 40,
            bad: 1 << 40,
        };
        let shape = SignalShapeFigures {
            index: 0,
            dc_i: Some(worst),
            dc_q: Some(worst),
            dc_db: Some(-999.9),
            cv: Some(worst),
            kurt: Some(worst),
            iq_amp_db: Some(-999.99),
            iq_phase_deg: Some(-90.0),
            duty: Some(1.0),
            period_s: Some(worst),
            period_rho: Some(-1.0),
        };
        let parses = |j: &JsonBuf| {
            let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
            assert!(v.is_object());
        };
        let mut j = JsonBuf::new();
        level.write(&mut j).unwrap();
        assert_eq!(j.as_bytes().len(), 113);
        parses(&j);
        let mut j = JsonBuf::new();
        power.write(&mut j).unwrap();
        assert_eq!(j.as_bytes().len(), 184);
        parses(&j);
        let mut j = JsonBuf::new();
        shape.write(&mut j).unwrap();
        parses(&j);
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"shape\",\"dc_i\":-1.2345e-30,\"dc_q\":-1.2345e-30,\"dc_db\":-999.9,\
              \"cv\":-1.2345e-30,\"kurt\":-1.2345e-30,\"iq_amp_db\":-999.99,\
              \"iq_phase_deg\":-90.00,\"duty\":1.0000,\"period_s\":-1.2345e-30,\
              \"period_rho\":-1.0000}"
        );
        assert_eq!(j.as_bytes().len(), 205);
    }

    #[test]
    fn invalid_figures_are_null() {
        let level = SignalLevelFigures {
            index: 7,
            n: 40_000,
            peak_dbfs: None,
            mean_dbfs: Some(-18.34),
            clip: 0,
            bad: 2,
        };
        let mut j = JsonBuf::new();
        level.write(&mut j).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"level\",\"n\":40000,\"peak_dbfs\":null,\"mean_dbfs\":-18.3,\"clip\":0,\"bad\":2}"
        );
    }

    #[test]
    fn the_cuts_follow_the_grids() {
        let c = SignalStatsConfig {
            interval_s: 0.002,
            level_rate_hz: 700.0,
            period_points: 64,
            ..SignalStatsConfig::default()
        };
        let d = Derived::new(&c, Rate::hz(1_000_000).unwrap()).unwrap();
        // N 2000, M 1429, D 32, K' 62 (the steps end at 1984).
        assert_eq!((d.n, d.m, d.d, d.k, d.longest), (2000, 1429, 32, 62, 32));
        assert_eq!(d.cut(0), 32);
        assert_eq!(d.cut(1400), 1408);
        assert_eq!(d.cut(1408), 1429);
        assert_eq!(d.cut(1429), 1440);
        assert_eq!(d.cut(1984), 2000);
        assert_eq!(d.cut(2000), 2032);
        assert_eq!(d.bound(), Ratio::new(2 * 1429 + 2000, 2000 * 1429).unwrap());
        // The counters of `Grid` give the cuts of the divisions.
        for c in [
            c,
            SignalStatsConfig {
                interval_s: 0.0,
                ..c
            },
            SignalStatsConfig {
                level_rate_hz: 0.0,
                period_points: 4096,
                interval_s: 0.01,
                ..c
            },
        ] {
            let d = Derived::new(&c, Rate::hz(1_000_000).unwrap()).unwrap();
            let mut g = Grid::default();
            let mut at = 0u64;
            while at < 100_000 {
                let len = g.len(&d);
                assert_eq!(at + len, d.cut(at), "{c:?} at {at}");
                g.advance(&d, len);
                at += len;
            }
        }
    }
}
