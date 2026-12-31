//! `interval_stats`: the classes of the pulse widths and gaps of the pulse trains of
//! `burst_detect` (`output` `pulses`) and `band_pulse_detect`, the unit of the train from the
//! greatest common divisor of the classes and a hint of the line code, as JSON records.
//!
//! The fragments of a train are joined first (`Assembler::with_header`); per train the pulses
//! and the gaps are two sets, each sorted and scanned once into classes. Everything runs per
//! train, at its last fragment.

use core::fmt::Write as _;

use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::packet::Assembler;
use sdrk_proto::pulses::{self, HEADER_BYTES, PAIR_BYTES, PulseTrain};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::noise_floor::check_f64;
use super::record::{hz, num};
use super::{check_count, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// The most classes kept per set.
pub const INTERVAL_STATS_MAX_CLASSES: usize = 8;
/// Largest `max_pairs`.
pub const INTERVAL_STATS_MAX_PAIRS: usize = 65_536;

/// The records of a train: the summary and at most 8 classes per set.
const RECORDS: usize = 1 + 2 * INTERVAL_STATS_MAX_CLASSES;
/// The candidates `T = c0 / j` of the unit, `j = 1 … 8`.
const MAX_DIVISOR: u32 = 8;
/// The largest multiple of the unit a class may be.
const MAX_UNITS: f64 = 32.0;
/// A class counts for the coding from this share of the widths of its set.
const CODING_SHARE: f64 = 0.1;
/// The share of the pairs whose sums lie in one class for `pwm` with two gap classes.
const PWM_SUM_SHARE: f64 = 0.9;
/// The fewest classed widths of a valid unit, and the fewest pairs of a valid coding.
const MIN_WIDTHS: u64 = 4;

/// Description of the `interval_stats` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "interval_stats",
    summary: "Classes of the pulse widths and gaps of pulse trains with their unit (greatest common divisor) and line code.",
    details: "Reads the pulse trains of sdrk_proto::pulses (burst_detect with output pulses, \
        band_pulse_detect), joins their fragments and analyses the first max_pairs pairs of a \
        train; a packet that is no pulse train is counted in the reading ignored, a train \
        that lost a fragment in dropped. The widths are in us (samples 1e6 / rate_hz of the \
        train); the pulses and the gaps (without the last gap) are two sets. Each set is \
        sorted and scanned once: a width joins the current class when it is at most (1 + \
        tolerance) times the class mean, otherwise it starts a class. Classes of fewer than \
        min_count widths are unclassed; of the rest the 8 largest (equal counts: the smaller \
        mean) stay, numbered k by ascending mean. The unit: for j = 1 to 8 the candidate T = \
        c0 / j (c0 the smallest class mean), the multiples k = max(1, round(c / T)) of every \
        class (none above 32), T fitted by least squares twice; the first j for which every \
        class lies within unit_tolerance T of k T. The coding over the classes of at least \
        10 % of their set: pwm (2 pulse classes and 1 gap class, or 2 and the sums pulse plus \
        gap of 90 % of the pairs in one class), ppm (1 pulse class and 2 or more gap \
        classes), manchester (a unit and every class 1 or 2 units), constant (1 and 1), else \
        other. Per train a summary {type intervals, pairs, pulse_classes, gap_classes, \
        unclassed, unit_us, rate_hz (1e6 / unit_us), residual (the RMS of the class means \
        from their multiples, in units), coding}, flagged TRUNCATED when the train was cut \
        (by max_pairs or by its producer), then the pulse classes and the gap classes {type \
        class, of (pulse or gap), k, width_us (the mean), spread_us (the population standard \
        deviation), count, units}, all with the index of the train. unit_us, rate_hz and \
        residual are null without a unit or below 4 classed widths, coding below 4 pairs, \
        units without a unit; a train of fewer than 2 pairs has no classes. us to 0.001, \
        rate_hz to 1e-5 of the rate of the train, residual to 0.0001. Storage: 16 + 16 \
        max_pairs bytes.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Packets],
        description: "Pulse trains of sdrk_proto::pulses (a train longer than 30 pairs is \
            several packets, the first ones with the continued flag).",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "Interval and class records as JSON text packets.",
    }],
    params: &[
        ParamDesc {
            name: "tolerance",
            unit: Unit::Ratio,
            kind: ParamKind::F64 {
                min: 0.02,
                max: 0.5,
                default: Some(0.2),
            },
            typical: "0.2",
            mutability: Mutability::Runtime,
            description: "A width joins a class within this share of the class mean, 0.02 to \
                0.5.",
        },
        ParamDesc {
            name: "unit_tolerance",
            unit: Unit::Ratio,
            kind: ParamKind::F64 {
                min: 0.02,
                max: 0.4,
                default: Some(0.15),
            },
            typical: "0.15",
            mutability: Mutability::Runtime,
            description: "A class fits the unit within this share of the unit, 0.02 to 0.4.",
        },
        ParamDesc {
            name: "min_count",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: 1000,
                default: Some(2),
            },
            typical: "2",
            mutability: Mutability::Runtime,
            description: "A class needs this many widths, 1 to 1000; the rest is unclassed.",
        },
        ParamDesc {
            name: "max_pairs",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 2,
                max: INTERVAL_STATS_MAX_PAIRS as i64,
                default: Some(1200),
            },
            typical: "1200",
            mutability: Mutability::Build,
            description: "The most pairs of a train, 2 to 65536; a longer one is analysed over \
                its first max_pairs pairs and its summary is flagged TRUNCATED.",
        },
    ],
    required: &[],
};

/// Configuration of [`IntervalStatsBlock`].
///
/// ```
/// use sdrk_blocks::{IntervalStatsConfig, ParamValue};
/// let mut cfg = IntervalStatsConfig::default();
/// assert_eq!((cfg.tolerance, cfg.min_count, cfg.max_pairs), (0.2, 2, 1200));
/// cfg.set("tolerance", ParamValue::F64(0.1))?;
/// assert!(cfg.set("tolerance", ParamValue::F64(0.6)).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntervalStatsConfig {
    /// A width joins a class within this share of the class mean, 0.02 to 0.5 (runtime).
    pub tolerance: f64,
    /// A class fits the unit within this share of the unit, 0.02 to 0.4 (runtime).
    pub unit_tolerance: f64,
    /// The fewest widths of a class, 1 to 1000 (runtime).
    pub min_count: usize,
    /// The most pairs of a train, 2 to 65536.
    pub max_pairs: usize,
}

impl Default for IntervalStatsConfig {
    fn default() -> Self {
        Self {
            tolerance: 0.2,
            unit_tolerance: 0.15,
            min_count: 2,
            max_pairs: 1200,
        }
    }
}

impl IntervalStatsConfig {
    /// Checks the ranges.
    ///
    /// # Errors
    /// `OutOfRange` for a parameter outside its range.
    pub fn validate(&self) -> Result<()> {
        check_f64("tolerance", self.tolerance, 0.02, 0.5)?;
        check_f64("unit_tolerance", self.unit_tolerance, 0.02, 0.4)?;
        check_count("min_count", self.min_count, 1, 1000)?;
        check_count("max_pairs", self.max_pairs, 2, INTERVAL_STATS_MAX_PAIRS)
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
            "tolerance" => self.tolerance = value.as_f64()?,
            "unit_tolerance" => self.unit_tolerance = value.as_f64()?,
            "min_count" => self.min_count = value.as_usize()?,
            "max_pairs" => self.max_pairs = value.as_usize()?,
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
            "tolerance" => Ok(ParamValue::F64(self.tolerance)),
            "unit_tolerance" => Ok(ParamValue::F64(self.unit_tolerance)),
            "min_count" => count(self.min_count),
            "max_pairs" => count(self.max_pairs),
            _ => unknown(),
        }
    }
}

/// The line code a train hints at (named by the line code, R128).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IntervalCoding {
    /// Two pulse widths.
    Pwm,
    /// One pulse width, two or more gaps.
    Ppm,
    /// Every class one or two units.
    Manchester,
    /// One pulse width and one gap.
    Constant,
    /// None of these.
    Other,
}

impl IntervalCoding {
    /// The name in the record.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pwm => "pwm",
            Self::Ppm => "ppm",
            Self::Manchester => "manchester",
            Self::Constant => "constant",
            Self::Other => "other",
        }
    }
}

/// The set of a class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum IntervalSet {
    /// The pulse widths.
    #[default]
    Pulse,
    /// The gaps.
    Gap,
}

impl IntervalSet {
    /// The name in the record.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pulse => "pulse",
            Self::Gap => "gap",
        }
    }
}

/// The figures of an `intervals` record, unrounded; `None` for a figure that is not valid or
/// not finite (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntervalFigures {
    /// The index of the train (the packet index).
    pub index: u64,
    /// Whether the train was cut, by `max_pairs` or by its producer (flag `TRUNCATED`).
    pub truncated: bool,
    /// The sample rate of the widths, from the header of the train.
    pub train_rate_hz: u32,
    /// The pairs analysed.
    pub pairs: u64,
    /// The pulse classes kept.
    pub pulse_classes: usize,
    /// The gap classes kept.
    pub gap_classes: usize,
    /// The widths in no kept class.
    pub unclassed: u64,
    /// The unit in µs.
    pub unit_us: Option<f64>,
    /// `1e6 / unit_us`, in Hz.
    pub rate_hz: Option<f64>,
    /// The RMS of the class means from their multiples of the unit, in units.
    pub residual: Option<f64>,
    /// The hint of the line code.
    pub coding: Option<IntervalCoding>,
}

/// The figures of a `class` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct IntervalClassFigures {
    /// The index of the train (the packet index).
    pub index: u64,
    /// Its set.
    pub of: IntervalSet,
    /// Its number in the set, by ascending mean.
    pub k: usize,
    /// The mean width in µs.
    pub width_us: Option<f64>,
    /// The population standard deviation in µs.
    pub spread_us: Option<f64>,
    /// Its widths.
    pub count: u64,
    /// Its multiple of the unit (`None` without a unit).
    pub units: Option<u32>,
}

fn nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// The decimals of `rate_hz` for a train of rate `r`: `max(0, ceil(log10(1e5 / r)))`.
fn hz_decimals(r: u32) -> usize {
    libm::ceil(libm::log10(1e5 / f64::from(r.max(1)))).max(0.0) as usize
}

impl IntervalFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(
            j,
            "{{\"type\":\"intervals\",\"pairs\":{},\"pulse_classes\":{},\"gap_classes\":{},\
             \"unclassed\":{},",
            self.pairs, self.pulse_classes, self.gap_classes, self.unclassed
        )?;
        num(j, "unit_us", nan(self.unit_us), 3)?;
        j.write_char(',')?;
        hz(
            j,
            "rate_hz",
            nan(self.rate_hz),
            hz_decimals(self.train_rate_hz),
        )?;
        j.write_char(',')?;
        num(j, "residual", nan(self.residual), 4)?;
        match self.coding {
            Some(c) => write!(j, ",\"coding\":\"{}\"}}", c.as_str()),
            None => j.write_str(",\"coding\":null}"),
        }
    }
}

impl IntervalClassFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(
            j,
            "{{\"type\":\"class\",\"of\":\"{}\",\"k\":{},",
            self.of.as_str(),
            self.k
        )?;
        num(j, "width_us", nan(self.width_us), 3)?;
        j.write_char(',')?;
        num(j, "spread_us", nan(self.spread_us), 3)?;
        write!(j, ",\"count\":{},\"units\":", self.count)?;
        match self.units {
            Some(u) => write!(j, "{u}}}"),
            None => j.write_str("null}"),
        }
    }
}

/// A class: its count, mean and population standard deviation in µs.
#[derive(Debug, Clone, Copy, Default)]
struct Class {
    n: u64,
    mean: f64,
    spread: f64,
}

/// A class while the scan builds it, in samples and exact (B-interval_stats-1): the count, the
/// sum and the sum of the squares of its widths.
#[derive(Debug, Clone, Copy, Default)]
struct Acc {
    n: u64,
    sum: u64,
    squares: u128,
}

impl Acc {
    fn add(&mut self, w: u32) {
        let w = u64::from(w);
        self.n += 1;
        self.sum += w;
        self.squares += u128::from(w * w);
    }

    /// Whether `w` joins the class: `w <= (1 + tol) mean`, as `w n <= (1 + tol) sum` (`w n`
    /// and the sum exact in `f64`), without a division per width.
    fn takes(&self, w: u32, tol: f64) -> bool {
        self.n > 0 && f64::from(w) * self.n as f64 <= (1.0 + tol) * self.sum as f64
    }

    /// The class in µs, `us` µs per sample: the variance `(n squares - sum^2) / n^2` from its
    /// exact numerator.
    fn class(&self, us: f64) -> Class {
        let n = self.n.max(1);
        let num = u128::from(n) * self.squares - u128::from(self.sum) * u128::from(self.sum);
        Class {
            n: self.n,
            mean: self.sum as f64 / n as f64 * us,
            spread: libm::sqrt(num as f64) / n as f64 * us,
        }
    }
}

/// The classes of one set.
#[derive(Debug, Clone, Copy, Default)]
struct Classes {
    kept: [Class; INTERVAL_STATS_MAX_CLASSES],
    len: usize,
    unclassed: u64,
}

impl Classes {
    /// Ends the class `c` of the scan: unclassed below `min_count`, else among the 8 largest
    /// (equal counts: the smaller mean, which the scan gives first).
    fn end(&mut self, c: Class, min_count: u64) {
        if c.n < min_count {
            self.unclassed += c.n;
            return;
        }
        let at = self
            .kept
            .iter()
            .take(self.len)
            .position(|q| c.n > q.n)
            .unwrap_or(self.len);
        if at >= INTERVAL_STATS_MAX_CLASSES {
            self.unclassed += c.n;
            return;
        }
        if self.len == INTERVAL_STATS_MAX_CLASSES {
            if let Some(last) = self.kept.last() {
                self.unclassed += last.n;
            }
        } else {
            self.len += 1;
        }
        if let Some(tail) = self.kept.get_mut(at..self.len) {
            tail.rotate_right(1);
            if let Some(first) = tail.first_mut() {
                *first = c;
            }
        }
    }

    fn kept(&self) -> &[Class] {
        self.kept.get(..self.len).unwrap_or_default()
    }

    /// The classes of at least the share [`CODING_SHARE`] of a set of `size` widths.
    fn significant(&self, size: usize) -> impl Iterator<Item = (usize, &Class)> {
        self.kept()
            .iter()
            .enumerate()
            .filter(move |(_, c)| c.n as f64 >= CODING_SHARE * size as f64)
    }
}

/// Sorts `widths` (samples) and scans them into classes, `us` µs per sample.
fn classify(widths: &mut [u32], us: f64, tol: f64, min_count: u64) -> Classes {
    widths.sort_unstable();
    let mut out = Classes::default();
    let mut cur = Acc::default();
    for &w in widths.iter() {
        if !cur.takes(w, tol) {
            if cur.n > 0 {
                out.end(cur.class(us), min_count);
            }
            cur = Acc::default();
        }
        cur.add(w);
    }
    if cur.n > 0 {
        out.end(cur.class(us), min_count);
    }
    // Numbered by ascending mean.
    let len = out.len;
    if let Some(kept) = out.kept.get_mut(..len) {
        // An insertion sort of at most 8, without the scratch of the library sort.
        for i in 1..kept.len() {
            let mut j = i;
            while j > 0
                && kept
                    .get(j - 1)
                    .zip(kept.get(j))
                    .is_some_and(|(a, b)| a.mean.total_cmp(&b.mean).is_gt())
            {
                kept.swap(j - 1, j);
                j -= 1;
            }
        }
    }
    out
}

/// The unit of the classes `c` (means and counts): `T` and the multiple of every class.
fn unit(c: &[Class], ut: f64) -> Option<(f64, [u32; RECORDS])> {
    let c0 = c.iter().map(|q| q.mean).fold(f64::INFINITY, f64::min);
    if !(c0.is_finite() && c0 > 0.0) {
        return None;
    }
    let multiples = |t: f64, k: &mut [u32; RECORDS]| {
        for (ki, q) in k.iter_mut().zip(c) {
            let m = libm::round(q.mean / t).max(1.0);
            if m > MAX_UNITS {
                return false;
            }
            *ki = m as u32;
        }
        true
    };
    let fit = |k: &[u32; RECORDS]| {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&ki, q) in k.iter().zip(c) {
            let (n, kf) = (q.n as f64, f64::from(ki));
            num += n * kf * q.mean;
            den += n * kf * kf;
        }
        num / den
    };
    for j in 1..=MAX_DIVISOR {
        let mut k = [0u32; RECORDS];
        if !multiples(c0 / f64::from(j), &mut k) {
            continue;
        }
        let t = fit(&k);
        if !multiples(t, &mut k) {
            continue;
        }
        let t = fit(&k);
        if !t.is_finite() {
            continue;
        }
        if k.iter()
            .zip(c)
            .all(|(&ki, q)| libm::fabs(q.mean - f64::from(ki) * t) <= ut * t)
        {
            return Some((t, k));
        }
    }
    None
}

/// The classes of a train, pulses first.
type ClassFigures = [IntervalClassFigures; 2 * INTERVAL_STATS_MAX_CLASSES];

/// Analyses `train` (B-interval_stats-1) into its summary and its classes in `classes` (in
/// place: no copy of them on the stack, R061); `pulses` and `gaps` hold at least its pairs.
#[allow(
    clippy::many_single_char_names,
    reason = "the names of the specification"
)]
fn analyse(
    c: &IntervalStatsConfig,
    train: &PulseTrain<'_>,
    index: u64,
    truncated: bool,
    pulses: &mut [u32],
    gaps: &mut [u32],
    out: &mut ClassFigures,
) -> IntervalFigures {
    let rate = train.header().rate_hz;
    let us = 1e6 / f64::from(rate.max(1));
    let n = train.len();
    let mut summary = IntervalFigures {
        index,
        truncated,
        train_rate_hz: rate,
        pairs: n as u64,
        pulse_classes: 0,
        gap_classes: 0,
        unclassed: (n + n.saturating_sub(1)) as u64,
        unit_us: None,
        rate_hz: None,
        residual: None,
        coding: None,
    };
    if n < 2 {
        return summary;
    }
    let ng = n - 1;
    let (Some(p), Some(g)) = (pulses.get_mut(..n), gaps.get_mut(..ng)) else {
        return summary;
    };
    // The gaps without the last one.
    for (x, pair) in p.iter_mut().zip(train.pairs()) {
        *x = pair.pulse;
    }
    for (x, pair) in g.iter_mut().zip(train.pairs()) {
        *x = pair.gap;
    }
    let min_count = c.min_count as u64;
    let pc = classify(p, us, c.tolerance, min_count);
    let gc = classify(g, us, c.tolerance, min_count);
    let all: [Class; 2 * INTERVAL_STATS_MAX_CLASSES] = {
        let mut a = [Class::default(); 2 * INTERVAL_STATS_MAX_CLASSES];
        for (d, s) in a.iter_mut().zip(pc.kept().iter().chain(gc.kept())) {
            *d = *s;
        }
        a
    };
    let nk = pc.len + gc.len;
    let kept = all.get(..nk).unwrap_or_default();
    let found = unit(kept, c.unit_tolerance);
    summary.pulse_classes = pc.len;
    summary.gap_classes = gc.len;
    summary.unclassed = pc.unclassed + gc.unclassed;
    unit_figures(&mut summary, kept, found.as_ref());
    if n as u64 >= MIN_WIDTHS {
        let units = found.as_ref().map(|(_, k)| k);
        summary.coding = Some(coding(&pc, &gc, units, train, p, c.tolerance));
    }
    class_figures(out, kept, pc.len, found.as_ref().map(|(_, k)| k), index);
    summary
}

/// `unit_us`, `rate_hz` and `residual` of the unit `found` of the classes `kept`, valid from
/// [`MIN_WIDTHS`] classed widths.
fn unit_figures(
    summary: &mut IntervalFigures,
    kept: &[Class],
    found: Option<&(f64, [u32; RECORDS])>,
) {
    let classed: u64 = kept.iter().map(|q| q.n).sum();
    let Some((t, k)) = found.filter(|_| classed >= MIN_WIDTHS) else {
        return;
    };
    let dev: f64 = kept
        .iter()
        .zip(k.iter())
        .map(|(q, &ki)| {
            let e = (q.mean - f64::from(ki) * t) / t;
            q.n as f64 * e * e
        })
        .sum();
    summary.unit_us = finite(*t);
    summary.rate_hz = finite(1e6 / t);
    summary.residual = finite(libm::sqrt(dev / classed as f64));
}

/// The figures of the classes `kept` (the first `pulses` of them pulse classes) into `out`.
fn class_figures(
    out: &mut ClassFigures,
    kept: &[Class],
    pulses: usize,
    units: Option<&[u32; RECORDS]>,
    index: u64,
) {
    for (i, (slot, q)) in out.iter_mut().zip(kept).enumerate() {
        let (of, k) = if i < pulses {
            (IntervalSet::Pulse, i)
        } else {
            (IntervalSet::Gap, i - pulses)
        };
        *slot = IntervalClassFigures {
            index,
            of,
            k,
            width_us: finite(q.mean),
            spread_us: finite(q.spread),
            count: q.n,
            units: units.and_then(|u| u.get(i).copied()),
        };
    }
}

/// The coding of a train of the classes `pc` and `gc` and the multiples `units` of an accepted
/// unit, over the classes of at least a tenth of their set; `buf` holds the pulses.
fn coding(
    pc: &Classes,
    gc: &Classes,
    units: Option<&[u32; RECORDS]>,
    train: &PulseTrain<'_>,
    buf: &mut [u32],
    tol: f64,
) -> IntervalCoding {
    let n = train.len();
    let ng = n.saturating_sub(1);
    let big_p = pc.significant(n).count();
    let big_g = gc.significant(ng).count();
    // Every class of the coding 1 or 2 units, and at least one in each set (not true of none).
    let manchester = big_p >= 1
        && big_g >= 1
        && units.is_some_and(|k| {
            pc.significant(n)
                .map(|(i, _)| i)
                .chain(gc.significant(ng).map(|(i, _)| pc.len + i))
                .all(|i| matches!(k.get(i), Some(1 | 2)))
        });
    if big_p == 2 && (big_g == 1 || (big_g == 2 && sums_in_one_class(train, buf, tol))) {
        IntervalCoding::Pwm
    } else if big_p == 1 && big_g >= 2 {
        IntervalCoding::Ppm
    } else if manchester {
        IntervalCoding::Manchester
    } else if big_p == 1 && big_g == 1 {
        IntervalCoding::Constant
    } else {
        IntervalCoding::Other
    }
}

/// Whether the sums pulse plus gap of at least 90 % of the pairs with a gap lie in one class
/// by `tol` (sorted and scanned as a set, in `buf`).
fn sums_in_one_class(train: &PulseTrain<'_>, buf: &mut [u32], tol: f64) -> bool {
    let m = train.len().saturating_sub(1);
    let Some(sums) = buf.get_mut(..m) else {
        return false;
    };
    for (s, pair) in sums.iter_mut().zip(train.pairs()) {
        *s = pair.pulse.saturating_add(pair.gap);
    }
    sums.sort_unstable();
    let (mut best, mut cur) = (0u64, Acc::default());
    for &w in sums.iter() {
        if !cur.takes(w, tol) {
            cur = Acc::default();
        }
        cur.add(w);
        best = best.max(cur.n);
    }
    m > 0 && best as f64 >= PWM_SUM_SHARE * m as f64
}

/// The classes of the pulse widths and gaps of pulse trains (the kind `interval_stats`):
/// pulse-train [`Packets`] in, JSON records out. Storage: the assembler of `16 + 8 max_pairs`
/// bytes and the two sets of `max_pairs` `u32`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, IntervalStatsBlock, IntervalStatsConfig, Packet};
/// use sdrk_proto::pulses::{self, Header, Modulation, Pair};
/// use sdrk_proto::PacketFlags;
/// let cfg = IntervalStatsConfig::default();
/// let mut mem = vec![0u8; IntervalStatsBlock::<ArenaStorage<'_>>::storage_bytes(&cfg)? + 16];
/// let mut b = IntervalStatsBlock::new(&cfg, &mut ArenaStorage::new(&mut mem))?;
/// let header = Header { modulation: Modulation::Ook, channel: 0, freq_offset_hz: 0,
///     level_db10: -200, noise_db10: -400, rate_hz: 1_000_000 };
/// // PWM: pulses of 500 and 1000 us, gaps of 500 us.
/// let pairs: Vec<Pair> = (0..20)
///     .map(|i| Pair { pulse: if i % 3 == 0 { 1000 } else { 500 }, gap: if i < 19 { 500 } else { 0 } })
///     .collect();
/// let train = pulses::encode_packet(7, PacketFlags::NONE, &header, &pairs)?;
/// let mut out = [Packet::default(); 17];
/// let p = b.process(&[train], &mut out)?;
/// assert_eq!(p.produced, 4);
/// assert_eq!(
///     out[0].data(),
///     br#"{"type":"intervals","pairs":20,"pulse_classes":2,"gap_classes":1,"unclassed":0,"unit_us":500.000,"rate_hz":2000,"residual":0.0000,"coding":"pwm"}"#
/// );
/// assert_eq!(out[1].index, 7);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct IntervalStatsBlock<S: Storage> {
    config: IntervalStatsConfig,
    asm: Assembler<S::Buf<u8>>,
    pulses: S::Buf<u32>,
    gaps: S::Buf<u32>,
    /// The records of the last train, the summary and its classes, and how many of them are
    /// written; they are written from `last` and `classes`, which stay until they are.
    records: usize,
    sent: usize,
    last: Option<IntervalFigures>,
    classes: [IntervalClassFigures; 2 * INTERVAL_STATS_MAX_CLASSES],
    ignored: u64,
    /// The `dropped` of the assembler at the last `reset`.
    dropped_base: u64,
}

impl<S: Storage> core::fmt::Debug for IntervalStatsBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IntervalStatsBlock")
            .field("config", &self.config)
            .field("ignored", &self.ignored)
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("interval_stats"))
}

impl<S: Storage> IntervalStatsBlock<S> {
    /// Creates the block; the trains carry their own rate (B-interval_stats-2).
    ///
    /// # Errors
    /// See [`IntervalStatsConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &IntervalStatsConfig, storage: &mut S) -> Result<Self> {
        config.validate()?;
        let train = HEADER_BYTES + PAIR_BYTES * config.max_pairs;
        Ok(Self {
            config: *config,
            asm: Assembler::with_header(storage.alloc::<u8>(train)?, HEADER_BYTES),
            pulses: storage.alloc::<u32>(config.max_pairs)?,
            gaps: storage.alloc::<u32>(config.max_pairs)?,
            records: 0,
            sent: 0,
            last: None,
            classes: [IntervalClassFigures::default(); 2 * INTERVAL_STATS_MAX_CLASSES],
            ignored: 0,
            dropped_base: 0,
        })
    }

    /// Bytes of storage that [`IntervalStatsBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`IntervalStatsConfig::validate`].
    pub fn storage_bytes(config: &IntervalStatsConfig) -> Result<usize> {
        config.validate()?;
        let mut plan = Plan::default();
        plan.add::<u8>(HEADER_BYTES + PAIR_BYTES * config.max_pairs)?;
        plan.add::<u32>(config.max_pairs)?;
        plan.add::<u32>(config.max_pairs)?;
        Ok(plan.bytes())
    }

    /// The rate of the record stream: the rate of the input packets times 17.
    ///
    /// # Errors
    /// See [`IntervalStatsConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &IntervalStatsConfig, rate_in: Rate) -> Result<Rate> {
        config.validate()?;
        Ok(rate_in.scale(bound())?)
    }

    /// The configuration of the block.
    pub fn config(&self) -> &IntervalStatsConfig {
        &self.config
    }

    /// The figures of the last train, unrounded, and its classes (pulses first).
    pub fn last_train(&self) -> Option<(&IntervalFigures, &[IntervalClassFigures])> {
        let f = self.last.as_ref()?;
        let n = f.pulse_classes + f.gap_classes;
        Some((f, self.classes.get(..n).unwrap_or_default()))
    }

    /// Packets that were no pulse train since construction or `reset`.
    pub fn ignored(&self) -> u64 {
        self.ignored
    }

    /// Trains dropped for a lost fragment since construction or `reset`.
    pub fn dropped(&self) -> u64 {
        self.asm.dropped() - self.dropped_base
    }

    fn pending(&self) -> bool {
        self.sent < self.records
    }

    /// Writes the pending records into `out` in order; returns the number written.
    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let mut produced = 0usize;
        while self.sent < self.records {
            let Some(slot) = out.get_mut(produced) else {
                return Ok(produced);
            };
            let mut j = JsonBuf::new();
            // Cannot fail: the longest record is 191 bytes (tested).
            let (index, flags, fits) = match self.sent.checked_sub(1) {
                None => {
                    let r = self.last.as_ref().ok_or_else(internal)?;
                    let flags = if r.truncated {
                        PacketFlags::TRUNCATED
                    } else {
                        PacketFlags::NONE
                    };
                    (r.index, flags, r.write(&mut j).is_ok())
                }
                Some(k) => {
                    let r = self.classes.get(k).ok_or_else(internal)?;
                    (r.index, PacketFlags::NONE, r.write(&mut j).is_ok())
                }
            };
            if !fits {
                return Err(internal());
            }
            *slot = Packet::new(index, flags, j.as_bytes()).map_err(Error::Proto)?;
            produced += 1;
            self.sent += 1;
        }
        Ok(produced)
    }

    /// Takes one input packet; queues the records of a train that it ends.
    fn take(&mut self, packet: &Packet) {
        if pulses::decode(packet.data()).is_err() {
            self.ignored += 1;
            return;
        }
        let Some(joined) = self.asm.push(packet) else {
            return;
        };
        let truncated = joined.flags.contains(PacketFlags::TRUNCATED);
        let index = joined.index;
        let train = match pulses::decode(joined.data) {
            Ok(t) if t.header().rate_hz > 0 => t,
            _ => {
                self.ignored += 1;
                return;
            }
        };
        let summary = analyse(
            &self.config,
            &train,
            index,
            truncated,
            self.pulses.as_mut(),
            self.gaps.as_mut(),
            &mut self.classes,
        );
        self.last = Some(summary);
        self.records = 1 + summary.pulse_classes + summary.gap_classes;
        self.sent = 0;
    }
}

/// The bound of the records per input packet: a summary and 8 classes per set.
fn bound() -> Ratio {
    Ratio::new(RECORDS as u64, 1).unwrap_or(Ratio::ONE)
}

impl<S: Storage> Block for IntervalStatsBlock<S> {
    type In = Packets;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[Packet], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        if self.pending() {
            return Ok(Progress {
                consumed: 0,
                produced,
            });
        }
        let mut consumed = 0usize;
        for packet in input {
            consumed += 1;
            self.take(packet);
            if self.pending() {
                produced += self.flush(output.get_mut(produced..).unwrap_or_default())?;
                if self.pending() {
                    break;
                }
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        let r = bound();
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
        self.asm.reset();
        self.records = 0;
        self.sent = 0;
        self.last = None;
        self.ignored = 0;
        self.dropped_base = self.asm.dropped();
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        self.config.put(name, value)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }

    fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        match index {
            0 => Some(("ignored", self.ignored as f64)),
            1 => Some(("dropped", self.dropped() as f64)),
            _ => None,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit tests on the host")]
mod tests {
    extern crate std;

    use std::vec::Vec;

    use super::*;

    #[test]
    fn the_longest_records_fit_and_parse() {
        // The longest unit: 2^32 - 1 samples at 1 Hz; the rate with 5 decimals.
        let widest = 4_294_967_295e6;
        let summary = IntervalFigures {
            index: 0,
            truncated: true,
            train_rate_hz: 1,
            pairs: 1 << 40,
            pulse_classes: 8,
            gap_classes: 8,
            unclassed: 1 << 40,
            unit_us: Some(widest),
            rate_hz: Some(8.0),
            residual: Some(0.4),
            coding: Some(IntervalCoding::Manchester),
        };
        let class = IntervalClassFigures {
            index: 0,
            of: IntervalSet::Pulse,
            k: 7,
            width_us: Some(widest),
            spread_us: Some(widest),
            count: 1 << 40,
            units: Some(32),
        };
        let parses = |j: &JsonBuf| {
            let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
            assert!(v.is_object());
        };
        let mut j = JsonBuf::new();
        summary.write(&mut j).unwrap();
        parses(&j);
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"intervals\",\"pairs\":1099511627776,\"pulse_classes\":8,\
              \"gap_classes\":8,\"unclassed\":1099511627776,\"unit_us\":4294967295000000.000,\
              \"rate_hz\":8.00000,\"residual\":0.4000,\"coding\":\"manchester\"}"
        );
        assert_eq!(j.len(), 191);
        let mut j = JsonBuf::new();
        class.write(&mut j).unwrap();
        parses(&j);
        assert_eq!(j.len(), 133);
    }

    #[test]
    fn the_records_follow_the_figures() {
        let summary = IntervalFigures {
            index: 3,
            truncated: false,
            train_rate_hz: 1_000,
            pairs: 66,
            pulse_classes: 2,
            gap_classes: 2,
            unclassed: 0,
            unit_us: Some(500.12),
            rate_hz: Some(1999.52),
            residual: Some(0.012),
            coding: Some(IntervalCoding::Pwm),
        };
        let mut j = JsonBuf::new();
        summary.write(&mut j).unwrap();
        assert_eq!(
            j.as_bytes(),
            br#"{"type":"intervals","pairs":66,"pulse_classes":2,"gap_classes":2,"unclassed":0,"unit_us":500.120,"rate_hz":1999.52,"residual":0.0120,"coding":"pwm"}"#
        );
        let none = IntervalFigures {
            unit_us: None,
            rate_hz: None,
            residual: None,
            coding: None,
            ..summary
        };
        let mut j = JsonBuf::new();
        none.write(&mut j).unwrap();
        assert!(
            j.as_bytes()
                .ends_with(br#""unit_us":null,"rate_hz":null,"residual":null,"coding":null}"#)
        );
        let class = IntervalClassFigures {
            index: 3,
            of: IntervalSet::Pulse,
            k: 0,
            width_us: Some(500.4),
            spread_us: Some(12.1),
            count: 33,
            units: Some(1),
        };
        let mut j = JsonBuf::new();
        class.write(&mut j).unwrap();
        assert_eq!(
            j.as_bytes(),
            br#"{"type":"class","of":"pulse","k":0,"width_us":500.400,"spread_us":12.100,"count":33,"units":1}"#
        );
    }

    #[test]
    fn the_scan_and_the_unit() {
        // Two classes and a single width; at most 8 kept, the smaller mean first.
        let mut w = [500, 510, 490, 1000, 1010, 3000];
        let c = classify(&mut w, 1.0, 0.2, 2);
        assert_eq!(c.len, 2);
        assert_eq!(c.unclassed, 1);
        assert_eq!((c.kept[0].n, c.kept[0].mean), (3, 500.0));
        let mut w: Vec<u32> = (0..10).flat_map(|k| [100 * 2u32.pow(k); 2]).collect();
        let c = classify(&mut w, 1.0, 0.2, 2);
        assert_eq!((c.len, c.unclassed), (8, 4));
        assert_eq!(c.kept[0].mean, 100.0);
        // The unit of 250 and 500 is 250; of 300 and 500 within 5 % it is 100 (j = 3; within
        // 15 % the fit of j = 2, 161.5, is accepted first).
        let cl = |mean: f64, n: u64| Class {
            n,
            mean,
            spread: 0.0,
        };
        let (t, k) = unit(&[cl(250.0, 4), cl(500.0, 4)], 0.15).unwrap();
        assert_eq!((t, k[0], k[1]), (250.0, 1, 2));
        let (t, k) = unit(&[cl(300.0, 4), cl(500.0, 4)], 0.15).unwrap();
        assert!((t - 161.538_461_538).abs() < 1e-6, "{t}");
        assert_eq!((k[0], k[1]), (2, 3));
        let (t, k) = unit(&[cl(300.0, 4), cl(500.0, 4)], 0.05).unwrap();
        assert!((t - 100.0).abs() < 1e-9, "{t}");
        assert_eq!((k[0], k[1]), (3, 5));
        // A class beyond 32 units of every candidate gives no unit.
        assert!(unit(&[cl(100.0, 4), cl(3500.0, 4), cl(150.0, 4)], 0.02).is_none());
    }
}
