//! `histogram`: the distribution of a real stream (an instantaneous frequency, an envelope,
//! phase steps) per window, with its modes, their widths and their spacing, as JSON records.
//!
//! Per chunk of at most [`HISTOGRAM_CHUNK`] samples a vectorisable loop computes the bin index
//! of every sample into a local buffer, and a scalar loop increments four count arrays in turn,
//! so that consecutive samples in the same bin do not wait for each other's store. At the end
//! of a window the four arrays are summed into the histogram `h` (with its decay), `h` is
//! smoothed and its modes are searched. The counts are integers and every cut of the input
//! follows the sample index, so the records do not depend on how the input is cut.

use core::fmt::Write as _;

use sdrk_core::Q15;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::noise_floor::check_f64;
use super::record::{num, sci};
use super::{check_count, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Packets, StreamElem};
use crate::storage::{Plan, Storage};

/// Samples per chunk of the binning.
pub const HISTOGRAM_CHUNK: usize = 256;
/// Fewest bins.
pub const HISTOGRAM_MIN_BINS: usize = 16;
/// Most bins.
pub const HISTOGRAM_MAX_BINS: usize = 4096;
/// Most modes of a window (the range of `max_modes`).
pub const HISTOGRAM_MAX_MODES: usize = 16;
/// Fewest samples of a window.
pub const HISTOGRAM_MIN_WINDOW: u64 = 64;
/// Most samples of a window.
pub const HISTOGRAM_MAX_WINDOW: u64 = 1 << 40;

/// The four count arrays are summed into the histogram every this many samples of a window,
/// so that no `u32` count overflows (B-histogram-2).
const FOLD: u64 = 1 << 31;
/// The records of a window: the summary and at most 16 modes.
const QUEUE: usize = 1 + HISTOGRAM_MAX_MODES;
/// A mode is valid from this many counts of `h` in its region.
const MODE_MIN_COUNTS: f64 = 100.0;
/// `2^23`: an `f32` in `[0, 2^23)` plus it has its nearest integer in the low mantissa bits.
const MAGIC: f32 = 8_388_608.0;
/// No valley on a side of a peak (a peak at the edge of the range).
const NONE: u32 = u32::MAX;
/// The largest finite `f32`, the range of `min` and `max`.
const F32_MAX: f64 = f32::MAX as f64;

/// Description of the `histogram` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "histogram",
    summary: "Histogram of a real stream per window with its modes, their widths, weights and spacing.",
    details: "A sink of the stream. bins bins of width w = (max - min) / bins over [min, max); \
        a sample v falls into bin floor((v - min) bins / (max - min)), computed in f32 (min and \
        bins / (max - min) rounded once to f32), below the range, at or above max, or bad \
        (NaN). q15 is read as q / 32768. Per window of window samples (counted since \
        construction or reset) the counts are added to the histogram h = decay h + counts \
        (decay 0: every window stands alone), and h is smoothed smooth times by [1, 2, 1] / 4 \
        (the edges repeated) into s. A mode is a bin with s above the bin before it and at \
        least the bin after it (the edges count as lower), s > 0, s at least min_height times \
        the largest s and a prominence (its height above the higher of the two lowest bins \
        between it and the nearest higher bin on either side, or the edge of the range) of at \
        least min_prominence times its height; the max_modes most prominent (equal: the lower \
        bin) are reported, numbered k by ascending centre. Its region is the bins from one of \
        those lowest bins to the other. Per window a summary record {type histogram, n, below, \
        above, bad (the counts of the window, not decayed), mean, std (of the in-range h at \
        the bin centres, null below a sum of 1), modes, spacing (the mean distance of \
        consecutive valid modes, null for fewer than 2 or a standard deviation of the \
        distances above 0.1 of their mean)} and per mode {type mode, k, center (the centroid \
        of s over the bins of the region around the peak with s at least half of its height), \
        width (the distance of the two half-height crossings of s in the region, interpolated; \
        null when the region holds fewer than 100 counts of h or a crossing is not in it), \
        weight (the share of the in-range h in the region)}, all with the index of the first \
        sample of the window. The values as {:.4e} (below 1e-30 as 0.0000e0), weight to \
        0.0001. Storage: 16 (bins + 3) + 8 bins bytes.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::F32, PortType::Q15],
        description: "The real values (q15 as q / 32768).",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "Histogram and mode records as JSON text packets.",
    }],
    params: &[
        ParamDesc {
            name: "bins",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: HISTOGRAM_MIN_BINS as i64,
                max: HISTOGRAM_MAX_BINS as i64,
                default: Some(256),
            },
            typical: "256",
            mutability: Mutability::Build,
            description: "Number of bins B, 16 to 4096.",
        },
        ParamDesc {
            name: "min",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: -F32_MAX,
                max: F32_MAX,
                default: Some(-1.0),
            },
            typical: "-1",
            mutability: Mutability::Build,
            description: "Lower end of the range [min, max); below max, and bins / (max - min) a \
                finite f32.",
        },
        ParamDesc {
            name: "max",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: -F32_MAX,
                max: F32_MAX,
                default: Some(1.0),
            },
            typical: "1",
            mutability: Mutability::Build,
            description: "Upper end of the range [min, max), above min.",
        },
        ParamDesc {
            name: "window",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: HISTOGRAM_MIN_WINDOW as i64,
                max: HISTOGRAM_MAX_WINDOW as i64,
                default: Some(65_536),
            },
            typical: "65536",
            mutability: Mutability::Build,
            description: "One histogram per this many samples, 64 to 2^40.",
        },
        ParamDesc {
            name: "decay",
            unit: Unit::Ratio,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 0.999,
                default: Some(0.0),
            },
            typical: "0; 0.5 to follow a slow change",
            mutability: Mutability::Runtime,
            description: "At the end of a window h = decay h + counts, 0 to 0.999; 0: every \
                window stands alone.",
        },
        ParamDesc {
            name: "smooth",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 0,
                max: 8,
                default: Some(1),
            },
            typical: "1",
            mutability: Mutability::Runtime,
            description: "Passes of [1, 2, 1] / 4 over h before the mode search, 0 to 8.",
        },
        ParamDesc {
            name: "max_modes",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: HISTOGRAM_MAX_MODES as i64,
                default: Some(8),
            },
            typical: "8",
            mutability: Mutability::Runtime,
            description: "The most modes reported, 1 to 16.",
        },
        ParamDesc {
            name: "min_height",
            unit: Unit::Ratio,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 1.0,
                default: Some(0.05),
            },
            typical: "0.05",
            mutability: Mutability::Runtime,
            description: "A mode is at least this share of the highest smoothed bin, 0 to 1.",
        },
        ParamDesc {
            name: "min_prominence",
            unit: Unit::Ratio,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 1.0,
                default: Some(0.25),
            },
            typical: "0.25",
            mutability: Mutability::Runtime,
            description: "A mode rises at least this share of its height above its higher \
                valley, 0 to 1.",
        },
    ],
    required: &[],
};

/// Configuration of [`HistogramRealBlock`].
///
/// ```
/// use sdrk_blocks::HistogramConfig;
/// let cfg = HistogramConfig { bins: 64, min: 0.0, max: 2.0, ..HistogramConfig::default() };
/// assert!(cfg.validate().is_ok());
/// assert!(HistogramConfig { max: 0.0, ..cfg }.validate().is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HistogramConfig {
    /// Number of bins, 16 to 4096.
    pub bins: usize,
    /// Lower end of the range.
    pub min: f64,
    /// Upper end of the range (above `min`).
    pub max: f64,
    /// Samples of a window, 64 to `2^40`.
    pub window: u64,
    /// The decay of `h` at the end of a window, 0 to 0.999 (runtime).
    pub decay: f64,
    /// Passes of `[1, 2, 1] / 4`, 0 to 8 (runtime).
    pub smooth: usize,
    /// The most modes reported, 1 to 16 (runtime).
    pub max_modes: usize,
    /// The least height of a mode against the highest smoothed bin, 0 to 1 (runtime).
    pub min_height: f64,
    /// The least prominence of a mode against its height, 0 to 1 (runtime).
    pub min_prominence: f64,
}

impl Default for HistogramConfig {
    fn default() -> Self {
        Self {
            bins: 256,
            min: -1.0,
            max: 1.0,
            window: 65_536,
            decay: 0.0,
            smooth: 1,
            max_modes: 8,
            min_height: 0.05,
            min_prominence: 0.25,
        }
    }
}

impl HistogramConfig {
    /// Checks the ranges.
    ///
    /// # Errors
    /// `OutOfRange` for a parameter outside its range, `InvalidParameter` for a `max` not above
    /// `min` or a `bins / (max - min)` that is not a finite non-zero `f32` (B-histogram-1).
    pub fn validate(&self) -> Result<()> {
        check_count("bins", self.bins, HISTOGRAM_MIN_BINS, HISTOGRAM_MAX_BINS)?;
        check_f64("min", self.min, -F32_MAX, F32_MAX)?;
        check_f64("max", self.max, -F32_MAX, F32_MAX)?;
        if !(HISTOGRAM_MIN_WINDOW..=HISTOGRAM_MAX_WINDOW).contains(&self.window) {
            return Err(Error::OutOfRange {
                name: "window",
                min: HISTOGRAM_MIN_WINDOW as f64,
                max: HISTOGRAM_MAX_WINDOW as f64,
                got: self.window as f64,
            });
        }
        check_f64("decay", self.decay, 0.0, 0.999)?;
        check_count("smooth", self.smooth, 0, 8)?;
        check_count("max_modes", self.max_modes, 1, HISTOGRAM_MAX_MODES)?;
        check_f64("min_height", self.min_height, 0.0, 1.0)?;
        check_f64("min_prominence", self.min_prominence, 0.0, 1.0)?;
        if self.max <= self.min {
            return Err(Error::InvalidParameter {
                name: "max",
                reason: "max must be above min",
            });
        }
        let k = (self.bins as f64 / (self.max - self.min)) as f32;
        if !(k.is_finite() && k > 0.0) {
            return Err(Error::InvalidParameter {
                name: "max",
                reason: "bins / (max - min) must be a finite non-zero f32",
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
            "bins" => self.bins = value.as_usize()?,
            "min" => self.min = value.as_f64()?,
            "max" => self.max = value.as_f64()?,
            "window" => {
                self.window = u64::try_from(value.as_i64()?).map_err(|_| Error::WrongParamType)?;
            }
            "decay" => self.decay = value.as_f64()?,
            "smooth" => self.smooth = value.as_usize()?,
            "max_modes" => self.max_modes = value.as_usize()?,
            "min_height" => self.min_height = value.as_f64()?,
            "min_prominence" => self.min_prominence = value.as_f64()?,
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
            "bins" => count(self.bins),
            "min" => Ok(ParamValue::F64(self.min)),
            "max" => Ok(ParamValue::F64(self.max)),
            "window" => Ok(ParamValue::I64(
                i64::try_from(self.window).unwrap_or(i64::MAX),
            )),
            "decay" => Ok(ParamValue::F64(self.decay)),
            "smooth" => count(self.smooth),
            "max_modes" => count(self.max_modes),
            "min_height" => Ok(ParamValue::F64(self.min_height)),
            "min_prominence" => Ok(ParamValue::F64(self.min_prominence)),
            _ => unknown(),
        }
    }
}

/// The sample types of [`HistogramRealBlock`], `f32` and `Q15` (as `q / 32768`, exact in
/// `f32`).
pub trait HistogramSample: StreamElem {
    /// The value as `f32`.
    fn value(self) -> f32;
}

impl HistogramSample for f32 {
    #[inline]
    fn value(self) -> f32 {
        self
    }
}

impl HistogramSample for Q15 {
    #[inline]
    fn value(self) -> f32 {
        f32::from(self.0) * (1.0 / 32_768.0)
    }
}

/// The figures of a `histogram` record, unrounded; `None` for a figure that is not valid or
/// not finite (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HistogramFigures {
    /// The first sample of the window (the packet index).
    pub index: u64,
    /// The samples of the window.
    pub n: u64,
    /// Its samples below `min`.
    pub below: u64,
    /// Its samples at or above `max`.
    pub above: u64,
    /// Its NaN samples.
    pub bad: u64,
    /// The mean of the in-range `h` at the bin centres.
    pub mean: Option<f64>,
    /// The standard deviation of the in-range `h` at the bin centres.
    pub std: Option<f64>,
    /// The modes reported.
    pub modes: usize,
    /// The mean distance of consecutive valid modes.
    pub spacing: Option<f64>,
}

/// The figures of a `mode` record, unrounded; `None` for a figure that is not valid or not
/// finite.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HistogramModeFigures {
    /// The first sample of the window (the packet index).
    pub index: u64,
    /// The number of the mode, by ascending centre.
    pub k: usize,
    /// The bin of its peak.
    pub peak: usize,
    /// Its centroid.
    pub center: Option<f64>,
    /// The distance of its half-height crossings (`None` for a mode that is not valid).
    pub width: Option<f64>,
    /// Its share of the in-range `h`.
    pub weight: Option<f64>,
}

impl HistogramFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(
            j,
            "{{\"type\":\"histogram\",\"n\":{},\"below\":{},\"above\":{},\"bad\":{},",
            self.n, self.below, self.above, self.bad
        )?;
        sci(j, "mean", nan(self.mean))?;
        j.write_char(',')?;
        sci(j, "std", nan(self.std))?;
        write!(j, ",\"modes\":{},", self.modes)?;
        sci(j, "spacing", nan(self.spacing))?;
        j.write_char('}')
    }
}

impl HistogramModeFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(j, "{{\"type\":\"mode\",\"k\":{},", self.k)?;
        sci(j, "center", nan(self.center))?;
        j.write_char(',')?;
        sci(j, "width", nan(self.width))?;
        j.write_char(',')?;
        num(j, "weight", nan(self.weight), 4)?;
        j.write_char('}')
    }
}

fn nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// The constants of the binning.
#[derive(Debug, Clone, Copy)]
struct Derived {
    /// `min` as `f32`.
    lo: f32,
    /// `B / (max - min)` as `f32`.
    k: f32,
    bins: usize,
    /// The bin width in `f64`.
    w: f64,
}

impl Derived {
    fn new(c: &HistogramConfig) -> Result<Self> {
        c.validate()?;
        Ok(Self {
            lo: c.min as f32,
            k: (c.bins as f64 / (c.max - c.min)) as f32,
            bins: c.bins,
            w: (c.max - c.min) / c.bins as f64,
        })
    }
}

/// A peak of the mode search: its bin, prominence and region `[l, r]`.
#[derive(Debug, Clone, Copy, Default)]
struct Peak {
    bin: usize,
    prom: f32,
    l: usize,
    r: usize,
}

/// The parameters of the mode search of one window.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ModeSearch {
    pub(crate) min_height: f32,
    pub(crate) min_prominence: f32,
    pub(crate) max_modes: usize,
}

/// The value of `v` at `i`, 0 outside.
fn at(v: &[f32], i: usize) -> f32 {
    v.get(i).copied().unwrap_or(0.0)
}

/// The position stored at `i`, [`NONE`] outside.
fn pos(v: &[u32], i: usize) -> u32 {
    v.get(i).copied().unwrap_or(NONE)
}

fn put(v: &mut [u32], i: usize, x: u32) {
    if let Some(d) = v.get_mut(i) {
        *d = x;
    }
}

/// Pops the bins of `stack` (its first `*top` entries) that are not higher than `v` and
/// returns the lowest of them and of their valleys `valley` (the nearest on equal values), or
/// [`NONE`] when no bin lies between the bin of `v` and the nearest higher one.
fn pop_lower(s: &[f32], valley: &[u32], stack: &[u32], top: &mut usize, v: f32) -> u32 {
    let mut best = NONE;
    let mut low = f32::INFINITY;
    while *top > 0 {
        let e = pos(stack, *top - 1);
        let se = at(s, e as usize);
        if se > v {
            break;
        }
        if se < low {
            low = se;
            best = e;
        }
        let r = pos(valley, e as usize);
        if r != NONE && at(s, r as usize) < low {
            low = at(s, r as usize);
            best = r;
        }
        *top -= 1;
    }
    best
}

/// Whether peak `a` ranks before peak `b`: the larger prominence, on equal ones the lower bin.
fn ranks_before(a: &Peak, b: &Peak) -> bool {
    a.prom > b.prom || (a.prom == b.prom && a.bin < b.bin)
}

/// The modes of `s` (B-histogram-3): the peaks with their regions, the `max_modes` most
/// prominent in `out` (ranked); returns how many. `scratch` holds `2 B` positions: the valleys
/// of every bin and a stack.
#[allow(
    clippy::many_single_char_names,
    reason = "the names of the specification"
)]
fn search(
    s: &[f32],
    scratch: &mut [u32],
    p: ModeSearch,
    out: &mut [Peak; HISTOGRAM_MAX_MODES],
) -> usize {
    let n = s.len();
    let (valley, stack) = scratch.split_at_mut(n.min(scratch.len()));
    let smax = s.iter().copied().fold(0.0f32, f32::max);
    let floor = p.min_height * smax;
    // The left valleys: the lowest bin between each bin and the nearest higher one before it.
    let mut top = 0usize;
    for b in 0..n {
        let v = at(s, b);
        let best = pop_lower(s, valley, stack, &mut top, v);
        put(valley, b, best);
        put(stack, top, b as u32);
        top += 1;
    }
    // The right valleys, from the end; each bin is judged as a peak once both are known.
    let mut found = 0usize;
    top = 0;
    for b in (0..n).rev() {
        let v = at(s, b);
        let right = pop_lower(s, valley, stack, &mut top, v);
        let left = pos(valley, b);
        let before = b.checked_sub(1).map_or(f32::NEG_INFINITY, |i| at(s, i));
        let after = if b + 1 < n {
            at(s, b + 1)
        } else {
            f32::NEG_INFINITY
        };
        if v > 0.0 && v > before && v >= after && v >= floor {
            let low = |x: u32| (x != NONE).then(|| at(s, x as usize));
            let higher = match (low(left), low(right)) {
                (Some(a), Some(c)) => a.max(c),
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => 0.0,
            };
            let prom = v - higher;
            if prom >= p.min_prominence * v {
                let peak = Peak {
                    bin: b,
                    prom,
                    l: if left == NONE { b } else { left as usize },
                    r: if right == NONE { b } else { right as usize },
                };
                insert(out, &mut found, p.max_modes, peak);
            }
        }
        put(valley, b, right);
        put(stack, top, b as u32);
        top += 1;
    }
    found
}

/// Inserts `peak` into the ranked list `out` of `*found` peaks, keeping at most `max`.
fn insert(out: &mut [Peak; HISTOGRAM_MAX_MODES], found: &mut usize, max: usize, peak: Peak) {
    let len = (*found).min(max);
    let at = out
        .iter()
        .take(len)
        .position(|q| ranks_before(&peak, q))
        .unwrap_or(len);
    if at >= max {
        return;
    }
    let end = (len + 1).min(max);
    if let Some(tail) = out.get_mut(at..end) {
        tail.rotate_right(1);
        if let Some(first) = tail.first_mut() {
            *first = peak;
        }
    }
    *found = end;
}

/// The binning of a chunk: per sample of `x` its bin into `idx`, with `B` for `t >= B`,
/// `B + 1` for `t < 0` and `B + 2` for NaN (B-histogram-4).
#[inline]
#[allow(
    clippy::many_single_char_names,
    reason = "the names of the specification"
)]
pub(crate) fn bin_indices<T: HistogramSample>(x: &[T], lo: f32, k: f32, bins: u16, idx: &mut [u16]) {
    let top = f32::from(bins);
    for (o, v) in idx.iter_mut().zip(x) {
        let t = (v.value() - lo) * k;
        let c = if t > 0.0 { t } else { 0.0 };
        let c = if c < top { c } else { top };
        // floor(c) for `c` in `[0, B]` without a float-to-integer conversion, which no level
        // has in SIMD with the saturation of `as`: `c + 2^23` rounds `c` to an integer in
        // its low mantissa bits, minus 1 where that rounded up (B-histogram-4).
        let m = c + MAGIC;
        let i = (m.to_bits() as u16).wrapping_sub(u16::from(m - MAGIC > c));
        let i = if t < 0.0 { bins + 1 } else { i };
        *o = if t.is_nan() { bins + 2 } else { i };
    }
}

/// The increments of a chunk, four samples to the four count arrays in turn.
#[inline]
pub(crate) fn count(idx: &[u16], counts: &mut [u32], stride: usize) {
    // Every index is at most `B + 2 = stride - 1`; the clamp to it costs a conditional move
    // and proves the bound, so the increments are stores without a branch.
    let Some(last) = stride.checked_sub(1) else {
        return;
    };
    let Some(counts) = counts.get_mut(..4 * stride) else {
        return;
    };
    let (c0, rest) = counts.split_at_mut(stride);
    let (c1, rest) = rest.split_at_mut(stride);
    let (c2, c3) = rest.split_at_mut(stride);
    let bump = |arr: &mut [u32], i: u16| {
        // At most 2^31 increments between two folds (B-histogram-2).
        if let Some(v) = arr.get_mut(usize::from(i).min(last)) {
            *v = v.wrapping_add(1);
        }
    };
    let mut quads = idx.chunks_exact(4);
    for q in &mut quads {
        if let [a, b, c, d] = *q {
            bump(c0, a);
            bump(c1, b);
            bump(c2, c);
            bump(c3, d);
        }
    }
    for &i in quads.remainder() {
        bump(c0, i);
    }
}

/// The histogram of a real stream with its modes (the kind `histogram`): `f32` or `Q15` in,
/// JSON records out. Storage: the four count arrays of `B + 3` `u32`, `h` and `s` of `B`
/// `f32`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, HistogramConfig, HistogramRealBlock, Packet};
/// use sdrk_kernels::Rate;
/// let cfg = HistogramConfig { window: 1000, ..HistogramConfig::default() };
/// let rate = Rate::hz(48_000)?;
/// let mut mem = vec![0u8; HistogramRealBlock::<f32, ArenaStorage<'_>>::storage_bytes(&cfg, rate)? + 16];
/// let mut b = HistogramRealBlock::<f32, _>::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // Two levels, 0.25 and 0.75, then one sample at NaN.
/// let mut x: Vec<f32> = (0..1000).map(|i| if i % 2 == 0 { 0.25 } else { 0.75 }).collect();
/// x[999] = f32::NAN;
/// let mut out = [Packet::default(); 17];
/// let p = b.process(&x, &mut out)?;
/// assert_eq!(p.produced, 3);
/// assert!(out[0].data().starts_with(b"{\"type\":\"histogram\",\"n\":1000,\"below\":0,\"above\":0,\"bad\":1,"));
/// assert!(out[1].data().starts_with(b"{\"type\":\"mode\",\"k\":0,\"center\":2.5"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct HistogramRealBlock<T: HistogramSample, S: Storage> {
    config: HistogramConfig,
    d: Derived,
    /// Samples since construction or `reset`, the first sample of the window, the samples of
    /// the window so far and since the last fold.
    pos: u64,
    start: u64,
    in_window: u64,
    since_fold: u64,
    /// The four count arrays, `B + 3` each.
    counts: S::Buf<u32>,
    /// The decayed histogram.
    h: S::Buf<f32>,
    /// The smoothed histogram; during a window the counts of its folds.
    s: S::Buf<f32>,
    folded: bool,
    below: u64,
    above: u64,
    bad: u64,
    /// The records of the last window, the summary and its modes, and how many of them are
    /// written; they are written from `last` and `modes`, which stay until they are.
    records: usize,
    sent: usize,
    last: Option<HistogramFigures>,
    modes: [HistogramModeFigures; HISTOGRAM_MAX_MODES],
    _t: core::marker::PhantomData<T>,
}

impl<T: HistogramSample, S: Storage> core::fmt::Debug for HistogramRealBlock<T, S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HistogramRealBlock")
            .field("config", &self.config)
            .field("position", &self.pos)
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("histogram"))
}

impl<T: HistogramSample, S: Storage> HistogramRealBlock<T, S> {
    /// Creates the block; the input rate does not enter the figures.
    ///
    /// # Errors
    /// See [`HistogramConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &HistogramConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        let _ = rate_in;
        let d = Derived::new(config)?;
        Ok(Self {
            config: *config,
            d,
            pos: 0,
            start: 0,
            in_window: 0,
            since_fold: 0,
            counts: storage.alloc::<u32>(4 * (d.bins + 3))?,
            h: storage.alloc::<f32>(d.bins)?,
            s: storage.alloc::<f32>(d.bins)?,
            folded: false,
            below: 0,
            above: 0,
            bad: 0,
            records: 0,
            sent: 0,
            last: None,
            modes: [HistogramModeFigures::default(); HISTOGRAM_MAX_MODES],
            _t: core::marker::PhantomData,
        })
    }

    /// Bytes of storage that [`HistogramRealBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`HistogramConfig::validate`].
    pub fn storage_bytes(config: &HistogramConfig, rate_in: Rate) -> Result<usize> {
        let _ = rate_in;
        config.validate()?;
        let mut plan = Plan::default();
        plan.add::<u32>(4 * (config.bins + 3))?;
        plan.add::<f32>(config.bins)?;
        plan.add::<f32>(config.bins)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times `17 / window`.
    ///
    /// # Errors
    /// See [`HistogramConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &HistogramConfig, rate_in: Rate) -> Result<Rate> {
        config.validate()?;
        Ok(rate_in.scale(bound(config))?)
    }

    /// The configuration of the block.
    pub fn config(&self) -> &HistogramConfig {
        &self.config
    }

    /// The decayed histogram `h` after the last window.
    pub fn histogram(&self) -> &[f32] {
        self.h.as_ref()
    }

    /// The figures of the last window, unrounded, and its modes.
    pub fn last_window(&self) -> Option<(&HistogramFigures, &[HistogramModeFigures])> {
        let f = self.last.as_ref()?;
        Some((f, self.modes.get(..f.modes).unwrap_or_default()))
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
            // Cannot fail: the longest record is 172 bytes (tested).
            let (index, fits) = match self.sent.checked_sub(1) {
                None => {
                    let r = self.last.as_ref().ok_or_else(internal)?;
                    (r.index, r.write(&mut j).is_ok())
                }
                Some(k) => {
                    let r = self.modes.get(k).ok_or_else(internal)?;
                    (r.index, r.write(&mut j).is_ok())
                }
            };
            if !fits {
                return Err(internal());
            }
            *slot = Packet::new(index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)?;
            produced += 1;
            self.sent += 1;
        }
        Ok(produced)
    }

    /// Adds the four count arrays to `s` (the counts of the folds of this window) and to the
    /// counts outside the range, and clears them.
    fn fold(&mut self, end: bool) {
        let b = self.d.bins;
        let stride = b + 3;
        let decay = self.config.decay as f32;
        let counts = self.counts.as_mut();
        let (c0, rest) = counts.split_at_mut(stride.min(counts.len()));
        let (c1, rest) = rest.split_at_mut(stride.min(rest.len()));
        let (c2, c3) = rest.split_at_mut(stride.min(rest.len()));
        // `s` holds the counts of the earlier folds of this window only after a fold; before
        // it, the smoothed histogram of the last window. A sum of the four is at most 2^31.
        let folded = self.folded;
        let (h, s) = (self.h.as_mut(), self.s.as_mut());
        let lanes = c0.iter().zip(c1.iter()).zip(c2.iter()).zip(c3.iter());
        for ((hv, sv), (((a, b1), c), d)) in h.iter_mut().zip(s.iter_mut()).zip(lanes) {
            let c = (a.wrapping_add(*b1).wrapping_add(*c).wrapping_add(*d)) as f32;
            let before = if folded { *sv } else { 0.0 };
            if end {
                // h = decay h + counts; with folds before, the counts are their sum and these.
                *hv = decay * *hv + (before + c);
            } else {
                *sv = before + c;
            }
        }
        let sum = |i: usize| {
            [&*c0, &*c1, &*c2, &*c3]
                .iter()
                .map(|c| u64::from(c.get(i).copied().unwrap_or(0)))
                .sum::<u64>()
        };
        self.below += sum(b + 1);
        self.above += sum(b);
        self.bad += sum(b + 2);
        for c in [c0, c1, c2, c3] {
            c.fill(0);
        }
        self.folded |= !end;
    }

    /// The records of the window that ends now.
    #[allow(
        clippy::many_single_char_names,
        reason = "the names of the specification"
    )]
    fn finish(&mut self) {
        self.fold(true);
        let w = self.d.w;
        let lo = self.config.min;
        let x = |b: usize| lo + (b as f64 + 0.5) * w;
        smooth(self.h.as_ref(), self.s.as_mut(), self.config.smooth);
        let h = self.h.as_ref();
        let s = self.s.as_ref();
        let (total, mean, std) = moments(h, x);
        let p = ModeSearch {
            min_height: self.config.min_height as f32,
            min_prominence: self.config.min_prominence as f32,
            max_modes: self.config.max_modes,
        };
        // The scratch is the count arrays, clear after the fold.
        let found = find_modes(s, h, self.counts.as_mut(), p, total, lo, w, &mut self.modes);
        self.counts.as_mut().fill(0);
        let modes_found = self.modes.get_mut(..found).unwrap_or_default();
        for m in modes_found.iter_mut() {
            m.index = self.start;
        }
        let spacing = spacing(modes_found);
        let fig = HistogramFigures {
            index: self.start,
            n: self.in_window,
            below: self.below,
            above: self.above,
            bad: self.bad,
            mean,
            std,
            modes: found,
            spacing,
        };
        self.last = Some(fig);
        self.records = 1 + found;
        self.sent = 0;
        self.below = 0;
        self.above = 0;
        self.bad = 0;
        self.folded = false;
        self.start = self.pos;
        self.in_window = 0;
        self.since_fold = 0;
    }
}

/// `h` smoothed `passes` times by `[1, 2, 1] / 4` into `s`, the edges repeated.
pub(crate) fn smooth(h: &[f32], s: &mut [f32], passes: usize) {
    s.copy_from_slice(h);
    let n = s.len();
    for _ in 0..passes {
        let mut prev = at(s, 0);
        for b in 0..n {
            let cur = at(s, b);
            let next = if b + 1 < n { at(s, b + 1) } else { cur };
            if let Some(v) = s.get_mut(b) {
                *v = (prev + 2.0 * cur + next) * 0.25;
            }
            prev = cur;
        }
    }
}

/// The modes of the smoothed histogram `s` of the counts `h` (bins of width `w` from `lo`,
/// `total` counts in range): the search of B-histogram-3 with the scratch of `2 B` positions,
/// the figures of the `found` most prominent into `modes` sorted by centre with their `k`;
/// returns `found`. The index of each mode is left to the caller.
#[allow(
    clippy::too_many_arguments,
    reason = "the histogram, its scratch and the constants of the binning"
)]
pub(crate) fn find_modes(
    s: &[f32],
    h: &[f32],
    scratch: &mut [u32],
    p: ModeSearch,
    total: f64,
    lo: f64,
    w: f64,
    modes: &mut [HistogramModeFigures],
) -> usize {
    let x = |b: usize| lo + (b as f64 + 0.5) * w;
    let mut peaks = [Peak::default(); HISTOGRAM_MAX_MODES];
    let found = search(s, scratch, p, &mut peaks).min(modes.len());
    // The figures in place: no copy of the 16 modes on the stack (R061).
    for (m, pk) in modes.iter_mut().zip(peaks.iter().take(found)) {
        *m = mode_figures(s, h, pk, total, w, x);
    }
    let modes_found = modes.get_mut(..found).unwrap_or_default();
    // By centre: an insertion sort of at most 16, without the scratch of the library sort.
    for i in 1..modes_found.len() {
        let mut j = i;
        while j > 0 {
            let (Some(a), Some(b)) = (modes_found.get(j - 1), modes_found.get(j)) else {
                break;
            };
            let after = nan(a.center)
                .total_cmp(&nan(b.center))
                .then(a.peak.cmp(&b.peak))
                .is_gt();
            if !after {
                break;
            }
            modes_found.swap(j - 1, j);
            j -= 1;
        }
    }
    for (k, m) in modes_found.iter_mut().enumerate() {
        m.k = k;
    }
    found
}

/// The in-range sum of `h` and its mean and standard deviation at the bin centres `x`.
pub(crate) fn moments(h: &[f32], x: impl Fn(usize) -> f64) -> (f64, Option<f64>, Option<f64>) {
    let total: f64 = h.iter().map(|&v| f64::from(v)).sum();
    if total < 1.0 {
        return (total, None, None);
    }
    let mean = h
        .iter()
        .enumerate()
        .map(|(b, &v)| f64::from(v) * x(b))
        .sum::<f64>()
        / total;
    let var = h
        .iter()
        .enumerate()
        .map(|(b, &v)| f64::from(v) * (x(b) - mean) * (x(b) - mean))
        .sum::<f64>()
        / total;
    (total, finite(mean), finite(libm::sqrt(var)))
}

/// The mean distance of consecutive centres of the modes with a width (`modes` by centre),
/// when their standard deviation is at most a tenth of it.
pub(crate) fn spacing(modes: &[HistogramModeFigures]) -> Option<f64> {
    let mut dist = [0.0f64; HISTOGRAM_MAX_MODES];
    let mut nd = 0usize;
    let mut prev: Option<f64> = None;
    for m in modes.iter().filter(|m| m.width.is_some()) {
        if let (Some(p), Some(c)) = (prev, m.center)
            && let Some(d) = dist.get_mut(nd)
        {
            *d = c - p;
            nd += 1;
        }
        prev = m.center.or(prev);
    }
    if nd == 0 {
        return None;
    }
    let ds = dist.get(..nd).unwrap_or_default();
    let mean = ds.iter().sum::<f64>() / nd as f64;
    let var = ds.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / nd as f64;
    finite(mean).filter(|&m| libm::sqrt(var) <= 0.1 * m)
}

/// The figures of the mode at `pk` (its index and number are set by the caller).
#[allow(
    clippy::many_single_char_names,
    reason = "the names of the specification"
)]
fn mode_figures(
    s: &[f32],
    h: &[f32],
    pk: &Peak,
    total: f64,
    w: f64,
    x: impl Fn(usize) -> f64,
) -> HistogramModeFigures {
    let top = at(s, pk.bin);
    let half = top * 0.5;
    // The contiguous bins of the region around the peak with s at least half of its height.
    let mut a = pk.bin;
    while a > pk.l && at(s, a - 1) >= half {
        a -= 1;
    }
    let mut b = pk.bin;
    while b < pk.r && at(s, b + 1) >= half {
        b += 1;
    }
    let (mut sw, mut swx) = (0.0f64, 0.0f64);
    for i in a..=b {
        let v = f64::from(at(s, i));
        sw += v;
        swx += v * x(i);
    }
    // The half-height crossings inside the region, between the bin centres.
    let left = (a > pk.l).then(|| {
        let (lo, hi) = (f64::from(at(s, a - 1)), f64::from(at(s, a)));
        x(a - 1) + w * (f64::from(half) - lo) / (hi - lo)
    });
    let right = (b < pk.r).then(|| {
        let (hi, lo) = (f64::from(at(s, b)), f64::from(at(s, b + 1)));
        x(b) + w * (hi - f64::from(half)) / (hi - lo)
    });
    let region: f64 = h
        .get(pk.l..=pk.r)
        .unwrap_or_default()
        .iter()
        .map(|&v| f64::from(v))
        .sum();
    let width = match (left, right) {
        (Some(l), Some(r)) if region >= MODE_MIN_COUNTS => finite(r - l),
        _ => None,
    };
    HistogramModeFigures {
        index: 0,
        k: 0,
        peak: pk.bin,
        center: finite(swx / sw),
        width,
        weight: finite(region / total),
    }
}

/// The bound of the packets per input sample, `17 / window`.
fn bound(c: &HistogramConfig) -> Ratio {
    Ratio::new(QUEUE as u64, c.window.max(1)).unwrap_or(Ratio::ONE)
}

impl<T: HistogramSample, S: Storage> Block for HistogramRealBlock<T, S> {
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
        let bins = u16::try_from(self.d.bins).map_err(|_| internal())?;
        let stride = self.d.bins + 3;
        let mut idx = [0u16; HISTOGRAM_CHUNK];
        let mut consumed = 0usize;
        while consumed < input.len() {
            let to_end = self.config.window - self.in_window;
            let to_fold = FOLD - self.since_fold;
            let m = (input.len() - consumed)
                .min(HISTOGRAM_CHUNK)
                .min(usize::try_from(to_end.min(to_fold)).unwrap_or(usize::MAX));
            let x = input.get(consumed..consumed + m).ok_or_else(internal)?;
            let ix = idx.get_mut(..m).ok_or_else(internal)?;
            bin_indices(x, self.d.lo, self.d.k, bins, ix);
            count(ix, self.counts.as_mut(), stride);
            consumed += m;
            self.pos += m as u64;
            self.in_window += m as u64;
            self.since_fold += m as u64;
            if self.in_window == self.config.window {
                self.finish();
                produced += self.flush(output.get_mut(produced..).unwrap_or_default())?;
                if self.pending() {
                    return Ok(Progress { consumed, produced });
                }
            } else if self.since_fold == FOLD {
                self.fold(false);
                self.since_fold = 0;
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        let r = bound(&self.config);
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
        self.start = 0;
        self.in_window = 0;
        self.since_fold = 0;
        self.counts.as_mut().fill(0);
        self.h.as_mut().fill(0.0);
        self.s.as_mut().fill(0.0);
        self.folded = false;
        self.below = 0;
        self.above = 0;
        self.bad = 0;
        self.records = 0;
        self.sent = 0;
        self.last = None;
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
    extern crate std;

    use std::vec::Vec;

    use super::*;

    #[test]
    fn the_longest_records_fit_and_parse() {
        let worst = -1.2345e-30;
        let summary = HistogramFigures {
            index: 0,
            n: 1 << 40,
            below: 1 << 40,
            above: 1 << 40,
            bad: 1 << 40,
            mean: Some(worst),
            std: Some(worst),
            modes: 16,
            spacing: Some(worst),
        };
        let mode = HistogramModeFigures {
            index: 0,
            k: 15,
            peak: 0,
            center: Some(worst),
            width: Some(worst),
            weight: Some(1.0),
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
            b"{\"type\":\"histogram\",\"n\":1099511627776,\"below\":1099511627776,\
              \"above\":1099511627776,\"bad\":1099511627776,\"mean\":-1.2345e-30,\
              \"std\":-1.2345e-30,\"modes\":16,\"spacing\":-1.2345e-30}"
        );
        assert_eq!(j.len(), 172);
        let mut j = JsonBuf::new();
        mode.write(&mut j).unwrap();
        parses(&j);
        assert_eq!(j.len(), 79);
    }

    #[test]
    fn the_records_follow_the_figures() {
        let summary = HistogramFigures {
            index: 9,
            n: 65_536,
            below: 12,
            above: 9,
            bad: 0,
            mean: Some(1.2e-3),
            std: None,
            modes: 4,
            spacing: Some(0.665),
        };
        let mut j = JsonBuf::new();
        summary.write(&mut j).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"histogram\",\"n\":65536,\"below\":12,\"above\":9,\"bad\":0,\
              \"mean\":1.2000e-3,\"std\":null,\"modes\":4,\"spacing\":6.6500e-1}"
        );
        let mode = HistogramModeFigures {
            index: 9,
            k: 0,
            peak: 3,
            center: Some(-0.998),
            width: None,
            weight: Some(0.249),
        };
        let mut j = JsonBuf::new();
        mode.write(&mut j).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"mode\",\"k\":0,\"center\":-9.9800e-1,\"width\":null,\"weight\":0.2490}"
        );
    }

    #[test]
    fn a_fold_inside_a_window_keeps_the_counts() {
        // The fold every 2^31 samples, taken here by hand after 1000 and 3000 samples: the
        // histogram and the records equal those of a window without folds.
        let cfg = HistogramConfig {
            window: 4096,
            decay: 0.5,
            ..HistogramConfig::default()
        };
        let rate = Rate::hz(1000).unwrap();
        let x: Vec<f32> = (0..3 * 4096)
            .map(|i| libm::sinf(i as f32 * 0.001_3) * 0.9)
            .collect();
        let bytes =
            HistogramRealBlock::<f32, crate::ArenaStorage<'_>>::storage_bytes(&cfg, rate).unwrap();
        let (mut m1, mut m2) = (std::vec![0u8; bytes + 16], std::vec![0u8; bytes + 16]);
        let mut a =
            HistogramRealBlock::<f32, _>::new(&cfg, rate, &mut crate::ArenaStorage::new(&mut m1))
                .unwrap();
        let mut b =
            HistogramRealBlock::<f32, _>::new(&cfg, rate, &mut crate::ArenaStorage::new(&mut m2))
                .unwrap();
        let mut oa = std::vec![Packet::default(); 17];
        let mut ob = std::vec![Packet::default(); 17];
        for w in x.chunks(4096) {
            let pa = a.process(w, &mut oa).unwrap();
            let mut at = 0;
            let mut pb = 0;
            for cut in [1000, 3000, 4096] {
                let p = b.process(w.get(at..cut).unwrap(), &mut ob[pb..]).unwrap();
                pb += p.produced;
                at = cut;
                if cut < 4096 {
                    b.fold(false);
                    b.since_fold = 0;
                }
            }
            assert_eq!(pa.produced, pb);
            assert_eq!(a.histogram(), b.histogram());
            for (p, q) in oa.iter().zip(&ob).take(pb) {
                assert_eq!(p.data(), q.data());
            }
        }
    }

    #[test]
    fn the_indices_of_the_binning() {
        let x = [
            -1.0f32,
            -1.0 - 1e-6,
            0.0,
            0.999_999,
            1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let mut idx = [0u16; 8];
        bin_indices(&x, -1.0, 8.0, 16, &mut idx);
        assert_eq!(idx, [0, 17, 8, 15, 16, 16, 17, 18]);
    }

    #[test]
    fn the_search_ranks_by_prominence() {
        // Peaks at 2 (height 5, prominence 4), 6 (height 9, prominence 9) and 9 (height 3,
        // prominence 1), the valleys at 4 and 8.
        let s = [0.0f32, 2.0, 5.0, 3.0, 1.0, 4.0, 9.0, 4.0, 2.0, 3.0, 0.0];
        let mut scratch = [0u32; 22];
        let mut out = [Peak::default(); HISTOGRAM_MAX_MODES];
        let p = ModeSearch {
            min_height: 0.0,
            min_prominence: 0.0,
            max_modes: 16,
        };
        let n = search(&s, &mut scratch, p, &mut out);
        let got: Vec<_> = out[..n].iter().map(|p| (p.bin, p.prom, p.l, p.r)).collect();
        assert_eq!(got, [(6, 9.0, 0, 10), (2, 4.0, 0, 4), (9, 1.0, 8, 10)]);
        let p = ModeSearch {
            max_modes: 2,
            min_prominence: 0.5,
            ..p
        };
        let n = search(&s, &mut scratch, p, &mut out);
        assert_eq!(out[..n].iter().map(|p| p.bin).collect::<Vec<_>>(), [6, 2]);
        // An edge peak and a plateau (its left end).
        let s = [4.0f32, 1.0, 2.0, 2.0, 1.0, 3.0, 0.0];
        let p = ModeSearch {
            min_height: 0.0,
            min_prominence: 0.0,
            max_modes: 16,
        };
        let n = search(&s, &mut scratch, p, &mut out);
        let got: Vec<_> = out[..n].iter().map(|p| (p.bin, p.prom)).collect();
        assert_eq!(got, [(0, 4.0), (5, 2.0), (2, 1.0)]);
        // Equal prominences: the lower bin first; the valleys the nearest of equal bins.
        let s = [0.0f32, 2.0, 0.0, 2.0, 0.0];
        let n = search(&s, &mut scratch, p, &mut out);
        let got: Vec<_> = out[..n].iter().map(|p| (p.bin, p.l, p.r)).collect();
        assert_eq!(got, [(1, 0, 2), (3, 2, 4)]);
    }
}
