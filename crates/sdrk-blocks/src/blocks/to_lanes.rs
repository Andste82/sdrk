//! `to_lanes`: a stream cut into symbols, one step of a lane stream per symbol without its guard
//! interval, with a frame pattern and the tag of every step.

use sdrk_core::C32;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};

use super::{check_count, head, head_mut, tail, unknown};
use crate::block::{Block, BlockTiming, ParamValue, check_runtime};
use crate::describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, ParamShape, PortDesc, PortType,
    Unit,
};
use crate::error::{Error, Result};
use crate::ports::{LANE_TAG_FRAME_START, Lanes, LanesMut};
use crate::storage::{Plan, Storage};

const GUARD_OPTIONS: &[&str] = &["cp", "zp", "none"];

const MIN_FFT: usize = 16;
pub(crate) const MAX_FFT: usize = 65_536;

/// The largest number of symbols of a frame: the index of a step has 16 bits.
pub(crate) const MAX_SYMBOLS: usize = 65_536;

/// The bit of a stored segment that says that it is kept; the others are its length.
const KEEP: u32 = 1 << 31;

/// The `fft_size` parameter.
pub(crate) const FFT_SIZE_PARAM: ParamDesc = ParamDesc {
    name: "fft_size",
    unit: Unit::Samples,
    kind: ParamKind::I64 {
        min: MIN_FFT as i64,
        max: MAX_FFT as i64,
        default: None,
    },
    typical: "2048",
    mutability: Mutability::Build,
    description: "Length of the useful part of a symbol and width of the lane stream, a \
        power of two.",
};

/// The `guard` parameter.
pub(crate) const GUARD_PARAM: ParamDesc = ParamDesc {
    name: "guard",
    unit: Unit::None,
    kind: ParamKind::Choice {
        options: GUARD_OPTIONS,
        default: 0,
    },
    typical: "cp",
    mutability: Mutability::Build,
    description: "The guard interval in front of every symbol: cp (a cyclic prefix), zp \
        (silence) or none (then guard_len is 0).",
};

/// The `guard_len` parameter.
pub(crate) const GUARD_LEN_PARAM: ParamDesc = ParamDesc {
    name: "guard_len",
    unit: Unit::Samples,
    kind: ParamKind::I64 {
        min: 0,
        max: MAX_FFT as i64,
        default: Some(0),
    },
    typical: "fft_size / 4",
    mutability: Mutability::Build,
    description: "Length of the guard interval, 0 to fft_size.",
};

/// The `frame` parameter.
pub(crate) const FRAME_PARAM: ParamDesc = ParamDesc {
    name: "frame",
    unit: Unit::None,
    kind: ParamKind::Structured(ParamShape::FrameSegments),
    typical: "empty by default; a dropped null symbol, then the kept symbols",
    mutability: Mutability::Build,
    description: "The frame as a list of segments {len, keep} that repeats: a kept segment \
        is one symbol (len = guard_len + fft_size), a dropped one is skipped. Empty: every \
        symbol is kept and there is no frame.",
};

/// The `window_offset` parameter.
pub(crate) const WINDOW_OFFSET_PARAM: ParamDesc = ParamDesc {
    name: "window_offset",
    unit: Unit::Samples,
    kind: ParamKind::I64 {
        min: -(MAX_FFT as i64),
        max: 0,
        default: Some(0),
    },
    typical: "0; -guard_len / 2 with a cyclic prefix and echoes",
    mutability: Mutability::Runtime,
    description: "Start of the window relative to the end of the guard interval, \
        -guard_len to 0; applies from the next symbol that starts.",
};

/// The `frame_start` parameter.
pub(crate) const FRAME_START_PARAM: ParamDesc = ParamDesc {
    name: "frame_start",
    unit: Unit::Samples,
    kind: ParamKind::I64 {
        min: 0,
        max: i64::MAX,
        default: Some(0),
    },
    typical: "0; written by a synchroniser",
    mutability: Mutability::Runtime,
    description: "Input sample, counted from the start or the last reset, at which the \
        next frame starts. The input up to it is discarded and the pattern starts again; \
        a sample that the block has already read is out of range.",
};

/// Description of the `to_lanes` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "to_lanes",
    summary: "Cuts a stream into symbols without their guard interval, one lane step of fft_size \
        samples per symbol.",
    details: "Reads complex samples and writes a lane stream of width fft_size: each symbol of \
        guard_len + fft_size samples gives one time step, the fft_size samples of its window \
        (lane n is sample n of the window); fft follows. The guard interval precedes the useful \
        part and is discarded, whether it is a cyclic prefix (cp) or silence (zp). The window \
        starts at the end of the guard interval, or up to guard_len samples before it \
        (window_offset below 0), which keeps echoes and timing errors of either sign inside a \
        cyclic prefix and turns the carriers by a phase that is constant in time. frame describes \
        a transmission frame as a list of segments, each kept (one symbol) or dropped (a null \
        symbol, a preamble), and repeats; without it every symbol is kept. Every step carries a \
        tag: with a frame the index of the symbol among the kept ones of its frame, and bit 31 on \
        the first; without one 0. frame_start sets the input sample at which the next frame (or, \
        without a frame pattern, the next symbol) starts: a synchroniser writes it while the \
        block runs, the input up to it is discarded, a symbol in progress with it, and the \
        pattern starts again. The output rate is the input rate times the kept symbols of a frame \
        divided by the length of the frame; delay 0.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "Complex samples at the sample rate of the transmission.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Lanes {
            elem: LaneElem::C32,
            width_param: "fft_size",
        }],
        description: "One time step of fft_size samples per kept symbol, with its tag.",
    }],
    params: &[
        FFT_SIZE_PARAM,
        GUARD_PARAM,
        GUARD_LEN_PARAM,
        FRAME_PARAM,
        WINDOW_OFFSET_PARAM,
        FRAME_START_PARAM,
    ],
    required: &["fft_size"],
};

/// Checks the parameter `fft_size` of the blocks that cut or write symbols.
pub(crate) fn check_fft_size(fft_size: usize) -> Result<()> {
    check_count("fft_size", fft_size, MIN_FFT, MAX_FFT)?;
    if fft_size.is_power_of_two() {
        Ok(())
    } else {
        Err(Error::InvalidParameter {
            name: "fft_size",
            reason: "the fft size must be a power of two",
        })
    }
}

/// The guard interval in front of every symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Guard {
    /// A cyclic prefix.
    #[default]
    Cp,
    /// Silence (zero padding); discarded like a cyclic prefix.
    Zp,
    /// No guard interval.
    None,
}

impl Guard {
    /// The index of the guard in the choice `guard`.
    pub(crate) const fn index(self) -> u16 {
        match self {
            Self::Cp => 0,
            Self::Zp => 1,
            Self::None => 2,
        }
    }

    pub(crate) const fn from_index(i: u16) -> Self {
        match i {
            1 => Self::Zp,
            2 => Self::None,
            _ => Self::Cp,
        }
    }
}

/// One segment of the frame of [`ToLanesConfig`] and [`FromLanesConfig`](crate::FromLanesConfig).
///
/// ```
/// use sdrk_blocks::FrameSegment;
/// let null = FrameSegment { len: 2656, keep: false };
/// assert!(!null.keep);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameSegment {
    /// Length in samples, 1 to `2^31 - 1`.
    pub len: u32,
    /// Whether the segment is a symbol: a step of the lane stream.
    pub keep: bool,
}

/// The segments of a frame in the storage of a block, or symbol after symbol without a frame.
pub(crate) struct Pattern<S: Storage> {
    symbol_len: usize,
    /// The segments, the length with [`KEEP`]; empty without a frame.
    frame: S::Buf<u32>,
    /// Samples of a period and its kept symbols.
    period: (u64, u64),
}

/// A stored segment.
fn unpack(s: u32) -> FrameSegment {
    FrameSegment {
        len: s & !KEEP,
        keep: s & KEEP != 0,
    }
}

impl<S: Storage> Pattern<S> {
    /// Copies the frame of a checked configuration.
    pub(crate) fn new(config: &ToLanesConfig<'_>, storage: &mut S) -> Result<Self> {
        let mut frame = storage.alloc::<u32>(config.frame.len())?;
        for (d, s) in frame.as_mut().iter_mut().zip(config.frame) {
            *d = s.len | if s.keep { KEEP } else { 0 };
        }
        Ok(Self {
            symbol_len: config.symbol_len(),
            frame,
            period: config.period(),
        })
    }

    /// Whether there is a frame.
    pub(crate) fn is_frame(&self) -> bool {
        !self.frame.as_ref().is_empty()
    }

    /// Samples of a period and its kept symbols (without a frame: one symbol).
    pub(crate) fn period(&self) -> (u64, u64) {
        self.period
    }

    /// The ratio of the rates varies with a frame.
    pub(crate) fn ratio_kind(&self) -> RatioKind {
        if self.is_frame() {
            RatioKind::Variable
        } else {
            RatioKind::Constant
        }
    }

    fn segments(&self) -> impl Iterator<Item = FrameSegment> {
        self.frame.as_ref().iter().copied().map(unpack)
    }

    /// The segment number `next` and whether it is the first one of a frame; `next` goes on to the
    /// segment behind it.
    pub(crate) fn enter(&self, next: &mut usize) -> (FrameSegment, bool) {
        let frame = self.frame.as_ref();
        if *next >= frame.len() {
            *next = 0;
        }
        let Some(&segment) = frame.get(*next) else {
            // At most twice the largest transform.
            let len = u32::try_from(self.symbol_len).unwrap_or(0);
            return (FrameSegment { len, keep: true }, false);
        };
        let first = *next == 0;
        *next += 1;
        (unpack(segment), first)
    }

    /// The sample at which the symbol `step` starts, both counted from the start of the pattern.
    pub(crate) fn symbol_start(&self, step: u64) -> Option<u64> {
        let (len, kept) = self.period;
        let mut at = (step / kept.max(1)).checked_mul(len)?;
        let mut left = step % kept.max(1);
        for s in self.segments() {
            if s.keep {
                if left == 0 {
                    break;
                }
                left -= 1;
            }
            at = at.checked_add(u64::from(s.len))?;
        }
        Some(at)
    }

    /// The symbol that holds the sample `n` and the place of the sample in it; for a sample in a
    /// dropped segment the start of the symbol behind it.
    pub(crate) fn symbol_at(&self, n: u64) -> Option<(u64, u64)> {
        let (len, kept) = self.period;
        let mut step = (n / len.max(1)).checked_mul(kept)?;
        let mut rest = n % len.max(1);
        for s in self.segments() {
            if rest < u64::from(s.len) {
                return Some((step, if s.keep { rest } else { 0 }));
            }
            rest -= u64::from(s.len);
            step = step.checked_add(u64::from(s.keep))?;
        }
        // Without a frame.
        Some((step, rest))
    }

    /// The symbols whose first `end` samples lie within the first `n` samples of the pattern.
    fn symbols_within(&self, n: u64, end: u64) -> u64 {
        let (len, kept) = self.period;
        let len = len.max(1);
        let mut rest = n % len;
        let mut count = (n / len).saturating_mul(kept);
        if !self.is_frame() {
            return count.saturating_add(u64::from(rest >= end));
        }
        for s in self.segments() {
            count = count.saturating_add(u64::from(s.keep && rest >= end));
            rest = rest.saturating_sub(u64::from(s.len));
        }
        count
    }
}

/// Configuration of [`ToLanesBlock`]. The frame is borrowed; the block copies it into its
/// storage.
///
/// ```
/// use sdrk_blocks::{FrameSegment, ToLanesConfig};
/// // A null symbol, then two symbols of 16 + 64 samples.
/// let symbol = FrameSegment { len: 80, keep: true };
/// let frame = [FrameSegment { len: 100, keep: false }, symbol, symbol];
/// let cfg = ToLanesConfig { fft_size: 64, guard_len: 16, frame: &frame, ..ToLanesConfig::default() };
/// assert!(cfg.validate().is_ok());
/// assert_eq!(cfg.symbol_len(), 80);
/// // No default for the size.
/// assert!(ToLanesConfig::default().validate().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToLanesConfig<'a> {
    /// Length of the useful part, a power of two from 16 to 65 536 (0: not given).
    pub fft_size: usize,
    /// The guard interval.
    pub guard: Guard,
    /// Length of the guard interval, 0 to `fft_size`.
    pub guard_len: usize,
    /// The frame that repeats; empty: every symbol is kept.
    pub frame: &'a [FrameSegment],
    /// Start of the window relative to the end of the guard interval, `-guard_len` to 0.
    pub window_offset: i64,
    /// Input sample at which the first frame starts.
    pub frame_start: u64,
}

impl Default for ToLanesConfig<'_> {
    fn default() -> Self {
        Self {
            fft_size: 0,
            guard: Guard::Cp,
            guard_len: 0,
            frame: &[],
            window_offset: 0,
            frame_start: 0,
        }
    }
}

/// `v` as a `usize` parameter.
pub(crate) fn count_value(v: usize) -> ParamValue {
    ParamValue::I64(i64::try_from(v).unwrap_or(i64::MAX))
}

impl ToLanesConfig<'_> {
    /// Samples of one symbol, `guard_len + fft_size`.
    pub const fn symbol_len(&self) -> usize {
        self.guard_len.saturating_add(self.fft_size)
    }

    /// Samples of one frame and its kept symbols (without a frame: one symbol).
    pub(crate) fn period(&self) -> (u64, u64) {
        if self.frame.is_empty() {
            return (self.symbol_len() as u64, 1);
        }
        self.frame.iter().fold((0u64, 0u64), |(len, kept), s| {
            (
                len.saturating_add(u64::from(s.len)),
                kept + u64::from(s.keep),
            )
        })
    }

    /// The steps of a frame; `None` without a frame pattern.
    pub fn steps_per_frame(&self) -> Option<usize> {
        let kept = self.frame.iter().filter(|s| s.keep).count();
        (!self.frame.is_empty()).then_some(kept)
    }

    /// The input that surely completes a step: the longest run of dropped samples between two
    /// symbols, and one symbol.
    pub fn min_input(&self) -> usize {
        self.longest_wait(false)
    }

    /// The most input between the ends of two symbols; with `references` the first symbol of every
    /// frame does not count as one.
    pub(crate) fn longest_wait(&self, references: bool) -> usize {
        if self.frame.is_empty() {
            return self.symbol_len();
        }
        let (mut run, mut longest) = (0usize, 0usize);
        // Twice, so that a run across the end of the frame counts whole.
        for _ in 0..2 {
            let mut reference = references;
            for s in self.frame {
                run = run.saturating_add(s.len as usize);
                if s.keep && !core::mem::take(&mut reference) {
                    longest = longest.max(run);
                    run = 0;
                }
            }
        }
        longest
    }

    /// Checks the sizes, the frame and the window.
    ///
    /// # Errors
    /// `InvalidParameter` for an `fft_size` that is not a power of two, for a
    /// `guard_len` beside `guard` `none` and for a frame without a kept segment, with a kept
    /// segment that is not one symbol long, with a segment of length 0 or above `2^31 - 1`, or
    /// with more than 65 536 kept symbols; `OutOfRange` for `fft_size`, `guard_len`,
    /// `window_offset` and `frame_start`.
    pub fn validate(&self) -> Result<()> {
        let invalid = |name, reason| Err(Error::InvalidParameter { name, reason });
        check_fft_size(self.fft_size)?;
        check_count("guard_len", self.guard_len, 0, self.fft_size)?;
        if self.guard == Guard::None && self.guard_len != 0 {
            return invalid("guard_len", "guard none has no guard interval");
        }
        self.check_window(self.window_offset)?;
        if i64::try_from(self.frame_start).is_err() {
            return Err(Error::OutOfRange {
                name: "frame_start",
                min: 0.0,
                max: i64::MAX as f64,
                got: self.frame_start as f64,
            });
        }
        for s in self.frame {
            if s.len == 0 || s.len >= KEEP {
                return invalid("frame", "a segment has 1 to 2147483647 samples");
            }
            if s.keep && s.len as usize != self.symbol_len() {
                return invalid(
                    "frame",
                    "a kept segment is one symbol of guard_len + fft_size samples",
                );
            }
        }
        match self.period().1 {
            0 => invalid("frame", "a frame keeps at least one symbol"),
            n if n <= MAX_SYMBOLS as u64 => Ok(()),
            _ => invalid("frame", "a frame keeps at most 65536 symbols"),
        }
    }

    fn check_window(&self, offset: i64) -> Result<()> {
        let min = -i64::try_from(self.guard_len).unwrap_or(i64::MAX);
        if (min..=0).contains(&offset) {
            Ok(())
        } else {
            Err(Error::OutOfRange {
                name: "window_offset",
                min: min as f64,
                max: 0.0,
                got: offset as f64,
            })
        }
    }

    /// Sets a parameter by its description name; checks kind and range. `frame` is a
    /// structured parameter (`WrongParamType`): assign the field.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "fft_size" => self.fft_size = value.as_usize()?,
            "guard" => self.guard = Guard::from_index(value.as_choice()?),
            "guard_len" => self.guard_len = value.as_usize()?,
            "window_offset" => self.window_offset = value.as_i64()?,
            "frame_start" => self.frame_start = value.as_i64()?.unsigned_abs(),
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter by its description name.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for `frame`, which has no [`ParamValue`].
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "fft_size" => Ok(count_value(self.fft_size)),
            "guard" => Ok(ParamValue::Choice(self.guard.index())),
            "guard_len" => Ok(count_value(self.guard_len)),
            "frame" => Err(Error::WrongParamType),
            "window_offset" => Ok(ParamValue::I64(self.window_offset)),
            "frame_start" => Ok(ParamValue::I64(
                i64::try_from(self.frame_start).unwrap_or(i64::MAX),
            )),
            _ => unknown(),
        }
    }
}

/// Steps of the output, counted from a reset.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StepCount {
    /// All of them.
    pub(crate) all: u64,
    /// Those whose tag has the frame-start bit.
    pub(crate) starts: u64,
}

/// Where the block stands in its input.
#[derive(Debug, Clone, Copy)]
enum Place {
    /// Between two segments, or in a dropped one.
    Skip {
        /// Samples to discard.
        left: u64,
    },
    /// `at` samples of a kept symbol are read; its window starts at `window`.
    Symbol {
        /// Samples of the symbol read so far.
        at: usize,
        /// First sample of the window.
        window: usize,
    },
}

/// Cuts a `C32` stream into symbols and writes the window of each as one step of a lane stream of
/// width `fft_size`, with its tag (see [`Lanes`]).
///
/// The sample that completes a window is read only when the output has room for the step, so no
/// finished step waits in the block. Storage: `fft_size` samples and the frame.
///
/// ```
/// use sdrk_blocks::{
///     AlignedBytes, ArenaStorage, Block, FrameSegment, LanesMut, ToLanesBlock, ToLanesConfig,
/// };
/// use sdrk_kernels::C32;
/// // A null symbol of 10 samples, then two symbols of 4 + 16 samples.
/// let symbol = FrameSegment { len: 20, keep: true };
/// let frame = [FrameSegment { len: 10, keep: false }, symbol, symbol];
/// let cfg = ToLanesConfig { fft_size: 16, guard_len: 4, frame: &frame, ..ToLanesConfig::default() };
/// let mut mem = AlignedBytes([0u8; 256]);
/// let mut arena = ArenaStorage::new(&mut mem.0);
/// let mut block = ToLanesBlock::new(&cfg, &mut arena)?;
/// let input: Vec<C32> = (0..50).map(|n| C32::new(n as f32, 0.0)).collect();
/// let (mut data, mut tags) = ([C32::default(); 32], [0; 2]);
/// let p = block.process(&input, LanesMut::new(&mut data, &mut tags, 16)?)?;
/// assert_eq!((p.consumed, p.produced), (50, 2));
/// assert_eq!((data[0].re, data[16].re), (14.0, 34.0)); // after the guard intervals
/// assert_eq!(tags, [0x8000_0000, 1]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ToLanesBlock<S: Storage> {
    fft_size: usize,
    guard: Guard,
    guard_len: usize,
    window_offset: i64,
    /// The value of the parameter `frame_start`, and that of the construction (`reset`).
    frame_start: u64,
    first_start: u64,
    pattern: Pattern<S>,
    min_input: usize,
    /// The first samples of a window that a call did not complete.
    held: S::Buf<C32>,
    place: Place,
    /// The segment that begins next.
    next: usize,
    /// Kept symbols of the current frame so far.
    symbol: u32,
    /// Samples read since the last reset, and the steps written, all and those that start a frame.
    read: u64,
    steps: StepCount,
    /// The input sample at which the pattern started last, and the steps before it.
    base: (u64, StepCount),
    /// The first sample and the first sample of the window of the symbol that was entered last,
    /// both counted as `read`; `None` after a restart of the pattern.
    entered: Option<(u64, u64)>,
}

impl<S: Storage> core::fmt::Debug for ToLanesBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ToLanesBlock")
            .field("fft_size", &self.fft_size)
            .field("guard_len", &self.guard_len)
            .field("window_offset", &self.window_offset)
            .field("place", &self.place)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> ToLanesBlock<S> {
    /// Creates the block; `config.frame` is copied.
    ///
    /// # Errors
    /// See [`ToLanesConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &ToLanesConfig<'_>, storage: &mut S) -> Result<Self> {
        config.validate()?;
        let held = storage.alloc::<C32>(config.fft_size)?;
        let pattern = Pattern::new(config, storage)?;
        let mut block = Self {
            fft_size: config.fft_size,
            guard: config.guard,
            guard_len: config.guard_len,
            window_offset: config.window_offset,
            frame_start: config.frame_start,
            first_start: config.frame_start,
            pattern,
            min_input: config.min_input(),
            held,
            place: Place::Skip { left: 0 },
            next: 0,
            symbol: 0,
            read: 0,
            steps: StepCount::default(),
            base: (0, StepCount::default()),
            entered: None,
        };
        block.reset();
        Ok(block)
    }

    /// Bytes of storage that [`ToLanesBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`ToLanesConfig::validate`].
    pub fn storage_bytes(config: &ToLanesConfig<'_>) -> Result<usize> {
        config.validate()?;
        let mut plan = Plan::default();
        plan.add::<C32>(config.fft_size)?;
        plan.add::<u32>(config.frame.len())?;
        Ok(plan.bytes())
    }

    /// The rate of the steps: `rate_in` times the kept symbols of a frame divided by its length.
    ///
    /// # Errors
    /// See [`ToLanesConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &ToLanesConfig<'_>, rate_in: Rate) -> Result<Rate> {
        config.validate()?;
        let (len, kept) = config.period();
        Ok(rate_in.scale(Ratio::new(kept, len)?)?)
    }

    /// The width of the output, `fft_size`.
    pub fn width(&self) -> usize {
        self.fft_size
    }

    /// Samples of a symbol with its guard interval.
    pub(crate) fn symbol_len(&self) -> usize {
        self.guard_len.saturating_add(self.fft_size)
    }

    /// The number of input samples read since the construction or the last reset: the smallest
    /// `frame_start` that is not yet in the past.
    pub fn position(&self) -> u64 {
        self.read
    }

    fn check_start(&self, start: u64) -> Result<()> {
        // The same value again changes nothing, also when the block has passed it.
        if start >= self.read || start == self.frame_start {
            Ok(())
        } else {
            Err(Error::OutOfRange {
                name: "frame_start",
                min: self.read as f64,
                max: i64::MAX as f64,
                got: start as f64,
            })
        }
    }

    /// Lets the pattern start at the input sample `start`, not before `self.read`.
    fn start_at(&mut self, start: u64) {
        self.frame_start = start;
        self.place = Place::Skip {
            left: start.saturating_sub(self.read),
        };
        self.next = 0;
        self.symbol = 0;
        self.base = (start, self.steps);
        self.entered = None;
    }

    /// Enters the segment that begins next.
    fn enter(&mut self) {
        let (segment, first) = self.pattern.enter(&mut self.next);
        if first {
            self.symbol = 0;
        }
        self.place = if segment.keep {
            // `-guard_len <= window_offset <= 0`.
            let early = usize::try_from(self.window_offset.unsigned_abs()).unwrap_or(0);
            let window = self.guard_len.saturating_sub(early);
            self.entered = Some((self.read, self.read.saturating_add(window as u64)));
            Place::Symbol { at: 0, window }
        } else {
            Place::Skip {
                left: u64::from(segment.len),
            }
        };
    }

    /// The tag of the symbol in progress.
    fn tag(&self) -> u32 {
        match self.symbol {
            _ if !self.pattern.is_frame() => 0,
            0 => LANE_TAG_FRAME_START,
            i => i,
        }
    }

    /// The steps before the first one that holds the input sample `rel_in`
    /// ([`Block::map_index`]).
    pub(crate) fn map_steps(&self, rel_in: u64) -> StepCount {
        let (start, before) = self.base;
        let since = rel_in.saturating_sub(start);
        let mut all = self.pattern.symbols_within(since, self.window_end());
        // The symbol in progress keeps its window when `window_offset` changes.
        if let Some((from, window)) = self.entered
            && let Some(n) = rel_in.checked_sub(from)
            && n < self.symbol_len() as u64
        {
            let ended = rel_in >= window.saturating_add(self.fft_size as u64);
            all = all.saturating_sub(u64::from(n >= self.window_end())) + u64::from(ended);
        }
        let starts = if self.pattern.is_frame() {
            all.div_ceil(self.pattern.period().1.max(1))
        } else {
            0
        };
        StepCount {
            all: before.all.saturating_add(all),
            starts: before.starts.saturating_add(starts),
        }
    }

    /// The input sample at which the symbol of step `step` starts, its guard interval included.
    pub(crate) fn step_start(&self, step: u64) -> Option<u64> {
        let (start, before) = self.base;
        start.checked_add(self.pattern.symbol_start(step.saturating_sub(before.all))?)
    }

    /// The step of the symbol `n` of those that are not the first one of their frame, for the
    /// symbols from the last start of the pattern on.
    pub(crate) fn step_behind_references(&self, n: u64) -> Option<u64> {
        let before = self.base.1;
        let n = n.saturating_sub(before.all.saturating_sub(before.starts));
        let kept = self.pattern.period().1;
        let data = kept.saturating_sub(1).max(1);
        let step = (n / data).checked_mul(kept)?.checked_add(1 + n % data)?;
        before.all.checked_add(step)
    }

    /// The samples of a symbol up to the end of a window that `window_offset` places.
    fn window_end(&self) -> u64 {
        self.symbol_len()
            .saturating_sub(usize::try_from(self.window_offset.unsigned_abs()).unwrap_or(0))
            as u64
    }
}

impl<S: Storage> Block for ToLanesBlock<S> {
    type In = C32;
    type Out = Lanes<C32>;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], mut output: LanesMut<'_, C32>) -> Result<Progress> {
        let n = self.fft_size;
        if output.width() != n {
            return Err(Error::Core(sdrk_core::Error::LengthMismatch {
                expected: n,
                got: output.width(),
            }));
        }
        let room = output.steps();
        let (mut pos, mut done) = (0usize, 0usize);
        loop {
            let rest = tail(input, pos)?;
            let taken = match self.place {
                Place::Skip { left: 0 } => {
                    if rest.is_empty() {
                        break;
                    }
                    self.enter();
                    continue;
                }
                Place::Skip { left } => {
                    let k = usize::try_from(left).unwrap_or(usize::MAX).min(rest.len());
                    self.place = Place::Skip {
                        left: left - k as u64,
                    };
                    k
                }
                Place::Symbol { at, window } => {
                    let end = window + n;
                    let len = self.guard_len + n;
                    let k = if at < window {
                        rest.len().min(window - at)
                    } else if at < end {
                        let filled = at - window;
                        let mut k = rest.len().min(end - at);
                        let step = if k == end - at && done < room {
                            output.step_and_tag_mut(done)
                        } else {
                            None
                        };
                        if let Some((step, tag)) = step {
                            // The window is complete: what earlier calls held, then the input.
                            let held = head(self.held.as_ref(), filled)?;
                            head_mut(step, filled)?.copy_from_slice(held);
                            super::tail_mut(step, filled)?.copy_from_slice(head(rest, k)?);
                            *tag = self.tag();
                            done += 1;
                            self.steps.all = self.steps.all.saturating_add(1);
                            let starts = u64::from(*tag & LANE_TAG_FRAME_START != 0);
                            self.steps.starts = self.steps.starts.saturating_add(starts);
                            self.symbol = self.symbol.saturating_add(1);
                        } else {
                            // The last sample stays in the input until there is room.
                            k = k.min(end - at - 1);
                            let held = super::tail_mut(self.held.as_mut(), filled)?;
                            head_mut(held, k)?.copy_from_slice(head(rest, k)?);
                        }
                        k
                    } else {
                        rest.len().min(len - at)
                    };
                    self.place = if at + k == len {
                        Place::Skip { left: 0 }
                    } else {
                        Place::Symbol { at: at + k, window }
                    };
                    k
                }
            };
            if taken == 0 {
                break;
            }
            pos += taken;
            self.read = self.read.saturating_add(taken as u64);
        }
        Ok(Progress {
            consumed: pos,
            produced: done,
        })
    }

    fn timing(&self) -> BlockTiming {
        let (len, kept) = self.pattern.period();
        BlockTiming {
            ratio: Ratio::new(kept, len).unwrap_or(Ratio::ONE),
            kind: self.pattern.ratio_kind(),
            delay: Delay::ZERO,
        }
    }

    /// Starts the input count at 0 again with the `frame_start` of the construction: one that was
    /// written since counted from the start before.
    fn reset(&mut self) {
        self.read = 0;
        self.steps = StepCount::default();
        self.start_at(self.first_start);
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        self.check_param(name, &value)?;
        match name {
            "window_offset" => self.window_offset = value.as_i64()?,
            "frame_start" => {
                let start = value.as_i64()?.unsigned_abs();
                if start != self.frame_start {
                    self.start_at(start);
                }
            }
            _ => return unknown(),
        }
        Ok(())
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        ToLanesConfig {
            fft_size: self.fft_size,
            guard: self.guard,
            guard_len: self.guard_len,
            frame: &[],
            window_offset: self.window_offset,
            frame_start: self.frame_start,
        }
        .get(name)
    }

    fn check_param(&self, name: &str, value: &ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        check_runtime(p, value)?;
        match p.name {
            "window_offset" => ToLanesConfig {
                fft_size: self.fft_size,
                guard_len: self.guard_len,
                ..ToLanesConfig::default()
            }
            .check_window(value.as_i64()?),
            "frame_start" => self.check_start(value.as_i64()?.unsigned_abs()),
            _ => Ok(()),
        }
    }

    fn min_input(&self) -> usize {
        self.min_input
    }

    /// The windows complete within the first `rel_in` samples, so that the step after them is the
    /// first that holds sample `rel_in`.
    fn map_index(&self, rel_in: u64) -> u64 {
        self.map_steps(rel_in).all
    }

    /// The start of the symbol of the step.
    fn input_position(&self, rel_out: u64) -> Option<Delay> {
        Delay::new(self.step_start(rel_out)?, 1).ok()
    }
}
