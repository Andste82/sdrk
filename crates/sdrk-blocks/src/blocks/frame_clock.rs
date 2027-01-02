//! `frame_clock`: the frames of a transmission counted from their start packets, with a flywheel
//! for the ones that are missing.

use core::fmt::Write as _;
use core::marker::PhantomData;

use sdrk_kernels::{Delay, Progress, Ratio, RatioKind};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::{check_count, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, ParamShape, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// The most counters of a [`FrameClockConfig`].
pub const FRAME_CLOCK_COUNTERS_MAX: usize = 4;
/// The most bytes of the name of a counter.
pub const FRAME_CLOCK_NAME_MAX: usize = 24;

/// The longest period.
const PERIOD_MAX: f64 = 1e12;
/// A start further from its expected place than this part of the period begins a new grid.
const GRID_PART: f64 = 1.0 / 8.0;
/// The starts over which the grid averages.
const AVERAGE: f64 = 16.0;

/// Description of the `frame_clock` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "frame_clock",
    summary: "Counts the frames of a transmission from their start packets and fills the gaps.",
    details: "Reads packets whose index is the start of a frame and writes one packet of JSON text \
        per period: frame (the number of the frame since the first start), count (the counter, if \
        there are counters), each counter by its name, and predicted. For a frame without a start \
        packet predicted is true and the index is the expected start, the average of the grid of \
        the last 16 starts; else the index is that of the start packet. The counters are the \
        digits of one number, the last one the fastest, each from 0 to its modulo less 1; the \
        number grows by step per period. The runtime parameter count sets it for the last frame \
        written, for example from a field that the frame carries. After more than max_misses \
        missing frames, or a start more than an eighth of a period beside the grid, a packet with \
        lost true follows and the grid begins anew at the start; the counters go on by the periods \
        in between. Pitfall: time is known from the packets only, so the packets of missing \
        frames leave when the next start arrives. Cost: 20 per packet.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Packets],
        description: "The frame starts; only the index is read.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "One packet of JSON text per frame, and the events.",
    }],
    params: &[
        ParamDesc {
            name: "period",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: 1.0,
                max: PERIOD_MAX,
                default: None,
            },
            typical: "the length of a transmission frame",
            mutability: Mutability::Build,
            description: "The samples of a frame, in the unit of the packet index.",
        },
        ParamDesc {
            name: "counters",
            unit: Unit::None,
            kind: ParamKind::Structured(ParamShape::Counters),
            typical: "empty by default; the counters of the transmission, the slowest first",
            mutability: Mutability::Build,
            description: "The counters, at most 4, as a list of name and modulo.",
        },
        ParamDesc {
            name: "step",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: 65_536,
                default: Some(1),
            },
            typical: "1; the units that a frame counts",
            mutability: Mutability::Build,
            description: "The counter grows by this number per period.",
        },
        ParamDesc {
            name: "max_misses",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 0,
                max: 1000,
                default: Some(10),
            },
            typical: "10",
            mutability: Mutability::Runtime,
            description: "The most missing frames in a row that the block fills.",
        },
        ParamDesc {
            name: "count",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 0,
                max: i64::MAX,
                default: Some(0),
            },
            typical: "the count that the last frame carried",
            mutability: Mutability::Runtime,
            description: "The counter of the last frame written, or of the first one before it; \
                taken modulo the product of the counters.",
        },
    ],
    required: &["period"],
};

/// A counter of a [`FrameClockConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counter<'a> {
    /// The name of its field: lowercase letters, digits and `_`, at most
    /// [`FRAME_CLOCK_NAME_MAX`] bytes.
    pub name: &'a str,
    /// It counts from 0 to `modulo - 1`.
    pub modulo: u32,
}

/// Configuration of [`FrameClockBlock`].
///
/// ```
/// use sdrk_blocks::{Counter, FrameClockConfig, ParamValue};
/// let counters = [Counter { name: "high", modulo: 20 }, Counter { name: "low", modulo: 250 }];
/// let mut cfg = FrameClockConfig { period: 1000.0, counters: &counters, ..FrameClockConfig::default() };
/// cfg.set("step", ParamValue::I64(4))?;
/// cfg.validate()?;
/// assert!(FrameClockConfig::default().validate().is_err()); // no period
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameClockConfig<'a> {
    /// The samples of a frame; no default.
    pub period: f64,
    /// The counters, the slowest first.
    pub counters: &'a [Counter<'a>],
    /// The units per frame.
    pub step: u32,
    /// The most missing frames in a row.
    pub max_misses: u32,
    /// The counter of the first frame.
    pub count: u64,
}

impl Default for FrameClockConfig<'_> {
    fn default() -> Self {
        Self {
            period: 0.0,
            counters: &[],
            step: 1,
            max_misses: 10,
            count: 0,
        }
    }
}

impl FrameClockConfig<'_> {
    /// Checks the ranges and the counters.
    ///
    /// # Errors
    /// `OutOfRange` of `period`, `step` or `max_misses`; `InvalidParameter` (`counters`) for more
    /// than 4, a name that is no field name, is taken or is too long, or a modulo of 0.
    pub fn validate(&self) -> Result<()> {
        if !(1.0..=PERIOD_MAX).contains(&self.period) {
            return Err(Error::OutOfRange {
                name: "period",
                min: 1.0,
                max: PERIOD_MAX,
                got: self.period,
            });
        }
        check_count("step", self.step as usize, 1, 65_536)?;
        check_count("max_misses", self.max_misses as usize, 0, 1000)?;
        let invalid = |reason| {
            Err(Error::InvalidParameter {
                name: "counters",
                reason,
            })
        };
        if self.counters.len() > FRAME_CLOCK_COUNTERS_MAX {
            return invalid("at most 4 counters");
        }
        for (i, c) in self.counters.iter().enumerate() {
            let word = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_';
            if c.name.is_empty()
                || c.name.len() > FRAME_CLOCK_NAME_MAX
                || !c.name.bytes().all(word)
                || ["frame", "count", "predicted", "lost"].contains(&c.name)
                || self.counters.iter().take(i).any(|d| d.name == c.name)
            {
                return invalid("a counter needs a field name of its own");
            }
            if c.modulo == 0 {
                return invalid("a counter needs a modulo of at least 1");
            }
        }
        Ok(())
    }

    /// Sets a parameter by its description name; checks kind and range. `counters` is a
    /// structured parameter (`WrongParamType`): assign the field.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        if p.name == "period" {
            self.period = value.as_f64()?;
            return Ok(());
        }
        let v = value.as_i64()?.unsigned_abs();
        match p.name {
            "step" => self.step = v as u32,
            "max_misses" => self.max_misses = v as u32,
            "count" => self.count = v,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for `counters`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "period" => Ok(ParamValue::F64(self.period)),
            "counters" => Err(Error::WrongParamType),
            "step" => Ok(ParamValue::I64(i64::from(self.step))),
            "max_misses" => Ok(ParamValue::I64(i64::from(self.max_misses))),
            "count" => Ok(ParamValue::I64(
                i64::try_from(self.count).unwrap_or(i64::MAX),
            )),
            _ => unknown(),
        }
    }
}

/// A counter in the block: its name in the first `len` bytes.
#[derive(Debug, Clone, Copy)]
struct Digit {
    name: [u8; FRAME_CLOCK_NAME_MAX],
    len: usize,
    modulo: u64,
}

impl Digit {
    const NONE: Self = Self {
        name: [0; FRAME_CLOCK_NAME_MAX],
        len: 0,
        modulo: 1,
    };

    fn new(c: &Counter<'_>) -> Self {
        let mut d = Self {
            modulo: u64::from(c.modulo),
            len: c.name.len(),
            ..Self::NONE
        };
        for (to, from) in d.name.iter_mut().zip(c.name.bytes()) {
            *to = from;
        }
        d
    }

    fn name(&self) -> &str {
        let bytes = self.name.get(..self.len).unwrap_or_default();
        core::str::from_utf8(bytes).unwrap_or_default()
    }
}

/// The grid of the frame starts.
#[derive(Debug, Clone, Copy)]
struct Grid {
    /// The averaged start of the last frame.
    at: f64,
    /// The starts that it averages.
    starts: f64,
    frame: u64,
}

/// What a start does.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Step {
    /// The start of a frame that is already written.
    Repeated,
    /// `missing` frames before it, then the frame.
    Next { missing: u32 },
    /// `missing` frames, the event, then the first frame of a new grid, `periods` behind the last.
    Lost { missing: u32, periods: u64 },
}

/// Frame counter with a flywheel: frame-start [`Packets`] in, [`Packets`] of JSON text out.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, FrameClockBlock, FrameClockConfig, Packet};
/// use sdrk_proto::PacketFlags;
/// let cfg = FrameClockConfig { period: 100.0, ..FrameClockConfig::default() };
/// let mut b = FrameClockBlock::new(&cfg, &mut ArenaStorage::new(&mut []))?;
/// // The frame at 200 has no start.
/// let starts = [0, 100, 300].map(|i| Packet::new(i, PacketFlags::NONE, &[]).unwrap());
/// let mut out = [Packet::default(); 8];
/// let p = b.process(&starts, &mut out)?;
/// assert_eq!((p.consumed, p.produced), (3, 4));
/// assert_eq!(out[2].index, 200);
/// assert_eq!(out[2].data(), br#"{"frame":2,"predicted":true}"#);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct FrameClockBlock<S: Storage> {
    period: f64,
    digits: [Digit; FRAME_CLOCK_COUNTERS_MAX],
    counters: usize,
    /// The product of the modulos, 0 without counters.
    range: u64,
    step: u64,
    max_misses: u32,
    first_count: u64,
    count: u64,
    grid: Option<Grid>,
    /// Packets of the first start of the input that are written, and what that start does, fixed
    /// before the first of them.
    written: u32,
    step_of: Option<Step>,
    /// The periods since the grid that `count` has gone on for these packets.
    counted: u64,
    _storage: PhantomData<fn() -> S>,
}

impl<S: Storage> FrameClockBlock<S> {
    /// Creates the block; it needs no storage.
    ///
    /// # Errors
    /// As [`FrameClockConfig::validate`].
    pub fn new(config: &FrameClockConfig<'_>, _storage: &mut S) -> Result<Self> {
        config.validate()?;
        let mut digits = [Digit::NONE; FRAME_CLOCK_COUNTERS_MAX];
        for (d, c) in digits.iter_mut().zip(config.counters) {
            *d = Digit::new(c);
        }
        let range = (config.counters.iter()).try_fold(1u64, |n, c| n.checked_mul(c.modulo.into()));
        let range = range
            .filter(|n| i64::try_from(*n).is_ok())
            .ok_or(Error::InvalidParameter {
                name: "counters",
                reason: "the product of the modulos is at most 2^63",
            })?;
        let mut block = Self {
            period: config.period,
            digits,
            counters: config.counters.len(),
            range: if config.counters.is_empty() { 0 } else { range },
            step: u64::from(config.step),
            max_misses: config.max_misses,
            first_count: 0,
            count: 0,
            grid: None,
            written: 0,
            step_of: None,
            counted: 0,
            _storage: PhantomData,
        };
        block.set_count(config.count);
        Ok(block)
    }

    /// Exact bytes of storage the block needs (zero).
    ///
    /// # Errors
    /// As [`FrameClockConfig::validate`].
    pub fn storage_bytes(config: &FrameClockConfig<'_>) -> Result<usize> {
        config.validate()?;
        Ok(Plan::default().bytes())
    }

    /// The counter of the last frame written (the parameter `count`).
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Sets the counter of the last frame written, or of the first one before it.
    pub fn set_count(&mut self, count: u64) {
        self.count = count.checked_rem(self.range).unwrap_or(0);
        if self.grid.is_none() {
            self.first_count = self.count;
        }
    }

    /// The frames from the last one written to the one that `index` lies in, rounded to the
    /// nearest start; `None` before the first start.
    pub fn periods_to(&self, index: u64) -> Option<i64> {
        let g = self.grid?;
        Some(libm::round((index as f64 - g.at) / self.period) as i64)
    }

    fn plan(&self, g: Grid, index: u64) -> Step {
        let ahead = (index as f64 - g.at) / self.period;
        let periods = libm::round(ahead).max(0.0);
        let on_grid = libm::fabs(ahead - periods) <= GRID_PART;
        if on_grid && periods < 1.0 {
            return Step::Repeated;
        }
        let missing = (periods - 1.0).clamp(0.0, 1e6) as u32;
        if on_grid && missing <= self.max_misses {
            return Step::Next { missing };
        }
        Step::Lost {
            missing: if on_grid {
                self.max_misses
            } else {
                missing.min(self.max_misses)
            },
            periods: periods.max(1.0) as u64,
        }
    }

    /// The counter `periods` frames behind the last start.
    fn count_after(&self, periods: u64) -> u64 {
        let periods = periods.saturating_sub(self.counted);
        if self.range == 0 {
            return 0;
        }
        let steps = u128::from(periods) * u128::from(self.step) + u128::from(self.count);
        (steps % u128::from(self.range)) as u64
    }

    fn packet(&self, index: u64, frame: u64, count: u64, predicted: bool) -> Result<Packet> {
        let mut j = JsonBuf::new();
        let mut write = || -> core::fmt::Result {
            write!(j, "{{\"frame\":{frame}")?;
            let digits = self.digits.get(..self.counters).unwrap_or_default();
            if !digits.is_empty() {
                write!(j, ",\"count\":{count}")?;
            }
            let mut unit = self.range;
            let mut rest = count;
            for d in digits {
                unit = unit.checked_div(d.modulo).unwrap_or(1).max(1);
                write!(j, ",\"{}\":{}", d.name(), rest / unit)?;
                rest %= unit;
            }
            write!(j, ",\"predicted\":{predicted}}}")
        };
        write().map_err(|_| Error::Core(sdrk_core::Error::Internal("frame_clock text")))?;
        Ok(Packet::new(index, PacketFlags::NONE, j.as_bytes())?)
    }

    /// The missing frames before the start in progress.
    fn missing(&self) -> u64 {
        match self.step_of {
            Some(Step::Next { missing } | Step::Lost { missing, .. }) => missing.into(),
            _ => 0,
        }
    }

    /// The number of packets of the start in progress: none when its frame is written already.
    fn packets(&self) -> u32 {
        match self.step_of {
            None => 1,
            Some(Step::Repeated) => 0,
            Some(Step::Next { missing }) => missing + 1,
            Some(Step::Lost { missing, .. }) => missing + 2,
        }
    }

    /// The packet `i` of the start at `index`.
    fn nth(&self, index: u64, i: u32) -> Result<Packet> {
        let (Some(g), Some(step)) = (self.grid, self.step_of) else {
            return self.packet(index, 0, self.count, false);
        };
        let (missing, lost) = match step {
            Step::Repeated => (0, None),
            Step::Next { missing } => (missing, None),
            Step::Lost { missing, periods } => (missing, Some(periods)),
        };
        if i < missing {
            let k = u64::from(i) + 1;
            let at = libm::round(g.at + k as f64 * self.period).max(0.0) as u64;
            self.packet(at, g.frame.saturating_add(k), self.count_after(k), true)
        } else if lost.is_some() && i == missing {
            Ok(Packet::new(index, PacketFlags::NONE, b"{\"lost\":true}")?)
        } else {
            let periods = lost.unwrap_or(u64::from(missing) + 1);
            self.packet(
                index,
                g.frame.saturating_add(periods),
                self.count_after(periods),
                false,
            )
        }
    }

    /// Moves the grid to the start at `index`, whose packets are written.
    fn advance(&mut self, index: u64) {
        let at = index as f64;
        let Some(g) = self.grid else {
            self.grid = Some(Grid {
                at,
                starts: 1.0,
                frame: 0,
            });
            return;
        };
        let (periods, next) = match self.step_of.unwrap_or(Step::Repeated) {
            Step::Repeated => return,
            Step::Next { missing } => {
                let periods = u64::from(missing) + 1;
                let starts = (g.starts + 1.0).min(AVERAGE);
                let expected = g.at + periods as f64 * self.period;
                (periods, (expected + (at - expected) / starts, starts))
            }
            Step::Lost { periods, .. } => (periods, (at, 1.0)),
        };
        self.count = self.count_after(periods);
        self.counted = 0;
        self.grid = Some(Grid {
            at: next.0,
            starts: next.1,
            frame: g.frame.saturating_add(periods),
        });
    }
}

impl<S: Storage> Block for FrameClockBlock<S> {
    type In = Packets;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[Packet], output: &mut [Packet]) -> Result<Progress> {
        let (mut consumed, mut produced) = (0, 0);
        for start in input {
            if self.step_of.is_none() {
                self.step_of = self.grid.map(|g| self.plan(g, start.index));
            }
            while self.written < self.packets() {
                let Some(slot) = output.get_mut(produced) else {
                    return Ok(Progress { consumed, produced });
                };
                *slot = self.nth(start.index, self.written)?;
                produced += 1;
                self.written += 1;
                if u64::from(self.written) <= self.missing() {
                    let periods = u64::from(self.written);
                    self.count = self.count_after(periods);
                    self.counted = periods;
                }
            }
            self.advance(start.index);
            self.written = 0;
            self.step_of = None;
            consumed += 1;
        }
        Ok(Progress { consumed, produced })
    }

    /// The missing frames, the event and the frame of a start.
    fn timing(&self) -> BlockTiming {
        let most = Ratio::new(u64::from(self.max_misses) + 2, 1).unwrap_or(Ratio::ONE);
        BlockTiming {
            ratio: most,
            kind: RatioKind::Packets {
                max_per_input: most,
            },
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.grid = None;
        self.count = self.first_count;
        self.written = 0;
        self.step_of = None;
        self.counted = 0;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        runtime_param(&DESCRIPTION, name, &value)?;
        let v = value.as_i64()?.unsigned_abs();
        match name {
            "max_misses" => self.max_misses = v as u32,
            _ => self.set_count(v),
        }
        Ok(())
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        FrameClockConfig {
            period: self.period,
            counters: &[],
            step: self.step as u32,
            max_misses: self.max_misses,
            count: self.count,
        }
        .get(name)
    }

    fn min_input(&self) -> usize {
        1
    }
}
