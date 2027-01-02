//! `field_demux`: the fields of every frame of a stream of soft bits, the frame starts given by
//! packets beside the stream.

use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::Packet;

use super::{check_count, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, ParamShape, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Clocked, Packets};
use crate::storage::{Plan, Storage};

/// The most fields of a [`FieldDemuxConfig`].
pub const FIELD_DEMUX_FIELDS_MAX: usize = 64;
/// The longest frame.
const PERIOD_MAX: usize = 1 << 30;

/// Description of the `field_demux` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "field_demux",
    summary: "Cuts fields out of every frame of a stream of soft bits.",
    details: "Reads frames of period soft bits and passes the bits of its fields, one field after \
        the other; the other bits are dropped. Port b gives the frame starts: every packet marks \
        the input sample of its index as the first bit of a frame, as the output tags of \
        ofdm_demod does. The bits before the first start are dropped; behind a frame the next \
        one begins at once, with or without a packet. A start inside a frame cuts it: the \
        missing bits of its fields leave as 0.0 (an erasure), so every frame gives the same \
        number of bits and a decoder behind the block keeps its block boundaries. fields lists the \
        fields in the order of their offsets, each with a name, its offset and length in the \
        frame and every: it is taken from every n-th frame, counted from the first start and anew from a start that cuts a frame. The runtime \
        parameter offset moves all fields, and length, if not 0, replaces their lengths: with \
        one field at the start of each part of a frame they select a sub-channel. A change \
        takes the next frame. Readings: frames (begun), cut (frames cut short). Pitfall: a \
        change of length changes the bits per frame; the decoder behind the block needs the new \
        block length at the same frame. Cost: 1 per input sample.",
    inputs: &[
        PortDesc {
            name: "a",
            types: &[PortType::F32],
            description: "The soft bits.",
        },
        PortDesc {
            name: "b",
            types: &[PortType::Packets],
            description: "The frame starts: packets with the index of the first bit of a frame.",
        },
    ],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::F32],
        description: "The soft bits of the fields.",
    }],
    params: &[
        ParamDesc {
            name: "period",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 1,
                max: PERIOD_MAX as i64,
                default: None,
            },
            typical: "the soft bits of a transmission frame",
            mutability: Mutability::Build,
            description: "Soft bits per frame.",
        },
        ParamDesc {
            name: "fields",
            unit: Unit::None,
            kind: ParamKind::Structured(ParamShape::FrameFields),
            typical: "one field or one per part of the frame",
            mutability: Mutability::Build,
            description: "The fields, in the order of their offsets and without overlap.",
        },
        ParamDesc {
            name: "offset",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 0,
                max: PERIOD_MAX as i64,
                default: Some(0),
            },
            typical: "0; the start of a sub-channel in its part of the frame",
            mutability: Mutability::Runtime,
            description: "Soft bits added to the offset of every field.",
        },
        ParamDesc {
            name: "length",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 0,
                max: PERIOD_MAX as i64,
                default: Some(0),
            },
            typical: "0 (off); the size of a sub-channel",
            mutability: Mutability::Runtime,
            description: "The length of every field instead of its own; 0: its own.",
        },
    ],
    required: &["period", "fields"],
};

/// A field of a frame ([`FieldDemuxConfig`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameField<'a> {
    /// The name, for the reader of a flow: not empty, no other field has it.
    pub name: &'a str,
    /// The first soft bit of the field in the frame.
    pub offset: usize,
    /// The number of soft bits, at least 1.
    pub length: usize,
    /// The field is taken from every `every`-th frame, the first one included; at least 1.
    pub every: u32,
}

/// Configuration of [`FieldDemuxBlock`].
///
/// ```
/// use sdrk_blocks::{FieldDemuxConfig, FrameField};
/// let field = |name, offset| FrameField { name, offset, length: 10, every: 1 };
/// let fields = [field("first", 0), field("second", 50)];
/// let cfg = FieldDemuxConfig { period: 100, fields: &fields, ..FieldDemuxConfig::default() };
/// cfg.validate()?;
/// // 20 of 100 bits.
/// let rate = sdrk_kernels::Rate::hz(1000)?;
/// assert_eq!(cfg.rate_out(rate)?, sdrk_kernels::Rate::hz(200)?);
/// assert!(FieldDemuxConfig { offset: 45, ..cfg }.validate().is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FieldDemuxConfig<'a> {
    /// Soft bits per frame; no default.
    pub period: usize,
    /// The fields in the order of their offsets.
    pub fields: &'a [FrameField<'a>],
    /// Added to the offset of every field.
    pub offset: usize,
    /// The length of every field instead of its own, 0: its own.
    pub length: usize,
}

/// A field in the storage: offset, length, every.
type Slot = [u64; 3];

fn slot(f: &FrameField<'_>) -> Slot {
    [f.offset as u64, f.length as u64, u64::from(f.every)]
}

/// The runtime part of the configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window {
    offset: u64,
    length: u64,
}

impl Window {
    /// The start and the end of a field in the frame.
    fn range(self, s: &Slot) -> (u64, u64) {
        let start = s[0].saturating_add(self.offset);
        let length = if self.length == 0 { s[1] } else { self.length };
        (start, start.saturating_add(length))
    }

    /// The fields lie in the frame one behind the other.
    fn check(self, slots: impl Iterator<Item = Slot>, period: u64) -> Result<()> {
        let mut free = 0;
        for s in slots {
            let (start, end) = self.range(&s);
            if start < free {
                return Err(invalid("the fields overlap or are not in order"));
            }
            if end > period {
                return Err(invalid("a field ends behind the frame"));
            }
            free = end;
        }
        Ok(())
    }
}

const fn invalid(reason: &'static str) -> Error {
    Error::InvalidParameter {
        name: "fields",
        reason,
    }
}

impl FieldDemuxConfig<'_> {
    const fn window(&self) -> Window {
        Window {
            offset: self.offset as u64,
            length: self.length as u64,
        }
    }

    /// Checks the frame and its fields.
    ///
    /// # Errors
    /// `OutOfRange` of `period`, `offset` or `length`; `InvalidParameter` (`fields`) for no or
    /// too many fields, an empty or repeated name, a length or `every` of 0, an overlap, a wrong
    /// order, or an end behind the frame.
    pub fn validate(&self) -> Result<()> {
        check_count("period", self.period, 1, PERIOD_MAX)?;
        check_count("offset", self.offset, 0, PERIOD_MAX)?;
        check_count("length", self.length, 0, PERIOD_MAX)?;
        if self.fields.is_empty() || self.fields.len() > FIELD_DEMUX_FIELDS_MAX {
            return Err(invalid("1 to 64 fields"));
        }
        for (i, f) in self.fields.iter().enumerate() {
            if f.length == 0 || f.every == 0 || f.offset > PERIOD_MAX || f.length > PERIOD_MAX {
                return Err(invalid("a field needs a length and an every of at least 1"));
            }
            if f.name.is_empty() || self.fields.iter().take(i).any(|g| g.name == f.name) {
                return Err(invalid("a field needs a name of its own"));
            }
        }
        self.window()
            .check(self.fields.iter().map(slot), self.period as u64)
    }

    /// The soft bits of the fields per input soft bit, over many frames.
    fn ratio(&self) -> Result<Ratio> {
        // The frames after which every field has the same phase again, as long as it is small.
        let mut cycle = 1u64;
        for f in self.fields {
            let every = u64::from(f.every);
            let (mut a, mut b) = (cycle, every);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            cycle = cycle
                .checked_mul(every / a.max(1))
                .filter(|c| *c <= 1 << 24)
                .ok_or(invalid("the common period of the every is too long"))?;
        }
        let window = self.window();
        let bits = self.fields.iter().fold(0u64, |n, f| {
            let (start, end) = window.range(&slot(f));
            n.saturating_add((end - start).saturating_mul(cycle / u64::from(f.every)))
        });
        Ok(Ratio::new(bits, cycle.saturating_mul(self.period as u64))?)
    }

    /// The nominal rate of the output.
    ///
    /// # Errors
    /// As [`FieldDemuxConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(&self, rate_in: Rate) -> Result<Rate> {
        self.validate()?;
        Ok(rate_in.scale(self.ratio()?)?)
    }

    /// Sets a parameter by its description name; checks kind and range. `fields` is a structured
    /// parameter (`WrongParamType`): assign the field.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        let v = usize::try_from(value.as_i64()?).map_err(|_| Error::WrongParamType)?;
        match p.name {
            "period" => self.period = v,
            "offset" => self.offset = v,
            "length" => self.length = v,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for `fields`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        value_of(name, self.period as u64, self.window())
    }
}

fn value_of(name: &str, period: u64, window: Window) -> Result<ParamValue> {
    match name {
        "period" => Ok(ParamValue::I64(period.cast_signed())),
        "offset" => Ok(ParamValue::I64(window.offset.cast_signed())),
        "length" => Ok(ParamValue::I64(window.length.cast_signed())),
        "fields" => Err(Error::WrongParamType),
        _ => unknown(),
    }
}

/// The frame in progress.
#[derive(Debug, Clone, Copy)]
struct Current {
    /// The input sample of its first bit.
    start: u64,
    /// The frames since the start that began the count: the first one, or one that cut a frame.
    number: u64,
    /// The bits of its fields that are written.
    written: u64,
    /// A new start has cut it: only erasures follow.
    cut: bool,
}

/// Field demultiplexer: `f32` soft bits with frame-start [`Packets`] in, the soft bits of the
/// fields out.
///
/// A start must be at hand with the soft bit it names; a start before the bits already read is
/// dropped.
///
/// ```
/// use sdrk_blocks::{
///     ArenaStorage, Block, FieldDemuxBlock, FieldDemuxConfig, FrameField, Packet,
/// };
/// use sdrk_proto::PacketFlags;
/// let fields = [FrameField { name: "head", offset: 1, length: 2, every: 1 }];
/// let cfg = FieldDemuxConfig { period: 5, fields: &fields, ..FieldDemuxConfig::default() };
/// let mut mem = [0u8; 64];
/// let mut b = FieldDemuxBlock::new(&cfg, &mut ArenaStorage::new(&mut mem))?;
/// let soft: [f32; 13] = core::array::from_fn(|i| i as f32);
/// let start = [Packet::new(3, PacketFlags::NONE, &[])?];
/// let mut out = [0.0; 8];
/// let p = b.process((&soft, &start), &mut out)?;
/// assert_eq!((p.consumed, p.produced, b.consumed_packets()), (13, 4, 1));
/// assert_eq!(out[..4], [4.0, 5.0, 9.0, 10.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct FieldDemuxBlock<S: Storage> {
    fields: S::Buf<Slot>,
    period: u64,
    /// The window of the frame in progress and the one set last.
    window: Window,
    next: Window,
    ratio: Ratio,
    min_input: usize,
    /// Input samples read.
    pos: u64,
    /// Output samples written.
    produced: u64,
    current: Option<Current>,
    /// The index of the first sample in the packets of port b.
    origin: u64,
    taken: usize,
    frames: u64,
    cuts: u64,
}

impl<S: Storage> core::fmt::Debug for FieldDemuxBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FieldDemuxBlock")
            .field("period", &self.period)
            .field("window", &self.window)
            .field("current", &self.current)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> FieldDemuxBlock<S> {
    /// Creates the block.
    ///
    /// # Errors
    /// As [`FieldDemuxConfig::validate`]; `Storage` if `storage` is too small.
    pub fn new(config: &FieldDemuxConfig<'_>, storage: &mut S) -> Result<Self> {
        config.validate()?;
        let mut fields = storage.alloc::<Slot>(config.fields.len())?;
        for (s, f) in fields.as_mut().iter_mut().zip(config.fields) {
            *s = slot(f);
        }
        let window = config.window();
        Ok(Self {
            fields,
            period: config.period as u64,
            window,
            next: window,
            ratio: config.ratio()?,
            min_input: config.period,
            pos: 0,
            produced: 0,
            current: None,
            origin: 0,
            taken: 0,
            frames: 0,
            cuts: 0,
        })
    }

    /// Exact bytes of storage the block needs for an arena that starts at a 16-byte aligned
    /// address.
    ///
    /// # Errors
    /// As [`FieldDemuxConfig::validate`].
    pub fn storage_bytes(config: &FieldDemuxConfig<'_>) -> Result<usize> {
        config.validate()?;
        let mut plan = Plan::default();
        plan.add::<Slot>(config.fields.len())?;
        Ok(plan.bytes())
    }

    /// Sets `offset` and `length` together; they take the next frame.
    ///
    /// # Errors
    /// `OutOfRange` of `offset` or `length`; `InvalidParameter` (`fields`) if the fields overlap
    /// or leave the frame.
    pub fn set_window(&mut self, offset: usize, length: usize) -> Result<()> {
        check_count("offset", offset, 0, PERIOD_MAX)?;
        check_count("length", length, 0, PERIOD_MAX)?;
        let next = Window {
            offset: offset as u64,
            length: length as u64,
        };
        next.check(self.fields.as_ref().iter().copied(), self.period)?;
        self.next = next;
        Ok(())
    }

    /// The input sample at which the frame of the last output begins. Exact when that call had
    /// no room left.
    pub fn frame_start(&self) -> Option<u64> {
        self.current.map(|c| c.start)
    }

    /// The bits of the fields before the position `phase` of the frame `number`.
    fn before(&self, window: Window, number: u64, phase: u64) -> u64 {
        let fields = self.fields.as_ref().iter();
        fields
            .filter(|s| number.is_multiple_of(s[2].max(1)))
            .map(|s| {
                let (start, end) = window.range(s);
                phase.clamp(start, end) - start
            })
            .sum()
    }

    /// The part of the frame `number` at `phase`: whether it belongs to a field, and its end.
    fn part(&self, number: u64, phase: u64) -> (bool, u64) {
        for s in self.fields.as_ref() {
            if !number.is_multiple_of(s[2].max(1)) {
                continue;
            }
            let (start, end) = self.window.range(s);
            if phase < start {
                return (false, start);
            }
            if phase < end {
                return (true, end);
            }
        }
        (false, self.period)
    }

    /// Begins a frame at the sample `pos`.
    fn begin(&mut self, number: u64) {
        self.window = self.next;
        self.frames += 1;
        self.current = Some(Current {
            start: self.pos,
            number,
            written: 0,
            cut: false,
        });
    }

    /// The outputs for the inputs `pos` to `to`, if the frames go on without a cut.
    fn ahead(&self, to: u64) -> u64 {
        let (mut c, mut window, mut erasures) = match self.current {
            Some(c) => (c, self.window, 0),
            None => return 0,
        };
        if c.cut {
            // The rest of the frame as erasures, then the frame that begins here.
            erasures = (self.before(window, c.number, self.period)).saturating_sub(c.written);
            window = self.next;
            c = Current {
                start: self.pos,
                number: 0,
                written: 0,
                cut: false,
            };
        }
        let phase = to.saturating_sub(c.start);
        let (whole, rest) = (phase / self.period, phase % self.period);
        let all: u64 = (self.fields.as_ref().iter())
            .map(|s| {
                let (start, end) = window.range(s);
                // The frames of the field from `number` on, `whole` of them.
                let every = s[2].max(1);
                let count = (c.number + whole).div_ceil(every) - c.number.div_ceil(every);
                count.saturating_mul(end - start)
            })
            .fold(0, u64::saturating_add);
        all.saturating_add(self.before(window, c.number + whole, rest))
            .saturating_sub(c.written)
            .saturating_add(erasures)
    }
}

impl<S: Storage> Block for FieldDemuxBlock<S> {
    type In = Clocked<f32, Packets>;
    type Out = f32;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: (&[f32], &[Packet]), output: &mut [f32]) -> Result<Progress> {
        let (soft, starts) = input;
        self.taken = 0;
        let (mut consumed, mut produced) = (0usize, 0usize);
        while produced < output.len() {
            // The erasures of a frame that was cut; the new one begins behind them.
            if let Some(c) = self.current.as_mut().filter(|c| c.cut) {
                let number = c.number;
                let written = c.written;
                let missing = self
                    .before(self.window, number, self.period)
                    .saturating_sub(written);
                // Not before the next call with room, so that `frame_start` names the frame of the
                // last output.
                if missing == 0 {
                    self.begin(0);
                    continue;
                }
                let room = output.get_mut(produced..).unwrap_or_default();
                let n = usize::try_from(missing)
                    .unwrap_or(usize::MAX)
                    .min(room.len());
                room.iter_mut().take(n).for_each(|v| *v = 0.0);
                produced += n;
                self.produced += n as u64;
                if let Some(c) = self.current.as_mut() {
                    c.written += n as u64;
                }
                continue;
            }
            // The next start that is not behind the input.
            let mut start = None;
            for p in starts.iter().skip(self.taken) {
                match p
                    .index
                    .checked_sub(self.origin)
                    .and_then(|i| i.checked_sub(self.pos))
                {
                    Some(ahead) => {
                        start = Some(ahead);
                        break;
                    }
                    None => self.taken += 1,
                }
            }
            let rest = soft.get(consumed..).unwrap_or_default();
            if rest.is_empty() {
                break;
            }
            let over = self
                .current
                .is_some_and(|c| self.pos - c.start >= self.period);
            if start == Some(0) {
                self.taken += 1;
                match self.current.as_mut() {
                    Some(c) if over => {
                        let number = c.number + 1;
                        self.begin(number);
                    }
                    // The frame begins here already.
                    Some(c) if c.start == self.pos => {}
                    Some(c) => {
                        c.cut = true;
                        self.cuts += 1;
                    }
                    None => self.begin(0),
                }
                continue;
            }
            let limit = start.map_or(rest.len() as u64, |s| s.min(rest.len() as u64));
            let Some(c) = self.current else {
                consumed += limit as usize;
                self.pos += limit;
                continue;
            };
            if over {
                self.begin(c.number + 1);
                continue;
            }
            let phase = self.pos - c.start;
            let (taken, end) = self.part(c.number, phase);
            let mut n = (end - phase).min(limit) as usize;
            if taken {
                let room = output.get_mut(produced..).unwrap_or_default();
                n = n.min(room.len());
                for (o, &v) in room.iter_mut().zip(rest.iter().take(n)) {
                    *o = v;
                }
                produced += n;
                self.produced += n as u64;
                if let Some(c) = self.current.as_mut() {
                    c.written += n as u64;
                }
            }
            consumed += n;
            self.pos += n as u64;
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: self.ratio,
            kind: RatioKind::Variable,
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.window = self.next;
        self.pos = 0;
        self.produced = 0;
        self.current = None;
        self.origin = 0;
        self.taken = 0;
        self.frames = 0;
        self.cuts = 0;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        runtime_param(&DESCRIPTION, name, &value)?;
        let v = value.as_i64()?.unsigned_abs() as usize;
        match name {
            "offset" => self.set_window(v, self.next.length as usize),
            _ => self.set_window(self.next.offset as usize, v),
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        value_of(name, self.period, self.next)
    }

    fn check_param(&self, name: &str, value: &ParamValue) -> Result<()> {
        runtime_param(&DESCRIPTION, name, value)?;
        let v = value.as_i64()?.unsigned_abs();
        let mut next = self.next;
        match name {
            "offset" => next.offset = v,
            _ => next.length = v,
        }
        next.check(self.fields.as_ref().iter().copied(), self.period)
    }

    fn min_input(&self) -> usize {
        self.min_input
    }

    fn consumed_packets(&self) -> usize {
        self.taken
    }

    fn set_packet_origin(&mut self, origin: u64) {
        self.origin = origin;
    }

    /// The fields go on as in the frame in progress; the past counts with the outputs written.
    fn map_index(&self, rel_in: u64) -> u64 {
        if rel_in < self.pos {
            return self.produced.saturating_sub(self.pos - rel_in);
        }
        self.produced.saturating_add(self.ahead(rel_in))
    }

    fn input_position(&self, rel_out: u64) -> Option<Delay> {
        let Some(want) = rel_out.checked_sub(self.produced) else {
            return Delay::new(self.pos.saturating_sub(self.produced - rel_out), 1).ok();
        };
        // The last input sample with no more than `want` outputs before it.
        let (mut low, mut high) = (self.pos, self.pos.saturating_add(self.period));
        while self.ahead(high) <= want {
            let step = (high - self.pos).checked_mul(2)?;
            high = self.pos.checked_add(step).filter(|h| *h < 1 << 62)?;
        }
        while high - low > 1 {
            let mid = low.midpoint(high);
            if self.ahead(mid) <= want {
                low = mid;
            } else {
                high = mid;
            }
        }
        Delay::new(low, 1).ok()
    }

    fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        match index {
            0 => Some(("frames", self.frames as f64)),
            1 => Some(("cut", self.cuts as f64)),
            _ => None,
        }
    }
}
