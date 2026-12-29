//! `differential_mod`: every step of a lane stream times the output step before it, lane by lane,
//! from a known step at the start of every frame; the transmit side of `differential_demod`.

use sdrk_core::C32;
use sdrk_core::kernels::differential_encode::{DifferentialEncode, DifferentialEncodeState};
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};

use super::{head, head_mut, tail, tail_mut, unit_timing, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, ParamShape, PortDesc, PortType,
    Unit,
};
use crate::error::{Error, Result};
use crate::ports::{LANE_TAG_FRAME_START, LANE_TAG_INDEX_MASK, Lanes, LanesMut, LanesRef};
use crate::storage::{Plan, Storage};

/// The largest width, and the most steps of a frame: a tag counts them in 16 bits.
const MAX: usize = 65_536;

const START_OPTIONS: &[&str] = &["ones", "reference"];

/// The `start` parameter.
pub(crate) const START_PARAM: ParamDesc = ParamDesc {
    name: "start",
    unit: Unit::None,
    kind: ParamKind::Choice {
        options: START_OPTIONS,
        default: 0,
    },
    typical: "ones; reference for a transmission whose frames begin with a reference symbol",
    mutability: Mutability::Build,
    description: "The step before the first one of a frame: ones (1 in every lane, not sent) or \
        reference (the values of the parameter reference, sent as the first step of the frame).",
};

/// The `reference` parameter.
pub(crate) const REFERENCE_PARAM: ParamDesc = ParamDesc {
    name: "reference",
    unit: Unit::None,
    kind: ParamKind::Structured(ParamShape::ComplexValues),
    typical: "empty by default; the reference symbol of the transmission, one value per lane",
    mutability: Mutability::Build,
    description: "The step that start reference begins every frame with, one value per lane in \
        the order of the lanes. Empty with start ones.",
};

/// Description of the `differential_mod` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "differential_mod",
    summary: "Multiplies every step of a lane stream by the output step before it, lane by lane: \
        the data become phase steps.",
    details: "Writes y[n] = y[n - 1] x[n] for every lane by itself, so the phase of an input \
        sample is the phase step of its lane from one output step to the next; \
        differential_demod reads it back. Between subcarrier_map and ifft that is the \
        differential modulation of a carrier from symbol to symbol. A frame starts with the first \
        step after the start or a reset and with every step whose tag has the frame-start bit; \
        the step before it is then the start step: 1 in every lane (start ones), or the values of \
        reference (start reference). The reference is also written, as the first step of the \
        frame, with the frame-start bit and the index 0; the steps behind it carry their index in \
        the output frame, counted from 1. With start ones every tag passes unchanged. The \
        magnitude is not renormalised: it is the product of the magnitudes of the inputs since \
        the start of the frame, and in a stream without frames it drifts slowly with the \
        rounding. The rate stays the same with start ones; with start reference a frame has one \
        step more than its input. Delay 0.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Lanes {
            elem: LaneElem::C32,
            width_param: "",
        }],
        description: "The phase steps, a lane stream of any width: symbols of magnitude 1, and 0 \
            in the lanes that send nothing.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Lanes {
            elem: LaneElem::C32,
            width_param: "",
        }],
        description: "The products in the width of the input, with start reference one step more \
            per frame.",
    }],
    params: &[START_PARAM, REFERENCE_PARAM],
    required: &[],
};

/// The step before the first step of a frame of [`DifferentialModBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum DifferentialStart {
    /// `1 + 0j` in every lane; it is not written.
    #[default]
    Ones,
    /// The values of [`DifferentialModConfig::reference`], written as the first step of the frame.
    Reference,
}

impl DifferentialStart {
    pub(crate) const fn index(self) -> u16 {
        match self {
            Self::Ones => 0,
            Self::Reference => 1,
        }
    }

    const fn from_index(i: u16) -> Self {
        match i {
            1 => Self::Reference,
            _ => Self::Ones,
        }
    }
}

/// Configuration of [`DifferentialModBlock`]. The reference is borrowed; the block copies it into
/// its storage.
///
/// ```
/// use sdrk_blocks::{DifferentialModConfig, DifferentialStart};
/// use sdrk_kernels::C32;
/// let cfg = DifferentialModConfig::default();
/// assert_eq!((cfg.start, cfg.reference.len()), (DifferentialStart::Ones, 0));
/// let step = [C32::new(0.0, 1.0); 4];
/// let cfg = DifferentialModConfig { start: DifferentialStart::Reference, reference: &step };
/// assert!(cfg.validate().is_ok());
/// // Each of the two needs the other.
/// assert!(DifferentialModConfig { reference: &[], ..cfg }.validate().is_err());
/// assert!(DifferentialModConfig { start: DifferentialStart::Ones, ..cfg }.validate().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DifferentialModConfig<'a> {
    /// The step before the first step of a frame.
    pub start: DifferentialStart,
    /// One value per lane for `start` `reference`, otherwise empty.
    pub reference: &'a [C32],
}

impl DifferentialModConfig<'_> {
    /// Checks that `reference` is there with `start` `reference` and only then; that it has one
    /// value per lane is checked with the width by [`DifferentialModBlock::new`].
    ///
    /// # Errors
    /// `InvalidParameter` of `reference` if it is empty with `start` `reference` or given with
    /// `start` `ones`, or has a value that is not finite.
    pub fn validate(&self) -> Result<()> {
        let invalid = |reason| {
            Err(Error::InvalidParameter {
                name: "reference",
                reason,
            })
        };
        match (self.start, self.reference) {
            (DifferentialStart::Ones, []) => Ok(()),
            (DifferentialStart::Ones, _) => invalid("only start reference takes a reference"),
            (DifferentialStart::Reference, []) => {
                invalid("start reference needs one value per lane")
            }
            (DifferentialStart::Reference, r)
                if r.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) =>
            {
                invalid("the values of the reference are finite")
            }
            (DifferentialStart::Reference, _) => Ok(()),
        }
    }

    /// Sets a parameter by its description name; checks kind and range. `reference` is a
    /// structured parameter (`WrongParamType`): assign the field.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "start" => self.start = DifferentialStart::from_index(value.as_choice()?),
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter by its description name.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for `reference`, which has no [`ParamValue`].
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "start" => Ok(ParamValue::Choice(self.start.index())),
            "reference" => Err(Error::WrongParamType),
            _ => unknown(),
        }
    }

    fn is_reference(&self) -> bool {
        self.start == DifferentialStart::Reference
    }

    fn check_width(&self, width: usize) -> Result<()> {
        self.validate()?;
        let invalid = |reason| {
            Err(Error::InvalidParameter {
                name: "width",
                reason,
            })
        };
        if !(1..=MAX).contains(&width) {
            return invalid("differential_mod reads 1 to 65536 lanes");
        }
        if self.is_reference() && self.reference.len() != width {
            return invalid("the reference has one value per lane of the input");
        }
        Ok(())
    }
}

/// Output steps per input step for frames of `steps` input steps behind a reference step.
fn frame_ratio(steps: usize) -> Result<Ratio> {
    if !(1..MAX).contains(&steps) {
        return Err(Error::InvalidParameter {
            name: "start",
            reason: "a frame with its reference step has 2 to 65536 steps",
        });
    }
    Ok(Ratio::new(steps as u64 + 1, steps as u64)?)
}

/// Where the reference steps lie among the output steps, both sides counted from the start of a
/// frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct References {
    /// Input steps of every frame; `None`: one frame without an end.
    pub(crate) steps: Option<u64>,
}

impl References {
    /// The output step that carries the input step `n`.
    pub(crate) fn output_of(self, n: u64) -> u64 {
        let frames = self.steps.map_or(0, |len| n / len.max(1));
        n.saturating_add(frames).saturating_add(1)
    }

    /// The input step that the output step `m` carries, or for a reference step the first one
    /// behind it; and whether `m` is a reference step.
    pub(crate) fn input_of(self, m: u64) -> (u64, bool) {
        let (before, at) = match self.steps {
            // A frame has at most 65 536 steps; the quotient times the input steps is below `m`.
            Some(len) => (m / (len + 1) * len, m % (len + 1)),
            None => (0, m),
        };
        (before + at.saturating_sub(1), at == 0)
    }
}

/// `y[n] = y[n - 1] x[n]` per lane across the steps of a `C32` lane stream, the kernel
/// `differential_encode`. Storage: one step, with `start` `reference` two.
///
/// With `start` `reference` the block writes the reference in front of the first step of every
/// frame, once that step is there. The ratio is then [`RatioKind::Variable`]; the nominal ratio
/// counts the reference steps if the block knows the length of a frame
/// ([`with_frame`](Self::with_frame)), else it is 1.
///
/// ```
/// use sdrk_blocks::{
///     AlignedBytes, ArenaStorage, Block, DifferentialModBlock, DifferentialModConfig,
///     DifferentialStart, LanesMut, LanesRef,
/// };
/// use sdrk_kernels::C32;
/// let (one, j) = (C32::new(1.0, 0.0), C32::new(0.0, 1.0));
/// let cfg = DifferentialModConfig { start: DifferentialStart::Reference, reference: &[one, j] };
/// let mut mem = AlignedBytes([0u8; 32]);
/// let mut block = DifferentialModBlock::new(&cfg, 2, &mut ArenaStorage::new(&mut mem.0))?;
/// // Two steps that turn lane 1 by 90 degrees each.
/// let input = [one, j, one, j];
/// let (mut data, mut tags) = ([C32::default(); 6], [0; 3]);
/// let input = LanesRef::new(&input, &[0x8000_0000, 1], 2)?;
/// let p = block.process(input, LanesMut::new(&mut data, &mut tags, 2)?)?;
/// assert_eq!((p.consumed, p.produced), (2, 3));
/// assert_eq!(data, [one, j, one, -one, one, -j]);
/// assert_eq!(tags, [0x8000_0000, 1, 2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct DifferentialModBlock<S: Storage> {
    /// The last output step and the reference.
    state: DifferentialEncodeState<S::Buf<C32>>,
    /// The next step starts a frame whatever its tag says: none was read since the last reset.
    begins: bool,
    /// The reference of the frame that the next step starts is written.
    sent: bool,
    /// The index of the last step in its output frame.
    index: u32,
    /// The input steps of a frame, if they are known.
    frame: Option<u64>,
    /// Input steps read since the last reset, and the reference steps written for them.
    read: u64,
    references: u64,
    /// The input step that started the last frame.
    frame_at: u64,
}

impl<S: Storage> core::fmt::Debug for DifferentialModBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DifferentialModBlock")
            .field("width", &self.state.width())
            .field("start", &self.start())
            .field("sent", &self.sent)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> DifferentialModBlock<S> {
    /// Creates the block for an input of `width` lanes; `config.reference` is copied.
    ///
    /// # Errors
    /// See [`DifferentialModConfig::validate`]; `InvalidParameter` (`width`) for 0 or more than
    /// 65 536 lanes and for a reference of another width; `Storage` if the storage is too small.
    pub fn new(config: &DifferentialModConfig<'_>, width: usize, storage: &mut S) -> Result<Self> {
        config.check_width(width)?;
        let last = storage.alloc::<C32>(width)?;
        let state = if config.is_reference() {
            let mut start = storage.alloc::<C32>(width)?;
            start.as_mut().copy_from_slice(config.reference);
            DifferentialEncodeState::with_start(width, start, last)?
        } else {
            DifferentialEncodeState::new(width, last)?
        };
        Ok(Self {
            state,
            begins: true,
            sent: false,
            index: 0,
            frame: None,
            read: 0,
            references: 0,
            frame_at: 0,
        })
    }

    /// Tells the block that every frame has `steps` input steps and that the first one after the
    /// construction or a reset starts a frame, as [`SubcarrierMapBlock`](crate::SubcarrierMapBlock)
    /// with a `frame_len` writes them. Only with `start` `reference` it means something: the nominal
    /// ratio and the index mapping count the reference steps to come too; the output stays as it
    /// is.
    ///
    /// ```
    /// use sdrk_blocks::{
    ///     ArenaStorage, Block, DifferentialModBlock, DifferentialModConfig, DifferentialStart,
    /// };
    /// use sdrk_kernels::C32;
    /// let reference = [C32::new(1.0, 0.0); 2];
    /// let cfg = DifferentialModConfig { start: DifferentialStart::Reference, reference: &reference };
    /// let mut mem = [0u8; 64];
    /// let block = DifferentialModBlock::new(&cfg, 2, &mut ArenaStorage::new(&mut mem))?;
    /// // Step 6 is the first of the third frame, behind three reference steps.
    /// assert_eq!(block.with_frame(3)?.map_index(6), 9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    /// `InvalidParameter` (`start`) for 0 steps or more than 65 535, which leave no room in the
    /// tags for the reference.
    pub fn with_frame(mut self, steps: usize) -> Result<Self> {
        if self.state.start().is_some() {
            frame_ratio(steps)?;
            self.frame = Some(steps as u64);
        }
        Ok(self)
    }

    /// The rate of the outputs: `rate_in` with one step more for every frame of `frame` input
    /// steps; `rate_in` itself with `start` `ones` or if the frame is not known.
    ///
    /// ```
    /// use sdrk_blocks::{
    ///     ArenaStorage, DifferentialModBlock, DifferentialModConfig, DifferentialStart,
    /// };
    /// use sdrk_kernels::{C32, Rate};
    /// let reference = [C32::new(1.0, 0.0); 2];
    /// let cfg = DifferentialModConfig { start: DifferentialStart::Reference, reference: &reference };
    /// let rate = |frame| {
    ///     DifferentialModBlock::<ArenaStorage<'_>>::rate_out(&cfg, frame, Rate::hz(750)?)
    /// };
    /// assert_eq!(rate(Some(75))?, Rate::hz(760)?);
    /// assert_eq!(rate(None)?, Rate::hz(750)?);
    /// # Ok::<(), sdrk_blocks::Error>(())
    /// ```
    ///
    /// # Errors
    /// See [`DifferentialModConfig::validate`]; as [`DifferentialModBlock::with_frame`]; `Core` if
    /// the rate does not fit.
    pub fn rate_out(
        config: &DifferentialModConfig<'_>,
        frame: Option<usize>,
        rate_in: Rate,
    ) -> Result<Rate> {
        config.validate()?;
        match frame.filter(|_| config.is_reference()) {
            Some(steps) => Ok(rate_in.scale(frame_ratio(steps)?)?),
            None => Ok(rate_in),
        }
    }

    /// Bytes of storage that [`DifferentialModBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// As [`DifferentialModBlock::new`].
    pub fn storage_bytes(config: &DifferentialModConfig<'_>, width: usize) -> Result<usize> {
        config.check_width(width)?;
        let mut plan = Plan::default();
        plan.add::<C32>(width)?;
        plan.add::<C32>(config.reference.len())?;
        Ok(plan.bytes())
    }

    /// The width of the input and the output.
    pub fn width(&self) -> usize {
        self.state.width()
    }

    fn start(&self) -> DifferentialStart {
        match self.state.start() {
            Some(_) => DifferentialStart::Reference,
            None => DifferentialStart::Ones,
        }
    }

    /// The next input step that starts a frame, as far as that is known, not before the steps
    /// read.
    fn next_start(&self) -> Option<u64> {
        if self.begins || self.sent {
            return Some(self.read);
        }
        self.frame
            .map(|steps| self.frame_at.saturating_add(steps).max(self.read))
    }

    /// The output steps in front of the reference step of [`next_start`](Self::next_start).
    fn before(&self, next: u64) -> u64 {
        next.saturating_add(self.references)
    }

    /// `start` `reference`: writes the reference step if the next input step starts a frame, else
    /// or behind it the steps up to the next frame, in one call of the kernel. Returns the steps
    /// read and written; both are 0 without input or room.
    fn run(
        &mut self,
        input: LanesRef<'_, C32>,
        output: &mut LanesMut<'_, C32>,
        at: Progress,
    ) -> Result<Progress> {
        let (read, done, width) = (at.consumed, at.produced, self.state.width());
        let steps = (input.steps() - read).min(output.steps() - done);
        let tags = head(tail(input.tags(), read)?, steps)?;
        let Some((&first, behind)) = tags.split_first() else {
            return Ok(Progress::default());
        };
        let starts = |tag: u32| tag & LANE_TAG_FRAME_START != 0;
        let first = self.begins || starts(first);
        if first && !self.sent {
            if let (Some(start), Some((step, tag))) =
                (self.state.start(), output.step_and_tag_mut(done))
            {
                step.copy_from_slice(start);
                *tag = LANE_TAG_FRAME_START;
            }
            self.sent = true;
            return Ok(Progress {
                consumed: 0,
                produced: 1,
            });
        }
        let run = 1 + behind
            .iter()
            .position(|&t| starts(t))
            .unwrap_or(behind.len());
        let tags = head(tags, run)?;
        let x = head(tail(input.data(), read * width)?, run * width)?;
        let y = head_mut(tail_mut(output.data_mut(), done * width)?, run * width)?;
        Sdrk.differential_encode(&mut self.state, tags, x, y)?;
        if first {
            self.references = self.references.saturating_add(1);
            self.frame_at = self.read;
            self.index = 0;
        }
        for (o, t) in tail_mut(output.tags_mut(), done)?.iter_mut().zip(tags) {
            // The reference has the index 0. The index of a frame longer than a tag can count
            // stays at its largest value.
            self.index = (self.index + 1).min(LANE_TAG_INDEX_MASK);
            *o = (t & !(LANE_TAG_FRAME_START | LANE_TAG_INDEX_MASK)) | self.index;
        }
        self.begins = false;
        self.sent = false;
        self.read = self.read.saturating_add(run as u64);
        Ok(Progress {
            consumed: run,
            produced: run,
        })
    }
}

impl<S: Storage> Block for DifferentialModBlock<S> {
    type In = Lanes<C32>;
    type Out = Lanes<C32>;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(
        &mut self,
        input: LanesRef<'_, C32>,
        mut output: LanesMut<'_, C32>,
    ) -> Result<Progress> {
        let width = self.state.width();
        for got in [input.width(), output.width()] {
            if got != width {
                return Err(Error::Core(sdrk_core::Error::LengthMismatch {
                    expected: width,
                    got,
                }));
            }
        }
        if self.state.start().is_none() {
            // The kernel starts the frames by the tags.
            let n = input.steps().min(output.steps());
            let tags = head(input.tags(), n)?;
            let x = head(input.data(), n * width)?;
            let y = head_mut(output.data_mut(), n * width)?;
            Sdrk.differential_encode(&mut self.state, tags, x, y)?;
            head_mut(output.tags_mut(), n)?.copy_from_slice(tags);
            return Ok(Progress {
                consumed: n,
                produced: n,
            });
        }
        let mut at = Progress::default();
        loop {
            let p = self.run(input, &mut output, at)?;
            if p.produced == 0 {
                return Ok(at);
            }
            at.consumed += p.consumed;
            at.produced += p.produced;
        }
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: self
                .frame
                .and_then(|steps| Ratio::new(steps + 1, steps).ok())
                .unwrap_or(Ratio::ONE),
            kind: match self.start() {
                DifferentialStart::Ones => RatioKind::Constant,
                DifferentialStart::Reference => RatioKind::Variable,
            },
            ..unit_timing()
        }
    }

    fn reset(&mut self) {
        self.state.reset();
        self.begins = true;
        self.sent = false;
        self.index = 0;
        self.read = 0;
        self.references = 0;
        self.frame_at = 0;
    }

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        if DESCRIPTION.param(name).is_some() {
            Err(Error::ReadOnlyParameter)
        } else {
            unknown()
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        DifferentialModConfig {
            start: self.start(),
            reference: &[],
        }
        .get(name)
    }

    fn min_input(&self) -> usize {
        1
    }

    /// The output step of the input step, behind the reference steps written so far and, as far as
    /// the frames are known, those to come.
    fn map_index(&self, rel_in: u64) -> u64 {
        if self.state.start().is_none() {
            return rel_in;
        }
        match self
            .next_start()
            .and_then(|s| Some((s, rel_in.checked_sub(s)?)))
        {
            Some((next, n)) => {
                let steps = self.frame;
                self.before(next)
                    .saturating_add(References { steps }.output_of(n))
            }
            None => rel_in.saturating_add(self.references),
        }
    }

    /// The input step of the output; the reference step lies at the first step of its frame.
    fn input_position(&self, rel_out: u64) -> Option<Delay> {
        self.state.start()?;
        let behind = |s: u64| Some((s, rel_out.checked_sub(self.before(s))?));
        let step = match self.next_start().and_then(behind) {
            Some((next, m)) => {
                let steps = self.frame;
                next.checked_add(References { steps }.input_of(m).0)?
            }
            None => rel_out.checked_sub(self.references)?,
        };
        Delay::new(step, 1).ok()
    }
}
