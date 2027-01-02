//! The uniform block interface.

use sdrk_io::SampleFormat;
use sdrk_kernels::{Delay, Progress, Ratio, RatioKind};

use crate::describe::BlockDescription;
use crate::error::{Error, Result};
use crate::ports::Ports;

/// Exact timing of a block: output rate divided by input rate, whether it can change, and the
/// group delay in input samples.
///
/// A block with a packet output reports `kind: RatioKind::Packets { max_per_input }` and the
/// same bound as `ratio` (packets per input sample, for buffer sizing). A pure encoder with a
/// packet input and a stream output reports `kind: RatioKind::Source`; its `ratio` bounds the
/// output samples per packet (the output rate comes from the packet input of the pipeline).
///
/// ```
/// use sdrk_blocks::BlockTiming;
/// use sdrk_kernels::{Delay, Ratio, RatioKind};
/// let t = BlockTiming { ratio: Ratio::new(1, 10)?, kind: RatioKind::Constant, delay: Delay::new(126, 2)? };
/// assert_eq!(t.delay.reduced().num(), 63);
/// # Ok::<(), sdrk_kernels::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockTiming {
    /// Output rate divided by input rate (`Ratio` of the nominal rate for a variable block).
    pub ratio: Ratio,
    /// Whether the ratio is fixed or can change at run time.
    pub kind: RatioKind,
    /// Delay between an input sample and its effect on the output, in input samples.
    pub delay: Delay,
}

/// The value of a parameter, as given by name through `set` and `set_param`.
///
/// ```
/// use sdrk_blocks::ParamValue;
/// assert_eq!(ParamValue::F64(1.5).as_f64(), Ok(1.5));
/// assert!(ParamValue::Bool(true).as_f64().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ParamValue {
    /// A floating-point number.
    F64(f64),
    /// An integer.
    I64(i64),
    /// A flag.
    Bool(bool),
    /// Index into the options of a `ParamKind::Choice`.
    Choice(u16),
    /// A sample format.
    Format(SampleFormat),
}

impl ParamValue {
    /// The number, or `WrongParamType`.
    pub fn as_f64(&self) -> Result<f64> {
        match self {
            Self::F64(v) => Ok(*v),
            _ => Err(Error::WrongParamType),
        }
    }

    /// The integer, or `WrongParamType`.
    pub fn as_i64(&self) -> Result<i64> {
        match self {
            Self::I64(v) => Ok(*v),
            _ => Err(Error::WrongParamType),
        }
    }

    /// The flag, or `WrongParamType`.
    pub fn as_bool(&self) -> Result<bool> {
        match self {
            Self::Bool(v) => Ok(*v),
            _ => Err(Error::WrongParamType),
        }
    }

    /// The choice index, or `WrongParamType`.
    pub fn as_choice(&self) -> Result<u16> {
        match self {
            Self::Choice(v) => Ok(*v),
            _ => Err(Error::WrongParamType),
        }
    }

    /// The sample format, or `WrongParamType`.
    pub fn as_format(&self) -> Result<SampleFormat> {
        match self {
            Self::Format(v) => Ok(*v),
            _ => Err(Error::WrongParamType),
        }
    }

    /// The integer as `usize` (after the range check of the parameter it came from).
    pub(crate) fn as_usize(&self) -> Result<usize> {
        usize::try_from(self.as_i64()?).map_err(|_| Error::WrongParamType)
    }
}

/// Looks up `name` in the description, checks that a block may change it at run time and that
/// the value has the right type and range. Returns the canonical (static) name.
pub(crate) fn runtime_param(
    desc: &'static BlockDescription,
    name: &str,
    value: &ParamValue,
) -> Result<&'static str> {
    let p = desc.param(name).ok_or(Error::UnknownParameter)?;
    check_runtime(p, value)?;
    Ok(p.name)
}

/// Checks that a block may change the parameter `p` at run time (`ReadOnlyParameter` for a
/// build parameter, before the type and the range) and that `value` has its type and range.
pub(crate) fn check_runtime(p: &crate::describe::ParamDesc, value: &ParamValue) -> Result<()> {
    if p.mutability != crate::describe::Mutability::Runtime {
        return Err(Error::ReadOnlyParameter);
    }
    p.check(value)
}

/// A processing block. Its input and output are port types ([`Ports`]): a stream of one sample
/// type, a pair of streams ([`Two`](crate::Two)), frames ([`Frame`](crate::Frame)), packets
/// ([`Packets`](crate::Packets)) or a clock stream with packets ([`Clocked`](crate::Clocked)).
/// A stream block writes `type In = C32;` and
/// `fn process(&mut self, input: &[C32], output: &mut [C32])`.
///
/// Lockstep rule for [`Two`](crate::Two) ports: both slices of a pair have the same length
/// (otherwise `LengthMismatch`, nothing changes) and `Progress` counts pairs.
///
/// Frame rule for `Out = Frame`: `process` consumes input and stops right after completing a
/// frame; it then writes the frame into `FrameOut::values`, sets `*FrameOut::meta` to `Some`
/// and returns `produced: 1`. Without a completed frame `produced` is 0 and `*meta` is left
/// unchanged. `values.len() != frame_len()` is `LengthMismatch`; the content of `values` is
/// unspecified unless a frame is returned.
///
/// Frame rule for `In = Frame`: a call carries at most one frame ([`FrameIn`](crate::FrameIn));
/// `consumed` is 1 when the block took it and 0 for a call without a frame or without room
/// for its result. A frame of another length than the block's input length is
/// `LengthMismatch`. A block with a frame input and a packet output may write the packets of a
/// frame over several calls (`consumed` 0 until the call that writes the last of them); the
/// caller passes the same frame again until it is taken.
///
/// Blocks use caller-provided storage, never allocate and never panic. `process` follows the
/// contract of the rate-changing kernels: it consumes as much input as it can and produces at
/// most `output.len()` samples; the caller resubmits the unconsumed input.
pub trait Block: Send {
    /// Input port type.
    type In: Ports;
    /// Output port type.
    type Out: Ports;

    /// The machine-readable description of this block kind.
    fn description(&self) -> &'static BlockDescription;

    /// Consumes as much input as possible and produces at most `output.len()` samples.
    fn process(
        &mut self,
        input: <Self::In as Ports>::Ref<'_>,
        output: <Self::Out as Ports>::Mut<'_>,
    ) -> Result<Progress>;

    /// Exact ratio out/in and group delay (in input samples).
    fn timing(&self) -> BlockTiming;

    /// Clears all history (used by the pipeline on gaps); the parameters stay.
    fn reset(&mut self);

    /// Changes a run-time parameter. The new value applies to the first sample of the next
    /// `process` call.
    ///
    /// # Errors
    /// `UnknownParameter`, `ReadOnlyParameter` (a build parameter), `WrongParamType`,
    /// `OutOfRange`.
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()>;

    /// Current value of a parameter (for a lossless readout of the configuration).
    ///
    /// # Errors
    /// `UnknownParameter`.
    fn param(&self, name: &str) -> Result<ParamValue>;

    /// Checks whether [`Block::set_param`] would take `value` for `name`, without changing
    /// anything. [`ParamMap::set`](crate::ParamMap::set) checks every building block a flat
    /// name reaches before it writes any of them.
    ///
    /// The default checks the description: the name, that a block may change it at run time,
    /// the type and the range. A block whose `set_param` checks more (a combination with other
    /// parameters) may override it; a composite that reaches its stages by paths
    /// ([`Chain`](crate::Chain), [`Fork`](crate::Fork)) routes it like `set_param`.
    ///
    /// # Errors
    /// `UnknownParameter`, `ReadOnlyParameter`, `WrongParamType`, `OutOfRange`.
    ///
    /// ```
    /// use sdrk_kernels::{Rate, C32};
    /// use sdrk_blocks::{ArenaStorage, Block, Error, ParamValue, ScaleBlock, ScaleConfig};
    /// let mut arena = ArenaStorage::new(&mut []);
    /// let b = ScaleBlock::<C32, _>::new(&ScaleConfig::default(), Rate::hz(1000)?, &mut arena)?;
    /// assert_eq!(b.check_param("gain_db", &ParamValue::F64(-6.0)), Ok(()));
    /// assert_eq!(b.check_param("gain", &ParamValue::F64(-6.0)), Err(Error::UnknownParameter));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn check_param(&self, name: &str, value: &ParamValue) -> Result<()> {
        runtime_param(self.description(), name, value).map(|_| ())
    }

    /// Smallest input count that is guaranteed to produce at least one output (used for
    /// buffer sizing).
    fn min_input(&self) -> usize;

    /// Maps a count of input samples since the last origin (construction or `reset`) to the
    /// number of output samples whose computation includes at least one of them: the first
    /// output sample that includes input sample `n` is `map_index(n)` (relative to the origin).
    ///
    /// The default uses the nominal ratio `L/M` of [`Block::timing`]: `ceil(rel_in * L / M)`.
    /// A block whose ratio is not exactly constant (the tuned resampler) overrides it. The
    /// result saturates at `u64::MAX`.
    fn map_index(&self, rel_in: u64) -> u64 {
        let ratio = self.timing().ratio;
        let v = (u128::from(rel_in) * u128::from(ratio.num())).div_ceil(u128::from(ratio.den()));
        u64::try_from(v).unwrap_or(u64::MAX)
    }

    /// The position of output sample `rel_out` in input samples, both counted since the last
    /// origin, before the group delay: the pipeline takes the time of an output sample from it
    /// ([`Block::timing`] has the delay). `None`, the default: the outputs are evenly spaced,
    /// output `m` at `m * M / L` of the nominal ratio `L/M`.
    ///
    /// A block whose outputs are not evenly spaced (it leaves out a part of its input or changes
    /// the order), or do not begin with the first input sample, overrides it together with
    /// [`Block::map_index`]. It is exact for the outputs that `map_index` gives for the input that
    /// the block has not read yet.
    ///
    /// ```
    /// use sdrk_blocks::{ArenaStorage, Block, FrameSegment, ToLanesBlock, ToLanesConfig};
    /// use sdrk_kernels::Delay;
    /// // 100 dropped samples, then two symbols of 80.
    /// let symbol = FrameSegment { len: 80, keep: true };
    /// let frame = [FrameSegment { len: 100, keep: false }, symbol, symbol];
    /// let cfg = ToLanesConfig { fft_size: 64, guard_len: 16, frame: &frame, ..ToLanesConfig::default() };
    /// let mut mem = [0u8; 1024];
    /// let block = ToLanesBlock::new(&cfg, &mut ArenaStorage::new(&mut mem))?;
    /// // Step 3 is the second symbol of the second frame.
    /// assert_eq!(block.input_position(3), Some(Delay::new(260 + 100 + 80, 1)?));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn input_position(&self, rel_out: u64) -> Option<Delay> {
        let _ = rel_out;
        None
    }

    /// Number of `f32` values of one output frame for `Out = Frame`; 0 for every other block.
    fn frame_len(&self) -> usize {
        0
    }

    /// Number of packets of port b that the last `process` call consumed, for a block with a
    /// [`Clocked`](crate::Clocked) input (`Progress::consumed` counts its clock samples); 0
    /// for every other block. The caller resubmits the packets after these together with the
    /// unconsumed clock samples.
    fn consumed_packets(&self) -> usize {
        0
    }

    /// Tells a block with a [`Clocked`](crate::Clocked) input the index that the packets of port b
    /// give its first clock sample since the last origin (construction or `reset`). It is 0 when
    /// both ports come from one block that began at the same time; the pipeline sets it after a
    /// gap. Blocks that do not read the index of the packets ignore it, the default.
    fn set_packet_origin(&mut self, origin: u64) {
        let _ = origin;
    }

    /// Number of packets that the last `process` call wrote to port b, for a block with a
    /// [`Clocked`](crate::Clocked) output (`Progress::produced` counts its samples); 0 for every
    /// other block.
    fn produced_packets(&self) -> usize {
        0
    }

    /// The reading `index` of the block, a measured value with its name (for example the
    /// carrier offset `offset_hz` of `afc`), or `None` past the last one. Readings are numbered
    /// from 0 without gaps; their number and names never change. The pipeline copies them
    /// into its statistics after every call. The default has none.
    ///
    /// ```
    /// use sdrk_kernels::{Rate, C32};
    /// use sdrk_blocks::{ArenaStorage, Block, ScaleBlock, ScaleConfig};
    /// let mut arena = ArenaStorage::new(&mut []);
    /// let block = ScaleBlock::<C32, _>::new(&ScaleConfig::default(), Rate::hz(1000)?, &mut arena)?;
    /// assert_eq!(block.reading(0), None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        let _ = index;
        None
    }
}

/// Metadata of a completed frame.
///
/// ```
/// use sdrk_blocks::FrameMeta;
/// let m = FrameMeta { first_sample: 0, averaged: 4, exponent: 0 };
/// assert_eq!(m.averaged, 4);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameMeta {
    /// Input index of the first sample of the frame's first window, counted since construction
    /// or the last reset.
    pub first_sample: u64,
    /// Number of windows that were averaged into the frame.
    pub averaged: u32,
    /// Power of two the values still have to be multiplied by (always 0: already applied).
    pub exponent: i32,
}
