//! `differential_demod`: every sample times the conjugate of the one a lag before it, on a stream
//! or per lane across the steps of a lane stream.

use sdrk_core::C32;
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_kernels::{Progress, RatioKind, Sdrk};

use super::{check_count, head, tail, unit_timing, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{LANE_TAG_FRAME_START, Lanes, LanesMut, LanesRef};
use crate::storage::{Plan, Storage};

/// The largest lag and the largest width.
const MAX: usize = 65_536;

/// Description of the `differential_demod` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "differential_demod",
    summary: "Multiplies every sample by the conjugate of the sample lag before it, on a stream or \
        lane by lane.",
    details: "Writes y[n] = x[n] conj(x[n - lag]): the phase of the output is the phase step over \
        the lag, its magnitude the product of the two magnitudes, and a constant phase of the \
        input vanishes. The samples before the first one are 0. On a stream n counts the samples; \
        on a lane stream it counts the steps, and every lane has its own past: behind fft that \
        is the differential detection of a carrier from symbol to symbol. With reset_on_frame a \
        step whose tag has the frame-start bit is only the reference of the next steps (the phase \
        reference symbol of DAB) and gives no output; the first output after it carries the \
        frame-start bit together with its own symbol index, every other tag passes unchanged. The \
        rate stays the same, except for the reference steps, which are missing in the output; \
        delay 0. symbol_demap reads the result as qpsk when the transmitter adds the four odd \
        multiples of 45 degrees (DAB).",
    inputs: &[PortDesc {
        name: "in",
        types: &[
            PortType::C32,
            PortType::Lanes {
                elem: LaneElem::C32,
                width_param: "",
            },
        ],
        description: "Complex samples, or a lane stream of any width.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[
            PortType::C32,
            PortType::Lanes {
                elem: LaneElem::C32,
                width_param: "",
            },
        ],
        description: "The products in the type and the width of the input.",
    }],
    params: &[
        ParamDesc {
            name: "lag",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 1,
                max: MAX as i64,
                default: Some(1),
            },
            typical: "1; fft_size to compare a cyclic prefix with the end of its symbol",
            mutability: Mutability::Build,
            description: "Distance to the reference: samples on a stream, steps on a lane stream.",
        },
        ParamDesc {
            name: "reset_on_frame",
            unit: Unit::None,
            kind: ParamKind::Bool { default: false },
            typical: "false; true when every frame begins with a reference symbol",
            mutability: Mutability::Build,
            description: "Takes a step with the frame-start bit as the reference without an output \
                (lane streams only).",
        },
    ],
    required: &[],
};

/// Configuration of [`DifferentialDemodBlock`] and [`DifferentialDemodLanesBlock`].
///
/// ```
/// use sdrk_blocks::DifferentialDemodConfig;
/// let cfg = DifferentialDemodConfig::default();
/// assert_eq!((cfg.lag, cfg.reset_on_frame), (1, false));
/// assert!(DifferentialDemodConfig { lag: 0, ..cfg }.validate().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DifferentialDemodConfig {
    /// Distance to the reference, 1 to 65 536: samples on a stream, steps on lanes.
    pub lag: usize,
    /// A step with the frame-start bit is the reference and gives no output (lanes only).
    pub reset_on_frame: bool,
}

impl Default for DifferentialDemodConfig {
    fn default() -> Self {
        Self {
            lag: 1,
            reset_on_frame: false,
        }
    }
}

impl DifferentialDemodConfig {
    /// Checks the range of `lag`.
    ///
    /// # Errors
    /// `OutOfRange` for a `lag` of 0 or above 65 536.
    pub fn validate(&self) -> Result<()> {
        check_count("lag", self.lag, 1, MAX)
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "lag" => self.lag = value.as_usize()?,
            "reset_on_frame" => self.reset_on_frame = value.as_bool()?,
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
            "lag" => Ok(ParamValue::I64(i64::try_from(self.lag).unwrap_or(i64::MAX))),
            "reset_on_frame" => Ok(ParamValue::Bool(self.reset_on_frame)),
            _ => unknown(),
        }
    }

    /// The samples of the history for steps of `width` samples; checks the configuration.
    fn history(&self, width: usize) -> Result<usize> {
        self.validate()?;
        if !(1..=MAX).contains(&width) {
            return Err(Error::InvalidParameter {
                name: "width",
                reason: "differential_demod reads 1 to 65536 lanes",
            });
        }
        // Saturated on a 32-bit target: no storage has that length.
        Ok(self.lag.saturating_mul(width))
    }

    fn storage_bytes(&self, width: usize) -> Result<usize> {
        let mut plan = Plan::default();
        plan.add::<C32>(self.history(width)?)?;
        Ok(plan.bytes())
    }

    /// Checks what the stream form cannot do.
    fn check_stream(&self) -> Result<()> {
        if self.reset_on_frame {
            return Err(Error::InvalidParameter {
                name: "reset_on_frame",
                reason: "only the steps of a lane stream have a frame-start bit",
            });
        }
        Ok(())
    }
}

fn read_only(name: &str) -> Result<()> {
    if DESCRIPTION.param(name).is_some() {
        Err(Error::ReadOnlyParameter)
    } else {
        unknown()
    }
}

/// `x[n] conj(x[n - lag])` on a `C32` stream, the kernel `differential_detect`. Storage: `lag`
/// samples.
///
/// ```
/// use sdrk_blocks::{
///     AlignedBytes, ArenaStorage, Block, DifferentialDemodBlock, DifferentialDemodConfig,
/// };
/// use sdrk_kernels::C32;
/// let mut mem = AlignedBytes([0u8; 16]);
/// let mut arena = ArenaStorage::new(&mut mem.0);
/// let mut demod = DifferentialDemodBlock::new(&DifferentialDemodConfig::default(), &mut arena)?;
/// let mut out = [C32::default(); 3];
/// demod.process(&[C32::new(1.0, 0.0), C32::new(0.0, 1.0), C32::new(-1.0, 0.0)], &mut out)?;
/// assert_eq!(out, [C32::new(0.0, 0.0), C32::new(0.0, 1.0), C32::new(0.0, 1.0)]); // 90 degrees
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct DifferentialDemodBlock<S: Storage> {
    state: DifferentialState<S::Buf<C32>>,
}

impl<S: Storage> core::fmt::Debug for DifferentialDemodBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DifferentialDemodBlock")
            .field("lag", &self.state.lag())
            .finish_non_exhaustive()
    }
}

impl<S: Storage> DifferentialDemodBlock<S> {
    /// Creates the block.
    ///
    /// # Errors
    /// See [`DifferentialDemodConfig::validate`]; `InvalidParameter` for `reset_on_frame`, which
    /// needs lanes; `Storage` if the storage is too small.
    pub fn new(config: &DifferentialDemodConfig, storage: &mut S) -> Result<Self> {
        config.check_stream()?;
        let hist = storage.alloc::<C32>(config.history(1)?)?;
        Ok(Self {
            state: DifferentialState::new(config.lag, 1, hist)?,
        })
    }

    /// Bytes of storage that [`DifferentialDemodBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// As [`DifferentialDemodBlock::new`].
    pub fn storage_bytes(config: &DifferentialDemodConfig) -> Result<usize> {
        config.check_stream()?;
        config.storage_bytes(1)
    }
}

impl<S: Storage> Block for DifferentialDemodBlock<S> {
    type In = C32;
    type Out = C32;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: &mut [C32]) -> Result<Progress> {
        let n = input.len().min(output.len());
        let out = super::head_mut(output, n)?;
        Sdrk.differential_detect(&mut self.state, head(input, n)?, out)?;
        Ok(Progress {
            consumed: n,
            produced: n,
        })
    }

    fn timing(&self) -> BlockTiming {
        unit_timing()
    }

    fn reset(&mut self) {
        self.state.reset();
    }

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        read_only(name)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        DifferentialDemodConfig {
            lag: self.state.lag(),
            reset_on_frame: false,
        }
        .get(name)
    }

    fn min_input(&self) -> usize {
        1
    }
}

/// `x[n] conj(x[n - lag])` per lane across the steps of a `C32` lane stream, the kernel
/// `differential_detect`. Storage: `lag` steps.
///
/// With `reset_on_frame` the steps with the frame-start bit are consumed without an output, and
/// the first output after them carries that bit beside its own index (see
/// [`LANE_TAG_FRAME_START`]). The ratio is then [`RatioKind::Variable`]; the nominal ratio stays 1,
/// since the block does not know the length of a frame.
///
/// ```
/// use sdrk_blocks::{
///     AlignedBytes, ArenaStorage, Block, DifferentialDemodConfig, DifferentialDemodLanesBlock,
///     LanesMut, LanesRef,
/// };
/// use sdrk_kernels::C32;
/// let cfg = DifferentialDemodConfig { reset_on_frame: true, ..DifferentialDemodConfig::default() };
/// let mut mem = AlignedBytes([0u8; 16]);
/// let mut arena = ArenaStorage::new(&mut mem.0);
/// let mut demod = DifferentialDemodLanesBlock::new(&cfg, 2, &mut arena)?;
/// // A reference step and two steps that turn lane 1 by 90 degrees each.
/// let (one, j) = (C32::new(1.0, 0.0), C32::new(0.0, 1.0));
/// let input = [one, one, one, j, one, -one];
/// let (mut data, mut tags) = ([C32::default(); 6], [0; 3]);
/// let input = LanesRef::new(&input, &[0x8000_0000, 1, 2], 2)?;
/// let p = demod.process(input, LanesMut::new(&mut data, &mut tags, 2)?)?;
/// assert_eq!((p.consumed, p.produced), (3, 2));
/// assert_eq!(data[..4], [one, j, one, j]);
/// assert_eq!(tags[..2], [0x8000_0001, 2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct DifferentialDemodLanesBlock<S: Storage> {
    state: DifferentialState<S::Buf<C32>>,
    reset_on_frame: bool,
    /// A reference step was the last one read: the next output starts the frame.
    after_reference: bool,
    /// Reference steps since the last reset.
    references: u64,
}

impl<S: Storage> core::fmt::Debug for DifferentialDemodLanesBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DifferentialDemodLanesBlock")
            .field("lag", &self.state.lag())
            .field("width", &self.state.width())
            .field("reset_on_frame", &self.reset_on_frame)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> DifferentialDemodLanesBlock<S> {
    /// Creates the block for an input of `width` lanes.
    ///
    /// # Errors
    /// See [`DifferentialDemodConfig::validate`]; `InvalidParameter` (`width`) for 0 or more than
    /// 65 536 lanes; `Storage` if the storage is too small.
    pub fn new(config: &DifferentialDemodConfig, width: usize, storage: &mut S) -> Result<Self> {
        let hist = storage.alloc::<C32>(config.history(width)?)?;
        Ok(Self {
            state: DifferentialState::new(config.lag, width, hist)?,
            reset_on_frame: config.reset_on_frame,
            after_reference: false,
            references: 0,
        })
    }

    /// Bytes of storage that [`DifferentialDemodLanesBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// As [`DifferentialDemodLanesBlock::new`].
    pub fn storage_bytes(config: &DifferentialDemodConfig, width: usize) -> Result<usize> {
        config.storage_bytes(width)
    }

    /// The width of the input and the output.
    pub fn width(&self) -> usize {
        self.state.width()
    }

    fn is_reference(&self, tag: u32) -> bool {
        self.reset_on_frame && tag & LANE_TAG_FRAME_START != 0
    }
}

impl<S: Storage> Block for DifferentialDemodLanesBlock<S> {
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
        let room = output.steps();
        let (mut read, mut done) = (0, 0);
        while let Some(&tag) = input.tags().get(read) {
            if self.is_reference(tag) {
                self.state.load(input.step(read).unwrap_or_default())?;
                self.after_reference = true;
                self.references = self.references.saturating_add(1);
                read += 1;
                continue;
            }
            // The steps up to the next reference in one call of the kernel.
            let tags = head(
                tail(input.tags(), read)?,
                (input.steps() - read).min(room - done),
            )?;
            let run = tags
                .iter()
                .position(|&t| self.is_reference(t))
                .unwrap_or(tags.len());
            if run == 0 {
                break;
            }
            let x = head(tail(input.data(), read * width)?, run * width)?;
            let y = super::tail_mut(output.data_mut(), done * width)?;
            Sdrk.differential_detect(&mut self.state, x, super::head_mut(y, run * width)?)?;
            let out_tags = super::head_mut(super::tail_mut(output.tags_mut(), done)?, run)?;
            out_tags.copy_from_slice(head(tags, run)?);
            if let Some(first) = out_tags.first_mut()
                && self.after_reference
            {
                *first |= LANE_TAG_FRAME_START;
            }
            self.after_reference = false;
            read += run;
            done += run;
        }
        Ok(Progress {
            consumed: read,
            produced: done,
        })
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            kind: if self.reset_on_frame {
                RatioKind::Variable
            } else {
                RatioKind::Constant
            },
            ..unit_timing()
        }
    }

    fn reset(&mut self) {
        self.state.reset();
        self.after_reference = false;
        self.references = 0;
    }

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        read_only(name)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        DifferentialDemodConfig {
            lag: self.state.lag(),
            reset_on_frame: self.reset_on_frame,
        }
        .get(name)
    }

    fn min_input(&self) -> usize {
        1 + usize::from(self.reset_on_frame)
    }

    /// The input steps without the reference steps read so far.
    fn map_index(&self, rel_in: u64) -> u64 {
        rel_in.saturating_sub(self.references)
    }
}
