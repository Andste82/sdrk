//! `moving_sum`: the sum or the mean of the last samples, with an optional decimation.

use sdrk_core::Sample;
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_core::timing::Timing;
use sdrk_kernels::{Delay, Progress, Rate, Sdrk};

use super::{check_count, divide_rate, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::StreamElem;
use crate::storage::{Plan, Storage};

const OUTPUT_OPTIONS: &[&str] = &["sum", "mean"];

/// The largest window and the largest decimation.
const MAX: usize = 65_536;

/// Description of the `moving_sum` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "moving_sum",
    summary: "Sum or mean of the last length samples (a sliding window), with an optional \
        decimation.",
    details: "Writes s[n] = x[n] + x[n - 1] + ... + x[n - length + 1], the samples before the \
        first one 0; mean divides it by length. The cost per sample does not grow with length: \
        the sum runs on by adding the newest sample and subtracting the one that leaves, and is \
        formed anew from its window every length samples, so that rounding errors last for one \
        window at most. A NaN or an infinity leaves the output with the window and the next new \
        sum, within two windows. With decimation d every d-th sum is written, the first after d \
        samples. The filter it amounts to has length equal taps: its first zero lies at the \
        sample rate / length. Delay (length - 1) / 2 input samples.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32, PortType::F32],
        description: "Real or complex samples.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::C32, PortType::F32],
        description: "Sums or means in the type of the input at 1 / decimation of its rate.",
    }],
    params: &[
        ParamDesc {
            name: "length",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 1,
                max: MAX as i64,
                default: None,
            },
            typical: "the length of the pattern to integrate, for example a guard interval",
            mutability: Mutability::Build,
            description: "Samples of the window. Required; there is no default.",
        },
        ParamDesc {
            name: "output",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: OUTPUT_OPTIONS,
                default: 0,
            },
            typical: "sum",
            mutability: Mutability::Build,
            description: "sum, or mean (the sum divided by length).",
        },
        ParamDesc {
            name: "decimation",
            unit: Unit::Ratio,
            kind: ParamKind::I64 {
                min: 1,
                max: MAX as i64,
                default: Some(1),
            },
            typical: "1",
            mutability: Mutability::Build,
            description: "Input samples per output sample.",
        },
    ],
    required: &["length"],
};

/// Configuration of [`MovingSumBlock`].
///
/// ```
/// use sdrk_blocks::MovingSumConfig;
/// let cfg = MovingSumConfig { length: 504, ..MovingSumConfig::default() };
/// assert!(cfg.validate().is_ok());
/// // No default for the length.
/// assert!(MovingSumConfig::default().validate().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MovingSumConfig {
    /// Samples of the window, 1 to 65 536 (0: not given).
    pub length: usize,
    /// The sum or the mean.
    pub output: MovingSumOutput,
    /// Input samples per output sample, 1 to 65 536.
    pub decimation: usize,
}

impl Default for MovingSumConfig {
    fn default() -> Self {
        Self {
            length: 0,
            output: MovingSumOutput::Sum,
            decimation: 1,
        }
    }
}

impl MovingSumConfig {
    /// Checks the ranges.
    ///
    /// # Errors
    /// `OutOfRange` for `length` or `decimation` 0 or above 65 536.
    pub fn validate(&self) -> Result<()> {
        check_count("length", self.length, 1, MAX)?;
        check_count("decimation", self.decimation, 1, MAX)
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "length" => self.length = value.as_usize()?,
            "output" => {
                self.output = if value.as_choice()? == 1 {
                    MovingSumOutput::Mean
                } else {
                    MovingSumOutput::Sum
                };
            }
            "decimation" => self.decimation = value.as_usize()?,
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
            "length" => count(self.length),
            "output" => Ok(ParamValue::Choice(u16::from(
                self.output == MovingSumOutput::Mean,
            ))),
            "decimation" => count(self.decimation),
            _ => unknown(),
        }
    }
}

/// The sliding sum or mean of `length` samples for `C32` and `f32`, the kernel `moving_sum`.
/// Storage: `length` samples.
///
/// ```
/// use sdrk_blocks::{AlignedBytes, ArenaStorage, Block, MovingSumBlock, MovingSumConfig};
/// let cfg = MovingSumConfig { length: 3, ..MovingSumConfig::default() };
/// let mut mem = AlignedBytes([0u8; 16]);
/// let mut arena = ArenaStorage::new(&mut mem.0);
/// let mut sum = MovingSumBlock::<f32, _>::new(&cfg, &mut arena)?;
/// let mut out = [0.0; 5];
/// let p = sum.process(&[1.0, 2.0, 3.0, 4.0, 5.0], &mut out)?;
/// assert_eq!((p.consumed, p.produced), (5, 5));
/// assert_eq!(out, [1.0, 3.0, 6.0, 9.0, 12.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct MovingSumBlock<T: Sample + StreamElem, S: Storage> {
    state: MovingSumState<T, S::Buf<T>>,
}

impl<T: Sample + StreamElem, S: Storage> core::fmt::Debug for MovingSumBlock<T, S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MovingSumBlock")
            .field("config", &self.config())
            .finish_non_exhaustive()
    }
}

impl<T: Sample + StreamElem, S: Storage> MovingSumBlock<T, S> {
    /// Creates the block.
    ///
    /// # Errors
    /// See [`MovingSumConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &MovingSumConfig, storage: &mut S) -> Result<Self> {
        config.validate()?;
        let hist = storage.alloc::<T>(config.length)?;
        Ok(Self {
            state: MovingSumState::new(config.length, config.output, config.decimation, hist)?,
        })
    }

    /// Bytes of storage that [`MovingSumBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`MovingSumConfig::validate`].
    pub fn storage_bytes(config: &MovingSumConfig) -> Result<usize> {
        config.validate()?;
        let mut plan = Plan::default();
        plan.add::<T>(config.length)?;
        Ok(plan.bytes())
    }

    /// The output rate, `rate_in / decimation`.
    ///
    /// # Errors
    /// See [`MovingSumConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &MovingSumConfig, rate_in: Rate) -> Result<Rate> {
        config.validate()?;
        divide_rate(rate_in, config.decimation)
    }

    /// The configuration of the block.
    pub fn config(&self) -> MovingSumConfig {
        MovingSumConfig {
            length: self.state.length(),
            output: self.state.output(),
            decimation: self.state.decimation(),
        }
    }
}

impl<T: Sample + StreamElem, S: Storage> Block for MovingSumBlock<T, S>
where
    Sdrk: MovingSum<T>,
{
    type In = T;
    type Out = T;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[T], output: &mut [T]) -> Result<Progress> {
        Ok(Sdrk.moving_sum(&mut self.state, input, output)?)
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: self.state.ratio(),
            kind: self.state.ratio_kind(),
            delay: self.state.group_delay(),
        }
    }

    fn reset(&mut self) {
        self.state.reset();
    }

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        if DESCRIPTION.param(name).is_some() {
            Err(Error::ReadOnlyParameter)
        } else {
            unknown()
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config().get(name)
    }

    fn min_input(&self) -> usize {
        self.state.decimation()
    }

    /// The sums written before the input sample `rel_in`: the window of a sum ends at the last
    /// sample of its `decimation` inputs.
    fn map_index(&self, rel_in: u64) -> u64 {
        rel_in / (self.state.decimation() as u64).max(1)
    }

    /// The last of the `decimation` inputs of the sum; the delay counts from it to the center of
    /// the window.
    fn input_position(&self, rel_out: u64) -> Option<Delay> {
        let d = self.state.decimation() as u64;
        let last = rel_out.checked_mul(d)?.checked_add(d.checked_sub(1)?)?;
        Delay::new(last, 1).ok()
    }
}
