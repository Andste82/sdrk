//! `fft`: one forward FFT per step of a lane stream.

use sdrk_core::C32;
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
use sdrk_kernels::{Progress, Sdrk};

use super::{unit_timing, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Lanes, LanesMut, LanesRef};
use crate::storage::{Plan, Storage};

const SCALE_OPTIONS: &[&str] = &["none", "unitary", "inverse"];

/// Description of the `fft` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "fft",
    summary: "Fast Fourier transform (fft) of every step of a lane stream: N samples in, N \
        carriers out.",
    details: "Reads a lane stream of width N, a power of two from 16 to 65536 (the symbols of \
        to_lanes), and writes the forward transform X[k] = sum over n of x[n] exp(-j 2 pi k n / \
        N) of each step as one step of the same width: lane k holds the carrier k for k below \
        N / 2 and the carrier k - N of the negative frequencies above. With shift the carriers \
        are in ascending order, lane k holds the carrier k - N / 2. scale none is the plain sum; \
        unitary multiplies it by 1 / sqrt(N), so that the power per step stays the same; inverse \
        by 1 / N. The tag of a step passes unchanged. The rate stays the same, delay 0. \
        subcarrier_demap, which reads the carriers of a symbol, expects the order without shift.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Lanes {
            elem: LaneElem::C32,
            width_param: "",
        }],
        description: "A lane stream whose width is the size of the transform.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Lanes {
            elem: LaneElem::C32,
            width_param: "",
        }],
        description: "The carriers of every step, the width and the tags of the input.",
    }],
    params: &[
        ParamDesc {
            name: "shift",
            unit: Unit::None,
            kind: ParamKind::Bool { default: false },
            typical: "false; true for a display from the lowest to the highest frequency",
            mutability: Mutability::Build,
            description: "Puts carrier 0 into the middle: lane k holds the carrier k - N / 2.",
        },
        ParamDesc {
            name: "scale",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: SCALE_OPTIONS,
                default: 0,
            },
            typical: "none",
            mutability: Mutability::Build,
            description: "The factor of the result: none (1), unitary (1 / sqrt(N)) or inverse \
                (1 / N).",
        },
    ],
    required: &[],
};

/// The factor of the output of [`FftBlock`], rounded once to `f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum FftScaling {
    /// The plain sum, no multiplication.
    #[default]
    None,
    /// `1 / sqrt(N)`.
    Unitary,
    /// `1 / N`.
    Inverse,
}

/// Configuration of [`FftBlock`].
///
/// ```
/// use sdrk_blocks::{FftConfig, FftScaling};
/// let cfg = FftConfig::default();
/// assert_eq!((cfg.shift, cfg.scale), (false, FftScaling::None));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FftConfig {
    /// Carrier 0 in lane `N / 2` instead of lane 0.
    pub shift: bool,
    /// The factor of the result.
    pub scale: FftScaling,
}

impl FftConfig {
    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "shift" => self.shift = value.as_bool()?,
            "scale" => {
                self.scale = match value.as_choice()? {
                    1 => FftScaling::Unitary,
                    2 => FftScaling::Inverse,
                    _ => FftScaling::None,
                };
            }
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
            "shift" => Ok(ParamValue::Bool(self.shift)),
            "scale" => Ok(ParamValue::Choice(match self.scale {
                FftScaling::None => 0,
                FftScaling::Unitary => 1,
                FftScaling::Inverse => 2,
            })),
            _ => unknown(),
        }
    }
}

/// The forward FFT of every step of a `C32` lane stream: the kernel `fft`, one call per step, and
/// for a `scale` other than `none` one product per value. Storage: the `N / 2` twiddles.
///
/// ```
/// use sdrk_blocks::{
///     AlignedBytes, ArenaStorage, Block, FftBlock, FftConfig, LanesMut, LanesRef,
/// };
/// use sdrk_kernels::C32;
/// let mut mem = AlignedBytes([0u8; 64]);
/// let mut arena = ArenaStorage::new(&mut mem.0);
/// let mut fft = FftBlock::new(&FftConfig::default(), 16, &mut arena)?;
/// let input = [C32::new(1.0, 0.0); 16];
/// let (mut data, mut tags) = ([C32::default(); 16], [0]);
/// fft.process(LanesRef::new(&input, &[7], 16)?, LanesMut::new(&mut data, &mut tags, 16)?)?;
/// assert_eq!(data[0], C32::new(16.0, 0.0)); // a constant is carrier 0
/// assert_eq!(tags, [7]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct FftBlock<S: Storage> {
    config: FftConfig,
    plan: FftPlan<C32, S::Buf<C32>>,
    /// The factor of the output; `None` for `scale` `none`.
    factor: Option<f32>,
}

impl<S: Storage> core::fmt::Debug for FftBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FftBlock")
            .field("config", &self.config)
            .field("width", &self.plan.len())
            .finish_non_exhaustive()
    }
}

/// `InvalidParameter` of `width` unless `width` is a size of the transform.
fn check_width(width: usize) -> Result<()> {
    if width.is_power_of_two() && (16..=65_536).contains(&width) {
        Ok(())
    } else {
        Err(Error::InvalidParameter {
            name: "width",
            reason: "fft needs a lane stream whose width is a power of two from 16 to 65536",
        })
    }
}

impl<S: Storage> FftBlock<S> {
    /// Creates the block for an input of `width` lanes.
    ///
    /// # Errors
    /// `InvalidParameter` (`width`) unless `width` is a power of two from 16 to 65 536;
    /// `Storage` if the storage is too small.
    pub fn new(config: &FftConfig, width: usize, storage: &mut S) -> Result<Self> {
        check_width(width)?;
        let n = width as f64;
        Ok(Self {
            config: *config,
            plan: FftPlan::new(width, storage.alloc::<C32>(width / 2)?)?,
            factor: match config.scale {
                FftScaling::None => None,
                FftScaling::Unitary => Some((1.0 / libm::sqrt(n)) as f32),
                FftScaling::Inverse => Some((1.0 / n) as f32),
            },
        })
    }

    /// Bytes of storage that [`FftBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// `InvalidParameter` (`width`), as [`FftBlock::new`].
    pub fn storage_bytes(width: usize) -> Result<usize> {
        check_width(width)?;
        let mut plan = Plan::default();
        plan.add::<C32>(width / 2)?;
        Ok(plan.bytes())
    }

    /// The width of the input and the output, the size of the transform.
    pub fn width(&self) -> usize {
        self.plan.len()
    }
}

impl<S: Storage> Block for FftBlock<S> {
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
        let n = self.plan.len();
        for got in [input.width(), output.width()] {
            if got != n {
                return Err(Error::Core(sdrk_core::Error::LengthMismatch {
                    expected: n,
                    got,
                }));
            }
        }
        let steps = input.steps().min(output.steps());
        for (i, (x, &tag)) in input
            .data()
            .chunks_exact(n)
            .zip(input.tags())
            .take(steps)
            .enumerate()
        {
            let Some((step, out_tag)) = output.step_and_tag_mut(i) else {
                break;
            };
            *out_tag = tag;
            step.copy_from_slice(x);
            Sdrk.fft(&self.plan, step, Direction::Forward, Scaling::Default)?;
            if self.config.shift {
                let (low, high) = step.split_at_mut(n / 2);
                low.swap_with_slice(high);
            }
            if let Some(factor) = self.factor {
                for v in step {
                    *v = C32::new(v.re * factor, v.im * factor);
                }
            }
        }
        Ok(Progress {
            consumed: steps,
            produced: steps,
        })
    }

    fn timing(&self) -> BlockTiming {
        unit_timing()
    }

    fn reset(&mut self) {}

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        if DESCRIPTION.param(name).is_some() {
            Err(Error::ReadOnlyParameter)
        } else {
            unknown()
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }

    fn min_input(&self) -> usize {
        1
    }
}
