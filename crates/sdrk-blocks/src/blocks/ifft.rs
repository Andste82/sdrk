//! `ifft`: one inverse FFT per step of a lane stream, the transmit side of `fft`.

use sdrk_core::C32;
use sdrk_core::kernels::fft::{Direction, FftPlan};
use sdrk_kernels::Progress;

use super::fft::{FftScaling, SCALE_OPTIONS, check_width, transform_steps};
use super::{unit_timing, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Lanes, LanesMut, LanesRef};
use crate::storage::{Plan, Storage};

/// The `scale` parameter.
pub(crate) const SCALE_PARAM: ParamDesc = ParamDesc {
    name: "scale",
    unit: Unit::None,
    kind: ParamKind::Choice {
        options: SCALE_OPTIONS,
        default: FftScaling::Inverse.index(),
    },
    typical: "inverse",
    mutability: Mutability::Build,
    description: "The factor of the plain sum: none (1), unitary (1 / sqrt(N)) or inverse \
        (1 / N).",
};

/// Description of the `ifft` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "ifft",
    summary: "Inverse fast Fourier transform (ifft) of every step of a lane stream: N carriers in, \
        N samples out.",
    details: "Reads a lane stream of width N, a power of two from 16 to 65536 (the carriers of \
        subcarrier_map), and writes the inverse transform x[n] = sum over k of X[k] exp(j 2 pi k n \
        / N) of each step as one step of the same width: the transmit side of fft. Lane k holds \
        the carrier k for k below N / 2 and the carrier k - N of the negative frequencies above. \
        With shift the carriers are in ascending order, lane k holds the carrier k - N / 2. scale \
        inverse multiplies the sum by 1 / N, so that ifft gives back the input of an fft with the \
        scale none; unitary by 1 / sqrt(N), so that the power per step stays the same (fft with \
        unitary); none leaves the plain sum. The tag of a step passes unchanged. The rate stays the \
        same, delay 0. from_lanes writes the steps as a stream of symbols with their guard \
        intervals.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Lanes {
            elem: LaneElem::C32,
            width_param: "",
        }],
        description: "The carriers of every step, a lane stream whose width is the size of the \
            transform.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Lanes {
            elem: LaneElem::C32,
            width_param: "",
        }],
        description: "The samples of every step in their order, the width and the tags of the \
            input.",
    }],
    params: &[
        ParamDesc {
            name: "shift",
            unit: Unit::None,
            kind: ParamKind::Bool { default: false },
            typical: "false; true for carriers from the lowest to the highest frequency",
            mutability: Mutability::Build,
            description: "Reads carrier 0 from the middle: lane k holds the carrier k - N / 2.",
        },
        SCALE_PARAM,
    ],
    required: &[],
};

/// Configuration of [`IfftBlock`].
///
/// ```
/// use sdrk_blocks::{FftScaling, IfftConfig};
/// let cfg = IfftConfig::default();
/// assert_eq!((cfg.shift, cfg.scale), (false, FftScaling::Inverse));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IfftConfig {
    /// Carrier 0 in lane `N / 2` instead of lane 0.
    pub shift: bool,
    /// The factor of the result against the plain sum.
    pub scale: FftScaling,
}

impl Default for IfftConfig {
    fn default() -> Self {
        Self {
            shift: false,
            scale: FftScaling::Inverse,
        }
    }
}

impl IfftConfig {
    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "shift" => self.shift = value.as_bool()?,
            "scale" => self.scale = FftScaling::from_index(value.as_choice()?),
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
            "scale" => Ok(ParamValue::Choice(self.scale.index())),
            _ => unknown(),
        }
    }
}

/// The inverse FFT of every step of a `C32` lane stream: the kernel `fft`, one call per step, whose
/// inverse has the factor `1 / N` of `scale` `inverse`; the other factors cost one product per
/// value. Storage: the `N / 2` twiddles.
///
/// ```
/// use sdrk_blocks::{
///     AlignedBytes, ArenaStorage, Block, IfftBlock, IfftConfig, LanesMut, LanesRef,
/// };
/// use sdrk_kernels::C32;
/// let mut mem = AlignedBytes([0u8; 64]);
/// let mut arena = ArenaStorage::new(&mut mem.0);
/// let mut ifft = IfftBlock::new(&IfftConfig::default(), 16, &mut arena)?;
/// let mut input = [C32::default(); 16];
/// input[0] = C32::new(16.0, 0.0);
/// let (mut data, mut tags) = ([C32::default(); 16], [0]);
/// ifft.process(LanesRef::new(&input, &[7], 16)?, LanesMut::new(&mut data, &mut tags, 16)?)?;
/// assert_eq!(data, [C32::new(1.0, 0.0); 16]); // carrier 0 is a constant
/// assert_eq!(tags, [7]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct IfftBlock<S: Storage> {
    config: IfftConfig,
    plan: FftPlan<C32, S::Buf<C32>>,
    /// The factor of the output of the kernel; `None` for `scale` `inverse`.
    factor: Option<f32>,
}

impl<S: Storage> core::fmt::Debug for IfftBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IfftBlock")
            .field("config", &self.config)
            .field("width", &self.plan.len())
            .finish_non_exhaustive()
    }
}

impl<S: Storage> IfftBlock<S> {
    /// Creates the block for an input of `width` lanes.
    ///
    /// # Errors
    /// `InvalidParameter` (`width`) unless `width` is a power of two from 16 to 65 536;
    /// `Storage` if the storage is too small.
    pub fn new(config: &IfftConfig, width: usize, storage: &mut S) -> Result<Self> {
        check_width(width)?;
        let n = width as f64;
        Ok(Self {
            config: *config,
            plan: FftPlan::new(width, storage.alloc::<C32>(width / 2)?)?,
            // The kernel divides by N.
            factor: match config.scale {
                FftScaling::None => Some(n as f32),
                FftScaling::Unitary => Some(libm::sqrt(n) as f32),
                FftScaling::Inverse => None,
            },
        })
    }

    /// Bytes of storage that [`IfftBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// `InvalidParameter` (`width`), as [`IfftBlock::new`].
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

impl<S: Storage> Block for IfftBlock<S> {
    type In = Lanes<C32>;
    type Out = Lanes<C32>;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: LanesRef<'_, C32>, output: LanesMut<'_, C32>) -> Result<Progress> {
        transform_steps(
            &self.plan,
            Direction::Inverse,
            self.config.shift,
            self.factor,
            input,
            output,
        )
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
