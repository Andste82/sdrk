//! `depuncture`: the soft bits of a punctured code back at their mother positions, an erasure
//! 0.0 at every punctured one; the receive side of `puncture` (B-depuncture-1 to
//! B-depuncture-3).

use core::marker::PhantomData;

use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};

use super::puncture::{Engine, PUNCTURE_PARAMS, PunctureConfig, set_runtime};
use crate::block::{Block, BlockTiming, ParamValue, check_runtime};
use crate::describe::{BlockDescription, PortDesc, PortType};
use crate::error::{Error, Result};
use crate::storage::{Plan, Storage};

/// Description of the `depuncture` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "depuncture",
    summary: "Puts received soft bits back at their mother-code positions, with 0.0 at every punctured one.",
    details: "The inverse of puncture with the same parameters: reads the received soft bits \
        and writes the soft bits of the mother code of rate 1/outputs, the received value where \
        the pattern (rule pattern) or the index rule (rule index) sends a bit and exactly 0.0 \
        (an erasure, no information) everywhere else; the padding bits of a block are skipped. \
        Mode block applies the whole profile to every block of the stream (counted from the \
        start or the last reset: the input must start at a block start), mode stream repeats \
        one pattern. The profile and its arguments are runtime parameters (a DAB sub-channel \
        changes with the service): a change takes effect at the next block start, an invalid \
        combination is refused and leaves the profile unchanged. The erasures of a block are \
        written without waiting for input; a new block starts only with input at hand. The \
        output goes to viterbi with block_bits the mother bits of a block. The rate rises by \
        the inverse code rate.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::F32],
        description: "The received soft bits; above 0 is a 1.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::F32],
        description: "The soft bits of the mother code, 0.0 at every punctured position.",
    }],
    params: PUNCTURE_PARAMS,
    required: &[],
};

/// Depuncturing: `f32` received soft bits in, `f32` mother-code soft bits out with an erasure
/// 0.0 at every punctured position ([`PunctureConfig`]). The block needs no storage.
///
/// The inverse of [`PunctureBlock`](crate::PunctureBlock) with the same configuration:
/// `depuncture(puncture(v))` keeps the sent values of `v` and erases the others. Timing:
/// `RatioKind::Variable` with the inverse code rate of the profile, delay 0.
///
/// ```
/// use sdrk_kernels::Rate;
/// use sdrk_blocks::{ArenaStorage, Block, DepunctureBlock, ParamValue, PunctureConfig};
/// let mut cfg = PunctureConfig::default();
/// cfg.set("outputs", ParamValue::I64(2))?;
/// cfg.set("mode", ParamValue::Choice(1))?; // stream
/// cfg.set("profile", ParamValue::Choice(6))?; // dvb_3_4: X1 Y1 Y2 X3
/// let mut arena = ArenaStorage::new(&mut []);
/// let mut d = DepunctureBlock::new(&cfg, Rate::hz(1000)?, &mut arena)?;
/// let mut out = [9.0f32; 6];
/// let r = d.process(&[0.5, -1.0, 2.0, -0.25], &mut out)?;
/// assert_eq!((r.consumed, r.produced), (4, 6));
/// assert_eq!(out, [0.5, -1.0, 0.0, 2.0, -0.25, 0.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct DepunctureBlock<S: Storage> {
    config: PunctureConfig,
    engine: Engine,
    _storage: PhantomData<fn() -> S>,
}

impl<S: Storage> DepunctureBlock<S> {
    /// Creates the block; it needs no storage.
    ///
    /// # Errors
    /// `InvalidParameter` for a configuration without a valid profile or rule.
    pub fn new(config: &PunctureConfig, _rate_in: Rate, _storage: &mut S) -> Result<Self> {
        Ok(Self {
            config: *config,
            engine: Engine::new(config)?,
            _storage: PhantomData,
        })
    }

    /// Exact bytes of storage the block needs (zero).
    ///
    /// # Errors
    /// None in practice.
    pub fn storage_bytes(_config: &PunctureConfig, _rate_in: Rate) -> Result<usize> {
        Ok(Plan::default().bytes())
    }

    /// The output rate: the input rate divided by the code rate of the profile.
    ///
    /// # Errors
    /// The errors of the configuration.
    pub fn rate_out(config: &PunctureConfig, rate_in: Rate) -> Result<Rate> {
        let r = Engine::new(config)?.coded_per_mother()?;
        Ok(rate_in.scale(Ratio::new(r.den(), r.num())?)?)
    }

    /// The configuration of the block.
    pub fn config(&self) -> PunctureConfig {
        self.config
    }
}

impl<S: Storage> Block for DepunctureBlock<S> {
    type In = f32;
    type Out = f32;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<Progress> {
        Ok(self.engine.run::<true>(input, output))
    }

    fn timing(&self) -> BlockTiming {
        let r = self.engine.coded_per_mother().unwrap_or(Ratio::ONE);
        BlockTiming {
            ratio: Ratio::new(r.den(), r.num()).unwrap_or(Ratio::ONE),
            kind: RatioKind::Variable,
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.engine.reset();
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        set_runtime(
            &DESCRIPTION,
            &mut self.config,
            &mut self.engine,
            name,
            value,
        )
    }

    fn check_param(&self, name: &str, value: &ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        check_runtime(p, value)?;
        let mut next = self.config;
        next.set(p.name, *value)?;
        next.validate()
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }

    fn min_input(&self) -> usize {
        1
    }
}
