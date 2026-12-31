//! `spectrum_hold`: the maximum per bin of every spectrum frame since the last reset.

use sdrk_kernels::{Progress, Rate};

use super::{
    FRAME_FFT_SIZE, FrameCall, MAX_FRAME_LEN, check_count, frame_call, frame_progress,
    frame_timing, unknown,
};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{BlockDescription, PortDesc, PortType};
use crate::error::{Error, Result};
use crate::ports::{Frame, FrameIn, FrameOut};
use crate::storage::{Plan, Storage};

/// Description of the `spectrum_hold` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "spectrum_hold",
    summary: "Holds the maximum per bin of every spectrum frame since the last reset (max hold).",
    details: "Keeps one value per bin, y[k], and writes it as a frame for every input frame of \
        fft_size values: y[k] = max(y[k], x[k]) over the finite inputs; while y[k] holds no \
        value it takes x[k]. A value that is not finite (NaN, +inf or -inf) means no value and \
        leaves y[k] unchanged, so y[k] is only ever finite or NaN (no value yet). reset clears \
        every y[k] to no value, for example after a retune. The metadata of the input frame is \
        passed on. Storage: fft_size f32 values (4 KiB at the default fft_size of 1024).",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Frame {
            len_param: "fft_size",
        }],
        description: "Spectrum frames of fft_size values, for example in dB.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Frame {
            len_param: "fft_size",
        }],
        description: "The maximum per bin since the last reset, NaN where no finite value came.",
    }],
    params: &[FRAME_FFT_SIZE],
    required: &[],
};

/// Configuration of [`SpectrumHoldBlock`].
///
/// ```
/// use sdrk_blocks::SpectrumHoldConfig;
/// let cfg = SpectrumHoldConfig { fft_size: 1000 };
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(48_000)?).is_ok());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpectrumHoldConfig {
    /// Values of a frame, 1 to 65536.
    pub fft_size: usize,
}

impl Default for SpectrumHoldConfig {
    fn default() -> Self {
        Self { fft_size: 1024 }
    }
}

impl SpectrumHoldConfig {
    /// Checks the configuration.
    pub fn validate(&self, _rate_in: Rate) -> Result<()> {
        check_count("fft_size", self.fft_size, 1, MAX_FRAME_LEN)
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// ```
    /// use sdrk_blocks::{ParamValue, SpectrumHoldConfig};
    /// let mut cfg = SpectrumHoldConfig::default();
    /// cfg.set("fft_size", ParamValue::I64(1000))?;
    /// assert_eq!(cfg.fft_size, 1000);
    /// # Ok::<(), sdrk_blocks::Error>(())
    /// ```
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "fft_size" => self.fft_size = value.as_usize()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "fft_size" => Ok(ParamValue::I64(self.fft_size as i64)),
            _ => unknown(),
        }
    }
}

/// Max hold per bin over the spectrum frames since the last reset.
///
/// ```
/// use sdrk_blocks::{
///     ArenaStorage, Block, FrameIn, FrameMeta, FrameOut, SpectrumHoldBlock, SpectrumHoldConfig,
/// };
/// use sdrk_kernels::Rate;
/// let cfg = SpectrumHoldConfig { fft_size: 3 };
/// let rate = Rate::hz(48_000)?;
/// let bytes = SpectrumHoldBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut arena = ArenaStorage::new(&mut mem);
/// let mut block = SpectrumHoldBlock::new(&cfg, rate, &mut arena)?;
/// let meta = FrameMeta { first_sample: 0, averaged: 1, exponent: 0 };
/// let (mut values, mut out_meta) = ([0.0f32; 3], None);
/// for frame in [[-50.0, f32::NAN, -70.0], [-60.0, -40.0, f32::INFINITY]] {
///     let out = FrameOut { values: &mut values, meta: &mut out_meta };
///     block.process(FrameIn { values: &frame, meta }, out)?;
/// }
/// assert_eq!(values, [-50.0, -40.0, -70.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SpectrumHoldBlock<S: Storage> {
    config: SpectrumHoldConfig,
    hold: S::Buf<f32>,
}

impl<S: Storage> core::fmt::Debug for SpectrumHoldBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SpectrumHoldBlock")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> SpectrumHoldBlock<S> {
    /// Creates the block; the values held per bin come from `storage`.
    pub fn new(config: &SpectrumHoldConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        let mut hold = storage.alloc::<f32>(config.fft_size)?;
        hold.as_mut().fill(f32::NAN);
        Ok(Self {
            config: *config,
            hold,
        })
    }

    /// Exact bytes of storage the block needs for an arena that starts at a 16-byte aligned
    /// address.
    pub fn storage_bytes(config: &SpectrumHoldConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        plan.add::<f32>(config.fft_size)?;
        Ok(plan.bytes())
    }

    /// The frames keep the rate of the samples they came from; this returns the input rate.
    pub fn rate_out(config: &SpectrumHoldConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in)
    }

    /// The configuration in use.
    pub fn config(&self) -> &SpectrumHoldConfig {
        &self.config
    }
}

impl<S: Storage> Block for SpectrumHoldBlock<S> {
    type In = Frame;
    type Out = Frame;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn frame_len(&self) -> usize {
        self.config.fft_size
    }

    fn process(&mut self, input: FrameIn<'_>, output: FrameOut<'_>) -> Result<Progress> {
        let n = self.config.fft_size;
        let Some(FrameCall { x, y, meta }) = frame_call(input, output, n, n)? else {
            return Ok(frame_progress(false));
        };
        // A select into the output, copied back into the state: a store of `v` only where it
        // is taken became a masked store or a branch per lane, and a store into the state in
        // the same loop a chain through its address at `neon`.
        let hold = self.hold.as_mut();
        #[allow(
            clippy::needless_bitwise_bool,
            reason = "both sides are compares; `&` and `|` keep the select free of branches"
        )]
        for ((&o, &v), out) in hold.iter().zip(x).zip(y.iter_mut()) {
            let take = (v.abs() < f32::INFINITY) & (o.is_nan() | (v > o));
            *out = if take { v } else { o };
        }
        hold.copy_from_slice(y);
        *meta = Some(input.meta);
        Ok(frame_progress(true))
    }

    fn timing(&self) -> BlockTiming {
        frame_timing()
    }

    fn min_input(&self) -> usize {
        1
    }

    fn map_index(&self, rel_in: u64) -> u64 {
        rel_in
    }

    fn reset(&mut self) {
        self.hold.as_mut().fill(f32::NAN);
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let _ = crate::block::runtime_param(&DESCRIPTION, name, &value)?;
        unknown()
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}
