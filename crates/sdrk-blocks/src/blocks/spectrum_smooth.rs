//! `spectrum_smooth`: exponential smoothing per bin of spectrum frames over time.

use sdrk_core::num::flush_denormal;
use sdrk_kernels::{Progress, Rate};

use super::{
    FRAME_FFT_SIZE, FrameCall, MAX_FRAME_LEN, check_count, frame_call, frame_progress,
    frame_timing, unknown,
};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Frame, FrameIn, FrameOut};
use crate::storage::{Plan, Storage};

/// Smallest `alpha` (the parameter is above 0).
const MIN_ALPHA: f64 = 1e-6;

/// Description of the `spectrum_smooth` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "spectrum_smooth",
    summary: "Smooths spectrum frames per bin over time with an exponential average, for the eye.",
    details: "Keeps one value per bin, y[k], and writes it as a frame for every input frame of \
        fft_size values: y[k] += alpha * (x[k] - y[k]) on the values as they come (the dB \
        values of spectrum), in f32. A value that is not finite (NaN, +inf or -inf) means no \
        value and leaves y[k] unchanged; while y[k] holds no value the first finite x[k] is \
        taken as it is, so y[k] is only ever finite or NaN (no value yet) and recovers with \
        the next finite input. alpha 1 follows every frame, a small alpha smooths over \
        about 1 / alpha frames. reset clears every y[k] to no value. The metadata of the \
        input frame is passed on. Storage: fft_size f32 values (4 KiB at the default fft_size \
        of 1024). Pitfall: the average of dB values lies below the dB value of the average \
        power (by up to about 2.5 dB for noise), so the block is for display; for measurements \
        average the power with the averaging parameter of spectrum.",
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
        description: "The smoothed values per bin, NaN where no finite value came yet.",
    }],
    params: &[
        FRAME_FFT_SIZE,
        ParamDesc {
            name: "alpha",
            unit: Unit::Ratio,
            kind: ParamKind::F64 {
                min: MIN_ALPHA,
                max: 1.0,
                default: Some(0.2),
            },
            typical: "0.2; 0.05 for a calm display, 1 for no smoothing",
            mutability: Mutability::Runtime,
            description: "Weight of a new frame, above 0 (at least 1e-6) and at most 1.",
        },
    ],
    required: &[],
};

/// Configuration of [`SpectrumSmoothBlock`].
///
/// ```
/// use sdrk_blocks::SpectrumSmoothConfig;
/// let cfg = SpectrumSmoothConfig { fft_size: 1000, alpha: 0.1 };
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(48_000)?).is_ok());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectrumSmoothConfig {
    /// Values of a frame, 1 to 65536.
    pub fft_size: usize,
    /// Weight of a new frame, 1e-6 to 1.
    pub alpha: f64,
}

impl Default for SpectrumSmoothConfig {
    fn default() -> Self {
        Self {
            fft_size: 1024,
            alpha: 0.2,
        }
    }
}

impl SpectrumSmoothConfig {
    /// Checks the configuration.
    pub fn validate(&self, _rate_in: Rate) -> Result<()> {
        check_count("fft_size", self.fft_size, 1, MAX_FRAME_LEN)?;
        if !(self.alpha >= MIN_ALPHA && self.alpha <= 1.0) {
            return Err(Error::OutOfRange {
                name: "alpha",
                min: MIN_ALPHA,
                max: 1.0,
                got: self.alpha,
            });
        }
        Ok(())
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// ```
    /// use sdrk_blocks::{ParamValue, SpectrumSmoothConfig};
    /// let mut cfg = SpectrumSmoothConfig::default();
    /// cfg.set("alpha", ParamValue::F64(0.05))?;
    /// assert_eq!(cfg.alpha, 0.05);
    /// assert!(cfg.set("alpha", ParamValue::F64(0.0)).is_err());
    /// # Ok::<(), sdrk_blocks::Error>(())
    /// ```
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "fft_size" => self.fft_size = value.as_usize()?,
            "alpha" => self.alpha = value.as_f64()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "fft_size" => Ok(ParamValue::I64(self.fft_size as i64)),
            "alpha" => Ok(ParamValue::F64(self.alpha)),
            _ => unknown(),
        }
    }
}

/// One step of the smoothing of one bin: `y + alpha (x - y)` for a finite `x` (flushed below
/// 1e-30), `x` while `y` holds no value (NaN), `y` for a value of `x` that is not finite.
/// Where `x - y` overflows (finite values of opposite sign near the range of `f32`), the step
/// is `(1 - alpha) y + alpha x`, which stays finite.
///
/// Branch-free, for a `y` that is finite or NaN (the state of the block): a NaN `y` makes the
/// step NaN, and a finite `x` and `y` never do, so the step being NaN is the test for "no
/// value yet, take `x`".
#[inline]
pub(crate) fn smooth_step(y: f32, x: f32, alpha: f32) -> f32 {
    let d = x - y;
    let step = if d.abs() < f32::INFINITY {
        y + alpha * d
    } else {
        (1.0 - alpha) * y + alpha * x
    };
    let step = flush_denormal(step);
    let next = if step.is_nan() { x } else { step };
    if x.abs() < f32::INFINITY { next } else { y }
}

/// Exponential smoothing per bin over the spectrum frames.
///
/// ```
/// use sdrk_blocks::{
///     ArenaStorage, Block, FrameIn, FrameMeta, FrameOut, SpectrumSmoothBlock,
///     SpectrumSmoothConfig,
/// };
/// use sdrk_kernels::Rate;
/// let cfg = SpectrumSmoothConfig { fft_size: 2, alpha: 0.5 };
/// let rate = Rate::hz(48_000)?;
/// let bytes = SpectrumSmoothBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut arena = ArenaStorage::new(&mut mem);
/// let mut block = SpectrumSmoothBlock::new(&cfg, rate, &mut arena)?;
/// let meta = FrameMeta { first_sample: 0, averaged: 1, exponent: 0 };
/// let (mut values, mut out_meta) = ([0.0f32; 2], None);
/// for frame in [[-60.0, f32::NAN], [-40.0, -80.0]] {
///     let out = FrameOut { values: &mut values, meta: &mut out_meta };
///     block.process(FrameIn { values: &frame, meta }, out)?;
/// }
/// assert_eq!(values, [-50.0, -80.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SpectrumSmoothBlock<S: Storage> {
    config: SpectrumSmoothConfig,
    alpha: f32,
    state: S::Buf<f32>,
}

impl<S: Storage> core::fmt::Debug for SpectrumSmoothBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SpectrumSmoothBlock")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> SpectrumSmoothBlock<S> {
    /// Creates the block; the smoothed values per bin come from `storage`.
    pub fn new(config: &SpectrumSmoothConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        let mut state = storage.alloc::<f32>(config.fft_size)?;
        state.as_mut().fill(f32::NAN);
        Ok(Self {
            config: *config,
            alpha: config.alpha as f32,
            state,
        })
    }

    /// Exact bytes of storage the block needs for an arena that starts at a 16-byte aligned
    /// address.
    pub fn storage_bytes(config: &SpectrumSmoothConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        plan.add::<f32>(config.fft_size)?;
        Ok(plan.bytes())
    }

    /// The frames keep the rate of the samples they came from; this returns the input rate.
    pub fn rate_out(config: &SpectrumSmoothConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in)
    }

    /// The configuration in use.
    pub fn config(&self) -> &SpectrumSmoothConfig {
        &self.config
    }
}

impl<S: Storage> Block for SpectrumSmoothBlock<S> {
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
        let alpha = self.alpha;
        // Into the output, copied back into the state: a select into the state alone became a
        // masked store, and a store into the state in the same loop a chain through its
        // address at `neon`.
        let state = self.state.as_mut();
        for ((&s, &v), out) in state.iter().zip(x).zip(y.iter_mut()) {
            *out = smooth_step(s, v, alpha);
        }
        state.copy_from_slice(y);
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
        self.state.as_mut().fill(f32::NAN);
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match runtime_param(&DESCRIPTION, name, &value)? {
            "alpha" => {
                self.config.alpha = value.as_f64()?;
                self.alpha = self.config.alpha as f32;
                Ok(())
            }
            _ => unknown(),
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}
