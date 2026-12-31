//! `spectrum_reduce`: a spectrum frame with fewer bins, each the maximum of the bins it covers.

use core::marker::PhantomData;

use sdrk_kernels::{Progress, Rate};

use super::{
    FRAME_FFT_SIZE, FrameCall, MAX_FRAME_LEN, check_count, frame_call, frame_progress,
    frame_timing, unknown,
};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Frame, FrameIn, FrameOut};
use crate::storage::{Plan, Storage};

/// Description of the `spectrum_reduce` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "spectrum_reduce",
    summary: "Reduces a spectrum frame to fewer bins, each the maximum of the input bins it covers.",
    details: "Takes a frame of fft_size values (the dB values of spectrum, in its order) and \
        writes a frame of bins values: output bin i is the largest of the input bins from \
        floor(i * fft_size / bins) up to, not including, ceil((i + 1) * fft_size / bins). \
        Every input bin is covered, and where bins does not divide fft_size neighbouring \
        output bins share an input bin, so a single strong bin survives at every position: \
        no narrow signal is lost on a display narrower than the spectrum. A value that is not \
        finite (NaN, +inf or -inf) means no value and is skipped; an output bin without any \
        finite input is NaN. The metadata of the input frame is passed on. The block keeps no \
        state and needs no storage.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Frame {
            len_param: "fft_size",
        }],
        description: "Spectrum frames of fft_size values, for example in dB.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Frame { len_param: "bins" }],
        description: "Frames of bins values, in the unit and order of the input.",
    }],
    params: &[
        FRAME_FFT_SIZE,
        ParamDesc {
            name: "bins",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: MAX_FRAME_LEN as i64,
                default: None,
            },
            typical: "1000 for a display 1000 pixels wide",
            mutability: Mutability::Build,
            description: "Number of values of an output frame, any integer from 1 to fft_size.",
        },
    ],
    required: &["bins"],
};

/// Configuration of [`SpectrumReduceBlock`].
///
/// ```
/// use sdrk_blocks::SpectrumReduceConfig;
/// let cfg = SpectrumReduceConfig { fft_size: 4096, bins: 1000 };
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(2_400_000)?).is_ok());
/// let wider = SpectrumReduceConfig { fft_size: 512, bins: 1000 };
/// assert!(wider.validate(sdrk_kernels::Rate::hz(2_400_000)?).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpectrumReduceConfig {
    /// Values of an input frame, 1 to 65536.
    pub fft_size: usize,
    /// Values of an output frame, 1 to `fft_size` (required; the default holds the typical
    /// value).
    pub bins: usize,
}

impl Default for SpectrumReduceConfig {
    fn default() -> Self {
        Self {
            fft_size: 1024,
            bins: 1000,
        }
    }
}

impl SpectrumReduceConfig {
    /// Checks the configuration.
    pub fn validate(&self, _rate_in: Rate) -> Result<()> {
        check_count("fft_size", self.fft_size, 1, MAX_FRAME_LEN)?;
        check_count("bins", self.bins, 1, self.fft_size)
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// ```
    /// use sdrk_blocks::{ParamValue, SpectrumReduceConfig};
    /// let mut cfg = SpectrumReduceConfig::default();
    /// cfg.set("bins", ParamValue::I64(640))?;
    /// assert_eq!(cfg.bins, 640);
    /// # Ok::<(), sdrk_blocks::Error>(())
    /// ```
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "fft_size" => self.fft_size = value.as_usize()?,
            "bins" => self.bins = value.as_usize()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "fft_size" => Ok(ParamValue::I64(self.fft_size as i64)),
            "bins" => Ok(ParamValue::I64(self.bins as i64)),
            _ => unknown(),
        }
    }
}

/// One value into the running maximum: a value that is not finite becomes -inf, which no
/// finite value loses to; `v > acc`, so of equal values the first stays (`0.0` after `-0.0`
/// keeps `-0.0`). Branch-free.
#[allow(
    clippy::inline_always,
    reason = "one select per value of the inner loops"
)]
#[inline(always)]
fn take(acc: f32, v: f32) -> f32 {
    let v = if v.abs() < f32::INFINITY {
        v
    } else {
        f32::NEG_INFINITY
    };
    if v > acc { v } else { acc }
}

/// The reduction of the frame `input` into `output`, `n = step m + rest` with `m` the length
/// of `output`. An output bin covers `step`, `step + 1` or `step + 2` input bins (the floors
/// of its bounds differ by `step` or `step + 1`, and the upper bound is one more where the
/// division leaves a rest): the first `step` in a loop, `W` long when `W` is not 0 (the loop
/// then fully unrolled), the two after them each only where it lies below the upper bound.
/// The bounds by steps, without a division per bin: before bin i, `from` is floor(i n / m)
/// and `rem` is i n mod m; one bin further, i n grows by `n`.
#[allow(
    clippy::inline_always,
    reason = "one copy per fixed loop length, inlined into its arm of the match"
)]
#[inline(always)]
fn reduce<const W: usize>(input: &[f32], output: &mut [f32], step: usize, rest: usize) {
    let (bins, last) = (output.len(), input.len().saturating_sub(1));
    let step = if W == 0 { step } else { W };
    let (mut from, mut rem) = (0usize, 0usize);
    for out in output.iter_mut() {
        let (mut next, mut next_rem) = (from + step, rem + rest);
        if next_rem >= bins {
            next_rem -= bins;
            next += 1;
        }
        // ceil((i + 1) n / m): the floor, one more where the division leaves a rest.
        let to = next + usize::from(next_rem != 0);
        let mut acc = f32::NEG_INFINITY;
        for &v in input.get(from..from + step).unwrap_or_default() {
            acc = take(acc, v);
        }
        for k in [from + step, from + step + 1] {
            let v = input.get(k.min(last)).copied().unwrap_or(f32::NEG_INFINITY);
            acc = take(acc, if k < to { v } else { f32::NEG_INFINITY });
        }
        // -inf: no finite value in the range.
        *out = if acc == f32::NEG_INFINITY {
            f32::NAN
        } else {
            acc
        };
        (from, rem) = (next, next_rem);
    }
}

/// Fewer bins per frame, each the maximum of the input bins it covers.
///
/// ```
/// use sdrk_blocks::{
///     ArenaStorage, Block, FrameIn, FrameMeta, FrameOut, SpectrumReduceBlock,
///     SpectrumReduceConfig,
/// };
/// use sdrk_kernels::Rate;
/// let cfg = SpectrumReduceConfig { fft_size: 5, bins: 2 };
/// let mut arena = ArenaStorage::new(&mut []);
/// let mut block = SpectrumReduceBlock::new(&cfg, Rate::hz(48_000)?, &mut arena)?;
/// let meta = FrameMeta { first_sample: 0, averaged: 1, exponent: 0 };
/// let input = FrameIn { values: &[-90.0, -20.0, -80.0, -70.0, f32::NAN], meta };
/// let (mut values, mut out_meta) = ([0.0f32; 2], None);
/// let out = FrameOut { values: &mut values, meta: &mut out_meta };
/// let p = block.process(input, out)?;
/// assert_eq!((p.consumed, p.produced), (1, 1));
/// // Bin 0 covers the input bins 0 to 2, bin 1 the input bins 2 to 4 (bin 2 is shared).
/// assert_eq!(values, [-20.0, -70.0]);
/// assert_eq!(out_meta, Some(meta));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct SpectrumReduceBlock<S: Storage> {
    config: SpectrumReduceConfig,
    _marker: PhantomData<fn() -> S>,
}

impl<S: Storage> SpectrumReduceBlock<S> {
    /// Creates the block; it needs no storage.
    pub fn new(config: &SpectrumReduceConfig, rate_in: Rate, _storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        Ok(Self {
            config: *config,
            _marker: PhantomData,
        })
    }

    /// Exact bytes of storage the block needs (zero).
    pub fn storage_bytes(config: &SpectrumReduceConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        Ok(Plan::default().bytes())
    }

    /// The frames keep the rate of the samples they came from; this returns the input rate.
    pub fn rate_out(config: &SpectrumReduceConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in)
    }

    /// The configuration in use.
    pub fn config(&self) -> &SpectrumReduceConfig {
        &self.config
    }
}

impl<S: Storage> Block for SpectrumReduceBlock<S> {
    type In = Frame;
    type Out = Frame;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn frame_len(&self) -> usize {
        self.config.bins
    }

    fn process(&mut self, input: FrameIn<'_>, output: FrameOut<'_>) -> Result<Progress> {
        let (n, m) = (self.config.fft_size, self.config.bins);
        let Some(FrameCall { x, y, meta }) = frame_call(input, output, n, m)? else {
            return Ok(frame_progress(false));
        };
        let (q, r) = (n / m, n % m);
        // The short ranges of a display (`n` up to five times `m`) with the loop unrolled.
        match q {
            1 => reduce::<1>(x, y, q, r),
            2 => reduce::<2>(x, y, q, r),
            3 => reduce::<3>(x, y, q, r),
            4 => reduce::<4>(x, y, q, r),
            _ => reduce::<0>(x, y, q, r),
        }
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

    fn reset(&mut self) {}

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let _ = crate::block::runtime_param(&DESCRIPTION, name, &value)?;
        unknown()
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}
