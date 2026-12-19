//! `preemph_limit`: pre-emphasis and peak limiter for the audio of an FM transmitter, mono
//! (`f32`, `Q15`) or stereo (`C32`, one gain for both channels).

use core::marker::PhantomData;

use sdrk_core::kernels::preemph_limit::{
    PreemphLimit, PreemphLimitState, PreemphLimitStereo, PreemphLimitStereoState,
};
use sdrk_kernels::{C32, Progress, Rate, Sdrk};

use super::{head, head_mut, hz, unit_timing, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::design::{PREEMPHASIS_MIN_RATE_HZ, preemphasis_coefs};
use crate::error::{Error, Result};
use crate::ports::StreamElem;
use crate::sample::BlockReal;
use crate::storage::{Plan, Storage};

/// Description of the `preemph_limit` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "preemph_limit",
    summary: "Pre-emphasis and peak limiter for the audio of an FM transmitter.",
    details: "Applies a first-order pre-emphasis (gain 1 at DC, +6 dB per octave above \
        1 / (2 pi tau), a pole at one 2.4th of the sample rate) and then limits the peak of the \
        result to limit times full scale, in one pass. The limiter has an instant attack, so no \
        sample exceeds the limit; it holds the gain for hold_s and then recovers it with the \
        time constant release_s. A pre-emphasis of 0 switches the filter off and leaves the \
        limiter. Non-finite f32 input counts as zero. Place it directly before fm_mod, at the \
        rate of the modulator: a filter or resampler between the limiter and the modulator \
        raises the peaks again. Measured with overdriven noise: limiting at 48 kHz and then \
        resampling to 240 kHz reached 1.41 times the limit, limiting at 240 kHz kept it at \
        1.0. When a channel filter must follow (the voice band of narrow-band FM), set limit \
        below 1 to leave room for its overshoot. limit 1.0 keeps the peak deviation at the \
        deviation_hz of fm_mod. Pitfalls: a pre-emphasis needs an input rate of at least \
        40 kHz; 530 us amplifies by 36 dB at 48 kHz Nyquist, so the limiter works hard on \
        unfiltered audio. Stereo: c32 input carries the left channel in re and the right \
        channel in im (the kind chooses the stereo variant by the input type); both channels \
        get their own pre-emphasis and one common gain, so a loud channel does not move the \
        stereo image. In a stereo transmitter it runs at the audio rate before the up-sampling \
        resample and fm_stereo_mod; the multiplex of fm_stereo_mod keeps its peak at main plus \
        pilot for audio within the limit.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::F32, PortType::Q15, PortType::C32],
        description: "Real audio at the rate of the modulator, or stereo audio (c32, re left, \
            im right).",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::F32, PortType::Q15, PortType::C32],
        description: "Pre-emphasised and limited audio; same type and rate as the input.",
    }],
    params: &[
        ParamDesc {
            name: "preemphasis_us",
            unit: Unit::Microseconds,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 1000.0,
                default: Some(50.0),
            },
            typical: "50 (Europe), 75 (North America), 530 for two-way radio, 0 for none",
            mutability: Mutability::Build,
            description: "Time constant of the pre-emphasis in microseconds; 0 switches the \
                filter off.",
        },
        ParamDesc {
            name: "limit",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: 0.1,
                max: 1.0,
                default: Some(1.0),
            },
            typical: "1.0 before fm_mod, 0.85 when a filter follows",
            mutability: Mutability::Runtime,
            description: "Peak of the output as a fraction of full scale.",
        },
        ParamDesc {
            name: "hold_s",
            unit: Unit::Seconds,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 1.0,
                default: Some(0.02),
            },
            typical: "0.02 (covers 50 Hz)",
            mutability: Mutability::Build,
            description: "Time the gain stays constant after the last peak.",
        },
        ParamDesc {
            name: "release_s",
            unit: Unit::Seconds,
            kind: ParamKind::F64 {
                min: 0.001,
                max: 10.0,
                default: Some(0.2),
            },
            typical: "0.2",
            mutability: Mutability::Build,
            description: "Time constant of the gain recovery after the hold.",
        },
    ],
    required: &[],
};

/// Configuration of [`PreemphLimitBlock`].
///
/// ```
/// use sdrk_blocks::PreemphLimitConfig;
/// let cfg = PreemphLimitConfig::default();
/// assert_eq!(cfg.preemphasis_us, 50.0);
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(240_000)?).is_ok());
/// // A pre-emphasis needs at least 40 kHz; without it any rate is fine.
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(32_000)?).is_err());
/// assert!(PreemphLimitConfig { preemphasis_us: 0.0, ..cfg }.validate(sdrk_kernels::Rate::hz(8_000)?).is_ok());
/// # Ok::<(), sdrk_kernels::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreemphLimitConfig {
    /// Pre-emphasis time constant in microseconds (0 to 1000, 0 = off).
    pub preemphasis_us: f64,
    /// Peak of the output as a fraction of full scale (0.1 to 1).
    pub limit: f64,
    /// Hold time of the gain in seconds (0 to 1).
    pub hold_s: f64,
    /// Release time constant in seconds (0.001 to 10).
    pub release_s: f64,
}

impl Default for PreemphLimitConfig {
    fn default() -> Self {
        Self {
            preemphasis_us: 50.0,
            limit: 1.0,
            hold_s: 0.02,
            release_s: 0.2,
        }
    }
}

fn check_range(name: &'static str, v: f64, min: f64, max: f64) -> Result<()> {
    if v >= min && v <= max {
        Ok(())
    } else {
        Err(Error::OutOfRange {
            name,
            min,
            max,
            got: v,
        })
    }
}

impl PreemphLimitConfig {
    /// The coefficients `[b0, b1, a1]` for the input rate (`[1, 0, 0]` without pre-emphasis).
    fn coefs(&self, rate_in: Rate) -> Result<[f64; 3]> {
        if self.preemphasis_us == 0.0 {
            return Ok([1.0, 0.0, 0.0]);
        }
        if hz(rate_in) < PREEMPHASIS_MIN_RATE_HZ {
            return Err(Error::OutOfRange {
                name: "rate_in",
                min: PREEMPHASIS_MIN_RATE_HZ,
                max: f64::MAX,
                got: hz(rate_in),
            });
        }
        preemphasis_coefs(self.preemphasis_us * 1e-6, hz(rate_in))
    }

    /// Checks the configuration against the input sample rate.
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        check_range("preemphasis_us", self.preemphasis_us, 0.0, 1000.0)?;
        check_range("limit", self.limit, 0.1, 1.0)?;
        check_range("hold_s", self.hold_s, 0.0, 1.0)?;
        check_range("release_s", self.release_s, 0.001, 10.0)?;
        // The kernel checks the derived figures (hold in samples, release step).
        PreemphLimitState::<f32>::new(
            self.coefs(rate_in)?,
            self.limit,
            self.hold_s,
            self.release_s,
            rate_in,
        )?;
        PreemphLimitState::<sdrk_kernels::Q15>::new(
            self.coefs(rate_in)?,
            self.limit,
            self.hold_s,
            self.release_s,
            rate_in,
        )?;
        PreemphLimitStereoState::new(
            self.coefs(rate_in)?,
            self.limit,
            self.hold_s,
            self.release_s,
            rate_in,
        )?;
        Ok(())
    }

    /// Sets a parameter by its description name; checks kind and range.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "preemphasis_us" => self.preemphasis_us = value.as_f64()?,
            "limit" => self.limit = value.as_f64()?,
            "hold_s" => self.hold_s = value.as_f64()?,
            "release_s" => self.release_s = value.as_f64()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "preemphasis_us" => Ok(ParamValue::F64(self.preemphasis_us)),
            "limit" => Ok(ParamValue::F64(self.limit)),
            "hold_s" => Ok(ParamValue::F64(self.hold_s)),
            "release_s" => Ok(ParamValue::F64(self.release_s)),
            _ => unknown(),
        }
    }
}

/// A sample type of [`PreemphLimitBlock`]: `f32` and `Q15` (mono, kernel `preemph_limit`) and
/// `C32` (stereo with `re` left and `im` right, kernel `preemph_limit_stereo`).
///
/// The trait maps the sample type to its kernel state and calls the kernel on the facade; it
/// is implemented for every [`BlockReal`] type with a `preemph_limit` kernel and for `C32`.
///
/// ```
/// use sdrk_blocks::PreemphLimitElem;
/// use sdrk_kernels::{Rate, C32};
/// let mut st = <C32 as PreemphLimitElem>::new_state([1.0, 0.0, 0.0], 0.5, 0.0, 0.2, Rate::hz(48_000)?)?;
/// let mut out = [C32::default(); 1];
/// C32::run(&mut st, &[C32::new(1.0, 0.25)], &mut out)?;
/// assert_eq!(out[0], C32::new(0.5, 0.125)); // one gain for both channels
/// assert_eq!(C32::gain(&st), 0.5);
/// # Ok::<(), sdrk_kernels::Error>(())
/// ```
pub trait PreemphLimitElem: StreamElem {
    /// The kernel state.
    type State: core::fmt::Debug + Clone + Send + Sync;

    /// Creates the kernel state at rest (the checks of the kernel).
    ///
    /// # Errors
    /// `InvalidParameter` of the kernel for a parameter it rejects.
    fn new_state(
        coefs: [f64; 3],
        limit: f64,
        hold_s: f64,
        release_s: f64,
        rate: Rate,
    ) -> sdrk_kernels::Result<Self::State>;

    /// Runs the kernel through the facade over equal-length slices.
    ///
    /// # Errors
    /// `LengthMismatch` when the lengths differ.
    fn run(
        state: &mut Self::State,
        input: &[Self],
        output: &mut [Self],
    ) -> sdrk_kernels::Result<()>;

    /// Changes the limit from the next sample.
    ///
    /// # Errors
    /// `InvalidParameter` for a limit outside `(0, 1]`.
    fn set_limit(state: &mut Self::State, limit: f64) -> sdrk_kernels::Result<()>;

    /// The current gain reduction (1.0 while idle).
    fn gain(state: &Self::State) -> f64;

    /// Clears the history of the state.
    fn reset(state: &mut Self::State);
}

impl<T: BlockReal> PreemphLimitElem for T
where
    Sdrk: PreemphLimit<T>,
{
    type State = PreemphLimitState<T>;

    fn new_state(
        coefs: [f64; 3],
        limit: f64,
        hold_s: f64,
        release_s: f64,
        rate: Rate,
    ) -> sdrk_kernels::Result<PreemphLimitState<T>> {
        PreemphLimitState::new(coefs, limit, hold_s, release_s, rate)
    }

    fn run(
        state: &mut PreemphLimitState<T>,
        input: &[T],
        output: &mut [T],
    ) -> sdrk_kernels::Result<()> {
        <Sdrk as PreemphLimit<T>>::preemph_limit(&Sdrk, state, input, output)
    }

    fn set_limit(state: &mut PreemphLimitState<T>, limit: f64) -> sdrk_kernels::Result<()> {
        state.set_limit(limit)
    }

    fn gain(state: &PreemphLimitState<T>) -> f64 {
        state.gain()
    }

    fn reset(state: &mut PreemphLimitState<T>) {
        state.reset();
    }
}

impl PreemphLimitElem for C32 {
    type State = PreemphLimitStereoState;

    fn new_state(
        coefs: [f64; 3],
        limit: f64,
        hold_s: f64,
        release_s: f64,
        rate: Rate,
    ) -> sdrk_kernels::Result<PreemphLimitStereoState> {
        PreemphLimitStereoState::new(coefs, limit, hold_s, release_s, rate)
    }

    fn run(
        state: &mut PreemphLimitStereoState,
        input: &[C32],
        output: &mut [C32],
    ) -> sdrk_kernels::Result<()> {
        <Sdrk as PreemphLimitStereo>::preemph_limit_stereo(&Sdrk, state, input, output)
    }

    fn set_limit(state: &mut PreemphLimitStereoState, limit: f64) -> sdrk_kernels::Result<()> {
        state.set_limit(limit)
    }

    fn gain(state: &PreemphLimitStereoState) -> f64 {
        state.gain()
    }

    fn reset(state: &mut PreemphLimitStereoState) {
        state.reset();
    }
}

/// Pre-emphasis and peak limiter for `f32` and `Q15` (mono) and `C32` (stereo).
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, ParamValue, PreemphLimitBlock, PreemphLimitConfig};
/// use sdrk_kernels::Rate;
/// let mut arena = ArenaStorage::new(&mut []);
/// let cfg = PreemphLimitConfig { preemphasis_us: 0.0, ..PreemphLimitConfig::default() };
/// let mut block = PreemphLimitBlock::<f32, _>::new(&cfg, Rate::hz(240_000)?, &mut arena)?;
/// let loud = [3.0f32, -3.0, 0.5, -0.25];
/// let mut out = [0.0f32; 4];
/// block.process(&loud, &mut out)?;
/// assert_eq!(out[0], 1.0); // limited to the peak
/// assert!(out.iter().all(|v| v.abs() <= 1.0));
/// block.set_param("limit", ParamValue::F64(0.5))?;
/// block.process(&loud, &mut out)?;
/// assert!(out.iter().all(|v| v.abs() <= 0.5));
///
/// // Stereo: a loud left channel lowers the right channel by the same factor.
/// let mut stereo = PreemphLimitBlock::<sdrk_kernels::C32, _>::new(&cfg, Rate::hz(240_000)?, &mut arena)?;
/// let mut out = [sdrk_kernels::C32::default(); 1];
/// stereo.process(&[sdrk_kernels::C32::new(2.0, 0.5)], &mut out)?;
/// assert_eq!(out[0], sdrk_kernels::C32::new(1.0, 0.25)); // both channels times 1 / 2
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct PreemphLimitBlock<T: PreemphLimitElem, S: Storage> {
    config: PreemphLimitConfig,
    state: T::State,
    _storage: PhantomData<fn() -> S>,
}

impl<T: PreemphLimitElem, S: Storage> PreemphLimitBlock<T, S> {
    /// Creates the block; it needs no storage.
    pub fn new(config: &PreemphLimitConfig, rate_in: Rate, _storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        Ok(Self {
            config: *config,
            state: T::new_state(
                config.coefs(rate_in)?,
                config.limit,
                config.hold_s,
                config.release_s,
                rate_in,
            )?,
            _storage: PhantomData,
        })
    }

    /// Exact bytes of storage the block needs (zero).
    pub fn storage_bytes(config: &PreemphLimitConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        Ok(Plan::default().bytes())
    }

    /// Output rate for the configuration (equal to the input rate).
    pub fn rate_out(config: &PreemphLimitConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in)
    }

    /// Current gain reduction of the limiter (1.0 while idle), for meters.
    pub fn gain(&self) -> f64 {
        T::gain(&self.state)
    }
}

impl<T: PreemphLimitElem, S: Storage> Block for PreemphLimitBlock<T, S> {
    type In = T;
    type Out = T;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[T], output: &mut [T]) -> Result<Progress> {
        let n = input.len().min(output.len());
        T::run(&mut self.state, head(input, n)?, head_mut(output, n)?)?;
        Ok(Progress {
            consumed: n,
            produced: n,
        })
    }

    fn timing(&self) -> BlockTiming {
        unit_timing()
    }

    fn reset(&mut self) {
        T::reset(&mut self.state);
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match runtime_param(&DESCRIPTION, name, &value)? {
            "limit" => {
                let v = value.as_f64()?;
                T::set_limit(&mut self.state, v)?;
                self.config.limit = v;
                Ok(())
            }
            _ => unknown(),
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }

    fn min_input(&self) -> usize {
        1
    }
}
