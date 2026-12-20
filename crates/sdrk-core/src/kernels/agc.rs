//! Automatic gain control: a multiplicative feedback loop that holds the output amplitude
//! at a set point.

use core::marker::PhantomData;

use sdrk_io::Ratio;

use crate::error::{Error, Result};
use crate::kernels::check_len;
use crate::timing::{Delay, Rate, Timing};
use crate::types::{C32, ComplexSample, SampleType};

/// Scale of the Q.32 gain of the `CQ15` variant (`2^32`).
const Q32: f64 = 4_294_967_296.0;
/// Scale of the Q.48 loop coefficient of the `CQ15` variant (`2^48`).
const Q48: f64 = 281_474_976_710_656.0;

/// Mutable view of the numeric fields, used by the kernel implementations of this crate and of
/// the backend crates ([`AgcState::parts_mut`]). The `_f` fields serve `C32`, the `_q` fields
/// `CQ15` (the reference amplitude in Q15, the gains in Q.32, the loop rates in Q.48).
pub struct AgcParts<'a> {
    /// The reference amplitude `ref`.
    pub ref_f: f32,
    /// The lower level `lo = ref / 4` of the release.
    pub lo_f: f32,
    /// The upper level `hi = 1.5 ref` of the attack.
    pub hi_f: f32,
    /// The attack rate `r_a` per sample.
    pub ra_f: f32,
    /// The release rate `r_r` per sample.
    pub rr_f: f32,
    /// The minimum gain.
    pub gmin_f: f32,
    /// The maximum gain.
    pub gmax_f: f32,
    /// The constants of the update forms of the scalar (see [`Derived`]).
    pub d: Derived,
    /// The gain.
    pub g_f: &'a mut f32,
    /// The gain of the reference implementation (f64); the scalar sets it to the `f32` gain.
    pub g_d: &'a mut f64,
    /// The reference amplitude in Q15.
    pub ref_q: i64,
    /// The lower level `ref_q >> 2`.
    pub lo_q: i64,
    /// The upper level `ref_q + (ref_q >> 1)`.
    pub hi_q: i64,
    /// The attack rate in Q.48.
    pub ra_q: i64,
    /// The release rate in Q.48.
    pub rr_q: i64,
    /// The minimum gain in Q.32.
    pub gmin_q: i64,
    /// The maximum gain in Q.32.
    pub gmax_q: i64,
    /// The gain in Q.32.
    pub g_q: &'a mut i64,
}

/// The constants of the `C32` update in the forms that the scalar evaluates (the same
/// function as the specification, see `scalar/agc.rs`), each the f64 value computed from the
/// f64 values of the f32 constants, rounded once to f32.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Derived {
    /// `r_r ref`: release from `lo`, `g + (r_r ref / |x| - r_r g)`.
    pub cr: f32,
    /// `r_r / lo`: release below `lo`, `g + g ((r_r / lo) (ref - m))`.
    pub br: f32,
}

impl Derived {
    fn new(reference: f32, lo: f32, r_r: f32) -> Self {
        let (reference, lo, r_r) = (f64::from(reference), f64::from(lo), f64::from(r_r));
        Self {
            cr: (r_r * reference) as f32,
            br: (r_r / lo) as f32,
        }
    }
}

/// The constants derived from the parameters, in both numeric representations.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Consts {
    ref_f: f32,
    lo_f: f32,
    hi_f: f32,
    ra_f: f32,
    rr_f: f32,
    gmin_f: f32,
    gmax_f: f32,
    d: Derived,
    ref_q: i64,
    lo_q: i64,
    hi_q: i64,
    ra_q: i64,
    rr_q: i64,
    gmin_q: i64,
    gmax_q: i64,
}

fn lin(db: f64) -> f64 {
    libm::pow(10.0, db / 20.0)
}

fn q32(gain: f64) -> i64 {
    libm::floor(gain * Q32 + 0.5) as i64
}

/// Per-sample loop rate `1 - exp(-1 / (fs * tau))`, which must lie in `(0, 0.5]`.
fn loop_rate(rate: Rate, tau_s: f64, what: &'static str) -> Result<f64> {
    if !(tau_s.is_finite() && tau_s > 0.0) {
        return Err(Error::InvalidParameter(what));
    }
    let r = 1.0 - libm::exp(-1.0 / (rate.as_f64() * tau_s));
    if !(r > 0.0 && r <= 0.5) {
        return Err(Error::InvalidParameter(
            "agc time constant must give a per-sample rate in (0, 0.5]",
        ));
    }
    Ok(r)
}

fn check_gains(min_db: f64, max_db: f64) -> Result<()> {
    if !(min_db.is_finite() && max_db.is_finite() && min_db >= -40.0 && max_db <= 90.0) {
        return Err(Error::InvalidParameter(
            "agc gain limits must be finite and between -40 and 90 dB",
        ));
    }
    if min_db > max_db {
        return Err(Error::InvalidParameter(
            "agc minimum gain must not exceed the maximum gain",
        ));
    }
    Ok(())
}

fn consts(
    reference: f64,
    attack_s: f64,
    release_s: f64,
    min_db: f64,
    max_db: f64,
    rate: Rate,
) -> Result<Consts> {
    if !(reference.is_finite() && (0.03125..=1.0).contains(&reference)) {
        return Err(Error::InvalidParameter(
            "agc reference must be between 2^-5 and 1",
        ));
    }
    check_gains(min_db, max_db)?;
    let r_a = loop_rate(
        rate,
        attack_s,
        "agc attack time must be finite and positive",
    )?;
    let r_r = loop_rate(
        rate,
        release_s,
        "agc release time must be finite and positive",
    )?;
    let ref_q = libm::floor(reference * 32768.0 + 0.5) as i64;
    let k_q = |r: f64| libm::floor(r * Q48 + 0.5) as i64;
    // A loop coefficient that rounds to zero would freeze the `CQ15` gain silently.
    if k_q(r_a) == 0 || k_q(r_r) == 0 {
        return Err(Error::InvalidParameter(
            "agc time constant is too long for the Q.48 loop coefficient",
        ));
    }
    let ref_f = reference as f32;
    // The products are rounded in f32, as every constant.
    let lo_f = ref_f * 0.25;
    let rate_r = r_r as f32;
    Ok(Consts {
        ref_f,
        lo_f,
        hi_f: ref_f * 1.5,
        ra_f: r_a as f32,
        rr_f: rate_r,
        gmin_f: lin(min_db) as f32,
        gmax_f: lin(max_db) as f32,
        d: Derived::new(ref_f, lo_f, rate_r),
        ref_q,
        lo_q: ref_q >> 2,
        hi_q: ref_q + (ref_q >> 1),
        ra_q: k_q(r_a),
        rr_q: k_q(r_r),
        gmin_q: q32(lin(min_db)),
        gmax_q: q32(lin(max_db)),
    })
}

/// State of the automatic gain control: the gain, its limits, the reference amplitude and
/// the attack and release constants.
///
/// Both numeric representations (`f32` for `C32`, a Q.32 `i64` for `CQ15`) are derived
/// from the same parameters, and only the one of the sample type `T` is used.
///
/// ```
/// use sdrk_core::{kernels::agc::AgcState, Rate, C32};
/// let state = AgcState::<C32>::new(0.5, 0.005, 0.05, -20.0, 60.0, 0.0, Rate::hz(48_000)?)?;
/// assert_eq!(state.gain_db(), 0.0);
/// // The reference must be between 2^-5 and 1.
/// assert!(AgcState::<C32>::new(2.0, 0.005, 0.05, -20.0, 60.0, 0.0, Rate::hz(48_000)?).is_err());
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgcState<T: ComplexSample> {
    c: Consts,
    initial_db: f64,
    g_f: f32,
    /// The gain of the reference implementation (f64); the scalar leaves it alone.
    g_d: f64,
    g_q: i64,
    marker: PhantomData<T>,
}

impl<T: ComplexSample> AgcState<T> {
    /// Creates a state with the gain `initial_gain_db`.
    ///
    /// `reference` is the output amplitude `|y|` the loop settles at (linear, `2^-5` to
    /// `1`), `attack_s` and `release_s` are the time constants of the loop at `rate`
    /// (attack when the output is too loud, release when it is too quiet), the gains are
    /// in dB with `-40 <= min_gain_db <= initial_gain_db <= max_gain_db <= 90`. The
    /// per-sample rates `1 - exp(-1 / (fs * tau))` (f64) must lie in `(0, 0.5]`, i.e. a
    /// time constant of at least `1 / (fs * ln 2)`, and the `CQ15` loop coefficient
    /// `floor(r * 2^48 + 0.5)` must not be zero. Anything else, including
    /// NaN, gives `InvalidParameter` (kind `InvalidArgument`; `sdrk_core::Error` has no
    /// `OutOfRange`).
    pub fn new(
        reference: f64,
        attack_s: f64,
        release_s: f64,
        min_gain_db: f64,
        max_gain_db: f64,
        initial_gain_db: f64,
        rate: Rate,
    ) -> Result<Self> {
        let c = consts(
            reference,
            attack_s,
            release_s,
            min_gain_db,
            max_gain_db,
            rate,
        )?;
        if !(initial_gain_db >= min_gain_db && initial_gain_db <= max_gain_db) {
            return Err(Error::InvalidParameter(
                "agc initial gain must lie between the minimum and maximum gain",
            ));
        }
        let mut state = Self {
            c,
            initial_db: initial_gain_db,
            g_f: 0.0,
            g_d: 0.0,
            g_q: 0,
            marker: PhantomData,
        };
        state.reset();
        Ok(state)
    }

    /// Changes every parameter except the initial gain. The current gain is kept and
    /// clamped to the new range. The arguments follow the rules of [`AgcState::new`]; on
    /// an error nothing changes.
    ///
    /// ```
    /// use sdrk_core::{kernels::agc::AgcState, Rate, CQ15};
    /// let rate = Rate::hz(48_000)?;
    /// let mut state = AgcState::<CQ15>::new(0.5, 0.005, 0.05, -20.0, 60.0, 30.0, rate)?;
    /// state.set_params(0.5, 0.01, 0.1, -20.0, 20.0, rate)?;
    /// assert!((state.gain_db() - 20.0).abs() < 1e-6);
    /// assert!(state.set_params(0.5, 0.01, 0.1, 30.0, 20.0, rate).is_err());
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn set_params(
        &mut self,
        reference: f64,
        attack_s: f64,
        release_s: f64,
        min_gain_db: f64,
        max_gain_db: f64,
        rate: Rate,
    ) -> Result<()> {
        self.c = consts(
            reference,
            attack_s,
            release_s,
            min_gain_db,
            max_gain_db,
            rate,
        )?;
        self.g_f = self.g_f.max(self.c.gmin_f).min(self.c.gmax_f);
        self.g_d = self
            .g_d
            .max(f64::from(self.c.gmin_f))
            .min(f64::from(self.c.gmax_f));
        self.g_q = self.g_q.max(self.c.gmin_q).min(self.c.gmax_q);
        Ok(())
    }

    /// The current gain in dB (`20 * log10(g)`).
    pub fn gain_db(&self) -> f64 {
        let g = if T::TYPE == SampleType::CQ15 {
            self.g_q as f64 / Q32
        } else {
            f64::from(self.g_f)
        };
        20.0 * libm::log10(g)
    }

    /// Sets the gain back to the initial gain of [`AgcState::new`], clamped to the
    /// current range (the parameters are kept).
    pub fn reset(&mut self) {
        let g = lin(self.initial_db);
        self.g_f = (g as f32).max(self.c.gmin_f).min(self.c.gmax_f);
        self.g_d = f64::from(self.g_f);
        self.g_q = q32(g).max(self.c.gmin_q).min(self.c.gmax_q);
    }

    /// The borrowed parts of the state, for kernel implementations in backend crates.
    pub fn parts_mut(&mut self) -> AgcParts<'_> {
        AgcParts {
            ref_f: self.c.ref_f,
            lo_f: self.c.lo_f,
            hi_f: self.c.hi_f,
            ra_f: self.c.ra_f,
            rr_f: self.c.rr_f,
            gmin_f: self.c.gmin_f,
            gmax_f: self.c.gmax_f,
            d: self.c.d,
            g_f: &mut self.g_f,
            g_d: &mut self.g_d,
            ref_q: self.c.ref_q,
            lo_q: self.c.lo_q,
            hi_q: self.c.hi_q,
            ra_q: self.c.ra_q,
            rr_q: self.c.rr_q,
            gmin_q: self.c.gmin_q,
            gmax_q: self.c.gmax_q,
            g_q: &mut self.g_q,
        }
    }
}

impl<T: ComplexSample> Timing for AgcState<T> {
    fn ratio(&self) -> Ratio {
        Ratio::ONE
    }

    /// Zero; the gain acts on the sample it is applied to.
    fn group_delay(&self) -> Delay {
        Delay::ZERO
    }
}

// The recursion of the `C32` gain alone, for the SIMD backend (`sdrk-kernels-simd`, `agc.rs`),
// which computes the magnitudes and the products in vectors around it. The scalar does not
// use it; it computes the same values (tests `c32_scalar_matches_the_model_*` of
// `scalar/agc.rs` and `tests/agc.rs` of the backend).

/// The smaller of `a` and `b` as a compare and a select, for operands that are never NaN and
/// never two zeros. `f32::min` costs more on wasm32 and at the baseline of x86-64 (its NaN
/// rule), and on AArch64 its `fminnm` comes with an `fminnm` of each operand that the compiler
/// cannot prove to be no signalling NaN (a value from another basic block, such as a limit or
/// the result of a branch), which is no shorter (a backend passes the bare instruction to
/// [`AgcState::<C32>::gains_with`]).
#[allow(
    clippy::inline_always,
    reason = "part of the recursion on the gain, which must stay in the registers of the unrolled loop"
)]
#[inline(always)]
fn min_f32(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// The larger of `a` and `b`, with the conditions of [`min_f32`].
#[allow(
    clippy::inline_always,
    reason = "part of the recursion on the gain, which must stay in the registers of the unrolled loop"
)]
#[inline(always)]
fn max_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// One step of the recursion: the gain after a sample of magnitude `m = |x|` (output level
/// `level = gain * m`), with `min` and `max` for operands that are never NaN or two zeros. The
/// same function as the step of `sample_c32` of the scalar (`scalar/agc.rs`), written for the
/// backend: the minimum and the maximum of the caller and the optional test of the hold.
///
/// The update of the specification in the form with the fewest operations per range of the
/// level (the same function; only the roundings differ, the constants are those of
/// [`Derived`]):
///
/// - attack, `level > ref`: `g * d / (d + r_a (level - ref))` with `d = min(level, hi)`, as
///   specified;
/// - release, `lo <= level <= ref`: `g (level + r_r (ref - level)) / level` is
///   `g + (r_r ref / m - r_r g)`, because `g / level = 1 / m`;
/// - release, `0 < level < lo`: `g (lo + r_r (ref - level)) / lo` is
///   `g + g ((r_r / lo) (ref - level))`;
/// - a zero or NaN level holds the gain (both fail `level >= lo` and `level > 0`).
///
/// `HOLD = false` omits the last test, for a caller that knows that `m` is above zero (and so
/// is the level: `m` is at least `2^-74.5` where it is not zero and `g` at least `0.01`).
///
/// The release forms add the small update to `g` in their last step, so the rate enters with
/// its full precision (a constant such as `1 - r_r` rounded to f32 would change the effective
/// rate). The new gain is clamped to `[g_min, g_max]` as specified. The attack lowers the gain
/// and the release raises it, but the attack and the first release form can miss the old gain
/// by one rounding near the set point (the attack `g d / den` rounds up where `den` rounds to
/// `d`, the release `g + (c / m - r_r g)` rounds down where the update is a rounding below
/// zero), so both clamp on both sides. The second release form adds `g` times a product of
/// non-negative factors to `g`, which never lowers it, so its clamp to `g_min` is left out (it
/// would give the same values: the gain is at least `g_min` before the step).
#[allow(
    clippy::inline_always,
    reason = "the recursion on the gain must stay in the registers of the unrolled loop; the instruction counts of the benchmark depend on it"
)]
#[inline(always)]
fn step_c32<const HOLD: bool>(
    par: &AgcParts<'_>,
    gain: f32,
    m: f32,
    min: impl Fn(f32, f32) -> f32,
    max: impl Fn(f32, f32) -> f32,
) -> f32 {
    let d = &par.d;
    let level = gain * m;
    // The operands of `min` and `max` are never NaN or two zeros: the level is above the
    // reference where it is limited, the limits are positive, and the new gain is positive and
    // not NaN in every branch (an infinite level gives zero in the attack).
    if level > par.ref_f {
        let div = min(level, par.hi_f);
        min(
            max(
                gain * div / (div + par.ra_f * (level - par.ref_f)),
                par.gmin_f,
            ),
            par.gmax_f,
        )
    } else if level >= par.lo_f {
        min(
            max(gain + (d.cr / m - par.rr_f * gain), par.gmin_f),
            par.gmax_f,
        )
    } else if !HOLD || level > 0.0 {
        min(gain + gain * (d.br * (par.ref_f - level)), par.gmax_f)
    } else {
        // `black_box` (no instruction of its own on this rare path) keeps the compiler from
        // evaluating every branch and selecting: it cannot move this path into the others, so
        // it keeps the branches. It was measured when the scalar still ran this step (about
        // 37 instructions per sample on AArch64 without it instead of about 22); the backend
        // keeps it so that its counts do not depend on that choice of the compiler.
        core::hint::black_box(gain)
    }
}

impl AgcState<C32> {
    /// The recursion of the `C32` gain alone, for a backend that computes the magnitudes and
    /// the output outside it: writes the gain that sample `i` is scaled with to `gains[i]`,
    /// then steps the gain. `mag[i]` must be `sqrt_f32(x.re * x.re + x.im * x.im)` of the
    /// input sample (IEEE operations, the square root correctly rounded, so a vector computes
    /// the same values). With `y = gains[i] * x` as the output this gives the values of
    /// `Scalar` bit for bit. The lengths must be equal.
    ///
    /// ```
    /// use sdrk_core::{kernels::agc::{Agc, AgcState}, Scalar, Rate, C32};
    /// let rate = Rate::hz(48_000)?;
    /// let mut a = AgcState::<C32>::new(0.5, 0.001, 0.01, -20.0, 60.0, 0.0, rate)?;
    /// let mut b = a;
    /// let x = [C32::new(0.3, 0.4), C32::new(0.0, 0.0), C32::new(-1.2, 0.5)];
    /// let mut y = [C32::default(); 3];
    /// Scalar.agc(&mut a, &x, &mut y)?;
    /// let mut gains = [0.0; 3];
    /// b.gains(&[0.5, 0.0, 1.3], &mut gains)?;
    /// assert_eq!(a, b);
    /// assert_eq!(y[2], x[2] * gains[2]);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn gains(&mut self, mag: &[f32], gains: &mut [f32]) -> Result<()> {
        self.gains_with(mag, gains, false, true, min_f32, max_f32)
    }

    /// [`AgcState::<C32>::gains`] with the minimum and the maximum of two `f32` given by the
    /// caller, for a target with an instruction that the compiler does not emit on its own (the
    /// `fminnm`/`fmaxnm` of AArch64 without the canonicalization of the operands). They are
    /// called only with operands that are never NaN and never two zeros, so any correct
    /// minimum and maximum give the same values.
    ///
    /// `positive` says that every magnitude is above zero (none is zero or NaN, which hold the
    /// gain): the step then omits the test of the hold. The values are the same as with
    /// `false` where it is true; where it is not, the gain is wrong (but no more).
    ///
    /// `eight` runs eight samples per iteration of the unrolled loop, else four: the caller's
    /// choice for its target (the SIMD backend: eight on AArch64 with its 32 floating-point
    /// registers, four on the 16 of x86-64); the values are the same. [`AgcState::<C32>::gains`]
    /// takes eight.
    ///
    /// ```
    /// use sdrk_core::{kernels::agc::AgcState, Rate, C32};
    /// let rate = Rate::hz(48_000)?;
    /// let mut a = AgcState::<C32>::new(0.5, 0.001, 0.01, -20.0, 60.0, 0.0, rate)?;
    /// let mut b = a;
    /// let mag = [0.5, 0.0, 1.3, 1e-3];
    /// let (mut ga, mut gb) = ([0.0; 4], [0.0; 4]);
    /// a.gains(&mag, &mut ga)?;
    /// b.gains_with(&mag, &mut gb, false, true, f32::min, f32::max)?;
    /// assert_eq!((a, ga), (b, gb));
    /// // Without the zero the test of the hold may be left out.
    /// let mag = [0.5, 0.2, 1.3, 1e-3];
    /// a.gains(&mag, &mut ga)?;
    /// b.gains_with(&mag, &mut gb, true, false, f32::min, f32::max)?;
    /// assert_eq!((a, ga), (b, gb));
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    #[allow(
        clippy::inline_always,
        reason = "the caller's `min` and `max` must be inlined into the recursion, with the target features of the caller"
    )]
    #[inline(always)]
    pub fn gains_with(
        &mut self,
        mag: &[f32],
        gains: &mut [f32],
        positive: bool,
        eight: bool,
        min: impl Fn(f32, f32) -> f32 + Copy,
        max: impl Fn(f32, f32) -> f32 + Copy,
    ) -> Result<()> {
        check_len(mag.len(), gains.len())?;
        let par = self.parts_mut();
        let g = *par.g_f;
        let gain = match (positive, eight) {
            (true, true) => run_gains8::<false>(&par, g, mag, gains, min, max),
            (true, false) => run_gains4::<false>(&par, g, mag, gains, min, max),
            (false, true) => run_gains8::<true>(&par, g, mag, gains, min, max),
            (false, false) => run_gains4::<true>(&par, g, mag, gains, min, max),
        };
        *par.g_f = gain;
        *par.g_d = f64::from(gain);
        Ok(())
    }
}

/// The loops of [`AgcState::<C32>::gains_with`] with `$n` samples per iteration (the steps
/// `$i`); each returns the gain after the last sample.
macro_rules! run_gains {
    ($name:ident, $n:literal, $($i:literal)*) => {
        #[allow(
            clippy::inline_always,
            reason = "the caller's `min` and `max` must be inlined into the recursion, with the target features of the caller"
        )]
        #[inline(always)]
        fn $name<const HOLD: bool>(
            par: &AgcParts<'_>,
            mut gain: f32,
            mag: &[f32],
            gains: &mut [f32],
            min: impl Fn(f32, f32) -> f32 + Copy,
            max: impl Fn(f32, f32) -> f32 + Copy,
        ) -> f32 {
            let (mc, mr) = mag.as_chunks::<$n>();
            let (gc, gr) = gains.as_chunks_mut::<$n>();
            for (m, g) in mc.iter().zip(gc) {
                // Written out: the compiler unrolls a loop of four steps, but keeps one of
                // eight.
                let mut out = [0.0_f32; $n];
                $(
                    out[$i] = gain;
                    gain = step_c32::<HOLD>(par, gain, m[$i], min, max);
                )*
                // The gains are collected and stored together.
                *g = out;
            }
            for (&m, g) in mr.iter().zip(gr) {
                *g = gain;
                gain = step_c32::<HOLD>(par, gain, m, min, max);
            }
            gain
        }
    };
}

run_gains!(run_gains8, 8, 0 1 2 3 4 5 6 7);
run_gains!(run_gains4, 4, 0 1 2 3);

/// Automatic gain control.
///
/// ```
/// use sdrk_core::{kernels::agc::{Agc, AgcState}, Scalar, Rate, C32};
/// let mut state = AgcState::<C32>::new(0.5, 0.001, 0.01, -20.0, 60.0, 0.0, Rate::hz(48_000)?)?;
/// let input = [C32::new(0.01, 0.0); 4800];
/// let mut output = [C32::default(); 4800];
/// Scalar.agc(&mut state, &input, &mut output)?;
/// // A weak signal is amplified towards the reference amplitude.
/// assert!(output[4799].re > 0.4);
/// assert!(state.gain_db() > 30.0);
/// # Ok::<(), sdrk_core::Error>(())
/// ```
pub trait Agc<T: ComplexSample> {
    /// Per sample: write `y = g * x`, measure `m = |y|`, then update the gain with the
    /// error `e = reference - m` (`u = m / reference`) and clamp it to the gain limits:
    ///
    /// - too loud (`e < 0`, attack rate `r_a`): `g = g * d / (d + r_a * (m - reference))`
    ///   with `d = min(m, 1.5 * reference)`;
    /// - too quiet (`e >= 0`, release rate `r_r`): `g = g * (d + r_r * e) / d` with
    ///   `d = max(m, reference / 4)`.
    ///
    /// For `0.25 <= u <= 1.5` this is `g * (1 + r * e / m)` to first order, i.e. the error is
    /// normalised by the OUTPUT level (the update of GNU Radio's `agc3_cc`): a release is
    /// exactly exponential towards the set point, `u` approaches 1 by `r_r` per sample at
    /// any starting level, and a step of 30 dB settles within 1 dB after 5 time
    /// constants in both directions. Beyond that range the divisor is limited, which
    /// keeps the loop fast for big steps and bounded for silence. Near the set point the
    /// loop is first order with the time constant `1 / r` samples, independent of the
    /// input level. The attack form is divisive, so the factor stays in `(0, 1)` for any
    /// overshoot and the loop cannot collapse for a large `r_a * u`. An input sample of
    /// exactly zero (silence, a closed squelch) carries no information: the gain is
    /// held. The lengths must be equal.
    ///
    /// `C32`: `f32` arithmetic without FMA, with `m` computed as `g * |x|` and the release
    /// in two rearranged forms of the same function (one per side of the divisor limit, see
    /// `docs/kernels.md`); a NaN or zero `m` leaves the gain unchanged, an infinite one
    /// drives it to the minimum. `CQ15`: the gain is a
    /// Q.32 `i64`, `y = sat16(round_shift(x * g, 32))`, `m` is the rounded integer square
    /// root of `re^2 + im^2` (not saturated) and the new gain is computed in `i128` with
    /// Q.48 rates and rounded half up; bit-exact between `Scalar` and `Reference`.
    fn agc(&self, s: &mut AgcState<T>, input: &[T], output: &mut [T]) -> Result<()>;
}
