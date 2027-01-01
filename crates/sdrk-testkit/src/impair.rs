//! The sample-stream impairments of the digital-mode tests.
//!
//! [`Awgn`], [`FrequencyOffset`], [`PhaseNoise`], [`IqImbalance`], [`ClockDrift`] and [`Multipath`] work on `Complex64`
//! sample streams through the trait [`Impairment`]; [`ChannelChain`] applies a list of them in
//! order. Each keeps its state between calls, so a stream processed in chunks gives the same
//! samples as processed at once, and all randomness comes from a seeded [`Pcg32`]. A real
//! signal is passed as the real part.

use std::boxed::Box;
use std::vec;
use std::vec::Vec;

use num_complex::Complex64;
use sdrk_core::Error;

use crate::rng::Pcg32;

/// A sample-stream impairment of a test channel.
pub trait Impairment: Send {
    /// Processes `input` and appends the resulting samples to `output` (the same number of
    /// samples, except for [`ClockDrift`], which resamples, and [`Multipath`], whose first
    /// [`lag`](Multipath::lag) inputs give no output). The state carries over to the next call.
    fn process(&mut self, input: &[Complex64], output: &mut Vec<Complex64>);
}

/// PCG32 stream of [`Awgn`].
const AWGN_STREAM: u64 = 0x6177_676e;

/// Additive white Gaussian noise: each sample gets independent normal I and Q components of
/// the standard deviation `sigma` (drawn in this order from a [`Pcg32`] with the seed).
///
/// ```
/// use num_complex::Complex64;
/// use sdrk_testkit::impair::{Awgn, Impairment};
/// let mut a = Awgn::new(0.1, 498)?;
/// let mut out = Vec::new();
/// a.process(&[Complex64::new(1.0, 0.0); 4], &mut out);
/// assert_eq!(out.len(), 4);
/// assert!((out[0].re - 1.0).abs() < 1.0);
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Awgn {
    sigma: f64,
    rng: Pcg32,
}

impl Awgn {
    /// Noise of the standard deviation `sigma` per component.
    ///
    /// # Errors
    /// `InvalidParameter` if `sigma` is negative or not finite.
    ///
    /// ```
    /// use sdrk_testkit::impair::Awgn;
    /// assert!(Awgn::new(-1.0, 1).is_err());
    /// ```
    pub fn new(sigma: f64, seed: u64) -> Result<Self, Error> {
        if !(sigma.is_finite() && sigma >= 0.0) {
            return Err(Error::InvalidParameter(
                "the noise sigma must be finite and not negative",
            ));
        }
        Ok(Self {
            sigma,
            rng: Pcg32::new(seed, AWGN_STREAM),
        })
    }

    /// Noise for the bit energy to noise density ratio `ebn0_db` of a signal with
    /// `bits_per_symbol` bits per symbol, `sps` samples per symbol and the mean power per
    /// sample `signal_power`: `sigma^2 = signal_power sps / (2 bits_per_symbol 10^(ebn0_db / 10))`
    /// per component (so `N0 = 2 sigma^2` is the complex noise power per sample).
    ///
    /// # Errors
    /// `InvalidParameter` for a non-finite `ebn0_db`, `bits_per_symbol == 0`, a non-positive
    /// or non-finite `sps`, or a negative or non-finite `signal_power`.
    ///
    /// ```
    /// use sdrk_testkit::impair::Awgn;
    /// let a = Awgn::from_ebn0(0.0, 1, 2.0, 1.0, 1)?;
    /// assert!((a.sigma() - 1.0).abs() < 1e-15);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn from_ebn0(
        ebn0_db: f64,
        bits_per_symbol: u32,
        sps: f64,
        signal_power: f64,
        seed: u64,
    ) -> Result<Self, Error> {
        let ok = ebn0_db.is_finite()
            && bits_per_symbol > 0
            && sps.is_finite()
            && sps > 0.0
            && signal_power.is_finite()
            && signal_power >= 0.0;
        if !ok {
            return Err(Error::InvalidParameter(
                "eb/n0 must be finite, bits per symbol and sps positive, the signal power not negative",
            ));
        }
        let ebn0 = libm::pow(10.0, ebn0_db / 10.0);
        let var = signal_power * sps / (2.0 * f64::from(bits_per_symbol) * ebn0);
        Self::new(libm::sqrt(var), seed)
    }

    /// The standard deviation per component.
    ///
    /// ```
    /// use sdrk_testkit::impair::Awgn;
    /// assert_eq!(Awgn::new(0.5, 1)?.sigma(), 0.5);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn sigma(&self) -> f64 {
        self.sigma
    }
}

impl Impairment for Awgn {
    fn process(&mut self, input: &[Complex64], output: &mut Vec<Complex64>) {
        output.reserve(input.len());
        for x in input {
            let re = self.rng.normal() * self.sigma;
            let im = self.rng.normal() * self.sigma;
            output.push(*x + Complex64::new(re, im));
        }
    }
}

/// A frequency offset: sample `n` (counted from the first sample processed) is multiplied by
/// `exp(j 2 pi frac(offset_hz n / fs))`, the phase computed in f64 from the index.
///
/// ```
/// use num_complex::Complex64;
/// use sdrk_testkit::impair::{FrequencyOffset, Impairment};
/// let mut f = FrequencyOffset::new(250.0, 1000.0)?; // a quarter turn per sample
/// let mut out = Vec::new();
/// f.process(&[Complex64::new(1.0, 0.0); 2], &mut out);
/// assert!((out[1] - Complex64::new(0.0, 1.0)).norm_sqr() < 1e-30);
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct FrequencyOffset {
    offset_hz: f64,
    /// The slope of the offset in Hz per second.
    drift_hz_per_s: f64,
    fs: f64,
    index: u64,
}

impl FrequencyOffset {
    /// An offset of `offset_hz` at the sample rate `fs` (both in hertz).
    ///
    /// # Errors
    /// `InvalidParameter` if `offset_hz` is not finite or `fs` is not finite and positive.
    ///
    /// ```
    /// use sdrk_testkit::impair::FrequencyOffset;
    /// assert!(FrequencyOffset::new(10.0, 0.0).is_err());
    /// ```
    pub fn new(offset_hz: f64, fs: f64) -> Result<Self, Error> {
        if !(offset_hz.is_finite() && fs.is_finite() && fs > 0.0) {
            return Err(Error::InvalidParameter(
                "the offset must be finite and the sample rate finite and positive",
            ));
        }
        Ok(Self {
            offset_hz,
            drift_hz_per_s: 0.0,
            fs,
            index: 0,
        })
    }

    /// An offset that starts at `offset_hz` and changes linearly by `drift_hz_per_s` hertz per
    /// second: sample `n` is multiplied by `exp(j 2 pi (frac(offset_hz t) + frac(drift_hz_per_s
    /// t^2 / 2)))` with `t = n / fs`, each fraction computed in f64 from the index, so the
    /// instantaneous frequency at sample `n` is `offset_hz + drift_hz_per_s t`. A drift of 0 gives
    /// the samples of [`new`](FrequencyOffset::new).
    ///
    /// # Errors
    /// As [`new`](FrequencyOffset::new); `InvalidParameter` if `drift_hz_per_s` is not finite.
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use sdrk_testkit::impair::{FrequencyOffset, Impairment};
    /// // From 0 Hz up by 1 Hz per second at 1 Hz: the phase is pi t^2 turns.
    /// let mut f = FrequencyOffset::with_drift(0.0, 1.0, 1.0)?;
    /// let mut out = Vec::new();
    /// f.process(&[Complex64::new(1.0, 0.0); 2], &mut out);
    /// assert!((out[1] - Complex64::new(-1.0, 0.0)).norm_sqr() < 1e-24);
    /// assert!(FrequencyOffset::with_drift(0.0, f64::NAN, 1.0).is_err());
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn with_drift(offset_hz: f64, drift_hz_per_s: f64, fs: f64) -> Result<Self, Error> {
        if !drift_hz_per_s.is_finite() {
            return Err(Error::InvalidParameter("the drift must be finite"));
        }
        Ok(Self {
            drift_hz_per_s,
            ..Self::new(offset_hz, fs)?
        })
    }
}

impl Impairment for FrequencyOffset {
    fn process(&mut self, input: &[Complex64], output: &mut Vec<Complex64>) {
        output.reserve(input.len());
        for x in input {
            let turns = self.offset_hz * self.index as f64 / self.fs;
            let mut frac = turns - libm::floor(turns);
            if self.drift_hz_per_s != 0.0 {
                let t = self.index as f64 / self.fs;
                let sweep = 0.5 * self.drift_hz_per_s * t * t;
                frac += sweep - libm::floor(sweep);
            }
            let phase = 2.0 * core::f64::consts::PI * frac;
            output.push(*x * Complex64::new(libm::cos(phase), libm::sin(phase)));
            self.index = self.index.wrapping_add(1);
        }
    }
}

/// PCG32 stream of [`PhaseNoise`].
const PHASE_NOISE_STREAM: u64 = 0x7068_6e7a;

/// White Gaussian phase noise: each sample is turned by an independent normal phase of the
/// standard deviation `sigma_deg` degrees (drawn from a [`Pcg32`] with the seed).
///
/// ```
/// use num_complex::Complex64;
/// use sdrk_testkit::impair::{Impairment, PhaseNoise};
/// let mut p = PhaseNoise::new(2.0, 7)?;
/// let mut out = Vec::new();
/// p.process(&[Complex64::new(1.0, 0.0); 4], &mut out);
/// assert!(out.iter().all(|z| (z.norm() - 1.0).abs() < 1e-12 && z.arg().abs() < 0.2));
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct PhaseNoise {
    sigma_rad: f64,
    rng: Pcg32,
}

impl PhaseNoise {
    /// Phase noise of the standard deviation `sigma_deg` degrees per sample.
    ///
    /// # Errors
    /// `InvalidParameter` if `sigma_deg` is negative or not finite.
    ///
    /// ```
    /// use sdrk_testkit::impair::PhaseNoise;
    /// assert!(PhaseNoise::new(-1.0, 1).is_err());
    /// ```
    pub fn new(sigma_deg: f64, seed: u64) -> Result<Self, Error> {
        if !(sigma_deg.is_finite() && sigma_deg >= 0.0) {
            return Err(Error::InvalidParameter(
                "the phase noise sigma must be finite and not negative",
            ));
        }
        Ok(Self {
            sigma_rad: sigma_deg.to_radians(),
            rng: Pcg32::new(seed, PHASE_NOISE_STREAM),
        })
    }
}

impl Impairment for PhaseNoise {
    fn process(&mut self, input: &[Complex64], output: &mut Vec<Complex64>) {
        output.reserve(input.len());
        for x in input {
            let phase = self.rng.normal() * self.sigma_rad;
            output.push(*x * Complex64::new(libm::cos(phase), libm::sin(phase)));
        }
    }
}

/// An IQ imbalance of the receiver: `I = Re(s)`, `Q = g (Im(s) cos phi + Re(s) sin phi)` with
/// `g = 10^(gain_db / 20)` and `phi = phase_deg` degrees, the model of `signal_stats`
/// (`iq_amp_db = 20 log10 g`, `iq_phase_deg = phi` for a proper signal `s`). Stateless.
///
/// ```
/// use num_complex::Complex64;
/// use sdrk_testkit::impair::{Impairment, IqImbalance};
/// let mut m = IqImbalance::new(6.0206, 90.0)?;
/// let mut out = Vec::new();
/// m.process(&[Complex64::new(1.0, 0.0), Complex64::new(0.0, 1.0)], &mut out);
/// assert!((out[0] - Complex64::new(1.0, 2.0)).norm() < 1e-4);
/// assert!(out[1].norm() < 1e-12);
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct IqImbalance {
    /// `g cos phi`, the factor of `Im(s)` in `Q`.
    q_from_q: f64,
    /// `g sin phi`, the factor of `Re(s)` in `Q`.
    q_from_i: f64,
}

impl IqImbalance {
    /// The imbalance of a gain of `gain_db` and a phase of `phase_deg` of Q against I.
    ///
    /// # Errors
    /// `InvalidParameter` if either is not finite.
    ///
    /// ```
    /// use sdrk_testkit::impair::IqImbalance;
    /// assert!(IqImbalance::new(f64::NAN, 0.0).is_err());
    /// ```
    pub fn new(gain_db: f64, phase_deg: f64) -> Result<Self, Error> {
        if !(gain_db.is_finite() && phase_deg.is_finite()) {
            return Err(Error::InvalidParameter(
                "the gain and the phase of an IQ imbalance must be finite",
            ));
        }
        let g = libm::pow(10.0, gain_db / 20.0);
        let phi = phase_deg.to_radians();
        Ok(Self {
            q_from_q: g * libm::cos(phi),
            q_from_i: g * libm::sin(phi),
        })
    }
}

impl Impairment for IqImbalance {
    fn process(&mut self, input: &[Complex64], output: &mut Vec<Complex64>) {
        output.extend(
            input
                .iter()
                .map(|x| Complex64::new(x.re, self.q_from_q * x.im + self.q_from_i * x.re)),
        );
    }
}

/// Taps per side of the [`ClockDrift`] interpolator.
pub const DRIFT_TAPS_PER_SIDE: usize = 32;
const DRIFT_TAPS: usize = 2 * DRIFT_TAPS_PER_SIDE;
/// Coefficients of the 4-term Blackman–Harris window of the [`ClockDrift`] interpolator.
const BLACKMAN_HARRIS: [f64; 4] = [0.35875, 0.48829, 0.14128, 0.01168];

/// A sample-clock drift: the output sample `m` is the input signal at the position
/// `p = m (1 + ppm 1e-6)` (input samples before index 0 are zero), interpolated in f64 with a
/// windowed sinc of 32 taps per side (input indices `floor(p) - 31 ..= floor(p) + 32`, window
/// 4-term Blackman–Harris over `|p - index| < 32`). A positive `ppm` compresses the signal in
/// time: a tone of `f` cycles per sample comes out at `f (1 + ppm 1e-6)`, and an event at the
/// input position `q` comes out at [`ClockDrift::output_position`]`(q) = q / (1 + ppm 1e-6)`.
/// Output `m` is produced once input `floor(p) + 32` has arrived, so the output lags by 32
/// input samples in processing (not in position).
///
/// ```
/// use num_complex::Complex64;
/// use sdrk_testkit::impair::{ClockDrift, Impairment};
/// let mut d = ClockDrift::new(0.0)?;
/// let x: Vec<Complex64> = (0..100).map(|n| Complex64::new(n as f64, 0.0)).collect();
/// let mut y = Vec::new();
/// d.process(&x, &mut y);
/// assert_eq!(y.len(), 100 - 32);
/// assert_eq!(y[..], x[..68]); // zero drift is an exact identity
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct ClockDrift {
    ratio: f64,
    /// Input samples from the absolute index `base` on.
    hist: Vec<Complex64>,
    base: u64,
    /// Next output index.
    next: u64,
    /// `cos` and `sin` of `q pi k / 32` for each tap `k = 0..64` and `q = 1..=3` (window
    /// recurrences).
    rot: Vec<[(f64, f64); 3]>,
}

impl ClockDrift {
    /// A drift of `ppm` parts per million (`|ppm| < 1e5`).
    ///
    /// # Errors
    /// `InvalidParameter` if `ppm` is not finite or `|ppm| >= 1e5`.
    ///
    /// ```
    /// use sdrk_testkit::impair::ClockDrift;
    /// assert!((ClockDrift::new(100.0)?.ratio() - 1.0001).abs() < 1e-15);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn new(ppm: f64) -> Result<Self, Error> {
        if !(ppm.is_finite() && libm::fabs(ppm) < 1e5) {
            return Err(Error::InvalidParameter(
                "the drift must be finite and below 1e5 ppm",
            ));
        }
        Ok(Self {
            ratio: 1.0 + ppm * 1e-6,
            hist: Vec::new(),
            base: 0,
            next: 0,
            rot: sinc_rotations(),
        })
    }

    /// The resampling ratio `1 + ppm 1e-6` (input samples per output sample).
    ///
    /// ```
    /// use sdrk_testkit::impair::ClockDrift;
    /// assert_eq!(ClockDrift::new(0.0)?.ratio(), 1.0);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn ratio(&self) -> f64 {
        self.ratio
    }

    /// The output position of the input position `q` (`q / ratio`).
    ///
    /// ```
    /// use sdrk_testkit::impair::ClockDrift;
    /// assert!((ClockDrift::new(-50.0)?.output_position(1e6) - 1e6 / 0.99995).abs() < 1e-6);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn output_position(&self, q: f64) -> f64 {
        q / self.ratio
    }

    /// The 64 taps for the fractional position `mu` in `[0, 1)` (see [`sinc_taps`]).
    fn taps(&self, mu: f64) -> [f64; DRIFT_TAPS] {
        sinc_taps(&self.rot, mu)
    }
}

/// `cos` and `sin` of `q pi k / 32` for each tap `k = 0..64` and `q = 1..=3` (the window
/// recurrences of [`sinc_taps`]).
fn sinc_rotations() -> Vec<[(f64, f64); 3]> {
    let mut rot = vec![[(0.0, 0.0); 3]; DRIFT_TAPS];
    for (k, row) in rot.iter_mut().enumerate() {
        for (q, e) in row.iter_mut().enumerate() {
            let a = (q + 1) as f64 * core::f64::consts::PI * k as f64 / DRIFT_TAPS_PER_SIDE as f64;
            *e = (libm::cos(a), libm::sin(a));
        }
    }
    rot
}

/// The 64 taps of the windowed-sinc interpolator (shared by [`ClockDrift`] and
/// [`Multipath`]) for the fractional position `mu` in `[0, 1)`: tap `k` weights the input
/// `floor(p) - 31 + k`, at the distance `u = k - 31 - mu`; `rot` is [`sinc_rotations`].
fn sinc_taps(rot: &[[(f64, f64); 3]], mu: f64) -> [f64; DRIFT_TAPS] {
    let mut taps = [0.0; DRIFT_TAPS];
    let half = DRIFT_TAPS_PER_SIDE as f64;
    // sin(pi u) = (-1)^k sin(pi mu) = (-1)^k sin(pi (1 - mu)); the smaller argument keeps
    // the relative precision when mu is close to 1 (1 - mu is exact there)
    let s = libm::sin(core::f64::consts::PI * if mu > 0.5 { 1.0 - mu } else { mu });
    // window angle theta_k = pi u / 32 = theta_0 + pi k / 32
    let theta0 = core::f64::consts::PI * (-(half - 1.0) - mu) / half;
    let mut base = [(0.0, 0.0); 3];
    for (q, b) in base.iter_mut().enumerate() {
        let a = (q + 1) as f64 * theta0;
        *b = (libm::cos(a), libm::sin(a));
    }
    let [w0, w1, w2, w3] = BLACKMAN_HARRIS;
    for (k, (t, rk)) in taps.iter_mut().zip(rot.iter()).enumerate() {
        let u = k as f64 - (half - 1.0) - mu;
        if u == 0.0 {
            *t = 1.0;
            continue;
        }
        if libm::fabs(u) >= half {
            *t = 0.0;
            continue;
        }
        let mut w = w0;
        for (((c0, s0), (ck, sk)), wq) in base.iter().zip(rk).zip([w1, w2, w3]) {
            w += wq * (c0 * ck - s0 * sk);
        }
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        *t = sign * s / (core::f64::consts::PI * u) * w;
    }
    taps
}

impl Impairment for ClockDrift {
    fn process(&mut self, input: &[Complex64], output: &mut Vec<Complex64>) {
        self.hist.extend_from_slice(input);
        let end = self.base + self.hist.len() as u64; // one past the last input index
        let half = DRIFT_TAPS_PER_SIDE as i64;
        loop {
            let p = self.next as f64 * self.ratio;
            let i = libm::floor(p) as i64;
            let needed = i + half; // last input index of the window
            if needed < 0 || needed as u64 >= end {
                break;
            }
            let taps = self.taps(p - i as f64);
            let mut acc = Complex64::new(0.0, 0.0);
            for (k, g) in taps.iter().enumerate() {
                let idx = i - (half - 1) + k as i64;
                if idx < 0 || *g == 0.0 {
                    continue;
                }
                let rel = (idx as u64).wrapping_sub(self.base);
                if let Some(x) = usize::try_from(rel).ok().and_then(|r| self.hist.get(r)) {
                    acc += *x * *g;
                }
            }
            output.push(acc);
            self.next += 1;
        }
        // keep the inputs from the first index of the next window on
        let p = self.next as f64 * self.ratio;
        let keep_from = (libm::floor(p) as i64 - (half - 1)).max(0) as u64;
        if keep_from > self.base {
            let drop = usize::try_from(keep_from - self.base)
                .unwrap_or(usize::MAX)
                .min(self.hist.len());
            self.hist.drain(..drop);
            self.base += drop as u64;
        }
    }
}

/// `m e^(j ph)` with the `libm` cosine and sine.
fn polar(m: f64, ph: f64) -> Complex64 {
    Complex64::new(m * libm::cos(ph), m * libm::sin(ph))
}

/// PCG32 stream of [`Multipath::single_frequency_network`].
const SFN_STREAM: u64 = 0x0073_666e;

/// Largest delay of a [`Multipath`] tap, in samples.
pub const MULTIPATH_MAX_DELAY: f64 = 65_536.0;

/// A static multipath channel: the output is the sum of delayed and weighted copies of
/// the input, `y[n] = sum_t g_t x(n - d_t)` over the taps `(d_t, g_t)` (the delay in samples,
/// `0 <= d_t <=` [`MULTIPATH_MAX_DELAY`], the complex gain). Input samples before index 0 are
/// zero. An integer delay shifts the index exactly; a fractional delay is applied with the
/// windowed-sinc interpolator of [`ClockDrift`] (32 taps per side, 4-term Blackman–Harris
/// window), all in f64. The taps are combined into one impulse response at construction.
///
/// A fractional delay below 32 samples needs input samples after `n`, so output `n` is produced
/// once input `n + lag()` has arrived: the first [`lag`](Multipath::lag) inputs produce no output
/// (as for [`ClockDrift`], a lag in processing, not in position). Integer delays have lag 0.
///
/// The presets [`mild`](Multipath::mild) and [`severe`](Multipath::severe) take their delays in
/// symbols ([`Multipath::MILD`], [`Multipath::SEVERE`]) and scale them by the samples per
/// symbol `sps`.
///
/// ```
/// use num_complex::Complex64;
/// use sdrk_testkit::impair::{Impairment, Multipath};
/// // A direct path and an echo of half the amplitude two samples later.
/// let mut ch = Multipath::new(&[(0.0, Complex64::new(1.0, 0.0)), (2.0, Complex64::new(0.5, 0.0))])?;
/// assert_eq!(ch.lag(), 0);
/// let mut y = Vec::new();
/// ch.process(&[Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)], &mut y);
/// assert_eq!(y, [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.5, 0.0)]);
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Multipath {
    /// The combined impulse response: `h[m]` weights the input `n + lag - m` of output `n`.
    h: Vec<Complex64>,
    lag: usize,
    /// The last `h.len()` inputs, oldest first (zeros before the first input).
    hist: std::collections::VecDeque<Complex64>,
    /// Inputs still to be taken before the first output.
    pending: usize,
    /// The taps of `h` that are not zero, `(m, h[m])` ascending in `m`, where the channel sums
    /// only them ([`single_frequency_network`](Multipath::single_frequency_network)).
    sparse: Option<Vec<(usize, Complex64)>>,
}

impl Multipath {
    /// The preset `mild`: `(delay in symbols, magnitude, phase in radians)` of
    /// each tap, `1`, `0.3 e^(j1)` after 1.3 symbols and `0.1 e^(-j2)` after 2.7 symbols.
    pub const MILD: [(f64, f64, f64); 3] = [(0.0, 1.0, 0.0), (1.3, 0.3, 1.0), (2.7, 0.1, -2.0)];

    /// The preset `severe`: `1`, `0.6 e^(j0.5)` after 0.8 symbols,
    /// `0.4 e^(-j1.5)` after 2.1 symbols and `0.2` after 4 symbols.
    pub const SEVERE: [(f64, f64, f64); 4] = [
        (0.0, 1.0, 0.0),
        (0.8, 0.6, 0.5),
        (2.1, 0.4, -1.5),
        (4.0, 0.2, 0.0),
    ];

    /// A channel with the taps `(delay in samples, gain)`.
    ///
    /// # Errors
    /// `InvalidParameter` if there is no tap, a delay is not finite or outside
    /// `0 ..= MULTIPATH_MAX_DELAY`, or a gain is not finite.
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use sdrk_testkit::impair::Multipath;
    /// let one = Complex64::new(1.0, 0.0);
    /// assert_eq!(Multipath::new(&[(0.0, one), (2.5, one)])?.lag(), 29);
    /// assert!(Multipath::new(&[]).is_err());
    /// assert!(Multipath::new(&[(-1.0, one)]).is_err());
    /// assert!(Multipath::new(&[(1.0, Complex64::new(f64::NAN, 0.0))]).is_err());
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn new(taps: &[(f64, Complex64)]) -> Result<Self, Error> {
        let valid = |(d, g): &(f64, Complex64)| {
            d.is_finite()
                && (0.0..=MULTIPATH_MAX_DELAY).contains(d)
                && g.re.is_finite()
                && g.im.is_finite()
        };
        if taps.is_empty() || !taps.iter().all(valid) {
            return Err(Error::InvalidParameter(
                "multipath needs at least one tap, delays from 0 to 65536 samples and finite gains",
            ));
        }
        // The contributions (lag, gain): lag j weights the input n - j of output n.
        let rot = sinc_rotations();
        let mut parts: Vec<(i64, Complex64)> = Vec::new();
        let half = DRIFT_TAPS_PER_SIDE as i64;
        for &(d, g) in taps {
            let whole = libm::floor(d);
            let frac = d - whole;
            let whole = whole as i64;
            if frac == 0.0 {
                parts.push((whole, g));
                continue;
            }
            // p = n - d: floor(p) = n - whole - 1 and mu = p - floor(p) = 1 - frac; tap k weights
            // the input floor(p) - 31 + k, which is n - (whole + 32 - k).
            for (k, c) in sinc_taps(&rot, 1.0 - frac).iter().enumerate() {
                if *c != 0.0 {
                    parts.push((whole + half - k as i64, g * *c));
                }
            }
        }
        let min = parts.iter().map(|p| p.0).min().unwrap_or(0);
        let max = parts.iter().map(|p| p.0).max().unwrap_or(0);
        let lag = usize::try_from(-min.min(0)).unwrap_or(0);
        let len = usize::try_from(max - min.min(0) + 1).unwrap_or(1);
        let mut h = vec![Complex64::new(0.0, 0.0); len];
        for (j, g) in parts {
            if let Some(v) = usize::try_from(j + lag as i64)
                .ok()
                .and_then(|m| h.get_mut(m))
            {
                *v += g;
            }
        }
        let hist = core::iter::repeat_n(Complex64::new(0.0, 0.0), len).collect();
        Ok(Self {
            h,
            lag,
            hist,
            pending: lag,
            sparse: None,
        })
    }

    /// The preset `taps` (delay in symbols, magnitude, phase) with the delays scaled by `sps`.
    fn preset(taps: &[(f64, f64, f64)], sps: f64) -> Result<Self, Error> {
        if !(sps.is_finite() && sps > 0.0) {
            return Err(Error::InvalidParameter(
                "the samples per symbol must be finite and positive",
            ));
        }
        let scaled: Vec<(f64, Complex64)> = taps
            .iter()
            .map(|&(d, m, ph)| (d * sps, polar(m, ph)))
            .collect();
        Self::new(&scaled)
    }

    /// The preset [`MILD`](Multipath::MILD) at `sps` samples per symbol (`sps` 1 for a channel on
    /// the symbol stream).
    ///
    /// # Errors
    /// `InvalidParameter` if `sps` is not finite and positive, or a scaled delay exceeds
    /// [`MULTIPATH_MAX_DELAY`].
    ///
    /// ```
    /// use sdrk_testkit::impair::Multipath;
    /// let ch = Multipath::mild(4.0)?; // delays 0, 5.2 and 10.8 samples
    /// assert_eq!(ch.lag(), 31 - 5);
    /// assert!(Multipath::mild(0.0).is_err());
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn mild(sps: f64) -> Result<Self, Error> {
        Self::preset(&Self::MILD, sps)
    }

    /// The preset [`SEVERE`](Multipath::SEVERE) at `sps` samples per symbol.
    ///
    /// # Errors
    /// As [`mild`](Multipath::mild).
    ///
    /// ```
    /// use sdrk_testkit::impair::Multipath;
    /// let ch = Multipath::severe(1.0)?; // delays 0, 0.8, 2.1 and 4 symbols
    /// assert_eq!(ch.lag(), 31);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn severe(sps: f64) -> Result<Self, Error> {
        Self::preset(&Self::SEVERE, sps)
    }

    /// The largest number of taps of [`single_frequency_network`](Multipath::single_frequency_network).
    pub const SFN_MAX_TAPS: usize = 8;

    /// A single-frequency network: the direct path `1` and `taps - 1` echoes of other transmitters
    /// at whole-sample delays drawn uniformly from 1 to `max_delay` samples (the guard interval
    /// of the transmission), each with a magnitude drawn uniformly from 0.2 to 1 and a phase
    /// uniformly from 0 to 2 pi, in this order per echo from a [`Pcg32`] with the seed. The
    /// delays are whole samples, so the channel has lag 0; it sums only its paths, one product
    /// per path (two echoes at the same delay add up to one path).
    ///
    /// # Errors
    /// `InvalidParameter` for `taps` outside 1 to [`SFN_MAX_TAPS`](Multipath::SFN_MAX_TAPS), or a
    /// `max_delay` of 0 with echoes or above [`MULTIPATH_MAX_DELAY`].
    ///
    /// ```
    /// use sdrk_testkit::impair::Multipath;
    /// let ch = Multipath::single_frequency_network(8, 410, 944)?;
    /// let h = ch.response();
    /// assert_eq!((ch.lag(), h[0].re), (0, 1.0));
    /// assert!(h.len() <= 411 && h.iter().filter(|g| g.norm_sqr() > 0.0).count() <= 8);
    /// assert!(Multipath::single_frequency_network(9, 410, 1).is_err());
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn single_frequency_network(
        taps: usize,
        max_delay: usize,
        seed: u64,
    ) -> Result<Self, Error> {
        if !(1..=Self::SFN_MAX_TAPS).contains(&taps)
            || (taps > 1 && max_delay == 0)
            || max_delay as f64 > MULTIPATH_MAX_DELAY
        {
            return Err(Error::InvalidParameter(
                "a single-frequency network has 1 to 8 taps and echoes from 1 to 65536 samples",
            ));
        }
        let mut rng = Pcg32::new(seed, SFN_STREAM);
        let mut list = vec![(0.0, Complex64::new(1.0, 0.0))];
        let span = u32::try_from(max_delay).unwrap_or(u32::MAX);
        for _ in 1..taps {
            let delay = f64::from(rng.below(span) + 1);
            let magnitude = 0.2 + 0.8 * rng.next_f64();
            let phase = core::f64::consts::TAU * rng.next_f64();
            list.push((delay, polar(magnitude, phase)));
        }
        let mut channel = Self::new(&list)?;
        let taps = channel.h.iter().enumerate();
        channel.sparse = Some(
            taps.filter(|(_, g)| **g != Complex64::new(0.0, 0.0))
                .map(|(m, g)| (m, *g))
                .collect(),
        );
        Ok(channel)
    }

    /// The processing lag: output `n` is produced once input `n + lag` has arrived (0 when all
    /// delays are whole samples, otherwise `31 - floor(d)` for the smallest fractional delay
    /// `d` below 32 samples).
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use sdrk_testkit::impair::Multipath;
    /// assert_eq!(Multipath::new(&[(40.5, Complex64::new(1.0, 0.0))])?.lag(), 0);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn lag(&self) -> usize {
        self.lag
    }

    /// The combined impulse response: element `m` weights the input `n + lag - m` of output `n`.
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use sdrk_testkit::impair::Multipath;
    /// let ch = Multipath::new(&[(1.0, Complex64::new(0.0, 2.0))])?;
    /// assert_eq!(ch.response(), [Complex64::new(0.0, 0.0), Complex64::new(0.0, 2.0)]);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn response(&self) -> &[Complex64] {
        &self.h
    }
}

impl Impairment for Multipath {
    fn process(&mut self, input: &[Complex64], output: &mut Vec<Complex64>) {
        output.reserve(input.len());
        for x in input {
            self.hist.pop_front();
            self.hist.push_back(*x);
            if self.pending > 0 {
                self.pending -= 1;
                continue;
            }
            let mut acc = Complex64::new(0.0, 0.0);
            if let Some(taps) = &self.sparse {
                // `hist` holds `h.len()` inputs, the newest last, so input `n - m` is at
                // `len - 1 - m`.
                let newest = self.hist.len().saturating_sub(1);
                for (m, g) in taps {
                    if let Some(v) = newest.checked_sub(*m).and_then(|i| self.hist.get(i)) {
                        acc += *g * *v;
                    }
                }
            } else {
                for (g, v) in self.h.iter().zip(self.hist.iter().rev()) {
                    acc += *g * *v;
                }
            }
            output.push(acc);
        }
    }
}

/// A list of impairments applied in order (the output of one is the input of the next).
///
/// ```
/// use num_complex::Complex64;
/// use sdrk_testkit::impair::{Awgn, ChannelChain, ClockDrift, FrequencyOffset, Impairment};
/// let mut ch = ChannelChain::new()
///     .with(ClockDrift::new(50.0)?)
///     .with(FrequencyOffset::new(10.0, 48_000.0)?)
///     .with(Awgn::from_ebn0(8.0, 1, 4.1, 1.0, 495)?);
/// assert_eq!(ch.len(), 3);
/// let mut out = Vec::new();
/// ch.process(&[Complex64::new(1.0, 0.0); 100], &mut out);
/// assert_eq!(out.len(), 100 - 32);
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Default)]
pub struct ChannelChain {
    stages: Vec<Box<dyn Impairment>>,
    scratch: Vec<Complex64>,
}

impl core::fmt::Debug for ChannelChain {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ChannelChain")
            .field("stages", &self.stages.len())
            .finish_non_exhaustive()
    }
}

impl ChannelChain {
    /// An empty chain (passes the input through).
    ///
    /// ```
    /// use sdrk_testkit::impair::ChannelChain;
    /// assert!(ChannelChain::new().is_empty());
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a stage (builder form).
    ///
    /// ```
    /// use sdrk_testkit::impair::{Awgn, ChannelChain};
    /// assert_eq!(ChannelChain::new().with(Awgn::new(0.1, 1)?).len(), 1);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    #[must_use]
    pub fn with(mut self, stage: impl Impairment + 'static) -> Self {
        self.push(stage);
        self
    }

    /// Appends a stage.
    ///
    /// ```
    /// use sdrk_testkit::impair::{ChannelChain, ClockDrift};
    /// let mut ch = ChannelChain::new();
    /// ch.push(ClockDrift::new(-20.0)?);
    /// assert_eq!(ch.len(), 1);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn push(&mut self, stage: impl Impairment + 'static) {
        self.stages.push(Box::new(stage));
    }

    /// Number of stages.
    ///
    /// ```
    /// use sdrk_testkit::impair::ChannelChain;
    /// assert_eq!(ChannelChain::new().len(), 0);
    /// ```
    pub fn len(&self) -> usize {
        self.stages.len()
    }

    /// True if the chain has no stage.
    ///
    /// ```
    /// use sdrk_testkit::impair::ChannelChain;
    /// assert!(ChannelChain::new().is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }
}

impl Impairment for ChannelChain {
    fn process(&mut self, input: &[Complex64], output: &mut Vec<Complex64>) {
        let mut cur: Vec<Complex64> = input.to_vec();
        for stage in &mut self.stages {
            self.scratch.clear();
            stage.process(&cur, &mut self.scratch);
            core::mem::swap(&mut cur, &mut self.scratch);
        }
        output.extend_from_slice(&cur);
    }
}
