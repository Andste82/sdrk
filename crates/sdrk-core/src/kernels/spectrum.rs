//! Kernels of the spectrum display path: windowing, magnitude squared and power in dB.

use crate::error::Result;
use crate::types::{ComplexSample, RealSample};

/// Multiplies a complex signal by a real window.
pub trait Window<T: ComplexSample> {
    /// `output[n] = input[n] * w[n]`. `w.len()` and `output.len()` must equal `input.len()`.
    /// `f32` is a plain multiply per component; `Q15` uses `q15_mul`.
    fn window(&self, input: &[T], output: &mut [T], w: &[T::Real]) -> Result<()>;
}

/// Squared magnitude of complex samples.
pub trait MagSq<T: ComplexSample> {
    /// `f32`: `re * re + im * im` (no FMA). `Q15`: `sat16(round_shift(re^2 + im^2, 15))`
    /// in `i64`; a full-scale sample saturates. The lengths must be equal.
    fn mag_sq(&self, input: &[T], output: &mut [T::Real]) -> Result<()>;
}

/// Magnitude (envelope) of complex samples.
pub trait Mag<T: ComplexSample> {
    /// `C32`: `sqrtf(re * re + im * im)` without FMA; inputs above about 1.8e19 overflow
    /// to `+inf` and NaN gives NaN. `CQ15`: `s = re^2 + im^2` of the raw values in `i64`,
    /// `r = isqrt(s)`, output `sat16(r + (s - r^2 > r))` (the square root rounded to
    /// nearest, a tie is impossible for integers); full-scale corners saturate, as in
    /// `mag_sq`. The lengths must be equal.
    fn mag(&self, input: &[T], output: &mut [T::Real]) -> Result<()>;
}

/// Linear power to decibels.
pub trait PowerDb<T: RealSample> {
    /// `output[n] = 10 * log10(max(p, 1e-20)) + offset_db` with `p` the input as linear
    /// power (`Q15`: `raw / 32768`). Negative, zero and NaN input count as `1e-20`.
    /// The lengths must be equal.
    fn power_db(&self, input: &[T], output: &mut [f32], offset_db: f32) -> Result<()>;
}
