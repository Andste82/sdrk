//! Basic same-rate kernels.

use crate::error::Result;
use crate::types::ComplexSample;

/// Multiplies a complex signal by a real gain.
///
/// This is the template for every later kernel: a trait generic over the sample
/// type, implemented by `Scalar`, `Reference` and the facade `Sdrk`.
pub trait Scale<T: ComplexSample> {
    /// `output[n] = input[n] * gain` (real gain). The lengths must be equal.
    fn scale(&self, input: &[T], output: &mut [T], gain: T::Real) -> Result<()>;
}
