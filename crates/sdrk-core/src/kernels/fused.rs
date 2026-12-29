//! Fused kernels: receive and transmit chains that a backend may implement in one pass.
//!
//! Each trait has a generic chaining function in [`crate::fused`]; `Scalar`, `Reference`
//! and the facade implement the trait by calling it with the best single kernels. A
//! backend may provide a truly fused version, which must be bit-identical to the chained
//! result of the same backend's single kernels.

use crate::error::Result;
use crate::kernels::decim::FirDecimState;
use crate::kernels::demod::{DeemphasisState, QuadDemodState};
use crate::kernels::interp::FirInterpState;
use crate::kernels::mix::Nco;
use crate::timing::Progress;
use crate::types::ComplexSample;

/// Digital down-converter: `rotate` followed by `fir_decimate`.
pub trait Ddc<T: ComplexSample> {
    /// Rotates `input` by the oscillator and decimates it. `scratch` holds the rotated
    /// samples; the call processes `min(input.len(), scratch.len(), fir.max_input_for_output(output.len()))`
    /// input samples, so the oscillator phase stays exact when the output space is limited.
    /// Returns the consumed and produced counts; the caller resubmits unconsumed input.
    fn ddc<Taps, Hist>(
        &self,
        nco: &mut Nco,
        fir: &mut FirDecimState<T, Taps, Hist>,
        input: &[T],
        output: &mut [T],
        scratch: &mut [T],
    ) -> Result<Progress>
    where
        Taps: AsRef<[T::Real]>,
        Hist: AsRef<[T]> + AsMut<[T]>;
}

/// Digital up-converter: `fir_interpolate` followed by `rotate`.
pub trait Duc<T: ComplexSample> {
    /// Interpolates as many whole input samples as `output` (and `scratch`) can take, then
    /// rotates the interpolated samples into `output`. Returns the consumed and produced
    /// counts; the caller resubmits unconsumed input.
    fn duc<Taps, Hist, Work>(
        &self,
        fir: &mut FirInterpState<T, Taps, Hist, Work>,
        nco: &mut Nco,
        input: &[T],
        output: &mut [T],
        scratch: &mut [T],
    ) -> Result<Progress>
    where
        Taps: AsRef<[T::Real]>,
        Hist: AsRef<[T]> + AsMut<[T]>,
        Work: AsRef<[T::Real]> + AsMut<[T::Real]>;
}

/// FM demodulator: `quad_demod` followed by `deemphasis`.
pub trait FmDemod<T: ComplexSample> {
    /// Demodulates `input` into `output_audio` (`output_audio.len() == input.len()`).
    /// `scratch_real` holds the discriminator output; a shorter scratch makes the kernel work
    /// in several pieces, a scratch of length 0 is `BufferTooSmall` for a non-empty input.
    fn fm_demod(
        &self,
        quad: &mut QuadDemodState<T>,
        deemph: &mut DeemphasisState<T::Real>,
        input: &[T],
        output_audio: &mut [T::Real],
        scratch_real: &mut [T::Real],
        gain: T::Real,
    ) -> Result<()>;
}
