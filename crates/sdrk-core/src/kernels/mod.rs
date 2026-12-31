//! Kernel traits, one trait per kernel, generic over the sample type.

pub mod agc;
pub mod auto_notch;
pub mod basic;
pub mod biquad;
pub mod channelize;
pub mod constellation;
pub mod conv;
pub mod convert;
pub mod costas;
pub mod decim;
pub mod demod;
pub mod differential;
pub mod differential_encode;
pub mod dot;
pub mod equalize;
pub mod fft;
pub mod filter;
pub mod fused;
pub mod halfband;
pub mod interp;
pub mod iq_moments;
pub mod math;
pub mod mix;
pub mod modulate;
pub mod moving_sum;
pub mod noise;
pub mod noise_blank;
pub mod preemph_limit;
pub mod rds;
pub mod scramble;
pub mod spectrum;
pub mod squelch;
pub mod stereo;
pub mod symbol_sync;
pub mod xcorr;

/// `Ok` when both lengths are equal, else `LengthMismatch { expected, got }`. Public for kernel
/// implementations in backend crates.
pub fn check_len(expected: usize, got: usize) -> crate::error::Result<()> {
    if expected == got {
        Ok(())
    } else {
        Err(crate::error::Error::LengthMismatch { expected, got })
    }
}
