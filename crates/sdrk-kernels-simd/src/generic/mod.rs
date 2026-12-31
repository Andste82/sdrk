//! The kernels written once against the `Simd` trait of `fearless_simd`: the code of every level,
//! and the fallback of every level-specific path of `x86`, `aarch64` and `wasm32`. One file per
//! kernel.

pub(crate) mod agc;
pub(crate) mod am_mod;
pub(crate) mod biquad;
pub(crate) mod channelize;
pub(crate) mod convert;
pub(crate) mod convert_out;
pub(crate) mod demod;
pub(crate) mod differential;
pub(crate) mod differential_encode;
pub(crate) mod dot;
pub(crate) mod encode;
pub(crate) mod equalize;
pub(crate) mod fft;
pub(crate) mod fir;
pub(crate) mod halfband;
pub(crate) mod iq_moments;
pub(crate) mod math;
pub(crate) mod mix;
pub(crate) mod modulate;
pub(crate) mod moving_sum;
pub(crate) mod noise;
pub(crate) mod qam;
pub(crate) mod rds;
pub(crate) mod recursion;
pub(crate) mod scale;
pub(crate) mod scramble;
pub mod sign;
pub(crate) mod spectrum;
pub(crate) mod stereo;
pub(crate) mod table;
pub(crate) mod viterbi;
pub mod xcorr;
