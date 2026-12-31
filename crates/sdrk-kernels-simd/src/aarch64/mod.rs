//! The paths of AArch64 (NEON) that call the intrinsics of `core::arch::aarch64`: one file per
//! kernel, beside the kernel's generic code in `generic`.

#[allow(unsafe_code)]
pub(crate) mod agc;
#[allow(unsafe_code)]
pub(crate) mod am_mod;
pub(crate) mod biquad;
#[allow(unsafe_code)]
pub(crate) mod convert;
pub(crate) mod convert_out;
#[allow(unsafe_code)]
pub(crate) mod demod;
#[allow(unsafe_code)]
pub(crate) mod differential;
#[allow(unsafe_code)]
pub(crate) mod differential_encode;
pub(crate) mod dot;
pub(crate) mod equalize;
pub(crate) mod fft;
pub(crate) mod iq_moments;
#[allow(unsafe_code)]
pub(crate) mod math;
#[allow(unsafe_code)]
pub(crate) mod mix;
#[cfg(feature = "nco-tables")]
pub(crate) mod modulate;
pub(crate) mod noise;
pub(crate) mod qam;
pub(crate) mod scale;
#[allow(unsafe_code)]
pub(crate) mod scramble;
pub(crate) mod spectrum;
#[allow(unsafe_code)]
pub(crate) mod stereo;
#[cfg(feature = "nco-tables")]
pub(crate) mod table;
pub(crate) mod viterbi;
