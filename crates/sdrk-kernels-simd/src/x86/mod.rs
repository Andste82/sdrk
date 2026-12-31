//! The paths of the x86-64 levels (SSE2, SSE4.2, AVX2 with FMA, AVX-512) that call the intrinsics
//! of `core::arch::x86_64`: one file per kernel, beside the kernel's generic code in `generic`.

pub(crate) mod am_mod;
pub(crate) mod biquad;
pub(crate) mod channelize;
#[allow(unsafe_code)]
pub(crate) mod convert;
#[allow(unsafe_code)]
pub(crate) mod convert_out;
pub(crate) mod demod;
pub(crate) mod differential;
pub(crate) mod differential_encode;
pub(crate) mod dot;
pub(crate) mod equalize;
pub(crate) mod fft;
pub(crate) mod iq_moments;
pub(crate) mod math;
pub(crate) mod mix;
#[cfg(feature = "nco-tables")]
pub(crate) mod modulate;
pub(crate) mod moving_sum;
#[allow(unsafe_code)]
pub(crate) mod noise;
pub(crate) mod qam;
pub(crate) mod scale;
#[allow(unsafe_code)]
pub(crate) mod scramble;
pub(crate) mod spectrum;
pub(crate) mod stereo;
#[cfg(feature = "nco-tables")]
#[allow(unsafe_code)]
pub(crate) mod table;
pub(crate) mod viterbi;
