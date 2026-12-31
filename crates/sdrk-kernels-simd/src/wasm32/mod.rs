//! The paths of wasm32 with `simd128` that call the intrinsics of `core::arch::wasm32`: one file
//! per kernel, beside the kernel's generic code in `generic`.

pub(crate) mod am_mod;
pub(crate) mod convert;
pub(crate) mod convert_out;
pub(crate) mod dot;
pub(crate) mod fft;
pub(crate) mod iq_moments;
pub(crate) mod math;
#[cfg_attr(not(feature = "nco-tables"), allow(unsafe_code))]
pub(crate) mod mix;
pub(crate) mod modulate;
pub(crate) mod noise;
pub(crate) mod qam;
pub(crate) mod scale;
pub(crate) mod scramble;
pub(crate) mod spectrum;
pub(crate) mod stereo;
pub(crate) mod table;
pub(crate) mod viterbi;
