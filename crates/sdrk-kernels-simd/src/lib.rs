#![doc = include_str!("../README.md")]
//!
//! # Dispatch
//!
//! With the feature `std` every kernel entry asks `fearless_simd` for the best level of the
//! running CPU; the answer is cached, so the cost per call is one load and one branch.
//! Targets without a SIMD level (for example Cortex-M) run the portable `fearless_simd`
//! fallback level, which is correct but not fast; `sdrk-kernels` uses
//! `sdrk_kernels_scalar::Scalar` there.
//!
//! # Contract
//!
//! Every kernel of this crate gives the same result as the scalar of `sdrk-core` where the
//! numeric contract says bit-exact, and stays within the contract (R090)
//! otherwise. Each kernel's file under `docs/kernels/` says which of the two applies.
#![no_std]
// `#[inline(always)]` is how `fearless_simd` carries the target features of the dispatch point
// into the kernels (without it the vector code is not compiled with the vector instructions).
// The kernels use the one-letter names of the maths (`a`, `b`, `w`, `x`, `y`) and the long
// argument lists of the dispatch closures.
#![allow(
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing,
    clippy::undocumented_unsafe_blocks
)]

// The run-time detection caches its level in a `std::sync::OnceLock` (`level::detected`).
#[cfg(all(feature = "std", target_arch = "x86_64"))]
extern crate std;

#[cfg(target_arch = "aarch64")]
mod aarch64;
mod generic;
mod level;
mod util;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm32;
#[cfg(target_arch = "x86_64")]
mod x86;

pub use generic::{sign, xcorr};

/// The SIMD implementation of the accelerated kernels.
///
/// A unit struct, like [`sdrk_kernels_scalar::Scalar`]; it implements the kernel traits of
/// `sdrk-core` for the variants it accelerates. Everything else stays with the scalar in
/// `sdrk_kernels::Sdrk`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Simd;

/// The name of the SIMD level the kernels run at on this machine, for diagnostics and the
/// benchmark reports: `"sse2"`, `"sse4.2"`, `"avx2"`, `"avx512"`, `"neon"`, `"simd128"` or
/// `"scalar"`.
///
/// ```
/// assert!(!sdrk_kernels_simd::level_name().is_empty());
/// ```
pub fn level_name() -> &'static str {
    level::name()
}
