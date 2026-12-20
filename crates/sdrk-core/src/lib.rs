//! Core of SDRk: sample types, kernel traits, the states and the shared math of the kernels,
//! and the reference implementation (feature `reference`). The scalar implementation `Scalar`
//! is in `sdrk-kernels-scalar`.
//!
//! Layer `core`, heap-free; depends only on `sdrk-io`.
//!
//! ```
//! use sdrk_core::{num::q15_mul, Q15};
//! assert_eq!(q15_mul(Q15(16384), Q15(16384)), Q15(8192));
//! ```
#![no_std]
// No unsafe code (O6b, D3406: the x86 intrinsics of the scalar, D3005 and D3017, are gone).
#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing
)]

#[cfg(feature = "std")]
extern crate std;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod error;
pub mod fused;
pub mod kernels;
mod macros;
pub mod num;
#[cfg(feature = "reference")]
mod reference;
pub mod tables;
pub mod timing;
mod types;
pub mod window;

pub use error::{Error, Result};
#[cfg(feature = "reference")]
pub use reference::{REFERENCE_IN_PLACE_MAX, Reference};
pub use timing::*;
pub use types::*;
