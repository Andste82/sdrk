#![doc = include_str!("../README.md")]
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
