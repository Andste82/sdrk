//! SDRk: software-defined radio kernels, blocks and pipelines, as one dependency.
//!
//! Layer `facade`: this crate re-exports the crates of SDRk and has no code of its own. The
//! kernels are at the root (from `sdrk-kernels`: the type [`Sdrk`], which runs every kernel on
//! the fastest path of the platform, the kernel traits in [`kernels`], the sample types, and
//! [`backend_for`] and [`SIMD_BACKEND`]), the device interface is [`io`] (`sdrk-io`); every
//! other crate is a module under its name without the prefix `sdrk-`, pulled in by a feature:
//!
//! | Feature | Module | Crate |
//! | --- | --- | --- |
//! | `simd` (default) | — | the SIMD paths of the kernels (`sdrk-kernels/simd`) |
//! | `relaxed-simd` | — | relaxed SIMD multiply-add on wasm32 (`sdrk-kernels/relaxed-simd`) |
//! | `std` | — | run-time detection of the SIMD level, and the `std` parts of the crates below |
//! | `blocks` | `blocks`, `proto` | `sdrk-blocks`, `sdrk-proto` |
//! | `pipeline` | `pipeline` (and those of `blocks`) | `sdrk-pipeline` |
//! | `files` | `io_files` | `sdrk-io-files` |
//! | `rtlsdr` | `io_rtlsdr` | `sdrk-io-rtlsdr` |
//! | `hackrf` | `io_hackrf` | `sdrk-io-hackrf` |
//! | `testkit` | `testkit` | `sdrk-testkit` |
//! | `virtual` | `io_virtual` (and `testkit`) | `sdrk-io-virtual` |
//!
//! With its default features the crate is `no_std` and heap-free and builds for
//! microcontrollers; `blocks`, `testkit` and `virtual` keep it so, `pipeline`, `files` and the
//! drivers need the standard library.
//!
//! ```
//! use sdrk::{kernels::basic::Scale, Sdrk, C32};
//! let mut out = [C32::default()];
//! Sdrk.scale(&[C32::new(2.0, 4.0)], &mut out, 0.5)?;
//! assert_eq!(out[0], C32::new(1.0, 2.0));
//! # Ok::<(), sdrk::Error>(())
//! ```
#![no_std]
#![forbid(unsafe_code)]

pub use sdrk_kernels::*;

pub use sdrk_io as io;

#[cfg(feature = "blocks")]
pub use sdrk_blocks as blocks;
#[cfg(feature = "blocks")]
pub use sdrk_proto as proto;

#[cfg(feature = "pipeline")]
pub use sdrk_pipeline as pipeline;

#[cfg(feature = "files")]
pub use sdrk_io_files as io_files;
#[cfg(feature = "hackrf")]
pub use sdrk_io_hackrf as io_hackrf;
#[cfg(feature = "rtlsdr")]
pub use sdrk_io_rtlsdr as io_rtlsdr;

#[cfg(feature = "virtual")]
pub use sdrk_io_virtual as io_virtual;
#[cfg(feature = "testkit")]
pub use sdrk_testkit as testkit;
