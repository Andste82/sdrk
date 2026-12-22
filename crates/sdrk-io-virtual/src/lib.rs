#![doc = include_str!("../README.md")]
//!
//! The modules are:
//!
//! - [`virtual_rx`]: a minimal virtual receiver,
//! - [`virtual_tx`]: a virtual transmitter that records writes and injects statuses,
//! - `loopback` (feature `std`): the `Loopback` channel simulator (delay, attenuation, frequency offset, noise).
#![no_std]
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

#[cfg(feature = "std")]
pub mod loopback;
pub mod virtual_rx;
pub mod virtual_tx;

pub use virtual_rx::{NoiseSource, SignalSource, SumSource, ToneSource, VirtualRx};
pub use virtual_tx::{TxRecord, VirtualTx};
