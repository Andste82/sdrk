#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing
)]

mod choice;
mod device;
mod open;
#[cfg(test)]
mod tests;

pub use device::{DeviceInfo, DeviceRange, Soundcard, devices};
