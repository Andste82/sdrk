#![doc = include_str!("../README.md")]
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

mod audio;
#[cfg(feature = "std")]
mod backends;
#[cfg(feature = "std")]
mod buffered;
#[cfg(all(test, feature = "std"))]
mod clock_test;
mod error;
#[cfg(feature = "std")]
mod ring;
mod stream;

pub use audio::{AudioEvent, AudioFormat, AudioSink, AudioSource, Channels};
#[cfg(feature = "std")]
pub use backends::{Backend, Backends};
#[cfg(feature = "std")]
pub use buffered::{BufferConfig, BufferedSink, BufferedSource, DeviceFormat};
pub use error::{Error, Result};
#[cfg(feature = "std")]
pub use ring::{CaptureEnd, DeviceStatus, RenderEnd};
pub use stream::{StreamSink, StreamSource};
