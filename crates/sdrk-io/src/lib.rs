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

#[cfg(target_endian = "big")]
compile_error!("sdrk supports little-endian targets only");

mod asyncio;
mod capabilities;
mod control;
mod error;
mod format;
mod stream;
mod time;

pub use asyncio::{AsyncRxStream, AsyncTxStream};
pub use capabilities::{Capabilities, Direction, Range};
pub use control::{
    BandwidthControl, Command, CommandTime, Device, GainControl, HardwareTime, RateControl,
    TimedCommands, Tuner,
};
pub use error::{Error, ErrorKind, Result, SdrkError};
pub use format::{Align, Container, Endian, FullScale, Layout, SampleFormat, formats};
pub use stream::{BlockFlags, BlockMeta, RxStream, TxStream};
pub use time::{Rate, Ratio, SampleIndex, TimeAnchor, TimeSource};
