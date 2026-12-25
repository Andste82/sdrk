#![doc = include_str!("../README.md")]
//!
//! - Protocol: ESPIQ 1.0 (`PROTOCOL.md` of ESPIQ). Opening sends `PING`,
//!   `GET_INFO`, `STOP` and one `SET` with every setting the driver uses;
//!   a command is repeated after 500 ms (`START`: 3 s) with the same frame.
//! - Profiles: the application sets rate and bandwidth; the driver picks
//!   the profile from what the device offers and keeps it internal. Only
//!   continuous profiles count.
//! - Streams: one at a time (`full_duplex` is `false`). A dedicated I/O
//!   thread carries the frames of a running stream; commands go through it.
//!   RX: the 24-bit index is extended, a jump of the index is
//!   `GAP_BEFORE`, samples the queue dropped are `OVERFLOW`, a retune is
//!   `RETUNED`; the first block has a host-time anchor. TX: the driver
//!   never sends at or above the credit of the device and never has more
//!   than 250 ms of samples in it; a transmission starts with the first
//!   samples written and ends with `BURST_END`, or once the writer is
//!   silent and the samples have played; underruns are `UNDERRUN`.

#![deny(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing
)]

mod caps;
mod connection;
mod device;
mod error;
mod rx;
pub mod transport;
mod tx;
mod wire;

pub use device::{DRIVER, DeviceInfo, Espiq, RX_STAGE, TX_STAGE};
pub use error::{Error, Result};
pub use rx::EspiqRx;
pub use transport::serial::{PortInfo, SerialPort, ports};
pub use transport::{Progress, Properties, Transport};
pub use tx::EspiqTx;
