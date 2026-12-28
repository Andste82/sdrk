#![doc = include_str!("../README.md")]
//!
//! - Protocol: ESPIQ 1.0 (`PROTOCOL.md` of ESPIQ). Opening sends `PING`,
//!   `GET_INFO`, `STOP` and one `SET` with every setting the driver uses;
//!   a command is repeated after 500 ms (`START` of a reception: 3 s; for a
//!   transmission: 150 ms) with the same frame.
//!   On a UART the device is found first, at 921 600 baud or at a rate an
//!   earlier host left, and the rate is raised with `LINK_BAUD` to the best
//!   of 3 M, 2 M and 921 600 baud that bridge, line and device can do,
//!   checked with long `PING`s; before the port closes, the device goes back
//!   to 921 600 baud.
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
pub use transport::{LineRate, Progress, Properties, Transport};
pub use tx::EspiqTx;

#[cfg(test)]
mod tests {
    fn assert_send<T: Send>() {}

    #[test]
    fn the_public_types_are_send() {
        assert_send::<crate::Espiq>();
        assert_send::<crate::EspiqRx>();
        assert_send::<crate::EspiqTx>();
        assert_send::<crate::SerialPort>();
        assert_send::<crate::Error>();
        assert_send::<crate::DeviceInfo>();
        assert_send::<crate::PortInfo>();
    }
}
