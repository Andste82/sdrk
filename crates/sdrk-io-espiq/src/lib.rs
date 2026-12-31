#![doc = include_str!("../README.md")]
//!
//! - The driver is the crate `espiq`, reachable as [`espiq`] and, of an open
//!   device, with [`Espiq::device`]. This crate only translates its types
//!   into those of `sdrk-io`.
//! - Profiles: the application sets rate and bandwidth, and the nearest
//!   continuous profile is taken, in its format with the most bits.
//! - Flags: a gap is `GAP_BEFORE`, samples the application did not read in
//!   time are `OVERFLOW`, a retune is `RETUNED`; the first block has a
//!   host-time anchor.

#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing
)]

mod device;
mod error;
mod profiles;
mod stream;

pub use device::{DRIVER, Espiq, RX_STAGE, TX_STAGE};
pub use error::{Error, Result};
pub use espiq;
pub use espiq::{DeviceInfo, ports};
pub use stream::{EspiqRx, EspiqTx};

#[cfg(test)]
mod tests {
    fn assert_send<T: Send>() {}

    #[test]
    fn the_public_types_are_send() {
        assert_send::<crate::Espiq>();
        assert_send::<crate::EspiqRx>();
        assert_send::<crate::EspiqTx>();
        assert_send::<crate::Error>();
        assert_send::<crate::DeviceInfo>();
    }
}
