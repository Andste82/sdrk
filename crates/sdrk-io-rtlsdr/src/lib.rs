#![doc = include_str!("../README.md")]
//!
//! - Tuning range from the tuner: 24 to 1766 MHz; from 500 kHz with the
//!   upconverter of the RTL-SDR Blog V4; 0 to 28.8 MHz with direct sampling.
//!   Rates 225001 to 300000 and 900001 to 3200000 S/s; the hardware runs at
//!   the exact fraction of its resampler ([`tuner::exact_rate`]). One gain
//!   stage `tuner`; a value is set to the nearest entry of the gain list.
//! - Reading: a dedicated thread per running dongle keeps the bulk transfers
//!   in flight and fills a bounded queue; transfers that do not fit are
//!   dropped and the next block carries `OVERFLOW` and `GAP_BEFORE` with the
//!   index advanced by the lost samples. An unplugged dongle makes the stream
//!   fail with `Disconnected`.
//! - [`Driver`] and [`Radio`] separate the logic from the USB transport:
//!   [`UsbDriver`] is the real bus, [`fake::FakeDriver`] a simulated one for
//!   tests without hardware.
//!
//! Opening a dongle detaches the kernel DVB driver `dvb_usb_rtl28xxu` from it and closing
//! binds it again, as librtlsdr does (blacklisting the module is not needed, but keeps the DVB
//! driver from taking the dongle back after a replug).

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
pub mod driver;
pub mod fake;
mod stream;
pub mod tuner;
mod usb;

pub use device::{
    DEFAULT_CENTER_HZ, DEFAULT_GAIN_DB, DEFAULT_RATE_HZ, DRIVER, RtlSdr, StreamOptions,
};
pub use driver::{
    DirectSampling, Driver, DriverError, DriverErrorKind, Radio, Transfers, TunerKind, UsbInfo,
};
pub use stream::RtlRx;
pub use usb::UsbDriver;
