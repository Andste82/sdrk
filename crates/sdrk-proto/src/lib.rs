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

pub mod adsb;
pub mod ax25;
pub mod bit_fields;
pub mod crc;
pub mod dab;
pub mod dvb;
mod error;
pub mod fec;
pub mod frame;
pub mod hdlc;
pub mod lfsr;
pub mod morse;
pub mod nrzi;
pub mod packet;
pub mod prbs;
pub mod pulses;
pub mod rds;
pub mod sensors;
pub mod slicers;
pub mod tetra;
pub mod whiten;

pub use error::{Error, ProtoError, Result};
pub use packet::{MAX_PACKET_BYTES, Packet, PacketFlags};
