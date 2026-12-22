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

mod error;
mod iso8601;
pub mod packets;
mod raw;
mod sigmf;
mod wav;

pub use error::{Error, Result};
pub use iso8601::{format_iso8601_ns, parse_iso8601_ns};
pub use raw::{FlagCounts, RawReader, RawWriter};
pub use sigmf::{
    Annotation, Capture, SIGMF_VERSION, SigmfReader, SigmfWriter, datatype_of_format,
    format_of_datatype, sigmf_paths,
};
pub use wav::{WAV_HEADER_BYTES, WavReader, WavWriter};
