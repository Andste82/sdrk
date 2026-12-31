//! The error type of the driver.

use sdrk_io::{ErrorKind, SdrkError};

/// An error of the driver `espiq`, with its kind in SDRk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub espiq::Error);

/// Result alias of this crate.
pub type Result<T, E = Error> = core::result::Result<T, E>;

impl From<espiq::Error> for Error {
    fn from(e: espiq::Error) -> Error {
        Error(e)
    }
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.0.fmt(f)
    }
}

impl core::error::Error for Error {}

impl SdrkError for Error {
    fn kind(&self) -> ErrorKind {
        match &self.0 {
            espiq::Error::InvalidArgument(_) => ErrorKind::InvalidArgument,
            espiq::Error::InvalidState(_) => ErrorKind::InvalidState,
            espiq::Error::Unsupported(_) => ErrorKind::Unsupported,
            espiq::Error::Io(_) => ErrorKind::Io,
            espiq::Error::Timeout(_) => ErrorKind::Timeout,
            espiq::Error::Disconnected(_) => ErrorKind::Disconnected,
            _ => ErrorKind::Device,
        }
    }
}
