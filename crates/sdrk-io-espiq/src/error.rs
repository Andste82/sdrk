//! The error type of the driver.

use sdrk_io::{ErrorKind, SdrkError};

/// An error of the driver.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A value the device cannot take (kind: `InvalidArgument`).
    InvalidArgument(String),
    /// Not possible now, for example while a stream runs (kind: `InvalidState`).
    InvalidState(String),
    /// The device or the platform cannot do this (kind: `Unsupported`).
    Unsupported(String),
    /// No ESPIQ device answered (kind: `Device`).
    NotFound(String),
    /// Another program holds the port (kind: `Device`).
    Busy(String),
    /// The port could not be opened, read or written (kind: `Io`).
    Io(String),
    /// The device did not answer in time (kind: `Timeout`).
    Timeout(String),
    /// The device went away (kind: `Disconnected`).
    Disconnected(String),
    /// The device reported a failure or broke the protocol (kind: `Device`).
    Device(String),
}

/// Result alias of this crate.
pub type Result<T, E = Error> = core::result::Result<T, E>;

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (what, text) = match self {
            Self::InvalidArgument(t) => ("invalid argument", t),
            Self::InvalidState(t) => ("invalid state", t),
            Self::Unsupported(t) => ("unsupported", t),
            Self::NotFound(t) => ("not found", t),
            Self::Busy(t) => ("busy", t),
            Self::Io(t) => ("i/o error", t),
            Self::Timeout(t) => ("timeout", t),
            Self::Disconnected(t) => ("disconnected", t),
            Self::Device(t) => ("device error", t),
        };
        write!(f, "{what}: {text}")
    }
}

impl core::error::Error for Error {}

impl SdrkError for Error {
    fn kind(&self) -> ErrorKind {
        match self {
            Self::InvalidArgument(_) => ErrorKind::InvalidArgument,
            Self::InvalidState(_) => ErrorKind::InvalidState,
            Self::Unsupported(_) => ErrorKind::Unsupported,
            Self::Io(_) => ErrorKind::Io,
            Self::Timeout(_) => ErrorKind::Timeout,
            Self::Disconnected(_) => ErrorKind::Disconnected,
            Self::NotFound(_) | Self::Busy(_) | Self::Device(_) => ErrorKind::Device,
        }
    }
}

/// The error of a status other than `OK` in the answer to `what`.
pub(crate) fn status_error(what: &str, status: u16) -> Error {
    use crate::wire::status;
    let text = format!("the device answered {what} with status {status}");
    match status {
        status::OUT_OF_RANGE => Error::InvalidArgument(text),
        status::STATE => Error::InvalidState(text),
        status::UNKNOWN => Error::Unsupported(text),
        _ => Error::Device(text),
    }
}
