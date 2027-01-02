//! The error type of this crate.

use core::fmt;

use sdrk_io::{ErrorKind, SdrkError};

/// Errors of `sdrk-audio` and its backends.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// A value of the configuration is not allowed (kind: `OutOfRange`).
    OutOfRange {
        /// The name of the value.
        name: &'static str,
        /// What is allowed.
        allowed: &'static str,
    },
    /// The samples are no whole frames (kind: `LengthMismatch`).
    PartialFrame,
    /// The format cannot carry audio (kind: `Unsupported`).
    UnsupportedFormat(&'static str),
    /// No backend has this name (kind: `InvalidArgument`).
    UnknownName,
    /// The device is not there, or not any more (kind: `Disconnected`).
    DeviceNotFound,
    /// Another program uses the device (kind: `Device`).
    DeviceBusy,
    /// The system does not allow the use of the device (kind: `Device`).
    PermissionDenied,
    /// The system has no sound service (kind: `Unsupported`).
    NoSoundSystem,
    /// Another failure of the device or its driver (kind: `Device`).
    Device(&'static str),
    /// An error of the stream below an adapter (kind: that of the stream).
    Stream(ErrorKind),
    /// An error of a block (its kind).
    Block(sdrk_blocks::Error),
    /// A rate that is not allowed (its kind).
    Io(sdrk_io::Error),
}

/// Result alias of this crate.
pub type Result<T, E = Error> = core::result::Result<T, E>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange { name, allowed } => write!(f, "`{name}` must be {allowed}"),
            Self::PartialFrame => f.write_str("the samples are no whole frames"),
            Self::UnsupportedFormat(why) => write!(f, "unsupported format: {why}"),
            Self::UnknownName => f.write_str("no audio backend has this name"),
            Self::DeviceNotFound => f.write_str("the sound device is not available"),
            Self::DeviceBusy => f.write_str("another program uses the sound device"),
            Self::PermissionDenied => f.write_str("the system denies access to the sound device"),
            Self::NoSoundSystem => f.write_str("the system has no sound service"),
            Self::Device(why) => write!(f, "sound device: {why}"),
            Self::Stream(kind) => write!(f, "the stream failed: {kind}"),
            Self::Block(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for Error {}

impl SdrkError for Error {
    fn kind(&self) -> ErrorKind {
        match self {
            Self::OutOfRange { .. } => ErrorKind::OutOfRange,
            Self::PartialFrame => ErrorKind::LengthMismatch,
            Self::UnsupportedFormat(_) | Self::NoSoundSystem => ErrorKind::Unsupported,
            Self::UnknownName => ErrorKind::InvalidArgument,
            Self::DeviceNotFound => ErrorKind::Disconnected,
            Self::DeviceBusy | Self::PermissionDenied | Self::Device(_) => ErrorKind::Device,
            Self::Stream(kind) => *kind,
            Self::Block(e) => e.kind(),
            Self::Io(e) => e.kind(),
        }
    }
}

impl From<sdrk_blocks::Error> for Error {
    fn from(e: sdrk_blocks::Error) -> Self {
        Self::Block(e)
    }
}

impl From<sdrk_io::Error> for Error {
    fn from(e: sdrk_io::Error) -> Self {
        Self::Io(e)
    }
}
