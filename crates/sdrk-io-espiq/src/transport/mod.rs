//! How bytes reach the device. A transport moves bytes and knows nothing of
//! frames; nothing above it learns which interface it uses. What belongs to
//! one interface (raw mode, reset lines, bridge chips) stays in its module.

use crate::Result;
use std::time::Duration;

#[allow(unsafe_code)]
pub mod serial;

/// What a transport can take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Properties {
    /// Bytes per write.
    pub max_write: usize,
    /// The interface checks its bytes itself (USB): samples to the device
    /// go without a CRC-32 (3.2).
    pub checked: bool,
}

/// What one [`Transport::exchange`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Progress {
    /// Bytes of `out` that were sent.
    pub written: usize,
    /// Bytes received into `input`.
    pub read: usize,
}

/// A connection to one device.
pub trait Transport: Send {
    /// What the transport can take now.
    fn properties(&self) -> Properties;

    /// Sends from `out` and receives into `input`. Returns as soon as either
    /// makes progress, or after `timeout`.
    ///
    /// # Errors
    /// `Disconnected` when the device went away, `Io` for other failures.
    fn exchange(&mut self, out: &[u8], input: &mut [u8], timeout: Duration) -> Result<Progress>;

    /// The line rate, where the interface has one.
    fn line(&mut self) -> Option<&mut dyn LineRate> {
        None
    }
}

/// The rate of a line that has one (a UART), as host and device agree on it
/// (2.4).
pub trait LineRate {
    /// The rate now, in baud.
    fn rate(&self) -> u32;

    /// Sets the rate of the host's side. `Unsupported` if the port or its
    /// bridge cannot do it; then the rate is unchanged.
    ///
    /// # Errors
    /// `Unsupported`, or the error of the port.
    fn set_rate(&mut self, baud: u32) -> Result<()>;

    /// The rates the host would raise the line to, the best first, as far
    /// as the bridge is known to do them; also with a fixed rate, since an
    /// earlier host may have left the device at one of them (2.2).
    fn candidates(&self) -> Vec<u32>;

    /// The rate the user fixed, if any: then the only rate to raise to.
    fn fixed(&self) -> Option<u32>;

    /// Discards the bytes in the buffers of the port.
    fn flush(&mut self);
}
