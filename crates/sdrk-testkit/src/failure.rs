//! [`Failure`], the error of a failed check: which case, what failed and a short formatted
//! detail.
//!
//! The checks of this crate ([`arena`](crate::arena), [`conformance`](crate::conformance),
//! [`encode`](crate::encode) and [`invariance`](crate::invariance)) return it, and so do the
//! test cases of a suite. The errors of `sdrk-core` and `sdrk-io` convert into it with `?`.

use core::fmt::{self, Write};

/// A failed check: which case, what failed and a short formatted detail.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Failure {
    /// Name of the case (filled in by the suite runner when empty).
    pub case: &'static str,
    /// What went wrong, as a fixed message.
    pub msg: &'static str,
    /// Formatted details (values, indices); truncated to 160 bytes.
    pub detail: heapless::String<160>,
}

impl Failure {
    /// Creates a failure without detail.
    ///
    /// ```
    /// use sdrk_testkit::Failure;
    /// let f = Failure::new("case", "mismatch").detail(format_args!("index {}", 3));
    /// assert_eq!(f.detail.as_str(), "index 3");
    /// ```
    pub fn new(case: &'static str, msg: &'static str) -> Self {
        Self {
            case,
            msg,
            detail: heapless::String::new(),
        }
    }

    /// Sets the detail text; output beyond 160 bytes is cut off.
    #[must_use]
    pub fn detail(mut self, args: fmt::Arguments<'_>) -> Self {
        self.detail.clear();
        // A full buffer only truncates the detail; that is intended.
        let _ = Truncating(&mut self.detail).write_fmt(args);
        self
    }
}

/// Appends text to a fixed-capacity string and silently drops what does not
/// fit (whole characters only).
struct Truncating<'a>(&'a mut heapless::String<160>);

impl Write for Truncating<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for ch in s.chars() {
            if self.0.push(ch).is_err() {
                break;
            }
        }
        Ok(())
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.case, self.msg)?;
        if !self.detail.is_empty() {
            write!(f, " ({})", self.detail)?;
        }
        Ok(())
    }
}

impl core::error::Error for Failure {}

impl From<sdrk_core::Error> for Failure {
    fn from(e: sdrk_core::Error) -> Self {
        Failure::new("", "sdrk error").detail(format_args!("{e}"))
    }
}

impl From<sdrk_io::Error> for Failure {
    fn from(e: sdrk_io::Error) -> Self {
        Failure::new("", "device error").detail(format_args!("{e}"))
    }
}
