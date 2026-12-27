//! A generic Fibonacci linear-feedback shift register and the additive scrambler built on it.
//!
//! [`Lfsr`] gives the sequence `p(k) = Σ_{i=1..n} c_i p(k − i) mod 2` (EN 300 392-2 V3.8.1,
//! formula 8.41) of the connection polynomial `c(x) = 1 + Σ_{i=1..n} c_i x^i` of degree `n`
//! (1 to 32), from an initial history of `n` bits. The tap mask holds `c_i` at bit `i` (`c_0` is
//! implied and its bit stays clear); the history holds `p(k − i)` at bit `i − 1`, so bit 0 is
//! the bit before the first output. The additive scrambler XORs the sequence onto the bits
//! ([`additive_scramble_bits`]); the descrambler of soft values flips the sign of every soft
//! value whose sequence bit is 1 ([`additive_descramble_soft`]). A block starts with a new
//! register.
//!
//! [`crate::prbs::Prbs`] is a preset of this register: the taps of `x^n + x^t + 1` are bits `n`
//! and `t`, and its seed is the history.
//!
//! ```
//! use sdrk_proto::lfsr::{additive_scramble_bits, Lfsr};
//! // c(x) = 1 + x^2 + x^3 with the history p(-1) = 1, p(-2) = p(-3) = 0.
//! let mut l = Lfsr::new(3, 0b1100, 0b001)?;
//! let seq: Vec<u8> = (0..7).map(|_| l.next_bit()).collect();
//! assert_eq!(seq, [0, 1, 1, 1, 0, 0, 1]); // the period is 2^3 - 1
//! let mut bits = [1, 1, 1, 1];
//! additive_scramble_bits(&mut Lfsr::new(3, 0b1100, 0b001)?, &mut bits);
//! assert_eq!(bits, [1, 0, 0, 0]);
//! # Ok::<(), sdrk_proto::Error>(())
//! ```

use crate::error::{Error, Result};

/// The largest degree of an [`Lfsr`].
pub const LFSR_DEGREE_MAX: u32 = 32;

/// A Fibonacci LFSR of degree 1 to 32; see the module documentation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Lfsr {
    degree: u32,
    taps: u64,
    state: u64,
}

impl Lfsr {
    /// A register of `degree` (1 to 32) with the taps `taps` (bit `i` for `c_i`, `i = 1 …
    /// degree`) and the history `history` (bit `i − 1` for `p(k − i)`; only the low `degree`
    /// bits are used).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `degree` is not 1 to 32, bit `degree` of `taps` is
    /// clear, or `taps` has bit 0 or a bit above `degree` set.
    ///
    /// ```
    /// use sdrk_proto::lfsr::Lfsr;
    /// assert!(Lfsr::new(32, 1 << 32 | 1 << 7, 1).is_ok());
    /// assert!(Lfsr::new(3, 0b0110, 1).is_err()); // c_3 missing
    /// assert!(Lfsr::new(3, 0b1101, 1).is_err()); // bit 0 set
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub fn new(degree: u32, taps: u64, history: u32) -> Result<Self> {
        if !(1..=LFSR_DEGREE_MAX).contains(&degree) {
            return Err(Error::InvalidArgument("lfsr degree must be 1 to 32"));
        }
        if (taps >> degree) != 1 || taps & 1 != 0 {
            return Err(Error::InvalidArgument(
                "lfsr taps must have bit degree set and nothing above it or at bit 0",
            ));
        }
        let mask = (1u64 << degree) - 1;
        Ok(Self {
            degree,
            taps,
            state: u64::from(history) & mask,
        })
    }

    /// The degree `n`.
    pub fn degree(&self) -> u32 {
        self.degree
    }

    /// The tap mask (bit `i` for `c_i`).
    pub fn taps(&self) -> u64 {
        self.taps
    }

    /// The history of the next bit (bit `i − 1` for `p(k − i)`).
    pub fn history(&self) -> u32 {
        self.state as u32
    }

    /// The next bit `p(k)` (0 or 1); it enters the history.
    ///
    /// ```
    /// use sdrk_proto::lfsr::Lfsr;
    /// let mut l = Lfsr::new(1, 0b10, 1)?; // p(k) = p(k - 1)
    /// assert_eq!((l.next_bit(), l.next_bit()), (1, 1));
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub fn next_bit(&mut self) -> u8 {
        let bit = ((self.state & (self.taps >> 1)).count_ones() & 1) as u8;
        self.state = ((self.state << 1) | u64::from(bit)) & ((1u64 << self.degree) - 1);
        bit
    }
}

/// XORs the sequence of `lfsr` onto `bits` (one byte per bit, the sequence bit added modulo 2 to bit
/// 0): the additive scrambler and its own inverse.
///
/// ```
/// use sdrk_proto::lfsr::{additive_scramble_bits, Lfsr};
/// let mut b = [0u8, 1, 0, 1];
/// additive_scramble_bits(&mut Lfsr::new(2, 0b110, 0b11)?, &mut b);
/// additive_scramble_bits(&mut Lfsr::new(2, 0b110, 0b11)?, &mut b);
/// assert_eq!(b, [0, 1, 0, 1]);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn additive_scramble_bits(lfsr: &mut Lfsr, bits: &mut [u8]) {
    for b in bits {
        *b ^= lfsr.next_bit();
    }
}

/// Flips the sign of every soft value whose sequence bit is 1 (`0 − v`, so an erasure stays
/// `+0.0`): the additive descrambler of soft bits.
///
/// ```
/// use sdrk_proto::lfsr::{additive_descramble_soft, Lfsr};
/// let mut s = [0.5f32, -2.0, 0.0];
/// additive_descramble_soft(&mut Lfsr::new(1, 0b10, 1)?, &mut s); // the sequence 1, 1, 1
/// assert_eq!(s, [-0.5, 2.0, 0.0]);
/// assert!(s[2].is_sign_positive());
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn additive_descramble_soft(lfsr: &mut Lfsr, soft: &mut [f32]) {
    for v in soft {
        if lfsr.next_bit() == 1 {
            *v = 0.0 - *v;
        }
    }
}
