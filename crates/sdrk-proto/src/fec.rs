//! Bit helpers of forward error correction: the multiplicative block interleaver and the
//! puncturing of a mother code by an index rule (EN 300 392-2 V3.8.1, clauses 8.2.4.1 and
//! 8.2.3.1.2 to 8.2.3.1.6). Both work on any `T: Copy` (bits, soft bits, bytes) and keep no
//! table.
//!
//! ```
//! use sdrk_proto::fec::{IndexPuncture, MultiplicativeInterleaver};
//! let il = MultiplicativeInterleaver::new(5, 2)?;
//! let mut out = [0u8; 5];
//! il.interleave(&[1, 2, 3, 4, 5], &mut out)?;
//! assert_eq!(out, [5, 3, 1, 4, 2]);
//! // TETRA rate 2/3: keep the mother bits 1, 2 and 5 of every group of 8.
//! let p = IndexPuncture::new(&[1, 2, 5], 8, None)?;
//! let mut kept = [0u8; 6];
//! p.puncture(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], &mut kept)?;
//! assert_eq!(kept, [1, 2, 5, 9, 10, 13]);
//! # Ok::<(), sdrk_proto::Error>(())
//! ```

use crate::error::{Error, Result};

/// `gcd(a, b)`.
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The multiplicative block interleaver of `K` values with the multiplier `a`:
/// `b4(k') = b3(i)` with `k' = 1 + ((a · i) mod K)`, `i = 1 … K` (clause 8.2.4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MultiplicativeInterleaver {
    k: usize,
    a: usize,
}

impl MultiplicativeInterleaver {
    /// The interleaver of `k` values (`K ≥ 1`) with the multiplier `a`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `k` is 0 or `gcd(a, K) ≠ 1` (the rule is then no
    /// permutation).
    ///
    /// ```
    /// use sdrk_proto::fec::MultiplicativeInterleaver;
    /// assert!(MultiplicativeInterleaver::new(120, 11).is_ok());
    /// assert!(MultiplicativeInterleaver::new(120, 12).is_err());
    /// ```
    pub fn new(k: usize, a: usize) -> Result<Self> {
        if k == 0 || gcd(a % k, k) != 1 {
            return Err(Error::InvalidArgument(
                "interleaver: K must be at least 1 and gcd(a, K) = 1",
            ));
        }
        Ok(Self { k, a })
    }

    /// The block length `K`.
    pub fn k(&self) -> usize {
        self.k
    }

    /// The multiplier `a`.
    pub fn a(&self) -> usize {
        self.a
    }

    /// The positions `k' − 1` of the inputs `i = 1 … K` in order.
    fn positions(&self) -> impl Iterator<Item = usize> {
        let (k, step) = (self.k, self.a % self.k);
        let mut pos = 0usize;
        (0..k).map(move |_| {
            pos += step;
            if pos >= k {
                pos -= k;
            }
            pos
        })
    }

    fn check<T>(&self, input: &[T], out: &[T]) -> Result<()> {
        if input.len() != self.k || out.len() != self.k {
            return Err(Error::InvalidArgument(
                "interleaver: input and output must hold K values",
            ));
        }
        Ok(())
    }

    /// `out[k' − 1] = input[i − 1]`, `k' = 1 + ((a · i) mod K)`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `input` or `out` does not hold `K` values.
    pub fn interleave<T: Copy>(&self, input: &[T], out: &mut [T]) -> Result<()> {
        self.check(input, out)?;
        for (&x, p) in input.iter().zip(self.positions()) {
            if let Some(o) = out.get_mut(p) {
                *o = x;
            }
        }
        Ok(())
    }

    /// The inverse: `out[i − 1] = input[k' − 1]`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `input` or `out` does not hold `K` values.
    ///
    /// ```
    /// use sdrk_proto::fec::MultiplicativeInterleaver;
    /// let il = MultiplicativeInterleaver::new(5, 2)?;
    /// let mut back = [0u8; 5];
    /// il.deinterleave(&[5, 3, 1, 4, 2], &mut back)?;
    /// assert_eq!(back, [1, 2, 3, 4, 5]);
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub fn deinterleave<T: Copy>(&self, input: &[T], out: &mut [T]) -> Result<()> {
        self.check(input, out)?;
        for (o, p) in out.iter_mut().zip(self.positions()) {
            if let Some(&x) = input.get(p) {
                *o = x;
            }
        }
        Ok(())
    }
}

/// The largest number of puncturing coefficients `t`.
pub const PUNCTURE_COEFFICIENTS_MAX: usize = 16;

/// Puncturing of a mother code by an index rule: `b3(j) = V(k)` with
/// `k = group · ((i − 1) div t) + P(i − t · ((i − 1) div t))` and `i = j`, or
/// `i = j + (j − 1) div extra_every` (clauses 8.2.3.1.2 to 8.2.3.1.6; TETRA rate 2/3: `t = 3`,
/// `P = (1, 2, 5)`, group 8; rate 292/432: the same with `extra_every = 65`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IndexPuncture {
    t: usize,
    coefficients: [u16; PUNCTURE_COEFFICIENTS_MAX],
    group: usize,
    extra_every: Option<usize>,
}

impl IndexPuncture {
    /// The rule with the coefficients `P(1) … P(t)`, the group length and the optional
    /// `extra_every` of `i = j + (j − 1) div extra_every`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `t` is not 1 to 16, the coefficients are not strictly
    /// increasing within `1 … group`, or `extra_every` is 0.
    ///
    /// ```
    /// use sdrk_proto::fec::IndexPuncture;
    /// assert!(IndexPuncture::new(&[1, 2, 3, 5, 6, 7], 8, Some(35)).is_ok());
    /// assert!(IndexPuncture::new(&[1, 9], 8, None).is_err());
    /// assert!(IndexPuncture::new(&[2, 1], 8, None).is_err());
    /// ```
    pub fn new(coefficients: &[u16], group: usize, extra_every: Option<usize>) -> Result<Self> {
        let t = coefficients.len();
        if !(1..=PUNCTURE_COEFFICIENTS_MAX).contains(&t) {
            return Err(Error::InvalidArgument("puncture: 1 to 16 coefficients"));
        }
        let increasing = coefficients.windows(2).all(|w| w.first() < w.get(1));
        let in_group = coefficients
            .iter()
            .all(|&p| p >= 1 && usize::from(p) <= group);
        if !increasing || !in_group {
            return Err(Error::InvalidArgument(
                "puncture: coefficients strictly increasing within 1 to group",
            ));
        }
        if extra_every == Some(0) {
            return Err(Error::InvalidArgument(
                "puncture: extra_every must be at least 1",
            ));
        }
        let mut c = [0u16; PUNCTURE_COEFFICIENTS_MAX];
        for (d, &s) in c.iter_mut().zip(coefficients) {
            *d = s;
        }
        Ok(Self {
            t,
            coefficients: c,
            group,
            extra_every,
        })
    }

    /// The number of coefficients `t`.
    pub fn t(&self) -> usize {
        self.t
    }

    /// The coefficients `P(1) … P(t)`.
    pub fn coefficients(&self) -> &[u16] {
        self.coefficients.get(..self.t).unwrap_or(&[])
    }

    /// The group length.
    pub fn group(&self) -> usize {
        self.group
    }

    /// The `extra_every` of `i = j + (j − 1) div extra_every`, `None` for `i = j`.
    pub fn extra_every(&self) -> Option<usize> {
        self.extra_every
    }

    /// The mother position `k − 1` of the kept value `j − 1` (both counted from 0).
    ///
    /// ```
    /// use sdrk_proto::fec::IndexPuncture;
    /// let p = IndexPuncture::new(&[1, 2, 5], 8, Some(65))?;
    /// assert_eq!(p.mother_index(0), 0);
    /// assert_eq!(p.mother_index(64), 8 * 21 + 1); // j = 65: i = 65, the second of group 22
    /// assert_eq!(p.mother_index(65), 8 * 22); // j = 66: i = 67, one index skipped
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub fn mother_index(&self, j: usize) -> usize {
        let i = match self.extra_every {
            Some(e) => j.saturating_add(j / e),
            None => j,
        };
        let base = i / self.t;
        let p = self
            .coefficients
            .get(i % self.t)
            .copied()
            .map_or(1, usize::from);
        self.group.saturating_mul(base).saturating_add(p - 1)
    }

    /// Checks that `kept` values have their mother positions within `mother` values.
    fn check(&self, kept: usize, mother: usize) -> Result<()> {
        if let Some(last) = kept.checked_sub(1) {
            let needed = self.mother_index(last).saturating_add(1);
            if needed > mother {
                return Err(Error::BufferTooSmall {
                    needed,
                    got: mother,
                });
            }
        }
        Ok(())
    }

    /// The kept mother values: `out[j − 1] = mother[k − 1]` for every `j` of `out`.
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`] when `mother` ends before the position of the last kept value;
    /// nothing is written.
    pub fn puncture<T: Copy>(&self, mother: &[T], out: &mut [T]) -> Result<()> {
        self.check(out.len(), mother.len())?;
        for (j, o) in out.iter_mut().enumerate() {
            if let Some(&v) = mother.get(self.mother_index(j)) {
                *o = v;
            }
        }
        Ok(())
    }

    /// The received values at their mother positions and `T::default()` (0, the erasure)
    /// everywhere else of `mother`.
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`] when `mother` ends before the position of the last received
    /// value; nothing is written.
    ///
    /// ```
    /// use sdrk_proto::fec::IndexPuncture;
    /// let p = IndexPuncture::new(&[1, 2, 5], 8, None)?;
    /// let mut mother = [9i8; 8];
    /// p.depuncture(&[3, -4, 5], &mut mother)?;
    /// assert_eq!(mother, [3, -4, 0, 0, 5, 0, 0, 0]);
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub fn depuncture<T: Copy + Default>(&self, received: &[T], mother: &mut [T]) -> Result<()> {
        self.check(received.len(), mother.len())?;
        mother.fill(T::default());
        for (j, &v) in received.iter().enumerate() {
            if let Some(m) = mother.get_mut(self.mother_index(j)) {
                *m = v;
            }
        }
        Ok(())
    }
}
