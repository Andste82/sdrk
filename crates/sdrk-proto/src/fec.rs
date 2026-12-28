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

use core::marker::PhantomData;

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

/// The largest number of segments of a [`PatternPuncture`] profile.
pub const PATTERN_SEGMENTS_MAX: usize = 8;

/// The longest puncturing pattern, in mother bits.
pub const PATTERN_BITS_MAX: u32 = 32;

/// One segment of a puncturing profile: a pattern of `bits` mother bits (1 = sent), applied
/// `repeat` times in a row. The first mother bit of the pattern is its most significant bit, so a
/// pattern written as a bit string from left to right reads as the binary number
/// (`1100 1000 …` is `0b1100_1000…`).
///
/// ```
/// use sdrk_proto::fec::PatternSegment;
/// let s = PatternSegment::new(0b1101, 4, 3)?; // rate 2/3 of a code of rate 1/2, 3 times
/// assert_eq!((s.ones(), s.mother_len(), s.kept_len()), (3, 12, 9));
/// assert!(s.keeps(0) && s.keeps(1) && !s.keeps(2) && s.keeps(3));
/// assert!(PatternSegment::new(0b100, 2, 1).is_err()); // more bits than the pattern has
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PatternSegment {
    pattern: u32,
    bits: u32,
    repeat: u32,
}

impl PatternSegment {
    /// The segment of the `bits` (1 to 32) low bits of `pattern`, applied `repeat` (at least 1)
    /// times.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `bits` is not 1 to 32, `pattern` has a bit at or above
    /// `bits`, or `repeat` is 0.
    pub const fn new(pattern: u32, bits: u32, repeat: u32) -> Result<Self> {
        if bits == 0 || bits > PATTERN_BITS_MAX {
            return Err(Error::InvalidArgument("puncture pattern: 1 to 32 bits"));
        }
        if bits < 32 && (pattern >> bits) != 0 {
            return Err(Error::InvalidArgument(
                "puncture pattern: a bit at or above its length",
            ));
        }
        if repeat == 0 {
            return Err(Error::InvalidArgument(
                "puncture pattern: repeat at least 1",
            ));
        }
        Ok(Self {
            pattern,
            bits,
            repeat,
        })
    }

    /// The pattern (its `bits` low bits, the first mother bit the most significant).
    pub const fn pattern(&self) -> u32 {
        self.pattern
    }

    /// The length of the pattern in mother bits.
    pub const fn bits(&self) -> u32 {
        self.bits
    }

    /// How often the pattern is applied in a row.
    pub const fn repeat(&self) -> u32 {
        self.repeat
    }

    /// The sent bits of one application of the pattern.
    pub const fn ones(&self) -> u32 {
        self.pattern.count_ones()
    }

    /// Whether mother bit `i` (0 first) of the pattern is sent.
    pub const fn keeps(&self, i: u32) -> bool {
        i < self.bits && (self.pattern >> (self.bits - 1 - i)) & 1 == 1
    }

    /// The mother bits of the segment, `bits · repeat`.
    pub const fn mother_len(&self) -> usize {
        self.bits as usize * self.repeat as usize
    }

    /// The sent bits of the segment, `ones · repeat`.
    pub const fn kept_len(&self) -> usize {
        self.ones() as usize * self.repeat as usize
    }
}

/// Puncturing by patterns: a profile of up to [`PATTERN_SEGMENTS_MAX`] [`PatternSegment`]s over
/// the outputs of a mother code of rate `1/outputs`, followed by `pad` padding bits on the coded
/// side.
///
/// A block of [`mother_len`](Self::mother_len) mother bits becomes
/// [`coded_len`](Self::coded_len) coded bits: the sent bits of every segment in order, then `pad`
/// bits `T::default()` (EN 300 401 clause 11.3.1 fills a sub-channel with them); the receiver
/// skips the padding and puts an erasure `T::default()` (0) at every punctured position.
/// Applied to a stream, the profile repeats block after block; a profile of one segment is the
/// periodic puncturing of a stream (EN 300 744 clause 4.3.3). [`PatternCursor`] runs a profile
/// over a stream in pieces.
///
/// ```
/// use sdrk_proto::fec::{PatternPuncture, PatternSegment};
/// // Rate 3/4 of a code of rate 1/2: X 101, Y 110 is X1 Y1 X2 Y2 X3 Y3 -> 1 1 0 1 1 0.
/// let p = PatternPuncture::new(2, &[PatternSegment::new(0b110110, 6, 2)?], 0)?;
/// assert_eq!((p.mother_len(), p.coded_len()), (12, 8));
/// let mut coded = [0u8; 8];
/// p.puncture(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], &mut coded)?;
/// assert_eq!(coded, [1, 2, 4, 5, 7, 8, 10, 11]);
/// let mut mother = [9u8; 12];
/// p.depuncture(&coded, &mut mother)?;
/// assert_eq!(mother, [1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0]);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PatternPuncture {
    outputs: usize,
    segments: [PatternSegment; PATTERN_SEGMENTS_MAX],
    count: usize,
    pad: usize,
}

/// The filler of an unused segment slot.
const NO_SEGMENT: PatternSegment = PatternSegment {
    pattern: 0,
    bits: 1,
    repeat: 1,
};

impl PatternPuncture {
    /// The profile of `segments` (1 to 8) over a mother code with `outputs` (1 to 8) outputs per
    /// input bit, with `pad` padding bits after the sent bits of a block.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `outputs` is not 1 to 8, there are no or more than 8
    /// segments, the length of a pattern is not a multiple of `outputs`, or no bit is sent.
    ///
    /// ```
    /// use sdrk_proto::fec::{PatternPuncture, PatternSegment};
    /// let s = PatternSegment::new(0b111, 3, 1)?;
    /// assert!(PatternPuncture::new(4, &[s], 0).is_err()); // 3 bits are no whole step of 4
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub fn new(outputs: usize, segments: &[PatternSegment], pad: usize) -> Result<Self> {
        if !(1..=8).contains(&outputs) {
            return Err(Error::InvalidArgument("puncture: 1 to 8 outputs"));
        }
        if segments.is_empty() || segments.len() > PATTERN_SEGMENTS_MAX {
            return Err(Error::InvalidArgument("puncture: 1 to 8 segments"));
        }
        if segments
            .iter()
            .any(|s| !(s.bits as usize).is_multiple_of(outputs))
        {
            return Err(Error::InvalidArgument(
                "puncture: a pattern length is no multiple of the outputs",
            ));
        }
        if segments.iter().all(|s| s.pattern == 0) {
            return Err(Error::InvalidArgument("puncture: no bit is sent"));
        }
        let mut all = [NO_SEGMENT; PATTERN_SEGMENTS_MAX];
        for (d, s) in all.iter_mut().zip(segments) {
            *d = *s;
        }
        Ok(Self {
            outputs,
            segments: all,
            count: segments.len(),
            pad,
        })
    }

    /// The outputs per input bit of the mother code.
    pub fn outputs(&self) -> usize {
        self.outputs
    }

    /// The segments in order.
    pub fn segments(&self) -> &[PatternSegment] {
        self.segments.get(..self.count).unwrap_or(&[])
    }

    /// The padding bits after the sent bits of a block.
    pub fn pad(&self) -> usize {
        self.pad
    }

    /// The mother bits of a block, the sum of the segments.
    pub fn mother_len(&self) -> usize {
        self.segments()
            .iter()
            .fold(0usize, |a, s| a.saturating_add(s.mother_len()))
    }

    /// The sent bits of a block, without the padding.
    pub fn kept_len(&self) -> usize {
        self.segments()
            .iter()
            .fold(0usize, |a, s| a.saturating_add(s.kept_len()))
    }

    /// The coded bits of a block: the sent bits and the padding.
    pub fn coded_len(&self) -> usize {
        self.kept_len().saturating_add(self.pad)
    }

    fn check(&self, mother: usize, coded: usize) -> Result<()> {
        if mother != self.mother_len() || coded != self.coded_len() {
            return Err(Error::InvalidArgument(
                "puncture: a block holds mother_len mother and coded_len coded values",
            ));
        }
        Ok(())
    }

    /// Punctures one block: the sent mother values in order, then `pad` values
    /// `T::default()`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `mother` does not hold [`mother_len`](Self::mother_len)
    /// or `out` not [`coded_len`](Self::coded_len) values; nothing is written.
    pub fn puncture<T: Copy + Default>(&self, mother: &[T], out: &mut [T]) -> Result<()> {
        self.check(mother.len(), out.len())?;
        let mut cursor = PatternCursor::default();
        cursor.puncture(self, mother, out);
        Ok(())
    }

    /// Depunctures one block: the received values at their mother positions, `T::default()`
    /// (0, the erasure) at every punctured position; the padding is skipped.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `coded` does not hold [`coded_len`](Self::coded_len)
    /// or `mother` not [`mother_len`](Self::mother_len) values; nothing is written.
    pub fn depuncture<T: Copy + Default>(&self, coded: &[T], mother: &mut [T]) -> Result<()> {
        self.check(mother.len(), coded.len())?;
        let mut cursor = PatternCursor::default();
        cursor.depuncture(self, coded, mother);
        Ok(())
    }
}

/// The position of a stream in a [`PatternPuncture`] profile: segment, application, bit of the
/// pattern, or the padding. It starts at a block start; the profile repeats block after block.
///
/// A call consumes and produces as much as it can; it writes the erasures (receive) or padding
/// (send) of the current block without waiting for input, but it starts a new block only with a
/// value of input at hand, so that a call that ends at a block end ends
/// [`at_block_start`](Self::at_block_start) and the next block may take another profile. The
/// output does not depend on how the stream is cut.
///
/// ```
/// use sdrk_proto::fec::{PatternCursor, PatternPuncture, PatternSegment};
/// let p = PatternPuncture::new(2, &[PatternSegment::new(0b1101, 4, 1)?], 0)?;
/// let mut c = PatternCursor::default();
/// let mut out = [9i8; 8];
/// let (consumed, produced) = c.depuncture(&p, &[1, 2, 3, 4, 5], &mut out);
/// assert_eq!((consumed, produced), (5, 7));
/// assert_eq!(out[..7], [1, 2, 0, 3, 4, 5, 0]);
/// assert!(!c.at_block_start()); // the last 1 of the second block needs input
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PatternCursor {
    segment: usize,
    application: u32,
    bit: u32,
    /// Padding values done of the current block; meaningful once `segment` is past the last.
    padded: usize,
}

impl PatternCursor {
    /// Whether the position is the start of a block.
    pub fn at_block_start(&self) -> bool {
        self.segment == 0 && self.application == 0 && self.bit == 0 && self.padded == 0
    }

    /// Whether the position is past the last value of the block of `profile` (the padding
    /// included).
    pub fn at_block_end(&self, profile: &PatternPuncture) -> bool {
        self.segment >= profile.segments().len() && self.padded >= profile.pad()
    }

    /// Back to the start of a block.
    pub fn restart(&mut self) {
        *self = Self::default();
    }

    /// Advances past one mother bit of segment `s`.
    fn step(&mut self, s: &PatternSegment) {
        self.bit += 1;
        if self.bit == s.bits {
            self.bit = 0;
            self.application += 1;
            if self.application == s.repeat {
                self.application = 0;
                self.segment += 1;
            }
        }
    }

    /// What the next position of the stream is.
    fn next(&self, p: &PatternPuncture) -> Next {
        match p.segments().get(self.segment) {
            Some(s) => Next::Mother(s.keeps(self.bit)),
            None if self.padded < p.pad => Next::Pad,
            None => Next::Wrap,
        }
    }

    /// Advances past the position that [`Self::next`] gave.
    fn advance(&mut self, p: &PatternPuncture, next: Next) {
        match next {
            Next::Mother(_) => {
                if let Some(s) = p.segments().get(self.segment) {
                    self.step(s);
                }
            }
            Next::Pad => self.padded += 1,
            Next::Wrap => self.restart(),
        }
    }

    /// Depunctures a piece of a stream: `coded` values in, mother values out with the erasure
    /// `T::default()` at every punctured position, the padding skipped. Returns
    /// `(consumed, produced)`.
    pub fn depuncture<T: Copy + Default>(
        &mut self,
        profile: &PatternPuncture,
        coded: &[T],
        mother: &mut [T],
    ) -> (usize, usize) {
        self.depuncture_run(profile, coded, mother, true)
    }

    /// [`depuncture`](Self::depuncture) up to the end of the current block at most: a call
    /// that reaches it ends [`at_block_end`](Self::at_block_end), and [`restart`](Self::restart)
    /// begins the next block, with the same or another profile.
    ///
    /// ```
    /// use sdrk_proto::fec::{PatternCursor, PatternPuncture, PatternSegment};
    /// let p = PatternPuncture::new(2, &[PatternSegment::new(0b1101, 4, 1)?], 0)?;
    /// let mut c = PatternCursor::default();
    /// let mut out = [0i8; 8];
    /// assert_eq!(c.depuncture_block(&p, &[1, 2, 3, 4, 5], &mut out), (3, 4));
    /// assert!(c.at_block_end(&p));
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub fn depuncture_block<T: Copy + Default>(
        &mut self,
        profile: &PatternPuncture,
        coded: &[T],
        mother: &mut [T],
    ) -> (usize, usize) {
        self.depuncture_run(profile, coded, mother, false)
    }

    fn depuncture_run<T: Copy + Default>(
        &mut self,
        profile: &PatternPuncture,
        coded: &[T],
        mother: &mut [T],
        wrap: bool,
    ) -> (usize, usize) {
        let (mut taken, mut given) = (0usize, 0usize);
        loop {
            let next = self.next(profile);
            match next {
                Next::Mother(sent) => {
                    let Some(slot) = mother.get_mut(given) else {
                        break;
                    };
                    if sent {
                        let Some(&v) = coded.get(taken) else { break };
                        *slot = v;
                        taken += 1;
                    } else {
                        *slot = T::default();
                    }
                    given += 1;
                }
                Next::Pad => {
                    if taken == coded.len() {
                        break;
                    }
                    taken += 1;
                }
                Next::Wrap => {
                    if !wrap || taken == coded.len() {
                        break;
                    }
                }
            }
            self.advance(profile, next);
        }
        (taken, given)
    }

    /// Punctures a piece of a stream: mother values in, the sent values and the padding
    /// `T::default()` out. Returns `(consumed, produced)`.
    pub fn puncture<T: Copy + Default>(
        &mut self,
        profile: &PatternPuncture,
        mother: &[T],
        coded: &mut [T],
    ) -> (usize, usize) {
        self.puncture_run(profile, mother, coded, true)
    }

    /// [`puncture`](Self::puncture) up to the end of the current block at most (see
    /// [`depuncture_block`](Self::depuncture_block)).
    pub fn puncture_block<T: Copy + Default>(
        &mut self,
        profile: &PatternPuncture,
        mother: &[T],
        coded: &mut [T],
    ) -> (usize, usize) {
        self.puncture_run(profile, mother, coded, false)
    }

    fn puncture_run<T: Copy + Default>(
        &mut self,
        profile: &PatternPuncture,
        mother: &[T],
        coded: &mut [T],
        wrap: bool,
    ) -> (usize, usize) {
        let (mut taken, mut given) = (0usize, 0usize);
        loop {
            let next = self.next(profile);
            match next {
                Next::Mother(sent) => {
                    let Some(&v) = mother.get(taken) else { break };
                    if sent {
                        let Some(slot) = coded.get_mut(given) else {
                            break;
                        };
                        *slot = v;
                        given += 1;
                    }
                    taken += 1;
                }
                Next::Pad => {
                    let Some(slot) = coded.get_mut(given) else {
                        break;
                    };
                    *slot = T::default();
                    given += 1;
                }
                Next::Wrap => {
                    if !wrap || taken == mother.len() {
                        break;
                    }
                }
            }
            self.advance(profile, next);
        }
        (taken, given)
    }
}

/// The next position of a [`PatternCursor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Next {
    /// A mother position, sent or punctured.
    Mother(bool),
    /// A padding position.
    Pad,
    /// The end of the block.
    Wrap,
}

/// The largest number of branches of [`DelayLines`].
pub const DELAY_BRANCHES_MAX: usize = 64;

/// The delays `D[0] … D[B − 1]` of the `B` branches of a [`DelayLineInterleaver`], in rows.
///
/// ```
/// use sdrk_proto::fec::DelayLines;
/// let d = DelayLines::bit_reverse(16)?;
/// assert_eq!(&d.delays()[..4], &[0, 8, 4, 12]);
/// assert_eq!((d.max(), d.sum()), (15, 120));
/// assert_eq!(DelayLines::linear(12, 17)?.delays()[11], 187);
/// assert_eq!(&d.inverse().delays()[..4], &[15, 7, 11, 3]);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DelayLines {
    delays: [u32; DELAY_BRANCHES_MAX],
    branches: usize,
}

impl DelayLines {
    /// The branches with the delays `delays` (1 to 64 branches).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when there are no or more than 64 delays.
    pub fn new(delays: &[u32]) -> Result<Self> {
        if delays.is_empty() || delays.len() > DELAY_BRANCHES_MAX {
            return Err(Error::InvalidArgument("delay lines: 1 to 64 branches"));
        }
        let mut d = [0u32; DELAY_BRANCHES_MAX];
        for (a, &b) in d.iter_mut().zip(delays) {
            *a = b;
        }
        Ok(Self {
            delays: d,
            branches: delays.len(),
        })
    }

    /// `D[b] = b · m` (the convolutional interleaver of Forney).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `branches` is not 1 to 64 or a delay exceeds `u32`.
    pub fn linear(branches: usize, m: u32) -> Result<Self> {
        if !(1..=DELAY_BRANCHES_MAX).contains(&branches) {
            return Err(Error::InvalidArgument("delay lines: 1 to 64 branches"));
        }
        let mut d = [0u32; DELAY_BRANCHES_MAX];
        for (b, a) in d.iter_mut().enumerate().take(branches) {
            *a = (b as u32)
                .checked_mul(m)
                .ok_or(Error::InvalidArgument("delay lines: delay beyond u32"))?;
        }
        Ok(Self {
            delays: d,
            branches,
        })
    }

    /// `D[b]` = `b` with its `log2 B` bits reversed.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `branches` is not a power of two from 1 to 64.
    pub fn bit_reverse(branches: usize) -> Result<Self> {
        if !(1..=DELAY_BRANCHES_MAX).contains(&branches) || !branches.is_power_of_two() {
            return Err(Error::InvalidArgument(
                "delay lines: bit_reverse needs a power of two of branches up to 64",
            ));
        }
        let width = branches.trailing_zeros();
        let mut d = [0u32; DELAY_BRANCHES_MAX];
        for (b, a) in d.iter_mut().enumerate().take(branches) {
            *a = if width == 0 {
                0
            } else {
                (b as u32).reverse_bits() >> (32 - width)
            };
        }
        Ok(Self {
            delays: d,
            branches,
        })
    }

    /// The number of branches `B`.
    pub fn branches(&self) -> usize {
        self.branches
    }

    /// The delays `D[0] … D[B − 1]`.
    pub fn delays(&self) -> &[u32] {
        self.delays.get(..self.branches).unwrap_or(&[])
    }

    /// `max D`.
    pub fn max(&self) -> u32 {
        self.delays().iter().copied().max().unwrap_or(0)
    }

    /// `Σ D[b]`.
    pub fn sum(&self) -> u64 {
        self.delays().iter().map(|&d| u64::from(d)).sum()
    }

    /// The delays of the inverse, `max D − D[b]`: every element leaves both after `max D` rows.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let m = self.max();
        let mut d = *self;
        for a in d.delays.iter_mut().take(self.branches) {
            *a = m - *a;
        }
        d
    }
}

/// The delay-line (convolutional) interleaver: the stream is cut into rows of `B` elements of
/// `group` values; element `b` of a row goes through branch `b` and leaves `D[b] · unit` rows
/// later, at its position in that row (EN 300 401 clause 12 with `B` = 16 and the delays
/// [`DelayLines::bit_reverse`]; EN 300 744 clause 4.3.2 with `B` = 12, [`DelayLines::linear`]
/// 17 and bytes). The deinterleaver is the same with [`DelayLines::inverse`]. Branch `b` is a
/// FIFO of `D[b] · unit` elements in caller storage of [`storage_len`](Self::storage_len) values,
/// which starts with `T::default()` (0, the erasure); [`filled`](Self::filled) tells when every
/// line has been filled since the start, after `max D · unit` rows. The output does not depend on
/// how the stream is cut.
///
/// ```
/// use sdrk_proto::fec::{DelayLineInterleaver, DelayLines};
/// let lines = DelayLines::linear(2, 1)?; // branch 1 delays by one row
/// let mut il = DelayLineInterleaver::new([0u8; 1], lines, 1, 1)?;
/// let mut out = [0u8; 6];
/// il.process(&[1, 2, 3, 4, 5, 6], &mut out);
/// assert_eq!(out, [1, 0, 3, 2, 5, 4]);
/// let mut de = DelayLineInterleaver::new([0u8; 1], lines.inverse(), 1, 1)?;
/// let mut back = [0u8; 6];
/// de.process(&out, &mut back);
/// assert_eq!(back, [0, 0, 1, 2, 3, 4]); // delayed by max D · unit = 1 row
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct DelayLineInterleaver<T, S> {
    storage: S,
    _values: PhantomData<fn() -> T>,
    lines: DelayLines,
    unit: usize,
    group: usize,
    /// The start of the FIFO of every branch in the storage, in values.
    start: [usize; DELAY_BRANCHES_MAX],
    /// The next element of every FIFO.
    head: [usize; DELAY_BRANCHES_MAX],
    /// The branch of the next value and its position in its element.
    branch: usize,
    within: usize,
    /// Whole rows since the start, up to `max D · unit`.
    rows: u64,
}

impl<T, S> DelayLineInterleaver<T, S> {
    /// The values of storage for `lines`, `unit` and `group`: `unit · Σ D[b] · group`.
    ///
    /// ```
    /// use sdrk_proto::fec::{DelayLineInterleaver, DelayLines};
    /// // The largest DAB sub-channel: 55 296 bits per logical frame, unit 3456 rows.
    /// let n = DelayLineInterleaver::<f32, ()>::storage_len(&DelayLines::bit_reverse(16)?, 3456, 1);
    /// assert_eq!(n, Some(414_720));
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub fn storage_len(lines: &DelayLines, unit: usize, group: usize) -> Option<usize> {
        usize::try_from(lines.sum())
            .ok()?
            .checked_mul(unit)?
            .checked_mul(group)
    }
}

impl<T: Copy + Default, S: AsRef<[T]> + AsMut<[T]>> DelayLineInterleaver<T, S> {
    /// The interleaver of `lines` with `unit` (at least 1) rows per delay step and elements of
    /// `group` (at least 1) values, its lines in `storage` (at least
    /// [`storage_len`](Self::storage_len) values; only those are used).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `unit` or `group` is 0, [`Error::BufferTooSmall`] when the
    /// storage is too short.
    pub fn new(storage: S, lines: DelayLines, unit: usize, group: usize) -> Result<Self> {
        let mut il = Self {
            storage,
            _values: PhantomData,
            lines,
            unit: 1,
            group: group.max(1),
            start: [0; DELAY_BRANCHES_MAX],
            head: [0; DELAY_BRANCHES_MAX],
            branch: 0,
            within: 0,
            rows: 0,
        };
        if group == 0 {
            return Err(Error::InvalidArgument("delay lines: group at least 1"));
        }
        il.set_unit(unit)?;
        Ok(il)
    }

    /// The delays.
    pub fn lines(&self) -> &DelayLines {
        &self.lines
    }

    /// The rows per delay step.
    pub fn unit(&self) -> usize {
        self.unit
    }

    /// The values per element.
    pub fn group(&self) -> usize {
        self.group
    }

    /// Takes another `unit` and restarts: the lines are erased and the fill begins again.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `unit` is 0, [`Error::BufferTooSmall`] when the storage
    /// is too short for it; nothing changes.
    pub fn set_unit(&mut self, unit: usize) -> Result<()> {
        if unit == 0 {
            return Err(Error::InvalidArgument("delay lines: unit at least 1"));
        }
        let needed = Self::storage_len(&self.lines, unit, self.group)
            .ok_or(Error::InvalidArgument("delay lines: storage beyond usize"))?;
        let got = self.storage.as_ref().len();
        if needed > got {
            return Err(Error::BufferTooSmall { needed, got });
        }
        self.unit = unit;
        let mut at = 0usize;
        for (s, &d) in self.start.iter_mut().zip(self.lines.delays()) {
            *s = at;
            at += d as usize * unit * self.group;
        }
        self.reset();
        Ok(())
    }

    /// Erases the lines and restarts the fill (a service change).
    pub fn reset(&mut self) {
        let len = Self::storage_len(&self.lines, self.unit, self.group).unwrap_or(0);
        if let Some(s) = self.storage.as_mut().get_mut(..len) {
            s.fill(T::default());
        }
        self.head = [0; DELAY_BRANCHES_MAX];
        self.branch = 0;
        self.within = 0;
        self.rows = 0;
    }

    /// Whether every line has been filled since the start: `max D · unit` whole rows passed.
    pub fn filled(&self) -> bool {
        self.rows >= u64::from(self.lines.max()) * self.unit as u64
    }

    /// Interleaves `min(input.len(), out.len())` values and returns their number.
    pub fn process(&mut self, input: &[T], out: &mut [T]) -> usize {
        let n = input.len().min(out.len());
        let group = self.group;
        let branches = self.lines.branches();
        let full = u64::from(self.lines.max()) * self.unit as u64;
        let store = self.storage.as_mut();
        let mut k = 0usize;
        while k < n {
            let b = self.branch;
            // The values of the element in progress that are at hand.
            let take = (group - self.within).min(n - k);
            let len = self.lines.delays.get(b).copied().unwrap_or(0) as usize * self.unit;
            let (src, dst) = (input.get(k..k + take), out.get_mut(k..k + take));
            if let (Some(src), Some(dst)) = (src, dst) {
                if len == 0 {
                    dst.copy_from_slice(src);
                } else {
                    let head = self.head.get(b).copied().unwrap_or(0);
                    let at = self.start.get(b).copied().unwrap_or(0) + head * group + self.within;
                    if let Some(cell) = store.get_mut(at..at + take) {
                        for ((c, d), &s) in cell.iter_mut().zip(dst.iter_mut()).zip(src) {
                            *d = *c;
                            *c = s;
                        }
                    }
                }
            }
            k += take;
            self.within += take;
            if self.within == group {
                self.within = 0;
                if len != 0
                    && let Some(h) = self.head.get_mut(b)
                {
                    *h += 1;
                    if *h == len {
                        *h = 0;
                    }
                }
                self.branch += 1;
                if self.branch == branches {
                    self.branch = 0;
                    if self.rows < full {
                        self.rows += 1;
                    }
                }
            }
        }
        n
    }
}

/// The row-column block interleaver of `rows · cols` values: written row by row, read column by
/// column, `out[c · rows + r] = input[r · cols + c]`.
///
/// ```
/// use sdrk_proto::fec::RowColumnInterleaver;
/// let il = RowColumnInterleaver::new(2, 3)?;
/// let mut out = [0u8; 6];
/// il.interleave(&[1, 2, 3, 4, 5, 6], &mut out)?;
/// assert_eq!(out, [1, 4, 2, 5, 3, 6]);
/// let mut back = [0u8; 6];
/// il.deinterleave(&out, &mut back)?;
/// assert_eq!(back, [1, 2, 3, 4, 5, 6]);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowColumnInterleaver {
    rows: usize,
    cols: usize,
}

impl RowColumnInterleaver {
    /// The interleaver of `rows` rows and `cols` columns (both at least 1).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `rows` or `cols` is 0 or the product overflows.
    pub fn new(rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols).is_none() {
            return Err(Error::InvalidArgument(
                "row_column: rows and cols at least 1",
            ));
        }
        Ok(Self { rows, cols })
    }

    /// The rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The block length `rows · cols`.
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always false: a block holds at least one value.
    pub fn is_empty(&self) -> bool {
        false
    }

    fn check<T>(&self, input: &[T], out: &[T]) -> Result<()> {
        if input.len() != self.len() || out.len() != self.len() {
            return Err(Error::InvalidArgument(
                "row_column: input and output must hold rows * cols values",
            ));
        }
        Ok(())
    }

    /// `out[c · rows + r] = input[r · cols + c]`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `input` or `out` does not hold `rows · cols` values.
    pub fn interleave<T: Copy>(&self, input: &[T], out: &mut [T]) -> Result<()> {
        self.check(input, out)?;
        for (r, row) in input.chunks_exact(self.cols).enumerate() {
            for (c, &x) in row.iter().enumerate() {
                if let Some(o) = out.get_mut(c * self.rows + r) {
                    *o = x;
                }
            }
        }
        Ok(())
    }

    /// The inverse: `out[r · cols + c] = input[c · rows + r]`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `input` or `out` does not hold `rows · cols` values.
    pub fn deinterleave<T: Copy>(&self, input: &[T], out: &mut [T]) -> Result<()> {
        self.check(input, out)?;
        for (r, row) in out.chunks_exact_mut(self.cols).enumerate() {
            for (c, o) in row.iter_mut().enumerate() {
                if let Some(&x) = input.get(c * self.rows + r) {
                    *o = x;
                }
            }
        }
        Ok(())
    }
}

/// The block interleaver of a permutation table `P` of `K` entries: `out[i] = input[P[i]]`.
///
/// ```
/// use sdrk_proto::fec::TableInterleaver;
/// let il = TableInterleaver::new([2u32, 0, 1])?;
/// let mut out = [0u8; 3];
/// il.interleave(&[10, 11, 12], &mut out)?;
/// assert_eq!(out, [12, 10, 11]);
/// let mut back = [0u8; 3];
/// il.deinterleave(&out, &mut back)?;
/// assert_eq!(back, [10, 11, 12]);
/// assert!(TableInterleaver::new([0u32, 0, 1]).is_err());
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct TableInterleaver<S> {
    table: S,
}

impl<S: AsRef<[u32]> + AsMut<[u32]>> TableInterleaver<S> {
    /// The interleaver of the table in `table` (at least 1 and below `2^31` entries).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the table is empty, too long or no permutation of
    /// `0 … K − 1`; the table is left as it was.
    pub fn new(mut table: S) -> Result<Self> {
        const MARK: u32 = 1 << 31;
        let t = table.as_mut();
        let k = t.len();
        if k == 0 || k > MARK as usize {
            return Err(Error::InvalidArgument("table: 1 to 2^31 entries"));
        }
        // Every entry marks the entry it names in bit 31 (the high bit is free as K <= 2^31).
        let mut ok = t.iter().all(|&v| (v as usize) < k);
        if ok {
            for i in 0..k {
                let v = t.get(i).map_or(0, |&v| v & !MARK) as usize;
                match t.get_mut(v) {
                    Some(e) if *e & MARK == 0 => *e |= MARK,
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            for e in t.iter_mut() {
                *e &= !MARK;
            }
        }
        if !ok {
            return Err(Error::InvalidArgument(
                "table: no permutation of 0 to K - 1",
            ));
        }
        Ok(Self { table })
    }
}

impl<S: AsRef<[u32]>> TableInterleaver<S> {
    /// The table `P`.
    pub fn table(&self) -> &[u32] {
        self.table.as_ref()
    }

    /// The block length `K`.
    pub fn len(&self) -> usize {
        self.table.as_ref().len()
    }

    /// Always false: a table holds at least one entry.
    pub fn is_empty(&self) -> bool {
        false
    }

    fn check<T>(&self, input: &[T], out: &[T]) -> Result<()> {
        if input.len() != self.len() || out.len() != self.len() {
            return Err(Error::InvalidArgument(
                "table: input and output must hold K values",
            ));
        }
        Ok(())
    }

    /// `out[i] = input[P[i]]`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `input` or `out` does not hold `K` values.
    pub fn interleave<T: Copy>(&self, input: &[T], out: &mut [T]) -> Result<()> {
        self.check(input, out)?;
        for (o, &p) in out.iter_mut().zip(self.table.as_ref()) {
            if let Some(&x) = input.get(p as usize) {
                *o = x;
            }
        }
        Ok(())
    }

    /// The inverse: `out[P[i]] = input[i]`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `input` or `out` does not hold `K` values.
    pub fn deinterleave<T: Copy>(&self, input: &[T], out: &mut [T]) -> Result<()> {
        self.check(input, out)?;
        for (&x, &p) in input.iter().zip(self.table.as_ref()) {
            if let Some(o) = out.get_mut(p as usize) {
                *o = x;
            }
        }
        Ok(())
    }
}
