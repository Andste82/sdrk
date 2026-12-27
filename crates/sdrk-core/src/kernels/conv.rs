//! Convolutional codes: the code [`ConvCode`], the encoder [`ConvolutionalEncode`] and the
//! soft-decision Viterbi decoder [`Viterbi`] with zero start and zero tail.
//!
//! **Convention.** A code has the constraint length `k` (3 to 9) and `n` generators (2 to 4).
//! Bit `j` of a generator is the coefficient of `D^j`: bit 0 taps the current input bit, bit
//! `k − 1` the oldest. The state is the `k − 1` previous input bits; after the input `u` in the
//! state `s` the register is `r = (s << 1) | u` and the next state `r & (2^(k−1) − 1)`. Output
//! `i` is the parity of `generator_i & r`, XOR bit `i` of `inverted`, sent in the order of the
//! generators. The encoder starts in state 0; the caller appends `k − 1` zero tail bits.
//!
//! **Decoder.** One `i8` soft value per received code bit: positive means 1, negative 0, 0 is
//! an erasure. The branch metric of a branch with the outputs `c_1 … c_n` is
//! `Σ (2 c_i − 1) q_i`; the path metrics are `i16` with wrapping addition, compared by
//! [`metric_better`] (Hekstra's modulo comparison). The start metrics are 0 for state 0 and
//! `−B` ([`ConvCode::start_metric`]) for every other state. The predecessors of `s'` are
//! `p0 = s' >> 1` and `p1 = p0 | 2^(k−2)`; the decision bit is 1 where the path through `p1` is
//! strictly better. The decisions of a step are packed, state `s` at bit `s & 31` of word
//! `s >> 5`. The traceback starts in state 0 after the last step; the decoded bit of a step is
//! bit 0 of the state after it. The contract is `docs/kernels/viterbi.md`.
//!
//! ```
//! use sdrk_core::kernels::conv::ConvCode;
//! let code = ConvCode::TETRA;
//! assert_eq!((code.constraint_length(), code.outputs(), code.states()), (5, 4, 16));
//! // A single 1 into state 0: the outputs are the coefficients of D^0 of the generators.
//! assert_eq!(code.output_bits(1), 0b1111);
//! assert!(ConvCode::new(5, &[0b10011, 0b0110], 0).is_err());
//! ```

use crate::error::{Error, Result};

/// The smallest constraint length.
pub const CONV_K_MIN: u32 = 3;
/// The largest constraint length.
pub const CONV_K_MAX: u32 = 9;
/// The smallest number of generators (outputs per input bit).
pub const CONV_OUTPUTS_MIN: usize = 2;
/// The largest number of generators.
pub const CONV_OUTPUTS_MAX: usize = 4;
/// The largest number of states, `2^(CONV_K_MAX − 1)`.
pub const VITERBI_STATES_MAX: usize = 1 << (CONV_K_MAX - 1);
/// The largest number of decision words per step, `VITERBI_STATES_MAX / 32`.
pub const VITERBI_WORDS_MAX: usize = VITERBI_STATES_MAX / 32;

/// The `k` bits of `g` in reverse order: an octal generator written with the current input as
/// its most significant tap in the convention of [`ConvCode`].
const fn reverse(g: u16, k: u32) -> u16 {
    let mut out = 0u16;
    let mut j = 0;
    while j < k {
        out |= ((g >> j) & 1) << (k - 1 - j);
        j += 1;
    }
    out
}

/// A convolutional code of rate `1/n`: constraint length, generators and inverted outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvCode {
    k: u32,
    n: u32,
    generators: [u16; CONV_OUTPUTS_MAX],
    inverted: u8,
}

impl ConvCode {
    /// The TETRA mother code of rate 1/4, K = 5 (EN 300 392-2 V3.8.1, clause 8.2.3.1.1):
    /// `G1 = 1 + D + D^4`, `G2 = 1 + D^2 + D^3 + D^4`, `G3 = 1 + D + D^2 + D^4`,
    /// `G4 = 1 + D + D^3 + D^4`.
    pub const TETRA: Self = Self {
        k: 5,
        n: 4,
        generators: [0b10011, 0b11101, 0b10111, 0b11011],
        inverted: 0,
    };

    /// The code of rate 1/2, K = 7, generators 171 and 133 octal (DVB, IEEE 802.11; the current
    /// input bit is the most significant tap of the octal form).
    pub const K7_R2: Self = Self {
        k: 7,
        n: 2,
        generators: [reverse(0o171, 7), reverse(0o133, 7), 0, 0],
        inverted: 0,
    };

    /// The DAB mother code of rate 1/4, K = 7, generators 133, 171, 145 and 133 octal
    /// (EN 300 401, clause 11.1).
    pub const K7_R4: Self = Self {
        k: 7,
        n: 4,
        generators: [
            reverse(0o133, 7),
            reverse(0o171, 7),
            reverse(0o145, 7),
            reverse(0o133, 7),
        ],
        inverted: 0,
    };

    /// A code of constraint length `k` with the given generators (bit `j` the coefficient of
    /// `D^j`) and the mask `inverted` of the outputs sent inverted.
    ///
    /// # Errors
    /// `InvalidParameter` when `k` is not 3 to 9, the number of generators is not 2 to 4, a
    /// generator has a bit at or above `k` or lacks bit 0 or bit `k − 1`, or `inverted` has a
    /// bit at or above the number of generators.
    ///
    /// ```
    /// use sdrk_core::kernels::conv::ConvCode;
    /// let c = ConvCode::new(3, &[0b111, 0b101], 0)?;
    /// assert_eq!(c.states(), 4);
    /// assert!(ConvCode::new(10, &[0b111, 0b101], 0).is_err());
    /// assert!(ConvCode::new(3, &[0b111, 0b101], 0b100).is_err());
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn new(k: u32, generators: &[u16], inverted: u8) -> Result<Self> {
        if !(CONV_K_MIN..=CONV_K_MAX).contains(&k) {
            return Err(Error::InvalidParameter(
                "convolutional code: constraint length must be 3 to 9",
            ));
        }
        if !(CONV_OUTPUTS_MIN..=CONV_OUTPUTS_MAX).contains(&generators.len()) {
            return Err(Error::InvalidParameter(
                "convolutional code: 2 to 4 generators",
            ));
        }
        let top = 1u16 << (k - 1);
        if generators
            .iter()
            .any(|&g| g >> k != 0 || g & 1 == 0 || g & top == 0)
        {
            return Err(Error::InvalidParameter(
                "convolutional code: every generator has bits 0 and k - 1 and none above",
            ));
        }
        let n = generators.len() as u32;
        if u32::from(inverted) >> n != 0 {
            return Err(Error::InvalidParameter(
                "convolutional code: inverted has a bit beyond the outputs",
            ));
        }
        let mut g = [0u16; CONV_OUTPUTS_MAX];
        for (d, &s) in g.iter_mut().zip(generators) {
            *d = s;
        }
        Ok(Self {
            k,
            n,
            generators: g,
            inverted,
        })
    }

    /// The constraint length `k`.
    #[inline]
    pub const fn constraint_length(&self) -> u32 {
        self.k
    }

    /// The number of outputs per input bit `n` (the number of generators).
    #[inline]
    pub const fn outputs(&self) -> usize {
        self.n as usize
    }

    /// The generators, in the order of the outputs.
    #[inline]
    pub fn generators(&self) -> &[u16] {
        self.generators.get(..self.n as usize).unwrap_or(&[])
    }

    /// The mask of the outputs sent inverted.
    #[inline]
    pub const fn inverted(&self) -> u8 {
        self.inverted
    }

    /// The number of states `2^(k − 1)`.
    #[inline]
    pub const fn states(&self) -> usize {
        1 << (self.k - 1)
    }

    /// The decision words per step, `ceil(2^(k − 1) / 32)`.
    #[inline]
    pub const fn decision_words(&self) -> usize {
        self.states().div_ceil(32)
    }

    /// The outputs of the register `r = (s << 1) | u` (its low `k` bits): bit `i` is output
    /// `i`, the parity of `generator_i & r` XOR bit `i` of `inverted`.
    ///
    /// ```
    /// use sdrk_core::kernels::conv::ConvCode;
    /// // K7_R2: an impulse gives the coefficients of D^0 ... D^6 of 171 and 133 octal.
    /// let c = ConvCode::K7_R2;
    /// let taps: Vec<u32> = (0..7).map(|j| c.output_bits(1 << j)).collect();
    /// assert_eq!(taps, [3, 1, 3, 3, 0, 2, 3]);
    /// ```
    #[inline]
    pub const fn output_bits(&self, r: u32) -> u32 {
        const fn p(g: u16, r: u32) -> u32 {
            (g as u32 & r).count_ones() & 1
        }
        // The generators beyond `n` are 0 and give no output bit.
        let [g0, g1, g2, g3] = self.generators;
        (p(g0, r) | (p(g1, r) << 1) | (p(g2, r) << 2) | (p(g3, r) << 3)) ^ self.inverted as u32
    }

    /// The start metric `−B` of every state but 0, `B = 2 (k − 1) n 128 + 1` (8193 at most):
    /// the paths from those states fall behind every path from state 0 within `k − 1` steps,
    /// and the spread of the metrics stays below `2 B < 2^15`.
    #[inline]
    pub const fn start_metric(&self) -> i16 {
        -((2 * (self.k - 1) * self.n * 128 + 1) as i16)
    }
}

/// The convolutional encoder `convolutional_encode`: one byte per bit in and out.
pub trait ConvolutionalEncode {
    /// Encodes `bits` (one byte per bit; bit 0 of each byte is the bit) from state 0 into
    /// `out`: `n` output bits (0 or 1) per input bit in the order of the generators. The
    /// caller appends the `k − 1` zero tail bits.
    ///
    /// # Errors
    /// `LengthMismatch` when `out.len() != n · bits.len()`; nothing is written.
    fn convolutional_encode(&self, code: &ConvCode, bits: &[u8], out: &mut [u8]) -> Result<()>;
}

/// Checks the lengths of [`ConvolutionalEncode::convolutional_encode`]. For backend crates.
///
/// ```
/// use sdrk_core::kernels::conv::{check_encode_args, ConvCode};
/// assert!(check_encode_args(&ConvCode::TETRA, 3, 12).is_ok());
/// assert!(check_encode_args(&ConvCode::TETRA, 3, 11).is_err());
/// ```
#[inline]
pub fn check_encode_args(code: &ConvCode, bits: usize, out: usize) -> Result<()> {
    super::check_len(code.outputs().saturating_mul(bits), out)
}

/// What [`Viterbi::viterbi_zero_tail`] reports besides the decoded bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct ViterbiInfo {
    /// Metric of state 0 at the end minus the best other end metric.
    pub margin: i32,
}

/// The soft-decision Viterbi decoder `viterbi` with zero start and zero tail.
pub trait Viterbi {
    /// Decodes `out.len()` steps from `n · out.len()` soft values, zero start and zero tail.
    /// `decisions.len() >= out.len() · ceil(2^(k−1) / 32)`.
    ///
    /// `out` gets one byte (0 or 1) per step, the tail included; `decisions` the packed
    /// decision words of every step (the words after `out.len()` steps are not written).
    ///
    /// # Errors
    /// In this order, nothing written: `InvalidParameter` when `out.len() < k − 1`,
    /// `LengthMismatch` when `soft.len() != n · out.len()`, `BufferTooSmall` when `decisions`
    /// is too short. `Internal` when a bound of a SIMD level path fails, which its buffer sizes
    /// rule out; it may leave `decisions` partly written, `out` is not written.
    fn viterbi_zero_tail(
        &self,
        code: &ConvCode,
        soft: &[i8],
        decisions: &mut [u32],
        out: &mut [u8],
    ) -> Result<ViterbiInfo>;
}

/// Checks the arguments of [`Viterbi::viterbi_zero_tail`] in the order of the contract. For
/// backend crates.
///
/// ```
/// use sdrk_core::kernels::conv::{check_viterbi_args, ConvCode};
/// let c = ConvCode::K7_R2;
/// assert!(check_viterbi_args(&c, 20, 20, 10).is_ok());
/// assert!(check_viterbi_args(&c, 10, 10, 5).is_err()); // fewer steps than k - 1
/// assert!(check_viterbi_args(&c, 19, 20, 10).is_err());
/// assert!(check_viterbi_args(&c, 20, 19, 10).is_err());
/// ```
#[inline]
pub fn check_viterbi_args(
    code: &ConvCode,
    soft: usize,
    decisions: usize,
    steps: usize,
) -> Result<()> {
    if steps < (code.constraint_length() - 1) as usize {
        return Err(Error::InvalidParameter(
            "viterbi: fewer steps than the k - 1 tail bits",
        ));
    }
    super::check_len(code.outputs().saturating_mul(steps), soft)?;
    let needed = steps.saturating_mul(code.decision_words());
    if decisions < needed {
        return Err(Error::BufferTooSmall {
            needed,
            got: decisions,
        });
    }
    Ok(())
}

/// Whether the path metric `a` is better than `b`: `a.wrapping_sub(b) > 0` as `i16`, the exact
/// comparison while the spread of the metrics stays below `2^15`.
///
/// ```
/// use sdrk_core::kernels::conv::metric_better;
/// assert!(metric_better(5, 3) && !metric_better(3, 3));
/// assert!(metric_better(i16::MIN, i16::MAX)); // wrapped: MIN is MAX + 1
/// ```
#[inline]
pub const fn metric_better(a: i16, b: i16) -> bool {
    a.wrapping_sub(b) > 0
}

/// The `margin` of the final path metrics `metrics` (one per state, state 0 first): the metric
/// of state 0 minus the best other one by [`metric_better`], as `i32`. For backend crates.
///
/// ```
/// use sdrk_core::kernels::conv::margin;
/// assert_eq!(margin(&[10, 4, 7, -3]), 3);
/// assert_eq!(margin(&[0, 0, 0, 0]), 0);
/// ```
pub fn margin(metrics: &[i16]) -> i32 {
    let mut it = metrics.iter().copied();
    let Some(zero) = it.next() else {
        return 0;
    };
    let Some(first) = it.next() else {
        return 0;
    };
    let best = it.fold(first, |b, m| if metric_better(m, b) { m } else { b });
    i32::from(zero.wrapping_sub(best))
}

/// The traceback of the decoder: from state 0 after the last step back through the packed
/// `decisions` (`ceil(2^(k−1) / 32)` words per step), writing one decoded bit per step into
/// `out` (`out.len()` steps). Words missing from `decisions` read as 0. For backend crates.
///
/// ```
/// use sdrk_core::kernels::conv::{traceback, ConvCode};
/// // No decision bit set: every step comes from p0, all bits 0.
/// let mut out = [9u8; 6];
/// traceback(&ConvCode::K7_R2, &[0; 6], &mut out);
/// assert_eq!(out, [0; 6]);
/// ```
pub fn traceback(code: &ConvCode, decisions: &[u32], out: &mut [u8]) {
    let words = code.decision_words();
    let high = (code.constraint_length() - 2) as usize;
    let mut state = 0usize;
    // With one or two words per step (`k ≤ 7`) the decisions of a step are one value whose
    // load does not wait for the state, and the position of the decision bit in the state is
    // a constant: the serial dependence per step is the shift, the mask and the insert.
    if let Some(d) = decisions.get(..out.len().saturating_mul(words)) {
        match high {
            1 => return traceback_short::<1>(d, out),
            2 => return traceback_short::<2>(d, out),
            3 => return traceback_short::<3>(d, out),
            4 => return traceback_short::<4>(d, out),
            5 => return traceback_short::<5>(d, out),
            _ => {}
        }
    }
    for (t, o) in out.iter_mut().enumerate().rev() {
        *o = (state & 1) as u8;
        let word = decisions
            .get(t.saturating_mul(words).saturating_add(state >> 5))
            .copied()
            .unwrap_or(0);
        let d = ((word >> (state & 31)) & 1) as usize;
        state = (state >> 1) | (d << high);
    }
}

/// The traceback of a code with `k − 2 = HIGH` (`k ≤ 7`): `decisions` holds the words of the
/// steps of `out`, one per step for `k ≤ 6`, two for `k = 7` (read as one `u64`).
fn traceback_short<const HIGH: usize>(decisions: &[u32], out: &mut [u8]) {
    let mut state = 0usize;
    if HIGH < 5 {
        for (o, &w) in out.iter_mut().zip(decisions).rev() {
            *o = (state & 1) as u8;
            // The word shifted before the state is known: the decision bit of the state
            // lands at bit `HIGH` by one shift by the state.
            let y = u64::from(w) << HIGH;
            state = (state >> 1) | (((y >> (state & 31)) as usize) & (1 << HIGH));
        }
    } else {
        for (o, w) in out.iter_mut().zip(decisions.chunks_exact(2)).rev() {
            let x = match w {
                [lo, hi] => u64::from(*lo) | (u64::from(*hi) << 32),
                _ => 0,
            };
            *o = (state & 1) as u8;
            state = (state >> 1) | ((((x >> (state & 63)) & 1) as usize) << HIGH);
        }
    }
}
