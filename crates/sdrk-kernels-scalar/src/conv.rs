//! Scalar implementation of `convolutional_encode` and of the `viterbi` kernel.
//!
//! **Encoder.** The serial recursion of the contract, one register per bit.
//!
//! **Decoder.** Every generator has bits 0 and `k − 1`, so the four branches of the butterfly
//! `j` (the old states `j` and `j + 2^(k−2)`, the new states `2j` and `2j + 1`) carry the branch
//! metric `±b_j` of the register `2j`: `new[2j] = sel(old[j] + b_j, old[j + h] − b_j)` and
//! `new[2j + 1] = sel(old[j] − b_j, old[j + h] + b_j)` (`h = 2^(k−2)`), each the path through the
//! upper predecessor where its metric is strictly better (`m1 − m0 > 0` in wrapping `i16`).
//! `b_j = Σ_i σ_ij q_i` with the signs `σ_ij = 2 c_i − 1` of the register `2j`, a table of the call.
//! The loop over the butterflies of a step is the one the compiler vectorises (K-viterbi-6):
//! contiguous loads of both halves of the old metrics, products with the sign table, the
//! interleaved stores of the new metrics and of one decision byte per state; the decision bytes
//! are then packed into the words of the step. The steps alternate between two metric arrays
//! named apart, so that the loads and stores of a step are seen not to alias. The traceback is the shared serial
//! `sdrk_core::kernels::conv::traceback`.

use crate::Scalar;
use sdrk_core::kernels::conv::{
    ConvCode, ConvolutionalEncode, VITERBI_STATES_MAX, Viterbi, ViterbiInfo, check_encode_args,
    check_viterbi_args, margin, traceback,
};
use sdrk_core::{Error, Result};

impl ConvolutionalEncode for Scalar {
    fn convolutional_encode(&self, code: &ConvCode, bits: &[u8], out: &mut [u8]) -> Result<()> {
        check_encode_args(code, bits.len(), out.len())?;
        let n = code.outputs();
        let mask = (code.states() - 1) as u32;
        let mut state = 0u32;
        for (&b, o) in bits.iter().zip(out.chunks_exact_mut(n)) {
            let r = (state << 1) | u32::from(b & 1);
            let c = code.output_bits(r);
            for (i, v) in o.iter_mut().enumerate() {
                *v = ((c >> i) & 1) as u8;
            }
            state = r & mask;
        }
        Ok(())
    }
}

/// The butterflies of a code: half the states.
const HALF_MAX: usize = VITERBI_STATES_MAX / 2;

/// One step of the add-compare-select: `old` the metrics of the states before it (`2h`
/// values), `new` and `dec` those after it and the decision byte (0 or 1) of every state.
#[inline]
fn step<const N: usize>(
    q: [i16; N],
    sgn: &[[i16; N]],
    old: &[i16],
    new: &mut [i16],
    dec: &mut [u8],
) {
    let (lo, hi) = old.split_at(old.len() / 2);
    let (new, _) = new.as_chunks_mut::<2>();
    let (dec, _) = dec.as_chunks_mut::<2>();
    for ((((&l, &h), s), m), d) in lo.iter().zip(hi).zip(sgn).zip(new).zip(dec) {
        let b = s
            .iter()
            .zip(&q)
            .fold(0i16, |acc, (&s, &q)| acc.wrapping_add(s.wrapping_mul(q)));
        let m00 = l.wrapping_add(b);
        let m01 = l.wrapping_sub(b);
        let m10 = h.wrapping_sub(b);
        let m11 = h.wrapping_add(b);
        let de = m10.wrapping_sub(m00) > 0;
        let dodd = m11.wrapping_sub(m01) > 0;
        m[0] = if de { m10 } else { m00 };
        m[1] = if dodd { m11 } else { m01 };
        d[0] = u8::from(de);
        d[1] = u8::from(dodd);
    }
}

/// Packs the decision bytes of a step (state `s` at bit `s & 31` of word `s >> 5`).
#[inline]
fn pack(dec: &[u8], words: &mut [u32]) {
    let (full, rest) = dec.as_chunks::<32>();
    let mut it = words.iter_mut();
    for (c, w) in full.iter().zip(&mut it) {
        *w = c
            .iter()
            .enumerate()
            .fold(0u32, |acc, (b, &d)| acc | (u32::from(d) << b));
    }
    if let Some(w) = it.next() {
        *w = rest
            .iter()
            .enumerate()
            .fold(0u32, |acc, (b, &d)| acc | (u32::from(d) << b));
    }
}

/// The decoder for `N` outputs per bit; returns the margin.
fn decode<const N: usize>(code: &ConvCode, soft: &[i8], decisions: &mut [u32]) -> Result<i32> {
    let states = code.states();
    let half = states / 2;
    let words = code.decision_words();
    let mut sgn = [[0i16; N]; HALF_MAX];
    for (j, row) in sgn.iter_mut().enumerate().take(half) {
        let c = code.output_bits((j as u32) << 1);
        for (i, v) in row.iter_mut().enumerate() {
            *v = if (c >> i) & 1 == 1 { 1 } else { -1 };
        }
    }
    let sgn = sgn
        .get(..half)
        .ok_or(Error::Internal("viterbi: sign table"))?;
    let mut a = [code.start_metric(); VITERBI_STATES_MAX];
    let mut b = [0i16; VITERBI_STATES_MAX];
    let mut dec = [0u8; VITERBI_STATES_MAX];
    a[0] = 0;
    let dec = dec
        .get_mut(..states)
        .ok_or(Error::Internal("viterbi: decisions"))?;
    // Two steps per round, `a` to `b` and back: each step reads one array and writes the other
    // by name, so the compiler sees that the metrics it loads and stores never alias.
    let (soft, _) = soft.as_chunks::<N>();
    let mut steps = soft.iter().zip(decisions.chunks_exact_mut(words));
    loop {
        let Some((q, w)) = steps.next() else {
            return Ok(margin(a.get(..states).unwrap_or(&[])));
        };
        let (Some(old), Some(new)) = (a.get(..states), b.get_mut(..states)) else {
            return Err(Error::Internal("viterbi: metrics"));
        };
        step::<N>(q.map(i16::from), sgn, old, new, dec);
        pack(dec, w);
        let Some((q, w)) = steps.next() else {
            return Ok(margin(b.get(..states).unwrap_or(&[])));
        };
        let (Some(old), Some(new)) = (b.get(..states), a.get_mut(..states)) else {
            return Err(Error::Internal("viterbi: metrics"));
        };
        step::<N>(q.map(i16::from), sgn, old, new, dec);
        pack(dec, w);
    }
}

impl Viterbi for Scalar {
    fn viterbi_zero_tail(
        &self,
        code: &ConvCode,
        soft: &[i8],
        decisions: &mut [u32],
        out: &mut [u8],
    ) -> Result<ViterbiInfo> {
        check_viterbi_args(code, soft.len(), decisions.len(), out.len())?;
        let margin = match code.outputs() {
            2 => decode::<2>(code, soft, decisions)?,
            3 => decode::<3>(code, soft, decisions)?,
            _ => decode::<4>(code, soft, decisions)?,
        };
        traceback(code, decisions, out);
        Ok(ViterbiInfo { margin })
    }
}
