//! Reference of `convolutional_encode` and of the `viterbi` kernel: the textbook decoder with
//! exact `i64` path metrics, the start metrics and the tie rule of the contract and no modulo
//! arithmetic. Every state `s'` takes its two predecessors `p0 = s' >> 1` and
//! `p1 = p0 | 2^(k−2)` with their branch metrics from the parity of the generators. By the bound
//! of the start metrics (the spread stays below `2^15`) its decisions are those of the `i16`
//! modulo metrics of the backends.

use crate::Reference;
use crate::error::Result;
use crate::kernels::conv::{
    ConvCode, ConvolutionalEncode, VITERBI_STATES_MAX, Viterbi, ViterbiInfo, check_encode_args,
    check_viterbi_args, traceback,
};

impl ConvolutionalEncode for Reference {
    fn convolutional_encode(&self, code: &ConvCode, bits: &[u8], out: &mut [u8]) -> Result<()> {
        check_encode_args(code, bits.len(), out.len())?;
        let n = code.outputs();
        let mask = (code.states() - 1) as u32;
        let mut state = 0u32;
        for (&b, o) in bits.iter().zip(out.chunks_exact_mut(n)) {
            let r = (state << 1) | u32::from(b & 1);
            for (i, v) in o.iter_mut().enumerate() {
                *v = ((code.output_bits(r) >> i) & 1) as u8;
            }
            state = r & mask;
        }
        Ok(())
    }
}

/// The branch metric `Σ (2 c_i − 1) q_i` of the register `r` for the soft values `q`.
fn branch(code: &ConvCode, r: u32, q: &[i8]) -> i64 {
    let c = code.output_bits(r);
    q.iter()
        .enumerate()
        .map(|(i, &v)| {
            if (c >> i) & 1 == 1 {
                i64::from(v)
            } else {
                -i64::from(v)
            }
        })
        .sum()
}

/// Runs every step on the metrics `old` (state 0 first) and leaves the final metrics in `old`.
/// The new metrics of a step live in this frame, the old ones in the caller's, so that no frame
/// holds both arrays (R061).
fn steps(code: &ConvCode, soft: &[i8], decisions: &mut [u32], old: &mut [i64; VITERBI_STATES_MAX]) {
    let n = code.outputs();
    let states = code.states();
    let words = code.decision_words();
    let half = states / 2;
    let mut new = [0i64; VITERBI_STATES_MAX];
    for (q, d) in soft.chunks_exact(n).zip(decisions.chunks_exact_mut(words)) {
        d.fill(0);
        for (s, m) in new.iter_mut().enumerate().take(states) {
            let u = (s & 1) as u32;
            let p0 = s >> 1;
            let p1 = p0 | half;
            let m0 = old.get(p0).copied().unwrap_or(0) + branch(code, ((p0 as u32) << 1) | u, q);
            let m1 = old.get(p1).copied().unwrap_or(0) + branch(code, ((p1 as u32) << 1) | u, q);
            if m1 > m0 {
                *m = m1;
                if let Some(w) = d.get_mut(s >> 5) {
                    *w |= 1 << (s & 31);
                }
            } else {
                *m = m0;
            }
        }
        old.copy_from_slice(&new);
    }
}

impl Viterbi for Reference {
    fn viterbi_zero_tail(
        &self,
        code: &ConvCode,
        soft: &[i8],
        decisions: &mut [u32],
        out: &mut [u8],
    ) -> Result<ViterbiInfo> {
        check_viterbi_args(code, soft.len(), decisions.len(), out.len())?;
        let states = code.states();
        let mut metrics = [i64::from(code.start_metric()); VITERBI_STATES_MAX];
        metrics[0] = 0;
        steps(code, soft, decisions, &mut metrics);
        let best = metrics
            .iter()
            .take(states)
            .skip(1)
            .copied()
            .max()
            .unwrap_or(0);
        let margin = (metrics[0] - best) as i32;
        traceback(code, decisions, out);
        Ok(ViterbiInfo { margin })
    }
}
