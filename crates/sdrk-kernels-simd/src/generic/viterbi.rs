//! `viterbi`: the soft-decision Viterbi decoder, bit-identical to the scalar on every level
//! (decisions, output and `margin`).
//!
//! The add-compare-select of all states of a step runs lane-parallel in `i16` lanes, one lane
//! per butterfly `j`: the old metrics `lo = old[j]` and `hi = old[j + h]` (`h = 2^(k−2)`) are two
//! contiguous loads, the branch metric `b_j` of the register `2j` gives
//! `m0 = (lo + b, lo − b)` for the new states `(2j, 2j + 1)` and the differences
//! `d = (hi − lo − 2b, hi − lo + 2b)` of the path through the upper predecessor; the new metric
//! is `m0 + max(d, 0)` and the decision `d > 0`, in wrapping `i16` as the scalar. SSE2, SSE4.2
//! and NEON form the negated differences `e = −d` instead: the new metric is
//! `m0 − min(e, 0)` and the decision the sign bit of `e`, which a saturating pack keeps (`e` is
//! never −2^15 by the bound of the metrics, so the sign is the decision of the scalar), with no
//! compare. The even/odd states are interleaved by the unpacks of the level
//! (`punpcklwd`/`punpckhwd`, `zip1`/`zip2`, `i16x8.shuffle`; AVX2 fixes the 128-bit lanes of the
//! metrics by `vperm2i128`, AVX-512 interleaves the two halves by `vpermt2w`), the decisions come
//! in state order (`packsswb` and `pmovmskb` of the signs; at AVX-512 the mask registers of the
//! two compares of the even and odd states spread to the even and odd bits by `pdep`; at NEON
//! the signs after a saturating narrowing, weighted and summed by three pairwise additions per
//! word; `i8x16.narrow_i16x8_s` and `i8x16.bitmask` of the compares at SIMD128).
//!
//! The `2^n` branch metrics of a step are formed once (`T0` the combinations 0 to 7, `T1` 8 to
//! 15 for `n = 4`, as `i16` byte pairs) and distributed to the butterflies by a per-code byte
//! shuffle (`pshufb`, `tbl`, `i8x16.swizzle`) with the index bytes of the call ([`Plan`]); SSE2,
//! which has no byte shuffle, forms `b_j = Σ_i ±q_i` from sign masks per butterfly. Codes with
//! fewer butterflies than lanes (`k` 3 and 4 at 128 bits, up to 5 at AVX2, up to 6 at AVX-512)
//! run one padded vector: the lanes beyond the states compute garbage that never reaches a
//! state of the code, and their decision bits are masked. The metrics live in two buffers of
//! [`BUF`] values that the steps swap. The traceback is a serial dependence and stays scalar
//! (`sdrk_core::kernels::conv::traceback`).
//!
//! **The max form** (SSE2, SSE4.2 and NEON, the codes with one, two or four whole vectors of
//! eight butterflies, `k` 5 to 7): every [`RENORM`] steps the metric of state 0 is subtracted
//! from every metric, which keeps the metrics exact in `i16` (no wrap), so the signed maximum
//! `max(m0, m1)` is the selection of the modulo compare and the subtraction changes no
//! difference (decisions, output and `margin` stay those of the scalar). The new metrics are
//! `max(lo + b, hi − b)` and `max(lo − b, hi + b)`; the decision is the sign of
//! `m0 − max(m0, m1)` (x86, formed in place with no register copy) or `m1 > m0` (NEON). The
//! loops are generic over the vectors of the code and its outputs, the tables of a step are
//! formed one step ahead, and NEON holds the metrics of all states in registers across the
//! steps.
// The helpers of the level paths are unused on a target without one.
#![cfg_attr(
    not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code, unused_imports, unused_variables)
)]

use fearless_simd::Simd as SimdToken;
use sdrk_core::kernels::conv::{
    ConvCode, VITERBI_STATES_MAX, Viterbi, ViterbiInfo, check_viterbi_args, margin, traceback,
};
use sdrk_core::{Error, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::dispatch_fn;

/// The metrics of one buffer: every state, and the padding of the widest padded vector (the
/// upper half of a padded step reads `h + 32` values, its stores write 64).
pub(crate) const BUF: usize = VITERBI_STATES_MAX + 64;
/// The index bytes of the shuffle: two per butterfly, and the padding of the widest vector.
pub(crate) const IDX: usize = VITERBI_STATES_MAX + 64;
/// The butterflies of the largest code, plus the padding of the widest vector.
pub(crate) const COMBOS: usize = VITERBI_STATES_MAX / 2 + 32;

/// The steps between two renormalisations of the max form: after one, every metric lies
/// within `2B ≤ 16386` of 0 (the spread of the bound), and `RENORM` steps of branch metrics of at
/// most `128 n ≤ 512` in magnitude keep it below `16386 + 16 · 512 = 24578 < 2^15`, so the metrics
/// and the sums of a step never wrap.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) const RENORM: usize = 16;

/// The constants of one call.
pub(crate) struct Plan {
    /// Outputs per bit `n`.
    pub(crate) n: usize,
    /// States `2^(k−1)`.
    pub(crate) states: usize,
    /// Butterflies `h = 2^(k−2)`.
    pub(crate) half: usize,
    /// Decision words per step.
    pub(crate) words: usize,
    /// Whether the table has 16 entries (`n = 4`): `T1` and [`Plan::idx_b`] are used.
    pub(crate) two: bool,
    /// Per butterfly `j` the bytes `(2c, 2c + 1)` of its combination `c` in `T0` (`c < 8`),
    /// else `0x80` (the shuffle gives 0); `0x80` beyond the butterflies.
    pub(crate) idx_a: [u8; IDX],
    /// The same for `T1` (`c ≥ 8`).
    pub(crate) idx_b: [u8; IDX],
    /// Per butterfly the combination `c` (bit `i` the output `i` of the register `2j`).
    pub(crate) combo: [u8; COMBOS],
}

impl Plan {
    fn new(code: &ConvCode) -> Self {
        let states = code.states();
        let half = states / 2;
        let mut p = Self {
            n: code.outputs(),
            states,
            half,
            words: code.decision_words(),
            two: code.outputs() == 4,
            idx_a: [0x80; IDX],
            idx_b: [0x80; IDX],
            combo: [0; COMBOS],
        };
        let pairs_a = p.idx_a.as_chunks_mut::<2>().0.iter_mut();
        let pairs_b = p.idx_b.as_chunks_mut::<2>().0.iter_mut();
        for (j, ((a, b), c)) in pairs_a
            .zip(pairs_b)
            .zip(p.combo.iter_mut())
            .enumerate()
            .take(half)
        {
            let v = code.output_bits((j as u32) << 1) as u8;
            *c = v;
            let at = (v & 7) << 1;
            if v < 8 {
                *a = [at, at + 1];
            } else {
                *b = [at, at + 1];
            }
        }
        p
    }

    /// The vectors of `lanes` butterflies per step (one padded vector for a smaller code).
    #[inline(always)]
    pub(crate) fn blocks(&self, lanes: usize) -> usize {
        self.half.div_ceil(lanes)
    }

    /// The mask of the decision bits of one padded vector of `2 lanes` states.
    #[inline(always)]
    pub(crate) fn state_mask(&self) -> u64 {
        if self.states >= 64 {
            u64::MAX
        } else {
            (1u64 << self.states) - 1
        }
    }
}

/// The level path: decodes every step into `decisions` and leaves the final metrics in `a`;
/// `None` on a level without a path, `Some(false)` when a bound of the path fails (never, by
/// [`BUF`], [`IDX`] and [`COMBOS`]).
#[inline(always)]
fn level<S: SimdToken>(
    simd: S,
    plan: &Plan,
    soft: &[i8],
    decisions: &mut [u32],
    a: &mut [i16; BUF],
    b: &mut [i16; BUF],
) -> Option<bool> {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return Some(crate::x86::viterbi::avx512(t, plan, soft, decisions, a, b));
        }
        if let Some(t) = level.as_avx2() {
            return Some(crate::x86::viterbi::avx2(t, plan, soft, decisions, a, b));
        }
        if let Some(t) = level.as_sse4_2() {
            return Some(crate::x86::viterbi::sse4_2(t, plan, soft, decisions, a, b));
        }
        if let Some(t) = level.as_sse2() {
            return Some(crate::x86::viterbi::sse2(t, plan, soft, decisions, a, b));
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return Some(crate::aarch64::viterbi::neon(
            t, plan, soft, decisions, a, b,
        ));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return Some(crate::wasm32::viterbi::simd128(
            t, plan, soft, decisions, a, b,
        ));
    }
    let _ = (level, plan, soft, decisions, a, b);
    None
}

#[inline(always)]
fn run_level<S: SimdToken>(
    simd: S,
    plan: &Plan,
    soft: &[i8],
    decisions: &mut [u32],
    a: &mut [i16; BUF],
    b: &mut [i16; BUF],
    done: &mut Option<bool>,
) {
    *done = level(simd, plan, soft, decisions, a, b);
}

// The entry, one function per level (see `dispatch_fn!`).
dispatch_fn!(
    fn run(
        plan: &Plan,
        soft: &[i8],
        decisions: &mut [u32],
        a: &mut [i16; BUF],
        b: &mut [i16; BUF],
        done: &mut Option<bool>,
    ) => run_level
);

/// The start metrics of a call in `a`: 0 for state 0, `−B` for every other value.
fn start(code: &ConvCode) -> [i16; BUF] {
    let mut a = [code.start_metric(); BUF];
    a[0] = 0;
    a
}

impl Viterbi for Simd {
    fn viterbi_zero_tail(
        &self,
        code: &ConvCode,
        soft: &[i8],
        decisions: &mut [u32],
        out: &mut [u8],
    ) -> Result<ViterbiInfo> {
        check_viterbi_args(code, soft.len(), decisions.len(), out.len())?;
        let plan = Plan::new(code);
        let mut a = start(code);
        let mut b = [0i16; BUF];
        let mut done = None;
        let steps = out.len();
        let used = decisions
            .get_mut(..steps * plan.words)
            .ok_or(Error::Internal("viterbi: decisions"))?;
        run(&plan, soft, used, &mut a, &mut b, &mut done);
        match done {
            // A target without a SIMD path (the facade does not route it here).
            None => return Scalar.viterbi_zero_tail(code, soft, decisions, out),
            // Ruled out by `BUF`, `IDX` and `COMBOS`; the decisions of the steps before the
            // failed bound are written, `out` is not (the contract of `Internal`).
            Some(false) => return Err(Error::Internal("viterbi: level bounds")),
            Some(true) => {}
        }
        let metrics = a
            .get(..plan.states)
            .ok_or(Error::Internal("viterbi: metrics"))?;
        let info = ViterbiInfo {
            margin: margin(metrics),
        };
        traceback(code, decisions, out);
        Ok(info)
    }
}

/// The final metrics into `a` when the last step wrote them into `b` (an odd step count).
#[inline(always)]
pub(crate) fn settle(steps: usize, states: usize, a: &mut [i16; BUF], b: &[i16; BUF]) {
    if steps % 2 == 1
        && let (Some(d), Some(s)) = (a.get_mut(..states), b.get(..states))
    {
        d.copy_from_slice(s);
    }
}
