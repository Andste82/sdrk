//! The path of AArch64 (NEON): eight butterflies (sixteen states) per vector, the branch
//! metrics by `tbl`, the decisions by a saturating narrowing of the differences, their signs
//! and pairwise additions of the weighted bytes. See `generic::viterbi` for the form.

#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the vector temporaries of the unrolled bodies before \
              optimization; the loops keep them in registers"
)]
use core::arch::aarch64::{
    int16x8_t, uint8x16_t, vaddq_s16, vandq_u8, vcltzq_s8, vdupq_n_s16, vdupq_n_u8, vgetq_lane_u32,
    vminq_s16, vmlaq_s16, vmulq_s16, vorrq_u8, vpaddq_u8, vqmovn_high_s16, vqmovn_s16, vqtbl1q_u8,
    vreinterpretq_s16_u8, vreinterpretq_u8_s16, vreinterpretq_u32_u8, vsubq_s16, vzip1q_s16,
    vzip2q_s16,
};

use fearless_simd::prelude::*;
use fearless_simd::{i16x8, u8x16};

use crate::generic::viterbi::{BUF, Plan, settle};

/// The signs `2 c_i − 1` of the outputs 0, 1 and 2 in the table lanes `c = 0 … 7`.
const SIGN0: [i16; 8] = [-1, 1, -1, 1, -1, 1, -1, 1];
const SIGN1: [i16; 8] = [-1, -1, 1, 1, -1, -1, 1, 1];
const SIGN2: [i16; 8] = [-1, -1, -1, -1, 1, 1, 1, 1];
/// The weight of each decision byte in its half of the sixteen states.
const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// The soft value `i` of a step (0 beyond the outputs of the code).
#[inline(always)]
fn soft_at(q: &[i8], i: usize) -> i16 {
    i16::from(q.get(i).copied().unwrap_or(0))
}

/// The decision bits of two vectors of sixteen states (the bytes `0xFF` or 0 weighted by
/// [`WEIGHTS`]): three pairwise additions sum each run of eight bytes into the bytes of one
/// word, states 0 to 31.
#[target_feature(enable = "neon")]
#[inline]
fn word2(c0: uint8x16_t, c1: uint8x16_t) -> u32 {
    let r = vpaddq_u8(c0, c1);
    let r = vpaddq_u8(r, r);
    let r = vpaddq_u8(r, r);
    vgetq_lane_u32::<0>(vreinterpretq_u32_u8(r))
}

/// The steps of a code; `$two` says whether the table `T1` is used (`n = 4`), a constant of
/// each of the two loops. The value is `false` when a bound fails (never, by `BUF` and `IDX`),
/// `true` when every step is decoded.
macro_rules! steps_neon {
    ($t:ident, $plan:ident, $soft:ident, $decisions:ident, $a:ident, $b:ident, $two:literal) => {{
        let t = $t;
        let plan = $plan;
        let blocks = plan.blocks(8);
        let mask = plan.state_mask() as u32;
        let z = vdupq_n_s16(0);
        let s0: int16x8_t = i16x8::from_slice(t, &SIGN0).into();
        let s1: int16x8_t = i16x8::from_slice(t, &SIGN1).into();
        let s2: int16x8_t = i16x8::from_slice(t, &SIGN2).into();
        let weights: uint8x16_t = u8x16::from_slice(t, &WEIGHTS).into();
        let (Some(ia), Some(ib)) = (plan.idx_a.get(..blocks * 16), plan.idx_b.get(..blocks * 16))
        else {
            return false;
        };
        // Every bound of the metrics, checked once before the steps.
        let (lo_end, hi_end, new_end) = (blocks * 8, plan.half + blocks * 8, blocks * 16);
        if hi_end > BUF || new_end > BUF {
            return false;
        }
        // One vector of eight butterflies: the sixteen new metrics into `o`, the sixteen
        // decisions returned as weighted bytes. `e = m0 − m1` are the negated differences of
        // the path through the upper predecessor: `new = m0 − min(e, 0)` and the decision
        // `e < 0` (`e` never is −2^15 by the bound of the metrics, so `e < 0` is `m1 − m0 > 0`
        // of the scalar), taken after a saturating narrowing that keeps the sign.
        let block = |lo: int16x8_t, hi: int16x8_t, bm: int16x8_t, o: &mut [i16]| -> uint8x16_t {
            let m00 = vaddq_s16(lo, bm);
            let m01 = vsubq_s16(lo, bm);
            let d = vsubq_s16(lo, hi);
            let b2 = vaddq_s16(bm, bm);
            let ee = vaddq_s16(d, b2);
            let eo = vsubq_s16(d, b2);
            let el = vzip1q_s16(ee, eo);
            let eh = vzip2q_s16(ee, eo);
            let nl = vsubq_s16(vzip1q_s16(m00, m01), vminq_s16(el, z));
            let nh = vsubq_s16(vzip2q_s16(m00, m01), vminq_s16(eh, z));
            let (o0, o1) = o.split_at_mut(8);
            i16x8::simd_from(t, nl).store_slice(o0);
            i16x8::simd_from(t, nh).store_slice(o1);
            vandq_u8(vcltzq_s8(vqmovn_high_s16(vqmovn_s16(el), eh)), weights)
        };
        let (mut old, mut new): (&mut [i16; BUF], &mut [i16; BUF]) = (&mut *$a, &mut *$b);
        let mut steps = 0;
        for (q, w) in $soft
            .chunks_exact(plan.n)
            .zip($decisions.chunks_exact_mut(plan.words))
        {
            // The tables T0 (combinations 0 to 7) and T1 (8 to 15) as bytes for `tbl`.
            let mut x = vmlaq_s16(
                vmulq_s16(vdupq_n_s16(soft_at(q, 0)), s0),
                vdupq_n_s16(soft_at(q, 1)),
                s1,
            );
            if plan.n >= 3 {
                x = vmlaq_s16(x, vdupq_n_s16(soft_at(q, 2)), s2);
            }
            let v3 = vdupq_n_s16(soft_at(q, 3));
            let t0 = vreinterpretq_u8_s16(if $two { vsubq_s16(x, v3) } else { x });
            let t1 = vreinterpretq_u8_s16(vaddq_s16(x, v3));
            let bm = |xa: &[u8], xb: &[u8]| -> int16x8_t {
                let r = vqtbl1q_u8(t0, u8x16::from_slice(t, xa).into());
                if $two {
                    vreinterpretq_s16_u8(vorrq_u8(
                        r,
                        vqtbl1q_u8(t1, u8x16::from_slice(t, xb).into()),
                    ))
                } else {
                    vreinterpretq_s16_u8(r)
                }
            };
            let (Some(lo), Some(hi), Some(nw)) = (
                old.get(..lo_end),
                old.get(plan.half..hi_end),
                new.get_mut(..new_end),
            ) else {
                return false;
            };
            let ld = |s: &[i16]| -> int16x8_t { i16x8::from_slice(t, s).into() };
            if blocks == 1 {
                let c = block(ld(lo), ld(hi), bm(ia, ib), nw);
                if let Some(w0) = w.first_mut() {
                    *w0 = word2(c, vdupq_n_u8(0)) & mask;
                }
            } else {
                for (((((l, h), o), xa), xb), wd) in lo
                    .chunks_exact(16)
                    .zip(hi.chunks_exact(16))
                    .zip(nw.chunks_exact_mut(32))
                    .zip(ia.chunks_exact(32))
                    .zip(ib.chunks_exact(32))
                    .zip(w.iter_mut())
                {
                    let (l0, l1) = l.split_at(8);
                    let (h0, h1) = h.split_at(8);
                    let (a0, a1) = xa.split_at(16);
                    let (b0, b1) = xb.split_at(16);
                    let (o0, o1) = o.split_at_mut(16);
                    let c0 = block(ld(l0), ld(h0), bm(a0, b0), o0);
                    let c1 = block(ld(l1), ld(h1), bm(a1, b1), o1);
                    *wd = word2(c0, c1);
                }
            }
            (old, new) = (new, old);
            steps += 1;
        }
        settle(steps, plan.states, $a, $b);
        true
    }};
}

fearless_simd::kernel!(
    pub(crate) fn neon(
        t: Neon,
        plan: &Plan,
        soft: &[i8],
        decisions: &mut [u32],
        a: &mut [i16; BUF],
        b: &mut [i16; BUF],
    ) -> bool {
        // Two loops, with and without `T1`, so that no step tests it per vector.
        if plan.two {
            steps_neon!(t, plan, soft, decisions, a, b, true)
        } else {
            steps_neon!(t, plan, soft, decisions, a, b, false)
        }
    }
);
