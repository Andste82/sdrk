//! The path of AArch64 (NEON): eight butterflies (sixteen states) per vector, the branch
//! metrics by `tbl`. `k` 5 to 7 run the max form with the metrics in registers (`neon_reg`);
//! the other codes the decisions by a saturating narrowing of the differences, their signs and
//! pairwise additions of the weighted bytes. See `generic::viterbi` for the forms.

#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the vector temporaries of the unrolled bodies before \
              optimization; the loops keep them in registers"
)]
use core::arch::aarch64::{
    int16x8_t, uint8x16_t, uint8x16x2_t, vaddq_s16, vandq_u8, vcgtq_s16, vcltzq_s8,
    vdupq_laneq_s16, vdupq_n_s16, vdupq_n_u8, vgetq_lane_u32, vgetq_lane_u64, vmaxq_s16, vminq_s16,
    vmlaq_s16, vmulq_s16, vorrq_u8, vpaddq_u8, vqmovn_high_s16, vqmovn_s16, vqtbl1q_u8, vqtbl2q_u8,
    vreinterpretq_s16_u8, vreinterpretq_u8_s16, vreinterpretq_u8_u16, vreinterpretq_u32_u8,
    vreinterpretq_u64_u8, vsubq_s16, vtrn1q_u8, vzip1q_s16, vzip2q_s16,
};

use fearless_simd::prelude::*;
use fearless_simd::{Neon, i16x8, u8x16};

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

/// The steps between two renormalisations of the max form (see `generic::viterbi`).
const RENORM: usize = crate::generic::viterbi::RENORM;

/// The decision bytes of four vectors of sixteen states (the bytes `0xFF` or 0 weighted by
/// [`WEIGHTS`]) as the two words of states 0 to 63: four pairwise additions, one move.
#[target_feature(enable = "neon")]
#[inline]
fn word4(c0: uint8x16_t, c1: uint8x16_t, c2: uint8x16_t, c3: uint8x16_t) -> u64 {
    let r = vpaddq_u8(vpaddq_u8(c0, c1), vpaddq_u8(c2, c3));
    let r = vpaddq_u8(r, r);
    vgetq_lane_u64::<0>(vreinterpretq_u64_u8(r))
}

/// The steps of the max form (`k` 5 to 7) generic over `B` (the vectors of eight
/// butterflies), `V = 2B` (the vectors of eight metrics, held in registers) and `N` (the
/// outputs): the branch metrics by one `tbl` (two table registers for `N = 4`), the new
/// metrics by `smax`, the decisions by `cmgt`, interleaved into state order by one `trn1` of
/// their bytes, weighted and summed by pairwise additions; the tables of a step are formed one
/// step ahead. `a` holds the start metrics and gets the final metrics. The value is `false` when a bound fails (never, by the dispatch and
/// `BUF`), `true` when every step is decoded.
#[target_feature(enable = "neon")]
#[inline]
fn neon_reg<const B: usize, const V: usize, const N: usize>(
    t: Neon,
    plan: &Plan,
    soft: &[i8],
    decisions: &mut [u32],
    a: &mut [i16; BUF],
) -> bool {
    let words = B.div_ceil(2);
    let Some(init) = a.get(..8 * V) else {
        return false;
    };
    if V != 2 * B || words != plan.words || plan.half != 8 * B {
        return false;
    }
    // Per vector the `tbl` indices `(2c, 2c + 1)` of the combination `c` of each butterfly
    // (`T0` and `T1` are one table of 32 bytes for `N = 4`).
    let mut pre = [vdupq_n_u8(0); B];
    for (p, c) in pre.iter_mut().zip(plan.combo.chunks_exact(8)) {
        let mut x = [0u8; 16];
        for (b, &c) in x.chunks_exact_mut(2).zip(c) {
            if let [lo, hi] = b {
                *lo = 2 * c;
                *hi = 2 * c + 1;
            }
        }
        *p = u8x16::from_slice(t, &x).into();
    }
    let s0: int16x8_t = i16x8::from_slice(t, &SIGN0).into();
    let s1: int16x8_t = i16x8::from_slice(t, &SIGN1).into();
    let s2: int16x8_t = i16x8::from_slice(t, &SIGN2).into();
    let weights: uint8x16_t = u8x16::from_slice(t, &WEIGHTS).into();
    let mut m = [vdupq_n_s16(0); V];
    for (x, s) in m.iter_mut().zip(init.chunks_exact(8)) {
        *x = i16x8::from_slice(t, s).into();
    }
    // The tables `T0` and `T1` of a step (one table of 32 bytes for `tbl` at `N = 4`), formed
    // one step ahead, so that their latency overlaps the vectors of the step before.
    let tables = |q: &[i8; N]| -> uint8x16x2_t {
        let v = |i: usize| vdupq_n_s16(q.get(i).map_or(0, |&x| i16::from(x)));
        let mut x = vmlaq_s16(vmulq_s16(v(0), s0), v(1), s1);
        if N >= 3 {
            x = vmlaq_s16(x, v(2), s2);
        }
        if N == 4 {
            let v3 = v(3);
            uint8x16x2_t(
                vreinterpretq_u8_s16(vsubq_s16(x, v3)),
                vreinterpretq_u8_s16(vaddq_s16(x, v3)),
            )
        } else {
            let t0 = vreinterpretq_u8_s16(x);
            uint8x16x2_t(t0, t0)
        }
    };
    let (qs, _) = soft.as_chunks::<N>();
    let mut ahead = qs.iter();
    let Some(q) = ahead.next() else {
        return true;
    };
    let mut next = tables(q);
    for wc in decisions.chunks_mut(RENORM * words) {
        for w in wc.chunks_exact_mut(words) {
            let tab = next;
            if let Some(q) = ahead.next() {
                next = tables(q);
            }
            let mut new = [vdupq_n_s16(0); V];
            let mut bytes = [vdupq_n_u8(0); B];
            let (lo, hi) = m.split_at(B);
            for ((((&lo, &hi), &idx), nw), c) in lo
                .iter()
                .zip(hi)
                .zip(&pre)
                .zip(new.chunks_exact_mut(2))
                .zip(bytes.iter_mut())
            {
                let bm = vreinterpretq_s16_u8(if N == 4 {
                    vqtbl2q_u8(tab, idx)
                } else {
                    vqtbl1q_u8(tab.0, idx)
                });
                let m00 = vaddq_s16(lo, bm);
                let m01 = vsubq_s16(lo, bm);
                let m10 = vsubq_s16(hi, bm);
                let m11 = vaddq_s16(hi, bm);
                // The metrics are exact (renormalised), so the signed compare is the modulo
                // compare of the scalar and the signed maximum its selection.
                let de = vreinterpretq_u8_u16(vcgtq_s16(m10, m00));
                let dodd = vreinterpretq_u8_u16(vcgtq_s16(m11, m01));
                let ne = vmaxq_s16(m00, m10);
                let no = vmaxq_s16(m01, m11);
                if let [n0, n1] = nw {
                    *n0 = vzip1q_s16(ne, no);
                    *n1 = vzip2q_s16(ne, no);
                }
                *c = vandq_u8(vtrn1q_u8(de, dodd), weights);
            }
            m = new;
            match (bytes.as_slice(), &mut *w) {
                ([c0], [w0]) => *w0 = word2(*c0, vdupq_n_u8(0)),
                ([c0, c1], [w0]) => *w0 = word2(*c0, *c1),
                ([c0, c1, c2, c3], [w0, w1]) => {
                    let x = word4(*c0, *c1, *c2, *c3);
                    *w0 = x as u32;
                    *w1 = (x >> 32) as u32;
                }
                _ => return false,
            }
        }
        // The metric of state 0 subtracted from every metric.
        if let Some(&m0) = m.first() {
            let c = vdupq_laneq_s16::<0>(m0);
            for x in &mut m {
                *x = vsubq_s16(*x, c);
            }
        }
    }
    for (x, s) in m.iter().zip(a.chunks_exact_mut(8)) {
        i16x8::simd_from(t, *x).store_slice(s);
    }
    true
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
        // The max form for `k` 5 to 7 (one, two or four whole vectors of butterflies).
        let reg = match (plan.half, plan.n) {
            (8, 2) => Some(neon_reg::<1, 2, 2>(t, plan, soft, decisions, a)),
            (8, 3) => Some(neon_reg::<1, 2, 3>(t, plan, soft, decisions, a)),
            (8, 4) => Some(neon_reg::<1, 2, 4>(t, plan, soft, decisions, a)),
            (16, 2) => Some(neon_reg::<2, 4, 2>(t, plan, soft, decisions, a)),
            (16, 3) => Some(neon_reg::<2, 4, 3>(t, plan, soft, decisions, a)),
            (16, 4) => Some(neon_reg::<2, 4, 4>(t, plan, soft, decisions, a)),
            (32, 2) => Some(neon_reg::<4, 8, 2>(t, plan, soft, decisions, a)),
            (32, 3) => Some(neon_reg::<4, 8, 3>(t, plan, soft, decisions, a)),
            (32, 4) => Some(neon_reg::<4, 8, 4>(t, plan, soft, decisions, a)),
            _ => None,
        };
        if let Some(done) = reg {
            return done;
        }
        // Two loops, with and without `T1`, so that no step tests it per vector.
        if plan.two {
            steps_neon!(t, plan, soft, decisions, a, b, true)
        } else {
            steps_neon!(t, plan, soft, decisions, a, b, false)
        }
    }
);
