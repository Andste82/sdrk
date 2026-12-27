//! The path of AArch64 (NEON): eight butterflies (sixteen states) per vector, the branch
//! metrics by `tbl`, the decisions by a narrowing of the compare masks and a weighted sum. See
//! `generic::viterbi` for the form.

#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the vector temporaries of the unrolled bodies before \
              optimization; the loops keep them in registers"
)]
use core::arch::aarch64::{
    int16x8_t, uint8x16_t, vaddq_s16, vaddv_u8, vandq_u8, vcgtq_s16, vcombine_u8, vdupq_n_s16,
    vget_high_u8, vget_low_u8, vmaxq_s16, vmlaq_s16, vmovn_u16, vmulq_s16, vorrq_u8, vqtbl1q_u8,
    vreinterpretq_s16_u8, vreinterpretq_u8_s16, vsubq_s16, vzip1q_s16, vzip2q_s16,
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

fearless_simd::kernel!(
    pub(crate) fn neon(
        t: Neon,
        plan: &Plan,
        soft: &[i8],
        decisions: &mut [u32],
        a: &mut [i16; BUF],
        b: &mut [i16; BUF],
    ) {
        let blocks = plan.blocks(8);
        let mask = plan.state_mask() as u32;
        let z = vdupq_n_s16(0);
        let s0: int16x8_t = i16x8::from_slice(t, &SIGN0).into();
        let s1: int16x8_t = i16x8::from_slice(t, &SIGN1).into();
        let s2: int16x8_t = i16x8::from_slice(t, &SIGN2).into();
        let weights: uint8x16_t = u8x16::from_slice(t, &WEIGHTS).into();
        let (Some(ia), Some(ib)) = (plan.idx_a.get(..blocks * 16), plan.idx_b.get(..blocks * 16))
        else {
            return;
        };
        // One vector of eight butterflies: the sixteen new metrics into `o`, the sixteen
        // decision bits returned.
        let block = |lo: int16x8_t, hi: int16x8_t, bm: int16x8_t, o: &mut [i16]| -> u32 {
            let m00 = vaddq_s16(lo, bm);
            let m01 = vsubq_s16(lo, bm);
            let d = vsubq_s16(hi, lo);
            let b2 = vaddq_s16(bm, bm);
            let de = vsubq_s16(d, b2);
            let dodd = vaddq_s16(d, b2);
            let dl = vzip1q_s16(de, dodd);
            let dh = vzip2q_s16(de, dodd);
            let nl = vaddq_s16(vzip1q_s16(m00, m01), vmaxq_s16(dl, z));
            let nh = vaddq_s16(vzip2q_s16(m00, m01), vmaxq_s16(dh, z));
            let (o0, o1) = o.split_at_mut(8);
            i16x8::simd_from(t, nl).store_slice(o0);
            i16x8::simd_from(t, nh).store_slice(o1);
            let c = vandq_u8(
                vcombine_u8(vmovn_u16(vcgtq_s16(dl, z)), vmovn_u16(vcgtq_s16(dh, z))),
                weights,
            );
            u32::from(vaddv_u8(vget_low_u8(c))) | (u32::from(vaddv_u8(vget_high_u8(c))) << 8)
        };
        let (mut old, mut new): (&mut [i16; BUF], &mut [i16; BUF]) = (&mut *a, &mut *b);
        let mut steps = 0;
        for (q, w) in soft
            .chunks_exact(plan.n)
            .zip(decisions.chunks_exact_mut(plan.words))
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
            let t0 = vreinterpretq_u8_s16(if plan.two { vsubq_s16(x, v3) } else { x });
            let t1 = vreinterpretq_u8_s16(vaddq_s16(x, v3));
            let bm = |xa: &[u8], xb: &[u8]| -> int16x8_t {
                let r = vqtbl1q_u8(t0, u8x16::from_slice(t, xa).into());
                if plan.two {
                    vreinterpretq_s16_u8(vorrq_u8(
                        r,
                        vqtbl1q_u8(t1, u8x16::from_slice(t, xb).into()),
                    ))
                } else {
                    vreinterpretq_s16_u8(r)
                }
            };
            let (Some(lo), Some(hi), Some(nw)) = (
                old.get(..blocks * 8),
                old.get(plan.half..plan.half + blocks * 8),
                new.get_mut(..blocks * 16),
            ) else {
                return;
            };
            let ld = |s: &[i16]| -> int16x8_t { i16x8::from_slice(t, s).into() };
            if blocks == 1 {
                let bits = block(ld(lo), ld(hi), bm(ia, ib), nw);
                if let Some(w0) = w.first_mut() {
                    *w0 = bits & mask;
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
                    let lo_bits = block(ld(l0), ld(h0), bm(a0, b0), o0);
                    let hi_bits = block(ld(l1), ld(h1), bm(a1, b1), o1);
                    *wd = lo_bits | (hi_bits << 16);
                }
            }
            (old, new) = (new, old);
            steps += 1;
        }
        settle(steps, plan.states, a, b);
    }
);
