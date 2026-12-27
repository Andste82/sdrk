//! The path of wasm32 with `simd128`: eight butterflies (sixteen states) per vector, the
//! branch metrics by `i8x16.swizzle`, the decisions by `i8x16.narrow_i16x8_s` and
//! `i8x16.bitmask`. See `generic::viterbi` for the form.

use core::arch::wasm32::{
    i8x16_bitmask, i8x16_narrow_i16x8, i8x16_swizzle, i16x8_add, i16x8_gt, i16x8_max, i16x8_mul,
    i16x8_shuffle, i16x8_splat, i16x8_sub, v128, v128_or,
};

use fearless_simd::prelude::*;
use fearless_simd::{i16x8, u8x16};

use crate::generic::viterbi::{BUF, Plan, settle};

/// The signs `2 c_i − 1` of the outputs 0, 1 and 2 in the table lanes `c = 0 … 7`.
const SIGN0: [i16; 8] = [-1, 1, -1, 1, -1, 1, -1, 1];
const SIGN1: [i16; 8] = [-1, -1, 1, 1, -1, -1, 1, 1];
const SIGN2: [i16; 8] = [-1, -1, -1, -1, 1, 1, 1, 1];

/// The soft value `i` of a step (0 beyond the outputs of the code).
#[inline(always)]
fn soft_at(q: &[i8], i: usize) -> i16 {
    i16::from(q.get(i).copied().unwrap_or(0))
}

fearless_simd::kernel!(
    pub(crate) fn simd128(
        t: WasmSimd128,
        plan: &Plan,
        soft: &[i8],
        decisions: &mut [u32],
        a: &mut [i16; BUF],
        b: &mut [i16; BUF],
    ) -> bool {
        let blocks = plan.blocks(8);
        let mask = plan.state_mask() as u32;
        let z = i16x8_splat(0);
        let s0: v128 = i16x8::from_slice(t, &SIGN0).into();
        let s1: v128 = i16x8::from_slice(t, &SIGN1).into();
        let s2: v128 = i16x8::from_slice(t, &SIGN2).into();
        let (Some(ia), Some(ib)) = (plan.idx_a.get(..blocks * 16), plan.idx_b.get(..blocks * 16))
        else {
            return false;
        };
        // One vector of eight butterflies: the sixteen new metrics into `o`, the sixteen
        // decision bits returned.
        let block = |lo: v128, hi: v128, bm: v128, o: &mut [i16]| -> u32 {
            let m00 = i16x8_add(lo, bm);
            let m01 = i16x8_sub(lo, bm);
            let d = i16x8_sub(hi, lo);
            let b2 = i16x8_add(bm, bm);
            let de = i16x8_sub(d, b2);
            let dodd = i16x8_add(d, b2);
            let dl = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(de, dodd);
            let dh = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(de, dodd);
            let ml = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(m00, m01);
            let mh = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(m00, m01);
            let nl = i16x8_add(ml, i16x8_max(dl, z));
            let nh = i16x8_add(mh, i16x8_max(dh, z));
            let (o0, o1) = o.split_at_mut(8);
            i16x8::simd_from(t, nl).store_slice(o0);
            i16x8::simd_from(t, nh).store_slice(o1);
            u32::from(i8x16_bitmask(i8x16_narrow_i16x8(
                i16x8_gt(dl, z),
                i16x8_gt(dh, z),
            )))
        };
        let (mut old, mut new): (&mut [i16; BUF], &mut [i16; BUF]) = (&mut *a, &mut *b);
        let mut steps = 0;
        for (q, w) in soft
            .chunks_exact(plan.n)
            .zip(decisions.chunks_exact_mut(plan.words))
        {
            // The tables T0 (combinations 0 to 7) and T1 (8 to 15) as bytes for the swizzle.
            let mut x = i16x8_add(
                i16x8_mul(i16x8_splat(soft_at(q, 0)), s0),
                i16x8_mul(i16x8_splat(soft_at(q, 1)), s1),
            );
            if plan.n >= 3 {
                x = i16x8_add(x, i16x8_mul(i16x8_splat(soft_at(q, 2)), s2));
            }
            let v3 = i16x8_splat(soft_at(q, 3));
            let t0 = if plan.two { i16x8_sub(x, v3) } else { x };
            let t1 = i16x8_add(x, v3);
            let bm = |xa: &[u8], xb: &[u8]| -> v128 {
                let r = i8x16_swizzle(t0, u8x16::from_slice(t, xa).into());
                if plan.two {
                    v128_or(r, i8x16_swizzle(t1, u8x16::from_slice(t, xb).into()))
                } else {
                    r
                }
            };
            let (Some(lo), Some(hi), Some(nw)) = (
                old.get(..blocks * 8),
                old.get(plan.half..plan.half + blocks * 8),
                new.get_mut(..blocks * 16),
            ) else {
                return false;
            };
            let ld = |s: &[i16]| -> v128 { i16x8::from_slice(t, s).into() };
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
        true
    }
);
