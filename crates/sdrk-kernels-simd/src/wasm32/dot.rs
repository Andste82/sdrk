//! `i32x4.dot_i16x8_s` is `pmaddwd`: the paths of `x86` with 128-bit vectors (the split into
//! bytes, the reordering of `CQ15` with one byte shuffle).

use core::arch::wasm32::{
    i8x16_shuffle, i16x8_shr, i16x8_splat, i32x4_add, i32x4_dot_i16x8, i32x4_shuffle, u32x4_splat,
    v128, v128_and,
};
use fearless_simd::prelude::*;
use fearless_simd::{WasmSimd128, i16x8, i32x4};

use crate::generic::dot::{FLUSH, Partial, lane_sums, pairs};

#[inline(always)]
fn add_lanes(p: &mut Partial, t: WasmSimd128, hi: v128, lo: v128) {
    let (he, ho) = lane_sums(i32x4::simd_from(t, hi).as_slice());
    let (le, lo) = lane_sums(i32x4::simd_from(t, lo).as_slice());
    p.re += 256 * he + le;
    p.im += 256 * ho + lo;
}

fearless_simd::kernel!(
    pub(crate) fn dot_q15(t: WasmSimd128, x: &[i16], taps: &[i16]) -> Partial {
        let mut p = Partial::default();
        let whole = x.len().min(taps.len()) / 8 * 8;
        let (xw, tw) = (
            x.get(..whole).unwrap_or(&[]),
            taps.get(..whole).unwrap_or(&[]),
        );
        let mask = i16x8_splat(0xff);
        let zero = u32x4_splat(0);
        for (xc, tc) in xw.chunks(8 * FLUSH).zip(tw.chunks(8 * FLUSH)) {
            let (mut hi, mut lo) = (zero, zero);
            pairs!(xc, tc, 8, 8, |xv, tv| {
                let xv: v128 = i16x8::from_slice(t, xv).into();
                let tv: v128 = i16x8::from_slice(t, tv).into();
                hi = i32x4_add(hi, i32x4_dot_i16x8(i16x8_shr(xv, 8), tv));
                lo = i32x4_add(lo, i32x4_dot_i16x8(v128_and(xv, mask), tv));
            });
            add_lanes(&mut p, t, hi, lo);
        }
        p.re += p.im;
        p.im = 0;
        p.done = whole;
        p
    }
);

fearless_simd::kernel!(
    pub(crate) fn dot_cq15(t: WasmSimd128, x: &[i16], taps: &[i16]) -> Partial {
        let mut p = Partial::default();
        let whole = (x.len() / 2).min(taps.len()) / 8 * 8;
        let (xw, tw) = (
            x.get(..2 * whole).unwrap_or(&[]),
            taps.get(..whole).unwrap_or(&[]),
        );
        let mask = i16x8_splat(0xff);
        let zero = u32x4_splat(0);
        let pair = |v: v128| -> v128 {
            i8x16_shuffle::<0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15>(v, v)
        };
        for (xc, tc) in xw.chunks(16 * FLUSH).zip(tw.chunks(8 * FLUSH)) {
            let mut acc = [zero; 4];
            pairs!(xc, tc, 16, 8, |xv, tv| {
                let (x0, x1) = xv.split_at(8);
                let x0 = pair(i16x8::from_slice(t, x0).into());
                let x1 = pair(i16x8::from_slice(t, x1).into());
                let tv: v128 = i16x8::from_slice(t, tv).into();
                let t0 = i32x4_shuffle::<0, 0, 1, 1>(tv, tv);
                let t1 = i32x4_shuffle::<2, 2, 3, 3>(tv, tv);
                let [h0, l0, h1, l1] = &mut acc;
                *h0 = i32x4_add(*h0, i32x4_dot_i16x8(i16x8_shr(x0, 8), t0));
                *l0 = i32x4_add(*l0, i32x4_dot_i16x8(v128_and(x0, mask), t0));
                *h1 = i32x4_add(*h1, i32x4_dot_i16x8(i16x8_shr(x1, 8), t1));
                *l1 = i32x4_add(*l1, i32x4_dot_i16x8(v128_and(x1, mask), t1));
            });
            let [h0, l0, h1, l1] = acc;
            add_lanes(&mut p, t, h0, l0);
            add_lanes(&mut p, t, h1, l1);
        }
        p.done = whole;
        p
    }
);
