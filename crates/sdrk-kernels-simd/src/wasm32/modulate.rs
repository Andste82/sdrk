//! The level-specific paths of SIMD128 (see `crate::x86::modulate`).

use core::arch::wasm32::{
    f64x2_add, f64x2_floor, f64x2_mul, f64x2_promote_low_f32x4, f64x2_splat, i32x4_add, i32x4_gt,
    i32x4_max, i32x4_shuffle, i32x4_splat, i64x2_shuffle, u32x4_extract_lane, u32x4_splat, v128,
    v128_and, v128_any_true,
};
#[cfg(feature = "nco-tables")]
use core::arch::wasm32::{
    f64x2_convert_low_i32x4, i32x4_extend_high_i16x8, i32x4_extend_low_i16x8,
};

#[cfg(feature = "nco-tables")]
use fearless_simd::i16x8;
use fearless_simd::{f32x4, prelude::*};

use crate::generic::modulate::{MAGIC, blocks};
use crate::wasm32::table::cos_sin_f32_x4;
#[cfg(feature = "nco-tables")]
use crate::wasm32::table::cos_sin_q15_x4;

/// The wrapped steps of `v = lo | hi` (four values of magnitude below `2^51`).
#[inline(always)]
fn floor_x4(lo: v128, hi: v128) -> v128 {
    let magic = f64x2_splat(MAGIC);
    let a = f64x2_add(f64x2_floor(lo), magic);
    let b = f64x2_add(f64x2_floor(hi), magic);
    i32x4_shuffle::<0, 2, 4, 6>(a, b)
}

/// The phases `carry + inclusive prefix sum of st` of four steps.
#[inline(always)]
fn scan_x4(st: v128, carry: v128) -> v128 {
    let zero = u32x4_splat(0);
    let s = i32x4_add(st, i32x4_shuffle::<4, 0, 1, 2>(st, zero));
    let s = i32x4_add(s, i32x4_shuffle::<4, 5, 0, 1>(s, zero));
    i32x4_add(s, carry)
}

fearless_simd::kernel!(
    pub(crate) fn f32_simd128(
        t: WasmSimd128,
        k: f64,
        limit: i32,
        phase: u32,
        x: &[f32],
        y: &mut [f32],
    ) -> (usize, u32) {
        let kk = f64x2_splat(k);
        let half = f64x2_splat(0.5);
        let abs = i32x4_splat(i32::MAX);
        let mut carry = u32x4_splat(phase);
        let done = blocks(4, x, y, |xb, yb| {
            let start = carry;
            let mut m = i32x4_splat(0);
            for (xv, yv) in xb.chunks_exact(4).zip(yb.chunks_exact_mut(8)) {
                let x: v128 = f32x4::from_slice(t, xv).into();
                m = i32x4_max(m, v128_and(x, abs));
                let lo = f64x2_promote_low_f32x4(x);
                let hi = f64x2_promote_low_f32x4(i64x2_shuffle::<1, 1>(x, x));
                let lo = f64x2_add(f64x2_mul(lo, kk), half);
                let hi = f64x2_add(f64x2_mul(hi, kk), half);
                let p = scan_x4(floor_x4(lo, hi), carry);
                carry = i32x4_shuffle::<3, 3, 3, 3>(p, p);
                #[cfg(feature = "nco-tables")]
                let (o0, o1) = cos_sin_f32_x4(t, p);
                #[cfg(not(feature = "nco-tables"))]
                let (o0, o1) = cos_sin_f32_x4(p);
                let (d0, d1) = yv.split_at_mut(4);
                f32x4::simd_from(t, o0).store_slice(d0);
                f32x4::simd_from(t, o1).store_slice(d1);
            }
            let ok = !v128_any_true(i32x4_gt(m, i32x4_splat(limit)));
            if !ok {
                carry = start;
            }
            ok
        });
        (done, u32x4_extract_lane::<0>(carry))
    }
);

#[cfg(feature = "nco-tables")]
fearless_simd::kernel!(
    pub(crate) fn q15_simd128(
        t: WasmSimd128,
        k15: f64,
        phase: u32,
        x: &[i16],
        y: &mut [i16],
    ) -> (usize, u32) {
        let kk = f64x2_splat(k15);
        let half = f64x2_splat(0.5);
        let mut carry = u32x4_splat(phase);
        let done = blocks(8, x, y, |xb, yb| {
            for (xv, yv) in xb.chunks_exact(8).zip(yb.chunks_exact_mut(16)) {
                let q: v128 = i16x8::from_slice(t, xv).into();
                for (q, o) in [i32x4_extend_low_i16x8(q), i32x4_extend_high_i16x8(q)]
                    .into_iter()
                    .zip(yv.chunks_exact_mut(8))
                {
                    let lo = f64x2_convert_low_i32x4(q);
                    let hi = f64x2_convert_low_i32x4(i64x2_shuffle::<1, 1>(q, q));
                    let lo = f64x2_add(f64x2_mul(lo, kk), half);
                    let hi = f64x2_add(f64x2_mul(hi, kk), half);
                    let p = scan_x4(floor_x4(lo, hi), carry);
                    carry = i32x4_shuffle::<3, 3, 3, 3>(p, p);
                    i16x8::simd_from(t, cos_sin_q15_x4(p)).store_slice(o);
                }
            }
            true
        });
        (done, u32x4_extract_lane::<0>(carry))
    }
);
