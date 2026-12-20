//! The path of wasm32 with `simd128`: four samples per step, as SSE4.2 (`i8x16.swizzle` for the
//! quadrant tables, `i32x4.dot_i16x8_s` for the product, the phasors by per-sample loads).

use core::arch::wasm32::{
    f32x4_add, f32x4_mul, f32x4_sub, i8x16, i8x16_swizzle, i16x8_narrow_i32x4, i16x8_shuffle,
    i16x8_sub_sat, i32x4, i32x4_add, i32x4_dot_i16x8, i32x4_shl, i32x4_shr, i32x4_shuffle,
    i32x4_splat, i32x4_sub, u8x16, u16x8_extend_low_u8x16, u32x4_extend_low_u16x8, u32x4_shr,
    u64x2, v128, v128_and, v128_bitselect, v128_or, v128_xor,
};

use fearless_simd::prelude::*;
use fearless_simd::{WasmSimd128, f32x4 as F32x4, i16x8 as I16x8, u8x16 as U8x16};

use crate::generic::scramble::{A_Q15, B_Q15, CS_C32, Plan, at};

/// The quadrant `q` of four phase bytes in the 32-bit lanes (`b ≤ 2`).
#[inline(always)]
fn q4(p: &[u8; 4], plan: &Plan) -> v128 {
    let v = i32x4(i32::from_le_bytes(*p), 0, 0, 0);
    let v = u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(v));
    let neg = i32x4_splat(plan.neg as i32);
    // `k = ±p`; the bits of `p` above `b` never reach `q`.
    let k = i32x4_sub(v128_xor(v, neg), neg);
    v128_and(u32x4_shr(i32x4_shl(k, 1), plan.qshift), i32x4_splat(3))
}

fearless_simd::kernel!(
    pub(crate) fn cq15(t: WasmSimd128, x: &[i16], p: &[u8], y: &mut [i16], plan: &Plan) -> usize {
        let rep = i8x16(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
        let half = i8x16(0, 0, 4, 4, 0, 0, 4, 4, 0, 0, 4, 4, 0, 0, 4, 4);
        let swap_t = i8x16(0, -1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        let neg_t = i8x16(0, -1, -1, 0, 0, 0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0);
        let round = i32x4_splat(1 << 14);
        let phasor = plan.phasor();
        let (xs, _) = x.as_chunks::<8>();
        let (ps, _) = p.as_chunks::<4>();
        let (ys, _) = y.as_chunks_mut::<8>();
        let mut n = 0;
        for ((xv, pv), yv) in xs.iter().zip(ps).zip(ys) {
            let xr: v128 = I16x8::from_slice(t, xv).into();
            let v = if phasor {
                let es = pv.map(|b| plan.entry(b));
                let e = |i: usize| es.get(i).copied().unwrap_or(0);
                let at_a = |i: usize| at(&A_Q15, e(i)) as i32;
                let at_b = |i: usize| at(&B_Q15, e(i)) as i32;
                let a = i32x4(at_a(0), at_a(1), at_a(2), at_a(3));
                let b = i32x4(at_b(0), at_b(1), at_b(2), at_b(3));
                // The real part `xr c + xi (−s − 1) + xi` (`a = (c, !s)`), as on x86.
                let re = i32x4_add(i32x4_dot_i16x8(xr, a), i32x4_add(i32x4_shr(xr, 16), round));
                let im = i32x4_add(i32x4_dot_i16x8(xr, b), round);
                let v = i16x8_narrow_i32x4(i32x4_shr(re, 15), i32x4_shr(im, 15));
                i16x8_shuffle::<0, 4, 1, 5, 2, 6, 3, 7>(v, v)
            } else {
                let qrep = i8x16_swizzle(q4(pv, plan), rep);
                let swap = i8x16_swizzle(swap_t, qrep);
                let neg = i8x16_swizzle(neg_t, v128_or(qrep, half));
                let v = v128_bitselect(i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(xr, xr), xr, swap);
                i16x8_sub_sat(v128_xor(v, neg), neg)
            };
            I16x8::simd_from(t, v).store_array(yv);
            n += 4;
        }
        n
    }
);

/// `b = 1`: sixteen interleaved `C32` samples per step (two per register) with the sign
/// bit of both components flipped where `p & 1`: one `i8x16.swizzle` per register puts the
/// byte of each sample into every byte of its two lanes, `i32x4.shl 31` keeps bit 0 of it.
/// The steps run in the loop of [`crate::util::groups3`], whose offsets fold into the loads
/// and stores. Returns the number of samples done.
///
/// O5: the index repeats the byte of the sample instead of 255 (a zero byte) in the upper
/// bytes of a lane, which the shift discards: with 255 LLVM turns the swizzle into a shuffle
/// with a zero vector, two `vpshufb` and a `vpor` in Cranelift's code, one `vpshufb` here.
#[inline(always)]
fn chip_c32(t: WasmSimd128, x: &[f32], p: &[u8], y: &mut [f32]) -> usize {
    let idx: [v128; 8] = core::array::from_fn(|j| {
        let (a, b) = (2 * j as u8, 2 * j as u8 + 1);
        u8x16(a, a, a, a, a, a, a, a, b, b, b, b, b, b, b, b)
    });
    16 * crate::util::groups3::<_, _, _, 32, 16, 32>(x, p, y, |xv, pv, yv| {
        let b: v128 = U8x16::from_slice(t, pv).into();
        let x4: &[[f32; 4]; 8] = bytemuck::cast_ref(xv);
        let y4: &mut [[f32; 4]; 8] = bytemuck::cast_mut(yv);
        for ((xr, yr), i) in x4.iter().zip(y4.iter_mut()).zip(idx) {
            let m = i32x4_shl(i8x16_swizzle(b, i), 31);
            let v: v128 = F32x4::from_slice(t, xr).into();
            F32x4::simd_from(t, v128_xor(v, m)).store_array(yr);
        }
    })
}

fearless_simd::kernel!(
    pub(crate) fn c32(t: WasmSimd128, x: &[f32], p: &[u8], y: &mut [f32], plan: &Plan) -> usize {
        if plan.bits == 1 {
            return chip_c32(t, x, p, y);
        }
        let phasor = plan.phasor();
        let (xs, _) = x.as_chunks::<8>();
        let (ps, _) = p.as_chunks::<4>();
        let (ys, _) = y.as_chunks_mut::<8>();
        let mut n = 0;
        for ((xv, pv), yv) in xs.iter().zip(ps).zip(ys) {
            let (lo, hi) = xv.split_at(4);
            let x0: v128 = F32x4::from_slice(t, lo).into();
            let x1: v128 = F32x4::from_slice(t, hi).into();
            // The planar form, as SSE.
            let re = i32x4_shuffle::<0, 2, 4, 6>(x0, x1);
            let im = i32x4_shuffle::<1, 3, 5, 7>(x0, x1);
            let (ore, oim) = if phasor {
                // One 64-bit load of the pair `(c, s)` per sample, split by two shuffles.
                let [w0, w1, w2, w3] = pv.map(|b| at(&CS_C32, plan.entry(b)));
                let v01 = u64x2(w0, w1);
                let v23 = u64x2(w2, w3);
                let cv = i32x4_shuffle::<0, 2, 4, 6>(v01, v23);
                let sv = i32x4_shuffle::<1, 3, 5, 7>(v01, v23);
                (
                    f32x4_sub(f32x4_mul(re, cv), f32x4_mul(im, sv)),
                    f32x4_add(f32x4_mul(re, sv), f32x4_mul(im, cv)),
                )
            } else {
                let q = q4(pv, plan);
                let swap = i32x4_shr(i32x4_shl(q, 31), 31);
                let q1 = u32x4_shr(q, 1);
                let sre = i32x4_shl(v128_xor(q, q1), 31);
                let sim = i32x4_shl(q1, 31);
                (
                    v128_xor(v128_bitselect(im, re, swap), sre),
                    v128_xor(v128_bitselect(re, im, swap), sim),
                )
            };
            let y0 = i32x4_shuffle::<0, 4, 1, 5>(ore, oim);
            let y1 = i32x4_shuffle::<2, 6, 3, 7>(ore, oim);
            let (lo, hi) = yv.split_at_mut(4);
            F32x4::simd_from(t, y0).store_slice(lo);
            F32x4::simd_from(t, y1).store_slice(hi);
            n += 4;
        }
        n
    }
);
