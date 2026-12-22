//! The path of SIMD128: four lanes per block, `i64x2.mul` for the LCG, the rotation as the
//! product with `2^(31 - rot)` (`u64x2.extmul`), the `f64` form of the octave (SIMD128 has no
//! `clz` and no variable shift per lane), four lane loads of the table and `q15mulr`.

use core::arch::wasm32::{
    f32x4_convert_i32x4, f32x4_mul, f32x4_splat, f64x2_add, f64x2_convert_low_i32x4, f64x2_splat,
    i16x8_narrow_i32x4, i16x8_q15mulr_sat, i32x4_add, i32x4_shl, i32x4_shr, i32x4_shuffle,
    i32x4_splat, i32x4_sub, i64x2, i64x2_add, i64x2_mul, i64x2_splat, u32x4, u32x4_extract_lane,
    u32x4_shr, u32x4_splat, u32x4_trunc_sat_f32x4, u64x2_extmul_high_u32x4, u64x2_extmul_low_u32x4,
    u64x2_shl, u64x2_shr, v128, v128_and, v128_or, v128_xor,
};

use fearless_simd::{f32x4, i16x8, prelude::*};
use sdrk_core::kernels::noise::{GaussScale, Pcg32, normal_q17};

use crate::generic::noise::{Lanes, Q15Shift, drive, entry};

/// The states of draws 0, 1 and 2, 3.
#[inline(always)]
fn states(l: &Lanes<4>) -> (v128, v128) {
    let [s0, s1, s2, s3] = l.s.map(|s| s as i64);
    (i64x2(s0, s1), i64x2(s2, s3))
}

/// `a · s + c` per `u64` lane.
#[inline(always)]
fn step(s: v128, a: v128, c: v128) -> v128 {
    i64x2_add(i64x2_mul(s, a), c)
}

/// The four draws of the states `e` (draws 0, 1) and `o` (draws 2, 3), in draw order: the
/// rotation by `rot` is the product `y = xs · 2^(31 - rot)` (the factor from the `f32`
/// exponent field) and the low word of `(y << 1) | (y >> 31)`.
#[inline(always)]
fn draws(e: v128, o: v128) -> v128 {
    let xorshift = |s: v128| u64x2_shr(v128_xor(u64x2_shr(s, 18), s), 27);
    let xs = i32x4_shuffle::<0, 2, 4, 6>(xorshift(e), xorshift(o));
    let rot = u32x4_shr(i32x4_shuffle::<1, 3, 5, 7>(e, o), 27);
    let m = u32x4_trunc_sat_f32x4(i32x4_shl(i32x4_sub(i32x4_splat(158), rot), 23));
    let rotate = |y: v128| v128_or(u64x2_shl(y, 1), u64x2_shr(y, 31));
    let lo = rotate(u64x2_extmul_low_u32x4(xs, m));
    let hi = rotate(u64x2_extmul_high_u32x4(xs, m));
    i32x4_shuffle::<0, 2, 4, 6>(lo, hi)
}

/// `zq` of four draws, through the high words of the `f64` values
/// `(r & 0x7FFF_FFFF) + 0.5`.
#[inline(always)]
fn zq4(r: v128) -> v128 {
    let v = v128_and(r, u32x4_splat(0x7FFF_FFFF));
    let half = f64x2_splat(0.5);
    let a = f64x2_add(f64x2_convert_low_i32x4(v), half);
    let b = f64x2_add(
        f64x2_convert_low_i32x4(i32x4_shuffle::<2, 3, 2, 3>(v, v)),
        half,
    );
    let hi = i32x4_shuffle::<1, 3, 5, 7>(a, b);
    // The index plus 32768, a multiple of 1024 that `entry` masks away.
    let idx = i32x4_add(u32x4_shr(hi, 15), u32x4_splat(64));
    let ent = u32x4(
        entry(u32x4_extract_lane::<0>(idx)),
        entry(u32x4_extract_lane::<1>(idx)),
        entry(u32x4_extract_lane::<2>(idx)),
        entry(u32x4_extract_lane::<3>(idx)),
    );
    let slope = v128_and(ent, u32x4_splat(0xFFF));
    let frac = v128_and(hi, u32x4_splat(0x7FFF));
    let mag = i32x4_sub(u32x4_shr(ent, 12), i16x8_q15mulr_sat(slope, frac));
    let s = i32x4_shr(r, 31);
    i32x4_sub(v128_xor(mag, s), s)
}

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn f32_simd128(t: WasmSimd128, rng: &mut Pcg32, scale: GaussScale, out: &mut [f32]) {
        let scalar = |r| scale.f32_value(normal_q17(r));
        drive::<f32, 4, 4>(rng, out, scalar, |l: &Lanes<4>, body: &mut [f32]| {
            let (a, c) = (i64x2_splat(l.a as i64), i64x2_splat(l.c as i64));
            let (mut e, mut o) = states(l);
            let s17 = f32x4_splat(scale.s17());
            for chunk in body.chunks_exact_mut(4) {
                let r = draws(e, o);
                e = step(e, a, c);
                o = step(o, a, c);
                let v = f32x4_mul(f32x4_convert_i32x4(zq4(r)), s17);
                f32x4::simd_from(t, v).store_slice(chunk);
            }
        });
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn q15_simd128(t: WasmSimd128, rng: &mut Pcg32, scale: GaussScale, out: &mut [i16]) {
        let scalar = |r| scale.q15_value(normal_q17(r)).0;
        let q = Q15Shift::new(scale);
        let ms = u32x4_splat(q.ms);
        let k1 = i64x2_splat(q.k1 as i64);
        let k2 = i32x4_splat(q.k2);
        let bias = i32x4_splat(1 << 20);
        drive::<i16, 4, 8>(rng, out, scalar, |l: &Lanes<4>, body: &mut [i16]| {
            let (a, c) = (i64x2_splat(l.a as i64), i64x2_splat(l.c as i64));
            let (mut e, mut o) = states(l);
            // `floor((zq · ms + half) / 2^sh)` as `((zq + 2^20) · ms + k1) >> sh - k2` with
            // unsigned products and the logical shift (K-gauss_noise-16, see `Q15Shift`):
            // Cranelift has no arithmetic 64-bit shift on x86 below AVX-512 and lowers
            // `i64x2.shr_s` to a sequence of five instructions.
            let mut block = || {
                let r = draws(e, o);
                e = step(e, a, c);
                o = step(o, a, c);
                let zp = i32x4_add(zq4(r), bias);
                let pe = u64x2_shr(i64x2_add(u64x2_extmul_low_u32x4(zp, ms), k1), q.sh);
                let po = u64x2_shr(i64x2_add(u64x2_extmul_high_u32x4(zp, ms), k1), q.sh);
                i32x4_sub(i32x4_shuffle::<0, 2, 4, 6>(pe, po), k2)
            };
            for chunk in body.chunks_exact_mut(8) {
                let (m0, m1) = (block(), block());
                i16x8::simd_from(t, i16x8_narrow_i32x4(m0, m1)).store_slice(chunk);
            }
        });
    }
);
