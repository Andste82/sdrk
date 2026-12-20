//! `C32`: the generic arithmetic on array chunks (see [`steps!`]). `CQ15` with
//! `i32x4.dot_i16x8_s`, the multiply-add of adjacent 16-bit pairs. Below `2^31` the sum of
//! two squares is exact, the rounded shift `(sum + 2^14) >> 15` is at most 65534, and the
//! signed saturating narrowing applies the limit 32767. The one sum of `2^31` (both parts
//! `-32768`) wraps to `i32::MIN` and becomes -32768; as the narrowed lanes are otherwise in
//! `0..=32767`, an unsigned minimum with 32767 corrects it. (With a logical shift, LLVM
//! knows the lanes are not negative and replaces the saturating narrowing by a minimum and
//! an unsigned narrowing for each input vector, two more instructions per vector.)

use core::arch::wasm32::{
    f32x4_add, f32x4_convert_i32x4, f32x4_splat, f32x4_sqrt, i16x8_max, i16x8_narrow_i32x4,
    i16x8_q15mulr_sat, i16x8_shuffle, i16x8_splat, i32x4_add, i32x4_dot_i16x8, i32x4_gt, i32x4_min,
    i32x4_shr, i32x4_splat, i32x4_sub, u16x8_min, u16x8_splat, v128,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, i16x8};

use crate::generic::spectrum::{Split, split, steps, window_steps};

fearless_simd::kernel!(
    pub(crate) fn window_q15(t: WasmSimd128, input: &[i16], out: &mut [i16], w: &[i16]) -> usize {
        // `i16x8.q15mulr_sat_s` is `q15_mul` exactly, saturation of `(-32768)^2` included.
        window_steps!(input, out, w, 8, |i, o, wv| {
            let wv: v128 = i16x8::load_array_ref(t, wv).into();
            let (i0, i1) = i.split_at(8);
            let (o0, o1) = o.split_at_mut(8);
            let x0: v128 = i16x8::from_slice(t, i0).into();
            let x1: v128 = i16x8::from_slice(t, i1).into();
            let w0 = i16x8_shuffle::<0, 0, 1, 1, 2, 2, 3, 3>(wv, wv);
            let w1 = i16x8_shuffle::<4, 4, 5, 5, 6, 6, 7, 7>(wv, wv);
            i16x8::simd_from(t, i16x8_q15mulr_sat(x0, w0)).store_slice(o0);
            i16x8::simd_from(t, i16x8_q15mulr_sat(x1, w1)).store_slice(o1);
        })
    }
);

/// Steps per block: [`steps!`] writes the blocks out on wasm32, which pays off up to 32
/// steps (64 gain about 1% more for twice the code and the longer tails).
pub(crate) const UNROLL: usize = 32;

fearless_simd::kernel!(
    pub(crate) fn mag_sq_f32(t: WasmSimd128, input: &[f32], out: &mut [f32]) -> usize {
        steps!(input, out, 4, UNROLL, |i, o| {
            let (a, b) = i.split_at(4);
            let a = f32x4::from_slice(t, a);
            let b = f32x4::from_slice(t, b);
            let (sa, sb) = (a * a, b * b);
            (sa.unzip_low(sb) + sa.unzip_high(sb)).store_array(o);
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn mag_sq_q15(t: WasmSimd128, input: &[i16], out: &mut [i16]) -> usize {
        macro_rules! sums {
            ($x:expr) => {{
                let x: v128 = i16x8::from_slice(t, $x).into();
                i32x4_shr(i32x4_add(i32x4_dot_i16x8(x, x), i32x4_splat(1 << 14)), 15)
            }};
        }
        let limit = u16x8_splat(32767);
        steps!(input, out, 8, UNROLL, |i, o| {
            let (a, b) = i.split_at(8);
            let packed = u16x8_min(i16x8_narrow_i32x4(sums!(a), sums!(b)), limit);
            i16x8::simd_from(t, packed).store_array(o);
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn mag_q15(t: WasmSimd128, input: &[i16], out: &mut [i16]) -> usize {
        // The rounded roots as on x86 (see `x86`): the input limited to -32767 so that the
        // sums fit a signed lane, the rounded root limited to 32768 so that `y * y` does
        // too. The root is rounded to an integer by the addition of `2^23`, as in the
        // scalar, and limited as an integer (O7, D3524): Cranelift lowers
        // `i32x4.trunc_sat_f32x4_s` to the conversion and five more instructions, and
        // `f32x4.min` to seven, both for NaN and overflow, which cannot occur here.
        // A closure, not a macro (see `neon`).
        let magic = f32x4_splat(8_388_608.0);
        let magic_bits = i32x4_splat(0x4b00_0000);
        let limit = i32x4_splat(32768);
        let roots = |x: &[i16]| -> v128 {
            let x: v128 = i16x8::from_slice(t, x).into();
            let x = i16x8_max(x, i16x8_splat(-32767));
            let s = i32x4_dot_i16x8(x, x);
            let r = f32x4_sqrt(f32x4_convert_i32x4(s));
            let y = i32x4_min(i32x4_sub(f32x4_add(r, magic), magic_bits), limit);
            let yy = i32x4_dot_i16x8(y, y);
            let up = i32x4_gt(s, i32x4_add(yy, y));
            let down = i32x4_gt(i32x4_add(yy, i32x4_sub(i32x4_splat(1), y)), s);
            i32x4_add(i32x4_sub(y, up), down)
        };
        steps!(input, out, 8, UNROLL, |i, o| {
            let (a, b) = i.split_at(8);
            let packed = i16x8_narrow_i32x4(roots(a), roots(b));
            i16x8::simd_from(t, i16x8_max(packed, i16x8_splat(0))).store_array(o);
        })
    }
);
