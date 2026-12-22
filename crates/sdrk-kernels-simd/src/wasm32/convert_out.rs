use core::arch::wasm32::{
    f32x4_add, f32x4_eq, f32x4_floor, f32x4_mul, f32x4_nearest, f32x4_pmax, f32x4_pmin,
    f32x4_splat, f32x4_sub, i8x16_shuffle, i16x8_narrow_i32x4, i32x4_trunc_sat_f32x4,
    i64x2_shuffle, u8x16_splat, v128, v128_and, v128_xor,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, u8x16};

use crate::generic::convert::Kind;
use crate::generic::convert_out::{S8, S16, TINY, run};

/// `1.5 * 2^23`: `v + MAGIC` rounds `v` to an integer with ties to even for `|v| <= 2^22`,
/// and the low byte of its bits is that integer modulo 256 (the bits of `MAGIC + k` are
/// those of `MAGIC` plus `k` for `-2^22 <= k < 2^22`, and the low byte of `MAGIC` is 0).
const MAGIC: f32 = 12_582_912.0;

/// The bytes of 16 values in the 8-bit range: the integer of each of the four vectors in
/// the low byte of its lanes ([`MAGIC`]) gathered into one vector, by two byte shuffles of
/// two vectors each and one shuffle of the 64-bit halves.
#[inline(always)]
fn low_bytes(a: v128, b: v128, c: v128, d: v128) -> v128 {
    let ab = i8x16_shuffle::<0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28>(a, b);
    let cd = i8x16_shuffle::<0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28>(c, d);
    i64x2_shuffle::<0, 2>(ab, cd)
}

fearless_simd::kernel!(
    /// SIMD128 over whole vectors; returns the number of floats done.
    ///
    /// `I16`: `f32x4.nearest` rounds to even, `i32x4.trunc_sat_f32x4_s` saturates and gives
    /// 0 for NaN, the narrowing saturates.
    ///
    /// `I8` and `U8` (K-convert_out-8) in the form of the compiled scalar: the value `v` (`I8`:
    /// `x * 128`; `U8`: the `d` of the generic code, whose rounding to even is the result
    /// before the offset) clamped to `[-128, 127]` with `f32x4.pmin` and `f32x4.pmax`
    /// (which keep NaN), rounded to even by the addition of [`MAGIC`], NaN cleared by the
    /// mask of `v == v`, and the low byte of every lane taken ([`low_bytes`]). The
    /// rounding of the clamped value is the saturation of the rounded value (the bounds
    /// are integers), so the bytes are those of the scalar. Cranelift translates
    /// `i32x4.trunc_sat_f32x4_s` into seven instructions (the NaN mask and the fix of the
    /// overflow) and LLVM the two narrowings into clamps of the 32-bit lanes and byte
    /// shuffles; here a value costs the clamp, the mask and one addition.
    #[inline(always)]
    pub(crate) fn simd128(t: WasmSimd128, kind: Kind, input: &[f32], out: &mut [u8]) -> usize {
        let s16 = f32x4_splat(S16);
        let s8 = f32x4_splat(S8);
        let tiny = f32x4_splat(TINY);
        let half = f32x4_splat(0.5);
        let (lo, hi, magic) = (f32x4_splat(-128.0), f32x4_splat(127.0), f32x4_splat(MAGIC));
        let sign = u8x16_splat(0x80);
        let load = |x: &[f32]| -> v128 { f32x4::from_slice(t, x).into() };
        let signed = |x: &[f32], s: v128| -> v128 {
            i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(load(x), s)))
        };
        // The integer of `v` in the low byte of the lanes (see above). The mask is applied
        // after the addition (NaN lanes become the bits of `+0`, whose low byte is 0 as
        // well): before it, LLVM turns the mask and the addition into a `v128.bitselect`
        // (`vpblendvb`).
        let byte = |v: v128| -> v128 {
            let c = f32x4_pmax(f32x4_pmin(v, hi), lo);
            v128_and(f32x4_add(c, magic), f32x4_eq(v, v))
        };
        let i8v = |x: &[f32]| -> v128 { byte(f32x4_mul(load(x), s8)) };
        // NaN stays NaN up to the mask, which gives 0.
        let u8v = |x: &[f32]| -> v128 {
            let y = f32x4_add(f32x4_mul(load(x), s8), tiny);
            let g = f32x4_floor(y);
            byte(f32x4_sub(g, v128_and(f32x4_eq(g, y), half)))
        };
        let store = |o: &mut [u8], q: v128| {
            let q: u8x16<_> = q.simd_into(t);
            q.store_slice(o);
        };
        // 16 floats to 16 bytes; a function of its own for each quantiser, so that the
        // choice of the format is not made per vector.
        #[inline(always)]
        fn bytes(i: &[f32], q: impl Fn(&[f32]) -> v128) -> v128 {
            let (ab, cd) = i.split_at(8);
            let (a, b) = ab.split_at(4);
            let (c, d) = cd.split_at(4);
            low_bytes(q(a), q(b), q(c), q(d))
        }
        // Four blocks of 16 floats written out (a loop over them stays a loop).
        #[inline(always)]
        fn four(i: &[f32; 64], o: &mut [u8; 64], unit: impl Fn(&[f32], &mut [u8])) {
            let (i, _) = i.as_chunks::<16>();
            let (o, _) = o.as_chunks_mut::<16>();
            if let ([i0, i1, i2, i3], [o0, o1, o2, o3]) = (i, o) {
                unit(i0, o0);
                unit(i1, o1);
                unit(i2, o2);
                unit(i3, o3);
            }
        }
        match kind {
            Kind::I16 => run(input, out, 8, 16, 8, |i, o| {
                let (a, b) = i.split_at(4);
                store(o, i16x8_narrow_i32x4(signed(a, s16), signed(b, s16)));
            }),
            // Four blocks of 16 floats per iteration in the loop of `groups2`, whose offsets
            // fold into the loads and stores, then single blocks.
            Kind::I8 => {
                let unit = |i: &[f32], o: &mut [u8]| store(o, bytes(i, i8v));
                let done = crate::util::groups2::<_, _, 64, 64>(input, out, |i, o| {
                    four(i, o, unit);
                }) * 64;
                let (_, ir) = input.split_at(done.min(input.len()));
                let (_, or) = out.split_at_mut(done.min(out.len()));
                done + run(ir, or, 16, 16, 1, unit)
            }
            Kind::U8 => {
                let unit = |i: &[f32], o: &mut [u8]| store(o, v128_xor(bytes(i, u8v), sign));
                let done = crate::util::groups2::<_, _, 64, 64>(input, out, |i, o| {
                    four(i, o, unit);
                }) * 64;
                let (_, ir) = input.split_at(done.min(input.len()));
                let (_, or) = out.split_at_mut(done.min(out.len()));
                done + run(ir, or, 16, 16, 1, unit)
            }
        }
    }
);
