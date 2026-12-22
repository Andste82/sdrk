//! The `CQ15` path of SIMD128: the `pmaddwd` form of the x86 paths with `i32x4.dot_i16x8_s`
//! and the saturating `i16x8.narrow_i32x4_s`. The oscillator comes from the entry table with
//! `nco-tables` and from `COS_Q15` itself without (the backend built without the facade).

use core::arch::wasm32::{
    i8x16_shuffle, i16x8_narrow_i32x4, i32x4_add, i32x4_dot_i16x8, i32x4_shr, i32x4_splat, u32x4,
    v128, v128_xor,
};
#[cfg(not(feature = "nco-tables"))]
use core::arch::wasm32::{
    i16x8_add, i16x8_q15mulr_sat, i16x8_sub, i32x4_shl, u32x4_shr, u32x4_splat, v128_and, v128_or,
};

use fearless_simd::{i16x8, prelude::*};

use crate::generic::mix::{q15_vectors, ramp};
#[cfg(feature = "nco-tables")]
use crate::wasm32::table::cos_sin_q15_x4;
#[cfg(not(feature = "nco-tables"))]
use sdrk_core::tables::COS_Q15;

/// `(cos, sin)` as a `CQ15` pair per lane of four phases from `COS_Q15`, bit-exact with
/// the scalar: each neighbour pair `COS_Q15[i], COS_Q15[i + 1]` is one 32-bit load, and
/// `a + round_shift((b - a) f15, 15)` is `i16x8.q15mulr_sat_s` (see `table`).
///
/// The table indices come from the phases `q` of the lanes in general registers
/// (K-rotate-5): Cranelift lowers each `u32x4.extract_lane` to a `pextrd`, two micro-ops on the
/// ports of the vector loads on Zen, eight per vector.
#[cfg(not(feature = "nco-tables"))]
#[inline(always)]
fn cos_sin_q15_x4(p: v128, q: [u32; 4]) -> v128 {
    let base = COS_Q15.as_ptr();
    // SAFETY: `i = q >> 20` is at most 4095, so the two values `i` and `i + 1` that the
    // unaligned 32-bit load reads are inside the 4097 entries of the table.
    let pair = |i: u32| unsafe { core::ptr::read_unaligned(base.add(i as usize).cast::<u32>()) };
    let lanes = |off: u32| {
        let [q0, q1, q2, q3] = q.map(|q| q.wrapping_sub(off) >> 20);
        u32x4(pair(q0), pair(q1), pair(q2), pair(q3))
    };
    let (c, s) = (lanes(0), lanes(1 << 30));
    // [a_c a_s] and [b_c b_s] per sample.
    let a = i8x16_shuffle::<0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13, 28, 29>(c, s);
    let b = i8x16_shuffle::<2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31>(c, s);
    let f = v128_and(u32x4_shr(p, 5), u32x4_splat(0x7FFF));
    let f = v128_or(f, i32x4_shl(f, 16));
    i16x8_add(a, i16x8_q15mulr_sat(i16x8_sub(b, a), f))
}

fearless_simd::kernel!(
    pub(crate) fn rotate_simd128(t: WasmSimd128, phase: u32, inc: u32, x: &[i16], y: &mut [i16]) {
        let [p0, p1, p2, p3] = ramp::<4>(phase, inc);
        let mut p = u32x4(p0, p1, p2, p3);
        let step = i32x4_splat(inc.wrapping_mul(4) as i32);
        let round = i32x4_splat(1 << 14);
        let not_sin = i32x4_splat(!0xFFFF);
        #[cfg(not(feature = "nco-tables"))]
        let mut q = [p0, p1, p2, p3];
        q15_vectors::<8>(x, y, |xv, yv| {
            let x: v128 = i16x8::from_slice(t, xv).into();
            #[cfg(not(feature = "nco-tables"))]
            let cs = cos_sin_q15_x4(p, q);
            #[cfg(feature = "nco-tables")]
            let cs = cos_sin_q15_x4(p);
            let sc = i8x16_shuffle::<2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13>(cs, cs);
            let re = i32x4_add(
                i32x4_dot_i16x8(x, v128_xor(cs, not_sin)),
                i32x4_add(i32x4_shr(x, 16), round),
            );
            let im = i32x4_add(i32x4_dot_i16x8(x, sc), round);
            let v = i16x8_narrow_i32x4(i32x4_shr(re, 15), i32x4_shr(im, 15));
            let v = i8x16_shuffle::<0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15>(v, v);
            i16x8::simd_from(t, v).store_slice(yv);
            p = i32x4_add(p, step);
            #[cfg(not(feature = "nco-tables"))]
            {
                q = q.map(|q| q.wrapping_add(inc.wrapping_mul(4)));
            }
        });
    }
);
