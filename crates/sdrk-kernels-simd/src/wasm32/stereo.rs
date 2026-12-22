//! SIMD128 (K-stereo_matrix-8): the form of the x86 paths in 128-bit vectors. Four pairs (eight samples)
//! per iteration in the loop of `groups2`, whose offsets fold into the loads and stores
//! (`crate::util::groups3`), then the pairs that remain one by one.

use core::arch::wasm32::{i16x8_narrow_i32x4, i16x8_shuffle, i32x4_dot_i16x8, i32x4_splat, v128};
use fearless_simd::i16x8;
use fearless_simd::prelude::*;

/// The pairs `(1, 2)` and `(1, -2)` as 32-bit lanes: the dot product with `(s, d)` is
/// `s + 2 d` and `s - 2 d`.
const PLUS: i32 = 0x0002_0001;
const MINUS: i32 = 0xFFFE_0001_u32 as i32;

fearless_simd::kernel!(
    pub(crate) fn matrix(t: WasmSimd128, input: &[i16], out: &mut [i16]) -> usize {
        let (cp, cm) = (i32x4_splat(PLUS), i32x4_splat(MINUS));
        // Eight samples (16 values) in two vectors.
        let pair = |i: &[i16], o: &mut [i16]| {
            let (a, b) = i.split_at(8);
            let a: v128 = i16x8::from_slice(t, a).into();
            let b: v128 = i16x8::from_slice(t, b).into();
            let l = i16x8_narrow_i32x4(i32x4_dot_i16x8(a, cp), i32x4_dot_i16x8(b, cp));
            let r = i16x8_narrow_i32x4(i32x4_dot_i16x8(a, cm), i32x4_dot_i16x8(b, cm));
            let (oa, ob) = o.split_at_mut(8);
            i16x8::simd_from(t, i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(l, r)).store_slice(oa);
            i16x8::simd_from(t, i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(l, r)).store_slice(ob);
        };
        let g = crate::util::groups2::<_, _, 64, 64>(input, out, |i, o| {
            for (i, o) in i.chunks_exact(16).zip(o.chunks_exact_mut(16)) {
                pair(i, o);
            }
        }) * 64;
        let (_, input) = input.split_at(g.min(input.len()));
        let (_, out) = out.split_at_mut(g.min(out.len()));
        let n = input.len().min(out.len()) / 16 * 16;
        let (ib, _) = input.split_at(n);
        let (ob, _) = out.split_at_mut(n);
        for (i, o) in ib.chunks_exact(16).zip(ob.chunks_exact_mut(16)) {
            pair(i, o);
        }
        g + n
    }
);
