use crate::generic::stereo::blocks;
use core::arch::x86_64::{
    _mm_madd_epi16, _mm_packs_epi32, _mm_set1_epi32, _mm_unpackhi_epi16, _mm_unpacklo_epi16,
    _mm256_madd_epi16, _mm256_packs_epi32, _mm256_set1_epi32, _mm256_unpackhi_epi16,
    _mm256_unpacklo_epi16, _mm512_madd_epi16, _mm512_packs_epi32, _mm512_set1_epi32,
    _mm512_unpackhi_epi16, _mm512_unpacklo_epi16,
};
use fearless_simd::prelude::*;
use fearless_simd::{i16x8, i16x16, i16x32};

/// The pairs `(1, 2)` and `(1, -2)` as 32-bit lanes: `pmaddwd` with `(s, d)` is `s + 2 d`
/// and `s - 2 d`.
const PLUS: i32 = 0x0002_0001;
const MINUS: i32 = 0xFFFE_0001_u32 as i32;

use core::arch::x86_64::{
    _mm_add_ps, _mm_shuffle_ps, _mm_sub_ps, _mm_unpackhi_ps, _mm_unpacklo_ps, _mm256_add_ps,
    _mm256_shuffle_ps, _mm256_sub_ps, _mm256_unpackhi_ps, _mm256_unpacklo_ps, _mm512_add_ps,
    _mm512_shuffle_ps, _mm512_sub_ps, _mm512_unpackhi_ps, _mm512_unpacklo_ps,
};
use fearless_simd::{f32x4, f32x8, f32x16};

/// `C32`: the shuffles work within 128-bit lanes. `shufps` gives `s` from the even and `d`
/// from the odd floats of the lane of both inputs, so `s` holds the pairs 0 and 1 of `a` and
/// of `b` in every lane; the unpacks of `l` and `r` in the same lane order give the pairs of
/// `a` (low) and of `b` (high) again. No cross-lane permutation is needed, as the arithmetic
/// acts on every lane alike.
macro_rules! level_f32 {
    ($name:ident, $tok:ident, $vec:ident, $v:literal, $shuf:ident, $add:ident, $sub:ident,
     $lo:ident, $hi:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $tok, input: &[f32], out: &mut [f32]) -> usize {
                let pair = |i: &[f32], o: &mut [f32]| {
                    let (a, b) = i.split_at($v);
                    let a = $vec::from_slice(t, a).into();
                    let b = $vec::from_slice(t, b).into();
                    let s = $shuf::<0x88>(a, b);
                    let d = $shuf::<0xDD>(a, b);
                    let d2 = $add(d, d);
                    let (l, r) = ($add(s, d2), $sub(s, d2));
                    let (oa, ob) = o.split_at_mut($v);
                    $vec::simd_from(t, $lo(l, r)).store_slice(oa);
                    $vec::simd_from(t, $hi(l, r)).store_slice(ob);
                };
                // Two pairs per iteration (the compiler of the run-time dispatch build does
                // not unroll), then the pair that may remain.
                let n = blocks!(f32, input, out, 4 * $v, |i, o| {
                    let ((i0, i1), (o0, o1)) = (i.split_at(2 * $v), o.split_at_mut(2 * $v));
                    pair(i0, o0);
                    pair(i1, o1);
                });
                let rest = (input.get(n..), out.get_mut(n..));
                let (Some(ri), Some(ro)) = rest else {
                    return n;
                };
                n + blocks!(f32, ri, ro, 2 * $v, |i, o| {
                    pair(i, o);
                })
            }
        );
    };
}

level_f32!(
    matrix_f32_sse2,
    Sse2,
    f32x4,
    4,
    _mm_shuffle_ps,
    _mm_add_ps,
    _mm_sub_ps,
    _mm_unpacklo_ps,
    _mm_unpackhi_ps
);
level_f32!(
    matrix_f32_avx2,
    Avx2,
    f32x8,
    8,
    _mm256_shuffle_ps,
    _mm256_add_ps,
    _mm256_sub_ps,
    _mm256_unpacklo_ps,
    _mm256_unpackhi_ps
);
level_f32!(
    matrix_f32_avx512,
    Avx512,
    f32x16,
    16,
    _mm512_shuffle_ps,
    _mm512_add_ps,
    _mm512_sub_ps,
    _mm512_unpacklo_ps,
    _mm512_unpackhi_ps
);

macro_rules! level {
    ($name:ident, $tok:ident, $vec:ident, $v:literal, $set1:ident, $madd:ident,
     $packs:ident, $lo:ident, $hi:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $tok, input: &[i16], out: &mut [i16]) -> usize {
                let (cp, cm) = ($set1(PLUS), $set1(MINUS));
                let pair = |i: &[i16], o: &mut [i16]| {
                    let (a, b) = i.split_at($v);
                    let a = $vec::from_slice(t, a).into();
                    let b = $vec::from_slice(t, b).into();
                    let l = $packs($madd(a, cp), $madd(b, cp));
                    let r = $packs($madd(a, cm), $madd(b, cm));
                    let (oa, ob) = o.split_at_mut($v);
                    $vec::simd_from(t, $lo(l, r)).store_slice(oa);
                    $vec::simd_from(t, $hi(l, r)).store_slice(ob);
                };
                // Two pairs per iteration, then the pair that may remain (see `level_f32`).
                let n = blocks!(input, out, 4 * $v, |i, o| {
                    let ((i0, i1), (o0, o1)) = (i.split_at(2 * $v), o.split_at_mut(2 * $v));
                    pair(i0, o0);
                    pair(i1, o1);
                });
                let rest = (input.get(n..), out.get_mut(n..));
                let (Some(ri), Some(ro)) = rest else {
                    return n;
                };
                n + blocks!(ri, ro, 2 * $v, |i, o| {
                    pair(i, o);
                })
            }
        );
    };
}

level!(
    matrix_sse2,
    Sse2,
    i16x8,
    8,
    _mm_set1_epi32,
    _mm_madd_epi16,
    _mm_packs_epi32,
    _mm_unpacklo_epi16,
    _mm_unpackhi_epi16
);
level!(
    matrix_avx2,
    Avx2,
    i16x16,
    16,
    _mm256_set1_epi32,
    _mm256_madd_epi16,
    _mm256_packs_epi32,
    _mm256_unpacklo_epi16,
    _mm256_unpackhi_epi16
);
level!(
    matrix_avx512,
    Avx512,
    i16x32,
    32,
    _mm512_set1_epi32,
    _mm512_madd_epi16,
    _mm512_packs_epi32,
    _mm512_unpacklo_epi16,
    _mm512_unpackhi_epi16
);
