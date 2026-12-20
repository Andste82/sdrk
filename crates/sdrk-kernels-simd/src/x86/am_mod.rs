use core::arch::x86_64::{
    __m128, __m256, __m512, _CMP_ORD_Q, _mm_add_ps, _mm_adds_epi16, _mm_and_ps, _mm_cmpord_ps,
    _mm_max_ps, _mm_min_ps, _mm_mul_ps, _mm_mulhrs_epi16, _mm_set1_epi16, _mm_set1_ps,
    _mm_setzero_ps, _mm_setzero_si128, _mm_unpackhi_epi16, _mm_unpackhi_ps, _mm_unpacklo_epi16,
    _mm_unpacklo_ps, _mm256_add_ps, _mm256_adds_epi16, _mm256_and_ps, _mm256_castps256_ps128,
    _mm256_castsi256_si128, _mm256_cmp_ps, _mm256_cvtepu16_epi32, _mm256_extractf128_ps,
    _mm256_extracti128_si256, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_mulhrs_epi16,
    _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps, _mm256_unpackhi_ps, _mm256_unpacklo_ps,
    _mm512_add_ps, _mm512_cmp_ps_mask, _mm512_maskz_mul_ps, _mm512_maskz_permutexvar_ps,
    _mm512_mul_ps, _mm512_range_ps, _mm512_set1_ps, _mm512_setr_epi32,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x8, f32x16, i16x8, i16x16};

use crate::generic::am_mod::blocks;
use crate::util::mulhrs_sse2;

/// `$body` with `$i` the blocks of `$v` input values and `$o` the blocks of `2 $v` output
/// floats, in groups of `$u` blocks per iteration of the loop (whole groups only);
/// evaluates to the number of samples done (a multiple of `$u $v`).
macro_rules! groups {
    ($input:expr, $out:expr, $v:literal, $u:literal, |$i:ident, $o:ident| $body:block) => {{
        let (input, out): (&[f32], &mut [[f32; 2]]) = ($input, $out);
        let (ig, _) = input.as_chunks::<{ $u * $v }>();
        let (og, _) = out.as_flattened_mut().as_chunks_mut::<{ 2 * $u * $v }>();
        let n = ig.len().min(og.len());
        for (ig, og) in ig.iter().zip(og) {
            let (ib, _) = ig.as_chunks::<$v>();
            let (ob, _) = og.as_chunks_mut::<{ 2 * $v }>();
            for ($i, $o) in ib.iter().zip(ob) $body
        }
        n * $u * $v
    }};
}

/// The `C32` value of the vector `$x` (`$and` to `$add` the intrinsics of its width),
/// `carrier (1 + depth x')` with `x'` the input clamped to `[-1, 1]` and NaN masked to `+0`
/// (`$keep` is `cmpordps` of `x` with itself; the `and` after `maxps` and `minps`, which give
/// the clamp on every value that is not NaN), the products and the sum without fusion: the
/// operations of the scalar in its order.
macro_rules! am {
    ($x:expr, $keep:expr, $dv:expr, $cv:expr, $lo:expr, $one:expr, $and:ident, $min:ident, $max:ident, $mul:ident, $add:ident) => {{
        let c = $and($min($max($x, $lo), $one), $keep);
        $mul($add($mul(c, $dv), $one), $cv)
    }};
}

/// `C32` at SSE2 and SSE4.2 (O9, D3645): four samples per vector in the layout of the
/// input ([`am!`]), the pairs `(re, 0)` by `unpcklps` / `unpckhps` with zero, in groups of
/// four vectors per iteration of the loop. The input of the NaN mask is a second load of
/// the same values, through a view of the input that the compiler cannot relate to it
/// (`black_box`): from one load the two-operand `cmpordps` needs a copy of `x`, and a load
/// costs no vector port where the copy takes one of the three that the eleven operations
/// per vector share on `skylake`.
macro_rules! am_c32_sse {
    ($name:ident, $token:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(
                t: $token,
                carrier: f32,
                depth: f32,
                input: &[f32],
                out: &mut [[f32; 2]],
            ) -> usize {
                let (dv, cv, zero) = (_mm_set1_ps(depth), _mm_set1_ps(carrier), _mm_setzero_ps());
                let (lo, one) = (_mm_set1_ps(-1.0), _mm_set1_ps(1.0));
                let again: &[f32] = core::hint::black_box(input);
                let (ig, _) = input.as_chunks::<16>();
                let (ag, _) = again.as_chunks::<16>();
                let (og, _) = out.as_flattened_mut().as_chunks_mut::<32>();
                let n = ig.len().min(ag.len()).min(og.len());
                for ((ig, ag), og) in ig.iter().zip(ag).zip(og) {
                    let (ib, _) = ig.as_chunks::<4>();
                    let (ab, _) = ag.as_chunks::<4>();
                    let (ob, _) = og.as_chunks_mut::<8>();
                    for ((i, a), o) in ib.iter().zip(ab).zip(ob) {
                        let x: __m128 = f32x4::from_slice(t, i).into();
                        let y: __m128 = f32x4::from_slice(t, a).into();
                        let re = am!(
                            x,
                            _mm_cmpord_ps(y, y),
                            dv,
                            cv,
                            lo,
                            one,
                            _mm_and_ps,
                            _mm_min_ps,
                            _mm_max_ps,
                            _mm_mul_ps,
                            _mm_add_ps
                        );
                        let (o0, o1) = o.split_at_mut(4);
                        f32x4::simd_from(t, _mm_unpacklo_ps(re, zero)).store_slice(o0);
                        f32x4::simd_from(t, _mm_unpackhi_ps(re, zero)).store_slice(o1);
                    }
                }
                16 * n
            }
        );
    };
}
am_c32_sse!(am_c32_sse2, Sse2);
am_c32_sse!(am_c32_sse4_2, Sse4_2);

/// The pairs `(re, 0)` of the eight values of `$re` into `$o` (16 floats): `vunpcklps` /
/// `vunpckhps` with zero give the pairs of samples 0, 1, 4, 5 and 2, 3, 6, 7, whose
/// 128-bit halves are stored where they belong (`vmovups` of the low halves,
/// `vextractf128` to memory of the high ones). Two shuffles and four 128-bit stores per
/// eight samples instead of the three shuffles (`vextracti128`, two `vpmovzxdq`) of the
/// compiled scalar loop. `$k` is 4, the distance of the halves in floats, read once per
/// call through `black_box` (see [`am_c32_avx2`]): with constant offsets LLVM merges the
/// four stores into two 256-bit stores and rebuilds them with `vinsertf128` and
/// `vperm2f128`, four shuffles on the one shuffle port of `alderlake`.
macro_rules! pairs8 {
    ($t:expr, $re:expr, $o:expr, $k:expr) => {{
        let (re, zero, k) = ($re, _mm256_setzero_ps(), $k);
        let (a, b) = (_mm256_unpacklo_ps(re, zero), _mm256_unpackhi_ps(re, zero));
        let o: &mut [f32; 16] = $o;
        let store = |o: &mut [f32], v: __m128| {
            if let Some(o) = o.get_mut(..4) {
                f32x4::simd_from($t, v).store_slice(o);
            }
        };
        store(&mut o[..], _mm256_castps256_ps128(a));
        store(
            o.get_mut(k..).unwrap_or_default(),
            _mm256_castps256_ps128(b),
        );
        store(
            o.get_mut(2 * k..).unwrap_or_default(),
            _mm256_extractf128_ps::<1>(a),
        );
        store(
            o.get_mut(3 * k..).unwrap_or_default(),
            _mm256_extractf128_ps::<1>(b),
        );
    }};
}

fearless_simd::kernel!(
    /// `C32` at AVX2 (O9, D3645): the operations of [`am!`] on eight samples, the pairs by
    /// [`pairs8!`], in groups of four vectors per iteration of the loop.
    pub(crate) fn am_c32_avx2(
        t: Avx2,
        carrier: f32,
        depth: f32,
        input: &[f32],
        out: &mut [[f32; 2]],
    ) -> usize {
        let (dv, cv) = (_mm256_set1_ps(depth), _mm256_set1_ps(carrier));
        let (lo, one) = (_mm256_set1_ps(-1.0), _mm256_set1_ps(1.0));
        // The distance of the 128-bit halves of the pairs, 4 floats, as a value the
        // compiler cannot see (see [`pairs8!`]); at most 4, so that the stores need no
        // bounds checks in the loop.
        let k = core::hint::black_box(4usize).min(4);
        groups!(input, out, 8, 4, |i, o| {
            let x: __m256 = f32x8::from_slice(t, i).into();
            let re = am!(
                x,
                _mm256_cmp_ps::<_CMP_ORD_Q>(x, x),
                dv,
                cv,
                lo,
                one,
                _mm256_and_ps,
                _mm256_min_ps,
                _mm256_max_ps,
                _mm256_mul_ps,
                _mm256_add_ps
            );
            pairs8!(t, re, o, k);
        })
    }
);

fearless_simd::kernel!(
    /// `C32` at AVX-512 (O9, D3645), sixteen samples per vector: the clamp in one
    /// `vrangeps` (imm 2: the smaller magnitude of `x` and 1 with the sign of `x`, which is
    /// `x` for `|x| <= 1` and `±1` beyond, the clamp of the scalar on every value that is
    /// not NaN), NaN masked by the zero mask of `cmpordps` on the product `depth x'`
    /// (`+0` there, as `depth · +0` of the scalar, so `1 + t` is 1 either way), the sum and
    /// the product with the carrier, and the pairs `(re, 0)` by two `vpermps` with the zero
    /// mask of the odd lanes (one shuffle per output vector, against the extraction and
    /// two `vpmovzxdq` per sixteen samples of the compiled scalar loop and its separate
    /// `maxps` and `minps`). Groups of two vectors per iteration of the loop.
    pub(crate) fn am_c32_avx512(
        t: Avx512,
        carrier: f32,
        depth: f32,
        input: &[f32],
        out: &mut [[f32; 2]],
    ) -> usize {
        let (dv, cv, one) = (
            _mm512_set1_ps(depth),
            _mm512_set1_ps(carrier),
            _mm512_set1_ps(1.0),
        );
        let lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        let hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
        groups!(input, out, 16, 2, |i, o| {
            let x: __m512 = f32x16::from_slice(t, i).into();
            let keep = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(x, x);
            let c = _mm512_range_ps::<2>(x, one);
            let re = _mm512_mul_ps(_mm512_add_ps(_mm512_maskz_mul_ps(keep, c, dv), one), cv);
            let (o0, o1) = o.split_at_mut(16);
            f32x16::simd_from(t, _mm512_maskz_permutexvar_ps(0x5555, lo, re)).store_slice(o0);
            f32x16::simd_from(t, _mm512_maskz_permutexvar_ps(0x5555, hi, re)).store_slice(o1);
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn sse4_2(t: Sse4_2, c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) -> usize {
        let (cv, mv, zero) = (_mm_set1_epi16(c), _mm_set1_epi16(m), _mm_setzero_si128());
        blocks!(input, out, 8, |i, o| {
            let x = i16x8::from_slice(t, i).into();
            let r = _mm_mulhrs_epi16(_mm_mulhrs_epi16(x, mv), cv);
            let re = _mm_adds_epi16(r, cv);
            let (o0, o1) = o.as_flattened_mut().split_at_mut(8);
            i16x8::simd_from(t, _mm_unpacklo_epi16(re, zero)).store_slice(o0);
            i16x8::simd_from(t, _mm_unpackhi_epi16(re, zero)).store_slice(o1);
        })
    }
);

fearless_simd::kernel!(
    /// [`sse4_2`] with `pmulhrsw` in SSE2 instructions ([`mulhrs_sse2!`], decision D3008).
    pub(crate) fn sse2(t: Sse2, c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) -> usize {
        let (cv, mv, zero) = (_mm_set1_epi16(c), _mm_set1_epi16(m), _mm_setzero_si128());
        blocks!(input, out, 8, |i, o| {
            let x = i16x8::from_slice(t, i).into();
            let r = mulhrs_sse2!(mulhrs_sse2!(x, mv), cv);
            let re = _mm_adds_epi16(r, cv);
            let (o0, o1) = o.as_flattened_mut().split_at_mut(8);
            i16x8::simd_from(t, _mm_unpacklo_epi16(re, zero)).store_slice(o0);
            i16x8::simd_from(t, _mm_unpackhi_epi16(re, zero)).store_slice(o1);
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn avx2(t: Avx2, c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) -> usize {
        let (cv, mv) = (_mm256_set1_epi16(c), _mm256_set1_epi16(m));
        blocks!(input, out, 16, |i, o| {
            let x = i16x16::from_slice(t, i).into();
            let r = _mm256_mulhrs_epi16(_mm256_mulhrs_epi16(x, mv), cv);
            let re = _mm256_adds_epi16(r, cv);
            let (o0, o1) = o.as_flattened_mut().split_at_mut(16);
            let lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(re));
            let hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(re));
            i16x16::simd_from(t, lo).store_slice(o0);
            i16x16::simd_from(t, hi).store_slice(o1);
        })
    }
);
