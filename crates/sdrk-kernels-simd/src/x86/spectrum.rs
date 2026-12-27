//! `CQ15` with `pmaddwd`: `re*re + im*im` of a sample is one lane of the multiply-add of
//! adjacent pairs of `x * x`. The only sum that does not fit `i32` is `2^31` (both parts
//! `-32768`), which `pmaddwd` returns as `0x8000_0000`, the bits of the unsigned sum; so the
//! rounding and the shift run on unsigned lanes, and the signed saturating narrowing
//! (`packssdw`, `vpmovsdw`) applies the limit 32767.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256, __m256i, __m512, __m512i, _mm_add_epi16, _mm_add_epi32, _mm_adds_epi16,
    _mm_avg_epu16, _mm_cmpeq_epi16, _mm_cmpgt_epi32, _mm_cvtepi32_ps, _mm_cvtps_epi32,
    _mm_madd_epi16, _mm_max_epi16, _mm_min_ps, _mm_mulhi_epi16, _mm_mulhrs_epi16, _mm_mullo_epi16,
    _mm_packs_epi32, _mm_set1_epi16, _mm_set1_epi32, _mm_set1_ps, _mm_setzero_si128, _mm_sqrt_ps,
    _mm_srli_epi16, _mm_srli_epi32, _mm_sub_epi32, _mm_unpackhi_epi16, _mm_unpacklo_epi16,
    _mm_xor_si128, _mm256_add_epi32, _mm256_add_ps, _mm256_castpd_ps, _mm256_castps_pd,
    _mm256_cmpeq_epi16, _mm256_cmpgt_epi32, _mm256_cvtepi32_ps, _mm256_cvtps_epi32,
    _mm256_madd_epi16, _mm256_max_epi16, _mm256_min_ps, _mm256_mul_ps, _mm256_mulhrs_epi16,
    _mm256_packs_epi32, _mm256_permute4x64_epi64, _mm256_permute4x64_pd, _mm256_set1_epi16,
    _mm256_set1_epi32, _mm256_set1_ps, _mm256_shuffle_ps, _mm256_sqrt_ps, _mm256_srli_epi32,
    _mm256_sub_epi32, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16, _mm256_xor_si256,
    _mm512_add_epi16, _mm512_add_epi32, _mm512_add_ps, _mm512_cmpeq_epi16_mask,
    _mm512_cmpge_epi32_mask, _mm512_cmpgt_epi32_mask, _mm512_cvtepi32_ps, _mm512_cvtps_epi32,
    _mm512_cvtsepi32_epi16, _mm512_madd_epi16, _mm512_mask_add_epi32, _mm512_mask_mov_epi16,
    _mm512_mask_sub_epi32, _mm512_max_epi16, _mm512_max_epi32, _mm512_min_ps, _mm512_mul_ps,
    _mm512_mulhrs_epi16, _mm512_permutex2var_ps, _mm512_permutexvar_epi16, _mm512_set_epi16,
    _mm512_set1_epi16, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setr_epi32, _mm512_sqrt_ps,
    _mm512_srli_epi32, _mm512_sub_epi32,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x8, f32x16, i16x8, i16x16, i16x32};

use crate::generic::spectrum::{Split, UNROLL, split, steps, window_steps};

// `window` of `CQ15`: `pmulhrsw` (SSSE3) is `(x w + 2^14) >> 15` in 16 bits, the rounding of
// `q15_mul`. The one product outside the range is `(-32768)^2`, whose 32768 wraps to
// -32768; any other result is at least -32767 (`-32768 * 32767` gives -32767), so the
// lanes equal to -32768 are exactly those to saturate, and the XOR with the mask of the
// comparison turns them into 32767. Each weight is duplicated for the real and the
// imaginary part with the unpack instructions.

fearless_simd::kernel!(
    pub(crate) fn window_q15_sse4_2(t: Sse4_2, input: &[i16], out: &mut [i16], w: &[i16]) -> usize {
        let min = _mm_set1_epi16(i16::MIN);
        let mul = |x: &[i16], w: __m128i| -> __m128i {
            let x: __m128i = i16x8::from_slice(t, x).into();
            let r = _mm_mulhrs_epi16(x, w);
            _mm_xor_si128(r, _mm_cmpeq_epi16(r, min))
        };
        window_steps!(input, out, w, 8, |i, o, wv| {
            let wv: __m128i = i16x8::load_array_ref(t, wv).into();
            let (i0, i1) = i.split_at(8);
            let (o0, o1) = o.split_at_mut(8);
            i16x8::simd_from(t, mul(i0, _mm_unpacklo_epi16(wv, wv))).store_slice(o0);
            i16x8::simd_from(t, mul(i1, _mm_unpackhi_epi16(wv, wv))).store_slice(o1);
        })
    }
);

// SSE2 has no `pmulhrsw`: the product `P = 2^16 h + l` comes in its signed high half `h`
// (`pmulhw`) and its unsigned low half `l` (`pmullw`), and `(P + 2^14) >> 15` is
// `2 h + ((l + 2^14) >> 15)`, where the second term is `((l >> 14) + 1) >> 1`, the rounding
// average (`pavgw`) of `l >> 14` and 0. The doubling saturates (`paddsw`): `2 h` leaves the
// range only for `P = 2^30`, the product `(-32768)^2`, whose result saturates to 32767 (its
// low half is 0); every other sum stays in range.
fearless_simd::kernel!(
    pub(crate) fn window_q15_sse2(t: Sse2, input: &[i16], out: &mut [i16], w: &[i16]) -> usize {
        let zero = _mm_setzero_si128();
        let mul = |x: &[i16], w: __m128i| -> __m128i {
            let x: __m128i = i16x8::from_slice(t, x).into();
            let h = _mm_mulhi_epi16(x, w);
            let l = _mm_mullo_epi16(x, w);
            let round = _mm_avg_epu16(_mm_srli_epi16::<14>(l), zero);
            _mm_add_epi16(_mm_adds_epi16(h, h), round)
        };
        window_steps!(input, out, w, 8, |i, o, wv| {
            let wv: __m128i = i16x8::load_array_ref(t, wv).into();
            let (i0, i1) = i.split_at(8);
            let (o0, o1) = o.split_at_mut(8);
            i16x8::simd_from(t, mul(i0, _mm_unpacklo_epi16(wv, wv))).store_slice(o0);
            i16x8::simd_from(t, mul(i1, _mm_unpackhi_epi16(wv, wv))).store_slice(o1);
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn window_q15_avx2(t: Avx2, input: &[i16], out: &mut [i16], w: &[i16]) -> usize {
        let min = _mm256_set1_epi16(i16::MIN);
        let mul = |x: &[i16], w: __m256i| -> __m256i {
            let x: __m256i = i16x16::from_slice(t, x).into();
            let r = _mm256_mulhrs_epi16(x, w);
            _mm256_xor_si256(r, _mm256_cmpeq_epi16(r, min))
        };
        window_steps!(input, out, w, 16, |i, o, wv| {
            // `vpunpck*wd` work within the 128-bit halves: `vpermq` first puts the weights of
            // samples 0-3 and 8-11 into the low half, those of 4-7 and 12-15 into the high.
            let wv: __m256i = i16x16::load_array_ref(t, wv).into();
            let wv = _mm256_permute4x64_epi64::<0b11_01_10_00>(wv);
            let (i0, i1) = i.split_at(16);
            let (o0, o1) = o.split_at_mut(16);
            i16x16::simd_from(t, mul(i0, _mm256_unpacklo_epi16(wv, wv))).store_slice(o0);
            i16x16::simd_from(t, mul(i1, _mm256_unpackhi_epi16(wv, wv))).store_slice(o1);
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn window_q15_avx512(t: Avx512, input: &[i16], out: &mut [i16], w: &[i16]) -> usize {
        let min = _mm512_set1_epi16(i16::MIN);
        let max = _mm512_set1_epi16(i16::MAX);
        // The word indices `[0, 0, 1, 1, ..., 15, 15]` and `[16, 16, ..., 31, 31]`.
        let lo = _mm512_set_epi16(
            15, 15, 14, 14, 13, 13, 12, 12, 11, 11, 10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3,
            3, 2, 2, 1, 1, 0, 0,
        );
        let hi = _mm512_add_epi16(lo, _mm512_set1_epi16(16));
        let mul = |x: &[i16], w: __m512i| -> __m512i {
            let x: __m512i = i16x32::from_slice(t, x).into();
            let r = _mm512_mulhrs_epi16(x, w);
            _mm512_mask_mov_epi16(r, _mm512_cmpeq_epi16_mask(r, min), max)
        };
        window_steps!(input, out, w, 32, |i, o, wv| {
            let wv: __m512i = i16x32::load_array_ref(t, wv).into();
            let (i0, i1) = i.split_at(32);
            let (o0, o1) = o.split_at_mut(32);
            let w0 = _mm512_permutexvar_epi16(lo, wv);
            let w1 = _mm512_permutexvar_epi16(hi, wv);
            i16x32::simd_from(t, mul(i0, w0)).store_slice(o0);
            i16x32::simd_from(t, mul(i1, w1)).store_slice(o1);
        })
    }
);

/// The rounding term `2^14`.
const HALF: i32 = 1 << 14;

/// The 128-bit path, for a token of SSE2 or of SSE4.2 (which adds nothing it uses).
macro_rules! sse {
    ($name:ident, $token:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, input: &[i16], out: &mut [i16]) -> usize {
                macro_rules! sums {
                    ($x:expr) => {{
                        let x: __m128i = i16x8::from_slice(t, $x).into();
                        let sum = _mm_madd_epi16(x, x);
                        _mm_srli_epi32::<15>(_mm_add_epi32(sum, _mm_set1_epi32(HALF)))
                    }};
                }
                steps!(input, out, 8, UNROLL, |i, o| {
                    let (a, b) = i.split_at(8);
                    i16x8::simd_from(t, _mm_packs_epi32(sums!(a), sums!(b))).store_array(o);
                })
            }
        );
    };
}
sse!(mag_sq_q15_sse2, Sse2);
sse!(mag_sq_q15_sse4_2, Sse4_2);

mod mag_sq_avx2 {
    //! `mag_sq` of `C32` at AVX2: the parts unzipped with `vshufps` (0x88 the real parts,
    //! 0xDD the imaginary ones, within each 128-bit half), then squared and added, and the
    //! halves put in order with one `vpermpd`. The generic code adds the squares with
    //! `vhaddps`, whose two shuffle micro-ops and the `vpermpd` all run on port 5 of the
    //! `alderlake` model (0.38 against 0.32 cycles per sample of the scalar there); `vshufps`
    //! also runs on port 1. Unzipped after the products, LLVM folds the sum of the two
    //! shuffles back into `vhaddps`; unzipped before them, as at AVX-512, it keeps the
    //! shuffles (K-mag_sq-3). The square of the real parts comes between the two shuffles: LLVM keeps
    //! the order of the source, and with both shuffles first the `alderlake` model put them
    //! on the ports of the products (0.279 against 0.251 cycles per sample of the loop in
    //! `llvm-mca`; `znver3` 0.215 either way). The same `re * re + im * im`, so the same
    //! bits.

    use core::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_castpd_ps, _mm256_castps_pd, _mm256_mul_ps,
        _mm256_permute4x64_pd, _mm256_shuffle_ps,
    };
    use fearless_simd::f32x8;
    use fearless_simd::prelude::*;

    use crate::generic::spectrum::{Split, UNROLL, split, steps};

    fearless_simd::kernel!(
        pub(crate) fn mag_sq_f32_avx2(t: Avx2, input: &[f32], out: &mut [f32]) -> usize {
            steps!(input, out, 8, UNROLL, |i, o| {
                let (a, b) = i.split_at(8);
                let a: __m256 = f32x8::from_slice(t, a).into();
                let b: __m256 = f32x8::from_slice(t, b).into();
                let re = _mm256_shuffle_ps::<0x88>(a, b);
                let re2 = _mm256_mul_ps(re, re);
                let im = _mm256_shuffle_ps::<0xdd>(a, b);
                let sum = _mm256_add_ps(re2, _mm256_mul_ps(im, im));
                let sum = _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(
                    _mm256_castps_pd(sum),
                ));
                f32x8::simd_from(t, sum).store_array(o);
            })
        }
    );
}
pub(crate) use mag_sq_avx2::mag_sq_f32_avx2;

/// The `C32` samples of one step of [`mag_sq_f32_avx512`].
const MAG_SQ_AVX512_STEP: usize = 32;

/// Steps per block of [`mag_sq_f32_avx512`].
const MAG_SQ_AVX512_UNROLL: usize = 4;

fearless_simd::kernel!(
    /// `mag_sq` of `C32` at AVX-512 (K-mag_sq-4): each step of 32 samples takes the first 16
    /// in 512-bit registers and the other 16 in the AVX2 form of 256-bit registers, so that
    /// the two forms share the ports of both core models. The 512-bit half unzips the parts
    /// with two `vpermt2ps` / `vpermi2ps` whose second source is a load folded into the
    /// permutation: the second vector of the samples comes once from `input` and once from a
    /// view of it that the compiler cannot relate to it (`black_box`), as in `am_c32_sse`;
    /// from one load both permutations take it from a register, and the `znver4` model
    /// charges a 512-bit load that is not folded to its floating-point pipes. The 256-bit
    /// half unzips with `vshufps` (0x88 the real parts, 0xDD the imaginary ones, within each
    /// 128-bit half), squares and adds, and puts the halves in order with one `vpermpd`. The
    /// same `re * re + im * im` in every lane, so the same bits. Returns the number of
    /// samples done.
    pub(crate) fn mag_sq_f32_avx512(t: Avx512, input: &[f32], out: &mut [f32]) -> usize {
        const S: usize = MAG_SQ_AVX512_STEP;
        let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        let again: &[f32] = core::hint::black_box(input);
        let step = |i: &[f32; 2 * S], a: &[f32; 2 * S], o: &mut [f32; S]| {
            let (i, _) = i.as_chunks::<16>();
            let (a, _) = a.as_chunks::<16>();
            let (o, _) = o.as_chunks_mut::<16>();
            if let ([i0, i1, i2, i3], [_, a1, _, _], [o0, o1]) = (i, a, o) {
                let x: __m512 = f32x16::from_slice(t, i0).into();
                let re = _mm512_permutex2var_ps(x, even, f32x16::from_slice(t, i1).into());
                let im = _mm512_permutex2var_ps(x, odd, f32x16::from_slice(t, a1).into());
                let sum = _mm512_add_ps(_mm512_mul_ps(re, re), _mm512_mul_ps(im, im));
                f32x16::simd_from(t, sum).store_array(o0);
                let (o2, o3) = o1.split_at_mut(8);
                for (i, o) in [(i2, o2), (i3, o3)] {
                    let (lo, hi) = i.split_at(8);
                    let a: __m256 = f32x8::from_slice(t, lo).into();
                    let b: __m256 = f32x8::from_slice(t, hi).into();
                    let re = _mm256_shuffle_ps::<0x88>(a, b);
                    let im = _mm256_shuffle_ps::<0xdd>(a, b);
                    let sum = _mm256_add_ps(_mm256_mul_ps(re, re), _mm256_mul_ps(im, im));
                    let sum = _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(
                        _mm256_castps_pd(sum),
                    ));
                    f32x8::simd_from(t, sum).store_slice(o);
                }
            }
        };
        let n = out.len().min(input.len() / 2).min(again.len() / 2) / S;
        let (ig, _) = input.as_chunks::<{ 2 * S }>();
        let (ag, _) = again.as_chunks::<{ 2 * S }>();
        let (og, _) = out.as_chunks_mut::<S>();
        let (ig, ag, og) = (
            ig.get(..n).unwrap_or_default(),
            ag.get(..n).unwrap_or_default(),
            og.get_mut(..n).unwrap_or_default(),
        );
        let (ib, ir) = ig.as_chunks::<MAG_SQ_AVX512_UNROLL>();
        let (ab, ar) = ag.as_chunks::<MAG_SQ_AVX512_UNROLL>();
        let (ob, or) = og.as_chunks_mut::<MAG_SQ_AVX512_UNROLL>();
        for ((i, a), o) in ib.iter().zip(ab).zip(ob) {
            for ((i, a), o) in i.iter().zip(a).zip(o) {
                step(i, a, o);
            }
        }
        for ((i, a), o) in ir.iter().zip(ar).zip(or) {
            step(i, a, o);
        }
        S * n
    }
);

fearless_simd::kernel!(
    pub(crate) fn mag_sq_q15_avx2(t: Avx2, input: &[i16], out: &mut [i16]) -> usize {
        macro_rules! sums {
            ($x:expr) => {{
                let x: __m256i = i16x16::from_slice(t, $x).into();
                let sum = _mm256_madd_epi16(x, x);
                _mm256_srli_epi32::<15>(_mm256_add_epi32(sum, _mm256_set1_epi32(HALF)))
            }};
        }
        steps!(input, out, 16, UNROLL, |i, o| {
            let (a, b) = i.split_at(16);
            // `vpackssdw` packs within the 128-bit halves; `vpermq` restores the order.
            let packed = _mm256_packs_epi32(sums!(a), sums!(b));
            let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
            i16x16::simd_from(t, packed).store_array(o);
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn mag_sq_q15_avx512(t: Avx512, input: &[i16], out: &mut [i16]) -> usize {
        // One vector per step: `vpmovsdw` narrows a single vector, so no pairs are needed.
        steps!(input, out, 16, UNROLL, |i, o| {
            let x: __m512i = i16x32::load_array_ref(t, i).into();
            let sum = _mm512_madd_epi16(x, x);
            let sum = _mm512_srli_epi32::<15>(_mm512_add_epi32(sum, _mm512_set1_epi32(HALF)));
            i16x16::simd_from(t, _mm512_cvtsepi32_epi16(sum)).store_array(o);
        })
    }
);

// `mag` of `CQ15`: the rounded root `y` of `s = re*re + im*im`, the smallest `y` with
// `y (y + 1) >= s`, from a single-precision root and a correction of at most one step in
// each direction (see `root_q15` for the bound of the error of the estimate). The products
// come from `pmaddwd` as well: `s` from the samples, and `y * y` from the lanes of `y`,
// whose high 16 bits are zero (`y <= 32768`, and `(-32768)^2` is exact).
//
// The input is limited to `-32767` first: a sample with a part of `-32768` has a magnitude
// of at least 32768 and so saturates, as it does with `-32767`, and the largest sum
// `2 * 32767^2` then fits a signed lane (SSE2 has no unsigned minimum). The root is limited
// to 32768 (`minps`) so that `y * y` fits too; above it the output saturates anyway: `y`
// ends at 32768 at the least, and the saturating narrowing gives 32767. The one result
// below zero is `-1` for `s = 0` (the correction steps down from 0); a maximum with 0 after
// the narrowing restores it.

/// The path for the 128-bit vectors, for a token of SSE2 or of SSE4.2 (which adds nothing it
/// uses).
macro_rules! sse_mag {
    ($name:ident, $token:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, input: &[i16], out: &mut [i16]) -> usize {
                // A closure, not a macro: the four expansions of the arithmetic (two vectors
                // per step, two loops) would exceed the stack frame the lint allows. It
                // inherits the target features of the function and is inlined.
                let roots = |x: &[i16]| -> __m128i {
                    {
                        let x: __m128i = i16x8::from_slice(t, x).into();
                        let x = _mm_max_epi16(x, _mm_set1_epi16(-32767));
                        let s = _mm_madd_epi16(x, x);
                        let r = _mm_sqrt_ps(_mm_cvtepi32_ps(s));
                        let y = _mm_cvtps_epi32(_mm_min_ps(r, _mm_set1_ps(32768.0)));
                        let yy = _mm_madd_epi16(y, y);
                        // Too small where `y (y + 1) < s`, too large where
                        // `(y - 1) y >= s`, that is `y (y - 1) + 1 > s`; -1 where true.
                        let up = _mm_cmpgt_epi32(s, _mm_add_epi32(yy, y));
                        let one = _mm_set1_epi32(1);
                        let down = _mm_cmpgt_epi32(_mm_add_epi32(yy, _mm_sub_epi32(one, y)), s);
                        _mm_add_epi32(_mm_sub_epi32(y, up), down)
                    }
                };
                steps!(input, out, 8, UNROLL, |i, o| {
                    let (a, b) = i.split_at(8);
                    let packed = _mm_packs_epi32(roots(a), roots(b));
                    i16x8::simd_from(t, _mm_max_epi16(packed, _mm_set1_epi16(0))).store_array(o);
                })
            }
        );
    };
}
sse_mag!(mag_q15_sse2, Sse2);
sse_mag!(mag_q15_sse4_2, Sse4_2);

fearless_simd::kernel!(
    pub(crate) fn mag_q15_avx2(t: Avx2, input: &[i16], out: &mut [i16]) -> usize {
        // A closure, not a macro (see the 128-bit path).
        let roots = |x: &[i16]| -> __m256i {
            {
                let x: __m256i = i16x16::from_slice(t, x).into();
                let x = _mm256_max_epi16(x, _mm256_set1_epi16(-32767));
                let s = _mm256_madd_epi16(x, x);
                let r = _mm256_sqrt_ps(_mm256_cvtepi32_ps(s));
                let y = _mm256_cvtps_epi32(_mm256_min_ps(r, _mm256_set1_ps(32768.0)));
                let yy = _mm256_madd_epi16(y, y);
                let up = _mm256_cmpgt_epi32(s, _mm256_add_epi32(yy, y));
                let one = _mm256_set1_epi32(1);
                let down = _mm256_cmpgt_epi32(_mm256_add_epi32(yy, _mm256_sub_epi32(one, y)), s);
                _mm256_add_epi32(_mm256_sub_epi32(y, up), down)
            }
        };
        steps!(input, out, 16, UNROLL, |i, o| {
            let (a, b) = i.split_at(16);
            // `vpackssdw` packs within the 128-bit halves; `vpermq` restores the order.
            let packed = _mm256_packs_epi32(roots(a), roots(b));
            let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
            i16x16::simd_from(t, _mm256_max_epi16(packed, _mm256_set1_epi16(0))).store_array(o);
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn mag_q15_avx512(t: Avx512, input: &[i16], out: &mut [i16]) -> usize {
        // A closure, not inline code (see the 128-bit path).
        let roots = |i: &[i16; 32]| -> __m512i {
            let x: __m512i = i16x32::load_array_ref(t, i).into();
            let x = _mm512_max_epi16(x, _mm512_set1_epi16(-32767));
            let s = _mm512_madd_epi16(x, x);
            let r = _mm512_sqrt_ps(_mm512_cvtepi32_ps(s));
            let y = _mm512_cvtps_epi32(_mm512_min_ps(r, _mm512_set1_ps(32768.0)));
            let yy = _mm512_madd_epi16(y, y);
            // The masks of the corrections: one up where `y (y + 1) < s`, one down where
            // `(y - 1) y >= s`.
            let one = _mm512_set1_epi32(1);
            let up = _mm512_cmpgt_epi32_mask(s, _mm512_add_epi32(yy, y));
            let down = _mm512_cmpge_epi32_mask(_mm512_sub_epi32(yy, y), s);
            let y = _mm512_mask_add_epi32(y, up, y, one);
            let y = _mm512_mask_sub_epi32(y, down, y, one);
            // `-1` for `s = 0`; the signed saturating narrowing gives 32767 above.
            _mm512_max_epi32(y, _mm512_set1_epi32(0))
        };
        // One vector per step: `vpmovsdw` narrows a single vector, so no pairs are needed.
        steps!(input, out, 16, UNROLL, |i, o| {
            let y = roots(i);
            i16x16::simd_from(t, _mm512_cvtsepi32_epi16(y)).store_array(o);
        })
    }
);
