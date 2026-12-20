//! The level-specific lookups of x86: whole vectors of phases in, interleaved `(cos, sin)`
//! out. Every helper is compiled with the features of its level and inlined into the kernels
//! of that level.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128, __m128i, __m256i, __m512, __m512i, _mm_add_epi16, _mm_add_ps, _mm_and_si128,
    _mm_castpd_ps, _mm_castps_pd, _mm_castps_si128, _mm_castsi128_ps, _mm_cvtepi32_ps,
    _mm_cvtsi128_si32, _mm_extract_epi32, _mm_madd_epi16, _mm_mul_ps, _mm_mulhrs_epi16,
    _mm_or_si128, _mm_packs_epi32, _mm_set_epi64x, _mm_set1_epi16, _mm_set1_epi32, _mm_setr_epi8,
    _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_shuffle_ps, _mm_slli_epi32, _mm_srai_epi32,
    _mm_srli_epi32, _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_pd, _mm_unpackhi_ps,
    _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_pd, _mm_unpacklo_ps, _mm256_add_epi16,
    _mm256_and_si256, _mm256_castps_si256, _mm256_castsi128_si256, _mm256_castsi256_ps,
    _mm256_extract_epi32, _mm256_inserti128_si256, _mm256_mulhrs_epi16, _mm256_set1_epi16,
    _mm256_set1_epi32, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_shuffle_ps, _mm256_slli_epi32,
    _mm256_srli_epi32, _mm512_add_epi16, _mm512_add_ps, _mm512_and_si512, _mm512_castpd_ps,
    _mm512_castsi512_si256, _mm512_cvtepi32_ps, _mm512_extracti64x4_epi64, _mm512_i32gather_epi64,
    _mm512_i32gather_pd, _mm512_mul_ps, _mm512_mulhrs_epi16, _mm512_or_si512,
    _mm512_permutex2var_epi32, _mm512_permutexvar_ps, _mm512_set1_epi32, _mm512_setr_epi32,
    _mm512_slli_epi32, _mm512_srli_epi32,
};
use core::arch::x86_64::{_mm_set1_ps, _mm_sub_ps, _mm512_set1_ps, _mm512_sub_ps};

use fearless_simd::{Simd as SimdToken, f32x4, prelude::*};
use sdrk_core::tables::PHASE_UNIT_F32;

use crate::generic::table::{COS_SIN_F32, NCO_F32, entry_f32_at, entry_q15_at, nco_entry_f32_at};

/// The f32 table entry at the byte offset `o` as one vector.
#[inline(always)]
fn load_f32<S: SimdToken>(simd: S, o: i32) -> __m128 {
    f32x4::simd_from(simd, entry_f32_at(o as u32)).into()
}

/// The byte offsets `16 * (p >> 20)` of the f32 entries of four phases.
#[target_feature(enable = "sse2")]
#[inline]
fn offsets_f32_x4(p: __m128i) -> __m128i {
    _mm_and_si128(_mm_srli_epi32::<16>(p), _mm_set1_epi32(0xFFF0))
}

/// The byte offsets `8 * (p >> 20)` of the Q15 entries of four phases.
#[target_feature(enable = "sse2")]
#[inline]
fn offsets_q15_x4(p: __m128i) -> __m128i {
    _mm_and_si128(_mm_srli_epi32::<17>(p), _mm_set1_epi32(0x7FF8))
}

/// The Q15 table entries at the byte offsets `a` and `b` as the low and high halves of a
/// vector.
#[target_feature(enable = "sse2")]
#[inline]
fn load_q15_pair(a: i32, b: i32) -> __m128i {
    let (a, b) = (entry_q15_at(a as u32), entry_q15_at(b as u32));
    _mm_set_epi64x(bytemuck::cast(b), bytemuck::cast(a))
}

/// `a + d * f` for the entries `e0` and `e1` (two samples) with the fractions
/// `[f0, f0, f1, f1]`.
#[target_feature(enable = "sse2")]
#[inline]
fn interp_x2(e0: __m128, e1: __m128, f: __m128) -> __m128 {
    let (e0, e1) = (_mm_castps_pd(e0), _mm_castps_pd(e1));
    let a = _mm_castpd_ps(_mm_unpacklo_pd(e0, e1));
    let d = _mm_castpd_ps(_mm_unpackhi_pd(e0, e1));
    _mm_add_ps(a, _mm_mul_ps(d, f))
}

/// The interpolation fractions `p & 0xF_FFFF` of four phases (the weights of the scaled
/// differences).
#[target_feature(enable = "sse2")]
#[inline]
fn fraction_x4(p: __m128i) -> __m128 {
    _mm_cvtepi32_ps(_mm_and_si128(p, _mm_set1_epi32(0xF_FFFF)))
}

/// Interleaved `(cos, sin)` of four phases: samples 0 and 1, samples 2 and 3.
#[target_feature(enable = "sse2")]
#[inline]
pub(crate) fn cos_sin_f32_x4<S: SimdToken>(simd: S, p: __m128i) -> (__m128, __m128) {
    let f = fraction_x4(p);
    let o = offsets_f32_x4(p);
    let e0 = load_f32(simd, _mm_cvtsi128_si32(o));
    let e1 = load_f32(simd, _mm_cvtsi128_si32(_mm_shuffle_epi32::<0x55>(o)));
    let e2 = load_f32(simd, _mm_cvtsi128_si32(_mm_shuffle_epi32::<0xAA>(o)));
    let e3 = load_f32(simd, _mm_cvtsi128_si32(_mm_shuffle_epi32::<0xFF>(o)));
    (
        interp_x2(e0, e1, _mm_unpacklo_ps(f, f)),
        interp_x2(e2, e3, _mm_unpackhi_ps(f, f)),
    )
}

/// The entry of `NCO_F32` at the byte offset `o` as one vector.
#[inline(always)]
fn load_nco<S: SimdToken>(simd: S, o: i32) -> __m128 {
    f32x4::simd_from(simd, nco_entry_f32_at(o as u32)).into()
}

/// `V - D (W + V H)` of the `NCO_F32` entries `e0` and `e1` (two samples) with the angles
/// `[d0, d0, d1, d1]`, `H = D / 2`: the interleaved output of `nco_f32`.
#[target_feature(enable = "sse2")]
#[inline]
fn taylor_x2(e0: __m128, e1: __m128, d: __m128) -> __m128 {
    let (e0, e1) = (_mm_castps_pd(e0), _mm_castps_pd(e1));
    let v = _mm_castpd_ps(_mm_unpacklo_pd(e0, e1));
    let w = _mm_castpd_ps(_mm_unpackhi_pd(e0, e1));
    let h = _mm_mul_ps(d, _mm_set1_ps(0.5));
    _mm_sub_ps(v, _mm_mul_ps(d, _mm_add_ps(w, _mm_mul_ps(v, h))))
}

/// The angles `(p & 0xF_FFFF) * PHASE_UNIT_F32` of four phases.
#[target_feature(enable = "sse2")]
#[inline]
fn angle_x4(p: __m128i) -> __m128 {
    _mm_mul_ps(fraction_x4(p), _mm_set1_ps(PHASE_UNIT_F32))
}

/// Interleaved `(cos, sin)` of the `C32` oscillator (`nco_f32` of the scalar) of four
/// phases: samples 0 and 1, samples 2 and 3.
#[target_feature(enable = "sse2")]
#[inline]
pub(crate) fn nco_f32_x4<S: SimdToken>(simd: S, p: __m128i) -> (__m128, __m128) {
    let d = angle_x4(p);
    let o = offsets_f32_x4(p);
    let e0 = load_nco(simd, _mm_cvtsi128_si32(o));
    let e1 = load_nco(simd, _mm_cvtsi128_si32(_mm_shuffle_epi32::<0x55>(o)));
    let e2 = load_nco(simd, _mm_cvtsi128_si32(_mm_shuffle_epi32::<0xAA>(o)));
    let e3 = load_nco(simd, _mm_cvtsi128_si32(_mm_shuffle_epi32::<0xFF>(o)));
    (
        taylor_x2(e0, e1, _mm_unpacklo_ps(d, d)),
        taylor_x2(e2, e3, _mm_unpackhi_ps(d, d)),
    )
}

/// [`nco_f32_x4`] for sixteen phases (samples 0 to 7, samples 8 to 15), the entry halves
/// fetched with 64-bit gathers as in [`cos_sin_f32_x16`].
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) fn nco_f32_x16(p: __m512i) -> (__m512, __m512) {
    let frac = _mm512_and_si512(p, _mm512_set1_epi32(0xF_FFFF));
    let d = _mm512_mul_ps(_mm512_cvtepi32_ps(frac), _mm512_set1_ps(PHASE_UNIT_F32));
    // Index of the entry in units of 8 bytes: 2 * (p >> 20) < 8192.
    let idx = _mm512_slli_epi32::<1>(_mm512_srli_epi32::<20>(p));
    let base = core::ptr::from_ref(&NCO_F32).cast::<f64>();
    let half = |idx: __m256i, d: __m512| {
        // SAFETY: as in `cos_sin_f32_x16`: every index is even and at most 8190, `base`
        // points to the 8192 doubles (64 KiB) of `NCO_F32`, and the high halves start one
        // double later (the largest index plus one, 8191, is inside the table).
        let (v, w) = unsafe {
            (
                _mm512_castpd_ps(_mm512_i32gather_pd::<8>(idx, base)),
                _mm512_castpd_ps(_mm512_i32gather_pd::<8>(idx, base.add(1))),
            )
        };
        let h = _mm512_mul_ps(d, _mm512_set1_ps(0.5));
        _mm512_sub_ps(v, _mm512_mul_ps(d, _mm512_add_ps(w, _mm512_mul_ps(v, h))))
    };
    let dup_lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let dup_hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
    (
        half(
            _mm512_castsi512_si256(idx),
            _mm512_permutexvar_ps(dup_lo, d),
        ),
        half(
            _mm512_extracti64x4_epi64::<1>(idx),
            _mm512_permutexvar_ps(dup_hi, d),
        ),
    )
}

/// Interleaved `(cos, sin)` of sixteen phases: samples 0 to 7, samples 8 to 15. The entry
/// halves are fetched with 64-bit gathers, as the generic code at this level did with
/// 32-bit gathers before.
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) fn cos_sin_f32_x16(p: __m512i) -> (__m512, __m512) {
    let frac = _mm512_and_si512(p, _mm512_set1_epi32(0xF_FFFF));
    let f = _mm512_cvtepi32_ps(frac);
    // Index of the entry in units of 8 bytes: 2 * (p >> 20) < 8192.
    let idx = _mm512_slli_epi32::<1>(_mm512_srli_epi32::<20>(p));
    let base = core::ptr::from_ref(&COS_SIN_F32).cast::<f64>();
    let half = |idx: __m256i, f: __m512| {
        // SAFETY: every index is `2 * (p >> 20)`, so even and at most 8190, and `base`
        // points to the 8192 doubles (64 KiB) of the table; the differences start one
        // double later, and the largest index plus one (8191) is still inside the table.
        let (a, d) = unsafe {
            (
                _mm512_i32gather_pd::<8>(idx, base),
                _mm512_i32gather_pd::<8>(idx, base.add(1)),
            )
        };
        _mm512_add_ps(_mm512_castpd_ps(a), _mm512_mul_ps(_mm512_castpd_ps(d), f))
    };
    let dup_lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let dup_hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
    (
        half(
            _mm512_castsi512_si256(idx),
            _mm512_permutexvar_ps(dup_lo, f),
        ),
        half(
            _mm512_extracti64x4_epi64::<1>(idx),
            _mm512_permutexvar_ps(dup_hi, f),
        ),
    )
}

/// The Q15 fractions `(p >> 5) & 0x7FFF` of four phases in both 16-bit halves of a lane:
/// bytes 1 and 2 of `p << 3`, twice. The byte pairs at odd offsets keep the one `pshufb`;
/// whole 16-bit words of `p >> 5` would be lowered to `pshuflw` and `pshufhw` (one
/// instruction more) unless the build is tuned for a CPU with a fast `pshufb`.
#[target_feature(enable = "ssse3")]
#[inline]
fn fraction_q15_x4(p: __m128i) -> __m128i {
    let dup = _mm_setr_epi8(1, 2, 1, 2, 5, 6, 5, 6, 9, 10, 9, 10, 13, 14, 13, 14);
    let f = _mm_shuffle_epi8(_mm_slli_epi32::<3>(p), dup);
    _mm_and_si128(f, _mm_set1_epi16(0x7FFF))
}

/// `(cos, sin)` as a `CQ15` pair per lane of four phases, with `pmulhrsw`.
#[target_feature(enable = "sse4.2")]
#[inline]
pub(crate) fn cos_sin_q15_x4(p: __m128i) -> __m128i {
    let o = offsets_q15_x4(p);
    let e01 = load_q15_pair(_mm_extract_epi32::<0>(o), _mm_extract_epi32::<1>(o));
    let e23 = load_q15_pair(_mm_extract_epi32::<2>(o), _mm_extract_epi32::<3>(o));
    let (e01, e23) = (_mm_castsi128_ps(e01), _mm_castsi128_ps(e23));
    let a = _mm_castps_si128(_mm_shuffle_ps::<0x88>(e01, e23));
    let d = _mm_castps_si128(_mm_shuffle_ps::<0xDD>(e01, e23));
    _mm_add_epi16(a, _mm_mulhrs_epi16(d, fraction_q15_x4(p)))
}

/// The SSE2 form of [`cos_sin_q15_x4`]: the rounding product with `pmaddwd` on the pairs
/// `(d, 1) * (f15, 2^14)`, an arithmetic shift and a pack (the values fit `i16`).
#[target_feature(enable = "sse2")]
#[inline]
pub(crate) fn cos_sin_q15_x4_sse2(p: __m128i) -> __m128i {
    let o = offsets_q15_x4(p);
    let lane = |k: __m128i| _mm_cvtsi128_si32(k);
    let e01 = load_q15_pair(lane(o), lane(_mm_shuffle_epi32::<0x55>(o)));
    let e23 = load_q15_pair(
        lane(_mm_shuffle_epi32::<0xAA>(o)),
        lane(_mm_shuffle_epi32::<0xFF>(o)),
    );
    let (e01, e23) = (_mm_castsi128_ps(e01), _mm_castsi128_ps(e23));
    let a = _mm_castps_si128(_mm_shuffle_ps::<0x88>(e01, e23));
    let d = _mm_castps_si128(_mm_shuffle_ps::<0xDD>(e01, e23));
    // `f15 | 2^14 << 16` per lane, duplicated for the two components of a sample.
    let f = _mm_or_si128(
        _mm_and_si128(_mm_srli_epi32::<5>(p), _mm_set1_epi32(0x7FFF)),
        _mm_set1_epi32(1 << 30),
    );
    let one = _mm_set1_epi16(1);
    let lo = _mm_madd_epi16(_mm_unpacklo_epi16(d, one), _mm_unpacklo_epi32(f, f));
    let hi = _mm_madd_epi16(_mm_unpackhi_epi16(d, one), _mm_unpackhi_epi32(f, f));
    let r = _mm_packs_epi32(_mm_srai_epi32::<15>(lo), _mm_srai_epi32::<15>(hi));
    _mm_add_epi16(a, r)
}

/// `(cos, sin)` as a `CQ15` pair per lane of eight phases, with `vpmulhrsw`.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn cos_sin_q15_x8(p: __m256i) -> __m256i {
    let quad = |a: i32, b: i32, c: i32, d: i32| {
        let lo = _mm256_castsi128_si256(load_q15_pair(a, b));
        _mm256_inserti128_si256::<1>(lo, load_q15_pair(c, d))
    };
    // [e0 e1 | e4 e5], [e2 e3 | e6 e7]: one in-lane shuffle gives samples 0 to 7 in order.
    let ex = |k: __m256i| {
        (
            _mm256_extract_epi32::<0>(k),
            _mm256_extract_epi32::<1>(k),
            _mm256_extract_epi32::<2>(k),
            _mm256_extract_epi32::<3>(k),
            _mm256_extract_epi32::<4>(k),
            _mm256_extract_epi32::<5>(k),
            _mm256_extract_epi32::<6>(k),
            _mm256_extract_epi32::<7>(k),
        )
    };
    let o = _mm256_and_si256(_mm256_srli_epi32::<17>(p), _mm256_set1_epi32(0x7FF8));
    let (i0, i1, i2, i3, i4, i5, i6, i7) = ex(o);
    let e0 = _mm256_castsi256_ps(quad(i0, i1, i4, i5));
    let e1 = _mm256_castsi256_ps(quad(i2, i3, i6, i7));
    let a = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(e0, e1));
    let d = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(e0, e1));
    // The fractions as in `fraction_q15_x4`, per 128-bit block.
    let dup = _mm256_setr_epi8(
        1, 2, 1, 2, 5, 6, 5, 6, 9, 10, 9, 10, 13, 14, 13, 14, 1, 2, 1, 2, 5, 6, 5, 6, 9, 10, 9, 10,
        13, 14, 13, 14,
    );
    let f = _mm256_shuffle_epi8(_mm256_slli_epi32::<3>(p), dup);
    let f = _mm256_and_si256(f, _mm256_set1_epi16(0x7FFF));
    _mm256_add_epi16(a, _mm256_mulhrs_epi16(d, f))
}

/// `(cos, sin)` as a `CQ15` pair per lane of sixteen phases, with 64-bit gathers of the
/// whole entries and `vpmulhrsw`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub(crate) fn cos_sin_q15_x16(p: __m512i) -> __m512i {
    let idx = _mm512_srli_epi32::<20>(p);
    let base = core::ptr::from_ref(&crate::generic::table::COS_SIN_Q15).cast::<i64>();
    // SAFETY: every index is below 4096 and `base` points to the 4096 entries of 8 bytes
    // of the table.
    let (g0, g1) = unsafe {
        (
            _mm512_i32gather_epi64::<8>(_mm512_castsi512_si256(idx), base),
            _mm512_i32gather_epi64::<8>(_mm512_extracti64x4_epi64::<1>(idx), base),
        )
    };
    let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let a = _mm512_permutex2var_epi32(g0, even, g1);
    let d = _mm512_permutex2var_epi32(g0, odd, g1);
    let f = _mm512_and_si512(_mm512_srli_epi32::<5>(p), _mm512_set1_epi32(0x7FFF));
    let f = _mm512_or_si512(f, _mm512_slli_epi32::<16>(f));
    _mm512_add_epi16(a, _mm512_mulhrs_epi16(d, f))
}

fearless_simd::kernel!(
    /// [`cos_sin_q15_x16`] for the generic code.
    #[inline(always)]
    pub(crate) fn q15_avx512(t: Avx512, p: __m512i) -> __m512i {
        cos_sin_q15_x16(p)
    }
);

fearless_simd::kernel!(
    /// [`cos_sin_q15_x8`] for the generic code.
    #[inline(always)]
    pub(crate) fn q15_avx2(t: Avx2, p: __m256i) -> __m256i {
        cos_sin_q15_x8(p)
    }
);

fearless_simd::kernel!(
    /// [`cos_sin_q15_x4`] for the generic code.
    #[inline(always)]
    pub(crate) fn q15_sse4_2(t: Sse4_2, p: __m128i) -> __m128i {
        cos_sin_q15_x4(p)
    }
);

fearless_simd::kernel!(
    /// [`cos_sin_q15_x4_sse2`] for the generic code.
    #[inline(always)]
    pub(crate) fn q15_sse2(t: Sse2, p: __m128i) -> __m128i {
        cos_sin_q15_x4_sse2(p)
    }
);
