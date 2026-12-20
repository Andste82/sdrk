//! The level-specific paths of x86. The helpers carry the target features of the lowest level
//! that uses them and are inlined into the kernels.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128, __m128d, __m128i, __m256, __m256d, __m256i, __m512, __m512d, __m512i,
    _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEG_INF, _mm_add_epi32, _mm_add_pd, _mm_and_si128,
    _mm_castpd_ps, _mm_castps_si128, _mm_cmpgt_epi32, _mm_cmplt_epi16, _mm_cmplt_pd,
    _mm_cvtepi16_epi32, _mm_cvtepi32_pd, _mm_cvtps_pd, _mm_cvtsi128_si32, _mm_floor_pd,
    _mm_max_epi16, _mm_max_epi32, _mm_movehl_ps, _mm_movemask_epi8, _mm_mul_pd, _mm_set_epi64x,
    _mm_set1_epi16, _mm_set1_epi32, _mm_set1_pd, _mm_setzero_si128, _mm_shuffle_epi32,
    _mm_shuffle_ps, _mm_slli_si128, _mm_srai_epi32, _mm_sub_pd, _mm_unpackhi_epi16,
    _mm_unpackhi_epi64, _mm_unpacklo_epi16, _mm256_add_epi16, _mm256_add_epi32, _mm256_add_pd,
    _mm256_add_ps, _mm256_and_si256, _mm256_castpd_ps, _mm256_castpd_si256, _mm256_castps_pd,
    _mm256_castps_si256, _mm256_castps128_ps256, _mm256_castps256_ps128, _mm256_castsi128_si256,
    _mm256_castsi256_ps, _mm256_cmpgt_epi32, _mm256_cvtepi32_pd, _mm256_cvtepi32_ps,
    _mm256_cvtps_pd, _mm256_cvtsi256_si32, _mm256_extractf128_ps, _mm256_floor_pd,
    _mm256_insertf128_ps, _mm256_inserti128_si256, _mm256_max_epi32, _mm256_movemask_epi8,
    _mm256_mul_pd, _mm256_mul_ps, _mm256_mulhrs_epi16, _mm256_permute2x128_si256,
    _mm256_permute4x64_pd, _mm256_permutevar8x32_epi32, _mm256_permutevar8x32_ps,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_pd, _mm256_setr_epi8, _mm256_setr_epi32,
    _mm256_setzero_ps, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_shuffle_epi32,
    _mm256_shuffle_ps, _mm256_slli_epi32, _mm256_slli_si256, _mm256_unpackhi_pd,
    _mm256_unpacklo_pd, _mm512_add_epi32, _mm512_add_pd, _mm512_add_round_pd, _mm512_and_si512,
    _mm512_bslli_epi128, _mm512_castpd_si512, _mm512_castps_pd, _mm512_castps_si512,
    _mm512_castps512_ps256, _mm512_castsi512_si256, _mm512_cmpgt_epi32_mask, _mm512_cvtepi16_epi32,
    _mm512_cvtepi32_pd, _mm512_cvtps_pd, _mm512_cvtsi512_si32, _mm512_extractf64x4_pd,
    _mm512_extracti64x4_epi64, _mm512_maskz_permutexvar_epi32, _mm512_max_epi32, _mm512_mul_pd,
    _mm512_permutex2var_epi32, _mm512_permutexvar_epi32, _mm512_set1_epi32, _mm512_set1_pd,
    _mm512_setr_epi32, _mm512_setzero_si512,
};

use fearless_simd::{Simd as SimdToken, f32x4, f32x8, f32x16, i16x8, i16x16, prelude::*, u32x8};

use crate::generic::modulate::{BLOCK, MAGIC, blocks};
use crate::generic::table::{entry_f32_at, entry_q15_at};
use crate::x86::table::{
    cos_sin_f32_x4, cos_sin_f32_x16, cos_sin_q15_x4, cos_sin_q15_x4_sse2, cos_sin_q15_x16,
};

/// The running maximum of the input test on SSE2, which has no 32-bit maximum: the 16-bit
/// maximum of the high halves of the absolute values (the low halves are cleared).
#[target_feature(enable = "sse2")]
#[inline]
fn max_abs_sse2(m: __m128i, x: __m128) -> __m128i {
    _mm_max_epi16(
        m,
        _mm_and_si128(_mm_castps_si128(x), _mm_set1_epi32(0x7FFF_0000)),
    )
}

/// The input test of a block on SSE2: every high half below that of the limit, which is
/// stricter than `|x| <= limit` (a value just below the limit takes the scalar).
#[target_feature(enable = "sse2")]
#[inline]
fn in_range_sse2(m: __m128i, limit: i32) -> bool {
    let lim = _mm_set1_epi16((limit >> 16) as i16);
    _mm_movemask_epi8(_mm_cmplt_epi16(m, lim)) == 0xFFFF
}

/// The running maximum of the absolute values (as bit patterns) of the input test.
#[target_feature(enable = "sse4.1")]
#[inline]
fn max_abs(m: __m128i, x: __m128) -> __m128i {
    _mm_max_epi32(
        m,
        _mm_and_si128(_mm_castps_si128(x), _mm_set1_epi32(i32::MAX)),
    )
}

/// The input test of a block: every `|x| <= limit`.
#[target_feature(enable = "sse4.1")]
#[inline]
fn in_range(m: __m128i, limit: i32) -> bool {
    _mm_movemask_epi8(_mm_cmpgt_epi32(m, _mm_set1_epi32(limit))) == 0
}

/// The low 32 bits of the integer-valued sums `a + MAGIC` and `b + MAGIC`, in lane order.
#[target_feature(enable = "sse2")]
#[inline]
fn low_words(a: __m128d, b: __m128d) -> __m128i {
    _mm_castps_si128(_mm_shuffle_ps::<0x88>(_mm_castpd_ps(a), _mm_castpd_ps(b)))
}

/// The wrapped steps of four values `v = x * k + 0.5` of magnitude below `2^51`, floor by
/// `roundpd`.
#[target_feature(enable = "sse4.1")]
#[inline]
fn floor_x4(lo: __m128d, hi: __m128d) -> __m128i {
    let magic = _mm_set1_pd(MAGIC);
    low_words(
        _mm_add_pd(_mm_floor_pd(lo), magic),
        _mm_add_pd(_mm_floor_pd(hi), magic),
    )
}

/// [`floor_x4`] on SSE2: round to nearest through the magic number, then one less where
/// that rounded up.
#[target_feature(enable = "sse2")]
#[inline]
fn floor_x4_sse2(lo: __m128d, hi: __m128d) -> __m128i {
    let magic = _mm_set1_pd(MAGIC);
    let (m_lo, m_hi) = (_mm_add_pd(lo, magic), _mm_add_pd(hi, magic));
    let up_lo = _mm_cmplt_pd(lo, _mm_sub_pd(m_lo, magic));
    let up_hi = _mm_cmplt_pd(hi, _mm_sub_pd(m_hi, magic));
    // The mask is all ones (-1) where the sum rounded up.
    _mm_add_epi32(low_words(m_lo, m_hi), low_words(up_lo, up_hi))
}

/// `x * k + 0.5` of four `f32` values, as two vectors of `f64`.
#[target_feature(enable = "sse2")]
#[inline]
fn scaled_x4(x: __m128, k: __m128d) -> (__m128d, __m128d) {
    let half = _mm_set1_pd(0.5);
    let lo = _mm_cvtps_pd(x);
    let hi = _mm_cvtps_pd(_mm_movehl_ps(x, x));
    (
        _mm_add_pd(_mm_mul_pd(lo, k), half),
        _mm_add_pd(_mm_mul_pd(hi, k), half),
    )
}

/// `q * k15 + 0.5` of four integers.
#[target_feature(enable = "sse2")]
#[inline]
fn scaled_q15_x4(q: __m128i, k15: __m128d) -> (__m128d, __m128d) {
    let half = _mm_set1_pd(0.5);
    let lo = _mm_cvtepi32_pd(q);
    let hi = _mm_cvtepi32_pd(_mm_shuffle_epi32::<0xEE>(q));
    (
        _mm_add_pd(_mm_mul_pd(lo, k15), half),
        _mm_add_pd(_mm_mul_pd(hi, k15), half),
    )
}

/// The phases `carry + inclusive prefix sum of st` of four steps.
#[target_feature(enable = "sse2")]
#[inline]
fn scan_x4(st: __m128i, carry: __m128i) -> __m128i {
    let s = _mm_add_epi32(st, _mm_slli_si128::<4>(st));
    let s = _mm_add_epi32(s, _mm_slli_si128::<8>(s));
    _mm_add_epi32(s, carry)
}

/// The modulator over vectors of four samples, with the input test and the floor of the
/// level.
macro_rules! f32_x4 {
    ($t:ident, $k:ident, $limit:ident, $phase:ident, $x:ident, $y:ident,
     $max_abs:ident, $in_range:ident, $floor:ident) => {{
        let kk = _mm_set1_pd($k);
        let mut carry = _mm_set1_epi32($phase as i32);
        let done = blocks(4, $x, $y, |xb, yb| {
            let start = carry;
            let mut m = _mm_setzero_si128();
            for (xv, yv) in xb.chunks_exact(4).zip(yb.chunks_exact_mut(8)) {
                let x: __m128 = f32x4::from_slice($t, xv).into();
                m = $max_abs(m, x);
                let (lo, hi) = scaled_x4(x, kk);
                let p = scan_x4($floor(lo, hi), carry);
                carry = _mm_shuffle_epi32::<0xFF>(p);
                let (o0, o1) = cos_sin_f32_x4($t, p);
                let (d0, d1) = yv.split_at_mut(4);
                f32x4::simd_from($t, o0).store_slice(d0);
                f32x4::simd_from($t, o1).store_slice(d1);
            }
            let ok = $in_range(m, $limit);
            if !ok {
                carry = start;
            }
            ok
        });
        (done, _mm_cvtsi128_si32(carry) as u32)
    }};
}

/// The `CQ15` modulator over vectors of eight samples (two phase vectors), with the sign
/// extension, the floor and the lookup of the level.
macro_rules! q15_x4 {
    ($t:ident, $k15:ident, $phase:ident, $x:ident, $y:ident,
     $widen:ident, $floor:ident, $lookup:ident) => {{
        let kk = _mm_set1_pd($k15);
        let mut carry = _mm_set1_epi32($phase as i32);
        let done = blocks(8, $x, $y, |xb, yb| {
            for (xv, yv) in xb.chunks_exact(8).zip(yb.chunks_exact_mut(16)) {
                let (lo, hi) = $widen(i16x8::from_slice($t, xv).into());
                for (q, o) in [lo, hi].into_iter().zip(yv.chunks_exact_mut(8)) {
                    let (a, b) = scaled_q15_x4(q, kk);
                    let p = scan_x4($floor(a, b), carry);
                    carry = _mm_shuffle_epi32::<0xFF>(p);
                    i16x8::simd_from($t, $lookup(p)).store_slice(o);
                }
            }
            true
        });
        (done, _mm_cvtsi128_si32(carry) as u32)
    }};
}

/// Sign extension of eight `i16` to two vectors of four `i32` (SSE2).
#[target_feature(enable = "sse2")]
#[inline]
fn widen_sse2(x: __m128i) -> (__m128i, __m128i) {
    (
        _mm_srai_epi32::<16>(_mm_unpacklo_epi16(x, x)),
        _mm_srai_epi32::<16>(_mm_unpackhi_epi16(x, x)),
    )
}

/// Sign extension of eight `i16` to two vectors of four `i32` (SSE4.1).
#[target_feature(enable = "sse4.1")]
#[inline]
fn widen_sse4_1(x: __m128i) -> (__m128i, __m128i) {
    (
        _mm_cvtepi16_epi32(x),
        _mm_cvtepi16_epi32(_mm_unpackhi_epi64(x, x)),
    )
}

fearless_simd::kernel!(
    pub(crate) fn f32_sse2(
        t: Sse2,
        k: f64,
        limit: i32,
        phase: u32,
        x: &[f32],
        y: &mut [f32],
    ) -> (usize, u32) {
        f32_x4!(
            t,
            k,
            limit,
            phase,
            x,
            y,
            max_abs_sse2,
            in_range_sse2,
            floor_x4_sse2
        )
    }
);

fearless_simd::kernel!(
    pub(crate) fn f32_sse4_2(
        t: Sse4_2,
        k: f64,
        limit: i32,
        phase: u32,
        x: &[f32],
        y: &mut [f32],
    ) -> (usize, u32) {
        f32_x4!(t, k, limit, phase, x, y, max_abs, in_range, floor_x4)
    }
);

fearless_simd::kernel!(
    pub(crate) fn q15_sse2(
        t: Sse2,
        k15: f64,
        phase: u32,
        x: &[i16],
        y: &mut [i16],
    ) -> (usize, u32) {
        q15_x4!(
            t,
            k15,
            phase,
            x,
            y,
            widen_sse2,
            floor_x4_sse2,
            cos_sin_q15_x4_sse2
        )
    }
);

fearless_simd::kernel!(
    pub(crate) fn q15_sse4_2(
        t: Sse4_2,
        k15: f64,
        phase: u32,
        x: &[i16],
        y: &mut [i16],
    ) -> (usize, u32) {
        q15_x4!(t, k15, phase, x, y, widen_sse4_1, floor_x4, cos_sin_q15_x4)
    }
);

/// The wrapped steps of `v = lo | hi` (eight values of magnitude below `2^51`), in lane
/// order.
#[target_feature(enable = "avx2")]
#[inline]
fn floor_x8(lo: __m256d, hi: __m256d) -> __m256i {
    let magic = _mm256_set1_pd(MAGIC);
    let a = _mm256_castpd_ps(_mm256_add_pd(_mm256_floor_pd(lo), magic));
    let b = _mm256_castpd_ps(_mm256_add_pd(_mm256_floor_pd(hi), magic));
    // [a0 a1 b0 b1 | a2 a3 b2 b3] in 32-bit lanes, then the middle 64-bit pairs swapped.
    let w = _mm256_castps_pd(_mm256_shuffle_ps::<0x88>(a, b));
    _mm256_castpd_si256(_mm256_permute4x64_pd::<0xD8>(w))
}

/// [`floor_x8`] of `lo` = samples 0, 1, 4, 5 and `hi` = samples 2, 3, 6, 7: the low words
/// of the two vectors interleave in-lane into sample order, without the cross-lane permute.
/// For `CQ15`, whose input is reordered by the shuffle that selects the halves anyway;
/// for `C32` the reordered input costs more than the permute saves (`alderlake`).
#[target_feature(enable = "avx2")]
#[inline]
fn floor_x8_split(lo: __m256d, hi: __m256d) -> __m256i {
    let magic = _mm256_set1_pd(MAGIC);
    let a = _mm256_castpd_ps(_mm256_add_pd(_mm256_floor_pd(lo), magic));
    let b = _mm256_castpd_ps(_mm256_add_pd(_mm256_floor_pd(hi), magic));
    // [a0 a1 b0 b1 | a2 a3 b2 b3] in 32-bit lanes: samples 0 to 3 | 4 to 7.
    _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b))
}

/// The phases `carry + inclusive prefix sum of st` of eight steps: an in-lane scan, then
/// the total of the low half added to the high half.
#[target_feature(enable = "avx2")]
#[inline]
fn scan_x8(st: __m256i, carry: __m256i) -> __m256i {
    let s = _mm256_add_epi32(st, _mm256_slli_si256::<4>(st));
    let s = _mm256_add_epi32(s, _mm256_slli_si256::<8>(s));
    let low = _mm256_shuffle_epi32::<0xFF>(s);
    let low = _mm256_permute2x128_si256::<0x08>(low, low);
    _mm256_add_epi32(_mm256_add_epi32(s, low), carry)
}

/// `x * k + 0.5` of eight `f32` values, as two vectors of `f64`.
#[target_feature(enable = "avx2")]
#[inline]
fn scaled_x8(x: __m256, k: __m256d) -> (__m256d, __m256d) {
    let half = _mm256_set1_pd(0.5);
    let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
    let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(x));
    (
        _mm256_add_pd(_mm256_mul_pd(lo, k), half),
        _mm256_add_pd(_mm256_mul_pd(hi, k), half),
    )
}

/// Pass 1 of the AVX2 modulators: the phases of the vectors of eight samples of `xb` into
/// `phases`, with `steps` giving the wrapped steps of one vector. The steps of the next vector
/// are computed before the phases of the current one (software pipelining), so that the long
/// chain of the steps (conversion, product, floor) does not hold the scan back.
#[target_feature(enable = "avx2")]
#[inline]
fn phases_x8<S: SimdToken, T>(
    simd: S,
    xb: &[T],
    phases: &mut [u32],
    carry: &mut __m256i,
    mut steps: impl FnMut(&[T]) -> __m256i,
) {
    let Some((first, rest)) = xb.split_at_checked(8) else {
        return;
    };
    let mut st = steps(first);
    let mut outs = phases.chunks_exact_mut(8);
    let mut scan = |s: __m256i, out: &mut [u32]| {
        let p = scan_x8(s, *carry);
        *carry = _mm256_permutevar8x32_epi32(p, _mm256_set1_epi32(7));
        u32x8::simd_from(simd, p).store_slice(out);
    };
    for (xv, out) in rest.chunks_exact(8).zip(&mut outs) {
        let next = steps(xv);
        scan(st, out);
        st = next;
    }
    if let Some(out) = outs.next() {
        scan(st, out);
    }
}

/// Interleaved `(cos, sin)` of the eight phases `ph` (samples 0 to 3, samples 4 to 7):
/// the entries of `COS_SIN_F32` interpolated as in `cos_sin_f32_x4` of `table.rs`, with
/// the table offsets from scalar loads of the phases (integer instructions) instead of lane
/// extractions (two vector instructions per lane).
#[target_feature(enable = "avx2")]
#[inline]
fn lookup_x8<S: SimdToken>(simd: S, ph: &[u32]) -> (__m256, __m256) {
    let &[o0, o1, o2, o3, o4, o5, o6, o7] = ph else {
        return (_mm256_setzero_ps(), _mm256_setzero_ps());
    };
    let p: __m256i = u32x8::from_slice(simd, ph).into();
    let f = _mm256_cvtepi32_ps(_mm256_and_si256(p, _mm256_set1_epi32(0xF_FFFF)));
    // The byte offset `16 * (p >> 20)` of the entry.
    let load =
        |p: u32| -> __m128 { f32x4::simd_from(simd, entry_f32_at((p >> 16) & 0xFFF0)).into() };
    let pair = |a: u32, b: u32| {
        _mm256_castps_pd(_mm256_insertf128_ps::<1>(
            _mm256_castps128_ps256(load(a)),
            load(b),
        ))
    };
    // [e0 | e2], [e1 | e3]: one in-lane unpack gives samples 0 to 3 in output order.
    let (e02, e13, e46, e57) = (pair(o0, o2), pair(o1, o3), pair(o4, o6), pair(o5, o7));
    let lo = _mm256_permutevar8x32_ps(f, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
    let hi = _mm256_permutevar8x32_ps(f, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7));
    let interp = |e0: __m256d, e1: __m256d, f: __m256| {
        let a = _mm256_castpd_ps(_mm256_unpacklo_pd(e0, e1));
        let d = _mm256_castpd_ps(_mm256_unpackhi_pd(e0, e1));
        _mm256_add_ps(a, _mm256_mul_ps(d, f))
    };
    (interp(e02, e13, lo), interp(e46, e57, hi))
}

/// `(cos, sin)` as a `CQ15` pair per lane of the eight phases `ph`: the same entries and
/// operations as `cos_sin_q15_x8` of `table.rs`, with the table offsets from scalar loads
/// of the phases (see [`lookup_x8`]).
#[target_feature(enable = "avx2")]
#[inline]
fn lookup_q15_x8<S: SimdToken>(simd: S, ph: &[u32]) -> __m256i {
    let &[p0, p1, p2, p3, p4, p5, p6, p7] = ph else {
        return _mm256_setzero_si256();
    };
    // The byte offset `8 * (p >> 20)` of the entry.
    let entry = |p: u32| -> i64 { bytemuck::cast(entry_q15_at((p >> 17) & 0x7FF8)) };
    let quad = |a: u32, b: u32, c: u32, d: u32| {
        let lo = _mm256_castsi128_si256(_mm_set_epi64x(entry(b), entry(a)));
        _mm256_castsi256_ps(_mm256_inserti128_si256::<1>(
            lo,
            _mm_set_epi64x(entry(d), entry(c)),
        ))
    };
    // [e0 e1 | e4 e5], [e2 e3 | e6 e7]: one in-lane shuffle gives samples 0 to 7 in order.
    let e0 = quad(p0, p1, p4, p5);
    let e1 = quad(p2, p3, p6, p7);
    let a = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(e0, e1));
    let d = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(e0, e1));
    // The fractions `(p >> 5) & 0x7FFF` in both 16-bit halves of a lane: bytes 1 and 2 of
    // `p << 3`, twice (as in `table.rs`).
    let p: __m256i = u32x8::from_slice(simd, ph).into();
    let dup = _mm256_setr_epi8(
        1, 2, 1, 2, 5, 6, 5, 6, 9, 10, 9, 10, 13, 14, 13, 14, 1, 2, 1, 2, 5, 6, 5, 6, 9, 10, 9, 10,
        13, 14, 13, 14,
    );
    let f = _mm256_shuffle_epi8(_mm256_slli_epi32::<3>(p), dup);
    let f = _mm256_and_si256(f, _mm256_set1_epi16(0x7FFF));
    _mm256_add_epi16(a, _mm256_mulhrs_epi16(d, f))
}

fearless_simd::kernel!(
    pub(crate) fn f32_avx2(
        t: Avx2,
        k: f64,
        limit: i32,
        phase: u32,
        x: &[f32],
        y: &mut [f32],
    ) -> (usize, u32) {
        let kk = _mm256_set1_pd(k);
        let abs = _mm256_set1_epi32(i32::MAX);
        let mut carry = _mm256_set1_epi32(phase as i32);
        let mut phases = [0u32; BLOCK * 8];
        let done = blocks(8, x, y, |xb, yb| {
            let start = carry;
            let mut m = _mm256_setzero_si256();
            // Pass 1: the phases of the block.
            phases_x8(t, xb, &mut phases, &mut carry, |xv: &[f32]| {
                let x: __m256 = f32x8::from_slice(t, xv).into();
                m = _mm256_max_epi32(m, _mm256_and_si256(_mm256_castps_si256(x), abs));
                let (lo, hi) = scaled_x8(x, kk);
                floor_x8(lo, hi)
            });
            let over = _mm256_cmpgt_epi32(m, _mm256_set1_epi32(limit));
            if _mm256_movemask_epi8(over) != 0 {
                carry = start;
                return false;
            }
            // Pass 2: the lookups.
            for (pv, yv) in phases.chunks_exact(8).zip(yb.chunks_exact_mut(16)) {
                let (o0, o1) = lookup_x8(t, pv);
                let (d0, d1) = yv.split_at_mut(8);
                f32x8::simd_from(t, o0).store_slice(d0);
                f32x8::simd_from(t, o1).store_slice(d1);
            }
            true
        });
        (done, _mm256_cvtsi256_si32(carry) as u32)
    }
);

fearless_simd::kernel!(
    pub(crate) fn q15_avx2(
        t: Avx2,
        k15: f64,
        phase: u32,
        x: &[i16],
        y: &mut [i16],
    ) -> (usize, u32) {
        let kk = _mm256_set1_pd(k15);
        let half = _mm256_set1_pd(0.5);
        let mut carry = _mm256_set1_epi32(phase as i32);
        let mut phases = [0u32; BLOCK * 8];
        let done = blocks(8, x, y, |xb, yb| {
            // Pass 1: the phases of the block.
            phases_x8(t, xb, &mut phases, &mut carry, |xv: &[i16]| {
                let q: __m128i = i16x8::from_slice(t, xv).into();
                // Samples 0, 1, 4, 5 and 2, 3, 6, 7 (the order of `floor_x8_split`).
                let lo = _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_shuffle_epi32::<0x08>(q)));
                let hi = _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_shuffle_epi32::<0x0D>(q)));
                let lo = _mm256_add_pd(_mm256_mul_pd(lo, kk), half);
                let hi = _mm256_add_pd(_mm256_mul_pd(hi, kk), half);
                floor_x8_split(lo, hi)
            });
            // Pass 2: the lookups.
            for (pv, yv) in phases.chunks_exact(8).zip(yb.chunks_exact_mut(16)) {
                i16x16::simd_from(t, lookup_q15_x8(t, pv)).store_slice(yv);
            }
            true
        });
        (done, _mm256_cvtsi256_si32(carry) as u32)
    }
);

/// The wrapped steps of sixteen values `v = lo | hi` of magnitude below `2^51`: the
/// addition of the magic number rounds toward minus infinity, which gives `floor(v)` at
/// once.
#[target_feature(enable = "avx512f")]
#[inline]
fn floor_x16(lo: __m512d, hi: __m512d) -> __m512i {
    const DOWN: i32 = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;
    let magic = _mm512_set1_pd(MAGIC);
    let a = _mm512_castpd_si512(_mm512_add_round_pd::<DOWN>(lo, magic));
    let b = _mm512_castpd_si512(_mm512_add_round_pd::<DOWN>(hi, magic));
    let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    _mm512_permutex2var_epi32(a, even, b)
}

/// The phases `carry + inclusive prefix sum of st` of sixteen steps: an in-lane scan, then
/// the totals of the lower 128-bit blocks added in two steps.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn scan_x16(st: __m512i, carry: __m512i) -> __m512i {
    let s = _mm512_add_epi32(st, _mm512_bslli_epi128::<4>(st));
    let s = _mm512_add_epi32(s, _mm512_bslli_epi128::<8>(s));
    // Blocks 1 to 3 add the last lane of the block before, blocks 2 and 3 then the last
    // lane of the block two before (which already holds the sum of two blocks).
    let one = _mm512_setr_epi32(0, 0, 0, 0, 3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11);
    let s = _mm512_add_epi32(s, _mm512_maskz_permutexvar_epi32(0xFFF0, one, s));
    let two = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 7, 7, 7, 7);
    let s = _mm512_add_epi32(s, _mm512_maskz_permutexvar_epi32(0xFF00, two, s));
    _mm512_add_epi32(s, carry)
}

/// `x * k + 0.5` of sixteen `f32` values, as two vectors of `f64`.
#[target_feature(enable = "avx512f")]
#[inline]
fn scaled_x16(x: __m512, k: __m512d) -> (__m512d, __m512d) {
    let half = _mm512_set1_pd(0.5);
    let lo = _mm512_cvtps_pd(_mm512_castps512_ps256(x));
    let hi = _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(
        _mm512_castps_pd(x),
    )));
    (
        _mm512_add_pd(_mm512_mul_pd(lo, k), half),
        _mm512_add_pd(_mm512_mul_pd(hi, k), half),
    )
}

fearless_simd::kernel!(
    pub(crate) fn f32_avx512(
        t: Avx512,
        k: f64,
        limit: i32,
        phase: u32,
        x: &[f32],
        y: &mut [f32],
    ) -> (usize, u32) {
        let kk = _mm512_set1_pd(k);
        let abs = _mm512_set1_epi32(i32::MAX);
        let last = _mm512_set1_epi32(15);
        let mut carry = _mm512_set1_epi32(phase as i32);
        let done = blocks(16, x, y, |xb, yb| {
            let start = carry;
            let mut m = _mm512_setzero_si512();
            for (xv, yv) in xb.chunks_exact(16).zip(yb.chunks_exact_mut(32)) {
                let x: __m512 = f32x16::from_slice(t, xv).into();
                m = _mm512_max_epi32(m, _mm512_and_si512(_mm512_castps_si512(x), abs));
                let (lo, hi) = scaled_x16(x, kk);
                let p = scan_x16(floor_x16(lo, hi), carry);
                carry = _mm512_permutexvar_epi32(last, p);
                let (o0, o1) = cos_sin_f32_x16(p);
                let (d0, d1) = yv.split_at_mut(16);
                f32x16::simd_from(t, o0).store_slice(d0);
                f32x16::simd_from(t, o1).store_slice(d1);
            }
            let ok = _mm512_cmpgt_epi32_mask(m, _mm512_set1_epi32(limit)) == 0;
            if !ok {
                carry = start;
            }
            ok
        });
        (done, _mm512_cvtsi512_si32(carry) as u32)
    }
);

fearless_simd::kernel!(
    pub(crate) fn q15_avx512(
        t: Avx512,
        k15: f64,
        phase: u32,
        x: &[i16],
        y: &mut [i16],
    ) -> (usize, u32) {
        let kk = _mm512_set1_pd(k15);
        let half = _mm512_set1_pd(0.5);
        let last = _mm512_set1_epi32(15);
        let mut carry = _mm512_set1_epi32(phase as i32);
        let done = blocks(16, x, y, |xb, yb| {
            for (xv, yv) in xb.chunks_exact(16).zip(yb.chunks_exact_mut(32)) {
                let q = _mm512_cvtepi16_epi32(i16x16::from_slice(t, xv).into());
                let lo = _mm512_cvtepi32_pd(_mm512_castsi512_si256(q));
                let hi = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(q));
                let lo = _mm512_add_pd(_mm512_mul_pd(lo, kk), half);
                let hi = _mm512_add_pd(_mm512_mul_pd(hi, kk), half);
                let p = scan_x16(floor_x16(lo, hi), carry);
                carry = _mm512_permutexvar_epi32(last, p);
                let v = cos_sin_q15_x16(p);
                let (d0, d1) = yv.split_at_mut(16);
                i16x16::simd_from(t, _mm512_castsi512_si256(v)).store_slice(d0);
                i16x16::simd_from(t, _mm512_extracti64x4_epi64::<1>(v)).store_slice(d1);
            }
            true
        });
        (done, _mm512_cvtsi512_si32(carry) as u32)
    }
);

const _: () = assert!(crate::generic::modulate::BLOCK * 16 <= crate::generic::modulate::SCALAR_RUN);
