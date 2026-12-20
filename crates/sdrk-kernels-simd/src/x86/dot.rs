//! `pmaddwd` multiplies 16-bit lanes and adds adjacent products into 32-bit lanes. A pair of
//! full-range products does not fit (`2 * 2^30`), so every sample is split into its high
//! byte (signed, `x >> 8`) and its low byte (unsigned, `x & 0xff`), `x = 256 h + l`: a pair
//! of products with a byte is below `2^24` in magnitude, so [`FLUSH`] vectors of them sum in
//! 32-bit lanes without overflow before the lanes are added to the `i64` sums as `256 h + l`.
//!
//! `CQ15` pairs two consecutive samples of the same component: the samples are reordered
//! within each 64-bit group (`re0 re1 im0 im1`) and the taps are duplicated per pair of
//! taps (`h0 h1 h0 h1`), so the 32-bit lanes alternate between the real and the imaginary
//! sums.
//!
//! The constants pass through `core::hint::black_box`: in the build with run-time detection
//! (generic tuning) the compiler otherwise splits the byte shuffle into two word shuffles and
//! the lane permutation into two, and reloads the mask in the loop (`dot` `CQ15` at AVX2:
//! 1.77 instead of 1.65 instructions per sample).

use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_add_epi32, _mm_and_si128, _mm_madd_epi16, _mm_set1_epi16,
    _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_shufflehi_epi16,
    _mm_shufflelo_epi16, _mm_srai_epi16, _mm256_add_epi32, _mm256_and_si256,
    _mm256_castsi128_si256, _mm256_madd_epi16, _mm256_permutevar8x32_epi32, _mm256_set1_epi16,
    _mm256_setr_epi8, _mm256_setr_epi32, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_srai_epi16, _mm512_add_epi32, _mm512_and_si512, _mm512_broadcast_i32x4,
    _mm512_castsi256_si512, _mm512_madd_epi16, _mm512_permutexvar_epi32, _mm512_set1_epi16,
    _mm512_setr_epi32, _mm512_setzero_si512, _mm512_shuffle_epi8, _mm512_srai_epi16,
};
use core::hint::black_box;
use fearless_simd::prelude::*;
use fearless_simd::{i16x8, i16x16, i16x32, i32x4, i32x8, i32x16};

use crate::generic::dot::{FLUSH, Partial, lane_sums, pairs};

/// Adds the lanes of the high-byte sums `hi` and the low-byte sums `lo` to `p`: the even
/// lanes to `re`, the odd lanes to `im` (for `dot_real` both belong to `re`).
#[inline(always)]
fn add_lanes(p: &mut Partial, hi: &[i32], lo: &[i32]) {
    let (he, ho) = lane_sums(hi);
    let (le, lo) = lane_sums(lo);
    p.re += 256 * he + le;
    p.im += 256 * ho + lo;
}

/// `dot_real` with 128-bit vectors (SSE2 and SSE4.2 alike).
macro_rules! q15_sse {
    ($name:ident, $token:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, x: &[i16], taps: &[i16]) -> Partial {
                let mut p = Partial::default();
                let whole = x.len().min(taps.len()) / 8 * 8;
                let (xw, tw) = (
                    x.get(..whole).unwrap_or(&[]),
                    taps.get(..whole).unwrap_or(&[]),
                );
                let mask = black_box(_mm_set1_epi16(0xff));
                for (xc, tc) in xw.chunks(8 * FLUSH).zip(tw.chunks(8 * FLUSH)) {
                    let (mut hi, mut lo) = (_mm_setzero_si128(), _mm_setzero_si128());
                    pairs!(xc, tc, 8, 8, |xv, tv| {
                        let xv: __m128i = i16x8::from_slice(t, xv).into();
                        let tv: __m128i = i16x8::from_slice(t, tv).into();
                        hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_srai_epi16::<8>(xv), tv));
                        lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_and_si128(xv, mask), tv));
                    });
                    add_lanes(
                        &mut p,
                        i32x4::simd_from(t, hi).as_slice(),
                        i32x4::simd_from(t, lo).as_slice(),
                    );
                }
                p.re += p.im;
                p.im = 0;
                p.done = whole;
                p
            }
        );
    };
}
q15_sse!(dot_q15_sse2, Sse2);
q15_sse!(dot_q15_sse4_2, Sse4_2);

fearless_simd::kernel!(
    pub(crate) fn dot_q15_avx2(t: Avx2, x: &[i16], taps: &[i16]) -> Partial {
        let mut p = Partial::default();
        let whole = x.len().min(taps.len()) / 16 * 16;
        let (xw, tw) = (
            x.get(..whole).unwrap_or(&[]),
            taps.get(..whole).unwrap_or(&[]),
        );
        let mask = black_box(_mm256_set1_epi16(0xff));
        for (xc, tc) in xw.chunks(16 * FLUSH).zip(tw.chunks(16 * FLUSH)) {
            let (mut hi, mut lo) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            pairs!(xc, tc, 16, 16, |xv, tv| {
                let xv: __m256i = i16x16::from_slice(t, xv).into();
                let tv: __m256i = i16x16::from_slice(t, tv).into();
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_srai_epi16::<8>(xv), tv));
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_and_si256(xv, mask), tv));
            });
            add_lanes(
                &mut p,
                i32x8::simd_from(t, hi).as_slice(),
                i32x8::simd_from(t, lo).as_slice(),
            );
        }
        p.re += p.im;
        p.im = 0;
        p.done = whole;
        p
    }
);

/// `dot` `CQ15` with 128-bit vectors: steps of 8 samples (two vectors of samples, one of
/// taps), each vector with its own sums. `$pair` reorders a vector of samples to
/// `re0 re1 im0 im1 re2 re3 im2 im3`.
macro_rules! cq15_sse {
    ($name:ident, $token:ident, |$v:ident, $order:ident| $pair:expr) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, x: &[i16], taps: &[i16]) -> Partial {
                let mut p = Partial::default();
                let whole = (x.len() / 2).min(taps.len()) / 8 * 8;
                let (xw, tw) = (
                    x.get(..2 * whole).unwrap_or(&[]),
                    taps.get(..whole).unwrap_or(&[]),
                );
                let mask = black_box(_mm_set1_epi16(0xff));
                let $order = black_box(_mm_setr_epi8(
                    0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15,
                ));
                let pair = |$v: __m128i| -> __m128i { $pair };
                let zero = _mm_setzero_si128();
                for (xc, tc) in xw.chunks(16 * FLUSH).zip(tw.chunks(8 * FLUSH)) {
                    let mut acc = [zero; 4];
                    pairs!(xc, tc, 16, 8, |xv, tv| {
                        let (x0, x1) = xv.split_at(8);
                        let x0 = pair(i16x8::from_slice(t, x0).into());
                        let x1 = pair(i16x8::from_slice(t, x1).into());
                        let tv: __m128i = i16x8::from_slice(t, tv).into();
                        // `[d0 d0 d1 d1]` and `[d2 d2 d3 d3]`, `d_j` the taps `2j, 2j + 1`.
                        let t0 = _mm_shuffle_epi32::<0b01_01_00_00>(tv);
                        let t1 = _mm_shuffle_epi32::<0b11_11_10_10>(tv);
                        let [h0, l0, h1, l1] = &mut acc;
                        *h0 = _mm_add_epi32(*h0, _mm_madd_epi16(_mm_srai_epi16::<8>(x0), t0));
                        *l0 = _mm_add_epi32(*l0, _mm_madd_epi16(_mm_and_si128(x0, mask), t0));
                        *h1 = _mm_add_epi32(*h1, _mm_madd_epi16(_mm_srai_epi16::<8>(x1), t1));
                        *l1 = _mm_add_epi32(*l1, _mm_madd_epi16(_mm_and_si128(x1, mask), t1));
                    });
                    let [h0, l0, h1, l1] = acc;
                    add_lanes(
                        &mut p,
                        i32x4::simd_from(t, h0).as_slice(),
                        i32x4::simd_from(t, l0).as_slice(),
                    );
                    add_lanes(
                        &mut p,
                        i32x4::simd_from(t, h1).as_slice(),
                        i32x4::simd_from(t, l1).as_slice(),
                    );
                }
                p.done = whole;
                p
            }
        );
    };
}
// SSE2 has no byte shuffle: the two middle words of each half swap with two word shuffles.
cq15_sse!(dot_cq15_sse2, Sse2, |v, _order| _mm_shufflehi_epi16::<
    0b11_01_10_00,
>(_mm_shufflelo_epi16::<
    0b11_01_10_00,
>(v)));
cq15_sse!(dot_cq15_sse4_2, Sse4_2, |v, order| _mm_shuffle_epi8(
    v, order
));

fearless_simd::kernel!(
    pub(crate) fn dot_cq15_avx2(t: Avx2, x: &[i16], taps: &[i16]) -> Partial {
        let mut p = Partial::default();
        let whole = (x.len() / 2).min(taps.len()) / 8 * 8;
        let (xw, tw) = (
            x.get(..2 * whole).unwrap_or(&[]),
            taps.get(..whole).unwrap_or(&[]),
        );
        let mask = black_box(_mm256_set1_epi16(0xff));
        let order = black_box(_mm256_setr_epi8(
            0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15, 0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12,
            13, 10, 11, 14, 15,
        ));
        // `[d0 d0 d1 d1 d2 d2 d3 d3]`, `d_j` the taps `2j, 2j + 1`.
        let dup = black_box(_mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
        for (xc, tc) in xw.chunks(16 * FLUSH).zip(tw.chunks(8 * FLUSH)) {
            let (mut hi, mut lo) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            pairs!(xc, tc, 16, 8, |xv, tv| {
                let xv: __m256i = i16x16::from_slice(t, xv).into();
                let xv = _mm256_shuffle_epi8(xv, order);
                let tv: __m128i = i16x8::from_slice(t, tv).into();
                let tv = _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(tv), dup);
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_srai_epi16::<8>(xv), tv));
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_and_si256(xv, mask), tv));
            });
            add_lanes(
                &mut p,
                i32x8::simd_from(t, hi).as_slice(),
                i32x8::simd_from(t, lo).as_slice(),
            );
        }
        p.done = whole;
        p
    }
);
fearless_simd::kernel!(
    pub(crate) fn dot_cq15_avx512(t: Avx512, x: &[i16], taps: &[i16]) -> Partial {
        let mut p = Partial::default();
        let whole = (x.len() / 2).min(taps.len()) / 16 * 16;
        let (xw, tw) = (
            x.get(..2 * whole).unwrap_or(&[]),
            taps.get(..whole).unwrap_or(&[]),
        );
        let mask = black_box(_mm512_set1_epi16(0xff));
        let order = black_box(_mm512_broadcast_i32x4(_mm_setr_epi8(
            0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15,
        )));
        // `[d0 d0 d1 d1 ... d7 d7]`, `d_j` the taps `2j, 2j + 1`.
        let dup = black_box(_mm512_setr_epi32(
            0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
        ));
        for (xc, tc) in xw.chunks(32 * FLUSH).zip(tw.chunks(16 * FLUSH)) {
            let (mut hi, mut lo) = (_mm512_setzero_si512(), _mm512_setzero_si512());
            pairs!(xc, tc, 32, 16, |xv, tv| {
                let xv: __m512i = i16x32::from_slice(t, xv).into();
                let xv = _mm512_shuffle_epi8(xv, order);
                let tv: __m256i = i16x16::from_slice(t, tv).into();
                let tv = _mm512_permutexvar_epi32(dup, _mm512_castsi256_si512(tv));
                hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_srai_epi16::<8>(xv), tv));
                lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_and_si512(xv, mask), tv));
            });
            add_lanes(
                &mut p,
                i32x16::simd_from(t, hi).as_slice(),
                i32x16::simd_from(t, lo).as_slice(),
            );
        }
        p.done = whole;
        p
    }
);
