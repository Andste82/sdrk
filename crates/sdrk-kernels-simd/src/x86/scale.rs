use core::arch::x86_64::{
    _mm_mulhrs_epi16, _mm_set1_epi16, _mm_setzero_si128, _mm_subs_epi16, _mm256_mulhrs_epi16,
    _mm256_set1_epi16, _mm256_setzero_si256, _mm256_subs_epi16, _mm512_mulhrs_epi16,
    _mm512_set1_epi16, _mm512_setzero_si512, _mm512_subs_epi16,
};
use fearless_simd::prelude::*;
use fearless_simd::{i16x8, i16x16, i16x32};

use crate::generic::scale::blocks;
use crate::util::mulhrs_sse2;

fearless_simd::kernel!(
    pub(crate) fn scale_sse4_2(t: Sse4_2, input: &[i16], out: &mut [i16], gain: i16) -> usize {
        if gain == i16::MIN {
            let zero = _mm_setzero_si128();
            blocks!(input, out, 8, |i, o| {
                let x = i16x8::from_slice(t, i).into();
                i16x8::simd_from(t, _mm_subs_epi16(zero, x)).store_array(o);
            })
        } else {
            let g = _mm_set1_epi16(gain);
            blocks!(input, out, 8, |i, o| {
                let x = i16x8::from_slice(t, i).into();
                i16x8::simd_from(t, _mm_mulhrs_epi16(x, g)).store_array(o);
            })
        }
    }
);

fearless_simd::kernel!(
    /// [`scale_sse4_2`] with `pmulhrsw` in SSE2 instructions (K-scale-1).
    pub(crate) fn scale_sse2(t: Sse2, input: &[i16], out: &mut [i16], gain: i16) -> usize {
        if gain == i16::MIN {
            let zero = _mm_setzero_si128();
            blocks!(input, out, 8, |i, o| {
                let x = i16x8::from_slice(t, i).into();
                i16x8::simd_from(t, _mm_subs_epi16(zero, x)).store_array(o);
            })
        } else {
            let g = _mm_set1_epi16(gain);
            blocks!(input, out, 8, |i, o| {
                let x = i16x8::from_slice(t, i).into();
                i16x8::simd_from(t, mulhrs_sse2!(x, g)).store_array(o);
            })
        }
    }
);

fearless_simd::kernel!(
    pub(crate) fn scale_avx2(t: Avx2, input: &[i16], out: &mut [i16], gain: i16) -> usize {
        if gain == i16::MIN {
            let zero = _mm256_setzero_si256();
            blocks!(input, out, 16, |i, o| {
                let x = i16x16::from_slice(t, i).into();
                i16x16::simd_from(t, _mm256_subs_epi16(zero, x)).store_array(o);
            })
        } else {
            let g = _mm256_set1_epi16(gain);
            blocks!(input, out, 16, |i, o| {
                let x = i16x16::from_slice(t, i).into();
                i16x16::simd_from(t, _mm256_mulhrs_epi16(x, g)).store_array(o);
            })
        }
    }
);

fearless_simd::kernel!(
    pub(crate) fn scale_avx512(t: Avx512, input: &[i16], out: &mut [i16], gain: i16) -> usize {
        if gain == i16::MIN {
            let zero = _mm512_setzero_si512();
            blocks!(input, out, 32, |i, o| {
                let x = i16x32::from_slice(t, i).into();
                i16x32::simd_from(t, _mm512_subs_epi16(zero, x)).store_array(o);
            })
        } else {
            let g = _mm512_set1_epi16(gain);
            blocks!(input, out, 32, |i, o| {
                let x = i16x32::from_slice(t, i).into();
                i16x32::simd_from(t, _mm512_mulhrs_epi16(x, g)).store_array(o);
            })
        }
    }
);
