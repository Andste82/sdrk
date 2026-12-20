//! The paths of SSE4.2 and AVX2. SSE4.2 (no FMA): the products stay interleaved, `x * p` gives
//! `(xr pr, xi pi)` and `swap(x) * p` gives `(xi pr, xr pi)` per sample, and the horizontal sum
//! and difference of the pairs are `re` and `im`, in the order of operations of the scalar.
//! AVX2 (FMA): an in-lane shuffle deinterleaves both streams in the lane order of the horizontal
//! operations, and `re = fma(xr, pr, xi pi)`, `im = fnma(xr, pi, xi pr)`.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128, __m256, _mm_hadd_ps, _mm_hsub_ps, _mm_mul_ps, _mm_shuffle_ps, _mm256_castpd_ps,
    _mm256_castps_pd, _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_mul_ps, _mm256_permute4x64_pd,
    _mm256_shuffle_ps,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x8};

use crate::generic::demod::discriminator;

/// Lane order `1, 0, 3, 2`: the two floats of every sample swapped.
const SWAP: i32 = 0b10_11_00_01;
/// Lanes `0, 2` of the first and `0, 2` of the second operand (the real parts).
const EVEN: i32 = 0b10_00_10_00;
/// Lanes `1, 3` of the first and `1, 3` of the second operand (the imaginary parts).
const ODD: i32 = 0b11_01_11_01;

fearless_simd::kernel!(
    pub(crate) fn discriminate_avx2(t: Avx2, x: &[f32], p: &[f32], out: &mut [f32], gain: f32) {
        for ((x, p), o) in x
            .chunks_exact(16)
            .zip(p.chunks_exact(16))
            .zip(out.chunks_exact_mut(8))
        {
            let ((x0, x1), (p0, p1)) = (x.split_at(8), p.split_at(8));
            let x0: __m256 = f32x8::from_slice(t, x0).into();
            let x1: __m256 = f32x8::from_slice(t, x1).into();
            let p0: __m256 = f32x8::from_slice(t, p0).into();
            let p1: __m256 = f32x8::from_slice(t, p1).into();
            // Within each 128-bit half: samples 0, 1 of `x0`, then 0, 1 of `x1` (low
            // half), 2, 3 of `x0`, then 2, 3 of `x1` (high half).
            let (xr, xi) = (
                _mm256_shuffle_ps::<EVEN>(x0, x1),
                _mm256_shuffle_ps::<ODD>(x0, x1),
            );
            let (pr, pi) = (
                _mm256_shuffle_ps::<EVEN>(p0, p1),
                _mm256_shuffle_ps::<ODD>(p0, p1),
            );
            let re = _mm256_fmadd_ps(xr, pr, _mm256_mul_ps(xi, pi));
            let im = _mm256_fnmadd_ps(xr, pi, _mm256_mul_ps(xi, pr));
            let r: __m256 =
                discriminator::<_, true>(t, re.simd_into(t), im.simd_into(t), gain).into();
            // Back to sample order: swap the middle two 64-bit quarters.
            let r = _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(r)));
            f32x8::simd_from(t, r).store_slice(o);
        }
    }
);

fearless_simd::kernel!(
    pub(crate) fn discriminate_sse4_2(t: Sse4_2, x: &[f32], p: &[f32], out: &mut [f32], gain: f32) {
        for ((x, p), o) in x
            .chunks_exact(8)
            .zip(p.chunks_exact(8))
            .zip(out.chunks_exact_mut(4))
        {
            let ((x0, x1), (p0, p1)) = (x.split_at(4), p.split_at(4));
            let x0: __m128 = f32x4::from_slice(t, x0).into();
            let x1: __m128 = f32x4::from_slice(t, x1).into();
            let p0: __m128 = f32x4::from_slice(t, p0).into();
            let p1: __m128 = f32x4::from_slice(t, p1).into();
            let re = _mm_hadd_ps(_mm_mul_ps(x0, p0), _mm_mul_ps(x1, p1));
            let im = _mm_hsub_ps(
                _mm_mul_ps(_mm_shuffle_ps::<SWAP>(x0, x0), p0),
                _mm_mul_ps(_mm_shuffle_ps::<SWAP>(x1, x1), p1),
            );
            discriminator::<_, false>(t, re.simd_into(t), im.simd_into(t), gain).store_slice(o);
        }
    }
);
