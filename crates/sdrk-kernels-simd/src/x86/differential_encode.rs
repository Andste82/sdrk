//! The paths of `differential_encode` on x86-64 (SSE4.2, AVX2 and AVX-512); SSE2 runs the generic
//! code.
//!
//! SSE4.2 and AVX2 multiply the interleaved samples: `(pr, pr) (xr, xi)` and `(pi, pi) (xi, xr)`,
//! then `addsub`, which subtracts in the real and adds in the imaginary lanes
//! (K-differential_encode-6).

use core::arch::x86_64::{
    __m128, __m256, _mm_addsub_ps, _mm_movehdup_ps, _mm_moveldup_ps, _mm_mul_ps, _mm_shuffle_ps,
    _mm256_addsub_ps, _mm256_movehdup_ps, _mm256_moveldup_ps, _mm256_mul_ps, _mm256_permute_ps,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x8};

use crate::generic::differential::Before;
use crate::generic::differential_encode::{split_replace, split_step, whole_run};
use crate::x86::mix::InLane;

fearless_simd::kernel!(
    /// Two samples per vector.
    #[inline]
    pub(crate) fn encode_sse4_2(t: Sse4_2, x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) {
        let product = |x: &[[f32; 2]], p: &[[f32; 2]]| {
            let x: __m128 = f32x4::from_slice(t, x.as_flattened()).into();
            let p: __m128 = f32x4::from_slice(t, p.as_flattened()).into();
            let a = _mm_mul_ps(_mm_moveldup_ps(p), x);
            let b = _mm_mul_ps(_mm_movehdup_ps(p), _mm_shuffle_ps::<0xB1>(x, x));
            f32x4::simd_from(t, _mm_addsub_ps(a, b))
        };
        whole_run::<2, 16>(
            x,
            p,
            out,
            |x, p, o| product(x, p).store_slice(o.as_flattened_mut()),
            |x, p, o| {
                let y = product(x, p);
                y.store_slice(p.as_flattened_mut());
                y.store_slice(o.as_flattened_mut());
            },
        );
    }
);

fearless_simd::kernel!(
    /// Four samples per vector.
    #[inline]
    pub(crate) fn encode_avx2(t: Avx2, x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) {
        let product = |x: &[[f32; 2]], p: &[[f32; 2]]| {
            let x: __m256 = f32x8::from_slice(t, x.as_flattened()).into();
            let p: __m256 = f32x8::from_slice(t, p.as_flattened()).into();
            // The shuffles first, as in `mul_c32_avx2`.
            let pr = _mm256_moveldup_ps(p);
            let pi = _mm256_movehdup_ps(p);
            let xs = _mm256_permute_ps::<0xB1>(x);
            let y = _mm256_addsub_ps(_mm256_mul_ps(pr, x), _mm256_mul_ps(pi, xs));
            f32x8::simd_from(t, y)
        };
        whole_run::<4, 32>(
            x,
            p,
            out,
            |x, p, o| product(x, p).store_slice(o.as_flattened_mut()),
            |x, p, o| {
                let y = product(x, p);
                y.store_slice(p.as_flattened_mut());
                y.store_slice(o.as_flattened_mut());
            },
        );
    }
);

fearless_simd::kernel!(
    /// Two 512-bit vectors per step, split into real and imaginary parts within the 128-bit lanes
    /// ([`InLane`], K-differential_encode-7).
    #[inline]
    pub(crate) fn encode_avx512(t: Avx512, x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) {
        whole_run::<16, 64>(
            x,
            p,
            out,
            |x, p, o| split_step(t, InLane, x, p, o),
            |x, p, o| split_replace(t, InLane, x, p, o),
        );
    }
);
