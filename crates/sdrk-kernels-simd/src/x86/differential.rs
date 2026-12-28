//! The paths of `differential_detect` on x86-64 (SSE4.2, and AVX2, which AVX-512 runs too); SSE2 runs
//! the generic code.

use core::arch::x86_64::{
    _mm_add_ps, _mm_movehdup_ps, _mm_moveldup_ps, _mm_mul_ps, _mm_setr_ps, _mm_shuffle_ps,
    _mm_xor_ps,
};
use fearless_simd::f32x4;
use fearless_simd::prelude::*;

use crate::generic::differential::{conj_mul_sample, split_step};
use crate::generic::math::whole_zip_token;
use crate::x86::mix::InLane;

fearless_simd::kernel!(
    /// `x conj(p)` on the interleaved samples, two per vector: `(xr, xi) (pr, pr)` plus
    /// `(xi, xr) (pi, pi)` with the sign of its second lane turned, which is the subtraction
    /// `xi pr - xr pi` bit for bit.
    #[inline]
    pub(crate) fn detect_sse4_2(t: Sse4_2, x: &[[f32; 2]], p: &[[f32; 2]], out: &mut [[f32; 2]]) {
        let odd = _mm_setr_ps(0.0, -0.0, 0.0, -0.0);
        whole_zip_token(
            2,
            8,
            x,
            p,
            out,
            |x, p, o| {
                let x = f32x4::from_slice(t, x.as_flattened()).into();
                let p = f32x4::from_slice(t, p.as_flattened()).into();
                let a = _mm_mul_ps(x, _mm_moveldup_ps(p));
                let b = _mm_mul_ps(_mm_shuffle_ps::<0xB1>(x, x), _mm_movehdup_ps(p));
                f32x4::simd_from(t, _mm_add_ps(a, _mm_xor_ps(b, odd)))
                    .store_slice(o.as_flattened_mut());
            },
            conj_mul_sample,
        );
    }
);

fearless_simd::kernel!(
    /// Two vectors per step, split into real and imaginary parts within the 128-bit lanes
    /// ([`InLane`]); also the path of AVX-512 (K-differential_detect-3).
    #[inline]
    pub(crate) fn detect_avx2(t: Avx2, x: &[[f32; 2]], p: &[[f32; 2]], out: &mut [[f32; 2]]) {
        whole_zip_token(
            8,
            8,
            x,
            p,
            out,
            |x, p, o| split_step(t, InLane, x, p, o),
            conj_mul_sample,
        );
    }
);
