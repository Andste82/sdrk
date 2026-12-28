//! The paths of `differential_detect` on x86-64 (SSE4.2, AVX2 and AVX-512); SSE2 runs the generic
//! code.

use core::arch::x86_64::{
    _mm_add_ps, _mm_movehdup_ps, _mm_moveldup_ps, _mm_mul_ps, _mm_setr_ps, _mm_shuffle_ps,
    _mm_xor_ps,
};
use fearless_simd::prelude::*;
use fearless_simd::{Sse4_2, f32x4};

use crate::generic::differential::{Before, split_exchange, split_step, whole_run};
use crate::x86::mix::InLane;

fearless_simd::kernel!(
    /// `x conj(p)` on the interleaved samples, two per vector: `(xr, xi) (pr, pr)` plus
    /// `(xi, xr) (pi, pi)` with the sign of its second lane turned, which is the subtraction
    /// `xi pr - xr pi` bit for bit.
    #[inline]
    pub(crate) fn detect_sse4_2(t: Sse4_2, x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) {
        let odd = _mm_setr_ps(0.0, -0.0, 0.0, -0.0);
        let load = |x: &[[f32; 2]]| f32x4::from_slice(t, x.as_flattened());
        let product = |x: f32x4<Sse4_2>, p: f32x4<Sse4_2>, o: &mut [[f32; 2]]| {
            let (x, p) = (x.into(), p.into());
            let a = _mm_mul_ps(x, _mm_moveldup_ps(p));
            let b = _mm_mul_ps(_mm_shuffle_ps::<0xB1>(x, x), _mm_movehdup_ps(p));
            f32x4::simd_from(t, _mm_add_ps(a, _mm_xor_ps(b, odd)))
                .store_slice(o.as_flattened_mut());
        };
        whole_run::<2, 16>(
            x,
            p,
            out,
            |x, p, o| product(load(x), load(p), o),
            |x, p, o| {
                let (now, before) = (load(x), load(p));
                now.store_slice(p.as_flattened_mut());
                product(now, before, o);
            },
        );
    }
);

fearless_simd::kernel!(
    /// Two vectors per step, split into real and imaginary parts within the 128-bit lanes
    /// ([`InLane`]).
    #[inline]
    pub(crate) fn detect_avx2(t: Avx2, x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) {
        whole_run::<8, 64>(
            x,
            p,
            out,
            |x, p, o| split_step(t, InLane, x, p, o),
            |x, p, o| split_exchange(t, InLane, x, p, o),
        );
    }
);

fearless_simd::kernel!(
    /// [`detect_avx2`] in 512-bit vectors (K-differential_detect-3).
    #[inline]
    pub(crate) fn detect_avx512(t: Avx512, x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) {
        whole_run::<16, 64>(
            x,
            p,
            out,
            |x, p, o| split_step(t, InLane, x, p, o),
            |x, p, o| split_exchange(t, InLane, x, p, o),
        );
    }
);
