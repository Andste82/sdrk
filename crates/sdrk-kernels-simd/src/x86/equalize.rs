//! The AVX2 path of `dot_complex` (also run at AVX-512): one 256-bit vector per component.

use core::arch::x86_64::{
    __m256, _mm256_add_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_shuffle_ps, _mm256_sub_ps,
};
use fearless_simd::f32x8;
use fearless_simd::prelude::*;

use crate::generic::equalize::{BLOCK, Partials, padded};

// `dot_complex_avx2` returns the partial sums `(re, im)` in the order of the contract.

fearless_simd::kernel!(
    pub(crate) fn dot_complex_avx2(t: Avx2, x: &[f32], w: &[f32]) -> (Partials, Partials) {
        let mut re = _mm256_setzero_ps();
        let mut im = _mm256_setzero_ps();
        // Lanes `0 1 4 5 2 3 6 7` of the block: within each 128-bit half the even floats
        // (`0x88`) and the odd floats (`0xdd`) of the two halves of the block.
        let mut block = |xs: &[f32; BLOCK], ws: &[f32; BLOCK]| {
            let (xa, xb) = xs.split_at(BLOCK / 2);
            let (wa, wb) = ws.split_at(BLOCK / 2);
            let xa: __m256 = f32x8::from_slice(t, xa).into();
            let xb: __m256 = f32x8::from_slice(t, xb).into();
            let wa: __m256 = f32x8::from_slice(t, wa).into();
            let wb: __m256 = f32x8::from_slice(t, wb).into();
            let xr = _mm256_shuffle_ps::<0x88>(xa, xb);
            let xi = _mm256_shuffle_ps::<0xdd>(xa, xb);
            let wr = _mm256_shuffle_ps::<0x88>(wa, wb);
            let wi = _mm256_shuffle_ps::<0xdd>(wa, wb);
            let pr = _mm256_sub_ps(_mm256_mul_ps(xr, wr), _mm256_mul_ps(xi, wi));
            let pi = _mm256_add_ps(_mm256_mul_ps(xr, wi), _mm256_mul_ps(xi, wr));
            re = _mm256_add_ps(re, pr);
            im = _mm256_add_ps(im, pi);
        };
        let (xb, xr) = x.as_chunks::<BLOCK>();
        let (wb, wr) = w.as_chunks::<BLOCK>();
        // Two blocks per iteration: the accumulation order is that of the contract, and
        // the loop control is paid once per two blocks (the run-time build of the level
        // does not unroll this loop by itself).
        let (mut xp, mut wp) = (xb.chunks_exact(2), wb.chunks_exact(2));
        for (x2, w2) in xp.by_ref().zip(wp.by_ref()) {
            // `chunks_exact(2)` yields pairs only.
            if let ([xa, xb], [wa, wb]) = (x2, w2) {
                block(xa, wa);
                block(xb, wb);
            }
        }
        for (xs, ws) in xp.remainder().iter().zip(wp.remainder()) {
            block(xs, ws);
        }
        if !xr.is_empty() {
            block(&padded(xr), &padded(wr));
        }
        let order = |v: __m256| -> Partials {
            let v = f32x8::simd_from(t, v);
            let mut a = [0.0f32; 8];
            a.copy_from_slice(v.as_slice());
            let [l0, l1, l2, l3, l4, l5, l6, l7] = a;
            // Lane j holds partial sum `[0, 1, 4, 5, 2, 3, 6, 7][j]`.
            [l0, l1, l4, l5, l2, l3, l6, l7]
        };
        (order(re), order(im))
    }
);
