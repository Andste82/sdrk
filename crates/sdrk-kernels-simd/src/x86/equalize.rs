//! The AVX2 path of `dot_complex` (also run at AVX-512): two 256-bit vectors of
//! interleaved partial sums.

use core::arch::x86_64::{
    __m256, _mm256_add_ps, _mm256_addsub_ps, _mm256_movehdup_ps, _mm256_moveldup_ps, _mm256_mul_ps,
    _mm256_permute_ps, _mm256_setzero_ps,
};
use fearless_simd::f32x8;
use fearless_simd::prelude::*;

use crate::generic::equalize::{BLOCK, Partials, padded};

/// Floats per step of the main loop of [`dot_complex_avx2`]: two blocks.
const STEP: usize = 2 * BLOCK;

/// The partial sums `(re, im)` of the interleaved partial sums 0 to 3 (`lo`) and 4 to 7 (`hi`).
#[inline(always)]
fn parts(lo: [f32; 8], hi: [f32; 8]) -> (Partials, Partials) {
    let [r0, i0, r1, i1, r2, i2, r3, i3] = lo;
    let [r4, i4, r5, i5, r6, i6, r7, i7] = hi;
    (
        [r0, r1, r2, r3, r4, r5, r6, r7],
        [i0, i1, i2, i3, i4, i5, i6, i7],
    )
}

fearless_simd::kernel!(
    /// The partial sums `(re, im)` of `dot_complex` in the order of the contract.
    ///
    /// The components stay interleaved: `lo` holds the partial sums 0 to 3, `hi` 4 to 7. Per
    /// four samples `a = (x.re w.re, x.re w.im)` and `b = (x.im w.im, x.im w.re)`, and `addsub`
    /// gives `a - b` in the real and `a + b` in the imaginary lanes. The main loop takes the
    /// imaginary parts of `x` with a load one float later, so that both duplicates fold into
    /// their loads and the only shuffle left is the swap of `w`.
    pub(crate) fn dot_complex_avx2(t: Avx2, x: &[f32], w: &[f32]) -> (Partials, Partials) {
        let load = |s: &[f32]| -> __m256 { f32x8::from_slice(t, s).into() };
        // `re` and `im`: the real and the imaginary parts of four samples of `x`, each twice.
        let quad = |re: __m256, im: __m256, w: __m256| -> __m256 {
            let a = _mm256_mul_ps(re, w);
            let b = _mm256_mul_ps(im, _mm256_permute_ps::<0xb1>(w));
            _mm256_addsub_ps(a, b)
        };
        let mut lo = _mm256_setzero_ps();
        let mut hi = _mm256_setzero_ps();
        let (xs, ws) = (x.as_chunks::<STEP>().0, w.as_chunks::<STEP>().0);
        // One float later: one step fewer where `x` ends with a whole step.
        let xo = x.get(1..).unwrap_or_default().as_chunks::<STEP>().0;
        for ((xs, xo), ws) in xs.iter().zip(xo).zip(ws) {
            let (xs, xo, ws) = (
                xs.as_chunks::<8>().0,
                xo.as_chunks::<8>().0,
                ws.as_chunks::<8>().0,
            );
            if let ([x0, x1, x2, x3], [o0, o1, o2, o3], [w0, w1, w2, w3]) = (xs, xo, ws) {
                let part = |x: &[f32; 8], o: &[f32; 8], w: &[f32; 8]| -> __m256 {
                    quad(
                        _mm256_moveldup_ps(load(x)),
                        _mm256_moveldup_ps(load(o)),
                        load(w),
                    )
                };
                lo = _mm256_add_ps(lo, part(x0, o0, w0));
                hi = _mm256_add_ps(hi, part(x1, o1, w1));
                lo = _mm256_add_ps(lo, part(x2, o2, w2));
                hi = _mm256_add_ps(hi, part(x3, o3, w3));
            }
        }
        let done = xo.len() * STEP;
        let mut block = |xs: &[f32; BLOCK], ws: &[f32; BLOCK]| {
            let (xa, xb) = xs.split_at(BLOCK / 2);
            let (wa, wb) = ws.split_at(BLOCK / 2);
            let part = |x: &[f32], w: &[f32]| -> __m256 {
                let x = load(x);
                quad(_mm256_moveldup_ps(x), _mm256_movehdup_ps(x), load(w))
            };
            lo = _mm256_add_ps(lo, part(xa, wa));
            hi = _mm256_add_ps(hi, part(xb, wb));
        };
        let (xb, xr) = x.get(done..).unwrap_or_default().as_chunks::<BLOCK>();
        let (wb, wr) = w.get(done..).unwrap_or_default().as_chunks::<BLOCK>();
        for (xs, ws) in xb.iter().zip(wb) {
            block(xs, ws);
        }
        if !xr.is_empty() {
            block(&padded(xr), &padded(wr));
        }
        let (mut l, mut h) = ([0.0f32; 8], [0.0f32; 8]);
        l.copy_from_slice(f32x8::simd_from(t, lo).as_slice());
        h.copy_from_slice(f32x8::simd_from(t, hi).as_slice());
        parts(l, h)
    }
);
