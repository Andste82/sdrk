//! The NEON path of `dot_complex`: the lanes of the generic code, loaded with `ld2`.
#![allow(unsafe_code)]

use core::arch::aarch64::{
    float32x4_t, vaddq_f32, vdupq_n_f32, vld2q_f32, vmulq_f32, vst1q_f32, vsubq_f32,
};

use crate::generic::equalize::{BLOCK, Partials, padded};

/// Four partial sums of the real and of the imaginary part.
type Sums = (float32x4_t, float32x4_t);

fearless_simd::kernel!(
    /// The partial sums `(re, im)` of `dot_complex` in the order of the contract: per block
    /// of eight samples the first four go to the partial sums 0 to 3, the last four to 4 to
    /// 7, as in the generic code; the zero-padded last block adds `+0` where the samples
    /// end.
    pub(crate) fn dot_complex_neon(_t: Neon, x: &[f32], w: &[f32]) -> (Partials, Partials) {
        let zero = vdupq_n_f32(0.0);
        // Adds the products of four samples (eight interleaved floats of `x` and of `w`, read by
        // `vld2q_f32` into their real and imaginary parts) to the partial sums `(re, im)`, in the
        // order of the contract and without a fused multiply-add.
        let quad = |(re, im): Sums, x: &[f32; 8], w: &[f32; 8]| -> Sums {
            // SAFETY: `x` and `w` hold the eight floats that `vld2q_f32` reads.
            let (xv, wv) = unsafe { (vld2q_f32(x.as_ptr()), vld2q_f32(w.as_ptr())) };
            let pr = vsubq_f32(vmulq_f32(xv.0, wv.0), vmulq_f32(xv.1, wv.1));
            let pi = vaddq_f32(vmulq_f32(xv.0, wv.1), vmulq_f32(xv.1, wv.0));
            (vaddq_f32(re, pr), vaddq_f32(im, pi))
        };
        // The partial sums 0 to 3 and 4 to 7.
        let (mut lo, mut hi) = ((zero, zero), (zero, zero));
        let (xb, xr) = x.as_chunks::<BLOCK>();
        let (wb, wr) = w.as_chunks::<BLOCK>();
        // Groups of four blocks: the first halves into the partial sums 0 to 3, then the second
        // halves into 4 to 7, each partial sum in ascending order.
        let (x4, xb) = xb.as_chunks::<4>();
        let (w4, wb) = wb.as_chunks::<4>();
        for (xs, ws) in x4.iter().zip(w4) {
            let (xs, ws) = (xs.as_flattened(), ws.as_flattened());
            let (xs, ws) = (xs.as_chunks::<8>().0, ws.as_chunks::<8>().0);
            if let ([x0, y0, x1, y1, x2, y2, x3, y3], [w0, v0, w1, v1, w2, v2, w3, v3]) = (xs, ws) {
                lo = quad(lo, x0, w0);
                lo = quad(lo, x1, w1);
                lo = quad(lo, x2, w2);
                lo = quad(lo, x3, w3);
                hi = quad(hi, y0, v0);
                hi = quad(hi, y1, v1);
                hi = quad(hi, y2, v2);
                hi = quad(hi, y3, v3);
            }
        }
        let mut block = |xs: &[f32; BLOCK], ws: &[f32; BLOCK]| {
            let ((xl, _), (wl, _)) = (xs.as_chunks::<8>(), ws.as_chunks::<8>());
            if let ([xa, xh], [wa, wh]) = (xl, wl) {
                lo = quad(lo, xa, wa);
                hi = quad(hi, xh, wh);
            }
        };
        for (xs, ws) in xb.iter().zip(wb) {
            block(xs, ws);
        }
        if !xr.is_empty() {
            block(&padded(xr), &padded(wr));
        }
        let lanes = |v: float32x4_t| -> [f32; 4] {
            let mut a = [0.0f32; 4];
            // SAFETY: `a` holds the four floats that `vst1q_f32` writes.
            unsafe { vst1q_f32(a.as_mut_ptr(), v) };
            a
        };
        let join = |lo: float32x4_t, hi: float32x4_t| -> Partials {
            let [a0, a1, a2, a3] = lanes(lo);
            let [a4, a5, a6, a7] = lanes(hi);
            [a0, a1, a2, a3, a4, a5, a6, a7]
        };
        (join(lo.0, hi.0), join(lo.1, hi.1))
    }
);
