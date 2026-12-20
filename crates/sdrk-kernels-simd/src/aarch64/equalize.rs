//! The NEON path of `dot_complex` (O16): the lanes of the generic code, loaded with `ld2`.
#![allow(unsafe_code)]

use core::arch::aarch64::{
    float32x4_t, vaddq_f32, vdupq_n_f32, vld2q_f32, vmulq_f32, vst1q_f32, vsubq_f32,
};

use crate::generic::equalize::{BLOCK, Partials, padded};

/// Adds the products of four samples (eight interleaved floats of `x` and of `w`, read by
/// `vld2q_f32` into their real and imaginary parts) to the partial sums `re` and `im`, in
/// the order of the contract and without a fused multiply-add. A macro, not a function: the
/// intrinsics must be called inside the `#[target_feature]` function of the path.
macro_rules! quad {
    ($re:expr, $im:expr, $x:expr, $w:expr) => {{
        let (x, w): (&[f32; 8], &[f32; 8]) = ($x, $w);
        // SAFETY: `x` and `w` hold the eight floats that `vld2q_f32` reads.
        let (xv, wv) = unsafe { (vld2q_f32(x.as_ptr()), vld2q_f32(w.as_ptr())) };
        let pr = vsubq_f32(vmulq_f32(xv.0, wv.0), vmulq_f32(xv.1, wv.1));
        let pi = vaddq_f32(vmulq_f32(xv.0, wv.1), vmulq_f32(xv.1, wv.0));
        $re = vaddq_f32($re, pr);
        $im = vaddq_f32($im, pi);
    }};
}

fearless_simd::kernel!(
    /// The partial sums `(re, im)` of `dot_complex` in the order of the contract: per block
    /// of eight samples the first four go to the partial sums 0 to 3, the last four to 4 to
    /// 7, as in the generic code; the zero-padded last block adds `+0` where the samples
    /// end.
    pub(crate) fn dot_complex_neon(_t: Neon, x: &[f32], w: &[f32]) -> (Partials, Partials) {
        let zero = vdupq_n_f32(0.0);
        let (mut r0, mut i0, mut r1, mut i1) = (zero, zero, zero, zero);
        let (xb, xr) = x.as_chunks::<BLOCK>();
        let (wb, wr) = w.as_chunks::<BLOCK>();
        let mut block = |xs: &[f32; BLOCK], ws: &[f32; BLOCK]| {
            let ((xl, _), (wl, _)) = (xs.as_chunks::<8>(), ws.as_chunks::<8>());
            if let ([xa, xh], [wa, wh]) = (xl, wl) {
                quad!(r0, i0, xa, wa);
                quad!(r1, i1, xh, wh);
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
        (join(r0, r1), join(i0, i1))
    }
);
