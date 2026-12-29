//! The path of `differential_encode` on AArch64 (NEON).

use core::arch::aarch64::{float32x4x4_t, vaddq_f32, vld4q_f32, vmulq_f32, vst4q_f32, vsubq_f32};

use crate::generic::differential::Before;
use crate::generic::differential_encode::mul_sample;
use crate::generic::math::whole_zip_token;

fearless_simd::kernel!(
    /// Eight samples per step with `ld4` and `st4`, which split them into the real and the
    /// imaginary parts of the even samples and those of the odd ones
    /// (K-differential_encode-8), in groups of two steps.
    #[inline]
    pub(crate) fn encode_neon(_t: Neon, x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) {
        let step = |x: &[[f32; 2]], p: &[[f32; 2]], o: &mut [[f32; 2]]| {
            let (Some(x), Some(p), Some(o)) = (
                x.as_flattened().first_chunk::<16>(),
                p.as_flattened().first_chunk::<16>(),
                o.as_flattened_mut().first_chunk_mut::<16>(),
            ) else {
                return;
            };
            // SAFETY: `x` is the 16 values that `vld4q_f32` reads.
            let x = unsafe { vld4q_f32(x.as_ptr()) };
            // SAFETY: `p` is the 16 values that `vld4q_f32` reads.
            let p = unsafe { vld4q_f32(p.as_ptr()) };
            let y = float32x4x4_t(
                vsubq_f32(vmulq_f32(p.0, x.0), vmulq_f32(p.1, x.1)),
                vaddq_f32(vmulq_f32(p.0, x.1), vmulq_f32(p.1, x.0)),
                vsubq_f32(vmulq_f32(p.2, x.2), vmulq_f32(p.3, x.3)),
                vaddq_f32(vmulq_f32(p.2, x.3), vmulq_f32(p.3, x.2)),
            );
            // SAFETY: `o` is the 16 values that `vst4q_f32` writes.
            unsafe { vst4q_f32(o.as_mut_ptr(), y) };
        };
        match p {
            Before::Read(p) => whole_zip_token(8, 2, x, p, out, step, mul_sample),
            Before::Replace(p) => {
                whole_zip_token(8, 2, x, p, out, step, mul_sample);
                p.copy_from_slice(out);
            }
        }
    }
);
