use crate::generic::am_mod::blocks;
use core::arch::aarch64::{
    float32x4_t, float32x4x2_t, vaddq_f32, vandq_u32, vceqq_f32, vdupq_n_f32, vdupq_n_s16,
    vmaxq_f32, vminq_f32, vmulq_n_f32, vqaddq_s16, vqrdmulhq_s16, vreinterpretq_f32_u32,
    vreinterpretq_u32_f32, vst2q_f32, vzip1q_s16, vzip2q_s16,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, i16x8};

fearless_simd::kernel!(
    /// `C32` on whole blocks of four samples, two per iteration: `fcmeq` of `x` with itself
    /// (the mask of the scalar), `fmax` / `fmin` with -1 and 1 (they equal the clamp on
    /// every value that is not NaN, and the mask takes NaN to `+0` whatever they give), the
    /// `and`, then `depth x'`, `+ 1` and `carrier u` without fusion, and `st2` of the values
    /// with a zero vector writes the pairs `(re, 0)`. The operations and their order are the
    /// scalar's on every lane, so the bits are the same. Returns the number of samples
    /// done.
    pub(crate) fn am_c32(
        t: Neon,
        carrier: f32,
        depth: f32,
        input: &[f32],
        out: &mut [[f32; 2]],
    ) -> usize {
        let (lo, hi, zero) = (vdupq_n_f32(-1.0), vdupq_n_f32(1.0), vdupq_n_f32(0.0));
        let am = |x: float32x4_t| {
            let keep = vceqq_f32(x, x);
            let c = vminq_f32(vmaxq_f32(x, lo), hi);
            let c = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(c), keep));
            vmulq_n_f32(vaddq_f32(vmulq_n_f32(c, depth), hi), carrier)
        };
        let step = |i: &[f32; 4], o: &mut [[f32; 2]; 4]| {
            let re = am(f32x4::from_slice(t, i).into());
            // SAFETY: `o` is exactly 4 pairs (8 floats), which `vst2q_f32` writes.
            unsafe { vst2q_f32(o.as_flattened_mut().as_mut_ptr(), float32x4x2_t(re, zero)) };
        };
        let n = input.len().min(out.len()) / 4 * 4;
        let (ib, _) = input.split_at(n);
        let (ob, _) = out.split_at_mut(n);
        let (ib, _) = ib.as_chunks::<4>();
        let (ob, _) = ob.as_chunks_mut::<4>();
        let (i2, ir) = ib.as_chunks::<2>();
        let (o2, or) = ob.as_chunks_mut::<2>();
        for ([i0, i1], [o0, o1]) in i2.iter().zip(o2) {
            step(i0, o0);
            step(i1, o1);
        }
        for (i, o) in ir.iter().zip(or) {
            step(i, o);
        }
        n
    }
);

fearless_simd::kernel!(
    pub(crate) fn am(t: Neon, c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) -> usize {
        let (cv, mv, zero) = (vdupq_n_s16(c), vdupq_n_s16(m), vdupq_n_s16(0));
        blocks!(input, out, 8, |i, o| {
            let x = i16x8::from_slice(t, i).into();
            let r = vqrdmulhq_s16(vqrdmulhq_s16(x, mv), cv);
            let re = vqaddq_s16(r, cv);
            let (o0, o1) = o.as_flattened_mut().split_at_mut(8);
            i16x8::simd_from(t, vzip1q_s16(re, zero)).store_slice(o0);
            i16x8::simd_from(t, vzip2q_s16(re, zero)).store_slice(o1);
        })
    }
);
