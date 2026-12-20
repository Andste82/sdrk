//! [`Split`] on AArch64: `ld2` and `st2` deinterleave and interleave while loading and storing
//! (`fearless_simd` loads and shuffles: three instructions each way instead of one).

use core::arch::aarch64::{float32x4x2_t, vld2q_f32, vst2q_f32};
use fearless_simd::prelude::*;
use fearless_simd::{Neon, SimdFrom, f32x4};

use crate::generic::mix::Split;

/// [`Split`] with `ld2` and `st2`.
#[derive(Clone, Copy)]
pub(crate) struct Ld2;

impl Split<Neon> for Ld2 {
    #[inline(always)]
    fn load(self, simd: Neon, x: &[f32]) -> (f32x4<Neon>, f32x4<Neon>) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn kernel(t: Neon, x: &[f32; 8]) -> (f32x4<Neon>, f32x4<Neon>) {
                // SAFETY: `x` is the 8 values that `vld2q_f32` reads.
                let v = unsafe { vld2q_f32(x.as_ptr()) };
                (f32x4::simd_from(t, v.0), f32x4::simd_from(t, v.1))
            }
        );
        match x.first_chunk::<8>() {
            Some(x) => kernel(simd, x),
            None => (f32x4::splat(simd, 0.0), f32x4::splat(simd, 0.0)),
        }
    }

    #[inline(always)]
    fn store(self, simd: Neon, re: f32x4<Neon>, im: f32x4<Neon>, y: &mut [f32]) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn kernel(_t: Neon, re: f32x4<Neon>, im: f32x4<Neon>, y: &mut [f32; 8]) {
                // SAFETY: `y` is the 8 values that `vst2q_f32` writes.
                unsafe { vst2q_f32(y.as_mut_ptr(), float32x4x2_t(re.into(), im.into())) }
            }
        );
        if let Some(y) = y.first_chunk_mut::<8>() {
            kernel(simd, re, im, y);
        }
    }
}

/// The `CQ15` path of NEON: eight samples per step, deinterleaved by `ld2`, the products
/// widened with `smull`/`smlsl`/`smlal` and narrowed by `sqrshrn #15`, which is the
/// `round_shift` and `sat16` of `cq15_mul` (the sums are exact in `i32`).
#[cfg(feature = "nco-tables")]
#[allow(unsafe_code)]
pub(crate) mod neon_q15 {
    use core::arch::aarch64::{
        int16x8x2_t, vaddq_u32, vdupq_n_u32, vget_low_s16, vld1q_u32, vld2q_s16, vmlal_high_s16,
        vmlal_s16, vmlsl_high_s16, vmlsl_s16, vmull_high_s16, vmull_s16, vqrshrn_high_n_s32,
        vqrshrn_n_s32, vreinterpretq_s16_u32, vst2q_s16, vuzp1q_s16, vuzp2q_s16,
    };

    use crate::aarch64::table::cos_sin_q15_x4;
    use crate::generic::mix::{q15_vectors, ramp};

    fearless_simd::kernel!(
        pub(crate) fn rotate_neon(_t: Neon, phase: u32, inc: u32, x: &[i16], y: &mut [i16]) {
            let r = ramp::<4>(phase, inc);
            // SAFETY: `r` is the four `u32` that `vld1q_u32` reads.
            let mut p = unsafe { vld1q_u32(r.as_ptr()) };
            let half = vdupq_n_u32(inc.wrapping_mul(4));
            let step = vdupq_n_u32(inc.wrapping_mul(8));
            q15_vectors::<16>(x, y, |xv, yv| {
                let (Some(xv), Some(yv)) = (xv.first_chunk::<16>(), yv.first_chunk_mut::<16>())
                else {
                    return;
                };
                // SAFETY: `xv` is the 16 values that `vld2q_s16` reads.
                let v = unsafe { vld2q_s16(xv.as_ptr()) };
                let (xr, xi) = (v.0, v.1);
                let lo = vreinterpretq_s16_u32(cos_sin_q15_x4(p));
                let hi = vreinterpretq_s16_u32(cos_sin_q15_x4(vaddq_u32(p, half)));
                let (c, s) = (vuzp1q_s16(lo, hi), vuzp2q_s16(lo, hi));
                let (xr0, xi0) = (vget_low_s16(xr), vget_low_s16(xi));
                let (c0, s0) = (vget_low_s16(c), vget_low_s16(s));
                let re0 = vmlsl_s16(vmull_s16(xr0, c0), xi0, s0);
                let re1 = vmlsl_high_s16(vmull_high_s16(xr, c), xi, s);
                let im0 = vmlal_s16(vmull_s16(xr0, s0), xi0, c0);
                let im1 = vmlal_high_s16(vmull_high_s16(xr, s), xi, c);
                let re = vqrshrn_high_n_s32::<15>(vqrshrn_n_s32::<15>(re0), re1);
                let im = vqrshrn_high_n_s32::<15>(vqrshrn_n_s32::<15>(im0), im1);
                // SAFETY: `yv` is the 16 values that `vst2q_s16` writes.
                unsafe { vst2q_s16(yv.as_mut_ptr(), int16x8x2_t(re, im)) };
                p = vaddq_u32(p, step);
            });
        }
    );
}
