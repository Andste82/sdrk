//! The path of NEON: `ld2` loads and deinterleaves two vectors in one instruction; the product
//! is fused (`fmla`, `fmls`).

use core::arch::aarch64::{float32x4x2_t, vld2q_f32};
use fearless_simd::prelude::*;
use fearless_simd::{Neon, f32x4};

use crate::generic::demod::{discriminator, madd, nmadd};

fearless_simd::kernel!(
    pub(crate) fn discriminate_neon(t: Neon, x: &[f32], p: &[f32], out: &mut [f32], gain: f32) {
        for ((x, p), o) in x
            .chunks_exact(8)
            .zip(p.chunks_exact(8))
            .zip(out.chunks_exact_mut(4))
        {
            // SAFETY: `vld2q_f32` reads 8 floats from the pointer, and `x` and `p` are
            // chunks of exactly 8 floats.
            let (float32x4x2_t(xr, xi), float32x4x2_t(pr, pi)) =
                unsafe { (vld2q_f32(x.as_ptr()), vld2q_f32(p.as_ptr())) };
            let (xr, xi) = (f32x4::simd_from(t, xr), f32x4::simd_from(t, xi));
            let (pr, pi) = (f32x4::simd_from(t, pr), f32x4::simd_from(t, pi));
            let re = madd::<Neon, true>(xr, pr, xi * pi);
            let im = nmadd::<Neon, true>(xr, pi, xi * pr);
            discriminator::<_, true>(t, re, im, gain).store_slice(o);
        }
    }
);
