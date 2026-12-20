//! `C32`: the squares of a register of interleaved samples are added in adjacent pairs
//! with `faddp` (`re*re + im*im`, the operations of the scalar, no fused multiply-add),
//! and the results of two registers are stored as one pair (`stp`).
//!
//! `CQ15`: `ld4` loads 16 samples split into the real and the imaginary parts of the even
//! and of the odd samples, and `st2` stores the even and the odd results interleaved again,
//! so a step of 16 samples takes two memory instructions. `sqdmull`/`sqdmlal` form
//! `2 (re*re + im*im)` with saturation at `2^31 - 1`, and the rounding saturating narrowing
//! `sqrshrn #16` gives `(re*re + im*im + 2^14) >> 15` limited to 32767: the doubled sum is
//! exact below `2^31`, and where it saturates the result is above 32767 as well.
#![allow(unsafe_code)]

use core::arch::aarch64::{
    float32x4_t, float32x4x2_t, float32x4x4_t, int16x8_t, int16x8x2_t, int16x8x4_t, uint16x8_t,
    uint32x4_t, vaddq_f32, vaddq_u16, vcgtq_u32, vcvtq_f32_u32, vdupq_n_f32, vdupq_n_u16,
    vfmaq_f32, vget_low_s16, vget_low_u16, vld2q_f32, vld2q_s16, vld4q_s16, vmaxnmq_f32, vminq_u16,
    vmlal_high_s16, vmlal_s16, vmull_high_s16, vmull_high_u16, vmull_s16, vmull_u16, vmulq_f32,
    vpaddq_f32, vqdmlal_high_s16, vqdmlal_s16, vqdmull_high_s16, vqdmull_s16, vqrdmulhq_s16,
    vqrshrn_high_n_s32, vqrshrn_n_s32, vreinterpretq_s16_u16, vreinterpretq_u16_u32,
    vreinterpretq_u32_f32, vreinterpretq_u32_s32, vrsqrteq_f32, vrsqrtsq_f32, vst1q_s16, vst2q_f32,
    vst2q_s16, vsubq_u16, vsubq_u32, vuzp1q_u16, vzip1q_s16, vzip2q_s16,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x8, f32x16, i16x8};

use crate::generic::spectrum::{Split, UNROLL, split, steps, window_steps};

/// The 8 values of `x` (4 samples) split into the real and the imaginary parts.
#[inline(always)]
fn load2_f32(x: &[f32; 8]) -> float32x4x2_t {
    // SAFETY: `vld2q_f32` reads 8 consecutive `f32` with no alignment requirement beyond
    // that of `f32`, and `x` holds exactly 8. NEON is part of the AArch64 baseline.
    unsafe { vld2q_f32(x.as_ptr()) }
}

/// Stores the real and the imaginary parts of 4 samples interleaved into `o`.
#[inline(always)]
fn store2_f32(o: &mut [f32; 8], re: float32x4_t, im: float32x4_t) {
    // SAFETY: `vst2q_f32` writes 8 consecutive `f32` with no alignment requirement beyond
    // that of `f32`, and `o` holds exactly 8 and is borrowed exclusively.
    unsafe { vst2q_f32(o.as_mut_ptr(), float32x4x2_t(re, im)) }
}

fearless_simd::kernel!(
    pub(crate) fn window_f32(t: Neon, input: &[f32], out: &mut [f32], w: &[f32]) -> usize {
        // `ld2` splits the samples into their real and imaginary parts, both are multiplied
        // by the weights as they are, and `st2` interleaves them again: no shuffle of the
        // weights. Four steps per iteration, which advance the pointers by post-indexing.
        window_steps!(input, out, w, 4, |i, o, wv| {
            let wv: float32x4_t = f32x4::load_array_ref(t, wv).into();
            let x = load2_f32(i);
            store2_f32(o, vmulq_f32(x.0, wv), vmulq_f32(x.1, wv));
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn window_q15(t: Neon, input: &[i16], out: &mut [i16], w: &[i16]) -> usize {
        // `sqrdmulh` is `sat((2 x w + 2^15) >> 16)`, which is `q15_mul` exactly, saturation
        // of `(-32768)^2` included; `zip1`/`zip2` duplicate each weight for both parts.
        window_steps!(input, out, w, 8, |i, o, wv| {
            let wv: int16x8_t = i16x8::load_array_ref(t, wv).into();
            let (i0, i1) = i.split_at(8);
            let (o0, o1) = o.split_at_mut(8);
            let x0: int16x8_t = i16x8::from_slice(t, i0).into();
            let x1: int16x8_t = i16x8::from_slice(t, i1).into();
            i16x8::simd_from(t, vqrdmulhq_s16(x0, vzip1q_s16(wv, wv))).store_slice(o0);
            i16x8::simd_from(t, vqrdmulhq_s16(x1, vzip2q_s16(wv, wv))).store_slice(o1);
        })
    }
);

/// The 32 values of `x` (16 samples) split four ways: the real parts of the even samples,
/// their imaginary parts, then the same of the odd samples.
#[inline(always)]
fn load4(x: &[i16; 32]) -> int16x8x4_t {
    // SAFETY: `vld4q_s16` reads 32 consecutive `i16` with no alignment requirement beyond
    // that of `i16`, and `x` holds exactly 32. NEON is part of the AArch64 baseline.
    unsafe { vld4q_s16(x.as_ptr()) }
}

/// Stores the results of the even and of the odd samples interleaved into `o`.
#[inline(always)]
fn store2(o: &mut [i16; 16], even: int16x8_t, odd: int16x8_t) {
    // SAFETY: `vst2q_s16` writes 16 consecutive `i16` with no alignment requirement beyond
    // that of `i16`, and `o` holds exactly 16 and is borrowed exclusively.
    unsafe { vst2q_s16(o.as_mut_ptr(), int16x8x2_t(even, odd)) }
}

fearless_simd::kernel!(
    pub(crate) fn mag_sq_f32(t: Neon, input: &[f32], out: &mut [f32]) -> usize {
        steps!(input, out, 8, UNROLL, |i, o| {
            let x: float32x4x4_t = f32x16::load_array_ref(t, i).into();
            let (a, b) = (vmulq_f32(x.0, x.0), vmulq_f32(x.1, x.1));
            let (c, d) = (vmulq_f32(x.2, x.2), vmulq_f32(x.3, x.3));
            let sums = float32x4x2_t(vpaddq_f32(a, b), vpaddq_f32(c, d));
            f32x8::simd_from(t, sums).store_array(o);
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn mag_sq_q15(t: Neon, input: &[i16], out: &mut [i16]) -> usize {
        macro_rules! mag {
            ($re:expr, $im:expr) => {{
                let (re, im) = ($re, $im);
                let lo = vqdmull_s16(vget_low_s16(re), vget_low_s16(re));
                let lo = vqdmlal_s16(lo, vget_low_s16(im), vget_low_s16(im));
                let hi = vqdmlal_high_s16(vqdmull_high_s16(re, re), im, im);
                vqrshrn_high_n_s32::<16>(vqrshrn_n_s32::<16>(lo), hi)
            }};
        }
        // One step per iteration: the loads and stores then advance their pointers
        // themselves (post-index), which `ld4`/`st2` need for want of an offset form.
        steps!(input, out, 16, 1, |i, o| {
            let x = load4(i);
            store2(o, mag!(x.0, x.1), mag!(x.2, x.3));
        })
    }
);

/// The 16 values of `x` (8 samples) split into the real and the imaginary parts.
#[inline(always)]
fn load2(x: &[i16; 16]) -> int16x8x2_t {
    // SAFETY: `vld2q_s16` reads 16 consecutive `i16` with no alignment requirement beyond
    // that of `i16`, and `x` holds exactly 16. NEON is part of the AArch64 baseline.
    unsafe { vld2q_s16(x.as_ptr()) }
}

/// Stores the 8 results.
#[inline(always)]
fn store1(o: &mut [i16; 8], v: int16x8_t) {
    // SAFETY: `vst1q_s16` writes 8 consecutive `i16` with no alignment requirement beyond
    // that of `i16`, and `o` holds exactly 8 and is borrowed exclusively.
    unsafe { vst1q_s16(o.as_mut_ptr(), v) }
}

fearless_simd::kernel!(
    pub(crate) fn mag_q15(t: Neon, input: &[i16], out: &mut [i16]) -> usize {
        // The rounded roots of the sums of squares (`s`, at most `2^31`, as `u32`): the
        // smallest `y` with `y (y + 1) >= s`, which is the root rounded to the nearest
        // integer (O7, D3522). The root of the single-precision `s` comes from the
        // reciprocal square root estimate and two Newton steps (`frsqrte`, `frsqrts`): the
        // vector `fsqrt` occupies the divider for 34 cycles per four lanes on `cortex-a72`,
        // the estimate and the steps take one cycle each. Both instructions are defined
        // exactly by the architecture, so every core gives the same bits. The estimate `r`
        // is within 0.02 of `sqrt(s)` (the conversion of `s`, the estimate after two steps
        // and the product), so `r - 1/4` lies in `(sqrt(s) - 0.27, sqrt(s))`; as
        // `y - 1/2 < sqrt(s) <= y + 1/2`, that value rounded to an integer either way is
        // `y` or `y - 1`, never above `y`. `r - 1/4` comes from one fused multiply-add,
        // and the rounding to an integer is the addition of `2^23` (the integer is then in
        // the low bits of the float; `fcvtau` is a two-cycle instruction of one pipeline on
        // `cortex-a76`); the maximum with `2^23` turns the NaN of `s = 0` (`0 * inf`) into
        // 0. The roots fit 16 bits (the largest is 46341), so one
        // test per sample with the widening 16-bit product, `s > y_est (y_est + 1)`, adds
        // the one that may be missing, and the minimum applies the limit 32767. Proven by
        // the sweep over all 2^32 raw pairs (`mag_cq15_exhaustive_every_raw_pair`, nightly).
        let magic = vdupq_n_f32(8_388_608.0);
        let bias = vdupq_n_f32(-0.25);
        // A closure, not a macro: the expansions would exceed the stack frame the lint
        // allows. It inherits the target features of the function and is inlined.
        let estimate = |s: uint32x4_t| -> uint16x8_t {
            let f = vcvtq_f32_u32(s);
            let e = vrsqrteq_f32(f);
            let e = vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(f, e), e));
            let e = vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(f, e), e));
            let t = vmaxnmq_f32(vaddq_f32(vfmaq_f32(bias, f, e), magic), magic);
            vreinterpretq_u16_u32(vsubq_u32(
                vreinterpretq_u32_f32(t),
                vreinterpretq_u32_f32(magic),
            ))
        };
        let one = vdupq_n_u16(1);
        let limit = vdupq_n_u16(32767);
        // One step per iteration: `ld2` has no offset form, only the post-index form of the
        // loop.
        steps!(input, out, 8, 1, |i, o| {
            let x = load2(i);
            let (re, im) = (x.0, x.1);
            // Products of at most `2^30`; the sum of two is at most `2^31`, which the
            // unsigned lanes hold (the signed `smlal` wraps to the same bits).
            let lo = vreinterpretq_u32_s32(vmlal_s16(
                vmull_s16(vget_low_s16(re), vget_low_s16(re)),
                vget_low_s16(im),
                vget_low_s16(im),
            ));
            let hi = vreinterpretq_u32_s32(vmlal_high_s16(vmull_high_s16(re, re), im, im));
            // The low halves of the 32-bit lanes: the estimates as 16-bit lanes.
            let y = vuzp1q_u16(estimate(lo), estimate(hi));
            let y1 = vaddq_u16(y, one);
            let p_lo = vmull_u16(vget_low_u16(y), vget_low_u16(y1));
            let p_hi = vmull_high_u16(y, y1);
            // The masks are all ones (-1) where true.
            let up = vuzp1q_u16(
                vreinterpretq_u16_u32(vcgtq_u32(lo, p_lo)),
                vreinterpretq_u16_u32(vcgtq_u32(hi, p_hi)),
            );
            store1(o, vreinterpretq_s16_u16(vminq_u16(vsubq_u16(y, up), limit)));
        })
    }
);
