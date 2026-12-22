//! The level-specific lookups of NEON (see `crate::x86::table`).

use core::arch::aarch64::{
    float32x4_t, float64x2_t, uint32x4_t, vaddq_f32, vaddq_s16, vandq_u32, vcombine_s16,
    vcreate_s16, vcvtq_f32_u32, vdupq_n_u32, vgetq_lane_u32, vgetq_lane_u64, vmulq_f32,
    vqrdmulhq_s16, vreinterpretq_f32_f64, vreinterpretq_f32_u64, vreinterpretq_f64_f32,
    vreinterpretq_s16_u32, vreinterpretq_u32_s16, vreinterpretq_u64_u32, vshrq_n_u32, vsliq_n_u32,
    vuzp1q_f32, vuzp1q_u32, vuzp2q_f32, vuzp2q_u32, vzip1q_f32, vzip1q_f64, vzip2q_f32, vzip2q_f64,
};

use core::arch::aarch64::{vdupq_n_f32, vsubq_f32};

use fearless_simd::{Neon, f32x4, prelude::*, u64x2};
use sdrk_core::tables::PHASE_UNIT_F32;

use crate::generic::table::{entry_f32, entry_q15};

/// The interpolation fractions `p & 0xF_FFFF` of four phases (the weights of the scaled
/// differences).
#[target_feature(enable = "neon")]
#[inline]
fn fraction_x4(p: uint32x4_t) -> float32x4_t {
    vcvtq_f32_u32(vandq_u32(p, vdupq_n_u32(0xF_FFFF)))
}

/// Interleaved `(cos, sin)` of four phases: samples 0 and 1, samples 2 and 3.
#[target_feature(enable = "neon")]
#[inline]
pub(crate) fn cos_sin_f32_x4(simd: Neon, p: uint32x4_t) -> (float32x4_t, float32x4_t) {
    let f = fraction_x4(p);
    let i = vshrq_n_u32::<20>(p);
    let load = |i: u32| vreinterpretq_f64_f32(f32x4::simd_from(simd, entry_f32(i)).into());
    let e0 = load(vgetq_lane_u32::<0>(i));
    let e1 = load(vgetq_lane_u32::<1>(i));
    let e2 = load(vgetq_lane_u32::<2>(i));
    let e3 = load(vgetq_lane_u32::<3>(i));
    let interp = |e0: float64x2_t, e1: float64x2_t, f: float32x4_t| {
        let a = vreinterpretq_f32_f64(vzip1q_f64(e0, e1));
        let d = vreinterpretq_f32_f64(vzip2q_f64(e0, e1));
        vaddq_f32(a, vmulq_f32(d, f))
    };
    (
        interp(e0, e1, vzip1q_f32(f, f)),
        interp(e2, e3, vzip2q_f32(f, f)),
    )
}

/// The cosines and the sines of the `C32` oscillator (`nco_f32` of the scalar) of four
/// phases `p`, planar (K-oscillate-4): the table points `(C, S)` of each lane are one 64-bit
/// word of [`crate::generic::table::NCO_PAIRS_F32`] at the index `p >> 20`, taken from the two
/// 64-bit halves of `p` in general-purpose registers (two moves instead of one per lane), two
/// unzips give `C` and `S` of the four lanes, and the lanes take the scalar's `C - d (S + C h)` and
/// `S + d (C - S h)` themselves. Against the entries of `NCO_F32` in output order this saves the
/// zips of the entries and of `d`, which `cortex-a72` executes in three micro-operations each; the
/// caller stores the two vectors interleaved with `st2`.
#[target_feature(enable = "neon")]
#[inline]
pub(crate) fn nco_f32_x4(simd: Neon, p: uint32x4_t) -> (float32x4_t, float32x4_t) {
    let d = vmulq_f32(fraction_x4(p), vdupq_n_f32(PHASE_UNIT_F32));
    let h = vmulq_f32(d, vdupq_n_f32(0.5));
    let halves = vreinterpretq_u64_u32(p);
    let (a, b) = (vgetq_lane_u64::<0>(halves), vgetq_lane_u64::<1>(halves));
    // The table index of the phase in bits 20 to 31 of a lane: below 4096 = the entries.
    let word = |i: u64| {
        crate::generic::table::NCO_PAIRS_F32
            .get(i as usize)
            .copied()
            .unwrap_or(0)
    };
    let lo = [word(u64::from(a as u32 >> 20)), word(a >> 52)];
    let hi = [word(u64::from(b as u32 >> 20)), word(b >> 52)];
    let lo = vreinterpretq_f32_u64(u64x2::simd_from(simd, lo).into());
    let hi = vreinterpretq_f32_u64(u64x2::simd_from(simd, hi).into());
    let (c, s) = (vuzp1q_f32(lo, hi), vuzp2q_f32(lo, hi));
    let cos = vsubq_f32(c, vmulq_f32(d, vaddq_f32(s, vmulq_f32(c, h))));
    let sin = vaddq_f32(s, vmulq_f32(d, vsubq_f32(c, vmulq_f32(s, h))));
    (cos, sin)
}

/// `(cos, sin)` as a `CQ15` pair per lane of four phases, with `sqrdmulh`.
#[target_feature(enable = "neon")]
#[inline]
pub(crate) fn cos_sin_q15_x4(p: uint32x4_t) -> uint32x4_t {
    let i = vshrq_n_u32::<20>(p);
    let load = |i: u32| vcreate_s16(bytemuck::cast(entry_q15(i)));
    let pair = |a: u32, b: u32| vreinterpretq_u32_s16(vcombine_s16(load(a), load(b)));
    let e01 = pair(vgetq_lane_u32::<0>(i), vgetq_lane_u32::<1>(i));
    let e23 = pair(vgetq_lane_u32::<2>(i), vgetq_lane_u32::<3>(i));
    let a = vreinterpretq_s16_u32(vuzp1q_u32(e01, e23));
    let d = vreinterpretq_s16_u32(vuzp2q_u32(e01, e23));
    let f = vandq_u32(vshrq_n_u32::<5>(p), vdupq_n_u32(0x7FFF));
    let f = vreinterpretq_s16_u32(vsliq_n_u32::<16>(f, f));
    vreinterpretq_u32_s16(vaddq_s16(a, vqrdmulhq_s16(d, f)))
}

fearless_simd::kernel!(
    /// [`cos_sin_q15_x4`] for the generic code.
    #[inline(always)]
    pub(crate) fn q15_neon(t: Neon, p: uint32x4_t) -> uint32x4_t {
        cos_sin_q15_x4(p)
    }
);
