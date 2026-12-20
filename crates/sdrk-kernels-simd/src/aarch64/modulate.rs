//! The level-specific paths of NEON (see `crate::x86::modulate`).

use core::arch::aarch64::{
    float32x4_t, float64x2_t, int16x8_t, uint32x4_t, vaddq_f64, vaddq_u32, vandq_u32, vcaleq_f32,
    vcvt_f64_f32, vcvt_high_f64_f32, vcvtmq_s64_f64, vcvtq_n_f32_s32, vdupq_laneq_u32, vdupq_n_f32,
    vdupq_n_f64, vdupq_n_u32, vextq_u32, vget_low_f32, vget_low_s16, vgetq_lane_u32, vminvq_u32,
    vmovl_high_s16, vmovl_s16, vmulq_f64, vreinterpretq_s16_u32, vreinterpretq_u32_s64, vuzp1q_u32,
};

use fearless_simd::{f32x4, i16x8, prelude::*};

use crate::aarch64::table::{cos_sin_f32_x4, cos_sin_q15_x4};
use crate::generic::modulate::blocks;

/// The wrapped steps `(floor(x * k + 0.5) as i64) as u32` of four values with
/// `|x * k| <= 2^50`: `fcvtms` converts with the floor, then the low words of the `i64`.
#[target_feature(enable = "neon")]
#[inline]
fn steps_x4(x: float32x4_t, k: float64x2_t) -> uint32x4_t {
    let half = vdupq_n_f64(0.5);
    let lo = vaddq_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(x)), k), half);
    let hi = vaddq_f64(vmulq_f64(vcvt_high_f64_f32(x), k), half);
    vuzp1q_u32(
        vreinterpretq_u32_s64(vcvtmq_s64_f64(lo)),
        vreinterpretq_u32_s64(vcvtmq_s64_f64(hi)),
    )
}

/// The phases `carry + inclusive prefix sum of st` of four steps.
#[target_feature(enable = "neon")]
#[inline]
fn scan_x4(st: uint32x4_t, carry: uint32x4_t) -> uint32x4_t {
    let zero = vdupq_n_u32(0);
    let s = vaddq_u32(st, vextq_u32::<3>(zero, st));
    let s = vaddq_u32(s, vextq_u32::<2>(zero, s));
    vaddq_u32(s, carry)
}

fearless_simd::kernel!(
    pub(crate) fn f32_neon(
        t: Neon,
        k: f64,
        limit: i32,
        phase: u32,
        x: &[f32],
        y: &mut [f32],
    ) -> (usize, u32) {
        let kk = vdupq_n_f64(k);
        let lim = vdupq_n_f32(f32::from_bits(limit as u32));
        let mut carry = vdupq_n_u32(phase);
        let done = blocks(4, x, y, |xb, yb| {
            let start = carry;
            let mut ok = vdupq_n_u32(u32::MAX);
            for (xv, yv) in xb.chunks_exact(4).zip(yb.chunks_exact_mut(8)) {
                let x: float32x4_t = f32x4::from_slice(t, xv).into();
                ok = vandq_u32(ok, vcaleq_f32(x, lim));
                let p = scan_x4(steps_x4(x, kk), carry);
                carry = vdupq_laneq_u32::<3>(p);
                let (o0, o1) = cos_sin_f32_x4(t, p);
                let (d0, d1) = yv.split_at_mut(4);
                f32x4::simd_from(t, o0).store_slice(d0);
                f32x4::simd_from(t, o1).store_slice(d1);
            }
            let ok = vminvq_u32(ok) != 0;
            if !ok {
                carry = start;
            }
            ok
        });
        (done, vgetq_lane_u32::<0>(carry))
    }
);

fearless_simd::kernel!(
    pub(crate) fn q15_neon(t: Neon, k: f64, phase: u32, x: &[i16], y: &mut [i16]) -> (usize, u32) {
        let kk = vdupq_n_f64(k);
        let mut carry = vdupq_n_u32(phase);
        let done = blocks(8, x, y, |xb, yb| {
            for (xv, yv) in xb.chunks_exact(8).zip(yb.chunks_exact_mut(16)) {
                let q: int16x8_t = i16x8::from_slice(t, xv).into();
                for (q, o) in [vmovl_s16(vget_low_s16(q)), vmovl_high_s16(q)]
                    .into_iter()
                    .zip(yv.chunks_exact_mut(8))
                {
                    // `q / 2^15` exactly, as the scalar's input.
                    let p = scan_x4(steps_x4(vcvtq_n_f32_s32::<15>(q), kk), carry);
                    carry = vdupq_laneq_u32::<3>(p);
                    let v = vreinterpretq_s16_u32(cos_sin_q15_x4(p));
                    i16x8::simd_from(t, v).store_slice(o);
                }
            }
            true
        });
        (done, vgetq_lane_u32::<0>(carry))
    }
);
