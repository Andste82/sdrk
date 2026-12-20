use core::arch::aarch64::{
    float32x4_t, int8x16_t, int32x4_t, uint8x16_t, uint32x4_t, vcltq_f32, vcvtnq_s32_f32,
    vdupq_n_f32, vdupq_n_s8, vdupq_n_u8, veorq_u8, vfmaq_f32, vminq_s8, vmulq_n_f32, vorrq_s8,
    vqmovn_high_s16, vqmovn_high_s32, vqmovn_s16, vqmovn_s32, vreinterpretq_s8_u8,
    vreinterpretq_u8_s8, vreinterpretq_u8_s16, vreinterpretq_u8_u16, vreinterpretq_u16_u32,
    vuzp1q_u8, vuzp1q_u16,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, u8x16};

use crate::generic::convert::Kind;
use crate::generic::convert_out::{BELOW, C, S8, S16, quarters, run};

fearless_simd::kernel!(
    /// NEON over whole vectors; returns the number of floats done. `fcvtns` rounds to even,
    /// saturates and gives 0 for NaN, `sqxtn` saturates; `CU8` is bounded by -1 per byte
    /// where `x * 128 < -2^-47` (see the module documentation).
    #[inline(always)]
    pub(crate) fn neon(t: Neon, kind: Kind, input: &[f32], out: &mut [u8]) -> usize {
        let below = vdupq_n_f32(BELOW);
        let minus_c = vdupq_n_f32(-C);
        let s8 = vdupq_n_f32(S8);
        let low = vdupq_n_s8(i8::MAX);
        let sign = vdupq_n_u8(0x80);
        let load = |x: &[f32]| -> float32x4_t { f32x4::from_slice(t, x).into() };
        let signed = |x: &[f32], s: f32| -> int32x4_t { vcvtnq_s32_f32(vmulq_n_f32(load(x), s)) };
        let store = |o: &mut [u8], q: uint8x16_t| {
            let q: u8x16<_> = q.simd_into(t);
            q.store_slice(o);
        };
        // 4 vectors to 16 saturated bytes.
        let bytes = |[a, b, c, d]: [int32x4_t; 4]| -> int8x16_t {
            let lo = vqmovn_high_s32(vqmovn_s32(a), b);
            let hi = vqmovn_high_s32(vqmovn_s32(c), d);
            vqmovn_high_s16(vqmovn_s16(lo), hi)
        };
        // 4 lane masks to 16 byte masks.
        let masks = |[a, b, c, d]: [uint32x4_t; 4]| -> int8x16_t {
            let lo = vuzp1q_u16(vreinterpretq_u16_u32(a), vreinterpretq_u16_u32(b));
            let hi = vuzp1q_u16(vreinterpretq_u16_u32(c), vreinterpretq_u16_u32(d));
            vreinterpretq_s8_u8(vuzp1q_u8(
                vreinterpretq_u8_u16(lo),
                vreinterpretq_u8_u16(hi),
            ))
        };
        match kind {
            Kind::I16 => run(input, out, 8, 16, 8, |i, o| {
                let (a, b) = i.split_at(4);
                let q = vqmovn_high_s32(vqmovn_s32(signed(a, S16)), signed(b, S16));
                store(o, vreinterpretq_u8_s16(q));
            }),
            Kind::I8 => run(input, out, 16, 16, 8, |i, o| {
                store(
                    o,
                    vreinterpretq_u8_s8(bytes(quarters(i).map(|x| signed(x, S8)))),
                );
            }),
            // `rint(x * 128 - C)` in one `fmla`, bounded by -1 where `x < -2^-54` (the
            // compare is false for NaN, whose conversion gives 0).
            Kind::U8 => run(input, out, 16, 16, 4, |i, o| {
                let x = quarters(i).map(load);
                let q = bytes(x.map(|x| vcvtnq_s32_f32(vfmaq_f32(minus_c, x, s8))));
                let limit = vorrq_s8(masks(x.map(|x| vcltq_f32(x, below))), low);
                store(o, veorq_u8(vreinterpretq_u8_s8(vminq_s8(q, limit)), sign));
            }),
        }
    }
);
