//! The path of NEON: four lanes per block, `clz` and variable shifts for the octave, four lane
//! loads of the table and `sqrdmulh`. NEON has no 64-bit lane product, so the LCG has two forms
//! with the same bits, chosen per output type by `cargo measure` (cycles per value, reference
//! `cortex-a72` / counter `cortex-a76`):
//!
//! - `f32` (and `C32`): the LCG on the split low and high words of the states (`umlal` and
//!   `mla`) and the output function in NEON (`ushl` for the rotation): 8.04 / 7.07, against
//!   8.62 / 6.83 in the hybrid form (7 % slower on the reference model, 3 % faster on the
//!   counter-model; the sum decides).
//! - `Q15` (and `CQ15`): the hybrid form, four LCG states in general registers (`madd`) and the
//!   output function in scalar code, then the inverse CDF in NEON: 7.88 / 6.80, against 7.94 /
//!   7.05 with the vector LCG (faster on both models).

use core::arch::aarch64::{
    int32x4_t, uint32x4_t, uint64x2_t, vaddq_u32, vandq_u32, vclzq_u32, vcvtq_f32_s32, vdupq_n_f32,
    vdupq_n_s32, vdupq_n_s64, vdupq_n_u32, vdupq_n_u64, veorq_s32, veorq_u32, vget_low_s32,
    vget_low_u32, vgetq_lane_u32, vmlal_high_s32, vmlal_high_u32, vmlal_s32, vmlal_u32, vmlaq_u32,
    vmulq_f32, vmulq_u32, vnegq_s32, vorrq_u32, vqmovn_high_s32, vqmovn_s32, vqrdmulhq_s16,
    vreinterpretq_s16_u32, vreinterpretq_s32_s64, vreinterpretq_s32_u32, vreinterpretq_u32_s16,
    vreinterpretq_u32_u64, vshlq_s64, vshlq_u32, vshrq_n_s32, vshrq_n_u32, vsliq_n_u32, vsubq_s32,
    vsubq_u32, vuzp1q_s32, vuzp1q_u32, vuzp2q_u32,
};

use fearless_simd::{Neon, f32x4, i16x8, prelude::*, u32x4};
use sdrk_core::kernels::noise::{GaussScale, Pcg32, normal_q17};

use crate::generic::noise::{Lanes, Q15Shift, drive, entry, pipeline};

/// Four LCG states as their low and high words.
#[derive(Clone, Copy)]
struct Split {
    lo: uint32x4_t,
    hi: uint32x4_t,
}

/// The jump of four draws: the words of `a`, and `c`.
#[derive(Clone, Copy)]
struct Jump {
    a_lo: uint32x4_t,
    a_hi: uint32x4_t,
    c: uint64x2_t,
}

/// The lane states and the jump of a block.
#[target_feature(enable = "neon")]
#[inline]
fn start(t: Neon, l: &Lanes<4>) -> (Split, Jump) {
    let lo = l.s.map(|s| s as u32);
    let hi = l.s.map(|s| (s >> 32) as u32);
    (
        Split {
            lo: u32x4::from_slice(t, &lo).into(),
            hi: u32x4::from_slice(t, &hi).into(),
        },
        Jump {
            a_lo: vdupq_n_u32(l.a as u32),
            a_hi: vdupq_n_u32((l.a >> 32) as u32),
            c: vdupq_n_u64(l.c),
        },
    )
}

/// `a · s + c` per state: `c + lo · a_lo` widened (`umlal`, `umlal2`), the cross terms
/// `hi · a_lo + lo · a_hi` modulo 2^32 added to the high words.
#[target_feature(enable = "neon")]
#[inline]
fn step(s: Split, j: Jump) -> Split {
    let pe = vreinterpretq_u32_u64(vmlal_u32(j.c, vget_low_u32(s.lo), vget_low_u32(j.a_lo)));
    let po = vreinterpretq_u32_u64(vmlal_high_u32(j.c, s.lo, j.a_lo));
    let cross = vmlaq_u32(vmulq_u32(s.hi, j.a_lo), s.lo, j.a_hi);
    Split {
        lo: vuzp1q_u32(pe, po),
        hi: vaddq_u32(vuzp2q_u32(pe, po), cross),
    }
}

/// The four draws of the states: `xorshifted = (s >> 27) ^ (s >> 45)` in 32 bits from the
/// words, rotated right by `s >> 59` (a left shift by 32 gives 0, so `rot = 0` is right).
#[target_feature(enable = "neon")]
#[inline]
fn draws(s: Split) -> uint32x4_t {
    let xs = veorq_u32(
        vsliq_n_u32::<5>(vshrq_n_u32::<27>(s.lo), s.hi),
        vshrq_n_u32::<13>(s.hi),
    );
    let rot = vreinterpretq_s32_u32(vshrq_n_u32::<27>(s.hi));
    vorrq_u32(
        vshlq_u32(xs, vnegq_s32(rot)),
        vshlq_u32(xs, vsubq_s32(vdupq_n_s32(32), rot)),
    )
}

/// The first half of the inverse CDF of four draws: the table indices, the fractions and
/// the signs.
#[derive(Clone, Copy)]
struct Prepared {
    idx: uint32x4_t,
    frac: uint32x4_t,
    sign: int32x4_t,
}

/// The draws of the next block and its first half; the generator steps.
#[target_feature(enable = "neon")]
#[inline]
fn prepare(s: &mut Split, j: Jump) -> Prepared {
    let r = draws(*s);
    *s = step(*s, j);
    transform(r)
}

/// The hybrid form: the four LCG states in general registers (`madd`) and the output
/// function in scalar code, the inverse CDF in NEON.
#[target_feature(enable = "neon")]
#[inline]
fn prepare_scalar(t: Neon, s: &mut [u64; 4], a: u64, c: u64) -> Prepared {
    let r = s.map(sdrk_core::kernels::noise::pcg32_output);
    *s = s.map(|x| x.wrapping_mul(a).wrapping_add(c));
    transform(u32x4::from_slice(t, &r).into())
}

/// The first half of the inverse CDF of the draws `r`.
#[target_feature(enable = "neon")]
#[inline]
fn transform(r: uint32x4_t) -> Prepared {
    let x = vsliq_n_u32::<1>(vdupq_n_u32(1), r);
    let c = vclzq_u32(x);
    let n = vshlq_u32(x, vreinterpretq_s32_u32(c));
    Prepared {
        // `(L << 5) | sub` with `L = 31 - c`.
        idx: vsliq_n_u32::<5>(vshrq_n_u32::<26>(n), vsubq_u32(vdupq_n_u32(31), c)),
        frac: vandq_u32(vshrq_n_u32::<11>(n), vdupq_n_u32(0x7FFF)),
        sign: vshrq_n_s32::<31>(vreinterpretq_s32_u32(r)),
    }
}

/// The second half: the table entries, the interpolation and the sign, `zq` of the block.
#[target_feature(enable = "neon")]
#[inline]
fn finish(t: Neon, p: Prepared) -> int32x4_t {
    let e = [
        entry(vgetq_lane_u32::<0>(p.idx)),
        entry(vgetq_lane_u32::<1>(p.idx)),
        entry(vgetq_lane_u32::<2>(p.idx)),
        entry(vgetq_lane_u32::<3>(p.idx)),
    ];
    let ent: uint32x4_t = u32x4::from_slice(t, &e).into();
    let slope = vreinterpretq_s16_u32(vandq_u32(ent, vdupq_n_u32(0xFFF)));
    let prod = vreinterpretq_u32_s16(vqrdmulhq_s16(slope, vreinterpretq_s16_u32(p.frac)));
    let mag = vreinterpretq_s32_u32(vsubq_u32(vshrq_n_u32::<12>(ent), prod));
    vsubq_s32(veorq_s32(mag, p.sign), p.sign)
}

/// Runs `emit` on every chunk of `C = 4 K` values of `body` with `zq` of its `K` blocks
/// ([`pipeline`]), with the LCG in general registers (`SCALAR_LCG`, the hybrid form) or in
/// NEON.
#[target_feature(enable = "neon")]
#[inline]
fn blocks<V, const C: usize, const K: usize, const SCALAR_LCG: bool>(
    t: Neon,
    l: &Lanes<4>,
    body: &mut [V],
    emit: impl FnMut([int32x4_t; K], &mut [V]),
) {
    if SCALAR_LCG {
        let mut s = l.s;
        let (a, c) = (l.a, l.c);
        pipeline::<_, _, _, C, K>(
            body,
            || prepare_scalar(t, &mut s, a, c),
            |p| finish(t, p),
            emit,
        );
        return;
    }
    let (mut s, j) = start(t, l);
    pipeline::<_, _, _, C, K>(body, || prepare(&mut s, j), |p| finish(t, p), emit);
}

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn f32_neon(t: Neon, rng: &mut Pcg32, scale: GaussScale, out: &mut [f32]) {
        let scalar = |r| scale.f32_value(normal_q17(r));
        drive::<f32, 4, 4>(rng, out, scalar, |l: &Lanes<4>, body: &mut [f32]| {
            let s17 = vdupq_n_f32(scale.s17());
            blocks::<_, 4, 1, false>(t, l, body, |[zq], chunk: &mut [f32]| {
                let v = vmulq_f32(vcvtq_f32_s32(zq), s17);
                f32x4::simd_from(t, v).store_slice(chunk);
            });
        });
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn q15_neon(t: Neon, rng: &mut Pcg32, scale: GaussScale, out: &mut [i16]) {
        let scalar = |r| scale.q15_value(normal_q17(r)).0;
        let q = Q15Shift::new(scale);
        let ms = vdupq_n_s32(q.ms as i32);
        let half = vdupq_n_s64(q.half as i64);
        let shift = vdupq_n_s64(-i64::from(q.sh));
        // `floor((zq · ms + half) / 2^sh)` with the signed product and shift.
        let exact = |zq: int32x4_t| {
            let pe = vshlq_s64(vmlal_s32(half, vget_low_s32(zq), vget_low_s32(ms)), shift);
            let po = vshlq_s64(vmlal_high_s32(half, zq, ms), shift);
            vuzp1q_s32(vreinterpretq_s32_s64(pe), vreinterpretq_s32_s64(po))
        };
        drive::<i16, 4, 8>(rng, out, scalar, |l: &Lanes<4>, body: &mut [i16]| {
            blocks::<_, 8, 2, true>(t, l, body, |[z0, z1], chunk: &mut [i16]| {
                let p = vqmovn_high_s32(vqmovn_s32(exact(z0)), exact(z1));
                i16x8::simd_from(t, p).store_slice(chunk);
            });
        });
    }
);
