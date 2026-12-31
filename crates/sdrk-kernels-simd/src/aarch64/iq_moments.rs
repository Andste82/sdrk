//! The NEON paths of `iq_moments` (K-iq_moments-2).
//!
//! `C32`: each half of a block of eight samples is one `ld2` (`vld2q_f32`), which splits four
//! interleaved samples into their real and imaginary parts in the order of the samples (the
//! partial sums 0 to 3 and 4 to 7). The thirty-two registers hold every sum of both halves, so
//! the slice is read once. `fminnm` / `fmaxnm` return the number when one operand is NaN, which
//! is the select of the contract (the powers and the magnitudes are never `-0`, so the order of
//! zeros does not arise).
//!
//! `CQ15`: `ld2` (`vld2q_s16`) splits eight samples into their components; the squares and the
//! product are widened to 32 bits (`smull`, `smull2`) and added pairwise into 64-bit sums
//! (`sadalp`, `uadalp`), the components pairwise into 32-bit sums (`sadalp`). The power
//! `re^2 + im^2` is exact as `u32` and converts with `ucvtf`; `abs` leaves −32768, which is
//! 32768 as `u16`, so the largest component and the clipping compare as `u16`.
#![allow(unsafe_code)]
#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the vector temporaries of the unrolled bodies before \
              optimization; the loops keep them in registers (R061 is checked on the \
              optimised code)"
)]

use core::arch::aarch64::{
    float32x4_t, int32x4_t, uint16x8_t, uint32x4_t, vabsq_f32, vabsq_s16, vaddq_f32, vaddq_u32,
    vcgeq_f32, vcgeq_u16, vcleq_f32, vcvtq_f32_u32, vdupq_n_f32, vdupq_n_s32, vdupq_n_s64,
    vdupq_n_u16, vdupq_n_u32, vdupq_n_u64, vget_low_s16, vld2q_f32, vld2q_s16, vmaxnmq_f32,
    vmaxq_u16, vmaxq_u32, vminnmq_f32, vminq_u32, vmull_high_s16, vmull_s16, vmulq_f32, vmvnq_u32,
    vorrq_u16, vorrq_u32, vpadalq_s16, vpadalq_s32, vpadalq_u32, vreinterpretq_u16_s16,
    vreinterpretq_u32_s32, vst1q_f32, vst1q_s32, vst1q_s64, vst1q_u16, vst1q_u32, vst1q_u64,
    vsubq_f32, vsubq_u16, vsubq_u32,
};
use sdrk_core::kernels::iq_moments::IqMomentsParams;
use sdrk_core::{C32, CQ15};

use crate::generic::iq_moments::{C32Part, Cq15Part, L, Lanes};

/// Floats (or 16-bit values) of a block: eight interleaved samples.
const BLOCK_F: usize = 2 * L;

/// The four lanes of `v`.
#[inline(always)]
fn f4(v: float32x4_t) -> [f32; 4] {
    let mut a = [0.0f32; 4];
    // SAFETY: `a` holds the four floats that `vst1q_f32` writes.
    unsafe { vst1q_f32(a.as_mut_ptr(), v) };
    a
}

/// The four lanes of `v`.
#[inline(always)]
fn u4(v: uint32x4_t) -> [u32; 4] {
    let mut a = [0u32; 4];
    // SAFETY: `a` holds the four values that `vst1q_u32` writes.
    unsafe { vst1q_u32(a.as_mut_ptr(), v) };
    a
}

/// Partial sums 0 to 3 and 4 to 7 as the eight lanes of a sum.
#[inline(always)]
fn join(lo: float32x4_t, hi: float32x4_t) -> Lanes {
    let [a0, a1, a2, a3] = f4(lo);
    let [a4, a5, a6, a7] = f4(hi);
    [a0, a1, a2, a3, a4, a5, a6, a7]
}

/// The sums of one half of a block.
#[derive(Clone, Copy)]
struct Half {
    s: [float32x4_t; 9],
}

fearless_simd::kernel!(
    /// `C32` (the module documentation).
    pub(crate) fn c32_neon(_t: Neon, x: &[f32], p: &IqMomentsParams<C32>) -> C32Part {
        let (blocks, _) = x.as_chunks::<BLOCK_F>();
        let mut part = C32Part::EMPTY;
        part.done = blocks.len() * L;
        let z = vdupq_n_f32(0.0);
        let shift = vdupq_n_f32(p.shift);
        let scale = vdupq_n_f32(p.scale);
        let clip = vdupq_n_f32(p.clip);
        let fmax = vdupq_n_f32(f32::MAX);
        let mut h = [Half { s: [z; 9] }; 2];
        let mut mn = vdupq_n_f32(f32::INFINITY);
        let (mut mx, mut ma) = (z, z);
        let (mut cnt, mut bad) = (vdupq_n_u32(0), vdupq_n_u32(0));
        for b in blocks {
            let (q, _) = b.as_chunks::<8>();
            for (half, xs) in h.iter_mut().zip(q) {
                // SAFETY: `xs` holds the eight floats that `vld2q_f32` reads.
                let v = unsafe { vld2q_f32(xs.as_ptr()) };
                let (re, im) = (v.0, v.1);
                let (rr, qq) = (vmulq_f32(re, re), vmulq_f32(im, im));
                let pp = vaddq_f32(rr, qq);
                let e = vmulq_f32(vsubq_f32(pp, shift), scale);
                let e2 = vmulq_f32(e, e);
                let s = &mut half.s;
                s[0] = vaddq_f32(s[0], re);
                s[1] = vaddq_f32(s[1], im);
                s[2] = vaddq_f32(s[2], rr);
                s[3] = vaddq_f32(s[3], qq);
                s[4] = vaddq_f32(s[4], vmulq_f32(re, im));
                s[5] = vaddq_f32(s[5], e);
                s[6] = vaddq_f32(s[6], e2);
                s[7] = vaddq_f32(s[7], vmulq_f32(e2, e));
                s[8] = vaddq_f32(s[8], vmulq_f32(e2, e2));
                mn = vminnmq_f32(pp, mn);
                mx = vmaxnmq_f32(pp, mx);
                let (ar, ai) = (vabsq_f32(re), vabsq_f32(im));
                ma = vmaxnmq_f32(ar, ma);
                ma = vmaxnmq_f32(ai, ma);
                cnt = vsubq_u32(cnt, vorrq_u32(vcgeq_f32(ar, clip), vcgeq_f32(ai, clip)));
                bad = vsubq_u32(bad, vmvnq_u32(vcleq_f32(pp, fmax)));
            }
        }
        let [h0, h1] = h;
        for ((sum, &a), &b) in part.sums.iter_mut().zip(&h0.s).zip(&h1.s) {
            *sum = join(a, b);
        }
        let nan = vdupq_n_f32(f32::NAN);
        part.join(&join(mn, nan), &join(mx, nan), &join(ma, nan));
        part.clip = u4(cnt).iter().sum();
        part.bad = u4(bad).iter().sum();
        part
    }
);

fearless_simd::kernel!(
    /// `CQ15` (the module documentation).
    pub(crate) fn cq15_neon(_t: Neon, x: &[i16], p: &IqMomentsParams<CQ15>) -> Cq15Part {
        let (blocks, _) = x.as_chunks::<BLOCK_F>();
        let mut part = Cq15Part::EMPTY;
        part.done = blocks.len() * L;
        let z = vdupq_n_f32(0.0);
        let shift = vdupq_n_f32(p.shift);
        let scale = vdupq_n_f32(p.scale);
        let q30 = vdupq_n_f32(1.0 / 1_073_741_824.0);
        let clip = vdupq_n_u16(p.clip);
        let mut d0 = [z; 4];
        let mut d1 = [z; 4];
        let (mut si, mut sq) = (vdupq_n_s32(0), vdupq_n_s32(0));
        let (mut sii, mut sqq) = (vdupq_n_u64(0), vdupq_n_u64(0));
        let mut siq = vdupq_n_s64(0);
        let mut mn = vdupq_n_u32(u32::MAX);
        let mut mx = vdupq_n_u32(0);
        let mut ma: uint16x8_t = vdupq_n_u16(0);
        let mut cnt: uint16x8_t = vdupq_n_u16(0);
        let moments = |d: &mut [float32x4_t; 4], pp: uint32x4_t| {
            let pf = vmulq_f32(vcvtq_f32_u32(pp), q30);
            let e = vmulq_f32(vsubq_f32(pf, shift), scale);
            let e2 = vmulq_f32(e, e);
            d[0] = vaddq_f32(d[0], e);
            d[1] = vaddq_f32(d[1], e2);
            d[2] = vaddq_f32(d[2], vmulq_f32(e2, e));
            d[3] = vaddq_f32(d[3], vmulq_f32(e2, e2));
        };
        for b in blocks {
            // SAFETY: `b` holds the sixteen values that `vld2q_s16` reads.
            let v = unsafe { vld2q_s16(b.as_ptr()) };
            let (re, im) = (v.0, v.1);
            si = vpadalq_s16(si, re);
            sq = vpadalq_s16(sq, im);
            let rr0 = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(re), vget_low_s16(re)));
            let rr1 = vreinterpretq_u32_s32(vmull_high_s16(re, re));
            let qq0 = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(im), vget_low_s16(im)));
            let qq1 = vreinterpretq_u32_s32(vmull_high_s16(im, im));
            let iq0: int32x4_t = vmull_s16(vget_low_s16(re), vget_low_s16(im));
            let iq1: int32x4_t = vmull_high_s16(re, im);
            sii = vpadalq_u32(vpadalq_u32(sii, rr0), rr1);
            sqq = vpadalq_u32(vpadalq_u32(sqq, qq0), qq1);
            siq = vpadalq_s32(vpadalq_s32(siq, iq0), iq1);
            let p0 = vaddq_u32(rr0, qq0);
            let p1 = vaddq_u32(rr1, qq1);
            mn = vminq_u32(vminq_u32(mn, p0), p1);
            mx = vmaxq_u32(vmaxq_u32(mx, p0), p1);
            moments(&mut d0, p0);
            moments(&mut d1, p1);
            let (ar, ai) = (
                vreinterpretq_u16_s16(vabsq_s16(re)),
                vreinterpretq_u16_s16(vabsq_s16(im)),
            );
            ma = vmaxq_u16(vmaxq_u16(ma, ar), ai);
            cnt = vsubq_u16(cnt, vorrq_u16(vcgeq_u16(ar, clip), vcgeq_u16(ai, clip)));
        }
        for ((d, &a), &b) in part.d.iter_mut().zip(&d0).zip(&d1) {
            *d = join(a, b);
        }
        let mut i32s = [[0i32; 4]; 2];
        let mut u64s = [[0u64; 2]; 2];
        let mut i64s = [0i64; 2];
        let mut u16s = [[0u16; 8]; 2];
        // SAFETY: every array holds the lanes that its store writes.
        unsafe {
            vst1q_s32(i32s[0].as_mut_ptr(), si);
            vst1q_s32(i32s[1].as_mut_ptr(), sq);
            vst1q_u64(u64s[0].as_mut_ptr(), sii);
            vst1q_u64(u64s[1].as_mut_ptr(), sqq);
            vst1q_s64(i64s.as_mut_ptr(), siq);
            vst1q_u16(u16s[0].as_mut_ptr(), ma);
            vst1q_u16(u16s[1].as_mut_ptr(), cnt);
        }
        let [ri, rq] = i32s.map(|a| a.iter().map(|&v| i64::from(v)).sum::<i64>());
        let [rii, rqq] = u64s.map(|a| a.iter().sum::<u64>() as i64);
        part.sum_i = ri;
        part.sum_q = rq;
        part.sum_ii = rii;
        part.sum_qq = rqq;
        part.sum_iq = i64s.iter().sum();
        if part.done > 0 {
            part.min_p = u4(mn).iter().copied().min().unwrap_or(u32::MAX);
            part.max_p = u4(mx).iter().copied().max().unwrap_or(0);
        }
        let [mas, cnts] = u16s;
        part.max_abs = mas.iter().copied().max().unwrap_or(0);
        part.clip = cnts.iter().map(|&v| u32::from(v)).sum();
        part
    }
);
