//! `dot_real` `Q15` and `dot` `CQ15`: `smull` multiplies four 16-bit lanes into exact 32-bit
//! products, and `sadalp` adds adjacent pairs of them to two 64-bit sums, so no product is
//! ever rounded or limited.
#![allow(unsafe_code)]

use core::arch::aarch64::{
    int16x8_t, int64x2_t, vaddq_s64, vdupq_n_s64, vget_low_s16, vgetq_lane_s64, vld2q_s16,
    vmull_high_s16, vmull_s16, vpadalq_s32,
};
use fearless_simd::i16x8;
use fearless_simd::prelude::*;

use crate::generic::dot::{Partial, pairs};

/// `acc + (x * t)` for the eight lanes, as two pairwise `i64` sums. Macros, not functions:
/// the intrinsics must be called inside the `#[target_feature]` function of the path.
macro_rules! mac {
    ($acc:expr, $x:expr, $t:expr $(,)?) => {{
        let [a, b] = $acc;
        let (x, t): (int16x8_t, int16x8_t) = ($x, $t);
        [
            vpadalq_s32(a, vmull_s16(vget_low_s16(x), vget_low_s16(t))),
            vpadalq_s32(b, vmull_high_s16(x, t)),
        ]
    }};
}

macro_rules! total {
    ($acc:expr) => {{
        let [a, b]: [int64x2_t; 2] = $acc;
        let s = vaddq_s64(a, b);
        vgetq_lane_s64::<0>(s) + vgetq_lane_s64::<1>(s)
    }};
}

fearless_simd::kernel!(
    /// `dot` `CQ15`: steps of eight samples, `ld2` splits the 16 values into the real and the
    /// imaginary parts (one load; `uzp1` / `uzp2` of two loaded vectors are three micro-ops
    /// each on `cortex-a72`), each multiplied by the eight taps as in [`dot_q15`] (two
    /// `smull` and two `sadalp` per part). The multiplies (`smull`) and the pairwise sums
    /// (`sadalp`) go to the two vector pipes of both cores in equal numbers.
    pub(crate) fn dot_cq15(t: Neon, x: &[i16], taps: &[i16]) -> Partial {
        let whole = (x.len() / 2).min(taps.len()) / 8 * 8;
        let (xw, tw) = (
            x.get(..2 * whole).unwrap_or(&[]),
            taps.get(..whole).unwrap_or(&[]),
        );
        let zero = vdupq_n_s64(0);
        let (mut re, mut im) = ([zero; 2], [zero; 2]);
        pairs!(xw, tw, 16, 8, |xv, tv| {
            // SAFETY: `xv` holds the 16 values that `vld2q_s16` reads.
            let v = unsafe { vld2q_s16(xv.as_ptr()) };
            let h: int16x8_t = i16x8::from_slice(t, tv).into();
            re = mac!(re, v.0, h);
            im = mac!(im, v.1, h);
        });
        Partial {
            done: whole,
            re: total!(re),
            im: total!(im),
        }
    }
);

fearless_simd::kernel!(
    pub(crate) fn dot_q15(t: Neon, x: &[i16], taps: &[i16]) -> Partial {
        let whole = x.len().min(taps.len()) / 16 * 16;
        let (xw, tw) = (
            x.get(..whole).unwrap_or(&[]),
            taps.get(..whole).unwrap_or(&[]),
        );
        let zero = vdupq_n_s64(0);
        let (mut a, mut b) = ([zero; 2], [zero; 2]);
        pairs!(xw, tw, 16, 16, |xv, tv| {
            let (x0, x1) = xv.split_at(8);
            let (t0, t1) = tv.split_at(8);
            a = mac!(
                a,
                i16x8::from_slice(t, x0).into(),
                i16x8::from_slice(t, t0).into(),
            );
            b = mac!(
                b,
                i16x8::from_slice(t, x1).into(),
                i16x8::from_slice(t, t1).into(),
            );
        });
        Partial {
            done: whole,
            re: total!(a) + total!(b),
            im: 0,
        }
    }
);
