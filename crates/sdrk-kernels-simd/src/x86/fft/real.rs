//! The reversals of [`Post`] with `shufps` and `unpck*ps`, for every x86 level (the SSE2 token
//! also serves the levels above it, which then encode the same instructions with VEX).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__m128, _mm_shuffle_ps, _mm_unpackhi_ps, _mm_unpacklo_ps};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, x86::Sse2};

use crate::generic::fft::real::Post;

/// `_MM_SHUFFLE(z, y, x, w)`: lanes `w`, `x` of the first operand, then `y`, `z` of the
/// second.
const fn shuffle(z: i32, y: i32, x: i32, w: i32) -> i32 {
    (z << 6) | (y << 4) | (x << 2) | w
}
/// The real parts of the 4 numbers of two vectors `b`, `a` (numbers 2, 3 and 0, 1), reversed.
const RE_REV: i32 = shuffle(0, 2, 0, 2);
/// The imaginary parts, reversed.
const IM_REV: i32 = shuffle(1, 3, 1, 3);
/// The two complex numbers of a vector swapped.
const SWAP: i32 = shuffle(1, 0, 3, 2);

fearless_simd::kernel!(
    #[inline(always)]
    fn split_rev(t: Sse2, v: &[f32; 8]) -> (f32x4<Sse2>, f32x4<Sse2>) {
        let (a, b) = v.split_at(4);
        let a: __m128 = f32x4::from_slice(t, a).into();
        let b: __m128 = f32x4::from_slice(t, b).into();
        let re = _mm_shuffle_ps::<RE_REV>(b, a);
        let im = _mm_shuffle_ps::<IM_REV>(b, a);
        (re.simd_into(t), im.simd_into(t))
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    fn store_rev(t: Sse2, re: f32x4<Sse2>, im: f32x4<Sse2>, out: &mut [f32; 8]) {
        let (re, im): (__m128, __m128) = (re.into(), im.into());
        // Numbers 3, 2 from the upper lanes, then 1, 0 from the lower ones.
        let hi = _mm_unpackhi_ps(re, im);
        let lo = _mm_unpacklo_ps(re, im);
        let first: f32x4<Sse2> = _mm_shuffle_ps::<SWAP>(hi, hi).simd_into(t);
        let second: f32x4<Sse2> = _mm_shuffle_ps::<SWAP>(lo, lo).simd_into(t);
        let (a, b) = out.split_at_mut(4);
        first.store_slice(a);
        second.store_slice(b);
    }
);

impl Post for Sse2 {
    #[inline(always)]
    fn split_rev(self, v: &[f32; 8]) -> (f32x4<Self>, f32x4<Self>) {
        split_rev(self, v)
    }

    #[inline(always)]
    fn store_rev(self, re: f32x4<Self>, im: f32x4<Self>, out: &mut [f32; 8]) {
        store_rev(self, re, im, out);
    }
}
