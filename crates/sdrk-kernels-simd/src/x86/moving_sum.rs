//! The paths of `moving_sum` on x86-64 with AVX2, which AVX-512 runs too (K-moving_sum-5); SSE2
//! and SSE4.2 run the generic code.

use fearless_simd::prelude::*;
use fearless_simd::{Avx2, SimdSplit, f32x4, f32x8};

use crate::generic::moving_sum::{Call, Turn, Zips, whole_call};
use crate::x86::fft::c32::{pairs, unpack};

/// The [`Turn`]s of 256-bit vectors: the rows of lane `j` and of the lane half the width after it
/// share a vector, so everything else stays within the 128-bit lanes.
#[derive(Clone, Copy)]
struct InLane;

/// The 4 x 4 matrix of each 128-bit lane of `m` with rows and columns exchanged.
#[cfg_attr(not(debug_assertions), inline(always))]
fn transpose(t: Avx2, [a, b, c, d]: [f32x8<Avx2>; 4]) -> [f32x8<Avx2>; 4] {
    let ((ab0, ab1), (cd0, cd1)) = (unpack(t, a, b), unpack(t, c, d));
    let ((s0, s1), (s2, s3)) = (pairs(t, ab0, cd0), pairs(t, ab1, cd1));
    [s0, s1, s2, s3]
}

/// Two rows as one vector.
#[inline(always)]
fn two(t: Avx2, low: &[f32; 4], high: &[f32; 4]) -> f32x8<Avx2> {
    f32x4::from_slice(t, low).combine(f32x4::from_slice(t, high))
}

impl Turn<Avx2, 8, 4> for InLane {
    type V = f32x8<Avx2>;

    #[inline(always)]
    fn load(self, t: Avx2, v: &[f32]) -> f32x8<Avx2> {
        f32x8::from_slice(t, v)
    }

    #[inline(always)]
    fn store(self, v: f32x8<Avx2>, to: &mut [f32]) {
        v.store_slice(to);
    }

    #[inline(always)]
    fn steps(self, t: Avx2, [a, b, c, d, e, f, g, h]: [&[f32; 4]; 8]) -> [f32x8<Avx2>; 4] {
        transpose(t, [two(t, a, e), two(t, b, f), two(t, c, g), two(t, d, h)])
    }

    #[inline(always)]
    fn rows(self, t: Avx2, steps: [f32x8<Avx2>; 4]) -> [f32x4<Avx2>; 8] {
        let [(a, e), (b, f), (c, g), (d, h)] = transpose(t, steps).map(SimdSplit::split);
        [a, b, c, d, e, f, g, h]
    }

    #[inline(always)]
    fn next_lane(self, before: f32x8<Avx2>, now: f32x8<Avx2>) -> f32x8<Avx2> {
        before.slide::<7>(now)
    }
}

impl Turn<Avx2, 4, 2> for InLane {
    type V = f32x8<Avx2>;

    #[inline(always)]
    fn load(self, t: Avx2, v: &[f32]) -> f32x8<Avx2> {
        f32x8::from_slice(t, v)
    }

    #[inline(always)]
    fn store(self, v: f32x8<Avx2>, to: &mut [f32]) {
        v.store_slice(to);
    }

    #[inline(always)]
    fn steps(self, t: Avx2, [a, b, c, d]: [&[f32; 4]; 4]) -> [f32x8<Avx2>; 2] {
        pairs(t, two(t, a, c), two(t, b, d)).into()
    }

    #[inline(always)]
    fn rows(self, t: Avx2, [first, second]: [f32x8<Avx2>; 2]) -> [f32x4<Avx2>; 4] {
        let (ac, bd) = pairs(t, first, second);
        let ((a, c), (b, d)) = (ac.split(), bd.split());
        [a, b, c, d]
    }

    #[inline(always)]
    fn next_lane(self, before: f32x8<Avx2>, now: f32x8<Avx2>) -> f32x8<Avx2> {
        before.slide::<6>(now)
    }
}

fearless_simd::kernel!(
    /// `f32`: eight segments in the lanes; four in 128-bit vectors where the call has no more.
    #[inline]
    pub(crate) fn call_f32(t: Avx2, call: Call<'_, 1>) {
        if call.segments() > 4 {
            whole_call::<_, _, 1, 8, 4, 4, false>(t, InLane, call);
        } else {
            whole_call::<_, _, 1, 4, 4, 4, false>(t, Zips, call);
        }
    }
);

fearless_simd::kernel!(
    /// `C32`: four segments in the lanes.
    #[inline]
    pub(crate) fn call_c32(t: Avx2, call: Call<'_, 2>) {
        whole_call::<_, _, 2, 4, 2, 2, false>(t, InLane, call);
    }
);

fearless_simd::kernel!(
    /// `f32` with a short window: eight segments in the lanes.
    #[inline]
    pub(crate) fn call_short_f32(t: Avx2, call: Call<'_, 1>) {
        whole_call::<_, _, 1, 8, 4, 4, true>(t, InLane, call);
    }
);

fearless_simd::kernel!(
    /// `C32` with a short window: four segments in the lanes.
    #[inline]
    pub(crate) fn call_short_c32(t: Avx2, call: Call<'_, 2>) {
        whole_call::<_, _, 2, 4, 2, 2, true>(t, InLane, call);
    }
);
