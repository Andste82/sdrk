//! The AVX2 data movement of the tile pass: in-lane shuffles only (`vshufps`, `vunpck*ps`,
//! `vperm2f128`), with a lane order that the transposition undoes for free.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256, _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_unpackhi_ps, _mm256_unpacklo_ps,
};
use fearless_simd::{Avx2, Level, f32x8, f64x4, prelude::*};

use crate::generic::fft::c32::{Cv, Lanes, Portable};

/// The AVX2 token if the transform of `n` points takes [`InLane`]: on AVX2 from 64 points,
/// on AVX-512 only at 64 points (the codelet). There the portable operations on 8 lanes
/// compile to cross-lane permutations of whole rows (`vpermps` / `vpermt2ps` on `zmm`,
/// double-pumped on Zen 4, 3 cycles of latency) where the in-lane shuffles of AVX2 take one
/// `ymm` operation each (simulated cycles per sample on znver4 / sapphirerapids: 2.07 / 2.10
/// -> 1.65 / 1.63, rustfft 1.82 / 1.82; 5.28 -> 4.80 instructions per sample). The larger
/// sizes of AVX-512 keep the portable 16-lane passes. On AVX-512 only the sized transform of
/// 64 points (`sized_64`, a constant of the caller) takes it: in the transform of any size
/// (the inner transform of `rfft`) the extra branch changed the code of the 16-lane passes
/// (`rfft` 1024 at AVX-512: 5.09 -> 5.58 instructions, 1.70 / 1.66 -> 1.88 / 1.79 simulated
/// cycles per sample on znver4 / sapphirerapids).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn in_lane(level: Level, n: usize, sized_64: bool) -> Option<Avx2> {
    if level.as_avx512().is_some() {
        if sized_64 && n == 64 {
            level.as_avx2()
        } else {
            None
        }
    } else if n >= 64 {
        level.as_avx2()
    } else {
        None
    }
}

fearless_simd::kernel!(
    /// The real and imaginary parts of the 8 interleaved complex numbers `a`, `b` (4 each),
    /// lane `l` holding the number `PI[l]`, `PI = IN_LANE`.
    #[inline(always)]
    fn deinterleave(t: Avx2, a: f32x8<Avx2>, b: f32x8<Avx2>) -> (f32x8<Avx2>, f32x8<Avx2>) {
        let (a, b): (__m256, __m256) = (a.into(), b.into());
        (
            f32x8::simd_from(t, _mm256_shuffle_ps::<0x88>(a, b)),
            f32x8::simd_from(t, _mm256_shuffle_ps::<0xDD>(a, b)),
        )
    }
);

fearless_simd::kernel!(
    /// `vunpcklps` and `vunpckhps`.
    #[inline(always)]
    pub(crate) fn unpack(avx2: Avx2, a: f32x8<Avx2>, b: f32x8<Avx2>) -> (f32x8<Avx2>, f32x8<Avx2>) {
        let (a, b): (__m256, __m256) = (a.into(), b.into());
        (
            f32x8::simd_from(avx2, _mm256_unpacklo_ps(a, b)),
            f32x8::simd_from(avx2, _mm256_unpackhi_ps(a, b)),
        )
    }
);

fearless_simd::kernel!(
    /// The low and the high 64-bit pairs of each 128-bit lane of `a` and `b`.
    #[inline(always)]
    pub(crate) fn pairs(avx2: Avx2, a: f32x8<Avx2>, b: f32x8<Avx2>) -> (f32x8<Avx2>, f32x8<Avx2>) {
        let (a, b): (__m256, __m256) = (a.into(), b.into());
        (
            f32x8::simd_from(avx2, _mm256_shuffle_ps::<0x44>(a, b)),
            f32x8::simd_from(avx2, _mm256_shuffle_ps::<0xEE>(a, b)),
        )
    }
);

fearless_simd::kernel!(
    /// The low 128-bit lanes of `a` and `b`, and the high ones.
    #[inline(always)]
    fn halves(avx2: Avx2, a: f32x8<Avx2>, b: f32x8<Avx2>) -> (f32x8<Avx2>, f32x8<Avx2>) {
        let (a, b): (__m256, __m256) = (a.into(), b.into());
        (
            f32x8::simd_from(avx2, _mm256_permute2f128_ps::<0x20>(a, b)),
            f32x8::simd_from(avx2, _mm256_permute2f128_ps::<0x31>(a, b)),
        )
    }
);

/// Transposes the 8 x 8 matrix `r` (8 unpacks, 8 shuffles, 8 lane permutations).
#[cfg_attr(not(debug_assertions), inline(always))]
fn transpose8(avx2: Avx2, r: &mut [f32x8<Avx2>; 8]) {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = *r;
    let ((t0, t1), (t2, t3)) = (unpack(avx2, r0, r1), unpack(avx2, r2, r3));
    let ((t4, t5), (t6, t7)) = (unpack(avx2, r4, r5), unpack(avx2, r6, r7));
    let ((u0, u1), (u2, u3)) = (pairs(avx2, t0, t2), pairs(avx2, t1, t3));
    let ((u4, u5), (u6, u7)) = (pairs(avx2, t4, t6), pairs(avx2, t5, t7));
    let ((c0, c4), (c1, c5)) = (halves(avx2, u0, u4), halves(avx2, u1, u5));
    let ((c2, c6), (c3, c7)) = (halves(avx2, u2, u6), halves(avx2, u3, u7));
    *r = [c0, c1, c2, c3, c4, c5, c6, c7];
}

/// [`Lanes`] of AVX2: a row is deinterleaved with one `vshufps` per vector into the lane order
/// `PI` of [`deinterleave`]; the tile is transposed with in-lane shuffles (24 shuffles per
/// 8 x 8 matrix and 2 per row, against 48 and 4 with the portable operations). The blocks
/// between the passes keep their lanes in the order `PI` (`BLOCKS_IN_LANE`), with the
/// twiddles in the same order (the span tables `*_IN_LANE` of `build.rs`, the plan's
/// twiddles deinterleaved by [`deinterleave`]), so that the last pass stores with
/// `vunpcklps`/`vunpckhps` only, without the two lane permutations per block of the natural
/// order.
#[derive(Clone, Copy)]
pub(crate) struct InLane;

impl Lanes<Avx2> for InLane {
    type V = f32x8<Avx2>;
    type D = f64x4<Avx2>;
    type Block = [[f32; 8]; 2];
    type Lane = [f32; 8];

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn lanes(simd: Avx2, x: &[f32; 8]) -> f32x8<Avx2> {
        <Portable<f32x8<Avx2>, f64x4<Avx2>> as Lanes<Avx2>>::lanes(simd, x)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load(simd: Avx2, b: &Self::Block) -> Cv<f32x8<Avx2>> {
        <Portable<f32x8<Avx2>, f64x4<Avx2>> as Lanes<Avx2>>::load(simd, b)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn store(v: Cv<f32x8<Avx2>>, b: &mut Self::Block) {
        <Portable<f32x8<Avx2>, f64x4<Avx2>> as Lanes<Avx2>>::store(v, b);
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load_row(simd: Avx2, b: &Self::Block) -> Cv<f32x8<Avx2>> {
        let (a, b) = Self::load(simd, b);
        deinterleave(simd, a, b)
    }

    /// With `rows[r]` lane `l` = element `(r, PI[l])`: the transposition of the rows in the
    /// order `rev(PI[r])` gives in vector `l` lane `j` the element `(rev(PI[j]), PI[l])`,
    /// which is lane `PI[j]` of the result for `k = rev(PI[l])`: the block in the lane order
    /// `PI`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn transpose(simd: Avx2, rows: &mut [f32x8<Avx2>; 16]) {
        let mut t = [
            rows[0], rows[4], rows[1], rows[5], rows[2], rows[6], rows[3], rows[7],
        ];
        transpose8(simd, &mut t);
        // `out[k] = t[PI[rev k]]` (`PI` is its own inverse).
        [rows[0], rows[1], rows[2], rows[3]] = [t[0], t[2], t[4], t[6]];
        [rows[4], rows[5], rows[6], rows[7]] = [t[1], t[3], t[5], t[7]];
    }

    /// `vunpcklps` and `vunpckhps` give the numbers `0 .. 4` and `4 .. 8` from lanes in the
    /// order `PI`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn store_interleaved(v: Cv<f32x8<Avx2>>, b: &mut Self::Block) {
        Self::store(unpack(v.0.token(), v.0, v.1), b);
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn split(simd: Avx2, a: f32x8<Avx2>, b: f32x8<Avx2>) -> Cv<f32x8<Avx2>> {
        deinterleave(simd, a, b)
    }

    const BLOCKS_IN_LANE: bool = true;
}
