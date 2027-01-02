//! The x86-64 paths of `iq_moments` (K-iq_moments-2): `C32` with 128-bit vectors at SSE2 and
//! SSE4.2 and with 256-bit vectors at AVX2 and AVX-512, `CQ15` at SSE2, SSE4.2 and AVX2 (which
//! AVX-512 runs too).
//!
//! `C32`: a block of eight samples is split into its real and imaginary parts by `shufps`
//! (`0x88` the even floats, `0xdd` the odd ones). With 128-bit vectors each half of the block is
//! one vector per part in the order of the samples, the partial sums 0 to 3 and 4 to 7. Nine
//! sums of two vectors each do not fit the sixteen registers beside the extremes and the counts,
//! so a run of [`RUN_BLOCKS`] blocks takes three loops: the squares, the product and the power,
//! which leave `d` in an array; the sums of the components, the largest component and the clipped
//! samples on the interleaved samples, without a shuffle, and `Σ d`; then the higher moments.
//! With 256-bit vectors one `vshufps` per part splits within each 128-bit half, so the lanes
//! hold the samples `0 1 4 5 2 3 6 7` of the block; the lanes are put back in the order of the
//! partial sums at the end. The sixteen registers of AVX2 do not hold everything either, so it
//! reads the slice twice, the squares with the power moments; the thirty-two of AVX-512 hold it
//! in one pass. `maxps` / `minps` return their second operand when the first is NaN, which is
//! the select of the contract with the sample first.
//!
//! `CQ15`: `pmaddwd` of the interleaved samples with themselves gives `p = re^2 + im^2` per
//! 32-bit lane (2^31, the corner −32768 − 32768j, has the bits of 2^31 as `u32`), of the real
//! parts alone `re^2`, and of the samples with the real part moved up (`pslld 16`) `re im`.
//! These products are summed in 32-bit lanes as their high and low 16 bits (at most 1024
//! additions per lane: the low sums stay below 2^26), the components by arithmetic shifts;
//! `Σ im^2 = Σ p - Σ re^2`. `p - (p >> 31)` maps the corner 2^31 to `2^31 - 1`, which converts
//! to the same `f32` (2^31) and is no other power (no sum of two squares is 3 mod 4), so the
//! powers convert and compare as signed integers. A component is clipped when it is above
//! `clip - 1` or below `1 - clip` (both clamped to the 16-bit range), which is `|v| >= clip` for
//! every code; the largest component is the larger of the largest value and the negated
//! smallest one. The integer sums and the power moments take one pass each.

#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the vector temporaries of the unrolled bodies before \
              optimization; the loops keep them in registers (R061 is checked on the \
              optimised code)"
)]

use core::arch::x86_64::{
    __m128, __m128i, __m256, __m256i, _CMP_GE_OQ, _CMP_NLE_UQ, _mm_add_epi32, _mm_add_ps,
    _mm_and_ps, _mm_and_si128, _mm_andnot_si128, _mm_castps_si128, _mm_castsi128_ps,
    _mm_cmpeq_epi32, _mm_cmpge_ps, _mm_cmpgt_epi16, _mm_cmpgt_epi32, _mm_cmpnle_ps,
    _mm_cvtepi32_ps, _mm_madd_epi16, _mm_max_epi16, _mm_max_epi32, _mm_max_ps, _mm_min_epi16,
    _mm_min_epi32, _mm_min_ps, _mm_mul_ps, _mm_or_si128, _mm_packs_epi32, _mm_set1_epi16,
    _mm_set1_epi32, _mm_set1_ps, _mm_setzero_ps, _mm_setzero_si128, _mm_shuffle_ps, _mm_slli_epi32,
    _mm_srai_epi32, _mm_srli_epi32, _mm_sub_epi32, _mm_sub_ps, _mm256_add_epi32, _mm256_add_ps,
    _mm256_and_ps, _mm256_and_si256, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_cmp_ps,
    _mm256_cmpeq_epi32, _mm256_cmpgt_epi16, _mm256_cvtepi32_ps, _mm256_madd_epi16,
    _mm256_max_epi16, _mm256_max_epi32, _mm256_max_ps, _mm256_min_epi16, _mm256_min_epi32,
    _mm256_min_ps, _mm256_mul_ps, _mm256_or_ps, _mm256_or_si256, _mm256_set1_epi16,
    _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_shuffle_ps,
    _mm256_slli_epi32, _mm256_srai_epi32, _mm256_srli_epi32, _mm256_sub_epi32, _mm256_sub_ps,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x8, i16x8, i16x16, i32x4, i32x8};
use sdrk_core::kernels::iq_moments::IqMomentsParams;
use sdrk_core::{C32, CQ15};

use crate::generic::iq_moments::{C32Part, Cq15Part, L, Lanes, cq15_ints, first, join, thresholds};

/// Floats of a block: eight interleaved samples.
const BLOCK_F: usize = 2 * L;

/// Blocks per run of the 128-bit `C32` path (the module documentation).
const RUN_BLOCKS: usize = 32;

/// `C32` with 128-bit vectors (the module documentation).
macro_rules! c32_128 {
    ($name:ident, $token:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, x: &[f32], p: &IqMomentsParams<C32>) -> C32Part {
                let (blocks, _) = x.as_chunks::<BLOCK_F>();
                let mut part = C32Part::EMPTY;
                part.done = blocks.len() * L;
                let lanes = |v: __m128| -> [f32; 4] { first(f32x4::simd_from(t, v).as_slice()) };
                let ints = |v: __m128i| -> [i32; 4] { first(i32x4::simd_from(t, v).as_slice()) };
                let load = |h: &[f32]| -> (__m128, __m128) {
                    let (a, b) = h.split_at(4);
                    (
                        f32x4::from_slice(t, a).into(),
                        f32x4::from_slice(t, b).into(),
                    )
                };
                // The even and the odd floats of two vectors: the parts of four samples.
                let parts = |a: __m128, b: __m128| -> (__m128, __m128) {
                    (_mm_shuffle_ps::<0x88>(a, b), _mm_shuffle_ps::<0xdd>(a, b))
                };
                let z = _mm_setzero_ps();
                let abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
                let clip = _mm_set1_ps(p.clip);
                let shift = _mm_set1_ps(p.shift);
                let scale = _mm_set1_ps(p.scale);
                let fmax = _mm_set1_ps(f32::MAX);
                // The interleaved `Σ re` and `Σ im` per vector of a block, the largest components.
                let (mut c, mut m) = ([z; 4], [z; 2]);
                // `Σ re^2`, `Σ im^2`, `Σ re im`; `Σ d` .. `Σ d^4`; per half of a block.
                let (mut s0, mut s1) = ([z; 3], [z; 3]);
                let (mut d0, mut d1) = ([z; 4], [z; 4]);
                let mut mn = _mm_set1_ps(f32::INFINITY);
                let mut mx = z;
                let zi = _mm_setzero_si128();
                let mut uncl = zi;
                let mut bad = zi;
                let mut comp = |c: &mut [__m128], h: &[f32]| {
                    let (a, b) = load(h);
                    let (ga, gb) = (_mm_and_ps(a, abs), _mm_and_ps(b, abs));
                    for ((c, m), (v, g)) in c.iter_mut().zip(&mut m).zip([(a, ga), (b, gb)]) {
                        *c = _mm_add_ps(*c, v);
                        *m = _mm_max_ps(g, *m);
                    }
                    // Two 16-bit lanes per sample: both zero where neither part is clipped.
                    let g = _mm_packs_epi32(
                        _mm_castps_si128(_mm_cmpge_ps(ga, clip)),
                        _mm_castps_si128(_mm_cmpge_ps(gb, clip)),
                    );
                    uncl = _mm_sub_epi32(uncl, _mm_cmpeq_epi32(g, zi));
                };
                let mut pow = |s: &mut [__m128; 3], h: &[f32]| -> __m128 {
                    let (a, b) = load(h);
                    let (re, im) = parts(a, b);
                    s[2] = _mm_add_ps(s[2], _mm_mul_ps(re, im));
                    let (rr, qq) = (_mm_mul_ps(re, re), _mm_mul_ps(im, im));
                    s[0] = _mm_add_ps(s[0], rr);
                    s[1] = _mm_add_ps(s[1], qq);
                    let pp = _mm_add_ps(rr, qq);
                    mn = _mm_min_ps(pp, mn);
                    mx = _mm_max_ps(pp, mx);
                    bad = _mm_sub_epi32(bad, _mm_castps_si128(_mm_cmpnle_ps(pp, fmax)));
                    _mm_mul_ps(_mm_sub_ps(pp, shift), scale)
                };
                // `Σ d^2` .. `Σ d^4`; `Σ d` is added beside the components, where the ports are free.
                let moments = |s: &mut [__m128; 4], e: __m128| {
                    let e2 = _mm_mul_ps(e, e);
                    s[1] = _mm_add_ps(s[1], e2);
                    s[2] = _mm_add_ps(s[2], _mm_mul_ps(e2, e));
                    s[3] = _mm_add_ps(s[3], _mm_mul_ps(e2, e2));
                };
                // `d` of a run.
                let mut e = [[z; 2]; RUN_BLOCKS];
                for run in blocks.chunks(RUN_BLOCKS) {
                    for (e, b) in e.iter_mut().zip(run) {
                        let (h0, h1) = b.split_at(L);
                        *e = [pow(&mut s0, h0), pow(&mut s1, h1)];
                    }
                    for (b, &[e0, e1]) in run.iter().zip(&e) {
                        let (h0, h1) = b.split_at(L);
                        let (c0, c1) = c.split_at_mut(2);
                        comp(c0, h0);
                        comp(c1, h1);
                        d0[0] = _mm_add_ps(d0[0], e0);
                        d1[0] = _mm_add_ps(d1[0], e1);
                    }
                    for (&[e0, e1], _) in e.iter().zip(run) {
                        moments(&mut d0, e0);
                        moments(&mut d1, e1);
                    }
                }
                let sum = |a: __m128, b: __m128| join(lanes(a), lanes(b));
                let [c0, c1, c2, c3] = c;
                let ((i0, q0), (i1, q1)) = (parts(c0, c1), parts(c2, c3));
                let ([ii0, qq0, iq0], [ii1, qq1, iq1]) = (s0, s1);
                let ([e0, f0, g0, h0], [e1, f1, g1, h1]) = (d0, d1);
                part.sums = [
                    sum(i0, i1),
                    sum(q0, q1),
                    sum(ii0, ii1),
                    sum(qq0, qq1),
                    sum(iq0, iq1),
                    sum(e0, e1),
                    sum(f0, f1),
                    sum(g0, g1),
                    sum(h0, h1),
                ];
                // No lane of the largest components is NaN.
                let [m0, m1] = m;
                let ma = _mm_max_ps(m0, m1);
                let four = |v: __m128| join(lanes(v), [f32::NAN; 4]);
                part.join(&four(mn), &four(mx), &four(ma));
                let uncl: u32 = ints(uncl).iter().map(|&v| v as u32).sum();
                part.clip = part.done as u32 - uncl;
                part.bad = ints(bad).iter().map(|&v| v as u32).sum();
                part
            }
        );
    };
}
c32_128!(c32_sse2, Sse2);

fearless_simd::kernel!(
    /// `C32` at AVX2: 256-bit vectors in two passes (the module documentation).
    pub(crate) fn c32_avx2(t: Avx2, x: &[f32], p: &IqMomentsParams<C32>) -> C32Part {
        let (blocks, _) = x.as_chunks::<BLOCK_F>();
        let mut part = C32Part::EMPTY;
        part.done = blocks.len() * L;
        let parts = |b: &[f32]| -> (__m256, __m256) {
            let (a, c) = b.split_at(L);
            let a: __m256 = f32x8::from_slice(t, a).into();
            let c: __m256 = f32x8::from_slice(t, c).into();
            (
                _mm256_shuffle_ps::<0x88>(a, c),
                _mm256_shuffle_ps::<0xdd>(a, c),
            )
        };
        let z = _mm256_setzero_ps();
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let clip = _mm256_set1_ps(p.clip);
        let mut s = [z; 9];
        // The sums of the components and of their product, the largest component (one vector
        // per part: one step of latency per block) and the clipped samples.
        let (mut ma, mut mb) = (z, z);
        let mut cnt = _mm256_setzero_si256();
        for b in blocks {
            let (re, im) = parts(b);
            s[0] = _mm256_add_ps(s[0], re);
            s[1] = _mm256_add_ps(s[1], im);
            s[4] = _mm256_add_ps(s[4], _mm256_mul_ps(re, im));
            let ar = _mm256_and_ps(re, abs);
            let ai = _mm256_and_ps(im, abs);
            ma = _mm256_max_ps(ar, ma);
            mb = _mm256_max_ps(ai, mb);
            let m = _mm256_or_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(ar, clip),
                _mm256_cmp_ps::<_CMP_GE_OQ>(ai, clip),
            );
            cnt = _mm256_sub_epi32(cnt, _mm256_castps_si256(m));
        }
        // The squares, the power moments, the extremes of the power and the bad samples.
        let shift = _mm256_set1_ps(p.shift);
        let scale = _mm256_set1_ps(p.scale);
        let fmax = _mm256_set1_ps(f32::MAX);
        let mut mn = _mm256_set1_ps(f32::INFINITY);
        let mut mx = z;
        let mut bad = _mm256_setzero_si256();
        for b in blocks {
            let (re, im) = parts(b);
            let (rr, qq) = (_mm256_mul_ps(re, re), _mm256_mul_ps(im, im));
            let pp = _mm256_add_ps(rr, qq);
            s[2] = _mm256_add_ps(s[2], rr);
            s[3] = _mm256_add_ps(s[3], qq);
            let e = _mm256_mul_ps(_mm256_sub_ps(pp, shift), scale);
            let e2 = _mm256_mul_ps(e, e);
            s[5] = _mm256_add_ps(s[5], e);
            s[6] = _mm256_add_ps(s[6], e2);
            s[7] = _mm256_add_ps(s[7], _mm256_mul_ps(e2, e));
            s[8] = _mm256_add_ps(s[8], _mm256_mul_ps(e2, e2));
            mn = _mm256_min_ps(pp, mn);
            mx = _mm256_max_ps(pp, mx);
            bad = _mm256_sub_epi32(
                bad,
                _mm256_castps_si256(_mm256_cmp_ps::<_CMP_NLE_UQ>(pp, fmax)),
            );
        }
        // No lane of `ma` and `mb` is NaN: the select keeps the other operand.
        let ma = _mm256_max_ps(mb, ma);
        let lanes = |v: __m256| -> Lanes {
            let [l0, l1, l2, l3, l4, l5, l6, l7]: [f32; 8] =
                first(f32x8::simd_from(t, v).as_slice());
            // Lane j holds partial sum `[0, 1, 4, 5, 2, 3, 6, 7][j]`.
            [l0, l1, l4, l5, l2, l3, l6, l7]
        };
        let ints = |v: __m256i| -> [i32; 8] { first(i32x8::simd_from(t, v).as_slice()) };
        part.sums = s.map(lanes);
        part.join(&lanes(mn), &lanes(mx), &lanes(ma));
        part.clip = ints(cnt).iter().map(|&v| v as u32).sum();
        part.bad = ints(bad).iter().map(|&v| v as u32).sum();
        part
    }
);

fearless_simd::kernel!(
    /// `C32` at AVX-512: 256-bit vectors in one pass (the module documentation).
    pub(crate) fn c32_avx512(t: Avx512, x: &[f32], p: &IqMomentsParams<C32>) -> C32Part {
        let (blocks, _) = x.as_chunks::<BLOCK_F>();
        let mut part = C32Part::EMPTY;
        part.done = blocks.len() * L;
        let z = _mm256_setzero_ps();
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let clip = _mm256_set1_ps(p.clip);
        let shift = _mm256_set1_ps(p.shift);
        let scale = _mm256_set1_ps(p.scale);
        let fmax = _mm256_set1_ps(f32::MAX);
        let mut s = [z; 9];
        let mut ma = z;
        let mut mn = _mm256_set1_ps(f32::INFINITY);
        let mut mx = z;
        let mut cnt = _mm256_setzero_si256();
        let mut bad = _mm256_setzero_si256();
        for b in blocks {
            let (a, c) = b.split_at(L);
            let a: __m256 = f32x8::from_slice(t, a).into();
            let c: __m256 = f32x8::from_slice(t, c).into();
            let re = _mm256_shuffle_ps::<0x88>(a, c);
            let im = _mm256_shuffle_ps::<0xdd>(a, c);
            let (rr, qq) = (_mm256_mul_ps(re, re), _mm256_mul_ps(im, im));
            let pp = _mm256_add_ps(rr, qq);
            let e = _mm256_mul_ps(_mm256_sub_ps(pp, shift), scale);
            let e2 = _mm256_mul_ps(e, e);
            s[0] = _mm256_add_ps(s[0], re);
            s[1] = _mm256_add_ps(s[1], im);
            s[2] = _mm256_add_ps(s[2], rr);
            s[3] = _mm256_add_ps(s[3], qq);
            s[4] = _mm256_add_ps(s[4], _mm256_mul_ps(re, im));
            s[5] = _mm256_add_ps(s[5], e);
            s[6] = _mm256_add_ps(s[6], e2);
            s[7] = _mm256_add_ps(s[7], _mm256_mul_ps(e2, e));
            s[8] = _mm256_add_ps(s[8], _mm256_mul_ps(e2, e2));
            mn = _mm256_min_ps(pp, mn);
            mx = _mm256_max_ps(pp, mx);
            let ar = _mm256_and_ps(re, abs);
            let ai = _mm256_and_ps(im, abs);
            ma = _mm256_max_ps(ar, ma);
            ma = _mm256_max_ps(ai, ma);
            let m = _mm256_or_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(ar, clip),
                _mm256_cmp_ps::<_CMP_GE_OQ>(ai, clip),
            );
            cnt = _mm256_sub_epi32(cnt, _mm256_castps_si256(m));
            bad = _mm256_sub_epi32(
                bad,
                _mm256_castps_si256(_mm256_cmp_ps::<_CMP_NLE_UQ>(pp, fmax)),
            );
        }
        let lanes = |v: __m256| -> Lanes {
            let [l0, l1, l2, l3, l4, l5, l6, l7]: [f32; 8] =
                first(f32x8::simd_from(t, v).as_slice());
            // Lane j holds partial sum `[0, 1, 4, 5, 2, 3, 6, 7][j]`.
            [l0, l1, l4, l5, l2, l3, l6, l7]
        };
        let ints = |v: __m256i| -> [i32; 8] { first(i32x8::simd_from(t, v).as_slice()) };
        part.sums = s.map(lanes);
        part.join(&lanes(mn), &lanes(mx), &lanes(ma));
        part.clip = ints(cnt).iter().map(|&v| v as u32).sum();
        part.bad = ints(bad).iter().map(|&v| v as u32).sum();
        part
    }
);

/// `CQ15` with 128-bit vectors; `$min` and `$max` are the signed 32-bit minimum and maximum of
/// the level.
macro_rules! cq15_128 {
    ($name:ident, $token:ident, $min:expr, $max:expr) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, x: &[i16], p: &IqMomentsParams<CQ15>) -> Cq15Part {
                let (blocks, _) = x.as_chunks::<BLOCK_F>();
                let mut part = Cq15Part::EMPTY;
                part.done = blocks.len() * L;
                let ints = |v: __m128i| -> [i32; 4] { first(i32x4::simd_from(t, v).as_slice()) };
                let words = |v: __m128i| -> [i16; 8] { first(i16x8::simd_from(t, v).as_slice()) };
                let lanes = |v: __m128| -> [f32; 4] { first(f32x4::simd_from(t, v).as_slice()) };
                let load = |h: &[i16]| -> __m128i { i16x8::from_slice(t, h).into() };
                let zi = _mm_setzero_si128();
                let low = _mm_set1_epi32(0xffff);
                let (hi, lo) = thresholds(p.clip);
                let (hi, lo) = (_mm_set1_epi16(hi), _mm_set1_epi16(lo));
                // The integer sums, the extreme components and the samples not clipped.
                let mut s = [zi; 8];
                let (mut vmax, mut vmin, mut uncl) = (zi, zi, zi);
                for b in blocks {
                    let (h0, h1) = b.split_at(L);
                    for h in [h0, h1] {
                        let v = load(h);
                        let m = _mm_and_si128(v, low);
                        let rr = _mm_madd_epi16(m, m);
                        let pp = _mm_madd_epi16(v, v);
                        let up = _mm_slli_epi32::<16>(v);
                        let ri = _mm_madd_epi16(v, up);
                        s[0] = _mm_add_epi32(s[0], _mm_srai_epi32::<16>(up));
                        s[1] = _mm_add_epi32(s[1], _mm_srai_epi32::<16>(v));
                        s[2] = _mm_add_epi32(s[2], _mm_srli_epi32::<16>(rr));
                        s[3] = _mm_add_epi32(s[3], _mm_and_si128(rr, low));
                        s[4] = _mm_add_epi32(s[4], _mm_srli_epi32::<16>(pp));
                        s[5] = _mm_add_epi32(s[5], _mm_and_si128(pp, low));
                        s[6] = _mm_add_epi32(s[6], _mm_srai_epi32::<16>(ri));
                        s[7] = _mm_add_epi32(s[7], _mm_and_si128(ri, low));
                        let g = _mm_or_si128(_mm_cmpgt_epi16(v, hi), _mm_cmpgt_epi16(lo, v));
                        uncl = _mm_sub_epi32(uncl, _mm_cmpeq_epi32(g, zi));
                        vmax = _mm_max_epi16(vmax, v);
                        vmin = _mm_min_epi16(vmin, v);
                    }
                }
                // The power moments and the extremes of the power.
                let z = _mm_setzero_ps();
                let shift = _mm_set1_ps(p.shift);
                let scale = _mm_set1_ps(p.scale);
                let q30 = _mm_set1_ps(1.0 / 1_073_741_824.0);
                let (mut d0, mut d1) = ([z; 4], [z; 4]);
                let mut mn = _mm_set1_epi32(i32::MAX);
                let mut mx = zi;
                let mut pow = |d: &mut [__m128; 4], h: &[i16]| {
                    let v = load(h);
                    let pp = _mm_madd_epi16(v, v);
                    let q = _mm_sub_epi32(pp, _mm_srli_epi32::<31>(pp));
                    mn = $min(mn, q);
                    mx = $max(mx, q);
                    let pf = _mm_mul_ps(_mm_cvtepi32_ps(q), q30);
                    let e = _mm_mul_ps(_mm_sub_ps(pf, shift), scale);
                    let e2 = _mm_mul_ps(e, e);
                    d[0] = _mm_add_ps(d[0], e);
                    d[1] = _mm_add_ps(d[1], e2);
                    d[2] = _mm_add_ps(d[2], _mm_mul_ps(e2, e));
                    d[3] = _mm_add_ps(d[3], _mm_mul_ps(e2, e2));
                };
                for b in blocks {
                    let (h0, h1) = b.split_at(L);
                    pow(&mut d0, h0);
                    pow(&mut d1, h1);
                }
                for ((d, a), b) in part.d.iter_mut().zip(d0).zip(d1) {
                    *d = join(lanes(a), lanes(b));
                }
                let lanes8 = s.map(|v| {
                    let [a, b, c, d] = ints(v);
                    [a, b, c, d, 0, 0, 0, 0]
                });
                cq15_ints(
                    &mut part,
                    &lanes8,
                    &words(vmax),
                    &words(vmin),
                    &ints(mn),
                    &ints(mx),
                    &ints(uncl),
                );
                part
            }
        );
    };
}

/// The signed 32-bit minimum and maximum of SSE2 (a compare and a select).
#[inline]
#[target_feature(enable = "sse2")]
fn min_sse2(a: __m128i, b: __m128i) -> __m128i {
    let m = _mm_cmpgt_epi32(a, b);
    _mm_or_si128(_mm_and_si128(m, b), _mm_andnot_si128(m, a))
}

/// See [`min_sse2`].
#[inline]
#[target_feature(enable = "sse2")]
fn max_sse2(a: __m128i, b: __m128i) -> __m128i {
    let m = _mm_cmpgt_epi32(a, b);
    _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b))
}

cq15_128!(cq15_sse2, Sse2, min_sse2, max_sse2);
cq15_128!(cq15_sse4_2, Sse4_2, _mm_min_epi32, _mm_max_epi32);

fearless_simd::kernel!(
    /// `CQ15` with 256-bit vectors: eight samples per vector, lane `k` sample `k`.
    pub(crate) fn cq15_avx2(t: Avx2, x: &[i16], p: &IqMomentsParams<CQ15>) -> Cq15Part {
        let (blocks, _) = x.as_chunks::<BLOCK_F>();
        let mut part = Cq15Part::EMPTY;
        part.done = blocks.len() * L;
        let ints = |v: __m256i| -> [i32; 8] { first(i32x8::simd_from(t, v).as_slice()) };
        let words = |v: __m256i| -> [i16; 16] { first(i16x16::simd_from(t, v).as_slice()) };
        let lanes = |v: __m256| -> Lanes { first(f32x8::simd_from(t, v).as_slice()) };
        let load = |h: &[i16]| -> __m256i { i16x16::from_slice(t, h).into() };
        let zi = _mm256_setzero_si256();
        let low = _mm256_set1_epi32(0xffff);
        let (hi, lo) = thresholds(p.clip);
        let (hi, lo) = (_mm256_set1_epi16(hi), _mm256_set1_epi16(lo));
        let mut s = [zi; 8];
        let (mut vmax, mut vmin, mut uncl) = (zi, zi, zi);
        for b in blocks {
            let v = load(b);
            let m = _mm256_and_si256(v, low);
            let rr = _mm256_madd_epi16(m, m);
            let pp = _mm256_madd_epi16(v, v);
            let up = _mm256_slli_epi32::<16>(v);
            let ri = _mm256_madd_epi16(v, up);
            s[0] = _mm256_add_epi32(s[0], _mm256_srai_epi32::<16>(up));
            s[1] = _mm256_add_epi32(s[1], _mm256_srai_epi32::<16>(v));
            s[2] = _mm256_add_epi32(s[2], _mm256_srli_epi32::<16>(rr));
            s[3] = _mm256_add_epi32(s[3], _mm256_and_si256(rr, low));
            s[4] = _mm256_add_epi32(s[4], _mm256_srli_epi32::<16>(pp));
            s[5] = _mm256_add_epi32(s[5], _mm256_and_si256(pp, low));
            s[6] = _mm256_add_epi32(s[6], _mm256_srai_epi32::<16>(ri));
            s[7] = _mm256_add_epi32(s[7], _mm256_and_si256(ri, low));
            let g = _mm256_or_si256(_mm256_cmpgt_epi16(v, hi), _mm256_cmpgt_epi16(lo, v));
            uncl = _mm256_sub_epi32(uncl, _mm256_cmpeq_epi32(g, zi));
            vmax = _mm256_max_epi16(vmax, v);
            vmin = _mm256_min_epi16(vmin, v);
        }
        let z = _mm256_setzero_ps();
        let shift = _mm256_set1_ps(p.shift);
        let scale = _mm256_set1_ps(p.scale);
        let q30 = _mm256_set1_ps(1.0 / 1_073_741_824.0);
        let mut d = [z; 4];
        let mut mn = _mm256_set1_epi32(i32::MAX);
        let mut mx = zi;
        for b in blocks {
            let v = load(b);
            let pp = _mm256_madd_epi16(v, v);
            let q = _mm256_sub_epi32(pp, _mm256_srli_epi32::<31>(pp));
            mn = _mm256_min_epi32(mn, q);
            mx = _mm256_max_epi32(mx, q);
            let pf = _mm256_mul_ps(_mm256_cvtepi32_ps(q), q30);
            let e = _mm256_mul_ps(_mm256_sub_ps(pf, shift), scale);
            let e2 = _mm256_mul_ps(e, e);
            d[0] = _mm256_add_ps(d[0], e);
            d[1] = _mm256_add_ps(d[1], e2);
            d[2] = _mm256_add_ps(d[2], _mm256_mul_ps(e2, e));
            d[3] = _mm256_add_ps(d[3], _mm256_mul_ps(e2, e2));
        }
        part.d = d.map(lanes);
        let lanes8 = s.map(ints);
        cq15_ints(
            &mut part,
            &lanes8,
            &words(vmax),
            &words(vmin),
            &ints(mn),
            &ints(mx),
            &ints(uncl),
        );
        part
    }
);
