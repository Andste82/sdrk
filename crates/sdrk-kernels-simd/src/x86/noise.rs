//! The paths of x86-64: SSE2 and SSE4.2 (4 lanes, the `f64` form of the octave and per-lane
//! table loads), AVX2 (8 lanes, the `f64` form and `vpgatherdd`) and AVX-512 (16 lanes,
//! `vpmullq`, `vprorvd`, `vplzcntd` and `vpgatherdd`).

use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_add_epi32, _mm_add_epi64, _mm_add_pd, _mm_and_si128,
    _mm_castpd_ps, _mm_castps_si128, _mm_castsi128_ps, _mm_cvtepi32_pd, _mm_cvtepi32_ps,
    _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_cvttps_epi32, _mm_extract_epi32, _mm_madd_epi16,
    _mm_mul_epu32, _mm_mul_ps, _mm_mulhrs_epi16, _mm_or_si128, _mm_packs_epi32, _mm_set_epi64x,
    _mm_set1_epi32, _mm_set1_epi64x, _mm_set1_pd, _mm_set1_ps, _mm_setr_epi32, _mm_shuffle_epi32,
    _mm_shuffle_ps, _mm_sign_epi32, _mm_slli_epi32, _mm_slli_epi64, _mm_srai_epi32, _mm_srl_epi64,
    _mm_srli_epi32, _mm_srli_epi64, _mm_sub_epi32, _mm_unpackhi_epi64, _mm_xor_si128,
    _mm256_add_epi32, _mm256_add_epi64, _mm256_add_pd, _mm256_and_si256, _mm256_blend_epi32,
    _mm256_castpd_ps, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_castsi256_si128,
    _mm256_cvtepi32_pd, _mm256_cvtepi32_ps, _mm256_extracti128_si256, _mm256_i32gather_epi32,
    _mm256_mul_epu32, _mm256_mul_ps, _mm256_mulhrs_epi16, _mm256_or_si256, _mm256_packs_epi32,
    _mm256_permute4x64_epi64, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_set1_pd,
    _mm256_set1_ps, _mm256_setr_epi64x, _mm256_shuffle_ps, _mm256_sign_epi32, _mm256_slli_epi64,
    _mm256_sllv_epi32, _mm256_srai_epi32, _mm256_srl_epi64, _mm256_srli_epi32, _mm256_srli_epi64,
    _mm256_srlv_epi32, _mm256_sub_epi32, _mm256_xor_si256, _mm512_add_epi32, _mm512_add_epi64,
    _mm512_and_si512, _mm512_cvtepi32_ps, _mm512_cvtsepi32_epi16, _mm512_i32gather_epi32,
    _mm512_lzcnt_epi32, _mm512_mask_blend_epi32, _mm512_mask_sub_epi32, _mm512_movepi32_mask,
    _mm512_mul_epi32, _mm512_mul_ps, _mm512_mulhrs_epi16, _mm512_mullo_epi64, _mm512_or_si512,
    _mm512_permutex2var_epi32, _mm512_rorv_epi32, _mm512_set1_epi32, _mm512_set1_epi64,
    _mm512_set1_ps, _mm512_setr_epi32, _mm512_setr_epi64, _mm512_setzero_si512, _mm512_slli_epi32,
    _mm512_slli_epi64, _mm512_sllv_epi32, _mm512_sra_epi64, _mm512_srli_epi32, _mm512_srli_epi64,
    _mm512_sub_epi32, _mm512_xor_si512,
};

use fearless_simd::{f32x4, f32x8, f32x16, i16x8, i16x16, prelude::*};
use sdrk_core::kernels::noise::{GaussScale, Pcg32, gauss_icdf_table, normal_q17};

use crate::generic::noise::{Lanes, Q15Shift, drive, entry, in_order, pipeline};

/// `(hi >> 15) & 0xFFFF` of the `f64` form minus the table index (`1022 << 5`).
const F64_INDEX_BIAS: usize = 32_704;

// -----------------------------------------------------------------------------------------
// SSE2 and SSE4.2: two `u64` lanes per register, four draws per block.

/// The LCG constants of the lanes: the low and the high word of `a`, and `c`.
#[derive(Clone, Copy)]
struct Jump128 {
    a_lo: __m128i,
    a_hi: __m128i,
    c: __m128i,
}

#[target_feature(enable = "sse2")]
#[inline]
fn jump128(a: u64, c: u64) -> Jump128 {
    Jump128 {
        a_lo: _mm_set1_epi64x(a as i64),
        a_hi: _mm_set1_epi64x((a >> 32) as i64),
        c: _mm_set1_epi64x(c as i64),
    }
}

/// `a · s + c` per `u64` lane (three `pmuludq`).
#[target_feature(enable = "sse2")]
#[inline]
fn step128(s: __m128i, j: Jump128) -> __m128i {
    let lo = _mm_mul_epu32(s, j.a_lo);
    let cross = _mm_add_epi64(
        _mm_mul_epu32(_mm_srli_epi64::<32>(s), j.a_lo),
        _mm_mul_epu32(s, j.a_hi),
    );
    _mm_add_epi64(_mm_add_epi64(lo, j.c), _mm_slli_epi64::<32>(cross))
}

/// The draws of the two states of `s` in the low words of the `u64` lanes: the xorshift,
/// and the rotation by `rot = s >> 59` as the product with `2^(31 - rot)` (built from the
/// `f32` exponent field; `cvttps2dq` of `2^31` gives `0x8000_0000`, which is the right
/// factor): with `y = xs · 2^(31 - rot)`, `rotr(xs, rot)` is the low word of
/// `(y << 1) | (y >> 31)`.
#[target_feature(enable = "sse2")]
#[inline]
fn draws128(s: __m128i) -> __m128i {
    let xs = _mm_srli_epi64::<27>(_mm_xor_si128(_mm_srli_epi64::<18>(s), s));
    let rot = _mm_srli_epi64::<59>(s);
    let exp = _mm_slli_epi32::<23>(_mm_sub_epi32(_mm_set1_epi32(158), rot));
    let y = _mm_mul_epu32(xs, _mm_cvttps_epi32(_mm_castsi128_ps(exp)));
    _mm_or_si128(_mm_slli_epi64::<1>(y), _mm_srli_epi64::<31>(y))
}

/// The four draws of the states `e` (draws 0, 1) and `o` (draws 2, 3), in draw order.
#[target_feature(enable = "sse2")]
#[inline]
fn draws4(e: __m128i, o: __m128i) -> __m128i {
    let (e, o) = (_mm_castsi128_ps(draws128(e)), _mm_castsi128_ps(draws128(o)));
    _mm_castps_si128(_mm_shuffle_ps::<0x88>(e, o))
}

/// The high words of the `f64` values `(r & 0x7FFF_FFFF) + 0.5` of four draws.
#[target_feature(enable = "sse2")]
#[inline]
fn high_words4(r: __m128i) -> __m128i {
    let v = _mm_and_si128(r, _mm_set1_epi32(0x7FFF_FFFF));
    let half = _mm_set1_pd(0.5);
    let a = _mm_add_pd(_mm_cvtepi32_pd(v), half);
    let b = _mm_add_pd(_mm_cvtepi32_pd(_mm_unpackhi_epi64(v, v)), half);
    _mm_castps_si128(_mm_shuffle_ps::<0xDD>(_mm_castpd_ps(a), _mm_castpd_ps(b)))
}

/// The table indices of the high words plus 32768, a multiple of 1024 that [`entry`] masks
/// away (`(hi >> 15) + 64`; the sign bit lands in bit 16 and is masked away as well).
#[target_feature(enable = "sse2")]
#[inline]
fn indices4(hi: __m128i) -> __m128i {
    _mm_add_epi32(_mm_srli_epi32::<15>(hi), _mm_set1_epi32(64))
}

/// The table entries of four indices, extracted with `movd` and shuffles.
#[target_feature(enable = "sse2")]
#[inline]
fn lookup4_sse2(i: __m128i) -> __m128i {
    let lane = |k: __m128i| entry(_mm_cvtsi128_si32(k) as u32) as i32;
    _mm_setr_epi32(
        lane(i),
        lane(_mm_shuffle_epi32::<0x55>(i)),
        lane(_mm_shuffle_epi32::<0xAA>(i)),
        lane(_mm_shuffle_epi32::<0xFF>(i)),
    )
}

/// The table entries of four indices, extracted with `pextrd`.
#[target_feature(enable = "sse4.1")]
#[inline]
fn lookup4_sse41(i: __m128i) -> __m128i {
    let lane = |v: i32| entry(v as u32) as i32;
    _mm_setr_epi32(
        lane(_mm_cvtsi128_si32(i)),
        lane(_mm_extract_epi32::<1>(i)),
        lane(_mm_extract_epi32::<2>(i)),
        lane(_mm_extract_epi32::<3>(i)),
    )
}

/// `base - ((slope · frac + 2^14) >> 15)` with `pmaddwd`: the pairs `(slope, 1)` and
/// `(frac, 2^14)` (the high halves of both lanes are 0 and 1 << 14 after the `or`).
#[target_feature(enable = "sse2")]
#[inline]
fn interp4_sse2(e: __m128i, hi: __m128i) -> __m128i {
    let slope = _mm_or_si128(
        _mm_and_si128(e, _mm_set1_epi32(0xFFF)),
        _mm_set1_epi32(1 << 16),
    );
    let frac = _mm_or_si128(
        _mm_and_si128(hi, _mm_set1_epi32(0x7FFF)),
        _mm_set1_epi32(1 << 30),
    );
    let prod = _mm_srli_epi32::<15>(_mm_madd_epi16(slope, frac));
    _mm_sub_epi32(_mm_srli_epi32::<12>(e), prod)
}

/// `base - ((slope · frac + 2^14) >> 15)` with `pmulhrsw` (the high halves are 0).
#[target_feature(enable = "ssse3")]
#[inline]
fn interp4_ssse3(e: __m128i, hi: __m128i) -> __m128i {
    let slope = _mm_and_si128(e, _mm_set1_epi32(0xFFF));
    let frac = _mm_and_si128(hi, _mm_set1_epi32(0x7FFF));
    _mm_sub_epi32(_mm_srli_epi32::<12>(e), _mm_mulhrs_epi16(slope, frac))
}

/// `mag` with the sign of the draw `r`: `(mag ^ s) - s`, `s = r >> 31` (arithmetic).
#[target_feature(enable = "sse2")]
#[inline]
fn sign4_sse2(mag: __m128i, r: __m128i) -> __m128i {
    let s = _mm_srai_epi32::<31>(r);
    _mm_sub_epi32(_mm_xor_si128(mag, s), s)
}

/// `mag` with the sign of the draw `r` (`psignd` of `r | 1`, never 0).
#[target_feature(enable = "ssse3")]
#[inline]
fn sign4_ssse3(mag: __m128i, r: __m128i) -> __m128i {
    _mm_sign_epi32(mag, _mm_or_si128(r, _mm_set1_epi32(1)))
}

/// The exact `Q15` values of four `zq` as `i32` (see [`Q15Shift`]), with `k` its constants
/// (`ms`, `k1`, the shift count, `k2`).
#[target_feature(enable = "sse2")]
#[inline]
fn q15_4(zq: __m128i, k: Q15Consts128) -> __m128i {
    let zb = _mm_add_epi32(zq, _mm_set1_epi32(1 << 20));
    let e = _mm_mul_epu32(zb, k.ms);
    let o = _mm_mul_epu32(_mm_srli_epi64::<32>(zb), k.ms);
    let e = _mm_srl_epi64(_mm_add_epi64(e, k.k1), k.sh);
    let o = _mm_srl_epi64(_mm_add_epi64(o, k.k1), k.sh);
    _mm_sub_epi32(_mm_or_si128(e, _mm_slli_epi64::<32>(o)), k.k2)
}

/// The vector constants of [`Q15Shift`].
#[derive(Clone, Copy)]
struct Q15Consts128 {
    ms: __m128i,
    k1: __m128i,
    sh: __m128i,
    k2: __m128i,
}

#[target_feature(enable = "sse2")]
#[inline]
fn q15_consts128(q: Q15Shift) -> Q15Consts128 {
    Q15Consts128 {
        ms: _mm_set1_epi64x(i64::from(q.ms)),
        k1: _mm_set1_epi64x(q.k1 as i64),
        sh: _mm_cvtsi32_si128(q.sh as i32),
        k2: _mm_set1_epi32(q.k2),
    }
}

/// The lane states of draws 0, 1 and 2, 3.
#[target_feature(enable = "sse2")]
#[inline]
fn states128(l: &Lanes<4>) -> (__m128i, __m128i) {
    let [s0, s1, s2, s3] = l.s;
    let v = |a: u64, b: u64| _mm_set_epi64x(b as i64, a as i64);
    (v(s0, s1), v(s2, s3))
}

/// The draws of the next block, their high words and their table indices; the states
/// step.
#[target_feature(enable = "sse2")]
#[inline]
fn prepare4(e: &mut __m128i, o: &mut __m128i, j: Jump128) -> [__m128i; 3] {
    let r = draws4(*e, *o);
    *e = step128(*e, j);
    *o = step128(*o, j);
    let hi = high_words4(r);
    [r, hi, indices4(hi)]
}

/// The SSE2 and SSE4.2 paths: the same blocks, with the lookup, the interpolation and the
/// sign of the level.
macro_rules! sse_paths {
    ($token:ident, $f32:ident, $q15:ident, $lookup:ident, $interp:ident, $sign:ident) => {
        fearless_simd::kernel!(
            #[inline(always)]
            pub(crate) fn $f32(t: $token, rng: &mut Pcg32, scale: GaussScale, out: &mut [f32]) {
                let scalar = |r| scale.f32_value(normal_q17(r));
                drive::<f32, 4, 4>(rng, out, scalar, |l: &Lanes<4>, body: &mut [f32]| {
                    let j = jump128(l.a, l.c);
                    let (mut e, mut o) = states128(l);
                    let s17 = _mm_set1_ps(scale.s17());
                    pipeline::<_, _, _, 4, 1>(
                        body,
                        || prepare4(&mut e, &mut o, j),
                        |[r, hi, idx]: [__m128i; 3]| $sign($interp($lookup(idx), hi), r),
                        |[zq]: [__m128i; 1], chunk: &mut [f32]| {
                            f32x4::simd_from(t, _mm_mul_ps(_mm_cvtepi32_ps(zq), s17))
                                .store_slice(chunk);
                        },
                    );
                });
            }
        );

        fearless_simd::kernel!(
            #[inline(always)]
            pub(crate) fn $q15(t: $token, rng: &mut Pcg32, scale: GaussScale, out: &mut [i16]) {
                let scalar = |r| scale.q15_value(normal_q17(r)).0;
                let k = q15_consts128(Q15Shift::new(scale));
                drive::<i16, 4, 8>(rng, out, scalar, |l: &Lanes<4>, body: &mut [i16]| {
                    let j = jump128(l.a, l.c);
                    let (mut e, mut o) = states128(l);
                    pipeline::<_, _, _, 8, 2>(
                        body,
                        || prepare4(&mut e, &mut o, j),
                        |[r, hi, idx]: [__m128i; 3]| q15_4($sign($interp($lookup(idx), hi), r), k),
                        |[m0, m1]: [__m128i; 2], chunk: &mut [i16]| {
                            i16x8::simd_from(t, _mm_packs_epi32(m0, m1)).store_slice(chunk);
                        },
                    );
                });
            }
        );
    };
}

sse_paths!(
    Sse2,
    f32_sse2,
    q15_sse2,
    lookup4_sse2,
    interp4_sse2,
    sign4_sse2
);
sse_paths!(
    Sse4_2,
    f32_sse4_2,
    q15_sse4_2,
    lookup4_sse41,
    interp4_ssse3,
    sign4_ssse3
);

// -----------------------------------------------------------------------------------------
// AVX2: four `u64` lanes per register, eight draws per block.

#[derive(Clone, Copy)]
struct Jump256 {
    a_lo: __m256i,
    a_hi: __m256i,
    c: __m256i,
}

#[target_feature(enable = "avx2")]
#[inline]
fn jump256(a: u64, c: u64) -> Jump256 {
    Jump256 {
        a_lo: _mm256_set1_epi64x(a as i64),
        a_hi: _mm256_set1_epi64x((a >> 32) as i64),
        c: _mm256_set1_epi64x(c as i64),
    }
}

/// `a · s + c` per `u64` lane (three `vpmuludq`).
#[target_feature(enable = "avx2")]
#[inline]
fn step256(s: __m256i, j: Jump256) -> __m256i {
    let lo = _mm256_mul_epu32(s, j.a_lo);
    let cross = _mm256_add_epi64(
        _mm256_mul_epu32(_mm256_srli_epi64::<32>(s), j.a_lo),
        _mm256_mul_epu32(s, j.a_hi),
    );
    _mm256_add_epi64(_mm256_add_epi64(lo, j.c), _mm256_slli_epi64::<32>(cross))
}

/// The lane states of draws 0 to 3 and 4 to 7.
#[target_feature(enable = "avx2")]
#[inline]
fn states256(l: &Lanes<8>) -> (__m256i, __m256i) {
    let [s0, s1, s2, s3, s4, s5, s6, s7] = l.s;
    let v =
        |a: u64, b: u64, c: u64, d: u64| _mm256_setr_epi64x(a as i64, b as i64, c as i64, d as i64);
    (v(s0, s1, s2, s3), v(s4, s5, s6, s7))
}

/// The high words of the `f64` form and the table indices (plus 32704) of the eight draws
/// of the states `e` (draws 0 to 3) and `o` (draws 4 to 7), in draw order; the states step.
///
/// The in-lane `vshufps` of the two state registers gives the draws in the order
/// `0 1 4 5 | 2 3 6 7`; the conversions of the two halves to `f64` and the `vshufps` of
/// their high words put them back in draw order. The sign travels in the `f64`: a negative
/// draw is converted as `-(v + 1)` (`r ^ 0x7FFF_FFFF`), so the value is `-(v + 0.5)`.
#[target_feature(enable = "avx2")]
#[inline]
fn prepare8(e: &mut __m256i, o: &mut __m256i, j: Jump256) -> [__m256i; 2] {
    let (se, so) = (*e, *o);
    *e = step256(se, j);
    *o = step256(so, j);
    let xorshift =
        |s: __m256i| _mm256_srli_epi64::<27>(_mm256_xor_si256(_mm256_srli_epi64::<18>(s), s));
    let (xe, xo) = (
        _mm256_castsi256_ps(xorshift(se)),
        _mm256_castsi256_ps(xorshift(so)),
    );
    let xs = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(xe, xo));
    let (he, ho) = (_mm256_castsi256_ps(se), _mm256_castsi256_ps(so));
    let rot = _mm256_srli_epi32::<27>(_mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(he, ho)));
    // A left shift by 32 gives 0, so `rot = 0` is right.
    let r = _mm256_or_si256(
        _mm256_srlv_epi32(xs, rot),
        _mm256_sllv_epi32(xs, _mm256_sub_epi32(_mm256_set1_epi32(32), rot)),
    );
    let sv = _mm256_xor_si256(r, _mm256_srli_epi32::<1>(_mm256_srai_epi32::<31>(r)));
    let half = _mm256_set1_pd(0.5);
    let a = _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(sv)), half);
    let b = _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(sv)), half);
    let hi = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(
        _mm256_castpd_ps(a),
        _mm256_castpd_ps(b),
    ));
    let idx = _mm256_and_si256(_mm256_srli_epi32::<15>(hi), _mm256_set1_epi32(0xFFFF));
    [hi, idx]
}

/// `zq` of eight draws from their high words and indices: `vpgatherdd`, the interpolation
/// and the sign.
#[target_feature(enable = "avx2")]
#[inline]
fn finish8([hi, idx]: [__m256i; 2]) -> __m256i {
    let base = gauss_icdf_table()
        .as_ptr()
        .cast::<i32>()
        .wrapping_sub(F64_INDEX_BIAS);
    // SAFETY: every index lies in `32704 ..= 33727` (the exponent field 1022 to 1053 and
    // the segment), so every address `base + 4 · idx` is one of the 1024 entries of the
    // table.
    let ent = unsafe { _mm256_i32gather_epi32::<4>(base, idx) };
    let slope = _mm256_and_si256(ent, _mm256_set1_epi32(0xFFF));
    let frac = _mm256_and_si256(hi, _mm256_set1_epi32(0x7FFF));
    let mag = _mm256_sub_epi32(
        _mm256_srli_epi32::<12>(ent),
        _mm256_mulhrs_epi16(slope, frac),
    );
    // The high word is never 0 (its exponent field is at least 1022).
    _mm256_sign_epi32(mag, hi)
}

/// The exact `Q15` values of eight `zq` as `i32` (see [`Q15Shift`]).
#[target_feature(enable = "avx2")]
#[inline]
fn q15_8(zq: __m256i, k: Q15Consts256) -> __m256i {
    let zb = _mm256_add_epi32(zq, _mm256_set1_epi32(1 << 20));
    let e = _mm256_mul_epu32(zb, k.ms);
    let o = _mm256_mul_epu32(_mm256_srli_epi64::<32>(zb), k.ms);
    let e = _mm256_srl_epi64(_mm256_add_epi64(e, k.k1), k.sh);
    let o = _mm256_srl_epi64(_mm256_add_epi64(o, k.k1), k.sh);
    let m = _mm256_blend_epi32::<0xAA>(e, _mm256_slli_epi64::<32>(o));
    _mm256_sub_epi32(m, k.k2)
}

#[derive(Clone, Copy)]
struct Q15Consts256 {
    ms: __m256i,
    k1: __m256i,
    sh: __m128i,
    k2: __m256i,
}

#[target_feature(enable = "avx2")]
#[inline]
fn q15_consts256(q: Q15Shift) -> Q15Consts256 {
    Q15Consts256 {
        ms: _mm256_set1_epi64x(i64::from(q.ms)),
        k1: _mm256_set1_epi64x(q.k1 as i64),
        sh: _mm_cvtsi32_si128(q.sh as i32),
        k2: _mm256_set1_epi32(q.k2),
    }
}

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn f32_avx2(t: Avx2, rng: &mut Pcg32, scale: GaussScale, out: &mut [f32]) {
        let scalar = |r| scale.f32_value(normal_q17(r));
        drive::<f32, 8, 8>(rng, out, scalar, |l: &Lanes<8>, body: &mut [f32]| {
            let j = jump256(l.a, l.c);
            let (mut e, mut o) = states256(l);
            let s17 = _mm256_set1_ps(scale.s17());
            pipeline::<_, _, _, 8, 1>(
                body,
                || prepare8(&mut e, &mut o, j),
                |p: [__m256i; 2]| finish8(p),
                |[zq]: [__m256i; 1], chunk: &mut [f32]| {
                    f32x8::simd_from(t, _mm256_mul_ps(_mm256_cvtepi32_ps(zq), s17))
                        .store_slice(chunk);
                },
            );
        });
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn q15_avx2(t: Avx2, rng: &mut Pcg32, scale: GaussScale, out: &mut [i16]) {
        let scalar = |r| scale.q15_value(normal_q17(r)).0;
        let k = q15_consts256(Q15Shift::new(scale));
        drive::<i16, 8, 16>(rng, out, scalar, |l: &Lanes<8>, body: &mut [i16]| {
            let j = jump256(l.a, l.c);
            let (mut e, mut o) = states256(l);
            in_order::<_, _, _, 16, 2>(
                body,
                || prepare8(&mut e, &mut o, j),
                |p: [__m256i; 2]| q15_8(finish8(p), k),
                |[m0, m1]: [__m256i; 2], chunk: &mut [i16]| {
                    // The in-lane pack gives values 0 to 3, 8 to 11 | 4 to 7, 12 to 15.
                    let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(m0, m1));
                    i16x16::simd_from(t, p).store_slice(chunk);
                },
            );
        });
    }
);

// -----------------------------------------------------------------------------------------
// AVX-512: eight `u64` lanes per register, sixteen draws per block.

/// The lane states of draws 0 to 7 and 8 to 15.
#[target_feature(enable = "avx512f")]
#[inline]
fn states512(l: &Lanes<16>) -> (__m512i, __m512i) {
    let [
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        s8,
        s9,
        s10,
        s11,
        s12,
        s13,
        s14,
        s15,
    ] = l.s;
    let v = |s: [u64; 8]| {
        let [a, b, c, d, e, f, g, h] = s.map(|x| x as i64);
        _mm512_setr_epi64(a, b, c, d, e, f, g, h)
    };
    (
        v([s0, s1, s2, s3, s4, s5, s6, s7]),
        v([s8, s9, s10, s11, s12, s13, s14, s15]),
    )
}

/// The jump of sixteen draws.
#[derive(Clone, Copy)]
struct Jump512 {
    a: __m512i,
    c: __m512i,
}

/// The draws of the states `e` (draws 0 to 7) and `o` (draws 8 to 15) in draw order, the
/// table indices (minus 960) and the fractions of `x = 2r + 1`; the states step.
/// `vpermt2d` collects the low and the high words, `vprorvd` rotates, and `vplzcntd` with
/// `vpsllvd` gives the octave and the position of `x`.
#[target_feature(enable = "avx512f,avx512bw,avx512cd,avx512dq")]
#[inline]
fn prepare16(e: &mut __m512i, o: &mut __m512i, j: Jump512) -> [__m512i; 3] {
    let (se, so) = (*e, *o);
    *e = _mm512_add_epi64(_mm512_mullo_epi64(se, j.a), j.c);
    *o = _mm512_add_epi64(_mm512_mullo_epi64(so, j.a), j.c);
    let xorshift =
        |s: __m512i| _mm512_srli_epi64::<27>(_mm512_xor_si512(_mm512_srli_epi64::<18>(s), s));
    let low = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let high = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let xs = _mm512_permutex2var_epi32(xorshift(se), low, xorshift(so));
    let rot = _mm512_srli_epi32::<27>(_mm512_permutex2var_epi32(se, high, so));
    let r = _mm512_rorv_epi32(xs, rot);
    let x = _mm512_or_si512(_mm512_add_epi32(r, r), _mm512_set1_epi32(1));
    let c = _mm512_lzcnt_epi32(x);
    let n = _mm512_sllv_epi32(x, c);
    // `32 L + sub = (n >> 26) - 32 c + 960`; the 960 is in the base of the gather.
    let idx = _mm512_sub_epi32(_mm512_srli_epi32::<26>(n), _mm512_slli_epi32::<5>(c));
    let frac = _mm512_and_si512(_mm512_srli_epi32::<11>(n), _mm512_set1_epi32(0x7FFF));
    [r, idx, frac]
}

/// `zq` of sixteen draws from their indices and fractions: `vpgatherdd`, the interpolation
/// and the sign (a masked subtraction).
#[target_feature(enable = "avx512f,avx512bw,avx512cd,avx512dq")]
#[inline]
fn finish16([r, idx, frac]: [__m512i; 3]) -> __m512i {
    let base = gauss_icdf_table().as_ptr().cast::<i32>().wrapping_add(960);
    // SAFETY: every index lies in `-960 ..= 63` (`c` in 0 to 31, `n >> 26` in 32 to 63),
    // so every address `base + 4 · idx` is one of the 1024 entries of the table.
    let ent = unsafe { _mm512_i32gather_epi32::<4>(idx, base) };
    let slope = _mm512_and_si512(ent, _mm512_set1_epi32(0xFFF));
    let mag = _mm512_sub_epi32(
        _mm512_srli_epi32::<12>(ent),
        _mm512_mulhrs_epi16(slope, frac),
    );
    _mm512_mask_sub_epi32(mag, _mm512_movepi32_mask(r), _mm512_setzero_si512(), mag)
}

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn f32_avx512(t: Avx512, rng: &mut Pcg32, scale: GaussScale, out: &mut [f32]) {
        let scalar = |r| scale.f32_value(normal_q17(r));
        drive::<f32, 16, 16>(rng, out, scalar, |l: &Lanes<16>, body: &mut [f32]| {
            let j = Jump512 {
                a: _mm512_set1_epi64(l.a as i64),
                c: _mm512_set1_epi64(l.c as i64),
            };
            let (mut e, mut o) = states512(l);
            let s17 = _mm512_set1_ps(scale.s17());
            pipeline::<_, _, _, 16, 1>(
                body,
                || prepare16(&mut e, &mut o, j),
                |p: [__m512i; 3]| finish16(p),
                |[zq]: [__m512i; 1], chunk: &mut [f32]| {
                    f32x16::simd_from(t, _mm512_mul_ps(_mm512_cvtepi32_ps(zq), s17))
                        .store_slice(chunk);
                },
            );
        });
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn q15_avx512(t: Avx512, rng: &mut Pcg32, scale: GaussScale, out: &mut [i16]) {
        let scalar = |r| scale.q15_value(normal_q17(r)).0;
        let q = Q15Shift::new(scale);
        let ms = _mm512_set1_epi64(i64::from(q.ms));
        let half = _mm512_set1_epi64(q.half as i64);
        let sh = _mm_cvtsi32_si128(q.sh as i32);
        drive::<i16, 16, 16>(rng, out, scalar, |l: &Lanes<16>, body: &mut [i16]| {
            let j = Jump512 {
                a: _mm512_set1_epi64(l.a as i64),
                c: _mm512_set1_epi64(l.c as i64),
            };
            let (mut e, mut o) = states512(l);
            in_order::<_, _, _, 16, 1>(
                body,
                || prepare16(&mut e, &mut o, j),
                |p: [__m512i; 3]| finish16(p),
                |[zq]: [__m512i; 1], chunk: &mut [i16]| {
                    // `floor((zq · ms + half) / 2^sh)` with the signed product and shift.
                    let pe = _mm512_sra_epi64(_mm512_add_epi64(_mm512_mul_epi32(zq, ms), half), sh);
                    let po = _mm512_sra_epi64(
                        _mm512_add_epi64(_mm512_mul_epi32(_mm512_srli_epi64::<32>(zq), ms), half),
                        sh,
                    );
                    let m = _mm512_mask_blend_epi32(0xAAAA, pe, _mm512_slli_epi64::<32>(po));
                    i16x16::simd_from(t, _mm512_cvtsepi32_epi16(m)).store_slice(chunk);
                },
            );
        });
    }
);
