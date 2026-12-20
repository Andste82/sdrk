//! SSE2 and SSE4.2 (the same code), AVX2 and AVX-512. Every path has a loop for the scale 1
//! (`s v = v` exactly for every value but NaN, whose bits are not part of the contract), which
//! leaves out the products with the scale, and one for any other scale.
#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the slices of the unrolled bodies before optimization; the loops \
              keep them in registers"
)]
use core::arch::x86_64::{
    __m128, __m256, __m512, __m512i, __mmask16, _mm_add_ps, _mm_and_ps, _mm_castps_si128,
    _mm_castsi128_ps, _mm_movehl_ps, _mm_movelh_ps, _mm_mul_ps, _mm_or_ps, _mm_set1_epi32,
    _mm_set1_ps, _mm_shuffle_epi32, _mm_shuffle_ps, _mm_sub_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
    _mm256_add_ps, _mm256_and_ps, _mm256_castps256_ps128, _mm256_castsi256_ps,
    _mm256_extractf128_ps, _mm256_insertf128_ps, _mm256_mul_ps, _mm256_or_ps,
    _mm256_permute2f128_ps, _mm256_permutevar8x32_ps, _mm256_set1_epi32, _mm256_set1_ps,
    _mm256_setr_epi32, _mm256_setr_ps, _mm256_shuffle_ps, _mm256_sub_ps, _mm256_unpackhi_ps,
    _mm256_unpacklo_ps, _mm512_add_ps, _mm512_and_ps, _mm512_castps256_ps512,
    _mm512_castps512_ps256, _mm512_castsi512_ps, _mm512_insertf32x8, _mm512_mask_permutexvar_ps,
    _mm512_mask_sub_ps, _mm512_mul_ps, _mm512_or_ps, _mm512_permutex2var_ps, _mm512_set1_epi32,
    _mm512_set1_ps, _mm512_setr_epi32, _mm512_sub_ps,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x8, f32x16, i32x16};

use crate::generic::qam::{lanes64, steps};

/// The constants of the output layout of 64-QAM for four components (12 soft bits).
static LANES64_SSE: [[[f32; 4]; 4]; 3] = lanes64::<4>();
/// The constants of the output layout of 64-QAM for eight components (24 soft bits).
static LANES64_AVX2: [[[f32; 8]; 4]; 3] = lanes64::<8>();

/// `$v` times the scale `$sv` (`$mul`), or `$v` itself in the loop of the scale 1.
macro_rules! scaled {
    (true, $mul:ident, $sv:expr, $v:expr) => {
        $v
    };
    (false, $mul:ident, $sv:expr, $v:expr) => {
        $mul($sv, $v)
    };
}

/// The 16-QAM path of SSE2 and SSE4.2: four components per step, the two soft bits per
/// component lane, interleaved by `unpcklps` and `unpckhps`.
macro_rules! qam16_sse {
    ($name:ident, $token:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
                let (sv, cv, two) = (_mm_set1_ps(s), _mm_set1_ps(c), _mm_set1_ps(2.0));
                let abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
                macro_rules! run {
                    ($unit:tt) => {
                        steps!(x, out, 4, 8, 4, |i, o| {
                            let xv: __m128 = f32x4::from_slice(t, i).into();
                            let v = _mm_mul_ps(xv, cv);
                            let b0 = scaled!($unit, _mm_mul_ps, sv, v);
                            let b1 =
                                scaled!($unit, _mm_mul_ps, sv, _mm_sub_ps(two, _mm_and_ps(v, abs)));
                            let (o0, o1) = o.split_at_mut(4);
                            f32x4::simd_from(t, _mm_unpacklo_ps(b0, b1)).store_slice(o0);
                            f32x4::simd_from(t, _mm_unpackhi_ps(b0, b1)).store_slice(o1);
                        })
                    };
                }
                if s == 1.0 { run!(true) } else { run!(false) }
            }
        );
    };
}
qam16_sse!(qam16_sse2, Sse2);
qam16_sse!(qam16_sse4_2, Sse4_2);

/// The 64-QAM path of SSE2 and SSE4.2: four components per step in the output layout (the
/// three copies of `v` by `pshufd`, which leaves `v` in its register, and the per-lane
/// sequence of the module documentation).
macro_rules! qam64_sse {
    ($name:ident, $token:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
                let (sv, cv) = (_mm_set1_ps(s), _mm_set1_ps(c));
                let ld = |r: &[f32; 4]| -> __m128 { f32x4::from_slice(t, r).into() };
                let lanes = |[m1, k1, m2, k2]: &[[f32; 4]; 4]| (ld(m1), ld(k1), ld(m2), ld(k2));
                let [c0, c1, c2] = &LANES64_SSE;
                let consts = [lanes(c0), lanes(c1), lanes(c2)];
                macro_rules! run {
                    ($unit:tt) => {
                        steps!(x, out, 4, 12, 4, |i, o| {
                            let xv: __m128 = f32x4::from_slice(t, i).into();
                            let v = _mm_castps_si128(_mm_mul_ps(xv, cv));
                            // Components 0 0 0 1, 1 1 2 2, 2 3 3 3.
                            let d = [
                                _mm_castsi128_ps(_mm_shuffle_epi32::<0x40>(v)),
                                _mm_castsi128_ps(_mm_shuffle_epi32::<0xa5>(v)),
                                _mm_shuffle_ps::<0xfe>(_mm_castsi128_ps(v), _mm_castsi128_ps(v)),
                            ];
                            let (o0, rest) = o.split_at_mut(4);
                            let (o1, o2) = rest.split_at_mut(4);
                            for ((o, d), (m1, k1, m2, k2)) in
                                [o0, o1, o2].into_iter().zip(d).zip(consts)
                            {
                                let y = _mm_add_ps(_mm_or_ps(d, m1), k1);
                                let r = _mm_add_ps(_mm_or_ps(y, m2), k2);
                                f32x4::simd_from(t, scaled!($unit, _mm_mul_ps, sv, r))
                                    .store_slice(o);
                            }
                        })
                    };
                }
                if s == 1.0 { run!(true) } else { run!(false) }
            }
        );
    };
}
qam64_sse!(qam64_sse2, Sse2);
qam64_sse!(qam64_sse4_2, Sse4_2);

fearless_simd::kernel!(
    /// The 16-QAM path of AVX2: eight components per step. Scale 1: the two soft bits per
    /// component lane, interleaved by the in-lane unpacks and put in order by `vinsertf128`
    /// and `vperm2f128` (the least shuffle work at the store bound of `znver3`). Any other
    /// scale: the output layout, `v` copied per soft bit by two `vpermps` and the lanes of
    /// the second soft bit turned into `2 - |v|` by `w = v | m`, `w + k` (`m` the sign bit,
    /// `k` 2 there; 0 and -0.0 in the lanes of the first soft bit), so that the products
    /// with the scale run on whole output vectors.
    pub(crate) fn qam16_avx2(t: Avx2, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv, two) = (_mm256_set1_ps(s), _mm256_set1_ps(c), _mm256_set1_ps(2.0));
        if s == 1.0 {
            let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
            steps!(x, out, 8, 16, 4, |i, o| {
                let xv: __m256 = f32x8::from_slice(t, i).into();
                let v = _mm256_mul_ps(xv, cv);
                let b1 = _mm256_sub_ps(two, _mm256_and_ps(v, abs));
                let lo = _mm256_unpacklo_ps(v, b1);
                let hi = _mm256_unpackhi_ps(v, b1);
                let (o0, o1) = o.split_at_mut(8);
                let first = _mm256_insertf128_ps::<1>(lo, _mm256_castps256_ps128(hi));
                f32x8::simd_from(t, first).store_slice(o0);
                f32x8::simd_from(t, _mm256_permute2f128_ps::<0x31>(lo, hi)).store_slice(o1);
            })
        } else {
            let sign = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
            let k = _mm256_setr_ps(-0.0, 2.0, -0.0, 2.0, -0.0, 2.0, -0.0, 2.0);
            let lo = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
            let hi = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
            steps!(x, out, 8, 16, 4, |i, o| {
                let xv: __m256 = f32x8::from_slice(t, i).into();
                let v = _mm256_mul_ps(xv, cv);
                let (o0, o1) = o.split_at_mut(8);
                for (idx, o) in [(lo, o0), (hi, o1)] {
                    let d = _mm256_permutevar8x32_ps(v, idx);
                    let r = _mm256_add_ps(_mm256_or_ps(d, sign), k);
                    f32x8::simd_from(t, _mm256_mul_ps(sv, r)).store_slice(o);
                }
            })
        }
    }
);

fearless_simd::kernel!(
    /// The 64-QAM path of AVX2: eight components per step in the output layout (three
    /// `vpermps` of `v` and the per-lane sequence of the module documentation).
    pub(crate) fn qam64_avx2(t: Avx2, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (_mm256_set1_ps(s), _mm256_set1_ps(c));
        let ld = |r: &[f32; 8]| -> __m256 { f32x8::from_slice(t, r).into() };
        let lanes = |[m1, k1, m2, k2]: &[[f32; 8]; 4]| (ld(m1), ld(k1), ld(m2), ld(k2));
        let [c0, c1, c2] = &LANES64_AVX2;
        let consts = [lanes(c0), lanes(c1), lanes(c2)];
        let idx = [
            _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2),
            _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5),
            _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7),
        ];
        macro_rules! run {
            ($unit:tt) => {
                steps!(x, out, 8, 24, 4, |i, o| {
                    let xv: __m256 = f32x8::from_slice(t, i).into();
                    let v = _mm256_mul_ps(xv, cv);
                    let (o0, rest) = o.split_at_mut(8);
                    let (o1, o2) = rest.split_at_mut(8);
                    for ((o, idx), (m1, k1, m2, k2)) in
                        [o0, o1, o2].into_iter().zip(idx).zip(consts)
                    {
                        let d = _mm256_permutevar8x32_ps(v, idx);
                        let y = _mm256_add_ps(_mm256_or_ps(d, m1), k1);
                        let r = _mm256_add_ps(_mm256_or_ps(y, m2), k2);
                        f32x8::simd_from(t, scaled!($unit, _mm256_mul_ps, sv, r)).store_slice(o);
                    }
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

fearless_simd::kernel!(
    /// The 16-QAM path of AVX-512: sixteen components per step, the two soft bits per
    /// component lane, interleaved by two `vpermt2ps`.
    pub(crate) fn qam16_avx512(t: Avx512, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv, two) = (_mm512_set1_ps(s), _mm512_set1_ps(c), _mm512_set1_ps(2.0));
        let abs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fff_ffff));
        let lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        let hi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        macro_rules! run {
            ($unit:tt) => {
                steps!(x, out, 16, 32, 4, |i, o| {
                    let xv: __m512 = f32x16::from_slice(t, i).into();
                    let v = _mm512_mul_ps(xv, cv);
                    let b0 = scaled!($unit, _mm512_mul_ps, sv, v);
                    let b1 = scaled!(
                        $unit,
                        _mm512_mul_ps,
                        sv,
                        _mm512_sub_ps(two, _mm512_and_ps(v, abs))
                    );
                    let (o0, o1) = o.split_at_mut(16);
                    f32x16::simd_from(t, _mm512_permutex2var_ps(b0, lo, b1)).store_slice(o0);
                    f32x16::simd_from(t, _mm512_permutex2var_ps(b0, hi, b1)).store_slice(o1);
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

/// The `vpermt2ps` indices of the 64-QAM interleave at AVX-512 for the output vector `q`:
/// the first selects the first (`a`, 0 to 15) and second (`b`, 16 to 31) soft bits of the
/// components, the second keeps those lanes (0 to 15) and takes the third (`c`, 16 to 31).
#[allow(
    clippy::indexing_slicing,
    reason = "const evaluation only: an index out of range fails the build, never at run time"
)]
const fn interleave64(q: usize) -> [[i32; 16]; 2] {
    let (mut ab, mut abc) = ([0i32; 16], [0i32; 16]);
    let mut l = 0;
    while l < 16 {
        let j = 16 * q + l;
        let comp = (j / 3) as i32;
        match j % 3 {
            0 => {
                ab[l] = comp;
                abc[l] = l as i32;
            }
            1 => {
                ab[l] = 16 + comp;
                abc[l] = l as i32;
            }
            _ => abc[l] = 16 + comp,
        }
        l += 1;
    }
    [ab, abc]
}

/// The indices of [`interleave64`] for the three output vectors.
static INTERLEAVE64: [[[i32; 16]; 2]; 3] = [interleave64(0), interleave64(1), interleave64(2)];

fearless_simd::kernel!(
    /// The 64-QAM path of AVX-512: sixteen components per step, the three soft bits per
    /// component lane, interleaved by two `vpermt2ps` per output vector.
    pub(crate) fn qam64_avx512(t: Avx512, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv, two, four) = (
            _mm512_set1_ps(s),
            _mm512_set1_ps(c),
            _mm512_set1_ps(2.0),
            _mm512_set1_ps(4.0),
        );
        let abs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fff_ffff));
        let ld = |r: &[i32; 16]| -> __m512i { i32x16::from_slice(t, r).into() };
        let [[a0, b0], [a1, b1], [a2, b2]] = &INTERLEAVE64;
        let idx = [(ld(a0), ld(b0)), (ld(a1), ld(b1)), (ld(a2), ld(b2))];
        macro_rules! run {
            ($unit:tt) => {
                steps!(x, out, 16, 48, 4, |i, o| {
                    let xv: __m512 = f32x16::from_slice(t, i).into();
                    let v = _mm512_mul_ps(xv, cv);
                    let u = _mm512_sub_ps(four, _mm512_and_ps(v, abs));
                    let b0 = scaled!($unit, _mm512_mul_ps, sv, v);
                    let b1 = scaled!($unit, _mm512_mul_ps, sv, u);
                    let b2 = scaled!(
                        $unit,
                        _mm512_mul_ps,
                        sv,
                        _mm512_sub_ps(two, _mm512_and_ps(u, abs))
                    );
                    let (o0, rest) = o.split_at_mut(16);
                    let (o1, o2) = rest.split_at_mut(16);
                    for (o, (ab, abc)) in [o0, o1, o2].into_iter().zip(idx) {
                        let w = _mm512_permutex2var_ps(_mm512_permutex2var_ps(b0, ab, b1), abc, b2);
                        f32x16::simd_from(t, w).store_slice(o);
                    }
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

/// The generic instance of `$b` bits per axis on a level of `$w` lanes (M44.2 §2): `v`
/// copied into the output layout of [`crate::generic::qam::spread`] (a constant shuffle of one
/// vector, which the compiler turns into `pshufd`, `shufps`, `vpermps` or the cheapest shuffle of
/// the level), then the `$b - 1` steps of the recursion on every output vector with the per-lane
/// constants of [`crate::generic::qam::ladder`], then the products with the scale; the loop in
/// blocks of `$u` steps (8 for 4-QAM at AVX2: with 4 the build with run-time detection ran 0.72
/// instructions per symbol against 0.66 of the AVX2 build, the loop overhead of short steps, D1525;
/// 4 elsewhere).
macro_rules! generic {
    ($name:ident, $token:ident, $b:literal, $w:literal, $u:literal, $fv:ident, $raw:ty, $set1:ident, $mul:ident, $or:ident, $add:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
                const B: usize = $b;
                const IDX: [[usize; $w]; B] = crate::generic::qam::spread::<$w, B>();
                const LADDER: [[[[f32; $w]; 2]; 4]; B] = crate::generic::qam::ladder::<$w, B>();
                let (sv, cv) = ($set1(s), $set1(c));
                let ld = |r: &[f32; $w]| -> $raw { $fv::from_slice(t, r).into() };
                let consts: [[($raw, $raw); 4]; B] =
                    LADDER.map(|q| q.map(|[m, k]| (ld(&m), ld(&k))));
                macro_rules! run {
                    ($unit:tt) => {
                        steps!(x, out, $w, { $w * B }, $u, |i, o| {
                            let xv: $raw = $fv::from_slice(t, i).into();
                            let v: [f32; $w] = $fv::simd_from(t, $mul(xv, cv)).into();
                            let (os, _) = o.as_chunks_mut::<$w>();
                            for ((o, idx), cq) in os.iter_mut().zip(&IDX).zip(&consts) {
                                let d = idx.map(|j| v.get(j).copied().unwrap_or(0.0));
                                let mut y: $raw = $fv::simd_from(t, d).into();
                                for &(m, k) in cq.iter().take(B - 1) {
                                    y = $add($or(y, m), k);
                                }
                                $fv::simd_from(t, scaled!($unit, $mul, sv, y)).store_slice(o);
                            }
                        })
                    };
                }
                if s == 1.0 { run!(true) } else { run!(false) }
            }
        );
    };
}
/// The generic instance of `$b` bits per axis (4 or 5) in the component layout (M44.2 §2):
/// the recursion per component lane (`t_0 = x c`, `t_i = 2^(B - i) - |t_(i - 1)|`, the
/// absolute value as a mask of the sign bit), the products with the scale, then per component
/// its first four soft bits as one 4-lane store (a transpose of the first four streams, which
/// the compiler builds from the constant lane picks) and the fifth, if any, alone.
macro_rules! component {
    ($name:ident, $token:ident, $b:literal, $w:literal, $fv:ident, $raw:ty, $set1:ident, $mul:ident, $and:ident, $sub:ident, $abs:expr) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
                const B: usize = $b;
                let (sv, cv) = ($set1(s), $set1(c));
                let abs: $raw = $abs;
                let knees: [$raw; 4] =
                    core::array::from_fn(|i| $set1((1u32 << B.saturating_sub(i + 1)) as f32));
                macro_rules! run {
                    ($unit:tt) => {
                        steps!(x, out, $w, { $w * B }, 4, |i, o| {
                            let xv: $raw = $fv::from_slice(t, i).into();
                            let mut v = $mul(xv, cv);
                            let mut r = [v; B];
                            for (r, &k) in r.iter_mut().skip(1).zip(&knees) {
                                v = $sub(k, $and(v, abs));
                                *r = v;
                            }
                            let r: [[f32; $w]; B] =
                                r.map(|v| $fv::simd_from(t, scaled!($unit, $mul, sv, v)).into());
                            let pick = |i: usize, j: usize| {
                                r.get(i).and_then(|v| v.get(j)).copied().unwrap_or(0.0)
                            };
                            let (os, _) = o.as_chunks_mut::<B>();
                            for (j, o) in os.iter_mut().enumerate() {
                                let (head, tail) = o.split_at_mut(4);
                                let d: [f32; 4] = core::array::from_fn(|i| pick(i, j));
                                f32x4::simd_from(t, d).store_slice(head);
                                for (k, o) in tail.iter_mut().enumerate() {
                                    *o = pick(4 + k, j);
                                }
                            }
                        })
                    };
                }
                if s == 1.0 { run!(true) } else { run!(false) }
            }
        );
    };
}
component!(
    c4_sse4_2,
    Sse4_2,
    4,
    4,
    f32x4,
    __m128,
    _mm_set1_ps,
    _mm_mul_ps,
    _mm_and_ps,
    _mm_sub_ps,
    _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff))
);

/// The 1024-QAM path of SSE2 and SSE4.2 (the same code; at SSE4.2 since the closing round
/// of O5, D3371, before that the compiler's loop of the recursion (`recursion`, removed)): the recursion per
/// component lane (`t_0 = x c`, `t_i = 2^(5 - i) - |t_(i - 1)|`, the absolute value as a
/// mask of the sign bit), the first four soft bits of the four components transposed
/// (`unpcklps`, `unpckhps`, `movlhps`, `movhlps`: eight shuffles) and stored at `o[5 j]`, and
/// the fifth stream stored whole at `o[4]`, `o[8]`, `o[12]` and `o[16]`, before the
/// transposed vectors that overwrite its other lanes: lane `j` of the fifth stream lands on
/// `o[5 j + 4]` without a shuffle. The scalar's loop builds the output by shuffles alone (16
/// per four components, all on port 5 of `skylake`).
macro_rules! qam1024_sse {
    ($name:ident, $token:ident) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: $token, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
                let (sv, cv) = (_mm_set1_ps(s), _mm_set1_ps(c));
                let abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
                let knees = [
                    _mm_set1_ps(16.0),
                    _mm_set1_ps(8.0),
                    _mm_set1_ps(4.0),
                    _mm_set1_ps(2.0),
                ];
                let put = |o: &mut [f32; 20], at: usize, v: __m128| {
                    if let Some(d) = o.get_mut(at..at + 4) {
                        f32x4::simd_from(t, v).store_slice(d);
                    }
                };
                macro_rules! run {
                    ($unit:tt) => {
                        steps!(x, out, 4, 20, 4, |i, o| {
                            let xv: __m128 = f32x4::from_slice(t, i).into();
                            let mut v = _mm_mul_ps(xv, cv);
                            let mut r = [v; 5];
                            for (r, &k) in r.iter_mut().skip(1).zip(&knees) {
                                v = _mm_sub_ps(k, _mm_and_ps(v, abs));
                                *r = v;
                            }
                            let [r0, r1, r2, r3, r4] = r.map(|v| scaled!($unit, _mm_mul_ps, sv, v));
                            let (l01, h01) = (_mm_unpacklo_ps(r0, r1), _mm_unpackhi_ps(r0, r1));
                            let (l23, h23) = (_mm_unpacklo_ps(r2, r3), _mm_unpackhi_ps(r2, r3));
                            for at in [4, 8, 12, 16] {
                                put(o, at, r4);
                            }
                            put(o, 0, _mm_movelh_ps(l01, l23));
                            put(o, 5, _mm_movehl_ps(l23, l01));
                            put(o, 10, _mm_movelh_ps(h01, h23));
                            put(o, 15, _mm_movehl_ps(h23, h01));
                        })
                    };
                }
                if s == 1.0 { run!(true) } else { run!(false) }
            }
        );
    };
}
qam1024_sse!(qam1024_sse2, Sse2);
qam1024_sse!(qam1024_sse4_2, Sse4_2);

/// The transpose of four 8-lane vectors per 128-bit lane: `vshufps` (`0x44` and `0xee` pair
/// the halves, `0x88` and `0xdd` the lanes; the compiler gives `0x44` and `0xee` as
/// `vunpcklpd` and `vunpckhpd`). Each result goes to memory by its 128-bit halves (four-lane
/// stores, which the compiler pairs into 8-lane stores where they are adjacent). Until O9 an
/// empty `asm!` block kept the stages apart: with the results combined in registers (the
/// `vperm2f128` of 256-QAM) or the fifth stream of 1024-QAM visible, LLVM merges the chain
/// of constant shuffles into one shuffle of the original vectors, which it then builds from
/// `vpermps` and `vblendps` (16 shuffles per step instead of 12 at 256-QAM; round O5, D3371;
/// D3647).
/// Lane `l` of 128-bit lane `h` of result `k` is lane `k` of 128-bit lane `h` of input `l`.
macro_rules! transpose8 {
    ($a:expr, $b:expr, $c:expr, $d:expr) => {{
        let s0 = _mm256_shuffle_ps::<0x44>($a, $b);
        let s1 = _mm256_shuffle_ps::<0xee>($a, $b);
        let s2 = _mm256_shuffle_ps::<0x44>($c, $d);
        let s3 = _mm256_shuffle_ps::<0xee>($c, $d);
        [
            _mm256_shuffle_ps::<0x88>(s0, s2),
            _mm256_shuffle_ps::<0xdd>(s0, s2),
            _mm256_shuffle_ps::<0x88>(s1, s3),
            _mm256_shuffle_ps::<0xdd>(s1, s3),
        ]
    }};
}

fearless_simd::kernel!(
    /// 256-QAM at AVX2 (round O5, D3371; before it the compiler's loop of
    /// the recursion (`recursion`, removed), which tied with the scalar): eight components per step, the
    /// recursion per component lane, the four streams transposed per 128-bit lane by
    /// `transpose8!` (eight `vshufps`), which leaves components `j` and `j + 4` in result
    /// `j`, whose 128-bit halves are stored as four lanes each, which the compiler pairs by
    /// `vinsertf128` and `vperm2f128` into four 8-lane stores (components `2 m` and
    /// `2 m + 1`). The compiler's loop took 16 shuffles and 4 blends per step.
    pub(crate) fn qam256_avx2(t: Avx2, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (_mm256_set1_ps(s), _mm256_set1_ps(c));
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let knees = [
            _mm256_set1_ps(8.0),
            _mm256_set1_ps(4.0),
            _mm256_set1_ps(2.0),
        ];
        macro_rules! run {
            ($unit:tt) => {
                steps!(x, out, 8, 32, 4, |i, o| {
                    let xv: __m256 = f32x8::from_slice(t, i).into();
                    let mut v = _mm256_mul_ps(xv, cv);
                    let mut r = [v; 4];
                    for (r, &k) in r.iter_mut().skip(1).zip(&knees) {
                        v = _mm256_sub_ps(k, _mm256_and_ps(v, abs));
                        *r = v;
                    }
                    let [r0, r1, r2, r3] = r.map(|v| scaled!($unit, _mm256_mul_ps, sv, v));
                    let (os, _) = o.as_chunks_mut::<4>();
                    for (j, w) in transpose8!(r0, r1, r2, r3).into_iter().enumerate() {
                        if let Some(d) = os.get_mut(j) {
                            f32x4::simd_from(t, _mm256_castps256_ps128(w)).store_array(d);
                        }
                        if let Some(d) = os.get_mut(j + 4) {
                            f32x4::simd_from(t, _mm256_extractf128_ps::<1>(w)).store_array(d);
                        }
                    }
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

fearless_simd::kernel!(
    /// 1024-QAM at AVX2 (round O5, D3371; before it the compiler's loop of
    /// the recursion (`recursion`, removed)): the SSE2 path of `qam1024_sse!` on eight components per
    /// step. The first four streams are transposed per 128-bit lane by `transpose8!`
    /// (result `j` holds the four soft bits of component `j` in its lower and of component
    /// `j + 4` in its upper 128 bits), stored as 4-lane vectors at `o[5 j]` and
    /// `o[5 (j + 4)]` (the upper halves by `vextractf128` to memory); the fifth stream is
    /// stored first, its lower half at `o[4]`, `o[8]`, `o[12]`, `o[16]` and its upper half
    /// at `o[24]`, `o[28]`, `o[32]`, `o[36]`, so that lane `j` lands on `o[5 j + 4]` and
    /// the transposed vectors overwrite the rest. Sixteen 4-lane stores and nine shuffles per
    /// step; the compiler's loop built five 8-lane vectors from 26 shuffles and blends.
    pub(crate) fn qam1024_avx2(t: Avx2, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (_mm256_set1_ps(s), _mm256_set1_ps(c));
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let knees = [
            _mm256_set1_ps(16.0),
            _mm256_set1_ps(8.0),
            _mm256_set1_ps(4.0),
            _mm256_set1_ps(2.0),
        ];
        let put = |o: &mut [f32; 40], at: usize, v: __m128| {
            if let Some(d) = o.get_mut(at..at + 4) {
                f32x4::simd_from(t, v).store_slice(d);
            }
        };
        macro_rules! run {
            ($unit:tt) => {
                steps!(x, out, 8, 40, 4, |i, o| {
                    let xv: __m256 = f32x8::from_slice(t, i).into();
                    let mut v = _mm256_mul_ps(xv, cv);
                    let mut r = [v; 5];
                    for (r, &k) in r.iter_mut().skip(1).zip(&knees) {
                        v = _mm256_sub_ps(k, _mm256_and_ps(v, abs));
                        *r = v;
                    }
                    let [r0, r1, r2, r3, r4] = r.map(|v| scaled!($unit, _mm256_mul_ps, sv, v));
                    let (f0, f1) = (_mm256_castps256_ps128(r4), _mm256_extractf128_ps::<1>(r4));
                    for at in [4, 8, 12, 16] {
                        put(o, at, f0);
                    }
                    for at in [24, 28, 32, 36] {
                        put(o, at, f1);
                    }
                    for (j, w) in transpose8!(r0, r1, r2, r3).into_iter().enumerate() {
                        put(o, 5 * j, _mm256_castps256_ps128(w));
                        put(o, 5 * j + 20, _mm256_extractf128_ps::<1>(w));
                    }
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

/// The `vpermt2ps` indices of 256-QAM at AVX-512 for the output vector `q` (0 or 1) of
/// eight components: the sources are `[t_0 | t_1]` (0 to 15) and `[t_2 | t_3]` (16 to 31),
/// each half the eight components of one stream; lane `l` takes soft bit `l % 4` of
/// component `4 q + l / 4`.
#[allow(
    clippy::indexing_slicing,
    reason = "const evaluation only: an index out of range fails the build, never at run time"
)]
const fn interleave256(q: usize) -> [i32; 16] {
    let mut idx = [0i32; 16];
    let mut l = 0;
    while l < 16 {
        idx[l] = (8 * (l % 4) + 4 * q + l / 4) as i32;
        l += 1;
    }
    idx
}

/// The indices of [`interleave256`] for the two output vectors.
static INTERLEAVE256: [[i32; 16]; 2] = [interleave256(0), interleave256(1)];

fearless_simd::kernel!(
    /// 256-QAM at AVX-512 (round O5, D3371; before it the compiler's loop of
    /// the recursion (`recursion`, removed), which tied with the scalar): the form the compiler finds for
    /// the scalar, `v` and `t_1` in 8-lane vectors packed into `[v | t_1]` by
    /// `vinsertf64x4`, `[t_2 | t_3]` by two steps of the recursion on the packed vector
    /// (knees 8 and 4 in the lower, 4 and 2 in the upper half), two `vpermt2ps` into the
    /// output order; but two blocks of eight components per step, written as independent
    /// chains, which `sapphirerapids` and `znver4` overlap (one block per iteration waits
    /// on the latency of its chain).
    pub(crate) fn qam256_avx512(t: Avx512, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (_mm512_set1_ps(s), _mm256_set1_ps(c));
        let abs8 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let abs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fff_ffff));
        let eight = _mm256_set1_ps(8.0);
        let k2 = _mm512_insertf32x8::<1>(_mm512_set1_ps(8.0), _mm256_set1_ps(4.0));
        let k3 = _mm512_insertf32x8::<1>(_mm512_set1_ps(4.0), _mm256_set1_ps(2.0));
        let ld = |r: &[i32; 16]| -> __m512i { i32x16::from_slice(t, r).into() };
        let [i0, i1] = &INTERLEAVE256;
        let idx = [ld(i0), ld(i1)];
        macro_rules! run {
            ($unit:tt) => {
                steps!(x, out, 16, 64, 2, |i, o| {
                    let (ih, _) = i.as_chunks::<8>();
                    let (oh, _) = o.as_chunks_mut::<32>();
                    let mut a = [_mm512_set1_ps(0.0); 2];
                    for (a, i) in a.iter_mut().zip(ih) {
                        let xv: __m256 = f32x8::from_slice(t, i).into();
                        let v = _mm256_mul_ps(xv, cv);
                        let t1 = _mm256_sub_ps(eight, _mm256_and_ps(v, abs8));
                        *a = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(v), t1);
                    }
                    let b = a.map(|a| {
                        let u = _mm512_sub_ps(k2, _mm512_and_ps(a, abs));
                        _mm512_sub_ps(k3, _mm512_and_ps(u, abs))
                    });
                    for ((o, a), b) in oh.iter_mut().zip(a).zip(b) {
                        let (os, _) = o.as_chunks_mut::<16>();
                        for (o, &ix) in os.iter_mut().zip(&idx) {
                            let w = _mm512_permutex2var_ps(a, ix, b);
                            f32x16::simd_from(t, scaled!($unit, _mm512_mul_ps, sv, w))
                                .store_slice(o);
                        }
                    }
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

/// The `vpermt2ps` indices of 1024-QAM at AVX-512 for the output vector `q` (0 to 2) of
/// eight components (40 soft bits, the last vector half used) and the mask of its lanes of
/// the fifth soft bit: the sources are `[t_0 | t_1]` (0 to 15) and `[t_2 | t_3]` (16 to
/// 31); lane `l` takes soft bit `j % 5` of component `j / 5`, `j = 16 q + l`, the fifth
/// (`t_4`) from `t_3` (24 to 31) for `QAM1024_AVX512` to replace. The third entry is
/// the index of `t_4` (an 8-lane vector) per lane, for `vpermps`.
#[allow(
    clippy::indexing_slicing,
    reason = "const evaluation only: an index out of range fails the build, never at run time"
)]
const fn interleave1024(q: usize) -> ([i32; 16], u16, [i32; 16]) {
    let (mut idx, mut mask, mut fifth) = ([0i32; 16], 0u16, [0i32; 16]);
    let mut l = 0;
    while l < 16 {
        let j = 16 * q + l;
        let (comp, bit) = ((j / 5) % 8, j % 5);
        idx[l] = (8 * if bit < 4 { bit } else { 3 } + comp) as i32;
        if bit == 4 {
            mask |= 1 << l;
        }
        fifth[l] = comp as i32;
        l += 1;
    }
    (idx, mask, fifth)
}

/// The indices, masks and `t_4` indices of [`interleave1024`] for the three output vectors.
static QAM1024_AVX512: [([i32; 16], u16, [i32; 16]); 3] =
    [interleave1024(0), interleave1024(1), interleave1024(2)];

fearless_simd::kernel!(
    /// 1024-QAM at AVX-512 (round O5, D3371; before it the compiler's loop of
    /// the recursion (`recursion`, removed), which tied with the scalar): eight components per step, the
    /// five streams in 8-lane vectors, `[t_0 | t_1]` and `[t_2 | t_3]` packed by
    /// `vinsertf64x4`, one `vpermt2ps` per output vector (two 16-lane, one 8-lane) into the
    /// output order with `t_3` in the lanes of the fifth soft bit; in the first vector a
    /// masked step of the recursion (`2 - |t_3|`, on those lanes only) turns them into
    /// `t_4`, in the other two a masked `vpermps` of `t_4` replaces them. The compiler's
    /// loop took a second `vpermt2ps` per vector for `t_4`; the masked step moves one of
    /// them from the shuffle port of `sapphirerapids` to its two vector ports.
    pub(crate) fn qam1024_avx512(t: Avx512, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (_mm512_set1_ps(s), _mm256_set1_ps(c));
        let abs8 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let abs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fff_ffff));
        let knees = [
            _mm256_set1_ps(16.0),
            _mm256_set1_ps(8.0),
            _mm256_set1_ps(4.0),
            _mm256_set1_ps(2.0),
        ];
        let two = _mm512_set1_ps(2.0);
        let ld = |r: &[i32; 16]| -> __m512i { i32x16::from_slice(t, r).into() };
        let [(i0, m0, _), (i1, m1, f1), (i2, m2, f2)] = &QAM1024_AVX512;
        let (i0, i1, i2, f1, f2) = (ld(i0), ld(i1), ld(i2), ld(f1), ld(f2));
        let (m0, m1, m2): (__mmask16, __mmask16, __mmask16) = (*m0, *m1, *m2);
        macro_rules! run {
            ($unit:tt) => {
                steps!(x, out, 8, 40, 4, |i, o| {
                    let xv: __m256 = f32x8::from_slice(t, i).into();
                    let mut v = _mm256_mul_ps(xv, cv);
                    let mut r = [v; 5];
                    for (r, &k) in r.iter_mut().skip(1).zip(&knees) {
                        v = _mm256_sub_ps(k, _mm256_and_ps(v, abs8));
                        *r = v;
                    }
                    let [r0, r1, r2, r3, r4] = r;
                    let a = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(r0), r1);
                    let b = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(r2), r3);
                    let r4 = _mm512_castps256_ps512(r4);
                    let w0 = _mm512_permutex2var_ps(a, i0, b);
                    let w0 = _mm512_mask_sub_ps(w0, m0, two, _mm512_and_ps(w0, abs));
                    let w1 =
                        _mm512_mask_permutexvar_ps(_mm512_permutex2var_ps(a, i1, b), m1, f1, r4);
                    let w2 =
                        _mm512_mask_permutexvar_ps(_mm512_permutex2var_ps(a, i2, b), m2, f2, r4);
                    let w = [w0, w1, w2].map(|w| scaled!($unit, _mm512_mul_ps, sv, w));
                    let (o01, o2) = o.split_at_mut(32);
                    let (os, _) = o01.as_chunks_mut::<16>();
                    for (o, w) in os.iter_mut().zip(w) {
                        f32x16::simd_from(t, w).store_slice(o);
                    }
                    let [_, _, w2] = w;
                    f32x8::simd_from(t, _mm512_castps512_ps256(w2)).store_slice(o2);
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

generic!(
    g1_sse2,
    Sse2,
    1,
    4,
    4,
    f32x4,
    __m128,
    _mm_set1_ps,
    _mm_mul_ps,
    _mm_or_ps,
    _mm_add_ps
);
generic!(
    g4_sse2,
    Sse2,
    4,
    4,
    4,
    f32x4,
    __m128,
    _mm_set1_ps,
    _mm_mul_ps,
    _mm_or_ps,
    _mm_add_ps
);
generic!(
    g1_sse4_2,
    Sse4_2,
    1,
    4,
    4,
    f32x4,
    __m128,
    _mm_set1_ps,
    _mm_mul_ps,
    _mm_or_ps,
    _mm_add_ps
);
fearless_simd::kernel!(
    /// The 4-QAM path of AVX2 (O9, D3646): one soft bit per component, `s (x c)`, so the
    /// path is a load, one or two products and a store per vector of eight components.
    /// The loop runs blocks of sixteen vectors (with the eight of the generic instance,
    /// D1525, the four instructions per vector and the loop overhead held `alderlake` at
    /// the six micro-operations per cycle of its front end, the figure of the scalar's
    /// compiled loop); `znver3` stays at its one 256-bit store per cycle.
    pub(crate) fn qpsk_avx2(t: Avx2, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (_mm256_set1_ps(s), _mm256_set1_ps(c));
        macro_rules! run {
            ($unit:tt) => {
                steps!(x, out, 8, 8, 16, |i, o| {
                    let v = _mm256_mul_ps(f32x8::from_slice(t, i).into(), cv);
                    f32x8::simd_from(t, scaled!($unit, _mm256_mul_ps, sv, v)).store_slice(o);
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);
generic!(
    g1_avx512,
    Avx512,
    1,
    16,
    4,
    f32x16,
    __m512,
    _mm512_set1_ps,
    _mm512_mul_ps,
    _mm512_or_ps,
    _mm512_add_ps
);
