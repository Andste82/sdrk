//! `qam_soft_bits` `C32` (M44 §2, I44-1, M44.2 §2): the piecewise-linear max-log soft bits of
//! every square QAM (4 to 1024 points), bit-exact with the scalar on every level (a NaN soft bit
//! may have another sign, D296).
//!
//! **The instances of M44.2** (D1504): every order has a path per level, written once over the
//! bits per axis `B` (a literal of the macros below) or by hand, and chosen per order and level
//! by simulated cycles, against the scalar of the same order and, for 16-QAM and 64-QAM,
//! against the hand-written paths of M44 below:
//!
//! - 4-QAM (QPSK, `B` = 1) on x86 and wasm32 and 256-QAM at SSE2: the output layout of
//!   [`spread`] and [`ladder`] (the recursion `y = (y | m) + k` per output lane on `v` copied
//!   into the output order by a constant shuffle);
//! - 256-QAM at SSE4.2: the component layout with a transpose of the first four streams
//!   (`component!`);
//! - 4-QAM, 256-QAM and 1024-QAM on NEON, 1024-QAM at SSE2 and SSE4.2, 256-QAM and 1024-QAM on
//!   wasm32 (round O5b, D3365 to D3367, and at SSE4.2 the closing round of O5, D3371; until
//!   then these ran the scalar, D1538, or the compiler's loop of the recursion, D1504): the
//!   component layout with
//!   an interleave that the compiler's loop of the scalar does not find: `ld1` / `st1` of four
//!   registers (4-QAM on NEON), `st4` with `fabs` instead of `fabd` (256-QAM on NEON), a
//!   transpose of the first four streams stored as pairs and the fifth lane by lane (1024-QAM
//!   on NEON) or the fifth stored whole before the transposed vectors that overwrite its other
//!   lanes (1024-QAM at SSE2 and on wasm32), the transpose alone (256-QAM on wasm32);
//! - 256-QAM and 1024-QAM at AVX2 and AVX-512 (the closing round of O5, D3371; until then the
//!   plain loop of the recursion, which the compiler vectorized with the features the scalar
//!   has at these levels and which tied with it, D1504): at AVX2 the component layout with
//!   the first four streams transposed per 128-bit lane by `vshufps` and stored by their
//!   128-bit halves, which the compiler pairs by `vinsertf128` and `vperm2f128` (256-QAM), or
//!   the form of SSE2 on eight components (1024-QAM); at AVX-512 the streams packed in pairs into
//!   16-lane vectors and put into the output order by `vpermt2ps`, two blocks of eight
//!   components per step (256-QAM) or the fifth soft bit by a masked step and masked `vpermps`
//!   (1024-QAM);
//! - 64-QAM on NEON: the component layout and `st3` of the generic macro, the code of M44;
//! - 16-QAM on every level and 64-QAM on x86 and wasm32: the hand-written paths of M44, which
//!   simulated faster than the instances of `B` = 2 and 3 on at least one model (D1503).
//!
//! **The hand-written paths of M44** (D1414):
//!
//! The scalar forms, per component `x` (in memory order) with `v = x √E` and `a = |v|`, the soft
//! bits `s v`, `s (2 - a)` (16-QAM) or `s v`, `s (4 - a)`, `s (2 - |a - 4|)` (64-QAM), each
//! operation one rounded `f32` operation without FMA. The paths of the levels compute the same
//! operations on whole vectors and differ only in how the two or three soft bits of a component
//! reach their places in the output (D1414):
//!
//! - **Component layout, then interleave** (16-QAM at SSE2, SSE4.2, AVX-512, on NEON and wasm32,
//!   and at AVX2 for the scale 1; 64-QAM at AVX-512, on NEON and wasm32): the soft bits are
//!   computed per component lane and interleaved by shuffles (`unpcklps`/`unpckhps`; at AVX2 the
//!   in-lane unpacks put in order by `vinsertf128` and `vperm2f128`; `vpermt2ps` at AVX-512;
//!   `st2`/`st3` on NEON; `i32x4.shuffle` on wasm32).
//! - **Output layout** (64-QAM at SSE2, SSE4.2 and AVX2, 16-QAM at AVX2 for a scale other than
//!   1): `v` is shuffled into the output order first, one copy of each component per soft bit
//!   (`pshufd`/`shufps`, `vpermps`), and every lane then runs one uniform sequence with per-lane
//!   constants: `w = v | m1` (the sign bit for the second and third soft bits: `-a`),
//!   `y = w + k1` (`-0.0` for the first, which leaves `v` exactly as it is, also `-0.0` and NaN;
//!   4 for the others, 2 for the second of 16-QAM: `4 - a`, `2 - a`), and for 64-QAM
//!   `z = y | m2` (the sign bit for the third: `-|4 - a|`), `r = z + k2` (`-0.0`, `-0.0`, 2:
//!   `2 - |4 - a|`), then `r s`. `4 + (-a)` is `4 - a` and `|4 - a|` is `|a - 4|` exactly in
//!   IEEE arithmetic, so every soft bit has the bits of the scalar. Three shuffles per three
//!   output vectors instead of eight for the interleave of three streams, and the products with
//!   the scale on whole output vectors.
//!
//! Every path has a loop for the scale 1, which leaves out the products with the scale (`1 v` is
//! `v` exactly for every value but NaN), as the scalar has: the soft bits of `qam_demod` and of
//! the default `symbol_demap`. The loops run blocks of four steps, then single steps (on NEON and
//! wasm32 blocks of two steps only, of four for 16-QAM at NEON since O7, D3537); the paths take
//! whole vectors of components (a multiple of two, whole symbols) and the scalar does the rest.

use fearless_simd::Simd as SimdToken;
use sdrk_core::kernels::constellation::{Qam, QamSoftBits, check_soft_bits_len};
use sdrk_core::{C32, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::dispatch_fn;

/// The loop of a level path: `$body` with `$i: &[f32; $vin]` (components) and
/// `$o: &mut [f32; $vout]` (their soft bits) over the whole steps of both slices, in blocks of
/// `$u` steps (one iteration of the loop, unrolled by the compiler) and then single steps.
/// Evaluates to the number of components done. A macro, so that the body is compiled inside
/// the `#[target_feature]` function of the path.
#[cfg(target_arch = "x86_64")]
macro_rules! steps {
    ($x:expr, $out:expr, $vin:literal, $vout:expr, $u:literal, |$i:ident, $o:ident| $body:block) => {{
        let (x, out): (&[f32], &mut [f32]) = ($x, $out);
        let (xb, _) = x.as_chunks::<{ $u * $vin }>();
        let (ob, _) = out.as_chunks_mut::<{ $u * $vout }>();
        let blocks = xb.len().min(ob.len());
        for (i, o) in xb.iter().zip(ob) {
            let (i, _) = i.as_chunks::<$vin>();
            let (o, _) = o.as_chunks_mut::<$vout>();
            for ($i, $o) in i.iter().zip(o) $body
        }
        let xr = x.get(blocks * $u * $vin..).unwrap_or(&[]);
        let or = out.get_mut(blocks * $u * $vout..).unwrap_or(&mut []);
        let (xs, _) = xr.as_chunks::<$vin>();
        let (os, _) = or.as_chunks_mut::<$vout>();
        let single = xs.len().min(os.len());
        for ($i, $o) in xs.iter().zip(os) $body
        (blocks * $u + single) * $vin
    }};
}

/// The loop of [`steps!`] without the single steps: `$body` over the whole blocks of `$u`
/// steps only, the rest (fewer than `$u` steps) left to the scalar. On NEON and wasm32, whose
/// scalar is compiled for the same target and vectorized the same way, the second loop would
/// only add set-up work to every call (D1414). Evaluates to the number of components done.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! blocks {
    ($x:expr, $out:expr, $vin:literal, $vout:expr, $u:literal, |$i:ident, $o:ident| $body:block) => {{
        let (x, out): (&[f32], &mut [f32]) = ($x, $out);
        let (xb, _) = x.as_chunks::<{ $u * $vin }>();
        let (ob, _) = out.as_chunks_mut::<{ $u * $vout }>();
        let blocks = xb.len().min(ob.len());
        for (i, o) in xb.iter().zip(ob) {
            let (i, _) = i.as_chunks::<$vin>();
            let (o, _) = o.as_chunks_mut::<$vout>();
            for ($i, $o) in i.iter().zip(o) $body
        }
        blocks * $u * $vin
    }};
}

/// The per-lane constants of the output layout of 64-QAM for three output vectors of `W` soft
/// bits each (`W` components, see the module documentation): entry `q` holds `[m1, k1, m2, k2]`
/// of the output vector `q`, its soft bit `l` being the soft bit `j % 3` of the component `j / 3`
/// with `j = W q + l`.
#[cfg(target_arch = "x86_64")]
#[allow(
    clippy::indexing_slicing,
    reason = "const evaluation only: an index out of range fails the build, never at run time"
)]
const fn lanes64<const W: usize>() -> [[[f32; W]; 4]; 3] {
    let mut c = [[[0.0f32; W]; 4]; 3];
    let mut j = 0;
    while j < 3 * W {
        let (m1, k1, m2, k2) = match j % 3 {
            0 => (0.0, -0.0, 0.0, -0.0),
            1 => (-0.0, 4.0, 0.0, -0.0),
            _ => (-0.0, 4.0, -0.0, 2.0),
        };
        let (q, l) = (j / W, j % W);
        c[q][0][l] = m1;
        c[q][1][l] = k1;
        c[q][2][l] = m2;
        c[q][3][l] = k2;
        j += 1;
    }
    c
}

/// The output layout of `B` soft bits per component for vectors of `W` lanes: lane `l` of the
/// output vector `q` (`B` output vectors per `W` components) holds soft bit `j % B` of the
/// component `j / B`, `j = W q + l`; the entry is that component.
#[allow(
    dead_code,
    clippy::indexing_slicing,
    reason = "const evaluation only: an index out of range fails the build, never at run time; \
              not every target has a generic path in the output layout"
)]
const fn spread<const W: usize, const B: usize>() -> [[usize; W]; B] {
    let mut idx = [[0usize; W]; B];
    let mut j = 0;
    while j < W * B {
        idx[j / W][j % W] = j / B;
        j += 1;
    }
    idx
}

/// The per-lane constants of the output layout ([`spread`]): entry `[q][i - 1]` holds `[m, k]`
/// of the step `i` (1 to `B - 1`) of the recursion on the output vector `q`. A lane of the soft
/// bit `i` or a later one takes the step, `y = (y | m) + k` with `m` the sign bit and
/// `k = 2^(B - i)`: `y | m = -|y|`, so `y` becomes `2^(B - i) - |y|`. The other lanes keep their
/// value: `m = 0` and `k = -0.0`, and `y + (-0.0)` is `y` exactly (also `-0.0` and NaN).
#[allow(
    dead_code,
    clippy::indexing_slicing,
    reason = "const evaluation only: an index out of range fails the build, never at run time; \
              not every target has a generic path in the output layout"
)]
const fn ladder<const W: usize, const B: usize>() -> [[[[f32; W]; 2]; 4]; B] {
    let mut c = [[[[0.0f32; W]; 2]; 4]; B];
    let mut j = 0;
    while j < W * B {
        let bit = j % B;
        let mut i = 1;
        while i < B {
            let on = bit >= i;
            c[j / W][i - 1][0][j % W] = if on { -0.0 } else { 0.0 };
            c[j / W][i - 1][1][j % W] = if on { (1u32 << (B - i)) as f32 } else { -0.0 };
            i += 1;
        }
        j += 1;
    }
    c
}

/// The level path of the square QAM with `b` bits per axis for the current level, if there is
/// one: returns the number of leading components done.
#[inline(always)]
fn level_path<S: SimdToken>(
    simd: S,
    b: usize,
    x: &[f32],
    out: &mut [f32],
    s: f32,
    c: f32,
) -> usize {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return match b {
                1 => x86::g1_avx512(t, x, out, s, c),
                2 => x86::qam16_avx512(t, x, out, s, c),
                3 => x86::qam64_avx512(t, x, out, s, c),
                4 => x86::qam256_avx512(t, x, out, s, c),
                _ => x86::qam1024_avx512(t, x, out, s, c),
            };
        }
        if let Some(t) = level.as_avx2() {
            return match b {
                1 => x86::qpsk_avx2(t, x, out, s, c),
                2 => x86::qam16_avx2(t, x, out, s, c),
                3 => x86::qam64_avx2(t, x, out, s, c),
                4 => x86::qam256_avx2(t, x, out, s, c),
                _ => x86::qam1024_avx2(t, x, out, s, c),
            };
        }
        if let Some(t) = level.as_sse4_2() {
            return match b {
                1 => x86::g1_sse4_2(t, x, out, s, c),
                2 => x86::qam16_sse4_2(t, x, out, s, c),
                3 => x86::qam64_sse4_2(t, x, out, s, c),
                4 => x86::c4_sse4_2(t, x, out, s, c),
                _ => x86::qam1024_sse4_2(t, x, out, s, c),
            };
        }
        if let Some(t) = crate::level::sse2_only(level) {
            return match b {
                1 => x86::g1_sse2(t, x, out, s, c),
                2 => x86::qam16_sse2(t, x, out, s, c),
                3 => x86::qam64_sse2(t, x, out, s, c),
                4 => x86::g4_sse2(t, x, out, s, c),
                _ => x86::qam1024_sse2(t, x, out, s, c),
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return match b {
            1 => neon::qpsk(t, x, out, s, c),
            2 => neon::qam16(t, x, out, s, c),
            3 => neon::g3(t, x, out, s, c),
            4 => neon::qam256(t, x, out, s, c),
            _ => neon::qam1024(t, x, out, s, c),
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return match b {
            1 => wasm::g1(t, x, out, s, c),
            2 => wasm::qam16(t, x, out, s, c),
            3 => wasm::qam64(t, x, out, s, c),
            4 => wasm::qam256(t, x, out, s, c),
            _ => wasm::qam1024(t, x, out, s, c),
        };
    }
    let _ = (level, b, x, out, s, c);
    0
}

/// The level path of one order (`B` bits per axis), with the order a constant.
macro_rules! order_entry {
    ($inner:ident, $run:ident, $b:literal) => {
        #[inline(always)]
        fn $inner<S: SimdToken>(
            simd: S,
            x: &[f32],
            out: &mut [f32],
            s: f32,
            c: f32,
            done: &mut usize,
        ) {
            *done = level_path(simd, $b, x, out, s, c);
        }
        dispatch_fn!(fn $run(x: &[f32], out: &mut [f32], s: f32, c: f32, done: &mut usize) => $inner);
    };
}

// The entries, one function per order and level (see `dispatch_fn!`): an entry shared by the
// orders, with the order as an argument, cost the 64-QAM path at AVX2 0.26 instructions per
// symbol and 3 % of cycles on `alderlake` (D1525), so every order has its own as 16-QAM and
// 64-QAM had in M44.
order_entry!(soft_bits1, run1, 1);
order_entry!(soft_bits2, run2, 2);
order_entry!(soft_bits3, run3, 3);
order_entry!(soft_bits4, run4, 4);
order_entry!(soft_bits5, run5, 5);

impl QamSoftBits<C32> for Simd {
    fn qam_soft_bits(&self, qam: Qam, input: &[C32], output: &mut [f32], scale: f32) -> Result<()> {
        check_soft_bits_len(qam, input.len(), output.len())?;
        let x: &[f32] = bytemuck::cast_slice(input);
        let c = qam.sqrt_energy();
        let mut done = 0;
        match qam.bits_per_axis() {
            1 => run1(x, output, scale, c, &mut done),
            2 => run2(x, output, scale, c, &mut done),
            3 => run3(x, output, scale, c, &mut done),
            4 => run4(x, output, scale, c, &mut done),
            _ => run5(x, output, scale, c, &mut done),
        }
        // The rest (and everything on a level without a path): whole symbols.
        let n = done / 2;
        let bits = qam.bits_per_symbol();
        match (input.get(n..), output.get_mut(n * bits..)) {
            (Some(i), Some(o)) if !i.is_empty() => Scalar.qam_soft_bits(qam, i, o, scale),
            _ => Ok(()),
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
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
        _mm_set1_ps, _mm_shuffle_epi32, _mm_shuffle_ps, _mm_sub_ps, _mm_unpackhi_ps,
        _mm_unpacklo_ps, _mm256_add_ps, _mm256_and_ps, _mm256_castps256_ps128, _mm256_castsi256_ps,
        _mm256_extractf128_ps, _mm256_insertf128_ps, _mm256_mul_ps, _mm256_or_ps,
        _mm256_permute2f128_ps, _mm256_permutevar8x32_ps, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_setr_epi32, _mm256_setr_ps, _mm256_shuffle_ps, _mm256_sub_ps, _mm256_unpackhi_ps,
        _mm256_unpacklo_ps, _mm512_add_ps, _mm512_and_ps, _mm512_castps256_ps512,
        _mm512_castps512_ps256, _mm512_castsi512_ps, _mm512_insertf32x8,
        _mm512_mask_permutexvar_ps, _mm512_mask_sub_ps, _mm512_mul_ps, _mm512_or_ps,
        _mm512_permutex2var_ps, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setr_epi32,
        _mm512_sub_ps,
    };
    use fearless_simd::prelude::*;
    use fearless_simd::{f32x4, f32x8, f32x16, i32x16};

    use super::lanes64;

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
                pub(super) fn $name(
                    t: $token,
                    x: &[f32],
                    out: &mut [f32],
                    s: f32,
                    c: f32,
                ) -> usize {
                    let (sv, cv, two) = (_mm_set1_ps(s), _mm_set1_ps(c), _mm_set1_ps(2.0));
                    let abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
                    macro_rules! run {
                        ($unit:tt) => {
                            steps!(x, out, 4, 8, 4, |i, o| {
                                let xv: __m128 = f32x4::from_slice(t, i).into();
                                let v = _mm_mul_ps(xv, cv);
                                let b0 = scaled!($unit, _mm_mul_ps, sv, v);
                                let b1 = scaled!(
                                    $unit,
                                    _mm_mul_ps,
                                    sv,
                                    _mm_sub_ps(two, _mm_and_ps(v, abs))
                                );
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
                pub(super) fn $name(
                    t: $token,
                    x: &[f32],
                    out: &mut [f32],
                    s: f32,
                    c: f32,
                ) -> usize {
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
                                    _mm_shuffle_ps::<0xfe>(
                                        _mm_castsi128_ps(v),
                                        _mm_castsi128_ps(v),
                                    ),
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
                            f32x8::simd_from(t, scaled!($unit, _mm256_mul_ps, sv, r))
                                .store_slice(o);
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
            let hi =
                _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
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
                            let w =
                                _mm512_permutex2var_ps(_mm512_permutex2var_ps(b0, ab, b1), abc, b2);
                            f32x16::simd_from(t, w).store_slice(o);
                        }
                    })
                };
            }
            if s == 1.0 { run!(true) } else { run!(false) }
        }
    );

    /// The generic instance of `$b` bits per axis on a level of `$w` lanes (M44.2 §2): `v`
    /// copied into the output layout of [`super::spread`] (a constant shuffle of one vector,
    /// which the compiler turns into `pshufd`, `shufps`, `vpermps` or the cheapest shuffle of
    /// the level), then the `$b - 1` steps of the recursion on every output vector with the
    /// per-lane constants of [`super::ladder`], then the products with the scale; the loop in
    /// blocks of `$u` steps (8 for 4-QAM at AVX2: with 4 the build with run-time detection ran
    /// 0.72 instructions per symbol against 0.66 of the AVX2 build, the loop overhead of short
    /// steps, D1525; 4 elsewhere).
    macro_rules! generic {
        ($name:ident, $token:ident, $b:literal, $w:literal, $u:literal, $fv:ident, $raw:ty, $set1:ident, $mul:ident, $or:ident, $add:ident) => {
            fearless_simd::kernel!(
                pub(crate) fn $name(
                    t: $token,
                    x: &[f32],
                    out: &mut [f32],
                    s: f32,
                    c: f32,
                ) -> usize {
                    const B: usize = $b;
                    const IDX: [[usize; $w]; B] = super::spread::<$w, B>();
                    const LADDER: [[[[f32; $w]; 2]; 4]; B] = super::ladder::<$w, B>();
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
                pub(crate) fn $name(
                    t: $token,
                    x: &[f32],
                    out: &mut [f32],
                    s: f32,
                    c: f32,
                ) -> usize {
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
                                let r: [[f32; $w]; B] = r
                                    .map(|v| $fv::simd_from(t, scaled!($unit, $mul, sv, v)).into());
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
                pub(crate) fn $name(
                    t: $token,
                    x: &[f32],
                    out: &mut [f32],
                    s: f32,
                    c: f32,
                ) -> usize {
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
                                let [r0, r1, r2, r3, r4] =
                                    r.map(|v| scaled!($unit, _mm_mul_ps, sv, v));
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
        pub(crate) fn qam256_avx512(
            t: Avx512,
            x: &[f32],
            out: &mut [f32],
            s: f32,
            c: f32,
        ) -> usize {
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
        pub(crate) fn qam1024_avx512(
            t: Avx512,
            x: &[f32],
            out: &mut [f32],
            s: f32,
            c: f32,
        ) -> usize {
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
                        let w1 = _mm512_mask_permutexvar_ps(
                            _mm512_permutex2var_ps(a, i1, b),
                            m1,
                            f1,
                            r4,
                        );
                        let w2 = _mm512_mask_permutexvar_ps(
                            _mm512_permutex2var_ps(a, i2, b),
                            m2,
                            f2,
                            r4,
                        );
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
}

#[cfg(target_arch = "aarch64")]
mod neon {
    //! The soft bits per component lane, interleaved by `st2` (16-QAM), `st3` (64-QAM), `st4`
    //! (256-QAM) and transposed pairs (1024-QAM); 4-QAM is a product per component. A loop for
    //! the scale 1 without the products, as on x86.
    #![allow(
        clippy::large_stack_frames,
        reason = "the lint counts the slices of the unrolled bodies before optimization; the loops \
                  keep them in registers"
    )]
    #![allow(unsafe_code)]

    use core::arch::aarch64::{
        float32x2_t, float32x4_t, float32x4x2_t, float32x4x3_t, float32x4x4_t, uint32x4_t,
        vabsq_f32, vandq_u32, vdupq_n_f32, vdupq_n_u32, vget_high_f32, vget_low_f32, vld1q_f32_x4,
        vmulq_f32, vreinterpretq_f32_u32, vreinterpretq_u32_f32, vst1_f32, vst1q_f32_x4,
        vst1q_lane_f32, vst2q_f32, vst3q_f32, vst4q_f32, vsubq_f32, vtrn1q_f32, vtrn2q_f32,
    };
    use core::arch::asm;
    use fearless_simd::f32x4;
    use fearless_simd::prelude::*;

    /// `$v` times the scale `$sv`, or `$v` itself in the loop of the scale 1.
    macro_rules! scaled {
        (true, $sv:expr, $v:expr) => {
            $v
        };
        (false, $sv:expr, $v:expr) => {
            vmulq_f32($sv, $v)
        };
    }

    /// Stores the two soft bits of four components interleaved into `o`.
    #[inline(always)]
    fn store2(o: &mut [f32; 8], a: float32x4_t, b: float32x4_t) {
        // SAFETY: `vst2q_f32` writes 8 consecutive `f32` with no alignment requirement beyond
        // that of `f32`, and `o` holds exactly 8 and is borrowed exclusively.
        unsafe { vst2q_f32(o.as_mut_ptr(), float32x4x2_t(a, b)) }
    }

    /// Stores the three soft bits of four components interleaved into `o`.
    #[inline(always)]
    fn store3(o: &mut [f32; 12], a: float32x4_t, b: float32x4_t, c: float32x4_t) {
        // SAFETY: `vst3q_f32` writes 12 consecutive `f32` with no alignment requirement beyond
        // that of `f32`, and `o` holds exactly 12 and is borrowed exclusively.
        unsafe { vst3q_f32(o.as_mut_ptr(), float32x4x3_t(a, b, c)) }
    }

    fearless_simd::kernel!(
        pub(crate) fn qam16(t: Neon, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
            let (sv, cv, two) = (vdupq_n_f32(s), vdupq_n_f32(c), vdupq_n_f32(2.0));
            macro_rules! run {
                ($unit:tt) => {
                    // Four steps per iteration (O7, D3537): with two, the loop was the
                    // scalar's own vectorised loop, as fast on both models.
                    blocks!(x, out, 4, 8, 4, |i, o| {
                        let xv: float32x4_t = f32x4::from_slice(t, i).into();
                        let v = vmulq_f32(xv, cv);
                        let b0 = scaled!($unit, sv, v);
                        let b1 = scaled!($unit, sv, vsubq_f32(two, vabsq_f32(v)));
                        store2(o, b0, b1);
                    })
                };
            }
            if s == 1.0 { run!(true) } else { run!(false) }
        }
    );

    /// Stores the `B` soft-bit vectors `r` of four components interleaved into `o` (`4 B`
    /// values): `st2` or `st3` (the generic instance runs for 64-QAM only; 4-QAM, 256-QAM and
    /// 1024-QAM have paths of their own below).
    macro_rules! store {
        (2, $t:expr, $o:expr, $r:expr) => {{
            let [a, b] = $r;
            store2($o, a, b);
        }};
        (3, $t:expr, $o:expr, $r:expr) => {{
            let [a, b, c] = $r;
            store3($o, a, b, c);
        }};
    }

    /// The generic instance of `$b` bits per axis (M44.2 §2): the recursion per component lane
    /// (`t_0 = x c`, `t_i = 2^(B - i) - |t_(i - 1)|`), the products with the scale, and the
    /// interleaved store of [`store!`].
    macro_rules! generic {
        ($name:ident, $b:tt) => {
            fearless_simd::kernel!(
                pub(super) fn $name(t: Neon, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
                    const B: usize = $b;
                    let (sv, cv) = (vdupq_n_f32(s), vdupq_n_f32(c));
                    let knees: [float32x4_t; 4] = core::array::from_fn(|i| {
                        vdupq_n_f32((1u32 << B.saturating_sub(i + 1)) as f32)
                    });
                    macro_rules! run {
                        ($unit:tt) => {
                            blocks!(x, out, 4, { 4 * B }, 2, |i, o| {
                                let xv: float32x4_t = f32x4::from_slice(t, i).into();
                                let mut v = vmulq_f32(xv, cv);
                                let mut r = [v; B];
                                for (r, &k) in r.iter_mut().skip(1).zip(&knees) {
                                    v = vsubq_f32(k, vabsq_f32(v));
                                    *r = v;
                                }
                                let r = r.map(|v| scaled!($unit, sv, v));
                                store!($b, t, o, r);
                            })
                        };
                    }
                    if s == 1.0 { run!(true) } else { run!(false) }
                }
            );
        };
    }
    generic!(g3, 3);

    /// One step of the recursion, `k - |v|`.
    macro_rules! step {
        ($k:expr, $v:expr) => {
            vsubq_f32($k, vabsq_f32($v))
        };
    }

    /// `v`, unchanged, as a value the compiler cannot look into (an empty `asm!` block in the
    /// vector register, no instruction), for 1024-QAM: a step's output passes through here
    /// before its absolute value is taken, so that it stays `fsub` and `fabs` (see
    /// [`step_and!`] for the fold it prevents). The block stays for 1024-QAM (open item IDOC-1,
    /// D3647): with [`step_and!`] in its place the loop took 4.51 against 4.39 cycles per eight
    /// symbols on `cortex-a76` in `llvm-mca` (CI run 49164156615: 9.03 against 8.78 cycles per
    /// symbol, +2.8 %; `cortex-a72` the same), and the `bic` with the sign bit, the mask for
    /// the first step too and the folded `fabd` for the last step were no better (`fabd` costs
    /// `cortex-a72` 5.5 %). 256-QAM takes [`step_and!`] at no cost.
    #[inline(always)]
    fn kept(v: float32x4_t) -> float32x4_t {
        let mut r = v;
        // SAFETY: an empty block: no instruction, no memory, stack or flags.
        unsafe {
            asm!(
                "/* {r:v} */",
                r = inout(vreg) r,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        r
    }

    /// A step of the recursion, `k - |v|`, whose absolute value is the `and` of the bits of `v`
    /// with `abs`, the mask `0x7fff_ffff` of [`abs_mask`]. LLVM folds `|k - a|` into `fabd`,
    /// which takes two cycles of a vector pipe on `cortex-a72` (`fabs` one): where the
    /// recursion needs both `k - a` (a soft bit) and its absolute value (the next step), the
    /// folded form is an `fsub` and an `fabd` per step instead of an `fsub` and an `fabs`. With
    /// a mask the compiler does not see as the sign mask, the absolute value is an `and` (one
    /// cycle, as `fabs`) that it cannot fold. The same bits as `fabs`, which clears the sign
    /// bit only. (Until O9 the step's output of 256-QAM passed through the empty `asm!` block of
    /// [`kept`], as that of 1024-QAM still does; D3647.)
    macro_rules! step_and {
        ($k:expr, $v:expr, $abs:expr) => {
            vsubq_f32(
                $k,
                vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32($v), $abs)),
            )
        };
    }

    /// The mask `0x7fff_ffff` of every lane for [`step_and!`], made once per call through
    /// [`core::hint::black_box`] (outside the loops), so that the compiler does not turn the
    /// `and` with it into `fabs`.
    #[target_feature(enable = "neon")]
    #[inline]
    fn abs_mask() -> uint32x4_t {
        core::hint::black_box(vdupq_n_u32(0x7fff_ffff))
    }

    fearless_simd::kernel!(
        /// 4-QAM: the soft bits are `s x c`, one product per component (none for the scale 1
        /// but the one with `c`); 16 components per step, loaded and stored by one `ld1` and
        /// one `st1` of four registers each (the compiler's loop of the scalar takes two
        /// pairs of registers per step and a product by an element of a register).
        pub(crate) fn qpsk(t: Neon, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
            let _ = t;
            let (sv, cv) = (vdupq_n_f32(s), vdupq_n_f32(c));
            macro_rules! run {
                ($unit:tt) => {
                    blocks!(x, out, 16, 16, 1, |i, o| {
                        // SAFETY: `i` holds the 16 values that `vld1q_f32_x4` reads and `o`
                        // the 16 that `vst1q_f32_x4` writes.
                        let v = unsafe { vld1q_f32_x4(i.as_ptr()) };
                        let r = float32x4x4_t(
                            scaled!($unit, sv, vmulq_f32(v.0, cv)),
                            scaled!($unit, sv, vmulq_f32(v.1, cv)),
                            scaled!($unit, sv, vmulq_f32(v.2, cv)),
                            scaled!($unit, sv, vmulq_f32(v.3, cv)),
                        );
                        // SAFETY: as above.
                        unsafe { vst1q_f32_x4(o.as_mut_ptr(), r) };
                    })
                };
            }
            if s == 1.0 { run!(true) } else { run!(false) }
        }
    );

    fearless_simd::kernel!(
        /// 256-QAM: the recursion per component lane (see [`step_and!`]) and `st4`, four steps of four
        /// components per iteration (the loop overhead of `cortex-a76`, which dispatches three
        /// micro-ops per cycle and splits `st4` into 13).
        pub(crate) fn qam256(t: Neon, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
            let (sv, cv) = (vdupq_n_f32(s), vdupq_n_f32(c));
            let (k8, k4, k2) = (vdupq_n_f32(8.0), vdupq_n_f32(4.0), vdupq_n_f32(2.0));
            let abs = abs_mask();
            macro_rules! run {
                ($unit:tt) => {
                    blocks!(x, out, 4, 16, 4, |i, o| {
                        let xv: float32x4_t = f32x4::from_slice(t, i).into();
                        let r0 = vmulq_f32(xv, cv);
                        let r1 = step!(k8, r0);
                        let r2 = step_and!(k4, r1, abs);
                        let r3 = step_and!(k2, r2, abs);
                        let [a, b, c, d] = [r0, r1, r2, r3].map(|v| scaled!($unit, sv, v));
                        // SAFETY: `vst4q_f32` writes 16 consecutive `f32`, and `o` holds
                        // exactly 16 and is borrowed exclusively.
                        unsafe { vst4q_f32(o.as_mut_ptr(), float32x4x4_t(a, b, c, d)) }
                    })
                };
            }
            if s == 1.0 { run!(true) } else { run!(false) }
        }
    );

    fearless_simd::kernel!(
        /// 1024-QAM: the recursion per component lane (see [`kept`]); the first four soft bits of
        /// the four components transposed by `trn1` / `trn2` of 32-bit lanes and stored as
        /// pairs (`o[5 j ..]`, two lanes of one stream pair each), the fifth stored lane by
        /// lane (the scalar's loop builds the output vectors by element insertions, two
        /// micro-ops each on `cortex-a72`).
        pub(crate) fn qam1024(t: Neon, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
            let (sv, cv) = (vdupq_n_f32(s), vdupq_n_f32(c));
            let (k16, k8) = (vdupq_n_f32(16.0), vdupq_n_f32(8.0));
            let (k4, k2) = (vdupq_n_f32(4.0), vdupq_n_f32(2.0));
            macro_rules! run {
                ($unit:tt) => {
                    blocks!(x, out, 4, 20, 2, |i, o| {
                        let xv: float32x4_t = f32x4::from_slice(t, i).into();
                        let r0 = vmulq_f32(xv, cv);
                        let r1 = kept(step!(k16, r0));
                        let r2 = kept(step!(k8, r1));
                        let r3 = kept(step!(k4, r2));
                        let r4 = step!(k2, r3);
                        let [r0, r1, r2, r3, r4] =
                            [r0, r1, r2, r3, r4].map(|v| scaled!($unit, sv, v));
                        // `[r0 r1]` and `[r2 r3]` of the components 0 and 2 (`trn1`), 1 and 3
                        // (`trn2`).
                        let (e0, o0) = (vtrn1q_f32(r0, r1), vtrn2q_f32(r0, r1));
                        let (e1, o1) = (vtrn1q_f32(r2, r3), vtrn2q_f32(r2, r3));
                        let (o, _) = o.as_chunks_mut::<5>();
                        if let [p0, p1, p2, p3] = o {
                            store5(p0, vget_low_f32(e0), vget_low_f32(e1), r4, 0);
                            store5(p1, vget_low_f32(o0), vget_low_f32(o1), r4, 1);
                            store5(p2, vget_high_f32(e0), vget_high_f32(e1), r4, 2);
                            store5(p3, vget_high_f32(o0), vget_high_f32(o1), r4, 3);
                        }
                    })
                };
            }
            if s == 1.0 { run!(true) } else { run!(false) }
        }
    );

    /// Stores the five soft bits of one component: `lo` (the first two), `hi` (the next two)
    /// and lane `lane` of `last`.
    #[inline(always)]
    fn store5(o: &mut [f32; 5], lo: float32x2_t, hi: float32x2_t, last: float32x4_t, lane: usize) {
        let p = o.as_mut_ptr();
        // SAFETY: the stores write `o[0..2]`, `o[2..4]` and `o[4]`, all within the five values
        // of `o`, which is borrowed exclusively.
        unsafe {
            vst1_f32(p, lo);
            vst1_f32(p.add(2), hi);
            match lane {
                0 => vst1q_lane_f32::<0>(p.add(4), last),
                1 => vst1q_lane_f32::<1>(p.add(4), last),
                2 => vst1q_lane_f32::<2>(p.add(4), last),
                _ => vst1q_lane_f32::<3>(p.add(4), last),
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    //! The soft bits per component lane, interleaved by `i32x4.shuffle` (256-QAM and 1024-QAM:
    //! transposed); a loop for the scale 1 without the products, as on x86.
    #![allow(
        clippy::large_stack_frames,
        reason = "the lint counts the slices of the unrolled bodies before optimization; the loops \
                  keep them in registers"
    )]
    use core::arch::wasm32::{
        f32x4_abs, f32x4_add, f32x4_mul, f32x4_splat, f32x4_sub, i32x4_shuffle, i64x2_shuffle,
        u32x4_splat, v128, v128_and, v128_or,
    };
    use core::hint::black_box;

    use crate::util::groups2;
    use fearless_simd::f32x4;
    use fearless_simd::prelude::*;

    /// `$v` times the scale `$sv`, or `$v` itself in the loop of the scale 1.
    macro_rules! scaled {
        (true, $sv:expr, $v:expr) => {
            $v
        };
        (false, $sv:expr, $v:expr) => {
            f32x4_mul($sv, $v)
        };
    }

    fearless_simd::kernel!(
        pub(crate) fn qam16(t: WasmSimd128, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
            let (sv, cv, two) = (f32x4_splat(s), f32x4_splat(c), f32x4_splat(2.0));
            macro_rules! run {
                ($unit:tt) => {
                    blocks!(x, out, 4, 8, 2, |i, o| {
                        let xv: v128 = f32x4::from_slice(t, i).into();
                        let v = f32x4_mul(xv, cv);
                        let b0 = scaled!($unit, sv, v);
                        let b1 = scaled!($unit, sv, f32x4_sub(two, f32x4_abs(v)));
                        let (o0, o1) = o.split_at_mut(4);
                        f32x4::simd_from(t, i32x4_shuffle::<0, 4, 1, 5>(b0, b1)).store_slice(o0);
                        f32x4::simd_from(t, i32x4_shuffle::<2, 6, 3, 7>(b0, b1)).store_slice(o1);
                    })
                };
            }
            if s == 1.0 { run!(true) } else { run!(false) }
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn qam64(t: WasmSimd128, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
            let (sv, cv) = (f32x4_splat(s), f32x4_splat(c));
            let (two, four) = (f32x4_splat(2.0), f32x4_splat(4.0));
            macro_rules! run {
                ($unit:tt) => {
                    blocks!(x, out, 4, 12, 2, |i, o| {
                        let xv: v128 = f32x4::from_slice(t, i).into();
                        let v = f32x4_mul(xv, cv);
                        let u = f32x4_sub(four, f32x4_abs(v));
                        let b0 = scaled!($unit, sv, v);
                        let b1 = scaled!($unit, sv, u);
                        let b2 = scaled!($unit, sv, f32x4_sub(two, f32x4_abs(u)));
                        // a0 b0 c0 a1 | b1 c1 a2 b2 | c2 a3 b3 c3
                        let ab0 = i32x4_shuffle::<0, 4, 0, 1>(b0, b1);
                        let ab1 = i32x4_shuffle::<5, 2, 6, 0>(b0, b1);
                        let ab2 = i32x4_shuffle::<0, 3, 7, 0>(b0, b1);
                        let (o0, rest) = o.split_at_mut(4);
                        let (o1, o2) = rest.split_at_mut(4);
                        f32x4::simd_from(t, i32x4_shuffle::<0, 1, 4, 3>(ab0, b2)).store_slice(o0);
                        f32x4::simd_from(t, i32x4_shuffle::<0, 5, 1, 2>(ab1, b2)).store_slice(o1);
                        f32x4::simd_from(t, i32x4_shuffle::<6, 1, 2, 7>(ab2, b2)).store_slice(o2);
                    })
                };
            }
            if s == 1.0 { run!(true) } else { run!(false) }
        }
    );

    /// The generic instance of `$b` bits per axis (M44.2 §2): `v` in the output layout of
    /// [`super::spread`] (one `i8x16.shuffle` per output vector), the steps of the recursion with
    /// the constants of [`super::ladder`], then the products with the scale.
    macro_rules! generic {
        ($name:ident, $b:literal) => {
            fearless_simd::kernel!(
                pub(super) fn $name(
                    t: WasmSimd128,
                    x: &[f32],
                    out: &mut [f32],
                    s: f32,
                    c: f32,
                ) -> usize {
                    const B: usize = $b;
                    const IDX: [[usize; 4]; B] = super::spread::<4, B>();
                    const LADDER: [[[[f32; 4]; 2]; 4]; B] = super::ladder::<4, B>();
                    let (sv, cv) = (f32x4_splat(s), f32x4_splat(c));
                    let ld = |r: &[f32; 4]| -> v128 { f32x4::from_slice(t, r).into() };
                    let consts: [[(v128, v128); 4]; B] =
                        LADDER.map(|q| q.map(|[m, k]| (ld(&m), ld(&k))));
                    macro_rules! run {
                        ($unit:tt) => {
                            blocks!(x, out, 4, { 4 * B }, 2, |i, o| {
                                let xv: v128 = f32x4::from_slice(t, i).into();
                                let v: [f32; 4] = f32x4::simd_from(t, f32x4_mul(xv, cv)).into();
                                let (os, _) = o.as_chunks_mut::<4>();
                                for ((o, idx), cq) in os.iter_mut().zip(&IDX).zip(&consts) {
                                    let d = idx.map(|j| v.get(j).copied().unwrap_or(0.0));
                                    let mut y: v128 = f32x4::simd_from(t, d).into();
                                    for &(m, k) in cq.iter().take(B - 1) {
                                        y = f32x4_add(v128_or(y, m), k);
                                    }
                                    f32x4::simd_from(t, scaled!($unit, sv, y)).store_slice(o);
                                }
                            })
                        };
                    }
                    if s == 1.0 { run!(true) } else { run!(false) }
                }
            );
        };
    }
    generic!(g1, 1);

    /// The recursion of `$b` soft bits per component lane (`t_0 = x c`, `t_i = 2^(B - i) -
    /// |t_(i - 1)|`), each times the scale unless `$unit`. The absolute value is a `v128.and`
    /// with `$abs`, a mask that LLVM cannot see (`black_box` once per call): `f32x4.abs`
    /// becomes two instructions in Cranelift's code that rebuild the mask (`vpcmpeqd`,
    /// `vpsrld`) before the `vandps`, every time.
    macro_rules! ladder {
        ($unit:tt, $b:literal, $sv:expr, $cv:expr, $abs:expr, $knees:expr, $xv:expr) => {{
            let knees: &[v128; 4] = $knees;
            let mut v = f32x4_mul($xv, $cv);
            let mut r = [v; $b];
            for (r, &k) in r.iter_mut().skip(1).zip(knees) {
                v = f32x4_sub(k, v128_and(v, $abs));
                *r = v;
            }
            r.map(|v| scaled!($unit, $sv, v))
        }};
    }

    /// The transposed first four streams of four components: `[r0 r1 r2 r3]` of the components
    /// 0, 1, 2 and 3 (`i32x4.shuffle` of the low and high halves, then of the 64-bit halves:
    /// `vpunpckldq`, `vpunpckhdq`, `vpunpcklqdq`, `vpunpckhqdq` in Cranelift's code).
    #[inline(always)]
    fn transpose(r0: v128, r1: v128, r2: v128, r3: v128) -> [v128; 4] {
        let (l01, h01) = (
            i32x4_shuffle::<0, 4, 1, 5>(r0, r1),
            i32x4_shuffle::<2, 6, 3, 7>(r0, r1),
        );
        let (l23, h23) = (
            i32x4_shuffle::<0, 4, 1, 5>(r2, r3),
            i32x4_shuffle::<2, 6, 3, 7>(r2, r3),
        );
        [
            i64x2_shuffle::<0, 2>(l01, l23),
            i64x2_shuffle::<1, 3>(l01, l23),
            i64x2_shuffle::<0, 2>(h01, h23),
            i64x2_shuffle::<1, 3>(h01, h23),
        ]
    }

    fearless_simd::kernel!(
        /// 256-QAM: the recursion per component lane ([`ladder!`]) and the transposed soft bits
        /// ([`transpose`]), eight components per step in the loop form of [`groups2`] (the
        /// offsets of the stores fold into their addresses). The scalar's loop is LLVM's
        /// interleave of four streams: byte shuffles, two `vpshufb` and a `vpor` each.
        pub(crate) fn qam256(t: WasmSimd128, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
            let (sv, cv) = (f32x4_splat(s), f32x4_splat(c));
            let abs = black_box(u32x4_splat(0x7fff_ffff));
            let knees = [
                f32x4_splat(8.0),
                f32x4_splat(4.0),
                f32x4_splat(2.0),
                f32x4_splat(1.0),
            ];
            macro_rules! run {
                ($unit:tt) => {
                    groups2::<f32, f32, 8, 32>(x, out, |i, o| {
                        let (ih, _) = i.as_chunks::<4>();
                        let (oh, _) = o.as_chunks_mut::<16>();
                        for (i, o) in ih.iter().zip(oh) {
                            let xv: v128 = f32x4::from_slice(t, i).into();
                            let [r0, r1, r2, r3] = ladder!($unit, 4, sv, cv, abs, &knees, xv);
                            let (os, _) = o.as_chunks_mut::<4>();
                            for (o, v) in os.iter_mut().zip(transpose(r0, r1, r2, r3)) {
                                f32x4::simd_from(t, v).store_slice(o);
                            }
                        }
                    })
                };
            }
            8 * if s == 1.0 { run!(true) } else { run!(false) }
        }
    );

    fearless_simd::kernel!(
        /// 1024-QAM: as [`qam256`], the first four streams transposed and stored at `o[5 j]`;
        /// the fifth stored whole at `o[4]`, `o[8]`, `o[12]` and `o[16]` before them, so that
        /// the transposed vectors overwrite its other lanes and lane `j` lands on `o[5 j + 4]`
        /// without a shuffle (LLVM may order the stores otherwise, keeping what each byte
        /// holds at the end).
        pub(crate) fn qam1024(t: WasmSimd128, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
            let (sv, cv) = (f32x4_splat(s), f32x4_splat(c));
            let abs = black_box(u32x4_splat(0x7fff_ffff));
            let knees = [
                f32x4_splat(16.0),
                f32x4_splat(8.0),
                f32x4_splat(4.0),
                f32x4_splat(2.0),
            ];
            let put = |o: &mut [f32; 20], at: usize, v: v128| {
                if let Some(d) = o.get_mut(at..at + 4) {
                    f32x4::simd_from(t, v).store_slice(d);
                }
            };
            macro_rules! run {
                ($unit:tt) => {
                    groups2::<f32, f32, 8, 40>(x, out, |i, o| {
                        let (ih, _) = i.as_chunks::<4>();
                        let (oh, _) = o.as_chunks_mut::<20>();
                        for (i, o) in ih.iter().zip(oh) {
                            let xv: v128 = f32x4::from_slice(t, i).into();
                            let [r0, r1, r2, r3, r4] = ladder!($unit, 5, sv, cv, abs, &knees, xv);
                            for at in [4, 8, 12, 16] {
                                put(o, at, r4);
                            }
                            for (j, v) in transpose(r0, r1, r2, r3).into_iter().enumerate() {
                                put(o, 5 * j, v);
                            }
                        }
                    })
                };
            }
            8 * if s == 1.0 { run!(true) } else { run!(false) }
        }
    );
}
