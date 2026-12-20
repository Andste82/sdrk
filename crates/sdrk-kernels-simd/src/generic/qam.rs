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
#[cfg(target_arch = "x86_64")]
pub(crate) use steps;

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
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use blocks;

/// The per-lane constants of the output layout of 64-QAM for three output vectors of `W` soft
/// bits each (`W` components, see the module documentation): entry `q` holds `[m1, k1, m2, k2]`
/// of the output vector `q`, its soft bit `l` being the soft bit `j % 3` of the component `j / 3`
/// with `j = W q + l`.
#[cfg(target_arch = "x86_64")]
#[allow(
    clippy::indexing_slicing,
    reason = "const evaluation only: an index out of range fails the build, never at run time"
)]
pub(crate) const fn lanes64<const W: usize>() -> [[[f32; W]; 4]; 3] {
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
pub(crate) const fn spread<const W: usize, const B: usize>() -> [[usize; W]; B] {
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
pub(crate) const fn ladder<const W: usize, const B: usize>() -> [[[[f32; W]; 2]; 4]; B] {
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
                1 => crate::x86::qam::g1_avx512(t, x, out, s, c),
                2 => crate::x86::qam::qam16_avx512(t, x, out, s, c),
                3 => crate::x86::qam::qam64_avx512(t, x, out, s, c),
                4 => crate::x86::qam::qam256_avx512(t, x, out, s, c),
                _ => crate::x86::qam::qam1024_avx512(t, x, out, s, c),
            };
        }
        if let Some(t) = level.as_avx2() {
            return match b {
                1 => crate::x86::qam::qpsk_avx2(t, x, out, s, c),
                2 => crate::x86::qam::qam16_avx2(t, x, out, s, c),
                3 => crate::x86::qam::qam64_avx2(t, x, out, s, c),
                4 => crate::x86::qam::qam256_avx2(t, x, out, s, c),
                _ => crate::x86::qam::qam1024_avx2(t, x, out, s, c),
            };
        }
        if let Some(t) = level.as_sse4_2() {
            return match b {
                1 => crate::x86::qam::g1_sse4_2(t, x, out, s, c),
                2 => crate::x86::qam::qam16_sse4_2(t, x, out, s, c),
                3 => crate::x86::qam::qam64_sse4_2(t, x, out, s, c),
                4 => crate::x86::qam::c4_sse4_2(t, x, out, s, c),
                _ => crate::x86::qam::qam1024_sse4_2(t, x, out, s, c),
            };
        }
        if let Some(t) = crate::level::sse2_only(level) {
            return match b {
                1 => crate::x86::qam::g1_sse2(t, x, out, s, c),
                2 => crate::x86::qam::qam16_sse2(t, x, out, s, c),
                3 => crate::x86::qam::qam64_sse2(t, x, out, s, c),
                4 => crate::x86::qam::g4_sse2(t, x, out, s, c),
                _ => crate::x86::qam::qam1024_sse2(t, x, out, s, c),
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return match b {
            1 => crate::aarch64::qam::qpsk(t, x, out, s, c),
            2 => crate::aarch64::qam::qam16(t, x, out, s, c),
            3 => crate::aarch64::qam::g3(t, x, out, s, c),
            4 => crate::aarch64::qam::qam256(t, x, out, s, c),
            _ => crate::aarch64::qam::qam1024(t, x, out, s, c),
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return match b {
            1 => crate::wasm32::qam::g1(t, x, out, s, c),
            2 => crate::wasm32::qam::qam16(t, x, out, s, c),
            3 => crate::wasm32::qam::qam64(t, x, out, s, c),
            4 => crate::wasm32::qam::qam256(t, x, out, s, c),
            _ => crate::wasm32::qam::qam1024(t, x, out, s, c),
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
