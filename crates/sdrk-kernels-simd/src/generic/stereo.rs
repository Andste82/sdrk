//! `stereo_matrix`: `l = s + 2 d`, `r = s - 2 d` of every `(s, d)` sample, bit-exact with the
//! scalar (D108 to D110: the matrix is the only SIMD kernel of the stereo milestone; the
//! phase of every sample of `stereo_pll` depends on the previous detector output, so the PLL
//! has no SIMD branch).
//!
//! `C32`: two vectors of interleaved floats are unzipped into the `s` and `d` vectors,
//! `d2 = d + d`, `l = s + d2` and `r = s - d2` follow in this order (one rounding each, no
//! fused operation), and the zips write `l r l r ...` back. The operations are those of the
//! scalar on every lane, so NaN, infinities, `-0` and denormals give the same bits. On x86
//! the unzip is `shufps` and the zip `unpcklps`/`unpckhps`, which work within 128-bit lanes
//! and cancel each other (the arithmetic acts on every lane alike), so no cross-lane
//! permutation is needed at AVX2 and AVX-512 (SSE2 included); SIMD128 uses the generic unzip
//! and zip of the token, NEON `ld2` and `st2` (below).
//!
//! `CQ15`: `s + 2 d` and `s - 2 d` are exact in 32 bits and the result is `sat16` of them.
//!
//! - SSE2 (so SSE4.2, which adds nothing here), AVX2, AVX-512: `pmaddwd` of the pair `(s, d)`
//!   with the constants `(1, 2)` and `(1, -2)` gives the exact 32-bit `l` and `r`, `packssdw`
//!   is `sat16`, and the unpacks interleave. Both packs and unpacks work within 128-bit lanes
//!   and cancel each other: the output of two input vectors is in order at every width.
//! - SIMD128 (D3477; no branch from D158 to O6c): the form of x86, `i32x4.dot_i16x8_s` of the
//!   pair with the constants (`pmaddwd`), `i16x8.narrow_i32x4_s` (`packssdw`) and the two
//!   shuffles that Cranelift lowers to `punpcklwd` / `punpckhwd`. D158 had judged it by
//!   instruction counts (5.90 against 5.40 instructions per sample of the compiled scalar);
//!   since O6c the scalar takes blocks of four for the microcontroller proxy, which the
//!   compiler no longer vectorises, and the shipped `wasm32` path needs the branch (IO6c-8).
//! - NEON (`C32` and `CQ15`): `ld2`, the operations and `st2` (`C32`: the three float
//!   operations; `CQ15`: the saturating chains `qadd(qadd(s, d), d)` and
//!   `qsub(qsub(s, d), d)`). The chain equals `sat16(s + 2 d)`: if `s + d` is in range the
//!   second step is the exact saturating sum; if it clamps, `d` has the sign of the clamp and
//!   the second step pushes the same way, so the result is the same limit that `s + 2 d` is
//!   beyond. Likewise for the difference. The exhaustive sweep over all 2^32 pairs
//!   (`tests/stereo_matrix_sweep.rs`, ignored, nightly) proves it. LLVM compiles the
//!   scalar's loop to the same instructions (1.00 of its cycles on both core models, O2,
//!   D2972); the paths stay as the explicit form, which keeps the speed independent of the
//!   compiler's auto-vectorisation (D3019, restored by D3020).
//!
//! The rest of a block (fewer than one step) and every level without a path run the scalar.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::stereo::StereoMatrix;
use sdrk_core::{C32, CQ15, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::dispatch_fn;
use crate::util::check_len;

/// `l = s + (d + d)`, `r = s - (d + d)` of the samples of `input` (interleaved floats) in whole
/// steps of one vector of samples; `done` is the number of floats done.
#[inline(always)]
fn matrix_f32<S: SimdToken>(simd: S, input: &[f32], out: &mut [f32], done: &mut usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let level = simd.level();
        if let Some(t) = level.as_avx512() {
            *done = crate::x86::stereo::matrix_f32_avx512(t, input, out);
            return;
        }
        if let Some(t) = level.as_avx2() {
            // Also in a build with AVX2, whose scalar had the same 256-bit shuffles until O6b
            // (0.323 / 0.451 against 0.322 / 0.451 cycles per sample, D3011): the explicit
            // form is kept (D3019, D3020).
            *done = crate::x86::stereo::matrix_f32_avx2(t, input, out);
            return;
        }
        if let Some(t) = level.as_sse2() {
            *done = crate::x86::stereo::matrix_f32_sse2(t, input, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        *done = crate::aarch64::stereo::matrix_f32(t, input, out);
        return;
    }
    let l = S::f32s::LEN;
    let step = |i: &[f32], o: &mut [f32]| {
        let (a, b) = i.split_at(l);
        let a = S::f32s::from_slice(simd, a);
        let b = S::f32s::from_slice(simd, b);
        let s = a.unzip_low(b);
        let d = a.unzip_high(b);
        let d2 = d + d;
        let (lv, rv) = (s + d2, s - d2);
        let (oa, ob) = o.split_at_mut(l);
        lv.zip_low(rv).store_slice(oa);
        lv.zip_high(rv).store_slice(ob);
    };
    // SIMD128: four steps per iteration in the loop of `groups2`, whose offsets fold into the
    // loads and stores (`crate::util::groups3`).
    let g = if cfg!(target_arch = "wasm32") && l == 4 {
        crate::util::groups2::<_, _, 32, 32>(input, out, |i, o| {
            for (i, o) in i.chunks_exact(8).zip(o.chunks_exact_mut(8)) {
                step(i, o);
            }
        }) * 32
    } else {
        0
    };
    let (_, input) = input.split_at(g.min(input.len()));
    let (_, out) = out.split_at_mut(g.min(out.len()));
    let n = input.len().min(out.len()) / (2 * l) * (2 * l);
    let (ib, _) = input.split_at(n);
    let (ob, _) = out.split_at_mut(n);
    for (i, o) in ib.chunks_exact(2 * l).zip(ob.chunks_exact_mut(2 * l)) {
        step(i, o);
    }
    *done = g + n;
}

dispatch_fn!(fn run_f32(input: &[f32], out: &mut [f32], done: &mut usize) => matrix_f32);

/// The level-specific `CQ15` path for the current level, if there is one; `done` is the number
/// of leading `i16` done.
#[inline(always)]
fn matrix_q15<S: SimdToken>(simd: S, input: &[i16], out: &mut [i16], done: &mut usize) {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            *done = crate::x86::stereo::matrix_avx512(t, input, out);
            return;
        }
        if let Some(t) = level.as_avx2() {
            *done = crate::x86::stereo::matrix_avx2(t, input, out);
            return;
        }
        if let Some(t) = level.as_sse2() {
            *done = crate::x86::stereo::matrix_sse2(t, input, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        *done = crate::aarch64::stereo::matrix(t, input, out);
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        *done = crate::wasm32::stereo::matrix(t, input, out);
        return;
    }
    let _ = (level, input, out, done);
}

dispatch_fn!(fn run_q15(input: &[i16], out: &mut [i16], done: &mut usize) => matrix_q15);

impl StereoMatrix<C32> for Simd {
    fn stereo_matrix(&self, input: &[C32], output: &mut [C32]) -> Result<()> {
        check_len(input.len(), output.len())?;
        let x: &[f32] = bytemuck::cast_slice(input);
        let y: &mut [f32] = bytemuck::cast_slice_mut(output);
        let mut done = 0;
        run_f32(x, y, &mut done);
        finish(input, output, done / 2)
    }
}

impl StereoMatrix<CQ15> for Simd {
    fn stereo_matrix(&self, input: &[CQ15], output: &mut [CQ15]) -> Result<()> {
        check_len(input.len(), output.len())?;
        let x: &[i16] = bytemuck::cast_slice(input);
        let y: &mut [i16] = bytemuck::cast_slice_mut(output);
        let mut done = 0;
        run_q15(x, y, &mut done);
        finish(input, output, done / 2)
    }
}

/// The samples from `done` on, by the scalar.
fn finish<T>(input: &[T], output: &mut [T], done: usize) -> Result<()>
where
    Scalar: StereoMatrix<T>,
    T: sdrk_core::ComplexSample,
{
    match (input.get(done..), output.get_mut(done..)) {
        (Some(i), Some(o)) if !i.is_empty() => Scalar.stereo_matrix(i, o),
        _ => Ok(()),
    }
}

/// `$body` with `$i` and `$o` every block of `$step` values of `$input` and `$out`; evaluates
/// to the number of values done.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! blocks {
    ($input:expr, $out:expr, $step:expr, |$i:ident, $o:ident| $body:block) => {
        blocks!(i16, $input, $out, $step, |$i, $o| $body)
    };
    ($ty:ty, $input:expr, $out:expr, $step:expr, |$i:ident, $o:ident| $body:block) => {{
        crate::util::blocks($input, $out, $step, $step, |$i: &[$ty], $o: &mut [$ty]| {
            $body
        }) * $step
    }};
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) use blocks;
