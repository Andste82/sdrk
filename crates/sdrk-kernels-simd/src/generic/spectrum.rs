//! `mag_sq`, `mag`, `window` and `power_db`.
//!
//! All variants are bit-exact with the scalar. The loops split the buffers once into whole
//! blocks of [`UNROLL`] vectors, whole vectors and the scalar tail, and iterate over the chunks
//! of each part by value: a `Zip` of two owned chunk iterators runs on one counter, while a zip
//! of `&mut` iterators tests both ends in every iteration.
//!
//! Level-specific paths (see `level.rs`):
//! - `C32` on NEON adds the squares with `faddp` and stores two registers per `stp`; on wasm32
//!   it runs the generic arithmetic in the loop form of [`steps!`], which folds the load and
//!   store offsets. AVX2 (not AVX-512) unzips the squares with `vshufps`; the other x86 levels
//!   use the generic code (`haddps` from SSE3 on).
//! - `CQ15` uses the multiply-add of adjacent 16-bit pairs (`pmaddwd`, `i32x4.dot_i16x8_s`) on
//!   x86 and wasm32, and `ld4`/`st2` with the saturating doubling multiply-accumulate
//!   (`sqdmull`/`sqdmlal`, `sqrshrn`) on NEON.
//!
//! `mag` is the same loop with a vector square root. `C32` runs the generic code on every level
//! (`sqrt` is correctly rounded, like `libm::sqrtf` of the scalar). `CQ15` rounds the integer
//! square root of the sum of squares: a single-precision estimate within one of the result and a
//! correction step in each direction (`root_q15` for the idea and the bound); every level but
//! the generic one has a path of its own that takes the products from `pmaddwd`, `smlal` or
//! `i32x4.dot_i16x8_s` (module `x86`, `neon`, `wasm`).
//!
//! `window` multiplies each component by the weight of its sample, the weights duplicated for
//! both parts by a shuffle. `C32` runs the generic code on every level but NEON, where `ld2`/`st2`
//! split and interleave the parts instead. `CQ15` is `q15_mul`:
//! `pmulhrsw` with a fix of the one overflow at SSE4.2, AVX2 and AVX-512, `pmulhw`/`pmullw` at
//! SSE2, `sqrdmulh` on NEON and `i16x8.q15mulr_sat_s` on wasm32 (loop form [`window_steps!`]).
//!
//! `power_db` is `libm::log10f` step by step on whole vectors, so it is bit-exact with the
//! scalar as well; the generic code on every level, with a loop form per level (see `Plan`):
//! blocks in three passes or a software pipeline of two stages.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::spectrum::{Mag, MagSq, PowerDb, Window};
use sdrk_core::{C32, CQ15, Q15, Result};

use crate::Simd;
use crate::level::{dispatch, dispatch_fn};
use crate::util::check_len;

/// Vectors per iteration of the main loops. On wasm32 LLVM no longer unrolls the inner loop of
/// a block of 16 vectors, so the blocks there have 8 (the level-specific paths write out
/// blocks of 32 steps instead, see [`steps!`]).
pub(crate) const UNROLL: usize = if cfg!(target_arch = "wasm32") { 8 } else { 16 };

/// The input (two values per output) and the output of a kernel, cut to the same number of
/// samples and split into the leading whole blocks of `block` samples and the rest.
pub(crate) struct Split<'a, T, U> {
    pub(crate) blocks: (&'a [T], &'a mut [U]),
    pub(crate) rest: (&'a [T], &'a mut [U]),
}

#[inline(always)]
pub(crate) fn split<'a, T, U>(input: &'a [T], out: &'a mut [U], block: usize) -> Split<'a, T, U> {
    let n = out.len().min(input.len() / 2);
    let whole = n - n % block;
    // In bounds: `2 whole <= 2 n <= input.len()` and `whole <= n <= out.len()`.
    let (in_blocks, in_rest) = input.split_at(2 * whole);
    let (out_blocks, out_rest) = out.split_at_mut(whole);
    Split {
        blocks: (in_blocks, out_blocks),
        rest: (in_rest, out_rest),
    }
}

/// The loops of the generic code: `$body` with `$i: &[_]` (`2 l` values) and `$o: &mut [_]`
/// (`l` values) over the whole blocks of [`UNROLL`] vectors of `l = $l` samples, then over the
/// remaining whole vectors. Evaluates to the rest for the scalar tail.
macro_rules! vectors {
    ($input:expr, $out:expr, $l:expr, |$i:ident, $o:ident| $body:block) => {{
        let l = $l;
        let Split { blocks: (bi, bo), rest } = split($input, $out, UNROLL * l);
        for (i, o) in bi.chunks_exact(2 * UNROLL * l).zip(bo.chunks_exact_mut(UNROLL * l)) {
            for ($i, $o) in i.chunks_exact(2 * l).zip(o.chunks_exact_mut(l)) $body
        }
        let Split { blocks: (vi, vo), rest } = split(rest.0, rest.1, l);
        for ($i, $o) in vi.chunks_exact(2 * l).zip(vo.chunks_exact_mut(l)) $body
        rest
    }};
}

/// The loops of a level-specific path: `$body` with `$i: &[_; 2 V]` and `$o: &mut [_; V]` over
/// the whole blocks of `$unroll` steps of `V = $v` samples, then over the remaining whole steps.
/// Evaluates to the number of samples done. A macro, not a function with a closure: the body
/// must be compiled inside the `#[target_feature]` function of the path.
///
/// On wasm32 the block loop counts the input blocks with a third iterator that touches no
/// memory, and takes both the input and the output block from their own iterators. LLVM
/// (also with LTO) turns the pointer that controls a loop into its induction variable, after
/// which the offsets from that pointer are no longer folded; with a separate counter, the
/// constant offsets within both blocks go into the `offset=` immediates of the loads and the
/// stores, while with a `zip` every address costs an `i32.add` and its constant. Elsewhere the
/// `zip` is the shorter loop. LLVM does not unroll an inner loop of more than 8 steps there, so
/// the block of 32 steps is written out, as 32 calls of the body as a closure (which keeps the
/// stack frame of the unoptimized function small). Only the level paths use it.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! steps {
    ($input:expr, $out:expr, $v:literal, $unroll:expr, |$i:ident, $o:ident| $body:block) => {{
        let Split { blocks: (bi, bo), rest } = split($input, $out, $unroll * $v);
        let mut done = bo.len();
        let (bi, _) = bi.as_chunks::<{ 2 * $unroll * $v }>();
        let (bo, _) = bo.as_chunks_mut::<{ $unroll * $v }>();
        #[cfg(not(target_arch = "wasm32"))]
        for (i, o) in bi.iter().zip(bo) {
            let (i, _) = i.as_chunks::<{ 2 * $v }>();
            let (o, _) = o.as_chunks_mut::<$v>();
            for ($i, $o) in i.iter().zip(o) $body
        }
        #[cfg(target_arch = "wasm32")]
        {
            let step = |$i: &[_; 2 * $v], $o: &mut [_; $v]| $body;
            // `step` for the steps `$k..$k + $n` of the block `($bi, $bo)`, written out.
            macro_rules! unrolled {
                (1, $k:expr, $bi:ident, $bo:ident) => {
                    step(&$bi[$k], &mut $bo[$k])
                };
                (2, $k:expr, $bi:ident, $bo:ident) => {{
                    unrolled!(1, $k, $bi, $bo);
                    unrolled!(1, $k + 1, $bi, $bo);
                }};
                (4, $k:expr, $bi:ident, $bo:ident) => {{
                    unrolled!(2, $k, $bi, $bo);
                    unrolled!(2, $k + 2, $bi, $bo);
                }};
                (8, $k:expr, $bi:ident, $bo:ident) => {{
                    unrolled!(4, $k, $bi, $bo);
                    unrolled!(4, $k + 4, $bi, $bo);
                }};
                (16, $k:expr, $bi:ident, $bo:ident) => {{
                    unrolled!(8, $k, $bi, $bo);
                    unrolled!(8, $k + 8, $bi, $bo);
                }};
                (32, $k:expr, $bi:ident, $bo:ident) => {{
                    unrolled!(16, $k, $bi, $bo);
                    unrolled!(16, $k + 16, $bi, $bo);
                }};
            }
            const { assert!($unroll == 32, "the wasm32 block is unrolled 32 times") };
            let mut ii = bi.iter();
            let mut oo = bo.iter_mut();
            for _ in bi {
                let (Some(i), Some(o)) = (ii.next(), oo.next()) else {
                    break;
                };
                let (i, _) = i.as_chunks::<{ 2 * $v }>();
                let (o, _) = o.as_chunks_mut::<$v>();
                let (Ok(i), Ok(o)) = (<&[_; $unroll]>::try_from(i), <&mut [_; $unroll]>::try_from(o))
                else {
                    break;
                };
                unrolled!(32, 0, i, o);
            }
        }
        let Split { blocks: (vi, vo), rest: _ } = split(rest.0, rest.1, $v);
        done += vo.len();
        let (vi, _) = vi.as_chunks::<{ 2 * $v }>();
        let (vo, _) = vo.as_chunks_mut::<$v>();
        for ($i, $o) in vi.iter().zip(vo) $body
        done
    }};
}
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use steps;

/// The loop of a level-specific `window` path: `$body` with `$i: &[_; 2 V]`, `$o: &mut [_; 2 V]`
/// (the interleaved values of `V = $v` samples) and `$w: &[_; V]` (their weights) over the whole
/// steps, in blocks of [`WINDOW_UNROLL`] steps (an inner loop of constant length, which the
/// compiler writes out in the run-time-dispatched build as in the static ones) and then one
/// step at a time. Evaluates to the number of samples done.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! window_steps {
    ($input:expr, $out:expr, $w:expr, $v:literal, |$i:ident, $o:ident, $wv:ident| $body:block) => {{
        // A closure, not inline code: two expansions of the body would exceed the stack frame
        // the lint allows. It inherits the target features of the function and is inlined.
        let step = |$i: &[_; 2 * $v], $o: &mut [_; 2 * $v], $wv: &[_; $v]| $body;
        let n = $out.len().min($input.len()).min(2 * $w.len()) / (2 * $v);
        let (input, _) = $input.split_at(2 * $v * n);
        let (out, _) = $out.split_at_mut(2 * $v * n);
        let (w, _) = $w.split_at($v * n);
        let (bi, input) = input.as_chunks::<{ 2 * $v * $crate::generic::spectrum::WINDOW_UNROLL }>();
        let (bo, out) = out.as_chunks_mut::<{ 2 * $v * $crate::generic::spectrum::WINDOW_UNROLL }>();
        let (bw, w) = w.as_chunks::<{ $v * $crate::generic::spectrum::WINDOW_UNROLL }>();
        for ((i, o), w) in bi.iter().zip(bo).zip(bw) {
            let (i, _) = i.as_chunks::<{ 2 * $v }>();
            let (o, _) = o.as_chunks_mut::<{ 2 * $v }>();
            let (w, _) = w.as_chunks::<$v>();
            for ((i, o), w) in i.iter().zip(o).zip(w) {
                step(i, o, w);
            }
        }
        let (input, _) = input.as_chunks::<{ 2 * $v }>();
        let (out, _) = out.as_chunks_mut::<{ 2 * $v }>();
        let (w, _) = w.as_chunks::<$v>();
        for ((i, o), w) in input.iter().zip(out).zip(w) {
            step(i, o, w);
        }
        $v * n
    }};
}
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use window_steps;

/// Steps per block of the `window` loops.
pub(crate) const WINDOW_UNROLL: usize = 4;

/// `re*re + im*im` of one vector of `2 l` interleaved floats into `l` outputs.
#[inline(always)]
fn mag_sq_vector<S: SimdToken>(simd: S, i: &[f32], o: &mut [f32]) {
    let l = S::f32s::LEN;
    let (a, b) = i.split_at(l);
    let a = S::f32s::from_slice(simd, a);
    let b = S::f32s::from_slice(simd, b);
    // Square first and unzip the squares: the lane shuffle of the two unzips is then the same,
    // and the compiler applies it once to the sum instead of to every operand (SSE3 `haddps`,
    // NEON `faddp`).
    let (sa, sb) = (a * a, b * b);
    (sa.unzip_low(sb) + sa.unzip_high(sb)).store_slice(o);
}

/// `re*re + im*im` of `input` (interleaved floats) into `out`, bit-exact with the scalar.
#[inline(always)]
fn mag_sq_f32<S: SimdToken>(simd: S, input: &[f32], out: &mut [f32]) {
    let done = mag_sq_f32_level(simd, input, out);
    let (Some(input), Some(out)) = (input.get(2 * done..), out.get_mut(done..)) else {
        return;
    };
    if cfg!(target_arch = "x86_64") {
        mag_sq_f32_x86(simd, input, out);
        return;
    }
    let (input, out) = vectors!(input, out, S::f32s::LEN, |i, o| {
        mag_sq_vector(simd, i, o);
    });
    mag_sq_f32_tail(input, out);
}

/// The scalar tail of [`mag_sq_f32`].
#[inline(always)]
fn mag_sq_f32_tail(input: &[f32], out: &mut [f32]) {
    for (o, x) in out.iter_mut().zip(input.chunks_exact(2)) {
        if let [re, im] = *x {
            *o = re * re + im * im;
        }
    }
}

/// The generic `C32` loop of `mag_sq` on x86 (K-mag_sq-7): blocks of 32 vectors, as the loop
/// that LLVM makes of the scalar's four runs of 32 lanes, then the whole vectors and one last
/// vector that overlaps the one before (a scalar loop only below one vector), with the bounds
/// from one count. At SSE2 and SSE4.2 both loops
/// are bound by the two shuffles per vector on `skylake`; in blocks of 16 vectors the step of
/// the loop cost `znver2` 0.4 cycles per block more, and each further split of the rest added
/// instructions to every call. A block runs as two loops of 16 vectors one after the other:
/// LLVM writes out each, where it keeps a single loop of 32 vectors as a loop of two vectors
/// per step.
#[inline(always)]
fn mag_sq_f32_x86<S: SimdToken>(simd: S, input: &[f32], out: &mut [f32]) {
    let l = S::f32s::LEN;
    let half = UNROLL * l;
    let n = out.len().min(input.len() / 2);
    let (input, _) = input.split_at(2 * n);
    let (out, _) = out.split_at_mut(n);
    if n < l {
        mag_sq_f32_tail(input, out);
        return;
    }
    let b = n / (2 * half) * (2 * half);
    let v = n / l * l;
    {
        let (ib, ir) = input.split_at(2 * b);
        let (ob, or) = out.split_at_mut(b);
        for (i, o) in ib.chunks_exact(4 * half).zip(ob.chunks_exact_mut(2 * half)) {
            let (i0, i1) = i.split_at(2 * half);
            let (o0, o1) = o.split_at_mut(half);
            mag_sq_f32_block(simd, i0, o0);
            mag_sq_f32_block(simd, i1, o1);
        }
        let ((iv, _), (ov, _)) = (ir.split_at(2 * (v - b)), or.split_at_mut(v - b));
        mag_sq_f32_block(simd, iv, ov);
    }
    if v < n {
        let ((_, i), (_, o)) = (input.split_at(2 * (n - l)), out.split_at_mut(n - l));
        mag_sq_vector(simd, i, o);
    }
}

/// The whole vectors of `input` and `out` of [`mag_sq_f32_x86`].
#[inline(always)]
fn mag_sq_f32_block<S: SimdToken>(simd: S, input: &[f32], out: &mut [f32]) {
    let l = S::f32s::LEN;
    for (i, o) in input.chunks_exact(2 * l).zip(out.chunks_exact_mut(l)) {
        mag_sq_vector(simd, i, o);
    }
}

/// The level-specific path of `C32` for the current level, if there is one: returns the number
/// of leading samples done.
#[inline(always)]
fn mag_sq_f32_level<S: SimdToken>(simd: S, input: &[f32], out: &mut [f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = simd.level().as_avx512() {
            return crate::x86::spectrum::mag_sq_f32_avx512(t, input, out);
        }
        if let Some(t) = simd.level().as_avx2() {
            return crate::x86::spectrum::mag_sq_f32_avx2(t, input, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        return crate::aarch64::spectrum::mag_sq_f32(t, input, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = simd.level().as_wasm_simd128() {
        return crate::wasm32::spectrum::mag_sq_f32(t, input, out);
    }
    let _ = (simd, input, out);
    0
}

// `mag_sq` `C32` is inlined down to the level path on x86 (K-mag_sq-7), as `scale` `C32`
// (K-scale-4); on AArch64 inlined it came out slower on both core models.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn run_mag_sq_f32(input: &[f32], out: &mut [f32]) {
    if cfg!(all(target_arch = "x86_64", not(feature = "std"))) {
        crate::level::dispatch_static!(simd => mag_sq_f32(simd, input, out));
    } else {
        run_mag_sq_f32_detected(input, out);
    }
}
dispatch_fn!(#[cfg_attr(target_arch = "x86_64", inline(always))] fn run_mag_sq_f32_detected(input: &[f32], out: &mut [f32]) => mag_sq_f32);

impl MagSq<C32> for Simd {
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn mag_sq(&self, input: &[C32], output: &mut [f32]) -> Result<()> {
        check_len(input.len(), output.len())?;
        run_mag_sq_f32(bytemuck::cast_slice(input), output);
        Ok(())
    }
}

/// `(re*re + im*im + 2^14) >> 15` of one vector of Q15 samples, at most 32767. The sum of two
/// squares is at most `2^31`, so it fits an unsigned 32-bit lane.
#[inline(always)]
fn squares_q15<S: SimdToken>(simd: S, s: &[i16]) -> S::u32s {
    let x: S::i32s = S::i16s::from_slice(simd, s).bitcast();
    let re = (x << 16u32) >> 16u32;
    let im = x >> 16u32;
    let sum: S::u32s = (re * re + im * im).bitcast();
    ((sum + (1u32 << 14)) >> 15u32).min(S::u32s::splat(simd, 32767))
}

/// `mag_sq` of one vector of `n` Q15 samples (`2 n` values) into `n` outputs.
#[inline(always)]
fn mag_sq_q15_vector<S: SimdToken>(simd: S, i: &[i16], o: &mut [i16]) {
    let (a, b) = i.split_at(S::i16s::LEN);
    let packed: S::u16s = squares_q15::<S>(simd, a).narrow(squares_q15::<S>(simd, b));
    packed.bitcast::<S::i16s>().store_slice(o);
}

/// `sat16((re*re + im*im + 2^14) >> 15)` for Q15 samples, bit-exact with the scalar.
#[inline(always)]
fn mag_sq_q15<S: SimdToken>(simd: S, input: &[i16], out: &mut [i16]) {
    let done = mag_sq_q15_level(simd, input, out);
    let (Some(input), Some(out)) = (input.get(2 * done..), out.get_mut(done..)) else {
        return;
    };
    let (input, out) = vectors!(input, out, S::i16s::LEN, |i, o| {
        mag_sq_q15_vector(simd, i, o);
    });
    for (o, x) in out.iter_mut().zip(input.chunks_exact(2)) {
        if let [re, im] = *x {
            let sum =
                (i64::from(re) * i64::from(re) + i64::from(im) * i64::from(im) + (1 << 14)) >> 15;
            *o = sum.min(32767) as i16;
        }
    }
}

/// The level-specific path of `CQ15` for the current level, if there is one: returns the number
/// of leading samples done.
#[inline(always)]
fn mag_sq_q15_level<S: SimdToken>(simd: S, input: &[i16], out: &mut [i16]) -> usize {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::spectrum::mag_sq_q15_avx512(t, input, out);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::spectrum::mag_sq_q15_avx2(t, input, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::spectrum::mag_sq_q15_sse4_2(t, input, out);
        }
        if let Some(t) = crate::level::sse2_only(level) {
            return crate::x86::spectrum::mag_sq_q15_sse2(t, input, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::spectrum::mag_sq_q15(t, input, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::spectrum::mag_sq_q15(t, input, out);
    }
    let _ = (level, input, out);
    0
}

// The entry, one function per level (see `dispatch_fn!`): with the level detected at run time,
// `dispatch!` ran 102 instructions per call around the loop at AVX2 against 67 in the build
// with the level fixed (the same loop), 1.024 / 1.020 times its cycles per sample at 4096
// samples per call.
dispatch_fn!(
    fn run_mag_sq_q15(x: &[i16], y: &mut [i16]) => mag_sq_q15
);

impl MagSq<CQ15> for Simd {
    fn mag_sq(&self, input: &[CQ15], output: &mut [Q15]) -> Result<()> {
        check_len(input.len(), output.len())?;
        let x: &[i16] = bytemuck::cast_slice(input);
        let y: &mut [i16] = bytemuck::cast_slice_mut(output);
        run_mag_sq_q15(x, y);
        Ok(())
    }
}

/// `sqrt(re*re + im*im)` of one vector of `2 l` interleaved floats into `l` outputs. The square
/// root of IEEE 754 is correctly rounded on every level, like `libm::sqrtf` of the scalar, so
/// the result is bit-exact; the sum is the one of [`mag_sq_vector`] (no fused multiply-add).
#[inline(always)]
fn mag_vector<S: SimdToken>(simd: S, i: &[f32], o: &mut [f32]) {
    let l = S::f32s::LEN;
    let (a, b) = i.split_at(l);
    let a = S::f32s::from_slice(simd, a);
    let b = S::f32s::from_slice(simd, b);
    let (sa, sb) = (a * a, b * b);
    (sa.unzip_low(sb) + sa.unzip_high(sb)).sqrt().store_slice(o);
}

/// `sqrt(re*re + im*im)` of `input` (interleaved floats) into `out`, bit-exact with the
/// scalar.
#[inline(always)]
fn mag_f32<S: SimdToken>(simd: S, input: &[f32], out: &mut [f32]) {
    let (input, out) = vectors!(input, out, S::f32s::LEN, |i, o| {
        mag_vector(simd, i, o);
    });
    for (o, x) in out.iter_mut().zip(input.chunks_exact(2)) {
        if let [re, im] = *x {
            *o = sdrk_core::num::sqrt_f32(re * re + im * im);
        }
    }
}

impl Mag<C32> for Simd {
    fn mag(&self, input: &[C32], output: &mut [f32]) -> Result<()> {
        check_len(input.len(), output.len())?;
        let input: &[f32] = bytemuck::cast_slice(input);
        dispatch!(simd => mag_f32(simd, input, output));
        Ok(())
    }
}

/// The rounded integer square root of the sum of squares of one vector of Q15 samples, at most
/// 32767: the smallest `y` with `y (y + 1) >= re*re + im*im`, which is `r + 1` exactly where
/// `s - r*r > r` for the floor root `r` (the rule of the scalar), because `y (y + 1) >= s`
/// holds from `r + 1` on exactly when `s > r (r + 1)`.
///
/// The sum is limited to `2^30` first (the root of anything above it saturates anyway), which
/// makes it a non-negative `i32` and `y (y + 1)` fit `i32`. The single-precision root of the
/// (rounded) sum plus one half, truncated, is within one of `y`: the error of the two roundings
/// and of the addition is below 0.01 where the root is below 32768, and the estimate differs
/// from the exact root plus one half by less than that, so it can only miss when that value is
/// within 0.01 of an integer. The two comparisons step the estimate to `y`. The exhaustive test
/// over all 2^32 raw pairs (`tests/spectrum_mag.rs`) confirms the bound.
#[inline(always)]
fn root_q15<S: SimdToken>(simd: S, s: &[i16]) -> S::i32s {
    let x: S::i32s = S::i16s::from_slice(simd, s).bitcast();
    let re = (x << 16u32) >> 16u32;
    let im = x >> 16u32;
    // `2^31` (both parts `-32768`) is `i32::MIN` as a signed lane: the unsigned minimum fixes it.
    let sum: S::u32s = (re * re + im * im).bitcast();
    let sum: S::i32s = sum.min(S::u32s::splat(simd, 1 << 30)).bitcast();
    let y = (sum.to_float::<S::f32s>().sqrt() + 0.5).to_int::<S::i32s>();
    // Too small where `y (y + 1) < s`, too large where `(y - 1) y >= s`.
    let up = (y * (y + 1)).simd_lt(sum).to_vector();
    let down = ((y - 1) * y).simd_ge(sum).to_vector();
    // The masks are -1 where true. `y - 1` for `s = 0` is -1 and `down` fires: the maximum
    // restores 0.
    (y - up + down)
        .max(S::i32s::splat(simd, 0))
        .min(S::i32s::splat(simd, 32767))
}

/// `mag` of one vector of `n` Q15 samples (`2 n` values) into `n` outputs.
#[inline(always)]
fn mag_q15_vector<S: SimdToken>(simd: S, i: &[i16], o: &mut [i16]) {
    let (a, b) = i.split_at(S::i16s::LEN);
    let packed: S::i16s = root_q15::<S>(simd, a).narrow(root_q15::<S>(simd, b));
    packed.store_slice(o);
}

/// The rounded root of the sum of squares for Q15 samples, bit-exact with the scalar.
#[inline(always)]
fn mag_q15<S: SimdToken>(simd: S, input: &[i16], out: &mut [i16]) {
    let done = mag_q15_level(simd, input, out);
    let (Some(input), Some(out)) = (input.get(2 * done..), out.get_mut(done..)) else {
        return;
    };
    let (input, out) = vectors!(input, out, S::i16s::LEN, |i, o| {
        mag_q15_vector(simd, i, o);
    });
    for (o, x) in out.iter_mut().zip(input.chunks_exact(2)) {
        if let [re, im] = *x {
            let s = (i64::from(re) * i64::from(re) + i64::from(im) * i64::from(im)) as u64;
            let r = sdrk_core::num::isqrt_u64(s);
            *o = (r + u64::from(s - r * r > r)).min(32767) as i16;
        }
    }
}

/// The level-specific path of `mag` `CQ15` for the current level, if there is one: returns the
/// number of leading samples done.
#[inline(always)]
fn mag_q15_level<S: SimdToken>(simd: S, input: &[i16], out: &mut [i16]) -> usize {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::spectrum::mag_q15_avx512(t, input, out);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::spectrum::mag_q15_avx2(t, input, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::spectrum::mag_q15_sse4_2(t, input, out);
        }
        if let Some(t) = crate::level::sse2_only(level) {
            return crate::x86::spectrum::mag_q15_sse2(t, input, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::spectrum::mag_q15(t, input, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::spectrum::mag_q15(t, input, out);
    }
    let _ = (level, input, out);
    0
}

impl Mag<CQ15> for Simd {
    fn mag(&self, input: &[CQ15], output: &mut [Q15]) -> Result<()> {
        check_len(input.len(), output.len())?;
        let x: &[i16] = bytemuck::cast_slice(input);
        let y: &mut [i16] = bytemuck::cast_slice_mut(output);
        dispatch!(simd => mag_q15(simd, x, y));
        Ok(())
    }
}

/// `x * w` per component of `input` (interleaved floats) with one weight per sample.
#[inline(always)]
fn window_f32<S: SimdToken>(simd: S, input: &[f32], out: &mut [f32], w: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    let (input, out, w) = {
        let done = match simd.level().as_neon() {
            Some(t) => crate::aarch64::spectrum::window_f32(t, input, out, w),
            None => 0,
        };
        let (Some(input), Some(out), Some(w)) = (
            input.get(2 * done..),
            out.get_mut(2 * done..),
            w.get(done..),
        ) else {
            return;
        };
        (input, out, w)
    };
    // Blocks of `WINDOW_UNROLL` vectors of weights (an inner loop of constant length, which the
    // compiler writes out on every level), then the scalar tail, which the compiler vectorizes.
    // A second vector loop for the rest would double the body and exceed the stack frame the
    // lint allows.
    let l = S::f32s::LEN;
    let block = WINDOW_UNROLL * l;
    let n = out.len().min(input.len()).min(2 * w.len()) / (2 * block);
    let (vi, ri) = input.split_at(2 * block * n);
    let (vo, ro) = out.split_at_mut(2 * block * n);
    let (vw, rw) = w.split_at(block * n);
    for ((i, o), w) in vi
        .chunks_exact(2 * block)
        .zip(vo.chunks_exact_mut(2 * block))
        .zip(vw.chunks_exact(block))
    {
        for ((i, o), w) in i
            .chunks_exact(2 * l)
            .zip(o.chunks_exact_mut(2 * l))
            .zip(w.chunks_exact(l))
        {
            let w = S::f32s::from_slice(simd, w);
            // `[w0, w0, w1, w1, ...]` and the upper half of the same.
            let (wa, wb) = w.interleave(w);
            let (i0, i1) = i.split_at(l);
            let (o0, o1) = o.split_at_mut(l);
            (S::f32s::from_slice(simd, i0) * wa).store_slice(o0);
            (S::f32s::from_slice(simd, i1) * wb).store_slice(o1);
        }
    }
    for ((o, x), &w) in ro
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(ri.as_chunks::<2>().0)
        .zip(rw)
    {
        let ([o0, o1], [re, im]) = (o, *x);
        (*o0, *o1) = (re * w, im * w);
    }
}

impl Window<C32> for Simd {
    fn window(&self, input: &[C32], output: &mut [C32], w: &[f32]) -> Result<()> {
        check_len(input.len(), output.len())?;
        check_len(input.len(), w.len())?;
        let input: &[f32] = bytemuck::cast_slice(input);
        let output: &mut [f32] = bytemuck::cast_slice_mut(output);
        dispatch!(simd => window_f32(simd, input, output, w));
        Ok(())
    }
}

/// `q15_mul(x, w) = sat16((x w + 2^14) >> 15)` of one vector of values and one of weights.
#[inline(always)]
fn q15_mul_vector<S: SimdToken>(simd: S, x: S::i16s, w: S::i16s) -> S::i16s {
    let (x0, x1) = x.widen();
    let (w0, w1) = w.widen();
    let half = S::i32s::splat(simd, 1 << 14);
    let p0 = (x0 * w0 + half) >> 15u32;
    let p1 = (x1 * w1 + half) >> 15u32;
    // Only `(-32768)^2` leaves the range: 32768 saturates to 32767.
    p0.saturating_narrow(p1)
}

/// `q15_mul` per component of `input` (interleaved Q15 values) with one weight per sample,
/// bit-exact with the scalar.
#[inline(always)]
fn window_q15<S: SimdToken>(simd: S, input: &[i16], out: &mut [i16], w: &[i16]) {
    let done = window_q15_level(simd, input, out, w);
    let (Some(input), Some(out), Some(w)) = (
        input.get(2 * done..),
        out.get_mut(2 * done..),
        w.get(done..),
    ) else {
        return;
    };
    // The generic code serves the tails of the level paths and the levels without one, so it
    // runs one step at a time.
    let l = S::i16s::LEN;
    let n = out.len().min(input.len()).min(2 * w.len()) / (2 * l);
    let (vi, ri) = input.split_at(2 * l * n);
    let (vo, ro) = out.split_at_mut(2 * l * n);
    let (vw, rw) = w.split_at(l * n);
    for ((i, o), w) in vi
        .chunks_exact(2 * l)
        .zip(vo.chunks_exact_mut(2 * l))
        .zip(vw.chunks_exact(l))
    {
        let w = S::i16s::from_slice(simd, w);
        let (wa, wb) = w.interleave(w);
        let (i0, i1) = i.split_at(l);
        let (o0, o1) = o.split_at_mut(l);
        q15_mul_vector(simd, S::i16s::from_slice(simd, i0), wa).store_slice(o0);
        q15_mul_vector(simd, S::i16s::from_slice(simd, i1), wb).store_slice(o1);
    }
    for ((o, x), &w) in ro
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(ri.as_chunks::<2>().0)
        .zip(rw)
    {
        let ([o0, o1], [re, im]) = (o, *x);
        let mul = |x: i16| ((i32::from(x) * i32::from(w) + (1 << 14)) >> 15).min(32767) as i16;
        (*o0, *o1) = (mul(re), mul(im));
    }
}

/// The level-specific path of `window` `CQ15` for the current level, if there is one: returns
/// the number of leading samples done.
#[inline(always)]
fn window_q15_level<S: SimdToken>(simd: S, input: &[i16], out: &mut [i16], w: &[i16]) -> usize {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::spectrum::window_q15_avx512(t, input, out, w);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::spectrum::window_q15_avx2(t, input, out, w);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::spectrum::window_q15_sse4_2(t, input, out, w);
        }
        if let Some(t) = crate::level::sse2_only(level) {
            return crate::x86::spectrum::window_q15_sse2(t, input, out, w);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::spectrum::window_q15(t, input, out, w);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::spectrum::window_q15(t, input, out, w);
    }
    let _ = (level, input, out, w);
    0
}

impl Window<CQ15> for Simd {
    fn window(&self, input: &[CQ15], output: &mut [CQ15], w: &[Q15]) -> Result<()> {
        check_len(input.len(), output.len())?;
        check_len(input.len(), w.len())?;
        let input: &[i16] = bytemuck::cast_slice(input);
        let output: &mut [i16] = bytemuck::cast_slice_mut(output);
        let w: &[i16] = bytemuck::cast_slice(w);
        dispatch!(simd => window_q15(simd, input, output, w));
        Ok(())
    }
}

/// Smallest linear power that `power_db` evaluates (the `FLOOR` of the scalar).
const FLOOR: f32 = 1e-20;

/// The scalar `power_db` of the scalar: `10 log10f(max(p, 1e-20)) + offset_db`.
#[inline(always)]
fn to_db(p: f32, offset_db: f32) -> f32 {
    let p = if p > FLOOR { p } else { FLOOR };
    10.0 * libm::log10f(p) + offset_db
}

/// `10 log10(max(p, 1e-20)) + offset` is the steps of `libm::log10f` (FreeBSD `e_log10f.c`) in
/// the same order and without fused multiply-add, so the vectors are bit-exact with the
/// scalar. After the floor every lane is a normal positive number or `+inf`, so of the special
/// cases of `log10f` only `+inf` remains (`log10f(1) = 0` is also what the general steps give).
///
/// The steps form one dependency chain of about 90 cycles (the division in its middle), longer
/// than the window of independent work the cores keep in flight, so the loops cut it up (see
/// [`Plan`]): blocks of [`PASS_VECS`] vectors in three passes over small buffers on the stack
/// (the reduction and the division, [`log10_reduce`]; the polynomial and the split of
/// `f - f^2/2`, [`log10_split`]; the sum of the five terms and the scale, [`log10_sum_db`]), or
/// a software pipeline that reduces the next vector while it finishes the current one. The
/// operations of each vector and their order stay those of one pass, so the bits are the same.
const PASS_VECS: usize = 4;

/// The longest block of the passes: [`PASS_VECS`] vectors of 16 `f32` (AVX-512).
const PASS_BUF: usize = 64;

/// A buffer of the passes.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct PassBuf([f32; PASS_BUF]);

/// The first steps of `log10f` on one vector of powers: the floor, the reduction of `x` to
/// `2^k (1 + f)` and the quotient `s = f / (2 + f)`. Returns `(s, f, dk)` with `dk = k` as
/// `f32`; with `inf`, `dk` is `+inf` where `x` is, which makes the sum of [`log10_sum_db`]
/// `+inf` there (`f`, `s`, `lo` and `hi` are 0 in those lanes, so every other term is 0), as
/// `log10f(+inf)`; `10 y + offset` is then what the scalar computes from `+inf`.
#[inline(always)]
fn log10_reduce<S: SimdToken>(simd: S, p: S::f32s, inf: bool) -> (S::f32s, S::f32s, S::f32s) {
    let floor = S::f32s::splat(simd, FLOOR);
    // `p > FLOOR ? p : FLOOR`: NaN takes the floor too. On x86 that is `maxps(p, FLOOR)`, which
    // returns its second operand where either is NaN (the scalar level uses `f32::max`, which
    // returns the operand that is not NaN); elsewhere the maximum may return NaN.
    // On wasm32 that is `f32x4.pmax(FLOOR, p)` (`FLOOR < p ? p : FLOOR`, one `maxps` in
    // Cranelift's code instead of the compare and `vpblendvb` of the select).
    #[cfg(target_arch = "x86_64")]
    let x = p.max(floor);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let x = wasm_max_floor(simd, p, floor);
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let x = p.simd_gt(floor).select(p, floor);
    // Reduce `x` to `2^k m` with `m` in `[sqrt(2)/2, sqrt(2))`. `log10f` forms
    // `ix = bits(x) + (0x3f800000 - 0x3f3504f3)`, `k = (ix >> 23) - 0x7f` and
    // `m = (ix & 0x7fffff) + 0x3f3504f3`; with `ix - 0x3f800000 = bits(x) - 0x3f3504f3` the same
    // `k` is one arithmetic shift (`ix < 2^31`), and the low 23 bits are those of `ix`.
    let ix: S::i32s = x.bitcast::<S::i32s>() - 0x3f35_04f3;
    let k: S::i32s = ix >> 23u32;
    let m: S::f32s = ((ix & 0x007f_ffff) + 0x3f35_04f3).bitcast();
    // `f = m - 1` is exact (`m` is within a factor 2 of 1), so `f + 2` is `m + 1` rounded once:
    // the same bits, one step less on the way to the division.
    let f = m - 1.0;
    let s = f / (m + 1.0);
    let dk: S::f32s = k.to_float();
    let dk = if inf {
        let inf = S::f32s::splat(simd, f32::INFINITY);
        if cfg!(target_arch = "wasm32") {
            // `dk + (x == inf ? inf : 0)`: `+inf` where `x` is, `dk + 0 = dk` elsewhere (`dk`
            // is an integer, never `-0`); a `v128.and` and an addition instead of the
            // `vpblendvb` of the select in Cranelift's code.
            let m: S::f32s = (x.simd_eq(inf).to_vector().bitcast::<S::u32s>()
                & inf.bitcast::<S::u32s>())
            .bitcast();
            dk + m
        } else {
            x.simd_eq(inf).select(inf, dk)
        }
    } else {
        dk
    };
    (s, f, dk)
}

/// `FLOOR < p ? p : FLOOR` of every lane on wasm32: `f32x4.pmax(floor, p)` (NaN takes the
/// floor, as in the select of the other levels).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn wasm_max_floor<S: SimdToken>(simd: S, p: S::f32s, floor: S::f32s) -> S::f32s {
    let (pa, fa) = (p.as_slice(), floor.as_slice());
    if let (Ok(pa), Ok(fa)) = (<&[f32; 4]>::try_from(pa), <&[f32; 4]>::try_from(fa)) {
        // The lanes into `v128` and back: LLVM folds the moves, one `f32x4.pmax` remains.
        let (pv, fv) = (
            core::arch::wasm32::f32x4(pa[0], pa[1], pa[2], pa[3]),
            core::arch::wasm32::f32x4(fa[0], fa[1], fa[2], fa[3]),
        );
        let r = core::arch::wasm32::f32x4_pmax(fv, pv);
        let a: [f32; 4] = [
            core::arch::wasm32::f32x4_extract_lane::<0>(r),
            core::arch::wasm32::f32x4_extract_lane::<1>(r),
            core::arch::wasm32::f32x4_extract_lane::<2>(r),
            core::arch::wasm32::f32x4_extract_lane::<3>(r),
        ];
        return S::f32s::from_slice(simd, &a);
    }
    p.simd_gt(floor).select(p, floor)
}

/// The middle steps of `log10f` from [`log10_reduce`]: the polynomial and the split of
/// `f - f^2/2` into `hi + lo`. Returns `(lo, hi)`.
#[inline(always)]
fn log10_split<S: SimdToken>(s: S::f32s, f: S::f32s) -> (S::f32s, S::f32s) {
    // The constants of `libm::log10f` (FreeBSD `e_log10f.c`), by their bits.
    const LG1: f32 = f32::from_bits(0x3f2a_aaaa);
    const LG2: f32 = f32::from_bits(0x3ecc_ce13);
    const LG3: f32 = f32::from_bits(0x3e91_e9ee);
    const LG4: f32 = f32::from_bits(0x3e78_9e26);
    let z = s * s;
    let w = z * z;
    let t1 = w * (w * LG4 + LG2);
    let t2 = z * (w * LG3 + LG1);
    let r = t2 + t1;
    let hfsq = f * 0.5 * f;
    let hi: S::f32s = ((f - hfsq).bitcast::<S::u32s>() & 0xffff_f000).bitcast();
    let lo = f - hi - hfsq + s * (hfsq + r);
    (lo, hi)
}

/// The last steps: the sum of the five terms of `log10f`, then `10 y + offset`.
#[inline(always)]
fn log10_sum_db<S: SimdToken>(lo: S::f32s, hi: S::f32s, dk: S::f32s, offset: S::f32s) -> S::f32s {
    const IVLN10HI: f32 = f32::from_bits(0x3ede_6000);
    const IVLN10LO: f32 = f32::from_bits(0xb804_ead9);
    const LOG10_2HI: f32 = f32::from_bits(0x3e9a_2080);
    const LOG10_2LO: f32 = f32::from_bits(0x3554_27db);
    let y = dk * LOG10_2LO + (lo + hi) * IVLN10LO + lo * IVLN10HI + hi * IVLN10HI + dk * LOG10_2HI;
    y * 10.0 + offset
}

/// All steps after [`log10_reduce`].
#[inline(always)]
fn log10_finish<S: SimdToken>((s, f, dk): (S::f32s, S::f32s, S::f32s), offset: S::f32s) -> S::f32s {
    let (lo, hi) = log10_split::<S>(s, f);
    log10_sum_db::<S>(lo, hi, dk, offset)
}

/// How `power_db` runs the whole vectors of a level (simulated with `cargo measure power_db`,
/// cycles per sample on the two core models of each level; K-power_db-4).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Plan {
    /// Every vector in one pass (the targets without a plan of their own).
    OnePass,
    /// A software pipeline of two stages in registers: each iteration reduces vector `j + 1`
    /// first, then splits and sums vector `j` (`f32` at SSE4.2, both types at AVX-512 and on
    /// NEON). A third
    /// stage (sum `j`, split `j + 1`, reduce `j + 2`) simulated faster at SSE4.2 but costs one
    /// more instruction per vector (register moves), above the release limit against VOLK.
    TwoStage,
    /// Blocks of [`PASS_VECS`] vectors in three passes (`f32` at SSE2 and AVX2, `Q15` at SSE2,
    /// SSE4.2 and AVX2, `f32` at SIMD128: 22.5 / 16.8 against 25.1 / 17.4 cycles per
    /// vector of [`Plan::OnePass`] and 23.8 / 17.0 of [`Plan::TwoStage`] in Cranelift's code on
    /// `znver3` / `alderlake`).
    Passes,
}

/// The plan of `power_db` for the level of `simd` (`q15`: for `Q15` input).
#[inline(always)]
fn plan<S: SimdToken>(simd: S, q15: bool) -> Plan {
    let lanes = S::f32s::LEN;
    if cfg!(target_arch = "x86_64") {
        let passes = if q15 {
            lanes < 16
        } else {
            lanes == 8 || crate::level::is_sse2_baseline(simd)
        };
        if passes { Plan::Passes } else { Plan::TwoStage }
    } else if cfg!(target_arch = "aarch64") {
        Plan::TwoStage
    } else if cfg!(target_arch = "wasm32") && !q15 {
        Plan::Passes
    } else {
        Plan::OnePass
    }
}

/// The second and third passes over the buffers of a block: `lo` and `hi` in place of `s` and
/// `f`, then the sum and the scale into `out` (as long as the block).
#[inline(always)]
fn db_passes<S: SimdToken>(
    simd: S,
    [sb, fb, kb]: &mut [PassBuf; 3],
    out: &mut [f32],
    offset: S::f32s,
) {
    let l = S::f32s::LEN;
    let load = |x: &[f32]| S::f32s::from_slice(simd, x);
    let b = out.len();
    let (sb, fb, kb) = (
        sb.0.split_at_mut(b).0,
        fb.0.split_at_mut(b).0,
        kb.0.split_at(b).0,
    );
    for (s, f) in sb.chunks_exact_mut(l).zip(fb.chunks_exact_mut(l)) {
        let (lo, hi) = log10_split::<S>(load(s), load(f));
        lo.store_slice(s);
        hi.store_slice(f);
    }
    let bufs = sb
        .chunks_exact(l)
        .zip(fb.chunks_exact(l))
        .zip(kb.chunks_exact(l));
    for (o, ((lo, hi), k)) in out.chunks_exact_mut(l).zip(bufs) {
        log10_sum_db::<S>(load(lo), load(hi), load(k), offset).store_slice(o);
    }
}

/// The chunks of `l` values of the buffers of the first pass, up to `len`.
#[inline(always)]
fn pass_chunks(
    [sb, fb, kb]: &mut [PassBuf; 3],
    len: usize,
    l: usize,
) -> impl Iterator<Item = ((&mut [f32], &mut [f32]), &mut [f32])> {
    let (sb, fb, kb) = (
        sb.0.split_at_mut(len).0,
        fb.0.split_at_mut(len).0,
        kb.0.split_at_mut(len).0,
    );
    sb.chunks_exact_mut(l)
        .zip(fb.chunks_exact_mut(l))
        .zip(kb.chunks_exact_mut(l))
}

/// Stores the result of [`log10_reduce`] into the chunks of the buffers.
#[inline(always)]
fn store_reduced<S: SimdToken>(
    ((sb, fb), kb): ((&mut [f32], &mut [f32]), &mut [f32]),
    (s, f, k): (S::f32s, S::f32s, S::f32s),
) {
    s.store_slice(sb);
    f.store_slice(fb);
    k.store_slice(kb);
}

/// [`Plan::TwoStage`] over the whole vectors of `input` and `out` (at least one).
#[inline(always)]
fn db_two_stage<S: SimdToken>(simd: S, input: &[f32], out: &mut [f32], offset: S::f32s) {
    let l = S::f32s::LEN;
    let (head, rest) = input.split_at(l);
    let mut reduced = log10_reduce(simd, S::f32s::from_slice(simd, head), true);
    let n = out.len();
    let (body, last) = out.split_at_mut(n - l);
    for (i, o) in rest.chunks_exact(l).zip(body.chunks_exact_mut(l)) {
        let next = log10_reduce(simd, S::f32s::from_slice(simd, i), true);
        log10_finish::<S>(reduced, offset).store_slice(o);
        reduced = next;
    }
    log10_finish::<S>(reduced, offset).store_slice(last);
}

/// `power_db` of linear powers in `f32`: the whole vectors by the [`Plan`] of the level, then
/// the scalar tail.
#[allow(
    clippy::large_stack_frames,
    reason = "the lint counts the temporaries of the inlined vector steps before optimization; \
              the buffers of the passes are three arrays of 64 `f32` (768 bytes)"
)]
#[inline(always)]
fn power_db_f32<S: SimdToken>(simd: S, input: &[f32], out: &mut [f32], offset_db: f32) {
    let l = S::f32s::LEN;
    let offset = S::f32s::splat(simd, offset_db);
    let n = out.len().min(input.len());
    let plan = plan(simd, false);
    let block = PASS_VECS * l;
    let blocked = if plan == Plan::Passes {
        n - n % block
    } else {
        0
    };
    let (bi, ri) = input.split_at(blocked);
    let (bo, ro) = out.split_at_mut(bi.len());
    let mut bufs = [PassBuf([0.0; PASS_BUF]); 3];
    for (i, o) in bi.chunks_exact(block).zip(bo.chunks_exact_mut(block)) {
        for (i, b) in i.chunks_exact(l).zip(pass_chunks(&mut bufs, block, l)) {
            let reduced = log10_reduce(simd, S::f32s::from_slice(simd, i), true);
            store_reduced::<S>(b, reduced);
        }
        db_passes(simd, &mut bufs, o, offset);
    }
    let nv = ri.len().min(ro.len()) / l * l;
    let (vi, ri) = ri.split_at(nv);
    let (vo, ro) = ro.split_at_mut(nv);
    if plan == Plan::TwoStage && nv > 0 {
        db_two_stage(simd, vi, vo, offset);
    } else {
        for (i, o) in vi.chunks_exact(l).zip(vo.chunks_exact_mut(l)) {
            let reduced = log10_reduce(simd, S::f32s::from_slice(simd, i), true);
            log10_finish::<S>(reduced, offset).store_slice(o);
        }
    }
    for (o, &p) in ro.iter_mut().zip(ri) {
        *o = to_db(p, offset_db);
    }
}

impl PowerDb<f32> for Simd {
    fn power_db(&self, input: &[f32], output: &mut [f32], offset_db: f32) -> Result<()> {
        check_len(input.len(), output.len())?;
        dispatch!(simd => power_db_f32(simd, input, output, offset_db));
        Ok(())
    }
}

/// The powers `raw / 32768` (exact in `f32`) of a vector of `Q15` values, in two vectors.
#[inline(always)]
fn q15_powers<S: SimdToken>(simd: S, i: &[i16]) -> (S::f32s, S::f32s) {
    let (a, b) = S::i16s::from_slice(simd, i).widen();
    let scale = 1.0 / 32768.0;
    (
        a.to_float::<S::f32s>() * scale,
        b.to_float::<S::f32s>() * scale,
    )
}

/// `power_db` of Q15 powers, by the [`Plan`] of the level (a block of [`PASS_VECS`] vectors of
/// `f32` is a whole number of vectors of `i16`). A `Q15` power is below 1, so the case `+inf`
/// cannot occur.
#[allow(
    clippy::large_stack_frames,
    reason = "the lint counts the temporaries of the inlined vector steps before optimization; \
              the buffers of the passes are three arrays of 64 `f32` (768 bytes)"
)]
#[inline(always)]
fn power_db_q15<S: SimdToken>(simd: S, input: &[i16], out: &mut [f32], offset_db: f32) {
    let l = S::i16s::LEN;
    let h = l / 2;
    let offset = S::f32s::splat(simd, offset_db);
    let n = out.len().min(input.len());
    let block = PASS_VECS * h;
    let plan = plan(simd, true);
    let blocked = if plan == Plan::Passes {
        n - n % block
    } else {
        0
    };
    let (bi, ri) = input.split_at(blocked);
    let (bo, ro) = out.split_at_mut(bi.len());
    let mut bufs = [PassBuf([0.0; PASS_BUF]); 3];
    for (i, o) in bi.chunks_exact(block).zip(bo.chunks_exact_mut(block)) {
        for (i, ((s, f), k)) in i.chunks_exact(l).zip(pass_chunks(&mut bufs, block, l)) {
            let (a, b) = q15_powers(simd, i);
            let ((s0, s1), (f0, f1), (k0, k1)) =
                (s.split_at_mut(h), f.split_at_mut(h), k.split_at_mut(h));
            store_reduced::<S>(((s0, f0), k0), log10_reduce(simd, a, false));
            store_reduced::<S>(((s1, f1), k1), log10_reduce(simd, b, false));
        }
        db_passes(simd, &mut bufs, o, offset);
    }
    let nv = ri.len().min(ro.len()) / l * l;
    let (vi, ri) = ri.split_at(nv);
    let (vo, ro) = ro.split_at_mut(nv);
    if plan == Plan::TwoStage && nv > 0 {
        let (head, rest) = vi.split_at(l);
        let (a, b) = q15_powers(simd, head);
        let mut reduced = (log10_reduce(simd, a, false), log10_reduce(simd, b, false));
        let (body, last) = vo.split_at_mut(nv - l);
        for (i, o) in rest.chunks_exact(l).zip(body.chunks_exact_mut(l)) {
            let (a, b) = q15_powers(simd, i);
            let next = (log10_reduce(simd, a, false), log10_reduce(simd, b, false));
            let (o0, o1) = o.split_at_mut(h);
            log10_finish::<S>(reduced.0, offset).store_slice(o0);
            log10_finish::<S>(reduced.1, offset).store_slice(o1);
            reduced = next;
        }
        let (o0, o1) = last.split_at_mut(h);
        log10_finish::<S>(reduced.0, offset).store_slice(o0);
        log10_finish::<S>(reduced.1, offset).store_slice(o1);
    } else {
        for (i, o) in vi.chunks_exact(l).zip(vo.chunks_exact_mut(l)) {
            let (a, b) = q15_powers(simd, i);
            let (o0, o1) = o.split_at_mut(h);
            log10_finish::<S>(log10_reduce(simd, a, false), offset).store_slice(o0);
            log10_finish::<S>(log10_reduce(simd, b, false), offset).store_slice(o1);
        }
    }
    for (o, &p) in ro.iter_mut().zip(ri) {
        *o = to_db(f32::from(p) / 32768.0, offset_db);
    }
}

impl PowerDb<Q15> for Simd {
    fn power_db(&self, input: &[Q15], output: &mut [f32], offset_db: f32) -> Result<()> {
        check_len(input.len(), output.len())?;
        let input: &[i16] = bytemuck::cast_slice(input);
        dispatch!(simd => power_db_q15(simd, input, output, offset_db));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{mag_q15_level, mag_sq_f32_level, mag_sq_q15_level, window_q15_level};
    use crate::level::{dispatch, name};

    #[test]
    fn the_window_path_of_the_current_level_runs_on_all_whole_steps() {
        let step = match name() {
            "avx512" => 32,
            "avx2" => 16,
            "sse4.2" | "sse2" | "neon" | "simd128" => 8,
            _ => 0,
        };
        // `q15_mul(1000, 16384)` is 500.
        let input = [1000i16; 2 * 300];
        let w = [16384i16; 300];
        for n in 0..=300 {
            let mut out = [0i16; 2 * 300];
            let ((x, _), (y, _)) = (input.split_at(2 * n), out.split_at_mut(2 * n));
            let done = dispatch!(simd => window_q15_level(simd, x, y, &w[..n]));
            assert_eq!(done, n.checked_rem(step).map_or(0, |r| n - r), "n {n}");
            assert!(y.iter().take(2 * done).all(|&v| v == 500), "n {n}");
            assert!(y.iter().skip(2 * done).all(|&v| v == 0), "n {n}");
        }
    }

    /// The samples per step of the level-specific path of `mag` `CQ15` at `level`, `0` where the
    /// level has none (`mag` `C32` has none on any level).
    fn mag_steps(level: &str) -> usize {
        match level {
            "avx512" | "avx2" => 16,
            "sse4.2" | "sse2" | "neon" | "simd128" => 8,
            _ => 0,
        }
    }

    #[test]
    fn the_mag_path_of_the_current_level_runs_on_all_whole_steps() {
        let step = mag_steps(name());
        // `(1000, 1000)` has the magnitude 1414.2, rounded 1414.
        let input = [1000i16; 2 * 300];
        for n in 0..=300 {
            let mut out = [0i16; 300];
            let ((x, _), (y, _)) = (input.split_at(2 * n), out.split_at_mut(n));
            let done = dispatch!(simd => mag_q15_level(simd, x, y));
            assert_eq!(done, n.checked_rem(step).map_or(0, |r| n - r), "n {n}");
            assert!(y.iter().take(done).all(|&v| v == 1414), "n {n}");
        }
    }

    /// The samples per step of the level-specific paths of `C32` and `CQ15` at `level`, `0` where
    /// the level has none.
    fn steps(level: &str) -> (usize, usize) {
        match level {
            // `C32` at AVX-512 (K-mag_sq-4): the 256-bit form of `mag_sq_f32_avx512`.
            "avx512" | "avx2" | "neon" => (8, 16),
            "sse4.2" | "sse2" => (0, 8),
            "simd128" => (4, 8),
            _ => (0, 0),
        }
    }

    #[test]
    fn the_path_of_the_current_level_runs_on_all_whole_steps() {
        let (f32_step, q15_step) = steps(name());
        let input_f32 = [0.5f32; 2 * 300];
        let input_q15 = [1000i16; 2 * 300];
        for n in 0..=300 {
            let (mut out_f32, mut out_q15) = ([0f32; 300], [0i16; 300]);
            let ((xf, _), (yf, _)) = (input_f32.split_at(2 * n), out_f32.split_at_mut(n));
            let ((xq, _), (yq, _)) = (input_q15.split_at(2 * n), out_q15.split_at_mut(n));
            let done = dispatch!(simd => mag_sq_f32_level(simd, xf, yf));
            assert_eq!(
                done,
                n.checked_rem(f32_step).map_or(0, |r| n - r),
                "C32, n {n}"
            );
            assert!(yf.iter().take(done).all(|&v| v == 0.5), "C32, n {n}");
            let done = dispatch!(simd => mag_sq_q15_level(simd, xq, yq));
            assert_eq!(
                done,
                n.checked_rem(q15_step).map_or(0, |r| n - r),
                "CQ15, n {n}"
            );
            assert!(yq.iter().take(done).all(|&v| v == 61), "CQ15, n {n}");
        }
    }
}
