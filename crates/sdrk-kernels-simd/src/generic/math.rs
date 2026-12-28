//! `add`, `add_real`, `mul`, `mul_real`, `interleave` and `deinterleave`, with the bits of the
//! scalar except `mul` `C32` at AVX2, AVX-512 and NEON, which fuse one product of each part
//! (K-mul-4).
//!
//! `C32` and `f32`: the sum and the product of every float in generic code (one operation per
//! float, no fused operation, so NaN, infinities, `-0` and denormals give the bits of the
//! scalar). The complex product of SSE2 and SIMD128 loads the two operands deinterleaved (the
//! [`Split`] of `rotate`, the zips of the token) and computes `ar br - ai bi` and `ar bi + ai br`
//! as two multiplications and one subtraction or addition each; NEON loads them deinterleaved
//! with `ld2` and stores with `st2`. SSE4.2 and AVX2 multiply the interleaved pairs instead:
//! `(ar, ar) (br, bi)` and `(ai, ai) (bi, br)` with `vmovsldup`, `vmovshdup` and `vpermilps`, then
//! `addsubps` (SSE4.2, the same products and sums in the same operand order, one rounding each)
//! or `vfmaddsub` of the first with the rounded second (AVX2); AVX-512 runs the AVX2 form in
//! 256-bit vectors (K-mul-5). SSE4.2, AVX2, AVX-512 and NEON run the whole steps in the unrolled
//! groups of `blocks3`.
//!
//! `Q15`, sums: `saturating_add` of the token (`paddsw`, `sqadd`, `i16x8.add_sat_s`).
//!
//! Sums and products other than the `C32` product run in `whole_zip` (K-add-2, K-mul-7): groups of
//! eight vectors, single vectors and an overlapping last vector; NEON stores each pair of vectors
//! of the sums and real products with one `st1` of two registers.
//!
//! `Q15`, products of real streams: the rounding high multiplication (`pmulhrsw`, `sqrdmulh`,
//! `i16x8.q15mulr_sat`) as in `scale`; `pmulhrsw` wraps `-32768 * -32768` to `-32768`, which is
//! the only lane that gives `0x8000`, so a compare and an exclusive or (a masked blend on
//! AVX-512) turn it into `32767`. SSE2 has no rounding high multiplication and computes `q15_mul`
//! in six SSE2 instructions (`crate::util::q15_mul_sse2!`: `pmulhw`, `pmullw`, `psrlw`, `pavgw`
//! and two saturating `paddsw`, so no fix-up; K-mul-8).
//!
//! `CQ15` complex product, whose sums of two products reach 2^31:
//!
//! - x86 (SSE2, SSE4.2 and AVX2; AVX-512 runs the AVX2 path): `pmaddwd` on the `(I, Q)` pairs.
//!   With `a = (ar, ai)` and `b = (br, bi)`, `pmaddwd(a, (br, !bi))` is
//!   `ar br - ai bi - ai` (`!bi = -bi - 1` cannot overflow where `-bi` can), so adding `ai` gives
//!   the real part; the sum wraps modulo 2^32 but the result is in range, so it is exact.
//!   `pmaddwd(a, (bi, br))` is the imaginary part; it overflows only when all four values are
//!   `-32768` (the sum 2^31 wraps to `i32::MIN`, a value no other input gives), which a compare
//!   after the sum turns into `32767` after the pack. The rounding term, the shift by 15 and
//!   `packssdw` are `round_shift` and `sat16`; `pshufb` interleaves the packed parts. SSE2 swaps
//!   the halves of the pairs with `pshuflw` and `pshufhw` and interleaves with `psrldq` and
//!   `punpcklwd` instead of the two `pshufb`.
//! - NEON: `ld2`, the widening `smull`/`smlsl`, a saturating `sqadd` for the imaginary part
//!   (the sum 2^31 saturates to a value that `sat16` clamps the same), `sqrshrn` (the rounding
//!   shift with saturation) and `st2`.
//! - SIMD128 (K-mul-7): the form of x86 with `i32x4.dot_i16x8_s`
//!   (`pmaddwd`), `i32x4.eq`, `i16x8.narrow_i32x4_s` (`packssdw`) and shuffles; eight samples per
//!   step, the parts of two vectors narrowed together and interleaved by the shuffles that
//!   Cranelift lowers to `punpcklwd` / `punpckhwd`.
//!
//! `interleave` and `deinterleave`: the paths of `split_x86`, `split_neon` and `split_wasm` do the
//! whole call (an overlapping last step; calls shorter than one step run the plain loops of the
//! scalar) on every level. With one stream absent the zips and unzips of the token run, and
//! the rest of the call the plain loops of the scalar, inside the dispatched function.
//!
//! The element-wise sums and products and the entries of `interleave` and `deinterleave` are
//! `#[inline]` down to the level paths, and the dispatched function does the whole call: a SIMD
//! path must be at least as fast as the scalar in simulated cycles on both core models of its
//! level (R013), and the scalar's loop is inlined into its caller.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use fearless_simd::i16x8;
use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::math::{Add, AddReal, Interleave, Mul, MulReal};
use sdrk_core::kernels::mix::{Nco, Oscillate};
use sdrk_core::{C32, CQ15, Q15, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::generic::mix::{Portable, Split};
use crate::generic::table::nco_f32;
use crate::level::dispatch_fn;
use crate::util::check_len;

/// The three lengths of an element-wise call must be equal.
#[inline(always)]
fn check3(a: usize, b: usize, out: usize) -> Result<()> {
    check_len(a, b)?;
    check_len(a, out)
}

// f32 sums and products (also the components of C32 sums) and Q15 sums

/// A whole element-wise call `out[i] = f(a[i], b[i])` of `l` lanes per vector (`group` does `g`
/// vectors, `vector` one, `scalar` one value): groups of `g` vectors (8, or 32 for the `Q15` sums
/// on x86, K-add-3) with constant offsets from one index, single vectors, and a last vector that
/// overlaps the one before it where the length is not a multiple of `l` (the values it writes again
/// are the same: `out` cannot alias the inputs); calls shorter than one vector run `scalar`, value
/// for value as the scalar. The whole call runs here, so the remainder costs a few compares instead
/// of a loop of its own (K-add-2: the fixed cost per call decided whether the path beat the
/// scalar's loop in simulated cycles).
#[allow(
    clippy::large_stack_frames,
    reason = "the lint counts the slices and closures of the inlined body before optimization; \
              the loops keep them in registers"
)]
#[inline(always)]
pub(crate) fn whole_zip<E: Copy>(
    l: usize,
    g: usize,
    a: &[E],
    b: &[E],
    out: &mut [E],
    group: impl Fn(&[E], &[E], &mut [E]),
    vector: impl Fn(&[E], &[E], &mut [E]),
    scalar: impl Fn(E, E) -> E,
) {
    let n = out.len().min(a.len()).min(b.len());
    let ((a, _), (b, _), (out, _)) = (a.split_at(n), b.split_at(n), out.split_at_mut(n));
    if n < l {
        for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *o = scalar(x, y);
        }
        return;
    }
    let step = g * l;
    let g = n / step * step;
    let k = n / l * l;
    {
        let ((ag, ar), (bg, br), (og, or)) = (a.split_at(g), b.split_at(g), out.split_at_mut(g));
        // On wasm32 the groups run in the loop of `groups3`, whose offsets fold into the loads
        // and stores (the vectors of the token are 4, 8 or 16 lanes there).
        let wasm = cfg!(target_arch = "wasm32")
            && match step {
                16 => {
                    crate::util::groups3::<_, _, _, 16, 16, 16>(ag, bg, og, |a, b, o| {
                        group(a, b, o);
                    });
                    true
                }
                32 => {
                    crate::util::groups3::<_, _, _, 32, 32, 32>(ag, bg, og, |a, b, o| {
                        group(a, b, o);
                    });
                    true
                }
                64 => {
                    crate::util::groups3::<_, _, _, 64, 64, 64>(ag, bg, og, |a, b, o| {
                        group(a, b, o);
                    });
                    true
                }
                _ => false,
            };
        if !wasm {
            for ((a, b), o) in ag
                .chunks_exact(step)
                .zip(bg.chunks_exact(step))
                .zip(og.chunks_exact_mut(step))
            {
                group(a, b, o);
            }
        }
        let ((ar, _), (br, _), (or, _)) = (
            ar.split_at(k - g),
            br.split_at(k - g),
            or.split_at_mut(k - g),
        );
        for ((a, b), o) in ar
            .chunks_exact(l)
            .zip(br.chunks_exact(l))
            .zip(or.chunks_exact_mut(l))
        {
            vector(a, b, o);
        }
    }
    if k < n {
        let ((_, a), (_, b), (_, o)) = (
            a.split_at(n - l),
            b.split_at(n - l),
            out.split_at_mut(n - l),
        );
        vector(a, b, o);
    }
}

/// [`whole_zip`] with the vectors of the token: a group is `g` single vectors.
#[inline(always)]
pub(crate) fn whole_zip_token<E: Copy>(
    l: usize,
    g: usize,
    a: &[E],
    b: &[E],
    out: &mut [E],
    vector: impl Fn(&[E], &[E], &mut [E]),
    scalar: impl Fn(E, E) -> E,
) {
    whole_zip(
        l,
        g,
        a,
        b,
        out,
        |a, b, o| {
            for ((a, b), o) in a
                .chunks_exact(l)
                .zip(b.chunks_exact(l))
                .zip(o.chunks_exact_mut(l))
            {
                vector(a, b, o);
            }
        },
        &vector,
        scalar,
    );
}

/// `out = a + b` (`MUL = false`) or `a * b` (`MUL = true`) of the whole pairs of vectors of
/// `a`, `b` and `out`: two loads, two operations, two stores.
#[inline(always)]
fn zip_pairs<S: SimdToken, const MUL: bool>(simd: S, a: &[f32], b: &[f32], out: &mut [f32]) {
    let l = S::f32s::LEN;
    let op = |x: S::f32s, y: S::f32s| if MUL { x * y } else { x + y };
    for ((a, b), o) in a
        .chunks_exact(2 * l)
        .zip(b.chunks_exact(2 * l))
        .zip(out.chunks_exact_mut(2 * l))
    {
        let (a0, a1) = a.split_at(l);
        let (b0, b1) = b.split_at(l);
        let (o0, o1) = o.split_at_mut(l);
        let s0 = op(S::f32s::from_slice(simd, a0), S::f32s::from_slice(simd, b0));
        let s1 = op(S::f32s::from_slice(simd, a1), S::f32s::from_slice(simd, b1));
        s0.store_slice(o0);
        s1.store_slice(o1);
    }
}

/// `out = a + b` (`MUL = false`) or `a * b` (`MUL = true`) of every float. `FLOATS` is the
/// block of the scalar of the caller (four runs of 32 lanes: 256 floats for `C32`, 128 for
/// `f32`), whose vectors are a group at SSE.
#[inline(always)]
fn zip_f32<S: SimdToken, const MUL: bool, const FLOATS: usize>(
    simd: S,
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        if MUL {
            crate::aarch64::math::zip_neon::mul_f32(t, a, b, out);
        } else {
            crate::aarch64::math::zip_neon::add_f32(t, a, b, out);
        }
        return;
    }
    let l = S::f32s::LEN;
    let op = |x: S::f32s, y: S::f32s| if MUL { x * y } else { x + y };
    let vector = |a: &[f32], b: &[f32], o: &mut [f32]| {
        op(S::f32s::from_slice(simd, a), S::f32s::from_slice(simd, b)).store_slice(o);
    };
    let scalar = |x: f32, y: f32| if MUL { x * y } else { x + y };
    // x86 (K-add-7): groups of 32 vectors (at SSE the vectors of `FLOATS`), as the loop that
    // LLVM makes of the scalar's four runs of 32 lanes; in groups of eight the step of the loop cost `znver2` most of a cycle
    // per eight stores. Below 512 bits in pairs of vectors (two loads, two operations, two
    // stores), as the `Q15` sums (K-add-3): one vector after the other, the `alderlake`
    // model dispatches a vector per cycle. At AVX-512 one vector after the other, which the
    // `znver4` model runs faster than the pairs. Two calls with a small closure each: with
    // runtime detection a closure that held both forms stayed out of line, without the
    // target features of its level.
    if cfg!(target_arch = "x86_64") && l == 16 {
        whole_zip(
            l,
            32,
            a,
            b,
            out,
            |a, b, o| {
                for ((a, b), o) in a
                    .chunks_exact(l)
                    .zip(b.chunks_exact(l))
                    .zip(o.chunks_exact_mut(l))
                {
                    op(S::f32s::from_slice(simd, a), S::f32s::from_slice(simd, b)).store_slice(o);
                }
            },
            vector,
            scalar,
        );
        return;
    }
    if cfg!(target_arch = "x86_64") {
        whole_zip(
            l,
            if l == 4 { FLOATS / 4 } else { 32 },
            a,
            b,
            out,
            |a, b, o| {
                // A group of 64 vectors as two loops of 32, which LLVM writes out each; a
                // single loop of 64 it keeps as a loop of one pair per step.
                if l == 4 && FLOATS > 128 {
                    let ((a0, a1), (b0, b1)) = (a.split_at(32 * l), b.split_at(32 * l));
                    let (o0, o1) = o.split_at_mut(32 * l);
                    zip_pairs::<_, MUL>(simd, a0, b0, o0);
                    zip_pairs::<_, MUL>(simd, a1, b1, o1);
                } else {
                    zip_pairs::<_, MUL>(simd, a, b, o);
                }
            },
            vector,
            scalar,
        );
        return;
    }
    whole_zip_token(l, 8, a, b, out, vector, scalar);
}

/// The `f32` sums and products of `add` `C32` (`FLOATS` 256), `add_real` and `mul_real`
/// (128), inlined down to the level path (K-add-2): with the level fixed at compile time on
/// x86 without `vectorize` (`dispatch_static!`, K-add-7), otherwise through the dispatched
/// functions. Each kernel has a function of its own: with one caller each, LLVM inlines each
/// into its entry; with the groups of 32 vectors it called a shared one out of line.
macro_rules! zip_f32_entry {
    ($name:ident, $detected:ident, $mul:literal, $floats:literal) => {
        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        fn $name(a: &[f32], b: &[f32], out: &mut [f32]) {
            if cfg!(all(target_arch = "x86_64", not(feature = "std"))) {
                crate::level::dispatch_static!(simd => zip_f32::<_, $mul, $floats>(simd, a, b, out));
            } else {
                $detected(a, b, out);
            }
        }
        dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn $detected(a: &[f32], b: &[f32], out: &mut [f32]) => zip_f32::<_, $mul, $floats>);
    };
}
zip_f32_entry!(run_add_f32, run_add_f32_detected, false, 256);
zip_f32_entry!(run_add_real_f32, run_add_real_f32_detected, false, 128);
zip_f32_entry!(run_mul_f32, run_mul_f32_detected, true, 128);

/// `out = a + b` of every `Q15` value, saturating (`saturating_add` of the token: `paddsw`,
/// `sqadd`, `i16x8.add_sat_s`).
#[inline(always)]
fn add_i16<S: SimdToken>(simd: S, a: &[i16], b: &[i16], out: &mut [i16]) {
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        crate::aarch64::math::zip_neon::add_i16(t, a, b, out);
        return;
    }
    // SIMD128: the whole blocks of 128 values first (K-add-5), the rest in `whole_zip`.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let (a, b, out) = match simd.level().as_wasm_simd128() {
        Some(t) => {
            let done = wasm_add_i16(t, a, b, out);
            (
                a.get(done..).unwrap_or_default(),
                b.get(done..).unwrap_or_default(),
                out.get_mut(done..).unwrap_or_default(),
            )
        }
        None => (a, b, out),
    };
    // x86 (K-add-3): groups of 32 vectors, in pairs of vectors (two loads, two sums, two
    // stores), as in the loop that LLVM makes of the scalar. One vector after the other, the
    // `alderlake` model dispatches a vector per cycle (8.12 cycles per 8 vectors); in pairs
    // and with 32 vectors per iteration 0.86 (27.41 per 32), the dispatch bound of the five
    // micro-ops of a vector plus the loop.
    let l = S::i16s::LEN;
    let vector = |a: &[i16], b: &[i16], o: &mut [i16]| {
        let (x, y) = (S::i16s::from_slice(simd, a), S::i16s::from_slice(simd, b));
        x.saturating_add(y).store_slice(o);
    };
    whole_zip(
        l,
        if cfg!(target_arch = "x86_64") { 32 } else { 8 },
        a,
        b,
        out,
        |a, b, o| {
            for ((a, b), o) in a
                .chunks_exact(2 * l)
                .zip(b.chunks_exact(2 * l))
                .zip(o.chunks_exact_mut(2 * l))
            {
                let (a0, a1) = a.split_at(l);
                let (b0, b1) = b.split_at(l);
                let (o0, o1) = o.split_at_mut(l);
                let s0 =
                    S::i16s::from_slice(simd, a0).saturating_add(S::i16s::from_slice(simd, b0));
                let s1 =
                    S::i16s::from_slice(simd, a1).saturating_add(S::i16s::from_slice(simd, b1));
                s0.store_slice(o0);
                s1.store_slice(o1);
            }
        },
        vector,
        i16::saturating_add,
    );
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fearless_simd::kernel!(
    /// The saturating sums of the whole blocks of 128 values (16 vectors) of `a` and `b`;
    /// returns the number of values done. One pointer per stream advances once per block and
    /// the loop ends on the input `a` alone (`a`, `b` and `out` cut to the same number of
    /// blocks first), so the offsets of the 16 vectors fold into the `offset` fields of the
    /// loads and stores and the loop has one branch: in the loop of `util::groups3`, which
    /// takes 64 values, Cranelift's code checks the three streams in every iteration and
    /// computes an address per vector that it does not use (10.05 against 9.05 cycles per 64
    /// values of the scalar's loop on `alderlake`, the same 12.03 on `znver3`). The vectors
    /// run from the last to the first, as in the loop that LLVM makes of the scalar.
    fn wasm_add_i16(t: WasmSimd128, a: &[i16], b: &[i16], out: &mut [i16]) -> usize {
        let (ac, _) = a.as_chunks::<128>();
        let (bc, _) = b.as_chunks::<128>();
        let (oc, _) = out.as_chunks_mut::<128>();
        let n = ac.len().min(bc.len()).min(oc.len());
        let (ac, bc, oc) = (
            ac.get(..n).unwrap_or_default(),
            bc.get(..n).unwrap_or_default(),
            oc.get_mut(..n).unwrap_or_default(),
        );
        let (mut ib, mut io) = (bc.iter(), oc.iter_mut());
        for x in ac {
            let (Some(y), Some(o)) = (ib.next(), io.next()) else {
                break;
            };
            let (xs, _) = x.as_chunks::<8>();
            let (ys, _) = y.as_chunks::<8>();
            let (os, _) = o.as_chunks_mut::<8>();
            for ((x, y), o) in xs.iter().zip(ys).zip(os).rev() {
                let s = i16x8::from_slice(t, x).saturating_add(i16x8::from_slice(t, y));
                s.store_slice(o);
            }
        }
        128 * n
    }
);

dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_add_i16(a: &[i16], b: &[i16], out: &mut [i16]) => add_i16);
// `add_real` `Q15` has a dispatched function of its own: with one caller each, LLVM inlines
// both into their entries (K-add-2).
dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_add_real_i16(a: &[i16], b: &[i16], out: &mut [i16]) => add_i16);

// C32 product

/// The most floats of one step of [`mul_split`] (two vectors of AVX-512).
const MAX_STEP: usize = 32;

/// `(ar + j ai) (br + j bi)` for one vector of each part. Without `FMA` (SSE2, SSE4.2,
/// SIMD128) `re = ar br - ai bi` and `im = ar bi + ai br`: the products and the difference or
/// sum of the scalar, one rounding each. With `FMA` (AVX2, AVX-512 and NEON, K-mul-4) the complex
/// product of `rotate` ([`crate::generic::mix::cmul`]): on `x86_64` `re = fms(ar, br, ai bi)` and
/// `im = fma(ar, bi, ai br)`, the lanes of `vfmaddsub` in [`crate::x86::math::mul_c32_avx2`]; on
/// AArch64 `re = fnma(ai, bi, ar br)` (`fmls`).
#[inline(always)]
fn cmul<S: SimdToken, const FMA: bool>(
    simd: S,
    ar: S::f32s,
    ai: S::f32s,
    br: S::f32s,
    bi: S::f32s,
) -> (S::f32s, S::f32s) {
    let _ = simd;
    if FMA {
        crate::generic::mix::cmul::<S>(ar, ai, br, bi)
    } else {
        (ar * br - ai * bi, ar * bi + ai * br)
    }
}

/// The complex products of `a` and `b` (interleaved floats) with [`cmul`]. Without `FMA` the
/// floats after the last whole step go through the scalar arithmetic of the scalar (the same
/// bits). With `FMA` they are copied into one zero-padded step instead, as `quad_demod` does with
/// its last partial vector: `core` has no scalar fused multiply-add, and so every sample gets
/// the arithmetic of the vectors whatever its position in the call.
#[allow(
    clippy::large_stack_frames,
    reason = "the lint counts the slices and closures of the inlined body before optimization; \
              the padded step holds three arrays of 128 bytes"
)]
#[inline(always)]
fn mul_split<S: SimdToken, L: Split<S>, const FMA: bool>(
    simd: S,
    split: L,
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    let step = 2 * S::f32s::LEN;
    let n = a.len().min(b.len()).min(out.len()) / 2 * 2;
    let k = n / step * step;
    let (ah, at) = a.split_at(k);
    let (bh, bt) = b.split_at(k);
    let (oh, ot) = out.split_at_mut(k);
    for ((a, b), o) in ah
        .chunks_exact(step)
        .zip(bh.chunks_exact(step))
        .zip(oh.chunks_exact_mut(step))
    {
        let (ar, ai) = split.load(simd, a);
        let (br, bi) = split.load(simd, b);
        let (re, im) = cmul::<S, FMA>(simd, ar, ai, br, bi);
        split.store(simd, re, im, o);
    }
    if FMA {
        let rest = n - k;
        if rest == 0 {
            return;
        }
        let (mut x, mut y, mut z) = ([0f32; MAX_STEP], [0f32; MAX_STEP], [0f32; MAX_STEP]);
        if let (Some(dx), Some(sx), Some(dy), Some(sy)) = (
            x.get_mut(..rest),
            at.get(..rest),
            y.get_mut(..rest),
            bt.get(..rest),
        ) {
            dx.copy_from_slice(sx);
            dy.copy_from_slice(sy);
        }
        if let (Some(x), Some(y), Some(z)) = (x.get(..step), y.get(..step), z.get_mut(..step)) {
            let (ar, ai) = split.load(simd, x);
            let (br, bi) = split.load(simd, y);
            let (re, im) = cmul::<S, FMA>(simd, ar, ai, br, bi);
            split.store(simd, re, im, z);
        }
        if let (Some(d), Some(s)) = (ot.get_mut(..rest), z.get(..rest)) {
            d.copy_from_slice(s);
        }
        return;
    }
    for ((a, b), o) in at
        .chunks_exact(2)
        .zip(bt.chunks_exact(2))
        .zip(ot.chunks_exact_mut(2))
    {
        if let ([ar, ai], [br, bi], [or, oi]) = (a, b, o) {
            *or = *ar * *br - *ai * *bi;
            *oi = *ar * *bi + *ai * *br;
        }
    }
}

dispatch_fn!(fn run_mul_c32(a: &[f32], b: &[f32], out: &mut [f32]) => mul_c32);

// Q15 and CQ15 products

/// The `Q15` product of the numeric conventions for the values outside whole vectors
/// ([`sdrk_core::num::q15_mul`], bit for bit the scalar's).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn mul_q15(x: i16, y: i16) -> i16 {
    sdrk_core::num::q15_mul(Q15(x), Q15(y)).0
}

/// The `CQ15` product of the numeric conventions for one sample `[re, im]` outside whole
/// vectors ([`sdrk_core::num::cq15_mul`], bit for bit the scalar's).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn mul_cq15_sample([ar, ai]: [i16; 2], [br, bi]: [i16; 2]) -> [i16; 2] {
    let p = sdrk_core::num::cq15_mul(
        CQ15 {
            re: Q15(ar),
            im: Q15(ai),
        },
        CQ15 {
            re: Q15(br),
            im: Q15(bi),
        },
    );
    [p.re.0, p.im.0]
}

/// The `Q15` product of real streams at the level of `simd`: the whole call by the path of the
/// level ([`whole_zip`], K-mul-8; SSE2 with `pmulhrsw` in SSE2 instructions), or by
/// the scalar where the level has none.
#[inline(always)]
fn mul_real_q15<S: SimdToken>(simd: S, a: &[i16], b: &[i16], out: &mut [i16]) {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::math::mul_real_avx512(t, a, b, out);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::math::mul_real_avx2(t, a, b, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::math::mul_real_sse4_2(t, a, b, out);
        }
        if let Some(t) = level.as_sse2() {
            return crate::x86::math::mul_real_sse2(t, a, b, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::math::zip_neon::mul_i16(t, a, b, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::math::mul_real(t, a, b, out);
    }
    let _ = level;
    let (a, b, out) = (
        bytemuck::cast_slice(a),
        bytemuck::cast_slice(b),
        bytemuck::cast_slice_mut(out),
    );
    let _ = <Scalar as MulReal<Q15>>::mul_real(&Scalar, a, b, out);
}

/// The `CQ15` complex product at the level of `simd` (samples as `[re, im]`): the whole call by
/// the path of the level ([`whole_zip`], K-mul-7),
/// or by the scalar where the level has none.
#[inline(always)]
fn mul_cq15<S: SimdToken>(simd: S, a: &[[i16; 2]], b: &[[i16; 2]], out: &mut [[i16; 2]]) {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx2() {
            return crate::x86::math::mul_cq15_avx2(t, a, b, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::math::mul_cq15_sse4_2(t, a, b, out);
        }
        if let Some(t) = level.as_sse2() {
            return crate::x86::math::mul_cq15_sse2(t, a, b, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::math::mul_cq15(t, a, b, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::math::mul_cq15(t, a, b, out);
    }
    let _ = level;
    let (a, b, out) = (
        bytemuck::cast_slice(a),
        bytemuck::cast_slice(b),
        bytemuck::cast_slice_mut(out),
    );
    let _ = <Scalar as Mul<CQ15>>::mul(&Scalar, a, b, out);
}

dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_mul_real_q15(a: &[i16], b: &[i16], out: &mut [i16]) => mul_real_q15);
dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_mul_cq15(a: &[[i16; 2]], b: &[[i16; 2]], out: &mut [[i16; 2]]) => mul_cq15);

/// `$body` with `$x`, `$y` and `$z` the blocks of `$va`, `$vb` and `$vc` values of `$a`, `$b` and
/// `$c`: groups of eight blocks first (unrolled), then single blocks. Evaluates to the number of
/// blocks done. The loops are written like those of `scale`: one closure for both, so that the
/// build with run-time detection compiles the same code as the build for a fixed level.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! blocks3 {
    ($a:expr, $va:literal, $b:expr, $vb:literal, $c:expr, $vc:literal, |$x:ident, $y:ident, $z:ident| $body:block) => {{
        let n = ($a.len() / $va).min($b.len() / $vb).min($c.len() / $vc);
        let (a, _) = $a.split_at(n * $va);
        let (b, _) = $b.split_at(n * $vb);
        let (c, _) = $c.split_at_mut(n * $vc);
        let body = |$x: &[_; $va], $y: &[_; $vb], $z: &mut [_; $vc]| $body;
        let g = n / 8 * 8;
        let (ag, ar) = a.split_at(g * $va);
        let (bg, br) = b.split_at(g * $vb);
        let (cg, cr) = c.split_at_mut(g * $vc);
        let (ag, _) = ag.as_chunks::<{ 8 * $va }>();
        let (bg, _) = bg.as_chunks::<{ 8 * $vb }>();
        let (cg, _) = cg.as_chunks_mut::<{ 8 * $vc }>();
        for ((aq, bq), cq) in ag.iter().zip(bg).zip(cg) {
            let (aq, _) = aq.as_chunks::<$va>();
            let (bq, _) = bq.as_chunks::<$vb>();
            let (cq, _) = cq.as_chunks_mut::<$vc>();
            for ((x, y), z) in aq.iter().zip(bq).zip(cq) {
                body(x, y, z);
            }
        }
        let (ar, _) = ar.as_chunks::<$va>();
        let (br, _) = br.as_chunks::<$vb>();
        let (cr, _) = cr.as_chunks_mut::<$vc>();
        for ((x, y), z) in ar.iter().zip(br).zip(cr) {
            body(x, y, z);
        }
        n
    }};
}
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use blocks3;

/// [`blocks3`] with the second stream written too (`deinterleave`).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! blocks3m {
    ($a:expr, $va:literal, $b:expr, $vb:literal, $c:expr, $vc:literal, |$x:ident, $y:ident, $z:ident| $body:block) => {{
        let n = ($a.len() / $va).min($b.len() / $vb).min($c.len() / $vc);
        let (a, _) = $a.split_at(n * $va);
        let (b, _) = $b.split_at_mut(n * $vb);
        let (c, _) = $c.split_at_mut(n * $vc);
        let body = |$x: &[_; $va], $y: &mut [_; $vb], $z: &mut [_; $vc]| $body;
        let g = n / 8 * 8;
        let (ag, ar) = a.split_at(g * $va);
        let (bg, br) = b.split_at_mut(g * $vb);
        let (cg, cr) = c.split_at_mut(g * $vc);
        let (ag, _) = ag.as_chunks::<{ 8 * $va }>();
        let (bg, _) = bg.as_chunks_mut::<{ 8 * $vb }>();
        let (cg, _) = cg.as_chunks_mut::<{ 8 * $vc }>();
        for ((aq, bq), cq) in ag.iter().zip(bg).zip(cg) {
            let (aq, _) = aq.as_chunks::<$va>();
            let (bq, _) = bq.as_chunks_mut::<$vb>();
            let (cq, _) = cq.as_chunks_mut::<$vc>();
            for ((x, y), z) in aq.iter().zip(bq).zip(cq) {
                body(x, y, z);
            }
        }
        let (ar, _) = ar.as_chunks::<$va>();
        let (br, _) = br.as_chunks_mut::<$vb>();
        let (cr, _) = cr.as_chunks_mut::<$vc>();
        for ((x, y), z) in ar.iter().zip(br).zip(cr) {
            body(x, y, z);
        }
        n
    }};
}
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use blocks3m;

/// The complex products of the whole steps of `$w` floats of `$a` and `$b` with the [`Split`]
/// `$split` of the token `$t`, in the unrolled groups of [`blocks3`], fused ([`cmul`] with
/// `FMA`: the macro runs on NEON only); evaluates to the number of floats done.
#[cfg(target_arch = "aarch64")]
macro_rules! mul_split_blocks {
    ($t:ident, $split:expr, $w:literal, $a:ident, $b:ident, $out:ident) => {{
        let split = $split;
        blocks3!($a, $w, $b, $w, $out, $w, |x, y, z| {
            let (ar, ai) = split.load($t, x);
            let (br, bi) = split.load($t, y);
            let (re, im) = cmul::<_, true>($t, ar, ai, br, bi);
            split.store($t, re, im, z);
        }) * $w
    }};
}

/// The `C32` product at the level of `simd`: on SSE4.2 and AVX2
/// [`crate::x86::math::mul_c32_sse4_2`] and [`crate::x86::math::mul_c32_avx2`] (K-mul-5), on
/// AVX-512 [`crate::x86::math::mul_c32_avx512`], the form of AVX2 in 256-bit vectors (K-mul-5), on
/// NEON [`mul_split`] with the [`Split`] of the level in the unrolled groups of [`blocks3`] (eight
/// steps per iteration, independent of each other); the rest of the call by [`mul_split`]
/// (K-mul-4). AVX2, AVX-512 and NEON fuse the products (K-mul-4), SSE2, SSE4.2 and SIMD128 do not.
#[inline(always)]
fn mul_c32<S: SimdToken>(simd: S, a: &[f32], b: &[f32], out: &mut [f32]) {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            let k = crate::x86::math::mul_c32_avx512(t, a, b, out);
            return mul_rest::<_, _, true>(t, crate::x86::mix::InLane, k, a, b, out);
        }
        if let Some(t) = level.as_avx2() {
            let k = crate::x86::math::mul_c32_avx2(t, a, b, out);
            return mul_rest::<_, _, true>(t, crate::x86::mix::InLane, k, a, b, out);
        }
        if let Some(t) = level.as_sse4_2() {
            let k = crate::x86::math::mul_c32_sse4_2(t, a, b, out);
            return mul_rest::<_, _, false>(t, Portable, k, a, b, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        let k = mul_split_blocks!(t, crate::aarch64::mix::Ld2, 8, a, b, out);
        return mul_rest::<_, _, true>(t, crate::aarch64::mix::Ld2, k, a, b, out);
    }
    // SIMD128: four steps of two vectors per iteration in the loop of `groups3`, whose offsets
    // fold into the loads and stores, then the rest by `mul_split`.
    let done = if cfg!(target_arch = "wasm32") && S::f32s::LEN == 4 {
        crate::util::groups3::<_, _, _, 32, 32, 32>(a, b, out, |x, y, z| {
            for ((x, y), z) in x
                .chunks_exact(8)
                .zip(y.chunks_exact(8))
                .zip(z.chunks_exact_mut(8))
            {
                let (ar, ai) = Portable.load(simd, x);
                let (br, bi) = Portable.load(simd, y);
                let (re, im) = cmul::<S, false>(simd, ar, ai, br, bi);
                Portable.store(simd, re, im, z);
            }
        }) * 32
    } else {
        0
    };
    let _ = level;
    if let (Some(a), Some(b), Some(out)) = (a.get(done..), b.get(done..), out.get_mut(done..)) {
        mul_split::<_, _, false>(simd, Portable, a, b, out);
    }
}

/// [`mul_split`] of the floats from `k` on.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn mul_rest<S: SimdToken, L: Split<S>, const FMA: bool>(
    simd: S,
    split: L,
    k: usize,
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    if let (Some(a), Some(b), Some(out)) = (a.get(k..), b.get(k..), out.get_mut(k..)) {
        mul_split::<S, L, FMA>(simd, split, a, b, out);
    }
}

/// The plain loops of `interleave` and `deinterleave` with both streams, for the calls of the
/// level paths shorter than one step (the scalar's loops, value for value).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) mod split_scalar {
    /// `out = (re[n], im[n])`.
    #[inline(always)]
    pub(crate) fn int<E: Copy>(re: &[E], im: &[E], out: &mut [E]) {
        let (out, _) = out.as_chunks_mut::<2>();
        for ((o, &r), &i) in out.iter_mut().zip(re).zip(im) {
            *o = [r, i];
        }
    }

    /// `(re[n], im[n]) = input[n]`.
    #[inline(always)]
    pub(crate) fn deint<E: Copy>(input: &[E], re: &mut [E], im: &mut [E]) {
        let (input, _) = input.as_chunks::<2>();
        for ((x, r), i) in input.iter().zip(re.iter_mut()).zip(im.iter_mut()) {
            *r = x[0];
            *i = x[1];
        }
    }
}

/// A whole `interleave` call by a level path: `$step` interleaves `$v` samples (`$w = 2 $v`
/// values out). Groups of eight steps, single steps, and a last step that overlaps the one
/// before it where the length is not a multiple of `$v` (the values it writes again are the
/// same: the output is a copy of inputs that it cannot alias); calls shorter than one step run
/// [`split_scalar::int`]. So the path does every sample and the caller has no rest to do.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! whole_int {
    ($re:expr, $im:expr, $out:expr, $v:literal, $w:literal, $step:expr) => {{
        let n = $re.len().min($im.len()).min($out.len() / 2);
        let ((re, _), (im, _), (out, _)) =
            ($re.split_at(n), $im.split_at(n), $out.split_at_mut(2 * n));
        if n < $v {
            split_scalar::int(re, im, out);
        } else {
            let step = $step;
            blocks3!(re, $v, im, $v, out, $w, |r, i, o| { step(r, i, o) });
            if n % $v != 0 {
                if let (Some(r), Some(i), Some(o)) = (
                    re.last_chunk::<$v>(),
                    im.last_chunk::<$v>(),
                    out.last_chunk_mut::<$w>(),
                ) {
                    step(r, i, o);
                }
            }
        }
    }};
}
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use whole_int;

/// [`whole_int`] for `deinterleave`: `$step` splits `$w = 2 $v` values into `$v` real and `$v`
/// imaginary parts.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! whole_deint {
    ($input:expr, $re:expr, $im:expr, $v:literal, $w:literal, $step:expr) => {{
        let n = ($input.len() / 2).min($re.len()).min($im.len());
        let ((input, _), (re, _), (im, _)) = (
            $input.split_at(2 * n),
            $re.split_at_mut(n),
            $im.split_at_mut(n),
        );
        if n < $v {
            split_scalar::deint(input, re, im);
        } else {
            let step = $step;
            blocks3m!(input, $w, re, $v, im, $v, |c, r, i| { step(c, r, i) });
            if n % $v != 0 {
                if let (Some(c), Some(r), Some(i)) = (
                    input.last_chunk::<$w>(),
                    re.last_chunk_mut::<$v>(),
                    im.last_chunk_mut::<$v>(),
                ) {
                    step(c, r, i);
                }
            }
        }
    }};
}
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use whole_deint;

/// The level-specific paths of `interleave` with both inputs and of `deinterleave` with both
/// outputs, for the current level: `true` where the level has a path, which then did the whole
/// call; `false` where the generic code of the token runs. The kernel returns right after a
/// path, so the dispatch of the run-time detection calls the path without keeping the
/// arguments for a rest.
macro_rules! level_paths {
    (
        $int:ident, $deint:ident, $elem:ty,
        x86_int: [$($xi:ident => $xip:path),*],
        x86_deint: [$($xd:ident => $xdp:path),*],
        neon: $ni:path, $nd:path,
        wasm: $wi:path, $wd:path
    ) => {
        #[inline(always)]
        fn $int<S: SimdToken>(simd: S, re: &[$elem], im: &[$elem], out: &mut [$elem]) -> bool {
            let level = simd.level();
            #[cfg(target_arch = "x86_64")]
            {
                $(if let Some(t) = level.$xi() {
                    $xip(t, re, im, out);
                    return true;
                })*
            }
            #[cfg(target_arch = "aarch64")]
            if let Some(t) = level.as_neon() {
                $ni(t, re, im, out);
                return true;
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if let Some(t) = level.as_wasm_simd128() {
                $wi(t, re, im, out);
                return true;
            }
            let _ = (level, re, im, out);
            false
        }

        #[inline(always)]
        fn $deint<S: SimdToken>(
            simd: S,
            input: &[$elem],
            re: &mut [$elem],
            im: &mut [$elem],
        ) -> bool {
            let level = simd.level();
            #[cfg(target_arch = "x86_64")]
            {
                $(if let Some(t) = level.$xd() {
                    $xdp(t, input, re, im);
                    return true;
                })*
            }
            #[cfg(target_arch = "aarch64")]
            if let Some(t) = level.as_neon() {
                $nd(t, input, re, im);
                return true;
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if let Some(t) = level.as_wasm_simd128() {
                $wd(t, input, re, im);
                return true;
            }
            let _ = (level, input, re, im);
            false
        }
    };
}

level_paths!(
    int_f32_level, deint_f32_level, f32,
    x86_int: [
        as_avx512 => crate::x86::math::split_x86::int_f32_512::avx512,
        as_avx2 => crate::x86::math::split_x86::int_f32::avx2,
        as_sse2 => crate::x86::math::split_x86::int_f32::sse2
    ],
    x86_deint: [
        as_avx512 => crate::x86::math::split_x86::deint_f32_512::avx512,
        as_avx2 => crate::x86::math::split_x86::deint_f32::avx2,
        as_sse2 => crate::x86::math::split_x86::deint_f32::sse2
    ],
    neon: crate::aarch64::math::split_neon::int_f32, crate::aarch64::math::split_neon::deint_f32,
    wasm: crate::wasm32::math::split_wasm::int_f32, crate::wasm32::math::split_wasm::deint_f32
);
level_paths!(
    int_i16_level, deint_i16_level, i16,
    x86_int: [
        as_avx512 => crate::x86::math::split_x86::int_i16_512::avx512,
        as_avx2 => crate::x86::math::split_x86::int_i16::avx2,
        as_sse2 => crate::x86::math::split_x86::int_i16::sse2
    ],
    x86_deint: [
        as_avx512 => crate::x86::math::split_x86::deint_i16_512::avx512,
        as_avx2 => crate::x86::math::split_x86::deint_i16::avx2,
        as_sse4_2 => crate::x86::math::split_x86::deint_i16::sse4_2,
        as_sse2 => crate::x86::math::split_x86::deint_i16::sse2
    ],
    neon: crate::aarch64::math::split_neon::int_i16, crate::aarch64::math::split_neon::deint_i16,
    wasm: crate::wasm32::math::split_wasm::int_i16, crate::wasm32::math::split_wasm::deint_i16
);

/// `out = (re[n], im[n])`, `im = None` giving zeros: whole vectors of samples by the path of the
/// level or the zips of the token, the rest (fewer samples than one step) by the plain loop of
/// the scalar. The lengths are checked by the caller (`out` holds two values per sample of
/// `re`, `im` as many as `re`). The whole call runs in the dispatched function, so that the
/// caller keeps no arguments across it (the fixed cost per call of the run-time detection).
macro_rules! interleave_kernel {
    ($name:ident, $vec:ident, $elem:ty, $zero:expr, $level:ident) => {
        #[inline(always)]
        fn $name<S: SimdToken>(simd: S, re: &[$elem], im: Option<&[$elem]>, out: &mut [$elem]) {
            let l = S::$vec::LEN;
            let done = match im {
                Some(im) => {
                    if $level(simd, re, im, out) {
                        return;
                    }
                    let mut n = 0;
                    for ((r, i), o) in re
                        .chunks_exact(l)
                        .zip(im.chunks_exact(l))
                        .zip(out.chunks_exact_mut(2 * l))
                    {
                        let (r, i) = (S::$vec::from_slice(simd, r), S::$vec::from_slice(simd, i));
                        let (o0, o1) = o.split_at_mut(l);
                        r.zip_low(i).store_slice(o0);
                        r.zip_high(i).store_slice(o1);
                        n += l;
                    }
                    n
                }
                None => {
                    let z = S::$vec::splat(simd, $zero);
                    let mut n = 0;
                    for (r, o) in re.chunks_exact(l).zip(out.chunks_exact_mut(2 * l)) {
                        let r = S::$vec::from_slice(simd, r);
                        let (o0, o1) = o.split_at_mut(l);
                        r.zip_low(z).store_slice(o0);
                        r.zip_high(z).store_slice(o1);
                        n += l;
                    }
                    n
                }
            };
            let re = re.get(done..).unwrap_or_default();
            let (out, _) = out
                .get_mut(2 * done..)
                .unwrap_or_default()
                .as_chunks_mut::<2>();
            match im.map(|im| im.get(done..).unwrap_or_default()) {
                Some(im) => {
                    for ((o, &r), &i) in out.iter_mut().zip(re).zip(im) {
                        *o = [r, i];
                    }
                }
                None => {
                    for (o, &r) in out.iter_mut().zip(re) {
                        *o = [r, $zero];
                    }
                }
            }
        }
    };
}

interleave_kernel!(interleave_f32, f32s, f32, 0.0, int_f32_level);
interleave_kernel!(interleave_i16, i16s, i16, 0, int_i16_level);

dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_interleave_f32(re: &[f32], im: Option<&[f32]>, out: &mut [f32]) => interleave_f32);
dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_interleave_i16(re: &[i16], im: Option<&[i16]>, out: &mut [i16]) => interleave_i16);

/// The real and imaginary parts of `input` (two values per sample) into the outputs given:
/// whole vectors of samples by the path of the level (both outputs) or the unzips of the token,
/// the rest by the plain loops of the scalar. The lengths are checked by the caller (every
/// output holds one value per sample of `input`); as [`interleave_kernel`], the whole call runs
/// in the dispatched function.
macro_rules! deinterleave_kernel {
    ($name:ident, $vec:ident, $elem:ty, $level:ident) => {
        #[inline(always)]
        fn $name<S: SimdToken>(
            simd: S,
            input: &[$elem],
            re: Option<&mut [$elem]>,
            im: Option<&mut [$elem]>,
        ) {
            let l = S::$vec::LEN;
            let load = |c: &[$elem]| {
                let (c0, c1) = c.split_at(l);
                (S::$vec::from_slice(simd, c0), S::$vec::from_slice(simd, c1))
            };
            let (mut re, mut im) = (re, im);
            let done = match (re.as_deref_mut(), im.as_deref_mut()) {
                (Some(re), Some(im)) => {
                    if $level(simd, input, re, im) {
                        return;
                    }
                    let mut k = 0;
                    for ((c, r), i) in input
                        .chunks_exact(2 * l)
                        .zip(re.chunks_exact_mut(l))
                        .zip(im.chunks_exact_mut(l))
                    {
                        let (a, b) = load(c);
                        a.unzip_low(b).store_slice(r);
                        a.unzip_high(b).store_slice(i);
                        k += l;
                    }
                    k
                }
                (Some(re), None) => {
                    let mut k = 0;
                    for (c, r) in input.chunks_exact(2 * l).zip(re.chunks_exact_mut(l)) {
                        let (a, b) = load(c);
                        a.unzip_low(b).store_slice(r);
                        k += l;
                    }
                    k
                }
                (None, Some(im)) => {
                    let mut k = 0;
                    for (c, i) in input.chunks_exact(2 * l).zip(im.chunks_exact_mut(l)) {
                        let (a, b) = load(c);
                        a.unzip_high(b).store_slice(i);
                        k += l;
                    }
                    k
                }
                (None, None) => return,
            };
            let (input, _) = input.get(2 * done..).unwrap_or_default().as_chunks::<2>();
            if let Some(re) = re.and_then(|r| r.get_mut(done..)) {
                for (o, x) in re.iter_mut().zip(input) {
                    *o = x[0];
                }
            }
            if let Some(im) = im.and_then(|i| i.get_mut(done..)) {
                for (o, x) in im.iter_mut().zip(input) {
                    *o = x[1];
                }
            }
        }
    };
}

deinterleave_kernel!(deinterleave_f32, f32s, f32, deint_f32_level);
deinterleave_kernel!(deinterleave_i16, i16s, i16, deint_i16_level);

dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_deinterleave_f32(input: &[f32], re: Option<&mut [f32]>, im: Option<&mut [f32]>) => deinterleave_f32);
dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_deinterleave_i16(input: &[i16], re: Option<&mut [i16]>, im: Option<&mut [i16]>) => deinterleave_i16);

// The kernels

// The entries whose whole call runs in the dispatched function are `#[inline]`: inlined into
// the caller, the call to the dispatched function takes its six arguments in registers and
// no frame of the entry is built around it (K-add-2). Not on wasm32, where the engine counts the
// inlined dispatch as more instructions per call (`simd128` fuel).

impl Add<C32> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn add(&self, a: &[C32], b: &[C32], out: &mut [C32]) -> Result<()> {
        check3(a.len(), b.len(), out.len())?;
        run_add_f32(
            bytemuck::cast_slice(a),
            bytemuck::cast_slice(b),
            bytemuck::cast_slice_mut(out),
        );
        Ok(())
    }
}

impl Add<CQ15> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn add(&self, a: &[CQ15], b: &[CQ15], out: &mut [CQ15]) -> Result<()> {
        check3(a.len(), b.len(), out.len())?;
        run_add_i16(
            bytemuck::cast_slice(a),
            bytemuck::cast_slice(b),
            bytemuck::cast_slice_mut(out),
        );
        Ok(())
    }
}

impl AddReal<f32> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn add_real(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        check3(a.len(), b.len(), out.len())?;
        run_add_real_f32(a, b, out);
        Ok(())
    }
}

impl AddReal<Q15> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn add_real(&self, a: &[Q15], b: &[Q15], out: &mut [Q15]) -> Result<()> {
        check3(a.len(), b.len(), out.len())?;
        run_add_real_i16(
            bytemuck::cast_slice(a),
            bytemuck::cast_slice(b),
            bytemuck::cast_slice_mut(out),
        );
        Ok(())
    }
}

impl Mul<C32> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn mul(&self, a: &[C32], b: &[C32], out: &mut [C32]) -> Result<()> {
        check3(a.len(), b.len(), out.len())?;
        run_mul_c32(
            bytemuck::cast_slice(a),
            bytemuck::cast_slice(b),
            bytemuck::cast_slice_mut(out),
        );
        Ok(())
    }
}

impl Mul<CQ15> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn mul(&self, a: &[CQ15], b: &[CQ15], out: &mut [CQ15]) -> Result<()> {
        check3(a.len(), b.len(), out.len())?;
        run_mul_cq15(
            bytemuck::cast_slice(a),
            bytemuck::cast_slice(b),
            bytemuck::cast_slice_mut(out),
        );
        Ok(())
    }
}

impl MulReal<f32> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn mul_real(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        check3(a.len(), b.len(), out.len())?;
        run_mul_f32(a, b, out);
        Ok(())
    }
}

impl MulReal<Q15> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn mul_real(&self, a: &[Q15], b: &[Q15], out: &mut [Q15]) -> Result<()> {
        check3(a.len(), b.len(), out.len())?;
        run_mul_real_q15(
            bytemuck::cast_slice(a),
            bytemuck::cast_slice(b),
            bytemuck::cast_slice_mut(out),
        );
        Ok(())
    }
}

impl Interleave<C32> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn interleave(&self, re: &[f32], im: Option<&[f32]>, out: &mut [C32]) -> Result<()> {
        check_len(re.len(), out.len())?;
        if let Some(im) = im {
            check_len(re.len(), im.len())?;
        }
        run_interleave_f32(re, im, bytemuck::cast_slice_mut(out));
        Ok(())
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn deinterleave(
        &self,
        input: &[C32],
        re: Option<&mut [f32]>,
        im: Option<&mut [f32]>,
    ) -> Result<()> {
        if let Some(re) = &re {
            check_len(input.len(), re.len())?;
        }
        if let Some(im) = &im {
            check_len(input.len(), im.len())?;
        }
        run_deinterleave_f32(bytemuck::cast_slice(input), re, im);
        Ok(())
    }
}

impl Interleave<CQ15> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn interleave(&self, re: &[Q15], im: Option<&[Q15]>, out: &mut [CQ15]) -> Result<()> {
        check_len(re.len(), out.len())?;
        if let Some(im) = im {
            check_len(re.len(), im.len())?;
        }
        run_interleave_i16(
            bytemuck::cast_slice(re),
            im.map(bytemuck::cast_slice),
            bytemuck::cast_slice_mut(out),
        );
        Ok(())
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn deinterleave(
        &self,
        input: &[CQ15],
        re: Option<&mut [Q15]>,
        im: Option<&mut [Q15]>,
    ) -> Result<()> {
        if let Some(re) = &re {
            check_len(input.len(), re.len())?;
        }
        if let Some(im) = &im {
            check_len(input.len(), im.len())?;
        }
        run_deinterleave_i16(
            bytemuck::cast_slice(input),
            re.map(bytemuck::cast_slice_mut),
            im.map(bytemuck::cast_slice_mut),
        );
        Ok(())
    }
}

// oscillate

/// `(cos, sin)` of the phases `phase + n step` for whole vectors of samples (the lookup
/// `nco_f32` of `table.rs`, bit-exact with the scalar); `done` is the number of samples done.
#[inline(always)]
fn osc_f32<S: SimdToken>(simd: S, phase: u32, step: u32, out: &mut [f32], done: &mut usize) {
    let h = S::u32s::LEN;
    let ramp = S::u32s::from_fn(simd, |i| (i as u32).wrapping_mul(step));
    let block = (h as u32).wrapping_mul(step);
    let mut base = phase;
    let mut n = 0;
    for y in out.chunks_exact_mut(2 * h) {
        let p = S::u32s::splat(simd, base) + ramp;
        let (o0, o1) = nco_f32(simd, p);
        let (d0, d1) = y.split_at_mut(h);
        o0.store_slice(d0);
        o1.store_slice(d1);
        base = base.wrapping_add(block);
        n += h;
    }
    *done = n;
}

/// The `CQ15` form of [`osc_f32`].
#[inline(always)]
fn osc_q15<S: SimdToken>(simd: S, phase: u32, step: u32, out: &mut [i16], done: &mut usize) {
    let h = S::u32s::LEN;
    let ramp = S::u32s::from_fn(simd, |i| (i as u32).wrapping_mul(step));
    let block = (h as u32).wrapping_mul(step);
    let mut base = phase;
    let mut n = 0;
    for y in out.chunks_exact_mut(2 * h) {
        let p = S::u32s::splat(simd, base) + ramp;
        #[cfg(feature = "nco-tables")]
        let packed: S::i32s = crate::generic::table::cos_sin_q15_packed(simd, p).bitcast();
        #[cfg(not(feature = "nco-tables"))]
        let packed: S::i32s = {
            let (c, s) = crate::generic::table::cos_sin_q15(simd, p);
            (c & 0xFFFFi32) | (s << 16u32)
        };
        packed.bitcast::<S::i16s>().store_slice(y);
        base = base.wrapping_add(block);
        n += h;
    }
    *done = n;
}

dispatch_fn!(fn run_osc_f32(phase: u32, step: u32, out: &mut [f32], done: &mut usize) => osc_f32_entry);
dispatch_fn!(fn run_osc_q15(phase: u32, step: u32, out: &mut [i16], done: &mut usize) => osc_q15_entry);

#[inline(always)]
fn osc_f32_entry<S: SimdToken>(simd: S, phase: u32, step: u32, out: &mut [f32], done: &mut usize) {
    match osc_f32_level(simd, phase, step, out) {
        Some(n) => *done = n,
        None => osc_f32(simd, phase, step, out, done),
    }
}

/// The level-specific path of the `C32` oscillator for the current level: the number of
/// samples done, `None` where the level has no path (the generic code runs).
#[inline(always)]
fn osc_f32_level<S: SimdToken>(simd: S, phase: u32, step: u32, out: &mut [f32]) -> Option<usize> {
    let level = simd.level();
    #[cfg(all(feature = "nco-tables", target_arch = "x86_64"))]
    {
        if let Some(t) = level.as_avx512() {
            return Some(crate::x86::math::osc_x86::f32_avx512(t, phase, step, out));
        }
        if let Some(t) = level.as_avx2() {
            return Some(crate::x86::math::osc_x86::f32_avx2(t, phase, step, out));
        }
        if let Some(t) = level.as_sse4_2() {
            return Some(crate::x86::math::osc_x86::f32_sse4_2(t, phase, step, out));
        }
        if let Some(t) = level.as_sse2() {
            return Some(crate::x86::math::osc_x86::f32_sse2(t, phase, step, out));
        }
    }
    #[cfg(all(feature = "nco-tables", target_arch = "aarch64"))]
    if let Some(t) = level.as_neon() {
        return Some(crate::aarch64::math::osc_neon::f32(t, phase, step, out));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return Some(crate::wasm32::math::osc_wasm::f32(t, phase, step, out));
    }
    let _ = (level, phase, step, out);
    None
}

#[inline(always)]
fn osc_q15_entry<S: SimdToken>(simd: S, phase: u32, step: u32, out: &mut [i16], done: &mut usize) {
    match osc_q15_level(simd, phase, step, out) {
        Some(n) => *done = n,
        None => osc_q15(simd, phase, step, out, done),
    }
}

/// The level-specific path of the `CQ15` oscillator for the current level (SIMD128 only): the
/// number of samples done, `None` where the level has no path (the generic code runs).
#[inline(always)]
fn osc_q15_level<S: SimdToken>(simd: S, phase: u32, step: u32, out: &mut [i16]) -> Option<usize> {
    let level = simd.level();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return Some(crate::wasm32::math::osc_wasm::q15(t, phase, step, out));
    }
    let _ = (level, phase, step, out);
    None
}

/// The oscillator state after `done` samples, for the scalar to finish the call.
fn finish_oscillate<T>(
    nco: &mut Nco,
    harmonic: u32,
    out: &mut [T],
    done: usize,
    rest: impl FnOnce(&mut Nco, &mut [T]) -> Result<()>,
) -> Result<()>
where
    T: Copy,
{
    let inc = nco.increment();
    let mut tail = Nco::from_increment(inc);
    tail.set_phase(nco.phase().wrapping_add((done as u32).wrapping_mul(inc)));
    let _ = harmonic;
    let len = out.len();
    if let Some(o) = out.get_mut(done..) {
        rest(&mut tail, o)?;
    }
    nco.set_phase(nco.phase().wrapping_add((len as u32).wrapping_mul(inc)));
    Ok(())
}

impl Oscillate<C32> for Simd {
    fn oscillate(&self, nco: &mut Nco, harmonic: u32, out: &mut [C32]) -> Result<()> {
        if !(1..=8).contains(&harmonic) {
            return Scalar.oscillate(nco, harmonic, out);
        }
        let phase = nco.phase().wrapping_mul(harmonic);
        let step = nco.increment().wrapping_mul(harmonic);
        let mut done = 0;
        run_osc_f32(phase, step, bytemuck::cast_slice_mut(out), &mut done);
        finish_oscillate(nco, harmonic, out, done, |tail, o| {
            Scalar.oscillate(tail, harmonic, o)
        })
    }
}

impl Oscillate<CQ15> for Simd {
    fn oscillate(&self, nco: &mut Nco, harmonic: u32, out: &mut [CQ15]) -> Result<()> {
        if !(1..=8).contains(&harmonic) {
            return Scalar.oscillate(nco, harmonic, out);
        }
        let phase = nco.phase().wrapping_mul(harmonic);
        let step = nco.increment().wrapping_mul(harmonic);
        let mut done = 0;
        run_osc_q15(phase, step, bytemuck::cast_slice_mut(out), &mut done);
        finish_oscillate(nco, harmonic, out, done, |tail, o| {
            Scalar.oscillate(tail, harmonic, o)
        })
    }
}
