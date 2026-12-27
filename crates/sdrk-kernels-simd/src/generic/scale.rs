//! `scale` `CQ15`: `q15_mul(x, gain)` of every component, bit-exact with the scalar.
//!
//! The rounding high multiplication of the levels is `q15_mul` itself: `pmulhrsw` (SSSE3, so
//! SSE4.2, AVX2 and AVX-512) and `i16x8.q15mulr_sat_s` compute `(x * g + 2^14) >> 15`, and
//! `sqrdmulh` (NEON) `(2 x g + 2^15) >> 16`, the same value. The only result outside the 16-bit
//! range is `-1 * -1 = 32768`: NEON and WASM saturate it to 32767 like `q15_mul`, `pmulhrsw`
//! wraps it to -32768, so on x86 a gain of -32768 takes the saturating negation instead
//! (`q15_mul(x, -32768)` is `-x` limited to 32767). SSE2 has no rounding high multiplication
//! and computes the one of `pmulhrsw` in six instructions ([`crate::util::mulhrs_sse2!`],
//! K-scale-1), the same bits.
//!
//! `C32`: the multiplication of every float by the gain in generic code, bit-exact with the
//! scalar; the backend has it so that the build with run-time detection runs it at the level
//! of the CPU (the scalar is compiled for the baseline of the target there).

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::basic::Scale;
use sdrk_core::{C32, CQ15, Q15, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::dispatch_fn;
use crate::util::check_len;

/// The level-specific path for the current level, if there is one: returns the number of
/// leading values done.
#[inline(always)]
fn scale_q15_level<S: SimdToken>(simd: S, input: &[i16], out: &mut [i16], gain: i16) -> usize {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::scale::scale_avx512(t, input, out, gain);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::scale::scale_avx2(t, input, out, gain);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::scale::scale_sse4_2(t, input, out, gain);
        }
        if let Some(t) = level.as_sse2() {
            return crate::x86::scale::scale_sse2(t, input, out, gain);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::scale::scale(t, input, out, gain);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::scale::scale(t, input, out, gain);
    }
    let _ = (level, input, out, gain);
    0
}

#[inline(always)]
fn scale_q15<S: SimdToken>(simd: S, input: &[i16], out: &mut [i16], gain: i16, done: &mut usize) {
    *done = scale_q15_level(simd, input, out, gain);
}

/// `x * gain` of every float, bit-exact with the scalar (one multiplication per component,
/// in the order of the samples).
#[inline(always)]
fn scale_f32<S: SimdToken>(simd: S, input: &[f32], out: &mut [f32], gain: f32) {
    let l = S::f32s::LEN;
    let g = S::f32s::splat(simd, gain);
    let pair = |i: &[f32], o: &mut [f32]| {
        let (i0, i1) = i.split_at(l);
        let (o0, o1) = o.split_at_mut(l);
        let p0 = S::f32s::from_slice(simd, i0) * g;
        let p1 = S::f32s::from_slice(simd, i1) * g;
        p0.store_slice(o0);
        p1.store_slice(o1);
    };
    // SIMD128: blocks of 16 vectors in the loop of `groups2`, whose offsets fold into the
    // loads and stores (K-scale-4, `crate::util::groups3`).
    // NEON: the blocks of 32 vectors of `zip_neon` (K-scale-4).
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        let done = crate::aarch64::math::zip_neon::scale_f32(t, input, out, gain);
        let (_, input) = input.split_at(done.min(input.len()));
        let (_, out) = out.split_at_mut(done.min(out.len()));
        for (i, o) in input.chunks_exact(l).zip(out.chunks_exact_mut(l)) {
            (S::f32s::from_slice(simd, i) * g).store_slice(o);
        }
        let k = input.len().min(out.len()) / l * l;
        for (i, o) in input.iter().zip(out.iter_mut()).skip(k) {
            *o = *i * gain;
        }
        return;
    }
    let w = if cfg!(target_arch = "wasm32") && l == 4 {
        crate::util::groups2::<_, _, 64, 64>(input, out, |i, o| {
            for (i, o) in i.chunks_exact(2 * l).zip(o.chunks_exact_mut(2 * l)) {
                pair(i, o);
            }
        }) * 64
    } else {
        0
    };
    let (_, input) = input.split_at(w.min(input.len()));
    let (_, out) = out.split_at_mut(w.min(out.len()));
    // x86 (K-scale-4): blocks of 32 vectors, at SSE the 64 of the scalar's block of 256
    // floats, then the whole vectors and one last vector that overlaps the one before
    // (`whole_zip` with the input as both operands, the second unused).
    if cfg!(target_arch = "x86_64") {
        let v = if l == 4 { 64 } else { 32 };
        crate::generic::math::whole_zip(
            l,
            v,
            input,
            input,
            out,
            |i, _, o| {
                // At AVX-512 one vector after the other (K-add-7).
                if l == 16 {
                    for (i, o) in i.chunks_exact(l).zip(o.chunks_exact_mut(l)) {
                        (S::f32s::from_slice(simd, i) * g).store_slice(o);
                    }
                } else {
                    for (i, o) in i.chunks_exact(2 * l).zip(o.chunks_exact_mut(2 * l)) {
                        pair(i, o);
                    }
                }
            },
            |i, _, o| (S::f32s::from_slice(simd, i) * g).store_slice(o),
            |x, _| x * gain,
        );
        return;
    }
    // Elsewhere blocks of eight vectors in pairs.
    let v = 8;
    let n = input.len().min(out.len()) / (v * l) * (v * l);
    let (ib, ir) = input.split_at(n);
    let (ob, or) = out.split_at_mut(n);
    for (i, o) in ib.chunks_exact(v * l).zip(ob.chunks_exact_mut(v * l)) {
        for (i, o) in i.chunks_exact(2 * l).zip(o.chunks_exact_mut(2 * l)) {
            pair(i, o);
        }
    }
    for (i, o) in ir.iter().zip(or) {
        *o = *i * gain;
    }
}

// `scale` `C32` is inlined down to the level path (K-scale-4): with `inline` only, LLVM kept
// the entry or the closure of `vectorize` out of line, where the scalar's loop is inlined into
// its caller, and the call cost more instructions per call than the scalar.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn run_f32(input: &[f32], out: &mut [f32], gain: f32) {
    if cfg!(all(target_arch = "x86_64", not(feature = "std"))) {
        crate::level::dispatch_static!(simd => scale_f32(simd, input, out, gain));
    } else {
        run_f32_detected(input, out, gain);
    }
}
dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline(always))] fn run_f32_detected(input: &[f32], out: &mut [f32], gain: f32) => scale_f32);
dispatch_fn!(fn run_q15(input: &[i16], out: &mut [i16], gain: i16, done: &mut usize) => scale_q15);

impl Scale<C32> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn scale(&self, input: &[C32], output: &mut [C32], gain: f32) -> Result<()> {
        check_len(input.len(), output.len())?;
        let x: &[f32] = bytemuck::cast_slice(input);
        let y: &mut [f32] = bytemuck::cast_slice_mut(output);
        run_f32(x, y, gain);
        Ok(())
    }
}

impl Scale<CQ15> for Simd {
    fn scale(&self, input: &[CQ15], output: &mut [CQ15], gain: Q15) -> Result<()> {
        check_len(input.len(), output.len())?;
        let x: &[i16] = bytemuck::cast_slice(input);
        let y: &mut [i16] = bytemuck::cast_slice_mut(output);
        let mut done = 0;
        run_q15(x, y, gain.0, &mut done);
        // The rest (and everything on a level without a path), whole samples.
        let s = done / 2;
        match (input.get(s..), output.get_mut(s..)) {
            (Some(i), Some(o)) if !i.is_empty() => Scalar.scale(i, o, gain),
            _ => Ok(()),
        }
    }
}

/// `$body` with `$i` and `$o` the blocks of `$v` values of `$input` and `$out`; evaluates to the
/// number of values done (a multiple of `2 $v`, whole samples).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! blocks {
    ($input:expr, $out:expr, $v:literal, |$i:ident, $o:ident| $body:block) => {{
        let n = $input.len().min($out.len()) / $v * $v;
        let (input, _) = $input.split_at(n);
        let (out, _) = $out.split_at_mut(n);
        // One closure for both loops (see `pairs!` in `dot.rs`).
        let body = |$i: &[i16; $v], $o: &mut [i16; $v]| $body;
        // Groups of eight blocks (unrolled), then single blocks.
        let g = n / (8 * $v) * (8 * $v);
        let (ig, ir) = input.split_at(g);
        let (og, or) = out.split_at_mut(g);
        let (ig, _) = ig.as_chunks::<{ 8 * $v }>();
        let (og, _) = og.as_chunks_mut::<{ 8 * $v }>();
        for (iq, oq) in ig.iter().zip(og) {
            let (iq, _) = iq.as_chunks::<$v>();
            let (oq, _) = oq.as_chunks_mut::<$v>();
            for (i, o) in iq.iter().zip(oq) {
                body(i, o);
            }
        }
        let (ir, _) = ir.as_chunks::<$v>();
        let (or, _) = or.as_chunks_mut::<$v>();
        for (i, o) in ir.iter().zip(or) {
            body(i, o);
        }
        n
    }};
}
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use blocks;
