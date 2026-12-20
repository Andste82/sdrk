//! `am_mod`, bit-exact with the scalar (the contract of the kernel is bit-exact,
//! `docs/kernels.md`).
//!
//! `C32`: `carrier * (1 + depth * x')` with `x'` the clamped input and NaN masked to 0, the pair
//! `(re, 0)` per sample, the operations of the scalar in its order (two products and a sum
//! without fusion).
//!
//! - NEON (O2, D2970): `fcmeq` of `x` with itself for the mask, `fmax` / `fmin` with -1 and 1
//!   instead of the compare-and-select pairs that LLVM makes of the clamp of the scalar, and
//!   `st2` of the values with a zero vector for the pairs, two vectors per iteration.
//! - SIMD128 (O2, D2970): the instructions of the compiled scalar (`f32x4.eq`, `f32x4.pmax` /
//!   `pmin`, `v128.and`, the products and the sum, two shuffles with zero), in blocks of four
//!   vectors in the loop of `crate::util::groups2`, so that the addresses fold into the offsets
//!   of the loads and stores (the compiled loop adds every address; O5 replaced the function of
//!   its own per block, whose call cost more in Cranelift's code than the folding saved).
//! - x86 (O9, D3645; until then the loop of the scalar compiled at the level of the dispatch,
//!   D2970): paths of their own in the layout of the input, which give the pairs `(re, 0)` with
//!   fewer shuffles or fewer instructions than the compiled scalar loop:
//!   - SSE2 and SSE4.2: `cmpordps` of a second load of the input (no copy of `x` for the
//!     two-operand compare), `maxps`, `minps`, `andps`, the products and the sum, `unpcklps` /
//!     `unpckhps` with zero, four vectors per iteration;
//!   - AVX2: the same operations on eight lanes, `vunpcklps` / `vunpckhps` with zero and four
//!     128-bit stores of their halves (two shuffles per eight samples against the three of the
//!     scalar's `vextracti128` and two `vpmovzxdq`);
//!   - AVX-512: the clamp in one `vrangeps`, NaN masked by the zero mask of `cmpordps` on the
//!     product `depth x'`, the pairs by two `vpermps` with the zero mask of the odd lanes.
//!
//!   The rest of a call, shorter than one iteration, runs the loop of the scalar at the level
//!   of the dispatch.
//!
//! `CQ15`: the `i32` form of the scalar, `re = sat16(c + round_shift(c t, 15))` with
//! `t = round_shift(m x, 15)` (`c`, `m` the `Q15` gains of carrier and depth, both 0 to 32767;
//! the proof that this equals the `i64` formula of the contract is at the scalar), on whole
//! vectors of 16-bit lanes: the two rounding products are the rounding high multiplication of
//! the level (`pmulhrsw`, SSSE3, so SSE4.2, AVX2 and AVX-512 on the AVX2 path; at SSE2 its six
//! SSE2 instructions of [`crate::util::mulhrs_sse2!`], the same bits, D3008; `sqrdmulh` on
//! NEON, which computes `(2 a b + 2^15) >> 16`, the same value; `i16x8.q15mulr_sat_s` on
//! SIMD128). Each computes `(a b + 2^14) >> 15` exactly; the only product outside the 16-bit
//! range, `-32768 * -32768`, cannot occur because `m` and `c` are at most 32767. `t` lies in
//! `[-32767, 32766]`, the sum `c + round_shift(c t, 15)` in `[0, 65532]`, so the saturating
//! 16-bit addition (`paddsw`, `sqadd`, `i16x8.add_sat_s`) is `sat16` of the sum. The samples
//! `(re, 0)` are the zero extension of `re` to 32 bits: `punpcklwd` / `punpckhwd` with zero
//! (SSE2, SSE4.2), `vpmovzxwd` of each half (AVX2), `zip1` / `zip2` with zero (NEON),
//! `i32x4.extend_low/high_i16x8_u` (SIMD128). The rest of the call, shorter than one vector, runs
//! the `i32` loop of the scalar at the level of the dispatch.

use fearless_simd::Simd as SimdToken;
use sdrk_core::kernels::modulate::AmMod;
use sdrk_core::{C32, CQ15, Q15, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::dispatch_fn;
use crate::util::check_len;

/// Whether `carrier` and `depth` are valid (`0 ..= 1`); invalid calls go to the scalar for its
/// error.
#[inline(always)]
fn valid(carrier: f32, depth: f32) -> bool {
    (0.0..=1.0).contains(&carrier) && (0.0..=1.0).contains(&depth)
}

/// The `Q15` gain of the scalar: `floor(v * 32768 + 0.5)` limited to 32767 for `v` in
/// `0 ..= 1` (the truncation of a positive value is its floor).
#[inline(always)]
fn gain(v: f32) -> i16 {
    ((f64::from(v) * 32768.0 + 0.5) as i32).min(32767) as i16
}

/// The `C32` value of the scalar, the same operations in the same order.
#[inline(always)]
fn am_f32(carrier: f32, depth: f32, x: f32) -> f32 {
    let mask = 0u32.wrapping_sub(u32::from(!x.is_nan()));
    let x = f32::from_bits(x.clamp(-1.0, 1.0).to_bits() & mask);
    let t = depth * x;
    let u = 1.0 + t;
    carrier * u
}

/// The `CQ15` value of the scalar in `i32`.
#[inline(always)]
fn am_q15(c: i32, m: i32, x: i16) -> i16 {
    let t = (m * i32::from(x) + (1 << 14)) >> 15;
    let r = (c * t + (1 << 14)) >> 15;
    (c + r).min(32767) as i16
}

/// The level-specific `C32` path for the current level, if there is one: returns the number of
/// leading samples done.
#[inline(always)]
fn am_c32_level<S: SimdToken>(
    simd: S,
    carrier: f32,
    depth: f32,
    input: &[f32],
    out: &mut [[f32; 2]],
) -> usize {
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        return crate::aarch64::am_mod::am_c32(t, carrier, depth, input, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = simd.level().as_wasm_simd128() {
        return crate::wasm32::am_mod::am_c32(t, carrier, depth, input, out);
    }
    #[cfg(target_arch = "x86_64")]
    {
        let level = simd.level();
        if let Some(t) = level.as_avx512() {
            return crate::x86::am_mod::am_c32_avx512(t, carrier, depth, input, out);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::am_mod::am_c32_avx2(t, carrier, depth, input, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::am_mod::am_c32_sse4_2(t, carrier, depth, input, out);
        }
        if let Some(t) = level.as_sse2() {
            return crate::x86::am_mod::am_c32_sse2(t, carrier, depth, input, out);
        }
    }
    let _ = (simd, carrier, depth, input, out);
    0
}

/// The whole `C32` call: the path of the level, then the loop of the scalar at the level of
/// `simd` for the rest (shorter than one block of the path; the whole call where the level
/// has no path).
#[inline(always)]
fn am_c32<S: SimdToken>(simd: S, carrier: f32, depth: f32, input: &[f32], out: &mut [[f32; 2]]) {
    let done = am_c32_level(simd, carrier, depth, input, out);
    let rest = out
        .get_mut(done..)
        .unwrap_or_default()
        .iter_mut()
        .zip(input.get(done..).unwrap_or_default());
    for (o, &x) in rest {
        *o = [am_f32(carrier, depth, x), 0.0];
    }
}

/// The level-specific `CQ15` path for the current level, if there is one: returns the number of
/// leading samples done.
#[inline(always)]
fn am_cq15_level<S: SimdToken>(
    simd: S,
    c: i16,
    m: i16,
    input: &[i16],
    out: &mut [[i16; 2]],
) -> usize {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx2() {
            return crate::x86::am_mod::avx2(t, c, m, input, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::am_mod::sse4_2(t, c, m, input, out);
        }
        if let Some(t) = level.as_sse2() {
            return crate::x86::am_mod::sse2(t, c, m, input, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::am_mod::am(t, c, m, input, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::am_mod::am(t, c, m, input, out);
    }
    let _ = (level, c, m, input, out);
    0
}

/// The whole `CQ15` call: the path of the level, then the `i32` loop for the rest.
#[inline(always)]
fn am_cq15<S: SimdToken>(simd: S, c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) {
    let done = am_cq15_level(simd, c, m, input, out);
    let (c, m) = (i32::from(c), i32::from(m));
    let rest = out
        .get_mut(done..)
        .unwrap_or_default()
        .iter_mut()
        .zip(input.get(done..).unwrap_or_default());
    for (o, &x) in rest {
        *o = [am_q15(c, m, x), 0];
    }
}

// The entries, one function per level (see `dispatch_fn!`).
dispatch_fn!(fn run_c32(carrier: f32, depth: f32, input: &[f32], out: &mut [[f32; 2]]) => am_c32);
dispatch_fn!(fn run_cq15(c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) => am_cq15);

impl AmMod<C32> for Simd {
    fn am_mod(&self, carrier: f32, depth: f32, input: &[f32], output: &mut [C32]) -> Result<()> {
        if !valid(carrier, depth) {
            return Scalar.am_mod(carrier, depth, input, output);
        }
        check_len(input.len(), output.len())?;
        run_c32(carrier, depth, input, bytemuck::cast_slice_mut(output));
        Ok(())
    }
}

impl AmMod<CQ15> for Simd {
    fn am_mod(&self, carrier: f32, depth: f32, input: &[Q15], output: &mut [CQ15]) -> Result<()> {
        if !valid(carrier, depth) {
            return Scalar.am_mod(carrier, depth, input, output);
        }
        check_len(input.len(), output.len())?;
        run_cq15(
            gain(carrier),
            gain(depth),
            bytemuck::cast_slice(input),
            bytemuck::cast_slice_mut(output),
        );
        Ok(())
    }
}

/// `$body` with `$i` the blocks of `$v` input values and `$o` the blocks of `$v` output samples;
/// evaluates to the number of samples done (a multiple of `$v`).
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
        let body = |$i: &[i16; $v], $o: &mut [[i16; 2]; $v]| $body;
        let (ib, _) = input.as_chunks::<$v>();
        let (ob, _) = out.as_chunks_mut::<$v>();
        for (i, o) in ib.iter().zip(ob) {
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
