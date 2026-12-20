//! `fm_mod`: frequency modulation of a real baseband signal.
//!
//! The phase steps `floor(x * k + 0.5)` are computed exactly like the scalar (in `f64`,
//! wrapped into `u32`), the running phase is a wrapping prefix sum carried from vector to
//! vector in a register, and the oscillator values come from the same table lookup as `rotate`
//! (see `table.rs`). Bit-exact with the scalar.
//!
//! # Exact steps
//!
//! `floor(v) + 1.5 * 2^52` leaves the step `floor(v)` in two's complement in the low mantissa
//! bits as long as `|v| < 2^51`; the low 32 bits are the wrapped step. The vector path accepts
//! a block of [`BLOCK`] vectors only when every `|x|` is at most a limit derived from `k` once
//! per call, so that `|x * k| <= 2^50`; NaN fails the test. The test is one integer maximum of
//! the absolute values (as bit patterns) per vector, folded into the computation of the block,
//! and one comparison per block: a block that fails is computed anyway, then the phase goes
//! back to the start of the block and the scalar, which handles every input, overwrites it;
//! the vector path continues after the samples of the scalar. A `Q15` input has `|x| <= 1`,
//! so its test is one comparison of `k` per call.
//!
//! # Level-specific paths
//!
//! Every SIMD level has its own path (rules in `level.rs`), with the generic code below as
//! the scalar: the floor is `roundpd` from SSE4.1 on, the add-and-correct of the magic
//! number on plain SSE2, the rounding mode of the addition on AVX-512 and `fcvtms` on NEON;
//! the prefix sum is an in-lane shift-and-add scan with one cross-lane step per 128-bit block
//! instead of whole-vector shifts; the phase of the last lane is broadcast in the register
//! for the next vector. With the feature `nco-tables` the lookups use the entry tables of
//! `table.rs`; without it only SIMD128 keeps a level-specific path for `C32` (it reads
//! `COS_F32` directly), every other level and variant runs the generic code.
//!
//! AVX2 runs a block in two passes: first the phases of the block into a buffer on the stack
//! (with the steps of the next vector computed before the scan of the current one), then the
//! lookups, which read the table offsets with scalar loads from that buffer. One loop with
//! both halves keeps more instructions waiting for the long chain of a vector (conversion,
//! product, floor, scan, extraction, table load, interpolation) than the schedulers hold
//! (`llvm-mca` `znver3`: the vector scheduler full in most cycles, 33.6 simulated cycles per vector against a port bound of 12.5), and the lane
//! extractions compete with the shuffles for the same ports. A block that fails the input
//! test skips the second pass.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::modulate::{FmMod, FmModState};
use sdrk_core::{C32, CQ15, Q15, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::generic::table::{cos_sin_f32, cos_sin_q15};
use crate::level::{dispatch, is_sse2_baseline};
use crate::util::{check_len, internal};

/// `1.5 * 2^52`: adding it to an integer-valued `f64` of magnitude below `2^51` leaves the
/// two's-complement integer in the low mantissa bits.
pub(crate) const MAGIC: f64 = 6_755_399_441_055_744.0;
/// The bound `2^50` on `|x * k|` that the input test guarantees: with the `+ 0.5` and the
/// rounding the steps stay well inside the `2^51` of [`MAGIC`].
const STEP_BOUND: f64 = 1_125_899_906_842_624.0;
/// Vectors per block of the input test.
pub(crate) const BLOCK: usize = 16;
/// Samples that the scalar takes over after the vector path stopped at a block that failed
/// the input test or at the partial last vector: at least one block at the widest level.
pub(crate) const SCALAR_RUN: usize = BLOCK * 16;

/// The largest `|x|` that the vector path accepts for the scale `k`, as the bit pattern of an
/// `f32` (non-negative `f32` values and their bit patterns as `i32` have the same order, and
/// NaN lies above every limit); `None` when `k` is not finite.
fn input_limit(k: f64) -> Option<i32> {
    if !k.is_finite() {
        return None;
    }
    let t = (STEP_BOUND / k.abs()).min(f64::from(f32::MAX));
    let mut l = t as f32;
    if f64::from(l) > t {
        l = l.next_down();
    }
    Some(l.to_bits() as i32)
}

/// Runs `block` over the whole vectors of `h` samples of `x` (and `2h` values of `y`) in
/// blocks of [`BLOCK`] vectors (the last one may be shorter) until it returns `false` (the
/// block failed the input test); returns the number of samples of the accepted blocks.
#[inline(always)]
pub(crate) fn blocks<T, U>(
    h: usize,
    x: &[T],
    y: &mut [U],
    mut block: impl FnMut(&[T], &mut [U]) -> bool,
) -> usize {
    let full = x.len() / (BLOCK * h) * (BLOCK * h);
    let rest = (x.len() - full) / h * h;
    let (Some((xf, xr)), Some((yf, yr))) =
        (x.split_at_checked(full), y.split_at_mut_checked(2 * full))
    else {
        return 0;
    };
    for (i, (xb, yb)) in xf
        .chunks_exact(BLOCK * h)
        .zip(yf.chunks_exact_mut(2 * BLOCK * h))
        .enumerate()
    {
        if !block(xb, yb) {
            return i * BLOCK * h;
        }
    }
    match (xr.get(..rest), yr.get_mut(..2 * rest)) {
        (Some(xb), Some(yb)) if rest > 0 => {
            if block(xb, yb) {
                full + rest
            } else {
                full
            }
        }
        _ => full,
    }
}

/// `(floor(v) as i64) as u32` of two vectors of `f64` of magnitude below `2^51` without a
/// vector floor (plain SSE2, where `fearless_simd` falls back to `libm::floor` per lane):
/// `v + MAGIC` rounds to the nearest integer and leaves it in the low mantissa bits; where
/// that rounded up (`(v + MAGIC) - MAGIC > v`) one is subtracted.
#[inline(always)]
fn floor_wrap_magic<S: SimdToken>(simd: S, v_lo: S::f64s, v_hi: S::f64s) -> S::u32s {
    let magic = S::f64s::splat(simd, MAGIC);
    let m_lo = v_lo + magic;
    let m_hi = v_hi + magic;
    let ones = S::f64s::splat(simd, f64::from_bits(u64::MAX));
    let zero = S::f64s::splat(simd, 0.0);
    let up_lo: S::u32s = (m_lo - magic).simd_gt(v_lo).select(ones, zero).bitcast();
    let up_hi: S::u32s = (m_hi - magic).simd_gt(v_hi).select(ones, zero).bitcast();
    let a: S::u32s = m_lo.bitcast();
    let b: S::u32s = m_hi.bitcast();
    // The mask is all ones (-1) where the sum rounded up.
    a.unzip_low(b) + up_lo.unzip_low(up_hi)
}

/// The wrapped phase steps `(floor(x * k + 0.5) as i64) as u32` of `h` f32 values with
/// `|x * k| <= 2^50` (generic code).
#[inline(always)]
fn steps<S: SimdToken>(simd: S, x: S::f32s, k: f64) -> S::u32s {
    let (lo, hi) = x.widen();
    let kk = S::f64s::splat(simd, k);
    let v_lo = lo * kk + 0.5;
    let v_hi = hi * kk + 0.5;
    if is_sse2_baseline(simd) {
        return floor_wrap_magic(simd, v_lo, v_hi);
    }
    let magic = S::f64s::splat(simd, MAGIC);
    let a: S::u32s = (v_lo.floor() + magic).bitcast();
    let b: S::u32s = (v_hi.floor() + magic).bitcast();
    a.unzip_low(b)
}

/// Inclusive wrapping prefix sum over the lanes (generic code).
#[inline(always)]
fn prefix_sum<S: SimdToken>(v: S::u32s) -> S::u32s {
    let h = S::u32s::LEN;
    let mut s = v;
    if h > 1 {
        s = s + s.shift_elements_right::<1>(0);
    }
    if h > 2 {
        s = s + s.shift_elements_right::<2>(0);
    }
    if h > 4 {
        s = s + s.shift_elements_right::<4>(0);
    }
    if h > 8 {
        s = s + s.shift_elements_right::<8>(0);
    }
    s
}

/// Modulates whole vectors of `f32` input while the blocks pass the input test (`limit` from
/// [`input_limit`]); returns the number of samples done and the phase after them.
#[inline(always)]
fn fm_mod_f32<S: SimdToken>(
    simd: S,
    k: f64,
    limit: i32,
    phase: u32,
    x: &[f32],
    y: &mut [f32],
) -> (usize, u32) {
    let level = simd.level();
    #[cfg(all(feature = "nco-tables", target_arch = "x86_64"))]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::modulate::f32_avx512(t, k, limit, phase, x, y);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::modulate::f32_avx2(t, k, limit, phase, x, y);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::modulate::f32_sse4_2(t, k, limit, phase, x, y);
        }
        if let Some(t) = crate::level::sse2_only(level) {
            return crate::x86::modulate::f32_sse2(t, k, limit, phase, x, y);
        }
    }
    #[cfg(all(feature = "nco-tables", target_arch = "aarch64"))]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::modulate::f32_neon(t, k, limit, phase, x, y);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::modulate::f32_simd128(t, k, limit, phase, x, y);
    }
    let _ = level;
    let h = S::f32s::LEN;
    let lim = S::f32s::splat(simd, f32::from_bits(limit as u32));
    let mut phase = phase;
    let done = blocks(h, x, y, |xb, yb| {
        let start = phase;
        let mut ok = lim.simd_ge(S::f32s::splat(simd, 0.0));
        for (xv, yv) in xb.chunks_exact(h).zip(yb.chunks_exact_mut(2 * h)) {
            let x = S::f32s::from_slice(simd, xv);
            ok &= x.abs().simd_le(lim);
            let p = S::u32s::splat(simd, phase) + prefix_sum::<S>(steps(simd, x, k));
            let (o0, o1) = cos_sin_f32(simd, p);
            let (d0, d1) = yv.split_at_mut(h);
            o0.store_slice(d0);
            o1.store_slice(d1);
            phase = p.as_slice().last().copied().unwrap_or(phase);
        }
        let ok = ok.all_true();
        if !ok {
            phase = start;
        }
        ok
    });
    (done, phase)
}

/// `CQ15` variant over whole vectors (`k` with `k <= 2^50`); returns the number of samples
/// done and the phase after them.
#[inline(always)]
fn fm_mod_q15<S: SimdToken>(simd: S, k: f64, phase: u32, x: &[i16], y: &mut [i16]) -> (usize, u32) {
    let level = simd.level();
    #[cfg(all(feature = "nco-tables", target_arch = "x86_64"))]
    {
        let k15 = k * (1.0 / 32768.0);
        if let Some(t) = level.as_avx512() {
            return crate::x86::modulate::q15_avx512(t, k15, phase, x, y);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::modulate::q15_avx2(t, k15, phase, x, y);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::modulate::q15_sse4_2(t, k15, phase, x, y);
        }
        if let Some(t) = crate::level::sse2_only(level) {
            return crate::x86::modulate::q15_sse2(t, k15, phase, x, y);
        }
    }
    #[cfg(all(feature = "nco-tables", target_arch = "aarch64"))]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::modulate::q15_neon(t, k, phase, x, y);
    }
    #[cfg(all(
        feature = "nco-tables",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::modulate::q15_simd128(t, k * (1.0 / 32768.0), phase, x, y);
    }
    let _ = level;
    // Two vectors of `i32` lanes per vector of `i16` input.
    let h = S::i32s::LEN;
    let mut phase = phase;
    let done = blocks(2 * h, x, y, |xb, yb| {
        for (xv, yv) in xb.chunks_exact(2 * h).zip(yb.chunks_exact_mut(4 * h)) {
            let (lo, hi) = S::i16s::from_slice(simd, xv).widen();
            for (xi, o) in [lo, hi].into_iter().zip(yv.chunks_exact_mut(2 * h)) {
                // `i16` to `f32` is exact; `q / 32768` in `f64` is exact too.
                let st = steps(simd, xi.to_float::<S::f32s>() * (1.0 / 32768.0), k);
                let p = S::u32s::splat(simd, phase) + prefix_sum::<S>(st);
                let (c, s) = cos_sin_q15(simd, p);
                let packed = (c & 0xFFFFi32) | (s << 16u32);
                packed.bitcast::<S::i16s>().store_slice(o);
                phase = p.as_slice().last().copied().unwrap_or(phase);
            }
        }
        true
    });
    (done, phase)
}

impl FmMod<C32> for Simd {
    fn fm_mod(&self, s: &mut FmModState, input: &[f32], output: &mut [C32]) -> Result<()> {
        check_len(input.len(), output.len())?;
        let Some(limit) = input_limit(s.scale()) else {
            return Scalar.fm_mod(s, input, output);
        };
        let mut at = 0;
        while at < input.len() {
            let (Some(x), Some(y)) = (input.get(at..), output.get_mut(at..)) else {
                return Err(internal("fm_mod block"));
            };
            let y: &mut [f32] = bytemuck::cast_slice_mut(y);
            let (k, phase) = s.parts_mut();
            let (done, p) = dispatch!(simd => fm_mod_f32(simd, k, limit, *phase, x, y));
            *phase = p;
            at += done;
            let end = input.len().min(at + SCALAR_RUN);
            match (input.get(at..end), output.get_mut(at..end)) {
                (Some(x), Some(y)) => Scalar.fm_mod(s, x, y)?,
                _ => return Err(internal("fm_mod block")),
            }
            at = end;
        }
        Ok(())
    }
}

impl FmMod<CQ15> for Simd {
    fn fm_mod(&self, s: &mut FmModState, input: &[Q15], output: &mut [CQ15]) -> Result<()> {
        check_len(input.len(), output.len())?;
        let (k, phase) = s.parts_mut();
        // `|x| <= 1`; the level paths scale the integer input by `k / 2^15`, which must be
        // exact for that to give the same products.
        if !(k.abs() <= STEP_BOUND && k * (1.0 / 32768.0) * 32768.0 == k) {
            return Scalar.fm_mod(s, input, output);
        }
        let x: &[i16] = bytemuck::cast_slice(input);
        let y: &mut [i16] = bytemuck::cast_slice_mut(output);
        let (done, p) = dispatch!(simd => fm_mod_q15(simd, k, *phase, x, y));
        *phase = p;
        match (input.get(done..), output.get_mut(done..)) {
            (Some(x), Some(y)) => Scalar.fm_mod(s, x, y),
            _ => Err(internal("fm_mod tail")),
        }
    }
}
