//! `convert_out`: `C32` / `CQ15` to raw device bytes, and `convert_out_real`: `f32` / `Q15` to
//! the real formats of the same encodings.
//!
//! The same formats as in `convert` run vectorised (`U8`, `I8` and little-endian `I16`; for the
//! real kernels `RS16` and the real 8-bit formats, through the same code with one value per
//! sample); the rest goes to the scalar. Bit-exact with the scalar: `x * full_scale +
//! offset` rounded to the nearest integer with ties to even, saturation and NaN as amplitude 0.
//!
//! - `I16` and `I8` have a power-of-two scale and no offset, so `v = x * scale` is exact in
//!   `f32` and its rounding to even is the specification. NaN is cleared and the upper side
//!   capped at `scale` (the first value beyond the range) where the conversion would not do it;
//!   the saturating narrowing does the rest.
//! - `U8` adds the offset 127.5 in `f64`, which this path does not form. With `y = x * 128`
//!   (exact) the raw value is `128 + rint(y - 0.5)`. The `f64` sum of the specification rounds
//!   away the bits of `y` below `2^-46`, so a negative `y` at or above `-2^-47` gives 128 like
//!   zero; adding `2^-47` to `y` in `f32` first reproduces that (it leaves every `|y| >= 2^-22`
//!   unchanged and moves exactly those tiny negative values to zero or above). The generic code
//!   takes `g = floor(y)`, which is the value unless `y` is an integer, where it is the even one
//!   of `y - 1` and `y`: `rint(g - 0.5)`. The level paths convert `y - C` with
//!   `C = 0.5 - 2^-25` instead (AVX2 `(y + 2^-47) - C`, which gives the same integers; AVX-512
//!   and NEON form `x * 128 - C` with one fused multiply-add, which rounds the same exact value
//!   once), which `f32` rounds to the right integer for every `y` but the negative ones above
//!   `-2^-25` (they give 0 instead of -1; with 0.5 instead of `C`, `y = -1 + 2^-24` would also
//!   round to the tie -1.5), and bound the result by -1 where `y < -2^-47`, that is where
//!   `x < -2^-54` (exact: the factor 128 is a power of two). On AVX2 and NEON that bound `b` is
//!   a byte per value, -1 (`0xFF`) there and 127 elsewhere, with the low 7 bits set on a sign
//!   byte: the signed pack of the lane masks of `x < -2^-54` (NEON narrows them) or of the bits
//!   of `y + 2^-47` (AVX2). On x86 `cvtps2dq` also gives `i32::MIN` (the byte -128) where
//!   `y - C >= 2^31`, so on AVX2 `b` is applied twice: as unsigned minimum, which turns the
//!   negative bytes of the lanes with `b = 127` (where the value cannot be negative otherwise)
//!   into 127, and as signed minimum. SSE2 and SSE4.2 pack the lane masks of `x < -2^-54` to a
//!   byte `n` per value (`0xFF` or 0) and correct the two wrong bytes with one byte compare:
//!   after the sign bit is flipped, a byte equal to `n & 0x80` is one of them (0x80 where the
//!   value must be -1, 0x00 where `i32::MIN` stands for a value above the range) and is
//!   decremented by adding the compare mask, which gives 0x7F and 0xFF (K-convert_out-9). AVX-512 caps
//!   `x` at 1 before the conversion instead and takes the signed minimum with -1 under the mask
//!   of `x < -2^-54`; on 64 floats per step it does not cap and bounds the 64 bytes after the
//!   saturating packs: the unsigned minimum with 127 outside the mask (the byte -128 of
//!   `i32::MIN`) and the signed minimum with -1 under it.
//!   Each form is checked against the `f64` formula for all 2^32 inputs. `rint(...) - 128` is
//!   saturated to `i8` and turned into the offset binary byte by flipping the sign bit.
//!
//! Each level has its own path (`core::arch`, K-convert_out-8) for whole vectors; the generic
//! `fearless_simd` code runs on a level without one, and the few values after the last whole
//! vector go through the scalar formulas.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::convert::{ConvertOut, ConvertOutReal};
use sdrk_core::{C32, CQ15, Q15, Result};
use sdrk_io::{Align, Container, Endian, FullScale, Layout, SampleFormat, formats};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::generic::convert::{Kind, fast_kind};
use crate::level::dispatch;
use crate::util;

/// The vector-path kind of a real format, if it has one: the per-value encodings of
/// [`fast_kind`] with one value per sample (`RS16`, and the real `U8` and `I8` formats). As in
/// [`fast_kind`], the three well-known formats are recognised by one comparison each before the
/// field-by-field test (K-convert_out-8).
#[inline(always)]
fn real_kind(format: &SampleFormat) -> Option<Kind> {
    if *format == formats::RS16 {
        return Some(Kind::I16);
    }
    if *format == formats::RS8 {
        return Some(Kind::I8);
    }
    if *format == formats::RU8 {
        return Some(Kind::U8);
    }
    if format.layout() != Layout::Real
        || format.full_scale() != FullScale::PowerOfTwo
        || format.align() != Align::Lsb
    {
        return None;
    }
    match (format.container(), format.bits(), format.signed()) {
        (Container::U8, 8, false) => Some(Kind::U8),
        (Container::I8, 8, true) => Some(Kind::I8),
        (Container::I16, 16, true) if format.endian() == Endian::Little => Some(Kind::I16),
        _ => None,
    }
}

/// Number of output bytes for the fast path, else `None` (the scalar reports the error).
fn fast_bytes(kind: Kind, components: usize, output_len: usize) -> Option<usize> {
    let bytes = components.checked_mul(kind.width())?;
    (output_len >= bytes).then_some(bytes)
}

/// Full scale of `CS16`.
pub(crate) const S16: f32 = 32768.0;
/// Full scale of `CS8` and `CU8`.
pub(crate) const S8: f32 = 128.0;
/// `2^-47`, added to `x * 128` for `CU8` (see the module documentation).
pub(crate) const TINY: f32 = 1.0 / (1u64 << 47) as f32;
/// `0.5 - 2^-25`, subtracted from `x * 128` (AVX2: from `x * 128 + 2^-47`) for `CU8` on the
/// level paths (see the module documentation).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) const C: f32 = 0.5 - 1.0 / (1u32 << 25) as f32;
/// `-2^-54`: `x * 128 < -2^-47` exactly where `x < BELOW` (see the module documentation).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) const BELOW: f32 = -1.0 / (1u64 << 54) as f32;

/// Runs `body` on every whole block of `step` floats and `bytes` output bytes (see
/// [`util::blocks`]); returns the number of floats done.
#[inline(always)]
pub(crate) fn blocks(
    input: &[f32],
    out: &mut [u8],
    step: usize,
    bytes: usize,
    body: impl FnMut(&[f32], &mut [u8]),
) -> usize {
    util::blocks(input, out, step, bytes, body) * step
}

/// Runs `unit` (one block of `step` floats to `bytes` output bytes) over all whole blocks,
/// `unroll` blocks per iteration of the main loop; returns the number of floats done. Only the
/// level paths use it.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn run(
    input: &[f32],
    out: &mut [u8],
    step: usize,
    bytes: usize,
    unroll: usize,
    mut unit: impl FnMut(&[f32], &mut [u8]),
) -> usize {
    let done = blocks(input, out, unroll * step, unroll * bytes, |i, o| {
        for (i, o) in i.chunks_exact(step).zip(o.chunks_exact_mut(bytes)) {
            unit(i, o);
        }
    });
    let input = input.get(done..).unwrap_or_default();
    let out = out.get_mut(done / step * bytes..).unwrap_or_default();
    done + blocks(input, out, step, bytes, unit)
}

/// The four vectors of 4 floats of a block of 16. Only the 128-bit level paths use it.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
pub(crate) fn quarters(i: &[f32]) -> [&[f32]; 4] {
    let (ab, cd) = i.split_at(8);
    let (a, b) = ab.split_at(4);
    let (c, d) = cd.split_at(4);
    [a, b, c, d]
}

/// `rint(x * scale)` for `CS16` and `CS8`, NaN as 0, saturated to `[-scale, scale - 1]`.
#[inline(always)]
fn signed_scalar(x: f32, scale: f32) -> i32 {
    let v = x * scale;
    if v.is_nan() {
        0
    } else {
        libm::roundevenf(v).clamp(-scale, scale - 1.0) as i32
    }
}

/// The `CU8` byte of the specification, `rint(x * 128 + 127.5)` in `f64` (NaN as 0), saturated.
#[inline(always)]
fn u8_scalar(x: f32) -> u8 {
    let a = if x.is_nan() { 0.0 } else { f64::from(x) };
    libm::roundeven(a * 128.0 + 127.5).clamp(0.0, 255.0) as u8
}

/// The scalar formulas for the values after the last whole vector.
#[inline(always)]
pub(crate) fn tail(kind: Kind, input: &[f32], out: &mut [u8]) {
    match kind {
        Kind::I16 => {
            for (&x, o) in input.iter().zip(out.chunks_exact_mut(2)) {
                o.copy_from_slice(&(signed_scalar(x, S16) as i16).to_le_bytes());
            }
        }
        Kind::I8 => {
            for (&x, o) in input.iter().zip(out) {
                *o = signed_scalar(x, S8) as i8 as u8;
            }
        }
        Kind::U8 => {
            for (&x, o) in input.iter().zip(out) {
                *o = u8_scalar(x);
            }
        }
    }
}

/// Generic `rint(x * scale)` as `i32` lanes, NaN as 0, capped at `scale`; the caller's
/// saturating narrowing saturates.
#[inline(always)]
fn quantize<S: SimdToken>(x: S::f32s, scale: f32) -> S::i32s {
    let v = x * scale;
    let ordered: S::i32s = v.simd_eq(v).to_vector();
    let r: S::i32s = v.min(scale).round_ties_even().to_int();
    r & ordered
}

/// Generic `CU8` value minus 128 as `i32` lanes (see the module documentation), NaN as 0.
#[inline(always)]
fn quantize_u8<S: SimdToken>(simd: S, x: S::f32s) -> S::i32s {
    let y = x * S8 + TINY;
    let ordered: S::i32s = y.simd_eq(y).to_vector();
    let c = y.min(S8);
    let g = c.floor();
    let half: S::i32s = S::f32s::splat(simd, 0.5).bitcast();
    let tie: S::i32s = g.simd_eq(c).to_vector();
    let d = g - (tie & half).bitcast::<S::f32s>();
    let r: S::i32s = d.round_ties_even().to_int();
    r & ordered
}

/// The generic vector code over whole vectors; returns the number of floats done.
#[inline(always)]
fn generic<S: SimdToken>(simd: S, kind: Kind, input: &[f32], out: &mut [u8]) -> usize {
    let h = S::f32s::LEN;
    let load = |s: &[f32]| S::f32s::from_slice(simd, s);
    match kind {
        Kind::I16 => blocks(input, out, 2 * h, 4 * h, |i, o| {
            let (a, b) = i.split_at(h);
            let q: S::i16s =
                quantize::<S>(load(a), S16).saturating_narrow(quantize::<S>(load(b), S16));
            q.bitcast::<S::u8s>().store_slice(o);
        }),
        Kind::I8 | Kind::U8 => {
            let sign = S::u8s::splat(simd, 0x80);
            let q = |s: &[f32]| {
                if kind == Kind::U8 {
                    quantize_u8(simd, load(s))
                } else {
                    quantize::<S>(load(s), S8)
                }
            };
            blocks(input, out, 4 * h, 4 * h, |i, o| {
                let (ab, cd) = i.split_at(2 * h);
                let (a, b) = ab.split_at(h);
                let (c, d) = cd.split_at(h);
                let lo: S::i16s = q(a).saturating_narrow(q(b));
                let hi: S::i16s = q(c).saturating_narrow(q(d));
                let v = lo.saturating_narrow(hi).bitcast::<S::u8s>();
                if kind == Kind::U8 { v ^ sign } else { v }.store_slice(o);
            })
        }
    }
}

/// The path of the current level over whole vectors, if it has one; returns the number of
/// floats done.
#[inline(always)]
fn level_path<S: SimdToken>(simd: S, kind: Kind, input: &[f32], out: &mut [u8]) -> Option<usize> {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return Some(crate::x86::convert_out::avx512(t, kind, input, out));
        }
        if let Some(t) = level.as_avx2() {
            return Some(crate::x86::convert_out::avx2(t, kind, input, out));
        }
        if let Some(t) = level.as_sse4_2() {
            return Some(crate::x86::convert_out::sse4_2(t, kind, input, out));
        }
        if let Some(t) = level.as_sse2() {
            return Some(crate::x86::convert_out::sse2(t, kind, input, out));
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return Some(crate::aarch64::convert_out::neon(t, kind, input, out));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return Some(crate::wasm32::convert_out::simd128(t, kind, input, out));
    }
    let _ = (level, kind, input, out);
    None
}

/// `C32` (as interleaved `f32`) to `CS16`, `CS8` or `CU8`.
#[inline(always)]
fn f32_out<S: SimdToken>(simd: S, kind: Kind, input: &[f32], out: &mut [u8]) {
    let done = match level_path(simd, kind, input, out) {
        Some(done) => done,
        None => generic(simd, kind, input, out),
    };
    let input = input.get(done..).unwrap_or_default();
    let out = out.get_mut(done * kind.width()..).unwrap_or_default();
    tail(kind, input, out);
}

/// `q / 256` of one vector of Q15 values rounded to the nearest integer, ties to even:
/// `(q + 127 + ((q >> 8) & 1)) >> 8` with a saturating add (only values that round to 128 or
/// more saturate, and they saturate to 127 anyway).
#[inline(always)]
fn q15_i8_half<S: SimdToken>(simd: S, s: &[i16]) -> S::i16s {
    let q = S::i16s::from_slice(simd, s);
    q.saturating_add(((q >> 8u32) & 1i16) + 127i16) >> 8u32
}

/// Q15 to `CS8`: `q / 256` rounded to even, saturated.
#[inline(always)]
fn q15_to_i8<S: SimdToken>(simd: S, input: &[i16], out: &mut [u8]) {
    let n = S::i16s::LEN;
    let mut ic = input.chunks_exact(2 * n);
    let mut oc = out.chunks_exact_mut(2 * n);
    for (i, o) in (&mut ic).zip(&mut oc) {
        let (a, b) = i.split_at(n);
        let v: S::i8s = q15_i8_half::<S>(simd, a).saturating_narrow(q15_i8_half::<S>(simd, b));
        v.bitcast::<S::u8s>().store_slice(o);
    }
    for (&q, o) in ic.remainder().iter().zip(oc.into_remainder()) {
        *o = (q.saturating_add(((q >> 8) & 1) + 127) >> 8) as u8;
    }
}

/// `(q + 32640) / 256` of one vector of Q15 values rounded to the nearest integer, ties to
/// even. With the offset binary value `u = q + 32768 = 256 a + r` that is `a`, except for a tie
/// (`r == 0`) with an odd `a`, which gives `a - 1`: `(u >> 8) - ((u & 0x1FF) == 0x100)`.
#[inline(always)]
fn q15_u8_half<S: SimdToken>(simd: S, s: &[i16]) -> S::u16s {
    let u: S::u16s = (S::i16s::from_slice(simd, s) ^ i16::MIN).bitcast();
    let tie: S::u16s = (u & 0x1FFu16).simd_eq(0x100u16).to_vector().bitcast();
    (u >> 8u32) + tie
}

/// Q15 to `CU8`: `(q + 32640) / 256` rounded to even.
#[inline(always)]
fn q15_to_u8<S: SimdToken>(simd: S, input: &[i16], out: &mut [u8]) {
    let n = S::i16s::LEN;
    let mut ic = input.chunks_exact(2 * n);
    let mut oc = out.chunks_exact_mut(2 * n);
    for (i, o) in (&mut ic).zip(&mut oc) {
        let (a, b) = i.split_at(n);
        let v: S::u8s = q15_u8_half::<S>(simd, a).narrow(q15_u8_half::<S>(simd, b));
        v.store_slice(o);
    }
    for (&q, o) in ic.remainder().iter().zip(oc.into_remainder()) {
        let u = (q as u16) ^ 0x8000;
        *o = ((u >> 8) - u16::from(u & 0x1FF == 0x100)) as u8;
    }
}

impl ConvertOut<C32> for Simd {
    fn convert_out(
        &self,
        format: &SampleFormat,
        input: &[C32],
        output: &mut [u8],
    ) -> Result<usize> {
        let Some(kind) = fast_kind(format) else {
            return Scalar.convert_out(format, input, output);
        };
        let Some(bytes) = fast_bytes(kind, input.len().saturating_mul(2), output.len()) else {
            return Scalar.convert_out(format, input, output);
        };
        let Some(out) = output.get_mut(..bytes) else {
            return Scalar.convert_out(format, input, output);
        };
        let input: &[f32] = bytemuck::cast_slice(input);
        dispatch!(simd => f32_out(simd, kind, input, out));
        Ok(bytes)
    }
}

impl ConvertOut<CQ15> for Simd {
    fn convert_out(
        &self,
        format: &SampleFormat,
        input: &[CQ15],
        output: &mut [u8],
    ) -> Result<usize> {
        let Some(kind) = fast_kind(format) else {
            return Scalar.convert_out(format, input, output);
        };
        let Some(bytes) = fast_bytes(kind, input.len().saturating_mul(2), output.len()) else {
            return Scalar.convert_out(format, input, output);
        };
        let Some(out) = output.get_mut(..bytes) else {
            return Scalar.convert_out(format, input, output);
        };
        let bytes_in: &[u8] = bytemuck::cast_slice(input);
        let input: &[i16] = bytemuck::cast_slice(input);
        match kind {
            // Little-endian `cs16` is byte-identical to `CQ15`.
            Kind::I16 => out.copy_from_slice(bytes_in),
            Kind::I8 => dispatch!(simd => q15_to_i8(simd, input, out)),
            Kind::U8 => dispatch!(simd => q15_to_u8(simd, input, out)),
        }
        Ok(bytes)
    }
}

impl ConvertOutReal<f32> for Simd {
    fn convert_out_real(
        &self,
        format: &SampleFormat,
        input: &[f32],
        output: &mut [u8],
    ) -> Result<usize> {
        let Some(kind) = real_kind(format) else {
            return Scalar.convert_out_real(format, input, output);
        };
        let Some(bytes) = fast_bytes(kind, input.len(), output.len()) else {
            return Scalar.convert_out_real(format, input, output);
        };
        let Some(out) = output.get_mut(..bytes) else {
            return Scalar.convert_out_real(format, input, output);
        };
        dispatch!(simd => f32_out(simd, kind, input, out));
        Ok(bytes)
    }
}

impl ConvertOutReal<Q15> for Simd {
    fn convert_out_real(
        &self,
        format: &SampleFormat,
        input: &[Q15],
        output: &mut [u8],
    ) -> Result<usize> {
        let Some(kind) = real_kind(format) else {
            return Scalar.convert_out_real(format, input, output);
        };
        let Some(bytes) = fast_bytes(kind, input.len(), output.len()) else {
            return Scalar.convert_out_real(format, input, output);
        };
        let Some(out) = output.get_mut(..bytes) else {
            return Scalar.convert_out_real(format, input, output);
        };
        let bytes_in: &[u8] = bytemuck::cast_slice(input);
        let input: &[i16] = bytemuck::cast_slice(input);
        match kind {
            // Little-endian `RS16` is byte-identical to `Q15`.
            Kind::I16 => out.copy_from_slice(bytes_in),
            Kind::I8 => dispatch!(simd => q15_to_i8(simd, input, out)),
            Kind::U8 => dispatch!(simd => q15_to_u8(simd, input, out)),
        }
        Ok(bytes)
    }
}
