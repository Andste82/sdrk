//! `convert`: raw device bytes to `C32` / `CQ15`; `convert_real` to `f32` / `Q15`.
//!
//! The common interleaved formats (`U8`, `I8` and little-endian `I16` with the full container
//! as valid bits, power-of-two full scale, no I/Q swap) run vectorised; every other format and
//! every invalid call is handed to the scalar, which also produces the error values. All
//! paths are bit-exact with the scalar: the scale factors are powers of two and every result
//! (`x * 2^-15`, `x * 2^-7`, `(u - 127.5) * 2^-7`) is representable in `f32`, so any sequence of
//! operations whose intermediate values are exact gives the bits of the specification. No path
//! produces `-0.0` (`x = 0` gives `+0.0`, and `U8` has no zero).
//!
//! To `C32`, each level has its own path (`core::arch`, K-convert-6) over whole vectors,
//! unrolled explicitly so that the run-time dispatched build (an out-of-line call) runs the
//! same loop as the static one:
//!
//! - **SSE4.2, AVX2, AVX-512:** `pmovsx`/`pmovzx` with the load folded in, the conversion and
//!   the scale (`I8`, `I16`); `U8` as `u * 2^-7 - 255/256` with one FMA where there is FMA.
//!   AVX-512 converts the last partial vector with masked loads and stores.
//! - **SSE2** (no `pmovsx`), and `U8` at SSE4.2: the float bits are built directly. A value
//!   `u` of 8 or 16 bits placed below a constant exponent half-word is the float `c + u * 2^-k`,
//!   and one subtraction of a constant in the same binade gives the result exactly (Sterbenz).
//! - **NEON:** the fixed-point conversion `scvtf #n`, which is exactly `x * 2^-n`; `I8` places
//!   each byte at the top of a 32-bit lane with one table lookup (`x << 24`, then `#31`), `U8`
//!   builds the float bits with a widening shift and a widening addition of the exponent
//!   half-word, and stores the four vectors of each 16 bytes with one `st1`.
//! - **SIMD128:** `I8` and `U8` build the float bits with one shuffle per vector, `I16` widens
//!   and converts; the blocks are written out in a function of their own, where the addresses
//!   fold into the offsets of the loads and stores.
//!
//! The generic `fearless_simd` code runs on a level without a path, and the values after the
//! last whole vector go through the scalar formulas. To `CQ15` the generic code widens and
//! shifts (`I16` is a copy); `U8` has a path of its own at AVX-512 (K-convert-9). `convert_real` of the same formats with `Layout::Real` converts the
//! values one by one in the code of `convert` to `f32`, and in pairs through `convert` to `Q15`.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::convert::{Convert, ConvertReal};
use sdrk_core::{C32, CQ15, ComplexSample, Q15, Result};
use sdrk_io::{Align, Container, Endian, FullScale, Layout, SampleFormat, formats};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::{dispatch_fn, is_sse2_baseline};
use crate::util;

/// The formats with a vector path.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    U8,
    I8,
    I16,
}

impl Kind {
    /// Bytes per component.
    pub(crate) const fn width(self) -> usize {
        match self {
            Kind::U8 | Kind::I8 => 1,
            Kind::I16 => 2,
        }
    }
}

/// The vector-path kind of a format, if it has one, by one test of its fields, which also
/// accepts the 8-bit formats with an `Endian::Big` tag (meaningless for one byte). A comparison
/// with the well-known formats before it tests the same fields twice (K-convert-10).
#[inline(always)]
pub(crate) fn fast_kind(format: &SampleFormat) -> Option<Kind> {
    if format.layout() != Layout::Interleaved
        || format.swap_iq()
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

/// The vector-path kind of a real format, if it has one: the values are in stream order as
/// those of an interleaved format, so the same paths convert them. (The tests are those of
/// [`fast_kind`]; a shared helper, or a shared [`fast_samples`] with the number of values per
/// sample as an argument, changes the code LLVM generates for `convert` and costs it about 15
/// instructions per call at SSE4.2.)
#[inline(always)]
fn fast_kind_real(format: &SampleFormat) -> Option<Kind> {
    if format.layout() != Layout::Real
        || format.swap_iq()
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

/// The number of samples if `input_len` bytes and `output_len` samples are valid for the fast
/// path (whole samples and enough room), else `None` so that the scalar reports the error.
fn fast_samples(kind: Kind, input_len: usize, output_len: usize) -> Option<usize> {
    let per_sample = 2 * kind.width();
    if !input_len.is_multiple_of(per_sample) {
        return None;
    }
    let samples = input_len / per_sample;
    (output_len >= samples).then_some(samples)
}

/// [`fast_samples`] of a real format (one value per sample).
fn fast_samples_real(kind: Kind, input_len: usize, output_len: usize) -> Option<usize> {
    let per_sample = kind.width();
    if !input_len.is_multiple_of(per_sample) {
        return None;
    }
    let samples = input_len / per_sample;
    (output_len >= samples).then_some(samples)
}

/// Reciprocal of the full scale of a power-of-two format: `2^-7` or `2^-15`.
pub(crate) const INV_128: f32 = 1.0 / 128.0;
pub(crate) const INV_32768: f32 = 1.0 / 32768.0;
/// `127.5 * 2^-7`: `CU8` is `u * 2^-7 - U8_OFFSET`, both steps exact.
pub(crate) const U8_OFFSET: f32 = 255.0 / 256.0;

// The float bits built by the SSE2, NEON (`U8` only) and SIMD128 paths: a value `u` below the
// upper half-word `0x4380` or `0x4780` of a 32-bit lane.

/// The bits `0x4380_0000 | u << 8` (`u` an unsigned byte) are the float `256 + u * 2^-7`;
/// subtracting this constant gives the `CU8` value `(u - 127.5) * 2^-7`.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const U8_MAGIC: f32 = 256.0 + U8_OFFSET;
/// The upper half-word of the `CU8` and `CS16` magic floats.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const HIGH_U8_I16: u16 = 0x4380;
/// The bits `0x4780_0000 | u` (`u = x + 128` for a signed byte `x`) are the float
/// `65536 + u * 2^-7 = 65537 + x * 2^-7`; subtracting this constant gives the `CS8` value.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const I8_MAGIC: f32 = 65537.0;
/// The upper half-word of the `CS8` magic float.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const HIGH_I8: u16 = 0x4780;
/// The bits `0x4380_0000 | u` (`u = x + 2^15` for a signed 16-bit `x`) are the float
/// `256 + u * 2^-15 = 257 + x * 2^-15`; subtracting this constant gives the `CS16` value.
#[cfg(target_arch = "x86_64")]
pub(crate) const I16_MAGIC: f32 = 257.0;

/// Runs `unit` (`IN` input bytes to `OUT` values) over all whole units that fit both slices,
/// `U` units per iteration of the main loop, then four and then one per iteration for the rest;
/// returns the number of values done.
///
/// The zipped slice iterators of whole blocks give one counted loop (zipping `&mut ChunksExact`
/// would test both ends in every iteration), and the inner loops over the units of a block are
/// unrolled completely, also in a kernel that is not inlined into its caller.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
pub(crate) fn run<const IN: usize, const OUT: usize, const U: usize, T>(
    bytes: &[u8],
    out: &mut [T],
    mut unit: impl FnMut(&[u8; IN], &mut [T; OUT]),
) -> usize {
    let (ib, _) = bytes.as_chunks::<IN>();
    let (ob, _) = out.as_chunks_mut::<OUT>();
    let n = ib.len().min(ob.len());
    let (ib, _) = ib.split_at(n);
    let (ob, _) = ob.split_at_mut(n);
    let (ib, ir) = ib.as_chunks::<U>();
    let (ob, or) = ob.as_chunks_mut::<U>();
    for (b, o) in ib.iter().zip(ob) {
        for (b, o) in b.iter().zip(o) {
            unit(b, o);
        }
    }
    if ir.is_empty() {
        return n * OUT;
    }
    let (ib, ir) = ir.as_chunks::<4>();
    let (ob, or) = or.as_chunks_mut::<4>();
    for (b, o) in ib.iter().zip(ob) {
        for (b, o) in b.iter().zip(o) {
            unit(b, o);
        }
    }
    for (b, o) in ir.iter().zip(or) {
        unit(b, o);
    }
    n * OUT
}

/// The values after the first `done`, usually none (the lengths of SDR buffers are multiples of
/// the vectors), by the scalar formulas.
#[inline(always)]
pub(crate) fn rest(kind: Kind, done: usize, bytes: &[u8], out: &mut [f32]) {
    if done == out.len() {
        return;
    }
    let bytes = bytes.get(done * kind.width()..).unwrap_or_default();
    let out = out.get_mut(done..).unwrap_or_default();
    tail(kind, bytes, out);
}

/// The scalar formulas for the values after the last whole vector.
#[inline(always)]
fn tail(kind: Kind, bytes: &[u8], out: &mut [f32]) {
    match kind {
        Kind::I16 => {
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = f32::from(i16::from_le_bytes(*b)) * INV_32768;
            }
        }
        Kind::I8 => {
            for (o, &b) in out.iter_mut().zip(bytes) {
                *o = f32::from(b as i8) * INV_128;
            }
        }
        Kind::U8 => {
            for (o, &b) in out.iter_mut().zip(bytes) {
                *o = f32::from(b) * INV_128 - U8_OFFSET;
            }
        }
    }
}

/// Runs `body` on every whole block of `step` bytes and `step / width` values; returns the
/// number of values done.
#[inline(always)]
fn blocks(
    bytes: &[u8],
    out: &mut [f32],
    step: usize,
    width: usize,
    body: impl FnMut(&[u8], &mut [f32]),
) -> usize {
    let values = step / width;
    util::blocks(bytes, out, step, values, body) * values
}

/// The generic vector code over whole vectors; returns the number of values done.
#[inline(always)]
fn generic<S: SimdToken>(simd: S, kind: Kind, bytes: &[u8], out: &mut [f32]) -> usize {
    let h = S::f32s::LEN;
    let n = S::u8s::LEN;
    let load = |b: &[u8]| S::u8s::from_slice(simd, b);
    match kind {
        Kind::I16 => {
            let scale = S::f32s::splat(simd, INV_32768);
            blocks(bytes, out, n, 2, |b, o| {
                let v: S::i16s = load(b).bitcast();
                let (lo, hi) = v.widen();
                let (o_lo, o_hi) = o.split_at_mut(h);
                (lo.to_float::<S::f32s>() * scale).store_slice(o_lo);
                (hi.to_float::<S::f32s>() * scale).store_slice(o_hi);
            })
        }
        Kind::I8 | Kind::U8 => {
            let scale = S::f32s::splat(simd, INV_128);
            let offset = S::f32s::splat(simd, if kind == Kind::U8 { 127.5 } else { 0.0 });
            blocks(bytes, out, n, 1, |b, o| {
                let (a, c) = if kind == Kind::U8 {
                    let (a, c) = load(b).widen();
                    (a.bitcast::<S::i16s>(), c.bitcast::<S::i16s>())
                } else {
                    load(b).bitcast::<S::i8s>().widen()
                };
                let (a0, a1) = a.widen();
                let (c0, c1) = c.widen();
                let (o01, o23) = o.split_at_mut(2 * h);
                let (o0, o1) = o01.split_at_mut(h);
                let (o2, o3) = o23.split_at_mut(h);
                ((a0.to_float::<S::f32s>() - offset) * scale).store_slice(o0);
                ((a1.to_float::<S::f32s>() - offset) * scale).store_slice(o1);
                ((c0.to_float::<S::f32s>() - offset) * scale).store_slice(o2);
                ((c1.to_float::<S::f32s>() - offset) * scale).store_slice(o3);
            })
        }
    }
}

/// The whole call by the path of the current level: `true` where the level has one, `false`
/// where the generic code runs. The paths of AVX2 and AVX-512 do the values after the last whole
/// vector themselves (K-convert-10), after the others [`rest`] does them.
#[inline(always)]
fn level_path<S: SimdToken>(simd: S, kind: Kind, bytes: &[u8], out: &mut [f32]) -> bool {
    let level = simd.level();
    // SSE2 has no `pmovsx`, and for `U8` the float bits are as short as the conversion.
    let float_bits = kind == Kind::U8 || is_sse2_baseline(simd);
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            crate::x86::convert::avx512(t, kind, bytes, out);
            return true;
        }
        if let Some(t) = level.as_avx2() {
            crate::x86::convert::avx2(t, kind, bytes, out);
            return true;
        }
        if float_bits && let Some(t) = level.as_sse2() {
            let done = crate::x86::convert::sse2(t, kind, bytes, out);
            rest(kind, done, bytes, out);
            return true;
        }
        if let Some(t) = level.as_sse4_2() {
            let done = crate::x86::convert::sse4_2(t, kind == Kind::I16, bytes, out);
            rest(kind, done, bytes, out);
            return true;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        let done = crate::aarch64::convert::neon(t, kind, bytes, out);
        rest(kind, done, bytes, out);
        return true;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        let done = crate::wasm32::convert::simd128(t, kind, bytes, out);
        rest(kind, done, bytes, out);
        return true;
    }
    let _ = (level, float_bits, kind, bytes, out);
    false
}

// The entries of the paths, one function per level (see `dispatch_fn!`): with the level
// detected at run time they cost fewer instructions per call than `dispatch!`. `convert` and
// `convert_real` of `f32` have one each, so that each has one caller (with two, LLVM calls it
// out of line from both).
dispatch_fn!(fn f32_run(kind: Kind, input: &[u8], out: &mut [f32]) => f32_in);
dispatch_fn!(fn f32_real_run(kind: Kind, input: &[u8], out: &mut [f32]) => f32_in);
dispatch_fn!(fn i8_q15_run(input: &[u8], out: &mut [i16]) => i8_to_q15);
dispatch_fn!(fn u8_q15_run(input: &[u8], out: &mut [i16]) => u8_to_q15);

/// `CU8`, `CS8` or `CS16` to `C32` (as interleaved `f32`).
#[inline(always)]
fn f32_in<S: SimdToken>(simd: S, kind: Kind, bytes: &[u8], out: &mut [f32]) {
    if !level_path(simd, kind, bytes, out) {
        let done = generic(simd, kind, bytes, out);
        rest(kind, done, bytes, out);
    }
}

/// Runs `unit` (one vector of bytes to two vectors of Q15 values) over all whole vectors, four
/// per iteration of the main loop (the loop overhead is a third of the work otherwise), then
/// one per iteration; returns the number of values done.
#[inline(always)]
fn q15_blocks<S: SimdToken>(
    simd: S,
    bytes: &[u8],
    out: &mut [i16],
    unit: impl Fn(S::u8s) -> (S::i16s, S::i16s),
) -> usize {
    // A function, not a closure: in the run-time dispatched build a closure here stays an
    // out-of-line call per vector.
    #[inline(always)]
    fn vector<S: SimdToken>(
        simd: S,
        h: usize,
        unit: &impl Fn(S::u8s) -> (S::i16s, S::i16s),
        b: &[u8],
        o: &mut [i16],
    ) {
        let (lo, hi) = unit(S::u8s::from_slice(simd, b));
        let (o_lo, o_hi) = o.split_at_mut(h);
        lo.store_slice(o_lo);
        hi.store_slice(o_hi);
    }
    let n = S::u8s::LEN;
    let h = S::i16s::LEN;
    // Both to the common length: the remainders of the two chunk iterators below then start at
    // the same value (with unequal lengths the longer one would also lose the whole chunk that
    // `zip` takes from it before it sees the shorter one end).
    let len = bytes.len().min(out.len());
    let (bytes, out) = (
        bytes.get(..len).unwrap_or_default(),
        out.get_mut(..len).unwrap_or_default(),
    );
    let blocks = len / (4 * n) * 4 * n;
    let mut ic = bytes.chunks_exact(4 * n);
    let mut oc = out.chunks_exact_mut(4 * n);
    for (b, o) in (&mut ic).zip(&mut oc) {
        for (b, o) in b.chunks_exact(n).zip(o.chunks_exact_mut(n)) {
            vector(simd, h, &unit, b, o);
        }
    }
    let mut ic = ic.remainder().chunks_exact(n);
    let mut oc = oc.into_remainder().chunks_exact_mut(n);
    let mut done = blocks;
    for (b, o) in (&mut ic).zip(&mut oc) {
        vector(simd, h, &unit, b, o);
        done += n;
    }
    done
}

/// `CS8` to Q15: `x << 8`.
#[inline(always)]
fn i8_to_q15<S: SimdToken>(simd: S, bytes: &[u8], out: &mut [i16]) {
    let done = q15_blocks(simd, bytes, out, |v| {
        let (lo, hi) = v.bitcast::<S::i8s>().widen();
        (lo << 8u32, hi << 8u32)
    });
    let (bytes, out) = (
        bytes.get(done..).unwrap_or_default(),
        out.get_mut(done..).unwrap_or_default(),
    );
    for (o, &b) in out.iter_mut().zip(bytes) {
        *o = i16::from(b as i8) << 8;
    }
}

/// `CU8` to Q15: `(2x - 255) << 7`.
#[inline(always)]
fn u8_to_q15<S: SimdToken>(simd: S, bytes: &[u8], out: &mut [i16]) {
    let c255 = S::i16s::splat(simd, 255);
    // NEON first over its blocks of 64 bytes, the generic vectors over the rest.
    #[cfg(target_arch = "aarch64")]
    let (bytes, out) = {
        let first = simd
            .level()
            .as_neon()
            .map_or(0, |t| crate::aarch64::convert::u8_q15(t, bytes, out));
        (
            bytes.get(first..).unwrap_or_default(),
            out.get_mut(first..).unwrap_or_default(),
        )
    };
    // AVX-512 over all whole vectors by its own path (K-convert-9), the other levels by the
    // generic vectors.
    #[cfg(target_arch = "x86_64")]
    let path = simd
        .level()
        .as_avx512()
        .map(|t| crate::x86::convert::u8_q15_avx512(t, bytes, out));
    #[cfg(not(target_arch = "x86_64"))]
    let path: Option<usize> = None;
    let done = match path {
        Some(done) => done,
        None => q15_blocks(simd, bytes, out, |v| {
            let (lo, hi) = v.widen();
            let lo: S::i16s = lo.bitcast();
            let hi: S::i16s = hi.bitcast();
            (((lo + lo) - c255) << 7u32, ((hi + hi) - c255) << 7u32)
        }),
    };
    let (bytes, out) = (
        bytes.get(done..).unwrap_or_default(),
        out.get_mut(done..).unwrap_or_default(),
    );
    for (o, &b) in out.iter_mut().zip(bytes) {
        *o = (2 * i16::from(b) - 255) << 7;
    }
}

impl Convert<C32> for Simd {
    // Not inlined into `convert_real`, which calls it for the pairs of values: inlined there,
    // the checks no longer fold for each kind.
    #[inline(never)]
    fn convert(&self, format: &SampleFormat, input: &[u8], output: &mut [C32]) -> Result<usize> {
        let Some(kind) = fast_kind(format) else {
            return Scalar.convert(format, input, output);
        };
        let Some(samples) = fast_samples(kind, input.len(), output.len()) else {
            return Scalar.convert(format, input, output);
        };
        let Some(out) = output.get_mut(..samples) else {
            return Scalar.convert(format, input, output);
        };
        f32_run(kind, input, bytemuck::cast_slice_mut(out));
        Ok(samples)
    }
}

impl Convert<CQ15> for Simd {
    // Not inlined into `convert_real` (see `Convert<C32>`).
    #[inline(never)]
    fn convert(&self, format: &SampleFormat, input: &[u8], output: &mut [CQ15]) -> Result<usize> {
        let Some(kind) = fast_kind(format) else {
            return Scalar.convert(format, input, output);
        };
        let Some(samples) = fast_samples(kind, input.len(), output.len()) else {
            return Scalar.convert(format, input, output);
        };
        let Some(out) = output.get_mut(..samples) else {
            return Scalar.convert(format, input, output);
        };
        let out: &mut [i16] = bytemuck::cast_slice_mut(out);
        match kind {
            // Little-endian `cs16` is byte-identical to `CQ15`.
            Kind::I16 => {
                let bytes: &mut [u8] = bytemuck::cast_slice_mut(out);
                bytes.copy_from_slice(input);
            }
            Kind::I8 => i8_q15_run(input, out),
            Kind::U8 => u8_q15_run(input, out),
        }
        Ok(samples)
    }
}

/// The interleaved format whose values are those of a real format of `kind`.
fn complex_of(kind: Kind) -> &'static SampleFormat {
    match kind {
        Kind::U8 => &formats::CU8,
        Kind::I8 => &formats::CS8,
        Kind::I16 => &formats::CS16,
    }
}

/// `convert_real` to `Q15` of a real format with a vector path: the values in pairs through `convert`
/// of the interleaved format (so that each level path has one call site, which LLVM inlines;
/// with two it calls them out of line, about 25 instructions more per call at SSE4.2), an odd
/// last value through the scalar.
fn real_in<T: ComplexSample>(
    format: &SampleFormat,
    input: &[u8],
    output: &mut [T::Real],
) -> Result<usize>
where
    Simd: Convert<T>,
    Scalar: ConvertReal<T::Real>,
{
    let Some(kind) = fast_kind_real(format) else {
        return Scalar.convert_real(format, input, output);
    };
    let Some(samples) = fast_samples_real(kind, input.len(), output.len()) else {
        return Scalar.convert_real(format, input, output);
    };
    let Some(out) = output.get_mut(..samples) else {
        return Scalar.convert_real(format, input, output);
    };
    let pairs = samples / 2;
    let (out, last) = out.split_at_mut(2 * pairs);
    let (bytes, rest) = input.split_at(2 * pairs * kind.width());
    Simd.convert(
        complex_of(kind),
        bytes,
        bytemuck::cast_slice_mut::<_, T>(out),
    )?;
    if !last.is_empty() {
        Scalar.convert_real(format, rest, last)?;
    }
    Ok(samples)
}

impl ConvertReal<f32> for Simd {
    // Every value converts on its own, so the whole call goes to the values path of `convert`
    // (`f32_in`, the scalar formulas after the last whole vector), an odd count included.
    // Through `convert` of the interleaved format (`real_in`) the call paid for a second test
    // of the format and the frame that keeps the odd last value for the scalar: `RS16` at
    // `avx2` took 0.22 against 0.21 simulated cycles per sample of the scalar on `znver3`.
    fn convert_real(
        &self,
        format: &SampleFormat,
        input: &[u8],
        output: &mut [f32],
    ) -> Result<usize> {
        let Some(kind) = fast_kind_real(format) else {
            return Scalar.convert_real(format, input, output);
        };
        let Some(samples) = fast_samples_real(kind, input.len(), output.len()) else {
            return Scalar.convert_real(format, input, output);
        };
        let Some(out) = output.get_mut(..samples) else {
            return Scalar.convert_real(format, input, output);
        };
        f32_real_run(kind, input, out);
        Ok(samples)
    }
}

impl ConvertReal<Q15> for Simd {
    fn convert_real(
        &self,
        format: &SampleFormat,
        input: &[u8],
        output: &mut [Q15],
    ) -> Result<usize> {
        real_in::<CQ15>(format, input, output)
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::indexing_slicing)]
mod tests {
    extern crate std;

    use super::{i8_q15_run, u8_q15_run};

    /// A Q15 run and the scalar formula of one value.
    type Run = fn(&[u8], &mut [i16]);
    type Want = fn(u8) -> i16;

    /// The Q15 runs with input and output slices of unequal lengths (the trait calls give equal
    /// ones): every value of the common length is converted at its own index, and nothing else
    /// is written. Before `q15_blocks` cut both slices to the common length, a longer output
    /// left values after the main loop unwritten and a longer input shifted them.
    #[test]
    fn q15_runs_with_unequal_lengths() {
        let bytes: std::vec::Vec<u8> = (0..600u32).map(|k| (k * 37 + 11) as u8).collect();
        let runs: [(Run, Want); 2] = [
            (i8_q15_run, |b| i16::from(b as i8) << 8),
            (u8_q15_run, |b| (2 * i16::from(b) - 255) << 7),
        ];
        // Around the blocks of four vectors and the single vectors after them, for vectors of
        // 16, 32 and 64 bytes.
        let lengths = [
            0, 3, 17, 64, 100, 129, 140, 170, 200, 256, 300, 330, 420, 600,
        ];
        for (bl, ol) in lengths.into_iter().flat_map(|b| lengths.map(|o| (b, o))) {
            for (run, want) in runs {
                let mut out = std::vec![0x5A5Ai16; ol];
                run(&bytes[..bl], &mut out);
                let n = bl.min(ol);
                for (k, &o) in out.iter().enumerate() {
                    let expected = if k < n { want(bytes[k]) } else { 0x5A5A };
                    assert_eq!(o, expected, "bytes {bl}, out {ol}, index {k}");
                }
            }
        }
    }
}
