//! The level-specific lookups of SIMD128 (see `crate::x86::table`). The f32 lookup also exists
//! without the entry table (the backend built without the facade): it then reads the two neighbour
//! pairs of `COS_F32` of each sample with two 8-byte loads.

#[cfg(feature = "nco-tables")]
use core::arch::wasm32::i64x2_shuffle;
use core::arch::wasm32::{
    f32x4_add, f32x4_convert_i32x4, f32x4_mul, i32x4_shuffle, u32x4_extract_lane, u32x4_shr,
    u32x4_splat, u64x2, v128, v128_and,
};
use core::arch::wasm32::{f32x4_splat, f32x4_sub};
use core::arch::wasm32::{i16x8_add, i16x8_q15mulr_sat, i32x4_shl, v128_or};
#[cfg(not(feature = "nco-tables"))]
use core::arch::wasm32::{i16x8_shuffle, i16x8_sub, i32x4_sub, u32x4};

#[cfg(feature = "nco-tables")]
use fearless_simd::{WasmSimd128, f32x4, prelude::*};

#[cfg(feature = "nco-tables")]
use crate::generic::table::{entry_f32_at, entry_q15_at, nco_entry_f32_at};
use sdrk_core::tables::PHASE_UNIT_F32;
#[cfg(not(feature = "nco-tables"))]
use sdrk_core::tables::{COS_F32, COS_Q15};

/// The interpolation fractions `p & 0xF_FFFF` of four phases.
#[inline(always)]
fn fraction_x4(p: v128) -> v128 {
    f32x4_convert_i32x4(v128_and(p, u32x4_splat(0xF_FFFF)))
}

/// Interleaved `(cos, sin)` of four phases: samples 0 and 1, samples 2 and 3.
#[cfg(feature = "nco-tables")]
#[inline(always)]
pub(crate) fn cos_sin_f32_x4(simd: WasmSimd128, p: v128) -> (v128, v128) {
    let f = fraction_x4(p);
    let o = v128_and(u32x4_shr(p, 16), u32x4_splat(0xFFF0));
    let load = |o: u32| -> v128 { f32x4::simd_from(simd, entry_f32_at(o)).into() };
    let e0 = load(u32x4_extract_lane::<0>(o));
    let e1 = load(u32x4_extract_lane::<1>(o));
    let e2 = load(u32x4_extract_lane::<2>(o));
    let e3 = load(u32x4_extract_lane::<3>(o));
    let interp = |e0: v128, e1: v128, f: v128| {
        let a = i64x2_shuffle::<0, 2>(e0, e1);
        let d = i64x2_shuffle::<1, 3>(e0, e1);
        f32x4_add(a, f32x4_mul(d, f))
    };
    (
        interp(e0, e1, i32x4_shuffle::<0, 0, 1, 1>(f, f)),
        interp(e2, e3, i32x4_shuffle::<2, 2, 3, 3>(f, f)),
    )
}

/// `V - D (W + V H)` of two samples, `H = D / 2` (see the module documentation).
#[cfg(feature = "nco-tables")]
#[inline(always)]
fn taylor_x2(v: v128, w: v128, d: v128) -> v128 {
    let h = f32x4_mul(d, f32x4_splat(0.5));
    f32x4_sub(v, f32x4_mul(d, f32x4_add(w, f32x4_mul(v, h))))
}

/// Interleaved `(cos, sin)` of the `C32` oscillator (`nco_f32` of the scalar) of four
/// phases: samples 0 and 1, samples 2 and 3.
#[cfg(feature = "nco-tables")]
#[inline(always)]
pub(crate) fn nco_f32_x4(simd: WasmSimd128, p: v128) -> (v128, v128) {
    let d = f32x4_mul(fraction_x4(p), f32x4_splat(PHASE_UNIT_F32));
    let o = v128_and(u32x4_shr(p, 16), u32x4_splat(0xFFF0));
    let load = |o: u32| -> v128 { f32x4::simd_from(simd, nco_entry_f32_at(o)).into() };
    let e0 = load(u32x4_extract_lane::<0>(o));
    let e1 = load(u32x4_extract_lane::<1>(o));
    let e2 = load(u32x4_extract_lane::<2>(o));
    let e3 = load(u32x4_extract_lane::<3>(o));
    let pair = |e0: v128, e1: v128, d: v128| {
        taylor_x2(
            i64x2_shuffle::<0, 2>(e0, e1),
            i64x2_shuffle::<1, 3>(e0, e1),
            d,
        )
    };
    (
        pair(e0, e1, i32x4_shuffle::<0, 0, 1, 1>(d, d)),
        pair(e2, e3, i32x4_shuffle::<2, 2, 3, 3>(d, d)),
    )
}

/// [`nco_f32_x4`] from `COS_F32` itself, planar: the table points `C` and `S` of the four
/// samples of the phases `p` in a vector each (read by the caller, K-oscillate-4), the
/// scalar's `C - d (S + C h)` and `S + d (C - S h)` on the four lanes, then two shuffles
/// into output order. No negation is needed, so every lane is the scalar's expression
/// itself.
#[cfg(not(feature = "nco-tables"))]
#[inline(always)]
pub(crate) fn nco_f32_x4(p: v128, c: v128, s: v128) -> (v128, v128) {
    let d = f32x4_mul(fraction_x4(p), f32x4_splat(PHASE_UNIT_F32));
    let h = f32x4_mul(d, f32x4_splat(0.5));
    let cos = f32x4_sub(c, f32x4_mul(d, f32x4_add(s, f32x4_mul(c, h))));
    let sin = f32x4_add(s, f32x4_mul(d, f32x4_sub(c, f32x4_mul(s, h))));
    (
        i32x4_shuffle::<0, 4, 1, 5>(cos, sin),
        i32x4_shuffle::<2, 6, 3, 7>(cos, sin),
    )
}

/// Interleaved `(cos, sin)` of four phases from `COS_F32` itself.
#[cfg(not(feature = "nco-tables"))]
#[inline(always)]
pub(crate) fn cos_sin_f32_x4(p: v128) -> (v128, v128) {
    let f = f32x4_mul(fraction_x4(p), f32x4_splat(crate::generic::table::SCALE));
    // `[c[i], c[i + 1]]` at the byte offset `o = 4 * i` as one 64-bit value; the index is
    // at most 4095, so both values are inside the 4097 entries of the table.
    let pair = |o: u32| -> u64 {
        let i = (o / 4) as usize;
        match COS_F32.get(i..i + 2) {
            Some(&[a, b]) => u64::from(a.to_bits()) | u64::from(b.to_bits()) << 32,
            _ => 0,
        }
    };
    let offsets = |p: v128| v128_and(u32x4_shr(p, 18), u32x4_splat(0x3FFC));
    let cos = offsets(p);
    let sin = offsets(i32x4_sub(p, u32x4_splat(1 << 30)));
    // [c a, c b, s a, s b] of one sample.
    let sample = |c: u32, s: u32| u64x2(pair(c), pair(s));
    let e0 = sample(u32x4_extract_lane::<0>(cos), u32x4_extract_lane::<0>(sin));
    let e1 = sample(u32x4_extract_lane::<1>(cos), u32x4_extract_lane::<1>(sin));
    let e2 = sample(u32x4_extract_lane::<2>(cos), u32x4_extract_lane::<2>(sin));
    let e3 = sample(u32x4_extract_lane::<3>(cos), u32x4_extract_lane::<3>(sin));
    let interp = |e0: v128, e1: v128, f: v128| {
        let a = i32x4_shuffle::<0, 2, 4, 6>(e0, e1);
        let b = i32x4_shuffle::<1, 3, 5, 7>(e0, e1);
        f32x4_add(a, f32x4_mul(f32x4_sub(b, a), f))
    };
    (
        interp(e0, e1, i32x4_shuffle::<0, 0, 1, 1>(f, f)),
        interp(e2, e3, i32x4_shuffle::<2, 2, 3, 3>(f, f)),
    )
}

/// `(cos, sin)` as a `CQ15` pair per lane of four phases from `COS_Q15` itself: the pairs
/// `[c[i], c[i + 1]]` of the cosine and the sine of every phase as one 32-bit value each,
/// `a` and `b` apart by two shuffles (`a` in output order), then the interpolation of the
/// scalar with `i16x8.q15mulr_sat_s` (see the module documentation: `|b - a| <= 51` and
/// `f15 < 2^15`, so the product never saturates and the 16-bit sums are exact).
#[cfg(not(feature = "nco-tables"))]
#[inline(always)]
pub(crate) fn cos_sin_q15_x4(p: v128) -> v128 {
    // `[c[i], c[i + 1]]` at the byte offset `o = 2 * i`; the index is at most 4095, so both
    // values are inside the 4097 entries of the table.
    let pair = |o: u32| -> u32 {
        let i = (o / 2) as usize;
        match COS_Q15.get(i..i + 2) {
            Some(&[a, b]) => u32::from(a as u16) | u32::from(b as u16) << 16,
            _ => 0,
        }
    };
    let offsets = |p: v128| v128_and(u32x4_shr(p, 19), u32x4_splat(0x1FFE));
    let cos = offsets(p);
    let sin = offsets(i32x4_sub(p, u32x4_splat(1 << 30)));
    // [c a, c b, s a, s b] of samples 0 and 1, then of samples 2 and 3.
    let e01 = u32x4(
        pair(u32x4_extract_lane::<0>(cos)),
        pair(u32x4_extract_lane::<0>(sin)),
        pair(u32x4_extract_lane::<1>(cos)),
        pair(u32x4_extract_lane::<1>(sin)),
    );
    let e23 = u32x4(
        pair(u32x4_extract_lane::<2>(cos)),
        pair(u32x4_extract_lane::<2>(sin)),
        pair(u32x4_extract_lane::<3>(cos)),
        pair(u32x4_extract_lane::<3>(sin)),
    );
    let a = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(e01, e23);
    let b = i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(e01, e23);
    let f = v128_and(u32x4_shr(p, 5), u32x4_splat(0x7FFF));
    let f = v128_or(f, i32x4_shl(f, 16));
    i16x8_add(a, i16x8_q15mulr_sat(i16x8_sub(b, a), f))
}

/// `(cos, sin)` as a `CQ15` pair per lane of four phases, with `i16x8.q15mulr_sat_s`.
#[cfg(feature = "nco-tables")]
#[inline(always)]
pub(crate) fn cos_sin_q15_x4(p: v128) -> v128 {
    let o = v128_and(u32x4_shr(p, 17), u32x4_splat(0x7FF8));
    let pair = |a: u32, b: u32| {
        u64x2(
            bytemuck::cast(entry_q15_at(a)),
            bytemuck::cast(entry_q15_at(b)),
        )
    };
    let e01 = pair(u32x4_extract_lane::<0>(o), u32x4_extract_lane::<1>(o));
    let e23 = pair(u32x4_extract_lane::<2>(o), u32x4_extract_lane::<3>(o));
    let a = i32x4_shuffle::<0, 2, 4, 6>(e01, e23);
    let d = i32x4_shuffle::<1, 3, 5, 7>(e01, e23);
    let f = v128_and(u32x4_shr(p, 5), u32x4_splat(0x7FFF));
    let f = v128_or(f, i32x4_shl(f, 16));
    i16x8_add(a, i16x8_q15mulr_sat(d, f))
}
