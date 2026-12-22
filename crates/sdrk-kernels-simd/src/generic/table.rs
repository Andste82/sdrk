//! Vector twins of the cosine-table lookup of the `rotate` and `fm_mod` scalars.
//!
//! The results are bit-exact with `sdrk_core`'s scalar code: the same table entries, the same
//! order of f32 operations (no fused multiply-add) and the same integer arithmetic.
//!
//! # Entry tables (feature `nco-tables`)
//!
//! The scalar interpolates `a + (b - a) * f` between `COS_F32[i]` and `COS_F32[i + 1]` for
//! the cosine (`i` = bits 20 to 31 of the phase) and between `COS_F32[j]` and `COS_F32[j + 1]`
//! for the sine, with `j = (i - 1024) mod 4096`: the sine index is that of `phase - 2^30`, and
//! the low 20 bits of `2^30` are zero. So both lookups depend on `i` alone, and
//! [`COS_SIN_F32`] keeps one 16-byte entry `[cos a, sin a, cos b - cos a, sin b - sin a]` per
//! index (64 KiB), built at compile time with the same f32 subtraction the scalar does at run
//! time. One load per sample replaces four, the low half of an entry is already the interleaved
//! output pair and the high half holds the matching differences, so `a + d * f` comes out in
//! output order. The differences are stored times `2^-20` (exact: they are normal numbers far
//! above the subnormal range), so that they multiply the integer fraction `p & 0xF_FFFF` itself:
//! `(d * 2^-20) * F` is the same real number as the scalar's `d * (F * 2^-20)`, so it rounds
//! to the same f32. [`COS_SIN_Q15`] is the same layout in Q15 (8-byte entries, 32 KiB): the
//! scalar's `a + round_shift((b - a) * f15, 15)` with `f15 < 2^15` is exactly the rounding
//! high multiplication of `pmulhrsw` (SSSE3), `sqrdmulh` (NEON) and `i16x8.q15mulr_sat_s`
//! (SIMD128), whose saturation needs `-32768 * -32768` and cannot occur. The interpolated value
//! lies between `a` and `b`, so the wrapping 16-bit addition is exact and the scalar's final
//! saturation never acts.
//!
//! Without the feature (the default of the backend; the facade enables it on x86-64 and
//! AArch64) the lookups read `COS_F32` and `COS_Q15` directly.
//!
//! # The `C32` oscillator of `rotate` and `oscillate`
//!
//! The scalar of these two kernels does not interpolate linearly: it takes the second-order
//! Taylor step `cos(a + d) = C - d (S + C h)`, `sin(a + d) = S + d (C - S h)` from the table
//! point `a` below the phase (`C = cos a`, `S = sin a`, `d = (p & 0xF_FFFF) * PHASE_UNIT_F32`,
//! `h = d / 2`; `nco_f32` of `sdrk-core`). `NCO_F32` keeps `[C, S, S, -C]` per index (64 KiB,
//! feature `nco-tables`): the low half of an entry is `V = (C, S)`, the high half
//! `W = (S, -C)`, and `V - D (W + V H)` with `D = (d, d)` and `H = (h, h)` is the interleaved
//! output pair. Its sine lane `S - d (-C + S h)` is the scalar's `S + d (C - S h)` bit for bit:
//! the negations are exact and the rounding to nearest is symmetric (a zero of `C - S h`
//! may change its sign, but it is multiplied by `d` and added to `S`, which is not zero then).
//! The NEON path takes the pairs `(C, S)` of [`NCO_PAIRS_F32`] instead and computes the two
//! lanes of the scalar planar (K-oscillate-4); `NCO_F32` is built for x86-64 and SIMD128.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::tables::{COS_F32, COS_Q15, PHASE_UNIT_F32};

/// A quarter turn of the 32-bit phase.
#[cfg(not(feature = "nco-tables"))]
const QUARTER: u32 = 1 << 30;

/// Entries of the interpolation tables, one per table index `i < 4096`.
#[cfg(feature = "nco-tables")]
const ENTRIES: usize = 4096;

/// `2^-20`: the weight of one unit of the interpolation fraction `p & 0xF_FFFF`.
pub(crate) const SCALE: f32 = 1.0 / 1_048_576.0;

/// The f32 interpolation table: `[cos a, sin a, (cos b - cos a) * 2^-20, (sin b - sin a) * 2^-20]`
/// per index, 16-byte aligned so that every entry is one aligned vector load.
#[cfg(feature = "nco-tables")]
#[repr(C, align(16))]
pub(crate) struct CosSinF32(pub(crate) [[f32; 4]; ENTRIES]);

/// The Q15 interpolation table, with the same layout as [`CosSinF32`] in 8-byte entries.
#[cfg(feature = "nco-tables")]
#[repr(C, align(8))]
pub(crate) struct CosSinQ15(pub(crate) [[i16; 4]; ENTRIES]);

/// The f32 table, built at compile time from `COS_F32` (see the module documentation).
#[cfg(feature = "nco-tables")]
#[allow(
    clippy::large_stack_arrays,
    clippy::indexing_slicing,
    reason = "evaluated at compile time: the array is the static itself, and an index out of \
              range would be a compile error"
)]
pub(crate) static COS_SIN_F32: CosSinF32 = {
    let mut t = [[0.0f32; 4]; ENTRIES];
    let mut i = 0;
    while i < ENTRIES {
        let j = (i + 3 * ENTRIES / 4) % ENTRIES;
        let (c, s) = (COS_F32[i], COS_F32[j]);
        t[i] = [
            c,
            s,
            (COS_F32[i + 1] - c) * SCALE,
            (COS_F32[j + 1] - s) * SCALE,
        ];
        i += 1;
    }
    CosSinF32(t)
};

/// The entry table of the `C32` oscillator: `[C, S, S, -C]` per index (see the module
/// documentation), built at compile time from `COS_F32`.
#[cfg(all(
    feature = "nco-tables",
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[allow(
    clippy::large_stack_arrays,
    clippy::indexing_slicing,
    reason = "evaluated at compile time: the array is the static itself, and an index out of \
              range would be a compile error"
)]
pub(crate) static NCO_F32: CosSinF32 = {
    let mut t = [[0.0f32; 4]; ENTRIES];
    let mut i = 0;
    while i < ENTRIES {
        let j = (i + 3 * ENTRIES / 4) % ENTRIES;
        let (c, s) = (COS_F32[i], COS_F32[j]);
        t[i] = [c, s, s, -c];
        i += 1;
    }
    CosSinF32(t)
};

/// The Q15 table, built at compile time from `COS_Q15`. Neighbouring Q15 cosines differ by
/// at most 51, so every difference fits `i16`.
#[cfg(feature = "nco-tables")]
#[allow(
    clippy::large_stack_arrays,
    clippy::indexing_slicing,
    reason = "evaluated at compile time: the array is the static itself, and an index out of \
              range would be a compile error"
)]
pub(crate) static COS_SIN_Q15: CosSinQ15 = {
    let mut t = [[0i16; 4]; ENTRIES];
    let mut i = 0;
    while i < ENTRIES {
        let j = (i + 3 * ENTRIES / 4) % ENTRIES;
        let (c, s) = (COS_Q15[i], COS_Q15[j]);
        t[i] = [c, s, COS_Q15[i + 1] - c, COS_Q15[j + 1] - s];
        i += 1;
    }
    CosSinQ15(t)
};

/// The f32 entry of the table index `i` (below 4096).
#[cfg(feature = "nco-tables")]
#[inline(always)]
pub(crate) fn entry_f32(i: u32) -> [f32; 4] {
    COS_SIN_F32.0.get(i as usize).copied().unwrap_or_default()
}

/// The f32 entry at the byte offset `o` (`16 * i`, below 64 KiB) of the table.
#[cfg(all(
    feature = "nco-tables",
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[inline(always)]
pub(crate) fn entry_f32_at(o: u32) -> [f32; 4] {
    entry_f32(o / 16)
}

/// The entry of [`NCO_F32`] of the table index `i` (below 4096).
#[cfg(all(
    feature = "nco-tables",
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[inline(always)]
pub(crate) fn nco_entry_f32(i: u32) -> [f32; 4] {
    NCO_F32.0.get(i as usize).copied().unwrap_or_default()
}

/// The entry of [`NCO_F32`] at the byte offset `o` (`16 * i`, below 64 KiB).
#[cfg(all(
    feature = "nco-tables",
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[inline(always)]
pub(crate) fn nco_entry_f32_at(o: u32) -> [f32; 4] {
    nco_entry_f32(o / 16)
}

/// The pairs `(C, S)` of the table points of `nco_sin_f32` (`C = COS_F32[i]`,
/// `S = COS_F32[(i + 3072) mod 4096]`, `C` in the low half), one 64-bit word per index
/// (32 KiB): the low halves of the entries of [`NCO_F32`] side by side, so that the word of
/// a phase `q` is at the index `q >> 20` itself (no mask, an address scaled by 8).
#[cfg(feature = "nco-tables")]
#[allow(
    clippy::large_stack_arrays,
    clippy::indexing_slicing,
    reason = "evaluated at compile time: the array is the static itself, and an index out of \
              range would be a compile error"
)]
pub(crate) static NCO_PAIRS_F32: [u64; ENTRIES] = {
    let mut t = [0u64; ENTRIES];
    let mut i = 0;
    while i < ENTRIES {
        let j = (i + 3 * ENTRIES / 4) % ENTRIES;
        let (c, s) = (COS_F32[i].to_bits() as u64, COS_F32[j].to_bits() as u64);
        t[i] = c | (s << 32);
        i += 1;
    }
    t
};

/// The Q15 entry of the table index `i` (below 4096).
#[cfg(feature = "nco-tables")]
#[inline(always)]
pub(crate) fn entry_q15(i: u32) -> [i16; 4] {
    COS_SIN_Q15.0.get(i as usize).copied().unwrap_or_default()
}

/// The Q15 entry at the byte offset `o` (`8 * i`, below 32 KiB) of the table.
#[cfg(all(
    feature = "nco-tables",
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[inline(always)]
pub(crate) fn entry_q15_at(o: u32) -> [i16; 4] {
    entry_q15(o / 8)
}

/// The interpolation fraction `p & 0xF_FFFF` of the f32 lookup as `f32` (exact).
#[inline(always)]
fn fraction_units<S: SimdToken>(p: S::u32s) -> S::f32s {
    let frac: S::i32s = (p & 0xF_FFFFu32).bitcast();
    frac.to_float::<S::f32s>()
}

/// The interleaved `(cos, sin)` of the phases `p` with linear interpolation, as `cos_sin_f32`
/// of the scalar: the pairs of lanes `0..h/2` and of lanes `h/2..h`.
#[inline(always)]
pub(crate) fn cos_sin_f32<S: SimdToken>(simd: S, p: S::u32s) -> (S::f32s, S::f32s) {
    #[cfg(feature = "nco-tables")]
    {
        let h = S::f32s::LEN;
        let f = fraction_units::<S>(p);
        let (ps, fs) = (p.as_slice(), f.as_slice());
        let pair = |i: usize| {
            let lane = i / 2;
            let e = entry_f32(ps.get(lane).copied().unwrap_or(0) >> 20);
            let (a, d) = if i.is_multiple_of(2) {
                (e[0], e[2])
            } else {
                (e[1], e[3])
            };
            a + d * fs.get(lane).copied().unwrap_or(0.0)
        };
        (
            S::f32s::from_fn(simd, pair),
            S::f32s::from_fn(simd, |i| pair(i + h)),
        )
    }
    #[cfg(not(feature = "nco-tables"))]
    {
        let f = fraction_units::<S>(p) * SCALE;
        let idx_c = p >> 20u32;
        let idx_s = (p - QUARTER) >> 20u32;
        let ac = gather_f32(simd, idx_c, 0);
        let bc = gather_f32(simd, idx_c, 1);
        let a_s = gather_f32(simd, idx_s, 0);
        let b_s = gather_f32(simd, idx_s, 1);
        (ac + (bc - ac) * f).interleave(a_s + (b_s - a_s) * f)
    }
}

/// The interleaved `(cos, sin)` of the phases `p` of the `C32` oscillator of `rotate` and
/// `oscillate`, as `nco_f32` of the scalar (see the module documentation): the pairs of
/// lanes `0..h/2` and of lanes `h/2..h`.
#[inline(always)]
pub(crate) fn nco_f32<S: SimdToken>(simd: S, p: S::u32s) -> (S::f32s, S::f32s) {
    let d = fraction_units::<S>(p) * PHASE_UNIT_F32;
    let h = d * 0.5;
    let idx = p >> 20u32;
    let c = gather_f32(simd, idx, 0);
    let s = gather_f32(simd, (idx + 3072u32) & 4095u32, 0);
    let cos = c - d * (s + c * h);
    let sin = s + d * (c - s * h);
    cos.interleave(sin)
}

/// `COS_F32[(i & 4095) + add]` for every lane (the mask keeps the index inside the table).
#[inline(always)]
fn gather_f32<S: SimdToken>(simd: S, idx: S::u32s, add: usize) -> S::f32s {
    let mut it = idx.to_array().into_iter();
    S::f32s::from_fn(simd, |_| {
        let i = it.next().unwrap_or(0) as usize & 0xFFF;
        COS_F32.get(i + add).copied().unwrap_or(0.0)
    })
}

/// `COS_Q15[(i & 4095) + add]` for every lane, widened to `i32`.
#[cfg(not(feature = "nco-tables"))]
#[inline(always)]
fn gather_q15<S: SimdToken>(simd: S, idx: S::u32s, add: usize) -> S::i32s {
    let mut it = idx.to_array().into_iter();
    S::i32s::from_fn(simd, |_| {
        let i = it.next().unwrap_or(0) as usize & 0xFFF;
        i32::from(COS_Q15.get(i + add).copied().unwrap_or(0))
    })
}

/// One interpolated Q15 table value for the index vector `idx` and the fractions `f15`.
#[cfg(not(feature = "nco-tables"))]
#[inline(always)]
fn interp_q15<S: SimdToken>(simd: S, idx: S::u32s, f15: S::i32s) -> S::i32s {
    let a = gather_q15(simd, idx, 0);
    let b = gather_q15(simd, idx, 1);
    a + (((b - a) * f15 + (1 << 14)) >> 15u32)
}

/// `(cos, sin)` of the phases `p` as Q15 values in `i32` lanes, as `cos_sin_q15` of the
/// scalar.
#[inline(always)]
pub(crate) fn cos_sin_q15<S: SimdToken>(simd: S, p: S::u32s) -> (S::i32s, S::i32s) {
    #[cfg(feature = "nco-tables")]
    {
        let v: S::i32s = cos_sin_q15_packed(simd, p).bitcast();
        ((v << 16u32) >> 16u32, v >> 16u32)
    }
    #[cfg(not(feature = "nco-tables"))]
    {
        let f15: S::i32s = ((p >> 5u32) & 0x7FFFu32).bitcast();
        let idx_c = p >> 20u32;
        let idx_s = (p - QUARTER) >> 20u32;
        (
            interp_q15::<S>(simd, idx_c, f15),
            interp_q15::<S>(simd, idx_s, f15),
        )
    }
}

/// `(cos, sin)` of the phases `p` as a `CQ15` pair per 32-bit lane (cosine in the low half),
/// through the level's rounding high multiplication where it has one.
#[cfg(feature = "nco-tables")]
#[inline(always)]
pub(crate) fn cos_sin_q15_packed<S: SimdToken>(simd: S, p: S::u32s) -> S::u32s {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        use fearless_simd::{u32x4, u32x8, u32x16};
        let ps = p.as_slice();
        if let Some(t) = level.as_avx512().filter(|_| ps.len() == 16) {
            let v = crate::x86::table::q15_avx512(t, u32x16::from_slice(t, ps).into());
            return S::u32s::from_slice(simd, u32x16::simd_from(t, v).as_slice());
        }
        if let Some(t) = level.as_avx2().filter(|_| ps.len() == 8) {
            let v = crate::x86::table::q15_avx2(t, u32x8::from_slice(t, ps).into());
            return S::u32s::from_slice(simd, u32x8::simd_from(t, v).as_slice());
        }
        if let Some(t) = level.as_sse4_2().filter(|_| ps.len() == 4) {
            let v = crate::x86::table::q15_sse4_2(t, u32x4::from_slice(t, ps).into());
            return S::u32s::from_slice(simd, u32x4::simd_from(t, v).as_slice());
        }
        if let Some(t) = crate::level::sse2_only(level).filter(|_| ps.len() == 4) {
            let v = crate::x86::table::q15_sse2(t, u32x4::from_slice(t, ps).into());
            return S::u32s::from_slice(simd, u32x4::simd_from(t, v).as_slice());
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon().filter(|_| S::u32s::LEN == 4) {
        use fearless_simd::u32x4;
        let v = crate::aarch64::table::q15_neon(t, u32x4::from_slice(t, p.as_slice()).into());
        return S::u32s::from_slice(simd, u32x4::simd_from(t, v).as_slice());
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128().filter(|_| S::u32s::LEN == 4) {
        use fearless_simd::u32x4;
        let v = crate::wasm32::table::cos_sin_q15_x4(u32x4::from_slice(t, p.as_slice()).into());
        return S::u32s::from_slice(simd, u32x4::simd_from(t, v).as_slice());
    }
    let _ = level;
    let ps = p.as_slice();
    S::u32s::from_fn(simd, |lane| {
        let p = ps.get(lane).copied().unwrap_or(0);
        let [c, s, dc, ds] = entry_q15(p >> 20);
        let f15 = i32::from((p >> 5) as u16 & 0x7FFF);
        let interp =
            |a: i16, d: i16| a.wrapping_add(((i32::from(d) * f15 + (1 << 14)) >> 15) as i16);
        u32::from(interp(c, dc) as u16) | u32::from(interp(s, ds) as u16) << 16
    })
}

#[cfg(all(test, feature = "nco-tables"))]
mod tests {
    extern crate std;

    use std::vec;

    use fearless_simd::{Simd as SimdToken, prelude::*};
    use sdrk_core::tables::{COS_F32, COS_Q15};

    use super::{COS_SIN_F32, COS_SIN_Q15, SCALE, cos_sin_q15_packed, entry_q15};
    use crate::level::dispatch;

    #[test]
    fn every_entry_holds_the_neighbours_of_the_scalar_lookup() {
        for i in 0..4096 {
            let j = (i + 3072) % 4096;
            let [c, s, dc, ds] = COS_SIN_F32.0[i];
            assert_eq!(c.to_bits(), COS_F32[i].to_bits(), "{i}");
            assert_eq!(s.to_bits(), COS_F32[j].to_bits(), "{i}");
            // The scaled differences, and the scaling is exact.
            let (d0, d1) = (COS_F32[i + 1] - COS_F32[i], COS_F32[j + 1] - COS_F32[j]);
            assert_eq!(dc.to_bits(), (d0 * SCALE).to_bits(), "{i}");
            assert_eq!(ds.to_bits(), (d1 * SCALE).to_bits(), "{i}");
            assert_eq!((dc * 1_048_576.0).to_bits(), d0.to_bits(), "{i}");
            assert_eq!((ds * 1_048_576.0).to_bits(), d1.to_bits(), "{i}");
            let [c, s, dc, ds] = COS_SIN_Q15.0[i];
            assert_eq!([c, s], [COS_Q15[i], COS_Q15[j]], "{i}");
            assert_eq!(
                i32::from(dc),
                i32::from(COS_Q15[i + 1]) - i32::from(COS_Q15[i])
            );
            assert_eq!(
                i32::from(ds),
                i32::from(COS_Q15[j + 1]) - i32::from(COS_Q15[j])
            );
        }
    }

    /// Compares the lookup of the level with the scalar form, lane by lane.
    fn check_q15_lookup<S: SimdToken>(simd: S, phases: &[u32]) {
        for ps in phases.chunks_exact(S::u32s::LEN) {
            let got = cos_sin_q15_packed(simd, S::u32s::from_slice(simd, ps));
            for (&p, &got) in ps.iter().zip(got.as_slice()) {
                let [c, s, dc, ds] = entry_q15(p >> 20);
                let f15 = i32::from((p >> 5) as u16 & 0x7FFF);
                let interp = |a: i16, d: i16| {
                    a.wrapping_add(((i32::from(d) * f15 + (1 << 14)) >> 15) as i16)
                };
                let want = u32::from(interp(c, dc) as u16) | u32::from(interp(s, ds) as u16) << 16;
                assert_eq!(got, want, "p={p:#x}");
            }
        }
    }

    #[test]
    fn the_q15_lookup_of_the_level_gives_the_bits_of_the_scalar_lookup() {
        // Every index with the extreme fractions, and scattered phases for the bits between.
        let phases: vec::Vec<u32> = (0..4096u32)
            .flat_map(|i| [i << 20, i << 20 | 0xF_FFFF, i << 20 | 0x8_0010])
            .chain((0..1 << 16).map(|k: u32| k.wrapping_mul(0x9E37_79B9)))
            .collect();
        dispatch!(simd => check_q15_lookup(simd, &phases));
    }

    #[test]
    fn the_tables_are_aligned_to_their_entries() {
        assert_eq!(COS_SIN_F32.0.as_ptr() as usize % 16, 0);
        assert_eq!(COS_SIN_Q15.0.as_ptr() as usize % 8, 0);
    }
}
