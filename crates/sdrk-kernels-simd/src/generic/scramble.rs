//! `scramble` (M49 §5, revised by M49.1 §3): keyed phase scrambling, bit-identical to the
//! scalar on every level.
//!
//! Every lane runs the element formula of the scalar, so the bits follow from the arithmetic.
//!
//! **`b ≤ 2`: the exact quadrant map** (unchanged since M49).
//!
//! 1. *Indices.* The phase bytes are widened to one lane per sample (`pmovzxbd`/`pmovzxbq`,
//!    unpacks on SSE2, `u32x4.extend` on SIMD128) or kept as bytes (NEON); `k = ±p` (`psignd`,
//!    a masked subtraction on AVX-512, `(p ^ m) − m` with `m = −1` for `inverse` elsewhere) and
//!    the quadrant `q` in the low two bits of `(k << 1) >> (b − 1)`. The bits of `p` above `b`
//!    never reach `q`, so `k` needs no mask by `2^b − 1`.
//! 2. *Quadrant.* Swap where `q & 1` (a shuffle and a blend, a masked rotate on AVX-512 `CQ15`, a
//!    blend of the planar `re` and `im` for `C32`), then negate `re` where `(q ^ (q >> 1)) & 1`
//!    and `im` where `(q >> 1) & 1`: `(x ^ m) −sat m` in `CQ15` (32767 for −32768), XOR with the
//!    sign bit in `C32`. The masks come from a table of the four quadrants (`vpermd`, `pshufb`,
//!    `tbl`, `i8x16.swizzle`) or from shifts of `q`.
//!
//! **`b ≥ 3`: one table phasor and one product per sample** (M49.1; no quadrant map, no
//! selection).
//!
//! 1. *Index.* `k = (±p) & (2^b − 1)`.
//! 2. *Phasor.* The `2^b` phasors of `b` phase bits sit at the offset `2^b` of static tables
//!    built at compile time from `COS_F32`/`COS_Q15` of `sdrk-core` (`c = COS[k << (12 − b)]`,
//!    `s = COS[((k << (12 − b)) + 3072) & 4095]`, the entries of the scalar; 512 entries per
//!    table, entries 0 to 7 unused). The per-sample `(c, s)` come, by level and `b` (the forms
//!    chosen by simulated cycles, M49.1 §3, `docs/performance.md`): from an in-register permute
//!    of the `2^b` entries (`vpermd`/`vpermps` up to 8 entries, two and a blend up to 16 on AVX2;
//!    `vpermd`, `vpermi2d`, `vpermq`, `vpermi2q` and blends up to 64 on AVX-512; `tbl`/`tbx` on
//!    NEON up to 16 `C32` and 64 `CQ15` entries), from gathers (AVX-512 above 64 entries; `C32`
//!    then sixteen samples in the planar form), or from one load of the pair per sample (SSE2,
//!    SSE4.2, AVX2 above 16 entries, NEON lane loads above the `tbl` tables, SIMD128). The AVX2
//!    gather form was measured and is slower than the scalar on `alderlake`.
//! 3. *Product.* `CQ15`: `pmaddwd` of the `(re, im)` pairs with `(c, !s)` and `(s, c)`
//!    (`i32x4.dot_i16x8_s`), where `!s = −s − 1` cannot overflow (`s` is −32768 at the
//!    three-quarter turn) and `xi` (an arithmetic shift of the pair by 16) is added back with the
//!    rounding constant `2^14`, then an arithmetic shift by 15 and the saturating pack; on NEON
//!    `smull`/`smlsl`/`smlal` on the planar form and `sqrshrn #15`: the `cq15_mul` of the
//!    scalar, exact in `i32`. `C32`: `(re c − im s, re s + im c)` by two products and one sum
//!    per component in the order of the scalar (planar on every level but AVX-512, which forms
//!    the components as `re c + im (−s)` and `im c + re s`, the same values for every non-NaN
//!    result; NaN by class, D296), no fused multiply-add.
//!
//! A remainder shorter than one vector step runs `scramble_one_c32`/`scramble_one_cq15`.
// The helpers of the level paths are unused on a target without one.
#![cfg_attr(
    not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code, unused_imports, unused_variables)
)]

use fearless_simd::Simd as SimdToken;
use sdrk_core::kernels::scramble::{
    Scramble, check_args, phase_index, scramble_one_c32, scramble_one_cq15,
};
use sdrk_core::tables::{COS_F32, COS_Q15};
use sdrk_core::{C32, CQ15, Result};

use crate::Simd;
use crate::level::dispatch_fn;

/// The entries of the static phasor tables: the `2^b` phasors of `b` phase bits (3 to 8) at
/// the offset `2^b`.
pub(crate) const ENTRIES: usize = 512;

/// The cosine-table indices `(i, (i + 3072) & 4095)` of the entry `e = 2^b + k` (`e ≥ 8`):
/// `i = k << (12 − b)`, the cosine and the sine of the phasor of `k` (M49.1 §1).
const fn table_indices(e: usize) -> (usize, usize) {
    let bits = (usize::BITS - 1 - e.leading_zeros()) as usize;
    let i = (e - (1 << bits)) << (12 - bits);
    (i, (i + 3072) & 4095)
}

/// The cosines `c` of the phasors of every `b` (3 to 8) at the offset `2^b`.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
// Evaluated at compile time: an index out of range is a build error, never a panic at run time.
#[allow(clippy::indexing_slicing)]
pub(crate) static C_F32: [f32; ENTRIES] = {
    let mut t = [0.0; ENTRIES];
    let mut e = 8;
    while e < ENTRIES {
        t[e] = COS_F32[table_indices(e).0];
        e += 1;
    }
    t
};

/// The sines `s` of the phasors, as [`C_F32`].
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[allow(clippy::indexing_slicing)]
pub(crate) static S_F32: [f32; ENTRIES] = {
    let mut t = [0.0; ENTRIES];
    let mut e = 8;
    while e < ENTRIES {
        t[e] = COS_F32[table_indices(e).1];
        e += 1;
    }
    t
};

/// The `C32` phasors as one word `bits(c) | bits(s) << 32` per entry (the per-sample loads and
/// the AVX-512 tables).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[allow(clippy::indexing_slicing)]
pub(crate) static CS_C32: [u64; ENTRIES] = {
    let mut t = [0; ENTRIES];
    let mut e = 8;
    while e < ENTRIES {
        let (i, j) = table_indices(e);
        t[e] = COS_F32[i].to_bits() as u64 | ((COS_F32[j].to_bits() as u64) << 32);
        e += 1;
    }
    t
};

/// The `CQ15` `pmaddwd` operand `(c, !s)` (low half first; `!s = −s − 1`) per entry.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[allow(clippy::indexing_slicing)]
pub(crate) static A_Q15: [u32; ENTRIES] = {
    let mut t = [0; ENTRIES];
    let mut e = 8;
    while e < ENTRIES {
        let (i, j) = table_indices(e);
        t[e] = (COS_Q15[i] as u16) as u32 | (((!COS_Q15[j]) as u16 as u32) << 16);
        e += 1;
    }
    t
};

/// The `CQ15` `pmaddwd` operand `(s, c)` per entry.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[allow(clippy::indexing_slicing)]
pub(crate) static B_Q15: [u32; ENTRIES] = {
    let mut t = [0; ENTRIES];
    let mut e = 8;
    while e < ENTRIES {
        let (i, j) = table_indices(e);
        t[e] = (COS_Q15[j] as u16) as u32 | ((COS_Q15[i] as u16 as u32) << 16);
        e += 1;
    }
    t
};

/// Both `CQ15` operands as one word `a | b << 32` per entry (the per-sample loads of x86).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[allow(clippy::indexing_slicing)]
pub(crate) static AB_Q15: [u64; ENTRIES] = {
    let mut t = [0; ENTRIES];
    let mut e = 8;
    while e < ENTRIES {
        t[e] = A_Q15[e] as u64 | ((B_Q15[e] as u64) << 32);
        e += 1;
    }
    t
};

/// The `CQ15` phasor as `c | s << 16` per entry (the planar per-sample loads of NEON).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[allow(clippy::indexing_slicing)]
pub(crate) static CS_Q15: [u32; ENTRIES] = {
    let mut t = [0; ENTRIES];
    let mut e = 8;
    while e < ENTRIES {
        let (i, j) = table_indices(e);
        t[e] = (COS_Q15[i] as u16) as u32 | ((COS_Q15[j] as u16 as u32) << 16);
        e += 1;
    }
    t
};

/// The entry `e` of a static table (0 outside the table, which a valid entry never is).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
pub(crate) fn at<T: Copy + Default>(t: &[T; ENTRIES], e: usize) -> T {
    t.get(e).copied().unwrap_or_default()
}

/// The constants of one call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// All ones for `inverse` (`k = (p ^ m) − m`), else 0.
    pub(crate) neg: u32,
    /// `b − 1`: `q = ((k << 1) >> (b − 1)) & 3` (`b ≤ 2`).
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    pub(crate) qshift: u32,
    /// `b`.
    pub(crate) bits: u32,
    /// `2^b − 1`: `k = (±p) & mask` (`b ≥ 3`).
    pub(crate) mask: u32,
    /// `2^b`: the offset of the phasors of `b` in the static tables.
    pub(crate) base: u32,
}

impl Plan {
    fn new(bits: u32, inverse: bool) -> Self {
        Self {
            neg: if inverse { u32::MAX } else { 0 },
            qshift: bits - 1,
            bits,
            mask: (1 << bits) - 1,
            base: 1 << bits,
        }
    }

    /// Whether the call takes the phasor and the product (`b ≥ 3`), not the quadrant map.
    #[inline(always)]
    pub(crate) fn phasor(&self) -> bool {
        self.bits >= 3
    }

    /// The number of phasors `2^b`.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    #[inline(always)]
    pub(crate) fn entries(&self) -> usize {
        self.base as usize
    }

    /// The table entry `2^b + ((±p) & (2^b − 1))` of the phase byte `p` (scalar, for the
    /// per-sample loads).
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    #[inline(always)]
    pub(crate) fn entry(&self, p: u8) -> usize {
        ((((u32::from(p) ^ self.neg).wrapping_sub(self.neg)) & self.mask) | self.base) as usize
            & (ENTRIES - 1)
    }

    /// The `2^b` entries of a static table for this call (the in-register tables).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    #[inline(always)]
    pub(crate) fn slice<T>(&self, t: &'static [T; ENTRIES]) -> &'static [T] {
        let b = self.base as usize;
        t.get(b..2 * b).unwrap_or(&[])
    }
}

/// The level path for `CQ15` (samples as `i16` pairs, `re` first; `i16` because a `CQ15` is
/// only 2-byte aligned): returns the number of leading samples done.
#[inline(always)]
fn cq15_level<S: SimdToken>(simd: S, x: &[i16], p: &[u8], y: &mut [i16], plan: &Plan) -> usize {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::scramble::cq15_avx512(t, x, p, y, plan);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::scramble::cq15_avx2(t, x, p, y, plan);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::scramble::cq15_sse4_2(t, x, p, y, plan);
        }
        if let Some(t) = level.as_sse2() {
            return crate::x86::scramble::cq15_sse2(t, x, p, y, plan);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::scramble::cq15(t, x, p, y, plan);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::scramble::cq15(t, x, p, y, plan);
    }
    let _ = (level, x, p, y, plan);
    0
}

/// The level path for `C32` (samples as two `f32`): returns the number of leading samples done.
#[inline(always)]
fn c32_level<S: SimdToken>(simd: S, x: &[f32], p: &[u8], y: &mut [f32], plan: &Plan) -> usize {
    let level = simd.level();
    // `b = 1`: `k = p & 1` in both directions, the binary chip of the shared conventions §A.1
    // (both sign bits flipped where `p & 1`, the bits of the quadrant map with `q = 2 k`; M49.1
    // §5, `scramble_c32_b1`). SSE2, SSE4.2, AVX2, NEON and SIMD128 have a path of their own;
    // AVX-512 takes the lane-mask helper of `sign.rs` at its native width.
    #[cfg(target_arch = "x86_64")]
    if plan.bits == 1 && level.as_avx512().is_none() {
        if let Some(t) = level.as_avx2() {
            return crate::x86::scramble::c32_avx2(t, x, p, y, plan);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::scramble::c32_sse4_2(t, x, p, y, plan);
        }
        if let Some(t) = level.as_sse2() {
            return crate::x86::scramble::c32_sse2(t, x, p, y, plan);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if plan.bits == 1
        && let Some(t) = level.as_neon()
    {
        return crate::aarch64::scramble::c32(t, x, p, y, plan);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if plan.bits == 1
        && let Some(t) = level.as_wasm_simd128()
    {
        return crate::wasm32::scramble::c32(t, x, p, y, plan);
    }
    if plan.bits == 1 {
        return crate::generic::sign::c32_chip_level(
            simd,
            bytemuck::cast_slice(x),
            p,
            bytemuck::cast_slice_mut(y),
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::scramble::c32_avx512(t, x, p, y, plan);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::scramble::c32_avx2(t, x, p, y, plan);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::scramble::c32_sse4_2(t, x, p, y, plan);
        }
        if let Some(t) = level.as_sse2() {
            return crate::x86::scramble::c32_sse2(t, x, p, y, plan);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::scramble::c32(t, x, p, y, plan);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::scramble::c32(t, x, p, y, plan);
    }
    let _ = (level, x, p, y, plan);
    0
}

#[inline(always)]
fn cq15_run<S: SimdToken>(
    simd: S,
    x: &[i16],
    p: &[u8],
    y: &mut [i16],
    plan: &Plan,
    done: &mut usize,
) {
    *done = cq15_level(simd, x, p, y, plan);
}

#[inline(always)]
fn c32_run<S: SimdToken>(
    simd: S,
    x: &[f32],
    p: &[u8],
    y: &mut [f32],
    plan: &Plan,
    done: &mut usize,
) {
    *done = c32_level(simd, x, p, y, plan);
}

// The entries, one function per level (see `dispatch_fn!`).
dispatch_fn!(
    fn run_cq15(x: &[i16], p: &[u8], y: &mut [i16], plan: &Plan, done: &mut usize) => cq15_run
);
dispatch_fn!(
    fn run_c32(x: &[f32], p: &[u8], y: &mut [f32], plan: &Plan, done: &mut usize) => c32_run
);

impl Scramble<CQ15> for Simd {
    fn scramble(
        &self,
        input: &[CQ15],
        phase: &[u8],
        bits: u32,
        inverse: bool,
        output: &mut [CQ15],
    ) -> Result<()> {
        check_args(bits, input.len(), phase.len(), output.len())?;
        let plan = Plan::new(bits, inverse);
        let mut done = 0;
        run_cq15(
            bytemuck::cast_slice(input),
            phase,
            bytemuck::cast_slice_mut(output),
            &plan,
            &mut done,
        );
        // The rest (and everything on a level without a path).
        for ((o, &x), &p) in output.iter_mut().zip(input).zip(phase).skip(done) {
            *o = scramble_one_cq15(x, phase_index(p, bits, inverse), bits)?;
        }
        Ok(())
    }
}

impl Scramble<C32> for Simd {
    fn scramble(
        &self,
        input: &[C32],
        phase: &[u8],
        bits: u32,
        inverse: bool,
        output: &mut [C32],
    ) -> Result<()> {
        check_args(bits, input.len(), phase.len(), output.len())?;
        let plan = Plan::new(bits, inverse);
        let mut done = 0;
        run_c32(
            bytemuck::cast_slice(input),
            phase,
            bytemuck::cast_slice_mut(output),
            &plan,
            &mut done,
        );
        for ((o, &x), &p) in output.iter_mut().zip(input).zip(phase).skip(done) {
            *o = scramble_one_c32(x, phase_index(p, bits, inverse), bits)?;
        }
        Ok(())
    }
}

/// The quadrant masks of the four quadrants, one entry per `q` (used as permute and shuffle
/// tables): swap (`q & 1`), the `CQ15` negation masks (`re` in the low half where
/// `(q ^ (q >> 1)) & 1`, `im` in the high half where `(q >> 1) & 1`) and the `C32` sign bits of
/// `re` and `im`.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) const Q_SWAP: [u32; 4] = [0, u32::MAX, 0, u32::MAX];
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) const Q_NEG: [u32; 4] = [0, 0x0000_FFFF, u32::MAX, 0xFFFF_0000];
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) const Q_SIGN_RE: [u32; 4] = [0, 0x8000_0000, 0x8000_0000, 0];
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) const Q_SIGN_IM: [u32; 4] = [0, 0, 0x8000_0000, 0x8000_0000];
