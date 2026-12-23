//! The complex FFT for `CQ15`; see the module documentation of `fft`.
//!
//! # Level-specific paths (x86, wasm, AArch64): radix 4 in `i16` lanes
//!
//! After the bit reversal, radix-4 stages (decimation in time; the first one has no twiddles)
//! and, for an odd number of factors 2, one radix-2 stage at the end; the twiddle `w^3k` is the
//! rounded product of `w^k` and `w^2k`. The scaling (see [`HALVING`] and [`EXACT`]):
//!
//! - fixed scaling divides every stage by its radix, `N` in all, as the scalar: every level of
//!   adds halves, except on x86 and wasm from 64 to [`SCALED_FIXED_MAX`] samples, where the
//!   stages but the last one scale `x0` and the twiddles by `2^-2` instead; an input beyond full
//!   scale (magnitude up to `sqrt 2`) scales the first stage by `2^-3` and gives the extra
//!   halving back in a later stage (see [`fixed_fits`]). On NEON the first stage always halves
//!   both levels and tracks its output, and the over-range plan starts at the second stage
//!   when that output is beyond the range (K-fft-20). Every twiddle product rounds each part
//!   (`(c w + 2^14) >> 15`, `pmulhrsw`, `sqrdmulh`, `i16x8.q15mulr_sat_s`; plain SSE2 sums the
//!   two products of a part with `pmaddwd` and rounds once);
//! - block floating point (K-fft-13) shifts every stage by the rule of the scalar ([`bfp_shift`],
//!   K-fft-12) from the largest `re^2 + im^2` of its input, which the previous stage tracks, and
//!   computes the first and the last stage in the form of the scalar ([`EXACT`]): the
//!   twiddle products in `i32` without rounding (`pmaddwd`, `i32x4.dot_i16x8_s`,
//!   `smull`/`smlal`), the four terms of an output summed in `i32` and rounded once to the
//!   output, no saturation; unlike the scalar, `w^3k` is the rounded product of `w^k` and
//!   `w^2k`, and the products are floored far below the LSB of the output before that rounding.
//!   The largest `re^2 + im^2` is an upper bound at SSE2 and on NEON. The stages between
//!   them take the `i16` form of the over-range plan (`x0` and the twiddles scaled by `2^-s`,
//!   every product part rounded, saturating at the edge of the range; [`PLAIN`] for `s = 0`). `w^2k` comes from the table. The form
//!   of a stage follows from its place and its shift, never from the input otherwise
//!   ([`bfp_plan`]).
//!
//! The result is within the contract (tolerance), not bit-identical with the
//! scalar, and its exponent may differ from the scalar's (the output times `2^exponent` is
//! what the contract compares). Different levels give different bits within the tolerance.
//!
//! # Generic code (the levels without such a path, and the sizes below it)
//!
//! Fixed scaling: the radix-2 stages of the scalar, bit for bit: `a` and `c` are loaded as two vectors of interleaved samples each, split into real and
//! imaginary lanes, widened to `i32`, multiplied and summed exactly, rounded
//! (`(P + 2^14) >> 15`), added, shifted with rounding and narrowed with saturation. The twiddles
//! of a vector of butterflies are built once per position and reused for every block, the stages
//! with fewer butterflies per block than lanes regroup two blocks with lane permutations. The
//! products and sums fit `i32` because the twiddles are those of `FftPlan::new`
//! (or the static tables, which hold the same values): `|wr| + |wi| <= 46341`, so
//! `|wr cr - wi ci| <= 46341 * 32768 < 2^31`. Block floating point without a level-specific
//! path is the scalar itself (its radix-4 stages, K-fft-12).

use fearless_simd::{Bytes, Simd as SimdToken, prelude::*};
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, FftScale, Scaling};
use sdrk_core::num::{round_shift, sat16};
use sdrk_core::{CQ15, Q15, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::dispatch;
use crate::util::check_len;

/// Two `i16` vectors: the interleaved samples of `L` butterfly inputs or outputs.
type Pair<S> = (<S as SimdToken>::i16s, <S as SimdToken>::i16s);

/// `sat16(round_shift(v, shift))`.
#[inline(always)]
fn store_q15(v: i64, shift: u32) -> Q15 {
    Q15(sat16(round_shift(v, shift)))
}

/// One radix-2 stage, scalar; the arithmetic of the scalar. Used for the sizes below two
/// vectors of butterflies.
fn stage_scalar(
    data: &mut [CQ15],
    tw: &[CQ15],
    half: usize,
    step: usize,
    inverse: bool,
    shift: u32,
) {
    for block in data.chunks_exact_mut(2 * half) {
        let (lo, hi) = block.split_at_mut(half);
        for (k, (a, c)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
            let w = tw.get(k * step).copied().unwrap_or_default();
            let (wr, wi) = (i64::from(w.re.0), i64::from(w.im.0));
            let wi = if inverse { -wi } else { wi };
            let (cr, ci) = (i64::from(c.re.0), i64::from(c.im.0));
            let tr = round_shift(wr * cr - wi * ci, 15);
            let ti = round_shift(wr * ci + wi * cr, 15);
            let (ar, ai) = (i64::from(a.re.0), i64::from(a.im.0));
            *a = CQ15 {
                re: store_q15(ar + tr, shift),
                im: store_q15(ai + ti, shift),
            };
            *c = CQ15 {
                re: store_q15(ar - tr, shift),
                im: store_q15(ai - ti, shift),
            };
        }
    }
}

/// The twiddles of `L` butterflies widened to `i32`: real parts of the lower and upper half of
/// the lanes, then the imaginary parts, negated for the inverse transform (in `i32`, so that
/// `-(-32768)` is exact).
struct Twiddles<S: SimdToken> {
    re: (S::i32s, S::i32s),
    im: (S::i32s, S::i32s),
}

impl<S: SimdToken> Twiddles<S> {
    #[inline(always)]
    fn new(re: S::i16s, im: S::i16s, inverse: bool) -> Self {
        let (im0, im1) = im.widen();
        Self {
            re: re.widen(),
            im: if inverse { (-im0, -im1) } else { (im0, im1) },
        }
    }
}

/// The twiddles `w[(k0 + i) * step]` for `i < L` as real and imaginary `i16` lanes. Steps 1, 2
/// and 4 load the `L * step` table entries from `k0 * step` and keep every `step`-th by 32-bit
/// unzips; larger steps (stages with few butterflies per block, so few `k0`) gather lane by lane.
#[inline(always)]
fn twiddle_lanes<S: SimdToken>(simd: S, tw: &[i16], k0: usize, step: usize) -> (S::i16s, S::i16s) {
    let l = S::i16s::LEN;
    let contiguous = || -> Option<(S::i16s, S::i16s)> {
        let t = tw.get(2 * k0 * step..2 * (k0 + l) * step)?;
        let mut v = [S::i32s::splat(simd, 0); 8];
        for (slot, chunk) in v.iter_mut().zip(t.chunks_exact(l)) {
            *slot = S::i16s::from_slice(simd, chunk).bitcast::<S::i32s>();
        }
        let mut count = 2 * step;
        while count > 2 {
            for i in 0..count / 2 {
                if let (Some(&x), Some(&y)) = (v.get(2 * i), v.get(2 * i + 1))
                    && let Some(slot) = v.get_mut(i)
                {
                    *slot = x.unzip_low(y);
                }
            }
            count /= 2;
        }
        let [x0, x1, ..] = v.map(Bytes::bitcast::<S::i16s>);
        Some((x0.unzip_low(x1), x0.unzip_high(x1)))
    };
    if matches!(step, 1 | 2 | 4)
        && let Some(w) = contiguous()
    {
        return w;
    }
    let at =
        |i: usize, part: usize| -> i16 { tw.get(2 * (k0 + i) * step + part).copied().unwrap_or(0) };
    (
        S::i16s::from_fn(simd, |i| at(i, 0)),
        S::i16s::from_fn(simd, |i| at(i, 1)),
    )
}

/// `L` butterflies: `a` and `c` hold `L` samples each as two vectors of interleaved samples (in
/// any order of the samples, as long as `a`, `c` and the twiddles agree). Returns the outputs in
/// the same layout and folds them into the running maximum and minimum `range`. Bit-identical
/// with [`stage_scalar`] with the shift `SH`.
#[inline(always)]
fn butterflies<S: SimdToken, const SH: u32>(
    simd: S,
    a: (S::i16s, S::i16s),
    c: (S::i16s, S::i16s),
    w: &Twiddles<S>,
    range: &mut (S::i16s, S::i16s),
) -> (Pair<S>, Pair<S>) {
    let round = S::i32s::splat(simd, 1 << 14);
    let (ar, ai) = (a.0.unzip_low(a.1), a.0.unzip_high(a.1));
    let (cr, ci) = (c.0.unzip_low(c.1), c.0.unzip_high(c.1));
    let (ar0, ar1) = ar.widen();
    let (ai0, ai1) = ai.widen();
    let (cr0, cr1) = cr.widen();
    let (ci0, ci1) = ci.widen();
    let (wr0, wr1) = w.re;
    let (wi0, wi1) = w.im;
    let tr0 = (wr0 * cr0 - wi0 * ci0 + round) >> 15u32;
    let tr1 = (wr1 * cr1 - wi1 * ci1 + round) >> 15u32;
    let ti0 = (wr0 * ci0 + wi0 * cr0 + round) >> 15u32;
    let ti1 = (wr1 * ci1 + wi1 * cr1 + round) >> 15u32;
    // `sat16(round_shift(v, SH))` of two vectors into one.
    let finish = |x: S::i32s, y: S::i32s| -> S::i16s {
        if SH == 0 {
            x.saturating_narrow(y)
        } else {
            let r = S::i32s::splat(simd, 1 << (SH - 1));
            ((x + r) >> SH).saturating_narrow((y + r) >> SH)
        }
    };
    let yar = finish(ar0 + tr0, ar1 + tr1);
    let yai = finish(ai0 + ti0, ai1 + ti1);
    let ycr = finish(ar0 - tr0, ar1 - tr1);
    let yci = finish(ai0 - ti0, ai1 - ti1);
    range.0 = range.0.max(yar).max(yai).max(ycr).max(yci);
    range.1 = range.1.min(yar).min(yai).min(ycr).min(yci);
    (
        (yar.zip_low(yai), yar.zip_high(yai)),
        (ycr.zip_low(yci), ycr.zip_high(yci)),
    )
}

/// One radix-2 stage with the shift `SH` on `data` (interleaved, `n >= 2 L` samples) for
/// `half >= L`, `half < 4` and, with 128-bit vectors, `half == 4`. Returns the largest component
/// magnitude of the output.
#[inline(always)]
fn stage<S: SimdToken, const SH: u32>(
    simd: S,
    data: &mut [i16],
    tw: &[i16],
    half: usize,
    step: usize,
    inverse: bool,
) -> i32 {
    let l = S::i16s::LEN;
    let mut range = (
        S::i16s::splat(simd, i16::MIN),
        S::i16s::splat(simd, i16::MAX),
    );
    let load = |s: &[i16]| S::i16s::from_slice(simd, s);
    if half >= l {
        for k0 in (0..half).step_by(l) {
            let (re, im) = twiddle_lanes(simd, tw, k0, step);
            let w = Twiddles::<S>::new(re, im, inverse);
            for block in data.chunks_exact_mut(4 * half) {
                let (lo, hi) = block.split_at_mut(2 * half);
                let (Some(a), Some(c)) = (
                    lo.get_mut(2 * k0..2 * (k0 + l)),
                    hi.get_mut(2 * k0..2 * (k0 + l)),
                ) else {
                    continue;
                };
                let (a0, a1) = a.split_at_mut(l);
                let (c0, c1) = c.split_at_mut(l);
                let (ya, yc) = butterflies::<S, SH>(
                    simd,
                    (load(a0), load(a1)),
                    (load(c0), load(c1)),
                    &w,
                    &mut range,
                );
                ya.0.store_slice(a0);
                ya.1.store_slice(a1);
                yc.0.store_slice(c0);
                yc.1.store_slice(c1);
            }
        }
    } else {
        // Chunks of `2 L` samples in four vectors; lane `i` of the regrouped `a` and `c` is
        // butterfly `i % half` of its block.
        let w_at = |i: usize, part: usize| -> i16 {
            tw.get(2 * (i % half) * step + part).copied().unwrap_or(0)
        };
        let w = Twiddles::<S>::new(
            S::i16s::from_fn(simd, |i| w_at(i, 0)),
            S::i16s::from_fn(simd, |i| w_at(i, 1)),
            inverse,
        );
        for chunk in data.chunks_exact_mut(4 * l) {
            let (p, q) = chunk.split_at_mut(2 * l);
            let (s0, s1) = p.split_at_mut(l);
            let (s2, s3) = q.split_at_mut(l);
            let v = [load(s0), load(s1), load(s2), load(s3)];
            let (a, c) = regroup::<S>(v, half);
            let (ya, yc) = butterflies::<S, SH>(simd, a, c, &w, &mut range);
            let [o0, o1, o2, o3] = ungroup::<S>(ya, yc, half);
            o0.store_slice(s0);
            o1.store_slice(s1);
            o2.store_slice(s2);
            o3.store_slice(s3);
        }
    }
    i32::from(range.0.reduce_max()).max(-i32::from(range.1.reduce_min()))
}

/// The `a` and `c` samples of four consecutive vectors for `half` = 1 (32-bit unzips), 2 (64-bit
/// unzips) or 4 with 128-bit vectors (`v0`, `v2` are `a`, `v1`, `v3` are `c`).
#[inline(always)]
fn regroup<S: SimdToken>(v: [S::i16s; 4], half: usize) -> (Pair<S>, Pair<S>) {
    let [v0, v1, v2, v3] = v;
    match half {
        1 => {
            let [x0, x1, x2, x3] = [v0, v1, v2, v3].map(Bytes::bitcast::<S::i32s>);
            (
                (x0.unzip_low(x1).bitcast(), x2.unzip_low(x3).bitcast()),
                (x0.unzip_high(x1).bitcast(), x2.unzip_high(x3).bitcast()),
            )
        }
        2 => {
            let [x0, x1, x2, x3] = [v0, v1, v2, v3].map(Bytes::bitcast::<S::f64s>);
            (
                (x0.unzip_low(x1).bitcast(), x2.unzip_low(x3).bitcast()),
                (x0.unzip_high(x1).bitcast(), x2.unzip_high(x3).bitcast()),
            )
        }
        _ => ((v0, v2), (v1, v3)),
    }
}

/// The inverse of [`regroup`].
#[inline(always)]
fn ungroup<S: SimdToken>(
    a: (S::i16s, S::i16s),
    c: (S::i16s, S::i16s),
    half: usize,
) -> [S::i16s; 4] {
    match half {
        1 => {
            let [a0, a1, c0, c1] = [a.0, a.1, c.0, c.1].map(Bytes::bitcast::<S::i32s>);
            [
                a0.zip_low(c0).bitcast(),
                a0.zip_high(c0).bitcast(),
                a1.zip_low(c1).bitcast(),
                a1.zip_high(c1).bitcast(),
            ]
        }
        2 => {
            let [a0, a1, c0, c1] = [a.0, a.1, c.0, c.1].map(Bytes::bitcast::<S::f64s>);
            [
                a0.zip_low(c0).bitcast(),
                a0.zip_high(c0).bitcast(),
                a1.zip_low(c1).bitcast(),
                a1.zip_high(c1).bitcast(),
            ]
        }
        _ => [a.0, c.0, a.1, c.1],
    }
}

// ---------------------------------------------------------------------------------------------
// Bit reversal

/// Swaps `data[i]` and `data[rev(i)]` for `i < rev(i)`, where `rev` reverses the lowest `log2n`
/// bits (scalar; used for sizes too small for the tile method).
fn bit_reverse<T>(data: &mut [T], log2n: u32) {
    let n = data.len();
    if n != 1usize << log2n {
        return;
    }
    let mut j = 0usize;
    for i in 0..n {
        if i < j {
            data.swap(i, j);
        }
        // Increment `j` as a bit-reversed counter.
        let mut bit = n >> 1;
        while bit != 0 && j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
    }
}

/// Reverses `rows` of a `V x V` tile: with `rows[a][c]` as the element `(a, c)` on entry,
/// `rows[k][j]` is the element `(rev(j), rev(k))` on exit (`rev` reverses `log2 V` bits). The
/// network is `log2 V` stages of `zip_low`/`zip_high` between rows at distance 1, 2, 4.
macro_rules! tile_network {
    ($rows:expr, $v:expr) => {{
        let mut d = 1usize;
        while d < $v {
            for r in 0..$v {
                if r & d == 0 {
                    if let (Some(&lo), Some(&hi)) = ($rows.get(r), $rows.get(r + d)) {
                        let (z0, z1) = (lo.zip_low(hi), lo.zip_high(hi));
                        if let Some(x) = $rows.get_mut(r) {
                            *x = z0;
                        }
                        if let Some(x) = $rows.get_mut(r + d) {
                            *x = z1;
                        }
                    }
                }
            }
            d *= 2;
        }
    }};
}

/// In-place bit-reversal permutation of the `n = 2^log2n` samples of `data` (two `i16` each), by
/// tiles: with `V` samples per vector (`u32` lanes), an index is `(a, m, c)` (`a` and `c` of
/// `log2 V` bits) and its reversed index is `(rev c, rev m, rev a)`. The samples with a fixed
/// middle part `m` form a `V x V` tile of `V` vector loads (rows `a`, stride `n / V`); the tile
/// goes to the tile of `rev m`, transposed and reversed in both directions by the zip network of
/// [`tile_network`]. About 1.5 instructions per sample instead of 30 for the scalar loop.
/// `false` (nothing done) below one tile or for a wrong length.
#[inline(always)]
fn bit_reverse_cq15<S: SimdToken>(simd: S, data: &mut [i16], log2n: u32) -> bool {
    let v = S::u32s::LEN;
    let q = v.trailing_zeros();
    if log2n < 2 * q || data.len() != 2 << log2n {
        return false;
    }
    let mid_bits = log2n - 2 * q;
    let stride = 2 * ((1usize << log2n) / v); // lanes between rows
    let width = 2 * v; // lanes of one row
    let zero = S::i16s::splat(simd, Default::default());
    // Local macros, not closures: the vector operations must be inlined into the
    // function that carries the target features.
    macro_rules! load {
        ($tile:expr, $rows:expr) => {
            for (a, slot) in $rows.iter_mut().take(v).enumerate() {
                let off = a * stride + $tile * width;
                let row = data
                    .get(off..off + width)
                    .map_or(zero, |s| S::i16s::from_slice(simd, s));
                *slot = row.bitcast::<S::u32s>();
            }
        };
    }
    macro_rules! store {
        ($tile:expr, $rows:expr) => {
            for (a, row) in $rows.iter().take(v).enumerate() {
                let off = a * stride + $tile * width;
                if let Some(dst) = data.get_mut(off..off + width) {
                    row.bitcast::<S::i16s>().store_slice(dst);
                }
            }
        };
    }
    let blank = zero.bitcast::<S::u32s>();
    for m in 0..1usize << mid_bits {
        let mirror = if mid_bits == 0 {
            0
        } else {
            m.reverse_bits() >> (usize::BITS - mid_bits)
        };
        if mirror < m {
            continue;
        }
        let mut x = [blank; 16];
        load!(m, x);
        tile_network!(x, v);
        if mirror == m {
            store!(m, x);
        } else {
            let mut y = [blank; 16];
            load!(mirror, y);
            tile_network!(y, v);
            store!(mirror, x);
            store!(m, y);
        }
    }
    true
}

// ---------------------------------------------------------------------------------------------
// Driver

/// The transform of `data` at the level of `simd`: the level-specific path where the level has
/// one and `n` is large enough, else (fixed scaling) the bit reversal and the generic radix-2
/// stages. Returns the exponent, or `None` for block floating point without a level-specific
/// path, which the scalar computes (the generic code is the scalar bit for bit).
#[inline(always)]
fn fft_q15_stages<S: SimdToken>(
    simd: S,
    data: &mut [CQ15],
    tw: &[CQ15],
    n: usize,
    log2n: u32,
    stride: usize,
    inverse: bool,
    block_float: bool,
) -> Option<i32> {
    let l = S::i16s::LEN;
    let tw_i16: &[i16] = bytemuck::cast_slice(tw);
    if let Some(exponent) = level_transform(simd, data, tw_i16, log2n, stride, inverse, block_float)
    {
        return Some(exponent);
    }
    if block_float {
        return None;
    }
    if !bit_reverse_cq15::<S>(simd, bytemuck::cast_slice_mut(&mut *data), log2n) {
        bit_reverse(data, log2n);
    }
    for s in 1..=log2n {
        let half = 1usize << (s - 1);
        let step = (n >> s) * stride;
        let regrouped = half >= l || half < 4 || (half == 4 && l == 8);
        if n >= 2 * l && regrouped {
            let d = bytemuck::cast_slice_mut(&mut *data);
            stage::<S, 1>(simd, d, tw_i16, half, step, inverse);
        } else {
            stage_scalar(data, tw, half, step, inverse, 1);
        }
    }
    Some(log2n as i32)
}

/// The transform with the level-specific path of the level of `simd`, if the level has one and
/// `n` is large enough for it; returns the exponent.
#[inline(always)]
fn level_transform<S: SimdToken>(
    simd: S,
    data: &mut [CQ15],
    tw: &[i16],
    log2n: u32,
    stride: usize,
    inverse: bool,
    block_float: bool,
) -> Option<i32> {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return radix4::transform(
                t,
                bytemuck::cast_slice_mut(data),
                tw,
                log2n,
                stride,
                inverse,
                block_float,
            );
        }
        if let Some(t) = level.as_avx2() {
            return radix4::transform(
                t,
                bytemuck::cast_slice_mut(data),
                tw,
                log2n,
                stride,
                inverse,
                block_float,
            );
        }
        if let Some(t) = level.as_sse4_2() {
            return radix4::transform(
                t,
                bytemuck::cast_slice_mut(data),
                tw,
                log2n,
                stride,
                inverse,
                block_float,
            );
        }
        if let Some(t) = level.as_sse2() {
            return radix4::transform(
                t,
                bytemuck::cast_slice_mut(data),
                tw,
                log2n,
                stride,
                inverse,
                block_float,
            );
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        if log2n < 6 {
            return None;
        }
        return Some(crate::aarch64::fft::q15::stages(
            t,
            bytemuck::cast_slice_mut(data),
            tw,
            log2n,
            stride,
            inverse,
            block_float,
        ));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return radix4::transform(
            t,
            bytemuck::cast_slice_mut(data),
            tw,
            log2n,
            stride,
            inverse,
            block_float,
        );
    }
    let _ = (level, data, tw, log2n, stride, inverse, block_float);
    None
}

impl Fft<CQ15> for Simd {
    fn fft<Tw: AsRef<[CQ15]>>(
        &self,
        plan: &FftPlan<CQ15, Tw>,
        data: &mut [CQ15],
        dir: Direction,
        scaling: Scaling,
    ) -> Result<FftScale> {
        let n = plan.len();
        check_len(n, data.len())?;
        let inverse = dir == Direction::Inverse;
        let block_float = scaling == Scaling::BlockFloat;
        let (tw, stride, log2n) = (plan.twiddles(), plan.twiddle_stride(), plan.log2_len());
        // One dispatch per scaling, so that each kernel holds the stages of one scaling only
        // (with both in one function the compiler moved stage functions of fixed scaling out
        // of line, 2 % to 4 % more cycles).
        let exponent = if block_float {
            dispatch!(simd => fft_q15_stages(simd, data, tw, n, log2n, stride, inverse, true))
        } else {
            dispatch!(simd => fft_q15_stages(simd, data, tw, n, log2n, stride, inverse, false))
        };
        match exponent {
            Some(exponent) => Ok(FftScale { exponent }),
            None => Scalar.fft(plan, data, dir, scaling),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Level-specific stages: radix-4 in `i16` lanes

/// The largest sample magnitude that fixed scaling takes with the plain plan (see
/// [`fixed_fits`]), and the bound of the shift of an over-range stage ([`owed_stage`]): a
/// radix-`r` stage with the shift `s` stays in range while `r M / 2^s <= 32770`, `M` the largest
/// complex magnitude of its input (just above full scale; a twiddle product of such an input
/// saturates by at most 3).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const STAGE_LIMIT: u64 = 32_770;

/// The scaling of a level-specific stage. Fixed scaling halves both levels of adds of a radix-4
/// butterfly (the one of a radix-2 one): `(a + b + 1) >> 1` for sums, `(a - b) >> 1` for
/// differences. The stages of the over-range plan (and [`PLAIN`]: adds without scaling) scale
/// instead: `x0` by `2^-s` with rounding and the twiddles of the other inputs to `w 2^-s`
/// (rounded), so that every output is a saturating sum of rounded products. Block floating
/// point is [`EXACT`].
///
/// The halving adds round once per level and keep fixed scaling within 1 dB of the scalar,
/// whose output shrinks by `N`; the scaled twiddles take half the instructions of the adds on
/// x86 and wasm (where a halving add is three instructions) and lose nothing that matters with
/// block floating point, which keeps the data at full scale. With fixed scaling they round the
/// four terms of an output each, which costs up to 3 dB when every stage does it. The error of
/// the last stage dominates (the earlier ones shrink with the data), so x86 and wasm scale the
/// twiddles in all stages but the last one, which halves: within 1 dB of the scalar from 64
/// up to [`SCALED_FIXED_MAX`] samples. Above that size, and on NEON (whose halving adds are
/// single instructions, so that it also takes the sizes below 64), every stage halves. Below 64
/// samples x86 and wasm take the generic code.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const HALVING: u8 = 0;
/// See [`HALVING`].
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const SCALED: u8 = 1;
/// See [`HALVING`].
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const PLAIN: u8 = 2;
/// The first and the last stage of block floating point (K-fft-13), in the form of the scalar
/// (K-fft-12): the twiddle products in `i32` without rounding, the four terms of an output summed
/// in `i32` and rounded once to the output; the shift comes from [`bfp_shift`], so no output
/// saturates. Unlike the scalar, `w^3k` is the rounded product of `w^k` and `w^2k`, and the
/// products are floored far below the LSB of the output before the rounding. On x86 and wasm the products are shifted down
/// by `s + 1` bits and `x0` scaled by `2^(14 - s)`, so that an output is the sum shifted down by 14
/// with rounding; on NEON both levels of adds halve (`shadd`, `shsub` in `i32`) and the output is
/// the sum shifted down by `13 + s` with rounding (`sqrshrn`), the shift in the kind
/// (`EXACT + s`).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const EXACT: u8 = 3;

/// The block-floating-point shift of a radix-`radix` stage (4 or 2) whose input has the largest
/// squared magnitude at most `norm`: the rule of the scalar (K-fft-12), the smallest `s` (at most 3,
/// at most 2 for radix 2) with `radix^2 norm (1 + 2^-13) <= (32766 * 2^s)^2`, so that no output
/// leaves the range of `Q15` (an output is below `radix M (1 + 2^-14) / 2^s + 0.51` in modulus,
/// the twiddles derived by a rounded product included; a corner of magnitude `sqrt 2` fits with
/// the largest shift).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn bfp_shift(norm: u64, radix: u64) -> u32 {
    let max = if radix == 4 { 3 } else { 2 };
    let need = radix * radix * norm;
    let need = need + (need >> 13);
    let mut s = 0;
    while s < max && need > (32_766u64 << s).pow(2) {
        s += 1;
    }
    s
}

/// The twiddle-free first stage of block floating point with the shift 1 on x86 and wasm: the
/// result of [`EXACT`] in `i16` lanes. The shift bounds the inputs below 16384 in magnitude, so
/// the first level of adds is exact, and the second one is `(a + b + 1) >> 1`, a difference as
/// the sum with the negated operand (which fits), the rounding of the scalar. Its value lies
/// past the kinds `EXACT + s` of NEON ([`is_exact`]); it never has twiddles.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const HALF_EXACT: u8 = EXACT + 4;

/// Whether `kind` is one of the exact kinds (`EXACT + s` on NEON, where the shift is part of the
/// kind; `EXACT` elsewhere).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const fn is_exact(kind: u8) -> bool {
    kind >= EXACT && kind <= EXACT + 3
}

/// Whether a stage of `kind` takes `w^2k` from the table: the stages of block floating point
/// (the rounded square of `w^k` costs a tone up to 8 dB at the large sizes).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const fn table_w2(kind: u8) -> bool {
    is_exact(kind) || kind == PLAIN
}

/// The kind and the shift of a stage of block floating point whose input has the largest
/// squared magnitude at most `norm` (K-fft-13): the shift by the rule of the scalar
/// ([`bfp_shift`]) for every stage; [`EXACT`] for the first and the last stage (`exact`), the
/// stages between them in the `i16` form: [`PLAIN`] without a shift, else [`SCALED`].
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn bfp_plan(norm: u64, radix: u64, exact: bool) -> (u8, u32) {
    let s = bfp_shift(norm, radix);
    if exact {
        (EXACT, s)
    } else if s == 0 {
        (PLAIN, s)
    } else {
        (SCALED, s)
    }
}

/// The largest size at which fixed scaling on x86 and wasm uses the scaled twiddles in the
/// stages before the last one (from 64 samples on; see [`HALVING`]).
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SCALED_FIXED_MAX: usize = 8192;

/// The scaling and the shift of a radix-`radix` stage (4 or 2) whose input has the largest
/// squared magnitude `norm` with the bound [`STAGE_LIMIT`] (the over-range plan of fixed
/// scaling, see [`owed_stage`]), or of fixed scaling (`None`: 1 per factor of 2, with the
/// scaling `fixed`).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn plan(norm: Option<u64>, radix: u64, fixed: u8) -> (u8, u32) {
    let levels = if radix == 4 { 2 } else { 1 };
    norm.map_or((fixed, levels), |norm| {
        // radix M / 2^s <= limit, squared; M^2 <= 2^31, so the shift never exceeds levels + 1.
        let mut s = 0;
        while s <= levels && radix * radix * norm > (STAGE_LIMIT * STAGE_LIMIT) << (2 * s) {
            s += 1;
        }
        (if s == 0 { PLAIN } else { SCALED }, s)
    })
}

/// Whether fixed scaling of an input whose largest squared magnitude is at most `norm` stays in
/// the `i16` lanes with the plain plan: the twiddle products of a halving stage are formed at the
/// scale of its input and the outputs of a scaled stage are sums of four terms, so a sample
/// beyond [`STAGE_LIMIT`] (a corner such as `(-1, 1)`, magnitude `sqrt 2`) would saturate them.
/// Such an input takes the over-range plan instead: the twiddle-free first stage scales its
/// inputs by `2^-3`, one halving more, so that its outputs stay below `sqrt 2 / 2` of full scale
/// and the twiddle products of the next stage fit. The halving is owed until a later stage gives
/// it back (see [`owed_stage`]), so the overall scale stays `1 / N`; the last stage saturates
/// where the scalar's output saturates. On NEON the test is made on the output of the first
/// stage instead of the input: that stage halves both levels of its adds, which no input can take
/// out of range (its outputs are averages of four samples), and tracks its output; an output
/// beyond the limit takes the over-range plan from the second stage on, which scales `x0` and the
/// twiddles by `2^-3` (its outputs stay below `sqrt 2 / 2` of full scale) and owes the halving in
/// the same way (K-fft-20).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn fixed_fits(norm: u64) -> bool {
    norm <= STAGE_LIMIT * STAGE_LIMIT
}

/// The shift of a radix-4 stage of the over-range plan (see [`fixed_fits`]) while a halving is
/// owed, and whether it stays owed; such a stage always has the scaling `SCALED`. The last stage
/// gives the halving back (`2^-1`); an earlier stage does as soon as the largest squared
/// magnitude `bound` of its input lets a stage with the shift 1 stay in range (which keeps the
/// data at full scale for the stages after it), else it scales by `2^-2` and tracks its output
/// for the next one.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn owed_stage(bound: u64, last: bool) -> (u32, bool) {
    if last || plan(Some(bound), 4, SCALED).1 <= 1 {
        (1, false)
    } else {
        (2, true)
    }
}

/// The twiddles `w[(k0 + i) * step]` of the samples `i` of one vector, interleaved. Steps 1, 2
/// and 4 load the `step` vectors from `k0 * step` and keep every `step`-th sample by unzips;
/// larger steps (the stages with few butterflies per block, so few `k0`) gather.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn twiddle_vector<T: SimdToken>(t: T, tw: &[i16], k0: usize, step: usize) -> T::i16s {
    let n = T::i16s::LEN;
    let at = 2 * k0 * step;
    if step <= 4
        && step.is_power_of_two()
        && let Some(src) = tw.get(at..at + n * step)
    {
        let mut parts = src
            .chunks_exact(n)
            .map(|s| T::i16s::from_slice(t, s).bitcast());
        let mut next = || parts.next().unwrap_or(T::i32s::splat(t, 0));
        let v: T::i32s = match step {
            1 => next(),
            2 => next().unzip_low(next()),
            _ => next().unzip_low(next()).unzip_low(next().unzip_low(next())),
        };
        return v.bitcast();
    }
    T::i16s::from_fn(t, |i| {
        tw.get(2 * (k0 + i / 2) * step + i % 2)
            .copied()
            .unwrap_or(0)
    })
}

/// The twiddles of one vector from `chunk`, the `STEP` vectors of table entries from its first
/// position: every `STEP`-th sample, by unzips.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn twiddle_chunk<T: SimdToken, const STEP: usize>(t: T, chunk: &[i16]) -> T::i16s {
    let n = T::i16s::LEN;
    let p0 = vector_at(t, chunk, 0);
    let v: T::i32s = match STEP {
        1 => p0,
        2 => p0.unzip_low(vector_at(t, chunk, n)),
        _ => p0
            .unzip_low(vector_at(t, chunk, n))
            .unzip_low(vector_at(t, chunk, 2 * n).unzip_low(vector_at(t, chunk, 3 * n))),
    };
    v.bitcast()
}

/// The vector of `chunk` from `at`, as `i32` lanes (zero past the end).
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn vector_at<T: SimdToken>(t: T, chunk: &[i16], at: usize) -> T::i32s {
    chunk
        .get(at..at + T::i16s::LEN)
        .map_or(T::i32s::splat(t, 0), |s| {
            T::i16s::from_slice(t, s).bitcast()
        })
}

/// The radix-4 stages on x86 and wasm.
///
/// The samples stay interleaved. A twiddle product rounds every part (`pmulhrsw`,
/// `i16x8.q15mulr_sat_s`; on plain SSE2 the two products of a part are summed exactly with
/// `pmaddwd` and rounded once): `(cr wr - ci wi, ci wr + cr wi)` is the saturating sum of `c` times
/// `(wr, wr)` and the swapped `c` times `(-wi, wi)`. The halving adds (see [`HALVING`]) are the
/// unsigned rounding average (`pavgw`, `avgr_u`) of the lanes offset by 2^15, `(a + b + 1) >> 1`,
/// and, for the differences, the average with the complement, `(a - b) >> 1`. The block-float
/// shift comes from the largest `re^2 + im^2` (`pmaddwd` of the outputs with themselves).
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) mod radix4 {
    use core::hint::black_box;

    use fearless_simd::{Simd as SimdToken, prelude::*};

    use super::{
        EXACT, HALF_EXACT, HALVING, PLAIN, SCALED, bfp_plan, bfp_shift, fixed_fits, owed_stage,
        plan, table_w2,
    };

    /// The operations of the radix-4 stages that `fearless_simd` does not offer. A "block" is a
    /// 128-bit part of a vector (4 samples); the operations work within each block.
    pub(crate) trait Radix4: SimdToken {
        /// A twiddle vector in the form of [`Radix4::cmul`].
        type Twiddle: Copy;
        /// The twiddles `w` (interleaved, one per sample, no part at -32768) for the forward
        /// transform, or conjugated for the inverse one.
        fn twiddle(self, w: Self::i16s, inverse: bool, s: Self::Swap) -> Self::Twiddle;
        /// The product of every sample of `c` with its twiddle, each part rounded and saturated.
        fn cmul(self, c: Self::i16s, w: Self::Twiddle, s: Self::Swap) -> Self::i16s;
        /// The twiddles `w` (as for [`Radix4::twiddle`]) as the coefficient pairs of
        /// [`Radix4::madd`] for the real and the imaginary part of `c w`: `(wr, -wi)` and
        /// `(wi, wr)` per sample (forward), `(wr, wi)` and `(-wi, wr)` (inverse).
        fn twiddle_exact(self, w: Self::i16s, inverse: bool, s: Self::Swap) -> Self::Twiddle;
        /// The exact products `c w` of [`EXACT`] shifted down by `shift` bits (a floor): the
        /// real parts and the imaginary parts of the samples of `c` in `i32` lanes.
        fn product(self, c: Self::i16s, w: Self::Twiddle, shift: u32) -> [Self::i32s; 2];
        /// `a0 b0 + a1 b1` of every pair of `i16` lanes, exact in `i32` (`pmaddwd`).
        fn madd(self, a: Self::i16s, b: Self::i16s) -> Self::i32s;
        /// The outputs `a` and `b` of [`EXACT`] (real and imaginary parts in `i32` lanes), each
        /// part shifted down by 14 bits (the rounding constant is in the sums) and narrowed with
        /// saturation, as interleaved samples.
        fn narrow2(self, a: [Self::i32s; 2], b: [Self::i32s; 2]) -> (Self::i16s, Self::i16s);
        /// [`Radix4::cmul`] of two vectors, which some levels finish together.
        #[inline(always)]
        fn cmul2(
            self,
            a: (Self::i16s, Self::Twiddle),
            b: (Self::i16s, Self::Twiddle),
            s: Self::Swap,
        ) -> (Self::i16s, Self::i16s) {
            (self.cmul(a.0, a.1, s), self.cmul(b.0, b.1, s))
        }
        /// The operands of [`Radix4::swap`] and [`Radix4::twiddle`] that stay in registers (the
        /// `pshufb` patterns: as constants, LLVM may lower them to two shuffles), or `()`.
        type Swap: Copy;
        /// The value of [`Radix4::Swap`].
        fn swap_pattern(self) -> Self::Swap;
        /// `v 2^-shift` with rounding, `1 <= shift <= 3`.
        fn scale(self, v: Self::i16s, shift: u32) -> Self::i16s;
        /// Both `i16` lanes of every sample exchanged.
        fn swap(self, v: Self::i16s, s: Self::Swap) -> Self::i16s;
        /// `(a + b + 1) >> 1` of the lanes taken as unsigned.
        fn avg_u(self, a: Self::i16s, b: Self::i16s) -> Self::i16s;
        /// `acc` with `re^2 + im^2` of every sample of `v` folded in, as [`Radix4::norm_bound`]
        /// reads it (starting from zero).
        fn max_norm(self, acc: Self::u32s, v: Self::i16s) -> Self::u32s;
        /// An upper bound of the largest `re^2 + im^2` folded into `acc` (`2^31` for the sample
        /// `(-32768, -32768)`).
        fn norm_bound(self, acc: Self::u32s) -> u64;
        /// A tile of `V` vectors of `V` samples each (`V` samples per vector).
        type Tile: Copy + AsRef<[Self::i16s]> + AsMut<[Self::i16s]>;
        /// A tile of vectors `v`.
        fn tile(self, v: Self::i16s) -> Self::Tile;
        /// The transposition of a tile in place: sample `j` of vector `i` becomes sample `i` of
        /// vector `j`.
        fn transpose(self, x: &mut Self::Tile);
        /// For vectors of more than one block: the quarters `q` (blocks) of the groups of 16
        /// samples in `x` as vector `q` of the result, the groups in their order.
        fn quarters(self, x: [Self::i16s; 4]) -> [Self::i16s; 4];
        /// The inverse of [`Radix4::quarters`].
        fn unquarters(self, x: [Self::i16s; 4]) -> [Self::i16s; 4];
    }

    /// [`Radix4::twiddle_exact`] from [`Radix4::swap`]: `(wr, -wi)` and `(wi, wr)` per sample
    /// (forward), `(wr, wi)` and `(-wi, wr)` (inverse); no part of `w` is -32768.
    #[inline(always)]
    pub(crate) fn madd_pairs<T: Radix4>(
        t: T,
        w: T::i16s,
        inverse: bool,
        s: T::Swap,
    ) -> (T::i16s, T::i16s) {
        let alternate =
            |re: i16, im: i16| T::i16s::from_fn(t, |i| if i % 2 == 0 { re } else { im });
        let swapped = t.swap(w, s);
        if inverse {
            (w, swapped * alternate(-1, 1))
        } else {
            (w * alternate(1, -1), swapped)
        }
    }

    /// The constants of a stage, kept in registers: LLVM would otherwise reload the splats from
    /// memory in every iteration of the loops.
    struct Consts<T: Radix4> {
        /// See [`Radix4::Swap`].
        swap: T::Swap,
        /// The offset between signed and unsigned lanes, 2^15.
        bias: T::i16s,
        /// All bits set.
        ones: T::i16s,
        /// `swap(d) * rot` is `-j d` (forward) or `j d` (inverse).
        rot: T::i16s,
        /// `swap(d) ^ minus_im` and `^ minus_re` are the offset lanes of `-j d` and `j d` for the
        /// halving differences (forward; exchanged for the inverse transform).
        minus_im: T::i16s,
        minus_re: T::i16s,
        /// The smallest twiddle part, -32767.
        floor: T::i16s,
        /// The shift of the stage.
        shift: u32,
        /// The direction.
        inverse: bool,
        /// [`EXACT`]: the [`Radix4::madd`] pairs `(2^(14 - shift), 0)` and `(0, 2^(14 - shift))`
        /// that scale the real and the imaginary part of an input without twiddle.
        unit: (T::i16s, T::i16s),
        /// [`EXACT`]: the rounding constant of the output, `2^13`.
        half: T::i32s,
    }

    impl<T: Radix4> Consts<T> {
        #[inline(always)]
        fn new<const KIND: u8>(t: T, inverse: bool, shift: u32) -> Self {
            let alternate =
                |re: i16, im: i16| T::i16s::from_fn(t, |i| if i % 2 == 0 { re } else { im });
            let (minus_im, minus_re) = (alternate(0, -1), alternate(-1, 0));
            Self {
                swap: black_box(t.swap_pattern()),
                bias: black_box(T::i16s::splat(t, i16::MIN)),
                ones: black_box(T::i16s::splat(t, -1)),
                rot: black_box(if inverse {
                    alternate(-1, 1)
                } else {
                    alternate(1, -1)
                }),
                minus_im: black_box(if inverse { minus_re } else { minus_im }),
                minus_re: black_box(if inverse { minus_im } else { minus_re }),
                floor: black_box(T::i16s::splat(t, -i16::MAX)),
                shift,
                inverse,
                // Only `EXACT` keeps these in registers (in the other kinds they are unused).
                unit: if KIND == EXACT {
                    black_box({
                        let f = 1i16 << (14 - shift.min(14));
                        (alternate(f, 0), alternate(0, f))
                    })
                } else {
                    (T::i16s::splat(t, 0), T::i16s::splat(t, 0))
                },
                half: if KIND == EXACT {
                    black_box(T::i32s::splat(t, 1 << 13))
                } else {
                    T::i32s::splat(t, 0)
                },
            }
        }
    }

    /// The radix-4 butterflies of one vector of groups: `x0` and the products `b2 = x1 w^2k`,
    /// `b1 = x2 w^k`, `b3 = x3 w^3k` (the inputs are in bit-reversed order). With [`HALVING`]
    /// both levels of adds halve, else they saturate.
    #[inline(always)]
    fn butterfly<T: Radix4, const KIND: u8>(
        t: T,
        x0: T::i16s,
        b2: T::i16s,
        b1: T::i16s,
        b3: T::i16s,
        k: &Consts<T>,
    ) -> [T::i16s; 4] {
        if KIND == HALF_EXACT {
            // `(a + b + 1) >> 1` of the second level, a difference as the sum with the negated
            // operand; the shift 1 bounds every operand below 2^15 in magnitude.
            let half = |a: T::i16s, b: T::i16s| t.avg_u(a ^ k.bias, b ^ k.bias) ^ k.bias;
            let zero = T::i16s::splat(t, 0);
            let (p, q) = (x0 + b2, x0 - b2);
            let (r, d) = (b1 + b3, b1 - b3);
            // q -+ j d is q plus `swap(d)` with the imaginary (real) lanes negated.
            let e = t.swap(d, k.swap);
            return [
                half(p, r),
                half(q, (e ^ k.minus_im) - k.minus_im),
                half(p, zero - r),
                half(q, (e ^ k.minus_re) - k.minus_re),
            ];
        }
        if KIND == HALVING {
            // Offset lanes throughout: y1 = q -+ j d and y3 = q +- j d halve with the complement
            // of the part that is subtracted.
            let (x0, b2, b1, b3) = (x0 ^ k.bias, b2 ^ k.bias, b1 ^ k.bias, b3 ^ k.bias);
            let (p, q) = (t.avg_u(x0, b2), t.avg_u(x0, b2 ^ k.ones));
            let (r, d) = (t.avg_u(b1, b3), t.avg_u(b1, b3 ^ k.ones));
            let e = t.swap(d, k.swap);
            return [
                t.avg_u(p, r) ^ k.bias,
                t.avg_u(q, e ^ k.minus_im) ^ k.bias,
                t.avg_u(p, r ^ k.ones) ^ k.bias,
                t.avg_u(q, e ^ k.minus_re) ^ k.bias,
            ];
        }
        let (p, q) = (x0.saturating_add(b2), x0.saturating_sub(b2));
        let (r, d) = (b1.saturating_add(b3), b1.saturating_sub(b3));
        // |d| stays below 2^15, so its negation fits: block floating point keeps it at most
        // 16385; with scaled fixed scaling `b1` and `b3` are products with `w / 4`, at most
        // 46341 / 4 per part, so |d| <= 23171.
        let e = t.swap(d, k.swap) * k.rot;
        [
            p.saturating_add(r),
            q.saturating_add(e),
            p.saturating_sub(r),
            q.saturating_sub(e),
        ]
    }

    /// The radix-4 butterflies of [`EXACT`] on the real and imaginary parts in `i32` lanes: `x0`
    /// (scaled, with the rounding constant) and the products `b2`, `b1`, `b3`, as in
    /// [`butterfly`]; the outputs are sums, exact.
    #[inline(always)]
    fn butterfly_exact<T: Radix4>(
        x0: [T::i32s; 2],
        b2: [T::i32s; 2],
        b1: [T::i32s; 2],
        b3: [T::i32s; 2],
        inverse: bool,
    ) -> [[T::i32s; 2]; 4] {
        let p = [x0[0] + b2[0], x0[1] + b2[1]];
        let q = [x0[0] - b2[0], x0[1] - b2[1]];
        let r = [b1[0] + b3[0], b1[1] + b3[1]];
        let d = [b1[0] - b3[0], b1[1] - b3[1]];
        // q - j d = (qr + di, qi - dr), q + j d = (qr - di, qi + dr).
        let minus = [q[0] + d[1], q[1] - d[0]];
        let plus = [q[0] - d[1], q[1] + d[0]];
        let (y1, y3) = if inverse {
            (plus, minus)
        } else {
            (minus, plus)
        };
        [
            [p[0] + r[0], p[1] + r[1]],
            y1,
            [p[0] - r[0], p[1] - r[1]],
            y3,
        ]
    }

    /// The twiddles of the butterflies of a stage from `w^k` (`w1`) and `w^2k` (`w2`; `None`:
    /// the rounded square of `w1`, cheaper than a gather), no part below -32767: for `x1`
    /// (`w^2k`), `x2` (`w^k`) and `x3` (`w^3k`, the rounded product of the other two), scaled by
    /// `2^-shift` for [`SCALED`].
    #[inline(always)]
    fn twiddles<T: Radix4, const KIND: u8>(
        t: T,
        w1: T::i16s,
        w2: Option<T::i16s>,
        inverse: bool,
        k: &Consts<T>,
    ) -> [T::Twiddle; 3] {
        let w1 = w1.max(k.floor);
        let w2 = w2
            .unwrap_or_else(|| t.cmul(w1, t.twiddle(w1, false, k.swap), k.swap))
            .max(k.floor);
        let w3 = t
            .cmul(w1, t.twiddle(w2, false, k.swap), k.swap)
            .max(k.floor);
        if KIND == EXACT {
            return [
                t.twiddle_exact(w2, inverse, k.swap),
                t.twiddle_exact(w1, inverse, k.swap),
                t.twiddle_exact(w3, inverse, k.swap),
            ];
        }
        let (w1, w2, w3) = if KIND == SCALED {
            (
                t.scale(w1, k.shift),
                t.scale(w2, k.shift),
                t.scale(w3, k.shift),
            )
        } else {
            (w1, w2, w3)
        };
        [
            t.twiddle(w2, inverse, k.swap),
            t.twiddle(w1, inverse, k.swap),
            t.twiddle(w3, inverse, k.swap),
        ]
    }

    /// Scaling, products, butterflies and tracking of one group of four input vectors (`w`:
    /// `None` for the twiddle-free first stage).
    #[inline(always)]
    fn group<T: Radix4, const KIND: u8, const TRACK: bool>(
        t: T,
        x: [T::i16s; 4],
        w: Option<&[T::Twiddle; 3]>,
        k: &Consts<T>,
        norm: &mut T::u32s,
    ) -> [T::i16s; 4] {
        let [x0, x1, x2, x3] = x;
        if KIND == EXACT {
            let widen = |v: T::i16s| [t.madd(v, k.unit.0), t.madd(v, k.unit.1)];
            let [r0, i0] = widen(x0);
            let base = [r0 + k.half, i0 + k.half];
            let (b2, b1, b3) = if let Some(&[w2, w1, w3]) = w {
                let sh = k.shift + 1;
                (
                    t.product(x1, w2, sh),
                    t.product(x2, w1, sh),
                    t.product(x3, w3, sh),
                )
            } else {
                (widen(x1), widen(x2), widen(x3))
            };
            let [y0, y1, y2, y3] = butterfly_exact::<T>(base, b2, b1, b3, k.inverse);
            let (y0, y1) = t.narrow2(y0, y1);
            let (y2, y3) = t.narrow2(y2, y3);
            let y = [y0, y1, y2, y3];
            if TRACK {
                for v in y {
                    *norm = t.max_norm(*norm, v);
                }
            }
            return y;
        }
        let x0 = if KIND == SCALED {
            t.scale(x0, k.shift)
        } else {
            x0
        };
        let (b2, b1, b3) = if let Some(&[w2, w1, w3]) = w {
            let (b1, b3) = t.cmul2((x2, w1), (x3, w3), k.swap);
            (t.cmul(x1, w2, k.swap), b1, b3)
        } else if KIND == SCALED {
            (
                t.scale(x1, k.shift),
                t.scale(x2, k.shift),
                t.scale(x3, k.shift),
            )
        } else {
            (x1, x2, x3)
        };
        let y = butterfly::<T, KIND>(t, x0, b2, b1, b3, k);
        if TRACK {
            for v in y {
                *norm = t.max_norm(*norm, v);
            }
        }
        y
    }

    /// The groups `k0..k0 + V` of every block of a radix-4 stage with the quarter `h >= V`.
    #[inline(always)]
    fn blocks<T: Radix4, const KIND: u8, const TRACK: bool>(
        t: T,
        data: &mut [i16],
        h: usize,
        k0: usize,
        w: &[T::Twiddle; 3],
        k: &Consts<T>,
        norm: &mut T::u32s,
    ) {
        let len = T::i16s::LEN;
        let at = 2 * k0..2 * k0 + len;
        if at.end > 2 * h {
            return;
        }
        for block in data.chunks_exact_mut(8 * h) {
            let (lo, hi) = block.split_at_mut(4 * h);
            let (s0, s1) = lo.split_at_mut(2 * h);
            let (s2, s3) = hi.split_at_mut(2 * h);
            let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
                s0.get_mut(at.clone()),
                s1.get_mut(at.clone()),
                s2.get_mut(at.clone()),
                s3.get_mut(at.clone()),
            ) else {
                continue;
            };
            let x = [
                T::i16s::from_slice(t, s0),
                T::i16s::from_slice(t, s1),
                T::i16s::from_slice(t, s2),
                T::i16s::from_slice(t, s3),
            ];
            let [y0, y1, y2, y3] = group::<T, KIND, TRACK>(t, x, Some(w), k, norm);
            y0.store_slice(s0);
            y1.store_slice(s1);
            y2.store_slice(s2);
            y3.store_slice(s3);
        }
    }

    /// A radix-4 stage of one block (the last one of an even number of factors 2) with the
    /// twiddle step `STEP` (1 or 2): the quarters and the twiddles walked together, without a
    /// bounds check per group.
    #[inline(always)]
    fn single_block<T: Radix4, const KIND: u8, const TRACK: bool, const STEP: usize>(
        t: T,
        data: &mut [i16],
        tw: &[i16],
        inverse: bool,
        k: &Consts<T>,
        norm: &mut T::u32s,
    ) {
        let len = T::i16s::LEN;
        let quarter = data.len() / 4;
        let (lo, hi) = data.split_at_mut(2 * quarter);
        let (q0, q1) = lo.split_at_mut(quarter);
        let (q2, q3) = hi.split_at_mut(quarter);
        let groups = q0
            .chunks_exact_mut(len)
            .zip(q1.chunks_exact_mut(len))
            .zip(q2.chunks_exact_mut(len).zip(q3.chunks_exact_mut(len)));
        let w1 = tw.chunks_exact(len * STEP);
        let w2 = tw.chunks_exact(2 * len * STEP);
        for (((s0, s1), (s2, s3)), (c1, c2)) in groups.zip(w1.zip(w2)) {
            let (w1, w2) = if STEP == 1 {
                (
                    super::twiddle_chunk::<T, 1>(t, c1),
                    super::twiddle_chunk::<T, 2>(t, c2),
                )
            } else {
                (
                    super::twiddle_chunk::<T, 2>(t, c1),
                    super::twiddle_chunk::<T, 4>(t, c2),
                )
            };
            let w = twiddles::<T, KIND>(t, w1, Some(w2), inverse, k);
            let x = [
                T::i16s::from_slice(t, s0),
                T::i16s::from_slice(t, s1),
                T::i16s::from_slice(t, s2),
                T::i16s::from_slice(t, s3),
            ];
            let [y0, y1, y2, y3] = group::<T, KIND, TRACK>(t, x, Some(&w), k, norm);
            y0.store_slice(s0);
            y1.store_slice(s1);
            y2.store_slice(s2);
            y3.store_slice(s3);
        }
    }

    /// One radix-4 stage with the quarter `h` (blocks of `4 h` samples); returns the largest
    /// squared magnitude of the output if `TRACK`.
    #[allow(
        clippy::large_stack_frames,
        reason = "the lint counts the vectors of the inlined exact butterflies (`EXACT`, `i32` \
                  lanes) before optimization; the loops keep them in registers"
    )]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn stage<T: Radix4, const KIND: u8, const TRACK: bool>(
        t: T,
        data: &mut [i16],
        tw: &[i16],
        h: usize,
        step: usize,
        inverse: bool,
        shift: u32,
    ) -> u64 {
        let len = T::i16s::LEN;
        let samples = len / 2;
        let k = Consts::<T>::new::<KIND>(t, inverse, shift);
        let mut norm = T::u32s::splat(t, 0);
        if 8 * h == data.len() && step == 1 {
            single_block::<T, KIND, TRACK, 1>(t, data, tw, inverse, &k, &mut norm);
        } else if 8 * h == data.len() && step == 2 {
            single_block::<T, KIND, TRACK, 2>(t, data, tw, inverse, &k, &mut norm);
        } else if h >= samples {
            // The twiddle vectors of consecutive positions `k0` from consecutive chunks of the
            // table where the steps allow it (`w^k` up to step 4, `w^2k` up to step 2).
            let positions = (0..h / samples).map(|i| i * samples);
            match step {
                1 => {
                    let chunks = tw.chunks_exact(len).zip(tw.chunks_exact(2 * len));
                    for (k0, (c1, c2)) in positions.zip(chunks) {
                        let w1 = super::twiddle_chunk::<T, 1>(t, c1);
                        let w2 = super::twiddle_chunk::<T, 2>(t, c2);
                        let w = twiddles::<T, KIND>(t, w1, Some(w2), inverse, &k);
                        blocks::<T, KIND, TRACK>(t, data, h, k0, &w, &k, &mut norm);
                    }
                }
                2 => {
                    let chunks = tw.chunks_exact(2 * len).zip(tw.chunks_exact(4 * len));
                    for (k0, (c1, c2)) in positions.zip(chunks) {
                        let w1 = super::twiddle_chunk::<T, 2>(t, c1);
                        let w2 = super::twiddle_chunk::<T, 4>(t, c2);
                        let w = twiddles::<T, KIND>(t, w1, Some(w2), inverse, &k);
                        blocks::<T, KIND, TRACK>(t, data, h, k0, &w, &k, &mut norm);
                    }
                }
                4 => {
                    for (k0, c1) in positions.zip(tw.chunks_exact(4 * len)) {
                        let w1 = super::twiddle_chunk::<T, 4>(t, c1);
                        // EXACT takes `w^2k` from the table (the rounded square costs a tone
                        // up to 8 dB at the large sizes); one gather serves every block.
                        let w2 = table_w2(KIND).then(|| super::twiddle_vector(t, tw, k0, 8));
                        let w = twiddles::<T, KIND>(t, w1, w2, inverse, &k);
                        blocks::<T, KIND, TRACK>(t, data, h, k0, &w, &k, &mut norm);
                    }
                }
                _ => {
                    for k0 in positions {
                        let w1 = super::twiddle_vector(t, tw, k0, step);
                        let w2 = table_w2(KIND).then(|| super::twiddle_vector(t, tw, k0, 2 * step));
                        let w = twiddles::<T, KIND>(t, w1, w2, inverse, &k);
                        blocks::<T, KIND, TRACK>(t, data, h, k0, &w, &k, &mut norm);
                    }
                }
            }
        } else {
            // `h` 4 with vectors of more than one block: four vectors at a time, regrouped so
            // that vector `q` holds the inputs `x_q` (whole blocks) of the groups; the twiddle of
            // a sample is that of its position in a block.
            let at = |m: usize| {
                T::i16s::from_fn(t, |i| {
                    tw.get(2 * m * (i / 2 % h) * step + i % 2)
                        .copied()
                        .unwrap_or(0)
                })
            };
            let w2 = table_w2(KIND).then(|| at(2));
            let w = twiddles::<T, KIND>(t, at(1), w2, inverse, &k);
            for chunk in data.chunks_exact_mut(4 * len) {
                let (lo, hi) = chunk.split_at_mut(2 * len);
                let (s0, s1) = lo.split_at_mut(len);
                let (s2, s3) = hi.split_at_mut(len);
                let x = t.quarters([
                    T::i16s::from_slice(t, s0),
                    T::i16s::from_slice(t, s1),
                    T::i16s::from_slice(t, s2),
                    T::i16s::from_slice(t, s3),
                ]);
                let y = group::<T, KIND, TRACK>(t, x, Some(&w), &k, &mut norm);
                let [y0, y1, y2, y3] = t.unquarters(y);
                y0.store_slice(s0);
                y1.store_slice(s1);
                y2.store_slice(s2);
                y3.store_slice(s3);
            }
        }
        t.norm_bound(norm)
    }

    /// `x` with its lowest `bits` bits reversed.
    #[inline(always)]
    fn reverse(x: usize, bits: u32) -> usize {
        if bits == 0 {
            0
        } else {
            x.reverse_bits() >> (usize::BITS - bits)
        }
    }

    /// The bit reversal and the first radix-4 stage (`h` 1, no twiddles) in one pass, by tiles.
    ///
    /// With `V` samples per vector, the index of a sample is `(a, m, c)` (`a` and `c` of
    /// `log2 V` bits) and the reversed index `(rev c, rev m, rev a)`. The samples with a fixed
    /// middle part `m` form a tile of `V` vectors (rows `a`, `N / V` samples apart) that goes to
    /// the tile `rev m`, transposed with both indices reversed: output row `r` is the
    /// transposition of the rows taken in reversed order, at the reversed position. The four
    /// inputs of a group differ in the top two bits of `a`, so before the transposition the
    /// butterflies work on whole rows (`a`, `a + V/2`, `a + V/4`, `a + 3V/4` are `x0` to `x3`),
    /// and the outputs `y_q` replace them. Returns the largest squared magnitude of the output if
    /// `TRACK`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn first_pass<T: Radix4, const KIND: u8, const TRACK: bool>(
        t: T,
        data: &mut [i16],
        log2n: u32,
        inverse: bool,
        shift: u32,
    ) -> u64 {
        let v = T::i16s::LEN / 2;
        let mid = log2n - 2 * v.trailing_zeros();
        let k = Consts::<T>::new::<KIND>(t, inverse, shift);
        let mut norm = T::u32s::splat(t, 0);
        // The `V` rows of `N / V` samples; all have the same length, so that one bounds check
        // serves a whole tile. The splits cannot fail: `data` holds the `2^log2n` samples
        // (checked by the caller).
        let mut rows: [&mut [i16]; 16] = Default::default();
        let mut rest = data;
        for row in rows.iter_mut().take(v) {
            let (head, tail) = rest.split_at_mut((2 << log2n) / v);
            *row = head;
            rest = tail;
        }
        let last = (1usize << mid) - 1;
        let mut next = 0;
        for m in 0..=last {
            let mirror = next;
            // `m + 1` flips the trailing ones of `m` and the zero above them, so the reversed
            // index flips as many of its top bits (past the end: all, harmlessly).
            next ^= last ^ (last >> ((m + 1).trailing_zeros() + 1));
            if mirror < m {
                continue;
            }
            let Some(x) = tile_load(t, &rows, m) else {
                continue;
            };
            let x = tile_process::<T, KIND, TRACK>(t, x, &k, &mut norm);
            if mirror == m {
                tile_store::<T>(&mut rows, m, x);
            } else if let Some(y) = tile_load(t, &rows, mirror) {
                let y = tile_process::<T, KIND, TRACK>(t, y, &k, &mut norm);
                tile_store::<T>(&mut rows, mirror, x);
                tile_store::<T>(&mut rows, m, y);
            }
        }
        t.norm_bound(norm)
    }

    /// The tile `m` of [`first_pass`] from its rows (`None` past their end, which the caller
    /// never asks for).
    #[inline(always)]
    fn tile_load<T: Radix4>(t: T, rows: &[&mut [i16]; 16], m: usize) -> Option<T::Tile> {
        let len = T::i16s::LEN;
        let mut tile = t.tile(T::i16s::splat(t, 0));
        for (slot, row) in tile.as_mut().iter_mut().zip(rows) {
            *slot = T::i16s::from_slice(t, row.get(m * len..m * len + len)?);
        }
        Some(tile)
    }

    /// Stores the tile `m` of [`first_pass`] into its rows.
    #[inline(always)]
    fn tile_store<T: Radix4>(rows: &mut [&mut [i16]; 16], m: usize, tile: T::Tile) {
        let len = T::i16s::LEN;
        for (v, row) in tile.as_ref().iter().zip(rows) {
            if let Some(dst) = row.get_mut(m * len..m * len + len) {
                v.store_slice(dst);
            }
        }
    }

    /// The butterflies of a tile of [`first_pass`] and the transposition with both indices
    /// reversed.
    #[inline(always)]
    fn tile_process<T: Radix4, const KIND: u8, const TRACK: bool>(
        t: T,
        mut x: T::Tile,
        k: &Consts<T>,
        norm: &mut T::u32s,
    ) -> T::Tile {
        let v = T::i16s::LEN / 2;
        let q = v.trailing_zeros();
        let zero = T::i16s::splat(t, 0);
        let rows = x.as_mut();
        for a in 0..v / 4 {
            let at = [a, a + v / 2, a + v / 4, a + 3 * v / 4];
            let mut input = [zero; 4];
            for (slot, &i) in input.iter_mut().zip(&at) {
                *slot = rows.get(i).copied().unwrap_or(zero);
            }
            let y = group::<T, KIND, TRACK>(t, input, None, k, norm);
            for (i, y) in at.into_iter().zip(y) {
                if let Some(slot) = rows.get_mut(i) {
                    *slot = y;
                }
            }
        }
        let mut reversed = t.tile(zero);
        for (i, slot) in reversed.as_mut().iter_mut().enumerate() {
            *slot = rows.get(reverse(i, q)).copied().unwrap_or(zero);
        }
        let mut x = reversed;
        t.transpose(&mut x);
        let mut out = t.tile(zero);
        for (r, slot) in out.as_mut().iter_mut().enumerate() {
            *slot = x.as_ref().get(reverse(r, q)).copied().unwrap_or(zero);
        }
        out
    }

    /// The last stage of an odd number of radix-2 factors: radix 2 with `h = n / 2`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn last_radix2<T: Radix4, const KIND: u8>(
        t: T,
        data: &mut [i16],
        tw: &[i16],
        h: usize,
        step: usize,
        inverse: bool,
        shift: u32,
    ) {
        let len = T::i16s::LEN;
        let k = Consts::<T>::new::<KIND>(t, inverse, shift);
        let (lo, hi) = data.split_at_mut(2 * h);
        for (i, (a, c)) in lo
            .chunks_exact_mut(len)
            .zip(hi.chunks_exact_mut(len))
            .enumerate()
        {
            let w = super::twiddle_vector(t, tw, i * (len / 2), step).max(k.floor);
            if KIND == EXACT {
                let av = T::i16s::from_slice(t, a);
                let base = [t.madd(av, k.unit.0) + k.half, t.madd(av, k.unit.1) + k.half];
                let w = t.twiddle_exact(w, inverse, k.swap);
                let b = t.product(T::i16s::from_slice(t, c), w, shift + 1);
                let (x, y) = t.narrow2(
                    [base[0] + b[0], base[1] + b[1]],
                    [base[0] - b[0], base[1] - b[1]],
                );
                x.store_slice(a);
                y.store_slice(c);
                continue;
            }
            let w = t.twiddle(
                if KIND == SCALED { t.scale(w, shift) } else { w },
                inverse,
                k.swap,
            );
            let av = T::i16s::from_slice(t, a);
            let av = if KIND == SCALED {
                t.scale(av, shift)
            } else {
                av
            };
            let b = t.cmul(T::i16s::from_slice(t, c), w, k.swap);
            let (x, y) = if KIND == HALVING {
                let (av, b) = (av ^ k.bias, b ^ k.bias);
                (t.avg_u(av, b) ^ k.bias, t.avg_u(av, b ^ k.ones) ^ k.bias)
            } else {
                (av.saturating_add(b), av.saturating_sub(b))
            };
            x.store_slice(a);
            y.store_slice(c);
        }
    }

    /// The largest squared magnitude of the samples of `data`.
    #[inline(always)]
    fn max_norm<T: Radix4>(t: T, data: &[i16]) -> u64 {
        let mut norm = T::u32s::splat(t, 0);
        for chunk in data.chunks_exact(T::i16s::LEN) {
            norm = t.max_norm(norm, T::i16s::from_slice(t, chunk));
        }
        t.norm_bound(norm)
    }

    /// The transform of the samples in natural order: the bit reversal with the first stage,
    /// then the other stages; `None` below a tile of samples (`V^2`, `V` samples per vector) or
    /// four vectors. Fixed scaling of an input beyond [`super::STAGE_LIMIT`] takes the
    /// over-range plan (see [`fixed_fits`]), which has a copy of the stages of its own, so that
    /// block floating point and fixed scaling in range run without its bookkeeping.
    #[inline(always)]
    pub(super) fn transform<T: Radix4>(
        t: T,
        data: &mut [i16],
        tw: &[i16],
        log2n: u32,
        stride: usize,
        inverse: bool,
        block_float: bool,
    ) -> Option<i32> {
        let n = 1usize << log2n;
        let v = T::i16s::LEN / 2;
        // Below 64 samples every stage halves, and the halving adds of x86 and wasm (three
        // instructions, a floor) lose 3 dB against the scalar there: those sizes take the
        // generic code, which is the scalar bit for bit. AVX2 has no path below 64 anyway.
        let halving_is_exact = cfg!(target_arch = "aarch64");
        if n < v * v || n < 4 * v || (n < 64 && !halving_is_exact) {
            return None;
        }
        let input = max_norm(t, data);
        if block_float {
            Some(stages_bfp::<T>(t, data, tw, log2n, stride, inverse, input))
        } else if !fixed_fits(input) {
            Some(stages::<T, true>(t, data, tw, log2n, stride, inverse))
        } else {
            Some(stages::<T, false>(t, data, tw, log2n, stride, inverse))
        }
    }

    /// The stages of block floating point for an input whose largest squared magnitude is
    /// `input`; returns the exponent. Every stage but the last one tracks the largest squared
    /// magnitude of its output, from which the next one takes its shift ([`bfp_shift`]); the
    /// first and the last stage are exact, the others in `i16` lanes (see [`bfp_plan`]).
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn stages_bfp<T: Radix4>(
        t: T,
        data: &mut [i16],
        tw: &[i16],
        log2n: u32,
        stride: usize,
        inverse: bool,
        input: u64,
    ) -> i32 {
        let n = 1usize << log2n;
        // The first stage is exact: plain adds for the shift 0 (they cannot overflow there),
        // `HALF_EXACT` for the shift 1, the `i32` form above (the same result in every case).
        let shift = bfp_shift(input, 4);
        let mut norm = match shift {
            0 => first_pass::<T, PLAIN, true>(t, data, log2n, inverse, 0),
            1 => first_pass::<T, HALF_EXACT, true>(t, data, log2n, inverse, 1),
            _ => first_pass::<T, EXACT, true>(t, data, log2n, inverse, shift),
        };
        let mut exponent = shift as i32;
        let mut h = 4;
        while 4 * h <= n {
            let last = 4 * h == n;
            let (kind, shift) = bfp_plan(norm, 4, last);
            let step = n / (4 * h) * stride;
            let d = &mut *data;
            let m = match kind {
                EXACT => stage::<T, EXACT, false>(t, d, tw, h, step, inverse, shift),
                PLAIN => stage::<T, PLAIN, true>(t, d, tw, h, step, inverse, shift),
                _ => stage::<T, SCALED, true>(t, d, tw, h, step, inverse, shift),
            };
            if !last {
                norm = m;
            }
            exponent += shift as i32;
            h *= 4;
        }
        if h < n {
            let shift = bfp_shift(norm, 2);
            last_radix2::<T, EXACT>(t, data, tw, h, stride, inverse, shift);
            exponent += shift as i32;
        }
        exponent
    }

    /// The stages of fixed scaling of [`transform`]; returns the exponent. `OWED`: the
    /// over-range plan, which owes a halving after the first stage (see `fixed_fits`).
    /// `#[inline(always)]` only without debug assertions: unoptimised, the two instances inlined
    /// into one frame would need more than the 2 MiB stack of a thread (each keeps a slot for
    /// every inlined value).
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn stages<T: Radix4, const OWED: bool>(
        t: T,
        data: &mut [i16],
        tw: &[i16],
        log2n: u32,
        stride: usize,
        inverse: bool,
    ) -> i32 {
        let n = 1usize << log2n;
        let mut owed = OWED;
        let fixed = if (64..=super::SCALED_FIXED_MAX).contains(&n) {
            SCALED
        } else {
            HALVING
        };
        let (kind, shift) = if owed {
            (SCALED, 3)
        } else {
            plan(None, 4, fixed)
        };
        let m = match (kind, owed) {
            (HALVING, _) => first_pass::<T, HALVING, false>(t, data, log2n, inverse, shift),
            (_, false) => first_pass::<T, SCALED, false>(t, data, log2n, inverse, shift),
            (_, true) => first_pass::<T, SCALED, true>(t, data, log2n, inverse, shift),
        };
        // The largest squared magnitude of the stage input while the over-range plan owes the
        // halving.
        let mut bound = m;
        let mut exponent = shift as i32;
        let mut h = 4;
        // The last stage of fixed scaling halves (see `HALVING`).
        while 4 * h <= n {
            let last = 4 * h == n;
            let (kind, shift) = if owed {
                let (shift, still) = owed_stage(bound, last);
                owed = still;
                (SCALED, shift)
            } else {
                plan(None, 4, if last { HALVING } else { fixed })
            };
            let step = n / (4 * h) * stride;
            let track = owed && !last;
            let d = &mut *data;
            let m = match (kind, track) {
                (HALVING, _) => stage::<T, HALVING, false>(t, d, tw, h, step, inverse, shift),
                (_, false) => stage::<T, SCALED, false>(t, d, tw, h, step, inverse, shift),
                (_, true) => stage::<T, SCALED, true>(t, d, tw, h, step, inverse, shift),
            };
            if track {
                bound = m;
            }
            exponent += shift as i32;
            h *= 4;
        }
        if h < n {
            // A halving still owed is given back here: the stage adds without scaling.
            if owed {
                last_radix2::<T, PLAIN>(t, data, tw, h, stride, inverse, 0);
            } else {
                last_radix2::<T, HALVING>(t, data, tw, h, stride, inverse, 1);
                exponent += 1;
            }
        }
        exponent
    }
}

/// A method of a level trait whose body runs as a `kernel!` of the level `$level` (`$t` is the
/// token).
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! method {
    ($level:ident, fn $name:ident($t:ident $(, $arg:ident: $ty:ty)*) -> $ret:ty { $($body:tt)* }) => {
        #[inline(always)]
        fn $name(self $(, $arg: $ty)*) -> $ret {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel($t: $level $(, $arg: $ty)*) -> $ret { $($body)* }
            );
            kernel(self $(, $arg)*)
        }
    };
}
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use method;
