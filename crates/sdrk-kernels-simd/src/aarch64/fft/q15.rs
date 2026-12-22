//! The radix-4 stages on AArch64: the samples of 8 butterflies are loaded with `ld2` (real and
//! imaginary lanes); a twiddle product rounds every part (`sqrdmulh`) and sums with saturation;
//! the halving adds are `srhadd` (sums, rounding) and `shsub` (differences, truncating). The
//! first stage (no twiddles) is fused with the bit reversal: tiles of 8 x 8 samples loaded with
//! `ld2`, the butterflies on whole rows, then the transposition of the real and the imaginary
//! lanes (see [`first_pass`](neon::first_pass)). The block-float shift comes from an upper bound
//! of the largest `re^2 + im^2`: `(re^2 >> 15 + im^2 >> 15) >> 1` per sample (`sqdmulh`,
//! `shadd`), in units of 2^16.

use core::arch::aarch64::{
    int16x8_t, int16x8x2_t, int32x4_t, vaddq_s16, vaddq_s32, vdupq_n_s16, vget_low_s16, vhaddq_s16,
    vhaddq_s32, vhsubq_s16, vhsubq_s32, vld1q_s16, vld2q_s16, vld4q_s16, vmaxq_s16, vmaxvq_s16,
    vmlal_high_s16, vmlal_s16, vmlsl_high_s16, vmlsl_s16, vmull_high_s16, vmull_s16, vnegq_s16,
    vqaddq_s16, vqdmlal_high_s16, vqdmlal_s16, vqdmlsl_high_s16, vqdmlsl_s16, vqdmulhq_s16,
    vqdmull_high_s16, vqdmull_s16, vqrdmulhq_s16, vqrshrn_high_n_s32, vqrshrn_n_s32, vqsubq_s16,
    vraddhn_high_s32, vraddhn_s32, vreinterpretq_s16_s32, vreinterpretq_s16_s64,
    vreinterpretq_s32_s16, vreinterpretq_s64_s16, vrhaddq_s16, vrshlq_s16, vrsubhn_high_s32,
    vrsubhn_s32, vshll_high_n_s16, vshll_n_s16, vst2q_s16, vsubq_s16, vsubq_s32, vtrn1q_s16,
    vtrn1q_s32, vtrn1q_s64, vtrn2q_s16, vtrn2q_s32, vtrn2q_s64, vuzp1q_s16, vuzp1q_s32, vuzp2q_s16,
    vzip1q_s64, vzip2q_s64,
};

use crate::generic::fft::q15::{
    EXACT, HALVING, PLAIN, SCALED, bfp_plan, bfp_shift, fixed_fits, is_exact, owed_stage, plan,
    table_w2,
};

/// The real and the imaginary parts of 8 samples in `i32` lanes (real parts of lanes 0-3
/// and 4-7, then the imaginary parts), at the scale `2^15` of an input ([`EXACT`]).
type Wide = [int32x4_t; 4];

/// The samples `x` at the scale of [`Wide`] (`sshll #15`).
#[target_feature(enable = "neon")]
#[inline]
fn widen(x: int16x8x2_t) -> Wide {
    widen_by::<15>(x)
}

/// The samples `x` shifted up by `N` bits (`sshll`).
#[target_feature(enable = "neon")]
#[inline]
fn widen_by<const N: i32>(x: int16x8x2_t) -> Wide {
    [
        vshll_n_s16::<N>(vget_low_s16(x.0)),
        vshll_high_n_s16::<N>(x.0),
        vshll_n_s16::<N>(vget_low_s16(x.1)),
        vshll_high_n_s16::<N>(x.1),
    ]
}

/// Twice the products `c w` of 8 samples, exact (`sqdmull`, `sqdmlsl`, `sqdmlal`): the shift
/// 0 of [`fused`] bounds the inputs below `2^13 sqrt 2`, so no product saturates.
#[target_feature(enable = "neon")]
#[inline]
fn product_doubled(c: int16x8x2_t, w: int16x8x2_t) -> Wide {
    let (cr, ci, wr, wi) = (c.0, c.1, w.0, w.1);
    let lo = |v: int16x8_t| vget_low_s16(v);
    [
        vqdmlsl_s16(vqdmull_s16(lo(cr), lo(wr)), lo(ci), lo(wi)),
        vqdmlsl_high_s16(vqdmull_high_s16(cr, wr), ci, wi),
        vqdmlal_s16(vqdmull_s16(lo(ci), lo(wr)), lo(cr), lo(wi)),
        vqdmlal_high_s16(vqdmull_high_s16(ci, wr), cr, wi),
    ]
}

/// `a + b` (`SUM`) or `a - b` of every vector of two [`Wide`]s, or half of it (`HALF`).
#[target_feature(enable = "neon")]
#[inline]
fn level(a: Wide, b: Wide, sum: bool, half: bool) -> Wide {
    let f = |x: int32x4_t, y: int32x4_t| match (sum, half) {
        (true, true) => vhaddq_s32(x, y),
        (false, true) => vhsubq_s32(x, y),
        (true, false) => vaddq_s32(x, y),
        (false, false) => vsubq_s32(x, y),
    };
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

/// The real parts `re` and imaginary parts `im` of two [`Wide`] operands added (`SUM`) or
/// subtracted, rounded and narrowed to their upper half (`raddhn`, `rsubhn`): `(a +- b +
/// 2^15) >> 16`.
#[target_feature(enable = "neon")]
#[inline]
fn add_high(a: [int32x4_t; 2], b: [int32x4_t; 2], sum: bool) -> int16x8_t {
    if sum {
        vraddhn_high_s32(vraddhn_s32(a[0], b[0]), a[1], b[1])
    } else {
        vrsubhn_high_s32(vrsubhn_s32(a[0], b[0]), a[1], b[1])
    }
}

/// The radix-4 butterflies of [`EXACT`] with the shift `s` below 3 on 8 groups, the second
/// level of adds fused with the rounding and the narrowing (`raddhn`, `rsubhn`, which divide
/// by `2^16`): `x0` and the products at the scale `2^16` (`s = 0`, see [`product_doubled`])
/// or `2^15`, the first level of adds halving for `s = 2`. The outputs fit `i16` (the shift
/// rule), so the sums inside `raddhn` fit `i32`.
#[allow(
    clippy::large_stack_frames,
    reason = "the lint counts the `i32` vectors of the exact butterflies before optimization; \
              the loops keep them in registers"
)]
#[target_feature(enable = "neon")]
#[inline]
fn fused(x0: Wide, b2: Wide, b1: Wide, b3: Wide, half: bool, inverse: bool) -> [int16x8x2_t; 4] {
    let (p, q) = (level(x0, b2, true, half), level(x0, b2, false, half));
    let (r, d) = (level(b1, b3, true, half), level(b1, b3, false, half));
    let (re, im) = (|v: Wide| [v[0], v[1]], |v: Wide| [v[2], v[3]]);
    // q - j d = (q_re + d_im, q_im - d_re), q + j d = (q_re - d_im, q_im + d_re).
    let minus_j = int16x8x2_t(add_high(re(q), im(d), true), add_high(im(q), re(d), false));
    let plus_j = int16x8x2_t(add_high(re(q), im(d), false), add_high(im(q), re(d), true));
    let (y1, y3) = if inverse {
        (plus_j, minus_j)
    } else {
        (minus_j, plus_j)
    };
    [
        int16x8x2_t(add_high(re(p), re(r), true), add_high(im(p), im(r), true)),
        y1,
        int16x8x2_t(add_high(re(p), re(r), false), add_high(im(p), im(r), false)),
        y3,
    ]
}

/// The radix-4 butterflies of [`EXACT`] with the shift `s` on 8 groups: `x` the four inputs
/// in their order, `w` the twiddles of `x1`, `x2`, `x3` (`w^2k`, `w^k`, `w^3k`; `None` for the
/// first stage). The shifts 0 to 2 take [`fused`], the shift 3 [`butterfly_exact`].
#[target_feature(enable = "neon")]
#[inline]
fn exact_group(
    x: [int16x8x2_t; 4],
    w: Option<&[int16x8x2_t; 3]>,
    s: u8,
    inverse: bool,
) -> [int16x8x2_t; 4] {
    let [x0, x1, x2, x3] = x;
    if s == 0 {
        let (b2, b1, b3) = match w {
            Some(&[w2, w1, w3]) => (
                product_doubled(x1, w2),
                product_doubled(x2, w1),
                product_doubled(x3, w3),
            ),
            None => (widen_by::<16>(x1), widen_by::<16>(x2), widen_by::<16>(x3)),
        };
        return fused(widen_by::<16>(x0), b2, b1, b3, false, inverse);
    }
    let (b2, b1, b3) = match w {
        Some(&[w2, w1, w3]) => (product(x1, w2), product(x2, w1), product(x3, w3)),
        None => (widen(x1), widen(x2), widen(x3)),
    };
    if s < 3 {
        return fused(widen(x0), b2, b1, b3, s == 2, inverse);
    }
    butterfly_exact(widen(x0), b2, b1, b3, inverse).map(|v| narrow_by::<16>(v))
}

/// The products `c w` of 8 samples, exact (`smull`, `smlsl`, `smlal`); below `2^31` in
/// modulus for twiddles with `|w| <= 2^15 + 1`.
#[target_feature(enable = "neon")]
#[inline]
fn product(c: int16x8x2_t, w: int16x8x2_t) -> Wide {
    let (cr, ci, wr, wi) = (c.0, c.1, w.0, w.1);
    let lo = |v: int16x8_t| vget_low_s16(v);
    [
        vmlsl_s16(vmull_s16(lo(cr), lo(wr)), lo(ci), lo(wi)),
        vmlsl_high_s16(vmull_high_s16(cr, wr), ci, wi),
        vmlal_s16(vmull_s16(lo(ci), lo(wr)), lo(cr), lo(wi)),
        vmlal_high_s16(vmull_high_s16(ci, wr), cr, wi),
    ]
}

/// `(a + b) >> 1` (`HALF_SUM`) or `(a - b) >> 1` of every vector of two [`Wide`]s.
#[target_feature(enable = "neon")]
#[inline]
fn halve<const HALF_SUM: bool>(a: Wide, b: Wide) -> Wide {
    let f = |x: int32x4_t, y: int32x4_t| {
        if HALF_SUM {
            vhaddq_s32(x, y)
        } else {
            vhsubq_s32(x, y)
        }
    };
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

/// The radix-4 butterflies of [`EXACT`] on 8 groups: `x0` (see [`widen`]) and the products
/// `b2`, `b1`, `b3`; both levels of adds halve (`shadd`, `shsub`, a floor at a scale far
/// below the output), so the outputs are a quarter of the sums.
#[target_feature(enable = "neon")]
#[inline]
fn butterfly_exact(x0: Wide, b2: Wide, b1: Wide, b3: Wide, inverse: bool) -> [Wide; 4] {
    let (p, q) = (halve::<true>(x0, b2), halve::<false>(x0, b2));
    let (r, d) = (halve::<true>(b1, b3), halve::<false>(b1, b3));
    // q - j d = (q_re + d_im, q_im - d_re), q + j d = (q_re - d_im, q_im + d_re); a `Wide`
    // with the parts exchanged is `[im, re]`.
    let swapped = [d[2], d[3], d[0], d[1]];
    let sum = halve::<true>(q, swapped);
    let dif = halve::<false>(q, swapped);
    let minus_j = [sum[0], sum[1], dif[2], dif[3]];
    let plus_j = [dif[0], dif[1], sum[2], sum[3]];
    let (y1, y3) = if inverse {
        (plus_j, minus_j)
    } else {
        (minus_j, plus_j)
    };
    [halve::<true>(p, r), y1, halve::<false>(p, r), y3]
}

/// The outputs `y` of [`EXACT`] shifted down by `N` bits with rounding and narrowed with
/// saturation (`sqrshrn`, `sqrshrn2`).
#[target_feature(enable = "neon")]
#[inline]
fn narrow_by<const N: i32>(y: Wide) -> int16x8x2_t {
    int16x8x2_t(
        vqrshrn_high_n_s32::<N>(vqrshrn_n_s32::<N>(y[0]), y[1]),
        vqrshrn_high_n_s32::<N>(vqrshrn_n_s32::<N>(y[2]), y[3]),
    )
}

/// The samples of one pair of `ld2` vectors.
const L: usize = 8;

/// `ld2`: real and imaginary parts of 8 interleaved samples.
#[target_feature(enable = "neon")]
#[inline]
fn load2(src: &[i16; 16]) -> int16x8x2_t {
    // SAFETY: `src` is the 16 values that `vld2q_s16` reads.
    unsafe { vld2q_s16(src.as_ptr()) }
}

/// `st2`: the inverse of [`load2`].
#[target_feature(enable = "neon")]
#[inline]
fn store2(dst: &mut [i16; 16], v: int16x8x2_t) {
    // SAFETY: `dst` is the 16 values that `vst2q_s16` writes.
    unsafe { vst2q_s16(dst.as_mut_ptr(), v) }
}

/// The 8 samples from `at` (in `i16`) of `s`.
fn pair(s: &mut [i16], at: usize) -> Option<&mut [i16; 16]> {
    s.get_mut(at..).and_then(<[i16]>::first_chunk_mut::<16>)
}

/// `ld1` of 8 lanes.
#[target_feature(enable = "neon")]
#[inline]
fn load1(src: &[i16; 8]) -> int16x8_t {
    // SAFETY: `src` is the 8 values that `vld1q_s16` reads.
    unsafe { vld1q_s16(src.as_ptr()) }
}

/// The 64-bit halves low, low' (`high == false`) or high, high' of `x` and `y`.
#[target_feature(enable = "neon")]
#[inline]
fn zip64(x: int16x8_t, y: int16x8_t, high: bool) -> int16x8_t {
    let (x, y) = (vreinterpretq_s64_s16(x), vreinterpretq_s64_s16(y));
    vreinterpretq_s16_s64(if high {
        vzip2q_s64(x, y)
    } else {
        vzip1q_s64(x, y)
    })
}

/// The twiddles `w[(k0 + i % period) * step]`, `i < 8`, as real and imaginary lanes: one
/// `ld2` for step 1, one `ld4` for step 2 (both for a period of 8), lane by lane otherwise.
#[target_feature(enable = "neon")]
#[inline]
fn twiddles(tw: &[i16], k0: usize, step: usize, period: usize) -> int16x8x2_t {
    let at = 2 * k0 * step;
    if step == 1
        && period == L
        && let Some(src) = tw.get(at..).and_then(<[i16]>::first_chunk::<16>)
    {
        load2(src)
    } else if step == 2
        && period == L
        && let Some(src) = tw.get(at..).and_then(<[i16]>::first_chunk::<32>)
    {
        // SAFETY: `src` is the 32 values that `vld4q_s16` reads.
        let v = unsafe { vld4q_s16(src.as_ptr()) };
        int16x8x2_t(v.0, v.1)
    } else {
        let part = |p: usize| -> [i16; 8] {
            core::array::from_fn(|i| {
                tw.get(2 * (k0 + i % period) * step + p)
                    .copied()
                    .unwrap_or(0)
            })
        };
        int16x8x2_t(load1(&part(0)), load1(&part(1)))
    }
}

/// The even samples (0, 2, ..., 14) of the 16 interleaved samples `src` as real and
/// imaginary lanes: four `ld1`, two 32-bit and two 16-bit unzips. [`EXACT`] takes it for the
/// twiddles of step 2, where `vld4q_s16` with two of its four results used becomes four
/// two-register `tbl` with their patterns reloaded in every iteration.
#[target_feature(enable = "neon")]
#[inline]
fn even_samples(src: &[i16; 32]) -> int16x8x2_t {
    let part = |i: usize| {
        src.get(8 * i..8 * i + 8)
            .and_then(|s| s.first_chunk::<8>())
            .map_or(vdupq_n_s16(0), |s| load1(s))
    };
    let even = |a: int16x8_t, b: int16x8_t| {
        vreinterpretq_s16_s32(vuzp1q_s32(
            vreinterpretq_s32_s16(a),
            vreinterpretq_s32_s16(b),
        ))
    };
    let (lo, hi) = (even(part(0), part(1)), even(part(2), part(3)));
    int16x8x2_t(vuzp1q_s16(lo, hi), vuzp2q_s16(lo, hi))
}

/// `w` with no part below -32767.
#[target_feature(enable = "neon")]
#[inline]
fn clamp(w: int16x8x2_t) -> int16x8x2_t {
    let floor = vdupq_n_s16(-i16::MAX);
    int16x8x2_t(vmaxq_s16(w.0, floor), vmaxq_s16(w.1, floor))
}

/// `w` conjugated for the inverse transform.
#[target_feature(enable = "neon")]
#[inline]
fn direction(w: int16x8x2_t, inverse: bool) -> int16x8x2_t {
    if inverse {
        int16x8x2_t(w.0, vnegq_s16(w.1))
    } else {
        w
    }
}

/// The product of 8 samples with their twiddles, each part rounded, summed with saturation.
#[target_feature(enable = "neon")]
#[inline]
fn cmul(c: int16x8x2_t, w: int16x8x2_t) -> int16x8x2_t {
    let (cr, ci, wr, wi) = (c.0, c.1, w.0, w.1);
    int16x8x2_t(
        vqsubq_s16(vqrdmulhq_s16(cr, wr), vqrdmulhq_s16(ci, wi)),
        vqaddq_s16(vqrdmulhq_s16(ci, wr), vqrdmulhq_s16(cr, wi)),
    )
}

/// The sum and the difference of one level: halving (`srhadd`, `shsub`) or saturating.
#[target_feature(enable = "neon")]
#[inline]
fn sum<const HALF: bool>(a: int16x8_t, b: int16x8_t) -> int16x8_t {
    if HALF {
        vrhaddq_s16(a, b)
    } else {
        vqaddq_s16(a, b)
    }
}
/// See [`sum`].
#[target_feature(enable = "neon")]
#[inline]
fn dif<const HALF: bool>(a: int16x8_t, b: int16x8_t) -> int16x8_t {
    if HALF {
        vhsubq_s16(a, b)
    } else {
        vqsubq_s16(a, b)
    }
}

/// `v 2^-shift` with rounding (`shift` given as the vector of `-shift`).
#[target_feature(enable = "neon")]
#[inline]
fn scale(v: int16x8x2_t, minus_shift: int16x8_t) -> int16x8x2_t {
    int16x8x2_t(vrshlq_s16(v.0, minus_shift), vrshlq_s16(v.1, minus_shift))
}

/// An upper bound of `(re^2 + im^2) >> 16` per sample, minus 2.
#[target_feature(enable = "neon")]
#[inline]
fn norm(re: int16x8_t, im: int16x8_t) -> int16x8_t {
    vhaddq_s16(vqdmulhq_s16(re, re), vqdmulhq_s16(im, im))
}

/// The radix-4 butterflies of 8 groups on real and imaginary lanes; `x0` and the products
/// `b2 = x1 w^2k`, `b1 = x2 w^k`, `b3 = x3 w^3k`. `HALF`: the adds of both levels halve.
#[target_feature(enable = "neon")]
#[inline]
fn butterfly<const HALF: bool>(
    x0: int16x8x2_t,
    b2: int16x8x2_t,
    b1: int16x8x2_t,
    b3: int16x8x2_t,
    inverse: bool,
) -> [int16x8x2_t; 4] {
    let p = int16x8x2_t(sum::<HALF>(x0.0, b2.0), sum::<HALF>(x0.1, b2.1));
    let q = int16x8x2_t(dif::<HALF>(x0.0, b2.0), dif::<HALF>(x0.1, b2.1));
    let r = int16x8x2_t(sum::<HALF>(b1.0, b3.0), sum::<HALF>(b1.1, b3.1));
    let d = int16x8x2_t(dif::<HALF>(b1.0, b3.0), dif::<HALF>(b1.1, b3.1));
    // q - j d = (q_re + d_im, q_im - d_re), q + j d = (q_re - d_im, q_im + d_re).
    let minus_j = int16x8x2_t(sum::<HALF>(q.0, d.1), dif::<HALF>(q.1, d.0));
    let plus_j = int16x8x2_t(dif::<HALF>(q.0, d.1), sum::<HALF>(q.1, d.0));
    let (y1, y3) = if inverse {
        (plus_j, minus_j)
    } else {
        (minus_j, plus_j)
    };
    [
        int16x8x2_t(sum::<HALF>(p.0, r.0), sum::<HALF>(p.1, r.1)),
        y1,
        int16x8x2_t(dif::<HALF>(p.0, r.0), dif::<HALF>(p.1, r.1)),
        y3,
    ]
}

/// Scaling, products, butterflies and tracking of one vector of groups.
#[target_feature(enable = "neon")]
#[inline]
fn group<const KIND: u8, const TRACK: bool>(
    x: [int16x8x2_t; 4],
    w: &[int16x8x2_t; 3],
    inverse: bool,
    minus_shift: int16x8_t,
    norm_max: &mut int16x8_t,
) -> [int16x8x2_t; 4] {
    let [x0, x1, x2, x3] = x;
    let [w2, w1, w3] = *w;
    if is_exact(KIND) {
        let y = exact_group([x0, x1, x2, x3], Some(w), KIND - EXACT, inverse);
        if TRACK {
            for v in y {
                *norm_max = vmaxq_s16(*norm_max, norm(v.0, v.1));
            }
        }
        return y;
    }
    let x0 = if KIND == SCALED {
        scale(x0, minus_shift)
    } else {
        x0
    };
    let (b2, b1, b3) = (cmul(x1, w2), cmul(x2, w1), cmul(x3, w3));
    let y = if KIND == HALVING {
        butterfly::<true>(x0, b2, b1, b3, inverse)
    } else {
        butterfly::<false>(x0, b2, b1, b3, inverse)
    };
    if TRACK {
        for v in y {
            *norm_max = vmaxq_s16(*norm_max, norm(v.0, v.1));
        }
    }
    y
}

/// The twiddles of `x1`, `x2`, `x3` (`w^2k`, `w^k`, `w^3k`) of the butterflies
/// `k0 + i % period` of the lanes `i` of a stage whose `w^k` has the table step `step`,
/// scaled by `2^-shift` for [`SCALED`].
#[target_feature(enable = "neon")]
#[inline]
fn stage_twiddles<const KIND: u8>(
    tw: &[i16],
    k0: usize,
    step: usize,
    period: usize,
    inverse: bool,
    minus_shift: int16x8_t,
) -> [int16x8x2_t; 3] {
    let w1 = twiddles(tw, k0, step, period);
    // EXACT takes `w^2k` from the table at every step (the rounded square costs a tone up
    // to 8 dB at the large sizes); the twiddles of a position serve every block.
    let w2 = if table_w2(KIND)
        && step == 1
        && period == L
        && let Some(src) = tw.get(4 * k0..).and_then(<[i16]>::first_chunk::<32>)
    {
        Some(even_samples(src))
    } else {
        (table_w2(KIND) || (step == 1 && period == L)).then(|| twiddles(tw, k0, 2 * step, period))
    };
    twiddle_set::<KIND>(w1, w2, inverse, minus_shift)
}

/// The twiddles of `x1`, `x2`, `x3` from `w^k` (`w1`) and `w^2k` (`w2`; `None`: the rounded
/// square of `w1`, cheaper than a gather), no part below -32767, scaled by `2^-shift` for
/// [`SCALED`].
#[target_feature(enable = "neon")]
#[inline]
fn twiddle_set<const KIND: u8>(
    w1: int16x8x2_t,
    w2: Option<int16x8x2_t>,
    inverse: bool,
    minus_shift: int16x8_t,
) -> [int16x8x2_t; 3] {
    let w1 = clamp(w1);
    let w2 = clamp(w2.unwrap_or_else(|| cmul(w1, w1)));
    let w3 = clamp(cmul(w1, w2));
    [w2, w1, w3].map(|w| {
        let w = if KIND == SCALED {
            scale(w, minus_shift)
        } else {
            w
        };
        direction(w, inverse)
    })
}

/// The groups of a radix-4 stage with `h >= 8`, 8 per twiddle vector and block.
#[target_feature(enable = "neon")]
#[inline]
fn blocks<const KIND: u8, const TRACK: bool>(
    data: &mut [i16],
    tw: &[i16],
    h: usize,
    step: usize,
    inverse: bool,
    minus_shift: int16x8_t,
    norm_max: &mut int16x8_t,
) {
    let mut k0 = 0;
    while k0 < h {
        let w = stage_twiddles::<KIND>(tw, k0, step, L, inverse, minus_shift);
        for block in data.chunks_exact_mut(8 * h) {
            let (lo, hi) = block.split_at_mut(4 * h);
            let (s0, s1) = lo.split_at_mut(2 * h);
            let (s2, s3) = hi.split_at_mut(2 * h);
            let at = 2 * k0;
            let (Some(s0), Some(s1), Some(s2), Some(s3)) =
                (pair(s0, at), pair(s1, at), pair(s2, at), pair(s3, at))
            else {
                continue;
            };
            group_in_place::<KIND, TRACK>([s0, s1, s2, s3], &w, inverse, minus_shift, norm_max);
        }
        k0 += L;
    }
}

/// The groups of a radix-4 stage with `h` 4: two groups of 16 samples at a time, regrouped
/// with 64-bit zips; the twiddle of a lane is that of its position in a quarter.
#[target_feature(enable = "neon")]
#[inline]
fn quarters<const KIND: u8, const TRACK: bool>(
    data: &mut [i16],
    tw: &[i16],
    step: usize,
    inverse: bool,
    minus_shift: int16x8_t,
    norm_max: &mut int16x8_t,
) {
    let w = stage_twiddles::<KIND>(tw, 0, step, 4, inverse, minus_shift);
    for chunk in data.chunks_exact_mut(64) {
        let (g0, g1) = chunk.split_at_mut(32);
        let (s0, s1) = g0.split_at_mut(16);
        let (s2, s3) = g1.split_at_mut(16);
        let (Some(s0), Some(s1), Some(s2), Some(s3)) =
            (pair(s0, 0), pair(s1, 0), pair(s2, 0), pair(s3, 0))
        else {
            continue;
        };
        // s0 holds the quarters 0, 1 of the first group, s1 the quarters 2, 3; s2, s3 those
        // of the second group.
        let (u0, u1, u2, u3) = (load2(s0), load2(s1), load2(s2), load2(s3));
        let pick = |a: int16x8x2_t, b: int16x8x2_t, high: bool| {
            int16x8x2_t(zip64(a.0, b.0, high), zip64(a.1, b.1, high))
        };
        let x = [
            pick(u0, u2, false),
            pick(u0, u2, true),
            pick(u1, u3, false),
            pick(u1, u3, true),
        ];
        let [y0, y1, y2, y3] = group::<KIND, TRACK>(x, &w, inverse, minus_shift, norm_max);
        store2(s0, pick(y0, y1, false));
        store2(s1, pick(y2, y3, false));
        store2(s2, pick(y0, y1, true));
        store2(s3, pick(y2, y3, true));
    }
}

/// A radix-4 stage of one block (the last one of an even number of factors 2) with the
/// twiddle step 1: the quarters and the twiddles walked together (`ld2` of `w^k`, `ld4` of
/// `w^2k`), without a bounds check per group.
#[target_feature(enable = "neon")]
#[inline]
fn single_block<const KIND: u8, const TRACK: bool>(
    data: &mut [i16],
    tw: &[i16],
    inverse: bool,
    minus_shift: int16x8_t,
    norm_max: &mut int16x8_t,
) {
    let quarter = data.len() / 4;
    let (lo, hi) = data.split_at_mut(2 * quarter);
    let (q0, q1) = lo.split_at_mut(quarter);
    let (q2, q3) = hi.split_at_mut(quarter);
    let groups = q0
        .chunks_exact_mut(16)
        .zip(q1.chunks_exact_mut(16))
        .zip(q2.chunks_exact_mut(16).zip(q3.chunks_exact_mut(16)));
    let twiddle = tw.chunks_exact(16).zip(tw.chunks_exact(32));
    for (((s0, s1), (s2, s3)), (c1, c2)) in groups.zip(twiddle) {
        let (Some(s0), Some(s1), Some(s2), Some(s3), Some(c1), Some(c2)) = (
            s0.first_chunk_mut::<16>(),
            s1.first_chunk_mut::<16>(),
            s2.first_chunk_mut::<16>(),
            s3.first_chunk_mut::<16>(),
            c1.first_chunk::<16>(),
            c2.first_chunk::<32>(),
        ) else {
            continue;
        };
        let w2 = if table_w2(KIND) {
            even_samples(c2)
        } else {
            // SAFETY: `c2` is the 32 values that `vld4q_s16` reads.
            let w2 = unsafe { vld4q_s16(c2.as_ptr()) };
            int16x8x2_t(w2.0, w2.1)
        };
        let w = twiddle_set::<KIND>(load2(c1), Some(w2), inverse, minus_shift);
        group_in_place::<KIND, TRACK>([s0, s1, s2, s3], &w, inverse, minus_shift, norm_max);
    }
}

/// [`group`] on the four rows of 8 samples `s`, in place.
#[target_feature(enable = "neon")]
#[inline]
fn group_in_place<const KIND: u8, const TRACK: bool>(
    s: [&mut [i16; 16]; 4],
    w: &[int16x8x2_t; 3],
    inverse: bool,
    minus_shift: int16x8_t,
    norm_max: &mut int16x8_t,
) {
    let [s0, s1, s2, s3] = s;
    let x = [load2(s0), load2(s1), load2(s2), load2(s3)];
    let [y0, y1, y2, y3] = group::<KIND, TRACK>(x, w, inverse, minus_shift, norm_max);
    store2(s0, y0);
    store2(s1, y1);
    store2(s2, y2);
    store2(s3, y3);
}

/// One radix-4 stage with the quarter `h >= 4`; returns the largest norm of the output (see
/// [`norm`]) if `TRACK`.
#[target_feature(enable = "neon")]
#[inline]
fn stage<const KIND: u8, const TRACK: bool>(
    data: &mut [i16],
    tw: &[i16],
    h: usize,
    step: usize,
    inverse: bool,
    shift: u32,
) -> i16 {
    let minus_shift = vdupq_n_s16(-(shift as i16));
    let mut norm_max = vdupq_n_s16(0);
    if 8 * h == data.len() && step == 1 {
        single_block::<KIND, TRACK>(data, tw, inverse, minus_shift, &mut norm_max);
    } else if h >= L {
        blocks::<KIND, TRACK>(data, tw, h, step, inverse, minus_shift, &mut norm_max);
    } else {
        quarters::<KIND, TRACK>(data, tw, step, inverse, minus_shift, &mut norm_max);
    }
    vmaxvq_s16(norm_max)
}

/// The `trn1`/`trn2` pair of `a` and `b` at the element width `W` bits.
#[target_feature(enable = "neon")]
#[inline]
fn trn<const W: u32>(a: int16x8_t, b: int16x8_t) -> (int16x8_t, int16x8_t) {
    match W {
        16 => (vtrn1q_s16(a, b), vtrn2q_s16(a, b)),
        32 => {
            let (a, b) = (vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b));
            (
                vreinterpretq_s16_s32(vtrn1q_s32(a, b)),
                vreinterpretq_s16_s32(vtrn2q_s32(a, b)),
            )
        }
        _ => {
            let (a, b) = (vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b));
            (
                vreinterpretq_s16_s64(vtrn1q_s64(a, b)),
                vreinterpretq_s16_s64(vtrn2q_s64(a, b)),
            )
        }
    }
}

/// The 8 x 8 transposition of the `i16` lanes of `x` with both indices reversed: lane `j` of
/// vector `i` becomes lane `rev i` of vector `rev j` (`trn` at 16, 32 and 64 bits).
#[target_feature(enable = "neon")]
#[inline]
fn transpose8(x: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let [x0, x1, x2, x3, x4, x5, x6, x7] = x;
    // The rows in reversed order: 0, 4, 2, 6, 1, 5, 3, 7.
    let (a0, a1) = trn::<16>(x0, x4);
    let (a2, a3) = trn::<16>(x2, x6);
    let (a4, a5) = trn::<16>(x1, x5);
    let (a6, a7) = trn::<16>(x3, x7);
    let (b0, b2) = trn::<32>(a0, a2);
    let (b1, b3) = trn::<32>(a1, a3);
    let (b4, b6) = trn::<32>(a4, a6);
    let (b5, b7) = trn::<32>(a5, a7);
    let (c0, c4) = trn::<64>(b0, b4);
    let (c1, c5) = trn::<64>(b1, b5);
    let (c2, c6) = trn::<64>(b2, b6);
    let (c3, c7) = trn::<64>(b3, b7);
    // Column `j` of the reversed rows is `c_j`; it goes to row `rev j`.
    [c0, c4, c2, c6, c1, c5, c3, c7]
}

/// The bit reversal and the first radix-4 stage (`h` 1, no twiddles) in one pass, by tiles
/// of 8 x 8 samples loaded with `ld2` (see `radix4::first_pass` of x86): the butterflies
/// work on whole rows (`a`, `a + 4`, `a + 2`, `a + 6` are `x0` to `x3`), then the real and the
/// imaginary lanes are transposed with both indices reversed. Returns the largest norm (see
/// [`norm`]) of the output if `TRACK`.
#[target_feature(enable = "neon")]
#[inline]
fn first_pass<const KIND: u8, const TRACK: bool>(
    data: &mut [i16],
    log2n: u32,
    inverse: bool,
    shift: u32,
) -> i16 {
    let minus_shift = vdupq_n_s16(-(shift as i16));
    let mut norm_max = vdupq_n_s16(0);
    let mid = log2n - 6;
    // The 8 rows of `N / 8` samples, all of one length. The splits cannot fail: `data` holds
    // the `2^log2n` samples (checked by the caller).
    let mut rows: [&mut [i16]; 8] = Default::default();
    let mut rest = data;
    for row in &mut rows {
        let (head, tail) = rest.split_at_mut(2 << (log2n - 3));
        *row = head;
        rest = tail;
    }
    let last = (1usize << mid) - 1;
    let mut next = 0;
    for m in 0..=last {
        // The reversed index, counted as in `radix4::first_pass`.
        let mirror = next;
        next ^= last ^ (last >> ((m + 1).trailing_zeros() + 1));
        if mirror < m {
            continue;
        }
        let Some(x) = tile_load(&rows, m) else {
            continue;
        };
        let x = tile_process::<KIND, TRACK>(x, inverse, minus_shift, &mut norm_max);
        if mirror == m {
            tile_store(&mut rows, m, x);
        } else if let Some(y) = tile_load(&rows, mirror) {
            let y = tile_process::<KIND, TRACK>(y, inverse, minus_shift, &mut norm_max);
            tile_store(&mut rows, mirror, x);
            tile_store(&mut rows, m, y);
        }
    }
    vmaxvq_s16(norm_max)
}

/// The tile `m` of [`first_pass`] (`None` past the end of the rows, which the caller never
/// asks for).
#[target_feature(enable = "neon")]
#[inline]
fn tile_load(rows: &[&mut [i16]; 8], m: usize) -> Option<[int16x8x2_t; 8]> {
    let zero = vdupq_n_s16(0);
    let mut tile = [int16x8x2_t(zero, zero); 8];
    for (slot, row) in tile.iter_mut().zip(rows) {
        *slot = load2(row.get(16 * m..)?.first_chunk::<16>()?);
    }
    Some(tile)
}

/// Stores the tile `m` of [`first_pass`].
#[target_feature(enable = "neon")]
#[inline]
fn tile_store(rows: &mut [&mut [i16]; 8], m: usize, tile: [int16x8x2_t; 8]) {
    for (v, row) in tile.into_iter().zip(rows) {
        if let Some(dst) = row
            .get_mut(16 * m..)
            .and_then(<[i16]>::first_chunk_mut::<16>)
        {
            store2(dst, v);
        }
    }
}

/// The butterflies of a tile of [`first_pass`] and the transposition.
#[target_feature(enable = "neon")]
#[inline]
fn tile_process<const KIND: u8, const TRACK: bool>(
    x: [int16x8x2_t; 8],
    inverse: bool,
    minus_shift: int16x8_t,
    norm_max: &mut int16x8_t,
) -> [int16x8x2_t; 8] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = x;
    let [y0, y4, y2, y6] = first_butterflies::<KIND>([r0, r4, r2, r6], inverse, minus_shift);
    let [y1, y5, y3, y7] = first_butterflies::<KIND>([r1, r5, r3, r7], inverse, minus_shift);
    let y = [y0, y1, y2, y3, y4, y5, y6, y7];
    if TRACK {
        for v in y {
            *norm_max = vmaxq_s16(*norm_max, norm(v.0, v.1));
        }
    }
    transpose_tile(y)
}

/// The transposition of the real and of the imaginary lanes of a tile (see
/// [`transpose8`]).
#[target_feature(enable = "neon")]
#[inline]
fn transpose_tile(y: [int16x8x2_t; 8]) -> [int16x8x2_t; 8] {
    let [y0, y1, y2, y3, y4, y5, y6, y7] = y;
    let [a0, a1, a2, a3, a4, a5, a6, a7] =
        transpose8([y0.0, y1.0, y2.0, y3.0, y4.0, y5.0, y6.0, y7.0]);
    let [b0, b1, b2, b3, b4, b5, b6, b7] =
        transpose8([y0.1, y1.1, y2.1, y3.1, y4.1, y5.1, y6.1, y7.1]);
    [
        int16x8x2_t(a0, b0),
        int16x8x2_t(a1, b1),
        int16x8x2_t(a2, b2),
        int16x8x2_t(a3, b3),
        int16x8x2_t(a4, b4),
        int16x8x2_t(a5, b5),
        int16x8x2_t(a6, b6),
        int16x8x2_t(a7, b7),
    ]
}

/// The twiddle-free radix-4 butterflies of [`first_pass`] (inputs, scaled for [`SCALED`],
/// and outputs in the order `x0`, `x1`, `x2`, `x3`).
#[target_feature(enable = "neon")]
#[inline]
fn first_butterflies<const KIND: u8>(
    x: [int16x8x2_t; 4],
    inverse: bool,
    minus_shift: int16x8_t,
) -> [int16x8x2_t; 4] {
    let [x0, x1, x2, x3] = x;
    if KIND == EXACT {
        // The shift 0 bounds the inputs below 8192 in magnitude: the plain adds are exact.
        return butterfly::<false>(x0, x1, x2, x3, inverse);
    }
    if KIND == EXACT + 1 {
        return first_exact_half(x, inverse);
    }
    if is_exact(KIND) {
        return exact_group([x0, x1, x2, x3], None, KIND - EXACT, inverse);
    }
    if KIND == HALVING {
        return butterfly::<true>(x0, x1, x2, x3, inverse);
    }
    if KIND == SCALED {
        let s = |v| scale(v, minus_shift);
        return butterfly::<false>(s(x0), s(x1), s(x2), s(x3), inverse);
    }
    butterfly::<false>(x0, x1, x2, x3, inverse)
}

/// The twiddle-free radix-4 butterflies of [`EXACT`] with the shift 1 in `i16` lanes: the
/// shift bounds the inputs below 16384 in magnitude, so the first level of adds is exact,
/// and the second one is `(a + b + 1) >> 1` (`srhadd`; a difference as the sum with the
/// negated operand, which fits), the rounding of the scalar.
#[target_feature(enable = "neon")]
#[inline]
fn first_exact_half(x: [int16x8x2_t; 4], inverse: bool) -> [int16x8x2_t; 4] {
    let [x0, x1, x2, x3] = x;
    let add =
        |a: int16x8x2_t, b: int16x8x2_t| int16x8x2_t(vaddq_s16(a.0, b.0), vaddq_s16(a.1, b.1));
    let sub =
        |a: int16x8x2_t, b: int16x8x2_t| int16x8x2_t(vsubq_s16(a.0, b.0), vsubq_s16(a.1, b.1));
    let (p, q, r, d) = (add(x0, x1), sub(x0, x1), add(x2, x3), sub(x2, x3));
    let (nr, nd) = (
        int16x8x2_t(vnegq_s16(r.0), vnegq_s16(r.1)),
        int16x8x2_t(vnegq_s16(d.0), vnegq_s16(d.1)),
    );
    // q - j d = (q_re + d_im, q_im - d_re), q + j d = (q_re - d_im, q_im + d_re).
    let minus_j = int16x8x2_t(vrhaddq_s16(q.0, d.1), vrhaddq_s16(q.1, nd.0));
    let plus_j = int16x8x2_t(vrhaddq_s16(q.0, nd.1), vrhaddq_s16(q.1, d.0));
    let (y1, y3) = if inverse {
        (plus_j, minus_j)
    } else {
        (minus_j, plus_j)
    };
    [
        int16x8x2_t(vrhaddq_s16(p.0, r.0), vrhaddq_s16(p.1, r.1)),
        y1,
        int16x8x2_t(vrhaddq_s16(p.0, nr.0), vrhaddq_s16(p.1, nr.1)),
        y3,
    ]
}

/// The last stage of an odd number of radix-2 factors: radix 2 with `h = n / 2`.
#[allow(
    clippy::large_stack_frames,
    reason = "the lint counts the `i32` vectors of the exact butterflies before optimization; \
              the loops keep them in registers"
)]
#[target_feature(enable = "neon")]
#[inline]
fn last_radix2<const KIND: u8>(
    data: &mut [i16],
    tw: &[i16],
    h: usize,
    step: usize,
    inverse: bool,
    shift: u32,
) {
    let minus_shift = vdupq_n_s16(-(shift as i16));
    let (lo, hi) = data.split_at_mut(2 * h);
    for (i, (a, c)) in lo
        .chunks_exact_mut(16)
        .zip(hi.chunks_exact_mut(16))
        .enumerate()
    {
        let (Some(a), Some(c)) = (a.first_chunk_mut::<16>(), c.first_chunk_mut::<16>()) else {
            continue;
        };
        let w = clamp(twiddles(tw, i * L, step, L));
        if is_exact(KIND) {
            // `(a 2^15 +- c w) / 2^(15 + s)`, rounded once: the add fused with the rounding
            // and the narrowing (`raddhn`, a division by `2^16`) for the shifts 0 (both
            // terms doubled) and 1, halving and `sqrshrn #16` for the shift 2.
            let (av, cv, w) = (load2(a), load2(c), direction(w, inverse));
            let (av, b) = match KIND - EXACT {
                0 => (widen_by::<16>(av), product_doubled(cv, w)),
                _ => (widen(av), product(cv, w)),
            };
            let (x, y) = if KIND - EXACT < 2 {
                let (re, im) = (|v: Wide| [v[0], v[1]], |v: Wide| [v[2], v[3]]);
                (
                    int16x8x2_t(add_high(re(av), re(b), true), add_high(im(av), im(b), true)),
                    int16x8x2_t(
                        add_high(re(av), re(b), false),
                        add_high(im(av), im(b), false),
                    ),
                )
            } else {
                (
                    narrow_by::<16>(halve::<true>(av, b)),
                    narrow_by::<16>(halve::<false>(av, b)),
                )
            };
            store2(a, x);
            store2(c, y);
            continue;
        }
        let w = direction(
            if KIND == SCALED {
                scale(w, minus_shift)
            } else {
                w
            },
            inverse,
        );
        let av = load2(a);
        let av = if KIND == SCALED {
            scale(av, minus_shift)
        } else {
            av
        };
        let b = cmul(load2(c), w);
        if KIND == HALVING {
            store2(
                a,
                int16x8x2_t(sum::<true>(av.0, b.0), sum::<true>(av.1, b.1)),
            );
            store2(
                c,
                int16x8x2_t(dif::<true>(av.0, b.0), dif::<true>(av.1, b.1)),
            );
        } else {
            store2(
                a,
                int16x8x2_t(sum::<false>(av.0, b.0), sum::<false>(av.1, b.1)),
            );
            store2(
                c,
                int16x8x2_t(dif::<false>(av.0, b.0), dif::<false>(av.1, b.1)),
            );
        }
    }
}

/// The upper bound of the largest squared magnitude of the samples from a norm of [`norm`].
fn norm_bound(n: i16) -> u64 {
    (u64::try_from(n).unwrap_or(0) + 2) << 16
}

/// The norm (see [`norm`]) of the largest sample of `data`, from which block floating point
/// takes the shift of its first stage.
#[target_feature(enable = "neon")]
#[inline]
fn input_norm(data: &[i16]) -> i16 {
    // 32 samples per iteration (`n >= 64`).
    let mut m = vdupq_n_s16(0);
    for chunk in data.chunks_exact(64) {
        for part in chunk.chunks_exact(16) {
            if let Some(src) = part.first_chunk::<16>() {
                let v = load2(src);
                m = vmaxq_s16(m, norm(v.0, v.1));
            }
        }
    }
    vmaxvq_s16(m)
}

/// The stages of block floating point for an input whose largest squared magnitude is at
/// most `input`; returns the exponent. Every stage but the last one tracks the largest norm of
/// its output (see [`norm`]), from which the next one takes its shift ([`bfp_shift`]); the
/// first and the last stage are exact (the shift is part of the kind, `EXACT + s`), the
/// others in `i16` lanes (see [`bfp_plan`]).
#[target_feature(enable = "neon")]
#[inline]
fn stages_bfp(
    data: &mut [i16],
    tw: &[i16],
    log2n: u32,
    stride: usize,
    inverse: bool,
    input: u64,
) -> i32 {
    let n = 1usize << log2n;
    let mut norm = input;
    let mut exponent = 0i32;
    let mut h = 1;
    while 4 * h <= n {
        let last = 4 * h == n;
        let (kind, shift) = bfp_plan(norm, 4, h == 1 || last);
        let step = n / (4 * h) * stride;
        let d = &mut *data;
        macro_rules! run {
            ($kind:expr, $track:literal) => {
                if h == 1 {
                    first_pass::<{ $kind }, $track>(d, log2n, inverse, shift)
                } else {
                    stage::<{ $kind }, $track>(d, tw, h, step, inverse, shift)
                }
            };
        }
        // The stages between the first and the last one track; the first one does too,
        // the last one does not.
        let m = match (kind, shift, last) {
            (PLAIN, _, _) => run!(PLAIN, true),
            (SCALED, _, _) => run!(SCALED, true),
            (_, 0, false) => run!(EXACT, true),
            (_, 1, false) => run!(EXACT + 1, true),
            (_, 2, false) => run!(EXACT + 2, true),
            (_, _, false) => run!(EXACT + 3, true),
            (_, 0, true) => run!(EXACT, false),
            (_, 1, true) => run!(EXACT + 1, false),
            (_, 2, true) => run!(EXACT + 2, false),
            (_, _, true) => run!(EXACT + 3, false),
        };
        norm = norm_bound(m);
        exponent += shift as i32;
        h *= 4;
    }
    if h < n {
        let shift = bfp_shift(norm, 2);
        match shift {
            0 => last_radix2::<EXACT>(data, tw, h, stride, inverse, 0),
            1 => last_radix2::<{ EXACT + 1 }>(data, tw, h, stride, inverse, 1),
            _ => last_radix2::<{ EXACT + 2 }>(data, tw, h, stride, inverse, 2),
        }
        exponent += shift as i32;
    }
    exponent
}

fearless_simd::kernel!(
    /// The transform of the samples in natural order, at least 64 (the tiles of the first
    /// pass); returns the exponent. Fixed scaling makes no pass over the input: the first
    /// stage halves and tracks its output, and an output beyond
    /// [`crate::generic::fft::q15::STAGE_LIMIT`] takes the over-range plan (see [`fixed_fits`])
    /// from the second stage on, in the same loop (K-fft-21). Unlike on x86 and wasm (see
    /// `radix4::transform`), a copy of the stages of its own does not pay here: next to the stages
    /// in range it makes the compiler move the stage functions out of line (3 % more instructions
    /// for every plan), and out of line it costs the over-range plan 7 % more.
    #[inline(always)]
    pub(crate) fn stages(
        t: Neon,
        data: &mut [i16],
        tw: &[i16],
        log2n: u32,
        stride: usize,
        inverse: bool,
        block_float: bool,
    ) -> i32 {
        let n = 1usize << log2n;
        if block_float {
            let input = norm_bound(input_norm(data));
            return stages_bfp(data, tw, log2n, stride, inverse, input);
        }
        // Fixed scaling halves the adds (`srhadd`, `shsub` cost what the saturating adds
        // cost). The first stage halves both levels, which no input can take out of range,
        // and tracks its output: an output beyond the range of the halving stages (see
        // `fixed_fits`) takes the over-range plan from the second stage on, which scales by
        // `2^-3` and owes a halving until a later stage gives it back.
        let fixed = HALVING;
        // The largest squared magnitude of the stage input while it is tracked.
        let mut bound = norm_bound(first_pass::<HALVING, true>(data, log2n, inverse, 2));
        let mut owed = !fixed_fits(bound);
        let mut exponent = 2i32;
        let mut h = 4;
        while 4 * h <= n {
            let last = 4 * h == n;
            let (kind, shift) = if owed && h == 4 {
                (SCALED, 3)
            } else if owed {
                let (shift, still) = owed_stage(bound, last);
                owed = still;
                (SCALED, shift)
            } else {
                plan(None, 4, fixed)
            };
            let step = n / (4 * h) * stride;
            let track = owed && !last;
            let d = &mut *data;
            let m = match (kind, track) {
                (HALVING, _) => stage::<HALVING, false>(d, tw, h, step, inverse, shift),
                (_, false) => stage::<SCALED, false>(d, tw, h, step, inverse, shift),
                (_, true) => stage::<SCALED, true>(d, tw, h, step, inverse, shift),
            };
            if track {
                bound = norm_bound(m);
            }
            exponent += shift as i32;
            h *= 4;
        }
        if h < n {
            // A halving still owed is given back here: the stage adds without scaling.
            if owed {
                last_radix2::<PLAIN>(data, tw, h, stride, inverse, 0);
            } else {
                last_radix2::<HALVING>(data, tw, h, stride, inverse, 1);
                exponent += 1;
            }
        }
        exponent
    }
);
