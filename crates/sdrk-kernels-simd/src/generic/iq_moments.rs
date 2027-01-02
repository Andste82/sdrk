//! `iq_moments` `C32` and `CQ15` (K-iq_moments-1 to K-iq_moments-3).
//!
//! Every level has a path of its own (`x86`, `aarch64`, `wasm32`): it takes the whole blocks of
//! eight samples and returns the eight lanes of every `f32` sum in the order of the partial sums
//! of the contract, each lane fed in the order of the scalar, so the sums carry the bits of the
//! scalar. The extremes skip a NaN and the counts are integers, so the paths reduce them in any
//! order. The samples after the last whole block are added here to the lanes 0 up with the
//! arithmetic of the scalar (a zero-padded block would add the moments of `-shift`), then the
//! tree of the contract joins the lanes. A target without a SIMD level runs the scalar.

use sdrk_core::kernels::iq_moments::{
    IQ_MOMENTS_PARTIALS, IqMoments, IqMomentsParams, IqMomentsSums, check_iq_moments_len,
    q30_to_f32,
};
use sdrk_core::num::dot_complex_tree;
use sdrk_core::{C32, CQ15, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::level::dispatch_fn;

/// Lanes of a block: the partial sums of the contract.
pub(crate) const L: usize = IQ_MOMENTS_PARTIALS;

/// The lanes of one `f32` sum, lane `k` partial sum `k`.
pub(crate) type Lanes = [f32; L];

/// The powers of `d`: `d`, `d^2`, `d^3`, `d^4` of `d = (pf - shift) * scale`.
#[inline(always)]
pub(crate) fn powers(pf: f32, shift: f32, scale: f32) -> [f32; 4] {
    let d = (pf - shift) * scale;
    let d2 = d * d;
    [d, d2, d2 * d, d2 * d2]
}

/// What a `C32` path returns for the whole blocks of its input.
#[derive(Clone, Copy)]
pub(crate) struct C32Part {
    /// The samples taken (whole blocks).
    pub(crate) done: usize,
    /// `Σ re`, `Σ im`, `Σ re^2`, `Σ im^2`, `Σ re im`, `Σ d` .. `Σ d^4`, lane by lane.
    pub(crate) sums: [Lanes; 9],
    pub(crate) min_p: f32,
    pub(crate) max_p: f32,
    pub(crate) max_abs: f32,
    pub(crate) clip: u32,
    pub(crate) bad: u32,
}

impl C32Part {
    pub(crate) const EMPTY: Self = Self {
        done: 0,
        sums: [[0.0; L]; 9],
        min_p: f32::INFINITY,
        max_p: 0.0,
        max_abs: 0.0,
        clip: 0,
        bad: 0,
    };

    /// Joins the extremes and counts of one lane set (any order, K-iq_moments-1).
    #[inline(always)]
    pub(crate) fn join(&mut self, min_p: &Lanes, max_p: &Lanes, max_abs: &Lanes) {
        for k in 0..L {
            let (mn, mx, ma) = (
                min_p.get(k).copied().unwrap_or(f32::INFINITY),
                max_p.get(k).copied().unwrap_or(0.0),
                max_abs.get(k).copied().unwrap_or(0.0),
            );
            self.min_p = if mn < self.min_p { mn } else { self.min_p };
            self.max_p = if mx > self.max_p { mx } else { self.max_p };
            self.max_abs = if ma > self.max_abs { ma } else { self.max_abs };
        }
    }
}

/// What a `CQ15` path returns for the whole blocks of its input.
#[derive(Clone, Copy)]
pub(crate) struct Cq15Part {
    /// The samples taken (whole blocks).
    pub(crate) done: usize,
    /// `Σ d` .. `Σ d^4`, lane by lane.
    pub(crate) d: [Lanes; 4],
    pub(crate) sum_i: i64,
    pub(crate) sum_q: i64,
    pub(crate) sum_ii: i64,
    pub(crate) sum_qq: i64,
    pub(crate) sum_iq: i64,
    pub(crate) min_p: u32,
    pub(crate) max_p: u32,
    pub(crate) max_abs: u16,
    pub(crate) clip: u32,
}

impl Cq15Part {
    pub(crate) const EMPTY: Self = Self {
        done: 0,
        d: [[0.0; L]; 4],
        sum_i: 0,
        sum_q: 0,
        sum_ii: 0,
        sum_qq: 0,
        sum_iq: 0,
        min_p: u32::MAX,
        max_p: 0,
        max_abs: 0,
        clip: 0,
    };
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
/// The lane sums of `v` as `i64` (an integer sum in any order).
#[inline(always)]
pub(crate) fn lane_sum(v: &[i32]) -> i64 {
    v.iter().map(|&a| i64::from(a)).sum()
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
/// The `i64` value of lanes that hold `hi * 2^16 + lo` as the sums `hi` and `lo`.
#[inline(always)]
pub(crate) fn split_sum(hi: &[i32], lo: &[i32]) -> i64 {
    65_536 * lane_sum(hi) + lane_sum(lo)
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
/// The first `N` values of `v`.
#[inline(always)]
pub(crate) fn first<T: Copy + Default, const N: usize>(v: &[T]) -> [T; N] {
    let mut a = [T::default(); N];
    for (d, &s) in a.iter_mut().zip(v) {
        *d = s;
    }
    a
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
/// Partial sums 0 to 3 and 4 to 7 as the eight lanes of a sum.
#[inline(always)]
pub(crate) fn join(lo: [f32; 4], hi: [f32; 4]) -> Lanes {
    let [a0, a1, a2, a3] = lo;
    let [a4, a5, a6, a7] = hi;
    [a0, a1, a2, a3, a4, a5, a6, a7]
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
/// The clipping thresholds of `CQ15` (the module documentation): above `hi` or below `lo`.
#[inline(always)]
pub(crate) fn thresholds(clip: u16) -> (i16, i16) {
    let c = i32::from(clip);
    (
        (c - 1).clamp(-32768, 32767) as i16,
        (1 - c).clamp(-32768, 32767) as i16,
    )
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
/// The power of `p - (p >> 31)` (the module documentation) back as a `u32`.
#[inline(always)]
pub(crate) fn power(q: i32) -> u32 {
    if q == i32::MAX { 1 << 31 } else { q as u32 }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
/// The integer figures of a `CQ15` path: the lanes of the sums (`hi`/`lo` halves), the
/// smallest and the largest component and power, and the samples that were not clipped.
#[inline(always)]
pub(crate) fn cq15_ints(
    part: &mut Cq15Part,
    s: &[[i32; 8]; 8],
    vmax: &[i16],
    vmin: &[i16],
    mn: &[i32],
    mx: &[i32],
    uncl: &[i32],
) {
    let [re, im, rr_h, rr_l, pp_h, pp_l, ri_h, ri_l] = s;
    part.sum_i = lane_sum(re);
    part.sum_q = lane_sum(im);
    part.sum_ii = split_sum(rr_h, rr_l);
    part.sum_qq = split_sum(pp_h, pp_l) - part.sum_ii;
    part.sum_iq = split_sum(ri_h, ri_l);
    let hi = vmax.iter().map(|&v| i32::from(v)).max().unwrap_or(0);
    let lo = vmin.iter().map(|&v| i32::from(v)).min().unwrap_or(0);
    part.max_abs = hi.max(-lo).clamp(0, 32768) as u16;
    if part.done > 0 {
        part.min_p = power(mn.iter().copied().min().unwrap_or(i32::MAX));
        part.max_p = power(mx.iter().copied().max().unwrap_or(0));
    }
    part.clip = (part.done as i64 - lane_sum(uncl)) as u32;
}

/// The `C32` path of the level, `None` where it has none.
#[allow(unused_variables)]
#[inline(always)]
fn c32_level<S: fearless_simd::Simd>(
    simd: S,
    x: &[f32],
    p: &IqMomentsParams<C32>,
) -> Option<C32Part> {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return Some(crate::x86::iq_moments::c32_avx512(t, x, p));
        }
        if let Some(t) = level.as_avx2() {
            return Some(crate::x86::iq_moments::c32_avx2(t, x, p));
        }
        if let Some(t) = level.as_sse2() {
            return Some(crate::x86::iq_moments::c32_sse2(t, x, p));
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return Some(crate::aarch64::iq_moments::c32_neon(t, x, p));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return Some(crate::wasm32::iq_moments::c32_simd128(t, x, p));
    }
    let _ = level;
    None
}

/// The `CQ15` path of the level, `None` where it has none.
#[allow(unused_variables)]
#[inline(always)]
fn cq15_level<S: fearless_simd::Simd>(
    simd: S,
    x: &[i16],
    p: &IqMomentsParams<CQ15>,
) -> Option<Cq15Part> {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx2() {
            return Some(crate::x86::iq_moments::cq15_avx2(t, x, p));
        }
        if let Some(t) = level.as_sse4_2() {
            return Some(crate::x86::iq_moments::cq15_sse4_2(t, x, p));
        }
        if let Some(t) = crate::level::sse2_only(level) {
            return Some(crate::x86::iq_moments::cq15_sse2(t, x, p));
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return Some(crate::aarch64::iq_moments::cq15_neon(t, x, p));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return Some(crate::wasm32::iq_moments::cq15_simd128(t, x, p));
    }
    let _ = level;
    None
}

#[inline(always)]
fn run_c32_kernel<S: fearless_simd::Simd>(
    simd: S,
    x: &[f32],
    p: &IqMomentsParams<C32>,
    out: &mut Option<C32Part>,
) {
    *out = c32_level(simd, x, p);
}

#[inline(always)]
fn run_cq15_kernel<S: fearless_simd::Simd>(
    simd: S,
    x: &[i16],
    p: &IqMomentsParams<CQ15>,
    out: &mut Option<Cq15Part>,
) {
    *out = cq15_level(simd, x, p);
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
dispatch_fn!(fn run_c32(x: &[f32], p: &IqMomentsParams<C32>, out: &mut Option<C32Part>) => run_c32_kernel);
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
dispatch_fn!(fn run_cq15(x: &[i16], p: &IqMomentsParams<CQ15>, out: &mut Option<Cq15Part>) => run_cq15_kernel);

/// Adds the samples after the whole blocks to the lanes 0 up and joins the lanes.
fn finish_c32(mut part: C32Part, x: &[C32], p: &IqMomentsParams<C32>) -> IqMomentsSums<C32> {
    let rest = x.get(part.done..).unwrap_or(&[]);
    let mut mn = [f32::INFINITY; L];
    let mut mx = [0.0f32; L];
    let mut ma = [0.0f32; L];
    for (k, s) in rest.iter().enumerate() {
        let (re, im) = (s.re, s.im);
        let (rr, qq) = (re * re, im * im);
        let pp = rr + qq;
        let [d1, d2, d3, d4] = powers(pp, p.shift, p.scale);
        for (lanes, v) in part
            .sums
            .iter_mut()
            .zip([re, im, rr, qq, re * im, d1, d2, d3, d4])
        {
            if let Some(a) = lanes.get_mut(k) {
                *a += v;
            }
        }
        let (a, b) = (re.abs(), im.abs());
        if let (Some(n), Some(m), Some(c)) = (mn.get_mut(k), mx.get_mut(k), ma.get_mut(k)) {
            *n = pp;
            *m = pp;
            let c0 = if a > 0.0 { a } else { 0.0 };
            *c = if b > c0 { b } else { c0 };
        }
        part.clip += u32::from(a >= p.clip) | u32::from(b >= p.clip);
        // `pp` is NaN or at least 0: not finite is NaN or +inf, `!(p <= f32::MAX)`.
        part.bad += u32::from(!pp.is_finite());
    }
    part.join(&mn, &mx, &ma);
    let [si, sq, sii, sqq, siq, d1, d2, d3, d4] = part.sums.map(dot_complex_tree);
    IqMomentsSums {
        sum_i: si,
        sum_q: sq,
        sum_ii: sii,
        sum_qq: sqq,
        sum_iq: siq,
        sum_d1: d1,
        sum_d2: d2,
        sum_d3: d3,
        sum_d4: d4,
        min_p: part.min_p,
        max_p: part.max_p,
        max_abs: part.max_abs,
        count: x.len() as u32,
        clip: part.clip,
        bad: part.bad,
    }
}

/// Adds the samples after the whole blocks to the lanes 0 up and joins the lanes.
fn finish_cq15(mut part: Cq15Part, x: &[CQ15], p: &IqMomentsParams<CQ15>) -> IqMomentsSums<CQ15> {
    let rest = x.get(part.done..).unwrap_or(&[]);
    for (k, s) in rest.iter().enumerate() {
        let (re, im) = (i32::from(s.re.0), i32::from(s.im.0));
        let (rr, qq) = (re * re, im * im);
        let pp = (rr as u32).wrapping_add(qq as u32);
        for (lanes, v) in part
            .d
            .iter_mut()
            .zip(powers(q30_to_f32(pp), p.shift, p.scale))
        {
            if let Some(a) = lanes.get_mut(k) {
                *a += v;
            }
        }
        part.sum_i += i64::from(re);
        part.sum_q += i64::from(im);
        part.sum_ii += i64::from(rr);
        part.sum_qq += i64::from(qq);
        part.sum_iq += i64::from(re * im);
        part.min_p = part.min_p.min(pp);
        part.max_p = part.max_p.max(pp);
        let (a, b) = (s.re.0.unsigned_abs(), s.im.0.unsigned_abs());
        part.max_abs = part.max_abs.max(a).max(b);
        part.clip += u32::from(a >= p.clip) | u32::from(b >= p.clip);
    }
    let [d1, d2, d3, d4] = part.d.map(dot_complex_tree);
    IqMomentsSums {
        sum_i: part.sum_i,
        sum_q: part.sum_q,
        sum_ii: part.sum_ii,
        sum_qq: part.sum_qq,
        sum_iq: part.sum_iq,
        sum_d1: d1,
        sum_d2: d2,
        sum_d3: d3,
        sum_d4: d4,
        min_p: part.min_p,
        max_p: part.max_p,
        max_abs: part.max_abs,
        count: x.len() as u32,
        clip: part.clip,
        bad: 0,
    }
}

impl IqMoments<C32> for Simd {
    fn iq_moments(&self, x: &[C32], p: &IqMomentsParams<C32>) -> Result<IqMomentsSums<C32>> {
        check_iq_moments_len(x.len())?;
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        {
            let mut part = None;
            run_c32(bytemuck::cast_slice(x), p, &mut part);
            match part {
                Some(part) => Ok(finish_c32(part, x, p)),
                // A target without a SIMD level.
                None => Scalar.iq_moments(x, p),
            }
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            let _ = (
                finish_c32,
                run_c32_kernel::<fearless_simd::Fallback>,
                C32Part::EMPTY,
            );
            Scalar.iq_moments(x, p)
        }
    }
}

impl IqMoments<CQ15> for Simd {
    fn iq_moments(&self, x: &[CQ15], p: &IqMomentsParams<CQ15>) -> Result<IqMomentsSums<CQ15>> {
        check_iq_moments_len(x.len())?;
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        {
            let mut part = None;
            run_cq15(bytemuck::cast_slice(x), p, &mut part);
            match part {
                Some(part) => Ok(finish_cq15(part, x, p)),
                // A target without a SIMD level.
                None => Scalar.iq_moments(x, p),
            }
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            let _ = (
                finish_cq15,
                run_cq15_kernel::<fearless_simd::Fallback>,
                Cq15Part::EMPTY,
            );
            Scalar.iq_moments(x, p)
        }
    }
}
