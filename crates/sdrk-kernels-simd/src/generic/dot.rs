//! `dot` and `dot_real`: the dot product of a window of samples with real taps.
//!
//! - `f32` and `C32`: generic code with [`ACC`] vector accumulators, so that the additions of
//!   one vector do not wait for the previous ones (the scalar sums in the order of the
//!   contract, one dependency chain per component). The levels with fused multiply-add (AVX2,
//!   AVX-512, NEON) use it (decision D5). `C32` multiplies a vector of interleaved samples by
//!   the taps duplicated for the real and the imaginary lane (`zip_low`/`zip_high` of the taps
//!   with themselves). The remainder after the whole vectors is summed in scalar code. The
//!   result is within the contract of `docs/kernels.md` (120 dB) but not bit-identical with the
//!   scalar: the sums are formed in another order (and fused on the levels with FMA), which
//!   makes them more accurate, not less (the error grows with the length of each chain).
//! - `Q15` and `CQ15`: exact integer sums, bit-identical with the scalar. The level-specific
//!   paths (`x86`, `neon`, `wasm` below) multiply with the instructions that multiply 16-bit
//!   lanes and add adjacent products into 32-bit lanes (`pmaddwd`, `i32x4.dot_i16x8_s`) or
//!   widen the products (`smull`); every SIMD level has a path.

use fearless_simd::{Simd as SimdToken, f32x4, f32x8, f32x16, prelude::*};
use sdrk_core::kernels::dot::{Dot, DotReal};
use sdrk_core::num::Acc64;
use sdrk_core::{C32, CQ15, Q15, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::dispatch_fn;
use crate::util::check_len;

/// Vector accumulators of the `f32` and `C32` sums.
const ACC: usize = 8;

/// Whether the level has fused multiply-add for the float sums (decision D5: AVX2, AVX-512
/// and NEON).
#[inline(always)]
fn has_fma<S: SimdToken>(simd: S) -> bool {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        level.as_avx2().is_some()
    }
    #[cfg(target_arch = "aarch64")]
    {
        level.as_neon().is_some()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = level;
        false
    }
}

/// The sum of the accumulators as a balanced tree (`A` a power of two).
#[inline(always)]
fn tree<S: SimdToken, V: SimdFloat<S, Element = f32>, const A: usize>(acc: [V; A], zero: V) -> V {
    let mut acc = acc;
    let mut n = A;
    while n > 1 {
        n /= 2;
        let (lo, hi) = acc.split_at_mut(n);
        for (a, b) in lo.iter_mut().zip(hi.iter()) {
            *a += *b;
        }
    }
    acc.first().copied().unwrap_or(zero)
}

/// `acc + a * b`, fused where `FMA`.
#[inline(always)]
fn madd<S: SimdToken, V: SimdFloat<S, Element = f32>, const FMA: bool>(a: V, b: V, acc: V) -> V {
    if FMA { a.mul_add(b, acc) } else { acc + a * b }
}

/// `sum x[i] * taps[i]` with [`ACC`] accumulators of the vector type `V`.
#[inline(always)]
fn dot_f32_v<S: SimdToken, V: SimdFloat<S, Element = f32>, const FMA: bool, const ACC: usize>(
    simd: S,
    x: &[f32],
    taps: &[f32],
) -> f32 {
    let l = V::LEN;
    let zero = V::splat(simd, 0.0);
    let mut acc = [zero; ACC];
    let blocks = x.len() / (ACC * l);
    let (xb, xr) = x.split_at(blocks * ACC * l);
    let (tb, tr) = taps.split_at(blocks * ACC * l);
    for (xs, ts) in xb.chunks_exact(ACC * l).zip(tb.chunks_exact(ACC * l)) {
        for (a, (xv, tv)) in acc
            .iter_mut()
            .zip(xs.chunks_exact(l).zip(ts.chunks_exact(l)))
        {
            *a = madd::<S, V, FMA>(V::from_slice(simd, xv), V::from_slice(simd, tv), *a);
        }
    }
    // The remaining whole vectors in one more accumulator (indexing `acc` by a run-time count
    // would keep the accumulators in memory), then the scalar rest.
    let whole = xr.len() / l;
    let (xv, xs) = xr.split_at(whole * l);
    let (tv, ts) = tr.split_at(whole * l);
    let mut rest = zero;
    for (xv, tv) in xv.chunks_exact(l).zip(tv.chunks_exact(l)) {
        rest = madd::<S, V, FMA>(V::from_slice(simd, xv), V::from_slice(simd, tv), rest);
    }
    let mut sum = (tree(acc, zero) + rest).reduce_sum();
    for (&s, &h) in xs.iter().zip(ts) {
        sum += s * h;
    }
    sum
}

/// The sum of the even lanes (the real parts) and of the odd lanes (the imaginary parts) of a
/// vector of interleaved complex values, in the order of `unzip_low`/`unzip_high` with zero
/// followed by `reduce_sum` (the same bits) without the two lane permutations and the second
/// reduction: at AVX2 nine instructions instead of fifteen per call.
trait PairSum: Copy {
    fn pair_sum(self) -> (f32, f32);
}

impl<S: SimdToken> PairSum for f32x4<S> {
    #[inline(always)]
    fn pair_sum(self) -> (f32, f32) {
        match *self.as_slice() {
            [r0, i0, r1, i1] => (r0 + r1, i0 + i1),
            _ => (0.0, 0.0),
        }
    }
}

impl<S: SimdToken> PairSum for f32x8<S> {
    #[inline(always)]
    fn pair_sum(self) -> (f32, f32) {
        let (lo, hi) = self.split();
        let ((r0, i0), (r1, i1)) = (lo.pair_sum(), hi.pair_sum());
        (r0 + r1, i0 + i1)
    }
}

/// `reduce_sum` of 16 lanes adds the halves first: the same as the 8-lane form of their sum.
impl<S: SimdToken> PairSum for f32x16<S> {
    #[inline(always)]
    fn pair_sum(self) -> (f32, f32) {
        let (lo, hi) = self.split();
        (lo + hi).pair_sum()
    }
}

/// `sum x[i] * taps[i]` of interleaved complex samples `x` (`2 n` floats) with `n` real taps,
/// with [`ACC`] accumulators of the vector type `V`: one vector of taps covers two vectors of
/// samples.
#[inline(always)]
fn dot_c32_v<
    S: SimdToken,
    V: SimdFloat<S, Element = f32> + PairSum,
    const FMA: bool,
    const ACC: usize,
>(
    simd: S,
    x: &[f32],
    taps: &[f32],
) -> (f32, f32) {
    let l = V::LEN;
    let zero = V::splat(simd, 0.0);
    let mut acc = [zero; ACC];
    let step = ACC / 2 * l;
    let blocks = taps.len() / step;
    let (tb, tr) = taps.split_at(blocks * step);
    let (xb, xr) = x.split_at(2 * blocks * step);
    for (ts, xs) in tb.chunks_exact(step).zip(xb.chunks_exact(2 * step)) {
        for (pair, (tv, xv)) in acc
            .chunks_exact_mut(2)
            .zip(ts.chunks_exact(l).zip(xs.chunks_exact(2 * l)))
        {
            let t = V::from_slice(simd, tv);
            let (x0, x1) = xv.split_at(l);
            if let [a0, a1] = pair {
                *a0 = madd::<S, V, FMA>(V::from_slice(simd, x0), t.zip_low(t), *a0);
                *a1 = madd::<S, V, FMA>(V::from_slice(simd, x1), t.zip_high(t), *a1);
            }
        }
    }
    // The remaining whole vectors of taps in two more accumulators (see `dot_f32_v`), then the
    // scalar rest.
    let whole = tr.len() / l;
    let (tv, ts) = tr.split_at(whole * l);
    let (xv, xs) = xr.split_at(2 * whole * l);
    let (mut r0, mut r1) = (zero, zero);
    for (tv, xv) in tv.chunks_exact(l).zip(xv.chunks_exact(2 * l)) {
        let t = V::from_slice(simd, tv);
        let (x0, x1) = xv.split_at(l);
        r0 = madd::<S, V, FMA>(V::from_slice(simd, x0), t.zip_low(t), r0);
        r1 = madd::<S, V, FMA>(V::from_slice(simd, x1), t.zip_high(t), r1);
    }
    let (mut re, mut im) = (tree(acc, zero) + (r0 + r1)).pair_sum();
    for (s, &h) in xs.chunks_exact(2).zip(ts) {
        if let [sr, si] = *s {
            re += sr * h;
            im += si * h;
        }
    }
    (re, im)
}

/// `dot_real` `f32` at the native width of the level.
#[inline(always)]
fn dot_f32<S: SimdToken>(simd: S, x: &[f32], taps: &[f32], out: &mut f32) {
    let fma = has_fma(simd);
    *out = match (S::f32s::LEN, fma) {
        (16, _) => dot_f32_v::<S, f32x16<S>, true, ACC>(simd, x, taps),
        (8, _) => dot_f32_v::<S, f32x8<S>, true, ACC>(simd, x, taps),
        (_, true) => dot_f32_v::<S, f32x4<S>, true, ACC>(simd, x, taps),
        _ => dot_f32_v::<S, f32x4<S>, false, ACC>(simd, x, taps),
    };
}

/// `dot` `C32` at the native width of the level.
#[inline(always)]
fn dot_c32<S: SimdToken>(simd: S, x: &[f32], taps: &[f32], out: &mut (f32, f32)) {
    let fma = has_fma(simd);
    *out = match (S::f32s::LEN, fma) {
        (16, _) => dot_c32_v::<S, f32x16<S>, true, ACC>(simd, x, taps),
        (8, _) => dot_c32_v::<S, f32x8<S>, true, ACC>(simd, x, taps),
        (_, true) => dot_c32_v::<S, f32x4<S>, true, ACC>(simd, x, taps),
        _ => dot_c32_v::<S, f32x4<S>, false, ACC>(simd, x, taps),
    };
}

// The entries, one function per level (see `dispatch_fn!`): with the level detected at run time,
// `dispatch!` hands the kernel a closure over references, which costs the `Q15` sums about a
// tenth more instructions per sample at AVX2.
dispatch_fn!(fn run_c32(x: &[f32], taps: &[f32], out: &mut (f32, f32)) => dot_c32);
dispatch_fn!(fn run_f32(x: &[f32], taps: &[f32], out: &mut f32) => dot_f32);
dispatch_fn!(fn run_cq15(x: &[i16], taps: &[i16], out: &mut Option<Partial>) => dot_cq15);
dispatch_fn!(fn run_q15(x: &[i16], taps: &[i16], out: &mut Option<Partial>) => dot_q15);

impl Dot<C32> for Simd {
    fn dot(&self, x: &[C32], taps: &[f32]) -> Result<C32> {
        check_len(x.len(), taps.len())?;
        let xf: &[f32] = bytemuck::cast_slice(x);
        let mut out = (0.0, 0.0);
        run_c32(xf, taps, &mut out);
        Ok(C32::new(out.0, out.1))
    }
}

impl DotReal<f32> for Simd {
    fn dot_real(&self, x: &[f32], taps: &[f32]) -> Result<f32> {
        check_len(x.len(), taps.len())?;
        let mut out = 0.0;
        run_f32(x, taps, &mut out);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------
// Q15 and CQ15

/// The exact sums of a level-specific path: the samples done and their sums (`re`, `im`; the
/// real `dot_real` uses `re`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Partial {
    pub(crate) done: usize,
    pub(crate) re: i64,
    pub(crate) im: i64,
}

/// The level-specific path of `dot` `CQ15` (`x`: `2 n` interleaved values, `taps`: `n`), if the
/// level has one.
#[inline(always)]
fn dot_cq15_level<S: SimdToken>(simd: S, x: &[i16], taps: &[i16]) -> Option<Partial> {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return Some(crate::x86::dot::dot_cq15_avx512(t, x, taps));
        }
        if let Some(t) = level.as_avx2() {
            return Some(crate::x86::dot::dot_cq15_avx2(t, x, taps));
        }
        if let Some(t) = level.as_sse4_2() {
            return Some(crate::x86::dot::dot_cq15_sse4_2(t, x, taps));
        }
        if let Some(t) = crate::level::sse2_only(level) {
            return Some(crate::x86::dot::dot_cq15_sse2(t, x, taps));
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return Some(crate::aarch64::dot::dot_cq15(t, x, taps));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return Some(crate::wasm32::dot::dot_cq15(t, x, taps));
    }
    let _ = (level, x, taps);
    None
}

/// The level-specific path of `dot_real` `Q15`, if the level has one.
#[inline(always)]
fn dot_q15_level<S: SimdToken>(simd: S, x: &[i16], taps: &[i16]) -> Option<Partial> {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx2() {
            return Some(crate::x86::dot::dot_q15_avx2(t, x, taps));
        }
        if let Some(t) = level.as_sse4_2() {
            return Some(crate::x86::dot::dot_q15_sse4_2(t, x, taps));
        }
        if let Some(t) = crate::level::sse2_only(level) {
            return Some(crate::x86::dot::dot_q15_sse2(t, x, taps));
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return Some(crate::aarch64::dot::dot_q15(t, x, taps));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return Some(crate::wasm32::dot::dot_q15(t, x, taps));
    }
    let _ = (level, x, taps);
    None
}

#[inline(always)]
fn dot_cq15<S: SimdToken>(simd: S, x: &[i16], taps: &[i16], out: &mut Option<Partial>) {
    *out = dot_cq15_level(simd, x, taps);
}

#[inline(always)]
fn dot_q15<S: SimdToken>(simd: S, x: &[i16], taps: &[i16], out: &mut Option<Partial>) {
    *out = dot_q15_level(simd, x, taps);
}

/// The samples of a level path: at most this many per call of the path, so that its `i64`
/// sums cannot overflow (`2^30` per product); a longer input is split into such runs, whose
/// sums are added with the saturation of `Acc64`, as the scalar does.
const RUN: usize = 1 << 30;

impl Dot<CQ15> for Simd {
    fn dot(&self, x: &[CQ15], taps: &[Q15]) -> Result<CQ15> {
        check_len(x.len(), taps.len())?;
        let (mut re, mut im) = (Acc64::default(), Acc64::default());
        for (xs, ts) in x.chunks(RUN).zip(taps.chunks(RUN)) {
            let xi: &[i16] = bytemuck::cast_slice(xs);
            let ti: &[i16] = bytemuck::cast_slice(ts);
            let mut part = None;
            run_cq15(xi, ti, &mut part);
            let Some(p) = part else {
                return Scalar.dot(x, taps);
            };
            let (mut r, mut i) = (p.re, p.im);
            for (s, h) in xs.iter().zip(ts).skip(p.done) {
                r += i64::from(i32::from(s.re.0) * i32::from(h.0));
                i += i64::from(i32::from(s.im.0) * i32::from(h.0));
            }
            re.0 = re.0.saturating_add(r);
            im.0 = im.0.saturating_add(i);
        }
        Ok(CQ15 {
            re: re.finish(),
            im: im.finish(),
        })
    }
}

impl DotReal<Q15> for Simd {
    fn dot_real(&self, x: &[Q15], taps: &[Q15]) -> Result<Q15> {
        check_len(x.len(), taps.len())?;
        let mut acc = Acc64::default();
        for (xs, ts) in x.chunks(RUN).zip(taps.chunks(RUN)) {
            let xi: &[i16] = bytemuck::cast_slice(xs);
            let ti: &[i16] = bytemuck::cast_slice(ts);
            let mut part = None;
            run_q15(xi, ti, &mut part);
            let Some(p) = part else {
                return Scalar.dot_real(x, taps);
            };
            let mut r = p.re;
            for (s, h) in xs.iter().zip(ts).skip(p.done) {
                r += i64::from(i32::from(s.0) * i32::from(h.0));
            }
            acc.0 = acc.0.saturating_add(r);
        }
        Ok(acc.finish())
    }
}

/// Vectors (of 16-bit lanes) between two flushes of the 32-bit sums of the split products
/// (see `x86`): a lane of a sum gains at most `2^24` per vector, so 64 vectors stay below
/// `2^30`.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const FLUSH: usize = 64;

/// `$body` with `$xv: &[i16; $xs]` and `$tv: &[i16; $ts]`, the corresponding blocks of `$x` and
/// `$t`: in groups of four (unrolled) first, then one at a time. A macro, not a function with a
/// closure: the body must be compiled inside the `#[target_feature]` function of the path.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! pairs {
    ($x:expr, $t:expr, $xs:literal, $ts:literal, |$xv:ident, $tv:ident| $body:block) => {{
        // One closure for both loops: two expansions of the body would exceed the stack frame
        // the lint allows in unoptimized builds. It inherits the target features and is inlined.
        let mut body = |$xv: &[i16; $xs], $tv: &[i16; $ts]| $body;
        let groups = ($x.len() / (4 * $xs)).min($t.len() / (4 * $ts));
        let (xg, xr) = $x.split_at(groups * 4 * $xs);
        let (tg, tr) = $t.split_at(groups * 4 * $ts);
        let (xg, _) = xg.as_chunks::<{ 4 * $xs }>();
        let (tg, _) = tg.as_chunks::<{ 4 * $ts }>();
        for (xq, tq) in xg.iter().zip(tg) {
            let (xq, _) = xq.as_chunks::<$xs>();
            let (tq, _) = tq.as_chunks::<$ts>();
            for (xv, tv) in xq.iter().zip(tq) {
                body(xv, tv);
            }
        }
        let (xr, _) = xr.as_chunks::<$xs>();
        let (tr, _) = tr.as_chunks::<$ts>();
        for (xv, tv) in xr.iter().zip(tr) {
            body(xv, tv);
        }
    }};
}
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use pairs;

/// The sum of the 32-bit lanes of `v` at the even positions and at the odd positions.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn lane_sums(v: &[i32]) -> (i64, i64) {
    let (mut even, mut odd) = (0i64, 0i64);
    for pair in v.chunks_exact(2) {
        if let [a, b] = *pair {
            even += i64::from(a);
            odd += i64::from(b);
        }
    }
    (even, odd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::dispatch;

    /// `PairSum` of `N`-lane vectors against `unzip_low`/`unzip_high` with zero and
    /// `reduce_sum`, the form it replaces, bit for bit.
    #[inline(always)]
    fn check<S: SimdToken, V: SimdFloat<S, Element = f32> + PairSum>(simd: S, values: &[f32]) {
        let zero = V::splat(simd, 0.0);
        for w in values.windows(V::LEN).step_by(3) {
            let v = V::from_slice(simd, w);
            let (re, im) = v.pair_sum();
            let want = (
                v.unzip_low(zero).reduce_sum(),
                v.unzip_high(zero).reduce_sum(),
            );
            assert_eq!(
                (re.to_bits(), im.to_bits()),
                (want.0.to_bits(), want.1.to_bits())
            );
        }
    }

    #[inline(always)]
    fn check_all<S: SimdToken>(simd: S, values: &[f32]) {
        check::<S, f32x4<S>>(simd, values);
        check::<S, f32x8<S>>(simd, values);
        check::<S, f32x16<S>>(simd, values);
    }

    #[test]
    fn pair_sum_has_the_bits_of_unzip_and_reduce_sum() {
        let mut state = 0x2545_f491_u32;
        let scales = [1.0, -1e-3, 1e4, -7.5];
        let values: [f32; 400] = core::array::from_fn(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            // Mixed magnitudes, so that the order of the additions shows in the bits.
            f32::from_bits(0x3f80_0000 | (state >> 9)) * scales.get(i % 4).copied().unwrap_or(1.0)
        });
        dispatch!(simd => check_all(simd, &values));
    }
}
