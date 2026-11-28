//! Fallback implementation of the FFT kernels: iterative in-place radix-2 with a bit-reversal
//! permutation, decimation in time. The order of operations is part of the numeric contract.
//!
//! Some stages run in pairs or triples: one pass over the data applies the butterflies of two
//! (three) consecutive radix-2 stages to every group of four (eight) samples while it is in
//! registers (`C32` on x86: all stages after a single first one for odd `log2 N`; `C32`
//! elsewhere, where 32 floating-point registers hold eight samples and their seven twiddles:
//! triples, with one pair first or one single stage last for the remainder of `log2 N / 3`;
//! `CQ15` with fixed scaling: the first two, or on 64-bit targets and wasm32 all of them in
//! pairs when no clamp can act, see [`fixed_cannot_saturate`]). The butterflies and their
//! operands are those of the stage-by-stage order, so the result is the same bit for bit; only
//! the loads, stores and twiddle reads of the fused stages are saved.
//! Block floating point needs the largest magnitude between the stages and runs them one by one.
//!
//! On x86 the `C32` stage pairs of 64 points and more run on two samples per vector (`two`)
//! whenever no infinity or NaN can arise in the transform, with the same butterflies and the
//! same bits.

// `(a + b) * 0.5` is the specified, exact halving; `f32::midpoint` is not part of the contract.
#![allow(clippy::manual_midpoint, clippy::many_single_char_names)]
#![allow(
    clippy::inline_always,
    reason = "the butterflies are the loop bodies of the stages; they must not become calls"
)]

use crate::Fallback;
use crate::error::{Error, Result};
use crate::kernels::check_len;
use crate::kernels::fft::{
    Direction, Fft, FftPlan, FftScale, RealFft, RealFftPlan, Scaling, irfft_with, rfft_with,
};
use crate::types::{C32, CQ15, Q15};

fn tw_error() -> Error {
    Error::Internal("twiddle index")
}

/// Largest component magnitude above which a butterfly may need a shift of 1 (see `docs/kernels.md`).
const BFP_SHIFT1_ABOVE: i32 = 13_572;
/// Largest component magnitude above which a butterfly needs a shift of 2.
const BFP_SHIFT2_ABOVE: i32 = 27_145;

/// Swaps `data[i]` and `data[rev(i)]` for `i < rev(i)`; `data.len()` is `2^log2n`.
///
/// On x86 and wasm32, which have no bit-reverse instruction but count trailing zeros in one,
/// `rev(i)` is carried along: going from `i` to `i + 1` flips the `t + 1` lowest bits of `i`
/// (`t` = its trailing ones), which are the `t + 1` highest bits of `rev(i)`. Elsewhere (Arm's
/// `rbit`, and the embedded targets) every `rev(i)` is computed with `reverse_bits`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "wasm32"))]
fn bit_reverse<T>(data: &mut [T], log2n: u32) {
    let n = data.len();
    if n != 1 << log2n {
        bit_reverse_by_bits(data, log2n);
        return;
    }
    let mut j = 0usize;
    for i in 0..n {
        if i < j {
            data.swap(i, j);
        }
        // `t + 1 <= log2n + 1` as `i < n`, so the shift is in range; after the last `i` the
        // value of `j` is not used.
        let t = (!i).trailing_zeros();
        j ^= n - (n >> (t + 1));
    }
}

/// [`bit_reverse`] with `reverse_bits` for every index.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "wasm32")))]
fn bit_reverse<T>(data: &mut [T], log2n: u32) {
    bit_reverse_by_bits(data, log2n);
}

/// Swaps `data[i]` and `data[rev(i)]` for `i < rev(i)`, with `reverse_bits` for every index.
fn bit_reverse_by_bits<T>(data: &mut [T], log2n: u32) {
    let shift = usize::BITS - log2n;
    for i in 0..data.len() {
        let j = i.reverse_bits() >> shift;
        if i < j && j < data.len() {
            data.swap(i, j);
        }
    }
}

/// [`bit_reverse`] in `N / 4` iterations instead of `N` (`data.len()` is `2^log2n`, at least 4).
///
/// For an even `i < N/2` with `j = rev(i)` (even and below `N/2` as well): `rev(i + 1) =
/// j + N/2`, `rev(i + N/2) = j + 1` and `rev(i + N/2 + 1) = j + N/2 + 1`. One iteration swaps
/// `i + 1` with `j + N/2` (always `i + 1 < j + N/2`) and, if `i < j`, `i` with `j` and `i + N/2 +
/// 1` with `j + N/2 + 1`; the pair of `i + N/2` is that of `i' + 1` for `i' = j`. Every pair is
/// swapped once, so the permutation is that of [`bit_reverse`].
///
/// On x86 and wasm32 `j` is carried as in [`bit_reverse`] (`j = rev_{log2n - 1}(i / 2)`), elsewhere
/// it is `reverse_bits`.
fn bit_reverse_quarter<T>(data: &mut [T], log2n: u32) {
    let n = data.len();
    if log2n < 2 || n != 1 << log2n {
        bit_reverse(data, log2n);
        return;
    }
    let half = n / 2;
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "wasm32")))]
    let shift = usize::BITS - log2n;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "wasm32"))]
    let mut j = 0usize;
    for u in 0..half / 2 {
        let i = 2 * u;
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "wasm32")))]
        let j = i.reverse_bits() >> shift;
        if i < j {
            data.swap(i, j);
            data.swap(i + half + 1, j + half + 1);
        }
        data.swap(i + 1, j + half);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "wasm32"))]
        {
            // `rev_{log2n - 1}(u + 1)` from `rev_{log2n - 1}(u)`: the `t + 1` lowest bits of `u`
            // flip (`t` = its trailing ones), the `t + 1` highest of the `log2n - 1` bits of
            // `j`; `t + 1 < log2n` as `u < N/4`.
            let t = (!u).trailing_zeros();
            j ^= half - (half >> (t + 1));
        }
    }
}

/// Checks that the twiddles `tw[k * step]` for `k < count` exist: once per stage instead of
/// once per butterfly.
fn check_twiddles<T>(tw: &[T], count: usize, step: usize) -> Result<()> {
    if count == 0 || step == 0 || (count - 1).saturating_mul(step) >= tw.len() {
        Err(tw_error())
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// C32

/// The radix-2 butterfly of `C32`: `a + w c` into `a` and `a - w c` into `c` (`conj(w)` for the
/// inverse), in the order of the specification and without FMA.
#[inline(always)]
fn butterfly_c32<const INV: bool>(a: &mut C32, c: &mut C32, w: C32) {
    let wi = if INV { -w.im } else { w.im };
    let tr = w.re * c.re - wi * c.im;
    let ti = w.re * c.im + wi * c.re;
    let x = *a;
    *a = C32::new(x.re + tr, x.im + ti);
    *c = C32::new(x.re - tr, x.im - ti);
}

/// The butterflies of two stages on one group of four samples: `(x0, x1)` and `(x2, x3)` with
/// `w`, then `(x0, x2)` with `wa` and `(x1, x3)` with `wb`. The samples are read once into
/// locals and written once.
#[inline(always)]
fn quad_c32<const INV: bool>(x: [&mut C32; 4], w: C32, wa: C32, wb: C32) {
    let [x0, x1, x2, x3] = x;
    let (mut a0, mut a1, mut a2, mut a3) = (*x0, *x1, *x2, *x3);
    butterfly_c32::<INV>(&mut a0, &mut a1, w);
    butterfly_c32::<INV>(&mut a2, &mut a3, w);
    butterfly_c32::<INV>(&mut a0, &mut a2, wa);
    butterfly_c32::<INV>(&mut a1, &mut a3, wb);
    (*x0, *x1, *x2, *x3) = (a0, a1, a2, a3);
}

/// The `C32` stages of x86 on two samples at a time, for the transforms in which no infinity
/// or NaN can arise (see [`two::fits`]). Four lanes `[re0, im0, re1, im1]` hold two consecutive
/// samples as they lie in memory, so a group of lanes is one 128-bit vector that the compiler
/// loads, multiplies, adds and stores without moving the samples apart; the scalar butterflies
/// of [`quad_c32`] use one lane of the 16 vector registers.
///
/// [`two::butterfly_two`] is [`butterfly_c32`] on two samples: `tr = w.re c.re + (-wi) c.im`
/// and `ti = w.re c.im + wi c.re`. On finite values these are exactly `w.re c.re - wi c.im`
/// and `w.re c.im + wi c.re` (`x - y` is `x + (-y)`, and `(-wi) c.im` is `-(wi c.im)`). The
/// twiddles are prepared once per group as the lanes `[w.re, w.re, ...]` and `[-wi, wi, ...]`.
/// The stages, their grouping (one single stage first for an odd `log2 N`, then pairs) and the
/// butterflies of every group are those of [`stages_c32`], so the result is that of the scalar
/// stages bit for bit. Only the sign and payload of a NaN could depend on how the compiler
/// orders the operands, which is why a transform that may meet one keeps the scalar stages.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod two {
    use super::{C32, FftScale, Result, check_twiddles, stage_c32, tw_error};

    /// Two samples `[re0, im0, re1, im1]`.
    type Lanes = [f32; 4];

    /// The smallest size that takes the lanes. At 16 points the check of [`fits`] and the
    /// preparation of the twiddles cost about as much as the lanes save (`channelize_fallback`,
    /// 16 points per hop, measured 3 to 15 % more cycles with them on every x86 level, CI run
    /// 45471656947), while 64 points gain 7 to 29 % (`sapphirerapids` at `avx512` excepted,
    /// 5 % more).
    pub(super) const MIN_N: usize = 64;

    /// The largest component magnitude of the data for the lanes: `2^96`.
    const DATA_BOUND: f32 = 79_228_162_514_264_337_593_543_950_336.0;

    /// Whether no infinity or NaN can arise in the transform of `data` with the twiddles
    /// `tw[k stride]`, `k < n / 2`: every component of those twiddles is at most 1 in magnitude
    /// and every component of the data at most `2^96` (a NaN fails both tests). A butterfly
    /// then turns components of at most `M` into components of at most `3 M (1 + 2^-22)` (two
    /// products of at most `M` and two sums, each rounded), so after the at most 16 stages of
    /// `N <= 65536` they stay below `2^96 3.01^16 < 2^122`, far below `f32::MAX`.
    pub(super) fn fits(data: &[C32], tw: &[C32], n: usize, stride: usize) -> bool {
        let within =
            |ok: bool, v: &C32, bound: f32| ok & (v.re.abs() <= bound) & (v.im.abs() <= bound);
        let twiddles = match (stride, tw.get(..n / 2)) {
            // One pass over consecutive entries, which the compiler vectorizes.
            (1, Some(used)) => used.iter().fold(true, |ok, w| within(ok, w, 1.0)),
            (1, None) => false,
            _ => (tw.iter().step_by(stride.max(1)).take(n / 2))
                .fold(true, |ok, w| within(ok, w, 1.0)),
        };
        twiddles & data.iter().fold(true, |ok, x| within(ok, x, DATA_BOUND))
    }

    /// The transform of [`super::Fallback`] for data that [`fits`]: the bit reversal of
    /// [`bit_reverse_select`], the stages of [`stages`] and the scaling of the inverse. A
    /// function of its own, so that the smaller sizes and the inputs that may meet an infinity
    /// or NaN run the scalar code of before.
    #[inline(never)]
    pub(super) fn fft(
        data: &mut [C32],
        tw: &[C32],
        n: usize,
        log2n: u32,
        stride: usize,
        inverse: bool,
    ) -> Result<FftScale> {
        bit_reverse_select(data, log2n);
        if inverse {
            stages::<true>(data, tw, n, log2n, stride)?;
            let g = 1.0 / n as f32;
            for x in data.iter_mut() {
                *x = C32::new(x.re * g, x.im * g);
            }
            Ok(FftScale {
                exponent: log2n as i32,
            })
        } else {
            stages::<false>(data, tw, n, log2n, stride)?;
            Ok(FftScale { exponent: 0 })
        }
    }

    /// [`super::bit_reverse_quarter`] without a branch on `i < j`, whose outcome follows no
    /// pattern the predictor learns (about one misprediction every four samples at 64 points):
    /// the partner of `i` is `j` or `i` itself, chosen by a conditional move, and a swap of a
    /// sample with itself changes nothing. The same permutation. `data.len()` is `2^log2n`.
    pub(super) fn bit_reverse_select<T>(data: &mut [T], log2n: u32) {
        let n = data.len();
        if log2n < 2 || n != 1 << log2n {
            super::bit_reverse_quarter(data, log2n);
            return;
        }
        let half = n / 2;
        let mut j = 0usize;
        for u in 0..half / 2 {
            let i = 2 * u;
            let k = if i < j { j } else { i };
            data.swap(i, k);
            data.swap(i + half + 1, k + half + 1);
            data.swap(i + 1, j + half);
            // `j = rev_{log2n - 1}(u)` carried as in `bit_reverse_quarter`.
            let t = (!u).trailing_zeros();
            j ^= half - (half >> (t + 1));
        }
    }

    /// The stages of the transform after the bit reversal, as [`super::stages_c32`] groups them
    /// on x86: one stage first for an odd `log2 N`, then pairs of stages.
    pub(super) fn stages<const INV: bool>(
        data: &mut [C32],
        tw: &[C32],
        n: usize,
        log2n: u32,
        stride: usize,
    ) -> Result<()> {
        let mut s;
        if log2n % 2 == 1 {
            // The scalar stage, which the compiler vectorizes well (pairs of neighbours).
            stage_c32::<INV>(data, tw, 1, (n >> 1) * stride)?;
            s = 2;
        } else {
            let (step, step2) = ((n >> 1) * stride, (n >> 2) * stride);
            check_twiddles(tw, 1, step)?;
            check_twiddles(tw, 2, step2)?;
            let w0 = tw.first().copied().ok_or_else(tw_error)?;
            let w1 = tw.get(step2).copied().ok_or_else(tw_error)?;
            first_pair::<INV>(data, w0, w1);
            s = 3;
        }
        while s < log2n {
            pair_blocks::<INV>(data, tw, 1 << (s - 1), (n >> s) * stride)?;
            s += 2;
        }
        Ok(())
    }

    #[inline(always)]
    fn load(s: &[C32]) -> Option<Lanes> {
        match s {
            [a, b] => Some([a.re, a.im, b.re, b.im]),
            _ => None,
        }
    }

    #[inline(always)]
    fn store(s: &mut [C32], v: Lanes) {
        let [r0, i0, r1, i1] = v;
        if let [a, b] = s {
            *a = C32::new(r0, i0);
            *b = C32::new(r1, i1);
        }
    }

    /// The twiddle lanes of two groups with the twiddles `w0` and `w1`: `[w.re, w.re]` and
    /// `[-wi, wi]` per sample, `wi` as in [`super::butterfly_c32`].
    ///
    /// The lanes pass through [`core::hint::black_box`]: otherwise the compiler folds the
    /// negations into the butterflies (`x + (-wi) y` into `x - wi y` on every other lane), which
    /// then need a subtraction, an addition and two shuffles to merge them on every vector
    /// instead of one addition. The values are the same either way.
    #[inline(always)]
    fn twiddles<const INV: bool>(w0: C32, w1: C32) -> [Lanes; 2] {
        let wi = |w: C32| if INV { -w.im } else { w.im };
        let (i0, i1) = (wi(w0), wi(w1));
        core::hint::black_box([[w0.re, w0.re, w1.re, w1.re], [-i0, i0, -i1, i1]])
    }

    /// [`super::butterfly_c32`] on the two samples of `a` and `c` with the twiddle lanes `w`.
    #[inline(always)]
    pub(super) fn butterfly_two(a: &mut Lanes, c: &mut Lanes, w: [Lanes; 2]) {
        let [[r0, r1, r2, r3], [i0, i1, i2, i3]] = w;
        let [c0, c1, c2, c3] = *c;
        // `tr = w.re c.re + (-wi) c.im` and `ti = w.re c.im + wi c.re` of each sample.
        let [t0, t1, t2, t3] = [
            r0 * c0 + i0 * c1,
            r1 * c1 + i1 * c0,
            r2 * c2 + i2 * c3,
            r3 * c3 + i3 * c2,
        ];
        let [x0, x1, x2, x3] = *a;
        *a = [x0 + t0, x1 + t1, x2 + t2, x3 + t3];
        *c = [x0 - t0, x1 - t1, x2 - t2, x3 - t3];
    }

    /// The lanes `[a0, a1, b0, b1]` and `[a2, a3, b2, b3]`: from two vectors of two samples
    /// each, the first samples together and the second ones together.
    #[inline(always)]
    fn split(a: Lanes, b: Lanes) -> [Lanes; 2] {
        let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (a, b);
        [[a0, a1, b0, b1], [a2, a3, b2, b3]]
    }

    /// The first two stages (half block length 1, the twiddles `w0` and `w0`, then `w0` and
    /// `w1`) on every group of four samples, as [`super::quad_c32`].
    fn first_pair<const INV: bool>(data: &mut [C32], w0: C32, w1: C32) {
        let first = twiddles::<INV>(w0, w0);
        let second = twiddles::<INV>(w0, w1);
        for quad in data.chunks_exact_mut(4) {
            let (lo, hi) = quad.split_at_mut(2);
            let (Some(p), Some(q)) = (load(lo), load(hi)) else {
                return;
            };
            // Keeps the compiler from vectorizing this loop once more across groups (a scalar
            // load and a shuffle per lane, slower on `skylake`); it emits no instruction.
            core::hint::black_box(());
            // Samples 0 and 2 against 1 and 3, then 0 and 1 against 2 and 3.
            let [mut a, mut c] = split(p, q);
            butterfly_two(&mut a, &mut c, first);
            let [mut p, mut q] = split(a, c);
            butterfly_two(&mut p, &mut q, second);
            store(lo, p);
            store(hi, q);
        }
    }

    /// [`super::stage_pair_c32`] for an even `half >= 2`: the groups `k` and `k + 1` of every
    /// block in one set of lanes, their twiddle lanes prepared once for all blocks. The groups
    /// are independent, so their order does not change a bit. (With the groups in the inner
    /// loop the compiler vectorized that loop once more, across groups, with a scalar load and
    /// a shuffle per lane.)
    fn pair_blocks<const INV: bool>(
        data: &mut [C32],
        tw: &[C32],
        half: usize,
        step: usize,
    ) -> Result<()> {
        let step2 = step / 2;
        check_twiddles(tw, half, step)?;
        check_twiddles(tw, 2 * half, step2)?;
        let at = |i: usize| tw.get(i).copied().ok_or_else(tw_error);
        for k in (0..half).step_by(2) {
            let w = twiddles::<INV>(at(k * step)?, at((k + 1) * step)?);
            let wa = twiddles::<INV>(at(k * step2)?, at((k + 1) * step2)?);
            let wb = twiddles::<INV>(at((k + half) * step2)?, at((k + 1 + half) * step2)?);
            for block in data.chunks_exact_mut(4 * half) {
                let (lo, hi) = block.split_at_mut(2 * half);
                let (q0, q1) = lo.split_at_mut(half);
                let (q2, q3) = hi.split_at_mut(half);
                let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
                    q0.get_mut(k..k + 2),
                    q1.get_mut(k..k + 2),
                    q2.get_mut(k..k + 2),
                    q3.get_mut(k..k + 2),
                ) else {
                    return Err(tw_error());
                };
                let (Some(mut x0), Some(mut x1), Some(mut x2), Some(mut x3)) =
                    (load(s0), load(s1), load(s2), load(s3))
                else {
                    return Err(tw_error());
                };
                butterfly_two(&mut x0, &mut x1, w);
                butterfly_two(&mut x2, &mut x3, w);
                butterfly_two(&mut x0, &mut x2, wa);
                butterfly_two(&mut x1, &mut x3, wb);
                store(s0, x0);
                store(s1, x1);
                store(s2, x2);
                store(s3, x3);
            }
        }
        Ok(())
    }
}

/// One radix-2 stage of `C32` data: `half` is the half block length, `step` the twiddle step.
fn stage_c32<const INV: bool>(
    data: &mut [C32],
    tw: &[C32],
    half: usize,
    step: usize,
) -> Result<()> {
    check_twiddles(tw, half, step)?;
    if half == 1 {
        let w = tw.first().copied().ok_or_else(tw_error)?;
        for pair in data.chunks_exact_mut(2) {
            if let [a, c] = pair {
                butterfly_c32::<INV>(a, c, w);
            }
        }
        return Ok(());
    }
    for block in data.chunks_exact_mut(2 * half) {
        let (lo, hi) = block.split_at_mut(half);
        for ((a, c), w) in lo
            .iter_mut()
            .zip(hi.iter_mut())
            .zip(tw.iter().step_by(step))
        {
            butterfly_c32::<INV>(a, c, *w);
        }
    }
    Ok(())
}

/// Two radix-2 stages of `C32` data in one pass: the stage of half block length `half` and
/// twiddle step `step`, then the stage of `2 * half` and `step / 2`. The four samples `k`,
/// `k + half`, `k + 2 half` and `k + 3 half` of a block of `4 * half` go through the
/// butterflies of both stages while they are in registers, with the operands of two separate
/// stages: the result is the same bit for bit.
fn stage_pair_c32<const INV: bool>(
    data: &mut [C32],
    tw: &[C32],
    half: usize,
    step: usize,
) -> Result<()> {
    let step2 = step / 2;
    check_twiddles(tw, half, step)?;
    check_twiddles(tw, 2 * half, step2)?;
    if half == 1 {
        // The first two stages: the twiddles `tw[0]` and `tw[step2]` serve every block.
        let w0 = tw.first().copied().ok_or_else(tw_error)?;
        let w1 = tw.get(step2).copied().ok_or_else(tw_error)?;
        for quad in data.chunks_exact_mut(4) {
            if let [x0, x1, x2, x3] = quad {
                quad_c32::<INV>([x0, x1, x2, x3], w0, w0, w1);
            }
        }
        return Ok(());
    }
    let tw_hi = tw.get(half * step2..).ok_or_else(tw_error)?;
    for block in data.chunks_exact_mut(4 * half) {
        let (lo, hi) = block.split_at_mut(2 * half);
        let (q0, q1) = lo.split_at_mut(half);
        let (q2, q3) = hi.split_at_mut(half);
        let groups = q0
            .iter_mut()
            .zip(q1.iter_mut())
            .zip(q2.iter_mut().zip(q3.iter_mut()));
        let twiddles = tw
            .iter()
            .step_by(step)
            .zip(tw.iter().step_by(step2).zip(tw_hi.iter().step_by(step2)));
        for (((x0, x1), (x2, x3)), (w, (wa, wb))) in groups.zip(twiddles) {
            quad_c32::<INV>([x0, x1, x2, x3], *w, *wa, *wb);
        }
    }
    Ok(())
}

/// The butterflies of three stages on one group of eight samples: the four of the first stage
/// with `w`, then `(x0, x2)`, `(x4, x6)` with `wa` and `(x1, x3)`, `(x5, x7)` with `wb`, then
/// `(x_m, x_{m+4})` with `wc[m]`. The samples are read once into locals and written once.
#[inline(always)]
fn oct_c32<const INV: bool>(x: [&mut C32; 8], w: C32, wa: C32, wb: C32, wc: [C32; 4]) {
    let [x0, x1, x2, x3, x4, x5, x6, x7] = x;
    let a = oct_values_c32::<INV>([*x0, *x1, *x2, *x3, *x4, *x5, *x6, *x7], w, wa, wb, wc);
    [*x0, *x1, *x2, *x3, *x4, *x5, *x6, *x7] = a;
}

/// [`oct_c32`] on values.
#[inline(always)]
fn oct_values_c32<const INV: bool>(
    x: [C32; 8],
    w: C32,
    wa: C32,
    wb: C32,
    wc: [C32; 4],
) -> [C32; 8] {
    let [
        mut a0,
        mut a1,
        mut a2,
        mut a3,
        mut a4,
        mut a5,
        mut a6,
        mut a7,
    ] = x;
    butterfly_c32::<INV>(&mut a0, &mut a1, w);
    butterfly_c32::<INV>(&mut a2, &mut a3, w);
    butterfly_c32::<INV>(&mut a4, &mut a5, w);
    butterfly_c32::<INV>(&mut a6, &mut a7, w);
    butterfly_c32::<INV>(&mut a0, &mut a2, wa);
    butterfly_c32::<INV>(&mut a1, &mut a3, wb);
    butterfly_c32::<INV>(&mut a4, &mut a6, wa);
    butterfly_c32::<INV>(&mut a5, &mut a7, wb);
    let [c0, c1, c2, c3] = wc;
    butterfly_c32::<INV>(&mut a0, &mut a4, c0);
    butterfly_c32::<INV>(&mut a1, &mut a5, c1);
    butterfly_c32::<INV>(&mut a2, &mut a6, c2);
    butterfly_c32::<INV>(&mut a3, &mut a7, c3);
    [a0, a1, a2, a3, a4, a5, a6, a7]
}

/// Three radix-2 stages of `C32` data in one pass: the stages of half block length `half`,
/// `2 * half` and `4 * half` with the twiddle steps `step`, `step / 2` and `step / 4`. The
/// eight samples `k + m half` (`m < 8`) of a block of `8 * half` go through the butterflies of
/// the three stages while they are in registers, with the operands of three separate stages:
/// the result is the same bit for bit. `step` is a multiple of 4.
fn stage_triple_c32<const INV: bool>(
    data: &mut [C32],
    tw: &[C32],
    half: usize,
    step: usize,
) -> Result<()> {
    let (step2, step4) = (step / 2, step / 4);
    check_twiddles(tw, half, step)?;
    check_twiddles(tw, 2 * half, step2)?;
    check_twiddles(tw, 4 * half, step4)?;
    if half == 1 {
        // The first three stages: the same seven twiddles serve every block.
        let at = |i: usize| tw.get(i).copied().ok_or_else(tw_error);
        let (w0, w1) = (at(0)?, at(step2)?);
        let wc = [w0, at(step4)?, w1, at(3 * step4)?];
        for oct in data.chunks_exact_mut(8) {
            if let [x0, x1, x2, x3, x4, x5, x6, x7] = oct {
                oct_c32::<INV>([x0, x1, x2, x3, x4, x5, x6, x7], w0, w0, w1, wc);
            }
        }
        return Ok(());
    }
    triple_blocks_c32::<INV>(data, tw, half, step4)
}

/// [`stage_triple_c32`] for `half > 1`, where every group has twiddles of its own. A function
/// of its own, so that without optimization its frame and that of the first triple are not
/// added up.
fn triple_blocks_c32<const INV: bool>(
    data: &mut [C32],
    tw: &[C32],
    half: usize,
    step4: usize,
) -> Result<()> {
    let [tw0, tw1, tw2, tw3, twa, twb, tww] =
        triple_windows(tw, half, step4).ok_or_else(tw_error)?;
    for block in data.chunks_exact_mut(8 * half) {
        let [q0, q1, q2, q3, q4, q5, q6, q7] = eighths(block, half);
        let groups = q0
            .iter_mut()
            .zip(q1.iter_mut())
            .zip(q2.iter_mut().zip(q3.iter_mut()))
            .zip(
                q4.iter_mut()
                    .zip(q5.iter_mut())
                    .zip(q6.iter_mut().zip(q7.iter_mut())),
            );
        // The twiddles by a running index `i = k step4` instead of strided iterators, whose
        // state did not fit the general registers of AArch64 next to the eight samples.
        let mut i = 0;
        for (((x0, x1), (x2, x3)), ((x4, x5), (x6, x7))) in groups {
            let (Some(c0), Some(c1), Some(c2), Some(c3)) =
                (tw0.get(i), tw1.get(i), tw2.get(i), tw3.get(i))
            else {
                return Err(tw_error());
            };
            let (Some(w), Some(wa), Some(wb)) = (tww.get(4 * i), twa.get(2 * i), twb.get(2 * i))
            else {
                return Err(tw_error());
            };
            let wc = [*c0, *c1, *c2, *c3];
            oct_c32::<INV>([x0, x1, x2, x3, x4, x5, x6, x7], *w, *wa, *wb, wc);
            i += step4;
        }
    }
    Ok(())
}

/// The twiddle windows of [`triple_blocks_c32`]: `tw[(k + m half) step4]` for `m < 4` and
/// `k < half` lie in four windows of `len1` entries from `m half step4`; `tw[2 k step4]` and
/// `tw[(2 k + 2 half) step4]` (the second twiddle of the middle stage) in two of `len2` from 0
/// and `2 half step4`, and `tw[4 k step4]` in one of `len4`. Windows of one length share one
/// bounds check in the loop.
#[inline]
fn triple_windows(tw: &[C32], half: usize, step4: usize) -> Option<[&[C32]; 7]> {
    let len1 = (half - 1) * step4 + 1;
    let (len2, len4) = (2 * len1 - 1, 4 * len1 - 3);
    let window = |from: usize, len: usize| tw.get(from..from + len);
    let m = half * step4;
    Some([
        window(0, len1)?,
        window(m, len1)?,
        window(2 * m, len1)?,
        window(3 * m, len1)?,
        window(0, len2)?,
        window(2 * m, len2)?,
        window(0, len4)?,
    ])
}

/// The eight parts of `half` samples of a block of `8 * half`.
#[inline]
fn eighths(block: &mut [C32], half: usize) -> [&mut [C32]; 8] {
    let (lo, hi) = block.split_at_mut(4 * half);
    let (l0, l1) = lo.split_at_mut(2 * half);
    let (h0, h1) = hi.split_at_mut(2 * half);
    let (q0, q1) = l0.split_at_mut(half);
    let (q2, q3) = l1.split_at_mut(half);
    let (q4, q5) = h0.split_at_mut(half);
    let (q6, q7) = h1.split_at_mut(half);
    [q0, q1, q2, q3, q4, q5, q6, q7]
}

/// Whether the `C32` stages run in triples (eight samples in registers) instead of pairs: not
/// on x86, whose 16 vector registers do not hold the eight samples and seven twiddles (at
/// `avx2` the triples were slower than the pairs for 1024 and 4096 points).
const TRIPLE_STAGES: bool = !cfg!(any(target_arch = "x86", target_arch = "x86_64"));

/// The stages of the `C32` transform after the bit reversal, grouped as [`TRIPLE_STAGES`] says
/// (see [`stages_c32_by`]).
#[inline(always)]
fn stages_c32<const INV: bool>(
    data: &mut [C32],
    tw: &[C32],
    n: usize,
    log2n: u32,
    stride: usize,
) -> Result<()> {
    stages_c32_by::<INV, TRIPLE_STAGES>(data, tw, n, log2n, stride)
}

/// The stages of the `C32` transform after the bit reversal. With `TRIPLES`: a pair of stages
/// first if `log2 N mod 3 = 2`, then triples, and a last single stage if `log2 N mod 3 = 1`
/// (cheaper than a single stage first followed by a triple of half block length 2, whose
/// blocks of 16 samples hold two groups of eight). Without: one radix-2 stage first if
/// `log2 N` is odd, then pairs of stages. Every grouping gives the same bits.
fn stages_c32_by<const INV: bool, const TRIPLES: bool>(
    data: &mut [C32],
    tw: &[C32],
    n: usize,
    log2n: u32,
    stride: usize,
) -> Result<()> {
    let mut s = 1;
    if TRIPLES {
        if log2n % 3 == 2 {
            stage_pair_c32::<INV>(data, tw, 1, (n >> 1) * stride)?;
            s = 3;
        }
        while s + 2 <= log2n {
            stage_triple_c32::<INV>(data, tw, 1 << (s - 1), (n >> s) * stride)?;
            s += 3;
        }
        if s == log2n {
            stage_c32::<INV>(data, tw, 1 << (s - 1), (n >> s) * stride)?;
        }
        return Ok(());
    }
    if log2n % 2 == 1 {
        stage_c32::<INV>(data, tw, 1, (n >> 1) * stride)?;
        s = 2;
    }
    while s < log2n {
        stage_pair_c32::<INV>(data, tw, 1 << (s - 1), (n >> s) * stride)?;
        s += 2;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// CQ15

/// Saturates the rounded value `r` to `Q15` (`sat16`); counts a clamp if `COUNT`.
#[inline(always)]
fn saturate_q15<const COUNT: bool>(r: i32, clamped: &mut usize) -> Q15 {
    // `sat16` as a clamp, which compiles without branches.
    let s = r.clamp(-32768, 32767);
    if COUNT {
        *clamped += usize::from(s != r);
    }
    Q15(s as i16)
}

/// Rounds `v` by `SHIFT` bits and saturates it to `Q15`; counts a clamp if `COUNT`.
///
/// The same value as `sat16(round_shift(v, SHIFT))` of `crate::num`: `v` is far from the range
/// of `i32` (a butterfly sum below `2^17` in magnitude), so the saturating addition of
/// `round_shift` is a plain one and the rounding is `(v + 2^(SHIFT - 1)) >> SHIFT`.
#[cfg(any(test, not(target_pointer_width = "64")))]
#[inline(always)]
fn store_q15<const SHIFT: u32, const COUNT: bool>(v: i32, clamped: &mut usize) -> Q15 {
    let r = if SHIFT == 0 {
        v
    } else {
        (v + (1 << (SHIFT - 1))) >> SHIFT
    };
    saturate_q15::<COUNT>(r, clamped)
}

/// The twiddle products of a `CQ15` butterfly, `w c` (`conj(w)` for the inverse) before the
/// rounding: below `2^31 + 1` in magnitude (`|w| = |c| = 2^15`), so they need 64 bits.
#[inline(always)]
fn products_q15<const INV: bool>(c: CQ15, w: CQ15) -> (i64, i64) {
    let (wr, wi) = (i64::from(w.re.0), i64::from(w.im.0));
    let wi = if INV { -wi } else { wi };
    let (cr, ci) = (i64::from(c.re.0), i64::from(c.im.0));
    (wr * cr - wi * ci, wr * ci + wi * cr)
}

/// The radix-2 butterfly of `CQ15` with the output shift `SHIFT`: the twiddle product `w c`
/// (`conj(w)` for the inverse) rounded to Q15 without saturation, then `a +- w c` shifted with
/// rounding and saturated once.
///
/// On 64-bit targets this is [`butterfly_q15_wide`], on the others (the embedded targets)
/// [`butterfly_q15_narrow`]; both give the same values.
#[inline(always)]
fn butterfly_q15<const INV: bool, const SHIFT: u32, const COUNT: bool>(
    a: &mut CQ15,
    c: &mut CQ15,
    w: CQ15,
    clamped: &mut usize,
) {
    #[cfg(target_pointer_width = "64")]
    butterfly_q15_wide::<INV, SHIFT, COUNT>(a, c, w, clamped);
    #[cfg(not(target_pointer_width = "64"))]
    butterfly_q15_narrow::<INV, SHIFT, COUNT>(a, c, w, clamped);
}

/// [`butterfly_q15`] with 32-bit sums: the rounded product `t = (p + 2^14) >> 15` is at most
/// `2^16` in magnitude, so `a +- t` and its rounding shift are `i32`.
#[cfg(any(test, not(target_pointer_width = "64")))]
#[inline(always)]
fn butterfly_q15_narrow<const INV: bool, const SHIFT: u32, const COUNT: bool>(
    a: &mut CQ15,
    c: &mut CQ15,
    w: CQ15,
    clamped: &mut usize,
) {
    let (pr, pi) = products_q15::<INV>(*c, w);
    let tr = ((pr + (1 << 14)) >> 15) as i32;
    let ti = ((pi + (1 << 14)) >> 15) as i32;
    let (ar, ai) = (i32::from(a.re.0), i32::from(a.im.0));
    *a = CQ15 {
        re: store_q15::<SHIFT, COUNT>(ar + tr, clamped),
        im: store_q15::<SHIFT, COUNT>(ai + ti, clamped),
    };
    *c = CQ15 {
        re: store_q15::<SHIFT, COUNT>(ar - tr, clamped),
        im: store_q15::<SHIFT, COUNT>(ai - ti, clamped),
    };
}

/// [`butterfly_q15`] with one 64-bit rounding shift per output in place of two.
///
/// With `h = 2^(SHIFT - 1)` (0 for `SHIFT = 0`), `S = 15 + SHIFT` and `b = (a + h) 2^15 + 2^14`:
/// `a + t + h = floor((b + p) / 2^15)` because `(a + h) 2^15` is a multiple of `2^15`, and
/// `a - t + h = floor((b - 1 - p) / 2^15)` because `-floor(x / 2^15) = floor((2^15 - 1 - x) /
/// 2^15)`. A further `floor(/ 2^SHIFT)` of a floor is the floor of the quotient, so the outputs
/// before the saturation are `(b + p) >> S` and `(b - 1 - p) >> S`: the values of
/// [`butterfly_q15_narrow`].
#[cfg(any(test, target_pointer_width = "64"))]
#[inline(always)]
fn butterfly_q15_wide<const INV: bool, const SHIFT: u32, const COUNT: bool>(
    a: &mut CQ15,
    c: &mut CQ15,
    w: CQ15,
    clamped: &mut usize,
) {
    let (pr, pi) = products_q15::<INV>(*c, w);
    let h: i64 = if SHIFT == 0 { 0 } else { 1 << (SHIFT - 1) };
    let base = |x: Q15| ((i64::from(x.0) + h) << 15) + (1 << 14);
    let (br, bi) = (base(a.re), base(a.im));
    // Below `2^17` in magnitude after the shift, so the casts are exact.
    let out = |v: i64| (v >> (15 + SHIFT)) as i32;
    *a = CQ15 {
        re: saturate_q15::<COUNT>(out(br + pr), clamped),
        im: saturate_q15::<COUNT>(out(bi + pi), clamped),
    };
    *c = CQ15 {
        re: saturate_q15::<COUNT>(out(br - 1 - pr), clamped),
        im: saturate_q15::<COUNT>(out(bi - 1 - pi), clamped),
    };
}

/// The butterflies of two stages of fixed scaling on one group of four samples, as
/// [`quad_c32`].
#[inline(always)]
fn quad_q15<const INV: bool, const COUNT: bool>(
    x: [&mut CQ15; 4],
    w: CQ15,
    wa: CQ15,
    wb: CQ15,
    clamped: &mut usize,
) {
    let [x0, x1, x2, x3] = x;
    let (mut a0, mut a1, mut a2, mut a3) = (*x0, *x1, *x2, *x3);
    butterfly_q15::<INV, 1, COUNT>(&mut a0, &mut a1, w, clamped);
    butterfly_q15::<INV, 1, COUNT>(&mut a2, &mut a3, w, clamped);
    butterfly_q15::<INV, 1, COUNT>(&mut a0, &mut a2, wa, clamped);
    butterfly_q15::<INV, 1, COUNT>(&mut a1, &mut a3, wb, clamped);
    (*x0, *x1, *x2, *x3) = (a0, a1, a2, a3);
}

/// One radix-2 stage of `CQ15` data with the output shift `shift` (1 for fixed scaling, 0 to 2
/// for block floating point), with the butterfly of [`butterfly_q15`]. Returns the number of
/// clamped components (if `COUNT`).
fn stage_q15<const INV: bool, const COUNT: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    half: usize,
    step: usize,
    shift: u32,
) -> Result<usize> {
    // One copy per shift, so that the rounding shifts are constants.
    match shift {
        0 => stage_q15_by::<INV, 0, COUNT>(data, tw, half, step),
        1 => stage_q15_by::<INV, 1, COUNT>(data, tw, half, step),
        2 => stage_q15_by::<INV, 2, COUNT>(data, tw, half, step),
        _ => Err(Error::Internal("block-floating-point shift")),
    }
}

/// [`stage_q15`] with the output shift `SHIFT`.
fn stage_q15_by<const INV: bool, const SHIFT: u32, const COUNT: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    half: usize,
    step: usize,
) -> Result<usize> {
    check_twiddles(tw, half, step)?;
    let mut clamped = 0usize;
    if half == 1 {
        let w = tw.first().copied().ok_or_else(tw_error)?;
        for pair in data.chunks_exact_mut(2) {
            if let [a, c] = pair {
                butterfly_q15::<INV, SHIFT, COUNT>(a, c, w, &mut clamped);
            }
        }
        return Ok(clamped);
    }
    for block in data.chunks_exact_mut(2 * half) {
        let (lo, hi) = block.split_at_mut(half);
        for ((a, c), w) in lo
            .iter_mut()
            .zip(hi.iter_mut())
            .zip(tw.iter().step_by(step))
        {
            butterfly_q15::<INV, SHIFT, COUNT>(a, c, *w, &mut clamped);
        }
    }
    Ok(clamped)
}

/// The first two radix-2 stages of `CQ15` data with fixed scaling (shift 1 each) in one pass
/// over groups of four samples, as [`stage_pair_c32`] with `half = 1`: their twiddles `tw[0]`
/// and `tw[step2]` serve every group, and the butterflies have the operands of two calls of
/// [`stage_q15`], so the result is the same bit for bit. `step2` is the twiddle step of the
/// second stage. Returns the number of clamped components (if `COUNT`).
///
/// The later stages run one by one: a group of four clamped `CQ15` butterflies with three
/// twiddles does not fit the general registers of x86-64 (the paired loop spilled and was
/// slower than two passes on `znver3` and at `sse2`). Without the clamps it does, see
/// [`stages_q15_fast`].
fn first_stages_q15<const INV: bool, const COUNT: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    step2: usize,
) -> Result<usize> {
    check_twiddles(tw, 2, step2)?;
    let w0 = tw.first().copied().ok_or_else(tw_error)?;
    let w1 = tw.get(step2).copied().ok_or_else(tw_error)?;
    let mut clamped = 0usize;
    for quad in data.chunks_exact_mut(4) {
        if let [x0, x1, x2, x3] = quad {
            quad_q15::<INV, COUNT>([x0, x1, x2, x3], w0, w0, w1, &mut clamped);
        }
    }
    Ok(clamped)
}

/// Largest `|x|^2` (in Q15 units squared) of the input of a transform with fixed scaling for
/// which no butterfly of any stage can saturate, given twiddles with `|w|^2 <= TW_MAX_SQ`.
///
/// Every component rounding adds at most 1/2, so at most `sqrt(2) / 2` to the modulus. With
/// `|w| <= 2^15 + 1` and every input sample of a stage below `R` in modulus, `|w c| / 2^15`
/// is below `R (1 + 2^-15)`, the rounded product `t` below `R (1 + 2^-15) + 0.71` and the
/// outputs, `(a +- t) / 2` rounded, below `R (1 + 2^-16) + 1.07`: over at most 16 stages the
/// bound grows from 32 700 to less than 32 726. A component of `a +- t` is then below
/// `2 * 32 726 + 2 < 65 533` in magnitude, and its rounding shift `(v + 1) >> 1` lies in
/// `-32 768 ..= 32 767`: the clamp never acts. The products and sums of
/// [`butterfly_q15_fast`] fit `i32` as well: `2 b` is below `2 (32 726 * 2^15 + 3 * 2^14)`
/// and `b + p` below `32 726 * (2^15 + 2^15 + 1) + 3 * 2^14`, both below `2^31`.
const FIXED_FAST_MAX_SQ: u32 = 32_700 * 32_700;
/// Largest `|w|^2` of a twiddle for the bound of [`FIXED_FAST_MAX_SQ`]: `(2^15 + 1)^2`. The
/// twiddles of `new` reach `32 768.7^2` (cosine and sine both rounded up).
const TW_MAX_SQ: u32 = 32_769 * 32_769;

/// `|x|^2` in Q15 units squared; at most `2^31`, so it fits `u32`.
#[inline(always)]
fn norm_sq_q15(x: CQ15) -> u32 {
    let (r, i) = (i32::from(x.re.0), i32::from(x.im.0));
    (r * r) as u32 + (i * i) as u32
}

/// Whether the transform with fixed scaling of `data` cannot saturate (see
/// [`FIXED_FAST_MAX_SQ`]): every sample at most 32 700 in modulus and every twiddle of the
/// plan at most `2^15 + 1`. Then [`butterfly_q15_fast`] gives the values of
/// [`butterfly_q15`] with shift 1.
fn fixed_cannot_saturate(data: &[CQ15], tw: &[CQ15], n: usize, stride: usize) -> bool {
    max_norm_sq(data) <= FIXED_FAST_MAX_SQ && twiddles_bounded(tw, n, stride)
}

/// A `CQ15` sample in `i32` components, between the butterflies of a pass.
type Wide = (i32, i32);

#[inline(always)]
fn widen(x: CQ15) -> Wide {
    (i32::from(x.re.0), i32::from(x.im.0))
}

/// Stores a value of the fast path, which is in the range of `Q15` (see
/// [`FIXED_FAST_MAX_SQ`]).
#[inline(always)]
fn narrow(x: Wide) -> CQ15 {
    CQ15 {
        re: Q15(x.0 as i16),
        im: Q15(x.1 as i16),
    }
}

/// [`butterfly_q15`] with shift 1 for operands that cannot saturate (see
/// [`fixed_cannot_saturate`]): the formula of [`butterfly_q15_wide`] in `i32` without the
/// clamp. `w` is `(wr, wi)` with `wi` already negated for the inverse.
#[inline(always)]
fn butterfly_q15_fast(a: Wide, c: Wide, w: Wide) -> (Wide, Wide) {
    // `b = ((a + 1) << 15) + 2^14`; the sum `b + p` and the difference `b - 1 - p`, the latter
    // as `2 b - 1 - (b + p)`, so that the products accumulate onto `b` (multiply-add).
    let br = (a.0 << 15) + (3 << 14);
    let bi = (a.1 << 15) + (3 << 14);
    let sr = br + w.0 * c.0 - w.1 * c.1;
    let si = bi + w.0 * c.1 + w.1 * c.0;
    (
        (sr >> 16, si >> 16),
        ((2 * br - 1 - sr) >> 16, (2 * bi - 1 - si) >> 16),
    )
}

/// A twiddle of the fast path, conjugated for the inverse.
#[inline(always)]
fn twiddle_fast<const INV: bool>(w: CQ15) -> Wide {
    let (wr, wi) = widen(w);
    (wr, if INV { -wi } else { wi })
}

/// [`stage_q15_by`] with shift 1 and [`butterfly_q15_fast`].
fn stage_q15_fast<const INV: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    half: usize,
    step: usize,
) -> Result<()> {
    check_twiddles(tw, half, step)?;
    for block in data.chunks_exact_mut(2 * half) {
        let (lo, hi) = block.split_at_mut(half);
        for ((a, c), w) in lo
            .iter_mut()
            .zip(hi.iter_mut())
            .zip(tw.iter().step_by(step))
        {
            let (x, y) = butterfly_q15_fast(widen(*a), widen(*c), twiddle_fast::<INV>(*w));
            (*a, *c) = (narrow(x), narrow(y));
        }
    }
    Ok(())
}

/// The butterflies of two stages on one group of four samples (as [`quad_q15`]) with
/// [`butterfly_q15_fast`]; the values between the stages stay in `i32`.
#[inline(always)]
fn quad_q15_fast(x: [&mut CQ15; 4], w: Wide, wa: Wide, wb: Wide) {
    let [x0, x1, x2, x3] = x;
    let (a0, a1) = butterfly_q15_fast(widen(*x0), widen(*x1), w);
    let (a2, a3) = butterfly_q15_fast(widen(*x2), widen(*x3), w);
    let (b0, b2) = butterfly_q15_fast(a0, a2, wa);
    let (b1, b3) = butterfly_q15_fast(a1, a3, wb);
    (*x0, *x1, *x2, *x3) = (narrow(b0), narrow(b1), narrow(b2), narrow(b3));
}

/// Two stages of fixed scaling in one pass with [`butterfly_q15_fast`], as [`stage_pair_c32`].
fn stage_pair_q15_fast<const INV: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    half: usize,
    step: usize,
) -> Result<()> {
    let step2 = step / 2;
    check_twiddles(tw, half, step)?;
    check_twiddles(tw, 2 * half, step2)?;
    if half == 1 {
        let w0 = twiddle_fast::<INV>(tw.first().copied().ok_or_else(tw_error)?);
        let w1 = twiddle_fast::<INV>(tw.get(step2).copied().ok_or_else(tw_error)?);
        for quad in data.chunks_exact_mut(4) {
            if let [x0, x1, x2, x3] = quad {
                quad_q15_fast([x0, x1, x2, x3], w0, w0, w1);
            }
        }
        return Ok(());
    }
    let tw_hi = tw.get(half * step2..).ok_or_else(tw_error)?;
    if 4 * half * half < data.len() {
        pair_q15_fast_by_twiddle::<INV>(data, tw, tw_hi, half, step);
    } else {
        pair_q15_fast_by_block::<INV>(data, tw, tw_hi, half, step);
    }
    Ok(())
}

/// [`stage_pair_q15_fast`] with fewer twiddles than blocks: the three twiddles of a group stay
/// in registers while the group runs through every block. `tw_hi` is `tw[half * step / 2..]`.
fn pair_q15_fast_by_twiddle<const INV: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    tw_hi: &[CQ15],
    half: usize,
    step: usize,
) {
    let step2 = step / 2;
    let twiddles = tw
        .iter()
        .step_by(step)
        .zip(tw.iter().step_by(step2).zip(tw_hi.iter().step_by(step2)))
        .take(half);
    for (k, (w, (wa, wb))) in twiddles.enumerate() {
        let (w, wa, wb) = (
            twiddle_fast::<INV>(*w),
            twiddle_fast::<INV>(*wa),
            twiddle_fast::<INV>(*wb),
        );
        for block in data.chunks_exact_mut(4 * half) {
            let (lo, hi) = block.split_at_mut(2 * half);
            let (q0, q1) = lo.split_at_mut(half);
            let (q2, q3) = hi.split_at_mut(half);
            if let (Some(x0), Some(x1), Some(x2), Some(x3)) =
                (q0.get_mut(k), q1.get_mut(k), q2.get_mut(k), q3.get_mut(k))
            {
                quad_q15_fast([x0, x1, x2, x3], w, wa, wb);
            }
        }
    }
}

/// [`stage_pair_q15_fast`] block by block, the groups of a block with their twiddles in turn.
fn pair_q15_fast_by_block<const INV: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    tw_hi: &[CQ15],
    half: usize,
    step: usize,
) {
    let step2 = step / 2;
    for block in data.chunks_exact_mut(4 * half) {
        let (lo, hi) = block.split_at_mut(2 * half);
        let (q0, q1) = lo.split_at_mut(half);
        let (q2, q3) = hi.split_at_mut(half);
        let groups = q0
            .iter_mut()
            .zip(q1.iter_mut())
            .zip(q2.iter_mut().zip(q3.iter_mut()));
        let twiddles = tw
            .iter()
            .step_by(step)
            .zip(tw.iter().step_by(step2).zip(tw_hi.iter().step_by(step2)));
        for (((x0, x1), (x2, x3)), (w, (wa, wb))) in groups.zip(twiddles) {
            quad_q15_fast(
                [x0, x1, x2, x3],
                twiddle_fast::<INV>(*w),
                twiddle_fast::<INV>(*wa),
                twiddle_fast::<INV>(*wb),
            );
        }
    }
}

/// The stages of fixed scaling for data that cannot saturate (see [`fixed_cannot_saturate`]):
/// every pair of stages in one pass, after a single first stage for odd `log2 N`. Without the
/// clamps a group of four samples and its three twiddles fit the registers of x86-64 as well.
fn stages_q15_fast<const INV: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    n: usize,
    log2n: u32,
    stride: usize,
) -> Result<()> {
    let mut s = 1;
    if log2n % 2 == 1 {
        stage_q15_fast::<INV>(data, tw, 1, (n >> 1) * stride)?;
        s = 2;
    }
    while s < log2n {
        stage_pair_q15_fast::<INV>(data, tw, 1 << (s - 1), (n >> s) * stride)?;
        s += 2;
    }
    Ok(())
}

/// The block-floating-point shift of the next stage from the largest component magnitude.
fn bfp_shift_of(m: i32) -> u32 {
    if m > BFP_SHIFT2_ABOVE {
        2
    } else {
        u32::from(m > BFP_SHIFT1_ABOVE)
    }
}

/// The block-floating-point shift of the next stage from the largest component magnitude of
/// `data`. The magnitude is `max(largest component, -smallest component)`: two running
/// extremes of the plain `i16` values, which a compiler can vectorize.
fn bfp_shift(data: &[CQ15]) -> u32 {
    let (hi, lo) = data.iter().fold((0i16, 0i16), |(hi, lo), x| {
        (hi.max(x.re.0).max(x.im.0), lo.min(x.re.0).min(x.im.0))
    });
    bfp_shift_of(i32::from(hi).max(-i32::from(lo)))
}

// ---------------------------------------------------------------------------------------------
// CQ15 block floating point in radix-4 stages (D3200)

/// The guard bits of the radix-4 stages of block floating point: the twiddle products are kept
/// at the scale `2^-(15 + BFP_GUARD)` of full scale (truncated by `15 - BFP_GUARD` bits), so
/// that the four terms of an output sum exactly in `i32` and the output rounds once.
///
/// The bound: with `|w| <= 2^15 + 1` and every input below `M <= 2^15 sqrt 2` in modulus, a
/// product part is below `(2^15 + 1) M < 1.52 * 10^9 < 2^31` before its shift, and an output
/// sum below `4 M (1 + 2^-15) 2^12 + 2^14 < 7.6 * 10^8`.
const BFP_GUARD: u32 = 12;

/// Whether every twiddle of the plan (at its stride) has `|w|^2 <= TW_MAX_SQ`, the bound of
/// [`BFP_GUARD`] and of [`FIXED_FAST_MAX_SQ`]; the twiddles of `new` meet it.
fn twiddles_bounded(tw: &[CQ15], n: usize, stride: usize) -> bool {
    tw.iter()
        .step_by(stride)
        .take(n / 2)
        .fold(0u32, |m, w| m.max(norm_sq_q15(*w)))
        <= TW_MAX_SQ
}

/// The largest `|x|^2` of `data`.
fn max_norm_sq(data: &[CQ15]) -> u32 {
    data.iter().fold(0u32, |m, x| m.max(norm_sq_q15(*x)))
}

/// The block-floating-point shift of a radix-`radix` stage (4 or 2) whose input has the largest
/// squared magnitude `norm`: the smallest `s` (at most `max`) for which no output can leave the
/// range of `Q15`. An output is below `radix M (1 + 2^-15) / 2^s + 0.501` in modulus (`M^2 =
/// norm`, the twiddle bound, the truncated products and the rounding), which is at most 32767
/// when `radix^2 norm (1 + 2^-13) <= (32766 * 2^s)^2`. So no output saturates, for any input
/// (a corner of magnitude `sqrt 2` included: `s = max` always fits).
fn bfp_shift_radix(norm: u32, radix: u64, max: u32) -> u32 {
    let need = radix * radix * u64::from(norm);
    let need = need + (need >> 13);
    let mut s = 0;
    while s < max && need > (32_766u64 << s).pow(2) {
        s += 1;
    }
    s
}

/// The twiddle product `w x` at the scale of [`BFP_GUARD`] (`w` conjugated already for the
/// inverse): each part exact in `i32`, then shifted down by `15 - BFP_GUARD` bits (a floor).
#[inline(always)]
fn product_guard(x: Wide, w: Wide) -> Wide {
    (
        (w.0 * x.0 - w.1 * x.1) >> (15 - BFP_GUARD),
        (w.0 * x.1 + w.1 * x.0) >> (15 - BFP_GUARD),
    )
}

/// The input `x0` of a butterfly at the scale of [`BFP_GUARD`] with the rounding constant of
/// the output shift `SH` (it enters every output once with a plus sign).
#[inline(always)]
fn base_guard<const SH: u32>(x: CQ15) -> Wide {
    let (r, i) = widen(x);
    (
        (r << BFP_GUARD) + (1 << (SH - 1)),
        (i << BFP_GUARD) + (1 << (SH - 1)),
    )
}

/// An input without a twiddle at the scale of [`BFP_GUARD`].
#[inline(always)]
fn plain_guard(x: CQ15) -> Wide {
    let (r, i) = widen(x);
    (r << BFP_GUARD, i << BFP_GUARD)
}

/// The radix-4 butterfly of decimation in time on `x0` (from [`base_guard`]) and the products
/// `b2 = w^2k x1`, `b1 = w^k x2`, `b3 = w^3k x3` (the inputs are in bit-reversed order):
/// `p = x0 + b2`, `q = x0 - b2`, `r = b1 + b3`, `d = b1 - b3`, outputs `p + r`, `q -+ j d`,
/// `p - r`, `q +- j d` (upper signs forward), each shifted down by `SH` bits. These are two
/// radix-2 stages (`w^2k` in the first, `w^k` and `-+j w^k` in the second) in exact arithmetic.
#[inline(always)]
fn radix4_guard<const INV: bool, const SH: u32>(
    x0: Wide,
    b2: Wide,
    b1: Wide,
    b3: Wide,
) -> [CQ15; 4] {
    let (pr, pi) = (x0.0 + b2.0, x0.1 + b2.1);
    let (qr, qi) = (x0.0 - b2.0, x0.1 - b2.1);
    let (rr, ri) = (b1.0 + b3.0, b1.1 + b3.1);
    let (dr, di) = (b1.0 - b3.0, b1.1 - b3.1);
    // `q - j d = (qr + di, qi - dr)`, `q + j d = (qr - di, qi + dr)`.
    let (minus, plus) = ((qr + di, qi - dr), (qr - di, qi + dr));
    let (y1, y3) = if INV { (plus, minus) } else { (minus, plus) };
    let out = |v: Wide| narrow((v.0 >> SH, v.1 >> SH));
    [
        out((pr + rr, pi + ri)),
        out(y1),
        out((pr - rr, pi - ri)),
        out(y3),
    ]
}

/// The twiddles `w^k`, `w^2k` and `w^3k` of the position `k` of a radix-4 stage with the step
/// `step` (conjugated for the inverse). `w^3k` beyond the table (an index from `half_table`,
/// the `N / 2` entries of the plan at its stride) is `-w^(3k - N/2)`.
#[inline(always)]
fn twiddles4<const INV: bool>(
    tw: &[CQ15],
    k: usize,
    step: usize,
    half_table: usize,
) -> Option<[Wide; 3]> {
    let w1 = twiddle_fast::<INV>(*tw.get(k * step)?);
    let w2 = twiddle_fast::<INV>(*tw.get(2 * k * step)?);
    let i3 = 3 * k * step;
    let w3 = if i3 < half_table {
        twiddle_fast::<INV>(*tw.get(i3)?)
    } else {
        let w = twiddle_fast::<INV>(*tw.get(i3 - half_table)?);
        (-w.0, -w.1)
    };
    Some([w1, w2, w3])
}

/// The largest `|y|^2` of the four outputs of a group, as a tree (the running maximum of a stage
/// then waits for one comparison per group, not four).
#[inline(always)]
fn max_norm4(y: &[CQ15; 4]) -> u32 {
    let [a, b, c, d] = y.map(norm_sq_q15);
    a.max(b).max(c.max(d))
}

/// One group of a radix-4 stage: the four samples, their twiddles, the outputs in place;
/// returns the largest `|y|^2` of the outputs if `TRACK` (else 0).
#[inline(always)]
fn group4<const INV: bool, const SH: u32, const TRACK: bool>(
    x: [&mut CQ15; 4],
    w: &[Wide; 3],
) -> u32 {
    let [x0, x1, x2, x3] = x;
    let [w1, w2, w3] = *w;
    let b2 = product_guard(widen(*x1), w2);
    let b1 = product_guard(widen(*x2), w1);
    let b3 = product_guard(widen(*x3), w3);
    let y = radix4_guard::<INV, SH>(base_guard::<SH>(*x0), b2, b1, b3);
    (*x0, *x1, *x2, *x3) = (y[0], y[1], y[2], y[3]);
    if TRACK { max_norm4(&y) } else { 0 }
}

/// One radix-4 stage of block floating point with the quarter `h` (blocks of `4 h` samples)
/// and the output shift `SH - BFP_GUARD`; returns the largest `|y|^2` of the output if `TRACK`.
/// The first stage (`h = 1`) has no twiddles; with more blocks than positions the twiddles of
/// a position stay in registers while it runs through every block.
fn stage4_bfp<const INV: bool, const SH: u32, const TRACK: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    h: usize,
    step: usize,
    half_table: usize,
) -> Result<u32> {
    let mut norm = 0u32;
    if h == 1 {
        for quad in data.chunks_exact_mut(4) {
            if let [x0, x1, x2, x3] = quad {
                let y = radix4_guard::<INV, SH>(
                    base_guard::<SH>(*x0),
                    plain_guard(*x1),
                    plain_guard(*x2),
                    plain_guard(*x3),
                );
                (*x0, *x1, *x2, *x3) = (y[0], y[1], y[2], y[3]);
                if TRACK {
                    norm = norm.max(max_norm4(&y));
                }
            }
        }
        return Ok(norm);
    }
    if data.len() / (4 * h) > h {
        for k in 0..h {
            let w = twiddles4::<INV>(tw, k, step, half_table).ok_or_else(tw_error)?;
            for block in data.chunks_exact_mut(4 * h) {
                let (lo, hi) = block.split_at_mut(2 * h);
                let (q0, q1) = lo.split_at_mut(h);
                let (q2, q3) = hi.split_at_mut(h);
                if let (Some(x0), Some(x1), Some(x2), Some(x3)) =
                    (q0.get_mut(k), q1.get_mut(k), q2.get_mut(k), q3.get_mut(k))
                {
                    norm = norm.max(group4::<INV, SH, TRACK>([x0, x1, x2, x3], &w));
                }
            }
        }
        return Ok(norm);
    }
    for block in data.chunks_exact_mut(4 * h) {
        let (lo, hi) = block.split_at_mut(2 * h);
        let (q0, q1) = lo.split_at_mut(h);
        let (q2, q3) = hi.split_at_mut(h);
        let groups = q0
            .iter_mut()
            .zip(q1.iter_mut())
            .zip(q2.iter_mut().zip(q3.iter_mut()));
        for (k, ((x0, x1), (x2, x3))) in groups.enumerate() {
            let w = twiddles4::<INV>(tw, k, step, half_table).ok_or_else(tw_error)?;
            norm = norm.max(group4::<INV, SH, TRACK>([x0, x1, x2, x3], &w));
        }
    }
    Ok(norm)
}

/// [`stage4_bfp`] with the shift `shift` (0 to 3) and tracking chosen at run time.
fn stage4_bfp_by<const INV: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    h: usize,
    step: usize,
    half_table: usize,
    shift: u32,
    track: bool,
) -> Result<u32> {
    const G: u32 = BFP_GUARD;
    match (shift, track) {
        (0, true) => stage4_bfp::<INV, G, true>(data, tw, h, step, half_table),
        (1, true) => stage4_bfp::<INV, { G + 1 }, true>(data, tw, h, step, half_table),
        (2, true) => stage4_bfp::<INV, { G + 2 }, true>(data, tw, h, step, half_table),
        (3, true) => stage4_bfp::<INV, { G + 3 }, true>(data, tw, h, step, half_table),
        (0, false) => stage4_bfp::<INV, G, false>(data, tw, h, step, half_table),
        (1, false) => stage4_bfp::<INV, { G + 1 }, false>(data, tw, h, step, half_table),
        (2, false) => stage4_bfp::<INV, { G + 2 }, false>(data, tw, h, step, half_table),
        (3, false) => stage4_bfp::<INV, { G + 3 }, false>(data, tw, h, step, half_table),
        _ => Err(Error::Internal("block-floating-point shift")),
    }
}

/// The last stage of an odd `log2 N` (radix 2, `h = N / 2`) of block floating point with the
/// output shift `shift` (0 to 2): `(a 2^G + w c / 2^(15 - G) +- ...) >> (G + shift)`, rounded
/// once, with the arithmetic of [`radix4_guard`].
fn stage2_bfp<const INV: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    step: usize,
    shift: u32,
) -> Result<()> {
    let h = data.len() / 2;
    check_twiddles(tw, h, step)?;
    let sh = BFP_GUARD + shift;
    let round = 1i32 << (sh - 1);
    let (lo, hi) = data.split_at_mut(h);
    for ((a, c), w) in lo
        .iter_mut()
        .zip(hi.iter_mut())
        .zip(tw.iter().step_by(step))
    {
        let t = product_guard(widen(*c), twiddle_fast::<INV>(*w));
        let b = plain_guard(*a);
        let (br, bi) = (b.0 + round, b.1 + round);
        *a = narrow(((br + t.0) >> sh, (bi + t.1) >> sh));
        *c = narrow(((br - t.0) >> sh, (bi - t.1) >> sh));
    }
    Ok(())
}

/// The stages of block floating point for a plan whose twiddles are within [`TW_MAX_SQ`]:
/// radix-4 stages (the first without twiddles) and, for an odd `log2 N`, one radix-2 stage at
/// the end. The shift of a stage comes from the largest `|x|^2` of its input (see
/// [`bfp_shift_radix`]), which the previous stage tracks; no output saturates. Returns the
/// exponent.
fn stages_q15_bfp<const INV: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    n: usize,
    stride: usize,
) -> Result<i32> {
    let half_table = (n / 2) * stride;
    check_twiddles(tw, n / 2, stride)?;
    let mut norm = max_norm_sq(data);
    let mut exponent = 0i32;
    let mut h = 1usize;
    while 4 * h <= n {
        let shift = bfp_shift_radix(norm, 4, 3);
        let track = 4 * h < n;
        let step = n / (4 * h) * stride;
        norm = stage4_bfp_by::<INV>(data, tw, h, step, half_table, shift, track)?;
        exponent += shift as i32;
        h *= 4;
    }
    if h < n {
        let shift = bfp_shift_radix(norm, 2, 2);
        stage2_bfp::<INV>(data, tw, stride, shift)?;
        exponent += shift as i32;
    }
    Ok(exponent)
}

/// The stages of the `CQ15` transform after the bit reversal; returns the exponent and the
/// number of clamped components (if `COUNT`).
fn stages_q15<const INV: bool, const COUNT: bool>(
    data: &mut [CQ15],
    tw: &[CQ15],
    n: usize,
    log2n: u32,
    stride: usize,
    scaling: Scaling,
) -> Result<(i32, usize)> {
    let mut clamped = 0usize;
    if scaling == Scaling::BlockFloat {
        if twiddles_bounded(tw, n, stride) {
            // No output saturates, so there is no clamp to count.
            return Ok((stages_q15_bfp::<INV>(data, tw, n, stride)?, 0));
        }
        // Other twiddle tables: radix-2 stages in `i64`, the shift of a stage from the largest
        // magnitude of the data before it.
        let mut exponent = 0i32;
        for s in 1..=log2n {
            let shift = bfp_shift(data);
            let half = 1usize << (s - 1);
            let step = (n >> s) * stride;
            clamped += stage_q15::<INV, COUNT>(data, tw, half, step, shift)?;
            exponent += shift as i32;
        }
        return Ok((exponent, clamped));
    }
    // Only on 64-bit targets and wasm32 (406 instead of 454 instructions per sample at
    // N = 1024 with simd128). On the other 32-bit targets (the embedded ones) the clamped
    // stages are cheaper: the Cortex-M4 shifts and saturates in one `ssat`, and there the check
    // and the paired passes took 347 instructions per sample against 328 without them.
    if cfg!(any(target_pointer_width = "64", target_arch = "wasm32"))
        && fixed_cannot_saturate(data, tw, n, stride)
    {
        // No clamp can act, so there is none to count.
        stages_q15_fast::<INV>(data, tw, n, log2n, stride)?;
        return Ok((log2n as i32, 0));
    }
    // `log2 N >= 4`: the first two stages in one pass, then one stage per pass.
    clamped += first_stages_q15::<INV, COUNT>(data, tw, (n >> 2) * stride)?;
    for s in 3..=log2n {
        clamped += stage_q15_by::<INV, 1, COUNT>(data, tw, 1 << (s - 1), (n >> s) * stride)?;
    }
    Ok((log2n as i32, clamped))
}

/// The `CQ15` transform; with `COUNT` it also returns how many stored components were clamped
/// (always 0 for block floating point with inputs of complex magnitude up to 1).
pub(crate) fn fft_cq15_counted<const COUNT: bool, Tw: AsRef<[CQ15]>>(
    plan: &FftPlan<CQ15, Tw>,
    data: &mut [CQ15],
    dir: Direction,
    scaling: Scaling,
) -> Result<(FftScale, usize)> {
    check_len(plan.n, data.len())?;
    let tw = plan.twiddles.as_ref();
    bit_reverse(data, plan.log2n);
    let (n, log2n, stride) = (plan.n, plan.log2n, plan.tw_stride);
    let (exponent, clamped) = if dir == Direction::Inverse {
        stages_q15::<true, COUNT>(data, tw, n, log2n, stride, scaling)?
    } else {
        stages_q15::<false, COUNT>(data, tw, n, log2n, stride, scaling)?
    };
    Ok((FftScale { exponent }, clamped))
}

impl Fft<C32> for Fallback {
    fn fft<Tw: AsRef<[C32]>>(
        &self,
        plan: &FftPlan<C32, Tw>,
        data: &mut [C32],
        dir: Direction,
        scaling: Scaling,
    ) -> Result<FftScale> {
        if scaling == Scaling::BlockFloat {
            return Err(Error::Unsupported(
                "block floating point is not available for c32",
            ));
        }
        check_len(plan.n, data.len())?;
        let tw = plan.twiddles.as_ref();
        let inverse = dir == Direction::Inverse;
        let (n, log2n, stride) = (plan.n, plan.log2n, plan.tw_stride);
        // On x86 the transforms of 64 points and more in which no infinity or NaN can arise
        // run on two samples per vector (the same bits, see `two`).
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if n >= two::MIN_N && two::fits(data, tw, n, stride) {
            return two::fft(data, tw, n, log2n, stride, inverse);
        }
        bit_reverse_quarter(data, plan.log2n);
        if inverse {
            stages_c32::<true>(data, tw, n, log2n, stride)?;
            let g = 1.0 / plan.n as f32;
            for x in data.iter_mut() {
                *x = C32::new(x.re * g, x.im * g);
            }
            Ok(FftScale {
                exponent: plan.log2n as i32,
            })
        } else {
            stages_c32::<false>(data, tw, n, log2n, stride)?;
            Ok(FftScale { exponent: 0 })
        }
    }
}

impl Fft<CQ15> for Fallback {
    fn fft<Tw: AsRef<[CQ15]>>(
        &self,
        plan: &FftPlan<CQ15, Tw>,
        data: &mut [CQ15],
        dir: Direction,
        scaling: Scaling,
    ) -> Result<FftScale> {
        fft_cq15_counted::<false, Tw>(plan, data, dir, scaling).map(|(scale, _)| scale)
    }
}

impl RealFft for Fallback {
    fn rfft<Tw: AsRef<[C32]>, Tw2: AsRef<[C32]>>(
        &self,
        plan: &RealFftPlan<Tw, Tw2>,
        input: &[f32],
        output: &mut [C32],
        scratch: &mut [C32],
    ) -> Result<FftScale> {
        rfft_with(self, plan, input, output, scratch)
    }

    fn irfft<Tw: AsRef<[C32]>, Tw2: AsRef<[C32]>>(
        &self,
        plan: &RealFftPlan<Tw, Tw2>,
        input: &[C32],
        output: &mut [f32],
        scratch: &mut [C32],
    ) -> Result<FftScale> {
        irfft_with(self, plan, input, output, scratch)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_lossless,
    clippy::many_single_char_names
)]
mod tests {
    use super::*;
    use crate::types::ComplexSample;
    use core::marker::PhantomData;
    use std::format;

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    fn plan(n: usize) -> FftPlan<CQ15, std::vec::Vec<CQ15>> {
        FftPlan::new(n, std::vec![CQ15::default(); n / 2]).unwrap()
    }

    /// A plan of `n` points over the table of `big` points (every `big / n`-th twiddle), as
    /// `from_static_4096` builds one.
    fn strided<T: ComplexSample>(n: usize, big: usize) -> FftPlan<T, std::vec::Vec<T>> {
        let full = FftPlan::<T, _>::new(big, std::vec![T::default(); big / 2]).unwrap();
        FftPlan {
            n,
            log2n: n.trailing_zeros(),
            twiddles: full.twiddles,
            tw_stride: big / n,
            _sample: PhantomData,
        }
    }

    /// Runs the block-floating-point transform and returns the number of clamped components.
    fn clamps(input: &[CQ15], dir: Direction) -> usize {
        let p = plan(input.len());
        let mut data = input.to_vec();
        fft_cq15_counted::<true, _>(&p, &mut data, dir, Scaling::BlockFloat)
            .unwrap()
            .1
    }

    fn sizes() -> impl Iterator<Item = usize> {
        (4..=12).map(|b| 1usize << b)
    }

    /// A Q15 value over the whole range with the extremes mixed in (`-32768` makes the largest
    /// products and sums, and with shift 0 most clamps).
    fn q15_value(s: &mut u64) -> Q15 {
        let r = lcg(s);
        Q15(match r % 8 {
            0 => -32768,
            1 => 32767,
            _ => (r >> 3) as u16 as i16,
        })
    }

    fn cq15_values(s: &mut u64, n: usize) -> std::vec::Vec<CQ15> {
        (0..n)
            .map(|_| CQ15 {
                re: q15_value(s),
                im: q15_value(s),
            })
            .collect()
    }

    /// Noise of up to `amplitude` per component.
    fn cq15_noise(s: &mut u64, n: usize, amplitude: i32) -> std::vec::Vec<CQ15> {
        let mut v = || Q15(((lcg(s) % (2 * amplitude as u64 + 1)) as i32 - amplitude) as i16);
        (0..n).map(|_| CQ15 { re: v(), im: v() }).collect()
    }

    fn c32_noise(s: &mut u64, n: usize) -> std::vec::Vec<C32> {
        let mut v = || (lcg(s) % 2_000_001) as f32 / 1_000_000.0 - 1.0;
        (0..n).map(|_| C32::new(v(), v())).collect()
    }

    /// `stage_q15` with a run-time direction, counting clamps.
    fn stage_q15_counted(
        data: &mut [CQ15],
        tw: &[CQ15],
        half: usize,
        step: usize,
        inverse: bool,
        shift: u32,
    ) -> Result<usize> {
        if inverse {
            stage_q15::<true, true>(data, tw, half, step, shift)
        } else {
            stage_q15::<false, true>(data, tw, half, step, shift)
        }
    }

    /// The transform as it was specified: bit reversal, then `log2 N` radix-2 stages one by
    /// one, block floating point with a separate pass for the largest magnitude before every
    /// stage. The paired passes must give these bits.
    fn fft_cq15_stage_by_stage<Tw: AsRef<[CQ15]>>(
        plan: &FftPlan<CQ15, Tw>,
        data: &mut [CQ15],
        dir: Direction,
        scaling: Scaling,
    ) -> (i32, usize) {
        let tw = plan.twiddles.as_ref();
        bit_reverse(data, plan.log2n);
        let (mut exponent, mut clamped) = (0, 0);
        for s in 1..=plan.log2n {
            let shift = if scaling == Scaling::BlockFloat {
                let m = data
                    .iter()
                    .map(|x| i32::from(x.re.0).abs().max(i32::from(x.im.0).abs()))
                    .max()
                    .unwrap_or(0);
                if m > BFP_SHIFT2_ABOVE {
                    2
                } else {
                    u32::from(m > BFP_SHIFT1_ABOVE)
                }
            } else {
                1
            };
            let half = 1usize << (s - 1);
            let step = (plan.n >> s) * plan.tw_stride;
            let inverse = dir == Direction::Inverse;
            clamped += stage_q15_formula(data, tw, half, step, inverse, shift);
            exponent += shift as i32;
        }
        (exponent, clamped)
    }

    /// Block floating point as specified (D3200), written out in `i64` from the formulas: the
    /// bit reversal, radix-4 stages of decimation in time (inputs `x_q = data[b + k + q h]`,
    /// twiddles `w^k`, `w^2k`, `w^3k` with `w = tw[step]`, `w^m = -tw[m - N/2]` past the
    /// table, none in the first stage), every product truncated to the scale `2^-27`, every
    /// output rounded once by the stage shift, the shift the smallest one that keeps the bound
    /// of the largest `|x|^2` of the stage input; one radix-2 stage last for an odd `log2 N`.
    /// Returns the exponent.
    #[allow(
        clippy::too_many_lines,
        reason = "the formulas of the specification in one place"
    )]
    fn fft_cq15_bfp_formula<Tw: AsRef<[CQ15]>>(
        plan: &FftPlan<CQ15, Tw>,
        data: &mut [CQ15],
        dir: Direction,
    ) -> i32 {
        let tw = plan.twiddles.as_ref();
        let (n, stride) = (plan.n, plan.tw_stride);
        let inverse = dir == Direction::Inverse;
        let half_table = n / 2 * stride;
        let twiddle = |i: usize| -> (i64, i64) {
            let (w, sign) = if i < half_table {
                (tw[i], 1)
            } else {
                (tw[i - half_table], -1)
            };
            let wi = if inverse {
                -i64::from(w.im.0)
            } else {
                i64::from(w.im.0)
            };
            (sign * i64::from(w.re.0), sign * wi)
        };
        let product = |x: CQ15, w: (i64, i64)| -> (i64, i64) {
            let (xr, xi) = (i64::from(x.re.0), i64::from(x.im.0));
            (
                (w.0 * xr - w.1 * xi).div_euclid(8),
                (w.0 * xi + w.1 * xr).div_euclid(8),
            )
        };
        let shift_for = |data: &[CQ15], radix: u64, max: u32| -> u32 {
            let norm = data
                .iter()
                .map(|x| {
                    let (r, i) = (i64::from(x.re.0), i64::from(x.im.0));
                    (r * r + i * i) as u64
                })
                .max()
                .unwrap_or(0);
            // `radix |x| (1 + 2^-15) / 2^s + 0.501 <= 32767`, squared, as in the code.
            (0..=max)
                .find(|&s| {
                    let need = radix * radix * norm;
                    need + need / 8192 <= (32_766u64 << s).pow(2)
                })
                .unwrap_or(max)
        };
        let finish = |v: i64, sh: u32| -> Q15 {
            let r = (v + (1 << (sh - 1))).div_euclid(1 << sh);
            Q15(i16::try_from(r).unwrap())
        };
        bit_reverse_by_bits(data, plan.log2n);
        let mut exponent = 0;
        let mut h = 1;
        while 4 * h <= n {
            let s = shift_for(data, 4, 3);
            let sh = 12 + s;
            let step = n / (4 * h) * stride;
            for b in (0..n).step_by(4 * h) {
                for k in 0..h {
                    let x: [CQ15; 4] = core::array::from_fn(|q| data[b + k + q * h]);
                    let x0 = (i64::from(x[0].re.0) * 4096, i64::from(x[0].im.0) * 4096);
                    // The first stage has no twiddles (`w^0 = 1` exactly, not `tw[0]`).
                    let exact = |x: CQ15| (i64::from(x.re.0) * 4096, i64::from(x.im.0) * 4096);
                    let [b2, b1, b3] = if h == 1 {
                        [exact(x[1]), exact(x[2]), exact(x[3])]
                    } else {
                        [
                            product(x[1], twiddle(2 * k * step)),
                            product(x[2], twiddle(k * step)),
                            product(x[3], twiddle(3 * k * step)),
                        ]
                    };
                    let j = if inverse { -1 } else { 1 };
                    let (dr, di) = (b1.0 - b3.0, b1.1 - b3.1);
                    let y = [
                        (x0.0 + b2.0 + b1.0 + b3.0, x0.1 + b2.1 + b1.1 + b3.1),
                        (x0.0 - b2.0 + j * di, x0.1 - b2.1 - j * dr),
                        (x0.0 + b2.0 - b1.0 - b3.0, x0.1 + b2.1 - b1.1 - b3.1),
                        (x0.0 - b2.0 - j * di, x0.1 - b2.1 + j * dr),
                    ];
                    for (q, v) in y.iter().enumerate() {
                        data[b + k + q * h] = CQ15 {
                            re: finish(v.0, sh),
                            im: finish(v.1, sh),
                        };
                    }
                }
            }
            exponent += s as i32;
            h *= 4;
        }
        if h < n {
            let s = shift_for(data, 2, 2);
            for k in 0..h {
                let (a, c) = (data[k], data[k + h]);
                let t = product(c, twiddle(k * stride));
                let a = (i64::from(a.re.0) * 4096, i64::from(a.im.0) * 4096);
                data[k] = CQ15 {
                    re: finish(a.0 + t.0, 12 + s),
                    im: finish(a.1 + t.1, 12 + s),
                };
                data[k + h] = CQ15 {
                    re: finish(a.0 - t.0, 12 + s),
                    im: finish(a.1 - t.1, 12 + s),
                };
            }
            exponent += s as i32;
        }
        exponent
    }

    #[test]
    fn bfp_with_twiddles_beyond_the_bound_runs_the_radix2_stages() {
        // A table with a twiddle beyond `2^15 + 1` in modulus (trusted by `from_twiddles`)
        // takes the radix-2 stages in `i64` of the specification of block floating point
        // before D3200.
        let mut s = 29u64;
        for n in sizes() {
            let mut table = plan(n).twiddles;
            table[n / 4 + 1] = CQ15 {
                re: Q15(-32768),
                im: Q15(-32768),
            };
            let p = FftPlan::<CQ15, _>::from_twiddles(n, table).unwrap();
            for dir in [Direction::Forward, Direction::Inverse] {
                for x in [cq15_values(&mut s, n), cq15_noise(&mut s, n, 23_000)] {
                    let mut want = x.clone();
                    let (e, c) = fft_cq15_stage_by_stage(&p, &mut want, dir, Scaling::BlockFloat);
                    let mut got = x.clone();
                    let (scale, clamped) =
                        fft_cq15_counted::<true, _>(&p, &mut got, dir, Scaling::BlockFloat)
                            .unwrap();
                    assert_eq!(got, want, "n={n} {dir:?}");
                    assert_eq!((scale.exponent, clamped), (e, c), "n={n} {dir:?}");
                }
            }
        }
    }

    /// The `C32` transform stage by stage, as it was specified (see [`fft_cq15_stage_by_stage`]).
    fn fft_c32_stage_by_stage<Tw: AsRef<[C32]>>(
        plan: &FftPlan<C32, Tw>,
        data: &mut [C32],
        dir: Direction,
    ) {
        let tw = plan.twiddles.as_ref();
        let inverse = dir == Direction::Inverse;
        bit_reverse_by_bits(data, plan.log2n);
        for s in 1..=plan.log2n {
            let half = 1usize << (s - 1);
            let step = (plan.n >> s) * plan.tw_stride;
            for block in data.chunks_exact_mut(2 * half) {
                let (lo, hi) = block.split_at_mut(half);
                for (k, (a, c)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                    let w = tw[k * step];
                    let wi = if inverse { -w.im } else { w.im };
                    let tr = w.re * c.re - wi * c.im;
                    let ti = w.re * c.im + wi * c.re;
                    let x = *a;
                    *a = C32::new(x.re + tr, x.im + ti);
                    *c = C32::new(x.re - tr, x.im - ti);
                }
            }
        }
        if inverse {
            let g = 1.0 / plan.n as f32;
            for x in data.iter_mut() {
                *x = C32::new(x.re * g, x.im * g);
            }
        }
    }

    /// The bits of every part, a NaN by class: its sign and payload are not part of the
    /// contract (D296), and the compiler may form a NaN with either sign (at `x86-64-v3` the
    /// stage-by-stage form and the grouped one give NaNs of opposite signs, IO3-2).
    fn bits(x: &[C32]) -> std::vec::Vec<(u32, u32)> {
        let part = |p: f32| {
            if p.is_nan() {
                f32::NAN.to_bits()
            } else {
                p.to_bits()
            }
        };
        x.iter().map(|v| (part(v.re), part(v.im))).collect()
    }

    /// The forward `C32` transform with the stages grouped in pairs and in triples (both on
    /// every host, whatever [`TRIPLE_STAGES`] selects), with the bit reversal of the fallback.
    fn fft_c32_both_groupings<Tw: AsRef<[C32]>>(
        plan: &FftPlan<C32, Tw>,
        data: &[C32],
    ) -> [std::vec::Vec<C32>; 2] {
        let tw = plan.twiddles.as_ref();
        let (n, log2n, stride) = (plan.n, plan.log2n, plan.tw_stride);
        let mut pairs = data.to_vec();
        bit_reverse_quarter(&mut pairs, log2n);
        let mut triples = pairs.clone();
        stages_c32_by::<false, false>(&mut pairs, tw, n, log2n, stride).unwrap();
        stages_c32_by::<false, true>(&mut triples, tw, n, log2n, stride).unwrap();
        [pairs, triples]
    }

    #[test]
    fn c32_grouped_stages_equal_the_stage_by_stage_transform_bit_for_bit() {
        // Every size from 16 to 4096 (every `log2 N mod 3`), both directions, plans of their
        // own and over a larger table (stride > 1); the forward transform also with the stages
        // in pairs and in triples, whichever the target uses.
        let mut s = 11u64;
        for n in sizes() {
            for big in [n, 4096.max(n)] {
                let p = strided::<C32>(n, big);
                for dir in [Direction::Forward, Direction::Inverse] {
                    let x = c32_noise(&mut s, n);
                    let mut want = x.clone();
                    fft_c32_stage_by_stage(&p, &mut want, dir);
                    let mut got = x.clone();
                    Fallback.fft(&p, &mut got, dir, Scaling::Default).unwrap();
                    assert_eq!(bits(&got), bits(&want), "n={n} big={big} {dir:?}");
                    if dir == Direction::Forward {
                        for grouped in fft_c32_both_groupings(&p, &x) {
                            assert_eq!(bits(&grouped), bits(&want), "n={n} big={big}");
                        }
                    }
                }
            }
        }
        // The largest size, and non-finite values, which propagate the same way.
        let n = 65_536;
        let p = strided::<C32>(n, n);
        let mut x = c32_noise(&mut s, n);
        x[3] = C32::new(f32::INFINITY, 0.0);
        x[700] = C32::new(f32::NAN, -0.0);
        for (i, v) in x.iter_mut().enumerate().skip(1000).take(64) {
            *v = C32::new(
                f32::MAX * if i % 2 == 0 { 1.0 } else { -1.0 },
                f32::MIN_POSITIVE,
            );
        }
        let mut want = x.clone();
        fft_c32_stage_by_stage(&p, &mut want, Direction::Forward);
        for grouped in fft_c32_both_groupings(&p, &x) {
            assert_eq!(bits(&grouped), bits(&want));
        }
        let mut got = x;
        Fallback
            .fft(&p, &mut got, Direction::Forward, Scaling::Default)
            .unwrap();
        assert_eq!(bits(&got), bits(&want));
    }

    #[test]
    fn cq15_paired_stages_equal_the_stage_by_stage_transform_bit_for_bit() {
        // Every size from 16 to 4096, both directions, both scalings, plans of their own and
        // over a larger table, with inputs over the whole range (with clamps), full-scale noise
        // and weak noise (block floating point shifts by 0 there).
        let mut s = 23u64;
        for n in sizes() {
            for big in [n, 4096.max(n)] {
                let p = strided::<CQ15>(n, big);
                for dir in [Direction::Forward, Direction::Inverse] {
                    for scaling in [Scaling::Default, Scaling::BlockFloat] {
                        for x in [
                            cq15_values(&mut s, n),
                            cq15_noise(&mut s, n, 23_000),
                            cq15_noise(&mut s, n, 40),
                        ] {
                            let mut want = x.clone();
                            let (e, c) = if scaling == Scaling::BlockFloat {
                                (fft_cq15_bfp_formula(&p, &mut want, dir), 0)
                            } else {
                                fft_cq15_stage_by_stage(&p, &mut want, dir, scaling)
                            };
                            let mut got = x.clone();
                            let (scale, clamped) =
                                fft_cq15_counted::<true, _>(&p, &mut got, dir, scaling).unwrap();
                            let what = format!("n={n} big={big} {dir:?} {scaling:?}");
                            assert_eq!(got, want, "{what}");
                            assert_eq!((scale.exponent, clamped), (e, c), "{what}");
                            let mut uncounted = x.clone();
                            let scale2 = Fallback.fft(&p, &mut uncounted, dir, scaling).unwrap();
                            assert_eq!((uncounted, scale2), (got, scale), "{what}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bfp_never_saturates_for_alternating_full_scale() {
        for n in sizes() {
            for dir in [Direction::Forward, Direction::Inverse] {
                let alt: std::vec::Vec<CQ15> = (0..n)
                    .map(|i| {
                        let v = if i % 2 == 0 { 32767 } else { -32767 };
                        CQ15 {
                            re: Q15(v),
                            im: Q15(v),
                        }
                    })
                    .collect();
                assert_eq!(clamps(&alt, dir), 0, "n={n} {dir:?}");
            }
        }
    }

    #[test]
    fn bfp_never_saturates_for_random_inputs_up_to_unit_magnitude() {
        for seed in 0..20u64 {
            for n in sizes() {
                let mut s = seed * 1000 + n as u64;
                let x: std::vec::Vec<CQ15> = (0..n)
                    .map(|_| {
                        // Magnitude uniform in [0, 1 - 2^-15], random phase.
                        let mag = (lcg(&mut s) % 32768) as f64 / 32768.0 * (1.0 - 2f64.powi(-15));
                        let ph = (lcg(&mut s) % 1_000_000) as f64 / 1_000_000.0
                            * 2.0
                            * core::f64::consts::PI;
                        CQ15::from_c64_round(num_complex::Complex64::new(
                            mag * libm::cos(ph),
                            mag * libm::sin(ph),
                        ))
                    })
                    .collect();
                for dir in [Direction::Forward, Direction::Inverse] {
                    assert_eq!(clamps(&x, dir), 0, "seed={seed} n={n} {dir:?}");
                }
            }
        }
    }

    #[test]
    fn bfp_never_saturates_for_unit_circle_inputs() {
        // Worst-case magnitude 1 everywhere with a structured phase.
        for n in sizes() {
            let x: std::vec::Vec<CQ15> = (0..n)
                .map(|i| {
                    let ph = 2.0 * core::f64::consts::PI * (i * i) as f64 / n as f64;
                    CQ15::from_c64_round(num_complex::Complex64::new(libm::cos(ph), libm::sin(ph)))
                })
                .collect();
            assert_eq!(clamps(&x, Direction::Forward), 0, "chirp n={n}");
        }
    }

    #[test]
    fn counter_detects_saturation_of_fixed_corner_input() {
        // The counter itself works: a sum that exceeds the range with shift 0 is counted.
        let tw = [CQ15 {
            re: Q15(32767),
            im: Q15(0),
        }];
        let c = CQ15 {
            re: Q15(30000),
            im: Q15(0),
        };
        let mut data = [c, c];
        let clamped = stage_q15_counted(&mut data, &tw, 1, 1, false, 0).unwrap();
        assert_eq!(clamped, 1);
        assert_eq!(data[0].re, Q15(32767));
        // Without counting, the same values and no count.
        let mut data2 = [c, c];
        let uncounted = stage_q15::<false, false>(&mut data2, &tw, 1, 1, 0).unwrap();
        assert_eq!((data2, uncounted), (data, 0));
    }

    /// Both forms of the butterfly for one direction, shift and counting.
    fn both_butterflies<const INV: bool, const SHIFT: u32, const COUNT: bool>(
        a: CQ15,
        c: CQ15,
        w: CQ15,
    ) -> [(CQ15, CQ15, usize); 2] {
        let (mut a1, mut c1, mut n1) = (a, c, 0);
        butterfly_q15_narrow::<INV, SHIFT, COUNT>(&mut a1, &mut c1, w, &mut n1);
        let (mut a2, mut c2, mut n2) = (a, c, 0);
        butterfly_q15_wide::<INV, SHIFT, COUNT>(&mut a2, &mut c2, w, &mut n2);
        [(a1, c1, n1), (a2, c2, n2)]
    }

    #[test]
    fn the_wide_and_the_narrow_q15_butterfly_agree() {
        // The corners of every operand (with `-32768` the products reach `2^31`), values next
        // to the rounding boundaries, and random values over the whole range.
        let corners = [
            -32768i16, -32767, -16385, -16384, -1, 0, 1, 16383, 16384, 32767,
        ];
        let mut values: std::vec::Vec<CQ15> = corners
            .iter()
            .flat_map(|&re| {
                corners.iter().map(move |&im| CQ15 {
                    re: Q15(re),
                    im: Q15(im),
                })
            })
            .collect();
        let mut s = 41u64;
        values.extend(cq15_values(&mut s, 400));
        let mut checked = 0usize;
        for (i, &a) in values.iter().enumerate() {
            for (j, &c) in values.iter().enumerate().skip(i % 7).step_by(7) {
                let w = values[(i * 31 + j * 17) % values.len()];
                for [x, y] in [
                    both_butterflies::<false, 0, true>(a, c, w),
                    both_butterflies::<false, 1, true>(a, c, w),
                    both_butterflies::<false, 2, true>(a, c, w),
                    both_butterflies::<true, 0, true>(a, c, w),
                    both_butterflies::<true, 1, true>(a, c, w),
                    both_butterflies::<true, 2, true>(a, c, w),
                    both_butterflies::<true, 1, false>(a, c, w),
                ] {
                    assert_eq!(x, y, "a={a:?} c={c:?} w={w:?}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 100_000);
    }

    #[test]
    fn the_bfp_shift_is_that_of_the_largest_magnitude() {
        // The extremes of either sign and either component decide, also `-32768` and the values
        // next to the thresholds.
        let at = |re: i16, im: i16| {
            let mut x = std::vec![CQ15 { re: Q15(5), im: Q15(-5) }; 16];
            x[9] = CQ15 {
                re: Q15(re),
                im: Q15(im),
            };
            bfp_shift(&x)
        };
        for v in [
            0, 1, 13_571, 13_572, 13_573, 27_144, 27_145, 27_146, 32_767, 32_768,
        ] {
            let want = bfp_shift_of(v);
            let pos = i16::try_from(v).ok();
            let neg = i16::try_from(-v).unwrap();
            assert_eq!(at(neg, 0), want, "{v}");
            assert_eq!(at(0, neg), want, "{v}");
            if let Some(p) = pos {
                assert_eq!(at(p, 0), want, "{v}");
                assert_eq!(at(0, p), want, "{v}");
            }
        }
        assert_eq!(bfp_shift(&[]), 0);
    }

    #[test]
    fn the_carried_bit_reversal_is_the_bit_reversal() {
        for log2n in 1..=16 {
            let n = 1usize << log2n;
            let mut got: std::vec::Vec<usize> = (0..n).collect();
            let mut want = got.clone();
            bit_reverse(&mut got, log2n);
            bit_reverse_by_bits(&mut want, log2n);
            assert_eq!(got, want, "log2n={log2n}");
            let mut quarter: std::vec::Vec<usize> = (0..n).collect();
            bit_reverse_quarter(&mut quarter, log2n);
            assert_eq!(quarter, want, "log2n={log2n}");
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                let mut select: std::vec::Vec<usize> = (0..n).collect();
                two::bit_reverse_select(&mut select, log2n);
                assert_eq!(select, want, "log2n={log2n}");
            }
            assert!(
                got.iter()
                    .enumerate()
                    .all(|(i, &j)| i == j.reverse_bits() >> (usize::BITS - log2n))
            );
        }
    }

    /// `stage_q15` as the formula of `docs/kernels.md` with `round_shift` and `sat16`, written
    /// out per butterfly: the twiddle product rounded to Q15, the sum shifted with rounding and
    /// saturated, and the clamps counted.
    fn stage_q15_formula(
        data: &mut [CQ15],
        tw: &[CQ15],
        half: usize,
        step: usize,
        inverse: bool,
        shift: u32,
    ) -> usize {
        use crate::num::{round_shift, sat16};
        let mut clamped = 0;
        let mut store = |v: i64| {
            let r = round_shift(v, shift);
            let s = sat16(r);
            clamped += usize::from(i64::from(s) != r);
            Q15(s)
        };
        for block in data.chunks_exact_mut(2 * half) {
            let (lo, hi) = block.split_at_mut(half);
            for (k, (a, c)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                let w = tw[k * step];
                let (wr, wi) = (i64::from(w.re.0), i64::from(w.im.0));
                let wi = if inverse { -wi } else { wi };
                let (cr, ci) = (i64::from(c.re.0), i64::from(c.im.0));
                let tr = round_shift(wr * cr - wi * ci, 15);
                let ti = round_shift(wr * ci + wi * cr, 15);
                let (ar, ai) = (i64::from(a.re.0), i64::from(a.im.0));
                *a = CQ15 {
                    re: store(ar + tr),
                    im: store(ai + ti),
                };
                *c = CQ15 {
                    re: store(ar - tr),
                    im: store(ai - ti),
                };
            }
        }
        clamped
    }

    #[test]
    fn the_q15_stage_is_the_formula_bit_for_bit() {
        // Random components and twiddles over the whole range, with the extremes mixed in.
        let mut s = 7u64;
        for log2 in 1..=6 {
            let n = 1usize << log2;
            let x = cq15_values(&mut s, n);
            let tw = cq15_values(&mut s, n / 2);
            for stage in 1..=log2 {
                let half = 1usize << (stage - 1);
                let step = n >> stage;
                for inverse in [false, true] {
                    for shift in 0..=2 {
                        let mut want = x.clone();
                        let mut got = x.clone();
                        let clamps = stage_q15_formula(&mut want, &tw, half, step, inverse, shift);
                        let counted =
                            stage_q15_counted(&mut got, &tw, half, step, inverse, shift).unwrap();
                        let what = format!("n={n} half={half} {inverse} shift {shift}");
                        assert_eq!(got, want, "{what}");
                        assert_eq!(counted, clamps, "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_first_q15_stages_are_two_stages_of_the_formula_bit_for_bit() {
        // Arbitrary twiddles over the whole range (also `-32768`, whose conjugate is `+32768`
        // in the products of the inverse), both directions.
        let mut s = 31u64;
        for log2 in 2..=7 {
            let n = 1usize << log2;
            for _ in 0..8 {
                let x = cq15_values(&mut s, n);
                let tw = cq15_values(&mut s, n / 2);
                for inverse in [false, true] {
                    let mut want = x.clone();
                    let mut clamps = stage_q15_formula(&mut want, &tw, 1, n / 2, inverse, 1);
                    clamps += stage_q15_formula(&mut want, &tw, 2, n / 4, inverse, 1);
                    let mut got = x.clone();
                    let counted = if inverse {
                        first_stages_q15::<true, true>(&mut got, &tw, n / 4)
                    } else {
                        first_stages_q15::<false, true>(&mut got, &tw, n / 4)
                    }
                    .unwrap();
                    assert_eq!(got, want, "n={n} {inverse}");
                    assert_eq!(counted, clamps, "n={n} {inverse}");
                }
            }
        }
    }

    #[test]
    fn the_c32_stage_pair_is_two_stages_bit_for_bit() {
        // Arbitrary twiddles (not those of a plan), every pair of stages, both directions.
        let mut s = 37u64;
        for log2 in 2..=8 {
            let n = 1usize << log2;
            let x = c32_noise(&mut s, n);
            let tw = c32_noise(&mut s, n / 2);
            for stage in 1..log2 {
                let half = 1usize << (stage - 1);
                let step = n >> stage;
                for inverse in [false, true] {
                    let mut want = x.clone();
                    let mut got = x.clone();
                    if inverse {
                        stage_c32::<true>(&mut want, &tw, half, step).unwrap();
                        stage_c32::<true>(&mut want, &tw, 2 * half, step / 2).unwrap();
                        stage_pair_c32::<true>(&mut got, &tw, half, step).unwrap();
                    } else {
                        stage_c32::<false>(&mut want, &tw, half, step).unwrap();
                        stage_c32::<false>(&mut want, &tw, 2 * half, step / 2).unwrap();
                        stage_pair_c32::<false>(&mut got, &tw, half, step).unwrap();
                    }
                    assert_eq!(bits(&got), bits(&want), "n={n} half={half} {inverse}");
                }
            }
        }
    }

    /// Data for the lanes of x86: noise, components at the bound `2^96`, subnormals and zeros
    /// of both signs.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn c32_lane_data(s: &mut u64, n: usize) -> std::vec::Vec<C32> {
        let bound = 2f32.powi(96);
        let tiny = f32::from_bits(1);
        let mut x = c32_noise(s, n);
        for v in &mut x {
            let mut pick = |c: f32| match lcg(s) % 16 {
                0 => bound,
                1 => -bound,
                2 => tiny,
                3 => -tiny,
                4 => 0.0,
                5 => -0.0,
                6 => c * 1e28,
                _ => c,
            };
            *v = C32::new(pick(v.re), pick(v.im));
        }
        x
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn the_x86_lanes_give_the_bits_of_the_scalar_stages() {
        // Every size from 16 to 4096 and 65536, both directions, plans of their own, over a
        // larger table and with arbitrary twiddles within the bound of `two::fits`, on data up to
        // its bound with subnormals and signed zeros.
        let mut s = 59u64;
        for n in sizes().chain([65_536]) {
            let log2n = n.trailing_zeros();
            let arbitrary: std::vec::Vec<C32> = c32_noise(&mut s, n / 2)
                .iter()
                .map(|w| match lcg(&mut s) % 8 {
                    0 => C32::new(1.0, -0.0),
                    1 => C32::new(-1.0, 0.0),
                    2 => C32::new(0.0, -1.0),
                    _ => *w,
                })
                .collect();
            let tables = [
                (strided::<C32>(n, n).twiddles, 1),
                (strided::<C32>(n, 4096.max(n)).twiddles, 4096.max(n) / n),
                (arbitrary, 1),
            ];
            for (tw, stride) in &tables {
                let x = c32_lane_data(&mut s, n);
                assert!(two::fits(&x, tw, n, *stride), "n={n}");
                for inverse in [false, true] {
                    let mut want = x.clone();
                    let mut got = x.clone();
                    if inverse {
                        stages_c32::<true>(&mut want, tw, n, log2n, *stride).unwrap();
                        two::stages::<true>(&mut got, tw, n, log2n, *stride).unwrap();
                    } else {
                        stages_c32::<false>(&mut want, tw, n, log2n, *stride).unwrap();
                        two::stages::<false>(&mut got, tw, n, log2n, *stride).unwrap();
                    }
                    assert_eq!(bits(&got), bits(&want), "n={n} stride={stride} {inverse}");
                    assert!(got.iter().all(|v| v.re.is_finite() && v.im.is_finite()));
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn the_x86_lanes_take_only_data_and_twiddles_within_their_bounds() {
        let n = 64;
        let p = strided::<C32>(n, 4096);
        let (tw, stride) = (&p.twiddles, p.tw_stride);
        let mut s = 61u64;
        let x = c32_noise(&mut s, n);
        assert!(two::fits(&x, tw, n, stride));
        let above = 2f32.powi(96) * (1.0 + f32::EPSILON);
        for bad in [f32::NAN, f32::INFINITY, -f32::INFINITY, above, -above] {
            for (i, im) in [(0, false), (n - 1, true)] {
                let mut y = x.clone();
                if im {
                    y[i].im = bad;
                } else {
                    y[i].re = bad;
                }
                assert!(!two::fits(&y, tw, n, stride), "{bad} at {i}");
            }
        }
        // A twiddle above 1 in magnitude or NaN, among those the transform uses (every
        // `stride`-th) and not among them.
        for bad in [1.0 + f32::EPSILON, -1.0 - f32::EPSILON, f32::NAN] {
            let mut t = tw.clone();
            t[(n / 2 - 1) * stride].im = bad;
            assert!(!two::fits(&x, &t, n, stride), "{bad}");
            let mut t = tw.clone();
            t[stride + 1].re = bad;
            assert!(two::fits(&x, &t, n, stride), "{bad} unused");
        }
    }

    #[test]
    fn the_c32_stage_triple_is_three_stages_bit_for_bit() {
        // Arbitrary twiddles (not those of a plan), every triple of stages, both directions,
        // and non-finite values.
        let mut s = 41u64;
        for log2 in 3..=9 {
            let n = 1usize << log2;
            let mut x = c32_noise(&mut s, n);
            if log2 == 6 {
                x[5] = C32::new(f32::INFINITY, -0.0);
                x[17] = C32::new(f32::NAN, 0.0);
                x[40] = C32::new(f32::MAX, -f32::MAX);
            }
            let tw = c32_noise(&mut s, n / 2);
            for stage in 1..log2 - 1 {
                let half = 1usize << (stage - 1);
                let step = n >> stage;
                for inverse in [false, true] {
                    let mut want = x.clone();
                    let mut got = x.clone();
                    if inverse {
                        stage_c32::<true>(&mut want, &tw, half, step).unwrap();
                        stage_c32::<true>(&mut want, &tw, 2 * half, step / 2).unwrap();
                        stage_c32::<true>(&mut want, &tw, 4 * half, step / 4).unwrap();
                        stage_triple_c32::<true>(&mut got, &tw, half, step).unwrap();
                    } else {
                        stage_c32::<false>(&mut want, &tw, half, step).unwrap();
                        stage_c32::<false>(&mut want, &tw, 2 * half, step / 2).unwrap();
                        stage_c32::<false>(&mut want, &tw, 4 * half, step / 4).unwrap();
                        stage_triple_c32::<false>(&mut got, &tw, half, step).unwrap();
                    }
                    assert_eq!(bits(&got), bits(&want), "n={n} half={half} {inverse}");
                }
            }
        }
        // A triple of half 1 and step 4 needs the twiddles 0 to 3; of half 2 and step 4 the
        // twiddles 0 and 4 (first stage), 0 to 3 (second) and 0 to 7 (third).
        let mut c = [C32::default(); 16];
        assert!(stage_triple_c32::<false>(&mut c, &[C32::default(); 4], 1, 4).is_ok());
        assert!(stage_triple_c32::<false>(&mut c, &[C32::default(); 3], 1, 4).is_err());
        assert!(stage_triple_c32::<false>(&mut c, &[C32::default(); 8], 2, 4).is_ok());
        assert!(stage_triple_c32::<true>(&mut c, &[C32::default(); 7], 2, 4).is_err());
    }

    #[test]
    fn the_stages_reject_a_short_twiddle_table() {
        let mut q = [CQ15::default(); 8];
        let tw = [CQ15::default(); 3];
        // The butterflies of half 4 need the twiddles 0 to 3 (step 1), those of half 2 and step
        // 3 the twiddles 0 and 3.
        assert!(stage_q15_counted(&mut q, &tw, 4, 1, false, 1).is_err());
        assert!(stage_q15_counted(&mut q, &tw, 2, 1, false, 3).is_err());
        assert!(stage_q15_counted(&mut q, &tw, 2, 2, false, 3).is_err());
        assert!(stage_q15_counted(&mut q, &tw, 2, 2, false, 1).is_ok());
        // The first two stages with the second step 2 need the twiddles 0 and 2.
        assert!(first_stages_q15::<false, false>(&mut q, &tw, 2).is_ok());
        assert!(first_stages_q15::<true, false>(&mut q, &tw, 3).is_err());
        let mut c = [C32::default(); 8];
        let tw = [C32::default(); 3];
        assert!(stage_c32::<false>(&mut c, &tw, 4, 1).is_err());
        assert!(stage_c32::<false>(&mut c, &tw, 2, 3).is_err());
        assert!(stage_c32::<false>(&mut c, &tw, 2, 2).is_ok());
        assert!(stage_c32::<false>(&mut c, &tw, 2, 1).is_ok());
        // A pair of half 1 and step 4 needs the twiddles 0 and 2; of half 2 and step 2 the
        // twiddles 0, 2 (first stage) and 0 to 3 (second stage).
        assert!(stage_pair_c32::<false>(&mut c, &tw, 1, 4).is_ok());
        assert!(stage_pair_c32::<false>(&mut c, &tw, 1, 8).is_err());
        assert!(stage_pair_c32::<true>(&mut c, &tw, 2, 2).is_err());
        let tw4 = [C32::default(); 4];
        assert!(stage_pair_c32::<true>(&mut c, &tw4, 2, 2).is_ok());
    }

    /// `round(r e^(j phi))` with the components rounded half away from zero.
    fn cq15_polar(r: f64, phi: f64) -> CQ15 {
        CQ15 {
            re: Q15(libm::round(r * libm::cos(phi)) as i16),
            im: Q15(libm::round(r * libm::sin(phi)) as i16),
        }
    }

    /// The transform of `x` with fixed scaling against the stage-by-stage formula with its
    /// clamps, both directions: the same bits, and the formula clamps nothing.
    fn assert_fixed_unclamped<Tw: AsRef<[CQ15]>>(p: &FftPlan<CQ15, Tw>, x: &[CQ15], what: &str) {
        for dir in [Direction::Forward, Direction::Inverse] {
            let mut want = x.to_vec();
            let (e, c) = fft_cq15_stage_by_stage(p, &mut want, dir, Scaling::Default);
            let mut got = x.to_vec();
            let (scale, clamped) =
                fft_cq15_counted::<true, _>(p, &mut got, dir, Scaling::Default).unwrap();
            assert_eq!(got, want, "{what} {dir:?}");
            assert_eq!((scale.exponent, clamped, c), (e, 0, 0), "{what} {dir:?}");
        }
    }

    #[test]
    fn fixed_scaling_needs_no_clamp_up_to_the_bound_of_the_fast_path() {
        // Tones and constants of the largest modulus the stages without clamps accept, at
        // every size up to 65 536 (16 stages, the largest growth by rounding): the clamped
        // formula never clamps, and the transform gives its bits.
        let r = 32_699.0;
        for log2n in 4..=16 {
            let n = 1usize << log2n;
            let p = plan(n);
            for k in [0, 1, n / 4 + 1, n / 3, n / 2 - 1, n - 1] {
                let x: std::vec::Vec<CQ15> = (0..n)
                    .map(|i| {
                        let phi = 2.0 * core::f64::consts::PI * ((k * i) % n) as f64 / n as f64;
                        cq15_polar(r, phi)
                    })
                    .collect();
                assert!(fixed_cannot_saturate(&x, p.twiddles(), n, 1));
                assert_fixed_unclamped(&p, &x, &format!("n={n} k={k}"));
            }
            for x0 in [
                CQ15 {
                    re: Q15(32_700),
                    im: Q15(0),
                },
                CQ15 {
                    re: Q15(-23_122),
                    im: Q15(23_122),
                },
                CQ15 {
                    re: Q15(0),
                    im: Q15(-32_700),
                },
            ] {
                let x = std::vec![x0; n];
                assert!(fixed_cannot_saturate(&x, p.twiddles(), n, 1));
                assert_fixed_unclamped(&p, &x, &format!("n={n} constant {x0:?}"));
            }
        }
    }

    #[test]
    fn fixed_scaling_needs_no_clamp_for_any_twiddles_within_the_bound() {
        // Twiddles from `from_twiddles` of any angle with a modulus up to `2^15 + 1` (above
        // those of `new`), and random inputs of the largest accepted modulus.
        let mut s = 31u64;
        let unit = |s: &mut u64| (lcg(s) % 1_000_000) as f64 / 1_000_000.0;
        for n in sizes().chain([65_536]) {
            let tw: std::vec::Vec<CQ15> = (0..n / 2)
                .map(|_| {
                    loop {
                        let w = cq15_polar(32_768.9, 2.0 * core::f64::consts::PI * unit(&mut s));
                        if norm_sq_q15(w) <= TW_MAX_SQ {
                            break w;
                        }
                    }
                })
                .collect();
            let p = FftPlan::from_twiddles(n, tw).unwrap();
            for _ in 0..2 {
                let x: std::vec::Vec<CQ15> = (0..n)
                    .map(|_| cq15_polar(32_699.0, 2.0 * core::f64::consts::PI * unit(&mut s)))
                    .collect();
                assert!(fixed_cannot_saturate(&x, p.twiddles(), n, 1));
                assert_fixed_unclamped(&p, &x, &format!("n={n}"));
            }
        }
    }

    #[test]
    fn the_fast_path_is_taken_only_within_its_bounds() {
        let n = 64;
        let p = plan(n);
        let tw = p.twiddles();
        let mut x = std::vec![CQ15::default(); n];
        assert!(fixed_cannot_saturate(&x, tw, n, 1));
        x[17] = CQ15 {
            re: Q15(32_700),
            im: Q15(0),
        };
        assert!(fixed_cannot_saturate(&x, tw, n, 1));
        x[63] = CQ15 {
            re: Q15(32_700),
            im: Q15(1),
        };
        assert!(!fixed_cannot_saturate(&x, tw, n, 1));
        // The twiddles of `new` are inside, a twiddle of modulus above `2^15 + 1` is not,
        // whatever the data; only the twiddles of the plan's stride count.
        assert!(tw.iter().all(|w| norm_sq_q15(*w) <= TW_MAX_SQ));
        let small = std::vec![CQ15::default(); n];
        let mut bad = tw.to_vec();
        bad[5] = CQ15 {
            re: Q15(32_767),
            im: Q15(370),
        };
        assert!(!fixed_cannot_saturate(&small, &bad, n, 1));
        bad[5].im = Q15(360);
        assert!(fixed_cannot_saturate(&small, &bad, n, 1));
        bad[5].im = Q15(370);
        let corner = CQ15 {
            re: Q15(-32_768),
            im: Q15(-32_768),
        };
        let mut odd = std::vec![CQ15::default(); n];
        odd[1] = corner;
        assert!(!fixed_cannot_saturate(&small, &odd, n / 2, 1));
        assert!(fixed_cannot_saturate(&small, &odd, n / 2, 2));
        // Outside the bounds the clamped stages run: the bits and the clamps of the formula.
        let mut s = 37u64;
        for (input, table) in [
            (cq15_values(&mut s, n), tw.to_vec()),
            (cq15_noise(&mut s, n, 32_767), tw.to_vec()),
            (cq15_noise(&mut s, n, 2_000), std::vec![bad[5]; n / 2]),
            (cq15_noise(&mut s, n, 20_000), std::vec![corner; n / 2]),
        ] {
            let p = FftPlan::from_twiddles(n, table).unwrap();
            for dir in [Direction::Forward, Direction::Inverse] {
                let mut want = input.clone();
                let (e, c) = fft_cq15_stage_by_stage(&p, &mut want, dir, Scaling::Default);
                let mut got = input.clone();
                let (scale, clamped) =
                    fft_cq15_counted::<true, _>(&p, &mut got, dir, Scaling::Default).unwrap();
                assert_eq!((got, scale.exponent, clamped), (want, e, c), "{dir:?}");
            }
        }
    }

    #[test]
    fn the_fast_q15_butterfly_is_the_clamped_one_within_its_bounds() {
        // Operands up to the largest modulus a stage of the fast path can see (32 726) and
        // twiddles up to `2^15 + 1`, both directions; the corners of the twiddle components
        // (`-32 768`, negated to `32 768` for the inverse) included.
        let mut s = 41u64;
        let unit = |s: &mut u64| (lcg(s) % 1_000_000) as f64 / 1_000_000.0;
        let tau = 2.0 * core::f64::consts::PI;
        let corners = [
            CQ15 {
                re: Q15(0),
                im: Q15(-32_768),
            },
            CQ15 {
                re: Q15(-32_768),
                im: Q15(0),
            },
            CQ15 {
                re: Q15(32_767),
                im: Q15(360),
            },
        ];
        let mut tried = 0;
        for i in 0..200_000 {
            let operand =
                |s: &mut u64| cq15_polar(32_726.0 * libm::sqrt(unit(s)).max(0.9), tau * unit(s));
            let a = operand(&mut s);
            let c = operand(&mut s);
            let w = match corners.get(i % 8) {
                Some(w) => *w,
                None => cq15_polar(32_768.9 * unit(&mut s).max(0.99), tau * unit(&mut s)),
            };
            let limit = 32_726 * 32_726;
            if norm_sq_q15(a) > limit || norm_sq_q15(c) > limit || norm_sq_q15(w) > TW_MAX_SQ {
                continue;
            }
            tried += 1;
            for inverse in [false, true] {
                let (mut wa, mut wc, mut clamped) = (a, c, 0usize);
                let (x, y) = if inverse {
                    butterfly_q15_wide::<true, 1, true>(&mut wa, &mut wc, w, &mut clamped);
                    butterfly_q15_fast(widen(a), widen(c), twiddle_fast::<true>(w))
                } else {
                    butterfly_q15_wide::<false, 1, true>(&mut wa, &mut wc, w, &mut clamped);
                    butterfly_q15_fast(widen(a), widen(c), twiddle_fast::<false>(w))
                };
                let what = format!("{a:?} {c:?} {w:?} {inverse}");
                assert_eq!(clamped, 0, "{what}");
                assert_eq!((x, y), (widen(wa), widen(wc)), "{what}");
            }
        }
        assert!(tried > 150_000);
    }
}
