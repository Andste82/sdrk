//! Scalar implementations of `dot` and `dot_real`.
//!
//! The `f32` and `C32` sums are formed in the order of the contract (one accumulator per
//! component, ascending, no fused multiply-add), so they are a dependency chain of additions.
//!
//! The `Q15` and `CQ15` sums are exact integers, so their order is free. `Acc64::mac` adds with
//! saturation, which keeps the compiler from reordering (and vectorizing) the sum. Here the
//! products are summed with plain `i64` additions in runs of [`RUN`] samples, and the runs are
//! added to the accumulator with the saturation of `Acc64`: a product is at most `2^30` in
//! magnitude, so a run sum stays below `2^61` and never overflows, and the result equals the
//! sample-by-sample `Acc64` sum for every input whose partial sums stay inside `i64` (fewer
//! than `2^33` samples, so every slice that fits into memory).
//!
//! The run sums use `wrapping_add`, which is exact because they never overflow. A checked
//! `i64` addition (`+` with `overflow-checks = true`) is miscompiled for `thumbv7em` when
//! LLVM fuses it into `smlalbb`: the overflow test only looks at the low 32 bits and panics
//! once they pass `2^31`.
//!
//! The `Q15` and `CQ15` run sums widen every product to `i64` (the exact sum of the contract
//! needs 64-bit sums; one `SMLAL` per product on Cortex-M), one form on every target (O6b; the
//! byte split into `i32` sums for `pmaddwd` on x86-64 and the `q15_x86` intrinsics are gone).
//! A run is summed in four independent `i64` sums (four runs of `Q15` samples; two runs of
//! `CQ15` samples, one sum per component and run) that are added at the end of the run (O6c,
//! D3456): four multiply-add chains instead of one or two, the same exact value. The runs are
//! the runs of lanes of `scalar/block.rs` (O6e): one step takes sample `i` of every run, so the
//! loop over the lanes is a loop of consecutive samples that the loop vectorizer takes (the
//! blocks of four or two consecutive samples of O6c were unrolled before it and vectorised by
//! SLP trees only).
//!
//! The `f32` sum of `dot_real` forms the products of eight samples first (independent, so the
//! compiler computes them in one vector) and adds them to the chain in ascending order: the
//! same roundings in the same order, fewer instructions.
//!
//! `dot_complex` `C32` keeps the eight partial sums of the contract per component in two arrays
//! and adds the products of a block of eight samples to them element by element: the partial
//! sums are independent chains, so the compiler may keep them in vector registers, and the
//! sums are the ones of the contract whatever it does (no reassociation, no FMA).
//! The whole blocks are taken in two passes of four partial sums (O6c, D3462), so that the sums
//! and the samples of a step fit the registers of AArch64.

use super::block;
use crate::Scalar;
use crate::error::Result;
use crate::kernels::check_len;
use crate::kernels::dot::{DOT_COMPLEX_PARTIALS, Dot, DotComplex, DotReal};
use crate::num::Acc64;
use crate::types::{C32, CQ15, Q15};

/// Samples per run of plain `i64` additions (see the module documentation): `2^31 * 2^30`
/// stays below `2^63`, and the run length fits into `usize` on 32-bit targets.
const RUN: usize = 1 << 31;

impl Dot<C32> for Scalar {
    fn dot(&self, x: &[C32], taps: &[f32]) -> Result<C32> {
        check_len(x.len(), taps.len())?;
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (s, &h) in x.iter().zip(taps) {
            re += s.re * h;
            im += s.im * h;
        }
        Ok(C32::new(re, im))
    }
}

/// `acc[k] = acc[k] + x[k] w[k]` for the `k` of one block (at most eight samples), the product
/// in the order of the contract.
#[inline]
fn dot_complex_block(
    re: &mut [f32; DOT_COMPLEX_PARTIALS],
    im: &mut [f32; DOT_COMPLEX_PARTIALS],
    x: &[C32],
    w: &[C32],
) {
    for (((r, i), a), b) in re.iter_mut().zip(im.iter_mut()).zip(x).zip(w) {
        *r += a.re * b.re - a.im * b.im;
        *i += a.re * b.im + a.im * b.re;
    }
}

/// The final sum of the eight partial sums of `dot_complex` (the tree of the contract).
#[inline]
pub(crate) fn dot_complex_tree(a: [f32; DOT_COMPLEX_PARTIALS]) -> f32 {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = a;
    let (s0, s1, s2, s3) = (a0 + a4, a1 + a5, a2 + a6, a3 + a7);
    (s0 + s2) + (s1 + s3)
}

/// The partial sums of one pass of [`dot_complex_c32`]: half of [`DOT_COMPLEX_PARTIALS`].
const HALF: usize = DOT_COMPLEX_PARTIALS / 2;

/// `dot_complex` `C32` for slices of equal length (the order of the contract).
///
/// The whole blocks of eight samples are taken in two passes, the first over the samples 0 to
/// 3 of every block (partial sums 0 to 3), the second over the samples 4 to 7 (O6c, D3462):
/// every partial sum adds the same products in the same order as in one pass. In one pass the
/// sixteen partial sums and the 32 values of a block's eight samples did not fit the 32
/// floating-point registers of AArch64 and spilled (47 cycles per block on `cortex-a72`, 63 on
/// `cortex-a76`, against 36 and 46 for the two passes).
#[inline]
pub(crate) fn dot_complex_c32(x: &[C32], w: &[C32]) -> C32 {
    let mut re = [0.0f32; DOT_COMPLEX_PARTIALS];
    let mut im = [0.0f32; DOT_COMPLEX_PARTIALS];
    let (xc, xr) = x.as_chunks::<DOT_COMPLEX_PARTIALS>();
    let (wc, wr) = w.as_chunks::<DOT_COMPLEX_PARTIALS>();
    let (rh, _) = re.as_chunks_mut::<HALF>();
    let (ih, _) = im.as_chunks_mut::<HALF>();
    for (h, (r, i)) in rh.iter_mut().zip(ih.iter_mut()).enumerate() {
        for (xs, ws) in xc.iter().zip(wc) {
            let (Some(xq), Some(wq)) = (
                xs.as_chunks::<HALF>().0.get(h),
                ws.as_chunks::<HALF>().0.get(h),
            ) else {
                continue;
            };
            dot_complex_half(r, i, xq, wq);
        }
    }
    dot_complex_block(&mut re, &mut im, xr, wr);
    C32::new(dot_complex_tree(re), dot_complex_tree(im))
}

/// [`dot_complex_block`] of four samples into four partial sums.
#[inline]
fn dot_complex_half(re: &mut [f32; HALF], im: &mut [f32; HALF], x: &[C32; HALF], w: &[C32; HALF]) {
    for (((r, i), a), b) in re.iter_mut().zip(im.iter_mut()).zip(x).zip(w) {
        *r += a.re * b.re - a.im * b.im;
        *i += a.re * b.im + a.im * b.re;
    }
}

impl DotComplex<C32> for Scalar {
    #[inline]
    fn dot_complex(&self, x: &[C32], w: &[C32]) -> Result<C32> {
        check_len(x.len(), w.len())?;
        Ok(dot_complex_c32(x, w))
    }
}

/// The product `x h` widened to `i64` (exact, at most `2^30` in magnitude).
#[inline]
fn wide(x: Q15, h: Q15) -> i64 {
    i64::from(i32::from(x.0) * i32::from(h.0))
}

/// The exact sums `(sum re * h, sum im * h)` of one run, in blocks of [`CQ15_RUNS`] runs of
/// [`LANES`] samples (the runs of lanes of `scalar/block.rs`, O6e): one step takes sample `i` of
/// every run, each component of each run in a sum of its own (four independent additions per
/// step), and the loop over the lanes is a loop that LLVM's loop vectorizer takes, the sums of
/// one run a vector of each component. The samples after the whole blocks take blocks of two
/// samples with the same four sums, then the last one alone. The sums are exact integers, so
/// their order is free.
#[inline]
fn run_cq15(x: &[CQ15], taps: &[Q15]) -> (i64, i64) {
    let mut acc = [[0i64; 2]; CQ15_RUNS];
    let xb = x.as_chunks::<LANES>().0.as_chunks::<CQ15_RUNS>().0;
    let tb = taps.as_chunks::<LANES>().0.as_chunks::<CQ15_RUNS>().0;
    for (xs, ts) in xb.iter().zip(tb) {
        // `i < LANES`, the length of every run: the compiler removes the checks of `get`.
        for i in 0..LANES {
            for ((s, x), t) in acc.iter_mut().zip(xs).zip(ts) {
                if let (Some(a), Some(g)) = (x.get(i), t.get(i)) {
                    let [r, m] = s;
                    *r = r.wrapping_add(wide(a.re, *g));
                    *m = m.wrapping_add(wide(a.im, *g));
                }
            }
        }
    }
    let done = xb.len() * CQ15_RUNS * LANES;
    let (xr, tr) = (
        x.get(done..).unwrap_or_default(),
        taps.get(done..).unwrap_or_default(),
    );
    let [[mut r0, mut i0], [mut r1, mut i1]] = acc;
    let (xb, xr) = xr.as_chunks::<2>();
    let (tb, tr) = tr.as_chunks::<2>();
    for ([a, b], [g, h]) in xb.iter().zip(tb) {
        r0 = r0.wrapping_add(wide(a.re, *g));
        i0 = i0.wrapping_add(wide(a.im, *g));
        r1 = r1.wrapping_add(wide(b.re, *h));
        i1 = i1.wrapping_add(wide(b.im, *h));
    }
    for (a, g) in xr.iter().zip(tr) {
        r0 = r0.wrapping_add(wide(a.re, *g));
        i0 = i0.wrapping_add(wide(a.im, *g));
    }
    (r0.wrapping_add(r1), i0.wrapping_add(i1))
}

/// The exact sum `sum x * h` of one run, in blocks of [`Q15_RUNS`] runs of [`LANES`] samples
/// (as [`run_cq15`]): four independent sums per step; the samples after the whole blocks take
/// blocks of four samples with the same four sums, then the last ones one by one.
#[inline]
fn run_q15(x: &[Q15], taps: &[Q15]) -> i64 {
    let mut acc = [0i64; Q15_RUNS];
    let xb = x.as_chunks::<LANES>().0.as_chunks::<Q15_RUNS>().0;
    let tb = taps.as_chunks::<LANES>().0.as_chunks::<Q15_RUNS>().0;
    for (xs, ts) in xb.iter().zip(tb) {
        // `i < LANES`, the length of every run: the compiler removes the checks of `get`.
        for i in 0..LANES {
            for ((s, x), t) in acc.iter_mut().zip(xs).zip(ts) {
                if let (Some(x), Some(t)) = (x.get(i), t.get(i)) {
                    *s = s.wrapping_add(wide(*x, *t));
                }
            }
        }
    }
    let done = xb.len() * Q15_RUNS * LANES;
    let (xr, tr) = (
        x.get(done..).unwrap_or_default(),
        taps.get(done..).unwrap_or_default(),
    );
    let (xb, xr) = xr.as_chunks::<4>();
    let (tb, tr) = tr.as_chunks::<4>();
    for (xs, ts) in xb.iter().zip(tb) {
        for ((s, x), h) in acc.iter_mut().zip(xs).zip(ts) {
            *s = s.wrapping_add(wide(*x, *h));
        }
    }
    for ((s, x), h) in acc.iter_mut().zip(xr).zip(tr) {
        *s = s.wrapping_add(wide(*x, *h));
    }
    let [a0, a1, a2, a3] = acc;
    a0.wrapping_add(a2).wrapping_add(a1.wrapping_add(a3))
}

/// Runs per block of [`run_q15`]: four independent sums per step (O6c, D3456).
const Q15_RUNS: usize = 4;
/// Runs per block of [`run_cq15`]: two samples per step, four sums (O6c, D3456).
const CQ15_RUNS: usize = 2;
/// Samples per run of [`run_q15`] and [`run_cq15`] (O6e): a multiple of the vector width of
/// every level for 16-bit values, as the element-wise kernels of O6d, and long enough that the
/// entry and exit of the loop over the lanes cost the scalar code no more than a block of four
/// samples of O6c (with runs of 32 lanes they cost it about 1.5 % at 4096 samples).
const LANES: usize = 4 * block::LANES_32;

impl Dot<CQ15> for Scalar {
    fn dot(&self, x: &[CQ15], taps: &[Q15]) -> Result<CQ15> {
        check_len(x.len(), taps.len())?;
        let (mut re, mut im) = (Acc64::default(), Acc64::default());
        for (xs, ts) in x.chunks(RUN).zip(taps.chunks(RUN)) {
            let (r, i) = run_cq15(xs, ts);
            re.0 = re.0.saturating_add(r);
            im.0 = im.0.saturating_add(i);
        }
        Ok(CQ15 {
            re: re.finish(),
            im: im.finish(),
        })
    }
}

impl DotReal<f32> for Scalar {
    fn dot_real(&self, x: &[f32], taps: &[f32]) -> Result<f32> {
        check_len(x.len(), taps.len())?;
        let mut acc = 0.0f32;
        let (xc, xr) = x.as_chunks::<8>();
        let (tc, tr) = taps.as_chunks::<8>();
        for (xs, ts) in xc.iter().zip(tc) {
            let mut p = [0.0f32; 8];
            for ((p, &s), &h) in p.iter_mut().zip(xs).zip(ts) {
                *p = s * h;
            }
            for v in p {
                acc += v;
            }
        }
        for (&s, &h) in xr.iter().zip(tr) {
            acc += s * h;
        }
        Ok(acc)
    }
}

impl DotReal<Q15> for Scalar {
    fn dot_real(&self, x: &[Q15], taps: &[Q15]) -> Result<Q15> {
        check_len(x.len(), taps.len())?;
        let mut acc = Acc64::default();
        for (xs, ts) in x.chunks(RUN).zip(taps.chunks(RUN)) {
            acc.0 = acc.0.saturating_add(run_q15(xs, ts));
        }
        Ok(acc.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    /// The sample-by-sample `Acc64` sums of the contract.
    fn contract_cq15(x: &[CQ15], taps: &[Q15]) -> CQ15 {
        let (mut re, mut im) = (Acc64::default(), Acc64::default());
        for (s, &h) in x.iter().zip(taps) {
            re.mac(s.re, h);
            im.mac(s.im, h);
        }
        CQ15 {
            re: re.finish(),
            im: im.finish(),
        }
    }

    fn contract_q15(x: &[Q15], taps: &[Q15]) -> Q15 {
        let mut acc = Acc64::default();
        for (&s, &h) in x.iter().zip(taps) {
            acc.mac(s, h);
        }
        acc.finish()
    }

    #[test]
    fn the_integer_dots_equal_the_sample_by_sample_sums() {
        let mut state = 0x2545_f491_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as i16
        };
        let extremes = [i16::MIN, i16::MAX, -1, 0, 1, i16::MIN + 1];
        // Every tail of the vector loops, and lengths around 256 and 512.
        for n in [
            0usize, 1, 2, 3, 7, 8, 15, 16, 17, 31, 33, 64, 255, 256, 257, 511, 512, 513, 1000,
        ] {
            for mode in 0..4 {
                let pick = |i: usize, r: i16| match mode {
                    0 => r,
                    1 => i16::MIN,
                    2 => extremes[i % extremes.len()],
                    _ => {
                        if i.is_multiple_of(2) {
                            i16::MIN
                        } else {
                            i16::MAX
                        }
                    }
                };
                let x: Vec<CQ15> = (0..n)
                    .map(|i| CQ15 {
                        re: Q15(pick(i, next())),
                        im: Q15(pick(i + 1, next())),
                    })
                    .collect();
                let t: Vec<Q15> = (0..n).map(|i| Q15(pick(i + 2, next()))).collect();
                let r: Vec<Q15> = x.iter().map(|s| s.re).collect();
                assert_eq!(Scalar.dot(&x, &t).ok(), Some(contract_cq15(&x, &t)));
                assert_eq!(Scalar.dot_real(&r, &t).ok(), Some(contract_q15(&r, &t)));
            }
        }
    }

    #[test]
    fn the_run_sums_are_exact_at_full_scale() {
        // The largest block sums of the byte split: every product at its extreme, both signs.
        for (a, b) in [
            (i16::MIN, i16::MIN),
            (i16::MIN, i16::MAX),
            (i16::MAX, i16::MAX),
            (-1, i16::MIN),
            (255, i16::MIN),
            (255, i16::MAX),
            (-256, i16::MIN),
        ] {
            for n in [1usize, 255, 256, 257, 4099] {
                let x = std::vec![CQ15 { re: Q15(a), im: Q15(b) }; n];
                let t = std::vec![Q15(b); n];
                let r: Vec<Q15> = std::vec![Q15(a); n];
                let want = i64::from(a) * i64::from(b) * n as i64;
                assert_eq!(run_q15(&r, &t), want, "{a} {b} {n}");
                let want_im = i64::from(b) * i64::from(b) * n as i64;
                assert_eq!(run_cq15(&x, &t), (want, want_im), "{a} {b} {n}");
            }
        }
    }

    #[test]
    fn dot_real_f32_is_the_ascending_chain() {
        let mut state = 0x9e37_79b9_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f32::from_bits(0x3f00_0000 | (state >> 9)) - 0.75
        };
        for n in [0usize, 1, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1023] {
            let x: Vec<f32> = (0..n).map(|_| next() * 1e3).collect();
            let t: Vec<f32> = (0..n).map(|_| next()).collect();
            let mut want = 0.0f32;
            for (&s, &h) in x.iter().zip(&t) {
                want += s * h;
            }
            let got = Scalar.dot_real(&x, &t).ok();
            assert_eq!(got.map(f32::to_bits), Some(want.to_bits()), "{n}");
        }
    }
}
