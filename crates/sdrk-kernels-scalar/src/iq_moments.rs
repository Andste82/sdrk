//! `iq_moments` `C32` and `CQ15`, bit-exact with `Reference` (K-iq_moments-1).
//!
//! Sample `i` goes to lane `i mod 8` of every sum, the partial sum of the contract, in ascending
//! order; `min_p`, `max_p`, `max_abs` and the counts are joined at the end. A NaN never enters
//! the extremes and the counts are integers, so the lanes change none of them.
//!
//! `C32` takes runs of [`RUN`] samples (K-iq_moments-5): the parts, the powers, `d` and `d^2` of
//! a run in arrays, then loops over the run that each add to the lanes of two figures, which
//! the vectorizers take. The samples after the last whole run are added one by one.
//!
//! `CQ15` takes blocks of [`IQ_MOMENTS_PARTIALS`]: every sum, extreme and count is an array of
//! eight lanes, and a block is one fixed-size step over them, so the compiler keeps each array
//! in vector registers (the SLP vectorizer). The samples after the last whole block go to the
//! lanes 0 up.
//!
//! `CQ15` keeps the sums of the components per lane in `i32` (at most `4096 * 32768 = 2^27`)
//! and the sums of the squares and of the product as two `i32` halves (the high 16 bits with
//! the sign, the low 16 bits), joined exactly in `i64` at the end: per lane at most 512
//! values below `2^16` each, so no half overflows, and no 64-bit value in the loop.

use crate::Scalar;
use sdrk_core::Result;
use sdrk_core::kernels::iq_moments::{
    IQ_MOMENTS_PARTIALS, IqMoments, IqMomentsParams, IqMomentsSums, check_iq_moments_len,
    q30_to_f32,
};
use sdrk_core::num::dot_complex_tree;
use sdrk_core::{C32, CQ15};

/// Lanes per block: the partial sums of the contract.
const L: usize = IQ_MOMENTS_PARTIALS;

/// Samples per run of `C32`: eight blocks (K-iq_moments-5).
const RUN: usize = 8 * L;

/// The lanes of the sums and extremes of `C32`, one array per figure, and the counts.
struct C32Lanes {
    i: [f32; L],
    q: [f32; L],
    ii: [f32; L],
    qq: [f32; L],
    iq: [f32; L],
    d1: [f32; L],
    d2: [f32; L],
    d3: [f32; L],
    d4: [f32; L],
    min_p: [f32; L],
    max_p: [f32; L],
    max_abs: [f32; L],
    clip: u32,
    bad: u32,
}

/// Two figures over a run, lane by lane: `f` takes the lanes `i mod 8` of both and the samples
/// `a[i]` and `b[i]`, for every `i` in ascending order.
#[inline]
fn fold(
    first: &mut [f32; L],
    second: &mut [f32; L],
    a: &[f32; RUN],
    b: &[f32; RUN],
    f: impl Fn(f32, f32, f32, f32) -> (f32, f32),
) {
    // The lanes in local arrays stay in registers over the run.
    let (mut lanes0, mut lanes1) = (*first, *second);
    for (a, b) in a.as_chunks::<L>().0.iter().zip(b.as_chunks::<L>().0) {
        for (((s0, s1), &a), &b) in lanes0.iter_mut().zip(&mut lanes1).zip(a).zip(b) {
            (*s0, *s1) = f(*s0, *s1, a, b);
        }
    }
    (*first, *second) = (lanes0, lanes1);
}

impl C32Lanes {
    const ZERO: Self = Self {
        i: [0.0; L],
        q: [0.0; L],
        ii: [0.0; L],
        qq: [0.0; L],
        iq: [0.0; L],
        d1: [0.0; L],
        d2: [0.0; L],
        d3: [0.0; L],
        d4: [0.0; L],
        min_p: [f32::INFINITY; L],
        max_p: [0.0; L],
        max_abs: [0.0; L],
        clip: 0,
        bad: 0,
    };

    /// Adds a run to the lanes, sample `k` to lane `k mod 8`: the components, the power and its
    /// moments of the whole run first, then two figures per loop (K-iq_moments-5).
    #[inline]
    #[allow(
        clippy::many_single_char_names,
        reason = "the names of the formulas of the contract"
    )]
    fn add(&mut self, x: &[C32; RUN], p: &IqMomentsParams<C32>) {
        let mut re = [0.0f32; RUN];
        let mut im = [0.0f32; RUN];
        let mut pp = [0.0f32; RUN];
        let mut d = [0.0f32; RUN];
        let mut d2 = [0.0f32; RUN];
        for ((r, i), s) in re.iter_mut().zip(&mut im).zip(x) {
            *r = s.re;
            *i = s.im;
        }
        for ((v, &r), &i) in pp.iter_mut().zip(&re).zip(&im) {
            *v = r * r + i * i;
        }
        for ((d, d2), &v) in d.iter_mut().zip(&mut d2).zip(&pp) {
            *d = (v - p.shift) * p.scale;
            *d2 = *d * *d;
        }
        fold(&mut self.i, &mut self.ii, &re, &re, |s, t, v, _| {
            (s + v, t + v * v)
        });
        fold(&mut self.q, &mut self.qq, &im, &im, |s, t, v, _| {
            (s + v, t + v * v)
        });
        fold(&mut self.iq, &mut self.max_abs, &re, &im, |s, m, a, b| {
            let (c, d) = (a.abs(), b.abs());
            let t = if c > m { c } else { m };
            (s + a * b, if d > t { d } else { t })
        });
        fold(&mut self.d1, &mut self.d3, &d, &d2, |s, t, d, d2| {
            (s + d, t + d2 * d)
        });
        fold(&mut self.d2, &mut self.d4, &d2, &d2, |s, t, d2, _| {
            (s + d2, t + d2 * d2)
        });
        fold(
            &mut self.min_p,
            &mut self.max_p,
            &pp,
            &pp,
            |lo, hi, v, _| (if v < lo { v } else { lo }, if v > hi { v } else { hi }),
        );
        for (&a, &b) in re.iter().zip(&im) {
            self.clip += u32::from(a.abs() >= p.clip) | u32::from(b.abs() >= p.clip);
        }
        // `v` is NaN or at least 0: not finite is NaN or +inf, `!(p <= f32::MAX)`.
        for &v in &pp {
            self.bad += u32::from(!v.is_finite());
        }
    }

    /// The samples after the last whole run, one by one in the same order.
    #[inline]
    #[allow(
        clippy::many_single_char_names,
        reason = "the names of the formulas of the contract"
    )]
    fn tail(&mut self, rest: &[C32], p: &IqMomentsParams<C32>) {
        for (k, s) in rest.iter().enumerate() {
            let (re, im) = (s.re, s.im);
            let (rr, qq) = (re * re, im * im);
            let pp = rr + qq;
            let d = (pp - p.shift) * p.scale;
            let d2 = d * d;
            for (lanes, v) in [
                (&mut self.i, re),
                (&mut self.q, im),
                (&mut self.ii, rr),
                (&mut self.qq, qq),
                (&mut self.iq, re * im),
                (&mut self.d1, d),
                (&mut self.d2, d2),
                (&mut self.d3, d2 * d),
                (&mut self.d4, d2 * d2),
            ] {
                if let Some(a) = lanes.get_mut(k % L) {
                    *a += v;
                }
            }
            if let Some(m) = self.min_p.get_mut(k % L) {
                *m = if pp < *m { pp } else { *m };
            }
            if let Some(m) = self.max_p.get_mut(k % L) {
                *m = if pp > *m { pp } else { *m };
            }
            let (a, b) = (re.abs(), im.abs());
            if let Some(m) = self.max_abs.get_mut(k % L) {
                let t = if a > *m { a } else { *m };
                *m = if b > t { b } else { t };
            }
            self.clip += u32::from(a >= p.clip) | u32::from(b >= p.clip);
            self.bad += u32::from(!pp.is_finite());
        }
    }
}

impl IqMoments<C32> for Scalar {
    fn iq_moments(&self, x: &[C32], p: &IqMomentsParams<C32>) -> Result<IqMomentsSums<C32>> {
        check_iq_moments_len(x.len())?;
        let mut l = C32Lanes::ZERO;
        let (runs, rest) = x.as_chunks::<RUN>();
        for r in runs {
            l.add(r, p);
        }
        l.tail(rest, p);
        let mut out = IqMomentsSums::<C32>::empty();
        out.sum_i = dot_complex_tree(l.i);
        out.sum_q = dot_complex_tree(l.q);
        out.sum_ii = dot_complex_tree(l.ii);
        out.sum_qq = dot_complex_tree(l.qq);
        out.sum_iq = dot_complex_tree(l.iq);
        out.sum_d1 = dot_complex_tree(l.d1);
        out.sum_d2 = dot_complex_tree(l.d2);
        out.sum_d3 = dot_complex_tree(l.d3);
        out.sum_d4 = dot_complex_tree(l.d4);
        for &v in &l.min_p {
            out.min_p = if v < out.min_p { v } else { out.min_p };
        }
        for &v in &l.max_p {
            out.max_p = if v > out.max_p { v } else { out.max_p };
        }
        for &v in &l.max_abs {
            out.max_abs = if v > out.max_abs { v } else { out.max_abs };
        }
        out.clip = l.clip;
        out.bad = l.bad;
        out.count = x.len() as u32;
        Ok(out)
    }
}

/// The lanes of `CQ15`, one array per figure; the squares and the product in two halves.
struct Cq15Lanes {
    i: [i32; L],
    q: [i32; L],
    ii_hi: [i32; L],
    ii_lo: [i32; L],
    qq_hi: [i32; L],
    qq_lo: [i32; L],
    iq_hi: [i32; L],
    iq_lo: [i32; L],
    d1: [f32; L],
    d2: [f32; L],
    d3: [f32; L],
    d4: [f32; L],
    min_p: [u32; L],
    max_p: [u32; L],
    max_abs: [u16; L],
    clip: [u32; L],
}

impl Cq15Lanes {
    const ZERO: Self = Self {
        i: [0; L],
        q: [0; L],
        ii_hi: [0; L],
        ii_lo: [0; L],
        qq_hi: [0; L],
        qq_lo: [0; L],
        iq_hi: [0; L],
        iq_lo: [0; L],
        d1: [0.0; L],
        d2: [0.0; L],
        d3: [0.0; L],
        d4: [0.0; L],
        min_p: [u32::MAX; L],
        max_p: [0; L],
        max_abs: [0; L],
        clip: [0; L],
    };

    /// Adds the first `n` samples of `x` to the lanes 0 up: sample `k` to lane `k`, figure
    /// by figure over the lanes.
    #[inline(always)]
    #[allow(
        clippy::many_single_char_names,
        reason = "the names of the formulas of the contract"
    )]
    #[allow(
        clippy::inline_always,
        reason = "inlined into the block loop the lanes are whole and its loops vectorise; a call \
                  of it keeps `n` unknown, where NEON and SIMD128 leave its loops scalar"
    )]
    fn add(&mut self, x: &[CQ15; L], n: usize, p: &IqMomentsParams<CQ15>) {
        let re = x.map(|s| i32::from(s.re.0));
        let im = x.map(|s| i32::from(s.im.0));
        // Each square at most 2^30, the sum at most 2^31: exact in `u32`.
        let rr = re.map(|v| v * v);
        let qq = im.map(|v| v * v);
        let rq: [i32; L] = core::array::from_fn(|k| match (re.get(k), im.get(k)) {
            (Some(a), Some(b)) => a * b,
            _ => 0,
        });
        let pp: [u32; L] = core::array::from_fn(|k| match (rr.get(k), qq.get(k)) {
            (Some(&a), Some(&b)) => (a as u32).wrapping_add(b as u32),
            _ => 0,
        });
        let add = |acc: &mut [i32; L], v: &[i32; L]| {
            for (a, &v) in acc.iter_mut().zip(v).take(n) {
                *a += v;
            }
        };
        add(&mut self.i, &re);
        add(&mut self.q, &im);
        add(&mut self.ii_hi, &rr.map(|v| v >> 16));
        add(&mut self.ii_lo, &rr.map(|v| v & 0xffff));
        add(&mut self.qq_hi, &qq.map(|v| v >> 16));
        add(&mut self.qq_lo, &qq.map(|v| v & 0xffff));
        add(&mut self.iq_hi, &rq.map(|v| v >> 16));
        add(&mut self.iq_lo, &rq.map(|v| v & 0xffff));
        let d = pp.map(|v| (q30_to_f32(v) - p.shift) * p.scale);
        let d2 = d.map(|v| v * v);
        let d3: [f32; L] = core::array::from_fn(|k| match (d2.get(k), d.get(k)) {
            (Some(a), Some(b)) => a * b,
            _ => 0.0,
        });
        let d4 = d2.map(|v| v * v);
        let addf = |acc: &mut [f32; L], v: &[f32; L]| {
            for (a, &v) in acc.iter_mut().zip(v).take(n) {
                *a += v;
            }
        };
        addf(&mut self.d1, &d);
        addf(&mut self.d2, &d2);
        addf(&mut self.d3, &d3);
        addf(&mut self.d4, &d4);
        for ((lo, hi), &v) in self
            .min_p
            .iter_mut()
            .zip(self.max_p.iter_mut())
            .zip(&pp)
            .take(n)
        {
            *lo = (*lo).min(v);
            *hi = (*hi).max(v);
        }
        let a = x.map(|s| s.re.0.unsigned_abs());
        let b = x.map(|s| s.im.0.unsigned_abs());
        for ((m, &a), &b) in self.max_abs.iter_mut().zip(&a).zip(&b).take(n) {
            *m = (*m).max(a).max(b);
        }
        for ((c, &a), &b) in self.clip.iter_mut().zip(&a).zip(&b).take(n) {
            *c += u32::from(a >= p.clip) | u32::from(b >= p.clip);
        }
    }

    /// One whole block: sample `k` to lane `k`.
    #[inline]
    fn block(&mut self, x: &[CQ15; L], p: &IqMomentsParams<CQ15>) {
        self.add(x, L, p);
    }

    /// The samples after the last whole block (fewer than [`L`]), to the lanes 0 up.
    #[inline(never)]
    fn tail(&mut self, x: &[CQ15], p: &IqMomentsParams<CQ15>) {
        let mut b = [CQ15::default(); L];
        for (d, &s) in b.iter_mut().zip(x) {
            *d = s;
        }
        self.add(&b, x.len().min(L), p);
    }
}

/// The exact sum of the halves of eight lanes.
fn join(hi: [i32; L], lo: [i32; L]) -> i64 {
    hi.iter()
        .zip(&lo)
        .map(|(&h, &l)| i64::from(h) * 65_536 + i64::from(l))
        .sum()
}

impl IqMoments<CQ15> for Scalar {
    fn iq_moments(&self, x: &[CQ15], p: &IqMomentsParams<CQ15>) -> Result<IqMomentsSums<CQ15>> {
        check_iq_moments_len(x.len())?;
        let mut l = Cq15Lanes::ZERO;
        let (blocks, rest) = x.as_chunks::<L>();
        for b in blocks {
            l.block(b, p);
        }
        l.tail(rest, p);
        let mut out = IqMomentsSums::<CQ15>::empty();
        out.sum_d1 = dot_complex_tree(l.d1);
        out.sum_d2 = dot_complex_tree(l.d2);
        out.sum_d3 = dot_complex_tree(l.d3);
        out.sum_d4 = dot_complex_tree(l.d4);
        out.sum_ii = join(l.ii_hi, l.ii_lo);
        out.sum_qq = join(l.qq_hi, l.qq_lo);
        out.sum_iq = join(l.iq_hi, l.iq_lo);
        out.sum_i = l.i.iter().map(|&v| i64::from(v)).sum();
        out.sum_q = l.q.iter().map(|&v| i64::from(v)).sum();
        out.min_p = l.min_p.iter().fold(out.min_p, |m, &v| m.min(v));
        out.max_p = l.max_p.iter().fold(out.max_p, |m, &v| m.max(v));
        out.max_abs = l.max_abs.iter().fold(out.max_abs, |m, &v| m.max(v));
        out.clip = l.clip.iter().sum();
        out.count = x.len() as u32;
        Ok(out)
    }
}
