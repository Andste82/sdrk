//! `iq_moments` `C32` and `CQ15`, bit-exact with `Reference` (K-iq_moments-1).
//!
//! The samples are taken in blocks of [`IQ_MOMENTS_PARTIALS`]: sample `k` of a block goes to
//! lane `k` of every sum, which is partial sum `i mod 8` of the contract. Each lane is an
//! independent chain, so the compiler may keep a sum's eight lanes in vector registers (the SLP
//! vectorizer), and the sums are those of the contract whatever it does: every lane adds the
//! same values in the same order. `min_p`, `max_p`, `max_abs` and the counts are kept per lane
//! too and joined at the end; a NaN never enters the extremes and the counts are integers, so
//! the lanes change none of them. The samples after the last whole block go to the lanes 0 up.
//!
//! `CQ15` keeps the sums of the components per lane in `i32` (at most `4096 * 32768 = 2^27`)
//! and those of the squares and the product in `i64`.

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

/// The power moments of one lane.
#[derive(Clone, Copy)]
struct Powers {
    d1: f32,
    d2: f32,
    d3: f32,
    d4: f32,
}

impl Powers {
    const ZERO: Self = Self {
        d1: 0.0,
        d2: 0.0,
        d3: 0.0,
        d4: 0.0,
    };

    /// Adds the moments of the power `pf`.
    #[inline(always)]
    fn add(&mut self, pf: f32, shift: f32, scale: f32) {
        let d = (pf - shift) * scale;
        let d2 = d * d;
        self.d1 += d;
        self.d2 += d2;
        self.d3 += d2 * d;
        self.d4 += d2 * d2;
    }
}

/// The four power sums of the lanes, each by the tree of the contract.
fn power_sums(p: [Powers; L]) -> [f32; 4] {
    [
        dot_complex_tree(p.map(|v| v.d1)),
        dot_complex_tree(p.map(|v| v.d2)),
        dot_complex_tree(p.map(|v| v.d3)),
        dot_complex_tree(p.map(|v| v.d4)),
    ]
}

/// One lane of `C32`.
#[derive(Clone, Copy)]
struct C32Lane {
    i: f32,
    q: f32,
    ii: f32,
    qq: f32,
    iq: f32,
    pw: Powers,
    min_p: f32,
    max_p: f32,
    max_abs: f32,
    clip: u32,
    bad: u32,
}

impl C32Lane {
    const ZERO: Self = Self {
        i: 0.0,
        q: 0.0,
        ii: 0.0,
        qq: 0.0,
        iq: 0.0,
        pw: Powers::ZERO,
        min_p: f32::INFINITY,
        max_p: 0.0,
        max_abs: 0.0,
        clip: 0,
        bad: 0,
    };

    #[inline(always)]
    fn add(&mut self, s: C32, p: &IqMomentsParams<C32>) {
        let (re, im) = (s.re, s.im);
        let (rr, qq) = (re * re, im * im);
        let pp = rr + qq;
        self.i += re;
        self.q += im;
        self.ii += rr;
        self.qq += qq;
        self.iq += re * im;
        self.pw.add(pp, p.shift, p.scale);
        self.min_p = if pp < self.min_p { pp } else { self.min_p };
        self.max_p = if pp > self.max_p { pp } else { self.max_p };
        let (a, b) = (re.abs(), im.abs());
        let m = if a > self.max_abs { a } else { self.max_abs };
        self.max_abs = if b > m { b } else { m };
        self.clip += u32::from(a >= p.clip) | u32::from(b >= p.clip);
        self.bad += u32::from(!(pp <= f32::MAX));
    }
}

/// Adds the samples `x` (at most [`L`]) to the lanes from 0 up.
#[inline(always)]
fn add_c32(lanes: &mut [C32Lane; L], x: &[C32], p: &IqMomentsParams<C32>) {
    for (l, &s) in lanes.iter_mut().zip(x) {
        l.add(s, p);
    }
}

impl IqMoments<C32> for Scalar {
    fn iq_moments(&self, x: &[C32], p: &IqMomentsParams<C32>) -> Result<IqMomentsSums<C32>> {
        check_iq_moments_len(x.len())?;
        let mut lanes = [C32Lane::ZERO; L];
        let (blocks, rest) = x.as_chunks::<L>();
        for b in blocks {
            add_c32(&mut lanes, b, p);
        }
        add_c32(&mut lanes, rest, p);
        let mut out = IqMomentsSums::<C32>::empty();
        out.sum_i = dot_complex_tree(lanes.map(|l| l.i));
        out.sum_q = dot_complex_tree(lanes.map(|l| l.q));
        out.sum_ii = dot_complex_tree(lanes.map(|l| l.ii));
        out.sum_qq = dot_complex_tree(lanes.map(|l| l.qq));
        out.sum_iq = dot_complex_tree(lanes.map(|l| l.iq));
        [out.sum_d1, out.sum_d2, out.sum_d3, out.sum_d4] = power_sums(lanes.map(|l| l.pw));
        for l in &lanes {
            out.min_p = if l.min_p < out.min_p {
                l.min_p
            } else {
                out.min_p
            };
            out.max_p = if l.max_p > out.max_p {
                l.max_p
            } else {
                out.max_p
            };
            out.max_abs = if l.max_abs > out.max_abs {
                l.max_abs
            } else {
                out.max_abs
            };
            out.clip += l.clip;
            out.bad += l.bad;
        }
        out.count = x.len() as u32;
        Ok(out)
    }
}

/// One lane of `CQ15`.
#[derive(Clone, Copy)]
struct Cq15Lane {
    i: i32,
    q: i32,
    ii: i64,
    qq: i64,
    iq: i64,
    pw: Powers,
    min_p: u32,
    max_p: u32,
    max_abs: u16,
    clip: u32,
}

impl Cq15Lane {
    const ZERO: Self = Self {
        i: 0,
        q: 0,
        ii: 0,
        qq: 0,
        iq: 0,
        pw: Powers::ZERO,
        min_p: u32::MAX,
        max_p: 0,
        max_abs: 0,
        clip: 0,
    };

    #[inline(always)]
    fn add(&mut self, s: CQ15, p: &IqMomentsParams<CQ15>) {
        let (re, im) = (i32::from(s.re.0), i32::from(s.im.0));
        let (rr, qq) = (re * re, im * im);
        // Each square at most 2^30, the sum at most 2^31: exact in `u32`.
        let pp = (rr as u32).wrapping_add(qq as u32);
        self.i += re;
        self.q += im;
        self.ii += i64::from(rr);
        self.qq += i64::from(qq);
        self.iq += i64::from(re * im);
        self.pw.add(q30_to_f32(pp), p.shift, p.scale);
        self.min_p = self.min_p.min(pp);
        self.max_p = self.max_p.max(pp);
        let (a, b) = (s.re.0.unsigned_abs(), s.im.0.unsigned_abs());
        self.max_abs = self.max_abs.max(a).max(b);
        self.clip += u32::from(a >= p.clip) | u32::from(b >= p.clip);
    }
}

/// Adds the samples `x` (at most [`L`]) to the lanes from 0 up.
#[inline(always)]
fn add_cq15(lanes: &mut [Cq15Lane; L], x: &[CQ15], p: &IqMomentsParams<CQ15>) {
    for (l, &s) in lanes.iter_mut().zip(x) {
        l.add(s, p);
    }
}

impl IqMoments<CQ15> for Scalar {
    fn iq_moments(&self, x: &[CQ15], p: &IqMomentsParams<CQ15>) -> Result<IqMomentsSums<CQ15>> {
        check_iq_moments_len(x.len())?;
        let mut lanes = [Cq15Lane::ZERO; L];
        let (blocks, rest) = x.as_chunks::<L>();
        for b in blocks {
            add_cq15(&mut lanes, b, p);
        }
        add_cq15(&mut lanes, rest, p);
        let mut out = IqMomentsSums::<CQ15>::empty();
        [out.sum_d1, out.sum_d2, out.sum_d3, out.sum_d4] = power_sums(lanes.map(|l| l.pw));
        for l in &lanes {
            out.sum_i += i64::from(l.i);
            out.sum_q += i64::from(l.q);
            out.sum_ii += l.ii;
            out.sum_qq += l.qq;
            out.sum_iq += l.iq;
            out.min_p = out.min_p.min(l.min_p);
            out.max_p = out.max_p.max(l.max_p);
            out.max_abs = out.max_abs.max(l.max_abs);
            out.clip += l.clip;
        }
        out.count = x.len() as u32;
        Ok(out)
    }
}
