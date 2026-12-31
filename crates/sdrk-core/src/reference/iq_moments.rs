//! Reference implementation of `iq_moments`: the order of its contract step by step (R111), the
//! `CQ15` sums of the components exact in `i64`.

use crate::Reference;
use crate::error::Result;
use crate::kernels::iq_moments::{
    IQ_MOMENTS_PARTIALS, IqMoments, IqMomentsParams, IqMomentsSums, check_iq_moments_len,
    q30_to_f32,
};
use crate::num::dot_complex_tree;
use crate::types::{C32, CQ15};

/// The partial sums of the four power moments.
#[derive(Default)]
struct Powers {
    d: [[f32; IQ_MOMENTS_PARTIALS]; 4],
}

impl Powers {
    /// Adds `d`, `d^2`, `d^3`, `d^4` of the power `p` to partial sum `k`.
    fn add(&mut self, k: usize, p: f32, shift: f32, scale: f32) {
        let d = (p - shift) * scale;
        let d2 = d * d;
        let d3 = d2 * d;
        let d4 = d2 * d2;
        for (acc, v) in self.d.iter_mut().zip([d, d2, d3, d4]) {
            if let Some(a) = acc.get_mut(k) {
                *a += v;
            }
        }
    }

    fn sums(&self) -> [f32; 4] {
        self.d.map(dot_complex_tree)
    }
}

impl IqMoments<C32> for Reference {
    fn iq_moments(&self, x: &[C32], p: &IqMomentsParams<C32>) -> Result<IqMomentsSums<C32>> {
        check_iq_moments_len(x.len())?;
        let mut out = IqMomentsSums::<C32>::empty();
        let mut acc = [[0.0f32; IQ_MOMENTS_PARTIALS]; 5];
        let mut pw = Powers::default();
        for (i, s) in x.iter().enumerate() {
            let k = i % IQ_MOMENTS_PARTIALS;
            let (rr, qq, iq) = (s.re * s.re, s.im * s.im, s.re * s.im);
            let pp = rr + qq;
            for (a, v) in acc.iter_mut().zip([s.re, s.im, rr, qq, iq]) {
                if let Some(a) = a.get_mut(k) {
                    *a += v;
                }
            }
            pw.add(k, pp, p.shift, p.scale);
            out.min_p = if pp < out.min_p { pp } else { out.min_p };
            out.max_p = if pp > out.max_p { pp } else { out.max_p };
            let (abs_re, abs_im) = (s.re.abs(), s.im.abs());
            out.max_abs = if abs_re > out.max_abs {
                abs_re
            } else {
                out.max_abs
            };
            out.max_abs = if abs_im > out.max_abs {
                abs_im
            } else {
                out.max_abs
            };
            out.clip += u32::from(abs_re >= p.clip || abs_im >= p.clip);
            // `pp` is NaN or at least 0: not finite is NaN or +inf, `!(pp <= f32::MAX)`.
            out.bad += u32::from(!pp.is_finite());
        }
        let [si, sq, sii, sqq, siq] = acc.map(dot_complex_tree);
        let [d1, d2, d3, d4] = pw.sums();
        out.sum_i = si;
        out.sum_q = sq;
        out.sum_ii = sii;
        out.sum_qq = sqq;
        out.sum_iq = siq;
        out.sum_d1 = d1;
        out.sum_d2 = d2;
        out.sum_d3 = d3;
        out.sum_d4 = d4;
        out.count = x.len() as u32;
        Ok(out)
    }
}

impl IqMoments<CQ15> for Reference {
    fn iq_moments(&self, x: &[CQ15], p: &IqMomentsParams<CQ15>) -> Result<IqMomentsSums<CQ15>> {
        check_iq_moments_len(x.len())?;
        let mut out = IqMomentsSums::<CQ15>::empty();
        let mut pw = Powers::default();
        for (i, s) in x.iter().enumerate() {
            let (re, im) = (i64::from(s.re.0), i64::from(s.im.0));
            out.sum_i += re;
            out.sum_q += im;
            out.sum_ii += re * re;
            out.sum_qq += im * im;
            out.sum_iq += re * im;
            // At most 2^31: exact in `u32`.
            let pp = (re * re + im * im) as u32;
            pw.add(i % IQ_MOMENTS_PARTIALS, q30_to_f32(pp), p.shift, p.scale);
            out.min_p = out.min_p.min(pp);
            out.max_p = out.max_p.max(pp);
            let (a, b) = (s.re.0.unsigned_abs(), s.im.0.unsigned_abs());
            out.max_abs = out.max_abs.max(a).max(b);
            out.clip += u32::from(a >= p.clip || b >= p.clip);
        }
        let [d1, d2, d3, d4] = pw.sums();
        out.sum_d1 = d1;
        out.sum_d2 = d2;
        out.sum_d3 = d3;
        out.sum_d4 = d4;
        out.count = x.len() as u32;
        Ok(out)
    }
}
