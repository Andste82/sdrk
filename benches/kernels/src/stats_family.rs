//! The entries of the signal statistics: the kernel `iq_moments` and the block `signal_stats`.
//!
//! | entry | measured | comparison | unit of a "sample" |
//! | --- | --- | --- | --- |
//! | `iq_moments`, `iq_moments_cq15` | facade (the SIMD path of the level), 4096 samples per call (`IQ_MOMENTS_MAX_LEN`) | our scalar (`info`; no library has the same work) | one input sample |
//! | `iq_moments_scalar`, `iq_moments_cq15_scalar` | `Scalar` | the same scalar (`info`, ratio 1; the pair of the SIMD entry for the R013 cycle gate) | one input sample |
//!
//! No library forms these sums in one pass: VOLK, liquid-dsp, KFR and CMSIS-DSP have the power,
//! the mean or the variance of a real vector one by one (several passes over the input), none
//! the moments of the power, the component sums, the extremes and the counts of a complex one.
//!
//! The workload is noise with components uniform in `[-0.98, 0.98)` of the full scale (power
//! 0.64), with the shift and scale of `signal_stats` for that power (`shift` the mean power,
//! `scale` its inverse) and the default clip level of `signal_stats` (−0.1 dBFS). Accuracy: the four power moments and the five
//! sums of the components against an `f64` loop over the same samples, the smallest SNR of the
//! figures (each figure one value; 999 when it is exact).

use std::hint::black_box;

use sdrk_kernels::kernels::iq_moments::{
    IQ_MOMENTS_MAX_LEN, IqMoments, IqMomentsParams, IqMomentsSample, IqMomentsSums,
};
use sdrk_kernels::{C32, CQ15, Q15, Scalar, Sdrk};

use super::{Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32};

/// The mean power of the workload: two components uniform in `[-0.98, 0.98)`.
const POWER: f32 = 0.64;

/// A sample type of the entries.
pub(crate) trait Moments: IqMomentsSample + Copy + Default {
    fn noise(rng: &mut Pcg32) -> Self;
    /// The components as `f64` (full scale 1).
    fn parts(self) -> (f64, f64);
    /// The clip level of −0.1 dBFS.
    fn clip() -> Self::Abs;
    /// The `f64` figures of a call that the kernel returns in `f32` or exactly: the five sums
    /// of the components (full scale 1) and the four moments.
    fn figures(s: &IqMomentsSums<Self>) -> [f64; 9];
}

impl Moments for C32 {
    fn noise(rng: &mut Pcg32) -> C32 {
        C32::new(rng.unit() * 0.98, rng.unit() * 0.98)
    }
    fn parts(self) -> (f64, f64) {
        (f64::from(self.re), f64::from(self.im))
    }
    fn clip() -> f32 {
        10f32.powf(-0.1 / 20.0)
    }
    fn figures(s: &IqMomentsSums<C32>) -> [f64; 9] {
        [
            s.sum_i, s.sum_q, s.sum_ii, s.sum_qq, s.sum_iq, s.sum_d1, s.sum_d2, s.sum_d3, s.sum_d4,
        ]
        .map(f64::from)
    }
}

impl Moments for CQ15 {
    fn noise(rng: &mut Pcg32) -> CQ15 {
        let q = |v: f32| Q15((v * 0.98 * 32_768.0) as i16);
        CQ15 {
            re: q(rng.unit()),
            im: q(rng.unit()),
        }
    }
    fn parts(self) -> (f64, f64) {
        (
            f64::from(self.re.0) / 32_768.0,
            f64::from(self.im.0) / 32_768.0,
        )
    }
    fn clip() -> u16 {
        (32_768.0 * 10f64.powf(-0.1 / 20.0)).round() as u16
    }
    fn figures(s: &IqMomentsSums<CQ15>) -> [f64; 9] {
        let a = 1.0 / 32_768.0;
        [
            s.sum_i as f64 * a,
            s.sum_q as f64 * a,
            s.sum_ii as f64 * a * a,
            s.sum_qq as f64 * a * a,
            s.sum_iq as f64 * a * a,
            f64::from(s.sum_d1),
            f64::from(s.sum_d2),
            f64::from(s.sum_d3),
            f64::from(s.sum_d4),
        ]
    }
}

/// `iq_moments` of 4096 samples per call.
pub(crate) struct IqMomentsK<T: Moments> {
    entry: BiquadEntry,
    input: Aligned<T>,
    params: IqMomentsParams<T>,
}

impl<T: Moments> IqMomentsK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let n = layout.n.min(IQ_MOMENTS_MAX_LEN);
        let mut input = Aligned::skewed(n, layout.skew(core::mem::size_of::<T>()));
        input.fill_with(|| T::noise(rng));
        IqMomentsK {
            entry,
            input,
            params: IqMomentsParams {
                shift: POWER,
                scale: 1.0 / POWER,
                clip: T::clip(),
            },
        }
    }
}

#[inline(never)]
fn moments<T: Moments, B: IqMoments<T>>(backend: &B, x: &[T], p: &IqMomentsParams<T>) {
    let _ = black_box(backend.iq_moments(black_box(x), black_box(p)));
}

impl<T: Moments> Kernel for IqMomentsK<T>
where
    Sdrk: IqMoments<T>,
    Scalar: IqMoments<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => moments(&Sdrk, &self.input, &self.params),
                Impl::Scalar => moments(&Scalar, &self.input, &self.params),
                other => unreachable!("iq_moments has no {other:?}"),
            }
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        let s = match which {
            Impl::Ours => Sdrk.iq_moments(&self.input, &self.params),
            Impl::Scalar => Scalar.iq_moments(&self.input, &self.params),
            _ => return 0.0,
        };
        let Ok(s) = s else { return 0.0 };
        let got = T::figures(&s);
        let (shift, scale) = (f64::from(self.params.shift), f64::from(self.params.scale));
        let mut want = [0.0f64; 9];
        for v in self.input.iter() {
            let (re, im) = v.parts();
            let d = (re * re + im * im - shift) * scale;
            for (w, x) in want.iter_mut().zip([
                re,
                im,
                re * re,
                im * im,
                re * im,
                d,
                d * d,
                d * d * d,
                d * d * d * d,
            ]) {
                *w += x;
            }
        }
        want.iter()
            .zip(&got)
            .map(|(&w, &g)| super::snr_db(&[w], &[g]))
            .fold(999.0, f64::min)
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours => self.entry == BiquadEntry::Simd,
            Impl::Scalar => true,
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}
