//! The entries of `biquad` and `biquad_real`.

use std::hint::black_box;

use cref_sys::{CmsisBiquad, KfrBiquad};
use sdrk_kernels::kernels::biquad::{
    Biquad, BiquadReal, BiquadRealState, BiquadSample, BiquadState,
};
use sdrk_kernels::{C32, CQ15, ComplexSample, Q15, Scalar, Sdrk};

use super::{
    Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32, Planar, RealNoise, SquelchSample, c32_pairs,
    c32_pairs_ref, c32s, cq15s, describe_cmsis, q15_raw, q15_raw_mut, snr_db,
};

/// Sections of the measured cascade: the fourth-order Butterworth low-pass at 0.1 of the sample
/// rate (the filter of the golden cases), `[b0, b1, b2, a1, a2]` per section in `f64`.
fn butter4_lowpass() -> [[f64; 5]; 2] {
    let k = (std::f64::consts::PI * 0.1).tan();
    [0, 1].map(|j| {
        // Damping of the section: 2 sin((2j + 1) pi / 8).
        let d = 2.0 * (std::f64::consts::PI * f64::from(2 * j + 1) / 8.0).sin();
        let n = 1.0 / (1.0 + d * k + k * k);
        [
            k * k * n,
            2.0 * k * k * n,
            k * k * n,
            2.0 * (k * k - 1.0) * n,
            (1.0 - d * k + k * k) * n,
        ]
    })
}

/// A coefficient type of the measurement: `f32`, or the Q2.14 `i16`.
pub(crate) trait BiquadCoef: Copy {
    fn from_f64(v: f64) -> Self;
    /// The value the coefficient stands for, in `f64` (exact).
    fn to_f64(self) -> f64;
}

impl BiquadCoef for f32 {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a coefficient rounded to f32"
    )]
    fn from_f64(v: f64) -> Self {
        v as f32
    }

    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl BiquadCoef for i16 {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a coefficient within Q2.14"
    )]
    fn from_f64(v: f64) -> Self {
        (v * 16384.0).round() as i16
    }

    fn to_f64(self) -> f64 {
        f64::from(self) / 16384.0
    }
}

fn biquad_coefs<C: BiquadCoef>() -> Vec<[C; 5]> {
    butter4_lowpass()
        .iter()
        .map(|s| s.map(C::from_f64))
        .collect()
}

/// The f64 model of the cascade, the accuracy reference of every biquad comparison: direct
/// form I in `f64` with the values of the coefficients of type `C` (as the kernels see them),
/// without any rounding between the sections. The input is one real channel in any unit (Q15
/// samples as raw integers); the output is in the same unit.
fn biquad_model<C: BiquadCoef>(x: impl Iterator<Item = f64>) -> Vec<f64> {
    let coefs: Vec<[f64; 5]> = biquad_coefs::<C>()
        .iter()
        .map(|s| s.map(BiquadCoef::to_f64))
        .collect();
    let mut hist = vec![[0.0f64; 4]; coefs.len()];
    x.map(|mut v| {
        for (c, h) in coefs.iter().zip(hist.iter_mut()) {
            let [b0, b1, b2, a1, a2] = *c;
            let [x1, x2, y1, y2] = *h;
            let y = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            *h = [v, x1, y, y1];
            v = y;
        }
        v
    })
    .collect()
}

/// The model of an interleaved complex signal: re and im filtered apart, interleaved again
/// (the layout of [`c32s`] and [`cq15s`]).
fn biquad_model_complex<C: BiquadCoef>(x: &[f64]) -> Vec<f64> {
    let re = biquad_model::<C>(x.iter().step_by(2).copied());
    let im = biquad_model::<C>(x.iter().skip(1).step_by(2).copied());
    re.into_iter().zip(im).flat_map(|(r, i)| [r, i]).collect()
}

/// Interleaves two planar channels into the layout of [`c32s`] and [`cq15s`].
fn interleave<T: Copy>(re: &[T], im: &[T], f: impl Fn(T) -> f64) -> Vec<f64> {
    re.iter()
        .zip(im)
        .flat_map(|(r, i)| [f(*r), f(*i)])
        .collect()
}

#[inline(never)]
fn biquad<T: ComplexSample + BiquadSample, B: Biquad<T>>(
    backend: &B,
    state: &mut BiquadState<T, Vec<[T::Coef; 5]>, Vec<T>>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.biquad(state, black_box(input), out));
}

#[inline(never)]
fn biquad_real<T: sdrk_core::RealSample + BiquadSample, B: BiquadReal<T>>(
    backend: &B,
    state: &mut BiquadRealState<T, Vec<[T::Coef; 5]>, Vec<T>>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.biquad_real(state, black_box(input), out));
}

/// The text of [`Kernel::describe`] for KFR: the release, what the shim calls, the architecture
/// KFR was compiled for, and how the channels are arranged.
fn describe_kfr(layout: &str) -> &'static str {
    let arch = KfrBiquad::arch().unwrap_or("?");
    Box::leak(
        format!("KFR 7.2.0 kfr::iir, iir_state<float, 2> ({arch}, -ffp-contract=off){layout}")
            .into_boxed_str(),
    )
}

/// `biquad`: the order-4 Butterworth low-pass (two sections) on noise of the amplitude 0.3.
///
/// - `C32`, [`BiquadEntry::Simd`]: KFR on planar re and im, CMSIS-DSP's stereo cascade (the two
///   channels of the C32 layout) as information.
/// - `CQ15`, [`BiquadEntry::Simd`]: our scalar (no SIMD Q15 biquad exists on our levels),
///   CMSIS-DSP's Q15 cascade on planar re and im as information.
/// - [`BiquadEntry::Scalar`]: our scalar against the CMSIS-DSP cascade above.
pub(crate) struct BiquadK<T: SquelchSample + BiquadSample, S> {
    input: Aligned<T>,
    out: Aligned<T>,
    planar: Planar<S>,
    entry: BiquadEntry,
}

impl<T: SquelchSample + BiquadSample, S: Copy + Default> BiquadK<T, S>
where
    T::Coef: BiquadCoef,
{
    pub(crate) fn new(
        rng: &mut Pcg32,
        layout: Layout,
        entry: BiquadEntry,
        split: impl Fn(T) -> (S, S),
    ) -> Self {
        let mut input = Aligned::<T>::skewed(layout.n, layout.skew(core::mem::size_of::<T>()));
        for s in input.iter_mut() {
            *s = T::noise(rng, 0.3);
        }
        BiquadK {
            planar: Planar::new(&input, layout, split),
            input,
            out: Aligned::skewed(layout.n, layout.skew(core::mem::size_of::<T>())),
            entry,
        }
    }

    fn state() -> BiquadState<T, Vec<[T::Coef; 5]>, Vec<T>> {
        BiquadState::new(biquad_coefs::<T::Coef>(), vec![T::default(); 8]).expect("biquad")
    }
}

impl Kernel for BiquadK<C32, f32> {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        let coefs = biquad_coefs::<f32>();
        let mut kfr =
            (which == Impl::Kfr).then(|| (KfrBiquad::new(&coefs), KfrBiquad::new(&coefs)));
        let mut cmsis = (which == Impl::Cmsis).then(|| CmsisBiquad::stereo_df2t_f32(&coefs));
        for _ in 0..k {
            match which {
                Impl::Ours => biquad(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => biquad(&Scalar, &mut state, &self.input, &mut self.out),
                Impl::Kfr => {
                    let (re, im) = kfr.as_mut().expect("kfr");
                    let p = &mut self.planar;
                    re.as_mut().expect("kfr").run(&p.re, &mut p.out_re);
                    im.as_mut().expect("kfr").run(&p.im, &mut p.out_im);
                    black_box(&p.out_re);
                    black_box(&p.out_im);
                }
                Impl::Cmsis => cmsis
                    .as_mut()
                    .and_then(Option::as_mut)
                    .expect("cmsis")
                    .run_stereo(c32_pairs_ref(&self.input), c32_pairs(&mut self.out)),
                other => unreachable!("biquad has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let want = biquad_model_complex::<f32>(&c32s(&self.input));
        let got = if which == Impl::Kfr {
            interleave(&self.planar.out_re, &self.planar.out_im, f64::from)
        } else {
            c32s(&self.out)
        };
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        let coefs = biquad_coefs::<f32>();
        self.entry.supports(
            which,
            KfrBiquad::new(&coefs).is_some(),
            CmsisBiquad::stereo_df2t_f32(&coefs).is_some(),
        )
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Kfr => {
                describe_kfr(", two calls on planar re and im (deinterleaving not counted)")
            }
            Impl::Cmsis => {
                describe_cmsis("arm_biquad_cascade_stereo_df2T_f32 (re and im as the two channels)")
            }
            _ => "sdrk",
        }
    }
}

impl Kernel for BiquadK<CQ15, i16> {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        let coefs = biquad_coefs::<i16>();
        let mut cmsis = (which == Impl::Cmsis)
            .then(|| (CmsisBiquad::df1_q15(&coefs), CmsisBiquad::df1_q15(&coefs)));
        for _ in 0..k {
            match which {
                Impl::Ours => biquad(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => biquad(&Scalar, &mut state, &self.input, &mut self.out),
                Impl::Cmsis => {
                    let (re, im) = cmsis.as_mut().expect("cmsis");
                    let p = &mut self.planar;
                    re.as_mut().expect("cmsis").run_q15(&p.re, &mut p.out_re);
                    im.as_mut().expect("cmsis").run_q15(&p.im, &mut p.out_im);
                    black_box(&p.out_re);
                    black_box(&p.out_im);
                }
                other => unreachable!("biquad_cq15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let want = biquad_model_complex::<i16>(&cq15s(&self.input, 1.0));
        let got = if which == Impl::Cmsis {
            interleave(&self.planar.out_re, &self.planar.out_im, f64::from)
        } else {
            cq15s(&self.out, 1.0)
        };
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        let cmsis = CmsisBiquad::df1_q15(&biquad_coefs::<i16>()).is_some();
        self.entry.supports(which, false, cmsis)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Cmsis => describe_cmsis(
                "arm_biquad_cascade_df1_q15 (postShift 1, truncating), two calls on planar re and im (deinterleaving not counted)",
            ),
            _ => "sdrk",
        }
    }
}

/// `biquad_real` on the same filter and noise as `biquad`.
///
/// - `f32`, [`BiquadEntry::Simd`]: KFR, CMSIS-DSP's `df2T_f32` as information.
/// - `Q15`, [`BiquadEntry::Simd`]: our scalar, CMSIS-DSP's `df1_q15` as information.
/// - [`BiquadEntry::Scalar`]: our scalar against the CMSIS-DSP cascade above.
pub(crate) struct BiquadRealK<T: RealNoise + BiquadSample> {
    input: Aligned<T>,
    out: Aligned<T>,
    entry: BiquadEntry,
}

impl<T: RealNoise + BiquadSample> BiquadRealK<T>
where
    T::Coef: BiquadCoef,
{
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut input = Aligned::<T>::skewed(layout.n, layout.skew(core::mem::size_of::<T>()));
        for s in input.iter_mut() {
            *s = T::noise(rng, 0.3, 0.0);
        }
        BiquadRealK {
            input,
            out: Aligned::skewed(layout.n, layout.skew(core::mem::size_of::<T>())),
            entry,
        }
    }

    fn state() -> BiquadRealState<T, Vec<[T::Coef; 5]>, Vec<T>> {
        BiquadRealState::new(biquad_coefs::<T::Coef>(), vec![T::default(); 8]).expect("biquad_real")
    }

    fn accuracy_of(&self) -> f64 {
        let want = biquad_model::<T::Coef>(self.input.iter().map(|v| v.as_f64()));
        let got: Vec<f64> = self.out.iter().map(|v| v.as_f64()).collect();
        snr_db(&want, &got)
    }
}

impl Kernel for BiquadRealK<f32> {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        let coefs = biquad_coefs::<f32>();
        let mut kfr = (which == Impl::Kfr).then(|| KfrBiquad::new(&coefs));
        let mut cmsis = (which == Impl::Cmsis).then(|| CmsisBiquad::df2t_f32(&coefs));
        for _ in 0..k {
            match which {
                Impl::Ours => biquad_real(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => biquad_real(&Scalar, &mut state, &self.input, &mut self.out),
                Impl::Kfr => kfr
                    .as_mut()
                    .and_then(Option::as_mut)
                    .expect("kfr")
                    .run(&self.input, &mut self.out),
                Impl::Cmsis => cmsis
                    .as_mut()
                    .and_then(Option::as_mut)
                    .expect("cmsis")
                    .run_f32(&self.input, &mut self.out),
                other => unreachable!("biquad_real has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        self.accuracy_of()
    }

    fn supports(&self, which: Impl) -> bool {
        let coefs = biquad_coefs::<f32>();
        self.entry.supports(
            which,
            KfrBiquad::new(&coefs).is_some(),
            CmsisBiquad::df2t_f32(&coefs).is_some(),
        )
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Kfr => describe_kfr(""),
            Impl::Cmsis => describe_cmsis("arm_biquad_cascade_df2T_f32"),
            _ => "sdrk",
        }
    }
}

impl Kernel for BiquadRealK<Q15> {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        let mut cmsis =
            (which == Impl::Cmsis).then(|| CmsisBiquad::df1_q15(&biquad_coefs::<i16>()));
        for _ in 0..k {
            match which {
                Impl::Ours => biquad_real(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => biquad_real(&Scalar, &mut state, &self.input, &mut self.out),
                Impl::Cmsis => cmsis
                    .as_mut()
                    .and_then(Option::as_mut)
                    .expect("cmsis")
                    .run_q15(q15_raw(&self.input), q15_raw_mut(&mut self.out)),
                other => unreachable!("biquad_real_q15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        self.accuracy_of()
    }

    fn supports(&self, which: Impl) -> bool {
        let cmsis = CmsisBiquad::df1_q15(&biquad_coefs::<i16>()).is_some();
        self.entry.supports(which, false, cmsis)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Cmsis => describe_cmsis("arm_biquad_cascade_df1_q15 (postShift 1, truncating)"),
            _ => "sdrk",
        }
    }
}

#[cfg(test)]
mod tests {
    //! The references must compute the filter we compare them with: each is checked against
    //! our `Reference` kernel on noise, over several calls (the state must carry over), when its
    //! library is linked (`SDRK_REFS_DIR`; without it the tests pass without checking).

    use sdrk_core::Reference;

    use super::super::f32s;
    use super::*;

    /// `input` filtered in three calls of uneven length by `f`.
    ///
    /// No call is shorter than the two sections: KFR 7.2.0 loses the state of its cascade on a
    /// call with fewer samples than sections (its look-ahead consumes the whole call in
    /// `begin_pass`, and `end_pass` then restores a state that was never saved; measured here:
    /// 38.8 dB against the reference with a call of one sample). The measurements call it with
    /// 64 samples and more.
    fn in_parts<T: Copy + Default>(input: &[T], mut f: impl FnMut(&[T], &mut [T])) -> Vec<T> {
        let mut out = vec![T::default(); input.len()];
        let cuts = [0, 7, 1000, input.len()];
        for w in cuts.windows(2) {
            f(&input[w[0]..w[1]], &mut out[w[0]..w[1]]);
        }
        out
    }

    fn noise_real(n: usize) -> Vec<f32> {
        let mut rng = Pcg32::new(7);
        (0..n).map(|_| rng.unit() * 0.3).collect()
    }

    fn reference_real_f32(x: &[f32]) -> Vec<f32> {
        let mut want = vec![0.0f32; x.len()];
        let mut s = BiquadRealState::new(biquad_coefs::<f32>(), vec![0.0f32; 8]).expect("state");
        Reference
            .biquad_real(&mut s, x, &mut want)
            .expect("reference");
        want
    }

    #[test]
    fn kfr_computes_the_cascade() {
        let coefs = biquad_coefs::<f32>();
        if KfrBiquad::new(&coefs).is_none() {
            eprintln!("KFR is not linked; skipped");
            return;
        }
        let x = noise_real(4096);
        let mut kfr = KfrBiquad::new(&coefs).expect("kfr");
        let got = in_parts(&x, |i, o| kfr.run(i, o));
        let snr = snr_db(&f32s(&reference_real_f32(&x)), &f32s(&got));
        assert!(snr > 120.0, "KFR against the reference: {snr} dB");
    }

    #[test]
    fn cmsis_f32_cascades_compute_the_cascade() {
        let coefs = biquad_coefs::<f32>();
        let Some(mut mono) = CmsisBiquad::df2t_f32(&coefs) else {
            eprintln!("CMSIS-DSP is not linked; skipped");
            return;
        };
        let x = noise_real(4096);
        let want = reference_real_f32(&x);
        let got = in_parts(&x, |i, o| mono.run_f32(i, o));
        let snr = snr_db(&f32s(&want), &f32s(&got));
        assert!(
            snr > 120.0,
            "CMSIS df2T_f32 against the reference: {snr} dB"
        );

        // The stereo cascade on C32 against our complex reference.
        let mut rng = Pcg32::new(8);
        let c: Vec<C32> = (0..4096)
            .map(|_| C32::new(rng.unit() * 0.3, rng.unit() * 0.3))
            .collect();
        let mut want = vec![C32::default(); c.len()];
        let mut s = BiquadState::new(coefs.clone(), vec![C32::default(); 8]).expect("state");
        Reference.biquad(&mut s, &c, &mut want).expect("reference");
        let mut stereo = CmsisBiquad::stereo_df2t_f32(&coefs).expect("stereo");
        let got = in_parts(&c, |i, o| stereo.run_stereo(c32_pairs_ref(i), c32_pairs(o)));
        let snr = snr_db(&c32s(&want), &c32s(&got));
        assert!(
            snr > 120.0,
            "CMSIS stereo_df2T_f32 against the reference: {snr} dB"
        );
    }

    #[test]
    fn cmsis_q15_cascade_computes_the_cascade_with_truncation() {
        let coefs = biquad_coefs::<i16>();
        let Some(mut cmsis) = CmsisBiquad::df1_q15(&coefs) else {
            eprintln!("CMSIS-DSP is not linked; skipped");
            return;
        };
        let mut rng = Pcg32::new(9);
        let x: Vec<Q15> = (0..4096)
            .map(|_| Q15((rng.unit() * 0.3 * 32768.0) as i16))
            .collect();
        let mut want = vec![Q15(0); x.len()];
        let mut s = BiquadRealState::new(coefs.clone(), vec![Q15(0); 8]).expect("state");
        Reference
            .biquad_real(&mut s, &x, &mut want)
            .expect("reference");
        let got = in_parts(&x, |i, o| cmsis.run_q15(q15_raw(i), q15_raw_mut(o)));
        // CMSIS-DSP truncates where we round half up: the outputs differ by small amounts that
        // the recursion carries on, but they are the same filter.
        let as_f64 = |v: &[Q15]| v.iter().map(|q| f64::from(q.0)).collect::<Vec<_>>();
        let snr = snr_db(&as_f64(&want), &as_f64(&got));
        assert!(snr > 50.0, "CMSIS df1_q15 against the reference: {snr} dB");
        // A negated -2.0 does not exist in Q15.
        let mut bad = coefs;
        bad[0][3] = i16::MIN;
        assert!(CmsisBiquad::df1_q15(&bad).is_none());
    }

    #[test]
    fn the_model_matches_the_reference_kernel() {
        let x = noise_real(4096);
        let want = reference_real_f32(&x);
        let model = biquad_model::<f32>(x.iter().map(|v| f64::from(*v)));
        let snr = snr_db(&model, &f32s(&want));
        assert!(snr > 120.0, "model against the reference: {snr} dB");
    }
}
