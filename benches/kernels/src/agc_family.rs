//! The entries of `squelch` and `agc`.

use std::hint::black_box;

use cref_sys::{GrAgcCc, GrPwrSquelchCc};
use sdrk_core::Reference;
use sdrk_kernels::kernels::agc::{Agc, AgcState};
use sdrk_kernels::kernels::squelch::{Squelch, SquelchState};
use sdrk_kernels::{C32, CQ15, ComplexSample, Rate, Scalar, Sdrk};

use super::{
    Aligned, Impl, Kernel, Layout, Pcg32, SquelchSample, c32_pairs, c32_pairs_ref, c32s, cq15s,
    snr_db,
};

/// `squelch` (not accelerated: the scalar at every level). `C32` is compared with the
/// `pwr_squelch_cc` loop of GNU Radio, `CQ15` (no counterpart in GNU Radio) with our scalar
/// (`info`). The input is noise with a loud burst in the middle third, so the gate opens and
/// closes once per call.
pub(crate) struct SquelchK<T: ComplexSample> {
    input: Aligned<T>,
    out: Aligned<T>,
}

impl<T: SquelchSample> SquelchK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let mut input = Aligned::<T>::skewed(layout.n, layout.skew(core::mem::size_of::<T>()));
        let n = layout.n;
        for (i, s) in input.iter_mut().enumerate() {
            let loud = i >= n / 3 && i < 2 * n / 3;
            *s = T::noise(rng, if loud { 0.1 } else { 0.0005 });
        }
        SquelchK {
            input,
            out: Aligned::skewed(layout.n, layout.skew(core::mem::size_of::<T>())),
        }
    }

    fn state() -> SquelchState<T> {
        SquelchState::new(-40.0, 3.0, 0.002, Rate::hz(48_000).expect("rate")).expect("squelch")
    }
}

#[inline(never)]
fn squelch<T: ComplexSample, B: Squelch<T>>(
    backend: &B,
    state: &mut SquelchState<T>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.squelch(state, black_box(input), out));
}

/// `alpha = 1 - exp(-1 / (fs tau))` of [`SquelchK::state`] (48 kHz, 2 ms) in f64, as GNU
/// Radio takes it.
fn gr_squelch_alpha() -> f64 {
    1.0 - (-1.0 / (48_000.0 * 0.002f64)).exp()
}

/// The `pwr_squelch_cc` of GNU Radio with the parameters of the measurement: the open level of
/// [`SquelchK::state`] as its threshold (it has no hysteresis), the same smoothing coefficient,
/// no ramp and no gating (zeros while muted, as ours).
fn gr_squelch() -> Option<GrPwrSquelchCc> {
    GrPwrSquelchCc::new(-40.0, gr_squelch_alpha(), 0, false)
}

/// The f64 model of the `pwr_squelch_cc` loop, the accuracy reference of [`Impl::GnuRadio`]:
/// the power in f64, the average in f64, open while it is at or above the threshold.
fn gr_squelch_model(input: &[C32]) -> Vec<C32> {
    let alpha = gr_squelch_alpha();
    let threshold = 10f64.powf(-40.0 / 10.0);
    let mut pwr = 0.0f64;
    input
        .iter()
        .map(|x| {
            let q = f64::from(x.re) * f64::from(x.re) + f64::from(x.im) * f64::from(x.im);
            pwr = alpha * q + (1.0 - alpha) * pwr;
            if pwr < threshold {
                C32::new(0.0, 0.0)
            } else {
                *x
            }
        })
        .collect()
}

impl Kernel for SquelchK<C32> {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        let mut gr = gr_squelch();
        for _ in 0..k {
            match which {
                Impl::Ours => squelch(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => squelch(&Scalar, &mut state, &self.input, &mut self.out),
                Impl::GnuRadio => {
                    let written = gr
                        .as_mut()
                        .expect("gnuradio")
                        .work(c32_pairs_ref(&self.input), c32_pairs(&mut self.out));
                    debug_assert_eq!(written, self.input.len());
                }
                other => unreachable!("squelch has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let want = if which == Impl::GnuRadio {
            gr_squelch_model(&self.input)
        } else {
            let mut want = vec![C32::default(); self.input.len()];
            let _ = Reference.squelch(&mut Self::state(), &self.input, &mut want);
            want
        };
        snr_db(&c32s(&want), &c32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours | Impl::Scalar => true,
            Impl::GnuRadio => gr_squelch().is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::GnuRadio => {
                "GNU Radio pwr_squelch_cc (squelch_base_cc_impl.cc of gr-analog, generic compiler flags)"
            }
            _ => "sdrk",
        }
    }
}

impl Kernel for SquelchK<CQ15> {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        for _ in 0..k {
            match which {
                Impl::Ours => squelch(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => squelch(&Scalar, &mut state, &self.input, &mut self.out),
                other => unreachable!("squelch_cq15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let mut want = vec![CQ15::default(); self.input.len()];
        let _ = Reference.squelch(&mut Self::state(), &self.input, &mut want);
        snr_db(&cq15s(&want, 1.0), &cq15s(&self.out, 1.0))
    }

    fn supports(&self, which: Impl) -> bool {
        matches!(which, Impl::Ours | Impl::Scalar)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// `agc`: `C32` against the `agc_cc` loop of GNU Radio, our kernel (`agc`) and our scalar
/// (`agc_scalar`, the same input); `CQ15` has no established library and is compared with
/// our scalar (not accelerated, so the entries are `info`). The input is noise whose
/// amplitude steps from 0.01 to 0.3 to 0.003 in thirds, so the gain moves in both directions
/// within a call.
pub(crate) struct AgcK<T: ComplexSample> {
    input: Aligned<T>,
    out: Aligned<T>,
    /// The entry: `agc_scalar`.
    scalar_entry: bool,
}

impl<T: SquelchSample> AgcK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, scalar_entry: bool) -> Self {
        let n = layout.n;
        let mut input = Aligned::<T>::skewed(n, layout.skew(core::mem::size_of::<T>()));
        for (i, s) in input.iter_mut().enumerate() {
            let amplitude = [0.01, 0.3, 0.003][(3 * i / n).min(2)];
            *s = T::noise(rng, amplitude);
        }
        AgcK {
            input,
            out: Aligned::skewed(n, layout.skew(core::mem::size_of::<T>())),
            scalar_entry,
        }
    }

    fn state() -> AgcState<T> {
        AgcState::new(
            0.5,
            0.005,
            0.05,
            -20.0,
            60.0,
            0.0,
            Rate::hz(48_000).expect("rate"),
        )
        .expect("agc")
    }
}

#[inline(never)]
fn agc<T: ComplexSample, B: Agc<T>>(
    backend: &B,
    state: &mut AgcState<T>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.agc(state, black_box(input), out));
}

/// The `agc_cc` of GNU Radio with the parameters of the measurement: rate, reference, initial
/// gain and maximum gain (additive, so the rate is not the one of our `AgcState`; the
/// instruction count of its loop does not depend on the values).
fn gr_agc() -> Option<GrAgcCc> {
    GrAgcCc::new(1e-3, 0.5, 1.0, 1000.0)
}

/// The f64 model of the `agc_cc` loop, the accuracy reference of [`Impl::GnuRadio`].
fn gr_agc_model(input: &[C32]) -> Vec<C32> {
    let (rate, reference, max_gain) = (1e-3f64, 0.5f64, 1000.0f64);
    let mut gain = 1.0f64;
    let mut out = Vec::with_capacity(input.len());
    for x in input {
        let (re, im) = (f64::from(x.re) * gain, f64::from(x.im) * gain);
        gain += rate * (reference - (re * re + im * im).sqrt());
        if gain > max_gain {
            gain = max_gain;
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a model value rounded to f32"
        )]
        out.push(C32::new(re as f32, im as f32));
    }
    out
}

impl Kernel for AgcK<C32> {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        let mut gr = gr_agc();
        for _ in 0..k {
            match which {
                Impl::Ours => agc(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => agc(&Scalar, &mut state, &self.input, &mut self.out),
                Impl::GnuRadio => gr
                    .as_mut()
                    .expect("gnuradio")
                    .scale_n(c32_pairs_ref(&self.input), c32_pairs(&mut self.out)),
                other => unreachable!("agc has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let want = if which == Impl::GnuRadio {
            gr_agc_model(&self.input)
        } else {
            let mut want = vec![C32::default(); self.input.len()];
            let _ = Reference.agc(&mut Self::state(), &self.input, &mut want);
            want
        };
        snr_db(&c32s(&want), &c32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours => !self.scalar_entry,
            Impl::Scalar => true,
            Impl::GnuRadio => gr_agc().is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::GnuRadio => "GNU Radio agc_cc (agc.h of gr-analog, generic compiler flags)",
            _ => "sdrk",
        }
    }
}

impl Kernel for AgcK<CQ15> {
    fn run(&mut self, which: Impl, k: usize) {
        let mut state = Self::state();
        for _ in 0..k {
            match which {
                Impl::Ours => agc(&Sdrk, &mut state, &self.input, &mut self.out),
                Impl::Scalar => agc(&Scalar, &mut state, &self.input, &mut self.out),
                other => unreachable!("agc_cq15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let mut want = vec![CQ15::default(); self.input.len()];
        let _ = Reference.agc(&mut Self::state(), &self.input, &mut want);
        snr_db(&cq15s(&want, 1.0), &cq15s(&self.out, 1.0))
    }

    fn supports(&self, which: Impl) -> bool {
        matches!(which, Impl::Ours | Impl::Scalar)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}
