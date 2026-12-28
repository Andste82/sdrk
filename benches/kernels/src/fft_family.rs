//! The entries of `fft` and `rfft`.

use std::hint::black_box;
use std::sync::Arc;

use cref_sys::cmsis_dsp::{CmsisCfftF32, CmsisCfftQ15, CmsisRfftFastF32};
use cref_sys::{Fftw, FftwR2c, KissFft16, Ne10Int16};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;
use sdrk_core::Reference;
use sdrk_kernels::kernels::fft::{Direction, Fft, FftPlan, RealFft, RealFftPlan, Scaling};
use sdrk_kernels::{C32, CQ15, ComplexSample, Q15, Scalar, Sdrk};

use super::{
    Aligned, Impl, Kernel, Pcg32, c32_pairs, c32s, cq15_as_c32, cq15_pairs, cq15_pairs_mut, cq15s,
    describe_cmsis, noise_c32, snr_db,
};

#[inline(never)]
fn fft<T: ComplexSample, B: Fft<T>>(
    backend: &B,
    plan: &FftPlan<T, Vec<T>>,
    data: &mut [T],
    scaling: Scaling,
) {
    let _ = black_box(backend.fft(plan, data, Direction::Forward, scaling));
}

/// The C32 FFT, forward, unscaled. Every call first restores the input (the transform is in
/// place and unnormalised, so the values would otherwise grow until they overflow); xtask
/// subtracts the count of [`Impl::Restore`]. FFTW out of place reads the restored buffer too,
/// so that the subtraction is the same for every implementation.
pub(crate) struct FftK {
    input: Aligned<C32>,
    data: Aligned<C32>,
    /// The output of FFTW out of place.
    out: Aligned<C32>,
    scratch: Vec<Complex32>,
    plan: FftPlan<C32, Vec<C32>>,
    rustfft: Arc<dyn rustfft::Fft<f32>>,
    fftw: Option<Fftw>,
    fftw_in_place: Option<Fftw>,
    /// CMSIS-DSP's `arm_cfft_f32` (generic C), the scalar reference of the scalar entries.
    cmsis: Option<CmsisCfftF32>,
}

impl FftK {
    pub(crate) fn new(rng: &mut Pcg32, n: usize) -> Self {
        let input = noise_c32(rng, n, 0.5, 0);
        let mut data = Aligned::<C32>::new(n);
        data.copy_from_slice(&input);
        let rustfft = FftPlanner::<f32>::new().plan_fft_forward(n);
        let scratch = vec![Complex32::new(0.0, 0.0); rustfft.get_inplace_scratch_len()];
        let plan = FftPlan::new(n, vec![C32::default(); n / 2]).expect("plan");
        let mut out = Aligned::<C32>::new(n);
        let fftw = Fftw::out_of_place(c32_pairs(&mut data), c32_pairs(&mut out));
        let fftw_in_place = Fftw::in_place(c32_pairs(&mut data));
        FftK {
            input,
            data,
            out,
            scratch,
            plan,
            rustfft,
            fftw,
            fftw_in_place,
            cmsis: CmsisCfftF32::new(n),
        }
    }
}

impl Kernel for FftK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            self.data.copy_from_slice(&self.input);
            match which {
                Impl::Restore => {}
                Impl::Ours => fft(&Sdrk, &self.plan, &mut self.data, Scaling::Default),
                Impl::Scalar => fft(&Scalar, &self.plan, &mut self.data, Scaling::Default),
                // `C32` is rustfft's `Complex32` (both are num-complex).
                Impl::RustFft => self
                    .rustfft
                    .process_with_scratch(&mut self.data, &mut self.scratch),
                Impl::Fftw => {
                    if let Some(fftw) = &mut self.fftw {
                        // SAFETY: `data` and `out` are the buffers the plan was made for.
                        unsafe {
                            fftw.forward_to(c32_pairs(&mut self.data), c32_pairs(&mut self.out));
                        }
                    }
                }
                Impl::FftwInPlace => {
                    if let Some(fftw) = &mut self.fftw_in_place {
                        // SAFETY: `data` is the buffer the plan was made for.
                        unsafe { fftw.forward(c32_pairs(&mut self.data)) };
                    }
                }
                Impl::Cmsis => {
                    if let Some(cmsis) = &self.cmsis {
                        cmsis.forward(c32_pairs(&mut self.data));
                    }
                }
                other => unreachable!("fft has no {other:?}"),
            }
            black_box(&self.data);
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let mut want = vec![C32::default(); self.input.len()];
        let _ = Reference.dft(&self.input, &mut want, Direction::Forward, Scaling::Default);
        let got = if which == Impl::Fftw {
            &self.out
        } else {
            &self.data
        };
        snr_db(&c32s(&want), &c32s(got))
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours | Impl::Scalar | Impl::RustFft | Impl::Restore => true,
            Impl::Fftw => self.fftw.is_some(),
            Impl::FftwInPlace => self.fftw_in_place.is_some(),
            Impl::Cmsis => self.cmsis.is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::RustFft => "rustfft (FftPlanner, forward, in place)",
            Impl::Fftw => "FFTW (fftwf_plan_dft_1d, FFTW_ESTIMATE, forward, out of place)",
            Impl::FftwInPlace => "FFTW (fftwf_plan_dft_1d, FFTW_ESTIMATE, forward, in place)",
            Impl::Cmsis => describe_cmsis("arm_cfft_f32 (forward, in place, bit reversal)"),
            Impl::Restore => "restore of the input",
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// `rfft` of `N` real samples (`N / 2 + 1` bins) against rustfft's real-input planner
/// (`realfft`, forward, out of place) and FFTW's real-input transform (out of place, into `out`).
/// realfft uses its input as scratch, so every call of every implementation restores the input
/// buffer first, and xtask subtracts the count of [`Impl::Restore`].
pub(crate) struct RfftK {
    input: Aligned<f32>,
    data: Aligned<f32>,
    out: Aligned<C32>,
    scratch: Vec<C32>,
    plan: RealFftPlan<Vec<C32>, Vec<C32>>,
    realfft: Arc<dyn realfft::RealToComplex<f32>>,
    realfft_out: Vec<Complex32>,
    realfft_scratch: Vec<Complex32>,
    fftw: Option<FftwR2c>,
    /// CMSIS-DSP's `arm_rfft_fast_f32` (generic C) and its packed output.
    cmsis: Option<CmsisRfftFastF32>,
    cmsis_out: Vec<f32>,
}

impl RfftK {
    pub(crate) fn new(rng: &mut Pcg32, n: usize) -> Self {
        let mut input = Aligned::<f32>::new(n);
        for x in input.iter_mut() {
            *x = rng.unit() * 0.5;
        }
        let mut data = Aligned::<f32>::new(n);
        data.copy_from_slice(&input);
        let realfft = realfft::RealFftPlanner::<f32>::new().plan_fft_forward(n);
        let mut out = Aligned::<C32>::new(n / 2 + 1);
        let fftw = FftwR2c::new(&mut data, c32_pairs(&mut out));
        RfftK {
            input,
            data,
            out,
            scratch: vec![C32::default(); n / 2],
            plan: RealFftPlan::new(n, vec![C32::default(); n / 4], vec![C32::default(); n / 2])
                .expect("plan"),
            realfft_out: realfft.make_output_vec(),
            realfft_scratch: realfft.make_scratch_vec(),
            realfft,
            fftw,
            cmsis: CmsisRfftFastF32::new(n),
            cmsis_out: vec![0.0; n],
        }
    }
}

#[inline(never)]
fn rfft<B: RealFft>(
    backend: &B,
    plan: &RealFftPlan<Vec<C32>, Vec<C32>>,
    input: &[f32],
    out: &mut [C32],
    scratch: &mut [C32],
) {
    let _ = black_box(backend.rfft(plan, black_box(input), out, scratch));
}

impl Kernel for RfftK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            self.data.copy_from_slice(&self.input);
            match which {
                Impl::Restore => {}
                Impl::Ours => rfft(
                    &Sdrk,
                    &self.plan,
                    &self.data,
                    &mut self.out,
                    &mut self.scratch,
                ),
                Impl::Scalar => rfft(
                    &Scalar,
                    &self.plan,
                    &self.data,
                    &mut self.out,
                    &mut self.scratch,
                ),
                Impl::RustFft => {
                    let _ = self.realfft.process_with_scratch(
                        &mut self.data,
                        &mut self.realfft_out,
                        &mut self.realfft_scratch,
                    );
                }
                Impl::Fftw => {
                    if let Some(fftw) = &mut self.fftw {
                        // SAFETY: `data` and `out` are the buffers the plan was made for.
                        unsafe { fftw.forward(&mut self.data, c32_pairs(&mut self.out)) };
                    }
                }
                Impl::Cmsis => {
                    if let Some(cmsis) = &mut self.cmsis {
                        cmsis.forward(&mut self.data, &mut self.cmsis_out);
                    }
                }
                other => unreachable!("rfft has no {other:?}"),
            }
            black_box(&self.data);
            black_box(&self.out);
            black_box(&self.realfft_out);
            black_box(&self.cmsis_out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let mut want = vec![C32::default(); self.out.len()];
        let mut scratch = vec![C32::default(); self.scratch.len()];
        let _ = Reference.rfft(&self.plan, &self.input, &mut want, &mut scratch);
        let got: Vec<C32> = if which == Impl::RustFft {
            self.realfft_out
                .iter()
                .map(|v| C32::new(v.re, v.im))
                .collect()
        } else if which == Impl::Cmsis {
            // CMSIS-DSP packs X[0] and X[N/2] (both real) into the first pair.
            let p = &self.cmsis_out;
            let mut bins = vec![C32::new(p[0], 0.0)];
            let (pairs, _) = p[2..].as_chunks::<2>();
            bins.extend(pairs.iter().map(|c| C32::new(c[0], c[1])));
            bins.push(C32::new(p[1], 0.0));
            bins
        } else {
            self.out.to_vec()
        };
        snr_db(&c32s(&want), &c32s(&got))
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours | Impl::Scalar | Impl::RustFft | Impl::Restore => true,
            Impl::Fftw => self.fftw.is_some(),
            Impl::Cmsis => self.cmsis.is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::RustFft => "realfft on rustfft (RealFftPlanner, forward, out of place)",
            Impl::Cmsis => describe_cmsis("arm_rfft_fast_f32 (forward, packed output)"),
            Impl::Fftw => "FFTW (fftwf_plan_dft_r2c_1d, FFTW_ESTIMATE, forward, out of place)",
            Impl::Restore => "restore of the input",
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// The CQ15 FFT, forward, with `BlockFloat` or `Default` (`X[k] / N`) scaling. As [`FftK`],
/// every call restores the input first. KissFFT and Ne10 transform out of place from the
/// restored buffer and always scale by 1/N.
pub(crate) struct FftQ15K {
    input: Aligned<CQ15>,
    data: Aligned<CQ15>,
    out: Aligned<CQ15>,
    scaling: Scaling,
    plan: FftPlan<CQ15, Vec<CQ15>>,
    kiss: Option<KissFft16>,
    ne10: Option<Ne10Int16>,
    /// CMSIS-DSP's `arm_cfft_q15` (generic C): fixed `1/N` scaling with truncating shifts.
    cmsis: Option<CmsisCfftQ15>,
}

impl FftQ15K {
    /// Noise of `(unit * amplitude) as i16` per component: 8000 as before the comparisons
    /// existed, or 32767 for full scale, whose corners reach a magnitude of `sqrt 2` (CS8, CU8
    /// and CS16 data converted at full scale), beyond the range of the plain plan of fixed
    /// scaling.
    pub(crate) fn new(rng: &mut Pcg32, n: usize, scaling: Scaling, amplitude: f32) -> Self {
        let mut input = Aligned::<CQ15>::new(n);
        for s in input.iter_mut() {
            *s = CQ15 {
                re: Q15((rng.unit() * amplitude) as i16),
                im: Q15((rng.unit() * amplitude) as i16),
            };
        }
        let mut data = Aligned::<CQ15>::new(n);
        data.copy_from_slice(&input);
        FftQ15K {
            input,
            data,
            out: Aligned::new(n),
            scaling,
            plan: FftPlan::new(n, vec![CQ15::default(); n / 2]).expect("plan"),
            kiss: KissFft16::new(n),
            ne10: Ne10Int16::new(n),
            cmsis: CmsisCfftQ15::new(n),
        }
    }

    /// One transform of `which` with the restored input; returns the result in Q15 units of
    /// the unscaled DFT.
    fn transform(&mut self, which: Impl) -> Vec<f64> {
        self.data.copy_from_slice(&self.input);
        let n = self.input.len() as f64;
        match which {
            Impl::Ours | Impl::Scalar => {
                let scale = if which == Impl::Ours {
                    Sdrk.fft(&self.plan, &mut self.data, Direction::Forward, self.scaling)
                } else {
                    Scalar.fft(&self.plan, &mut self.data, Direction::Forward, self.scaling)
                }
                .expect("fft");
                let unit = match self.scaling {
                    Scaling::BlockFloat => 2f64.powi(scale.exponent),
                    _ => n,
                };
                cq15s(&self.data, unit)
            }
            Impl::KissFft | Impl::Ne10 => {
                self.run(which, 1);
                cq15s(&self.out, n)
            }
            Impl::Cmsis => {
                self.run(which, 1);
                cq15s(&self.data, n)
            }
            other => unreachable!("fft_cq15 has no {other:?}"),
        }
    }
}

impl Kernel for FftQ15K {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            self.data.copy_from_slice(&self.input);
            match which {
                Impl::Restore => {}
                Impl::Ours => fft(&Sdrk, &self.plan, &mut self.data, self.scaling),
                Impl::Scalar => fft(&Scalar, &self.plan, &mut self.data, self.scaling),
                Impl::KissFft => {
                    if let Some(kiss) = &mut self.kiss {
                        kiss.forward(cq15_pairs(&self.data), cq15_pairs_mut(&mut self.out));
                    }
                }
                Impl::Ne10 => {
                    if let Some(ne10) = &mut self.ne10 {
                        ne10.forward(
                            cq15_pairs_mut(&mut self.data),
                            cq15_pairs_mut(&mut self.out),
                        );
                    }
                }
                Impl::Cmsis => {
                    if let Some(cmsis) = &self.cmsis {
                        cmsis.forward(cq15_pairs_mut(&mut self.data));
                    }
                }
                other => unreachable!("fft_cq15 has no {other:?}"),
            }
            black_box(&self.data);
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        let got = self.transform(which);
        // The exact DFT: the integer input is exact in C32, and the f64 DFT rounded to f32 is
        // far more accurate than any 16-bit transform.
        let input = cq15_as_c32(&self.input);
        let mut want = vec![C32::default(); input.len()];
        let _ = Reference.dft(&input, &mut want, Direction::Forward, Scaling::Default);
        snr_db(&c32s(&want), &got)
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours | Impl::Scalar | Impl::Restore => true,
            Impl::KissFft => self.kiss.is_some(),
            Impl::Ne10 => self.ne10.is_some(),
            Impl::Cmsis => self.cmsis.is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::KissFft => "KissFFT FIXED_POINT=16 (kiss_fft, 1/N scaling, out of place)",
            Impl::Ne10 => "Ne10 ne10_fft_c2c_1d_int16_neon (1/N scaling, out of place)",
            Impl::Cmsis => describe_cmsis(
                "arm_cfft_q15 (forward, in place, bit reversal, 1/N scaling with truncating shifts)",
            ),
            Impl::Restore => "restore of the input",
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}
