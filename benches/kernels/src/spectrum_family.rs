//! The entries of `mag_sq`, `mag`, `window` and `power_db`, and the blocks that read spectrum
//! frames.
//!
//! | entry | measured | gate | unit of a "sample" |
//! | --- | --- | --- | --- |
//! | `spectrum_reduce_block` | the block, `fft_size` 1024 to `bins` 1000 | none (`info`) | one input bin |
//! | `spectrum_hold_block` | the block, `fft_size` 1024 | none (`info`) | one input bin |
//! | `spectrum_smooth_block` | the block, `fft_size` 1024, `alpha` 0.2 | none (`info`) | one input bin |
//! | `noise_floor_block` | the block, `fft_size` 1024, the defaults | none (`info`) | one input bin |
//! | `emission_detect_block` | the block, `fft_size` 1024, the defaults, room for every packet of a frame | none (`info`) | one input bin |
//!
//! A call of the blocks takes one frame; an entry makes four calls on four frames of dB values
//! from -60 to 0, 4096 input bins, the state carried across the calls. No library has the
//! blocks. `spectrum_reduce_block` and `spectrum_hold_block` pick values, so their accuracy is
//! exact (999) or wrong (0); `spectrum_smooth_block` is the SNR of four frames from a cleared
//! state against the average in `f64`. `noise_floor_block` and `emission_detect_block` read
//! frames of noise averaged over 64 windows with four tones and a QPSK: the SNR of the floor
//! against the noise level of the input, and whether the five emissions are found with their
//! centres within half a bin (999 or 0).

use std::hint::black_box;

use sdrk_blocks::{
    ArenaStorage, Block, Frame, FrameIn, FrameMeta, FrameOut, SpectrumHoldBlock,
    SpectrumHoldConfig, SpectrumReduceBlock, SpectrumReduceConfig, SpectrumSmoothBlock,
    SpectrumSmoothConfig,
};
use sdrk_kernels::Rate;

use sdrk_kernels::kernels::spectrum::{Mag, MagSq, PowerDb, Window};
use sdrk_kernels::{C32, CQ15, ComplexSample, Q15, Scalar, Sdrk};
use volk_sys::lv_16sc_t;

use super::{
    Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32, c32_floats, c32_floats_mut, c32_pairs,
    c32_pairs_ref, c32s, cq15_pairs, cq15_pairs_mut, cq15_shorts, cq15s, describe_cmsis,
    describe_kfr_ops, describe_sleef, f32s, kfr_supports, noise_c32, noise_cq15, q15_raw,
    q15_raw_mut, snr_db,
};

/// Whether a spectrum entry (`mag_sq`, `mag`, `window`, `power_db`) runs `which`: the SIMD
/// entry our kernel, our scalar and its library (`simd_ref`, VOLK), the `<kernel>_scalar`
/// entry our scalar and CMSIS-DSP's generic C.
fn spectrum_supports(entry: BiquadEntry, which: Impl, simd_ref: bool) -> bool {
    match (entry, which) {
        (_, Impl::Scalar) | (BiquadEntry::Simd, Impl::Ours) => true,
        (BiquadEntry::Simd, Impl::Volk) => simd_ref,
        (BiquadEntry::Scalar, Impl::Cmsis) => cref_sys::cmsis_dsp::AVAILABLE,
        _ => false,
    }
}

#[inline(never)]
fn mag_sq<T: ComplexSample, B: MagSq<T>>(backend: &B, input: &[T], out: &mut [T::Real]) {
    let _ = black_box(backend.mag_sq(black_box(input), out));
}

/// `mag_sq` of C32 samples: the SIMD entry against `volk_32fc_magnitude_squared_32f`, the
/// scalar entry against `arm_cmplx_mag_squared_f32` (the same work).
pub(crate) struct MagSqK {
    input: Aligned<C32>,
    out: Aligned<f32>,
    entry: BiquadEntry,
}

impl MagSqK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        MagSqK {
            input: noise_c32(rng, layout.n, 0.9, layout.skew(8)),
            out: Aligned::skewed(layout.n, layout.skew(4)),
            entry,
        }
    }
}

impl Kernel for MagSqK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => mag_sq(&Sdrk, &self.input, &mut self.out),
                Impl::Scalar => mag_sq(&Scalar, &self.input, &mut self.out),
                // SAFETY: input and output hold `n` elements.
                Impl::Volk => unsafe {
                    volk_sys::volk_32fc_magnitude_squared_32f(
                        self.out.as_mut_ptr(),
                        self.input.as_ptr().cast(),
                        self.input.len() as u32,
                    );
                },
                Impl::Cmsis => cref_sys::cmsis_dsp::cmplx_mag_squared_f32(
                    c32_pairs_ref(&self.input),
                    &mut self.out,
                ),
                // KFR's `cabssqr` of the level.
                Impl::Kfr => cref_sys::kfr_ops::mag_sq(c32_floats(&self.input), &mut self.out),
                other => unreachable!("mag_sq has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let want: Vec<f64> = self
            .input
            .iter()
            .map(|v| f64::from(v.re).powi(2) + f64::from(v.im).powi(2))
            .collect();
        snr_db(&want, &f32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return self.entry == BiquadEntry::Simd && cref_sys::kfr_ops::AVAILABLE;
        }
        spectrum_supports(self.entry, which, volk_sys::AVAILABLE)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_ops("cabssqr(c)"),
            Impl::Volk => "volk_32fc_magnitude_squared_32f",
            Impl::Cmsis => describe_cmsis("arm_cmplx_mag_squared_f32"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        &["volk_32fc_magnitude_squared_32f"]
    }
}

/// `mag_sq` of CQ15 samples into Q15 (VOLK has no squared 16-bit magnitude: the SIMD entry is
/// compared with our scalar). The scalar entry is compared with `arm_cmplx_mag_squared_q15`,
/// which returns Q3.13 (each square shifted right by 17, truncating; scaled by 4 for the
/// accuracy).
pub(crate) struct MagSqQ15K {
    input: Aligned<CQ15>,
    out: Aligned<Q15>,
    entry: BiquadEntry,
}

impl MagSqQ15K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        MagSqQ15K {
            input: noise_cq15(rng, layout.n, 23_000.0, layout.skew(4)),
            out: Aligned::skewed(layout.n, layout.skew(2)),
            entry,
        }
    }
}

impl Kernel for MagSqQ15K {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => mag_sq(&Sdrk, &self.input, &mut self.out),
                Impl::Scalar => mag_sq(&Scalar, &self.input, &mut self.out),
                Impl::Cmsis => cref_sys::cmsis_dsp::cmplx_mag_squared_q15(
                    cq15_pairs(&self.input),
                    q15_raw_mut(&mut self.out),
                ),
                other => unreachable!("mag_sq_q15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        // The unquantised power in Q15 units of the output.
        let want: Vec<f64> = self
            .input
            .iter()
            .map(|v| (f64::from(v.re.0).powi(2) + f64::from(v.im.0).powi(2)) / 32768.0)
            .collect();
        // CMSIS-DSP's Q3.13 in Q15 units.
        let unit = if which == Impl::Cmsis { 4.0 } else { 1.0 };
        let got: Vec<f64> = self.out.iter().map(|q| f64::from(q.0) * unit).collect();
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        spectrum_supports(self.entry, which, false)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Cmsis => describe_cmsis("arm_cmplx_mag_squared_q15 (Q3.13, truncating)"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

#[inline(never)]
fn mag<T: ComplexSample, B: Mag<T>>(backend: &B, input: &[T], out: &mut [T::Real]) {
    let _ = black_box(backend.mag(black_box(input), out));
}

/// `mag` of C32 samples: the SIMD entry against `volk_32fc_magnitude_32f`, the scalar entry
/// against `arm_cmplx_mag_f32` (`sqrtf` of the sum, the same work).
pub(crate) struct MagK {
    input: Aligned<C32>,
    out: Aligned<f32>,
    entry: BiquadEntry,
}

impl MagK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        MagK {
            input: noise_c32(rng, layout.n, 0.9, layout.skew(8)),
            out: Aligned::skewed(layout.n, layout.skew(4)),
            entry,
        }
    }
}

impl Kernel for MagK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => mag(&Sdrk, &self.input, &mut self.out),
                Impl::Scalar => mag(&Scalar, &self.input, &mut self.out),
                // SAFETY: input and output hold `n` elements.
                Impl::Volk => unsafe {
                    volk_sys::volk_32fc_magnitude_32f(
                        self.out.as_mut_ptr(),
                        self.input.as_ptr().cast(),
                        self.input.len() as u32,
                    );
                },
                Impl::Cmsis => {
                    cref_sys::cmsis_dsp::cmplx_mag_f32(c32_pairs_ref(&self.input), &mut self.out);
                }
                // KFR's `cabs(x)`.
                Impl::Kfr => {
                    cref_sys::kfr_ops::mag(
                        c32_pairs_ref(&self.input).as_flattened(),
                        &mut self.out,
                    );
                }
                other => unreachable!("mag has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let want: Vec<f64> = self
            .input
            .iter()
            .map(|v| f64::from(v.re).hypot(f64::from(v.im)))
            .collect();
        snr_db(&want, &f32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return kfr_supports(self.entry);
        }
        spectrum_supports(self.entry, which, volk_sys::AVAILABLE)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_ops("cabs(x)"),
            Impl::Volk => "volk_32fc_magnitude_32f",
            Impl::Cmsis => describe_cmsis("arm_cmplx_mag_f32"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        &["volk_32fc_magnitude_32f"]
    }
}

/// `mag` of CQ15 samples against `volk_16ic_magnitude_16i`. VOLK rounds differently (it scales
/// to float and back), so the accuracy rule compares the SNR of both against the unrounded
/// magnitude. The scalar entry is compared with `arm_cmplx_mag_q15`, which returns Q2.14 from
/// its own Q31 square root (scaled by 2 for the accuracy).
pub(crate) struct MagQ15K {
    input: Aligned<CQ15>,
    out: Aligned<Q15>,
    entry: BiquadEntry,
}

impl MagQ15K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        MagQ15K {
            input: noise_cq15(rng, layout.n, 23_000.0, layout.skew(4)),
            out: Aligned::skewed(layout.n, layout.skew(2)),
            entry,
        }
    }
}

impl Kernel for MagQ15K {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => mag(&Sdrk, &self.input, &mut self.out),
                Impl::Scalar => mag(&Scalar, &self.input, &mut self.out),
                // SAFETY: input and output hold `n` elements; `CQ15` and `lv_16sc_t` are two
                // `i16` each, real part first.
                Impl::Volk => unsafe {
                    volk_sys::volk_16ic_magnitude_16i(
                        self.out.as_mut_ptr().cast(),
                        self.input.as_ptr().cast::<lv_16sc_t>(),
                        self.input.len() as u32,
                    );
                },
                Impl::Cmsis => cref_sys::cmsis_dsp::cmplx_mag_q15(
                    cq15_pairs(&self.input),
                    q15_raw_mut(&mut self.out),
                ),
                // KFR's `round(sqrt(re^2 + im^2))` in `float` of the level.
                Impl::Kfr => {
                    cref_sys::kfr_ops::mag_i16(cq15_shorts(&self.input), q15_raw_mut(&mut self.out))
                }
                other => unreachable!("mag_q15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let want: Vec<f64> = self
            .input
            .iter()
            .map(|v| f64::from(v.re.0).hypot(f64::from(v.im.0)))
            .collect();
        // CMSIS-DSP's Q2.14 in Q15 units.
        let unit = if which == Impl::Cmsis { 2.0 } else { 1.0 };
        let got: Vec<f64> = self.out.iter().map(|q| f64::from(q.0) * unit).collect();
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return self.entry == BiquadEntry::Simd && cref_sys::kfr_ops::AVAILABLE;
        }
        spectrum_supports(self.entry, which, volk_sys::AVAILABLE)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => {
                describe_kfr_ops("round(sqrt(re^2 + im^2)) in float of complex<int16_t>, saturated")
            }
            Impl::Volk => "volk_16ic_magnitude_16i",
            Impl::Cmsis => describe_cmsis("arm_cmplx_mag_q15 (Q2.14, arm_sqrt_q31)"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        &["volk_16ic_magnitude_16i"]
    }
}

/// A periodic Hann window of `n` values, the typical weights of `window`.
fn hann(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
        .collect()
}

#[inline(never)]
fn window<T: ComplexSample, B: Window<T>>(backend: &B, input: &[T], out: &mut [T], w: &[T::Real]) {
    let _ = black_box(backend.window(black_box(input), out, black_box(w)));
}

/// `window` of C32 samples against `volk_32fc_32f_multiply_32fc` (a complex vector times a
/// real one, the same work; on wasm32 its generic protokernel).
/// The scalar entry is compared with `arm_cmplx_mult_real_f32` (the same work).
pub(crate) struct WindowK {
    input: Aligned<C32>,
    w: Aligned<f32>,
    out: Aligned<C32>,
    entry: BiquadEntry,
}

impl WindowK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut w = Aligned::<f32>::skewed(layout.n, layout.skew(4));
        for (d, v) in w.iter_mut().zip(hann(layout.n)) {
            *d = v as f32;
        }
        WindowK {
            input: noise_c32(rng, layout.n, 0.9, layout.skew(8)),
            w,
            out: Aligned::skewed(layout.n, layout.skew(8)),
            entry,
        }
    }
}

impl Kernel for WindowK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => window(&Sdrk, &self.input, &mut self.out, &self.w),
                Impl::Scalar => window(&Scalar, &self.input, &mut self.out, &self.w),
                // SAFETY: input, weights and output hold `n` elements.
                Impl::Volk => unsafe {
                    volk_sys::native::volk_32fc_32f_multiply_32fc(
                        self.out.as_mut_ptr().cast(),
                        self.input.as_ptr().cast(),
                        self.w.as_ptr(),
                        self.input.len() as u32,
                    );
                },
                Impl::Cmsis => cref_sys::cmsis_dsp::cmplx_mult_real_f32(
                    c32_pairs_ref(&self.input),
                    &self.w,
                    c32_pairs(&mut self.out),
                ),
                // KFR's complex-by-real product of the level.
                Impl::Kfr => cref_sys::kfr_ops::complex_mul_real(
                    c32_floats(&self.input),
                    &self.w,
                    c32_floats_mut(&mut self.out),
                ),
                other => unreachable!("window has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let want: Vec<f64> = self
            .input
            .iter()
            .zip(self.w.iter())
            .flat_map(|(x, &w)| {
                let w = f64::from(w);
                [f64::from(x.re) * w, f64::from(x.im) * w]
            })
            .collect();
        snr_db(&want, &c32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return self.entry == BiquadEntry::Simd && cref_sys::kfr_ops::AVAILABLE;
        }
        spectrum_supports(self.entry, which, volk_sys::FULL)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_ops("x * w on complex<float> times float"),
            Impl::Volk => "volk_32fc_32f_multiply_32fc",
            Impl::Cmsis => describe_cmsis("arm_cmplx_mult_real_f32"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if volk_sys::FULL {
            &["volk_32fc_32f_multiply_32fc"]
        } else {
            &[]
        }
    }
}

/// `window` of CQ15 samples with Q15 weights (no established library has a complex-by-real
/// Q15 multiply with the rounding of `q15_mul` on our levels: the SIMD entry is compared with
/// our scalar). The scalar entry is compared with `arm_cmplx_mult_real_q15` (the same
/// products, truncated instead of rounded).
pub(crate) struct WindowQ15K {
    input: Aligned<CQ15>,
    w: Aligned<Q15>,
    out: Aligned<CQ15>,
    entry: BiquadEntry,
}

impl WindowQ15K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut w = Aligned::<Q15>::skewed(layout.n, layout.skew(2));
        for (d, v) in w.iter_mut().zip(hann(layout.n)) {
            *d = Q15((v * 32767.0).round() as i16);
        }
        WindowQ15K {
            input: noise_cq15(rng, layout.n, 23_000.0, layout.skew(4)),
            w,
            out: Aligned::skewed(layout.n, layout.skew(4)),
            entry,
        }
    }
}

impl Kernel for WindowQ15K {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => window(&Sdrk, &self.input, &mut self.out, &self.w),
                Impl::Scalar => window(&Scalar, &self.input, &mut self.out, &self.w),
                Impl::Cmsis => cref_sys::cmsis_dsp::cmplx_mult_real_q15(
                    cq15_pairs(&self.input),
                    q15_raw(&self.w),
                    cq15_pairs_mut(&mut self.out),
                ),
                other => unreachable!("window_cq15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        // The unrounded products in Q15 units of the output.
        let want: Vec<f64> = self
            .input
            .iter()
            .zip(self.w.iter())
            .flat_map(|(x, w)| {
                let w = f64::from(w.0) / 32768.0;
                [f64::from(x.re.0) * w, f64::from(x.im.0) * w]
            })
            .collect();
        snr_db(&want, &cq15s(&self.out, 1.0))
    }

    fn supports(&self, which: Impl) -> bool {
        spectrum_supports(self.entry, which, false)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Cmsis => describe_cmsis("arm_cmplx_mult_real_q15 (truncating)"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

#[inline(never)]
fn power_db<T: sdrk_kernels::RealSample, B: PowerDb<T>>(backend: &B, input: &[T], out: &mut [f32]) {
    let _ = black_box(backend.power_db(black_box(input), out, black_box(POWER_DB_OFFSET)));
}

/// The offset of the `power_db` measurements in dB.
const POWER_DB_OFFSET: f32 = -3.0;

/// `x.len()` as the block length of a CMSIS-DSP call.
fn n_u32<T>(x: &[T]) -> u32 {
    u32::try_from(x.len()).expect("block too long")
}

/// The decibel steps after CMSIS-DSP's natural logarithm, in place: `arm_scale_f32` by
/// `10 / ln 10`, then the offset (a plain loop: the shim has no `arm_offset_f32`).
fn cmsis_db_scale(out: &mut [f32]) {
    let (input, dst) = (out.as_ptr(), out.as_mut_ptr());
    // SAFETY: `arm_scale_f32` is element-wise and works in place on the `n` values of `out`.
    unsafe {
        cref_sys::cmsis_dsp::ffi::arm_scale_f32(
            input,
            10.0 * std::f32::consts::LOG10_E,
            dst,
            n_u32(out),
        );
    }
    for v in out.iter_mut() {
        *v += POWER_DB_OFFSET;
    }
}

/// `power_db` with CMSIS-DSP (see [`PowerDbK`]): no floor (the measured powers are positive).
fn cmsis_power_db(input: &[f32], out: &mut [f32]) {
    cref_sys::cmsis_dsp::vlog_f32(input, out);
    cmsis_db_scale(out);
}

/// `10 log10(max(p, 1e-20)) + offset` in f64, the reference of the `power_db` accuracy.
fn power_db_model(p: f64) -> f64 {
    10.0 * p.max(1e-20).log10() + f64::from(POWER_DB_OFFSET)
}

/// `power_db` of f32 powers against VOLK's base-2 logarithm, scaled and offset with VOLK
/// (`volk_32f_log2_32f`, `volk_32f_s32f_multiply_32f` by `10 log10(2)`,
/// `volk_32f_s32f_add_32f`; the same work without the floor). The powers spread over 70 dB.
/// The scalar entry is compared with CMSIS-DSP's natural logarithm, scaled by `10 / ln 10`
/// (`arm_vlog_f32` in place, `arm_scale_f32`) and offset by a plain loop (the shim has no
/// `arm_offset_f32`); a polynomial of another accuracy class.
pub(crate) struct PowerDbK {
    input: Aligned<f32>,
    out: Aligned<f32>,
    entry: BiquadEntry,
}

impl PowerDbK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut input = Aligned::<f32>::skewed(layout.n, layout.skew(4));
        for p in input.iter_mut() {
            *p = 10f32.powf(3.5 * rng.unit() - 2.5);
        }
        PowerDbK {
            input,
            out: Aligned::skewed(layout.n, layout.skew(4)),
            entry,
        }
    }
}

impl Kernel for PowerDbK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => power_db(&Sdrk, &self.input, &mut self.out),
                Impl::Scalar => power_db(&Scalar, &self.input, &mut self.out),
                // SAFETY: input and output hold `n` elements; the last two calls work in place,
                // which VOLK allows for element-wise kernels.
                Impl::Volk => unsafe {
                    let n = self.input.len() as u32;
                    let out = self.out.as_mut_ptr();
                    volk_sys::native::volk_32f_log2_32f(out, self.input.as_ptr(), n);
                    volk_sys::native::volk_32f_s32f_multiply_32f(
                        out,
                        out,
                        10.0 * std::f32::consts::LOG10_2,
                        n,
                    );
                    volk_sys::native::volk_32f_s32f_add_32f(out, out, POWER_DB_OFFSET, n);
                },
                // KFR's `10 log10(x) + offset` of the level.
                Impl::Kfr => {
                    cref_sys::kfr_ops::power_db(&self.input, &mut self.out, POWER_DB_OFFSET)
                }
                // SLEEF's `log10f` of the level.
                Impl::Sleef => {
                    cref_sys::sleef::power_db(&self.input, &mut self.out, POWER_DB_OFFSET)
                }
                Impl::Cmsis => cmsis_power_db(&self.input, &mut self.out),
                other => unreachable!("power_db has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let want: Vec<f64> = self
            .input
            .iter()
            .map(|&p| power_db_model(f64::from(p)))
            .collect();
        snr_db(&want, &f32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return self.entry == BiquadEntry::Simd && cref_sys::kfr_ops::AVAILABLE;
        }
        if which == Impl::Sleef {
            return self.entry == BiquadEntry::Simd && cref_sys::sleef::AVAILABLE;
        }
        spectrum_supports(self.entry, which, volk_sys::FULL)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_ops("10 * log10(x) + offset"),
            Impl::Sleef => describe_sleef("log10f_u10 * 10 + offset"),
            Impl::Volk => "volk_32f_log2_32f + volk_32f_s32f_multiply_32f + volk_32f_s32f_add_32f",
            Impl::Cmsis => describe_cmsis("arm_vlog_f32 + arm_scale_f32 (+ offset loop)"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if volk_sys::FULL {
            &[
                "volk_32f_log2_32f",
                "volk_32f_s32f_multiply_32f",
                "volk_32f_s32f_add_32f",
            ]
        } else {
            &[]
        }
    }
}

/// `power_db` of Q15 powers (no established library: the SIMD entry is compared with our
/// scalar). The raw powers spread over 45 dB below full scale. The scalar entry is compared
/// with `arm_q15_to_float` followed by the CMSIS-DSP steps of [`PowerDbK`] (information: no
/// library converts Q15 powers to decibels).
pub(crate) struct PowerDbQ15K {
    input: Aligned<Q15>,
    out: Aligned<f32>,
    entry: BiquadEntry,
}

impl PowerDbQ15K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut input = Aligned::<Q15>::skewed(layout.n, layout.skew(2));
        for p in input.iter_mut() {
            *p = Q15((32767.0 * 10f32.powf(2.25 * rng.unit() - 2.25)) as i16);
        }
        PowerDbQ15K {
            input,
            out: Aligned::skewed(layout.n, layout.skew(4)),
            entry,
        }
    }
}

impl Kernel for PowerDbQ15K {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => power_db(&Sdrk, &self.input, &mut self.out),
                Impl::Scalar => power_db(&Scalar, &self.input, &mut self.out),
                Impl::Cmsis => {
                    cref_sys::cmsis_dsp::q15_to_float(q15_raw(&self.input), &mut self.out);
                    let (input, out) = (self.out.as_ptr(), self.out.as_mut_ptr());
                    // SAFETY: `arm_vlog_f32` is element-wise and works in place on the `n`
                    // values of the output.
                    unsafe { cref_sys::cmsis_dsp::ffi::arm_vlog_f32(input, out, n_u32(&self.out)) };
                    cmsis_db_scale(&mut self.out);
                }
                other => unreachable!("power_db_q15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let want: Vec<f64> = self
            .input
            .iter()
            .map(|p| power_db_model(f64::from(p.0) / 32768.0))
            .collect();
        snr_db(&want, &f32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        spectrum_supports(self.entry, which, false)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Cmsis => {
                describe_cmsis("arm_q15_to_float + arm_vlog_f32 + arm_scale_f32 (+ offset loop)")
            }
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// The frame length of the frame block entries, the default `fft_size`.
const FRAME: usize = 1024;
/// The frames of one measured run: 4096 input bins.
const FRAMES: usize = 4;

/// Which block reads the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameBlock {
    Reduce,
    Hold,
    Smooth,
}

/// The blocks `spectrum_reduce`, `spectrum_hold` and `spectrum_smooth` on four frames of 1024
/// dB values per run.
pub(crate) struct FrameBlockK {
    block: Box<dyn FrameRun>,
    input: Vec<f32>,
    out: Vec<f32>,
    which: FrameBlock,
}

/// One call of a frame block, behind one type for the three blocks.
trait FrameRun {
    fn call(&mut self, x: &[f32], out: &mut [f32]);
    fn clear(&mut self);
    fn len(&self) -> usize;
}

impl<B: Block<In = Frame, Out = Frame>> FrameRun for B {
    #[inline(never)]
    fn call(&mut self, x: &[f32], out: &mut [f32]) {
        let mut meta = None;
        let input = FrameIn {
            values: black_box(x),
            meta: FrameMeta {
                first_sample: 0,
                averaged: 1,
                exponent: 0,
            },
        };
        let output = FrameOut {
            values: out,
            meta: &mut meta,
        };
        let _ = black_box(self.process(input, output));
    }

    fn clear(&mut self) {
        self.reset();
    }

    fn len(&self) -> usize {
        self.frame_len()
    }
}

/// Storage that lives as long as the measurement.
fn frame_arena(bytes: usize) -> ArenaStorage<'static> {
    ArenaStorage::new(Box::leak(vec![0u8; bytes + 16].into_boxed_slice()))
}

impl FrameBlockK {
    pub(crate) fn new(rng: &mut Pcg32, which: FrameBlock) -> Self {
        let rate = Rate::hz(48_000).expect("rate");
        let block: Box<dyn FrameRun> = match which {
            FrameBlock::Reduce => {
                let cfg = SpectrumReduceConfig {
                    fft_size: FRAME,
                    bins: 1000,
                };
                let bytes = SpectrumReduceBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate)
                    .expect("bytes");
                Box::new(
                    SpectrumReduceBlock::new(&cfg, rate, &mut frame_arena(bytes)).expect("block"),
                )
            }
            FrameBlock::Hold => {
                let cfg = SpectrumHoldConfig { fft_size: FRAME };
                let bytes = SpectrumHoldBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate)
                    .expect("bytes");
                Box::new(
                    SpectrumHoldBlock::new(&cfg, rate, &mut frame_arena(bytes)).expect("block"),
                )
            }
            FrameBlock::Smooth => {
                let cfg = SpectrumSmoothConfig {
                    fft_size: FRAME,
                    alpha: 0.2,
                };
                let bytes = SpectrumSmoothBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate)
                    .expect("bytes");
                Box::new(
                    SpectrumSmoothBlock::new(&cfg, rate, &mut frame_arena(bytes)).expect("block"),
                )
            }
        };
        let input = (0..FRAME * FRAMES)
            .map(|_| 60.0 * rng.unit() - 60.0)
            .collect();
        let out = vec![0.0; block.len() * FRAMES];
        FrameBlockK {
            block,
            input,
            out,
            which,
        }
    }

    /// The model of the run from a cleared state, in `f64`.
    fn model(&self) -> Vec<f64> {
        let m = self.block.len();
        let mut state = vec![f64::NAN; FRAME];
        let mut want = Vec::with_capacity(m * FRAMES);
        for x in self.input.chunks(FRAME) {
            match self.which {
                FrameBlock::Reduce => want.extend((0..m).map(|i| {
                    let (from, to) = (i * FRAME / m, ((i + 1) * FRAME).div_ceil(m));
                    x[from..to]
                        .iter()
                        .fold(f64::MIN, |a, &v| a.max(f64::from(v)))
                })),
                FrameBlock::Hold | FrameBlock::Smooth => {
                    for (y, &v) in state.iter_mut().zip(x) {
                        let v = f64::from(v);
                        *y = if y.is_nan() {
                            v
                        } else if self.which == FrameBlock::Hold {
                            y.max(v)
                        } else {
                            *y + 0.2 * (v - *y)
                        };
                    }
                    want.extend_from_slice(&state);
                }
            }
        }
        want
    }
}

impl Kernel for FrameBlockK {
    fn run(&mut self, _: Impl, k: usize) {
        let m = self.block.len();
        for _ in 0..k {
            for (x, out) in self.input.chunks(FRAME).zip(self.out.chunks_mut(m)) {
                self.block.call(x, out);
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.block.clear();
        self.run(which, 1);
        let want = self.model();
        let got: Vec<f64> = self.out.iter().map(|&v| f64::from(v)).collect();
        match self.which {
            FrameBlock::Smooth => snr_db(&want, &got),
            _ if want == got => 999.0,
            _ => 0.0,
        }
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

/// Which block measures the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeasureBlock {
    Floor,
    Detect,
}

/// The noise level of the measured frames, in dB.
const MEASURE_NOISE_DB: f64 = -60.0;
/// The windows averaged per measured frame.
const MEASURE_AVERAGED: usize = 64;
/// The emissions of the measured frames: first bin, last bin, dB above the noise; four tones
/// (three bins of a Hann window) and one QPSK of 64 bins.
const MEASURE_EMISSIONS: [(usize, usize, f64); 5] = [
    (99, 101, 40.0),
    (299, 301, 25.0),
    (599, 601, 30.0),
    (899, 901, 20.0),
    (380, 443, 25.0),
];

/// The blocks `noise_floor` and `emission_detect` (`fft_size` 1024, the other parameters
/// their defaults) on four frames of 1024 dB values per run: noise averaged over 64 windows
/// with four tones and a QPSK, the state carried across the calls.
pub(crate) struct MeasureK {
    floor: Option<sdrk_blocks::NoiseFloorBlock<ArenaStorage<'static>>>,
    detect: Option<sdrk_blocks::EmissionDetectBlock<ArenaStorage<'static>>>,
    input: Vec<f32>,
    out: Vec<f32>,
    packets: Vec<sdrk_blocks::Packet>,
}

/// The meta of a measured frame.
fn measure_meta() -> FrameMeta {
    FrameMeta {
        first_sample: 0,
        averaged: MEASURE_AVERAGED as u32,
        exponent: 0,
    }
}

impl MeasureK {
    pub(crate) fn new(rng: &mut Pcg32, which: MeasureBlock) -> Self {
        let rate = Rate::hz(2_400_000).expect("rate");
        let fcfg = sdrk_blocks::NoiseFloorConfig {
            fft_size: FRAME,
            ..sdrk_blocks::NoiseFloorConfig::default()
        };
        let dcfg = sdrk_blocks::EmissionDetectConfig {
            floor: fcfg,
            ..sdrk_blocks::EmissionDetectConfig::default()
        };
        let (floor, detect) = match which {
            MeasureBlock::Floor => {
                let bytes = sdrk_blocks::NoiseFloorBlock::<ArenaStorage<'static>>::storage_bytes(
                    &fcfg, rate,
                )
                .expect("bytes");
                let b = sdrk_blocks::NoiseFloorBlock::new(&fcfg, rate, &mut frame_arena(bytes));
                (Some(b.expect("block")), None)
            }
            MeasureBlock::Detect => {
                let bytes =
                    sdrk_blocks::EmissionDetectBlock::<ArenaStorage<'static>>::storage_bytes(
                        &dcfg, rate,
                    )
                    .expect("bytes");
                let b = sdrk_blocks::EmissionDetectBlock::new(&dcfg, rate, &mut frame_arena(bytes));
                (None, Some(b.expect("block")))
            }
        };
        // A noise bin: the mean of 64 exponential powers of the mean `MEASURE_NOISE_DB`
        // (`unit` is uniform in `[-1, 1)`).
        let noise = 10f64.powf(MEASURE_NOISE_DB / 10.0);
        let input = (0..FRAME * FRAMES)
            .map(|i| {
                let k = i % FRAME;
                let g: f64 = (0..MEASURE_AVERAGED)
                    .map(|_| -(0.5 * (f64::from(rng.unit()) + 1.0)).max(1e-12).ln())
                    .sum::<f64>()
                    / MEASURE_AVERAGED as f64;
                let s: f64 = MEASURE_EMISSIONS
                    .iter()
                    .filter(|&&(a, b, _)| (a..=b).contains(&k))
                    .map(|&(a, b, above)| {
                        // A tone puts a quarter of its power into each side bin of the Hann
                        // window.
                        let side = b - a == 2 && k != a + 1;
                        noise * 10f64.powf(above / 10.0) * if side { 0.25 } else { 1.0 }
                    })
                    .sum();
                (10.0 * (noise * g + s).log10()) as f32
            })
            .collect();
        MeasureK {
            floor,
            detect,
            input,
            out: vec![0.0; FRAME * FRAMES],
            packets: vec![sdrk_blocks::Packet::default(); 1 + dcfg.max_emissions],
        }
    }
}

impl Kernel for MeasureK {
    fn run(&mut self, _: Impl, k: usize) {
        for _ in 0..k {
            for (x, out) in self.input.chunks(FRAME).zip(self.out.chunks_mut(FRAME)) {
                let input = FrameIn {
                    values: black_box(x),
                    meta: measure_meta(),
                };
                if let Some(b) = self.floor.as_mut() {
                    let mut meta = None;
                    let output = FrameOut {
                        values: out,
                        meta: &mut meta,
                    };
                    let _ = black_box(b.process(input, output));
                } else if let Some(b) = self.detect.as_mut() {
                    let _ = black_box(b.process(input, &mut self.packets));
                }
            }
            black_box(&self.out);
            black_box(&self.packets);
        }
    }

    /// `noise_floor_block`: the SNR of the floors of four frames from a cleared state, in
    /// linear power, against the noise level of the input. `emission_detect_block`: 999 when
    /// the last frame reports the five emissions with their centres within half a bin, else 0.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if let Some(b) = self.floor.as_mut() {
            b.reset();
        }
        if let Some(b) = self.detect.as_mut() {
            b.reset();
        }
        self.run(which, 1);
        if self.floor.is_some() {
            let want = vec![10f64.powf(MEASURE_NOISE_DB / 10.0); self.out.len()];
            let got: Vec<f64> = self
                .out
                .iter()
                .map(|&v| 10f64.powf(f64::from(v) / 10.0))
                .collect();
            return snr_db(&want, &got);
        }
        let Some(b) = self.detect.as_ref() else {
            return 0.0;
        };
        let bin_hz = 2_400_000.0 / FRAME as f64;
        let mut centres: Vec<f64> = b
            .emissions()
            .map(|e| e.center_hz / bin_hz + (FRAME / 2) as f64)
            .collect();
        centres.sort_by(f64::total_cmp);
        let mut want: Vec<f64> = MEASURE_EMISSIONS
            .iter()
            .map(|&(a, b, _)| (a + b) as f64 / 2.0)
            .collect();
        want.sort_by(f64::total_cmp);
        let found = centres.len() == want.len()
            && centres.iter().zip(&want).all(|(c, w)| (c - w).abs() <= 0.5);
        if found { 999.0 } else { 0.0 }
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
