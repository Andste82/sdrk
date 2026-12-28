//! The entries of `dot`, `dot_real` and `scale`.

use std::hint::black_box;

use cref_sys::cmsis_dsp;
use sdrk_kernels::kernels::basic::Scale;
use sdrk_kernels::kernels::dot::{Dot, DotReal};
use sdrk_kernels::{C32, CQ15, ComplexSample, Q15, Scalar, Sdrk};

use super::{
    Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32, c32_floats, c32_floats_mut, c32_pairs_ref,
    c32s, cq15s, describe_cmsis, describe_kfr_ops, dot_scale_supports, dot_windows, kfr_supports,
    noise_c32, noise_cq15, planar_of, q15_raw, snr_db, taps,
};

/// CMSIS-DSP's Q34.30 dot product as Q15, rounded half up and saturated as our kernel does;
/// for the accuracy only (a caller needs it to get a Q15 result), outside the counted call.
fn cmsis_q15_of(sum: i64) -> Q15 {
    Q15(((sum + (1 << 14)) >> 15).clamp(-32768, 32767) as i16)
}

#[inline(never)]
fn dot_c32<B: Dot<C32>>(backend: &B, x: &[C32], taps: &[f32]) -> C32 {
    black_box(backend.dot(black_box(x), black_box(taps))).unwrap_or_default()
}

#[inline(never)]
fn dot_cq15<B: Dot<CQ15>>(backend: &B, x: &[CQ15], taps: &[Q15]) -> CQ15 {
    black_box(backend.dot(black_box(x), black_box(taps))).unwrap_or_default()
}

#[inline(never)]
fn dot_f32<B: DotReal<f32>>(backend: &B, x: &[f32], taps: &[f32]) -> f32 {
    black_box(backend.dot_real(black_box(x), black_box(taps))).unwrap_or_default()
}

#[inline(never)]
fn dot_q15<B: DotReal<Q15>>(backend: &B, x: &[Q15], taps: &[Q15]) -> Q15 {
    black_box(backend.dot_real(black_box(x), black_box(taps))).unwrap_or_default()
}

/// `dot` of `n` C32 samples with `n` real taps, one call per run (VOLK:
/// `volk_32fc_32f_dot_prod_32fc` through its dispatcher, which checks the alignment).
///
/// `dot_scalar`: our scalar against CMSIS-DSP's `arm_dot_prod_f32` on the planar real and
/// imaginary parts (two calls, the same `2 n` products; CMSIS-DSP has no complex dot product
/// with real taps, and `arm_cmplx_dot_prod_f32` with zero imaginary taps would do twice the
/// work).
pub(crate) struct DotC32K {
    x: Aligned<C32>,
    taps: Aligned<f32>,
    result: Aligned<C32>,
    entry: BiquadEntry,
    planar: (Aligned<f32>, Aligned<f32>),
}

impl DotC32K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let x = noise_c32(rng, layout.n, 0.9, layout.skew(8));
        let mut t = Aligned::<f32>::skewed(layout.n, layout.skew(4));
        t.copy_from_slice(&taps(rng, layout.n));
        let planar = planar_of(layout.n, layout.skew(4), x.iter().map(|v| (v.re, v.im)));
        DotC32K {
            x,
            taps: t,
            result: Aligned::new(1),
            entry,
            planar,
        }
    }

    fn call(&mut self, which: Impl, start: usize, len: usize) -> C32 {
        let (x, t) = (&self.x[start..start + len], &self.taps[start..start + len]);
        match which {
            Impl::Ours => dot_c32(&Sdrk, x, t),
            Impl::Scalar => dot_c32(&Scalar, x, t),
            // SAFETY: `x` and `t` hold `len` elements, `result` one.
            Impl::Volk => unsafe {
                volk_sys::volk_32fc_32f_dot_prod_32fc(
                    self.result.as_mut_ptr().cast(),
                    x.as_ptr().cast(),
                    t.as_ptr(),
                    len as u32,
                );
                self.result[0]
            },
            Impl::Cmsis => {
                let re = &self.planar.0[start..start + len];
                let im = &self.planar.1[start..start + len];
                let (mut r, mut i) = (0.0f32, 0.0f32);
                // SAFETY: `re`, `im` and `t` hold `len` elements; the results are locals.
                unsafe {
                    let n = len as u32;
                    cmsis_dsp::ffi::arm_dot_prod_f32(re.as_ptr(), t.as_ptr(), n, &raw mut r);
                    cmsis_dsp::ffi::arm_dot_prod_f32(im.as_ptr(), t.as_ptr(), n, &raw mut i);
                }
                black_box(C32::new(r, i))
            }
            // KFR's `dotproduct(x, t)` of complex<float> and float.
            Impl::Kfr => {
                let [r, i] =
                    cref_sys::kfr_ops::dot_complex_real(c32_pairs_ref(x).as_flattened(), t);
                black_box(C32::new(r, i))
            }
            other => unreachable!("dot has no {other:?}"),
        }
    }
}

impl Kernel for DotC32K {
    fn run(&mut self, which: Impl, k: usize) {
        let n = self.x.len();
        for _ in 0..k {
            black_box(self.call(which, 0, n));
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        let (mut want, mut got) = (Vec::new(), Vec::new());
        for (s, len) in dot_windows(self.x.len()) {
            let y = self.call(which, s, len);
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (v, &h) in self.x[s..s + len].iter().zip(&self.taps[s..s + len]) {
                re += f64::from(v.re) * f64::from(h);
                im += f64::from(v.im) * f64::from(h);
            }
            want.extend([re, im]);
            got.extend([f64::from(y.re), f64::from(y.im)]);
        }
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return kfr_supports(self.entry);
        }
        dot_scale_supports(self.entry, which, volk_sys::AVAILABLE)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_ops("dotproduct(x, t) of complex<float> and float"),
            Impl::Volk => "volk_32fc_32f_dot_prod_32fc",
            Impl::Cmsis => describe_cmsis("arm_dot_prod_f32 twice, on the planar re and im"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if self.entry == BiquadEntry::Simd {
            &["volk_32fc_32f_dot_prod_32fc"]
        } else {
            &[]
        }
    }
}

/// `dot_real` of `n` f32 samples with `n` taps, one call per run (VOLK:
/// `volk_32f_x2_dot_prod_32f`, which VOLK's wasm32 build does not have).
///
/// `dot_real_scalar`: our scalar against CMSIS-DSP's `arm_dot_prod_f32`.
pub(crate) struct DotF32K {
    x: Aligned<f32>,
    taps: Aligned<f32>,
    result: Aligned<f32>,
    entry: BiquadEntry,
}

impl DotF32K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut x = Aligned::<f32>::skewed(layout.n, layout.skew(4));
        for v in x.iter_mut() {
            *v = rng.unit() * 0.9;
        }
        let mut t = Aligned::<f32>::skewed(layout.n, layout.skew(4));
        t.copy_from_slice(&taps(rng, layout.n));
        DotF32K {
            x,
            taps: t,
            result: Aligned::new(1),
            entry,
        }
    }

    fn call(&mut self, which: Impl, start: usize, len: usize) -> f32 {
        let (x, t) = (&self.x[start..start + len], &self.taps[start..start + len]);
        match which {
            Impl::Ours => dot_f32(&Sdrk, x, t),
            Impl::Scalar => dot_f32(&Scalar, x, t),
            // SAFETY: `x` and `t` hold `len` elements, `result` one.
            Impl::Volk => unsafe {
                volk_sys::volk_32f_x2_dot_prod_32f(
                    self.result.as_mut_ptr(),
                    x.as_ptr(),
                    t.as_ptr(),
                    len as u32,
                );
                self.result[0]
            },
            Impl::Cmsis => {
                let mut r = 0.0f32;
                // SAFETY: `x` and `t` hold `len` elements; the result is a local.
                unsafe {
                    cmsis_dsp::ffi::arm_dot_prod_f32(
                        x.as_ptr(),
                        t.as_ptr(),
                        len as u32,
                        &raw mut r,
                    );
                }
                black_box(r)
            }
            // KFR's `dotproduct(x, t)`.
            Impl::Kfr => black_box(cref_sys::kfr_ops::dot_f32(x, t)),
            other => unreachable!("dot_real has no {other:?}"),
        }
    }
}

impl Kernel for DotF32K {
    fn run(&mut self, which: Impl, k: usize) {
        let n = self.x.len();
        for _ in 0..k {
            black_box(self.call(which, 0, n));
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        let (mut want, mut got) = (Vec::new(), Vec::new());
        for (s, len) in dot_windows(self.x.len()) {
            let y = self.call(which, s, len);
            let w: f64 = self.x[s..s + len]
                .iter()
                .zip(&self.taps[s..s + len])
                .map(|(&v, &h)| f64::from(v) * f64::from(h))
                .sum();
            want.push(w);
            got.push(f64::from(y));
        }
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return kfr_supports(self.entry);
        }
        dot_scale_supports(self.entry, which, volk_sys::NATIVE)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_ops("dotproduct(x, t)"),
            Impl::Volk => "volk_32f_x2_dot_prod_32f",
            Impl::Cmsis => describe_cmsis("arm_dot_prod_f32"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if volk_sys::NATIVE && self.entry == BiquadEntry::Simd {
            &["volk_32f_x2_dot_prod_32f"]
        } else {
            &[]
        }
    }
}

/// Q15 taps whose dot product with `n` samples of amplitude 23000 stays far from saturation.
fn taps_q15(rng: &mut Pcg32, n: usize, skew: usize) -> Aligned<Q15> {
    let amp = 16384.0 / (n as f32).sqrt();
    let mut t = Aligned::<Q15>::skewed(n, skew);
    for v in t.iter_mut() {
        *v = Q15((rng.unit() * amp) as i16);
    }
    t
}

/// `dot` of `n` CQ15 samples with `n` Q15 taps, one call per run. VOLK's 16-bit dot products
/// do other work (`volk_16ic_x2_dot_prod_16ic`: complex taps, saturating 16-bit sums), so the
/// comparison is our scalar.
///
/// `dot_cq15_scalar`: our scalar against CMSIS-DSP's `arm_dot_prod_q15` on the planar real
/// and imaginary parts (two calls; its `i64` sums are exact like ours, without the final
/// rounding and saturation, which the harness applies outside the counted calls).
pub(crate) struct DotCq15K {
    x: Aligned<CQ15>,
    taps: Aligned<Q15>,
    entry: BiquadEntry,
    planar: (Aligned<i16>, Aligned<i16>),
}

impl DotCq15K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let x = noise_cq15(rng, layout.n, 23_000.0, layout.skew(4));
        let planar = planar_of(layout.n, layout.skew(2), x.iter().map(|v| (v.re.0, v.im.0)));
        DotCq15K {
            x,
            taps: taps_q15(rng, layout.n, layout.skew(2)),
            entry,
            planar,
        }
    }

    fn call(&self, which: Impl, start: usize, len: usize) -> CQ15 {
        let (x, t) = (&self.x[start..start + len], &self.taps[start..start + len]);
        match which {
            Impl::Ours => dot_cq15(&Sdrk, x, t),
            Impl::Scalar => dot_cq15(&Scalar, x, t),
            Impl::Cmsis => {
                let re = &self.planar.0[start..start + len];
                let im = &self.planar.1[start..start + len];
                let t = q15_raw(t);
                let (mut r, mut i) = (0i64, 0i64);
                // SAFETY: `re`, `im` and `t` hold `len` elements; the results are locals.
                unsafe {
                    let n = len as u32;
                    cmsis_dsp::ffi::arm_dot_prod_q15(re.as_ptr(), t.as_ptr(), n, &raw mut r);
                    cmsis_dsp::ffi::arm_dot_prod_q15(im.as_ptr(), t.as_ptr(), n, &raw mut i);
                }
                let (r, i) = black_box((r, i));
                CQ15 {
                    re: cmsis_q15_of(r),
                    im: cmsis_q15_of(i),
                }
            }
            other => unreachable!("dot_cq15 has no {other:?}"),
        }
    }
}

impl Kernel for DotCq15K {
    fn run(&mut self, which: Impl, k: usize) {
        let n = self.x.len();
        for _ in 0..k {
            black_box(self.call(which, 0, n));
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        let (mut want, mut got) = (Vec::new(), Vec::new());
        for (s, len) in dot_windows(self.x.len()) {
            let y = self.call(which, s, len);
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (v, h) in self.x[s..s + len].iter().zip(&self.taps[s..s + len]) {
                re += f64::from(v.re.0) * f64::from(h.0);
                im += f64::from(v.im.0) * f64::from(h.0);
            }
            want.extend([re / 32768.0, im / 32768.0]);
            got.extend([f64::from(y.re.0), f64::from(y.im.0)]);
        }
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        dot_scale_supports(self.entry, which, false)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Cmsis => describe_cmsis("arm_dot_prod_q15 twice, on the planar re and im"),
            _ => "sdrk",
        }
    }
}

/// `dot_real` of `n` Q15 samples with `n` Q15 taps, one call per run (VOLK has no 16-bit real
/// dot product: compared with our scalar).
///
/// `dot_real_q15_scalar`: our scalar against CMSIS-DSP's `arm_dot_prod_q15` (an exact `i64`
/// sum, rounded to Q15 outside the counted call).
pub(crate) struct DotQ15K {
    x: Aligned<Q15>,
    taps: Aligned<Q15>,
    entry: BiquadEntry,
}

impl DotQ15K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let mut x = Aligned::<Q15>::skewed(layout.n, layout.skew(2));
        for v in x.iter_mut() {
            *v = Q15((rng.unit() * 23_000.0) as i16);
        }
        DotQ15K {
            x,
            taps: taps_q15(rng, layout.n, layout.skew(2)),
            entry,
        }
    }

    fn call(&self, which: Impl, start: usize, len: usize) -> Q15 {
        let (x, t) = (&self.x[start..start + len], &self.taps[start..start + len]);
        match which {
            Impl::Ours => dot_q15(&Sdrk, x, t),
            Impl::Scalar => dot_q15(&Scalar, x, t),
            Impl::Cmsis => {
                let mut r = 0i64;
                // SAFETY: `x` and `t` hold `len` elements; the result is a local.
                unsafe {
                    cmsis_dsp::ffi::arm_dot_prod_q15(
                        q15_raw(x).as_ptr(),
                        q15_raw(t).as_ptr(),
                        len as u32,
                        &raw mut r,
                    );
                }
                cmsis_q15_of(black_box(r))
            }
            other => unreachable!("dot_real_q15 has no {other:?}"),
        }
    }
}

impl Kernel for DotQ15K {
    fn run(&mut self, which: Impl, k: usize) {
        let n = self.x.len();
        for _ in 0..k {
            black_box(self.call(which, 0, n));
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        let (mut want, mut got) = (Vec::new(), Vec::new());
        for (s, len) in dot_windows(self.x.len()) {
            let y = self.call(which, s, len);
            let w: f64 = self.x[s..s + len]
                .iter()
                .zip(&self.taps[s..s + len])
                .map(|(v, h)| f64::from(v.0) * f64::from(h.0))
                .sum();
            want.push(w / 32768.0);
            got.push(f64::from(y.0));
        }
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        dot_scale_supports(self.entry, which, false)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Cmsis => describe_cmsis("arm_dot_prod_q15"),
            _ => "sdrk",
        }
    }
}

#[inline(never)]
fn scale<T: ComplexSample, B: Scale<T>>(backend: &B, input: &[T], out: &mut [T], gain: T::Real) {
    let _ = black_box(backend.scale(black_box(input), out, gain));
}

/// The gain of the `scale` measurements.
const SCALE_GAIN: f32 = 0.734_375;

/// `scale` of `n` C32 samples by a real gain. VOLK: `volk_32f_s32f_multiply_32f` on the `2n`
/// floats, the same work (VOLK's wasm32 build does not have it).
///
/// `scale_scalar`: our scalar against CMSIS-DSP's `arm_scale_f32` on the `2 n` floats.
pub(crate) struct ScaleK {
    input: Aligned<C32>,
    out: Aligned<C32>,
    entry: BiquadEntry,
}

impl ScaleK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        ScaleK {
            input: noise_c32(rng, layout.n, 0.9, layout.skew(8)),
            out: Aligned::skewed(layout.n, layout.skew(8)),
            entry,
        }
    }
}

impl Kernel for ScaleK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => scale(&Sdrk, &self.input, &mut self.out, SCALE_GAIN),
                Impl::Scalar => scale(&Scalar, &self.input, &mut self.out, SCALE_GAIN),
                // SAFETY: input and output hold `n` complex samples, `2n` floats.
                Impl::Volk => unsafe {
                    volk_sys::native::volk_32f_s32f_multiply_32f(
                        self.out.as_mut_ptr().cast(),
                        self.input.as_ptr().cast(),
                        SCALE_GAIN,
                        2 * self.input.len() as u32,
                    );
                },
                // SAFETY: input and output hold `n` complex samples, `2n` floats.
                Impl::Cmsis => unsafe {
                    cmsis_dsp::ffi::arm_scale_f32(
                        self.input.as_ptr().cast(),
                        SCALE_GAIN,
                        self.out.as_mut_ptr().cast(),
                        2 * self.input.len() as u32,
                    );
                },
                // KFR's `x * scale` on the `2 n` floats of the level.
                Impl::Kfr => cref_sys::kfr_ops::scale_f32(
                    c32_floats(&self.input),
                    c32_floats_mut(&mut self.out),
                    SCALE_GAIN,
                ),
                other => unreachable!("scale has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let g = f64::from(SCALE_GAIN);
        let want: Vec<f64> = c32s(&self.input).iter().map(|v| v * g).collect();
        snr_db(&want, &c32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return self.entry == BiquadEntry::Simd && cref_sys::kfr_ops::AVAILABLE;
        }
        dot_scale_supports(self.entry, which, volk_sys::NATIVE)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Kfr => describe_kfr_ops("x * scale on the 2 n floats"),
            Impl::Volk => "volk_32f_s32f_multiply_32f",
            Impl::Cmsis => describe_cmsis("arm_scale_f32 on the 2 n floats"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if volk_sys::NATIVE && self.entry == BiquadEntry::Simd {
            &["volk_32f_s32f_multiply_32f"]
        } else {
            &[]
        }
    }
}

/// `scale` of `n` CQ15 samples by a Q15 gain (`q15_mul`, rounded and saturated; VOLK has no
/// 16-bit scaling with this rounding: compared with our scalar).
///
/// `scale_cq15_scalar`: our scalar against CMSIS-DSP's `arm_scale_q15` with shift 0 on the
/// `2 n` values (the same product, truncated instead of rounded: a lower accuracy class).
pub(crate) struct ScaleCq15K {
    input: Aligned<CQ15>,
    out: Aligned<CQ15>,
    entry: BiquadEntry,
}

impl ScaleCq15K {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        ScaleCq15K {
            input: noise_cq15(rng, layout.n, 32_767.0, layout.skew(4)),
            out: Aligned::skewed(layout.n, layout.skew(4)),
            entry,
        }
    }
}

impl Kernel for ScaleCq15K {
    fn run(&mut self, which: Impl, k: usize) {
        let gain = Q15::from_f32(SCALE_GAIN);
        for _ in 0..k {
            match which {
                Impl::Ours => scale(&Sdrk, &self.input, &mut self.out, gain),
                Impl::Scalar => scale(&Scalar, &self.input, &mut self.out, gain),
                // SAFETY: input and output hold `n` complex samples, `2n` values.
                Impl::Cmsis => unsafe {
                    cmsis_dsp::ffi::arm_scale_q15(
                        self.input.as_ptr().cast(),
                        gain.0,
                        0,
                        self.out.as_mut_ptr().cast(),
                        2 * self.input.len() as u32,
                    );
                },
                other => unreachable!("scale_cq15 has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        let g = f64::from(Q15::from_f32(SCALE_GAIN).0) / 32768.0;
        let want: Vec<f64> = cq15s(&self.input, 1.0).iter().map(|v| v * g).collect();
        snr_db(&want, &cq15s(&self.out, 1.0))
    }

    fn supports(&self, which: Impl) -> bool {
        dot_scale_supports(self.entry, which, false)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            Impl::Cmsis => describe_cmsis("arm_scale_q15 (shift 0, truncating) on the 2 n values"),
            _ => "sdrk",
        }
    }
}
