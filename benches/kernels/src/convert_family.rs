//! The entries of `convert`, `convert_real`, `convert_out` and `convert_out_real`.

use std::hint::black_box;

use sdrk_io::{Align, Container, Endian, Layout as DataLayout, SampleFormat, formats};
use sdrk_kernels::kernels::convert::{Convert, ConvertOut, ConvertOutReal, ConvertReal};
use sdrk_kernels::{C32, CQ15, Q15, Scalar, Sdrk};

use super::{
    Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32, c32s, cq15s, describe_cmsis,
    describe_kfr_ops, describe_volk_generic, f32s, floats, noise_c32, snr_db,
};

/// The input formats of the `convert` measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InFormat {
    Cs8,
    Cs16,
    Cu8,
    /// Real `i16`, little endian (`ConvertReal<f32>`).
    Rs16,
}

impl InFormat {
    fn format(self) -> &'static SampleFormat {
        match self {
            InFormat::Cs8 => &formats::CS8,
            InFormat::Cs16 => &formats::CS16,
            InFormat::Cu8 => &formats::CU8,
            InFormat::Rs16 => &formats::RS16,
        }
    }

    fn component_bytes(self) -> usize {
        match self {
            InFormat::Cs8 | InFormat::Cu8 => 1,
            InFormat::Cs16 | InFormat::Rs16 => 2,
        }
    }

    /// Values per sample.
    fn components(self) -> usize {
        if self == InFormat::Rs16 { 1 } else { 2 }
    }

    /// The f64 value of the component at byte offset `2 * i` (CS16: little endian).
    fn value(self, raw: &[u8], i: usize) -> f64 {
        match self {
            InFormat::Cs8 => f64::from(raw[i] as i8) / 128.0,
            InFormat::Cu8 => (f64::from(raw[i]) - 127.5) / 128.0,
            InFormat::Cs16 | InFormat::Rs16 => {
                f64::from(i16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])) / 32768.0
            }
        }
    }
}

/// The input format of a `convert` entry (its name without `_scalar`).
pub(crate) fn in_format(name: &str) -> InFormat {
    match name {
        "convert_cs8" | "convert_cq15_cs8" => InFormat::Cs8,
        "convert_cs16" => InFormat::Cs16,
        "convert_cu8" | "convert_cq15_cu8" => InFormat::Cu8,
        "convert_real_rs16" => InFormat::Rs16,
        other => unreachable!("no convert entry {other}"),
    }
}

/// The text of [`Kernel::describe`] for a CMSIS-DSP conversion of a scalar entry.
fn describe_cmsis_convert(function: &str, format: InFormat) -> &'static str {
    describe_cmsis(&if format == InFormat::Cu8 {
        format!(
            "{function} on the bytes with the sign bit flipped (the CU8 conversion without its offset)"
        )
    } else {
        function.to_string()
    })
}

/// The implementations a `convert` or `convert_out` entry runs: the SIMD entry ours, our
/// scalar and VOLK (if `volk`); the scalar entry our scalar and CMSIS-DSP.
fn convert_supports(entry: BiquadEntry, which: Impl, volk: bool) -> bool {
    match (entry, which) {
        (_, Impl::Scalar) | (BiquadEntry::Simd, Impl::Ours) => true,
        (BiquadEntry::Simd, Impl::Volk) => volk,
        (BiquadEntry::Scalar, Impl::Cmsis) => cref_sys::cmsis_dsp::AVAILABLE,
        _ => false,
    }
}

/// `convert` from a raw interleaved format to C32, or `convert_real` from a raw real format to
/// f32 (in the first `n` floats of `out`). The entry `<name>_scalar` measures our
/// scalar against CMSIS-DSP's generic C.
pub(crate) struct ConvertIn {
    entry: BiquadEntry,
    format: InFormat,
    raw: Aligned<u8>,
    /// CU8 only: the bytes with the sign bit flipped (`u - 128` as `i8`), the input of the VOLK
    /// comparison.
    signed: Aligned<u8>,
    out: Aligned<C32>,
    n: usize,
}

impl ConvertIn {
    pub(crate) fn new(
        rng: &mut Pcg32,
        layout: Layout,
        format: InFormat,
        entry: BiquadEntry,
    ) -> Self {
        let (raw, signed) = convert_input(rng, layout, format);
        ConvertIn {
            entry,
            format,
            raw,
            signed,
            out: Aligned::skewed(layout.n, layout.skew(8)),
            n: layout.n,
        }
    }

    /// The `f32` output values: `2 n` of a complex format, `n` of a real one.
    fn values(&self) -> usize {
        self.format.components() * self.n
    }
}

/// `x` as signed bytes.
fn i8s(x: &[u8]) -> &[i8] {
    // SAFETY: `i8` and `u8` have the same size and alignment; the slice borrows `x`.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len()) }
}

/// The little-endian bytes `x` as `i16` values (the buffers keep the alignment of an `i16`).
fn i16s(x: &[u8]) -> &[i16] {
    assert!(x.len() % 2 == 0 && x.as_ptr().align_offset(2) == 0);
    // SAFETY: the length is even and the start 2-byte aligned (checked); every bit pattern is
    // an `i16`; wasm32 and the measured hosts are little-endian. The slice borrows `x`.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len() / 2) }
}

/// `x` as `2 x.len()` interleaved `i16` values.
fn i16s_mut(x: &mut [CQ15]) -> &mut [i16] {
    // SAFETY: `CQ15` is `repr(C)` of two `repr(transparent)` `i16`; the slice borrows `x`
    // mutably.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), 2 * x.len()) }
}

/// The raw input of `n` samples of `format`, and for `CU8` the bytes with the sign bit flipped
/// (`u - 128` as `i8`), the input of the VOLK comparisons.
fn convert_input(rng: &mut Pcg32, layout: Layout, format: InFormat) -> (Aligned<u8>, Aligned<u8>) {
    let sample = format.components() * format.component_bytes();
    let bytes = layout.n * sample;
    let mut raw = Aligned::<u8>::skewed(bytes, layout.skew(sample));
    match format {
        InFormat::Cs16 | InFormat::Rs16 => {
            let (pairs, _) = raw.as_chunks_mut::<2>();
            for b in pairs {
                *b = (rng.next_u32() as i16).to_le_bytes();
            }
        }
        InFormat::Cs8 | InFormat::Cu8 => {
            for b in raw.iter_mut() {
                *b = rng.next_u32() as u8;
            }
        }
    }
    let mut signed = Aligned::<u8>::skewed(bytes, layout.skew(sample));
    if format == InFormat::Cu8 {
        for (s, r) in signed.iter_mut().zip(raw.iter()) {
            *s = r ^ 0x80;
        }
    }
    (raw, signed)
}

#[inline(never)]
fn convert_in<B: Convert<C32>>(backend: &B, format: &SampleFormat, raw: &[u8], out: &mut [C32]) {
    let _ = black_box(backend.convert(format, black_box(raw), out));
}

#[inline(never)]
fn convert_real_in<B: ConvertReal<f32>>(
    backend: &B,
    format: &SampleFormat,
    raw: &[u8],
    out: &mut [f32],
) {
    let _ = black_box(backend.convert_real(format, black_box(raw), out));
}

#[inline(never)]
fn convert_cq15_in<B: Convert<CQ15>>(
    backend: &B,
    format: &SampleFormat,
    raw: &[u8],
    out: &mut [CQ15],
) {
    let _ = black_box(backend.convert(format, black_box(raw), out));
}

impl Kernel for ConvertIn {
    fn run(&mut self, which: Impl, k: usize) {
        let format = self.format.format();
        let values = self.values() as u32;
        let real = self.format == InFormat::Rs16;
        for _ in 0..k {
            match which {
                Impl::Ours if real => {
                    convert_real_in(&Sdrk, format, &self.raw, floats(&mut self.out, self.n));
                }
                Impl::Scalar if real => {
                    convert_real_in(&Scalar, format, &self.raw, floats(&mut self.out, self.n));
                }
                Impl::Ours => convert_in(&Sdrk, format, &self.raw, &mut self.out),
                Impl::Scalar => convert_in(&Scalar, format, &self.raw, &mut self.out),
                Impl::Volk => {
                    let out = self.out.as_mut_ptr().cast::<f32>();
                    match self.format {
                        // SAFETY: `raw` holds `2 n` bytes, `out` `2 n` floats.
                        InFormat::Cs8 => unsafe {
                            volk_sys::volk_8i_s32f_convert_32f(
                                out,
                                self.raw.as_ptr().cast(),
                                128.0,
                                values,
                            );
                        },
                        // SAFETY: `raw` holds `values` little-endian `i16` values (the
                        // alignment of an `i16` is kept by the even skew), `out` at least
                        // `values` floats.
                        InFormat::Cs16 | InFormat::Rs16 => unsafe {
                            volk_sys::volk_16i_s32f_convert_32f(
                                out,
                                self.raw.as_ptr().cast(),
                                32768.0,
                                values,
                            );
                        },
                        // VOLK converts signed bytes only. `(u - 128) / 128` from the flipped
                        // bytes is the same work as the CU8 conversion apart from its offset
                        // `0.5 / 128`, which `accuracy` adds outside the counted region.
                        // SAFETY: `signed` holds `2 n` bytes, `out` `2 n` floats.
                        InFormat::Cu8 => unsafe {
                            volk_sys::volk_8i_s32f_convert_32f(
                                out,
                                self.signed.as_ptr().cast(),
                                128.0,
                                values,
                            );
                        },
                    }
                }
                // KFR's expression `in * (1 / 128)` from the signed bytes; for CU8 on the
                // flipped bytes, as for VOLK.
                Impl::Kfr => {
                    let input = if self.format == InFormat::Cu8 {
                        &self.signed
                    } else {
                        &self.raw
                    };
                    let values = values as usize;
                    if matches!(self.format, InFormat::Cs16 | InFormat::Rs16) {
                        // KFR's expression `in * (1 / 32768)` from the int16 values.
                        cref_sys::kfr_ops::i16_to_f32(
                            i16s(&self.raw[..2 * values]),
                            floats(&mut self.out, values),
                            1.0 / 32768.0,
                        );
                    } else {
                        cref_sys::kfr_ops::i8_to_f32(
                            i8s(&input[..values]),
                            floats(&mut self.out, values),
                            1.0 / 128.0,
                        );
                    }
                }
                Impl::Cmsis => {
                    let out = self.out.as_mut_ptr().cast::<f32>();
                    match self.format {
                        // `(u - 128) / 128` from the flipped bytes for CU8, as for VOLK.
                        // SAFETY: `raw` and `signed` hold `values` bytes, `out` at least
                        // `values` floats.
                        InFormat::Cs8 | InFormat::Cu8 => unsafe {
                            let input = if self.format == InFormat::Cu8 {
                                &self.signed
                            } else {
                                &self.raw
                            };
                            cref_sys::cmsis_dsp::ffi::arm_q7_to_float(
                                input.as_ptr().cast(),
                                out,
                                values,
                            );
                        },
                        // SAFETY: `raw` holds `values` little-endian `i16` values (2-byte
                        // aligned by the even skew), `out` at least `values` floats.
                        InFormat::Cs16 | InFormat::Rs16 => unsafe {
                            cref_sys::cmsis_dsp::ffi::arm_q15_to_float(
                                self.raw.as_ptr().cast(),
                                out,
                                values,
                            );
                        },
                    }
                }
                other => unreachable!("convert has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        if matches!(which, Impl::Volk | Impl::Cmsis | Impl::Kfr) && self.format == InFormat::Cu8 {
            for v in self.out.iter_mut() {
                *v = C32::new(v.re + 0.5 / 128.0, v.im + 0.5 / 128.0);
            }
        }
        let values = self.values();
        let want: Vec<f64> = (0..values)
            .map(|i| self.format.value(&self.raw, i))
            .collect();
        snr_db(&want, &c32s(&self.out)[..values])
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return self.entry == BiquadEntry::Simd
                && (matches!(self.format, InFormat::Cs8 | InFormat::Cu8)
                    || cfg!(target_arch = "wasm32"))
                && cref_sys::kfr_ops::AVAILABLE;
        }
        convert_supports(self.entry, which, volk_sys::AVAILABLE)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match (which, self.format) {
            (Impl::Cmsis, InFormat::Cs8 | InFormat::Cu8) => {
                describe_cmsis_convert("arm_q7_to_float", self.format)
            }
            (Impl::Cmsis, _) => describe_cmsis_convert("arm_q15_to_float", self.format),
            (Impl::Kfr, InFormat::Cu8) => describe_kfr_ops(
                "in * (1 / 128) on the bytes with the sign bit flipped (the CU8 conversion without its offset)",
            ),
            (Impl::Kfr, InFormat::Cs16 | InFormat::Rs16) => {
                describe_kfr_ops("cast<float>(in) * (1 / 32768)")
            }
            (Impl::Kfr, _) => describe_kfr_ops("in * (1 / 128)"),
            (Impl::Volk, InFormat::Cs8) => "volk_8i_s32f_convert_32f",
            (Impl::Volk, InFormat::Cu8) => {
                "volk_8i_s32f_convert_32f on the bytes with the sign bit flipped (the CU8 conversion without its offset)"
            }
            (Impl::Volk, _) => "volk_16i_s32f_convert_32f",
            (Impl::Scalar, _) => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        match self.format {
            InFormat::Cs8 | InFormat::Cu8 => &["volk_8i_s32f_convert_32f"],
            InFormat::Cs16 | InFormat::Rs16 => &["volk_16i_s32f_convert_32f"],
        }
    }
}

/// `convert` from a raw interleaved 8-bit format to CQ15.
pub(crate) struct ConvertQ15In {
    entry: BiquadEntry,
    format: InFormat,
    raw: Aligned<u8>,
    /// CU8 only: the bytes with the sign bit flipped, the input of the VOLK comparison.
    signed: Aligned<u8>,
    out: Aligned<CQ15>,
    n: usize,
}

impl ConvertQ15In {
    pub(crate) fn new(
        rng: &mut Pcg32,
        layout: Layout,
        format: InFormat,
        entry: BiquadEntry,
    ) -> Self {
        let (raw, signed) = convert_input(rng, layout, format);
        ConvertQ15In {
            entry,
            format,
            raw,
            signed,
            out: Aligned::skewed(layout.n, layout.skew(4)),
            n: layout.n,
        }
    }
}

impl Kernel for ConvertQ15In {
    fn run(&mut self, which: Impl, k: usize) {
        let format = self.format.format();
        let values = 2 * self.n as u32;
        for _ in 0..k {
            match which {
                Impl::Ours => convert_cq15_in(&Sdrk, format, &self.raw, &mut self.out),
                Impl::Scalar => convert_cq15_in(&Scalar, format, &self.raw, &mut self.out),
                Impl::Volk => {
                    // VOLK converts signed bytes only. `(u - 128) << 8` from the flipped bytes
                    // is the same work as the CU8 conversion `(2u - 255) << 7` apart from its
                    // offset 128, which `accuracy` adds outside the counted region.
                    let input = if self.format == InFormat::Cu8 {
                        &self.signed
                    } else {
                        &self.raw
                    };
                    // SAFETY: `input` holds `2 n` bytes, `out` `2 n` `i16` values.
                    unsafe {
                        volk_sys::volk_8i_convert_16i(
                            self.out.as_mut_ptr().cast(),
                            input.as_ptr().cast(),
                            values,
                        );
                    }
                }
                // KFR's expression `in << 8` from the signed bytes; for CU8 on the
                // flipped bytes, as for VOLK.
                Impl::Kfr => {
                    let input = if self.format == InFormat::Cu8 {
                        &self.signed
                    } else {
                        &self.raw
                    };
                    let values = values as usize;
                    cref_sys::kfr_ops::i8_to_i16(i8s(&input[..values]), i16s_mut(&mut self.out));
                }
                Impl::Cmsis => {
                    // `(u - 128) << 8` from the flipped bytes for CU8, as for VOLK.
                    let input = if self.format == InFormat::Cu8 {
                        &self.signed
                    } else {
                        &self.raw
                    };
                    // SAFETY: `input` holds `2 n` bytes, `out` `2 n` `i16` values.
                    unsafe {
                        cref_sys::cmsis_dsp::ffi::arm_q7_to_q15(
                            input.as_ptr().cast(),
                            self.out.as_mut_ptr().cast(),
                            values,
                        );
                    }
                }
                other => unreachable!("convert has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        if matches!(which, Impl::Volk | Impl::Cmsis | Impl::Kfr) && self.format == InFormat::Cu8 {
            for v in self.out.iter_mut() {
                *v = CQ15 {
                    re: Q15(v.re.0 + 128),
                    im: Q15(v.im.0 + 128),
                };
            }
        }
        let want: Vec<f64> = (0..2 * self.n)
            .map(|i| self.format.value(&self.raw, i))
            .collect();
        snr_db(&want, &cq15s(&self.out, 1.0 / 32768.0))
    }

    fn supports(&self, which: Impl) -> bool {
        if which == Impl::Kfr {
            return self.entry == BiquadEntry::Simd && cref_sys::kfr_ops::AVAILABLE;
        }
        convert_supports(self.entry, which, volk_sys::FULL)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match (which, self.format) {
            (Impl::Cmsis, _) => describe_cmsis_convert("arm_q7_to_q15", self.format),
            (Impl::Volk, InFormat::Cu8) => {
                "volk_8i_convert_16i on the bytes with the sign bit flipped (the CU8 conversion without its offset)"
            }
            (Impl::Kfr, InFormat::Cu8) => describe_kfr_ops(
                "cast<i16>(in) << 8 on the bytes with the sign bit flipped (the CU8 conversion without its offset)",
            ),
            (Impl::Kfr, _) => describe_kfr_ops("cast<i16>(in) << 8"),
            (Impl::Volk, _) => "volk_8i_convert_16i",
            (Impl::Scalar, _) => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        &["volk_8i_convert_16i"]
    }
}

/// The output formats of the `convert_out` measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutFormat {
    Cs16,
    Cs8,
    Cu8,
}

impl OutFormat {
    fn format(self) -> &'static SampleFormat {
        match self {
            OutFormat::Cs16 => &formats::CS16,
            OutFormat::Cs8 => &formats::CS8,
            OutFormat::Cu8 => &formats::CU8,
        }
    }

    /// The real format with the same encoding of one value (`RS16`, and the real 8-bit
    /// formats, which have no constant).
    fn real_format(self) -> SampleFormat {
        let byte = |container, signed| {
            SampleFormat::new(
                container,
                8,
                signed,
                DataLayout::Real,
                Align::Lsb,
                Endian::Little,
            )
            .expect("a valid real 8-bit format")
        };
        match self {
            OutFormat::Cs16 => formats::RS16,
            OutFormat::Cs8 => byte(Container::I8, true),
            OutFormat::Cu8 => byte(Container::U8, false),
        }
    }

    fn component_bytes(self) -> usize {
        match self {
            OutFormat::Cs16 => 2,
            OutFormat::Cs8 | OutFormat::Cu8 => 1,
        }
    }

    /// Full scale and offset of the format: `e = x * scale + offset`.
    fn scale_offset(self) -> (f64, f64) {
        match self {
            OutFormat::Cs16 => (32768.0, 0.0),
            OutFormat::Cs8 => (128.0, 0.0),
            OutFormat::Cu8 => (128.0, 127.5),
        }
    }

    /// The integer at component `i` of the output bytes.
    fn value(self, raw: &[u8], i: usize) -> f64 {
        match self {
            OutFormat::Cs16 => f64::from(i16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
            OutFormat::Cs8 => f64::from(raw[i] as i8),
            OutFormat::Cu8 => f64::from(raw[i]),
        }
    }
}

/// The output format of a `convert_out` entry (its name without `_scalar`).
pub(crate) fn out_format(name: &str) -> OutFormat {
    match name {
        "convert_out_cs16" | "convert_out_real_rs16" => OutFormat::Cs16,
        "convert_out_cs8" | "convert_out_real_rs8" => OutFormat::Cs8,
        "convert_out_cu8" | "convert_out_real_ru8" => OutFormat::Cu8,
        other => unreachable!("no convert_out entry {other}"),
    }
}

/// `convert_out` from C32 to a raw interleaved format, or `convert_out_real` from f32 to the
/// real format of the same encoding (`real`; VOLK converts the same values either way). The
/// entry `<name>_scalar` measures our scalar against CMSIS-DSP's generic C.
pub(crate) struct ConvertOutK {
    entry: BiquadEntry,
    format: OutFormat,
    real: bool,
    input: Aligned<C32>,
    real_input: Aligned<f32>,
    out: Aligned<u8>,
    n: usize,
}

impl ConvertOutK {
    pub(crate) fn new(
        rng: &mut Pcg32,
        layout: Layout,
        format: OutFormat,
        entry: BiquadEntry,
    ) -> Self {
        let bytes = 2 * layout.n * format.component_bytes();
        ConvertOutK {
            entry,
            format,
            real: false,
            input: noise_c32(rng, layout.n, 0.9, layout.skew(8)),
            real_input: Aligned::new(0),
            out: Aligned::skewed(bytes, layout.skew(2 * format.component_bytes())),
            n: layout.n,
        }
    }

    pub(crate) fn real(
        rng: &mut Pcg32,
        layout: Layout,
        format: OutFormat,
        entry: BiquadEntry,
    ) -> Self {
        let mut real_input = Aligned::<f32>::skewed(layout.n, layout.skew(4));
        for v in real_input.iter_mut() {
            *v = rng.unit() * 0.9;
        }
        ConvertOutK {
            entry,
            format,
            real: true,
            input: Aligned::new(0),
            real_input,
            out: Aligned::skewed(
                layout.n * format.component_bytes(),
                layout.skew(format.component_bytes()),
            ),
            n: layout.n,
        }
    }

    /// The number of values converted per call.
    fn values(&self) -> usize {
        if self.real { self.n } else { 2 * self.n }
    }

    /// The input values.
    fn floats(&self) -> Vec<f64> {
        if self.real {
            f32s(&self.real_input)
        } else {
            c32s(&self.input)
        }
    }

    /// The first input value.
    fn input_ptr(&self) -> *const f32 {
        if self.real {
            self.real_input.as_ptr()
        } else {
            self.input.as_ptr().cast::<f32>()
        }
    }
}

#[inline(never)]
fn convert_out<B: ConvertOut<C32>>(
    backend: &B,
    format: &SampleFormat,
    input: &[C32],
    out: &mut [u8],
) {
    let _ = black_box(backend.convert_out(format, black_box(input), out));
}

#[inline(never)]
fn convert_out_real<B: ConvertOutReal<f32>>(
    backend: &B,
    format: &SampleFormat,
    input: &[f32],
    out: &mut [u8],
) {
    let _ = black_box(backend.convert_out_real(format, black_box(input), out));
}

impl Kernel for ConvertOutK {
    fn run(&mut self, which: Impl, k: usize) {
        let format = self.format.format();
        let real_format = &self.format.real_format();
        let (scale, offset) = self.format.scale_offset();
        let values = self.values() as u32;
        for _ in 0..k {
            match which {
                Impl::Ours if self.real => {
                    convert_out_real(&Sdrk, real_format, &self.real_input, &mut self.out);
                }
                Impl::Scalar if self.real => {
                    convert_out_real(&Scalar, real_format, &self.real_input, &mut self.out);
                }
                Impl::Ours => convert_out(&Sdrk, format, &self.input, &mut self.out),
                Impl::Scalar => convert_out(&Scalar, format, &self.input, &mut self.out),
                Impl::Volk => {
                    let input = self.input_ptr();
                    match self.format {
                        // SAFETY: the input holds `values` floats, the output `values` `i16` values
                        // (kept 2-byte aligned by the even skew).
                        OutFormat::Cs16 => unsafe {
                            volk_sys::volk_32f_s32f_convert_16i(
                                self.out.as_mut_ptr().cast(),
                                input,
                                scale as f32,
                                values,
                            );
                        },
                        // SAFETY: the input holds `values` floats, the output `values` bytes.
                        OutFormat::Cs8 => unsafe {
                            volk_sys::volk_32f_s32f_convert_8i(
                                self.out.as_mut_ptr().cast(),
                                input,
                                scale as f32,
                                values,
                            );
                        },
                        // SAFETY: the input holds `values` floats, the output `values` bytes.
                        OutFormat::Cu8 => unsafe {
                            volk_sys::volk_32f_s32f_x2_convert_8u(
                                self.out.as_mut_ptr(),
                                input,
                                scale as f32,
                                offset as f32,
                                values,
                            );
                        },
                    }
                }
                // VOLK's `generic` protokernel of the format, compiled for the level.
                Impl::VolkGeneric => {
                    let values = self.values();
                    // SAFETY: the input holds `values` floats.
                    let input = unsafe { std::slice::from_raw_parts(self.input_ptr(), values) };
                    let out = &mut self.out[..values * self.format.component_bytes()];
                    match self.format {
                        OutFormat::Cs16 => {
                            // SAFETY: the output holds `values` `i16` values (kept 2-byte
                            // aligned by the even skew).
                            let out = unsafe {
                                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), values)
                            };
                            cref_sys::volk_generic::convert_16i(input, scale as f32, out);
                        }
                        OutFormat::Cs8 => {
                            // SAFETY: the output holds `values` bytes.
                            let out = unsafe {
                                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), values)
                            };
                            cref_sys::volk_generic::convert_8i(input, scale as f32, out);
                        }
                        OutFormat::Cu8 => {
                            cref_sys::volk_generic::convert_8u(
                                input,
                                scale as f32,
                                offset as f32,
                                out,
                            );
                        }
                    }
                }
                // KFR's expression of the contract of the level (NaN as 0, the `f64` formula,
                // clamped).
                Impl::Kfr => {
                    let values = self.values();
                    // SAFETY: the input holds `values` floats.
                    let input = unsafe { std::slice::from_raw_parts(self.input_ptr(), values) };
                    cref_sys::kfr_ops::f32_to_u8(
                        input,
                        &mut self.out[..values],
                        scale as f32,
                        offset as f32,
                    );
                }
                Impl::Cmsis => {
                    let input = self.input_ptr();
                    match self.format {
                        // SAFETY: the input holds `values` floats, the output `values` `i16`
                        // values (kept 2-byte aligned by the even skew).
                        OutFormat::Cs16 => unsafe {
                            cref_sys::cmsis_dsp::ffi::arm_float_to_q15(
                                input,
                                self.out.as_mut_ptr().cast(),
                                values,
                            );
                        },
                        // CMSIS-DSP has no offset binary output: CU8 is the Q7 conversion
                        // without its offset (`accuracy` reads the bytes as signed).
                        // SAFETY: the input holds `values` floats, the output `values` bytes.
                        OutFormat::Cs8 | OutFormat::Cu8 => unsafe {
                            cref_sys::cmsis_dsp::ffi::arm_float_to_q7(
                                input,
                                self.out.as_mut_ptr().cast(),
                                values,
                            );
                        },
                    }
                }
                other => unreachable!("convert_out has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        // The ideal output is the unquantised value; the SNR is the quantisation noise (the
        // offset of CU8 is removed from both, so that it does not count as signal).
        let (scale, offset) = self.format.scale_offset();
        let want: Vec<f64> = self.floats().iter().map(|x| x * scale).collect();
        let got: Vec<f64> = if which == Impl::Cmsis && self.format == OutFormat::Cu8 {
            (0..self.values())
                .map(|i| OutFormat::Cs8.value(&self.out, i))
                .collect()
        } else {
            (0..self.values())
                .map(|i| self.format.value(&self.out, i) - offset)
                .collect()
        };
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::VolkGeneric => {
                self.entry == BiquadEntry::Scalar && cref_sys::volk_generic::AVAILABLE
            }
            Impl::Kfr => {
                self.entry == BiquadEntry::Simd
                    && self.format == OutFormat::Cu8
                    && cref_sys::kfr_ops::AVAILABLE
            }
            _ => convert_supports(self.entry, which, volk_sys::AVAILABLE),
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::VolkGeneric => describe_volk_generic(match self.format {
                OutFormat::Cs16 => "volk_32f_s32f_convert_16i_generic",
                OutFormat::Cs8 => "volk_32f_s32f_convert_8i_generic",
                OutFormat::Cu8 => "volk_32f_s32f_x2_convert_8u_generic",
            }),
            Impl::Kfr => describe_kfr_ops(
                "clamp(round(double(select(x == x, x, 0)) * scale + bias), 0, 255) to uint8_t (the CU8 contract: NaN as 0, the f64 formula)",
            ),
            Impl::Cmsis => describe_cmsis(match self.format {
                OutFormat::Cs16 => "arm_float_to_q15 (truncating, saturating)",
                OutFormat::Cs8 => "arm_float_to_q7 (truncating, saturating)",
                OutFormat::Cu8 => {
                    "arm_float_to_q7 (truncating, saturating; the CU8 conversion without its offset)"
                }
            }),
            Impl::Volk => self.volk_functions()[0],
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        match self.format {
            OutFormat::Cs16 => &["volk_32f_s32f_convert_16i"],
            OutFormat::Cs8 => &["volk_32f_s32f_convert_8i"],
            OutFormat::Cu8 => &["volk_32f_s32f_x2_convert_8u"],
        }
    }
}
