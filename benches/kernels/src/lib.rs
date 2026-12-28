//! The measured kernels: for every entry of the benchmark table, the buffers, the call of our
//! kernel, the calls of the comparisons and the accuracy against the f64 reference.
//!
//! The binary `count` drives them; `cargo measure` runs the binary under the profiler of each
//! level and decides which comparison gates which level.

use cref_sys::{KfrBiquad, cmsis_dsp};
use sdrk_kernels::kernels::fft::Scaling;
use sdrk_kernels::{C32, CQ15, ComplexSample, Q15};

mod agc_family;
mod am_family;
mod biquad_family;
mod bit_scramble_family;
mod channelize_family;
mod coding_family;
mod convert_family;
mod costas_family;
mod dot_family;
mod equalize_family;
mod fft_family;
mod fir_family;
mod fm_family;
mod fused_family;
mod gauss_noise_family;
mod halfband_family;
mod ism_family;
mod math_family;
mod morse_family;
mod noise_family;
mod onepole_family;
mod proto_family;
pub mod psk_ber;
mod psk_family;
mod qam_family;
mod rds_family;
mod rds_tx_family;
mod rotate_family;
mod scramble_family;
mod snr_estimate_family;
mod spectrum_family;
mod stereo_family;
mod stereo_tx_family;
mod symbol_family;
mod viterbi_family;
mod xcorr_family;

use agc_family::{AgcK, SquelchK};
use biquad_family::{BiquadK, BiquadRealK};
use convert_family::{ConvertIn, ConvertOutK, ConvertQ15In, in_format, out_format};
use dot_family::{DotC32K, DotCq15K, DotF32K, DotQ15K, ScaleCq15K, ScaleK};
use fft_family::{FftK, FftQ15K, RfftK};
use fir_family::{
    DecimateK, Entry, FirFamK, FirK, INTERP, INTERP_SHORT, INTERP_SHORT_TAPS, INTERP_TAPS, Mode,
    PolyK, PolyRealK, RESAMPLE_DOWN, RESAMPLE_TAPS, RESAMPLE_UP,
};
use fm_family::{FmModK, FmModQ15K, QuadK, QuadQ15K};
use halfband_family::{
    DecimateK as HalfbandK, DecimateRealK as HalfbandRealK, FirDecimateX2K, RealToComplexK,
    ShiftedK,
};
use math_family::{
    ComplexC32K, ComplexCq15K, Op, OscC32K, OscCq15K, RealF32K, RealQ15K, SplitC32K, SplitCq15K,
};
use onepole_family::{DcBlockK, DcBlockRealK, DeemphasisK, PreemphK};
use rotate_family::{RotateK, RotateQ15K};
use spectrum_family::{
    MagK, MagQ15K, MagSqK, MagSqQ15K, PowerDbK, PowerDbQ15K, WindowK, WindowQ15K,
};
use stereo_family::{MatrixCq15K as StereoMatrixCq15K, MatrixK as StereoMatrixK, PllF32K, PllQ15K};

/// Samples per call unless overridden.
pub const N: usize = 4096;

/// An implementation the binary can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Impl {
    /// Our kernel through the facade (the SIMD backend unless the build forces the scalar).
    Ours,
    /// Our portable scalar.
    Scalar,
    /// VOLK, called as GNU Radio calls it.
    Volk,
    /// VOLK's protokernel without fused multiply-add, compiled for the level with
    /// `-ffp-contract=off` (`cref_sys::volk_nofma`).
    VolkNoFma,
    /// VOLK's portable `generic` protokernel, compiled for the level with `-O3
    /// -ffp-contract=off` (`cref_sys::volk_generic`): the scalar reference of a scalar entry.
    VolkGeneric,
    /// The loop of a GNU Radio block that is not a VOLK kernel (`agc_cc`, `pwr_squelch_cc`),
    /// compiled as GNU Radio compiles it.
    GnuRadio,
    /// rustfft, `FftPlanner` (it picks the best planner of the CPU).
    RustFft,
    /// FFTW, single precision, `FFTW_ESTIMATE`, out of place (as GNU Radio's `fft_vcc`).
    Fftw,
    /// FFTW as [`Impl::Fftw`], but in place.
    FftwInPlace,
    /// KissFFT with `FIXED_POINT=16`.
    KissFft,
    /// Ne10's int16 NEON FFT.
    Ne10,
    /// KFR's biquad cascade (`kfr::iir`), compiled for the level of the build.
    Kfr,
    /// CMSIS-DSP's biquad cascades in generic C, compiled for the level of the build.
    Cmsis,
    /// liquid-dsp: the DC blocker (`iirfilt_rrrf`/`iirfilt_crcf` `create_dc_blocker`, portable C),
    /// the halfband decimators (`resamp2`, `firhilbf`; the SIMD dot product of the level for
    /// the SIMD entries, the portable one for the scalar entries) and the channelizer
    /// `firpfbch2_crcf` (with FFTW for the SIMD entry, with liquid's own FFT for the scalar),
    /// and the fast convolution `fftfilt_cccf` of `xcorr_fft` (the same two builds).
    Liquid,
    /// libairspy 1.0.10's real-to-complex converters (`iqconverter_float`, `iqconverter_int16`).
    Airspy,
    /// rand_distr's `StandardNormal` (the Ziggurat method) over rand's `SmallRng`: the
    /// informational Ziggurat row of `gauss_noise`.
    RandDistr,
    /// SLEEF 3.9.0's vectorized `log10f`, `atan2f` and `sincosf` of the level.
    Sleef,
    /// Only the copy that restores the input of an in-place transform before every call. Its
    /// count is the baseline that xtask subtracts from every FFT comparison.
    Restore,
}

impl Impl {
    /// All implementations, in the order of `count info`.
    pub const ALL: [Impl; 18] = [
        Impl::Ours,
        Impl::Scalar,
        Impl::Volk,
        Impl::VolkNoFma,
        Impl::VolkGeneric,
        Impl::GnuRadio,
        Impl::RustFft,
        Impl::Fftw,
        Impl::FftwInPlace,
        Impl::KissFft,
        Impl::Ne10,
        Impl::Kfr,
        Impl::Cmsis,
        Impl::Liquid,
        Impl::Airspy,
        Impl::RandDistr,
        Impl::Sleef,
        Impl::Restore,
    ];

    /// The command-line name.
    pub fn name(self) -> &'static str {
        match self {
            Impl::Ours => "ours",
            Impl::Scalar => "scalar",
            Impl::Volk => "volk",
            Impl::VolkNoFma => "volk-nofma",
            Impl::VolkGeneric => "volk-generic",
            Impl::GnuRadio => "gnuradio",
            Impl::RustFft => "rustfft",
            Impl::Fftw => "fftw",
            Impl::FftwInPlace => "fftw-in-place",
            Impl::KissFft => "kissfft",
            Impl::Ne10 => "ne10",
            Impl::Kfr => "kfr",
            Impl::Cmsis => "cmsis",
            Impl::Liquid => "liquid",
            Impl::Airspy => "airspy",
            Impl::RandDistr => "rand-distr",
            Impl::Sleef => "sleef",
            Impl::Restore => "restore",
        }
    }

    /// Parses the command-line name.
    pub fn parse(s: &str) -> Option<Impl> {
        Impl::ALL.into_iter().find(|i| i.name() == s)
    }
}

/// Buffer layout of a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Samples per call (ignored by the FFTs, whose size is part of the name, and by `viterbi`).
    pub n: usize,
    /// Every buffer starts one complex sample after a 64-byte boundary instead of on it.
    pub misaligned: bool,
}

impl Default for Layout {
    fn default() -> Self {
        Layout {
            n: N,
            misaligned: false,
        }
    }
}

impl Layout {
    /// The byte offset from a 64-byte boundary of a buffer whose samples have `sample_bytes`
    /// bytes: 0, or one sample when misaligned.
    fn skew(self, sample_bytes: usize) -> usize {
        if self.misaligned { sample_bytes } else { 0 }
    }

    /// The skew of a buffer whose element `first` (of `sample_bytes` bytes) is where the
    /// kernel's input starts: that element, not the buffer, is aligned or one sample off.
    fn skew_before(self, sample_bytes: usize, first: usize) -> usize {
        (self.skew(sample_bytes) + 64 - first * sample_bytes % 64) % 64
    }
}

/// PCG32 (the generator of the testkit), seeded per kernel with `1000 + index`.
pub struct Pcg32(u64);

impl Pcg32 {
    /// A generator for `seed`.
    pub fn new(seed: u64) -> Self {
        let mut r = Pcg32(0);
        r.next_u32();
        r.0 = r.0.wrapping_add(seed);
        r.next_u32();
        r
    }

    /// The next 32 random bits.
    pub fn next_u32(&mut self) -> u32 {
        let old = self.0;
        self.0 = old
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        xorshifted.rotate_right((old >> 59) as u32)
    }

    /// Uniform in `[-1, 1)`.
    pub fn unit(&mut self) -> f32 {
        (f64::from(self.next_u32()) / 2_147_483_648.0 - 1.0) as f32
    }
}

/// Bytes of readable padding in front of every [`Aligned`] buffer: enough for an access that
/// rounds a pointer into the buffer down to VOLK's alignment (at most 64 bytes).
const LEAD: usize = 64;

/// A vector whose data starts `skew` bytes after a 64-byte boundary (0: VOLK takes its aligned
/// kernels, and our loads do not straddle cache lines), with at least [`LEAD`] bytes of the
/// same allocation in front of it.
pub struct Aligned<T> {
    v: Vec<T>,
    off: usize,
    len: usize,
}

impl<T: Copy + Default> Aligned<T> {
    /// `len` default-initialised elements on a 64-byte boundary.
    pub fn new(len: usize) -> Self {
        Self::skewed(len, 0)
    }

    /// `len` default-initialised elements, `skew` bytes after a 64-byte boundary.
    ///
    /// # Panics
    /// If `skew` is not a multiple of the element size.
    pub fn skewed(len: usize, skew: usize) -> Self {
        let size = std::mem::size_of::<T>().max(1);
        assert_eq!(
            skew % size,
            0,
            "the skew must be a multiple of the element size"
        );
        let lead = LEAD.div_ceil(size);
        let pad = lead + 64 / size + 1;
        let v = vec![T::default(); len + pad];
        let off = (lead..pad)
            .find(|o| (v.as_ptr() as usize + o * size) % 64 == skew % 64)
            .unwrap_or(lead);
        Aligned { v, off, len }
    }
}

impl<T> std::ops::Deref for Aligned<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.v[self.off..self.off + self.len]
    }
}

impl<T> std::ops::DerefMut for Aligned<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.v[self.off..self.off + self.len]
    }
}

fn noise_c32(rng: &mut Pcg32, n: usize, amp: f32, skew: usize) -> Aligned<C32> {
    let mut v = Aligned::<C32>::skewed(n, skew);
    for s in v.iter_mut() {
        *s = C32::new(rng.unit() * amp, rng.unit() * amp);
    }
    v
}

fn noise_cq15(rng: &mut Pcg32, n: usize, amp: f32, skew: usize) -> Aligned<CQ15> {
    let mut v = Aligned::<CQ15>::skewed(n, skew);
    for s in v.iter_mut() {
        *s = CQ15 {
            re: Q15((rng.unit() * amp) as i16),
            im: Q15((rng.unit() * amp) as i16),
        };
    }
    v
}

/// Signal-to-noise ratio in dB of `got` against `want`; 999 for identical signals.
pub fn snr_db(want: &[f64], got: &[f64]) -> f64 {
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for (w, g) in want.iter().zip(got) {
        sig += w * w;
        err += (w - g) * (w - g);
    }
    if err == 0.0 {
        999.0
    } else {
        10.0 * (sig / err).log10()
    }
}

fn f32s(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v)).collect()
}

fn c32s(x: &[C32]) -> Vec<f64> {
    x.iter()
        .flat_map(|v| [f64::from(v.re), f64::from(v.im)])
        .collect()
}

/// The components of `x` in units of `scale` (1.0: raw Q15 integers).
fn cq15s(x: &[CQ15], scale: f64) -> Vec<f64> {
    x.iter()
        .flat_map(|v| [f64::from(v.re.0) * scale, f64::from(v.im.0) * scale])
        .collect()
}

/// `x` as C32 in Q15 units (exact).
fn cq15_as_c32(x: &[CQ15]) -> Vec<C32> {
    x.iter()
        .map(|v| C32::new(f32::from(v.re.0), f32::from(v.im.0)))
        .collect()
}

/// A prepared measurement.
pub trait Kernel {
    /// Runs the kernel `k` times on the same buffers with implementation `which`, which must be
    /// one that [`Kernel::supports`].
    fn run(&mut self, which: Impl, k: usize);
    /// The SNR in dB of one run of `which` against the f64 reference.
    fn accuracy(&mut self, which: Impl) -> f64;
    /// Whether this build can run `which` for this kernel.
    fn supports(&self, which: Impl) -> bool;
    /// What `which` calls, for the reports.
    fn describe(&self, which: Impl) -> &'static str;
    /// The VOLK functions [`Impl::Volk`] calls.
    fn volk_functions(&self) -> &'static [&'static str] {
        &[]
    }
}

/// All kernel names. The position gives the seed of the input (`1000 + index`), so new kernels
/// are appended; a `<kernel>_scalar`, `<kernel>_airspy`, `<kernel>_fastnoise`,
/// `<kernel>_ziggurat`, `<kernel>_dvbs2`, `<kernel>_svr`, `<kernel>_liquid` or `<kernel>_lut` entry takes the seed of `<kernel>`, so
/// that both entries filter the same input.
pub const KERNELS: [&str; 340] = [
    "convert_cs8",
    "convert_cs16",
    "convert_out_cs16",
    "rotate",
    "fir",
    "fir_decimate",
    "mag_sq",
    "quad_demod",
    "fm_mod",
    "fft_64",
    "fft_1024",
    "fft_4096",
    "fft_cq15_1024",
    "convert_cu8",
    "convert_out_cs8",
    "convert_out_cu8",
    "rotate_cq15",
    "mag_sq_q15",
    "fft_cq15_1024_default",
    "fir_interpolate",
    "resample",
    "fft_cq15_1024_full_scale",
    "rfft_1024",
    "quad_demod_cq15",
    "squelch",
    "squelch_cq15",
    "mag",
    "mag_q15",
    "agc",
    "agc_cq15",
    "dc_block_real",
    "dc_block_real_q15",
    "biquad",
    "biquad_cq15",
    "biquad_real",
    "biquad_real_q15",
    "biquad_scalar",
    "biquad_cq15_scalar",
    "biquad_real_scalar",
    "biquad_real_q15_scalar",
    "convert_out_real_rs16",
    "convert_out_real_rs8",
    "convert_out_real_ru8",
    "deemphasis",
    "deemphasis_q15",
    "dc_block",
    "dc_block_cq15",
    "window",
    "window_cq15",
    "power_db",
    "power_db_q15",
    "fir_interpolate_real",
    "resample_real",
    "fir_interpolate_real_q15",
    "resample_real_q15",
    "fm_mod_cq15",
    "convert_real_rs16",
    "convert_cq15_cs8",
    "convert_cq15_cu8",
    "dot",
    "dot_cq15",
    "dot_real",
    "dot_real_q15",
    "scale",
    "scale_cq15",
    "dc_block_real_scalar",
    "deemphasis_scalar",
    "dc_block_scalar",
    "fft_64_scalar",
    "fft_1024_scalar",
    "fft_4096_scalar",
    "fft_cq15_1024_scalar",
    "fft_cq15_1024_default_scalar",
    "rfft_1024_scalar",
    "convert_cs8_scalar",
    "convert_cs16_scalar",
    "convert_cu8_scalar",
    "convert_real_rs16_scalar",
    "convert_cq15_cs8_scalar",
    "convert_cq15_cu8_scalar",
    "convert_out_cs16_scalar",
    "convert_out_cs8_scalar",
    "convert_out_cu8_scalar",
    "convert_out_real_rs16_scalar",
    "convert_out_real_rs8_scalar",
    "convert_out_real_ru8_scalar",
    "dot_scalar",
    "dot_cq15_scalar",
    "dot_real_scalar",
    "dot_real_q15_scalar",
    "scale_scalar",
    "scale_cq15_scalar",
    "rotate_scalar",
    "rotate_cq15_scalar",
    "fm_mod_scalar",
    "fm_mod_cq15_scalar",
    "fir_cq15",
    "fir_decimate_cq15",
    "fir_interpolate_cq15",
    "resample_cq15",
    "fir_scalar",
    "fir_cq15_scalar",
    "fir_decimate_scalar",
    "fir_decimate_cq15_scalar",
    "fir_interpolate_scalar",
    "fir_interpolate_cq15_scalar",
    "resample_scalar",
    "resample_cq15_scalar",
    "fir_interpolate_real_scalar",
    "fir_interpolate_real_q15_scalar",
    "resample_real_scalar",
    "resample_real_q15_scalar",
    "mag_sq_scalar",
    "mag_sq_q15_scalar",
    "mag_scalar",
    "mag_q15_scalar",
    "window_scalar",
    "window_cq15_scalar",
    "power_db_scalar",
    "power_db_q15_scalar",
    "quad_demod_scalar",
    "quad_demod_cq15_scalar",
    "agc_scalar",
    "halfband_decimate",
    "halfband_decimate_cq15",
    "halfband_decimate_real",
    "halfband_decimate_real_q15",
    "real_to_complex",
    "real_to_complex_cq15",
    "halfband_decimate_scalar",
    "halfband_decimate_cq15_scalar",
    "halfband_decimate_real_scalar",
    "halfband_decimate_real_q15_scalar",
    "real_to_complex_scalar",
    "real_to_complex_cq15_scalar",
    "halfband_ref_fir_decimate",
    "halfband_ref_fir_decimate_cq15",
    "halfband_ref_shifted",
    "halfband_ref_shifted_cq15",
    "real_to_complex_airspy",
    "stereo_matrix",
    "stereo_matrix_cq15",
    "stereo_matrix_scalar",
    "stereo_matrix_cq15_scalar",
    "stereo_pll_scalar",
    "stereo_pll_q15_scalar",
    "preemph_limit",
    "preemph_limit_q15",
    "add",
    "add_cq15",
    "add_real",
    "add_real_q15",
    "mul",
    "mul_cq15",
    "mul_real",
    "mul_real_q15",
    "interleave",
    "interleave_cq15",
    "deinterleave",
    "deinterleave_cq15",
    "add_scalar",
    "add_cq15_scalar",
    "add_real_scalar",
    "add_real_q15_scalar",
    "mul_scalar",
    "mul_cq15_scalar",
    "mul_real_scalar",
    "mul_real_q15_scalar",
    "oscillate",
    "oscillate_cq15",
    "oscillate_scalar",
    "oscillate_cq15_scalar",
    "interleave_scalar",
    "interleave_cq15_scalar",
    "deinterleave_scalar",
    "deinterleave_cq15_scalar",
    "noise_blank",
    "noise_blank_cq15",
    "auto_notch",
    "am_mod",
    "am_mod_cq15",
    "am_mod_scalar",
    "am_mod_cq15_scalar",
    "preemph_limit_stereo",
    "stereo_encode",
    "crc16_ccitt_false",
    "crc16_x25",
    "crc32",
    "crc24_adsb",
    "frame_decode",
    "frame_encode_block",
    "frame_decode_block",
    "symbol_sync",
    "symbol_sync_real",
    "symbol_sync_scalar",
    "costas",
    "costas_scalar",
    "rds_demod_block",
    "rds_decode_block",
    "dot_complex",
    "dot_complex_scalar",
    "equalize",
    "equalize_scalar",
    "rds_shape",
    "stereo_encode_rds",
    "morse_encode_block",
    "morse_decode_block",
    "channelize",
    "channelize_scalar",
    "channelize_block",
    "channel_select_block",
    "channel_bank_channelize",
    "channel_bank_ddc",
    "band_pulse_detect_block",
    "symbol_demap_qam16_block",
    "symbol_demap_qam16_block_lut",
    "symbol_demap_qam16_block_liquid",
    "symbol_demap_qam64_block",
    "symbol_demap_qam64_block_lut",
    "symbol_demap_qam64_block_liquid",
    "costas_qam16",
    "costas_qam16_scalar",
    "equalize_qam16",
    "equalize_qam16_scalar",
    "qam_mod_block",
    "qam_mod_block_liquid",
    "qam_demod_block",
    "psk_demod_block",
    "frame_decode_four_block",
    "qam_soft_bits_qam16",
    "qam_soft_bits_qam16_lut",
    "qam_soft_bits_qam16_liquid",
    "qam_soft_bits_qam64",
    "qam_soft_bits_qam64_lut",
    "qam_soft_bits_qam64_liquid",
    "fir_interpolate_short",
    "fir_interpolate_short_scalar",
    "qam_demod_search_block",
    "costas_qam64",
    "costas_qam64_scalar",
    "equalize_qam64",
    "equalize_qam64_scalar",
    "psk_mod_block",
    "psk_mod_block_liquid",
    "symbol_map_block",
    "symbol_map_block_liquid",
    "symbol_map_block_qpsk",
    "symbol_map_block_qpsk_liquid",
    "symbol_map_block_qam64",
    "symbol_map_block_qam64_liquid",
    "iq_offset_block",
    "qam_acquire_block",
    "qam_frame_encode_block",
    "qam_frame_decode_block",
    "pulse_shape_block",
    "pulse_match_block",
    "pulse_shape_block_liquid",
    "pulse_match_block_liquid",
    "gauss_noise_c32",
    "gauss_noise_f32",
    "gauss_noise_q15",
    "noise_block",
    "gauss_noise_c32_scalar",
    "gauss_noise_f32_scalar",
    "gauss_noise_c32_fastnoise",
    "gauss_noise_f32_fastnoise",
    "gauss_noise_f32_ziggurat",
    "gauss_noise_q15_scalar",
    "scramble_c32_b1",
    "scramble_c32_b2",
    "scramble_c32_b8",
    "scramble_cq15_b2",
    "scramble_cq15_b8",
    "scramble_block",
    "scramble_c32_b1_scalar",
    "scramble_c32_b2_scalar",
    "scramble_c32_b8_scalar",
    "scramble_cq15_b2_scalar",
    "scramble_cq15_b8_scalar",
    "scramble_c32_b2_dvbs2",
    "qam_soft_bits_qpsk",
    "qam_soft_bits_qam256",
    "qam_soft_bits_qam1024",
    "costas_qam256",
    "costas_qam1024",
    "equalize_qam256",
    "equalize_qam1024",
    "bit_scramble_block",
    "bit_descramble_block",
    "symbol_demap_qam256_block",
    "costas_qam256_scalar",
    "equalize_qam256_scalar",
    "qam_mod_qam256_block",
    "qam_mod_qam256_block_liquid",
    "qam_demod_qam256_block",
    "bit_scramble_in_place_block",
    "bit_descramble_in_place_block",
    "costas_qam1024_scalar",
    "equalize_qam1024_scalar",
    "snr_estimate_block",
    "snr_estimate_block_svr",
    "xcorr_fft_n512",
    "xcorr_fft_n4096",
    "xcorr_fft_n512_scalar",
    "xcorr_fft_n4096_scalar",
    "correlate_block",
    "auto_notch_scalar",
    "ddc_scalar",
    "ddc_cq15_scalar",
    "duc_scalar",
    "duc_cq15_scalar",
    "fm_demod_scalar",
    "fm_demod_cq15_scalar",
    "noise_blank_scalar",
    "noise_blank_cq15_scalar",
    "preemph_limit_scalar",
    "preemph_limit_q15_scalar",
    "preemph_limit_stereo_scalar",
    "qam_soft_bits_qam16_scalar",
    "qam_soft_bits_qpsk_scalar",
    "qam_soft_bits_qam256_scalar",
    "qam_soft_bits_qam1024_scalar",
    "rds_shape_scalar",
    "stereo_encode_scalar",
    "stereo_encode_rds_scalar",
    // The SIMD entries of the fused kernels, measured as the facade runs them.
    "ddc",
    "ddc_cq15",
    "duc",
    "duc_cq15",
    "fm_demod",
    "fm_demod_cq15",
    // The Viterbi decoder (per decoded bit).
    "viterbi_k5n4",
    "viterbi_k7n2",
    "viterbi_k7n4",
    "viterbi_k5n4_scalar",
    "viterbi_k7n2_scalar",
    "viterbi_k7n4_scalar",
    // The channel-coding blocks of DAB (information).
    "depuncture_block",
    "bit_deinterleave_block",
    "viterbi_block",
];

/// The library of a soft-bit entry by its name: `_lut` GNU Radio's look-up table, `_liquid`
/// liquid-dsp, otherwise GNU Radio's `calc_soft_dec`.
fn soft_ref_of(name: &str) -> qam_family::SoftRef {
    if name.ends_with("_lut") {
        qam_family::SoftRef::GrLut
    } else if name.ends_with("_liquid") {
        qam_family::SoftRef::Liquid
    } else {
        qam_family::SoftRef::GrCalc
    }
}

/// Prepares the measurement `name` with `layout` (the FFT sizes and the steps of the `viterbi`
/// entries are fixed by the name).
pub fn prepare(name: &str, layout: Layout) -> Option<Box<dyn Kernel>> {
    KERNELS.iter().position(|k| *k == name)?;
    let seed_of = name
        .strip_suffix("_scalar")
        .or_else(|| name.strip_suffix("_airspy"))
        .or_else(|| name.strip_suffix("_fastnoise"))
        .or_else(|| name.strip_suffix("_ziggurat"))
        .or_else(|| name.strip_suffix("_dvbs2"))
        .or_else(|| name.strip_suffix("_svr"))
        .or_else(|| name.strip_suffix("_liquid"))
        .or_else(|| name.strip_suffix("_lut"))
        .unwrap_or(name);
    // An entry without an entry of its base name (`stereo_pll_scalar`: `stereo_pll` has no SIMD
    // entry) takes the seed of its own position.
    let idx = KERNELS
        .iter()
        .position(|k| *k == seed_of)
        .or_else(|| KERNELS.iter().position(|k| *k == name))? as u64;
    let (simd, scalar) = (BiquadEntry::Simd, BiquadEntry::Scalar);
    let entry = if name.ends_with("_scalar") {
        scalar
    } else {
        simd
    };
    let c32 = |c: C32| (c.re, c.im);
    let cq15 = |c: CQ15| (c.re.0, c.im.0);
    let mut rng = Pcg32::new(1000 + idx);
    let rng = &mut rng;
    Some(match name {
        "convert_cs8"
        | "convert_cs16"
        | "convert_cu8"
        | "convert_real_rs16"
        | "convert_cs8_scalar"
        | "convert_cs16_scalar"
        | "convert_cu8_scalar"
        | "convert_real_rs16_scalar" => {
            Box::new(ConvertIn::new(rng, layout, in_format(seed_of), entry))
        }
        "convert_cq15_cs8"
        | "convert_cq15_cu8"
        | "convert_cq15_cs8_scalar"
        | "convert_cq15_cu8_scalar" => {
            Box::new(ConvertQ15In::new(rng, layout, in_format(seed_of), entry))
        }
        "convert_out_cs16"
        | "convert_out_cs8"
        | "convert_out_cu8"
        | "convert_out_cs16_scalar"
        | "convert_out_cs8_scalar"
        | "convert_out_cu8_scalar" => {
            Box::new(ConvertOutK::new(rng, layout, out_format(seed_of), entry))
        }
        "convert_out_real_rs16"
        | "convert_out_real_rs8"
        | "convert_out_real_ru8"
        | "convert_out_real_rs16_scalar"
        | "convert_out_real_rs8_scalar"
        | "convert_out_real_ru8_scalar" => {
            Box::new(ConvertOutK::real(rng, layout, out_format(seed_of), entry))
        }
        "rotate" => Box::new(RotateK::new(rng, layout, simd)),
        "rotate_cq15" => Box::new(RotateQ15K::new(rng, layout, simd)),
        "rotate_scalar" => Box::new(RotateK::new(rng, layout, scalar)),
        "rotate_cq15_scalar" => Box::new(RotateQ15K::new(rng, layout, scalar)),
        "fir" => Box::new(FirK::new(rng, layout)),
        "fir_decimate" => Box::new(DecimateK::new(rng, layout)),
        "fir_interpolate" => Box::new(PolyK::new(rng, layout, INTERP_TAPS, INTERP, 1)),
        "fir_interpolate_short" => {
            Box::new(PolyK::new(rng, layout, INTERP_SHORT_TAPS, INTERP_SHORT, 1))
        }
        "resample" => Box::new(PolyK::new(
            rng,
            layout,
            RESAMPLE_TAPS,
            RESAMPLE_UP,
            RESAMPLE_DOWN,
        )),
        "fir_interpolate_real" => {
            Box::new(PolyRealK::<f32>::new(rng, layout, INTERP_TAPS, INTERP, 1))
        }
        "resample_real" => Box::new(PolyRealK::<f32>::new(
            rng,
            layout,
            RESAMPLE_TAPS,
            RESAMPLE_UP,
            RESAMPLE_DOWN,
        )),
        "fir_interpolate_real_q15" => {
            Box::new(PolyRealK::<Q15>::new(rng, layout, INTERP_TAPS, INTERP, 1))
        }
        "resample_real_q15" => Box::new(PolyRealK::<Q15>::new(
            rng,
            layout,
            RESAMPLE_TAPS,
            RESAMPLE_UP,
            RESAMPLE_DOWN,
        )),
        "mag_sq" => Box::new(MagSqK::new(rng, layout, simd)),
        "mag_sq_q15" => Box::new(MagSqQ15K::new(rng, layout, simd)),
        "mag_sq_scalar" => Box::new(MagSqK::new(rng, layout, scalar)),
        "mag_sq_q15_scalar" => Box::new(MagSqQ15K::new(rng, layout, scalar)),
        "quad_demod" => Box::new(QuadK::new(rng, layout, false)),
        "quad_demod_cq15" => Box::new(QuadQ15K::new(rng, layout, false)),
        "quad_demod_scalar" => Box::new(QuadK::new(rng, layout, true)),
        "quad_demod_cq15_scalar" => Box::new(QuadQ15K::new(rng, layout, true)),
        "fm_mod" => Box::new(FmModK::new(rng, layout, simd)),
        "fm_mod_cq15" => Box::new(FmModQ15K::new(rng, layout, simd)),
        "fm_mod_scalar" => Box::new(FmModK::new(rng, layout, scalar)),
        "fm_mod_cq15_scalar" => Box::new(FmModQ15K::new(rng, layout, scalar)),
        "squelch" => Box::new(SquelchK::<C32>::new(rng, layout)),
        "squelch_cq15" => Box::new(SquelchK::<CQ15>::new(rng, layout)),
        "mag" => Box::new(MagK::new(rng, layout, simd)),
        "mag_q15" => Box::new(MagQ15K::new(rng, layout, simd)),
        "window" => Box::new(WindowK::new(rng, layout, simd)),
        "window_cq15" => Box::new(WindowQ15K::new(rng, layout, simd)),
        "power_db" => Box::new(PowerDbK::new(rng, layout, simd)),
        "power_db_q15" => Box::new(PowerDbQ15K::new(rng, layout, simd)),
        "mag_scalar" => Box::new(MagK::new(rng, layout, scalar)),
        "mag_q15_scalar" => Box::new(MagQ15K::new(rng, layout, scalar)),
        "window_scalar" => Box::new(WindowK::new(rng, layout, scalar)),
        "window_cq15_scalar" => Box::new(WindowQ15K::new(rng, layout, scalar)),
        "power_db_scalar" => Box::new(PowerDbK::new(rng, layout, scalar)),
        "power_db_q15_scalar" => Box::new(PowerDbQ15K::new(rng, layout, scalar)),
        "halfband_decimate" | "halfband_decimate_scalar" => {
            Box::new(HalfbandK::<C32>::new(rng, layout, entry))
        }
        "halfband_decimate_cq15" | "halfband_decimate_cq15_scalar" => {
            Box::new(HalfbandK::<CQ15>::new(rng, layout, entry))
        }
        "halfband_decimate_real" | "halfband_decimate_real_scalar" => {
            Box::new(HalfbandRealK::<f32>::new(rng, layout, entry))
        }
        "halfband_decimate_real_q15" | "halfband_decimate_real_q15_scalar" => {
            Box::new(HalfbandRealK::<Q15>::new(rng, layout, entry))
        }
        "real_to_complex" | "real_to_complex_scalar" | "real_to_complex_airspy" => {
            Box::new(RealToComplexK::<C32>::new(rng, layout, entry))
        }
        "real_to_complex_cq15" | "real_to_complex_cq15_scalar" => {
            Box::new(RealToComplexK::<CQ15>::new(rng, layout, entry))
        }
        "halfband_ref_fir_decimate" => Box::new(FirDecimateX2K::<C32>::new(rng, layout)),
        "halfband_ref_fir_decimate_cq15" => Box::new(FirDecimateX2K::<CQ15>::new(rng, layout)),
        "halfband_ref_shifted" => Box::new(ShiftedK::<C32>::new(rng, layout)),
        "halfband_ref_shifted_cq15" => Box::new(ShiftedK::<CQ15>::new(rng, layout)),
        "stereo_matrix" | "stereo_matrix_scalar" => {
            Box::new(StereoMatrixK::new(rng, layout, entry))
        }
        "stereo_matrix_cq15" | "stereo_matrix_cq15_scalar" => {
            Box::new(StereoMatrixCq15K::new(rng, layout, entry))
        }
        "stereo_pll_scalar" => Box::new(PllF32K::new(rng, layout)),
        "stereo_pll_q15_scalar" => Box::new(PllQ15K::new(rng, layout)),
        "agc" => Box::new(AgcK::<C32>::new(rng, layout, false)),
        "agc_cq15" => Box::new(AgcK::<CQ15>::new(rng, layout, false)),
        "agc_scalar" => Box::new(AgcK::<C32>::new(rng, layout, true)),
        "dc_block_real" => Box::new(DcBlockRealK::<f32>::new(rng, layout, simd)),
        "dc_block_real_q15" => Box::new(DcBlockRealK::<Q15>::new(rng, layout, simd)),
        "dc_block_real_scalar" => Box::new(DcBlockRealK::<f32>::new(rng, layout, scalar)),
        "deemphasis" => Box::new(DeemphasisK::<f32>::new(rng, layout, simd)),
        "deemphasis_q15" => Box::new(DeemphasisK::<Q15>::new(rng, layout, simd)),
        "deemphasis_scalar" => Box::new(DeemphasisK::<f32>::new(rng, layout, scalar)),
        "preemph_limit" | "preemph_limit_scalar" => Box::new(PreemphK::<f32>::new(rng, layout)),
        "preemph_limit_q15" | "preemph_limit_q15_scalar" => {
            Box::new(PreemphK::<Q15>::new(rng, layout))
        }
        "noise_blank" | "noise_blank_scalar" => {
            Box::new(noise_family::NoiseBlankK::<C32>::new(rng, layout))
        }
        "noise_blank_cq15" | "noise_blank_cq15_scalar" => {
            Box::new(noise_family::NoiseBlankK::<CQ15>::new(rng, layout))
        }
        "auto_notch" | "auto_notch_scalar" => Box::new(noise_family::AutoNotchK::new(rng, layout)),
        "ddc" | "ddc_scalar" => Box::new(fused_family::DdcK::<C32>::new(rng, layout, entry)),
        "ddc_cq15" | "ddc_cq15_scalar" => {
            Box::new(fused_family::DdcK::<CQ15>::new(rng, layout, entry))
        }
        "duc" | "duc_scalar" => Box::new(fused_family::DucK::<C32>::new(rng, layout, entry)),
        "duc_cq15" | "duc_cq15_scalar" => {
            Box::new(fused_family::DucK::<CQ15>::new(rng, layout, entry))
        }
        "fm_demod" | "fm_demod_scalar" => {
            Box::new(fused_family::FmDemodK::<C32>::new(rng, layout, entry))
        }
        "fm_demod_cq15" | "fm_demod_cq15_scalar" => {
            Box::new(fused_family::FmDemodK::<CQ15>::new(rng, layout, entry))
        }
        "am_mod" | "am_mod_scalar" => Box::new(am_family::AmModC32K::new(rng, layout, entry)),
        "am_mod_cq15" | "am_mod_cq15_scalar" => {
            Box::new(am_family::AmModCq15K::new(rng, layout, entry))
        }
        "preemph_limit_stereo" | "preemph_limit_stereo_scalar" => {
            Box::new(stereo_tx_family::PreemphStereoK::new(rng, layout))
        }
        "stereo_encode" | "stereo_encode_scalar" => {
            Box::new(stereo_tx_family::StereoEncodeK::new(rng, layout))
        }
        "rds_shape" | "rds_shape_scalar" => Box::new(rds_tx_family::RdsShapeK::new(rng, layout)),
        "stereo_encode_rds" | "stereo_encode_rds_scalar" => {
            Box::new(rds_tx_family::StereoEncodeRdsK::new(rng, layout))
        }
        "crc16_ccitt_false" => Box::new(proto_family::CrcK::new(
            rng,
            layout,
            proto_family::Crc::Ibm3740,
        )),
        "crc16_x25" => Box::new(proto_family::CrcK::new(
            rng,
            layout,
            proto_family::Crc::IbmSdlc,
        )),
        "crc32" => Box::new(proto_family::CrcK::new(
            rng,
            layout,
            proto_family::Crc::IsoHdlc,
        )),
        "crc24_adsb" => Box::new(proto_family::CrcK::new(
            rng,
            layout,
            proto_family::Crc::Fff409,
        )),
        "frame_decode" => Box::new(proto_family::FrameDecodeK::new(rng, layout)),
        "frame_encode_block" => Box::new(proto_family::FrameEncodeBlockK::new(rng, layout)),
        "frame_decode_block" => Box::new(proto_family::FrameDecodeBlockK::new(rng, layout)),
        "symbol_sync" => Box::new(symbol_family::SymbolSyncK::c32(rng, layout, false)),
        "symbol_sync_scalar" => Box::new(symbol_family::SymbolSyncK::c32(rng, layout, true)),
        "symbol_sync_real" => Box::new(symbol_family::SymbolSyncK::f32(rng, layout)),
        "costas" => Box::new(costas_family::CostasK::new(rng, layout, false)),
        "costas_scalar" => Box::new(costas_family::CostasK::new(rng, layout, true)),
        "rds_demod_block" => Box::new(rds_family::RdsDemodBlockK::new(rng, layout)),
        "rds_decode_block" => Box::new(rds_family::RdsDecodeBlockK::new(rng, layout)),
        "morse_encode_block" => Box::new(morse_family::MorseEncodeBlockK::new(rng, layout)),
        "morse_decode_block" => Box::new(morse_family::MorseDecodeBlockK::new(rng, layout)),
        "dot_complex" | "dot_complex_scalar" => {
            Box::new(equalize_family::DotComplexK::new(rng, layout, entry))
        }
        "equalize" => Box::new(equalize_family::EqualizeK::new(rng, layout, false)),
        "equalize_scalar" => Box::new(equalize_family::EqualizeK::new(rng, layout, true)),
        "xcorr_fft_n512" | "xcorr_fft_n512_scalar" => Box::new(xcorr_family::XcorrK::new(
            rng,
            layout,
            127,
            512,
            512,
            name.ends_with("_scalar"),
        )),
        "xcorr_fft_n4096" | "xcorr_fft_n4096_scalar" => Box::new(xcorr_family::XcorrK::new(
            rng,
            layout,
            1023,
            4096,
            4096,
            name.ends_with("_scalar"),
        )),
        "correlate_block" => Box::new(xcorr_family::CorrelateBlockK::new(rng, layout)),
        "channelize" => Box::new(channelize_family::ChannelizeK::new(rng, layout, false)),
        "channelize_scalar" => Box::new(channelize_family::ChannelizeK::new(rng, layout, true)),
        "channelize_block" => Box::new(channelize_family::ChannelizeBlockK::new(rng, layout)),
        "symbol_demap_qam16_block"
        | "symbol_demap_qam16_block_lut"
        | "symbol_demap_qam16_block_liquid" => Box::new(qam_family::SymbolDemapQamBlockK::new(
            rng,
            layout,
            sdrk_core::kernels::constellation::Qam::Qam16,
            soft_ref_of(name),
        )),
        "symbol_demap_qam64_block"
        | "symbol_demap_qam64_block_lut"
        | "symbol_demap_qam64_block_liquid" => Box::new(qam_family::SymbolDemapQamBlockK::new(
            rng,
            layout,
            sdrk_core::kernels::constellation::Qam::Qam64,
            soft_ref_of(name),
        )),
        "symbol_demap_qam256_block" => Box::new(qam_family::SymbolDemapQamBlockK::new(
            rng,
            layout,
            sdrk_core::kernels::constellation::Qam::Qam256,
            qam_family::SoftRef::None,
        )),
        "qam_soft_bits_qam16"
        | "qam_soft_bits_qam16_lut"
        | "qam_soft_bits_qam16_liquid"
        | "qam_soft_bits_qam16_scalar" => Box::new(qam_family::QamSoftBitsK::new(
            rng,
            layout,
            sdrk_core::kernels::constellation::Qam::Qam16,
            soft_ref_of(name),
        )),
        "qam_soft_bits_qam64" | "qam_soft_bits_qam64_lut" | "qam_soft_bits_qam64_liquid" => {
            Box::new(qam_family::QamSoftBitsK::new(
                rng,
                layout,
                sdrk_core::kernels::constellation::Qam::Qam64,
                soft_ref_of(name),
            ))
        }
        "qam_soft_bits_qpsk" | "qam_soft_bits_qpsk_scalar" => {
            Box::new(qam_family::QamSoftBitsK::new(
                rng,
                layout,
                sdrk_core::kernels::constellation::Qam::Qpsk,
                qam_family::SoftRef::None,
            ))
        }
        "qam_soft_bits_qam256" | "qam_soft_bits_qam256_scalar" => {
            Box::new(qam_family::QamSoftBitsK::new(
                rng,
                layout,
                sdrk_core::kernels::constellation::Qam::Qam256,
                qam_family::SoftRef::None,
            ))
        }
        "qam_soft_bits_qam1024" | "qam_soft_bits_qam1024_scalar" => {
            Box::new(qam_family::QamSoftBitsK::new(
                rng,
                layout,
                sdrk_core::kernels::constellation::Qam::Qam1024,
                qam_family::SoftRef::None,
            ))
        }
        "costas_qam16"
        | "costas_qam16_scalar"
        | "costas_qam64"
        | "costas_qam64_scalar"
        | "costas_qam256"
        | "costas_qam256_scalar"
        | "costas_qam1024"
        | "costas_qam1024_scalar" => Box::new(qam_family::CostasQamK::new(
            rng,
            layout,
            qam_of(seed_of),
            name.ends_with("_scalar"),
        )),
        "equalize_qam16"
        | "equalize_qam16_scalar"
        | "equalize_qam64"
        | "equalize_qam64_scalar"
        | "equalize_qam256"
        | "equalize_qam256_scalar"
        | "equalize_qam1024"
        | "equalize_qam1024_scalar" => Box::new(qam_family::EqualizeQamK::new(
            rng,
            layout,
            qam_of(seed_of),
            name.ends_with("_scalar"),
        )),
        "qam_mod_block" | "qam_mod_block_liquid" => Box::new(qam_family::QamModBlockK::new(
            rng,
            layout,
            sdrk_core::kernels::constellation::Qam::Qam16,
            name.ends_with("_liquid"),
        )),
        "qam_mod_qam256_block" | "qam_mod_qam256_block_liquid" => {
            Box::new(qam_family::QamModBlockK::new(
                rng,
                layout,
                sdrk_core::kernels::constellation::Qam::Qam256,
                name.ends_with("_liquid"),
            ))
        }
        "psk_mod_block" | "psk_mod_block_liquid" => Box::new(qam_family::PskModBlockK::new(
            rng,
            layout,
            name.ends_with("_liquid"),
        )),
        "symbol_map_block" => Box::new(qam_family::SymbolMapBlockK::new(
            rng,
            layout,
            qam_family::MapKind::Qam16,
            false,
        )),
        "symbol_map_block_liquid" => Box::new(qam_family::SymbolMapBlockK::new(
            rng,
            layout,
            qam_family::MapKind::Qam16,
            true,
        )),
        "symbol_map_block_qpsk" => Box::new(qam_family::SymbolMapBlockK::new(
            rng,
            layout,
            qam_family::MapKind::Qpsk,
            false,
        )),
        "symbol_map_block_qpsk_liquid" => Box::new(qam_family::SymbolMapBlockK::new(
            rng,
            layout,
            qam_family::MapKind::Qpsk,
            true,
        )),
        "symbol_map_block_qam64" => Box::new(qam_family::SymbolMapBlockK::new(
            rng,
            layout,
            qam_family::MapKind::Qam64,
            false,
        )),
        "symbol_map_block_qam64_liquid" => Box::new(qam_family::SymbolMapBlockK::new(
            rng,
            layout,
            qam_family::MapKind::Qam64,
            true,
        )),
        "iq_offset_block" => Box::new(qam_family::IqOffsetBlockK::new(rng, layout)),
        "qam_acquire_block" => Box::new(qam_family::QamAcquireBlockK::new(rng, layout)),
        "qam_frame_encode_block" => Box::new(qam_family::QamFrameEncodeBlockK::new(rng, layout)),
        "qam_frame_decode_block" => Box::new(qam_family::QamFrameDecodeBlockK::new(rng, layout)),
        "pulse_shape_block" => Box::new(qam_family::PulseShapeBlockK::new(rng, layout, false)),
        "pulse_shape_block_liquid" => {
            Box::new(qam_family::PulseShapeBlockK::new(rng, layout, true))
        }
        "pulse_match_block" => Box::new(qam_family::PulseMatchBlockK::new(rng, layout, false)),
        "pulse_match_block_liquid" => {
            Box::new(qam_family::PulseMatchBlockK::new(rng, layout, true))
        }
        "gauss_noise_c32" | "gauss_noise_c32_scalar" | "gauss_noise_c32_fastnoise" => {
            Box::new(gauss_noise_family::GaussNoiseC32K::new(rng, layout))
        }
        "gauss_noise_f32"
        | "gauss_noise_f32_scalar"
        | "gauss_noise_f32_fastnoise"
        | "gauss_noise_f32_ziggurat" => {
            Box::new(gauss_noise_family::GaussNoiseF32K::new(rng, layout))
        }
        "gauss_noise_q15" | "gauss_noise_q15_scalar" => {
            Box::new(gauss_noise_family::GaussNoiseQ15K::new(rng, layout))
        }
        "noise_block" => Box::new(gauss_noise_family::NoiseBlockK::new(rng, layout)),
        "viterbi_k5n4" | "viterbi_k5n4_scalar" => Box::new(viterbi_family::ViterbiK::new(
            rng,
            viterbi_family::STEPS_K5N4,
            viterbi_family::tetra_code(),
            entry,
        )),
        "viterbi_k7n2" | "viterbi_k7n2_scalar" => Box::new(viterbi_family::ViterbiK::new(
            rng,
            viterbi_family::STEPS_K7N2,
            sdrk_kernels::kernels::conv::ConvCode::K7_R2,
            entry,
        )),
        "viterbi_k7n4" | "viterbi_k7n4_scalar" => Box::new(viterbi_family::ViterbiK::new(
            rng,
            viterbi_family::STEPS_K7N4,
            viterbi_family::dab_code(),
            entry,
        )),
        "depuncture_block" => Box::new(coding_family::DepunctureBlockK::new(rng, layout)),
        "bit_deinterleave_block" => {
            Box::new(coding_family::BitDeinterleaveBlockK::new(rng, layout))
        }
        "viterbi_block" => Box::new(coding_family::ViterbiBlockK::new(rng)),
        "scramble_c32_b1" | "scramble_c32_b1_scalar" => {
            Box::new(scramble_family::ScrambleC32K::new(rng, layout, 1, entry))
        }
        "scramble_c32_b2" | "scramble_c32_b2_scalar" | "scramble_c32_b2_dvbs2" => {
            Box::new(scramble_family::ScrambleC32K::new(rng, layout, 2, entry))
        }
        "scramble_c32_b8" | "scramble_c32_b8_scalar" => {
            Box::new(scramble_family::ScrambleC32K::new(rng, layout, 8, entry))
        }
        "scramble_cq15_b2" | "scramble_cq15_b2_scalar" => {
            Box::new(scramble_family::ScrambleCq15K::new(rng, layout, 2, entry))
        }
        "scramble_cq15_b8" | "scramble_cq15_b8_scalar" => {
            Box::new(scramble_family::ScrambleCq15K::new(rng, layout, 8, entry))
        }
        "scramble_block" => Box::new(scramble_family::ScrambleBlockK::new(rng, layout)),
        "snr_estimate_block" => Box::new(snr_estimate_family::SnrEstimateBlockK::new(
            rng, layout, false,
        )),
        "snr_estimate_block_svr" => Box::new(snr_estimate_family::SnrEstimateBlockK::new(
            rng, layout, true,
        )),
        "bit_scramble_block" => {
            Box::new(bit_scramble_family::ScrambleBlockK::new(rng, layout, false))
        }
        "bit_descramble_block" => {
            Box::new(bit_scramble_family::ScrambleBlockK::new(rng, layout, true))
        }
        "bit_scramble_in_place_block" => {
            Box::new(bit_scramble_family::ScrambleBlockK::new(rng, layout, false).in_place())
        }
        "bit_descramble_in_place_block" => {
            Box::new(bit_scramble_family::ScrambleBlockK::new(rng, layout, true).in_place())
        }
        "psk_demod_block" => Box::new(psk_family::PskDemodBlockK::new(rng, layout)),
        "qam_demod_block" => Box::new(qam_family::QamDemodBlockK::new(
            rng,
            layout,
            sdrk_core::kernels::constellation::Qam::Qam16,
        )),
        "qam_demod_qam256_block" => Box::new(qam_family::QamDemodBlockK::new(
            rng,
            layout,
            sdrk_core::kernels::constellation::Qam::Qam256,
        )),
        "qam_demod_search_block" => Box::new(qam_family::QamDemodSearchK::new(rng, layout)),
        "frame_decode_four_block" => Box::new(qam_family::FrameDecodeFourBlockK::new(rng, layout)),
        "channel_select_block" => {
            Box::new(channelize_family::ChannelSelectBlockK::new(rng, layout))
        }
        "channel_bank_channelize" => Box::new(channelize_family::ChannelBankK::new(rng, layout)),
        "channel_bank_ddc" => Box::new(channelize_family::DdcBankK::new(rng, layout)),
        "band_pulse_detect_block" => Box::new(ism_family::BandPulseDetectBlockK::new(rng, layout)),
        "dc_block" => Box::new(DcBlockK::<C32>::new(rng, layout, simd)),
        "dc_block_cq15" => Box::new(DcBlockK::<CQ15>::new(rng, layout, simd)),
        "dc_block_scalar" => Box::new(DcBlockK::<C32>::new(rng, layout, scalar)),
        "biquad" => Box::new(BiquadK::new(rng, layout, simd, c32)),
        "biquad_cq15" => Box::new(BiquadK::new(rng, layout, simd, cq15)),
        "biquad_real" => Box::new(BiquadRealK::<f32>::new(rng, layout, simd)),
        "biquad_real_q15" => Box::new(BiquadRealK::<Q15>::new(rng, layout, simd)),
        "biquad_scalar" => Box::new(BiquadK::new(rng, layout, scalar, c32)),
        "biquad_cq15_scalar" => Box::new(BiquadK::new(rng, layout, scalar, cq15)),
        "biquad_real_scalar" => Box::new(BiquadRealK::<f32>::new(rng, layout, scalar)),
        "biquad_real_q15_scalar" => Box::new(BiquadRealK::<Q15>::new(rng, layout, scalar)),
        "fft_64" | "fft_64_scalar" => Box::new(FftK::new(rng, 64)),
        "fft_1024" | "fft_1024_scalar" => Box::new(FftK::new(rng, 1024)),
        "fft_4096" | "fft_4096_scalar" => Box::new(FftK::new(rng, 4096)),
        "fft_cq15_1024" | "fft_cq15_1024_scalar" => {
            Box::new(FftQ15K::new(rng, 1024, Scaling::BlockFloat, 8000.0))
        }
        "fft_cq15_1024_default" | "fft_cq15_1024_default_scalar" => {
            Box::new(FftQ15K::new(rng, 1024, Scaling::Default, 8000.0))
        }
        "rfft_1024" | "rfft_1024_scalar" => Box::new(RfftK::new(rng, 1024)),
        "dot" => Box::new(DotC32K::new(rng, layout, simd)),
        "dot_cq15" => Box::new(DotCq15K::new(rng, layout, simd)),
        "dot_real" => Box::new(DotF32K::new(rng, layout, simd)),
        "dot_real_q15" => Box::new(DotQ15K::new(rng, layout, simd)),
        "add" | "add_scalar" => Box::new(ComplexC32K::new(rng, layout, entry, Op::Add)),
        "add_cq15" | "add_cq15_scalar" => Box::new(ComplexCq15K::new(rng, layout, entry, Op::Add)),
        "add_real" | "add_real_scalar" => Box::new(RealF32K::new(rng, layout, entry, Op::Add)),
        "add_real_q15" | "add_real_q15_scalar" => {
            Box::new(RealQ15K::new(rng, layout, entry, Op::Add))
        }
        "mul" | "mul_scalar" => Box::new(ComplexC32K::new(rng, layout, entry, Op::Mul)),
        "mul_cq15" | "mul_cq15_scalar" => Box::new(ComplexCq15K::new(rng, layout, entry, Op::Mul)),
        "mul_real" | "mul_real_scalar" => Box::new(RealF32K::new(rng, layout, entry, Op::Mul)),
        "mul_real_q15" | "mul_real_q15_scalar" => {
            Box::new(RealQ15K::new(rng, layout, entry, Op::Mul))
        }
        "oscillate" | "oscillate_scalar" => Box::new(OscC32K::new(layout, entry)),
        "oscillate_cq15" | "oscillate_cq15_scalar" => Box::new(OscCq15K::new(layout, entry)),
        "interleave" | "interleave_scalar" => Box::new(SplitC32K::new(rng, layout, entry, false)),
        "interleave_cq15" | "interleave_cq15_scalar" => {
            Box::new(SplitCq15K::new(rng, layout, entry, false))
        }
        "deinterleave" | "deinterleave_scalar" => {
            Box::new(SplitC32K::new(rng, layout, entry, true))
        }
        "deinterleave_cq15" | "deinterleave_cq15_scalar" => {
            Box::new(SplitCq15K::new(rng, layout, entry, true))
        }
        "scale" => Box::new(ScaleK::new(rng, layout, simd)),
        "scale_cq15" => Box::new(ScaleCq15K::new(rng, layout, simd)),
        "dot_scalar" => Box::new(DotC32K::new(rng, layout, scalar)),
        "dot_cq15_scalar" => Box::new(DotCq15K::new(rng, layout, scalar)),
        "dot_real_scalar" => Box::new(DotF32K::new(rng, layout, scalar)),
        "dot_real_q15_scalar" => Box::new(DotQ15K::new(rng, layout, scalar)),
        "scale_scalar" => Box::new(ScaleK::new(rng, layout, scalar)),
        "scale_cq15_scalar" => Box::new(ScaleCq15K::new(rng, layout, scalar)),
        "fir_cq15" => Box::new(FirFamK::<CQ15>::new(rng, layout, Mode::Fir, Entry::Simd)),
        "fir_decimate_cq15" => Box::new(FirFamK::<CQ15>::new(
            rng,
            layout,
            Mode::Decimate,
            Entry::Simd,
        )),
        "fir_interpolate_cq15" => Box::new(FirFamK::<CQ15>::new(
            rng,
            layout,
            Mode::Interpolate,
            Entry::Simd,
        )),
        "resample_cq15" => Box::new(FirFamK::<CQ15>::new(
            rng,
            layout,
            Mode::Resample,
            Entry::Simd,
        )),
        "fir_scalar" => Box::new(FirFamK::<C32>::new(rng, layout, Mode::Fir, Entry::Scalar)),
        "fir_cq15_scalar" => Box::new(FirFamK::<CQ15>::new(rng, layout, Mode::Fir, Entry::Scalar)),
        "fir_decimate_scalar" => Box::new(FirFamK::<C32>::new(
            rng,
            layout,
            Mode::Decimate,
            Entry::Scalar,
        )),
        "fir_decimate_cq15_scalar" => Box::new(FirFamK::<CQ15>::new(
            rng,
            layout,
            Mode::Decimate,
            Entry::Scalar,
        )),
        "fir_interpolate_scalar" => Box::new(FirFamK::<C32>::new(
            rng,
            layout,
            Mode::Interpolate,
            Entry::Scalar,
        )),
        "fir_interpolate_short_scalar" => Box::new(FirFamK::<C32>::new(
            rng,
            layout,
            Mode::InterpolateShort,
            Entry::Scalar,
        )),
        "fir_interpolate_cq15_scalar" => Box::new(FirFamK::<CQ15>::new(
            rng,
            layout,
            Mode::Interpolate,
            Entry::Scalar,
        )),
        "resample_scalar" => Box::new(FirFamK::<C32>::new(
            rng,
            layout,
            Mode::Resample,
            Entry::Scalar,
        )),
        "resample_cq15_scalar" => Box::new(FirFamK::<CQ15>::new(
            rng,
            layout,
            Mode::Resample,
            Entry::Scalar,
        )),
        "fir_interpolate_real_scalar" => Box::new(FirFamK::<f32>::new(
            rng,
            layout,
            Mode::Interpolate,
            Entry::Scalar,
        )),
        "fir_interpolate_real_q15_scalar" => Box::new(FirFamK::<Q15>::new(
            rng,
            layout,
            Mode::Interpolate,
            Entry::Scalar,
        )),
        "resample_real_scalar" => Box::new(FirFamK::<f32>::new(
            rng,
            layout,
            Mode::Resample,
            Entry::Scalar,
        )),
        "resample_real_q15_scalar" => Box::new(FirFamK::<Q15>::new(
            rng,
            layout,
            Mode::Resample,
            Entry::Scalar,
        )),
        "fft_cq15_1024_full_scale" => Box::new(FftQ15K::new(rng, 1024, Scaling::Default, 32767.0)),
        _ => return None,
    })
}

/// SDE's SSC marker that starts the counted region (`count run` puts it after the warm-up).
pub const REGION_START: u32 = 0x5d4b_0001;
/// SDE's SSC marker that ends the counted region.
pub const REGION_STOP: u32 = 0x5d4b_0002;

/// Emits Intel SDE's SSC marker `$mark`: `mov ebx, imm32` followed by the prefixed `nop`
/// 64 67 90 (SDE recognises only this exact form, so the value must be an immediate).
macro_rules! ssc_mark {
    ($mark:expr) => {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: saves and restores `rbx` around the marker (LLVM reserves `rbx`, so the asm
        // must not clobber it); the prefixed `nop` has no effect; the stack is balanced again
        // at the end and no memory is touched otherwise.
        unsafe {
            std::arch::asm!(
                "push rbx",
                "mov ebx, {mark}",
                ".byte 0x64, 0x67, 0x90",
                "pop rbx",
                mark = const $mark,
            );
        }
    };
}

/// Starts the region that Intel SDE counts with `-start_ssc_mark` and `-stop_ssc_mark`, so that
/// the start-up of the process, whose instructions depend on the address layout, does not
/// enter its counts. Other counters execute the marker as four plain instructions, the same in
/// every run. No effect on other architectures.
#[inline(always)]
pub fn region_start() {
    ssc_mark!(REGION_START);
}

/// Ends the region of [`region_start`].
#[inline(always)]
pub fn region_stop() {
    ssc_mark!(REGION_STOP);
}

// ---------------------------------------------------------------------------------------------
// What several families share

// The calls of our kernels in the family modules go through wrappers, which are never inlined
// into the measurement loops: the kernel's code is then compiled the same however a loop around
// it changes (inlined into `FftK::run`, the C32 FFT once moved by 0.35 instructions per sample
// when only the loop changed), and each call is a real call, as the references' are.

/// The constellation of a QAM entry of `costas` or `equalize` (its name without `_scalar`).
fn qam_of(name: &str) -> sdrk_core::kernels::constellation::Qam {
    use sdrk_core::kernels::constellation::Qam;
    match name {
        "costas_qam16" | "equalize_qam16" => Qam::Qam16,
        "costas_qam64" | "equalize_qam64" => Qam::Qam64,
        "costas_qam256" | "equalize_qam256" => Qam::Qam256,
        "costas_qam1024" | "equalize_qam1024" => Qam::Qam1024,
        other => unreachable!("no QAM entry {other}"),
    }
}

/// The first `values` floats of `out` (at most `2 out.len()`).
fn floats(out: &mut [C32], values: usize) -> &mut [f32] {
    assert!(values <= 2 * out.len());
    // SAFETY: `C32` is two `f32` (`repr(C)`), so `out` holds `2 out.len() >= values` floats;
    // the slice borrows `out` mutably.
    unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<f32>(), values) }
}

/// The oscillator of CMSIS-DSP at the 32-bit phase `p`: `(arm_cos_q15, arm_sin_q15)` of the
/// angle `p >> 17` (`Q15` of a full turn; 512-entry table, linear interpolation).
#[inline(always)]
fn cmsis_osc_q15(p: u32) -> [i16; 2] {
    let x = (p >> 17) as i16;
    // SAFETY: plain scalar functions of CMSIS-DSP; the callers check `cmsis_dsp::AVAILABLE`.
    unsafe {
        [
            cmsis_dsp::ffi::arm_cos_q15(x),
            cmsis_dsp::ffi::arm_sin_q15(x),
        ]
    }
}

fn taps(rng: &mut Pcg32, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.unit() / (n as f32).sqrt()).collect()
}

/// Whether the conjugate product of the SLEEF composition of `quad_demod` is KFR's: at `sse2`,
/// where VOLK's machine runs the `generic` protokernel of `volk_32fc_x2_multiply_conjugate_32fc`;
/// elsewhere it is VOLK's dispatch.
fn quad_sleef_kfr() -> bool {
    cref_sys::BIQUAD_REF_LEVEL == "sse2"
}

trait SquelchSample: ComplexSample {
    /// Noise sample of the given amplitude as a fraction of full scale.
    fn noise(rng: &mut Pcg32, amplitude: f32) -> Self;
}

impl SquelchSample for C32 {
    fn noise(rng: &mut Pcg32, amplitude: f32) -> Self {
        C32::new(rng.unit() * amplitude, rng.unit() * amplitude)
    }
}

impl SquelchSample for CQ15 {
    fn noise(rng: &mut Pcg32, amplitude: f32) -> Self {
        CQ15 {
            re: Q15((rng.unit() * amplitude * 32768.0) as i16),
            im: Q15((rng.unit() * amplitude * 32768.0) as i16),
        }
    }
}

/// `x` viewed as interleaved pairs of `f32` (FFTW's `fftwf_complex`).
fn c32_pairs(x: &mut [C32]) -> &mut [[f32; 2]] {
    // SAFETY: `C32` is `repr(C)` of two `f32`, so the slice has the layout of `[[f32; 2]]`.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), x.len()) }
}

/// `x` as `2 x.len()` floats.
pub(crate) fn c32_floats(x: &[C32]) -> &[f32] {
    // SAFETY: `C32` is two `f32` (`repr(C)`); the slice borrows `x`.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), 2 * x.len()) }
}

/// `x` as `2 x.len()` floats, mutably.
pub(crate) fn c32_floats_mut(x: &mut [C32]) -> &mut [f32] {
    // SAFETY: as in `c32_floats`; the slice borrows `x` mutably.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), 2 * x.len()) }
}

/// `x` as `2 x.len()` `i16` values.
fn cq15_shorts(x: &[CQ15]) -> &[i16] {
    // SAFETY: `CQ15` is two `i16` (`repr(C)`); the slice borrows `x`.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), 2 * x.len()) }
}

/// The description of VOLK's `generic` protokernel `function` (with its suffix) as built for
/// this level.
pub(crate) fn describe_volk_generic(function: &str) -> &'static str {
    Box::leak(
        format!(
            "VOLK 3.3.0 {function}, benches/refs/volk-generic.c (-O3 -ffp-contract=off, {})",
            cref_sys::BIQUAD_REF_LEVEL
        )
        .into_boxed_str(),
    )
}

/// Shared form of [`c32_pairs`].
fn c32_pairs_ref(x: &[C32]) -> &[[f32; 2]] {
    // SAFETY: as in `c32_pairs`.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len()) }
}

/// `x` viewed as interleaved pairs of `i16` (KissFFT's and Ne10's int16 complex type).
fn cq15_pairs(x: &[CQ15]) -> &[[i16; 2]] {
    // SAFETY: `CQ15` is `repr(C)` of two `repr(transparent)` `i16`.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len()) }
}

/// Mutable form of [`cq15_pairs`].
fn cq15_pairs_mut(x: &mut [CQ15]) -> &mut [[i16; 2]] {
    // SAFETY: as in `cq15_pairs`.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), x.len()) }
}

/// A real sample for the `dc_block_real` measurements.
trait RealNoise: sdrk_core::RealSample {
    /// Noise of the given amplitude as a fraction of full scale, plus the offset `dc`.
    fn noise(rng: &mut Pcg32, amplitude: f32, dc: f32) -> Self;
    /// The pole `0.999`.
    fn pole() -> Self;
    /// The value as f64.
    fn as_f64(self) -> f64;
    /// `x` as `f32` samples if `Self` is `f32`.
    fn as_f32(x: &[Self]) -> Option<&[f32]>;
    /// `x` as `f32` samples if `Self` is `f32`.
    fn as_f32_mut(x: &mut [Self]) -> Option<&mut [f32]>;
}

impl RealNoise for f32 {
    fn noise(rng: &mut Pcg32, amplitude: f32, dc: f32) -> Self {
        rng.unit() * amplitude + dc
    }

    fn pole() -> Self {
        0.999
    }

    fn as_f64(self) -> f64 {
        f64::from(self)
    }

    fn as_f32(x: &[Self]) -> Option<&[f32]> {
        Some(x)
    }

    fn as_f32_mut(x: &mut [Self]) -> Option<&mut [f32]> {
        Some(x)
    }
}

impl RealNoise for Q15 {
    fn noise(rng: &mut Pcg32, amplitude: f32, dc: f32) -> Self {
        Q15(((rng.unit() * amplitude + dc) * 32768.0) as i16)
    }

    fn pole() -> Self {
        Q15(32_735)
    }

    fn as_f64(self) -> f64 {
        f64::from(self.0)
    }

    fn as_f32(_: &[Self]) -> Option<&[f32]> {
        None
    }

    fn as_f32_mut(_: &mut [Self]) -> Option<&mut [f32]> {
        None
    }
}

/// `x` viewed as raw `i16` (CMSIS-DSP's `q15_t`).
fn q15_raw(x: &[Q15]) -> &[i16] {
    // SAFETY: `Q15` is `repr(transparent)` over `i16`.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len()) }
}

/// Mutable form of [`q15_raw`].
fn q15_raw_mut(x: &mut [Q15]) -> &mut [i16] {
    // SAFETY: as in `q15_raw`.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), x.len()) }
}

/// Which of the two entries of a kernel with a `<kernel>_scalar` entry a measurement is (the
/// biquads, the spectrum kernels, `dot`, `dot_real`, `scale`, `rotate`, `fm_mod`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BiquadEntry {
    /// `biquad`, `biquad_cq15`, `biquad_real`, `biquad_real_q15`: our kernel through the facade
    /// against KFR (f32, C32) or our scalar (Q15, CQ15), CMSIS-DSP as information.
    Simd,
    /// `<kernel>_scalar`: our scalar against CMSIS-DSP's generic C on the same input.
    Scalar,
}

impl BiquadEntry {
    /// The implementations the entry runs, given those this build has.
    fn supports(self, which: Impl, kfr: bool, cmsis: bool) -> bool {
        match (self, which) {
            (BiquadEntry::Simd, Impl::Ours) | (_, Impl::Scalar) => true,
            (BiquadEntry::Simd, Impl::Kfr) => kfr,
            (_, Impl::Cmsis) => cmsis,
            _ => false,
        }
    }
}

/// The text of [`Kernel::describe`] for KFR's one-section `iir`: `section` is
/// `[b0, b1, b2; a1, a2]`.
fn describe_kfr_iir1(section: &str) -> &'static str {
    let arch = KfrBiquad::arch().unwrap_or("?");
    Box::leak(
        format!(
            "KFR 7.2.0 kfr::iir, iir_state<float, 1>, one section {section} (benches/refs/kfr-biquad.cpp, {arch}, -ffp-contract=off)"
        )
        .into_boxed_str(),
    )
}

/// The text of [`Kernel::describe`] for KFR's element-wise expressions. On wasm32 it
/// names the SIMD level of the build as well: KFR's `sse41` over Emscripten's SSE headers runs
/// SIMD128.
pub(crate) fn describe_kfr_ops(expression: &str) -> &'static str {
    let arch = KfrBiquad::arch().unwrap_or("?");
    if cfg!(target_arch = "wasm32") {
        return Box::leak(
            format!(
                "KFR 7.2.0 {expression} (benches/refs/kfr-ops.cpp, {arch} over the SSE headers of Emscripten, SIMD level {}, -ffp-contract=off)",
                cref_sys::BIQUAD_REF_LEVEL
            )
            .into_boxed_str(),
        );
    }
    Box::leak(
        format!("KFR 7.2.0 {expression} (benches/refs/kfr-ops.cpp, {arch}, -ffp-contract=off)")
            .into_boxed_str(),
    )
}

/// The text of [`Kernel::describe`] for SLEEF's vectorized functions.
pub(crate) fn describe_sleef(what: &str) -> &'static str {
    let ext = cref_sys::sleef::level().unwrap_or("?");
    Box::leak(
        format!(
            "SLEEF 3.9.0 Sleef_{what} ({ext}, benches/refs/sleef-ops.c, -O3 -ffp-contract=off)"
        )
        .into_boxed_str(),
    )
}

/// The text of [`Kernel::describe`] for CMSIS-DSP.
fn describe_cmsis(function: &str) -> &'static str {
    Box::leak(
        format!(
            "CMSIS-DSP 1.18.0 {function}, generic C (-O3 -ffp-contract=off, LOOPUNROLL, {})",
            cref_sys::BIQUAD_REF_LEVEL
        )
        .into_boxed_str(),
    )
}

/// The two channels of a complex buffer, apart: KFR has no complex type, and CMSIS-DSP's Q15
/// cascade has one channel, so they run twice on planar re and im (`2 N` real values; the
/// deinterleaving is done once at preparation and not counted, the best case for them).
struct Planar<S> {
    re: Aligned<S>,
    im: Aligned<S>,
    out_re: Aligned<S>,
    out_im: Aligned<S>,
}

impl<S: Copy + Default> Planar<S> {
    fn new<T: Copy>(input: &[T], layout: Layout, split: impl Fn(T) -> (S, S)) -> Self {
        let skew = layout.skew(core::mem::size_of::<S>());
        let mut p = Planar {
            re: Aligned::skewed(input.len(), skew),
            im: Aligned::skewed(input.len(), skew),
            out_re: Aligned::skewed(input.len(), skew),
            out_im: Aligned::skewed(input.len(), skew),
        };
        for ((r, i), x) in p.re.iter_mut().zip(p.im.iter_mut()).zip(input) {
            (*r, *i) = split(*x);
        }
        p
    }
}

/// Whether KFR's element-wise expressions run for `entry`: the SIMD entries on wasm32, where
/// they are the SIMD references of `simd128`.
pub(crate) fn kfr_supports(entry: BiquadEntry) -> bool {
    entry == BiquadEntry::Simd && cfg!(target_arch = "wasm32") && cref_sys::kfr_ops::AVAILABLE
}

/// The supported implementations of the `dot`, `dot_real` and `scale` entries: the kernel
/// entry runs ours, our scalar and VOLK (where `volk`), the scalar entry our scalar and
/// CMSIS-DSP's generic C.
fn dot_scale_supports(entry: BiquadEntry, which: Impl, volk: bool) -> bool {
    match (entry, which) {
        (_, Impl::Scalar) | (BiquadEntry::Simd, Impl::Ours) => true,
        (BiquadEntry::Simd, Impl::Volk) => volk,
        (BiquadEntry::Scalar, Impl::Cmsis) => cmsis_dsp::AVAILABLE,
        _ => false,
    }
}

/// The planar copy of the components of `x` for CMSIS-DSP's real functions (made once at
/// preparation and not counted, the best case for CMSIS-DSP, as `Planar` of the biquads).
fn planar_of<S: Copy + Default>(
    n: usize,
    skew: usize,
    x: impl Iterator<Item = (S, S)>,
) -> (Aligned<S>, Aligned<S>) {
    let (mut re, mut im) = (Aligned::<S>::skewed(n, skew), Aligned::<S>::skewed(n, skew));
    for ((r, i), (a, b)) in re.iter_mut().zip(im.iter_mut()).zip(x) {
        *r = a;
        *i = b;
    }
    (re, im)
}

/// Windows of the accuracy runs of the dot products: `DOT_WINDOWS` dot products of `n / 2`
/// samples each, at offsets `w * n / 32`, so that one rounding error does not decide the SNR.
const DOT_WINDOWS: usize = 16;

/// The windows `(start, len)` of the accuracy runs for a buffer of `n` samples.
fn dot_windows(n: usize) -> impl Iterator<Item = (usize, usize)> {
    let len = (n / 2).max(1).min(n);
    (0..DOT_WINDOWS).map(move |w| ((w * n / 32).min(n - len), len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_measurements_run_every_implementation_they_support() {
        for name in [
            "biquad",
            "biquad_cq15",
            "biquad_real",
            "biquad_real_q15",
            "biquad_scalar",
            "biquad_cq15_scalar",
            "biquad_real_scalar",
            "biquad_real_q15_scalar",
            "dc_block",
            "dc_block_real",
            "deemphasis",
            "dc_block_scalar",
            "dc_block_real_scalar",
            "deemphasis_scalar",
            "dot",
            "dot_cq15",
            "dot_real",
            "dot_real_q15",
            "scale",
            "scale_cq15",
            "dot_scalar",
            "dot_cq15_scalar",
            "dot_real_scalar",
            "dot_real_q15_scalar",
            "scale_scalar",
            "scale_cq15_scalar",
            "rotate",
            "rotate_cq15",
            "rotate_scalar",
            "rotate_cq15_scalar",
            "fm_mod",
            "fm_mod_cq15",
            "fm_mod_scalar",
            "fm_mod_cq15_scalar",
            "quad_demod",
            "quad_demod_cq15",
            "quad_demod_scalar",
            "quad_demod_cq15_scalar",
            "agc",
            "agc_scalar",
            "dot_complex",
            "dot_complex_scalar",
            "equalize",
            "equalize_scalar",
            "channelize",
            "channelize_scalar",
        ] {
            let mut kernel = prepare(
                name,
                Layout {
                    n: 512,
                    misaligned: true,
                },
            )
            .expect(name);
            for which in Impl::ALL {
                if kernel.supports(which) {
                    let snr = kernel.accuracy(which);
                    assert!(snr > 40.0, "{name} {}: {snr} dB", which.name());
                }
            }
        }
    }
}
