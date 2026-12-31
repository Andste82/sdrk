//! The test cases registered by [`all_cases`](crate::all_cases).
//!
//! Arena use per case (every case needs at most 256 KiB, quick cases at most
//! 80 KiB):
//!
//! | Case | Tier | Arena |
//! | --- | --- | --- |
//! | `rng_known_answer` | quick | 0 |
//! | `gen_tone_frequency` | quick | about 13 KiB |
//! | `encode_decode_roundtrip_all_formats` | quick | about 20 KiB |
//! | `scale_scalar_vs_reference` | quick | about 40 KiB |
//! | `scale_block_invariance` | full | about 100 KiB |
//! | `convert_all_formats_vs_encoder` | quick | about 7 KiB |
//! | `rotate_c32_vs_reference` | quick | about 48 KiB |
//! | `rotate_cq15_vs_reference` | quick | about 32 KiB |
//! | `rotate_block_invariance` | quick | about 24 KiB |
//! | `fir_c32_vs_reference` | quick | about 48 KiB |
//! | `fir_cq15_vs_reference` | quick | about 32 KiB |
//! | `fir_block_invariance` | quick | about 24 KiB |
//! | `fir_impulse_response` | quick | 0 (stack only) |
//! | `extremes_convert_rotate_fir` | full | about 20 KiB |
//! | `fir_decimate_c32_vs_reference` | quick | about 33 KiB |
//! | `fir_decimate_cq15_vs_reference` | quick | about 17 KiB |
//! | `fir_decimate_block_invariance` | quick | about 24 KiB |
//! | `resample_c32_vs_reference` | quick | about 15 KiB |
//! | `resample_cq15_vs_reference` | quick | about 10 KiB |
//! | `resample_real_vs_reference` | quick | about 10 KiB |
//! | `resample_block_invariance` | quick | about 25 KiB |
//! | `quad_demod_c32_vs_reference` | quick | about 20 KiB |
//! | `quad_demod_cq15_vs_reference` | quick | about 10 KiB |
//! | `quad_demod_block_invariance` | quick | about 20 KiB |
//! | `deemphasis_f32_vs_reference` | quick | about 32 KiB |
//! | `deemphasis_q15_vs_reference` | quick | about 16 KiB |
//! | `deemphasis_block_invariance` | quick | about 12 KiB |
//! | `dc_block_c32_vs_reference` | quick | about 32 KiB |
//! | `dc_block_cq15_vs_reference` | quick | about 32 KiB |
//! | `dc_block_block_invariance` | quick | about 24 KiB |
//! | `window_vs_reference` | quick | about 27 KiB |
//! | `window_generators` | quick | about 8 KiB |
//! | `mag_sq_vs_reference` | quick | about 30 KiB |
//! | `power_db_vs_reference` | quick | about 18 KiB |
//! | `extremes_rx_kernels` | full | about 30 KiB |
//! | `fft_c32_vs_reference_64` | quick | about 3 KiB |
//! | `fft_c32_vs_reference_1024` | quick | about 36 KiB |
//! | `fft_cq15_fixed_vs_reference_1024` | quick | about 18 KiB |
//! | `fft_cq15_bfp_vs_reference_1024` | quick | about 18 KiB |
//! | `fft_roundtrip_c32` | quick | about 20 KiB |
//! | `fft_roundtrip_cq15_bfp` | quick | about 10 KiB |
//! | `rfft_vs_reference_1024` | quick | about 26 KiB |
//! | `irfft_vs_reference_1024` | quick | about 30 KiB |
//! | `rfft_roundtrip_f32` | quick | about 22 KiB |
//! | `fft_weak_tone_bfp` | full | about 14 KiB |
//! | `fft_parseval_c32` | quick | about 21 KiB |
//! | `extremes_fft` | full | about 5 KiB |
//! | `convert_out_all_formats_roundtrip` | quick | about 6 KiB |
//! | `fir_interpolate_c32_vs_reference` | quick | about 19 KiB |
//! | `fir_interpolate_cq15_vs_reference` | quick | about 11 KiB |
//! | `fir_interpolate_real_vs_reference` | quick | about 9 KiB |
//! | `fir_interpolate_block_invariance` | quick | about 19 KiB |
//! | `fm_mod_c32_vs_reference` | quick | about 28 KiB |
//! | `fm_mod_cq15_vs_reference` | quick | about 14 KiB |
//! | `fm_mod_block_invariance` | quick | about 20 KiB |
//! | `ddc_equals_chain` | quick | about 12 KiB |
//! | `duc_equals_chain` | quick | about 16 KiB |
//! | `fm_demod_equals_chain` | quick | about 12 KiB |
//! | `ddc_partial_output_keeps_phase` | quick | about 10 KiB |
//! | `e2e_fm_rx_f32` | quick | about 43 KiB |
//! | `e2e_fm_rx_q15` | quick | about 37 KiB |
//! | `e2e_fm_txrx_f32` | quick | about 48 KiB |
//! | `e2e_fm_txrx_q15` | quick | about 37 KiB |
//! | `e2e_fm_rx_f32_1s`, `e2e_fm_rx_q15_1s` | full | about 211 KiB |
//! | `e2e_fm_txrx_f32_1s`, `e2e_fm_txrx_q15_1s` | full | about 217 KiB |
//! | `extremes_tx_kernels` | full | about 16 KiB |
//! | `dot_c32_vs_reference` | quick | about 6 KiB |
//! | `dot_cq15_vs_reference` | quick | about 2 KiB |
//! | `dot_real_vs_reference` | quick | about 5 KiB |
//! | `extremes_dot` | full | about 2 KiB |
//! | `block_ddc_vs_chain` | quick | about 30 KiB |
//! | `block_fm_demod_sinad` | quick | about 45 KiB |
//! | `block_spectrum_tone_level` | quick | about 34 KiB |
//! | `block_resample_ppm_count` | quick | about 24 KiB |
//! | `squelch_c32` | quick | about 48 KiB |
//! | `squelch_cq15` | quick | about 24 KiB |
//! | `extremes_squelch` | full | about 7 KiB |
//! | `block_squelch_gate` | quick | about 48 KiB |
//! | `e2e_nfm_rx_f32` | quick | about 49 KiB (0.4 s of signal) |
//! | `e2e_nfm_rx_q15` | quick | about 27 KiB (0.4 s of signal) |
//! | `e2e_nfm_rx_f32_2s`, `e2e_nfm_rx_q15_2s` | full | as the 0.4 s variants (2.0 s of signal) |
//! | `mag_c32` | quick | about 16 KiB |
//! | `mag_cq15` | quick | about 8 KiB |
//! | `dc_block_real_f32` | quick | about 20 KiB |
//! | `dc_block_real_q15` | quick | about 10 KiB |
//! | `agc_c32` | quick | about 80 KiB |
//! | `agc_cq15` | quick | about 40 KiB |
//! | `extremes_am_receive` | full | about 5 KiB |
//! | `block_agc_level` | quick | about 80 KiB |
//! | `e2e_am_rx_f32` | quick | about 60 KiB (0.2 s of signal) |
//! | `e2e_am_rx_q15` | quick | about 32 KiB (0.2 s of signal) |
//! | `e2e_am_rx_f32_1s`, `e2e_am_rx_q15_1s` | full | as the 0.2 s variants (1.0 s of signal) |
//! | `block_ssb_demod_usb`, `block_ssb_demod_lsb` | quick | about 44 KiB |
//! | `block_ssb_sideband_switch` | quick | about 54 KiB |
//! | `e2e_ssb_rx_q15` | quick | about 63 KiB (0.2 s of signal, both sidebands) |
//! | `e2e_ssb_rx_f32` | quick | about 75 KiB (0.2 s of signal, both sidebands) |
//! | `e2e_ssb_rx_f32_1s`, `e2e_ssb_rx_q15_1s` | full | as the 0.2 s variants (1.0 s of signal) |
//! | `biquad_c32` | quick | about 56 KiB |
//! | `biquad_cq15` | quick | about 29 KiB |
//! | `biquad_real_f32` | quick | about 29 KiB |
//! | `biquad_real_q15` | quick | about 16 KiB |
//! | `extremes_biquad` | full | about 6 KiB |
//! | `block_biquad_response` | quick | about 25 KiB |
//! | `e2e_nfm_ctcss_f32` | full | about 50 KiB (0.4 s of signal, run twice) |
//! | `e2e_nfm_ctcss_q15` | full | about 30 KiB (0.4 s of signal, run twice) |
//! | `halfband_c32` | quick | about 29 KiB |
//! | `halfband_cq15` | quick | about 15 KiB |
//! | `halfband_real_f32` | quick | about 15 KiB |
//! | `halfband_real_q15` | quick | about 8 KiB |
//! | `real_to_complex_c32` | quick | about 38 KiB |
//! | `real_to_complex_cq15` | quick | about 19 KiB |
//! | `extremes_halfband` | full | about 6 KiB |
//! | `block_halfband_decimate_alias` | quick | about 49 KiB |
//! | `block_real_to_iq_tone` | quick | about 33 KiB |
//! | `e2e_real_fm_rx_f32` | quick | about 58 KiB |
//! | `e2e_real_fm_rx_q15` | quick | about 47 KiB |
//! | `e2e_real_fm_rx_f32_1s` | full | about 226 KiB |
//! | `e2e_real_fm_rx_q15_1s` | full | about 216 KiB |
//! | `stereo_pll_f32` | quick | about 67 KiB |
//! | `stereo_pll_q15` | quick | about 34 KiB |
//! | `stereo_matrix_c32` | quick | about 36 KiB |
//! | `stereo_matrix_cq15` | quick | about 18 KiB |
//! | `extremes_stereo` | full | about 7 KiB |
//! | `block_fm_stereo_demod_separation` | quick | about 22 KiB |
//! | `block_fm_stereo_demod_mono` | quick | about 12 KiB |
//! | `e2e_fm_stereo_f32` | quick | about 31 KiB (0.5 s of signal) |
//! | `e2e_fm_stereo_q15` | quick | about 20 KiB (0.5 s of signal) |
//! | `e2e_fm_stereo_mono` | full | about 31 KiB (mono transmission and noise, 0.25 s each, both types) |
//! | `e2e_fm_stereo_f32_2s`, `e2e_fm_stereo_q15_2s` | full | as the 0.5 s variants (2.0 s of signal) |
//! | `e2e_fm_stereo_switch_f32` | full | about 31 KiB (pilot from 0.3 s to 0.7 s of 1.0 s) |
//! | `preemph_limit_f32` | quick | about 24 KiB |
//! | `preemph_limit_q15` | quick | about 12 KiB |
//! | `extremes_preemph_limit` | full | about 6 KiB |
//! | `block_preemph_limit_peak` | quick | about 18 KiB |
//! | `chain_fm_receiver` | quick | about 30 KiB |
//! | `add_c32` | quick | about 16 KiB |
//! | `add_cq15` | quick | about 16 KiB |
//! | `mul_c32` | quick | about 16 KiB |
//! | `mul_cq15` | quick | about 16 KiB |
//! | `mul_real_q15` | quick | about 16 KiB |
//! | `oscillate_c32` | quick | about 16 KiB |
//! | `oscillate_cq15` | quick | about 16 KiB |
//! | `interleave_c32` | quick | about 16 KiB |
//! | `interleave_cq15` | quick | about 16 KiB |
//! | `extremes_two_port` | full | about 16 KiB |
//! | `block_nco_phase_lock` | full | about 6 KiB |
//! | `block_make_complex_roundtrip` | quick | about 10 KiB |
//! | `noise_blank_c32` | quick | about 48 KiB |
//! | `noise_blank_cq15` | quick | about 24 KiB |
//! | `auto_notch_f32` | quick | about 32 KiB |
//! | `extremes_noise_reduction` | full | about 7 KiB |
//! | `am_mod_c32` | quick | about 14 KiB |
//! | `am_mod_cq15` | quick | about 7 KiB |
//! | `extremes_am_mod` | full | about 3 KiB |
//! | `preemph_limit_stereo_c32` | quick | about 64 KiB |
//! | `stereo_encode_c32` | quick | about 40 KiB |
//! | `extremes_stereo_tx` | full | about 16 KiB |
//! | `symbol_sync_c32` | quick | about 35 KiB |
//! | `symbol_sync_f32` | quick | about 19 KiB |
//! | `extremes_symbol_sync` | full | about 29 KiB |
//! | `costas_c32` | quick | about 48 KiB |
//! | `extremes_costas` | full | about 15 KiB |
//! | `dot_complex_c32` | quick | 16 KiB |
//! | `equalize_c32` | quick | 48 KiB |
//! | `extremes_dot_complex_equalize` | full | about 19 KiB |
//! | `channelize_c32` | quick | about 58 KiB |
//! | `extremes_channelize` | full | about 66 KiB |
//! | `rds_shape_f32` | quick | about 21 KiB |
//! | `stereo_encode_rds_c32` | quick | about 48 KiB |
//! | `extremes_rds_tx` | full | about 11 KiB |
//! | `gauss_noise_c32` | quick | 32 KiB |
//! | `gauss_noise_q15` | quick | 16 KiB |
//! | `extremes_gauss_noise` | full | 12 KiB |
//! | `scramble_c32` | quick | about 33 KiB |
//! | `scramble_cq15` | quick | about 17 KiB |
//! | `extremes_scramble` | full | about 9 KiB |
//! | `viterbi_presets` | quick | about 23 KiB |
//! | `extremes_viterbi` | full | about 4 KiB |
//! | `xcorr_fft_c32` | quick | about 58 KiB |
//! | `extremes_xcorr_fft` | full | about 49 KiB |
//! | `differential_detect_c32` | quick | 44 KiB |
//! | `extremes_differential_detect` | full | about 7 KiB |
//! | `differential_encode_c32` | quick | about 54 KiB |
//! | `extremes_differential_encode` | full | about 8 KiB |
//! | `iq_moments_c32` | quick | about 33 KiB |
//! | `iq_moments_cq15` | quick | about 17 KiB |
//! | `extremes_iq_moments` | full | about 49 KiB |
//! | `moving_sum_f32` | quick | about 29 KiB |
//! | `moving_sum_c32` | quick | about 57 KiB |
//! | `extremes_moving_sum` | full | about 10 KiB |
//! | `backend_vs_scalar_stereo_matrix` | quick | up to 62 KiB |
//! | `backend_vs_scalar_convert` | quick | up to 60 KiB |
//! | `backend_vs_scalar_convert_out` | quick | up to 60 KiB |
//! | `backend_vs_scalar_rotate` | quick | up to 62 KiB |
//! | `backend_vs_scalar_fir` | quick | up to 62 KiB |
//! | `backend_vs_scalar_fir_decimate` | quick | up to 62 KiB |
//! | `backend_vs_scalar_fir_interpolate` | quick | up to 62 KiB |
//! | `backend_vs_scalar_mag_sq` | quick | up to 62 KiB |
//! | `backend_vs_scalar_mag` | quick | up to 62 KiB |
//! | `backend_vs_scalar_quad_demod` | quick | up to 62 KiB |
//! | `backend_vs_scalar_fm_mod` | quick | up to 62 KiB |
//! | `backend_vs_scalar_fft` | quick | up to 62 KiB |
//! | `backend_vs_scalar_biquad` | quick | up to 62 KiB |
//! | `backend_vs_scalar_halfband` | quick | up to 62 KiB |
//! | `backend_vs_scalar_real_to_complex` | quick | up to 62 KiB |
//! | `backend_vs_scalar_differential_encode` | quick | up to 62 KiB |
//!
//! The `backend_vs_scalar_*` cases take the lengths of the matrix (0 to 4096 samples) that
//! fit the arena they get, so the quick tier runs the shorter ones and the full tier all.

// The stack-frame lint counts every `Result<_, Failure>` temporary of an
// unoptimised build separately (a `Failure` is about 200 bytes by
// specification), so check-heavy test bodies exceed 4 KiB in the lint's model
// although the optimised frames are small.
#![allow(clippy::large_stack_frames)]

use core::f64::consts::PI;

use num_complex::Complex64;
use sdrk_core::kernels::basic::Scale;
use sdrk_core::{C32, CQ15, ComplexSample, Progress, Q15, Reference};
use sdrk_io::{FullScale, SampleFormat, formats};
use sdrk_kernels::Sdrk;
use sdrk_kernels_scalar::Scalar;
use sdrk_testkit::arena::Arena;
use sdrk_testkit::encode::{decode_reference, encode};
use sdrk_testkit::failure::Failure;
use sdrk_testkit::r#gen;
use sdrk_testkit::invariance::{ChunkPlan, check_block_invariance};
use sdrk_testkit::metrics::{bit_exact, compare_complex};
use sdrk_testkit::rng::Pcg32;

use crate::suite::{TestCase, Tier};

mod am_mod;
mod am_receive;
mod backend;
mod biquad;
mod chain;
mod channelize;
mod convert_rotate_fir;
mod costas;
mod differential_detect;
mod differential_encode;
mod dot_blocks;
mod dot_complex_equalize;
mod fft;
mod gauss_noise;
mod halfband;
mod halfband_backend;
mod iq_moments;
mod moving_sum;
mod noise_reduction;
mod preemph_limit;
mod rds_tx;
mod receive;
mod scramble;
mod squelch;
mod ssb;
mod stereo;
mod stereo_backend;
mod stereo_tx;
mod symbol_sync;
mod transmit;
mod two_port;
mod viterbi;
mod xcorr_fft;

pub use chain::{
    CHAIN_FM_RECEIVER_AUDIO, CHAIN_FM_RECEIVER_DIGEST, CHAIN_FM_RECEIVER_SAMPLES, DIGEST_START,
    chain_fm_receiver_digest, digest_q15,
};

pub(crate) static CASES: [TestCase; 213] = [
    TestCase {
        name: "rng_known_answer",
        tier: Tier::Quick,
        run: rng_known_answer,
    },
    TestCase {
        name: "gen_tone_frequency",
        tier: Tier::Quick,
        run: gen_tone_frequency,
    },
    TestCase {
        name: "encode_decode_roundtrip_all_formats",
        tier: Tier::Quick,
        run: encode_decode_roundtrip_all_formats,
    },
    TestCase {
        name: "scale_scalar_vs_reference",
        tier: Tier::Quick,
        run: scale_scalar_vs_reference,
    },
    TestCase {
        name: "scale_block_invariance",
        tier: Tier::Full,
        run: scale_block_invariance,
    },
    TestCase {
        name: "convert_all_formats_vs_encoder",
        tier: Tier::Quick,
        run: convert_rotate_fir::convert_all_formats_vs_encoder,
    },
    TestCase {
        name: "rotate_c32_vs_reference",
        tier: Tier::Quick,
        run: convert_rotate_fir::rotate_c32_vs_reference,
    },
    TestCase {
        name: "rotate_cq15_vs_reference",
        tier: Tier::Quick,
        run: convert_rotate_fir::rotate_cq15_vs_reference,
    },
    TestCase {
        name: "rotate_block_invariance",
        tier: Tier::Quick,
        run: convert_rotate_fir::rotate_block_invariance,
    },
    TestCase {
        name: "fir_c32_vs_reference",
        tier: Tier::Quick,
        run: convert_rotate_fir::fir_c32_vs_reference,
    },
    TestCase {
        name: "fir_cq15_vs_reference",
        tier: Tier::Quick,
        run: convert_rotate_fir::fir_cq15_vs_reference,
    },
    TestCase {
        name: "fir_block_invariance",
        tier: Tier::Quick,
        run: convert_rotate_fir::fir_block_invariance,
    },
    TestCase {
        name: "fir_impulse_response",
        tier: Tier::Quick,
        run: convert_rotate_fir::fir_impulse_response,
    },
    TestCase {
        name: "extremes_convert_rotate_fir",
        tier: Tier::Full,
        run: convert_rotate_fir::extremes_convert_rotate_fir,
    },
    TestCase {
        name: "fir_decimate_c32_vs_reference",
        tier: Tier::Quick,
        run: receive::fir_decimate_c32_vs_reference,
    },
    TestCase {
        name: "fir_decimate_cq15_vs_reference",
        tier: Tier::Quick,
        run: receive::fir_decimate_cq15_vs_reference,
    },
    TestCase {
        name: "fir_decimate_block_invariance",
        tier: Tier::Quick,
        run: receive::fir_decimate_block_invariance,
    },
    TestCase {
        name: "resample_c32_vs_reference",
        tier: Tier::Quick,
        run: receive::resample_c32_vs_reference,
    },
    TestCase {
        name: "resample_cq15_vs_reference",
        tier: Tier::Quick,
        run: receive::resample_cq15_vs_reference,
    },
    TestCase {
        name: "resample_real_vs_reference",
        tier: Tier::Quick,
        run: receive::resample_real_vs_reference,
    },
    TestCase {
        name: "resample_block_invariance",
        tier: Tier::Quick,
        run: receive::resample_block_invariance,
    },
    TestCase {
        name: "quad_demod_c32_vs_reference",
        tier: Tier::Quick,
        run: receive::quad_demod_c32_vs_reference,
    },
    TestCase {
        name: "quad_demod_cq15_vs_reference",
        tier: Tier::Quick,
        run: receive::quad_demod_cq15_vs_reference,
    },
    TestCase {
        name: "quad_demod_block_invariance",
        tier: Tier::Quick,
        run: receive::quad_demod_block_invariance,
    },
    TestCase {
        name: "deemphasis_f32_vs_reference",
        tier: Tier::Quick,
        run: receive::deemphasis_f32_vs_reference,
    },
    TestCase {
        name: "deemphasis_q15_vs_reference",
        tier: Tier::Quick,
        run: receive::deemphasis_q15_vs_reference,
    },
    TestCase {
        name: "deemphasis_block_invariance",
        tier: Tier::Quick,
        run: receive::deemphasis_block_invariance,
    },
    TestCase {
        name: "dc_block_c32_vs_reference",
        tier: Tier::Quick,
        run: receive::dc_block_c32_vs_reference,
    },
    TestCase {
        name: "dc_block_cq15_vs_reference",
        tier: Tier::Quick,
        run: receive::dc_block_cq15_vs_reference,
    },
    TestCase {
        name: "dc_block_block_invariance",
        tier: Tier::Quick,
        run: receive::dc_block_block_invariance,
    },
    TestCase {
        name: "window_vs_reference",
        tier: Tier::Quick,
        run: receive::window_vs_reference,
    },
    TestCase {
        name: "window_generators",
        tier: Tier::Quick,
        run: receive::window_generators,
    },
    TestCase {
        name: "mag_sq_vs_reference",
        tier: Tier::Quick,
        run: receive::mag_sq_vs_reference,
    },
    TestCase {
        name: "power_db_vs_reference",
        tier: Tier::Quick,
        run: receive::power_db_vs_reference,
    },
    TestCase {
        name: "extremes_rx_kernels",
        tier: Tier::Full,
        run: receive::extremes_rx_kernels,
    },
    TestCase {
        name: "fft_c32_vs_reference_64",
        tier: Tier::Quick,
        run: fft::fft_c32_vs_reference_64,
    },
    TestCase {
        name: "fft_c32_vs_reference_1024",
        tier: Tier::Quick,
        run: fft::fft_c32_vs_reference_1024,
    },
    TestCase {
        name: "fft_cq15_fixed_vs_reference_1024",
        tier: Tier::Quick,
        run: fft::fft_cq15_fixed_vs_reference_1024,
    },
    TestCase {
        name: "fft_cq15_bfp_vs_reference_1024",
        tier: Tier::Quick,
        run: fft::fft_cq15_bfp_vs_reference_1024,
    },
    TestCase {
        name: "fft_roundtrip_c32",
        tier: Tier::Quick,
        run: fft::fft_roundtrip_c32,
    },
    TestCase {
        name: "fft_roundtrip_cq15_bfp",
        tier: Tier::Quick,
        run: fft::fft_roundtrip_cq15_bfp,
    },
    TestCase {
        name: "rfft_vs_reference_1024",
        tier: Tier::Quick,
        run: fft::rfft_vs_reference_1024,
    },
    TestCase {
        name: "irfft_vs_reference_1024",
        tier: Tier::Quick,
        run: fft::irfft_vs_reference_1024,
    },
    TestCase {
        name: "rfft_roundtrip_f32",
        tier: Tier::Quick,
        run: fft::rfft_roundtrip_f32,
    },
    TestCase {
        name: "fft_weak_tone_bfp",
        tier: Tier::Full,
        run: fft::fft_weak_tone_bfp,
    },
    TestCase {
        name: "fft_parseval_c32",
        tier: Tier::Quick,
        run: fft::fft_parseval_c32,
    },
    TestCase {
        name: "extremes_fft",
        tier: Tier::Full,
        run: fft::extremes_fft,
    },
    TestCase {
        name: "convert_out_all_formats_roundtrip",
        tier: Tier::Quick,
        run: transmit::convert_out_all_formats_roundtrip,
    },
    TestCase {
        name: "fir_interpolate_c32_vs_reference",
        tier: Tier::Quick,
        run: transmit::fir_interpolate_c32_vs_reference,
    },
    TestCase {
        name: "fir_interpolate_cq15_vs_reference",
        tier: Tier::Quick,
        run: transmit::fir_interpolate_cq15_vs_reference,
    },
    TestCase {
        name: "fir_interpolate_real_vs_reference",
        tier: Tier::Quick,
        run: transmit::fir_interpolate_real_vs_reference,
    },
    TestCase {
        name: "fir_interpolate_block_invariance",
        tier: Tier::Quick,
        run: transmit::fir_interpolate_block_invariance,
    },
    TestCase {
        name: "fm_mod_c32_vs_reference",
        tier: Tier::Quick,
        run: transmit::fm_mod_c32_vs_reference,
    },
    TestCase {
        name: "fm_mod_cq15_vs_reference",
        tier: Tier::Quick,
        run: transmit::fm_mod_cq15_vs_reference,
    },
    TestCase {
        name: "fm_mod_block_invariance",
        tier: Tier::Quick,
        run: transmit::fm_mod_block_invariance,
    },
    TestCase {
        name: "ddc_equals_chain",
        tier: Tier::Quick,
        run: transmit::ddc_equals_chain,
    },
    TestCase {
        name: "duc_equals_chain",
        tier: Tier::Quick,
        run: transmit::duc_equals_chain,
    },
    TestCase {
        name: "fm_demod_equals_chain",
        tier: Tier::Quick,
        run: transmit::fm_demod_equals_chain,
    },
    TestCase {
        name: "ddc_partial_output_keeps_phase",
        tier: Tier::Quick,
        run: transmit::ddc_partial_output_keeps_phase,
    },
    TestCase {
        name: "e2e_fm_rx_f32",
        tier: Tier::Quick,
        run: transmit::e2e_fm_rx_f32,
    },
    TestCase {
        name: "e2e_fm_rx_q15",
        tier: Tier::Quick,
        run: transmit::e2e_fm_rx_q15,
    },
    TestCase {
        name: "e2e_fm_txrx_f32",
        tier: Tier::Quick,
        run: transmit::e2e_fm_txrx_f32,
    },
    TestCase {
        name: "e2e_fm_txrx_q15",
        tier: Tier::Quick,
        run: transmit::e2e_fm_txrx_q15,
    },
    TestCase {
        name: "e2e_fm_rx_f32_1s",
        tier: Tier::Full,
        run: transmit::e2e_fm_rx_f32_1s,
    },
    TestCase {
        name: "e2e_fm_rx_q15_1s",
        tier: Tier::Full,
        run: transmit::e2e_fm_rx_q15_1s,
    },
    TestCase {
        name: "e2e_fm_txrx_f32_1s",
        tier: Tier::Full,
        run: transmit::e2e_fm_txrx_f32_1s,
    },
    TestCase {
        name: "e2e_fm_txrx_q15_1s",
        tier: Tier::Full,
        run: transmit::e2e_fm_txrx_q15_1s,
    },
    TestCase {
        name: "extremes_tx_kernels",
        tier: Tier::Full,
        run: transmit::extremes_tx_kernels,
    },
    TestCase {
        name: "dot_c32_vs_reference",
        tier: Tier::Quick,
        run: dot_blocks::dot_c32_vs_reference,
    },
    TestCase {
        name: "dot_cq15_vs_reference",
        tier: Tier::Quick,
        run: dot_blocks::dot_cq15_vs_reference,
    },
    TestCase {
        name: "dot_real_vs_reference",
        tier: Tier::Quick,
        run: dot_blocks::dot_real_vs_reference,
    },
    TestCase {
        name: "extremes_dot",
        tier: Tier::Full,
        run: dot_blocks::extremes_dot,
    },
    TestCase {
        name: "block_ddc_vs_chain",
        tier: Tier::Quick,
        run: dot_blocks::block_ddc_vs_chain,
    },
    TestCase {
        name: "block_fm_demod_sinad",
        tier: Tier::Quick,
        run: dot_blocks::block_fm_demod_sinad,
    },
    TestCase {
        name: "block_spectrum_tone_level",
        tier: Tier::Quick,
        run: dot_blocks::block_spectrum_tone_level,
    },
    TestCase {
        name: "block_resample_ppm_count",
        tier: Tier::Quick,
        run: dot_blocks::block_resample_ppm_count,
    },
    TestCase {
        name: "backend_vs_scalar_convert",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_convert,
    },
    TestCase {
        name: "backend_vs_scalar_convert_out",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_convert_out,
    },
    TestCase {
        name: "backend_vs_scalar_rotate",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_rotate,
    },
    TestCase {
        name: "backend_vs_scalar_fir",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_fir,
    },
    TestCase {
        name: "backend_vs_scalar_fir_decimate",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_fir_decimate,
    },
    TestCase {
        name: "backend_vs_scalar_fir_interpolate",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_fir_interpolate,
    },
    TestCase {
        name: "backend_vs_scalar_mag_sq",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_mag_sq,
    },
    TestCase {
        name: "backend_vs_scalar_mag",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_mag,
    },
    TestCase {
        name: "backend_vs_scalar_quad_demod",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_quad_demod,
    },
    TestCase {
        name: "backend_vs_scalar_fm_mod",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_fm_mod,
    },
    TestCase {
        name: "backend_vs_scalar_fft",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_fft,
    },
    TestCase {
        name: "backend_vs_scalar_biquad",
        tier: Tier::Quick,
        run: backend::backend_vs_scalar_biquad,
    },
    TestCase {
        name: "backend_vs_scalar_halfband",
        tier: Tier::Quick,
        run: halfband_backend::backend_vs_scalar_halfband,
    },
    TestCase {
        name: "backend_vs_scalar_real_to_complex",
        tier: Tier::Quick,
        run: halfband_backend::backend_vs_scalar_real_to_complex,
    },
    TestCase {
        name: "differential_detect_c32",
        tier: Tier::Quick,
        run: differential_detect::differential_detect_c32,
    },
    TestCase {
        name: "extremes_differential_detect",
        tier: Tier::Full,
        run: differential_detect::extremes_differential_detect,
    },
    TestCase {
        name: "differential_encode_c32",
        tier: Tier::Quick,
        run: differential_encode::differential_encode_c32,
    },
    TestCase {
        name: "extremes_differential_encode",
        tier: Tier::Full,
        run: differential_encode::extremes_differential_encode,
    },
    TestCase {
        name: "backend_vs_scalar_differential_encode",
        tier: Tier::Quick,
        run: differential_encode::backend_vs_scalar_differential_encode,
    },
    TestCase {
        name: "iq_moments_c32",
        tier: Tier::Quick,
        run: iq_moments::iq_moments_c32,
    },
    TestCase {
        name: "iq_moments_cq15",
        tier: Tier::Quick,
        run: iq_moments::iq_moments_cq15,
    },
    TestCase {
        name: "extremes_iq_moments",
        tier: Tier::Full,
        run: iq_moments::extremes_iq_moments,
    },
    TestCase {
        name: "moving_sum_f32",
        tier: Tier::Quick,
        run: moving_sum::moving_sum_f32,
    },
    TestCase {
        name: "moving_sum_c32",
        tier: Tier::Quick,
        run: moving_sum::moving_sum_c32,
    },
    TestCase {
        name: "extremes_moving_sum",
        tier: Tier::Full,
        run: moving_sum::extremes_moving_sum,
    },
    TestCase {
        name: "backend_vs_scalar_stereo_matrix",
        tier: Tier::Quick,
        run: stereo_backend::backend_vs_scalar_stereo_matrix,
    },
    TestCase {
        name: "squelch_c32",
        tier: Tier::Quick,
        run: squelch::squelch_c32,
    },
    TestCase {
        name: "squelch_cq15",
        tier: Tier::Quick,
        run: squelch::squelch_cq15,
    },
    TestCase {
        name: "extremes_squelch",
        tier: Tier::Full,
        run: squelch::extremes_squelch,
    },
    TestCase {
        name: "block_squelch_gate",
        tier: Tier::Quick,
        run: squelch::block_squelch_gate,
    },
    TestCase {
        name: "e2e_nfm_rx_f32",
        tier: Tier::Quick,
        run: squelch::e2e_nfm_rx_f32,
    },
    TestCase {
        name: "e2e_nfm_rx_q15",
        tier: Tier::Quick,
        run: squelch::e2e_nfm_rx_q15,
    },
    TestCase {
        name: "e2e_nfm_rx_f32_2s",
        tier: Tier::Full,
        run: squelch::e2e_nfm_rx_f32_2s,
    },
    TestCase {
        name: "e2e_nfm_rx_q15_2s",
        tier: Tier::Full,
        run: squelch::e2e_nfm_rx_q15_2s,
    },
    TestCase {
        name: "mag_c32",
        tier: Tier::Quick,
        run: am_receive::mag_c32,
    },
    TestCase {
        name: "mag_cq15",
        tier: Tier::Quick,
        run: am_receive::mag_cq15,
    },
    TestCase {
        name: "dc_block_real_f32",
        tier: Tier::Quick,
        run: am_receive::dc_block_real_f32,
    },
    TestCase {
        name: "dc_block_real_q15",
        tier: Tier::Quick,
        run: am_receive::dc_block_real_q15,
    },
    TestCase {
        name: "agc_c32",
        tier: Tier::Quick,
        run: am_receive::agc_c32,
    },
    TestCase {
        name: "agc_cq15",
        tier: Tier::Quick,
        run: am_receive::agc_cq15,
    },
    TestCase {
        name: "extremes_am_receive",
        tier: Tier::Full,
        run: am_receive::extremes_am_receive,
    },
    TestCase {
        name: "block_agc_level",
        tier: Tier::Quick,
        run: am_receive::block_agc_level,
    },
    TestCase {
        name: "e2e_am_rx_f32",
        tier: Tier::Quick,
        run: am_receive::e2e_am_rx_f32,
    },
    TestCase {
        name: "e2e_am_rx_q15",
        tier: Tier::Quick,
        run: am_receive::e2e_am_rx_q15,
    },
    TestCase {
        name: "e2e_am_rx_f32_1s",
        tier: Tier::Full,
        run: am_receive::e2e_am_rx_f32_1s,
    },
    TestCase {
        name: "e2e_am_rx_q15_1s",
        tier: Tier::Full,
        run: am_receive::e2e_am_rx_q15_1s,
    },
    TestCase {
        name: "block_ssb_demod_usb",
        tier: Tier::Quick,
        run: ssb::block_ssb_demod_usb,
    },
    TestCase {
        name: "block_ssb_demod_lsb",
        tier: Tier::Quick,
        run: ssb::block_ssb_demod_lsb,
    },
    TestCase {
        name: "block_ssb_sideband_switch",
        tier: Tier::Quick,
        run: ssb::block_ssb_sideband_switch,
    },
    TestCase {
        name: "e2e_ssb_rx_f32",
        tier: Tier::Quick,
        run: ssb::e2e_ssb_rx_f32,
    },
    TestCase {
        name: "e2e_ssb_rx_q15",
        tier: Tier::Quick,
        run: ssb::e2e_ssb_rx_q15,
    },
    TestCase {
        name: "e2e_ssb_rx_f32_1s",
        tier: Tier::Full,
        run: ssb::e2e_ssb_rx_f32_1s,
    },
    TestCase {
        name: "e2e_ssb_rx_q15_1s",
        tier: Tier::Full,
        run: ssb::e2e_ssb_rx_q15_1s,
    },
    TestCase {
        name: "biquad_c32",
        tier: Tier::Quick,
        run: biquad::biquad_c32,
    },
    TestCase {
        name: "biquad_cq15",
        tier: Tier::Quick,
        run: biquad::biquad_cq15,
    },
    TestCase {
        name: "biquad_real_f32",
        tier: Tier::Quick,
        run: biquad::biquad_real_f32,
    },
    TestCase {
        name: "biquad_real_q15",
        tier: Tier::Quick,
        run: biquad::biquad_real_q15,
    },
    TestCase {
        name: "extremes_biquad",
        tier: Tier::Full,
        run: biquad::extremes_biquad,
    },
    TestCase {
        name: "block_biquad_response",
        tier: Tier::Quick,
        run: biquad::block_biquad_response,
    },
    TestCase {
        name: "e2e_nfm_ctcss_f32",
        tier: Tier::Full,
        run: biquad::e2e_nfm_ctcss_f32,
    },
    TestCase {
        name: "e2e_nfm_ctcss_q15",
        tier: Tier::Full,
        run: biquad::e2e_nfm_ctcss_q15,
    },
    TestCase {
        name: "halfband_c32",
        tier: Tier::Quick,
        run: halfband::halfband_c32,
    },
    TestCase {
        name: "halfband_cq15",
        tier: Tier::Quick,
        run: halfband::halfband_cq15,
    },
    TestCase {
        name: "halfband_real_f32",
        tier: Tier::Quick,
        run: halfband::halfband_real_f32,
    },
    TestCase {
        name: "halfband_real_q15",
        tier: Tier::Quick,
        run: halfband::halfband_real_q15,
    },
    TestCase {
        name: "real_to_complex_c32",
        tier: Tier::Quick,
        run: halfband::real_to_complex_c32,
    },
    TestCase {
        name: "real_to_complex_cq15",
        tier: Tier::Quick,
        run: halfband::real_to_complex_cq15,
    },
    TestCase {
        name: "extremes_halfband",
        tier: Tier::Full,
        run: halfband::extremes_halfband,
    },
    TestCase {
        name: "block_halfband_decimate_alias",
        tier: Tier::Quick,
        run: halfband::block_halfband_decimate_alias,
    },
    TestCase {
        name: "block_real_to_iq_tone",
        tier: Tier::Quick,
        run: halfband::block_real_to_iq_tone,
    },
    TestCase {
        name: "e2e_real_fm_rx_f32",
        tier: Tier::Quick,
        run: halfband::e2e_real_fm_rx_f32,
    },
    TestCase {
        name: "e2e_real_fm_rx_q15",
        tier: Tier::Quick,
        run: halfband::e2e_real_fm_rx_q15,
    },
    TestCase {
        name: "e2e_real_fm_rx_f32_1s",
        tier: Tier::Full,
        run: halfband::e2e_real_fm_rx_f32_1s,
    },
    TestCase {
        name: "e2e_real_fm_rx_q15_1s",
        tier: Tier::Full,
        run: halfband::e2e_real_fm_rx_q15_1s,
    },
    TestCase {
        name: "stereo_pll_f32",
        tier: Tier::Quick,
        run: stereo::stereo_pll_f32,
    },
    TestCase {
        name: "stereo_pll_q15",
        tier: Tier::Quick,
        run: stereo::stereo_pll_q15,
    },
    TestCase {
        name: "stereo_matrix_c32",
        tier: Tier::Quick,
        run: stereo::stereo_matrix_c32,
    },
    TestCase {
        name: "stereo_matrix_cq15",
        tier: Tier::Quick,
        run: stereo::stereo_matrix_cq15,
    },
    TestCase {
        name: "extremes_stereo",
        tier: Tier::Full,
        run: stereo::extremes_stereo,
    },
    TestCase {
        name: "block_fm_stereo_demod_separation",
        tier: Tier::Quick,
        run: stereo::block_fm_stereo_demod_separation,
    },
    TestCase {
        name: "block_fm_stereo_demod_mono",
        tier: Tier::Quick,
        run: stereo::block_fm_stereo_demod_mono,
    },
    TestCase {
        name: "e2e_fm_stereo_f32",
        tier: Tier::Quick,
        run: stereo::e2e_fm_stereo_f32,
    },
    TestCase {
        name: "e2e_fm_stereo_q15",
        tier: Tier::Quick,
        run: stereo::e2e_fm_stereo_q15,
    },
    TestCase {
        name: "e2e_fm_stereo_mono",
        tier: Tier::Full,
        run: stereo::e2e_fm_stereo_mono,
    },
    TestCase {
        name: "e2e_fm_stereo_f32_2s",
        tier: Tier::Full,
        run: stereo::e2e_fm_stereo_f32_2s,
    },
    TestCase {
        name: "e2e_fm_stereo_q15_2s",
        tier: Tier::Full,
        run: stereo::e2e_fm_stereo_q15_2s,
    },
    TestCase {
        name: "e2e_fm_stereo_switch_f32",
        tier: Tier::Full,
        run: stereo::e2e_fm_stereo_switch_f32,
    },
    TestCase {
        name: "preemph_limit_f32",
        tier: Tier::Quick,
        run: preemph_limit::preemph_limit_f32,
    },
    TestCase {
        name: "preemph_limit_q15",
        tier: Tier::Quick,
        run: preemph_limit::preemph_limit_q15,
    },
    TestCase {
        name: "extremes_preemph_limit",
        tier: Tier::Full,
        run: preemph_limit::extremes_preemph_limit,
    },
    TestCase {
        name: "block_preemph_limit_peak",
        tier: Tier::Quick,
        run: preemph_limit::block_preemph_limit_peak,
    },
    TestCase {
        name: "chain_fm_receiver",
        tier: Tier::Quick,
        run: chain::chain_fm_receiver,
    },
    TestCase {
        name: "add_c32",
        tier: Tier::Quick,
        run: two_port::add_c32,
    },
    TestCase {
        name: "add_cq15",
        tier: Tier::Quick,
        run: two_port::add_cq15,
    },
    TestCase {
        name: "mul_c32",
        tier: Tier::Quick,
        run: two_port::mul_c32,
    },
    TestCase {
        name: "mul_cq15",
        tier: Tier::Quick,
        run: two_port::mul_cq15,
    },
    TestCase {
        name: "mul_real_q15",
        tier: Tier::Quick,
        run: two_port::mul_real_q15,
    },
    TestCase {
        name: "oscillate_c32",
        tier: Tier::Quick,
        run: two_port::oscillate_c32,
    },
    TestCase {
        name: "oscillate_cq15",
        tier: Tier::Quick,
        run: two_port::oscillate_cq15,
    },
    TestCase {
        name: "interleave_c32",
        tier: Tier::Quick,
        run: two_port::interleave_c32,
    },
    TestCase {
        name: "interleave_cq15",
        tier: Tier::Quick,
        run: two_port::interleave_cq15,
    },
    TestCase {
        name: "extremes_two_port",
        tier: Tier::Full,
        run: two_port::extremes_two_port,
    },
    TestCase {
        name: "block_nco_phase_lock",
        tier: Tier::Full,
        run: two_port::block_nco_phase_lock,
    },
    TestCase {
        name: "block_make_complex_roundtrip",
        tier: Tier::Quick,
        run: two_port::block_make_complex_roundtrip,
    },
    TestCase {
        name: "noise_blank_c32",
        tier: Tier::Quick,
        run: noise_reduction::noise_blank_c32,
    },
    TestCase {
        name: "noise_blank_cq15",
        tier: Tier::Quick,
        run: noise_reduction::noise_blank_cq15,
    },
    TestCase {
        name: "auto_notch_f32",
        tier: Tier::Quick,
        run: noise_reduction::auto_notch_f32,
    },
    TestCase {
        name: "extremes_noise_reduction",
        tier: Tier::Full,
        run: noise_reduction::extremes_noise_reduction,
    },
    TestCase {
        name: "am_mod_c32",
        tier: Tier::Quick,
        run: am_mod::am_mod_c32,
    },
    TestCase {
        name: "am_mod_cq15",
        tier: Tier::Quick,
        run: am_mod::am_mod_cq15,
    },
    TestCase {
        name: "extremes_am_mod",
        tier: Tier::Full,
        run: am_mod::extremes_am_mod,
    },
    TestCase {
        name: "preemph_limit_stereo_c32",
        tier: Tier::Quick,
        run: stereo_tx::preemph_limit_stereo_c32,
    },
    TestCase {
        name: "stereo_encode_c32",
        tier: Tier::Quick,
        run: stereo_tx::stereo_encode_c32,
    },
    TestCase {
        name: "extremes_stereo_tx",
        tier: Tier::Full,
        run: stereo_tx::extremes_stereo_tx,
    },
    TestCase {
        name: "symbol_sync_c32",
        tier: Tier::Quick,
        run: symbol_sync::symbol_sync_c32,
    },
    TestCase {
        name: "symbol_sync_f32",
        tier: Tier::Quick,
        run: symbol_sync::symbol_sync_f32,
    },
    TestCase {
        name: "extremes_symbol_sync",
        tier: Tier::Full,
        run: symbol_sync::extremes_symbol_sync,
    },
    TestCase {
        name: "costas_c32",
        tier: Tier::Quick,
        run: costas::costas_c32,
    },
    TestCase {
        name: "extremes_costas",
        tier: Tier::Full,
        run: costas::extremes_costas,
    },
    TestCase {
        name: "dot_complex_c32",
        tier: Tier::Quick,
        run: dot_complex_equalize::dot_complex_c32,
    },
    TestCase {
        name: "equalize_c32",
        tier: Tier::Quick,
        run: dot_complex_equalize::equalize_c32,
    },
    TestCase {
        name: "extremes_dot_complex_equalize",
        tier: Tier::Full,
        run: dot_complex_equalize::extremes_dot_complex_equalize,
    },
    TestCase {
        name: "channelize_c32",
        tier: Tier::Quick,
        run: channelize::channelize_c32,
    },
    TestCase {
        name: "extremes_channelize",
        tier: Tier::Full,
        run: channelize::extremes_channelize,
    },
    TestCase {
        name: "rds_shape_f32",
        tier: Tier::Quick,
        run: rds_tx::rds_shape_f32,
    },
    TestCase {
        name: "stereo_encode_rds_c32",
        tier: Tier::Quick,
        run: rds_tx::stereo_encode_rds_c32,
    },
    TestCase {
        name: "extremes_rds_tx",
        tier: Tier::Full,
        run: rds_tx::extremes_rds_tx,
    },
    TestCase {
        name: "gauss_noise_c32",
        tier: Tier::Quick,
        run: gauss_noise::gauss_noise_c32,
    },
    TestCase {
        name: "gauss_noise_q15",
        tier: Tier::Quick,
        run: gauss_noise::gauss_noise_q15,
    },
    TestCase {
        name: "extremes_gauss_noise",
        tier: Tier::Full,
        run: gauss_noise::extremes_gauss_noise,
    },
    TestCase {
        name: "scramble_c32",
        tier: Tier::Quick,
        run: scramble::scramble_c32,
    },
    TestCase {
        name: "scramble_cq15",
        tier: Tier::Quick,
        run: scramble::scramble_cq15,
    },
    TestCase {
        name: "extremes_scramble",
        tier: Tier::Full,
        run: scramble::extremes_scramble,
    },
    TestCase {
        name: "viterbi_presets",
        tier: Tier::Quick,
        run: viterbi::viterbi_presets,
    },
    TestCase {
        name: "extremes_viterbi",
        tier: Tier::Full,
        run: viterbi::extremes_viterbi,
    },
    TestCase {
        name: "xcorr_fft_c32",
        tier: Tier::Quick,
        run: xcorr_fft::xcorr_fft_c32,
    },
    TestCase {
        name: "extremes_xcorr_fft",
        tier: Tier::Full,
        run: xcorr_fft::extremes_xcorr_fft,
    },
];

fn ensure(cond: bool, f: impl FnOnce() -> Failure) -> Result<(), Failure> {
    if cond { Ok(()) } else { Err(f()) }
}

fn rng_known_answer(_arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "rng_known_answer";
    // Reference values of `pcg32-demo` (pcg_basic.c), seed 42, stream 54.
    const EXPECTED: [u32; 6] = [
        0xa15c_02b7,
        0x7b47_f409,
        0xba1d_3330,
        0x83d2_f293,
        0xbfa4_784b,
        0xcbed_606e,
    ];
    let mut rng = Pcg32::new(42, 54);
    for (i, want) in EXPECTED.iter().enumerate() {
        let got = rng.next_u32();
        ensure(got == *want, || {
            Failure::new(CASE, "wrong output")
                .detail(format_args!("draw {i}: got {got:#010x}, want {want:#010x}"))
        })?;
    }
    let mut rng = Pcg32::new(1, 1);
    for _ in 0..1000 {
        let x = rng.next_f64();
        ensure((0.0..1.0).contains(&x), || {
            Failure::new(CASE, "next_f64 out of range").detail(format_args!("{x}"))
        })?;
        let b = rng.below(7);
        ensure(b < 7, || {
            Failure::new(CASE, "below out of range").detail(format_args!("{b}"))
        })?;
    }
    let mut a = Pcg32::new(5, 6);
    let mut b = a.clone();
    for _ in 0..777 {
        a.next_u32();
    }
    b.advance(777);
    ensure(a == b, || {
        Failure::new(CASE, "advance differs from stepping")
    })
}

fn gen_tone_frequency(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "gen_tone_frequency";
    const N: usize = 256;
    const BIN: usize = 37;
    let mut c = arena.carver();
    let x = c.take::<Complex64>(N)?;
    let chunked = c.take::<Complex64>(N)?;
    let twiddle = c.take::<Complex64>(N)?;
    r#gen::tone(x, BIN as f64 / N as f64, 1.0, 0.0, 0);
    // Same signal in chunks of seven (the last one shorter).
    let mut start = 0usize;
    for piece in chunked.chunks_mut(7) {
        r#gen::tone(piece, BIN as f64 / N as f64, 1.0, 0.0, start as u64);
        start += piece.len();
    }
    let same = compare_complex(x, chunked.iter().copied(), 0);
    ensure(same.first_mismatch.is_none(), || {
        Failure::new(CASE, "chunked tone differs")
            .detail(format_args!("index {:?}", same.first_mismatch))
    })?;
    for (m, w) in twiddle.iter_mut().enumerate() {
        let a = -2.0 * PI * m as f64 / N as f64;
        *w = Complex64::new(libm::cos(a), libm::sin(a));
    }
    let mut peak = (0usize, 0.0f64);
    let mut mags = [0.0f64; N];
    for (k, mag) in mags.iter_mut().enumerate() {
        let mut acc = Complex64::new(0.0, 0.0);
        for (n, s) in x.iter().enumerate() {
            let w = twiddle.get(k * n % N).copied().unwrap_or_default();
            acc += s * w;
        }
        *mag = libm::sqrt(acc.re * acc.re + acc.im * acc.im);
        if *mag > peak.1 {
            peak = (k, *mag);
        }
    }
    ensure(peak.0 == BIN, || {
        Failure::new(CASE, "peak at the wrong bin").detail(format_args!("bin {}", peak.0))
    })?;
    for (k, mag) in mags.iter().enumerate().filter(|(k, _)| *k != BIN) {
        let db = 20.0 * libm::log10(peak.1 / mag.max(1e-300));
        ensure(db >= 100.0, || {
            Failure::new(CASE, "leakage too high").detail(format_args!("bin {k}: {db} dB"))
        })?;
    }
    Ok(())
}

/// Formats exercised by the round-trip case (everything but `Bits1`).
fn all_formats() -> [SampleFormat; 12] {
    [
        formats::CU8,
        formats::CS8,
        formats::CS16,
        formats::CS12_LSB16,
        formats::SC16_Q11,
        formats::CS16_PLANAR,
        formats::PACKED12,
        formats::PACKED10,
        formats::I2S32_MSB,
        formats::CF32,
        formats::RF32,
        formats::RS16,
    ]
}

/// Largest allowed round-trip error: half an LSB (f32 containers: rounding of f32).
fn half_lsb(f: &SampleFormat) -> f64 {
    if f.container() == sdrk_io::Container::F32 {
        return 1e-7;
    }
    let fs = match f.full_scale() {
        FullScale::Explicit(v) => f64::from(v),
        FullScale::PowerOfTwo => (1u64 << (f.bits() - 1)) as f64,
    };
    0.5 / fs + 1e-12
}

fn encode_decode_roundtrip_all_formats(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "encode_decode_roundtrip_all_formats";
    const N: usize = 512;
    let mut c = arena.carver();
    let samples = c.take::<Complex64>(N)?;
    let bytes = c.take::<u8>(N * 8)?;
    let decoded = c.take::<Complex64>(N)?;
    let mut rng = Pcg32::new(99, 1);
    for s in samples.iter_mut() {
        let re = (rng.next_f64() * 2.0 - 1.0) * 0.99;
        let im = (rng.next_f64() * 2.0 - 1.0) * 0.99;
        *s = Complex64::new(re, im);
    }
    for (i, format) in all_formats().iter().enumerate() {
        let real = format.layout() == sdrk_io::Layout::Real;
        let written = encode(format, samples, bytes)?;
        let used = bytes.get(..written).unwrap_or_default();
        let count = decode_reference(format, used, decoded)?;
        ensure(count == N, || {
            Failure::new(CASE, "wrong sample count").detail(format_args!("format {i}: {count}"))
        })?;
        let tol = half_lsb(format);
        for (k, (want, got)) in samples.iter().zip(decoded.iter()).enumerate() {
            let want_im = if real { 0.0 } else { want.im };
            let err = libm::fabs(want.re - got.re).max(libm::fabs(want_im - got.im));
            ensure(err <= tol, || {
                Failure::new(CASE, "round-trip error too large")
                    .detail(format_args!("format {i}, sample {k}: {err} > {tol}"))
            })?;
        }
    }
    // Spot values.
    let one = |format: &SampleFormat, re: f64, im: f64, want: &[u8]| -> Result<(), Failure> {
        let mut out = [0u8; 8];
        let n = encode(format, &[Complex64::new(re, im)], &mut out)?;
        ensure(out.get(..n) == Some(want), || {
            Failure::new(CASE, "spot value differs").detail(format_args!("{re} {im}"))
        })
    };
    one(&formats::CU8, 0.0, -1.0, &[128, 0])?;
    one(&formats::CU8, 1.0, 0.0, &[255, 128])?;
    one(&formats::CS16, 1.0, -1.0, &[0xFF, 0x7F, 0x00, 0x80])?;
    one(&formats::CS12_LSB16, 0.5, 0.0, &[0x00, 0x04, 0, 0])?;
    one(&formats::SC16_Q11, -1.0, 0.0, &[0x00, 0xF8, 0, 0])?;
    one(
        &formats::PACKED12,
        f64::from(1.0f32 / 2048.0),
        -1.0 / 2048.0,
        &[0x01, 0xF0, 0xFF],
    )
}

fn random_cq15(rng: &mut Pcg32) -> CQ15 {
    CQ15 {
        re: Q15((rng.next_u32() >> 16) as i16),
        im: Q15((rng.next_u32() >> 16) as i16),
    }
}

fn scale_scalar_vs_reference(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "scale_scalar_vs_reference";
    const N: usize = 1024;
    let mut rng = Pcg32::new(7, 3);
    {
        let mut c = arena.carver();
        let input = c.take::<CQ15>(N)?;
        let fb = c.take::<CQ15>(N)?;
        let rf = c.take::<CQ15>(N)?;
        let fac = c.take::<CQ15>(N)?;
        for s in input.iter_mut() {
            *s = random_cq15(&mut rng);
        }
        for gain in [Q15(0), Q15(1), Q15(16384), Q15::MAX, Q15::MIN, Q15(-12345)] {
            for extremes in [false, true] {
                if extremes {
                    r#gen::extreme::full_scale_alternating(input);
                    if let Some(first) = input.first_mut() {
                        *first = CQ15 {
                            re: Q15::MIN,
                            im: Q15::MIN,
                        };
                    }
                }
                Scale::<CQ15>::scale(&Scalar, input, fb, gain)?;
                Scale::<CQ15>::scale(&Reference, input, rf, gain)?;
                Scale::<CQ15>::scale(&Sdrk, input, fac, gain)?;
                for (name, got) in [("scalar", &*fb), ("facade", &*fac)] {
                    if let Some(i) = bit_exact(rf, got) {
                        return Err(Failure::new(CASE, "not bit-exact to the reference")
                            .detail(format_args!("{name}, gain {}, index {i}", gain.0)));
                    }
                }
            }
        }
    }
    let mut c = arena.carver();
    let input = c.take::<C32>(N)?;
    let fb = c.take::<C32>(N)?;
    let rf = c.take::<C32>(N)?;
    let want = c.take::<Complex64>(N)?;
    for s in input.iter_mut() {
        let re = (rng.next_f64() * 2.0 - 1.0) as f32;
        let im = (rng.next_f64() * 2.0 - 1.0) as f32;
        *s = C32::new(re, im);
    }
    let gain = 0.37f32;
    Scale::<C32>::scale(&Scalar, input, fb, gain)?;
    Scale::<C32>::scale(&Reference, input, rf, gain)?;
    for (w, i) in want.iter_mut().zip(input.iter()) {
        *w = Complex64::new(
            f64::from(i.re) * f64::from(gain),
            f64::from(i.im) * f64::from(gain),
        );
    }
    for (name, got) in [("scalar", &*fb), ("reference", &*rf)] {
        let cmp = compare_complex(want, got.iter().map(|s| s.to_c64()), 0);
        ensure(cmp.snr_db >= 140.0, || {
            Failure::new(CASE, "scale C32 below 140 dB")
                .detail(format_args!("{name}: {} dB", cmp.snr_db))
        })?;
    }
    Ok(())
}

fn same_rate<T: ComplexSample>(
    input: &[T],
    output: &mut [T],
    kernel: impl FnOnce(&[T], &mut [T]) -> sdrk_core::Result<()>,
) -> sdrk_core::Result<Progress> {
    let n = input.len().min(output.len());
    let internal = || sdrk_core::Error::Internal("slice split");
    let (i, _) = input.split_at_checked(n).ok_or_else(internal)?;
    let (o, _) = output.split_at_mut_checked(n).ok_or_else(internal)?;
    kernel(i, o)?;
    Ok(Progress {
        consumed: n,
        produced: n,
    })
}

fn scale_block_invariance(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "scale_block_invariance";
    const N: usize = 4096;
    let mut rng = Pcg32::new(11, 5);
    {
        let mut c = arena.carver();
        let input = c.take::<CQ15>(N)?;
        let whole = c.take::<CQ15>(N)?;
        let chunked = c.take::<CQ15>(N)?;
        for s in input.iter_mut() {
            *s = random_cq15(&mut rng);
        }
        let report = check_block_invariance(
            input,
            whole,
            chunked,
            ChunkPlan::new(1, 97),
            || (),
            |(), i, o| same_rate(i, o, |i, o| Scale::<CQ15>::scale(&Sdrk, i, o, Q15(23456))),
        )?;
        ensure(report.outputs == N, || {
            Failure::new(CASE, "wrong output count").detail(format_args!("{}", report.outputs))
        })?;
    }
    let mut c = arena.carver();
    let input = c.take::<C32>(N)?;
    let whole = c.take::<C32>(N)?;
    let chunked = c.take::<C32>(N)?;
    for s in input.iter_mut() {
        *s = C32::new(rng.next_f64() as f32, -(rng.next_f64() as f32));
    }
    check_block_invariance(
        input,
        whole,
        chunked,
        ChunkPlan::new(2, 53),
        || (),
        |(), i, o| same_rate(i, o, |i, o| Scale::<C32>::scale(&Sdrk, i, o, 0.8)),
    )?;
    Ok(())
}
