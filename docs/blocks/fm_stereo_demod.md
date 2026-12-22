# `fm_stereo_demod`

## Contract

- Per piece of `FM_STEREO_DEMOD_CHUNK` (256) input samples: `quad_demod` with the gain of `fm_demod` (the multiplex), `biquad_real` with the pilot band-pass `biquad_coefs(Bandpass, 19000, 5, fs)`, `stereo_pll` (`pilot_hz` 19000, `natural_hz` = `pll_natural_hz`, the pilot level 0.1, for `CQ15` `0.1 * 2 * deviation_hz / fs`), `fir_decimate` (complex, factor `audio_decimation`, also with 1) with the audio low-pass of `fm_demod`, `stereo_matrix`, then `biquad` with the de-emphasis section `[alpha, 0, 0, -(1 - alpha), 0]`, `alpha = 1 - exp(-1 / (fs_audio * deemphasis_us * 1e-6))` at the output rate (skipped with `deemphasis_us` 0).
- Sum and difference pass the same audio filter, so they keep the same delay and gain (the separation depends on it). The de-emphasis acts on left and right after the matrix: on the multiplex it would attenuate the subcarrier.
- The output is stereo audio of the input's complex type (`re` left, `im` right). The input rate is at least 120 kHz (the multiplex reaches 53 kHz, the products of the loop 91 kHz), else `OutOfRange` of `sample_rate`; the stop band of the audio filter lies below half the output rate.

## Decisions

- **B-fm_stereo_demod-1 `mono` keeps the loop running.** The parameter `stereo` is stored as `FmStereoDemodConfig::mono` and calls `StereoPllState::set_enabled(!mono)`; `pilot_locked()` is the `is_stereo()` of the loop and does not depend on `stereo`. So `auto` restores stereo from the next sample without a new lock time, and an application can show the pilot while the output is forced to mono. `ComplexSample::Real` is bound to `RealSample<Complex = Self>`, which lets the generic block pass its buffers to the loop of `T::Real` without a shim per type.
- **B-fm_stereo_demod-2 The pilot loop is checked before the build.** `rate_out` and `storage_bytes` build the loop on a scratch state; for `CQ15` a `deviation_hz` that puts the pilot level outside `(0, 1]` is `OutOfRange` on `deviation_hz`, and one whose loop coefficients round to zero is the `InvalidParameter` of `StereoPllState::new`. Such a flow is a diagnostic of the validation, not a failure of the build.
