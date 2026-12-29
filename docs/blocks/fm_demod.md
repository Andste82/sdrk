# `fm_demod`

## Contract

- The fused kernel `fm_demod` (`quad_demod`, then `deemphasis` with `DeemphasisState::new(deemphasis_us * 1e-6, fs)`), then `resample_real` with L = 1 and M = `audio_decimation`. `deemphasis_us = 0` calls `quad_demod` alone; with `audio_decimation` 1 there is no audio filter and `audio_cutoff_hz` is ignored.
- The discriminator gain is `fs / (2 pi deviation_hz)` for `C32` and raw 32767 for `CQ15`.
- The audio low-pass is designed at the input rate: cutoff `audio_cutoff_hz`, transition `audio_cutoff_hz / 4`, 60 dB, at most 1023 taps. The storage plan holds the work storage of `resample_real` too (`work_len(taps, 1)` taps, K-resample-8; none for `f32`).

## Decisions

- **B-fm_demod-1 The stop band below the output Nyquist frequency, whole pieces.** The stop band of the audio filter (`cutoff + transition / 2`) must not exceed half the output rate (`OutOfRange` on `audio_cutoff_hz`): beyond it the wanted band aliases. The block works in pieces of `FM_DEMOD_CHUNK` (256) input samples and never takes more than `room * audio_decimation`, so the decimator always takes the whole piece and no demodulated sample waits in the block.
- **B-fm_demod-2 The `CQ15` gain does not depend on `deviation_hz`.** The output unit, phase per sample divided by pi, is independent of the deviation; `deviation_hz` acts on `C32` only.
