# `am_demod`

## Contract

- `mag`, then `dc_block_real` with the pole `r = exp(-2 pi dc_cutoff_hz / fs)` rounded to `f32` or `Q15` (none with `dc_cutoff_hz` 0), then `resample_real` with L = 1 and M = `audio_decimation`; the audio filter is that of `fm_demod`, its work storage in the storage plan too (K-resample-8). Pieces of 256 input samples.
- Chain order for AM: `ddc -> squelch -> agc -> am_demod`; the `agc` sets the audio level.

## Decisions

- **B-am_demod-1 A pole that rounds to 1 is rejected before the build.** `validate`, `storage_bytes` and `rate_out` build the DC blocker state in `f32` and in `Q15` and give its `InvalidParameter`, so the pipeline reports it in its validation, whatever the sample type of the flow.
- **B-am_demod-2 An envelope of exactly zero is silence.** Such a sample (a closed squelch, digital silence; in `CQ15` also `re = im = 0` after the AGC) gives zero audio and clears the DC blocker; only the runs of non-zero envelope between them go through `dc_block_real`. The audio is exactly zero outside a transmission instead of the decaying tail of the blocker; with `audio_decimation` above 1 the audio filter still rings out for its length. The block equals the kernel chain only for an input without exact zeros.
