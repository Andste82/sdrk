# `ssb_demod`

## Contract

- `rotate` (NCO `Nco::new(-s * c, fs)`), `fir_decimate` (factor `audio_decimation`), `rotate` (NCO `Nco::new(s * c, fs_out)`), then the real part of every sample. `c = (low_hz + high_hz) / 2`, `s = +1` for USB and `-1` for LSB; the low-pass at the input rate with the cutoff `(high_hz - low_hz) / 2`, `transition_hz`, `attenuation_db` and `max_taps`, quantized as in `fir`.
- `sideband` at run time flips the sign of both NCO increments from the next call; both phases continue, and both start at 0 after construction and `reset`.

## Decisions

- **B-ssb_demod-1 The unfused kernels, once per piece.** Pieces of `SSB_DEMOD_CHUNK` (256) samples with two complex work buffers from the storage, `rotate`, `fir_decimate` and `rotate` once per piece. The fused `ddc` cannot express the second `rotate` after the decimation; 256 samples amortize the calls and match the other receive blocks.
- **B-ssb_demod-2 The piece is what the filter takes whole.** The piece is limited to `FirDecimState::max_input_for_output(room)`; a partial take is an `Internal` error. The first oscillator advances by the whole piece, so taking less would leave its phase ahead of the input; the output does not depend on the size of the output buffer.
- **B-ssb_demod-3 The band check is exact.** `high_hz + transition_hz / 2 <= fs_out / 2` without the tolerance of the audio filter of `am_demod`; the order is `audio_decimation`, `0 <= low_hz < high_hz`, the band against the output rate, then the filter design with `max_taps`. `OutOfRange` names `low_hz` or `high_hz`; a NaN edge is rejected.
- **B-ssb_demod-4 The golden cases rotate with the block's phase increments.** The references compute the rotations in float64 from the 32-bit phase increments of the block (`round(frac(f / fs) 2^32)`), stored in the case parameters, and evaluate sine and cosine one value at a time: the comparison measures the filter and the sample arithmetic, not the frequency grid of the NCO, and the files do not depend on the CPU.
- **B-ssb_demod-5 No SIMD code and no entry of its own.** The block is three kernel calls per piece of 256 samples, so the vector paths of `rotate` and `fir_decimate` run on whole slices; the test `the_block_equals_the_kernel_chain` pins the block to the three calls bit for bit.
