# `xcorr_fft`

## Contract

- Tolerance against the f64 direct convolution of the reference: the error is that of one forward FFT, a spectral product and one inverse FFT. The spectral product is the fixed formula `re = Wr Hr - Wi Hi`, `im = Wr Hi + Wi Hr` (four products, one subtraction, one addition, no FMA) and the history copy is exact on every level, so implementations differ only through the FFT of their level, in `H` and in every block.
- **Chunk invariance is bit-exact** per backend and level: the block boundaries are every `B = N - L + 1` samples from the start or the last reset, and a call runs `k = min(floor(input.len() / B), floor(output.len() / B))` blocks and consumes `k B` samples; a remainder is not consumed.
- A NaN or an infinity in one input sample makes every output of each block whose window holds it non-finite, at most two blocks; every other block equals the output without the bad sample bit for bit. Silence gives exact zeros.

## Decisions

| # | Decision |
| --- | --- |
| K-xcorr_fft-1 | **The reference recovers the taps from `H`**: the state holds only the spectrum (a state of `from_spectrum` has no taps), so `Reference` computes the taps once per call in f64 and keeps them in the scratch as two `C32` parts; it runs the driver of the scalar, so the block boundaries, the consumption and the history are the scalar's. Heap-free and faithful to the state. The states of `Reference` are built with `Scalar`, so the yardstick does not depend on the level. |
| K-xcorr_fft-2 | **No tap scaling**: the forward `C32` FFT is unnormalised and the inverse divides by `N`, so `IFFT_N{FFT_N{w} H}` is the convolution without a factor and the taps are not pre-scaled. |
| K-xcorr_fft-3 | **Bit-exact chunk invariance in a tolerance kernel, because** the same windows run through the same FFTs for every chunking, so a tolerance check of chunked runs would hide an off-by-one in the history advance or a shifted block phase. |
| K-xcorr_fft-4 | **The state `XcorrFftState<T, S, Sh, Sc, Tw>`** has the twiddle storage `Tw` of its `FftPlan<T, Tw>` as a fifth parameter; the constructors exist for `C32` only, the history must be exactly `L - 1` and the scratch exactly `N` values (`LengthMismatch`); the driver `xcorr_fft_with` and the block `overlap_save_block` are public, so that a backend reuses the driver with the FFT of its level. |
| K-xcorr_fft-5 | **The kernel writes the spectral product itself** with the fixed formula instead of calling the backend `mul`, whose SIMD form fuses: every SIMD level reproduces the scalar product bit for bit (a NaN by class, R090). |
| K-xcorr_fft-6 | **The SIMD path runs the driver of the scalar at the dispatched level**, with the `C32` FFT of that level for both transforms (`fft::forward_at`, the level-pinned `fft::inverse_at` scaled by `1 / N`) and the spectral product on whole vectors (the `Split` of `rotate`; the lane order does not matter, the product is element-wise); one dispatch per call, not per transform. |
| K-xcorr_fft-7 | **The copies are `copy_from_slice` but at `avx2`**: the history advance (the copy `advance` of `xcorr_fft_with`) and the block copies of the scalar and of the SIMD path at `sse2`, `sse4.2`, `avx512`, `neon` and `simd128` are `copy_from_slice`, faster than element loops and vector copies; the SIMD path at `avx2` and `avx2-runtime` copies without `memcpy`, the history with an element loop and the block with whole vectors: a `memcpy` in either copy made `xcorr_fft_n512` slower on `znver3` (Forms tried). |
| K-xcorr_fft-8 | **`H` is the forward FFT of the level that runs the kernel**: `XcorrFftState::new` and `xcorr_spectrum` take the FFT as their first parameter, so one FFT serves `H` and every block, and `sdrk-core` calls no `Scalar`, which is a crate above it. |

## Forms tried

- Element loops and vector copies at `sse2`, `sse4.2`, `avx512`, `neon` and `simd128` (K-xcorr_fft-7): slower; `copy_from_slice` is up to 10.9 % faster (CI run 52181653803).
- A `memcpy` in the history advance or in the block copy at `avx2`: `xcorr_fft_n512` 3.1 % slower on `znver3` (CI runs 52167125070, 52176123092).
