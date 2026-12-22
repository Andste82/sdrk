# fir_decimate

## Contract

- `FirDecimState<T, Taps, Hist>` holds the taps, a history of `N - 1` samples, the factor `M >= 1` and a countdown of input samples to skip. With `y_full[n] = sum h[k] x[n - k]` over the whole stream, the outputs are `y[m] = y_full[m M]`: the first input sample after a reset produces the first output.
- The accumulation is that of `fir` (K-fir-4), and only the emitted outputs are computed, so `M = 1` equals `fir` bit for bit. `CQ15`: `Acc64` per component, one rounding and saturation per emitted output.

## Decisions

- **K-fir_decimate-1 Consumption stops at the output that has no room.** `fir_decimate` consumes samples that produce nothing up to the next output that has no room and leaves that sample unconsumed: the newest sample is the one the next output refers to, and the output does not depend on the block size or the output buffer size.
- **K-fir_decimate-2 The factors are bounded.** `FirDecimState::new` rejects a factor, `ResampleState::new` (and so `fir_interpolate`) an `up` or `down`, of 0 or above `i32::MAX` with `InvalidParameter`, as empty taps; a wrong history length is `LengthMismatch`: the bound keeps the `i64` phase arithmetic of the family overflow free.
- **K-fir_decimate-3 The `C32` reference sums the definition in `f64`.** The reference of the rate-changing kernels accumulates in `f64` over the same taps and samples (the decimator over all taps of `y_full[m M]`, the resampler literally over the upsampled signal), and shares the history update with the scalar, which is not numeric.
- **K-fir_decimate-4 `max_input_for_output(out_len)` is `countdown + out_len * factor`, saturating.** The decimator emits at the input indices `countdown + j * factor`, so that sample is the first that does not fit.
- **K-fir_decimate-5 Exact lanes for `CQ15` on 64-bit targets.** With a 64-bit integer word the `CQ15` scalar computes every output as one exact dot product over its window: the taps reversed and padded once per call, pair sums of `Q15` products in `i32` plus the offset `K = 2^31 - 2^16`, read as `u32` and added in `u64` lanes, the offsets taken off once per output, so each component is the exact `i64` sum. The offset passes `black_box`: with the constant visible the compiler proves the sums equal to `i64` sums and returns to scalar products. Filters longer than the 240 taps of the exact lanes (K-fir_decimate-8) take groups of seven outputs (fourteen `i64` sums fit the registers beside the window pointers, sixteen spill), the rest of a call in groups of four and two; a 32-bit word keeps the engine of the family.
- **K-fir_decimate-6 The scalar keeps one ascending `f32` sum per output.** It stays slightly below an opponent that adds from the oldest sample on; the order is the contract, the gap is accepted.
- **K-fir_decimate-7 `CQ15` on AArch64 runs its NEON progression.** No kernel and level runs the scalar in place of its branch: the progression ties the scalar on `cortex-a72` and gains on `cortex-a76`.
- **K-fir_decimate-8 The exact lanes take at most 240 taps.** Their stack copy of the first windows then stays below 2 KiB, which glibc zeroes without `rep stosb` (charged per byte by the AMD core models); longer filters take the other forms, the same exact sums.

## Forms tried

- `CQ15` scalar with 64-bit words: an exact mixed integer / `f64` split; LLVM spilled it and SLP-vectorised it into NEON, slower.
- `CQ15` scalar through the generic groups with the dot products of a gathered chunk of taps (as in K-resample-6), CI run 50021949250: slower at every vectorised level.
