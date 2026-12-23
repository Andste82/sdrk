# resample

`resample` (`C32`, `CQ15`) and `resample_real` (`f32`, `Q15`). `fir_interpolate` is this kernel with `down = 1`; what holds for both stands here.

## Contract

- `ResampleState<T, Taps, Hist>` (`ResampleRealState` for real signals) holds the taps designed at the upsampled rate (the caller includes the gain `L`), `up = L`, `down = M` and a history of `ceil(N / L)` input samples. The definition is `scipy.signal.upfirdn(h, x, L, M)` restricted to the outputs that depend only on received input, evaluated as a polyphase filter: `y[j] = sum_{p + i L < N} h[p + i L] x[b - i]` with `t = j M`, `p = t mod L`, `b = t div L`.
- The scalar runs the engine of `fir` (K-fir-4): polyphase, `f32` ascending, no FMA. `CQ15` and `Q15`: `Acc64` per component over the polyphase branch; their taps cannot hold a gain `L` above 1, which the caller restores after the kernel.

## Decisions

- **K-resample-1 The state keeps the output phase, not the output counter.** It stores `q = j M - L c` (an `i64`, `phase()`): `j M` grows without bound and would overflow in a long stream, `q` is bounded by `M` and `L`, and an output is ready exactly while `q < 0`.
- **K-resample-2 Pending outputs first.** `resample` consumes an input sample only while no output is pending (`q >= 0`) and produces pending outputs first, also for an empty input: the newest sample is the one the next output refers to, so a history of `ceil(N / L)` samples suffices and the output does not depend on the block or buffer sizes.
- **K-resample-3 The SIMD paths run every branch as a contiguous filter.** The outputs of one phase have windows `M` samples apart, so each branch is a contiguous filter with the taps `h[p + L i]` in the forms of K-fir-3 (the transposed form for `M = 1`, the chunk form otherwise), computed into a scratch window and spread over the output with stride `L` by `step_by`, without a dependency chain. The real kernels run the same code with a const number of components per sample, a vector holding twice as many samples. At AVX-512 the real chunk form runs on 8-lane vectors, which was faster than 16 lanes; the transposed form and the `C32` chunk form keep 16. `CQ15` runs the progressions of K-fir-5 when the prepared taps of all branches fit 384 samples, `Q15` when they fit 768; other filters run the scalar, with the same result.
- **K-resample-4 Strided scalar groups take the taps in blocks of four.** The groups of strided windows (`resample`, `fir_decimate` with `M > 1`) take four taps per block, the samples of a block loads with immediate offsets from one address per window.
- **K-resample-5 The integer types take the blocks of four too.** One form for every sample type: for `Q15` and `CQ15` the proxy rose a little on `cortex-a72` against clear gains on `cortex-a76`, at `avx2` and at `simd128`; the maintainer took the trade (R031).
- **K-resample-6 `Q15` branches as dot products of gathered taps.** The `Q15` groups other than taps and windows both one apart gather the taps of a chunk of 32 once in reverse order, and each output is the dot product of the chunk with its consecutive samples, an exact `i64` sum with the bits unchanged. The form is chosen by a property of the sample type (`FbMac::BRANCH_DOTS`, `Q15` alone, R037): `CQ15` with the same form lost at most levels. The trade at `sse2`, `sse4.2` and `avx2-runtime` was the maintainer's (R031).
- **K-resample-7 The factors are bounded as in `fir_decimate`.** `ResampleState::new` (and so `fir_interpolate`) rejects an `up` or `down` of 0 or above `i32::MAX` with `InvalidParameter` (K-fir_decimate-2).

## Forms tried

- `CQ15` through the gathered taps of K-resample-6, CI run 50021949250: slower at `avx2`, `avx512`, `neon` and `simd128`.
- `resample_real` `f32` scalar with a chain-free window read: helped `Q15`, slowed `f32` at `sse2`.
