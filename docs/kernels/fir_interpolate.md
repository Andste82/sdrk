# fir_interpolate

`fir_interpolate` (`C32`, `CQ15`) and `fir_interpolate_real` (`f32`, `Q15`): `resample` with `down = 1` (see `resample.md`).

## Contract

- `FirInterpState<T, Taps, Hist>` (`FirInterpRealState` for real signals) holds the taps designed at the output rate (the caller includes the gain `L`), the factor `L` and a history of `ceil(N / L)` input samples; the definition is `scipy.signal.upfirdn(h, x, L, 1)` restricted to the outputs that depend on received input, so every input sample yields exactly `L` outputs.
- `Q15` and `CQ15`: every output keeps its own exact `i64` sum and is rounded once with `sat16(round_shift(sum, 15))`.

## Decisions

- **K-fir_interpolate-1 The real SIMD kernels run the complex polyphase code.** `fir_interpolate_real` runs the code of `fir_interpolate` with one component per sample (K-resample-3); at AVX-512 the real chunk form runs on 8-lane vectors, which simulated faster than 16 lanes.
- **K-fir_interpolate-2 Short branches in the short-branch form.** `C32` filters with `L >= 4` and at most 16 taps per branch (`SHORT_MIN_FACTOR`, `SHORT_MAX_BRANCH`, the pulse shapers of `psk_mod` and `qam_mod`) take the short-branch form instead of the progressions: the `L` outputs of an input sample together, since the tap row `taps[r L .. r L + L]` is contiguous and multiplies the sample `r` back for all of them, so there are no strided tap reads and no horizontal sums. The scalar adds each output's products in the engine's order (bit-exact). The SIMD paths put the real and imaginary parts in vectors of their own, one lane per output (the widest of 16, 8 and 4 lanes that divides `L` into at most 4 vectors), keep two sums per output (the first half of the tap rows and the rest) for the accuracy, fuse where the level has FMA and add the last partial row through a lane mask; pending outputs run the same code, so the bits do not depend on the split into calls. A factor whose outputs need more than 4 vectors runs the progressions.
- **K-fir_interpolate-3 The short scalar takes one column pass per step.** One pass of `SHORT_LANES` outputs per step instead of two columns: the 32 sums of two columns spilled on AArch64. The bits are unchanged.

## Forms tried

- Short branches, SIMD: the taps prepared once per call as duplicated pairs in a stack buffer, the complex sample broadcast as a pair; the zeroing of the buffer compiles to `rep stosb`. Also two samples per pass with checked loads (multiply-add latency chains), and one sum per output over all rows (less accurate, R025).
- Short branches, scalar: the sums of a column pass laid out as the outputs, so that SLP builds whole vectors; the same code at `neon`.
- `fir_interpolate_real` `Q15` and `fir_interpolate` `CQ15` scalar: each output the dot product of the contiguous branch taps with its window read backwards, CI run 50021949250; faster at `neon`, slower at every x86 level and `simd128`.
