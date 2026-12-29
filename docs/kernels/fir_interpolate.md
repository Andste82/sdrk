# fir_interpolate

`fir_interpolate` (`C32`, `CQ15`) and `fir_interpolate_real` (`f32`, `Q15`): `resample` with `down = 1` (see `resample.md`).

## Contract

- `FirInterpState<T, Taps, Hist>` (`FirInterpRealState` for real signals) holds the taps designed at the output rate (the caller includes the gain `L`), the factor `L` and a history of `ceil(N / L)` input samples; the definition is `scipy.signal.upfirdn(h, x, L, 1)` restricted to the outputs that depend on received input, so every input sample yields exactly `L` outputs.
- `Q15` and `CQ15`: every output keeps its own exact `i64` sum and is rounded once with `sat16(round_shift(sum, 15))`.

## Decisions

- **K-fir_interpolate-1 Short branches in the short-branch form.** `C32` filters with `L >= 4` and at most 16 taps per branch (`SHORT_MIN_FACTOR`, `SHORT_MAX_BRANCH`, the pulse shapers of `psk_mod` and `qam_mod`) take the short-branch form instead of the progressions: the `L` outputs of an input sample together, since the tap row `taps[r L .. r L + L]` is contiguous and multiplies the sample `r` back for all of them, so there are no strided tap reads and no horizontal sums. The scalar adds each output's products in the engine's order (bit-exact). The SIMD paths put the real and imaginary parts in vectors of their own, one lane per output (the widest of 16, 8 and 4 lanes that divides `L` into at most 4 vectors), keep two sums per output (the first half of the tap rows and the rest) for the accuracy, fuse where the level has FMA and add the last partial row through a lane mask; pending outputs run the same code, so the bits do not depend on the split into calls. A factor whose outputs need more than 4 vectors runs the progressions.
- **K-fir_interpolate-2 The short scalar takes one column pass per step.** One pass of `SHORT_LANES` outputs per step instead of two columns: the 32 sums of two columns spilled on AArch64. The bits are unchanged.
- **K-fir_interpolate-3 Interleaved short branches at the levels with FMA.** At `avx2`, `avx2-runtime`, `avx512` and `neon` a factor of whole vectors keeps the parts of its outputs interleaved: the taps prepared once per kernel call as duplicated pairs in a zeroed stack buffer, the complex sample broadcast as a pair, the vector of sums stored as it is; every lane takes the products and sums of K-fir_interpolate-1 in the same order, so the bits are the same. The buffer holds 176 floats (`SHORT_DUP`, `2 ceil(N / L) L` floats per filter; the pulse shapers at 8 samples per symbol, 81 taps, need 176), so that the frame of `short_call` stays within the 4 KiB of R061: 3936 bytes at `avx2`, 3584 at `avx512`, 2768 at `neon` (3328, 2912 and 2048 without the buffer). A filter that needs more, and `sse2`, `sse4.2` and `simd128`, keep the parts apart on the taps in place: there the interleaved form was slower (Forms tried), at the levels with FMA it is faster, the pulse shapers alike.

## Forms tried

- Short branches, SIMD, at `sse2`, `sse4.2` and `simd128`: the interleaved form of K-fir_interpolate-3; slower at these levels without FMA, `fir_interpolate_short` in cycles per sample, reference / counter model (parts apart -> interleaved): `sse2` 7.44 / 9.00 -> 7.75 / 9.46, `sse4.2` 7.20 / 8.86 -> 7.72 / 9.87, `simd128` 7.84 / 7.81 -> 8.15 / 8.06; `psk_mod_block` at `sse4.2` 8.57 / 10.62 -> 9.52 / 12.09 (CI run 52388395664).
- Short branches, SIMD, at the levels with FMA: the parts apart on the taps in place; slower than the interleaved form, `fir_interpolate_short` (parts apart -> interleaved) `avx2` 4.72 / 5.19 -> 3.78 / 3.87, `avx2-runtime` 4.72 / 5.20 -> 3.78 / 3.90, `avx512` 3.63 / 2.68 -> 3.10 / 2.46, `neon` 11.77 / 10.87 -> 10.35 / 10.13; interleaved, the pulse shapers are 4.9 to 22.4 % faster (`pulse_shape_block` at `avx2` 4.98 / 5.61 -> 4.09 / 4.35) (CI run 52427518613).
- Short branches, SIMD: two samples per pass with checked loads; chains of multiply-add latency.
- Short branches, SIMD: one sum per output over all rows; less accurate (R025).
- Short branches, SIMD: the duplicated taps in a buffer for every filter of the form (2048 floats, 8 KiB, prepared per inner call); beyond R061 and slower than the buffer of 176 floats prepared once per kernel call, `fir_interpolate_short` at `avx2` 3.94 / 3.85 against 3.78 / 3.87 (CI run 52388395664).
- Short branches, scalar: the sums of a column pass laid out as the outputs, so that SLP builds whole vectors; the same code at `neon`.
- `fir_interpolate_real` `Q15` and `fir_interpolate` `CQ15` scalar: each output the dot product of the contiguous branch taps with its window read backwards, CI run 50021949250; faster at `neon`, slower at every x86 level and `simd128`.
