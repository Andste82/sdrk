# fir_interpolate

`fir_interpolate` (`C32`, `CQ15`) and `fir_interpolate_real` (`f32`, `Q15`): `resample` with `down = 1` (see `resample.md`).

## Contract

- `FirInterpState<T, Taps, Hist>` (`FirInterpRealState` for real signals) holds the taps designed at the output rate (the caller includes the gain `L`), the factor `L` and a history of `ceil(N / L)` input samples; the definition is `scipy.signal.upfirdn(h, x, L, 1)` restricted to the outputs that depend on received input, so every input sample yields exactly `L` outputs.
- `Q15` and `CQ15`: every output keeps its own exact `i64` sum and is rounded once with `sat16(round_shift(sum, 15))`.

## Decisions

- **K-fir_interpolate-1 Short branches in the short-branch form.** `C32` filters with `L >= 4` and at most 16 taps per branch (`SHORT_MIN_FACTOR`, `SHORT_MAX_BRANCH`, the pulse shapers of `psk_mod` and `qam_mod`) take the short-branch form instead of the progressions: the `L` outputs of an input sample together, since the tap row `taps[r L .. r L + L]` is contiguous and multiplies the sample `r` back for all of them, so there are no strided tap reads and no horizontal sums. The scalar adds each output's products in the engine's order (bit-exact). The SIMD paths put the real and imaginary parts in vectors of their own, one lane per output (the widest of 16, 8 and 4 lanes that divides `L` into at most 4 vectors), keep two sums per output (the first half of the tap rows and the rest) for the accuracy, fuse where the level has FMA and add the last partial row through a lane mask; pending outputs run the same code, so the bits do not depend on the split into calls. A factor whose outputs need more than 4 vectors runs the progressions.
- **K-fir_interpolate-3 Interleaved short branches at the levels with FMA.** At `avx2`, `avx2-runtime`, `avx512` and `neon` a factor of whole vectors keeps the parts of its outputs interleaved: the taps prepared once per call as duplicated pairs in a zeroed stack buffer of 8 KiB, the complex sample broadcast as a pair, the vector of sums stored as it is; every lane takes the products and sums of K-fir_interpolate-1 in the same order, so the bits are the same. `sse2`, `sse4.2` and `simd128` keep the parts apart on the taps in place. CI run 52388395664, `fir_interpolate_short`, cycles per sample, reference / counter model: `avx2` 4.72 / 5.19 -> 3.94 / 3.85, `avx2-runtime` 4.72 / 5.20 -> 3.93 / 3.85, `avx512` 3.63 / 2.68 -> 3.17 / 2.52, `neon` 11.77 / 10.87 -> 10.74 / 10.52; the pulse shapers alike (`pulse_shape_block`, `psk_mod_block`, `qam_mod_block`, `qam_frame_encode_block` 2.6 to 24.7 % faster). The interleaved form at the levels without FMA was slower: `sse2` 7.44 / 9.00 -> 7.75 / 9.46, `sse4.2` 7.20 / 8.86 -> 7.72 / 9.87, `simd128` 7.84 / 7.81 -> 8.15 / 8.06 (Forms tried).
- **K-fir_interpolate-2 The short scalar takes one column pass per step.** One pass of `SHORT_LANES` outputs per step instead of two columns: the 32 sums of two columns spilled on AArch64. The bits are unchanged.

## Forms tried

- Short branches, SIMD, at `sse2`, `sse4.2` and `simd128`: the interleaved form of K-fir_interpolate-3, CI run 52388395664, 4 to 11 % slower at `sse2` and `sse4.2` and 3 to 4 % at `simd128` (the figures in K-fir_interpolate-3; `psk_mod_block` at `sse4.2` 8.57 / 10.62 -> 9.52 / 12.09). Until #424 this form was rejected at every level for the zeroing of its buffer, which compiled to `rep stosb`; the measurement no longer runs it (#397). Also two samples per pass with checked loads (multiply-add latency chains), and one sum per output over all rows (less accurate, R025).
- Short branches, scalar: the sums of a column pass laid out as the outputs, so that SLP builds whole vectors; the same code at `neon`.
- `fir_interpolate_real` `Q15` and `fir_interpolate` `CQ15` scalar: each output the dot product of the contiguous branch taps with its window read backwards, CI run 50021949250; faster at `neon`, slower at every x86 level and `simd128`.
