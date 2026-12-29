# fir_interpolate

`fir_interpolate` (`C32`, `CQ15`) and `fir_interpolate_real` (`f32`, `Q15`): `resample` with `down = 1` (see `resample.md`).

## Contract

- `FirInterpState<T, Taps, Hist, Work>` (`FirInterpRealState` for real signals) holds the taps designed at the output rate (the caller includes the gain `L`), the factor `L`, a history of `ceil(N / L)` input samples and the work storage of `work_len::<T>(N, L)` elements (K-resample-8; length 0 for `C32` and `f32`); the definition is `scipy.signal.upfirdn(h, x, L, 1)` restricted to the outputs that depend on received input, so every input sample yields exactly `L` outputs.
- `Q15` and `CQ15`: every output keeps its own exact `i64` sum and is rounded once with `sat16(round_shift(sum, 15))`.

## Decisions

- **K-fir_interpolate-1 Short branches in the short-branch form.** `C32` filters with `L >= 4` and at most 16 taps per branch (`SHORT_MIN_FACTOR`, `SHORT_MAX_BRANCH`, the pulse shapers of `psk_mod` and `qam_mod`) take the short-branch form instead of the progressions: the `L` outputs of an input sample together, since the tap row `taps[r L .. r L + L]` is contiguous and multiplies the sample `r` back for all of them, so there are no strided tap reads and no horizontal sums. The scalar adds each output's products in the engine's order (bit-exact). The SIMD paths put the real and imaginary parts in vectors of their own, one lane per output (the widest of 16, 8 and 4 lanes that divides `L` into at most 4 vectors), keep two sums per output (the first half of the tap rows and the rest) for the accuracy, fuse where the level has FMA and add the last partial row through a lane mask; pending outputs run the same code, so the bits do not depend on the split into calls. A factor whose outputs need more than 4 vectors runs the progressions.
- **K-fir_interpolate-2 The short scalar takes one column pass per step.** One pass of `SHORT_LANES` outputs per step instead of two columns: the 32 sums of two columns spilled on AArch64. The bits are unchanged.
- **K-fir_interpolate-3 Interleaved short branches at the levels with FMA.** At `avx2`, `avx2-runtime`, `avx512` and `neon` a factor of whole vectors keeps the parts of its outputs interleaved: the taps prepared once per kernel call as duplicated pairs in a zeroed stack buffer, the complex sample broadcast as a pair, the vector of sums stored as it is; every lane takes the products and sums of K-fir_interpolate-1 in the same order, so the bits are the same. The buffer holds 176 floats (`SHORT_DUP`, `2 ceil(N / L) L` floats per filter; the pulse shapers at 8 samples per symbol, 81 taps, need 176), so that the frame of its variant stays within the 4 KiB of R061 (K-fir_interpolate-4). A filter that needs more, and `sse2`, `sse4.2` and `simd128`, keep the parts apart on the taps in place: there the interleaved form was slower (Forms tried), at the levels with FMA it is faster, the pulse shapers alike.
- **K-fir_interpolate-4 One frame per variant of the short branches.** Each variant of the short-branch form (the vectors, the columns, the samples per pass, FMA) is a function of its own, not inlined (`short_lv`, `short_dup`, `short_pass`, `short_run`, each entering the target features of its level), and everything within a variant stays inline, so that one frame holds one variant and stays within the 4 KiB of R061. The code of the loops is the same, but the register allocation of a variant in a function of its own differs: faster at `avx2`, `neon` and `simd128`, slower at `sse4.2` and `avx512`, a trade the maintainer accepted. The bits are unchanged.

## Forms tried

- Short branches, SIMD, at `sse2`, `sse4.2` and `simd128`: the interleaved form of K-fir_interpolate-3; slower at these levels without FMA.
- Short branches, SIMD: two samples per pass with checked loads; chains of multiply-add latency.
- Short branches, SIMD: one sum per output over all rows; less accurate (R025).
- Short branches, SIMD: the duplicated taps in a buffer for every filter of the form (2048 floats, prepared per inner call); beyond R061 and slower than the buffer of 176 floats prepared once per kernel call.
- Short branches, scalar: the sums of a column pass laid out as the outputs, so that SLP builds whole vectors; the same code at `neon`.
- `fir_interpolate_real` `Q15` and `fir_interpolate` `CQ15` scalar: each output the dot product of the contiguous branch taps with its window read backwards, CI run 50021949250; faster at `neon`, slower at every x86 level and `simd128`.
