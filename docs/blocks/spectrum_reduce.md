# `spectrum_reduce`

## Contract

- Output bin `i` of `m` is the largest finite input bin of `floor(i n / m)` to `ceil((i + 1) n / m)` exclusive, `n` the `fft_size`, the bounds in integers. Every input bin lies in some range; where `m` does not divide `n` neighbouring ranges share a bin. A range without a finite value gives NaN.
- One frame in, one frame out, the `FrameMeta` of the input passed on. Timing: ratio 1 frame per frame, `Variable`, delay 0. No storage.

## Decisions

- **B-spectrum_reduce-1 The maximum, not the mean.** A display column shows the strongest bin it covers, so a narrow carrier stays visible at any position and any reduction; a mean of dB values would lower it by the width of the range.
- **B-spectrum_reduce-2 `bins` has no default.** It is the width of the display the flow draws on; the configuration default of the crate holds the typical 1000.
- **B-spectrum_reduce-3 The bounds by steps, the maximum without a branch.** `floor(i n / m)` and the rest of the division are carried from one output bin to the next (`n = q m + r`: add `q` and `r`, carry one where the rest reaches `m`), so no output bin divides. The maximum runs from -inf over the values with every value that is not finite made -inf, by `v > acc` in input order, and -inf at the end means no value (NaN): the same bits as the definition, the first of equal values kept. A maximum over several lanes would be faster but can keep the other one of -0 and 0.

## Forms tried

- Both bounds by a division in `u64` per output bin and the maximum folded from NaN with a branch per value (CI run 52814196517, simulated cycles per input bin, reference / counter model): `avx2` 33.16 / 16.79 on `znver3` / `alderlake`, `avx2-runtime` 25.68 / 14.17, `avx512` 31.23 / 16.79 on `znver4` / `sapphirerapids`, `sse2` and `sse4.2` 55.17 / 49.68 on `skylake` / `znver2`, `neon` 83.31 / 30.56 on `cortex-a72` / `cortex-a76`, `simd128` 33.51 / 20.90 on `znver3` / `alderlake`: the divisions dominated.
