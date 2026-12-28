# `window`

## Contract

- Bit-exact. `C32`: f32 multiply per component (equal to the f64 product rounded once, as the product of two f32 values is exact in f64). `CQ15`: `q15_mul` per component. Every SIMD level gives the bits of the scalar.

## Decisions

| # | Decision |
| --- | --- |
| K-window-1 | **The edge cases of the window generators** (`hann`, `blackman_harris`, `kaiser`): `window_gain` returns `(0.0, 0.0)` for an empty window, `kaiser` rejects a negative or non-finite `beta` with `InvalidParameter`, a window of length 1 is `[1.0]` and one of length 0 is accepted, and every value is `f(n, D)` in f64 rounded once into the target type; the specification leaves them open, and these match `scipy.signal.get_window` for length 1. |
| K-window-2 | **The scalar `CQ15` computes `q15_mul` in 32-bit lanes** instead of `i64`, so that the loop vectorises; the same bits. |
| K-window-3 | **The SIMD forms**: one weight per sample duplicated for both parts by a shuffle and one multiply per component vector on every level but NEON, which splits the parts with `ld2`, multiplies both by the weights and interleaves with `st2`. `CQ15` `q15_mul` is `pmulhrsw` with a compare and an XOR (a masked move at `avx512`) for the one product out of range, `(-32768)^2`; `sse2` has no `pmulhrsw` and forms `2 h + (((l >> 14) + 1) >> 1)` from `pmulhw`, `pmullw`, `pavgw` and the saturating `paddsw`; NEON `sqrdmulh` and `simd128` `i16x8.q15mulr_sat_s` saturate themselves. |
| K-window-4 | **The scalar `C32` in blocks of 16 consecutive samples, each block and each sample after the last block ended by a compiler fence** (`block::zip_blocks`, `block::end_block`, no instruction): the fence keeps LLVM's loop vectorizer off the loops, which it took at `avx512` with a gather of every input and a scatter per member of a block (`window_scalar` 0.33 / 1.90 cycles per sample on `znver4` / `sapphirerapids`, #400), and the samples after the last block in one masked step with gathers and scatters. The SLP vectorizer forms the blocks at every level: per four samples one load of four weights, a `vpermps` (`vpermd`) that duplicates them for both parts, one multiply and one store. `window_scalar` at `avx512` in CI run 52341499119 0.325 / 1.898 -> 0.384 / 0.270 cycles per sample on `znver4` / `sapphirerapids` (#404): no gathers, but slower on `znver4`, where the 256-bit loads and stores of the SLP code bind its ports FP4 and FP5. The code of `sse2`, `sse4.2`, `avx2`, `neon`, `simd128` and the proxy keeps its hot loop. In runs of lanes the loop vectorizer multiplies the interleaved samples by the duplicated weights at `avx512` (`vpermd`, 512 bits: 0.26 / 0.13) but deinterleaves them at `avx2` and interleaves the products again (`vshufps`, `vpermpd`, `vunpcklps`, `vperm2f128`: 0.38 / 0.28 -> 0.53 / 0.75 on `znver3` / `alderlake`); the blocks stay, as the vectorised levels decide (R030), and the loss of `znver4` at `avx512`, beyond the 1 % of the acceptance of #404, waits for the maintainer's decision (named in PR #435). |

## Forms tried

- Scalar `C32` in runs of lanes (four runs of 32, sixteen runs of 16, eight runs of 32): at `avx512` 0.26 / 0.13 cycles per sample on `znver4` / `sapphirerapids` on the hot loop, at `avx2` 0.53 / 0.75 on `znver3` / `alderlake` against 0.38 / 0.28 (#400, #404).
- Scalar `C32` in blocks of four consecutive samples, and in runs whose lanes are two or four consecutive samples: slower at `avx2` and `avx512`; lanes of eight consecutive samples: gathers at `avx512` again (#400).
- Scalar `C32` in blocks of eight consecutive samples, each ended by the fence: at `avx512` the same loop as blocks of 16 (0.38 / 0.27), at `avx2` 0.39 / 0.31 against 0.38 / 0.28 (#404).
