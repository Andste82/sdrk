# `window`

## Contract

- Bit-exact. `C32`: f32 multiply per component (equal to the f64 product rounded once, as the product of two f32 values is exact in f64). `CQ15`: `q15_mul` per component. Every SIMD level gives the bits of the scalar.

## Decisions

| # | Decision |
| --- | --- |
| K-window-1 | **The edge cases of the window generators** (`hann`, `blackman_harris`, `kaiser`): `window_gain` returns `(0.0, 0.0)` for an empty window, `kaiser` rejects a negative or non-finite `beta` with `InvalidParameter`, a window of length 1 is `[1.0]` and one of length 0 is accepted, and every value is `f(n, D)` in f64 rounded once into the target type; the specification leaves them open, and these match `scipy.signal.get_window` for length 1. |
| K-window-2 | **The scalar `CQ15` computes `q15_mul` in 32-bit lanes** instead of `i64`, so that the loop vectorises; the same bits. |
| K-window-3 | **The SIMD forms**: one weight per sample duplicated for both parts by a shuffle and one multiply per component vector on every level but NEON, which splits the parts with `ld2`, multiplies both by the weights and interleaves with `st2`. `CQ15` `q15_mul` is `pmulhrsw` with a compare and an XOR (a masked move at `avx512`) for the one product out of range, `(-32768)^2`; `sse2` has no `pmulhrsw` and forms `2 h + (((l >> 14) + 1) >> 1)` from `pmulhw`, `pmullw`, `pavgw` and the saturating `paddsw`; NEON `sqrdmulh` and `simd128` `i16x8.q15mulr_sat_s` saturate themselves. |
