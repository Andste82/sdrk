# `mag_sq`

## Contract

- `C32`: a tolerance kernel; `re * re + im * im` without FMA; every SIMD level gives the bits of the scalar.
- `CQ15`: bit-exact; `sat16(round_shift(re^2 + im^2, 15))`; full scale saturates to 32767.

## Decisions

| # | Decision |
| --- | --- |
| K-mag_sq-1 | **No multiply-add in `C32`, also not in the relaxed WASM build**: the vector code squares and adds adjacent lanes; a fused multiply-add would change the bits for no gain. |
| K-mag_sq-2 | **The scalar `CQ15` sums the squares in 32-bit lanes** (unsigned, below `2^32` with the rounding term) instead of `i64`, so that the loop vectorises; the same bits. |
| K-mag_sq-3 | **`C32` at `avx2` has a level path**: the inputs unzipped by `vshufps` 0x88 and 0xDD before the squares, the square of the real parts between the two shuffles, the halves put in order by one `vpermpd`. The generic `vhaddps` puts two shuffle micro-ops and the `vpermpd` on one port of the `alderlake` model; unzipped after the products, LLVM folds the shuffles back into `vhaddps`. More instructions for fewer cycles. |
| K-mag_sq-4 | **`C32` at `avx512` takes the AVX2 form in 256-bit registers**: the generic 512-bit loads and two `vpermt2ps` cost more than the scalar on `znver4`; the maintainer accepted the cost of the form on `sapphirerapids`, where it still beats the scalar. |
| K-mag_sq-5 | **The level paths of `mag_sq`** (`core::arch`): `C32` adds the squares with `faddp` and stores with `stp` on NEON and runs blocks of written-out steps on a separate loop counter on wasm32 (the offsets fold into the loads and stores); `CQ15` takes the multiply-add of adjacent 16-bit pairs (`pmaddwd`, `vpdpwssd`, `i32x4.dot_i16x8_s`) on x86 and wasm32, as the sum of squares of `mag` `CQ15` does, and `ld4`, `sqdmull`/`sqdmlal`, `sqrshrn #16`, `st2` on NEON. |
| K-mag_sq-6 | **The scalar `C32` in four runs of 32 lanes** (K-add-6): in blocks of 16 consecutive samples LLVM gathered the samples and scattered the results at `avx512` (`mag_sq_scalar` 1.14 cycles per sample on `sapphirerapids`, now 0.25, CI run 52018243279, #400). On `znver4`, whose model costs a gather as one load, 0.25 -> 0.35: the runs are deinterleaved by two `vpermps` per eight samples. At `simd128` 0.57 / 0.55 -> 0.61 / 0.55 on `znver3` / `alderlake`; at `sse2` 2.13 / 1.46 -> 0.50 / 0.57 on `skylake` / `znver2`, at `avx2` 0.29 / 0.33 -> 0.26 / 0.32 on `znver3` / `alderlake`. |

## Forms tried

- `C32` at `avx512`: the 512-bit `vshufps` within the 128-bit lanes and one `vpermpd` across them; the 256-bit `vpermt2ps` of two sources. Neither beats the scalar on `znver4` (R013).
- Scalar `C32` in blocks of 16 consecutive samples (until #400): gathers and scatters at `avx512` (K-mag_sq-6).
- Scalar `CQ15` in runs of 32 lanes: the vector code got slower at `simd128`, `sse2` and `sse4.2` (CI run 48045952038).
