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
| K-mag_sq-4 | **`C32` at `avx512` mixes the 512-bit and the AVX2 form**: each step of 32 samples takes the first 16 in 512-bit registers, unzipped by two `vpermt2ps` / `vpermi2ps` whose second source is a load folded into the permutation, and the other 16 in the AVX2 form of 256-bit registers (K-mag_sq-3), so that the two forms share the ports of both core models: the 512-bit form alone costs more than the scalar on `znver4`, the 256-bit form alone more than the scalar on `sapphirerapids`. The second vector of a 512-bit pair comes once from the input and once from a view of it that the compiler cannot relate to it (`black_box`, as `am_c32_sse`): from one load both permutations take it from a register, and `znver4` charges a 512-bit load that is not folded to its floating-point pipes. |
| K-mag_sq-5 | **The level paths of `mag_sq`** (`core::arch`): `C32` adds the squares with `faddp` and stores with `stp` on NEON and runs blocks of written-out steps on a separate loop counter on wasm32 (the offsets fold into the loads and stores); `CQ15` takes the multiply-add of adjacent 16-bit pairs (`pmaddwd`, `vpdpwssd`, `i32x4.dot_i16x8_s`) on x86 and wasm32, as the sum of squares of `mag` `CQ15` does, and `ld4`, `sqdmull`/`sqdmlal`, `sqrshrn #16`, `st2` on NEON. |
| K-mag_sq-6 | **The scalar `C32` in four runs of 32 lanes** (K-add-6): in blocks of 16 consecutive samples LLVM gathered the samples and scattered the results at `avx512`. At `avx512` the runs are deinterleaved by two `vpermps` per eight samples, which makes them slower than the blocks on `znver4`, whose model costs a gather as one load, and a little slower at `simd128` on `znver3`; accepted, as they gain on `sapphirerapids` and at `sse2` and `avx2` (Forms tried). |
| K-mag_sq-7 | **The generic `C32` loop on x86 in the form of the scalar**: blocks of 128 samples as in the scalar's `block::map` (K-mag_sq-6), each as two loops of 64 samples that LLVM writes out each (a single loop of 32 vectors it keeps as a loop of two vectors per step), then one plain loop over the samples after the last block. At SSE2 and SSE4.2 both loops are bound by the two shuffles per vector on `skylake`; in blocks of 16 vectors the step of the loop cost `znver2` more, and the splits of the rest into blocks, vectors and a tail added instructions to every call. The entry and the dispatched function are inlined on x86, and with the level fixed at compile time the kernel runs without `vectorize` (`dispatch_static!`, K-add-7); on AArch64 inlined they came out slower. |

## Forms tried

- `C32` at `avx512`: the 512-bit `vshufps` within the 128-bit lanes and one `vpermpd` across them; the 256-bit `vpermt2ps` of two sources. Neither beats the scalar on `znver4` (R013).
- `C32` at `avx512` in steps of one 512-bit and one or three 256-bit vectors: slower on `znver4` than the step of one and two.
- The generic `C32` loop on x86 in blocks of 16 vectors, or in one loop of 32 vectors, or with the rest split into blocks, vectors and a scalar tail inline or out of line: slower than the scalar at `sse2` and `sse4.2`.
- Scalar `C32` in blocks of 16 consecutive samples: gathers and scatters at `avx512` (K-mag_sq-6). `mag_sq_scalar`, cycles per sample, blocks -> four runs (CI run 52018243279): `avx512` 1.14 -> 0.25 on `sapphirerapids` but 0.25 -> 0.35 on `znver4`, `sse2` 2.13 / 1.46 -> 0.50 / 0.57 on `skylake` / `znver2`, `avx2` 0.29 / 0.33 -> 0.26 / 0.32 and `simd128` 0.57 / 0.55 -> 0.61 / 0.55 on `znver3` / `alderlake`.
- Scalar `CQ15` in runs of 32 lanes: the vector code got slower at `simd128`, `sse2` and `sse4.2` (CI run 48045952038).
