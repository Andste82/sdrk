# `scale`

## Contract

- `C32`: `x * gain` per component in `f32`, no FMA; a tolerance kernel, as the `f64` reference can differ in the last bit; the SIMD paths give the bits of the scalar.
- `CQ15`: `q15_mul(x, gain)` per component, bit-exact. The scalar computes it in `i32`, where only `-32768 * -32768` needs the saturation.

## Decisions

- **K-scale-1 `CQ15` with the rounding high multiplication.** Every level uses the instruction that is `q15_mul` itself (`pmulhrsw`, `sqrdmulh`, `i16x8.q15mulr_sat_s`); `pmulhrsw` wraps `-1 * -1`, so on x86 a gain of -32768 takes the saturating negation `psubsw`. SSE2 computes the result of `pmulhrsw` in six SSE2 instructions with the same bits.
- **K-scale-2 The SIMD `C32` in generic code.** One multiplication per component in blocks of vectors (K-scale-4), so that the build with run-time detection runs it at the level of the CPU.
- **K-scale-3 The scalar `C32` in four runs of 32 lanes** (K-add-6): in blocks of 16 consecutive samples LLVM gathered and scattered the samples at `avx512` (Forms tried).
- **K-scale-4 The blocks of the SIMD `C32`.** On x86 in the form of the scalar's `block::map` (K-scale-3): blocks of 128 samples (at AVX-512 256), 32 vectors (at SSE 64), in pairs of vectors below 512 bits and one vector after the other at AVX-512 (K-add-7), then one plain loop over the samples after the last block. With the tail as whole vectors and an overlapping last vector, or out of line, LLVM spent more instructions or a stack frame on every call than on the scalar's plain loop. The entry and the dispatched function are inlined, and with the level fixed at compile time on x86 the kernel runs without `vectorize` (`dispatch_static!`, K-add-7). NEON runs the blocks of 32 vectors of `zip_neon` without paired loads (K-add-8); SIMD128 blocks of 16 vectors in the loop of `groups2`, whose offsets fold into the loads and stores (K-add-5); elsewhere blocks of eight vectors. At `avx2` the SIMD stays slightly behind the scalar on `znver3` with the same loops, accepted: inlined into its caller it keeps the length error in registers up to the end, one register more (`push rbx`) per call, and the form of the tail, the order of the inlining and an error path out of line did not change it.

## Forms tried

- The SIMD `C32` in blocks of eight vectors at every level, in blocks of 32 vectors at SSE, the entry with `inline` only, the tail as whole vectors with an overlapping last vector, or out of line: slower than the scalar at `sse2`, `sse4.2`, `avx2`, `neon` or `simd128`.
- The scalar `CQ15` on both halves of a 32-bit word, at `avx512`: slower on `sapphirerapids`; a form of one instruction set in the scalar (R034).
- The scalar `C32` in blocks of 16 consecutive samples: gathers and scatters at `avx512`, `scale_scalar` 1.65 / 0.26 cycles per sample on `sapphirerapids` / `znver4` against 0.13 / 0.13 in four runs (CI run 52018243279).
- The SIMD `C32` at `avx2` with another form of the tail, another order of the inlining, or the error path out of line, against the 0.2 % behind the scalar on `znver3` (0.2553 against 0.2548 cycles per sample, two cycles per call, CI run 52111537318): no change.
