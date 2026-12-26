# `scale`

## Contract

- `C32`: `x * gain` per component in `f32`, no FMA; a tolerance kernel, as the `f64` reference can differ in the last bit; the SIMD paths give the bits of the scalar.
- `CQ15`: `q15_mul(x, gain)` per component, bit-exact. The scalar computes it in `i32`, where only `-32768 * -32768` needs the saturation.

## Decisions

- **K-scale-1 `CQ15` with the rounding high multiplication.** Every level uses the instruction that is `q15_mul` itself (`pmulhrsw`, `sqrdmulh`, `i16x8.q15mulr_sat_s`); `pmulhrsw` wraps `-1 * -1`, so on x86 a gain of -32768 takes the saturating negation `psubsw`. SSE2 computes the result of `pmulhrsw` in six SSE2 instructions with the same bits.
- **K-scale-2 The SIMD `C32` in generic code.** One multiplication per component in blocks of eight vectors, so that the build with run-time detection runs it at the level of the CPU.
- **K-scale-3 The scalar `C32` in four runs of 32 lanes** (K-add-6): in blocks of 16 consecutive samples LLVM gathered and scattered the samples at `avx512`, `scale_scalar` 1.65 / 0.26 cycles per sample on `sapphirerapids` / `znver4`, now 0.13 / 0.13 (CI run 52018243279, #400).

## Forms tried

- The scalar `CQ15` on both halves of a 32-bit word, at `avx512`: slower on `sapphirerapids`; a form of one instruction set in the scalar (R034).
