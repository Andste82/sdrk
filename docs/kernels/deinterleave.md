# `deinterleave`

The contract, the whole-call form, the ties and the scalar copies are those of `interleave` (`interleave.md`).

## Decisions

- **K-deinterleave-1 The SIMD `deinterleave` paths.** One shuffle form per level with the fewest shuffles on the bound port. At SSE2 the `CQ15` real parts come from `pmaddwd` against `(1, 0)` (exact) and the imaginary parts from a shift, as `pmaddwd` runs on the multiplier pipes where the unpacks loaded the one shift pipe of `znver2`; SIMD128 `CQ15` narrows the 32-bit lanes of the samples, where Cranelift lowered each unzip to two `pshufb` and a `por`.

## Forms tried

- `CQ15` at `sse4.2` with the blend form (`pblendw`): slower on `skylake`.
- `C32` at `neon`: `ldp` with `uzp1` / `uzp2` (three micro-operations on `cortex-a72`), `ld2` with `st1` of two registers, steps of eight samples.
- Scalar `CQ15` with both outputs as one 32-bit read per sample on x86 below AVX2: removed for one portable form (R029); at AVX2 slower. Scalar `CQ15` in groups of eight samples: LLVM scalarised the groups.
- Scalar `C32` in runs of 32 lanes: faster on the proxy, but no vector loop at `neon`.
- Scalar `C32` in two runs of 16 pairs: faster on the proxy, but no vector code at `neon` and `simd128` (the lane loop is unrolled before the loop vectorizer, as in `interleave`).
