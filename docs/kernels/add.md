# `add`

`add` (`C32`, `CQ15`) and `add_real` (`f32`, `Q15`), element-wise sums of two streams of equal length.

## Contract

- `C32`, `f32`: `a + b` per component in `f32`; `CQ15`, `Q15`: `sat16(a + b)` per component in `i32`. Bit-exact; the `Reference` computes in `f32` in the written order (K-mul-1).

## Decisions

- **K-add-1 One float operation per component.** No fused operation, so NaN, infinities, `-0` and denormals give the bits of the scalar; the `Q15` sums use the saturating add of the level.
- **K-add-2 The dispatched function does the whole call.** Whole vectors and one overlapping last vector, inlined down to the level path, so that a call costs no frame of its own against the scalar's inlined loop (R013); `add_real` `Q15` has a dispatched function of its own, so that each `Q15` sum has one caller and is inlined. Not inlined on wasm32 (Forms tried).
- **K-add-3 The `Q15` sums on x86 in groups of 32 vectors.** One vector after the other is bound by the dispatch of the micro-operations on `alderlake`.
- **K-add-4 NEON pairs its loads and stores.** `ldp` and `st1` of several registers are cheaper on `cortex-a76` than single `ldr` / `str`; the odd vectors of the second `Q15` input stay single `ldr`, as an `ldp` is three micro-operations on `cortex-a72`.
- **K-add-5 SIMD128 folds the offsets.** The loops are written so that the offset of each vector goes into the `offset` field of the loads and stores, which Cranelift folds into the address; a zip of chunk iterators adds one index to every address.
- **K-add-6 The scalar `f32` and `C32` element-wise kernels in four runs of 32 lanes.** `add` `C32` and `add_real` `f32`, and with them `mul_real` `f32`, `scale` `C32` and `mag_sq` `C32`, take `block::zip` and `block::map` in four runs of 32 samples, which LLVM's loop vectorizer takes contiguously at every level; the samples after the last whole block take one plain loop. In blocks of 16 consecutive samples LLVM vectorised the loop over the blocks at `avx512` with a gather of every input and a scatter per member of a block (`vgatherqps`, `vscatterqps`), which `sapphirerapids` costs as it is and `znver4` as a plain load and store: `add_real_scalar` 1.14 / 0.26 cycles per sample on `sapphirerapids` / `znver4` before, 0.13 / 0.19 after (CI run 52018243279, #400). Four runs rather than 16, 8 or 2: on the hot loop of the vector code (the patched `llvm-mca`) sixteen and eight runs lost the paired loads of `neon` on `cortex-a76` (`add` `C32` 1.69 and 1.66 against 1.50 cycles per sample before), two runs of 64 lanes were slower than four for `mag_sq` at `sse2` and `avx512`, four were at least as fast as before at `sse2`, `avx2`, `avx512` and `neon`. The proxy `scalar-a72` loses its paired loads and the immediate offsets in runs (`add_real_scalar` 1.38 / 2.14 -> 2.06 / 3.04 cycles per sample on `cortex-a72` / `cortex-a76`), reported (R030, R031). Where these scalars are now faster than their SIMD path, a `cycle_waiver` names #403.

## Forms tried

- Scalar `C32` in four runs of 16 lanes: slower on the proxy, the overhead of a step on 4 instead of 16 samples.
- Scalar `f32` and `C32` in blocks of 16 consecutive samples (until #400): gathers and scatters at `avx512` (K-add-6).
- The entries and dispatched functions inlined on wasm32 (CI run 47623602587): slower on `znver3`.
- `Q15` at `neon` without the blocks of 512 values: pairs of `ldp` with `st1`, `ldur` with negative offsets, `st1` of four registers with post-index, `ldp` and `stp` only (CI run 49105457703); slower than the scalar on `cortex-a72`.
