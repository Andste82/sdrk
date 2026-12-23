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

## Forms tried

- Scalar `C32` in four runs of 16 lanes: slower on the proxy, the overhead of a step on 4 instead of 16 samples.
- The entries and dispatched functions inlined on wasm32 (CI run 47623602587): slower on `znver3`.
- `Q15` at `neon` without the blocks of 512 values: pairs of `ldp` with `st1`, `ldur` with negative offsets, `st1` of four registers with post-index, `ldp` and `stp` only (CI run 49105457703); slower than the scalar on `cortex-a72`.
