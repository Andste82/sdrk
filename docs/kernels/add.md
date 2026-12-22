# `add`

`add` (`C32`, `CQ15`) and `add_real` (`f32`, `Q15`), element-wise sums of two streams of equal length.

## Contract

- `C32`, `f32`: `a + b` per component in `f32`; `CQ15`, `Q15`: `sat16(a + b)` per component in `i32`. Bit-exact; the `Reference` computes in `f32` in the written order (K-mul-1).

## Decisions

- **K-add-1 One float operation per component.** No fused operation, so NaN, infinities, `-0` and denormals give the bits of the scalar; the `Q15` sums use the saturating add of the token (`paddsw`, `sqadd`, `i16x8.add_sat_s`).
- **K-add-2 The dispatched function does the whole call.** Groups of eight vectors from one index, single vectors and one last vector that overlaps the one before it (it writes the same values again); calls shorter than one vector run the scalar's loop. The entries and the dispatched functions are `#[inline]`, so the call costs no frame of its own: the fixed cost per call decided against the scalar's inlined loop at `avx2`. `add_real` `Q15` has a dispatched function of its own, so that each of the two `Q15` sums has one caller and LLVM inlines it. On wasm32 they stay out of line; inlined there they were slower on `znver3`.
- **K-add-3 The `Q15` sums on x86 in groups of 32 vectors.** In pairs of vectors (two loads, two sums, two stores), the loop LLVM makes of the scalar: one vector after the other `alderlake` is bound by the dispatch of the five micro-operations of a vector and the loop.
- **K-add-4 NEON pairs its loads and stores.** Each pair of vectors is loaded with one `ldp` and stored with one `st1` of two registers (`vst1q_*_x2`), which the `cortex-a76` model rates cheaper than single `ldr` / `str`. The `Q15` sums run the whole blocks of 512 values first, each as two loops of 256 values that LLVM unrolls completely (`vqaddq_s16`, one `st1` of four registers per four vectors, the odd vectors of the second input from a pointer passed through `black_box`, so that they stay single `ldr`: an `ldp` is three micro-operations on `cortex-a72`); the rest in the groups above.
- **K-add-5 SIMD128 folds the offsets.** The groups of eight vectors run in the loop of `util::groups3` (a counter of its own and a pointer per stream), so that LLVM puts the offset of each vector into the `offset` field of the loads and stores, which Cranelift folds into the address; a zip of chunk iterators adds one index to every address. The `Q15` sums run the whole blocks of 128 values first in a loop of their own (one pointer per stream, one branch, the vectors from the last to the first), the rest in the whole-call loop: the loop of `groups3` checked the three streams in every iteration.
- **K-add-6 `add_cq15` and `add_real_q15` at `simd128` keep their SIMD path.** Both loops take the same cycles per block on `znver3`, where the path is slightly slower than the scalar; the difference lies in the path of the call, and inlining the entries made it worse. No switch to the scalar (R032).

## Forms tried

- The entries and dispatched functions inlined on wasm32 (CI run 47623602587): slower on `znver3`.
- `Q15` at `neon` without the blocks of 512 values: two `ldp` and one `st1` of two registers per two vectors, `ldur` with negative offsets and `st1` of four registers with post-index (not reachable from intrinsics), blocks of one, two or four vectors with `st1` of four registers; `ldp` and `stp` only (CI run 49105457703), slower than the scalar on `cortex-a72`.
