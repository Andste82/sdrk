# stereo_matrix

## Contract

- `StereoMatrix::stereo_matrix(input, output)` is stateless: `re = S`, `im = D` become `re = S + 2 D` (left) and `im = S - 2 D` (right).
- `C32`: bit-exact. `d2 = d + d`, `l = s + d2`, `r = s - d2` in `f32`, no FMA; also for NaN, infinities, `-0` and denormals, except the payload of a NaN where `s` and `d` are both NaN (the order of the operands of that addition is the compiler's choice).
- `CQ15`: bit-exact. `d2 = 2 d` in `i64`, `l = sat16(s + d2)`, `r = sat16(s - d2)` (one saturation).

## Decisions

- **K-stereo_matrix-1 x86 `C32` unzips with `shufps` and zips with `unpcklps`/`unpckhps`**, which work within 128-bit lanes and cancel each other, instead of the generic unzip and zip (lane-crossing permutes at AVX2); both types run two vector pairs per iteration in the source, so the run-time build is the code of the fixed build. x86 `CQ15`: `pmaddwd` of `(s, d)` with `(1, 2)` and `(1, -2)` gives the exact sums, `packssdw` is `sat16`.
- **K-stereo_matrix-2 NEON loads with `ld2` and stores with `st2`**; `CQ15` takes `sqadd(sqadd(s, d), d)` and `sqsub(sqsub(s, d), d)`, which equal `sat16(s +- 2 d)` (a clamp of the first step has the sign of `d`, so the second step pushes the same way), proven over all `2^32` pairs.
- **K-stereo_matrix-3 The NEON `CQ15` path ties the compiled scalar and stays** (R035): its `ld2`/`st2` form does not depend on what the compiler makes of the scalar loop.
- **K-stereo_matrix-4 The NEON paths and the AVX2 `C32` path in a build with AVX2 stay**, explicit forms that tie the scalar (R035).
- **K-stereo_matrix-5 `C32` at `simd128` runs four steps per iteration in the loop of `groups2`**, so the offsets fold into the loads and stores.
- **K-stereo_matrix-6 The scalar `CQ15` clamps the exact `i32` sums** instead of the saturating chains `(s + d) + d`, `(s - d) - d` (equal for every input): the clamp of an `i32` sum to `i16` is the saturating narrowing of the vector instruction sets, and without vectors it is cheaper than the chains on the proxy; in blocks of four samples within runs of 32 lanes, which the loop vectorizer takes.
- **K-stereo_matrix-7 `CQ15` at `simd128` has a path of its own** (the maintainer's order): the scalar's blocks do not vectorise there, and no SIMD entry may run the scalar for speed.
- **K-stereo_matrix-8 Its form is that of x86:** `i32x4.dot_i16x8_s` of the `(s, d)` pairs with `(1, 2)` and `(1, -2)`, `i16x8.narrow_i32x4_s` and two interleaving shuffles, four steps of eight samples per iteration in the loop of `groups2`; all `2^32` pairs checked at `simd128`.

## Forms tried

- Scalar `CQ15`, eight pairs at a time on arrays with the clamp: faster at four x86 levels, slower at `neon` and `simd128`.
- Scalar `C32`, four pairs at a time on arrays: slower at `sse2` and `avx2`.
- Scalar `CQ15`, one sample per step (CI runs 47938919874 and 47970503080): slower on the proxy than blocks of four; the saturating chains slower still without vectors.
- `C32` at `avx2` running the scalar in a build with AVX2 (CI run 46050916654): no gain over the path, which stays (K-stereo_matrix-4).
