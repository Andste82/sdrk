# `interleave`

`interleave` and `deinterleave` (`C32`, `CQ15`, the trait `Interleave`). What both share stands here; `deinterleave.md` holds what is its own.

## Contract

- `interleave(re, im, out)` writes `out[n] = (re[n], im[n])`, with `im = None` the imaginary part 0; `deinterleave(input, re, im)` writes the components to whichever of the two outputs is given. Every length that is given must match, checked before the first write. Copies, bit-exact.

## Decisions

- **K-interleave-1 The level paths do the whole call.** Whole steps and one last step that overlaps the one before it (the values written twice are equal), the scalar's loop only below one step; with one stream absent the zips of the level and the scalar's loops run inside the dispatched function. The fixed cost per call decided: a rest outside the path kept every argument across its call.
- **K-interleave-2 The SIMD `interleave` paths.** One shuffle form per level with the fewest shuffles on the bound port; where LLVM rewrote known shuffle indices into slower shuffles, or paired the loads of neighbouring steps into `ldp` (three micro-operations on `cortex-a72`), the indices or pointers pass `black_box` once per call. The `f32` paths of AVX2 are inlined only without the run-time detection: inlined into the dispatch of `std` the loop was much slower on `znver3`. At AVX-512 `interleave` is inlined for `C32` and `CQ15`: its loop runs at the bound of the shuffles or the stores, as the scalar's, so the call and the second computation of the lengths decided.
- **K-interleave-3 The explicit paths stay where they tie.** An explicit path that ties with the scalar keeps the speed independent of the compiler's vectorisation (R035); no SIMD path switched to the scalar and no scalar made slower for a tie (R032).
- **K-interleave-4 The scalar copies.** `deinterleave` with both outputs makes one pass over the input. `C32` takes runs of lanes (`block::zip`, `block::unzip`, `block::map`), as the vectorised levels come first (R030), the losses elsewhere and on the proxy accepted by the maintainer (R031); the `CQ15` runs are sized so that a block holds 512 samples.

## Forms tried

- Scalar `interleave` `C32` in blocks of two, four, eight and sixteen consecutive samples (CI runs 47970503080, 47972382493): SLP trees or no vector code at `neon` and `simd128`.
- Scalar `interleave` `C32` in four runs of 32 pairs (the runs lie 256 and more bytes apart, beyond the reach of `ldp` / `stp`, so the proxy loads and stores single values), in four runs of a length known only at run time (an address addition per access, `ldp` has no register offset), in two runs of 16 pairs and in one pair per step: slower on the proxy, the two runs of 16 pairs also without vector code at `neon` and `simd128` (the lane loop is unrolled before the loop vectorizer).
- Scalar `interleave` below AVX2 in groups of eight or sixteen samples for x86 only: removed for one portable form (R029).
- `interleave` at AVX2: a `vpermpd` of each input before the unpacks, slower on `znver3` than the unpacks with `vperm2f128`; the unpacks with `vperm2f128` for `C32`, four port-5 shuffles per eight samples on `alderlake`.
- NEON `interleave` as one `asm!` block of plain `ldr` and `st2`: replaced by the intrinsics with `black_box` (R036). Zips with `st1` / `stp`, `ld1` with post-increment and `ldp` with `st2`: slower on one model.
- `interleave` at `simd128` with the plain loop of the token: four pointers and a counter per vector.
