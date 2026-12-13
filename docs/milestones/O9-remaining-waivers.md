# O9 — the remaining red points against the scalar and the `asm!` blocks

> Plan: [O7](O7-simd-paths.md) (IO7-1, IO7-6 kept for a later round by D3539), [O8](O8-equalize-simd.md) (IO8-1 to IO8-3), the IDOC-2 job (D3622 to D3628: IDOC-1, IDOC-3, IDOC-4, IDOC-6) · Open items it works on: IO7-1, IO7-6, IO8-1, IO8-2, IO8-3, IDOC-1, IDOC-3, IDOC-4, IDOC-6 ([open-items.md](../open-items.md))

> **Status: done (2026-12-13), the five `asm!` blocks of IDOC-1 wait for the maintainer's decision**, the maintainer's go of 2026-12-13 ("#268 mergen und die Runde für die Reste starten"). Step 0 (this specification) done. Step 2 (group A) done: all five variants below their scalar on both models (CI runs 49105457703 and 49108614952, D3640 to D3642), their waivers removed. Step 3 (group B) done: all six variants below their scalar on both models (CI run 49119084532, D3643), their waivers removed. Step 4 (group C) done: `stereo_encode`, `stereo_encode_rds` and `rds_shape` have SIMD paths at all six levels, all 18 entries and levels below their scalar on both models (CI run 49137859949, D3644), their waivers removed, `SIMD_OWED` empty. Step 5 (group D) done: `am_mod` has paths of its own at `sse2`, `sse4.2`, `avx2` and `avx512`, `qam_soft_bits_qpsk` at `avx2` runs blocks of sixteen vectors, all five below their scalar on both models and no longer at 1.00 / 1.00 (CI run 49150578264, D3645, D3646), their waivers removed; no `cycle_waiver` is left in `benches/limits.json`. Step 6 (group E) done: the `asm!` blocks of `sdrk-backend-simd` replaced by normal code where no entry loses more than about 1 % on a model; after the review five stay with the measured cost of their normal forms (the mask unpacking of `convert_out` `CU8` at `avx512`, the integer `keep` of `biquad` at `sse4.2`, `avx2` and `neon`, `kept` of 1024-QAM and of `agc` at NEON; CI runs 49159034162, 49162019807, 49164156615, 49172551766 and 49174225614, D3647, open item IDOC-1). Review (pull request #270, rebased onto main after D3628): `interleave` at NEON in groups of sixteen steps (again below its scalar on `cortex-a76`), `mag_sq` at `avx2` back to the figures of main, the avx2-runtime figures of the encoders recorded (open item IO9-1). Step 7 done: the complete measurement in CI on the head of the review (CI run 49174352766, every record committed from it; `cargo xtask check` passes, 774 SIMD entries and levels against their scalar, 0 waived). Decision numbers D3640 to D3647, open item IO9-1. No seeds.

## Goal

After rounds O7 and O8 and the IDOC-2 job, 34 `cycle_waiver` entries in `benches/limits.json` remain on main: SIMD entries that are slower than their own scalar on a model of their level, or that run the scalar code, so that the gate D321 (rule 12 of [rules.md](../rules.md#4-the-gates)) fails them. A waiver only postpones the work (rule 18). O9 does that work: **every SIMD entry of the list below gets a real SIMD path that needs at most the cycles of its scalar on both models of its level**, and every waiver goes that is no longer needed.

In addition O9 replaces the `asm!` blocks that `sdrk-backend-simd` still holds from before rule 33 (IDOC-1) by normal code: plain Rust, intrinsics or `fearless_simd`.

## Rules

O9 follows [rules.md](../rules.md); restated here for the round:

- **Speed** is cycles per sample (per symbol where the entry says so) from `llvm-mca` 23.1.1 with D942 and D3353, on the two models of the level: `sse2`, `sse4.2` `skylake` / `znver2`; `avx2` `znver3` / `alderlake`; `avx512` `znver4` / `sapphirerapids`; `neon` `cortex-a72` / `cortex-a76`; `simd128` through wasmtime / Cranelift on `znver3` / `alderlake` (rules 1 and 2). No wall-clock timings.
- **Measurements of record run in CI** (rule 5): `gh workflow run nightly.yml --ref o9-remaining -f measure_only=true -f kernels="…" -f levels="…"`. The `results` job of a partial run fails on the partition count; the artifacts are merged with `cargo xtask results merge`. Every run first checks that `costas` at `neon` reproduces 86.13 / 54.10. Locally only the changed crates (native and scalar build, `--profile emulated` where needed) and short `llvm-mca` analyses; no heavy parallel builds.
- **The target per entry** (gate D321): `cycles(<kernel>) ≤ cycles(<kernel>_scalar)` at two decimals on both models of the level. For the entries that run the scalar today (groups C and D) the new path must in addition not show 1.00 / 1.00 against its comparison `sdrk scalar`: at 1.00 on both models a path of its own cannot be told from a switch and brings nothing (D3624, D3627). Where an entry is also judged against a library, its release limit is kept.
- **Forbidden** (rule 29, rule 33, rule 25, rule 34; reviews treat each as a blocker):
  - a switch of a SIMD entry or level to the scalar code, including a copy of the scalar's loop inside the backend or the scalar's loop compiled at the level of the dispatch;
  - making the scalar code slower, or changing it so that SIMD looks better;
  - new `asm!`, for speed or otherwise;
  - loosening or re-pointing any test, limit, golden, bound or guard;
  - special cases by entry name or input class.
- **Contracts unchanged** (rule 24, [kernels.md](../kernels.md)): bit-exactness where the contract says so (all kernels of this round are bit-exact with their scalar or their float32 model), the exact `Q15` sums, rounding with saturation, no FMA where the contract excludes it, the order of the sums, the call order of callbacks. The f64 golden comes first (rule 22).
- **If the scalar itself changes** (not planned), `scalar-a72` must not get slower by more than about 1 % (rule 28).
- **IDOC-1**: replacing an `asm!` block must not make an entry that runs it slower than its scalar, or slower than before by more than about 1 %, on either model. A larger loss is measured, recorded and put to the maintainer (rule 33 accepts slightly slower code; the maintainer weighs it).
- **If a point cannot be made green after real attempts**, the best real SIMD form stays with an honest `cycle_waiver`: the new figures, the cause, the forms tried and the forms not tried, and an open item IO9-n (rules 18 and 30).
- Every kernel is named with its variant (`add_cq15` at `neon`, `equalize_qam16` at `simd128`, `stereo_encode_scalar`; rule 43).

## Scope

Cycles per sample (per symbol for `equalize*` and `qam_soft_bits_qpsk`), reference model / counter model, from the committed records `benches/results/cycles/*.json` of main. The ratio is SIMD / scalar. Every row carries a `cycle_waiver` today.

### Group A: `biquad_real_q15` and the `neon` additions (IO7-6, IDOC-4, IO7-1)

| # | Open item | SIMD variant | Models | SIMD | Scalar | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | IO7-6 | `biquad_real_q15` neon | `cortex-a72` / `cortex-a76` | 13.34 / 12.52 | 13.09 / 12.08 | 1.02 / 1.04 |
| 2 | IO7-6 | `biquad_real_q15` simd128 | `znver3` / `alderlake` | 11.08 / 15.11 | 12.15 / 12.66 | 0.91 / 1.19 |
| 3 | IDOC-4 | `biquad_real_q15` sse2 | `skylake` / `znver2` | 14.13 / 15.13 | 14.12 / 15.15 | 1.00 / 1.00 (runs the scalar's integer code) |
| 4 | IO7-1 | `add_cq15` neon | `cortex-a72` / `cortex-a76` | 0.70 / 0.70 | 0.65 / 0.68 | 1.06 / 1.02 |
| 5 | IO7-1 | `add_real_q15` neon | `cortex-a72` / `cortex-a76` | 0.35 / 0.35 | 0.34 / 0.36 | 1.03 / 0.96 |

### Group B: `equalize*` (IO8-1 to IO8-3)

| # | Open item | SIMD variant | Models | SIMD | Scalar | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | IO8-1 | `equalize` sse4.2 | `skylake` / `znver2` | 141.89 / 146.98 | 135.40 / 133.75 | 1.05 / 1.10 |
| 7 | IO8-2 | `equalize` neon | `cortex-a72` / `cortex-a76` | 221.85 / 158.64 | 216.21 / 183.98 | 1.03 / 0.86 |
| 8 | IO8-2 | `equalize_qam16` neon | `cortex-a72` / `cortex-a76` | 229.03 / 165.91 | 221.29 / 184.09 | 1.03 / 0.90 |
| 9 | IO8-3 | `equalize` simd128 | `znver3` / `alderlake` | 125.79 / 116.40 | 125.34 / 112.14 | 1.00 / 1.04 |
| 10 | IO8-3 | `equalize_qam16` simd128 | `znver3` / `alderlake` | 128.08 / 117.49 | 128.94 / 112.10 | 0.99 / 1.05 |
| 11 | IO8-3 | `equalize_qam64` simd128 | `znver3` / `alderlake` | 130.14 / 123.36 | 125.92 / 128.71 | 1.03 / 0.96 |

### Group C: `stereo_encode`, `stereo_encode_rds`, `rds_shape` (IDOC-3)

No SIMD path at any level: the SIMD entry runs the scalar code (`SIMD_OWED` in `xtask/src/not_accelerated.rs`), so SIMD and scalar have the same figures, 1.00 / 1.00 at all six levels (18 entries and levels).

| Level | Models | `stereo_encode` | `stereo_encode_rds` | `rds_shape` |
| --- | --- | --- | --- | --- |
| sse2 | `skylake` / `znver2` | 8.30 / 7.55 | 10.30 / 10.05 | 83.94 / 75.83 |
| sse4.2 | `skylake` / `znver2` | 7.23 / 5.62 | 9.23 / 8.17 | 78.95 / 71.83 |
| avx2 | `znver3` / `alderlake` | 6.41 / 5.92 | 8.80 / 10.03 | 50.41 / 46.57 |
| avx512 | `znver4` / `sapphirerapids` | 2.71 / 2.70 | 3.83 / 3.93 | 42.06 / 39.42 |
| neon | `cortex-a72` / `cortex-a76` | 14.80 / 10.79 | 20.29 / 15.54 | 53.93 / 47.22 |
| simd128 | `znver3` / `alderlake` | 12.84 / 10.74 | 18.34 / 16.35 | 68.37 / 110.43 (scalar 68.37 / 110.42) |

### Group D: `am_mod` at the x86 levels and `qam_soft_bits_qpsk` at `avx2` (IDOC-4, IDOC-6)

| # | Open item | SIMD variant | Models | SIMD | Scalar | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 30 | IDOC-4 | `am_mod` sse2 | `skylake` / `znver2` | 1.09 / 1.16 | 1.09 / 1.16 | 1.00 / 1.00 (the scalar's loop compiled at the level) |
| 31 | IDOC-4 | `am_mod` sse4.2 | `skylake` / `znver2` | 1.09 / 1.16 | 1.09 / 1.16 | 1.00 / 1.00 (as above) |
| 32 | IDOC-4 | `am_mod` avx2 | `znver3` / `alderlake` | 0.65 / 0.47 | 0.65 / 0.47 | 1.00 / 1.00 (as above) |
| 33 | IDOC-4 | `am_mod` avx512 | `znver4` / `sapphirerapids` | 0.38 / 0.30 | 0.38 / 0.30 | 1.00 / 1.00 (as above) |
| 34 | IDOC-6 | `qam_soft_bits_qpsk` avx2 | `znver3` / `alderlake` | 0.2628 / 0.2000 | 0.2618 / 0.2007 (comparison `sdrk scalar`, no `_scalar` entry) | 1.0038 / 0.9969 |

Rows 12 to 29 are the 18 entries and levels of group C.

### Group E: the `asm!` blocks (IDOC-1)

`grep 'asm!' crates/` on main lists these blocks, all in `crates/backends/sdrk-backend-simd/src`. `fir.rs` matches the grep only through its macro `wasm!` and holds no `asm!` block. The entries listed are those whose code the comments name; step 1 confirms the list from the disassembly of the measurement binaries (every entry and level whose code contains a block). Figures: SIMD (scalar), reference / counter model, from the committed records.

| Site | Block | Purpose | Entries and current figures |
| --- | --- | --- | --- |
| `spectrum.rs` (`mag_sq_avx2`) | `vshufps` 0xdd of the imaginary squares | LLVM folds the two shuffles and the sum back into `vhaddps` (port 5 on `alderlake`, D337) | `mag_sq` avx2 0.22 / 0.26 (0.29 / 0.33); avx2-runtime 0.23 / 0.26 |
| `math.rs` (`split_neon`, `group_st2!`) | groups of eight plain `ldr` and `st2` | from intrinsics LLVM pairs the loads into `ldp`, three micro-ops on `cortex-a72` (D324) | `interleave` neon 1.02 / 0.83 (1.52 / 1.52); `interleave_cq15` neon 0.51 / 0.42 (0.53 / 0.45) |
| `scramble.rs` (`words8`) | `vmovq` of the eight table indices to a general register | keeps both builds from turning the byte extraction back into vector extractions (I13.1-3) | `scramble_c32_b8` avx2 1.31 / 1.17 (2.57 / 3.04), avx2-runtime 1.32 / 1.18; `scramble_cq15_b8` avx2 1.21 / 1.13 (5.21 / 5.10), avx2-runtime 1.21 / 1.13 |
| `convert_out.rs` (`Kind::U8` at AVX-512) | `kunpckwd`, `kunpckwd`, `kunpckdq` of the four sign masks | written by the compiler the masks went through general registers, `vpinsrw` and the stack (D2821) | `convert_out_cu8` avx512 0.53 / 0.49 (7.06 / 6.71); `convert_out_real_ru8` avx512 0.27 / 0.25 (3.53 / 3.35) |
| `agc.rs` (`kept_asm::keep`, x86-64 and AArch64) | empty block in a float register | keeps the side of the limit test a branch (LLVM does not execute it speculatively) | `agc` sse2 20.15 / 17.14 (23.17 / 18.42), sse4.2 20.16 / 17.10 (23.17 / 18.42), avx2 15.19 / 16.51 (17.50 / 20.04), avx512 15.49 / 17.01 (18.13 / 20.04), neon 21.99 / 13.11 (24.63 / 16.45) |
| `qam.rs` (`opaque!`, AVX2 and AVX-512) | empty block in a `ymm` / `zmm` register between the stages of the transposes | LLVM merges a chain of constant shuffles and rebuilds it from other shuffles, doubling the lane crossings (O5, D3371) | `qam_soft_bits_qam256` avx2 1.75 / 2.27, avx512 1.15 / 0.96; `qam_soft_bits_qam1024` avx2 3.28 / 2.27, avx512 2.00 / 1.77 (no `_scalar` entry) |
| `qam.rs` (`kept`, NEON) | empty block in a vector register | keeps `fsub` and `fabs` from being folded into `fabd` (two cycles on `cortex-a72`) | `qam_soft_bits_qpsk` neon 1.28 / 1.03, `qam_soft_bits_qam256` neon 5.04 / 4.03, `qam_soft_bits_qam1024` neon 8.82 / 8.78 |
| `biquad.rs` (`opaque_x86::keep` of `PairF32`) | empty block in an `xmm` register after each block of sixteen steps | keeps the compiler from tracking the lanes of the state across blocks (0.8 cycles per sample at `avx2` on `alderlake`) | `biquad` sse2 12.69 / 9.42 (25.00 / 18.60), sse4.2 12.68 / 9.42 (25.00 / 18.60), avx2 9.37 / 10.57 (18.46 / 20.84), avx512 9.44 / 10.57 (18.46 / 20.71); `biquad_real` sse2 12.31 / 9.05 (14.27 / 11.38), sse4.2 12.12 / 9.05 (14.52 / 11.31), avx2 9.12 / 10.06 (10.13 / 11.77), avx512 9.31 / 10.32 (9.69 / 11.46) |
| `biquad.rs` (`keep1` SSE4.2, `keep4` AVX2, `keep2` NEON of the integer lanes) | empty block on a partial sum | keeps a partial sum from being regrouped with the terms of the chain | `biquad_real_q15` sse4.2 12.08 / 11.32 (14.12 / 15.15), avx2 8.18 / 10.20 (11.11 / 11.12), avx512 9.04 / 10.62 (11.27 / 11.42), neon 13.34 / 12.52 (13.09 / 12.08); `biquad_cq15` sse4.2 16.13 / 15.63 (25.20 / 31.19), avx2 9.16 / 10.56 (23.68 / 21.91), avx512 9.12 / 10.82 (24.16 / 21.23), neon 16.38 / 15.44 (24.12 / 22.10) |

## Analysis and the forms to try

The analyses below are from the code and from the decisions of the earlier rounds; step 1 confirms each with `llvm-mca` of the hot loop (`SDRK_MCA_DEBUG=2`, whole-loop mode), for `simd128` with Cranelift's code.

### Group A

**`biquad_real_q15` at `neon` (IO7-6).** The pairs run the scalar's integer arithmetic in 64-bit lanes (module `int`); since D3534 the input of the second section is taken by element (`smlal` by lane). The path is bound by the chain from one output to the next, about 13 cycles on `cortex-a72`: `smlal` (4), the sum, `sqxtn` (4) and `sshr` (3) of `sat16(acc >> 14)`. The scalar's code of 64-bit products with the rounding of `sat16` is as fast. Forms to try:
- a shorter rounding: one saturating shift with narrowing (`sqshrn` / `sqrshrn` family) in place of `sshr` and `sqxtn`, where its rounding and saturation give the bits of `sat16(round_shift(acc, 14))` (the bias of 2^13 kept in the sum or taken by the rounding shift; proven in a unit test over the full range of the sum);
- the feed-forward part `b0 x + b1 x1 + b2 x2` of each section computed ahead, off the chain (it depends only on the input of the section); only the two feedback products and one sum stay on the chain;
- the two sections of one pair in one register (IO7-6), so that one `smlal` serves both;
- the products in 32-bit lanes where the bound allows it (each product of two 16-bit values fits in `i32`; the sum of five does not, so the widening is after the partial sums), to shorten `smlal` to `mla` on the chain.

**`biquad_real_q15` at `simd128` (IO7-6).** Since D3533 the integer pairs: `i32x4.dot_i16x8_s` with the coefficient split `[c - h, h]` gives `v c` exactly, widened to `i64x2`; `sat16(acc >> 14)` is the logical 64-bit shift and the saturating narrowing. Faster than the scalar on `znver3` (0.91), slower on `alderlake` (1.19): in Cranelift's code `vpmaddwd` (5 cycles) and `vpackssdw` (3) sit on the chain. Forms to try:
- the feed-forward part off the chain (as at `neon`), so that only the feedback products pass `vpmaddwd`;
- a saturation without the narrowing on the chain (`i32x4.min_s` / `max_s` on the shifted sum, the narrowing only at the store) where Cranelift emits fewer cycles on `alderlake`;
- the duplication of the output into both halves of its lane by `i32x4.shl` / `or` only, kept from merging into byte shuffles (D3533);
- per form the Cranelift code checked on both models before CI.

**`biquad_real_q15` at `sse2` (IDOC-4).** Plain SSE2 runs `sse2_int`, the scalar's integer code written out without lanes (D3015), so the entry measures the scalar (1.00 / 1.00). The lanes of SSE4.1 (`pmuldq`, `pblendw`, `pmovsx`) are not available; D341 found an `f64` path twice as slow. The integer pairs of `simd128` (D3533) need only SSE2 instructions: `pmaddwd` with the coefficient split `[c - h, h]` gives each product exactly in `i32`, the sign extension to 64 bits by `pcmpgtd` / `punpck`, the sums by `paddq`, `acc >> 14` by `psrlq` with the sign restored (or the bias form of D3533), the saturation by `packssdw`. Forms to try: this wavefront in SSE2 lanes (both sections of a pair in one register), with and without the feed-forward part ahead. The `EXPLICIT_FORM` mark was removed by D3628, so the entry is judged like every other.

**`add_cq15` and `add_real_q15` at `neon` (IO7-1).** The loop of the generic form, two `ldp` and one `st1` of two registers per two vectors, simulates 21.06 cycles per 64 values on both models against the scalar's 20.5 / 21.3 (D3530); LLVM pairs every two vector loads into `ldp`, three micro-ops on `cortex-a72`; part of the gap is outside the loop (0.04 against 0.01 cycles per sample). Tried in O7: blocks of one, two and four vectors with `st1` of four registers (24.1, 22.06, 21.04 per 64 values). Forms to try:
- a loop whose loads LLVM does not pair: one pointer per stream advanced by the loop (post-index addressing, as in the scalar's vectorised loop, which reuses its registers), or loads of one register from addresses that are not neighbours in one iteration (`a` and `b` interleaved);
- `vld1q_s16_x2` / `vld1q_s16_x3` of one stream where LLVM emits `ld1` of several registers (one instruction);
- the cost outside the loop: the call, the head and the tail (the last vector overlapping the one before instead of a scalar rest), which is the whole gap of `add_real_q15` (0.35 against 0.34);
- the order of the saturating additions and stores matched to the two pipes of `cortex-a72`.

### Group B

The analysis of O8 holds (D3570, D3573, D3575, [O8-equalize-simd.md](O8-equalize-simd.md)): the symbol path is bound by the chain through the step and the tracker; the forms tried are listed in IO8-1 to IO8-3. Not tried there and to be tried now:
- **`equalize` at `sse4.2` (IO8-1).** The scalar gains most at `sse4.2` (`pmaxud` in its update loop, 46.83 → 26.37 cycles per symbol, D3570), which leaves no margin for the SIMD path's symbol path (about 100 cycles on `skylake`). Forms: the level-specific forms of D3571 written as intrinsics through `fearless_simd::kernel!` (the update with `pmaxud`, the step on two-lane vectors), `pshufb` index decisions, a shorter chain through the tracker (the phase and derotation off the chain where the contract's order allows it).
- **`equalize`, `equalize_qam16` at `neon` (IO8-2).** Slower on `cortex-a72` only, by the lane moves between the vector step and the scalar tracker. Forms: NEON intrinsics through `fearless_simd::kernel!` with the step and the tracker in the same register file (fewer `mov` / `dup` / `ins` between them), `tbl` index decisions, the `f32` step only where it saves moves on `cortex-a72`.
- **`equalize`, `equalize_qam16`, `equalize_qam64` at `simd128` (IO8-3).** Within 5 % of the scalar; Cranelift's code of the update loop and the step. Forms: the update loop and the step in Cranelift's terms (forms that fold their offsets, no two-input shuffles on the chain, O5), `i8x16.swizzle` index decisions, a cheaper start of a call: the zeroing of the working copy that does not run into `memset` paths (the one-block zeroing passed `equalize_qam64` but made the composites 13 to 14 times slower, D3573 (d); the composites `qam_demod_block`, `qam_demod_qam256_block`, `qam_demod_search_block` must not get slower).

Every form keeps the contract of `equalize` (bit-exact with the scalar and `Reference`, no FMA, the order of `dot_complex`, the window power in ascending order, the decisions of `Qam::decide`, the tracker of `costas`). The entries of `equalize*` that pass today must not get slower.

### Group C

None of the three is a recursion; their SIMD entries run the scalar because no SIMD path was ever written (M36 D463, M42 D757). Each gets a SIMD path at `sse2`, `sse4.2`, `avx2`, `avx512`, `neon` and `simd128`, bit-exact against its float32 model and its scalar; the kernel then leaves `SIMD_OWED`, the facade dispatches it to `Simd`, `backend_for` reports `simd`, docs/backends.md moves it to the accelerated kernels.

**`stereo_encode` and `stereo_encode_rds`.** Per sample: two (three with RDS) interpolated sines of `nco_sin_f32` at the phases `p`, `2p` (and `3p`), `p` the phase of the call plus the index times the increment (wrapping `u32`); `nco_sin_f32` is `s + d (c - s h)` with `c = COS_F32[p >> 20]`, `s = COS_F32[((p >> 20) + 3072) & 4095]`, `d = (p & 0xFFFFF) · unit`, `h = d / 2`; then `(main m + main d s2) + pilot s1` (+ `(level b) s3`), without FMA, in that order. The scalar runs groups of four samples; the compiler vectorises the arithmetic only partly and every table read is a scalar load. Forms:
- the phases of a vector of samples in `u32` lanes (`p0 + k inc`, the step `lanes · inc`), the indices, the fractions and the arithmetic in lanes, the same operations in the same order;
- the table reads: gathers where the level has them (`vgatherdps` at `avx2`, `avx512`; their cost differs much between `znver3`/`znver4` and the Intel models, so measured against lane inserts), lane loads elsewhere (`ld1` by lane at `neon`, `v128.load32_lane` at `simd128`, `movss` / `insertps` / `unpck` at `sse2` / `sse4.2`);
- a table of pairs `[COS_F32[i], COS_F32[(i + 3072) & 4095]]` in the backend (the same values, built at compile time), so that one 64-bit read gives `c` and `s` of a sine: half the reads; its size (32 KiB) and the cache are weighed in the measurement;
- the SIMD paths of `oscillate` read the same tables: their forms are the starting point.

**`rds_shape`.** Per sample: `x = (n · 1187.5) / fs` in `f64` (a product and a division, each rounded), `k0 = floor(x) - 1`, four interpolations `interp(table, x - (k0 + j))` of the pulse table (1025 entries, `u = (d + 2) · 256`, `idx = min(floor(u), 1023)`, `fr = (u - idx) as f32`), the sum `((0 + a0 v0) + a1 v1) + a2 v2) + a3 v3` with the window of four bits `a0 … a3`; the window moves, through the callback `bits`, only when `k0 + 3` reaches `next` (about every 162 samples at 192 kHz). Forms:
- runs of samples between two bit boundaries: the boundary of a run is found from `n` (the first `n` whose `k0 + 3 ≥ next`), the window is constant in the run, and the samples of the run are computed in lanes; at the boundary the callback is called exactly as the scalar calls it (the same number of calls in the same order, the same bits);
- the positions in `f64` lanes (`vdivpd` / `fdiv` / `f64x2.div` are the IEEE division of the scalar, the same bits); `n as f64` from `u64` without the unsigned conversion where `n < 2^52` (the scalar's `to_f64` goes through `i64`; AVX-512 has `vcvtqq2pd`, the other levels the `2^52` bias form, exact below `2^52`, with the scalar's conversion above);
- the four table pairs per sample by gathers or lane loads as for the encoders, the interpolation in `f32` lanes, the products and sums in the scalar's order;
- the division per sample may stay the bound at the levels with narrow `f64` lanes (`sse2`, `neon`, `simd128`: two lanes); measured, not assumed.

### Group D

**`am_mod` at `sse2`, `sse4.2`, `avx2`, `avx512` (IDOC-4).** The `C32` entry runs `am_c32`, the scalar's loop compiled at the level of the dispatch (D2970), so its code is the scalar's: `maxps`, `minps`, `cmpordps`, `andps`, two products and a sum, then the pairs `(re, 0)` by `unpcklps` / `unpckhps` with zero or, from AVX2 on, `vpmovzxdq`. D2970 found a hand-written loop of the same instructions less than 10 % faster in `llvm-mca` and slower on `skylake`. The store side (two output floats per input, one shuffle per output vector on port 5 at the Intel models) is the likely bound. Forms to try, as intrinsics in the backend (not the compiled scalar loop):
- the work in the layout of the output: the input loaded zero-extended to 64-bit lanes, the arithmetic on all lanes and the odd lanes cleared by the `and` of the NaN mask with a lane mask after the product (one `and`, no shuffle after the arithmetic); at AVX-512 the same with a write mask;
- other pair forms per level: `unpcklps` / `unpckhps` with `vperm2f128` or `vinsertf128` at `avx2`, `vpermt2ps` with a zero register at `avx512`, stores of 128-bit halves;
- the unroll and the alignment of the stores per level.
The target: at most the scalar's cycles on both models and not 1.00 / 1.00 (a tie cannot be told from a switch, D3627).

**`qam_soft_bits_qpsk` at `avx2` (IDOC-6).** The level runs `g1_avx2` (eight lanes), but for one bit per axis the soft bits are a scaled copy of the input, which the compiler vectorises in the scalar as well: 0.2628 / 0.2000 against 0.2618 / 0.2007 cycles per symbol (1.0038 / 0.9969). The loop is close to the store bound (two floats out per symbol, one 256-bit store per cycle). Forms: a wider unroll (two or four vectors per step), the stores of the `avx512` form, the head and the tail (overlapping last vector instead of a scalar rest), the loads folded into the products. If the store bound leaves no measurable gain, the waiver stays with the figures and the cause (rule 30).

### Group E

Each block is replaced by normal code and the entries that run it are measured before and after (target: not slower than the scalar, not slower than before by more than about 1 % on either model). Forms per kind:
- **The empty blocks that hide a value from the compiler** (`agc.rs`, `qam.rs` `opaque!` and `kept`, `biquad.rs` `opaque_x86::keep`, `keep1`, `keep4`, `keep2`): `core::hint::black_box` (it may force the value through memory; measured), a form whose operations LLVM does not merge (for the transposes of `qam.rs` shuffles of a different kind per stage, or `fearless_simd`'s shuffles; for the NEON `fabd`, the absolute value as the `and` of the bits with the sign mask, if LLVM keeps it apart), a branch kept as a branch by a `#[cold]` function on the rare side (`agc.rs`), the state passed through the loop so that the compiler does not track its lanes across blocks (`biquad.rs` `PairF32`), the sum written in the order that needs no barrier (`keep1`, `keep4`, `keep2`).
- **`spectrum.rs` (`vshufps`)**: the products unzipped before they are summed (the real and the imaginary parts first separated by `vshufps` 0x88 / 0xdd of the inputs, then the two products and the sum: the same operations, `re · re + im · im`, the same bits), which LLVM cannot fold into `vhaddps`; or the shuffle by `_mm256_permutevar_ps` / `vpermilps` with a constant index.
- **`math.rs` (`group_st2!`)**: `vld1q` and `vst2q` intrinsics in a loop whose loads LLVM does not pair (pointers advanced per load, post-index addressing), `vld1q_*_x2` of each stream where it gives `ld1` of two registers.
- **`scramble.rs` (`vmovq`)**: `_mm_cvtsi128_si64`, with the eight indices computed so that LLVM has no vector extraction to prefer; or the indices computed in a general register in the first place (the byte-wise `xor`, subtraction and `and` of the eight phase bytes as SWAR on a `u64`, with the borrows kept within each byte).
- **`convert_out.rs` (`kunpck*`)**: the AVX-512 mask intrinsics `_mm512_kunpackw` and `_mm512_kunpackd` (the same instructions), or the four compares done on one 64-byte vector so that one mask comes out directly.

Where the normal code is slower beyond about 1 %, the cost is recorded with its figures and the maintainer weighs it (IDOC-1, rule 33).

## Order

The groups in this order, each measured in CI and recorded before the next one starts:

1. **A**: `biquad_real_q15` at `neon`, `simd128` and `sse2`, `add_cq15` and `add_real_q15` at `neon`;
2. **B**: `equalize` at `sse4.2`, `equalize` and `equalize_qam16` at `neon`, `equalize`, `equalize_qam16` and `equalize_qam64` at `simd128`;
3. **C**: `stereo_encode`, `stereo_encode_rds`, `rds_shape`: new SIMD paths at all six levels;
4. **D**: `am_mod` at `sse2`, `sse4.2`, `avx2`, `avx512` and `qam_soft_bits_qpsk` at `avx2`;
5. **E**: IDOC-1, the `asm!` blocks.

## Steps

| # | Step | Result |
| --- | --- | --- |
| 0 | This specification; the branch `o9-remaining`, the pull request | the spec in review with the maintainer |
| 1 | Baseline in CI on main for every entry of the scope and of group E with its `_scalar` (both models; `costas` at `neon` 86.13 / 54.10 first); for group E the list of entries and levels whose code holds a block (disassembly) | the true figures before the round; entries that pass already lose their waiver |
| 2 | Group A: analysis (`llvm-mca` of the chain, Cranelift's code at `simd128`), the forms above, bit-exactness tests at every level, CI | done (D3640 to D3642, CI runs 49105457703 and 49108614952 for the `neon` additions; cycles per sample, before → now against the scalar): `biquad_real_q15` neon 13.34 / 12.52 → 12.32 / 11.32 against 13.09 / 12.08; simd128 11.08 / 15.11 → 7.58 / 11.13 against 12.15 / 12.66; sse2 14.13 / 15.13 → 13.80 / 13.49 against 14.12 / 15.15; `add_cq15` neon 0.70 / 0.70 → 0.57 / 0.64 against 0.65 / 0.68; `add_real_q15` neon 0.35 / 0.35 → 0.29 / 0.33 against 0.34 / 0.36; all green, waivers removed |
| 3 | Group B, as step 2; the composites `qam_demod*` not slower | done (D3643, CI run 49119084532; cycles per symbol, before → now against the scalar): `equalize` sse4.2 141.89 / 146.98 → 128.00 / 126.18 against 135.40 / 133.75; `equalize` neon 221.85 / 158.64 → 205.16 / 158.43 against 216.21 / 183.98; `equalize_qam16` neon 229.03 / 165.91 → 209.38 / 164.86 against 221.29 / 184.09; `equalize` simd128 125.79 / 116.40 → 117.78 / 103.20 against 125.34 / 112.14; `equalize_qam16` simd128 128.08 / 117.49 → 119.58 / 105.54 against 128.94 / 112.10; `equalize_qam64` simd128 130.14 / 123.36 → 121.63 / 111.88 against 125.92 / 128.71; all green, waivers removed; the other `equalize*` entries and the composites `qam_demod_block`, `qam_demod_qam256_block`, `qam_demod_search_block` faster or the same at every level (`equalize_qam64` neon on `cortex-a76` 176.85 against 175.85, +0.6 %) |
| 4 | Group C: the SIMD paths at six levels, bit-exact tests against the float32 models and the scalar (natively, `aarch64` under QEMU, `wasm32` under wasmtime, `avx512` under SDE in CI), the callback order of `rds_shape` tested; the kernels leave `SIMD_OWED`, facade and `backend_for` dispatch to `Simd` | done (D3644, CI run 49137859949; cycles per sample, before 1.00 / 1.00 of the scalar → now against the scalar): `stereo_encode` sse2 4.79 / 5.09 against 8.30 / 7.55, sse4.2 4.94 / 4.80 against 7.23 / 5.62, avx2 5.66 / 5.51 against 6.41 / 5.92, avx512 1.32 / 1.71 against 2.71 / 2.70, neon 11.54 / 7.53 against 14.80 / 10.79, simd128 9.55 / 8.35 against 12.84 / 10.74; `stereo_encode_rds` sse2 7.39 / 7.89 against 10.30 / 10.05, sse4.2 7.55 / 7.96 against 9.23 / 8.17, avx2 8.41 / 9.16 against 8.80 / 10.03, avx512 1.83 / 2.41 against 3.83 / 3.93, neon 16.04 / 10.78 against 20.29 / 15.54, simd128 13.57 / 13.10 against 18.34 / 16.35; `rds_shape` sse2 22.29 / 23.28 against 83.94 / 75.83, sse4.2 17.26 / 15.13 against 78.95 / 71.83, avx2 11.20 / 13.44 against 50.41 / 46.57, avx512 4.25 / 5.32 against 42.06 / 39.42, neon 33.98 / 21.19 against 53.93 / 47.22, simd128 16.73 / 16.81 against 68.37 / 110.42 |
| 5 | Group D, as step 2 | done (D3645, D3646, CI run 49150578264; cycles per sample, per input symbol for `qam_soft_bits_qpsk`, before 1.00 / 1.00 of the scalar → now against the scalar): `am_mod` sse2 and sse4.2 1.02 / 0.98 against 1.09 / 1.16, avx2 0.51 / 0.42 against 0.65 / 0.47, avx512 0.32 / 0.23 against 0.38 / 0.30; `qam_soft_bits_qpsk` avx2 0.2618 / 0.1877 against 0.2618 / 0.2007 (0.2628 / 0.2000 before; `znver3` bound by its one 256-bit store per cycle, faster on `alderlake`); all green, waivers removed; the other `qam_soft_bits`, `qam_demod` and `symbol_demap` entries unchanged within 0.05 % |
| 6 | Group E: each block replaced, the entries that ran it measured before and after | per site: before → after on both models, against the scalar |
| 7 | One complete measurement in CI; the records `benches/results/cycles/*.json`, `benches/limits.json` (every waiver that is no longer needed removed; the remaining ones with their new figures and an open item IO9-n), `python3 benches/cycle_tables.py` (and `--check`), the overview page (`benches/cycles_page.py`, `verify_cycles_page.py --doc` 0 differences), `xtask` `NOT_ACCELERATED` / `SIMD_OWED`, docs/backends.md, docs/kernels.md where a description changes, docs/open-items.md (closed with the figures), decisions D3640 to D3699, CHANGELOG, this status line | `cargo xtask check` passes |
| 8 | Independent review (rule 37); the fixes reviewed again | the maintainer merges |

## Not in O9

- the scalar code (`<kernel>_scalar`) and its `scalar-a72` figures, unless a form of this round needs a shared helper whose code does not change;
- the kernels in `NOT_ACCELERATED` (the recursions) and the 23 block entries left out of D321 (D3627);
- IDOC-5 (recording the share of cycles per function), IO6-13 (the embedded round), IO6d-6, the restructuring;
- the accepted trades and gaps (IO7-5, IO7-7);
- contract changes, unless the maintainer decides one.

## Acceptance

- Every SIMD variant of groups A to D needs at most the cycles of its scalar on both models of its level, its `cycle_waiver` removed; the entries of groups C and D no longer show 1.00 / 1.00 against `sdrk scalar`. Where a point cannot be made green after real attempts, the best real SIMD form stays with a `cycle_waiver` that gives the new figures, the cause, the forms tried and not tried, and an open item IO9-n.
- `stereo_encode`, `stereo_encode_rds` and `rds_shape` have SIMD paths at `sse2`, `sse4.2`, `avx2`, `avx512`, `neon` and `simd128` and are no longer in `SIMD_OWED`; `am_mod` has a real path at every x86 level; `biquad_real_q15` at `sse2` runs lanes.
- No `asm!` block left in `crates/` (IDOC-1 closed), or each one left is recorded with the cost of its normal-code form for the maintainer's decision.
- No switch to the scalar code, no new `asm!`, no scalar form changed, nothing loosened or re-pointed, the same bits as the contracts require; no entry that passes today slower than before.
- `cargo xtask check` passes; `verify_cycles_page.py --doc` gives 0 differences.
