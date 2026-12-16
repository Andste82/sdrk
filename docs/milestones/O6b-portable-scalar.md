# O6b — One portable scalar implementation per kernel

> Plan: the maintainer's line on the scalar code (2026-12-01 and 2026-12-06) · Previous: [O6a](O6a-scalar-rename.md) (the fallback is called `scalar`) · Next: the restructuring of the project (to be specified separately)

> **Status: done (2026-12-07, merged with PR #239; the O6 series closed on 2026-12-11 by D3519: IO6-7, IO6-9 and IO6-12 closed, IO6-8 handed to round O7, IO6-3, IO6-10, IO6-13 stay open outside the series, see [the close](O6e-remaining-forms.md#the-close-of-the-o6-series-d3519))**: the maintainer's go of 2026-12-07 ("ja, #237 mergen und O6b starten"). Steps 1 to 5 done on the branch `o6b-portable-scalar` (the inventory and the baseline, CI run 47776125843; the portable scalar code, CI run 47784730250; the gates, D3409 to D3411; the docs and the page, D3412; the full measurement of the head of step 4, CI run 47807016763, merged); the pull request is open (#239); step 6: the independent review's fixes (D3413 to D3416, `convert` `cu8` back in the AArch64 form, the stricter vectorisation check, open items IO6-9 to IO6-14), `convert_cu8` and `convert_cu8_scalar` re-measured at every level in CI run 47811773558 and merged. Decision numbers D3400 to D3449. No seeds.

## Goal

The maintainer's line (2026-12-06, rendered in English): x86-64, AArch64 and wasm32 always have a SIMD instruction set, so scalar code tuned for these architectures makes little sense when it is never used; generic code without architecture switches, written only so that a compiler can vectorise it well, and therefore also fast on embedded systems, is the goal. And: the 16-bit variants at `simd128` are to be judged again.

The scalar code of every kernel serves two purposes:

1. **The gate for the SIMD paths** (D321): a SIMD path must be faster than the scalar code that the compiler vectorises by itself. If it is not, the SIMD path has to be improved (switching to the scalar code is forbidden, the maintainer's rule of 2026-12-05).
2. **The implementation for systems without SIMD** (Cortex-M, ESP32, RISC-V without V): it has to be fast there.

O6b makes the scalar code **one portable implementation per kernel**, written so that a compiler can vectorise it and so that it is fast on microcontrollers, and changes how it is measured and judged.

## Rules for the scalar code

- **No instruction-set intrinsics** (`core::arch`), no `asm!`, no `unsafe` for speed.
- **No switches by instruction set or level** (`target_arch`, `target_feature`, `target_family`, level-specific group or block sizes). x86-64, AArch64 and wasm32 always have a SIMD path; scalar code tuned for them is never used there.
- **Allowed: switches by hardware class** where the cost model changes fundamentally, each with a stated reason and a decision: no FPU / soft float (e.g. the integer path of `convert_out` on bare metal), 32-bit word (e.g. the narrow Q15 biquad of D28), `std` for the square root (D67).
- **Compiler-friendly form:** several independent accumulators instead of one carried sum; fixed block sizes (`chunks_exact`, arrays) and known lengths; no data-dependent branches in hot loops where a select does the same; `f32` instead of `f64` where the contract allows (f64 is emulated on Cortex-M4F and ESP32); separate real and imaginary parts where it helps; no aliasing.
- **Contracts unchanged:** bit-exactness, the exact sums of the Q15 contracts and every accuracy bound stay. Where the exact sum needs 64-bit products, the scalar code keeps them (fast on Cortex-M with `SMLAL`); the gate is then weaker on x86 and wasm, which is accepted.
- Recursive kernels (AGC, Costas, PLLs, IIR filters, symbol sync) cannot be vectorised; they are marked "not vectorisable: recursion" and judged by their speed on the microcontroller proxy only.

## Measurement and judging

| Measure | Where | Use |
| --- | --- | --- |
| **Vectorised?** LLVM's optimisation remarks (`-C remark=loop-vectorize,slp-vectorizer` or `-Cllvm-args=-pass-remarks=…`, `-pass-remarks-missed=…`) per kernel: is the hot loop vectorised, width, interleave count, or the reason it is not | avx2, neon, simd128 | a CI check: a kernel that is expected to vectorise and does not fails; recursive kernels are marked |
| **Gain of the vectorisation:** cycles of the scalar code with the vectorizer off (`-Cllvm-args=-vectorize-loops=false -vectorize-slp=false`) divided by cycles with it on | avx2 (and neon) | a figure on the overview page for every scalar row |
| **Speed on a microcontroller proxy:** AArch64 without NEON (`--cfg sdrk_scalar_only`, the scalar code compiled without vector features) simulated on `cortex-a72`, against the scalar opponent library built the same way | proxy level `scalar-a72` | the judged status of the scalar entries while the embedded targets are paused; later the Cortex-M4 counts (resume steps in BACKLOG "Paused embedded CI") |
| **SIMD against scalar** (D321) | every SIMD level | unchanged: the gate |
| **Scalar against the libraries** on x86-64, AArch64 with NEON and wasm32 | sse2 … neon, simd128 | **information only** (no status) |

- **Q15 / CQ15 at `simd128` are judged again** (reverses D3352): the SIMD paths against their opponent and against the scalar code, and the vectorisation check.
- The opponents of the scalar entries on the proxy level are built as plain scalar C (`-O3 -fno-tree-vectorize`, no vector features), so that scalar is compared with scalar.

## Decisions this round reverses

The PR lists each with what replaces it:

- D3017, D3101, D3102, D3103 — the module `scalar/q15_x86.rs` (x86 intrinsics in the scalar code);
- D3005 / D2952 — the x86 shuffles of `stereo_matrix` in the scalar code (`matrix_x86`);
- the wasm32 intrinsics of the halfband scalar code (`narrow_wasm`);
- D3105, D3106, D3108 and the other instruction-set `cfg` forms of the scalar code (the inventory of 2026-12-01 lists about 40: group and block sizes per ISA, bit-reversal forms, `PRODUCTS_FIRST`, `BYTE_FORM`, `SHORT_*` forms, `OSC_GROUP`, `ENC_GROUP`, `HOIST_ENABLED`, …) — each is either removed (one common form) or, if it is a hardware-class switch, kept with its reason;
- the rule that every scalar entry is judged against its library at every level (D2760 ff., the "fallback reference round" with its avx2-cycle optimisation of the scalar code);
- D3352 (fixed point at `simd128` is information).

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Inventory update on main: every intrinsic and every `cfg` form in the scalar code, classified as instruction-set switch (to remove) or hardware-class switch (to keep, with reason) | the list for the PR body |
| 2 | Measurement first: the vectorisation report, the vectorisation gain and the proxy level `scalar-a72` (with the scalar opponent builds) in `cargo measure` / xtask and CI; a full measurement of today's code as the baseline | the baseline figures |
| 3 | The scalar code made portable kernel by kernel: remove the intrinsics and the instruction-set forms, write the common compiler-friendly form; measure the proxy, the gain and the SIMD gate after each kernel family in CI | per kernel: proxy before / after, gain, gate |
| 4 | Gates: scalar against libraries on x86-64 / AArch64 NEON / wasm32 becomes information; the proxy level is judged; the vectorisation check in CI; Q15 / CQ15 at `simd128` judged again; SIMD paths that the gate now flags get honest waivers naming open items (they are optimised in a later round, not here) | `cargo xtask check` passes |
| 5 | Docs and page: performance.md (the measures, the judging), kernels.md / backends.md, the overview page (the gain column, the proxy level), decisions, open items | `verify_cycles_page.py --doc` 0 differences |
| 6 | Independent review (no instruction-set switch left in the scalar code, no special cases, nothing loosened, numbers explained), PR | the maintainer merges |

## Not in O6b

- optimising SIMD paths that the new gate flags (a later round);
- the restructuring of the project (separate specification);
- resuming the embedded CI (BACKLOG "Paused embedded CI").

## Acceptance

- the scalar code (`crates/core/sdrk-core/src/scalar/**`) has no `core::arch`, no `asm!`, no `unsafe` for speed and no `target_arch` / `target_feature` / `target_family` switch except the listed hardware-class switches;
- every kernel has a vectorisation report at avx2, neon and simd128 and a gain figure; the CI check passes;
- the proxy level `scalar-a72` is measured and judged; the scalar entries on the other levels are information;
- Q15 / CQ15 at `simd128` are judged;
- the PR lists every reversed decision and what replaces it.

## Step 1: inventory of the scalar code on main (2026-12-07, D3400)

Main at `29f3890f`. Scanned: `crates/core/sdrk-core/src/scalar.rs`, `scalar/**`, `num.rs`, and the parts of `kernels/` that the scalar code runs (every `cfg`, `cfg!`, `cfg_attr` with a target, feature or word-size predicate, every `core::arch`, `asm!` and `unsafe`; the test modules left out). Counts:

| What | Count |
| --- | --- |
| lines with a target or feature `cfg` form (without the tests) | 180 (scalar code 166, `kernels/` 14) |
| logical switches (one row below each) | 60 |
| of them instruction-set switches (to remove) | 53 |
| of them hardware-class switches (to keep, with reason) | 7 (and one crate feature, not a target switch) |
| modules or functions with `core::arch` intrinsics | 4: `scalar/q15_x86.rs` (x86-64), `stereo::matrix_x86` (x86-64), `halfband::narrow_wasm` (wasm32), `num::sqrt_f32` / `sqrt_f64` (wasm32 `f32x4_sqrt` / `f64x2_sqrt` without `std`) |
| `unsafe` blocks | 14 (8 in `q15_x86.rs`, 6 in `stereo::matrix_x86`), each a `core::arch` call |
| `asm!` | 0 |

### Instruction-set switches (to remove in step 3)

| # | Where | Switch | Decision it implements |
| --- | --- | --- | --- |
| 1 | `scalar.rs` `Scale<C32>` | wasm32: blocks of 32 floats | D3106 (IO2-29) |
| 2 | `scalar.rs` `Scale<CQ15>`, `scale_words` | x86-64 below AVX-512: the 32-bit word form | O2 |
| 3 | `scalar.rs` `mod q15_x86` and `scalar/q15_x86.rs` | x86-64 `core::arch`: `pmaddwd` split sums (below AVX2), `dot_cq15`, `mul_real_q15` and `deinterleave_cq15` (AVX2), `mag_sq_c32` (AVX-512); 11 `target_feature` forms, 8 `unsafe` | D3017, D3101, D3102, D3103 (IO1-7) |
| 4 | `num.rs` `sqrt_f32`, `sqrt_f64` | wasm32 with `simd128` and without `std`: `f32x4_sqrt` / `f64x2_sqrt` (`core::arch`) | D67 (the `std` part stays, row K6) |
| 5 | `agc.rs` `GAINS_UNROLL` | AArch64 8, else 4 | O5 (tuned for the backend) |
| 6 | `agc.rs` `candidate` | x86-64: the rounding by the magic number | O-rounds |
| 7 | `agc.rs` `round_sqrt_u32` | x86-64: the rounding by the magic number | O-rounds |
| 8 | `agc.rs` `Agc<CQ15>` | x86-64: saturation as a rare branch (`black_box`), selects elsewhere | O-rounds |
| 9 | `convert.rs` `U8_F32_VIA_I16` | AArch64 with NEON | fallback round |
| 10 | `convert_out.rs` `MAX_MIN_CLAMP` | x86, x86-64, AArch64 | fallback round |
| 11 | `convert_out.rs` `BYTE_FORM` | AArch64 / x86 / else | fallback round |
| 12 | `convert_out.rs` `U8_BOUND` | SSE4.1 without AVX2, or AVX-512 | fallback round |
| 13 | `costas.rs` | x86: the select form of the decision | D1611 |
| 14 | `costas.rs` | wasm32: a form of its own | O4 |
| 15 | `decim.rs` `FbMac for CQ15::decimate_outputs` | x86-64 and AArch64: the exact path, AArch64 `a64::decimate` | D3017 |
| 16 | `decim.rs` `FbMac for f32::LONG` | AArch64: 32 outputs per group | D3108 |
| 17 | `decim.rs` `progression_of`, `mod a64` | AArch64 only | D3108 |
| 18 | `decim.rs` `mod exact` | x86-64 / AArch64: `PAD`, `K`, `Unit`, `PER_UNIT`, `GROUP`, `lanes` and their bodies (about 20 forms) | D3017 |
| 19 to 25 | `demod.rs` `SHORT_DC_REAL_F32`, `SHORT_DC_C32`, `SHORT_DEEMPHASIS_F32`, `SPLIT_DEEMPHASIS_F32`, `SHORT_DEEMPHASIS_Q15`, `SHORT_DC_REAL_Q15`, `SHORT_DC_CQ15` | x86-64 (with or without AVX2 / AVX-512), wasm32, AArch64 | fallback round, O2 |
| 26 | `dot.rs` `Q15Form` and its helpers | x86-64 with AVX2 / SSE4.1 (calls `q15_x86`) | D3101 |
| 27 | `dot.rs` `Q15` dot below AVX2 | x86-64 without AVX2 | D3101 |
| 28 | `dot.rs` `PRODUCTS_FIRST` | AVX2, AArch64, wasm32 | fallback round |
| 29 | `fft.rs` bit-reversal forms | x86, x86-64, wasm32 / others | O3 |
| 30 | `fft.rs` (line 179) | x86 | O3 |
| 31 | `fft.rs` `TRIPLE_STAGES` | not x86 | O3b |
| 32 | `fft.rs` x86 forms (lines 1543, 2200, 2342, 2363, 2406) | x86 | O3 |
| 33 | `halfband.rs` group form | wasm32 / others | O4 |
| 34 | `halfband.rs` `narrow_wasm` | wasm32 `simd128` `core::arch` (`i32x4_extmul_*_i16x8`) | O4 |
| 35 | `interp.rs` (lines 179, 257) | AArch64, wasm32 with `simd128` | fallback round |
| 36 | `interp.rs` `Q15_GROUP` | 8 on AArch64, wasm32, x86-64 with AVX2; 4 elsewhere | fallback round |
| 37 | `interp.rs` `CQ15_GROUP` (the wasm32 value 8) | wasm32 | fallback round (the 32-bit Arm value: row K4) |
| 38 | `interp.rs` x86-64 below AVX2 (lines 565 to 855, 12 forms) | x86-64 without AVX2 | fallback round |
| 39 | `math.rs` | wasm32 (lines 34, 41, 80) | O4 |
| 40 | `math.rs` | SSE3, AVX2, AVX-512 (lines 107, 120, 159, 215, 232) | fallback round |
| 41 | `math.rs` | x86-64 with / without AVX2 (lines 261, 313, 398, 414) | fallback round |
| 42 | `mix.rs` `OSC_GROUP` | AArch64 2, else 1 | O2 |
| 43 | `spectrum.rs` `WINDOW_DUPLICATED` | x86 below AVX-512 | fallback round |
| 44 | `spectrum.rs` (line 98) | x86-64 with AVX-512 | IO1-7 |
| 45 | `spectrum.rs` (lines 231, 241) | AArch64 | fallback round |
| 46 | `stereo.rs` `HOIST_ENABLED` | x86-64 below AVX-512 | O2 |
| 47 | `stereo.rs` `matrix_x86` | x86-64 `core::arch` shuffles (SSE2, AVX2), 6 `unsafe` | D3005, D2952 |
| 48 | `stereo.rs` (lines 423, 432) | x86-64 without SSE4.1 | O2 |
| 49 | `stereo.rs` `ENC_GROUP` | x86-64 without AVX2, AArch64 | O2 |
| 50 | `target.rs` `Native::AVX2` | x86-64 with AVX2 (the forms of `ScalarAt`) | D2840, D3010 |
| 51 | `kernels/constellation.rs` `Grid::value`, `Qam::decide_m44` | AArch64 or AVX2 / x86 / else | D1417, D1525, D1602 |
| 52 | `kernels/constellation.rs` `pick` (twice) | x86: `select_unpredictable` | D1611, D1614 |
| 53 | `kernels/equalize.rs` `Qam64Table` on AArch64, `QamDecide::value`, `not_finite_acc`, `not_finite_any` | AArch64, AVX2, SSE4.1, wasm32 | D1417 |

### Hardware-class switches (to keep, with reason)

| # | Where | Switch | Reason | Decision |
| --- | --- | --- | --- | --- |
| K1 | `biquad.rs` `q15_narrow` / `q15_wide` | 32-bit targets except wasm (`target_pointer_width = "32"`, not `target_family = "wasm"`) | 32-bit integer word: the `i64` state and products of the wide form take two registers each (wasm32 has 64-bit integer registers, so it takes the wide form) | D28 |
| K2 | `fft.rs` `butterfly_q15` narrow / wide, `store_q15` | `target_pointer_width = "64"` | 32-bit integer word: one 64-bit rounding shift per output is cheap only with 64-bit registers | O3 |
| K3 | `fft.rs` `fixed_cannot_saturate` check | `target_pointer_width = "64"` or wasm32 | 64-bit integer word; on the Cortex-M4 `ssat` makes the clamped stages cheaper than the check (347 against 328 instructions per sample) | O3 |
| K4 | `interp.rs` `CQ15_GROUP` (the 32-bit Arm value 2) | `target_arch = "arm"` | 32-bit integer word: 13 registers for `i64` sums of two each; step 3 writes it as the word-size predicate of K1 | fallback round |
| K5 | `convert_out.rs` `INTEGER_PATH` | `target_os = "none"` on 32-bit Arm and RISC-V | no double-precision FPU: `f64` is emulated in software there, the integer path costs about an eighth of the instructions | fallback round |
| K6 | `num.rs` `sqrt_f32`, `sqrt_f64` | feature `std` | the square root of `std` (one instruction) where it exists; `libm` otherwise | D67 |
| K7 | `fft.rs` (lines 730, 772, 802) | `test` or the word size of K2 | the forms of K2 kept for the tests on every target | O3 |

Not a target switch: the feature `static-twiddles` of `kernels/fft.rs` (the twiddle tables in the binary instead of computed), a crate feature that selects storage, not code by instruction set; it stays.

Remarks for step 3: K1, K2, K3 and K4 decide by the integer word size with three different predicates (wasm32 counts as 32-bit in K2 and as 64-bit in K1 and K3); step 3 writes one predicate for all of them (D3400). Row 4 removes the hardware square root of the `no_std` builds on wasm32 (they take `libm`, as every other `no_std` target); the measured builds have `std`. Rows 51 to 53 are in `kernels/` and also run in the SIMD backend's decision code; step 3 gives the scalar one form and leaves the backend's forms to the backend.

## Step 2: the measures and the baseline (2026-12-07, D3401 to D3404)

The measures (no kernel code changed):

- `cargo xtask vectorize [--level L] [--check] [--write]` and the CI job `vectorize` of tree.yml (D3402): LLVM's loop and SLP remarks per scalar kernel at `avx2`, `neon` and `simd128`; the expectations in `benches/vectorize.json`, the report of today's code in `benches/results/vectorize.json`.
- The levels `avx2-novec` and `neon-novec` (D3404): the gain of the vectorisation, cycles of the scalar code with LLVM's vectorizers off divided by those with them on (the ratio of each record), on both models of the level.
- The microcontroller proxy `scalar-a72` (D3403): AArch64, `--cfg sdrk_scalar_only`, vectorizers off, on `cortex-a72` (judged) and `cortex-a76`, against the opponents built as plain scalar C (`benches/refs/build.sh aarch64-scalar`).

The records of the three levels are in `benches/results/cycles` (CI run 47776125843, `gh workflow run nightly.yml -f measure_only=true -f kernels=all -f levels="scalar-a72 avx2-novec neon-novec"`; the reproduction of `costas` at `neon` 86.13 / 54.10 passed in the run). They are information until step 4 (IO6-1) and not in the tables and on the page until step 5 (IO6-2).

### Baseline: vectorisation (`cargo xtask vectorize`, 111 scalar kernels)

| Level | Kernels with a vectorised loop | SLP trees only | Scalar |
| --- | --- | --- | --- |
| `avx2` | 65 | 26 | 20 |
| `neon` | 67 | 21 | 23 |
| `simd128` | 67 | 22 | 22 |

26 kernels are recursions (`benches/vectorize.json`); of the 85 others, 10 are `scalar` at one level or more (IO6-3).

### Baseline: gain of the vectorisation (117 entries whose code is scalar)

| Level | Median gain (reference model) | Geometric mean (reference) | Median gain (counter-model) | Geometric mean (counter) | Entries with a gain below 1.02 (reference) | Smallest gain (reference) | Largest gain (reference) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `avx2` (`znver3` / `alderlake`) | 1.99 | 2.63 | 2.06 | 2.51 | 34 | 0.75 | 17.01 |
| `neon` (`cortex-a72` / `cortex-a76`) | 1.34 | 1.80 | 2.07 | 2.20 | 38 | 0.73 | 15.74 |

Remarks: the gain is cycles with the vectorizers off divided by cycles with them on; below 1 the vectorised code is slower (`resample_real_q15_scalar` 0.75 at `avx2`, `gauss_noise_f32_scalar` and `gauss_noise_c32_scalar` 0.73 at `neon`). The largest gains are the 16-bit element-wise entries (`add_cq15_scalar` 17.01 at `avx2`, `stereo_matrix_cq15_scalar` 15.74 at `neon`).

### Baseline: the proxy `scalar-a72` (117 entries, ours / plain scalar C)

| Model | Median ratio | Geometric mean | Entries at or below 1.00 | Entries above 1.10 | Largest ratio |
| --- | --- | --- | --- | --- | --- |
| `cortex-a72` (judged) | 0.93 | 0.79 | 71 | 37 | 2.49 |
| `cortex-a76` | 0.99 | 0.80 | | | |

Remarks: the slowest against their opponents on `cortex-a72` are `mul_real_scalar` and `add_real_scalar` (2.49), `convert_cq15_cu8_scalar` (2.27), `convert_cq15_cs8_scalar` (2.26), `mag_sq_q15_scalar` (1.88), `mul_real_q15_scalar` (1.82), `convert_cu8_scalar` (1.80) and `mag_sq_scalar` (1.70): the forms written for a vectorizer that is off here. The smallest ratios are entries whose opponent does other work (`gauss_noise_f32_scalar` 0.048 against liquid-dsp's `randnf` over libc `rand()`, `oscillate_scalar` 0.13 against CMSIS-DSP's `arm_sin_cos_f32`).

## Step 3: one portable scalar implementation per kernel (2026-12-07, D3405 to D3408)

Four commits, one per kernel family, then the measurement of every entry at every level (CI run 47784730250 on `c3e2f3d7`; the kernels of the families are disjoint, so the run gives each family its own before / after against the baseline of step 2, run 47776125843):

| Family | Commit | What changed |
| --- | --- | --- |
| element-wise and spectrum | `23940094` | `scale`, `add`, `mul`, `mul_real`, `interleave`, `deinterleave`, `window`, `mag_sq`, `power_db`, `convert` `cu8`, the bytes of `convert_out`, `OSC_GROUP` (rows 1, 2, 9 to 12, 39 to 45, 42 of step 1) |
| filters | `adfe05ba` | `scalar/q15_x86.rs` removed (row 3); `dot`, `fir_decimate`, `fir_interpolate`, `resample`, `halfband` (rows 15 to 18, 26 to 28, 33 to 38, 50); the predicate `cfg(sdrk_word32)` (D3405) |
| loops and demodulators | `93bd2d94`, `8df905fd` | `stereo::matrix_x86` removed (row 47); `agc`, `costas`, `deemphasis`, `dc_block`, `stereo_pll`, `stereo_matrix`, the encoders, the decisions of `costas` and `equalize` (rows 5 to 8, 13, 14, 19 to 25, 46, 48, 49, 51 to 53) |
| FFT, biquad, square root | `79667de4` | the FFT stages and bit reversal (rows 29 to 32), K1 to K4 and K7 by `cfg(sdrk_word32)`, the wasm32 square roots (row 4); `#![forbid(unsafe_code)]` (D3406) |

The one form is the form AArch64 compiled (D3407): the proxy runs exactly that code. Two exceptions, where the AArch64 form served the vector loop: `convert` `cu8` (reversed in step 6, D3414: the proxy measured the other form slower) and `power_db` `f32`. Left in the scalar code: `cfg(sdrk_word32)` (K1 to K4, K7, and the group sizes of the integer interpolator and decimator, D3405), K5 (`INTEGER_PATH` of `convert_out`) and K6 (`std` square root); no `core::arch`, no `asm!`, no `unsafe`, no `target_arch` / `target_feature` / `target_family` form otherwise (`grep` of `scalar.rs`, `scalar/`, `num.rs` and the scalar parts of `kernels/constellation.rs` and `kernels/equalize.rs`). The `agc` `C32` gain recursion that only the SIMD backend calls takes its unroll from the backend (commit `8df905fd`).

Tests: `sdrk-core` natively (`--profile emulated --all-features`, with the ignored exhaustive `direct_for_every_f32` of `convert_out`), clippy `-D warnings` for `x86_64`, `aarch64-unknown-linux-gnu`, `wasm32-unknown-unknown`, `wasm32-wasip1` (also with `simd128`), `thumbv7em-none-eabihf` and `riscv32imac-unknown-none-elf`; the tests of `sdrk-core` on `aarch64-unknown-linux-gnu` under QEMU and on `wasm32-wasip1` with `simd128` under wasmtime (`--profile emulated --all-features`, all pass). In CI (runs 47795189840 and 47804930578, the whole tree) format, clippy (x86-64, wasm32 with SIMD128, `sdrk-wasm`, `thumbv7em-none-eabihf`) and the job `vectorize` pass; the job `check` fails at `cargo xtask check cycles` on the 56 scalar-against-library findings of IO6-6, and the test jobs that need it are skipped until step 4. The job `vectorize` failed in CI from step 2 on: the stable toolchain of CI (cargo 1.100.1) has no `release/deps`; `cargo xtask vectorize` now finds the IR anywhere under the profile directory (commit `49a4e9dd`).

### Proxy `scalar-a72` per family (ours / plain scalar C, geometric mean of the ratios on `cortex-a72`)

| Family | Entries | Before | After | Largest change of our cycles per sample |
| --- | --- | --- | --- | --- |
| element-wise and spectrum | 36 | 1.094 | 1.090 | `power_db_scalar` 38.34 to 32.65 (0.851); one entry slower: `convert_cu8_scalar` 8.183 to 8.197 on `cortex-a72` (+0.17 %) and 8.153 to 8.157 on `cortex-a76`, reversed in step 6 (D3414) |
| filters | 24 | 0.901 | 0.901 | none |
| loops and demodulators | 18 | 0.786 | 0.786 | none |
| FFT, biquad | 13 | 0.654 | 0.654 | none |
| all 117 | 117 | 0.79 (median 0.93) | 0.79 (median 0.93) | one entry slower (`convert_cu8_scalar`, +0.17 %, reversed in step 6 by D3414) |

### Gain of the vectorisation per family (cycles with the vectorizers off / on, geometric mean on the reference model)

| Family | `avx2` before | `avx2` after | `neon` before | `neon` after |
| --- | --- | --- | --- | --- |
| element-wise and spectrum | 6.44 | 5.46 | 3.51 | 3.47 |
| filters | 1.83 | 1.76 | 1.41 | 1.41 |
| loops and demodulators | 1.36 | 1.43 | 1.35 | 1.35 |
| FFT, biquad | 1.87 | 1.20 | 1.03 | 1.03 |
| all 117 (median) | 1.99 | 1.63 | 1.34 | 1.34 |

Remarks: the gain at `avx2` falls where the x86 forms of the scalar are gone (the `pmaddwd` and `vpmulhrsw` intrinsics, the word forms, the lanes of the FFT): the vectorised x86 code is slower, the scalar code without vectorizers the same. `fir_decimate_cq15_scalar` has a gain of 0.37 at `avx2` (77.61 cycles per sample vectorised against 28.42 without the vectorizers on `znver3`): LLVM vectorises the exact pair lanes of AArch64 badly on x86 (IO6-5). `neon` is unchanged but for `power_db`.

### The gate D321 (SIMD against the scalar, 599 SIMD entries and levels)

Every SIMD entry is at least as fast as its scalar on both models but one, which gets a waiver (not optimised in O6b):

| Entry | Level | SIMD / scalar (reference / counter model) | Planned |
| --- | --- | --- | --- |
| `scale` | `simd128` | 0.63 / 0.56 and 0.54 / 0.66 (1.12 / 0.82) | `cycle_waiver`, open item IO6-4 |
| `agc` | `avx2` | 17.85 / 17.50 and 17.10 / 20.04 (1.02 / 0.85) with the unroll of eight | not a scalar effect: the SIMD path took eight steps per pass; commit `8df905fd` gives it back its four: 15.19 / 17.50 and 16.51 / 20.04 (CI run 47795066237, `agc` at every level, records merged); no waiver |

The waiver of `mul_real_q15` at `avx2` (a tie with the scalar's `vpmulhrsw`, IO2-28) is gone: the SIMD path is now 0.10 against 0.28 cycles per sample of the scalar. The scalar entries against their libraries at `sse2` to `neon` and `simd128` fail in 56 places (they were tuned against them; IO6-6); step 4 makes them information, so `cargo xtask check cycles` fails until then.

Vectorisation (`cargo xtask vectorize`): `avx2` 69 kernels with a vectorised loop (65 before), 22 SLP only, 20 scalar; `neon` and `simd128` 67 / 21 / 23. The ten kernels of IO6-3 are unchanged: `oscillate` and `rotate` `CQ15` at `neon` are left scalar by LLVM's cost model, the others by their control flow and calls.

## Step 4: the gates (2026-12-07, D3409 to D3411)

`cargo xtask check cycles` judges by the spec:

| Rule | Decision | What changed in `benches/limits.json` |
| --- | --- | --- |
| the scalar entries against their libraries at `sse2`, `sse4.2`, `avx2`, `avx512`, `neon`, `simd128` are information | D3409 (one rule, `cycle_gate::scalar_information`, with a static check) | the 99 scalar entries of each of the six levels are `info` with the reason; the entries without a SIMD backend (`squelch`, the protocol entries) stay judged |
| the proxy `scalar-a72` is judged | D3410 | 117 entries: 64 `release` (2 with an accuracy trade), 44 `dev` with a waiver naming IO6-7 (21 above 1.50, awaiting the maintainer's decision), 9 `info` as at `neon` |
| `Q15` / `CQ15` at `simd128` are judged again (reverses D3352) | D3411 | the SIMD entries have their statuses of before D3352 (6 `release`, the others `info` for their opponent); D321 flags `biquad_cq15`, `biquad_real_q15`, `gauss_noise_q15`, `mag_q15`, `rotate_cq15`: `cycle_waiver`s naming IO6-8 (not optimised in O6b) |
| the vectorisation check runs in CI | D3402 | the job `vectorize` of tree.yml (`cargo xtask vectorize --check`), passing since commit `49a4e9dd` |

Open items: IO6-1 and IO6-6 closed; I13.1-10, IO2-17, IO2-29, IO4-4, IO4-5, IO4-7 and I229-1 closed (their scalar entries are information), I23-1 updated; IO6-7 and IO6-8 new. The xtask tests of the limits file follow the rules (`m19`, `m20`, `m22`, `m25`, `m33`, `bench::tests`).

The full measurement of every entry at every level on the head of step 4 (`441c14b5`, CI run 47807016763) is merged: the cycles are those of CI run 47784730250 (the largest change 0.008 %, `real_to_complex_cq15` at `avx2`) and `cargo xtask check cycles` passes; they are in [performance.md](../performance.md#the-scalar-code-one-portable-form-o6b-reported-on-the-proxy).

## Step 5: docs and page (2026-12-07, D3412)

- performance.md: the gates table (D3409 to D3411, the vectorisation check), the section "The scalar code: one portable form, judged on the proxy (O6b)" with the measures and the figures, the table of `scalar-a72` in the cycle tables, the overview page (the proxy level, the column "Vectorisation gain").
- `benches/cycles_page.py` and `benches/verify_cycles_page.py`: the proxy rows after `simd128`, the gain column (cycles with the vectorizers off / on of the rows of scalar code at `avx2` and `neon`); `verify_cycles_page.py --doc` reports 0 differences.
- kernels.md (the rules of the scalar code; the per-target forms of `scale` `CQ15`, `fir_decimate` `CQ15`, the FFT stages, `fir_interpolate`, `dot_real` replaced by the one form), backends.md (`stereo_matrix`, the recursions), decisions D3409 to D3412, open items, CHANGELOG.

## Step 6: the independent review and its fixes (2026-12-07, D3413 to D3416)

Two independent reviews of the pull request (#239). Fixed:

- **The proxy got slower in one entry** (D3414): `convert_cu8_scalar` went from 8.183 to 8.197 cycles per sample on `cortex-a72` (+0.17 %) and from 8.153 to 8.157 on `cortex-a76` with the form `u * 2^-7 - 255/256` of step 3. The one form is `(2u - 255) * 2^-8` again, the form AArch64 had (the same bits); the step 3 tables above name the entry. CI run 47811773558 (`convert_cu8`, `convert_cu8_scalar`, every level): the proxy is 8.183 / 8.153 cycles per sample again (the baseline); `neon` 1.55 instead of 2.30 on `cortex-a72`; the vector loop on x86 is slower (`avx2` 0.65 / 0.52 instead of 0.28 / 0.37 on `znver3` / `alderlake`; information since D3409), and the SIMD `convert_cu8` stays faster than the scalar at every level (D321).
- **The vectorisation check let scalar hot loops pass** (D3413): a vectorised copy of the filter history (`resample_real`, `fir_interpolate_real` `Q15`) or one SLP tree (`dot` `C32`, `dot_real` `f32`) counted as vectorised. Now a loop counts only outside the history copy, SLP trees alone pass only with an `slp` entry whose gain of the vectorisation is at least 1.05, and a loop of an `f32` sum that LLVM keeps in order needs an `open` entry. The report of the head: `avx2` 66 kernels with a vectorised loop, 25 SLP only, 20 scalar; `neon` 64 / 24 / 23; `simd128` 64 / 23 / 24. New `open` entries name IO6-9 (ordered `f32` sums, 11 kernels) and IO6-10 (13 kernels whose work stays scalar); 6 kernels have `slp` entries.
- **16 kernels without a gain figure or a proxy status** (D3415, IO6-11, awaiting the maintainer): `auto_notch`, `ddc`, `duc`, `fm_demod`, `noise_blank` (`C32`, `CQ15`), `preemph_limit` (`Q15`, `f32`), `preemph_limit_stereo`, `qam_soft_bits` `C32`, `rds_shape`, `stereo_encode`, `stereo_encode_rds` have no scalar entry of their own; the acceptance "a gain figure for every kernel" holds for the 95 kernels with one.
- **The M30 specials of `mul` `C32` failed at AVX-512** (D3416, the CI of the first fix commit): with the plain loop of step 3 LLVM swapped the operands of the imaginary sum at `sapphirerapids`, so two NaN terms gave the NaN of `im·re'` instead of `re·im'` (the `Reference`, D2951). The one form is now the group of four of main's AVX-512 form (products first, then the sums), the last samples padded. CI run 47832031762: the proxy is faster (`mul_scalar` 5.57 / 8.05 to 4.52 / 5.76 cycles per sample, now `release` at 1.06 / 1.00 of its opponent), the vector loops at the SIMD levels slower (information; IO6-14), every SIMD `mul` faster than its scalar.
- The doc of `Grid::by_select` described the removed x86 `select_unpredictable` form; it names the one form now. The `cycle_waiver`s of `gauss_noise_q15` and `rotate_cq15` at `simd128` name the model on which the SIMD path is slower (`alderlake` and `znver3`).

Recorded as open items: IO6-12 (the dead variant `QamDecide::Qam64`, kept for the code of the 16-QAM loop) and IO6-13 (K5 is broader than its class: bare-metal targets with a double-precision FPU also take the integer path).

Checked and explained, no change:

- The proxy keeps the feature `neon` on our side (D3403). A spot check of the scalar kernels built with the proxy's flags for `aarch64` (`sdrk-core` and `benches/vecprobe`, 68 170 instructions): no vector arithmetic; 21 `movi` of a vector register (zeroing) and 138 loads and stores of `q` registers (copies and zeroing of arrays of state), 0.23 % of the instructions.
- The `ours` SNR of five SIMD entries at `avx2-runtime` changed between main and the head with unchanged cycles (`fir_decimate`, `resample`, `rfft_1024`, `xcorr_fft_n512`, `fft_4096`): the accuracy runs natively on the CI runner, where run-time detection takes the AVX-512 path on a runner with AVX-512 and the AVX2 path otherwise; every one of the values equals ours at `avx2` or at `avx512` exactly (for example `fir_decimate` 141.92 is the `avx512` figure, 141.98 the `avx2` one), and the shards of the two runs ran on different runner CPUs.
- The SIMD backend's calls into the scalar (tails, levels without a path) were all on main; the pull request adds none. The unroll of the `agc` `C32` gain recursion (row 5) is the backend's argument `eight` of `AgcState::<C32>::gains_with` (D3407): two loop forms in the scalar module, chosen by the backend by `cfg!(target_arch = "aarch64")`, both tested bit for bit against `Scalar.agc`; the scalar's own `gains` takes eight on every target.

