# O10 — the run-time build

> Plan: rule 12a and 12b ([rules.md](../rules.md#4-the-gates), D3650 to D3653, pull request #272), [O9](O9-remaining-waivers.md) (IO9-1) · Open items it works on: IO9-1, IRT-1, IRT-2 and the review notes of pull request #272 ([open-items.md](../open-items.md))

> **Status: done, awaiting review (2026-12-14)**, the maintainer's go of 2026-12-14 ("machen") on the proposal after pull request #272. Steps 0 to 4 done (D3660 to D3665): every SIMD entry at `avx2-runtime` is at most as slow as its scalar of the run-time build on `znver3` and `alderlake`, no `cycle_waiver` of rule 12a remains; IO9-1, IRT-1 and IRT-2 are closed. Step 5 (the review) is open.

## Goal

The build with run-time detection (`avx2-runtime`) is the build most users get. Since rule 12a (D3650) the gate D321 judges it: every SIMD entry there must need at most the cycles of its `<kernel>_scalar` entry as that build compiles it, on `znver3` and `alderlake`. The first measurement under the rule (CI run 49236122962, D3653) left four entries red with a `cycle_waiver`, and two kinds of entries out of the judgement. O10 does that work, in one round and one pull request:

- **(a) IRT-2:** `qam_soft_bits_qpsk`, `qam_soft_bits_qam256` and `qam_soft_bits_qam1024` get `_scalar` entries of their own, so that D321 judges them at every level, `avx2-runtime` included.
- **(b) The review notes of pull request #272:** the fetch of `main` for the report of rule 12b must never fail a CI step; the two comments in the tests of `xtask/src/bench.rs` that still say the scalar entries are "not at `avx2-runtime`"; the record `dot_real_scalar` at `avx2-runtime`, 0.61 / 3.15 cycles per sample on `znver3` / `alderlake` (the fixed `avx2` build 3.03 / 3.04), which cannot be right: its cause is found and the measurement is fixed if it is wrong, never the record by hand.
- **(c) The run-time build itself:** IO9-1 (`stereo_encode` 5.67 / 5.62 against its scalar of the run-time build 6.05 / 5.33, `stereo_encode_rds` 8.42 / 9.30 against 8.05 / 8.16) and IRT-1 (`agc` 15.47 / 16.50 against 13.26 / 20.23 while the fixed `avx2` build of the same path takes 7.41 / 16.55; `biquad_real_q15` 14.38 / 15.84 against 11.12 / 11.16, fixed `avx2` 8.18 / 10.20). **Every SIMD entry at `avx2-runtime` at most as slow as its scalar of the run-time build on both models**, preferably as fast as the fixed `avx2` build, and its waiver removed. The other entries with a large gap between `avx2-runtime` and the fixed `avx2` build are listed below and looked at for the same cause.

## Rules

O10 follows [rules.md](../rules.md); restated for the round:

- **Speed** is cycles per sample (per symbol for `qam_soft_bits_qpsk`) from `llvm-mca` 23.1.1 with D942 and D3353, on the models of the level (`avx2` and `avx2-runtime`: `znver3` / `alderlake`; rules 1 and 2). No wall-clock timings.
- **Measurements of record run in CI** (rule 5): `gh workflow run nightly.yml --ref o10-runtime -f measure_only=true -f kernels="…" -f levels="…"`; the `results` job of a partial run fails on the partition count, the artifacts are merged with `cargo xtask results merge`; every run first checks that `costas` at `neon` reproduces 86.13 / 54.10. Locally only the changed crates and short `llvm-mca` analyses.
- **The target per entry** (rule 12a): `cycles(<kernel>) ≤ cycles(<kernel>_scalar)` at two decimals on `znver3` and `alderlake` at `avx2-runtime`, the scalar as the run-time build compiles it.
- **Forbidden** (rules 25, 29, 33, 34; reviews treat each as a blocker): a switch of a SIMD path to the scalar code; `asm!`; loosening or re-pointing any test, limit, golden or guard; special cases by entry name; records edited by hand.
- **Contracts unchanged** (rule 24): bit-exactness, accuracy, the order of the sums.
- **Every other level unchanged or faster.** A change of the dispatch or of a shared form keeps `sse2`, `sse4.2`, `avx2`, `avx512`, `neon`, `simd128` and `scalar-a72` at their figures or below: every touched entry is compared with the records of `main` at every level it runs at, about 1 % on a model (the check of rule 12b applied to each touched level).
- **A change of the measurement** (b) is a change of the method of [performance.md](../performance.md#how-the-cycles-are-simulated): it is decided (D number), documented there, unit-tested in `xtask`, and every record it can change is measured again in CI, never corrected by hand.
- **If a point cannot be made green after real attempts**, the best real form stays with an honest `cycle_waiver`: the new figures, the cause, the forms tried; the open item stays open (rules 18 and 30).
- Every kernel is named with its variant (rule 43).

## Scope

Cycles per sample, reference model / counter model, from the committed records of `main` (CI run 49236122962 for `avx2-runtime`).

### (a) IRT-2: the three `qam_soft_bits` entries without a `_scalar` entry

| SIMD entry | Comparison today | New entry |
| --- | --- | --- |
| `qam_soft_bits_qpsk` | `sdrk scalar` (D3627); not judged at `avx2-runtime` (D3651) | `qam_soft_bits_qpsk_scalar` |
| `qam_soft_bits_qam256` | as above | `qam_soft_bits_qam256_scalar` |
| `qam_soft_bits_qam1024` | as above | `qam_soft_bits_qam1024_scalar` |

The new entries follow `qam_soft_bits_qam16_scalar` (O6c, D3466): our scalar through `sdrk_core::Scalar` on the workload of the SIMD entry, against itself (`Family::ScalarOwn`, `info` at every level, the pair of D321), measured at every level of the plan, `avx2-runtime` included.

### (b) The review notes of pull request #272

1. `.github/workflows/tree.yml` (job `check`) and `.github/workflows/measure.yml` (job `results`) fetch `main` for the report of rule 12b with a plain `git fetch`; a failed fetch fails the step, in `measure.yml` even the gates. The fetch becomes a step of its own that cannot fail the job (`continue-on-error`); without the revision the report says that it is not made (D3652).
2. `xtask/src/bench.rs`, test of the `add`/`mul`/`oscillate` scalars and of the `interleave` scalars: the comments "not at `avx2-runtime`" contradict the assertions below them (D3650).
3. `dot_real_scalar` at `avx2-runtime`: 0.61 / 3.15 against the fixed `avx2` build 3.03 / 3.04. See the analysis.

### (c) The red entries of `avx2-runtime`

| Open item | SIMD entry | `avx2-runtime` | its scalar there | fixed `avx2` |
| --- | --- | --- | --- | --- |
| IO9-1 | `stereo_encode` | 5.67 / 5.62 | 6.05 / 5.33 | 5.66 / 5.51 |
| IO9-1 | `stereo_encode_rds` | 8.42 / 9.30 | 8.05 / 8.16 | 8.41 / 9.16 |
| IRT-1 | `agc` | 15.47 / 16.50 | 13.26 / 20.23 | 7.41 / 16.55 |
| IRT-1 | `biquad_real_q15` | 14.38 / 15.84 | 11.12 / 11.16 | 8.18 / 10.20 |

### The other gaps between `avx2-runtime` and the fixed `avx2` build

The SIMD kernel entries (with a `_scalar` entry and a SIMD path) whose `avx2-runtime` figures are more than 5 % above those of the fixed `avx2` build on a model. Before O10 (the records of main, CI run 49236122962):

| Entry | `avx2-runtime` | fixed `avx2` | ratio | its scalar at `avx2-runtime` |
| --- | --- | --- | --- | --- |
| `agc` | 15.47 / 16.50 | 7.41 / 16.55 | 2.09 / 1.00 | 13.26 / 20.23 |
| `biquad_real_q15` | 14.38 / 15.84 | 8.18 / 10.20 | 1.76 / 1.55 | 11.12 / 11.16 |
| `fft_64` | 2.00 / 2.00 | 1.72 / 1.85 | 1.16 / 1.08 | 12.41 / 12.00 |
| `halfband_decimate_real` | 2.00 / 1.34 | 1.81 / 1.36 | 1.10 / 0.99 | 7.97 / 8.10 |
| `power_db_q15` | 2.03 / 1.90 | 1.89 / 1.90 | 1.08 / 1.00 | 7.93 / 6.26 |
| `fir_cq15` | 16.63 / 22.50 | 15.70 / 21.53 | 1.06 / 1.05 | 137.61 / 136.77 |
| `fir_decimate_cq15` | 2.58 / 3.22 | 2.42 / 3.06 | 1.06 / 1.05 | 28.11 / 27.47 |
| `fir_interpolate_cq15` | 16.85 / 22.72 | 15.92 / 21.75 | 1.06 / 1.04 | 136.35 / 136.90 |
| `resample_cq15` | 17.37 / 23.19 | 16.37 / 22.16 | 1.06 / 1.05 | 155.40 / 148.57 |
| `fm_mod_cq15` | 2.05 / 2.21 | 1.93 / 2.16 | 1.06 / 1.02 | 8.53 / 8.48 |
| `add_real_q15`, `mul_real_q15`, `scale` | 0.10 / 0.06, 0.10 / 0.09, 0.26 / 0.20 | 0.10 / 0.06, 0.10 / 0.09, 0.26 / 0.18 | 1.05 / 1.06, 1.05 / 1.05, 1.02 / 1.07 | 0.20 / 0.13, 0.66 / 0.81, 0.51 / 0.36 |

After O10 (the records of the branch, CI runs 49275853811 and 49286350211) `agc` is no gap any more (15.46 / 16.50 against 15.36 / 16.55: the fixed figure was the artefact of D3660), `biquad_real_q15` is at 9.07 / 10.58 against 8.18 / 10.20 (1.11 / 1.04), `power_db_q15` at 1.91 / 1.90 against 1.89 / 1.90; the other rows are unchanged, and `fm_mod` (2.17 / 2.17 against 2.06 / 2.13, 1.05 / 1.02) and `scramble_c32_b1` (0.41 / 0.31 against 0.41 / 0.30, 1.02 / 1.05) reach the 5 % on one model. Every one of them is far below its scalar of the run-time build; the remaining gaps are left to a later round.

Not in the tables, and not a cause of the dispatch: the entries that run no dispatched code at all (the protocol and block entries such as `bit_scramble_block` 1.45 / 1.34, `bit_descramble_block` 1.79 / 1.93, `snr_estimate_block` 1.72 / 1.79, `morse_encode_block` 1.19 / 1.21, `frame_decode` 1.24 / 1.01, `squelch_cq15` 1.10 / 1.31): their code is compiled once for baseline x86-64 in the run-time build and for `x86-64-v3` in the fixed one, so the gap is the instruction set of the build, not the boundary of a `target_feature` function; and the kernels of `NOT_ACCELERATED` (`costas*` up to 1.18 / 1.12, `preemph_limit*` up to 1.24, `noise_blank` 0.70 / 1.14, `auto_notch` 0.96 / 1.17), which run the scalar at every level and tie with their `_scalar` entry.

## Analysis

### The vector register moves on `znver3` and `znver4` (`dot_real_scalar`)

The run-time build compiles `dot_real_scalar` for baseline x86-64: two `mulps` for eight products and eight sequential `addss` on the accumulator, with the two-operand code's copies, and at the end of the loop body a `movaps %xmm0,%xmm1` that carries the accumulator into the next iteration. `llvm-mca` 23.1.1 on that loop body (200 iterations, eight samples per iteration):

| Model | as compiled | the move as `pshufd $0xe4,%xmm0,%xmm1` |
| --- | --- | --- |
| `znver2` | 5014 | 5014 |
| `znver3` | 969 (0.61 per sample) | 5015 (3.13) |
| `znver4` | 969 | 5015 |
| `skylake` | 6614 | 6614 |
| `alderlake` | 5014 (3.13) | 5014 |
| `sapphirerapids` | 5014 | 5014 |

The same lost dependency as D942's rule for the general registers ([performance.md](../performance.md#how-the-cycles-are-simulated), `MOVE_CHECK_MODELS` in `xtask/src/mca.rs`): the `znver3` and `znver4` models of `llvm-mca` 23.1.1 eliminate the register move and lose the dependency of the later instructions on it, here of the whole chain of the sum (with `vmovaps` the same: 969). The rule of D942 rewrites only `mov` between general registers as `lea`; vector moves (`movaps`, `movapd`, `movdqa`, `movups`, `movupd`, `movdqu` and their VEX and EVEX forms between registers) are simulated as compiled. So the record is wrong, and the fix is the measurement: the moves between vector registers join the check of D942 on the same two models, written as a copy that the renamer does not eliminate and that depends only on its source (`pshufd $0xe4` for the legacy encoding, `vpshufd $0xe4` for VEX and EVEX, one cycle of latency like `lea`), with the same choice between the form as compiled and the rewritten form (`[rewritten - moves, rewritten]`). Every level simulated on `znver3` or `znver4` can be affected: `avx2`, `avx2-runtime`, `avx512` and `simd128` (Cranelift's code on `znver3`), so every entry of these four levels is measured again in CI (step 2).

### `agc` and `biquad_real_q15` (IRT-1)

D2711 (M13.1, 2026-11-24) compared the code of both builds and found "the same loops up to the register allocation; the excess comes from the simulation". It holds today: the AVX2 function of the run-time build (`vectorize_avx2::<…agc…>`, `run_q15::avx2::__fearless_simd_kernel`) and the fixed `avx2` build have the same instructions (`agc`: 154 `vucomiss`, 108 `vmulss`, 36 `vdivss`, 248 `vmovss` in both; `biquad_real_q15`: 187 `vpmuldq`, 187 `vpaddq`, 37 `vpminsd` / `vpmaxsd` in both); `kernel!` inlines every helper into the function of the level, so no `target_feature` boundary forces a call. They differ in the register allocation and in the moves: the fixed `agc` carries the gain through `vmovaps %xmm10,%xmm14` (an eliminated move on the chain of the recursion), the run-time `biquad_real_q15` has six `vmovdqa` fewer. The first is the artefact above (`agc` at `avx2` 7.41 on `znver3` against 16.55 on `alderlake`, while the `asm!` form that kept the value in the same register took 15.19 / 16.51, D3647). Step 1 confirms both with the simulated units (`SDRK_MCA_DEBUG=2`) and the fixed measurement:

- if the fixed measurement brings both builds together, the cause was the simulation, and what remains is judged on the corrected figures;
- if the run-time build stays slower than its scalar, the cause is in its code (the moves, the spills, the paths of the whole-loop decomposition), and the form is changed until the run-time build is at most as slow as its scalar on both models. Forms to try: the loop state kept in registers across the blocks (`biquad_real_q15`: the four state vectors of a pair; `agc`: the gain), the order of the products so that no copy sits on the chain, the barrier of D3648 (`core::hint::black_box` with its comment) where LLVM's register choice puts a copy on the chain.

### `stereo_encode` and `stereo_encode_rds` (IO9-1)

At `avx2` the encoders run eight lanes, and every sine reads its two table values per lane as scalars and builds the vectors by inserts (`table_points`: sixteen reads and inserts per sine and vector); `sse2`, `sse4.2` and `neon` read one 64-bit pair per lane from `NCO_PAIRS_F32` and unzip (D3644). On `alderlake` the inserts load the shuffle port (port 5), which is why the scalar of baseline x86-64 (scalar loads, no inserts) is faster there. Forms to try at `avx2`, measured on both models:
- the pair table at eight lanes: eight 64-bit reads per sine (`vmovq` / `vmovhps` into two 128-bit halves, or `vpgatherdq` of four pairs per half), one unzip per sine;
- the gathers `vgatherdps` of the two table values (fast on `alderlake`, slow on `znver3`: measured, not assumed);
- two 128-bit halves of the `sse4.2` form inside the `avx2` function, so that the reads of one half overlap the arithmetic of the other;
- the phases `q` as scalars for the reads and as a vector for the fractions, as today.

Target: `avx2-runtime` at most `6.05 / 5.33` (`stereo_encode`) and `8.05 / 8.16` (`stereo_encode_rds`), and the fixed `avx2` build not slower than today and at most its scalar of the level.

## Results

Cycles per sample, `znver3` / `alderlake` (`avx512`: `znver4` / `sapphirerapids`); before: the records of main; after: CI run 49275853811 on 35128623 (every entry at every level, the measurement corrected by D3660) and CI run 49286350211 on f3de6fac (`biquad_real` and `stereo_encode` kernels at `sse2`, `sse4.2`, `avx2`, `avx2-runtime`, `avx512`), merged with `cargo xtask results merge`. Costas `neon` reproduces 86.13 / 54.10.

| Entry | Level | before | after | its scalar at the level | fixed `avx2` after |
| --- | --- | --- | --- | --- | --- |
| `stereo_encode` | `avx2-runtime` | 5.67 / 5.62 | 2.73 / 3.37 | 6.05 / 5.33 | 2.78 / 3.36 |
| `stereo_encode` | `avx2` | 5.66 / 5.51 | 2.78 / 3.36 | 6.39 / 5.92 | |
| `stereo_encode_rds` | `avx2-runtime` | 8.42 / 9.30 | 3.85 / 4.55 | 8.05 / 8.16 | 3.85 / 4.66 |
| `stereo_encode_rds` | `avx2` | 8.41 / 9.16 | 3.85 / 4.66 | 8.80 / 10.03 | |
| `biquad_real_q15` | `avx2-runtime` | 14.38 / 15.84 | 9.07 / 10.58 | 11.12 / 11.16 | 8.18 / 10.20 |
| `biquad_real_q15` | `avx512` | 9.04 / 10.62 | 9.10 / 10.62 | | |
| `agc` | `avx2-runtime` | 15.47 / 16.50 | 15.46 / 16.50 (code unchanged) | 13.26 / 20.23 -> 17.09 / 20.23 (D3660) | 7.41 -> 15.36 / 16.55 (D3660) |
| `qam_soft_bits_qpsk` | `avx2-runtime` | not judged | 0.26 / 0.19 | 0.52 / 0.45 (new) | 0.26 / 0.19 |
| `qam_soft_bits_qam256` | `avx2-runtime` | not judged | 1.75 / 2.28 | 3.74 / 3.85 (new) | 1.74 / 2.27 |
| `qam_soft_bits_qam1024` | `avx2-runtime` | not judged | 3.03 / 2.31 | 4.57 / 4.60 (new) | 3.03 / 2.27 |
| `dot_real_scalar` | `avx2-runtime` | 0.61 / 3.15 | 3.15 / 3.15 (D3660) | | 3.03 / 3.04 |

`sse2` and `sse4.2` are unchanged for the touched entries. The correction D3660 moved 115 records by more than 1 % or added them (the list in D3660); rule 12b reports nine entries of `avx2-runtime` on `znver3` slower than main, every one of them the correction (`agc_scalar` +28.9 %, `stereo_pll_scalar` +24.8 %, `fir_decimate_scalar` +10.9 %, `ddc_scalar` +8.4 %, `quad_demod` +8.0 %, `dot_real_scalar`, `auto_notch` and `auto_notch_scalar` +1.7 %, `equalize` +1.1 %), no code of theirs changed.

## Order and steps

| # | Step | Result |
| --- | --- | --- |
| 0 | This specification; the branch `o10-runtime`, the pull request | done (#273) |
| 1 | (a) the three `_scalar` entries; (b) the two CI steps, the two comments; the analysis of `dot_real_scalar`, `agc` and `biquad_real_q15` with the simulated units | the cause of each, with figures; done |
| 2 | (b) the fix of the measurement (vector register moves), its tests and its documentation; one measurement in CI of every entry at `avx2`, `avx2-runtime`, `avx512` and `simd128`, the three new `_scalar` entries at every level | the corrected records; every change of a gate listed; done |
| 3 | (c) IRT-1 and IO9-1 on the corrected figures: the forms above, measured in CI on both models, the touched entries also at every other level they run at | before → after on both models, against the scalar of the run-time build and against the fixed `avx2` build; done |
| 4 | The bookkeeping: the records from CI, `benches/limits.json` (waivers no longer needed removed, others with the new figures), `cycle_tables.py` and `--check`, the overview page (`verify_cycles_page.py --doc`: 0 differences), docs/backends.md, docs/performance.md, docs/open-items.md, decisions D3660 to D3699, CHANGELOG, this status line | `cargo xtask check` passes; done |
| 5 | Independent review (rule 37); the fixes reviewed again | the maintainer merges |

## Not in O10

- the code of the entries that run no dispatched code (the protocol and block entries above): a separate build per level of the scalar code would be a new design of the dispatch;
- the kernels of `NOT_ACCELERATED`;
- the five `asm!` blocks of IDOC-1;
- contract changes.

## Acceptance

- `qam_soft_bits_qpsk`, `qam_soft_bits_qam256` and `qam_soft_bits_qam1024` are judged by D321 at every level against their `_scalar` entry; IRT-2 closed.
- The fetch of `main` cannot fail a CI step; the comments match the tests.
- The record `dot_real_scalar` at `avx2-runtime` comes from a corrected measurement, documented in performance.md, with its decision; every record the correction changes is measured again in CI.
- Every SIMD entry at `avx2-runtime` at most as slow as its scalar of the run-time build on both models, or an honest `cycle_waiver` with the new figures and the forms tried; IO9-1 and IRT-1 closed where green.
- No switch to the scalar, no `asm!`, nothing loosened or re-pointed, no record edited by hand; every other level unchanged or faster within about 1 %.
- `cargo xtask check` passes; `verify_cycles_page.py --doc` gives 0 differences.
