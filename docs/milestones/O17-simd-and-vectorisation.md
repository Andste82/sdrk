# O17 — the SIMD paths over the new bar and the scalar forms that vectorise

> Plan: the three parts below · Decisions D3950 to D3999 · Open items IO17-n

> **Status: done, awaiting review (2026-12-17)**, the maintainer's order of 2026-12-17 to the six points of the review of O16, verbatim "1 behalten; 2 simd verbessern; 3 so lassen erstaml; 4 ausprobieren, wo simd sinn macht: umsetzen; 5 unused code kann weg; 6 ja" ("1 keep; 2 improve the SIMD; 3 leave it for now; 4 try where SIMD makes sense: implement; 5 unused code can go; 6 yes"). Point 1: the runs of lanes of `interleave` and `deinterleave` `C32` stay (IO16-4). Point 3: `equalize*_scalar` keeps the form of O14 for now (IO16-2). Branch `o17`, pull request #296; D3950 to D3958; IO17-1 to IO17-4. Part 1: every SIMD entry of `interleave` and `deinterleave` `C32` at or below its scalar, IO16-3 closed, its waivers removed; `deinterleave` ties with its scalar at `sse2`, `sse4.2`, `avx2` (the store bound) and on `cortex-a76`, short of the goal "clearly faster" (IO17-3). Part 2: every one of the 19 kernels has a form tried and measured in CI or a proven reason why none is possible; none taken, the trades above 1 % go to the maintainer (IO17-1, IO17-2); IO16-1 stays open. Part 3: `block::unzip_pairs` removed. The maintainer's order of 2026-12-17 on IO17-1 and IO17-2, verbatim "ja, so machen ... die anderen punkte bei denen wir deutlisch schlechter sind, verwefen" ("yes, do it that way ... discard the other points where we are clearly worse"): `oscillate` `C32` and `resample_real` `Q15` take their scalar forms (D3955, D3956), the SIMD `oscillate` at `neon` and `simd128` is rewritten (D3957; `neon` below the new scalar, `simd128` still slower, waived under IO17-4), every other form of IO17-2 is rejected (D3958); IO17-1 and IO17-2 closed; D3955 to D3958, IO17-4. Note of 2026-12-17 (after the round): IO17-4 is closed by D4001; with the NCO tables on by default on wasm32 (D4000) `oscillate` at `simd128` takes 1.92 / 2.56 cycles per sample against `oscillate_scalar` 3.23 / 3.22 (CI run 50090118184), and its `cycle_waiver` is removed.

## Goal

Round O16 made the scalar code (`<kernel>_scalar`) vectorise better, which raised the bar of rule 12 of [rules.md](../rules.md) for some SIMD paths, and left 19 scalar kernels without a vector loop at some level (IO16-1). This round has three parts.

1. **The SIMD paths below the new bar (IO16-3, "simd verbessern").** `interleave` `C32` at `avx2` (0.26 / 0.51 against `interleave_scalar` 0.26 / 0.49), `interleave` `C32` at `avx512` (0.20 / 0.1334 against 0.26 / 0.1324, `sapphirerapids` 1.01, at parity only by the rounding of the gate) and `deinterleave` `C32` at `neon` (1.05 / 1.12 against 1.04 / 1.05): each SIMD path is made clearly faster than its scalar on both models of its level; every other level of these two kernels is checked against the same bar. The `cycle_waiver`s of IO16-3 are removed and IO16-3 is closed. No SIMD path runs the scalar code, and the scalar is not made slower (rule 29).
2. **The scalar kernels that LLVM does not vectorise (IO16-1, "ausprobieren, wo simd sinn macht: umsetzen").** The kernels with an `open` entry naming IO16-1 in `benches/vectorize.json`: `dot` `CQ15`, `dot_complex` `C32` (at `neon`), `fir_decimate` `CQ15`, `fir_interpolate_real` `Q15`, `gauss_noise` `C32`, `CQ15`, `Q15` and `f32`, `mul` `C32`, `oscillate` `C32` and `CQ15`, `quad_demod` `C32` and `CQ15`, `rds_shape`, `resample` `CQ15`, `resample_real` `Q15`, `rotate` `CQ15`, `stereo_encode`, `stereo_encode_rds` (and `resample` `C32`, named by the order; its entry names IO6-9, the order of the `f32` sums of its contract, D3904). For each, forms of the scalar code that LLVM vectorises are really tried and measured in CI. A form that pays at the vectorised levels is taken (rule 28: the vectorised levels decide, the proxy `scalar-a72` and the levels with the vectorizers off are reported); the contracts stay as they are (rule 24), bit-exact where the kernel is bit-exact today, and the accuracy is judged (rule 23). Where nothing pays or a contract forbids the form, the forms tried are recorded with their figures and the proven reason. Per kernel: tried / taken / not possible and why. A SIMD path that then fails rule 12 against a faster scalar is improved in this round where feasible, else it gets an honest `cycle_waiver` and a new item IO17-n.
3. **The code that O16 left without a user ("unused code kann weg").** `block::unzip_pairs` (no user since D3901) is removed, rule 27 of [rules.md](../rules.md) no longer names it; any other code that O16 left unused is removed and named in the result.

## Method

[rules.md](../rules.md) applies, restated for the round:

- The scalar code stays one portable form per kernel (rule 26): no intrinsics, no switch by target or instruction set, `sdrk-core` stays `forbid(unsafe_code)`, no `asm!` (rule 33), no special case by entry name or input class (rule 34). The SIMD paths use intrinsics or `fearless_simd` as `level.rs` describes (rule 31); every SIMD path is tested at its level, bit-exact against the generic code where the kernel is bit-exact, else within its contract.
- The contracts of [kernels.md](../kernels.md) are fixed (rule 24): the sequence of `gauss_noise` (its generator and its chains), the order of the `f32` sums, the bits of the integer kernels, the golden cases. No test, limit, cap or reference is loosened or re-pointed (rule 25).
- Vectorisation is judged by `cargo xtask vectorize --check` and its report; speed by the cycle records, which come only from CI runs of `nightly.yml` with `measure_only` (`-f kernels=<list|all> -f levels=all`), merged with `cargo xtask results merge`; local `llvm-mca` runs are quick probes only.
- A scalar form that vectorises better raises the bar of rule 12; the scalar is never made slower to keep a SIMD path passing, and no SIMD path is switched to the scalar code (rule 29).
- Every value that moves by more than 1 % and every change of a verdict is reported (long lists in a comment of the pull request). Every form tried is recorded with its figures, also when it is not taken. Experiment branches, where needed, are named `o17-exp-*` and listed in the result.

## Steps

1. This specification.
2. Part 3: `block::unzip_pairs` and any other code without a user since O16 removed; rule 27 adjusted.
3. Part 1: the SIMD paths of `interleave` and `deinterleave` `C32` at `avx2`, `avx512` and `neon`, probed locally with `llvm-mca`, measured in CI.
4. Part 2: per kernel the forms that LLVM vectorises (`cargo xtask vectorize`), the tests of the kernel, the forms measured in CI at every level; the forms that pay taken.
5. The CI run of record, the records merged, `benches/limits.json` (statuses, waivers), `benches/vectorize.json` and its record, the cycle tables (`python3 benches/cycle_tables.py`, `--check`), the overview page checked (`benches/cycles_page.py`, `benches/verify_cycles_page.py`, no difference), decisions, open items, the changelog and the result in this file.

## Result

Records: CI run 50014951352 (`interleave` and `deinterleave` at every level, head `ad406950`, merged). Experiments: `o17-exp-int-noinline` (CI run 50011901819, `interleave` at `avx2` without `#[inline]`), `o17-exp-scalar-forms` (CI run 50011932517, the first scalar forms of part 2 at every level) and `o17-exp-forms2` (CI run 50021949250, the second, after the review of the pull request). Cycles per sample, reference / counter model.

### Part 1: the SIMD paths of `interleave` and `deinterleave` `C32` (D3952)

| Entry | Level | before | now | `_scalar` |
| --- | --- | --- | --- | --- |
| `interleave` | `avx2` | 0.260 / 0.510 | 0.259 / 0.265 | 0.260 / 0.494 |
| `interleave` | `avx2-runtime` | 0.264 / 0.512 | 0.264 / 0.269 | 0.785 / 0.528 |
| `interleave` | `avx512` | 0.198 / 0.1334 | 0.195 / 0.1308 | 0.261 / 0.1324 |
| `deinterleave` | `neon` | 1.054 / 1.118 | 1.037 / 1.048 | 1.038 / 1.047 |
| `deinterleave` | `avx2` | 0.260 / 0.258 | 0.258 / 0.257 | 0.259 / 0.258 |

The other levels are unchanged within 1 % and below their scalar (`sse2`, `sse4.2`: 0.511 / 0.512 against 0.531 / 0.635 for `interleave`, 0.511 / 0.512 against 0.511 / 0.512 for `deinterleave`; `neon` `interleave` 1.017 / 0.830 against 1.036 / 0.904; `simd128` 0.532 / 0.534 and 0.577 / 0.591 against 0.591 / 0.595 and 0.591 / 0.594; `avx512` `deinterleave` 0.198 / 0.134 against 0.260 / 0.258). Where the margin is small, both forms run at the bound of the core model: the stores of `znver3` (0.25 at `avx2`), of `sapphirerapids` (0.125 at `avx512`) and of `cortex-a72` (1.0 for `deinterleave` at `neon`); `deinterleave` at `neon` on `cortex-a76` ties (1.048 against 1.047, 1.05 in the hundredths of the gate). The goal "clearly faster" is therefore not met for `deinterleave` at `sse2`, `sse4.2`, `avx2` (ties at the store bound) and at `neon` on `cortex-a76`; `interleave` `CQ15` at `avx512` on `sapphirerapids` (0.1336 against 0.1320, unchanged since O16) ties the same way. Rule 12 holds for all; they stay open as IO17-3. At `neon` the steps of sixteen samples send calls of 4 to 15 samples to the scalar copy too (before: below 4). Forms probed and not kept: in D3952.

### Part 2: the scalar forms that vectorise (D3953, D3954)

Ours of the `_scalar` entries against `main`, reference / counter model, at the vectorised levels (the proxy `scalar-a72` reported). Every form keeps the bits. "Trade" means gains and losses above 1 % at the vectorised levels: for the maintainer (rule 28).

| Kernel | Form tried (CI run) | Figures | Taken |
| --- | --- | --- | --- |
| `gauss_noise` `f32`, `C32` | blocks of 32 draws as affine maps of the state at the start of the block (50011932517) | `sse2` +20 % / +9 %, `sse4.2` +23 % / +12 %, `avx2` -1 % / -8 %, `avx2-runtime` +21 % / +7 %, `avx512` -43 % / -58 %, `neon` +17 % / +11 %, `simd128` +96 % / +106 %; proxy +29 % / +18 % (`C32` the same within 1 %) | no, rejected by the maintainer (D3958) |
| `gauss_noise` `Q15` | the same | `sse2`, `sse4.2` +21 % / +18 %, `avx2` +46 % / +33 %, `avx2-runtime` +18 % / +10 %, `avx512` -54 % / -35 %, `neon` +34 % / +14 %, `simd128` +136 % / +265 % | no, rejected by the maintainer (D3958) |
| `gauss_noise` `CQ15` | the same | no cycle entry (the kernel is not in the benchmark set) | no, with `Q15` |
| `oscillate` `C32` | the lookups of a run of 16 lanes apart (50011932517) | `sse2` -49 % / -34 %, `sse4.2` -36 % / -35 %, `avx2` -36 % / -22 %, `avx2-runtime` -43 % / -56 %, `avx512` +7 % / +3 %, `neon` -3 % / -36 %, `simd128` -39 % / -45 %; proxy +45 % / +53 % | yes, by the maintainer's order (D3955) |
| `oscillate` `CQ15` | the same | `sse2` +36 % / +10 %, `sse4.2` -20 % / -10 %, `avx2` +32 % / +3 %, `avx2-runtime` +21 % / +26 %, `avx512` -1 % / -26 %, `neon` +23 % / +15 %, `simd128` +29 % / -0 %; proxy +115 % / +88 % | no, rejected by the maintainer (D3958) |
| `rotate` `CQ15` | the same | `sse2` +43 % / +39 %, `sse4.2` -20 % / -23 %, `avx2` +6 % / +5 %, `avx2-runtime` +25 % / +26 %, `avx512` -7 % / -18 %, `neon` -11 % / -9 %, `simd128` +93 % / +39 %; proxy +62 % / +54 % | no, rejected by the maintainer (D3958) |
| `stereo_encode` | the same | `sse2` -1 % / +21 %, `sse4.2` -2 % / +23 %, `avx2` -20 % / -19 %, `avx2-runtime` +12 % / +12 %, `avx512` -35 % / +2 %, `neon` +3 % / +13 %, `simd128` -36 % / -19 %; proxy +30 % / +39 % | no, rejected by the maintainer (D3958) |
| `stereo_encode_rds` | the same | `sse2` +89 % / +116 %, `sse4.2` +119 % / +162 %, `avx2` +36 % / +9 %, `avx2-runtime` +97 % / +76 %, `avx512` -32 % / -7 %, `neon` +25 % / +72 %, `simd128` +36 % / +34 %; proxy +77 % / +86 % | no, rejected by the maintainer (D3958) |
| `resample_real` `Q15` | the strided branches as dot products per output: chunks of 32 taps gathered in reverse, each output an exact `i64` sum of a chunk with its consecutive samples (50021949250) | `sse2`, `sse4.2` +11 % / -18 %, `avx2` -14 % / -18 %, `avx2-runtime` +7 % / +9 %, `avx512` -18 % / -38 %, `neon` -13 % / -7 %, `simd128` -7 % / -11 %; proxy +31 % / +6 % | yes, by the maintainer's order (D3956) |
| `resample` `CQ15` | the same | `sse2`, `sse4.2` -2 % / -15 %, `avx2` +65 % / +91 %, `avx2-runtime` +4 % / +5 %, `avx512` +65 % / +60 %, `neon` +15 % / +3 %, `simd128` +8 % / +21 %; proxy +14 % / +3 % | no, slower at most levels |
| `fir_interpolate_real` `Q15` | each output of a group the dot product of the contiguous branch taps with its window read backwards (50021949250) | `sse2`, `sse4.2` +34 % / +19 %, `avx2` +22 % / +8 %, `avx2-runtime` +16 % / +42 %, `avx512` +116 % / +37 %, `neon` -21 % / -22 %, `simd128` +533 % / +627 %; proxy +177 % / +173 % (`fir_interpolate` `CQ15`, the same groups: `neon` -27 % / -36 %, `avx2` -3 % / -12 %, else +5 % to +149 %) | no, slower at most levels |
| `fir_decimate` `CQ15` | the generic groups with the dot products of `resample_real` instead of its exact lanes and groups of seven (50021949250) | `sse2`, `sse4.2` +8 % / +16 %, `avx2` +6 % / +15 %, `avx2-runtime` +7 % / +12 %, `avx512` +74 % / +39 %, `neon` +166 % / +121 %, `simd128` +65 % / +8 %; proxy -3 % / -11 % | no, slower at every vectorised level |
| `dot` `CQ15` | two plain `i64` sums instead of the blocks of two samples (50021949250; the runs of lanes of D3501 before) | `sse2` +8 % / -17 %, `sse4.2` -33 % / -0 %, `avx2` -51 % / -57 %, `avx2-runtime` -13 % / -1 %, `avx512` -46 % / -55 %, `neon` -7 % / -7 %, `simd128` +229 % / +179 %; proxy +1 % / +29 % | no, rejected by the maintainer (D3958) |
| `mul` `C32` | groups of 16 samples, components and products in planar arrays (50021949250; the runs of lanes of D3901 before) | `sse2` +5 % / +39 %, `sse4.2` -0 % / -4 %, `avx2` -1 % / -2 %, `avx2-runtime` +87 % / -2 %, `avx512` +5 % / +3 %, `neon` -9 % / -0 %, `simd128` +20 % / +14 %; proxy +9 % / +19 % | no, rejected by the maintainer (D3958) |
| `dot_complex` `C32` (`neon`) | the components of a pass apart (planar) before the products (50021949250) | 0.0 % at every vectorised level (the same code); proxy +3 % / -4 % | no, no effect |
| `quad_demod` `C32`, `CQ15` | — | the contracts name `libm::atan2f` / `libm::atan2` (a call with branches per sample); another `atan2` is a contract change (rule 24) | not possible |
| `rds_shape` | — | the bits come from a callback inside the loop, in the order of the interface | not possible |
| `resample` `C32` | — | the order of its `f32` sums (D3904, IO6-9) | proven |

`cargo xtask vectorize` of `o17-exp-forms2` (`avx2` / `neon` / `simd128`): the forms of `dot` `CQ15` and `fir_interpolate_real` `Q15` vectorise at all three, that of `mul` `C32` at `simd128` only; `resample` `CQ15`, `resample_real` `Q15` (the loop of a chunk of 32 is unrolled before the loop vectorizer), `fir_decimate` `CQ15` and `dot_complex` `C32` keep SLP trees only. 

Before the maintainer's order on IO17-1 and IO17-2 no scalar code had changed. The order names `resample` `C32`, whose entry is proven (D3904); the list of IO16-1 in `benches/vectorize.json` has `dot_complex` `C32` at `neon` in its place, so both are listed. IO16-1 stays open: no form vectorises without a loss above 1 % at some vectorised level.

### The maintainer's order on IO17-1 and IO17-2 (D3955 to D3958)

The order of 2026-12-17, verbatim "ja, so machen ... die anderen punkte bei denen wir deutlisch schlechter sind, verwefen" ("yes, do it that way ... discard the other points where we are clearly worse"): take the forms of `oscillate` `C32` and `resample_real` `Q15`, improve the SIMD paths that then fail rule 12, reject every other form of IO17-2 (they stay recorded above with their figures), keep the contract of `quad_demod`. Records: CI run 50054416092 (`oscillate`, `resample_real` at every level, head `63db3f68`, merged). Cycles per sample, reference / counter model, against the records of `main`.

| Entry | Level | `main` | now | change |
| --- | --- | --- | --- | --- |
| `oscillate_scalar` | `sse2` | 7.75 / 6.33 | 3.96 / 4.21 | -48.9 % / -33.5 % |
| `oscillate_scalar` | `sse4.2` | 5.43 / 5.21 | 3.46 / 3.36 | -36.3 % / -35.4 % |
| `oscillate_scalar` | `avx2` | 2.79 / 3.41 | 1.79 / 2.65 | -35.9 % / -22.1 % |
| `oscillate_scalar` | `avx2-runtime` | 4.41 / 5.64 | 2.52 / 2.46 | -42.9 % / -56.3 % |
| `oscillate_scalar` | `avx512` | 0.799 / 1.155 | 0.853 / 1.187 | +6.7 % / +2.8 % (accepted) |
| `oscillate_scalar` | `neon` | 7.33 / 8.55 | 7.09 / 5.46 | -3.4 % / -36.2 % |
| `oscillate_scalar` | `simd128` | 5.27 / 5.85 | 3.23 / 3.22 | -38.8 % / -45.1 % |
| `oscillate` | `neon` | 7.31 / 3.79 | 5.31 / 3.55 | -27.4 % / -6.4 % |
| `oscillate` | `simd128` | 4.29 / 4.34 | 3.55 / 3.45 | -17.3 % / -20.3 % |
| `resample_real_q15_scalar` | `sse2`, `sse4.2` | 93.75 / 133.37 | 103.66 / 109.29 | +10.6 % / -18.1 % (accepted) |
| `resample_real_q15_scalar` | `avx2` | 85.42 / 83.59 | 73.35 / 68.23 | -14.1 % / -18.4 % |
| `resample_real_q15_scalar` | `avx2-runtime` | 86.37 / 83.96 | 92.62 / 91.35 | +7.2 % / +8.8 % (accepted) |
| `resample_real_q15_scalar` | `avx512` | 67.38 / 87.42 | 55.56 / 54.34 | -17.5 % / -37.8 % |
| `resample_real_q15_scalar` | `neon` | 116.46 / 102.65 | 101.37 / 95.26 | -13.0 % / -7.2 % |
| `resample_real_q15_scalar` | `simd128` | 159.52 / 152.51 | 148.72 / 135.51 | -6.8 % / -11.1 % |

Reported only (rule 28): `oscillate_scalar` at `avx2-novec` 4.19 / 5.13 -> 6.27 / 7.17 (+49.7 % / +39.8 %), at `neon-novec` and on the proxy `scalar-a72` 7.33 / 8.55 -> 10.66 / 13.06 (+45.4 % / +52.8 %); `resample_real_q15_scalar` at `avx2-novec` 86.36 / 83.96 -> 92.62 / 91.28 (+7.2 % / +8.7 %), at `neon-novec` and on `scalar-a72` 117.1 / 104.2 -> 153.7 / 110.1 (+31.3 % / +5.7 %).

Rule 12 with the new scalars. `oscillate`, SIMD against `oscillate_scalar`: `sse2` 3.09 / 3.02 against 3.96 / 4.21, `sse4.2` 3.07 / 3.29 against 3.46 / 3.36, `avx2` 1.41 / 1.75 against 1.79 / 2.65, `avx2-runtime` 1.41 / 1.75 against 2.52 / 2.46, `avx512` 0.653 / 1.116 against 0.853 / 1.187, `neon` 5.31 / 3.55 against 7.09 / 5.46 (the new path: the pairs `(C, S)` of `NCO_PAIRS_F32` from the 64-bit halves of the phases, two unzips, the scalar's expressions planar, `st2`), `simd128` 3.55 / 3.45 against 3.23 / 3.22: slower, waived under the new open item IO17-4 (the new path reads the offsets of the lanes from the phases in general-purpose registers; every form tried compiled to the scalar's own native code or was slower, D3957). `oscillate` `CQ15` is unchanged at every level. `resample_real` `Q15`: the SIMD path is unchanged and 0.17 to 0.34 of the new scalar at every level.

The form of `resample_real` `Q15` is chosen by a property of the sample type (`FbMac::BRANCH_DOTS`, `Q15` alone; `CQ15` lost with it, D3954). `cargo xtask vectorize --check`: `oscillate` `C32` vectorises at every level now, its `open` entry at `neon` is removed; `resample_real` `Q15` keeps SLP trees only and its entries (IO16-1). The other forms of IO17-2 are rejected (D3958): `gauss_noise` (all four types), `oscillate` `CQ15`, `rotate` `CQ15`, `stereo_encode`, `stereo_encode_rds`, `dot` `CQ15`, `mul` `C32`; `quad_demod` keeps its contract. IO17-1 and IO17-2 are closed; IO16-1 stays open for the kernels whose forms were rejected or that keep SLP trees only.

### Part 3: the code without a user (D3950)

`block::unzip_pairs` and its test removed; rule 27 no longer names it. O16 left no other code without a user.

### Every value that moved by more than 1 %

Against the records of `main` `ef8938e2`: `interleave` at `avx2` ours 0.260 / 0.510 -> 0.259 / 0.265 (-0.5 % / -48.1 %), at `avx512` 0.198 / 0.1334 -> 0.195 / 0.1308 (-1.4 % / -2.0 %); `deinterleave` at `neon` 1.054 / 1.118 -> 1.037 / 1.048 (-1.5 % / -6.3 %); `interleave` at `avx2-runtime` ours 0.264 / 0.512 -> 0.264 / 0.269 (-0.0 % / -47.5 %), and its comparison (ours at `avx2`) 0.260 / 0.510 -> 0.259 / 0.265. Verdicts: the two rule-12 waivers of IO16-3 removed; no status of `benches/limits.json` changed.

CI run 50054416092 (D3955 to D3957), ours: every value of the table of the maintainer's order above and the reported levels below it; no other entry of `oscillate` or `resample_real` moved (`oscillate` and `oscillate_cq15` at `sse2`, `sse4.2`, `avx2`, `avx2-runtime`, `avx512`, the `CQ15` entries at every level, `resample_real` `f32` and its scalar, and `resample_real_q15` itself at every level within 0.0 %). Comparisons that are our own code and so moved with it: `resample_real_q15` at `sse2`, `sse4.2`, `avx2`, `avx512`, `neon`, `simd128` (its comparison is `resample_real_q15_scalar`, the values above), `oscillate` at `simd128` (`oscillate_scalar`, 5.27 / 5.85 -> 3.23 / 3.22), `oscillate_scalar` and `resample_real_q15_scalar` at `avx2-runtime`, `avx2-novec` and `neon-novec` (the scalar of `avx2` / `neon`). Verdicts: `oscillate` at `simd128` now fails rule 12 against the faster scalar and carries a `cycle_waiver` (IO17-4); `oscillate` at `neon` passes it again (0.75 / 0.65); the report of rule 12b names `resample_real_q15_scalar` at `avx2-runtime` (+7.2 % / +8.8 % against `main`, accepted by the order); no status of `benches/limits.json` changed.
