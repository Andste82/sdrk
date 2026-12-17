# O17 — the SIMD paths over the new bar and the scalar forms that vectorise

> Plan: the three parts below · Decisions D3950 to D3999 · Open items IO17-n

> **Status: done, awaiting review (2026-12-17)**, the maintainer's order of 2026-12-17 to the six points of the review of O16, verbatim "1 behalten; 2 simd verbessern; 3 so lassen erstaml; 4 ausprobieren, wo simd sinn macht: umsetzen; 5 unused code kann weg; 6 ja" ("1 keep; 2 improve the SIMD; 3 leave it for now; 4 try where SIMD makes sense: implement; 5 unused code can go; 6 yes"). Point 1: the runs of lanes of `interleave` and `deinterleave` `C32` stay (IO16-4). Point 3: `equalize*_scalar` keeps the form of O14 for now (IO16-2). Branch `o17`, pull request #296; D3950 to D3953; IO17-1. Part 1: every SIMD entry of `interleave` and `deinterleave` `C32` at or below its scalar, IO16-3 closed, its waivers removed. Part 2: forms tried for nine kernels, none taken (one trade for the maintainer, IO17-1); the reasons of the others recorded. Part 3: `block::unzip_pairs` removed.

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

Records: CI run 50014951352 (`interleave` and `deinterleave` at every level, head `ad406950`, merged). Experiments: `o17-exp-int-noinline` (CI run 50011901819, `interleave` at `avx2` without `#[inline]`) and `o17-exp-scalar-forms` (CI run 50011932517, the scalar forms of part 2 at every level). Cycles per sample, reference / counter model.

### Part 1: the SIMD paths of `interleave` and `deinterleave` `C32` (D3952)

| Entry | Level | before | now | `_scalar` |
| --- | --- | --- | --- | --- |
| `interleave` | `avx2` | 0.260 / 0.510 | 0.259 / 0.265 | 0.260 / 0.494 |
| `interleave` | `avx2-runtime` | 0.264 / 0.512 | 0.264 / 0.269 | 0.785 / 0.528 |
| `interleave` | `avx512` | 0.198 / 0.1334 | 0.195 / 0.1308 | 0.261 / 0.1324 |
| `deinterleave` | `neon` | 1.054 / 1.118 | 1.037 / 1.048 | 1.038 / 1.047 |
| `deinterleave` | `avx2` | 0.260 / 0.258 | 0.258 / 0.257 | 0.259 / 0.258 |

The other levels are unchanged within 1 % and below their scalar (`sse2`, `sse4.2`: 0.511 / 0.512 against 0.531 / 0.635 for `interleave`, 0.511 / 0.512 against 0.511 / 0.512 for `deinterleave`; `neon` `interleave` 1.017 / 0.830 against 1.036 / 0.904; `simd128` 0.532 / 0.534 and 0.577 / 0.591 against 0.591 / 0.595 and 0.591 / 0.594; `avx512` `deinterleave` 0.198 / 0.134 against 0.260 / 0.258). Where the margin is small, both forms run at the bound of the core model: the stores of `znver3` (0.25 at `avx2`), of `sapphirerapids` (0.125 at `avx512`) and of `cortex-a72` (1.0 for `deinterleave` at `neon`); `deinterleave` at `neon` on `cortex-a76` ties (1.048 against 1.047, 1.05 in the hundredths of the gate). Forms probed and not kept: in D3952.

### Part 2: the scalar forms that vectorise (D3953)

| Kernel | Tried | Taken | Why |
| --- | --- | --- | --- |
| `gauss_noise` `f32`, `C32`, `Q15`, `CQ15` | blocks of 32 draws as affine maps of the state at the start of the block; vectorises at `avx2`, `simd128` (and `neon` for `f32`, `C32`) | no | slower at `sse2` (+20 %), `sse4.2` (+23 %), `avx2-runtime` (+21 %), `neon` (+17 %), `simd128` (+96 %, `Q15` +136 %); faster at `avx512` (-43 %) |
| `oscillate` `C32` | the lookups of a run of 16 lanes apart; vectorises at `neon` | no, IO17-1 | faster at every vectorised level (-22 % to -56 %) but `avx512` +6.7 % / +2.8 %: a trade for the maintainer; the SIMD `oscillate` would then fail rule 12 at `neon` and `simd128` |
| `oscillate` `CQ15` | the same | no | slower at `avx2` (+33 %), `neon` (+23 %), `sse2` (+36 %); no vector loop at `simd128` any more |
| `rotate` `CQ15` | the same | no | `neon` -11 % / -9 %, but `simd128` +93 % / +39 %, `sse2` +43 %, `avx2-runtime` +25 % |
| `stereo_encode` | the same | no | `avx2` -20 %, `simd128` -36 %, but `neon` +13 % and `sse2` / `sse4.2` +22 % on the counter model, `avx2-runtime` +12 % |
| `stereo_encode_rds` | the same | no | slower at every level but `avx512` |
| `quad_demod` `C32`, `CQ15` | — | not possible | the contracts name `libm::atan2f` / `libm::atan2` (a call with branches per sample); another `atan2` is a contract change (rule 24) |
| `rds_shape` | — | not possible | the bits come from a callback inside the loop, in the order of the interface |
| `mul` `C32` | runs of lanes (O16, D3901) | no | the NaN of the other term at `avx512`, 2x slower at `avx2`; not repeated |
| `dot` `CQ15` | runs of lanes (O6e, D3501) | no | slower at `neon`, `simd128` and on the proxy; not repeated |
| `dot_complex` `C32` (`neon`) | — | — | not tried in O17; its NEON path runs there (D3902) |
| `resample` `CQ15`, `resample_real` `Q15`, `fir_interpolate_real` `Q15`, `fir_decimate` `CQ15` | — | — | not tried in O17 (the polyphase and strided loops), IO16-1 |
| `resample` `C32` | — | proven | the order of its `f32` sums (D3904, IO6-9) |

No scalar code changed; `benches/vectorize.json` is unchanged (`cargo xtask vectorize --check` passes). The order names `resample` `C32`, whose entry is proven (D3904); the list of IO16-1 in `benches/vectorize.json` has `dot_complex` `C32` at `neon` in its place.

### Part 3: the code without a user (D3950)

`block::unzip_pairs` and its test removed; rule 27 no longer names it. O16 left no other code without a user.

### Every value that moved by more than 1 %

Against the records of `main` `ef8938e2`: `interleave` at `avx2` ours 0.260 / 0.510 -> 0.259 / 0.265 (-0.5 % / -48.1 %), at `avx512` 0.198 / 0.1334 -> 0.195 / 0.1308 (-1.4 % / -2.0 %); `deinterleave` at `neon` 1.054 / 1.118 -> 1.037 / 1.048 (-1.5 % / -6.3 %); the comparison of `interleave` at `avx2-runtime` (ours at `avx2`) 0.260 / 0.510 -> 0.259 / 0.265. Verdicts: the two rule-12 waivers of IO16-3 removed; no status of `benches/limits.json` changed.
