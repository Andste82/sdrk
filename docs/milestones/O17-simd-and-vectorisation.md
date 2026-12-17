# O17 — the SIMD paths over the new bar and the scalar forms that vectorise

> Plan: the three parts below · Decisions D3950 to D3999 · Open items IO17-n

> **Status: in progress (2026-12-17)**, the maintainer's order of 2026-12-17 to the six points of the review of O16, verbatim "1 behalten; 2 simd verbessern; 3 so lassen erstaml; 4 ausprobieren, wo simd sinn macht: umsetzen; 5 unused code kann weg; 6 ja" ("1 keep; 2 improve the SIMD; 3 leave it for now; 4 try where SIMD makes sense: implement; 5 unused code can go; 6 yes"). Point 1: the runs of lanes of `interleave` and `deinterleave` `C32` stay (IO16-4). Point 3: `equalize*_scalar` keeps the form of O14 for now (IO16-2). Branch `o17`.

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

Not yet.
