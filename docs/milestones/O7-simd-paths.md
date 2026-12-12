# O7 — SIMD paths faster than their scalar again

> Plan: [O6e](O6e-remaining-forms.md) (the close of the O6 series, D3519: the list handed to this round) · Open items it works on: IO6-8, IO6-12, IO6c-3, IO6c-5, IO6c-7 (a), IO6d-1, IO6e-10, I30-4 ([open-items.md](../open-items.md))

> **Status: done (2026-12-12)**, the maintainer's decisions of 2026-12-12 in D3539 (IO7-5 and IO7-7 accepted, IO7-1 and IO7-6 kept for a later round, IO7-8 for `equalize*` a round of its own); the maintainer's go of 2026-12-11 ("#254 mergen und O7 starten"). Step 1 (D3520, CI run 48847566341, the [baseline](#baseline-step-1-d3520) below); steps 2 and 3 (D3521 to D3530, CI runs 48862879722 and 48866361426): 11 SIMD variants pass D321 on both models and lost their waivers, 9 keep them with IO7-1 to IO7-4; step 4 (D3531, CI runs 48876628021, 48891738110 and 48898158115): `QamDecide::Qam64` removed, the 16-QAM decision of `equalize` written out as comparisons with exact thresholds, three models 0.44 % to 1.19 % slower than main (IO7-5); step 5 (D3532): the complete measurement of CI run 48876628021 with the records of the final `equalize` form, the [results](#results-steps-2-to-5) below. After the review of PR #255 (D3533 to D3538, CI run 48925631794): the seven variants not attempted before got SIMD forms; `biquad_cq15` at `simd128`, the three conversions and `qam_soft_bits_qam16` at `neon` pass and lost their waivers, `biquad_real_q15` at `neon` and `simd128` is faster than before but still slower than its scalar on a model (IO7-6); IO7-2 to IO7-4 closed; the `mag_sq` `avx512` trade is IO7-7. 16 of 20 variants pass. Decision numbers D3520 to D3569, open items IO7-1 to IO7-7. No seeds.

## Goal

Rounds O6b to O6e made the scalar code portable, fast on the microcontroller proxy `scalar-a72` and well vectorised again. As a consequence some hand-written SIMD paths are now slower than the vectorised scalar code of their own level (the gate D321), or tie with it. Each of them carries a `cycle_waiver` naming an open item — and a waiver means the work is done later (the maintainer). O7 does that work: **every SIMD path of the list below faster than its scalar on both models of its level**, with real SIMD code. In addition the 16-QAM decision of `equalize_qam16` gets an explicit form in its SIMD paths, so that the dead variant `QamDecide::Qam64` can go (IO6-12, option B of 2026-12-11).

## Rules

- **Real SIMD code** in the SIMD backend (`crates/backends/sdrk-backend-simd`), per level. **Forbidden**: switching a SIMD entry to the scalar code, or making the scalar code slower so that the gate passes; never touch the scalar forms of O6c to O6e for this purpose.
- **Normal code over `asm!`** (the maintainer, 2026-12-08): intrinsics only; no new `asm!`, even if it measures slightly faster.
- Contracts unchanged: bit-exactness with the scalar, the exact `Q15` sums, rounding with saturation, every accuracy bound; never loosen a test, limit, bound or guard; no special cases by input class or entry name; no re-pointed references.
- Speed is cycles per sample on both models of each level (llvm-mca 23.1.1 with D942 + D3353; `simd128` through wasmtime / Cranelift as in O4), measured in CI. The target per entry: faster than its scalar on both models (D321) and, where the entry is judged against a library, the release limit kept or reached.
- If a path cannot beat its scalar on one model after an honest attempt, keep the best real SIMD form, report the cause and leave the waiver with an open item (IO7-n) for the maintainer — never a switch.
- Every kernel named with its variant (`kernel_scalar`, `kernel` + level) in the reports and the PR body; an independent review before the merge.

## Scope

Figures are those of the waivers on main (5086651a), SIMD against scalar, cycles per sample, reference / counter model; step 1 measures all of them again on main first, because several were taken before O6c to O6e changed the scalar code.

| # | Open item | SIMD variant | Waiver figures |
| --- | --- | --- | --- |
| 1 | IO6-8 | `biquad_cq15` simd128 | 30.61 / 44.30 against 20.91 / 22.28 |
| 2 | IO6-8 | `biquad_real_q15` simd128 | 26.83 / 44.26 against 11.14 / 12.20 |
| 3 | IO6-8 | `gauss_noise_q15` simd128 | 9.68 / 11.27 against 13.03 / 10.81 |
| 4 | IO6-8 | `mag_q15` simd128 | 3.40 / 2.90 against 2.51 / 2.47 |
| 5 | IO6-8 | `rotate_cq15` simd128 | 7.56 / 6.18 against 7.03 / 8.65 |
| 6 | IO6c-3 | `mag_sq` avx512 | 0.29 / 0.16 against 0.25 / 1.14 |
| 7 | IO6c-3 | `convert_cq15_cu8` neon | 0.61 / 0.61 against 0.66 / 0.59 |
| 8 | IO6c-5 | `biquad_real_q15` neon | 14.22 / 12.90 against 13.09 / 12.08 |
| 9 | IO6c-7 (a) | `qam_soft_bits_qam16` neon | 3.04 / 2.03 against 3.03 / 2.03 (per symbol) |
| 10 | IO6d-1 | `add_cq15` sse2, sse4.2 | 0.26 / 0.28 against 0.26 / 0.26 |
| 11 | IO6d-1 | `add_cq15` avx2 | 0.19 / 0.13 against 0.20 / 0.11 |
| 12 | IO6d-1 | `add_cq15` neon | 0.70 / 0.70 against 0.65 / 0.68 |
| 13 | IO6d-1 | `add_real_q15` neon | 0.35 / 0.35 against 0.34 / 0.36 |
| 14 | IO6d-1 | `deinterleave_cq15` simd128 | 0.51 / 0.52 against 0.52 / 0.45 |
| 15 | IO6e-10 | `convert_cs16` neon, sse4.2 | 1.35 / 1.08 against 1.32 / 1.19; 0.53 / 0.54 against 0.53 / 0.53 |
| 16 | IO6e-10 | `convert_real_rs16` neon, sse4.2 | 0.69 / 0.56 against 0.68 / 0.62; 0.27 / 0.28 against 0.28 / 0.27 |
| 17 | I30-4 | `mag_q15` neon | a tie, 9.95 / 9.94 (1.001) |
| 18 | IO6-12 | `equalize_qam16` sse4.2, avx2, avx512, neon, simd128 | today fast only through the dead variant `QamDecide::Qam64` (D1525, D3467: without it +3.9 % to +9.3 %); target: the variant removed, the 16-QAM decision written explicitly in the SIMD paths, no entry slower than main |

## Not in O7

The scalar code (its forms are decided in O6c to O6e); IO6-13 (the embedded round); contract changes; SIMD entries that pass the gate today (unless a change of this round touches them, then they must not get slower); the restructuring of the project.

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Measure every entry of the scope on main in CI (both models, the SIMD path and its scalar) | the true baseline; entries that pass already are reported and their waivers removed |
| 2 | Items 1 to 9 and 17: analyse each path (llvm-mca of the hot loop, for `simd128` the Cranelift code), write the SIMD form, measure | per variant: SIMD before → now, scalar, ratio, gate |
| 3 | Items 10 to 16: the short element-wise paths (likely the same remedy as the scalar's runs of lanes: wider blocks, fewer shuffles) | as step 2 |
| 4 | Item 18: the explicit 16-QAM decision in the SIMD paths of `equalize_qam16`, then `QamDecide::Qam64` removed | `equalize_qam16` at every level and `equalize_qam16_scalar` not slower than main |
| 5 | One full measurement; records, `benches/limits.json` (waivers removed where the gate passes), docs, the overview page, decisions, open items | `cargo xtask check` passes, `verify_cycles_page.py --doc` 0 differences |
| 6 | Independent review; PR | the maintainer merges |

## Acceptance

- every SIMD variant of the scope faster than its scalar on both models, its waiver removed — or the best real SIMD form kept with its cause and an open item;
- no switch to the scalar code, no new `asm!`, no scalar form changed, nothing loosened;
- `QamDecide::Qam64` removed with `equalize_qam16` not slower than main at any level.

## Baseline (step 1, D3520)

CI run 48847566341 on main 8292c388 (`measure_only`, the 14 kernels of the scope at `sse2`, `sse4.2`, `avx2`, `avx512`, `neon` and `simd128`; the reproduction of `costas` at `neon`, 86.13 / 54.10, passed). Cycles per sample (per symbol for `qam_soft_bits_qam16`), reference model / counter-model; the ratio is SIMD / scalar; the gate D321 compares the two decimals of the tables. All 384 records of the run are within 0.5 % of the committed records.

| # | SIMD variant | Models | SIMD (cycles) | Scalar (cycles) | Ratio | Gate D321 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `biquad_cq15` simd128 | `znver3` / `alderlake` | 30.61 / 44.30 | 22.21 / 22.31 | 1.38 / 1.99 | fails |
| 2 | `biquad_real_q15` simd128 | `znver3` / `alderlake` | 26.83 / 44.26 | 12.15 / 12.66 | 2.21 / 3.50 | fails |
| 3 | `gauss_noise_q15` simd128 | `znver3` / `alderlake` | 9.68 / 11.27 | 13.03 / 10.81 | 0.74 / 1.04 | fails |
| 4 | `mag_q15` simd128 | `znver3` / `alderlake` | 3.40 / 2.90 | 2.51 / 2.47 | 1.36 / 1.17 | fails |
| 5 | `rotate_cq15` simd128 | `znver3` / `alderlake` | 7.56 / 6.18 | 7.03 / 8.65 | 1.08 / 0.71 | fails |
| 6 | `mag_sq` avx512 | `znver4` / `sapphirerapids` | 0.29 / 0.16 | 0.25 / 1.14 | 1.14 / 0.14 | fails |
| 7 | `convert_cq15_cu8` neon | `cortex-a72` / `cortex-a76` | 0.61 / 0.61 | 0.66 / 0.59 | 0.92 / 1.03 | fails |
| 8 | `biquad_real_q15` neon | `cortex-a72` / `cortex-a76` | 14.22 / 12.90 | 13.09 / 12.08 | 1.09 / 1.07 | fails |
| 9 | `qam_soft_bits_qam16` neon | `cortex-a72` / `cortex-a76` | 3.04 / 2.03 | 3.03 / 2.03 | 1.00 / 1.00 | fails |
| 10 | `add_cq15` sse2 | `skylake` / `znver2` | 0.26 / 0.28 | 0.26 / 0.26 | 0.98 / 1.07 | fails |
| 10 | `add_cq15` sse4.2 | `skylake` / `znver2` | 0.26 / 0.28 | 0.26 / 0.26 | 0.98 / 1.07 | fails |
| 11 | `add_cq15` avx2 | `znver3` / `alderlake` | 0.19 / 0.13 | 0.20 / 0.11 | 0.98 / 1.16 | fails |
| 12 | `add_cq15` neon | `cortex-a72` / `cortex-a76` | 0.70 / 0.70 | 0.65 / 0.68 | 1.06 / 1.02 | fails |
| 13 | `add_real_q15` neon | `cortex-a72` / `cortex-a76` | 0.35 / 0.35 | 0.34 / 0.36 | 1.03 / 0.96 | fails |
| 14 | `deinterleave_cq15` simd128 | `znver3` / `alderlake` | 0.51 / 0.52 | 0.52 / 0.45 | 0.99 / 1.15 | fails |
| 15 | `convert_cs16` neon | `cortex-a72` / `cortex-a76` | 1.35 / 1.08 | 1.32 / 1.19 | 1.02 / 0.91 | fails |
| 15 | `convert_cs16` sse4.2 | `skylake` / `znver2` | 0.53 / 0.54 | 0.53 / 0.53 | 1.00 / 1.02 | fails |
| 16 | `convert_real_rs16` neon | `cortex-a72` / `cortex-a76` | 0.69 / 0.56 | 0.68 / 0.62 | 1.02 / 0.91 | fails |
| 16 | `convert_real_rs16` sse4.2 | `skylake` / `znver2` | 0.27 / 0.28 | 0.28 / 0.27 | 0.99 / 1.01 | fails |
| 17 | `mag_q15` neon | `cortex-a72` / `cortex-a76` | 9.91 / 3.79 | 9.88 / 4.07 | 1.00 / 0.93 | fails |

Item 18, `equalize_qam16` (the figures that no entry may exceed after `QamDecide::Qam64` is removed; SIMD entry / scalar entry of the level, both judged against GNU Radio):

| Level | Models | `equalize_qam16` (cycles) | `equalize_qam16_scalar` (cycles) |
| --- | --- | --- | --- |
| sse2 | `skylake` / `znver2` | 190.78 / 183.76 | 190.78 / 183.76 |
| sse4.2 | `skylake` / `znver2` | 148.44 / 153.33 | 148.44 / 153.33 |
| avx2 | `znver3` / `alderlake` | 131.02 / 123.59 | 131.02 / 123.59 |
| avx512 | `znver4` / `sapphirerapids` | 117.95 / 122.42 | 117.95 / 122.42 |
| neon | `cortex-a72` / `cortex-a76` | 229.29 / 190.02 | 229.29 / 190.02 |
| simd128 | `znver3` / `alderlake` | 128.30 / 115.55 | 128.30 / 115.55 |

Remarks: the figures of the waivers are those of this run except the scalar sides of items 1 and 2 (the waivers name 20.91 / 22.28 and 11.14 / 12.20 from before O6c to O6e) and item 17 (the waiver names 9.95 / 9.94 as the `cortex-a72` pair; the run gives 9.91 / 9.88 on `cortex-a72` and 3.79 / 4.07 on `cortex-a76`); the texts are rewritten with the final figures in step 5. Item 9 fails by the hundredths of the reference model alone (3.04 against 3.03).

## Results (steps 2 to 5)

The complete measurement of CI run 48925631794 (the head after the review of PR #255, all levels, D3538); `equalize` from CI run 48891738110 (D3532), unchanged since. Cycles per sample (per symbol for `qam_soft_bits_qam16`), reference model / counter-model of the level; the ratio is SIMD / scalar; the gate D321 compares the two decimals.

| # | SIMD variant | SIMD before (cycles) | SIMD now (cycles) | Scalar (cycles) | Ratio now | Gate D321 | Waiver |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `biquad_cq15` simd128 | 30.61 / 44.30 | 15.03 / 17.60 | 22.21 / 22.31 | 0.68 / 0.79 | passes | removed (D3533) |
| 2 | `biquad_real_q15` simd128 | 26.83 / 44.26 | 11.08 / 15.11 | 12.15 / 12.66 | 0.91 / 1.19 | fails | kept, IO7-6 (D3533) |
| 3 | `gauss_noise_q15` simd128 | 9.68 / 11.27 | 9.68 / 10.58 | 13.03 / 10.81 | 0.74 / 0.98 | passes | removed (D3528) |
| 4 | `mag_q15` simd128 | 3.40 / 2.90 | 1.91 / 1.52 | 2.51 / 2.47 | 0.76 / 0.62 | passes | removed (D3524) |
| 5 | `rotate_cq15` simd128 | 7.56 / 6.18 | 4.75 / 4.59 | 7.03 / 8.65 | 0.68 / 0.53 | passes | removed (D3527) |
| 6 | `mag_sq` avx512 | 0.29 / 0.16 | 0.22 / 0.29 | 0.25 / 1.14 | 0.86 / 0.25 | passes | removed (D3523) |
| 7 | `convert_cq15_cu8` neon | 0.61 / 0.61 | 0.55 / 0.52 | 0.66 / 0.59 | 0.83 / 0.88 | passes | removed (D3535) |
| 8 | `biquad_real_q15` neon | 14.22 / 12.90 | 13.34 / 12.52 | 13.09 / 12.08 | 1.02 / 1.04 | fails | kept, IO7-6 (D3534) |
| 9 | `qam_soft_bits_qam16` neon | 3.04 / 2.03 | 2.78 / 1.89 | 3.03 / 2.03 | 0.92 / 0.93 | passes | removed (D3537) |
| 10 | `add_cq15` sse2 | 0.26 / 0.28 | 0.25 / 0.26 | 0.26 / 0.26 | 0.98 / 1.00 | passes | removed (D3526) |
| 10 | `add_cq15` sse4.2 | 0.26 / 0.28 | 0.25 / 0.26 | 0.26 / 0.26 | 0.98 / 1.00 | passes | removed (D3526) |
| 11 | `add_cq15` avx2 | 0.19 / 0.13 | 0.19 / 0.11 | 0.20 / 0.11 | 0.97 / 0.97 | passes | removed (D3526) |
| 12 | `add_cq15` neon | 0.70 / 0.70 | 0.70 / 0.70 | 0.65 / 0.68 | 1.06 / 1.02 | fails | kept, IO7-1 |
| 13 | `add_real_q15` neon | 0.35 / 0.35 | 0.35 / 0.35 | 0.34 / 0.36 | 1.03 / 0.96 | fails | kept, IO7-1 |
| 14 | `deinterleave_cq15` simd128 | 0.51 / 0.52 | 0.40 / 0.40 | 0.52 / 0.45 | 0.77 / 0.89 | passes | removed (D3525) |
| 15 | `convert_cs16` neon | 1.35 / 1.08 | 1.15 / 0.94 | 1.32 / 1.19 | 0.87 / 0.79 | passes | removed (D3535) |
| 15 | `convert_cs16` sse4.2 | 0.53 / 0.54 | 0.52 / 0.52 | 0.53 / 0.53 | 0.98 / 0.99 | passes | removed (D3529) |
| 16 | `convert_real_rs16` neon | 0.69 / 0.56 | 0.59 / 0.49 | 0.68 / 0.62 | 0.87 / 0.79 | passes | removed (D3535) |
| 16 | `convert_real_rs16` sse4.2 | 0.27 / 0.28 | 0.27 / 0.27 | 0.28 / 0.27 | 0.97 / 0.99 | passes | removed (D3529) |
| 17 | `mag_q15` neon | 9.91 / 3.79 | 5.66 / 3.29 | 9.88 / 4.07 | 0.57 / 0.81 | passes | removed (D3522) |

Item 18, `equalize_qam16` without `QamDecide::Qam64` (D3531; the SIMD entry and `equalize_qam16_scalar` have the same figures at every level, cycles per symbol):

| Level | Models | Main (cycles) | Now (cycles) | Change |
| --- | --- | --- | --- | --- |
| sse2 | `skylake` / `znver2` | 190.78 / 183.76 | 175.46 / 168.17 | -8.0 % / -8.5 % |
| sse4.2 | `skylake` / `znver2` | 148.44 / 153.33 | 149.09 / 146.32 | +0.44 % / -4.6 % |
| avx2 | `znver3` / `alderlake` | 131.02 / 123.59 | 122.03 / 125.05 | -6.9 % / +1.19 % |
| avx512 | `znver4` / `sapphirerapids` | 117.95 / 122.42 | 110.35 / 121.85 | -6.4 % / -0.47 % |
| neon | `cortex-a72` / `cortex-a76` | 229.29 / 190.02 | 221.29 / 184.09 | -3.5 % / -3.1 % |
| simd128 | `znver3` / `alderlake` | 128.30 / 115.55 | 128.94 / 112.10 | +0.50 % / -3.0 % |
| scalar-a72 (proxy, `equalize_qam16_scalar`) | `cortex-a72` / `cortex-a76` | 390.89 / 468.06 | 378.85 / 460.02 | -3.1 % / -1.7 % |

Remarks: the three slower models are IO7-5, for the maintainer: on main the decision of one axis was a jump, which the cycle model counts without its latency; with the mispredictions (D1611) the new form is faster on every model with a branch simulation (`avx2` 151.62 / 155.28 → 136.06 / 146.64, `sse4.2` 163.58 / 165.44 → 154.42 / 150.59 cycles per symbol). The `mag_sq` `avx512` form trades `sapphirerapids` (0.16 → 0.29, still within the release limit against KFR, 1.09) for `znver4`, a decision for the maintainer (D3523, IO7-7; the 512-bit forms tried after the review are slower than the scalar on `znver4`, D3536). `costas` at `neon` reproduces 86.13 / 54.10 in every run.
