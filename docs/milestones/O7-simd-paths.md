# O7 — SIMD paths faster than their scalar again

> Plan: [O6e](O6e-remaining-forms.md) (the close of the O6 series, D3519: the list handed to this round) · Open items it works on: IO6-8, IO6-12, IO6c-3, IO6c-5, IO6c-7 (a), IO6d-1, IO6e-10, I30-4 ([open-items.md](../open-items.md))

> **Status: specified (2026-12-11)**, waiting for the maintainer's go. Decision numbers D3520 to D3569, open items IO7-1 …. No seeds.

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
