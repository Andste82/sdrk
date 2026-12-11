# O6c — Scalar forms that vectorise well and are fast without vectorisation

> Plan: [O6b](O6b-portable-scalar.md) (one portable scalar implementation per kernel, the vectorisation report, the microcontroller proxy `scalar-a72`) · Open items it works on: IO6-5, IO6-7, IO6-9, IO6-10, IO6-11, IO6-12, IO6-13, IO6-14 ([open-items.md](../open-items.md))

> **Status: done (2026-12-08, merged with PR #241; the O6 series closed on 2026-12-11 by D3519: IO6c-1, IO6c-2, IO6c-4 and IO6c-6 closed, IO6c-3, IO6c-5 and IO6c-7 (a) handed to round O7, see [the close](O6e-remaining-forms.md#the-close-of-the-o6-series-d3519))**: the maintainer's go of 2026-12-07 ("machen"). Steps 1 and 2 for the element-wise, conversion and spectrum kernels and IO6-14 (D3450 to D3454) and for the filters, `dot`, `dot_complex`, `stereo_matrix`, `scramble` and the `Q15` biquad (D3455 to D3465); step 3, the scalar entries of the 16 kernels without one (D3466, IO6-11 closed); step 4, IO6-12 and IO6-13 measured and reported (D3467, D3468); step 5, one full CI measurement of every entry at every level (CI run 47953938615) and the bookkeeping (D3469, D3470); step 6, the fixes of the independent reviews (D3471 to D3475: `mul` `CQ15` in blocks of eight and `stereo_matrix` `CQ15` in blocks of four, the faster forms on the proxy; `interleave` `C32` in blocks of eight, which no longer makes the proxy slower on `cortex-a76`; the lost vectorisation reported at every level with SIMD code; CI runs 47970503080 and 47972382493); step 7, the maintainer's order of 2026-12-08 ("ja" to: real `simd128` paths for `mul` `CQ15` and `stereo_matrix` `CQ15`, then the merge): the two `simd128` paths (D3476 to D3478, CI run 48000110512; `mul_cq15` 1.75 / 1.94 and `stereo_matrix_cq15` 0.31 / 0.39 cycles per sample on `znver3` / `alderlake`, faster than main's 2.62 / 3.16 and 0.64 / 0.65 before O6c; IO6c-8 closed); IO6-9 stopped for the maintainer (the `f32` order of the contracts). Open items IO6c-1 to IO6c-7 (IO6c-8 closed). Decision numbers D3450 to D3499. No seeds.

## Goal

The maintainer's order of 2026-12-07 (rendered in English): find, for every scalar kernel, a form that the compiler vectorises well **and** that is fast without vectorisation — **without any switch**, which the maintainer stressed.

O6b made the scalar code one portable implementation per kernel and made its weaknesses visible: on the microcontroller proxy `scalar-a72` (vectorizers off, `cortex-a72` / `cortex-a76`) 43 scalar entries are above the release limit of 1.10 against plain scalar C (IO6-7), 21 of them above 1.50 — e.g. `add_real_scalar` and `mul_real_scalar` 5.04 against 2.02 cycles per sample of CMSIS-DSP (2.49), `convert_cq15_cs8_scalar` 6.08 against 2.69. The forms written for the vectorizer lose without it; CMSIS-DSP unrolls its loops by hand (`ARM_MATH_LOOPUNROLL`).

## Rules

- **One form per kernel, no switch of any kind for speed**: no `target_arch`, `target_feature`, `target_family`, level, word-size or feature switch that selects a different form for speed. The hardware-class switches kept by O6b for correctness or for a fundamentally different cost model (`sdrk_word32` for the narrow Q15 forms, K5 the integer path without an FPU, K6 the `std` square root) stay as they are; no new one is added. No intrinsics, no `asm!`, no `unsafe` (`sdrk-core` stays `forbid(unsafe_code)`).
- **Both measures at once** for every changed kernel: the proxy `scalar-a72` (ours against plain scalar C, both models) and the vectorisation (the report of `cargo xtask vectorize` at avx2, neon, simd128 and the gain at `avx2-novec` / `neon-novec`). A form is taken only if it improves the proxy and does not lose the vectorisation (the kernel stays vectorised where it was expected to, and its gain does not drop below its value on main by more than noise). Where both cannot be reached, the proxy wins (the scalar code serves the microcontrollers first) and the gap is reported.
- **The SIMD gate stays**: every SIMD path must stay faster than the scalar code (D321). If a faster scalar form makes a SIMD path slower than it, the SIMD path keeps an honest `cycle_waiver` naming an open item; switching a SIMD entry to the scalar code is forbidden.
- **Contracts unchanged**: bit-exactness, the exact Q15 sums, the NaN rules (e.g. the form of D3416 for `mul` C32) and every accuracy bound. If a fast form would need a contract change, stop and report.
- **Compiler-friendly and microcontroller-friendly techniques** to try first: blocks of 4 or 8 independent operations written out (manual unrolling within one form), several independent accumulators, `chunks_exact` with the remainder handled once, no bounds checks in hot loops (slices of known length, iterators over exact chunks), loads and stores of whole blocks, no data-dependent branches where a select does the same, `f32` where the contract allows.
- Speed is cycles per sample on both models of each level (llvm-mca with D942 and D3353); measurements in CI; never loosen a test, limit or bound; no special cases by input class or entry name; an independent review before the merge.

## Scope

| # | Item | Today | Target |
| --- | --- | --- | --- |
| 1 | IO6-7: the 43 proxy entries above 1.10 (21 above 1.50) | e.g. `add_real_scalar`, `mul_real_scalar` 2.49; `convert_cq15_cs8/cu8_scalar` 2.26 / 2.27; `mag_sq_q15_scalar` 1.88; `mul_real_q15_scalar` 1.82 | at most 1.10 on the proxy (release), vectorisation kept |
| 2 | IO6-5: `fir_decimate_cq15_scalar` vectorises badly on x86 (gain 0.37 at `avx2`) | the exact pair lanes of the AArch64 form | one form with gain ≥ 1 at `avx2` and the proxy not worse |
| 3 | IO6-14: `mul` C32 in groups of four (D3416) vectorises badly (gain 1.09 / 0.62 at `avx2`) | NaN contract needs the order | a form that keeps the NaN rule and vectorises; else report |
| 4 | IO6-9: kernels whose `f32` sum stays scalar (LLVM may not reorder the additions) | 11 kernels | several independent accumulators written out (the order is part of the form, so the bits are defined), vectorised |
| 5 | IO6-10: kernels whose work stays scalar although LLVM vectorises a copy or builds SLP trees | 13 kernels | a form whose hot loop vectorises |
| 6 | IO6-11: 16 kernels without a scalar entry of their own (`auto_notch`, `ddc`, `duc`, `fm_demod`, `noise_blank`, `preemph_limit*`, `qam_soft_bits`, `rds_shape`, `stereo_encode*`, …) | no proxy status, no gain | a scalar bench entry each (with a plain scalar C opponent where one exists, else our own scalar as information), measured and judged on the proxy |
| 7 | IO6-12: the dead variant `QamDecide::Qam64` | kept only for code layout | removed if the 16-QAM loop keeps its speed, else reported |
| 8 | IO6-13: K5 (`INTEGER_PATH` of `convert_out`) is broader than its hardware class (bare-metal cores with a double-precision FPU take the integer path) | `target_os = "none"` on 32-bit Arm / RISC-V | the switch keyed on the class it means (no double-precision FPU), or the integer path made the one form if it is not slower anywhere; no speed switch |

## Not in O6c

- the SIMD paths flagged by the gate (IO6-8: `biquad_cq15`, `biquad_real_q15`, `gauss_noise_q15`, `mag_q15`, `rotate_cq15` at `simd128`) — a SIMD round of their own;
- the restructuring of the project;
- resuming the embedded CI (the real Cortex-M4 counts).

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | For each kernel family: analyse why the scalar form is slow on the proxy (llvm-mca resource pressure / timeline of the hot loop on `cortex-a72`, bounds checks, unrolling, dependency chains) and why it vectorises badly where it does | the cause per kernel |
| 2 | Write the one form, measure proxy and vectorisation in CI, keep it only if both hold (rules above); check the SIMD gate | per kernel: proxy before / after, gain before / after, vectorisation report, gate |
| 3 | The scalar bench entries of item 6 | measured and judged |
| 4 | Items 7 and 8 | done or reported |
| 5 | Records, `benches/limits.json` (statuses only where the rules require; waivers removed where no longer needed), the vectorisation expectations (`benches/vectorize.json`), docs, the overview page; decisions, open items | `cargo xtask check` passes, `verify_cycles_page.py --doc` 0 differences |
| 6 | Independent review (no speed switch anywhere, contracts kept, nothing loosened, both measures reported for every changed kernel), PR | the maintainer merges |

## Acceptance

- no new switch of any kind in the scalar code; `git grep` for `cfg(` / `cfg!(` under `crates/core/sdrk-core/src/scalar` shows only the switches O6b kept;
- every changed kernel: the proxy not worse, the vectorisation not lost, the SIMD gate passed or an honest waiver;
- the proxy entries above 1.10 reduced as far as reachable, each remaining one with its cause and an open item;
- every scalar kernel has a bench entry and a proxy status.

## Results

All figures from the committed records of the full measurement of the code of step 5 (CI run 47953938615, every entry at every level) and, for `mul`, `stereo_matrix` and `interleave` after the review (D3471 to D3473), of CI runs 47970503080 and 47972382493 (every entry of these kernels at every level), against main's records (63db4174). Figures cited from CI runs 47932780905 and 47934685183 (both cancelled after their measurement jobs had finished) are from the `cycles-*` artifacts of those jobs; no record of them is committed. Proxy = ours / plain scalar C on `scalar-a72` (`cortex-a72` / `cortex-a76`); gain = cycles with LLVM's vectorizers off / on (`avx2-novec` / `avx2`, `neon-novec` / `neon`) on the reference model; vec = cycles per sample of the scalar entry with the vectorizers on (`znver3` at `avx2`, `cortex-a72` at `neon`).

### The proxy and the gain

| Figure | main | O6c |
| --- | --- | --- |
| proxy entries | 117 | 133 (16 new, information) |
| proxy median, the 117 entries of main (`cortex-a72`) | 0.93 | 0.82 |
| proxy geometric mean, the 117 entries | 0.78 | 0.67 |
| entries at or below 1.00, the 117 entries | 71 | 95 |
| entries above 1.10 on `cortex-a72` | 36 | 13 |
| judged entries above 1.10 on either model | 45 | 15 |
| largest ratio on `cortex-a72` | 2.49 | 1.62 (`resample_real_q15_scalar`, information) |
| statuses on the proxy: `release` / `dev` / `info` | 65 / 43 / 9 | 94 / 14 / 25 |
| gain at `avx2`: median / geometric mean / entries below 1.02 | 1.62 / 2.35 / 31 of 117 | 1.42 / 1.99 / 41 of 133 |
| gain at `neon`: median / geometric mean / entries below 1.02 | 1.32 / 1.79 / 39 of 117 | 1.12 / 1.40 / 53 of 133 |

The gain is lower mostly because the scalar code without the vectorizers got faster (the denominator of the ratio is the vectorised code, which kept its speed for most kernels); where the vector code itself got slower, IO6c-1 and IO6c-4 list it. Several of the 16 new entries are recursions with a gain of about 1.00, which pulls the medians down as well.

### Per entry (every scalar entry whose proxy ratio or gain changed by more than 1 %)

D321 names the SIMD entry of the same kernel: `pass`, or the levels with a `cycle_waiver` and its open item.

| entry | proxy a72 / a76 main | now | status main → now | gain avx2 main → now | gain neon main → now | vec avx2 / neon cycles main → now | D321 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `add_cq15_scalar` | 1.29 / 1.14 | 0.89 / 0.91 | dev → release | 17.01 → 15.58 | 10.59 → 5.45 | 0.19 / 0.76 → 0.20 / 1.02 | pass |
| `add_real_q15_scalar` | 1.63 / 1.44 | 0.89 / 0.91 | dev → release | 16.69 → 14.88 | 9.98 → 5.39 | 0.10 / 0.51 → 0.10 / 0.52 | pass |
| `add_real_scalar` | 2.49 / 1.61 | 0.68 / 0.85 | dev → release | 7.81 → 7.67 | 4.43 → 1.36 | 0.19 / 1.14 → 0.20 / 1.02 | pass |
| `add_scalar` | 1.00 / 1.20 | 0.70 / 0.83 | dev → release | 7.86 → 7.80 | 2.29 → 1.66 | 0.38 / 1.77 → 0.39 / 1.70 | pass |
| `auto_notch_scalar` | new | 1.00 / 1.00 | new → info | – → 1.25 | – → 2.33 | – / – → 146.51 / 263.70 | pass |
| `biquad_cq15_scalar` | 0.54 / 0.95 | 0.54 / 0.55 | release → release | 1.00 → 1.00 | 1.00 → 1.00 | 21.19 / 24.13 → 23.68 / 24.12 | simd128 waiver IO6-8 |
| `biquad_real_q15_scalar` | 0.68 / 1.40 | 0.59 / 0.60 | dev → release | 1.00 → 1.00 | 1.00 → 1.00 | 11.11 / 15.11 → 11.11 / 13.09 | neon waiver IO6c-5; simd128 waiver IO6-8 |
| `convert_cq15_cs8_scalar` | 2.26 / 1.73 | 1.00 / 1.00 | dev → release | 9.86 → 9.56 | 11.34 → 5.02 | 0.14 / 0.54 → 0.14 / 0.54 | pass |
| `convert_cq15_cu8_scalar` | 2.27 / 1.73 | 1.00 / 1.00 | dev → release | 10.75 → 10.40 | 9.22 → 4.08 | 0.14 / 0.66 → 0.14 / 0.66 | neon waiver IO6c-3 |
| `convert_cs16_scalar` | 1.36 / 1.22 | 0.89 / 0.80 | dev → release | 7.63 → 7.58 | 3.99 → 2.74 | 0.27 / 1.55 → 0.27 / 1.48 | pass |
| `convert_cs8_scalar` | 1.36 / 1.28 | 0.89 / 0.84 | dev → release | 7.64 → 7.40 | 3.21 → 2.19 | 0.27 / 1.92 → 0.27 / 1.86 | pass |
| `convert_cu8_scalar` | 1.80 / 1.70 | 1.00 / 0.95 | dev → release | 5.08 → 10.72 | 5.29 → 2.07 | 0.65 / 1.55 → 0.28 / 2.20 | pass |
| `convert_out_cs8_scalar` | 1.00 / 1.00 | 0.70 / 0.76 | release → release | 1.12 → 1.23 | 3.58 → 2.69 | 5.93 / 3.42 → 5.24 / 3.17 | pass |
| `convert_out_cu8_scalar` | 1.17 / 1.00 | 0.90 / 0.85 | dev → release | 1.32 → 1.16 | 3.06 → 2.28 | 6.93 / 4.68 → 8.03 / 4.85 | pass |
| `convert_out_real_rs8_scalar` | 1.00 / 1.00 | 0.70 / 0.76 | release → release | 1.12 → 1.23 | 3.57 → 2.68 | 2.97 / 1.72 → 2.63 / 1.60 | pass |
| `convert_out_real_ru8_scalar` | 1.17 / 1.00 | 0.90 / 0.85 | dev → release | 1.32 → 1.16 | 3.05 → 2.27 | 3.47 / 2.35 → 4.02 / 2.44 | pass |
| `convert_real_rs16_scalar` | 1.36 / 1.22 | 0.90 / 0.81 | dev → release | 7.36 → 7.28 | 3.91 → 2.69 | 0.14 / 0.79 → 0.14 / 0.76 | pass |
| `ddc_cq15_scalar` | new | 1.00 / 1.00 | new → info | – → 1.31 | – → 1.92 | – / – → 29.23 / 29.23 | no SIMD entry |
| `ddc_scalar` | new | 1.00 / 1.00 | new → info | – → 1.98 | – → 1.16 | – / – → 12.90 / 39.11 | no SIMD entry |
| `deinterleave_cq15_scalar` | 0.80 / 1.33 | 0.40 / 0.83 | dev → release | 5.90 → 1.00 | 6.98 → 0.73 | 0.23 / 0.58 → 1.34 / 2.77 | pass |
| `deinterleave_scalar` | 0.67 / 1.25 | 0.34 / 0.75 | dev → release | 7.70 → 7.62 | 3.52 → 1.86 | 0.26 / 1.15 → 0.27 / 1.09 | pass |
| `dot_complex_scalar` | 0.73 / 1.45 | 0.56 / 1.05 | dev → release | 1.49 → 1.10 | 1.38 → 1.03 | 1.94 / 4.27 → 1.95 / 4.41 | pass |
| `dot_cq15_scalar` | 0.76 / 1.13 | 0.75 / 0.88 | dev → release | 1.95 → 0.97 | 3.40 → 3.14 | 1.04 / 0.90 → 2.09 / 0.97 | pass |
| `dot_real_q15_scalar` | 1.26 / 1.89 | 1.00 / 1.00 | dev → release | 3.85 → 0.64 | 4.94 → 3.59 | 0.26 / 0.52 → 1.58 / 0.56 | pass |
| `duc_cq15_scalar` | new | 1.00 / 1.00 | new → info | – → 1.56 | – → 1.09 | – / – → 93.36 / 141.93 | no SIMD entry |
| `duc_scalar` | new | 1.00 / 1.00 | new → info | – → 1.55 | – → 0.84 | – / – → 64.89 / 210.70 | no SIMD entry |
| `fir_decimate_cq15_scalar` | 0.91 / 1.16 | 0.91 / 1.16 | release → release | 0.37 → 1.14 | 2.80 → 2.79 | 77.61 / 14.98 → 24.74 / 15.13 | pass |
| `fir_decimate_scalar` | 1.03 / 1.07 | 0.94 / 0.94 | release → release | 1.99 → 1.74 | 1.15 → 1.13 | 11.63 / 32.76 → 10.87 / 30.31 | pass |
| `fir_interpolate_real_scalar` | 1.65 / 2.04 | 1.25 / 1.13 | dev → dev | 6.21 → 1.14 | 1.82 → 0.86 | 13.15 / 61.15 → 46.30 / 97.43 | pass |
| `fir_interpolate_scalar` | 1.32 / 1.40 | 1.22 / 1.20 | dev → dev | 2.99 → 1.49 | 1.28 → 0.82 | 35.41 / 139.05 → 62.98 / 201.88 | pass |
| `fir_interpolate_short_scalar` | 1.31 / 1.62 | 0.94 / 0.93 | dev → release | 3.84 → 3.33 | 1.56 → 0.96 | 6.45 / 22.91 → 6.61 / 26.55 | pass |
| `fir_scalar` | 1.23 / 1.58 | 1.17 / 1.16 | dev → dev | 3.99 → 1.44 | 1.34 → 1.09 | 28.65 / 120.74 → 56.15 / 140.94 | pass |
| `fm_demod_cq15_scalar` | new | 1.00 / 1.00 | new → info | – → 1.00 | – → 1.00 | – / – → 84.67 / 131.58 | no SIMD entry |
| `fm_demod_scalar` | new | 1.00 / 1.00 | new → info | – → 0.95 | – → 0.99 | – / – → 57.39 / 94.34 | no SIMD entry |
| `interleave_cq15_scalar` | 0.80 / 1.33 | 0.40 / 0.75 | dev → release | 10.03 → 4.07 | 7.83 → 2.24 | 0.13 / 0.51 → 0.33 / 0.90 | pass |
| `interleave_scalar` | 1.65 / 0.75 | 0.41 / 0.59 | dev → release | 7.71 → 3.93 | 4.94 → 0.83 | 0.26 / 1.02 → 0.51 / 1.52 | pass |
| `mag_scalar` | 1.01 / 1.19 | 1.00 / 0.88 | dev → release | 5.59 → 3.20 | 0.95 → 0.94 | 0.90 / 8.56 → 1.57 / 8.54 | neon waiver I30-4 (D333, from main) |
| `mag_sq_q15_scalar` | 1.88 / 1.55 | 1.15 / 1.07 | dev → dev | 10.18 → 10.09 | 5.02 → 3.06 | 0.20 / 1.01 → 0.20 / 1.01 | pass |
| `mag_sq_scalar` | 1.70 / 1.55 | 0.84 / 0.84 | dev → release | 5.28 → 5.16 | 2.68 → 1.33 | 0.29 / 1.52 → 0.29 / 1.52 | avx512 waiver IO6c-3 |
| `mul_cq15_scalar` | 1.67 / 1.67 | 1.31 / 1.45 | dev → dev | 3.39 → 0.85 | 5.66 → 1.39 | 1.73 / 1.78 → 5.89 / 5.65 | pass |
| `mul_real_q15_scalar` | 1.82 / 1.54 | 0.88 / 0.86 | dev → release | 5.69 → 4.41 | 5.68 → 2.75 | 0.28 / 0.89 → 0.34 / 0.89 | pass |
| `mul_real_scalar` | 2.49 / 1.61 | 0.68 / 0.82 | dev → release | 7.81 → 7.67 | 4.43 → 1.36 | 0.19 / 1.14 → 0.20 / 1.02 | pass |
| `mul_scalar` | 1.06 / 1.00 | 0.94 / 0.98 | release → release | 1.09 → 6.58 | 0.82 → 0.94 | 2.76 / 5.53 → 0.51 / 4.27 | pass |
| `noise_blank_cq15_scalar` | new | 1.00 / 1.00 | new → info | – → 1.00 | – → 1.00 | – / – → 8.48 / 9.51 | pass |
| `noise_blank_scalar` | new | 1.00 / 1.00 | new → info | – → 0.92 | – → 1.00 | – / – → 11.58 / 14.61 | pass |
| `preemph_limit_q15_scalar` | new | 1.00 / 1.00 | new → info | – → 1.00 | – → 1.00 | – / – → 27.62 / 55.11 | pass |
| `preemph_limit_scalar` | new | 1.00 / 1.00 | new → info | – → 1.00 | – → 1.00 | – / – → 15.37 / 15.43 | pass |
| `preemph_limit_stereo_scalar` | new | 1.00 / 1.00 | new → info | – → 1.09 | – → 1.00 | – / – → 16.71 / 24.12 | pass |
| `qam_soft_bits_qam16_scalar` | new | 1.00 / 1.00 | new → info | – → 7.46 | – → 3.34 | – / – → 0.54 / 3.03 | neon waiver IO6c-7 |
| `rds_shape_scalar` | new | 1.00 / 1.00 | new → info | – → 1.06 | – → 1.00 | – / – → 50.41 / 53.93 | pass |
| `resample_real_scalar` | 0.40 / 0.63 | 0.37 / 0.56 | release → release | 0.97 → 0.99 | 0.90 → 0.86 | 61.14 / 139.63 → 55.21 / 137.89 | pass |
| `resample_scalar` | 0.62 / 0.80 | 0.58 / 0.71 | release → release | 1.91 → 1.67 | 1.13 → 1.12 | 64.87 / 176.20 → 61.07 / 168.16 | pass |
| `scale_scalar` | 1.21 / 1.01 | 0.77 / 0.73 | dev → release | 7.83 → 7.77 | 2.01 → 1.40 | 0.26 / 1.52 → 0.26 / 1.39 | pass |
| `scramble_cq15_b2_scalar` | 1.12 / 1.17 | 0.98 / 0.98 | release → release | 6.75 → 1.77 | 4.15 → 1.29 | 1.05 / 3.02 → 3.14 / 8.55 | pass |
| `scramble_cq15_b8_scalar` | 1.10 / 1.18 | 0.91 / 1.00 | info → info | 1.62 → 1.01 | 2.38 → 1.05 | 3.69 / 5.20 → 5.76 / 9.80 | pass |
| `stereo_encode_rds_scalar` | new | 1.00 / 1.00 | new → info | – → 1.34 | – → 1.11 | – / – → 8.80 / 20.29 | pass |
| `stereo_encode_scalar` | new | 1.00 / 1.00 | new → info | – → 1.31 | – → 1.07 | – / – → 6.41 / 14.80 | pass |
| `stereo_matrix_cq15_scalar` | 1.29 / 1.05 | 0.63 / 0.59 | dev → release | 16.04 → 1.17 | 15.74 → 1.25 | 0.39 / 0.77 → 2.58 / 4.70 | pass |
| `window_cq15_scalar` | 1.48 / 1.28 | 0.95 / 0.98 | dev → release | 5.42 → 3.74 | 4.27 → 2.25 | 0.56 / 1.65 → 0.81 / 2.02 | pass |
| `window_scalar` | 1.67 / 1.34 | 0.77 / 0.88 | dev → release | 4.12 → 6.48 | 2.48 → 1.15 | 0.61 / 2.03 → 0.39 / 2.02 | pass |

### The items of the scope

| # | Item | Result |
| --- | --- | --- |
| 1 | IO6-7, the proxy entries above 1.10 | 45 to 15 judged entries above 1.10 on either model; left: the `f32` filters and `dot_real` (the order of the `f32` sums, IO6-9), `equalize` ×5 (about 1.55), `mul_cq15` (1.31 / 1.45) and `mag_sq_q15` (IO6c-2), `halfband_decimate_real_q15`, `biquad` `C32`, `rfft_1024`, `fir_decimate_cq15` (accuracy trade) (IO6c-6) |
| 2 | IO6-5, `fir_decimate_cq15_scalar` at `avx2` | closed (D3463): gain 0.37 to 1.14, vec 77.61 to 24.74 cycles per sample; proxy 0.4 % slower, ratios unchanged 0.91 / 1.16 |
| 3 | IO6-14, `mul` `C32` | closed (D3451): gain at `avx2` 1.09 to 6.58, the NaN rule of D3416 kept; `neon` SLP only and `simd128` without vector code (IO6c-1) |
| 4 | IO6-9, ordered `f32` sums | stopped for the maintainer: several accumulators change the order fixed by the contracts of `fir` and `dot` |
| 5 | IO6-10, work left scalar | updated: no form of this round made the remaining loops vectorise; gains of the kernels that had no entry now measured |
| 6 | IO6-11, 16 kernels without a scalar entry | closed (D3466): an entry each, our scalar against itself (no library does the same work) |
| 7 | IO6-12, `QamDecide::Qam64` | reported (D3467): without it the 16-QAM loop was up to 8 to 9 % slower at `neon`, `avx2` and `simd128`; kept |
| 8 | IO6-13, K5 | reported (D3468): no stable `cfg` for the FPU class; the integer path is 4 to 70 times slower everywhere; K5 unchanged |

### Step 7: the `simd128` paths of IO6c-8 (D3476 to D3478)

The maintainer's order of 2026-12-08 ("ja" to the recommendation: real `simd128` paths for `mul_cq15` and `stereo_matrix_cq15`, then the merge). The scalar forms of O6c are unchanged; no SIMD entry runs the scalar. Cycles per sample at `simd128` (wasmtime 50.0.1 Cranelift, llvm-mca 23.1.1 with D942 and D3353), CI run 48000110512:

| Entry | `znver3` | `alderlake` | Scalar `znver3` / `alderlake` | SIMD / scalar | Main before O6c | PR before step 7 | Efficiency | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mul_cq15` | 1.75 | 1.94 | 7.11 / 7.58 | 0.25 / 0.26 | 2.62 / 3.16 | 7.11 / 7.58 | 0.80 / 0.72 | info |
| `stereo_matrix_cq15` | 0.31 | 0.39 | 5.36 / 5.02 | 0.06 / 0.08 | 0.64 / 0.65 | 5.36 / 5.02 | 0.98 / 0.89 | info |

The opponents of these contracts at `simd128` are information (no SIMD library rounds and saturates as the contracts do, D2907, D2908; D3411 keeps the `info` status): CMSIS-DSP's truncating Q3.13 `arm_cmplx_mult_cmplx_q15` 7.71 / 7.37 (ours 0.23 / 0.26 of it), CMSIS-DSP's planar composition with the double saturation of `stereo_matrix` 0.60 / 0.50 (ours 0.51 / 0.77 of it). Bit-exactness: the tests `math` and `stereo_matrix` of `sdrk-backend-simd` at `wasm32-wasip1` with `simd128` under wasmtime, and the sweep of all 2^32 `(s, d)` pairs of `stereo_matrix_sweep` (`--release -- --ignored`) at `simd128`.

### Acceptance

- `git grep` for `cfg(` / `cfg!(` under `crates/core/sdrk-core/src/scalar`: the switches of main and one `#[cfg(test)]` (the tests of `block.rs`); no intrinsics, no `asm!`, no `unsafe`.
- Every changed kernel: the proxy not worse on either model (the forms that made it worse were reverted: the halfband ring D3458, the integer strided taps D3460, the 16-QAM decision D3467; `interleave` `C32` in blocks of two was slower than main on `cortex-a76` and takes blocks of eight since the review, D3473), the vectorisation lost or weaker only where the proxy won (IO6c-1, IO6c-4, at every level with SIMD code, `sse2`, `sse4.2`, `avx512` and `simd128` included, D3474), the SIMD gate passed or an honest `cycle_waiver` (IO6c-3, IO6c-5, IO6c-7). Two facade entries ran the scalar at `simd128` and got slower with it, `mul_cq15` and `stereo_matrix_cq15` (IO6c-8); since step 7 both have a `simd128` path of their own, bit-exact with the scalar and faster than main's figures before O6c (D3476 to D3478, IO6c-8 closed).
- `cargo xtask check` passes; `cargo xtask vectorize --check` passes; `python3 -I benches/verify_cycles_page.py --doc` 0 differences.
