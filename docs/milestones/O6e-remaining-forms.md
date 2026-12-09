# O6e — The remaining scalar forms: vectorised and fast without vectorisation

> Plan: [O6c](O6c-scalar-forms.md), [O6d](O6d-vectorisable-blocks.md) (runs of lanes, D3483) · Open items it works on: IO6d-2, IO6d-3, IO6d-4, IO6d-5, IO6d-7, IO6d-9, IO6c-1, IO6c-4 ([open-items.md](../open-items.md))

> **Status: steps 1 to 4 done (2026-12-09)**, step 5: reviewed, PR #247 open for the maintainer, the review's findings answered without a code change (D3513: the causes of the `U8` gaps of IO6e-6 and of `fir_interpolate_real` on `cortex-a76`, the figures below main stated, IO6e-9 for the halfband lengths of 499 to 511 taps); the [results](#results) below. Step 1: the filters with the ring of D3455 take blocks of taps and steps of outputs (D3500), `dot_real` `Q15` runs of lanes (D3501, D3505); `fir_interpolate_short`, `dot` `CQ15`, `dot_complex` and `biquad_cq15` keep their form with the gaps of IO6e-1 to IO6e-4 (D3502 to D3505). Step 2: loops over pairs in `scalar/block.rs` (D3506); the `U8` conversions take runs of pairs (`convert`) and runs of lanes (`convert_out`), the signed conversions keep their form (D3507, IO6e-6); the `f32` and `C32` element-wise kernels keep the blocks of O6c (D3508, IO6e-5). Step 3: the halfband decimators split the window once per run of groups (D3509, IO6d-7 closed); the gaps of the kernels O6d changed stay with their causes (D3510, IO6e-7); `duc_scalar` reaches a gain of the vectorisation above 1 with the filter form of D3500, the other gains below 1 stay with their causes (D3511, IO6e-8). Decision numbers D3500 to D3549, open items IO6e-1 …. Step 4: the complete measurement of CI run 48318335792 in the records, three proxy entries `release` now (D3512). After the review, the maintainer's decision on IO6e-6: the signed conversions to `f32` take the runs of pairs (D3514, CI run 48423497116; the gate D321 flags four SIMD conversion paths more, IO6e-10). No seeds.

## Goal

The maintainer's order of 2026-12-08: finish the goal of O6c for the kernels O6d did not reach — one scalar form per kernel that the compiler vectorises **and** that is fast without vectorisation (the proxy `scalar-a72`), **without any switch**. O6d found the cause for the element-wise `Q15` / `CQ15` kernels (LLVM unrolls the blocks fully before the loop vectorizer, D3483) and fixed it with runs of lanes; the families below still have the weak vector code of O6c, e.g. `fir_scalar` at `sse2` 38.0 → 147.8, `convert_cs16_scalar` at `sse2` 0.78 → 3.65 cycles per sample.

The maintainer's decisions of 2026-12-08 that bind this round: `equalize` keeps the O6c form (IO6d-6, not in scope); the contracts stay (the order of the `f32` sums, IO6-9; rounding with saturation, IO6c-2); the SIMD paths that the gate flags go to round O7 after O6e.

## Rules

The rules of O6d stay unchanged: one form per kernel, no switch of any kind for speed, no intrinsics / `asm!` / `unsafe` in `sdrk-core`; contracts unchanged; the SIMD gate D321 with honest waivers, switching a SIMD entry to the scalar code is forbidden, SIMD paths are not optimised (O7); never loosen a test, limit, bound or guard; cycles per sample on both models, measured in CI; an independent review before the merge.

**The bar for a form** (both models), as in O6d: the proxy not slower than main (noise 0.5 %); the vector code of the scalar entry at `avx2`, `neon` and `simd128` back to at least the figure before O6c (63db4174) where reachable, and a gain of the vectorisation of at least 1.05 at every level where the kernel is expected to vectorise; where both cannot be reached the proxy keeps main's figure and the gap is reported with its cause.

## Scope

| # | Item | What O6d found | Target |
| --- | --- | --- | --- |
| 1 | IO6d-5: the filters with the ring of D3455 (`fir`, `fir_interpolate`, `fir_interpolate_real`, short interpolate), `dot` `Q15` / `CQ15`, `dot_complex`, `biquad_cq15` | not analysed | the bar |
| 2 | IO6d-2: the `f32` / `C32` element-wise kernels (`add`, `add_real`, `mul`, `mul_real`, `interleave`, `deinterleave`, `scale`, `window`, `mag_sq`, `mag`) | runs of lanes break the paired loads (`ldp`) of `cortex-a72`, the proxy got slower | a form that keeps the pairs (e.g. runs of pairs of consecutive samples) and vectorises |
| 3 | IO6d-4: the conversions (`convert`, `convert_real`, `convert_out`, `convert_out_real`) | inconclusive | the bar |
| 4 | IO6d-3: the remaining gaps of the kernels O6d changed (`stereo_matrix`, `scramble`, `deinterleave` `CQ15` at `neon`, `add` `CQ15` / `mag_sq` `Q15` at `simd128`, the block step) | causes known | closed where a form reaches the bar, else kept with the cause |
| 5 | IO6d-7: `halfband_decimate_real_q15` (proxy 1.26 / 1.15) | the direct window reads lose the vector code | e.g. deinterleave the window once per block |
| 6 | IO6d-9: gains of the vectorisation below 1 (`duc`, `duc_cq15`, `noise_blank`, `fm_demod`) | causes known (model cost of 128-bit `fmul` on `cortex-a72`, recursions) | a form with gain ≥ 1, else the cause stays |

## Not in O6e

`equalize` (IO6d-6, the maintainer keeps the O6c form); the counter-model-only gaps of IO6d-8 (recursions and port-bound loops); contract changes; all SIMD paths (round O7: IO6-8, IO6c-3, IO6c-5, IO6c-7 a, IO6d-1); the restructuring; the embedded CI.

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Item 1, family by family: analyse with `cargo xtask vectorize` (per loop, D3481) and llvm-mca of the hot loop on `cortex-a72` and the vector levels; write the form; measure in CI | per kernel: proxy main → now, vector code before O6c / main / now per level, gain, gate |
| 2 | Items 2 and 3 | as step 1 |
| 3 | Items 4 to 6 | as step 1, or the cause |
| 4 | One full measurement, records, `benches/limits.json`, `benches/vectorize.json`, docs, the overview page, decisions, open items; the list of SIMD paths that the gate now flags, handed to O7 | `cargo xtask check` passes, `verify_cycles_page.py --doc` 0 differences |
| 5 | Independent review; PR | the maintainer merges |

## Acceptance

- no new switch in the scalar code; the proxy of no entry slower than on main;
- for every kernel of the scope: the bar reached, or the gap with its cause and an open item;
- the list of flagged SIMD paths for O7 complete.

## Results

Cycles per sample, reference / counter model (`cortex-a72` / `cortex-a76` on the proxy `scalar-a72` and at `neon`, `znver3` / `alderlake` at `avx2` and `simd128`), the complete measurement of CI run 48318335792 (the head of steps 1 to 3); main is f1e55916, before O6c is 63db4174 (`duc_scalar` had no entry then). The gain of the vectorisation is the ratio of the record at `avx2-novec` / `neon-novec` to the record at `avx2` / `neon`.

The kernels with a new form (D3500, D3501, D3507, D3509):

| Entry | Proxy main → now | `avx2` before O6c → main → now | `neon` before O6c → main → now | `simd128` before O6c → main → now | Gain `avx2` main → now | Gain `neon` main → now |
| --- | --- | --- | --- | --- | --- | --- |
| `fir_scalar` | 154.53 / 155.63 → 137.78 / 149.47 | 28.65 / 27.45 → 56.15 / 67.28 → 15.37 / 13.17 | 120.74 / 80.68 → 140.94 / 119.47 → 101.20 / 57.44 | 45.09 / 42.51 → 122.08 / 111.32 → 40.34 / 37.07 | 1.44 / 1.45 → 6.73 / 7.23 | 1.09 / 1.30 → 1.36 / 2.60 |
| `fir_interpolate_scalar` | 165.01 / 182.84 → 145.66 / 161.23 | 35.41 / 32.51 → 62.98 / 89.82 → 19.24 / 17.41 | 139.05 / 95.77 → 201.88 / 130.14 → 107.88 / 69.80 | 55.08 / 50.14 → 107.78 / 106.17 → 47.88 / 42.53 | 1.49 / 1.10 → 5.39 / 5.65 | 0.82 / 1.40 → 1.35 / 2.31 |
| `fir_interpolate_real_scalar` | 84.11 / 85.80 → 77.21 / 81.01 | 13.15 / 11.63 → 46.30 / 41.41 → 11.31 / 10.01 | 61.15 / 39.12 → 97.43 / 65.74 → 55.06 / 40.01 | 26.09 / 25.43 → 56.88 / 54.41 → 33.02 / 31.95 | 1.14 / 1.24 → 5.08 / 5.11 | 0.86 / 1.31 → 1.40 / 2.02 |
| `duc_scalar` | 176.23 / 194.98 → 156.88 / 173.37 | – → 64.89 / 92.50 → 21.16 / 20.09 | – → 210.70 / 136.46 → 116.71 / 76.12 | – → 112.35 / 111.52 → 52.35 / 47.86 | 1.55 / 1.15 → 5.22 / 5.28 | 0.84 / 1.43 → 1.34 / 2.28 |
| `dot_real_q15_scalar` | 2.03 / 1.35 → 2.03 / 1.36 | 0.26 / 0.52 → 1.58 / 1.21 → 0.28 / 0.53 | 0.52 / 0.52 → 0.56 / 0.54 → 0.47 / 0.54 | 1.45 / 1.83 → 1.71 / 1.54 → 1.28 / 1.79 | 0.64 / 0.84 → 3.68 / 1.93 | 3.59 / 2.51 → 4.29 / 2.53 |
| `convert_cu8_scalar` | 4.56 / 4.55 → 4.10 / 4.07 | 0.65 / 0.52 → 0.28 / 0.37 → 0.28 / 0.37 | 1.55 / 1.29 → 2.20 / 1.22 → 2.14 / 1.24 | 1.31 / 1.43 → 3.15 / 6.06 → 3.02 / 6.45 | 10.72 / 10.29 → 11.00 / 9.45 | 2.07 / 3.73 → 1.92 / 3.30 |
| `convert_out_cu8_scalar` | 11.07 / 12.04 → 10.59 / 11.83 | 6.93 / 6.65 → 8.06 / 7.34 → 6.93 / 6.68 | 4.68 / 2.91 → 4.85 / 3.29 → 4.52 / 3.06 | 3.60 / 3.52 → 5.17 / 5.46 → 3.70 / 3.46 | 1.16 / 1.68 → 1.31 / 1.79 | 2.28 / 3.66 → 2.34 / 3.87 |
| `convert_out_real_ru8_scalar` | 5.54 / 6.03 → 5.30 / 5.92 | 3.47 / 3.33 → 4.04 / 3.68 → 3.47 / 3.35 | 2.35 / 1.47 → 2.44 / 1.66 → 2.27 / 1.54 | 1.81 / 1.77 → 2.60 / 2.74 → 1.86 / 1.74 | 1.16 / 1.68 → 1.31 / 1.79 | 2.27 / 3.64 → 2.33 / 3.85 |
| `halfband_decimate_scalar` | 42.94 / 56.11 → 38.43 / 50.05 | 61.26 / 13.39 → 61.26 / 13.39 → 7.58 / 7.26 | 35.63 / 26.81 → 35.63 / 26.81 → 29.44 / 21.65 | 67.94 / 18.99 → 67.94 / 18.99 → 13.01 / 11.82 | 1.23 / 2.02 → 2.85 / 2.87 | 1.21 / 2.09 → 1.31 / 2.31 |
| `halfband_decimate_real_scalar` | 34.39 / 35.84 → 27.10 / 30.41 | 9.11 / 8.26 → 9.11 / 8.26 → 7.15 / 6.50 | 25.66 / 21.30 → 25.66 / 21.30 → 19.49 / 16.14 | 13.29 / 13.04 → 13.29 / 13.04 → 10.77 / 9.80 | 1.42 / 1.65 → 1.52 / 1.80 | 1.34 / 1.68 → 1.39 / 1.88 |
| `halfband_decimate_cq15_scalar` | 42.64 / 40.69 → 38.22 / 35.44 | 12.86 / 12.82 → 12.86 / 12.82 → 9.72 / 10.85 | 29.04 / 25.78 → 29.04 / 25.78 → 23.68 / 20.22 | 20.73 / 21.85 → 20.73 / 21.85 → 16.30 / 18.60 | 2.84 / 2.55 → 3.45 / 2.81 | 1.47 / 1.58 → 1.61 / 1.75 |
| `halfband_decimate_real_q15_scalar` | 30.17 / 28.16 → 24.51 / 22.56 | 11.33 / 9.74 → 11.33 / 9.74 → 8.27 / 7.68 | 22.82 / 21.15 → 22.82 / 21.15 → 16.92 / 15.80 | 17.51 / 16.65 → 17.51 / 16.65 → 12.74 / 13.42 | 1.70 / 2.11 → 2.00 / 2.39 | 1.32 / 1.33 → 1.45 / 1.43 |

Gate: the SIMD gate D321 flags none of the SIMD entries of these kernels; no `cycle_waiver` was added or removed. Proxy: no entry of the 133 slower than on main by more than 0.5 % (the largest `dot_real_q15_scalar` +0.28 % / +0.43 %). Without the vectorizers at `avx2` (`avx2-novec`, information) the step form of the filters is slower than the ring on `znver3` (`fir_scalar` 80.90 → 103.50, `fir_interpolate_scalar` 93.68 → 103.68, `duc_scalar` 100.43 → 110.43, `fir_interpolate_real_scalar` 52.89 → 57.44), not on `alderlake`; no level of the bar runs that code.

The kernels that keep their form, with the gap and its cause: IO6e-1 (the filters: `fir_interpolate_real_scalar` at `simd128` and on `cortex-a76` at `neon`, `fir_interpolate_short_scalar`), IO6e-2 (`dot_complex_scalar`, the 8 partial sums of the contract), IO6e-3 (`biquad_cq15_scalar`), IO6e-4 (`dot_real_q15_scalar` and `dot_cq15_scalar`), IO6e-5 (the `f32` / `C32` element-wise kernels, the paired loads of the proxy), IO6e-6 (the signed conversions to `f32` before D3514, `I8` of `convert_out`, the `U8` gaps at `neon` and `simd128`; `convert_cu8_scalar` at `simd128` on the counter model 6.06 → 6.45 and at `neon` 1.22 → 1.24 against main, D3513), IO6e-7 (the kernels O6d changed, IO6d-3), IO6e-8 (the gains below 1 of `duc_cq15`, `noise_blank`, `fm_demod`), IO6e-9 (the halfband lengths of 499 to 511 taps, one output at a time, not measured).

Totals (D3512): proxy, 133 entries on `cortex-a72`: median 0.85 → 0.84, entries above 1.10 14 → 10, statuses 98 → 101 `release`, 15 → 12 `dev`; gain of the vectorisation, 124 scalar entries: `avx2` median 1.49 → 1.56 (below 1: 16 → 15), `neon` median 1.13 → 1.15 (below 1: 24 → 21).

### The signed conversions to `f32` in runs of pairs (D3514)

The maintainer's decision of 2026-12-09 on IO6e-6: the form of step 2 that D3507 did not keep (about 1 % slower on `cortex-a72`, about 18 % faster on `cortex-a76`); the 1 % is accepted as within the measurement tolerance for this form, not as a general loosening of the bar. Cycles per sample, reference / counter model, CI run 48423497116 (the changed scalar entries and their SIMD entries at every level of the bar, `avx2-novec`, `neon-novec` and `scalar-a72`); main is e24c1f54, before O6c 63db4174.

| Entry | Proxy main → now | `sse2` before O6c → main → now | `sse4.2` before O6c → main → now | `avx2` before O6c → main → now | `neon` before O6c → main → now | `simd128` before O6c → main → now | Gain `avx2` main → now | Gain `neon` main → now |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `convert_cs16_scalar` | 4.06 / 4.05 → 4.10 / 3.33 | 0.78 / 0.97 → 3.65 / 2.59 → 0.77 / 0.78 | 0.70 / 0.72 → 3.78 / 2.60 → 0.53 / 0.53 | 0.27 / 0.29 → 0.27 / 0.29 → 0.26 / 0.27 | 1.55 / 1.29 → 1.48 / 1.22 → 1.32 / 1.19 | 0.97 / 1.21 → 2.91 / 4.38 → 3.02 / 4.36 | 7.57 / 7.46 → 7.89 / 8.05 | 2.74 / 3.31 → 3.11 / 2.79 |
| `convert_cs8_scalar` | 4.06 / 4.05 → 4.10 / 3.33 | 1.03 / 1.09 → 5.53 / 2.80 → 4.06 / 2.24 | 0.70 / 0.72 → 3.78 / 2.60 → 3.56 / 2.17 | 0.27 / 0.29 → 0.27 / 0.32 → 0.26 / 0.27 | 1.92 / 1.29 → 1.86 / 1.22 → 1.81 / 1.21 | 1.14 / 1.25 → 2.88 / 4.38 → 2.91 / 4.36 | 7.43 / 6.77 → 7.85 / 8.20 | 2.19 / 3.31 → 2.27 / 2.76 |
| `convert_real_rs16_scalar` | 2.05 / 2.04 → 2.07 / 1.68 | 0.40 / 0.49 → 1.84 / 1.30 → 0.40 / 0.40 | 0.36 / 0.37 → 1.90 / 1.31 → 0.28 / 0.27 | 0.14 / 0.15 → 0.14 / 0.15 → 0.14 / 0.14 | 0.79 / 0.66 → 0.76 / 0.63 → 0.68 / 0.62 | 0.49 / 0.61 → 1.47 / 2.20 → 1.52 / 2.19 | 7.27 / 7.27 → 7.58 / 7.80 | 2.69 / 3.21 → 3.04 / 2.73 |

Proxy: +1.0 % / +1.1 % on `cortex-a72`, -17.8 % / -17.7 % on `cortex-a76`; the statuses stay `release` (0.90 / 0.66 of CMSIS-DSP). `avx512` (information): `convert_cs16_scalar` and `convert_cs8_scalar` 0.25 / 0.21 → 0.24 / 0.21, `convert_real_rs16_scalar` 0.13 / 0.11 → 0.13 / 0.11 (about 1 % to 2 % faster). Slower than main: the reference model of `simd128` (+3.7 % for `I16`, +1.1 % for `I8`; the counter model 0.5 % faster), the scalar code without the vectorizers at `avx2-novec` (information only, the denominator of the gain of the vectorisation; reference / counter model): `convert_cs16_scalar` 2.03 / 2.17 → 2.07 / 2.19 (+2.0 % / +0.8 %), `convert_real_rs16_scalar` 1.02 / 1.09 → 1.04 / 1.10 (+2.0 % / +0.9 %), `convert_cs8_scalar` 2.03 / 2.17 → 2.06 / 2.19 (+1.4 % / +0.8 %); `neon-novec` is the proxy's code (+1.0 % on `cortex-a72`). The gaps against before O6c that stay (`simd128`, `convert_cs8_scalar` at `sse2` and `sse4.2`) are in IO6e-6. The SIMD entries are unchanged; four of them are now slower than their scalar on a model (the table below, IO6e-10).

### The SIMD paths that the gate D321 flags, for round O7

Every SIMD entry and level slower than its own scalar on a model, each with a `cycle_waiver` naming its open item (the same 17 as on main, CI run 48318335792, and the four conversion paths of D3514, CI run 48423497116; SIMD / scalar, reference / counter model):

| SIMD entry | Level | Reference model | Counter model | Open item |
| --- | --- | --- | --- | --- |
| `add_cq15` | `sse2` | 0.26 / 0.26 (1.00) | 0.28 / 0.26 (1.08) | IO6d-1 |
| `add_cq15` | `sse4.2` | 0.26 / 0.26 (1.00) | 0.28 / 0.26 (1.08) | IO6d-1 |
| `add_cq15` | `avx2` | 0.19 / 0.20 (0.95) | 0.13 / 0.11 (1.18) | IO6d-1 |
| `add_cq15` | `neon` | 0.70 / 0.65 (1.08) | 0.70 / 0.68 (1.03) | IO6d-1 |
| `add_real_q15` | `neon` | 0.35 / 0.34 (1.03) | 0.35 / 0.36 (0.97) | IO6d-1 |
| `deinterleave_cq15` | `simd128` | 0.51 / 0.52 (0.98) | 0.52 / 0.45 (1.16) | IO6d-1 |
| `mag_sq` | `avx512` | 0.29 / 0.25 (1.16) | 0.16 / 1.14 (0.14) | IO6c-3 |
| `convert_cq15_cu8` | `neon` | 0.61 / 0.66 (0.92) | 0.61 / 0.59 (1.03) | IO6c-3 |
| `biquad_real_q15` | `neon` | 14.22 / 13.09 (1.09) | 12.90 / 12.08 (1.07) | IO6c-5 |
| `qam_soft_bits_qam16` | `neon` | 3.04 / 3.03 (1.00) | 2.03 / 2.03 (1.00) | IO6c-7 |
| `mag` | `neon` | 8.58 / 8.54 (1.00) | 1.77 / 2.27 (0.78) | I30-4 |
| `mag_q15` | `neon` | 9.91 / 9.88 (1.00) | 3.79 / 4.07 (0.93) | I30-4 |
| `biquad_cq15` | `simd128` | 30.61 / 22.21 (1.38) | 44.30 / 22.31 (1.99) | IO6-8 |
| `biquad_real_q15` | `simd128` | 26.83 / 12.15 (2.21) | 44.26 / 12.66 (3.50) | IO6-8 |
| `gauss_noise_q15` | `simd128` | 9.68 / 13.03 (0.74) | 11.27 / 10.81 (1.04) | IO6-8 |
| `mag_q15` | `simd128` | 3.40 / 2.51 (1.35) | 2.90 / 2.47 (1.17) | IO6-8 |
| `rotate_cq15` | `simd128` | 7.56 / 7.03 (1.08) | 6.18 / 8.65 (0.71) | IO6-8 |
| `convert_cs16` | `neon` | 1.35 / 1.32 (1.02) | 1.08 / 1.19 (0.91) | IO6e-10 |
| `convert_real_rs16` | `neon` | 0.69 / 0.68 (1.02) | 0.56 / 0.62 (0.90) | IO6e-10 |
| `convert_cs16` | `sse4.2` | 0.53 / 0.53 (1.00) | 0.54 / 0.53 (1.02) | IO6e-10 |
| `convert_real_rs16` | `sse4.2` | 0.27 / 0.28 (0.99) | 0.28 / 0.27 (1.01) | IO6e-10 |
