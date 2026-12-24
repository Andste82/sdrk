# O14 — the scalar code on the microcontroller proxy

> Plan: the eight scalar entries below · Decisions D3850 to D3879 (used: D3850 to D3855) · Open items IO14-n (used: IO14-1, IO14-2)

> **Status: done, awaiting review (2026-12-16)**, the maintainer's order of 2026-12-16 ("go") to the plan of rounds O14 and O15. Two of the eight entries reached the release limit: `dot_real_scalar` (0.999 / 1.026, D3852) and `rfft_1024_scalar` (0.989 / 1.076, D3853). The five `equalize` entries went from 1.48 to 1.57 down to 1.34 to 1.44 and stay `dev` (D3850; a faster form for the proxy costs the vector levels, the maintainer's choice, IO14-1). `biquad_scalar` stays at 0.79 / 1.14 (D3855, IO14-2). None reached the goal of 1.00 on both models.

## Goal

Eight scalar entries are above 1.00 of their opponent on a model of the microcontroller proxy `scalar-a72` (AArch64 with the vectorizers off, `cortex-a72` / `cortex-a76`, rule 2 of [rules.md](../rules.md)). They are `dev` in `benches/limits.json` with waivers that name IO6-7. Each becomes as fast as its opponent on both models (`goal`, at most 1.00), at least below the release limit 1.10 (`release`).

| Entry | Opponent (plain scalar C) | Before (ratio, `cortex-a72` / `cortex-a76`) | Cycles per sample, ours vs opponent |
| --- | --- | --- | --- |
| `equalize_scalar` | GNU Radio `linear_equalizer` with `adaptive_algorithm_nlms` (QPSK) | 1.55 / 1.56 | 375.85 vs 242.77 / 458.03 vs 294.12 |
| `equalize_qam16_scalar` | the same on `constellation_rect` 16-QAM | 1.48 / 1.53 | 378.85 vs 256.35 / 460.02 vs 301.21 |
| `equalize_qam64_scalar` | the same, 64-QAM | 1.57 / 1.54 | 402.94 vs 256.35 / 463.02 vs 301.21 |
| `equalize_qam256_scalar` | the same, 256-QAM | 1.54 / 1.52 | 395.93 vs 256.35 / 459.04 vs 301.21 |
| `equalize_qam1024_scalar` | the same, 1024-QAM | 1.54 / 1.52 | 395.93 vs 256.35 / 459.04 vs 301.21 |
| `dot_real_scalar` | CMSIS-DSP 1.18.0 `arm_dot_prod_f32` | 1.00 / 1.12 | 4.03 vs 4.03 / 2.27 vs 2.02 |
| `rfft_1024_scalar` | CMSIS-DSP 1.18.0 `arm_rfft_fast_f32` | 1.04 / 1.13 | 21.07 vs 20.34 / 24.53 vs 21.65 |
| `biquad_scalar` | CMSIS-DSP 1.18.0 `arm_biquad_cascade_stereo_df2T_f32` | 0.79 / 1.14 | 25.27 vs 32.04 / 21.57 vs 18.91 |

The five `equalize` entries were never worked on for the proxy alone (IO6-7; the forms of O6d step 3, D3487, were dropped because they made the vector code slower, D3495).

Not in scope (the maintainer's decisions): `fir_scalar` and `fir_interpolate_real_scalar` (the order of the `f32` sums of the contract, IO6-9), `mul_cq15_scalar` and `mag_sq_q15_scalar` (the rounding with saturation), `fft_cq15_1024` at `neon`, `convert_out_cu8` / `convert_out_real_ru8` at `sse2`, `fft_64` at `avx2-runtime`. The overhead of the run-time dispatch goes into the restructuring, not here. The survey of the SIMD gap report is round O15.

## Method

[rules.md](../rules.md) applies, restated for the round:

- Speed is simulated cycles per sample (`llvm-mca` 23.1.1 with its three patches) on both models of every level. The records come from CI runs of `nightly.yml` with `measure_only`, never from the development machine; local `llvm-mca` runs serve as quick probes only. A partial run is merged into the records with `cargo xtask results merge`.
- The scalar code stays one portable form per kernel (rule 26): no intrinsics, no switch by target or instruction set, `sdrk-core` stays `forbid(unsafe_code)`, no `asm!` (rule 33), no special case by entry name or input class (rule 34).
- The contracts of [kernels.md](../kernels.md) are unchanged: the order of the `f32` sums where a contract fixes it, bit-exactness against `Reference` where a test asks for it, the golden tests. No test, limit or reference is loosened or re-pointed (rule 25).
- The form must stay vectorisable and fast where it is vectorised (rules 16, 27, 28): every change is measured at `scalar-a72` and at every level where the scalar code runs (the SIMD levels, where the scalar entry is the gate of rule 12, and the levels without the vectorizers, `avx2-novec` and `neon-novec`), and `cargo xtask vectorize --check` must pass. A scalar change must not make a SIMD entry of the same kernel fail rule 12, and must not make a vectorised level clearly slower. The trades are weighed by rule 28: about 1 % on one side for clearly larger gains on the other is acceptable in either direction; a larger trade goes to the maintainer with its figures. No SIMD path is switched to the scalar code (rule 29).
- The forms of O6c and O6d that were measured and dropped (D3487 for `equalize`) are not repeated unless a new element changes them; every form tried is recorded with its figures, also when it is not taken.
- An entry that does not reach 1.10 on both models keeps an honest waiver that names a new open item IO14-n; an entry that does becomes `release` (or reaches `goal`), and its waiver is removed.
- Experiments that need a branch of their own run on `o14-exp-*`, listed in the result.

## Steps

1. `equalize_scalar` and its four QAM variants: the per-symbol work of the linear path (the filter part, the window power and step, the weight update with its finite test, the phase tracker) on the proxy, from the `llvm-mca` view of the loop on `cortex-a72` / `cortex-a76`.
2. `dot_real_scalar`: the chain of the contract (`cortex-a76`).
3. `rfft_1024_scalar`: the radix loop that is port bound on `cortex-a76` (IO6d-8).
4. `biquad_scalar`: the recursion on `cortex-a76`.
5. The records of the CI runs merged into `benches/results/cycles`, `benches/limits.json` (statuses and waivers), the cycle tables and the overview page regenerated and checked, decisions, open items, the changelog and the result in this file: every value that moved by more than 1 % and every change of a verdict.

## Result

Cycles per sample, `cortex-a72` / `cortex-a76`, CI run 49846285278 on `o14-scalar-mcu` against the records of `main` `8565dfd2`:

| Entry | main | O14 | Ratio to the opponent | Status |
| --- | --- | --- | --- | --- |
| `equalize_scalar` | 375.85 / 458.03 | 339.38 / 400.43 | 1.398 / 1.361 | `dev` (IO14-1) |
| `equalize_qam16_scalar` | 378.85 / 460.02 | 345.35 / 405.39 | 1.347 / 1.346 | `dev` (IO14-1) |
| `equalize_qam64_scalar` | 402.94 / 463.02 | 368.51 / 408.39 | 1.438 / 1.356 | `dev` (IO14-1) |
| `equalize_qam256_scalar` | 395.93 / 459.04 | 362.49 / 403.39 | 1.414 / 1.339 | `dev` (IO14-1) |
| `equalize_qam1024_scalar` | 395.93 / 459.04 | 362.49 / 403.39 | 1.414 / 1.339 | `dev` (IO14-1) |
| `dot_real_scalar` | 4.03 / 2.27 | 4.03 / 2.08 | 0.999 / 1.026 | `dev` -> `release` |
| `rfft_1024_scalar` | 21.07 / 24.53 | 20.12 / 23.30 | 0.989 / 1.076 | `dev` -> `release` |
| `biquad_scalar` | 25.27 / 21.57 | 25.27 / 21.57 | 0.789 / 1.141 | `dev` (IO14-2) |

Accuracy: every entry keeps its output bit for bit (`equalize`, `dot_real`, the FFTs; `rfft` is unchanged in its arithmetic, only the packing and the bit reversal moved).

### `equalize_scalar` (D3850, D3851)

The weight update runs in quads of fixed length with the flush and the finite test as integer compares on the bits (on `cortex-a72` the floating-point compares and their flags made the update 12 cycles per weight), and the window powers of a run are computed eight windows side by side. The best proxy figure of the round, 1.30 / 1.22, came with the filter part in one pass over the window; it made the vector code of the scalar up to 29 % slower (`equalize_qam16_scalar` at `sse2`, `neon`, `avx2-runtime`, `simd128`) and would fail rule 12 for `equalize_qam1024` and `equalize_qam256` at `neon`, so it is not taken and goes to the maintainer (IO14-1).

The trade of the form taken, at the levels where the scalar code is vectorised (rule 28, more than 1 %): faster at `avx2` (-6 % to -17 %), `avx512` (-5 % to -17 %) and `neon` (up to -3 %); slower on the counter models of `simd128` (`alderlake` +4.9 % to +14.4 %, `znver3` +0.9 % to +3.7 %), `avx2-runtime` (`alderlake` +4.4 % to +10.1 %), `sse2` (`znver2` up to +5.8 %) and `sse4.2` (up to +2.1 %). Without the vectorizers, at `avx2-novec` (the gain of the vectorisation, rule 16), the five entries are faster on `znver3` (-5.1 % to -7.2 %) and slower on `alderlake` (+11.8 % to +16.5 %: `equalize_scalar` 179.48 -> 201.77, `equalize_qam16_scalar` 184.51 -> 206.32, `equalize_qam64_scalar` 201.23 -> 234.41, `equalize_qam256_scalar` and `equalize_qam1024_scalar` 195.08 -> 224.35), the largest loss of the round outside the proxy. The SIMD entries of `equalize` keep rule 12 at every level. This trade is the maintainer's to accept (IO14-1).

### `dot_real_scalar` (D3852)

The products of 32 samples per block before the chain of additions (eight before); `release` on the proxy, no loss at any level.

### `rfft_1024_scalar` (D3853)

The packing of the samples four pairs per step and the bit reversal without bounds checks; `release` on the proxy, the vector levels within 1 % or faster. The post-processing in pairs of bins was faster on the proxy (19.56 / 23.02) but 4 % to 25 % slower at every vector level; not taken.

### `biquad_scalar` (D3855)

Both it and CMSIS-DSP are bound by the floating-point pipes of `cortex-a76`; two forms gave nothing there. It stays `dev` (IO14-2).

## Other records

The run measured `equalize*`, `dot_real*`, `rfft*`, `fft*`, `xcorr*`, `channelize*`, `qam_demod*`, `qam_frame_decode*`, `qam_acquire*`, `psk_demod*` and `biquad*` at every level. Every value that moved by more than 1 % (ours, reference / counter model; the SIMD `equalize` entries listed have the same figures, their comparison moved):

| Entry | Level | main | O14 |
| --- | --- | --- | --- |
| `equalize_qam1024_scalar` | `avx2-novec` | 229.64 / 195.08 | 217.47 / 224.35 |
| `equalize_qam16_scalar` | `avx2-novec` | 211.53 / 184.51 | 196.39 / 206.32 |
| `equalize_qam256_scalar` | `avx2-novec` | 229.64 / 195.08 | 217.47 / 224.35 |
| `equalize_qam64_scalar` | `avx2-novec` | 237.71 / 201.23 | 225.51 / 234.41 |
| `equalize_scalar` | `avx2-novec` | 205.50 / 179.48 | 193.35 / 201.77 |
| `fft_1024_scalar` | `avx2-novec` | 23.37 / 20.90 | 23.17 / 20.62 |
| `fft_4096_scalar` | `avx2-novec` | 26.95 / 23.53 | 26.75 / 23.26 |
| `fft_64_scalar` | `avx2-novec` | 15.57 / 13.73 | 15.42 / 13.47 |
| `rfft_1024_scalar` | `avx2-novec` | 13.36 / 12.24 | 13.27 / 12.07 |
| `xcorr_fft_n4096_scalar` | `avx2-novec` | 79.51 / 69.47 | 78.97 / 68.73 |
| `xcorr_fft_n512_scalar` | `avx2-novec` | 63.37 / 55.21 | 62.88 / 54.50 |
| `channelize_scalar` | `avx2-runtime` | 41.46 / 40.23 | 41.26 / 39.62 |
| `dot_real_scalar` | `avx2-runtime` | 3.03 / 3.15 | 3.03 / 3.06 |
| `equalize_qam1024_scalar` | `avx2-runtime` | 142.37 / 120.83 | 140.03 / 129.04 |
| `equalize_qam16_scalar` | `avx2-runtime` | 121.95 / 113.09 | 116.90 / 118.93 |
| `equalize_qam256_scalar` | `avx2-runtime` | 142.37 / 120.83 | 140.03 / 129.04 |
| `equalize_qam64_scalar` | `avx2-runtime` | 140.07 / 123.58 | 135.02 / 136.06 |
| `equalize_scalar` | `avx2-runtime` | 122.25 / 107.27 | 118.92 / 111.99 |
| `fft_1024_scalar` | `avx2-runtime` | 20.76 / 19.01 | 20.60 / 18.74 |
| `fft_4096_scalar` | `avx2-runtime` | 24.29 / 21.72 | 24.13 / 21.45 |
| `fft_64_scalar` | `avx2-runtime` | 12.69 / 12.06 | 12.58 / 11.81 |
| `rfft_1024_scalar` | `avx2-runtime` | 10.24 / 9.55 | 10.17 / 9.41 |
| `xcorr_fft_n4096_scalar` | `avx2-runtime` | 66.17 / 61.38 | 65.75 / 60.66 |
| `xcorr_fft_n512_scalar` | `avx2-runtime` | 50.06 / 47.02 | 49.69 / 46.34 |
| `channelize_scalar` | `avx2` | 37.23 / 33.85 | 37.07 / 33.38 |
| `equalize_qam1024_scalar` | `avx2` | 141.06 / 135.16 | 132.94 / 117.12 |
| `equalize_qam16_scalar` | `avx2` | 122.03 / 125.05 | 110.82 / 103.04 |
| `equalize_qam256_scalar` | `avx2` | 141.06 / 135.16 | 132.94 / 117.12 |
| `equalize_qam64_scalar` | `avx2` | 146.07 / 139.12 | 134.95 / 118.15 |
| `equalize_scalar` | `avx2` | 115.98 / 118.67 | 104.71 / 98.17 |
| `fft_1024_scalar` | `avx2` | 19.52 / 19.06 | 19.32 / 18.79 |
| `fft_4096_scalar` | `avx2` | 23.10 / 21.67 | 22.89 / 21.40 |
| `fft_64_scalar` | `avx2` | 11.89 / 11.90 | 11.73 / 11.64 |
| `rfft_1024_scalar` | `avx2` | 9.48 / 9.20 | 9.40 / 9.07 |
| `xcorr_fft_n4096_scalar` | `avx2` | 63.16 / 60.01 | 62.62 / 59.27 |
| `xcorr_fft_n512_scalar` | `avx2` | 47.13 / 45.87 | 46.64 / 45.17 |
| `channelize_scalar` | `avx512` | 35.22 / 30.31 | 35.02 / 29.88 |
| `equalize_qam1024_scalar` | `avx512` | 125.30 / 132.91 | 114.16 / 113.44 |
| `equalize_qam16_scalar` | `avx512` | 110.35 / 121.85 | 101.14 / 97.30 |
| `equalize_qam256_scalar` | `avx512` | 125.30 / 132.91 | 114.16 / 113.44 |
| `equalize_qam64_scalar` | `avx512` | 124.34 / 135.92 | 118.21 / 124.54 |
| `equalize_scalar` | `avx512` | 104.01 / 110.71 | 93.21 / 92.15 |
| `fft_1024_scalar` | `avx512` | 18.15 / 17.87 | 18.00 / 17.63 |
| `fft_4096_scalar` | `avx512` | 22.16 / 20.86 | 22.01 / 20.62 |
| `fft_64_scalar` | `avx512` | 9.68 / 10.40 | 9.56 / 10.19 |
| `rfft_1024_scalar` | `avx512` | 8.65 / 8.38 | 8.64 / 8.28 |
| `xcorr_fft_n4096_scalar` | `avx512` | 60.65 / 57.05 | 60.25 / 56.44 |
| `xcorr_fft_n512_scalar` | `avx512` | 43.29 / 41.95 | 42.93 / 41.35 |
| `dot_real_scalar` | `neon-novec` | 4.03 / 2.27 | 4.03 / 2.08 |
| `equalize_qam1024_scalar` | `neon-novec` | 395.93 / 459.04 | 362.49 / 403.39 |
| `equalize_qam16_scalar` | `neon-novec` | 378.85 / 460.02 | 345.35 / 405.39 |
| `equalize_qam256_scalar` | `neon-novec` | 395.93 / 459.04 | 362.49 / 403.39 |
| `equalize_qam64_scalar` | `neon-novec` | 402.94 / 463.02 | 368.51 / 408.39 |
| `equalize_scalar` | `neon-novec` | 375.85 / 458.03 | 339.38 / 400.43 |
| `fft_1024_scalar` | `neon-novec` | 32.96 / 37.84 | 32.54 / 37.63 |
| `fft_4096_scalar` | `neon-novec` | 37.22 / 42.10 | 36.79 / 41.87 |
| `fft_64_scalar` | `neon-novec` | 21.52 / 23.62 | 21.13 / 23.47 |
| `rfft_1024_scalar` | `neon-novec` | 21.07 / 24.53 | 20.12 / 23.30 |
| `xcorr_fft_n512_scalar` | `neon-novec` | 102.64 / 117.04 | 101.59 / 116.56 |
| `equalize_qam1024_scalar` | `neon` | 252.46 / 186.09 | 251.12 / 179.70 |
| `equalize_qam16_scalar` | `neon` | 221.29 / 184.09 | 220.96 / 178.71 |
| `equalize_qam256_scalar` | `neon` | 252.46 / 186.09 | 251.12 / 179.70 |
| `equalize_qam64_scalar` | `neon` | 244.37 / 189.01 | 244.03 / 181.68 |
| `equalize_scalar` | `neon` | 216.21 / 183.98 | 216.91 / 178.68 |
| `fft_1024_scalar` | `neon` | 33.58 / 34.04 | 33.35 / 33.58 |
| `fft_4096_scalar` | `neon` | 37.84 / 38.05 | 37.60 / 37.56 |
| `fft_64_scalar` | `neon` | 22.43 / 20.36 | 22.21 / 19.96 |
| `xcorr_fft_n4096_scalar` | `neon` | 113.30 / 112.39 | 112.66 / 111.11 |
| `xcorr_fft_n512_scalar` | `neon` | 89.58 / 85.30 | 89.01 / 84.15 |
| `dot_real_scalar` | `scalar-a72` | 4.03 / 2.27 | 4.03 / 2.08 |
| `equalize_qam1024_scalar` | `scalar-a72` | 395.93 / 459.04 | 362.49 / 403.39 |
| `equalize_qam16_scalar` | `scalar-a72` | 378.85 / 460.02 | 345.35 / 405.39 |
| `equalize_qam256_scalar` | `scalar-a72` | 395.93 / 459.04 | 362.49 / 403.39 |
| `equalize_qam64_scalar` | `scalar-a72` | 402.94 / 463.02 | 368.51 / 408.39 |
| `equalize_scalar` | `scalar-a72` | 375.85 / 458.03 | 339.38 / 400.43 |
| `fft_1024_scalar` | `scalar-a72` | 32.96 / 37.84 | 32.54 / 37.63 |
| `fft_4096_scalar` | `scalar-a72` | 37.22 / 42.10 | 36.79 / 41.87 |
| `fft_64_scalar` | `scalar-a72` | 21.52 / 23.62 | 21.13 / 23.47 |
| `rfft_1024_scalar` | `scalar-a72` | 21.07 / 24.53 | 20.12 / 23.30 |
| `xcorr_fft_n512_scalar` | `scalar-a72` | 102.40 / 116.82 | 101.35 / 116.34 |
| `equalize_qam1024_scalar` | `simd128` | 149.03 / 126.62 | 153.77 / 144.83 |
| `equalize_qam16_scalar` | `simd128` | 128.94 / 113.58 | 133.70 / 125.78 |
| `equalize_qam256_scalar` | `simd128` | 149.03 / 126.62 | 153.77 / 144.83 |
| `equalize_qam64_scalar` | `simd128` | 150.16 / 135.25 | 153.77 / 145.57 |
| `equalize_scalar` | `simd128` | 125.74 / 112.14 | 126.82 / 117.76 |
| `fft_1024_scalar` | `simd128` | 34.51 / 30.34 | 34.09 / 30.22 |
| `fft_4096_scalar` | `simd128` | 41.50 / 36.42 | 41.08 / 36.30 |
| `fft_64_scalar` | `simd128` | 22.35 / 18.98 | 21.98 / 18.89 |
| `rfft_1024_scalar` | `simd128` | 16.89 / 15.04 | 16.72 / 14.95 |
| `xcorr_fft_n512_scalar` | `simd128` | 85.93 / 75.69 | 84.84 / 75.37 |
| `dot_real_scalar` | `sse2` | 4.16 / 3.15 | 4.06 / 3.06 |
| `equalize_qam1024_scalar` | `sse2` | 182.45 / 177.05 | 180.36 / 180.82 |
| `equalize_qam16_scalar` | `sse2` | 170.45 / 168.17 | 167.31 / 169.77 |
| `equalize_qam256_scalar` | `sse2` | 182.45 / 177.05 | 180.36 / 180.82 |
| `equalize_qam64_scalar` | `sse2` | 190.62 / 180.29 | 182.42 / 178.82 |
| `equalize_scalar` | `sse2` | 165.54 / 165.26 | 158.31 / 174.83 |
| `dot_real_scalar` | `sse4.2` | 4.16 / 3.15 | 4.07 / 3.06 |
| `equalize_qam1024_scalar` | `sse4.2` | 159.18 / 158.86 | 162.55 / 162.21 |
| `equalize_qam16_scalar` | `sse4.2` | 149.09 / 146.32 | 143.17 / 144.40 |
| `equalize_qam256_scalar` | `sse4.2` | 159.18 / 158.86 | 162.55 / 162.21 |
| `equalize_qam64_scalar` | `sse4.2` | 167.15 / 157.84 | 169.58 / 160.77 |
| `equalize_scalar` | `sse4.2` | 141.45 / 138.81 | 134.90 / 141.06 |
| `fft_64_scalar` | `sse4.2` | 15.16 / 15.84 | 14.99 / 15.69 |

Verdict changes: `dot_real_scalar` and `rfft_1024_scalar` at `scalar-a72` from `dev` to `release`. Rule 12b (`cargo xtask check cycles`): the five `equalize` scalar entries at `avx2-runtime` on `alderlake`, +4.4 % to +10.1 % (a report). `cargo xtask vectorize --check` passes.

Experiment branches: `o14-exp-eq1`, `o14-exp-eq-nopower`, `o14-exp-eq-nodot`, `o14-exp-eq-upd`, `o14-exp-eq-upd2`, `o14-exp-eq-all2`, `o14-exp-small1`, `o14-exp-rf-pack`, `o14-exp-rf-post`, `o14-exp-rf-bitrev`, `o14-exp-bq1`.

## Open items

- IO14-1: the `equalize` entries on the proxy and the trade at the vector levels, for the maintainer.
- IO14-2: `biquad_scalar` on `cortex-a76`.
