# O14 — the scalar code on the microcontroller proxy

> Plan: the eight scalar entries below · Decisions D3850 to D3879 · Open items IO14-n

> **Status: in progress (2026-12-16)**, the maintainer's order of 2026-12-16 ("go") to the plan of rounds O14 and O15. This file holds the specification; the result follows below it when the round is done.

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
