# O13 — the CU8 conversions at sse2 and the CQ15 FFT at neon within the trade limit

> Plan: the four entries below · Decisions D3820 to D3839 (used: D3820 to D3823) · Open items IO13-n (none used)

> **Status: done, awaiting review (2026-12-16)**, the maintainer's order of 2026-12-16 ("ja, (b) versuchen, danach O13"). One of the four entries reached the trade limit: `fft_cq15_1024_full_scale` at `neon` is `release` with a `contract_trade` (D3820). `convert_out_cu8` and `convert_out_real_ru8` at `sse2` are 4 % faster but stay `dev` at 1.200 and 1.207 on `skylake` (D3821, D3822). `fft_cq15_1024` at `neon` stays `dev` at 1.270 (D3823). `fft_cq15_1024_default` at `neon` and both `CU8` entries at `sse4.2` became faster as well.

## Goal

Four entries were `dev` above the release limit, each with a stated reason. They become light-blue trades if they reach 1.20 of their opponent on both models of their level (the trade limit stays 1.20):

| Entry, level | Trade | Opponent | Before (ratio) |
| --- | --- | --- | --- |
| `convert_out_cu8`, `sse2` | contract (`CU8`: NaN as 128, the exact `f64` rounding) | VOLK `volk_32f_s32f_x2_convert_8u` | 1.252 / 1.225 |
| `convert_out_real_ru8`, `sse2` | contract (the same) | VOLK | 1.260 / 1.233 |
| `fft_cq15_1024_full_scale`, `neon` | contract (range check and saturation) | Ne10 `ne10_fft_c2c_1d_int16_neon` | 1.226 / 0.905 |
| `fft_cq15_1024`, `neon` | accuracy (block floating point, +20.7 dB) | Ne10 | 1.270 / 1.010 |

## Method

[rules.md](../rules.md) applies, restated for the round:

- Speed is cycles per sample from `llvm-mca` 23.1.1 with its three patches, on both models of the level (`skylake` / `znver2` at `sse2` and `sse4.2`, `cortex-a72` / `cortex-a76` at `neon`). Every figure comes from a CI run (`nightly.yml` with `measure_only`); nothing was measured on the development machine.
- Contracts and accuracy are unchanged: `CU8` stays bit-exact against the `f64` formula, fixed scaling of the `CQ15` FFT keeps its tests. No switch to the scalar code, no `asm!`, no special cases.
- The forms of IO2-19 (D3210, D3771), I13.1-12 and IO2-27 (D3201, D3250, D3748) were not repeated.
- Every experiment ran on a branch of its own (`o13-exp-*`, `o13-probe-*`); the forms not taken are recorded with their figures.

## Result

Cycles per sample, reference / counter model, CI run 49744362171 against the records of `main` `72a3bc5c` (the same figures as CI run 49698075900 on `main` `b97286b9`, before the round was moved onto `72a3bc5c`):

| Entry, level | main | O13 | Ratio to the opponent | Status |
| --- | --- | --- | --- | --- |
| `convert_out_cu8`, `sse2` | 1.5885 / 1.5549 | 1.5229 / 1.4920 | 1.200 / 1.176 | `dev` |
| `convert_out_real_ru8`, `sse2` | 0.8064 / 0.7893 | 0.7720 / 0.7558 | 1.207 / 1.181 | `dev` |
| `convert_out_cu8`, `sse4.2` | 1.5707 / 1.5237 | 1.5229 / 1.4920 | 1.142 / 1.071 | `release` (contract trade) |
| `convert_out_real_ru8`, `sse4.2` | 0.7971 / 0.7730 | 0.7716 / 0.7551 | 1.152 / 1.079 | `release` (contract trade) |
| `fft_cq15_1024_full_scale`, `neon` | 10.9610 / 9.0600 | 9.9044 / 8.1773 | 1.108 / 0.817 | `dev` -> `release` (contract trade) |
| `fft_cq15_1024_default`, `neon` | 10.1801 / 8.4646 | 9.9044 / 8.1773 | 1.108 / 0.817 | `release` (accuracy trade) |
| `fft_cq15_1024`, `neon` | 11.3530 / 10.1186 | 11.3525 / 10.1079 | 1.270 / 1.009 | `dev` |

Accuracy: `fft_cq15_1024_full_scale` 59.88 -> 60.18 dB (Ne10 56.90 dB); every other entry keeps its SNR, `fft_cq15_1024_default` its output bit for bit.

### The CQ15 FFT at neon, fixed scaling (D3820)

Fixed scaling made a pass over the input to decide whether the input is beyond `STAGE_LIMIT` (magnitude up to `sqrt 2`). The first stage now always halves both levels of its adds, which no input can take out of range, and tracks the largest squared magnitude of its output. An output beyond the limit takes the over-range plan from the second stage on (scaled by `2^-3`, the halving owed until a later stage gives it back). The full-scale workload no longer takes the over-range plan, which also makes it more accurate.

### CU8 at sse2 and sse4.2 (D3821, D3822)

The two bytes that the conversion gets wrong (0 where a tiny negative value must give -1, and `i32::MIN` above the range) are corrected with one byte compare and an add instead of the signed minimum with a bound byte. All four vectors of a block take the `Fresh` form. Nineteen forms were measured; the one taken is the fastest on both models. `skylake` stays above 1.20 at `sse2`, by 0.02 % for `convert_out_cu8` and by 0.6 % for `convert_out_real_ru8`, so both stay `dev` as the maintainer accepted in D3771. The forms not taken are in D3822.

### Block floating point at neon (D3823)

The direction of the transform as a constant of the stage code gave 11.25 / 10.16 and made fixed scaling slower; not taken. Two probes, not for merge, measured the parts of the tracking: without the tracking of the middle stages 10.76 / 9.08, without the pass over the input 10.75 / 9.52. Each costs about 5 % on `cortex-a72`, together about 10 %, more than the 5.5 % that the trade needs, but both decide the shifts that hold the 65.47 dB. The entry stays `dev` with I13.1-12 and IO2-27.

## Other records

The run measured the entries `convert_out_cu8*`, `convert_out_real_ru8*` and `fft_cq15_1024*` at `sse2`, `sse4.2` and `neon`. Every value that moved by more than 1 % is in the table above; the `_scalar` entries and the `CQ15` FFT at `sse2` and `sse4.2` did not move. Verdict changes: `fft_cq15_1024_full_scale` at `neon` from `dev` to `release`. Rule 12b, `cargo xtask check cycles` against `main`: 0 entries more than 1 % slower at `avx2-runtime`.

## Open items

- I13.1-12 and IO2-27: updated (D3820, D3823); what is left is the block-float entry.
- No new item.
