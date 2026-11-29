# O3c — The CQ15 SIMD FFT against the real fallback (block floating point)

> Plan: [M13.1](M13.1-cycles-only.md) (cycles per sample, the like-with-like statuses of D2764 to D2779) · Previous round: [O3b](O3b-cycle-optimisation.md) · Open items it works on: IO3-3, IO2-27 ([open-items.md](../open-items.md)), issue #203 (the kernel gap inventory)

> **Status: ready for review (2026-11-29)**: IO3-3 closed (D3250, D3251); `fft_cq15_1024` at `neon` faster and more accurate (1.274 / 1.010 of Ne10, was 1.322 / 1.012; 65.47 dB, was 63.54 dB); x86 information entries 1.5 % to 20 % slower for 1.9 dB, `simd128` 8.5 % more instructions; decisions D3250 to D3253, no new open item

## Goal

The maintainer's order of 2026-11-29 ("ja, so machen und O3c starten"): O3b (D3200) made the block floating point of the `CQ15` FFT fallback much more accurate, so the SIMD paths fell 8.27 dB below it on the extreme inputs of `backend_vs_fallback_fft`, and O3b measured them against a copy of the old fallback instead (`bfp_radix2_model`, IO3-3). The maintainer judged that as sugar-coating: the test must measure the SIMD path against the fallback the library ships. So:

1. Every backend with its own `CQ15` block-float FFT (`sse2`, `sse4.2`, `avx2`, `avx512`, `neon`, `simd128`) gets enough of the fallback's block-floating-point method (D3200) to pass the restored test.
2. `backend_vs_fallback_fft` against the real fallback with the original 8 dB bound, `bfp_radix2_model` removed, IO3-3 closed.
3. The cost measured in CI on both models of every level.

The maintainer's direction of the same day, after the first measurement of the full method (CI run 46254271121): just enough accuracy at the least cost (the test needs the SIMD path within 8 dB of the real fallback), `neon` not worse than 1.32 / 1.01 of Ne10 without his decision, x86 close to today; the same algorithm for every input of a scaling, with no special case for test inputs; every data-dependent choice must follow from the documented block-floating-point rule.

## Rules

As in [O3b](O3b-cycle-optimisation.md#rules): speed is cycles per sample (`llvm-mca` with the corrections of D942) on the reference model and the counter-model of the level, instructions only at `simd128`; the status only against a foreign library, our own code information; accuracy first; numeric contracts unchanged without the maintainer; no test, limit or bound is loosened, and no test reference is re-pointed. Measurements of record from CI. Decision numbers D3250 to D3299.

## Results

### The method (D3250)

Every stage takes its shift from the tracked largest `re^2 + im^2` (an upper bound of it at `sse2` and `neon`) by the rule of the fallback (D3200). The first and the last stage take the form of the fallback: the twiddle products in `i32` without rounding, the sums in `i32`, rounded once to the output, no saturation. They differ from it in `w^3k` (the rounded product of `w^k` and `w^2k`, not the table) and in a floor of the products far below the output LSB before that rounding. The stages between them keep the `i16` form with the twiddle products rounded per part (saturating at the edge of the range), with `w^2k` from the table. The margin to the 8 dB bound was measured on the case's fixed inputs only (its seed, the forward direction). The form of a stage follows from its place (and, for the exact first stage, from its shift: plain adds for 0 and the rounding halving add for 1 give the exact result in `i16` lanes); nothing depends on the class of the input.

### Accuracy

The largest gap of `backend_vs_fallback_fft` (block floating point, inputs outside the contract; bound 8 dB):

| Level | Before O3c (dB) | After (dB) |
| --- | --- | --- |
| `sse2` | 8.27 at N = 64 (O3b) | 5.71 |
| `sse4.2`, `avx2`, `avx512`, `neon`, `simd128` | 8.57 at `avx2` | 7.31 |

SNR on the input of the measurement binary (`fft_cq15_1024`): 65.47 dB at every level but `sse2` (67.19 dB), against 63.54 dB (65.30 dB) before; the fallback 72.45 dB. The contract tests (58 dB tone, 55 dB noise) and every golden and accuracy guard are unchanged and pass at every level.

### Cycles (the full CI run 46291682479, every entry and level, `count_wasm32`, `count_m4_qemu`)

| Entry | Level | Before (cycles per sample, ref. / counter) | After (cycles per sample, ref. / counter) | Ratio after | Status |
| --- | --- | --- | --- | --- | --- |
| `fft_cq15_1024` | `neon` | 11.78 / 10.13 | 11.35 / 10.12 | 1.274 / 1.010 of Ne10 (was 1.322 / 1.012) | `dev` (unchanged) |
| `fft_cq15_1024` | `sse2` | 8.83 / 9.73 | 9.30 / 10.15 | 0.176 / 0.161 of KissFFT | `info` |
| `fft_cq15_1024` | `sse4.2` | 6.35 / 7.29 | 7.60 / 8.48 | 0.144 / 0.135 of KissFFT | `info` |
| `fft_cq15_1024` | `avx2` | 2.46 / 2.79 | 2.80 / 3.05 | 0.061 / 0.063 of KissFFT | `info` |
| `fft_cq15_1024` | `avx512` | 2.32 / 2.66 | 2.55 / 2.70 | 0.056 / 0.056 of KissFFT | `info` |
| `fft_cq15_1024` (instructions per sample) | `simd128` | 48.93 | 53.07 | 0.12 of KissFFT | `info` |

Fixed scaling (`fft_cq15_1024_default`, `fft_cq15_1024_full_scale`) runs separate code since D3252 and keeps its cycles at `neon` (10.18 / 8.46) and `avx2` (2.29 / 2.32); `sse2` takes 7.68 / 7.84 against 7.38 / 7.76 (the body of fixed scaling without the block-floating-point arms, accepted by the maintainer, CI run 46306804480) and `sse4.2` 5.42 / 6.30 against 5.31 / 5.95 (information). The fallbacks and the Cortex-M4 counts are unchanged. Every SIMD entry stays far below its fallback (D321).

### Tried and not taken (D3253)

The full method of D3200 in every stage (0.11 dB, but `neon` 1.83 / 1.56 of Ne10 and x86 up to 1.78 times today); the `i16` form with only the shift rule of the fallback (8.57 dB); exact first stage only (8.52 dB), last stage only (7.40 dB), last two stages (7.09 dB, slower at `neon`); halving adds with full-precision twiddles (4.45 dB, but a coherent rounding bias puts a full-scale tone below the 58 dB contract).

## Tests

- `backend_vs_fallback_fft` (`sdrk-testkit`): the backend's block floating point against the real fallback with the bound of 8 dB, as before O3b; `bfp_radix2_model` removed (D3251).
- The `CQ15` FFT tests of `sdrk-backend-simd` (`fft`, `fft_q15_generic`, `fft_q15_accuracy`) pass at `sse2`, `sse4.2`, `avx2`, `avx512` (SDE), `neon` (QEMU) and `simd128` (wasmtime).

## Open items

- Closed: IO3-3 (D3250, D3251).
- Updated, open: IO2-27 (`fft_cq15_1024` at `neon` 1.274 / 1.010, still above the 1.20 of the accuracy trade).
- No new open item.
