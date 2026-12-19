# O18 — the chains `ddc`, `duc` and `fm_demod`: measured as they run, then dispatched once

> Plan: the two parts below · Decisions D4070 to D4099 · Open items IO18-n

> **Status: done, awaiting review (2026-12-19)**: part 1 reached, the six chains measured at every level, all `release` (`fm_demod_cq15` `info`), every one below its `_scalar` and its opponent; part 2 not taken (a trade, IO18-2; parked on 2026-12-19 by D4060: the maintainer keeps the chains as they are, "alles a"). Branch `o18-chains-2` (`o18-chains` rebased onto `main`), pull request #304 (replaces #303); D4070 to D4074; IO18-1, IO18-2. The maintainer's order of 2026-12-18, verbatim "ja, Schritt 9 raus aus R1, eigene Runde DAVOR" ("yes, step 9 out of R1, a round of its own BEFORE it"), given on the remark that the chains have no clean benchmark yet. Step 9 of the restructure R1 moves here; R1 waits until this round is merged. The blocks (one dispatch per block) are not part of this round (a later round, the maintainer's decision 5a).

## Goal

The fused kernels `ddc` (`rotate`, then `fir_decimate`), `duc` (`fir_interpolate`, then `rotate`) and `fm_demod` (`quad_demod`, then `deemphasis`), each for `C32` and `CQ15`, are chains of single kernels ([kernels.md](../kernels.md): bit-exact to the chain of the single kernels of the same implementation). Today they are measured only as their scalar entries (`ddc_scalar`, `ddc_cq15_scalar`, `duc_scalar`, `duc_cq15_scalar`, `fm_demod_scalar`, `fm_demod_cq15_scalar`). How fast they run with the SIMD kernels, which is what every user of the facade and of the blocks runs, is measured nowhere.

1. **A clean benchmark first.** The SIMD entries `ddc`, `ddc_cq15`, `duc`, `duc_cq15`, `fm_demod` and `fm_demod_cq15` at every SIMD level (`sse2`, `sse4.2`, `avx2`, `avx2-runtime`, `avx512`, `neon`, `simd128`), measuring the chain as the facade runs it (the dispatched SIMD kernels of the parts). Each is judged under rule 12 against its `_scalar` entry and against a foreign opponent that does the same work, built as every opponent of its level (rules 6, 6a, 8), with the accuracy rules (rules 22 to 24).
2. **Then "dispatch once".** The chain chooses the SIMD level once and runs all its parts inside the function of that level: no dispatch per part, no crossing of the boundary between the generic code and the backend per part. Measured in CI; kept only if it is faster on both models without a loss above 1 % elsewhere (larger trades go to the maintainer with their figures, rule 28), and only with the bits of today's chain.

## Method

[rules.md](../rules.md) applies, restated for the round:

- Speed is simulated cycles per sample (`llvm-mca` 23.1.1 with its three patches) on both core models of each level. Every figure of record comes from a CI run of `nightly.yml` with `measure_only` (`-f kernels=<list> -f levels=all`), its partitions merged with `cargo xtask results merge`; nothing long is measured on the development machine.
- No special case by entry name or input class (rule 34), no `asm!` (rule 33), no switch of a SIMD path to the scalar code (rule 29), no test, limit, guard or reference loosened or re-pointed (rule 25). The contracts and the accuracy of the kernels are unchanged (rule 24).
- The opponents are built as every opponent of their level by `benches/refs/build.sh`, with the pinned versions of the libraries; no build of their own.
- Every value that moves by more than 1 % and every change of a verdict is reported. Experiments run on branches named `o18-exp-*`, listed in the result with their CI runs.

## Part 1: the entries and their opponents

### The measured side

The new entries use the workloads of their `_scalar` entries (`benches/kernels/src/fused_family.rs`), unchanged: `ddc` mixes `n` noise samples by the oscillator of `rotate` and decimates them by 10 with 127 taps; `duc` interpolates noise by 2 with 128 taps into `n` outputs and mixes them; `fm_demod` demodulates the frequency-modulated carrier of `quad_demod` and de-emphasises it with 75 us at 48 kHz. The measured side is `Sdrk` (the facade), as for every SIMD entry: at a SIMD level it runs `sdrk::fused::*_chained` over the dispatched SIMD kernels of the parts (and the scalar `deemphasis` `Q15`, which has no SIMD path).

By the rule of the bench list (`benches/kernels/src/lib.rs`, `KERNELS`), a `<kernel>_scalar` entry takes the seed of `<kernel>`, so that both entries run on the same input. With the new entries the six `_scalar` entries get the input of their new base entries (new noise of the same distribution). Their records are measured again in the same CI run; every change above 1 % is reported.

### The opponents

`C32`: no library has the chain as one function. The opponent of an entry at a level is the composition of the judged opponents of its parts at that level, chained with the hand-over of the chain (the output of the first part is the input of the second), the same work as ours:

| Entry | Levels | Judged opponent |
| --- | --- | --- |
| `ddc` | every level | VOLK's `volk_32fc_s32fc_x2_rotator2_32fc`, then `volk_32fc_32f_dot_prod_32fc_a` per output as GNU Radio's `fir_filter_ccf` with decimation calls it: GNU Radio's `rotator_cc` followed by its decimating `fir_filter_ccf` (the judged opponents of `rotate` and `fir_decimate`) |
| `duc` | every level | `volk_32fc_32f_dot_prod_32fc_a` per output as GNU Radio's `interp_fir_filter_ccf` calls it, then `volk_32fc_s32fc_x2_rotator2_32fc` (the judged opponents of `fir_interpolate` and `rotate`) |
| `fm_demod` | `avx2`, `neon` | `volk_32fc_x2_multiply_conjugate_32fc` and `volk_32fc_s32f_atan2_32f` (GNU Radio's `quadrature_demod_cf` with VOLK), then KFR's one-section `iir` with the `alpha` of ours (the judged opponents of `quad_demod` and `deemphasis`) |
| `fm_demod` | `sse2`, `sse4.2` | the conjugate product (KFR's at `sse2`, VOLK's at `sse4.2`) and SLEEF's `atan2f_u10` of the level, then KFR's `iir` (the same parts) |
| `fm_demod` | `avx512`, `simd128` | KFR's `carg(a cconj(b))` of the level, then KFR's `iir` (the same parts) |

The VOLK compositions keep the records' check of the protokernels: where VOLK's machine of a level runs a `generic` protokernel (`rotator2` at `sse2` and `sse4.2`, every function on wasm32), the entry carries the mark `unequal` (rule 6a), as `rotate` does. GNU Radio's `fm_deemph` (a first-order filter with the zero of the bilinear transform, another filter than ours) is not the judged de-emphasis: KFR's `iir` runs the filter of ours. liquid-dsp is not added: its decimator and its mixing functions are not in the reference build, and its interpolator alone would make no chain.

`CQ15`: no SIMD library has a `Q15` rotation, a `Q15` polyphase filter for complex samples or a `Q15` de-emphasis. The entries `ddc_cq15` and `duc_cq15` have our scalar as their measured comparison and are judged by check B (rule 6a) against the foreign opponent of their `_scalar` entry at the level, the CMSIS-DSP composition of D3489 (portable C, marked `unequal`). `fm_demod_cq15` has no foreign opponent (its `_scalar` entry is compared with itself): it is `info` against our scalar.

`avx2-runtime` is judged like `avx2` against the opponent of the entry's `avx2` record (rule 13), and rule 12a compares each entry with its `_scalar` of the run-time build.

### Statuses

The statuses follow the records of the first CI run of the new entries: `release` within 1.10 of the judged opponent on both models; above it the entry is red (rule 10) and gets an open item IO18-n with its figures, no status or limit chosen to pass. Rule 12 must hold against the `_scalar` entries; a miss is reported with its cause, never hidden by a switch to the scalar.

## Part 2: one dispatch per chain

Today `Sdrk` builds each chain in `sdrk_core::fused::*_chained` from its single kernels, and each part crosses into the backend and dispatches (`dispatch!`) on its own. The form of this part:

- The backend gets `Ddc`, `Duc` and `FmDemod` for `C32` and `CQ15`: one dispatch per call, and inside the function of the level the code of the parts on that level's token, in the order and with the state handling of `*_chained` (so the bits are those of today's chain by construction, and the tests compare them with the chain of the backend's single kernels at every level).
- The facade delegates the fused kernels to the backend where it has them (`Fast`), instead of chaining.

Measured in CI at every level (the six SIMD entries and every entry whose code changes); kept only if faster on both models of a level without a loss above 1 % elsewhere; otherwise taken back and recorded with its figures, as O12 did for the FFT.

## Steps

1. This specification.
2. Part 1: the six entries in the bench plan (`xtask/src/bench.rs`) and the measurement binary, the composed opponents, local probes of the accuracy and the build at every target.
3. Part 1: the CI run of record, the records merged, the statuses in `benches/limits.json`, the cycle tables (`python3 benches/cycle_tables.py`, `--check`), the overview page checked (`benches/cycles_page.py`, `benches/verify_cycles_page.py`, no difference).
4. Part 2 on an experiment branch `o18-exp-dispatch-once`: the backend chains, the tests, the CI run, the comparison; taken or taken back.
5. Decisions, open items, the changelog and the result in this file.

## Result

Records: CI run 50418470352 (head `788b7b05`, the six entries and their `_scalar` entries at every level, merged). Experiment: CI run 50423126412 of `o18-exp-dispatch-once` (head `5f72437e`). Cycles per sample, reference / counter model.

### Part 1: the chains as they run (D4070 to D4072)

| Entry | Level | ours | judged opponent | ratio | `_scalar` | status |
| --- | --- | --- | --- | --- | --- | --- |
| `ddc` | `sse2` | 8.95 / 8.07 | 28.25 / 29.51 | 0.317 / 0.273 | 18.53 / 19.07 | release, `unequal` |
| `ddc` | `sse4.2` | 8.94 / 8.05 | 30.08 / 30.56 | 0.297 / 0.263 | 24.71 / 25.34 | release, `unequal` |
| `ddc` | `avx2` | 3.08 / 2.65 | 64.76 / 19.24 | 0.048 / 0.138 (flagged, IO18-1) | 12.90 / 15.65 | release |
| `ddc` | `avx2-runtime` | 3.10 / 2.67 | 64.76 / 19.24 | 0.048 / 0.139 (flagged, IO18-1) | 13.40 / 13.97 | release |
| `ddc` | `avx512` | 2.76 / 2.00 | 64.96 / 22.84 | 0.042 / 0.088 (flagged, IO18-1) | 11.70 / 12.59 | release |
| `ddc` | `neon` | 12.63 / 11.05 | 25.19 / 20.62 | 0.501 / 0.536 | 39.11 / 28.86 | release |
| `ddc` | `simd128` | 13.49 / 10.56 | 67.83 / 63.59 | 0.199 / 0.166 | 26.44 / 26.36 | release, `unequal` |
| `duc` | `sse2` | 38.47 / 36.25 | 102.37 / 105.22 | 0.376 / 0.344 | 50.81 / 55.49 | release, `unequal` |
| `duc` | `sse4.2` | 38.47 / 36.25 | 111.24 / 115.00 | 0.346 / 0.315 | 56.99 / 61.76 | release, `unequal` |
| `duc` | `avx2` | 13.32 / 12.16 | 123.16 / 82.68 | 0.108 / 0.147 (flagged, IO18-1) | 21.13 / 20.16 | release |
| `duc` | `avx2-runtime` | 13.31 / 12.16 | 123.16 / 82.68 | 0.108 / 0.147 (flagged, IO18-1) | 43.49 / 38.56 | release |
| `duc` | `avx512` | 12.00 / 8.08 | 124.68 / 108.50 | 0.096 / 0.074 (flagged, IO18-1) | 21.25 / 18.13 | release |
| `duc` | `neon` | 45.58 / 30.68 | 143.49 / 117.35 | 0.318 / 0.261 | 116.71 / 76.12 | release |
| `duc` | `simd128` | 41.44 / 33.84 | 267.64 / 243.76 | 0.155 / 0.139 | 63.20 / 57.85 | release, `unequal` |
| `fm_demod` | `sse2` | 13.66 / 15.01 | 80.23 / 68.64 | 0.170 / 0.219 | 74.26 / 66.30 | release |
| `fm_demod` | `sse4.2` | 12.28 / 13.54 | 80.28 / 67.09 | 0.153 / 0.202 | 70.66 / 63.21 | release |
| `fm_demod` | `avx2` | 4.89 / 4.00 | 93.24 / 24.66 | 0.052 / 0.162 (flagged, IO18-1) | 55.43 / 51.60 | release |
| `fm_demod` | `avx2-runtime` | 4.94 / 3.99 | 93.24 / 24.66 | 0.053 / 0.162 (flagged, IO18-1) | 55.09 / 56.43 | release |
| `fm_demod` | `avx512` | 3.84 / 3.43 | 89.34 / 17.91 | 0.043 / 0.191 (flagged, IO18-1) | 58.90 / 61.62 | release |
| `fm_demod` | `neon` | 20.54 / 10.00 | 22.37 / 16.96 | 0.918 / 0.590 | 92.31 / 87.44 | release |
| `fm_demod` | `simd128` | 12.19 / 11.77 | 98.52 / 29.76 | 0.124 / 0.395 (flagged, IO18-1) | 89.42 / 76.28 | release |
| `ddc_cq15` | `sse2` | 10.66 / 11.12 | 63.19 / 61.62 | 0.169 / 0.180 | 40.75 / 46.04 | release, `unequal` |
| `ddc_cq15` | `sse4.2` | 7.47 / 8.38 | 63.63 / 56.94 | 0.117 / 0.147 | 38.31 / 43.97 | release, `unequal` |
| `ddc_cq15` | `avx2` | 3.57 / 4.31 | 96.58 / 45.34 | 0.037 / 0.095 (flagged, IO18-1) | 29.37 / 29.77 | release, `unequal` |
| `ddc_cq15` | `avx2-runtime` | 3.73 / 4.47 | 96.58 / 45.34 | 0.039 / 0.098 (flagged, IO18-1) | 38.20 / 36.50 | release, `unequal` |
| `ddc_cq15` | `avx512` | 2.80 / 3.28 | 89.38 / 48.37 | 0.031 / 0.068 (flagged, IO18-1) | 20.75 / 26.72 | release, `unequal` |
| `ddc_cq15` | `neon` | 19.54 / 15.71 | 95.99 / 90.16 | 0.204 / 0.174 | 29.23 / 29.88 | release, `unequal` |
| `ddc_cq15` | `simd128` | 9.90 / 10.14 | 87.06 / 84.91 | 0.114 / 0.119 | 39.42 / 58.20 | release, `unequal` |
| `duc_cq15` | `sse2` | 41.11 / 46.48 | 175.29 / 200.21 | 0.235 / 0.232 | 150.22 / 220.32 | release, `unequal` |
| `duc_cq15` | `sse4.2` | 31.60 / 35.50 | 173.52 / 198.74 | 0.182 / 0.179 | 147.90 / 218.32 | release, `unequal` |
| `duc_cq15` | `avx2` | 17.07 / 23.01 | 166.60 / 163.53 | 0.102 / 0.141 | 91.03 / 87.82 | release, `unequal` |
| `duc_cq15` | `avx2-runtime` | 18.01 / 23.96 | 166.60 / 163.53 | 0.108 / 0.147 | 145.88 / 145.87 | release, `unequal` |
| `duc_cq15` | `avx512` | 16.31 / 18.29 | 164.72 / 163.64 | 0.099 / 0.112 | 50.66 / 65.15 | release, `unequal` |
| `duc_cq15` | `neon` | 87.27 / 71.77 | 221.04 / 214.26 | 0.395 / 0.335 | 141.93 / 161.00 | release, `unequal` |
| `duc_cq15` | `simd128` | 39.85 / 41.98 | 193.73 / 179.29 | 0.206 / 0.234 | 167.37 / 161.60 | release, `unequal` |
| `fm_demod_cq15` | `sse2` | 27.37 / 30.22 | none (our scalar) | — | 102.56 / 107.73 | info |
| `fm_demod_cq15` | `sse4.2` | 19.81 / 21.01 | none (our scalar) | — | 103.03 / 107.73 | info |
| `fm_demod_cq15` | `avx2` | 11.44 / 11.12 | none (our scalar) | — | 84.35 / 73.80 | info |
| `fm_demod_cq15` | `avx2-runtime` | 11.51 / 11.14 | none (our scalar) | — | 87.36 / 78.40 | info |
| `fm_demod_cq15` | `avx512` | 9.32 / 9.72 | none (our scalar) | — | 84.14 / 84.10 | info |
| `fm_demod_cq15` | `neon` | 31.43 / 21.67 | none (our scalar) | — | 132.50 / 127.00 | info |
| `fm_demod_cq15` | `simd128` | 24.99 / 25.05 | none (our scalar) | — | 162.00 / 162.48 | info |

At `avx2-runtime` the judged opponent is that of the `avx2` record (rule 13); for `ddc_cq15` and `duc_cq15` it is the CMSIS-DSP composition of the `_scalar` entry of the level (check B). Every chain is below its `_scalar` on both models of every level (rules 12 and 12a) and below its opponent; the highest ratio is `fm_demod` at `neon` (0.918 / 0.590). Ours of a `C32` chain is the sum of the records of its parts within about 1 % (at `avx2` on `znver3`: `ddc` 3.08 against `rotate` 0.66 plus `fir_decimate` 2.42, `duc` 13.32 against 13.22, `fm_demod` 4.89 against 4.89). The accuracy of every chain is that of its `_scalar` entry or better (`ddc` 138.7 to 139.9 dB against the opponent's 108.1 to 115.6 dB).

The composed opponents of `ddc`, `duc` and `fm_demod` at `avx2` and `avx512`, and of `fm_demod` at `simd128`, take far more than the sum of the opponents of their parts on `znver3` and `znver4` (`ddc` at `avx2` 64.76 against 12.69, 5.1x; `fm_demod` at `avx512` 89.34 against 13.75, 6.5x; `duc` 1.7x; `fm_demod` at `simd128` 98.52 against 22.90, 4.3x), and somewhat more on the Intel models (1.04x to 1.51x); at `sse2`, `sse4.2` and `neon`, and for `ddc` and `duc` at `simd128`, they match the sums within 1 %. The compositions of the `_scalar` entries show it much more weakly and only for `ddc_scalar` (1.50x to 1.56x on the AMD models, 1.07x to 1.09x on the Intel models) and `ddc_cq15_scalar` (1.36x / 1.40x and 1.05x at `avx2` / `avx512`); `duc_scalar` and `duc_cq15_scalar` match their sums. The composition of `ddc_cq15_scalar` is the judged opponent of `ddc_cq15` (check B), so the ratios of `ddc_cq15` at `avx2`, `avx2-runtime` and `avx512` are flattered too (0.037 / 0.095 of record at `avx2` against 0.050 / 0.100 of the sum of the parts). **These ratios are flagged: they are not clean figures while the cause is open (IO18-1)**: `ddc` and `duc` at `avx2`, `avx2-runtime` and `avx512`, `fm_demod` at `avx2`, `avx2-runtime`, `avx512` and `simd128`, `ddc_cq15` at `avx2`, `avx2-runtime` and `avx512`, on both models. No verdict depends on them: against the sums of the opponents of the parts ours is at most 0.29 at `avx2` and `avx512` and 0.53 / 0.50 for `fm_demod` at `simd128`.

The new seed of the `_scalar` entries (the rule of the bench list) moves `fm_demod_scalar` and `fm_demod_cq15_scalar` (their `atan2` depends on the values): the largest move is +20.6 %, `fm_demod_cq15_scalar` at `avx2-runtime` on `alderlake` 64.99 -> 78.40; the others move by -3.7 % to +8.9 % (`fm_demod_cq15_scalar` at `sse2` on `skylake` 94.15 -> 102.56); `ddc_scalar`, `ddc_cq15_scalar`, `duc_scalar` and `duc_cq15_scalar` stay within 1 % (D4072 lists every value). No verdict changes: the `_scalar` entries are `info` at the SIMD levels.

### Part 2: one dispatch per call (D4073, D4074)

The backend got `Ddc`, `Duc` and `FmDemod` for `C32` and `CQ15` (`fused.rs` on the experiment branch): one `dispatch!` per call, every part on the token of the level with the inner code and the state handling of its single kernel, the functions that dispatch not generic over the storage of the states. Tests: bit-exact with the chain of the backend's single kernels over many cuts of input, output and scratch, at the native level, `x86-64-v3` and with run-time detection; the facade, block and golden tests pass. Against the chains of part 1:

| Entry | Level | one dispatch per part (`o18-chains`) | one dispatch per call (`o18-exp-dispatch-once`) | change |
| --- | --- | --- | --- | --- |
| `ddc` | `sse2` | 8.95 / 8.07 | 9.03 / 8.21 | +0.9 % / +1.8 % |
| `ddc` | `sse4.2` | 8.94 / 8.05 | 9.09 / 8.23 | +1.6 % / +2.3 % |
| `ddc` | `avx2` | 3.08 / 2.65 | 3.11 / 2.68 | +0.9 % / +1.0 % |
| `ddc` | `avx2-runtime` | 3.10 / 2.67 | 3.10 / 2.68 | -0.1 % / +0.3 % |
| `ddc` | `avx512` | 2.76 / 2.00 | 2.76 / 2.00 | +0.1 % / +0.2 % |
| `ddc` | `neon` | 12.63 / 11.05 | 12.93 / 11.09 | +2.4 % / +0.4 % |
| `ddc` | `simd128` | 13.49 / 10.56 | 13.35 / 10.18 | -1.0 % / -3.6 % |
| `ddc_cq15` | `sse2` | 10.66 / 11.12 | 10.66 / 11.12 | +0.0 % / +0.0 % |
| `ddc_cq15` | `sse4.2` | 7.47 / 8.38 | 7.47 / 8.38 | +0.0 % / +0.0 % |
| `ddc_cq15` | `avx2` | 3.57 / 4.31 | 3.58 / 4.32 | +0.3 % / +0.1 % |
| `ddc_cq15` | `avx2-runtime` | 3.73 / 4.47 | 3.73 / 4.47 | -0.1 % / +0.0 % |
| `ddc_cq15` | `avx512` | 2.80 / 3.28 | 2.80 / 3.28 | -0.1 % / +0.0 % |
| `ddc_cq15` | `neon` | 19.54 / 15.71 | 19.54 / 15.72 | +0.0 % / +0.0 % |
| `ddc_cq15` | `simd128` | 9.90 / 10.14 | 9.92 / 10.15 | +0.2 % / +0.2 % |
| `duc` | `sse2` | 38.47 / 36.25 | 38.59 / 36.28 | +0.3 % / +0.1 % |
| `duc` | `sse4.2` | 38.47 / 36.25 | 38.58 / 36.28 | +0.3 % / +0.1 % |
| `duc` | `avx2` | 13.32 / 12.16 | 13.34 / 12.11 | +0.2 % / -0.5 % |
| `duc` | `avx2-runtime` | 13.31 / 12.16 | 13.17 / 12.07 | -1.1 % / -0.8 % |
| `duc` | `avx512` | 12.00 / 8.08 | 12.01 / 7.96 | +0.1 % / -1.5 % |
| `duc` | `neon` | 45.58 / 30.68 | 45.39 / 31.04 | -0.4 % / +1.2 % |
| `duc` | `simd128` | 41.44 / 33.84 | 41.42 / 34.05 | -0.0 % / +0.6 % |
| `duc_cq15` | `sse2` | 41.11 / 46.48 | 41.11 / 46.56 | +0.0 % / +0.2 % |
| `duc_cq15` | `sse4.2` | 31.60 / 35.50 | 31.56 / 35.50 | -0.1 % / +0.0 % |
| `duc_cq15` | `avx2` | 17.07 / 23.01 | 17.07 / 23.00 | -0.0 % / -0.0 % |
| `duc_cq15` | `avx2-runtime` | 18.01 / 23.96 | 18.01 / 23.97 | +0.0 % / +0.0 % |
| `duc_cq15` | `avx512` | 16.31 / 18.29 | 16.32 / 18.29 | +0.0 % / +0.0 % |
| `duc_cq15` | `neon` | 87.27 / 71.77 | 87.28 / 71.77 | +0.0 % / +0.0 % |
| `duc_cq15` | `simd128` | 39.85 / 41.98 | 40.51 / 42.12 | +1.7 % / +0.3 % |
| `fm_demod` | `sse2` | 13.66 / 15.01 | 13.60 / 12.22 | -0.5 % / -18.6 % |
| `fm_demod` | `sse4.2` | 12.28 / 13.54 | 12.24 / 11.75 | -0.3 % / -13.2 % |
| `fm_demod` | `avx2` | 4.89 / 4.00 | 4.73 / 3.98 | -3.3 % / -0.6 % |
| `fm_demod` | `avx2-runtime` | 4.94 / 3.99 | 4.61 / 4.00 | -6.7 % / +0.2 % |
| `fm_demod` | `avx512` | 3.84 / 3.43 | 4.05 / 3.48 | +5.6 % / +1.7 % |
| `fm_demod` | `neon` | 20.54 / 10.00 | 20.54 / 10.00 | -0.0 % / -0.0 % |
| `fm_demod` | `simd128` | 12.19 / 11.77 | 12.26 / 11.82 | +0.6 % / +0.5 % |
| `fm_demod_cq15` | `sse2` | 27.37 / 30.22 | 27.24 / 29.72 | -0.5 % / -1.7 % |
| `fm_demod_cq15` | `sse4.2` | 19.81 / 21.01 | 19.66 / 20.89 | -0.7 % / -0.6 % |
| `fm_demod_cq15` | `avx2` | 11.44 / 11.12 | 11.57 / 11.23 | +1.1 % / +1.0 % |
| `fm_demod_cq15` | `avx2-runtime` | 11.51 / 11.14 | 11.42 / 11.17 | -0.8 % / +0.3 % |
| `fm_demod_cq15` | `avx512` | 9.32 / 9.72 | 9.32 / 9.73 | +0.1 % / +0.1 % |
| `fm_demod_cq15` | `neon` | 31.43 / 21.67 | 31.43 / 21.67 | -0.0 % / -0.0 % |
| `fm_demod_cq15` | `simd128` | 24.99 / 25.05 | 25.00 / 25.06 | +0.0 % / +0.0 % |
| `channel_bank_ddc` | `sse2` | 228.06 / 214.44 | 227.96 / 214.03 | -0.0 % / -0.2 % |
| `channel_bank_ddc` | `sse4.2` | 227.71 / 214.05 | 227.58 / 213.53 | -0.1 % / -0.2 % |
| `channel_bank_ddc` | `avx2` | 73.11 / 65.41 | 74.18 / 66.69 | +1.5 % / +2.0 % |
| `channel_bank_ddc` | `avx2-runtime` | 73.10 / 66.41 | 73.53 / 66.51 | +0.6 % / +0.2 % |
| `channel_bank_ddc` | `avx512` | 519.16 / 85.01 | 523.05 / 85.50 | +0.7 % / +0.6 % |
| `channel_bank_ddc` | `neon` | 299.59 / 263.36 | 306.76 / 267.72 | +2.4 % / +1.7 % |
| `channel_bank_ddc` | `simd128` | 337.92 / 262.87 | 332.90 / 249.56 | -1.5 % / -5.1 % |

The saved dispatch is small against the loops of the parts (4096 samples per call); the changes come from the code that LLVM makes of the one larger function. Losses above 1 % at several levels, gains at others: the form is not taken (the order of the round), the trade is IO18-2 for the maintainer. The code of `o18-chains` is unchanged by part 2.

### Experiment branches

- `o18-exp-dispatch-once` (CI run 50423126412): part 2, not taken.

### Open items

- IO18-1: the composed opponents on the AMD models of `avx2` and `avx512`, and of `fm_demod` at `simd128`; their ratios are flagged.
- IO18-2: one dispatch per call, a trade for the maintainer; parked on 2026-12-19 by D4060 (the chains stay as they are).
