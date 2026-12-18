# O18 — the chains `ddc`, `duc` and `fm_demod`: measured as they run, then dispatched once

> Plan: the two parts below · Decisions D4070 to D4099 · Open items IO18-n

> **Status: specification (2026-12-18)**, the maintainer's order of 2026-12-18, verbatim "ja, Schritt 9 raus aus R1, eigene Runde DAVOR" ("yes, step 9 out of R1, a round of its own BEFORE it"), given on the remark that the chains have no clean benchmark yet. Step 9 of the restructure R1 moves here; R1 waits until this round is merged. The blocks (one dispatch per block) are not part of this round (a later round, the maintainer's decision 5a).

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

Not yet.
