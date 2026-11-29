# O3b — Cycle optimisation round 3b: the last round (the CQ15 FFT fallback, the NEON block float, CU8, the control loops, simd128)

> Plan: [M13.1](M13.1-cycles-only.md) (cycles per sample, the like-with-like statuses of D2764 to D2779) · Previous round: [O3a](O3a-cycle-optimisation.md) · Open items it works on: IO3-1, IO3-2, IO2-17, IO2-19, IO2-27, IO2-29 ([open-items.md](../open-items.md)), issue #203 (the kernel gap inventory) · Next: [BACKLOG](BACKLOG.md)

> **Status: ready for review (2026-11-29)**: items 0 and 1 done (IO3-2, IO3-1 closed), item 3 done at `sse4.2` (IO2-17 open for `avx512`, IO2-19 tried), item 4 done (D3203), items 2 and 5 tried and measured without a gain (IO2-27, IO2-29 open with final texts), item 6 analysed (information). Branch `opt-round-3b` from `main` b6580f2b, decisions D3200 to D3222, no new open item

## Goal

The maintainer's order of 2026-11-28 ("dann mach den fallback in o3b halt jetzt schon schneller, damit unsere regeln greifen können"; "ich hoffe das o3b die letzte runde ist!": every item to its target, or a final, honest text so that no follow-up round is needed), in this order:

0. **IO3-2 (correctness):** the unit test `c32_grouped_stages_equal_the_stage_by_stage_transform_bit_for_bit` fails in a build with `-C target-cpu=x86-64-v3`: the cause, and a fix of the code or of the test (never a loosening).
1. **IO3-1:** `fft_cq15_1024_fallback` faster under the maintainer's decision D3109 (the fallback need not be the bits of the SIMD path; accuracy down to the SIMD path's level, about 63.5 dB, is enough): at most 1.10 of CMSIS-DSP's `arm_cfft_q15` on both models at every level, at least 1.20 with 3 dB more than CMSIS-DSP (accuracy trade); the block-floating-point output contract kept.
2. **IO2-27:** `fft_cq15_1024` and `fft_cq15_1024_full_scale` at `neon` against Ne10 (1.320 / 1.009 and 1.227 / 0.900): at most 1.20 (accuracy trade, contract trade) or 1.10.
3. **IO2-17, IO2-19:** the `CU8` conversions at `sse2` (SIMD, against VOLK `a_sse2`) and the fallbacks at `sse4.2` and `avx512` (against VOLK `generic`): at most 1.20 (contract trade) with the `CU8` contract unchanged, or the attempts documented.
4. **Control loops:** `costas_fallback`, `stereo_pll_fallback` faster where they are above their library; `symbol_sync_fallback` judged where it can be judged like with like.
5. **IO2-29:** `fir_cq15_fallback` (1.14) and `fft_4096_fallback` (1.11) at `simd128` (instructions per sample): at most 1.10.
6. **Information:** the cost of `avx2-runtime` against our own `avx2` build for `bit_descramble_block`, `bit_descramble_in_place_block`, `bit_scramble_block`, `bit_scramble_in_place_block` and `fft_64`: the cause, and a reduction where it is cheap.

## Rules

As in [O2](O2-cycle-optimisation.md#rules) and [O3a](O3a-cycle-optimisation.md#rules): speed is cycles per sample (`llvm-mca` with the corrections of D942) on the reference model and the counter-model of the level, instructions only at `simd128` and on Cortex-M4; the status only against a foreign library, like with like per level, our own code information; accuracy first (at most 1 dB below the library; an accuracy trade only at least 3 dB better, library below 100 dB, at most 1.20 on both models); numeric contracts unchanged without the maintainer, D3109 being the one exception granted (the accuracy of the `CQ15` FFT fallbacks down to the level of the SIMD path); a fallback change must not be slower on the AArch64 scalar build nor raise the Cortex-M4 instructions per sample; an explicit SIMD path at about 1.00 of its fallback is accepted (D3019, D3020). Every judged entry above 1.10 carries a `slower_because`, a trade or a waiver (D3021); above 1.50 a waiver that awaits the maintainer with an open item (D2779). Measurements of record come from CI (`nightly.yml`, `measure_only`; the `simd128` counts from the full run); locally only short checks. No test, limit or bound is loosened. Decision numbers D3200 to D3249, open items from IO3-3.

## Results

Measured in CI: runs 46199213472 (on de38eafb, `measure_only`: the `fft_cq15_1024` entries at every level), 46201542924 (on 363e9708, `measure_only`: `convert_out_cu8`, `convert_out_real_ru8` and their fallbacks at `sse2`, `sse4.2`, `avx2`, `avx512` and `neon`) and the final full run 46203975403 (on 0fcd2078, the code of the pull request: every entry and level, 1836 records, within 1 % of the targeted runs on every model, 0 failed in `cargo xtask check cycles`; `count_wasm32` and `count_m4_qemu`, whose files are committed). Locally only short checks with `/opt/llvm-mca-23.1.1-sdrk` (the `neon` reproduction of `fft_cq15_1024`, 11.78 / 10.13 against 11.77 / 10.10 committed) and `count_wasm32` (it reproduced 897.86 and 244.93). Ratios are reference model / counter model; models `sse2`, `sse4.2` `skylake` / `znver2`, `avx2` `znver3` / `alderlake`, `avx512` `znver4` / `sapphirerapids`, `neon` `cortex-a72` / `cortex-a76`.

### Item 0: IO3-2 (D3202)

The cause is not FMA contraction (Rust never contracts, and every finite part of the test has the same bits at both builds): in the case with infinities and NaN of 65 536 points, the stage-by-stage form and the grouped stages give NaNs of opposite signs at `x86-64-v3` (`0xFFC00000` against `0x7FC00000`, 9544 parts), because the compiler may form `a - b` as `a + (-b)` and so negate a NaN. The sign and the payload of a NaN are not part of the contract (D296), so the test asserted more than the contract: it now compares NaN parts by class (a NaN exactly where the stage-by-stage form has one, the bits elsewhere). The `C32` FFT tests of `sdrk-core` pass at `x86-64-v3`. No code change.

### Item 1: `fft_cq15_1024_fallback` (IO3-1, D3200)

Block floating point of the fallback in radix-4 stages: the products exact in `i32` at the scale `2^-27`, one rounding per output, the shift from the largest `re^2 + im^2` that the stage before tracks, no saturation for any input. The accuracy allowance of D3109 was not needed: the form is more accurate than before (one rounding per output instead of two per radix-2 stage).

| Level | Before (ours / CMSIS-DSP, ref. / counter) | After: ours (cycles per sample, ref. / counter) | After: CMSIS-DSP (cycles per sample) | Ours / CMSIS-DSP | Status |
| --- | --- | --- | --- | --- | --- |
| `sse2` | 1.858 / 1.628 | 46.26 / 49.35 | 44.75 / 56.34 | 1.034 / 0.876 | `release` (was `dev`, waiver) |
| `sse4.2` | 1.704 / 1.370 | 45.05 / 47.89 | 44.80 / 56.34 | 1.006 / 0.850 | `release` (was `dev`, waiver) |
| `avx2` | 1.227 / 1.330 | 32.44 / 35.11 | 37.69 / 38.63 | 0.861 / 0.909 | `release` (was `dev`) |
| `avx512` | 1.145 / 1.268 | 30.16 / 32.87 | 37.40 / 39.49 | 0.806 / 0.832 | `release` (was `dev`) |
| `neon` | 1.877 / 1.918 | 53.46 / 52.80 | 64.42 / 52.33 | 0.830 / 1.009 | `release` (was `dev`, waiver) |

At `simd128`: 391.21 against 378.19 instructions per sample of CMSIS-DSP (1.03, was 537.22, 1.42), `release`. SNR 72.45 dB (was 68.03 dB) against 41.76 dB of CMSIS-DSP; the guards of the contract (58 dB tone, 55 dB noise) are unchanged. The fixed-scaling sibling `fft_cq15_1024_default_fallback` runs other code and is unchanged; there is no `fft_cq15_1024_full_scale_fallback` entry. The generic code of the SIMD backend (the levels and sizes without a radix-4 path) calls the fallback for block floating point, which keeps it the fallback bit for bit.

### Item 2: `fft_cq15_1024` and `fft_cq15_1024_full_scale` at `neon` (IO2-27, D3201)

| Attempt | `fft_cq15_1024` (cycles per sample, `cortex-a72` / `cortex-a76`) | SNR | `fft_cq15_1024_full_scale` | Taken |
| --- | --- | --- | --- | --- |
| before (CI run 45456013770) | 11.77 / 10.10 (1.320 / 1.009 of Ne10) | 63.54 dB | 10.93 / 9.01 (1.227 / 0.900) | |
| range bound without multiplications (CI run 46199213472) | 11.85 / 10.09 | 62.88 dB | 11.21 / 9.42 | no |
| tracking maximum as a tree (local) | 11.80 / 10.18 | 63.5 dB | 10.93 / 9.02 | no |

`cortex-a72` is bound by the latency of the radix-4 stages: fixed scaling, which tracks nothing, is latency-bound as well (10.17). Both entries stay `dev`; their `slower_because` texts now record the attempts. IO2-27 stays open.

### Item 3: `CU8` (IO2-17, IO2-19; D3210, D3211)

| Entry | Level | Before (ref. / counter) | After (ref. / counter) | Status |
| --- | --- | --- | --- | --- |
| `convert_out_cu8_fallback` | `sse4.2` | 1.157 / 1.246 | 0.996 / 1.094 | `release` (was `dev`) |
| `convert_out_real_ru8_fallback` | `sse4.2` | 1.160 / 1.249 | 0.999 / 1.096 | `release` (was `dev`) |
| `convert_out_cu8_fallback` | `avx512` | 1.376 / 0.964 | 1.271 / 0.871 | `dev`, `slower_because` (IO2-17) |
| `convert_out_real_ru8_fallback` | `avx512` | 1.380 / 0.969 | 1.276 / 0.877 | `dev`, `slower_because` (IO2-17) |
| `convert_out_cu8` (SIMD) | `sse2` | 1.252 / 1.225 | unchanged (the attempt: 1.300 / 1.126) | `dev`, `slower_because` (IO2-19) |
| `convert_out_real_ru8` (SIMD) | `sse2` | 1.260 / 1.233 | unchanged (the attempt: 1.305 / 1.131) | `dev`, `slower_because` (IO2-19) |

The fallback with SSE4.1 bounds the rounded value without a NaN test (D3211); the bytes are those of the `f64` formula for every `f32`. At `avx512` the same form gains 8 %, not enough for 1.20 on `znver4`; a further form with the offset 128 in the magic constant was slower there (1.51, local). The SIMD path at `sse2` without the NaN clearing of the floats (D3210) was faster on `znver2` and slower on `skylake`, the reference model, and is reverted. The `CU8` contract is unchanged.

### Item 4: control loops (D3203)

`symbol_sync_fallback` was `info` because GNU Radio's `symbol_sync_cc` "does different work" (an 8-tap MMSE interpolator against our 4-point Lagrange polynomial). It is the same loop, scalar on both sides, with one output per symbol, as `costas_fallback` against `costas_loop_cc`, and the library does more work, not less: judged, `release` at every level (0.52 to 0.97 of its cycles, 0.65 of its instructions at `simd128`). `costas_fallback` (at most 1.05) and `stereo_pll_fallback` (`release` at `sse2` and `sse4.2` by its accuracy trade, at most 1.06 at `avx2` and `avx512`) are within their caps; their recursions are bound by the latency from sample to sample (D2544), no change. `stereo_pll_fallback` at `simd128` keeps its `slower_because` (1.31, 57.02 against 23.44 dB).

### Item 5: `simd128` (IO2-29; D3220, D3221)

| Entry | Attempt | Instructions per sample (CMSIS-DSP) | Taken |
| --- | --- | --- | --- |
| `fft_4096_fallback` | before | 244.93 (221.28), 1.11 | |
| | twiddles of the last triple from iterators | 247.84 | no |
| | stage pairs instead of triples | 332.95 | no |
| `fir_cq15_fallback` | before | 897.86 (785.69), 1.14 | |
| | exact `i32` sums where `sum \|h\| max \|x\| < 2^31` | 934.36, 1047.24 with the window bound | no |

`fft_4096_fallback` now carries a `slower_because` of the kind `more work` (the radix-2 order of the contract multiplies every twiddle in full; CMSIS-DSP's radix-8 butterflies multiply only the nontrivial ones; the same accuracy), `fir_cq15_fallback` a `slower_because` of the kind `more accurate` (D3222: bit-exact against 83.12 dB of CMSIS-DSP; the accuracy trade of D2760 would hold, but the `simd128` judgement has none), with the attempt. Both stay `dev` with IO2-29. The same check over every judged entry and level (above 1.10, only a waiver, at least 3 dB more accurate or bit-exact) found no other.

### Item 6: `avx2-runtime` against our `avx2` build (information)

- `bit_scramble_block`, `bit_descramble_block` and their in-place forms: no kernel and no dispatch is involved. The blocks are plain Rust loops of `sdrk-blocks` (an element-wise loop of compare, two `xor` per bit), which the fixed `avx2` build vectorizes with 256-bit AVX2 and the run-time-detection build (compiled for the baseline, SSE2) with 128-bit SSE2; the ratio is that of the vector widths and of the in-place copies. `sdrk-blocks` has no level dispatch; multiversioning these loops is not a cheap change, so nothing is changed.
- `fft_64`: the transforms of 16 to 256 points already have one dispatch function per size (`dispatch_fn!`, the cheaper dispatch of D2711); what remains is the compare, the call and the stack frame of the callee per transform, and the inlining of the sized transform into the caller that only the fixed build has (5.8 against 6.5 instructions per sample at 64 points, `fft/c32.rs`). On 64 points that is the 1.16 / 1.08; no cheap reduction is left.

## Cortex-M4

`fft_cq15_1024` (the block-floating-point fallback) 465.92 to 211.31 instructions per sample (`count_m4_qemu` of the final run); every other kernel unchanged.

## Tests

- `c32_grouped_stages_equal_the_stage_by_stage_transform_bit_for_bit`: NaN parts by class (D3202, the contract of D296).
- The `CQ15` FFT fallback: `cq15_paired_stages_equal_the_stage_by_stage_transform_bit_for_bit` takes the specification of D3200 for block floating point (`fft_cq15_bfp_formula`, written out in `i64`, every size 16 to 4096, both directions, plans over larger tables), and `bfp_with_twiddles_beyond_the_bound_runs_the_radix2_stages` keeps the radix-2 stages of the plans outside the twiddle bound.
- `backend_vs_fallback_fft` (`sdrk-testkit`): the backend's block floating point on inputs outside the contract was allowed 8 dB below the fallback; the fallback is now more accurate there (76.72 against 68.45 dB of the SSE2 backend at 64 points) while the backend is unchanged, so the 8 dB stay against the radix-2 block floating point of the specification before D3200 (modelled in the case, the level the bound was set against), and the fallback must not be more than 1 dB below that model (a new guard).
- The `CU8` forms: `direct_for_every_f32` (every `f32`, every form on the host) for D3211; `convert_out_exhaustive_every_f32` at `sse2` and `sse4.2` for D3210 (reverted).

## Open items

- No new open item.
- Closed: IO3-1 (D3200), IO3-2 (D3202).
- Updated, open: IO2-17 (`avx512` only), IO2-19 (`sse2`), IO2-27 (`neon`), IO2-29 (`fir_cq15_fallback` and `fft_4096_fallback` at `simd128`). Each entry carries a final text in `benches/limits.json` with what O3b tried; no further attempt is planned in a round. What is left for the maintainer: accept them as they are (the `slower_because` texts), or a contract change (`CU8`: IO2-17, IO2-19; the bit-exact radix-2 order of the `C32` fallback: `fft_4096_fallback`).
