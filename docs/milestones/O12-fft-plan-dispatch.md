# O12 — FFT objects choose the SIMD level once

> Plan: open item IMEM-2 ([open-items.md](../open-items.md)) · Decisions D3780 to D3799 (used: D3780 to D3783) · Open items IO12-n (used: IO12-1)

> **Status: done, awaiting review (2026-12-15)**, the maintainer's order of 2026-12-15 ("ja, O12 so machen"). Not reached: neither form of the round makes an FFT faster, one makes `rfft_1024` at `avx2-runtime` slower. No code change stays, no record changes. IMEM-2 stays open with the figures of this round (D3783). IO12-1 is new: the method pairs the loads at the top of a straight function with the stores at its end (D3782).

## Goal

`fft_64` at `avx2-runtime` takes 2.12 / 2.21 cycles per sample on `znver3` / `alderlake`, against rustfft's 1.89 / 1.89 (1.13 / 1.17, `dev` with the waiver of D3707). O11 (D3747) found the gap to the fixed `avx2` build (1.85 / 2.06) in the code around the codelet: the call of the level's function, its frame, `vzeroupper` and the registers the caller saves.

The round's plan had two parts:

- The FFT objects (`Fft<C32>`, `RealFft`, `Fft<CQ15>`) choose the SIMD level once, when the plan is made, and keep the level's entry point in the plan.
- The whole transform runs in one function of its level, so that a call crosses from the generic code into the backend once.

Target: `fft_64` at `avx2-runtime` at or below rustfft on both models. No other FFT size or level may get slower, and the fixed builds must not get slower either.

## Method

[rules.md](../rules.md) applies, restated for the round:

- Speed is cycles per sample from `llvm-mca` 23.1.1 with its three patches, on both models of the level.
- Every figure comes from a CI run (`gh workflow run nightly.yml -f measure_only=true -f levels=all`, the entries `fft`, `rfft`, `xcorr_fft`, `channelize`, `channel_bank_channelize`, `correlate_block` and `qam_acquire_block`). Nothing was measured on the development machine.
- No new `unsafe` beyond what `level.rs` allows. No switch to the scalar code, no `asm!`. Contracts and accuracy are unchanged.
- The experiments ran on branches of their own (`o12-exp-*`), and the forms not taken are recorded with their figures (rule 30).

## Result

### Form 1: the level's entry kept in the plan (branch `o12-exp-plan-entry`, D3780)

`FftPlan` and `RealFftPlan` got a field with a function pointer to the transform of the level. The facade's `prepare_fft` and `prepare_rfft` set it when the plan is made, and every later call goes through it.

The plan cannot keep the token detected when it is made: `FftPlan` and `RealFftPlan` live in `sdrk-core`, which does not depend on `fearless_simd` (R2), so a plan can hold no type of it. Without new `unsafe`, the function behind the pointer cannot hold a token of the level without detecting it again: `fearless_simd` makes a token only by detection, and making one unchecked is `unsafe`. So each call still reads the detected level. In addition, the pointer target must be a function of its own, so it gets a frame (six registers saved for the slow path of the lazy detection). There is also no tail call into the kernel, because LLVM promotes the kernel's arguments.

The assembly has about 20 instructions more per call than the dispatch of `main`. Cycles per sample at `avx2-runtime` (CI run 49614054597, against the records of its base `d616bd24`):

| Entry | main | Form 1 |
| --- | --- | --- |
| `fft_64` | 2.12 / 2.21 | 2.15 / 2.05 |
| `fft_1024` | 2.46 / 2.23 | 2.63 / 2.39 |
| `fft_4096` | 2.72 / 2.49 | 2.73 / 2.53 |
| `rfft_1024` | 2.21 / 2.10 | 2.19 / 2.09 |
| `fft_cq15_1024` | 2.80 / 3.04 | 2.85 / 3.04 |
| `fft_cq15_1024_full_scale` | 2.37 / 2.45 | 2.41 / 2.46 |
| `qam_acquire_block` | 26.39 / 33.10 | 26.69 / 33.42 |

Only `fft_1024` is more than 1 % slower on both models (+7.1 % / +7.1 %). `fft_4096` (+0.4 % / +1.8 %), `fft_cq15_1024` (+1.8 % / 0 %), `fft_cq15_1024_full_scale` (+1.8 % / +0.4 %) and `qam_acquire_block` (+1.1 % / +1.0 %) are slower on one model; `fft_64` is 7.5 % faster on `alderlake` and 1.1 % slower on `znver3`, and `rfft_1024` is 1.0 % faster on `znver3`.

At `neon` the `CQ15` FFT, a fixed build, became slower with this form as well (the cause was not analysed, the form was not taken anyway): `fft_cq15_1024` 11.35 / 10.12 -> 11.59 / 10.25, `fft_cq15_1024_default` 10.18 / 8.46 -> 10.59 / 8.85 and `fft_cq15_1024_full_scale` 10.96 / 9.06 -> 11.36 / 9.34 on `cortex-a72` / `cortex-a76` (up to 4.5 %).

`channelize` on `znver3` moved by about 1 % in the same run although its code did not change: at the fixed `avx2` build ours 11.48 -> 11.60 (+1.0 %, ratio to its opponent +1.0 %), at `avx2-runtime` ours 11.60 -> 11.48 (-1.1 %) and its comparison, ours at `avx2`, 11.48 -> 11.60 (+1.0 %), ratio 1.011 -> 0.990. On `alderlake` both stay within 1 %. Not taken.

### Form 2: one function of the level for the whole transform (branch `o12-fft-dispatch`, commit `7ac638e3`, D3781)

The `C32` FFT already makes one call into its level's function per transform. `rfft`, `irfft` and the `CQ15` FFT, however, crossed the boundary per part. This form gives each of them one `dispatch_fn!` function per level, which contains the whole transform: the inner `C32` FFT of `rfft` and `irfft` runs inline on the token. `dispatch_fn!` was extended to return a result for this. The form needs no change of the core crate or of the API, and the fixed builds are unchanged.

Cycles per sample at `avx2-runtime` (CI run 49617141251, against `main` `67d39ec0`):

| Entry | main | Form 2 |
| --- | --- | --- |
| `fft_64` | 2.12 / 2.21 | 2.12 / 2.21 |
| `rfft_1024` | 2.21 / 2.10 | 2.77 / 2.39 (+25.5 % / +14.1 %) |
| `fft_cq15_1024_full_scale` | 2.37 / 2.45 | 2.42 / 2.47 |
| `fft_cq15_1024` | 2.80 / 3.04 | 2.81 / 3.04 |

All other entries and levels of the run are within 1 %. No entry of the bench plan measures `irfft` alone (no `irfft` entry exists), so the effect of the form on `irfft` was not measured; this is a gap of the bench plan. The inner FFT inlined into the real transform makes one large function that spills more than the two functions of `main`. Not taken; the code is taken back in commit `fc3d8501`, and the branch's code is the code of `main`.

### What binds `fft_64` at `avx2-runtime` (D3782, D3783)

The run-time kernel (`sized::n64::avx2`) is one straight block of about 340 instructions. Two things make it slower than the inlined fixed build:

- **Spills.** As a function of its own it spills more: 35 stack stores and 29 loads with a frame of 0x2a8 bytes, against 19 and 19 in the fixed build. The order of the instructions is nearly the same; the register allocation differs. The scheduling model is not the cause: the target CPU `x86-64-v3` and a generic CPU with the same features give the same code.
- **The method.** A block outside every loop is simulated as repeated back to back, and its loads at the top are paired with the stores at its end (D3700). This makes a serial chain through memory that one call of the function does not have. In the fixed build the call of `memcpy` in the bench loop breaks the pairing; rustfft's `Butterfly64` loops over its chunks and is not affected.

The experiment on the method (branch `o12-exp-straight-pairs`, CI run 49614463850) does not pair the stores of a straight block with the loads of its next repetition:

| Entry, level | main | without the pairs of straight blocks |
| --- | --- | --- |
| `fft_64`, `avx2` | 1.85 / 2.06 | 1.80 / 1.92 |
| `fft_64`, `avx2-runtime` | 2.12 / 2.21 | 2.08 / 2.07 (1.10 / 1.10 of rustfft's 1.89 / 1.89) |
| `fft_64`, `avx512` | 1.65 / 1.70 | 1.64 / 1.66 |

The opponents of `channelize` and `channelize_scalar` at `sse2`, `sse4.2`, `avx2` and `avx512` are 2 to 9 % faster (2.2 % on `alderlake` at `sse2` and `sse4.2`, 9.3 % for `channelize` on `alderlake` at `avx512`), and the opponent of `xcorr_fft_n512` and `xcorr_fft_n512_scalar` at `simd128` is 0.7 % / 1.7 % faster. The method change alone would bring `fft_64` at `avx2-runtime` to the release limit, not below it. A change of the method needs the maintainer's decision, so it is IO12-1 and not part of the round. The rest of the gap is the spills of the standalone function. The safe way to shorten the call itself (Form 1) costs more than it saves. A token detected once when the plan is made cannot be kept in the plan, since `sdrk-core` holds no `fearless_simd` type (R2). With `unsafe` (a token made without detection) about five instructions per call could be saved, and `level.rs` does not allow it.

## Other records

No records change: the branch's code is the code of `main`, and the experiment runs were not merged. Every value that moved by more than 1 % in the three runs is listed above. No verdict changes. Rule 12b, `cargo xtask check cycles` against `main`: 0 entries more than 1 % slower at `avx2-runtime`.

## Open items

- IMEM-2: stays open (D3783), with the figures of this round.
- IO12-1: new (D3782), the pairing of the stores and loads of a straight block across its repetitions, for the maintainer's decision.

## Follow-up (2026-12-15)

The maintainer's order of 2026-12-15 ("2 ja, 3 ja"), outside the round's block of decisions (D3800 to D3804, branch `io12-1-straight`, pull request #290): IO12-1 is closed by D3800 (option (b): no store-to-load pairs across the repetitions of a unit outside every loop; probes D3801; records of CI run 49634210426, D3802). `fft_64` at `avx2-runtime` takes 2.08 / 2.07 cycles per sample, 1.101 / 1.098 of rustfft, and stays `dev`, accepted (D3803, IMEM-2 closed). New open item IMEM-4 (D3804): the state that a function called per sample keeps in its object (GNU Radio's `pwr_update_state`; possibly the per-symbol state machines of five `info` entries of ours) is no longer followed.

The maintainer's order of 2026-12-15 ("ja, (b) versuchen, danach O13"), on the same branch and pull request (D3805 to D3807): IMEM-4 is closed by option (b). Code outside every loop that runs at least twice per call of the measured entry keeps its pairs across its repetitions, code that runs once per call keeps none; probes D3806; records of CI run 49655497013 (D3807): the comparison of `squelch` and every other value that D3800 moved are back at their D3700 records within 1 %, `fft_64` keeps the figures of D3800 (`avx2-runtime` 2.08 / 2.07, `dev`, accepted).
