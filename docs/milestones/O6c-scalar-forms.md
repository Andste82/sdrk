# O6c — Scalar forms that vectorise well and are fast without vectorisation

> Plan: [O6b](O6b-portable-scalar.md) (one portable scalar implementation per kernel, the vectorisation report, the microcontroller proxy `scalar-a72`) · Open items it works on: IO6-5, IO6-7, IO6-9, IO6-10, IO6-11, IO6-12, IO6-13, IO6-14 ([open-items.md](../open-items.md))

> **Status: in progress (2026-12-07)**: the maintainer's go of 2026-12-07 ("machen"). Steps 1 and 2 done for the element-wise, conversion and spectrum kernels and IO6-14 (D3450 to D3454, CI runs 47894065067, 47906534228 and 47909929752; open items IO6c-1 to IO6c-3) and for the filters, `dot`, `dot_complex`, `stereo_matrix`, `scramble` and the `Q15` biquad (D3455 to D3465, CI runs 47934685183 and 47938919874; IO6-5 closed; open items IO6c-4 to IO6c-6) on the branch `o6c-scalar-forms`; IO6-9 stopped for the maintainer (the `f32` order of the contracts); next: `equalize` and the rest of IO6c-6, then steps 3 to 6. Decision numbers D3450 to D3499, open items IO6c-1 …. No seeds.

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
