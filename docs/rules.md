# The rules of SDRk

This file is the **single source of the rules**: how kernels are developed, measured and judged, and how work reaches `main`. Every person and every agent working on SDRk follows it. A rule is changed by the maintainer only. Each change is recorded as a decision in [decisions-log.md](decisions-log.md), and this file is updated in the same pull request.

Other documents give the details. They link here instead of restating a rule:
- [performance.md](performance.md): the method, the core models, the tables of record;
- [kernels.md](kernels.md): the contracts of the kernels;
- [../CONTRIBUTING.md](../CONTRIBUTING.md): the ground rules of the code (R1 to R9), versioning and releases.

## 1. The measure

| # | Rule | Source |
| --- | --- | --- |
| 1 | Speed is **simulated cycles per sample**: `llvm-mca` 23.1.1 with SDRk's three patches in `assets/` (the scheduling models, the move elimination, the store-to-load dependencies through memory), on the executed code of the entry (method: [performance.md](performance.md#method)). A load that reads what a store of the simulated loop wrote through the same address expression waits for that store; no other load waits for a store. A store that a load of the loop reads issues once its data and its address are ready, not in order behind the older loads and stores; every other store keeps the order of the release. No wall-clock timings. | the maintainer |
| 2 | Every level is judged on **both** of its core models, and every cap must hold on each of them:<br>– `sse2`, `sse4.2`: `skylake` / `znver2`;<br>– `avx2`: `znver3` / `alderlake`;<br>– `avx512`: `znver4` / `sapphirerapids`;<br>– `neon`: `cortex-a72` / `cortex-a76`;<br>– `simd128`: wasmtime / Cranelift code on `znver3` / `alderlake`;<br>– `scalar-a72`: the microcontroller proxy, AArch64 with the vectorizers off, on `cortex-a72` / `cortex-a76`. | D2708, D3306, D3410 |
| 3 | Instructions per sample only where no core model exists: in-order cores such as Cortex-M4, which are reported only, with no caps. | D68, D2700 |
| 4 | A data-dependent branch on the hot path costs `cycles + mispredictions × penalty`. The mispredictions come from `cargo measure <entry> --branches`. | D1611, D1614 |
| 5 | Measurements of record run in CI (`nightly.yml`, `measure_only`), never as long local runs. Locally: the changed crates and short checks only. | M13.1 |

## 2. The opponents

| # | Rule | Source |
| --- | --- | --- |
| 6 | **Like with like.** The opponent is an established library with the same algorithm and work, built for the **same SIMD level** as the code it is compared with: VOLK, FFTW, rustfft, KissFFT, KFR, CMSIS-DSP, GNU Radio, liquid-dsp. Where such an opponent exists, it judges the entry. An opponent built for a lower level fails the check, except under rule 6a. | D32, D2782 |
| 6a | **Without a SIMD opponent, the best available one.** Where no opponent of the SIMD level exists, the SIMD entry is judged against the best available foreign opponent with the same algorithm and work, even if it is scalar or portable C or built for a lower level, with the normal status, caps and trades (rules 9, 20, 21); the lack of a SIMD opponent alone makes no entry `info`. Such an unequal comparison is always marked: the entry carries an `unequal` text that says why, exactly where its judged opponent is not a SIMD form of the level and nowhere else, and the cycles page and the tables mark its status `unequal`. A SIMD entry whose measured comparison is our own scalar is judged against the foreign opponent of its `<kernel>_scalar` entry at the same level, with the figures of that entry's record, where the measurement binary runs the same opponent code on the same workload for both; an opponent that does other or less work than the SIMD entry judges nothing, and the entry stays `info`. Rule 12 still compares the SIMD entry with its scalar. Rule 7 is unchanged. Mechanics: [performance.md](performance.md). | the maintainer |
| 7 | **Never a status against our own code.** A `release` or `dev` entry whose comparison is our own code fails: our scalar, our build of another level, or another kernel of ours. Such a comparison is `info`. | D2764, D2767 |
| 8 | The scalar code (`<kernel>_scalar`) is judged at **`scalar-a72`** against established scalar code built as plain C (`-O3 -fno-tree-vectorize`, `-march=armv8-a+nosimd`). At the SIMD levels a scalar entry is `info`; there it serves as the gate of rule 12. The entries without a SIMD path at any level (`squelch`, the protocol entries) are the code that runs everywhere and are judged at every level. | D3409, D3410 |

## 3. Caps and colours

The ratio is our cycles divided by the opponent's, on each model.

| # | Rule | Source |
| --- | --- | --- |
| 9 | `goal` **≤ 1.00** (green). `release` **≤ 1.10**: a release entry above it fails, unless a trade of rules 20 and 21 holds; between 1.00 and 1.10 it is yellow. `dev` **≤ 1.50**: only while a kernel is under development, never in a release. `info`: not judged, no colour. | D14, D2708 |
| 10 | **Red**: above 1.10 without a valid reason. Red means: **make it better**. A waiver alone stays red. | D3050, the maintainer (2026-11-30) |
| 11 | **Light blue**: above 1.10 for a stated reason. The reason is one of these:<br>– a `slower_because` text (`more work:`, `more accurate:` or `more robust:`);<br>– an `accuracy_trade`;<br>– a `contract_trade`.<br>The caps decide the status; the colour only shows it. | D3021, D3050 |

## 4. The gates

| # | Rule | Source |
| --- | --- | --- |
| 12 | **SIMD not slower than its scalar, and not the scalar.** `cycles(<kernel>) ≤ cycles(<kernel>_scalar)` on both models of every level, compared at two decimals; a kernel entry without a `_scalar` entry is compared with its comparison `sdrk scalar`. A SIMD entry that runs the scalar code is a violation too (rule 29). The only exception is a kernel without a SIMD path at any level, a true recursion (every sample needs the result of the one before), on the reviewed list `NOT_ACCELERATED` with its reason and decision; it passes only where it runs the scalar at every SIMD level. A violation needs a `cycle_waiver` that names an open item. Mechanics: [performance.md](performance.md). | D321, D3624, D3627 |
| 12a | **Rule 12 at `avx2-runtime` too.** The build with run-time detection is the build most users get. There every SIMD entry is compared with its `<kernel>_scalar` **as the run-time build compiles it**, on both models `znver3` / `alderlake`, at two decimals, and must be at most as slow. A level that ties with that scalar on both models runs the scalar. A switch to the scalar or a close miss is red and needs an honest `cycle_waiver` that names an open item (rule 18). The list `NOT_ACCELERATED` and the rules of IDOC-2 (rule 29, D3624) apply unchanged. Mechanics: [performance.md](performance.md). | D3650, D3651, the maintainer (2026-12-14) |
| 12b | **The run-time report.** Every entry that is more than 1 % slower on a model at `avx2-runtime` than in the committed records of `main` is listed with its figures by `cargo xtask check cycles`. This is a report, never a failure. | D3652, the maintainer (2026-12-14) |
| 13 | `avx2-runtime` (run-time detection) is judged like `avx2` against the opponent of the entry's `avx2` record. | D2764 |
| 14 | Every judged row above 1.10 says why, with one of: a `slower_because` text, a waiver, or a trade. | D3021 |
| 15 | Fixed point (`Q15`, `CQ15`) at `simd128` is judged like at every other level. | D3411 |
| 16 | A scalar kernel that `benches/vectorize.json` expects to vectorise must vectorise at `avx2`, `neon` and `simd128`, or name an open item. Only the block loop counts, not the remainder loop (`cargo xtask vectorize`). | D3402, D3481 |
| 17 | The gap report: every SIMD entry above 0.80 of its scalar on a model, and every kernel entry whose comparison is our own code, is reported. This is a report, never a failure. | D2978 |

## 5. Waivers and trades

| # | Rule | Source |
| --- | --- | --- |
| 18 | **A waiver only postpones the work.** It names an open item, and the work is done in a later round. It is not an acceptance. Justified slowness (rules 11, 20, 21) and waivers are separate categories. | the maintainer (2026-11-30) |
| 19 | A plain `waiver` never keeps a `release` entry above 1.10. It keeps a `dev` entry above 1.50 only while it names its open item and says "awaiting the maintainer's decision". | D2779 |
| 20 | `accuracy_trade`: a `release` entry may go up to **1.20** while all three hold:<br>– ours is at least 3 dB more accurate;<br>– the opponent is below 100 dB;<br>– the ratio is at most 1.20 on both models. | D2760 |
| 21 | `contract_trade`: a `release` entry may go up to **1.20** only if all three are stated:<br>– the library provably does less work (`less work:`);<br>– the gain of the extra work, with figures (`gain:`);<br>– the attempts to make the extra work cheaper (`attempts:`). | D3000 |

## 6. Accuracy

| # | Rule | Source |
| --- | --- | --- |
| 22 | **Golden first.** The f64 golden is the optimum and target number one. A library is a yardstick only where the optimum cannot be reached. | D34 |
| 23 | Per entry and level, ours is at most 1 dB below the opponent's SNR, or the entry carries an `accuracy_waiver`. `Q15` is judged by its SNR against f64. | D34, D2749 |
| 24 | The contracts of [kernels.md](kernels.md) are fixed: bit-exactness where a contract says so, exact `Q15` sums, rounding with saturation. Only the maintainer decides a contract change. | — |
| 25 | **Never loosen a test, limit, bound or guard, and never re-point a test to an old or frozen reference.** When one side lags, fix the lagging side. | the maintainer |

## 7. The scalar code (`<kernel>_scalar`)

| # | Rule | Source |
| --- | --- | --- |
| 26 | **One portable form per kernel**, with no switch by platform or instruction set. The only switches are by hardware class: the integer word size (`sdrk_word32`), the `INTEGER_PATH` of `convert_out` on targets without a double-precision FPU, and the `std` square root. `sdrk-core` is `forbid(unsafe_code)`. Its `std` feature serves `sqrt_f32` / `sqrt_f64` only; any other `std` switch needs a new decision of the maintainer. | D67, O6b (D3405, D3407) |
| 27 | The form is **fast on the microcontroller proxy `scalar-a72` and vectorises well**. The block forms serve this: `block::map`, `zip`, `unzip`, `map_pairs`, `unzip_pairs`, `tap_blocks`. | O6c–O6e (D3450, D3483, D3500) |
| 28 | **Weigh the trade-offs.** About 1 % loss on the proxy is acceptable for clearly larger gains elsewhere. Larger proxy losses go to the maintainer with their figures. A change must not make `scalar-a72` slower beyond such a weighed trade. | the maintainer (2026-12-09), D3410 |

## 8. The SIMD paths (`<kernel>` at a level)

| # | Rule | Source |
| --- | --- | --- |
| 29 | **No switch to the scalar code.** Two things are forbidden:<br>– fixing a slow SIMD path by switching its level or entry to the scalar code;<br>– making the scalar code slower so that a gate passes.<br>Reviews treat both as a blocker. | the maintainer (2026-12-05) |
| 30 | If a real SIMD form cannot beat its scalar after an honest attempt, the best real form stays. It gets a `cycle_waiver` with its cause and an open item. | D321, rule 18 |
| 31 | Forms specific to an instruction set belong only in the SIMD path of their level, never in the scalar code. | O6b |
| 32 | An explicit SIMD path that ties with its scalar (about 1.00) is accepted. It is not deleted as a duplicate. | D3019 |

## 9. Code

| # | Rule | Source |
| --- | --- | --- |
| 33 | **Normal code over `asm!`**: plain Rust, intrinsics or `fearless_simd`, even if they measure slightly slower. Never add `asm!` for speed. `core::hint::black_box` is normal code and may serve as a compiler barrier that keeps a measured form; every use carries a comment naming the transformation it prevents, and it is measured like any form. | the maintainer (2026-12-08, 2026-12-14, D3648) |
| 34 | No special cases by input class or entry name. | — |
| 35 | **No backward compatibility before 1.0.0.** Renames and API changes are hard breaks: no aliases, no deprecated names, no compatibility shims, even if a milestone asks for them. | the maintainer (2026-11-02) |

## 10. Process

| # | Rule | Source |
| --- | --- | --- |
| 36 | A round starts with a specification under [milestones](milestones/README.md). Implementation starts only after the maintainer's explicit go. In design discussions only the proposal is revised. | the maintainer |
| 37 | An **independent review** of every pull request before the merge. It checks for gamed tests and gates (special cases, switches to the scalar, re-pointed references, anything loosened) and for the numbers. Fixes are reviewed again. | the maintainer |
| 38 | Only the maintainer merges, and only by **rebase**; squash and merge commits are not used. A pull request that is behind `main` is rebased onto it on a new branch with a new pull request; nothing is ever force-pushed. Pushes name their refspec (`git push origin <src>:<dst>`). | the maintainer |
| 39 | Nothing is deleted without the maintainer's explicit approval: branches, files, entries, waivers of other rounds. A partial approval covers only what it names. | the maintainer |
| 40 | Bookkeeping:<br>– every judgement call becomes a decision with its D number in [decisions-log.md](decisions-log.md); a round takes a block of numbers that no other branch uses;<br>– a decision that a new one supersedes moves to [decisions-obsolete.md](decisions-obsolete.md) in the same pull request, word for word with the mark **Superseded by D…**; one that a new one changes in part stays in the log with a note **amended by D…**;<br>– the log holds only what binds future work; a pure record (a step report, a measurement of its day, an implementation note that the code shows) goes to [decisions-history.md](decisions-history.md), word for word, not to the log;<br>– D numbers are unique across the three files; a D number not in decisions-log.md is in decisions-history.md or decisions-obsolete.md;<br>– open points go to [open-items.md](open-items.md);<br>– the status of a round is kept current in its milestone file;<br>– user-visible changes get an entry in `CHANGELOG.md`. | R1, R9 |

## 11. Form

| # | Rule | Source |
| --- | --- | --- |
| 41 | Everything in the repository is in English: code, comments, tests, docs, commits, pull requests, issues. | the maintainer |
| 42 | Commits and pull requests name no tool or assistant: no co-author trailers, no generated-by footers. | the maintainer |
| 43 | A kernel is always named with its variant: `<kernel>_scalar` for the scalar entry, `<kernel>` with its level for a SIMD path (for example `mag_q15` at `neon`, `add_cq15` at `sse2`). | the maintainer |
