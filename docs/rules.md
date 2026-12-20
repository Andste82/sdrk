# The rules of SDRk

This file is the **single source of the rules**: how kernels are developed, measured and judged, and how work reaches `main`. Every person and every agent working on SDRk follows it. A rule is changed by the maintainer only. Each change is recorded as a decision in [decisions-log.md](decisions-log.md), and this file is updated in the same pull request. The rules name no decision: each rule states its whole content here, so that it stands when the decisions it grew from are gone. `cargo xtask check docs` fails on any decision number in this file.

Other documents give the details. They link here instead of restating a rule:
- [performance.md](performance.md): the method, the core models, the tables of record;
- [kernels.md](kernels.md): the contracts of the kernels;
- [../CONTRIBUTING.md](../CONTRIBUTING.md): the ground rules of the code (R1 to R9), versioning and releases.

## 1. The measure

| # | Rule |
| --- | --- |
| 1 | Speed is **simulated cycles per sample**: `llvm-mca` 23.1.1 with SDRk's three patches in `assets/` (the scheduling models, the move elimination, the store-to-load dependencies through memory), on the executed code of the entry (method: [performance.md](performance.md#method)). A load that reads what a store of the simulated loop wrote through the same address expression waits for that store, in the same iteration or across the back edge; no other load waits for a store. Code outside every loop of the graph of its object (calls are not edges of that graph) goes by the counts of the profile: where it runs once per call of the measured entry, it is taken to run on new data, and its loads wait only for the stores before them in the same run, never for the stores at its end of a repetition before; where a caller's loop enters it at least twice per call of the entry (a function called per sample or per item), its loads also wait for the stores of its call before, as in a loop, so a state that it keeps in its object is followed. The decision never goes by an entry or a library. A store that a load of the loop reads issues once its data and its address are ready, not in order behind the older loads and stores; every other store keeps the order of the release. No wall-clock timings. |
| 2 | Every level is judged on **both** of its core models, and every cap must hold on each of them:<br>– `sse2`, `sse4.2`: `skylake` / `znver2`;<br>– `avx2`: `znver3` / `alderlake`;<br>– `avx512`: `znver4` / `sapphirerapids`;<br>– `neon`: `cortex-a72` / `cortex-a76`;<br>– `simd128`: wasmtime / Cranelift code on `znver3` / `alderlake`.<br>Measured on both models and **reported, not judged** (rule 8):<br>– `scalar-a72`: the microcontroller proxy, AArch64 with the vectorizers off, on `cortex-a72` / `cortex-a76`; its speed is judged there only for the code that runs everywhere, the accuracy of every scalar entry against its foreign opponent (rule 23);<br>– `avx2-novec`, `neon-novec`: the scalar code with the vectorizers off, on the models of `avx2` and `neon` (the gain of the vectorisation). |
| 3 | Instructions per sample only where no core model exists: in-order cores such as Cortex-M4, which are reported only, with no caps, until the microcontrollers have kernel variants of their own (rule 8). |
| 4 | A data-dependent branch on the hot path costs `cycles + mispredictions × penalty`. The mispredictions come from `cargo measure <entry> --branches`. |
| 5 | Measurements of record run in CI (`nightly.yml`, `measure_only`), never as long local runs. Locally: the changed crates and short checks only. |

## 2. The opponents

| # | Rule |
| --- | --- |
| 6 | **Like with like.** The opponent is an established library with the same algorithm and work, built for the **same SIMD level** as the code it is compared with: VOLK, FFTW, rustfft, KissFFT, KFR, CMSIS-DSP, GNU Radio, liquid-dsp. Where such an opponent exists, it judges the entry. An opponent built for a lower level fails the check, except under rule 6a. |
| 6a | **Without a SIMD opponent, the best available one.** Where no opponent of the SIMD level exists, the SIMD entry is judged against the best available foreign opponent with the same algorithm and work, even if it is scalar or portable C or built for a lower level, with the normal status, caps and trades (rules 9, 20, 21); the lack of a SIMD opponent alone makes no entry `info`. Such an unequal comparison is always marked: the entry carries an `unequal` text that says why, exactly where its judged opponent is not a SIMD form of the level and nowhere else, and the cycles page and the tables mark its status `unequal`. A SIMD entry whose measured comparison is our own scalar is judged against the foreign opponent of its `<kernel>_scalar` entry at the same level, with the figures of that entry's record, where the measurement binary runs the same opponent code on the same workload for both; an opponent that does other or less work than the SIMD entry judges nothing, and the entry stays `info`. Rule 12 still compares the SIMD entry with its scalar. Rule 7 is unchanged. Mechanics: [performance.md](performance.md). |
| 7 | **Never a status against our own code.** A `release` or `dev` entry whose comparison is our own code fails: our scalar, our build of another level, or another kernel of ours. Such a comparison is `info`. |
| 8 | **Every code is judged where it really runs.** The SIMD path of a level is judged against the strongest foreign opponent: the opponent of its level (rule 6), or without one the best foreign opponent, marked `unequal` (rule 6a). The scalar code (`<kernel>_scalar`) does not run for users on a machine with SIMD code: there it is the bar of rule 12, the highest possible one when it vectorises well (rule 27). So a scalar entry is `info` at every SIMD level and on the microcontroller proxy `scalar-a72`: measured against established scalar code (at `scalar-a72` built as plain C, `-O3 -fno-tree-vectorize`, `-march=armv8-a+nosimd`) and reported, its speed never judged. **Its accuracy stays judged:** its SNR against its foreign opponent (rule 23) is judged once, on `scalar-a72`, where the opponent is plain scalar C (accuracy does not depend on the machine), with its `accuracy_waiver` or `accuracy_trade` (`"accuracy": "judged"`); only where that opponent does other work is its SNR reported (`"accuracy": "reported"`, the `info_reason` says why). The contracts of [kernels.md](kernels.md) (rule 24) bind it as every code. The microcontrollers are measured, not judged (`scalar-a72`, the Cortex-M4 counts), until they have kernel variants of their own with their own opponents. The levels with the vectorizers off are reported only. **The code that runs everywhere stays judged:** the entries without a SIMD path at any level (`squelch`, the protocol entries) at every level, `scalar-a72` included; the kernels on the list `NOT_ACCELERATED` (rule 12) through their SIMD entries at the SIMD levels and through their scalar entries at `scalar-a72`. |

## 3. Caps and colours

The ratio is our cycles divided by the opponent's, on each model.

| # | Rule |
| --- | --- |
| 9 | `goal` **≤ 1.00** (green). `release` **≤ 1.10**: a release entry above it fails, unless a trade of rules 20 and 21 holds; between 1.00 and 1.10 it is yellow. `dev` **≤ 1.50**: only while a kernel is under development, never in a release. `info`: not judged, no colour. |
| 10 | **Red**: above 1.10 without a valid reason. Red means: **make it better**. A waiver alone stays red. |
| 11 | **Light blue**: above 1.10 for a stated reason. The reason is one of these:<br>– a `slower_because` text (`more work:`, `more accurate:` or `more robust:`);<br>– an `accuracy_trade`;<br>– a `contract_trade`.<br>The caps decide the status; the colour only shows it. |

## 4. The gates

| # | Rule |
| --- | --- |
| 12 | **SIMD not slower than its scalar, and not the scalar.** `cycles(<kernel>) ≤ cycles(<kernel>_scalar)` on both models of every level, compared at two decimals; a kernel entry without a `_scalar` entry is compared with its comparison `sdrk scalar`. A SIMD entry that runs the scalar code is a violation too (rule 29). The only exception is a kernel without a SIMD path at any level, a true recursion (every sample needs the result of the one before), on the reviewed list `NOT_ACCELERATED` with its reason and decision; it passes only where it runs the scalar at every SIMD level. A violation needs a `cycle_waiver` that names an open item. Mechanics: [performance.md](performance.md). |
| 12a | **Rule 12 at `avx2-runtime` too.** The build with run-time detection is the build most users get. There every SIMD entry is compared with its `<kernel>_scalar` **as the run-time build compiles it**, on both models `znver3` / `alderlake`, at two decimals, and must be at most as slow. A level that ties with that scalar on both models runs the scalar. A switch to the scalar or a close miss is red and needs an honest `cycle_waiver` that names an open item (rule 18). A level that runs the scalar code fails as a switch to the scalar (rule 29) unless its kernel is on the list `NOT_ACCELERATED`, exactly as in rule 12. Mechanics: [performance.md](performance.md). |
| 12b | **The run-time report.** Every entry that is more than 1 % slower on a model at `avx2-runtime` than in the committed records of `main` is listed with its figures by `cargo xtask check cycles`. This is a report, never a failure. |
| 13 | `avx2-runtime` (run-time detection) is judged like `avx2` against the opponent of the entry's `avx2` record. |
| 14 | Every judged row above 1.10 says why, with one of: a `slower_because` text, a waiver, or a trade. |
| 15 | Fixed point (`Q15`, `CQ15`) at `simd128` is judged like at every other level. |
| 16 | A scalar kernel that `benches/vectorize.json` expects to vectorise must vectorise at `avx2`, `neon` and `simd128`, or name an open item. Only the block loop counts, not the remainder loop (`cargo xtask vectorize`). |
| 17 | The gap report: every SIMD entry above 0.80 of its scalar on a model, and every kernel entry whose comparison is our own code, is reported. This is a report, never a failure. |

## 5. Waivers and trades

| # | Rule |
| --- | --- |
| 18 | **A waiver only postpones the work.** It names an open item, and the work is done in a later round. It is not an acceptance. Justified slowness (rules 11, 20, 21) and waivers are separate categories. |
| 19 | A plain `waiver` never keeps a `release` entry above 1.10. It keeps a `dev` entry above 1.50 only while it names its open item and says "awaiting the maintainer's decision". |
| 20 | `accuracy_trade`: a `release` entry may go up to **1.20** while all three hold:<br>– ours is at least 3 dB more accurate;<br>– the opponent is below 100 dB;<br>– the ratio is at most 1.20 on both models. |
| 21 | `contract_trade`: a `release` entry may go up to **1.20** only if all three are stated:<br>– the library provably does less work (`less work:`);<br>– the gain of the extra work, with figures (`gain:`);<br>– the attempts to make the extra work cheaper (`attempts:`). |

## 6. Accuracy

| # | Rule |
| --- | --- |
| 22 | **Golden first.** The f64 golden is the optimum and target number one. A library is a yardstick only where the optimum cannot be reached. |
| 23 | **Accuracy is always judged, independent of level and machine.** Whether an entry has a speed status at a level or is only reported does not change that its accuracy is checked against its opponent and against the f64 reference (rules 22 and 24); only where the opponent does other work is the comparison with it reported, the check against the f64 reference holds always. Per entry and level whose accuracy is judged (every `release` and `dev` entry, and the scalar entries on `scalar-a72` against a foreign opponent, rule 8), ours is at most 1 dB below the opponent's SNR, or the entry carries an `accuracy_waiver`. On a scalar entry whose speed is not judged, an `accuracy_trade` is held to the first two conditions of rule 20, its accuracy. `Q15` is judged by its SNR against f64. |
| 24 | The contracts of [kernels.md](kernels.md) are fixed: bit-exactness where a contract says so, exact `Q15` sums, rounding with saturation. Only the maintainer decides a contract change. |
| 25 | **Never loosen a test, limit, bound or guard, and never re-point a test to an old or frozen reference.** When one side lags, fix the lagging side. |

## 7. The scalar code (`<kernel>_scalar`)

| # | Rule |
| --- | --- |
| 26 | **One portable form per kernel**, with no switch by platform or instruction set. The only switches are by hardware class: the integer word size (`sdrk_word32`), the `INTEGER_PATH` of `convert_out` on targets without a double-precision FPU, and the `std` square root. `sdrk-core` and `sdrk-kernels-scalar` are `forbid(unsafe_code)`. Their `std` is for the square root only: the `std` feature of `sdrk-core` serves `sqrt_f32` / `sqrt_f64`, that of `sdrk-kernels-scalar` only enables it; any other `std` switch in either crate needs a new decision of the maintainer. |
| 27 | **Vectorisable first.** Priority one of the form is that it vectorises well at every SIMD level: there it is the bar of rule 12 and never runs for users. Its speed without vectors (`scalar-a72`, the levels with the vectorizers off) comes second and is reported. The block forms serve this: `block::map`, `zip`, `unzip`, `map_pairs`, `tap_blocks`. The code that runs everywhere (rule 8) runs as it is at every level, so its speed counts at every level. |
| 28 | **Weigh the trade-offs at the vectorised levels.** The levels with vector code decide a change of the scalar code: `sse2`, `sse4.2`, `avx2`, `avx2-runtime`, `avx512`, `neon`, `simd128`, each on both models. About 1 % loss on one of them is acceptable for clearly larger gains elsewhere; larger losses go to the maintainer with their figures. Losses at `scalar-a72` and at the levels with the vectorizers off are reported with their figures and decide nothing, except that the code that runs everywhere keeps its caps at `scalar-a72` (rule 8). |

## 8. The SIMD paths (`<kernel>` at a level)

| # | Rule |
| --- | --- |
| 29 | **No switch to the scalar code.** Two things are forbidden:<br>– fixing a slow SIMD path by switching its level or entry to the scalar code;<br>– making the scalar code slower so that a gate passes.<br>Reviews treat both as a blocker. |
| 30 | If a real SIMD form cannot beat its scalar after an honest attempt, the best real form stays. It gets a `cycle_waiver` with its cause and an open item (rule 18). |
| 31 | Forms specific to an instruction set belong only in the SIMD path of their level, never in the scalar code. |
| 32 | An explicit SIMD path that ties with its scalar (about 1.00) is accepted: it keeps the speed independent of how the compiler vectorises the scalar code. It is preferred over a switch to the scalar and is not deleted as a duplicate. |

## 9. Code

| # | Rule |
| --- | --- |
| 33 | **Normal code over `asm!`**: plain Rust, intrinsics or `fearless_simd`, even if they measure slightly slower. Never add `asm!` for speed. `core::hint::black_box` is normal code and may serve as a compiler barrier that keeps a measured form; every use carries a comment naming the transformation it prevents, and it is measured like any form. |
| 34 | No special cases by input class or entry name. |
| 35 | **No backward compatibility before 1.0.0.** Renames and API changes are hard breaks: no aliases, no deprecated names, no compatibility shims, even if a milestone asks for them. |

## 10. Process

| # | Rule |
| --- | --- |
| 36 | A round starts with a specification under [milestones](milestones/README.md). Implementation starts only after the maintainer's explicit go. In design discussions only the proposal is revised. |
| 37 | An **independent review** of every pull request before the merge. It checks for gamed tests and gates (special cases, switches to the scalar, re-pointed references, anything loosened) and for the numbers. Fixes are reviewed again. |
| 38 | Only the maintainer merges, and only by **rebase**; squash and merge commits are not used. A pull request that is behind `main` is rebased onto it on a new branch with a new pull request; nothing is ever force-pushed. Pushes name their refspec (`git push origin <src>:<dst>`). |
| 39 | Nothing is deleted without the maintainer's explicit approval: branches, files, entries, waivers of other rounds. A partial approval covers only what it names. |
| 40 | Bookkeeping:<br>– every judgement call becomes a decision with its D number in [decisions-log.md](decisions-log.md); a round takes a block of numbers that no other branch uses;<br>– a decision that a new one supersedes moves to [decisions-obsolete.md](decisions-obsolete.md) in the same pull request, word for word with the mark **Superseded by D…**; one that a new one changes in part stays in the log with a note **amended by D…**;<br>– the log holds only what binds future work; a pure record (a step report, a measurement of its day, an implementation note that the code shows) goes to [decisions-history.md](decisions-history.md), word for word, not to the log;<br>– D numbers are unique across the three files; a D number not in decisions-log.md is in decisions-history.md or decisions-obsolete.md;<br>– open points go to [open-items.md](open-items.md);<br>– the status of a round is kept current in its milestone file;<br>– user-visible changes get an entry in `CHANGELOG.md`. |

## 11. Form

| # | Rule |
| --- | --- |
| 41 | Everything in the repository is in English: code, comments, tests, docs, commits, pull requests, issues. |
| 42 | Commits and pull requests name no tool or assistant: no co-author trailers, no generated-by footers. |
| 43 | A kernel is always named with its variant: `<kernel>_scalar` for the scalar entry, `<kernel>` with its level for a SIMD path (for example `mag_q15` at `neon`, `add_cq15` at `sse2`). |
