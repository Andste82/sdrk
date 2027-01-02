# The rules of SDRk

This file is the **single source of the rules**: how kernels are developed, measured and judged, how the code is built, and how work reaches `main`. Every person and every agent working on SDRk follows it. A rule is changed by the maintainer only, as an `R###` of this file. If a rule and the instruction of an issue conflict, stop and ask; do not guess.

Other documents give the details and link here instead of restating a rule: `method.md` the method and the core models, `docs/kernels/<kernel>.md` and `docs/blocks/<block>.md` what is specific to a kernel or a block.

## 1. The measure

| # | Rule |
| --- | --- |
| R001 | Speed is **simulated cycles per sample**: `llvm-mca` 23.1.1 with SDRk's three patches in `assets/` (the scheduling models, the move elimination, the store-to-load dependencies through memory), on the executed code of the entry (method: `method.md`). A load that reads what a store of the simulated loop wrote through the same address expression waits for that store, in the same iteration or across the back edge; no other load waits for a store. Code outside every loop of the graph of its object (calls are not edges of that graph) goes by the counts of the profile: where it runs once per call of the measured entry, it is taken to run on new data, and its loads wait only for the stores before them in the same run, never for the stores at its end of a repetition before; where a caller's loop enters it at least twice per call of the entry (a function called per sample or per item), its loads also wait for the stores of its call before, as in a loop, so a state that it keeps in its object is followed. The decision never goes by an entry or a library. A store that a load of the loop reads issues once its data and its address are ready, not in order behind the older loads and stores; every other store keeps the order of the release. No wall-clock timings. |
| R002 | Every level is judged on **both** of its core models, and every cap must hold on each of them:<br>– `sse2`, `sse4.2`: `skylake` / `znver2`;<br>– `avx2`: `znver3` / `alderlake`;<br>– `avx512`: `znver4` / `sapphirerapids`;<br>– `neon`: `cortex-a72` / `cortex-a76`;<br>– `simd128`: wasmtime / Cranelift code on `znver3` / `alderlake`.<br>Measured on both models and **reported, not judged** (R009):<br>– `scalar-a72`: the microcontroller proxy, AArch64 with the vectorizers off, on `cortex-a72` / `cortex-a76`; its speed is judged there only for the code that runs everywhere, the accuracy of every scalar entry against its foreign opponent (R026);<br>– `avx2-novec`, `neon-novec`: the scalar code with the vectorizers off, on the models of `avx2` and `neon` (the gain of the vectorisation). |
| R003 | Instructions per sample only where no core model exists: in-order cores such as Cortex-M4, which are reported only, with no caps, until the microcontrollers have kernel variants of their own (R009). |
| R004 | A data-dependent branch on the hot path costs `cycles + mispredictions × penalty`. The mispredictions come from `cargo measure <entry> --branches`. |
| R005 | Measurements of record run in CI (`nightly.yml`, `measure_only`), never as long local runs. Locally: the changed crates and short checks only. |

## 2. The opponents

| # | Rule |
| --- | --- |
| R006 | **Like with like.** The opponent is an established library with the same algorithm and work, built for the **same SIMD level** as the code it is compared with: VOLK, FFTW, rustfft, KissFFT, KFR, CMSIS-DSP, GNU Radio, liquid-dsp. Where such an opponent exists, it judges the entry. An opponent built for a lower level fails the check, except under R007. |
| R007 | **Without a SIMD opponent, the best available one.** Where no opponent of the SIMD level exists, the SIMD entry is judged against the best available foreign opponent with the same algorithm and work, even if it is scalar or portable C or built for a lower level, with the normal status, caps and trades (R010, R023, R024); the lack of a SIMD opponent alone makes no entry `info`. Such an unequal comparison is always marked: the entry carries an `unequal` text that says why, exactly where its judged opponent is not a SIMD form of the level and nowhere else, and the cycles page marks its status `unequal`. A SIMD entry whose measured comparison is our own scalar is judged against the foreign opponent of its `<kernel>_scalar` entry at the same level, with the figures of that entry's record, where the measurement binary runs the same opponent code on the same workload for both; an opponent that does other or less work than the SIMD entry judges nothing, and the entry stays `info`. R013 still compares the SIMD entry with its scalar. R008 is unchanged. Mechanics: `method.md`. |
| R008 | **Never a status against our own code.** A `release` or `dev` entry whose comparison is our own code fails: our scalar, our build of another level, or another kernel of ours. Such a comparison is `info`. |
| R009 | **Every code is judged where it really runs.** The SIMD path of a level is judged against the strongest foreign opponent: the opponent of its level (R006), or without one the best foreign opponent, marked `unequal` (R007). The scalar code (`<kernel>_scalar`) does not run for users on a machine with SIMD code: there it is the bar of R013, the highest possible one when it vectorises well (R030). So a scalar entry is `info` at every SIMD level and on the microcontroller proxy `scalar-a72`: measured against established scalar code (at `scalar-a72` built as plain C, `-O3 -fno-tree-vectorize`, `-march=armv8-a+nosimd`) and reported, its speed never judged. **Its accuracy stays judged:** its SNR against its foreign opponent (R026) is judged once, on `scalar-a72`, where the opponent is plain scalar C (accuracy does not depend on the machine), with its `accuracy_waiver` or `accuracy_trade` (`"accuracy": "judged"`); only where that opponent does other work is its SNR reported (`"accuracy": "reported"`, the `info_reason` says why). The contracts (R027) bind it as every code. The microcontrollers are measured, not judged (`scalar-a72`, the Cortex-M4 counts), until they have kernel variants of their own with their own opponents. The levels with the vectorizers off are reported only. **The code that runs everywhere stays judged:** the entries without a SIMD path at any level (`squelch`, the protocol entries) at every level, `scalar-a72` included; the kernels on the list `NOT_ACCELERATED` (R013) through their SIMD entries at the SIMD levels and through their scalar entries at `scalar-a72`. |

## 3. Caps and colours

The ratio is our cycles divided by the opponent's, on each model.

| # | Rule |
| --- | --- |
| R010 | `goal` **≤ 1.00** (green). `release` **≤ 1.10**: a release entry above it fails, unless a trade of R023 and R024 holds; between 1.00 and 1.10 it is yellow. `dev` **≤ 1.50**: only while a kernel is under development; in a release only with a waiver that names its open issue (R022) or a stated reason of R012. `info`: not judged, no colour. |
| R011 | **Red**: above 1.10 without a valid reason. Red means: **make it better**. A waiver alone stays red. |
| R012 | **Light blue**: above 1.10 for a stated reason. The reason is one of these:<br>– a `slower_because` text (`more work:`, `more accurate:` or `more robust:`);<br>– an `accuracy_trade`;<br>– a `contract_trade`.<br>The caps decide the status; the colour only shows it. |

## 4. The gates

| # | Rule |
| --- | --- |
| R013 | **SIMD not slower than its scalar, and not the scalar.** `cycles(<kernel>) ≤ 1.005 · cycles(<kernel>_scalar)` on both models of every level, compared unrounded: the SIMD entry is at most 0.5 % above its scalar; a kernel entry without a `_scalar` entry is compared with its comparison `sdrk scalar`. A SIMD entry that runs the scalar code is a violation too (R032). The only exception is a kernel without a SIMD path at any level, a true recursion (every sample needs the result of the one before), on the reviewed list `NOT_ACCELERATED` with its reason and decision; it passes only where it runs the scalar at every SIMD level. A violation needs a `cycle_waiver` that names an open issue. Mechanics: `method.md`. |
| R014 | **R013 at `avx2-runtime` too.** The build with run-time detection is the build most users get. There every SIMD entry is compared with its `<kernel>_scalar` **as the run-time build compiles it**, on both models `znver3` / `alderlake`, unrounded, and must be at most 0.5 % slower, as in R013. A level that ties with that scalar on both models (within 0.5 % either way) runs the scalar. A switch to the scalar or a close miss is red and needs an honest `cycle_waiver` that names an open issue (R021). A level that runs the scalar code fails as a switch to the scalar (R032) unless its kernel is on the list `NOT_ACCELERATED`, exactly as in R013. Mechanics: `method.md`. |
| R015 | **The run-time report.** Every entry that is more than 1 % slower on a model at `avx2-runtime` than in the committed records of `main` is listed with its figures by `cargo xtask check cycles`. This is a report, never a failure. |
| R016 | `avx2-runtime` (run-time detection) is judged like `avx2` against the opponent of the entry's `avx2` record. |
| R017 | Every judged row above 1.10 says why, with one of: a `slower_because` text, a waiver, or a trade. |
| R018 | Fixed point (`Q15`, `CQ15`) at `simd128` is judged like at every other level. |
| R019 | A scalar kernel that `benches/vectorize.json` expects to vectorise must vectorise at `avx2`, `neon` and `simd128`, or name an open issue. Only the block loop counts, not the remainder loop (`cargo xtask vectorize`). |
| R020 | The gap report: every SIMD entry above 0.80 of its scalar on a model, and every kernel entry whose comparison is our own code, is reported. This is a report, never a failure. |

## 5. Waivers and trades

| # | Rule |
| --- | --- |
| R021 | **A waiver only postpones the work.** Every waiver of every kind names an open issue `#<n>`; a `K-` or `B-` decision alone does not do. The work is done in a later round. It is not an acceptance. Justified slowness (R012, R023, R024) and waivers are separate categories. |
| R022 | A plain `waiver` never keeps a `release` entry above 1.10. It keeps a `dev` entry above 1.50 only while it names its open issue and says "awaiting the maintainer's decision". |
| R023 | `accuracy_trade`: a `release` entry may go up to **1.20** while all three hold:<br>– ours is at least 3 dB more accurate;<br>– the opponent is below 100 dB;<br>– the ratio is at most 1.20 on both models. |
| R024 | `contract_trade`: a `release` entry may go up to **1.20** only if all three are stated:<br>– the library provably does less work (`less work:`);<br>– the gain of the extra work, with figures (`gain:`);<br>– the attempts to make the extra work cheaper (`attempts:`). |

## 6. Accuracy

| # | Rule |
| --- | --- |
| R025 | **Golden first.** The f64 golden is the optimum and target number one. A library is a yardstick only where the optimum cannot be reached. The SNR of ours in the records is the regression guard: it falls by at most 1 dB against the committed records, and an exact result (999) that becomes inexact falls from 999; on a change of the records an `accuracy_waiver` of the entry and level (R021) admits a larger drop (method.md, Accuracy). |
| R026 | **Accuracy is always judged, independent of level and machine.** Whether an entry has a speed status at a level or is only reported does not change that its accuracy is checked against its opponent and against the f64 reference (R025 and R027); only where the opponent does other work is the comparison with it reported, the check against the f64 reference holds always. Per entry and level whose accuracy is judged (every `release` and `dev` entry, and the scalar entries on `scalar-a72` against a foreign opponent, R009), ours is at most 1 dB below the opponent's SNR, or the entry carries an `accuracy_waiver`. Where the contract of a kernel forbids fused operations so that every level gives the same bits, and the opponent fuses, ours may be up to 2 dB below while it is at least 140 dB: the entry carries an `accuracy_unfused` that names the decision of the contract, which is no waiver and needs no issue. On a scalar entry whose speed is not judged, an `accuracy_trade` is held to the first two conditions of R023, its accuracy. `Q15` is judged by its SNR against f64. |
| R027 | The contracts are fixed, the generic one (R081 to R090, R111, R112) and that of each kernel in `docs/kernels/<kernel>.md`: bit-exactness where a contract says so, exact `Q15` sums, rounding with saturation. Only the maintainer decides a contract change. |
| R028 | **Never loosen a test, limit, bound or guard, and never re-point a test to an old or frozen reference.** When one side lags, fix the lagging side. |

## 7. The scalar code (`<kernel>_scalar`)

| # | Rule |
| --- | --- |
| R029 | **One portable form per kernel**, with no switch by platform or instruction set. The only switches are by hardware class: the integer word size (`sdrk_word32`), the `INTEGER_PATH` of `convert_out` on targets without a double-precision FPU, and the `std` square root. `sdrk-core` and `sdrk-kernels-scalar` are `forbid(unsafe_code)`. Their `std` is for the square root only: the `std` feature of `sdrk-core` serves `sqrt_f32` / `sqrt_f64`, that of `sdrk-kernels-scalar` only enables it; any other `std` switch in either crate needs a new rule of the maintainer. |
| R030 | **Vectorisable first.** Priority one of the form is that it vectorises well at every SIMD level: there it is the bar of R013 and never runs for users. Its speed without vectors (`scalar-a72`, the levels with the vectorizers off) comes second and is reported. The block forms serve this: `block::map`, `zip`, `unzip`, `map_pairs`, `tap_blocks`. The code that runs everywhere (R009) runs as it is at every level, so its speed counts at every level. |
| R031 | **Weigh the trade-offs at the vectorised levels.** The levels with vector code decide a change of the scalar code: `sse2`, `sse4.2`, `avx2`, `avx2-runtime`, `avx512`, `neon`, `simd128`, each on both models. About 1 % loss on one of them is acceptable for clearly larger gains elsewhere; larger losses go to the maintainer with their figures. Losses at `scalar-a72` and at the levels with the vectorizers off are reported with their figures and decide nothing, except that the code that runs everywhere keeps its caps at `scalar-a72` (R009). |

## 8. The SIMD paths (`<kernel>` at a level)

| # | Rule |
| --- | --- |
| R032 | **No switch to the scalar code.** Two things are forbidden:<br>– fixing a slow SIMD path by switching its level or entry to the scalar code;<br>– making the scalar code slower so that a gate passes.<br>Reviews treat both as a blocker. |
| R033 | If a real SIMD form cannot beat its scalar after an honest attempt, the best real form stays. It gets a `cycle_waiver` with its cause and an open issue (R021). |
| R034 | Forms specific to an instruction set belong only in the SIMD path of their level, never in the scalar code. |
| R035 | An explicit SIMD path that ties with its scalar (about 1.00) is accepted: it keeps the speed independent of how the compiler vectorises the scalar code. It is preferred over a switch to the scalar and is not deleted as a duplicate. |

## 9. Code

| # | Rule |
| --- | --- |
| R036 | **Normal code over `asm!`**: plain Rust, intrinsics or `fearless_simd`, even if they measure slightly slower. Never add `asm!` for speed. `core::hint::black_box` is normal code and may serve as a compiler barrier that keeps a measured form; every use carries a comment naming the transformation it prevents, and it is measured like any form. |
| R037 | No special cases by input class or entry name. |
| R038 | **No backward compatibility before 1.0.0.** Renames and API changes are hard breaks: no aliases, no deprecated names, no compatibility shims, even if an issue or a specification asks for them. |
| R110 | **No tuning of the inliner for a measurement.** Library code gets no per-caller copies or other means that steer the inliner for a measurement. |

## 10. Process

| # | Rule |
| --- | --- |
| R039 | A round starts with a specification in its GitHub issue and is named by its topic. Implementation starts only after the maintainer's explicit go. In design discussions only the proposal is revised. |
| R040 | An **independent review** of every pull request before the merge. It checks for gamed tests and gates (special cases, switches to the scalar, re-pointed references, anything loosened) and for the numbers. Fixes are reviewed again. |
| R041 | Only the maintainer merges, and only by **rebase**; squash and merge commits are not used. A pull request that is behind `main` is rebased onto it on a new branch with a new pull request; nothing is ever force-pushed. Pushes name their refspec (`git push origin <src>:<dst>`). |
| R042 | Nothing is deleted without the maintainer's explicit approval: branches, files, entries, waivers of other rounds. A partial approval covers only what it names. |
| R043 | Bookkeeping:<br>– every judgement call becomes a rule `R###` in this file or a decision `K-<kernel>-<n>` or `B-<block>-<n>` in its file (R105); there is no decision log and no other number;<br>– a superseded rule or decision is deleted (Git keeps it) and its number is not given again (R106);<br>– open points are GitHub issues (R107); the status of a round is kept current in its issue;<br>– user-visible changes get an entry in `CHANGELOG.md`. |

## 11. Form

| # | Rule |
| --- | --- |
| R044 | Everything in the repository is in English: code, comments, tests, docs, commits, pull requests, issues. |
| R045 | Commits and pull requests name no tool or assistant: no co-author trailers, no generated-by footers. |
| R046 | A kernel is always named with its variant: `<kernel>_scalar` for the scalar entry, `<kernel>` with its level for a SIMD path (for example `mag_q15` at `neon`, `add_cq15` at `sse2`). |

## 12. Work order and scope

| # | Rule |
| --- | --- |
| R047 | Work starts when every issue it depends on is done (merged on `main`). Work that does not depend on other open work may run in parallel, each on its own branch; the second one to merge rebases onto the first. Work uses only what its dependencies (and their dependencies) delivered; never implement items of later work "while you are at it". |
| R048 | Every change leaves the repository in a state where all of these commands succeed from a clean checkout: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace --all-features`, `cargo xtask check` (the architecture checks of R052 to R080), `cargo xtask bare-metal` (every heap-free crate built for `thumbv7em-none-eabihf`), `cargo xtask features`, and every command of the acceptance of its issue. |
| R049 | **Host platforms:** everything (build, tests, `xtask`, golden generator) works on Linux x86_64, Linux arm64 (Raspberry Pi, 64-bit OS) and Windows x86_64. No shell scripts or Makefiles; tools are Rust (`xtask`), except the independent references and checkers, which are Python so that they do not come from the Rust code they check: the golden generator, the wire-format examples, the cycles page and its checker, and the cross-check against `rtl_433`. The two exceptions: `.devcontainer/start.sh` starts or attaches to the development container on Linux hosts, outside build and test; `benches/refs/build.sh` builds the C references of the measurement, which `xtask` runs. Paths are built with `Path::join`; line endings are fixed by `.gitattributes`. CI builds the workspace and runs the whole test suite, `xtask` and the golden generator on all three hosts; the variants that depend only on the CPU architecture (SIMD levels fixed at compile time, builds without the static tables, the scalar-only build) run on one host per architecture (x86-64 on Linux, AArch64 on Linux arm64). |
| R050 | When something is ambiguous, choose the simplest solution that satisfies the written tests, and record the judgement call (R043). Never silently change a public API defined by an earlier round; if a change is unavoidable, update every caller and the affected docs in the same round and record it. |
| R051 | Naming: write **SDRk** only in prose, code comments (incl. rustdoc) and documentation; everything else in code is lowercase `sdrk` (identifiers, crate/package/module/file names, string literals such as error messages). Exception: fixed upper-case machine tokens — the `SDRK_` environment-variable prefix, the emulator protocol markers `SDRK-SUITE`/`SDRK-CASE`/`SDRK-PANIC` and the wire magic `b"SDRK"`. |

## 13. Layers and dependencies

| # | Rule |
| --- | --- |
| R052 | The layer of a crate is the `layer` key of `[package.metadata.sdrk]` in its manifest; its folder decides nothing. A crate uses through a normal or build dependency only the layers its row names (dev-dependencies are free); `cargo xtask check layers` enforces this from `cargo metadata`, by the table of layers below. |
| R053 | The layer `io` is below the layer `core`: `sdrk-core → sdrk-io` is allowed, the reverse is not. |
| R054 | The SIMD paths build on the scalar code: `sdrk-kernels-simd` depends on `sdrk-kernels-scalar`, never the reverse. Only `kernels`, `facade`, `suite` and `app` use `kernels-simd`: `blocks` and `pipeline` reach every kernel through `sdrk-kernels`, the choice of path. |
| R055 | `sdrk-proto` holds protocol logic without signal processing (bit and byte framing, checksums, packet types); it depends on `sdrk-io` only, and nothing below `sdrk-blocks` depends on it. |
| R056 | Only `sdrk-suite` and test code use the `reference` feature of `sdrk-core`. |
| R057 | External crates allowed in heap-free crates: `num-complex` (default-features = false, features = ["bytemuck"]), `libm`, `bytemuck`, `heapless`, `fearless_simd` (`sdrk-kernels-simd` only). Anything else needs a rule of the maintainer and must pass `cargo deny`. |

The layers of R052:

| Layer | Crates | May depend on (workspace layers) | `no_std`, no heap |
| --- | --- | --- | --- |
| `io` | `sdrk-io` | — | yes |
| `core` | `sdrk-core` | `io` | yes |
| `kernels-scalar` | `sdrk-kernels-scalar` | `io`, `core` | yes |
| `kernels-simd` | `sdrk-kernels-simd` | `io`, `core`, `kernels-scalar` | yes |
| `kernels` | `sdrk-kernels` | `io`, `core`, `kernels-scalar`, `kernels-simd` | yes |
| `proto` | `sdrk-proto` | `io` | yes |
| `blocks` | `sdrk-blocks` | `io`, `core`, `kernels`, `proto` | yes |
| `pipeline` | `sdrk-pipeline` | `io`, `core`, `kernels`, `proto`, `blocks` | no (`std` and heap allowed) |
| `io-impl` | `sdrk-io-files`, `sdrk-io-rtlsdr`, `sdrk-io-hackrf`, `sdrk-io-espiq` | `io` | no |
| `testkit` | `sdrk-testkit` | `io`, `core`, `proto` | `no_std` by default; feature `std` adds file I/O |
| `io-virtual` | `sdrk-io-virtual` | `io`, `core`, `testkit` | `no_std` by default; feature `std` adds the `Loopback` |
| `audio` | `sdrk-audio` | `io`, `core`, `kernels`, `blocks` | `no_std` by default; feature `std` adds the buffer of a sound device |
| `audio-impl` | `sdrk-audio-soundcard` | `io`, `audio` | no |
| `facade` | `sdrk` | every layer above | yes with its default features |
| `suite` | `sdrk-suite` (`tests/suite`) | `io`, `core`, `kernels-scalar`, `kernels-simd`, `kernels`, `proto`, `blocks`, `testkit`, `io-virtual` | `no_std` by default; feature `std` adds file I/O |
| `app` | `sdrk-js`, `examples/*`, `targets/*`, `benches/*`, `tools/xtask`, `tests/system`, the fuzz crate | anything | no |

## 14. `no_std` and no heap

R058 to R063 apply to every crate of a layer marked "yes" in the table of R052.

| # | Rule |
| --- | --- |
| R058 | The crate root starts with `#![no_std]`. The crate never writes `extern crate alloc;` and never uses `Vec`, `Box`, `String`, `Rc`, `Arc`, `BTreeMap` or anything else that allocates. `cargo xtask bare-metal` builds these crates for `thumbv7em-none-eabihf`, which has no global allocator, so any accidental allocation fails the build. |
| R059 | Memory is provided by the caller. State types are generic over their storage: a field that holds samples has a type parameter `S: AsRef<[T]> + AsMut<[T]>` (read-only data: `S: AsRef<[T]>`). On a microcontroller the caller passes `[T; N]` or `&mut [T]`; in upper layers the caller may pass `Vec<T>`. Constructors validate lengths and return `Err`, never panic. |
| R060 | Fixed-capacity containers come from `heapless` when needed. |
| R061 | No function may keep more than 4 KiB on its stack (WASM and MCU stacks are small). Large buffers belong in caller-provided storage. The rule bounds optimised builds: the `release` and `emulated` profiles and every build of the embedded targets. `cargo xtask check stack` reads the frames from the machine code of `release` builds for x86-64 (AVX2, AVX-512, the run-time level), AArch64 and wasm32, and the CI fails on one above 4 KiB. `clippy.toml` sets `stack-size-threshold = 4096` and the workspace enables `clippy::large_stack_frames` and `clippy::large_stack_arrays` as errors. |
| R062 | Math functions come from `libm` (e.g. `libm::sinf`, `libm::atan2f`, `libm::log10f`), never from `f32::sin()` & co. This keeps code `no_std` **and** makes results identical on every platform because `libm` is pure Rust. |
| R063 | Only the crates for desktop and server hosts (Windows, Linux, macOS) use `std` and allocate: `sdrk-pipeline`, `sdrk-io-files`, `sdrk-io-rtlsdr`, `sdrk-io-hackrf`, `sdrk-io-espiq`, `sdrk-audio-soundcard` and `sdrk-js`. Every other crate also runs on microcontrollers and is `no_std`, every interface and trait included (`sdrk-io`, `sdrk-core`, the kernel crates, `sdrk-proto`, `sdrk-blocks`, `sdrk-audio`, the facade `sdrk`, and for tests `sdrk-testkit`, `sdrk-io-virtual`, `sdrk-suite`). Their optional feature `std` never allocates and does only this: the square root of `sdrk-core` (R029), the runtime CPU-feature detection of `sdrk-kernels-simd` (with its level cache, R075), JSON in the test code of `sdrk-testkit`, and forwarding these. The one exception is `std` of `sdrk-audio`: it adds the buffer between a flow and the thread of a sound device, which allocates while it is built and never afterwards. The pipeline allocates only while *building*; after `build()` returns, processing must not allocate (tested with a counting global allocator). |

## 15. Clean interfaces

| # | Rule |
| --- | --- |
| R064 | Each crate exposes a small, documented public API through `lib.rs` re-exports; everything else is `pub(crate)`. Module layout inside a crate is an implementation detail. |
| R065 | Public enums that may grow are `#[non_exhaustive]`. Public structs with invariants have private fields, a validating constructor (`new(...) -> Result<Self>`) and getters. |
| R066 | Kernels follow the **one trait per kernel** pattern: the trait is generic over the sample type, `Scalar` (in `sdrk-kernels-scalar`) implements it for every supported sample type, `Reference` (feature `reference`) implements it as the f64/integer specification, `sdrk-kernels-simd` implements only the variants it accelerates, and the facade type `sdrk_kernels::Sdrk` implements all of them by delegating to the chosen implementation. |
| R067 | Kernel calls never allocate, never block, never read a clock, never use randomness, and never print. |
| R068 | Every public item has a rustdoc comment; every public function with non-trivial behaviour has a doc example that compiles (`#![deny(missing_docs)]` in every library crate; `cargo test --doc` runs the examples). |
| R069 | All public types are `Send`; state types and blocks are also `Sync` unless they need interior mutability (they should not). Add compile-time assertions in each crate's tests: `fn _assert_send<T: Send>() {}` called for every public type. |

## 16. One error-handling scheme

| # | Rule |
| --- | --- |
| R070 | The lowest crate `sdrk-io` defines the shared classification: `#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)] #[non_exhaustive] pub enum ErrorKind` (`InvalidArgument`, `LengthMismatch`, `BufferTooSmall`, `OutOfRange`, `Unsupported`, `CapacityExceeded`, `InvalidState`, `ResourceLimit`, `Parse`, `Validation`, `Io`, `Device`, `Timeout`, `Disconnected`, `Internal`) and `pub trait SdrkError: core::error::Error { fn kind(&self) -> ErrorKind; }`. |
| R071 | Every library crate defines **its own** `pub enum Error` (`#[non_exhaustive]`, `Debug`, `Clone`, `PartialEq`) and `pub type Result<T, E = Error> = core::result::Result<T, E>;`. The enum implements `core::fmt::Display` (lowercase message, no trailing period), `core::error::Error` and `SdrkError`. Heap-free crates keep their error variants allocation-free (`&'static str` and integers only). Upper crates may carry `String` paths (e.g. `nodes.ddc.params.frequency_hz`). |
| R072 | Wrapping: an upper crate's error has a variant like `Core(sdrk_core::Error)` with `From` impls; `kind()` forwards to the inner error. `source()` returns the wrapped error. |
| R073 | **No panics in library code for any input that can reach a public API.** Every library crate root contains `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::todo, clippy::unimplemented, clippy::indexing_slicing)]`. Tests may opt out with `#[cfg_attr(test, allow(...))]` on the test module only. Validate lengths and parameters once at the public entry point; inner loops then iterate with `zip`, `chunks_exact`, `iter_mut` instead of indexing. Where indexing is unavoidable, use `.get()` and return `Error::Internal` if it ever fails. |
| R074 | Integer arithmetic that may overflow is written explicitly as `wrapping_*`, `saturating_*` or `checked_*`. The test profile keeps `overflow-checks = true`. |

## 17. Determinism and global state

| # | Rule |
| --- | --- |
| R075 | No global mutable state: no `static mut`, no `static` with interior mutability (`Cell`, `RefCell`, `Mutex`, atomics, `OnceCell`, `LazyLock`), no `lazy_static`. Lookup tables are `const`/`static` immutable data, generated by `build.rs` where needed. One exception: the cache of the SIMD level detected at run time, `DETECTED` in `sdrk-kernels-simd/src/level.rs`, a `std::sync::OnceLock<Level>` written once with the value the detection gave, only with the feature `std` on x86-64 (where `dispatch_fn!` detects at run time), so that the dispatch on AVX2 needs no stack frame; nothing else is kept in it. `cargo xtask check` greps the source of library crates for these patterns and fails; it admits that one item, in that form and file, and no other. |
| R076 | Same backend + same input = bit-identical output, independent of how the input is split into blocks. Every stateful kernel and block gets a block-size-invariance test. |
| R077 | No reliance on CPU floating-point modes (flush-to-zero, rounding modes). Feedback states are flushed explicitly: `sdrk_core::num::flush_denormal(x)` returns 0.0 when `\|x\| < 1e-30`. |
| R078 | No hash-map iteration order in any output; use `BTreeMap` or ordered `Vec`s in upper layers. |
| R079 | Fused multiply-add is used only where the numeric contract allows it; the reference and the scalar never use FMA. |
| R080 | Little-endian only: `sdrk-io` contains `#[cfg(target_endian = "big")] compile_error!("sdrk supports little-endian targets only");`. |

## 18. Numeric conventions

The generic numeric contract of every kernel; a kernel's own contract adds to it or departs from it in `docs/kernels/<kernel>.md`.

| # | Rule |
| --- | --- |
| R081 | **Q15 format:** `Q15(i16)`, value = raw / 32768, range −1 … 1 − 2⁻¹⁵. |
| R082 | **Rounding:** round half up: add ½ LSB, then arithmetic right shift (`(x + (1 << (s - 1))) >> s` on a signed integer). |
| R083 | **Overflow:** always saturate to `[-32768, 32767]`, never wrap. |
| R084 | **Multiply:** `sat16((a as i32 * b as i32 + (1 << 14)) >> 15)`; therefore `-1 × -1 = 32767`. |
| R085 | **Accumulation:** reference and scalar accumulate Q30 products in `i64`, round and saturate once at the end; accelerated variants may use narrower accumulators if their headroom is documented. |
| R086 | **f32 → Q15:** computed in **f64**: `v = (x as f64) * 32768.0`; NaN → 0; otherwise `floor(v + 0.5)` clamped to `[-32768, 32767]` (so +1.0 → 32767, ±∞ → ±limit). Doing this in f32 would round twice and differ from the Python model. |
| R087 | **Q15 → f32:** `raw as f32 / 32768.0` (exact). |
| R088 | **Complex Q15:** `CQ15 { re: Q15, im: Q15 }`, `#[repr(C)]`, I before Q — byte-identical to interleaved little-endian `cs16`. |
| R089 | **Denormals:** flush feedback state to 0.0 below 1e-30 (R077). |
| R090 | **Kernel classes:** *bit-exact* kernels: scalar output equals the reference output bit for bit (Q15 and f32); for `f32` values a NaN output is NaN where the reference gives NaN, its sign and payload are not part of the contract. *tolerance* kernels: output must reach the minimum SNR stated in the kernel's contract (`docs/kernels/<kernel>.md`, or the generic contract) against the f64 reference. In the SIMD backend a kernel is either bit-exact with the scalar, in every build, or a tolerance kernel: it reaches the floor of its contract against the f64 reference but not the bits of the scalar, and different levels give different bits within that floor. In the relaxed WASM build (feature `relaxed-simd`) the bits of the tolerance kernels that use relaxed multiply-add depend on the host CPU; R076 holds per level. Which kernel is which is in its file. |
| R111 | **The loops fix their arithmetic.** A kernel whose output depends on a discrete decision or a feedback loop (`squelch`, `stereo_pll`, `preemph_limit`, `preemph_limit_stereo`, `noise_blank`, `auto_notch`, `symbol_sync`, `costas`, `equalize`) fixes its arithmetic in its specification; the reference follows it exactly and the golden cases come from an exact float32 model. |
| R112 | **Fused kernels** (`ddc`, `duc`, `fm_demod`) are bit-exact to the chain of the single kernels of the same implementation. |

## 19. Test vectors and golden samples

| # | Rule |
| --- | --- |
| R091 | Golden samples live in `tests/golden/vectors/<kernel>/<case>.json` plus binary arrays `<case>.<array>.bin`. They are produced **only** by `tests/golden/generate.py` (Python 3.12, NumPy and SciPy with versions pinned exactly in `tests/golden/requirements.txt`). Never edit them by hand; never generate them with code from this repository. |
| R092 | Every case is deterministic: fixed seed via `numpy.random.default_rng(seed)`, fixed sizes, parameters stored in the JSON. Regenerating must produce byte-identical files (`python tests/golden/generate.py --check`). |
| R093 | Expected values are computed in float64 (`cf64`/`f64`). For bit-exact Q15 cases the generator computes the expected result with the integer model in `tests/golden/sdrk_golden/q15.py`, which implements R081 to R090 in NumPy `int64`. |
| R094 | Rust tests load cases with `sdrk_testkit::golden::load("<kernel>", "<case>")` (feature `std`). Tolerances live in the case JSON, not in Rust code. |
| R095 | Signal metric used everywhere: `SNR_dB = 10·log10( Σ\|ref\|² / Σ\|ref − out\|² )` over samples `skip..len` (`skip` stored per case; `+∞` when the error is zero). Bit-exact comparisons use `==` on raw bits. Tolerance classes: `bit_exact`, `tolerance` (minimum SNR), `max_abs_err` (largest absolute error, optionally only where the reference is above a level). |
| R096 | Each case (JSON + all its `.bin` arrays) stays at or below 512 KiB; all vectors together at or below 32 MiB. Prefer N ≤ 4096 samples; use longer inputs only when the kernel needs them (long filters, decimation). |
| R097 | Tests that use `sdrk-testkit` live in integration tests (`<crate>/tests/*.rs`) or in `tests/suite/tests/`, never in `#[cfg(test)]` unit modules of a crate the testkit itself depends on (a dev-dependency cycle would compile two copies of that crate and produce confusing trait errors). |

## 20. Definition of done

Every round is done when:

| # | Rule |
| --- | --- |
| R098 | All commands of R048 and of the round's acceptance pass locally. |
| R099 | Every new public item is documented with an example; the docs the issue names are updated. |
| R100 | New kernels have: a reference, a scalar, a facade delegation, golden cases, a block-size-invariance test (if stateful), extreme-input tests (silence, full scale, NaN/∞ for f32 inputs) and an entry in the suite (`sdrk-suite`). |
| R101 | `CHANGELOG.md` has an entry under "Unreleased" for every user-visible change. |
| R102 | Every judgement call of the round is recorded (R043). |

## 21. Documents and identifiers

| # | Rule |
| --- | --- |
| R103 | **Each fact once.** What holds project-wide stands in one generic place and is not explained again; a kernel, block or crate file holds only what is specific to it. |
| R104 | **The valid state, not the history.** The documents state what holds now; Git keeps the history. No document holds records of rounds, measurements of their day or superseded decisions. |
| R105 | **Two kinds of decision.** A project-wide decision is a rule `R###` of this file; a decision for one kernel or block is `K-<kernel>-<n>` in `docs/kernels/<kernel>.md` or `B-<block>-<n>` in `docs/blocks/<block>.md`, numbered per file from 1. A kernel or block file has at most the sections Contract, Decisions and Forms tried; it holds no links to code, opponents, accuracy floors, limits, statuses, issues or history, and measured figures only in Forms tried (R109). Forms tried names each rejected form and why it was rejected, so that nobody tries it again. Every kernel file has this section; where no rejected form is known it says "None recorded." |
| R106 | **Identifiers are fixed.** An `R###`, `K-…` or `B-…` keeps its meaning, and a deleted one is never given again. Every `R###`, `K-…` and `B-…` named anywhere resolves to its definition. |
| R107 | **Open work is a GitHub issue.** Every issue states the problem and, if known, the solution. No document lists issues. Only a waiver names an issue (a waiver of `benches/limits.json`, an open entry of `benches/vectorize.json`), and always an open one. |
| R108 | **Code names only `R###`, `K-…` and `B-…`** (Rust sources and comments, tools, CI files, manifests, scripts), and an issue only in a waiver (R107). |
| R109 | **Measurements are data.** Results live in the JSON records and the page generated from them; no Markdown holds measured figures, with one exception: Forms tried of a kernel or block file gives the figures that show why a form was rejected, with their level, their core models and, where known, their CI run. |
| R123 | **A fact shared by a family stands once, in the family's file.** An engine that several kernels or blocks share (for example the FIR engine of `fir`, `fir_decimate`, `fir_interpolate` and `resample`) stands in the file of the family; the file of each member holds only what is specific to it. |
| R124 | **Small files, no monoliths.** Specific content goes into the file of its kernel, block or crate. A file under `docs/kernels/` or `docs/blocks/` is named after a kernel or block kind and exists only where specific content exists; `docs/README.md` names every other file under `docs/`; every crate has a `README.md` that is its rustdoc front page and its crates.io page. |
| R125 | **The documents stay clean by review, not by tests.** No machine check reads the documents for old identifiers and no test is written for documentation; the link, index and `AGENTS.md` map checks stay as they are. Domain names that look like our identifiers stay as they are (the radio protocol `M17`, the bit names of ADS-B Mode A/C, the names of the test digipeaters, the name of the sync byte). Released records (`docs/releases/`, the released sections of `CHANGELOG.md`) stay as released. |

## 22. Names of block kinds

A *kind* is the name that a flow file uses for a block (`"kind": "fm_demod"`) and that the description, the schema and the WebAssembly bindings show to users. `cargo xtask check names` checks R113 and R121.

| # | Rule |
| --- | --- |
| R113 | **Form:** lowercase ASCII words joined by `_`, matching `^[a-z][a-z0-9]*(_[a-z0-9]+)*$`, at most 32 characters (the node-name pattern of the pipeline is wider; kinds are stricter). |
| R114 | **Operations are verbs or established operation nouns** and say what happens to the signal: `convert`, `scale`, `resample`, `halfband_decimate`, `decimate`, `interpolate`, `rotate`, `delay`, `add`, `mul`. |
| R115 | **Modulation pairs are `<method>_demod` and `<method>_mod`:** `fm_demod`/`fm_mod`, `am_demod`/`am_mod`, `ssb_demod`/`ssb_mod`, `fm_stereo_demod`/`fm_stereo_mod`. A receiver-only or transmitter-only block still carries its direction, so that the pair can be added later without a rename. |
| R116 | **Line coding and framing are `<protocol>_decode` and `<protocol>_encode`:** blocks that turn symbols or bits into packets and back (`rds_decode`/`rds_encode`). `_demod`/`_mod` work on samples on both sides, `_decode`/`_encode` have bits or packets on one side. |
| R117 | **Filters name their construction** and take the response as a parameter: `fir`, `biquad`. A filter with one fixed purpose names the purpose: `dc_block`, `deemphasis`. |
| R118 | **Established abbreviations stay:** `ddc`, `duc`, `agc`, `nco`, `pll` (inside a name such as `stereo_pll`) and `iq` (in-phase and quadrature, the complex baseband signal; `real_to_iq`). The `summary` of the description writes them out once ("Digital down converter (ddc): ..."). |
| R119 | **No two kinds that differ only by a prefix or suffix when they do different things.** A name that hides the rate change, the direction or the domain change of a block is wrong. |
| R120 | **Kernels keep their own names.** Kernel names name the mathematical operation and are part of the golden vectors, benches and limits; they are not renamed with the blocks. A block that wraps exactly one kernel and adds nothing a user sees takes the kernel's name when that name fits R113 to R119 (`halfband_decimate`, `biquad`, `preemph_limit`); otherwise it takes its own name (`real_to_iq` wraps the kernel `real_to_complex`). |
| R121 | **Rust names follow the kind:** the module and file are `blocks/<kind>.rs`; the block type is `<Kind>Block` with `<Kind>` the kind in UpperCamelCase (`fm_stereo_demod` -> `FmStereoDemodBlock`, `real_to_iq` -> `RealToIqBlock`, `dc_block` -> `DcBlockBlock`); the variant for real samples is `<Kind>RealBlock`, and a kind that has only a real variant defines only `<Kind>RealBlock` (`deemphasis` -> `DeemphasisRealBlock`); any other variant of a kind, with other ports or another mode, is `<Kind><Variant>Block` with `<Variant>` one word naming the difference (`DifferentialDemodLanesBlock` for lanes, `SnrEstimateBlindBlock` for the blind mode), and the pipeline picks it from the parameters of the one kind; a configuration struct is `<Kind>Config`; constants of the block start with the kind in upper case (`FM_STEREO_DEMOD_CHUNK`); the pipeline kind type in `sdrk-pipeline` is `<Kind>Kind`. Abbreviations are one word in UpperCamelCase (`Iq`, `Ddc`, `Nco`). |
| R122 | **Building blocks of a composite block** (for example `stereo_pll`) follow the same rules; they are ordinary kinds. |

## 23. Protocol code

| # | Rule |
| --- | --- |
| R126 | **Protocol code is written clean-room.** The code of a protocol (the `sdrk-proto` modules of a standard, the blocks and kinds that implement it, their golden models and test sources) is written from the standards and public specifications alone, each fact named by its clause. Open implementations of the protocol under the GPL are not read for it; their output may be compared as a black box (the same recording or signal decoded by both, the decoded fields compared). GPL code enters the repository only as a pinned opponent of the measurement in `benches/refs` (R006), never in a library crate, a target, the suite or an example. An opponent taken from a protocol decoder (for example the Viterbi or Reed–Solomon decoder of a receiver) is an opponent like any other. |
| R128 | **Generic code carries no protocol names.** Generic kernels, blocks and helpers name their presets and the choices of their parameters by their mathematics or by the name established in their field, never by a protocol that happens to use them: a convolutional code by its constraint length, rate and generators (`k7_r2`, `ConvCode::new(7, &[0o171, 0o133])`), a CRC by the name of the RevEng catalogue (`CRC16_GENIBUS`) or else by its width and polynomial (`CRC24_FFF409`), a puncturing pattern, an interleaver or a scrambler by its pattern, depth and polynomial. A protocol chooses its preset in its own code, and only there do protocol names stand: in `sdrk_proto::<standard>`, in its `<protocol>_decode` and `<protocol>_encode` blocks and in the composites of a standard. |
| R129 | **A payload above `MAX_PACKET_BYTES` travels as fragments.** Its packets carry the same `index`, every one but the last flagged `PacketFlags::CONTINUED` (bit 4), in order and back to back on the stream; `MAX_PACKET_BYTES` stays 256. A producer cuts a payload with `sdrk_proto::packet::fragments` (or its own encoding that keeps the rule, as `pulses`), a consumer joins it with `sdrk_proto::packet::Assembler`: a packet with another index (or header) while a payload is open means a lost fragment, and the payload is dropped and counted. The packets carry no sequence number, so a lost first or middle fragment shows only in the length: a consumer of payloads of a fixed length gives the `Assembler` that length (`set_expected_len`), and a joined payload of another length is dropped and counted; without it such a payload is delivered short. A block that takes payloads joins their fragments into one unit (for example `additive_descramble` restarts per payload, not per packet). `CONTINUED` is bit 4, in the bits 0 to 15 that SDRk defines alike on every stream, so every reader of packets interprets it; the bits 16 to 31 stay with the protocols. |
