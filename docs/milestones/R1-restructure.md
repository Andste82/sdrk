# R1 — the restructure of the crates

> Plan: [RESTRUCTURE-plan.md](RESTRUCTURE-plan.md) · Decisions D4050 to D4069 and D4100 to D4129 · Items IR1-n

> **Status: done, pending the merge of step 11 (2026-12-21).** Steps 1 to 10 are merged (pull requests #307, #308, #311 to #319, #322 and #323; the measurement fix #310 and `CONTRIBUTING.md` #321 beside them); step 11, the independent review of the whole round, [below](#step-11-the-review-2026-12-21), fixes its findings in its own pull request, which the maintainer merges. Specified, decided, go given on 2026-12-19: the maintainer's order of 2026-12-18: go for the restructure plan as a whole; first this specification, then the maintainer's go before any implementation (rule 36 of [rules.md](../rules.md)). The answers to the five open questions of the plan, verbatim "1 ja, 2 sdrk-core, 3 testkit, 4 benches behalten, 5 sdrk" (in English "1 yes, 2 sdrk-core, 3 testkit, 4 keep benches, 5 sdrk"), are recorded in D4050. The maintainer's answers to the questions of this specification (2026-12-18 and 2026-12-19, verbatim "2: lösung a!", "3 wie SIMD-Kernels! merke", "4b, die FFT der gewählten Stufe auch für H", "erst Schritt 9 abwarten, Blöcke später", "ja, Schritt 9 raus aus R1, eigene Runde DAVOR" and "alles a, Entscheidungen in #301 einarbeiten und mergen") are recorded in D4051 to D4061 and in the items at the end; every item IR1-n is decided. The go for the implementation (D4051): after this specification is merged, starting with steps 1 to 3 (the baseline, the layer in the manifest, the facade features `fft-tables` and `nco-tables` removed). No code is changed and no crate is moved by this specification. Progress: step 1 done (the baseline, [below](#step-1-the-baseline-done-2026-12-19)); steps 4 and 5 (the flat folders, the renames) [below](#step-4-the-flat-folders-2026-12-19); step 6 (the split of the test kit) [below](#step-6-the-split-of-the-test-kit-2026-12-19); the nine comparison records it found off are an artefact of the harness, fixed without a change of any record (D4063); step 10 compares no Cortex-M4 counts (D4062). Step 7 (a) [below](#step-7-a-the-scalar-code-reaches-the-states-through-public-accessors-2026-12-20); step 7 (b) [below](#step-7-b-xcorr_fft-and-correlate-with-the-fft-of-the-chosen-level-2026-12-20), with open item IR1-10 (accepted for now, fixed in step 7 (d)); step 7 (c) [below](#step-7-c-the-crate-sdrk-kernels-scalar-2026-12-20); step 7 (d) [below](#step-7-d-the-simd-crate-on-the-scalar-crate-the-inline-audit-and-the-measurement-2026-12-20), merged after the maintainer's decision on IR1-10 (D4100: the 11 values of ours more than 1 % above step 1 accepted, IR1-10 closed); step 8 (the SIMD crate by architecture) [below](#step-8-the-simd-crate-by-architecture-2026-12-20); step 9 (the facade `sdrk`) [below](#step-9-the-facade-sdrk-2026-12-20); step 10 (the final measurement) [below](#step-10-the-final-measurement-2026-12-21): no value of ours more than 1 % above step 1 but the 11 of D4100, no verdict worse (D4103); step 2 (the layer in the manifest) [below](#step-2-the-layer-in-the-manifest-2026-12-19); step 11 (the review) [below](#step-11-the-review-2026-12-21).

## Goal

The code of SDRk gets the structure of the plan: one folder per crate under a flat `crates/`, names grouped by prefix (`sdrk-io-*`, `sdrk-kernels-*`), the layer of a crate in its manifest instead of its path, the scalar code as a crate of its own, the test kit split into the published tools, the virtual devices and the internal suite, and a facade `sdrk` that users add as their one dependency.

The round is a pure restructure: it changes where code lives and how the crates see each other, and no result. Every kernel stays bit-exact, every test passes unchanged, and no measured entry becomes slower. One behaviour change is part of the round, because the layering needs it: `xcorr_fft` and the block `correlate` compute the reference spectrum `H` with the FFT of the chosen level instead of the scalar FFT (IR1-3, D4054; its own sub-step 7 (b)).

The fused chains `ddc`, `duc` and `fm_demod` are not part of the round: their SIMD benchmark entries were added by round O18 before it (D4070, D4071), and the form with one dispatch per call was measured there, a trade, and not taken (D4073; IO18-2 parked by D4060). Dispatch once per block call is a later round (IR1-4).

## Scope

In scope:

1. The target tree below: the folders, the crate names, the layer of every crate in `[package.metadata.sdrk]`, `cargo xtask check layers` on that metadata.
2. The renames, as hard breaks without aliases (rule 35): `sdrk-device` → `sdrk-io`, `sdrk-io` → `sdrk-io-files`, `sdrk-rtlsdr` → `sdrk-io-rtlsdr`, `sdrk-hackrf` → `sdrk-io-hackrf`, `sdrk-backend-simd` → `sdrk-kernels-simd`, `sdrk` → `sdrk-kernels`, `sdrk-wasm` → `sdrk-js` (npm package `sdrk`).
3. The split of `sdrk-testkit` into `sdrk-testkit` (published), `sdrk-io-virtual` (published) and `sdrk-suite` (internal, `tests/suite`). The channel impairments stay in `sdrk-testkit` (answer 3).
4. The scalar code out of `sdrk-core` into `sdrk-kernels-scalar`, with a deliberate access interface of the states and a home for the shared helpers of round O8.
5. The SIMD crate in folders by architecture (`generic/`, `x86/`, `aarch64/`, `wasm32/`).
6. The removal of the facade features `fft-tables` and `nco-tables` (the maintainer's order of 2026-12-17; D4000 gets its amended note).
7. The new facade `sdrk` with its features.
8. Every path and name in CI, `xtask`, the benchmark harness, `benches/refs/build.sh`, the results files, the cycles page and the current documents, updated with the step that moves it.
9. A full CI measurement at the start and at the end; every loss fixed.

Out of scope:

- The call architecture (the step "dispatch once" of the first draft of this specification, removed by D4059): the fused chains were measured and judged by round O18 before this round; the chains stay as they are (D4073, D4060); dispatch once per block call is a later round (IR1-4). The run-time dispatch of the single kernels is unchanged by the round: a call across target features cannot be inlined without an `unsafe` token, which stays excluded (IMEM-2).

- The restructure of the documents (section "After the code: the documents" of the plan, `AGENTS.md` with the project map included). It comes after this round. This round only leaves ready what that work needs ([What the documents' restructure needs](#what-the-documents-restructure-needs)).
- `benches/` keeps its name and its inner layout (answer 4): `benches/kernels`, `benches/vecprobe`, `benches/cref-sys`, `benches/volk-sys`, `benches/refs`, `benches/results`, `limits.json`, `vectorize.json` and the Python scripts stay where they are.
- No kernel, contract, test, limit, cap, reference or record is changed in substance, apart from the spectrum `H` of `xcorr_fft` and `correlate` (IR1-3). No test is re-pointed to another implementation (rule 25): a test that checks `Scalar` keeps checking `Scalar`, a test that checks the facade keeps checking the code the facade runs.
- No new kernel, block or feature beyond the facade features of the plan.

## Method

[rules.md](../rules.md) applies, restated for the round:

- Hard breaks only (rule 35): no re-export under an old name, no alias crate, no deprecated path, no compatibility shim, no `pub use old as new`.
- Bit-exact: every kernel gives the same bits as before at every level (the one exception is `H` of `xcorr_fft` and `correlate`, IR1-3, with its own sub-step and its golden accuracy re-checked); the golden cases, the reference tests and the suite pass unchanged. The scalar code stays one portable form per kernel (rule 26); no SIMD path switches to the scalar (rule 29).
- Speed in cycles per sample from CI only (rule 5): `nightly.yml` with `measure_only` (`-f kernels=all -f levels=all`), the partitions merged with `cargo xtask results merge`. "No entry slower beyond noise" means: no value of ours more than 1 % above its baseline on any model of any level (the threshold of rule 12b), and no verdict worse; every value above that is fixed in the round (the likely cause is a function that stopped being inlined across the new crate boundary). Values within 1 % are listed in the result. Local `llvm-mca` runs are probes only.
- Locally only the changed crates, native and the scalar build (`--cfg sdrk_scalar_only`), `--profile emulated`; the full gate once before each push; QEMU, SDE, the emulated targets and the other platforms run in CI.
- New code comments, manifests and messages name no decision number and no milestone (principle 4 of the documents' restructure); existing ones are moved as they are.
- Repository-wide replaces run over tracked files only (`git ls-files`), never over ignored folders. The history (`docs/decisions-log.md`, `decisions-obsolete.md`, `decisions-history.md`, the milestone files of finished rounds, `docs/PLAN.md`, the released sections of `CHANGELOG.md`) is not rewritten; it keeps the old names and paths, and the documents' restructure harvests and removes it.
- Each step is a pull request of its own from a branch cut from `origin/main`, with an independent review (rule 37) and a rebase merge by the maintainer (rule 38). Nothing is deleted outside what this specification names (rule 39); the folders that become empty by a move (`crates/core`, `crates/backends`, `crates/facade`, …, `bindings/`) go with the move that empties them.

## The target tree

```
sdrk/
├─ crates/                        the library (one folder per crate, folder name = crate name)
│  ├─ sdrk/                       facade for users: re-exports only, by feature
│  ├─ sdrk-io/                    the I/O interface: formats, time, RxStream / TxStream, control
│  ├─ sdrk-io-files/              raw / SigMF / WAV / packet files as a device
│  ├─ sdrk-io-rtlsdr/             driver for RTL-SDR
│  ├─ sdrk-io-hackrf/             driver for HackRF
│  ├─ sdrk-io-virtual/            virtual receiver and transmitter, the Loopback channel
│  ├─ sdrk-core/                  types, kernel traits, states, shared math, reference
│  ├─ sdrk-kernels-scalar/        the scalar code (portable, microcontrollers included)
│  ├─ sdrk-kernels-simd/          the SIMD paths
│  │  └─ src/ generic/ x86/ aarch64/ wasm32/
│  ├─ sdrk-kernels/               the choice of path per kernel (type Sdrk)
│  ├─ sdrk-proto/                 packets, CRCs, framing
│  ├─ sdrk-blocks/                filter design, blocks
│  ├─ sdrk-pipeline/              JSON graphs, runner (fuzz/ inside, outside the workspace)
│  ├─ sdrk-testkit/               generators, meters, channel impairments, conformance checks
│  └─ sdrk-js/                    JavaScript bindings (npm package "sdrk")
├─ tools/
│  ├─ xtask/                      checks, measure, vectorize, release
│  └─ crosscheck_rtl433.py        (unchanged)
├─ benches/                       unchanged: a workspace of its own
├─ targets/                       the on-target suites (paused), now on sdrk-suite
├─ examples/                      fm-receiver, fm-transmitter, flows, common
├─ tests/
│  ├─ suite/                      sdrk-suite (internal): the milestone cases, end-to-end chains,
│  │                              golden and baseline loaders, the suite runner
│  ├─ system/                     sdrk-system-tests (unchanged)
│  ├─ golden/                     reference vectors and their generator (unchanged)
│  └─ baseline/                   the baselines of M44.1 (unchanged)
├─ assets/  schema/  docs/        unchanged
```

### The layers in the manifest

Every crate of the workspace, and every crate outside it (the workspace of `benches/`, each `targets/*`, the fuzz crate `crates/sdrk-pipeline/fuzz`), carries

```toml
[package.metadata.sdrk]
layer = "<layer>"
```

`cargo xtask check layers` reads it with `cargo_metadata`: the root workspace as today, and with `--no-deps` (offline) the manifests outside it, `benches/Cargo.toml` (all its members), every `targets/*/Cargo.toml` and `crates/sdrk-pipeline/fuzz/Cargo.toml`. A crate without the key, or with a value outside the table, fails the check. For the crates outside the root workspace the check requires the key with the value `app` only; their edges are free (layer `app`). The folder no longer decides anything. The table replaces the ranks of `tools/xtask/src/layers.rs` by an explicit list of the layers each layer may use (a normal dependency; dev-dependencies are free as today):

| Layer | Crates | May depend on | `no_std`, heap-free | Published |
| --- | --- | --- | --- | --- |
| `io` | `sdrk-io` | — | yes | yes |
| `core` | `sdrk-core` | `io` | yes | yes |
| `kernels-scalar` | `sdrk-kernels-scalar` | `core`, `io` | yes | yes |
| `kernels-simd` | `sdrk-kernels-simd` | `kernels-scalar`, `core`, `io` | yes | yes |
| `kernels` | `sdrk-kernels` | `kernels-simd`, `kernels-scalar`, `core`, `io` | yes | yes |
| `proto` | `sdrk-proto` | `io` | yes | yes |
| `blocks` | `sdrk-blocks` | `kernels`, `core`, `io`, `proto` | yes | yes |
| `io-impl` | `sdrk-io-files`, `sdrk-io-rtlsdr`, `sdrk-io-hackrf` | `io` | no (`std`; the drivers USB) | yes |
| `pipeline` | `sdrk-pipeline` | `blocks`, `kernels`, `core`, `io`, `proto`, `io-impl` (`sdrk-io-files` only) | no | yes |
| `testkit` | `sdrk-testkit` | `core`, `io`, `proto` | `no_std` by default, feature `std` | yes |
| `io-virtual` | `sdrk-io-virtual` | `testkit`, `core`, `io` | `no_std` by default (the `Loopback` with `std`) | yes |
| `facade` | `sdrk` | every library layer of this table but `suite` | yes by default; the features pull in what they name | yes |
| `suite` | `sdrk-suite` | every library layer but `pipeline` and `io-impl` | `no_std` by default (the on-target runs) | no |
| `app` | `sdrk-js`, `examples/*`, `sdrk-system-tests`, `xtask`, `benches/*`, `targets/*`, the fuzz crate of `sdrk-pipeline` | anything | no | no (`sdrk-js` on npm only) |

Three rules of today stay, now stated on layers instead of folders:
- `kernels-scalar` is the base below the SIMD paths, not a sibling backend: `kernels-simd` uses it for the remainder loops and the levels without SIMD; only `kernels` knows `kernels-simd` (R2: backends never depend on each other; only the choice of path knows them). No crate outside `kernels`, `facade`, `suite` and `app` depends on `kernels-simd`; `blocks` and `pipeline` reach every kernel through `sdrk-kernels`.
- `proto` is used by nothing below `blocks`, and itself uses `sdrk-io` only.
- `io-impl` crates use `sdrk-io` only: a driver never pulls in the kernels or another driver.

`heap`, `global-state`, `bare-metal` and the `std` policy (`scan_core_std`) take the layer from the same metadata. The `std` policy of the core layer applies to `sdrk-core` and `sdrk-kernels-scalar` alike: `forbid(unsafe_code)` in both, and `std` only for `sqrt_f32` / `sqrt_f64` of `sdrk_core::num` (rule 26; the wording of rule 26 changes from "`sdrk-core`" to "`sdrk-core` and `sdrk-kernels-scalar`", a rule change recorded as D4061 and made in step 7 (c), which creates `sdrk-kernels-scalar`).

## Today → new

### The crates

| Today (folder, package) | New (folder, package) | Layer | Notes |
| --- | --- | --- | --- |
| `crates/core/sdrk-device`, `sdrk-device` | `crates/sdrk-io`, `sdrk-io` | `io` | rename after the old `sdrk-io` became `sdrk-io-files` |
| `crates/core/sdrk-core`, `sdrk-core` | `crates/sdrk-core`, `sdrk-core` | `core` | without `src/scalar.rs` and `src/scalar/`; name kept (answer 2) |
| `crates/core/sdrk-core/src/scalar.rs`, `src/scalar/` | `crates/sdrk-kernels-scalar`, `sdrk-kernels-scalar` | `kernels-scalar` | new crate; type `Scalar` |
| `crates/backends/sdrk-backend-simd`, `sdrk-backend-simd` | `crates/sdrk-kernels-simd`, `sdrk-kernels-simd` | `kernels-simd` | type `Simd`; folders by architecture |
| `crates/facade/sdrk`, `sdrk` | `crates/sdrk-kernels`, `sdrk-kernels` | `kernels` | type `Sdrk`, `backend_for`, `SIMD_BACKEND`; without the features `fft-tables`, `nco-tables` |
| — | `crates/sdrk`, `sdrk` | `facade` | new; the name is free once the old `sdrk` is `sdrk-kernels` |
| `crates/proto/sdrk-proto`, `sdrk-proto` | `crates/sdrk-proto`, `sdrk-proto` | `proto` | |
| `crates/blocks/sdrk-blocks`, `sdrk-blocks` | `crates/sdrk-blocks`, `sdrk-blocks` | `blocks` | depends on `sdrk-kernels` instead of `sdrk` |
| `crates/pipeline/sdrk-pipeline`, `sdrk-pipeline` | `crates/sdrk-pipeline`, `sdrk-pipeline` | `pipeline` | `fuzz/` moves with it (still excluded) |
| `crates/io/sdrk-io`, `sdrk-io` | `crates/sdrk-io-files`, `sdrk-io-files` | `io-impl` | |
| `crates/drivers/sdrk-rtlsdr`, `sdrk-rtlsdr` | `crates/sdrk-io-rtlsdr`, `sdrk-io-rtlsdr` | `io-impl` | `deny.toml` note follows |
| `crates/drivers/sdrk-hackrf`, `sdrk-hackrf` | `crates/sdrk-io-hackrf`, `sdrk-io-hackrf` | `io-impl` | |
| `crates/testing/sdrk-testkit`, part A | `crates/sdrk-testkit`, `sdrk-testkit` | `testkit` | the split table below |
| `crates/testing/sdrk-testkit`, part A' | `crates/sdrk-io-virtual`, `sdrk-io-virtual` | `io-virtual` | |
| `crates/testing/sdrk-testkit`, part B | `tests/suite`, `sdrk-suite` | `suite` | `publish = false` |
| `bindings/wasm`, `sdrk-wasm` | `crates/sdrk-js`, `sdrk-js` | `app` | npm package `sdrk` (answer 5); `publish = false` on crates.io |
| `xtask`, `xtask` | `tools/xtask`, `xtask` | `app` | the aliases of `.cargo/config.toml` name the package and stay |
| `benches/*` | unchanged | `app` | answer 4 |
| `targets/*` | unchanged | `app` | depend on `sdrk-suite` instead of `sdrk-testkit` |
| `examples/*`, `tests/system` | unchanged | `app` | depend on the facade `sdrk` with features |

### The top-level folders

| Today | New |
| --- | --- |
| `crates/core/`, `crates/backends/`, `crates/facade/`, `crates/proto/`, `crates/blocks/`, `crates/pipeline/`, `crates/io/`, `crates/drivers/`, `crates/testing/` | gone; every crate directly under `crates/` |
| `bindings/` | gone (`bindings/wasm` → `crates/sdrk-js`) |
| `xtask/` | `tools/xtask/` |
| `tools/` | `tools/` (`crosscheck_rtl433.py` stays, `xtask/` joins) |
| `benches/`, `targets/`, `examples/`, `assets/`, `schema/`, `docs/` | unchanged |
| `tests/` | `tests/` with `suite/` added; `system/`, `golden/`, `baseline/` unchanged |
| `.github/`, `.cargo/`, `.devcontainer/` | unchanged folders; their paths updated |

### The split of `sdrk-testkit`

The rule of the split: part A is what users and driver authors need to test their own code; a module used only by our own cases goes to the suite. Two constraints decide the cases in between: part A must not depend on `sdrk-blocks` or the kernels (else the dependency cycles stay), and a crate below the suite (`sdrk-proto`, `sdrk-blocks`, and `sdrk-core`, `sdrk-io` anyway) must not need the suite for its tests. The table is the assignment the step implements; a change of it needs the maintainer (IR1-1).

| Module today | Goes to | Why |
| --- | --- | --- |
| `rng` (`Pcg32`), `gen`, `fm`, `nfm`, `ism`, `rds` (signal generators), `meters`, `metrics`, `ber`, `invariance` (`ChunkPlan`, the block-size-invariance harness), `arena`, `encode` (the encode oracle), `conformance` (`check_rx`, `check_tx`), `drift` (`TwoClockSim`), `design_helpers` | `sdrk-testkit` | test tools |
| `suite`: `Failure` and its conversions from `sdrk_core::Error` and `sdrk_io::Error` | `sdrk-testkit` (module `failure`) | `arena`, `conformance`, `encode` and `invariance` return it |
| `golden` (the reader of the golden vector files, feature `std`) | `sdrk-testkit` | it needs only `metrics`, `serde_json` and `std`, and the tests of `sdrk-proto` (5 files), `sdrk-blocks` (4), `sdrk-io-files` (1) and `sdrk-pipeline` (2) use it; `golden_dir()` takes `SDRK_GOLDEN_DIR` or walks up from the manifest directory of `sdrk-testkit` to `tests/golden` as today, `load_from` takes an explicit root |
| `channel`: `Impairment`, `Awgn`, `FrequencyOffset`, `ClockDrift`, `Multipath`, `ChannelChain` | `sdrk-testkit` (module `impair`) | answer 3: the impairments are test tools |
| `channel`: `Loopback`, `LoopbackParams`, `LoopbackTx`, `LoopbackRx`; `virtual_rx` (`VirtualRx`, `SignalSource`, `ToneSource`, `NoiseSource`, `SumSource`); `virtual_tx` (`VirtualTx`, `TxRecord`) | `sdrk-io-virtual` | devices of `sdrk-io` |
| `suite`: `Tier`, `TestCase`, `Summary`, `Reporter`, `WriteReporter`, `StdReporter`, `run_suite`, `all_cases`; `cases`, `cases/*`, `e2e`, `e2e_am`, `e2e_nfm`, `e2e_real`, `e2e_ssb`, `e2e_stereo`, `baseline`, `storage`, and `tests/*` of the crate | `sdrk-suite` | our own suite and its runner; `baseline` names the SIMD level and needs the kernels, `storage` implements `sdrk_blocks::Storage` |

**`Failure` and the errors of the blocks.** Today `suite.rs` carries `impl From<sdrk_blocks::Error> for Failure`, which lets every case use `?` on a blocks result. With `Failure` in `sdrk-testkit`, that impl can live neither in `sdrk-suite` (both types foreign: the orphan rule) nor in `sdrk-blocks` (a layer violation), and a feature `blocks` of `sdrk-testkit` would bring the dependency back. The handling: `sdrk-suite` gets one private extension trait for `Result<T, sdrk_blocks::Error>` with a method `fail()` that builds the same `Failure` as the impl of today (message "block error", the error's text as the detail), and every `?` on a blocks result in the cases and the `e2e*` modules becomes `.fail()?`; the compiler names every site. No failure text changes. The conversions from `sdrk_core::Error` and `sdrk_io::Error` stay as `From` impls in `sdrk-testkit` (lower layers). A separate error type of the suite was rejected: it would touch the 461 `Failure::new` sites of the cases.

**`VecStorage` outside the suite.** `sdrk_testkit::VecStorage` is used by 56 test files of `sdrk-blocks` and 9 of `sdrk-pipeline`; it implements `sdrk_blocks::Storage` and so cannot stay in a test kit without the blocks, and the tests of `sdrk-blocks` cannot take `sdrk-suite` (which depends on `sdrk-blocks`) without keeping the cycle. The handling: the tests of `sdrk-blocks` get the same `VecStorage` (the same code) in their support module `tests/common/`; the tests of `sdrk-pipeline` use `sdrk_pipeline::VecStorage`, the crate's own public storage with the same zero-filled boxed slices (it returns an error where the old one aborted on a failed allocation, which no test reaches); `sdrk-suite` keeps `storage` for its own cases. The storage is the harness of these tests, not their subject, so no test is re-pointed (rule 25). The alternative, `sdrk-blocks` taking `sdrk-suite` as a dev-dependency, keeps a dev-dependency cycle (IR1-8).

**The dependencies after the split.** `VirtualRx` uses `encode`, `gen`, `ChunkPlan` and `Pcg32`, and the `Loopback` uses `encode` and `Pcg32`, so `sdrk-io-virtual` sits above `sdrk-testkit` (layer table). `sdrk-testkit` uses `sdrk-core`, `sdrk-io` and `sdrk-proto` (`ber`) only; `sdrk-suite` uses `sdrk-testkit`, `sdrk-io-virtual`, `sdrk-kernels` (and the SIMD crate for the level name of `baseline`), `sdrk-blocks`, `sdrk-core`, `sdrk-io` and `sdrk-proto`, and never `sdrk-pipeline` or `sdrk-io-files`, so their tests may use it. The dev-dependencies of the other crates after step 6:

| Crate | Dev-dependencies on the split crates | What its tests use |
| --- | --- | --- |
| `sdrk-proto` | `sdrk-testkit` | `golden`, `rng`, `rds`, `Pcg32` |
| `sdrk-blocks` | `sdrk-testkit` | `golden`, `Pcg32`, `meters`, the impairments, …; `VecStorage` from `tests/common/` |
| `sdrk-io-files` | `sdrk-testkit` | `golden`, `conformance`, `Pcg32` |
| `sdrk-io-rtlsdr`, `sdrk-io-hackrf` | `sdrk-testkit` | `conformance` |
| `sdrk-pipeline` | `sdrk-testkit`, `sdrk-suite` | `ChunkPlan`, `Pcg32` (unit tests), the impairments, `golden`; `baseline` and `e2e*` from the suite |
| `sdrk-js` | `sdrk-testkit`, `sdrk-suite` | `e2e` from the suite |
| `examples/*` | `sdrk-testkit` | `fm`, `meters`, `Pcg32`, … |
| `sdrk-system-tests` | `sdrk-testkit`, `sdrk-io-virtual` (normal dependencies, as today) | the `Loopback`, `meters`, … |
| `targets/*` | — (normal dependency on `sdrk-suite`) | `all_cases`, `run_suite` |

This removes the dev-dependency cycle of `sdrk-blocks` (`sdrk-blocks` → `sdrk-testkit` → `sdrk-blocks`). One stays: `sdrk-proto` → `sdrk-testkit` → `sdrk-proto` (`ber` uses `sdrk_proto::prbs`). It is a cycle of integration tests only, which Cargo builds against the one library of `sdrk-proto`, as today; a unit test inside `sdrk-proto` must not use `sdrk-testkit` (none does today). The doctests of `conformance` that build a `VirtualRx` or `VirtualTx` move to `sdrk-io-virtual` (as tests of its devices), since `sdrk-testkit` cannot use the crate above it.

## The scalar code out of `sdrk-core`

What the inventory of 2026-12-18 shows (on `main` `9f00739f`):

- `sdrk-core/src/scalar/` has 32 modules; four of them are `pub(crate)` for use elsewhere in the crate (`costas`, `dot`, `mix`, `modulate`).
- The public part of the core uses the scalar code: `kernels/equalize.rs` imports `scalar::costas::{integrate, not_finite, phase_step_f32}`, `scalar::dot::dot_complex_tree` and `scalar::mix::interp_f32_pair`; `kernels/xcorr.rs` calls `Scalar.fft` to build its spectra (which the block `correlate` uses).
- `sdrk-core` has 227 `pub(crate)` items, part of them the state access of the scalar (for example `EqualizeState::parts_mut()`).
- 193 lines of `sdrk-core/src` outside `scalar/` name `Scalar`, most of them rustdoc examples (183 in `//!` and `///` lines) and unit tests; 27 of the integration tests in `sdrk-core/tests` use `Scalar`.
- `sdrk-backend-simd` names `Scalar` on 89 lines in 19 files of `src/` (the remainder loops, the levels without SIMD) and on 247 lines in 37 files of `tests/` (the comparisons with the scalar): 336 lines in 56 files in total.
- Elsewhere: `benches/kernels` (25 files), `benches/vecprobe`, the testkit's cases (26 files) and tests (24 files), one test of `bindings/wasm`.
- `xtask vectorize` keys on the symbols and files of the scalar: `<sdrk_core::scalar::Scalar as …>`, `sdrk_core::kernels::filter::update_history` (`HOUSEKEEPING`), the files under `crates/core/sdrk-core/`, the crate `sdrk-core` built with the remarks; `benches/results/vectorize.json` holds those symbols and paths.

The work, in the order of step 7:

1. **Shared math to the core.** The helpers that both the public part and the scalar use (`integrate`, `not_finite`, `phase_step_f32`, `dot_complex_tree`, `interp_f32_pair`, `phase_step`, the `mix` lookups) and the helpers that round O8 exposed to the SIMD crate (`EqualizeParts` with `parts_mut`, `clip`, `rotate`, `advance`, `track`, the loop constants, `EqConstellation::mma_r2`, `derotate` and `octant_point` of `costas`) get one home each: the shared math of `sdrk-core` (a module `sdrk_core::math`, or the existing `num`) for pure functions, the access interface of the states (point 2) for what touches a state. Their code is unchanged; only their place and visibility change.
2. **The access interface of the states (IR1-2, D4053).** The scalar crate reaches the shared kernel states exactly as the SIMD crate does today: through public accessor methods on the state types of `sdrk-core` (`parts_mut()`, `inner_mut()` and their kind, returning the parts or a struct of mutable references), each documented "for kernel implementations in backend crates", as `EqualizeState::parts_mut()`, the `parts_mut()` of the states of `decim`, `halfband` and `biquad` are today. The states that the scalar code reaches today through `pub(crate)` items (for example the `parts_mut()` of `agc`, `squelch`, `stereo`, `noise_blank`, `auto_notch`, `preemph_limit` and `demod`) get the missing accessors in the same pattern. The fields stay private; the accessors are not `#[doc(hidden)]`. The list of states and their methods is recorded in the step.
3. **`xcorr` without `Scalar` (IR1-3, D4054).** `xcorr_fft` and the block `correlate` compute the reference spectrum `H` with the FFT of the chosen level, the same FFT that runs at run time, so one FFT serves the whole block: the constructor of the state (and `xcorr_spectrum`) takes the FFT as a parameter (a `&impl Fft<C32>`), the block `correlate` passes `Sdrk`, a backend's own tests pass that backend. This changes the bits of `H` (and so of the output) at the levels whose `C32` FFT is not bit-exact with the scalar's; it is the one behaviour change of the round and has its own sub-step (7 (b)). The tests that pinned "`H` is the scalar FFT on every backend" become "`H` is the FFT of this level": a redefinition of what is pinned, not a loosening (the check stays exact, against the FFT of the level, and the tolerance of the output against `Reference` stays at its contract floor); the step names every such test. The golden accuracy of `xcorr_fft` and `correlate` is measured again at every level and reported against the figures of D2602 (132.56 to 135.94 dB). D2602 gets an amended note when the step is implemented.
4. **The crate.** `sdrk-kernels-scalar` gets `scalar.rs` and `scalar/` as `lib.rs` and its modules, `forbid(unsafe_code)` (rule 26 then reads that `sdrk-core` and `sdrk-kernels-scalar` are `forbid(unsafe_code)`, with `std` only for the square root; `docs/rules.md` is changed in this step, not by this specification, D4061), `no_std`, the `sdrk_word32` and `INTEGER_PATH` switches, the feature `std` forwarding to `sdrk-core/std`. The rustdoc examples and the tests of `sdrk-core` that run `Scalar` move to `sdrk-kernels-scalar` (unit tests and integration tests) unchanged in content; `sdrk-core` never takes `sdrk-kernels-scalar` as a dev-dependency (a dev-dependency cycle builds two copies of `sdrk-core`, whose traits then do not match).
5. **The users.** `sdrk-kernels-simd` depends on `sdrk-kernels-scalar` (its `src/`, 19 files) and its tests take it as a dev-dependency where they compare with the scalar (37 files of `tests/`); `sdrk-kernels` re-exports `Scalar`; the bench harness, `vecprobe` and the suite depend on the crate they test. Production code that uses `Scalar` where the choice of path is meant moves to `sdrk-kernels` (point 3); tests that check the scalar keep checking it.
6. **The tools.** `xtask vectorize` keys on `sdrk_kernels_scalar` and the new paths (and keeps `sdrk_core` for the loops of the public part, for example `update_history`), builds `-p sdrk-kernels-scalar` with the remarks, and `benches/results/vectorize.json` is regenerated in CI.
7. **Inlining.** Every non-generic function of `sdrk-core` that the scalar or the SIMD crate calls in a hot loop and that was inlined before gets `#[inline]` (generic functions are instantiated in the caller anyway). The check: the list of calls out of the measured functions of every entry at `avx2` and `scalar-a72` (the disassembly of the bench binary) is the same before and after, apart from the crate names.

## Steps

Each step is a pull request of its own, small enough to build, test and review alone, and leaves `main` green. Every step updates in the same pull request the paths and names it changes in: the manifests and `Cargo.lock`, the root `Cargo.toml` (`members`, `exclude`, `[profile.dev.package.*]`), `.github/workflows/*.yml` (the `-p` flags, `--manifest-path`, the path filters of `ci.yml` and `tree.yml`), `tools/xtask` (paths, package names, the layer table and its tests), `benches/*/Cargo.toml`, `benches/refs/build.sh`, `benches/*.py` (the cycles page and its checks), `targets/*`, `deny.toml`, `.gitignore`, the tracked `.devcontainer/Dockerfile` (its comments), `tests/golden/sdrk_golden/*.py` (their comments), the relative paths in code ([The paths by depth](#the-paths-by-depth)), the `CHANGELOG.md` entry under "Unreleased", and the current documents (`README.md`, `AGENTS.md` only where it names a path, `CONTRIBUTING.md`, `docs/rules.md`, `docs/architecture.md`, `backends.md`, `performance.md`, `testing.md`, `wasm.md`, `io.md`, `device.md`, `embedded.md`, `kernels.md`, `blocks.md`, `pipeline.md`, `docs/milestones/README.md`, the milestone files not yet done, `targets/README.md`, `examples/README.md`, `tests/golden/README.md`).

Every step's acceptance includes: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace --all-features`, `cargo xtask check` (with `layers` on the metadata from step 2 on), `cargo xtask bare-metal`, `cargo xtask schema --check`, `cargo xtask vectorize --check`, the bench harness check, the wasm package and its tests, all green in CI on every platform of R1; the number and the names of the tests unchanged except where the step moves a test to another crate (the step lists the moves); no old name in code, manifests, CI or current documents (`git grep` of the old names over the tracked files outside the history files gives nothing).

| # | Step | Acceptance (in addition to the above) |
| --- | --- | --- |
| 1 | **Baseline.** One full CI measurement on `main` (`nightly.yml`, `measure_only`, `kernels=all`, `levels=all`), merged with `cargo xtask results merge`; with it `cargo xtask vectorize` and the Cortex-M4 counts of the nightly job. No code change. | the run ids and the merged records are named in this file; `cargo xtask results compare` against the committed records shows no value of ours more than 1 % off on any model (the bound of steps 7 (d) and 10); else the committed records are brought current first, as their own pull request |
| 2 | **The layer in the manifest.** `[package.metadata.sdrk] layer` in every crate at today's paths, with today's layer names mapped one to one (`device`, `core`, `backend`, `facade`, `proto`, `blocks`, `pipeline`, `io`, `driver`, `testing`, `app`); `check layers`, `heap`, `global-state`, `bare-metal` read the metadata; a missing or unknown key fails; negative tests (a crate without the key, a forbidden edge). `CONTRIBUTING.md` R2: "the `layer` of the manifest of a crate is its layer"; `docs/architecture.md` updated. | `check layers` gives the same verdict on every edge as the folder rule before (a test compares the two on today's tree, removed with step 4) |
| 3 | **The facade features `fft-tables` and `nco-tables` removed** from `sdrk` (still at `crates/facade/sdrk`). The backend keeps its own features of the same names, on by default through the target-specific dependency (D4000). The CI jobs that pass `--features sdrk/fft-tables,sdrk/nco-tables` (`tree.yml`) drop the flag; `docs/backends.md`, `testing.md`, `kernels.md`, `wasm.md`, `CHANGELOG.md`; D4000 gets the note **amended by D40xx**. | bit-exact by construction (the build of every target is the same: the features were on already); the wasm module sizes of `cargo xtask wasm-pkg` unchanged |
| 4 | **The flat folders**, without renames: every crate to `crates/<today's package name>/` (`crates/sdrk-device`, `crates/sdrk-core`, `crates/sdrk-backend-simd`, `crates/sdrk`, `crates/sdrk-proto`, `crates/sdrk-blocks`, `crates/sdrk-pipeline`, `crates/sdrk-io`, `crates/sdrk-rtlsdr`, `crates/sdrk-hackrf`, `crates/sdrk-testkit`), `bindings/wasm` to `crates/sdrk-wasm`, `xtask` to `tools/xtask`. Pure `git mv` plus paths. The layer values do not change here; each crate takes its final layer of the table above in the step that gives it its final role (steps 5, 6, 7 and 9), and the old layer names are gone after step 9. | the folder test of step 2 removed; every path of [The paths by depth](#the-paths-by-depth) updated, and a test of `xtask` that its repository root holds the root `Cargo.toml` with `[workspace]`; `.gitignore` names `crates/sdrk-pipeline/fuzz/{Cargo.lock,corpus,artifacts}` (checked: `git status` clean after a fuzz build); `vectorize.json` regenerated, its diff only in paths; no code change outside paths (`git diff -M` shows renames and path lines only) |
| 5 | **The renames**, one commit each, in this order (the order avoids a name held by two crates at once): (a) `sdrk-io` → `sdrk-io-files`; (b) `sdrk-device` → `sdrk-io`; (c) `sdrk-rtlsdr` → `sdrk-io-rtlsdr`, `sdrk-hackrf` → `sdrk-io-hackrf`; (d) `sdrk-backend-simd` → `sdrk-kernels-simd`; (e) `sdrk` → `sdrk-kernels`; (f) `sdrk-wasm` → `sdrk-js`, the npm package `sdrk` (`pkg-template/package.json`, `README.md`, `index.js`, the JS tests, `xtask wasm` and `xtask release`, `docs/wasm.md`). Folder and package together; the crate paths in code (`sdrk_device::` → `sdrk_io::` and so on) by a replace over tracked files; layers `io`, `io-impl`, `kernels-simd`, `kernels`. | bit-exact (no code change but names); every commit builds and passes on its own; the entry names of the records, limits and vectorize report unchanged (they name kernels, not crates); the symbols of the vectorize report differ only in crate names |
| 6 | **The split of the test kit**: `sdrk-testkit` (part A, layer `testkit`), `sdrk-io-virtual` (part A', layer `io-virtual`), `sdrk-suite` at `tests/suite` (part B, layer `suite`, `publish = false`); the assignment of [The split of `sdrk-testkit`](#the-split-of-sdrk-testkit): `Failure` in `sdrk_testkit::failure`, the runner in `sdrk-suite`, the extension trait for the blocks errors and `.fail()?` at every site, the impairments in `sdrk_testkit::impair`, `golden` in `sdrk-testkit`; the dev-dependencies of every other crate as in the table there (`VecStorage` in `sdrk-blocks/tests/common/`, the tests of `sdrk-pipeline` on `sdrk_pipeline::VecStorage`, `sdrk-pipeline` and `sdrk-js` with `sdrk-suite` as a dev-dependency); the doctests of `conformance` with a virtual device moved to `sdrk-io-virtual`; `targets/*` on `sdrk-suite`; the golden and baseline loaders find `tests/golden` and `tests/baseline` from the new manifest directory. | every test of the old crate runs in its new crate under the same name, and every test of the other crates keeps its name, the lists before and after attached to the pull request (the moved doctests listed); the text of every `Failure` unchanged (a unit test of the extension trait checks the message and the detail of a blocks error); the on-target case list of `xtask emu` unchanged; `sdrk-testkit` without a dependency on `sdrk-kernels`, `sdrk-blocks` or the SIMD crate; `sdrk-suite` without a dependency on `sdrk-pipeline` or `sdrk-io-files`; `cargo tree` shows no dev-dependency cycle but `sdrk-proto` ↔ `sdrk-testkit` |
| 7 | **The scalar crate** in sub-steps, one pull request each: (a) inside `sdrk-core`: the shared math, the public accessors of the states (IR1-2), the O8 helpers in their home; no crate boundary yet; (b) `xcorr_fft` and `correlate` with the FFT of the chosen level for `H` (IR1-3): the constructor of the state and `xcorr_spectrum` take the FFT, the block passes `Sdrk`, the tests that pinned `H` to the scalar FFT on every backend redefined to the FFT of the level (listed in the pull request as a redefinition, not a loosening), the golden accuracy of `xcorr_fft` and `correlate` measured again at every level, D2602 amended; (c) `sdrk-kernels-scalar` created, `scalar/` moved, the tests and examples that run `Scalar` moved, rule 26 of `docs/rules.md` reworded (`sdrk-core` and `sdrk-kernels-scalar` `forbid(unsafe_code)`, `std` only for the square root, D4061), `xtask vectorize` on the new crate; (d) `sdrk-kernels-simd` on `sdrk-kernels-scalar` (a normal dependency for the 19 files of `src/`, a dev-dependency use for the 37 test files that compare with `Scalar`), the users of `Scalar` (bench, `vecprobe`, suite, `sdrk-js` test) on their new dependency; the `#[inline]` audit. After (d) one full CI measurement. | (a) and (c): bit-exact, `vectorize --check` with the same verdict per loop and level, the report's diff only in names and paths; (b): bit-exact everywhere but the output of `xcorr_fft` and `correlate`, whose SNR against `Reference` stays at or above the contract floor of 100 dB on every golden case at every level, and its figures reported next to those of D2602; the `xcorr_fft` entries of the measurement not slower than step 1 beyond 1 % (the constructor is not measured); (d): the full measurement shows no entry of ours more than 1 % slower than step 1 on any model, the scalar entries at `scalar-a72` included, else fixed before the merge; the call lists of point 7 unchanged |
| 8 | **The SIMD crate by architecture**: the per-architecture modules of every kernel file into `src/x86/`, `src/aarch64/`, `src/wasm32/`, the shared `fearless_simd` code into `src/generic/`; `level.rs` describes the new places. One file per kernel per folder, the same file names as today. | bit-exact; the machine code of every measured function the same as after step 7 (d) at every level, apart from symbol names (same crate, same attributes); where any differs, a full CI measurement with the acceptance of step 10 |
| 9 | **The facade `sdrk`** (`crates/sdrk`, layer `facade`): re-exports only, by feature: `simd` (default) and `relaxed-simd` forwarded to `sdrk-kernels`, `std`, `blocks`, `pipeline`, `files`, `rtlsdr`, `hackrf`, `virtual`, `testkit`; the examples, `sdrk-system-tests` and `sdrk-js` depend on it; `CONTRIBUTING.md`: the publishing order (`sdrk-io`, `sdrk-core`, `sdrk-kernels-scalar`, `sdrk-kernels-simd`, `sdrk-kernels`, `sdrk-proto`, `sdrk-blocks`, `sdrk-io-files`, `sdrk-pipeline`, `sdrk-testkit`, `sdrk-io-virtual`, `sdrk-io-rtlsdr`, `sdrk-io-hackrf`, `sdrk`), the versioning (`sdrk-io` aims at 1.0 early), R3 (`no_std` up to and including `blocks`, plus `sdrk-testkit` and `sdrk-io-virtual` by default); `docs/architecture.md` with the new layer table. | `cargo xtask bare-metal` builds `sdrk` with its default features for `thumbv7em-none-eabihf`; every feature builds alone (`cargo hack`-style loop in `xtask` or CI) |
| 10 | **The final measurement**: one full CI measurement of the tree after step 9, compared with step 1 (`cargo xtask results compare`); every value of ours more than 1 % slower on any model fixed in this step; the records of `main` replaced by this run where they differ; `vectorize` and the wasm module sizes compared too; no Cortex-M4 counts (D4062: the job stays paused and step 1 has no Cortex-M4 baseline). | no entry slower than step 1 beyond 1 %, no verdict worse; the list of every value that moved by more than 1 % (either way) in the pull request |
| 11 | **Independent review** of the whole round (rule 37): gamed tests, re-pointed references, aliases or shims, loosened checks, the layer table against the plan. | the maintainer merges |

### The paths by depth

Step 4 changes the depth of every crate (`crates/<layer>/<name>` → `crates/<name>`, one level less) and of `xtask` (`xtask` → `tools/xtask`, one level more). Every path that counts levels or names a location breaks silently or at build time. The inventory on `main` `9f00739f`:

| Where | What | Change in step 4 |
| --- | --- | --- |
| `xtask/src/main.rs:11`, `own_code.rs`, `gap_report.rs`, `rules_doc.rs`, `cycle_gate.rs` (seven sites) | the repository root as the parent of `CARGO_MANIFEST_DIR` or `CARGO_MANIFEST_DIR/..` | two levels up; one root function of `xtask` that all of them call, with the test of step 4 |
| `xtask/tests/emu.rs`, `m19_counts.rs`, `m20_counts.rs`, `m22_counts.rs`, `m25_counts.rs`, `m33_counts.rs` | the same, in the tests | two levels up |
| `xtask/src/bench.rs` (`root.join("xtask").join("plugins")`), `cycle_gate.rs` (`"xtask/src/not_accelerated.rs"`), `release.rs` (`"xtask/tests/"`, `"xtask/src/release.rs"`); `benches/cycles_page.py`, `verify_cycles_page.py`, `test_cycles_page.py` (`xtask/src/bench.rs`) | paths of `xtask` relative to the repository root | `tools/xtask/…` |
| `crates/pipeline/sdrk-pipeline/src/` (`drift.rs`, `groups.rs`, `pull.rs`, `runner.rs`, `runner_time.rs`, `time.rs`, `validate.rs`, `yaml.rs`; doctests), `tests/common/mod.rs` | `include_str!("../../../../examples/…")` and `CARGO_MANIFEST_DIR` + `../` lookups | one `../` less |
| `crates/backends/sdrk-backend-simd/tests/noise.rs`, `scramble.rs`, `xcorr.rs`; `crates/blocks/sdrk-blocks/tests/describe.rs`; `crates/testing/sdrk-testkit/tests/e2e_noise_reduction_m33.rs` | `CARGO_MANIFEST_DIR` with `../` or `parent()` | one level less (the testkit test moves again with step 6, to `tests/suite`, at the old depth of two) |
| `crates/testing/sdrk-testkit/src/golden.rs`, `baseline.rs` | walk up from `CARGO_MANIFEST_DIR` to `tests/golden`, `tests/baseline` | none (they search upward); checked from `crates/sdrk-testkit` and, after step 6, from `tests/suite` |
| `bindings/wasm` → `crates/sdrk-wasm` | `include_str!("../../../examples/…")` in `src/engine.rs` and the tests | none: the depth stays two; checked by the build |
| `.gitignore` | `crates/pipeline/sdrk-pipeline/fuzz/{Cargo.lock,corpus,artifacts}` | `crates/sdrk-pipeline/fuzz/…`; without it the fuzz artifacts become committable |
| root `Cargo.toml` | `exclude = ["crates/pipeline/sdrk-pipeline/fuzz", …]` | `crates/sdrk-pipeline/fuzz` |
| `tests/golden/sdrk_golden/prbs.py`, `.devcontainer/Dockerfile` | comments naming `crates/proto/sdrk-proto/src/prbs.rs`, `bindings/wasm`, `xtask/src/…` | the new paths |

The `git grep` check of every step also searches for `"../../../` and `parent()` in the changed crates, so a missed depth shows in review, not only as a failing test.

## Risks

| Risk | Where | Handling |
| --- | --- | --- |
| The scalar code reaches the states through private items | `sdrk-core/src/kernels/*`, 227 `pub(crate)` items | step 7 (a) inside one crate first, so the access interface is reviewed before the boundary exists; public accessors documented for kernel implementations in backend crates, as the SIMD crate uses today, not `#[doc(hidden)]`, no public fields (IR1-2) |
| The public part of the core calls the scalar | `kernels/equalize.rs` (five helpers), `kernels/xcorr.rs` (`Scalar.fft`) | the shared math in the core; `xcorr` takes the FFT of the chosen level as a parameter (IR1-3), in its own sub-step 7 (b) with the golden accuracy measured again |
| Cross-crate inlining | every call from `sdrk-kernels-scalar` and `sdrk-kernels-simd` into `sdrk-core`, and from the SIMD crate into the scalar crate (the remainder loops) | `#[inline]` on the non-generic callees; the call lists of the measured functions compared; a full measurement after step 7 (d), not only at the end; `scalar-a72` checked too, where the scalar runs everywhere |
| The `Scalar` lines in the SIMD crate | 89 lines in 19 files of `src/` (remainder loops, levels without SIMD), 247 lines in 37 files of `tests/` | the scalar crate is a dependency, not a sibling: the code is unchanged, only the path; rule 29 unaffected (no new switch to the scalar) |
| Doctests and tests of the core that run `Scalar` | 183 rustdoc lines, 27 integration test files | moved to the scalar crate unchanged; never a dev-dependency cycle |
| Two names held at once | `sdrk-io` (old: files, new: interface), `sdrk` (old: kernels, new: facade) | the order of step 5 and step 9; each commit builds |
| Paths everywhere | CI (`-p` flags: 15 × `sdrk-backend-simd`, 9 × `sdrk`, 6 × `sdrk-core`, …; the path filters of `ci.yml` and `tree.yml`), `xtask` (`layers.rs`, `names.rs`, `vectorize.rs`, `cycle_gate.rs`, `wasm.rs`, `release.rs`), the docs (about 90 files name `crates/<layer>/…`), `benches/refs/build.sh`, `benches/*.py`, `targets/*`, `deny.toml`, `.gitignore`, `.devcontainer/Dockerfile`, `tests/golden/sdrk_golden/prbs.py` | updated in the step that moves them; the `git grep` check of every step; the path filters checked by a CI run that touches each moved folder |
| Paths by depth | the repository root of `xtask` (`CARGO_MANIFEST_DIR` parent in five source files and six tests, `xtask/plugins` in `bench.rs`); the relative `include_str!` and `../` lookups of `sdrk-pipeline` (source, doctests, tests), of the SIMD crate's and the blocks' tests; the fuzz entries of `.gitignore` | the table [The paths by depth](#the-paths-by-depth), all in step 4; one root function in `xtask` with a test; a fuzz build in the check of step 4 leaves `git status` clean |
| The results files | `benches/results/vectorize.json` (paths and `sdrk_core::scalar` symbols), `benches/results/cycles/*` (entry names only) | the vectorize report regenerated in CI after steps 4, 5 and 7; the cycle records only by the measurements of steps 1, 7 (d) and 10 |
| The cycles page | `benches/cycles_page.py`, `verify_cycles_page.py` (they read `xtask/src/bench.rs`) | the path `tools/xtask/src/bench.rs`; `test_cycles_page.py` in CI |
| The golden and baseline loaders | `golden.rs`, `baseline.rs` walk up from `CARGO_MANIFEST_DIR` | the suite at `tests/suite` finds `tests/golden` and `tests/baseline`; a test that fails if a golden file is not found |
| The on-target suite | `targets/*` (paused, D3350) | built in CI (`xtask emu --build-only`) on `sdrk-suite` |
| The test kit's users outside | `sdrk-remote` and other hosts use `sdrk-device`, the drivers, `sdrk-testkit` | hard break (rule 35); the `CHANGELOG.md` lists every old → new name |
| npm | the package name `sdrk` (free on 2026-12-18) | nothing is published without a separate maintainer decision (CONTRIBUTING, releases) |

## What the documents' restructure needs

The documents' restructure (after this round) needs from the code:

1. **A stable map.** The final folder of every crate and folder (the target tree above), so that `AGENTS.md` gets its project map and `docs/architecture.md` its layer table without a later move.
2. **The layer table in one place.** The table of `tools/xtask/src/layers.rs` is the single source of the layers; `cargo xtask check layers` can print it (`--table`), so that `docs/architecture.md` takes a generated table (principle 3 of the documents' restructure).
3. **One file per kernel** in `sdrk-kernels-scalar/src/` and in each architecture folder of `sdrk-kernels-simd/src/`, with the kernel's name, so that a kernel file under `docs/kernels/` can link its code.
4. **No new decision numbers** in the code, the manifests, `limits.json` or `vectorize.json` from this round; the existing ones stay for the documents' restructure to replace.
5. **The list of old → new names** in `CHANGELOG.md` under "Unreleased" (to be condensed into the release notes of v0.2.0).
6. **The current documents path-correct**, the history untouched: the documents' restructure harvests the history files with their old paths; this specification's moves table is the key to read them.
7. **`cargo xtask check docs`** unchanged in scope by this round; the documents' restructure extends it (the index check, the decision numbers).

## Progress

### Step 1: the baseline (done 2026-12-19)

**The run of record.** CI run 50477900676 (`nightly.yml` on `main`, head `74d8d827`, `measure_only`, `kernels=all`, `levels=all`, 4 partitions per level): the 40 partitions (`sse2`, `sse4.2`, `avx2`, `avx2-runtime`, `avx2-novec`, `avx512`, `neon`, `neon-novec`, `scalar-a72`, `simd128`), the `reproduction` job and the `llvm_mca` job all succeeded; the job `results` merged the partitions with `cargo xtask results merge`. The merged records of the baseline are the artifact `cycle-results` of that run (`aarch64.json`, `wasm32.json`, `x86_64.json`, `x86_64-avx512.json`); the artifact expires on 2027-01-18, so step 10 runs before that date or the four files are kept by then.

**Reproduced.** The scheduled nightly run 50470209452 measured the same head `74d8d827` with every partition: the largest difference of a value of ours between the two runs is 0.0013 % (`fft_4096` at `neon`, reference model), and `results compare` reports the same nine records (below).

**Against the committed records** (`cargo xtask results compare benches/results/cycles <run 50477900676> --complete`): no value of ours more than 1 % off on any model of any level, so the acceptance of the step holds and the records of `main` need no update for our values. Nine records differ by more than 1 % in the comparison (the foreign opponent) only, reference / counter model as printed:

| Platform | Level | Entry | Model | Comparison, committed → run 50477900676 |
| --- | --- | --- | --- | --- |
| `wasm32` | `simd128` | `fir_interpolate` | `znver3` | 251.84 → 242.30 (−3.79 %) |
| `wasm32` | `simd128` | `fir_interpolate_short` | `znver3` | 88.94 → 79.10 (−11.06 %) |
| `wasm32` | `simd128` | `resample` | `znver3` | 252.00 → 242.63 (−3.72 %) |
| `x86_64` | `avx2` | `fir_interpolate` | `znver3` | 67.59 → 69.93 (+3.47 %) |
| `x86_64` | `avx2` | `fir_interpolate_short` | `znver3` | 65.65 → 69.20 (+5.41 %) |
| `x86_64` | `avx2` | `resample` | `znver3` | 68.98 → 70.79 (+2.62 %) |
| `x86_64` | `sse2` | `fir_interpolate_short` | `skylake`, `znver2` | 49.49 → 50.11 (+1.25 %), 58.82 → 59.60 (+1.33 %) |
| `x86_64` | `sse2` | `resample` | `znver2` | 89.05 → 89.96 (+1.02 %) |
| `x86_64` | `sse4.2` | `fir_interpolate_short` | `skylake`, `znver2` | 49.96 → 50.58 (+1.24 %), 61.82 → 62.60 (+1.26 %) |

The last full measurement before round O18 (run 50427149231, head `d8b1591e`) gave no difference above 1 %; between the two heads no library code changed, only the bench harness and its plan (`benches/kernels/src/fused_family.rs`, `benches/kernels/src/lib.rs`, `xtask/src/bench.rs`: the chain entries of O18) and the records of the six chain entries; the committed records of the nine entries above are unchanged since they were written, and the O18 run of record measured the six chain entries only.

**The cause and the fix (D4063, the maintainer's order of 2026-12-19, verbatim "Ursache der 9 Gegner klären, M4 auslassen, #307 mergen").** The moved figures were an artefact of the harness, not of the opponents: the three entries share the harness loop `GrPoly::filter` (GNU Radio's `interp_fir_filter_ccf` and `rational_resampler_ccf` over VOLK's dot product), which is part of the measured opponent. Until O18 `PolyK::run` was its only caller and the compiler inlined it there; O18 made the opponent of `duc` a second caller, and the compiler kept it as an outlined function that `PolyK::run` calls (the LLVM IR of the `avx2` build of both heads shows it). The fix gives every measured caller its own copy of the loop (a const generic `SITE`): `PolyK::run` is again the same code as before O18 (its IR identical to that of `d8b1591e` apart from names), and the opponent of `duc` keeps its outlined loop (`duc_interpolate`), as its records were measured. CI run 50493240034 (`fir_interpolate`, `fir_interpolate_short`, `resample` and `duc` at every level) gives the committed records exactly: 0.00 % on each of the nine comparisons above and on `duc`, at most 0.07 % on any of its 748 values, and `results compare` passes. A first attempt with `#[inline(always)]` (CI run 50489580845) did not: it gave other code than the compiler's own inlining and moved the comparison at `neon` and `avx512` instead. No record changes; the next complete measurement on `main` passes `results compare` on these entries.

**Not part of the run.** `cargo xtask vectorize --check` passed on the same head in the job `tree / vectorize` of run 50470209452. The Cortex-M4 counts (`count_m4_qemu`) are paused with the other embedded emulator jobs and run only with the input `embedded` of `nightly.yml`; step 1 has no Cortex-M4 baseline, and step 10 compares no Cortex-M4 counts (D4062).

**How step 10 compares.** The final run's merged records against those of this run, per platform file: `cargo xtask results compare <the cycle-results of run 50477900676> <the cycle-results of the final run> --complete`; every value of ours more than 1 % above its baseline on any model of any level is fixed in step 10, and every value that moved by more than 1 % either way is listed in its pull request. Step 7 (d) compares the same way.

### Step 2: the layer in the manifest (2026-12-19)

The maintainer's order of 2026-12-19 (D4050, D4051). **Status: merged** (pull request #308; this section was added by the review of step 11, which found the step without one). Every crate of the workspace and every crate outside it carries `[package.metadata.sdrk] layer` with the layer names of before the round mapped one to one (`device`, `core`, `backend`, `facade`, `proto`, `blocks`, `pipeline`, `io`, `driver`, `testing`, `app`); `cargo xtask check layers` reads the key with `cargo metadata` (the manifests outside the workspace offline, `--no-deps`) and judges every normal and build dependency by an explicit table of the layers each layer may use, which replaced the ranks; `heap`, `global-state` and `bare-metal` take the layer from the same key. A crate without the key, with a value outside the table, or outside the workspace with a layer other than `app` fails the check; the negative tests of `tools/xtask/tests/negative.rs` cover a crate without the key, an unknown value, a forbidden edge and a manifest outside the workspace. The verdict on every edge was that of the folder rule before, checked by a test that compared the two on the tree of the step; step 4 removed that test, as specified, once the folders no longer carried the layers. The second commit allows the large stack frame of the walk over the manifests outside the workspace (Windows).

### Step 3: the facade features `fft-tables` and `nco-tables` removed (2026-12-19)

The facade `sdrk` has no features `fft-tables` and `nco-tables` any more (D4064, amends D13, D3773 and D4000); it enables the backend features of the same names through its target-specific dependency, as before. The CI jobs `test_x64_linux_fixed_arch` and `test_arm64_linux_fixed_arch` run `cargo test -p sdrk-backend-simd -p sdrk` without the flag; `docs/backends.md`, `docs/testing.md` and `CHANGELOG.md` follow; `docs/kernels.md` and `docs/wasm.md` name only the backend features and stay. Bit-exact by construction: `cargo tree -e features -i sdrk-backend-simd` resolves the same features of the backend before and after for `sdrk` on x86-64, AArch64, wasm32 and `thumbv7em-none-eabihf`, for the workspace and for the wasm package (`bindings/wasm`), so every target, the wasm modules of `cargo xtask wasm-pkg` included, builds the same code.

### Step 4: the flat folders (2026-12-19)

The maintainer's order of 2026-12-19, verbatim "ja, Schritt 4 und 5 starten". Pure moves with `git mv`, no package renamed, no layer value changed, no code changed but paths:

| Today | New |
| --- | --- |
| `crates/core/sdrk-device` | `crates/sdrk-device` |
| `crates/core/sdrk-core` | `crates/sdrk-core` |
| `crates/backends/sdrk-backend-simd` | `crates/sdrk-backend-simd` |
| `crates/facade/sdrk` | `crates/sdrk` |
| `crates/proto/sdrk-proto` | `crates/sdrk-proto` |
| `crates/blocks/sdrk-blocks` | `crates/sdrk-blocks` |
| `crates/pipeline/sdrk-pipeline` (with `fuzz/`) | `crates/sdrk-pipeline` |
| `crates/io/sdrk-io` | `crates/sdrk-io` |
| `crates/drivers/sdrk-rtlsdr` | `crates/sdrk-rtlsdr` |
| `crates/drivers/sdrk-hackrf` | `crates/sdrk-hackrf` |
| `crates/testing/sdrk-testkit` | `crates/sdrk-testkit` |
| `bindings/wasm` | `crates/sdrk-wasm` |
| `xtask` | `tools/xtask` |

The paths of [The paths by depth](#the-paths-by-depth) follow: `xtask` takes the repository root from one function, `xtask::repo_root()`, in every command and test, with the test `the_repository_root_holds_the_root_workspace_manifest`; `tools/xtask/...` in `bench.rs` (the QEMU plugin), `cycle_gate.rs`, `release.rs` and the cycles page scripts; one `../` less in the `include_str!` of the doctests of `sdrk-pipeline`, its `tests/common`, the golden lookups of the SIMD crate's tests (`noise`, `scramble`, `xcorr`), `describe` of `sdrk-blocks`, `e2e_noise_reduction_m33` of the test kit and the `#[path]` of the facade test to `not_accelerated.rs`; `.gitignore` and the root `exclude` name `crates/sdrk-pipeline/fuzz`. The tests `table_matches_the_folder_rule_on_every_pair` and `metadata_matches_the_folder_rule_on_todays_tree` of `tools/xtask/src/layers.rs` (the folder rule of step 2) are removed; no other test is removed, renamed or moved between crates. The ground rules of the milestone files not yet done name the layer and the folder of each crate instead of the layer folders; three crates that planned files name for later get their folder under `crates/` (`crates/sdrk-fdk-aac` of M63, `crates/sdrk-c` and `crates/sdrk-python` of the backlog).

### Step 5: the renames (2026-12-19)

The maintainer's order of 2026-12-19, verbatim "ja, Schritt 4 und 5 starten". Hard breaks without aliases (rule 35), folder and package together, one commit each in the order of the step, so that no name is held by two crates at once and every commit builds:

| Commit | Today (folder, package) | New (folder, package) | Layer |
| --- | --- | --- | --- |
| (a) | `crates/sdrk-io`, `sdrk-io` | `crates/sdrk-io-files`, `sdrk-io-files` | `io` → `io-impl` |
| (b) | `crates/sdrk-device`, `sdrk-device` | `crates/sdrk-io`, `sdrk-io` | `device` → `io` |
| (c) | `crates/sdrk-rtlsdr`, `sdrk-rtlsdr` | `crates/sdrk-io-rtlsdr`, `sdrk-io-rtlsdr` | `driver` → `io-impl` |
| (c) | `crates/sdrk-hackrf`, `sdrk-hackrf` | `crates/sdrk-io-hackrf`, `sdrk-io-hackrf` | `driver` → `io-impl` |
| (d) | `crates/sdrk-backend-simd`, `sdrk-backend-simd` | `crates/sdrk-kernels-simd`, `sdrk-kernels-simd` | `backend` → `kernels-simd` |
| (e) | `crates/sdrk`, `sdrk` | `crates/sdrk-kernels`, `sdrk-kernels` | `facade` → `kernels` |
| (f) | `crates/sdrk-wasm`, `sdrk-wasm` (npm `sdrk-wasm`) | `crates/sdrk-js`, `sdrk-js` (npm `sdrk`) | `app` |

The crate paths in code (`sdrk_device::` → `sdrk_io::` and so on), the dependencies, features (`sdrk/std` → `sdrk-kernels/std`), `-p` flags, CI path filters and the current documents follow by a replace over the tracked files outside the history files; the lock files of the workspace, `benches/` and `targets/*` are regenerated. The layer table of `tools/xtask/src/layers.rs` names the layers `io`, `core`, `kernels-simd`, `kernels`, `proto`, `blocks`, `pipeline`, `io-impl`, `testing` and `app`: the files crate and the drivers share `io-impl`, which may use `io` only (the table of [The layers in the manifest](#the-layers-in-the-manifest); the files crate used the device crate only already); every other edge keeps its verdict. The layer `facade` comes back with the facade `sdrk` in step 9. The ground rules R2 of the milestone files not yet done name the new crates and layers; the planned backend crates `sdrk-backend-*` of M16 to M18 keep their planned names in the row of `kernels-simd`. The npm package is `sdrk` (`pkg-template/package.json`, its `README.md`, `index.js`, the JS tests, `xtask release`, `docs/wasm.md`; the JS tests read the tarball named by `SDRK_JS_TGZ`); `cargo xtask wasm-pkg` builds `sdrk_js.wasm` and packs the same files as before. No test is renamed or moved between crates; the tests of the renamed crates run under their new package names. The records (`benches/results`) name no crate and are unchanged; the names of the records, limits and vectorize report are unchanged.

### Step 6: the split of the test kit (2026-12-19)

The maintainer's order of 2026-12-19, verbatim "mach danach selbstständig weiter bis R1 fertig ist". The assignment of [The split of `sdrk-testkit`](#the-split-of-sdrk-testkit), hard breaks without aliases (rule 35), moves with `git mv`:

| Today | New | Crate, layer |
| --- | --- | --- |
| `crates/sdrk-testkit/src/{rng, gen, fm, nfm, ism, rds, meters, metrics, ber, invariance, arena, encode, conformance, drift, design_helpers, golden}.rs` | unchanged | `sdrk-testkit`, `testkit` |
| `crates/sdrk-testkit/src/suite.rs`: `Failure`, its `Display`, `Error` and the conversions from `sdrk_core::Error` and `sdrk_io::Error` | `crates/sdrk-testkit/src/failure.rs` (module `failure`) | `sdrk-testkit`, `testkit` |
| `crates/sdrk-testkit/src/channel.rs`: `Impairment`, `Awgn`, `FrequencyOffset`, `ClockDrift`, `Multipath`, `ChannelChain` | `crates/sdrk-testkit/src/impair.rs` (module `impair`, feature `std`) | `sdrk-testkit`, `testkit` |
| `crates/sdrk-testkit/src/channel.rs`: `Loopback`, `LoopbackParams`, `LoopbackTx`, `LoopbackRx` | `crates/sdrk-io-virtual/src/loopback.rs` (module `loopback`, feature `std`) | `sdrk-io-virtual`, `io-virtual` |
| `crates/sdrk-testkit/src/virtual_rx.rs`, `virtual_tx.rs` | `crates/sdrk-io-virtual/src/virtual_rx.rs`, `virtual_tx.rs` | `sdrk-io-virtual`, `io-virtual` |
| `crates/sdrk-testkit/src/suite.rs` (the rest: `Tier`, `TestCase`, `Summary`, `Reporter`, `WriteReporter`, `StdReporter`, `run_suite`, `all_cases`) | `tests/suite/src/suite.rs` | `sdrk-suite`, `suite` |
| `crates/sdrk-testkit/src/{cases.rs, cases/, e2e.rs, e2e_am.rs, e2e_nfm.rs, e2e_real.rs, e2e_ssb.rs, e2e_stereo.rs, baseline.rs, storage.rs}` | `tests/suite/src/…` | `sdrk-suite`, `suite` |
| `crates/sdrk-testkit/tests/*` (93 files) | `tests/suite/tests/*` | `sdrk-suite`, `suite` |

`sdrk-testkit` depends on `sdrk-core`, `sdrk-io` and `sdrk-proto` only; `sdrk-io-virtual` on `sdrk-testkit`, `sdrk-core` and `sdrk-io`; `sdrk-suite` on `sdrk-testkit`, `sdrk-io-virtual`, `sdrk-kernels`, `sdrk-blocks`, `sdrk-core` (with `reference`) and `sdrk-io`, and in its tests on `sdrk-proto` and the SIMD crate (the level name of `baseline`), never on `sdrk-pipeline` or `sdrk-io-files`. `Failure` has no conversion from `sdrk_blocks::Error` any more (the orphan rule); the suite's private extension trait `BlockResult` gives `.fail()`, which builds the same `Failure` ("block error", the error's text as the detail), at every site of the cases and the `e2e*` modules (the compiler named them; the one `chain!` of the case of M27 is written out as its two `Chain::new` calls, each with `.fail()?`), with the unit test `a_blocks_error_fails_with_its_text`. The tests of `sdrk-blocks` have the same `VecStorage` in `tests/common` and enable `sdrk-kernels/std` as a dev-dependency (the `std` feature of the old test kit enabled it for them); the tests of `sdrk-pipeline` use `sdrk_pipeline::VecStorage` and take `sdrk-suite` for `baseline` and `e2e*`, and the tests of `sdrk-js` take it for `e2e`. The two doctests of `conformance` that ran a virtual device moved to the module documentation of `virtual_rx` and `virtual_tx`. The targets depend on `sdrk-suite` (the common driver and the Cortex-M4 target also on `sdrk-testkit` for `Arena` and `Failure`); the Cortex-M55 places the code of `sdrk_suite` and `sdrk_testkit` in its code SRAM. `cargo xtask check layers` knows the layers `testkit` (`io`, `core`, `proto`), `io-virtual` (`io`, `core`, `testkit`) and `suite` (every library layer but `pipeline` and `io-impl`) instead of `testing`; all three are heap-free with the `std` policy of the old `testing`. The golden tests of `cargo measure` run in `sdrk-suite`. Every test of the old crate runs in its new crate under the same name; the lists before and after are attached to the pull request.

### Step 7 (a): the scalar code reaches the states through public accessors (2026-12-20)

The maintainer's order of 2026-12-19, verbatim "mach danach selbstständig weiter bis R1 fertig ist". Inside `sdrk-core`, without a crate boundary: every item that the scalar code (`scalar.rs`, `scalar/`) takes from the rest of the crate is public, and the public part of the core takes nothing from the scalar but `Scalar.fft` in `kernels/xcorr.rs` (sub-step 7 (b)). The code of every function is unchanged; only its place, its visibility and, where the scalar read the private fields of a state, the path to them change (D4065). No record, limit or test check changes; no measurement belongs to this sub-step.

**How the list was found.** The scalar was built as a crate of its own (`scalar.rs` as `lib.rs`, the paths `crate::…` as `sdrk_core::…`) against a copy of `sdrk-core` in which every `pub(crate)` item was `#[deprecated]` and public, for the host with and without the tests and for `aarch64`, `wasm32` and `thumbv7em`: every use across the future boundary was a warning. After this step the same build gives none, but for the two items of the tests listed under "Left for (c)".

**The shared math** in `sdrk_core::num` (one home each, documented "Public for backend crates and tests", D4065): `phase_step` and `phase_step_fast` (from `scalar/modulate.rs`), `integrate`, `not_finite` and `phase_step_f32` (from `scalar/costas.rs`), `dot_complex_tree` (from `scalar/dot.rs`), the table lookups `interp_f32`, `interp_f32_pair`, `nco_f32`, `nco_sin_f32` and `interp_q15` (from `scalar/mix.rs`), and `round_sqrt`, the rule of `mag` `CQ15`, before compiled for the tests only. Their private helpers moved with them (`MAGIC`, `MAGIC_RANGE`, `phase_step_wide`, `TURN`, `clamp_f32`, `flush_clamp`). `kernels/equalize.rs` takes `integrate`, `not_finite`, `phase_step_f32`, `dot_complex_tree` and `interp_f32_pair` from there instead of from the scalar; `cos_sin_f32` and `cos_sin_q15` (the lookups with the error of the kernels) stay in `scalar/mix.rs`.

**The O8 helpers in their home.** The recursion of the `C32` gain of `agc` for the SIMD backend, `AgcState::<C32>::gains` and `gains_with` with `step_c32`, `run_gains8`, `run_gains4`, `min_f32` and `max_f32`, moved from `scalar/agc.rs` to `kernels/agc.rs` (an inherent `impl` of a state cannot live in another crate; the scalar never called it). The helpers of `equalize` (`EqualizeParts` with `parts_mut`, `clip`, `rotate`, `advance`, `track`, `equalize_with`, the loop constants, `EqConstellation::mma_r2`) and `derotate` and `octant_point` of `costas` were public in `kernels/` already and stay there.

**The access interface of the states (IR1-2, D4053).** Every accessor is a public method documented "for kernel implementations in backend crates", as `EqualizeState::parts_mut` and the `parts_mut` of `decim`, `halfband` and `biquad`; the fields of the states stay private to the crate, no item is `#[doc(hidden)]`:

| State | Accessor | Before |
| --- | --- | --- |
| `AgcState<T>` | `parts_mut() -> AgcParts` (and `Derived`, its constants) | `pub(crate)` method and struct |
| `AutoNotchState<W, X>` | `parts_mut() -> AutoNotchParts` | `pub(crate)` method and struct |
| `NoiseBlankState<T, Hist>` | `parts_mut() -> NoiseBlankParts<T>` | `pub(crate)` method and struct |
| `SquelchState<T>` | `parts_mut() -> SquelchParts` | `pub(crate)` method and struct |
| `StereoPllState<T>` | `parts_mut() -> StereoParts` | `pub(crate)` method and struct |
| `PreemphLimitState<T>` | `parts_mut() -> PreemphLimitParts` | `pub(crate)` method and struct |
| `PreemphLimitStereoState` | `parts_mut() -> PreemphLimitStereoParts` (new) | the scalar read and wrote the `pub(crate)` fields |
| `CostasState` | `parts_mut() -> CostasParts` (new); `constellation()` | the scalar read and wrote the `pub(crate)` fields |
| `SymbolSyncState<T>` | `parts_mut() -> SymbolSyncParts<T>` (new) | the scalar read and wrote the `pub(crate)` fields |
| `DeemphasisState<T>`, `DcBlockState<T>`, `DcBlockRealState<T>` | `parts_mut()` (a tuple of the coefficient and the borrowed samples) | `pub(crate)` methods |
| `StereoEncodeState`, `StereoEncodeRdsState` | the public `main()`, `pilot()`, `rds()`, `phase()`, `set_phase()`, `increment()` | the scalar read the `pub(crate)` fields `nco`, `main`, `pilot`, `enc`, `rds` |
| `FftPlan<T, Tw>` | the public `len()`, `log2_len()`, `twiddles()`, `twiddle_stride()` | the scalar read the `pub(crate)` fields `n`, `log2n`, `twiddles`, `tw_stride` |

The fields of the states keep their visibility inside the crate (`pub(crate)` where the reference implementation or another module of the core reads them; the reference stays in `sdrk-core`).

**The other items the scalar needs**, public with a line "for kernel implementations in backend crates" (or "for backend crates and tests"): `kernels::check_len`; `convert::{plan, plan_out}`; `costas::{LOCK_ALPHA, LOCK_ON, LOCK_OFF, BPSK, QPSK, PSK8, QAM16, QAM64, QAM256, QAM1024, qam_of, qam_product, detector, lock_metric}` and `CostasConstellation::code`; `filter::update_history`; `halfband::{ShiftNeg, shifted}` (`ShiftNeg::shift_neg` with `#[must_use]`, which clippy asks of a public trait method returning `Self`); `mix::check_harmonic` and `Nco::advance`; `modulate::check_am_params`; `Pcg32::map_interleaved`; `preemph_limit::{V_LIMIT, INPUT_LIMIT}`; `scramble::{phasor_c32, phasor_q15, product_c32, product_cq15}`; `symbol_sync::{HIST, SyncSample}`.

**Tests.** Three unit tests moved with the functions they check, from the scalar to `num::tests`, unchanged in content and name: `phase_step_equals_the_floor_formula` (from `scalar::modulate::tests`), `phase_step_from_the_bits_equals_the_f64_formula` and `flush_beside_the_clamp_equals_flush_then_clamp` (from `scalar::costas::tests`; `num::tests` has its own copy of their sample values `specials` and of the formula `exact`, the costas tests keep theirs for the tests that stay). The test `bfp_with_twiddles_beyond_the_bound_runs_the_radix2_stages` copies the twiddles of a plan with `twiddles().to_vec()` instead of moving its private field. Every other test is unchanged.

**Left for (c).** Two places of the tests of the scalar and one match need the crate boundary to change, so they are not part of this sub-step: the helper `strided` of the tests of `scalar/fft.rs` builds an `FftPlan` over a larger table with its private fields (`c32_grouped_stages_equal_the_stage_by_stage_transform_bit_for_bit`, `cq15_paired_stages_equal_the_stage_by_stage_transform_bit_for_bit`); (c) settles how the moved test builds such a plan (for example with `FftPlan::from_static_4096` over the 4096-point table of the feature `static-twiddles`) without a new public constructor for tests. The `match` on `Qam` (`#[non_exhaustive]`) in `scalar/constellation.rs` needs a wildcard arm in another crate, which inside `sdrk-core` is an unreachable pattern.

### Step 7 (b): `xcorr_fft` and `correlate` with the FFT of the chosen level (2026-12-20)

The maintainer's answer of 2026-12-18, verbatim "4b, die FFT der gewählten Stufe auch für H" (IR1-3, D4054), and the order of 2026-12-19, verbatim "mach danach selbstständig weiter bis R1 fertig ist". `XcorrFftState::new(fft, taps, h_store, history, scratch, plan)` and `xcorr_spectrum(fft, taps, spectrum, plan)` take the forward FFT (`&impl Fft<C32>`) as their first parameter, and `kernels/xcorr.rs` no longer uses `Scalar`; the block `correlate` passes `Sdrk` (D4066). After this sub-step the public part of `sdrk-core` takes nothing from the scalar. `from_spectrum` is unchanged.

**The tests redefined** (a redefinition of what is pinned, not a loosening: every check stays exact, against the FFT of the level, and every floor and guard against `Reference` and the golden cases stays):

| Test | Before | After |
| --- | --- | --- |
| `sdrk-blocks/tests/correlate_blocks.rs`, `the_block_equals_the_kernel_with_the_conjugated_reversed_code` and the other tests over `kernel_output` | the block equals bit for bit the kernel through `Sdrk` over a state of `new` with the scalar `H` | the same equality, the kernel's state of `new` over `Sdrk` |
| `sdrk-kernels/tests/facade.rs`, `m50_xcorr_fft_agrees_with_the_scalar` | the facade and the scalar over states with the scalar `H` | each over a state with its own `H` (`Sdrk`, `Scalar`); new: the `H` of the facade's state is the facade's forward FFT of the padded taps bit for bit |
| `sdrk-kernels-simd/tests/xcorr.rs`, every test that runs `Simd` | the states of `Simd` with the scalar `H` | the states of `Simd` over `Simd`, of `Scalar` and `Reference` over `Scalar`; new: `the_spectrum_is_the_fft_of_this_level` (`H` is the forward FFT of `Simd` bit for bit, seven sizes) |
| `tests/suite/tests/golden_m50.rs`, `xcorr_fft_matches_the_golden_cases`, `a_code_in_noise_peaks_at_its_start_plus_l_minus_1` | every run over the scalar `H` | the facade over `Sdrk`, the scalar and `Reference` over `Scalar` |
| `tests/suite/src/cases/m50.rs`, `xcorr_fft_c32`, `extremes_m50` | one state over the scalar `H` for `Reference`, `Scalar` and the facade | the same storage reused by a state per implementation (`Sdrk` for the facade, `Scalar` for the scalar and `Reference`), no more memory |
| `sdrk-core/tests/kernels_m50.rs` and the doctests of `kernels/xcorr.rs` | `new` and `xcorr_spectrum` without an FFT | `&Scalar` passed (the scalar's own tests), the checks unchanged |

The bench (`benches/kernels/src/xcorr_family.rs`) builds the state of an entry over the FFT of its implementation and the state of `Reference` over `Scalar`; `correlate_block` compares the block with the kernel over `Sdrk`.

**The golden accuracy at every level** (dB against the exact convolution; `sdrk-kernels-simd/tests/xcorr.rs` with the FFT tables, `sse2` to `avx2` native, `avx512` under SDE, `neon` under QEMU, `simd128` under wasmtime; the scalar and `Reference` from `golden_m50.rs`):

| Level | `code_127_n512` | `code_1023_n4096` | `rrc_65_n256` | `rand_300_n1024` |
| --- | --- | --- | --- | --- |
| scalar (D2602, unchanged) | 134.54 | 132.56 | 135.94 | 133.29 |
| `sse2`, `sse4.2` | 135.28 | 133.30 | 137.08 | 134.23 |
| `avx2` | 135.33 | 133.63 | 137.16 | 134.28 |
| `avx2` before (the scalar `H`) | 135.32 | 133.28 | 136.62 | 133.99 |
| `avx512` | 135.23 | 133.72 | 136.77 | 134.40 |
| `neon` | 135.19 | 133.23 | 136.02 | 133.74 |
| `simd128` | 134.94 | 132.89 | 135.49 | 133.64 |
| `Reference` (unchanged) | 145.35 | 143.84 | 147.00 | 142.76 |

Every case is at or above its floor (100 dB) and its guard at every level. The block `correlate` equals the kernel through `Sdrk` bit for bit, so its accuracy is that of the facade's row.

**The measurement** (D4067): CI runs 50567005334 and 50572530938 against step 1 (CI run 50477900676). The SIMD entries `xcorr_fft_n512`, `xcorr_fft_n4096` and `correlate_block` are within 1 % at every level; their SNR against `Reference` moves by -0.06 to -0.51 dB (the reference keeps the scalar `H`) and stays above liquid-dsp at every level. The `_scalar` entries of `xcorr_fft` are up to 3.8 % slower, and the other entries of the scalar FFT move by up to about 4 % either way, with the same bits: the inliner of the measurement binary treats the scalar FFT differently once the block no longer instantiates it. This misses the acceptance of the sub-step for `xcorr_fft_n512_scalar` and `xcorr_fft_n4096_scalar` and is open item IR1-10, awaiting the maintainer's decision.

### Step 7 (c): the crate `sdrk-kernels-scalar` (2026-12-20)

The maintainer's orders of 2026-12-19 and 2026-12-20, verbatim "mach danach selbstständig weiter bis R1 fertig ist" and "alles a". A move without a change of code: `crates/sdrk-core/src/scalar.rs` is `crates/sdrk-kernels-scalar/src/lib.rs` and the 32 modules of `scalar/` are the modules of the new crate under the same file names (`git mv`), with the paths `crate::…` of the core as `sdrk_core::…` (D4068). The crate (layer `kernels-scalar`, `no_std`, `#![forbid(unsafe_code)]`, published) depends on `sdrk-core` and `sdrk-io` (and `num-complex`, `bytemuck`, `libm`); its feature `std` forwards to `sdrk-core/std`, and its `build.rs` sets `cfg(sdrk_word32)`, which moved from the `build.rs` of `sdrk-core` (nothing in the core uses it any more). `INTEGER_PATH` moved with `convert_out.rs`. `sdrk-core` no longer has `Scalar`; it takes nothing from the new crate, not even as a dev-dependency.

**Rule 26** of [rules.md](../rules.md) reads that `sdrk-core` and `sdrk-kernels-scalar` are `forbid(unsafe_code)` and use `std` for the square root only (D4061). `cargo xtask check` knows the layer `kernels-scalar` (it may use `core` and `io`; `kernels-simd`, `kernels`, `suite` and `app` may use it) and applies the `std` and `unsafe` scan of the core layer to it, without the exception of `num.rs`.

**The tests and the examples** (moved unchanged in content, D4068):

| Before | After |
| --- | --- |
| the unit tests of `scalar.rs` and `scalar/*.rs` | the same modules of `sdrk-kernels-scalar` (`scalar::fft::tests::…` is `fft::tests::…`) |
| 27 integration tests of `crates/sdrk-core/tests` that run `Scalar` (all but `kernels_m19.rs` and `kernels_m20.rs`) | `crates/sdrk-kernels-scalar/tests`, the same file names |
| 82 rustdoc examples of `sdrk-core` that run `Scalar` (on the traits, states and functions of `kernels/*.rs` and `fused.rs`, and in the module documentation of `kernels/noise.rs` and `kernels/rds.rs`) | the module documentation of `examples.rs` of the new crate (a module without code), by kernel module, each under the path of the item it documented; `use sdrk_kernels_scalar::Scalar` instead of `Scalar` from `sdrk_core`; the module files of the scalar keep their lines, so the source lines of the vectorisation report in them stay (the files of `sdrk-core` that lost their examples have new line numbers, see below) |

The gates `#[cfg(feature = "reference")]` and `#[cfg(feature = "static-twiddles")]` of the moved tests are gone: the new crate takes `sdrk-core` with both features as its dev-dependency, so every gated test runs in every test build (before, they ran where the build enabled the features); a feature of the scalar crate that forwarded `sdrk-core/reference` is forbidden by `check layers`. The two items left from 7 (a): the helper `strided` of the tests of `fft.rs` is gone, the tests `c32_grouped_stages_equal_the_stage_by_stage_transform_bit_for_bit` and `cq15_paired_stages_equal_the_stage_by_stage_transform_bit_for_bit` run every size from 16 to 4096 over a plan of its own and over `FftPlan::from_static_4096` (the 4096-point table of the feature `static-twiddles`, stride `4096 / n`), with the same checks and no new public constructor; the `match` on the `#[non_exhaustive]` `Qam` in `constellation.rs` has the wildcard arm, which returns `Unsupported` for an order added to `sdrk-core` after the match (no order of today reaches it).

**The users of `Scalar`.** As `Scalar` leaves `sdrk-core` in this step, every path to it changes in this step (the rule of [the steps](#steps)): `sdrk-kernels-simd` (19 files of `src/`, 37 of `tests/`) and `sdrk-kernels` depend on `sdrk-kernels-scalar`, `sdrk-kernels` re-exports `Scalar` from it, and the suite and `benches/vecprobe` take it as a dependency; the users of `sdrk_kernels::Scalar` (the bench harness, the targets, the `sdrk-kernels` tests) are unchanged. No alias and no re-export from `sdrk-core`. What stays for 7 (d): the review of the edges of the SIMD crate (a normal dependency for `src/`, the tests through it), the `#[inline]` audit of the calls across the new boundary (with IR1-10) and the full CI measurement.

**Inlining across the new boundary.** Eight non-generic functions of `sdrk-core` that the scalar calls get `#[inline]`, unchanged otherwise: `scramble::{check_args, check_bits}`, `mix::check_harmonic`, `modulate::check_am_params`, `convert::{plan, plan_out}`, `Pcg32::advance` and `GaussNoiseState::begin`. Inside one crate LLVM inlined them; across crates it cannot without the attribute, and the first build of the new crate showed it in the vectorisation report (other loops and verdicts in `convert_out`, `convert_out_real`, `gauss_noise` and `scramble` `CQ15`). The calls that stay out of line are those that were out of line before: `num::not_finite` and `num::phase_step_wide` (`#[cold]`, `#[inline(never)]`) and `SampleFormat::full_scale_value` of `sdrk-io`. This is the part of the `#[inline]` audit of 7 (d) that the acceptance of this step needs; the audit of the SIMD crate's calls and the call lists of the measured functions stay with 7 (d).

**The vectorisation report** (`cargo xtask vectorize --check`, local, against the same command on `main` `4027f89c`): the check passes; every kernel at `avx2`, `neon` and `simd128` has the same status, the same vectorised loops (width and interleave count) and the same number of SLP trees. The diff of the report is the names (`<sdrk_kernels_scalar::Scalar as …>`, `sdrk_kernels_scalar::…`), the paths (`crates/sdrk-kernels-scalar/src/…`, the locations `src/…` of the new crate), the line numbers of the files of `sdrk-core` that lost their examples or gained an `#[inline]` and of `benches/vecprobe/src/lib.rs` (one import line), the frame of `map_kernel!` in `scale` `CQ15` (the macro of `sdrk-core` is now expanded in another crate: its frame is the call site in `lib.rs`, not `macros.rs`), and one difference of form: `convert_out` `CQ15` at `simd128` has 14 instead of 26 loops of the general encoder, which were not vectorised before and are not now (LLVM now inlines `Enc::q15_word`, a function of the scalar, into part of them; the three vectorised loops of `encode_direct_q15` are the same). The committed record is regenerated (`--write`); against it the diff also holds the paths of the functions that step 7 (a) moved to `sdrk_core::num`, which the record had not followed.

**The tools.** `cargo xtask vectorize` builds `sdrk-kernels-scalar`, `sdrk-core` and the probe with the remarks, keys the kernels on `<sdrk_kernels_scalar::Scalar as …>`, takes the frames of `crates/sdrk-kernels-scalar/` and `crates/sdrk-core/` as own code (`update_history` stays a function of the core, `HOUSEKEEPING`) and the block forms from `crates/sdrk-kernels-scalar/src/block.rs`. CI: `-p sdrk-kernels-scalar` in the clippy and WASI jobs, the ignored test `integer_path_for_every_f32` in `-p sdrk-kernels-scalar`, the path filter of the bench jobs. The lock files of the workspace, `benches/` and `targets/*` gain the crate.

### Step 7 (d): the SIMD crate on the scalar crate, the inline audit and the measurement (2026-12-20)

The maintainer's orders of 2026-12-19 and 2026-12-20, verbatim "mach danach selbstständig weiter bis R1 fertig ist" and "alles a". **Status: merged** (pull request #318) after the maintainer's decision of 2026-12-20 on IR1-10, verbatim "ja, so machen und #318 mergen" ("yes, do it so and merge #318"), on the proposal of option (a) (D4100): the 11 values of ours that remain more than 1 % above step 1 (below) are accepted, the scalar entries as the deterministic structure of the scalar `C32` FFT and `fft_64` at `avx2-runtime` as the known cost of the dispatch per call of that level; no per-caller copies that steer the inliner go into library code; the copy of `not_finite` in `sdrk-kernels-scalar` stays; the later round of dispatch once per block call (IR1-4) also re-checks `fft_64` at `avx2-runtime`. IR1-10 is closed.

**The edges.** `sdrk-kernels-simd` takes `sdrk-kernels-scalar` as a normal dependency, which its 19 files of `src/` and its 37 test files that compare with `Scalar` use (a test target sees the normal dependencies of its crate, so no dev-dependency of its own is needed); its feature `std` forwards to `sdrk-kernels-scalar/std`. `sdrk-kernels` depends on it and re-exports `Scalar`; `tests/suite` and `benches/vecprobe` depend on it; the bench harness and the targets use `sdrk_kernels::Scalar`, and the test of `sdrk-js` names no `Scalar` (one comment). Nothing changed here since step 7 (c).

**The `#[inline]` audit.** Two checks. (1) The calls that leave a crate in a build without link-time optimisation (the vectorisation report builds so): the undefined symbols of `sdrk-kernels-scalar`, `sdrk-kernels-simd` and `vecprobe` (the instantiations of the generic scalar kernels), built for `x86-64-v3` with `lto = false` and one codegen unit, against the same build of step 1 (`74d8d827`). The scalar crate leaves only to `num::not_finite`, `num::phase_step_wide` (both `#[cold]`, `#[inline(never)]`), `SampleFormat::full_scale_value` of `sdrk-io` and the tables of the core, as the core did at step 1; `vecprobe` has the same 27 out-of-line calls as at step 1 apart from paths; the SIMD crate calls the same trait methods of `Scalar` out of line as at step 1 and no longer `scramble::{check_args, check_bits}`, `Pcg32::advance` and `GaussNoiseState::begin` (inlined since the `#[inline]` of step 7 (c)). No further function needs `#[inline]`: every other small non-generic function the scalar or the SIMD crate calls (the accessors, the `check_*` helpers, `num::*`) is generic, already `#[inline]`, or was called out of line at step 1 as well. (2) The call lists of point 7: every function of the measurement binary at `avx2` and `scalar-a72`, disassembled, with the list of its calls and its code, against the binary of step 1 (crate names and addresses normalised). Before this sub-step they showed two losses of inlining, both fixed here (D4069):

- **The scalar `C32` FFT (IR1-10).** At step 1 the transform `Scalar::fft` was inlined into each caller and the forward stages (`stages_c32_by::<false, true>`) and the bit reversal were functions of their own, because the binary had two instantiations of `Scalar::fft` (the block `correlate` over its arena storage). Since step 7 (b) it has one, the stages had one caller, the inliner put them into `Scalar::fft` and kept that out of line, with the figures of D4067. Now the stages and the bit reversal are `#[inline(never)]` and `Scalar::fft` is `#[inline]`: the structure of step 1 whichever code of a program instantiates the transform. One difference stays at `avx2`: the inverse stages, which step 1 inlined into the only caller of the inverse (`xcorr_fft`), are a call too; at `scalar-a72` step 1 had them out of line already.
- **`costas`.** The detector value of a non-finite input, `not_finite()` (`#[cold]`, `#[inline(never)]`, it returns 0), moved to `sdrk_core::num` in step 7 (a); inside one crate the compiler knew its value and dropped the call from the loops of `costas` (`Costas::costas`, `run_dense::<5>`, `run_dense::<6>`, `run_qam`), across the crates it cannot, and the call stayed in them. The scalar crate has its own copy of the function (a test checks that it gives the value of the core's); the code of `costas` is that of step 1 at `avx2` and `scalar-a72`.

What the call lists show after the fix, apart from the harness (the opponents of D4063 and the state builders of step 7 (b)): at `avx2` the stages and the bit reversal are called through the GOT (out of line and exported, no longer local functions of the binary), the inverse stages are a call in `xcorr_fft` (above), and the measured `gauss_noise` functions of the SIMD crate inline `GaussNoiseState::begin`, which step 1 called (the `#[inline]` of step 7 (c), which the scalar needs); at `scalar-a72` the three `convert` functions of the scalar (`Convert<C32>`, `Convert<CQ15>`, `ConvertReal<f32>`) inline `convert::plan` (step 1 called it) and call `Direct::to_q15` (step 1 inlined it), from the same `#[inline]`. Every other measured function has the calls of step 1; the code of a few differs in registers and block order (`symbol_sync`, `am_mod`, `scramble` of the SIMD crate, the stage functions, the dispatch of the facade around the `C32` kernels of `fft`).

**The vectorisation report** (`cargo xtask vectorize --check`, local): passes. The record is regenerated (`--write`): the loops of the stages are reported in the functions `stages_c32_by::<false, true>`, `stages_c32_by::<true, true>` and `bit_reverse_quarter` instead of in `Scalar::fft`, so `channelize` and `rfft` list one copy of the stage loops instead of two (16 instead of 22 and 10 instead of 16 loops, the same widths and interleave counts) and `xcorr_fft` both directions (22 instead of 20) at `avx2`, `neon` and `simd128`; every kernel keeps its status.

**The measurement** (D4069): CI run 50624839638 (`nightly.yml`, `measure_only`, `kernels=all`, `levels=all`) on `a669fa74`, compared with step 1 by `cargo xtask results compare <the cycle-results of run 50477900676> <the cycle-results of run 50624839638> --complete`: 3310 records, none new or missing. Values of ours more than 1 % above step 1 (cycles per sample, the model named):

| Platform | Level | Entry | Model | Step 1 → run 50624839638 |
| --- | --- | --- | --- | --- |
| `x86_64` | `avx2` | `xcorr_fft_n512_scalar` | `znver3` | 46.64 → 47.17 (+1.13 %) |
| `x86_64` | `avx2` | `xcorr_fft_n4096_scalar` | `znver3` | 62.62 → 63.28 (+1.06 %) |
| `x86_64` | `avx2` | `channelize_scalar` | `alderlake` | 33.38 → 33.72 (+1.04 %) |
| `x86_64` | `avx2-novec` | `xcorr_fft_n4096_scalar` | `znver3` | 78.97 → 79.78 (+1.03 %) |
| `x86_64` | `avx2-runtime` | `channelize_scalar` | `znver3` | 41.26 → 41.75 (+1.18 %) |
| `x86_64` | `avx2-runtime` | `fft_64` | `znver3`, `alderlake` | 2.08 → 2.11 (+1.40 %), 2.07 → 2.10 (+1.04 %) |
| `x86_64` | `avx2-runtime` | `fft_64_scalar` | `alderlake` | 11.81 → 11.93 (+1.00 %) |
| `x86_64` | `sse2` | `fft_64_scalar` | `skylake` | 16.62 → 16.93 (+1.82 %) |
| `x86_64` | `sse4.2` | `fft_4096_scalar` | `znver2` | 29.72 → 30.10 (+1.28 %) |
| `x86_64-avx512` | `avx512` | `channelize_scalar` | `sapphirerapids` | 29.88 → 30.31 (+1.42 %) |

With the records of `main` (D4067), 36 values of ours were more than 1 % above step 1; now 11; the `_scalar` entries of `xcorr_fft` at `avx2` went from +3.6 % / +3.8 % to +1.1 %. Every other value of ours is within 1 % of step 1 or faster: more than 1 % faster are `fft_64` at `sse2`, `sse4.2`, `avx2` and `avx512` (-1.3 % to -2.1 %), `gauss_noise_q15` at `sse4.2` on `znver2` (-2.1 %), `scramble_c32_b2` and `scramble_c32_b2_dvbs2` at `simd128` (-2.1 %) and `convert_cq15_cs8_scalar`, `convert_cs8_scalar` and `convert_real_rs16_scalar` at `neon` (-1.1 % to -2.4 %). The scalar entries at `scalar-a72` are all within 1 %. No status changes; `cargo xtask check cycles` passes.

The moves of the comparisons: the nine records of D4063 (`fir_interpolate`, `fir_interpolate_short` and `resample` at `simd128`, `avx2`, `sse2` and `sse4.2`) differ from run 50477900676 by the artefact that D4063 fixed, and the run gives the committed records there exactly; every other moved comparison is our own code at another level (`comparison_kind` `own_build`: the `_scalar` entries of `avx2` in the records of `avx2-novec` and `avx2-runtime`, those of `neon` in `neon-novec`, the `fft_64` of `avx2` in `avx2-runtime`), the values above. No foreign opponent moved otherwise.

**Against `main`** (the committed records of `f67f13fa`, which carry the measurement of step 7 (b), D4067): 5422 values of ours, none new or missing; 25 are more than 1 % slower and 34 more than 1 % faster (cycles per sample, the model named). Every value more than 1 % slower than `main` was faster than step 1 in the records of `main` (by 0.2 % to 4.1 %: step 7 (b) put the stages into the one out-of-line `Scalar::fft`, which the shorter transforms gained from, IR1-10) and is now within 1 % of step 1 or faster, apart from three on the list above (`channelize_scalar` at `avx2` on `alderlake`, `fft_64_scalar` at `avx2-runtime` on `alderlake` and at `sse2` on `skylake`). Of the values more than 1 % faster than `main`, the `_scalar` entries of the FFT and of `xcorr_fft` (at `avx2`, `avx2-runtime`, `avx512` on `znver4`, `sse2` and `sse4.2` on `znver2` and `neon` on `cortex-a76`) and `channelize_scalar` at `avx512` were slower than step 1 in the records of `main` (step 7 (b)) and are back at step 1 or within the list above; the `convert` entries at `neon`, `scramble_c32_b2` and `scramble_c32_b2_dvbs2` at `simd128` and `gauss_noise_q15` at `sse4.2` were at step 1 in the records of `main` and are the gains against step 1 named above.

Slower than `main` by more than 1 %:

| Platform | Level | Entry | Model | `main` → run 50624839638 |
| --- | --- | --- | --- | --- |
| `x86_64` | `avx2` | `channelize_scalar` | `alderlake` | 33.15 → 33.72 (+1.73 %) |
| `x86_64` | `avx2-novec` | `channelize_scalar` | `znver3` | 75.33 → 76.44 (+1.46 %) |
| `x86_64` | `avx2-novec` | `fft_64_scalar` | `znver3` | 15.29 → 15.46 (+1.12 %) |
| `x86_64` | `avx2-runtime` | `channelize_scalar` | `alderlake` | 39.28 → 39.98 (+1.80 %) |
| `x86_64` | `avx2-runtime` | `fft_64_scalar` | `alderlake` | 11.78 → 11.93 (+1.25 %) |
| `x86_64` | `avx2-runtime` | `fft_64_scalar` | `znver3` | 12.41 → 12.62 (+1.71 %) |
| `x86_64` | `sse2` | `channelize_scalar` | `skylake` | 55.21 → 55.86 (+1.19 %) |
| `x86_64` | `sse2` | `channelize_scalar` | `znver2` | 61.08 → 61.81 (+1.21 %) |
| `x86_64` | `sse2` | `fft_64_scalar` | `skylake` | 16.09 → 16.93 (+5.18 %) |
| `x86_64` | `sse2` | `fft_64_scalar` | `znver2` | 16.07 → 16.42 (+2.15 %) |
| `x86_64` | `sse4.2` | `channelize_scalar` | `skylake` | 54.74 → 55.56 (+1.49 %) |
| `x86_64` | `sse4.2` | `channelize_scalar` | `znver2` | 59.90 → 60.53 (+1.06 %) |
| `x86_64` | `sse4.2` | `fft_64_scalar` | `skylake` | 14.38 → 15.00 (+4.29 %) |
| `x86_64` | `sse4.2` | `fft_64_scalar` | `znver2` | 15.60 → 15.83 (+1.49 %) |
| `x86_64-avx512` | `avx512` | `fft_4096_scalar` | `sapphirerapids` | 20.38 → 20.62 (+1.16 %) |
| `x86_64-avx512` | `avx512` | `fft_64_scalar` | `sapphirerapids` | 10.05 → 10.22 (+1.70 %) |
| `x86_64-avx512` | `avx512` | `rfft_1024_scalar` | `sapphirerapids` | 8.19 → 8.28 (+1.00 %) |
| `x86_64-avx512` | `avx512` | `xcorr_fft_n4096_scalar` | `sapphirerapids` | 55.32 → 56.40 (+1.95 %) |
| `x86_64-avx512` | `avx512` | `xcorr_fft_n512_scalar` | `sapphirerapids` | 40.67 → 41.39 (+1.77 %) |
| `aarch64` | `neon` | `fft_1024_scalar` | `cortex-a72` | 33.01 → 33.35 (+1.03 %) |
| `aarch64` | `neon` | `fft_4096_scalar` | `cortex-a72` | 37.14 → 37.60 (+1.25 %) |
| `aarch64` | `neon` | `fft_64_scalar` | `cortex-a72` | 21.52 → 22.21 (+3.20 %) |
| `aarch64` | `neon` | `rfft_1024_scalar` | `cortex-a72` | 18.40 → 18.60 (+1.08 %) |
| `aarch64` | `neon-novec` | `fft_64_scalar` | `cortex-a72` | 20.81 → 21.13 (+1.56 %) |
| `aarch64` | `neon-novec` | `fft_64_scalar` | `cortex-a76` | 23.20 → 23.47 (+1.14 %) |

Faster than `main` by more than 1 %:

| Platform | Level | Entry | Model | `main` → run 50624839638 |
| --- | --- | --- | --- | --- |
| `x86_64` | `avx2` | `fft_1024_scalar` | `alderlake` | 19.04 → 18.79 (-1.29 %) |
| `x86_64` | `avx2` | `fft_1024_scalar` | `znver3` | 19.75 → 19.32 (-2.19 %) |
| `x86_64` | `avx2` | `fft_4096_scalar` | `alderlake` | 21.78 → 21.40 (-1.75 %) |
| `x86_64` | `avx2` | `fft_4096_scalar` | `znver3` | 23.50 → 22.89 (-2.61 %) |
| `x86_64` | `avx2` | `rfft_1024_scalar` | `alderlake` | 9.19 → 9.07 (-1.30 %) |
| `x86_64` | `avx2` | `rfft_1024_scalar` | `znver3` | 9.60 → 9.40 (-2.13 %) |
| `x86_64` | `avx2` | `xcorr_fft_n4096_scalar` | `alderlake` | 60.26 → 59.27 (-1.64 %) |
| `x86_64` | `avx2` | `xcorr_fft_n4096_scalar` | `znver3` | 65.00 → 63.28 (-2.63 %) |
| `x86_64` | `avx2` | `xcorr_fft_n512_scalar` | `alderlake` | 45.83 → 45.19 (-1.40 %) |
| `x86_64` | `avx2` | `xcorr_fft_n512_scalar` | `znver3` | 48.31 → 47.17 (-2.37 %) |
| `x86_64` | `avx2-runtime` | `xcorr_fft_n4096_scalar` | `znver3` | 67.22 → 65.75 (-2.19 %) |
| `x86_64` | `avx2-runtime` | `xcorr_fft_n512_scalar` | `znver3` | 50.71 → 49.73 (-1.92 %) |
| `x86_64` | `sse2` | `fft_4096_scalar` | `znver2` | 31.84 → 31.51 (-1.05 %) |
| `x86_64` | `sse4.2` | `fft_4096_scalar` | `znver2` | 30.41 → 30.10 (-1.04 %) |
| `x86_64` | `sse4.2` | `gauss_noise_q15` | `znver2` | 10.12 → 9.90 (-2.14 %) |
| `x86_64-avx512` | `avx512` | `channelize_scalar` | `sapphirerapids` | 30.84 → 30.31 (-1.73 %) |
| `x86_64-avx512` | `avx512` | `channelize_scalar` | `znver4` | 35.72 → 35.31 (-1.16 %) |
| `x86_64-avx512` | `avx512` | `fft_1024_scalar` | `znver4` | 18.25 → 18.00 (-1.35 %) |
| `x86_64-avx512` | `avx512` | `fft_4096_scalar` | `znver4` | 22.39 → 22.00 (-1.74 %) |
| `x86_64-avx512` | `avx512` | `rfft_1024_scalar` | `znver4` | 8.77 → 8.64 (-1.43 %) |
| `x86_64-avx512` | `avx512` | `xcorr_fft_n4096_scalar` | `znver4` | 61.22 → 60.21 (-1.64 %) |
| `x86_64-avx512` | `avx512` | `xcorr_fft_n512_scalar` | `znver4` | 43.57 → 42.96 (-1.42 %) |
| `aarch64` | `neon` | `convert_cq15_cs8_scalar` | `cortex-a72` | 0.54 → 0.53 (-1.58 %) |
| `aarch64` | `neon` | `convert_cq15_cs8_scalar` | `cortex-a76` | 0.53 → 0.53 (-1.58 %) |
| `aarch64` | `neon` | `convert_cs8_scalar` | `cortex-a76` | 1.21 → 1.19 (-1.07 %) |
| `aarch64` | `neon` | `convert_real_rs16_scalar` | `cortex-a72` | 0.68 → 0.67 (-1.68 %) |
| `aarch64` | `neon` | `convert_real_rs16_scalar` | `cortex-a76` | 0.62 → 0.60 (-2.35 %) |
| `aarch64` | `neon` | `fft_1024_scalar` | `cortex-a76` | 34.31 → 33.58 (-2.13 %) |
| `aarch64` | `neon` | `fft_4096_scalar` | `cortex-a76` | 38.68 → 37.56 (-2.88 %) |
| `aarch64` | `neon` | `rfft_1024_scalar` | `cortex-a76` | 16.94 → 16.61 (-1.96 %) |
| `aarch64` | `neon` | `xcorr_fft_n4096_scalar` | `cortex-a76` | 113.12 → 110.47 (-2.34 %) |
| `aarch64` | `neon` | `xcorr_fft_n512_scalar` | `cortex-a76` | 85.56 → 83.86 (-1.99 %) |
| `wasm32` | `simd128` | `scramble_c32_b2` | `znver3` | 1.95 → 1.91 (-2.14 %) |
| `wasm32` | `simd128` | `scramble_c32_b2_dvbs2` | `znver3` | 1.95 → 1.91 (-2.14 %) |

**The cost** (cycles plus mispredictions times the penalty; information only, the judged number is the cycle ratio, [performance.md](../performance.md)): against step 1 the cost of ours moved by more than 1 % in records that are not on the list above: `sse2` `channelize_scalar` +8.75 % (`skylake`) and +6.62 % (`znver2`), `sse2` `fft_64_scalar` +3.23 % / +1.80 %, `sse2` `resample_real_scalar` +2.66 % / +2.42 %, `avx2` `duc` +2.63 % (`alderlake`) / +1.64 %, `avx2` `add_real_q15_scalar` +2.58 % (`alderlake`), `avx2` `add_cq15` +2.35 % (`alderlake`), `sse4.2` `fir_decimate_scalar` +1.74 % / +1.38 %, `avx2` `noise_blank` and `noise_blank_scalar` +1.6 % (`alderlake`), `avx2` `mul_real_scalar` +1.50 % (`alderlake`), and below +1.3 % `xcorr_fft_n512_scalar` and `xcorr_fft_n4096_scalar` at `avx2` on `znver3`, `fft_4096_scalar` at `sse4.2` on `znver2`, `add_real_q15_scalar` at `sse2` and `sse4.2`, `convert_cq15_cu8`, `convert_real_rs16` and `stereo_matrix_cq15` at `avx2`, `ddc_scalar` and `rfft_1024` at `sse4.2` on `skylake`; lower by more than 1 % are among others `convert_out_cu8_scalar` and `convert_out_real_ru8_scalar` at `avx2` (-3.9 % to -10.4 %) and `fir_interpolate_real_q15` and `resample_real_q15` at `sse4.2` (-9.1 % to -12.9 %).

**Why run 50624839638 is red.** Its job `measure_nightly / results` fails only at the step `results compare` against the committed records (54 records differ by more than 1 %, 45 of them in the cost), as every measurement run does whose records differ from those of `main` and are then merged; `check cycles` passes, every partition is uploaded and the artifact `cycle-results` is complete. The committed records of this step are byte-identical to that artifact.

**Why 11 values stay above 1 %.** Local measurements with the units of `llvm-mca` (`SDRK_MCA_DEBUG=1`, the same figures as CI) show code generation, not a lost inlining: at `avx2` the main loop of the inverse triple stages of `xcorr_fft_n512_scalar` takes 49.64 cycles per iteration as a function of its own and took 48.15 inlined into `xcorr_fft` at step 1 (220 against 216 instructions, more loads of slice pointers from the stack; the forward stages, out of line in both, take the same 49.64); at `sse2` `fft_64_scalar` spends 1.3 % more in the stage function and 6 % more in the bit reversal than at step 1, both out of line in both, now compiled as exported functions (`#[inline(never)]` makes the instantiations external, step 1 had them local to the binary). `fft_64` at `avx2-runtime` is unchanged since step 7 (b) (D4067): its 64-point kernel is the same code, the dispatch of the facade around it is compiled differently. Tried and not taken: `#[inline(always)]` on `Scalar::fft` without the other attributes gives the inlining structure of step 1 at `avx2` and `scalar-a72` (the inverse stages inline in `xcorr_fft` again) but other registers: `xcorr_fft_n512_scalar` 47.62 / 45.46 and `xcorr_fft_n4096_scalar` 64.09 / 59.73 at `avx2`, worse than above; `#[inline(never)]` without `#[inline]` on `Scalar::fft` gives the same exported functions. The code of step 1 itself comes back only with a second instantiation of `Scalar::fft` in the binary (D4067: the block over `Scalar`), a remedy of the harness that steers the inliner for the measurement and not for a program with one instantiation. The maintainer decides (IR1-10).

### Step 8: the SIMD crate by architecture (2026-12-20)

The maintainer's orders of 2026-12-19 and 2026-12-20, verbatim "mach danach selbstständig weiter bis R1 fertig ist" and "ja, so machen und #318 mergen" (D4101). **Status: merged** (pull request #319).

**The layout.** `src/generic/` holds the code written against the `Simd` trait of `fearless_simd`: every kernel file of the crate as it was (`git mv`, 32 files with `fft/` and `equalize/eq.rs`), without its modules of one architecture, which went to `src/x86/` (21 files), `src/aarch64/` (20) and `src/wasm32/` (15), one file per kernel per folder with the kernel's name, the FFT in `fft/` below each folder. `lib.rs`, `level.rs` and `util.rs` stay at the top. `lib.rs` declares `x86` under `cfg(target_arch = "x86_64")`, `aarch64` under `cfg(target_arch = "aarch64")` and `wasm32` under `cfg(all(target_arch = "wasm32", target_feature = "simd128"))`, the `cfg` that every one of the moved modules had; the further attributes of a module (`#[allow(unsafe_code)]`, `cfg(feature = "nco-tables")`, the `cfg_attr` of `wasm_q15`) are on the declaration of its file in the `mod.rs` of the folder, its outer documentation is the inner documentation of the file. The modules that stay in `generic/` are those of several architectures (`biquad::int`, `fir::prog`, `fft::q15::radix4`, `math::split_scalar`), the modules without an architecture (`fft::c32::{tables, grid, sized}`) and the unit tests (also those under the `cfg` of one architecture, `biquad::tests`, `fir::tests`). The moves, the modules of one architecture into the folders:

| Before | After |
| --- | --- |
| `src/agc.rs`, module `kept_asm` | `src/aarch64/agc.rs` |
| `src/am_mod.rs`, module `x86` | `src/x86/am_mod.rs` |
| `src/am_mod.rs`, module `neon` | `src/aarch64/am_mod.rs` |
| `src/am_mod.rs`, module `wasm` | `src/wasm32/am_mod.rs` |
| `src/biquad.rs`, module `f32_neon` | `src/aarch64/biquad.rs` |
| `src/biquad.rs`, module `sse2_int` | `src/x86/biquad.rs` |
| `src/channelize.rs`, module `x86` | `src/x86/channelize.rs` |
| `src/convert.rs`, module `x86` | `src/x86/convert.rs` |
| `src/convert.rs`, module `arm` | `src/aarch64/convert.rs` |
| `src/convert.rs`, module `wasm` | `src/wasm32/convert.rs` |
| `src/convert_out.rs`, module `x86` | `src/x86/convert_out.rs` |
| `src/convert_out.rs`, module `arm` | `src/aarch64/convert_out.rs` |
| `src/convert_out.rs`, module `wasm` | `src/wasm32/convert_out.rs` |
| `src/demod.rs`, module `x86` | `src/x86/demod.rs` |
| `src/demod.rs`, module `neon` | `src/aarch64/demod.rs` |
| `src/dot.rs`, module `x86` | `src/x86/dot.rs` |
| `src/dot.rs`, module `neon` | `src/aarch64/dot.rs` |
| `src/dot.rs`, module `wasm` | `src/wasm32/dot.rs` |
| `src/equalize.rs`, module `x86` | `src/x86/equalize.rs` |
| `src/equalize.rs`, module `neon` | `src/aarch64/equalize.rs` |
| `src/fft/c32.rs`, module `x86` | `src/x86/fft/c32.rs` |
| `src/fft/c32.rs`, module `neon` | `src/aarch64/fft/c32.rs` |
| `src/fft/q15.rs`, module `x86` | `src/x86/fft/q15.rs` |
| `src/fft/q15.rs`, module `wasm` | `src/wasm32/fft/q15.rs` |
| `src/fft/q15.rs`, module `neon` | `src/aarch64/fft/q15.rs` |
| `src/fft/real.rs`, module `x86` | `src/x86/fft/real.rs` |
| `src/math.rs`, module `zip_neon` | `src/aarch64/math.rs`, module `zip_neon` |
| `src/math.rs`, module `x86` | `src/x86/math.rs` |
| `src/math.rs`, module `neon` | `src/aarch64/math.rs` |
| `src/math.rs`, module `wasm` | `src/wasm32/math.rs` |
| `src/math.rs`, module `split_x86` | `src/x86/math.rs`, module `split_x86` |
| `src/math.rs`, module `split_neon` | `src/aarch64/math.rs`, module `split_neon` |
| `src/math.rs`, module `split_wasm` | `src/wasm32/math.rs`, module `split_wasm` |
| `src/math.rs`, module `osc_x86` | `src/x86/math.rs`, module `osc_x86` |
| `src/math.rs`, module `osc_neon` | `src/aarch64/math.rs`, module `osc_neon` |
| `src/math.rs`, module `osc_wasm` | `src/wasm32/math.rs`, module `osc_wasm` |
| `src/mix.rs`, module `x86` | `src/x86/mix.rs` |
| `src/mix.rs`, module `neon` | `src/aarch64/mix.rs` |
| `src/mix.rs`, module `x86_q15` | `src/x86/mix.rs`, module `x86_q15` |
| `src/mix.rs`, module `neon_q15` | `src/aarch64/mix.rs`, module `neon_q15` |
| `src/mix.rs`, module `wasm_q15` | `src/wasm32/mix.rs` |
| `src/modulate.rs`, module `x86` | `src/x86/modulate.rs` |
| `src/modulate.rs`, module `neon` | `src/aarch64/modulate.rs` |
| `src/modulate.rs`, module `wasm` | `src/wasm32/modulate.rs` |
| `src/noise.rs`, module `x86` | `src/x86/noise.rs` |
| `src/noise.rs`, module `neon` | `src/aarch64/noise.rs` |
| `src/noise.rs`, module `wasm` | `src/wasm32/noise.rs` |
| `src/qam.rs`, module `x86` | `src/x86/qam.rs` |
| `src/qam.rs`, module `neon` | `src/aarch64/qam.rs` |
| `src/qam.rs`, module `wasm` | `src/wasm32/qam.rs` |
| `src/scale.rs`, module `x86` | `src/x86/scale.rs` |
| `src/scale.rs`, module `neon` | `src/aarch64/scale.rs` |
| `src/scale.rs`, module `wasm` | `src/wasm32/scale.rs` |
| `src/scramble.rs`, module `x86` | `src/x86/scramble.rs` |
| `src/scramble.rs`, module `neon` | `src/aarch64/scramble.rs` |
| `src/scramble.rs`, module `wasm` | `src/wasm32/scramble.rs` |
| `src/spectrum.rs`, module `x86` | `src/x86/spectrum.rs` |
| `src/spectrum.rs`, module `neon` | `src/aarch64/spectrum.rs` |
| `src/spectrum.rs`, module `wasm` | `src/wasm32/spectrum.rs` |
| `src/stereo.rs`, module `x86` | `src/x86/stereo.rs` |
| `src/stereo.rs`, module `neon` | `src/aarch64/stereo.rs` |
| `src/stereo.rs`, module `wasm` | `src/wasm32/stereo.rs` |
| `src/table.rs`, module `x86` | `src/x86/table.rs` |
| `src/table.rs`, module `neon` | `src/aarch64/table.rs` |
| `src/table.rs`, module `wasm` | `src/wasm32/table.rs` |

**What the move needs, and nothing else.** No code of a function changes. The paths change: the generic code names a path by its full path (`x86::am_c32_avx2(…)` is `crate::x86::am_mod::am_c32_avx2(…)`), the paths name the shared items of their kernel by `crate::generic::<kernel>::…` instead of `super::…`, and the paths of one kernel file to the modules of another (`crate::table::x86::…`, `crate::mix::neon::Ld2`) are `crate::x86::table::…` and `crate::aarch64::mix::Ld2`. The items, fields and methods that a moved module used from its parent were visible to it as a child; they are `pub(crate)` now, and the `pub(super)` items of the moved modules are `pub(crate)` (the list is the diff: constants, helper functions, the fields of `scramble::Plan`, `noise::{Lanes, Q15Shift}`, `dot::Partial` and `spectrum::Split`, among others). The `macro_rules!` of a kernel file that a moved module invokes (`blocks!`, `pairs!`, `steps!`, `window_steps!`, `blocks3!`, `blocks3m!`, `whole_int!`, `whole_deint!`, `method!`) reached it by the textual scope of the file; each is exported to the crate with `pub(crate) use` under the `cfg` of its users and imported where it is invoked. The public modules `sign` and `xcorr` keep their paths: `pub use generic::{sign, xcorr}` at the crate root. Comments that named a moved module (`x86::InLane`) name its new path. `level.rs` describes the places (the rules for level-specific code), and `docs/backends.md`, `docs/architecture.md` and `docs/kernels.md` follow.

**The tests.** The number and the names of the integration tests are unchanged. The unit tests of the kernel files moved with their files: `<kernel>::tests::…` is `generic::<kernel>::tests::…` (`fft::c32::tests::…` is `generic::fft::c32::tests::…`); those of `level.rs` and `util.rs` keep their names. No test is changed.

**The machine code** (local, against `3b48c08b`, the code of step 7 (d)). The crate itself, built as the measurement builds it (release, one codegen unit, without link-time optimisation, `--emit=asm`) with the static tables at `sse2`, `sse4.2` (`x86-64-v2`), `avx2` (`x86-64-v3`), `avx512` (`sapphirerapids`), run-time detection (`std`), `neon` and `simd128`, and without the tables at `sse2`, `neon` and `simd128`: every function the same instruction for instruction (104 to 385 functions per build), apart from symbol names, the numbering of labels and the order of functions; the panic locations carry the new file names. The generic kernels (over their storage) are compiled in the program that instantiates them, so the same comparison ran on the integration tests `fir`, `fir_blocked`, `fir_real`, `biquad`, `halfband`, `channelize`, `equalize`, `xcorr`, `agc`, `mix`, `rx`, `fft`, `rfft`, `spectrum_mag`, `noise`, `fm_mod_paths` and `dot` at `avx2` and `neon`: the same code, apart from the `fir` family: at `avx2` one `incq` two instructions earlier in `<Simd as Fir<C32>>::fir`, at `neon` two 16-byte stack slots exchanged in `fir` `C32`, `fir_decimate` `C32`, `resample` `C32` and `Q15` and `resample_real` `f32` (the same instructions and loads otherwise). The source of those functions is unchanged; the order the compiler meets the items in follows the module tree. Since the code differs there, the step takes the full CI measurement of its row: CI run 50665961806 (`nightly.yml`, `measure_only`, `kernels=all`, `levels=all`) on `1910918a`, compared with the committed records of `main` (step 7 (d), CI run 50624839638, D4069, D4100) by `cargo xtask results compare benches/results/cycles <the cycle-results of run 50665961806> --complete`: no record new or missing, none differs by more than 1 % on a model in cycles, the acceptance of step 10 holds; 17 records move by more than 1 % in the cost only (cycles plus mispredictions times the penalty, information), among ours `fft_64_scalar` at `avx2` +2.20 % / +1.51 %, `resample_scalar` and `resample_real_q15_scalar` at `sse2` +1.6 % to +2.2 %, `channelize_scalar` and `fft_64_scalar` at `sse2` and `fir_decimate_scalar` and `ddc_scalar` at `sse4.2` -1.0 % to -3.9 % (code of the scalar crate, which the step does not touch). The records stay as they are.

### Step 9: the facade `sdrk` (2026-12-20)

The maintainer's order of 2026-12-19, verbatim "mach danach selbstständig weiter bis R1 fertig ist" (D4102, under D4056 and D4057). **Status: merged** (pull request #322).

**The crate.** `crates/sdrk`, package `sdrk`, layer `facade`, `no_std`, `forbid(unsafe_code)`, published; its `src/lib.rs` has re-exports only, no item of its own. What it gives, by feature:

| Feature | Path | Crate | Notes |
| --- | --- | --- | --- |
| — | `sdrk::*` | `sdrk-kernels` | `pub use sdrk_kernels::*`: `Sdrk` (name kept, D4057), `Scalar`, `kernels`, `num`, `fused`, the sample types, `backend_for`, `SIMD_BACKEND` |
| — | `sdrk::io` | `sdrk-io` | |
| `simd` (default) | — | — | `sdrk-kernels/simd` (D4056) |
| `relaxed-simd` | — | — | `sdrk-kernels/relaxed-simd` |
| `std` | — | — | `sdrk-kernels/std`, and `sdrk-blocks?/std`, `sdrk-testkit?/std`, `sdrk-io-virtual?/std` |
| `blocks` | `sdrk::blocks`, `sdrk::proto` | `sdrk-blocks`, `sdrk-proto` | |
| `pipeline` | `sdrk::pipeline` | `sdrk-pipeline` | enables `blocks`; the pipeline with its default features (YAML) |
| `files` | `sdrk::io_files` | `sdrk-io-files` | |
| `rtlsdr` | `sdrk::io_rtlsdr` | `sdrk-io-rtlsdr` | |
| `hackrf` | `sdrk::io_hackrf` | `sdrk-io-hackrf` | |
| `testkit` | `sdrk::testkit` | `sdrk-testkit` | |
| `virtual` | `sdrk::io_virtual` | `sdrk-io-virtual` | enables `testkit` |

Every module is the crate's name without the prefix `sdrk-`; `virtual` is a keyword of Rust and cannot name a module. The facade depends on `sdrk-kernels` without its default features, so `simd` is its own switch; with `blocks` or `pipeline` the kernels take the SIMD paths anyway, because `sdrk-blocks` and `sdrk-pipeline` depend on `sdrk-kernels` with its default features, as before (D4102).

**The users.** The examples (`fm-receiver`, `fm-transmitter`, with `pipeline` and `files`; their tests with `testkit` and `std`), `sdrk-system-tests` (`std`, `pipeline`, `files`, `virtual`) and `sdrk-js` (`std`, `blocks`, `files`; its tests with `testkit` and `std`) depend on the facade instead of the crates below it, and their paths follow: `sdrk_kernels::` → `sdrk::`, `sdrk_io::` → `sdrk::io::`, `sdrk_blocks::` → `sdrk::blocks::`, `sdrk_proto::` → `sdrk::proto::`, `sdrk_pipeline::` → `sdrk::pipeline::`, `sdrk_io_files::` → `sdrk::io_files::`, `sdrk_testkit::` → `sdrk::testkit::`, `sdrk_io_virtual::` → `sdrk::io_virtual::`. `sdrk-js` keeps its own dependency on `sdrk-pipeline` without default features and its paths `sdrk_pipeline::`, so its WebAssembly modules stay without YAML (the facade's `pipeline` brings YAML, which the examples need; a feature `yaml` of the facade would be a feature beyond the plan). `sdrk-suite` stays a dev-dependency of `sdrk-js` of its own (it is not part of the facade). The crates the facade pulls in for these users are the crates they used before, with the same features, so every program builds the same code; no test changes its checks, no test is added, removed or renamed outside `xtask`.

**The checks.** `tools/xtask/src/layers.rs` has the layer `facade` again: it may use every library layer but `suite` (`io`, `core`, `kernels-scalar`, `kernels-simd`, `kernels`, `proto`, `blocks`, `pipeline`, `io-impl`, `testkit`, `io-virtual`), only `app` may use it, it is heap-free and `std` is forbidden in its source; the old layer names `device`, `backend`, `driver` and `testing` stay unknown. `cargo xtask bare-metal` builds `sdrk` with its default features for `thumbv7em-none-eabihf`, besides every heap-free crate, `sdrk` included, without default features. The new `cargo xtask features` builds `sdrk` on the host with each of its ten features alone (`--no-default-features --features <f>`), without features and with the default features; it runs in `cargo xtask test-all` and in the CI job `build_x64_linux`. The clippy runs of the job `check` for `wasm32-wasip1` and `thumbv7em-none-eabihf` include `-p sdrk`. New tests of `xtask`: `the_facade_uses_every_library_layer_but_the_suite`, `the_facade_and_its_features_are_found`; `heap_free_layers` checks the facade too.

**The documents.** `CONTRIBUTING.md`: R1 names `cargo xtask features`, R2 says that only the choice of path (`sdrk-kernels`) knows the backends and that the facade re-exports, R3 names `sdrk-testkit`, `sdrk-io-virtual` (by default) and the facade (its default features), the versioning unchanged (the maintainer removed the 1.0 intention of `sdrk-io` from CONTRIBUTING.md on 2026-12-20, #321: CONTRIBUTING.md holds no plans), and the publishing order of the 14 published crates (`sdrk-io`, `sdrk-core`, `sdrk-kernels-scalar`, `sdrk-kernels-simd`, `sdrk-kernels`, `sdrk-proto`, `sdrk-blocks`, `sdrk-io-files`, `sdrk-pipeline`, `sdrk-testkit`, `sdrk-io-virtual`, `sdrk-io-rtlsdr`, `sdrk-io-hackrf`, `sdrk`). `docs/architecture.md`: the layer table with the row `facade` and the column "Published", a paragraph on the facade, principle 4 and the automatic checks. `README.md` and `examples/README.md` show the facade's paths and the one dependency; `docs/testing.md` names the new step of `build_x64_linux`. The first line of the crate documentation of `sdrk-kernels` calls it the kernels, not the facade.

**No measurement.** No kernel, no code of a library crate below the facade and no record changes; step 10 measures the tree after this step.

### Step 10: the final measurement (2026-12-21)

The maintainer's order of 2026-12-19, verbatim "mach danach selbstständig weiter bis R1 fertig ist" (D4103). **Status: merged** (pull request #323). No code changes in this step; it measures the tree after step 9 and replaces the records of `main` with that run.

**The run.** CI run 50703702313 (`nightly.yml`, `measure_only`, `kernels=all`, `levels=all`, 4 partitions per level) on `4e37b71f`, the head of `main` after step 9: the 40 partitions, the `reproduction` job and the `llvm_mca` job succeeded, the job `results` merged the partitions and its `results compare` against the committed records of `main` passed (so the run is green, unlike those of steps 1 and 7 (d)). The committed records of this step are byte-identical to its artifact `cycle-results`.

**Against step 1** (`cargo xtask results compare <the cycle-results of run 50477900676> <the cycle-results of run 50703702313> --complete`): 3310 records, none new or missing. The values of ours more than 1 % above step 1 are exactly the 11 values accepted in D4100, at the figures of step 7 (d) (cycles per sample, the model named):

| Platform | Level | Entry | Model | Step 1 → run 50703702313 | Change |
| --- | --- | --- | --- | --- | ---: |
| `x86_64` | `avx2` | `channelize_scalar` | `alderlake` | 33.3759 → 33.7230 | +1.04 % |
| `x86_64` | `avx2` | `xcorr_fft_n4096_scalar` | `znver3` | 62.6185 → 63.2838 | +1.06 % |
| `x86_64` | `avx2` | `xcorr_fft_n512_scalar` | `znver3` | 46.6391 → 47.1681 | +1.13 % |
| `x86_64` | `avx2-novec` | `xcorr_fft_n4096_scalar` | `znver3` | 78.9689 → 79.7827 | +1.03 % |
| `x86_64` | `avx2-runtime` | `channelize_scalar` | `znver3` | 41.2596 → 41.7467 | +1.18 % |
| `x86_64` | `avx2-runtime` | `fft_64` | `alderlake` | 2.0745 → 2.0961 | +1.04 % |
| `x86_64` | `avx2-runtime` | `fft_64` | `znver3` | 2.0774 → 2.1065 | +1.40 % |
| `x86_64` | `avx2-runtime` | `fft_64_scalar` | `alderlake` | 11.8082 → 11.9267 | +1.00 % |
| `x86_64` | `sse2` | `fft_64_scalar` | `skylake` | 16.6221 → 16.9253 | +1.82 % |
| `x86_64` | `sse4.2` | `fft_4096_scalar` | `znver2` | 29.7153 → 30.0955 | +1.28 % |
| `x86_64-avx512` | `avx512` | `channelize_scalar` | `sapphirerapids` | 29.8823 → 30.3079 | +1.42 % |

No other value of ours is more than 1 % above step 1 on any model of any level, so this step has nothing to fix. 16 values of ours are more than 1 % faster than step 1, the same as at step 7 (d): `fft_64` at `sse2`, `sse4.2`, `avx2` and `avx512` (-1.25 % to -2.12 %), `gauss_noise_q15` at `sse4.2` on `znver2` (-2.14 %), `scramble_c32_b2` and `scramble_c32_b2_dvbs2` at `simd128` (-2.14 %) and `convert_cq15_cs8_scalar`, `convert_cs8_scalar` and `convert_real_rs16_scalar` at `neon` (-1.07 % to -2.35 %). The 24 comparisons that moved by more than 1 % are those of step 7 (d): the nine records of D4063 (`fir_interpolate`, `fir_interpolate_short` and `resample` at `simd128`, `avx2`, `sse2` and `sse4.2`, the artefact of the harness at step 1) and our own code at another level (`own_build`: the `_scalar` entries of `avx2` in the records of `avx2-novec` and `avx2-runtime`, those of `neon` in `neon-novec`, the `fft_64` of `avx2` in `avx2-runtime`). The cost (cycles plus mispredictions times the penalty, information) moves by more than 1 % in 55 records (59 at step 7 (d); the difference is the 17 records whose cost moved between the runs of steps 7 (d) and 8). The list of every value that moved by more than 1 % either way is in the pull request.

**No verdict worse.** `cargo xtask check cycles` on the records of step 1 and on those of this run gives the same findings: the same 3 waivers, 10 trades and 4 warnings, 0 failed; the only changed lines are figures (the warning of `fft_64` at `avx2-runtime`, already a warning at step 1, 1.101 / 1.10 → 1.12 / 1.11, and the figures of the `above 0.80` information of five `convert` entries, the same entries and levels).

**Against `main`** (`cargo xtask results compare benches/results/cycles <the cycle-results of run 50703702313> --complete`, the records of step 7 (d), CI run 50624839638): no record differs by more than 1 % on a model in cycles; the 5422 values of ours move by -0.30 % to +0.10 %. 17 records move by more than 1 % in the cost only, the same 17 as in the run of step 8 (CI run 50665961806), from which this run differs by at most 0.005 % in any value of ours and in no cost by more than 1 %. The SNR of ours differs in eight entries at `avx2-runtime` (`dot_real` 131.41 → 135.00 dB, above its comparison of 131.41 dB; the others by less than 0.4 dB), as it differed at that level between the records of step 1 and of step 7 (d) (three of the eight are back at the figures of step 1); every other SNR is that of `main`, and `cargo xtask check cycles` has no finding on any of them. The records are replaced by this run where they differ (`aarch64.json`, `wasm32.json`, `x86_64.json`; `x86_64-avx512.json` is the same), the cycle tables of `docs/performance.md` regenerated (`python3 benches/cycle_tables.py`, `--check` passes), and the overview page built from them passes `benches/verify_cycles_page.py --doc` with 0 differences.

**The vectorisation report** (`cargo xtask vectorize --check`, local on `4e37b71f`): passes against the committed record (that of step 7 (d)). Against the record of step 1 every kernel at `avx2`, `neon` and `simd128` keeps its status (333 kernels and levels); the differences are those of steps 7 (c) and 7 (d): the stage loops of the scalar FFT reported once, in the stage functions (`channelize` `C32`, `rfft` and `xcorr_fft` `C32` at the three levels, the same widths and interleave counts), and `convert_out` `CQ15` at `simd128` with 21 instead of 33 loops (the same three vectorised loops).

**The wasm modules** (`cargo xtask wasm-pkg --relaxed`), step 1 (`74d8d827`) → step 10 (`4e37b71f`), in bytes:

| Module | Local, after `wasm-opt -O3` (version 120) | CI job `test_wasm_web`, without `wasm-opt` (runs 50470209452 and 50697852245) |
| --- | --- | --- |
| `sdrk_simd.wasm` | 3291533 → 3284201 (-0.22 %) | 3938194 → 3931628 (-0.17 %) |
| `sdrk_scalar.wasm` | 2420571 → 2422197 (+0.07 %) | 3079542 → 3081826 (+0.07 %) |
| `sdrk_relaxed.wasm` | 3290300 → 3282950 (-0.22 %) | 3936267 → 3930948 (-0.14 %) |

The `wasm-opt` of the CI runner rejects the modules (`error parsing wasm`) at both heads and the job keeps the unoptimised ones; the job of run 50697852245 (pull request of step 9, `9e1c58f5`) built the same tree as `4e37b71f`. There is no size limit (D4021). The cause, found after the round: the runner's apt binaryen is version 108, which cannot parse the modules; since D4105 the jobs use the pinned binaryen release and fail if `wasm-opt` fails.

**Not part of the run.** No Cortex-M4 counts (D4062).

### Step 11: the review (2026-12-21)

The maintainer's order of 2026-12-19, verbatim "mach danach selbstständig weiter bis R1 fertig ist" (D4104). **Status: implemented, awaiting the merge by the maintainer.** An independent review of the whole round (rule 37) on `main` `c912d14f`, against the tree before the round (`74d8d827`) and the pull requests #307, #308, #310, #311 to #319, #321, #322 and #323.

**Verdict: the round meets its goal; no blocker.** No test is gamed, no reference re-pointed, no alias, deprecated name or compatibility shim was added, and no check, gate, test or threshold was loosened. The acceptance of every step 1 to 10 is met or was accepted by the maintainer (the 11 values of IR1-10, D4100). No binary file was added; no stale crate name or path is left outside the history files. Three findings should be fixed and four are notes; this pull request fixes all seven:

| # | Severity | Finding | Fix |
| --- | --- | --- | --- |
| 1 | should fix | The layer table of `tools/xtask/src/layers.rs` let `blocks` and `pipeline` use `kernels-simd`, while the decided table of [The layers in the manifest](#the-layers-in-the-manifest) and R2 of `CONTRIBUTING.md` reach the backends through `sdrk-kernels` only (no crate had such an edge; the rank of before the round, carried over by step 5). The reverse: the code forbids `pipeline` → `io-impl`, which the table allows for `sdrk-io-files`; neither difference was recorded. `docs/architecture.md` copied the code | `blocks` and `pipeline` may no longer use `kernels-simd`: a unit test and a negative test (`layers_rejects_blocks_and_pipeline_depending_on_the_simd_crate`: either crate on the SIMD crate fails, both through `sdrk-kernels` pass). `pipeline` keeps no edge to `io-impl`, the stricter rule (D4104): it does not use `sdrk-io-files`, and a rule on layers cannot allow one crate of a layer. `docs/architecture.md` states both |
| 2 | should fix | New code comments of the round named decision numbers and milestones (D4066, D4069, IR1-10, "R1 step 7"), and the new copy of `not_finite` cited D603, against [Method](#method) and point 4 of [What the documents' restructure needs](#what-the-documents-restructure-needs) | the comments in `sdrk-kernels-scalar` (`fft.rs`, `costas.rs`), `sdrk-core` (`num.rs`) and the tests of `sdrk-blocks`, `sdrk-kernels-simd` and `sdrk-kernels` say the same without the numbers |
| 3 | should fix | Two crates were called "the facade": since step 9 the facade is `sdrk`, but current documents and comments still used it for `sdrk-kernels`, some falsely (the static tables are enabled by `sdrk-kernels`, not by `sdrk`; "only the facade may depend on a backend" in two manifests) | `docs/backends.md`, `blocks.md`, `kernels.md`, `testing.md`, `wasm.md`, `performance.md`, `pipeline.md`, `tests/golden/README.md`, `.github/workflows/tree.yml`, the crate documentation of `sdrk-blocks`, `sdrk-kernels` and `sdrk-kernels-simd` and the manifests of `sdrk-kernels`, `sdrk-kernels-simd`, `sdrk-pipeline`, `sdrk-suite` and `benches/kernels` say `Sdrk`, "the choice of path" or `sdrk-kernels` where they mean that crate, and "the facade" only for `sdrk`. The comments of the bench harness and the suite that call a kernel "through the facade" stay: the call goes through `Sdrk`, which the facade re-exports as `sdrk::Sdrk`; the test file `sdrk-kernels/tests/facade.rs` keeps its name |
| 4 | note | The status of steps 8, 9 and 10 still read "implemented, awaiting review and the merge", and the status of the round and its row in [README.md](README.md) did not say that steps 1 to 10 are merged | the statuses name their pull requests; the round is done, pending the merge of this step |
| 5 | note | Step 2 had no progress section | [Step 2](#step-2-the-layer-in-the-manifest-2026-12-19) above |
| 6 | note | [Decisions and items](#decisions-and-items) said that no item of the round enters `open-items.md`, but IR1-10 has a row there (closed by D4100) | the sentence names the answered items IR1-1 to IR1-9 and the row of IR1-10 as its record |
| 7 | note | `docs/architecture.md` and the documentation of `Layer::may_depend_on` left out the layer `facade` among the users of `proto` (the feature `blocks` re-exports `sdrk-proto`), and the documentation of `StdPolicy::Forbidden` named the old layer `device` | both name the layers of the table |

The fixes change no code that runs in a library: the layer check is stricter, and every other change is a comment or a document, so no measurement belongs to this step. `cargo xtask check` (with `layers`), the tests of `xtask`, `cargo clippy --workspace --all-targets --all-features -- -D warnings` and `cargo fmt --all -- --check` pass.

## Decisions and items

Decisions D4050 to D4069 and, since those are used up, D4100 to D4129 (D4100) are reserved for the round. D4050 (2026-12-18) records the maintainer's go for the plan and the five answers. D4051 to D4061 (2026-12-19) record the maintainer's answers to this specification: the go for the implementation (D4051), the items IR1-1 to IR1-9 (D4052 to D4058), step 9 of the first draft removed (D4059), IO18-2 parked (D4060) and the wording of rule 26 (D4061). D4062 (2026-12-19) leaves the Cortex-M4 counts out of step 10; D4063 (2026-12-19) records the cause and the fix of the nine comparison records of step 1; D4064 (step 3) removes the facade features `fft-tables` and `nco-tables` and carries the amended notes of D13, D3773 and D4000. D4065 (step 7 (a)) gives the shared math of the kernels its home in `sdrk_core::num`. D4066 (step 7 (b)) gives `xcorr_fft` and `correlate` the FFT of the chosen level for `H` and carries the amended notes of D2602 and D2612; D4067 (history) records its measurement. D4068 (step 7 (c)) records how the scalar crate takes its tests and examples and why the users of `Scalar` change their path in that step. D4069 (step 7 (d)) records the `#[inline]` audit, the out-of-line stages of the scalar `C32` FFT, the copy of `not_finite` in the scalar crate and the measurement of step 7 (d); with it the first range is used up. D4100 (2026-12-20) records the maintainer's decision on IR1-10 and the second range; D4101 (step 8) the layout of `sdrk-kernels-simd` by architecture; D4102 (step 9) the facade `sdrk`, its modules and features; D4103 (step 10) the final measurement; D4104 (step 11) the layer rules of `blocks` and `pipeline` after the review. D4105 (after the round) pins the `wasm-opt` of CI. The others are taken as the steps need them (the layer table, the amended notes of D4000 and D2602, the measurements of steps 1, 7 (d) and 10).

Items of the round, all decided (2026-12-18 and 2026-12-19). The maintainer answered a numbered list of the questions; the answers, verbatim: "2: lösung a!" ("2: option a!"), "3 wie SIMD-Kernels! merke" ("3 like the SIMD kernels! remember it"), "4b, die FFT der gewählten Stufe auch für H" ("4b, the FFT of the chosen level for H too"), "erst Schritt 9 abwarten, Blöcke später" ("wait for step 9 first, the blocks later"), "ja, Schritt 9 raus aus R1, eigene Runde DAVOR" ("yes, step 9 out of R1, a round of its own BEFORE it") and "alles a, Entscheidungen in #301 einarbeiten und mergen" ("everything a, work the decisions into #301 and merge"). None of these answered items (IR1-1 to IR1-9) enters [open-items.md](../open-items.md); IR1-10, which the implementation found in step 7 (b), had a row there until the maintainer closed it (D4100), and the row stays as its record.

| Item | Question | Decision |
| --- | --- | --- |
| IR1-1 | The assignment of the test kit's modules (the table of the split), in particular `golden` (a reader of our golden files) in the published `sdrk-testkit` | decided 2026-12-19 (D4052; "2: lösung a!", "alles a"): as in the table: the modules useful to users go to `sdrk-testkit`, the rest to `sdrk-suite`; `golden` stays in `sdrk-testkit` (feature `std`), since the tests of `sdrk-proto` and `sdrk-blocks` need it and cannot take `sdrk-suite` |
| IR1-2 | The access interface of the states: which states, which methods | decided 2026-12-19 (D4053; "3 wie SIMD-Kernels! merke"): the scalar crate reaches the shared states exactly like the SIMD crate today: public accessor methods on the state types of `sdrk-core` (`parts_mut()`, `inner_mut()`), documented "for kernel implementations in backend crates", the missing ones added in the same pattern; the fields stay private; not `#[doc(hidden)]`; the list recorded in step 7 (a) |
| IR1-3 | `correlate` and `xcorr`: the FFT of the chosen level or the scalar FFT for `H` | decided 2026-12-19 (D4054; "4b, die FFT der gewählten Stufe auch für H"): the FFT of the chosen level, the same FFT as at run time, one FFT for the whole block; the constructor takes the FFT; the tests that pinned "`H` is the scalar FFT on every backend" become "`H` is the FFT of this level" (a redefinition, not a loosening); D2602 amended when implemented; its own sub-step 7 (b); the golden accuracy measured again |
| IR1-4 | Dispatch once per block call (the blocks generic over the level token) | decided 2026-12-19 (D4055; "erst Schritt 9 abwarten, Blöcke später", "alles a"): a later round, not R1 |
| IR1-5 | The opponents of the new SIMD entries `ddc`, `duc`, `fm_demod` | moot (D4055): done by round O18 before R1 (D4070, D4071) |
| IR1-6 | The default features of the facade `sdrk` | decided 2026-12-19 (D4056; "alles a"): `default = ["simd"]`, the build of today's `sdrk` by default; blocks, pipeline, files and drivers by feature |
| IR1-7 | The name of the type `Sdrk` in `sdrk-kernels` | decided 2026-12-19 (D4057; "alles a"): the type keeps its name `Sdrk` (the facade re-exports it as `sdrk::Sdrk`) |
| IR1-8 | `VecStorage` for the tests of `sdrk-blocks` and `sdrk-pipeline` | decided 2026-12-19 (D4058; "alles a"): a small copy in `sdrk-blocks/tests/common/`, and the pipeline's tests on `sdrk_pipeline::VecStorage`; this removes the blocks' dev-dependency cycle |
| IR1-9 | The blocks errors in the suite's cases | decided 2026-12-19 (D4058; "alles a"): the extension trait with `.fail()?` at every site |

Further answers of the same list, decided 2026-12-19 with "alles a" (D4051, D4058, D4061): the go for the implementation after this specification is merged, starting with steps 1 to 3; `sdrk-io-virtual` sits above `sdrk-testkit` (layer table); the dev-dependency cycle `sdrk-proto` ↔ `sdrk-testkit` stays (integration tests only); rule 26 of `docs/rules.md` will read that `sdrk-core` and `sdrk-kernels-scalar` are `forbid(unsafe_code)`, with `std` only for the square root, changed in step 7 (c), which creates `sdrk-kernels-scalar` (this specification does not edit `docs/rules.md`).
