# R1 — the restructure of the crates

> Plan: [RESTRUCTURE-plan.md](RESTRUCTURE-plan.md) · Decisions D4050 to D4069 · Items IR1-n

> **Status: specified (2026-12-18), awaiting the maintainer's go.** The maintainer's order of 2026-12-18: go for the restructure plan as a whole; first this specification, then the maintainer's go before any implementation (rule 36 of [rules.md](../rules.md)). The answers to the five open questions of the plan, verbatim "1 ja, 2 sdrk-core, 3 testkit, 4 benches behalten, 5 sdrk" (in English "1 yes, 2 sdrk-core, 3 testkit, 4 keep benches, 5 sdrk"), are recorded in D4050. No code is changed and no crate is moved by this specification.

## Goal

The code of SDRk gets the structure of the plan: one folder per crate under a flat `crates/`, names grouped by prefix (`sdrk-io-*`, `sdrk-kernels-*`), the layer of a crate in its manifest instead of its path, the scalar code as a crate of its own, the test kit split into the published tools, the virtual devices and the internal suite, and a facade `sdrk` that users add as their one dependency.

The round changes where code lives and how the crates see each other. It changes no result: every kernel stays bit-exact, every test passes unchanged, and no measured entry becomes slower.

## Scope

In scope:

1. The target tree below: the folders, the crate names, the layer of every crate in `[package.metadata.sdrk]`, `cargo xtask check layers` on that metadata.
2. The renames, as hard breaks without aliases (rule 35): `sdrk-device` → `sdrk-io`, `sdrk-io` → `sdrk-io-files`, `sdrk-rtlsdr` → `sdrk-io-rtlsdr`, `sdrk-hackrf` → `sdrk-io-hackrf`, `sdrk-backend-simd` → `sdrk-kernels-simd`, `sdrk` → `sdrk-kernels`, `sdrk-wasm` → `sdrk-js` (npm package `sdrk`).
3. The split of `sdrk-testkit` into `sdrk-testkit` (published), `sdrk-io-virtual` (published) and `sdrk-suite` (internal, `tests/suite`). The channel impairments stay in `sdrk-testkit` (answer 3).
4. The scalar code out of `sdrk-core` into `sdrk-kernels-scalar`, with a deliberate access interface of the states and a home for the shared helpers of round O8.
5. The SIMD crate in folders by architecture (`generic/`, `x86/`, `aarch64/`, `wasm32/`).
6. The call architecture: the dispatch of the run-time build (`avx2-runtime`) where the new structure can make it cheaper (section [The dispatch at `avx2-runtime`](#the-dispatch-at-avx2-runtime)).
7. The removal of the facade features `fft-tables` and `nco-tables` (the maintainer's order of 2026-12-17; D4000 gets its amended note).
8. The new facade `sdrk` with its features.
9. Every path and name in CI, `xtask`, the benchmark harness, `benches/refs/build.sh`, the results files, the cycles page and the current documents, updated with the step that moves it.
10. A full CI measurement at the start and at the end; every loss fixed.

Out of scope:

- The restructure of the documents (section "After the code: the documents" of the plan, `AGENTS.md` with the project map included). It comes after this round. This round only leaves ready what that work needs ([What the documents' restructure needs](#what-the-documents-restructure-needs)).
- `benches/` keeps its name and its inner layout (answer 4): `benches/kernels`, `benches/vecprobe`, `benches/cref-sys`, `benches/volk-sys`, `benches/refs`, `benches/results`, `limits.json`, `vectorize.json` and the Python scripts stay where they are.
- No kernel, contract, test, limit, cap, reference or record is changed in substance. No test is re-pointed to another implementation (rule 25): a test that checks `Scalar` keeps checking `Scalar`, a test that checks the facade keeps checking the code the facade runs.
- No new kernel, block or feature beyond the facade features of the plan.

## Method

[rules.md](../rules.md) applies, restated for the round:

- Hard breaks only (rule 35): no re-export under an old name, no alias crate, no deprecated path, no compatibility shim, no `pub use old as new`.
- Bit-exact: every kernel gives the same bits as before at every level; the golden cases, the reference tests and the suite pass unchanged. The scalar code stays one portable form per kernel (rule 26); no SIMD path switches to the scalar (rule 29).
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

`heap`, `global-state`, `bare-metal` and the `std` policy (`scan_core_std`) take the layer from the same metadata. The `std` policy of the core layer applies to `sdrk-core` and `sdrk-kernels-scalar` alike: `forbid(unsafe_code)` in both, and `std` only for `sqrt_f32` / `sqrt_f64` of `sdrk_core::num` (rule 26; the wording of rule 26 changes from "`sdrk-core`" to "`sdrk-core` and `sdrk-kernels-scalar`", a rule change recorded as a decision of this round).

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
2. **The access interface of the states.** Every state that the scalar code reaches through `pub(crate)` items or private fields gets a small, deliberate interface for the kernel crates: `#[doc(hidden)] pub` methods (for example `parts_mut()` returning a struct of mutable references) that the documentation does not promise. The list of states and their methods is recorded in the step (IR1-2). No field becomes public.
3. **`xcorr` without `Scalar`.** The spectrum building of `kernels/xcorr.rs` takes the FFT as a parameter (a `&impl Fft<C32>`), or moves to the scalar crate; the block `correlate` passes `Sdrk`. Bit-exact: the block then runs the FFT of the chosen path instead of the scalar FFT, which is bit-exact only if the `C32` FFT of every level is bit-exact with the scalar's. Where it is not, the block keeps the scalar FFT (passing `Scalar` explicitly), and the change of path is a maintainer decision (IR1-3).
4. **The crate.** `sdrk-kernels-scalar` gets `scalar.rs` and `scalar/` as `lib.rs` and its modules, `forbid(unsafe_code)`, `no_std`, the `sdrk_word32` and `INTEGER_PATH` switches, the feature `std` forwarding to `sdrk-core/std`. The rustdoc examples and the tests of `sdrk-core` that run `Scalar` move to `sdrk-kernels-scalar` (unit tests and integration tests) unchanged in content; `sdrk-core` never takes `sdrk-kernels-scalar` as a dev-dependency (a dev-dependency cycle builds two copies of `sdrk-core`, whose traits then do not match).
5. **The users.** `sdrk-kernels-simd` depends on `sdrk-kernels-scalar` (its `src/`, 19 files) and its tests take it as a dev-dependency where they compare with the scalar (37 files of `tests/`); `sdrk-kernels` re-exports `Scalar`; the bench harness, `vecprobe` and the suite depend on the crate they test. Production code that uses `Scalar` where the choice of path is meant moves to `sdrk-kernels` (point 3); tests that check the scalar keep checking it.
6. **The tools.** `xtask vectorize` keys on `sdrk_kernels_scalar` and the new paths (and keeps `sdrk_core` for the loops of the public part, for example `update_history`), builds `-p sdrk-kernels-scalar` with the remarks, and `benches/results/vectorize.json` is regenerated in CI.
7. **Inlining.** Every non-generic function of `sdrk-core` that the scalar or the SIMD crate calls in a hot loop and that was inlined before gets `#[inline]` (generic functions are instantiated in the caller anyway). The check: the list of calls out of the measured functions of every entry at `avx2` and `scalar-a72` (the disassembly of the bench binary) is the same before and after, apart from the crate names.

## The dispatch at `avx2-runtime`

What the new structure can and cannot do about the fixed cost of the run-time dispatch of small kernels:

- **Today.** Every SIMD entry dispatches by itself (110 macro calls in the SIMD crate by a plain grep outside the doc comments: 63 `dispatch!`, 47 `dispatch_fn!`): one read of the cached level, one compare, a call into a function compiled with the features of the level, which the caller cannot inline. `dispatch_fn!` already brought `fft_64` at `avx2-runtime` from about 40 to 19 instructions of fixed cost per call; round O12 measured a level kept in the FFT plan and one function of the level for the whole transform, neither faster; IMEM-2 was accepted by the maintainer (no `unsafe` token without detection).
- **What the restructure cannot change.** The cost of one call of one kernel from code without the target features stays: a call across target features cannot be inlined without an `unsafe` token, which stays excluded. The measured entries are single kernel calls, so their figures do not move by the restructure.
- **What it can do, where it fits.** The dispatch moves to one place: `sdrk-kernels-simd` exposes, next to its dispatched entries, the level-generic kernel functions (`fn <kernel><S: Simd>(simd: S, …)`) to `sdrk-kernels` (a `#[doc(hidden)]` module, not a public promise). Callers that run several kernels in a row can then dispatch once for the whole sequence, inside one function of the level where the kernels inline: first the chained fused kernels `ddc`, `duc` and `fm_demod` of `sdrk-kernels` (today `Chained`, each single kernel dispatching on its own). The blocks and the pipeline could do the same per block call; that is an API change of `sdrk-blocks` and is not part of this round (IR1-4).
- **Acceptance.** The step is taken only if it is not slower: no entry at `avx2-runtime` slower on `znver3` or `alderlake`, and no other level changes. Fused SIMD entries `ddc`, `duc`, `fm_demod` at `avx2-runtime` are measured in CI (the bench has only their `_scalar` entries today; the new entries are `info` until the maintainer decides their opponents, IR1-5) and the fixed cost per call before and after is reported. If the gain is not measurable, the step is dropped and recorded.

## Steps

Each step is a pull request of its own, small enough to build, test and review alone, and leaves `main` green. Every step updates in the same pull request the paths and names it changes in: the manifests and `Cargo.lock`, the root `Cargo.toml` (`members`, `exclude`, `[profile.dev.package.*]`), `.github/workflows/*.yml` (the `-p` flags, `--manifest-path`, the path filters of `ci.yml` and `tree.yml`), `tools/xtask` (paths, package names, the layer table and its tests), `benches/*/Cargo.toml`, `benches/refs/build.sh`, `benches/*.py` (the cycles page and its checks), `targets/*`, `deny.toml`, `.gitignore`, the tracked `.devcontainer/Dockerfile` (its comments), `tests/golden/sdrk_golden/*.py` (their comments), the relative paths in code ([The paths by depth](#the-paths-by-depth)), the `CHANGELOG.md` entry under "Unreleased", and the current documents (`README.md`, `AGENTS.md` only where it names a path, `CONTRIBUTING.md`, `docs/rules.md`, `docs/architecture.md`, `backends.md`, `performance.md`, `testing.md`, `wasm.md`, `io.md`, `device.md`, `embedded.md`, `kernels.md`, `blocks.md`, `pipeline.md`, `docs/milestones/README.md`, the milestone files not yet done, `targets/README.md`, `examples/README.md`, `tests/golden/README.md`).

Every step's acceptance includes: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace --all-features`, `cargo xtask check` (with `layers` on the metadata from step 2 on), `cargo xtask bare-metal`, `cargo xtask schema --check`, `cargo xtask vectorize --check`, the bench harness check, the wasm package and its tests, all green in CI on every platform of R1; the number and the names of the tests unchanged except where the step moves a test to another crate (the step lists the moves); no old name in code, manifests, CI or current documents (`git grep` of the old names over the tracked files outside the history files gives nothing).

| # | Step | Acceptance (in addition to the above) |
| --- | --- | --- |
| 1 | **Baseline.** One full CI measurement on `main` (`nightly.yml`, `measure_only`, `kernels=all`, `levels=all`), merged with `cargo xtask results merge`; with it `cargo xtask vectorize` and the Cortex-M4 counts of the nightly job. No code change. | the run ids and the merged records are named in this file; `cargo xtask results compare` against the committed records shows no value of ours more than 1 % off on any model (the bound of steps 7 (c) and 11); else the committed records are brought current first, as their own pull request |
| 2 | **The layer in the manifest.** `[package.metadata.sdrk] layer` in every crate at today's paths, with today's layer names mapped one to one (`device`, `core`, `backend`, `facade`, `proto`, `blocks`, `pipeline`, `io`, `driver`, `testing`, `app`); `check layers`, `heap`, `global-state`, `bare-metal` read the metadata; a missing or unknown key fails; negative tests (a crate without the key, a forbidden edge). `CONTRIBUTING.md` R2: "the `layer` of the manifest of a crate is its layer"; `docs/architecture.md` updated. | `check layers` gives the same verdict on every edge as the folder rule before (a test compares the two on today's tree, removed with step 4) |
| 3 | **The facade features `fft-tables` and `nco-tables` removed** from `sdrk` (still at `crates/facade/sdrk`). The backend keeps its own features of the same names, on by default through the target-specific dependency (D4000). The CI jobs that pass `--features sdrk/fft-tables,sdrk/nco-tables` (`tree.yml`) drop the flag; `docs/backends.md`, `testing.md`, `kernels.md`, `wasm.md`, `CHANGELOG.md`; D4000 gets the note **amended by D40xx**. | bit-exact by construction (the build of every target is the same: the features were on already); the wasm module sizes of `cargo xtask wasm-pkg` unchanged |
| 4 | **The flat folders**, without renames: every crate to `crates/<today's package name>/` (`crates/sdrk-device`, `crates/sdrk-core`, `crates/sdrk-backend-simd`, `crates/sdrk`, `crates/sdrk-proto`, `crates/sdrk-blocks`, `crates/sdrk-pipeline`, `crates/sdrk-io`, `crates/sdrk-rtlsdr`, `crates/sdrk-hackrf`, `crates/sdrk-testkit`), `bindings/wasm` to `crates/sdrk-wasm`, `xtask` to `tools/xtask`. Pure `git mv` plus paths. The layer values do not change here; each crate takes its final layer of the table above in the step that gives it its final role (steps 5, 6, 7 and 10), and the old layer names are gone after step 10. | the folder test of step 2 removed; every path of [The paths by depth](#the-paths-by-depth) updated, and a test of `xtask` that its repository root holds the root `Cargo.toml` with `[workspace]`; `.gitignore` names `crates/sdrk-pipeline/fuzz/{Cargo.lock,corpus,artifacts}` (checked: `git status` clean after a fuzz build); `vectorize.json` regenerated, its diff only in paths; no code change outside paths (`git diff -M` shows renames and path lines only) |
| 5 | **The renames**, one commit each, in this order (the order avoids a name held by two crates at once): (a) `sdrk-io` → `sdrk-io-files`; (b) `sdrk-device` → `sdrk-io`; (c) `sdrk-rtlsdr` → `sdrk-io-rtlsdr`, `sdrk-hackrf` → `sdrk-io-hackrf`; (d) `sdrk-backend-simd` → `sdrk-kernels-simd`; (e) `sdrk` → `sdrk-kernels`; (f) `sdrk-wasm` → `sdrk-js`, the npm package `sdrk` (`pkg-template/package.json`, `README.md`, `index.js`, the JS tests, `xtask wasm` and `xtask release`, `docs/wasm.md`). Folder and package together; the crate paths in code (`sdrk_device::` → `sdrk_io::` and so on) by a replace over tracked files; layers `io`, `io-impl`, `kernels-simd`, `kernels`. | bit-exact (no code change but names); every commit builds and passes on its own; the entry names of the records, limits and vectorize report unchanged (they name kernels, not crates); the symbols of the vectorize report differ only in crate names |
| 6 | **The split of the test kit**: `sdrk-testkit` (part A, layer `testkit`), `sdrk-io-virtual` (part A', layer `io-virtual`), `sdrk-suite` at `tests/suite` (part B, layer `suite`, `publish = false`); the assignment of [The split of `sdrk-testkit`](#the-split-of-sdrk-testkit): `Failure` in `sdrk_testkit::failure`, the runner in `sdrk-suite`, the extension trait for the blocks errors and `.fail()?` at every site, the impairments in `sdrk_testkit::impair`, `golden` in `sdrk-testkit`; the dev-dependencies of every other crate as in the table there (`VecStorage` in `sdrk-blocks/tests/common/`, the tests of `sdrk-pipeline` on `sdrk_pipeline::VecStorage`, `sdrk-pipeline` and `sdrk-js` with `sdrk-suite` as a dev-dependency); the doctests of `conformance` with a virtual device moved to `sdrk-io-virtual`; `targets/*` on `sdrk-suite`; the golden and baseline loaders find `tests/golden` and `tests/baseline` from the new manifest directory. | every test of the old crate runs in its new crate under the same name, and every test of the other crates keeps its name, the lists before and after attached to the pull request (the moved doctests listed); the text of every `Failure` unchanged (a unit test of the extension trait checks the message and the detail of a blocks error); the on-target case list of `xtask emu` unchanged; `sdrk-testkit` without a dependency on `sdrk-kernels`, `sdrk-blocks` or the SIMD crate; `sdrk-suite` without a dependency on `sdrk-pipeline` or `sdrk-io-files`; `cargo tree` shows no dev-dependency cycle but `sdrk-proto` ↔ `sdrk-testkit` |
| 7 | **The scalar crate** in sub-steps, one pull request each: (a) inside `sdrk-core`: the shared math, the access interface of the states, the O8 helpers in their home, `xcorr` without `Scalar`; no crate boundary yet; (b) `sdrk-kernels-scalar` created, `scalar/` moved, the tests and examples that run `Scalar` moved, rule 26 reworded, `xtask vectorize` on the new crate; (c) `sdrk-kernels-simd` on `sdrk-kernels-scalar` (a normal dependency for the 19 files of `src/`, a dev-dependency use for the 37 test files that compare with `Scalar`), the users of `Scalar` (bench, `vecprobe`, suite, `sdrk-js` test) on their new dependency; the `#[inline]` audit. After (c) one full CI measurement. | (a) and (b): bit-exact, `vectorize --check` with the same verdict per loop and level, the report's diff only in names and paths; (c): the full measurement shows no entry of ours more than 1 % slower than step 1 on any model, the scalar entries at `scalar-a72` included, else fixed before the merge; the call lists of point 7 unchanged |
| 8 | **The SIMD crate by architecture**: the per-architecture modules of every kernel file into `src/x86/`, `src/aarch64/`, `src/wasm32/`, the shared `fearless_simd` code into `src/generic/`; `level.rs` describes the new places. One file per kernel per folder, the same file names as today. | bit-exact; the machine code of every measured function the same as after step 7 (c) at every level, apart from symbol names (same crate, same attributes); where any differs, a full CI measurement with the acceptance of step 11 |
| 9 | **The call architecture** of [The dispatch at `avx2-runtime`](#the-dispatch-at-avx2-runtime): the level-generic kernel functions visible to `sdrk-kernels`, the chained fused kernels dispatched once, their SIMD entries in the bench (`info`). | the acceptance of that section; dropped and recorded if not faster |
| 10 | **The facade `sdrk`** (`crates/sdrk`, layer `facade`): re-exports only, by feature: `simd` (default) and `relaxed-simd` forwarded to `sdrk-kernels`, `std`, `blocks`, `pipeline`, `files`, `rtlsdr`, `hackrf`, `virtual`, `testkit`; the examples, `sdrk-system-tests` and `sdrk-js` depend on it; `CONTRIBUTING.md`: the publishing order (`sdrk-io`, `sdrk-core`, `sdrk-kernels-scalar`, `sdrk-kernels-simd`, `sdrk-kernels`, `sdrk-proto`, `sdrk-blocks`, `sdrk-io-files`, `sdrk-pipeline`, `sdrk-testkit`, `sdrk-io-virtual`, `sdrk-io-rtlsdr`, `sdrk-io-hackrf`, `sdrk`), the versioning (`sdrk-io` aims at 1.0 early), R3 (`no_std` up to and including `blocks`, plus `sdrk-testkit` and `sdrk-io-virtual` by default); `docs/architecture.md` with the new layer table. | `cargo xtask bare-metal` builds `sdrk` with its default features for `thumbv7em-none-eabihf`; every feature builds alone (`cargo hack`-style loop in `xtask` or CI) |
| 11 | **The final measurement**: one full CI measurement of the tree after step 10, compared with step 1 (`cargo xtask results compare`); every value of ours more than 1 % slower on any model fixed in this step; the records of `main` replaced by this run where they differ; `vectorize`, the Cortex-M4 counts and the wasm module sizes compared too. | no entry slower than step 1 beyond 1 %, no verdict worse; the list of every value that moved by more than 1 % (either way) in the pull request |
| 12 | **Independent review** of the whole round (rule 37): gamed tests, re-pointed references, aliases or shims, loosened checks, the layer table against the plan. | the maintainer merges |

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
| The scalar code reaches the states through private items | `sdrk-core/src/kernels/*`, 227 `pub(crate)` items | step 7 (a) inside one crate first, so the access interface is reviewed before the boundary exists; `#[doc(hidden)]`, no public fields (IR1-2) |
| The public part of the core calls the scalar | `kernels/equalize.rs` (five helpers), `kernels/xcorr.rs` (`Scalar.fft`) | the shared math in the core; `xcorr` takes the FFT as a parameter; the bits of `correlate` decided by IR1-3 |
| Cross-crate inlining | every call from `sdrk-kernels-scalar` and `sdrk-kernels-simd` into `sdrk-core`, and from the SIMD crate into the scalar crate (the remainder loops) | `#[inline]` on the non-generic callees; the call lists of the measured functions compared; a full measurement after step 7 (c), not only at the end; `scalar-a72` checked too, where the scalar runs everywhere |
| The `Scalar` lines in the SIMD crate | 89 lines in 19 files of `src/` (remainder loops, levels without SIMD), 247 lines in 37 files of `tests/` | the scalar crate is a dependency, not a sibling: the code is unchanged, only the path; rule 29 unaffected (no new switch to the scalar) |
| Doctests and tests of the core that run `Scalar` | 183 rustdoc lines, 27 integration test files | moved to the scalar crate unchanged; never a dev-dependency cycle |
| Two names held at once | `sdrk-io` (old: files, new: interface), `sdrk` (old: kernels, new: facade) | the order of step 5 and step 10; each commit builds |
| Paths everywhere | CI (`-p` flags: 15 × `sdrk-backend-simd`, 9 × `sdrk`, 6 × `sdrk-core`, …; the path filters of `ci.yml` and `tree.yml`), `xtask` (`layers.rs`, `names.rs`, `vectorize.rs`, `cycle_gate.rs`, `wasm.rs`, `release.rs`), the docs (about 90 files name `crates/<layer>/…`), `benches/refs/build.sh`, `benches/*.py`, `targets/*`, `deny.toml`, `.gitignore`, `.devcontainer/Dockerfile`, `tests/golden/sdrk_golden/prbs.py` | updated in the step that moves them; the `git grep` check of every step; the path filters checked by a CI run that touches each moved folder |
| Paths by depth | the repository root of `xtask` (`CARGO_MANIFEST_DIR` parent in five source files and six tests, `xtask/plugins` in `bench.rs`); the relative `include_str!` and `../` lookups of `sdrk-pipeline` (source, doctests, tests), of the SIMD crate's and the blocks' tests; the fuzz entries of `.gitignore` | the table [The paths by depth](#the-paths-by-depth), all in step 4; one root function in `xtask` with a test; a fuzz build in the check of step 4 leaves `git status` clean |
| The results files | `benches/results/vectorize.json` (paths and `sdrk_core::scalar` symbols), `benches/results/cycles/*` (entry names only) | the vectorize report regenerated in CI after steps 4, 5 and 7; the cycle records only by the measurements of steps 1, 7 (c) and 11 |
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

## Decisions and items

Decisions D4050 to D4069 are reserved for the round. D4050 (2026-12-18) records the maintainer's go for the plan and the five answers. The others are taken as the steps need them (the layer table, the rule 26 wording, the amended note of D4000, the assignment of the test kit's modules, `VecStorage` and the blocks errors of the suite, the access interface, the measurements of steps 1, 7 (c) and 11).

Items of the round (they enter [open-items.md](../open-items.md) if still open at the end of the round):

| Item | Question | Recommendation |
| --- | --- | --- |
| IR1-1 | The assignment of the test kit's modules (the table of the split), in particular `golden` (a reader of our golden files) in the published `sdrk-testkit` | as in the table: `golden` stays in `sdrk-testkit`, since the tests of `sdrk-proto` and `sdrk-blocks` need it and cannot take `sdrk-suite`; a change needs the maintainer |
| IR1-2 | The access interface of the states: which states, which methods | `#[doc(hidden)] pub` methods returning parts structs, recorded in the step; no public fields |
| IR1-3 | `correlate` and `xcorr`: the FFT of the chosen path or the scalar FFT | keep the scalar FFT (passed explicitly) if any level's `C32` FFT is not bit-exact with the scalar's; a change of the bits is the maintainer's |
| IR1-4 | Dispatch once per block call (the blocks generic over the level token) | a later round, after step 9 shows the gain on the fused kernels |
| IR1-5 | The opponents of the new SIMD entries `ddc`, `duc`, `fm_demod` | `info` in this round; opponents (the GNU Radio or liquid-dsp chains) in a later round |
| IR1-6 | The default features of the facade `sdrk` | `default = ["simd"]`: the build of today's `sdrk` by default; blocks, pipeline, files and drivers by feature |
| IR1-7 | The name of the type `Sdrk` in `sdrk-kernels` | keep `Sdrk` (the facade re-exports it as `sdrk::Sdrk`) |
| IR1-8 | `VecStorage` for the tests of `sdrk-blocks` and `sdrk-pipeline` | a copy in `sdrk-blocks/tests/common/` and `sdrk_pipeline::VecStorage` for the pipeline's tests, which removes the blocks' dev-dependency cycle; the alternative, `sdrk-blocks` with `sdrk-suite` as a dev-dependency, keeps the cycle |
| IR1-9 | The blocks errors in the suite's cases | the extension trait with `.fail()?` (no `From` is possible across the two foreign types); a separate error type of the suite would touch 461 sites |
