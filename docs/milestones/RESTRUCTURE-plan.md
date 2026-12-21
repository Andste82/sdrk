# Plan: the restructuring of the crates

> **Status: decided (2026-12-18).** The maintainer's order of 2026-12-18: go for the plan as a whole; first the round specification, then the maintainer's go before any implementation (rule 36 of [rules.md](../rules.md)). The five open questions are answered below (D4050). The round specification is [R1-restructure.md](R1-restructure.md); wherever the two differ, the specification holds (among others: `benches/` stays, the channel impairments stay in `sdrk-testkit`, the npm name `sdrk`, `sdrk-io-virtual` above `sdrk-testkit` instead of beside `sdrk-kernels`, `sdrk-testkit` without the kernels, and the order and number of the steps). The specification is decided and the go for its implementation is given (2026-12-19, D4051 to D4061): R1 is a pure restructure; the step of the first draft that dispatched the fused chains once was taken out of R1 (D4059) and done before it as round O18 ([O18-chains.md](O18-chains.md)), whose form with one dispatch per call was not taken (D4073, D4060). This plan collects the maintainer's discussion of 2026-12-12. The documents' part ([After the code: the documents](#after-the-code-the-documents-the-maintainers-order-of-2026-12-17)) is specified by round R2, [R2-documents.md](R2-documents.md) (2026-12-21, awaiting the maintainer's go); wherever the two differ, the specification holds.

## Goal

Today the folder structure is hard to read:
- every layer has its own folder level, and most of these hold a single crate (`crates/facade/sdrk`, `crates/proto/sdrk-proto`, …);
- tools, benchmarks and targets are scattered at the top level;
- several names say less than they could: `sdrk-io` sounds like the interface but holds the files; `sdrk-wasm` sounds like the WebAssembly kernels but is the JavaScript bindings;
- `sdrk-core` has three roles: types and traits, the reference, and the scalar code.

The restructuring gives:
- one folder per crate;
- names grouped by prefix;
- the scalar code as a crate of its own;
- a single facade crate `sdrk` for users.

## Principles

1. **The top level is sorted by role:** published library (`crates/`), tools (`tools/`), measurement (`bench/`), targets, examples, tests, docs.
2. **`crates/` is flat:** one folder per crate, and the folder name is the crate name.
3. **The layer moves into the manifest.** It is no longer given by the path but by `[package.metadata.sdrk] layer = "…"`. `cargo xtask check layers` reads it from there, so rule R2 stays enforced.
4. **Names are grouped by prefix.** crates.io has no namespaces, so a shared prefix is the usual way (as in `tokio-*` and `bevy_*`):
   - `sdrk-io-*` implement the I/O traits of `sdrk-io`; third-party drivers follow the pattern (`sdrk-io-airspy`, …);
   - `sdrk-kernels-*` are the implementations behind `sdrk-kernels`.
5. **Several packages, one facade.** The compiler keeps enforcing the layers, the `no_std` / heap-free split and separate versions: `sdrk-io` can reach 1.0 early. Users still add one dependency, `sdrk`, with features.
6. **Hard breaks only** (rule 35): no aliases, no old paths, no compatibility shims.

## Folders

```
sdrk/
├─ crates/                       published
│  ├─ sdrk/                      facade for users: re-exports only, by feature
│  │                             (blocks, pipeline, files, rtlsdr, hackrf, virtual, testkit, std)
│  │
│  ├─ sdrk-io/                   the I/O interface: formats, time, RxStream / TxStream, control
│  ├─ sdrk-io-files/             raw / SigMF / WAV / packet files as a "device"
│  ├─ sdrk-io-rtlsdr/            driver for RTL-SDR
│  ├─ sdrk-io-hackrf/            driver for HackRF
│  ├─ sdrk-io-virtual/           virtual devices (RX / TX) and the loopback channel
│  │
│  ├─ sdrk-core/                 the foundation: types, kernel traits, states, shared math, reference
│  ├─ sdrk-kernels/              the kernels: picks the SIMD or the scalar path per kernel
│  ├─ sdrk-kernels-scalar/       the scalar code (portable, microcontrollers included)
│  ├─ sdrk-kernels-simd/         the SIMD paths
│  │  └─ src/ generic/ x86/ aarch64/ wasm32/
│  │
│  ├─ sdrk-proto/                protocol logic: packets, CRCs, framing
│  ├─ sdrk-blocks/               filter design, blocks
│  ├─ sdrk-pipeline/             JSON graphs, runner
│  ├─ sdrk-testkit/              generators, meters, channel impairments, conformance checks
│  └─ sdrk-js/                   JavaScript bindings (npm)
├─ tools/
│  └─ xtask/                     checks, measure, vectorize, release
├─ bench/                        a workspace of its own
│  ├─ kernels/  vecprobe/  sys/cref/  sys/volk/
│  └─ results/  refs/  limits.json
├─ targets/                      the on-target suites of the emulators (paused, D3350)
├─ examples/                     fm-receiver, fm-transmitter
├─ tests/
│  ├─ suite/                     sdrk-suite: milestone cases, end-to-end chains, golden, runner (internal)
│  ├─ system/                    system tests
│  └─ golden/                    reference vectors and their generator
└─ docs/
```

## Dependencies (bottom up)

```
                                    sdrk-io
     ┌──────────────┬──────────────┬───┴──────────┐
sdrk-io-rtlsdr sdrk-io-hackrf  sdrk-proto      sdrk-core
                                   │              │
                             sdrk-io-files  sdrk-kernels-scalar
                                   │              │
                                   │       sdrk-kernels-simd
                                   │              │
                                   │        sdrk-kernels ──── sdrk-io-virtual
                                   │              │
                                   │        sdrk-blocks
                                   │              │
                                   │       sdrk-pipeline    sdrk-testkit
                                   └──────────┬───┴─────────────┘
                                            sdrk         facade for users
                                              │
                                           sdrk-js
```

`sdrk-kernels-scalar` is the base layer below the SIMD paths, not a sibling backend. The SIMD paths use it for the remainder loops and for the levels without SIMD, and rule R2 ("backends never depend on each other") stays as it is.

Two crates do two different jobs:
- `sdrk-kernels` has logic: it picks the path per kernel, and blocks, pipeline and testkit use it;
- `sdrk` has none: it only re-exports for users.

They cannot be one crate: the blocks need the choice of path below them, and the facade re-exports the blocks above them.

## Today → new

| Group | New | Role | `no_std`, heap-free | Published | Today |
| --- | --- | --- | --- | --- | --- |
| **I/O** | `sdrk-io` | the interface (traits) | yes | yes | `sdrk-device` (`crates/core`) |
| | `sdrk-io-files` | files | no | yes | `sdrk-io` (`crates/io`) |
| | `sdrk-io-rtlsdr` | driver | no | yes | `sdrk-rtlsdr` (`crates/drivers`) |
| | `sdrk-io-hackrf` | driver | no | yes | `sdrk-hackrf` (`crates/drivers`) |
| | `sdrk-io-virtual` | virtual devices, loopback | yes (the loopback with `std`) | yes | part of `sdrk-testkit` (`virtual_rx`, `virtual_tx`, `channel`) |
| **Kernels** | `sdrk-core` | the foundation: types, traits, reference | yes | yes | `sdrk-core` without `src/scalar` |
| | `sdrk-kernels` | the kernels: choice of path | yes | yes | `sdrk` (`crates/facade/sdrk`) |
| | `sdrk-kernels-scalar` | the scalar code | yes | yes | `sdrk-core/src/scalar` |
| | `sdrk-kernels-simd` | the SIMD paths | yes | yes | `sdrk-backend-simd` (`crates/backends`) |
| **Processing** | `sdrk-proto` | protocols | yes | yes | the same (`crates/proto`) |
| | `sdrk-blocks` | blocks | yes | yes | the same (`crates/blocks`) |
| | `sdrk-pipeline` | graphs | no | yes | the same (`crates/pipeline`) |
| | `sdrk-testkit` | test tools for users and driver authors | yes | yes | part A of `sdrk-testkit` (`crates/testing`) |
| **Users** | `sdrk` | facade, re-exports only | yes (default) | yes | new; the name is free once today's `sdrk` becomes `sdrk-kernels` |
| | `sdrk-js` | JavaScript bindings | — | npm | `sdrk-wasm` (`bindings/wasm`) |
| **Internal** | `sdrk-suite` | our test suite | yes | no | part B of `sdrk-testkit` (`cases/`, `e2e*`, `golden`, `baseline`, `suite`) |
| | `xtask` | repository automation | — | no | `xtask` → `tools/xtask` |
| | `bench/*` | measurement | — | no | `benches/*` → `bench/*` |
| | `targets/*`, `examples/*`, `sdrk-system-tests` | targets, examples, system tests | — | no | unchanged |

## Inside `sdrk-kernels-simd`

The SIMD128 paths stay in the SIMD crate, beside SSE2, SSE4.2, AVX2, AVX-512 and NEON. Much of the code is generic `fearless_simd` code that is compiled for every level. A crate of its own for one architecture would have to copy that code or move it into a further crate.

The modules get one folder each:

| Module | Content |
| --- | --- |
| `generic/` | the shared `fearless_simd` code, for every level |
| `x86/` | SSE2, SSE4.2, AVX2, AVX-512 |
| `aarch64/` | NEON |
| `wasm32/` | SIMD128 |

## The split of `sdrk-testkit`

| Part | Content | Goes to |
| --- | --- | --- |
| A | signal generators, meters (SNR, SINAD, BER, spectral mask), channel impairments, conformance checks `check_rx` / `check_tx`, deterministic random numbers, the block-size-invariance harness, the bump arena | `sdrk-testkit` (published) |
| A' | virtual receiver and transmitter, the `Loopback` channel | `sdrk-io-virtual` (published) |
| B | the cases per milestone (`cases/m05.rs` … `m48.rs`), the end-to-end chains, golden vectors and baselines, the suite runner | `sdrk-suite` (internal, `tests/suite`) |

## The hard part: the scalar code out of `sdrk-core`

Moving the files is not the work. The work is that the scalar code is woven into the core today:

1. **Internal access.** The kernel modules of `sdrk-core/src/kernels/` mix three things: the public API (traits, states, parameters), the shared math, and parts of the scalar algorithm itself. The scalar code reaches the states through `pub(crate)` items and private fields, for example `EqualizeState::parts_mut()`. In a crate of its own that is not possible. The states need a small, deliberate access interface, for example a `#[doc(hidden)]` parts API, without making the internals a public promise.
2. **The SIMD paths build on it.** `sdrk-backend-simd` calls `Scalar` in about 85 places, for remainder loops and for levels without SIMD. That is why `sdrk-kernels-scalar` is a layer below the SIMD crate and not a sibling backend.
   - Round O8 (PR #264) already exposed shared helpers of `sdrk-core` to the SIMD crate, with their code unchanged and only their visibility changed: `EqualizeParts` with `parts_mut`, `clip`, `rotate`, `advance`, `track`, the loop constants, `EqConstellation::mma_r2`, and `derotate` and `octant_point` of `costas`. The maintainer confirmed this on 2026-12-12, with the request that the restructuring takes it into account. These helpers need a deliberate home: either the shared math of `sdrk-core`, or the access interface of the states.
3. **Direct use elsewhere.** `sdrk-blocks` (`correlate`) and many cases of the testkit use `Scalar` directly instead of the choice of path. They move to `sdrk-kernels`.
4. **Tools.** These all change their paths and their access:
   - `bench/vecprobe` instantiates the generic scalar kernels;
   - the reference tests compare bit for bit against the scalar code;
   - the `*_scalar` measurement entries run through it.
5. **Speed.** What is inside one crate today crosses a crate boundary afterwards. Small non-generic functions may stop being inlined without `#[inline]`, which can cost cycles at every level and on `scalar-a72`. A full CI measurement before and after is required, and every loss is fixed.

## Other things to watch

- **Paths are everywhere:** the CI workflows, `xtask`, the doc links, `benches/refs/build.sh`, the results files and the overview page. This is a large but mechanical change, followed by a full measurement that must show no change.
- **Rename `sdrk-device` to `sdrk-io` before its 1.0.** After 1.0 a new name would be expensive.
- **`sdrk-js`** keeps its npm name or gets a new one; to be decided with the rename.
- **The facade features `fft-tables` and `nco-tables` go** (the maintainer's order of 2026-12-17, verbatim "3 ja", in English "3 yes"): since D4000 the backend's tables are on by default on every target that builds the backend, so the two facade features add nothing there; the restructure removes them from the facade, with the docs that name them; until then they stay.
- **The documents** that name crates or paths need updating: `rules.md` (rule 26 names `sdrk-core`), `CONTRIBUTING.md` (R2, R3, the publishing order), `architecture.md`, `backends.md` and `performance.md`.

## Steps (proposal, for the specification)

| # | Step | Result |
| --- | --- | --- |
| 1 | Baseline: one full CI measurement on main | the figures to compare with |
| 2 | Folders and names: the flat `crates/`, `tools/`, `bench/`, the renames, the layer in the manifest, `xtask check layers` on the metadata | everything builds and passes; the figures are unchanged |
| 3 | The split of `sdrk-testkit` into `sdrk-testkit`, `sdrk-io-virtual` and `sdrk-suite` | the tests unchanged and green |
| 4 | `sdrk-kernels-scalar` out of `sdrk-core`: the access interface of the states, the SIMD crate on the new layer, the direct uses through `sdrk-kernels` | bit-exact as before |
| 5 | The facade `sdrk` with its features; `CONTRIBUTING.md` (the publishing order), the docs | one dependency for users |
| 6 | Full CI measurement; every loss against step 1 fixed (inlining) | no entry slower than step 1 |
| 7 | Independent review; PR | the maintainer merges |

## After the code: the documents (the maintainer's order of 2026-12-17)

The round specification of this part is [R2-documents.md](R2-documents.md).

Order agreed: (1) finish round O17; (2) the restructure of the code above; (3) the restructure of the documents below; (4) release v0.2.0 with clean release notes. The documents come after the code because the code moves paths that the documents name.

**Principles.**

1. One truth per topic: the rules only in `docs/rules.md`, the knowledge of a kernel only in its own file, the method only in `docs/method.md`.
2. The valid state, not the history: the history is in Git; a document says what holds now.
3. Generated apart from written: tables come only from scripts, guarded by a check.
4. No references to things that will go: no decision numbers and no milestone names in the documents, the code, `benches/limits.json` or `benches/vectorize.json`, guarded by `cargo xtask check docs`.

**Target structure.**

```
AGENTS.md                 entry for agents (reading order)
CONTRIBUTING.md           code rules R1-R9, versioning
CHANGELOG.md              releases only
docs/
  rules.md                every binding rule (no decision numbers)
  method.md               how we measure and judge: the profile, llvm-mca and its patches,
                          the levels and models, the opponents' builds, the accuracy,
                          the CI runs, the known blind spots (from performance.md, valid state only)
  architecture.md         crates, layers, backends (after the restructure)
  kernels/
    README.md             overview of every kernel, with links
    <kernel>.md           one file per kernel (not per variant): contract, opponents, accuracy,
                          accepted trades, forms tried with figures and their outcome, open items
  blocks/
    README.md, <block>.md the same for the blocks (from blocks.md)
  pipeline.md, testing.md
  open-items.md           open items only, each linking its kernel file
  roadmap/                the milestones not yet done and BACKLOG.md
benches/
  limits.json             status and a short reason pointing to the kernel file
  results/...             unchanged (from CI)
```

**`AGENTS.md` gets the map of the project** (the maintainer's order of 2026-12-17), so that no agent puts things in places of its own:

- **Project map:** folder by folder what lives there, one or two lines each, linking `docs/architecture.md` for the detail.
- **Where things go:** short checklists for the common tasks: a new kernel or variant (contract, scalar code, SIMD paths, bench entry, `limits.json`, `vectorize.json`, golden vectors, tests, kernel file), a new block, a new opponent, an optimisation round, a new document.
- **The rule:** no new top-level folder, crate or document outside the map without the maintainer's consent; `cargo xtask check docs` refuses a file under `docs/` that no index names.
- The stray documents of today (`docs/PLAN.md`, `signal-analysis-notes.md`, `tetra-decoder-gaps.md`, `wire-format.md` and others) are sorted into the structure or removed.

**What goes (after its content is harvested).**

| Today | Where its content goes |
| --- | --- |
| `docs/decisions-log.md`, `decisions-obsolete.md`, `decisions-history.md` | binding rules to `rules.md`; kernel knowledge (contracts, trades, forms tried) to `docs/kernels/<kernel>.md`; reasons of the code to code comments; then deleted |
| the milestone files of finished rounds (M and O) | kernel knowledge to the kernel files; then deleted. Milestones not yet done move to `docs/roadmap/` |
| the closed items of `open-items.md` | the kernel files; then removed |
| the history and the generated tables of `performance.md` | history deleted; tables to a generated file or the page only; the valid method to `method.md` |
| the decision numbers in the code (about 260), `limits.json` and `vectorize.json` | rule numbers or links to the kernel files |
| constants kept only as a record of a decision in `xtask` | removed |
| the detail of every round in `CHANGELOG.md` | condensed to release notes before v0.2.0 |

## Open questions for the maintainer

Answered on 2026-12-18 (D4050), verbatim "1 ja, 2 sdrk-core, 3 testkit, 4 benches behalten, 5 sdrk" (in English "1 yes, 2 sdrk-core, 3 testkit, 4 keep benches, 5 sdrk"):

1. Go for the plan as a whole, after the optimisation rounds? **Yes**; first the round specification ([R1-restructure.md](R1-restructure.md)), then the maintainer's go before any implementation.
2. `sdrk-core` or `sdrk-kernels-core`? **`sdrk-core`**: the crate of types and traits keeps its name.
3. The line between `sdrk-io-virtual` and `sdrk-testkit`: do the channel impairments belong to the virtual device or to the test tools? **The test tools**: the impairments belong to `sdrk-testkit`; `sdrk-io-virtual` holds the virtual receiver and transmitter and the `Loopback` channel.
4. `bench/` instead of `benches/`? **No**: `benches/` stays.
5. The npm name of `sdrk-js`. **`sdrk`** (free on npm on 2026-12-18).
