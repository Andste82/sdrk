# R2 — the restructure of the documents

> Plan: [RESTRUCTURE-plan.md](RESTRUCTURE-plan.md#after-the-code-the-documents-the-maintainers-order-of-2026-12-17) · Follows [R1](R1-restructure.md) · Items IR2-n (below)

> **Status: specified, awaiting the maintainer's go (2026-12-21).** The maintainer's order of 2026-12-21, verbatim "ja, r1-step9-rebased löschen und Doku-Spec schreiben" (in English "yes, delete r1-step9-rebased and write the documents spec"). This file is the specification only: no document is moved, merged or deleted by it. The implementation starts after the maintainer's answers to the [open questions](#open-questions-for-the-maintainer) and an explicit go (rule 36 of [rules.md](../rules.md#10-process)).

## Goal

Every document of SDRk says what holds now, each topic in exactly one place, and an agent or a person finds that place from `AGENTS.md` without reading the history:

1. **One truth per topic.** The binding rules only in `docs/rules.md`; the method (how we measure and judge) only in `docs/method.md`; the knowledge of a kernel only in `docs/kernels/<kernel>.md`; the knowledge of a block only in `docs/blocks/<block>.md`.
2. **The valid state, not the history.** The history is in Git. A document states what holds; it does not tell how it came to hold.
3. **Generated apart from written.** Tables of figures come only from scripts and are guarded by a check; a written document holds no generated table and a generated file holds no written text.
4. **No references to things that will go.** No decision number and no milestone name in the documents, the code comments, the manifests, `benches/limits.json` or `benches/vectorize.json`; a reference names a rule number or links a kernel or block file. Guarded by `cargo xtask check docs`.

At the end of the round the decision files and the files of the finished rounds are gone, after everything in them that still binds has been moved to its place and checked there.

## Scope

In scope:

1. The **harvest** of `docs/decisions-log.md`, `docs/decisions-obsolete.md`, `docs/decisions-history.md`, the milestone files of the finished milestones and rounds (M, O, R1 and the restructure plan), the closed and parked items of `docs/open-items.md` and of `docs/milestones/BACKLOG.md`, and the history parts of `docs/performance.md`: binding rules to `rules.md`, kernel knowledge to the kernel files, block knowledge to the block files, the method to `method.md`, the reasons of the code to code comments. Then those files are deleted (step 13, with the maintainer's approval of the list, rule 39).
2. The **new documents**: `docs/README.md` (the index of `docs/`), `docs/method.md`, `docs/kernels/README.md` and one file per kernel, `docs/blocks/README.md` and one file per block, `docs/roadmap/` with its `README.md`, `docs/releasing.md`, a generated file of the cycle tables (or the page only, IR2-3).
3. The milestones **not yet done** (M16 to M18, M51 to M63 with M58.1), `BACKLOG.md` and `CONVENTIONS-M49-M56.md` moved to `docs/roadmap/`; `docs/milestones/` emptied and removed.
4. The **current documents** reduced to the valid state and sorted into the target tree: `architecture.md`, `pipeline.md`, `testing.md`, `timing.md`, `wire-format.md`, `device.md`, `io.md`, `embedded.md`, `wasm.md`, `backends.md`, `open-items.md`, and the stray documents (`PLAN.md`, `signal-analysis-notes.md`, `tetra-decoder-gaps.md`), each as the [inventory](#inventory-today) proposes.
5. **`AGENTS.md`** with the map of the project and the checklists "where things go"; **`CONTRIBUTING.md`** with only how to contribute, and with the full ground rules of the code (R1 to R9 with their numbered sub-rules), which today exist only as copies in the milestone files (IR2-18); **`CHANGELOG.md`** condensed to releases.
6. **The references** in code comments, manifests, CI files, Python scripts, `benches/limits.json` and `benches/vectorize.json`: every decision number and every milestone name replaced by a rule number, a link to a kernel or block file, or the reason in words.
7. **The tools that read the documents** updated: `tools/xtask` (`check docs` in `commands.rs`, `rules_doc.rs`, `cycle_gate.rs`, `own_code.rs`, `release.rs`, `vectorize.rs`), `benches/cycle_tables.py`, `verify_cycles_page.py`, `test_cycle_tables.py`, `crates/sdrk-blocks/tests/describe.rs`, `.github/workflows/ci.yml` and `tree.yml`.
8. **`cargo xtask check docs`** extended: every relative link and anchor resolves; every file under `docs/` is named by an index; no decision number and no milestone name outside the exemptions of [The reference check](#the-reference-check).

Out of scope:

- No change of code behaviour, kernel, contract, test, limit, cap, reference, record or gate. A comment, a message text, a JSON reason string and a file name may change; a number or a status may not. Where the harvest finds that a document and the code disagree, the code is not changed in this round: the difference becomes an open item for the maintainer (see [Risks](#risks)).
- No new rule without the maintainer's decision (rules.md: "A rule is changed by the maintainer only"). The harvest proposes rule texts; the maintainer accepts or rejects each (IR2-11).
- No rewrite of `README.md` (the top-level description for users) beyond its links, and none of `docs/releases/0.1.0.md`.
- The page of the cycles (`benches/cycles_page.py`) keeps its content; only the paths it reads change.
- No release; v0.2.0 comes after this round with release notes from the condensed `CHANGELOG.md`.

## Method

[rules.md](../rules.md) applies, restated for the round:

- **Nothing binding is lost.** Every unit of the harvested files and of the documents the round reduces (a decision row, an open item, a ground rule, a section of a milestone file or of a current document) gets a row in the harvest ledger with its class and its target; the harvest check proves that every binding unit is found at its target; an independent review per step reads every binding row of the step against its target, and every row of a source in force whatever its class (rule 37, [The checks](#the-checks)). A unit is dropped only with a class that says why (superseded, history, done).
- **The code is the truth of what the code does.** A decision that describes the code is checked against the code before it is written into a kernel file; a document states the behaviour of the code, not of a decision. Where they differ: an open item, not a silent choice.
- **Moved, not paraphrased away.** A contract, a rule, an accepted trade or a parked item is moved with its full content and its figures; it may be shortened only where the target already states the same, and the ledger row names where.
- **No new decision numbers** in any file from this round (principle 4). The maintainer's answers to this specification are recorded in this file ([Decisions and items](#decisions-and-items)), IR2-5.
- **Repository-wide replaces over tracked files only** (`git ls-files`, bytes mode), never over ignored folders; a reference in code is replaced by hand per kernel or block group, with the list of the step's changed references in its pull request, not by a blind regular expression.
- **Locally only the short checks** (`cargo xtask check docs`, the harvest check, the changed crates' tests where a test reads a document); CI runs the rest. No step measures anything: the cycle records are not touched (the generated tables are regenerated from the committed records only).
- **Each step is a pull request** of its own from a branch cut from `origin/main` (`--no-track`), with an independent review and a rebase merge by the maintainer (rules 37, 38). Nothing is deleted outside what this specification names and the maintainer approves (rule 39).

## Inventory today

On `main` `d799f1c6`. Size in kB of the file; target as proposed (the stray documents are IR2-9).

### The top level

| File | Size | Target |
| --- | ---: | --- |
| `AGENTS.md` | 1 | rewritten: the reading order, the project map, the checklists, the rule of the map (step 11) |
| `CONTRIBUTING.md` | 5 | only how to contribute: the code rules R1 to R9 in full with their numbered sub-rules (from the ground rules of the milestone files, IR2-18), the pull request flow, the pointer to `rules.md`; R1 and R9 ("changelog and decisions log updated") no longer name the decisions log, R9 names the bookkeeping of rule 40 as rewritten (IR2-4); the paragraph "Performance and accuracy" (a summary of rules.md with a decision number) replaced by one sentence pointing to `rules.md`; "Making a release" and "Publishing order" to `docs/releasing.md` (step 11) |
| `CHANGELOG.md` | 316 | releases only: the section `[0.1.0]` stays; `[Unreleased]` condensed to the user-visible changes since 0.1.0 in release-note form, the list of renames of R1 kept (step 12) |
| `README.md` | 11 | stays; its links updated |

### `docs/`

| File | Size | Target |
| --- | ---: | --- |
| `rules.md` | 18 | stays; receives the binding rules the maintainer accepts from the harvest (IR2-11); rule 40 (bookkeeping) and rule 36 (where a specification lives) rewritten for the new places (IR2-4, IR2-6); its links to `performance.md` and `kernels.md` replaced |
| `performance.md` | 784 | split: the cycle tables (lines 474 to 3012, 542 kB, generated by `benches/cycle_tables.py`) to the generated file `docs/cycles.md` or the page only (IR2-3); the valid method (measurement policy, how the cycles are simulated, branches, efficiency, accuracy, determinism, the references and their builds, running the measurements, the overview page, CI, Cortex-M4) to `method.md` without history and without decision numbers; the per-kernel parts (the opponent of a kernel, "where no fair reference exists", the efficiency verdicts, the PSK receiver against GNU Radio) to the kernel and block files; the round sections (`simd128` in cycles, the scalar code, the SIMD paths) to `method.md` as far as they state the method, the rest dropped as history; "Open gaps" to `open-items.md`; then deleted |
| `kernels.md` | 248 | split: the general parts (the one-trait-per-kernel pattern, the numeric contract's general rules, the exact `±1` and `±j` operations, how kernels are tested, the golden vectors, the backends and the contract) to `docs/kernels/README.md`; the accuracy policy to `method.md` (the method) and `rules.md` (what binds, already rules 22 to 25); each kernel section to its kernel file; then deleted |
| `blocks.md` | 326 | split: the block interface, ports, construction, storage, chains, composites, filter design, names and the generated description table (`blocks-table:begin` to `end`, read by `describe.rs`) to `docs/blocks/README.md`; the per-block parts to the block files; then deleted |
| `backends.md` | 114 | split in two steps: step 3 moves the description of `sdrk-kernels-simd` (dispatch, levels, features, relaxed SIMD, limits of the vector paths, how to add a backend) to `architecture.md` (the part about the levels to `docs/kernels/README.md`) and the lines "Not accelerated" and "Without a SIMD path yet" to `docs/kernels/README.md`, with their two readers re-pointed in the same pull request (`cycle_gate::check_backends_doc` and the reading of the file in `check_docs`, `tools/xtask/src/commands.rs` line 135); `backends.md` then keeps only the per-kernel contract lines (lines 29 to 152), which steps 6a to 6d move to the kernel files; the last of them deletes it |
| `architecture.md` | 15 | stays: crates, layers (the layer table generated from `tools/xtask/src/layers.rs` by `cargo xtask check layers --table`, guarded), backends, partitioning, automatic checks |
| `pipeline.md` | 161 | stays, valid state only; its milestone and decision references replaced |
| `testing.md` | 70 | stays; its sections named by milestone ("(M38)", "(M40)", …) renamed by topic; `embedded.md` merged into it (IR2-9) |
| `embedded.md` | 19 | merged into `testing.md`, section "The suite on microcontrollers" (IR2-9) |
| `timing.md` | 23 | stays |
| `wire-format.md` | 9 | stays (the pipeline's wire format, linked from `pipeline.md`) |
| `device.md` | 16 | renamed `io.md` (it describes the crate `sdrk-io`) (IR2-15) |
| `io.md` | 7 | renamed `io-files.md` (it describes the crate `sdrk-io-files`) (IR2-15) |
| `wasm.md` | 21 | renamed `js.md` (the crate `sdrk-js`) (IR2-15); the reference to the parked item of the npm package re-pointed |
| `open-items.md` | 304 | open items only (48 rows open of 179; the 123 closed rows and the closing paragraphs harvested and removed, the 8 parked rows and the 5 parked items of `BACKLOG.md` to the kernel or block files as parked); each item links its kernel or block file; the composite parameter tables (lines 120 to 160) to the block files; new identifiers without milestone names (IR2-7) |
| `decisions-log.md` | 1742 | harvested (1482 rows), deleted |
| `decisions-obsolete.md` | 368 | harvested (305 rows: each is superseded or obsolete; the ledger checks that the superseding decision is itself harvested), deleted |
| `decisions-history.md` | 302 | harvested (432 rows: records; mined for the forms tried and their figures, which the kernel files keep), deleted |
| `PLAN.md` | 32 | the snapshot of the project plan of 2026-10-18 with an external link to the living plan; its phases not yet done go to `docs/roadmap/README.md`; deleted (IR2-9, IR2-17) |
| `signal-analysis-notes.md` | 19 | draft notes, nothing decided, the source of M57: to `docs/roadmap/` as planning input, named by the roadmap index (IR2-9) |
| `tetra-decoder-gaps.md` | 18 | draft, the gap list for a TETRA decoder (M57 onwards): to `docs/roadmap/` as planning input (IR2-9) |
| `releases/0.1.0.md` | 5 | stays unchanged (the record of a shipped release; exempt from the reference check, IR2-10) |

### `docs/milestones/` (105 files, 3.5 MB)

| Files | Count | Target |
| --- | ---: | --- |
| finished M milestones: M00 to M15 with M13.1; M19 to M50 with M24.1, M25.1, M39.1, M40.1, M44.1, M44.1.1, M44.2, M44.3, M44.4 (its deferred §2 to the roadmap), M45.1, M49.1 | 60 | harvested, deleted |
| finished rounds: O1, O2, O3a to O3c, O4, O5, O6a to O6e, O7 to O14, O16 to O18 | 23 | harvested, deleted (the status line of O8 still says "in progress"; O8 is merged, `fdb5e8b3`) |
| `R1-restructure.md`, `RESTRUCTURE-plan.md` | 2 | harvested (the moves table is the key to read the old paths in Git), deleted |
| milestones not yet done: M16, M17, M18, M51 to M56, M57, M58, M58.1, M59 to M63 | 17 | moved to `docs/roadmap/` unchanged in substance; their references to decisions and finished milestones replaced; their copy of the ground rules replaced by a link to `CONTRIBUTING.md` only after the full ground rules stand there (step 4) |
| the ground rules: the section "Ground rules (identical in every milestone)" | 77 copies, about 15 kB each, 11 distinct versions | one harvest unit per numbered sub-rule (`R1.1` to `R9.x`), per table and per paragraph, taken from the newest version (the copy of the milestone file last changed on `main`, found by step 1); the older versions are diffed against it and every difference is a unit of its own (`superseded` by the newest, or binding if only the older copy has it); target `CONTRIBUTING.md` with the numbering of the sub-rules kept (IR2-18): a sub-rule about measurement or process that `rules.md` already states is `superseded` with that rule named, one about the milestone workflow (when a milestone starts, the decisions log, the link to the plan) goes to `docs/roadmap/README.md` or is `superseded` by rule 36 or rule 40, the layer table of R2 is `superseded` by the generated table of `architecture.md`, which R2 links |
| `BACKLOG.md`, `CONVENTIONS-M49-M56.md` | 2 | moved to `docs/roadmap/`; the parked items of `BACKLOG.md` to the kernel and block files; its golden seed ranges to `tests/golden/README.md` |
| `README.md` | 1 | split: the table of the milestones not done and "How to work on a milestone" to `docs/roadmap/README.md`; the seed ranges of the golden vectors to `tests/golden/README.md`, keyed by kernel instead of milestone; the rest (the history of the finished rows) dropped |
| `R2-documents.md` (this file) | 1 | the status of the round while it runs; harvested and deleted after the round (IR2-6) |

### Outside `docs/`

| Where | References today | Target |
| --- | --- | --- |
| Rust code (`*.rs`, 317 files) | 2324 decision numbers, about 1630 milestone names, 233 open-item identifiers | rule numbers, links to kernel or block files, or the reason in words |
| `benches/limits.json` | 5563 decision numbers in 140 distinct reason texts (mostly `info_reason`; 14 `slower_because` and trade texts) | the reason texts rewritten once each, naming the rule or the kernel file |
| `benches/vectorize.json` | 37 decision numbers, milestone names in `_doc` | the same |
| Python (`*.py`, 25 files, mostly `tests/golden`) | 223 decision numbers, 116 milestone names | the same |
| CI and manifests (`*.yml`, `*.yaml`, `*.toml`, `*.sh`, `*.c`) | 134 decision numbers | the same |
| `tests/golden/README.md`, `examples/README.md`, `assets/README.md`, `targets/README.md` | decision numbers and milestone names | the same |
| `crates/sdrk-js/pkg-template/README.md` (the README of the npm package) | none | stays; its links checked; named by the project map (step 11) |
| references to the code rules (`R<n>`, `R<n>.<m>`) | 42 references to sub-rules in 32 files outside the milestone and decision files (`R8.3` 8, `R6.3` 7, `R6.2` 7, `R1.3` 5, `R5.4` 3, `R4.6` 3, `R3.4` 3, `R1.2` 2, `R8.7`, `R8.6`, `R8.2`, `R3.6`); about 140 bare `R1` to `R9` of mixed meaning (the code rules, the round R1, findings of a review named `R1`, the rounding rule of `sdrk-core` called `R7`, the CMA radius `R2`, `Airspy R2`) | each classified by step 1; a reference to a code rule stays if `CONTRIBUTING.md` defines that rule or sub-rule after step 4, else it is rewritten against it; every other meaning rewritten in words or exempt by context ([The reference check](#the-reference-check)) |
| file names | about 200 test and baseline files named by milestone (`kernels_m19.rs`, `tests/suite/tests/*_m44*.rs`, `tests/baseline/m44_1/`, `tools/xtask/tests/m19_counts.rs`, …) | IR2-8 |

The counts are from `git grep` on `d799f1c6` and include some false positives (`Cortex-M4`, `-O3`); step 1 makes them exact.

## The target tree

```
AGENTS.md                 the entry: reading order, project map, where things go, the rule of the map
CONTRIBUTING.md           how to contribute: code rules R1-R9, the pull request flow, versioning
CHANGELOG.md              releases only
README.md                 the project for users
docs/
  README.md               the index of docs/: every document with one line (checked)
  rules.md                every binding rule (no decision numbers, no milestone names)
  method.md               how we measure and judge: the profile, llvm-mca and its three patches,
                          the levels and core models, the opponents and their builds, accuracy,
                          the CI runs, the overview page, the known blind spots
  cycles.md               generated: the cycle tables (or the page only, IR2-3)
  architecture.md         crates, layers (generated table), the SIMD crate, partitioning
  pipeline.md             the pipeline model, validation, runner, groups, schema
  wire-format.md          the wire format of split pipelines
  timing.md               the Timing trait and the time behaviour
  io.md                   the crate sdrk-io (from device.md)
  io-files.md             the crate sdrk-io-files (from io.md)
  js.md                   the crate sdrk-js and the npm package (from wasm.md)
  testing.md              the test crates, the suite, the targets (with embedded.md)
  releasing.md            how a release is made, the publishing order
  open-items.md           open items only, each linking its kernel or block file
  kernels/
    README.md             the index of every kernel with links; the general contract; the levels;
                          the kernels without a SIMD path (the lists cycle_gate checks)
    <kernel>.md           one file per kernel (not per variant)
  blocks/
    README.md             the block interface, ports, chains, composites, filter design, names,
                          the generated description table; the index of every block
    <block>.md            one file per block kind
  roadmap/
    README.md             the milestones not yet done, in order, with their dependencies;
                          how to work on a milestone or round
    M16-….md … M63-….md   the milestones not yet done (moved unchanged in substance)
    BACKLOG.md, CONVENTIONS-M49-M56.md
    signal-analysis-notes.md, tetra-decoder-gaps.md   planning input (IR2-9)
  releases/
    0.1.0.md              unchanged
benches/
  limits.json             status and a short reason naming a rule or a kernel file
  vectorize.json          the same
tests/golden/README.md    the recipes and the seed ranges, keyed by kernel
```

### A kernel file

One file per kernel, named by the kernel (`docs/kernels/fft.md`), covering every variant: the sample types, the scalar entry and the SIMD path of every level. The kernel list is fixed in step 3 from the kernel traits of `sdrk-core` and the entries of `benches/limits.json`: every entry of `limits.json` and of `vectorize.json` maps to exactly one kernel or block file (checked), by these rules in this order:

1. **Fixed list** (in the check, with a test each): `deinterleave*` → `interleave.md`; `rfft_1024*` and `rfft` → `fft.md`; `halfband_ref_fir_decimate*` and `halfband_ref_shifted*` (the workloads of the own-kernel comparison of `real_to_complex`) → `real_to_complex.md`; `channel_bank_channelize` and `channel_bank_ddc` (the channel bank measured through `channelize` and `channel_select` blocks against `ddc` blocks) → `docs/blocks/channelize.md`, linked from `docs/blocks/ddc.md`; `crc16_ccitt_false`, `crc16_x25`, `crc24_adsb`, `crc32` → `crc.md`; `frame_decode` → `frame.md`. `crc.md` and `frame.md` are the functions of `sdrk-proto` (`crc.rs`, `frame.rs`) that are measured like kernels; they live in `docs/kernels/` with the same sections, in group 6c.
2. **Block entries**: a name containing `_block` (`fm_demod_block`, `symbol_demap_qam16_block_liquid`, `qam_mod_qam256_block`, `bit_scramble_in_place_block`, `snr_estimate_block_svr`, `frame_decode_four_block`, `noise_block`, …) → `docs/blocks/<kind>.md`, where `<kind>` is the longest block kind of `all_descriptions()` that the part before `_block` starts with (about 60 entries).
3. **Kernel entries**: every other name → `docs/kernels/<kernel>.md`, where `<kernel>` is the longest kernel file name that the entry starts with (`mag_sq_q15_scalar` → `mag_sq.md`, `convert_out_real_rs8` → `convert_out.md`, `qam_soft_bits_qam16_lut` → `qam_soft_bits.md`); for `vectorize.json` the key up to its first space (`add_real Q15` → `add.md`).

An entry that none of the three rules maps is a finding of the index check. The proposal (IR2-1): a kernel and its `_real`, stereo or format twin share a file (`add.md` holds `add` and `add_real`; `fft.md` holds `fft`, `rfft`, `irfft`; `convert.md` holds `convert` and `convert_real`), about fifty files; the helper traits (`ShiftNeg`, `SyncSample`, `BiquadSample`) go with the kernel that uses them; the QAM constellations with `qam_soft_bits`.

Sections, in this order, each present (with "none" where empty):

1. **Contract**: the trait, the sample types, the numeric contract (rounding, scaling, state, bit-exactness across levels), the reference.
2. **Code**: links to the scalar file and to the SIMD file of each architecture (one file per kernel there since R1); the levels with a SIMD path; the vectorisation expected of the scalar (`vectorize.json`).
3. **Opponents**: per level the library function compared with, its build, the unequal comparisons and why.
4. **Accuracy**: the golden cases, the SNR floors against the f64 reference, the accuracy trades.
5. **Accepted trades**: speed and contract trades, `slower_because` reasons, with their figures and the rule they apply.
6. **Parked**: the items waiting for an input not in sight.
7. **Forms tried**: every form measured and not taken, with its figures (cycles per sample on the two models of the level, or the instruction count where no cycles exist), the level, the outcome and why; the commit or CI run where it was measured instead of a decision number.
8. **Open items**: links to the rows of `open-items.md`.

`limits.json` and `vectorize.json` link the section of the kernel file (`docs/kernels/fft.md#accepted-trades`) where a reason needs more than a sentence.

### A block file

The same for a block kind (`docs/blocks/fm_demod.md`): what the block composes (kernels and inner blocks), the conversion of its public parameters (the tables of `open-items.md` lines 120 to 160 today), its contract and tests, trades, parked items, forms tried, open items. The generated description table stays one table in `docs/blocks/README.md`, guarded by `describe.rs` as today (IR2-2).

## The harvest

### The ledger

`docs/milestones/R2-ledger.tsv` (a working file of the round, deleted in step 13 with the round's tooling) holds one row per **unit**:

| Unit | Source | Identified by |
| --- | --- | --- |
| a decision | the three decision files (2219 rows) | its D number (the rows without a number by file and line) |
| an open item | `open-items.md`, the parked items of `BACKLOG.md` | its identifier |
| a ground rule | the section "Ground rules" of the milestone files (77 copies, 11 versions): every numbered sub-rule, table and paragraph of the newest version, and every difference of an older version | `R<n>.<m>` or `R<n>` and the paragraph's place; a difference by file and line |
| a section | every `##` and `###` section of a finished milestone or round file, of `performance.md` outside the generated block, of `kernels.md`, `blocks.md`, `backends.md`, `PLAN.md` and `docs/milestones/README.md` | file and heading |
| a section of a document reduced in place | every `##` and `###` section of `architecture.md`, `pipeline.md`, `testing.md`, `embedded.md`, `timing.md`, `wire-format.md`, `device.md`, `io.md`, `wasm.md` and of the written parts of `open-items.md` (the paragraphs and the parameter tables outside the item rows), and every paragraph of `CONTRIBUTING.md` | file and heading |

Columns: `unit`, `class`, `target` (file and anchor, or `path:line` of a code comment), `key` (a short verbatim phrase of the target that carries the unit's content, for the check), `note`.

Classes:

| Class | Meaning | Target |
| --- | --- | --- |
| `rule` | binds every contributor, independent of a kernel | `rules.md` (only after the maintainer's acceptance, IR2-11) |
| `method` | how a figure is produced or judged | `method.md` |
| `kernel` | contract, opponent, accuracy, trade, parked item or form tried of one kernel | `docs/kernels/<kernel>.md#<section>` |
| `block` | the same for a block | `docs/blocks/<block>.md#<section>` |
| `doc` | the valid description of a crate, the pipeline, the tools, the tests | the current document of the topic |
| `code` | the reason of a piece of code | a comment at `path:line` |
| `roadmap` | still to be done | `docs/roadmap/…` or `open-items.md` |
| `done` | a specification the code implements and its tests check | the test or the code that shows it (path) |
| `superseded` | replaced by a later unit | the unit that replaces it |
| `history` | a record of its day: a step report, a measurement since measured again, a one-off | none; `note` says why |

A unit may have several rows when its parts go to different places (a decision that sets a rule and accepts a trade of a kernel).

### The checks

`cargo xtask harvest` (a module of `xtask`, removed in step 13):

- `harvest list` writes the units of the source files (the first column of the ledger), so that no unit is missed by hand.
- `harvest check` fails when a unit of the sources has no ledger row; when a row of class `rule`, `method`, `kernel`, `block`, `doc`, `code` or `roadmap` names a target file or anchor that does not exist, or whose `key` is not found verbatim in the target; when a `superseded` row names a unit that is not itself in the ledger with a binding class or as `superseded` further on (no chain ends in nothing); when a `done` row names a path that does not exist; when a `history` row has no `note`.
- `harvest refs` lists every reference in the tracked files outside the sources (decision numbers, milestone names, open-item identifiers) with the ledger row of what it references, so that a comment is rewritten from its target and not from memory.

The check proves that something stands at the target. That the content is complete, and that a unit is not misclassified, is the independent review's part. The main way a binding unit gets lost is a wrong class (a decision in force classed `history` or `done`), so the review reads in full, against the source and the target:

- **every row of a binding class** (`rule`, `method`, `kernel`, `block`, `doc`, `code`, `roadmap`), from whatever source;
- **every row of a source in force, whatever its class**: every row of `decisions-log.md` (in force by definition: a row classed `history`, `done` or `superseded` there needs the reason in `note` and is read with it), every closed and parked row of `open-items.md` and every parked item of `BACKLOG.md`, every ground rule, and every section of the current documents (`performance.md`, `kernels.md`, `blocks.md`, `backends.md`, the documents reduced in place, `CONTRIBUTING.md`).

Only the rows classed `history`, `done` or `superseded` whose source is a record (`decisions-obsolete.md`, `decisions-history.md`, the finished milestone and round files, `PLAN.md`, the milestones README) are sampled: at least one in five, and every one that names a kernel figure, a contract or a parked item. A unit whose content is not fully at its target, and a sampled row whose class is wrong, are findings of the review; one wrong class in a sample makes the review read that source in full.

### What is mined where

- **`decisions-log.md`** (in force): rules, contracts, trades, the reasons of the code. Most rows are `kernel`, `block`, `code` or `method`.
- **`decisions-obsolete.md`**: every row is `superseded` or `history`; the check follows each superseding chain to a unit in force.
- **`decisions-history.md`** and the round files (O, R1): mined for the **forms tried** of each kernel with their figures and outcome; the step reports themselves are `history`.
- **The M milestone files**: mostly `done` (the code and its golden and unit tests implement them); mined for the contracts not yet in `kernels.md`, the golden recipes not yet in `tests/golden`, the parameter semantics not yet in the block descriptions, and deferred parts (`roadmap`).
- **`open-items.md`**: open rows stay (re-identified, IR2-7); closed rows are `kernel`, `block` or `history` by their content; parked rows are `kernel` or `block` (section "Parked").
- **The ground rules**: the newest version is the base; a sub-rule goes to `CONTRIBUTING.md` under its number (IR2-18) unless the ledger row names the rule of `rules.md` or the generated table that already states it; a sub-rule that only an older version has is read against the newest to see whether it was dropped on purpose (then `superseded`) or lost in a copy (then binding).
- **The documents reduced in place** (step 8): a section that stays is `doc` with its own document as target; a section or a sentence dropped as history is `history` with its reason, read in full by the review like every row of a source in force.

## The reference check

`cargo xtask check docs` gets three parts besides today's two (the `backends.md` lists, moved to `docs/kernels/README.md`; `rules.md` without decision numbers, generalised by the third part):

1. **Links.** Every relative link of every tracked Markdown file resolves to a tracked file, and its anchor to a heading of that file (GitHub's anchor rules). Hard from step 1 for the files a step touches, for all from step 13.
2. **The index.** Every file under `docs/` is named by `docs/README.md`, `docs/kernels/README.md`, `docs/blocks/README.md` or `docs/roadmap/README.md`; every kernel trait has its kernel file; every entry of `limits.json` and `vectorize.json` maps to a kernel or block file by the rules of [A kernel file](#a-kernel-file); every block kind of `all_descriptions()` has its block file. Report only until step 13, then hard.
3. **References.** No decision number (`D` followed by digits as a word) and no milestone name (`M` with two digits and its sub-numbers, `O` with a number and its letter, as a word) in the tracked text files. **`R` with a number is not a milestone pattern**: `R1` to `R9` and their sub-rules `R<n>.<m>` are the code rules of `CONTRIBUTING.md`, which stay. A word `R<n>` or `R<n>.<m>` is accepted only if `CONTRIBUTING.md` defines that rule or sub-rule (the check reads its numbering) or a context of the list below matches; a reference to a round is rejected by its context (`round R<n>`, `R<n> step`, `step <n> of R<n>`, `since R<n>`, `in R<n>`, the file names `R<n>-*.md`). Because a bare `R1` may still mean the round, step 1 lists every bare `R<n>` with its context and classifies it (code rule, round, other), and the steps rewrite every one classed round or other. Further exemptions, only these: a milestone name of a file that exists in `docs/roadmap/` (and the roadmap files themselves); `CHANGELOG.md` sections of released versions and `docs/releases/` (records of shipped releases, IR2-10); a fixed list of non-references matched by their context (`Cortex-M<n>`, `-O<n>`, `opt-level`, the channel counts `m<n>_` of the golden vector files of `channelize`, `Airspy R2`, the CMA radius `R2` (`R2 =`, `` `R2` ``, `const R2`), the operand names `R32` and `R64` of the llvm-mca patches, byte strings such as `b"R1"`). The list lives in the check with a test per pattern. Report only (counts per folder) until step 13, then hard. An open-item identifier is accepted only if `open-items.md` has it.

## Steps

Each step is a pull request of its own, small enough to review alone, and leaves `main` green. Every step's acceptance includes:

- `cargo xtask check docs` green (with the parts that are hard at that step) and `harvest check` green for the units the step harvests;
- every link of the files the step touches valid;
- no decision number and no milestone name in the files the step creates or rewrites (the reference part, scoped to them);
- the independent review of the step (rule 37): nothing binding lost (every binding ledger row of the step read against its target), no number or status changed, no test re-pointed or loosened;
- the full CI of the pull request green; a step that touches only Markdown runs the docs-only path of `ci.yml` unless it touches a file a test reads.

| # | Step | Acceptance (in addition) |
| --- | --- | --- |
| 1 | **The tools.** `cargo xtask harvest list`, `check`, `refs`; the three new parts of `check docs` (links hard for touched files; index and references report only); the exact inventory (the counts of this file replaced by the report's); the newest version of the ground rules named and the older versions diffed against it; the list of every bare `R<n>` and `R<n>.<m>` outside the sources with its context and its class (code rule, round, other); `cargo xtask check layers --table`. No document changed. | unit tests of every check, with a negative case each (a missing ledger row, a wrong key, a broken anchor, a stray file, each kind of reference, each exemption, a round named `R<n>`, a code sub-rule that `CONTRIBUTING.md` does not define, an entry of `limits.json` that no mapping rule maps); the report attached to the pull request |
| 2 | **The ledger.** Every unit classified with its planned target; the rule candidates (class `rule` not already in `rules.md`) listed for the maintainer, each with its proposed text and its source units; the conflicts between documents and code listed. No document changed. | `harvest check` finds a row for every unit (targets not yet checked); the review reads every row of a binding class and every row of a source in force whatever its class (every row of `decisions-log.md`, the closed and parked items, the ground rules, the sections of the current documents), and samples only the non-binding rows of the records as [The checks](#the-checks) says; the maintainer answers the rule candidates (IR2-11) before step 4 |
| 3 | **The skeleton and the moves.** `docs/README.md`; `docs/kernels/README.md` and `docs/blocks/README.md` as indexes with the general parts of `kernels.md` and `blocks.md` (the generated block table moved, `describe.rs` and `ci.yml` (`tested_md`) re-pointed); the general part of `backends.md` (the description of `sdrk-kernels-simd`) to `architecture.md` and its levels to `docs/kernels/README.md`; the lists "Not accelerated" and "Without a SIMD path yet" to `docs/kernels/README.md` with `cycle_gate::check_backends_doc` and `check_docs` (`tools/xtask/src/commands.rs` line 135) re-pointed, so that `backends.md` keeps only its per-kernel lines; the empty kernel and block files with their sections; `docs/roadmap/` with `git mv` of the 17 milestones not done, `BACKLOG.md`, `CONVENTIONS-M49-M56.md` and the planning notes (IR2-9), `docs/roadmap/README.md`; the seed ranges to `tests/golden/README.md`; the renames of IR2-15; `embedded.md` into `testing.md`. | the index part hard for `docs/kernels/`, `docs/blocks/`, `docs/roadmap/`; `describe.rs` passes on the new path; `cargo xtask check docs` reads the two lists from `docs/kernels/README.md` and no tool reads `backends.md` (`git grep backends.md -- tools benches .github` gives nothing); every link into the moved files updated |
| 4 | **The rules and how to contribute.** `rules.md` with the accepted rule candidates, rule 40 and rule 36 rewritten (IR2-4, IR2-6), the links to the new documents; `CONTRIBUTING.md` reduced to how to contribute (no plan, no intention, no changelog-like text; R1 and R9 without the decisions log; the summary paragraph replaced by a pointer) and given the full ground rules R1 to R9 with the numbering of their sub-rules kept (IR2-18); the copies of the ground rules in the roadmap files replaced by a link to it; the code references to a sub-rule whose number changes or that moves to `rules.md` rewritten against the new place; `docs/releasing.md` with the release how-to and the publishing order (IR2-14). | every `rule` row of the ledger at its target; every ground-rule unit at its target or `superseded` by a named rule; every `R<n>.<m>` reference in the tracked files resolves to a sub-rule of `CONTRIBUTING.md` (the reference part hard for the code rules); `rules_doc` check green; `CONTRIBUTING.md` names no decision, no milestone, no plan |
| 5 | **The method.** `docs/method.md` from the written parts of `performance.md` (valid state only); the cycle tables to `docs/cycles.md` or the page only (IR2-3), with `benches/cycle_tables.py`, `test_cycle_tables.py`, `verify_cycles_page.py --doc`, `tree.yml` and `own_code.rs` (which lints `performance.md`) re-pointed; `performance.md` left with only its per-kernel parts for steps 6. | `test_cycle_tables.py` and `verify_cycles_page.py` green on the new file; the generated file byte-equal to what the committed records give; every `method` row at its target |
| 6a–6d | **The kernel files**, one pull request per group, in parallel: (a) conversion and arithmetic: `convert`, `convert_out`, `rotate`, `add`, `mul`, `scale`, `oscillate`, `interleave`, `dot`, `dot_complex`, `mag`, `mag_sq`, `power_db`, `window`; (b) filters: `fir`, `fir_decimate`, `fir_interpolate`, `halfband_decimate`, `real_to_complex`, `resample`, `biquad`, `dc_block`, `deemphasis`, `preemph_limit`, `channelize`; (c) transforms, sequences and the measured protocol functions: `fft`, `xcorr_fft`, `scramble`, `gauss_noise`, `crc`, `frame`; (d) demodulation, modulation and loops: `quad_demod`, `agc`, `squelch`, `noise_blank`, `auto_notch`, `stereo_pll`, `stereo_matrix`, `stereo_encode`, `rds_shape`, `fm_mod`, `am_mod`, `symbol_sync`, `costas`, `equalize`, `qam_soft_bits`, `ddc`, `duc`, `fm_demod`. Each: the kernel files filled from `kernels.md`, `backends.md`, `performance.md`, the decision rows, the milestone and round sections and the closed and parked items of its kernels; the references in the code of its kernels (the scalar, SIMD, core and benchmark files), in its `limits.json` and `vectorize.json` entries (by the mapping rules of [A kernel file](#a-kernel-file), the reference baselines and the channel bank included) and in its golden recipes replaced. The last of the four removes `kernels.md`, `backends.md` (by then only its per-kernel lines, step 3) and `performance.md`. | every `kernel` and `code` row of the group at its target; every `limits.json` and `vectorize.json` entry that maps to a file of the group mapped (the index part hard for them); the reference part hard for the group's code files and entries; `limits.json` and `vectorize.json` unchanged but for reason texts (a test or a `jq` diff in the pull request shows that every status, figure and field name is the same); `cargo xtask vectorize --check`, the cycle gate and the release check pass |
| 7a–7d | **The block files**, one pull request per group, in parallel with 6 (85 block kinds of `all_descriptions()`): (a) conversion, arithmetic, tuning and filters (28): `convert`, `convert_out`, `scale`, `add`, `mul`, `delay`, `mag`, `make_complex`, `to_complex`, `real_part`, `imag_part`, `rotate`, `nco`, `dc_block`, `fir`, `biquad`, `decimate`, `interpolate`, `resample`, `halfband_decimate`, `real_to_iq`, `ddc`, `duc`, `channelize`, `channel_select`, `spectrum`, `noise`, `iq_offset`; (b) analog receive and transmit (21): `squelch`, `agc`, `quad_demod`, `fm_demod`, `deemphasis`, `fm_stereo_demod`, `stereo_pll`, `stereo_matrix`, `noise_blank`, `auto_notch`, `am_demod`, `ssb_demod`, `preemph_limit`, `fm_mod`, `fm_stereo_mod`, `am_mod`, `ssb_mod`, `rds_demod`, `rds_decode`, `rds_encode`, `fm_stereo_rds_mod`; (c) digital modulation (22): `symbol_sync`, `symbol_map`, `symbol_demap`, `fsk_mod`, `fsk_demod`, `afc`, `costas`, `equalize`, `psk_mod`, `psk_demod`, `qam_mod`, `qam_demod`, `qam_acquire`, `qam_frame_encode`, `qam_frame_decode`, `pulse_shape`, `pulse_match`, `scramble`, `bit_scramble`, `bit_descramble`, `snr_estimate`, `correlate`; (d) packets and protocols (14): `frame_encode`, `frame_decode`, `hdlc_encode`, `hdlc_decode`, `ook_mod`, `ook_demod`, `adsb_decode`, `adsb_parse`, `morse_encode`, `morse_decode`, `band_pulse_detect`, `sensor_encode`, `sensor_decode`, `pulse_key`. Each: the block files from `blocks.md`, the decision rows, the milestone sections, the parameter tables of `open-items.md`; the references in the code of its blocks and pipeline kinds and in the `_block` entries of `limits.json` that map to its blocks replaced. The last removes `blocks.md`. | every `block` row of the group at its target; every block kind of the group has its file and every `_block` entry of `limits.json` of the group is mapped (the index part hard for them); the reference part hard for the group's files; the description table unchanged |
| 8 | **The other documents and the other code.** `architecture.md` (the generated layer table), `pipeline.md`, `testing.md`, `timing.md`, `wire-format.md`, `io.md`, `io-files.md`, `js.md` reduced to the valid state, every section and every dropped passage a ledger unit (a passage dropped as history has its `history` row with the reason, read in full by the review); the references in the code outside the kernels and blocks (`sdrk-io`, `sdrk-proto`, `sdrk-pipeline`, `sdrk-testkit`, `sdrk-suite`, `sdrk-js`, `tools/xtask`, `tests/golden`, `examples`, `.github`, `targets`, `deny.toml`); the tools that read the decision files switched: `cycle_gate.rs` (`NOT_ACCELERATED` names a decision of `decisions-log.md` today: it names the kernel file instead), `release.rs` (`VERSION_SCAN_SKIP`), `own_code.rs` (the lint of the milestone files). | every `doc` row at its target; every section of the documents reduced in place has its ledger row; no tool reads a file that step 13 deletes (`git grep` of the three decision file names and of `docs/milestones/` in `tools/`, `benches/`, `.github/` gives nothing) |
| 9 | **The file names** (if IR2-8 (a)): the tests and baselines named by milestone renamed by topic; the test count and every test function name unchanged; the lists before and after in the pull request. | `cargo nextest list` before and after differ only in the binary names |
| 10 | **The open items.** `open-items.md` with only the open items, each with its new identifier (IR2-7) and a link to its kernel or block file; the waivers of `limits.json` and the open entries of `vectorize.json` re-pointed to the new identifiers (the only change of those fields: the identifier in the text). | the cycle gate, `vectorize --check` and the release check, which validate the identifiers, pass; every closed and parked unit at its target |
| 11 | **`AGENTS.md`**: the reading order (`rules.md`, `CONTRIBUTING.md`, the kernel or block file of the task, the roadmap file of the round); the project map, folder by folder in one or two lines with a link to `architecture.md`; the checklists "where things go" (a new kernel or variant: contract, scalar code, SIMD paths, bench entry, `limits.json`, `vectorize.json`, golden vectors, tests, kernel file; a new block: code, description, pipeline kind, tests, block file; a new opponent: the reference build, `method.md`, the kernel file; an optimisation round: the specification in `docs/roadmap/`, its harvest at the end; a new document: its index); the rule: no new top-level folder, crate or document outside the map without the maintainer's consent. | every folder of `git ls-files` at the top level and under `crates/`, `benches/`, `tests/`, `tools/`, `targets/` named by the map (a check of `xtask`, hard) |
| 12 | **`CHANGELOG.md`** condensed: `[Unreleased]` as release notes of the user-visible changes since 0.1.0, grouped (kernels, blocks, pipeline, crates and names, tools), without milestone names, decision numbers or round reports; `[0.1.0]` unchanged. | the reviewer checks that every user-visible change of the old section (every public rename, every new kernel, block and kind, every removed item) is in the new one |
| 13 | **The deletion and the hard checks.** Deleted: the three decision files, the 85 files of finished milestones and rounds, `docs/milestones/README.md`, `PLAN.md`, the ledger and `cargo xtask harvest`; `docs/milestones/` gone; the index and reference parts of `check docs` hard everywhere. The list of the deleted files in the pull request, approved by the maintainer (rule 39, IR2-13). | `harvest check` green on the last commit before the deletion (named in the pull request); `check docs` hard and green; `git grep` of every deleted file name outside Git history gives nothing |
| 14 | **The independent review of the round** (rule 37): a second reader takes 50 binding units at random from the ledger of step 13's parent and finds each at its target; the documents read against the code for ten kernels and five blocks at random; then this file is harvested and deleted with the maintainer's approval (IR2-6). | 50 of 50 sampled units found at their targets with their full content; the read-through of the ten kernels and five blocks against the code without findings, or every finding fixed in the pull request or recorded as an open item; `check docs` hard and green |

Order: 1, 2, 3, 4 and 5 in sequence; then 6a to 6d, 7a to 7d and 8 in parallel (each rebases onto the ones merged before it); 9 any time after 3; 10 after 6 and 7; 11 and 12 after 8; 13 after all; 14 last.

## Risks

| Risk | Handling |
| --- | --- |
| A binding unit is lost or shortened in the move | the ledger with its check for every unit; the review of every binding row per step; the deletion only in step 13, on a commit where the check is green; Git keeps every deleted file |
| The documents and the code disagree (a decision describes a form the code no longer has) | the code is the truth of the behaviour; the difference is listed in step 2 and becomes an open item for the maintainer; no code change in this round |
| The review load (2219 decision rows, about 3000 sections, 179 items) | steps by group, parallel; the binding rows and every row of a source in force are read in full; only the non-binding rows of the records (most M sections are `done`) are sampled, and a wrong class in a sample makes the source read in full |
| Other rounds add decisions and milestone references while R2 runs | IR2-12: no other round while steps 2 to 13 run, or new work in the new form from step 4 on |
| Tools read the documents (`describe.rs`, `cycle_gate.rs`, `commands.rs`, `vectorize.rs`, `release.rs`, `own_code.rs`, `cycle_tables.py`, `verify_cycles_page.py`, `ci.yml`) | each is re-pointed in the step that moves what it reads (`cycle_gate.rs` and `commands.rs` for the lists of `backends.md` in step 3, before any step deletes the file); step 8 proves that none reads a deleted file |
| `R<n>` means several things (the code rules R1 to R9 and their sub-rules, the rounds R1 and R2, review findings, the rounding rule `R7` of `sdrk-core`, the CMA radius `R2`, `Airspy R2`) | `R<n>` is not a milestone pattern; a code rule is accepted only if `CONTRIBUTING.md` defines it; step 1 classifies every bare `R<n>` by its context and the steps rewrite the ones that are not code rules; rounds after this one are not named `R<n>` (IR2-19) |
| The full ground rules exist only as 77 copies of 11 versions in the milestone files | a harvest unit per sub-rule from the newest version, the older versions diffed; target `CONTRIBUTING.md` with the numbering kept (IR2-18); the roadmap copies replaced by a link only after the target stands (step 4) |
| False positives of the reference check (`Cortex-M4`, `-O3`, channel counts) | a fixed exemption list by context, with a test per pattern, reported counts before it becomes hard |
| A change slips into a number or a status while a reason text is rewritten | the diff of `limits.json` and `vectorize.json` per step shows only reason strings; the gates run in CI |
| Links from outside (issues, pull requests) point to `docs/kernels.md#…` | accepted: they keep working on the commits they were written against |
| The kernel files grow into history again | the template of a kernel file; the forms tried as a table with figures and outcome, not as a story; the review checks the template |

## Open questions for the maintainer

1. **IR2-1 The granularity of the kernel files.** (a) One file per kernel with its `_real`, stereo and format twins (`add.md` for `add` and `add_real`, `fft.md` for `fft`, `rfft`, `irfft`), about fifty files; (b) one file per kernel trait, about sixty; (c) one file per scalar source file, 34 (`mix.rs` holds several kernels). **Recommendation: (a)**: the twins share contract, opponents and forms, and `kernels.md` already groups them so.
2. **IR2-2 The block files.** (a) One file per block kind (85), the generated description table kept as one table in `docs/blocks/README.md`; (b) a file only for the blocks with knowledge beyond their description, the others only in the table. **Recommendation: (a)**: one rule for all, the index check stays simple, and a block's file is the place for what comes later.
3. **IR2-3 The cycle tables.** (a) A generated file `docs/cycles.md` (the whole file generated, no written text, guarded by `test_cycle_tables.py`); (b) the page only: no tables in the repository's documents, `verify_cycles_page.py` checks the page alone. **Recommendation: (a)**: an agent reads the figures with `grep` without building the page, and the check is the one of today.
4. **IR2-4 The bookkeeping after the decision files (rule 40).** (a) A judgement call is written where its topic lives, in the same pull request: a rule in `rules.md` (by the maintainer), kernel knowledge in the kernel file, block knowledge in the block file, the reason of code in a comment; the round file holds the maintainer's answers while the round runs; no decision numbers; the "why" of a change is in its commit and pull request; (b) a slim numbered log for the rules only; (c) the three files as today. **Recommendation: (a)**: it is the principle of one truth per topic, and it leaves nothing that has to be harvested again.
5. **IR2-5 Where the answers to this specification are recorded.** (a) In this file only (section [Decisions and items](#decisions-and-items)), no D number; (b) D numbers in `decisions-log.md` as rule 40 requires today. **Recommendation: (a)**: the log is harvested by this round; numbers added now would only be harvested again.
6. **IR2-6 The files of rounds after this one.** (a) A round's specification lives in `docs/roadmap/` while it runs; its last step harvests it into the kernel, block and method files and deletes it (this file included, after step 14); (b) the finished round files kept in an archive folder. **Recommendation: (a)**: the same principle as the round itself; Git keeps them.
7. **IR2-7 The identifiers of the open items.** (a) New neutral identifiers (`OI-1`, `OI-2`, …) given in step 10, the map old → new in that pull request only; (b) the identifiers of today, which name milestones (`IO2-27`, `I13.1-12`). **Recommendation: (a)**: (b) keeps milestone names alive in `limits.json` and the code.
8. **IR2-8 The file names with milestone names** (about 200: `kernels_m19.rs`, `tests/suite/tests/*_m44*.rs`, `tests/baseline/m44_1/`, `tools/xtask/tests/m19_counts.rs`, …). (a) Renamed by topic in step 9, every test function name unchanged; (b) kept, the reference check ignores file names. **Recommendation: (a)**: the names otherwise point to files that no longer exist; the rename is mechanical and the test list proves it.
9. **IR2-9 The stray documents.** Confirm or change each row: `PLAN.md` deleted after its open phases go to `docs/roadmap/README.md`; `signal-analysis-notes.md` and `tetra-decoder-gaps.md` to `docs/roadmap/` as planning input (alternative: deleted, Git keeps them); `embedded.md` merged into `testing.md`; `timing.md` and `wire-format.md` kept; `backends.md` split into `architecture.md`, `docs/kernels/README.md` and the kernel files. **Recommendation: as listed.**
10. **IR2-10 Records of shipped releases.** (a) The released sections of `CHANGELOG.md` and `docs/releases/` are exempt from the reference check and stay as shipped; (b) they are rewritten too. **Recommendation: (a)**: they describe a release as it was made.
11. **IR2-11 The rule candidates.** The harvest finds binding units that are not in `rules.md`. (a) `rules.md` takes only general rules; a kernel- or block-specific exception or trade goes to its kernel or block file and names the rule it applies; the maintainer answers the list of general candidates of step 2, each yes or no; (b) every binding unit of class `rule` goes to `rules.md`. **Recommendation: (a)**: `rules.md` stays short enough to be read first.
12. **IR2-12 Other rounds during R2.** (a) No other round while steps 2 to 13 run; (b) other rounds may run, writing in the new form (no D numbers, kernel files) from step 4 on, and rebasing onto each step. **Recommendation: (a)**: the ledger stays complete and the steps do not chase moving sources.
13. **IR2-13 The approval of the deletions.** (a) The go for this specification approves exactly the deletions listed in step 13 (and the moves of steps 3 to 8), carried out only after the harvest check is green; (b) a separate explicit approval at step 13. **Recommendation: (b)**: rule 39 asks for an explicit approval, and the list is final only then.
14. **IR2-14 The release how-to.** (a) `docs/releasing.md` (the steps of a release and the publishing order), `CONTRIBUTING.md` points to it; (b) both stay in `CONTRIBUTING.md`. **Recommendation: (a)**: `CONTRIBUTING.md` is for every contributor, a release only for the maintainer.
15. **IR2-15 The names of the crate documents.** (a) Named by their crate: `device.md` → `io.md`, `io.md` → `io-files.md`, `wasm.md` → `js.md`; (b) the names of today. **Recommendation: (a)**: after R1 `device.md` describes `sdrk-io` and `io.md` describes `sdrk-io-files`, which misleads.
16. **IR2-16 The decision numbers in `limits.json` reason texts that are shared by hundreds of entries** (`info_reason` of every scalar entry at a SIMD level, 889 entries). (a) Rewritten to name the rule (for example "rule 12"); (b) the `info_reason` of the scalar entries generated by `xtask` from the rule and not stored. **Recommendation: (a)** in this round (no tool change in a docs round); (b) can follow.
17. **IR2-17 The external link to the living plan** (in `PLAN.md` and `docs/milestones/README.md`). (a) Dropped with `PLAN.md`; `docs/roadmap/README.md` is the plan of what is not done; (b) kept in `docs/roadmap/README.md`. **Recommendation: (a)**: one truth per topic; the external snapshot is from 2026-10-18.
18. **IR2-18 The full ground rules.** The numbered sub-rules (`R1.1` to `R9.x`: the host platforms, the naming rule, the layer rules, determinism `R6.2` and `R6.3`, the test vectors `R8.2` to `R8.7`, …) exist only as copies in the milestone files; `CONTRIBUTING.md` has a summary; 42 references outside the milestone and decision files (code, tests, golden recipes, CI and documents) cite the sub-rules. (a) `CONTRIBUTING.md` takes the full ground rules with the numbering of the sub-rules kept, so that the references stay valid; what `rules.md` or the generated layer table of `architecture.md` already states is linked, not repeated; the milestone-workflow parts go to `docs/roadmap/README.md`; (b) the sub-rules go to `rules.md` as numbered rules and the code references are rewritten to rule numbers; (c) only the summary stays, the sub-rules are distributed to the documents of their topics (`architecture.md`, `testing.md`, `tests/golden/README.md`) and the references link those. **Recommendation: (a)**: the code rules stay one topic in one place, the references need no rewrite, and `rules.md` stays the rules of measurement, judgement and process.
19. **IR2-19 The names of the rounds.** `R<n>` names both the code rules R1 to R9 and the rounds R1 and R2, so a reference check cannot tell them apart. (a) Rounds after this one are named by their topic (the file `docs/roadmap/<topic>.md`, no letter and number), the code rules keep `R1` to `R9`; (b) the code rules are renamed (for example `C1` to `C9`) and every reference to them rewritten; (c) both stay and the check relies on the context only. **Recommendation: (a)**: the sub-rules are cited 42 times outside the milestone and decision files, the rounds after their harvest nowhere.

## Decisions and items

No decision numbers are reserved for the round (IR2-5). The maintainer's answers to the questions above are recorded here, verbatim with an English translation, when given.

| Item | Question | Decision |
| --- | --- | --- |
| IR2-1 to IR2-19 | the open questions above | open |

## Progress

Not started. The specification awaits the maintainer's answers and go.
