# R2 — the restructure of the documents

> Plan: [RESTRUCTURE-plan.md](RESTRUCTURE-plan.md#after-the-code-the-documents-the-maintainers-order-of-2026-12-17) · Follows [R1](R1-restructure.md) · Items IR2-n (below)

> **Status: specified, awaiting the maintainer's go (2026-12-21).** The maintainer's orders of 2026-12-21: "ja, r1-step9-rebased löschen und Doku-Spec schreiben" and, after his principles of the same day ([Decisions and items](#decisions-and-items)), "ja, Spec so umbauen lassen". This file is the specification only: nothing is moved or deleted by it. The implementation starts after the answers to the [open questions](#open-questions-for-the-maintainer) and an explicit go (rule 36 of [rules.md](../rules.md#10-process)).

## Goal

Slim the documents down: much less text, small specific files, nothing said twice.

1. **Each fact once.** What holds project-wide stands in exactly one generic document (`rules.md`, `method.md`, `CONTRIBUTING.md`, `architecture.md`, …) and is not explained again anywhere. A kernel or block file holds only what exists for that kernel or block.
2. **Small files, no monoliths.** No document that grows without bound; specific content is split into the file of its kernel or block.
3. **The valid state, not the history.** Git keeps the history.
4. **Measurements are data.** Results live in the JSON records under `benches/`; the HTML page is generated from them. No Markdown holds measured figures.
5. **Two kinds of decision.** A decision about one kernel or block goes into its file with its reason; a project-wide decision goes into `rules.md` (a rule, by the maintainer) or the one generic document of its topic. No decision log.
6. **Open items are GitHub issues**, labelled `kernel:<name>`, `block:<name>` or `project`. No document lists issues.
7. **No references to things that go.** No decision number anywhere, no milestone name outside the roadmap; guarded by `cargo xtask check docs`.

## Scope

In scope: the harvest and deletion of the decision files, the files of finished milestones and rounds and `open-items.md`; the new structure ([The target tree](#the-target-tree)); the current documents reduced to the valid state; `AGENTS.md`, `CONTRIBUTING.md`, `CHANGELOG.md`; the references to decision numbers, milestone names and open-item identifiers in code comments, manifests, CI files, scripts and the JSON data; the tools that read the moved files; the extended `check docs`.

Out of scope:

- **The JSON data** (`benches/limits.json`, `benches/vectorize.json`, `benches/results/*`) is not documentation. Its structure, fields, statuses, figures and texts stay; the only change is that a reference to a decision number, a milestone name or an open item is replaced (by a rule number, a kernel or block file, or an issue number) or removed.
- No change of code behaviour, kernel, contract, test, limit, gate or record. Where a document and the code disagree, the code is not changed: the difference becomes an issue.
- No new rule without the maintainer (rules.md: "A rule is changed by the maintainer only").
- `README.md` beyond its links, `docs/releases/0.1.0.md`, the content of the cycles page (`benches/cycles_page.py`).
- No release; v0.2.0 follows this round.

## Method

- **Nothing binding is lost.** Every unit of a harvested or reduced file gets a row in the harvest ledger with its class and target; the harvest check proves the target holds it; the independent review of each step reads every binding row against its target (rule 37). A unit is dropped only with a class that says why.
- **No duplication.** A unit whose content a generic document already states is classed `superseded` with that place as target, not copied. The review of every step checks that the step's files restate nothing of a generic document or of each other.
- **Less text.** Every step reports the size of the written Markdown it touches before and after (`cargo xtask harvest size`); the net is clearly shorter.
- **The code is the truth** of what the code does; a decision that describes the code is checked against it before it is written into a kernel file.
- **The answers to this specification** are recorded in this file, without decision numbers.
- **Replaces over tracked files only**, by hand per kernel or block group with the list of changed references in the pull request.
- **Locally only the short checks**; CI runs the rest. No step measures anything.
- **One pull request per step**, branch cut from `origin/main` (`--no-track`), independent review, rebase merge by the maintainer (rules 37, 38). Nothing is deleted without the maintainer's approval of the list (rule 39).

## Inventory today

On `main` `d799f1c6`, size in kB; step 1 makes the counts exact.

| File | kB | Target |
| --- | ---: | --- |
| `docs/decisions-log.md` | 1742 | harvested (1482 rows), deleted |
| `docs/decisions-obsolete.md` | 368 | harvested (305 rows, `superseded` or `history`), deleted |
| `docs/decisions-history.md` | 302 | mined for the forms tried, deleted |
| `docs/performance.md` | 784 | the cycle tables (542 kB) dropped (the page has them); the valid method to `method.md`; per-kernel parts to the kernel files; deleted |
| `docs/blocks.md` | 326 | general part to `docs/blocks/README.md` with the generated description table; clock drift to `timing.md`; specific parts to block files; deleted |
| `docs/open-items.md` | 304 | open and parked items to issues; closed items harvested; parameter tables of composites to the block files; deleted |
| `docs/kernels.md` | 248 | general contract to `docs/kernels/README.md`; specific parts to kernel files; deleted |
| `docs/backends.md` | 114 | description of `sdrk-kernels-simd` to `architecture.md`; the lists "Not accelerated" and "Without a SIMD path yet" dropped (`NOT_ACCELERATED`, `SIMD_OWED` in `not_accelerated.rs` are the source) with `check_backends_doc`; deleted |
| `docs/pipeline.md`, `testing.md`, `timing.md`, `wire-format.md`, `architecture.md` | 161, 70, 23, 9, 15 | stay, reduced to the valid state; the per-kind cost formulas of `pipeline.md` dropped (the factories compute them), its clock drift to `timing.md` |
| `docs/embedded.md` | 19 | merged into `testing.md` |
| `docs/device.md`, `io.md`, `wasm.md` | 16, 7, 21 | renamed by crate: `io.md`, `io-files.md`, `js.md` (IR2-10) |
| `docs/PLAN.md` | 32 | open phases to `docs/roadmap/README.md`; deleted (IR2-6) |
| `docs/signal-analysis-notes.md`, `tetra-decoder-gaps.md` | 19, 18 | to `docs/roadmap/` as planning input (IR2-6) |
| `docs/rules.md` | 18 | stays; takes the accepted rule candidates; rules 36 and 40 rewritten by the maintainer |
| `docs/milestones/`: 85 files of finished milestones and rounds, `RESTRUCTURE-plan.md`, `README.md` | ~3400 | harvested, deleted |
| `docs/milestones/`: 17 milestones not done | — | moved to `docs/roadmap/`; their copies of the ground rules replaced by a link |
| `docs/milestones/BACKLOG.md` | — | every open or parked item to an issue; deleted |
| `docs/milestones/CONVENTIONS-M49-M56.md` | — | harvested: project-wide conventions to their generic document; deleted |
| ground rules: 77 copies in milestone files, 11 versions | ~15 each | the newest version, diffed against the older, to `CONTRIBUTING.md` with the sub-rule numbers (IR2-12) |
| `CONTRIBUTING.md` | 5 | how to contribute and the ground rules; release how-to to `docs/releasing.md` (IR2-9) |
| `CHANGELOG.md` | 316 | `[Unreleased]` condensed to release notes; `[0.1.0]` unchanged |
| `AGENTS.md` | 1 | the reading order, the project map, where things go |

References outside `docs/` (counts from `git grep`, with false positives such as `-O3`): Rust about 2324 decision numbers, 1630 milestone names, 233 open-item identifiers; `limits.json` 5563 decision numbers in 140 distinct texts; `vectorize.json` 37; `benches/results/` a few; Python 223 and 116; CI and manifests 134; about 200 file names with milestone names (IR2-5); 42 references to ground sub-rules (`R8.3`, `R6.2`, …) and about 140 bare `R<n>` of mixed meaning (IR2-13).

## The target tree

```
AGENTS.md            reading order, project map, where things go
CONTRIBUTING.md      how to contribute, ground rules R1-R9 with sub-rules
CHANGELOG.md         releases only
docs/
  README.md          index of docs/, one line per file (checked)
  rules.md           every binding project-wide rule
  method.md          how we measure and judge (no results)
  architecture.md    crates, layers (generated table), the SIMD crate
  pipeline.md  wire-format.md  timing.md  testing.md
  io.md  io-files.md  js.md  releasing.md
  kernels/
    README.md        the general contract, the index
    <kernel>.md      only where the kernel has specific content
  blocks/
    README.md        the block interface, chains, composites, names, the generated
                     description table, the index
    <block>.md       only where the block has specific content
  roadmap/
    README.md        what is not done, in order; how to work on a round
    M16-… … M63-…, planning notes
  releases/0.1.0.md  unchanged
tests/golden/README.md   how golden vectors are made (seeds and recipes stay in the case code)
```

### One owner per topic

| Topic | Owner | Not restated in |
| --- | --- | --- |
| what is judged and gated, per level | `rules.md` | every other file |
| how it is measured | `method.md` | kernel files, `testing.md` |
| SIMD levels, dispatch, the SIMD crate | `architecture.md` | `kernels/README.md`, `method.md` |
| kernels not accelerated, SIMD owed | `NOT_ACCELERATED`, `SIMD_OWED` (code) | any document |
| the general kernel contract | `kernels/README.md` | kernel files |
| block interface, chains, composites, names | `blocks/README.md` | `pipeline.md` (links) |
| graph model, validation, build limits, cost model, runner | `pipeline.md` | block files |
| cost of a block kind | its factory (code) | any document |
| clock drift, latency, sample timing | `timing.md` | `pipeline.md`, `blocks/README.md` |
| golden vectors | `tests/golden/README.md`; seeds and recipes in `sdrk_golden/cases/` | kernel files |

### A kernel file

One file per kernel with its twins (IR2-1), only if the kernel has something specific to say. At most three sections, each left out when empty:

1. **Contract**: only the points that differ from or add to the general contract of `docs/kernels/README.md` (rounding, scaling, state).
2. **Decisions**: only a decision in force with no home in the JSON data or the code (a scalar form or SIMD structure chosen, a contract point settled), in one or two sentences with its reason, naming the rule it applies. A reason that `limits.json` already holds (`contract_trade`, `accuracy_trade`, `slower_because`, `unequal`, `info_reason`) or `NOT_ACCELERATED` holds stays there; the ledger classes it `superseded` with that entry as target.
3. **Forms tried**: as IR2-14 decides.

Not in a kernel file: links to the code, the opponents per level, accuracy floors (in the tests and `limits.json`), measured accuracy, limits or statuses, issues, history.

### A block file

Only for a block kind with specific content: what it composes where the description does not say it, the conversion of its public parameters (today in `open-items.md`), its decisions as for a kernel file. The descriptions stay generated in the one table of `docs/blocks/README.md`, guarded by `describe.rs`.

## The harvest

### The ledger

`docs/milestones/R2-ledger.tsv` (a working file, deleted with the round's tooling) has one row per unit: a decision row, an open item, a ground sub-rule (and each difference of an older copy), or a `##`/`###` section of a harvested or reduced file. Columns: `unit`, `class`, `target`, `key` (a short verbatim phrase of the target), `note`.

| Class | Target |
| --- | --- |
| `project` | `rules.md` (after the maintainer's acceptance) or the generic document of the topic |
| `kernel`, `block` | the section of the kernel or block file |
| `code` | a comment at `path:line` |
| `issue` | a GitHub issue (number after step 10) |
| `roadmap` | `docs/roadmap/…` |
| `done` | the test or code that implements it |
| `superseded` | the unit, document, code or JSON entry that already states it |
| `history` | none; `note` says why |

### The checks

`cargo xtask harvest` (removed in step 13): `list` writes the units of the sources; `check` fails on a unit without a row, a target or `key` not found, a `superseded` chain that ends in nothing, a `done` path that does not exist, a `history` row without `note`; `refs` lists every reference outside the sources with the row it points to; `size` reports the bytes of written Markdown per file.

The review reads in full every row of a binding class and every row of a source in force (`decisions-log.md`, `open-items.md`, the ground rules, the current documents), whatever its class; of the records (`decisions-obsolete.md`, `decisions-history.md`, finished milestone and round files, `PLAN.md`) it samples one in five non-binding rows and every one that names a figure, a contract or a parked item; a wrong class in a sample means that source is read in full.

## The reference check

`cargo xtask check docs` gets, besides today's parts:

1. **Links**: every relative link and anchor of a tracked Markdown file resolves.
2. **Index**: every file under `docs/` is named by its index (`docs/README.md`, `kernels/README.md`, `blocks/README.md`, `roadmap/README.md`).
3. **References**: no decision number (`D<digits>`) and no milestone name (`M<nn>…`, `O<n>…`) as a word in tracked text files. `R<n>` and `R<n>.<m>` pass only if `CONTRIBUTING.md` defines that rule or a listed context matches. Exempt from milestone names only: the roadmap files and names of files there; exempt from both: the released sections of `CHANGELOG.md` and `docs/releases/` (IR2-7), and a fixed list of non-references by context (`Cortex-M<n>`, `-O<n>`, `Airspy R2`, the CMA radius `R2`, the llvm-mca operands `R32`/`R64`, the golden file channel counts `m<n>_`, byte strings), each with a test.

Report only until step 13, then hard; links hard from step 1 for the files a step touches.

## Open items to issues

Step 2 proposes the list of issues: one per open or parked item of `open-items.md` and `BACKLOG.md`, with title, label (`kernel:<name>`, `block:<name>`, `project`; `parked` for parked items, IR2-3) and a short body. Creating issues is outward-facing: step 10 opens them only after the maintainer approves the list. Then every reference to an old identifier (the waivers of `limits.json`, the open entries of `vectorize.json`, `SIMD_OWED`, code comments) becomes `#<n>`, the tools that check identifiers against `open-items.md` (`cycle_gate.rs`, `vectorize.rs`, `release.rs`, `own_code.rs`, `not_accelerated.rs`, `count.rs`) check issue references instead (IR2-2), each `SIMD_OWED` entry names its issue, and `open-items.md` and `BACKLOG.md` are deleted.

## Steps

Every step's acceptance includes: `check docs` green with the parts hard at that step and `harvest check` green for its units; no decision number or milestone name in the files it creates or rewrites; the independent review (rule 37): nothing binding lost, **no duplication**, no number or status changed, no test re-pointed or loosened; a file deleted only on the maintainer's approval of the step's list (rule 39, IR2-8); **the size of its written Markdown before and after in the pull request, net clearly shorter**; full CI green.

| # | Step | Acceptance (in addition) |
| --- | --- | --- |
| 1 | **Tools**: `harvest list`, `check`, `refs`, `size`; the new parts of `check docs`; the exact inventory; the newest ground rules named and the older diffed; every bare `R<n>` classified. No document changed. | unit tests with a negative case for each check and each exemption |
| 2 | **Ledger**: every unit classified with its target; the rule candidates with proposed text; the proposed issue list; the conflicts between documents and code. No document changed. | a row for every unit; the review as [The checks](#the-checks); the maintainer answers the rule candidates and approves the issue list |
| 3 | **Skeleton and moves**: `docs/README.md`, `kernels/README.md`, `blocks/README.md` with the general parts of `kernels.md`, `blocks.md`, `backends.md` (the generated block table, `describe.rs`, `ci.yml` and `check_docs` re-pointed; `cycle_gate::check_backends_doc` removed); the round specifications not done to `docs/roadmap/` by `git mv`; `tests/golden/README.md` reduced to the method; the renames; `embedded.md` into `testing.md` (deleted). | no tool reads `backends.md`; the index part hard for the new folders |
| 4 | **Rules and contributing**: the accepted rule candidates and rules 36 and 40 as the maintainer words them; `CONTRIBUTING.md` with the ground rules (IR2-12), the roadmap copies replaced by a link; `docs/releasing.md`. | every `project` row of the step at its target; every `R<n>.<m>` reference resolves |
| 5 | **Method**: `method.md` from the written parts of `performance.md`; the generated tables dropped with their generator and its test (`cycle_tables.py`, `test_cycle_tables.py`, the `--doc` mode of `verify_cycles_page.py`, `tree.yml`, `own_code.rs` re-pointed). | the page still generated from the records; no tool reads `performance.md`'s tables |
| 6 | **Kernel files**, one pull request per kernel family of `kernels/README.md`, in parallel: the files, the references in the family's code and its JSON entries replaced. The last removes `kernels.md`, `backends.md`, `performance.md`. | every `kernel` and `code` row of the family at its target; the JSON diff shows only replaced references |
| 7 | **Block files**, the same per block family; the last removes `blocks.md`. | every `block` row at its target; the description table unchanged |
| 8 | **The other documents and code**: `architecture.md`, `pipeline.md`, `testing.md`, `timing.md`, `wire-format.md`, `io.md`, `io-files.md`, `js.md` reduced; the references in the remaining crates, tools, tests, examples, CI and the decision numbers in the roadmap; `cycle_gate.rs` (`NOT_ACCELERATED`) and `release.rs` no longer read decision files. | no tool reads a file step 13 deletes |
| 9 | **File names** (if IR2-5 (a)): tests and baselines renamed by topic. | `cargo nextest list` differs only in binary names |
| 10 | **Issues**: the approved issues opened; references replaced; the tools switched (IR2-2); `open-items.md` and `BACKLOG.md` deleted. | gates pass; every open and parked item has its issue |
| 11 | **`AGENTS.md`**: reading order, project map, where things go (new kernel, block, opponent, round, document); no new top-level folder, crate or document outside the map without the maintainer. | every top-level folder and crate named by the map (checked) |
| 12 | **`CHANGELOG.md`**: `[Unreleased]` as grouped release notes. | every user-visible change of the old section is in the new one |
| 13 | **Deletion**: the decision files, the finished milestone and round files, `docs/milestones/`, `PLAN.md`, `CONVENTIONS-M49-M56.md`, the ledger and `harvest`; all parts of `check docs` hard. | `harvest check` green on the parent commit; no deleted file named anywhere |
| 14 | **Round review** (rule 37): 50 random binding units found at their targets; ten kernels and five blocks read against the code; then this file deleted with the maintainer's approval (IR2-4). | 50 of 50; findings fixed or opened as issues |

Order: 1 to 5 in sequence; 6, 7, 8 in parallel; 9 after 3; 10 after 6 and 7; 11, 12 after 8; 13 after all; 14 last.

## Risks

| Risk | Handling |
| --- | --- |
| A binding unit lost | ledger, check, full review of binding rows; every deletion on the maintainer's approval of the step's list |
| Text duplicated or regrown | the kernel and block templates; the review checks duplication; size reported per step |
| Documents and code disagree | the code holds; the difference becomes an issue |
| Other rounds add references meanwhile | IR2-11 |
| A tool reads a moved file | re-pointed in the step that moves it; step 8 proves none reads a deleted file |
| A number or status changes in the JSON data | the diff per step shows only replaced references; gates in CI |

## Open questions for the maintainer

1. **IR2-1 Kernel file granularity.** (a) One file per kernel with its `_real`, stereo and format twins (`add.md` for `add` and `add_real`), only where there is specific content; (b) one per kernel trait; (c) one per scalar source file. **Recommendation: (a)**: the twins share their specifics.
2. **IR2-2 Checking issue references in the data and tools** (today the gates check identifiers against `open-items.md`). (a) Offline only the form `#<n>`; a CI job checks with `gh` that every named issue exists and is open; (b) the form only; (c) a committed list of open issues. **Recommendation: (a)**: (c) is a duplicate that goes stale, (b) misses closed issues.
3. **IR2-3 Parked items.** (a) Issues with the label `parked` besides their kernel, block or project label; (b) a section in the kernel file. **Recommendation: (a)**: files list no issues.
4. **IR2-4 Round specifications after this one.** (a) In `docs/roadmap/` while the round runs; its last step moves what is specific into kernel and block files and deletes it; (b) kept in an archive folder. **Recommendation: (a)**: Git keeps them.
5. **IR2-5 File names with milestone names** (about 200, `kernels_m19.rs`, `tests/baseline/m44_1/`, …). (a) Renamed by topic (step 9), test functions unchanged; (b) kept, the check ignores file names. **Recommendation: (a)**.
6. **IR2-6 Stray documents.** `PLAN.md` deleted after its open phases go to the roadmap, its external link to the 2026-10-18 plan dropped; `signal-analysis-notes.md` and `tetra-decoder-gaps.md` to `docs/roadmap/` (alternative: deleted); `embedded.md` into `testing.md`. **Recommendation: as listed.**
7. **IR2-7 Released records.** (a) The released sections of `CHANGELOG.md` and `docs/releases/` stay as shipped and are exempt from the check; (b) rewritten. **Recommendation: (a)**.
8. **IR2-8 Approval of the deletions.** Steps 3, 6, 7, 10 and 13 delete files. (a) The go for this specification approves them all; (b) a separate approval of each step's list before its pull request is merged. **Recommendation: (b)** (rule 39).
9. **IR2-9 Release how-to.** (a) `docs/releasing.md`, `CONTRIBUTING.md` points to it; (b) stays in `CONTRIBUTING.md`. **Recommendation: (a)**: only the maintainer releases.
10. **IR2-10 Crate document names.** (a) By crate: `device.md` → `io.md`, `io.md` → `io-files.md`, `wasm.md` → `js.md`; (b) as today. **Recommendation: (a)**: today's names mislead after R1.
11. **IR2-11 Other rounds during R2.** (a) None while steps 2 to 13 run; (b) allowed, writing in the new form from step 4. **Recommendation: (a)**: the sources do not move under the ledger.
12. **IR2-12 The ground rules.** The sub-rules (`R1.1` to `R9.x`) exist only as copies in the milestone files and are cited 42 times. (a) `CONTRIBUTING.md` takes them with their numbers, linking instead of repeating what `rules.md` or `architecture.md` states; (b) into `rules.md` as numbered rules, references rewritten; (c) spread over the topic documents. **Recommendation: (a)**: the references stay valid.
13. **IR2-13 Round names.** `R<n>` names both the ground rules and the rounds R1, R2. (a) Later rounds are named by topic; (b) the ground rules renamed (`C1` to `C9`); (c) both stay, the check uses context only. **Recommendation: (a)**.
14. **IR2-14 Forms tried in a kernel file.** Measurement results need no Markdown, yet a form not taken without a note invites trying it again. (a) No list; (b) a short list without figures: form, level, the CI run or commit that measured it, why not taken; (c) the same with figures (cycles per sample). **Recommendation: (b)**: the reason is a kernel decision, the figure stays in the record the run names.

## Decisions and items

The maintainer's answers are recorded here, verbatim with a translation; no decision numbers.

| Item | Decision |
| --- | --- |
| Principles (2026-12-21) | "wir müssen bei der ganzen umstrukturierung den fokus auf 'entschlacken' legen! […] was wir auf keinem fall wollen ist dopplung -- generisches bleibt in einer generischen beschreibung. […] messergebnisse brauchen kein markdown, diese liegen in machinenlesbarem json hier und daraus generieren wie eine html seite, mehr nicht! entscheidungen müssen in zukunft in zwei kategorieren unterteilt werden: eine entscheidung für einen bestimmten kernel/block oder für das ganze projekt. […] open-items sollen mehr nach github issues wandern." (Slim down; no duplication, the generic stays in one generic description; measurement results need no Markdown, they stay in JSON with a generated HTML page; decisions in two categories, per kernel or block or project-wide; open items to GitHub issues.) This settles the former questions on block files (only where needed), the cycle tables (no Markdown), the decision log (none), where answers are recorded (here) and new open-item identifiers (issue numbers instead). |
| JSON data (2026-12-21) | "die limits.json ist keine dokumentation! diese hält den gemessen IST-Zustand fest und dient zur generiereung von HTML seiten. die struktur der datei ist kein thema für eine doku optimierung -- ausgenommen verlinkte nummern müssen weg/angepasst werden" (`limits.json` is not documentation but the measured state for the HTML pages; its structure is not a topic of this round, except that linked numbers are removed or adjusted.) |
| IR2-1 to IR2-14 | open |

## Progress

Not started. The specification awaits the maintainer's answers and go.
