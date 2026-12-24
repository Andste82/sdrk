# R2 — the restructure of the documents

> Follows R1, the restructure of the code.

> **Status: specified, all questions answered, not started (2026-12-21).** The maintainer's orders of 2026-12-21: "ja, r1-step9-rebased löschen und Doku-Spec schreiben", "ja, Spec so umbauen lassen" and, after his answers ([Decisions](#decisions)), "ja, Antworten in die Spec einarbeiten und mergen ... noch nicht starten!" (work the answers into the spec and merge it; do not start yet). The implementation starts on his explicit go (rule 36 of [rules.md](../rules.md#10-process)).

## Goal

Slim the documents down: much less text, small specific files, nothing said twice.

1. **Each fact once.** What holds project-wide stands in exactly one generic place and is not explained again. A kernel or block file holds only what exists for that kernel or block.
2. **Small files, no monoliths.** Specific content goes into the file of its kernel, block or crate.
3. **The valid state, not the history.** Git keeps the history.
4. **Measurements are data.** Results live in the JSON records; the HTML page is generated from them. No Markdown holds measured figures.
5. **Two kinds of decision.** A rule (`R###`, project-wide, in `rules.md`) or a kernel or block decision (`K-…`, `B-…`, in its file). No decision log, no new `D` number ever.
6. **Open work is a GitHub issue.** No document lists issues.

## Identifiers

| Kind | Form | Where | Numbering |
| --- | --- | --- | --- |
| Rule | `R###` (`R001`, …) | `docs/rules.md`, the only rule file | fixed, never reused: today's rules 1 to 43 in order (6a and 12a get their own numbers), then the ground rules R1 to R9 with their sub-rules; the ledger maps every old number |
| Kernel decision | `K-<kernel>-<n>` (`K-fft-1`) | `docs/kernels/<kernel>.md` | per file, from 1, never reused |
| Block decision | `B-<block>-<n>` | `docs/blocks/<block>.md` | per file, from 1, never reused |
| Open work | `#<n>` | GitHub issue | by GitHub |

- **Code** (Rust sources and comments, `tools/`, CI files, manifests, scripts) names only `R###`, `K-…`, `B-…`.
- **An issue is named only by a waiver**: a waiver of `limits.json` and an open entry of `vectorize.json` (which counts as a waiver). A waiver means "accepted for now, must be fixed" and always names an open issue; a decision alone does not do (the accuracy waivers of `fir_decimate_scalar`, `deemphasis_scalar` and `fm_demod_scalar` and the `waiver` of `fft_64` at `avx2-runtime` name #377, #378, #379 and #376). The entries of `vectorize.json` decided as not possible or rejected are no waivers: `vectorize.json` gets a category for decided cases, citing the decision instead of an issue. No figure, limit or verdict changes.
- **After R2** no machine check reads the documents for old identifiers (the maintainer, 2026-12-24, [Decisions](#decisions)): step 13 proves once, on its parent commit, that every old reference is at its place; later changes keep the documents clean by review. `#<n>` is checked for its form offline and for an open issue with `gh` in CI.
- **Round specifications** from now on live in the round's GitHub issue, not in a file; rounds are named by topic.

## Scope

In scope: the harvest and deletion of the decision files, `open-items.md`, `docs/milestones/` and the documents listed below; the target tree; `AGENTS.md`, `CONTRIBUTING.md`, `CHANGELOG.md`; the references in code, manifests, CI files, scripts and the JSON data; the tools that read moved files; the extended `check docs`; the 21 issues.

Out of scope:

- **The JSON data** (`benches/limits.json`, `benches/vectorize.json`, `benches/results/*`) is not documentation: structure, figures and statuses stay. Changed only: references (replaced by `R###`, `K-…`, `B-…` or an issue, or removed), the four waivers that cited only a decision (to their issue) and the decided category of `vectorize.json`.
- No change of code behaviour, kernel, contract, test, limit or gate, except the removal of the tools whose sources go (`check_backends_doc` in step 3; `cycle_tables.py`, `test_cycle_tables.py` and the `--doc` mode of `verify_cycles_page.py` in step 5). Where a document and the code disagree, the code holds and the difference becomes an issue.
- `README.md` beyond its links, the cycles page generator, any release (v0.2.0 follows).

## Method

- **Nothing binding is lost.** Every unit of a harvested file gets a row in the ledger with class and target; `harvest check` proves the target holds it; the review of each step reads every binding row against its target (rule 37).
- **No duplication.** A unit already stated by its generic place is classed `superseded`, not copied; the review checks every step for restatements.
- **Less text.** Every step reports the size of the Markdown it touches before and after (`cargo xtask harvest size`); the net is clearly shorter.
- **The code is the truth.** A decision describing code is checked against it before it is written.
- **Deletion after review.** When the review of a step confirms that a file migrated cleanly, the original is deleted in that step (Git keeps it); no separate approval per list. A file that several steps harvest is deleted only after the last of them (`performance.md`, `backends.md`: step 13).
- **Judgement calls** of R2 are recorded in the ledger `note` and the step's pull request, and written as `R###`, `K-…` or `B-…` at their target; no `D` number, although rule 40 asks for one until step 4 rewrites the rules (the maintainer's order overrides it for R2).
- **No other rounds** while R2 steps run.
- Replaces over tracked files only, by hand per group, the changed references listed in the pull request; locally only the short checks, CI the rest; nothing measured.
- One pull request per step, branch cut from `origin/main` (`--no-track`), independent review, rebase merge by the maintainer (rules 37, 38).

## Where everything goes

On `main` `d799f1c6`, size in kB.

| Source | kB | Target |
| --- | ---: | --- |
| `docs/decisions-log.md`, `-obsolete.md`, `-history.md` | 1742, 368, 302 | in force → rules, K-/B- decisions, or `superseded` by code or JSON; forms tried → kernel files; deleted |
| `docs/milestones/`: 85 finished milestone and round files, `README.md`, `RESTRUCTURE-plan.md`, `CONVENTIONS-M49-M56.md` | ~3400 | harvested, deleted |
| `docs/milestones/`: 17 milestone files not done | — | 14 issues (labelled `milestone`), each body the full specification of its milestone file; the three embedded backends in the embedded issue; deleted |
| ground rules: 77 copies in milestone files | ~15 each | the newest copy, every older difference checked, to `rules.md` as `R###`; copies deleted |
| `docs/milestones/BACKLOG.md`, the follow-ups | — | 55 ideas → `docs/archive/ideas.md`; deleted |
| `docs/open-items.md` | 304 | open work → the 7 open-work issues; decided → K-/B- decisions; ideas → archive; dropped as listed in [Issues](#issues); composite parameter tables → block files; deleted |
| `docs/PLAN.md` | 32 | `docs/archive/PLAN.md` |
| `docs/signal-analysis-notes.md`, `tetra-decoder-gaps.md` | 19, 18 | their to-dos → issues or archive; deleted |
| `docs/performance.md` | 784 | method → `method.md` (nothing kernel-specific); rules → `rules.md`; kernel cases → kernel or block files; tables and history dropped; deleted |
| `docs/kernels.md` | 248 | generic → `rules.md` or `method.md`; specific → `docs/kernels/<kernel>.md`; deleted |
| `docs/blocks.md` | 326 | generic → `crates/sdrk-blocks/README.md` (with the generated description table, guarded by `describe.rs`); specific → `docs/blocks/<block>.md`; deleted |
| `docs/backends.md` | 114 | `crates/sdrk-kernels-simd/README.md`; kernel specifics → kernel files; the lists dropped (`NOT_ACCELERATED`, `SIMD_OWED` are the source) with `check_backends_doc`; deleted |
| `docs/pipeline.md`, `wire-format.md` | 161, 9 | essentials → `crates/sdrk-pipeline/README.md`, details → rustdoc of the types; per-kind cost formulas dropped (the factories); deleted |
| `docs/device.md`, `io.md`, `wasm.md` | 16, 7, 21 | `crates/sdrk-io/README.md`, `crates/sdrk-io-files/README.md`, `crates/sdrk-js/README.md` (also the npm README); deleted |
| `docs/timing.md` | 23 | into `architecture.md`; deleted |
| `docs/embedded.md` | 19 | into `testing.md`; deleted |
| `docs/architecture.md`, `testing.md`, `rules.md` | 15, 70, 18 | stay, slimmed |
| `CONTRIBUTING.md` | 5 | how to contribute; points to `rules.md`; release how-to → `docs/releasing.md` |
| `CHANGELOG.md` | 316 | `[Unreleased]` condensed to release notes; released sections unchanged |
| `AGENTS.md` | 1 | reading order, project map, where things go |

References outside `docs/` (from `git grep`, with false positives): Rust about 2324 decision numbers, 1630 milestone names, 233 open-item identifiers; `limits.json` 5563 decision numbers in 140 distinct texts; `vectorize.json` 37; Python 223 and 116; CI and manifests 134; 42 ground sub-rule references; about 140 bare `R<n>`; about 200 file names and 101 test functions with milestone names (all renamed by topic).

## The target tree

```
AGENTS.md  CONTRIBUTING.md  CHANGELOG.md
docs/
  README.md        index, one line per file (checked)
  rules.md         every rule, R###
  method.md        how we measure and judge (no results, nothing kernel-specific)
  architecture.md  crates, layers, timing
  testing.md       tests, golden vectors, embedded
  releasing.md
  kernels/<kernel>.md  only where specific content exists
  blocks/<block>.md    only where specific content exists
  archive/         PLAN.md, ideas.md (exempt)
  releases/0.1.0.md
crates/<crate>/README.md   every crate: what, features, one example
tests/golden/README.md     how golden vectors are made (seeds and recipes stay in the case code)
```

Every crate README is the crate's rustdoc front page (`#![doc = include_str!("../README.md")]`) and its crates.io page (`readme = "README.md"`). A file under `docs/kernels/` or `docs/blocks/` must be named after a kernel or block kind (checked); `docs/README.md` names every other file.

### A kernel or block file

One per kernel with its twins (`add.md` for `add` and `add_real`), one per block kind; only where there is specific content; at most three sections, each left out when empty:

1. **Contract**: only what differs from or adds to the generic contract (rounding, scaling, state); for a block also what it composes and the conversion of its public parameters.
2. **Decisions**: `K-<kernel>-<n>` or `B-<block>-<n>`, one or two sentences with the reason and the rule applied. A reason that `limits.json` or `NOT_ACCELERATED` already holds stays there.
3. **Forms tried**: a short list without figures: form, level, CI run or commit, why not taken. The file shows the current state and what was tried, so that no one tries it again.

Not in a kernel or block file: links to code, opponents, accuracy floors, measured figures, limits, statuses, issues, history.

## The harvest

`docs/milestones/R2-ledger.tsv` (deleted with the tooling) has one row per unit (a decision row, an open item, a ground sub-rule and each difference of an older copy, a `##`/`###` section). Columns: `unit`, `class`, `target`, `key` (a short verbatim phrase of the target), `note`. Classes: `rule`, `kernel`, `block`, `crate`, `method`, `code` (a comment at `path:line`), `issue`, `archive`, `done` (the test or code that implements it), `superseded` (where it is already stated), `history` (dropped; `note` says why).

`cargo xtask harvest` (removed in step 13): `list` writes the units; `check` fails on a unit without a row, a target or `key` not found (for an `issue` target: offline the form `#<n>`, in CI the open issue's body via `gh`), a `superseded` chain ending in nothing, a `done` path that does not exist, a `history` row without `note`; `refs` lists every reference with its row; `size` reports the bytes per Markdown file.

The review reads in full every binding row and every row of a source in force (`decisions-log.md`, `open-items.md`, the ground rules, the current documents); of the records (`decisions-obsolete.md`, `decisions-history.md`, finished milestones, `PLAN.md`) one in five non-binding rows and every one naming a figure, a contract or a parked item; a wrong class in a sample means that source is read in full.

## Issues

Exactly 21, reviewed by the maintainer; the list with problem and solution of each is attached to the pull request of this specification as a comment. Created in step 10 after his final OK of the third list (2026-12-24), which differs from the first: a seventh open-work issue (the accuracy regression guard), and no issue for the release v0.2.0, which follows R2 (step 12).

| # | Title | Label |
| --- | --- | --- |
| 1 | Embedded: CI, MCU kernel variants and targets | `project` |
| 2 | FFT tables cost up to 4 % at simd128 for the large sizes | `kernel:fft` |
| 3 | Measurement method: composed opponents, cycle shares per function, A76 penalty | `project` |
| 4 | Scalar polyphase loops do not vectorise (resample, fir_interpolate_real, fir_decimate) | `project` |
| 5 | dot_complex C32 scalar at neon: vectorisation gain below 1.05 | `kernel:dot_complex` |
| 6 | Dispatch the SIMD level once per block call | `project` |
| 7 | Accuracy regression guard for every tolerance case | `project` |
| 8–21 | the milestones not done: spread, despread, code_search, code_track, pilot_equalize, fwht, TETRA downlink sync, OFDM demod, OFDM mod, OFDM sync, channel coding part 2, DAB FIC, DAB MP2, DAB+ | `milestone` and `kernel:<name>` or `project` |

Every issue states the problem and, if known, the solution. #191 exists already. Not issues: everything decided (→ K-/B- decisions); the loose and parked ideas and follow-ups (→ `docs/archive/ideas.md`); the platform difference of golden vectors (last bit on Windows and arm64), a fact for `method.md`. Dropped entirely: publishing crates and npm, `sdrk-io` 1.0 conformance, SoapySDR gaps, `bresser_3ch`, sensor whole-chain and recordings, QAM equalizer restart, the harness-helper audit.

## Steps

Every step's acceptance includes: `check docs` green with the parts hard at that step and `harvest check` green for its units; no old identifier in the files it creates or rewrites; the independent review (rule 37): nothing binding lost, **no duplication**, no figure or status changed, no test re-pointed or loosened; the originals deleted once the review confirms the migration; **size before and after, net clearly shorter**; full CI green.

| # | Step | Acceptance (in addition) |
| --- | --- | --- |
| 1 | **Tools**: `harvest list`, `check`, `refs`, `size`; the new parts of `check docs` (links, index, references, report only); the exact inventory; the newest ground rules named, the older diffed; every bare `R<n>` classified. | a negative test for each check and each exemption |
| 2 | **Ledger**: every unit classified with its target; the old-to-`R###` map; the conflicts between documents and code. | a row for every unit; review as [The harvest](#the-harvest) |
| 3 | **Skeleton**: `docs/README.md`, `docs/archive/` (`PLAN.md`, `ideas.md`), the crate READMEs with `include_str!` and `readme`, `embedded.md` into `testing.md`, `timing.md` into `architecture.md`; the generated block table, `describe.rs`, `ci.yml`, `check_docs` re-pointed; `check_backends_doc` removed. | no tool reads `backends.md`; every crate has a README in its rustdoc |
| 4 | **Rules**: all rules into `rules.md` as `R###` (ground rules from the newest copy); every rule reference rewritten; `CONTRIBUTING.md` points to them; `docs/releasing.md`. | every old rule number maps to an `R###` that resolves |
| 5 | **Method**: `method.md` from `performance.md` and the generic parts of `kernels.md`; the generated tables dropped with their generator and test (`cycle_tables.py`, `test_cycle_tables.py`, the `--doc` mode of `verify_cycles_page.py`, `tree.yml`, `own_code.rs` re-pointed). | the page still generated; no tool reads the tables |
| 6 | **Kernel files**, one pull request per kernel family, in parallel: the files, the references in the family's code and JSON entries, the decided category of `vectorize.json`. The last removes `kernels.md`. | every `kernel` and `code` row at its target; the JSON diff shows only references and the decided cases |
| 7 | **Block files**, the same per block family; the last removes `blocks.md`. | every `block` row at its target; the description table unchanged |
| 8 | **Crates and the rest**: the crate READMEs and rustdoc from `pipeline.md`, `wire-format.md`, `device.md`, `io.md`, `wasm.md`, `backends.md`; `architecture.md`, `testing.md` slimmed; the references in the remaining crates, tools, tests, examples, CI; `cycle_gate.rs` and `release.rs` no longer read decision files; the moved documents but `backends.md` deleted. | no tool reads a file step 13 deletes |
| 9 | **Names**: test files, baselines and the 101 test functions with milestone names renamed by topic. | the test list before and after maps one to one (every test runs, none lost, the mapping old to new name in the pull request); no milestone name left in a test name |
| 10 | **Issues**: the 21 issues created after the maintainer's final OK of the list, each milestone issue with the full specification of its milestone file; every waiver names its issue; the tools check `#<n>` (form offline, open issue in CI) instead of `open-items.md`; `open-items.md`, `BACKLOG.md`, the milestone files not done, `signal-analysis-notes.md`, `tetra-decoder-gaps.md` deleted. | every waiver names an open issue; the review reads every milestone issue and every `issue` row against its source |
| 11 | **`AGENTS.md`**: reading order, project map, where things go (kernel, block, opponent, round as an issue, document); nothing new outside the map without the maintainer. | every top-level folder and crate named by the map (checked) |
| 12 | **`CHANGELOG.md`**: `[Unreleased]` as grouped release notes. | every user-visible change of the old section is in the new one |
| 13 | **Deletion**: first `harvest refs --verify` (with a negative test for a wrong, a forgotten and a wrongly removed reference); then the decision files, `performance.md`, `backends.md`, `docs/milestones/` but this file, the ledger and `harvest`; the references part of `check docs` removed, no new documentation check. | `harvest check` green on the parent commit; `harvest refs --verify` green on the parent commit (every old reference of the ledger base is, at its place, replaced by exactly the `R###`, `K-…` or `B-…` its ledger row names, or removed where the row's class allows it), but for the domain names the maintainer accepts as false positives; no deleted file named anywhere but in this file and the released records |
| 14 | **Round review** (rule 37): 50 random binding units at their targets; ten kernels and five blocks read against the code; then this file deleted. | 50 of 50; findings fixed or opened as issues |

Order: 1 to 5 in sequence; 6, 7, 8 in parallel; 9 after 3; 10 after 6 and 7; 11, 12 after 8; 13 after all; 14 last.

## Risks

| Risk | Handling |
| --- | --- |
| A binding unit lost | ledger, check, full review of binding rows before any deletion |
| Text duplicated or regrown | the file templates; review for duplication; size per step |
| Documents and code disagree | the code holds; the difference becomes an issue |
| A tool reads a moved file | re-pointed in the step that moves it; step 8 proves none reads a deleted file |
| A figure or status changes in the JSON data | the per-step diff shows only references and the decided cases; gates in CI |

## Decisions

The maintainer's answers. Rows with a German quote are verbatim with a translation; rows marked *summary* sum up answers whose wording is not at hand.

| Item | Decision |
| --- | --- |
| Principles (2026-12-21) | "wir müssen bei der ganzen umstrukturierung den fokus auf 'entschlacken' legen! […] was wir auf keinem fall wollen ist dopplung -- generisches bleibt in einer generischen beschreibung. […] messergebnisse brauchen kein markdown, diese liegen in machinenlesbarem json hier und daraus generieren wie eine html seite, mehr nicht! entscheidungen müssen in zukunft in zwei kategorieren unterteilt werden: eine entscheidung für einen bestimmten kernel/block oder für das ganze projekt. […] open-items sollen mehr nach github issues wandern." (Slim down; no duplication, the generic stays in one generic description; measurements need no Markdown, only JSON and a generated HTML page; decisions per kernel or block or project-wide; open items to GitHub issues.) |
| JSON data (2026-12-21) | "die limits.json ist keine dokumentation! diese hält den gemessen IST-Zustand fest und dient zur generiereung von HTML seiten. die struktur der datei ist kein thema für eine doku optimierung -- ausgenommen verlinkte nummern müssen weg/angepasst werden" (`limits.json` is not documentation but the measured state for the HTML pages; its structure is not a topic, except that linked numbers are removed or adjusted.) |
| Decided and planned (2026-12-21) | "Entschiedenes als K-Entscheidungen! geplantes wird zu issues (analog zu den milestones)!" (What is decided becomes K- decisions; what is planned becomes issues, like the milestones.) |
| The issue list (2026-12-21) | "vergiss 47, 54, 55, 50, 51, 52, 19! 53 ist eine tatsache, sollte nach methods.md […] 2 und 3 ein genauigketswaiver ist kein offener punkt mehr; embedded zu einem einzelnen issue machen! 17 ein isse + den rest von messung und werkzeige zu einem einzelnen issue machen; optimierung: 8,9,10 in einem issue + rest in je einem issue" and "nur die milestones als issues ... den rest ins archiv zum PLAN.md schieben" (Drop seven items; the golden-vector platform difference is a fact for `method.md`; an accuracy waiver accepted for good is no open item; embedded as one issue; the FFT tables one issue, the rest of measurement and tools one issue; the three polyphase items one issue, each other optimisation one; besides these only the milestones as issues; the rest to the archive next to `PLAN.md`.) Result: the 21 issues of [Issues](#issues). |
| Identifiers and references (2026-12-21) | *Summary:* Rules get a fixed `R###`, all in `rules.md` (the ground rules R1 to R9 with their sub-rules included; `CONTRIBUTING.md` points to them); kernel and block decisions `K-<kernel>-<n>`, `B-<block>-<n>`, numbered per file; no new `D` numbers; code names only `R###`, `K-…`, `B-…`; issues only in waivers, a waiver always names an open issue (checked with `gh` in CI, the form offline); cases accepted for good cite their decision; every issue states problem and, if known, solution; round specifications live in the round's issue, rounds named by topic. ([Identifiers](#identifiers)) |
| Test names (2026-12-21) | "ja, auch die testfunktionen umbennen" (yes, rename the test functions too): test functions with milestone names are renamed by topic in step 9; no exception for test names. |
| Documents (2026-12-21) | *Summary:* As [Where everything goes](#where-everything-goes): crate documents into crate READMEs that are also the rustdoc and crates.io page; `PLAN.md` to the archive; `timing.md` into `architecture.md`; `embedded.md` into `testing.md`; one file per kernel (twins share) and per block, only with specific content; forms tried as a short list without figures; milestone names removed everywhere (file names and test function names renamed by topic); released records exempt. |
| Process (2026-12-21) | *Summary:* no other rounds while R2 steps run. Verbatim on deletions: "wenn du nach dem review einer stufe sicher bist, dass alles sauber migriert wurde, kannst du die original datei löschen" (when, after the review of a step, you are sure everything migrated cleanly, you may delete the original file). *Summary:* creating the 21 issues is outward-facing: in step 10, after his final OK of the list. |
| Ledger class `doc` (approved with the rule list) | Besides the classes of [The harvest](#the-harvest), the ledger uses `doc`: a unit that goes to one of the documents that stay or are written by the round (`AGENTS.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `README.md`, `docs/README.md`, `architecture.md`, `testing.md`, `releasing.md`, `tests/golden/README.md`). |
| Step 4 follow-ups (the maintainer, 2026-12-22) | R053 drops "every other layer is one rank of the table" (R052's table holds); R049 allows Python for the independent references and checkers; R063 written from the crates (only host crates use `std`). The reserved names of future block kinds (`blocks.md` "Names") go to the milestone issues they belong to (step 10), not to the archive. The llvm-mca patches name nothing of SDRk: neutral file names, headers that only say what the patch changes in llvm-mca, the reasons in `method.md` (step 5); the patch files are not project text and are exempt from the reference check. The quoted maintainer orders in `CHANGELOG.md` that name a round as `R<n>` are reworded (step 12). |
| Domain names and documentation checks (2026-12-24) | "fachnamen sind völlig OK und wenn es konflikte mit unseren IDs gibt ist das halt so ... wir müssen nach dem großen aufräumen auch nicht mehr so pingelig sein, und mit xtask text files parsen um die dokumentation zu verifzieren, das geht ein bisschen zu weit [...] wir müssen keine test für ne dokumentation schreiben!!! wenn die mechanisch beweisen JETZT sauber ist, bis auf false-positives wegen fachnamen, dann ist das ein stand mit dem ich leben kann und machinelle tests sind nicht nötig -- spätere änderungen mit review sollten die doku nach den genannten regeln eh sauber halten." (Domain names are fine, also where they clash with our identifiers; parsing text files with `xtask` to verify the documents goes too far, no tests for documentation; the mechanical proof now, but for the false positives of domain names, is enough; later changes stay clean by review.) The domain names stay as they are; step 13 drops "all parts of `check docs` hard" and adds no documentation check. |
| Waivers (2026-12-24) | "dann mach für diese 4 normale waiver und lege issues an -- dann gehen wir diese 4 sonderlinge später extra an. ich will nicht zu viele verschieden waiver-trade-whatever dinger erfinden nur damit am ende alles grün ist!" (Make normal waivers of these 4 and create issues; we take on these 4 special cases later. No more kinds of waiver or trade invented just so that everything is green in the end.) Every waiver of every kind names an open issue; this replaces "cases accepted for good cite their decision" of the rows above. The four waivers that cited only a decision name #376 to #379. |

## Progress

Started on the maintainer's go of 2026-12-21. Steps 1 to 4 merged. Steps 5 to 8 integrated on one branch and reviewed together; the generic part of `blocks.md` in the README of `sdrk-blocks`; `kernels.md` and `blocks.md` removed.

Step 10: the 21 issues created from the approved list, the milestone issues with the full specification of their milestone files and the shared conventions of the DSSS and OFDM series as a comment of each issue that cites them; the placeholders replaced by the issue numbers; `cargo xtask` checks the form `#<n>` offline and the open issue in CI; `open-items.md`, `BACKLOG.md`, the milestone files not done, `signal-analysis-notes.md` and `tetra-decoder-gaps.md` deleted, their content in the issues (the analysis blocks in #191 and its comment) or in `docs/archive/ideas.md`.

Step 13: on the parent commit `00165e7b` `harvest check` green and `harvest refs --verify` with 30 violations, all domain names the maintainer accepts as false positives (every one of the 15242 old references of the ledger base checked at its place, 35 in the 2 files deleted in step 5): the radio protocol `M17` in the `fsk_mod` and `fsk_demod` texts, the schema and the README of `sdrk-blocks` (10 places), the ADS-B Mode A/C bit names `D1` `D2` `D4` (15), the test digipeaters `D0` `D1` (3), the sync byte `D4` (2). Then deleted: the decision files, `performance.md`, `backends.md`, `docs/milestones/` but this file (the ledger included), and `harvest` with `refs --verify`; no text names a deleted file but this file and the released records. The references part of `check docs` (old identifiers, resolution of `R###`, `K-…`, `B-…`) is removed with its file scan; links and index stay report only, the rules part and the map check of `agents` as they were; no documentation check added (the maintainer's decision of 2026-12-24).
