# O6a — The fallback is renamed `scalar`

> Plan: the maintainer's line on the scalar path (2026-12-01) · Previous round: [O5](O5-simd128-optimisation.md) · Next: O6b, the restructuring of the project (to be specified)

> **Status: implemented (2026-12-06)**, the maintainer's go of 2026-12-06 ("#234 mergen und O6a starten, workflow mit review"); steps 1 to 5 done in PR #235 (branch `o6a-scalar-rename`); the independent review (step 6) done, its two findings fixed (the historical name "fallback round" restored at two line breaks); the merge open. Decision D3370 (D3371 to D3399 free). No seeds.

## Goal

The maintainer's order of 2026-12-06 ("ja, jetzt umbenennen, spec schreiben"): the portable scalar implementation of every kernel, today called the fallback, is called `scalar` everywhere — code, cfg, benchmark entries, records, limits, tools, the overview page and the current documentation. The name says what the code is: plain scalar Rust, written so that a compiler can vectorise it, meant first for microcontrollers (the maintainer, 2026-12-01). `generic` is not used, because it already names the shared `fearless_simd` SIMD path of the backend.

This is a rename only. No kernel, no algorithm, no number, no status and no rule changes.

## Rules

- **No backward compatibility** (until 1.0): no aliases, no deprecated names, no re-exports under the old name, no shims.
- **Only the meaning "our portable scalar implementation" is renamed.** "fallback" also appears in its plain English sense ("falls back to"), for the run-time detection, the scalar wasm package variant, size thresholds ("the long filters fall back to …") and in quoted names of foreign libraries. Every occurrence is classified; a blind search-and-replace is not allowed. The classification is part of the PR body (counts per class, the rules used, the list of the occurrences left as "fallback" and why).
- **History is not rewritten.** `docs/decisions-log.md` and released `CHANGELOG.md` sections keep their wording; one new decision records the rename and the mapping. Open items, milestone files of finished rounds and the current reference docs (`performance.md`, `kernels.md`, `backends.md`, `wasm.md`, `testing.md`, `architecture.md`, `embedded.md`, READMEs) use the new names; quoted older decisions inside them keep their words.
- **Numbers must not move.** After the rename every record of `benches/results` has the same values as before under the new key; this is checked by a script (old file with keys mapped → equal to the new file, byte for byte after formatting). No re-measurement is needed; one CI measurement of a few entries at every level confirms the renamed bench entries still run.
- Only tracked files (`git ls-files`); bytes mode; never ignored directories such as `.devcontainer/.claude-config`.
- English only; commits as Andreas Steinbart; no tool attribution; explicit-refspec pushes; no force-push; never merge.
- An independent review before the merge checks completeness (no stray old name in the meaning renamed), correctness of the classification, unchanged numbers and that no rule or limit changed.

## Mapping

| Today | After | Where |
| --- | --- | --- |
| type `Fallback` (the backend of portable kernels) | `Scalar` | `sdrk-core`, facade, backends, bindings, tests, benches |
| module `sdrk_core::fallback`, directory `crates/core/sdrk-core/src/fallback/`, file `fallback.rs` | `scalar`, `src/scalar/`, `scalar.rs` | `sdrk-core` |
| `FallbackAt` and other compound names (`FallbackVsCmsis`, `FallbackVsGnuRadio`, `fallback_entry`, `judge_fallbacks`, …) | `ScalarAt`, `ScalarVsCmsis`, `ScalarVsGnuRadio`, `scalar_entry`, `judge_scalars`, … | code, xtask, benches |
| `cfg(sdrk_fallback_only)` (workspace lint table, RUSTFLAGS in CI and docs) | `cfg(sdrk_scalar_only)` | `Cargo.toml`, workflows, docs |
| benchmark entry `<kernel>_fallback` (108 in `benches/limits.json`, about 2 000 record keys) | `<kernel>_scalar` | `benches/kernels`, `benches/limits.json`, `benches/results/**`, xtask, the page scripts |
| `comparison_kind` value `own_fallback`, the text "sdrk fallback" in records | `own_scalar`, "sdrk scalar" | records, xtask, page |
| the waiver / reason texts in `benches/limits.json` that mean our scalar code | "scalar" | `benches/limits.json` |
| the "↳ fallback" rows of the overview page, the legend | "↳ scalar" | `benches/cycles_page.py`, `verify_cycles_page.py`, tests |
| CI job / step names and comments that mean the scalar path (e.g. the `--cfg sdrk_fallback_only` test jobs) | `scalar` | `.github/workflows/*` |
| file names containing `fallback` (e.g. `benches/*/tests/fallback_refs.rs`) | `scalar` | renamed with `git mv` |

Not renamed (examples, the PR lists all): the English verb "fall back"; the run-time detection's choice of a lower level; the scalar wasm package variant (`sdrk_scalar.wasm` is already called scalar); size thresholds and parameter preconditions ("falls back to …"); names inside foreign code and their documentation.

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Inventory and classification of every occurrence (script plus reading), the mapping applied as a list of exact identifier and string replacements | the classification table for the PR body |
| 2 | Code: `git mv` of the module directory and files; the identifiers of the mapping; `cargo fmt`; build and clippy for every target (x86-64, AArch64, wasm32, thumbv7em) | the workspace builds with the new names only |
| 3 | xtask and benches: the suffix logic (`_fallback` → `_scalar`), the families, the gates (D321 pairs), the gap report, the page scripts; the records and `limits.json` keys renamed by a script | `cargo xtask check` (incl. cycles) passes; the number check script shows no changed value |
| 4 | Docs and CI: the current reference docs, open items, milestone files, workflows; one new decision (D3370) with the mapping; a CHANGELOG entry under "Unreleased / Changed" | no stray old name in the renamed meaning |
| 5 | Checks: local gate (fmt, clippy, `cargo xtask check`, schema, golden), `verify_cycles_page.py --doc` 0 differences, one CI measurement of a few entries at every level (the renamed `_scalar` entries run), the full PR CI | green |
| 6 | Independent review, PR | the maintainer merges |

## Acceptance

- `git grep -iw fallback` shows only occurrences of the classes that are not renamed, each listed in the PR body;
- every record value under `benches/results` equals its value before the rename;
- `cargo xtask check` passes, the PR CI is green, the overview page verifies with 0 differences and shows "scalar";
- no alias or old name remains in the public API.
