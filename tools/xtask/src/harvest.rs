//! `cargo xtask harvest`: the tools of the restructure of the documents, removed with the
//! ledger in its step 13.
//!
//! - `list [--base REV] [--diff]` writes the units of the harvested files, one per line: the
//!   rows of the decision files, the open items, the rules of `docs/rules.md`, the sub-rules of
//!   the newest copy of the ground rules and each difference of an older copy, the top-level
//!   bullets of [`BACKLOG`], and every `#`, `##` and `###` section. A unit is named `path:line`. `--diff` prints the differences of the
//!   older ground-rule copies in full.
//! - `check [--issues | --structure] [SOURCE...]` checks the ledger [`LEDGER`] against the units
//!   (of the files at the `# base: REV` the ledger names, or of the working tree): a unit without a
//!   row, a row of no unit, a class unknown, a target or `key` not found, an issue target not of
//!   the form `#<n>` (with `--issues` not an open issue whose title, body or comments hold the
//!   key, via `gh`), a
//!   `superseded` chain ending in nothing, a `done` path that does not exist, a `history` row
//!   without `note`, a unit with a `history` row among several, a target and key twice for one
//!   unit (a unit carries its parts to several targets with one row each), one key for the rows
//!   of a unit to several kernel or block files (each file a phrase of its own part, a section
//!   name exempt). `--structure` checks the rows before their targets exist: the place of a
//!   target by its class and a key, but not that the target holds it.
//!   `SOURCE` limits the check to the units of those files or folders.
//! - `refs [--counts]` lists every reference to an old or new identifier outside the exempt files
//!   (see [`crate::refs`]), the file names and the test functions with a milestone or round
//!   name included, with the units or ledger rows it names; `--counts` prints the inventory: the
//!   count of every kind per file type; `--verify` checks every old reference of the ledger
//!   base at its place today (see [`crate::harvest_verify`]).
//! - `size [PATH...]` reports the bytes of every tracked Markdown file (under `PATH`).

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::indexing_slicing,
    clippy::large_stack_frames,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::match_same_arms,
    reason = "a tool of the restructure of the documents, removed with the ledger in its step 13; \
              its indices stay within the tables and lines they walk; xtask is a host tool"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, bail};

use crate::docs_check::{headings, prose_lines};
use crate::refs::{self, Kind};
use crate::scan::Finding;

/// The ledger of the harvest.
pub const LEDGER: &str = crate::refs::text(b"docs/milestones/R2-ledger.tsv");

/// The backlog: its top-level bullets are units of their own, since one section holds ideas,
/// open work and dropped items side by side.
pub const BACKLOG: &str = crate::refs::text(b"docs/milestones/BACKLOG.md");

/// The specification of the restructure, no source of the harvest.
pub const SPEC: &str = crate::refs::text(b"docs/milestones/R2-documents.md");

/// The harvested files outside `docs/milestones/`.
pub const DOCUMENTS: [&str; 23] = [
    "AGENTS.md",
    "CONTRIBUTING.md",
    "docs/PLAN.md",
    "docs/architecture.md",
    "docs/backends.md",
    "docs/blocks.md",
    "docs/decisions-history.md",
    "docs/decisions-log.md",
    "docs/decisions-obsolete.md",
    "docs/device.md",
    "docs/embedded.md",
    "docs/io.md",
    "docs/kernels.md",
    "docs/open-items.md",
    "docs/performance.md",
    "docs/pipeline.md",
    "docs/rules.md",
    "docs/signal-analysis-notes.md",
    "docs/testing.md",
    "docs/tetra-decoder-gaps.md",
    "docs/timing.md",
    "docs/wasm.md",
    "docs/wire-format.md",
];

/// The classes of a ledger row.
pub const CLASSES: [&str; 12] = [
    "rule",
    "kernel",
    "block",
    "crate",
    "method",
    "doc",
    "code",
    "issue",
    "archive",
    "done",
    "superseded",
    "history",
];

/// The documents a `doc` row may target: the documents that stay or are written by the round,
/// besides `rules.md`, `method.md`, the kernel, block and crate files and the archive.
pub const DOCS: [&str; 9] = [
    "AGENTS.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "README.md",
    "docs/README.md",
    "docs/architecture.md",
    "docs/testing.md",
    "docs/releasing.md",
    "tests/golden/README.md",
];

const USAGE: &str = "usage: cargo xtask harvest <list [--base REV] [--diff] | check [--issues | --structure] [SOURCE...] | refs [--counts | --verify] | size [PATH...]>";

/// Whether `path` is a harvested file.
#[must_use]
pub fn is_source(path: &str) -> bool {
    DOCUMENTS.contains(&path)
        || (path.starts_with("docs/milestones/")
            && crate::docs_check::is_markdown(path)
            && path != SPEC
            && !path["docs/milestones/".len()..].contains('/'))
}

/// One unit of a harvested file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
    /// `path:line`.
    pub id: String,
    /// `decision`, `item`, `rule`, `ground-rule`, `ground-diff` or `section`.
    pub kind: &'static str,
    /// Its own identifier (a decision number, an open item, `rule <n>`, `R<n>.<m>`) or its
    /// heading.
    pub label: String,
    /// The start of its text.
    pub text: String,
}

impl Unit {
    /// The file of the unit.
    #[must_use]
    pub fn path(&self) -> &str {
        self.id.rsplit_once(':').map_or(&self.id, |(p, _)| p)
    }
}

fn excerpt(text: &str) -> String {
    let t: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = t.chars().take(100).collect();
    if t.chars().count() > 100 {
        out.push('…');
    }
    out
}

fn unit(path: &str, line: usize, kind: &'static str, label: String, text: &str) -> Unit {
    Unit {
        id: format!("{path}:{line}"),
        kind,
        label,
        text: excerpt(text),
    }
}

/// The cells of a table row `| a | b |`.
fn cells(line: &str) -> Vec<&str> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = t.strip_suffix('|').unwrap_or(t);
    t.split(" | ").map(str::trim).collect()
}

/// The own decision number of a decision cell: the first `D<n>` after an optional bold mark
/// (`**Superseded by D…** (…):`).
fn own_decision(cell: &str) -> Option<String> {
    let mut s = cell;
    if let Some(rest) = s.strip_prefix("**") {
        let end = rest.find("**")?;
        s = rest[end + 2..].trim_start();
        if s.starts_with('(') {
            let mut depth = 0usize;
            for (i, c) in s.char_indices() {
                match c {
                    '(' => depth += 1,
                    ')' => depth = depth.saturating_sub(1),
                    _ => {}
                }
                if depth == 0 {
                    s = &s[i + 1..];
                    break;
                }
            }
        }
        s = s.trim_start_matches(':').trim_start();
    }
    let r = refs::scan_line(s).into_iter().next()?;
    (r.col == 0 && r.kind == Kind::Decision).then_some(r.text)
}

/// The open item a cell or paragraph starts with.
fn leading_item(text: &str) -> Option<String> {
    let r = refs::scan_line(text).into_iter().next()?;
    (r.col == 0
        && (r.kind == Kind::OpenItem || (r.kind == Kind::Milestone && r.text.contains('-'))))
    .then_some(r.text)
}

/// The label of a bullet of the backlog: its bold lead, else its first eight words.
fn bullet_label(text: &str) -> String {
    let lead = text
        .strip_prefix("**")
        .and_then(|r| r.split_once("**"))
        .map_or(text, |(b, _)| b);
    lead.split_whitespace()
        .take(8)
        .collect::<Vec<_>>()
        .join(" ")
}

/// The ground rules section of a milestone file: the line of its heading and its lines after
/// the heading up to the next `#` or `##` heading.
fn ground_rules(text: &str) -> Option<(usize, Vec<&str>)> {
    let hs = headings(text);
    let start = hs
        .iter()
        .find(|h| h.level == 2 && h.text.starts_with("Ground rules"))?;
    let end = hs
        .iter()
        .find(|h| h.line > start.line && h.level <= 2)
        .map_or(usize::MAX, |h| h.line);
    let lines: Vec<&str> = text
        .lines()
        .enumerate()
        .filter(|(i, _)| i + 1 > start.line && i + 1 < end)
        .map(|(_, l)| l)
        .collect();
    Some((start.line, lines))
}

/// The ground rules without trailing blank lines and trailing spaces.
fn normalised(lines: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = lines.iter().map(|l| l.trim_end().to_string()).collect();
    while v.last().is_some_and(String::is_empty) {
        v.pop();
    }
    v
}

/// The order of the milestone files: by the numbers of the name, `M<nn>.<n>.<n>`.
fn milestone_key(path: &str) -> Vec<u32> {
    let name = path.rsplit('/').next().unwrap_or(path);
    let Some(rest) = name.strip_prefix('M') else {
        return Vec::new();
    };
    let id = rest.split('-').next().unwrap_or("");
    id.split('.').filter_map(|n| n.parse().ok()).collect()
}

/// One difference of an older copy: the line in the older file where it starts, the old and
/// the new lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hunk {
    /// The 1-based line in the older file.
    pub line: usize,
    /// The lines of the older copy.
    pub old: Vec<String>,
    /// The lines of the newest copy.
    pub new: Vec<String>,
}

/// The differences of `old` against `new`, line by line (longest common subsequence). Line
/// numbers count from 1 at the first line of `old`.
#[must_use]
pub fn diff(old: &[String], new: &[String]) -> Vec<Hunk> {
    let (n, m) = (old.len(), new.len());
    let mut lcs = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            lcs[i][j] = if old[i] == new[j] {
                lcs[i + 1][j + 1] + 1
            } else {
                lcs[i + 1][j].max(lcs[i][j + 1])
            };
        }
    }
    let mut out: Vec<Hunk> = Vec::new();
    let (mut i, mut j) = (0, 0);
    let mut open: Option<Hunk> = None;
    while i < n || j < m {
        if i < n && j < m && old[i] == new[j] {
            out.extend(open.take());
            i += 1;
            j += 1;
            continue;
        }
        let h = open.get_or_insert_with(|| Hunk {
            line: i + 1,
            old: Vec::new(),
            new: Vec::new(),
        });
        if j < m && (i == n || lcs[i][j + 1] >= lcs[i + 1][j]) {
            h.new.push(new[j].clone());
            j += 1;
        } else {
            h.old.push(old[i].clone());
            i += 1;
        }
    }
    out.extend(open);
    out
}

/// The ground rules of the milestone files among `files`: the newest copy (the milestone with
/// the highest number) and every distinct older copy with the files that hold it and its
/// differences against the newest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ground {
    /// The file of the newest copy.
    pub newest: String,
    /// The files whose copy equals the newest.
    pub same: Vec<String>,
    /// The older copies: the files (the first one names the unit), the line of the section in
    /// the first file, the differences.
    pub older: Vec<(Vec<String>, usize, Vec<Hunk>)>,
}

/// The ground rules of `files`, `None` if no file has them.
#[must_use]
pub fn ground(files: &[(String, String)]) -> Option<Ground> {
    let mut copies: Vec<(&str, usize, Vec<String>)> = files
        .iter()
        .filter(|(p, _)| is_source(p) && p.starts_with("docs/milestones/"))
        .filter_map(|(p, t)| {
            ground_rules(t).map(|(line, lines)| (p.as_str(), line, normalised(&lines)))
        })
        .collect();
    copies.sort_by_key(|(p, _, _)| (milestone_key(p), p.to_string()));
    // CONTRIBUTING.md holds a short form of its own, no copy.
    let (newest, _, new_text) = copies.last()?.clone();
    let mut same = Vec::new();
    let mut groups: Vec<(Vec<String>, usize, Vec<String>)> = Vec::new();
    for (path, line, text) in &copies {
        if *path == newest {
            continue;
        }
        if *text == new_text {
            same.push((*path).to_string());
        } else if let Some(g) = groups.iter_mut().find(|g| g.2 == *text) {
            g.0.push((*path).to_string());
        } else {
            groups.push((vec![(*path).to_string()], *line, text.clone()));
        }
    }
    Some(Ground {
        newest: newest.to_string(),
        same,
        older: groups
            .into_iter()
            .map(|(files, line, text)| {
                let hunks = diff(&text, &new_text)
                    .into_iter()
                    .map(|mut h| {
                        h.line += line;
                        h
                    })
                    .collect();
                (files, line, hunks)
            })
            .collect(),
    })
}

/// The sub-rules of the newest ground rules: per `### R<n>` heading a unit `R<n>`, per
/// numbered item `R<n>.<number>`, per other block (paragraph, bullet, table row) `R<n>.<letter>`.
fn ground_rule_units(path: &str, text: &str) -> Vec<Unit> {
    let Some((start, lines)) = ground_rules(text) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut rule: Option<String> = None;
    let mut letter = b'a';
    let mut in_block = false;
    let mut fence = false;
    for (k, l) in lines.iter().enumerate() {
        let line = start + 1 + k;
        let t = l.trim_start();
        if t.starts_with("```") {
            fence = !fence;
            continue;
        }
        if fence {
            continue;
        }
        if let Some(h) = l.strip_prefix("### ") {
            let r = refs::scan_line(h).into_iter().next();
            rule = r.filter(|r| r.col == 0).map(|r| r.text);
            letter = b'a';
            in_block = false;
            if let Some(r) = &rule {
                out.push(unit(path, line, "ground-rule", r.clone(), h));
            }
            continue;
        }
        let Some(r) = &rule else { continue };
        if t.is_empty() {
            in_block = false;
            continue;
        }
        let indented = l.starts_with(' ');
        let number = l
            .split_once(". ")
            .filter(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            .map(|(n, _)| n);
        let separator = t.starts_with("| ---") || t.starts_with("|---");
        let header = t.starts_with('|')
            && lines
                .get(k + 1)
                .is_some_and(|n| n.trim_start().starts_with("| ---"));
        if let Some(n) = number {
            out.push(unit(path, line, "ground-rule", format!("{r}.{n}"), l));
            in_block = true;
        } else if separator || header {
            in_block = false;
        } else if !indented && (t.starts_with("- ") || t.starts_with('|') || !in_block) {
            out.push(unit(
                path,
                line,
                "ground-rule",
                format!("{r}.{}", letter as char),
                l,
            ));
            letter = letter.saturating_add(1);
            in_block = !t.starts_with('|');
        }
    }
    out
}

/// The units of the harvested files among `files` (path and text).
#[must_use]
pub fn units(files: &[(String, String)]) -> Vec<Unit> {
    let ground = ground(files);
    let mut out = Vec::new();
    for (path, text) in files.iter().filter(|(p, _)| is_source(p)) {
        let gr = ground_rules(text)
            .filter(|_| path.starts_with("docs/milestones/"))
            .map(|(line, lines)| (line, line + lines.len()));
        let in_ground = |line: usize| gr.is_some_and(|(a, b)| a <= line && line <= b);
        for h in headings(text) {
            if h.level <= 3 && !in_ground(h.line) {
                let label = h.text.clone();
                out.push(unit(path, h.line, "section", label, &h.text));
            }
        }
        if path.starts_with("docs/decisions-") {
            for (line, l) in prose_lines(text) {
                if l.starts_with("| 20") {
                    let c = cells(l);
                    let decision = c.get(2).copied().unwrap_or("");
                    let label = own_decision(decision).unwrap_or_default();
                    out.push(unit(path, line, "decision", label, decision));
                }
            }
        }
        if path == "docs/open-items.md" {
            let mut previous_blank = true;
            for (line, l) in prose_lines(text) {
                if l.starts_with('|') {
                    if let Some(item) = cells(l).get(1).and_then(|c| leading_item(c)) {
                        out.push(unit(path, line, "item", item, l));
                    }
                } else if previous_blank && let Some(item) = leading_item(l) {
                    out.push(unit(path, line, "item", item, l));
                }
                previous_blank = l.trim().is_empty();
            }
        }
        if path == BACKLOG {
            for (line, l) in prose_lines(text) {
                if let Some(rest) = l.strip_prefix("- ") {
                    out.push(unit(path, line, "item", bullet_label(rest), l));
                }
            }
        }
        if path == "docs/rules.md" {
            for (line, l) in prose_lines(text) {
                let c = cells(l);
                if l.starts_with("| ")
                    && c.len() > 1
                    && c[0].starts_with(|ch: char| ch.is_ascii_digit())
                {
                    out.push(unit(path, line, "rule", format!("rule {}", c[0]), c[1]));
                }
            }
        }
        if let Some(g) = &ground {
            if *path == g.newest {
                out.extend(ground_rule_units(path, text));
            }
            for (group, _, hunks) in &g.older {
                if group.first() == Some(path) {
                    for h in hunks {
                        let text = format!(
                            "-{} +{}",
                            h.old.first().map_or("", String::as_str),
                            h.new.first().map_or("", String::as_str)
                        );
                        out.push(unit(path, h.line, "ground-diff", String::new(), &text));
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| (a.path(), line_of(&a.id), a.kind).cmp(&(b.path(), line_of(&b.id), b.kind)));
    out
}

fn line_of(id: &str) -> usize {
    id.rsplit_once(':')
        .and_then(|(_, l)| l.parse().ok())
        .unwrap_or(0)
}

/// One row of the ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    /// The 1-based line in the ledger.
    pub line: usize,
    /// The unit, `path:line`.
    pub unit: String,
    /// The class, one of [`CLASSES`].
    pub class: String,
    /// The target: a file, `path:line`, `#<n>` or a unit.
    pub target: String,
    /// A short verbatim phrase of the target.
    pub key: String,
    /// Why (judgement calls, `history`).
    pub note: String,
}

/// The ledger: its base revision (`# base: REV`) and its rows. The header row `unit class …` and
/// lines starting with `#` are no rows.
#[must_use]
pub fn parse_ledger(text: &str) -> (Option<String>, Vec<Row>) {
    let mut base = None;
    let mut rows = Vec::new();
    for (i, l) in text.lines().enumerate() {
        if let Some(c) = l.strip_prefix('#') {
            if let Some(rev) = c.trim().strip_prefix("base:") {
                base = Some(rev.trim().to_string());
            }
            continue;
        }
        if l.trim().is_empty() || l.starts_with("unit\t") {
            continue;
        }
        let mut f = l.split('\t').map(|s| s.trim().to_string());
        let mut next = || f.next().unwrap_or_default();
        rows.push(Row {
            line: i + 1,
            unit: next(),
            class: next(),
            target: next(),
            key: next(),
            note: next(),
        });
    }
    (base, rows)
}

fn squash(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Where a target points: a file and, for `path:line`, a line.
fn location(target: &str) -> (&str, Option<usize>) {
    match target.rsplit_once(':') {
        Some((p, l)) if !l.is_empty() && l.bytes().all(|b| b.is_ascii_digit()) => {
            (p, l.parse().ok())
        }
        _ => (target, None),
    }
}

/// The issue `#<n>`: open or not, and its text (title, body and comments), for
/// `check --issues`.
pub type IssueLookup<'a> = dyn FnMut(u64) -> anyhow::Result<Option<(bool, String)>> + 'a;

/// The names a kernel or block file may take: the kernels (the entries of `benches/limits.json`)
/// and the block kinds, as `check docs` names the files under `docs/kernels/` and `docs/blocks/`.
#[derive(Debug, Default)]
pub struct Kinds {
    /// The kernel entries.
    pub kernels: BTreeSet<String>,
    /// The block kinds.
    pub blocks: BTreeSet<String>,
}

impl Kinds {
    /// Whether `stem` names a kernel or a family of them (`fft` for `fft_64`), the rule of
    /// [`crate::docs_check::check_index`].
    fn kernel(&self, stem: &str) -> bool {
        self.kernels
            .iter()
            .any(|k| k == stem || k.strip_prefix(stem).is_some_and(|r| r.starts_with('_')))
    }
}

/// The place of a `kernel` or `block` row: a file named after a kernel or a block kind, and a
/// `K-<kernel>-<n>` or `B-<block>-<n>` key that names that file, unless the key is a section
/// such as `Forms tried`.
fn kind_place(r: &Row, kinds: &Kinds, kernel: bool) -> Result<(), String> {
    let (dir, mark, what) = if kernel {
        ("docs/kernels/", "K-", "kernel")
    } else {
        ("docs/blocks/", "B-", "block kind")
    };
    let Some(stem) = r
        .target
        .strip_prefix(dir)
        .and_then(|n| n.strip_suffix(".md"))
        .filter(|n| !n.is_empty() && !n.contains('/'))
    else {
        return Err(format!(
            "a `{}` row targets `{dir}<name>.md`, not `{}`",
            r.class, r.target
        ));
    };
    let known = if kernel {
        kinds.kernel(stem)
    } else {
        kinds.blocks.contains(stem)
    };
    if !known {
        return Err(format!("`{}` is named after no {what}", r.target));
    }
    if let Some(rest) = r.key.strip_prefix(mark) {
        let named = rest.rsplit_once('-').filter(|(name, n)| {
            *name == stem && !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
        });
        if named.is_none() {
            return Err(format!(
                "the key `{}` is not of the form `{mark}{stem}-<n>` of its file",
                r.key
            ));
        }
    }
    Ok(())
}

/// The sections a `kernel` or `block` row may name as its key (see [`kind_place`]).
const SECTION_KEYS: [&str; 3] = ["Contract", "Decisions", "Forms tried"];

/// Whether the `kernel` or `block` row `r` shares its key with a row of the same unit to another
/// kernel or block file: then the check cannot tell that each file received its own part. A
/// section name as the key is exempt.
fn shared_key(r: &Row, siblings: &[&Row]) -> bool {
    let kind = |c: &str| c == "kernel" || c == "block";
    kind(&r.class)
        && !SECTION_KEYS.contains(&r.key.as_str())
        && siblings
            .iter()
            .any(|o| o.line != r.line && kind(&o.class) && o.target != r.target && o.key == r.key)
}

/// The form of a row of the class [`crate::harvest_verify::PLACE`]: a place `path:line` (or a
/// whole file `path`) of the base in a file whose references `harvest refs --verify` checks
/// (not one that goes in step 13), the old reference as its key, the identifiers or `-` as its
/// target, and a note; `harvest refs --verify` checks it against the base. A place row is no
/// row of a unit: a harvested file that stays has its units' rows besides its place rows. A row
/// of the class [`crate::harvest_verify::ALSO`] has the same form, with a place `path:line` and
/// identifiers as its target.
fn place_row(r: &Row) -> Result<(), String> {
    let (p, _) = location(&r.unit);
    if p.is_empty() || crate::harvest_verify::goes_in_step13(p) {
        return Err(format!(
            "a `place` row names a place `path:line` or a file `path` outside the files that \
             go in step 13, not `{}`",
            r.unit
        ));
    }
    if r.key.is_empty() || r.note.is_empty() {
        return Err("a `place` row has the old reference as its key and a note".into());
    }
    let ids: Vec<&str> = r
        .target
        .split([' ', ','])
        .filter(|s| !s.is_empty())
        .collect();
    let id = |s: &str| {
        refs::scan_line(s).first().is_some_and(|f| {
            f.text == s
                && matches!(
                    f.kind,
                    Kind::NewRule | Kind::KernelDecision | Kind::BlockDecision
                )
        })
    };
    let also = r.class == crate::harvest_verify::ALSO;
    if also && location(&r.unit).1.is_none() {
        return Err(format!(
            "an `also` row names a place `path:line`, not `{}`",
            r.unit
        ));
    }
    if r.target == "-" && !also || !ids.is_empty() && ids.iter().all(|s| id(s)) {
        Ok(())
    } else {
        Err(format!(
            "a `place` row targets `R###`, `K-…` or `B-…` identifiers or `-`, not `{}`",
            r.target
        ))
    }
}

/// The findings of the ledger `rows` against `units`.
///
/// - `read` gives the text of a file of the working tree (`None` if it does not exist);
/// - `selected` limits the check to the units and rows of some files;
/// - `issue` gives the state (open or not) and body of an issue, or `None` offline (then only the
///   form `#<n>` is checked);
/// - `structure` checks the rows before their targets exist: the place of a target and a key,
///   not that the target holds the key;
/// - `kinds` names the kernels and block kinds a `kernel` or `block` row may target (`None`: not
///   checked).
///
/// # Errors
/// If `issue` fails.
pub fn check_rows(
    units: &[Unit],
    rows: &[Row],
    read: &dyn Fn(&str) -> Option<String>,
    selected: &dyn Fn(&str) -> bool,
    issue: &mut IssueLookup<'_>,
    structure: bool,
    kinds: Option<&Kinds>,
) -> anyhow::Result<Vec<Finding>> {
    let at = |line: usize, message: String| Finding {
        path: PathBuf::from(LEDGER),
        line,
        message,
    };
    let unit_ids: BTreeSet<&str> = units.iter().map(|u| u.id.as_str()).collect();
    let mut by_unit: BTreeMap<&str, Vec<&Row>> = BTreeMap::new();
    for r in rows.iter().filter(|r| {
        r.class != crate::harvest_verify::PLACE && r.class != crate::harvest_verify::ALSO
    }) {
        by_unit.entry(r.unit.as_str()).or_default().push(r);
    }
    let mut out = Vec::new();
    for u in units.iter().filter(|u| selected(u.path())) {
        if !by_unit.contains_key(u.id.as_str()) {
            let (p, l) = location(&u.id);
            out.push(Finding {
                path: PathBuf::from(p),
                line: l.unwrap_or(0),
                message: format!("the {} unit `{}` has no row in the ledger", u.kind, u.label),
            });
        }
    }
    let mut tree = Tree {
        read,
        cache: BTreeMap::new(),
    };
    let row_of = |unit: &str| by_unit.get(unit).and_then(|v| v.first().copied());
    for r in rows.iter().filter(|r| selected(location(&r.unit).0)) {
        if r.class == crate::harvest_verify::PLACE || r.class == crate::harvest_verify::ALSO {
            if let Err(message) = place_row(r) {
                out.push(at(r.line, message));
            }
            continue;
        }
        // A unit may carry its parts to several targets, one row each (a decision on several
        // kernels, a section whose parts go to different files); a dropped unit drops all of it.
        let siblings = by_unit.get(r.unit.as_str()).map_or(&[][..], Vec::as_slice);
        if siblings.len() > 1 {
            if siblings.iter().any(|o| o.class == "history") {
                out.push(at(
                    r.line,
                    format!(
                        "the unit `{}` has more than one row and one is `history`: a dropped \
                         unit has one row",
                        r.unit
                    ),
                ));
            } else if siblings
                .iter()
                .any(|o| o.line != r.line && o.target == r.target && o.key == r.key)
            {
                out.push(at(
                    r.line,
                    format!(
                        "the unit `{}` has more than one row with the target `{}` and the key `{}`",
                        r.unit, r.target, r.key
                    ),
                ));
            } else if shared_key(r, siblings) {
                out.push(at(
                    r.line,
                    format!(
                        "the unit `{}` gives the key `{}` to more than one kernel or block file: \
                         each file a phrase of its own part, or the shared part in one file",
                        r.unit, r.key
                    ),
                ));
            }
        }
        if !unit_ids.contains(r.unit.as_str()) {
            out.push(at(r.line, format!("`{}` is no unit", r.unit)));
        }
        let class = r.class.as_str();
        let prefix_ok = |prefix: &str| r.target.starts_with(prefix);
        let checked = match class {
            "history" => {
                if r.note.is_empty() {
                    Err("a `history` row says why in its note".to_string())
                } else {
                    Ok(())
                }
            }
            "issue" => match r
                .target
                .strip_prefix('#')
                .and_then(|n| n.parse::<u64>().ok())
            {
                None => Err(format!(
                    "the issue target `{}` is not of the form `#<n>`",
                    r.target
                )),
                Some(n) => match issue(n)? {
                    None => Ok(()),
                    Some((false, _)) => Err(format!("the issue #{n} is not open")),
                    Some((true, body))
                        if !squash(&body).contains(&squash(&r.key)) || r.key.is_empty() =>
                    {
                        Err(format!("the issue #{n} does not hold the key `{}`", r.key))
                    }
                    Some(_) => Ok(()),
                },
            },
            "done" => {
                let (p, _) = location(&r.target);
                if tree.text(p).is_none() {
                    Err(format!("the `done` path `{p}` does not exist"))
                } else if r.key.is_empty() {
                    Ok(())
                } else {
                    tree.holds(&r.target, &r.key)
                }
            }
            "superseded" if unit_ids.contains(r.target.as_str()) || row_of(&r.target).is_some() => {
                let mut seen = BTreeSet::from([r.unit.as_str()]);
                let mut next = r.target.as_str();
                loop {
                    match row_of(next) {
                        None => {
                            break Err(format!(
                                "the `superseded` chain ends in `{next}`, a unit without a row"
                            ));
                        }
                        Some(n) if n.class == "history" => {
                            break Err(format!(
                                "the `superseded` chain ends in the `history` row of `{next}`"
                            ));
                        }
                        Some(n)
                            if n.class == "superseded"
                                && (unit_ids.contains(n.target.as_str())
                                    || row_of(&n.target).is_some()) =>
                        {
                            if !seen.insert(next) {
                                break Err(format!("the `superseded` chain returns to `{next}`"));
                            }
                            next = n.target.as_str();
                        }
                        Some(_) => break Ok(()),
                    }
                }
            }
            "rule" | "kernel" | "block" | "crate" | "method" | "doc" | "code" | "archive"
            | "superseded" => {
                let place = match class {
                    "rule" => (r.target == crate::docs_check::RULES)
                        .then_some(())
                        .ok_or("`docs/rules.md`"),
                    "kernel" => prefix_ok("docs/kernels/")
                        .then_some(())
                        .ok_or("`docs/kernels/<kernel>.md`"),
                    "block" => prefix_ok("docs/blocks/")
                        .then_some(())
                        .ok_or("`docs/blocks/<block>.md`"),
                    "crate" => prefix_ok("crates/")
                        .then_some(())
                        .ok_or("a file under `crates/<crate>/`"),
                    "method" => (r.target == "docs/method.md")
                        .then_some(())
                        .ok_or("`docs/method.md`"),
                    "archive" => prefix_ok("docs/archive/")
                        .then_some(())
                        .ok_or("a file under `docs/archive/`"),
                    "doc" => DOCS
                        .contains(&r.target.as_str())
                        .then_some(())
                        .ok_or("one of the documents that stay"),
                    "code" => location(&r.target).1.map(|_| ()).ok_or("`path:line`"),
                    _ => Ok(()),
                };
                let named = match (class, kinds) {
                    ("kernel" | "block", Some(k)) if place.is_ok() => {
                        kind_place(r, k, class == "kernel")
                    }
                    _ => Ok(()),
                };
                match place {
                    Err(want) => Err(format!(
                        "a `{class}` row targets {want}, not `{}`",
                        r.target
                    )),
                    Ok(()) if named.is_err() => named,
                    Ok(()) if structure => {
                        if r.key.is_empty() && !(class == "superseded" && r.target.is_empty()) {
                            Err("the row has no key".into())
                        } else if class == "superseded" && r.target.is_empty() {
                            Err("a `superseded` row names where it is stated".into())
                        } else {
                            Ok(())
                        }
                    }
                    Ok(()) => tree.holds(&r.target, &r.key),
                }
            }
            other => Err(format!(
                "the class `{other}` is none of {}",
                CLASSES.join(", ")
            )),
        };
        if let Err(message) = checked {
            out.push(at(r.line, message));
        }
    }
    Ok(out)
}

/// The files of the working tree, read once.
struct Tree<'a> {
    read: &'a dyn Fn(&str) -> Option<String>,
    cache: BTreeMap<String, Option<String>>,
}

impl Tree<'_> {
    fn text(&mut self, p: &str) -> Option<String> {
        let read = self.read;
        self.cache
            .entry(p.to_string())
            .or_insert_with(|| read(p))
            .clone()
    }

    /// Whether the target holds the key: the whole file, or ten lines from `path:line`.
    fn holds(&mut self, target: &str, key: &str) -> Result<(), String> {
        let (p, line) = location(target);
        let Some(text) = self.text(p) else {
            return Err(format!("the target `{p}` does not exist"));
        };
        let scope = match line {
            Some(l) => {
                let lines: Vec<&str> = text.lines().collect();
                if l == 0 || l > lines.len() {
                    return Err(format!("the target `{target}` has no line {l}"));
                }
                lines[l - 1..lines.len().min(l + 9)].join(" ")
            }
            None => text,
        };
        if key.is_empty() {
            return Err("the row has no key".into());
        }
        if squash(&scope).contains(&squash(key)) {
            Ok(())
        } else {
            Err(format!("the key `{key}` is not at `{target}`"))
        }
    }
}

/// The issue `n` via `gh issue view`: open or not, and its text: the title, the body and the
/// comments (a long specification continues in the comments).
///
/// # Errors
/// If `gh` fails or its answer cannot be parsed.
pub fn gh_issue(n: u64) -> anyhow::Result<Option<(bool, String)>> {
    let out = Command::new("gh")
        .args([
            "issue",
            "view",
            &n.to_string(),
            "--json",
            "state,title,body,comments",
        ])
        .output()
        .context("cannot run gh")?;
    if !out.status.success() {
        bail!(
            "gh issue view {n}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).context("gh issue view")?;
    Ok(Some(issue_text(&v)))
}

/// The state and the text (title, body, comments) of an issue in the JSON of `gh issue view`.
fn issue_text(v: &serde_json::Value) -> (bool, String) {
    let open = v["state"].as_str() == Some("OPEN");
    let mut text = [&v["title"], &v["body"]]
        .iter()
        .filter_map(|t| t.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    for c in v["comments"].as_array().into_iter().flatten() {
        text.push('\n');
        text.push_str(c["body"].as_str().unwrap_or(""));
    }
    (open, text)
}

fn git(root: &Path, args: &[&str]) -> anyhow::Result<Vec<u8>> {
    let out = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .with_context(|| format!("cannot run git {}", args.join(" ")))?;
    if !out.status.success() {
        bail!(
            "git {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(out.stdout)
}

/// The harvested files with their text, of the working tree or of the revision `base`.
///
/// # Errors
/// If Git fails.
pub fn source_texts(root: &Path, base: Option<&str>) -> anyhow::Result<Vec<(String, String)>> {
    match base {
        None => {
            let tracked: Vec<String> = refs::tracked_files(root)?
                .into_iter()
                .filter(|p| is_source(p))
                .collect();
            Ok(refs::read_texts(root, &tracked))
        }
        Some(rev) => {
            let list = git(root, &["ls-tree", "-r", "--name-only", rev])?;
            let mut out = Vec::new();
            for p in String::from_utf8_lossy(&list)
                .lines()
                .filter(|p| is_source(p))
            {
                let blob = git(root, &["show", &format!("{rev}:{p}")])?;
                out.push((p.to_string(), String::from_utf8_lossy(&blob).into_owned()));
            }
            Ok(out)
        }
    }
}

/// `cargo xtask harvest …`.
///
/// # Errors
/// On a wrong command line or if a file or tool fails.
pub fn run(root: &Path, args: &[&str]) -> anyhow::Result<bool> {
    match args {
        ["list", rest @ ..] => {
            let mut base = None;
            let mut show_diff = false;
            let mut it = rest.iter();
            while let Some(a) = it.next() {
                match *a {
                    "--base" => base = it.next().copied(),
                    "--diff" => show_diff = true,
                    _ => bail!("{USAGE}"),
                }
            }
            let files = source_texts(root, base)?;
            if show_diff {
                print!("{}", ground_report(&files));
            } else {
                println!("unit\tkind\tlabel\ttext");
                for u in units(&files) {
                    println!("{}\t{}\t{}\t{}", u.id, u.kind, u.label, u.text);
                }
            }
            Ok(true)
        }
        ["check", rest @ ..] => {
            let online = rest.contains(&"--issues");
            let structure = rest.contains(&"--structure");
            if online && structure {
                bail!("{USAGE}");
            }
            let sources: Vec<&str> = rest
                .iter()
                .copied()
                .filter(|a| *a != "--issues" && *a != "--structure")
                .collect();
            let ledger = std::fs::read_to_string(root.join(LEDGER))
                .with_context(|| format!("cannot read {LEDGER}"))?;
            let (base, rows) = parse_ledger(&ledger);
            let units = units(&source_texts(root, base.as_deref())?);
            let read = |p: &str| std::fs::read_to_string(root.join(p)).ok();
            let selected = |p: &str| {
                sources.is_empty()
                    || sources
                        .iter()
                        .any(|s| p == *s || p.starts_with(&format!("{}/", s.trim_end_matches('/'))))
            };
            // One call of `gh` per issue: many rows name the same issue.
            let mut seen: BTreeMap<u64, Option<(bool, String)>> = BTreeMap::new();
            let mut issue = |n: u64| -> anyhow::Result<Option<(bool, String)>> {
                if !online {
                    return Ok(None);
                }
                if let Some(v) = seen.get(&n) {
                    return Ok(v.clone());
                }
                let v = gh_issue(n)?;
                seen.insert(n, v.clone());
                Ok(v)
            };
            let kinds = Kinds {
                kernels: crate::docs_check::kernel_names(root)?,
                blocks: crate::docs_check::block_kinds(),
            };
            let findings = check_rows(
                &units,
                &rows,
                &read,
                &selected,
                &mut issue,
                structure,
                Some(&kinds),
            )?;
            Ok(crate::commands::print_findings("harvest", &findings))
        }
        ["refs", "--verify"] => {
            let (report, ok) = crate::harvest_verify::run(root)?;
            print!("{report}");
            Ok(ok)
        }
        ["refs", rest @ ..] => {
            let counts = match rest {
                [] => false,
                ["--counts"] => true,
                _ => bail!("{USAGE}"),
            };
            print!("{}", refs_report(root, counts)?);
            Ok(true)
        }
        ["size", paths @ ..] => {
            print!("{}", size_report(root, paths)?);
            Ok(true)
        }
        _ => bail!("{USAGE}"),
    }
}

/// The newest ground rules and the differences of every older copy, in full.
#[must_use]
pub fn ground_report(files: &[(String, String)]) -> String {
    let mut s = String::new();
    let Some(g) = ground(files) else {
        return "no ground rules\n".into();
    };
    let short = |p: &str| p.rsplit('/').next().unwrap_or(p).to_string();
    let _ = writeln!(
        s,
        "newest: {} (equal: {})",
        g.newest,
        g.same
            .iter()
            .map(|p| short(p))
            .collect::<Vec<_>>()
            .join(" ")
    );
    for (group, _, hunks) in &g.older {
        let _ = writeln!(
            s,
            "\n== {} older copy in {} file(s): {} ({} difference(s))",
            short(&group[0]),
            group.len(),
            group.iter().map(|p| short(p)).collect::<Vec<_>>().join(" "),
            hunks.len()
        );
        for h in hunks {
            let _ = writeln!(s, "@@ {}:{}", group[0], h.line);
            for l in &h.old {
                let _ = writeln!(s, "- {l}");
            }
            for l in &h.new {
                let _ = writeln!(s, "+ {l}");
            }
        }
    }
    s
}

/// The test functions of a source file whose name holds a milestone or round name or a decision
/// number: line and name.
#[must_use]
pub fn named_tests(path: &str, text: &str) -> Vec<(usize, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let t = l.trim_start();
        let ext = Path::new(path).extension().and_then(|e| e.to_str());
        let name = if ext == Some("rs") {
            let Some(rest) = t
                .strip_prefix("fn ")
                .or_else(|| t.strip_prefix("pub fn "))
                .or_else(|| t.strip_prefix("async fn "))
            else {
                continue;
            };
            // An attribute `#[test]` (or `#[…::test]`, `#[wasm_bindgen_test]`) among the lines
            // of attributes and comments right above.
            let is_test = lines[..i]
                .iter()
                .rev()
                .take_while(|p| {
                    let p = p.trim_start();
                    p.starts_with("#[")
                        || p.starts_with("//")
                        || p.starts_with(')')
                        || p.starts_with('"')
                })
                .any(|p| {
                    let p = p.trim_start();
                    p.starts_with("#[test]")
                        || p.starts_with("#[wasm_bindgen_test")
                        || (p.starts_with("#[") && p.contains("::test"))
                });
            if !is_test {
                continue;
            }
            rest
        } else if ext == Some("py") {
            match t.strip_prefix("def test_") {
                Some(_) => &t[4..],
                None => continue,
            }
        } else {
            continue;
        };
        let ident: String = name
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if refs::scan_line(&ident)
            .iter()
            .any(|r| matches!(r.kind, Kind::Milestone | Kind::Round | Kind::Decision))
        {
            out.push((i + 1, ident));
        }
    }
    out
}

/// The kind of file for the inventory.
#[must_use]
pub fn file_type(path: &str) -> &'static str {
    let ext = path.rsplit_once('.').map_or("", |(_, e)| e);
    if path.starts_with(".github/") {
        "CI"
    } else if path == "benches/limits.json" {
        "limits.json"
    } else if path == "benches/vectorize.json" {
        "vectorize.json"
    } else if path.starts_with("benches/results/") {
        "results"
    } else if path.ends_with("Cargo.toml") || path.ends_with("package.json") || ext == "toml" {
        "manifests"
    } else {
        match ext {
            "rs" => "Rust",
            "py" => "Python",
            "md" if path.starts_with("docs/milestones/") => "milestone files",
            "md" if path.starts_with("docs/decisions-") => "decision files",
            "md" if path.starts_with("docs/") => "docs Markdown",
            "md" => "other Markdown",
            "json" => "other JSON",
            "yaml" | "yml" => "YAML",
            "js" | "mjs" | "ts" => "JavaScript",
            "sh" | "ps1" => "scripts",
            "c" | "h" | "cpp" => "C",
            "patch" => "patches",
            _ => "other",
        }
    }
}

/// The list of references (or with `counts` the inventory) of the tracked files under `root`.
///
/// # Errors
/// If Git or a file fails.
pub fn refs_report(root: &Path, counts: bool) -> anyhow::Result<String> {
    let tracked = refs::tracked_files(root)?;
    let files = refs::read_texts(root, &tracked);
    let mut found: Vec<(String, usize, String, String)> = refs::scan_files(&files)
        .into_iter()
        .map(|f| {
            let kind = if f.line == 0 {
                format!("file-name {}", f.reference.kind.name())
            } else {
                f.reference.kind.name().to_string()
            };
            (f.path, f.line, kind, f.reference.text)
        })
        .collect();
    for (path, text) in files.iter().filter(|(p, _)| !refs::exempt_path(p)) {
        for (line, name) in named_tests(path, text) {
            found.push((path.clone(), line, "test-fn".into(), name));
        }
    }
    let mut s = String::new();
    if counts {
        let mut table: BTreeMap<&str, BTreeMap<String, usize>> = BTreeMap::new();
        let mut kinds: BTreeSet<String> = BTreeSet::new();
        for (path, _, kind, _) in &found {
            *table
                .entry(file_type(path))
                .or_default()
                .entry(kind.clone())
                .or_default() += 1;
            kinds.insert(kind.clone());
        }
        let _ = writeln!(
            s,
            "| file type | {} |",
            kinds.iter().cloned().collect::<Vec<_>>().join(" | ")
        );
        let _ = writeln!(s, "| --- |{}", " ---: |".repeat(kinds.len()));
        let mut totals = vec![0usize; kinds.len()];
        for (ty, row) in &table {
            let cells: Vec<String> = kinds
                .iter()
                .enumerate()
                .map(|(i, k)| {
                    let n = row.get(k).copied().unwrap_or(0);
                    totals[i] += n;
                    n.to_string()
                })
                .collect();
            let _ = writeln!(s, "| {ty} | {} |", cells.join(" | "));
        }
        let totals: Vec<String> = totals.iter().map(ToString::to_string).collect();
        let _ = writeln!(s, "| total | {} |", totals.join(" | "));
        return Ok(s);
    }
    let ledger = std::fs::read_to_string(root.join(LEDGER)).ok();
    let (base, rows) = ledger.as_deref().map(parse_ledger).unwrap_or_default();
    let units = units(&source_texts(root, base.as_deref())?);
    let row_of: BTreeMap<&str, &Row> = rows.iter().map(|r| (r.unit.as_str(), r)).collect();
    let mut by_label: BTreeMap<String, Vec<&Unit>> = BTreeMap::new();
    for u in &units {
        if matches!(u.kind, "decision" | "item" | "rule" | "ground-rule") && !u.label.is_empty() {
            by_label.entry(u.label.clone()).or_default().push(u);
        }
    }
    let milestone_files: Vec<&str> = tracked
        .iter()
        .filter(|p| p.starts_with("docs/milestones/"))
        .map(String::as_str)
        .collect();
    for (path, line, kind, text) in &found {
        let named: Vec<String> = match kind.as_str() {
            "decision" | "open-item" => by_label
                .get(
                    &text
                        .strip_prefix('d')
                        .map_or_else(|| text.clone(), |n| format!("D{n}")),
                )
                .map(|v| v.iter().map(|u| u.id.clone()).collect())
                .unwrap_or_default(),
            "ground-rule" => by_label
                .iter()
                .filter(|(l, _)| *l == text || l.starts_with(&format!("{text}.")))
                .flat_map(|(_, v)| v.iter().map(|u| u.id.clone()))
                .collect(),
            "rule-number" => {
                let n = text.split(' ').nth(1).unwrap_or("");
                by_label
                    .get(&format!("rule {n}"))
                    .map(|v| v.iter().map(|u| u.id.clone()).collect())
                    .unwrap_or_default()
            }
            "milestone" | "round" | "test-fn" | "file-name milestone" | "file-name round" => {
                milestone_file(&milestone_files, text).into_iter().collect()
            }
            _ => Vec::new(),
        };
        let shown: Vec<String> = named
            .iter()
            .map(|id| match row_of.get(id.as_str()) {
                Some(r) => format!("{LEDGER}:{} {} {}", r.line, r.class, r.target),
                None => id.clone(),
            })
            .collect();
        let column = match shown.len() {
            0 => "-".to_string(),
            1..=3 => shown.join(", "),
            n => format!("{} (+{})", shown[..3].join(", "), n - 3),
        };
        let _ = writeln!(s, "{path}:{line}\t{kind}\t{text}\t{column}");
    }
    Ok(s)
}

/// The milestone or round file a name points to: `M<nn>.<n>` and `m<nn>_<n>` to
/// `M<nn>.<n>-<topic>.md`, `O<n><x>` to `O<n><x>-<topic>.md`; a test name by the first
/// milestone or round name in it.
fn milestone_file(files: &[&str], text: &str) -> Option<String> {
    let token = refs::scan_line(text)
        .into_iter()
        .find(|r| matches!(r.kind, Kind::Milestone | Kind::Round))
        .map_or_else(|| text.to_string(), |r| r.text);
    let token = token.trim_matches('_');
    let name = if let Some(rest) = token.strip_prefix('m').or_else(|| token.strip_prefix('o')) {
        let head = if token.starts_with('m') { "M" } else { "O" };
        format!("{head}{}", rest.replace('_', "."))
    } else {
        // `M<nn>-<n>`: the item of a milestone names the milestone.
        token.split('-').next().unwrap_or(token).to_string()
    };
    files
        .iter()
        .find(|p| {
            p.strip_prefix("docs/milestones/")
                .and_then(|f| f.strip_prefix(name.as_str()))
                .is_some_and(|r| r.starts_with('-'))
        })
        .map(|p| (*p).to_string())
}

/// The bytes of every tracked Markdown file under one of `paths` (all if none), and the total.
///
/// # Errors
/// If Git or a file fails.
pub fn size_report(root: &Path, paths: &[&str]) -> anyhow::Result<String> {
    let mut s = String::new();
    let mut total = 0u64;
    let mut n = 0usize;
    for p in refs::tracked_files(root)?.iter().filter(|p| {
        crate::docs_check::is_markdown(p)
            && (paths.is_empty()
                || paths.iter().any(|q| {
                    p.as_str() == *q || p.starts_with(&format!("{}/", q.trim_end_matches('/')))
                }))
    }) {
        let bytes = std::fs::metadata(root.join(p))
            .with_context(|| format!("cannot read {p}"))?
            .len();
        total += bytes;
        n += 1;
        let _ = writeln!(s, "{bytes}\t{p}");
    }
    let _ = writeln!(s, "{total}\ttotal of {n} file(s)");
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text of a byte string: test data written as byte strings is no reference.
    fn s(b: &'static [u8]) -> &'static str {
        std::str::from_utf8(b).unwrap_or_default()
    }

    fn files(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter()
            .map(|(p, t)| ((*p).to_string(), (*t).to_string()))
            .collect()
    }

    const NEW_GROUND: &str = crate::refs::text(b"## Ground rules (identical)\n\nThese rules apply.\n\n### R1 \xe2\x80\x94 Work order\n\n1. First.\n2. Second:\n   - `cargo fmt`\n\n### R2 \xe2\x80\x94 Layers\n\nThe layer.\n\n| A | B |\n| --- | --- |\n| x | y |\n\n- Additional.\n\n## Scope\n");

    fn milestones() -> Vec<(String, String)> {
        let old = NEW_GROUND.replace(s(b"2. Second:"), s(b"2. Second, older:"));
        files(&[
            (s(b"docs/milestones/M09-old.md"), &format!("# A\n\n{old}")),
            (s(b"docs/milestones/M10-old.md"), &format!("# A\n\n{old}")),
            (
                s(b"docs/milestones/M44.1-new.md"),
                &format!("# A\n\n{NEW_GROUND}"),
            ),
            (
                s(b"docs/milestones/M44-mid.md"),
                &format!(
                    "# A\n\n{}",
                    NEW_GROUND.replace(s(b"\n## Scope"), s(b"\n\n\n## Scope"))
                ),
            ),
        ])
    }

    #[test]
    fn the_newest_ground_rules_are_named_and_the_older_diffed() {
        let g = ground(&milestones()).unwrap();
        assert_eq!(g.newest, s(b"docs/milestones/M44.1-new.md"));
        // Trailing blank lines make no difference.
        assert_eq!(g.same, vec![s(b"docs/milestones/M44-mid.md").to_string()]);
        assert_eq!(g.older.len(), 1);
        let (group, _, hunks) = &g.older[0];
        assert_eq!(group.len(), 2);
        assert_eq!(hunks.len(), 1);
        assert_eq!(hunks[0].old, vec![s(b"2. Second, older:").to_string()]);
        assert_eq!(hunks[0].new, vec![s(b"2. Second:").to_string()]);
        // The line of the difference in the first older file.
        assert_eq!(hunks[0].line, 10);
        let report = ground_report(&milestones());
        assert!(
            report.contains(s(b"newest: docs/milestones/M44.1-new.md")),
            "{report}"
        );
        assert!(report.contains(s(b"- 2. Second, older:")), "{report}");
    }

    #[test]
    fn the_bullets_of_the_backlog_are_units() {
        let fs = files(&[
            (
                BACKLOG,
                s(b"# Backlog\n\n## Later\n\n- **An idea:** text\n  - nested, no unit\n- plain bullet with more than eight words in its text here\n\n```\n- code, no unit\n```\n"),
            ),
            (s(b"docs/architecture.md"), s(b"# A\n\n- a bullet elsewhere is no unit\n")),
        ]);
        let us = units(&fs);
        let items: Vec<(&str, &str)> = us
            .iter()
            .filter(|u| u.kind == s(b"item"))
            .map(|u| (u.id.as_str(), u.label.as_str()))
            .collect();
        assert_eq!(
            items,
            vec![
                (s(b"docs/milestones/BACKLOG.md:5"), s(b"An idea:")),
                (
                    s(b"docs/milestones/BACKLOG.md:7"),
                    s(b"plain bullet with more than eight words in")
                ),
            ]
        );
    }

    #[test]
    fn the_units_cover_sections_rows_items_rules_and_ground_rules() {
        let mut fs = milestones();
        fs.extend(files(&[
            (
                s(b"docs/decisions-log.md"),
                s(b"# Decisions log\n\n| Date | Milestone | Decision | Reason |\n| --- | --- | --- | --- |\n| 2026-10-18 | M00 | no number | r |\n| 2026-10-28 | M22 | D28 (implementer decision): x | r |\n| 2026-11-08 | M20 | **Superseded by D2903** (why): D327: y | r |\n"),
            ),
            (
                s(b"docs/open-items.md"),
                s(b"# Open items\n\nIMEM-4 is closed by D3805.\n\n| Milestone | Item | Why | What |\n| --- | --- | --- | --- |\n| O3a | IO3-1: x | y | z |\n| M20 | M20-6 (old form) | y | z |\n"),
            ),
            (s(b"docs/rules.md"), s(b"# Rules\n## 1. The measure\n| # | Rule |\n| --- | --- |\n| 6a | Like with like. |\n")),
            (s(b"docs/milestones/R2-documents.md"), s(b"# R2\n## Not a source\n")),
            (s(b"README.md"), s(b"# Not a source\n")),
        ]));
        let us = units(&fs);
        let labels = |kind: &str| -> Vec<String> {
            us.iter()
                .filter(|u| u.kind == kind)
                .map(|u| u.label.clone())
                .collect()
        };
        assert_eq!(labels(s(b"decision")), vec![s(b""), s(b"D28"), s(b"D327")]);
        assert_eq!(
            labels(s(b"item")),
            vec![s(b"IMEM-4"), s(b"IO3-1"), s(b"M20-6")]
        );
        assert_eq!(labels(s(b"rule")), vec![s(b"rule 6a")]);
        assert_eq!(
            labels(s(b"ground-rule")),
            vec![
                s(b"R1"),
                s(b"R1.1"),
                s(b"R1.2"),
                s(b"R2"),
                s(b"R2.a"),
                s(b"R2.b"),
                s(b"R2.c")
            ]
        );
        // One difference, in the first older file only.
        let diffs: Vec<&Unit> = us.iter().filter(|u| u.kind == s(b"ground-diff")).collect();
        assert_eq!(diffs.len(), 1);
        assert_eq!(diffs[0].id, s(b"docs/milestones/M09-old.md:10"));
        // Sections: the ground rules are not sections; the spec and other files are no source.
        assert!(
            us.iter()
                .all(|u| !u.id.starts_with(SPEC) && !u.id.starts_with(s(b"README")))
        );
        assert!(
            us.iter()
                .any(|u| u.kind == s(b"section") && u.label == s(b"Scope"))
        );
        assert!(
            !us.iter()
                .any(|u| u.kind == s(b"section") && u.label.starts_with(s(b"R1")))
        );
        assert_eq!(
            us.iter().find(|u| u.label == s(b"D28")).unwrap().id,
            s(b"docs/decisions-log.md:6")
        );
    }

    fn unit_at(id: &str) -> Unit {
        Unit {
            id: id.into(),
            kind: s(b"section"),
            label: String::new(),
            text: String::new(),
        }
    }

    fn row(line: usize, fields: [&str; 5]) -> Row {
        Row {
            line,
            unit: fields[0].into(),
            class: fields[1].into(),
            target: fields[2].into(),
            key: fields[3].into(),
            note: fields[4].into(),
        }
    }

    fn checked(units: &[Unit], rows: &[Row], online: Option<(bool, &str)>) -> Vec<String> {
        checked_as(units, rows, online, false)
    }

    fn checked_as(
        units: &[Unit],
        rows: &[Row],
        online: Option<(bool, &str)>,
        structure: bool,
    ) -> Vec<String> {
        let tree: BTreeMap<&str, &str> = BTreeMap::from([
            (
                s(b"docs/rules.md"),
                s(b"| R012 | SIMD not slower\n than its scalar. |\n"),
            ),
            (
                s(b"docs/kernels/fft.md"),
                s(b"- K-fft-1: the tables stay.\n"),
            ),
            (
                s(b"crates/sdrk-core/src/lib.rs"),
                s(b"line 1\nline 2\n// the flush below 1e-30\n"),
            ),
            (s(b"tests/suite/tests/flush.rs"), "fn t() {}\n"),
            (s(b"docs/archive/ideas.md"), s(b"- an idea\n")),
        ]);
        let read = |p: &str| tree.get(p).map(|t| (*t).to_string());
        let mut issue = |_n: u64| Ok(online.map(|(open, body)| (open, body.to_string())));
        let kinds = Kinds {
            kernels: BTreeSet::from([
                s(b"fft_64").to_string(),
                s(b"add_real_q15").to_string(),
                s(b"mag").to_string(),
            ]),
            blocks: BTreeSet::from([s(b"agc").to_string()]),
        };
        check_rows(
            units,
            rows,
            &read,
            &|_| true,
            &mut issue,
            structure,
            Some(&kinds),
        )
        .unwrap()
        .into_iter()
        .map(|f| format!("{}:{} {}", f.path.display(), f.line, f.message))
        .collect()
    }

    /// The rows of the structure tests: targets of later steps, an issue, a `doc`
    /// target, and the failures the structure still finds.
    fn structure_rows() -> (Vec<Unit>, Vec<Row>) {
        let units: Vec<Unit> = (1..=14)
            .map(|i| unit_at(&format!("docs/a.md:{i}")))
            .collect();
        let rows = vec![
            row(
                1,
                [
                    s(b"docs/a.md:1"),
                    s(b"kernel"),
                    s(b"docs/kernels/mag.md"),
                    s(b"K-mag-1"),
                    s(b""),
                ],
            ),
            row(
                2,
                [s(b"docs/a.md:2"), s(b"issue"), s(b"#7"), s(b"Goal"), s(b"")],
            ),
            row(
                3,
                [
                    s(b"docs/a.md:3"),
                    s(b"doc"),
                    s(b"docs/testing.md"),
                    s(b"The suite"),
                    s(b""),
                ],
            ),
            row(
                4,
                [
                    s(b"docs/a.md:4"),
                    s(b"method"),
                    s(b"docs/method.md"),
                    s(b"Gates"),
                    s(b""),
                ],
            ),
            // the failures: no key, a wrong place, an issue without a number, a `doc`
            // target that is no kept document, a `done` path that does not exist, a
            // `superseded` row that names nothing.
            row(
                5,
                [
                    s(b"docs/a.md:5"),
                    s(b"block"),
                    s(b"docs/blocks/agc.md"),
                    s(b""),
                    s(b""),
                ],
            ),
            row(
                6,
                [
                    s(b"docs/a.md:6"),
                    s(b"kernel"),
                    s(b"docs/kernel/mag.md"),
                    s(b"K-mag-2"),
                    s(b""),
                ],
            ),
            row(
                7,
                [s(b"docs/a.md:7"), s(b"issue"), s(b"#I"), s(b"x"), s(b"")],
            ),
            row(
                8,
                [
                    s(b"docs/a.md:8"),
                    s(b"doc"),
                    s(b"docs/pipeline.md"),
                    s(b"Model"),
                    s(b""),
                ],
            ),
            row(
                9,
                [
                    s(b"docs/a.md:9"),
                    s(b"done"),
                    s(b"tests/none.rs"),
                    s(b""),
                    s(b""),
                ],
            ),
            row(
                10,
                [s(b"docs/a.md:10"), s(b"superseded"), s(b""), s(b""), s(b"")],
            ),
            // a kernel file named after no kernel, a key of another file, a block file named
            // after no block kind, a placeholder of an issue (`#I<n>`, no longer taken).
            row(
                11,
                [
                    s(b"docs/a.md:11"),
                    s(b"kernel"),
                    s(b"docs/kernels/crc.md"),
                    s(b"K-crc-1"),
                    s(b""),
                ],
            ),
            row(
                12,
                [
                    s(b"docs/a.md:12"),
                    s(b"kernel"),
                    s(b"docs/kernels/mag.md"),
                    s(b"K-fft-3"),
                    s(b""),
                ],
            ),
            row(
                13,
                [
                    s(b"docs/a.md:13"),
                    s(b"block"),
                    s(b"docs/blocks/nope.md"),
                    s(b"B-nope-1"),
                    s(b""),
                ],
            ),
            row(
                14,
                [s(b"docs/a.md:14"), s(b"issue"), s(b"#I22"), s(b"x"), s(b"")],
            ),
        ];
        (units, rows)
    }

    #[test]
    fn the_structure_check_takes_targets_of_later_steps() {
        let (units, rows) = structure_rows();
        let found = checked_as(&units, &rows, None, true);
        let expected = [
            s(b"docs/milestones/R2-ledger.tsv:5 the row has no key"),
            s(b"docs/milestones/R2-ledger.tsv:6 a `kernel` row targets `docs/kernels/<kernel>.md`, not `docs/kernel/mag.md`"),
            s(b"docs/milestones/R2-ledger.tsv:7 the issue target `#I` is not of the form `#<n>`"),
            s(b"docs/milestones/R2-ledger.tsv:8 a `doc` row targets one of the documents that stay, not `docs/pipeline.md`"),
            s(b"docs/milestones/R2-ledger.tsv:9 the `done` path `tests/none.rs` does not exist"),
            s(b"docs/milestones/R2-ledger.tsv:10 a `superseded` row names where it is stated"),
            s(b"docs/milestones/R2-ledger.tsv:11 `docs/kernels/crc.md` is named after no kernel"),
            s(b"docs/milestones/R2-ledger.tsv:12 the key `K-fft-3` is not of the form `K-mag-<n>` of its file"),
            s(b"docs/milestones/R2-ledger.tsv:13 `docs/blocks/nope.md` is named after no block kind"),
            s(b"docs/milestones/R2-ledger.tsv:14 the issue target `#I22` is not of the form `#<n>`"),
        ];
        assert_eq!(found, expected);
    }

    #[test]
    fn the_full_check_wants_the_targets_and_an_issue_number() {
        let (units, mut rows) = structure_rows();
        rows[1].target = s(b"#I7").to_string();
        let found = checked_as(&units, &rows[..4], None, false);
        let expected = [
            s(b"docs/milestones/R2-ledger.tsv:1 the target `docs/kernels/mag.md` does not exist"),
            s(b"docs/milestones/R2-ledger.tsv:2 the issue target `#I7` is not of the form `#<n>`"),
            s(b"docs/milestones/R2-ledger.tsv:3 the target `docs/testing.md` does not exist"),
            s(b"docs/milestones/R2-ledger.tsv:4 the target `docs/method.md` does not exist"),
        ];
        assert_eq!(
            found
                .iter()
                .filter(|f| f.starts_with(s(b"docs/milestones/R2-ledger.tsv")))
                .map(String::as_str)
                .collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn a_unit_gives_each_kernel_or_block_file_a_key_of_its_own() {
        let units = vec![unit_at(s(b"docs/a.md:1")), unit_at(s(b"docs/a.md:2"))];
        let r = |line: usize, unit: &'static [u8], target: &'static [u8], key: &'static [u8]| {
            row(line, [s(unit), s(b"kernel"), s(target), s(key), s(b"")])
        };
        let rows = vec![
            // One phrase for two kernel files: the check cannot tell that each got its part.
            r(
                1,
                b"docs/a.md:1",
                b"docs/kernels/fft.md",
                b"the shared loop",
            ),
            r(
                2,
                b"docs/a.md:1",
                b"docs/kernels/mag.md",
                b"the shared loop",
            ),
            // A phrase of its own per file, and a section name as the key, pass.
            r(3, b"docs/a.md:1", b"docs/kernels/fft.md", b"the tables"),
            r(
                4,
                b"docs/a.md:1",
                b"docs/kernels/mag.md",
                b"the square root",
            ),
            r(5, b"docs/a.md:2", b"docs/kernels/fft.md", b"Forms tried"),
            r(6, b"docs/a.md:2", b"docs/kernels/mag.md", b"Forms tried"),
        ];
        let found = checked_as(&units, &rows, None, true);
        let expected = [1, 2].map(|l| {
            format!(
                "{LEDGER}:{l} the unit `docs/a.md:1` gives the key `the shared loop` to more than \
                 one kernel or block file: each file a phrase of its own part, or the shared part \
                 in one file"
            )
        });
        assert_eq!(found, expected);
    }

    #[test]
    fn good_rows_pass() {
        let units: Vec<Unit> = (1..=10)
            .map(|i| unit_at(&format!("docs/a.md:{i}")))
            .collect();
        let rows = vec![
            row(
                1,
                [
                    s(b"docs/a.md:1"),
                    s(b"rule"),
                    s(b"docs/rules.md"),
                    s(b"SIMD not slower than its scalar"),
                    s(b""),
                ],
            ),
            row(
                2,
                [
                    s(b"docs/a.md:2"),
                    s(b"kernel"),
                    s(b"docs/kernels/fft.md"),
                    s(b"the tables stay"),
                    s(b""),
                ],
            ),
            row(
                3,
                [
                    s(b"docs/a.md:3"),
                    s(b"code"),
                    s(b"crates/sdrk-core/src/lib.rs:2"),
                    s(b"flush below"),
                    s(b""),
                ],
            ),
            row(
                4,
                [s(b"docs/a.md:4"), s(b"issue"), s(b"#191"), s(b"x"), s(b"")],
            ),
            row(
                5,
                [
                    s(b"docs/a.md:5"),
                    s(b"done"),
                    s(b"tests/suite/tests/flush.rs"),
                    s(b""),
                    s(b""),
                ],
            ),
            row(
                6,
                [
                    s(b"docs/a.md:6"),
                    s(b"superseded"),
                    s(b"docs/a.md:7"),
                    s(b""),
                    s(b""),
                ],
            ),
            row(
                7,
                [
                    s(b"docs/a.md:7"),
                    s(b"superseded"),
                    s(b"docs/a.md:1"),
                    s(b""),
                    s(b""),
                ],
            ),
            row(
                8,
                [
                    s(b"docs/a.md:8"),
                    s(b"history"),
                    s(b""),
                    s(b""),
                    s(b"a step report"),
                ],
            ),
            row(
                9,
                [
                    s(b"docs/a.md:9"),
                    s(b"archive"),
                    s(b"docs/archive/ideas.md"),
                    s(b"an idea"),
                    s(b""),
                ],
            ),
            // A unit on two kernels: one row per target.
            row(
                10,
                [
                    s(b"docs/a.md:10"),
                    s(b"kernel"),
                    s(b"docs/kernels/fft.md"),
                    s(b"the tables stay"),
                    s(b""),
                ],
            ),
            row(
                11,
                [
                    s(b"docs/a.md:10"),
                    s(b"done"),
                    s(b"tests/suite/tests/flush.rs"),
                    s(b""),
                    s(b""),
                ],
            ),
        ];
        assert_eq!(checked(&units, &rows, None), Vec::<String>::new());
    }

    #[test]
    fn each_failure_of_the_ledger_is_a_finding() {
        let units: Vec<Unit> = (1..=15)
            .map(|i| unit_at(&format!("docs/a.md:{i}")))
            .collect();
        let rows = vec![
            // 2: no row for unit 2.
            row(
                1,
                [
                    s(b"docs/a.md:1"),
                    s(b"rule"),
                    s(b"docs/rules.md"),
                    s(b"not there"),
                    s(b""),
                ],
            ),
            row(
                3,
                [
                    s(b"docs/a.md:3"),
                    s(b"rule"),
                    s(b"docs/kernels/fft.md"),
                    s(b"the tables stay"),
                    s(b""),
                ],
            ),
            row(
                4,
                [
                    s(b"docs/a.md:4"),
                    s(b"code"),
                    s(b"crates/sdrk-core/src/lib.rs"),
                    s(b"flush below"),
                    s(b""),
                ],
            ),
            row(
                5,
                [s(b"docs/a.md:5"), s(b"issue"), s(b"191"), s(b"x"), s(b"")],
            ),
            row(
                6,
                [
                    s(b"docs/a.md:6"),
                    s(b"done"),
                    s(b"tests/none.rs"),
                    s(b""),
                    s(b""),
                ],
            ),
            row(
                7,
                [
                    s(b"docs/a.md:7"),
                    s(b"superseded"),
                    s(b"docs/a.md:2"),
                    s(b""),
                    s(b""),
                ],
            ),
            row(
                8,
                [
                    s(b"docs/a.md:8"),
                    s(b"superseded"),
                    s(b"docs/a.md:9"),
                    s(b""),
                    s(b""),
                ],
            ),
            row(
                9,
                [s(b"docs/a.md:9"), s(b"history"), s(b""), s(b""), s(b"")],
            ),
            row(
                10,
                [
                    s(b"docs/a.md:10"),
                    s(b"kernel"),
                    s(b"docs/kernels/add.md"),
                    s(b"x"),
                    s(b""),
                ],
            ),
            row(
                11,
                [s(b"docs/a.md:11"), s(b"guess"), s(b"x"), s(b"x"), s(b"")],
            ),
            row(
                12,
                [
                    s(b"docs/a.md:12"),
                    s(b"superseded"),
                    s(b"docs/a.md:13"),
                    s(b""),
                    s(b""),
                ],
            ),
            row(
                13,
                [
                    s(b"docs/a.md:13"),
                    s(b"superseded"),
                    s(b"docs/a.md:12"),
                    s(b""),
                    s(b""),
                ],
            ),
            row(
                14,
                [s(b"docs/a.md:99"), s(b"history"), s(b""), s(b""), s(b"x")],
            ),
            row(
                15,
                [
                    s(b"docs/a.md:14"),
                    s(b"code"),
                    s(b"crates/sdrk-core/src/lib.rs:7"),
                    s(b"x"),
                    s(b""),
                ],
            ),
            row(
                16,
                [s(b"docs/a.md:14"), s(b"history"), s(b""), s(b""), s(b"x")],
            ),
            // A row in a file without units (a typo of the path) is no unit either.
            row(
                17,
                [s(b"docs/b.md:5"), s(b"history"), s(b""), s(b""), s(b"x")],
            ),
            // Two rows of one unit with the same target and key.
            row(
                18,
                [
                    s(b"docs/a.md:15"),
                    s(b"kernel"),
                    s(b"docs/kernels/fft.md"),
                    s(b"the tables stay"),
                    s(b""),
                ],
            ),
            row(
                19,
                [
                    s(b"docs/a.md:15"),
                    s(b"kernel"),
                    s(b"docs/kernels/fft.md"),
                    s(b"the tables stay"),
                    s(b""),
                ],
            ),
        ];
        let f = checked(&units, &rows, None);
        let has = |at: &str, text: &str| {
            assert!(
                f.iter().any(|l| l.starts_with(at) && l.contains(text)),
                "{at} {text}: {f:#?}"
            );
        };
        has(s(b"docs/a.md:2 "), s(b"has no row"));
        has(&format!("{LEDGER}:1 "), s(b"the key `not there` is not at"));
        has(
            &format!("{LEDGER}:3 "),
            s(b"a `rule` row targets `docs/rules.md`"),
        );
        has(
            &format!("{LEDGER}:4 "),
            s(b"a `code` row targets `path:line`"),
        );
        has(&format!("{LEDGER}:5 "), s(b"not of the form `#<n>`"));
        has(
            &format!("{LEDGER}:6 "),
            s(b"the `done` path `tests/none.rs` does not exist"),
        );
        has(&format!("{LEDGER}:7 "), s(b"a unit without a row"));
        has(&format!("{LEDGER}:8 "), s(b"ends in the `history` row"));
        has(&format!("{LEDGER}:9 "), s(b"says why in its note"));
        has(
            &format!("{LEDGER}:10 "),
            s(b"the target `docs/kernels/add.md` does not exist"),
        );
        has(&format!("{LEDGER}:11 "), s(b"the class `guess` is none of"));
        has(&format!("{LEDGER}:12 "), s(b"returns to"));
        has(&format!("{LEDGER}:14 "), s(b"is no unit"));
        has(&format!("{LEDGER}:15 "), s(b"has no line 7"));
        has(&format!("{LEDGER}:15 "), s(b"one is `history`"));
        has(&format!("{LEDGER}:16 "), s(b"one is `history`"));
        has(
            &format!("{LEDGER}:18 "),
            s(b"more than one row with the target `docs/kernels/fft.md` and the key `the tables stay`"),
        );
        has(
            &format!("{LEDGER}:19 "),
            s(b"more than one row with the target"),
        );
        has(&format!("{LEDGER}:17 "), s(b"is no unit"));
        assert_eq!(f.len(), 20, "{f:#?}");
    }

    #[test]
    fn a_place_row_names_a_place_outside_the_files_that_go_and_identifiers() {
        let place = |unit: &str, target: &str, key: &str, note: &str| {
            row(20, [unit, crate::harvest_verify::PLACE, target, key, note])
        };
        let good = [
            place("src/lib.rs:2", "R008", s(b"D32"), "the rule at this place"),
            place(
                "src/lib.rs",
                "R008 K-fft-1",
                s(b"D32"),
                "the rules of this file",
            ),
            place("src/lib.rs:3", "-", s(b"D32"), "removed here"),
            place(
                s(b"CONTRIBUTING.md:8"),
                "-",
                s(b"D32"),
                "a harvested file that stays",
            ),
        ];
        assert_eq!(checked(&[], &good, None), Vec::<String>::new());
        // A place row is no row of its unit: the unit still has none.
        let units = vec![unit_at(s(b"CONTRIBUTING.md:8"))];
        let f = checked(&units, &good[3..], None);
        assert!(
            f.len() == 1 && f[0].contains(s(b"has no row in the ledger")),
            "{f:?}"
        );
        let bad = [
            place(s(b"docs/decisions-log.md:5"), "R008", s(b"D32"), "n"),
            place(s(b"docs/milestones/M44-qam.md:5"), "-", s(b"D32"), "n"),
            place("src/lib.rs:2", "", s(b"D32"), "n"),
            place("src/lib.rs:2", s(b"D33"), s(b"D32"), "n"),
            place("src/lib.rs:2", "R008", "", "n"),
            place("src/lib.rs:2", "R008", s(b"D32"), ""),
        ];
        assert_eq!(checked(&[], &bad, None).len(), bad.len());
        // An `also` row: a place `path:line` and identifiers.
        let also = |unit: &str, target: &str| {
            row(
                20,
                [unit, crate::harvest_verify::ALSO, target, s(b"D32"), "n"],
            )
        };
        assert_eq!(
            checked(&[], &[also("src/lib.rs:2", "R016")], None),
            Vec::<String>::new()
        );
        let bad = [also("src/lib.rs", "R016"), also("src/lib.rs:2", "-")];
        assert_eq!(checked(&[], &bad, None).len(), bad.len());
    }

    #[test]
    fn an_issue_target_is_checked_online_for_an_open_issue_with_the_key() {
        let units = vec![unit_at(s(b"docs/a.md:1"))];
        let rows = vec![row(
            1,
            [
                s(b"docs/a.md:1"),
                s(b"issue"),
                s(b"#12"),
                s(b"the FFT tables"),
                s(b""),
            ],
        )];
        assert_eq!(
            checked(
                &units,
                &rows,
                Some((true, s(b"Problem: the FFT\ntables cost")))
            ),
            Vec::<String>::new()
        );
        let closed = checked(&units, &rows, Some((false, s(b"the FFT tables"))));
        assert!(closed[0].contains(s(b"is not open")), "{closed:?}");
        let other = checked(&units, &rows, Some((true, s(b"something else"))));
        assert!(other[0].contains(s(b"does not hold the key")), "{other:?}");
    }

    #[test]
    fn the_text_of_an_issue_is_its_title_body_and_comments() {
        let v: serde_json::Value = serde_json::from_str(
            r#"{"state": "OPEN", "title": "Kernel spread", "body": "Problem.",
                "comments": [{"body": "Specification, part 2."}, {"body": "Shared conventions"}]}"#,
        )
        .unwrap();
        let (open, text) = issue_text(&v);
        assert!(open);
        for key in ["Kernel spread", "Problem.", "part 2", "Shared conventions"] {
            assert!(text.contains(key), "{key}: {text}");
        }
        let v: serde_json::Value =
            serde_json::from_str(r#"{"state": "CLOSED", "title": "t", "body": null}"#).unwrap();
        assert_eq!(issue_text(&v), (false, "t".to_string()));
    }

    #[test]
    fn the_ledger_is_parsed_with_its_base() {
        let text = s(b"# base: d799f1c6\nunit\tclass\ttarget\tkey\tnote\ndocs/a.md:1\trule\tdocs/rules.md\tkey\n");
        let (base, rows) = parse_ledger(text);
        assert_eq!(base.as_deref(), Some(s(b"d799f1c6")));
        assert_eq!(
            rows,
            vec![row(
                3,
                [
                    s(b"docs/a.md:1"),
                    s(b"rule"),
                    s(b"docs/rules.md"),
                    s(b"key"),
                    s(b"")
                ]
            )]
        );
    }

    #[test]
    fn test_functions_with_milestone_or_round_names_are_found() {
        let rs = s(b"#[test]\nfn kernels_m44_2_hold() {}\n#[test]\n#[ignore = \"x\"]\nfn plain() {}\n#[test]\nfn the_levels_of_o6b_measure() {}\nfn helper_m44() {}\n");
        assert_eq!(
            named_tests(s(b"x.rs"), rs),
            vec![
                (2, s(b"kernels_m44_2_hold").to_string()),
                (7, s(b"the_levels_of_o6b_measure").to_string())
            ]
        );
        let py = s(b"def test_m40_1_golden():\n    pass\ndef helper_m40():\n    pass\n");
        assert_eq!(
            named_tests(s(b"x.py"), py),
            vec![(1, s(b"test_m40_1_golden").to_string())]
        );
    }

    #[test]
    fn names_point_to_their_milestone_file() {
        let fs = [
            s(b"docs/milestones/M44-qam.md"),
            s(b"docs/milestones/M44.1-qam-building-blocks.md"),
            s(b"docs/milestones/O6b-portable-scalar.md"),
        ];
        assert_eq!(milestone_file(&fs, s(b"m44_1")).as_deref(), Some(fs[1]));
        assert_eq!(milestone_file(&fs, s(b"M44")).as_deref(), Some(fs[0]));
        assert_eq!(
            milestone_file(&fs, s(b"the_levels_of_o6b_measure")).as_deref(),
            Some(fs[2])
        );
        assert_eq!(milestone_file(&fs, s(b"M44-3")).as_deref(), Some(fs[0]));
    }

    #[test]
    fn the_file_types_of_the_inventory() {
        assert_eq!(file_type(s(b"benches/limits.json")), s(b"limits.json"));
        assert_eq!(file_type(s(b".github/workflows/ci.yml")), s(b"CI"));
        assert_eq!(file_type(s(b"crates/sdrk/Cargo.toml")), s(b"manifests"));
        assert_eq!(
            file_type(s(b"docs/milestones/M44-qam.md")),
            s(b"milestone files")
        );
        assert_eq!(file_type(s(b"tools/xtask/src/refs.rs")), s(b"Rust"));
    }

    #[test]
    fn the_sources_are_the_documents_and_milestone_files_but_the_spec() {
        assert!(
            is_source(s(b"docs/decisions-log.md")) && is_source(s(b"docs/milestones/M44-qam.md"))
        );
        assert!(is_source(s(b"CONTRIBUTING.md")) && is_source(s(b"docs/milestones/README.md")));
        assert!(!is_source(SPEC) && !is_source(LEDGER) && !is_source(s(b"README.md")));
        assert!(!is_source(s(b"docs/releases/0.1.0.md")) && !is_source(s(b"docs/README.md")));
    }
}
