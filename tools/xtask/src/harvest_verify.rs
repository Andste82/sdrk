//! `cargo xtask harvest refs --verify`: every old reference of the ledger base is, at its
//! place, replaced by exactly the `R###`, `K-…` or `B-…` its ledger row names, or removed where
//! the row's class allows it; and no old reference is left anywhere today. Removed with the
//! ledger in step 13 of the restructure of the documents.
//!
//! - **The old references** are those of [`crate::refs`] in the tracked files of the base
//!   revision the ledger names (`# base: REV`), outside the exempt files and outside the
//!   harvested documents that are gone or go in step 13 (their units are the ledger's rows).
//! - **The place** of a reference today follows its file through Git (`git diff -M` from the
//!   base to the working tree, renames included): an unchanged line is still the line; a
//!   changed line is its new line where a hunk replaces as many lines as it removes (and the
//!   line before or after it in the hunk where the words next to the reference moved there: a
//!   rewrapped text), else all the new lines of its hunk; a line a hunk only removes has no place left; a file deleted
//!   since the base took its references with it (reported, no violation); a rename the diff
//!   does not pair is named in [`RENAMED`].
//! - **What the place must hold** follows the rows of the unit the reference names (the
//!   decision, the open item, the rule or ground rule of the base): a `rule` row names the
//!   `R###` of `docs/rules.md` whose row holds its key (a section key: any rule of that
//!   section); a `kernel` or `block` row names its key where that is a `K-…` or `B-…`, else
//!   the decision of its target file whose item holds its key; a `superseded` row names what
//!   the end of its chain names. Every other class names no identifier, and its
//!   reference may be removed. A unit with several rows names any of their identifiers. A row
//!   of the class [`PLACE`] names the identifiers of one place (its unit `path:line` of the
//!   base, its key the old reference, its target the identifiers or `-` for removed), where the
//!   text cites the rule that states the fact at that place. A row of the class [`ALSO`] names
//!   the identifiers a place (its unit `path:line` of the base) cites besides that one, for the
//!   other facts its line states. Milestone and round names, names
//!   in lower case (functions, files, anchors; not `rule <n>`, which is checked against the
//!   row of its rule) and file names may always go. A range
//!   (`R081 to R090`, `K-fir-2 to K-fir-5`) cites every identifier in it.
//! - **Violations**: `forgotten` (the old reference is still at its place), `wrong-id` (the
//!   place cites other identifiers than the row names), `wrongly-removed` (the row names an
//!   identifier and the place cites none), `extra-id` (a line of a place that cites the
//!   identifier of its row also cites one, or a range end, that no old reference placed there
//!   names), `no-row` (the reference names a unit without a row,
//!   or no unit), `old-today` (an old reference in a file of today that no place accounts for),
//!   `stale-place` (a [`PLACE`] row that matches no old reference of the base, or an [`ALSO`]
//!   row whose place holds no identifier of its row).

#![allow(
    clippy::print_stdout,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::large_stack_frames,
    reason = "a tool of the restructure of the documents, removed with the ledger in its step 13; \
              its indices stay within the hunks and lines they walk; xtask is a host tool"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, bail};

use crate::harvest::{self, Row, Unit};
use crate::refs::{self, Kind};

/// The ledger class of a row that names the identifiers of one place.
pub const PLACE: &str = "place";

/// The ledger class of a row that names the identifiers a place cites for the other facts of
/// its line, besides the one that replaced its old reference.
pub const ALSO: &str = "also";

/// One hunk of a diff from the base to today, with the lines it removes and adds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hunk {
    /// The 1-based first line in the base file (for a hunk that removes nothing, the line
    /// before it).
    pub old_start: usize,
    /// The lines of the base it removes.
    pub old: Vec<String>,
    /// The 1-based first line in today's file.
    pub new_start: usize,
    /// The lines of today it adds.
    pub new: Vec<String>,
}

/// One file the diff changes: its base path, its path today (`None` if deleted) and its hunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    /// The path at the base; empty for a file added since.
    pub old: String,
    /// The path today; `None` for a file deleted since the base.
    pub new: Option<String>,
    /// The hunks, in the order of the file.
    pub hunks: Vec<Hunk>,
}

/// The changes of `git diff -M -U0` output.
#[must_use]
pub fn parse_diff(text: &str) -> Vec<Change> {
    let mut out: Vec<Change> = Vec::new();
    let mut lines = text.lines();
    let mut current: Option<Change> = None;
    while let Some(l) = lines.next() {
        if let Some(rest) = l.strip_prefix("diff --git ") {
            out.extend(current.take());
            let (a, b) = rest
                .strip_prefix("a/")
                .and_then(|r| r.split_once(" b/"))
                .unwrap_or((rest, rest));
            current = Some(Change {
                old: a.to_string(),
                new: Some(b.to_string()),
                hunks: Vec::new(),
            });
            continue;
        }
        let Some(c) = current.as_mut() else {
            continue;
        };
        if let Some(p) = l.strip_prefix("rename from ") {
            c.old = p.to_string();
        } else if let Some(p) = l.strip_prefix("rename to ") {
            c.new = Some(p.to_string());
        } else if l.starts_with("deleted file mode") {
            c.new = None;
        } else if l.starts_with("new file mode") {
            c.old = String::new();
        } else if let Some(h) = l.strip_prefix("@@ -") {
            let mut parts = h.split(' ');
            let range = |s: Option<&str>| -> (usize, usize) {
                let s = s.unwrap_or("").trim_start_matches(['-', '+']);
                let (a, n) = s.split_once(',').unwrap_or((s, "1"));
                (a.parse().unwrap_or(0), n.parse().unwrap_or(0))
            };
            let (old_start, old_n) = range(parts.next());
            let (new_start, new_n) = range(parts.next());
            let mut hunk = Hunk {
                old_start,
                old: Vec::new(),
                new_start,
                new: Vec::new(),
            };
            while hunk.old.len() < old_n || hunk.new.len() < new_n {
                let Some(body) = lines.next() else { break };
                if let Some(t) = body.strip_prefix('-') {
                    hunk.old.push(t.to_string());
                } else if let Some(t) = body.strip_prefix('+') {
                    hunk.new.push(t.to_string());
                }
            }
            c.hunks.push(hunk);
        }
    }
    out.extend(current);
    out
}

/// The change of the file `old_path` with the text `old` of the base to the file `new_path`
/// with the text `new` of today, by the longest common subsequence of their lines.
#[must_use]
pub fn change_of(old_path: &str, new_path: &str, old: &str, new: &str) -> Change {
    let lines = |t: &str| t.lines().map(str::to_string).collect::<Vec<_>>();
    let mut shift: isize = 0;
    let hunks = harvest::diff(&lines(old), &lines(new))
        .into_iter()
        .map(|h| {
            let old_start = if h.old.is_empty() { h.line - 1 } else { h.line };
            let new_start = h.line.saturating_add_signed(shift);
            shift += h.new.len().cast_signed() - h.old.len().cast_signed();
            Hunk {
                old_start,
                old: h.old,
                new_start,
                new: h.new,
            }
        })
        .collect();
    Change {
        old: old_path.to_string(),
        new: Some(new_path.to_string()),
        hunks,
    }
}

/// The renames of the base files whose successor `git diff -M` does not pair with them (it
/// sees a deleted and an added file, or pairs the successor with another file): the base path
/// and its path today.
pub const RENAMED: &[(&str, &str)] = &[
    (
        refs::text(b"tests/baseline/m44_2/constants.txt"),
        "tests/baseline/qam_kernels/constants.txt",
    ),
    (
        refs::text(b"tests/suite/tests/suite_m43.rs"),
        "tests/suite/tests/suite_dot_complex_equalize.rs",
    ),
];

/// `changes` with each pair of `renamed` (base path, path today) as the change from the base
/// text in `base` to today's text in `today`, in place of what the diff saw for either path.
///
/// # Errors
/// If a path of a pair is missing at the base or today.
pub fn pair_renames(
    mut changes: Vec<Change>,
    renamed: &[(&str, &str)],
    base: &[(String, String)],
    today: &[(String, String)],
) -> anyhow::Result<Vec<Change>> {
    let text = |files: &[(String, String)], path: &str| {
        files
            .iter()
            .find(|(p, _)| p == path)
            .map(|(_, t)| t.clone())
    };
    for &(old, new) in renamed {
        let (Some(a), Some(b)) = (text(base, old), text(today, new)) else {
            bail!("the rename {old} -> {new}: a path is missing at the base or today");
        };
        let mut paired_away = Vec::new();
        changes.retain(|c| {
            let mine = c.old == old || c.new.as_deref() == Some(new);
            if mine && !c.old.is_empty() && c.old != old {
                paired_away.push(c.old.clone());
            }
            !mine
        });
        // A base file the diff paired with the successor is deleted, as far as it knows.
        for p in paired_away {
            changes.push(Change {
                old: p,
                new: None,
                hunks: Vec::new(),
            });
        }
        changes.push(change_of(old, new, &a, &b));
    }
    Ok(changes)
}

/// Where a line of the base is today.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Place {
    /// Unchanged, at this line of today's file.
    Same(usize),
    /// Changed: the new lines (line and text) that replace it.
    Lines(Vec<(usize, String)>),
    /// Removed without a replacement.
    Removed,
    /// Its file is deleted since the base.
    Deleted,
}

/// The place today of `line` of a base file whose change is `change` (`None`: unchanged).
#[must_use]
pub fn place_of(change: Option<&Change>, line: usize) -> Place {
    let Some(c) = change else {
        return Place::Same(line);
    };
    if c.new.is_none() {
        return Place::Deleted;
    }
    let mut shift: isize = 0;
    for h in &c.hunks {
        if h.old.is_empty() {
            if h.old_start < line {
                shift += h.new.len().cast_signed();
            }
            continue;
        }
        let end = h.old_start + h.old.len();
        if line < h.old_start {
            break;
        }
        if line < end {
            if h.new.is_empty() {
                return Place::Removed;
            }
            let numbered = |i: usize| (h.new_start + i, h.new[i].clone());
            return if h.old.len() == h.new.len() {
                Place::Lines(vec![numbered(line - h.old_start)])
            } else {
                Place::Lines((0..h.new.len()).map(numbered).collect())
            };
        }
        shift += h.new.len().cast_signed() - h.old.len().cast_signed();
    }
    Place::Same(line.saturating_add_signed(shift))
}

/// The line before or after the new line `at` of the hunk of `change` that replaces the base
/// line `line` (a hunk of as many new lines as old ones) to which the words next to the
/// reference at `col..end` of the base text `text` moved: the up to three words before it, or
/// after it (references and numbers left out), that line `at` no longer holds and that the line
/// next to it holds (a rewrapped text); for a reference that ended its line, the next line if
/// that starts with an identifier. Empty where the words stayed or the hunk is of another kind.
#[must_use]
pub fn rewrapped(
    change: Option<&Change>,
    line: usize,
    at: usize,
    text: &str,
    col: usize,
    end: usize,
) -> Vec<(usize, String)> {
    let Some(h) = change.and_then(|c| {
        c.hunks
            .iter()
            .find(|h| !h.old.is_empty() && h.old_start <= line && line < h.old_start + h.old.len())
    }) else {
        return Vec::new();
    };
    if h.old.len() != h.new.len() || h.new.len() < 2 {
        return Vec::new();
    }
    let Some(i) = at.checked_sub(h.new_start) else {
        return Vec::new();
    };
    let (Some(head_text), Some(tail_text)) = (text.get(..col), text.get(end..)) else {
        return Vec::new();
    };
    let before = plain_words(head_text);
    let after = plain_words(tail_text);
    let tail = before[before.len().saturating_sub(3)..].join(" ");
    let head = after[..after.len().min(3)].join(" ");
    let squashed = |j: usize| format!(" {} ", plain_words(&h.new[j]).join(" "));
    let mut out = Vec::new();
    // A reference that ended its line: the next line of the hunk where that starts with an
    // identifier (after the marks of a comment and a bracket).
    if after.is_empty() && i + 1 < h.new.len() {
        let next = &h.new[i + 1];
        let start = next
            .find(|c: char| !(c.is_whitespace() || "/!#*-(\"'".contains(c)))
            .unwrap_or(next.len());
        let first = refs::scan_line(next).into_iter().next();
        if first.is_some_and(|r| {
            r.col == start
                && matches!(
                    r.kind,
                    Kind::NewRule | Kind::KernelDecision | Kind::BlockDecision
                )
        }) {
            out.push((h.new_start + i + 1, next.clone()));
            return out;
        }
    }
    for (words, j) in [(tail, i.checked_sub(1)), (head, Some(i + 1))] {
        let Some(j) = j.filter(|&j| j < h.new.len()) else {
            continue;
        };
        let words = format!(" {words} ");
        if words.len() > 2 && !squashed(i).contains(&words) && squashed(j).contains(&words) {
            out.push((h.new_start + j, h.new[j].clone()));
        }
    }
    out
}

/// What the place of an old reference must hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expect {
    /// One of these identifiers.
    Ids(BTreeSet<String>),
    /// No identifier; the reference may go.
    Removable,
    /// The reference names no unit, or a unit without a row.
    NoRow,
}

/// The rules of today's `docs/rules.md`: each `R###` with its text, each section with its
/// rules; and the decisions of today's kernel and block files: each `K-…` or `B-…` with the
/// text of its item, by file.
#[derive(Debug, Default)]
pub struct Rules {
    rows: Vec<(String, String)>,
    sections: Vec<(String, BTreeSet<String>)>,
    decisions: BTreeMap<String, Vec<(String, String)>>,
    headings: BTreeSet<(String, String)>,
}

fn squash(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn rule_id(s: &str) -> Option<&str> {
    let id = s.get(..4)?;
    (id.starts_with('R') && id[1..].bytes().all(|b| b.is_ascii_digit())).then_some(id)
}

impl Rules {
    /// The rules of the text of `docs/rules.md`.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let mut r = Rules::default();
        for l in text.lines() {
            if let Some(h) = l.strip_prefix("## ") {
                r.sections.push((h.trim().to_string(), BTreeSet::new()));
            } else if let Some(id) = l.strip_prefix("| ").and_then(rule_id) {
                r.rows.push((id.to_string(), squash(l)));
                if let Some((_, ids)) = r.sections.last_mut() {
                    ids.insert(id.to_string());
                }
            }
        }
        r
    }

    /// Adds the decisions of the kernel or block file `path` with the text `text`: each item
    /// that starts with its `K-…` or `B-…` (`- **K-fir-10 …`, or the row `| K-fft-8 | …`), and the
    /// headings of the file.
    pub fn add_decisions(&mut self, path: &str, text: &str) {
        for l in text.lines() {
            if let Some(h) = l.strip_prefix('#') {
                let h = h.trim_start_matches('#').trim();
                self.headings.insert((path.to_string(), h.to_string()));
            }
        }
        let items = text
            .lines()
            .filter_map(|l| {
                let rest = l.strip_prefix("- **").or_else(|| l.strip_prefix("| "))?;
                let id = rest.split(' ').next()?;
                kb_id(id).then(|| (id.to_string(), squash(l)))
            })
            .collect();
        self.decisions.insert(path.to_string(), items);
    }

    /// The decisions of the kernel or block file `path` whose item holds `key`; none for a
    /// heading of the file (a section such as "Forms tried", which names no decision).
    #[must_use]
    pub fn decided(&self, path: &str, key: &str) -> BTreeSet<String> {
        let key = squash(key);
        if key.is_empty() || self.headings.contains(&(path.to_string(), key.clone())) {
            return BTreeSet::new();
        }
        self.decisions
            .get(path)
            .into_iter()
            .flatten()
            .filter(|(_, t)| t.contains(&key))
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Whether `id` is a rule.
    #[must_use]
    pub fn has(&self, id: &str) -> bool {
        self.rows.iter().any(|(r, _)| r == id)
    }

    /// The rules the key of a `rule` row names: the rule it starts with (`R### | …`), the
    /// rules whose row holds it, or the rules of the section it names.
    #[must_use]
    pub fn named(&self, key: &str) -> BTreeSet<String> {
        let key = squash(key);
        if key.is_empty() {
            return BTreeSet::new();
        }
        if let Some(id) = rule_id(&key).filter(|_| key[4..].starts_with(" |")) {
            return BTreeSet::from([id.to_string()]);
        }
        let held: BTreeSet<String> = self
            .rows
            .iter()
            .filter(|(_, t)| t.contains(&key))
            .map(|(id, _)| id.clone())
            .collect();
        if !held.is_empty() {
            return held;
        }
        self.sections
            .iter()
            .filter(|(title, _)| {
                title == &key
                    || title
                        .split_once(". ")
                        .is_some_and(|(n, t)| n.bytes().all(|b| b.is_ascii_digit()) && t == key)
            })
            .flat_map(|(_, ids)| ids.iter().cloned())
            .collect()
    }
}

/// Whether `key` is a kernel or block decision `K-<name>-<n>`, `B-<name>-<n>`.
fn kb_id(key: &str) -> bool {
    refs::scan_line(key).first().is_some_and(|r| {
        matches!(r.kind, Kind::KernelDecision | Kind::BlockDecision) && r.text == key
    })
}

/// The identifiers of the [`ALSO`] rows of one place, with the rows.
type Also<'a> = (BTreeSet<String>, Vec<&'a Row>);

/// The ledger seen from the references: the rows by unit, the units by label, the rows of
/// the class [`PLACE`] by place and reference.
pub struct Ledger<'a> {
    by_unit: BTreeMap<&'a str, Vec<&'a Row>>,
    by_label: BTreeMap<&'a str, Vec<&'a Unit>>,
    places: BTreeMap<(String, usize, String), &'a Row>,
    also: BTreeMap<(String, usize), Also<'a>>,
    items: BTreeMap<String, String>,
    rules: &'a Rules,
}

/// The open items that are no unit of their own (the items of a milestone file), each with the
/// section unit of the line that starts with it (a table cell, a bullet or a heading).
fn item_sections(sources: &[(String, String)], units: &[Unit]) -> BTreeMap<String, String> {
    let labels: BTreeSet<&str> = units
        .iter()
        .filter(|u| u.kind == "item")
        .map(|u| u.label.as_str())
        .collect();
    let mut out = BTreeMap::new();
    for (path, text) in sources.iter().filter(|(p, _)| harvest::is_source(p)) {
        let sections: Vec<(usize, &str)> = units
            .iter()
            .filter(|u| u.kind == "section" && u.path() == path)
            .filter_map(|u| {
                let line = u.id.rsplit_once(':')?.1.parse().ok()?;
                Some((line, u.id.as_str()))
            })
            .collect();
        for (i, l) in text.lines().enumerate() {
            for r in refs::scan_line(l) {
                let head = &l[..r.col];
                if r.kind != Kind::OpenItem
                    || labels.contains(r.text.as_str())
                    || !head
                        .chars()
                        .all(|c| " |-*>#.`".contains(c) || c.is_ascii_digit())
                {
                    continue;
                }
                if let Some((_, id)) = sections.iter().rev().find(|(line, _)| *line <= i + 1) {
                    out.entry(r.text).or_insert_with(|| (*id).to_string());
                }
            }
        }
    }
    out
}

impl<'a> Ledger<'a> {
    /// The ledger of `units` and `rows` of the harvested files among `sources` (of the base),
    /// with today's `rules`.
    #[must_use]
    pub fn new(
        sources: &[(String, String)],
        units: &'a [Unit],
        rows: &'a [Row],
        rules: &'a Rules,
    ) -> Self {
        let mut by_unit: BTreeMap<&str, Vec<&Row>> = BTreeMap::new();
        let mut places = BTreeMap::new();
        let mut also: BTreeMap<(String, usize), Also<'_>> = BTreeMap::new();
        for r in rows {
            if r.class == ALSO {
                let (p, l) = r.unit.rsplit_once(':').unwrap_or((r.unit.as_str(), ""));
                let e = also
                    .entry((p.to_string(), l.parse().unwrap_or(0)))
                    .or_default();
                e.0.extend(
                    r.target
                        .split([' ', ','])
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                );
                e.1.push(r);
            } else if r.class == PLACE {
                // `path:line`, or `path` for every line of the file at the base (line 0).
                let (p, l) = match r.unit.rsplit_once(':') {
                    Some((p, l)) if l.bytes().all(|b| b.is_ascii_digit()) && !l.is_empty() => {
                        (p, l.parse().unwrap_or(0))
                    }
                    _ => (r.unit.as_str(), 0),
                };
                places.insert((p.to_string(), l, r.key.clone()), r);
            } else {
                by_unit.entry(r.unit.as_str()).or_default().push(r);
            }
        }
        let mut by_label: BTreeMap<&str, Vec<&Unit>> = BTreeMap::new();
        for u in units {
            if matches!(u.kind, "decision" | "item" | "rule" | "ground-rule") && !u.label.is_empty()
            {
                by_label.entry(u.label.as_str()).or_default().push(u);
            }
        }
        Ledger {
            by_unit,
            by_label,
            places,
            also,
            items: item_sections(sources, units),
            rules,
        }
    }

    /// The identifiers a row names (see the module).
    fn row_ids(&self, r: &Row, seen: &mut BTreeSet<String>) -> BTreeSet<String> {
        match r.class.as_str() {
            "rule" => self.rules.named(&r.key),
            "kernel" | "block" if kb_id(&r.key) => BTreeSet::from([r.key.clone()]),
            "kernel" | "block" => self.rules.decided(&r.target, &r.key),
            "superseded" => {
                if let Some(next) = self.by_unit.get(r.target.as_str()) {
                    if !seen.insert(r.target.clone()) {
                        return BTreeSet::new();
                    }
                    next.iter().flat_map(|n| self.row_ids(n, seen)).collect()
                } else {
                    let file = r
                        .target
                        .rsplit_once(':')
                        .map_or(r.target.as_str(), |(p, _)| p);
                    if file == crate::docs_check::RULES {
                        self.rules.named(&r.key)
                    } else if kb_id(&r.key) {
                        BTreeSet::from([r.key.clone()])
                    } else {
                        self.rules.decided(file, &r.key)
                    }
                }
            }
            _ => BTreeSet::new(),
        }
    }

    /// The units an old reference names.
    fn units_of(&self, kind: Kind, text: &str) -> Vec<&'a Unit> {
        match kind {
            Kind::Decision | Kind::OpenItem => self.by_label.get(text).cloned().unwrap_or_default(),
            Kind::OldRule => self
                .by_label
                .iter()
                .filter(|(l, _)| **l == text || l.starts_with(&format!("{text}.")))
                .flat_map(|(_, v)| v.iter().copied())
                .collect(),
            Kind::RuleNumber => {
                let n = text.split(' ').nth(1).unwrap_or("");
                self.by_label
                    .get(format!("rule {n}").as_str())
                    .cloned()
                    .unwrap_or_default()
            }
            _ => Vec::new(),
        }
    }

    /// What the place of the old reference `text` of `kind` at `path:line` of the base must
    /// hold.
    #[must_use]
    pub fn expect(&self, path: &str, line: usize, kind: Kind, text: &str) -> Expect {
        let place = self
            .places
            .get(&(path.to_string(), line, text.to_string()))
            .or_else(|| self.places.get(&(path.to_string(), 0, text.to_string())));
        if let Some(r) = place {
            return if r.target == "-" {
                Expect::Removable
            } else {
                Expect::Ids(
                    r.target
                        .split([' ', ','])
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect(),
                )
            };
        }
        // A name in lower case (of a function or a file) may go; `rule <n>` is a reference to
        // the rule its row names.
        if line == 0
            || matches!(kind, Kind::Milestone | Kind::Round)
            || kind != Kind::RuleNumber && text.starts_with(|c: char| c.is_ascii_lowercase())
        {
            return Expect::Removable;
        }
        let units = self.units_of(kind, text);
        let mut rows: Vec<&Row> = units
            .iter()
            .filter_map(|u| self.by_unit.get(u.id.as_str()))
            .flatten()
            .copied()
            .collect();
        if units.is_empty()
            && kind == Kind::OpenItem
            && let Some(section) = self.items.get(text)
        {
            rows.extend(self.by_unit.get(section.as_str()).into_iter().flatten());
        }
        if rows.is_empty() {
            return Expect::NoRow;
        }
        let mut seen = BTreeSet::new();
        let ids: BTreeSet<String> = rows
            .iter()
            .flat_map(|r| self.row_ids(r, &mut seen))
            .collect();
        if ids.is_empty() {
            Expect::Removable
        } else {
            Expect::Ids(ids)
        }
    }
}

/// One violation of `refs --verify`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    /// `forgotten`, `wrong-id`, `wrongly-removed`, `extra-id`, `no-row`, `old-today` or `stale-place`.
    pub kind: &'static str,
    /// The place at the base, `path:line` (for `old-today` the place today).
    pub base: String,
    /// The place today, `path:line`, or `-`.
    pub today: String,
    /// The old reference.
    pub old: String,
    /// What the place must hold: identifiers, `removable`, or `-`.
    pub expected: String,
    /// The identifiers the place cites, or `-`.
    pub found: String,
}

impl Violation {
    /// The area of the file: Rust, JSON, Python, docs, CI or other.
    #[must_use]
    pub fn area(&self) -> &'static str {
        let path = self
            .base
            .rsplit_once(':')
            .map_or(self.base.as_str(), |(p, _)| p);
        area(path)
    }
}

/// The area of a file for the report.
#[must_use]
pub fn area(path: &str) -> &'static str {
    let ext = path.rsplit_once('.').map_or("", |(_, e)| e);
    if path.starts_with(".github/") {
        "CI"
    } else {
        match ext {
            "rs" => "Rust",
            "json" => "JSON",
            "py" => "Python",
            "md" => "docs",
            _ => "other",
        }
    }
}

/// The result of `refs --verify`.
#[derive(Debug, Default)]
pub struct Report {
    /// The violations.
    pub violations: Vec<Violation>,
    /// The old references of the base checked at their places.
    pub checked: usize,
    /// The old references of the base whose files are deleted since: path and count.
    pub deleted: BTreeMap<String, usize>,
}

/// Whether step 13 deletes `path` (or it is gone already): the decision files,
/// `performance.md`, `backends.md` and `docs/milestones/`.
#[must_use]
pub fn goes_in_step13(path: &str) -> bool {
    path.starts_with("docs/decisions-")
        || path == "docs/performance.md"
        || path == "docs/backends.md"
        || path.starts_with("docs/milestones/")
}

/// The identifiers a range `first to last` of one kind cites (`R081 to R090`,
/// `K-fir-2 to K-fir-5`): every number from the first to the last, both included.
fn range(first: &str, last: &str) -> Vec<String> {
    let split = |id: &str| {
        let digits = id.len() - id.bytes().rev().take_while(u8::is_ascii_digit).count();
        let (head, n) = id.split_at(digits);
        Some((head.to_string(), n.len(), n.parse::<usize>().ok()?))
    };
    let (Some((h1, w1, a)), Some((h2, _, b))) = (split(first), split(last)) else {
        return Vec::new();
    };
    if h1 != h2 || a >= b {
        return Vec::new();
    }
    let width = if h1 == "R" { w1 } else { 0 };
    (a..=b).map(|n| format!("{h1}{n:0width$}")).collect()
}

/// The identifiers (`R###`, `K-…`, `B-…`, those of a range included) and the old references of
/// `lines`.
fn cited(lines: &[(usize, String)]) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut ids = BTreeSet::new();
    let mut old = BTreeSet::new();
    for (_, l) in lines {
        let found = refs::scan_line(l);
        for (i, r) in found.iter().enumerate() {
            if matches!(
                r.kind,
                Kind::NewRule | Kind::KernelDecision | Kind::BlockDecision
            ) {
                ids.insert(r.text.clone());
                if let Some(next) = found.get(i + 1)
                    && next.kind == r.kind
                    && l.get(r.col + r.text.len()..next.col) == Some(" to ")
                {
                    ids.extend(range(&r.text, &next.text));
                }
            } else if r.kind.is_old() {
                old.insert(r.text.clone());
            }
        }
    }
    (ids, old)
}

fn joined(s: &BTreeSet<String>) -> String {
    if s.is_empty() {
        "-".into()
    } else {
        s.iter().cloned().collect::<Vec<_>>().join(" ")
    }
}

/// The words of a line without its references and numbers, to find a moved line: empty for a
/// line of fewer than [`MOVED_MIN`] characters of words.
fn words(line: &str) -> String {
    let out = plain_words(line).join(" ");
    if out.len() < MOVED_MIN {
        String::new()
    } else {
        out
    }
}

/// The words of `text` without its references and numbers.
fn plain_words(text: &str) -> Vec<&str> {
    let id = |w: &str| {
        let first = w.chars().next().unwrap_or(' ');
        let rest = &w[first.len_utf8()..];
        w.bytes().all(|b| b.is_ascii_digit())
            || "DRMOI".contains(first) && rest.starts_with(|c: char| c.is_ascii_digit())
            || first == 'I' && rest.contains('-') && rest.ends_with(|c: char| c.is_ascii_digit())
            || (w.starts_with("K-") || w.starts_with("B-"))
                && w.ends_with(|c: char| c.is_ascii_digit())
    };
    text.split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '_' || c == '.'))
        .map(|w| w.trim_matches(['.', '-']))
        .filter(|w| !w.is_empty() && !id(w))
        .collect()
}

/// The fewest characters of words a line needs to be found where it moved.
const MOVED_MIN: usize = 24;

/// The line of `today` (path, line, text) with the words of `line`, if exactly one has them;
/// `index` maps the words of every line of today to its place (built on first use).
fn moved_to<'t>(
    index: &mut Option<BTreeMap<String, (usize, usize)>>,
    today: &'t [(String, String)],
    line: &str,
) -> Option<(&'t str, usize, String)> {
    let key = words(line);
    if key.is_empty() {
        return None;
    }
    let index = index.get_or_insert_with(|| {
        let mut m: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut twice = BTreeSet::new();
        for (fi, (p, t)) in today.iter().enumerate() {
            if refs::exempt_path(p) || goes_in_step13(p) {
                continue;
            }
            for (li, l) in t.lines().enumerate() {
                let w = words(l);
                if !w.is_empty() && m.insert(w.clone(), (fi, li + 1)).is_some() {
                    twice.insert(w);
                }
            }
        }
        for w in twice {
            m.remove(&w);
        }
        m
    });
    let &(fi, li) = index.get(&key)?;
    let (p, t) = &today[fi];
    Some((
        p.as_str(),
        li,
        t.lines().nth(li - 1).unwrap_or("").to_string(),
    ))
}

/// Verifies the old references of the `base` files (path and text, all tracked files of the
/// base revision) at their places in `today` (all tracked files of the working tree), with the
/// `changes` from the base to today and the `ledger`.
#[must_use]
pub fn verify(
    base: &[(String, String)],
    today: &[(String, String)],
    changes: &[Change],
    ledger: &Ledger<'_>,
) -> Report {
    let today_text: BTreeMap<&str, &str> = today
        .iter()
        .map(|(p, t)| (p.as_str(), t.as_str()))
        .collect();
    let by_old: BTreeMap<&str, &Change> = changes
        .iter()
        .filter(|c| !c.old.is_empty())
        .map(|c| (c.old.as_str(), c))
        .collect();
    let base_files: Vec<(String, String)> = base
        .iter()
        .filter(|(p, _)| {
            !(harvest::is_source(p) && (goes_in_step13(p) || !today_text.contains_key(p.as_str())))
        })
        .cloned()
        .collect();
    let base_text: BTreeMap<&str, &str> =
        base.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
    let mut index: Option<BTreeMap<String, (usize, usize)>> = None;
    let mut report = Report::default();
    let mut accounted: BTreeSet<(String, usize, String)> = BTreeSet::new();
    let mut matched_places: BTreeSet<(String, usize, String)> = BTreeSet::new();
    // The identifiers the rows of the old references allow on each line of their places today,
    // and the lines of the places that hold one of them (path, line, text, base place, old).
    let mut allowed: BTreeMap<(String, usize), BTreeSet<String>> = BTreeMap::new();
    let mut named_at: Vec<(String, usize, String, String, String)> = Vec::new();
    let mut used_also: BTreeSet<(String, usize)> = BTreeSet::new();
    // The released sections of `CHANGELOG.md` are records, exempt.
    let exempt_today = |p: &str, line: usize| {
        p == "CHANGELOG.md"
            && line > 0
            && today_text
                .get(p)
                .is_some_and(|t| line >= refs::changelog_released_from(t))
    };
    for f in refs::scan_files(&base_files) {
        if !f.reference.kind.is_old() {
            continue;
        }
        let text = f.reference.text.clone();
        let key = (f.path.clone(), f.line, text.clone());
        let whole = (f.path.clone(), 0, text.clone());
        if ledger.places.contains_key(&key) {
            matched_places.insert(key);
        } else if ledger.places.contains_key(&whole) {
            matched_places.insert(whole);
        }
        let change = by_old.get(f.path.as_str()).copied();
        let new_path = change.map_or(Some(f.path.as_str()), |c| c.new.as_deref());
        let place = if f.line == 0 {
            // The file name: renamed or not.
            match new_path {
                None => Place::Deleted,
                Some(p) => Place::Lines(vec![(0, p.rsplit('/').next().unwrap_or(p).to_string())]),
            }
        } else {
            place_of(change, f.line)
        };
        let expect = ledger.expect(&f.path, f.line, f.reference.kind, &text);
        // A line whose file is deleted, or which a hunk only removes where the row names an
        // identifier, may have moved: to the line of today with the same words.
        let moved = match (&place, &expect) {
            (Place::Deleted, _) | (Place::Removed, Expect::Ids(_)) if f.line > 0 => base_text
                .get(f.path.as_str())
                .and_then(|t| t.lines().nth(f.line - 1))
                .and_then(|l| moved_to(&mut index, today, l)),
            _ => None,
        };
        let (new_path, lines): (&str, Vec<(usize, String)>) = match (moved, new_path) {
            (Some((p, l, text)), _) => (p, vec![(l, text)]),
            (None, None) => {
                *report.deleted.entry(f.path.clone()).or_default() += 1;
                continue;
            }
            (None, Some(new_path)) => {
                let lines = match &place {
                    Place::Same(l) => vec![(
                        *l,
                        today_text
                            .get(new_path)
                            .and_then(|t| t.lines().nth(l.saturating_sub(1)))
                            .unwrap_or("")
                            .to_string(),
                    )],
                    Place::Lines(v) => {
                        let mut v = v.clone();
                        if let ([(at, _)], Some(t)) = (
                            v.as_slice(),
                            base_text
                                .get(f.path.as_str())
                                .and_then(|t| t.lines().nth(f.line.checked_sub(1)?)),
                        ) {
                            let end = f.reference.col + f.reference.text.len();
                            v.extend(rewrapped(change, f.line, *at, t, f.reference.col, end));
                        }
                        v
                    }
                    Place::Removed | Place::Deleted => Vec::new(),
                };
                (new_path, lines)
            }
        };
        report.checked += 1;
        if refs::exempt_path(new_path)
            || goes_in_step13(new_path)
            || !lines.is_empty() && lines.iter().all(|(l, _)| exempt_today(new_path, *l))
        {
            continue;
        }
        let today_at = match lines.as_slice() {
            [] => "-".to_string(),
            [(l, _), ..] => format!("{new_path}:{l}"),
        };
        let (ids, old) = cited(&lines);
        let mut push = |kind: &'static str, expected: String, found: String| {
            report.violations.push(Violation {
                kind,
                base: format!("{}:{}", f.path, f.line),
                today: today_at.clone(),
                old: text.clone(),
                expected,
                found,
            });
        };
        let expected = match &expect {
            Expect::Ids(e) => joined(e),
            Expect::Removable => "removable".into(),
            Expect::NoRow => "-".into(),
        };
        if old.contains(&text) {
            for (l, _) in &lines {
                accounted.insert((new_path.to_string(), *l, text.clone()));
            }
            push("forgotten", expected, joined(&ids));
            continue;
        }
        match &expect {
            Expect::Removable => {}
            Expect::NoRow => push("no-row", expected, joined(&ids)),
            Expect::Ids(e) => {
                if ids.is_disjoint(e) {
                    let kind = if ids.is_empty() {
                        "wrongly-removed"
                    } else {
                        "wrong-id"
                    };
                    push(kind, expected, joined(&ids));
                } else {
                    // The lines of the place that hold one of its identifiers.
                    for (l, t) in lines
                        .iter()
                        .filter(|(l, t)| !cited(&[(*l, t.clone())]).0.is_disjoint(e))
                    {
                        let ok = allowed.entry((new_path.to_string(), *l)).or_default();
                        ok.extend(e.iter().cloned());
                        if let Some((more, _)) = ledger.also.get(&(f.path.clone(), f.line)) {
                            ok.extend(more.iter().cloned());
                            used_also.insert((f.path.clone(), f.line));
                        }
                        named_at.push((
                            new_path.to_string(),
                            *l,
                            t.clone(),
                            format!("{}:{}", f.path, f.line),
                            text.clone(),
                        ));
                    }
                }
            }
        }
    }
    // Exactly: a line of a place that holds the identifier of its row cites no other
    // identifier (a range by its ends) that none of the old references placed there names.
    let mut extra_seen: BTreeSet<(String, usize)> = BTreeSet::new();
    for (path, l, t, base_at, old) in named_at {
        // The identifiers the line names itself (a range by its ends), not the one a table row
        // defines.
        let ids: BTreeSet<String> = refs::scan_line(&t)
            .into_iter()
            .filter(|r| {
                matches!(
                    r.kind,
                    Kind::NewRule | Kind::KernelDecision | Kind::BlockDecision
                ) && t.get(..r.col).is_none_or(|h| h.trim() != "|")
            })
            .map(|r| r.text)
            .collect();
        let ok = allowed.get(&(path.clone(), l)).cloned().unwrap_or_default();
        let extra: BTreeSet<String> = ids.difference(&ok).cloned().collect();
        if !extra.is_empty() && extra_seen.insert((path.clone(), l)) {
            report.violations.push(Violation {
                kind: "extra-id",
                base: base_at,
                today: format!("{path}:{l}"),
                old,
                expected: joined(&ok),
                found: joined(&extra),
            });
        }
    }
    let unused_also = ledger
        .also
        .iter()
        .filter(|(k, _)| !used_also.contains(*k))
        .flat_map(|(_, (_, rows))| rows.iter());
    for r in unused_also {
        report.violations.push(Violation {
            kind: "stale-place",
            base: r.unit.clone(),
            today: format!("{}:{}", harvest::LEDGER, r.line),
            old: r.key.clone(),
            expected: r.target.clone(),
            found: "-".into(),
        });
    }
    for (key, r) in &ledger.places {
        if !matched_places.contains(key) {
            report.violations.push(Violation {
                kind: "stale-place",
                base: r.unit.clone(),
                today: format!("{}:{}", harvest::LEDGER, r.line),
                old: r.key.clone(),
                expected: r.target.clone(),
                found: "-".into(),
            });
        }
    }
    let today_files: Vec<(String, String)> = today
        .iter()
        .filter(|(p, _)| !goes_in_step13(p))
        .cloned()
        .collect();
    for f in refs::scan_files(&today_files) {
        if f.reference.kind.is_old()
            && !accounted.contains(&(f.path.clone(), f.line, f.reference.text.clone()))
        {
            report.violations.push(Violation {
                kind: "old-today",
                base: format!("{}:{}", f.path, f.line),
                today: format!("{}:{}", f.path, f.line),
                old: f.reference.text,
                expected: "-".into(),
                found: "-".into(),
            });
        }
    }
    report
}

/// The text of the report: one line per violation, then the counts by kind and area.
#[must_use]
pub fn render(report: &Report) -> String {
    let mut s = String::new();
    for v in &report.violations {
        let _ = writeln!(
            s,
            "{}\t{}\t{}\t{}\t{}\texpected {}\tfound {}",
            v.kind,
            v.area(),
            v.base,
            v.today,
            v.old,
            v.expected,
            v.found
        );
    }
    for (path, n) in &report.deleted {
        let _ = writeln!(s, "deleted\t{}\t{path}\t{n} old reference(s)", area(path));
    }
    let mut table: BTreeMap<&str, BTreeMap<&str, usize>> = BTreeMap::new();
    for v in &report.violations {
        *table
            .entry(v.kind)
            .or_default()
            .entry(v.area())
            .or_default() += 1;
    }
    let _ = writeln!(
        s,
        "refs --verify: {} old reference(s) of the base checked at their places; {} in {} file(s) \
         deleted since the base",
        report.checked,
        report.deleted.values().sum::<usize>(),
        report.deleted.len()
    );
    for (kind, areas) in &table {
        let cells: Vec<String> = areas.iter().map(|(a, n)| format!("{a} {n}")).collect();
        let _ = writeln!(s, "refs --verify: {kind}: {}", cells.join(", "));
    }
    let _ = writeln!(s, "refs --verify: {} violation(s)", report.violations.len());
    s
}

/// The texts of `paths` at the revision `rev`, read by one `git cat-file --batch`; files that
/// are not UTF-8 are binary and left out.
///
/// # Errors
/// If Git fails.
pub fn texts_at(root: &Path, rev: &str, paths: &[String]) -> anyhow::Result<Vec<(String, String)>> {
    let mut child = Command::new("git")
        .args(["cat-file", "--batch"])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .context("cannot run git cat-file")?;
    let mut input = String::new();
    for p in paths {
        let _ = writeln!(input, "{rev}:{p}");
    }
    let mut stdin = child.stdin.take().context("git cat-file: no stdin")?;
    let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()));
    let mut out = Vec::new();
    child
        .stdout
        .take()
        .context("git cat-file: no stdout")?
        .read_to_end(&mut out)?;
    let _ = writer.join();
    if !child.wait()?.success() {
        bail!("git cat-file failed");
    }
    let mut files = Vec::new();
    let mut at = 0usize;
    for p in paths {
        let Some(nl) = out[at..].iter().position(|&b| b == b'\n') else {
            bail!("git cat-file: short output at {p}");
        };
        let header = String::from_utf8_lossy(&out[at..at + nl]).into_owned();
        at += nl + 1;
        let size: usize = match header.rsplit(' ').next().and_then(|n| n.parse().ok()) {
            Some(n) if header.contains(" blob ") => n,
            _ => continue,
        };
        let blob = &out[at..at + size];
        at += size + 1;
        if let Ok(text) = std::str::from_utf8(blob) {
            files.push((p.clone(), text.to_string()));
        }
    }
    Ok(files)
}

/// `cargo xtask harvest refs --verify`: the report and whether it found no violation.
///
/// # Errors
/// If Git, the ledger or a file fails.
pub fn run(root: &Path) -> anyhow::Result<(String, bool)> {
    let ledger_text = std::fs::read_to_string(root.join(harvest::LEDGER))
        .with_context(|| format!("cannot read {}", harvest::LEDGER))?;
    let (base, rows) = harvest::parse_ledger(&ledger_text);
    let Some(base) = base else {
        bail!("{} names no `# base: REV`", harvest::LEDGER);
    };
    let list = String::from_utf8_lossy(
        &Command::new("git")
            .args(["ls-tree", "-r", "--name-only", &base])
            .current_dir(root)
            .output()
            .context("cannot run git ls-tree")?
            .stdout,
    )
    .into_owned();
    let paths: Vec<String> = list.lines().map(str::to_string).collect();
    let base_files = texts_at(root, &base, &paths)?;
    let units = harvest::units(
        &base_files
            .iter()
            .filter(|(p, _)| harvest::is_source(p))
            .cloned()
            .collect::<Vec<_>>(),
    );
    let tracked = refs::tracked_files(root)?;
    let today = refs::read_texts(root, &tracked);
    let diff = Command::new("git")
        .args([
            "-c",
            "core.quotePath=false",
            "diff",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "-M",
            "-U0",
            "--diff-algorithm=histogram",
            &base,
            "--",
        ])
        .current_dir(root)
        .output()
        .context("cannot run git diff")?;
    if !diff.status.success() {
        bail!("git diff {base} failed");
    }
    let changes = pair_renames(
        parse_diff(&String::from_utf8_lossy(&diff.stdout)),
        RENAMED,
        &base_files,
        &today,
    )?;
    let rules_text = today
        .iter()
        .find(|(p, _)| p == crate::docs_check::RULES)
        .map_or("", |(_, t)| t.as_str());
    let mut rules = Rules::parse(rules_text);
    for (p, t) in &today {
        if p.starts_with("docs/kernels/") || p.starts_with("docs/blocks/") {
            rules.add_decisions(p, t);
        }
    }
    let ledger = Ledger::new(&base_files, &units, &rows, &rules);
    let report = verify(&base_files, &today, &changes, &ledger);
    Ok((render(&report), report.violations.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text of a byte string: test data written as byte strings is no reference.
    fn s(b: &'static [u8]) -> &'static str {
        std::str::from_utf8(b).unwrap_or_default()
    }

    /// The change of a file from `old` to `new` by the longest common subsequence.
    fn change(path: &str, old: &str, new: &str) -> Change {
        change_of(path, path, old, new)
    }

    const RULES_MD: &[u8] = b"# The rules\n\n## 1. The measure\n\n| # | Rule |\n| --- | --- |\n| R001 | Speed is cycles per sample. |\n| R002 | Both core models. |\n\n## 2. The opponents\n\n| R006 | **Like with like.** The opponent is built for the same level. |\n| R008 | **Never a status against our own code.** |\n";

    /// The base: a decision file with three decisions (to a rule, to a kernel decision, to
    /// history), an open item and the code that cites them.
    fn scenario() -> (Vec<(String, String)>, Vec<Unit>, Vec<Row>) {
        let decisions = s(
            b"# Decisions\n\n| Date | Where | Decision |\n| --- | --- | --- |\n| 2026-10-28 | x | D32 (maintainer): like with like. |\n| 2026-10-29 | x | D40: the FFT twiddles. |\n| 2026-10-30 | x | D41: a note. |\n",
        );
        let base = vec![("docs/decisions-log.md".to_string(), decisions.to_string())];
        let units = harvest::units(&base);
        let row = |unit: &str, class: &str, target: &str, key: &str| Row {
            line: 1,
            unit: unit.into(),
            class: class.into(),
            target: target.into(),
            key: key.into(),
            note: "n".into(),
        };
        let rows = vec![
            row(
                "docs/decisions-log.md:5",
                "rule",
                "docs/rules.md",
                "R006 | **Like with like.**",
            ),
            row(
                "docs/decisions-log.md:6",
                "kernel",
                "docs/kernels/fft.md",
                "K-fft-1",
            ),
            row("docs/decisions-log.md:7", "history", "", ""),
        ];
        (base, units, rows)
    }

    fn run_case(
        code_base: &str,
        code_today: &str,
        extra_rows: &[Row],
    ) -> Vec<(&'static str, String, String)> {
        let (mut base, units, mut rows) = scenario();
        rows.extend_from_slice(extra_rows);
        base.push(("src/lib.rs".into(), code_base.into()));
        let today = vec![
            ("src/lib.rs".to_string(), code_today.to_string()),
            ("docs/rules.md".to_string(), s(RULES_MD).to_string()),
        ];
        let changes = vec![change("src/lib.rs", code_base, code_today)];
        let rules = Rules::parse(s(RULES_MD));
        let ledger = Ledger::new(&base, &units, &rows, &rules);
        verify(&base, &today, &changes, &ledger)
            .violations
            .into_iter()
            .map(|v| (v.kind, v.base, v.old))
            .collect()
    }

    const CODE_BASE: &[u8] = b"fn a() {}\n// like with like (D32)\nfn b() {}\n// twiddles (D40)\n// dropped (D41)\nfn c() {}\n";

    #[test]
    fn references_replaced_by_their_ids_or_removed_pass() {
        let today = s(
            b"fn a() {}\n// like with like (R006)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        assert_eq!(run_case(s(CODE_BASE), today, &[]), vec![]);
    }

    #[test]
    fn a_wrong_id_fails() {
        let today = s(
            b"fn a() {}\n// like with like (R008)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        assert_eq!(
            run_case(s(CODE_BASE), today, &[]),
            vec![("wrong-id", "src/lib.rs:2".into(), s(b"D32").into())]
        );
    }

    #[test]
    fn an_id_besides_the_one_of_the_row_fails() {
        // Exactly the identifier of the row: one more on its line is wrong.
        let today = s(
            b"fn a() {}\n// like with like (R006, R008)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        assert_eq!(
            run_case(s(CODE_BASE), today, &[]),
            vec![("extra-id", "src/lib.rs:2".into(), s(b"D32").into())]
        );
        // In a rewritten hunk of another length too: the line of the place that holds the
        // identifier of the row holds no other; a new line of the hunk may cite its own.
        let today = s(
            b"fn a() {}\n// a new fact (R008)\n// like with like (R006, R002)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        assert_eq!(
            run_case(s(CODE_BASE), today, &[]),
            vec![("extra-id", "src/lib.rs:2".into(), s(b"D32").into())]
        );
        let today = s(
            b"fn a() {}\n// a new fact (R008)\n// like with like (R006)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        assert_eq!(run_case(s(CODE_BASE), today, &[]), Vec::new());
        // An `also` row names the identifiers of the other facts of the line.
        let also = |unit: &str| Row {
            line: 9,
            unit: unit.into(),
            class: ALSO.into(),
            target: "R002".into(),
            key: s(b"D32").into(),
            note: "the line states both core models too".into(),
        };
        let both = s(
            b"fn a() {}\n// like with like (R006, R002)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        assert_eq!(
            run_case(s(CODE_BASE), both, &[also("src/lib.rs:2")]),
            Vec::new()
        );
        // Not another one, and not where the identifier of the row is gone.
        let three = s(
            b"fn a() {}\n// like with like (R006, R002, R008)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        assert_eq!(
            run_case(s(CODE_BASE), three, &[also("src/lib.rs:2")]),
            vec![("extra-id", "src/lib.rs:2".into(), s(b"D32").into())]
        );
        let only = s(
            b"fn a() {}\n// like with like (R002)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        assert_eq!(
            run_case(s(CODE_BASE), only, &[also("src/lib.rs:2")]),
            vec![
                ("wrong-id", "src/lib.rs:2".into(), s(b"D32").into()),
                ("stale-place", "src/lib.rs:2".into(), s(b"D32").into()),
            ]
        );
    }

    #[test]
    fn a_forgotten_reference_fails() {
        let today = s(
            b"fn a() {}\n// like with like (D32)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        let v = run_case(s(CODE_BASE), today, &[]);
        assert_eq!(
            v,
            vec![("forgotten", "src/lib.rs:2".into(), s(b"D32").into())]
        );
        // In a rewritten line too.
        let today = s(b"fn a() {}\n// like with like, see D32 and R006\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n");
        assert_eq!(
            run_case(s(CODE_BASE), today, &[]),
            vec![("forgotten", "src/lib.rs:2".into(), s(b"D32").into())]
        );
    }

    #[test]
    fn a_wrongly_removed_reference_fails() {
        // The kernel decision is removed from its line.
        let today = s(b"fn a() {}\n// like with like (R006)\nfn b() {}\n// twiddles\nfn c() {}\n");
        assert_eq!(
            run_case(s(CODE_BASE), today, &[]),
            vec![("wrongly-removed", "src/lib.rs:4".into(), s(b"D40").into())]
        );
        // The line is removed altogether.
        let today = s(b"fn a() {}\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n");
        assert_eq!(
            run_case(s(CODE_BASE), today, &[]),
            vec![("wrongly-removed", "src/lib.rs:2".into(), s(b"D32").into())]
        );
    }

    #[test]
    fn a_place_row_names_the_id_of_its_place() {
        let place = |target: &str| Row {
            line: 9,
            unit: "src/lib.rs:2".into(),
            class: PLACE.into(),
            target: target.into(),
            key: s(b"D32").into(),
            note: "the fact at this place is the rule of our own code".into(),
        };
        let today = s(
            b"fn a() {}\n// like with like (R008)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        assert_eq!(run_case(s(CODE_BASE), today, &[place("R008")]), vec![]);
        assert_eq!(
            run_case(s(CODE_BASE), today, &[place("R006 R016")]),
            vec![("wrong-id", "src/lib.rs:2".into(), s(b"D32").into())]
        );
        // `-`: removed at this place.
        let removed =
            s(b"fn a() {}\n// like with like\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n");
        assert_eq!(run_case(s(CODE_BASE), removed, &[place("-")]), vec![]);
        // A place row of no old reference is stale.
        let stale = Row {
            unit: "src/lib.rs:3".into(),
            ..place("R008")
        };
        let ok = s(
            b"fn a() {}\n// like with like (R006)\nfn b() {}\n// twiddles (K-fft-1)\nfn c() {}\n",
        );
        assert_eq!(
            run_case(s(CODE_BASE), ok, &[stale]),
            vec![("stale-place", "src/lib.rs:3".into(), s(b"D32").into())]
        );
    }

    #[test]
    fn a_reference_without_a_row_and_an_old_reference_today_fail() {
        let base = s(b"fn a() {}\n// see D99\n");
        let today = s(b"fn a() {}\n// see nothing\n// new: D41\n");
        assert_eq!(
            run_case(base, today, &[]),
            vec![
                ("no-row", "src/lib.rs:2".into(), s(b"D99").into()),
                ("old-today", "src/lib.rs:3".into(), s(b"D41").into()),
            ]
        );
    }

    #[test]
    fn milestone_names_and_names_in_lower_case_may_go() {
        let base = s(b"// from M44 on\nfn kernels_m44_2_hold() {}\nfn d321_judges() {}\n");
        let today = s(b"// from now on\nfn kernels_hold() {}\nfn scalar_judges() {}\n");
        assert_eq!(run_case(base, today, &[]), vec![]);
    }

    #[test]
    fn an_item_of_a_milestone_file_follows_the_row_of_its_section() {
        let base = vec![(
            s(b"docs/milestones/M30-x.md").to_string(),
            s(b"# M30 x\n\n## Follow-ups\n\n| I30-9 | the twiddles |\n\nsee I30-9 above\n")
                .to_string(),
        )];
        let units = harvest::units(&base);
        let rows = vec![Row {
            line: 1,
            unit: s(b"docs/milestones/M30-x.md:3").into(),
            class: "kernel".into(),
            target: "docs/kernels/fft.md".into(),
            key: "K-fft-1".into(),
            note: String::new(),
        }];
        let rules = Rules::parse(s(RULES_MD));
        let ledger = Ledger::new(&base, &units, &rows, &rules);
        assert_eq!(
            ledger.expect("src/a.rs", 1, Kind::OpenItem, s(b"I30-9")),
            Expect::Ids(BTreeSet::from(["K-fft-1".to_string()]))
        );
        assert_eq!(
            ledger.expect("src/a.rs", 1, Kind::OpenItem, s(b"I30-8")),
            Expect::NoRow
        );
    }

    #[test]
    fn a_place_row_without_a_line_names_the_ids_of_its_file() {
        let place = Row {
            line: 9,
            unit: "src/lib.rs".into(),
            class: PLACE.into(),
            target: "R008".into(),
            key: s(b"D32").into(),
            note: "the texts of this file cite the rule of our own code".into(),
        };
        let base = s(b"// own code (D32)\n// own code again (D32)\n");
        let today = s(b"// own code (R008)\n// own code again (R008)\n");
        assert_eq!(run_case(base, today, std::slice::from_ref(&place)), vec![]);
        assert_eq!(
            run_case(
                base,
                s(b"// own code (R008)\n// own code again (R006)\n"),
                &[place]
            ),
            vec![("wrong-id", "src/lib.rs:2".into(), s(b"D32").into())]
        );
    }

    #[test]
    fn a_moved_line_is_found_by_its_words() {
        let base = s(b"// the twiddle tables stay in their own file (D40)\nfn a() {}\nfn b() {}\n");
        let moved =
            s(b"fn a() {}\nfn b() {}\n// the twiddle tables stay in their own file (K-fft-1)\n");
        assert_eq!(run_case(base, moved, &[]), vec![]);
        let plain = s(b"fn a() {}\nfn b() {}\n// the twiddle tables stay in their own file\n");
        assert_eq!(
            run_case(base, plain, &[]),
            vec![("wrongly-removed", "src/lib.rs:1".into(), s(b"D40").into())]
        );
        // Into a file of its own: the old file deleted.
        let (mut files, units, rows) = scenario();
        files.push(("src/old.rs".into(), base.into()));
        let today = vec![
            ("src/new.rs".to_string(), moved.to_string()),
            ("docs/rules.md".to_string(), s(RULES_MD).to_string()),
        ];
        let changes = vec![Change {
            old: "src/old.rs".into(),
            new: None,
            hunks: Vec::new(),
        }];
        let rules = Rules::parse(s(RULES_MD));
        let ledger = Ledger::new(&files, &units, &rows, &rules);
        let r = verify(&files, &today, &changes, &ledger);
        assert_eq!(r.violations, vec![]);
        assert_eq!((r.checked, r.deleted.len()), (1, 0));
        assert_eq!(words(s(b"// short (D40)")), "");
    }

    #[test]
    fn a_rule_key_names_its_rule_or_its_section() {
        let rules = Rules::parse(s(RULES_MD));
        assert_eq!(
            rules.named("R006 | **Like with like.**"),
            BTreeSet::from(["R006".to_string()])
        );
        assert_eq!(
            rules.named("Never a status against"),
            BTreeSet::from(["R008".to_string()])
        );
        assert_eq!(
            rules.named("The measure"),
            BTreeSet::from(["R001".to_string(), "R002".to_string()])
        );
        assert!(rules.named("nowhere").is_empty());
    }

    #[test]
    fn a_kernel_row_with_a_phrase_names_the_decision_that_holds_it() {
        let mut rules = Rules::parse(s(RULES_MD));
        rules.add_decisions(
            "docs/kernels/fir.md",
            "# fir\n\n## Decisions\n\n- **K-fir-1 Taps reversed.** Stored once.\n- **K-fir-2 The ordered `f32` sums stay scalar loops.** The order is the bits (Forms tried).\n\n| # | Decision |\n| --- | --- |\n| K-fir-3 | **Taps in a table.** |\n\n## Forms tried\n\n- the ordered `f32` sums in blocks\n",
        );
        assert_eq!(
            rules.decided(
                "docs/kernels/fir.md",
                "The ordered `f32` sums stay scalar loops."
            ),
            BTreeSet::from(["K-fir-2".to_string()])
        );
        assert!(rules.decided("docs/kernels/fir.md", "in blocks").is_empty());
        assert!(
            rules
                .decided("docs/kernels/fir.md", "Forms tried")
                .is_empty()
        );
        assert_eq!(
            rules.decided("docs/kernels/fir.md", "Taps in a table."),
            BTreeSet::from(["K-fir-3".to_string()])
        );
        assert!(
            rules
                .decided("docs/kernels/fft.md", "Taps reversed")
                .is_empty()
        );
        // The place of a reference of such a row must cite that decision.
        let (mut base, units, mut rows) = scenario();
        rows[1].key = "The ordered `f32` sums stay scalar loops.".into();
        rows[1].target = "docs/kernels/fir.md".into();
        let code = s(b"// twiddles (D40)\n");
        base.push(("src/lib.rs".into(), code.into()));
        let ledger = Ledger::new(&base, &units, &rows, &rules);
        for (today, kind) in [
            ("// twiddles (K-fir-2)\n", None),
            ("// twiddles (K-fir-1)\n", Some("wrong-id")),
            ("// twiddles\n", Some("wrongly-removed")),
        ] {
            let files = vec![("src/lib.rs".to_string(), today.to_string())];
            let changes = vec![change("src/lib.rs", code, today)];
            let v = verify(&base, &files, &changes, &ledger).violations;
            assert_eq!(v.first().map(|v| v.kind), kind, "{today}");
        }
    }

    #[test]
    fn a_range_cites_every_identifier_in_it() {
        let line = |t: &str| vec![(1, t.to_string())];
        let (ids, _) = cited(&line("the rules R001 to R003 and K-fir-2 to K-fir-4, R010"));
        let want = [
            "K-fir-2", "K-fir-3", "K-fir-4", "R001", "R002", "R003", "R010",
        ];
        assert_eq!(ids, want.iter().map(|s| (*s).to_string()).collect());
        // Not a range: other kinds, other files, a descending pair, other words between.
        for t in [
            "R003 to K-fir-4",
            "K-fir-2 to K-fft-4",
            "R005 to R003",
            "R001 and R003",
        ] {
            let (ids, _) = cited(&line(t));
            assert_eq!(ids.len(), 2, "{t}");
        }
    }

    #[test]
    fn the_place_of_a_line_follows_the_hunks() {
        let c = change("f", "a\nb\nc\nd\ne\n", "x\na\nB\nc\ne\nf\n");
        assert_eq!(place_of(Some(&c), 1), Place::Same(2));
        assert_eq!(place_of(Some(&c), 2), Place::Lines(vec![(3, "B".into())]));
        assert_eq!(place_of(Some(&c), 3), Place::Same(4));
        assert_eq!(place_of(Some(&c), 4), Place::Removed);
        assert_eq!(place_of(Some(&c), 5), Place::Same(5));
        assert_eq!(place_of(None, 7), Place::Same(7));
        let gone = Change { new: None, ..c };
        assert_eq!(place_of(Some(&gone), 1), Place::Deleted);
    }

    #[test]
    fn a_rewrapped_reference_is_found_on_the_line_its_words_moved_to() {
        let base =
            s(b"/// one window for every order, D40) by the fourth\n/// power of the symbols.\n");
        let today =
            "/// one window for every order,\n/// K-fft-1) by the fourth power of the symbols.\n";
        let c = change("src/lib.rs", base, today);
        let col = base.find(s(b"D40")).unwrap_or(0);
        let line = base.lines().next().unwrap_or("");
        assert_eq!(
            rewrapped(Some(&c), 1, 1, line, col, col + 3),
            vec![(
                2,
                "/// K-fft-1) by the fourth power of the symbols.".to_string()
            )]
        );
        // A reference at the end of its line: the next line that starts with an identifier.
        let end_base = s(b"/// the window of every order (D40)\n/// by the fourth power.\n");
        let end_today = "/// the window of every order\n/// (K-fft-1) by the fourth power.\n";
        let ended = change("src/lib.rs", end_base, end_today);
        let first = end_base.lines().next().unwrap_or("");
        let at = first.find(s(b"D40")).unwrap_or(0);
        assert_eq!(
            rewrapped(Some(&ended), 1, 1, first, at, at + 3),
            vec![(2, "/// (K-fft-1) by the fourth power.".to_string())]
        );
        let plain = change(
            "src/lib.rs",
            end_base,
            "/// the window\n/// by the fourth power (K-fft-1).\n",
        );
        assert_eq!(rewrapped(Some(&plain), 1, 1, first, at, at + 3), Vec::new());
        // The words stayed on their line: nothing else counts.
        let kept = s(b"/// one window for every order, K-fft-1) by the fourth\n/// power.\n");
        let k = change("src/lib.rs", base, kept);
        assert_eq!(rewrapped(Some(&k), 1, 1, line, col, col + 3), Vec::new());
        // A row of the ledger names the place; the rewrapped identifier satisfies it, a wrong
        // one on the next line does not.
        let (mut b, units, rows) = scenario();
        b.push(("src/lib.rs".into(), base.into()));
        let rules = Rules::parse(s(RULES_MD));
        let ledger = Ledger::new(&b, &units, &rows, &rules);
        for (t, kind) in [
            (today, None),
            (
                "/// one window for every order,\n/// R006) by the fourth power of the symbols.\n",
                Some("wrong-id"),
            ),
        ] {
            let files = vec![("src/lib.rs".to_string(), t.to_string())];
            let changes = vec![change("src/lib.rs", base, t)];
            let v = verify(&b, &files, &changes, &ledger).violations;
            assert_eq!(v.first().map(|v| v.kind), kind, "{t}");
        }
    }

    #[test]
    fn the_diff_of_git_is_parsed_with_renames_and_deletions() {
        let text = "diff --git a/x.rs b/y.rs\nsimilarity index 90%\nrename from x.rs\nrename to y.rs\n--- a/x.rs\n+++ b/y.rs\n@@ -2 +2,2 @@ fn\n-old\n+new\n+more\n@@ -5,0 +7 @@\n+added\ndiff --git a/z.md b/z.md\ndeleted file mode 100644\n--- a/z.md\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-one\n-two\n";
        let c = parse_diff(text);
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].old, "x.rs");
        assert_eq!(c[0].new.as_deref(), Some("y.rs"));
        assert_eq!(
            c[0].hunks,
            vec![
                Hunk {
                    old_start: 2,
                    old: vec!["old".into()],
                    new_start: 2,
                    new: vec!["new".into(), "more".into()],
                },
                Hunk {
                    old_start: 5,
                    old: vec![],
                    new_start: 7,
                    new: vec!["added".into()],
                },
            ]
        );
        assert_eq!(place_of(Some(&c[0]), 6), Place::Same(8));
        assert_eq!(c[1].new, None);
    }

    /// The base of a numbered rule: the old `docs/rules.md` with a numbered rule, its `rule` row, and
    /// the code that cites it; the violations of the code `today`.
    fn run_rule_case(today: &str) -> Vec<(&'static str, String, String)> {
        let rules_base = s(b"# Rules\n\n| # | Rule |\n| --- | --- |\n| 26 | Like with like. |\n");
        let code_base = s(b"fn a() {}\n// the opponent of our level (rule 26)\nfn b() {}\n");
        let base = vec![
            ("docs/rules.md".to_string(), rules_base.to_string()),
            ("src/lib.rs".to_string(), code_base.to_string()),
        ];
        let units = harvest::units(&base);
        assert!(units.iter().any(|u| u.label == s(b"rule 26")));
        let rows = vec![Row {
            line: 1,
            unit: "docs/rules.md:5".into(),
            class: "rule".into(),
            target: "docs/rules.md".into(),
            key: "R006 | **Like with like.**".into(),
            note: "n".into(),
        }];
        let today_files = vec![
            ("src/lib.rs".to_string(), today.to_string()),
            ("docs/rules.md".to_string(), s(RULES_MD).to_string()),
        ];
        let changes = vec![
            change("src/lib.rs", code_base, today),
            change("docs/rules.md", rules_base, s(RULES_MD)),
        ];
        let rules = Rules::parse(s(RULES_MD));
        let ledger = Ledger::new(&base, &units, &rows, &rules);
        verify(&base, &today_files, &changes, &ledger)
            .violations
            .into_iter()
            .map(|v| (v.kind, v.base, v.old))
            .collect()
    }

    #[test]
    fn a_rule_number_is_checked_against_the_row_of_its_rule() {
        let ok = s(b"fn a() {}\n// the opponent of our level (R006)\nfn b() {}\n");
        assert_eq!(run_rule_case(ok), vec![]);
        let at = || ("src/lib.rs:2".to_string(), s(b"rule 26").to_string());
        let wrong = s(b"fn a() {}\n// the opponent of our level (R008)\nfn b() {}\n");
        let (p, t) = at();
        assert_eq!(run_rule_case(wrong), vec![("wrong-id", p, t)]);
        let forgotten = s(b"fn a() {}\n// the opponent of our level (rule 26)\nfn b() {}\n");
        let (p, t) = at();
        assert_eq!(run_rule_case(forgotten), vec![("forgotten", p, t)]);
        let removed = s(b"fn a() {}\n// the opponent of our level\nfn b() {}\n");
        let (p, t) = at();
        assert_eq!(run_rule_case(removed), vec![("wrongly-removed", p, t)]);
    }

    #[test]
    fn a_rename_the_diff_does_not_pair_is_followed() {
        let base = vec![(
            "tests/a_old.rs".to_string(),
            s(b"// cases of D32\nfn x() {}\n").to_string(),
        )];
        let today = vec![
            (
                "tests/b.rs".to_string(),
                s(b"// cases of R006\nfn x() {}\n").to_string(),
            ),
            ("tests/c.rs".to_string(), "fn y() {}\n".to_string()),
        ];
        // The diff sees the base file deleted and pairs its successor with another file.
        let diff = vec![
            Change {
                old: "tests/a_old.rs".into(),
                new: None,
                hunks: Vec::new(),
            },
            Change {
                old: "tests/c_old.rs".into(),
                new: Some("tests/b.rs".into()),
                hunks: Vec::new(),
            },
        ];
        let changes =
            pair_renames(diff, &[("tests/a_old.rs", "tests/b.rs")], &base, &today).unwrap();
        let ours = changes.iter().find(|c| c.old == "tests/a_old.rs").unwrap();
        assert_eq!(ours.new.as_deref(), Some("tests/b.rs"));
        assert_eq!(
            place_of(Some(ours), 1),
            Place::Lines(vec![(1, s(b"// cases of R006").to_string())])
        );
        let other = changes.iter().find(|c| c.old == "tests/c_old.rs").unwrap();
        assert_eq!(other.new, None);
        assert!(
            pair_renames(
                Vec::new(),
                &[("tests/none.rs", "tests/b.rs")],
                &base,
                &today
            )
            .is_err()
        );
    }
}
