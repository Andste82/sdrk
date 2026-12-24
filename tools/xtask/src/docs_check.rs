//! The parts of `cargo xtask check docs` that the restructure of the documents adds: links,
//! index, references and the deleted documents. Each finding fails the check.
//!
//! - **links**: every relative link of a tracked Markdown file names a tracked file or folder,
//!   and its anchor a heading (or an `id`/`name` anchor) of the Markdown file it names;
//! - **index**: `docs/README.md` names every other file under `docs/` (but the specification
//!   of the restructure, which its last step deletes); a file under
//!   `docs/kernels/` is named after a kernel (an entry of `benches/limits.json` or the family of
//!   entries it starts), one under `docs/blocks/` after a block kind;
//! - **references**: no old identifier (decision number, open item, milestone or round name,
//!   old rule form) outside the exempt files, see [`crate::refs`]; every `R###`, `K-…` and `B-…`
//!   resolves to its definition;
//! - **deleted**: no text names a document that the restructure deleted ([`DELETED`]), outside
//!   the specification of the restructure and the released sections of `CHANGELOG.md`
//!   (records, unchanged).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::Context;
use regex::Regex;

use crate::refs::{self, Kind};
use crate::scan::Finding;

/// The index of the documents.
pub const INDEX: &str = "docs/README.md";

/// The rules, where every `R###` is defined.
pub const RULES: &str = "docs/rules.md";

fn finding(path: &str, line: usize, message: String) -> Finding {
    Finding {
        path: PathBuf::from(path),
        line,
        message,
    }
}

/// The lines of `text` outside fenced code blocks, with their 1-based number.
pub fn prose_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut fence: Option<&str> = None;
    text.lines().enumerate().filter_map(move |(i, line)| {
        let t = line.trim_start();
        for mark in ["```", "~~~"] {
            if t.starts_with(mark) {
                match fence {
                    None => fence = Some(mark),
                    Some(open) if open == mark => fence = None,
                    Some(_) => {}
                }
                return None;
            }
        }
        fence.is_none().then_some((i + 1, line))
    })
}

/// `line` with its code spans blanked (same length, so offsets stay).
#[must_use]
pub fn blank_code_spans(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_code = false;
    for c in line.chars() {
        if c == '`' {
            in_code = !in_code;
            out.push(c);
        } else if in_code {
            out.extend(std::iter::repeat_n(' ', c.len_utf8()));
        } else {
            out.push(c);
        }
    }
    out
}

/// A heading: level, text and line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Heading {
    /// 1 for `#`, 2 for `##`, …
    pub level: usize,
    /// The text after the marks.
    pub text: String,
    /// The 1-based line.
    pub line: usize,
}

/// The ATX headings of `text` outside fenced code.
#[must_use]
pub fn headings(text: &str) -> Vec<Heading> {
    prose_lines(text)
        .filter_map(|(line, l)| {
            let level = l.chars().take_while(|&c| c == '#').count();
            let rest = &l[level..];
            ((1..=6).contains(&level) && (rest.is_empty() || rest.starts_with(' '))).then(|| {
                Heading {
                    level,
                    text: rest.trim().trim_end_matches('#').trim().to_string(),
                    line,
                }
            })
        })
        .collect()
}

static LINK_TEXT: LazyLock<Regex> = LazyLock::new(|| re(r"!?\[([^\]]*)\]\([^)]*\)"));
static INLINE_LINK: LazyLock<Regex> = LazyLock::new(|| re(r"\]\(([^)\s]*)(?:\s+[^)]*)?\)"));
static REF_DEF: LazyLock<Regex> = LazyLock::new(|| re(r"^\s{0,3}\[[^\]]+\]:\s+(\S+)"));
static HTML_ANCHOR: LazyLock<Regex> = LazyLock::new(|| re(r#"<a\s+(?:name|id)="([^"]+)""#));

fn re(pattern: &str) -> Regex {
    #[allow(clippy::unwrap_used, reason = "the patterns are constants, tested")]
    Regex::new(pattern).unwrap()
}

/// The anchor GitHub gives a heading: the rendered text in lower case, without punctuation
/// but `-` and `_`, spaces as `-`.
#[must_use]
pub fn slug(heading: &str) -> String {
    let text = LINK_TEXT.replace_all(heading, "$1");
    text.to_lowercase()
        .chars()
        .filter_map(|c| match c {
            ' ' => Some('-'),
            c if c.is_alphanumeric() || c == '-' || c == '_' => Some(c),
            _ => None,
        })
        .collect()
}

/// The anchors of a Markdown text: the slugs of its headings (repeats numbered `-1`, `-2`, as
/// GitHub does) and its HTML anchors.
#[must_use]
pub fn anchors(text: &str) -> BTreeSet<String> {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut out = BTreeSet::new();
    for h in headings(text) {
        let base = slug(&h.text);
        let n = seen.entry(base.clone()).or_insert(0);
        out.insert(if *n == 0 {
            base.clone()
        } else {
            format!("{base}-{n}")
        });
        *n += 1;
    }
    for c in HTML_ANCHOR.captures_iter(text) {
        out.insert(c[1].to_string());
    }
    out
}

fn percent_decode(s: &str) -> String {
    let mut out = Vec::with_capacity(s.len());
    let mut rest = s.as_bytes();
    while let Some((&first, tail)) = rest.split_first() {
        let escaped = tail
            .get(..2)
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match escaped {
            Some(v) if first == b'%' => {
                out.push(v);
                rest = tail.get(2..).unwrap_or_default();
            }
            _ => {
                out.push(first);
                rest = tail;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Whether `path` names a Markdown file.
#[must_use]
pub fn is_markdown(path: &str) -> bool {
    Path::new(path).extension().is_some_and(|e| e == "md")
}

/// `base_dir/target` normalised (`.` and `..` resolved), relative to the root with `/`; `None`
/// if it leaves the root.
fn join(base_dir: &str, target: &str) -> Option<String> {
    let mut parts: Vec<&str> = if target.starts_with('/') {
        Vec::new()
    } else {
        base_dir.split('/').filter(|p| !p.is_empty()).collect()
    };
    for p in target.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            p => parts.push(p),
        }
    }
    Some(parts.join("/"))
}

#[allow(
    clippy::large_stack_frames,
    reason = "the regex iterators are large; xtask is a host tool"
)]
/// The links part: every relative link of the Markdown files among `files` (path and text)
/// resolves within `tracked`.
#[must_use]
pub fn check_links(files: &[(String, String)], tracked: &BTreeSet<String>) -> Vec<Finding> {
    let texts: BTreeMap<&str, &str> = files
        .iter()
        .map(|(p, t)| (p.as_str(), t.as_str()))
        .collect();
    let mut anchor_cache: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let is_dir = |p: &str| {
        let prefix = format!("{p}/");
        p.is_empty()
            || tracked
                .range(prefix.clone()..)
                .next()
                .is_some_and(|t| t.starts_with(&prefix))
    };
    let mut out = Vec::new();
    for (path, text) in files.iter().filter(|(p, _)| is_markdown(p)) {
        let dir = path.rsplit_once('/').map_or("", |(d, _)| d);
        for (line, l) in prose_lines(text) {
            let l = blank_code_spans(l);
            let targets = INLINE_LINK
                .captures_iter(&l)
                .chain(REF_DEF.captures_iter(&l))
                .map(|c| c[1].trim_matches(|c| c == '<' || c == '>').to_string());
            for target in targets {
                if target.is_empty()
                    || target.starts_with("//")
                    || target.split_once(':').is_some_and(|(scheme, _)| {
                        !scheme.is_empty() && scheme.chars().all(|c| c.is_ascii_alphabetic())
                    })
                {
                    continue;
                }
                let (file, anchor) = target.split_once('#').unwrap_or((&target, ""));
                let resolved = if file.is_empty() {
                    Some(path.clone())
                } else {
                    join(dir, &percent_decode(file))
                };
                let Some(resolved) = resolved else {
                    out.push(finding(
                        path,
                        line,
                        format!("the link `{target}` leaves the repository"),
                    ));
                    continue;
                };
                if !tracked.contains(&resolved) && !is_dir(&resolved) {
                    out.push(finding(
                        path,
                        line,
                        format!("the link `{target}` names no tracked file ({resolved})"),
                    ));
                    continue;
                }
                if anchor.is_empty() || !is_markdown(&resolved) {
                    continue;
                }
                let Some(target_text) = texts.get(resolved.as_str()) else {
                    continue;
                };
                let set = anchor_cache
                    .entry(resolved.clone())
                    .or_insert_with(|| anchors(target_text));
                if !set.contains(&percent_decode(anchor).to_lowercase()) {
                    out.push(finding(
                        path,
                        line,
                        format!("the link `{target}` names no heading of {resolved}"),
                    ));
                }
            }
        }
    }
    out
}

/// The index part: `docs/README.md` links to every other file under `docs/` but the kernel and
/// block files and the specification of the restructure (deleted with its last step); the
/// kernel and block files are named after a kernel (an entry of `kernels` or a family of them)
/// or a block kind of `blocks`.
#[must_use]
pub fn check_index(
    tracked: &BTreeSet<String>,
    index: Option<&str>,
    kernels: &BTreeSet<String>,
    blocks: &BTreeSet<String>,
) -> Vec<Finding> {
    let mut out = Vec::new();
    // The files the index links to, relative to `docs/`.
    let named: BTreeSet<&str> = index
        .map(|i| {
            INLINE_LINK
                .captures_iter(i)
                .filter_map(|c| c.get(1))
                .map(|m| {
                    let t = m.as_str();
                    let t = t.split('#').next().unwrap_or(t);
                    t.strip_prefix("./").unwrap_or(t)
                })
                .collect()
        })
        .unwrap_or_default();
    for path in tracked.iter().filter(|p| p.starts_with("docs/")) {
        let rel = &path["docs/".len()..];
        if let Some(name) = rel.strip_prefix("kernels/") {
            let stem = name.strip_suffix(".md").unwrap_or("");
            let known = kernels
                .iter()
                .any(|k| k == stem || k.strip_prefix(stem).is_some_and(|r| r.starts_with('_')));
            if stem.is_empty() || name.contains('/') || !known {
                out.push(finding(
                    path,
                    0,
                    "a kernel file is named after a kernel: `docs/kernels/<kernel>.md`".into(),
                ));
            }
        } else if let Some(name) = rel.strip_prefix("blocks/") {
            let stem = name.strip_suffix(".md").unwrap_or("");
            if stem.is_empty() || name.contains('/') || !blocks.contains(stem) {
                out.push(finding(
                    path,
                    0,
                    "a block file is named after a block kind: `docs/blocks/<kind>.md`".into(),
                ));
            }
        } else if path != INDEX && path != refs::SPEC && index.is_some() && !named.contains(rel) {
            out.push(finding(path, 0, format!("{INDEX} does not name this file")));
        }
    }
    if index.is_none() {
        out.push(finding(
            INDEX,
            0,
            "the index of the documents is missing: one line per file under `docs/`".into(),
        ));
    }
    out
}

/// The references part: every old identifier in `files` (outside the exempt files) is a
/// finding; every `R###` must be defined in `docs/rules.md` (as the number of a rule row), every
/// `K-<kernel>-<n>` in `docs/kernels/<kernel>.md` (or the file of its twin family), every
/// `B-<block>-<n>` in `docs/blocks/<block>.md`.
#[must_use]
pub fn check_references(files: &[(String, String)]) -> Vec<Finding> {
    let texts: BTreeMap<&str, &str> = files
        .iter()
        .map(|(p, t)| (p.as_str(), t.as_str()))
        .collect();
    let rules: BTreeSet<String> = texts
        .get(RULES)
        .map(|t| crate::rules_doc::defined(t).into_iter().collect())
        .unwrap_or_default();
    let defined = |dir: &str, id: &str| {
        // `K-<twin>-<n>` lives in `<twin>.md` or in the file of its family: `add.md` holds the
        // decisions of `add_real`.
        let name = &id[2..id.rfind('-').unwrap_or(id.len())];
        let mut stem = name;
        loop {
            let file = format!("docs/{dir}/{stem}.md");
            if texts
                .get(file.as_str())
                .is_some_and(|t| t.lines().flat_map(refs::scan_line).any(|r| r.text == id))
            {
                return true;
            }
            match stem.rfind('_') {
                Some(i) => stem = &stem[..i],
                None => return false,
            }
        }
    };
    let mut out = Vec::new();
    for found in refs::scan_files(files) {
        let r = &found.reference;
        let message = match r.kind {
            k if k.is_old() => format!(
                "the old identifier `{}` ({}): write `R###`, `K-…`, `B-…` or the topic",
                r.text,
                k.name()
            ),
            Kind::NewRule if !rules.contains(&r.text) => {
                format!("the rule `{}` is not defined in {RULES}", r.text)
            }
            Kind::KernelDecision if !defined("kernels", &r.text) => {
                format!(
                    "the kernel decision `{}` is not defined in its kernel file",
                    r.text
                )
            }
            Kind::BlockDecision if !defined("blocks", &r.text) => {
                format!(
                    "the block decision `{}` is not defined in its block file",
                    r.text
                )
            }
            _ => continue,
        };
        out.push(finding(&found.path, found.line, message));
    }
    out
}

/// The documents the restructure deleted, by the name a text gives them: a file name (not
/// after a letter, digit, `_` or `-`), or a path where the file name alone also names a file
/// that stays. Written as byte strings, so that the list names none of them.
pub const DELETED: [&str; 22] = [
    crate::refs::text(b"decisions-log.md"),
    crate::refs::text(b"decisions-obsolete.md"),
    crate::refs::text(b"decisions-history.md"),
    crate::refs::text(b"open-items.md"),
    crate::refs::text(b"performance.md"),
    crate::refs::text(b"backends.md"),
    crate::refs::text(b"kernels.md"),
    crate::refs::text(b"blocks.md"),
    crate::refs::text(b"pipeline.md"),
    crate::refs::text(b"wire-format.md"),
    crate::refs::text(b"device.md"),
    crate::refs::text(b"io.md"),
    crate::refs::text(b"wasm.md"),
    crate::refs::text(b"timing.md"),
    crate::refs::text(b"embedded.md"),
    crate::refs::text(b"signal-analysis-notes.md"),
    crate::refs::text(b"tetra-decoder-gaps.md"),
    crate::refs::text(b"docs/PLAN.md"),
    crate::refs::text(b"BACKLOG.md"),
    crate::refs::text(b"RESTRUCTURE-plan.md"),
    crate::refs::text(b"CONVENTIONS-"),
    crate::refs::text(b"R2-ledger.tsv"),
];

/// The folder of the round files; of it only the specification of the restructure stays.
const MILESTONES: &str = crate::refs::text(b"milestones/");

/// The deleted part: a finding for every name of [`DELETED`] and every path under the folder
/// of the round files but the specification, in the file names and the lines of `files`; not
/// in byte strings, the specification itself and the released sections of `CHANGELOG.md`.
#[must_use]
pub fn check_deleted(files: &[(String, String)]) -> Vec<Finding> {
    let spec_name = refs::SPEC.rsplit('/').next().unwrap_or(refs::SPEC);
    let mut out = Vec::new();
    for (path, text) in files {
        if path == refs::SPEC {
            continue;
        }
        let released = if path == "CHANGELOG.md" {
            refs::changelog_released_from(text)
        } else {
            usize::MAX
        };
        let lines = std::iter::once((0, path.as_str())).chain(
            text.lines()
                .enumerate()
                .map(|(i, l)| (i + 1, l))
                .take_while(|(n, _)| *n < released),
        );
        for (n, line) in lines {
            let named = |name: &str| {
                line.match_indices(name).find(|&(at, _)| {
                    let before = line[..at].chars().next_back();
                    !before.is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '-')
                        && !refs::in_byte_string(line, at)
                })
            };
            for name in DELETED {
                if named(name).is_some() {
                    out.push(finding(
                        path,
                        n,
                        format!("names the deleted document `{name}`"),
                    ));
                }
            }
            let folder = line.match_indices(MILESTONES).any(|(at, _)| {
                !line[at + MILESTONES.len()..].starts_with(spec_name)
                    && !refs::in_byte_string(line, at)
            });
            if folder {
                out.push(finding(
                    path,
                    n,
                    format!("names a deleted document under `{MILESTONES}`"),
                ));
            }
        }
    }
    out
}

/// The entries of `benches/limits.json` (its keys without the `_` ones).
///
/// # Errors
/// If the file cannot be read or parsed.
pub fn kernel_names(root: &Path) -> anyhow::Result<BTreeSet<String>> {
    let path = root.join("benches/limits.json");
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("cannot read {}", path.display()))?;
    let json: serde_json::Value = serde_json::from_str(&text).context("benches/limits.json")?;
    Ok(json
        .as_object()
        .map(|o| o.keys().filter(|k| !k.starts_with('_')).cloned().collect())
        .unwrap_or_default())
}

/// The block kinds of the standard registry.
#[must_use]
pub fn block_kinds() -> BTreeSet<String> {
    sdrk_pipeline::Registry::standard()
        .descriptions()
        .map(|d| d.kind.to_string())
        .collect()
}

/// The four parts under `root`, by part name.
///
/// # Errors
/// If the tracked files or `benches/limits.json` cannot be read.
pub fn check(root: &Path) -> anyhow::Result<Vec<(&'static str, Vec<Finding>)>> {
    let tracked_list = refs::tracked_files(root)?;
    let files = refs::read_texts(root, &tracked_list);
    let tracked: BTreeSet<String> = tracked_list.into_iter().collect();
    let index = files
        .iter()
        .find(|(p, _)| p == INDEX)
        .map(|(_, t)| t.as_str());
    Ok(vec![
        ("links", check_links(&files, &tracked)),
        (
            "index",
            check_index(&tracked, index, &kernel_names(root)?, &block_kinds()),
        ),
        ("references", check_references(&files)),
        ("deleted", check_deleted(&files)),
    ])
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

    fn set(list: &[&str]) -> BTreeSet<String> {
        list.iter().map(|s| (*s).to_string()).collect()
    }

    fn lines(f: &[Finding]) -> Vec<(String, usize)> {
        f.iter()
            .map(|f| (f.path.display().to_string(), f.line))
            .collect()
    }

    #[test]
    fn slugs_follow_github() {
        assert_eq!(slug(s(b"10. Process")), s(b"10-process"));
        assert_eq!(slug(s(b"The `harvest` tool")), s(b"the-harvest-tool"));
        assert_eq!(
            slug(s(b"After the code: the documents (2026-12-17)")),
            s(b"after-the-code-the-documents-2026-12-17")
        );
        assert_eq!(
            slug(s(b"[R1](R1-restructure.md) \xe2\x80\x94 notes")),
            s(b"r1--notes")
        );
        let a = anchors(s(
            b"# A\n## Step\n## Step\n```\n## Not\n```\n<a id=\"x\"></a>\n",
        ));
        assert_eq!(a, set(&[s(b"a"), s(b"step"), s(b"step-1"), s(b"x")]));
    }

    #[test]
    fn a_broken_link_is_a_finding_and_good_links_pass() {
        let fs = files(&[
            (
                s(b"docs/a.md"),
                "# A\n## Part one\n[ok](b.md) [ok](#part-one) [ok](b.md#b-head) [ok](../crates/x)\n\
                 [web](https://x.y/z) [mail](mailto:a@b) `[code](nowhere.md)`\n\
                 [bad](c.md) [bad](b.md#nope) [bad](#nope)\n[ref]: missing.md\n\
                 ```\n[fenced](nowhere.md)\n```\n[out](../../x.md)\n",
            ),
            (s(b"docs/b.md"), s(b"# B head\n")),
            (s(b"crates/x/src/lib.rs"), s(b"")),
        ]);
        let tracked = set(&[s(b"docs/a.md"), s(b"docs/b.md"), s(b"crates/x/src/lib.rs")]);
        let f = check_links(&fs, &tracked);
        assert_eq!(
            lines(&f),
            vec![
                (s(b"docs/a.md").into(), 5),
                (s(b"docs/a.md").into(), 5),
                (s(b"docs/a.md").into(), 5),
                (s(b"docs/a.md").into(), 6),
                (s(b"docs/a.md").into(), 10),
            ],
            "{f:?}"
        );
    }

    #[test]
    fn the_index_names_every_document_and_the_kernel_and_block_files_are_checked() {
        let tracked = set(&[
            s(b"docs/README.md"),
            s(b"docs/rules.md"),
            s(b"docs/method.md"),
            s(b"docs/io.md"),
            s(b"docs/archive/PLAN.md"),
            s(b"docs/kernels/add.md"),
            s(b"docs/kernels/fft.md"),
            s(b"docs/kernels/nokernel.md"),
            s(b"docs/blocks/agc.md"),
            s(b"docs/blocks/noblock.md"),
        ]);
        let kernels = set(&[s(b"add_real_q15"), s(b"fft_64")]);
        let blocks = set(&[s(b"agc")]);
        // The link to `audio.md` and the plain text name no link to the fourth file.
        let index = s(
            b"- [rules.md](./rules.md#top)\n- [archive/PLAN.md](archive/PLAN.md)\n- [audio.md](audio.md) io.md\n",
        );
        let f = check_index(&tracked, Some(index), &kernels, &blocks);
        assert_eq!(
            lines(&f),
            vec![
                (s(b"docs/blocks/noblock.md").into(), 0),
                (s(b"docs/io.md").into(), 0),
                (s(b"docs/kernels/nokernel.md").into(), 0),
                (s(b"docs/method.md").into(), 0),
            ],
            "{f:?}"
        );
        // Without the index: one finding, the index itself.
        let f = check_index(&set(&[s(b"docs/rules.md")]), None, &kernels, &blocks);
        assert_eq!(lines(&f), vec![(INDEX.into(), 0)]);
    }

    #[test]
    fn old_identifiers_are_findings_and_new_ones_must_resolve() {
        let fs = files(&[
            (
                s(b"docs/rules.md"),
                s(b"| # | Rule |\n| --- | --- |\n| R001 | the first rule |\n\nR003 is only named.\n"),
            ),
            (s(b"docs/kernels/add.md"), s(b"## Decisions\n- K-add-1: twins share.\n- K-add_real-1: y\n")),
            (s(b"docs/blocks/agc.md"), s(b"- B-agc-1: x\n")),
            (
                s(b"crates/x/src/lib.rs"),
                s(b"// R001 K-add-1 K-add_real-1 B-agc-1\n// R002 K-fft-1 B-agc-2\n// D321 M44 rule 12\n// R003\n"),
            ),
            (s(b"docs/archive/PLAN.md"), s(b"D1 R002\n")),
        ]);
        let f = check_references(&fs);
        assert_eq!(
            lines(&f),
            vec![
                (s(b"docs/rules.md").into(), 5),
                (s(b"crates/x/src/lib.rs").into(), 2),
                (s(b"crates/x/src/lib.rs").into(), 2),
                (s(b"crates/x/src/lib.rs").into(), 2),
                (s(b"crates/x/src/lib.rs").into(), 3),
                (s(b"crates/x/src/lib.rs").into(), 3),
                (s(b"crates/x/src/lib.rs").into(), 3),
                (s(b"crates/x/src/lib.rs").into(), 4),
            ],
            "{f:?}"
        );
        // A rule named in the text of the rules but in no rule row is not defined.
        assert!(f[0].message.contains(s(b"R003")) && f[7].message.contains(s(b"R003")));
        assert!(f[1].message.contains(s(b"R002")));
        assert!(f[2].message.contains(s(b"K-fft-1")));
        assert!(f[3].message.contains(s(b"B-agc-2")));
    }

    #[test]
    fn the_non_references_and_exempt_files_are_no_findings() {
        let fs = files(&[
            (
                s(b"crates/x/src/lib.rs"),
                s(b"// Cortex-M4, -O3, Airspy R2, the CMA radius R2, (M64, R64), m16_l8_c32, *b\"R1\"\n"),
            ),
            (s(b"docs/archive/ideas.md"), s(b"D1 M44 O6b R1 rule 3\n")),
            (s(b"docs/releases/0.1.0.md"), s(b"D2\n")),
            (s(b"docs/milestones/R2-documents.md"), s(b"D3\n")),
            (s(b"assets/llvm-mca-23.1.1-memdep.patch"), s(b"D8 M13 R1\n")),
            (s(b"CHANGELOG.md"), s(b"## [Unreleased]\n## [0.1.0] - 2026-11-02\n- D5\n")),
        ]);
        assert_eq!(check_references(&fs), Vec::new());
    }

    #[test]
    fn every_old_identifier_fails_outside_the_specification() {
        let text = s(b"D608\nI30-2\nM44\nO6b\nthe R1 step\nR7\nR4.6\nrule 12\n");
        let fs = files(&[(s(b"crates/x/src/lib.rs"), text), (refs::SPEC, text)]);
        let f = check_references(&fs);
        let kinds: Vec<&str> = f
            .iter()
            .map(|f| {
                assert_eq!(f.path.display().to_string(), s(b"crates/x/src/lib.rs"));
                let kind = f.message.rsplit_once(" (").map_or("", |(_, k)| k);
                kind.split(')').next().unwrap_or("")
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "decision",
                "open-item",
                "milestone",
                "round",
                "round",
                "ground-rule",
                "ground-rule",
                "rule-number"
            ],
            "{f:?}"
        );
    }

    #[test]
    fn the_specification_needs_no_line_in_the_index() {
        let tracked = set(&[s(b"docs/README.md"), s(b"docs/rules.md"), refs::SPEC]);
        let index = s(b"- [rules.md](rules.md)\n");
        let none = BTreeSet::new();
        assert_eq!(check_index(&tracked, Some(index), &none, &none), Vec::new());
        // Any other file under the folder of the round files needs its line.
        let mut tracked = tracked;
        tracked.insert(s(b"docs/milestones/R3-x.md").into());
        let f = check_index(&tracked, Some(index), &none, &none);
        assert_eq!(lines(&f), vec![(s(b"docs/milestones/R3-x.md").into(), 0)]);
    }

    #[test]
    fn a_deleted_document_named_is_a_finding() {
        let a = [
            s(b"see [the log](decisions-log.md)\n"),
            s(b"the `docs/backends.md` lists\n"),
            s(b"sdrk-io.md, audio.md and docs/archive/PLAN.md stay\n"),
            s(b"docs/milestones/R2-documents.md stays\n"),
            s(b"the docs/milestones/README.md\n"),
            s(b"io.md and docs/PLAN.md\n"),
        ]
        .concat();
        let fs = files(&[
            (s(b"docs/a.md"), &a),
            (s(b"docs/archive/ideas.md"), s(b"from open-items.md\n")),
            (
                s(b"tools/x.rs"),
                s(b"const A: &str = text(b\"performance.md\");\n// R2-ledger.tsv\n"),
            ),
            (s(b"docs/milestones/BACKLOG.md"), s(b"")),
            (
                refs::SPEC,
                s(b"kernels.md, blocks.md, docs/milestones/M13.md\n"),
            ),
            (
                s(b"CHANGELOG.md"),
                s(b"## [Unreleased]\n- timing.md\n## [0.1.0] - 2026-11-02\n- wasm.md\n"),
            ),
        ]);
        let f = check_deleted(&fs);
        assert_eq!(
            lines(&f),
            vec![
                (s(b"docs/a.md").into(), 1),
                (s(b"docs/a.md").into(), 2),
                (s(b"docs/a.md").into(), 5),
                (s(b"docs/a.md").into(), 6),
                (s(b"docs/a.md").into(), 6),
                (s(b"docs/archive/ideas.md").into(), 1),
                (s(b"tools/x.rs").into(), 2),
                (s(b"docs/milestones/BACKLOG.md").into(), 0),
                (s(b"docs/milestones/BACKLOG.md").into(), 0),
                (s(b"CHANGELOG.md").into(), 2),
            ],
            "{f:?}"
        );
    }

    /// Every part is hard: the repository has no finding in any of them.
    #[test]
    fn the_repository_passes_every_part() {
        for (part, findings) in check(&crate::repo_root()).unwrap() {
            assert_eq!(findings, Vec::new(), "{part}");
        }
    }

    #[test]
    fn the_kernel_and_block_names_come_from_the_repository() {
        let root = crate::repo_root();
        let kernels = kernel_names(&root).unwrap();
        assert!(kernels.contains(s(b"fft_64")) && kernels.contains(s(b"add_real_q15_scalar")));
        assert!(block_kinds().contains(s(b"agc")));
    }
}
