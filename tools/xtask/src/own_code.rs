//! `cargo xtask check own-code`: the documents must not state a status, a limit or a judgement
//! that compares our code with our own code (R008, R016). Comparisons of our code with our own
//! code are information only; the text that described the removed own-build judgement of
//! `avx2-runtime` (`_limits.runtime`, 1.02 × our fixed `avx2` build) is stale wherever it still
//! reads as current.
//!
//! Checked: `docs/method.md`, `CHANGELOG.md` (a line that says it is superseded, or that the
//! limit was removed, is history). The round files of `docs/milestones/` are not read: the
//! status of a round lives in its GitHub issue.

use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::scan::Finding;

/// The phrases of the removed own-build judgement, lower case. `1.02` is the removed
/// `_limits.runtime`; a limit or cap of 1.02 is no limit of any level any more.
const STALE: [&str; 15] = [
    "_limits.runtime",
    "1.02 × our own",
    "1.02 x our own",
    "1.02× our own",
    "1.02x our own",
    "1.02 × of our own",
    "judged against our own numbers",
    "judged against our own build",
    "judged against our own fixed",
    "judged against our own `avx2`",
    "judged against `avx2` with",
    "limit 1.02",
    "limit of 1.02",
    "cap 1.02",
    "cap of 1.02",
];

/// Whether a line says that what it describes is history (superseded or removed).
fn history(line: &str) -> bool {
    let l = line.to_lowercase();
    l.contains("superseded") || l.contains("removed") || l.contains(AMENDED)
}

/// The mark of the milestone texts whose own-build judgement a later decision amended.
const AMENDED: &str = crate::refs::text(b"amended by d2764");

/// The stale phrases of `text` (`path` names it in the findings), every line, or only the lines
/// of the status sections with `status_only`. A line that is history is skipped.
#[must_use]
pub fn lint_text(path: &Path, text: &str, status_only: bool) -> Vec<Finding> {
    let mut out = Vec::new();
    // The level of the heading of the status section we are in.
    let mut status: Option<usize> = None;
    for (n, line) in text.lines().enumerate() {
        let hashes = line.chars().take_while(|c| *c == '#').count();
        if hashes > 0 && line[hashes..].starts_with(' ') {
            if status.is_some_and(|l| hashes <= l) {
                status = None;
            }
            if line.contains("Status") {
                status = Some(hashes);
            }
        }
        if status_only && status.is_none() {
            continue;
        }
        if history(line) {
            continue;
        }
        let lower = line.to_lowercase();
        for phrase in STALE {
            if lower.contains(&phrase.to_lowercase()) {
                out.push(Finding {
                    path: path.to_path_buf(),
                    line: n + 1,
                    message: format!(
                        "`{phrase}`: the own-build judgement of `avx2-runtime` was removed (R016); a comparison of our code with our own code is information only (R008). Rewrite it, or mark the line superseded"
                    ),
                });
            }
        }
    }
    out
}

/// The lines (1-based) of the section `## [Unreleased]` of the changelog: the released sections
/// are history.
#[must_use]
pub fn unreleased(changelog: &str) -> std::ops::Range<usize> {
    let mut start = None;
    for (n, line) in changelog.lines().enumerate() {
        if line.starts_with("## [") {
            if let Some(s) = start {
                return s..n + 1;
            }
            if line.starts_with("## [Unreleased]") {
                start = Some(n + 1);
            }
        }
    }
    start.map_or(0..0, |s| s..usize::MAX)
}

/// The whole check on the repository at `root`.
///
/// # Errors
/// A file cannot be read.
#[allow(
    clippy::large_stack_frames,
    reason = "the Windows file system calls and the records are large; xtask is a host tool"
)]
pub fn check(root: &Path) -> anyhow::Result<Vec<Finding>> {
    let read = |p: &Path| {
        std::fs::read_to_string(root.join(p))
            .with_context(|| format!("cannot read {}", p.display()))
    };
    let mut out = Vec::new();
    let method = PathBuf::from("docs/method.md");
    out.extend(lint_text(&method, &read(&method)?, false));
    let changelog = PathBuf::from("CHANGELOG.md");
    let text = read(&changelog)?;
    let range = unreleased(&text);
    out.extend(
        lint_text(&changelog, &text, false)
            .into_iter()
            .filter(|f| range.contains(&f.line)),
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(f: &[Finding]) -> Vec<usize> {
        f.iter().map(|f| f.line).collect()
    }

    #[test]
    fn the_stale_own_build_judgement_fails_and_history_and_information_pass() {
        let text = [
            crate::refs::text(b"| Run-time detection (`avx2-runtime`, D2702) | ours \xe2\x89\xa4 1.02 \xc3\x97 our own fixed `avx2` build |\n"),
            crate::refs::text(b"| `avx2-runtime` | callgrind; judged against our own numbers at `avx2` (at most 1.02\xc3\x97) |\n"),
            crate::refs::text(b"- D2708: `avx2-runtime` against our own `avx2` build with `_limits.runtime` (1.02). Superseded by D2764.\n"),
            crate::refs::text(b"- `_limits.runtime`, `Caps::runtime` and the own-build judgement are removed (D2764).\n"),
            crate::refs::text(b"The column `ours / avx2 build` is ours against our own fixed `avx2` build, information only.\n"),
            crate::refs::text(b"Comparisons of our code with our own code are information and checks, never a status.\n"),
            crate::refs::text(b"`fft_64` 1.07 of the same kernel at compile-time `avx2`, limit 1.02.\n"),
        ]
        .concat();
        let f = lint_text(Path::new("docs/method.md"), &text, false);
        assert_eq!(lines(&f), vec![1, 2, 7], "{f:?}");
        assert!(f[0].message.contains("R016"));
    }

    #[test]
    fn the_changelog_is_checked_in_its_unreleased_section() {
        let text = "# Changelog\n## [Unreleased]\n- limit 1.02\n## [0.1.0]\n- limit 1.02\n";
        assert_eq!(unreleased(text), 2..4);
        assert_eq!(unreleased("## [0.1.0]\n"), 0..0);
    }

    #[test]
    fn milestones_are_checked_in_their_status_sections_only() {
        let text = [
            crate::refs::text(b"# M13\n"),
            crate::refs::text(b"## Status\n"),
            crate::refs::text(b"fft 64: limit 1.02 of the fixed build.\n"),
            crate::refs::text(b"### Status of the acceptance criteria\n"),
            crate::refs::text(b"judged against our own numbers.\n"),
            crate::refs::text(b"## Specification\n"),
            crate::refs::text(b"The level `avx2-runtime` with `_limits.runtime` 1.02.\n"),
            crate::refs::text(b"## Status\n"),
            crate::refs::text(b"Amended by D2764: `_limits.runtime` 1.02 no longer judges.\n"),
        ]
        .concat();
        let f = lint_text(
            Path::new(crate::refs::text(b"docs/milestones/M13.md")),
            &text,
            true,
        );
        assert_eq!(lines(&f), vec![3, 5], "{f:?}");
    }

    #[test]
    fn the_committed_documents_pass() {
        let root = &crate::repo_root();
        assert_eq!(check(root).unwrap(), Vec::<Finding>::new());
    }
}
