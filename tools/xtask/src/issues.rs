//! The GitHub issues the tools name (R107, R021): only a waiver names an issue, as `#<n>`, and
//! always an open one. A waiver means "accepted for now, must be fixed"; a case accepted for good
//! is no waiver and cites its `K-` or `B-` decision instead.
//!
//! The waivers are the `waiver`, `accuracy_waiver` and `cycle_waiver` texts of
//! `benches/limits.json`, the `open` entries of `benches/vectorize.json` and the issues of
//! [`SIMD_OWED`](crate::not_accelerated::SIMD_OWED).
//!
//! Offline (every check of `cargo xtask check`, `vectorize --check` and `release-check`) only the
//! form is checked: every waiver names an issue `#<n>` or a decision, no old open item and no
//! placeholder. `cargo xtask check issues --online` (CI) also asks GitHub, with one call of `gh`,
//! which issues are open, and fails on a waiver whose issue is closed or does not exist.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, bail};
use serde_json::Value;

use crate::scan::Finding;

/// The issues `#<n>` that `text` names, in the order they appear, each once. A `#` inside a word
/// (`a#1`), an HTML entity (`&#39;`) or a colour (`#1e90ff`) names no issue.
#[must_use]
pub fn named(text: &str) -> Vec<u64> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    for (i, _) in text.match_indices('#') {
        let before = i.checked_sub(1).and_then(|j| b.get(j).copied());
        if before.is_some_and(|c| c.is_ascii_alphanumeric() || c == b'&' || c == b'#') {
            continue;
        }
        let digits: &str = {
            let rest = &text[i + 1..];
            let end = rest
                .bytes()
                .position(|c| !c.is_ascii_digit())
                .unwrap_or(rest.len());
            &rest[..end]
        };
        let after = b.get(i + 1 + digits.len());
        if digits.is_empty() || after.is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_') {
            continue;
        }
        if let Ok(n) = digits.parse::<u64>()
            && n > 0
            && !out.contains(&n)
        {
            out.push(n);
        }
    }
    out
}

/// Whether `text` cites a kernel or block decision (`K-<kernel>-<n>`, `B-<block>-<n>`).
#[must_use]
pub fn cites_decision(text: &str) -> bool {
    crate::refs::scan_line(text).iter().any(|r| {
        matches!(
            r.kind,
            crate::refs::Kind::KernelDecision | crate::refs::Kind::BlockDecision
        )
    })
}

/// What is wrong with a waiver text, if anything: it must name an issue `#<n>` (accepted for now,
/// R021) or cite the `K-` or `B-` decision that accepts the case for good, and it names no open
/// item of the old list (`open item <ID>`) and no placeholder `#I<n>`.
#[must_use]
pub fn waiver_problem(text: &str) -> Option<String> {
    if text.contains("open item") {
        return Some(
            "it names an open item; open work is a GitHub issue `#<n>` (R107)".to_string(),
        );
    }
    if text
        .match_indices("#I")
        .any(|(i, _)| text[i + 2..].starts_with(|c: char| c.is_ascii_digit()))
    {
        return Some("it names a placeholder `#I<n>`, not an issue `#<n>`".to_string());
    }
    if named(text).is_empty() && !cites_decision(text) {
        return Some(
            "it names no issue `#<n>` (a waiver postpones the work of an open issue, R021) and \
             cites no `K-` or `B-` decision (a case accepted for good)"
                .to_string(),
        );
    }
    None
}

/// What is wrong with a text that must name its open issue (a `cycle_waiver`, R033; an `open`
/// entry of `benches/vectorize.json`, R019; a `SIMD_OWED` entry): [`waiver_problem`], and a
/// decision alone does not do.
#[must_use]
pub fn issue_problem(text: &str) -> Option<String> {
    waiver_problem(text).or_else(|| {
        named(text).is_empty().then(|| {
            "it names no issue `#<n>` (R021); a case accepted for good is no waiver and cites its \
             decision elsewhere"
                .to_string()
        })
    })
}

/// One waiver: where it stands and its text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Waiver {
    /// The file of the waiver.
    pub path: PathBuf,
    /// Where in the file, as `entry.level.field` (`limits.json`), `kernel.level` (`vectorize.json`)
    /// or `kernel type` (`SIMD_OWED`).
    pub at: String,
    /// The text, or `#<n>` for an issue of `SIMD_OWED`.
    pub text: String,
    /// It must name an issue ([`issue_problem`]); otherwise a decision does too
    /// ([`waiver_problem`]).
    pub needs_issue: bool,
}

/// The waiver fields of `benches/limits.json`.
pub const FIELDS: [&str; 3] = ["waiver", "accuracy_waiver", "cycle_waiver"];

/// The waivers of `benches/limits.json` (`limits_json`), `benches/vectorize.json`
/// (`vectorize_json`) and [`SIMD_OWED`](crate::not_accelerated::SIMD_OWED).
///
/// # Errors
/// If a JSON file cannot be parsed.
#[allow(
    clippy::large_stack_frames,
    reason = "the parsed JSON values of both files; xtask is a host tool"
)]
pub fn waivers(limits_json: &str, vectorize_json: &str) -> anyhow::Result<Vec<Waiver>> {
    let mut out = Vec::new();
    let limits: Value = serde_json::from_str(limits_json).context("benches/limits.json")?;
    for (entry, levels) in limits.as_object().into_iter().flatten() {
        if entry.starts_with('_') {
            continue;
        }
        for (level, e) in levels.as_object().into_iter().flatten() {
            for field in FIELDS {
                if let Some(text) = e.get(field).and_then(Value::as_str) {
                    out.push(Waiver {
                        path: PathBuf::from("benches/limits.json"),
                        at: format!("{entry}.{level}.{field}"),
                        text: text.to_string(),
                        needs_issue: field == "cycle_waiver",
                    });
                }
            }
        }
    }
    let vectorize: Value =
        serde_json::from_str(vectorize_json).context("benches/vectorize.json")?;
    for (kernel, e) in vectorize.as_object().into_iter().flatten() {
        if kernel.starts_with('_') {
            continue;
        }
        for (level, text) in e
            .get("open")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            if let Some(text) = text.as_str() {
                out.push(Waiver {
                    path: PathBuf::from("benches/vectorize.json"),
                    at: format!("{kernel}.{level}"),
                    text: text.to_string(),
                    needs_issue: true,
                });
            }
        }
    }
    for k in crate::not_accelerated::SIMD_OWED {
        out.push(Waiver {
            path: PathBuf::from("tools/xtask/src/not_accelerated.rs"),
            at: format!("SIMD_OWED {} {}", k.kernel, k.sample_type),
            text: format!("#{}", k.issue),
            needs_issue: true,
        });
    }
    Ok(out)
}

/// The findings of `waivers`: the form of each (offline), and with `open` (the open issues, known
/// online) every named issue open.
#[must_use]
pub fn check_waivers(waivers: &[Waiver], open: Option<&BTreeSet<u64>>) -> Vec<Finding> {
    let mut out = Vec::new();
    for w in waivers {
        let mut finding = |message: String| {
            out.push(Finding {
                path: w.path.clone(),
                line: 0,
                message: format!("the waiver `{}`: {message}", w.at),
            });
        };
        let problem = if w.needs_issue {
            issue_problem(&w.text)
        } else {
            waiver_problem(&w.text)
        };
        if let Some(problem) = problem {
            finding(problem);
        }
        if let Some(open) = open {
            for n in named(&w.text) {
                if !open.contains(&n) {
                    finding(format!("the issue #{n} is not open"));
                }
            }
        }
    }
    out
}

/// The open issues of the repository, from one call of `gh issue list` (it needs `GH_TOKEN` in
/// CI).
///
/// # Errors
/// If `gh` fails or its answer cannot be parsed.
pub fn open_issues(root: &Path) -> anyhow::Result<BTreeSet<u64>> {
    let out = Command::new("gh")
        .args([
            "issue", "list", "--state", "open", "--limit", "1000", "--json", "number",
        ])
        .current_dir(root)
        .output()
        .context("cannot run gh")?;
    if !out.status.success() {
        bail!(
            "gh issue list: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let v: Value = serde_json::from_slice(&out.stdout).context("gh issue list")?;
    Ok(v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|i| i["number"].as_u64())
        .collect())
}

/// `cargo xtask check issues [--online]`.
///
/// # Errors
/// If a file cannot be read or `gh` fails.
pub fn check(root: &Path, online: bool) -> anyhow::Result<Vec<Finding>> {
    let read =
        |p: &str| std::fs::read_to_string(root.join(p)).with_context(|| format!("cannot read {p}"));
    let waivers = waivers(
        &read("benches/limits.json")?,
        &read("benches/vectorize.json")?,
    )?;
    let open = if online {
        Some(open_issues(root)?)
    } else {
        None
    };
    Ok(check_waivers(&waivers, open.as_ref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issues_are_named_by_hash_and_number() {
        assert_eq!(named("#353"), vec![353]);
        assert_eq!(
            named("the polyphase loops, #353; see #354 and #353."),
            vec![353, 354]
        );
        assert_eq!(named("(#7)"), vec![7]);
        // No issue: inside a word, an entity, a colour, a placeholder, no digits, `#0`.
        for text in [
            "a#1", "&#39;", "#1e90ff", "#I7", "# 7", "#", "#0", "#12_x", "##5",
        ] {
            assert!(named(text).is_empty(), "{text}");
        }
    }

    #[test]
    fn a_waiver_names_an_issue_or_a_decision() {
        assert_eq!(
            waiver_problem("SLP trees only: the polyphase loops (#353)"),
            None
        );
        assert_eq!(
            waiver_problem("accepted by the maintainer (K-fft-19): no unsafe token"),
            None
        );
        assert_eq!(waiver_problem("accepted for good (B-ddc-2)"), None);
        let none = waiver_problem("slow, the cause is unknown").unwrap_or_default();
        assert!(none.contains("names no issue"), "{none}");
        // A rule is no decision that accepts a case for good.
        assert!(waiver_problem("as R013 allows").is_some());
        let old = waiver_problem(&format!("{OLD_ITEM} (SLP trees only)")).unwrap_or_default();
        assert!(old.contains("open item"), "{old}");
        let ph = waiver_problem("the polyphase loops (#I4)").unwrap_or_default();
        assert!(ph.contains("placeholder"), "{ph}");
        // Where an issue is needed, a decision alone does not do.
        assert_eq!(issue_problem("a tie on both models (#353)"), None);
        let dec = issue_problem("accepted (K-fir-10)").unwrap_or_default();
        assert!(dec.contains("names no issue"), "{dec}");
        assert!(issue_problem(&format!("{OLD_ITEM} (#353)")).is_some());
    }

    /// An open item of the old form, the test data of a waiver that names none of today.
    const OLD_ITEM: &str = crate::refs::text(b"open item IO16-1");

    /// The decisions of the kernels `a` and `b`, which do not exist, written as bytes: test
    /// data, no reference.
    const DECISION_A: &str = crate::refs::text(b"K-a-1");
    const DECISION_B: &str = crate::refs::text(b"K-b-1");

    /// [`LIMITS_TEMPLATE`] with its decisions.
    fn limits() -> String {
        LIMITS_TEMPLATE
            .replace("DECISION_A", DECISION_A)
            .replace("DECISION_B", DECISION_B)
    }

    const LIMITS_TEMPLATE: &str = r#"{
        "_limits": {"release": 1.1},
        "a": {"avx2": {"status": "dev", "waiver": "slow, #12"},
              "neon": {"status": "dev", "accuracy_waiver": "accepted (DECISION_A)"}},
        "b": {"neon": {"status": "dev", "cycle_waiver": "ties (DECISION_B)"},
              "sse2": {"status": "info", "info_reason": "x", "cycle_waiver": "ties"}}
    }"#;
    const VECTORIZE: &str = r#"{
        "_doc": "x",
        "c C32": {"expect": "vectorise", "open": {"neon": "SLP trees only (#13)", "simd128": "OLD_ITEM"}},
        "d f32": {"expect": "recursion"}
    }"#;

    #[test]
    fn the_waivers_are_read_from_both_files() {
        let w = waivers(&limits(), &VECTORIZE.replace("OLD_ITEM", OLD_ITEM)).unwrap();
        let at: Vec<&str> = w.iter().map(|w| w.at.as_str()).collect();
        assert_eq!(
            at,
            vec![
                "a.avx2.waiver",
                "a.neon.accuracy_waiver",
                "b.neon.cycle_waiver",
                "b.sse2.cycle_waiver",
                "c C32.neon",
                "c C32.simd128"
            ]
        );
    }

    #[test]
    fn offline_the_form_and_online_the_open_issue_is_checked() {
        let w = waivers(&limits(), &VECTORIZE.replace("OLD_ITEM", OLD_ITEM)).unwrap();
        let offline: Vec<String> = check_waivers(&w, None)
            .iter()
            .map(|f| f.message.clone())
            .collect();
        assert_eq!(offline.len(), 3, "{offline:?}");
        // A `cycle_waiver` needs its issue; a decision alone does not do.
        assert!(offline[0].contains("`b.neon.cycle_waiver`: it names no issue"));
        assert!(offline[1].contains("`b.sse2.cycle_waiver`: it names no issue"));
        assert!(offline[2].contains("`c C32.simd128`: it names an open item"));
        // Online: #12 is open, #13 is closed (or does not exist).
        let open = BTreeSet::from([12]);
        let online: Vec<String> = check_waivers(&w, Some(&open))
            .iter()
            .map(|f| f.message.clone())
            .collect();
        assert_eq!(online.len(), 4, "{online:?}");
        assert!(
            online
                .iter()
                .any(|m| m.contains("`c C32.neon`: the issue #13 is not open"))
        );
        assert!(!online.iter().any(|m| m.contains("#12")));
    }
}
