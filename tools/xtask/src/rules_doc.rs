//! `docs/rules.md`: the numbered rules, and no decision.
//!
//! Every rule is a row `| R### | … |` of a table headed `| # | Rule |`, and each number is given
//! once. The rules are the project's own text: each rule states its whole content, so that it
//! stands when the decisions it grew from are deleted. `cargo xtask check docs` fails on a rule
//! row without its `R###`, on a number given twice, on a reference of the old form (`rule <n>`,
//! a ground rule `R<n>` or `R<n>.<m>`) and on every decision number (`D` followed by a digit) in
//! the file. Words such as `D…` and "D number" have no digit and pass.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::refs::{self, Kind};
use crate::scan::Finding;

/// The path of the rules, relative to the repository root.
pub const RULES_DOC: &str = "docs/rules.md";

/// The findings of `docs/rules.md` under `root`.
///
/// # Errors
/// If the file cannot be read.
pub fn check(root: &Path) -> anyhow::Result<Vec<Finding>> {
    let path = root.join(RULES_DOC);
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("cannot read {}", path.display()))?;
    Ok(check_text(&text))
}

/// The rows of the rule tables of `text`: the 1-based line and the first cell of each row of a
/// table headed `| # | Rule |`.
#[must_use]
pub fn rule_rows(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut in_table = false;
    for (i, line) in text.lines().enumerate() {
        let t = line.trim();
        if !t.starts_with('|') {
            in_table = false;
        } else if t.replace(' ', "") == "|#|Rule|" {
            in_table = true;
        } else if in_table && !t.starts_with("| ---") {
            let cell = t.trim_start_matches('|').split('|').next().unwrap_or("");
            out.push((i + 1, cell.trim().to_string()));
        }
    }
    out
}

/// Whether `id` has the form `R###`.
fn is_rule_number(id: &str) -> bool {
    id.len() == 4 && id.starts_with('R') && id[1..].bytes().all(|b| b.is_ascii_digit())
}

/// The rules that `text` defines: the `R###` of its rule rows.
#[must_use]
pub fn defined(text: &str) -> Vec<String> {
    rule_rows(text)
        .into_iter()
        .map(|(_, id)| id)
        .filter(|id| is_rule_number(id))
        .collect()
}

/// The findings of the text of `docs/rules.md`: a rule row without its `R###`, a number given
/// twice, a reference of the old form and every line that names a decision.
#[must_use]
pub fn check_text(text: &str) -> Vec<Finding> {
    let at = |line: usize, message: String| Finding {
        path: PathBuf::from(RULES_DOC),
        line,
        message,
    };
    let mut out = Vec::new();
    let mut first: BTreeMap<String, usize> = BTreeMap::new();
    for (line, id) in rule_rows(text) {
        if !is_rule_number(&id) {
            out.push(at(
                line,
                format!("the rule `{id}` has no number of the form `R###`"),
            ));
        } else if let Some(before) = first.get(&id) {
            out.push(at(
                line,
                format!("the rule `{id}` is defined twice (first at line {before}): a number is never given again"),
            ));
        } else {
            first.insert(id, line);
        }
    }
    for (i, line) in text.lines().enumerate() {
        let old: Vec<String> = refs::scan_line(line)
            .into_iter()
            .filter(|r| matches!(r.kind, Kind::OldRule | Kind::RuleNumber))
            .map(|r| r.text)
            .collect();
        if !old.is_empty() {
            out.push(at(
                i + 1,
                format!(
                    "the rules name each other by `R###`, not by the old form {}",
                    old.join(", ")
                ),
            ));
        }
        let found = decision_numbers(line);
        if !found.is_empty() {
            out.push(at(
                i + 1,
                format!(
                    "the rules name no decision: write the content of {} into the rule text and drop the reference",
                    found.join(", ")
                ),
            ));
        }
    }
    out.sort_by_key(|f| f.line);
    out
}

/// The decision numbers of `line`: a `D` that does not continue a word, followed by digits.
fn decision_numbers(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut before: Option<char> = None;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        let starts_word = before.is_none_or(|b| !(b.is_alphanumeric() || b == '_'));
        if c == 'D' && starts_word && chars.peek().is_some_and(char::is_ascii_digit) {
            let mut number = String::from("D");
            while let Some(d) = chars.next_if(char::is_ascii_digit) {
                number.push(d);
            }
            before = number.chars().last();
            out.push(number);
        } else {
            before = Some(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(b: &'static [u8]) -> &'static str {
        crate::refs::text(b)
    }

    #[test]
    fn a_decision_number_is_a_finding_with_its_line() {
        let text = s(b"# Rules\n\n| 12 | SIMD not slower than its scalar. | D321, D3624 |\n| 13 | see D2764. |\n");
        let f = check_text(text);
        assert_eq!(f.len(), 2, "{f:?}");
        assert_eq!(f[0].line, 3);
        assert!(f[0].message.contains(s(b"D321, D3624")), "{}", f[0].message);
        assert_eq!(f[1].line, 4);
        assert!(f[1].message.contains(s(b"D2764")), "{}", f[1].message);
    }

    #[test]
    fn numbers_at_the_start_in_brackets_and_after_punctuation_count() {
        for line in [
            s(b"D14 caps"),
            s(b"(D3648)"),
            s(b"rules (2026-12-14, D3648)"),
            s(b"O6b (D3405\xe2\x80\x93D3407)"),
            s(b"`D3019`"),
            s(b"**D3019**"),
        ] {
            assert!(!check_text(line).is_empty(), "{line}");
        }
        assert_eq!(
            decision_numbers(s(b"O6b (D3405\xe2\x80\x93D3407)")),
            vec![s(b"D3405").to_string(), s(b"D3407").to_string()]
        );
    }

    #[test]
    fn words_without_a_digit_pass() {
        for line in [
            "every judgement call becomes a decision with its D number",
            "the mark **Superseded by D…**; a note **amended by D…**",
            s(b"2D arrays, RD3 or x_D3, AVX512DQ, IO6d-1, O6d"),
            "D numbers are unique across the three files",
            "D",
        ] {
            assert_eq!(check_text(line), Vec::new(), "{line}");
        }
    }

    #[test]
    fn every_rule_row_has_its_own_number() {
        let text = "## 1. The measure\n\n| # | Rule |\n| --- | --- |\n| R001 | Speed. |\n| 2 | Old. |\n| R001 | Again. |\n\n| Layer | Crates |\n| --- | --- |\n| `io` | `sdrk-io` |\n";
        let f = check_text(text);
        assert_eq!(f.len(), 2, "{f:?}");
        assert_eq!(f[0].line, 6);
        assert!(
            f[0].message.contains("`2` has no number"),
            "{}",
            f[0].message
        );
        assert_eq!(f[1].line, 7);
        assert!(
            f[1].message.contains("defined twice (first at line 5)"),
            "{}",
            f[1].message
        );
        assert_eq!(defined(text), vec!["R001".to_string(), "R001".to_string()]);
    }

    #[test]
    fn the_old_rule_forms_are_findings() {
        // Byte strings: the old forms of the test are no references of this file.
        for line in [
            s(b"see rule 12"),
            s(b"rules 8 and 27"),
            s(b"the ground rule R2"),
            s(b"R3.4 holds"),
        ] {
            let f = check_text(line);
            assert_eq!(f.len(), 1, "{line}: {f:?}");
            assert!(
                f[0].message.contains("not by the old form"),
                "{}",
                f[0].message
            );
        }
        for line in [
            "R013 and R014",
            "Cortex-M4 and -O3",
            "| R046 | named with its variant |",
        ] {
            assert_eq!(check_text(line), Vec::new(), "{line}");
        }
    }

    #[test]
    fn the_committed_rules_name_no_decision() {
        let root = crate::repo_root();
        assert_eq!(check(&root).expect("docs/rules.md"), Vec::new());
    }
}
