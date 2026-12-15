//! `docs/rules.md` names no decision.
//!
//! The rules are the project's own text: each rule states its whole content, so that it stands
//! when the decisions it grew from are deleted. `cargo xtask check docs` fails on every decision
//! number (`D` followed by a digit, as in `D321` or `D3624`) in the file. The marks that rule 40
//! prescribes for the decision files, `D…` and "D number", have no digit and pass.

use std::path::{Path, PathBuf};

use anyhow::Context;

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

/// One finding per line of `text` that names a decision, with every decision number it names.
#[must_use]
pub fn check_text(text: &str) -> Vec<Finding> {
    text.lines()
        .enumerate()
        .filter_map(|(i, line)| {
            let found = decision_numbers(line);
            (!found.is_empty()).then(|| Finding {
                path: PathBuf::from(RULES_DOC),
                line: i + 1,
                message: format!(
                    "the rules name no decision: write the content of {} into the rule text and drop the reference",
                    found.join(", ")
                ),
            })
        })
        .collect()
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

    #[test]
    fn a_decision_number_is_a_finding_with_its_line() {
        let text = "# Rules\n\n| 12 | SIMD not slower than its scalar. | D321, D3624 |\n| 13 | see D2764. |\n";
        let f = check_text(text);
        assert_eq!(f.len(), 2, "{f:?}");
        assert_eq!(f[0].line, 3);
        assert!(f[0].message.contains("D321, D3624"), "{}", f[0].message);
        assert_eq!(f[1].line, 4);
        assert!(f[1].message.contains("D2764"), "{}", f[1].message);
    }

    #[test]
    fn numbers_at_the_start_in_brackets_and_after_punctuation_count() {
        for line in [
            "D14 caps",
            "(D3648)",
            "rules (2026-12-14, D3648)",
            "O6b (D3405–D3407)",
            "`D3019`",
            "**D3019**",
        ] {
            assert!(!check_text(line).is_empty(), "{line}");
        }
        assert_eq!(
            decision_numbers("O6b (D3405–D3407)"),
            vec!["D3405".to_string(), "D3407".to_string()]
        );
    }

    #[test]
    fn the_marks_of_rule_40_and_other_words_pass() {
        for line in [
            "every judgement call becomes a decision with its D number",
            "the mark **Superseded by D…**; a note **amended by D…**",
            "2D arrays, RD3 or x_D3, AVX512DQ, IO6d-1, O6d",
            "D numbers are unique across the three files",
            "D",
        ] {
            assert_eq!(check_text(line), Vec::new(), "{line}");
        }
    }

    #[test]
    fn the_committed_rules_name_no_decision() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        assert_eq!(check(&root).expect("docs/rules.md"), Vec::new());
    }
}
