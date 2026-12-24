//! The references to old and new identifiers in the text of the repository.
//!
//! The scanner of the reference part of `cargo xtask check docs`. It finds, by line:
//! - the old identifiers, which the restructure of the documents removes: decision numbers
//!   (`D<n>`, and `d<n>` in names and anchors), open items (`I<nn>-<n>`, `IO<n><x>-<n>`,
//!   `I<WORD>-<n>`), milestone names (`M<nn>` with its point releases, and `m<nn>_<n>` in file
//!   and function names), round names (`O<n><x>`, `o<n><x>` in names, and `R<n>` as a round),
//!   the ground rules (`R<n>`, `R<n>.<m>`) and the numbered rules (`rule <n>`, also when the
//!   word ends one line and the number starts the next, after its comment or quote marks);
//! - the new identifiers, which must resolve: rules `R###`, kernel decisions `K-<kernel>-<n>`,
//!   block decisions `B-<block>-<n>`;
//! - the forms that look like an old identifier but are none by their context ([`NON_REFS`]):
//!   a Cortex-M core, a compiler flag `-O<n>`, the Airspy device, the CMA radius (in the files
//!   of the equalizer, or near a word of the radius), the register and memory operands of
//!   llvm-mca, the channel counts of golden cases, byte strings. They are returned as
//!   [`Kind::NonRef`], so that every bare `R<n>` is classified. Test data written as byte
//!   strings is no reference either.

use std::path::Path;
use std::process::Command;
use std::sync::LazyLock;

use anyhow::{Context, bail};
use regex::Regex;

/// The kind of a reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// A decision number, `D<n>` or `d<n>` in a name.
    Decision,
    /// An open item, `I<nn>-<n>`, `IO<n><x>-<n>`, `I<WORD>-<n>`.
    OpenItem,
    /// A milestone name, `M<nn>.<n>` or `m<nn>_<n>`.
    Milestone,
    /// A round name, `O<n><x>`, `o<n><x>` in a name, or `R<n>` as a round.
    Round,
    /// A ground rule of the old form, `R<n>` or `R<n>.<m>`.
    OldRule,
    /// A numbered rule of the old form, `rule <n>`.
    RuleNumber,
    /// A rule of the new form, `R###`.
    NewRule,
    /// A kernel decision, `K-<kernel>-<n>`.
    KernelDecision,
    /// A block decision, `B-<block>-<n>`.
    BlockDecision,
    /// No reference by its context; the text says which context.
    NonRef(&'static str),
}

impl Kind {
    /// Whether `check docs` rejects the kind once its references part is hard.
    #[must_use]
    pub fn is_old(self) -> bool {
        matches!(
            self,
            Kind::Decision
                | Kind::OpenItem
                | Kind::Milestone
                | Kind::Round
                | Kind::OldRule
                | Kind::RuleNumber
        )
    }

    /// A short name of the kind for reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Kind::Decision => "decision",
            Kind::OpenItem => "open-item",
            Kind::Milestone => "milestone",
            Kind::Round => "round",
            Kind::OldRule => "ground-rule",
            Kind::RuleNumber => "rule-number",
            Kind::NewRule => "R###",
            Kind::KernelDecision => "K-",
            Kind::BlockDecision => "B-",
            Kind::NonRef(why) => why,
        }
    }
}

/// The text of a byte string, for a constant: an identifier written as a byte string is no
/// reference.
#[must_use]
pub const fn text(bytes: &'static [u8]) -> &'static str {
    match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => "",
    }
}

/// The name of the radius of the constant-modulus cost in the code of the equalizer.
const CMA_RADIUS: &str = text(b"R2");

/// The files of the equalizer and its constellations, in which [`CMA_RADIUS`] names the radius
/// of the constant-modulus cost (the constant and its uses).
const CMA_FILES: [&str; 4] = [
    "crates/sdrk-core/src/kernels/constellation.rs",
    "crates/sdrk-core/src/kernels/equalize.rs",
    "crates/sdrk-kernels-simd/src/generic/equalize/eq.rs",
    "tests/golden/sdrk_golden/cases/equalize.py",
];

/// The words that make a line, or one of the three lines before it, a context of the CMA radius.
const CMA_WORDS: [&str; 4] = ["radius", "cma", "godard", "e|s|"];

/// The words of the constellations that make a line, or one of the three lines before it, a
/// context of the CMA radius when its name stands alone in backticks.
const CONSTELLATION_WORDS: [&str; 3] = ["constellation", "qam", "equaliz"];

/// How many lines before a line are its context for the CMA radius.
const CMA_LINES_BEFORE: usize = 3;

/// The Cortex-M cores whose names have the form of a milestone name.
const CORES: [&str; 4] = [text(b"M23"), text(b"M33"), text(b"M55"), text(b"M85")];

/// The llvm-mca operands that have the form of a ground rule.
const RULE_OPERANDS: [&str; 2] = [text(b"R32"), text(b"R64")];

/// The non-references by context, the names [`Kind::NonRef`] carries.
pub const NON_REFS: [&str; 7] = [
    "non-ref: Cortex-M<n>",
    "non-ref: -O<n>",
    "non-ref: Airspy device",
    "non-ref: CMA radius",
    "non-ref: llvm-mca operand",
    "non-ref: channel count m<n>_",
    "non-ref: byte string",
];

/// One reference in a line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ref {
    /// Its kind.
    pub kind: Kind,
    /// Its text as written.
    pub text: String,
    /// The byte offset in the line.
    pub col: usize,
}

fn re(pattern: &str) -> Regex {
    #[allow(clippy::unwrap_used, reason = "the patterns are constants, tested")]
    Regex::new(pattern).unwrap()
}

static DECISION: LazyLock<Regex> = LazyLock::new(|| re(r"D[0-9]+"));
static DECISION_LOWER: LazyLock<Regex> = LazyLock::new(|| re(r"d[0-9]{3,}"));
static OPEN_ITEM: LazyLock<Regex> = LazyLock::new(|| {
    re(r"I(?:[0-9]+(?:\.[0-9]+)*|O[0-9]+[a-z]?|R[0-9]+|DOC|MCU|MEM|RT|UQ|MCA|WT|HA)-[0-9]+")
});
static MILESTONE: LazyLock<Regex> = LazyLock::new(|| re(r"M[0-9]{2}(?:\.[0-9]+)*(?:-[0-9]+)?"));
static MILESTONE_LOWER: LazyLock<Regex> = LazyLock::new(|| re(r"m[0-9]{2}(?:_[0-9]+)*"));
static ROUND: LazyLock<Regex> = LazyLock::new(|| re(r"O[0-9]+[a-z]?"));
static ROUND_LOWER: LazyLock<Regex> = LazyLock::new(|| re(r"o[0-9]+[a-z]?"));
static RULE: LazyLock<Regex> = LazyLock::new(|| re(r"R[0-9]+(?:\.[0-9]+)?"));
static RULE_NUMBER: LazyLock<Regex> = LazyLock::new(|| re(r"[Rr]ules? [0-9]+[a-z]?"));
static RULE_WORD_AT_END: LazyLock<Regex> = LazyLock::new(|| re(r"[Rr]ules?$"));
static NUMBER_AT_START: LazyLock<Regex> = LazyLock::new(|| re(r"^[0-9]+[a-z]?"));
static KB_DECISION: LazyLock<Regex> = LazyLock::new(|| re(r"[KB]-[a-z][a-z0-9_]*-[0-9]+"));
static CORTEX: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)cortex[-_]m[0-9]+[a-z]*(?:/m[0-9]+[a-z]*)*"));
static CORE_AT_END: LazyLock<Regex> = LazyLock::new(|| re(r"M[0-9]+[A-Z+]*$"));
static BYTE_STRING: LazyLock<Regex> =
    LazyLock::new(|| re(r#"b"(?:[^"\\]|\\.)*"|b'(?:[^'\\]|\\.)'"#));

/// Whether the byte offset `at` of `line` lies inside a byte string (`b"…"`, `b'…'`).
#[must_use]
pub fn in_byte_string(line: &str, at: usize) -> bool {
    BYTE_STRING
        .find_iter(line)
        .any(|m| m.start() <= at && at < m.end())
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn before(line: &str, at: usize) -> Option<char> {
    line[..at].chars().next_back()
}

fn after(line: &str, at: usize) -> Option<char> {
    line[at..].chars().next()
}

/// Whether the match starts a token: no word character and no `-` before it, no letter or digit
/// after it.
fn bounded(line: &str, start: usize, end: usize, dash_ok: bool) -> bool {
    let b = before(line, start).is_none_or(|c| !is_word(c) && (dash_ok || c != '-'));
    let a = after(line, end).is_none_or(|c| !c.is_alphanumeric());
    b && a
}

/// The context of the CMA radius that `lines` give: [`Cma::Radius`] if one names the radius by
/// one of [`CMA_WORDS`], else [`Cma::Constellation`] if one names a constellation.
fn cma_context<'a>(lines: impl IntoIterator<Item = &'a str>) -> Cma {
    let mut out = Cma::None;
    for line in lines {
        let lower = line.to_ascii_lowercase();
        if CMA_WORDS.iter().any(|w| lower.contains(w)) {
            return Cma::Radius;
        }
        if CONSTELLATION_WORDS.iter().any(|w| lower.contains(w)) {
            out = Cma::Constellation;
        }
    }
    out
}

/// The context of the CMA radius of a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cma {
    /// No context: the name of the radius is a ground rule or a round.
    None,
    /// A constellation is named: the name of the radius alone in backticks is the radius.
    Constellation,
    /// The radius is named, or the file is one of the equalizer: the name of the radius is the
    /// radius.
    Radius,
}

/// The references of `line`, in the order of their offset; the context of the CMA radius is
/// the line itself.
#[must_use]
pub fn scan_line(line: &str) -> Vec<Ref> {
    scan_line_in(line, cma_context([line]))
}

/// The references of `line`, in the order of their offset; `cma` is the context of the CMA
/// radius of the line (its file, the line and the lines before).
#[must_use]
#[allow(
    clippy::large_stack_frames,
    reason = "the regex iterators are large; xtask is a host tool"
)]
pub fn scan_line_in(line: &str, cma: Cma) -> Vec<Ref> {
    let spans = |r: &Regex| -> Vec<(usize, usize)> {
        r.find_iter(line).map(|m| (m.start(), m.end())).collect()
    };
    let cortex = spans(&CORTEX);
    let bytes = spans(&BYTE_STRING);
    let inside = |s: &[(usize, usize)], at: usize| s.iter().any(|&(a, b)| a <= at && at < b);
    let mut out = Vec::new();
    let mut push = |kind: Kind, start: usize, end: usize| {
        let byte_string = inside(&bytes, start);
        let kind = if byte_string {
            Kind::NonRef(NON_REFS[6])
        } else {
            kind
        };
        out.push(Ref {
            kind,
            text: line[start..end].to_string(),
            col: start,
        });
    };
    for m in DECISION.find_iter(line) {
        if bounded(line, m.start(), m.end(), true) {
            push(Kind::Decision, m.start(), m.end());
        }
    }
    for (kind, start, end) in lower_names(line) {
        push(kind, start, end);
    }
    for m in OPEN_ITEM.find_iter(line) {
        if bounded(line, m.start(), m.end(), true) {
            push(Kind::OpenItem, m.start(), m.end());
        }
    }
    for m in MILESTONE.find_iter(line) {
        // Inside an open item (`IM…` is no item form) the milestone pattern does not start.
        if !bounded(line, m.start(), m.end(), false) {
            continue;
        }
        let kind = if inside(&cortex, m.start()) || core(line, m.start(), m.end()) {
            Kind::NonRef(NON_REFS[0])
        } else if operand(line, m.start(), m.end()) {
            Kind::NonRef(NON_REFS[4])
        } else {
            Kind::Milestone
        };
        push(kind, m.start(), m.end());
    }
    for m in MILESTONE_LOWER.find_iter(line) {
        let b = before(line, m.start()).is_none_or(|c| !c.is_alphanumeric() && c != '-');
        if !b || after(line, m.end()).is_some_and(char::is_alphanumeric) {
            continue;
        }
        let rest = &line[m.end()..];
        let kind = if inside(&cortex, m.start()) || rest.starts_with("_qemu") {
            Kind::NonRef(NON_REFS[0])
        } else if channel_count(rest) {
            Kind::NonRef(NON_REFS[5])
        } else {
            Kind::Milestone
        };
        push(kind, m.start(), m.end());
    }
    for m in ROUND.find_iter(line) {
        if before(line, m.start()) == Some('-')
            && after(line, m.end()).is_none_or(|c| !c.is_alphanumeric())
        {
            push(Kind::NonRef(NON_REFS[1]), m.start(), m.end());
        } else if bounded(line, m.start(), m.end(), false) {
            push(Kind::Round, m.start(), m.end());
        }
    }
    for m in RULE.find_iter(line) {
        if !bounded(line, m.start(), m.end(), false) {
            continue;
        }
        let digits = &line[m.start() + 1..m.end()];
        let kind = if digits.len() == 3 && digits.bytes().all(|b| b.is_ascii_digit()) {
            Kind::NewRule
        } else {
            classify_r(line, m.start(), m.end(), cma)
        };
        push(kind, m.start(), m.end());
    }
    for m in RULE_NUMBER.find_iter(line) {
        if bounded(line, m.start(), m.end(), false) {
            push(Kind::RuleNumber, m.start(), m.end());
        }
    }
    for m in KB_DECISION.find_iter(line) {
        let kind = decision_kind(m.as_str());
        if bounded(line, m.start(), m.end(), false) {
            push(kind, m.start(), m.end());
        }
    }
    out.sort_by_key(|r| r.col);
    out
}

/// A Cortex-M core with the form of a milestone name: one of [`CORES`] (at `start..end`) in a
/// list of cores that a Cortex-M core or a core of one digit starts (`Cortex-M<a>, M<b> and
/// M<cc>`, `M<a>F/M<b>/M<cc>`), in a pair of cores on a line that names Cortex, Helium or MVE
/// (`(M<cc>/M<dd>, …)`), or followed by the word machine, core or target (`the M<cc> machine`).
fn core(line: &str, start: usize, end: usize) -> bool {
    let token = &line[start..end];
    if !CORES.contains(&token) {
        return false;
    }
    let rest = &line[end..];
    if [" machine", " core", " target"]
        .iter()
        .any(|w| rest.starts_with(w))
    {
        return true;
    }
    let lower = line.to_ascii_lowercase();
    let named = ["cortex", "helium", "mve"]
        .iter()
        .any(|w| lower.contains(w));
    let paired = |t: &str| CORES.iter().any(|c| t.starts_with(c));
    if named && rest.strip_prefix('/').is_some_and(paired) {
        return true;
    }
    // Back along the list: separators and cores.
    let mut head = &line[..start];
    loop {
        let Some(h) = ["/", ", ", " and ", " or "]
            .iter()
            .find_map(|sep| head.strip_suffix(sep))
        else {
            return false;
        };
        let Some(m) = CORE_AT_END.find(h) else {
            return false;
        };
        if before(h, m.start()).is_some_and(is_word) {
            return false;
        }
        let element = m.as_str();
        let digits = element[1..].trim_end_matches(|c: char| !c.is_ascii_digit());
        if digits.len() == 1
            || h[..m.start()].to_ascii_lowercase().ends_with("cortex-")
            || named && CORES.contains(&element)
        {
            return true;
        }
        head = &h[..m.start()];
    }
}

/// The decision numbers and round names in lower case of `line`: kind and span.
fn lower_names(line: &str) -> Vec<(Kind, usize, usize)> {
    let mut out = Vec::new();
    // A decision number in lower case of three digits or more: a part of a function or file
    // name (`d<n>_judges`, `of_d<n>`), an anchor (`#…-d<n>`), or a word of four digits or more
    // (`by d<nnnn>`); a variable of three digits such as `d<nnn>` alone is none.
    for m in DECISION_LOWER.find_iter(line) {
        if name_part(line, m.start(), m.end(), true) || m.len() >= 5 && word(line, &m) {
            out.push((Kind::Decision, m.start(), m.end()));
        }
    }
    // A round name in lower case as a part of a function or file name: `_o<n><x>_`,
    // `levels_o<n><x>`, `o<n><x>_levels`; a word `o<n>` alone is none.
    for m in ROUND_LOWER.find_iter(line) {
        if name_part(line, m.start(), m.end(), false) {
            out.push((Kind::Round, m.start(), m.end()));
        }
    }
    out
}

/// Whether the match is a whole word: no letter or digit around it.
fn word(line: &str, m: &regex::Match<'_>) -> bool {
    !before(line, m.start()).is_some_and(char::is_alphanumeric)
        && !after(line, m.end()).is_some_and(char::is_alphanumeric)
}

/// Whether `start..end` is a part of a name: no letter or digit around it and `_` on one side
/// (or, with `anchor`, `-` before it).
fn name_part(line: &str, start: usize, end: usize, anchor: bool) -> bool {
    let b = before(line, start);
    let a = after(line, end);
    let alone = !b.is_some_and(char::is_alphanumeric) && !a.is_some_and(char::is_alphanumeric);
    alone && (b == Some('_') || a == Some('_') || anchor && b == Some('-'))
}

/// A kernel or a block decision by its first letter.
fn decision_kind(text: &str) -> Kind {
    if text.starts_with('K') {
        Kind::KernelDecision
    } else {
        Kind::BlockDecision
    }
}

/// `_l8_…`, `_n63_…`: the channel count and the length that follow `m<n>` in a golden case
/// name.
fn channel_count(rest: &str) -> bool {
    let mut chars = rest.chars();
    chars.next() == Some('_')
        && matches!(chars.next(), Some('l' | 'n'))
        && chars.next().is_some_and(|c| c.is_ascii_digit())
}

/// An operand of an instruction form of llvm-mca or uops.info: an operand `M<n>` or one of
/// [`RULE_OPERANDS`] in a list in parentheses of operand names of which one names a register or
/// an immediate, or one of [`RULE_OPERANDS`] alone in parentheses after an instruction name.
fn operand(line: &str, start: usize, end: usize) -> bool {
    let Some(open) = line[..start].rfind('(') else {
        return false;
    };
    let Some(close) = line[end..].find(')').map(|c| end + c) else {
        return false;
    };
    let items: Vec<&str> = line[open + 1..close].split(", ").collect();
    // A single register after an instruction form: `LEA_B_I_D8 (R<nn>)`.
    if let [one] = items[..] {
        let mnemonic = line[..open]
            .strip_suffix(' ')
            .and_then(|h| h.rsplit(' ').next())
            .unwrap_or("");
        return RULE_OPERANDS.contains(&one)
            && mnemonic.starts_with(|c: char| c.is_ascii_uppercase())
            && mnemonic
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
    }
    let name = |s: &str| {
        let letters = s.trim_end_matches(|c: char| c.is_ascii_digit());
        !letters.is_empty() && letters.chars().all(|c| c.is_ascii_uppercase())
    };
    items.len() > 1
        && items.iter().all(|s| name(s))
        && items.iter().any(|s| {
            matches!(
                s.trim_end_matches(|c: char| c.is_ascii_digit()),
                "XMM" | "YMM" | "ZMM" | "R" | "I" | "K"
            )
        })
}

/// A bare `R<n>` (or `R<n>.<m>`): an old ground rule, a round, or no reference.
fn classify_r(line: &str, start: usize, end: usize, cma: Cma) -> Kind {
    let token = &line[start..end];
    let number: u32 = token[1..]
        .split('.')
        .next()
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    let head = &line[..start];
    let rest = &line[end..];
    if RULE_OPERANDS.contains(&token) && operand(line, start, end) {
        return Kind::NonRef(NON_REFS[4]);
    }
    if head.ends_with("Airspy ") {
        return Kind::NonRef(NON_REFS[2]);
    }
    let quoted = head.ends_with('`') && rest.starts_with('`');
    if token == CMA_RADIUS && (cma == Cma::Radius || cma == Cma::Constellation && quoted) {
        return Kind::NonRef(NON_REFS[3]);
    }
    if token.contains('.') {
        return Kind::OldRule;
    }
    // Only the first two rounds are named `R<n>`; later rounds are named by topic.
    if number <= 2 && round_context(line, head, rest) {
        return Kind::Round;
    }
    Kind::OldRule
}

fn round_context(line: &str, head: &str, rest: &str) -> bool {
    let rest_lower = rest.to_ascii_lowercase();
    let head_lower = head.to_ascii_lowercase();
    // A file name (`R<n>-<topic>.md`), a heading of a round file, a link to it.
    rest.starts_with('-') && rest[1..].starts_with(|c: char| c.is_ascii_lowercase())
        || (line.starts_with("# ") && head.trim() == "#")
        || (head.ends_with('[') && rest.starts_with("](R"))
        || [" step", " round", " of the review"].iter().any(|w| {
            rest_lower.starts_with(w)
                && !rest_lower[w.len()..].starts_with(|c: char| c.is_ascii_alphabetic())
        })
        || ["round ", "rounds ", "after ", "restructure, "]
            .iter()
            .any(|w| head_lower.ends_with(w))
        || (head.trim_end().ends_with('|') && rest.trim_start().starts_with('|'))
}

/// The numbered rule that breaks across `line` and `next`: `line` ends with the word rule or
/// rules, and `next` starts with the number after its indent and its comment or quote marks
/// (`///`, `//!`, `//`, `#`, `*`, `>`). Its offset is that of the word in `line`.
#[must_use]
pub fn rule_across(line: &str, next: &str) -> Option<Ref> {
    let head = line.trim_end();
    let word = RULE_WORD_AT_END.find(head)?;
    if !bounded(head, word.start(), word.end(), false) {
        return None;
    }
    let rest = next
        .trim_start()
        .trim_start_matches(['/', '!', '#', '*', '>'])
        .trim_start();
    let number = NUMBER_AT_START.find(rest)?;
    if !bounded(rest, number.start(), number.end(), false) {
        return None;
    }
    Some(Ref {
        kind: Kind::RuleNumber,
        text: format!("{} {}", word.as_str(), number.as_str()),
        col: word.start(),
    })
}

/// The specification of the restructure of the documents, exempt until its last step deletes
/// it.
pub const SPEC: &str = text(b"docs/milestones/R2-documents.md");

/// Whether `path` (relative to the root, with `/`) is exempt from the reference check: the
/// archive, the release notes, the patches of `llvm-mca` in `assets/` (no project text) and
/// [`SPEC`].
#[must_use]
pub fn exempt_path(path: &str) -> bool {
    path.starts_with("docs/archive/")
        || path.starts_with("docs/releases/")
        || (path.starts_with("assets/")
            && Path::new(path).extension().is_some_and(|e| e == "patch"))
        || path == SPEC
}

/// The first line (1-based) of the released sections of `CHANGELOG.md`, exempt from the
/// reference check: the first `## [` heading after `## [Unreleased]`; past the end if none.
#[must_use]
pub fn changelog_released_from(text: &str) -> usize {
    text.lines()
        .enumerate()
        .find(|(_, l)| l.starts_with("## [") && !l.starts_with("## [Unreleased]"))
        .map_or(usize::MAX, |(i, _)| i + 1)
}

/// The files tracked by Git under `root`, relative, with `/`.
///
/// # Errors
/// If `git ls-files` cannot run.
pub fn tracked_files(root: &Path) -> anyhow::Result<Vec<String>> {
    let out = Command::new("git")
        .args(["ls-files", "-z"])
        .current_dir(root)
        .output()
        .context("cannot run git ls-files")?;
    if !out.status.success() {
        bail!("git ls-files failed in {}", root.display());
    }
    Ok(out
        .stdout
        .split(|&b| b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| String::from_utf8_lossy(p).into_owned())
        .collect())
}

/// The text files among `paths` under `root` with their text; files that are not UTF-8 are
/// binary and left out.
#[must_use]
pub fn read_texts(root: &Path, paths: &[String]) -> Vec<(String, String)> {
    paths
        .iter()
        .filter_map(|p| {
            let bytes = std::fs::read(root.join(p)).ok()?;
            let text = String::from_utf8(bytes).ok()?;
            Some((p.clone(), text))
        })
        .collect()
}

/// One reference found in a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    /// The file, relative to the root.
    pub path: String,
    /// The line, 1-based; 0 for the file name itself.
    pub line: usize,
    /// The reference.
    pub reference: Ref,
}

/// Every reference in the non-exempt parts of `files` (path and text), the file names
/// included (line 0).
#[must_use]
pub fn scan_files(files: &[(String, String)]) -> Vec<Found> {
    let mut out = Vec::new();
    for (path, text) in files {
        if exempt_path(path) {
            continue;
        }
        let name = path.rsplit('/').next().unwrap_or(path);
        for reference in scan_line(name) {
            out.push(Found {
                path: path.clone(),
                line: 0,
                reference,
            });
        }
        let released = if path == "CHANGELOG.md" {
            changelog_released_from(text)
        } else {
            usize::MAX
        };
        let cma_file = CMA_FILES.contains(&path.as_str());
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if i + 1 >= released {
                break;
            }
            let cma = if cma_file {
                Cma::Radius
            } else {
                let near = lines.get(i.saturating_sub(CMA_LINES_BEFORE)..=i);
                cma_context(near.unwrap_or_default().iter().copied())
            };
            let across = lines.get(i + 1).and_then(|next| rule_across(line, next));
            for reference in scan_line_in(line, cma).into_iter().chain(across) {
                out.push(Found {
                    path: path.clone(),
                    line: i + 1,
                    reference,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text of a byte string: test data written as byte strings is no reference.
    fn s(b: &'static [u8]) -> &'static str {
        std::str::from_utf8(b).unwrap_or_default()
    }

    fn kinds(line: &str) -> Vec<(Kind, String)> {
        scan_line(line)
            .into_iter()
            .map(|r| (r.kind, r.text))
            .collect()
    }

    fn one(line: &str) -> Kind {
        let found = kinds(line);
        assert_eq!(found.len(), 1, "{line}: {found:?}");
        found[0].0
    }

    #[test]
    fn the_old_identifiers_are_found() {
        assert_eq!(one(s(b"see D321.")), Kind::Decision);
        assert_eq!(one(s(b"(D3648)")), Kind::Decision);
        for item in [
            s(b"I30-2"),
            s(b"I13.1-11"),
            s(b"IO6c-5"),
            s(b"IMEM-4"),
            s(b"IUQ-2"),
            s(b"IR1-10"),
            s(b"IDOC-3"),
        ] {
            assert_eq!(one(&format!("item {item}: x")), Kind::OpenItem, "{item}");
        }
        for m in [s(b"M44"), s(b"M13.1"), s(b"M44.1.1"), s(b"M20-6")] {
            assert_eq!(one(&format!("from {m} on")), Kind::Milestone, "{m}");
        }
        for m in [
            s(b"kernels_m44_2.rs"),
            s(b"fn the_m30_composition()"),
            s(b"tests/baseline/m44_1_1/x"),
        ] {
            assert_eq!(one(m), Kind::Milestone, "{m}");
        }
        // Milestones in parentheses are no operands.
        assert!(
            kinds(s(b"(M44, M45)"))
                .iter()
                .all(|(k, _)| *k == Kind::Milestone)
        );
        assert_eq!(one(s(b"round O6b")), Kind::Round);
        assert_eq!(one(s(b"the_levels_of_o6b_measure")), Kind::Round);
        assert_eq!(one(s(b"the R7 rule")), Kind::OldRule);
        assert_eq!(one(s(b"(R4.6)")), Kind::OldRule);
        assert_eq!(
            one(s(
                b"# The layer of the crate (R2); `cargo xtask check layers` reads it."
            )),
            Kind::OldRule
        );
        assert_eq!(one(s(b"rule 12 holds")), Kind::RuleNumber);
        assert_eq!(one(s(b"rules 6a")), Kind::RuleNumber);
    }

    #[test]
    fn rounds_named_r_are_told_from_ground_rules() {
        for line in [
            s(b"Follows [R1](R1-restructure.md)"),
            s(b"# R2 \xe2\x80\x94 the restructure of the documents"),
            s(b"the R2 step 4"),
            s(b"After R2 the check rejects"),
            s(b"| R1 | IR1-10: (closed) |"),
            s(b"R1 of the review of the QAM round"),
            s(b"decided by the restructure, R1)"),
        ] {
            let found = kinds(line);
            assert!(
                found
                    .iter()
                    .any(|(k, t)| *k == Kind::Round && t.starts_with('R')),
                "{line}: {found:?}"
            );
        }
        // The ground rule headings of the milestone files are rules.
        assert_eq!(
            one(s(b"### R2 \xe2\x80\x94 Layers and dependencies")),
            Kind::OldRule
        );
        assert_eq!(one(s(b"the exact R7 rounding")), Kind::OldRule);
        assert_eq!(one(s(b"the R2 rounding")), Kind::OldRule);
        assert_eq!(one(s(b"| `q15_from_f32` | R7 |")), Kind::OldRule);
    }

    #[test]
    fn the_new_identifiers_are_found() {
        assert_eq!(one(s(b"see R001")), Kind::NewRule);
        assert_eq!(one(s(b"K-fft-1")), Kind::KernelDecision);
        assert_eq!(one(s(b"(B-fm_demod-12)")), Kind::BlockDecision);
    }

    #[test]
    fn each_non_reference_by_context_is_none() {
        let cases = [
            (s(b"Cortex-M55/M85 MVE"), NON_REFS[0]),
            (s(b"`helium` (M55/M85, small)"), NON_REFS[0]),
            (s(b"Cortex-M4, M7 and M33 with DSP"), NON_REFS[0]),
            (s(b"the FPU of M4F/M7/M33"), NON_REFS[0]),
            (s(b"Cortex-M0/M0+/M23 (no DSP)"), NON_REFS[0]),
            (s(b"on M4, M55, riscv"), NON_REFS[0]),
            (s(b"the generic M33 machine"), NON_REFS[0]),
            (s(b"build_m55_qemu"), NON_REFS[0]),
            (s(b"-O3 -fno-tree-vectorize"), NON_REFS[1]),
            (s(b"devices such as the Airspy R2 and Mini"), NON_REFS[2]),
            (s(b"The CMA radius `R2 = E|s|^4`"), NON_REFS[3]),
            (s(b"the Godard error y (|y|^2 - R2)"), NON_REFS[3]),
            (
                s(b"uops.info ZEN2 MOV (M64, R64), XOR_31 (R32, R32)"),
                NON_REFS[4],
            ),
            (
                s(b"VPMOVSXBD (YMM, M64), VPINSRW (XMM, XMM, M16, I8)"),
                NON_REFS[4],
            ),
            (
                s(b"uops.info EMR LEA_B_IS (R64), LEA_B_I_D8 (R32)"),
                NON_REFS[4],
            ),
            (
                s(b"channelizer_m16_l8_0p5_1p0 m10_n63_c32_20000"),
                NON_REFS[5],
            ),
            (s(b"for (a, pair) in [*b\"SW\", *b\"R1\"]"), NON_REFS[6]),
        ];
        for (line, why) in cases {
            let found = kinds(line);
            assert!(!found.is_empty(), "{line}");
            assert!(
                found.iter().all(|(k, _)| *k == Kind::NonRef(why)),
                "{line}: {found:?}"
            );
        }
    }

    /// The exemptions by context are narrow: the same forms in another context stay references.
    #[test]
    fn the_exemptions_by_context_do_not_reach_the_references() {
        let cases = [
            // A ground rule in the words of the CMA radius check of before.
            (
                s(b"runs the architecture checks in R2\xe2\x80\x93R6"),
                Kind::OldRule,
            ),
            (s(b"using the table in R2;"), Kind::OldRule),
            (s(b"see rule `R2`"), Kind::OldRule),
            (s(b"the layering of R2 = strict"), Kind::OldRule),
            (s(b"R2"), Kind::OldRule),
            (s(b"        const R2: f32 = 1.0;"), Kind::OldRule),
            // A pair of milestones is no pair of cores.
            (s(b"amends M19/M22"), Kind::Milestone),
            (s(b"(M13/M15: the targets)"), Kind::Milestone),
            (s(b"on main after M33 and M34"), Kind::Milestone),
            (s(b"the tests of M19, M20 and M33"), Kind::Milestone),
            (s(b"| M55 `pilot_equalize` | Cortex |"), Kind::Milestone),
            // A rule of two digits or more outside an operand list.
            (s(b"see R12 and R10 here"), Kind::OldRule),
            (s(b"R1234"), Kind::OldRule),
            (s(b"R64 and the rule (R64)"), Kind::OldRule),
        ];
        for (line, kind) in cases {
            let found = kinds(line);
            assert!(!found.is_empty(), "{line}");
            assert!(found.iter().all(|(k, _)| *k == kind), "{line}: {found:?}");
        }
    }

    /// The CMA radius by the file of the equalizer or by the lines before; a constellation alone
    /// makes only [`CMA_RADIUS`] in backticks the radius.
    #[test]
    fn the_cma_radius_needs_its_file_or_its_words_nearby() {
        let code = s(b"        const R2: f32 = 1.0;\n        R2\n");
        let prose = s(b"The CMA error.\nx\n`R2` of the cost\nx\nx\nx\nsee R2 here\n");
        let qam = s(b"the 16-QAM points\n`R2` of `Qam`\nsee R2 here\n");
        let files = vec![
            (CMA_FILES[2].to_string(), code.to_string()),
            (s(b"crates/x/src/lib.rs").to_string(), code.to_string()),
            (s(b"docs/a.md").to_string(), prose.to_string()),
            (s(b"docs/b.md").to_string(), qam.to_string()),
        ];
        let found: Vec<(String, usize, Kind)> = scan_files(&files)
            .into_iter()
            .map(|f| (f.path, f.line, f.reference.kind))
            .collect();
        let radius = Kind::NonRef(NON_REFS[3]);
        assert_eq!(
            found,
            [
                (CMA_FILES[2], 1, radius),
                (CMA_FILES[2], 2, radius),
                (s(b"crates/x/src/lib.rs"), 1, Kind::OldRule),
                (s(b"crates/x/src/lib.rs"), 2, Kind::OldRule),
                (s(b"docs/a.md"), 3, radius),
                (s(b"docs/a.md"), 7, Kind::OldRule),
                (s(b"docs/b.md"), 2, radius),
                (s(b"docs/b.md"), 3, Kind::OldRule),
            ]
            .map(|(p, l, k)| (p.to_string(), l, k))
        );
    }

    /// Decision numbers and round names in lower case, as parts of names.
    #[test]
    fn lower_case_identifiers_in_names_are_found() {
        let cases = [
            (s(b"fn d321_judges_a_pair()"), vec![Kind::Decision]),
            (
                s(b"fn the_references_of_d108_to_d111()"),
                vec![Kind::Decision, Kind::Decision],
            ),
            (s(b"l.contains(\"amended by d2764\")"), vec![Kind::Decision]),
            (
                s(b"[the close](O6e.md#the-close-d3519)"),
                vec![Kind::Round, Kind::Decision],
            ),
            (s(b"fn levels_o6b()"), vec![Kind::Round]),
            (s(b"fn o3a_levels()"), vec![Kind::Round]),
            (s(b"let d128 = u128::from(d); let d2 = x_d3;"), vec![]),
            (s(b"o1 = x, the o6b form"), vec![]),
        ];
        for (line, want) in cases {
            let got: Vec<Kind> = kinds(line).into_iter().map(|(k, _)| k).collect();
            assert_eq!(got, want, "{line}");
        }
    }

    #[test]
    fn words_that_contain_the_forms_are_no_references() {
        for line in [
            s(b"2D arrays, x_D3, AVX512DQ, LEA_B_I_D8"),
            s(b"IEEE-754, IA-32, ISO-8601"),
            s(b"the O(1) cost, o1 = x"),
            s(b"R### and K-\xe2\x80\xa6 and the rule of thumb"),
            s(b"QAM16, CQ15, Q15, R7x"),
            s(b"docs/rules.md#10-process"),
        ] {
            assert_eq!(kinds(line), Vec::new(), "{line}");
        }
    }

    #[test]
    fn the_exempt_files_and_the_released_changelog_are_not_scanned() {
        let files = vec![
            (
                s(b"docs/archive/PLAN.md").to_string(),
                s(b"D1 M01").to_string(),
            ),
            (
                s(b"docs/releases/0.1.0.md").to_string(),
                s(b"D2").to_string(),
            ),
            (
                s(b"docs/milestones/R2-documents.md").to_string(),
                s(b"D3").to_string(),
            ),
            (
                s(b"assets/llvm-mca-23.1.1-sched.patch").to_string(),
                s(b"D8 M13").to_string(),
            ),
            // Only the patches of `assets/` are exempt: its other files and a patch elsewhere
            // are scanned.
            (s(b"assets/README.md").to_string(), s(b"D9").to_string()),
            (s(b"tools/x.patch").to_string(), s(b"D10").to_string()),
            (
                s(b"CHANGELOG.md").to_string(),
                s(b"# Changelog\n## [Unreleased]\n- D5\n## [0.1.0] - 2026-11-02\n- D6\n")
                    .to_string(),
            ),
            (s(b"docs/rules.md").to_string(), s(b"D7").to_string()),
        ];
        let found = scan_files(&files);
        let texts: Vec<(&str, usize, &str)> = found
            .iter()
            .map(|f| (f.path.as_str(), f.line, f.reference.text.as_str()))
            .collect();
        assert_eq!(
            texts,
            vec![
                (s(b"assets/README.md"), 1, s(b"D9")),
                (s(b"tools/x.patch"), 1, s(b"D10")),
                (s(b"CHANGELOG.md"), 3, s(b"D5")),
                (s(b"docs/rules.md"), 1, s(b"D7"))
            ]
        );
        assert_eq!(changelog_released_from(s(b"## [Unreleased]\n")), usize::MAX);
    }

    #[test]
    fn a_numbered_rule_across_two_lines_is_found() {
        let text = s(b"/// That is the only use (see rule\n    /// 26): the core\nthe rules\n> 6a and 7\nthe rule\nof thumb\nthe rule\n2D arrays\nthe subrule\n3 here\n");
        let files = vec![(s(b"tools/x.rs").to_string(), text.to_string())];
        let found: Vec<(usize, Kind, String)> = scan_files(&files)
            .into_iter()
            .map(|f| (f.line, f.reference.kind, f.reference.text))
            .collect();
        assert_eq!(
            found,
            vec![
                (1, Kind::RuleNumber, s(b"rule 26").to_string()),
                (3, Kind::RuleNumber, s(b"rules 6a").to_string()),
            ]
        );
    }

    #[test]
    fn a_file_name_is_scanned_as_line_zero() {
        let files = vec![(
            s(b"tests/suite/tests/qam_m44_2.rs").to_string(),
            String::new(),
        )];
        let found = scan_files(&files);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].line, 0);
        assert_eq!(found[0].reference.kind, Kind::Milestone);
    }
}
