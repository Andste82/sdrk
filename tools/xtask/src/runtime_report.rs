//! The report of `cargo xtask check cycles` on the build with run-time detection against the
//! committed records of `main` (rule 12b, D3652). A report, never a finding: nothing here fails
//! the command or decides a status.
//!
//! Every entry of `avx2-runtime` whose cycles per sample of ours are more than
//! [`REGRESSION_SHARE`] above those of the committed records of `main` on a model (`znver3` or
//! `alderlake`) is listed with both figures. The build with run-time detection is the build most
//! users get, and its comparison is our own fixed `avx2` build (information): a change that
//! makes it slower than before, while every gate still holds, is seen here (IO9-1: the AVX2
//! paths of `stereo_encode` and `stereo_encode_rds` at `avx2-runtime` were slower than the
//! scalar that this build ran before O9).
#![allow(clippy::print_stdout)]

use std::path::Path;
use std::process::Command;

use anyhow::{Context, bail};

use crate::cycle_gate::{Model, Results, add_results};

/// The level that the report reads.
pub const LEVEL: &str = "avx2-runtime";

/// The share by which ours may be slower than on `main` on a model before the entry is
/// listed: more than 1 % (the maintainer's order of 2026-12-14).
pub const REGRESSION_SHARE: f64 = 0.01;

/// The revision whose committed records are the base of the report, unless `--main` names
/// another one.
pub const MAIN: &str = "origin/main";

/// One entry and model of `avx2-runtime` that is slower than on `main`.
#[derive(Clone, Debug, PartialEq)]
pub struct Regression {
    /// The entry.
    pub entry: String,
    /// The core model.
    pub cpu: String,
    /// Cycles per sample of ours in the committed records of `main`.
    pub main: f64,
    /// Cycles per sample of ours now.
    pub now: f64,
}

impl Regression {
    /// The change against `main`, as a share (`0.045`: 4.5 % slower).
    #[must_use]
    pub fn change(&self) -> f64 {
        self.now / self.main - 1.0
    }

    /// The line of the report.
    #[must_use]
    pub fn describe(&self) -> String {
        format!(
            "`{}` at `{LEVEL}` on `{}`: {:.2} against {:.2} cycles per sample in the records of main (+{:.1} %)",
            self.entry,
            self.cpu,
            self.now,
            self.main,
            self.change() * 100.0
        )
    }
}

/// Every entry and model of [`LEVEL`] in `now` whose cycles per sample of ours are more than
/// [`REGRESSION_SHARE`] above those of the same entry and model in `main`. Entries that one of
/// the two does not simulate are left out.
#[must_use]
pub fn regressions(now: &Results, main: &Results) -> Vec<Regression> {
    let (Some(now), Some(main)) = (now.get(LEVEL), main.get(LEVEL)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (entry, record) in now {
        let (Some(record), Some(Some(before))) = (record, main.get(entry)) else {
            continue;
        };
        let pairs: [(&Model, &Model); 2] = [
            (&record.reference, &before.reference),
            (&record.counter, &before.counter),
        ];
        for (m, b) in pairs {
            if m.cpu == b.cpu && b.ours > 0.0 && m.ours > b.ours * (1.0 + REGRESSION_SHARE) {
                out.push(Regression {
                    entry: entry.clone(),
                    cpu: m.cpu.clone(),
                    main: b.ours,
                    now: m.ours,
                });
            }
        }
    }
    out
}

/// The committed records of `main` at revision `rev` of the repository at `root`: every results
/// file of `files` (names in `benches/results/cycles`) that the revision has.
///
/// # Errors
/// `git` cannot be run, or the revision has none of the files.
#[allow(
    clippy::large_stack_frames,
    reason = "std::process::Command and the Windows file system calls are large; xtask is a host tool"
)]
pub fn main_records(root: &Path, rev: &str, files: &[String]) -> anyhow::Result<Results> {
    let mut out = Results::new();
    let mut found = 0;
    for name in files {
        let path = format!("benches/results/cycles/{name}");
        let shown = Command::new("git")
            .arg("-C")
            .arg(root)
            .args(["show", &format!("{rev}:{path}")])
            .output()
            .context("cannot run git")?;
        if !shown.status.success() {
            continue;
        }
        let text = String::from_utf8(shown.stdout).with_context(|| format!("{rev}:{path}"))?;
        add_results(Path::new(&format!("{rev}:{path}")), &text, &mut out)?;
        found += 1;
    }
    if found == 0 {
        bail!("the revision `{rev}` has no cycle results (is it fetched?)");
    }
    Ok(out)
}

/// Prints the report of `now` against `main` (from `source`, for the heading).
pub fn print(now: &Results, main: &Results, source: &str) {
    let found = regressions(now, main);
    println!(
        "check cycles: `{LEVEL}` against the committed records of main ({source}): {} entries and models more than {:.0} % slower (rule 12b, D3652; a report, never a failure)",
        found.len(),
        REGRESSION_SHARE * 100.0
    );
    for r in &found {
        println!("  slower than main: {}", r.describe());
    }
}

/// The report of `results` (the results in `dir`) against the committed records of `rev` of the
/// repository at `root`; a line saying why when the revision has no records.
///
/// # Errors
/// `dir` cannot be read.
#[allow(
    clippy::large_stack_frames,
    reason = "std::process::Command and the Windows file system calls are large; xtask is a host tool"
)]
pub fn report(root: &Path, dir: &Path, rev: &str, results: &Results) -> anyhow::Result<()> {
    let files: Vec<String> = std::fs::read_dir(dir)
        .with_context(|| format!("cannot read {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .filter(|n| Path::new(n).extension().is_some_and(|x| x == "json"))
        .collect();
    match main_records(root, rev, &files) {
        Ok(main) => print(results, &main, rev),
        Err(e) => println!(
            "check cycles: the report of `{LEVEL}` against the committed records of main (rule 12b, D3652) is not made: {e:#}"
        ),
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// The records of `avx2-runtime` with the entries `(name, ours on znver3, ours on
    /// alderlake)`.
    fn results(rows: &[(&str, f64, f64)]) -> Results {
        let entries: serde_json::Map<String, serde_json::Value> = rows
            .iter()
            .map(|&(name, r, c)| {
                let side = |cpu: &str, ours: f64| {
                    serde_json::json!({
                        "cpu": cpu,
                        "ours": {"cycles_per_sample": ours},
                        "comparison": {"cycles_per_sample": ours},
                        "ratio": 1.0
                    })
                };
                (
                    name.to_string(),
                    serde_json::json!({
                        "compared_with": "ours at avx2",
                        "comparison_kind": "own_build",
                        "reference_model": side("znver3", r),
                        "counter_model": side("alderlake", c),
                    }),
                )
            })
            .collect();
        let doc = serde_json::json!({"levels": {LEVEL: {"entries": entries}}});
        let mut out = Results::new();
        add_results(Path::new("x86_64.json"), &doc.to_string(), &mut out).unwrap();
        out
    }

    #[test]
    fn an_entry_more_than_one_percent_slower_than_main_is_listed_and_one_within_is_not() {
        let main = results(&[("a", 8.05, 8.16), ("b", 1.00, 2.00), ("c", 4.00, 4.00)]);
        // `a` +4.6 % / +14 %, `b` exactly +1 % on `znver3` and faster on `alderlake`, `c`
        // +0.9 % on both models.
        let now = results(&[("a", 8.42, 9.30), ("b", 1.01, 1.90), ("c", 4.036, 4.036)]);
        let found = regressions(&now, &main);
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(found.iter().all(|r| r.entry == "a"));
        assert_eq!(found[0].cpu, "znver3");
        assert_eq!(found[1].cpu, "alderlake");
        let line = found[0].describe();
        assert!(line.contains("8.42 against 8.05"), "{line}");
        assert!(line.contains("+4.6 %"), "{line}");
        // A regression on one model only is listed for that model.
        let now = results(&[("a", 8.05, 8.30), ("b", 1.00, 2.00), ("c", 4.0, 4.0)]);
        let found = regressions(&now, &main);
        assert_eq!(found.len(), 1);
        assert_eq!(
            (found[0].entry.as_str(), found[0].cpu.as_str()),
            ("a", "alderlake")
        );
    }

    #[test]
    fn entries_that_one_side_lacks_and_other_levels_are_left_out() {
        let main = results(&[("a", 1.0, 1.0)]);
        let now = results(&[("a", 1.0, 1.0), ("new", 9.0, 9.0)]);
        assert_eq!(regressions(&now, &main), Vec::new());
        assert_eq!(regressions(&Results::new(), &main), Vec::new());
        assert_eq!(regressions(&now, &Results::new()), Vec::new());
    }
}
