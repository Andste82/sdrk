//! The report of `cargo xtask check cycles` on the gaps of the kernels (O2 group 5, D2978, the
//! inventory of issue #203). A report, never a finding: nothing here fails the command or
//! decides a status.
//!
//! **SIMD with little gain (B of issue #203).** Every SIMD entry and level that needs more than
//! [`SIMD_SHARE`] of the cycles per sample of its own `<k>_scalar` on the reference model **or**
//! on the counter-model of the level, in the two decimals of the tables, with the share on both
//! models; a level that runs the scalar (comparison `sdrk scalar`) is marked. `simd128` is
//! in cycles like every level since round O4 (D3306). D321 fails only a SIMD path that is slower than its scalar; this report names the
//! paths that are faster by less than a fifth.
//!
//! **No foreign reference (A of issue #203).** Every kernel entry and level whose comparison is
//! our own code (`comparison_kind` not `library`), so that the measurement order (D32, D2764)
//! gives it no status, unless the foreign opponent of its `_scalar` entry judges it (check B,
//! D3720). Kernels only ([`crate::bench::is_kernel_entry`]): blocks, composites,
//! protocol coders and the workloads of own-kernel comparisons (`halfband_ref_*`) are left out.
//! `avx2-runtime` is left out as well: it is judged through the library of its `avx2` record.
#![allow(clippy::print_stdout)]

use std::collections::BTreeMap;

use crate::bench::{ComparisonKind, PLANS};
use crate::cycle_gate::{Pair, Results};

/// The share of its scalar's cycles per sample above which a
/// SIMD entry is reported (O2 group 5, the target of the round).
pub const SIMD_SHARE: f64 = 0.80;

/// The explicit SIMD paths at about 1.00 of their scalar that the maintainer's rule D3019
/// accepts (entry, level): the report names them, marked [`ACCEPTED`], because a path of its own
/// keeps the speed independent of the compiler's auto-vectorisation of the scalar; such a
/// path is preferred over a switch to the scalar and is never deleted as a duplicate. The
/// AVX2 paths of `interleave`, `interleave_cq15` and `deinterleave` and the NEON paths of
/// `stereo_matrix` and `stereo_matrix_cq15` (removed by D2971 and D2972, restored by D3020),
/// `stereo_matrix` at `avx2` (D3011), the SSE2 path of `biquad_cq15` (D3015; the one of
/// `biquad_real_q15` runs the scalar's integer code without lanes and is red under D3624, IDOC-4,
/// D3628), `mag` at
/// `avx512` and `neon` (IO2-11), `mul` at `sse2` (IO2-12) and `mul_real_q15` at `avx2` (the same
/// `vpmulhrsw` form as its scalar since D3017).
pub const EXPLICIT_FORM: [(&str, &str); 11] = [
    ("biquad_cq15", "sse2"),
    ("deinterleave", "avx2"),
    ("interleave", "avx2"),
    ("interleave_cq15", "avx2"),
    ("mag", "avx512"),
    ("mag", "neon"),
    ("mul", "sse2"),
    ("mul_real_q15", "avx2"),
    ("stereo_matrix", "avx2"),
    ("stereo_matrix", "neon"),
    ("stereo_matrix_cq15", "neon"),
];

/// The mark of an entry of [`EXPLICIT_FORM`] in the report.
pub const ACCEPTED: &str = "accepted: explicit form, compiler-independent";

/// Whether `entry` at `level` is an accepted explicit form ([`EXPLICIT_FORM`]).
#[must_use]
pub fn accepted(entry: &str, level: &str) -> bool {
    EXPLICIT_FORM.contains(&(entry, level))
}

/// The level that is left out of the inventory without a foreign reference (D2764).
const RUNTIME_LEVEL: &str = "avx2-runtime";

/// The position of `level` in the order of the plans (unknown levels last).
#[allow(
    clippy::large_stack_frames,
    reason = "the plan table is large; xtask is a host tool"
)]
fn level_order(level: &str) -> usize {
    PLANS
        .iter()
        .position(|p| p.level == level)
        .unwrap_or(PLANS.len())
}

/// Hundredths of a number, as the tables publish them.
fn hundredths(x: f64) -> i64 {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "cycles and instructions per sample are small numbers"
    )]
    let h = (x * 100.0).round() as i64;
    h
}

/// `a / b` in the two decimals of the tables (`None`: `b` rounds to zero).
fn share(a: f64, b: f64) -> Option<f64> {
    let (a, b) = (hundredths(a), hundredths(b));
    #[allow(
        clippy::cast_precision_loss,
        reason = "hundredths of cycles per sample are small numbers"
    )]
    (b != 0).then(|| a as f64 / b as f64)
}

/// One SIMD entry and level above [`SIMD_SHARE`] of its scalar.
#[derive(Clone, Debug, PartialEq)]
pub struct Share {
    /// The SIMD entry.
    pub entry: String,
    /// The level.
    pub level: String,
    /// The share of the scalar on the reference model.
    pub reference: f64,
    /// The share on the counter-model.
    pub counter: f64,
    /// The level runs the scalar (comparison `sdrk scalar`, both ratios 1.00).
    pub delegated: bool,
}

impl Share {
    /// `level share` for the report lines.
    #[must_use]
    pub fn describe(&self) -> String {
        let mut s = format!(
            "`{}` {:.2} / {:.2}",
            self.level, self.reference, self.counter
        );
        // An accepted explicit form at exactly 1.00 looks like a delegation in the records (the
        // comparison is our scalar either way); the list decides.
        if accepted(&self.entry, &self.level) {
            s.push_str(" (");
            s.push_str(ACCEPTED);
            s.push(')');
        } else if self.delegated {
            s.push_str(" (runs the scalar)");
        }
        s
    }
}

/// Every SIMD entry and level of `pairs` that needs more than [`SIMD_SHARE`] of its scalar on
/// a model, for the entries that `kernel` accepts; by level order within an entry, entries in
/// name order.
#[must_use]
pub fn simd_shares(pairs: &[Pair], kernel: &dyn Fn(&str) -> bool) -> Vec<Share> {
    let above = |x: Option<f64>| x.is_some_and(|x| x > SIMD_SHARE);
    let mut out = Vec::new();
    for p in pairs.iter().filter(|p| kernel(&p.entry)) {
        let r = share(p.simd.reference.ours, p.scalar.reference.ours);
        let c = share(p.simd.counter.ours, p.scalar.counter.ours);
        if above(r) || above(c) {
            out.push(Share {
                entry: p.entry.clone(),
                level: p.level.clone(),
                reference: r.unwrap_or(f64::NAN),
                counter: c.unwrap_or(f64::NAN),
                delegated: p.delegated(),
            });
        }
    }
    out.sort_by(|a, b| {
        (a.entry.as_str(), level_order(&a.level)).cmp(&(b.entry.as_str(), level_order(&b.level)))
    });
    out
}

/// The kernel entries (as `kernel` accepts them) whose comparison is not a foreign library, with
/// their levels in plan order; `avx2-runtime` and records without a simulation are left out, and
/// so are the SIMD entries judged against the foreign opponent of their `_scalar` entry (check B,
/// D3720).
#[must_use]
pub fn without_library(
    results: &Results,
    kernel: &dyn Fn(&str) -> bool,
) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut add = |entry: &str, level: &str, kind: Option<ComparisonKind>| {
        if level != RUNTIME_LEVEL && kernel(entry) && kind != Some(ComparisonKind::Library) {
            out.entry(entry.to_string())
                .or_default()
                .push(level.to_string());
        }
    };
    for (level, rows) in results {
        for (entry, r) in rows {
            if let Some(r) = r {
                // Judged against the foreign opponent of its `_scalar` entry (check B, D3720).
                let kind = crate::cycle_gate::scalar_opponent(results, None, level, entry, r)
                    .map_or(r.comparison_kind, |s| s.comparison_kind);
                add(entry, level, kind);
            }
        }
    }
    for levels in out.values_mut() {
        levels.sort_by_key(|l| level_order(l));
        levels.dedup();
    }
    out
}

/// Prints both reports (the `check cycles` lines of O2 group 5).
pub fn print(shares: &[Share], unreferenced: &BTreeMap<String, Vec<String>>) {
    let entries = |v: &[Share]| {
        let mut e: Vec<&str> = v.iter().map(|s| s.entry.as_str()).collect();
        e.dedup();
        e.len()
    };
    let explicit = shares
        .iter()
        .filter(|s| accepted(&s.entry, &s.level))
        .count();
    let delegated = shares
        .iter()
        .filter(|s| s.delegated && !accepted(&s.entry, &s.level))
        .count();
    println!(
        "check cycles (report, no failure): {} SIMD entries at {} levels need more than {SIMD_SHARE:.2} of the cycles per sample of their own scalar on a model ({delegated} of the levels run the scalar, {explicit} are marked `{ACCEPTED}` (D3019)); share of the scalar, reference / counter model (O2 group 5, issue #203 B)",
        entries(shares),
        shares.len(),
    );
    for group in shares.chunk_by(|a, b| a.entry == b.entry) {
        let parts: Vec<String> = group.iter().map(Share::describe).collect();
        let entry = group.first().map_or("", |s| s.entry.as_str());
        println!("  above {SIMD_SHARE:.2}: `{entry}`: {}", parts.join("; "));
    }
    println!(
        "check cycles (report, no failure): {} kernel entries at {} levels have no foreign reference, only our own code as the comparison, so no status (D32, D2764; `avx2-runtime` left out; O2 group 5, issue #203 A)",
        unreferenced.len(),
        unreferenced.values().map(Vec::len).sum::<usize>(),
    );
    for (entry, levels) in unreferenced {
        println!(
            "  no foreign reference: `{entry}`: {}",
            levels
                .iter()
                .map(|l| format!("`{l}`"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::cycle_gate::{Model, Record, pairs};
    use std::path::PathBuf;

    fn model(ours: f64, comparison: f64) -> Model {
        Model {
            cpu: "skylake".to_string(),
            ours,
            comparison,
            ratio: ours / comparison,
        }
    }

    /// A record of ours `(ref, counter)` against a comparison of `kind`.
    fn record(
        ours: (f64, f64),
        kind: ComparisonKind,
        compared_with: &str,
        other: (f64, f64),
    ) -> Record {
        Record {
            file: PathBuf::from("x86_64.json"),
            compared_with: compared_with.to_string(),
            comparison_kind: Some(kind),
            judged_against: None,
            reference: model(ours.0, other.0),
            counter: model(ours.1, other.1),
            snr: None,
        }
    }

    #[allow(clippy::unnecessary_wraps, reason = "a simulated row of `Results`")]
    fn lib(ours: (f64, f64)) -> Option<Record> {
        Some(record(ours, ComparisonKind::Library, "volk", (1.0, 1.0)))
    }

    #[allow(clippy::unnecessary_wraps, reason = "a simulated row of `Results`")]
    fn own(ours: (f64, f64)) -> Option<Record> {
        Some(record(ours, ComparisonKind::OwnScalar, "sdrk scalar", ours))
    }

    fn results(level: &str, rows: Vec<(&str, Option<Record>)>) -> Results {
        let mut r = Results::new();
        r.insert(
            level.to_string(),
            rows.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        );
        r
    }

    fn any(_: &str) -> bool {
        true
    }

    #[test]
    fn a_simd_entry_above_the_share_on_one_model_is_reported_with_both_shares() {
        let r = results(
            "avx2",
            vec![
                // 0.80 / 0.80: at the share, not above it.
                ("a", lib((0.80, 1.60))),
                ("a_scalar", lib((1.00, 2.00))),
                // Above on the counter-model only.
                ("b", lib((0.50, 0.90))),
                ("b_scalar", lib((1.00, 1.00))),
                // Faster by more than a fifth on both.
                ("c", lib((0.40, 0.40))),
                ("c_scalar", lib((1.00, 1.00))),
                // Runs the scalar.
                ("d", own((1.00, 1.00))),
                ("d_scalar", lib((1.00, 1.00))),
                // No scalar entry.
                ("e", lib((9.0, 9.0))),
            ],
        );
        let s = simd_shares(&pairs(&r), &any);
        assert_eq!(
            s.iter().map(|s| s.entry.as_str()).collect::<Vec<_>>(),
            ["b", "d"]
        );
        assert_eq!((s[0].reference, s[0].counter), (0.5, 0.9));
        assert!(!s[0].delegated);
        assert!(s[1].delegated);
        assert_eq!(s[0].describe(), "`avx2` 0.50 / 0.90");
        assert_eq!(s[1].describe(), "`avx2` 1.00 / 1.00 (runs the scalar)");
    }

    #[test]
    fn an_accepted_explicit_form_is_marked_and_a_delegation_is_not() {
        // D3019: an explicit path at about 1.00 of its scalar is reported and marked, also
        // when its record reads like a delegation (`deinterleave`); an entry that is not listed
        // and runs the scalar is marked as such (`add`).
        let r = results(
            "avx2",
            vec![
                ("interleave", lib((1.00, 1.00))),
                ("interleave_scalar", lib((1.00, 1.00))),
                ("deinterleave", own((1.00, 1.00))),
                ("deinterleave_scalar", lib((1.00, 1.00))),
                ("add", own((1.00, 1.00))),
                ("add_scalar", lib((1.00, 1.00))),
            ],
        );
        let s = simd_shares(&pairs(&r), &any);
        let d: Vec<String> = s.iter().map(Share::describe).collect();
        assert_eq!(
            d,
            [
                "`avx2` 1.00 / 1.00 (runs the scalar)",
                "`avx2` 1.00 / 1.00 (accepted: explicit form, compiler-independent)",
                "`avx2` 1.00 / 1.00 (accepted: explicit form, compiler-independent)",
            ]
        );
        assert!(accepted("stereo_matrix_cq15", "neon"));
        assert!(!accepted("stereo_matrix_cq15", "avx2"));
        // Every listed entry is a SIMD entry of the plan at a level it is measured at.
        for (entry, level) in EXPLICIT_FORM {
            let spec = crate::bench::KERNELS.iter().find(|k| k.name == entry);
            let plan = PLANS.iter().find(|p| p.level == level);
            assert!(
                spec.zip(plan).is_some_and(|(k, p)| k.family.measured_at(p)),
                "{entry} at {level}"
            );
        }
    }

    #[test]
    fn the_share_is_taken_in_the_two_decimals_of_the_tables() {
        // 0.804 / 1.00 rounds to 0.80, at the share; 0.806 rounds to 0.81, above it.
        let r = results(
            "neon",
            vec![
                ("a", lib((0.804, 0.1))),
                ("a_scalar", lib((1.0, 1.0))),
                ("b", lib((0.806, 0.1))),
                ("b_scalar", lib((1.0, 1.0))),
            ],
        );
        let s = simd_shares(&pairs(&r), &any);
        assert_eq!(s.len(), 1);
        assert_eq!((s[0].entry.as_str(), s[0].reference), ("b", 0.81));
    }

    #[test]
    fn only_kernel_entries_without_a_library_are_listed_without_avx2_runtime() {
        let mut r = results(
            "sse2",
            vec![
                ("k", own((1.0, 1.0))),
                ("k_scalar", lib((1.0, 1.0))),
                ("l", lib((1.0, 1.0))),
                ("m_block", own((1.0, 1.0))),
                ("failed", None),
            ],
        );
        r.extend(results("avx2-runtime", vec![("k", own((1.0, 1.0)))]));
        r.extend(results("neon", vec![("k", own((1.0, 1.0)))]));
        r.extend(results(
            "avx2",
            vec![(
                "k",
                Some(record(
                    (1.0, 1.0),
                    ComparisonKind::OwnBuild,
                    "ours at avx2",
                    (1.0, 1.0),
                )),
            )],
        ));
        r.extend(results(
            "simd128",
            vec![("q", own((4.0, 4.0))), ("q_scalar", own((4.0, 4.0)))],
        ));
        let kernel = |e: &str| !e.ends_with("_block");
        let u = without_library(&r, &kernel);
        let got: Vec<(&str, Vec<&str>)> = u
            .iter()
            .map(|(k, v)| (k.as_str(), v.iter().map(String::as_str).collect()))
            .collect();
        assert_eq!(
            got,
            [
                // At `sse2` the library of `k_scalar` judges `k` (check B, D3720).
                ("k", vec!["avx2", "neon"]),
                ("q", vec!["simd128"]),
                ("q_scalar", vec!["simd128"]),
            ]
        );
    }

    #[test]
    fn the_committed_results_give_both_reports() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap();
        let results = crate::cycle_gate::load(&crate::cycle_results::dir(root)).unwrap();
        let kernel = |e: &str| crate::bench::is_kernel_entry(e);
        let u = without_library(&results, &kernel);
        assert!(!u.is_empty());
        assert!(u.keys().all(|k| crate::bench::is_kernel_entry(k)), "{u:?}");
        assert!(!u.contains_key("halfband_ref_fir_decimate"));
        let s = simd_shares(&pairs(&results), &kernel);
        assert!(
            s.iter()
                .all(|s| s.reference > SIMD_SHARE || s.counter > SIMD_SHARE)
        );
        assert!(s.iter().any(|s| s.level == "simd128"));
    }
}
