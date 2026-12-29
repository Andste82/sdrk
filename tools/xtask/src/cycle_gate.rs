//! `cargo xtask check cycles`: the speed gates in simulated cycles per sample, judged on the
//! committed cycle results `benches/results/cycles/<platform>.json`, so CI enforces them
//! without running `llvm-mca`.
//!
//! **SIMD against its own scalar (R013).** A check, never a status: a violation is a
//! finding of its own and no entry of `benches/limits.json` is derived from it.
//! For every level and every entry `<k>` whose
//! results also have `<k>_scalar`, the cycles per sample of ours, compared unrounded, must
//! satisfy `cycles(<k>) <= 1.005 * cycles(<k>_scalar)` ([`SCALAR_MARGIN`]) on the reference
//! model **and** on the counter-model of the level. A kernel entry without `<k>_scalar` whose
//! record compares with `sdrk scalar` is judged against that comparison the same way (R013,
//! [`own_comparisons`]); a block entry is left out, because its comparison runs the block
//! itself, and is a finding should that comparison ever not be 1 within the margin ([`check_block_comparisons`]). A SIMD entry that runs the scalar code
//! (comparison `sdrk scalar`, both ratios 1 within the margin either way, [`within_margin`]) is a violation as well (R032,
//! R013): it passes only when its kernel is in
//! [`NOT_ACCELERATED`](crate::not_accelerated::NOT_ACCELERATED), the reviewed list of the
//! kernels without a SIMD path at any level, and a listed entry passes only where it runs the
//! scalar: a listed entry that does not at some SIMD level is a finding of its own ("remove it
//! from the list"), so a switch at some levels only never passes. A violation passes only with a
//! `cycle_waiver` on the SIMD entry and level in `benches/limits.json` that names an open issue
//! `#<n>` (R021, [`crate::issues`]); a `cycle_waiver` where the rule holds, or on an entry and level
//! without such a pair, is a finding as well, so that no waiver outlives its gap.
//!
//! **The release gate (in cycles, R010).** Every simulated entry and level is
//! judged by its entry in `benches/limits.json`: `release` needs `cycles(ours) <=
//! _limits.release × cycles(comparison)` on **both** models of the level, `dev` the same with
//! `_limits.dev`; `info` is not judged. The level `avx2-runtime` is judged like every level,
//! against the reference library (the maintainer's decision): its record holds our cycles
//! of the run-time-detection build and, as information, those of our fixed `avx2` build; the
//! library's cycles and SNR come from the `avx2` record of the entry (the same workload on the
//! same core models), from the committed results when judged results lack it. An entry whose
//! `avx2` comparison is our own scalar (no library) must be `info` there, as at `avx2`.
//! An exceedance passes only with a `waiver` that names its open issue `#<n>`
//! ([`crate::issues::waiver_problem`]); a waiver of an entry within its
//! limit, a `dev` entry within `_limits.warn` (ready for `release`) and a ratio above
//! `_limits.warn` are reported, not failed; `_limits.goal` is reported per entry. An entry
//! without a record of `limits.json` on a level that is simulated fails, and so does a
//! `release` or `dev` entry without a simulated record (except for a selection, `--partial`).
//!
//! **The accuracy (R025).** Every judged record carries the SNR of ours and of the
//! comparison against the f64 reference of the measurement binary, on the workload of the
//! cycles (`snr_db`, `cargo measure`). Ours must be at least the comparison's minus
//! [`SNR_MARGIN_DB`]; below that it passes only with an `accuracy_waiver` of the same form,
//! as the count judges it. A judged record without `snr_db` fails. Where the contract forbids
//! fused operations and the comparison fuses, an `accuracy_unfused` that names the decision admits
//! up to [`UNFUSED_MARGIN_DB`] while ours is at least [`UNFUSED_FLOOR_DB`] (R026).
//!
//! **The accuracy regression guard (R025).** Every entry and level whose SNR of ours lies more
//! than [`SNR_DROP_DB`] below the committed records of `main` (`--main`, default `origin/main`)
//! fails, unless it carries an `accuracy_waiver` that names its open issue ([`check_snr_drops`]);
//! records equal to those of `main` pass, so the guard acts on a change of the records. A record
//! that held `snr_db` on `main` and holds none now fails, as does a revision `main` whose records
//! cannot be read: the guard is never skipped.
//!
//! **The accuracy trade (R023, the maintainer's decision of 2026-11-24).** A `release` entry
//! above the release limit in cycles whose SNR is at least [`TRADE_DB`] above the comparison's
//! stays `release` with an `accuracy_trade` text that names both SNR figures: it passes while
//! the advantage holds, the comparison's SNR is below [`TRADE_SCARCE_DB`] (where accuracy is
//! scarce, typically fixed point) and its ratio stays at most [`TRADE_CAP`] on both models,
//! and fails as soon as one of them does not ("3 dB better must not mean that we may be
//! slow"). A trade on an entry within its limit is a remark.
//!
//! **The contract trade (R024, the maintainer's decision of 2026-11-27).** A `release` entry
//! above the release limit in cycles stays `release` with a `contract_trade` text only if all of
//! these hold: (a) the library, the stronger opponent, provably does less work than our contract
//! asks, and the text states what exactly (`less work:`); (b) what the extra work gains is
//! measured and stated, robustness or accuracy figures (`gain:`, with numbers); (c) the attempts
//! to make the extra work cheaper are documented (`attempts:`); (d) the ratio is at most
//! [`TRADE_CAP`] on both models, as for the accuracy trade. The gate checks the three parts of
//! the text ([`CONTRACT_TRADE_PARTS`]) and the ratio on every measurement; otherwise the entry
//! is `dev` with an open issue. A trade on an entry within its limit is a remark, and a
//! `contract_trade` beside a `waiver` or an `accuracy_trade`, or on a `dev` or `info` entry,
//! fails. With several opponents the faster one is judged, and the differences in work are
//! always stated.
//!
//! **The report of the gaps.** After the gates, a report that never fails: every SIMD entry and
//! level above 0.80 of its own scalar on a model, and every kernel entry and level without a
//! foreign reference ([`crate::gap_report`]).
//!
//! `simd128` is judged here like every level: its records are
//! `benches/results/cycles/wasm32.json`, the wasm compiled ahead of time by Cranelift and
//! simulated on the models of `avx2`.
//!
//! **The scalar entries at the SIMD levels are information (R009).** x86-64, AArch64 and wasm32
//! always have a SIMD path, so the scalar code is never what runs there: at a level that measures
//! SIMD code ([`crate::bench::simd_level`]) a scalar entry (`<kernel>_scalar`,
//! [`crate::bench::is_scalar_entry`]) against its library is measured and shown, but not judged.
//! Its entry in `benches/limits.json` must be `info` there, with the reason as its `info_reason`
//! and without an `accuracy`, `accuracy_waiver`, `accuracy_unfused` or `accuracy_trade`
//! ([`check_scalar_information`]):
//! its accuracy is judged on the proxy. The scalar code serves as the gate of the SIMD paths there
//! (R013, [`judge_scalars`], unchanged).
//!
//! **The speed on the microcontroller proxy is reported, not judged (R009).** Every code is
//! judged where it really runs: the SIMD paths against their opponents, the scalar code on the
//! SIMD machines only as the bar of R013. On the proxy `scalar-a72` (AArch64 without the
//! vectorizers on `cortex-a72` and `cortex-a76`, against the libraries built as plain scalar
//! C) a scalar entry is therefore information too, by the same rule and check, until the
//! microcontrollers have kernel variants of their own. The levels with the vectorizers off (`avx2-novec`, `neon-novec`) stay information
//! ([`crate::bench::information_level`]).
//!
//! **The accuracy of the scalar entries stays judged on the proxy (R026, the maintainer's order
//! of 2026-12-16).** Accuracy does not depend on the machine: only the speed of a scalar entry is
//! reported. On the proxy, against its opponent built as plain scalar C, an `info` scalar entry
//! whose opponent is a foreign library states `"accuracy": "judged"`, and its SNR is judged as for
//! a judged entry (`judge_accuracy_only`, R026, with its `accuracy_waiver` or `accuracy_unfused`; an
//! `accuracy_trade` held to its accuracy part), or `"accuracy": "reported"` where the opponent
//! does other work ([`check_scalar_information`]).
//!
//! **The code that runs everywhere stays judged (R009).** The entries without a SIMD backend at
//! any level ([`crate::bench::SCALAR_ENTRIES`], `squelch` and the protocol entries) are not
//! `_scalar` entries, and the scalar entries of the kernels of
//! [`NOT_ACCELERATED`](crate::not_accelerated::NOT_ACCELERATED)
//! ([`crate::not_accelerated::runs_everywhere`]) measure the code that runs at every level too:
//! they are judged at every level where they are judged today, the proxy included.
//!
//! **Fixed point at `simd128` is judged (R018).** The `Q15` and `CQ15`
//! SIMD entries at `simd128` are judged against their opponent and by R013 against their scalar
//! like at every level.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow, bail};
use serde_json::Value;

use crate::bench::{
    ComparisonKind, KERNELS, KernelSpec, LevelPlan, PLANS, Reference, SimdLevel, comparisons,
    judged_comparison, measured_level, reference_level, volk_functions_of, volk_protokernel,
    volk_protokernel_level,
};
use crate::count::{Caps, Limits, Status};
use crate::scan::Finding;

/// The comparison of a SIMD entry that runs our scalar on its level.
const OWN_SCALAR: &str = "sdrk scalar";
/// The suffix of the scalar entry of a kernel.
const SCALAR: &str = "_scalar";
/// The level with run-time detection: its record compares with our own build of
/// [`RUNTIME_LIBRARY_LEVEL`] (information), and the gate judges it against the library of that
/// level's record.
const RUNTIME_LEVEL: &str = "avx2-runtime";
/// The level whose record holds the library's cycles and SNR for [`RUNTIME_LEVEL`].
const RUNTIME_LIBRARY_LEVEL: &str = "avx2";
/// The note of an entry that the level does not measure.
const NOT_MEASURED: &str = "not simulated: not measured at";

/// How far the SNR of ours may lie below the comparison's, in dB (R025).
pub use crate::count::SNR_MARGIN_DB;
/// How far the SNR of ours may lie below that of a comparison that fuses, in dB, where the
/// contract of ours forbids fused operations (`accuracy_unfused`, R026).
pub const UNFUSED_MARGIN_DB: f64 = 2.0;
/// The least SNR of ours, in dB, with an `accuracy_unfused` (R026).
pub const UNFUSED_FLOOR_DB: f64 = 140.0;
/// The SNR advantage over the comparison, in dB, that lets a `release` entry above the release
/// limit stay `release` with an `accuracy_trade` (R023, the maintainer's decision).
pub const TRADE_DB: f64 = 3.0;
/// The highest ratio to the comparison, on each model, that an accuracy trade covers (R023,
/// the maintainer's decision: "3 dB better must not mean that we may be slow").
pub const TRADE_CAP: f64 = 1.20;
/// The comparison's SNR, in dB, below which an accuracy trade is possible (R023, the
/// maintainer's decision): above it, as for most `f32` kernels at 137 to 150 dB, a few dB more
/// accuracy have no practical effect and do not justify more cycles.
pub const TRADE_SCARCE_DB: f64 = 100.0;
/// The parts that a `contract_trade` text states (R024, the maintainer's decision): what the
/// library does less, the measured gain of the extra work (with its figures) and the attempts to
/// make it cheaper.
pub const CONTRACT_TRADE_PARTS: [&str; 3] = ["less work:", "gain:", "attempts:"];

/// The rule that makes the scalar entries information at the SIMD levels and on the
/// microcontroller proxy.
pub const SCALAR_INFORMATION_RULE: &str = "R009";

/// Whether `entry` at `level` is information by the rule [`SCALAR_INFORMATION_RULE`]: a scalar entry ([`crate::bench::is_scalar_entry`]) at a level
/// that measures SIMD code ([`crate::bench::simd_level`]), or on the microcontroller proxy
/// ([`crate::bench::proxy_level`]) unless its code runs at every level
/// ([`crate::not_accelerated::runs_everywhere`], R009). It is measured and shown, but has no
/// status against its library; at the SIMD levels it stays the scalar side of R013.
#[must_use]
pub fn scalar_information(entry: &str, level: &str) -> bool {
    crate::bench::is_scalar_entry(entry)
        && (crate::bench::simd_level(level)
            || (crate::bench::proxy_level(level)
                && !crate::not_accelerated::runs_everywhere(entry)))
}

/// The rule that keeps the accuracy of the scalar entries judged on the proxy.
pub const PROXY_ACCURACY_RULE: &str = "R026";

/// Whether the opponent of `entry` at `level` by the measurement plan ([`judged_comparison`]) is
/// a foreign library; `None` where the level does not measure the entry.
fn foreign_opponent(entry: &str, level: &str) -> Option<bool> {
    let plan = PLANS.iter().find(|p| p.level == level)?;
    let spec = KERNELS.iter().find(|s| s.name == entry)?;
    crate::bench::measured(plan, spec).then(|| !judged_comparison(plan, spec).0.kind().is_own())
}

/// The static check of the rule [`SCALAR_INFORMATION_RULE`] on `benches/limits.json`: every such scalar entry is `info`.
/// Its accuracy (R026, [`PROXY_ACCURACY_RULE`]) is judged on the proxy, where its opponent
/// is plain scalar C: there a scalar entry against a foreign library states `"accuracy":
/// "judged"` (its `accuracy_waiver`, `accuracy_unfused` or `accuracy_trade` beside it) or `"accuracy": "reported"`
/// (the opponent does other work, the `info_reason` says why), and one against our own code
/// states none. At the SIMD levels its accuracy is not judged again: no `accuracy`,
/// `accuracy_waiver`, `accuracy_unfused` or `accuracy_trade`. No other entry states `accuracy`.
#[must_use]
pub fn check_scalar_information(limits: &Limits) -> Vec<Finding> {
    let path = PathBuf::from("benches/limits.json");
    let mut out = Vec::new();
    for (entry, level, limit) in limits.iter() {
        let mut wrong = Vec::new();
        if scalar_information(entry, level) {
            if limit.status != Status::Info {
                wrong.push(format!(
                    "is `{}`: a scalar entry at a SIMD level or on the microcontroller proxy is information, its speed not judged ({SCALAR_INFORMATION_RULE}; only the code that runs at every level is judged on the proxy, R009); make it `info` with the reason as its `info_reason`",
                    status_name(limit.status)
                ));
            }
            // A `release` or `dev` entry has its accuracy judged and no `accuracy` (parse).
            let info = limit.status == Status::Info;
            if info && crate::bench::proxy_level(level) {
                match (foreign_opponent(entry, level), limit.accuracy) {
                    (Some(true), None) => wrong.push(format!(
                        "states no `accuracy`: its opponent is a foreign library, so its accuracy is judged here ({PROXY_ACCURACY_RULE}): `\"accuracy\": \"judged\"`, or `\"accuracy\": \"reported\"` where the opponent does other work and the `info_reason` says so"
                    )),
                    (Some(false), Some(_)) => wrong.push(format!(
                        "states `accuracy`, but its opponent is our own code: there is no accuracy to judge against ({PROXY_ACCURACY_RULE})"
                    )),
                    _ => {}
                }
            } else if info {
                for (field, set) in [
                    ("accuracy", limit.accuracy.is_some()),
                    ("accuracy_waiver", limit.accuracy_waiver.is_some()),
                    ("accuracy_unfused", limit.accuracy_unfused.is_some()),
                    ("accuracy_trade", limit.accuracy_trade.is_some()),
                ] {
                    if set {
                        wrong.push(format!(
                            "has an `{field}`: the accuracy of a scalar entry is judged on the microcontroller proxy `scalar-a72`, not at a SIMD level ({SCALAR_INFORMATION_RULE}, {PROXY_ACCURACY_RULE})"
                        ));
                    }
                }
            }
        } else if limit.accuracy.is_some() {
            wrong.push(format!(
                "states `accuracy`, which only a scalar entry on the microcontroller proxy does ({PROXY_ACCURACY_RULE}): the accuracy of a `release` or `dev` entry is judged anyway, and an `info` entry elsewhere is not judged"
            ));
        }
        for message in wrong {
            out.push(Finding {
                path: path.clone(),
                line: 0,
                message: format!("`{entry}` at `{level}` {message}"),
            });
        }
    }
    out
}

/// The SNR the measurement binary reports for an exact result.
pub const EXACT_DB: f64 = 999.0;

/// How far the SNR of ours may fall below the committed record of the same entry and level, in
/// dB (R025): the accuracy regression guard of `results compare` and of `check cycles`.
pub const SNR_DROP_DB: f64 = 1.0;

/// The drop of the SNR of ours from `before` to `now`, in dB, where it is more than
/// [`SNR_DROP_DB`] (R025), of a pair that [`snr_compared`] compares: an exact entry
/// ([`EXACT_DB`]) that becomes inexact drops from 999. The drop is compared in hundredths of a
/// dB, the precision of the records, so that a drop of exactly 1 dB passes.
#[must_use]
pub fn snr_drop(before: f64, now: f64) -> Option<f64> {
    let drop = before - now;
    (snr_compared(before, now) && (drop * 100.0).round() > (SNR_DROP_DB * 100.0).round())
        .then_some(drop)
}

/// Whether [`snr_drop`] compares the SNR of ours `before` and `now`: both are finite and not
/// both exact ([`EXACT_DB`]).
#[must_use]
pub fn snr_compared(before: f64, now: f64) -> bool {
    before.is_finite() && now.is_finite() && !(before >= EXACT_DB && now >= EXACT_DB)
}

/// An SNR in dB for the messages and tables: `exact` for [`EXACT_DB`], else one decimal.
#[must_use]
pub fn snr_text(db: f64) -> String {
    if db >= EXACT_DB {
        "exact".to_string()
    } else {
        format!("{db:.1}")
    }
}

/// The accuracy of a record: the SNR in dB of ours and of the comparison against the f64
/// reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Snr {
    /// Ours.
    pub ours: f64,
    /// The comparison.
    pub comparison: f64,
}

impl Snr {
    /// How far ours lies above the comparison, in dB (negative: below).
    #[must_use]
    pub fn advantage(self) -> f64 {
        self.ours - self.comparison
    }

    /// `ours X dB against Y dB of the comparison`, for the messages.
    #[must_use]
    pub fn describe(self) -> String {
        let db = |x: f64| {
            if x >= EXACT_DB {
                "exact".to_string()
            } else {
                format!("{x:.1} dB")
            }
        };
        format!(
            "SNR ours {} against {} of the comparison",
            db(self.ours),
            db(self.comparison)
        )
    }
}

/// One model of a record: the cycles per sample of ours and of the comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    /// The core model (`znver3`, ...).
    pub cpu: String,
    /// Cycles per sample of ours.
    pub ours: f64,
    /// Cycles per sample of the comparison.
    pub comparison: f64,
    /// `ours / comparison`.
    pub ratio: f64,
}

/// One simulated entry and level of the results.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// The results file it comes from.
    pub file: PathBuf,
    /// The comparison.
    pub compared_with: String,
    /// What the comparison is (`comparison_kind`; `None`: the record does not say).
    pub comparison_kind: Option<ComparisonKind>,
    /// At `avx2-runtime`: the comparison that the gate judges the record against, the library
    /// of the `avx2` record, and its kind (`judged_against`).
    pub judged_against: Option<(String, Option<ComparisonKind>)>,
    /// The reference model.
    pub reference: Model,
    /// The counter-model.
    pub counter: Model,
    /// The accuracy of both sides (`None`: the record has none).
    pub snr: Option<Snr>,
}

/// The records of the results, by level, then entry: `Some` for a simulated entry, `None` for
/// one that failed (its note says why); entries that the level does not measure are left out.
pub type Results = BTreeMap<String, BTreeMap<String, Option<Record>>>;

/// A number of the record at `path`.
fn number(v: &Value, path: &[&str]) -> Option<f64> {
    path.iter().try_fold(v, |v, k| v.get(*k))?.as_f64()
}

/// One model of a record.
fn model(r: &Value, key: &str) -> Option<Model> {
    let m = r.get(key)?;
    Some(Model {
        cpu: m.get("cpu")?.as_str()?.to_string(),
        ours: number(m, &["ours", "cycles_per_sample"])?,
        comparison: number(m, &["comparison", "cycles_per_sample"])?,
        ratio: m.get("ratio")?.as_f64()?,
    })
}

/// Adds the records of one results document (`file` names it in the messages) to `into`.
///
/// # Errors
/// Invalid JSON, a document without `levels`, a level that is already in `into` (two files
/// with one level), or a simulated record without both models.
#[allow(
    clippy::large_stack_frames,
    reason = "the Windows file system calls and the records are large; xtask is a host tool"
)]
pub fn add_results(file: &Path, text: &str, into: &mut Results) -> anyhow::Result<()> {
    let doc: Value =
        serde_json::from_str(text).with_context(|| format!("cannot parse {}", file.display()))?;
    let levels = doc
        .get("levels")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("{} has no `levels`", file.display()))?;
    for (level, l) in levels {
        if into.contains_key(level) {
            bail!("the level {level} is in two results files");
        }
        let mut records = BTreeMap::new();
        for (entry, r) in l
            .get("entries")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            if r.get("reference_model").is_none() {
                let note = r.get("note").and_then(Value::as_str).unwrap_or_default();
                if !note.starts_with(NOT_MEASURED) {
                    records.insert(entry.clone(), None);
                }
                continue;
            }
            let (Some(reference), Some(counter)) =
                (model(r, "reference_model"), model(r, "counter_model"))
            else {
                bail!(
                    "{}: `{entry}` at `{level}` has no cycles of both models",
                    file.display()
                );
            };
            let kind = |v: &Value| -> anyhow::Result<Option<ComparisonKind>> {
                match v.get("comparison_kind") {
                    None => Ok(None),
                    Some(k) => k
                        .as_str()
                        .and_then(ComparisonKind::parse)
                        .map(Some)
                        .ok_or_else(|| {
                            anyhow!(
                                "{}: `{entry}` at `{level}` has an unknown `comparison_kind` {k}",
                                file.display()
                            )
                        }),
                }
            };
            let text = |v: &Value| {
                v.get("compared_with")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string()
            };
            let judged_against = match r.get("judged_against") {
                Some(j) => Some((text(j), kind(j)?)),
                None => None,
            };
            records.insert(
                entry.clone(),
                Some(Record {
                    file: file.to_path_buf(),
                    compared_with: text(r),
                    comparison_kind: kind(r)?,
                    judged_against,
                    reference,
                    counter,
                    snr: r.get("snr_db").and_then(|v| {
                        Some(Snr {
                            ours: v.get("ours")?.as_f64()?,
                            comparison: v.get("comparison")?.as_f64()?,
                        })
                    }),
                }),
            );
        }
        into.insert(level.clone(), records);
    }
    Ok(())
}

/// The records of every `*.json` in `dir`.
///
/// # Errors
/// The directory or a file cannot be read or parsed.
#[allow(
    clippy::large_stack_frames,
    reason = "the Windows file system calls are large; xtask is a host tool"
)]
pub fn load(dir: &Path) -> anyhow::Result<Results> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("cannot read {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    files.sort();
    let mut out = Results::new();
    for f in &files {
        let text =
            std::fs::read_to_string(f).with_context(|| format!("cannot read {}", f.display()))?;
        add_results(f, &text, &mut out)?;
    }
    Ok(out)
}

/// The margin of R013: a SIMD entry may be at most this fraction above its scalar, on each
/// model, compared unrounded (`cycles(<k>) <= 1.005 * cycles(<k>_scalar)`). The same margin
/// on both sides makes a tie ([`within_margin`]), the signal that a level runs the scalar.
pub const SCALAR_MARGIN: f64 = 0.005;

/// Whether `simd` is at most [`SCALAR_MARGIN`] above `scalar`, unrounded (R013).
#[must_use]
pub fn at_most_margin_above(simd: f64, scalar: f64) -> bool {
    simd <= (1.0 + SCALAR_MARGIN) * scalar
}

/// Whether `a` and `b` tie: each at most [`SCALAR_MARGIN`] above the other, unrounded. Two
/// measurements of the same code tie; a SIMD path of its own that ties with the scalar cannot
/// be told apart from it here and brings nothing either.
#[must_use]
pub fn within_margin(a: f64, b: f64) -> bool {
    at_most_margin_above(a, b) && at_most_margin_above(b, a)
}

/// One SIMD entry and level compared with its scalar (R013).
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    /// The SIMD entry.
    pub entry: String,
    /// The level.
    pub level: String,
    /// The SIMD record.
    pub simd: Record,
    /// The record of `<entry>_scalar`; for an entry without one ([`Pair::paired`] `false`), the
    /// comparison `sdrk scalar` of the SIMD record, as the measurement binary ran it.
    pub scalar: Record,
    /// Whether the scalar side is the entry `<entry>_scalar` (`false`: the comparison of the
    /// SIMD record, R013).
    pub paired: bool,
}

/// Whether a SIMD record runs our scalar on its level: comparison `sdrk scalar` and both
/// ratios a tie with 1 ([`within_margin`]).
#[must_use]
pub fn runs_the_scalar(r: &Record) -> bool {
    r.compared_with == OWN_SCALAR
        && within_margin(r.reference.ratio, 1.0)
        && within_margin(r.counter.ratio, 1.0)
}

impl Pair {
    /// Whether the level runs our scalar: comparison `sdrk scalar`, both ratios a tie with 1; at
    /// `avx2-runtime`, whose comparison is our fixed `avx2` build, a tie with the cycles of the
    /// `_scalar` entry of that build on both models ([`within_margin`], R014).
    #[must_use]
    pub fn delegated(&self) -> bool {
        if self.level == RUNTIME_LEVEL {
            self.paired
                && within_margin(self.simd.reference.ours, self.scalar.reference.ours)
                && within_margin(self.simd.counter.ours, self.scalar.counter.ours)
        } else {
            runs_the_scalar(&self.simd)
        }
    }

    /// Whether the SIMD entry is at most [`SCALAR_MARGIN`] above its scalar on both models,
    /// unrounded.
    #[must_use]
    pub fn holds(&self) -> bool {
        at_most_margin_above(self.simd.reference.ours, self.scalar.reference.ours)
            && at_most_margin_above(self.simd.counter.ours, self.scalar.counter.ours)
    }

    /// Whether the pair passes R013 without a waiver: a level that runs the scalar passes only when
    /// `listed` (its kernel is in [`NOT_ACCELERATED`](crate::not_accelerated::NOT_ACCELERATED); the
    /// two records then measure the same code, and their difference is not judged); any other level
    /// passes when it [`holds`](Self::holds).
    #[must_use]
    pub fn passes(&self, listed: bool) -> bool {
        if self.delegated() {
            listed
        } else {
            self.holds()
        }
    }

    /// The scalar side, for the messages: `` `<entry>_scalar` ``, or the comparison of the SIMD
    /// record for an entry without one.
    #[must_use]
    pub fn scalar_name(&self) -> String {
        if self.paired {
            format!("`{}{SCALAR}`", self.entry)
        } else {
            format!(
                "its comparison `{OWN_SCALAR}` (no `{}{SCALAR}` entry)",
                self.entry
            )
        }
    }

    /// The cycles of both sides, for the messages.
    #[must_use]
    pub fn describe(&self) -> String {
        let c = |x: f64| format!("{x:.4}");
        let ratio = |a: f64, b: f64| {
            if b == 0.0 {
                "-".to_string()
            } else {
                format!("{:+.2} %", (a / b - 1.0) * 100.0)
            }
        };
        let (s, f) = (&self.simd, &self.scalar);
        format!(
            "reference model {} / {} ({}), counter-model {} / {} ({}) cycles per sample, SIMD / scalar",
            c(s.reference.ours),
            c(f.reference.ours),
            ratio(s.reference.ours, f.reference.ours),
            c(s.counter.ours),
            c(f.counter.ours),
            ratio(s.counter.ours, f.counter.ours),
        )
    }
}

/// Every simulated SIMD entry with a simulated scalar record on the same level.
#[must_use]
pub fn pairs(results: &Results) -> Vec<Pair> {
    let mut out = Vec::new();
    for (level, rows) in results {
        // The levels measure the scalar code only; R013 does not apply there.
        if !crate::bench::simd_level(level) {
            continue;
        }
        for (entry, simd) in rows {
            if entry.ends_with(SCALAR) {
                continue;
            }
            if let (Some(simd), Some(Some(scalar))) = (simd, rows.get(&format!("{entry}{SCALAR}")))
            {
                out.push(Pair {
                    entry: entry.clone(),
                    level: level.clone(),
                    simd: simd.clone(),
                    scalar: scalar.clone(),
                    paired: true,
                });
            }
        }
    }
    out
}

/// Every simulated SIMD entry without a `_scalar` entry on its level whose record compares with
/// our own scalar (`sdrk scalar`), as a [`Pair`] with that comparison as its scalar side
/// ([`Pair::paired`] `false`, R013): the same signal as for a pair. A block entry (`block`, not
/// a kernel of the library: [`crate::bench::is_block_entry`]) is left out: the measurement
/// binary runs the same block code as ours and as its comparison, so its ratio 1.00 says nothing
/// about what runs ([`check_block_comparisons`]); its kernels are judged by their own entries.
#[must_use]
pub fn own_comparisons(results: &Results, block: fn(&str) -> bool) -> Vec<Pair> {
    let mut out = Vec::new();
    for (level, rows) in results {
        if !crate::bench::simd_level(level) {
            continue;
        }
        for (entry, simd) in rows {
            let Some(simd) = simd else { continue };
            if entry.ends_with(SCALAR)
                || rows.contains_key(&format!("{entry}{SCALAR}"))
                || simd.compared_with != OWN_SCALAR
                || block(entry)
            {
                continue;
            }
            let side = |m: &Model| Model {
                cpu: m.cpu.clone(),
                ours: m.comparison,
                comparison: m.comparison,
                ratio: 1.0,
            };
            let scalar = Record {
                file: simd.file.clone(),
                compared_with: OWN_SCALAR.to_string(),
                comparison_kind: simd.comparison_kind,
                judged_against: None,
                reference: side(&simd.reference),
                counter: side(&simd.counter),
                snr: None,
            };
            out.push(Pair {
                entry: entry.clone(),
                level: level.clone(),
                simd: simd.clone(),
                scalar,
                paired: false,
            });
        }
    }
    out
}

/// R013: a block entry (`block`) compared with `sdrk scalar` at a SIMD level compares the block
/// with itself (the measurement binary runs the same code for both sides), so both ratios are
/// 1 within the margin ([`runs_the_scalar`]). A record where they are not shows that the comparison runs other code: the premise of
/// leaving the entry out of R013 ([`own_comparisons`]) no longer holds, and the entry is a
/// finding until R013 judges it (a `_scalar` entry, or a kernel entry).
#[must_use]
pub fn check_block_comparisons(results: &Results, block: fn(&str) -> bool) -> Vec<Finding> {
    let mut out = Vec::new();
    for (level, rows) in results {
        if !crate::bench::simd_level(level) {
            continue;
        }
        for (entry, r) in rows {
            let Some(r) = r else { continue };
            if !block(entry)
                || entry.ends_with(SCALAR)
                || rows.contains_key(&format!("{entry}{SCALAR}"))
                || r.compared_with != OWN_SCALAR
                || runs_the_scalar(r)
            {
                continue;
            }
            out.push(Finding {
                path: r.file.clone(),
                line: 0,
                message: format!(
                    "the block entry `{entry}` at `{level}` is compared with `{OWN_SCALAR}` at ratios {:.2} / {:.2} on {} / {}, not 1 within 0.5 %: its comparison runs other code than the block, so R013 must judge it; give it a `_scalar` entry or measure it as a kernel entry",
                    r.reference.ratio, r.counter.ratio, r.reference.cpu, r.counter.cpu
                ),
            });
        }
    }
    out
}

/// The `cycle_waiver` texts of `benches/limits.json`, by entry and level.
///
/// # Errors
/// Invalid JSON, or a `cycle_waiver` that is not a string.
pub fn cycle_waivers(limits_json: &str) -> anyhow::Result<BTreeMap<(String, String), String>> {
    let limits: Value = serde_json::from_str(limits_json).context("benches/limits.json")?;
    let mut out = BTreeMap::new();
    let Some(kernels) = limits.as_object() else {
        return Ok(out);
    };
    for (kernel, levels) in kernels.iter().filter(|(k, _)| !k.starts_with('_')) {
        let Some(levels) = levels.as_object() else {
            continue;
        };
        for (level, entry) in levels {
            if let Some(w) = entry.get("cycle_waiver") {
                let text = w.as_str().with_context(|| {
                    format!("benches/limits.json: `{kernel}.{level}.cycle_waiver` must be a string")
                })?;
                out.insert((kernel.clone(), level.clone()), text.to_string());
            }
        }
    }
    Ok(out)
}

/// The outcome of the gate of R013.
#[derive(Debug, Default)]
pub struct Outcome {
    /// Violations without a valid waiver, and stale or invalid waivers.
    pub findings: Vec<Finding>,
    /// The waived violations: the pair and the waiver text.
    pub waived: Vec<(Pair, String)>,
    /// The number of pairs judged.
    pub judged: usize,
    /// The pairs that run the scalar and whose kernel is in
    /// [`NOT_ACCELERATED`](crate::not_accelerated::NOT_ACCELERATED).
    pub not_accelerated: usize,
}

/// Judges every SIMD and scalar pair of `results` (R013), with the waivers of `limits_json`.
/// `listed` tells the SIMD entries whose kernel is in
/// [`NOT_ACCELERATED`](crate::not_accelerated::NOT_ACCELERATED)
/// ([`crate::not_accelerated::listed`]): only they may run the scalar (R013).
///
/// # Errors
/// `benches/limits.json` cannot be parsed.
#[allow(
    clippy::large_stack_frames,
    reason = "the findings and waived pairs are built in place; xtask is a host tool"
)]
pub fn judge_scalars(
    results: &Results,
    limits_json: &str,
    listed: fn(&str) -> bool,
    block: fn(&str) -> bool,
    partial: bool,
) -> anyhow::Result<Outcome> {
    let mut waivers = cycle_waivers(limits_json)?;
    let mut out = Outcome::default();
    let limits = PathBuf::from("benches/limits.json");
    for pair in pairs(results)
        .into_iter()
        .chain(own_comparisons(results, block))
    {
        let waiver = waivers.remove(&(pair.entry.clone(), pair.level.clone()));
        let listed = listed(&pair.entry);
        out.judged += 1;
        if listed && pair.delegated() {
            out.not_accelerated += 1;
        }
        match (pair.passes(listed), waiver) {
            (true, None) => {}
            (true, Some(_)) => out.findings.push(Finding {
                path: limits.clone(),
                line: 0,
                message: format!(
                    "`{}` at `{}` has a `cycle_waiver` but passes R013 ({}{}); remove the waiver",
                    pair.entry,
                    pair.level,
                    pair.describe(),
                    if listed {
                        "; its kernel is in `NOT_ACCELERATED`"
                    } else {
                        ""
                    }
                ),
            }),
            (false, None) if pair.delegated() => out.findings.push(Finding {
                path: pair.simd.file.clone(),
                line: 0,
                message: format!(
                    "`{}` at `{}` runs the scalar code ({}; {}): a SIMD entry must not run the scalar (R013, R032); write its SIMD path, or add a `cycle_waiver` naming an open issue `#<n>` to benches/limits.json; only a kernel without a SIMD path at any level belongs in `NOT_ACCELERATED` (tools/xtask/src/not_accelerated.rs); a SIMD path of its own that ties with the scalar (within 0.5 % either way on both models) cannot be told apart here and brings nothing either",
                    pair.entry,
                    pair.level,
                    if pair.level == RUNTIME_LEVEL {
                        format!(
                            "the cycles of `{}{SCALAR}` in the run-time build on both models (R014)",
                            pair.entry
                        )
                    } else {
                        format!("comparison `{OWN_SCALAR}`, both ratios 1 within 0.5 %")
                    },
                    pair.describe()
                ),
            }),
            (false, None) => out.findings.push(Finding {
                path: pair.simd.file.clone(),
                line: 0,
                message: format!(
                    "`{}` at `{}` is slower than {} in simulated cycles: {}; make the SIMD path at most 0.5 % slower on both models, or add a `cycle_waiver` naming an open issue `#<n>` to benches/limits.json (R013)",
                    pair.entry,
                    pair.level,
                    pair.scalar_name(),
                    pair.describe()
                ),
            }),
            (false, Some(text)) => {
                if let Some(problem) = crate::issues::waiver_problem(&text) {
                    out.findings.push(Finding {
                        path: limits.clone(),
                        line: 0,
                        message: format!(
                            "the `cycle_waiver` of `{}` at `{}` must name its open issue `#<n>` (R021, R033): {problem}",
                            pair.entry, pair.level
                        ),
                    });
                } else {
                    out.waived.push((pair, text));
                }
            }
        }
    }
    for ((entry, level), _) in waivers {
        // A selection (`--partial`) judges only the pairs it has.
        if partial {
            continue;
        }
        out.findings.push(Finding {
            path: limits.clone(),
            line: 0,
            message: format!(
                "`{entry}` at `{level}` has a `cycle_waiver`, but the cycle results have no simulated `{entry}` / `{entry}{SCALAR}` pair at that level, nor a record of the kernel entry `{entry}` compared with `{OWN_SCALAR}` (R013); remove the waiver"
            ),
        });
    }
    Ok(out)
}

/// R013: an entry of a kernel in
/// [`NOT_ACCELERATED`](crate::not_accelerated::NOT_ACCELERATED) (`listed`) must run the scalar
/// at every SIMD level: its record compares with our scalar (`sdrk scalar`) at 1 within the margin on
/// both models. A record that does not (another ratio, or another comparison: a kernel that
/// gets a SIMD path is usually measured against a library then) shows a SIMD path: the kernel no
/// longer belongs on the list, and a switch at some levels only never passes. The levels
/// without SIMD code (the scalar proxies) and `avx2-runtime`, whose comparison is our own
/// `avx2` build (the `avx2` record shows the code), are not read.
#[must_use]
pub fn check_not_accelerated(results: &Results, listed: fn(&str) -> bool) -> Vec<Finding> {
    let mut out = Vec::new();
    for (level, rows) in results {
        if !crate::bench::simd_level(level) {
            continue;
        }
        for (entry, r) in rows {
            let Some(r) = r else { continue };
            // `avx2-runtime` compares with our own `avx2` build: the `avx2` record shows what
            // runs there.
            if !listed(entry) || runs_the_scalar(r) || level == RUNTIME_LEVEL {
                continue;
            }
            out.push(Finding {
                path: r.file.clone(),
                line: 0,
                message: format!(
                    "`{entry}` at `{level}` does not run the scalar code (comparison `{}`, ratios {:.2} / {:.2} on {} / {}; the scalar shows as `{OWN_SCALAR}` at 1 / 1 within 0.5 %): its kernel has a SIMD path there; remove it from `NOT_ACCELERATED` (tools/xtask/src/not_accelerated.rs), so that R013 judges it like every SIMD entry",
                    r.compared_with, r.reference.ratio, r.counter.ratio, r.reference.cpu, r.counter.cpu
                ),
            });
        }
    }
    out
}

/// R013: the static check of the lists of `tools/xtask/src/not_accelerated.rs`. Every entry is a SIMD
/// entry of the benchmark table ([`crate::bench::KERNELS`], not a `_scalar` entry) and is listed
/// once; a kernel and sample type is in at most one of the lists; every kernel of
/// [`NOT_ACCELERATED`](crate::not_accelerated::NOT_ACCELERATED) states its reason and names its
/// decision ([`names_decision`]), every kernel of [`SIMD_OWED`](crate::not_accelerated::SIMD_OWED)
/// an issue (that it is open is checked by `cargo xtask check issues --online`). That a named `R###` or `K-…` is defined in its file is the check
/// of the references of `cargo xtask check docs`.
#[must_use]
pub fn check_not_accelerated_lists(
    not_accelerated: &[crate::not_accelerated::NotAccelerated],
    owed: &[crate::not_accelerated::SimdOwed],
) -> Vec<Finding> {
    let path = PathBuf::from("tools/xtask/src/not_accelerated.rs");
    let mut out = Vec::new();
    let mut finding = |message: String| {
        out.push(Finding {
            path: path.clone(),
            line: 0,
            message,
        });
    };
    let rows = not_accelerated
        .iter()
        .map(|k| (k.kernel, k.sample_type, k.entries))
        .chain(owed.iter().map(|k| (k.kernel, k.sample_type, k.entries)));
    let mut kernels = std::collections::BTreeSet::new();
    let mut entries = std::collections::BTreeSet::new();
    for (kernel, ty, list) in rows {
        if !kernels.insert((kernel, ty)) {
            finding(format!(
                "`{kernel}` `{ty}` is listed twice in `NOT_ACCELERATED` and `SIMD_OWED`"
            ));
        }
        if !["f32", "Q15", "C32", "CQ15"].contains(&ty) {
            finding(format!("`{kernel}` has the unknown sample type `{ty}`"));
        }
        for &entry in list {
            if !entries.insert(entry) {
                finding(format!("the entry `{entry}` is listed twice"));
            }
            let simd = crate::bench::KERNELS
                .iter()
                .any(|s| s.name == entry && !s.family.is_scalar_entry());
            if !simd {
                finding(format!(
                    "the entry `{entry}` of `{kernel}` `{ty}` is not a SIMD entry of the benchmark table (tools/xtask/src/bench.rs)"
                ));
            }
        }
    }
    for k in not_accelerated {
        for message in scalar_entry_findings(k) {
            finding(message);
        }
        if k.reason.trim().is_empty() {
            finding(format!(
                "`{}` `{}` in `NOT_ACCELERATED` states no reason",
                k.kernel, k.sample_type
            ));
        }
        if !names_decision(k.kernel, k.decision) {
            finding(format!(
                "`{}` `{}` in `NOT_ACCELERATED` names `{}`, which is neither a rule `R###` nor a decision `K-<kernel>-<n>` of the kernel",
                k.kernel, k.sample_type, k.decision
            ));
        }
    }
    for k in owed {
        if k.issue == 0 {
            finding(format!(
                "`{}` `{}` in `SIMD_OWED` names no issue: `issue` is the number `n` of its open issue `#<n>` (R021)",
                k.kernel, k.sample_type
            ));
        }
    }
    out
}

/// Whether `decision` is one rule `R###` or one kernel decision `K-<name>-<n>` whose `<name>` is
/// `kernel` or the family it belongs to (`K-dc_block-3` for `dc_block_real`, whose decisions
/// `docs/kernels/dc_block.md` holds).
#[must_use]
pub fn names_decision(kernel: &str, decision: &str) -> bool {
    let refs = crate::refs::scan_line(decision);
    let [r] = refs.as_slice() else {
        return false;
    };
    if r.text != decision {
        return false;
    }
    match r.kind {
        crate::refs::Kind::NewRule => true,
        crate::refs::Kind::KernelDecision => {
            let name = &decision[2..decision.rfind('-').unwrap_or(decision.len())];
            kernel == name || kernel.starts_with(&format!("{name}_"))
        }
        _ => false,
    }
}

/// The findings of the scalar entries of `k` (R009): each a scalar entry of the benchmark table,
/// and every `<entry>_scalar` of a listed SIMD entry among them, so that the proxy cannot judge or
/// report one by a list that is out of step.
fn scalar_entry_findings(k: &crate::not_accelerated::NotAccelerated) -> Vec<String> {
    let mut out = Vec::new();
    for &entry in k.scalar_entries {
        if !crate::bench::is_scalar_entry(entry) {
            out.push(format!(
                "the scalar entry `{entry}` of `{}` `{}` is not a scalar entry of the benchmark table (tools/xtask/src/bench.rs)",
                k.kernel, k.sample_type
            ));
        }
    }
    for &entry in k.entries {
        let scalar = format!("{entry}{SCALAR}");
        if crate::bench::is_scalar_entry(&scalar) && !k.scalar_entries.contains(&&*scalar) {
            out.push(format!(
                "`{}` `{}` lists the SIMD entry `{entry}` but not its scalar entry `{scalar}` in `scalar_entries`",
                k.kernel, k.sample_type
            ));
        }
    }
    out
}

/// The verdict of one entry and level under the release gate.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// Within its limit on both models.
    Pass,
    /// Within its limit, with remarks (a waiver no longer needed, a `dev` entry ready for
    /// `release`, a ratio above `_limits.warn`).
    Warn(String),
    /// Above its limit on a model, with a waiver.
    Waived(String),
    /// A `release` entry above the release limit, at most [`TRADE_CAP`] of its comparison on
    /// both models and at least [`TRADE_DB`] more accurate, with an `accuracy_trade` (R023), or
    /// with a complete `contract_trade` (R024).
    Traded(String),
    /// Above its limit without a waiver, a waiver that names no open issue, or no entry
    /// in `benches/limits.json`.
    Fail(String),
    /// `info`: not judged.
    Info,
}

/// The two ratios with as many decimals as it takes to show the one above `cap`.
fn ratios(r: &Record, cap: f64) -> String {
    let show = |x: f64| {
        let digits = (2..6)
            .find(|d| {
                format!("{x:.d$}", d = *d)
                    .parse::<f64>()
                    .is_ok_and(|v| (v > cap) == (x > cap))
            })
            .unwrap_or(6);
        format!("{x:.digits$}")
    };
    format!(
        "{} / {} ({} / {} cycles per sample on {} / {})",
        show(r.reference.ratio),
        show(r.counter.ratio),
        format_args!("{:.2} vs {:.2}", r.reference.ours, r.reference.comparison),
        format_args!("{:.2} vs {:.2}", r.counter.ours, r.counter.comparison),
        r.reference.cpu,
        r.counter.cpu,
    )
}

/// Whether a waiver text is valid: it names its open issue `#<n>` (R021,
/// [`crate::issues::waiver_problem`]); `Err` says what is wrong.
fn valid_waiver(text: &str) -> Result<(), String> {
    crate::issues::waiver_problem(text).map_or(Ok(()), Err)
}

/// The kinds of a `slower_because` text (the maintainer's order of 2026-11-28, R017): we do
/// work the library does not (the NaN rule, exact rounding, block floating point), we are more
/// accurate (a measured SNR gain), or more robust (a measured behaviour gain).
pub const SLOWER_KINDS: [&str; 3] = ["more work", "more accurate", "more robust"];

/// Whether a `slower_because` text has the form `<kind>: <text>` (a colon and a space) with a kind of
/// [`SLOWER_KINDS`] and a text that is not empty. `Err` says what is wrong.
///
/// # Errors
/// The kind is not one of [`SLOWER_KINDS`], or the text after it is empty.
pub fn valid_slower_because(text: &str) -> Result<(), String> {
    // The separator of the cycle page as well (`benches/cycles_page.py`): colon, space.
    let Some((kind, rest)) = text.split_once(": ") else {
        return Err(format!(
            "a `slower_because` has the form `<kind>: <text>` with the kind one of {}",
            SLOWER_KINDS.map(|k| format!("`{k}`")).join(", ")
        ));
    };
    if !SLOWER_KINDS.contains(&kind) {
        return Err(format!(
            "the kind `{kind}` of a `slower_because` is not one of {}",
            SLOWER_KINDS.map(|k| format!("`{k}`")).join(", ")
        ));
    }
    if rest.trim().is_empty() {
        return Err(format!(
            "the text of the `slower_because` of kind `{kind}` is empty"
        ));
    }
    Ok(())
}

/// Whether `limit` states why the entry may be above `_limits.release` on a model (R017): a
/// `slower_because`, an `accuracy_trade`, a `contract_trade`, a `waiver` or an
/// `accuracy_waiver`.
#[must_use]
pub fn stated(limit: &crate::count::Limit) -> bool {
    limit.slower_because.is_some()
        || limit.accuracy_trade.is_some()
        || limit.contract_trade.is_some()
        || limit.waiver.is_some()
        || limit.accuracy_waiver.is_some()
}

/// The `slower_because` of `limit` against its other fields (R017): only on a `release` or
/// `dev` entry, not beside a `waiver`, an `accuracy_trade` or a `contract_trade` (those state
/// the reason already), and of the form of [`valid_slower_because`]. `Err` is the message.
///
/// # Errors
/// One of the rules above does not hold.
pub fn check_slower_because(limit: &crate::count::Limit) -> Result<(), String> {
    let Some(t) = &limit.slower_because else {
        return Ok(());
    };
    if limit.status == Status::Info {
        return Err(format!(
            "a `slower_because` is only for a `release` or `dev` entry against a library, not for an `info` entry (R017; slower because: {t})"
        ));
    }
    if limit.waiver.is_some() || limit.accuracy_trade.is_some() || limit.contract_trade.is_some() {
        return Err(format!(
            "an entry has one of `slower_because`, `waiver`, `accuracy_trade` and `contract_trade`, not several: a reason goes into `slower_because` or a trade, no reason into a `waiver` (R017; slower because: {t})"
        ));
    }
    valid_slower_because(t).map_err(|why| format!("{why} (R017; slower because: {t})"))
}

/// Whether a `contract_trade` text states the three parts of R024 ([`CONTRACT_TRADE_PARTS`]):
/// `less work:`, `gain:` with at least one measured figure, and `attempts:`, each with a text of
/// its own. `Err` names what is missing.
fn valid_contract_trade(text: &str) -> Result<(), String> {
    let lower = text.to_lowercase();
    let mut at: Vec<(usize, &str)> = Vec::new();
    let mut missing = Vec::new();
    for part in CONTRACT_TRADE_PARTS {
        match lower.find(part) {
            Some(i) => at.push((i, part)),
            None => missing.push(format!("`{part}`")),
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "the contract trade must state what the library does less (`less work:`), the measured gain (`gain:`) and the attempts to make the extra work cheaper (`attempts:`); missing: {}",
            missing.join(", ")
        ));
    }
    at.sort_unstable();
    for (k, &(i, part)) in at.iter().enumerate() {
        let end = at.get(k + 1).map_or(lower.len(), |&(j, _)| j);
        let body = lower.get(i + part.len()..end).unwrap_or("");
        let body =
            body.trim_matches(|c: char| c.is_whitespace() || c == ';' || c == ',' || c == '.');
        if body.is_empty() {
            return Err(format!("the part `{part}` of the contract trade is empty"));
        }
        if part == "gain:" && !body.chars().any(|c| c.is_ascii_digit()) {
            return Err(
                "the part `gain:` of the contract trade names no measured figure (robustness or accuracy numbers)"
                    .into(),
            );
        }
    }
    Ok(())
}

/// Whether an `accuracy_unfused` admits the accuracy `snr` (R026): ours is at least
/// [`UNFUSED_FLOOR_DB`] and at most [`UNFUSED_MARGIN_DB`] below the comparison. `Err` says what does
/// not hold. That its text names the decision of the kernel is checked by [`Limits::parse`].
fn valid_unfused(snr: &Snr) -> Result<(), String> {
    if snr.ours < UNFUSED_FLOOR_DB {
        return Err(format!("ours is below {UNFUSED_FLOOR_DB:.0} dB"));
    }
    if -snr.advantage() > UNFUSED_MARGIN_DB {
        return Err(format!(
            "ours is more than {UNFUSED_MARGIN_DB:.0} dB below the comparison"
        ));
    }
    Ok(())
}

/// The accuracy part of a judgement (R025, R026): ours at most [`SNR_MARGIN_DB`] below the
/// comparison, else a valid `accuracy_unfused` ([`valid_unfused`]) or a valid `accuracy_waiver`
/// ([`valid_waiver`]).
fn judge_accuracy(
    limit: &crate::count::Limit,
    r: &Record,
    failing: &mut Vec<String>,
    waived: &mut Vec<String>,
    notes: &mut Vec<String>,
) {
    let Some(snr) = r.snr else {
        failing.push(
            "the record has no accuracy (`snr_db`); measure it again with `cargo measure` (R025)"
                .into(),
        );
        return;
    };
    if -snr.advantage() > SNR_MARGIN_DB {
        let text = format!(
            "the accuracy is more than {SNR_MARGIN_DB:.0} dB below the comparison: {} (R025)",
            snr.describe()
        );
        let text = match &limit.accuracy_unfused {
            None => text,
            Some(u) => match valid_unfused(&snr) {
                Ok(()) => {
                    notes.push(format!(
                        "{text}, admitted because the contract forbids fused operations (R026; accuracy unfused: {u})"
                    ));
                    return;
                }
                Err(why) => format!("{text}; the `accuracy_unfused` does not hold: {why} (R026)"),
            },
        };
        match &limit.accuracy_waiver {
            None => failing.push(text),
            Some(w) => match valid_waiver(w) {
                Ok(()) => waived.push(format!("{text} (accuracy waiver: {w})")),
                Err(why) => {
                    failing.push(format!("{text}; the accuracy waiver is not valid: {why}"));
                }
            },
        }
        return;
    }
    if let Some(u) = &limit.accuracy_unfused {
        notes.push(format!(
            "the accuracy is within {SNR_MARGIN_DB:.0} dB of the comparison ({}): the `accuracy_unfused` is no longer needed ({u})",
            snr.describe()
        ));
    }
    if let Some(w) = &limit.accuracy_waiver {
        notes.push(format!(
            "the accuracy is within {SNR_MARGIN_DB:.0} dB of the comparison ({}): the accuracy waiver is no longer needed ({w})",
            snr.describe()
        ));
    }
}

/// Why the judged comparison of `r` is not a foreign library (R006): it is our own
/// code, or the record does not say what it is. `None` for a library.
fn own_comparison(r: &Record) -> Option<String> {
    match r.comparison_kind {
        Some(ComparisonKind::Library) => None,
        Some(kind) => Some(format!(
            "the comparison `{}` is `{}`",
            r.compared_with,
            kind.name()
        )),
        None => Some(format!(
            "the record does not say what its comparison `{}` is (no `comparison_kind`)",
            r.compared_with
        )),
    }
}

/// Judges one simulated entry and level by its limit (`None`: not listed): the cycles against
/// the cap of its status, the accuracy (R025) and an accuracy trade (R023). At `avx2-runtime`
/// `r` is the record against the library ([`against_library`]).
#[must_use]
#[allow(
    clippy::too_many_lines,
    clippy::large_stack_frames,
    reason = "one judgement with its three parts, in the order of the messages; the texts are built in place"
)]
pub fn judge_record(caps: &Caps, limit: Option<&crate::count::Limit>, r: &Record) -> Verdict {
    let Some(limit) = limit else {
        return Verdict::Fail("no entry in benches/limits.json".into());
    };
    if let Some(t) = &limit.accuracy_trade {
        if limit.status != Status::Release
            && !(limit.status == Status::Info && limit.accuracy_judged())
        {
            return Verdict::Fail(format!(
                "an `accuracy_trade` is only for a `release` entry against a comparison or an `info` entry with its accuracy judged (R026), not for a `{}` entry (accuracy trade: {t})",
                status_name(limit.status)
            ));
        }
        if limit.waiver.is_some() {
            return Verdict::Fail(format!(
                "an entry has a `waiver` or an `accuracy_trade`, not both (accuracy trade: {t})"
            ));
        }
    }
    if let Some(t) = &limit.contract_trade {
        if limit.status != Status::Release {
            return Verdict::Fail(format!(
                "a `contract_trade` is only for a `release` entry against a library, not for a `{}` entry (R024; contract trade: {t})",
                status_name(limit.status)
            ));
        }
        if limit.waiver.is_some() || limit.accuracy_trade.is_some() {
            return Verdict::Fail(format!(
                "an entry has one of `waiver`, `accuracy_trade` and `contract_trade`, not several (R024; contract trade: {t})"
            ));
        }
    }
    if let Err(why) = check_slower_because(limit) {
        return Verdict::Fail(why);
    }
    let cap = match limit.status {
        Status::Info if limit.accuracy_judged() => {
            return judge_accuracy_only(limit, r);
        }
        Status::Info => return Verdict::Info,
        Status::Release => caps.release,
        Status::Dev => caps.dev,
    };
    let status = status_name(limit.status);
    if let Some(why) = own_comparison(r) {
        return Verdict::Fail(format!(
            "{status} judged against our own code (R006): {why}; the entry is `info` (judged by its efficiency) until a foreign library is its comparison"
        ));
    }
    let worst = r.reference.ratio.max(r.counter.ratio);
    let against = format!("`{}`", r.compared_with);
    let (mut failing, mut waived, mut traded, mut notes) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    if worst > cap {
        let text = format!(
            "ours / {against} {} exceeds the {status} limit of {cap:.2}x on a model",
            ratios(r, cap)
        );
        match (&limit.contract_trade, &limit.accuracy_trade, &limit.waiver) {
            (Some(t), ..) => {
                if worst > TRADE_CAP {
                    failing.push(format!(
                        "{text}; the contract trade holds only up to {TRADE_CAP:.2}x on both models: {}; the entry is `dev` with an open issue (R024; contract trade: {t})",
                        ratios(r, TRADE_CAP)
                    ));
                } else if let Err(why) = valid_contract_trade(t) {
                    failing.push(format!("{text}; {why} (R024; contract trade: {t})"));
                } else {
                    traded.push(format!(
                        "{text}, traded for the contract (R024; contract trade: {t})"
                    ));
                }
            }
            (None, Some(t), _) => {
                let advantage = r.snr.map(Snr::advantage);
                if worst > TRADE_CAP {
                    failing.push(format!(
                        "{text}; the accuracy trade holds only up to {TRADE_CAP:.2}x on both models: {} (R023; accuracy trade: {t})",
                        ratios(r, TRADE_CAP)
                    ));
                } else if r.snr.is_some_and(|s| s.comparison >= TRADE_SCARCE_DB) {
                    failing.push(format!(
                        "{text}; the accuracy trade needs a comparison below {TRADE_SCARCE_DB:.0} dB, where accuracy is scarce: {} (R023; accuracy trade: {t})",
                        r.snr.map(Snr::describe).unwrap_or_default()
                    ));
                } else if advantage.is_none_or(|a| a < TRADE_DB) {
                    failing.push(format!(
                        "{text}; the accuracy trade needs an SNR at least {TRADE_DB:.0} dB above the comparison: {} (R023; accuracy trade: {t})",
                        r.snr.map_or_else(|| "no accuracy in the record".to_string(), Snr::describe)
                    ));
                } else {
                    traded.push(format!(
                        "{text}, traded for the accuracy: {} (R023; accuracy trade: {t})",
                        r.snr.map(Snr::describe).unwrap_or_default()
                    ));
                }
            }
            (None, None, None) => match &limit.slower_because {
                Some(t) => failing.push(format!(
                    "{text}; a `slower_because` states a reason, it keeps no entry above its limit (R017; slower because: {t})"
                )),
                None => failing.push(text),
            },
            (None, None, Some(w)) => match (
                crate::count::waiver_above_cap(caps, limit.status, worst, w),
                valid_waiver(w),
            ) {
                (Err(why), _) => failing.push(format!("{text}; {why} (waiver: {w})")),
                (Ok(()), Ok(())) => waived.push(format!("{text} (waiver: {w})")),
                (Ok(()), Err(why)) => failing.push(format!(
                    "{text}; the waiver is not valid: {why} (waiver: {w})"
                )),
            },
        }
    } else {
        if worst > caps.release && !stated(limit) {
            failing.push(format!(
                "ours / {against} {} is above {:.2}x on a model without a reason (`slower_because`, `accuracy_trade`, `contract_trade`) or a `waiver` that says why and names the open issue (R017)",
                ratios(r, caps.release),
                caps.release
            ));
        }
        if let Some(t) = &limit.slower_because
            && worst <= caps.release
        {
            notes.push(format!(
                "{} is within {:.2}x: the `slower_because` is no longer needed ({t})",
                ratios(r, caps.release),
                caps.release
            ));
        }
        // A `dev` entry between 1.10 and its limit keeps its waiver: it says why it is slower
        // (R017).
        if let Some(w) = &limit.waiver
            && worst <= caps.release
        {
            notes.push(format!(
                "{} is within the {status} limit of {cap:.2}x: the waiver is no longer needed ({w})",
                ratios(r, cap)
            ));
        }
        if let Some(t) = &limit.accuracy_trade {
            notes.push(format!(
                "{} is within the {status} limit of {cap:.2}x: the accuracy trade is no longer needed ({t})",
                ratios(r, cap)
            ));
        }
        if let Some(t) = &limit.contract_trade {
            notes.push(format!(
                "{} is within the {status} limit of {cap:.2}x: the contract trade is no longer needed ({t})",
                ratios(r, cap)
            ));
        }
        if limit.status == Status::Dev && worst <= caps.warn {
            notes.push(format!(
                "{}: ready to be promoted from dev to release (release limit {:.2}x)",
                ratios(r, caps.warn),
                caps.release
            ));
        } else if worst > caps.warn {
            notes.push(format!(
                "{} is above {:.2}x ({status} limit {cap:.2}x)",
                ratios(r, caps.warn),
                caps.warn
            ));
        }
    }
    judge_accuracy(limit, r, &mut failing, &mut waived, &mut notes);
    verdict_of(failing, waived, traded, &notes)
}

/// The verdict of the parts of a judgement: failed if one part fails (the others named after
/// it), else waived, else traded, else passed with or without remarks.
fn verdict_of(
    mut failing: Vec<String>,
    mut waived: Vec<String>,
    traded: Vec<String>,
    notes: &[String],
) -> Verdict {
    if !failing.is_empty() {
        failing.extend(traded);
        failing.extend(waived);
        return Verdict::Fail(failing.join("; "));
    }
    if !waived.is_empty() {
        waived.extend(traded);
        return Verdict::Waived(waived.join("; "));
    }
    if !traded.is_empty() {
        return Verdict::Traded(traded.join("; "));
    }
    if notes.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Warn(notes.join("; "))
    }
}

/// Judges the accuracy of an `info` entry with `"accuracy": "judged"` (R026, the maintainer's
/// order of 2026-12-16): its cycles are reported, not judged (R009), its SNR is judged against
/// its foreign opponent as for every judged entry (R026, [`judge_accuracy`], with its
/// `accuracy_waiver`). An `accuracy_trade` there says that the entry keeps a slower form for its
/// accuracy: the gate holds its accuracy part (at least [`TRADE_DB`] above an opponent below
/// [`TRADE_SCARCE_DB`]), not its ratio.
fn judge_accuracy_only(limit: &crate::count::Limit, r: &Record) -> Verdict {
    if let Some(why) = own_comparison(r) {
        return Verdict::Fail(format!(
            "its accuracy is judged (`\"accuracy\": \"judged\"`, R026) but {why}: the accuracy is judged against a foreign opponent only"
        ));
    }
    let (mut failing, mut waived, mut traded, mut notes) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    if let Some(t) = &limit.accuracy_trade {
        let against = format!(
            "ours / `{}` {} (the cycles reported, not judged, R009)",
            r.compared_with,
            ratios(r, TRADE_CAP)
        );
        match r.snr {
            // `judge_accuracy` reports the missing accuracy.
            None => {}
            Some(snr) if snr.comparison >= TRADE_SCARCE_DB => failing.push(format!(
                "{against}; the accuracy trade needs a comparison below {TRADE_SCARCE_DB:.0} dB, where accuracy is scarce: {} (R023, R026; accuracy trade: {t})",
                snr.describe()
            )),
            Some(snr) if snr.advantage() < TRADE_DB => failing.push(format!(
                "{against}; the accuracy trade needs an SNR at least {TRADE_DB:.0} dB above the comparison: {} (R023, R026; accuracy trade: {t})",
                snr.describe()
            )),
            Some(snr) => traded.push(format!(
                "{against}, traded for the accuracy: {} (R023, R026; accuracy trade: {t})",
                snr.describe()
            )),
        }
    }
    judge_accuracy(limit, r, &mut failing, &mut waived, &mut notes);
    verdict_of(failing, waived, traded, &notes)
}

/// `release`, `dev` or `info`.
fn status_name(status: Status) -> &'static str {
    match status {
        Status::Release => "release",
        Status::Dev => "dev",
        Status::Info => "info",
    }
}

/// The outcome of the release gate.
#[derive(Debug, Default)]
pub struct Gate {
    /// Exceedances without a waiver, waivers that name no open issue, entries without a limit
    /// and listed entries without a simulated record.
    pub findings: Vec<Finding>,
    /// The waived exceedances: `entry level: text`.
    pub waived: Vec<String>,
    /// The accuracy trades (R023) and contract trades (R024) that hold: `entry level: text`.
    pub traded: Vec<String>,
    /// The remarks: `entry level: text`.
    pub warnings: Vec<String>,
    /// The number of entries and levels judged (`info` excluded).
    pub judged: usize,
    /// How many of them are at or below `_limits.goal` on both models.
    pub goal: usize,
    /// The number of `info` entries and levels whose accuracy alone is judged (R026), not
    /// counted in [`Gate::judged`].
    pub accuracy_only: usize,
}

/// The record of `avx2-runtime` against the reference library: our cycles and SNR of the
/// run-time-detection build `rt`, the library's of the `avx2` record `avx2` of the same entry
/// (the same workload on the same core models). The comparison of `rt` with our fixed `avx2`
/// build is information and is not used.
///
/// # Errors
/// The two records are simulated on other core models.
pub fn against_library(rt: &Record, avx2: &Record) -> Result<Record, String> {
    with_comparison_of(rt, avx2).map_err(|(lib, ours)| {
        format!(
            "the `{RUNTIME_LIBRARY_LEVEL}` record with the library's cycles is simulated on `{lib}`, the `{RUNTIME_LEVEL}` record on `{ours}`"
        )
    })
}

/// The record of a SIMD entry `simd` against the foreign opponent of its `_scalar` entry at the
/// same level (check B, R007): our cycles and SNR of `simd`, the opponent's of `scalar`, the
/// record of `<entry>_scalar`, whose comparison the measurement binary of the level runs on the
/// same workload as for the SIMD entry. The comparison of `simd` with our own scalar is the
/// side of R013 and is not used here.
///
/// # Errors
/// The two records are simulated on other core models.
pub fn against_scalar_opponent(simd: &Record, scalar: &Record) -> Result<Record, String> {
    with_comparison_of(simd, scalar).map_err(|(lib, ours)| {
        format!(
            "the `_scalar` record with the opponent's cycles is simulated on `{lib}`, the SIMD record on `{ours}`"
        )
    })
}

/// `ours`'s side with the comparison of `lib` (its name, kind, cycles and SNR); `Err` with the
/// two CPUs where the models differ.
fn with_comparison_of(ours: &Record, lib: &Record) -> Result<Record, (String, String)> {
    let model = |o: &Model, l: &Model| {
        if o.cpu == l.cpu {
            Ok(Model {
                cpu: o.cpu.clone(),
                ours: o.ours,
                comparison: l.comparison,
                ratio: o.ours / l.comparison,
            })
        } else {
            Err((l.cpu.clone(), o.cpu.clone()))
        }
    };
    Ok(Record {
        file: ours.file.clone(),
        compared_with: lib.compared_with.clone(),
        comparison_kind: lib.comparison_kind,
        judged_against: None,
        reference: model(&ours.reference, &lib.reference)?,
        counter: model(&ours.counter, &lib.counter)?,
        snr: ours.snr.zip(lib.snr).map(|(o, l)| Snr {
            ours: o.ours,
            comparison: l.comparison,
        }),
    })
}

/// The record of `<entry>_scalar` at `level` whose foreign opponent judges the SIMD record `r`
/// of `entry` (check B, R007): where `r` compares with our own scalar and the `_scalar` record
/// with a foreign library; taken from `results`, else from `committed`. `None` otherwise.
#[must_use]
pub fn scalar_opponent<'a>(
    results: &'a Results,
    committed: Option<&'a Results>,
    level: &str,
    entry: &str,
    r: &Record,
) -> Option<&'a Record> {
    if entry.ends_with(SCALAR) || r.comparison_kind != Some(ComparisonKind::OwnScalar) {
        return None;
    }
    let name = format!("{entry}{SCALAR}");
    [Some(results), committed]
        .into_iter()
        .flatten()
        .find_map(|res| res.get(level)?.get(&name)?.as_ref())
        .filter(|s| s.comparison_kind == Some(ComparisonKind::Library))
}

/// `r` of `entry` at `level` as check B judges it: against the opponent of its `_scalar` entry
/// where [`scalar_opponent`] gives one, else `r` itself.
fn through_scalar(
    results: &Results,
    committed: Option<&Results>,
    level: &str,
    entry: &str,
    r: &Record,
) -> Result<Record, String> {
    match scalar_opponent(results, committed, level, entry, r) {
        Some(s) => against_scalar_opponent(r, s),
        None => Ok(r.clone()),
    }
}

/// The record that the release gate judges for `entry` at `level`: `r` itself, or at
/// `avx2-runtime` the record against the library of the `avx2` record (from `results`, else
/// from `committed`); a SIMD record compared with our own scalar whose `_scalar` entry
/// has a foreign opponent is judged against that opponent ([`scalar_opponent`], check B, R007),
/// at `avx2-runtime` through the `avx2` record judged so. `Err` says why there is none; `None` for an `info` entry without
/// one (it is not judged). A judged `avx2-runtime` entry needs a library at `avx2` and a judged
/// status there (`info` at `avx2` is `info` at `avx2-runtime`), and its record must name
/// that library in `judged_against`.
#[allow(
    clippy::large_stack_frames,
    reason = "the judged records are built in place; xtask is a host tool"
)]
fn judged_record(
    results: &Results,
    committed: Option<&Results>,
    limits: &Limits,
    entry: &str,
    level: &str,
    r: &Record,
) -> Result<Option<Record>, String> {
    let limit = limits.get(entry, level);
    // Not listed: `judge_record` reports the missing entry.
    let (true, Some(limit)) = (level == RUNTIME_LEVEL, limit) else {
        return through_scalar(results, committed, level, entry, r).map(Some);
    };
    let judged = limit.status != Status::Info;
    let measured = [Some(results), committed]
        .into_iter()
        .flatten()
        .find_map(|res| res.get(RUNTIME_LIBRARY_LEVEL)?.get(entry)?.as_ref());
    let Some(measured) = measured else {
        return if judged {
            Err(format!(
                "no simulated `{RUNTIME_LIBRARY_LEVEL}` record of the entry, whose library comparison judges `{RUNTIME_LEVEL}`"
            ))
        } else {
            Ok(None)
        };
    };
    // The `avx2` record as check B judges it: against the opponent of its `_scalar` entry where
    // it compares with our own scalar (R007).
    let avx2 = &through_scalar(results, committed, RUNTIME_LIBRARY_LEVEL, entry, measured)?;
    if judged {
        if let Some(why) = own_comparison(avx2) {
            return Err(format!(
                "{} judged against our own code (R006): at `{RUNTIME_LIBRARY_LEVEL}` {why}, not a library: the entry is `info` at `{RUNTIME_LEVEL}` as at `{RUNTIME_LIBRARY_LEVEL}`",
                status_name(limit.status)
            ));
        }
        let base = limits.get(entry, RUNTIME_LIBRARY_LEVEL).map(|l| l.status);
        if !matches!(base, Some(Status::Release | Status::Dev)) {
            return Err(format!(
                "{} at `{RUNTIME_LEVEL}` but {} at `{RUNTIME_LIBRARY_LEVEL}`, whose comparison judges it: an entry that is not judged at `{RUNTIME_LIBRARY_LEVEL}` is `info` at `{RUNTIME_LEVEL}` too",
                status_name(limit.status),
                base.map_or("not listed", |s| status_name(s))
            ));
        }
        // The record names the comparison of the `avx2` record as measured: the library, or
        // our scalar where check B takes the opponent of the `_scalar` entry (R007).
        match &r.judged_against {
            Some((name, kind))
                if *name == measured.compared_with
                    && *kind == measured.comparison_kind
                    && kind.is_some() => {}
            Some((name, kind)) => {
                return Err(format!(
                    "the record names `{name}` ({}) as the comparison it is judged against, the `{RUNTIME_LIBRARY_LEVEL}` record `{}`: measure it again",
                    kind.map_or("no `comparison_kind`", ComparisonKind::name),
                    measured.compared_with
                ));
            }
            None => {
                return Err(format!(
                    "the record does not name the library it is judged against (`judged_against`, the `{RUNTIME_LIBRARY_LEVEL}` record `{}`), so it reads as a comparison with our own build",
                    measured.compared_with
                ));
            }
        }
    }
    against_library(r, avx2).map(Some)
}

/// Judges every simulated record of `results` by `benches/limits.json` (the release gate).
/// With `partial` (a selection of entries) a listed entry without a record is not a
/// finding. `committed` gives the `avx2` records with the library's cycles for the records of
/// `avx2-runtime` when `results` lacks them.
#[must_use]
#[allow(
    clippy::large_stack_frames,
    reason = "the findings are built in place; xtask is a host tool"
)]
pub fn judge_release(
    results: &Results,
    committed: Option<&Results>,
    limits: &Limits,
    partial: bool,
) -> Gate {
    let caps = &limits.caps;
    let mut out = Gate::default();
    let path = PathBuf::from("benches/limits.json");
    for (level, rows) in results {
        // The levels with the vectorizers off are information; on the proxy the scalar entries
        // are `info` (R009) with their accuracy judged (R026), only the code that runs at every
        // level is judged in cycles (R009).
        if crate::bench::information_level(level) {
            continue;
        }
        for (entry, r) in rows {
            let Some(r) = r else { continue };
            let limit = limits.get(entry, level);
            let (verdict, judged) = match judged_record(results, committed, limits, entry, level, r)
            {
                Ok(Some(j)) => (judge_record(caps, limit, &j), Some(j)),
                Ok(None) => (Verdict::Info, None),
                Err(t) => (Verdict::Fail(t), None),
            };
            if verdict != Verdict::Info && limit.is_some_and(|l| l.status == Status::Info) {
                // Only the accuracy is judged (R026): the goal is a figure of the cycles.
                out.accuracy_only += 1;
            } else if verdict != Verdict::Info {
                out.judged += 1;
                // The goal is a figure against a library only.
                if judged.is_some_and(|j| {
                    own_comparison(&j).is_none()
                        && j.reference.ratio.max(j.counter.ratio) <= caps.goal
                }) {
                    out.goal += 1;
                }
            }
            match verdict {
                Verdict::Pass | Verdict::Info => {}
                Verdict::Warn(t) => out.warnings.push(format!("`{entry}` at `{level}`: {t}")),
                Verdict::Waived(t) => out.waived.push(format!("`{entry}` at `{level}`: {t}")),
                Verdict::Traded(t) => out.traded.push(format!("`{entry}` at `{level}`: {t}")),
                Verdict::Fail(t) => out.findings.push(Finding {
                    path: r.file.clone(),
                    line: 0,
                    message: format!("`{entry}` at `{level}`: {t} (R025)"),
                }),
            }
        }
    }
    for (entry, level, limit) in limits.iter() {
        if !limit.accuracy_judged() || crate::mca::models(level).is_none() {
            continue;
        }
        // A level with a core model that the results lack as a whole (a lost results file or
        // partition) is as missing as an entry, unless the results are a selection.
        let Some(rows) = results.get(level) else {
            if !partial {
                out.findings.push(Finding {
                    path: path.clone(),
                    line: 0,
                    message: format!(
                        "`{entry}` at `{level}` has an entry but the cycle results have no level `{level}`; measure it (`cargo measure --all --level {level}`)"
                    ),
                });
            }
            continue;
        };
        match rows.get(entry) {
            Some(Some(_)) => {}
            Some(None) => out.findings.push(Finding {
                path: path.clone(),
                line: 0,
                message: format!(
                    "`{entry}` at `{level}` is `{}`{} but the cycle results have no simulation of it (its note says why)",
                    status_name(limit.status),
                    if limit.status == Status::Info {
                        " with its accuracy judged (R026)"
                    } else {
                        ""
                    }
                ),
            }),
            None if partial => {}
            None => out.findings.push(Finding {
                path: path.clone(),
                line: 0,
                message: format!(
                    "`{entry}` at `{level}` has an entry but no record in the cycle results; measure it (`cargo measure {entry} --merge`) or remove the entry"
                ),
            }),
        }
    }
    out
}

/// The static check of the measurement plan against `benches/limits.json`, independent of any
/// results: for every level of [`PLANS`] and every entry of [`KERNELS`] measured there,
/// a `release` or `dev` entry whose judged comparison ([`judged_comparison`]: that of
/// [`comparisons`], or for a SIMD entry compared with our scalar the foreign opponent of its
/// `_scalar` entry, check B, R007) is our own code (our scalar, our build of another level, our
/// kernel) is a finding. A level with a baseline (`avx2-runtime`) is judged against the
/// library of the baseline level's record: there the baseline level's judged comparison must
/// be a library and the entry must be judged at the baseline level as well (an entry that is
/// `info` at `avx2` is `info` at `avx2-runtime`).
#[must_use]
#[allow(
    clippy::large_stack_frames,
    reason = "the plan table and the findings are large; xtask is a host tool"
)]
pub fn check_comparisons(limits: &Limits) -> Vec<Finding> {
    let path = PathBuf::from("benches/limits.json");
    let mut out = Vec::new();
    for plan in &PLANS {
        for spec in KERNELS.iter().filter(|s| crate::bench::measured(plan, s)) {
            let Some(limit) = limits.get(spec.name, plan.level) else {
                continue;
            };
            if limit.status == Status::Info {
                continue;
            }
            let status = status_name(limit.status);
            let mut fail = |why: String| {
                out.push(Finding {
                    path: path.clone(),
                    line: 0,
                    message: format!(
                        "`{}` at `{}` is `{status}` but {why}: a comparison of our code with our own code is information only and decides no status (R006); make the entry `info`",
                        spec.name, plan.level
                    ),
                });
            };
            let Some(base) = plan.baseline else {
                let (gate, _) = judged_comparison(plan, spec);
                if gate.kind().is_own() {
                    fail(format!(
                        "its judged comparison is our own code (`{}`)",
                        gate.kind().name()
                    ));
                }
                continue;
            };
            let Some(base_plan) = PLANS
                .iter()
                .find(|p| p.platform == plan.platform && p.level == base)
            else {
                fail(format!("the platform has no baseline level `{base}`"));
                continue;
            };
            let (lib, _) = judged_comparison(base_plan, spec);
            let base_status = limits.get(spec.name, base).map(|l| l.status);
            if lib.kind().is_own() {
                fail(format!(
                    "it is judged against the comparison of `{base}`, which is our own code (`{}`)",
                    lib.kind().name()
                ));
            } else if !matches!(base_status, Some(Status::Release | Status::Dev)) {
                fail(format!(
                    "it is judged against the comparison of `{base}`, where the entry is {}",
                    base_status.map_or("not listed", status_name)
                ));
            }
        }
    }
    out
}

/// The static check of the SIMD levels (R006, R007): for every level of [`PLANS`] and every entry
/// of [`KERNELS`] measured there, a `release` or `dev` entry whose judged comparison is built for a
/// lower SIMD level than the code the entry measures ([`reference_level`] below [`measured_level`]:
/// FFTW's SSE2 build at `avx2`, portable C at `simd128`, a scalar library against our SIMD path) is
/// an unequal comparison: it is judged only where no SIMD opponent exists at the level, and then it
/// must say so in its `unequal` text; without one it is a finding. An `unequal` text on an entry
/// whose judged comparison is built for its level is a finding too, except for VOLK, whose
/// protokernel of the level the records name ([`check_volk_protokernels`] decides there). A level
/// with a baseline (`avx2-runtime`) is judged against the comparison of the baseline level.
#[must_use]
pub fn check_reference_levels(limits: &Limits) -> Vec<Finding> {
    check_reference_levels_with(limits, reference_level)
}

/// [`check_reference_levels`] with the table of the reference builds given.
#[allow(
    clippy::large_stack_frames,
    reason = "the plan table and the findings are large; xtask is a host tool"
)]
fn check_reference_levels_with(
    limits: &Limits,
    level_of: impl Fn(Reference, &LevelPlan, &KernelSpec) -> Option<SimdLevel>,
) -> Vec<Finding> {
    let mut out = Vec::new();
    for plan in &PLANS {
        let judged_plan = plan.baseline.map_or(Some(plan), |base| {
            PLANS
                .iter()
                .find(|p| p.platform == plan.platform && p.level == base)
        });
        let Some(judged_plan) = judged_plan else {
            continue;
        };
        for spec in KERNELS.iter().filter(|s| crate::bench::measured(plan, s)) {
            let Some(limit) = limits.get(spec.name, plan.level) else {
                continue;
            };
            if limit.status == Status::Info {
                continue;
            }
            // The opponent of the `_scalar` entry judges a SIMD entry compared with our scalar
            // (check B, R007); its build is that entry's.
            let (gate, opponent) = judged_comparison(judged_plan, spec);
            let Some(built) = level_of(gate, judged_plan, &opponent) else {
                continue;
            };
            let measured = measured_level(plan, spec);
            let lower = built.rank() < measured.rank();
            let volk = matches!(gate, Reference::Volk | Reference::VolkNoFma);
            let message = match (lower, limit.unequal.is_some()) {
                (true, false) => format!(
                    "`{}` at `{}` is `{}` but its judged comparison (`{}`) is built for `{}`, below the `{}` code the entry measures: not like with like (R006); where no SIMD opponent exists at the level, mark the entry `unequal` with the reason (R007), otherwise judge it against the SIMD opponent or make it `info`",
                    spec.name,
                    plan.level,
                    status_name(limit.status),
                    gate.implementation(),
                    built.name(),
                    measured.name()
                ),
                (false, true) if !volk => format!(
                    "`{}` at `{}` is marked `unequal`, but its judged comparison (`{}`) is built for `{}`, the level of the `{}` code the entry measures: like with like has no `unequal` mark (R007)",
                    spec.name,
                    plan.level,
                    gate.implementation(),
                    built.name(),
                    measured.name()
                ),
                _ => continue,
            };
            out.push(Finding {
                path: PathBuf::from("benches/limits.json"),
                line: 0,
                message,
            });
        }
    }
    out
}

/// The VOLK protokernels of the records (R007, per kernel): a `release` or `dev` record whose
/// judged comparison is VOLK's dispatch must name the VOLK functions it calls (`compared_with`). A
/// function that runs a `generic` protokernel in VOLK's machine of the level ([`volk_protokernel`]:
/// portable C) or a protokernel of a lower SIMD level than the code the entry measures
/// ([`volk_protokernel_level`] below [`measured_level`]: an AVX protokernel at `avx512`) makes the
/// comparison unequal: the entry must carry its `unequal` text (R007; the entries of
/// [`crate::bench::VOLK_BELOW_LEVEL_JUDGED`] too), and an entry whose functions
/// all run a protokernel of its level, judged against a VOLK build of the level
/// ([`reference_level`]), must not. At `avx2-runtime` the `avx2` record is judged.
#[must_use]
#[allow(
    clippy::large_stack_frames,
    reason = "the plan table and the findings are large; xtask is a host tool"
)]
pub fn check_volk_protokernels(results: &Results, limits: &Limits) -> Vec<Finding> {
    let mut out = Vec::new();
    for (level, rows) in results {
        let Some(plan) = PLANS.iter().find(|p| p.level == level) else {
            continue;
        };
        let judged_plan = plan.baseline.map_or(Some(plan), |base| {
            PLANS
                .iter()
                .find(|p| p.platform == plan.platform && p.level == base)
        });
        let Some(judged_plan) = judged_plan else {
            continue;
        };
        for (entry, r) in rows {
            let Some(r) = r else { continue };
            let Some(spec) = KERNELS.iter().find(|s| s.name == entry) else {
                continue;
            };
            let Some(limit) = limits.get(entry, level) else {
                continue;
            };
            if limit.status == Status::Info || comparisons(judged_plan, spec).0 != Reference::Volk {
                continue;
            }
            let compared_with = if plan.baseline.is_some() {
                results
                    .get(judged_plan.level)
                    .and_then(|rows| rows.get(entry))
                    .and_then(Option::as_ref)
                    .map_or(r.compared_with.as_str(), |b| b.compared_with.as_str())
            } else {
                r.compared_with.as_str()
            };
            let unequal = limit.unequal.is_some();
            let mut fail = |why: String| {
                out.push(Finding {
                    path: r.file.clone(),
                    line: 0,
                    message: format!(
                        "`{entry}` at `{level}` is `{}` against VOLK, but {why}",
                        status_name(limit.status)
                    ),
                });
            };
            let unmarked = "no like-with-like SIMD reference of the level; where no SIMD opponent exists at the level, mark the entry `unequal` with the reason (R007), otherwise judge it against another library or make it `info`";
            let functions = volk_functions_of(compared_with);
            if functions.is_empty() {
                fail(format!(
                    "its comparison names no VOLK function (`{compared_with}`): the records must name what VOLK runs"
                ));
                continue;
            }
            let measured = measured_level(plan, spec);
            let mut lower = false;
            for (f, aligned) in functions {
                match volk_protokernel(judged_plan, f, aligned) {
                    Some("generic") => {
                        lower = true;
                        if !unequal {
                            fail(format!(
                                "`{f}` runs its `generic` protokernel in VOLK's machine of `{}`: {unmarked}",
                                judged_plan.level
                            ));
                        }
                    }
                    Some(p) if volk_protokernel_level(p).rank() < measured.rank() => {
                        lower = true;
                        if !unequal {
                            fail(format!(
                                "`{f}` runs its `{p}` protokernel in VOLK's machine of `{}`, {} code below the `{}` code the entry measures: {unmarked}",
                                judged_plan.level,
                                volk_protokernel_level(p).name(),
                                measured.name()
                            ));
                        }
                    }
                    Some(_) => {}
                    None => fail(format!(
                        "the `volk_config` of `{}` does not name `{f}`",
                        judged_plan.level
                    )),
                }
            }
            // The build itself below the level is the static check's (`check_reference_levels`).
            let built_lower = reference_level(comparisons(judged_plan, spec).0, judged_plan, spec)
                .is_some_and(|b| b.rank() < measured.rank());
            if unequal && !lower && !built_lower {
                fail(format!(
                    "it is marked `unequal` while every VOLK function of `{compared_with}` runs a protokernel of the `{}` code the entry measures: like with like has no `unequal` mark (R007)",
                    measured.name()
                ));
            }
        }
    }
    out
}

/// The comparison kinds of the records of `results` against the measurement plan: every
/// record of a level of [`PLANS`] must carry the `comparison_kind` of its judged comparison
/// ([`comparisons`]), and a record of a level with a baseline the `judged_against` kind of the
/// baseline level's comparison, so that no record claims a library where the plan compares with
/// our own code (or the reverse). Levels and entries that the plan does not know are findings.
#[must_use]
#[allow(
    clippy::large_stack_frames,
    reason = "the plan table is large; xtask is a host tool"
)]
pub fn check_record_kinds(results: &Results) -> Vec<Finding> {
    let mut out = Vec::new();
    for (level, rows) in results {
        let Some(plan) = PLANS.iter().find(|p| p.level == level) else {
            out.push(Finding {
                path: PathBuf::from("benches/results/cycles"),
                line: 0,
                message: format!("the level `{level}` is not a level of the measurement plan"),
            });
            continue;
        };
        for (entry, r) in rows {
            let Some(r) = r else { continue };
            let mut fail = |message: String| {
                out.push(Finding {
                    path: r.file.clone(),
                    line: 0,
                    message: format!("`{entry}` at `{level}`: {message}"),
                });
            };
            let Some(spec) = KERNELS.iter().find(|s| s.name == entry) else {
                fail("not an entry of the benchmark table".into());
                continue;
            };
            let expected = comparisons(plan, spec).0.kind();
            if r.comparison_kind != Some(expected) {
                fail(format!(
                    "`comparison_kind` is {}, the plan compares with `{}` (`{}`)",
                    r.comparison_kind
                        .map_or("missing".to_string(), |k| format!("`{}`", k.name())),
                    r.compared_with,
                    expected.name()
                ));
            }
            let base = plan.baseline.and_then(|base| {
                PLANS
                    .iter()
                    .find(|p| p.platform == plan.platform && p.level == base)
            });
            match (base, &r.judged_against) {
                (None, None) => {}
                (None, Some(_)) => {
                    fail("`judged_against` on a level without a baseline".into());
                }
                (Some(b), j) => {
                    let lib = comparisons(b, spec).0.kind();
                    if j.as_ref().and_then(|j| j.1) != Some(lib) {
                        fail(format!(
                            "`judged_against` must name the comparison of `{}` (`{}`)",
                            b.level,
                            lib.name()
                        ));
                    }
                }
            }
        }
    }
    out
}

/// The entries of `limits` marked `unequal` (R007).
fn unequal_count(limits: &Limits) -> usize {
    limits
        .iter()
        .filter(|(_, _, l)| l.unequal.is_some())
        .count()
}

/// The options of `check cycles`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// `--results DIR`: other results than the committed ones (the nightly measurement).
    pub results: Option<PathBuf>,
    /// `--partial`: the results hold a selection of entries.
    pub partial: bool,
    /// `--main REV`: the revision whose committed records are the base of the report of
    /// `avx2-runtime` (R015) and of the accuracy regression guard (R025, [`check_snr_drops`]);
    /// default [`crate::runtime_report::MAIN`].
    pub main: Option<String>,
}

impl Options {
    /// Parses `[--results DIR] [--partial] [--main REV]`.
    ///
    /// # Errors
    /// An unknown argument.
    pub fn parse(args: &[&str]) -> anyhow::Result<Options> {
        let mut o = Options::default();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            match *a {
                "--results" => {
                    o.results = Some(PathBuf::from(
                        it.next()
                            .ok_or_else(|| anyhow!("`--results` needs a directory"))?,
                    ));
                }
                "--partial" => o.partial = true,
                "--main" => {
                    o.main = Some(
                        it.next()
                            .ok_or_else(|| anyhow!("`--main` needs a revision"))?
                            .to_string(),
                    );
                }
                other => bail!(
                    "unknown argument `{other}`; usage: cargo xtask check cycles [--results DIR] [--partial] [--main REV]"
                ),
            }
        }
        Ok(o)
    }
}

/// The outcome of the accuracy regression guard ([`check_snr_drops`]).
#[derive(Debug, Default)]
pub struct SnrDrops {
    /// The entries and levels compared: both sides hold an SNR of ours that [`snr_compared`]
    /// compares.
    pub compared: usize,
    /// A drop of more than [`SNR_DROP_DB`] without a valid `accuracy_waiver`.
    pub findings: Vec<Finding>,
    /// A drop covered by an `accuracy_waiver` that names its open issue (R021).
    pub waived: Vec<String>,
}

/// The accuracy regression guard on a change of the records (R025): every entry and level of
/// `results` whose SNR of ours lies more than [`SNR_DROP_DB`] below that of the same entry and
/// level in `main` (the committed records of `main_rev`) fails, unless its entry of `limits`
/// carries an `accuracy_waiver` that names its open issue (R021). A record that holds `snr_db`
/// in `main` and none now fails, waiver or not: the measurement is lost, not lower. A raise is
/// no finding; an entry that one side does not simulate, an entry without `snr_db` in `main`,
/// and a pair that [`snr_compared`] does not compare (not finite, or exact on both sides), are
/// left out.
#[must_use]
pub fn check_snr_drops(
    results: &Results,
    main: &Results,
    main_rev: &str,
    limits: &Limits,
) -> SnrDrops {
    let mut out = SnrDrops::default();
    for (level, rows) in results {
        for (entry, record) in rows {
            let Some(r) = record else { continue };
            let Some(Some(before)) = main.get(level).and_then(|m| m.get(entry)) else {
                continue;
            };
            let Some(was) = before.snr else { continue };
            let Some(now) = r.snr else {
                out.findings.push(Finding {
                    path: r.file.clone(),
                    line: 0,
                    message: format!(
                        "`{entry}` at `{level}`: the record has no `snr_db`, the records of `{main_rev}` hold it ({} dB of ours); measure it again with `cargo measure` (R025)",
                        snr_text(was.ours)
                    ),
                });
                continue;
            };
            if snr_compared(was.ours, now.ours) {
                out.compared += 1;
            }
            let Some(drop) = snr_drop(was.ours, now.ours) else {
                continue;
            };
            let text = format!(
                "`{entry}` at `{level}`: the SNR of ours is {:.2} dB, {drop:.2} dB below the {:.2} dB of the records of `{main_rev}`, more than {SNR_DROP_DB:.0} dB (R025)",
                now.ours, was.ours
            );
            let finding = |message: String| Finding {
                path: r.file.clone(),
                line: 0,
                message,
            };
            match limits.get(entry, level).and_then(|l| l.accuracy_waiver.as_ref()) {
                None => out.findings.push(finding(format!(
                    "{text}; fix the drop, or the entry and level carry an `accuracy_waiver` that names its open issue (R021)"
                ))),
                Some(w) => match valid_waiver(w) {
                    Ok(()) => out.waived.push(format!("{text} (accuracy waiver: {w})")),
                    Err(why) => out.findings.push(finding(format!(
                        "{text}; the accuracy waiver is not valid: {why}"
                    ))),
                },
            }
        }
    }
    out
}

/// The findings of the list `NOT_ACCELERATED` (R013): the records of its entries
/// ([`check_not_accelerated`]), the lists themselves ([`check_not_accelerated_lists`]), and the
/// block entries left out of R013 ([`check_block_comparisons`], R013).
fn not_accelerated_findings(results: &Results) -> Vec<Finding> {
    let mut out = check_not_accelerated(results, crate::not_accelerated::listed);
    out.extend(check_block_comparisons(
        results,
        crate::bench::is_block_entry,
    ));
    out.extend(check_not_accelerated_lists(
        crate::not_accelerated::NOT_ACCELERATED,
        crate::not_accelerated::SIMD_OWED,
    ));
    out
}

/// Prints the outcome of R013 (`scalars`, on the results in `dir`) and the number of findings
/// of the list `NOT_ACCELERATED`.
fn print_scalars(dir: &Path, scalars: &Outcome, list_findings: usize) {
    println!(
        "check cycles ({}): {} SIMD entries and levels against their scalar (`<k>_scalar`, or the comparison `sdrk scalar` of an entry without one, R013), {} waived, {} of kernels without a SIMD path at any level (`NOT_ACCELERATED`, R013); the list against the records and the benchmark table: {} findings",
        dir.display(),
        scalars.judged,
        scalars.waived.len(),
        scalars.not_accelerated,
        list_findings
    );
    for (pair, text) in &scalars.waived {
        println!(
            "  waived: `{}` at `{}`: {} ({text})",
            pair.entry,
            pair.level,
            pair.describe()
        );
    }
}

/// The report of R015 and the accuracy regression guard ([`check_snr_drops`]) of `results`
/// (the results in `dir`) against the committed records of `main_rev`. Returns the findings of
/// the guard; when the revision has no records, the guard cannot be made and that is a finding
/// (R025: the guard is never skipped).
///
/// # Errors
/// `dir` cannot be read.
fn against_main(
    root: &Path,
    dir: &Path,
    main_rev: &str,
    results: &Results,
    limits: &Limits,
) -> anyhow::Result<Vec<Finding>> {
    let main = match crate::runtime_report::main_records(
        root,
        main_rev,
        &crate::runtime_report::results_files(dir)?,
    ) {
        Ok(main) => main,
        Err(e) => {
            println!(
                "check cycles: the report of `{}` against the committed records of main (R015) is not made: {e:#}",
                crate::runtime_report::LEVEL
            );
            return Ok(vec![Finding {
                path: dir.to_path_buf(),
                line: 0,
                message: format!(
                    "the accuracy regression guard (R025) needs the committed records of `{main_rev}`, which cannot be read: {e:#}; fetch main (`git fetch origin main:refs/remotes/origin/main`) or name a revision with `--main REV`"
                ),
            }]);
        }
    };
    crate::runtime_report::print(results, &main, main_rev);
    let drops = check_snr_drops(results, &main, main_rev, limits);
    println!(
        "check cycles: the SNR of ours against the committed records of main ({main_rev}): {} entries and levels compared, {} more than {SNR_DROP_DB:.0} dB lower, {} of them waived (R025)",
        drops.compared,
        drops.findings.len() + drops.waived.len(),
        drops.waived.len()
    );
    for w in &drops.waived {
        println!("  waived: {w}");
    }
    Ok(drops.findings)
}

/// Runs both gates on the results of `o` (default: the committed results of the repository at
/// `root`).
///
/// # Errors
/// A file cannot be read or parsed.
#[allow(
    clippy::large_stack_frames,
    reason = "the gates and their messages are built in place; xtask is a host tool"
)]
pub fn check(root: &Path, o: &Options) -> anyhow::Result<Vec<Finding>> {
    let read =
        |p: &str| std::fs::read_to_string(root.join(p)).with_context(|| format!("cannot read {p}"));
    let dir = o
        .results
        .clone()
        .unwrap_or_else(|| crate::cycle_results::dir(root));
    let results = load(&dir)?;
    // Empty results (every partition failed) would pass every gate.
    if results
        .values()
        .flat_map(|rows| rows.values())
        .all(Option::is_none)
    {
        bail!(
            "{} holds no simulated record: nothing to judge",
            dir.display()
        );
    }
    let limits_json = read("benches/limits.json")?;
    let scalars = judge_scalars(
        &results,
        &limits_json,
        crate::not_accelerated::listed,
        crate::bench::is_block_entry,
        o.partial,
    )?;
    let list_findings = not_accelerated_findings(&results);
    let limits = Limits::parse(&limits_json)?;
    // No status decided by our own code, from the plan alone and from the records.
    let plan_findings = check_comparisons(&limits);
    let kind_findings = check_record_kinds(&results);
    let mut level_findings = check_reference_levels(&limits);
    level_findings.extend(check_volk_protokernels(&results, &limits));
    let scalar_findings = check_scalar_information(&limits);
    println!(
        "check cycles: every scalar entry at a SIMD level and on the microcontroller proxy `scalar-a72` is information, only the code that runs at every level is judged there ({SCALAR_INFORMATION_RULE}): {} findings",
        scalar_findings.len()
    );
    println!(
        "check cycles: the judged comparison of every release and dev entry is a foreign library: {} findings; the comparison kinds of the records follow the plan: {} findings; a release or dev entry is judged against a build of a lower SIMD level or a generic VOLK protokernel exactly where it is marked `unequal` ({} entries): {} findings (R006, R007)",
        plan_findings.len(),
        kind_findings.len(),
        unequal_count(&limits),
        level_findings.len()
    );
    // Other results (a measurement of a selection of levels) take the library's cycles of
    // `avx2-runtime` from the committed `avx2` records where they lack them.
    let committed = match &o.results {
        Some(_) => Some(load(&crate::cycle_results::dir(root))?),
        None => None,
    };
    let gate = judge_release(&results, committed.as_ref(), &limits, o.partial);
    print_scalars(&dir, &scalars, list_findings.len());
    println!(
        "check cycles: {} entries and levels against their comparison: {} at the goal of {:.2}x, and {} `info` entries and levels with their accuracy judged ({PROXY_ACCURACY_RULE}); of all, {} waived, {} accuracy and contract trades, {} with remarks, {} failed (in cycles, the accuracy of R025)",
        gate.judged,
        gate.goal,
        limits.caps.goal,
        gate.accuracy_only,
        gate.waived.len(),
        gate.traded.len(),
        gate.warnings.len(),
        gate.findings.len()
    );
    for w in &gate.waived {
        println!("  waived: {w}");
    }
    for t in &gate.traded {
        println!("  trade: {t}");
    }
    for w in &gate.warnings {
        println!("  warn: {w}");
    }
    // The report of the gaps: never a finding. It leaves out the levels
    // with the vectorizers off, whose comparison is our own build by design.
    let kernel = |e: &str| crate::bench::is_kernel_entry(e);
    let mut reported = results.clone();
    reported.retain(|level, _| !crate::bench::information_level(level));
    crate::gap_report::report(root, &results, &reported, &kernel)?;
    // Against the committed records of main: the report of R015 (`avx2-runtime`, never a
    // finding) and the accuracy regression guard (R025).
    let drop_findings = against_main(
        root,
        &dir,
        o.main.as_deref().unwrap_or(crate::runtime_report::MAIN),
        &results,
        &limits,
    )?;
    let mut findings = scalars.findings;
    findings.extend(list_findings);
    findings.extend(plan_findings);
    findings.extend(kind_findings);
    findings.extend(level_findings);
    findings.extend(scalar_findings);
    findings.extend(gate.findings);
    findings.extend(drop_findings);
    Ok(findings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::VOLK_BELOW_LEVEL_JUDGED;

    /// No kernel is in `NOT_ACCELERATED`.
    const NONE: fn(&str) -> bool = |_| false;

    /// The results of one level with the entries
    /// `(name, ours ref, other ref, ours counter, other counter, comparison)`.
    fn results(rows: &[(&str, f64, f64, f64, f64, &str)], level: &str) -> Results {
        let entries: serde_json::Map<String, Value> = rows
            .iter()
            .map(|(name, or, cr, oc, cc, comp)| {
                let m = |cpu: &str, o: f64, c: f64| {
                    serde_json::json!({
                        "cpu": cpu,
                        "ours": { "cycles_per_sample": o },
                        "comparison": { "cycles_per_sample": c },
                        "ratio": o / c,
                    })
                };
                let kind = match *comp {
                    OWN_SCALAR => "own_scalar",
                    "ours at avx2" => "own_build",
                    _ => "library",
                };
                (
                    (*name).to_string(),
                    serde_json::json!({
                        "compared_with": comp,
                        "comparison_kind": kind,
                        "reference_model": m("skylake", *or, *cr),
                        "counter_model": m("znver2", *oc, *cc),
                        "snr_db": { "ours": 100.0, "comparison": 100.0 },
                    }),
                )
            })
            .collect();
        let doc = serde_json::json!({ "levels": { level: { "entries": entries } } });
        let mut out = Results::new();
        add_results(Path::new("x86_64.json"), &doc.to_string(), &mut out).unwrap();
        out
    }

    /// `r` with the SNR of `entry` at `level` set (`None`: no `snr_db` in the record).
    fn with_snr(mut r: Results, level: &str, entry: &str, snr: Option<(f64, f64)>) -> Results {
        let rec = r
            .get_mut(level)
            .and_then(|rows| rows.get_mut(entry))
            .and_then(Option::as_mut)
            .unwrap();
        rec.snr = snr.map(|(ours, comparison)| Snr { ours, comparison });
        r
    }

    /// The status `info` with its `info_reason`, in place of a quoted status.
    const INFO: &str = r#""info", "info_reason": "x""#;

    fn limits_with(entry: &str) -> String {
        format!(
            r#"{{"_limits": {{"release": 1.1, "dev": 1.5, "warn": 1.1, "goal": 1.0}}, {entry}}}"#
        )
    }

    /// A status as JSON, `info` with its `info_reason`.
    fn quoted(status: &str) -> String {
        if status == "info" {
            INFO.to_string()
        } else {
            format!("\"{status}\"")
        }
    }

    fn gate(r: &Results, limits: &str) -> Gate {
        judge_release(r, None, &Limits::parse(limits).unwrap(), false)
    }

    #[test]
    fn a_scalar_entry_is_information_at_the_simd_levels_and_on_the_proxy() {
        // R009: the scalar entries at the levels with SIMD code; R009: on the proxy too, except
        // the code that runs at every level (R009).
        for (entry, level, info) in [
            ("mag_q15_scalar", "simd128", true),
            ("add_scalar", "sse2", true),
            ("add_scalar", "avx512", true),
            ("fft_cq15_1024_scalar", "neon", true),
            ("add_scalar", "scalar-a72", true),
            ("equalize_scalar", "scalar-a72", true),
            // The kernels of `NOT_ACCELERATED`: judged on the proxy, information at the SIMD
            // levels (their SIMD entries are judged there).
            ("costas_scalar", "scalar-a72", false),
            ("costas_qam64_scalar", "scalar-a72", false),
            ("stereo_pll_scalar", "scalar-a72", false),
            ("symbol_sync_scalar", "scalar-a72", false),
            ("costas_scalar", "neon", true),
            // The levels with the vectorizers off have no statuses at all.
            ("add_scalar", "avx2-novec", false),
            ("squelch", "scalar-a72", false),
            ("crc32", "scalar-a72", false),
            ("mag_q15", "simd128", false),
            ("mag", "avx2", false),
            // No SIMD backend at any level: its code runs at every level and is judged there.
            ("crc32", "avx2", false),
            ("squelch", "neon", false),
            ("no_such_entry", "avx2", false),
        ] {
            assert_eq!(scalar_information(entry, level), info, "{entry} at {level}");
        }
    }

    #[test]
    fn the_accuracy_of_a_scalar_entry_on_the_proxy_stays_judged_its_speed_never() {
        // R026: on the proxy the speed of a scalar entry is reported (R009), its accuracy
        // against its foreign opponent judged (R026).
        let level = "scalar-a72";
        let rec = |ratio: f64, snr: Option<(f64, f64)>| {
            with_snr(
                results(
                    &[("mag_scalar", ratio, 1.0, ratio, 1.0, "CMSIS-DSP")],
                    level,
                ),
                level,
                "mag_scalar",
                snr,
            )
        };
        let l = |extra: &str| {
            limits_with(&format!(
                r#""mag_scalar": {{"{level}": {{"status": "info", "info_reason": "x", "accuracy": "judged"{extra}}}}}"#
            ))
        };
        // Less accurate than its opponent without an accuracy waiver: fails, at any speed.
        for ratio in [0.5, 1.0, 3.0] {
            let g = gate(&rec(ratio, Some((130.0, 140.0))), &l(""));
            assert_eq!(g.findings.len(), 1, "{ratio}: {:?}", g.findings);
            assert!(g.findings[0].message.contains("below the comparison"));
            assert_eq!((g.judged, g.accuracy_only), (0, 1));
        }
        // No accuracy in the record: fails.
        let g = gate(&rec(1.0, None), &l(""));
        assert!(
            g.findings[0].message.contains("no accuracy"),
            "{:?}",
            g.findings
        );
        // With an accuracy waiver that names an open issue: waived.
        let g = gate(
            &rec(1.0, Some((130.0, 140.0))),
            &l(r#", "accuracy_waiver": "see #9""#),
        );
        assert_eq!(
            (g.findings.len(), g.waived.len()),
            (0, 1),
            "{:?}",
            g.findings
        );
        let g = gate(
            &rec(1.0, Some((130.0, 140.0))),
            &l(r#", "accuracy_waiver": "no issue named""#),
        );
        assert_eq!(g.findings.len(), 1);
        // The speed of the entry never fails, however slow, and is no remark.
        for ratio in [1.11, 1.6, 10.0] {
            let g = gate(&rec(ratio, Some((140.0, 140.5))), &l(""));
            assert!(g.findings.is_empty(), "{ratio}: {:?}", g.findings);
            assert!(g.warnings.is_empty(), "{ratio}: {:?}", g.warnings);
            assert_eq!((g.judged, g.goal, g.accuracy_only), (0, 0, 1));
        }
        // An accuracy trade holds its accuracy part (3 dB above an opponent below 100 dB), not
        // its ratio.
        let trade = r#", "accuracy_trade": "exact against 82.2 dB""#;
        for ratio in [1.15, 3.0] {
            let g = gate(&rec(ratio, Some((999.0, 82.2))), &l(trade));
            assert_eq!(
                (g.findings.len(), g.traded.len()),
                (0, 1),
                "{:?}",
                g.findings
            );
        }
        let g = gate(&rec(1.0, Some((84.0, 82.2))), &l(trade));
        assert!(g.findings[0].message.contains("at least 3 dB above"));
        let g = gate(&rec(1.0, Some((999.0, 137.5))), &l(trade));
        assert!(g.findings[0].message.contains("below 100 dB"));
        // Against our own code there is nothing to judge against: fails.
        let own = with_snr(
            results(&[("mag_scalar", 1.0, 1.0, 1.0, 1.0, OWN_SCALAR)], level),
            level,
            "mag_scalar",
            Some((140.0, 140.0)),
        );
        let g = gate(&own, &l(""));
        assert_eq!(g.findings.len(), 1, "{:?}", g.findings);
        // A listed entry whose accuracy is judged needs its record.
        let other = results(&[("add_scalar", 1.0, 1.0, 1.0, 1.0, "CMSIS-DSP")], level);
        let g = gate(
            &other,
            &limits_with(&format!(
                r#""add_scalar": {{"{level}": {{"status": "info", "info_reason": "x", "accuracy": "judged"}}}}, "mag_scalar": {{"{level}": {{"status": "info", "info_reason": "x", "accuracy": "judged"}}}}"#
            )),
        );
        assert!(
            g.findings.iter().any(|f| f.message.contains("no record")),
            "{:?}",
            g.findings
        );
        // `"accuracy": "reported"` or none: neither speed nor accuracy judged.
        for extra in [r#", "accuracy": "reported""#, ""] {
            let g = gate(
                &rec(3.0, Some((100.0, 140.0))),
                &limits_with(&format!(
                    r#""mag_scalar": {{"{level}": {{"status": "info", "info_reason": "x"{extra}}}}}"#
                )),
            );
            assert!(g.findings.is_empty(), "{extra}: {:?}", g.findings);
            assert_eq!((g.judged, g.accuracy_only), (0, 0));
        }
    }

    #[test]
    fn a_scalar_entry_must_be_info_at_the_simd_levels_and_on_the_proxy() {
        let findings = |l: &str| check_scalar_information(&Limits::parse(&limits_with(l)).unwrap());
        // A scalar entry at a SIMD level: `release`, `dev` and an `accuracy_waiver` are findings.
        assert_eq!(
            findings(r#""mag_scalar": {"avx2": {"status": "release"}}"#).len(),
            1
        );
        assert_eq!(
            findings(r#""mag_q15_scalar": {"simd128": {"status": "dev", "waiver": "see #9"}}"#)
                .len(),
            1
        );
        // Its accuracy is judged on the proxy, not at a SIMD level (R026).
        assert_eq!(
            findings(r#""mag_scalar": {"neon": {"status": "info", "info_reason": "R009", "accuracy": "judged", "accuracy_waiver": "x"}}"#).len(),
            2
        );
        assert_eq!(
            findings(r#""mag_scalar": {"neon": {"status": "info", "info_reason": "R009", "accuracy": "reported"}}"#).len(),
            1
        );
        // On the proxy as well (R009): `release` and `dev` with its waiver are findings; an
        // `info` entry against a foreign library states whether its accuracy is judged, one
        // against our own code does not, and no other entry states it (R026).
        for bad in [
            r#""mag_scalar": {"scalar-a72": {"status": "release"}}"#,
            r#""equalize_scalar": {"scalar-a72": {"status": "dev", "waiver": "see #9"}}"#,
            r#""mag_scalar": {"scalar-a72": {"status": "info", "info_reason": "R009"}}"#,
            r#""noise_blank_scalar": {"scalar-a72": {"status": "info", "info_reason": "x", "accuracy": "judged"}}"#,
            r#""costas_scalar": {"scalar-a72": {"status": "info", "info_reason": "x", "accuracy": "judged"}}"#,
            r#""mag": {"avx2": {"status": "info", "info_reason": "x", "accuracy": "judged"}}"#,
        ] {
            assert_eq!(findings(bad).len(), 1, "{bad}");
        }
        // An accuracy waiver or trade without a judged accuracy, or `accuracy` on a judged entry,
        // does not parse (R026).
        for bad in [
            r#""fir_decimate_scalar": {"scalar-a72": {"status": "info", "info_reason": "R009", "accuracy_waiver": "x"}}"#,
            r#""fir_decimate_scalar": {"scalar-a72": {"status": "info", "info_reason": "R009", "accuracy": "reported", "accuracy_waiver": "x"}}"#,
            r#""fir_decimate_cq15_scalar": {"scalar-a72": {"status": "info", "info_reason": "R009", "accuracy_trade": "x"}}"#,
            r#""crc32": {"scalar-a72": {"status": "release", "accuracy": "judged"}}"#,
            r#""mag_scalar": {"scalar-a72": {"status": "info", "info_reason": "x", "accuracy": "yes"}}"#,
        ] {
            assert!(Limits::parse(&limits_with(bad)).is_err(), "{bad}");
        }
        for ok in [
            r#""mag_scalar": {"neon": {"status": "info", "info_reason": "R009"}}"#,
            r#""mag_scalar": {"scalar-a72": {"status": "info", "info_reason": "R009", "accuracy": "judged"}}"#,
            r#""fir_decimate_scalar": {"scalar-a72": {"status": "info", "info_reason": "R009", "accuracy": "judged", "accuracy_waiver": "x"}}"#,
            r#""fir_decimate_cq15_scalar": {"scalar-a72": {"status": "info", "info_reason": "R009", "accuracy": "judged", "accuracy_trade": "x"}}"#,
            r#""power_db_q15_scalar": {"scalar-a72": {"status": "info", "info_reason": "other work", "accuracy": "reported"}}"#,
            r#""noise_blank_scalar": {"scalar-a72": {"status": "info", "info_reason": "own"}}"#,
            r#""mag_q15": {"simd128": {"status": "release"}}"#,
            r#""crc32": {"avx2": {"status": "release"}}"#,
            // The code that runs at every level is judged on the proxy (R009).
            r#""crc32": {"scalar-a72": {"status": "release"}}"#,
            r#""costas_scalar": {"scalar-a72": {"status": "release"}}"#,
            r#""stereo_pll_scalar": {"scalar-a72": {"status": "dev", "waiver": "see #9"}}"#,
        ] {
            let f = findings(ok);
            assert!(f.is_empty(), "{ok}: {f:?}");
        }
        // The code that runs at every level on the proxy and fixed point at `simd128` are judged
        // by the release gate (R009, R018).
        let slow = |entry: &str, level: &str| results(&[(entry, 1.3, 1.0, 1.0, 1.0, "lib")], level);
        for (entry, level) in [
            ("costas_scalar", "scalar-a72"),
            ("squelch", "scalar-a72"),
            ("mag_q15", "simd128"),
        ] {
            let g = gate(
                &slow(entry, level),
                &limits_with(&format!(
                    r#""{entry}": {{"{level}": {{"status": "release"}}}}"#
                )),
            );
            assert_eq!(g.findings.len(), 1, "{entry} at {level}: {:?}", g.findings);
        }
        // A scalar entry at a SIMD level or on the proxy is not judged (R009).
        for level in ["avx2", "scalar-a72"] {
            let g = gate(
                &slow("mag_scalar", level),
                &limits_with(&format!(
                    r#""mag_scalar": {{"{level}": {{"status": "info", "info_reason": "x"}}}}"#
                )),
            );
            assert!(g.findings.is_empty(), "{level}: {:?}", g.findings);
            assert_eq!(g.judged, 0, "{level}");
        }
        // A proxy entry without an entry in benches/limits.json fails, as at every level.
        let g = gate(
            &slow("mag_scalar", "scalar-a72"),
            &limits_with(r#""x": {}"#),
        );
        assert_eq!(g.findings.len(), 1, "{:?}", g.findings);
        // The levels with the vectorizers off stay information.
        let g = gate(
            &slow("mag_scalar", "avx2-novec"),
            &limits_with(r#""x": {}"#),
        );
        assert!(g.findings.is_empty(), "{:?}", g.findings);
    }

    #[test]
    fn r013_judges_a_fixed_point_pair_at_simd128() {
        // R018 (reverses): the SIMD path slower than its scalar on both models.
        let slow = |k: &str, level: &str| {
            results(
                &[
                    (k, 2.0, 1.0, 2.0, 1.0, "lib"),
                    (&format!("{k}{SCALAR}"), 1.0, 1.0, 1.0, 1.0, "lib"),
                ],
                level,
            )
        };
        for (k, level) in [
            ("mag_q15", "simd128"),
            ("mag_q15", "avx2"),
            ("mag", "simd128"),
        ] {
            let o = judge_scalars(&slow(k, level), "{}", NONE, NONE, false).unwrap();
            assert_eq!(
                (o.judged, o.findings.len()),
                (1, 1),
                "{k} at {level}: {:?}",
                o.findings
            );
        }
        // A `cycle_waiver` that names its open issue covers it.
        let waived = r#"{"mag_q15": {"simd128": {"status": "info", "info_reason": "x", "cycle_waiver": "see #9"}}}"#;
        let o = judge_scalars(&slow("mag_q15", "simd128"), waived, NONE, NONE, false).unwrap();
        assert!(o.findings.is_empty(), "{:?}", o.findings);
        assert_eq!(o.waived.len(), 1);
        // The proxy has no SIMD entries: R013 does not apply there.
        let o = judge_scalars(&slow("mag", "scalar-a72"), "{}", NONE, NONE, false).unwrap();
        assert_eq!(o.judged, 0);
    }

    #[test]
    fn simd128_is_judged_in_cycles_like_every_level() {
        // the records of `simd128` are judged with the gates of every level.
        let doc = r#"{"levels": {"simd128": {"entries": {
            "k": {"compared_with": "kfr", "comparison_kind": "library", "snr_db": {"ours": 100.0, "comparison": 100.0},
                  "reference_model": {"cpu": "znver3", "ours": {"cycles_per_sample": 1.3}, "comparison": {"cycles_per_sample": 1.0}, "ratio": 1.3},
                  "counter_model": {"cpu": "alderlake", "ours": {"cycles_per_sample": 1.0}, "comparison": {"cycles_per_sample": 1.0}, "ratio": 1.0}}}}}}"#;
        let mut r = Results::new();
        add_results(Path::new("wasm32.json"), doc, &mut r).unwrap();
        assert_eq!(r["simd128"].len(), 1);
        let g = gate(
            &r,
            &limits_with(r#""k": {"simd128": {"status": "release"}}"#),
        );
        assert_eq!(g.findings.len(), 1, "{:?}", g.findings);
        // A level of the limits without records is missing, as at every level.
        let g = gate(
            &Results::new(),
            &limits_with(r#""k": {"simd128": {"status": "release"}}"#),
        );
        assert_eq!(g.findings.len(), 1, "{:?}", g.findings);
    }

    #[test]
    fn records_are_read_per_level_and_unmeasured_entries_are_left_out() {
        let doc = r#"{"levels": {"sse2": {"entries": {
            "k": {"compared_with": "volk", "reference_model": {"cpu": "skylake", "ours": {"cycles_per_sample": 0.52}, "comparison": {"cycles_per_sample": 0.7}, "ratio": 0.74},
                  "counter_model": {"cpu": "znver2", "ours": {"cycles_per_sample": 0.56}, "comparison": {"cycles_per_sample": 0.79}, "ratio": 0.71}},
            "j": {"note": "not simulated: not measured at the level sse2"},
            "f": {"note": "not simulated: the run failed"}}}}}"#;
        let mut r = Results::new();
        add_results(Path::new("x.json"), doc, &mut r).unwrap();
        let rows = &r["sse2"];
        assert_eq!(rows.len(), 2);
        let k = rows["k"].as_ref().unwrap();
        assert_eq!((k.reference.ours, k.counter.ratio), (0.52, 0.71));
        assert_eq!(k.reference.cpu, "skylake");
        assert!(rows["f"].is_none());
        // A level in two files, a record with one model, no levels.
        assert!(add_results(Path::new("y.json"), doc, &mut r).is_err());
        let one = r#"{"levels": {"avx2": {"entries": {"k": {"reference_model": {}}}}}}"#;
        assert!(add_results(Path::new("z.json"), one, &mut Results::new()).is_err());
        assert!(add_results(Path::new("z.json"), "{}", &mut Results::new()).is_err());
    }

    #[test]
    fn slower_than_the_scalar_on_either_model_is_a_violation_and_equal_passes() {
        let fb = ("k_scalar", 0.51, 0.70, 0.58, 0.91, "CMSIS-DSP");
        let judge = |simd: (&str, f64, f64, f64, f64, &str)| {
            judge_scalars(&results(&[simd, fb], "sse2"), "{}", NONE, NONE, false).unwrap()
        };
        let o = judge(("k", 0.50, 0.70, 0.57, 0.79, "volk"));
        assert_eq!((o.judged, o.findings.len()), (1, 0));
        // Equal passes, unrounded.
        let o = judge(("k", 0.51, 0.70, 0.58, 0.79, "volk"));
        assert_eq!(o.findings.len(), 0);
        // 0.96 % above, equal at two decimals, fails: the comparison is unrounded.
        let o = judge(("k", 0.5149, 0.70, 0.58, 0.79, "volk"));
        assert_eq!(o.findings.len(), 1);
        let o = judge(("k", 0.52, 0.70, 0.56, 0.79, "volk"));
        assert_eq!(o.findings.len(), 1);
        assert!(
            o.findings[0].message.contains("0.5200 / 0.5100 (+1.96 %)"),
            "{}",
            o.findings[0].message
        );
        let o = judge(("k", 0.50, 0.70, 0.59, 0.79, "volk"));
        assert_eq!(o.findings.len(), 1);
        // No scalar record: nothing to judge.
        let o = judge_scalars(
            &results(&[("k", 9.0, 0.7, 9.0, 0.79, "volk")], "sse2"),
            "{}",
            NONE,
            NONE,
            false,
        )
        .unwrap();
        assert_eq!((o.judged, o.findings.len()), (0, 0));
    }

    #[test]
    fn r013_allows_half_a_percent_above_the_scalar_unrounded_on_both_models() {
        let judge = |simd: (f64, f64), scalar: (f64, f64)| {
            judge_scalars(
                &results(
                    &[
                        ("k", simd.0, 0.28, simd.1, 0.30, "volk"),
                        ("k_scalar", scalar.0, 0.28, scalar.1, 0.29, "CMSIS-DSP"),
                    ],
                    "avx2",
                ),
                "{}",
                NONE,
                NONE,
                false,
            )
            .unwrap()
            .findings
        };
        // `scale` at `avx2` (CI run 52111537318): 0.2553 / 0.1761 against 0.2548 / 0.1757,
        // +0.2 % on both models, 0.26 against 0.25 at two decimals: passes.
        let f = judge((0.2553, 0.1761), (0.2548, 0.1757));
        assert!(f.is_empty(), "{f:?}");
        // +4 %, the same at two decimals (0.25 / 0.25 and 0.245 / 0.245): fails.
        let f = judge((0.2549, 0.1761), (0.2450, 0.1757));
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(f[0].message.contains("+4.04 %"), "{}", f[0].message);
        // The boundary, 1.005 times the scalar (0.256074): just below passes, just above fails,
        // on either model.
        assert_eq!(judge((0.25607, 0.1757), (0.2548, 0.1757)).len(), 0);
        assert_eq!(judge((0.25608, 0.1757), (0.2548, 0.1757)).len(), 1);
        assert_eq!(judge((0.2548, 0.25607), (0.2548, 0.2548)).len(), 0);
        assert_eq!(judge((0.2548, 0.25608), (0.2548, 0.2548)).len(), 1);
        // A waiver where the pair now holds is stale.
        let waiver = r#"{"k": {"avx2": {"status": "info", "info_reason": "x", "cycle_waiver": "0.2 % slower; #9"}}}"#;
        let o = judge_scalars(
            &results(
                &[
                    ("k", 0.2553, 0.28, 0.1761, 0.30, "volk"),
                    ("k_scalar", 0.2548, 0.28, 0.1757, 0.29, "CMSIS-DSP"),
                ],
                "avx2",
            ),
            waiver,
            NONE,
            NONE,
            false,
        )
        .unwrap();
        assert_eq!(o.findings.len(), 1, "{:?}", o.findings);
        assert!(o.findings[0].message.contains("remove the waiver"));
        // The tie that shows the scalar: within the margin either way, on both models.
        assert!(within_margin(1.004, 1.0) && within_margin(0.996, 1.0));
        assert!(!within_margin(1.006, 1.0) && !within_margin(0.994, 1.0));
    }

    /// Only the entry `k` is in `NOT_ACCELERATED`.
    const K_LISTED: fn(&str) -> bool = |e| e == "k";

    /// `avx2-runtime` with `k` (its record against our fixed `avx2` build) and `k_scalar`, both
    /// as the run-time build compiles them, `(ours ref, ours counter)` each.
    fn runtime_pair(simd: (f64, f64), scalar: (f64, f64)) -> Results {
        results(
            &[
                ("k", simd.0, simd.0, simd.1, simd.1, "ours at avx2"),
                (
                    "k_scalar",
                    scalar.0,
                    scalar.0,
                    scalar.1,
                    scalar.1,
                    "ours at avx2",
                ),
            ],
            RUNTIME_LEVEL,
        )
    }

    #[test]
    fn r013_judges_the_run_time_level_against_the_scalar_of_the_run_time_build() {
        // R014: faster than the scalar of the run-time build on both models passes.
        let o = judge_scalars(
            &runtime_pair((5.67, 5.62), (6.05, 5.80)),
            "{}",
            NONE,
            NONE,
            false,
        )
        .unwrap();
        assert_eq!((o.judged, o.findings.len()), (1, 0), "{:?}", o.findings);
        // Slower on one model (`stereo_encode` at `avx2-runtime` +5.3 % on `alderlake`)
        // fails, although the comparison of the record is our own `avx2` build.
        let slower = runtime_pair((5.67, 5.62), (6.05, 5.33));
        let o = judge_scalars(&slower, "{}", NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1, "{:?}", o.findings);
        let m = &o.findings[0].message;
        assert!(
            m.contains("`k` at `avx2-runtime` is slower than `k_scalar`"),
            "{m}"
        );
        assert!(m.contains("5.6200 / 5.3300"), "{m}");
        // A `cycle_waiver` naming an open issue postpones it (R021) ...
        let waiver = r#"{"k": {"avx2-runtime": {"status": "info", "info_reason": "x", "cycle_waiver": "slower on alderlake; #9"}}}"#;
        let o = judge_scalars(&slower, waiver, NONE, NONE, false).unwrap();
        assert_eq!(
            (o.findings.len(), o.waived.len()),
            (0, 1),
            "{:?}",
            o.findings
        );
        // ... one without an issue does not, and one where the pair holds is stale.
        let bad = r#"{"k": {"avx2-runtime": {"status": "info", "info_reason": "x", "cycle_waiver": "no issue named"}}}"#;
        let o = judge_scalars(&slower, bad, NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1);
        assert!(o.findings[0].message.contains("names no issue"));
        let o = judge_scalars(
            &runtime_pair((5.0, 5.0), (6.0, 6.0)),
            waiver,
            NONE,
            NONE,
            false,
        )
        .unwrap();
        assert_eq!(o.findings.len(), 1);
        assert!(o.findings[0].message.contains("remove the waiver"));
        // The other levels are not touched: `avx2` beside it is judged by its own pair.
        let mut both = slower.clone();
        both.extend(results(
            &[
                ("k", 0.5, 0.5, 0.5, 0.5, "volk"),
                ("k_scalar", 0.6, 0.6, 0.6, 0.6, "CMSIS-DSP"),
            ],
            "avx2",
        ));
        let o = judge_scalars(&both, waiver, NONE, NONE, false).unwrap();
        assert_eq!(
            (o.judged, o.findings.len(), o.waived.len()),
            (2, 0, 1),
            "{:?}",
            o.findings
        );
    }

    #[test]
    fn the_run_time_level_runs_the_scalar_where_it_ties_with_the_scalar_of_its_build() {
        // R014: at `avx2-runtime` the comparison is our fixed `avx2` build, so a level that runs
        // the scalar shows as the cycles of `k_scalar` of the same build on both models.
        let ties = runtime_pair((7.30, 8.11), (7.30, 8.11));
        let o = judge_scalars(&ties, "{}", NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1, "{:?}", o.findings);
        let m = &o.findings[0].message;
        assert!(m.contains("runs the scalar code"), "{m}");
        assert!(m.contains("R032"), "{m}");
        assert!(m.contains("`k_scalar` in the run-time build"), "{m}");
        // A waiver postpones it.
        let waiver = r#"{"k": {"avx2-runtime": {"status": "info", "info_reason": "x", "cycle_waiver": "runs the scalar; #9"}}}"#;
        let o = judge_scalars(&ties, waiver, NONE, NONE, false).unwrap();
        assert_eq!((o.findings.len(), o.waived.len()), (0, 1));
        // A kernel of `NOT_ACCELERATED` passes there and is counted, a waiver on it is stale.
        let o = judge_scalars(&ties, "{}", K_LISTED, NONE, false).unwrap();
        assert_eq!(
            (o.findings.len(), o.not_accelerated),
            (0, 1),
            "{:?}",
            o.findings
        );
        let o = judge_scalars(&ties, waiver, K_LISTED, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1);
        assert!(o.findings[0].message.contains("remove the waiver"));
        // A tie within 0.5 % either way is the same signal (+0.14 %).
        let near = runtime_pair((7.31, 8.10), (7.30, 8.11));
        let o = judge_scalars(&near, "{}", NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1, "{:?}", o.findings);
        assert!(o.findings[0].message.contains("runs the scalar code"));
        // A listed kernel more than 0.5 % slower than the scalar of its build is judged by its
        // cycles, as at every level: the list does not cover it ...
        let slower = runtime_pair((7.35, 8.11), (7.30, 8.11));
        let o = judge_scalars(&slower, "{}", K_LISTED, NONE, false).unwrap();
        assert_eq!((o.findings.len(), o.not_accelerated), (1, 0));
        assert!(o.findings[0].message.contains("is slower than `k_scalar`"));
        // ... and one faster passes.
        let faster = runtime_pair((7.25, 8.11), (7.30, 8.11));
        let o = judge_scalars(&faster, "{}", K_LISTED, NONE, false).unwrap();
        assert_eq!((o.findings.len(), o.not_accelerated), (0, 0));
        // The record's comparison (`ours at avx2` at 1.00) says nothing there: a level of its own
        // with ratio 1.00 against our `avx2` build is judged by the pair alone.
        let o = judge_scalars(
            &results(
                &[
                    ("k", 7.0, 7.0, 8.0, 8.0, "ours at avx2"),
                    ("k_scalar", 7.5, 7.5, 8.5, 8.5, "ours at avx2"),
                ],
                RUNTIME_LEVEL,
            ),
            "{}",
            K_LISTED,
            NONE,
            false,
        )
        .unwrap();
        assert_eq!((o.findings.len(), o.not_accelerated), (0, 0));
    }
    /// Only the entry `b` is a block entry.
    const B_BLOCK: fn(&str) -> bool = |e| e == "b";

    #[test]
    fn an_entry_without_a_scalar_entry_is_judged_against_its_own_scalar_comparison() {
        // R013: a kernel entry without `<k>_scalar` that compares with `sdrk scalar` is judged
        // by the same signal against that comparison: at 1.00 / 1.00 it runs the scalar (or
        // ties with it, which cannot be told apart and brings nothing) ...
        let runs = results(&[("k", 0.26, 0.26, 0.20, 0.20, "sdrk scalar")], "avx2");
        let o = judge_scalars(&runs, "{}", NONE, NONE, false).unwrap();
        assert_eq!((o.judged, o.findings.len()), (1, 1), "{:?}", o.findings);
        assert!(
            o.findings[0]
                .message
                .contains("`k` at `avx2` runs the scalar code")
        );
        assert!(
            o.findings[0].message.contains("0.2600 / 0.2600 (+0.00 %)"),
            "{}",
            o.findings[0].message
        );
        // ... a tie within 0.5 % either way as well (`qam_soft_bits_qpsk` at `avx2`: 1.0038 /
        // 0.9969) ...
        let tie = results(
            &[("k", 0.2628, 0.2618, 0.2000, 0.2007, "sdrk scalar")],
            "avx2",
        );
        let o = judge_scalars(&tie, "{}", NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1, "{:?}", o.findings);
        // ... a `cycle_waiver` naming an open issue postpones it, a stale one is found ...
        let waiver = r#"{"k": {"avx2": {"status": "info", "info_reason": "x", "cycle_waiver": "ties; #9"}}}"#;
        let o = judge_scalars(&runs, waiver, NONE, NONE, false).unwrap();
        assert_eq!(
            (o.findings.len(), o.waived.len()),
            (0, 1),
            "{:?}",
            o.findings
        );
        let fast = results(&[("k", 0.20, 0.26, 0.15, 0.20, "sdrk scalar")], "avx2");
        let o = judge_scalars(&fast, waiver, NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1, "{:?}", o.findings);
        assert!(o.findings[0].message.contains("remove the waiver"));
        // ... a listed kernel passes, a faster SIMD path passes, a slower one fails.
        let o = judge_scalars(&runs, "{}", K_LISTED, NONE, false).unwrap();
        assert_eq!(
            (o.findings.len(), o.not_accelerated),
            (0, 1),
            "{:?}",
            o.findings
        );
        let o = judge_scalars(&fast, "{}", NONE, NONE, false).unwrap();
        assert_eq!((o.judged, o.findings.len()), (1, 0), "{:?}", o.findings);
        let slow = results(&[("k", 0.28, 0.26, 0.20, 0.20, "sdrk scalar")], "avx2");
        let o = judge_scalars(&slow, "{}", NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1, "{:?}", o.findings);
        assert!(
            o.findings[0]
                .message
                .contains("is slower than its comparison `sdrk scalar`")
        );
        // A library comparison is not this signal; a `_scalar` entry makes it a pair; the
        // levels without SIMD code are not judged.
        let lib = results(&[("k", 0.26, 0.26, 0.20, 0.20, "VOLK")], "avx2");
        let o = judge_scalars(&lib, "{}", NONE, NONE, false).unwrap();
        assert_eq!((o.judged, o.findings.len()), (0, 0));
        let paired = results(
            &[
                ("k", 0.26, 0.26, 0.20, 0.20, "sdrk scalar"),
                ("k_scalar", 0.30, 0.40, 0.25, 0.30, "CMSIS-DSP"),
            ],
            "avx2",
        );
        let o = judge_scalars(&paired, "{}", NONE, NONE, false).unwrap();
        assert_eq!((o.judged, o.findings.len()), (1, 1), "{:?}", o.findings);
        let proxy = results(
            &[("k", 0.26, 0.26, 0.20, 0.20, "sdrk scalar")],
            "scalar-a72",
        );
        let o = judge_scalars(&proxy, "{}", NONE, NONE, false).unwrap();
        assert_eq!((o.judged, o.findings.len()), (0, 0));
    }

    #[test]
    fn a_block_entry_compares_with_itself_and_is_found_when_it_does_not() {
        // R013: the measurement binary runs the same block code for ours and for `sdrk
        // scalar`, so a block entry is not judged by R013 ...
        let same = results(&[("b", 0.26, 0.26, 0.20, 0.20, "sdrk scalar")], "sse2");
        let o = judge_scalars(&same, "{}", NONE, B_BLOCK, false).unwrap();
        assert_eq!((o.judged, o.findings.len()), (0, 0), "{:?}", o.findings);
        let f = check_block_comparisons(&same, B_BLOCK);
        assert!(f.is_empty(), "{f:?}");
        // ... a `cycle_waiver` on it is stale ...
        let waiver =
            r#"{"b": {"sse2": {"status": "info", "info_reason": "x", "cycle_waiver": "see #9"}}}"#;
        let o = judge_scalars(&same, waiver, NONE, B_BLOCK, false).unwrap();
        assert_eq!(o.findings.len(), 1, "{:?}", o.findings);
        assert!(o.findings[0].message.contains("remove the waiver"));
        // ... and a ratio other than 1.00 shows that its comparison runs other code: a
        // finding, whichever side is faster.
        for other in [(0.20, 0.26), (0.30, 0.26)] {
            let r = results(
                &[("b", other.0, other.1, 0.20, 0.20, "sdrk scalar")],
                "sse2",
            );
            let f = check_block_comparisons(&r, B_BLOCK);
            assert_eq!(f.len(), 1, "{f:?}");
            assert!(f[0].message.contains("the block entry `b` at `sse2`"));
            let f = check_block_comparisons(&r, NONE);
            assert!(f.is_empty(), "{f:?}");
        }
        // The benchmark table tells the block entries.
        assert!(crate::bench::is_block_entry("frame_decode_block"));
        assert!(crate::bench::is_block_entry("correlate_block"));
        assert!(!crate::bench::is_block_entry("qam_soft_bits_qpsk"));
        assert!(!crate::bench::is_block_entry("costas"));
        assert!(!crate::bench::is_block_entry("k"));
        // The workloads of an own-kernel comparison run a kernel against its scalar: judged.
        assert!(!crate::bench::is_block_entry("halfband_ref_shifted"));
    }

    #[test]
    fn a_level_that_runs_the_scalar_fails_unless_its_kernel_is_not_accelerated() {
        // R013: the comparison `sdrk scalar` with both ratios 1 is a SIMD entry that runs the
        // scalar code (R032).
        let fb = ("k_scalar", 0.97, 1.21, 1.02, 1.39, "CMSIS-DSP");
        let runs = results(&[("k", 0.98, 0.98, 1.03, 1.03, "sdrk scalar"), fb], "sse2");
        let o = judge_scalars(&runs, "{}", NONE, NONE, false).unwrap();
        assert_eq!((o.judged, o.findings.len()), (1, 1), "{:?}", o.findings);
        assert!(o.findings[0].message.contains("runs the scalar code"));
        assert!(o.findings[0].message.contains("R032"));
        assert_eq!(o.not_accelerated, 0);
        // Equal cycles per sample do not save it: the cycles hold, the switch does not.
        let equal = results(
            &[
                ("k", 0.97, 0.97, 1.02, 1.02, "sdrk scalar"),
                ("k_scalar", 0.97, 1.21, 1.02, 1.39, "CMSIS-DSP"),
            ],
            "neon",
        );
        let o = judge_scalars(&equal, "{}", NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1, "{:?}", o.findings);
        // A `cycle_waiver` naming an open issue postpones it (R021) ...
        let waiver = r#"{"k": {"sse2": {"status": "info", "info_reason": "x", "cycle_waiver": "runs the scalar; #9"}}}"#;
        let o = judge_scalars(&runs, waiver, NONE, NONE, false).unwrap();
        assert_eq!(
            (o.findings.len(), o.waived.len()),
            (0, 1),
            "{:?}",
            o.findings
        );
        // ... one without an issue does not.
        let bad = r#"{"k": {"sse2": {"status": "info", "info_reason": "x", "cycle_waiver": "runs the scalar; no issue named"}}}"#;
        let o = judge_scalars(&runs, bad, NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1);
        assert!(o.findings[0].message.contains("names no issue"));
        // A kernel without a SIMD path at any level passes, and is counted.
        let o = judge_scalars(&runs, "{}", K_LISTED, NONE, false).unwrap();
        assert_eq!(
            (o.findings.len(), o.not_accelerated),
            (0, 1),
            "{:?}",
            o.findings
        );
        // A `cycle_waiver` on it covers nothing and is stale.
        let o = judge_scalars(&runs, waiver, K_LISTED, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1);
        assert!(o.findings[0].message.contains("remove the waiver"));
        // Another entry does not profit from the list.
        let other = results(
            &[
                ("j", 0.98, 0.98, 1.03, 1.03, "sdrk scalar"),
                ("j_scalar", 0.97, 1.21, 1.02, 1.39, "CMSIS-DSP"),
            ],
            "sse2",
        );
        let o = judge_scalars(&other, "{}", K_LISTED, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1);
    }

    #[test]
    fn a_ratio_below_one_against_the_own_scalar_is_judged_by_its_cycles() {
        // Not 1 within 0.5 % on both models: a SIMD path of its own, judged by its cycles as every pair.
        let fb = ("k_scalar", 0.97, 1.21, 1.02, 1.39, "CMSIS-DSP");
        let o = judge_scalars(
            &results(&[("k", 0.98, 0.97, 1.03, 1.02, "sdrk scalar"), fb], "sse2"),
            "{}",
            NONE,
            NONE,
            false,
        )
        .unwrap();
        assert_eq!(o.findings.len(), 1);
        assert!(o.findings[0].message.contains("is slower than"));
        let o = judge_scalars(
            &results(&[("k", 0.90, 0.97, 1.00, 1.02, "sdrk scalar"), fb], "sse2"),
            "{}",
            NONE,
            NONE,
            false,
        )
        .unwrap();
        assert_eq!(o.findings.len(), 0, "{:?}", o.findings);
    }

    #[test]
    fn a_switch_at_some_levels_only_never_passes() {
        // The per-level switch (as `am_mod` at the x86 levels): the level that runs the scalar
        // fails, the levels with a SIMD path of their own are judged by their cycles.
        let mut r = results(
            &[
                ("k", 0.98, 0.98, 1.03, 1.03, "sdrk scalar"),
                ("k_scalar", 0.98, 1.21, 1.03, 1.39, "CMSIS-DSP"),
            ],
            "sse2",
        );
        r.extend(results(
            &[
                ("k", 0.50, 0.98, 0.60, 1.03, "sdrk scalar"),
                ("k_scalar", 0.98, 1.21, 1.03, 1.39, "CMSIS-DSP"),
            ],
            "neon",
        ));
        let o = judge_scalars(&r, "{}", NONE, NONE, false).unwrap();
        assert_eq!((o.judged, o.findings.len()), (2, 1), "{:?}", o.findings);
        assert!(
            o.findings[0]
                .message
                .contains("`k` at `sse2` runs the scalar")
        );
        // Listing the kernel does not help: it has a SIMD path at `neon`, so it is not a kernel
        // without a SIMD path at any level, and the list check names it.
        let o = judge_scalars(&r, "{}", K_LISTED, NONE, false).unwrap();
        assert!(o.findings.is_empty(), "{:?}", o.findings);
        let f = check_not_accelerated(&r, K_LISTED);
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(
            f[0].message
                .contains("`k` at `neon` does not run the scalar")
        );
        assert!(f[0].message.contains("remove it from `NOT_ACCELERATED`"));
        // Running the scalar at every level, it passes both.
        let mut all = results(
            &[
                ("k", 0.98, 0.98, 1.03, 1.03, "sdrk scalar"),
                ("k_scalar", 0.98, 1.21, 1.03, 1.39, "CMSIS-DSP"),
            ],
            "sse2",
        );
        all.extend(results(
            &[("k", 0.98, 0.98, 1.03, 1.03, "sdrk scalar")],
            "neon",
        ));
        assert!(
            check_not_accelerated(&all, K_LISTED).is_empty(),
            "{:?}",
            check_not_accelerated(&all, K_LISTED)
        );
        let o = judge_scalars(&all, "{}", K_LISTED, NONE, false).unwrap();
        assert!(o.findings.is_empty(), "{:?}", o.findings);
    }

    #[test]
    fn the_list_check_finds_every_simd_level_that_does_not_run_the_scalar() {
        // A listed entry without a `_scalar` pair is checked as well.
        let r = results(&[("k", 0.90, 1.00, 1.00, 1.00, "sdrk scalar")], "avx2");
        assert_eq!(check_not_accelerated(&r, K_LISTED).len(), 1);
        assert!(
            check_not_accelerated(&r, NONE).is_empty(),
            "{:?}",
            check_not_accelerated(&r, NONE)
        );
        // Another comparison at a SIMD level is a finding as well (R013): a kernel that gets a
        // SIMD path is usually measured against a library then, and the scalar shows only as
        // `sdrk scalar` at 1.00 / 1.00; even a library at 1.00 / 1.00 does not show the scalar.
        for lib in [
            results(&[("k", 0.90, 1.00, 1.00, 1.00, "liquid-dsp")], "avx2"),
            results(&[("k", 1.00, 1.00, 1.00, 1.00, "liquid-dsp")], "neon"),
        ] {
            let f = check_not_accelerated(&lib, K_LISTED);
            assert_eq!(f.len(), 1, "{f:?}");
            assert!(f[0].message.contains("comparison `liquid-dsp`"), "{f:?}");
            assert!(f[0].message.contains("remove it from `NOT_ACCELERATED`"));
        }
        // The levels without SIMD code are not read: our `avx2` build at `avx2-runtime`, the
        // scalar proxy.
        let rt = results(
            &[("k", 0.90, 1.00, 1.00, 1.00, "ours at avx2")],
            "avx2-runtime",
        );
        assert!(
            check_not_accelerated(&rt, K_LISTED).is_empty(),
            "{:?}",
            check_not_accelerated(&rt, K_LISTED)
        );
        let proxy = results(
            &[("k", 0.90, 1.00, 1.00, 1.00, "sdrk scalar")],
            "scalar-a72",
        );
        assert!(
            check_not_accelerated(&proxy, K_LISTED).is_empty(),
            "{:?}",
            check_not_accelerated(&proxy, K_LISTED)
        );
        // A failed record is not a finding of the list.
        let mut failed = Results::new();
        failed.insert(
            "avx2".to_string(),
            BTreeMap::from([("k".to_string(), None)]),
        );
        assert!(
            check_not_accelerated(&failed, K_LISTED).is_empty(),
            "{:?}",
            check_not_accelerated(&failed, K_LISTED)
        );
    }

    /// An entry of `NOT_ACCELERATED` for the tests of [`check_not_accelerated_lists`].
    fn na(
        kernel: &'static str,
        sample_type: &'static str,
        entries: &'static [&'static str],
        scalar_entries: &'static [&'static str],
        reason: &'static str,
        decision: &'static str,
    ) -> crate::not_accelerated::NotAccelerated {
        crate::not_accelerated::NotAccelerated {
            kernel,
            sample_type,
            entries,
            scalar_entries,
            reason,
            decision,
        }
    }

    /// An entry of `SIMD_OWED` for the tests of [`check_not_accelerated_lists`].
    fn owed(
        kernel: &'static str,
        sample_type: &'static str,
        entries: &'static [&'static str],
        issue: u64,
    ) -> crate::not_accelerated::SimdOwed {
        crate::not_accelerated::SimdOwed {
            kernel,
            sample_type,
            entries,
            issue,
        }
    }

    #[test]
    fn the_lists_name_simd_entries_once_with_reasons_decisions_and_issues() {
        use crate::not_accelerated::{NotAccelerated, SimdOwed};
        let check = |n: &[NotAccelerated], o: &[SimdOwed]| check_not_accelerated_lists(n, o);
        let good = [
            na(
                "costas",
                "C32",
                &["costas", "costas_qam16"],
                &["costas_scalar", "costas_qam16_scalar"],
                "a recursion",
                "K-costas-4",
            ),
            na(
                "stereo_pll",
                "f32",
                &[],
                &["stereo_pll_scalar"],
                "a recursion",
                "R013",
            ),
        ];
        let good_owed = [owed("rds_shape", "f32", &["rds_shape"], 353)];
        assert!(
            check(&good, &good_owed).is_empty(),
            "{:?}",
            check(&good, &good_owed)
        );
        // A kernel in both lists, an entry in both, no issue.
        let f = check(&good, &[owed("costas", "C32", &[], 353)]);
        assert_eq!(f.len(), 1, "{f:?}");
        let f = check(&good, &[owed("rds_shape", "f32", &["costas"], 353)]);
        assert_eq!(f.len(), 1, "{f:?}");
        let f = check(&[], &[owed("rds_shape", "f32", &["rds_shape"], 0)]);
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(f[0].message.contains("names no issue"));
    }

    #[test]
    fn a_wrong_entry_of_the_lists_is_one_finding() {
        // An old decision number, written as bytes: test data, no reference.
        const OLD: &str = crate::refs::text(b"D608");
        const COSTAS: &[&str] = &["costas_scalar"];
        let check =
            |n: &[crate::not_accelerated::NotAccelerated]| check_not_accelerated_lists(n, &[]);
        for (bad, what) in [
            (
                na("costas", "C32", &["costas"], COSTAS, "", "K-costas-4"),
                "no reason",
            ),
            // A decision is one `R###` or one `K-…` of the kernel or its family; an old number,
            // a decision of another kernel, a block decision or two references are findings.
            (na("costas", "C32", &["costas"], COSTAS, "r", OLD), OLD),
            (
                na("costas", "C32", &["costas"], COSTAS, "r", "608"),
                "`608`",
            ),
            (
                na("costas", "C32", &["costas"], COSTAS, "r", "K-fft-3"),
                "`K-fft-3`",
            ),
            (
                na("costas", "C32", &["costas"], COSTAS, "r", "K-cost-4"),
                "`K-cost-4`",
            ),
            (
                na("costas", "C32", &["costas"], COSTAS, "r", "B-costas-1"),
                "`B-costas-1`",
            ),
            (
                na("costas", "C32", &["costas"], COSTAS, "r", "R013 K-costas-4"),
                "`R013 K-costas-4`",
            ),
            (
                na("costas", "c32", &["costas"], COSTAS, "r", "K-costas-4"),
                "unknown sample type",
            ),
            (
                na(
                    "costas",
                    "C32",
                    &["costas_scalar"],
                    COSTAS,
                    "r",
                    "K-costas-4",
                ),
                "not a SIMD entry",
            ),
            (
                na("costas", "C32", &["no_such_entry"], &[], "r", "K-costas-4"),
                "not a SIMD entry",
            ),
            (
                na(
                    "costas",
                    "C32",
                    &["costas", "costas"],
                    COSTAS,
                    "r",
                    "K-costas-4",
                ),
                "listed twice",
            ),
            // R009: the scalar entries are scalar entries of the table, and a listed SIMD entry
            // with a scalar entry names it.
            (
                na("costas", "C32", &[], &["costas"], "r", "K-costas-4"),
                "not a scalar entry",
            ),
            (
                na("costas", "C32", &[], &["no_such_scalar"], "r", "K-costas-4"),
                "not a scalar entry",
            ),
            (
                na("costas", "C32", &["costas"], &[], "r", "K-costas-4"),
                "but not its scalar entry `costas_scalar`",
            ),
        ] {
            let f = check(&[bad]);
            assert_eq!(f.len(), 1, "{what}: {f:?}");
            assert!(f[0].message.contains(what), "{what}: {f:?}");
        }
    }

    #[test]
    fn the_committed_lists_pass_their_static_check() {
        let f = check_not_accelerated_lists(
            crate::not_accelerated::NOT_ACCELERATED,
            crate::not_accelerated::SIMD_OWED,
        );
        assert!(f.is_empty(), "{f:?}");
    }

    #[test]
    fn a_cycle_waiver_must_name_an_open_issue_and_must_not_be_stale() {
        let fb = ("k_scalar", 0.51, 0.70, 0.58, 0.91, "CMSIS-DSP");
        let slow = results(&[("k", 0.52, 0.70, 0.56, 0.79, "volk"), fb], "sse2");
        let w = |t: &str| {
            format!(r#"{{"k": {{"sse2": {{"status": "release", "cycle_waiver": "{t}"}}}}}}"#)
        };
        let o = judge_scalars(&slow, &w("store-bound, #9"), NONE, NONE, false).unwrap();
        assert_eq!((o.findings.len(), o.waived.len()), (0, 1));
        let o = judge_scalars(&slow, &w("store-bound, no issue named"), NONE, NONE, false).unwrap();
        assert!(o.findings[0].message.contains("names no issue"));
        let o = judge_scalars(&slow, &w("store-bound"), NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1);
        let fast = results(&[("k", 0.50, 0.70, 0.56, 0.79, "volk"), fb], "sse2");
        let o = judge_scalars(&fast, &w("see #9"), NONE, NONE, false).unwrap();
        assert!(o.findings[0].message.contains("remove the waiver"));
        let none = results(&[("j", 0.50, 0.70, 0.56, 0.79, "volk")], "sse2");
        let o = judge_scalars(&none, &w("see #9"), NONE, NONE, false).unwrap();
        assert_eq!(o.findings.len(), 1);
        // A selection judges only the pairs it has.
        let o = judge_scalars(&none, &w("see #9"), NONE, NONE, true).unwrap();
        assert_eq!(o.findings.len(), 0);
        assert!(cycle_waivers(r#"{"k": {"sse2": {"cycle_waiver": 1}}}"#).is_err());
    }

    #[test]
    fn release_needs_both_models_within_the_limit() {
        let l = limits_with(r#""k": {"sse2": {"status": "release"}}"#);
        // 1.10 on both: passes (at the limit), with a remark only above warn.
        let g = gate(&results(&[("k", 1.10, 1.0, 1.0, 1.0, "volk")], "sse2"), &l);
        assert_eq!((g.judged, g.findings.len(), g.goal), (1, 0, 0));
        assert_eq!(g.warnings, Vec::<String>::new());
        // Over the cap on the reference model only, then on the counter-model only.
        let g = gate(&results(&[("k", 1.2, 1.0, 0.9, 1.0, "volk")], "sse2"), &l);
        assert_eq!(g.findings.len(), 1);
        assert!(g.findings[0].message.contains("1.20 / 0.90"));
        assert!(g.findings[0].message.contains("release limit of 1.10x"));
        let g = gate(
            &results(&[("k", 0.9, 1.0, 1.1001, 1.0, "volk")], "sse2"),
            &l,
        );
        assert_eq!(g.findings.len(), 1);
        assert!(g.findings[0].message.contains("1.1001"));
        // At the goal on both models.
        let g = gate(&results(&[("k", 0.9, 1.0, 1.0, 1.0, "volk")], "sse2"), &l);
        assert_eq!((g.findings.len(), g.goal), (0, 1));
    }

    #[test]
    fn dev_is_judged_with_the_dev_limit_and_reported_when_ready_for_release() {
        // Above 1.10 a `dev` entry says why (R017).
        let l = limits_with(
            r#""k": {"sse2": {"status": "dev", "slower_because": "more work: the NaN rule, #9"}}"#,
        );
        let g = gate(&results(&[("k", 1.4, 1.0, 1.3, 1.0, "volk")], "sse2"), &l);
        assert_eq!(g.findings.len(), 0);
        assert!(g.warnings[0].contains("above 1.10x (dev limit 1.50x)"));
        let g = gate(&results(&[("k", 1.6, 1.0, 1.3, 1.0, "volk")], "sse2"), &l);
        assert_eq!(g.findings.len(), 1);
        let g = gate(&results(&[("k", 1.05, 1.0, 1.0, 1.0, "volk")], "sse2"), &l);
        assert!(g.warnings[0].contains("ready to be promoted"));
    }

    #[test]
    fn info_is_not_judged_and_a_missing_entry_fails() {
        let l =
            limits_with(r#""k": {"sse2": {"status": "info", "info_reason": "no fair reference"}}"#);
        let g = gate(&results(&[("k", 9.0, 1.0, 9.0, 1.0, "volk")], "sse2"), &l);
        assert_eq!((g.judged, g.findings.len()), (0, 0));
        let g = gate(&results(&[("j", 1.0, 1.0, 1.0, 1.0, "volk")], "sse2"), &l);
        assert_eq!(g.findings.len(), 1);
        assert!(
            g.findings[0]
                .message
                .contains("no entry in benches/limits.json")
        );
    }

    #[test]
    fn a_waiver_covers_an_exceedance_only_with_an_issue() {
        // A `dev` entry above the dev limit, awaiting the maintainer's decision (R022).
        let slow = results(&[("k", 1.6, 1.0, 1.0, 1.0, "volk")], "sse2");
        let w = |t: &str| {
            limits_with(&format!(
                r#""k": {{"sse2": {{"status": "dev", "waiver": "{t}, awaiting the maintainer's decision"}}}}"#
            ))
        };
        let g = gate(&slow, &w("slow loads, #9"));
        assert_eq!(
            (g.findings.len(), g.waived.len()),
            (0, 1),
            "{:?}",
            g.findings
        );
        let g = gate(&slow, &w("slow loads, no issue named"));
        assert_eq!(g.findings.len(), 1);
        assert!(
            g.findings[0].message.contains("names its open issue"),
            "{:?}",
            g.findings
        );
        // A waiver without an issue keeps no entry above its cap.
        let g = gate(&slow, &w("the reference computes in f64"));
        assert_eq!((g.findings.len(), g.waived.len()), (1, 0));
        // A decision alone does not do.
        let g = gate(&slow, &w("no unsafe token made without detection (K-k-1)"));
        assert_eq!((g.findings.len(), g.waived.len()), (1, 0));
        assert!(
            g.findings[0].message.contains("names its open issue"),
            "{:?}",
            g.findings
        );
        // A waiver of an entry within its limit is reported, not failed.
        let fast = results(&[("k", 1.0, 1.0, 1.0, 1.0, "volk")], "sse2");
        let g = gate(&fast, &w("see #9"));
        assert_eq!(g.findings.len(), 0);
        assert!(g.warnings[0].contains("no longer needed"));
    }

    /// `avx2` with `k` against the library `volk` at 1.00 cycles per sample on both models, and
    /// `avx2-runtime` with `k` at `ours` cycles per sample on both models against our `avx2`
    /// build at 0.90.
    fn run_time(ours: (f64, f64), avx2_comparison: &str) -> Results {
        let mut r = results(&[("k", 0.9, 1.0, 0.9, 1.0, avx2_comparison)], "avx2");
        let mut rt = results(
            &[("k", ours.0, 0.9, ours.1, 0.9, "ours at avx2")],
            RUNTIME_LEVEL,
        );
        if let Some(Some(k)) = rt.get_mut(RUNTIME_LEVEL).and_then(|rows| rows.get_mut("k")) {
            let lib = r["avx2"]["k"].as_ref().unwrap();
            k.judged_against = Some((lib.compared_with.clone(), lib.comparison_kind));
        }
        r.extend(rt);
        r
    }

    #[test]
    fn the_run_time_level_is_judged_against_the_library_of_the_avx2_record() {
        let l = limits_with(
            r#""k": {"avx2": {"status": "release"}, "avx2-runtime": {"status": "release"}}"#,
        );
        // 1.20 / 1.15 of our avx2 build is information: 1.08 / 1.035 of the library passes.
        let g = gate(&run_time((1.08, 1.035), "volk"), &l);
        assert_eq!((g.judged, g.findings.len()), (2, 0), "{:?}", g.findings);
        // Above the release limit of the library on one model fails and names the library.
        let g = gate(&run_time((1.12, 1.0), "volk"), &l);
        assert_eq!(g.findings.len(), 1);
        let m = &g.findings[0].message;
        assert!(
            m.contains("`k` at `avx2-runtime`") && m.contains("`volk`"),
            "{m}"
        );
        assert!(
            m.contains("1.12 / 1.00") && m.contains("release limit of 1.10x"),
            "{m}"
        );
        assert!(!m.contains("our avx2 build"), "{m}");
        // `dev` with the dev limit, and the remark of an entry ready for release.
        let dev = limits_with(
            r#""k": {"avx2": {"status": "release"}, "avx2-runtime": {"status": "dev", "waiver": "not faster yet, #9"}}"#,
        );
        let g = gate(&run_time((1.4, 1.0), "volk"), &dev);
        assert_eq!(g.findings.len(), 0);
        let g = gate(&run_time((1.05, 1.0), "volk"), &dev);
        assert!(
            g.warnings[0].contains("ready to be promoted"),
            "{:?}",
            g.warnings
        );
        // At the goal against the library counts, whatever our avx2 build gives.
        let g = gate(&run_time((0.95, 0.95), "volk"), &l);
        assert_eq!(g.goal, 2);
        // No entry of its own fails, as at every level.
        let only_avx2 = limits_with(r#""k": {"avx2": {"status": "release"}}"#);
        let g = gate(&run_time((1.0, 1.0), "volk"), &only_avx2);
        assert!(
            g.findings[0]
                .message
                .contains("no entry in benches/limits.json")
        );
    }

    #[test]
    fn the_run_time_level_takes_the_accuracy_of_the_library_from_the_avx2_record() {
        let l = limits_with(
            r#""k": {"avx2": {"status": "release"}, "avx2-runtime": {"status": "release"}}"#,
        );
        let r = |lib: f64| {
            let r = with_snr(run_time((1.0, 1.0), "volk"), "avx2", "k", Some((lib, lib)));
            with_snr(r, RUNTIME_LEVEL, "k", Some((100.0, 100.0)))
        };
        // Ours 100 dB at the run-time level against 101 dB of the library passes, 101.5 fails
        // (the comparison of the run-time record, our avx2 build, is not used).
        assert_eq!(gate(&r(101.0), &l).findings.len(), 0);
        let g = gate(&r(101.5), &l);
        assert!(g.findings[0].message.contains("below the comparison"));
        assert!(g.findings[0].message.contains("101.5 dB"));
        // An accuracy trade holds at the run-time level as at every level.
        let trade = limits_with(
            r#""k": {"avx2": {"status": "release"}, "avx2-runtime": {"status": "release", "accuracy_trade": "exact against 82.6 dB"}}"#,
        );
        let r = with_snr(
            with_snr(
                run_time((1.15, 1.0), "volk"),
                "avx2",
                "k",
                Some((999.0, 82.6)),
            ),
            RUNTIME_LEVEL,
            "k",
            Some((999.0, 999.0)),
        );
        let g = gate(&r, &trade);
        assert_eq!(
            (g.findings.len(), g.traded.len()),
            (0, 1),
            "{:?}",
            g.findings
        );
    }

    #[test]
    fn the_run_time_level_without_a_library_at_avx2_is_info() {
        let rt = |status: &str| {
            let reason = if status == "info" {
                r#", "info_reason": "x""#
            } else {
                ""
            };
            limits_with(&format!(
                r#""k": {{"avx2": {{"status": "info", "info_reason": "x"}}, "avx2-runtime": {{"status": "{status}"{reason}}}}}"#
            ))
        };
        let r = run_time((1.0, 1.0), OWN_SCALAR);
        for status in ["release", "dev"] {
            let g = gate(&r, &rt(status));
            assert_eq!(g.findings.len(), 1, "{status}");
            assert!(
                g.findings[0]
                    .message
                    .contains("judged against our own code"),
                "{}",
                g.findings[0].message
            );
        }
        let g = gate(&r, &rt("info"));
        assert_eq!((g.judged, g.findings.len()), (0, 0));
    }

    /// `k` compared with our own scalar (`ours` on both models, the scalar at 1.0) and `k_scalar`
    /// with the library `lib` (the scalar at 1.0, the library at 2.0) at `level`.
    fn with_scalar_opponent(level: &str, ours: (f64, f64), lib: &str) -> Results {
        results(
            &[
                ("k", ours.0, 1.0, ours.1, 1.0, OWN_SCALAR),
                ("k_scalar", 1.0, 2.0, 1.0, 2.0, lib),
            ],
            level,
        )
    }

    #[test]
    fn check_b_judges_a_simd_entry_against_the_opponent_of_its_scalar_entry() {
        // R007: `k` compares with our scalar; the library of `k_scalar` at the level judges it,
        // with the cycles and the SNR of the `_scalar` record.
        let lim = |status: &str| {
            limits_with(&format!(
                r#""k": {{"sse2": {{"status": {}}}}}, "k_scalar": {{"sse2": {{"status": {INFO}}}}}"#,
                quoted(status)
            ))
        };
        // 0.5 / 0.5 of the scalar, 0.25 / 0.25 of the library: release at the goal.
        let r = with_scalar_opponent("sse2", (0.5, 0.5), "a library");
        let g = gate(&r, &lim("release"));
        assert_eq!(
            (g.judged, g.goal, g.findings.len()),
            (1, 1, 0),
            "{:?}",
            g.findings
        );
        let mut r = r;
        let judged = judged_record(
            &r,
            None,
            &Limits::parse(&lim("release")).unwrap(),
            "k",
            "sse2",
            r["sse2"]["k"].as_ref().unwrap(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(judged.compared_with, "a library");
        assert_eq!(judged.comparison_kind, Some(ComparisonKind::Library));
        assert_eq!(
            (judged.reference.comparison, judged.reference.ratio),
            (2.0, 0.25)
        );
        // Above the release limit of the library on one model fails and names the library: 2.4
        // of the scalar's 1.0 is 1.20 of the library's 2.0.
        r = with_scalar_opponent("sse2", (2.4, 0.5), "a library");
        let g = gate(&r, &lim("release"));
        assert_eq!(g.findings.len(), 1, "{:?}", g.findings);
        let msg = &g.findings[0].message;
        assert!(
            msg.contains("`k` at `sse2`")
                && msg.contains("`a library`")
                && msg.contains("1.20 / 0.25"),
            "{msg}"
        );
        // `dev` with the dev limit and its waiver; `info` is not judged.
        let dev = limits_with(&format!(
            r#""k": {{"sse2": {{"status": "dev", "waiver": "not faster yet, #9"}}}}, "k_scalar": {{"sse2": {{"status": {INFO}}}}}"#
        ));
        let g = gate(&r, &dev);
        assert_eq!((g.judged, g.findings.len()), (1, 0), "{:?}", g.findings);
        assert_eq!(gate(&r, &lim("info")).judged, 0);
        // The accuracy of the library comes from the `_scalar` record too.
        let r = with_snr(
            with_snr(
                with_scalar_opponent("sse2", (0.5, 0.5), "a library"),
                "sse2",
                "k",
                Some((80.0, 80.0)),
            ),
            "sse2",
            "k_scalar",
            Some((80.0, 90.0)),
        );
        let g = gate(&r, &lim("release"));
        assert_eq!(g.findings.len(), 1, "{:?}", g.findings);
        assert!(
            g.findings[0].message.contains("90.0 dB"),
            "{}",
            g.findings[0].message
        );
        // Without a library at the `_scalar` entry the comparison stays our own scalar, which
        // never gives a status (R008).
        let r = with_scalar_opponent("sse2", (0.5, 0.5), OWN_SCALAR);
        let g = gate(&r, &lim("release"));
        assert_eq!(g.findings.len(), 1, "{:?}", g.findings);
        // Check A is unchanged: the pair compares the SIMD entry with its scalar's own cycles.
        let r = with_scalar_opponent("sse2", (1.2, 0.5), "a library");
        let pair = pairs(&r);
        assert_eq!(pair.len(), 1);
        assert!(!pair[0].holds() && !pair[0].delegated(), "{pair:?}");
    }

    #[test]
    fn check_b_judges_the_run_time_level_through_the_avx2_record_judged_against_the_scalar_opponent()
     {
        let lim = |rt: &str| {
            limits_with(&format!(
                r#""k": {{"avx2": {{"status": "release"}}, "avx2-runtime": {{"status": {}}}}}, "k_scalar": {{"avx2": {{"status": {INFO}}}, "avx2-runtime": {{"status": {INFO}}}}}"#,
                quoted(rt)
            ))
        };
        let mut r = with_scalar_opponent("avx2", (0.5, 0.5), "a library");
        let mut rt = results(
            &[
                ("k", 2.1, 0.5, 0.6, 0.5, "ours at avx2"),
                ("k_scalar", 1.0, 1.0, 1.0, 1.0, "ours at avx2"),
            ],
            RUNTIME_LEVEL,
        );
        let named = |rt: &mut Results, name: &str, kind| {
            if let Some(Some(k)) = rt.get_mut(RUNTIME_LEVEL).and_then(|rows| rows.get_mut("k")) {
                k.judged_against = Some((name.to_string(), kind));
            }
        };
        // The record names the comparison of the `avx2` record as measured, our scalar.
        named(&mut rt, OWN_SCALAR, Some(ComparisonKind::OwnScalar));
        r.extend(rt.clone());
        // 2.1 / 0.6 against the library's 2.0 / 2.0: 1.05 / 0.30, release.
        let g = gate(&r, &lim("release"));
        assert_eq!((g.judged, g.findings.len()), (2, 0), "{:?}", g.findings);
        // A record that names another comparison fails, as before.
        named(&mut rt, "a library", Some(ComparisonKind::Library));
        r.extend(rt);
        let g = gate(&r, &lim("release"));
        assert_eq!(g.findings.len(), 1, "{:?}", g.findings);
        assert!(
            g.findings[0].message.contains("measure it again"),
            "{}",
            g.findings[0].message
        );
        // Without a library at `k_scalar` of `avx2` the entry is judged against our own code.
        let mut r = with_scalar_opponent("avx2", (0.5, 0.5), OWN_SCALAR);
        let mut rt = results(&[("k", 1.0, 0.5, 0.6, 0.5, "ours at avx2")], RUNTIME_LEVEL);
        named(&mut rt, OWN_SCALAR, Some(ComparisonKind::OwnScalar));
        r.extend(rt);
        let g = gate(&r, &lim("release"));
        assert!(
            g.findings
                .iter()
                .any(|f| f.message.contains("`k` at `avx2-runtime`")
                    && f.message.contains("judged against our own code")),
            "{:?}",
            g.findings
        );
    }

    #[test]
    fn check_b_requires_the_unequal_mark_where_the_scalar_opponent_is_portable_c() {
        // `biquad_cq15` compares with our scalar; `biquad_cq15_scalar` with CMSIS-DSP's generic
        // C, built as scalar code: judged, the SIMD entry is an unequal comparison (R007, R009).
        let plan = PLANS.iter().find(|p| p.level == "sse2").unwrap();
        let spec = KERNELS.iter().find(|s| s.name == "biquad_cq15").unwrap();
        assert_eq!(comparisons(plan, spec).0, Reference::Scalar);
        let (gate, opponent) = judged_comparison(plan, spec);
        assert_eq!(
            (gate, opponent.name),
            (Reference::Cmsis, "biquad_cq15_scalar")
        );
        let text = limits_text(&[
            ("biquad_cq15", "sse2", "release"),
            ("biquad_cq15", "avx2", "release+unequal"),
            ("biquad_cq15", "avx2-runtime", "release"),
        ]);
        let f = check_reference_levels(&Limits::parse(&text).unwrap());
        let messages: Vec<&str> = f.iter().map(|f| f.message.as_str()).collect();
        assert_eq!(f.len(), 2, "{messages:#?}");
        for level in ["sse2", "avx2-runtime"] {
            assert!(
                messages.iter().any(|m| m
                    .starts_with(&format!("`biquad_cq15` at `{level}` is `release`"))
                    && m.contains("(`cmsis`) is built for `scalar`")),
                "{level}: {messages:#?}"
            );
        }
        // No status against our own code: the static check accepts the judged entries.
        assert_eq!(
            check_comparisons(&Limits::parse(&text).unwrap()),
            Vec::new()
        );
    }

    #[test]
    fn the_run_time_level_takes_the_avx2_record_from_the_committed_results() {
        let l = limits_with(
            r#""k": {"avx2": {"status": "release"}, "avx2-runtime": {"status": "release"}}"#,
        );
        let both = run_time((1.0, 1.0), "volk");
        let mut alone = both.clone();
        alone.remove("avx2");
        let limits = Limits::parse(&l).unwrap();
        // Without an `avx2` record a judged entry fails, an `info` entry is not judged.
        let g = judge_release(&alone, None, &limits, true);
        assert_eq!(g.findings.len(), 1);
        assert!(g.findings[0].message.contains("no simulated `avx2` record"));
        let info = Limits::parse(&limits_with(
            r#""k": {"avx2-runtime": {"status": "info", "info_reason": "x"}}"#,
        ))
        .unwrap();
        assert_eq!(judge_release(&alone, None, &info, true).findings.len(), 0);
        // The committed results give the library's cycles.
        let g = judge_release(&alone, Some(&both), &limits, true);
        assert_eq!((g.judged, g.findings.len()), (1, 0), "{:?}", g.findings);
        // Other core models are a finding.
        let mut other = both.clone();
        if let Some(Some(a)) = other.get_mut("avx2").and_then(|rows| rows.get_mut("k")) {
            a.reference.cpu = "znver3".into();
        }
        let g = judge_release(&alone, Some(&other), &limits, true);
        assert!(g.findings[0].message.contains("simulated on `znver3`"));
    }

    #[test]
    fn a_listed_entry_needs_a_simulated_record_unless_the_results_are_a_selection() {
        let l = limits_with(
            r#""k": {"sse2": {"status": "release"}}, "m": {"sse2": {"status": "info", "info_reason": "x"}}"#,
        );
        let r = results(&[("j", 1.0, 1.0, 1.0, 1.0, "volk")], "sse2");
        let limits = Limits::parse(&l).unwrap();
        let g = judge_release(&r, None, &limits, false);
        // `j` has no entry, `k` has no record; `m` is `info`.
        assert_eq!(g.findings.len(), 2);
        assert!(g.findings.iter().any(|f| {
            f.message
                .contains("`k` at `sse2` has an entry but no record")
        }));
        let g = judge_release(&r, None, &limits, true);
        assert_eq!(g.findings.len(), 1);
        // A record that failed is a finding even in a selection.
        let mut failed = r.clone();
        failed.get_mut("sse2").unwrap().insert("k".into(), None);
        let g = judge_release(&failed, None, &limits, true);
        assert!(
            g.findings
                .iter()
                .any(|f| f.message.contains("no simulation"))
        );
        // A level with a core model that the results lack as a whole (a lost partition) is a
        // finding, except in a selection; a level without a core model is not judged here.
        let l = limits_with(r#""k": {"neon": {"status": "release"}}"#);
        let g = gate(&results(&[], "sse2"), &l);
        assert_eq!(g.findings.len(), 1);
        assert!(
            g.findings[0].message.contains("no level `neon`"),
            "{:?}",
            g.findings
        );
        let limits = Limits::parse(&l).unwrap();
        assert_eq!(
            judge_release(&results(&[], "sse2"), None, &limits, true)
                .findings
                .len(),
            0
        );
        let l = limits_with(r#""k": {"m4": {"status": "release"}}"#);
        assert_eq!(gate(&results(&[], "sse2"), &l).findings.len(), 0);
    }

    #[test]
    fn the_snr_of_both_sides_is_read_from_the_record() {
        let doc = r#"{"levels": {"sse2": {"entries": {
            "k": {"compared_with": "volk", "snr_db": {"ours": 999.0, "comparison": 82.64},
                  "reference_model": {"cpu": "skylake", "ours": {"cycles_per_sample": 1.0}, "comparison": {"cycles_per_sample": 1.0}, "ratio": 1.0},
                  "counter_model": {"cpu": "znver2", "ours": {"cycles_per_sample": 1.0}, "comparison": {"cycles_per_sample": 1.0}, "ratio": 1.0}},
            "j": {"compared_with": "volk",
                  "reference_model": {"cpu": "skylake", "ours": {"cycles_per_sample": 1.0}, "comparison": {"cycles_per_sample": 1.0}, "ratio": 1.0},
                  "counter_model": {"cpu": "znver2", "ours": {"cycles_per_sample": 1.0}, "comparison": {"cycles_per_sample": 1.0}, "ratio": 1.0}}}}}}"#;
        let mut r = Results::new();
        add_results(Path::new("x.json"), doc, &mut r).unwrap();
        let k = r["sse2"]["k"].as_ref().unwrap().snr.unwrap();
        assert_eq!((k.ours, k.comparison), (999.0, 82.64));
        assert!(k.describe().contains("exact against 82.6 dB"));
        assert!(r["sse2"]["j"].as_ref().unwrap().snr.is_none());
        assert_eq!(snr_text(999.0), "exact");
        assert_eq!(snr_text(41.64), "41.6");
    }

    #[test]
    fn the_accuracy_may_be_at_most_one_db_below_the_comparison() {
        let l = limits_with(r#""k": {"sse2": {"status": "release"}}"#);
        let fast = || results(&[("k", 1.0, 1.0, 1.0, 1.0, "volk")], "sse2");
        // 1 dB below passes, more fails; above passes.
        for (ours, ok) in [(99.0, true), (98.99, false), (120.0, true), (60.0, false)] {
            let g = gate(&with_snr(fast(), "sse2", "k", Some((ours, 100.0))), &l);
            assert_eq!(g.findings.is_empty(), ok, "{ours}: {:?}", g.findings);
            if !ok {
                assert!(g.findings[0].message.contains("below the comparison"));
                assert!(g.findings[0].message.contains("R025"));
            }
        }
        // `dev` is judged as well, `info` is not.
        let dev = limits_with(r#""k": {"sse2": {"status": "dev"}}"#);
        let low = || with_snr(fast(), "sse2", "k", Some((90.0, 100.0)));
        assert_eq!(gate(&low(), &dev).findings.len(), 1);
        let info = limits_with(r#""k": {"sse2": {"status": "info", "info_reason": "x"}}"#);
        assert_eq!(gate(&low(), &info).findings.len(), 0);
        // A judged record without the accuracy fails.
        let g = gate(&with_snr(fast(), "sse2", "k", None), &l);
        assert!(g.findings[0].message.contains("no accuracy"));
    }

    #[test]
    fn a_drop_of_the_snr_of_ours_below_main_fails_unless_an_accuracy_waiver_names_an_issue() {
        let rows = || {
            results(
                &[
                    ("a", 1.0, 1.0, 1.0, 1.0, "volk"),
                    ("b", 1.0, 1.0, 1.0, 1.0, "volk"),
                    ("c", 1.0, 1.0, 1.0, 1.0, "volk"),
                    ("x", 1.0, 1.0, 1.0, 1.0, "volk"),
                ],
                "sse2",
            )
        };
        let snr = |r: Results, dbs: [f64; 4]| {
            ["a", "b", "c", "x"]
                .iter()
                .zip(dbs)
                .fold(r, |r, (e, db)| with_snr(r, "sse2", e, Some((db, 100.0))))
        };
        let main = snr(rows(), [120.0, 120.0, 120.0, 999.0]);
        let drops = |now: &Results, limits: &str| {
            check_snr_drops(
                now,
                &main,
                "origin/main",
                &Limits::parse(&limits_with(limits)).unwrap(),
            )
        };
        let none = r#""k": {"sse2": {"status": "release"}}"#;
        // The records of main pass; the exact `x` is compared on neither side.
        let d = drops(&main, none);
        assert_eq!((d.compared, d.findings.len(), d.waived.len()), (3, 0, 0));
        // `a` 1.01 dB lower fails, `b` exactly 1 dB lower and the raise of `c` pass, and so
        // does `x`, exact on both sides.
        let now = snr(rows(), [118.99, 119.0, 140.0, 999.0]);
        let d = drops(&now, none);
        assert_eq!(d.findings.len(), 1, "{:?}", d.findings);
        let m = &d.findings[0].message;
        assert!(m.starts_with("`a` at `sse2`: the SNR of ours is 118.99 dB, 1.01 dB below the 120.00 dB of the records of `origin/main`"), "{m}");
        assert!(m.contains("R025") && m.contains("accuracy_waiver"), "{m}");
        // An `accuracy_waiver` that names an issue covers the drop; one that names none does not.
        let w = |t: &str| {
            format!(r#""a": {{"sse2": {{"status": "release", "accuracy_waiver": "{t}"}}}}"#)
        };
        let d = drops(&now, &w("the drop of #12"));
        assert_eq!((d.findings.len(), d.waived.len()), (0, 1));
        assert!(
            d.waived[0].contains("accuracy waiver: the drop of #12"),
            "{:?}",
            d.waived
        );
        let d = drops(&now, &w("no issue named"));
        assert_eq!((d.findings.len(), d.waived.len()), (1, 0));
        assert!(
            d.findings[0].message.contains("names no issue"),
            "{:?}",
            d.findings
        );
        // The waiver of another level covers nothing.
        let d = drops(
            &now,
            r#""a": {"neon": {"status": "release", "accuracy_waiver": "see #12"}}"#,
        );
        assert_eq!(d.findings.len(), 1);
        // An entry that main does not have, or without an SNR, is left out.
        let d = check_snr_drops(
            &now,
            &Results::new(),
            "origin/main",
            &Limits::parse(&limits_with(none)).unwrap(),
        );
        assert_eq!((d.compared, d.findings.len()), (0, 0));
        // A record that lost the `snr_db` main holds fails, and a waiver does not cover it;
        // an entry without `snr_db` on main is left out.
        let lost = with_snr(now.clone(), "sse2", "c", None);
        let waived = w("the drop of #12");
        for limits in [none, waived.as_str()] {
            let d = drops(&lost, limits);
            let m: Vec<&str> = d.findings.iter().map(|f| f.message.as_str()).collect();
            assert_eq!(m.len(), 1 + usize::from(limits == none), "{m:?}");
            assert!(
                m.iter().any(|m| m.starts_with("`c` at `sse2`: the record has no `snr_db`, the records of `origin/main` hold it (120.0 dB of ours)")),
                "{m:?}"
            );
        }
        let d = check_snr_drops(
            &now,
            &with_snr(main.clone(), "sse2", "a", None),
            "origin/main",
            &Limits::parse(&limits_with(none)).unwrap(),
        );
        assert_eq!((d.compared, d.findings.len()), (2, 0), "{:?}", d.findings);
        // The drop itself, in hundredths of a dB.
        assert_eq!(
            snr_drop(120.0, 118.99).map(|d| (d * 100.0).round()),
            Some(101.0)
        );
        assert_eq!(snr_drop(999.0, 50.0), Some(949.0));
        for (before, now) in [
            (120.0, 119.0),
            (119.3, 118.3),
            (100.0, 130.0),
            (50.0, 999.0),
            (999.0, 999.0),
            (999.0, 998.0),
            (f64::INFINITY, 50.0),
            (50.0, f64::NAN),
        ] {
            assert_eq!(snr_drop(before, now), None, "{before} -> {now}");
        }
    }

    #[test]
    fn an_exact_entry_that_becomes_inexact_drops_from_999() {
        let snr = |dbs: [f64; 2]| {
            let r = results(
                &[
                    ("a", 1.0, 1.0, 1.0, 1.0, "volk"),
                    ("x", 1.0, 1.0, 1.0, 1.0, "volk"),
                ],
                "sse2",
            );
            ["a", "x"]
                .iter()
                .zip(dbs)
                .fold(r, |r, (e, db)| with_snr(r, "sse2", e, Some((db, 100.0))))
        };
        let main = snr([120.0, 999.0]);
        let drops = |now: &Results, limits: &str| {
            check_snr_drops(
                now,
                &main,
                "origin/main",
                &Limits::parse(&limits_with(limits)).unwrap(),
            )
        };
        let none = r#""k": {"sse2": {"status": "release"}}"#;
        // Exact on both sides, `x` is not compared.
        let d = drops(&main, none);
        assert_eq!((d.compared, d.findings.len()), (1, 0), "{:?}", d.findings);
        // An exact entry that becomes inexact drops from 999 and fails unless waived; an entry
        // that becomes exact is a raise.
        let inexact = snr([999.0, 60.0]);
        let d = drops(&inexact, none);
        assert_eq!((d.compared, d.findings.len()), (2, 1), "{:?}", d.findings);
        let m = &d.findings[0].message;
        assert!(m.starts_with("`x` at `sse2`: the SNR of ours is 60.00 dB, 939.00 dB below the 999.00 dB of the records of `origin/main`"), "{m}");
        let d = drops(
            &inexact,
            r#""x": {"sse2": {"status": "release", "accuracy_waiver": "see #12"}}"#,
        );
        assert_eq!(
            (d.findings.len(), d.waived.len()),
            (0, 1),
            "{:?}",
            d.findings
        );
    }

    #[test]
    fn the_accuracy_guard_fails_when_the_records_of_main_cannot_be_read() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cycles");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("x86_64.json"), "{}").unwrap();
        let now = results(&[("a", 1.0, 1.0, 1.0, 1.0, "volk")], "sse2");
        let limits =
            Limits::parse(&limits_with(r#""a": {"sse2": {"status": "release"}}"#)).unwrap();
        let f = against_main(root.path(), &dir, "no-such-rev", &now, &limits).unwrap();
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(
            f[0].message.starts_with("the accuracy regression guard (R025) needs the committed records of `no-such-rev`, which cannot be read"),
            "{f:?}"
        );
    }

    #[test]
    fn an_accuracy_waiver_covers_only_the_accuracy_and_needs_an_issue() {
        let w = |t: &str| {
            limits_with(&format!(
                r#""k": {{"sse2": {{"status": "release", "accuracy_waiver": "{t}"}}}}"#
            ))
        };
        let low = |ours_ref: f64| {
            with_snr(
                results(&[("k", ours_ref, 1.0, 1.0, 1.0, "volk")], "sse2"),
                "sse2",
                "k",
                Some((90.0, 100.0)),
            )
        };
        let g = gate(&low(1.0), &w("see #9"));
        assert_eq!((g.findings.len(), g.waived.len()), (0, 1));
        assert!(g.waived[0].contains("accuracy waiver: see #9"));
        let g = gate(&low(1.0), &w("no issue named"));
        assert!(g.findings[0].message.contains("names no issue"));
        let g = gate(&low(1.0), &w("the contract fixes the order (K-k-1)"));
        assert!(g.findings[0].message.contains("names no issue"));
        // It does not cover the cycles.
        let g = gate(&low(1.3), &w("see #9"));
        assert_eq!(g.findings.len(), 1);
        assert!(g.findings[0].message.contains("release limit"));
        // Within the margin it is a remark.
        let ok = with_snr(
            results(&[("k", 1.0, 1.0, 1.0, 1.0, "volk")], "sse2"),
            "sse2",
            "k",
            Some((100.0, 100.0)),
        );
        let g = gate(&ok, &w("see #9"));
        assert_eq!(g.findings.len(), 0);
        assert!(g.warnings[0].contains("accuracy waiver is no longer needed"));
    }

    #[test]
    fn an_unfused_contract_admits_two_db_above_the_floor_and_names_its_decision() {
        let judge_at = |cycles: f64, fields: &str, ours: f64, comparison: f64| {
            let limits = limits_with(&format!(
                r#""k": {{"sse2": {{"status": "release"{fields}}}}}"#
            ));
            let r = with_snr(
                results(&[("k", cycles, 1.0, 1.0, 1.0, "volk")], "sse2"),
                "sse2",
                "k",
                Some((ours, comparison)),
            );
            gate(&r, &limits)
        };
        let judge = |fields: &str, ours, comparison| judge_at(1.0, fields, ours, comparison);
        let unfused = r#", "accuracy_unfused": "equal bits on every level (K-k-1)""#;
        let g = judge(unfused, 150.0, 151.7);
        assert_eq!((g.findings.len(), g.waived.len()), (0, 0));
        assert!(g.warnings[0].contains("forbids fused operations"));
        // Without the field, below the floor or beyond 2 dB it fails.
        assert_eq!(judge("", 150.0, 151.7).findings.len(), 1);
        for (fields, ours, comparison, why) in [
            (unfused, 139.9, 141.5, "below 140 dB"),
            (unfused, 150.0, 152.1, "more than 2 dB"),
        ] {
            let g = judge(fields, ours, comparison);
            assert_eq!(g.findings.len(), 1, "{why}");
            assert!(g.findings[0].message.contains(why), "{why}");
        }
        // It does not cover the cycles.
        let g = judge_at(1.3, unfused, 150.0, 151.7);
        assert_eq!(g.findings.len(), 1);
        assert!(g.findings[0].message.contains("release limit"));
        // Its text names a decision of the kernel of the entry.
        for (entry, text, valid) in [
            ("mul", "K-mul-4", true),
            ("mul_scalar", "(K-mul-4)", true),
            ("mul", "K-add-1", false),
            ("mul", "K-mu-1", false),
            ("mul", "K-mul-x", false),
            ("mul", "see #9", false),
        ] {
            let l = Limits::parse(&format!(
                r#"{{"{entry}": {{"neon": {{"status": "release", "accuracy_unfused": "{text}"}}}}}}"#
            ));
            assert_eq!(l.is_ok(), valid, "{entry}: {text}");
        }
        // At a SIMD level a scalar entry has none.
        let scalar = Limits::parse(
            r#"{"mul_scalar": {"neon": {"status": "info", "info_reason": "x", "accuracy": "judged", "accuracy_unfused": "K-mul-4"}}}"#,
        )
        .unwrap();
        assert!(
            check_scalar_information(&scalar)
                .iter()
                .any(|f| f.message.contains("has an `accuracy_unfused`"))
        );
        // Within 1 dB it is a remark.
        let g = judge(unfused, 150.0, 150.5);
        assert_eq!(g.findings.len(), 0);
        assert!(g.warnings[0].contains("no longer needed"));
    }

    #[test]
    fn an_accuracy_trade_keeps_release_while_three_db_the_scarce_comparison_and_the_cap_hold() {
        let l = |status: &str, extra: &str| {
            limits_with(&format!(
                r#""k": {{"sse2": {{"status": {}, "accuracy_trade": "exact against 82.6 dB"{extra}}}}}"#,
                quoted(status)
            ))
        };
        let rec = |ratio: f64, snr: Option<(f64, f64)>| {
            with_snr(
                results(&[("k", ratio, 1.0, 1.0, 1.0, "CMSIS-DSP")], "sse2"),
                "sse2",
                "k",
                snr,
            )
        };
        // Over the release limit, at most 1.20 on both models, 3 dB or more above: traded.
        for (ratio, snr) in [(1.2, (85.6, 82.6)), (1.15, (999.0, 82.64))] {
            let g = gate(&rec(ratio, Some(snr)), &l("release", ""));
            assert_eq!(
                (g.findings.len(), g.traded.len(), g.waived.len()),
                (0, 1, 0),
                "{:?}",
                g.findings
            );
            assert!(g.traded[0].contains("traded for the accuracy"));
        }
        // Less than 3 dB above, no accuracy, or above 1.20 on a model (within dev or not): fails.
        let g = gate(&rec(1.15, Some((85.59, 82.6))), &l("release", ""));
        assert!(g.findings[0].message.contains("at least 3 dB above"));
        let g = gate(&rec(1.15, None), &l("release", ""));
        assert_eq!(g.findings.len(), 1);
        for ratio in [1.2001, 1.3, 1.51] {
            let g = gate(&rec(ratio, Some((999.0, 82.6))), &l("release", ""));
            assert_eq!((g.findings.len(), g.traded.len()), (1, 0), "{ratio}");
            assert!(g.findings[0].message.contains("only up to 1.20x"));
        }
        // The comparison at 100 dB or above: accuracy is not scarce, no trade.
        for snr in [(140.0, 100.0), (999.0, 137.5)] {
            let g = gate(&rec(1.15, Some(snr)), &l("release", ""));
            assert_eq!((g.findings.len(), g.traded.len()), (1, 0), "{snr:?}");
            assert!(g.findings[0].message.contains("below 100 dB"));
        }
        let g = gate(&rec(1.15, Some((103.0, 99.99))), &l("release", ""));
        assert_eq!(g.traded.len(), 1);
        // The counter-model alone above 1.20 fails too.
        let counter = with_snr(
            results(&[("k", 1.15, 1.0, 1.25, 1.0, "CMSIS-DSP")], "sse2"),
            "sse2",
            "k",
            Some((999.0, 82.6)),
        );
        let g = gate(&counter, &l("release", ""));
        assert!(g.findings[0].message.contains("only up to 1.20x"));
        // Within the release limit: a remark.
        let g = gate(&rec(1.05, Some((999.0, 82.6))), &l("release", ""));
        assert_eq!((g.findings.len(), g.traded.len()), (0, 0));
        assert!(g.warnings[0].contains("accuracy trade is no longer needed"));
        // Only on a release entry, not with a waiver.
        let g = gate(&rec(1.3, Some((999.0, 82.6))), &l("dev", ""));
        assert!(g.findings[0].message.contains("only for a `release` entry"));
        // On an `info` entry only with its accuracy judged (R026, parse).
        assert!(Limits::parse(&l("info", "")).is_err());
        let g = gate(
            &rec(1.3, Some((999.0, 82.6))),
            &l("release", r#", "waiver": "see #9""#),
        );
        assert!(g.findings[0].message.contains("not both"));
        // A trade does not cover an accuracy below the comparison of another entry's kind:
        // the accuracy is judged on its own.
        let g = gate(&rec(1.0, Some((90.0, 100.0))), &l("release", ""));
        assert!(
            g.findings
                .iter()
                .any(|f| f.message.contains("below the comparison"))
        );
    }

    #[test]
    fn an_entry_above_the_release_limit_states_a_reason_or_a_waiver() {
        // R017: a `dev` entry within its limit but above 1.10 on a model needs a text.
        let l =
            |extra: &str| limits_with(&format!(r#""k": {{"sse2": {{"status": "dev"{extra}}}}}"#));
        let rec = |reference: f64, counter: f64| {
            with_snr(
                results(&[("k", reference, 1.0, counter, 1.0, "VOLK")], "sse2"),
                "sse2",
                "k",
                Some((47.27, 47.27)),
            )
        };
        let bare = gate(&rec(1.0, 1.25), &l(""));
        assert_eq!(bare.findings.len(), 1);
        assert!(bare.findings[0].message.contains("without a reason"));
        // At 1.10 itself and below: nothing needed.
        assert_eq!(gate(&rec(1.10, 1.0), &l("")).findings, Vec::new());
        // Every kind of reason, and a waiver, is a text.
        for extra in [
            r#", "slower_because": "more work: the NaN rule and the f64 rounding of the CU8 contract, #19""#,
            r#", "slower_because": "more accurate: 57.02 dB against 23.44 dB""#,
            r#", "slower_because": "more robust: no overmodulation""#,
            r#", "waiver": "not optimised yet, #7""#,
            r#", "accuracy_waiver": "the library is exact, #7""#,
        ] {
            let g = gate(&rec(1.0, 1.25), &l(extra));
            assert!(
                g.findings
                    .iter()
                    .all(|f| !f.message.contains("without a reason")),
                "{extra}: {:?}",
                g.findings
            );
        }
        // The form of `slower_because`: a known kind, a colon, a text.
        for (text, why) in [
            ("slower because of the NaN rule", "has the form"),
            ("more precise: 3 dB", "is not one of"),
            ("more work:  ", "is empty"),
            ("more work:the NaN rule", "has the form"),
        ] {
            let g = gate(
                &rec(1.0, 1.25),
                &l(&format!(r#", "slower_because": "{text}""#)),
            );
            assert_eq!(g.findings.len(), 1, "{text}");
            assert!(
                g.findings[0].message.contains(why),
                "{text}: {:?}",
                g.findings
            );
        }
        // Not beside a waiver or a trade, and not on an `info` entry.
        let both = gate(
            &rec(1.0, 1.25),
            &l(r#", "slower_because": "more work: x", "waiver": "see #7""#),
        );
        assert!(both.findings[0].message.contains("not several"));
        let info = gate(
            &rec(1.0, 1.25),
            &limits_with(
                r#""k": {"sse2": {"status": "info", "info_reason": "x", "slower_because": "more work: x"}}"#,
            ),
        );
        assert!(info.findings[0].message.contains("not for an `info` entry"));
        // Above the `dev` limit a reason keeps nothing.
        let above = gate(
            &rec(1.6, 1.0),
            &l(r#", "slower_because": "more work: the NaN rule""#),
        );
        assert!(
            above.findings[0]
                .message
                .contains("keeps no entry above its limit")
        );
        // Within 1.10 a reason is a remark.
        let fine = gate(&rec(1.0, 1.0), &l(r#", "slower_because": "more work: x""#));
        assert_eq!(fine.findings, Vec::new());
        assert!(fine.warnings.iter().any(|w| w.contains("no longer needed")));
    }

    #[test]
    fn a_contract_trade_keeps_release_while_its_three_parts_are_stated_and_the_cap_holds() {
        const FULL: &str = "less work: VOLK has no NaN rule and rounds in f32; gain: NaN gives 128 instead of 255, 243270367 inputs get the byte of the f64 formula; attempts: seven forms";
        let l = |status: &str, text: &str, extra: &str| {
            limits_with(&format!(
                r#""k": {{"sse2": {{"status": {}, "contract_trade": "{text}"{extra}}}}}"#,
                quoted(status)
            ))
        };
        let rec = |reference: f64, counter: f64, kind: &str| {
            with_snr(
                results(&[("k", reference, 1.0, counter, 1.0, kind)], "sse2"),
                "sse2",
                "k",
                Some((47.27, 47.27)),
            )
        };
        // (a) to (d) hold: above the release limit, at most 1.20 on both models: traded.
        for (reference, counter) in [(1.2, 1.2), (1.177, 1.094), (0.985, 1.114)] {
            let g = gate(&rec(reference, counter, "VOLK"), &l("release", FULL, ""));
            assert_eq!(
                (g.findings.len(), g.traded.len(), g.waived.len()),
                (0, 1, 0),
                "{:?}",
                g.findings
            );
            assert!(g.traded[0].contains("traded for the contract"));
        }
        // (d): above 1.20 on either model fails, however complete the text.
        for (reference, counter) in [(1.2001, 1.0), (1.0, 1.25), (1.252, 1.225), (1.6, 1.6)] {
            let g = gate(&rec(reference, counter, "VOLK"), &l("release", FULL, ""));
            assert_eq!((g.findings.len(), g.traded.len()), (1, 0), "{reference}");
            assert!(g.findings[0].message.contains("only up to 1.20x"));
            assert!(g.findings[0].message.contains("`dev` with an open issue"));
        }
        // (a) to (c): every part must be stated, the gain with a figure.
        for (text, why) in [
            ("gain: 128 for NaN; attempts: seven forms", "`less work:`"),
            ("less work: no NaN rule; attempts: seven forms", "`gain:`"),
            ("less work: no NaN rule; gain: 128 for NaN", "`attempts:`"),
            (
                "less work: no NaN rule; gain: robust; attempts: seven forms",
                "no measured figure",
            ),
            (
                "less work: ; gain: 128 for NaN; attempts: seven forms",
                "`less work:` of the contract trade is empty",
            ),
            (
                "less work: no NaN rule; gain: 128; attempts:",
                "`attempts:` of the contract trade is empty",
            ),
        ] {
            let g = gate(&rec(1.15, 1.0, "VOLK"), &l("release", text, ""));
            assert_eq!((g.findings.len(), g.traded.len()), (1, 0), "{text}");
            assert!(
                g.findings[0].message.contains(why),
                "{text}: {}",
                g.findings[0].message
            );
        }
        // Within the release limit: a remark.
        let g = gate(&rec(1.05, 0.9, "VOLK"), &l("release", FULL, ""));
        assert_eq!((g.findings.len(), g.traded.len()), (0, 0));
        assert!(g.warnings[0].contains("contract trade is no longer needed"));
        // Only on a release entry, and not beside a waiver or an accuracy trade.
        for status in ["dev", "info"] {
            let g = gate(&rec(1.15, 1.0, "VOLK"), &l(status, FULL, ""));
            assert_eq!(g.findings.len(), 1, "{status}");
            assert!(g.findings[0].message.contains("only for a `release` entry"));
        }
        for extra in [
            r#", "waiver": "see #9""#,
            r#", "accuracy_trade": "exact against 82.6 dB""#,
        ] {
            let g = gate(&rec(1.15, 1.0, "VOLK"), &l("release", FULL, extra));
            assert_eq!(g.findings.len(), 1, "{extra}");
            assert!(g.findings[0].message.contains("not several"));
        }
        // Against our own code there is no trade: the status itself fails (R006).
        let own = gate(&rec(1.15, 1.0, "sdrk scalar"), &l("release", FULL, ""));
        assert_eq!((own.findings.len(), own.traded.len()), (1, 0));
        // The accuracy is judged on its own: a trade does not cover an SNR below the library.
        let low = with_snr(
            results(&[("k", 1.15, 1.0, 1.0, 1.0, "VOLK")], "sse2"),
            "sse2",
            "k",
            Some((40.0, 47.27)),
        );
        let g = gate(&low, &l("release", FULL, ""));
        assert!(
            g.findings
                .iter()
                .any(|f| f.message.contains("below the comparison"))
        );
    }

    #[test]
    fn release_and_dev_against_our_own_scalar_fail_at_every_level() {
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon"] {
            for status in ["release", "dev"] {
                let l = limits_with(&format!(r#""k": {{"{level}": {{"status": "{status}"}}}}"#));
                // Ours at 1.00 of our own scalar (a delegated level) would pass any cap.
                let r = results(&[("k", 1.0, 1.0, 1.0, 1.0, OWN_SCALAR)], level);
                let g = gate(&r, &l);
                assert_eq!(g.findings.len(), 1, "{level} {status}");
                let m = &g.findings[0].message;
                assert!(
                    m.contains("judged against our own code") && m.contains("own_scalar"),
                    "{m}"
                );
                assert_eq!(g.goal, 0, "no goal against our own code");
                // `info` against our own scalar is information.
                let info = limits_with(&format!(
                    r#""k": {{"{level}": {{"status": "info", "info_reason": "x"}}}}"#
                ));
                assert_eq!(gate(&r, &info).findings.len(), 0);
            }
        }
        // A record that does not say what its comparison is fails as well.
        let mut r = results(&[("k", 1.0, 1.0, 1.0, 1.0, "volk")], "sse2");
        if let Some(Some(k)) = r.get_mut("sse2").and_then(|rows| rows.get_mut("k")) {
            k.comparison_kind = None;
        }
        let g = gate(&r, &limits_with(r#""k": {"sse2": {"status": "release"}}"#));
        assert!(g.findings[0].message.contains("no `comparison_kind`"));
    }

    #[test]
    fn the_run_time_level_against_our_avx2_build_fails() {
        let l = limits_with(
            r#""k": {"avx2": {"status": "release"}, "avx2-runtime": {"status": "release"}}"#,
        );
        // The record itself compares with our own build: judged directly it fails.
        let r = run_time((1.0, 1.0), "volk");
        let rt = r[RUNTIME_LEVEL]["k"].as_ref().unwrap();
        let limits = Limits::parse(&l).unwrap();
        assert!(matches!(
            judge_record(&limits.caps, limits.get("k", RUNTIME_LEVEL), rt),
            Verdict::Fail(t) if t.contains("judged against our own code") && t.contains("own_build")
        ));
        // Without `judged_against`, or naming another comparison than the avx2 record, it fails.
        let mut without = r.clone();
        if let Some(Some(k)) = without
            .get_mut(RUNTIME_LEVEL)
            .and_then(|rows| rows.get_mut("k"))
        {
            k.judged_against = None;
        }
        assert!(
            gate(&without, &l).findings[0]
                .message
                .contains("does not name the library")
        );
        let mut stale = r.clone();
        if let Some(Some(k)) = stale
            .get_mut(RUNTIME_LEVEL)
            .and_then(|rows| rows.get_mut("k"))
        {
            k.judged_against = Some(("ours at avx2".into(), Some(ComparisonKind::OwnBuild)));
        }
        assert!(
            gate(&stale, &l).findings[0]
                .message
                .contains("measure it again")
        );
        // `info` at avx2 (whatever the comparison) makes a judged avx2-runtime entry fail.
        for avx2 in ["info", "missing"] {
            let text = if avx2 == "missing" {
                limits_with(r#""k": {"avx2-runtime": {"status": "release"}}"#)
            } else {
                limits_with(
                    r#""k": {"avx2": {"status": "info", "info_reason": "x"}, "avx2-runtime": {"status": "release"}}"#,
                )
            };
            let g = gate(&r, &text);
            assert!(
                g.findings
                    .iter()
                    .any(|f| f.message.contains("is `info` at `avx2-runtime` too")),
                "{avx2}: {:?}",
                g.findings
            );
        }
    }

    #[test]
    fn a_waiver_keeps_no_release_entry_above_the_release_limit() {
        let r = results(&[("k", 1.2, 1.0, 1.0, 1.0, "volk")], "sse2");
        let release = limits_with(r#""k": {"sse2": {"status": "release", "waiver": "see #1"}}"#);
        let g = judge_release(&r, None, &Limits::parse(&release).unwrap(), false);
        assert!(
            g.findings[0]
                .message
                .contains("a waiver cannot keep a `release` entry")
        );
        let dev = limits_with(r#""k": {"sse2": {"status": "dev", "waiver": "see #1"}}"#);
        let g = judge_release(&r, None, &Limits::parse(&dev).unwrap(), false);
        assert_eq!(g.findings.len(), 0, "{:?}", g.findings);
        // Above the dev limit only while awaiting the maintainer's decision.
        let r = results(&[("k", 1.6, 1.0, 1.0, 1.0, "volk")], "sse2");
        let g = judge_release(&r, None, &Limits::parse(&dev).unwrap(), false);
        assert_eq!(g.findings.len(), 1);
        let awaiting = limits_with(
            r#""k": {"sse2": {"status": "dev", "waiver": "see #1: awaiting the maintainer's decision"}}"#,
        );
        let g = judge_release(&r, None, &Limits::parse(&awaiting).unwrap(), false);
        assert_eq!(
            (g.findings.len(), g.waived.len()),
            (0, 1),
            "{:?}",
            g.findings
        );
    }

    /// The entry of the table at `level`, with its judged comparison (check B included, R007).
    fn plan_entry(
        level: &str,
        pick: impl Fn(&crate::bench::KernelSpec, crate::bench::Reference) -> bool,
    ) -> &'static str {
        let plan = PLANS.iter().find(|p| p.level == level).unwrap();
        KERNELS
            .iter()
            .find(|s| s.family.measured_at(plan) && pick(s, judged_comparison(plan, s).0))
            .unwrap()
            .name
    }

    #[test]
    fn the_static_check_finds_a_status_judged_against_our_own_code() {
        let root = &crate::repo_root();
        let real = std::fs::read_to_string(root.join("benches/limits.json")).unwrap();
        assert_eq!(
            check_comparisons(&Limits::parse(&real).unwrap()),
            Vec::new()
        );
        // An entry whose judged comparison is our own scalar, release at sse2 and dev at simd128.
        let own = plan_entry("sse2", |_, r| r.kind() == ComparisonKind::OwnScalar);
        let own_wasm = plan_entry("simd128", |_, r| r.kind() == ComparisonKind::OwnScalar);
        let lib = plan_entry("avx2", |s, r| {
            r.kind() == ComparisonKind::Library && s.family.measured_at(&PLANS[3])
        });
        let own_avx2 = plan_entry("avx2", |s, r| {
            r.kind() == ComparisonKind::OwnScalar && s.family.measured_at(&PLANS[3])
        });
        let mut doc = serde_json::Map::new();
        for (entry, level, status) in [
            (own, "sse2", "release"),
            (own_wasm, "simd128", "dev"),
            (lib, "avx2", "info"),
            (lib, "avx2-runtime", "release"),
            (own_avx2, "avx2", "info"),
            (own_avx2, "avx2-runtime", "dev"),
        ] {
            doc.entry(entry)
                .or_insert_with(|| serde_json::json!({}))
                .as_object_mut()
                .unwrap()
                .insert(level.into(), entry_of(status));
        }
        let text = Value::Object(doc).to_string();
        let f = check_comparisons(&Limits::parse(&text).unwrap());
        let messages: Vec<&str> = f.iter().map(|f| f.message.as_str()).collect();
        assert_eq!(f.len(), 4, "{messages:#?}");
        assert!(
            messages[..]
                .iter()
                .any(|m| m.contains(&format!("`{own}` at `sse2` is `release`"))
                    && m.contains("own_scalar"))
        );
        assert!(
            messages
                .iter()
                .any(|m| m.contains(&format!("`{own_wasm}` at `simd128` is `dev`")))
        );
        assert!(
            messages
                .iter()
                .any(|m| m.contains(&format!("`{lib}` at `avx2-runtime`"))
                    && m.contains("where the entry is info"))
        );
        assert!(
            messages
                .iter()
                .any(|m| m.contains(&format!("`{own_avx2}` at `avx2-runtime`"))
                    && m.contains("our own code"))
        );
        // The same entries as `info` pass.
        let info = text.replace("\"release\"", INFO).replace("\"dev\"", INFO);
        assert_eq!(
            check_comparisons(&Limits::parse(&info).unwrap()),
            Vec::new()
        );
    }

    /// `limits.json` text with `status` for each `(entry, level)`.
    /// An entry of `status`; an `info` entry with its `info_reason`.
    fn entry_of(status: &str) -> Value {
        match status.strip_suffix(UNEQUAL) {
            _ if status == "info" => serde_json::json!({ "status": status, "info_reason": "x" }),
            Some(status) => serde_json::json!({ "status": status, "unequal": "x is scalar C" }),
            None => serde_json::json!({ "status": status }),
        }
    }

    /// The suffix of a status in [`limits_text`] that marks the entry `unequal` (R007).
    const UNEQUAL: &str = "+unequal";

    fn limits_text(entries: &[(&str, &str, &str)]) -> String {
        let mut doc = serde_json::Map::new();
        for (entry, level, status) in entries {
            doc.entry(*entry)
                .or_insert_with(|| serde_json::json!({}))
                .as_object_mut()
                .unwrap()
                .insert((*level).into(), entry_of(status));
        }
        Value::Object(doc).to_string()
    }

    #[test]
    fn the_static_check_finds_a_status_judged_against_a_lower_simd_level() {
        use crate::bench::Family;
        let root = &crate::repo_root();
        let real = std::fs::read_to_string(root.join("benches/limits.json")).unwrap();
        assert_eq!(
            check_reference_levels(&Limits::parse(&real).unwrap()),
            Vec::new()
        );
        // A scalar library against our SIMD path (KissFFT at avx2), portable C at simd128
        // (liquid-dsp's channelizer, VOLK's generic protokernels), libairspy's SSE2 converter at
        // avx2 through the judged comparison of an entry that has it.
        let text = limits_text(&[
            ("fft_cq15_1024", "avx2", "release"),
            ("fft_cq15_1024", "avx2-runtime", "dev"),
            ("channelize", "simd128", "release"),
            ("rotate", "simd128", "dev"),
            // Like with like: these pass.
            ("fft_cq15_1024", "neon", "release"),
            ("channelize", "avx512", "release"),
            ("fft_64", "simd128", "release"),
            ("biquad", "simd128", "release"),
            ("squelch", "avx2", "release"),
            ("crc32", "simd128", "release"),
            ("fft_cq15_1024_default_scalar", "avx512", "release"),
            ("channelize_scalar", "simd128", "release"),
            ("real_to_complex_airspy", "sse2", "release"),
        ]);
        let f = check_reference_levels(&Limits::parse(&text).unwrap());
        let messages: Vec<&str> = f.iter().map(|f| f.message.as_str()).collect();
        assert_eq!(f.len(), 4, "{messages:#?}");
        for (entry, level, built, measured) in [
            ("fft_cq15_1024", "avx2", "scalar", "avx2"),
            ("fft_cq15_1024", "avx2-runtime", "scalar", "avx2"),
            ("channelize", "simd128", "scalar", "simd128"),
            ("rotate", "simd128", "scalar", "simd128"),
        ] {
            assert!(
                messages
                    .iter()
                    .any(|m| m.starts_with(&format!("`{entry}` at `{level}`"))
                        && m.contains(&format!(
                            "built for `{built}`, below the `{measured}` code"
                        ))),
                "{entry} {level}: {messages:#?}"
            );
        }
        // As `info` they pass.
        let info = text.replace("\"release\"", INFO).replace("\"dev\"", INFO);
        assert_eq!(
            check_reference_levels(&Limits::parse(&info).unwrap()),
            Vec::new()
        );
        // The FFTW build before (`--enable-sse2` only, for every x86-64 level): the
        // committed statuses of the entries judged against FFTW above `sse2` fail.
        let sse2_fftw = |r: Reference, p: &LevelPlan, s: &KernelSpec| {
            let level = reference_level(r, p, s)?;
            let fftw = matches!(r, Reference::Fftw | Reference::FftwInPlace)
                || matches!(s.family, Family::ChannelizeLiquid | Family::XcorrLiquid);
            Some(if fftw && p.platform.starts_with("x86_64") {
                SimdLevel::Level("sse2")
            } else {
                level
            })
        };
        let f = check_reference_levels_with(&Limits::parse(&real).unwrap(), sse2_fftw);
        let mut failed: Vec<(String, String)> = f
            .iter()
            .map(|f| {
                let mut it = f.message.split('`');
                let entry = it.nth(1).unwrap().to_string();
                let level = it.nth(1).unwrap().to_string();
                (entry, level)
            })
            .collect();
        failed.sort();
        for (entry, level) in [
            ("channelize", "avx2"),
            ("channelize", "avx2-runtime"),
            ("channelize", "avx512"),
            ("channelize", "sse4.2"),
            ("rfft_1024", "sse4.2"),
            ("xcorr_fft_n4096", "avx512"),
            ("xcorr_fft_n512", "avx2"),
        ] {
            assert!(
                failed.contains(&(entry.to_string(), level.to_string())),
                "{entry} {level}: {failed:?}"
            );
        }
        assert!(
            failed
                .iter()
                .all(|(e, l)| l != "sse2" && l != "neon" && !e.ends_with("_scalar")),
            "{failed:?}"
        );
    }

    #[test]
    fn the_static_check_requires_the_unequal_mark_exactly_below_the_level() {
        // Judged and marked `unequal` (no SIMD opponent at the level, R007) they pass, and the
        // mark on a like-with-like comparison is a finding; VOLK's protokernels decide for VOLK.
        let marked = limits_text(&[
            ("fft_cq15_1024", "avx2", "release+unequal"),
            ("fft_cq15_1024", "avx2-runtime", "dev+unequal"),
            ("channelize", "simd128", "release+unequal"),
            ("rotate", "simd128", "dev+unequal"),
            ("fft_cq15_1024", "neon", "release+unequal"),
            ("channelize", "avx512", "release+unequal"),
            ("squelch", "avx2", "dev+unequal"),
            ("channelize_scalar", "simd128", "release+unequal"),
            ("rotate", "sse2", "release+unequal"),
            ("channelize", "sse2", "info"),
        ]);
        let f = check_reference_levels(&Limits::parse(&marked).unwrap());
        let messages: Vec<&str> = f.iter().map(|f| f.message.as_str()).collect();
        assert_eq!(f.len(), 4, "{messages:#?}");
        for (entry, level, built) in [
            ("fft_cq15_1024", "neon", "neon"),
            ("channelize", "avx512", "avx512"),
            ("squelch", "avx2", "scalar"),
            ("channelize_scalar", "simd128", "scalar"),
        ] {
            assert!(
                messages.iter().any(|m| m
                    .starts_with(&format!("`{entry}` at `{level}` is marked `unequal`"))
                    && m.contains(&format!("is built for `{built}`, the level"))),
                "{entry} {level}: {messages:#?}"
            );
        }
    }

    #[test]
    fn a_volk_comparison_that_runs_a_generic_protokernel_is_found() {
        let root = &crate::repo_root();
        let committed = load(&crate::cycle_results::dir(root)).unwrap();
        let real = std::fs::read_to_string(root.join("benches/limits.json")).unwrap();
        let limits = Limits::parse(&real).unwrap();
        assert_eq!(check_volk_protokernels(&committed, &limits), Vec::new());
        // `rotate` at `sse2`: `rotator2` is `generic` in VOLK's `sse2` machine; release there
        // fails. `fir` names the aligned dot product (`a_sse`) and passes; a VOLK record that
        // names no VOLK function fails; at `avx2` `rotator2` is `a_avx` and passes.
        let text = limits_text(&[
            ("rotate", "sse2", "release"),
            ("fir", "sse2", "release"),
            ("mag", "sse2", "dev"),
            ("rotate", "avx2", "release"),
        ]);
        let limits = Limits::parse(&text).unwrap();
        let mut r = results(
            &[
                (
                    "rotate",
                    1.0,
                    2.0,
                    1.0,
                    2.0,
                    "volk_32fc_s32fc_x2_rotator2_32fc",
                ),
                (
                    "fir",
                    1.0,
                    2.0,
                    1.0,
                    2.0,
                    "volk_32fc_32f_dot_prod_32fc_a as GNU Radio calls it",
                ),
                ("mag", 1.0, 2.0, 1.0, 2.0, "a library"),
            ],
            "sse2",
        );
        r.extend(results(
            &[(
                "rotate",
                1.0,
                2.0,
                1.0,
                2.0,
                "volk_32fc_s32fc_x2_rotator2_32fc",
            )],
            "avx2",
        ));
        let f = check_volk_protokernels(&r, &limits);
        let messages: Vec<&str> = f.iter().map(|f| f.message.as_str()).collect();
        assert_eq!(f.len(), 2, "{messages:#?}");
        assert!(
            messages
                .iter()
                .any(|m| m.starts_with("`rotate` at `sse2` is `release`")
                    && m.contains(
                        "`volk_32fc_s32fc_x2_rotator2_32fc` runs its `generic` protokernel"
                    ))
        );
        assert!(
            messages
                .iter()
                .any(|m| m.starts_with("`mag` at `sse2` is `dev`")
                    && m.contains("names no VOLK function"))
        );
        // As `info` they pass.
        let info =
            Limits::parse(&text.replace("\"release\"", INFO).replace("\"dev\"", INFO)).unwrap();
        assert_eq!(check_volk_protokernels(&r, &info), Vec::new());
        // Marked `unequal` (no SIMD opponent at the level, R007) the generic protokernel of
        // `rotate` at `sse2` is judged; the mark does not excuse a record without a VOLK
        // function, and on `rotate` at `avx2`, which runs `a_avx`, it is a finding.
        let marked = Limits::parse(&limits_text(&[
            ("rotate", "sse2", "release+unequal"),
            ("fir", "sse2", "release"),
            ("mag", "sse2", "dev+unequal"),
            ("rotate", "avx2", "release+unequal"),
        ]))
        .unwrap();
        let f = check_volk_protokernels(&r, &marked);
        let messages: Vec<&str> = f.iter().map(|f| f.message.as_str()).collect();
        assert_eq!(f.len(), 2, "{messages:#?}");
        assert!(
            messages
                .iter()
                .any(|m| m.starts_with("`mag` at `sse2` is `dev`")
                    && m.contains("names no VOLK function"))
        );
        assert!(
            messages
                .iter()
                .any(|m| m.starts_with("`rotate` at `avx2` is `release`")
                    && m.contains("marked `unequal` while every VOLK function")),
            "{messages:#?}"
        );
    }

    #[test]
    fn the_cu8_outputs_judged_against_volks_avx2_protokernel_at_avx512_are_marked_unequal() {
        // The stated exception of `VOLK_BELOW_LEVEL_JUDGED`: `convert_out_cu8` and `convert_out_real_ru8`
        // at `avx512` against `volk_32f_s32f_x2_convert_8u`, whose protokernel there is
        // `a_avx2_fma`. Like every comparison below the level they carry the mark `unequal`
        // (R007); the same protokernel without the mark is a finding for every entry.
        let text = limits_text(&[
            ("convert_out_cu8", "avx512", "release+unequal"),
            ("convert_out_real_ru8", "avx512", "release+unequal"),
            ("fir", "avx512", "release"),
        ]);
        let limits = Limits::parse(&text).unwrap();
        let r = results(
            &[
                (
                    "convert_out_cu8",
                    1.0,
                    2.0,
                    1.0,
                    2.0,
                    "volk_32f_s32f_x2_convert_8u",
                ),
                (
                    "convert_out_real_ru8",
                    1.0,
                    2.0,
                    1.0,
                    2.0,
                    "volk_32f_s32f_x2_convert_8u",
                ),
                ("fir", 1.0, 2.0, 1.0, 2.0, "volk_32f_s32f_x2_convert_8u"),
            ],
            "avx512",
        );
        let f = check_volk_protokernels(&r, &limits);
        let messages: Vec<&str> = f.iter().map(|f| f.message.as_str()).collect();
        assert_eq!(f.len(), 1, "{messages:#?}");
        assert!(
            messages[0].starts_with("`fir` at `avx512` is `release`")
                && messages[0].contains("`a_avx2_fma` protokernel"),
            "{messages:#?}"
        );
        assert_eq!(
            VOLK_BELOW_LEVEL_JUDGED,
            [
                ("convert_out_cu8", "avx512"),
                ("convert_out_real_ru8", "avx512")
            ]
        );
        let unmarked = Limits::parse(&limits_text(&[
            ("convert_out_cu8", "avx512", "release"),
            ("convert_out_real_ru8", "avx512", "release"),
        ]))
        .unwrap();
        let f = check_volk_protokernels(&r, &unmarked);
        assert_eq!(f.len(), 2, "{f:#?}");
        assert!(
            f.iter()
                .all(|f| f.message.contains("mark the entry `unequal`"))
        );
        // The committed entries carry the mark.
        let root = &crate::repo_root();
        let real =
            Limits::parse(&std::fs::read_to_string(root.join("benches/limits.json")).unwrap())
                .unwrap();
        for (entry, level) in VOLK_BELOW_LEVEL_JUDGED {
            assert!(real.get(entry, level).unwrap().unequal.is_some(), "{entry}");
        }
    }

    #[test]
    fn a_volk_comparison_below_the_measured_level_is_found() {
        // At `avx512` VOLK's dispatch of `volk_32fc_x2_multiply_32fc` is `a_avx2_fma`:
        // a release record judged against it is a lower reference level; `rotator2` runs
        // `a_avx512f` and passes; at `sse4.2` the SSE protokernels are like with like.
        let text = limits_text(&[
            ("fir", "avx512", "release"),
            ("rotate", "avx512", "release"),
            ("add_real", "sse4.2", "release"),
        ]);
        let limits = Limits::parse(&text).unwrap();
        let mut r = results(
            &[
                ("fir", 1.0, 2.0, 1.0, 2.0, "volk_32fc_x2_multiply_32fc"),
                (
                    "rotate",
                    1.0,
                    2.0,
                    1.0,
                    2.0,
                    "volk_32fc_s32fc_x2_rotator2_32fc",
                ),
            ],
            "avx512",
        );
        r.extend(results(
            &[("add_real", 1.0, 2.0, 1.0, 2.0, "volk_32f_x2_add_32f")],
            "sse4.2",
        ));
        let f = check_volk_protokernels(&r, &limits);
        let messages: Vec<&str> = f.iter().map(|f| f.message.as_str()).collect();
        assert_eq!(f.len(), 1, "{messages:#?}");
        assert!(
            messages[0].starts_with("`fir` at `avx512` is `release`")
                && messages[0].contains("`a_avx2_fma` protokernel")
                && messages[0].contains("avx2 code below the `avx512` code"),
            "{messages:#?}"
        );
        assert_eq!(volk_protokernel_level("generic"), SimdLevel::Scalar);
        assert_eq!(volk_protokernel_level("u_sse3"), SimdLevel::Level("sse4.2"));
        assert_eq!(
            volk_protokernel_level("a_avx_fma"),
            SimdLevel::Level("avx2")
        );
        assert_eq!(
            volk_protokernel_level("u_avx512dq"),
            SimdLevel::Level("avx512")
        );
        assert_eq!(volk_protokernel_level("neonv8"), SimdLevel::Level("neon"));
        // The AVX-512BW protokernels are in no machine of VOLK 3.3.0.
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        assert_eq!(
            volk_protokernel(plan("avx512"), "volk_8i_convert_16i", true),
            Some("a_avx2")
        );
        assert_eq!(
            volk_protokernel(plan("avx512"), "volk_32f_x2_add_32f", false),
            Some("u_avx512f")
        );
    }

    #[test]
    fn the_volk_functions_and_protokernels_of_a_comparison() {
        // The functions of a comparison: the entry points, not the explicit protokernels.
        assert_eq!(
            volk_functions_of("volk_32fc_x2_multiply_conjugate_32fc + volk_32fc_s32f_atan2_32f"),
            vec![
                ("volk_32fc_s32f_atan2_32f", true),
                ("volk_32fc_x2_multiply_conjugate_32fc", true)
            ]
        );
        assert_eq!(
            volk_functions_of("VOLK 3.3.0 volk_32fc_x2_multiply_32fc_u_avx without FMA"),
            Vec::new()
        );
        assert_eq!(
            volk_functions_of("volk_32f_x2_dot_prod_32f_u"),
            vec![("volk_32f_x2_dot_prod_32f", false)]
        );
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        assert_eq!(
            volk_protokernel(plan("sse2"), "volk_8i_convert_16i", true),
            Some("generic")
        );
        assert_eq!(
            volk_protokernel(plan("sse4.2"), "volk_8i_convert_16i", true),
            Some("a_sse4_1")
        );
        assert_eq!(
            volk_protokernel(plan("avx512"), "volk_32fc_x2_multiply_32fc", true),
            Some("a_avx2_fma")
        );
        assert_eq!(
            volk_protokernel(plan("simd128"), "volk_32f_x2_add_32f", true),
            Some("generic")
        );
    }

    #[test]
    fn the_scalar_entries_have_no_simd_backend() {
        let root = &crate::repo_root();
        let mut dirs = vec![root.join("crates/sdrk-kernels-simd/src")];
        let mut text = String::new();
        while let Some(dir) = dirs.pop() {
            for e in std::fs::read_dir(&dir).unwrap() {
                let path = e.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                } else if path.extension().is_some_and(|x| x == "rs") {
                    text.push_str(&std::fs::read_to_string(&path).unwrap().to_lowercase());
                }
            }
        }
        assert!(text.contains("fn "), "the SIMD backend was not read");
        for word in ["squelch", "crc", "bit_scramble", "bit_descramble"] {
            assert!(
                !text.contains(word),
                "the SIMD backend has `{word}`: review SCALAR_ENTRIES"
            );
        }
        for entry in crate::bench::SCALAR_ENTRIES {
            assert!(KERNELS.iter().any(|s| s.name == entry), "{entry}");
        }
    }

    #[test]
    fn the_comparison_kinds_of_the_records_follow_the_plan() {
        let root = &crate::repo_root();
        let committed = load(&crate::cycle_results::dir(root)).unwrap();
        assert_eq!(check_record_kinds(&committed), Vec::new());
        // A record that claims a library where the plan compares with our own scalar.
        let own = plan_entry("sse2", |_, r| r.kind() == ComparisonKind::OwnScalar);
        let r = results(&[(own, 1.0, 1.0, 1.0, 1.0, "a library")], "sse2");
        let f = check_record_kinds(&r);
        assert_eq!(f.len(), 1);
        assert!(
            f[0].message.contains("`library`") && f[0].message.contains("own_scalar"),
            "{}",
            f[0].message
        );
    }

    #[test]
    fn options_take_a_results_directory_and_partial() {
        assert_eq!(Options::parse(&[]).unwrap(), Options::default());
        let o = Options::parse(&["--results", "out", "--partial"]).unwrap();
        assert_eq!(o.results, Some(PathBuf::from("out")));
        assert!(o.partial);
        assert!(Options::parse(&["--results"]).is_err());
        assert!(Options::parse(&["--x"]).is_err());
    }
}
