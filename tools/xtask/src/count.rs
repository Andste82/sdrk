//! `cargo xtask count --platform cortex-m4`: instruction counts where no core model exists for
//! the cycles (R001), the Cortex-M4 ([`crate::count_embedded`], report only), and the limits of
//! `benches/limits.json` that `cargo xtask check cycles` judges every level by
//! ([`crate::cycle_gate`]). Every SIMD level, `simd128` included, is
//! measured in cycles per sample with `cargo measure` ([`crate::measure`]); the instruction
//! count of `simd128` (wasmtime fuel, `benches/results/wasm32.json`) is removed, as
//! removed those of x86-64 and AArch64.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, anyhow, bail};
use serde_json::Value;

/// How much worse than the comparison the accuracy may be, in dB.
pub const SNR_MARGIN_DB: f64 = 1.0;
/// The ratio limits. The defaults can be overridden by the object `_limits` in
/// `benches/limits.json` (`{"release": 1.10, ...}`), so that the gate is tightened together with
/// the entries it applies to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Caps {
    /// Hard limit of a `release` entry.
    pub release: f64,
    /// Limit of a `dev` entry.
    pub dev: f64,
    /// Up to this ratio a passing `dev` entry is reported as ready to be promoted; above it a
    /// passing entry gets a warning. With the defaults it equals the release limit (R010), so it
    /// only marks `dev` entries.
    pub warn: f64,
    /// The goal; results record whether an entry reaches it.
    pub goal: f64,
}

impl Default for Caps {
    fn default() -> Self {
        Caps {
            release: 1.10,
            dev: 1.50,
            warn: 1.10,
            goal: 1.00,
        }
    }
}

/// The release state of a kernel on one level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Must stay within [`Caps::release`].
    Release,
    /// Under development: within [`Caps::dev`].
    Dev,
    /// Reported, never judged: the comparison is not valid for this level (the `info_reason`
    /// text says why).
    Info,
}

/// One entry of `benches/limits.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Limit {
    /// The state.
    pub status: Status,
    /// Why an `info` entry is information and not judged: no fair library at the level,
    /// a scalar entry at a SIMD level, a block or a workload, a kernel without SIMD code. Every
    /// `info` entry has one, and only an `info` entry: it is no waiver, there is nothing to wave.
    pub info_reason: Option<String>,
    /// Only on a `release` or `dev` entry. If present, a cycle ratio above the limit is reported as waived: the text names
    /// the open issue `#<n>` that tracks it (R021). A waiver never hides the numbers,
    /// and it never covers the accuracy.
    pub waiver: Option<String>,
    /// The same for an accuracy more than [`SNR_MARGIN_DB`] below the comparison.
    pub accuracy_waiver: Option<String>,
    /// The contract of the kernel forbids fused operations for the sake of equal bits on every
    /// level, and the comparison fuses (R026): the text names that decision (`K-<kernel>-<n>`).
    /// The accuracy may then lie up to [`crate::cycle_gate::UNFUSED_MARGIN_DB`] below the
    /// comparison while ours is at least [`crate::cycle_gate::UNFUSED_FLOOR_DB`]. It is no waiver:
    /// nothing is left to do.
    pub accuracy_unfused: Option<String>,
    /// The accuracy trade of the cycle gate (`cargo xtask check cycles`, R023): a `release`
    /// entry above the release limit in cycles stays `release` while its SNR is at least
    /// [`crate::cycle_gate::TRADE_DB`] above the comparison's and its ratio within the `dev`
    /// limit; the text names the SNR of both sides.
    pub accuracy_trade: Option<String>,
    /// The contract trade of the cycle gate (`cargo xtask check cycles`, R024, the maintainer's
    /// decision): a `release` entry above the release limit in cycles stays `release` while its
    /// ratio is at most [`crate::cycle_gate::TRADE_CAP`] on both models and the text states the
    /// less work of the library, the measured gain and the attempts to make the extra work
    /// cheaper ([`crate::cycle_gate::CONTRACT_TRADE_PARTS`]).
    pub contract_trade: Option<String>,
    /// Why a `release` or `dev` entry is slower than its library, when it is slower for a
    /// reason (the maintainer's order of 2026-11-28, R017): `"<kind>: <text>"` with the kind
    /// `more work`, `more accurate` or `more robust` ([`crate::cycle_gate::SLOWER_KINDS`]); the
    /// text states what we do more, the measured gain and the open issue. It decides no status:
    /// the entry stays within its limit (a `dev` entry within `_limits.dev`), and an entry above
    /// 1.10 without a reason has a `waiver` that says so instead.
    pub slower_because: Option<String>,
    /// Why the judged comparison of a `release` or `dev` entry is not like with like (R007, the
    /// maintainer's order of 2026-12-14, amending R006): where no SIMD opponent exists at the
    /// level, the best available foreign opponent judges the SIMD entry even if it is scalar or
    /// portable C, and the entry says so here (`"GNU Radio's agc_cc is scalar C"`). Required
    /// exactly where the judged comparison is not a SIMD form of the level the entry measures,
    /// and only there ([`crate::cycle_gate::check_reference_levels`],
    /// [`crate::cycle_gate::check_volk_protokernels`]); never on an `info` entry.
    pub unequal: Option<String>,
    /// The accuracy of an `info` entry (R026, the maintainer's order of 2026-12-16): `info`
    /// drops the judgement of its cycles, `"accuracy": "judged"` keeps that of its SNR against
    /// its opponent (R026, [`SNR_MARGIN_DB`], with its `accuracy_waiver`, `accuracy_unfused` or
    /// `accuracy_trade`),
    /// `"accuracy": "reported"` says that its opponent does other work, so its SNR is reported
    /// only. Never on a `release` or `dev` entry, whose accuracy is always judged; which `info`
    /// entries state it is [`crate::cycle_gate::check_scalar_information`]'s matter.
    pub accuracy: Option<Accuracy>,
}

/// The accuracy of an `info` entry ([`Limit::accuracy`], R026).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accuracy {
    /// Its SNR against its opponent is judged as for a `release` or `dev` entry (R026).
    Judged,
    /// Its opponent does other work: its SNR is reported, not judged.
    Reported,
}

impl Limit {
    /// Whether the accuracy of the entry is judged (R026): every `release` and `dev` entry,
    /// and an `info` entry with `"accuracy": "judged"` (R026).
    #[must_use]
    pub fn accuracy_judged(&self) -> bool {
        self.status != Status::Info || self.accuracy == Some(Accuracy::Judged)
    }
}

#[cfg(test)]
impl Limit {
    /// A `release` entry without waivers.
    #[must_use]
    pub const fn release() -> Self {
        Limit {
            status: Status::Release,
            info_reason: None,
            waiver: None,
            accuracy_waiver: None,
            accuracy_unfused: None,
            accuracy_trade: None,
            contract_trade: None,
            slower_because: None,
            unequal: None,
            accuracy: None,
        }
    }
}

/// The reason of an `info` entry is information, not a waiver: every `info` entry has an
/// `info_reason`, so that no entry becomes `info` without saying why, and no `waiver`; a `release`
/// or `dev` entry has no `info_reason`, so that a waiver stays a real exception.
fn check_info_reason(
    kernel: &str,
    level: &str,
    status: Status,
    info_reason: bool,
    waiver: bool,
) -> anyhow::Result<()> {
    match (status, info_reason, waiver) {
        (Status::Info, false, _) => bail!(
            "limits.json: `{kernel}.{level}`: an `info` entry needs an `info_reason` that says why it is not judged"
        ),
        (Status::Info, true, true) => bail!(
            "limits.json: `{kernel}.{level}`: an `info` entry is not judged and has no `waiver`; its reason is its `info_reason`"
        ),
        (Status::Release | Status::Dev, true, _) => bail!(
            "limits.json: `{kernel}.{level}`: an `info_reason` is only for an `info` entry; a `release` or `dev` entry states an exception as a `waiver`"
        ),
        _ => Ok(()),
    }
}

/// The mark of an unequal comparison (R007) is a non-empty text on a judged entry: an `info`
/// entry is not judged, so its comparison needs no mark.
fn check_unequal(
    kernel: &str,
    level: &str,
    status: Status,
    unequal: Option<&str>,
) -> anyhow::Result<()> {
    match (status, unequal) {
        (_, Some(t)) if t.trim().is_empty() => bail!(
            "limits.json: `{kernel}.{level}`: `unequal` must say why the comparison is not like with like (R007)"
        ),
        (Status::Info, Some(_)) => bail!(
            "limits.json: `{kernel}.{level}`: an `info` entry is not judged, so it has no `unequal` mark (R007)"
        ),
        _ => Ok(()),
    }
}

/// An `accuracy_unfused` names the decision of the contract of its own kernel (R026): a
/// `K-<kernel>-<n>` whose kernel is the entry or its beginning (`K-mul-4` for `mul_scalar`).
fn check_unfused(kernel: &str, level: &str, unfused: Option<&str>) -> anyhow::Result<()> {
    let Some(text) = unfused else {
        return Ok(());
    };
    let named = text
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .filter_map(|w| w.strip_prefix("K-")?.rsplit_once('-'))
        .filter(|(_, n)| n.parse::<u32>().is_ok())
        .any(|(k, _)| {
            !k.is_empty()
                && kernel
                    .strip_prefix(k)
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('_'))
        });
    if !named {
        bail!(
            "limits.json: `{kernel}.{level}`: an `accuracy_unfused` names the decision of the contract of its kernel, `K-<kernel>-<n>` (R026)"
        );
    }
    Ok(())
}

/// The accuracy of an entry (R026): `"accuracy"` is `"judged"` or `"reported"`, only on an `info`
/// entry; an `accuracy_waiver`, `accuracy_unfused` or `accuracy_trade` on an `info` entry needs `"judged"`, since
/// only a judged accuracy has something to waive or trade.
fn check_accuracy(
    kernel: &str,
    level: &str,
    status: Status,
    accuracy: Option<&Value>,
    waived_or_traded: bool,
) -> anyhow::Result<Option<Accuracy>> {
    let accuracy = match accuracy {
        None => None,
        Some(v) => match v.as_str() {
            Some("judged") => Some(Accuracy::Judged),
            Some("reported") => Some(Accuracy::Reported),
            _ => bail!(
                "limits.json: `{kernel}.{level}`: `accuracy` is `\"judged\"` or `\"reported\"`, not {v} (R026)"
            ),
        },
    };
    match (status, accuracy) {
        (Status::Release | Status::Dev, Some(_)) => bail!(
            "limits.json: `{kernel}.{level}`: `accuracy` is only for an `info` entry; the accuracy of a `release` or `dev` entry is always judged (R026)"
        ),
        (Status::Info, None | Some(Accuracy::Reported)) if waived_or_traded => bail!(
            "limits.json: `{kernel}.{level}`: an `info` entry has an `accuracy_waiver`, `accuracy_unfused` or `accuracy_trade` only with `\"accuracy\": \"judged\"`: an accuracy that is not judged has nothing to waive or trade (R026)"
        ),
        _ => Ok(accuracy),
    }
}

/// The parsed `benches/limits.json`: the caps, and the entries by kernel, then level.
#[derive(Clone, Debug, Default)]
pub struct Limits {
    /// The ratio limits.
    pub caps: Caps,
    entries: BTreeMap<String, BTreeMap<String, Limit>>,
}

impl Limits {
    /// Parses the file: `{ "_limits": { "release": 1.10, ... }, "<kernel>": { "<level>": {
    /// "status": "release" | "dev" | "info", "info_reason": "<text>", "waiver": "<text>",
    /// "accuracy_waiver": "<text>", "accuracy_unfused": "<text>",
    /// "accuracy_trade": "<text>", "contract_trade": "<text>", "slower_because": "<kind>: <text>",
    /// "unequal": "<text>", "accuracy": "judged" | "reported" } } }`.
    /// Other keys starting with `_` are comments.
    ///
    /// # Errors
    /// Invalid JSON, an unknown status, a cap that is not a positive number, an `info` entry
    /// without an `info_reason` or with a `waiver`, or an `info_reason` on a `release` or `dev`
    /// entry; an `unequal` mark on an `info` entry or without a text (R007); an
    /// `accuracy` other than `judged` or `reported`, on a `release` or `dev` entry, or an
    /// `accuracy_waiver`, `accuracy_unfused` or `accuracy_trade` on an `info` entry without `"accuracy": "judged"`
    /// (R026); an `accuracy_unfused` that names no decision of its kernel (R026).
    #[allow(
        clippy::large_stack_frames,
        reason = "one `Limit` per entry is built in place; xtask is a host tool"
    )]
    pub fn parse(text: &str) -> anyhow::Result<Limits> {
        let value: Value = serde_json::from_str(text).context("limits.json is not valid JSON")?;
        let Some(kernels) = value.as_object() else {
            bail!("limits.json must be an object");
        };
        let mut caps = Caps::default();
        if let Some(over) = kernels.get("_limits") {
            let Some(over) = over.as_object() else {
                bail!("limits.json: `_limits` must be an object");
            };
            for (name, v) in over {
                let x = v
                    .as_f64()
                    .filter(|x| *x > 0.0)
                    .ok_or_else(|| anyhow!("limits.json: `_limits.{name}` must be > 0"))?;
                match name.as_str() {
                    "release" => caps.release = x,
                    "dev" => caps.dev = x,
                    "warn" => caps.warn = x,
                    "goal" => caps.goal = x,
                    _ => bail!("limits.json: unknown cap `_limits.{name}`"),
                }
            }
        }
        let mut entries = BTreeMap::new();
        for (kernel, levels) in kernels {
            if kernel.starts_with('_') {
                continue;
            }
            let Some(levels) = levels.as_object() else {
                bail!("limits.json: `{kernel}` must be an object");
            };
            let mut per_level = BTreeMap::new();
            for (level, entry) in levels {
                let status = match entry.get("status").and_then(Value::as_str) {
                    Some("release") => Status::Release,
                    Some("dev") => Status::Dev,
                    Some("info") => Status::Info,
                    other => bail!("limits.json: `{kernel}.{level}`: unknown status {other:?}"),
                };
                // A target on a comparison of our code with our own code is a verdict on our own
                // code, which the measurement order forbids.
                if entry.get("own_target").is_some() {
                    bail!(
                        "limits.json: `{kernel}.{level}`: `own_target` is no longer a field: an own-kernel comparison is information without a target"
                    );
                }
                let text = |key: &str| entry.get(key).and_then(Value::as_str).map(str::to_string);
                let (info_reason, waiver) = (text("info_reason"), text("waiver"));
                check_info_reason(
                    kernel,
                    level,
                    status,
                    info_reason.is_some(),
                    waiver.is_some(),
                )?;
                let unequal = text("unequal");
                check_unequal(kernel, level, status, unequal.as_deref())?;
                let (accuracy_waiver, accuracy_trade) =
                    (text("accuracy_waiver"), text("accuracy_trade"));
                let accuracy_unfused = text("accuracy_unfused");
                check_unfused(kernel, level, accuracy_unfused.as_deref())?;
                let accuracy = check_accuracy(
                    kernel,
                    level,
                    status,
                    entry.get("accuracy"),
                    accuracy_waiver.is_some()
                        || accuracy_unfused.is_some()
                        || accuracy_trade.is_some(),
                )?;
                per_level.insert(
                    level.clone(),
                    Limit {
                        status,
                        info_reason,
                        waiver,
                        accuracy_waiver,
                        accuracy_unfused,
                        accuracy_trade,
                        contract_trade: text("contract_trade"),
                        slower_because: text("slower_because"),
                        unequal,
                        accuracy,
                    },
                );
            }
            entries.insert(kernel.clone(), per_level);
        }
        Ok(Limits { caps, entries })
    }

    /// The entry of a kernel on a level, `None` if it is not listed.
    #[must_use]
    pub fn get(&self, kernel: &str, level: &str) -> Option<&Limit> {
        self.entries.get(kernel).and_then(|l| l.get(level))
    }

    /// Every entry: kernel, level and its limit, sorted by kernel, then level.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str, &Limit)> {
        self.entries.iter().flat_map(|(kernel, levels)| {
            levels
                .iter()
                .map(move |(level, limit)| (kernel.as_str(), level.as_str(), limit))
        })
    }
}

/// The phrase of a waiver that keeps a `dev` entry above the `dev` limit while the maintainer
/// decides it (R022).
pub const AWAITING: &str = "awaiting the maintainer's decision";

/// Whether a plain `waiver` may cover a ratio `worst` above the limit of `status` (R022, the
/// maintainer's measurement order): never for `release` above [`Caps::release`] (only an
/// `accuracy_trade` or a `contract_trade` keeps `release` there, up to
/// [`crate::cycle_gate::TRADE_CAP`]: the entry is
/// `dev` with its open issue), and for `dev` above [`Caps::dev`] only while the waiver names its
/// open issue `#<n>` and says that it is [`AWAITING`]. `Err` says why not.
///
/// # Errors
/// The waiver cannot cover the ratio.
pub fn waiver_above_cap(
    caps: &Caps,
    status: Status,
    worst: f64,
    waiver: &str,
) -> Result<(), String> {
    match status {
        Status::Release if worst > caps.release => Err(format!(
            "a waiver cannot keep a `release` entry above the release limit of {:.2}x: only an `accuracy_trade` or a `contract_trade` keeps it `release` (up to {:.2}x, R023, R024); otherwise it is `dev` with its open issue (R022)",
            caps.release,
            crate::cycle_gate::TRADE_CAP
        )),
        Status::Dev if worst > caps.dev => {
            let names_item = !crate::issues::named(waiver).is_empty();
            if names_item && waiver.contains(AWAITING) {
                Ok(())
            } else {
                Err(format!(
                    "a waiver keeps a `dev` entry above the dev limit of {:.2}x only while it names its open issue `#<n>` and says \"{AWAITING}\" (R022)",
                    caps.dev
                ))
            }
        }
        _ => Ok(()),
    }
}

pub(crate) fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// Extracts the instruction count from the output of a counter.
pub mod parse {
    use anyhow::bail;

    /// The total of the QEMU `insn` plugin: `total insns: N`, or the sum of the lines
    /// `cpu K insns: N`.
    ///
    /// # Errors
    /// Neither form is present.
    pub fn qemu_insn(stderr: &str) -> anyhow::Result<u64> {
        let mut sum = 0u64;
        let mut seen = false;
        for line in stderr.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("total insns:") {
                return Ok(rest.trim().parse()?);
            }
            if line.starts_with("cpu ")
                && let Some(n) = line.split("insns:").nth(1)
            {
                sum += n.trim().parse::<u64>()?;
                seen = true;
            }
        }
        if seen {
            Ok(sum)
        } else {
            bail!("no instruction count in the QEMU plugin output")
        }
    }
}

/// The command line of `cargo xtask count`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// `--platform`.
    pub platform: Option<String>,
    /// `--kernel` (repeatable): only these kernels.
    pub kernels: Vec<String>,
    /// Not `--no-write`.
    pub write: bool,
}

const USAGE: &str = "usage: cargo xtask count --platform cortex-m4 [--kernel NAME]... [--no-write]";

impl Options {
    /// Parses the arguments after `count`.
    ///
    /// # Errors
    /// An unknown option or a missing value.
    pub fn parse(args: &[&str]) -> anyhow::Result<Options> {
        let mut o = Options {
            write: true,
            ..Options::default()
        };
        let mut it = args.iter();
        while let Some(arg) = it.next() {
            let mut value = || {
                it.next()
                    .map(|s| (*s).to_string())
                    .ok_or_else(|| anyhow!("`{arg}` needs a value; {USAGE}"))
            };
            match *arg {
                "--platform" => o.platform = Some(value()?),
                "--kernel" => o.kernels.push(value()?),
                "--no-write" => o.write = false,
                other => bail!("unknown option `{other}`; {USAGE}"),
            }
        }
        Ok(o)
    }
}

/// Runs `cargo xtask count --platform cortex-m4 [--kernel NAME]... [--no-write]`.
///
/// # Errors
/// Another platform (every SIMD level is measured in cycles, `cargo measure`), or a tool that
/// is missing or fails.
pub fn run(root: &Path, args: &[&str]) -> anyhow::Result<bool> {
    let options = Options::parse(args)?;
    match options.platform.as_deref() {
        Some("cortex-m4") => crate::count_embedded::run(root, &options.kernels, options.write),
        Some(p) => bail!(
            "`{p}` is measured in cycles per sample: `cargo measure <kernel> --platform {p}`; {USAGE}"
        ),
        None => bail!("{USAGE}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_caps_come_from_limits_json() {
        let l = Limits::parse(
            r#"{ "_limits": { "release": 1.10 }, "k": { "avx2": { "status": "release" } } }"#,
        )
        .unwrap();
        assert_eq!(l.caps.release, 1.10);
        assert_eq!(l.caps.dev, 1.50);
        assert_eq!(l.get("k", "avx2").map(|x| x.status), Some(Status::Release));
        assert!(Limits::parse(r#"{ "_limits": { "release": 0 } }"#).is_err());
        assert!(Limits::parse(r#"{ "_limits": { "fast": 1.0 } }"#).is_err());
    }

    #[test]
    fn the_reason_of_an_info_entry_is_its_info_reason_not_a_waiver() {
        let parse = |e: &str| Limits::parse(&format!(r#"{{ "k": {{ "avx2": {e} }} }}"#));
        let l = parse(r#"{ "status": "info", "info_reason": "no fair library" }"#).unwrap();
        let k = l.get("k", "avx2").unwrap();
        assert_eq!(k.info_reason.as_deref(), Some("no fair library"));
        assert_eq!(k.waiver, None);
        assert!(parse(r#"{ "status": "dev", "waiver": "see #1" }"#).is_ok());
        // Every `info` entry says why, and no `info` entry has a waiver.
        for bad in [
            r#"{ "status": "info" }"#,
            r#"{ "status": "info", "waiver": "no fair library" }"#,
            r#"{ "status": "info", "info_reason": "x", "waiver": "y" }"#,
            r#"{ "status": "release", "info_reason": "x" }"#,
            r#"{ "status": "dev", "info_reason": "x", "waiver": "see #1" }"#,
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn an_unequal_mark_is_a_text_on_a_judged_entry_only() {
        let parse = |e: &str| Limits::parse(&format!(r#"{{ "k": {{ "simd128": {e} }} }}"#));
        let l = parse(r#"{ "status": "release", "unequal": "the library is scalar C" }"#).unwrap();
        let k = l.get("k", "simd128").unwrap();
        assert_eq!(k.unequal.as_deref(), Some("the library is scalar C"));
        assert!(parse(r#"{ "status": "dev", "unequal": "x", "waiver": "see #1" }"#).is_ok());
        assert_eq!(
            parse(r#"{ "status": "release" }"#)
                .unwrap()
                .get("k", "simd128")
                .unwrap()
                .unequal,
            None
        );
        for bad in [
            r#"{ "status": "info", "info_reason": "x", "unequal": "y" }"#,
            r#"{ "status": "release", "unequal": "" }"#,
            r#"{ "status": "dev", "unequal": "  " }"#,
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_waiver_keeps_no_entry_above_its_cap_except_dev_awaiting_the_maintainer() {
        let caps = Caps::default();
        let w = "see #1: slow";
        assert!(waiver_above_cap(&caps, Status::Release, 1.15, w).is_err());
        assert!(waiver_above_cap(&caps, Status::Dev, 1.4, w).is_ok());
        assert!(waiver_above_cap(&caps, Status::Dev, 1.6, w).is_err());
        let awaiting = "see #1: 1.6 of the library, awaiting the maintainer's decision";
        assert!(waiver_above_cap(&caps, Status::Dev, 1.6, awaiting).is_ok());
        assert!(
            waiver_above_cap(
                &caps,
                Status::Dev,
                1.6,
                "awaiting the maintainer's decision"
            )
            .is_err()
        );
    }

    #[test]
    fn limits_json_rejects_an_unknown_status() {
        assert!(Limits::parse(r#"{ "k": { "avx2": { "status": "fast" } } }"#).is_err());
        assert!(Limits::parse("[]").is_err());
        assert!(Limits::parse("{").is_err());
    }

    #[test]
    fn qemu_output_is_parsed() {
        assert_eq!(
            parse::qemu_insn("cpu 0 insns: 10\ncpu 1 insns: 5\n").unwrap(),
            15
        );
        assert_eq!(parse::qemu_insn("total insns: 99\n").unwrap(), 99);
        assert!(parse::qemu_insn("").is_err());
    }

    #[test]
    fn options_are_parsed_and_only_the_cortex_m4_is_counted() {
        let o = Options::parse(&["--platform", "cortex-m4", "--kernel", "biquad"]).unwrap();
        assert_eq!(o.platform.as_deref(), Some("cortex-m4"));
        assert_eq!(o.kernels, vec!["biquad".to_string()]);
        assert!(o.write);
        assert!(Options::parse(&["--platform"]).is_err());
        assert!(Options::parse(&["--strict"]).is_err());
        let root = Path::new(".");
        for p in ["wasm32", "x86_64"] {
            let e = run(root, &["--platform", p]).unwrap_err().to_string();
            assert!(e.contains("cargo measure"), "{p}: {e}");
        }
    }
}
