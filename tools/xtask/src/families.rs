//! The families of the measurement binary `benches/kernels` and the build that a selection of
//! entries needs.
//!
//! A family is a module `<family>_family.rs` of `benches/kernels/src` and a cargo feature of the
//! same name; `all`, the default, is every one of them. `cargo measure <kernel>` builds only the
//! families of its entries ([`Build::of`]); CI, every record and a selection of every family
//! build `all`. The records are never written from a build of some families
//! ([`crate::cycle_results::levels_of`]).
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::path::Path;
use std::process::Command;

use anyhow::{Context, anyhow, bail};

/// The families and their kernels. A name stands for its entry and for every entry that starts
/// with it and `_` (as on the command line of `cargo measure`); where several names fit an
/// entry, the longest decides: `costas_qam16_scalar` belongs to `qam`, not to `costas`.
pub const FAMILIES: [(&str, &[&str]); 37] = [
    ("agc", &["agc", "squelch"]),
    ("am", &["am_mod"]),
    ("biquad", &["biquad"]),
    ("bit_scramble", &["bit_scramble", "bit_descramble"]),
    (
        "channelize",
        &["channelize", "channel_select", "channel_bank"],
    ),
    (
        "coding",
        &["bit_deinterleave", "depuncture", "viterbi_block"],
    ),
    ("convert", &["convert"]),
    ("costas", &["costas"]),
    ("dot", &["dot", "scale"]),
    ("equalize", &["dot_complex", "equalize"]),
    ("fft", &["fft", "rfft"]),
    ("fir", &["fir", "resample"]),
    ("fm", &["fm_mod", "quad_demod"]),
    ("fused", &["ddc", "duc", "fm_demod"]),
    ("gauss_noise", &["gauss_noise", "noise_block"]),
    (
        "halfband",
        &["halfband_decimate", "halfband_ref", "real_to_complex"],
    ),
    ("ism", &["band_pulse_detect", "burst_detect"]),
    (
        "math",
        &["add", "mul", "oscillate", "interleave", "deinterleave"],
    ),
    ("morse", &["morse_encode", "morse_decode"]),
    ("noise", &["noise_blank", "auto_notch"]),
    (
        "ofdm",
        &[
            "differential_detect",
            "differential_encode",
            "from_lanes",
            "moving_sum",
            "ofdm_demod",
            "ofdm_mod",
            "ofdm_sync",
            "subcarrier_demap",
            "subcarrier_map",
            "to_lanes",
        ],
    ),
    ("onepole", &["dc_block", "deemphasis", "preemph_limit"]),
    (
        "proto",
        &["crc16", "crc24", "crc32", "frame_encode", "frame_decode"],
    ),
    ("psk", &["psk_demod"]),
    (
        "qam",
        &[
            "costas_qam16",
            "costas_qam64",
            "costas_qam256",
            "costas_qam1024",
            "equalize_qam16",
            "equalize_qam64",
            "equalize_qam256",
            "equalize_qam1024",
            "frame_decode_four",
            "iq_offset",
            "psk_mod",
            "pulse_match",
            "pulse_shape",
            "qam_acquire",
            "qam_demod",
            "qam_frame_decode",
            "qam_frame_encode",
            "qam_mod",
            "qam_soft_bits",
            "symbol_demap",
            "symbol_map",
        ],
    ),
    ("rds", &["rds_demod", "rds_decode"]),
    ("rds_tx", &["rds_shape", "stereo_encode_rds"]),
    ("rotate", &["rotate"]),
    ("scramble", &["scramble"]),
    (
        "snr_estimate",
        &[
            "snr_estimate",
            "symbol_rate_estimate",
            "carrier_estimate",
            "constellation_stats",
        ],
    ),
    (
        "spectrum",
        &[
            "emission_detect",
            "mag",
            "noise_floor",
            "power_db",
            "spectrum",
            "window",
        ],
    ),
    (
        "stats",
        &[
            "iq_moments",
            "signal_stats",
            "interval_stats",
            "histogram",
            "inst_freq_fit",
            "pulse_describe",
            "eye_stats",
        ],
    ),
    ("stereo", &["stereo_matrix", "stereo_pll"]),
    ("stereo_tx", &["preemph_limit_stereo", "stereo_encode"]),
    ("symbol", &["symbol_sync"]),
    ("viterbi", &["viterbi"]),
    ("xcorr", &["xcorr_fft", "correlate"]),
];

/// The family of `entry`, `None` for an entry that no name of [`FAMILIES`] fits.
#[must_use]
pub fn family_of(entry: &str) -> Option<&'static str> {
    FAMILIES
        .iter()
        .flat_map(|(family, names)| names.iter().map(move |n| (*family, *n)))
        .filter(|(_, n)| crate::measure::selects(n, entry))
        .max_by_key(|(_, n)| n.len())
        .map(|(family, _)| family)
}

/// Which workloads a measurement binary holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Build {
    /// Every family (the feature `all`): the binary of the records.
    All,
    /// Only these families, sorted.
    Families(Vec<&'static str>),
}

impl Build {
    /// The smallest build that holds `entries`; [`Build::All`] if that is every family.
    ///
    /// # Errors
    /// An entry without a family.
    pub fn of(entries: &[String]) -> anyhow::Result<Build> {
        let mut families = entries
            .iter()
            .map(|e| family_of(e).ok_or_else(|| anyhow!("the entry `{e}` has no family")))
            .collect::<anyhow::Result<Vec<_>>>()?;
        families.sort_unstable();
        families.dedup();
        Ok(if families.len() == FAMILIES.len() {
            Build::All
        } else {
            Build::Families(families)
        })
    }

    /// The arguments of `cargo build` that select the workloads, with the feature `std` where
    /// `std` is set.
    #[must_use]
    pub fn cargo_args(&self, std: bool) -> Vec<String> {
        let mut features: Vec<&str> = Vec::new();
        let mut args = Vec::new();
        if let Build::Families(families) = self {
            args.push("--no-default-features".to_string());
            features.extend(families);
        }
        if std {
            features.push("std");
        }
        if !features.is_empty() {
            args.extend(["--features".to_string(), features.join(",")]);
        }
        args
    }

    /// The name of the build in the output and the JSON of `cargo measure`: `all`, or the
    /// families joined by `+`.
    #[must_use]
    pub fn name(&self) -> String {
        match self {
            Build::All => "all".to_string(),
            Build::Families(families) => families.join("+"),
        }
    }

    /// Checks that a binary that says it holds `families` is of this build.
    ///
    /// # Errors
    /// It holds others, or does not say.
    pub fn require(&self, families: Option<&str>) -> anyhow::Result<()> {
        if families != Some(&*self.name()) {
            bail!(
                "the measurement binary holds the families {}, not {}: another run built it at the same time; run the command again",
                families.unwrap_or("?"),
                self.name()
            );
        }
        Ok(())
    }

    /// The directory of the binary under `benches/target/<level>/bin`, so that no build replaces
    /// the binary of another one: `all`, or a digit and two characters from the hash of the
    /// families. Every name has three characters: the path of the binary lies on the stack of
    /// the measured process, and its length decides where the stack starts and with it which
    /// paths run that depend on the address of a local.
    #[must_use]
    pub fn directory(&self) -> String {
        if *self == Build::All {
            return "all".to_string();
        }
        // FNV-1a.
        let mut h = self.name().bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        let mut out = String::new();
        for base in [10, 36, 36] {
            let digit = u32::try_from(h % base).unwrap_or_default();
            out.extend(char::from_digit(digit, 36));
            h /= base;
        }
        out
    }
}

/// `cargo xtask bench-families`: every family of the measurement binary compiles alone
/// (`cargo check`, without the C opponents).
///
/// # Errors
/// An argument, or cargo cannot be run.
pub fn check_each(root: &Path, args: &[&str]) -> anyhow::Result<bool> {
    if !args.is_empty() {
        bail!("usage: cargo xtask bench-families");
    }
    let mut ok = true;
    for (family, _) in FAMILIES {
        let build = Build::Families(vec![family]);
        println!("==> benches/kernels with the family {family} alone");
        let status = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
            .current_dir(root)
            .args(["check", "--quiet", "--manifest-path"])
            .arg(root.join("benches").join("Cargo.toml"))
            .args(["-p", "kernels", "--lib", "--bins"])
            .args(build.cargo_args(false))
            .status()
            .context("cannot run cargo")?;
        if !status.success() {
            eprintln!("xtask: benches/kernels does not compile with the family {family} alone");
            ok = false;
        }
    }
    Ok(ok)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::bench::KERNELS;

    const LIB: &str = include_str!("../../../benches/kernels/src/lib.rs");
    const MANIFEST: &str = include_str!("../../../benches/kernels/Cargo.toml");

    /// The entries of the dispatch of the measurement binary with the feature of their arm.
    fn dispatch() -> BTreeMap<String, String> {
        let body = LIB.split("pub fn prepare(").nth(1).unwrap();
        let mut arms = body.split("family!(");
        let mut names = arms.next().unwrap();
        let mut out = BTreeMap::new();
        for arm in arms {
            // `"<feature>", <kernel>)`, then the names of the next arm.
            let (_, arm) = arm.split_once('"').unwrap();
            let (feature, rest) = arm.split_once('"').unwrap();
            for name in names.split('"').skip(1).step_by(2) {
                if KERNELS.iter().any(|k| k.name == name) {
                    let old = out.insert(name.to_string(), feature.to_string());
                    assert_eq!(old, None, "{name} has two arms");
                }
            }
            names = rest;
        }
        out
    }

    #[test]
    fn every_entry_has_the_family_of_its_arm_in_the_measurement_binary() {
        let dispatch = dispatch();
        for spec in &KERNELS {
            let family = family_of(spec.name);
            assert!(family.is_some(), "{} has no family", spec.name);
            assert_eq!(
                dispatch.get(spec.name).map(String::as_str),
                family,
                "{}",
                spec.name
            );
        }
        assert_eq!(dispatch.len(), KERNELS.len());
        // Every name of the table selects an entry of its family.
        for (family, names) in FAMILIES {
            for name in names {
                assert!(
                    KERNELS.iter().any(|k| crate::measure::selects(name, k.name)
                        && family_of(k.name) == Some(family)),
                    "{family}: {name}"
                );
            }
        }
    }

    #[test]
    fn every_family_is_a_feature_and_a_module_and_part_of_all() {
        let features = MANIFEST.split("[features]").nth(1).unwrap();
        let all = features
            .split("\nall = [")
            .nth(1)
            .and_then(|t| t.split(']').next())
            .unwrap();
        let mut all: Vec<&str> = all.split('"').skip(1).step_by(2).collect();
        all.retain(|f| *f != "psk_ber");
        let ours: Vec<&str> = FAMILIES.iter().map(|(f, _)| *f).collect();
        assert_eq!(all, ours);
        assert!(ours.is_sorted());
        assert!(features.contains("\ndefault = [\"all\"]\n"));
        for family in ours {
            assert!(
                features.contains(&format!("\n{family} = []\n")),
                "{family} is no feature"
            );
            assert!(
                LIB.contains(&format!("\nmod {family}_family;\n")),
                "{family}"
            );
            assert!(LIB.contains(&format!("feature = \"{family}\"")), "{family}");
        }
    }

    #[test]
    fn the_binary_states_its_families_and_another_build_is_refused() {
        let list = LIB
            .split("built!(\n")
            .nth(1)
            .and_then(|t| t.split(')').next())
            .unwrap();
        let stated: Vec<&str> = list.split('"').skip(1).step_by(2).collect();
        let ours: Vec<&str> = FAMILIES.iter().map(|(f, _)| *f).collect();
        assert_eq!(stated, ours);

        let small = Build::Families(vec!["costas", "qam"]);
        assert!(small.require(Some("costas+qam")).is_ok());
        assert!(Build::All.require(Some("all")).is_ok());
        for other in [Some("all"), Some("qam"), None] {
            assert!(small.require(other).is_err(), "{other:?}");
        }
        assert!(Build::All.require(Some("costas+qam")).is_err());
    }

    #[test]
    fn a_selection_builds_its_families_and_everything_builds_all() {
        let of = |kernel: &str| Build::of(&crate::measure::count_entries(kernel)).unwrap();
        assert_eq!(of("fir"), Build::Families(vec!["fir"]));
        assert_eq!(of("costas"), Build::Families(vec!["costas", "qam"]));
        assert_eq!(of("stereo_encode"), {
            Build::Families(vec!["rds_tx", "stereo_tx"])
        });
        let every: Vec<String> = KERNELS.iter().map(|k| k.name.to_string()).collect();
        assert_eq!(Build::of(&every).unwrap(), Build::All);
        assert!(Build::of(&["no_entry".to_string()]).is_err());

        assert_eq!(Build::All.cargo_args(false), Vec::<String>::new());
        assert_eq!(Build::All.cargo_args(true), ["--features", "std"]);
        assert_eq!(
            of("costas").cargo_args(true),
            ["--no-default-features", "--features", "costas,qam,std"]
        );
        assert_eq!(of("costas").name(), "costas+qam");
    }

    #[test]
    fn every_build_has_a_directory_of_its_own_of_the_same_length() {
        assert_eq!(Build::All.directory(), "all");
        let mut builds: Vec<Build> = FAMILIES
            .iter()
            .map(|(f, _)| Build::Families(vec![f]))
            .collect();
        // Every selection by the name of an entry or by the first word of one.
        for spec in &KERNELS {
            for name in [spec.name, spec.name.split('_').next().unwrap()] {
                let entries = crate::measure::count_entries(name);
                if !entries.is_empty() {
                    builds.push(Build::of(&entries).unwrap());
                }
            }
        }
        let mut directories = BTreeMap::new();
        for build in builds {
            let directory = build.directory();
            assert_eq!(directory.len(), 3, "{directory}");
            assert!(directory.starts_with(|c: char| c.is_ascii_digit()));
            let name = build.name();
            let old = directories.insert(directory, name.clone());
            assert!(old.as_ref().is_none_or(|o| *o == name), "{old:?} {name}");
        }
    }
}
