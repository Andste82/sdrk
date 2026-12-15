//! M22 with the references of D15 and D16: `biquad` C32 and `biquad_real` f32 are counted
//! against KFR at every level (CMSIS-DSP as information), `biquad` CQ15 and
//! `biquad_real` Q15 against our scalar (no SIMD Q15 biquad exists on our levels), and four
//! scalar entries count our scalar against CMSIS-DSP's generic C. The SIMD entries against a
//! reference library are `release`; the two Q15 SIMD entries, measured against our own scalar,
//! which is no fair gate for a SIMD branch (D21), are judged against CMSIS-DSP, the opponent of
//! their scalar entries (check B, D3720, D3721): `release`, marked `unequal`; the scalar entries are information at the SIMD
//! levels and judged on the proxy `scalar-a72` (D3409, D3410). `benches/limits.json` must carry the entries at every
//! level, and the cycle records of `simd128` compare with those comparisons (every level is
//! measured in cycles since O4, D3306; `biquad_real` was `dev` there, D3307, and is `release`
//! since its SIMD128 pair, D3360).

#![allow(clippy::expect_used, clippy::indexing_slicing)]

use std::fs;
use std::path::PathBuf;

use serde_json::Value;

const SIMD: [&str; 4] = ["biquad", "biquad_cq15", "biquad_real", "biquad_real_q15"];
const SCALAR: [&str; 4] = [
    "biquad_scalar",
    "biquad_cq15_scalar",
    "biquad_real_scalar",
    "biquad_real_q15_scalar",
];
const LEVELS: [&str; 6] = ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"];

fn bench_file(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("benches")
        .join(name);
    let text = fs::read_to_string(&path).expect("read the bench file");
    serde_json::from_str(&text).expect("parse the bench file")
}

/// The status of an entry at `level`.
fn expected_status(kernel: &str, level: &str) -> &'static str {
    match (kernel, level) {
        // The fixed-point SIMD entries have no SIMD library: CMSIS-DSP, the opponent of their
        // scalar entries, judges them (check B, D3720, D3721); the scalar entries are information
        // at the SIMD levels (D3409).
        ("biquad_cq15" | "biquad_real_q15", _) => "release",
        (k, _) if k.ends_with("_scalar") => "info",
        _ => "release",
    }
}

#[test]
fn every_biquad_entry_has_its_status_at_every_level() {
    let limits = bench_file("limits.json");
    for kernel in SIMD.into_iter().chain(SCALAR) {
        for level in LEVELS {
            let status = expected_status(kernel, level);
            let entry = &limits[kernel][level];
            assert_eq!(entry["status"].as_str(), Some(status), "{kernel}/{level}");
            // An `info` entry states why it is not judged.
            if status == "info" {
                assert!(entry["info_reason"].is_string(), "{kernel}/{level}");
            }
            // Judged against CMSIS-DSP's generic C, the fixed-point SIMD entries are unequal
            // comparisons (D3690).
            if matches!(kernel, "biquad_cq15" | "biquad_real_q15") {
                assert!(
                    entry["unequal"]
                        .as_str()
                        .is_some_and(|w| w.contains("CMSIS-DSP")),
                    "{kernel}/{level}"
                );
            }
            if kernel.ends_with("_scalar") {
                assert!(
                    entry["info_reason"]
                        .as_str()
                        .is_some_and(|w| w.contains("D3409")),
                    "{kernel}/{level}"
                );
            }
        }
        // avx2-runtime is judged against the library of `avx2` as every level (D2764): the SIMD
        // entries have the status of `avx2`; the scalar entries are measured there as the scalar
        // side of D321 (rule 12a, D3650) and are information, as at every SIMD level (D3409).
        if SIMD.contains(&kernel) {
            assert_eq!(
                limits[kernel]["avx2-runtime"]["status"].as_str(),
                Some(expected_status(kernel, "avx2")),
                "{kernel}"
            );
        } else {
            let entry = &limits[kernel]["avx2-runtime"];
            assert_eq!(entry["status"].as_str(), Some("info"), "{kernel}");
            assert!(
                entry["info_reason"]
                    .as_str()
                    .is_some_and(|w| w.contains("D3409") && w.contains("D3650")),
                "{kernel}"
            );
        }
    }
}

/// The comparison an entry is judged against (the same at every level).
fn expected(kernel: &str) -> &'static str {
    match kernel {
        "biquad" | "biquad_real" => "KFR",
        "biquad_cq15" | "biquad_real_q15" => "scalar",
        _ => "CMSIS-DSP",
    }
}

/// The cycle record of `kernel` at `simd128` (`benches/results/cycles/wasm32.json`; `simd128` is
/// measured in cycles since round O4, D3306).
fn simd128_record(kernel: &str) -> Value {
    bench_file("results/cycles/wasm32.json")["levels"]["simd128"]["entries"][kernel].clone()
}

/// Whether a cycle record holds both models.
fn simulated(record: &Value) -> bool {
    ["reference_model", "counter_model"].iter().all(|m| {
        record[*m]["ours"]["cycles_per_sample"]
            .as_f64()
            .is_some_and(|v| v > 0.0)
            && record[*m]["comparison"]["cycles_per_sample"]
                .as_f64()
                .is_some_and(|v| v > 0.0)
    })
}

#[test]
fn the_simd128_records_compare_every_biquad_entry_with_its_comparison() {
    for kernel in SIMD.into_iter().chain(SCALAR) {
        let record = simd128_record(kernel);
        assert!(simulated(&record), "simd128/{kernel}: {record}");
        let want = expected(kernel);
        assert!(
            record["compared_with"]
                .as_str()
                .is_some_and(|c| c.contains(want)),
            "simd128/{kernel} is not compared with {want}"
        );
    }
}

/// Both sides of the Cortex-M4 comparison are tuned for the same core (D30): the workload is
/// built with `-C target-cpu=cortex-m4`, as CMSIS-DSP is with `-mcpu=cortex-m4`, and the report
/// records it.
#[test]
fn the_cortex_m4_workload_is_built_for_the_cpu_of_the_reference() {
    let config = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("targets")
        .join("qemu-cortex-m4")
        .join(".cargo")
        .join("config.toml");
    let text = fs::read_to_string(&config).expect("read the cargo config of the M4 target");
    let flag = format!("\"target-cpu={}\"", xtask::count_embedded::TARGET_CPU);
    assert!(
        text.lines()
            .any(|l| l.trim_start().starts_with("rustflags") && l.contains(&flag)),
        "{} does not set {flag}",
        config.display()
    );
    let result = bench_file("results/cortex-m4.json");
    assert_eq!(
        result["build"]["target_cpu"].as_str(),
        Some(xtask::count_embedded::TARGET_CPU)
    );
    let cmsis = result["references"]["libraries"]["cmsis_dsp"]["build"]
        .as_str()
        .unwrap_or("");
    assert!(
        cmsis.contains(&format!("-mcpu={}", xtask::count_embedded::TARGET_CPU)),
        "{cmsis}"
    );
}

/// The Cortex-M4 report (open item M22-10, closed) has the four biquad kernels of our scalar
/// with CMSIS-DSP built for the M4F next to them and both SNRs on the same input, and no limit
/// or verdict (report only, like every entry of that report).
#[test]
fn the_cortex_m4_report_compares_the_biquad_scalar_with_cmsis_dsp() {
    let result = bench_file("results/cortex-m4.json");
    assert_eq!(result["status"].as_str(), Some("report only, no limits"));
    let libraries = &result["references"]["libraries"];
    assert_eq!(libraries["cmsis_dsp"]["version"].as_str(), Some("1.18.0"));
    assert_eq!(libraries["cmsis_core"]["version"].as_str(), Some("6.3.0"));
    for kernel in SIMD {
        let entry = &result["kernels"][kernel];
        assert_eq!(entry["implementation"].as_str(), Some("scalar"), "{kernel}");
        assert_eq!(entry["samples_per_call"].as_u64(), Some(4096), "{kernel}");
        let ours = entry["instructions_per_sample"].as_f64().unwrap_or(0.0);
        let other = entry["other_instr_per_sample"].as_f64().unwrap_or(0.0);
        assert!(ours > 0.0 && other > 0.0, "cortex-m4/{kernel}: {entry}");
        let ratio = entry["ratio"].as_f64().unwrap_or(f64::NAN);
        assert!(
            (ratio - ours / other).abs() < 0.01,
            "cortex-m4/{kernel}: {entry}"
        );
        assert!(
            entry["compared_with"]
                .as_str()
                .is_some_and(|c| c.contains("CMSIS-DSP 1.18.0") && c.contains("Cortex-M4")),
            "cortex-m4/{kernel}: {entry}"
        );
        for side in ["ours", "other"] {
            assert!(
                entry["snr_db"][side].as_f64().is_some_and(|v| v > 40.0),
                "cortex-m4/{kernel}: {entry}"
            );
        }
        assert!(
            entry["status"].is_null() && entry["verdict"].is_null(),
            "{kernel}"
        );
    }
}
