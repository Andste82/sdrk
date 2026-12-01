//! M19: `squelch` is not accelerated. The `C32` variant is gated against the `pwr_squelch_cc`
//! loop of GNU Radio (`release` at every level, `avx2-runtime` included, which is judged against
//! the library as every level, D2764); `squelch_cq15` has no counterpart and is
//! counted as information at every level (at `simd128` as every fixed-point entry, D3352). The committed cycle records of `simd128` compare with
//! what `benches/limits.json` judges them against (every level is measured in cycles since O4,
//! D3306).

#![allow(clippy::expect_used, clippy::indexing_slicing)]

use std::fs;
use std::path::PathBuf;

use serde_json::Value;

const KERNELS: [&str; 2] = ["squelch", "squelch_cq15"];

const LEVELS: [&str; 7] = [
    "sse2",
    "sse4.2",
    "avx2",
    "avx2-runtime",
    "avx512",
    "neon",
    "simd128",
];

fn bench_file(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("benches")
        .join(name);
    let text = fs::read_to_string(&path).expect("read the bench file");
    serde_json::from_str(&text).expect("parse the bench file")
}

/// The status `benches/limits.json` gives an entry.
fn expected_status(kernel: &str) -> &'static str {
    if kernel == "squelch" {
        "release"
    } else {
        "info"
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
fn the_simd128_records_compare_squelch_with_gnu_radio_and_the_q15_variant_with_the_fallback() {
    for kernel in KERNELS {
        let record = simd128_record(kernel);
        assert!(simulated(&record), "simd128/{kernel}: {record}");
        let (kind, name) = if kernel == "squelch" {
            ("library", "GNU Radio pwr_squelch_cc")
        } else {
            ("own_fallback", "sdrk fallback")
        };
        assert_eq!(record["comparison_kind"].as_str(), Some(kind), "{kernel}");
        assert!(
            record["compared_with"]
                .as_str()
                .is_some_and(|c| c.starts_with(name)),
            "simd128/{kernel}: {record}"
        );
    }
}

#[test]
fn the_limits_file_gates_squelch_c32_against_gnu_radio() {
    let limits = bench_file("limits.json");
    for kernel in KERNELS {
        for level in LEVELS {
            let entry = &limits[kernel][level];
            let status = entry["status"].as_str();
            assert_eq!(
                status,
                Some(expected_status(kernel)),
                "{kernel}/{level}: {status:?}"
            );
            if status == Some("info") {
                // At `simd128` a fixed-point entry is information by D3352, which its waiver
                // names; elsewhere `squelch_cq15` is information because it has no counterpart.
                let reason = if level == "simd128" {
                    "D3352"
                } else {
                    "not accelerated"
                };
                assert!(
                    entry["waiver"].as_str().is_some_and(|w| w.contains(reason)),
                    "{kernel}/{level} has no waiver text"
                );
            }
        }
    }
}
