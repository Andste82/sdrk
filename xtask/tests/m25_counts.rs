//! M25: `preemph_limit` is not accelerated (both recursions run per sample). Both variants
//! (`f32` and `Q15`) are counted through the facade, which is the fallback, against our own
//! fallback as information at every level, including `avx2-runtime`; no library has a peak
//! limiter of this kind. The committed cycle records of `simd128` compare with the fallback (every
//! level is measured in cycles since O4, D3306).

#![allow(clippy::expect_used, clippy::indexing_slicing)]

use std::fs;
use std::path::PathBuf;

use serde_json::Value;

const KERNELS: [&str; 2] = ["preemph_limit", "preemph_limit_q15"];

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

/// Whether `kernel` at `level` is a fixed-point entry at `simd128`, which is information by
/// D3352 and whose waiver names that decision.
fn fixed_point_at_simd128(kernel: &str, level: &str) -> bool {
    level == "simd128" && kernel.split('_').any(|w| w == "q15" || w == "cq15")
}
#[test]
fn the_limits_file_lists_preemph_limit_as_information_at_every_level() {
    let limits = bench_file("limits.json");
    for kernel in KERNELS {
        for level in LEVELS {
            let entry = &limits[kernel][level];
            assert_eq!(entry["status"].as_str(), Some("info"), "{kernel}/{level}");
            assert!(
                entry["waiver"].as_str().is_some_and(
                    |w| if fixed_point_at_simd128(kernel, level) {
                        w.contains("D3352")
                    } else {
                        w.contains("not accelerated")
                    }
                ),
                "{kernel}/{level} has no waiver text"
            );
        }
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
fn the_simd128_records_compare_preemph_limit_with_the_fallback() {
    for kernel in KERNELS {
        let record = simd128_record(kernel);
        assert!(simulated(&record), "simd128/{kernel}: {record}");
        assert_eq!(
            record["compared_with"].as_str(),
            Some("sdrk fallback"),
            "simd128/{kernel}"
        );
        assert_eq!(record["comparison_kind"].as_str(), Some("own_fallback"));
    }
}
