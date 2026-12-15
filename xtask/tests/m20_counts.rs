//! M20: `mag` is accelerated and counted against VOLK, the `C32` `agc` is counted against the
//! `agc_cc` loop of GNU Radio (information, D2768, D2769), and `agc_cq15` and `dc_block_real` are counted as information on
//! every platform (`agc_cq15` and `dc_block_real` `Q15` are not accelerated); `dc_block_real`
//! `f32`, the block scan of the SIMD backend, is judged against KFR's one-section `iir` (D2902).
//! `benches/limits.json`
//! must carry the entries at every level, the cycle records of `simd128` must compare with what
//! it judges them against (every level is measured in cycles since O4, D3306), and the Cortex-M4
//! report (no limits) counts all four kernels of the scalar.

#![allow(clippy::expect_used, clippy::indexing_slicing)]

use std::fs;
use std::path::PathBuf;

use serde_json::Value;

const INFO_KERNELS: [&str; 2] = ["agc_cq15", "dc_block_real_q15"];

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
fn the_unaccelerated_kernels_compare_with_the_scalar_at_simd128() {
    let limits = bench_file("limits.json");
    for kernel in INFO_KERNELS {
        let record = simd128_record(kernel);
        assert!(simulated(&record), "simd128/{kernel}: {record}");
        assert_eq!(record["comparison_kind"].as_str(), Some("own_scalar"));
        assert_eq!(limits[kernel]["simd128"]["status"].as_str(), Some("info"));
    }
}

#[test]
fn dc_block_real_is_judged_against_kfr_at_every_level() {
    // D2902: KFR's `iir` with one section, a library comparison at every level, `release` at
    // every level; at `simd128` `dev` in cycles from O4 (1.12 of KFR on `alderlake`, D3307) until
    // the zero idioms of the `alderlake` model (0.69 / 0.99, D3353).
    let limits = bench_file("limits.json");
    for level in LEVELS {
        assert_eq!(
            limits["dc_block_real"][level]["status"].as_str(),
            Some("release"),
            "dc_block_real/{level}"
        );
    }
    let record = simd128_record("dc_block_real");
    assert!(simulated(&record), "{record}");
    assert!(
        record["compared_with"]
            .as_str()
            .is_some_and(|c| c.contains("KFR 7.2.0 kfr::iir, iir_state<float, 1>")),
        "simd128/dc_block_real is not compared with KFR"
    );
}

#[test]
fn simd128_compares_mag_with_kfr_and_mag_q15_with_volk() {
    // `mag` is judged against KFR's `cabs` at `simd128` (D2850); `mag_q15` is judged against
    // VOLK's generic build, the best available opponent, marked `unequal` (D2768, D3690).
    let limits = bench_file("limits.json");
    for (kernel, library, want) in [
        ("mag", "KFR 7.2.0 cabs(x)", "release"),
        ("mag_q15", "volk_16ic_magnitude_16i", "release"),
    ] {
        let record = simd128_record(kernel);
        assert!(simulated(&record), "simd128/{kernel}: {record}");
        assert!(
            record["compared_with"]
                .as_str()
                .is_some_and(|c| c.starts_with(library)),
            "simd128/{kernel} is not compared with {library}"
        );
        assert_eq!(limits[kernel]["simd128"]["status"].as_str(), Some(want));
        assert_eq!(
            limits[kernel]["simd128"]["unequal"].is_string(),
            kernel == "mag_q15",
            "{kernel}"
        );
    }
}

#[test]
fn simd128_compares_agc_with_gnu_radio() {
    let record = simd128_record("agc");
    assert!(simulated(&record), "{record}");
    assert!(
        record["compared_with"]
            .as_str()
            .is_some_and(|c| c.starts_with("GNU Radio agc_cc")),
        "simd128/agc is not compared with agc_cc"
    );
}

#[test]
fn the_limits_file_judges_agc_against_gnu_radio_marked_unequal_at_every_level() {
    // GNU Radio's `agc_cc` is a scalar loop with the generic flags: no like-with-like gate of the
    // SIMD path (D2769) and no SIMD reference at `simd128` (D2768). No SIMD library has an AGC, so
    // GNU Radio's loop, the best available opponent, judges `agc` at every level, marked
    // `unequal` (D3690); `simd128` is `dev`, without the waiver of IUQ-1 since the method orders
    // the gain that the opponent's wasm loop keeps in memory (D3700, D3705).
    let limits = bench_file("limits.json");
    for level in LEVELS {
        let want = if level == "simd128" { "dev" } else { "release" };
        assert_eq!(
            limits["agc"][level]["status"].as_str(),
            Some(want),
            "{level}"
        );
        assert!(
            limits["agc"][level]["unequal"]
                .as_str()
                .is_some_and(|w| w.contains("agc_cc") && w.contains("D3690")),
            "{level}"
        );
        assert!(limits["agc"][level]["info_reason"].is_null(), "{level}");
    }
    assert!(limits["agc"]["simd128"]["waiver"].is_null());
}

#[test]
fn the_limits_file_lists_the_kernels_without_a_reference_as_information_at_every_level() {
    let limits = bench_file("limits.json");
    for kernel in INFO_KERNELS {
        for level in LEVELS {
            let status = &limits[kernel][level]["status"];
            assert_eq!(status.as_str(), Some("info"), "{kernel}/{level}: {status}");
            assert!(
                limits[kernel][level]["info_reason"]
                    .as_str()
                    .is_some_and(|w| w.contains("not accelerated") || w.contains("block scan")),
                "{kernel}/{level} has no info_reason"
            );
        }
    }
}

#[test]
fn the_limits_file_judges_mag_at_every_level() {
    let limits = bench_file("limits.json");
    for level in &LEVELS[..4] {
        if *level == "avx2-runtime" {
            continue;
        }
        assert_eq!(limits["mag"][*level]["status"].as_str(), Some("release"));
        assert_eq!(
            limits["mag_q15"][*level]["status"].as_str(),
            Some("release")
        );
    }
    for level in ["avx512", "neon"] {
        assert_eq!(limits["mag"][level]["status"].as_str(), Some("release"));
        assert_eq!(limits["mag_q15"][level]["status"].as_str(), Some("release"));
    }
    // VOLK's wasm32 build has only its `generic` protokernels (D2768): `mag` is judged
    // against KFR's `cabs` there (D2850), `mag_q15` against VOLK's generic build, the best
    // available opponent, marked `unequal` (D3690).
    assert_eq!(limits["mag"]["simd128"]["status"].as_str(), Some("release"));
    assert_eq!(
        limits["mag_q15"]["simd128"]["status"].as_str(),
        Some("release")
    );
    assert!(limits["mag_q15"]["simd128"]["unequal"].is_string());
}

#[test]
fn the_cortex_m4_report_counts_the_m20_kernels_of_the_scalar() {
    let result = bench_file("results/cortex-m4.json");
    for kernel in ["agc", "agc_cq15", "dc_block_real", "dc_block_real_q15"] {
        let entry = &result["kernels"][kernel];
        assert_eq!(
            entry["implementation"].as_str(),
            Some("scalar"),
            "cortex-m4/{kernel}: {entry}"
        );
        assert!(
            entry["instructions_per_sample"]
                .as_f64()
                .is_some_and(|v| v > 0.0),
            "cortex-m4/{kernel} has no count"
        );
    }
}
