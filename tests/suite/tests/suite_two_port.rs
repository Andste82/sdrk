//! Host run of the suite cases alone (the full suite takes minutes in a debug build).
#![cfg(feature = "std")]
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use sdrk_suite::{StdReporter, TestCase, Tier, all_cases, run_suite};
use sdrk_testkit::Arena;

const NAMES: [&str; 12] = [
    "add_c32",
    "add_cq15",
    "mul_c32",
    "mul_cq15",
    "mul_real_q15",
    "oscillate_c32",
    "oscillate_cq15",
    "interleave_c32",
    "interleave_cq15",
    "extremes_two_port",
    "block_nco_phase_lock",
    "block_make_complex_roundtrip",
];

#[test]
fn the_two_port_cases_pass_in_the_full_tier() {
    let cases: Vec<TestCase> = NAMES
        .iter()
        .map(|n| *all_cases().iter().find(|c| c.name == *n).unwrap())
        .collect();
    let mut mem = vec![0u8; 512 * 1024];
    let mut arena = Arena::new(&mut mem);
    let summary = run_suite(&cases, Tier::Full, &mut arena, &mut StdReporter::new());
    assert_eq!(summary.failed, 0);
    assert_eq!(summary.passed as usize, NAMES.len());
}

#[test]
fn the_quick_two_port_cases_fit_the_80_kib_arena_of_the_quick_tier() {
    let cases: Vec<TestCase> = NAMES
        .iter()
        .map(|n| *all_cases().iter().find(|c| c.name == *n).unwrap())
        .collect();
    let mut mem = vec![0u8; 80 * 1024];
    let mut arena = Arena::new(&mut mem);
    let summary = run_suite(&cases, Tier::Quick, &mut arena, &mut StdReporter::new());
    assert_eq!(summary.failed, 0);
    let quick = cases.iter().filter(|c| c.tier == Tier::Quick).count();
    assert_eq!(summary.passed as usize, quick);
}
