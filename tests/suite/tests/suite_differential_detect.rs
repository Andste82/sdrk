//! Host run of the suite cases alone (the full suite takes minutes in a debug build).
#![cfg(feature = "std")]
#![allow(clippy::unwrap_used)]

use sdrk_suite::{StdReporter, TestCase, Tier, all_cases, run_suite};
use sdrk_testkit::Arena;

const NAMES: [&str; 2] = ["differential_detect_c32", "extremes_differential_detect"];

#[test]
fn the_differential_detect_cases_pass_and_fit_the_80_kib_arena_of_the_quick_tier() {
    let cases: Vec<TestCase> = NAMES
        .iter()
        .map(|n| *all_cases().iter().find(|c| c.name == *n).unwrap())
        .collect();
    let mut mem = vec![0u8; 80 * 1024];
    let mut arena = Arena::new(&mut mem);
    let summary = run_suite(&cases, Tier::Full, &mut arena, &mut StdReporter::new());
    assert_eq!((summary.passed, summary.failed), (2, 0));
}
