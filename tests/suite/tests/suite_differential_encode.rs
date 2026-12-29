//! Host run of the suite cases alone (the full suite takes minutes in a debug build).
#![cfg(feature = "std")]
#![allow(clippy::unwrap_used)]

use sdrk_suite::{StdReporter, TestCase, Tier, all_cases, run_suite};
use sdrk_testkit::Arena;

const NAMES: [&str; 3] = [
    "differential_encode_c32",
    "extremes_differential_encode",
    "backend_vs_scalar_differential_encode",
];

#[test]
fn the_differential_encode_cases_pass_and_fit_the_arenas_of_both_tiers() {
    let cases: Vec<TestCase> = NAMES
        .iter()
        .map(|n| *all_cases().iter().find(|c| c.name == *n).unwrap())
        .collect();
    for kib in [80, 256] {
        let mut mem = vec![0u8; kib * 1024];
        let mut arena = Arena::new(&mut mem);
        let summary = run_suite(&cases, Tier::Full, &mut arena, &mut StdReporter::new());
        assert_eq!((summary.passed, summary.failed), (3, 0), "{kib} KiB");
    }
}
