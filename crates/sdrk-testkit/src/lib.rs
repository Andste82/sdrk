//! Testkit of SDRk: the tools to test code that uses SDRk, for users and driver authors:
//! signal generators, meters, the channel impairments and the conformance checks of the
//! device interface.
//!
//! Layer `testkit`; `no_std` by default, the `std` feature adds file I/O and host helpers
//! (the golden vectors, the impairments).
//!
//! The modules are:
//!
//! - `golden` (feature `std`): loader and comparison for the golden vectors,
//! - [`fm`]: the analytic FM baseband generator,
//! - [`ism`]: `Transmission` and `Scene`, short-range OOK and FSK bursts of the ISM bands with noise, clock error and interferers (M45.1),
//! - [`nfm`]: `ChannelScene`, deterministic scenes of NFM transmitters on a channel grid (M45),
//! - [`meters`]: tone fit, SINAD, frequency estimate and spectral mask,
//! - [`design_helpers`]: the windowed-sinc low-pass used by tests until M09,
//! - [`drift`]: `TwoClockSim`, the two-clock buffer simulation of the clock drift tests (M28),
//! - [`rds`]: the RDS reference signal of M41, re-synthesized after `tests/golden/sdrk_golden/cases/rds.py`,
//! - [`rng`]: deterministic PCG32 random numbers,
//! - [`ber`]: `BerMeter`, the PRBS bit error rate meter (M38),
//! - `r#gen` (`gen` is a reserved word in edition 2024): signal generators that depend only on the absolute sample index (including the BPSK/QPSK test signal `PskTest` of M38),
//! - [`metrics`]: SNR, error and bit-exact comparison,
//! - [`invariance`]: the block-size-invariance harness,
//! - [`arena`]: a bump allocator over a caller buffer (no heap),
//! - [`encode`]: the independent raw-format encoder and decoder (oracle),
//! - [`conformance`]: `check_rx` and `check_tx`, the conformance checks for stream implementations,
//! - `impair` (feature `std`): the impairments `Awgn`, `FrequencyOffset`, `ClockDrift` and `ChannelChain` (M38) and `Multipath` (M43),
//! - [`failure`]: `Failure`, the error of a failed check.
//!
//! ```
//! use sdrk_testkit::rng::Pcg32;
//! let mut rng = Pcg32::new(42, 54);
//! assert_eq!(rng.next_u32(), 0xa15c_02b7);
//! ```
#![no_std]
#![forbid(unsafe_code)]
// `Failure` carries a 160-byte detail string by specification, so every
// `Result<_, Failure>` is large.
#![allow(clippy::result_large_err)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing
)]

#[cfg(feature = "std")]
extern crate std;

pub mod arena;
pub mod ber;
pub mod conformance;
pub mod design_helpers;
pub mod drift;
pub mod encode;
pub mod failure;
pub mod fm;
pub mod r#gen;
#[cfg(feature = "std")]
pub mod golden;
#[cfg(feature = "std")]
pub mod impair;
pub mod invariance;
pub mod ism;
pub mod meters;
pub mod metrics;
pub mod nfm;
pub mod rds;
pub mod rng;

pub use arena::{Arena, Carver};
pub use drift::TwoClockSim;
pub use failure::Failure;
pub use invariance::{ChunkPlan, InvarianceReport, check_block_invariance, check_block_tolerance};
pub use metrics::{Comparison, bit_exact, compare_complex, compare_real};
pub use rng::Pcg32;
