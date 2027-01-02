//! The suite of SDRk (internal, not published): our own test cases, the end-to-end chains,
//! the baseline loader and the runner that executes the cases on any target.
//!
//! Layer `suite`; `no_std` by default (the on-target runs), the `std` feature adds file I/O
//! and host helpers (the `StdReporter` today).
//!
//! The modules are:
//!
//! - `storage` (feature `std`): `VecStorage`, the `Vec`-backed block storage for host tests,
//! - `baseline` (feature `std`): digests of block outputs recorded before a refactoring, for its bit-identity tests,
//! - `dab` (feature `std`): the OFDM blocks configured for DAB transmission mode I and `FrameSource`, random frames through `ofdm_mod`, and `EnsembleSource`, frames with a fast information channel,
//! - `dab_fig` (feature `std`): the writer of bit fields by the tables of `sdrk_proto::bit_fields`,
//! - [`e2e`]: the streaming FM receive and transmit chains of the end-to-end tests,
//! - [`e2e_nfm`]: the end-to-end narrowband FM receive with squelch,
//! - [`e2e_ssb`]: the end-to-end SSB receive with squelch and AGC,
//! - [`e2e_stereo`]: the end-to-end FM stereo receive with channel separation, switching and mono checks,
//! - [`suite`]: the runner that executes registered cases on any target.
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

#[cfg(feature = "std")]
pub mod baseline;
#[cfg(feature = "std")]
pub mod dab;
#[cfg(feature = "std")]
pub mod dab_fig;
pub mod e2e;
pub mod e2e_am;
pub mod e2e_nfm;
pub mod e2e_real;
pub mod e2e_ssb;
pub mod e2e_stereo;
#[cfg(feature = "std")]
pub mod storage;
pub mod suite;

mod cases;

pub use cases::{
    CHAIN_FM_RECEIVER_AUDIO, CHAIN_FM_RECEIVER_DIGEST, CHAIN_FM_RECEIVER_SAMPLES, DIGEST_START,
    chain_fm_receiver_digest, digest_q15,
};
#[cfg(feature = "std")]
pub use storage::VecStorage;
#[cfg(feature = "std")]
pub use suite::StdReporter;
pub use suite::{Reporter, Summary, TestCase, Tier, WriteReporter, all_cases, run_suite};
