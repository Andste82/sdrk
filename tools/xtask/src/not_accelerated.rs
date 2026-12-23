//! The kernels without a SIMD path at any level (R013, the maintainer's order of
//! 2026-12-13).
//!
//! A SIMD entry that runs the scalar code (comparison `sdrk scalar`, both ratios 1.00) fails
//! the gate R013 of `cargo xtask check cycles` (R032 of `docs/rules.md`: no switch to the
//! scalar), unless its kernel is listed in [`NOT_ACCELERATED`]: a kernel that deliberately has
//! no SIMD path at any level, because every sample needs the result of the one before
//! (a true recursion with a bit-exact contract), with its reason and its decision. A listed
//! kernel passes only if it runs the scalar at **every** SIMD level; a listed entry that has a
//! SIMD path at one level is a finding ("remove it from the list"), so the list cannot rot and
//! a switch at some levels only never passes.
//!
//! [`SIMD_OWED`] names the kernels that run the scalar at every level today although a SIMD
//! form is possible: they are not exempt (their entries fail R013 and carry a `cycle_waiver`
//! naming the open item), the list only lets the facade test tell them from an unknown switch.
//!
//! This file has no dependencies: the facade test `crates/sdrk-kernels/tests/facade.rs` includes
//! it (`#[path]`) and compares `sdrk_kernels::backend_table()` with both lists.

/// One kernel and sample type without a SIMD path at any level.
#[derive(Clone, Copy, Debug)]
pub struct NotAccelerated {
    /// The kernel as `sdrk_kernels::backend_for` names it.
    pub kernel: &'static str,
    /// The sample type as the docs name it: `f32`, `Q15`, `C32` or `CQ15`.
    pub sample_type: &'static str,
    /// The SIMD entries of the benchmark table (`tools/xtask/src/bench.rs`) that measure the facade's
    /// path of this kernel and type (none where only the `_scalar` entry exists).
    pub entries: &'static [&'static str],
    /// The scalar entries of the benchmark table (`<kernel>_scalar`) of this kernel and type:
    /// their code is the code that runs at every level, so the microcontroller proxy
    /// `scalar-a72` judges them like every level (R009), while it only reports every other
    /// scalar entry (R009).
    pub scalar_entries: &'static [&'static str],
    /// Why no SIMD form exists: what each sample needs from the one before.
    pub reason: &'static str,
    /// The decision that keeps the kernel off the SIMD backend.
    pub decision: &'static str,
}

/// A kernel and sample type that runs the scalar at every level but could have a SIMD form:
/// not exempt from R013, tracked by an open item.
#[derive(Clone, Copy, Debug)]
pub struct SimdOwed {
    /// The kernel as `sdrk_kernels::backend_for` names it.
    pub kernel: &'static str,
    /// The sample type as the docs name it.
    pub sample_type: &'static str,
    /// The SIMD entries of the benchmark table.
    pub entries: &'static [&'static str],
    /// The open item of `docs/open-items.md` that tracks the SIMD form.
    pub open_item: &'static str,
}

/// The kernels that deliberately have no SIMD path at any level (R013).
pub const NOT_ACCELERATED: &[NotAccelerated] = &[
    NotAccelerated {
        kernel: "deemphasis",
        sample_type: "Q15",
        entries: &["deemphasis_q15"],
        scalar_entries: &[],
        reason: "a first-order recursion on the previous output, bit-exact in Q15 with a rounding at every step: a block scan changes the roundings",
        decision: "K-deemphasis-2",
    },
    NotAccelerated {
        kernel: "dc_block",
        sample_type: "CQ15",
        entries: &["dc_block_cq15"],
        scalar_entries: &[],
        reason: "a first-order recursion on the previous output, bit-exact in Q15 with a rounding at every step: a block scan changes the roundings",
        decision: "K-dc_block-3",
    },
    NotAccelerated {
        kernel: "dc_block_real",
        sample_type: "Q15",
        entries: &["dc_block_real_q15"],
        scalar_entries: &[],
        reason: "a first-order recursion on the previous output, bit-exact in Q15 with a rounding at every step: a block scan changes the roundings",
        decision: "K-dc_block-3",
    },
    NotAccelerated {
        kernel: "agc",
        sample_type: "CQ15",
        entries: &["agc_cq15"],
        scalar_entries: &[],
        reason: "the gain of a sample depends on the level of the previous output, which is rounded and saturated with that gain, so the square root of the level is on the chain from sample to sample (unlike `agc` `C32`, whose `|x|` does not depend on the gain)",
        decision: "R013",
    },
    NotAccelerated {
        kernel: "squelch",
        sample_type: "C32",
        entries: &[],
        scalar_entries: &[],
        reason: "the average power is a first-order recursion and the gate decision of a sample depends on it; only `|x|^2` is off the chain",
        decision: "R013",
    },
    NotAccelerated {
        kernel: "squelch",
        sample_type: "CQ15",
        entries: &["squelch_cq15"],
        scalar_entries: &[],
        reason: "the average power is a first-order recursion and the gate decision of a sample depends on it; only `|x|^2` is off the chain",
        decision: "R013",
    },
    NotAccelerated {
        kernel: "stereo_pll",
        sample_type: "f32",
        entries: &[],
        scalar_entries: &["stereo_pll_scalar"],
        reason: "the phase of every sample depends on the detector output of the previous one",
        decision: "K-stereo_pll-1",
    },
    NotAccelerated {
        kernel: "stereo_pll",
        sample_type: "Q15",
        entries: &[],
        scalar_entries: &["stereo_pll_q15_scalar"],
        reason: "the phase of every sample depends on the detector output of the previous one",
        decision: "K-stereo_pll-1",
    },
    NotAccelerated {
        kernel: "preemph_limit",
        sample_type: "f32",
        entries: &["preemph_limit"],
        scalar_entries: &["preemph_limit_scalar"],
        reason: "the pre-emphasis is a one-pole recursion on its previous value, the envelope a recursion on the previous envelope, and the gain of a sample depends on the envelope this sample updates",
        decision: "K-preemph_limit-3",
    },
    NotAccelerated {
        kernel: "preemph_limit",
        sample_type: "Q15",
        entries: &["preemph_limit_q15"],
        scalar_entries: &["preemph_limit_q15_scalar"],
        reason: "the pre-emphasis is a one-pole recursion on its previous value, the envelope a recursion on the previous envelope, and the gain of a sample depends on the envelope this sample updates",
        decision: "K-preemph_limit-3",
    },
    NotAccelerated {
        kernel: "preemph_limit_stereo",
        sample_type: "C32",
        entries: &["preemph_limit_stereo"],
        scalar_entries: &["preemph_limit_stereo_scalar"],
        reason: "the recursions of `preemph_limit` per channel with one envelope for both channels",
        decision: "K-preemph_limit-9",
    },
    NotAccelerated {
        kernel: "noise_blank",
        sample_type: "C32",
        entries: &["noise_blank"],
        scalar_entries: &["noise_blank_scalar"],
        reason: "the impulse decision of a sample compares its power with the average power, and the average is updated by that decision (the structure of `squelch`); only `|x|^2` and the copies of the delay line are off the chain",
        decision: "R013",
    },
    NotAccelerated {
        kernel: "noise_blank",
        sample_type: "CQ15",
        entries: &["noise_blank_cq15"],
        scalar_entries: &["noise_blank_cq15_scalar"],
        reason: "the impulse decision of a sample compares its power with the average power, and the average is updated by that decision (the structure of `squelch`); only `|x|^2` and the copies of the delay line are off the chain",
        decision: "R013",
    },
    NotAccelerated {
        kernel: "auto_notch",
        sample_type: "f32",
        entries: &["auto_notch"],
        scalar_entries: &["auto_notch_scalar"],
        reason: "every weight update depends on the error of the previous sample; the prediction sums run in the ascending order of the contract, and the update of the weights is element-wise code that the compiler vectorizes in the scalar already",
        decision: "R013",
    },
    NotAccelerated {
        kernel: "symbol_sync",
        sample_type: "C32",
        entries: &["symbol_sync"],
        scalar_entries: &["symbol_sync_scalar"],
        reason: "the position of every strobe, and so the input it interpolates, depends on the timing error of the previous strobe",
        decision: "R013",
    },
    NotAccelerated {
        kernel: "symbol_sync",
        sample_type: "f32",
        entries: &["symbol_sync_real"],
        scalar_entries: &[],
        reason: "the position of every strobe, and so the input it interpolates, depends on the timing error of the previous strobe",
        decision: "R013",
    },
    NotAccelerated {
        kernel: "costas",
        sample_type: "C32",
        entries: &[
            "costas",
            "costas_qam16",
            "costas_qam64",
            "costas_qam256",
            "costas_qam1024",
        ],
        scalar_entries: &[
            "costas_scalar",
            "costas_qam16_scalar",
            "costas_qam64_scalar",
            "costas_qam256_scalar",
            "costas_qam1024_scalar",
        ],
        reason: "the phase of every symbol depends on the detector output of the previous symbol through the loop filter",
        decision: "K-costas-4",
    },
];

/// The kernels that run the scalar at every level although a SIMD form is possible (R033).
/// Empty: `stereo_encode`, `stereo_encode_rds` and `rds_shape` have their SIMD paths
/// (K-stereo_encode-5, K-rds_shape-6).
pub const SIMD_OWED: &[SimdOwed] = &[];

/// Whether the SIMD entry `entry` of the benchmark table belongs to a kernel of
/// [`NOT_ACCELERATED`].
#[must_use]
pub fn listed(entry: &str) -> bool {
    NOT_ACCELERATED.iter().any(|k| k.entries.contains(&entry))
}

/// Whether the scalar entry `entry` of the benchmark table belongs to a kernel of
/// [`NOT_ACCELERATED`] ([`NotAccelerated::scalar_entries`]): its code runs at every level, so it
/// stays judged on the microcontroller proxy `scalar-a72` (R009).
#[must_use]
pub fn runs_everywhere(entry: &str) -> bool {
    NOT_ACCELERATED
        .iter()
        .any(|k| k.scalar_entries.contains(&entry))
}
