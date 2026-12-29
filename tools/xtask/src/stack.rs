//! `cargo xtask check stack`: the stack frames of the optimised builds (R061).
//!
//! Every build of [`TARGETS`] is optimised in the `release` profile (opt-level 3, one codegen
//! unit), and the frame of every function of SDRk in it ([`ours`]) is read from its prologue in
//! the disassembly of `llvm-objdump`:
//!
//! - x86-64: the pushes and the `sub $N, %rsp` of the prologue, the probe loop over `%r11` and
//!   the call of `__rust_probestack` with the size in `%rax`;
//! - AArch64: `sub sp, sp, #N` (with `lsl #12`), the probe loop over `x9` and the pre-index
//!   stores (`stp x29, x30, [sp, #-N]!`);
//! - wasm32: `global.get __stack_pointer; i32.const N; i32.sub`.
//!
//! Two kinds of build ([`Build`]), both linked with thin LTO as a user's release build:
//!
//! - the driver of the embedded targets (`targets/common` with every case of the suite, a
//!   `no_std` static library generated under the target directory, [`DRIVER_LIB`]): the SIMD
//!   level fixed at compile time, as the embedded targets, WASM and the fixed levels of the
//!   measurement build it;
//! - the stack guard of R061 ([`PROGRAM`]), every kernel case and every block kind with `std`,
//!   whose backend picks the level at run time on x86-64.
//!
//! The check fails on every function whose frame is above [`LIMIT`] bytes, naming the target,
//! the function and its frame.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, bail};

use crate::scan::Finding;

/// The bound of R061 in bytes.
pub const LIMIT: u64 = 4096;

/// The manifest of the driver library: `targets/common` with every case of the suite (feature
/// `full`), a static library without `std`, in the `release` profile of the root manifest
/// (`panic = "abort"` added, as on the embedded targets). `{root}` is the repository.
pub const DRIVER_MANIFEST: &str = r#"[package]
name = "sdrk-stack-driver"
version = "0.0.0"
edition = "2024"
publish = false

[lib]
crate-type = ["staticlib"]
path = "lib.rs"

[workspace]

[dependencies]
sdrk-target-common = { path = "{root}/targets/common", features = ["full"] }
sdrk-suite = { path = "{root}/tests/suite" }

[profile.release]
overflow-checks = false
lto = "thin"
codegen-units = 1
panic = "abort"
"#;

/// The source of the driver library: one exported function runs every case of the suite
/// through the driver of the embedded targets, so that the code of every kernel is kept.
pub const DRIVER_LIB: &str = r#"#![no_std]

struct Sink;

impl core::fmt::Write for Sink {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        core::hint::black_box(s);
        Ok(())
    }
}

/// # Safety
///
/// `memory` points to `len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sdrk_stack_run(memory: *mut u8, len: usize) -> bool {
    let memory = unsafe { core::slice::from_raw_parts_mut(memory, len) };
    sdrk_target_common::run(Sink, memory, sdrk_suite::all_cases())
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
"#;

/// The program of the run-time level (package, test): the stack guard of R061, which runs every
/// kernel case of the suite and every block kind, so it holds the code of every kernel and block
/// as a user's release build with `std` links it.
pub const PROGRAM: (&str, &str) = ("sdrk-system-tests", "small_stack");

/// Whether the check reads the frame of `function`: the functions of the crates of SDRk and the
/// functions of other crates instantiated with theirs, but not the guard's own test code.
#[must_use]
pub fn ours(function: &str) -> bool {
    function.contains("sdrk") && !function.contains("small_stack::")
}

/// The functions above [`LIMIT`] that the first run of this check found, with the largest frame
/// each keeps at any target: open violations of R061, named for the maintainer's decision.
pub const KNOWN: &[(&str, u64)] = &[
    (
        "sdrk_suite::cases::halfband_backend::backend_vs_scalar_real_to_complex",
        9072,
    ),
    (
        "sdrk_suite::cases::halfband::block_halfband_decimate_alias",
        9008,
    ),
    ("sdrk_suite::cases::squelch::extremes_squelch", 8944),
    (
        "sdrk_suite::cases::halfband_backend::backend_vs_scalar_halfband",
        8440,
    ),
    (
        "sdrk_testkit::invariance::run_pass::<f32, num_complex::Complex<f32>, core::result::Result<sdrk_core::kernels::halfband::RealToComplexState<num_complex::Complex<f32>, &[f32], [num_complex::Complex<f32>; 62]>, sdrk_core::error::Error>, sdrk_suite::cases::halfband_backend::backend_vs_scalar_real_to_complex::{closure#6}>",
        8160,
    ),
    (
        "sdrk_testkit::invariance::run_pass::<num_complex::Complex<f32>, num_complex::Complex<f32>, core::result::Result<sdrk_core::kernels::halfband::HalfbandState<num_complex::Complex<f32>, &[f32], [num_complex::Complex<f32>; 46]>, sdrk_core::error::Error>, sdrk_suite::cases::halfband_backend::backend_vs_scalar_halfband::{closure#11}>",
        8152,
    ),
    (
        "<sdrk_pipeline::node::StreamNode<sdrk_blocks::blocks::real_to_iq::RealToIqBlock<num_complex::Complex<f32>, sdrk_pipeline::storage::VecStorage>> as sdrk_pipeline::node::Node>::process",
        8104,
    ),
    (
        "<sdrk_blocks::blocks::real_to_iq::RealToIqBlock<num_complex::Complex<f32>, sdrk_blocks::storage::ArenaStorage> as sdrk_blocks::block::Block>::process",
        8096,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimate<num_complex::Complex<f32>>>::halfband_decimate<[f32; 23], [num_complex::Complex<f32>; 22]>::{closure#3}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        8040,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimate<num_complex::Complex<f32>>>::halfband_decimate<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>::{closure#3}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        8040,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<num_complex::Complex<f32>>>::real_to_complex<[f32; 23], [num_complex::Complex<f32>; 22]>::{closure#1}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        8040,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<num_complex::Complex<f32>>>::real_to_complex<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>::{closure#1}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        8040,
    ),
    (
        "<sdrk_blocks::blocks::halfband_decimate::HalfbandDecimateBlock<num_complex::Complex<f32>, sdrk_blocks::storage::ArenaStorage> as sdrk_blocks::block::Block>::process",
        8024,
    ),
    (
        "<sdrk_pipeline::node::StreamNode<sdrk_blocks::blocks::halfband_decimate::HalfbandDecimateBlock<num_complex::Complex<f32>, sdrk_pipeline::storage::VecStorage>> as sdrk_pipeline::node::Node>::process",
        8024,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<num_complex::Complex<f32>>>::real_to_complex<[f32; 23], [num_complex::Complex<f32>; 22]>::{closure#2}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        8008,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<num_complex::Complex<f32>>>::real_to_complex<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>::{closure#2}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        8008,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimate<num_complex::Complex<f32>>>::halfband_decimate<[f32; 23], [num_complex::Complex<f32>; 22]>::{closure#2}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7976,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimate<num_complex::Complex<f32>>>::halfband_decimate<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>::{closure#2}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7976,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<num_complex::Complex<f32>>>::real_to_complex<[f32; 23], [num_complex::Complex<f32>; 22]>::{closure#3}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7976,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<num_complex::Complex<f32>>>::real_to_complex<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>::{closure#3}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7976,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<f32>>::halfband_decimate_real<[f32; 23], [f32; 22]>::{closure#3}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7944,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<f32>>::halfband_decimate_real<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[f32]>>::{closure#3}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7944,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimate<num_complex::Complex<f32>>>::halfband_decimate<[f32; 23], [num_complex::Complex<f32>; 22]>::{closure#1}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7944,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimate<num_complex::Complex<f32>>>::halfband_decimate<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>::{closure#1}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7944,
    ),
    (
        "<sdrk_pipeline::node::StreamNode<sdrk_blocks::blocks::halfband_decimate::HalfbandDecimateRealBlock<f32, sdrk_pipeline::storage::VecStorage>> as sdrk_pipeline::node::Node>::process",
        7944,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<f32>>::halfband_decimate_real<[f32; 23], [f32; 22]>::{closure#2}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7896,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<f32>>::halfband_decimate_real<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[f32]>>::{closure#2}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7896,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<f32>>::halfband_decimate_real<[f32; 23], [f32; 22]>::{closure#1}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7864,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<f32>>::halfband_decimate_real<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[f32]>>::{closure#1}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        7864,
    ),
    ("sdrk_suite::cases::dot_complex_equalize::eq_agree", 6544),
    ("sdrk_suite::cases::receive::extremes_rx_kernels", 6496),
    ("sdrk_suite::cases::backend::backend_vs_scalar_fir", 5880),
    (
        "sdrk_suite::cases::noise_reduction::extremes_noise_reduction",
        5856,
    ),
    (
        "sdrk_suite::cases::dot_complex_equalize::equalize_c32",
        5248,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::xcorr::XcorrFft<num_complex::Complex<f32>>>::xcorr_fft<&mut [num_complex::Complex<f32>], &mut [num_complex::Complex<f32>], &mut [num_complex::Complex<f32>], &mut [num_complex::Complex<f32>]>::{closure#3}, core::result::Result<sdrk_core::timing::Progress, sdrk_core::error::Error>>",
        4920,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::xcorr::XcorrFft<num_complex::Complex<f32>>>::xcorr_fft<alloc::boxed::Box<[num_complex::Complex<f32>]>, alloc::boxed::Box<[num_complex::Complex<f32>]>, alloc::boxed::Box<[num_complex::Complex<f32>]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>::{closure#3}, core::result::Result<sdrk_core::timing::Progress, sdrk_core::error::Error>>",
        4920,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::ResampleReal<f32>>::resample_real<&mut [f32], &mut [f32], &mut [f32]>::{closure#1}, core::result::Result<(usize, usize), sdrk_core::error::Error>>",
        4888,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::ResampleReal<f32>>::resample_real<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[f32]>, [f32; 0]>::{closure#1}, core::result::Result<(usize, usize), sdrk_core::error::Error>>",
        4888,
    ),
    (
        "<fearless_simd::generated::sse2::Sse2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::ResampleReal<f32>>::resample_real<&mut [f32], &mut [f32], &mut [f32]>::{closure#0}, core::result::Result<(usize, usize), sdrk_core::error::Error>>",
        4856,
    ),
    (
        "<fearless_simd::generated::sse2::Sse2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::ResampleReal<f32>>::resample_real<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[f32]>, [f32; 0]>::{closure#0}, core::result::Result<(usize, usize), sdrk_core::error::Error>>",
        4856,
    ),
    (
        "<sdrk_blocks::blocks::bit_interleave::Interleaver<sdrk_pipeline::storage::VecStorage>>::new",
        4776,
    ),
    (
        "<fearless_simd::generated::sse2::Sse2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::Resample<num_complex::Complex<f32>>>::resample<[f32; 3], [num_complex::Complex<f32>; 1], [f32; 0]>::{closure#0}, core::result::Result<(usize, usize), sdrk_core::error::Error>>",
        4760,
    ),
    (
        "<fearless_simd::generated::sse2::Sse2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::Resample<num_complex::Complex<f32>>>::resample<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>, [f32; 0]>::{closure#0}, core::result::Result<(usize, usize), sdrk_core::error::Error>>",
        4760,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::Resample<num_complex::Complex<f32>>>::resample<[f32; 3], [num_complex::Complex<f32>; 1], [f32; 0]>::{closure#1}, core::result::Result<(usize, usize), sdrk_core::error::Error>>",
        4744,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::Resample<num_complex::Complex<f32>>>::resample<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>, [f32; 0]>::{closure#1}, core::result::Result<(usize, usize), sdrk_core::error::Error>>",
        4744,
    ),
    (
        "<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::FirDecimate<num_complex::Complex<f32>>>::fir_decimate::<&mut [f32], &mut [num_complex::Complex<f32>]>",
        4680,
    ),
    (
        "<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::FirDecimate<num_complex::Complex<f32>>>::fir_decimate::<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>",
        4680,
    ),
    (
        "<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::FirDecimate<num_complex::Complex<f32>>>::fir_decimate::<&[f32], [num_complex::Complex<f32>; 20]>",
        4664,
    ),
    (
        "<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::FirDecimate<num_complex::Complex<f32>>>::fir_decimate::<&[f32], [num_complex::Complex<f32>; 62]>",
        4664,
    ),
    ("sdrk_suite::cases::backend::backend_vs_scalar_mag_sq", 4632),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::FirDecimate<num_complex::Complex<f32>>>::fir_decimate<[f32; 3], [num_complex::Complex<f32>; 2]>::{closure#1}, ()>",
        4616,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::FirDecimate<num_complex::Complex<f32>>>::fir_decimate<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>::{closure#1}, ()>",
        4616,
    ),
    (
        "<sdrk_core::reference::Reference as sdrk_core::kernels::conv::Viterbi>::viterbi_zero_tail",
        4528,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::channelize::Channelize<num_complex::Complex<f32>>>::channelize<&mut [f32], &mut [num_complex::Complex<f32>], &mut [num_complex::Complex<f32>]>::{closure#3}, core::result::Result<sdrk_core::timing::Progress, sdrk_core::error::Error>>",
        4488,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::channelize::Channelize<num_complex::Complex<f32>>>::channelize<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>::{closure#3}, core::result::Result<sdrk_core::timing::Progress, sdrk_core::error::Error>>",
        4488,
    ),
    (
        "<sdrk_kernels_simd::Simd as sdrk_core::kernels::filter::Fir<num_complex::Complex<f32>>>::fir::<[f32; 31], [num_complex::Complex<f32>; 30]>",
        4488,
    ),
    (
        "sdrk_core::kernels::equalize::equalize_linear::<sdrk_core::kernels::equalize::PskDecide>",
        4456,
    ),
    (
        "sdrk_core::kernels::equalize::equalize_linear::<sdrk_core::kernels::equalize::Qam64Table>",
        4456,
    ),
    (
        "sdrk_core::kernels::equalize::equalize_linear::<sdrk_core::kernels::equalize::Qam16Decide>",
        4440,
    ),
    (
        "sdrk_core::kernels::equalize::equalize_linear::<sdrk_core::kernels::equalize::QamGrid<4>>",
        4440,
    ),
    (
        "sdrk_core::kernels::equalize::equalize_linear::<sdrk_core::kernels::equalize::QamGrid<5>>",
        4440,
    ),
    (
        "sdrk_testkit::invariance::run_pass::<sdrk_core::types::Q15, sdrk_core::types::CQ15, core::result::Result<sdrk_core::kernels::halfband::RealToComplexState<sdrk_core::types::CQ15, &[sdrk_core::types::Q15], [sdrk_core::types::CQ15; 62]>, sdrk_core::error::Error>, sdrk_suite::cases::halfband_backend::backend_vs_scalar_real_to_complex::{closure#8}>",
        4296,
    ),
    (
        "<sdrk_kernels::Sdrk as sdrk_core::kernels::halfband::RealToComplex<num_complex::Complex<f32>>>::real_to_complex::<[f32; 31], &mut [num_complex::Complex<f32>]>",
        4280,
    ),
    (
        "<sdrk_blocks::blocks::real_to_iq::RealToIqBlock<sdrk_core::types::CQ15, sdrk_blocks::storage::ArenaStorage> as sdrk_blocks::block::Block>::process",
        4264,
    ),
    (
        "sdrk_testkit::invariance::run_pass::<sdrk_core::types::Q15, sdrk_core::types::Q15, core::result::Result<sdrk_core::kernels::halfband::HalfbandRealState<sdrk_core::types::Q15, &[sdrk_core::types::Q15], [sdrk_core::types::Q15; 46]>, sdrk_core::error::Error>, sdrk_suite::cases::halfband_backend::backend_vs_scalar_halfband::{closure#13}>",
        4264,
    ),
    (
        "sdrk_suite::cases::dot_complex_equalize::extremes_dot_complex_equalize",
        4224,
    ),
    (
        "sdrk_testkit::invariance::run_pass::<num_complex::Complex<f32>, num_complex::Complex<f32>, core::result::Result<sdrk_core::kernels::filter::FirState<num_complex::Complex<f32>, &[f32], [num_complex::Complex<f32>; 30]>, sdrk_core::error::Error>, sdrk_suite::cases::backend::backend_vs_scalar_fir::{closure#4}>",
        4216,
    ),
    (
        "<sdrk_pipeline::node::StreamNode<sdrk_blocks::blocks::real_to_iq::RealToIqBlock<sdrk_core::types::CQ15, sdrk_pipeline::storage::VecStorage>> as sdrk_pipeline::node::Node>::process",
        4200,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<sdrk_core::types::CQ15>>::real_to_complex<[sdrk_core::types::Q15; 23], [sdrk_core::types::CQ15; 22]>::{closure#2}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        4184,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<sdrk_core::types::CQ15>>::real_to_complex<alloc::boxed::Box<[sdrk_core::types::Q15]>, alloc::boxed::Box<[sdrk_core::types::CQ15]>>::{closure#2}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        4184,
    ),
    (
        "<sdrk_blocks::blocks::halfband_decimate::HalfbandDecimateBlock<sdrk_core::types::CQ15, sdrk_blocks::storage::ArenaStorage> as sdrk_blocks::block::Block>::process",
        4168,
    ),
    (
        "core::slice::sort::stable::driftsort_main::<(alloc::string::String, serde_json::value::Value), <[(alloc::string::String, serde_json::value::Value)]>::sort_by<<alloc::collections::btree::map::BTreeMap<alloc::string::String, serde_json::value::Value> as core::iter::traits::collect::FromIterator<(alloc::string::String, serde_json::value::Value)>>::from_iter<core::iter::adapters::map::Map<alloc::collections::btree::map::Iter<alloc::string::String, serde_json::value::Value>, <sdrk_pipeline::analysis::Stage2>::params_map::{closure#0}>>::{closure#0}>::{closure#0}, alloc::vec::Vec<(alloc::string::String, serde_json::value::Value)>>",
        4168,
    ),
    (
        "core::slice::sort::stable::driftsort_main::<(alloc::string::String, usize), <[(alloc::string::String, usize)]>::sort_by<<alloc::collections::btree::map::BTreeMap<alloc::string::String, usize> as core::iter::traits::collect::FromIterator<(alloc::string::String, usize)>>::from_iter<core::iter::adapters::map::Map<core::iter::adapters::enumerate::Enumerate<core::slice::iter::Iter<sdrk_pipeline::analysis::PlanInput>>, sdrk_pipeline::build::assemble::{closure#2}>>::{closure#0}>::{closure#0}, alloc::vec::Vec<(alloc::string::String, usize)>>",
        4168,
    ),
    (
        "core::slice::sort::stable::driftsort_main::<(alloc::string::String, usize), <[(alloc::string::String, usize)]>::sort_by<<alloc::collections::btree::map::BTreeMap<alloc::string::String, usize> as core::iter::traits::collect::FromIterator<(alloc::string::String, usize)>>::from_iter<core::iter::adapters::map::Map<core::iter::adapters::filter::Filter<core::iter::adapters::enumerate::Enumerate<core::slice::iter::Iter<sdrk_pipeline::analysis::PlanNode>>, sdrk_pipeline::build::assemble::{closure#3}>, sdrk_pipeline::build::assemble::{closure#4}>>::{closure#0}>::{closure#0}, alloc::vec::Vec<(alloc::string::String, usize)>>",
        4168,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::filter::Fir<num_complex::Complex<f32>>>::fir<[f32; 17], [num_complex::Complex<f32>; 16]>::{closure#1}, ()>",
        4152,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::filter::Fir<num_complex::Complex<f32>>>::fir<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>::{closure#1}, ()>",
        4152,
    ),
    (
        "<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimate<sdrk_core::types::CQ15>>::halfband_decimate::<&[sdrk_core::types::Q15], &mut [sdrk_core::types::CQ15]>",
        4152,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<sdrk_core::types::CQ15>>::real_to_complex<[sdrk_core::types::Q15; 23], [sdrk_core::types::CQ15; 22]>::{closure#3}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        4136,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<sdrk_core::types::CQ15>>::real_to_complex<alloc::boxed::Box<[sdrk_core::types::Q15]>, alloc::boxed::Box<[sdrk_core::types::CQ15]>>::{closure#3}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        4136,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<sdrk_core::types::CQ15>>::real_to_complex<[sdrk_core::types::Q15; 23], [sdrk_core::types::CQ15; 22]>::{closure#1}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        4136,
    ),
    (
        "<fearless_simd::generated::sse4_2::Sse4_2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_sse4_2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::RealToComplex<sdrk_core::types::CQ15>>::real_to_complex<alloc::boxed::Box<[sdrk_core::types::Q15]>, alloc::boxed::Box<[sdrk_core::types::CQ15]>>::{closure#1}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        4136,
    ),
    (
        "<sdrk_kernels_simd::Simd as sdrk_core::kernels::filter::Fir<num_complex::Complex<f32>>>::fir::<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[num_complex::Complex<f32>]>>",
        4136,
    ),
    (
        "<sdrk_pipeline::node::StreamNode<sdrk_blocks::blocks::halfband_decimate::HalfbandDecimateBlock<sdrk_core::types::CQ15, sdrk_pipeline::storage::VecStorage>> as sdrk_pipeline::node::Node>::process",
        4136,
    ),
    (
        "<sdrk_pipeline::node::StreamNode<sdrk_blocks::blocks::halfband_decimate::HalfbandDecimateRealBlock<sdrk_core::types::Q15, sdrk_pipeline::storage::VecStorage>> as sdrk_pipeline::node::Node>::process",
        4136,
    ),
    (
        "core::slice::sort::stable::driftsort_main::<(&str, usize), <[(&str, usize)]>::sort_by<<alloc::collections::btree::map::BTreeMap<&str, usize> as core::iter::traits::collect::FromIterator<(&str, usize)>>::from_iter<core::iter::adapters::map::Map<alloc::collections::btree::map::Iter<&str, alloc::vec::Vec<&str>>, <sdrk_pipeline::analysis::Stage2>::topological_order::{closure#1}>>::{closure#0}>::{closure#0}, alloc::vec::Vec<(&str, usize)>>",
        4136,
    ),
    (
        "<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<sdrk_core::types::Q15>>::halfband_decimate_real::<&[sdrk_core::types::Q15], &mut [sdrk_core::types::Q15]>",
        4120,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::ResampleReal<f32>>::resample_real<&mut [f32], &mut [f32], &mut [f32]>::{closure#2}, core::result::Result<(usize, usize), sdrk_core::error::Error>>",
        4112,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::decim::ResampleReal<f32>>::resample_real<alloc::boxed::Box<[f32]>, alloc::boxed::Box<[f32]>, [f32; 0]>::{closure#2}, core::result::Result<(usize, usize), sdrk_core::error::Error>>",
        4112,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<sdrk_core::types::Q15>>::halfband_decimate_real<[sdrk_core::types::Q15; 23], [sdrk_core::types::Q15; 22]>::{closure#2}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        4104,
    ),
    (
        "<fearless_simd::generated::avx2::Avx2 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx2::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<sdrk_core::types::Q15>>::halfband_decimate_real<alloc::boxed::Box<[sdrk_core::types::Q15]>, alloc::boxed::Box<[sdrk_core::types::Q15]>>::{closure#2}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        4104,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<sdrk_core::types::Q15>>::halfband_decimate_real<[sdrk_core::types::Q15; 23], [sdrk_core::types::Q15; 22]>::{closure#3}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        4104,
    ),
    (
        "<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<<sdrk_kernels_simd::Simd as sdrk_core::kernels::halfband::HalfbandDecimateReal<sdrk_core::types::Q15>>::halfband_decimate_real<alloc::boxed::Box<[sdrk_core::types::Q15]>, alloc::boxed::Box<[sdrk_core::types::Q15]>>::{closure#3}, core::result::Result<core::option::Option<sdrk_core::timing::Progress>, sdrk_core::error::Error>>",
        4104,
    ),
];

/// An instruction set as the disassembly prints it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    /// x86-64, the AT&T syntax of `llvm-objdump`.
    X86,
    /// AArch64.
    Aarch64,
    /// wasm32.
    Wasm,
}

/// What a target builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Build {
    /// The driver library of the embedded targets ([`DRIVER_LIB`]), the level fixed at compile
    /// time.
    Driver,
    /// The program of [`PROGRAM`], linked, the level picked at run time.
    Program,
}

/// A build the check reads.
#[derive(Debug, Clone, Copy)]
pub struct Target {
    /// The name in the findings and of `--target`.
    pub name: &'static str,
    /// The target triple.
    pub triple: &'static str,
    /// The `RUSTFLAGS` of the build: the level the measurement builds.
    pub rustflags: &'static str,
    /// The instruction set of the disassembly.
    pub isa: Isa,
    /// What is built.
    pub build: Build,
}

/// The targets of the check: AVX2 and AVX-512 on x86-64 fixed at compile time and picked at run
/// time (from the baseline, as the level `avx2-runtime` of the measurement), NEON on AArch64,
/// SIMD128 on wasm32.
pub const TARGETS: &[Target] = &[
    Target {
        name: "x86-64-v3",
        triple: "x86_64-unknown-linux-gnu",
        rustflags: "-C target-cpu=x86-64-v3",
        isa: Isa::X86,
        build: Build::Driver,
    },
    Target {
        name: "x86-64-v4",
        triple: "x86_64-unknown-linux-gnu",
        rustflags: "-C target-cpu=x86-64-v4",
        isa: Isa::X86,
        build: Build::Driver,
    },
    Target {
        name: "x86-64-runtime",
        triple: "x86_64-unknown-linux-gnu",
        rustflags: "",
        isa: Isa::X86,
        build: Build::Program,
    },
    Target {
        name: "aarch64",
        triple: "aarch64-unknown-linux-gnu",
        rustflags: "",
        isa: Isa::Aarch64,
        build: Build::Driver,
    },
    Target {
        name: "wasm32",
        triple: "wasm32-wasip1",
        rustflags: "-C target-feature=+simd128",
        isa: Isa::Wasm,
        build: Build::Driver,
    },
];

/// The frame of one function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// The demangled name, without the hash.
    pub function: String,
    /// The bytes the prologue reserves.
    pub bytes: u64,
}

/// How many instructions of a function count as its prologue.
const PROLOGUE: usize = 40;

/// Reads the frames of every function from the output of `llvm-objdump -d --no-show-raw-insn`.
/// Functions without a frame are left out.
pub fn frames<R: BufRead>(disassembly: R, isa: Isa) -> anyhow::Result<Vec<Frame>> {
    let mut out = Vec::new();
    let mut current: Option<(String, Prologue)> = None;
    for line in disassembly.lines() {
        let line = line.context("cannot read the disassembly")?;
        if let Some(symbol) = function_header(&line) {
            if let Some((name, prologue)) = current.take() {
                push_frame(&mut out, &name, &prologue);
            }
            current = Some((symbol.to_string(), Prologue::new(isa)));
        } else if let (Some((_, prologue)), Some(text)) = (current.as_mut(), instruction(&line)) {
            prologue.step(&text);
        }
    }
    if let Some((name, prologue)) = current {
        push_frame(&mut out, &name, &prologue);
    }
    Ok(out)
}

fn push_frame(out: &mut Vec<Frame>, symbol: &str, prologue: &Prologue) {
    if prologue.bytes > 0 {
        out.push(Frame {
            function: format!("{:#}", rustc_demangle::demangle(symbol)),
            bytes: prologue.bytes,
        });
    }
}

/// `0000000000000000 <symbol>:`
fn function_header(line: &str) -> Option<&str> {
    let (address, rest) = line.split_once(' ')?;
    if address.is_empty() || !address.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    rest.strip_prefix('<')?.strip_suffix(">:")
}

/// `     1b5:      \tlocal.get\t1`: the instruction with its whitespace folded to single spaces
/// and without a trailing comment.
fn instruction(line: &str) -> Option<String> {
    let (address, text) = line.trim_start().split_once(':')?;
    if address.is_empty() || !address.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    // The comments of x86-64 and wasm32 start with `# `, those of AArch64 with `//`; the
    // immediates of AArch64 (`#0x690`) keep their `#`.
    let text = text.split("# ").next().unwrap_or_default();
    let text = text.split("//").next().unwrap_or_default();
    let folded = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!folded.is_empty()).then_some(folded)
}

/// The state of the prologue of one function.
struct Prologue {
    isa: Isa,
    seen: usize,
    bytes: u64,
    /// The size of `mov $N, %eax` before a call of `__rust_probestack` (x86-64).
    rax: Option<u64>,
    /// A probe loop was set up: its first page step is part of the size already counted.
    probe_loop: bool,
    /// The last instructions of wasm32 (`global.get`, `i32.const N`).
    wasm: (bool, Option<u64>),
}

impl Prologue {
    fn new(isa: Isa) -> Self {
        Self {
            isa,
            seen: 0,
            bytes: 0,
            rax: None,
            probe_loop: false,
            wasm: (false, None),
        }
    }

    fn step(&mut self, text: &str) {
        if self.seen >= PROLOGUE {
            return;
        }
        self.seen += 1;
        match self.isa {
            Isa::X86 => self.x86(text),
            Isa::Aarch64 => self.aarch64(text),
            Isa::Wasm => self.wasm(text),
        }
    }

    fn x86(&mut self, text: &str) {
        let Some((op, args)) = text.split_once(' ') else {
            return;
        };
        let args: Vec<&str> = args.split(',').map(str::trim).collect();
        match (op, args.as_slice()) {
            ("subq" | "sub", ["%rax", "%rsp"]) => {
                if let Some(n) = self.rax.take() {
                    self.bytes += n;
                }
            }
            ("subq" | "sub", [imm, "%rsp"]) => {
                if let Some(n) = imm.strip_prefix('$').and_then(parse_int) {
                    if self.probe_loop && n == 0x1000 {
                        self.probe_loop = false;
                    } else {
                        self.bytes += n;
                    }
                }
            }
            ("subq" | "sub", [imm, "%r11"]) => {
                if let Some(n) = imm.strip_prefix('$').and_then(parse_int) {
                    self.bytes += n;
                    self.probe_loop = true;
                }
            }
            ("pushq" | "push", [reg]) if reg.starts_with('%') => self.bytes += 8,
            ("movl" | "movq" | "mov", [imm, "%eax" | "%rax"]) => {
                self.rax = imm.strip_prefix('$').and_then(parse_int);
            }
            _ => {}
        }
    }

    fn aarch64(&mut self, text: &str) {
        let Some((op, args)) = text.split_once(' ') else {
            return;
        };
        let args: Vec<&str> = args.split(',').map(str::trim).collect();
        match (op, args.as_slice()) {
            ("sub", ["sp", "sp", imm, rest @ ..]) => {
                if let Some(n) = aarch64_imm(imm, rest) {
                    if self.probe_loop && n == 0x1000 {
                        self.probe_loop = false;
                    } else {
                        self.bytes += n;
                    }
                }
            }
            ("sub", ["x9", "sp", imm, rest @ ..]) => {
                if let Some(n) = aarch64_imm(imm, rest) {
                    self.bytes += n;
                    self.probe_loop = true;
                }
            }
            ("stp" | "str", _) if text.ends_with("]!") => {
                if let Some(n) = pre_index(text) {
                    self.bytes += n;
                }
            }
            _ => {}
        }
    }

    fn wasm(&mut self, text: &str) {
        let mut words = text.split(' ');
        let op = words.next().unwrap_or_default();
        match op {
            "global.get" => self.wasm = (true, None),
            "i32.const" if self.wasm.0 => {
                let value = words.next().and_then(|w| w.parse::<u64>().ok());
                self.wasm = (true, value);
            }
            "i32.sub" => {
                if let (true, Some(n)) = self.wasm {
                    self.bytes += n;
                    // Only the first frame of the function: later ones are not the prologue.
                    self.seen = PROLOGUE;
                }
                self.wasm = (false, None);
            }
            _ => self.wasm = (false, None),
        }
    }
}

/// `#0x690` or `#0x1` with `lsl #12`.
fn aarch64_imm(imm: &str, rest: &[&str]) -> Option<u64> {
    let n = parse_int(imm.strip_prefix('#')?)?;
    match rest {
        [] => Some(n),
        [shift] => {
            let bits = parse_int(shift.strip_prefix("lsl #")?)?;
            Some(n << bits)
        }
        _ => None,
    }
}

/// The negative offset of a pre-index store: `stp x29, x30, [sp, #-0x60]!`.
fn pre_index(text: &str) -> Option<u64> {
    let inner = text.split_once("[sp, #-")?.1.strip_suffix("]!")?;
    parse_int(inner)
}

fn parse_int(text: &str) -> Option<u64> {
    let text = text.trim();
    match text.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

/// The `llvm-objdump` to run: `SDRK_LLVM_OBJDUMP`, else `llvm-objdump` or the newest versioned
/// one in `PATH` (`llvm-objdump-22` down to `llvm-objdump-14`).
fn objdump() -> anyhow::Result<PathBuf> {
    if let Some(path) = std::env::var_os("SDRK_LLVM_OBJDUMP") {
        return Ok(PathBuf::from(path));
    }
    let names = std::iter::once("llvm-objdump".to_string())
        .chain((14..=22).rev().map(|v| format!("llvm-objdump-{v}")));
    for name in names {
        let found = Command::new(&name)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if found {
            return Ok(PathBuf::from(name));
        }
    }
    bail!("llvm-objdump not found: install LLVM or set SDRK_LLVM_OBJDUMP")
}

/// Writes the driver library under `base` and returns its manifest. Its lock file is the one
/// of the repository, so that it builds the same versions of the dependencies.
fn write_driver(root: &Path, base: &Path) -> anyhow::Result<PathBuf> {
    let dir = base.join("stack").join("driver");
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let root_text = root.to_string_lossy().replace('\\', "/");
    std::fs::write(
        dir.join("Cargo.toml"),
        DRIVER_MANIFEST.replace("{root}", &root_text),
    )?;
    std::fs::write(dir.join("lib.rs"), DRIVER_LIB)?;
    std::fs::copy(root.join("Cargo.lock"), dir.join("Cargo.lock"))
        .context("cannot copy Cargo.lock")?;
    Ok(dir.join("Cargo.toml"))
}

/// Builds `target` and returns the file to read: the driver library or the program.
fn build(root: &Path, target: &Target) -> anyhow::Result<PathBuf> {
    let base =
        std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("target"), PathBuf::from);
    let target_dir = base.join("stack").join(target.name);
    let mut cmd = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.current_dir(root);
    let wanted = match target.build {
        Build::Driver => {
            let manifest = write_driver(root, &base)?;
            cmd.args(["build", "--release", "--manifest-path"])
                .arg(manifest);
            "sdrk_stack_driver"
        }
        Build::Program => {
            cmd.args(["test", "--release", "--no-run"])
                .args(["-p", PROGRAM.0, "--test", PROGRAM.1]);
            PROGRAM.1
        }
    };
    cmd.arg("--message-format=json-render-diagnostics")
        .args(["--target", target.triple])
        .arg("--target-dir")
        .arg(&target_dir)
        .env("RUSTFLAGS", target.rustflags)
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    println!("==> check stack: build {} ({})", target.name, target.triple);
    let output = cmd.output().context("cannot run cargo")?;
    if !output.status.success() {
        bail!("the build for {} failed", target.name);
    }
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let Ok(message) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let field = |key: &str| message.get(key);
        let name = field("target").and_then(|t| t.get("name"));
        if field("reason").and_then(serde_json::Value::as_str) != Some("compiler-artifact")
            || name.and_then(serde_json::Value::as_str) != Some(wanted)
        {
            continue;
        }
        let file = match target.build {
            Build::Driver => field("filenames")
                .and_then(serde_json::Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(serde_json::Value::as_str)
                .find(|p| Path::new(p).extension().is_some_and(|e| e == "a")),
            Build::Program => field("executable").and_then(serde_json::Value::as_str),
        };
        if let Some(file) = file {
            return Ok(PathBuf::from(file));
        }
    }
    bail!("the build for {} gave no `{wanted}`", target.name)
}

/// The frames of the functions in `file`, a library or a program.
fn read_file(objdump: &Path, lib: &Path, isa: Isa) -> anyhow::Result<Vec<Frame>> {
    let mut child = Command::new(objdump)
        .args(["-d", "--no-show-raw-insn"])
        .arg(lib)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("cannot run {}", objdump.display()))?;
    let stdout = child.stdout.take().context("no output of llvm-objdump")?;
    let found = frames(BufReader::new(stdout), isa)?;
    child.wait()?;
    Ok(found)
}

/// `cargo xtask check stack [--target NAME]... [--list N]`: builds and reads the frames; the
/// findings are the functions above [`LIMIT`]. `--list N` prints the `N` largest frames of
/// each target too.
pub fn check(root: &Path, rest: &[&str]) -> anyhow::Result<Vec<Finding>> {
    let mut chosen = Vec::new();
    let mut list = 0usize;
    let mut args = rest.iter();
    while let Some(arg) = args.next() {
        match *arg {
            "--target" => {
                let name = args.next().context("--target needs a name")?;
                let target = TARGETS
                    .iter()
                    .find(|t| t.name == *name)
                    .with_context(|| format!("unknown target {name}"))?;
                chosen.push(*target);
            }
            "--list" => {
                list = args.next().context("--list needs a count")?.parse()?;
            }
            other => bail!(
                "usage: cargo xtask check stack [--target x86-64-v3|x86-64-v4|x86-64-runtime|aarch64|wasm32]... [--list N] (not {other})"
            ),
        }
    }
    if chosen.is_empty() {
        chosen = TARGETS.to_vec();
    }
    let objdump = objdump()?;
    let mut over = Vec::new();
    for target in &chosen {
        let file = build(root, target)?;
        let name = file.file_name().map(PathBuf::from).unwrap_or_default();
        let mut all: Vec<(PathBuf, Frame)> = read_file(&objdump, &file, target.isa)?
            .into_iter()
            .filter(|f| ours(&f.function))
            .map(|f| (name.clone(), f))
            .collect();
        all.sort_by(|a, b| {
            b.1.bytes
                .cmp(&a.1.bytes)
                .then(a.1.function.cmp(&b.1.function))
        });
        all.dedup_by(|a, b| a.1 == b.1);
        let largest = all.first().map_or(0, |f| f.1.bytes);
        println!(
            "check stack: {}: {} functions with a frame, the largest {largest} bytes",
            target.name,
            all.len()
        );
        for (_, frame) in all.iter().take(list) {
            println!("  {:>7}  {}", frame.bytes, frame.function);
        }
        for (lib, frame) in all.into_iter().filter(|f| f.1.bytes > LIMIT) {
            over.push(Over {
                target: target.name,
                lib,
                frame,
            });
        }
    }
    let every_target = TARGETS
        .iter()
        .all(|t| chosen.iter().any(|c| c.name == t.name));
    let (findings, known) = judge(&over, KNOWN, every_target);
    for o in &known {
        println!(
            "check stack: known, {}: `{}` keeps {} bytes (KNOWN)",
            o.target, o.frame.function, o.frame.bytes
        );
    }
    Ok(findings)
}

/// A frame above [`LIMIT`].
#[derive(Debug, Clone)]
pub struct Over {
    /// The name of the target.
    pub target: &'static str,
    /// The library the function is in.
    pub lib: PathBuf,
    /// The function and its frame.
    pub frame: Frame,
}

/// Splits the frames above [`LIMIT`] into findings and the frames of `known` (a function and
/// the largest frame it may keep at any target). A function of `known` above its bytes is a
/// finding; with `every_target`, so is an entry of `known` that no target keeps above
/// [`LIMIT`] any more (the list only shrinks).
#[must_use]
pub fn judge<'a>(
    over: &'a [Over],
    known: &[(&str, u64)],
    every_target: bool,
) -> (Vec<Finding>, Vec<&'a Over>) {
    let mut findings = Vec::new();
    let mut accepted = Vec::new();
    for o in over {
        match known.iter().find(|(f, _)| *f == o.frame.function) {
            Some((_, max)) if o.frame.bytes <= *max => accepted.push(o),
            Some((_, max)) => findings.push(Finding {
                path: o.lib.clone(),
                line: 0,
                message: format!(
                    "{}: `{}` keeps {} bytes on its stack, above the {max} of its entry in KNOWN (R061)",
                    o.target, o.frame.function, o.frame.bytes
                ),
            }),
            None => findings.push(Finding {
                path: o.lib.clone(),
                line: 0,
                message: format!(
                    "{}: `{}` keeps {} bytes on its stack, above the {LIMIT} of R061",
                    o.target, o.frame.function, o.frame.bytes
                ),
            }),
        }
    }
    if every_target {
        for (function, _) in known {
            if !over.iter().any(|o| o.frame.function == *function) {
                findings.push(Finding {
                    path: PathBuf::from("tools/xtask/src/stack.rs"),
                    line: 0,
                    message: format!(
                        "`{function}` is in KNOWN but keeps at most {LIMIT} bytes at every target: remove the entry"
                    ),
                });
            }
        }
    }
    (findings, accepted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str, isa: Isa) -> Vec<(String, u64)> {
        frames(text.as_bytes(), isa)
            .unwrap()
            .into_iter()
            .map(|f| (f.function, f.bytes))
            .collect()
    }

    fn over(target: &'static str, function: &str, bytes: u64) -> Over {
        Over {
            target,
            lib: PathBuf::from("lib.rlib"),
            frame: Frame {
                function: function.to_string(),
                bytes,
            },
        }
    }

    #[test]
    fn known_frames_pass_up_to_their_bytes_and_stale_entries_fail() {
        let found = [
            over("x86-64-v3", "a", 5000),
            over("aarch64", "a", 4800),
            over("wasm32", "b", 4200),
            over("x86-64-v3", "c", 4100),
        ];
        let known = [("a", 5000), ("b", 4100), ("d", 4500)];
        let (findings, accepted) = judge(&found, &known, true);
        let messages: Vec<String> = findings.iter().map(|f| f.message.clone()).collect();
        assert_eq!(accepted.len(), 2, "{messages:?}");
        assert_eq!(messages.len(), 3, "{messages:?}");
        assert!(
            messages[0].contains("`b` keeps 4200 bytes")
                && messages[0].contains("4100 of its entry")
        );
        assert!(
            messages[1].contains("`c` keeps 4100 bytes") && messages[1].contains("4096 of R061")
        );
        assert!(messages[2].contains("`d` is in KNOWN"));
        // A run of some targets cannot tell a stale entry.
        assert_eq!(judge(&found, &known, false).0.len(), 2);
    }

    #[test]
    fn the_driver_builds_in_the_release_profile_of_the_root_manifest() {
        let root = std::fs::read_to_string(crate::repo_root().join("Cargo.toml")).unwrap();
        let section = |text: &str| -> Vec<String> {
            text.lines()
                .skip_while(|l| l.trim() != "[profile.release]")
                .skip(1)
                .take_while(|l| !l.starts_with('['))
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .map(str::to_string)
                .collect()
        };
        let mut driver = section(DRIVER_MANIFEST);
        assert_eq!(driver.pop().as_deref(), Some("panic = \"abort\""));
        assert_eq!(driver, section(&root));
    }

    #[test]
    fn the_functions_of_sdrk_but_not_the_test_code_of_the_guard() {
        assert!(ours(
            "sdrk_kernels_simd::generic::fir::resample_q15_branch::<&[i16]>"
        ));
        assert!(ours(
            "<fearless_simd::generated::avx2::Avx2 as fearless_simd::Simd>::vectorize::<sdrk_kernels_simd::generic::fir::short_call::{closure#0}>"
        ));
        assert!(!ours("core::fmt::write"));
        assert!(!ours("small_stack::flow::<sdrk_pipeline::Flow>"));
    }

    #[test]
    fn x86_prologues_with_and_without_probes() {
        let text = "\
0000000000000000 <_ZN4test5small17h0123456789abcdefE>:
       0:      \tpushq\t%rbp
       1:      \tsubq\t$0x690, %rsp
       8:      \tretq

0000000000000010 <_ZN4test5paged17h0123456789abcdefE>:
      10:      \tsubq\t$0x1000, %rsp
      17:      \tmovq\t$0x0, (%rsp)
      1f:      \tsubq\t$0x918, %rsp
      26:      \tretq

0000000000000030 <_ZN4test4loop17h0123456789abcdefE>:
      30:      \tmovq\t%rsp, %r11
      33:      \tsubq\t$0x5000, %r11
      3a:      \tsubq\t$0x1000, %rsp
      41:      \tmovq\t$0x0, (%rsp)
      49:      \tcmpq\t%r11, %rsp
      4c:      \tjne\t0x3a <_ZN4test4loop17h0123456789abcdefE+0xa>
      4e:      \tsubq\t$0x28, %rsp
      55:      \tretq

0000000000000060 <_ZN4test5probe17h0123456789abcdefE>:
      60:      \tmovl\t$0x1928, %eax
      65:      \tcallq\t0x6a <__rust_probestack>
      6a:      \tsubq\t%rax, %rsp

0000000000000070 <_ZN4test4leaf17h0123456789abcdefE>:
      70:      \tretq
";
        assert_eq!(
            read(text, Isa::X86),
            [
                ("test::small".to_string(), 8 + 0x690),
                ("test::paged".to_string(), 0x1918),
                ("test::loop".to_string(), 0x5028),
                ("test::probe".to_string(), 0x1928),
            ]
        );
    }

    #[test]
    fn aarch64_prologues() {
        let text = "\
0000000000000000 <_ZN4test5small17h0123456789abcdefE>:
       0:      \tstp\tx29, x30, [sp, #-0x60]!
       4:      \tsub\tsp, sp, #0x690
       8:      \tret

0000000000000010 <_ZN4test5paged17h0123456789abcdefE>:
      10:      \tstr\tx30, [sp, #-0x10]!
      14:      \tsub\tsp, sp, #0x1, lsl #12
      18:      \tsub\tsp, sp, #0x8a0

0000000000000020 <_ZN4test4loop17h0123456789abcdefE>:
      20:      \tsub\tx9, sp, #0x5, lsl #12
      24:      \tsub\tsp, sp, #0x1, lsl #12
      28:      \tcmp\tsp, x9
      2c:      \tstr\txzr, [sp]
      30:      \tb.ne\t0x24 <_ZN4test4loop17h0123456789abcdefE+0x4>
      34:      \tsub\tsp, sp, #0x40
";
        assert_eq!(
            read(text, Isa::Aarch64),
            [
                ("test::small".to_string(), 0x60 + 0x690),
                ("test::paged".to_string(), 0x10 + 0x1000 + 0x8a0),
                ("test::loop".to_string(), 0x5040),
            ]
        );
    }

    #[test]
    fn wasm_prologues() {
        let text = "\
000003cf <_RNvMNtNtCs4NIexwV1FGX_4core4char7methodsc16escape_debug_ext>:
        .local i32, i32
     3d4:      \tglobal.get\t0
     3da:      \ti32.const\t6208
     3dc:      \ti32.sub
     3dd:      \tlocal.tee\t3
     3df:      \tglobal.set\t0
     3e1:      \tglobal.get\t0
     3e3:      \ti32.const\t16
     3e5:      \ti32.sub

00000af6 <_ZN4test4leaf17h0123456789abcdefE>:
     afb:      \tlocal.get\t0
     b01:      \ti32.const\t32
     b03:      \ti32.sub
";
        assert_eq!(
            read(text, Isa::Wasm),
            [("<char>::escape_debug_ext".to_string(), 6208)]
        );
    }
}
