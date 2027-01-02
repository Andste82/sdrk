//! The shared part of the kernel benchmarks of `benches/kernels`: the kernel table, the plans of
//! the platforms and levels, the build of the measurement binary and of the C references, and
//! the profilers that give the execution counts per instruction and the branch counts of a run.
//! `cargo measure` ([`crate::measure`]) simulates the cycles per sample from them; the
//! instruction counts of `simd128` ([`crate::count`]) use the same plans, binaries and
//! references.
//!
//! The method is differential. The measurement binary (`count run <kernel> <impl> <k>`) performs
//! one warm-up call and then `k` calls on the same buffers. It is run with `k = 0` and with
//! `k = K`; the difference of the two profiles is the work of the `K` calls. Everything outside
//! them (start of the process, allocation, set-up, the warm-up call) cancels. The in-place FFTs
//! restore their input before every call; the profile of the restore alone is subtracted from
//! both sides.
//!
//! How the binary of a level runs and where its profile comes from:
//!
//! | Level | Runs on | Profiler |
//! | --- | --- | --- |
//! | `sse2`, `sse4.2` | Intel SDE with a CPUID of a strict SSE2 or SSE4.2 CPU (`-cpuid_in`, `-chip_check_cpuid`), so that VOLK, rustfft and FFTW choose the code of that level themselves | SDE `-dcfg` |
//! | `avx2` | the host | Valgrind `callgrind` |
//! | `avx512` | Intel SDE (`-spr`) | SDE `-dcfg` |
//! | `neon` | QEMU user mode | the plugin `tools/xtask/plugins/bbcount.c` |
//! | `simd128` | wasmtime, the module compiled ahead of time by Cranelift to x86-64-v3 code ([`crate::cranelift`]) | Valgrind `callgrind` on `wasmtime run`, counted inside the calls into the module |
//!
//! Under SDE only the region between two SSC markers of the binary is profiled. The C references
//! are built by `benches/refs/build.sh` (pinned tarballs) into `benches/target/refs/<platform>`.
//! See `docs/method.md`.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, anyhow, bail};
use serde_json::Value;

use crate::families::Build;

/// Calls per measurement in the differential method.
pub const K: u64 = 16;
/// Samples per call unless a kernel fixes its own size.
pub const N: u64 = 4096;
/// Guest address space reserved by QEMU (`-R`): it fixes the memory layout, and with it the
/// instructions of the start-up code, so that identical runs give identical counts (without it
/// they differ by up to 50 000 instructions).
pub const QEMU_RESERVED_VA: &str = "0x200000000";
/// The SSC markers around the counted calls (`benches/kernels`, `region_start`/`region_stop`).
const SDE_REGION: [&str; 6] = [
    "-controller_default_start",
    "0",
    "-start_ssc_mark",
    "5d4b0001:repeat",
    "-stop_ssc_mark",
    "5d4b0002:repeat",
];
// ---------------------------------------------------------------------------------------------
// The measurement plan

/// What a kernel is compared with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reference {
    /// VOLK (pinned per level, GNU Radio's call pattern for the FIR family).
    Volk,
    /// VOLK's protokernel without fused multiply-add, compiled with `-ffp-contract=off` for
    /// the level (`benches/refs/volk-nofma.c`): information next to VOLK's fused dispatch where
    /// that dispatch fuses.
    VolkNoFma,
    /// VOLK's portable `generic` protokernel, compiled with `-O3 -ffp-contract=off` for the
    /// level (`benches/refs/volk-generic.c`): the scalar reference of a scalar entry.
    VolkGeneric,
    /// The loop of a GNU Radio block that is no VOLK kernel (`agc_cc`, `pwr_squelch_cc`),
    /// compiled with the generic flags of GNU Radio's own build.
    GnuRadio,
    /// rustfft, `FftPlanner`.
    RustFft,
    /// FFTW, single precision, out of place (as GNU Radio's `fft_vcc` uses it).
    Fftw,
    /// FFTW in place, which needs more passes than out of place.
    FftwInPlace,
    /// `KissFFT`, 16-bit fixed point.
    KissFft,
    /// Ne10, int16 NEON.
    Ne10,
    /// KFR's biquad cascade (`kfr::iir`), compiled for the level.
    Kfr,
    /// CMSIS-DSP's biquad cascades in generic C, compiled for the level.
    Cmsis,
    /// liquid-dsp: the DC blocker (`iirfilt_*_create_dc_blocker`, portable C) and the halfband
    /// decimators and Hilbert transform decimator (`resamp2`, `firhilbf`) with the SIMD dot
    /// product of the level (the portable one for a scalar entry), the amplitude modulator
    /// `ampmodem`, the channelizer `firpfbch2_crcf` and the Gaussian generators `randnf` and
    /// `crandnf` (`benches/refs/liquid-randn.c`, information only).
    Liquid,
    /// libairspy 1.0.10's real-to-complex converters (`iqconverter_float`, `iqconverter_int16`,
    /// conversion only).
    Libairspy,
    /// `rand_distr`'s `StandardNormal` (Ziggurat) over rand's `SmallRng`, the informational
    /// Ziggurat row of `gauss_noise` (`gauss_noise_f32_ziggurat`).
    RandDistr,
    /// SLEEF 3.9.0's vectorized `log10f`, `atan2f` and `sincosf` (`_u10`) of the level, built per
    /// level (`benches/refs/sleef-ops.c`).
    Sleef,
    /// Our own scalar, where no established library exists.
    Scalar,
    /// Our own numbers of another level (run-time detection against that fixed level).
    OwnLevel(&'static str),
    /// Our own kernel on another workload of the table (`ours` of the kernel named): the
    /// work a specialised kernel saves against the general kernel it replaces. It is
    /// information, never the judged comparison; the results name it `ours:<kernel>`.
    OwnKernel(&'static str),
}

impl Reference {
    /// The implementation name of the measurement binary.
    #[must_use]
    pub fn implementation(self) -> &'static str {
        match self {
            Reference::Volk => "volk",
            Reference::VolkNoFma => "volk-nofma",
            Reference::VolkGeneric => "volk-generic",
            Reference::GnuRadio => "gnuradio",
            Reference::RustFft => "rustfft",
            Reference::Fftw => "fftw",
            Reference::FftwInPlace => "fftw-in-place",
            Reference::KissFft => "kissfft",
            Reference::Ne10 => "ne10",
            Reference::Kfr => "kfr",
            Reference::Cmsis => "cmsis",
            Reference::Liquid => "liquid",
            Reference::Libairspy => "airspy",
            Reference::RandDistr => "rand-distr",
            Reference::Sleef => "sleef",
            Reference::Scalar => "scalar",
            Reference::OwnLevel(_) | Reference::OwnKernel(_) => "ours",
        }
    }

    /// Whether the comparison is a foreign library or our own code (R006).
    #[must_use]
    pub fn kind(self) -> ComparisonKind {
        match self {
            Reference::Scalar => ComparisonKind::OwnScalar,
            Reference::OwnLevel(_) => ComparisonKind::OwnBuild,
            Reference::OwnKernel(_) => ComparisonKind::OwnKernel,
            Reference::Volk
            | Reference::VolkNoFma
            | Reference::VolkGeneric
            | Reference::GnuRadio
            | Reference::RustFft
            | Reference::Fftw
            | Reference::FftwInPlace
            | Reference::KissFft
            | Reference::Ne10
            | Reference::Kfr
            | Reference::Cmsis
            | Reference::Liquid
            | Reference::Libairspy
            | Reference::RandDistr
            | Reference::Sleef => ComparisonKind::Library,
        }
    }
}

/// What a comparison is, as the results record it (`comparison_kind`): a foreign library, or our
/// own code. A comparison of our code with our own code is information only: it never decides a
/// status, a goal or a target (the maintainer's measurement order, R006).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComparisonKind {
    /// A foreign reference library (VOLK, FFTW, CMSIS-DSP, liquid-dsp, ...).
    Library,
    /// Our own scalar (`sdrk scalar`, [`Reference::Scalar`]).
    OwnScalar,
    /// Our own build of another level (`ours at avx2`, [`Reference::OwnLevel`]).
    OwnBuild,
    /// Our own kernel on another workload (`ours:<kernel>`, [`Reference::OwnKernel`]).
    OwnKernel,
}

impl ComparisonKind {
    /// Every kind.
    pub const ALL: [ComparisonKind; 4] = [
        ComparisonKind::Library,
        ComparisonKind::OwnScalar,
        ComparisonKind::OwnBuild,
        ComparisonKind::OwnKernel,
    ];

    /// The name in the results files.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            ComparisonKind::Library => "library",
            ComparisonKind::OwnScalar => "own_scalar",
            ComparisonKind::OwnBuild => "own_build",
            ComparisonKind::OwnKernel => "own_kernel",
        }
    }

    /// The kind of a name of the results files.
    #[must_use]
    pub fn parse(name: &str) -> Option<ComparisonKind> {
        ComparisonKind::ALL.into_iter().find(|k| k.name() == name)
    }

    /// Whether the comparison is our own code.
    #[must_use]
    pub fn is_own(self) -> bool {
        self != ComparisonKind::Library
    }
}

/// The kind of comparison a kernel has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// A VOLK kernel exists.
    Volk,
    /// A VOLK kernel exists, but not in the wasm32 build of VOLK (`benches/refs/volk-wasm.c`
    /// holds only the generic kernels of the entries of [`Family::Volk`]): there our scalar is
    /// the comparison, as information.
    VolkNative,
    /// A VOLK kernel exists, and at the levels with FMA (`avx2`, `avx512`, `neon`) the
    /// dispatcher picks a fused implementation (`volk_32fc_x2_multiply_32fc`: `a_avx2_fma`,
    /// `neonv8`): VOLK's dispatch is the gate as in [`Family::Volk`], and VOLK's protokernel
    /// without fused operations ([`Reference::VolkNoFma`]) is information at those levels. `mul`
    /// fuses there as well (K-mul-4); `differential_encode` (K-differential_encode-2) and
    /// `differential_detect` (K-differential_detect-1, against
    /// `volk_32fc_x2_multiply_conjugate_32fc`, whose AVX code the compiler fuses) do not and carry
    /// an `accuracy_unfused` (R026).
    VolkNoFma,
    /// A VOLK kernel exists, and at the levels with FMA (`avx2`, `avx512`, `neon`) the
    /// dispatcher picks a fused implementation (`volk_32fc_x2_dot_prod_32fc`: `a_avx_fma`,
    /// `neonv8`) that the bit-exact contract of ours forbids (`dot_complex`): there VOLK's
    /// protokernel without fused operations ([`Reference::VolkNoFma`]) is the gate, and VOLK's
    /// dispatch is information; at the other levels as [`Family::Volk`].
    VolkNoFmaGate,
    /// A VOLK kernel does the same work up to a constant offset (`convert_cu8`: VOLK converts
    /// signed bytes only): it is the gate, and our scalar is reported as information.
    VolkAndOwn,
    /// A loop of GNU Radio that is no VOLK kernel (`agc_cc`, `pwr_squelch_cc`,
    /// `frequency_modulator_fc`): it is the gate (where `limits.json` judges it), and our scalar
    /// is reported as information.
    GnuRadio,
    /// The C32 FFT.
    FftC32,
    /// The CQ15 FFT.
    FftCq15,
    /// The real-input FFT: per level (`LevelPlan::rfft`) FFTW's real-input transform or rustfft's
    /// real planner (`realfft`), our scalar as information.
    RealFft,
    /// No established library: our scalar.
    Own,
    /// A SIMD entry with a loop of its own (K-equalize-19) whose fair
    /// library comparison is a block of GNU Radio with VOLK's dispatched dot products of the
    /// level (`equalize`, `equalize_qam16`, `equalize_qam64`): the gate where VOLK
    /// has SIMD implementations, our scalar as information. In the wasm32 build of VOLK
    /// (the `generic` protokernels only) our scalar is the comparison.
    OwnVsGnuRadioSimd,
    /// A block whose pulse filter is compared with liquid-dsp's filter (`firinterp_crcf`,
    /// `firfilt_crcf`) with its dot products of the level (the portable loop in the wasm32
    /// build): the gate, our scalar as information.
    OwnVsLiquid,
    /// A workload of an own-kernel comparison ([`Reference::OwnKernel`]): measured as
    /// [`Family::Own`], but not a kernel of the library, so it has no entry at a level that is
    /// measured against another build of ours (`avx2-runtime`: the workload runs a kernel whose
    /// run-time path is judged by its own entry).
    Workload,
    /// The f32 and C32 biquads: KFR's SIMD cascade where the level has a build of it
    /// (`LevelPlan::kfr`), CMSIS-DSP's generic C as information; at a level without KFR,
    /// CMSIS-DSP is the gate. VOLK has no IIR kernel; KFR is the established SIMD library with
    /// the same algorithm class; Intel IPP (a closed block decomposition, x86 only) and
    /// CMSIS-DSP's NEON `df1_f32` do other work, Ne10 (lattice only), Highway and xsimd (no
    /// biquad) have none, and liquid-dsp, GNU Radio's `iir_filter` and `SciPy` are no SIMD code.
    Kfr,
    /// The Q15 and CQ15 biquads, `rotate`, `fm_mod` and `am_mod` of `CQ15`: no SIMD
    /// library has them on our levels, so our scalar is the comparison; CMSIS-DSP's generic C
    /// (for `rotate`, `fm_mod` and `am_mod` composed of its building blocks) as information.
    Q15Own,
    /// A scalar entry (`<kernel>_scalar`): the measured side is our scalar, compiled
    /// for the level, and the gate is CMSIS-DSP's generic C. At a level with run-time detection
    /// it is measured as that build compiles it, against our scalar of the baseline level
    /// (information), as the scalar side of R013 there (R014).
    ScalarVsCmsis,
    /// A scalar entry as [`Family::ScalarVsCmsis`] whose gate is VOLK's portable `generic`
    /// protokernel compiled for the level (`interleave` and `deinterleave`; CMSIS-DSP has no
    /// interleave). For the `CQ15` interleave, which VOLK lacks, the loop of the `f32` kernel
    /// on 16-bit values.
    ScalarVsVolkGeneric,
    /// A scalar entry as [`Family::ScalarVsCmsis`] whose gate is the scalar loop of a GNU
    /// Radio block (`rotate`: `gr::blocks::rotator`, `fm_mod`: `frequency_modulator_fc`,
    /// `deemphasis_scalar`: the IIR loop of `fm_deemph`, `agc`: `agc_cc`, `quad_demod`:
    /// `quadrature_demod_cf`), compiled with the generic flags of GNU Radio's own build;
    /// CMSIS-DSP's generic C as information where the entry has it.
    ScalarVsGnuRadio,
    /// A scalar entry as [`Family::ScalarVsCmsis`] whose gate is liquid-dsp's DC blocker
    /// (`dc_block_scalar`, `dc_block_real_scalar`), its halfband decimator with the
    /// portable dot product (`halfband_decimate_scalar`, `halfband_decimate_real_scalar`) or
    /// its amplitude modulator `ampmodem` (`am_mod_scalar`), or its Gaussian generators
    /// `crandnf` and `randnf` (`gauss_noise_c32_scalar`, `gauss_noise_f32_scalar`, information
    /// only: liquid does different work), its channelizer `firpfbch2_crcf`
    /// (`channelize_scalar`) or its fast convolution `fftfilt_cccf` with its own FFT
    /// (`xcorr_fft_n512_scalar`, `xcorr_fft_n4096_scalar`).
    ScalarVsLiquid,
    /// A scalar entry whose kernel has no library that does the same work
    /// (`gauss_noise_q15_scalar`: no library makes `Q15` Gaussian noise): the measured
    /// side is our scalar, compiled for the level, and the comparison is the same scalar
    /// (ratio 1, information only). The entry exists so that the R013 cycle gate pairs the SIMD
    /// entry of [`Family::Own`] with it; measured at a level with run-time detection too (R014).
    ScalarOwn,
    /// The halfband decimators of the float types (`halfband_decimate`,
    /// `halfband_decimate_real`): liquid-dsp's `resamp2` with its SIMD dot product of the level
    /// (the portable loop at `simd128`, where liquid has no SIMD loop).
    HalfbandLiquid,
    /// The channelizer `channelize`: liquid-dsp's `firpfbch2_crcf` analyzer with the SIMD
    /// dot product of the level and FFTW (liquid's own FFT on wasm32, which has no FFTW build),
    /// our scalar as information.
    ChannelizeLiquid,
    /// The fast convolution `xcorr_fft`: liquid-dsp's `fftfilt_cccf` with FFTW (liquid's
    /// own FFT on wasm32, which has no FFTW build; information there), our scalar as
    /// information.
    XcorrLiquid,
    /// `gauss_noise`: liquid-dsp's `crandnf` and `randnf` over libc `rand()`
    /// (`benches/refs/liquid-randn.c`), which do other work than the contract (`f32` Box–Muller,
    /// no PCG32, no random access, no bit-exact sequence): the comparison as information (`info`
    /// with the `info_reason` "reference does different work" at every level), our scalar beside it.
    LiquidDifferentWork,
    /// `gauss_noise_c32_fastnoise`, `gauss_noise_f32_fastnoise`: our `gauss_noise` against
    /// the work loop of GNU Radio's `fastnoise_source_c` / `_f` (`benches/refs/gr-fastnoise.c`),
    /// which copies one value of a precomputed pool per sample (`info` with the `info_reason` "reference
    /// does less work" at every level). Not measured at a level with run-time detection, whose
    /// kernel entry is judged against the fixed level.
    GaussNoiseFastnoise,
    /// `gauss_noise_f32_ziggurat`: our `gauss_noise` against `rand_distr`'s `StandardNormal`
    /// (Ziggurat, rejection sampling) as `f32` (`info` with the `info_reason` "reference does different
    /// work" at every level); not measured at a level with run-time detection.
    GaussNoiseZiggurat,
    /// `scramble_cq15_b2`, `scramble_cq15_b8`: our kernel through the facade against the
    /// phasor looked up into a buffer plus CMSIS-DSP's `arm_cmplx_mult_cmplx_q15` (generic C
    /// compiled for the level, Q3.13 output), our scalar as information.
    ScrambleCmsis,
    /// `scramble_c32_b2_dvbs2`: our `scramble` at `bits = 2` against the per-symbol
    /// switch on `R_n` of GNU Radio's `dvbs2_physical_cc` (`benches/refs/gr-dvbs2-plscramble.c`;
    /// `info` with the `info_reason` "reference does different work" at every level). Not measured at a
    /// level with run-time detection, whose kernel entry is judged against the fixed level.
    ScrambleDvbs2,
    /// `real_to_complex` of `C32`: liquid-dsp's `firhilbf` with its SIMD dot product; at `sse2`
    /// libairspy's `iqconverter_float` (SSE2) is the second gate, the entry
    /// [`Family::HilbertAirspy`].
    HilbertLiquid,
    /// `real_to_complex_airspy`, measured at `sse2` only: our `real_to_complex` against libairspy's
    /// `iqconverter_float` (SSE2), the second gate of `real_to_complex` at that level (the
    /// first is liquid-dsp's `firhilbf`; both must pass).
    HilbertAirspy,
    /// `real_to_complex_cq15`: libairspy's `iqconverter_int16`, a lower accuracy class (truncating
    /// `>> 15`, a 32-bit accumulator, the odd samples halved), so ours does more work and is
    /// `info` with that as its reason (the maintainer's decision, K-real_to_complex-4); our scalar as
    /// information.
    HilbertAirspyQ15,
    /// `real_to_complex_scalar`: liquid-dsp's `firhilbf` with the portable dot product; libairspy's
    /// generic C as information.
    ScalarHilbert,
    /// `real_to_complex_cq15_scalar`: libairspy's `iqconverter_int16` (generic C).
    ScalarVsAirspy,
    /// The scalar entry of a `C32` or real-input FFT (`fft_<n>_scalar`,
    /// `rfft_<n>_scalar`): as [`Family::ScalarVsCmsis`] against `arm_cfft_f32` or
    /// `arm_rfft_fast_f32`, with the input restore of the FFTs subtracted.
    FftScalarVsCmsis,
    /// The scalar entry of a `CQ15` FFT (`fft_cq15_<n>..._scalar`): as
    /// [`Family::FftScalarVsCmsis`] against `arm_cfft_q15` (fixed `1/N` scaling with
    /// truncating shifts), with `KissFFT` (scalar C as well) as information.
    FftCq15ScalarVsCmsis,
}

impl Family {
    /// The FFTs, whose measurements restore their input before every call (see `Impl::Restore`
    /// of the measurement binary) and whose sizes are part of the name.
    #[must_use]
    pub fn is_fft(self) -> bool {
        matches!(
            self,
            Family::FftC32
                | Family::FftCq15
                | Family::RealFft
                | Family::FftScalarVsCmsis
                | Family::FftCq15ScalarVsCmsis
        )
    }

    /// A scalar entry (`<kernel>_scalar`), whose measured side is our scalar.
    #[must_use]
    pub fn is_scalar_entry(self) -> bool {
        matches!(
            self,
            Family::ScalarVsCmsis
                | Family::ScalarVsVolkGeneric
                | Family::ScalarVsGnuRadio
                | Family::ScalarVsLiquid
                | Family::ScalarOwn
                | Family::ScalarHilbert
                | Family::ScalarVsAirspy
                | Family::FftScalarVsCmsis
                | Family::FftCq15ScalarVsCmsis
        )
    }

    /// The implementation that is measured: our scalar for a scalar entry, our kernel
    /// through the facade otherwise.
    #[must_use]
    pub fn measured(self) -> &'static str {
        if self.is_scalar_entry() {
            "scalar"
        } else {
            "ours"
        }
    }

    /// Whether the kernel has an entry at `plan`'s level.
    #[must_use]
    pub fn measured_at(self, plan: &LevelPlan) -> bool {
        // The levels of the scalar code measure only the scalar code (with [`SCALAR_ENTRIES`], see
        // [`measured`]).
        if plan.role != LevelRole::Simd {
            return self.is_scalar_entry();
        }
        if self == Family::HilbertAirspy {
            return plan.level == "sse2" && plan.baseline.is_none();
        }
        // A level with a baseline (`avx2-runtime`) measures the scalar entries too, as the
        // run-time build compiles them: they are the scalar side of R013 there (R014).
        !(matches!(
            self,
            Family::Workload
                | Family::GaussNoiseFastnoise
                | Family::GaussNoiseZiggurat
                | Family::ScrambleDvbs2
        ) && plan.baseline.is_some())
    }
}

/// A kernel of the benchmark table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelSpec {
    /// Name (as the measurement binary knows it).
    pub name: &'static str,
    /// Its comparisons.
    pub family: Family,
    /// Samples per call.
    pub samples: u64,
    /// Also measured with misaligned buffers (informational).
    pub misaligned: bool,
    /// Another kernel of the table whose `ours` is reported next to the comparisons as
    /// information ([`Reference::OwnKernel`]).
    pub own: Option<&'static str>,
    /// A kernel of the library (or its scalar entry): not a block, a composite, a protocol
    /// coder (the constructors `proto` and `not_a_kernel`) or a workload of an own-kernel
    /// comparison ([`Family::Workload`]). The report of `cargo xtask check cycles` on the kernel
    /// entry-levels without a foreign reference lists only these.
    pub kernel: bool,
}

const fn spec(name: &'static str, family: Family) -> KernelSpec {
    KernelSpec {
        name,
        family,
        samples: N,
        misaligned: true,
        own: None,
        kernel: !matches!(family, Family::Workload),
    }
}

/// A kernel with an own-kernel comparison.
const fn spec_own(name: &'static str, family: Family, own: &'static str) -> KernelSpec {
    KernelSpec {
        name,
        family,
        samples: N,
        misaligned: true,
        own: Some(own),
        kernel: !matches!(family, Family::Workload),
    }
}

/// A protocol entry of `sdrk-proto` or a packet block: no backends, so ours and the scalar are the
/// same code; a "sample" is a byte (CRCs), a bit (frame decoder) or a signal sample of one bit (the
/// blocks `frame_encode` and `frame_decode`), and the buffers are plain vectors, so there is no
/// misaligned variant. `family` is [`Family::GnuRadio`] for the CRCs (GNU Radio's
/// `gr::digital::crc`) and [`Family::Own`] (information only) for the framing, which no library
/// has. The RDS blocks (`rds_demod_block`, one multiplex sample; `rds_decode_block`, one soft bit;
/// B-rds_demod-6, B-rds_decode-5) and the Morse blocks (`morse_encode_block`, one output sample;
/// `morse_decode_block`, one input sample) use the same shape: blocks that no library has,
/// information only. So do the channelizer
/// blocks (`channelize_block`, one input sample: the kernel entry `channelize` with the block
/// around it, whose library comparison is that kernel entry; `channel_select_block`, one output
/// sample, a strided copy) and the two channel banks (`channel_bank_channelize`, one channelizer
/// and eight `channel_select` blocks, and `channel_bank_ddc`, eight `ddc` blocks for the same eight
/// channels, one input sample each; the comparison is between the two banks) and the band pulse
/// detector (`band_pulse_detect_block`, one lane value; no non-GPL library has it,
/// B-band_pulse_detect-7) and the burst detector (`burst_detect_block`, one input sample). The QAM slicer (`symbol_demap_qam16_block`, `symbol_demap_qam64_block`,
/// and `symbol_demap_qam256_block`, one input symbol each) is the block around the kernel
/// `qam_soft_bits`, whose soft bits no library computes the same way (K-qam_soft_bits-1):
/// information too, as are the QAM blocks `qam_mod_block` and `qam_mod_qam256_block` (one output
/// sample) and `qam_demod_block` and `qam_demod_qam256_block` (one input sample), chains of kernels
/// with entries of their own, the PSK modulator block `psk_mod_block` (one output sample), the
/// building blocks and composites `symbol_map_block` (one output symbol), `iq_offset_block` (one
/// sample), `qam_acquire_block` (one input symbol), `qam_frame_encode_block` (one output sample)
/// and `qam_frame_decode_block` (one input sample), the building blocks `pulse_shape_block` (one
/// output sample) and `pulse_match_block` (one input sample), `frame_decode_four_block` (one soft
/// bit, `frame_decode` with `rotations` `four`), and the noise source `noise_block` (one output
/// sample, the block around the kernel entries `gauss_noise_c32` and `gauss_noise_f32`), and the
/// scrambler `scramble_block` (one sample, the PRBS indices and the kernel entry
/// `scramble_c32_b8`). The bit scramblers (`bit_scramble_block`, `bit_descramble_block`, and their
/// in-place forms `bit_scramble_in_place_block`, `bit_descramble_in_place_block`, one soft bit
/// each) are [`Family::GnuRadio`]: GNU Radio's `scrambler_bb` and `descrambler_bb` with the same
/// polynomial are the scalar reference. The SNR estimate (`snr_estimate_block` and
/// `snr_estimate_block_svr`, one input symbol each) is [`Family::GnuRadio`] too: GNU Radio's
/// `mpsk_snr_est_cc` with its estimators M2M4 and SVR, as information in `limits.json` (reference
/// does different work, B-snr_estimate-4).
const fn proto(name: &'static str, family: Family) -> KernelSpec {
    KernelSpec {
        name,
        family,
        samples: N,
        misaligned: false,
        own: None,
        kernel: false,
    }
}

/// `s` as a block or a composite (`correlate_block`), not a kernel of the library.
const fn not_a_kernel(s: KernelSpec) -> KernelSpec {
    KernelSpec { kernel: false, ..s }
}

/// An entry of `xcorr_fft`, or the block `correlate_block` (`CorrelateBlock` with the
/// default `prbs7` code, `L` 127, `N_fft` 512, the same samples as `xcorr_fft_n512`): the whole
/// transform blocks that fit the standard [`N`]
/// samples of the measurement binary (`samples` = `floor(N / B) B`, `B = N_fft - L + 1`: 10
/// blocks of 386 for `L` 127, `N_fft` 512; one block of 3074 for `L` 1023, `N_fft` 4096), with
/// misaligned buffers. The kernel entries are judged against liquid-dsp's `fftfilt_cccf`
/// ([`Family::XcorrLiquid`], [`Family::ScalarVsLiquid`]; liquid's block length is the power of
/// two nearest to `B`, and it takes the same samples per call); `correlate_block` is
/// information ([`Family::Own`]).
const fn xcorr(name: &'static str, family: Family, samples: u64) -> KernelSpec {
    KernelSpec {
        name,
        family,
        samples,
        misaligned: true,
        own: None,
        kernel: true,
    }
}

/// An entry of `viterbi`: one block of `samples` steps (decoded bits) per call, aligned
/// buffers (the soft bits are bytes; VOLK's metrics are its own aligned buffers). The
/// measurement binary fixes the same steps per entry (`viterbi_family::STEPS_*`), as the size of
/// an FFT entry.
const fn viterbi(name: &'static str, family: Family, samples: u64) -> KernelSpec {
    KernelSpec {
        name,
        family,
        samples,
        misaligned: false,
        own: None,
        kernel: true,
    }
}

/// An entry of `differential_detect` or `differential_encode`: one step of 2048 lanes per call, as
/// `ofdm_demod` and `ofdm_mod` call them for a symbol of DAB mode I (`ofdm_family::WIDTH` of the
/// measurement binary).
const fn lane_step(name: &'static str, family: Family) -> KernelSpec {
    KernelSpec {
        name,
        family,
        samples: 2048,
        misaligned: true,
        own: None,
        kernel: true,
    }
}

const fn fft(name: &'static str, family: Family, samples: u64) -> KernelSpec {
    KernelSpec {
        name,
        family,
        samples,
        misaligned: false,
        own: None,
        kernel: true,
    }
}

/// Whether `entry` is a kernel entry of [`KERNELS`] ([`KernelSpec::kernel`]); `false` for a name
/// the table does not have.
#[must_use]
pub fn is_kernel_entry(entry: &str) -> bool {
    KERNELS.iter().any(|s| s.name == entry && s.kernel)
}

/// Whether `entry` is a block, composite or protocol entry of [`KERNELS`] (not
/// [`KernelSpec::kernel`] and not a [`Family::Workload`], whose comparison is our scalar of the
/// kernel it runs); `false` for a name the table does not have. Its comparison `sdrk scalar`, if
/// it has one, runs the same block code as ours (R013).
#[must_use]
pub fn is_block_entry(entry: &str) -> bool {
    KERNELS
        .iter()
        .any(|s| s.name == entry && !s.kernel && !matches!(s.family, Family::Workload))
}

/// The kernels of the benchmark table, in report order.
pub static KERNELS: [KernelSpec; 380] = [
    spec("convert_cs8", Family::Volk),
    spec("convert_cs16", Family::Volk),
    spec("convert_cu8", Family::VolkAndOwn),
    spec("convert_real_rs16", Family::Volk),
    spec("convert_cq15_cs8", Family::Volk),
    spec("convert_cq15_cu8", Family::VolkAndOwn),
    spec("convert_out_cs16", Family::Volk),
    spec("convert_out_cs8", Family::Volk),
    spec("convert_out_cu8", Family::Volk),
    spec("convert_out_real_rs16", Family::Volk),
    spec("convert_out_real_rs8", Family::Volk),
    spec("convert_out_real_ru8", Family::Volk),
    spec("convert_cs8_scalar", Family::ScalarVsCmsis),
    spec("convert_cs16_scalar", Family::ScalarVsCmsis),
    spec("convert_cu8_scalar", Family::ScalarVsCmsis),
    spec("convert_real_rs16_scalar", Family::ScalarVsCmsis),
    spec("convert_cq15_cs8_scalar", Family::ScalarVsCmsis),
    spec("convert_cq15_cu8_scalar", Family::ScalarVsCmsis),
    spec("convert_out_cs16_scalar", Family::ScalarVsCmsis),
    spec("convert_out_cs8_scalar", Family::ScalarVsCmsis),
    spec("convert_out_cu8_scalar", Family::ScalarVsCmsis),
    spec("convert_out_real_rs16_scalar", Family::ScalarVsCmsis),
    spec("convert_out_real_rs8_scalar", Family::ScalarVsCmsis),
    spec("convert_out_real_ru8_scalar", Family::ScalarVsCmsis),
    spec("rotate", Family::Volk),
    spec("rotate_cq15", Family::Q15Own),
    spec("rotate_scalar", Family::ScalarVsGnuRadio),
    spec("rotate_cq15_scalar", Family::ScalarVsCmsis),
    spec("scramble_c32_b1", Family::Volk),
    spec("scramble_c32_b2", Family::VolkNoFmaGate),
    spec("scramble_c32_b8", Family::VolkNoFmaGate),
    spec("scramble_cq15_b2", Family::ScrambleCmsis),
    spec("scramble_cq15_b8", Family::ScrambleCmsis),
    spec("scramble_c32_b1_scalar", Family::ScalarVsVolkGeneric),
    spec("scramble_c32_b2_scalar", Family::ScalarVsVolkGeneric),
    spec("scramble_c32_b8_scalar", Family::ScalarVsVolkGeneric),
    spec("scramble_cq15_b2_scalar", Family::ScalarVsCmsis),
    spec("scramble_cq15_b8_scalar", Family::ScalarVsCmsis),
    spec("scramble_c32_b2_dvbs2", Family::ScrambleDvbs2),
    proto("scramble_block", Family::Own),
    spec("fir", Family::Volk),
    spec("fir_decimate", Family::Volk),
    spec("fir_interpolate", Family::Volk),
    spec("fir_interpolate_short", Family::Volk),
    spec("resample", Family::Volk),
    spec("fir_interpolate_real", Family::Volk),
    spec("resample_real", Family::Volk),
    spec("fir_interpolate_real_q15", Family::Own),
    spec("resample_real_q15", Family::Own),
    spec("fir_cq15", Family::Own),
    spec("fir_decimate_cq15", Family::Own),
    spec("fir_interpolate_cq15", Family::Own),
    spec("resample_cq15", Family::Own),
    spec("mag_sq", Family::Volk),
    spec("mag_sq_q15", Family::Own),
    spec("quad_demod", Family::Volk),
    spec("quad_demod_cq15", Family::Own),
    spec("quad_demod_scalar", Family::ScalarVsGnuRadio),
    spec("quad_demod_cq15_scalar", Family::ScalarVsCmsis),
    spec("fm_mod", Family::GnuRadio),
    spec("fm_mod_cq15", Family::Q15Own),
    spec("fm_mod_scalar", Family::ScalarVsGnuRadio),
    spec("fm_mod_cq15_scalar", Family::ScalarVsCmsis),
    spec("squelch", Family::GnuRadio),
    spec("squelch_cq15", Family::Own),
    spec("mag", Family::Volk),
    spec("mag_q15", Family::Volk),
    spec("window", Family::Volk),
    spec("window_cq15", Family::Own),
    spec("power_db", Family::Volk),
    spec("power_db_q15", Family::Own),
    spec("mag_sq_scalar", Family::ScalarVsCmsis),
    spec("mag_sq_q15_scalar", Family::ScalarVsCmsis),
    spec("mag_scalar", Family::ScalarVsCmsis),
    spec("mag_q15_scalar", Family::ScalarVsCmsis),
    spec("window_scalar", Family::ScalarVsCmsis),
    spec("window_cq15_scalar", Family::ScalarVsCmsis),
    spec("power_db_scalar", Family::ScalarVsCmsis),
    spec("power_db_q15_scalar", Family::ScalarVsCmsis),
    spec("agc", Family::GnuRadio),
    spec("agc_cq15", Family::Own),
    spec("agc_scalar", Family::ScalarVsGnuRadio),
    spec("dc_block_real", Family::Own),
    spec("dc_block_real_q15", Family::Own),
    spec("deemphasis", Family::Own),
    spec("deemphasis_q15", Family::Own),
    spec("dc_block", Family::Own),
    spec("dc_block_cq15", Family::Own),
    spec("dc_block_real_scalar", Family::ScalarVsLiquid),
    spec("deemphasis_scalar", Family::ScalarVsGnuRadio),
    spec("dc_block_scalar", Family::ScalarVsLiquid),
    spec("biquad", Family::Kfr),
    spec("biquad_cq15", Family::Q15Own),
    spec("biquad_real", Family::Kfr),
    spec("biquad_real_q15", Family::Q15Own),
    spec("biquad_scalar", Family::ScalarVsCmsis),
    spec("biquad_cq15_scalar", Family::ScalarVsCmsis),
    spec("biquad_real_scalar", Family::ScalarVsCmsis),
    spec("biquad_real_q15_scalar", Family::ScalarVsCmsis),
    spec("fir_scalar", Family::ScalarVsCmsis),
    spec("fir_cq15_scalar", Family::ScalarVsCmsis),
    spec("fir_decimate_scalar", Family::ScalarVsCmsis),
    spec("fir_decimate_cq15_scalar", Family::ScalarVsCmsis),
    spec("fir_interpolate_scalar", Family::ScalarVsCmsis),
    spec("fir_interpolate_short_scalar", Family::ScalarVsCmsis),
    spec("fir_interpolate_cq15_scalar", Family::ScalarVsCmsis),
    spec("resample_scalar", Family::ScalarVsCmsis),
    spec("resample_cq15_scalar", Family::ScalarVsCmsis),
    spec("fir_interpolate_real_scalar", Family::ScalarVsCmsis),
    spec("fir_interpolate_real_q15_scalar", Family::ScalarVsCmsis),
    spec("resample_real_scalar", Family::ScalarVsCmsis),
    spec("resample_real_q15_scalar", Family::ScalarVsCmsis),
    spec("dot", Family::Volk),
    spec("dot_cq15", Family::Own),
    spec("dot_real", Family::VolkNative),
    spec("dot_real_q15", Family::Own),
    spec("scale", Family::VolkNative),
    spec("scale_cq15", Family::Own),
    spec("dot_scalar", Family::ScalarVsCmsis),
    spec("dot_cq15_scalar", Family::ScalarVsCmsis),
    spec("dot_real_scalar", Family::ScalarVsCmsis),
    spec("dot_real_q15_scalar", Family::ScalarVsCmsis),
    spec("scale_scalar", Family::ScalarVsCmsis),
    spec("scale_cq15_scalar", Family::ScalarVsCmsis),
    spec_own(
        "halfband_decimate",
        Family::HalfbandLiquid,
        "halfband_ref_fir_decimate",
    ),
    spec_own(
        "halfband_decimate_cq15",
        Family::Q15Own,
        "halfband_ref_fir_decimate_cq15",
    ),
    spec("halfband_decimate_real", Family::HalfbandLiquid),
    spec("halfband_decimate_real_q15", Family::Q15Own),
    spec_own(
        "real_to_complex",
        Family::HilbertLiquid,
        "halfband_ref_shifted",
    ),
    spec_own(
        "real_to_complex_cq15",
        Family::HilbertAirspyQ15,
        "halfband_ref_shifted_cq15",
    ),
    spec("real_to_complex_airspy", Family::HilbertAirspy),
    spec("halfband_decimate_scalar", Family::ScalarVsLiquid),
    spec("halfband_decimate_cq15_scalar", Family::ScalarVsCmsis),
    spec("halfband_decimate_real_scalar", Family::ScalarVsLiquid),
    spec("halfband_decimate_real_q15_scalar", Family::ScalarVsCmsis),
    spec("real_to_complex_scalar", Family::ScalarHilbert),
    spec("real_to_complex_cq15_scalar", Family::ScalarVsAirspy),
    spec("halfband_ref_fir_decimate", Family::Workload),
    spec("halfband_ref_fir_decimate_cq15", Family::Workload),
    spec("halfband_ref_shifted", Family::Workload),
    spec("halfband_ref_shifted_cq15", Family::Workload),
    spec("stereo_matrix", Family::Volk),
    spec("stereo_matrix_cq15", Family::Q15Own),
    spec("stereo_matrix_scalar", Family::ScalarVsCmsis),
    spec("stereo_matrix_cq15_scalar", Family::ScalarVsCmsis),
    spec("stereo_pll_scalar", Family::ScalarVsLiquid),
    spec("stereo_pll_q15_scalar", Family::ScalarVsCmsis),
    spec("preemph_limit", Family::Own),
    spec("preemph_limit_q15", Family::Own),
    spec("noise_blank", Family::Own),
    spec("noise_blank_cq15", Family::Own),
    spec("auto_notch", Family::Own),
    spec("am_mod", Family::Own),
    spec("am_mod_cq15", Family::Q15Own),
    spec("am_mod_scalar", Family::ScalarVsLiquid),
    spec("am_mod_cq15_scalar", Family::ScalarVsCmsis),
    spec("preemph_limit_stereo", Family::Own),
    spec("stereo_encode", Family::Own),
    proto("crc16_ccitt_false", Family::GnuRadio),
    proto("crc16_x25", Family::GnuRadio),
    proto("crc32", Family::GnuRadio),
    proto("crc24_adsb", Family::GnuRadio),
    proto("frame_decode", Family::Own),
    proto("frame_encode_block", Family::Own),
    proto("frame_decode_block", Family::Own),
    spec("symbol_sync", Family::Own),
    spec("symbol_sync_real", Family::Own),
    spec("symbol_sync_scalar", Family::ScalarVsGnuRadio),
    spec("costas", Family::Own),
    spec("costas_scalar", Family::ScalarVsGnuRadio),
    proto("rds_demod_block", Family::Own),
    proto("rds_decode_block", Family::Own),
    spec("dot_complex", Family::VolkNoFmaGate),
    spec("dot_complex_scalar", Family::ScalarVsCmsis),
    spec("equalize", Family::OwnVsGnuRadioSimd),
    spec("equalize_scalar", Family::ScalarVsGnuRadio),
    spec("costas_qam16", Family::Own),
    spec("costas_qam16_scalar", Family::ScalarVsGnuRadio),
    spec("equalize_qam16", Family::OwnVsGnuRadioSimd),
    spec("equalize_qam16_scalar", Family::ScalarVsGnuRadio),
    spec("costas_qam64", Family::Own),
    spec("costas_qam64_scalar", Family::ScalarVsGnuRadio),
    spec("equalize_qam64", Family::OwnVsGnuRadioSimd),
    spec("equalize_qam64_scalar", Family::ScalarVsGnuRadio),
    spec("rds_shape", Family::Own),
    spec("stereo_encode_rds", Family::Own),
    proto("morse_encode_block", Family::Own),
    proto("morse_decode_block", Family::Own),
    spec("channelize", Family::ChannelizeLiquid),
    spec("channelize_scalar", Family::ScalarVsLiquid),
    proto("channelize_block", Family::Own),
    proto("channel_select_block", Family::Own),
    proto("channel_bank_channelize", Family::Own),
    proto("channel_bank_ddc", Family::Own),
    proto("band_pulse_detect_block", Family::Own),
    spec("qam_soft_bits_qam16", Family::GnuRadio),
    spec("qam_soft_bits_qam16_lut", Family::GnuRadio),
    spec("qam_soft_bits_qam16_liquid", Family::OwnVsLiquid),
    spec("qam_soft_bits_qam64", Family::GnuRadio),
    spec("qam_soft_bits_qam64_lut", Family::GnuRadio),
    spec("qam_soft_bits_qam64_liquid", Family::OwnVsLiquid),
    spec("qam_soft_bits_qpsk", Family::Own),
    spec("qam_soft_bits_qam256", Family::Own),
    spec("qam_soft_bits_qam1024", Family::Own),
    spec("costas_qam256", Family::Own),
    spec("costas_qam256_scalar", Family::ScalarVsGnuRadio),
    spec("costas_qam1024", Family::Own),
    spec("equalize_qam256", Family::Own),
    spec("equalize_qam256_scalar", Family::ScalarVsGnuRadio),
    spec("equalize_qam1024", Family::Own),
    spec("costas_qam1024_scalar", Family::ScalarVsGnuRadio),
    spec("equalize_qam1024_scalar", Family::ScalarVsGnuRadio),
    proto("bit_scramble_block", Family::GnuRadio),
    proto("bit_descramble_block", Family::GnuRadio),
    proto("bit_scramble_in_place_block", Family::GnuRadio),
    proto("bit_descramble_in_place_block", Family::GnuRadio),
    proto("snr_estimate_block", Family::GnuRadio),
    proto("snr_estimate_block_svr", Family::GnuRadio),
    proto("symbol_demap_qam16_block", Family::GnuRadio),
    proto("symbol_demap_qam16_block_lut", Family::GnuRadio),
    proto("symbol_demap_qam16_block_liquid", Family::OwnVsLiquid),
    proto("symbol_demap_qam64_block", Family::GnuRadio),
    proto("symbol_demap_qam64_block_lut", Family::GnuRadio),
    proto("symbol_demap_qam64_block_liquid", Family::OwnVsLiquid),
    proto("symbol_demap_qam256_block", Family::Own),
    proto("qam_mod_block", Family::GnuRadio),
    proto("qam_mod_block_liquid", Family::OwnVsLiquid),
    proto("qam_mod_qam256_block", Family::GnuRadio),
    proto("qam_mod_qam256_block_liquid", Family::OwnVsLiquid),
    proto("qam_demod_block", Family::GnuRadio),
    proto("psk_demod_block", Family::GnuRadio),
    proto("qam_demod_qam256_block", Family::Own),
    proto("qam_demod_search_block", Family::Own),
    proto("psk_mod_block", Family::GnuRadio),
    proto("psk_mod_block_liquid", Family::OwnVsLiquid),
    proto("symbol_map_block", Family::GnuRadio),
    proto("symbol_map_block_liquid", Family::OwnVsLiquid),
    proto("symbol_map_block_qpsk", Family::GnuRadio),
    proto("symbol_map_block_qpsk_liquid", Family::OwnVsLiquid),
    proto("symbol_map_block_qam64", Family::GnuRadio),
    proto("symbol_map_block_qam64_liquid", Family::OwnVsLiquid),
    proto("iq_offset_block", Family::Own),
    proto("qam_acquire_block", Family::Own),
    proto("qam_frame_encode_block", Family::Own),
    proto("qam_frame_decode_block", Family::Own),
    proto("pulse_shape_block", Family::GnuRadio),
    proto("pulse_match_block", Family::GnuRadio),
    proto("pulse_shape_block_liquid", Family::OwnVsLiquid),
    proto("pulse_match_block_liquid", Family::OwnVsLiquid),
    proto("frame_decode_four_block", Family::Own),
    spec("gauss_noise_c32", Family::LiquidDifferentWork),
    spec("gauss_noise_f32", Family::LiquidDifferentWork),
    spec("gauss_noise_q15", Family::Own),
    proto("noise_block", Family::Own),
    spec("gauss_noise_c32_scalar", Family::ScalarVsLiquid),
    spec("gauss_noise_f32_scalar", Family::ScalarVsLiquid),
    spec("gauss_noise_q15_scalar", Family::ScalarOwn),
    spec("gauss_noise_c32_fastnoise", Family::GaussNoiseFastnoise),
    spec("gauss_noise_f32_fastnoise", Family::GaussNoiseFastnoise),
    spec("gauss_noise_f32_ziggurat", Family::GaussNoiseZiggurat),
    spec("add", Family::Volk),
    spec("add_cq15", Family::Volk),
    spec("add_real", Family::Volk),
    spec("add_real_q15", Family::Volk),
    spec("mul", Family::VolkNoFma),
    spec("mul_cq15", Family::Own),
    spec("mul_real", Family::Volk),
    spec("mul_real_q15", Family::Own),
    spec("interleave", Family::Volk),
    spec("interleave_cq15", Family::Own),
    spec("deinterleave", Family::Volk),
    spec("deinterleave_cq15", Family::Volk),
    spec("add_scalar", Family::ScalarVsCmsis),
    spec("add_cq15_scalar", Family::ScalarVsCmsis),
    spec("add_real_scalar", Family::ScalarVsCmsis),
    spec("add_real_q15_scalar", Family::ScalarVsCmsis),
    spec("mul_scalar", Family::ScalarVsCmsis),
    // CMSIS-DSP's `arm_cmplx_mult_cmplx_q15` does less work (each product truncated to Q3.13, no
    // saturation, 16-bit sums), so the comparison is conservative. Tried instead:
    // CMSIS-DSP with `-fno-tree-vectorize`, a scalar opponent weaker than the vectorised one,
    // and CMSIS-DSP's loop with the arithmetic of our contract, which is our own code (R008).
    spec("mul_cq15_scalar", Family::ScalarVsCmsis),
    spec("mul_real_scalar", Family::ScalarVsCmsis),
    spec("mul_real_q15_scalar", Family::ScalarVsCmsis),
    spec("oscillate", Family::Own),
    spec("oscillate_cq15", Family::Own),
    spec("oscillate_scalar", Family::ScalarVsCmsis),
    spec("oscillate_cq15_scalar", Family::ScalarVsCmsis),
    spec("interleave_scalar", Family::ScalarVsVolkGeneric),
    spec("interleave_cq15_scalar", Family::ScalarVsVolkGeneric),
    spec("deinterleave_scalar", Family::ScalarVsVolkGeneric),
    spec("deinterleave_cq15_scalar", Family::ScalarVsVolkGeneric),
    fft("fft_64", Family::FftC32, 64),
    fft("fft_1024", Family::FftC32, 1024),
    fft("fft_4096", Family::FftC32, 4096),
    fft("fft_cq15_1024", Family::FftCq15, 1024),
    fft("fft_cq15_1024_default", Family::FftCq15, 1024),
    fft("fft_cq15_1024_full_scale", Family::FftCq15, 1024),
    fft("rfft_1024", Family::RealFft, 1024),
    fft("fft_64_scalar", Family::FftScalarVsCmsis, 64),
    fft("fft_1024_scalar", Family::FftScalarVsCmsis, 1024),
    fft("fft_4096_scalar", Family::FftScalarVsCmsis, 4096),
    fft("fft_cq15_1024_scalar", Family::FftCq15ScalarVsCmsis, 1024),
    fft(
        "fft_cq15_1024_default_scalar",
        Family::FftCq15ScalarVsCmsis,
        1024,
    ),
    fft("rfft_1024_scalar", Family::FftScalarVsCmsis, 1024),
    xcorr("xcorr_fft_n512", Family::XcorrLiquid, 10 * 386),
    xcorr("xcorr_fft_n4096", Family::XcorrLiquid, 3074),
    xcorr("xcorr_fft_n512_scalar", Family::ScalarVsLiquid, 10 * 386),
    xcorr("xcorr_fft_n4096_scalar", Family::ScalarVsLiquid, 3074),
    not_a_kernel(xcorr("correlate_block", Family::Own, 10 * 386)),
    // The scalar entries of the kernels without a SIMD path: our scalar
    // against itself, information; the pair of the SIMD entry for the R013 cycle gate. The
    // fused `ddc`, `duc` and `fm_demod` (`C32`) run against the composition of the proxy
    // opponents of their parts.
    spec("auto_notch_scalar", Family::ScalarOwn),
    spec("ddc_scalar", Family::ScalarVsCmsis),
    spec("ddc_cq15_scalar", Family::ScalarVsCmsis),
    spec("duc_scalar", Family::ScalarVsCmsis),
    spec("duc_cq15_scalar", Family::ScalarVsCmsis),
    spec("fm_demod_scalar", Family::ScalarVsVolkGeneric),
    spec("fm_demod_cq15_scalar", Family::ScalarOwn),
    spec("noise_blank_scalar", Family::ScalarOwn),
    spec("noise_blank_cq15_scalar", Family::ScalarOwn),
    spec("preemph_limit_scalar", Family::ScalarOwn),
    spec("preemph_limit_q15_scalar", Family::ScalarOwn),
    spec("preemph_limit_stereo_scalar", Family::ScalarOwn),
    spec("qam_soft_bits_qam16_scalar", Family::ScalarOwn),
    // The pairs of R013 for the three constellations whose SIMD entries had only the comparison
    // `sdrk scalar`: with them R013 judges the entries at `avx2-runtime` too.
    spec("qam_soft_bits_qpsk_scalar", Family::ScalarOwn),
    spec("qam_soft_bits_qam256_scalar", Family::ScalarOwn),
    spec("qam_soft_bits_qam1024_scalar", Family::ScalarOwn),
    spec("rds_shape_scalar", Family::ScalarOwn),
    spec("stereo_encode_scalar", Family::ScalarOwn),
    spec("stereo_encode_rds_scalar", Family::ScalarOwn),
    // The SIMD entries of the fused kernels: the chain as the facade runs it. The
    // `C32` chains against the composition of the judged opponents of their parts at the level
    // (VOLK as GNU Radio calls it for `ddc` and `duc`; for `fm_demod` the opponent of
    // `quad_demod` of the level, SLEEF at `sse2` and `sse4.2` and KFR at `avx512` and
    // `simd128`, then KFR's `iir` of `deemphasis`); the `CQ15` chains against our scalar, judged
    // by check B against the opponent of their `_scalar` entry where it is a library.
    spec("ddc", Family::Volk),
    spec("ddc_cq15", Family::Own),
    spec("duc", Family::Volk),
    spec("duc_cq15", Family::Own),
    spec("fm_demod", Family::Volk),
    spec("fm_demod_cq15", Family::Own),
    // The Viterbi decoder, per decoded bit over one block: `viterbi_k7n2` against VOLK's
    // K = 7, rate 1/2 decoder plus the traceback (its `generic` protokernel the opponent of the
    // scalar entry); `viterbi_k5n4` (TETRA) and `viterbi_k7n4` (DAB), which no library decodes
    // in one call, against our scalar (`info`).
    viterbi("viterbi_k5n4", Family::Own, 288),
    viterbi("viterbi_k7n2", Family::Volk, 512),
    viterbi("viterbi_k7n4", Family::Own, 774),
    viterbi("viterbi_k5n4_scalar", Family::ScalarOwn, 288),
    viterbi("viterbi_k7n2_scalar", Family::ScalarVsVolkGeneric, 512),
    viterbi("viterbi_k7n4_scalar", Family::ScalarOwn, 774),
    // The channel-coding blocks of DAB (96 kbit/s, EEP-3A), which no library has: the
    // depuncturer and the time deinterleaver per input soft bit, the decoder block per decoded
    // bit over one logical frame of 2304 bits (`info`).
    proto("depuncture_block", Family::Own),
    proto("bit_deinterleave_block", Family::Own),
    not_a_kernel(viterbi("viterbi_block", Family::Own, 2304)),
    // The OFDM receiver: `differential_detect` per output value, one step of 2048 lanes per call,
    // against VOLK's conjugate product of the step and the one before it as VOLK dispatches it
    // (KFR's where VOLK's code is below the level);
    // `moving_sum` (`f32`, `L` 2656) and `moving_sum_c32` (`L` 504) per output against GNU
    // Radio's moving average; the blocks with the numbers of DAB mode I (`info`), per input value.
    lane_step("differential_detect", Family::VolkNoFma),
    spec("moving_sum", Family::GnuRadio),
    spec("moving_sum_c32", Family::GnuRadio),
    proto("to_lanes_block", Family::Own),
    proto("subcarrier_demap_block", Family::Own),
    proto("ofdm_demod_block", Family::Own),
    // The synchronisation in tracking, per input sample, in calls of a sixteenth of a frame so that
    // the counted calls hold the analysis of one reference symbol (`info`).
    KernelSpec {
        samples: 12_288,
        ..proto("ofdm_sync_block", Family::Own)
    },
    lane_step("differential_detect_scalar", Family::ScalarVsVolkGeneric),
    spec("moving_sum_scalar", Family::ScalarVsGnuRadio),
    spec("moving_sum_c32_scalar", Family::ScalarVsGnuRadio),
    // The OFDM transmitter: `differential_encode` per output value, one step of 2048 lanes per
    // call, against VOLK's product of the step and the output step before it as VOLK dispatches it
    // (KFR's where VOLK's code is below the level); the blocks with the numbers of DAB mode I (`info`), per output
    // value, `from_lanes` without and with edges of 32 samples.
    lane_step("differential_encode", Family::VolkNoFma),
    proto("subcarrier_map_block", Family::Own),
    proto("from_lanes_block", Family::Own),
    proto("from_lanes_block_window32", Family::Own),
    proto("ofdm_mod_block", Family::Own),
    lane_step("differential_encode_scalar", Family::ScalarVsVolkGeneric),
    // The blocks that read spectrum frames (`info`), per input bin: four frames of 1024 bins
    // per run, which no library has.
    proto("spectrum_reduce_block", Family::Own),
    proto("spectrum_hold_block", Family::Own),
    proto("spectrum_smooth_block", Family::Own),
    // The blocks that measure spectrum frames (`info`), per input bin: four frames of 1024
    // bins per run, which no library has.
    proto("noise_floor_block", Family::Own),
    proto("emission_detect_block", Family::Own),
    // The signal statistics: `iq_moments` of 4096 samples per call, `C32` and `CQ15`, which no
    // library has (one pass over the sums of the components, the power moments, the extremes
    // and the counts), against our scalar; the scalar entries are the pairs of the R013 gate.
    spec("iq_moments", Family::Own),
    spec("iq_moments_cq15", Family::Own),
    spec("iq_moments_scalar", Family::ScalarOwn),
    spec("iq_moments_cq15_scalar", Family::ScalarOwn),
    // The block of the signal statistics (`info`), per input sample, which no library has.
    proto("signal_stats_block", Family::Own),
    // The interval classes of pulse trains (`info`), per input pair, and the histogram of a
    // real stream (`info`), per input sample, which no library has.
    proto("interval_stats_block", Family::Own),
    proto("histogram_block", Family::Own),
    // The burst detector (`info`), per input sample, which no library has.
    proto("burst_detect_block", Family::Own),
    // The estimators of signal analysis (`info`): the blind SNR, the symbol rate and the
    // carrier per input sample, the constellation per input symbol and per input lane value,
    // which no library has.
    proto("snr_estimate_blind_block", Family::Own),
    proto("symbol_rate_estimate_block", Family::Own),
    proto("carrier_estimate_block", Family::Own),
    proto("constellation_stats_block", Family::Own),
    proto("constellation_stats_lanes_block", Family::Own),
    // The blocks of signal analysis (`info`): the roll-off, the modulation and the cyclic
    // features per input sample, the cumulants per input symbol and per input lane value,
    // which no library has.
    proto("rolloff_estimate_block", Family::Own),
    proto("cumulants_block", Family::Own),
    proto("cumulants_lanes_block", Family::Own),
    proto("modulation_estimate_block", Family::Own),
    proto("cyclic_spectrum_block", Family::Own),
    proto("cyclic_spectrum_lag_block", Family::Own),
];

/// The CPU Intel SDE emulates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdeCpu {
    /// x86-64 with SSE2 and nothing above it (own CPUID definition).
    Sse2,
    /// x86-64-v2: up to SSE4.2 and POPCNT (own CPUID definition).
    Sse42,
    /// Sapphire Rapids (`-spr`).
    SapphireRapids,
}

/// Where the measurement binary of a level runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Runner {
    /// The host CPU (profiled with Valgrind callgrind).
    Host,
    /// Intel SDE with the CPU of the level.
    Sde(SdeCpu),
    /// QEMU user mode.
    Qemu,
    /// wasmtime.
    Wasmtime,
}

impl Runner {
    /// What it is, for the reports.
    #[must_use]
    pub fn describe(self) -> &'static str {
        match self {
            Runner::Host => "the host CPU",
            Runner::Sde(SdeCpu::Sse2) => "Intel SDE, CPUID of a strict SSE2 x86-64 CPU",
            Runner::Sde(SdeCpu::Sse42) => "Intel SDE, CPUID of an x86-64-v2 (SSE4.2) CPU",
            Runner::Sde(SdeCpu::SapphireRapids) => "Intel SDE -spr",
            Runner::Qemu => "qemu-aarch64",
            Runner::Wasmtime => "wasmtime",
        }
    }
}

/// What gives the execution counts per instruction for the simulated cycles of a level
/// (`cargo measure`, R001): the profiler of the runner of the level, in the environment the
/// binary of the level runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profiler {
    /// callgrind with `--dump-instr=yes --collect-jumps=yes`.
    Callgrind,
    /// Intel SDE `-dcfg` on the CPU of the level; on a level that runs on the host (the
    /// validation of the SDE path, `--cycle-counter sde`) on SDE's Haswell (`-hsw`, AVX2 and
    /// FMA).
    Sde,
    /// QEMU user mode with the plugin `tools/xtask/plugins/bbcount.c`.
    Qemu,
}

impl Profiler {
    /// The profiler of the runner of `plan`: callgrind on the host and on wasmtime (the
    /// `.cwasm` that Cranelift compiled ahead of time, [`crate::cranelift`]).
    #[must_use]
    pub fn of(plan: &LevelPlan) -> Option<Profiler> {
        match plan.runner {
            Runner::Host | Runner::Wasmtime => Some(Profiler::Callgrind),
            Runner::Sde(_) => Some(Profiler::Sde),
            Runner::Qemu => Some(Profiler::Qemu),
        }
    }

    /// The name in the command line (`--cycle-counter`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Profiler::Callgrind => "callgrind",
            Profiler::Sde => "sde",
            Profiler::Qemu => "qemu",
        }
    }

    /// The profiler called `name`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Profiler> {
        [Profiler::Callgrind, Profiler::Sde, Profiler::Qemu]
            .into_iter()
            .find(|p| p.name() == name)
    }

    /// What it is, for the report and the JSON (`block_counts`).
    #[must_use]
    pub fn describe(self, plan: &LevelPlan) -> String {
        match (self, plan.runner) {
            (Profiler::Callgrind, Runner::Wasmtime) => format!(
                "valgrind callgrind on wasmtime run of the module compiled ahead of time by Cranelift (wasmtime {}, {}), execution counts per instruction and taken jumps inside the calls into the module",
                crate::cranelift::WASMTIME_VERSION,
                crate::cranelift::translation()
            ),
            (Profiler::Callgrind, _) => {
                "valgrind callgrind, execution counts per instruction and taken jumps".to_string()
            }
            (Profiler::Sde, Runner::Sde(_)) => format!(
                "Intel SDE -dcfg, block and branch counts ({})",
                plan.runner.describe()
            ),
            (Profiler::Sde, _) => {
                "Intel SDE -dcfg -hsw, block and branch counts (validation of the SDE path)"
                    .to_string()
            }
            (Profiler::Qemu, _) => {
                "qemu-aarch64 with the bbcount plugin, translation-block and transfer counts"
                    .to_string()
            }
        }
    }
}

/// The `volk_config` of a level: which implementations VOLK's dispatcher takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolkPin {
    /// An empty `volk_config`: VOLK's default dispatch on the machine it selects.
    Default,
    /// The defaults of VOLK's `sse2_64_mmx` machine.
    Sse2,
    /// The defaults of VOLK's `sse4_2_64_mmx` machine.
    Sse42,
    /// Implementations that need no more than AVX2 and FMA (no AVX-512).
    Avx2,
    /// The defaults of VOLK's `neonv8` machine.
    Neon,
}

impl VolkPin {
    /// The `volk_config` text.
    #[must_use]
    pub const fn config(self) -> &'static str {
        match self {
            Self::Default => "",
            Self::Sse2 => VOLK_SSE2_CONFIG,
            Self::Sse42 => VOLK_SSE42_CONFIG,
            Self::Avx2 => VOLK_AVX2_CONFIG,
            Self::Neon => VOLK_NEON_CONFIG,
        }
    }
}

/// A level of a platform: how to build the binary, where it runs and what it is compared
/// with.
#[derive(Clone, Copy, Debug)]
pub struct LevelPlan {
    /// Platform name given to `--platform`.
    pub platform: &'static str,
    /// Level name (key of `limits.json`).
    pub level: &'static str,
    /// `cargo --target`, if cross-compiling.
    pub target: Option<&'static str>,
    /// `RUSTFLAGS`.
    pub rustflags: &'static str,
    /// Feature `std` of the kernels crate (run-time detection of the level).
    pub runtime_detect: bool,
    /// Where the binary runs.
    pub runner: Runner,
    /// The platform of the C references (`benches/refs/build.sh`).
    pub refs: &'static str,
    /// The VOLK implementations the dispatcher may choose.
    pub volk_pin: VolkPin,
    /// The judged comparison of the C32 FFT and the informational ones.
    pub fft_c32: (Reference, &'static [Reference]),
    /// The judged comparison of the real-input FFT and the informational ones.
    pub rfft: (Reference, &'static [Reference]),
    /// The judged comparison of the CQ15 FFT and the informational ones: `KissFFT` (scalar C)
    /// where no SIMD library has an int16 FFT of the level, Ne10's int16 NEON transform at
    /// `neon`.
    pub fft_cq15: (Reference, &'static [Reference]),
    /// KFR is built for this level and gates the f32 and C32 biquads; without it
    /// CMSIS-DSP does.
    pub kfr: bool,
    /// The fixed level whose build of ours the records of this level hold as information
    /// (`avx2-runtime`: `ours at avx2`, [`Reference::OwnLevel`]). The gate judges the level
    /// against the library of that level's record and the status that level has there.
    pub baseline: Option<&'static str>,
    /// What the level measures: the SIMD code of the level ([`LevelRole::Simd`]), or only the
    /// scalar entries on the microcontroller proxy or with the vectorizers off.
    pub role: LevelRole,
}

/// What a level measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelRole {
    /// The SIMD code of the level and the scalar entries next to it.
    Simd,
    /// The microcontroller proxy `scalar-a72`: AArch64 without the vectorizers and
    /// `--cfg sdrk_scalar_only`, simulated on `cortex-a72`, against the scalar opponents built as
    /// plain scalar C (`-O3 -fno-tree-vectorize`, `-march=armv8-a+nosimd`). Only the entries whose
    /// code is scalar ([`scalar_code`]) are measured. Its speed is measured and reported, judged
    /// only for the code that runs at every level (R009); the accuracy of the scalar
    /// entries against a foreign opponent is judged there (R026).
    Proxy,
    /// The gain of the vectorisation: the entries whose code is scalar, built with LLVM's
    /// loop and SLP vectorizers off, against the same entries in the build of the named level
    /// (cycles off / on, the ratio of the record).
    VectorizerOff(&'static str),
}

/// The flags that turn LLVM's loop and SLP vectorizers off (the levels of
/// [`LevelRole::VectorizerOff`] and the proxy).
pub const NO_VECTORIZER: &str =
    "-C llvm-args=-vectorize-loops=false -C llvm-args=-vectorize-slp=false";

const RUSTFFT: (Reference, &[Reference]) = (Reference::RustFft, &[]);
/// rustfft's real-input planner (`realfft`), our scalar as information.
const REALFFT: (Reference, &[Reference]) = (Reference::RustFft, &[Reference::Scalar]);

/// `KissFFT` (`FIXED_POINT=16`), the CQ15 FFT of the levels without a SIMD int16 FFT library.
const KISSFFT: (Reference, &[Reference]) = (Reference::KissFft, &[]);

/// All levels, in the order they run.
pub const PLANS: [LevelPlan; 10] = [
    LevelPlan {
        platform: "x86_64",
        level: "sse2",
        target: None,
        rustflags: "",
        runtime_detect: false,
        runner: Runner::Sde(SdeCpu::Sse2),
        refs: "x86_64",
        volk_pin: VolkPin::Sse2,
        // rustfft has no planner below SSE4.1, so on this CPU it is scalar. FFTW is
        // judged out of place, its usual use; in place it needs more passes.
        fft_c32: (
            Reference::Fftw,
            &[Reference::FftwInPlace, Reference::RustFft],
        ),
        // FFTW's real-input transform out of place, as the complex one.
        rfft: (Reference::Fftw, &[Reference::RustFft, Reference::Scalar]),
        fft_cq15: KISSFFT,
        kfr: true,
        baseline: None,
        role: LevelRole::Simd,
    },
    LevelPlan {
        platform: "x86_64",
        level: "sse4.2",
        target: None,
        rustflags: "-C target-cpu=x86-64-v2",
        runtime_detect: false,
        runner: Runner::Sde(SdeCpu::Sse42),
        refs: "x86_64",
        volk_pin: VolkPin::Sse42,
        fft_c32: RUSTFFT,
        // FFTW has no codelets between SSE2 and AVX, so its build for this level has the SSE2
        // codelets of `sse2` (compiled for `sse4.2`), and its real-input transform is the
        // stronger reference at this level.
        rfft: (Reference::Fftw, &[Reference::RustFft, Reference::Scalar]),
        fft_cq15: KISSFFT,
        kfr: true,
        baseline: None,
        role: LevelRole::Simd,
    },
    LevelPlan {
        platform: "x86_64",
        level: "avx2",
        target: None,
        rustflags: "-C target-cpu=x86-64-v3",
        runtime_detect: false,
        runner: Runner::Host,
        refs: "x86_64",
        volk_pin: VolkPin::Avx2,
        fft_c32: RUSTFFT,
        rfft: REALFFT,
        fft_cq15: KISSFFT,
        kfr: true,
        baseline: None,
        role: LevelRole::Simd,
    },
    LevelPlan {
        platform: "x86_64",
        level: "avx2-runtime",
        target: None,
        rustflags: "",
        runtime_detect: true,
        runner: Runner::Host,
        refs: "x86_64",
        volk_pin: VolkPin::Avx2,
        fft_c32: RUSTFFT,
        rfft: REALFFT,
        fft_cq15: KISSFFT,
        kfr: true,
        baseline: Some("avx2"),
        role: LevelRole::Simd,
    },
    LevelPlan {
        platform: "x86_64-avx512",
        level: "avx512",
        // An explicit target keeps `RUSTFLAGS` away from the build scripts, which run on the
        // host (without AVX-512) while the measurement binary runs under SDE.
        target: Some("x86_64-unknown-linux-gnu"),
        rustflags: "-C target-cpu=sapphirerapids",
        runtime_detect: false,
        runner: Runner::Sde(SdeCpu::SapphireRapids),
        refs: "x86_64",
        volk_pin: VolkPin::Default,
        fft_c32: RUSTFFT,
        rfft: REALFFT,
        fft_cq15: KISSFFT,
        kfr: true,
        baseline: None,
        role: LevelRole::Simd,
    },
    LevelPlan {
        platform: "aarch64",
        level: "neon",
        target: Some("aarch64-unknown-linux-gnu"),
        rustflags: "",
        runtime_detect: false,
        runner: Runner::Qemu,
        refs: "aarch64",
        volk_pin: VolkPin::Neon,
        fft_c32: (Reference::RustFft, &[Reference::Fftw]),
        rfft: (Reference::RustFft, &[Reference::Fftw, Reference::Scalar]),
        fft_cq15: (Reference::Ne10, &[Reference::KissFft]),
        kfr: true,
        baseline: None,
        role: LevelRole::Simd,
    },
    LevelPlan {
        platform: "wasm32",
        level: "simd128",
        target: Some("wasm32-wasip1"),
        rustflags: "-C target-feature=+simd128",
        runtime_detect: false,
        runner: Runner::Wasmtime,
        refs: "wasm32",
        volk_pin: VolkPin::Default,
        fft_c32: RUSTFFT,
        rfft: REALFFT,
        fft_cq15: KISSFFT,
        // KFR in its Emscripten configuration (sse41 over SIMD128, benches/refs/build.sh).
        kfr: true,
        baseline: None,
        role: LevelRole::Simd,
    },
    // The gain of the vectorisation at `avx2` and `neon` and the
    // microcontroller proxy. Only the entries whose code is scalar.
    LevelPlan {
        platform: "x86_64",
        level: "avx2-novec",
        target: None,
        rustflags: "-C target-cpu=x86-64-v3 -C llvm-args=-vectorize-loops=false -C llvm-args=-vectorize-slp=false",
        runtime_detect: false,
        runner: Runner::Host,
        refs: "x86_64",
        volk_pin: VolkPin::Avx2,
        fft_c32: RUSTFFT,
        rfft: REALFFT,
        fft_cq15: KISSFFT,
        kfr: true,
        baseline: None,
        role: LevelRole::VectorizerOff("avx2"),
    },
    LevelPlan {
        platform: "aarch64",
        level: "neon-novec",
        target: Some("aarch64-unknown-linux-gnu"),
        rustflags: "-C llvm-args=-vectorize-loops=false -C llvm-args=-vectorize-slp=false",
        runtime_detect: false,
        runner: Runner::Qemu,
        refs: "aarch64",
        volk_pin: VolkPin::Neon,
        fft_c32: (Reference::RustFft, &[Reference::Fftw]),
        rfft: (Reference::RustFft, &[Reference::Fftw, Reference::Scalar]),
        fft_cq15: (Reference::Ne10, &[Reference::KissFft]),
        kfr: true,
        baseline: None,
        role: LevelRole::VectorizerOff("neon"),
    },
    // AArch64 cannot drop the feature `neon` without the FPU (rustc builds soft float then), so
    // our side keeps the instruction set and turns the vectorizers off; the C opponents are
    // compiled with `-march=armv8-a+nosimd -fno-tree-vectorize`.
    LevelPlan {
        platform: "aarch64",
        level: "scalar-a72",
        target: Some("aarch64-unknown-linux-gnu"),
        rustflags: "--cfg sdrk_scalar_only -C llvm-args=-vectorize-loops=false -C llvm-args=-vectorize-slp=false",
        runtime_detect: false,
        runner: Runner::Qemu,
        refs: "aarch64-scalar",
        volk_pin: VolkPin::Default,
        // The SIMD entries are not measured here: the FFT comparisons of `neon`, unused.
        fft_c32: (Reference::RustFft, &[Reference::Fftw]),
        rfft: (Reference::RustFft, &[Reference::Fftw, Reference::Scalar]),
        fft_cq15: (Reference::Ne10, &[Reference::KissFft]),
        kfr: false,
        baseline: None,
        role: LevelRole::Proxy,
    },
];

/// The SIMD level a build is compiled for (R006): `Scalar` where only portable C runs
/// (whatever the compiler flags: auto-vectorization does not make a SIMD library), otherwise a
/// level of [`PLANS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    /// Portable or scalar code.
    Scalar,
    /// The SIMD code of a level (`sse2`, `sse4.2`, `avx2`, `avx512`, `neon`, `simd128`).
    Level(&'static str),
}

impl SimdLevel {
    /// The rank within the platform of the level: `scalar` 0, then `sse2` 1, `sse4.2` 2,
    /// `avx2` 3, `avx512` 4 on x86-64 and `neon` 1 on aarch64, `simd128` 1 on wasm32.
    #[must_use]
    pub fn rank(self) -> u8 {
        match self {
            SimdLevel::Scalar => 0,
            SimdLevel::Level("sse4.2") => 2,
            SimdLevel::Level("avx2" | "avx2-runtime") => 3,
            SimdLevel::Level("avx512") => 4,
            SimdLevel::Level(_) => 1,
        }
    }

    /// The name in the findings and the manifest of `benches/refs/build.sh`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Level(level) => level,
        }
    }
}

/// The entries whose measured side runs no SIMD code at any level: the protocol entries of
/// `sdrk-proto` (no backends, `proto` of the kernel table) that a scalar library judges, and `squelch` `C32`
/// (the SIMD backend has no squelch; ours runs the scalar at every level). A scalar library
/// is like with like for them. `the_scalar_entries_have_no_simd_backend` keeps the list
/// true.
pub const SCALAR_ENTRIES: [&str; 9] = [
    "squelch",
    "crc16_ccitt_false",
    "crc16_x25",
    "crc32",
    "crc24_adsb",
    "bit_scramble_block",
    "bit_descramble_block",
    "bit_scramble_in_place_block",
    "bit_descramble_in_place_block",
];

/// Whether the entry's measured code is scalar: a scalar entry, or an entry of
/// [`SCALAR_ENTRIES`] (no SIMD backend at any level).
#[must_use]
pub fn scalar_code(spec: &KernelSpec) -> bool {
    spec.family.is_scalar_entry() || SCALAR_ENTRIES.contains(&spec.name)
}

/// Whether `spec` is measured at `plan`'s level: [`Family::measured_at`], and at the levels
/// of the scalar code ([`LevelRole::Proxy`], [`LevelRole::VectorizerOff`]) every entry whose code is scalar
/// ([`scalar_code`]).
#[must_use]
pub fn measured(plan: &LevelPlan, spec: &KernelSpec) -> bool {
    if plan.role == LevelRole::Simd {
        spec.family.measured_at(plan)
    } else {
        scalar_code(spec)
    }
}

/// The level whose build of ours is the other side of `plan`'s records: the baseline
/// (`avx2-runtime`) or the level with the vectorizers on ([`LevelRole::VectorizerOff`]).
#[must_use]
pub fn own_build_level(plan: &LevelPlan) -> Option<&'static str> {
    match plan.role {
        LevelRole::VectorizerOff(base) => Some(base),
        LevelRole::Simd | LevelRole::Proxy => plan.baseline,
    }
}

/// Whether the records of `level` are information that no gate judges: the levels of
/// [`LevelRole::VectorizerOff`] (the gain of the vectorisation, a figure of the overview page).
/// The proxy ([`LevelRole::Proxy`]) is judged by the release gate, but only the code that runs at
/// every level is judged there; its other scalar entries are information, their accuracy
/// judged (R009, R026, `cycle_gate::scalar_information`).
#[must_use]
pub fn information_level(level: &str) -> bool {
    PLANS
        .iter()
        .any(|p| p.level == level && matches!(p.role, LevelRole::VectorizerOff(_)))
}

/// Whether `level` is the microcontroller proxy of [`PLANS`] ([`LevelRole::Proxy`], `scalar-a72`).
#[must_use]
pub fn proxy_level(level: &str) -> bool {
    PLANS
        .iter()
        .any(|p| p.level == level && p.role == LevelRole::Proxy)
}

/// Whether `level` is a level of [`PLANS`] that measures SIMD code ([`LevelRole::Simd`]): `sse2`
/// to `avx512`, `avx2-runtime`, `neon` and `simd128`.
#[must_use]
pub fn simd_level(level: &str) -> bool {
    PLANS
        .iter()
        .any(|p| p.level == level && p.role == LevelRole::Simd)
}

/// Whether `entry` is a scalar entry of [`KERNELS`] (`<kernel>_scalar`,
/// [`Family::is_scalar_entry`]); `false` for a name the table does not have.
#[must_use]
pub fn is_scalar_entry(entry: &str) -> bool {
    KERNELS
        .iter()
        .any(|s| s.name == entry && s.family.is_scalar_entry())
}

/// The SIMD level of the code that an entry measures at `plan`'s level: [`SimdLevel::Scalar`]
/// for a scalar entry and the entries of [`SCALAR_ENTRIES`], the level otherwise (at a level
/// with a baseline, `avx2-runtime`, the baseline level).
#[must_use]
pub fn measured_level(plan: &LevelPlan, spec: &KernelSpec) -> SimdLevel {
    if spec.family.is_scalar_entry() || SCALAR_ENTRIES.contains(&spec.name) {
        SimdLevel::Scalar
    } else {
        SimdLevel::Level(plan.baseline.unwrap_or(plan.level))
    }
}

/// The SIMD level that the build of `reference` used for `spec` at `plan`'s level is compiled
/// for (R006), as `benches/refs/build.sh` records it in the manifest of the references
/// (`simd_level` of every library): the level where the build is compiled for the level and
/// runs the library's SIMD code of that level (FFTW's codelets up to the level, VOLK's machine
/// of the level, liquid-dsp's dot product of the level, KFR's architecture of the level,
/// rustfft's planner of the CPU, Ne10's NEON transform), `scalar` where it runs portable C
/// (CMSIS-DSP's generic C, the GNU Radio loops, `KissFFT`, VOLK's `generic` protokernels,
/// liquid-dsp's portable dot product and its own FFT, libairspy's int16 converter,
/// `rand_distr`). `None` for our own code.
#[must_use]
pub fn reference_level(
    reference: Reference,
    plan: &LevelPlan,
    spec: &KernelSpec,
) -> Option<SimdLevel> {
    let level = SimdLevel::Level(plan.level);
    let wasm = plan.refs == "wasm32";
    // The proxy's references are built as plain scalar C (`benches/refs/build.sh
    // aarch64-scalar`: `-march=armv8-a+nosimd -fno-tree-vectorize`).
    if plan.role == LevelRole::Proxy {
        return match reference {
            Reference::Scalar | Reference::OwnLevel(_) | Reference::OwnKernel(_) => None,
            _ => Some(SimdLevel::Scalar),
        };
    }
    Some(match reference {
        Reference::Scalar | Reference::OwnLevel(_) | Reference::OwnKernel(_) => return None,
        // The protokernel without fused operations at `avx512` is VOLK's `u_avx` (the AVX code
        // of `avx2`, compiled for `avx512`): a lower level.
        Reference::VolkNoFma if plan.level == "avx512" => SimdLevel::Level("avx2"),
        // VOLK's machine of the level (the pinned `volk_config`); on wasm32 only the generic
        // protokernels. The protokernel without fused operations is compiled for the level. The
        // records refine VOLK per kernel by the protokernel that runs ([`volk_protokernel`],
        // `check_volk_protokernels`). SLEEF's vector extension of the level (sse2,
        // sse4, avx2, avx512f, advsimd).
        Reference::Volk | Reference::VolkNoFma | Reference::Sleef if !wasm => level,
        // rustfft has no planner below SSE4.1; elsewhere it runs its planner of the CPU.
        Reference::RustFft if plan.level != "sse2" => level,
        // FFTW per level on x86-64, the NEON codelets on aarch64; none on wasm32.
        Reference::Fftw | Reference::FftwInPlace | Reference::Kfr | Reference::Ne10 => level,
        // GNU Radio's equalizers call VOLK's dispatched dot products of the level.
        Reference::GnuRadio if spec.family == Family::OwnVsGnuRadioSimd && !wasm => level,
        // liquid-dsp's SIMD dot product of the level (SSE, AVX, AVX-512F, NEON; the real one
        // from SSE3, so the portable loop at `sse2`) with FFTW; on wasm32 the portable loop.
        Reference::Liquid
            if !wasm
                && matches!(
                    spec.family,
                    Family::HalfbandLiquid
                        | Family::HilbertLiquid
                        | Family::ChannelizeLiquid
                        | Family::XcorrLiquid
                        | Family::OwnVsLiquid
                )
                && !(plan.level == "sse2"
                    && (spec.family == Family::HilbertLiquid
                        || spec.name == "halfband_decimate_real")) =>
        {
            level
        }
        // libairspy's SSE2 float converter (x86-64 only).
        Reference::Libairspy
            if spec.family == Family::HilbertAirspy && plan.platform.starts_with("x86_64") =>
        {
            SimdLevel::Level("sse2")
        }
        Reference::Volk
        | Reference::VolkNoFma
        | Reference::VolkGeneric
        | Reference::GnuRadio
        | Reference::RustFft
        | Reference::KissFft
        | Reference::Cmsis
        | Reference::Liquid
        | Reference::Libairspy
        | Reference::RandDistr
        | Reference::Sleef => SimdLevel::Scalar,
    })
}

/// The entries whose work KFR's element-wise expressions do (`benches/refs/kfr-ops.cpp`): at
/// `simd128` KFR in its Emscripten configuration (`sse41` over Emscripten's SSE headers written
/// with SIMD128, as for `biquad`) is their judged comparison, and VOLK's wasm32 build, which has
/// only its `generic` protokernels, or our scalar where VOLK's wasm32 build lacks the
/// function, is information. The float-to-integer conversions (`convert_out_*`) are not in
/// the list: Emscripten's SSE headers convert floats to integers one lane at a time, so KFR's
/// conversion is no SIMD reference of the level; for the same reason `mag_q15` is not (KFR's
/// `int16_t` magnitude rounds a `float` to `int32_t`); `rotate` and the FIR entries have no
/// element-wise expression of KFR. `scramble_c32_b1`, `scramble_c32_b2`, `scramble_c32_b8`
/// (the lookup with KFR's complex and complex-by-real products) and `quad_demod` (KFR's `carg` of
/// the conjugate product) are in it: KFR is the SIMD opponent of the level, so VOLK's
/// `generic` build no longer judges them as an unequal comparison (R007). `fm_demod` is in
/// it: its composed opponent is that of its parts, KFR's `carg` of `quad_demod`, then KFR's
/// `iir` of `deemphasis` (the opponent of `deemphasis` at every level).
pub const KFR_AT_SIMD128: [&str; 31] = [
    "convert_cs8",
    "convert_cs16",
    "convert_cu8",
    "convert_real_rs16",
    "convert_cq15_cs8",
    "convert_cq15_cu8",
    "add",
    "add_cq15",
    "add_real",
    "add_real_q15",
    "mul",
    "mul_real",
    "scale",
    "window",
    "dot",
    "dot_real",
    "dot_complex",
    "mag_sq",
    "mag",
    "interleave",
    "deinterleave",
    "deinterleave_cq15",
    "stereo_matrix",
    "power_db",
    "scramble_c32_b1",
    "scramble_c32_b2",
    "scramble_c32_b8",
    "quad_demod",
    "fm_demod",
    "differential_detect",
    "differential_encode",
];

/// The judged comparison of a kernel on a level and the informational ones.
#[must_use]
pub fn comparisons(plan: &LevelPlan, spec: &KernelSpec) -> (Reference, Vec<Reference>) {
    if let Some(level) = own_build_level(plan) {
        return (Reference::OwnLevel(level), Vec::new());
    }
    if plan.refs == "wasm32" && KFR_AT_SIMD128.contains(&spec.name) {
        // What was judged before (VOLK's generic build, or our scalar where VOLK's wasm32
        // build lacks the function) stays as information.
        let (before, mut extras) = family_comparisons(plan, spec);
        extras.insert(0, before);
        extras.dedup();
        return (Reference::Kfr, extras);
    }
    let (gate, mut extras) = family_comparisons(plan, spec);
    if let Some(own) = spec.own {
        extras.push(Reference::OwnKernel(own));
    }
    (gate, extras)
}

/// The comparison that judges `spec` at `plan`'s level, and the entry whose records hold its
/// cycles (check B, R007): the judged comparison of [`comparisons`] and `spec` itself, except
/// for a SIMD entry whose judged comparison is our own scalar while its `<kernel>_scalar` entry
/// at the level is judged against a foreign library. There that library judges the SIMD entry
/// too, with the figures of the `_scalar` entry's record: the measurement binary of the level
/// runs the same opponent code on the same workload for both entries (the SIMD entry's record
/// keeps its comparison with our scalar, the side of R013). A level with a baseline is not
/// resolved here: its entries are judged through the baseline level.
#[must_use]
pub fn judged_comparison(plan: &LevelPlan, spec: &KernelSpec) -> (Reference, KernelSpec) {
    let (gate, _) = comparisons(plan, spec);
    if gate != Reference::Scalar || spec.family.is_scalar_entry() {
        return (gate, *spec);
    }
    let scalar = format!("{}_scalar", spec.name);
    KERNELS
        .iter()
        .find(|s| s.name == scalar && s.family.is_scalar_entry() && measured(plan, s))
        .map(|s| (comparisons(plan, s).0, *s))
        .filter(|(lib, _)| lib.kind() == ComparisonKind::Library)
        .unwrap_or((gate, *spec))
}

/// The entries whose VOLK function runs a `generic` protokernel in VOLK's machine of `sse2`
/// (`VOLK_SSE2_CONFIG`: the int8 conversions start at SSE4.1, the complex product and the complex
/// dot product at SSE3, the base-2 logarithm at SSE4.1): at `sse2` KFR's element-wise expressions
/// compiled for the level (`benches/refs/kfr-ops.cpp`) are the judged comparison and VOLK is
/// information (the maintainer's decision; `dot_complex` by the library audit; `scramble_c32_b2`
/// and `scramble_c32_b8`, the same product after its lookup, by R006).
pub const KFR_AT_SSE2: [&str; 11] = [
    "convert_cs8",
    "convert_cu8",
    "convert_cq15_cs8",
    "convert_cq15_cu8",
    "mul",
    "power_db",
    "dot_complex",
    "scramble_c32_b2",
    "scramble_c32_b8",
    "differential_detect",
    "differential_encode",
];

/// The entries whose VOLK functions run a protokernel below `avx512` in VOLK's machine of the
/// level ([`VOLK_AVX512_DISPATCH`]: the best of `volk_32fc_x2_add_32fc`,
/// `volk_32f_x2_interleave_32fc`, `volk_32fc_magnitude_squared_32f`,
/// `volk_32fc_x2_multiply_32fc`, `volk_32fc_32f_multiply_32fc`, `volk_32f_s32f_multiply_32f`,
/// `volk_32f_s32f_add_32f`, `volk_16ic_deinterleave_16i_x2`, `volk_16ic_magnitude_16i`,
/// `volk_32fc_x2_dot_prod_32fc`, `volk_32fc_x2_multiply_conjugate_32fc` and
/// `volk_32f_s32f_x2_convert_8u` is AVX or AVX2; the AVX-512BW protokernels of
/// `volk_8i_convert_16i` and `volk_16i_x2_add_saturated_16i` are in no machine of VOLK 3.3.0), or
/// whose comparison is VOLK's `u_avx` protokernel without FMA: at `avx512` KFR's element-wise
/// expressions compiled for the level are the judged comparison, VOLK information (the
/// maintainer's order of 2026-11-24). `convert_out_cu8` and `convert_out_real_ru8` are
/// not in it: VOLK's AVX2 protokernel is judged for them ([`VOLK_BELOW_LEVEL_JUDGED`]).
/// `fm_demod` is in it: the composition of the opponents of its parts, KFR's `carg` of
/// `quad_demod` (VOLK's conjugate product is AVX at `avx512`), then KFR's `iir` of `deemphasis`.
pub const KFR_AT_AVX512: [&str; 21] = [
    "add",
    "add_cq15",
    "add_real_q15",
    "convert_cq15_cs8",
    "convert_cq15_cu8",
    "deinterleave_cq15",
    "differential_detect",
    "differential_encode",
    "dot_complex",
    "fm_demod",
    "interleave",
    "mag_q15",
    "mag_sq",
    "mul",
    "quad_demod",
    "scale",
    "scramble_c32_b1",
    "scramble_c32_b2",
    "scramble_c32_b8",
    "stereo_matrix",
    "window",
];

/// The entries and levels whose judged comparison is VOLK although VOLK's machine of the level
/// runs a protokernel of a lower SIMD level (`a_avx2_fma` of `volk_32f_s32f_x2_convert_8u` at
/// `avx512`): the maintainer's decision, a stated, narrow exception to R006,
/// because VOLK's AVX2 code is the faster opponent (KFR's same-work expression, 10 to 25 times
/// slower, is information). Like every judged comparison below the level the entries carry the
/// mark `unequal` in `benches/limits.json`, which `check_volk_protokernels` requires (R007).
pub const VOLK_BELOW_LEVEL_JUDGED: [(&str, &str); 2] = [
    ("convert_out_cu8", "avx512"),
    ("convert_out_real_ru8", "avx512"),
];

/// The comparisons of the library audit (R006)
/// that the families of the entries do not give:
///
/// - the `convert_out` scalars: VOLK's `generic` protokernels of the conversions (clamp, then
///   `rintf`, the rounding of ours), CMSIS-DSP's truncating conversions as information;
/// - `resample_scalar`, `resample_real_scalar`: liquid-dsp's `rresamp_crcf` /
///   `rresamp_rrrf` with the portable dot product, CMSIS-DSP's interpolator as
///   information;
/// - `quad_demod_scalar`: VOLK's `generic` conjugate product and `atan2f` of libm, GNU
///   Radio's `quadrature_demod_cf` (`fast_atan2f`) and CMSIS-DSP as information;
/// - `dc_block`, `dc_block_real`, `deemphasis` and `interleave_cq15` at every level (KFR is
///   built for each, on wasm32 in its Emscripten configuration): KFR's one-section `iir` and
///   KFR's 16-bit `make_complex`, our scalar as information;
/// - `stereo_matrix_cq15`: KFR's `satadd` / `satsub` composition as information (it saturates
///   `2 d` before the sum, ours the exact `s +- 2 d` once: other bits);
/// - `power_db` at `sse4.2`, `avx2`, `avx512` and `neon`, `quad_demod` at `sse2` and `sse4.2`
///   and `oscillate` at every level but `simd128`: SLEEF's `_u10` functions of the level,
///   VOLK (or our scalar for `oscillate`) as information; `fm_demod` at `sse2` and `sse4.2`:
///   the composition of the opponents of its parts, that of `quad_demod` with SLEEF's
///   `atan2f_u10`, then KFR's `iir`, VOLK's composition as information;
///
/// and the same-work comparisons (the maintainer's rule:
/// where the library does less work, a library or a composition that does the same work is
/// judged and the other is information):
///
/// - `am_mod_scalar`: the CMSIS-DSP composition `arm_clip_f32`, `arm_scale_f32`,
///   `arm_offset_f32` and the carrier product (the clamp and the carrier product of the
///   contract; a NaN passes its clip), liquid-dsp's `ampmodem` (no clamp, no carrier product, no
///   NaN rule) as information;
/// - `convert_out_cu8`, `convert_out_real_ru8` at `sse2`, `sse4.2`, `avx2` and `neon`: VOLK's
///   `volk_32f_s32f_x2_convert_8u` of the level, the stronger opponent, although it does less
///   work (NaN as 255, the `f32` formula), with the extra work of ours stated in the `contract_trade`
///   or the open issue of the entry; KFR's expression of the contract (`NaN` as 0 by a select,
///   the `f64` formula `rint(x 128 + 127.5)`, clamped; 10 to 25 times slower, it stores byte by
///   byte) as information. At `avx512`
///   VOLK's machine runs its AVX2 protokernel, a lower level, which R006 does not judge; the
///   maintainer's decision makes it the judged opponent there all the same, a
///   stated exception to R006 for these two entries only ([`VOLK_BELOW_LEVEL_JUDGED`]).
fn audit_comparisons(plan: &LevelPlan, spec: &KernelSpec) -> Option<(Reference, Vec<Reference>)> {
    let wasm = plan.refs == "wasm32";
    Some(match spec.name {
        "convert_out_cs16_scalar"
        | "convert_out_cs8_scalar"
        | "convert_out_cu8_scalar"
        | "convert_out_real_rs16_scalar"
        | "convert_out_real_rs8_scalar"
        | "convert_out_real_ru8_scalar" => (Reference::VolkGeneric, vec![Reference::Cmsis]),
        "resample_scalar" | "resample_real_scalar" => (Reference::Liquid, vec![Reference::Cmsis]),
        "quad_demod_scalar" => (
            Reference::VolkGeneric,
            vec![Reference::GnuRadio, Reference::Cmsis],
        ),
        "dc_block" | "dc_block_real" | "deemphasis" | "interleave_cq15" => {
            (Reference::Kfr, vec![Reference::Scalar])
        }
        "stereo_matrix_cq15" => (Reference::Scalar, vec![Reference::Cmsis, Reference::Kfr]),
        "power_db" if matches!(plan.level, "sse4.2" | "avx2" | "avx512" | "neon") => {
            (Reference::Sleef, vec![Reference::Volk])
        }
        "quad_demod" | "fm_demod" if matches!(plan.level, "sse2" | "sse4.2") => {
            (Reference::Sleef, vec![Reference::Volk])
        }
        "oscillate" if !wasm => (Reference::Sleef, vec![Reference::Scalar]),
        "am_mod_scalar" => (Reference::Cmsis, vec![Reference::Liquid]),
        "convert_out_cu8" | "convert_out_real_ru8" if !wasm => {
            (Reference::Volk, vec![Reference::Kfr])
        }
        _ => return None,
    })
}

fn family_comparisons(plan: &LevelPlan, spec: &KernelSpec) -> (Reference, Vec<Reference>) {
    let kfr_level = (plan.level == "sse2" && KFR_AT_SSE2.contains(&spec.name))
        || (plan.level == "avx512" && KFR_AT_AVX512.contains(&spec.name));
    if kfr_level && plan.baseline.is_none() {
        let mut extras = vec![Reference::Volk];
        if plan.level == "avx512"
            && matches!(spec.family, Family::VolkNoFma | Family::VolkNoFmaGate)
        {
            extras.push(Reference::VolkNoFma);
        }
        if spec.family == Family::VolkAndOwn {
            extras.push(Reference::Scalar);
        }
        return (Reference::Kfr, extras);
    }
    if let Some(c) = audit_comparisons(plan, spec) {
        return c;
    }
    match spec.family {
        Family::VolkNative | Family::OwnVsGnuRadioSimd if plan.refs == "wasm32" => {
            (Reference::Scalar, Vec::new())
        }
        Family::VolkNoFma if matches!(plan.level, "avx2" | "avx512" | "neon") => {
            (Reference::Volk, vec![Reference::VolkNoFma])
        }
        Family::VolkNoFmaGate if matches!(plan.level, "avx2" | "avx512" | "neon") => {
            (Reference::VolkNoFma, vec![Reference::Volk])
        }
        Family::Volk
        | Family::VolkAndOwn
        | Family::VolkNative
        | Family::VolkNoFma
        | Family::VolkNoFmaGate => {
            let extras = if spec.family == Family::VolkAndOwn {
                vec![Reference::Scalar]
            } else {
                Vec::new()
            };
            (Reference::Volk, extras)
        }
        Family::GnuRadio | Family::OwnVsGnuRadioSimd => {
            (Reference::GnuRadio, vec![Reference::Scalar])
        }
        Family::OwnVsLiquid => (Reference::Liquid, vec![Reference::Scalar]),
        Family::FftC32 => (plan.fft_c32.0, plan.fft_c32.1.to_vec()),
        Family::FftCq15 => (plan.fft_cq15.0, plan.fft_cq15.1.to_vec()),
        Family::RealFft => (plan.rfft.0, plan.rfft.1.to_vec()),
        Family::Own | Family::Workload | Family::ScalarOwn => (Reference::Scalar, Vec::new()),
        Family::Kfr if plan.kfr => (Reference::Kfr, vec![Reference::Cmsis]),
        // Without KFR at the level, CMSIS-DSP gates, as it does for a scalar entry.
        Family::Kfr | Family::ScalarVsCmsis | Family::FftScalarVsCmsis => {
            (Reference::Cmsis, Vec::new())
        }
        Family::FftCq15ScalarVsCmsis => (Reference::Cmsis, vec![Reference::KissFft]),
        Family::ScalarVsVolkGeneric => (Reference::VolkGeneric, Vec::new()),
        Family::Q15Own => (Reference::Scalar, vec![Reference::Cmsis]),
        Family::ScalarVsGnuRadio => (Reference::GnuRadio, vec![Reference::Cmsis]),
        // libairspy's SSE2 converter is the second gate at the level it is written for: the
        // entry `real_to_complex_airspy`.
        Family::ScalarVsLiquid | Family::HalfbandLiquid | Family::HilbertLiquid => {
            (Reference::Liquid, Vec::new())
        }
        Family::ChannelizeLiquid | Family::XcorrLiquid | Family::LiquidDifferentWork => {
            (Reference::Liquid, vec![Reference::Scalar])
        }
        Family::GaussNoiseFastnoise | Family::ScrambleDvbs2 => (Reference::GnuRadio, Vec::new()),
        Family::GaussNoiseZiggurat => (Reference::RandDistr, Vec::new()),
        Family::ScrambleCmsis => (Reference::Cmsis, vec![Reference::Scalar]),
        Family::HilbertAirspyQ15 => (Reference::Libairspy, vec![Reference::Scalar]),
        Family::ScalarHilbert => (Reference::Liquid, vec![Reference::Libairspy]),
        Family::HilbertAirspy | Family::ScalarVsAirspy => (Reference::Libairspy, Vec::new()),
    }
}

/// The defaults of VOLK 3.3's `sse2_64_mmx` machine for the level `sse2` (the strict SSE2 CPU
/// of SDE selects that machine). VOLK has no SSE2 implementation of `rotator2`, `atan2`,
/// `multiply_conjugate`, `8i_s32f_convert_32f` and `8i_convert_16i`: their portable `generic`
/// code remains. The compiler vectorizes that of the two conversions with SSE2, a fair reference; `rotator2` and
/// `atan2` have no SSE implementation at all and their `generic` code is scalar, so those entries
/// are `info`. `volk_32fc_x2_dot_prod_32fc` starts at SSE3, so its scalar `generic` code
/// remains as well, and `dot_complex` is `info` at this level.
const VOLK_SSE2_CONFIG: &str = "\
volk_8i_s32f_convert_32f generic generic
volk_16i_s32f_convert_32f a_sse u_sse
volk_8i_convert_16i generic generic
volk_32f_s32f_convert_16i a_sse2 u_sse2
volk_32f_s32f_convert_8i a_sse2 u_sse2
volk_32f_s32f_x2_convert_8u a_sse2 u_sse2
volk_32fc_s32fc_x2_rotator2_32fc generic generic
volk_32fc_32f_dot_prod_32fc a_sse u_sse
volk_32fc_magnitude_squared_32f a_sse u_sse
volk_32fc_magnitude_32f a_sse u_sse
volk_16ic_magnitude_16i a_sse generic
volk_32fc_x2_multiply_conjugate_32fc generic generic
volk_32fc_s32f_atan2_32f generic generic
volk_32fc_32f_multiply_32fc a_sse generic
volk_32f_log2_32f generic generic
volk_32f_s32f_multiply_32f a_sse u_sse
volk_32f_s32f_add_32f a_sse u_sse
volk_32f_x2_dot_prod_32f a_sse u_sse
volk_32fc_x2_dot_prod_32fc generic generic
volk_32fc_x2_conjugate_dot_prod_32fc generic generic
volk_32fc_deinterleave_32f_x2 a_sse generic
volk_32f_x2_add_32f a_sse u_sse
volk_32f_x2_subtract_32f a_sse generic
volk_32f_x2_interleave_32fc a_sse generic
volk_32fc_x2_add_32fc a_sse u_sse
volk_32f_x2_multiply_32f a_sse u_sse
volk_32fc_x2_multiply_32fc generic generic
volk_16i_x2_add_saturated_16i a_sse2 u_sse2
volk_16ic_deinterleave_16i_x2 a_sse2 generic
volk_8u_x4_conv_k7_r2_8u generic generic
";

/// The defaults of VOLK 3.3's `sse4_2_64_mmx` machine for the level `sse4.2`.
const VOLK_SSE42_CONFIG: &str = "\
volk_8i_s32f_convert_32f a_sse4_1 u_sse4_1
volk_16i_s32f_convert_32f a_sse4_1 u_sse4_1
volk_8i_convert_16i a_sse4_1 u_sse4_1
volk_32f_s32f_convert_16i a_sse2 u_sse2
volk_32f_s32f_convert_8i a_sse2 u_sse2
volk_32f_s32f_x2_convert_8u a_sse2 u_sse2
volk_32fc_s32fc_x2_rotator2_32fc generic generic
volk_32fc_32f_dot_prod_32fc a_sse u_sse
volk_32fc_magnitude_squared_32f a_sse3 u_sse3
volk_32fc_magnitude_32f a_sse3 u_sse3
volk_16ic_magnitude_16i a_sse3 generic
volk_32fc_x2_multiply_conjugate_32fc a_sse3 u_sse3
volk_32fc_s32f_atan2_32f generic generic
volk_32fc_32f_multiply_32fc a_sse generic
volk_32f_log2_32f a_sse4_1 u_sse4_1
volk_32f_s32f_multiply_32f a_sse u_sse
volk_32f_s32f_add_32f a_sse u_sse
volk_32f_x2_dot_prod_32f a_sse4_1 u_sse4_1
volk_32fc_x2_dot_prod_32fc a_sse3 u_sse3
volk_32fc_x2_conjugate_dot_prod_32fc a_sse3 u_sse3
volk_32fc_deinterleave_32f_x2 a_sse generic
volk_32f_x2_add_32f a_sse u_sse
volk_32f_x2_subtract_32f a_sse generic
volk_32f_x2_interleave_32fc a_sse generic
volk_32fc_x2_add_32fc a_sse u_sse
volk_32f_x2_multiply_32f a_sse u_sse
volk_32fc_x2_multiply_32fc a_sse3 u_sse3
volk_16i_x2_add_saturated_16i a_sse2 u_sse2
volk_16ic_deinterleave_16i_x2 a_ssse3 generic
volk_8u_x4_conv_k7_r2_8u spiral spiral
";

/// The VOLK implementations that need no more than AVX2 and FMA, for the levels `avx2` and
/// `avx2-runtime`. Without this, a runner with AVX-512 makes VOLK dispatch to its AVX-512
/// implementations (`rotator2`, `atan2`, `dot_prod`, the conversions have them) and the AVX2
/// build of our kernels would be compared with a different instruction set than on a machine
/// without AVX-512.
const VOLK_AVX2_CONFIG: &str = "\
volk_8i_s32f_convert_32f a_avx2 u_avx2
volk_16i_s32f_convert_32f a_avx2 u_avx2
volk_8i_convert_16i a_avx2 u_avx2
volk_32f_s32f_convert_16i a_avx2 u_avx2
volk_32f_s32f_convert_8i a_avx2 u_avx2
volk_32f_s32f_x2_convert_8u a_avx2_fma u_avx2_fma
volk_32fc_s32fc_x2_rotator2_32fc a_avx u_avx
volk_32fc_32f_dot_prod_32fc a_avx2_fma u_avx2_fma
volk_32fc_magnitude_squared_32f a_avx u_avx
volk_32fc_magnitude_32f a_avx u_avx
volk_16ic_magnitude_16i a_avx2 u_avx2
volk_32fc_x2_multiply_conjugate_32fc a_avx u_avx
volk_32fc_s32f_atan2_32f a_avx2_fma u_avx2_fma
volk_32fc_32f_multiply_32fc a_avx generic
volk_32f_log2_32f a_avx2_fma u_avx2_fma
volk_32f_s32f_multiply_32f a_avx u_avx
volk_32f_s32f_add_32f a_avx u_avx
volk_32f_x2_dot_prod_32f a_avx2_fma u_avx2_fma
volk_32fc_x2_dot_prod_32fc a_avx_fma u_avx_fma
volk_32fc_x2_conjugate_dot_prod_32fc a_avx u_avx
volk_32fc_deinterleave_32f_x2 a_avx u_avx
volk_32f_x2_add_32f a_avx u_avx
volk_32f_x2_subtract_32f a_avx u_avx
volk_32f_x2_interleave_32fc a_avx u_avx
volk_32fc_x2_add_32fc a_avx u_avx
volk_32f_x2_multiply_32f a_avx u_avx
volk_32fc_x2_multiply_32fc a_avx2_fma u_avx2_fma
volk_16i_x2_add_saturated_16i a_avx2 u_avx2
volk_16ic_deinterleave_16i_x2 a_avx2 u_avx2
volk_8u_x4_conv_k7_r2_8u avx2 avx2
";

/// The default dispatch of VOLK 3.3's `neonv8` machine (what QEMU's CPU selects), pinned so
/// that a change of the machine or of VOLK's ranking shows up as a missing implementation
/// instead of a silently different reference. The aligned dot product of the FIR family
/// is `a_neon`: `neonv8` needs no alignment, and the aligned entry point prefers aligned
/// implementations.
const VOLK_NEON_CONFIG: &str = "\
volk_8i_s32f_convert_32f neonv8 neonv8
volk_16i_s32f_convert_32f neonv8 neonv8
volk_8i_convert_16i neon neon
volk_32f_s32f_convert_16i neonv8 neonv8
volk_32f_s32f_convert_8i neonv8 neonv8
volk_32f_s32f_x2_convert_8u neonv8 neonv8
volk_32fc_s32fc_x2_rotator2_32fc neon neon
volk_32fc_32f_dot_prod_32fc a_neon neonv8
volk_32fc_magnitude_squared_32f neonv8 neonv8
volk_32fc_magnitude_32f neonv8 neonv8
volk_16ic_magnitude_16i neonv8 neonv8
volk_32fc_x2_multiply_conjugate_32fc neonv8 neonv8
volk_32fc_s32f_atan2_32f neonv8 neonv8
volk_32fc_32f_multiply_32fc neonv8 neonv8
volk_32f_log2_32f neonv8 neonv8
volk_32f_s32f_multiply_32f neonv8 neonv8
volk_32f_s32f_add_32f neonv8 neonv8
volk_32f_x2_dot_prod_32f neonv8 neonv8
volk_32fc_x2_dot_prod_32fc neonv8 neonv8
volk_32fc_x2_conjugate_dot_prod_32fc neonv8 neonv8
volk_32fc_deinterleave_32f_x2 neonv8 neonv8
volk_32f_x2_add_32f neonv8 neonv8
volk_32f_x2_subtract_32f neonv8 neonv8
volk_32f_x2_interleave_32fc neonv8 neonv8
volk_32fc_x2_add_32fc neonv8 neonv8
volk_32f_x2_multiply_32f neonv8 neonv8
volk_32fc_x2_multiply_32fc neonv8 neonv8
volk_16i_x2_add_saturated_16i neonv8 neonv8
volk_16ic_deinterleave_16i_x2 neonv8 neonv8
volk_8u_x4_conv_k7_r2_8u neonspiral neonspiral
";

/// The default dispatch of VOLK 3.3.0 at `avx512` (no `volk_config`): SDE's Sapphire Rapids CPU
/// selects the `avx512dq` machine (`generic`, `sse` ... `sse4_2`, `avx`, `fma`, `avx2`,
/// `avx512f`, `avx512dq`; no `avx512bw`, which no machine of VOLK 3.3.0 has, and no ORC in the
/// build), and `volk_rank_archs` takes the implementation with the largest requirement mask, the
/// aligned one where one exists. Derived from the protokernels of the pinned release:
/// twelve functions have nothing above AVX or AVX2 (`volk_32fc_x2_add_32fc`,
/// `volk_32f_x2_interleave_32fc`, `volk_32fc_magnitude_squared_32f`, `volk_32fc_x2_multiply_32fc`,
/// `volk_32fc_32f_multiply_32fc`, `volk_32f_s32f_multiply_32f`, `volk_32f_s32f_add_32f`,
/// `volk_16ic_deinterleave_16i_x2`, `volk_16ic_magnitude_16i`, `volk_32fc_x2_dot_prod_32fc`,
/// `volk_32fc_x2_multiply_conjugate_32fc`, `volk_32f_s32f_x2_convert_8u`), and the AVX-512BW
/// protokernels of `volk_8i_convert_16i` and `volk_16i_x2_add_saturated_16i` are compiled into no
/// machine, so those two run their AVX2 protokernels as well.
pub const VOLK_AVX512_DISPATCH: &str = "\
volk_8i_s32f_convert_32f a_avx512 u_avx512
volk_16i_s32f_convert_32f a_avx512 u_avx512
volk_8i_convert_16i a_avx2 u_avx2
volk_32f_s32f_convert_16i a_avx512 u_avx512
volk_32f_s32f_convert_8i a_avx512 u_avx512
volk_32f_s32f_x2_convert_8u a_avx2_fma u_avx2_fma
volk_32fc_s32fc_x2_rotator2_32fc a_avx512f u_avx512f
volk_32fc_32f_dot_prod_32fc a_avx512f u_avx512f
volk_32fc_magnitude_squared_32f a_avx u_avx
volk_32fc_magnitude_32f a_avx512f u_avx512f
volk_16ic_magnitude_16i a_avx2 u_avx2
volk_32fc_x2_multiply_conjugate_32fc a_avx u_avx
volk_32fc_s32f_atan2_32f a_avx512dq u_avx512dq
volk_32fc_32f_multiply_32fc a_avx generic
volk_32f_log2_32f a_avx512dq u_avx512dq
volk_32f_s32f_multiply_32f a_avx u_avx
volk_32f_s32f_add_32f a_avx u_avx
volk_32f_x2_dot_prod_32f a_avx512f u_avx512f
volk_32fc_x2_dot_prod_32fc a_avx_fma u_avx_fma
volk_32fc_x2_conjugate_dot_prod_32fc a_avx512dq u_avx512dq
volk_32fc_deinterleave_32f_x2 a_avx512f u_avx512f
volk_32f_x2_add_32f a_avx512f u_avx512f
volk_32f_x2_subtract_32f a_avx512f u_avx512f
volk_32f_x2_interleave_32fc a_avx u_avx
volk_32fc_x2_add_32fc a_avx u_avx
volk_32f_x2_multiply_32f a_avx512f u_avx512f
volk_32fc_x2_multiply_32fc a_avx2_fma u_avx2_fma
volk_16i_x2_add_saturated_16i a_avx2 u_avx2
volk_16ic_deinterleave_16i_x2 a_avx2 u_avx2
volk_8u_x4_conv_k7_r2_8u avx2 avx2
";

/// The protokernel that VOLK runs for `function` at `plan`'s level: the aligned (`a_`,
/// the first column) or unaligned implementation of the pinned `volk_config` of the level, from
/// VOLK's machine tables (`VOLK_SSE2_CONFIG` ... `VOLK_NEON_CONFIG`), and at `avx512` of VOLK's
/// default dispatch there ([`VOLK_AVX512_DISPATCH`]); on wasm32 only the `generic`
/// protokernels exist. `None` for a function that the level's table does not name.
#[must_use]
pub fn volk_protokernel(plan: &LevelPlan, function: &str, aligned: bool) -> Option<&'static str> {
    let config = match plan.volk_pin {
        VolkPin::Default if plan.refs == "wasm32" => {
            return VOLK_FUNCTIONS.contains(&function).then_some("generic");
        }
        VolkPin::Default => VOLK_AVX512_DISPATCH,
        pin => pin.config(),
    };
    config.lines().find_map(|line| {
        let mut it = line.split_whitespace();
        (it.next()? == function).then_some(())?;
        let (a, u) = (it.next()?, it.next()?);
        Some(if aligned { a } else { u })
    })
}

/// The SIMD level whose code a VOLK protokernel is (R006 per protokernel):
/// `generic` is [`SimdLevel::Scalar`]; the SSE protokernels (`sse` ... `sse4_2`, VOLK's 128-bit
/// x86 code, which its machines of `sse2` and `sse4.2` choose by what the CPU has, and `spiral`,
/// the SSE3 protokernel of `volk_8u_x4_conv_k7_r2_8u`) are the level `sse4.2`, so that they count as like with like at `sse2` and `sse4.2`; the AVX and AVX2
/// protokernels (`avx`, `avx_fma`, `avx2`, `avx2_fma`, the 256-bit code) are `avx2`; the AVX-512
/// ones `avx512`; the NEON ones `neon`. A VOLK comparison whose protokernel is of a lower level
/// than the code an entry measures is no like-with-like reference of that level.
#[must_use]
pub fn volk_protokernel_level(protokernel: &str) -> SimdLevel {
    if protokernel == "generic" {
        SimdLevel::Scalar
    } else if protokernel.contains("avx512") {
        SimdLevel::Level("avx512")
    } else if protokernel.contains("avx") {
        SimdLevel::Level("avx2")
    } else if protokernel.contains("sse") || protokernel == "spiral" {
        SimdLevel::Level("sse4.2")
    } else {
        SimdLevel::Level("neon")
    }
}

/// The VOLK functions that a comparison names (`compared_with` of a record), each with whether
/// the aligned implementation runs: an explicit `_u` entry point is unaligned; `_a` and the
/// plain dispatcher on the aligned buffers of the measurement are aligned.
#[must_use]
pub fn volk_functions_of(compared_with: &str) -> Vec<(&'static str, bool)> {
    let mut out = Vec::new();
    for f in VOLK_FUNCTIONS {
        let mut rest = compared_with;
        while let Some(i) = rest.find(f) {
            let tail = &rest[i + f.len()..];
            let next: String = tail
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            match next.as_str() {
                "" | "_a" => out.push((f, true)),
                "_u" => out.push((f, false)),
                // A longer name (another function, or an explicit protokernel such as
                // `_generic` or `_u_avx`, which is no dispatch).
                _ => {}
            }
            rest = &tail[next.len()..];
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// The VOLK functions whose names VOLK reads as environment variables to override its
/// dispatch (`volk_rank_archs`); the measured processes run without them and without
/// `VOLK_GENERIC`.
pub const VOLK_FUNCTIONS: [&str; 30] = [
    "volk_8i_s32f_convert_32f",
    "volk_16i_s32f_convert_32f",
    "volk_8i_convert_16i",
    "volk_32f_s32f_convert_16i",
    "volk_32f_s32f_convert_8i",
    "volk_32f_s32f_x2_convert_8u",
    "volk_32fc_s32fc_x2_rotator2_32fc",
    "volk_32fc_32f_dot_prod_32fc",
    "volk_32fc_magnitude_squared_32f",
    "volk_32fc_magnitude_32f",
    "volk_16ic_magnitude_16i",
    "volk_32fc_x2_multiply_conjugate_32fc",
    "volk_32fc_s32f_atan2_32f",
    "volk_32fc_32f_multiply_32fc",
    "volk_32f_log2_32f",
    "volk_32f_s32f_multiply_32f",
    "volk_32f_s32f_add_32f",
    "volk_32f_x2_dot_prod_32f",
    "volk_32fc_x2_dot_prod_32fc",
    "volk_32fc_x2_conjugate_dot_prod_32fc",
    "volk_32fc_deinterleave_32f_x2",
    "volk_32f_x2_add_32f",
    "volk_32f_x2_subtract_32f",
    "volk_32f_x2_interleave_32fc",
    "volk_32fc_x2_add_32fc",
    "volk_32f_x2_multiply_32f",
    "volk_32fc_x2_multiply_32fc",
    "volk_16i_x2_add_saturated_16i",
    "volk_16ic_deinterleave_16i_x2",
    "volk_8u_x4_conv_k7_r2_8u",
];

/// CPUID of SDE for the level `sse2`: `GenuineIntel`, family 15, SSE2 and nothing above it; XSAVE
/// with x87 and SSE state only. The XSAVE bits matter: on a CPU without OSXSAVE, the
/// `cpu_features` library inside VOLK falls back to the host's `/proc/cpuinfo` for the SSE
/// flags, and VOLK would select a machine the emulated CPU does not have (SDE's own `-p4p`
/// gives the `sse4_1` machine; `-p4` does not run 64-bit code).
const CPUID_SSE2: &str = "\
# CPUID_VERSION = 1.0
# x86-64 with SSE2 and nothing above it, for cargo measure.
00000000 ******** => 0000000d 756e6547 6c65746e 49656e69
00000001 ******** => 00000f68 00010800 0c000000 078bfbff
0000000d 00000000 => 00000003 00000240 00000240 00000000
0000000d 00000001 => 00000000 00000000 00000000 00000000
80000000 ******** => 80000001 00000000 00000000 00000000
80000001 ******** => 00000000 00000000 00000001 20100800
";

/// CPUID of SDE for the level `sse4.2`: x86-64-v2 (SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CX16,
/// LAHF), with XSAVE for x87 and SSE state as in [`CPUID_SSE2`].
const CPUID_SSE42: &str = "\
# CPUID_VERSION = 1.0
# x86-64-v2 (up to SSE4.2 and POPCNT), for cargo measure.
00000000 ******** => 0000000d 756e6547 6c65746e 49656e69
00000001 ******** => 000106a5 00010800 0c982201 078bfbff
0000000d 00000000 => 00000003 00000240 00000240 00000000
0000000d 00000001 => 00000000 00000000 00000000 00000000
80000000 ******** => 80000001 00000000 00000000 00000000
80000001 ******** => 00000000 00000000 00000001 20100800
";

/// Writes the CPUID definition of the level `sse2` or `sse4.2` for SDE's `-cpuid_in` to `path`
/// (`cargo xtask sde-cpuid`), so that CI runs the tests on the CPU the cycle profiles use.
///
/// # Errors
/// Fails on another level or if the file cannot be written.
pub fn write_cpuid(level: &str, path: &Path) -> anyhow::Result<bool> {
    let text = match level {
        "sse2" => CPUID_SSE2,
        "sse4.2" => CPUID_SSE42,
        other => bail!("no CPUID definition for the level `{other}` (sse2 or sse4.2)"),
    };
    std::fs::write(path, text).with_context(|| format!("cannot write {}", path.display()))?;
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// Runs of the measurement binary

/// Environment and tools of the runs of the measurement binary of one level.
pub(crate) struct Session {
    pub(crate) plan: LevelPlan,
    pub(crate) binary: PathBuf,
    /// `VOLK_CONFIGPATH` with the pinned `volk_config` of the level.
    pub(crate) volk_config: PathBuf,
    /// The `lib` directory of the C references (VOLK is a shared library there).
    refs_lib: PathBuf,
    /// The CPUID definition of SDE, for the levels that need one.
    cpuid: Option<PathBuf>,
    /// Scratch directory of the level (the profiles of the runs).
    scratch: PathBuf,
    /// QEMU user mode and the sysroot of the target libc.
    qemu: Option<(PathBuf, PathBuf)>,
    /// `target/tools` of the work tree (the QEMU plugins).
    tools: PathBuf,
    /// The source of the block-count plugin of QEMU (`tools/xtask/plugins/bbcount.c`).
    bbcount_source: PathBuf,
    /// The measurement binary compiled ahead of time by Cranelift (`simd128`, compiled on the
    /// first callgrind profile, [`crate::cranelift`]).
    cwasm: std::sync::OnceLock<PathBuf>,
}

/// The arguments of `count run` with `k` calls, written with as many digits as `calls`: both
/// runs of a measurement then have arguments of the same length. Their length moves the
/// start-up code of the process by a few instructions, and only identical start-ups cancel
/// exactly (otherwise the length of the environment decided the last digit of some counts).
pub(crate) fn run_args(
    kernel: &str,
    which: &str,
    k: u64,
    calls: u64,
    variant: &Variant,
) -> Vec<String> {
    let width = calls.to_string().len();
    let mut args: Vec<String> = ["run", kernel, which, &format!("{k:0width$}")]
        .iter()
        .map(ToString::to_string)
        .collect();
    args.extend(variant.options());
    args
}

/// Whether the measured processes run without the randomization of the address space: every
/// run of a profile (the binary on the host, SDE, QEMU, Valgrind) is started by `setarch -R`
/// where the system permits it (probed once; a container whose seccomp profile refuses
/// `personality(ADDR_NO_RANDOMIZE)` does not). With randomized stacks, heaps and libraries a
/// path that depends on addresses (the alignment checks of glibc's `memcpy`, the relative
/// position of two buffers) moved some profiles by a few instructions from run to run.
#[must_use]
pub fn fixed_layout() -> bool {
    static FIXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FIXED.get_or_init(|| {
        Command::new("setarch")
            .args(["-R", "true"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

/// One run of the measurement binary: the arguments and the `volk_config` directory.
pub(crate) struct Run<'a> {
    pub(crate) args: Vec<String>,
    pub(crate) volk_config: &'a Path,
}

impl Session {
    /// The command for `program` with the environment of the measured process: nothing of the
    /// caller's environment but `PATH` and `HOME` ([`fixed_environment`]), the pinned
    /// `volk_config`, the library path of the references and, on x86-64 (every runner but
    /// QEMU), [`GLIBC_X86_COPIES`].
    pub(crate) fn command(&self, program: impl AsRef<std::ffi::OsStr>, run: &Run<'_>) -> Command {
        let mut cmd = if fixed_layout() {
            let mut c = Command::new("setarch");
            c.arg("-R").arg(program);
            c
        } else {
            Command::new(program)
        };
        fixed_environment(&mut cmd);
        cmd.env("VOLK_CONFIGPATH", run.volk_config);
        if matches!(self.plan.runner, Runner::Host | Runner::Sde(_)) {
            cmd.env("LD_LIBRARY_PATH", &self.refs_lib);
        }
        if !matches!(self.plan.runner, Runner::Qemu) {
            cmd.env("GLIBC_TUNABLES", GLIBC_X86_COPIES);
        }
        cmd
    }

    /// The emulator in front of the binary: program and arguments. A level with run-time
    /// detection runs under SDE `-hsw`: on a host with AVX-512 the detection would take paths
    /// of another level than the one the cycles are profiled on (callgrind runs no AVX-512),
    /// and the accuracy would depend on the runner.
    fn launcher(&self) -> anyhow::Result<(PathBuf, Vec<std::ffi::OsString>)> {
        let mut args: Vec<std::ffi::OsString> = Vec::new();
        let program = match self.plan.runner {
            Runner::Host if self.plan.runtime_detect => {
                args.extend(self.sde_cpu_args()?);
                args.push("--".into());
                sde()
            }
            Runner::Host => return Ok((self.binary.clone(), Vec::new())),
            Runner::Sde(_) => {
                args.extend(self.sde_cpu_args()?);
                args.push("--".into());
                sde()
            }
            Runner::Qemu => {
                let (qemu, sysroot) = self.qemu.clone().ok_or_else(|| anyhow!("qemu"))?;
                args.extend(["-R", QEMU_RESERVED_VA, "-L"].map(Into::into));
                args.push(sysroot.into());
                args.push("-E".into());
                args.push(format!("LD_LIBRARY_PATH={}", self.refs_lib.display()).into());
                qemu
            }
            Runner::Wasmtime => {
                args.push("run".into());
                PathBuf::from("wasmtime")
            }
        };
        args.push(self.binary.clone().into());
        Ok((program, args))
    }

    /// The CPU options of SDE for this level: `-spr` for `avx512`, the CPUID definition of
    /// `sse2` and `sse4.2` with its check, and `-hsw` for a level that runs on the host (the
    /// validation of the SDE profile, and the plain runs of the level with run-time detection).
    fn sde_cpu_args(&self) -> anyhow::Result<Vec<std::ffi::OsString>> {
        let mut args: Vec<std::ffi::OsString> = Vec::new();
        match (self.plan.runner, &self.cpuid) {
            (Runner::Sde(SdeCpu::SapphireRapids), _) => args.push("-spr".into()),
            (Runner::Sde(_), Some(def)) => {
                args.push("-cpuid_in".into());
                args.push(def.into());
                // Any instruction above the CPUID stops the run: no library may use
                // code of a higher level than the one it is compared at.
                args.extend(["-chip_check_cpuid", "1"].map(Into::into));
            }
            (Runner::Sde(cpu), None) => bail!("no CPUID definition for {cpu:?}"),
            (Runner::Host, _) => args.push("-hsw".into()),
            (runner, _) => bail!(
                "the level {} runs on {runner:?}, not on x86",
                self.plan.level
            ),
        }
        Ok(args)
    }

    /// The SNR in dB of one run of `which` on the workload of `kernel`, against the f64
    /// reference of the measurement binary (999 for an exact result): the accuracy of R025,
    /// in the environment of the level ([`Session::command`]).
    pub(crate) fn snr(&self, kernel: &str, which: &str, volk_config: &Path) -> anyhow::Result<f64> {
        let out = self.plain(&Run {
            args: ["accuracy", kernel, which]
                .map(ToString::to_string)
                .to_vec(),
            volk_config,
        })?;
        let v: Value = serde_json::from_str(out.trim()).context("accuracy output")?;
        v.get("snr_db")
            .and_then(Value::as_f64)
            .ok_or_else(|| anyhow!("no snr_db in {out}"))
    }

    /// Runs the measurement binary without a profiler and returns its standard output.
    pub(crate) fn plain(&self, run: &Run<'_>) -> anyhow::Result<String> {
        let (program, args) = self.launcher()?;
        let out = self
            .command(program, run)
            .args(args)
            .args(&run.args)
            .stderr(Stdio::inherit())
            .output()
            .context("cannot run the measurement binary")?;
        if !out.status.success() {
            bail!("the measurement binary failed: {:?}", run.args);
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// The execution counts per instruction of `which` on `kernel` from `profiler`, for level 2
    /// of the measurement policy: the counts of a run with `calls` calls minus those of a run
    /// with none, so that only the counted calls remain (the differential method of
    /// the instruction counts of [`crate::count`], per instruction). The runs have the environment
    /// of the level ([`Session::command`]: the pinned `volk_config`, the references; the CPU of
    /// SDE, the QEMU options).
    fn profile(
        &self,
        kernel: &str,
        which: &str,
        variant: &Variant,
        profiler: Profiler,
    ) -> anyhow::Result<crate::mca::Counts> {
        let calls = K * (N / variant.samples).max(1);
        match profiler {
            Profiler::Callgrind => self.callgrind_profile(kernel, which, variant),
            Profiler::Sde => {
                let full = self.sde_blocks(kernel, which, calls, calls, variant)?;
                let empty = self.sde_blocks(kernel, which, 0, calls, variant)?;
                crate::blockcount::expand(&crate::blockcount::difference(&full, &empty))
            }
            Profiler::Qemu => {
                let full = self.qemu_blocks(kernel, which, calls, calls, variant)?;
                let empty = self.qemu_blocks(kernel, which, 0, calls, variant)?;
                Ok(crate::mca::difference(&full, &empty))
            }
        }
    }

    /// The block counts of one run under SDE `-dcfg` (every image of the process, between the
    /// SSC markers of the counted calls).
    fn sde_blocks(
        &self,
        kernel: &str,
        which: &str,
        k: u64,
        calls: u64,
        variant: &Variant,
    ) -> anyhow::Result<crate::blockcount::BlockCounts> {
        let base = self.scratch.join(format!("dcfg-{kernel}-{which}-{k}"));
        let mut file = base.clone().into_os_string();
        file.push(".dcfg.json");
        let file = PathBuf::from(file);
        // SDE would read an existing DCFG of the same name as the basis of the new one.
        match std::fs::remove_file(&file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(e).context("cannot remove an old DCFG");
            }
            _ => {}
        }
        let run = Run {
            args: run_args(kernel, which, k, calls, variant),
            volk_config: &self.volk_config,
        };
        let out = self
            .command(sde(), &run)
            .args(self.sde_cpu_args()?)
            // Only the region between the SSC markers: outside it the
            // process does work that depends on the number of calls (the check of the
            // output), which the measurement leaves out.
            .args(SDE_REGION)
            .args(["-dcfg", "-dcfg:out_base_name"])
            .arg(&base)
            .args([
                "-dcfg:dcfg_file_suffix",
                ".dcfg.json",
                "-dcfg:read_dcfg_if_avail",
                "0",
                "-dcfg:analysis",
                "0",
                "-dcfg:source",
                "0",
                "-dcfg:symbols",
                "0",
                "--",
            ])
            .arg(&self.binary)
            .args(&run.args)
            .stdout(Stdio::null())
            .output()
            .context("cannot run sde64")?;
        if !out.status.success() {
            bail!(
                "sde64 -dcfg failed for {:?}: {}",
                run.args,
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let text = std::fs::read_to_string(&file)
            .with_context(|| format!("SDE wrote no DCFG {}", file.display()))?;
        let blocks = crate::blockcount::parse_dcfg(&text, |object| {
            crate::blockcount::elf(object).map_or(0, |e| e.link_base())
        })?;
        let _ = std::fs::remove_file(&file);
        Ok(blocks)
    }

    /// The instruction counts of one run under QEMU with the plugin `bbcount`.
    fn qemu_blocks(
        &self,
        kernel: &str,
        which: &str,
        k: u64,
        calls: u64,
        variant: &Variant,
    ) -> anyhow::Result<crate::mca::Counts> {
        let (qemu, sysroot) = self
            .qemu
            .clone()
            .ok_or_else(|| anyhow!("the level {} is not counted under QEMU", self.plan.level))?;
        let plugin = bbcount_plugin(&self.tools, &self.bbcount_source)?;
        let log = self
            .scratch
            .join(format!("bbcount-{kernel}-{which}-{k}.txt"));
        let run = Run {
            args: run_args(kernel, which, k, calls, variant),
            volk_config: &self.volk_config,
        };
        let out = self
            .command(&qemu, &run)
            .args(["-R", QEMU_RESERVED_VA, "-L"])
            .arg(&sysroot)
            .arg("-E")
            .arg(format!("LD_LIBRARY_PATH={}", self.refs_lib.display()))
            .arg("-plugin")
            .arg(&plugin)
            .args(["-d", "plugin", "-D"])
            .arg(&log)
            .arg(&self.binary)
            .args(&run.args)
            .stdout(Stdio::null())
            .output()
            .context("cannot run qemu-aarch64")?;
        if !out.status.success() {
            bail!(
                "qemu-aarch64 with bbcount failed for {:?}: {}",
                run.args,
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let text = std::fs::read_to_string(&log)
            .with_context(|| format!("the bbcount plugin wrote no {}", log.display()))?;
        let counts = crate::blockcount::parse_bbcount(&text, |object, offset| {
            crate::blockcount::elf(object)
                .ok()?
                .address_of_offset(offset)
        })?;
        let _ = std::fs::remove_file(&log);
        Ok(counts)
    }

    /// [`Session::profile`] under callgrind.
    fn callgrind_profile(
        &self,
        kernel: &str,
        which: &str,
        variant: &Variant,
    ) -> anyhow::Result<crate::mca::Counts> {
        if self.plan.runner == Runner::Wasmtime {
            return self.cranelift_profile(kernel, which, variant);
        }
        let calls = K * (N / variant.samples).max(1);
        let mut runs = Vec::new();
        for k in [0, calls] {
            let file = self
                .scratch
                .join(format!("mca-{kernel}-{which}-{k}.callgrind"));
            let run = Run {
                args: run_args(kernel, which, k, calls, variant),
                volk_config: &self.volk_config,
            };
            let out = self
                .command("valgrind", &run)
                .args([
                    "-q",
                    "--tool=callgrind",
                    "--dump-instr=yes",
                    "--collect-jumps=yes",
                    "--compress-pos=no",
                    "--compress-strings=no",
                ])
                .arg(format!("--callgrind-out-file={}", file.display()))
                .arg(&self.binary)
                .args(&run.args)
                .stdout(Stdio::null())
                .output()
                .context("cannot run valgrind")?;
            if !out.status.success() {
                bail!(
                    "callgrind failed for {:?}: {}",
                    run.args,
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            let text = std::fs::read_to_string(&file)
                .with_context(|| format!("cannot read {}", file.display()))?;
            runs.push(crate::mca::parse_callgrind(&text));
        }
        let [empty, full] = <[crate::mca::Counts; 2]>::try_from(runs)
            .map_err(|_| anyhow!("two callgrind runs expected"))?;
        Ok(crate::mca::difference(&full, &empty))
    }

    /// [`Session::callgrind_profile`] of the `simd128` binary: callgrind on `wasmtime run` of the
    /// `.cwasm` that Cranelift compiled ahead of time, the counts of the code of the module
    /// rebased onto the `.cwasm` ([`crate::cranelift`]).
    #[allow(
        clippy::large_stack_frames,
        reason = "std::process::Command is large; xtask is a host tool"
    )]
    fn cranelift_profile(
        &self,
        kernel: &str,
        which: &str,
        variant: &Variant,
    ) -> anyhow::Result<crate::mca::Counts> {
        let cwasm = if let Some(p) = self.cwasm.get() {
            p.clone()
        } else {
            let p = self.binary.with_extension("cwasm");
            crate::cranelift::compile(&self.binary, &p)?;
            self.cwasm.get_or_init(|| p).clone()
        };
        let symbols = crate::cranelift::symbols(&cwasm)?;
        let size = crate::cranelift::text_size(&cwasm)?;
        let object = cwasm.display().to_string();
        let n_calls = K * (N / variant.samples).max(1);
        let mut runs = Vec::new();
        for k in [0, n_calls] {
            let file = self
                .scratch
                .join(format!("mca-{kernel}-{which}-{k}.callgrind"));
            let run = Run {
                args: run_args(kernel, which, k, n_calls, variant),
                volk_config: &self.volk_config,
            };
            let child = self
                .command("valgrind", &run)
                .args([
                    "-q",
                    "--tool=callgrind",
                    "--dump-instr=yes",
                    "--collect-jumps=yes",
                    "--compress-pos=no",
                    "--compress-strings=no",
                ])
                .arg(format!("--callgrind-out-file={}", file.display()))
                .arg(format!("--toggle-collect={}", crate::cranelift::COLLECT_IN))
                .args(
                    crate::cranelift::NOT_COLLECTED
                        .iter()
                        .map(|f| format!("--toggle-collect={f}")),
                )
                .args([
                    "wasmtime",
                    "run",
                    "--allow-precompiled",
                    "--profile=perfmap",
                ])
                .arg(&cwasm)
                .args(&run.args)
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .context("cannot run valgrind")?;
            // valgrind and setarch exec the measured process: it keeps the pid of the child.
            let pid = child.id();
            let out = child.wait_with_output()?;
            let map_file = PathBuf::from(format!("/tmp/perf-{pid}.map"));
            let map = std::fs::read_to_string(&map_file)
                .with_context(|| format!("no perf map {}", map_file.display()));
            let _ = std::fs::remove_file(&map_file);
            if !out.status.success() {
                bail!(
                    "callgrind failed for {:?}: {}",
                    run.args,
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            let base =
                crate::cranelift::load_address(&crate::cranelift::parse_perf_map(&map?), &symbols)?;
            let text = std::fs::read_to_string(&file)
                .with_context(|| format!("cannot read {}", file.display()))?;
            runs.push(crate::cranelift::rebase(
                crate::mca::parse_callgrind(&text),
                base,
                size,
                &object,
            ));
        }
        let [empty, full] = <[crate::mca::Counts; 2]>::try_from(runs)
            .map_err(|_| anyhow!("two callgrind runs expected"))?;
        let d = crate::mca::difference(&full, &empty);
        if std::env::var_os("SDRK_CRANELIFT_DEBUG").is_some() {
            let mut per: std::collections::BTreeMap<&str, (u64, usize)> =
                std::collections::BTreeMap::new();
            for ((ob, _), n) in &d.instructions {
                let e = per.entry(ob.as_str()).or_default();
                e.0 += n;
                e.1 += 1;
            }
            eprintln!(
                "cranelift {kernel} {which}: {per:?} deducted {} plt {}",
                d.deducted, d.plt
            );
        }
        Ok(d)
    }

    /// The branch counts of the counted calls of `which` on `kernel` from Valgrind's
    /// `cachegrind --branch-sim=yes` (R004): a run with the calls minus a run without them, in
    /// the environment of the runs of the level ([`Session::command`]). The binary runs on
    /// the host CPU; only the build fixes the level of our code, and the pinned `volk_config`
    /// that of VOLK.
    fn branch_sim(
        &self,
        kernel: &str,
        which: &str,
        variant: &Variant,
    ) -> anyhow::Result<crate::branches::Branches> {
        let calls = K * (N / variant.samples).max(1);
        let mut runs = Vec::new();
        for k in [0, calls] {
            let file = self
                .scratch
                .join(format!("branches-{kernel}-{which}-{k}.cachegrind"));
            let run = Run {
                args: run_args(kernel, which, k, calls, variant),
                volk_config: &self.volk_config,
            };
            let out = self
                .command("valgrind", &run)
                .args([
                    "-q",
                    "--tool=cachegrind",
                    "--cache-sim=no",
                    "--branch-sim=yes",
                ])
                .arg(format!("--cachegrind-out-file={}", file.display()))
                .arg(&self.binary)
                .args(&run.args)
                .stdout(Stdio::null())
                .output()
                .context("cannot run valgrind")?;
            if !out.status.success() {
                bail!(
                    "cachegrind failed for {:?}: {}",
                    run.args,
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            let text = std::fs::read_to_string(&file)
                .with_context(|| format!("cannot read {}", file.display()))?;
            let _ = std::fs::remove_file(&file);
            runs.push(crate::branches::parse_cachegrind(&text)?);
        }
        let [empty, full] = <[crate::branches::Branches; 2]>::try_from(runs)
            .map_err(|_| anyhow!("two cachegrind runs expected"))?;
        full.minus(&empty)
    }

    /// A JSON line of the measurement binary (`info`, `volk-info`, `volk-impls`).
    pub(crate) fn query(&self, args: &[&str]) -> anyhow::Result<Value> {
        let out = self.plain(&Run {
            args: args.iter().map(ToString::to_string).collect(),
            volk_config: &self.volk_config,
        })?;
        serde_json::from_str(out.trim()).with_context(|| format!("output of {args:?}: {out}"))
    }
}

/// The buffers of one measurement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Variant {
    /// Samples per call.
    pub(crate) samples: u64,
    /// Misaligned by one sample.
    pub(crate) misaligned: bool,
    /// Whether `--n` is passed (the FFT sizes are fixed by the kernel).
    pub(crate) explicit_n: bool,
}

impl Variant {
    /// The standard buffers of `spec`.
    pub(crate) fn standard(spec: &KernelSpec) -> Self {
        Variant {
            samples: spec.samples,
            misaligned: false,
            explicit_n: false,
        }
    }

    fn options(&self) -> Vec<String> {
        let mut o = Vec::new();
        if self.explicit_n {
            o.extend(["--n".to_string(), self.samples.to_string()]);
        }
        if self.misaligned {
            o.push("--misaligned".to_string());
        }
        o
    }
}

/// The environment of a measured process: the caller's is cleared, only `PATH` (to find the
/// emulator, Valgrind and wasmtime) and `HOME` are kept; [`Session::command`] adds its own
/// variables. The environment lies at the top of the stack of the process, so its size decides
/// where the stack starts even under `setarch -R`: with the variables of a CI job (the run id,
/// the tokens, the inputs `KERNELS` and `SHARD`) the stack moved from one job to the next, and so
/// did every path that depends on the address of a local (VOLK's dispatcher, which runs the
/// aligned implementation only when every pointer argument is aligned, the result's included).
/// Cleared, nothing of the caller decides it. It also keeps out what would change
/// the measured process: `VOLK_GENERIC` and the variables named after VOLK's functions, which
/// override its dispatch, and the `QEMU_<OPTION>` variables, which qemu-user reads as
/// command-line options (`QEMU_VERSION` is `-version`, which prints the version and runs
/// nothing).
fn fixed_environment(cmd: &mut Command) {
    cmd.env_clear();
    for name in ["PATH", "HOME"] {
        if let Some(value) = std::env::var_os(name) {
            cmd.env(name, value);
        }
    }
}

/// The glibc tunables of every profiled x86-64 process: `memcpy`, `memmove` and `memset` never
/// take `rep movsb` / `rep stosb` (the thresholds at `i64::MAX`, beyond every size: glibc 2.43 of
/// the measurement takes it, glibc 2.39 caps it to `u32::MAX` and keeps its default for
/// `SIZE_MAX`), but the vector
/// loops of the level. SDE `-dcfg` and Valgrind count a `rep` instruction once per iteration, one
/// per byte, and the whole-loop model costs every count as a whole `rep movsb` (on `znver3` and
/// `znver4` about 100 cycles): a copy of 2 KiB or more under SDE `-spr`, where glibc chooses
/// `__memmove_avx512_unaligned_erms`, cost ten times what it costs on the core. With the
/// tunables the cost of a copy is that of its loads and stores, in ours and in the opponents.
const GLIBC_X86_COPIES: &str = "glibc.cpu.x86_rep_movsb_threshold=0x7fffffffffffffff:glibc.cpu.x86_rep_stosb_threshold=0x7fffffffffffffff";

fn sde() -> PathBuf {
    std::env::var_os("SDRK_SDE").map_or_else(|| PathBuf::from("sde64"), PathBuf::from)
}

/// The QEMU of the `neon` runs (a build with plugins) and the sysroot of the target libc. See
/// `docs/method.md` for how to set them up.
fn qemu_tools() -> (PathBuf, PathBuf) {
    let qemu = std::env::var_os("SDRK_QEMU_AARCH64")
        .map_or_else(|| PathBuf::from("qemu-aarch64"), PathBuf::from);
    let sysroot = std::env::var_os("SDRK_AARCH64_SYSROOT")
        .map_or_else(|| PathBuf::from("/usr/aarch64-linux-gnu"), PathBuf::from);
    (qemu, sysroot)
}

/// Builds the `insn` plugin of the QEMU tree into `target/tools/`. The source is taken from the
/// tree named by `SDRK_QEMU_SRC` (needs `include/qemu/qemu-plugin.h` and
/// `tests/tcg/plugins/insn.c`; the location has moved between QEMU releases) or downloaded
/// from the QEMU repository at the tag `SDRK_QEMU_TAG` (default `v10.2.1`). Needs a C compiler
/// and the glib development files (`libglib2.0-dev`, `pkg-config`).
pub(crate) fn build_insn_plugin(tools: &Path, plugin: &Path) -> anyhow::Result<()> {
    let src_dir = qemu_source(
        tools,
        &["tests/tcg/plugins/insn.c", "include/qemu/qemu-plugin.h"],
        true,
    )?;
    compile_plugin(&src_dir, &src_dir.join("tests/tcg/plugins/insn.c"), plugin)
}

/// The block-count plugin of QEMU (`tools/xtask/plugins/bbcount.c`) built into `tools`, against the
/// `qemu-plugin.h` of the QEMU tree of [`build_insn_plugin`]. It is rebuilt when the source
/// changes (its SHA-256 is kept next to the library).
///
/// # Errors
/// The source cannot be read, the header cannot be fetched or the compiler fails.
pub(crate) fn bbcount_plugin(tools: &Path, source: &Path) -> anyhow::Result<PathBuf> {
    use sha2::Digest as _;
    let plugin = tools.join("libbbcount.so");
    let stamp = tools.join("libbbcount.so.sha256");
    let text =
        std::fs::read(source).with_context(|| format!("cannot read {}", source.display()))?;
    let want = format!("{:x}", sha2::Sha256::digest(&text));
    if plugin.exists() && std::fs::read_to_string(&stamp).is_ok_and(|s| s.trim() == want) {
        return Ok(plugin);
    }
    let src_dir = qemu_source(tools, &["include/qemu/qemu-plugin.h"], false)?;
    compile_plugin(&src_dir, source, &plugin)?;
    std::fs::write(&stamp, want)?;
    Ok(plugin)
}

/// The QEMU source tree with `files`: `SDRK_QEMU_SRC`, or the files downloaded into
/// `tools/qemu-src` from the tag `SDRK_QEMU_TAG` (default `v10.2.1`, the QEMU of the
/// development container); with `refresh` they are downloaded even if present.
fn qemu_source(tools: &Path, files: &[&str], refresh: bool) -> anyhow::Result<PathBuf> {
    std::fs::create_dir_all(tools)?;
    if let Some(dir) = std::env::var_os("SDRK_QEMU_SRC") {
        Ok(PathBuf::from(dir))
    } else {
        let tag = std::env::var("SDRK_QEMU_TAG").unwrap_or_else(|_| "v10.2.1".to_string());
        let dir = tools.join("qemu-src");
        for file in files {
            let dest = dir.join(file);
            if !refresh && dest.exists() {
                continue;
            }
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let url = format!("https://raw.githubusercontent.com/qemu/qemu/{tag}/{file}");
            let status = Command::new("curl")
                .args(["-sfL", &url, "-o"])
                .arg(&dest)
                .status()
                .context("cannot run curl to fetch the QEMU plugin source")?;
            if !status.success() {
                bail!("cannot download {url}; set SDRK_QEMU_SRC to a QEMU source tree");
            }
        }
        Ok(dir)
    }
}

/// Compiles the QEMU plugin `source` into `plugin` against the headers of `src_dir`. Needs a C
/// compiler and the glib development files (`libglib2.0-dev`, `pkg-config`).
fn compile_plugin(src_dir: &Path, source: &Path, plugin: &Path) -> anyhow::Result<()> {
    let glib = Command::new("pkg-config")
        .args(["--cflags", "glib-2.0"])
        .output()
        .context("pkg-config is needed to build the QEMU plugin")?;
    if !glib.status.success() {
        bail!("pkg-config cannot find glib-2.0 (install libglib2.0-dev)");
    }
    let cflags = String::from_utf8_lossy(&glib.stdout).into_owned();
    let status = Command::new("gcc")
        .args(["-shared", "-fPIC", "-O2", "-o"])
        .arg(plugin)
        .arg(source)
        .arg(format!("-I{}", src_dir.join("include/qemu").display()))
        .arg(format!("-I{}", src_dir.join("include").display()))
        .args(cflags.split_whitespace())
        .status()
        .context("cannot run gcc")?;
    if !status.success() {
        bail!("building the QEMU plugin {} failed", source.display());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Driver

/// Builds the C references of `platform` (a no-op when they are up to date) and returns their
/// prefix.
pub(crate) fn references(root: &Path, platform: &str) -> anyhow::Result<PathBuf> {
    let prefix = root
        .join("benches")
        .join("target")
        .join("refs")
        .join(platform);
    let status = Command::new("bash")
        .arg(root.join("benches").join("refs").join("build.sh"))
        .arg(platform)
        .arg(&prefix)
        .status()
        .context("cannot run bash for benches/refs/build.sh")?;
    if !status.success() {
        bail!("building the C references for {platform} failed (benches/refs/build.sh)");
    }
    Ok(prefix)
}

/// The flags of a measurement build for `CARGO_ENCODED_RUSTFLAGS`: `flags` plus a remapping of
/// the paths of the work tree and of the Cargo home. Without it these paths end up in the
/// panic locations of the binary, and their length shifts its data and with it the counts (by
/// 0.01 instructions per sample, between two checkouts at different paths). The encoded form
/// keeps paths with spaces in one argument.
fn rustflags(flags: &str, root: &Path) -> std::ffi::OsString {
    let cargo_home = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| Path::new(&home).join(".cargo")));
    encoded_rustflags(flags, root, cargo_home.as_deref())
}

/// [`rustflags`] with the Cargo home given.
fn encoded_rustflags(flags: &str, root: &Path, cargo_home: Option<&Path>) -> std::ffi::OsString {
    let mut args: Vec<std::ffi::OsString> = flags.split_whitespace().map(Into::into).collect();
    let remaps = [(Some(root), "/sdrk"), (cargo_home, "/cargo")];
    for (from, to) in remaps {
        if let Some(from) = from {
            let mut arg = std::ffi::OsString::from("--remap-path-prefix=");
            arg.push(from);
            arg.push("=");
            arg.push(to);
            args.push(arg);
        }
    }
    args.join(std::ffi::OsStr::new("\u{1f}"))
}

/// Builds the measurement binary of `plan` with `workloads`. Returns a copy that only this
/// process uses and the path it gets once [`session`] has checked it: `bin/<directory>/count`
/// beside the output of cargo, one directory per build ([`Build::directory`]). Cargo keeps the
/// libraries of the builds apart in one target directory, but writes every binary to the same
/// `release/count`.
fn build(
    root: &Path,
    plan: &LevelPlan,
    refs: &Path,
    workloads: &Build,
) -> anyhow::Result<(PathBuf, PathBuf)> {
    let target_dir = root.join("benches").join("target").join(plan.level);
    let mut cmd = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.current_dir(root.join("benches"))
        .args(["build", "--release", "-p", "kernels", "--target-dir"])
        .arg(&target_dir);
    if let Some(target) = plan.target {
        cmd.args(["--target", target]);
    }
    cmd.args(workloads.cargo_args(plan.runtime_detect));
    // Only the references of benches/refs/build.sh, never a VOLK of the system: the
    // distribution's libvolk is built differently (-O2, LTO, ORC) and gives other counts.
    cmd.env_remove("RUSTFLAGS")
        .env("CARGO_ENCODED_RUSTFLAGS", rustflags(plan.rustflags, root))
        .env("SDRK_REFS_DIR", refs)
        .env("PKG_CONFIG_PATH", refs.join("lib").join("pkgconfig"))
        .env_remove("PKG_CONFIG_LIBDIR")
        .env_remove("PKG_CONFIG_SYSROOT_DIR");
    if plan.target.is_some() {
        cmd.env("PKG_CONFIG_ALLOW_CROSS", "1");
    }
    if plan.target == Some("aarch64-unknown-linux-gnu") {
        cmd.env(
            "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER",
            "aarch64-linux-gnu-gcc",
        );
    }
    println!(
        "==> building the measurement binary for {}/{} ({})",
        plan.platform,
        plan.level,
        workloads.name()
    );
    let status = cmd.status().context("cannot run cargo")?;
    if !status.success() {
        bail!("building benches/kernels failed");
    }
    let mut dir = target_dir;
    if let Some(target) = plan.target {
        dir.push(target);
    }
    let name = if plan.target.is_some_and(|t| t.starts_with("wasm")) {
        "count.wasm"
    } else {
        "count"
    };
    let output = dir.join("release").join(name);
    let own = dir.join("bin").join(workloads.directory());
    std::fs::create_dir_all(&own)?;
    let copy = own.join(format!("{}-{name}", std::process::id()));
    std::fs::copy(&output, &copy)
        .with_context(|| format!("cannot copy {} to {}", output.display(), copy.display()))?;
    Ok((copy, own.join(name)))
}

/// Writes `text` to `dir/volk/volk_config` and returns `dir` (the value of `VOLK_CONFIGPATH`).
pub(crate) fn volk_config(dir: PathBuf, text: &str) -> anyhow::Result<PathBuf> {
    let file = dir.join("volk").join("volk_config");
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&file, text)?;
    Ok(dir)
}

/// Builds the measurement binary of `plan` with `workloads` and sets up the session of its
/// runs.
#[allow(
    clippy::large_stack_frames,
    reason = "std::process::Command and the Windows file system calls are large; xtask is a host tool"
)]
pub(crate) fn session(
    root: &Path,
    plan: &LevelPlan,
    refs: &Path,
    workloads: &Build,
) -> anyhow::Result<Session> {
    let (copy, binary) = build(root, plan, refs, workloads)?;
    let scratch = root.join("benches").join("target").join(plan.level);
    std::fs::create_dir_all(&scratch)?;
    let cpuid = match plan.runner {
        Runner::Sde(SdeCpu::Sse2) => Some((CPUID_SSE2, "cpuid-sse2.def")),
        Runner::Sde(SdeCpu::Sse42) => Some((CPUID_SSE42, "cpuid-sse4.2.def")),
        _ => None,
    }
    .map(|(text, name)| -> anyhow::Result<PathBuf> {
        let path = scratch.join(name);
        std::fs::write(&path, text)?;
        Ok(path)
    })
    .transpose()?;
    let mut session = Session {
        plan: *plan,
        binary: copy.clone(),
        volk_config: volk_config(scratch.join("volk-pinned"), plan.volk_pin.config())?,
        refs_lib: refs.join("lib"),
        cpuid,
        scratch: scratch.clone(),
        qemu: (plan.runner == Runner::Qemu).then(qemu_tools),
        tools: root.join("target").join("tools"),
        bbcount_source: root
            .join("tools")
            .join("xtask")
            .join("plugins")
            .join("bbcount.c"),
        cwasm: std::sync::OnceLock::new(),
    };
    // Another run in this checkout can have written `release/count` between the build and the
    // copy: the binary goes to its path only when it states the families of this build.
    let checked = session
        .query(&["families"])
        .and_then(|f| workloads.require(f.get("families").and_then(Value::as_str)));
    if checked.is_err() {
        let _ = std::fs::remove_file(&copy);
    }
    checked?;
    std::fs::rename(&copy, &binary)
        .with_context(|| format!("cannot rename {} to {}", copy.display(), binary.display()))?;
    session.binary = binary;
    Ok(session)
}

/// The instruction profiles of one entry for level 2: ours and the judged comparison.
#[derive(Clone, Debug)]
pub struct EntryProfiles {
    /// The entry of the benchmark table.
    pub kernel: String,
    /// The comparison (as in the results file).
    pub compared_with: String,
    /// Samples processed by the counted calls (the divisor of the per-sample figures).
    pub samples: u64,
    /// The counted calls of the entry (the shape of code outside every loop,
    /// [`crate::mca::straight_shape`]).
    pub calls: u64,
    /// Our side (the scalar for a scalar entry).
    pub ours: crate::mca::Counts,
    /// The measured comparison: the judged one, or at a level with a baseline our own build of
    /// that level (information).
    pub other: crate::mca::Counts,
    /// What the measured comparison is.
    pub comparison_kind: ComparisonKind,
    /// At a level with a baseline (`avx2-runtime`): the library of the baseline level that the
    /// gate judges against, and its kind.
    pub judged_against: Option<(String, ComparisonKind)>,
    /// The SNR in dB of our side against the f64 reference (R025; 999: exact).
    pub ours_snr_db: f64,
    /// The SNR in dB of the judged comparison against the f64 reference.
    pub other_snr_db: f64,
}

/// The branch counts of one count entry (R004): ours and the judged comparison.
#[derive(Clone, Debug)]
pub struct EntryBranches {
    /// The comparison (as in the results file).
    pub compared_with: String,
    /// Samples processed by the counted calls (the divisor of the per-sample figures).
    pub samples: u64,
    /// Our side (the scalar for a scalar entry).
    pub ours: crate::branches::Branches,
    /// The judged comparison.
    pub other: crate::branches::Branches,
}

/// The branch counts of `kernels` at `level` of `platform` from `cachegrind --branch-sim=yes`
/// on the benchmark workload of each entry (R004): per entry, the branches and mispredictions
/// of the counted calls of our side and of the judged comparison. Only the x86-64 levels that
/// Valgrind runs ([`crate::branches::simulated_level`]); the FFTs have the restore of their
/// input subtracted. An entry that cannot be counted is returned with its error.
///
/// # Errors
/// An unknown platform or level, a level without branch simulation, or a tool that is missing
/// or fails before the first entry.
#[allow(
    clippy::large_stack_frames,
    reason = "std::process::Command and the plan table are large; xtask is a host tool"
)]
pub fn branch_profiles(
    root: &Path,
    platform: &str,
    level: &str,
    kernels: &[String],
    workloads: &Build,
) -> anyhow::Result<Vec<(String, anyhow::Result<EntryBranches>)>> {
    let plan = PLANS
        .iter()
        .find(|p| p.platform == platform && p.level == level)
        .ok_or_else(|| anyhow!("the platform `{platform}` has no level `{level}`"))?;
    if own_build_level(plan).is_some() {
        bail!(
            "the level {level} measures our own build of another level beside it (information); the gate judges it against the library of that level's record, whose branches are simulated there"
        );
    }
    if !matches!(plan.runner, Runner::Host | Runner::Sde(_))
        || !crate::branches::simulated_level(level)
    {
        bail!("the level {level} has no branch simulation (R004: x86-64 builds under Valgrind)");
    }
    let refs = references(root, plan.refs)?;
    let session = session(root, plan, &refs, workloads)?;
    let mut out = Vec::new();
    for spec in KERNELS
        .iter()
        .filter(|s| kernels.iter().any(|k| k == s.name))
    {
        if !measured(plan, spec) {
            out.push((
                spec.name.to_string(),
                Err(anyhow!("not measured at the level {level}")),
            ));
            continue;
        }
        let entry = || -> anyhow::Result<EntryBranches> {
            let (gate, _) = comparisons(plan, spec);
            let info = session.query(&["info", spec.name])?;
            let compared_with = info
                .get("impls")
                .and_then(|i| i.get(gate.implementation()))
                .and_then(Value::as_str)
                .unwrap_or(gate.implementation())
                .to_string();
            println!(
                "==> {level} {} (branch simulation of cachegrind, ours vs {compared_with})",
                spec.name
            );
            let standard = Variant::standard(spec);
            let restore = if spec.family.is_fft() {
                Some(session.branch_sim(spec.name, "restore", &standard)?)
            } else {
                None
            };
            let side = |which: &str| -> anyhow::Result<crate::branches::Branches> {
                let b = session.branch_sim(spec.name, which, &standard)?;
                match &restore {
                    Some(r) => b.minus(r),
                    None => Ok(b),
                }
            };
            Ok(EntryBranches {
                compared_with,
                samples: K * (N / standard.samples).max(1) * standard.samples,
                ours: side(spec.family.measured())?,
                other: side(gate.implementation())?,
            })
        };
        out.push((spec.name.to_string(), entry()));
    }
    Ok(out)
}

/// The instruction profiles of `kernels` at `level` of `platform` (level 2 of the measurement
/// policy): per entry, the execution counts per instruction of the counted calls for our side
/// and for the judged comparison, taken by `profiler` in the environment of the runs of the
/// level (R001); at a level measured against our own build of another level (`avx2-runtime`), the
/// other side is our entry in the binary of that level, information only: the gate
/// judges the level against the library of that level's record. The FFTs have the
/// restore of their input subtracted. An entry that cannot be profiled (not measured at the
/// level, a run that fails) is returned with its error, so that the report can name it.
///
/// # Errors
/// An unknown platform, level or kernel, a profiler that does not fit the counter of the level
/// (`sde` fits callgrind levels too, for its validation), or a tool that is missing or fails
/// before the first entry.
#[allow(
    clippy::large_stack_frames,
    clippy::too_many_lines,
    reason = "std::process::Command and the plan table are large; one entry's profiles in the order of the sides; xtask is a host tool"
)]
pub fn profiles(
    root: &Path,
    platform: &str,
    level: &str,
    kernels: &[String],
    profiler: Profiler,
    workloads: &Build,
) -> anyhow::Result<Vec<(String, anyhow::Result<EntryProfiles>)>> {
    let plan = PLANS
        .iter()
        .find(|p| p.platform == platform && p.level == level)
        .ok_or_else(|| anyhow!("the platform `{platform}` has no level `{level}`"))?;
    match (profiler, plan.runner) {
        (Profiler::Callgrind, Runner::Host | Runner::Wasmtime)
        | (Profiler::Sde, Runner::Sde(_) | Runner::Host)
        | (Profiler::Qemu, Runner::Qemu) => {}
        _ => bail!(
            "the level {level} runs on {}; its execution counts cannot come from {}",
            plan.runner.describe(),
            profiler.name()
        ),
    }
    let refs = references(root, plan.refs)?;
    let session = session(root, plan, &refs, workloads)?;
    // A level measured against our own build of another level (`avx2-runtime` against `avx2`,
    // information, R008): the other side is the same entry in the binary of that
    // level.
    let baseline = own_build_level(plan)
        .map(|base| -> anyhow::Result<(Session, &'static LevelPlan)> {
            let base_plan = PLANS
                .iter()
                .find(|p| p.platform == platform && p.level == base)
                .ok_or_else(|| anyhow!("the platform `{platform}` has no level `{base}`"))?;
            Ok((self::session(root, base_plan, &refs, workloads)?, base_plan))
        })
        .transpose()?;
    let mut out = Vec::new();
    for spec in KERNELS
        .iter()
        .filter(|s| kernels.iter().any(|k| k == s.name))
    {
        if !measured(plan, spec) {
            out.push((
                spec.name.to_string(),
                Err(anyhow!("not measured at the level {level}")),
            ));
            continue;
        }
        let entry = || -> anyhow::Result<EntryProfiles> {
            let (gate, _) = comparisons(plan, spec);
            let compared_with = if let Reference::OwnLevel(base) = gate {
                format!("ours at {base}")
            } else {
                let info = session.query(&["info", spec.name])?;
                info.get("impls")
                    .and_then(|i| i.get(gate.implementation()))
                    .and_then(Value::as_str)
                    .unwrap_or(gate.implementation())
                    .to_string()
            };
            println!(
                "==> {level} {} (instruction profiles from {}, ours vs {compared_with})",
                spec.name,
                profiler.name()
            );
            let standard = Variant::standard(spec);
            // The in-place FFTs restore their input before every call: the restore, profiled in
            // the binary of each side, is subtracted.
            let restore = |s: &Session| -> anyhow::Result<Option<crate::mca::Counts>> {
                spec.family
                    .is_fft()
                    .then(|| s.profile(spec.name, "restore", &standard, profiler))
                    .transpose()
            };
            let profile = |s: &Session,
                           restore: &Option<crate::mca::Counts>,
                           which: &str|
             -> anyhow::Result<crate::mca::Counts> {
                let p = s.profile(spec.name, which, &standard, profiler)?;
                Ok(match restore {
                    Some(r) => crate::mca::difference(&p, r),
                    None => p,
                })
            };
            let ours_restore = restore(&session)?;
            let ours = profile(&session, &ours_restore, spec.family.measured())?;
            let other = match &baseline {
                Some((base, _)) => profile(base, &restore(base)?, spec.family.measured())?,
                None => profile(&session, &ours_restore, gate.implementation())?,
            };
            // The accuracy of both sides on the same workload, as the count judged it (R025).
            let ours_snr_db =
                session.snr(spec.name, spec.family.measured(), &session.volk_config)?;
            let other_snr_db = match &baseline {
                Some((base, _)) => {
                    base.snr(spec.name, spec.family.measured(), &base.volk_config)?
                }
                None => session.snr(spec.name, gate.implementation(), &session.volk_config)?,
            };
            // The comparison that the gate judges a level with a baseline against: that of the
            // baseline level's record, named as that level names it.
            let judged_against = match &baseline {
                Some((base, base_plan)) if plan.baseline.is_some() => {
                    let (lib, _) = comparisons(base_plan, spec);
                    let info = base.query(&["info", spec.name])?;
                    let name = info
                        .get("impls")
                        .and_then(|i| i.get(lib.implementation()))
                        .and_then(Value::as_str)
                        .unwrap_or(lib.implementation())
                        .to_string();
                    Some((name, lib.kind()))
                }
                _ => None,
            };
            Ok(EntryProfiles {
                kernel: spec.name.to_string(),
                compared_with,
                samples: K * (N / standard.samples).max(1) * standard.samples,
                calls: K * (N / standard.samples).max(1),
                ours,
                other,
                comparison_kind: gate.kind(),
                judged_against,
                ours_snr_db,
                other_snr_db,
            })
        };
        out.push((spec.name.to_string(), entry()));
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::count::{Limits, Status};

    #[test]
    fn the_kernel_entries_leave_out_blocks_protocol_coders_and_workloads() {
        for s in &KERNELS {
            // `dc_block` is a kernel; every other `_block` is a block of `sdrk-blocks`.
            let block = !s.name.starts_with("dc_block")
                && (s.name.ends_with("_block") || s.name.contains("_block_"));
            let other = block
                || s.name.starts_with("channel_bank_")
                || s.name.starts_with("crc")
                || s.name.starts_with("frame_decode")
                || s.name.starts_with("halfband_ref_");
            assert_eq!(is_kernel_entry(s.name), !other, "{}", s.name);
        }
        for k in [
            "dc_block",
            "dc_block_real_q15",
            "fir_cq15",
            "fir_cq15_scalar",
            "fft_1024",
            "xcorr_fft_n512",
            "qam_soft_bits_qam16_liquid",
            "gauss_noise_q15_scalar",
        ] {
            assert!(is_kernel_entry(k), "{k}");
        }
        assert!(!is_kernel_entry("no_such_entry"));
    }

    // The measurement runs on Linux; on Windows `env` is a program of MSYS, which adds its own
    // variables (`TERM`).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_measured_process_sees_only_path_and_home() {
        let mut cmd = Command::new("env");
        fixed_environment(&mut cmd);
        let out = cmd.output().expect("env");
        assert!(out.status.success());
        let text = String::from_utf8(out.stdout).expect("utf-8");
        for line in text.lines() {
            let name = line.split('=').next().unwrap_or_default();
            assert!(matches!(name, "PATH" | "HOME"), "{line}");
        }
    }

    // glibc takes the tunables: `ld.so --list-tunables` prints the values in effect. A size at or
    // above the non-temporal threshold takes the non-temporal loops before any `rep`, so a `rep`
    // threshold at or above it is never reached, and no copy of the measurement comes near 4 GiB.
    // glibc 2.43 keeps `i64::MAX` (on AMD it lowers the `rep stosb` threshold to the non-temporal
    // one of `memset`); glibc 2.39 caps it to `u32::MAX`, below the non-temporal threshold that
    // it derives from the caches SDE reports, and may have no `memset` threshold of its own.
    #[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
    #[test]
    fn glibc_takes_the_copy_tunables() {
        let out = Command::new("/lib64/ld-linux-x86-64.so.2")
            .arg("--list-tunables")
            .env("GLIBC_TUNABLES", GLIBC_X86_COPIES)
            .output()
            .expect("ld.so");
        assert!(out.status.success());
        let text = String::from_utf8(out.stdout).expect("utf-8");
        let value = |name: &str| {
            let line = text
                .lines()
                .find_map(|l| l.strip_prefix(&format!("glibc.cpu.{name}: 0x")))?;
            let hex = line.split_whitespace().next().unwrap_or_default();
            Some(u64::from_str_radix(hex, 16).unwrap_or_else(|_| panic!("{name}: {line}")))
        };
        let copy = value("x86_non_temporal_threshold").expect("x86_non_temporal_threshold");
        let set = value("x86_memset_non_temporal_threshold").unwrap_or(copy);
        for (rep, non_temporal) in [
            ("x86_rep_movsb_threshold", copy),
            ("x86_rep_stosb_threshold", set),
        ] {
            let threshold = value(rep).unwrap_or_else(|| panic!("{rep} not listed"));
            assert!(
                threshold >= non_temporal.min(u64::from(u32::MAX)),
                "{rep} {threshold:#x} below {non_temporal:#x}"
            );
        }
    }

    #[test]
    fn the_cu8_outputs_are_judged_against_the_stronger_opponent() {
        // VOLK of the level (less work, the faster opponent), KFR's expression of the `CU8`
        // contract (NaN rule, `f64` rounding) as information; at `avx512` VOLK's
        // protokernel is AVX2, judged all the same by the exception to R006.
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        for k in ["convert_out_cu8", "convert_out_real_ru8"] {
            // At `avx512` too: VOLK's AVX2 protokernel there is the stated exception to R006.
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon"] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Volk, vec![Reference::Kfr]),
                    "{k} at {level}"
                );
            }
            assert!(VOLK_BELOW_LEVEL_JUDGED.contains(&(k, "avx512")), "{k}");
        }
    }

    #[test]
    fn the_plan_covers_the_four_platforms_with_established_references() {
        for p in ["x86_64", "x86_64-avx512", "aarch64", "wasm32"] {
            assert!(PLANS.iter().any(|plan| plan.platform == p), "{p}");
        }
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        assert_eq!(
            comparisons(plan("sse2"), kernel("fft_1024")),
            (
                Reference::Fftw,
                vec![Reference::FftwInPlace, Reference::RustFft]
            )
        );
        assert_eq!(
            comparisons(plan("sse4.2"), kernel("fft_1024")).0,
            Reference::RustFft
        );
        assert_eq!(
            comparisons(plan("sse2"), kernel("rfft_1024")),
            (Reference::Fftw, vec![Reference::RustFft, Reference::Scalar])
        );
        assert_eq!(
            comparisons(plan("avx2"), kernel("rfft_1024")),
            (Reference::RustFft, vec![Reference::Scalar])
        );
        assert_eq!(
            comparisons(plan("neon"), kernel("rotate")).0,
            Reference::Volk
        );
        assert_eq!(comparisons(plan("neon"), kernel("rotate")).1, Vec::new());
        // At `simd128` KFR's element-wise expressions gate, VOLK's generic build is
        // information.
        assert_eq!(
            comparisons(plan("simd128"), kernel("mag_sq")),
            (Reference::Kfr, vec![Reference::Volk])
        );
        assert_eq!(
            comparisons(plan("simd128"), kernel("convert_cu8")),
            (Reference::Kfr, vec![Reference::Volk, Reference::Scalar])
        );
        assert_eq!(
            comparisons(plan("simd128"), kernel("convert_out_cu8")),
            (Reference::Volk, Vec::new())
        );
        assert_eq!(
            comparisons(plan("sse2"), kernel("agc")),
            (Reference::GnuRadio, vec![Reference::Scalar])
        );
        assert_eq!(
            comparisons(plan("avx2-runtime"), kernel("agc")).0,
            Reference::OwnLevel("avx2")
        );
        assert_eq!(
            comparisons(plan("simd128"), kernel("agc_cq15")).0,
            Reference::Scalar
        );
        assert_eq!(
            comparisons(plan("neon"), kernel("squelch")),
            (Reference::GnuRadio, vec![Reference::Scalar])
        );
        assert_eq!(
            comparisons(plan("sse2"), kernel("squelch_cq15")).0,
            Reference::Scalar
        );
        assert_eq!(
            comparisons(plan("neon"), kernel("fft_cq15_1024")),
            (Reference::Ne10, vec![Reference::KissFft])
        );
        assert_eq!(
            comparisons(plan("avx2"), kernel("fft_cq15_1024_default")),
            (Reference::KissFft, Vec::new())
        );
        assert_eq!(
            comparisons(plan("avx2"), kernel("fm_mod")),
            (Reference::GnuRadio, vec![Reference::Scalar])
        );
        assert_eq!(
            comparisons(plan("avx2-runtime"), kernel("fir")).0,
            Reference::OwnLevel("avx2")
        );
        // VOLK's wasm32 build has no `volk_32f_x2_dot_prod_32f` and no `volk_32f_s32f_multiply_32f`.
        for k in ["dot_real", "scale"] {
            assert_eq!(comparisons(plan("avx2"), kernel(k)).0, Reference::Volk);
            assert_eq!(
                comparisons(plan("neon"), kernel(k)),
                (Reference::Volk, Vec::new())
            );
            // KFR gates there, our scalar is information.
            assert_eq!(
                comparisons(plan("simd128"), kernel(k)),
                (Reference::Kfr, vec![Reference::Scalar])
            );
        }
        assert_eq!(
            comparisons(plan("simd128"), kernel("dot")),
            (Reference::Kfr, vec![Reference::Volk])
        );
    }

    #[test]
    fn the_oscillators_have_scalar_references_for_their_scalars() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        for level in ["sse2", "neon", "simd128"] {
            for k in ["rotate_cq15", "fm_mod_cq15"] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Scalar, vec![Reference::Cmsis]),
                    "{k} at {level}"
                );
                let scalar = kernel(&format!("{k}_scalar"));
                assert_eq!(scalar.family.measured(), "scalar");
                assert_eq!(
                    comparisons(plan(level), scalar),
                    (Reference::Cmsis, Vec::new())
                );
            }
            for k in ["rotate_scalar", "fm_mod_scalar"] {
                assert_eq!(kernel(k).family.measured(), "scalar");
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::GnuRadio, vec![Reference::Cmsis])
                );
            }
        }
        assert!(
            kernel("rotate_scalar")
                .family
                .measured_at(plan("avx2-runtime"))
        );
    }

    #[test]
    fn the_biquads_are_judged_against_kfr_cmsis_and_their_scalar_entries() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            for k in ["biquad", "biquad_real"] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Kfr, vec![Reference::Cmsis]),
                    "{k} at {level}"
                );
            }
        }
        assert_eq!(
            comparisons(plan("neon"), kernel("biquad_cq15")),
            (Reference::Scalar, vec![Reference::Cmsis])
        );
        let scalar = kernel("biquad_real_q15_scalar");
        assert_eq!(scalar.family.measured(), "scalar");
        assert_eq!(kernel("biquad_real").family.measured(), "ours");
        assert_eq!(
            comparisons(plan("avx512"), scalar),
            (Reference::Cmsis, Vec::new())
        );
        assert!(scalar.family.measured_at(plan("simd128")));
        assert!(scalar.family.measured_at(plan("avx2-runtime")));
        assert!(
            kernel("biquad_real")
                .family
                .measured_at(plan("avx2-runtime"))
        );
    }

    #[test]
    fn the_halfband_entries_are_judged_against_external_references() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            // liquid-dsp's SIMD dot product is the gate of the float kernels.
            assert_eq!(
                comparisons(plan(level), kernel("halfband_decimate")),
                (
                    Reference::Liquid,
                    vec![Reference::OwnKernel("halfband_ref_fir_decimate")]
                ),
                "{level}"
            );
            assert_eq!(
                comparisons(plan(level), kernel("halfband_decimate_real")),
                (Reference::Liquid, Vec::new())
            );
            // libairspy's SSE2 converter is the second gate at `sse2` only (its own entry).
            assert_eq!(
                comparisons(plan(level), kernel("real_to_complex")),
                (
                    Reference::Liquid,
                    vec![Reference::OwnKernel("halfband_ref_shifted")]
                )
            );
            assert_eq!(
                kernel("real_to_complex_airspy")
                    .family
                    .measured_at(plan(level)),
                level == "sse2"
            );
            assert_eq!(
                comparisons(plan(level), kernel("real_to_complex_airspy")),
                (Reference::Libairspy, Vec::new())
            );
            // No library has a Q15 halfband decimator: our scalar gates, the CMSIS-DSP
            // composition is information; `real_to_complex_cq15` has libairspy.
            assert_eq!(
                comparisons(plan(level), kernel("halfband_decimate_real_q15")),
                (Reference::Scalar, vec![Reference::Cmsis])
            );
            assert_eq!(
                comparisons(plan(level), kernel("real_to_complex_cq15")),
                (
                    Reference::Libairspy,
                    vec![
                        Reference::Scalar,
                        Reference::OwnKernel("halfband_ref_shifted_cq15")
                    ]
                )
            );
            // The scalar entries: liquid-dsp's portable dot product, the CMSIS-DSP
            // composition, libairspy's generic code.
            for k in ["halfband_decimate_scalar", "halfband_decimate_real_scalar"] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Liquid, Vec::new())
                );
                assert_eq!(kernel(k).family.measured(), "scalar");
            }
            for k in [
                "halfband_decimate_cq15_scalar",
                "halfband_decimate_real_q15_scalar",
            ] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Cmsis, Vec::new())
                );
            }
            assert_eq!(
                comparisons(plan(level), kernel("real_to_complex_scalar")),
                (Reference::Liquid, vec![Reference::Libairspy])
            );
            assert_eq!(
                comparisons(plan(level), kernel("real_to_complex_cq15_scalar")),
                (Reference::Libairspy, Vec::new())
            );
        }
        // The scalar entries are measured at `avx2-runtime` as the scalar side of R013 there
        // (R014); the workloads of own-kernel comparisons are not.
        for k in ["halfband_decimate_scalar", "real_to_complex_cq15_scalar"] {
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
            assert!(kernel(k).family.measured_at(plan("avx2")), "{k}");
        }
        for k in ["halfband_ref_fir_decimate", "halfband_ref_shifted_cq15"] {
            assert!(!kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
            assert!(kernel(k).family.measured_at(plan("avx2")), "{k}");
        }
        // The own-kernel comparison runs `ours` of the other kernel, and every kernel it names
        // is in the table.
        assert_eq!(Reference::OwnKernel("x").implementation(), "ours");
        assert_eq!(Reference::Libairspy.implementation(), "airspy");
        for spec in &KERNELS {
            if let Some(own) = spec.own {
                assert!(KERNELS.iter().any(|k| k.name == own), "{own}");
            }
        }
    }

    #[test]
    fn the_stereo_entries_are_judged_against_their_references() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            // The VOLK composition gates `stereo_matrix` at every level but `avx512`, where
            // VOLK's interleave is AVX, and `simd128`, where VOLK has only its generic
            // kernels: there KFR's one expression gates, VOLK is information.
            let (gate, extras) = comparisons(plan(level), kernel("stereo_matrix"));
            if matches!(level, "avx512" | "simd128") {
                assert_eq!(gate, Reference::Kfr, "{level}");
                assert_eq!(extras, vec![Reference::Volk], "{level}");
            } else {
                assert_eq!(gate, Reference::Volk, "{level}");
                assert_eq!(extras, Vec::new(), "{level}");
            }
            // No library has the CQ15 matrix of our contract: our scalar, CMSIS-DSP and KFR's
            // doubly saturating composition as information.
            assert_eq!(
                comparisons(plan(level), kernel("stereo_matrix_cq15")),
                (Reference::Scalar, vec![Reference::Cmsis, Reference::Kfr]),
                "{level}"
            );
            // The scalars: CMSIS-DSP on planar data; liquid-dsp's NCO for the f32 loop.
            for k in [
                "stereo_matrix_scalar",
                "stereo_matrix_cq15_scalar",
                "stereo_pll_q15_scalar",
            ] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Cmsis, Vec::new()),
                    "{k} at {level}"
                );
            }
            assert_eq!(
                comparisons(plan(level), kernel("stereo_pll_scalar")),
                (Reference::Liquid, Vec::new()),
                "{level}"
            );
        }
        for k in [
            "stereo_matrix_scalar",
            "stereo_matrix_cq15_scalar",
            "stereo_pll_scalar",
            "stereo_pll_q15_scalar",
        ] {
            assert_eq!(kernel(k).family.measured(), "scalar", "{k}");
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
            assert!(kernel(k).family.measured_at(plan("simd128")), "{k}");
        }
        for k in ["stereo_matrix", "stereo_matrix_cq15"] {
            assert_eq!(kernel(k).family.measured(), "ours", "{k}");
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
        }
        // `stereo_pll` has no SIMD branch: no entry without the suffix.
        assert!(KERNELS.iter().all(|k| k.name != "stereo_pll"));
        assert!(KERNELS.iter().all(|k| k.name != "stereo_pll_q15"));
    }

    #[test]
    fn the_recursion_scalars_are_judged_against_liquid_and_gnu_radio() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        for level in ["sse2", "avx2", "avx512", "neon", "simd128"] {
            for k in ["dc_block_scalar", "dc_block_real_scalar"] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Liquid, Vec::new())
                );
            }
            assert_eq!(
                comparisons(plan(level), kernel("deemphasis_scalar")),
                (Reference::GnuRadio, vec![Reference::Cmsis])
            );
            // KFR's one-section `iir`.
            for k in ["deemphasis", "dc_block", "dc_block_real"] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Kfr, vec![Reference::Scalar]),
                    "{k} at {level}"
                );
            }
        }
        assert_eq!(kernel("deemphasis_scalar").family.measured(), "scalar");
        assert!(
            kernel("dc_block_scalar")
                .family
                .measured_at(plan("avx2-runtime"))
        );
    }

    #[test]
    fn preemph_limit_is_information_against_the_scalar_at_every_level() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            for k in ["preemph_limit", "preemph_limit_q15"] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Scalar, Vec::new()),
                    "{k} at {level}"
                );
            }
        }
        for k in ["preemph_limit", "preemph_limit_q15"] {
            assert_eq!(
                comparisons(plan("avx2-runtime"), kernel(k)).0,
                Reference::OwnLevel("avx2"),
                "{k}"
            );
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
        }
    }

    #[test]
    fn the_am_mod_entries_have_the_comparisons_of_their_decision() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            // No SIMD library has an AM modulator: our scalar, CMSIS-DSP's composition beside
            // the `CQ15` one.
            assert_eq!(
                comparisons(plan(level), kernel("am_mod")),
                (Reference::Scalar, Vec::new()),
                "am_mod at {level}"
            );
            assert_eq!(
                comparisons(plan(level), kernel("am_mod_cq15")),
                (Reference::Scalar, vec![Reference::Cmsis]),
                "am_mod_cq15 at {level}"
            );
            // The scalars: the CMSIS-DSP compositions, liquid-dsp's `ampmodem` (less work) as
            // information.
            assert_eq!(
                comparisons(plan(level), kernel("am_mod_scalar")),
                (Reference::Cmsis, vec![Reference::Liquid]),
                "am_mod_scalar at {level}"
            );
            assert_eq!(
                comparisons(plan(level), kernel("am_mod_cq15_scalar")),
                (Reference::Cmsis, Vec::new()),
                "am_mod_cq15_scalar at {level}"
            );
        }
        for k in ["am_mod", "am_mod_cq15"] {
            assert_eq!(kernel(k).family.measured(), "ours", "{k}");
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
        }
        for k in ["am_mod_scalar", "am_mod_cq15_scalar"] {
            assert_eq!(kernel(k).family.measured(), "scalar", "{k}");
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
        }
        // `ssb_mod` is a block of existing kernels, without an entry of its own.
        assert!(KERNELS.iter().all(|s| !s.name.starts_with("ssb_mod")));
    }

    #[test]
    fn the_noise_reduction_kernels_are_information_against_the_scalar_at_every_level() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        let names = ["noise_blank", "noise_blank_cq15", "auto_notch"];
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            // The receiver blocks against the sum of GNU Radio's blocks on the same input:
            // information, the chain has no acquisition and no lock watches.
            for k in [
                "psk_demod_block",
                "qam_demod_block",
                "qam_mod_block",
                "qam_mod_qam256_block",
                "psk_mod_block",
                "pulse_shape_block",
                "pulse_match_block",
                "symbol_map_block",
                "symbol_map_block_qpsk",
                "symbol_map_block_qam64",
                "symbol_demap_qam16_block",
                "symbol_demap_qam16_block_lut",
                "symbol_demap_qam64_block",
                "symbol_demap_qam64_block_lut",
                "qam_soft_bits_qam16_lut",
                "qam_soft_bits_qam64_lut",
            ] {
                for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                    assert_eq!(
                        comparisons(plan(level), kernel(k)),
                        (Reference::GnuRadio, vec![Reference::Scalar]),
                        "{k} at {level}"
                    );
                }
            }
            // The pulse filters of the blocks against liquid-dsp's `firinterp_crcf` and
            // `firfilt_crcf` with the dot products of the level.
            for k in [
                "pulse_shape_block_liquid",
                "pulse_match_block_liquid",
                "qam_mod_block_liquid",
                "qam_mod_qam256_block_liquid",
                "psk_mod_block_liquid",
                "symbol_map_block_liquid",
                "symbol_map_block_qpsk_liquid",
                "symbol_map_block_qam64_liquid",
                "symbol_demap_qam16_block_liquid",
                "symbol_demap_qam64_block_liquid",
                "qam_soft_bits_qam16_liquid",
                "qam_soft_bits_qam64_liquid",
            ] {
                for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                    assert_eq!(
                        comparisons(plan(level), kernel(k)),
                        (Reference::Liquid, vec![Reference::Scalar]),
                        "{k} at {level}"
                    );
                }
            }
            for k in names {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Scalar, Vec::new()),
                    "{k} at {level}"
                );
            }
        }
        for k in names {
            assert_eq!(
                comparisons(plan("avx2-runtime"), kernel(k)).0,
                Reference::OwnLevel("avx2"),
                "{k}"
            );
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
        }
        // Not accelerated, but a scalar entry: our scalar against
        // itself (information), measured at the levels of the scalar code and paired with the
        // facade entry by the R013 cycle gate.
        for k in names {
            let scalar = format!("{k}_scalar");
            let spec = KERNELS
                .iter()
                .find(|s| s.name == scalar)
                .expect("scalar entry");
            assert_eq!(spec.family, Family::ScalarOwn, "{scalar}");
            assert_eq!(spec.family.measured(), "scalar", "{scalar}");
            for level in ["sse2", "avx2", "neon", "simd128", "scalar-a72"] {
                assert_eq!(
                    comparisons(plan(level), spec),
                    (Reference::Scalar, Vec::new()),
                    "{scalar} at {level}"
                );
            }
            assert!(spec.family.measured_at(plan("avx2-runtime")), "{scalar}");
        }
    }

    #[test]
    fn the_stereo_transmit_kernels_are_information_against_the_scalar_at_every_level() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        let names = [
            "preemph_limit_stereo",
            "stereo_encode",
            "rds_shape",
            "stereo_encode_rds",
        ];
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            for k in names {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Scalar, Vec::new()),
                    "{k} at {level}"
                );
            }
        }
        for k in names {
            assert_eq!(
                comparisons(plan("avx2-runtime"), kernel(k)).0,
                Reference::OwnLevel("avx2"),
                "{k}"
            );
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
        }
        // Not accelerated, but a scalar entry: our scalar against
        // itself (information), measured at the levels of the scalar code and paired with the
        // facade entry by the R013 cycle gate.
        for k in names {
            let scalar = format!("{k}_scalar");
            let spec = KERNELS
                .iter()
                .find(|s| s.name == scalar)
                .expect("scalar entry");
            assert_eq!(spec.family, Family::ScalarOwn, "{scalar}");
            assert_eq!(spec.family.measured(), "scalar", "{scalar}");
            for level in ["sse2", "avx2", "neon", "simd128", "scalar-a72"] {
                assert_eq!(
                    comparisons(plan(level), spec),
                    (Reference::Scalar, Vec::new()),
                    "{scalar} at {level}"
                );
            }
            assert!(spec.family.measured_at(plan("avx2-runtime")), "{scalar}");
        }
    }

    #[test]
    fn the_protocol_entries_are_gated_against_gnu_radio_or_information() {
        // The RDS blocks (B-rds_demod-6, B-rds_decode-5) are information like the framing.
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        let crcs = [
            "crc16_ccitt_false",
            "crc16_x25",
            "crc32",
            "crc24_adsb",
            "bit_scramble_block",
            "bit_descramble_block",
            "bit_scramble_in_place_block",
            "bit_descramble_in_place_block",
            "snr_estimate_block",
            "snr_estimate_block_svr",
        ];
        let framing = [
            "frame_decode",
            "frame_encode_block",
            "frame_decode_block",
            "rds_demod_block",
            "rds_decode_block",
            "morse_encode_block",
            "morse_decode_block",
            "channelize_block",
            "channel_select_block",
            "channel_bank_channelize",
            "channel_bank_ddc",
            "band_pulse_detect_block",
            "symbol_demap_qam256_block",
            "qam_demod_qam256_block",
            "qam_demod_search_block",
            "frame_decode_four_block",
            "iq_offset_block",
            "qam_acquire_block",
            "qam_frame_encode_block",
            "qam_frame_decode_block",
            "noise_block",
            "scramble_block",
            "depuncture_block",
            "bit_deinterleave_block",
            "viterbi_block",
            "spectrum_reduce_block",
            "spectrum_hold_block",
            "spectrum_smooth_block",
            "noise_floor_block",
            "emission_detect_block",
            "signal_stats_block",
            "interval_stats_block",
            "histogram_block",
            "burst_detect_block",
            "snr_estimate_blind_block",
            "symbol_rate_estimate_block",
            "carrier_estimate_block",
            "constellation_stats_block",
            "constellation_stats_lanes_block",
            "rolloff_estimate_block",
            "cumulants_block",
            "cumulants_lanes_block",
            "modulation_estimate_block",
            "cyclic_spectrum_block",
            "cyclic_spectrum_lag_block",
        ];
        let names = crcs.iter().chain(&framing).copied().collect::<Vec<_>>();
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            // The CRCs against GNU Radio's `gr::digital::crc` and the bit scramblers
            // against its `scrambler_bb` and `descrambler_bb`, the SNR estimate against its
            // `mpsk_snr_est_cc`, the framing against our
            // own code (no library has it).
            for k in crcs {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::GnuRadio, vec![Reference::Scalar]),
                    "{k} at {level}"
                );
            }
            for k in framing {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Scalar, Vec::new()),
                    "{k} at {level}"
                );
            }
        }
        for k in names {
            assert_eq!(
                comparisons(plan("avx2-runtime"), kernel(k)).0,
                Reference::OwnLevel("avx2"),
                "{k}"
            );
            assert!(!kernel(k).misaligned, "{k}");
            assert!(
                KERNELS.iter().all(|s| s.name != format!("{k}_scalar")),
                "{k}"
            );
        }
    }

    #[test]
    fn the_symbol_sync_entries_are_information_against_the_scalar_at_every_level() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        // `symbol_sync` (`C32`) and `symbol_sync_real` (`f32`): no library runs the same loop,
        // so both are counted against our own scalar.
        let names = ["symbol_sync", "symbol_sync_real"];
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            for k in names {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Scalar, Vec::new()),
                    "{k} at {level}"
                );
            }
        }
        for k in names {
            assert_eq!(
                comparisons(plan("avx2-runtime"), kernel(k)).0,
                Reference::OwnLevel("avx2"),
                "{k}"
            );
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
            assert!(kernel(k).misaligned, "{k}");
            // Not accelerated: the scalar entry exists only where a library runs a loop
            // that does related work (`symbol_sync_scalar` against GNU Radio's
            // `symbol_sync_cc`).
            let scalar = format!("{k}_scalar");
            assert_eq!(
                KERNELS.iter().any(|s| s.name == scalar),
                k == "symbol_sync",
                "{scalar}"
            );
        }
        // `symbol_sync_scalar` against GNU Radio's `symbol_sync_cc`, judged on every level
        // (the same loop, scalar on both sides; its interpolator does more work).
        assert_eq!(kernel("symbol_sync_scalar").family.measured(), "scalar");
        // `qam_soft_bits` (K-qam_soft_bits-1): the SIMD paths against our own scalar (no library
        // computes the same soft bits), misaligned as the other kernels.
        for k in [
            "qam_soft_bits_qpsk",
            "qam_soft_bits_qam16",
            "qam_soft_bits_qam64",
            "qam_soft_bits_qam256",
            "qam_soft_bits_qam1024",
        ] {
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                // Issue #169: `qam16` and `qam64` are judged against GNU Radio's
                // `calc_soft_dec` (its table and liquid-dsp have entries of their own).
                let want = if matches!(k, "qam_soft_bits_qam16" | "qam_soft_bits_qam64") {
                    (Reference::GnuRadio, vec![Reference::Scalar])
                } else {
                    (Reference::Scalar, Vec::new())
                };
                assert_eq!(comparisons(plan(level), kernel(k)), want, "{k} at {level}");
            }
            assert_eq!(
                comparisons(plan("avx2-runtime"), kernel(k)).0,
                Reference::OwnLevel("avx2"),
                "{k}"
            );
            assert!(kernel(k).misaligned, "{k}");
        }
        // The block `symbol_demap` has entries only for its QAM constellations, which run the
        // kernel `qam_soft_bits` with the block around it (K-qam_soft_bits-1).
        assert!(
            KERNELS
                .iter()
                .filter(|s| s.name.starts_with("symbol_demap"))
                .map(|s| s.name)
                .eq([
                    "symbol_demap_qam16_block",
                    "symbol_demap_qam16_block_lut",
                    "symbol_demap_qam16_block_liquid",
                    "symbol_demap_qam64_block",
                    "symbol_demap_qam64_block_lut",
                    "symbol_demap_qam64_block_liquid",
                    "symbol_demap_qam256_block"
                ])
        );
    }

    #[test]
    fn the_costas_entries_are_information_and_the_scalar_against_gnu_radio() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        // `costas`: not accelerated, the facade entry is counted against our own scalar;
        // `costas_scalar` against GNU Radio's `costas_loop_cc`.
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            assert_eq!(
                comparisons(plan(level), kernel("costas")),
                (Reference::Scalar, Vec::new()),
                "costas at {level}"
            );
            assert_eq!(
                comparisons(plan(level), kernel("costas_scalar")).0,
                Reference::GnuRadio,
                "costas_scalar at {level}"
            );
        }
        assert_eq!(
            comparisons(plan("avx2-runtime"), kernel("costas")).0,
            Reference::OwnLevel("avx2"),
        );
        assert!(kernel("costas").family.measured_at(plan("avx2-runtime")));
        assert!(
            kernel("costas_scalar")
                .family
                .measured_at(plan("avx2-runtime"))
        );
        assert_eq!(kernel("costas_scalar").family.measured(), "scalar");
        for k in ["costas", "costas_scalar"] {
            assert!(kernel(k).misaligned, "{k}");
        }
        // The QAM path of the carrier loop and of the equalizer, the facade entries against
        // our own scalar, the scalars against GNU Radio's `constellation_receiver_cb` and
        // `linear_equalizer` on a `constellation_rect`.
        for (simd, scalar) in [
            ("costas_qam16", "costas_qam16_scalar"),
            ("equalize_qam16", "equalize_qam16_scalar"),
            ("costas_qam64", "costas_qam64_scalar"),
            ("equalize_qam64", "equalize_qam64_scalar"),
            ("costas_qam256", "costas_qam256_scalar"),
            ("equalize_qam256", "equalize_qam256_scalar"),
            ("costas_qam1024", "costas_qam1024_scalar"),
            ("equalize_qam1024", "equalize_qam1024_scalar"),
        ] {
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                // The SIMD entries `equalize_qam16` and `equalize_qam64` are judged against
                // GNU Radio with VOLK's dispatcher where VOLK has SIMD; the
                // others, and `simd128`, against our own scalar.
                let want =
                    if matches!(simd, "equalize_qam16" | "equalize_qam64") && level != "simd128" {
                        (Reference::GnuRadio, vec![Reference::Scalar])
                    } else {
                        (Reference::Scalar, Vec::new())
                    };
                assert_eq!(
                    comparisons(plan(level), kernel(simd)),
                    want,
                    "{simd} at {level}"
                );
                assert_eq!(
                    comparisons(plan(level), kernel(scalar)).0,
                    Reference::GnuRadio,
                    "{scalar} at {level}"
                );
            }
            assert!(kernel(simd).family.measured_at(plan("avx2-runtime")));
            assert!(kernel(scalar).family.measured_at(plan("avx2-runtime")));
            assert_eq!(kernel(scalar).family.measured(), "scalar");
        }
        let limits = Limits::parse(include_str!("../../../benches/limits.json")).unwrap();
        for name in [
            "costas_qam16",
            "costas_qam16_scalar",
            "equalize_qam16",
            "equalize_qam16_scalar",
            "costas_qam64",
            "costas_qam64_scalar",
            "equalize_qam64",
            "equalize_qam64_scalar",
            "costas_qam256",
            "costas_qam256_scalar",
            "equalize_qam256",
            "equalize_qam256_scalar",
            "costas_qam1024",
            "costas_qam1024_scalar",
            "equalize_qam1024",
            "equalize_qam1024_scalar",
        ] {
            for p in PLANS
                .iter()
                .filter(|p| p.role == LevelRole::Simd && kernel(name).family.measured_at(p))
            {
                let Some(limit) = limits.get(name, p.level) else {
                    assert!(
                        p.baseline.is_some(),
                        "{name} at {}: no entry in limits.json",
                        p.level
                    );
                    continue;
                };
                if limit.status == Status::Info {
                    assert!(limit.info_reason.is_some(), "{name} at {}", p.level);
                }
            }
        }
        // The filter design `rrc` is not a kernel and has no entry.
        assert!(KERNELS.iter().all(|s| !s.name.starts_with("rrc")));
    }

    #[test]
    fn the_dot_complex_and_equalize_entries_have_the_comparisons_of_their_decisions() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        // `dot_complex`: VOLK's protokernel without FMA where VOLK's dispatch fuses, with
        // the dispatch as information; VOLK's dispatch elsewhere.
        for level in ["avx2", "neon"] {
            assert_eq!(
                comparisons(plan(level), kernel("dot_complex")),
                (Reference::VolkNoFma, vec![Reference::Volk]),
                "dot_complex at {level}"
            );
        }
        // `differential_detect` and `differential_encode` as `mul`, against VOLK's dispatch.
        for name in ["differential_detect", "differential_encode"] {
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                assert_eq!(
                    comparisons(plan(level), kernel(name)),
                    comparisons(plan(level), kernel("mul")),
                    "{name} at {level}"
                );
            }
        }
        // KFR where VOLK's protokernel is `generic` (`sse2`) or AVX (`avx512`).
        assert_eq!(
            comparisons(plan("sse2"), kernel("dot_complex")),
            (Reference::Kfr, vec![Reference::Volk])
        );
        assert_eq!(
            comparisons(plan("avx512"), kernel("dot_complex")),
            (Reference::Kfr, vec![Reference::Volk, Reference::VolkNoFma])
        );
        assert_eq!(
            comparisons(plan("sse4.2"), kernel("dot_complex")),
            (Reference::Volk, Vec::new())
        );
        // At `simd128` KFR's `dotproduct` gates, VOLK's generic build is information.
        assert_eq!(
            comparisons(plan("simd128"), kernel("dot_complex")),
            (Reference::Kfr, vec![Reference::Volk])
        );
        assert_eq!(
            comparisons(plan("avx2-runtime"), kernel("dot_complex")).0,
            Reference::OwnLevel("avx2")
        );
        // `dot_complex_scalar` against CMSIS-DSP's `arm_cmplx_dot_prod_f32`.
        let scalar = kernel("dot_complex_scalar");
        assert_eq!(scalar.family.measured(), "scalar");
        // `equalize`: the facade against our scalar (information); the scalar entry
        // against GNU Radio's `linear_equalizer` with `adaptive_algorithm_nlms`.
        let eq = kernel("equalize");
        let eq_scalar = kernel("equalize_scalar");
        assert_eq!(eq.family.measured(), "ours");
        assert_eq!(eq_scalar.family.measured(), "scalar");
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            assert_eq!(
                comparisons(plan(level), scalar),
                (Reference::Cmsis, Vec::new()),
                "dot_complex_scalar at {level}"
            );
            // Issue #169: GNU Radio with VOLK's dispatcher is the comparison where VOLK has SIMD
            // implementations, our scalar is information; in the wasm32 build of VOLK (the
            // generic protokernels only) our scalar is the comparison.
            let want = if level == "simd128" {
                (Reference::Scalar, Vec::new())
            } else {
                (Reference::GnuRadio, vec![Reference::Scalar])
            };
            assert_eq!(comparisons(plan(level), eq), want, "equalize at {level}");
            assert_eq!(
                comparisons(plan(level), eq_scalar).0,
                Reference::GnuRadio,
                "equalize_scalar at {level}"
            );
        }
        assert!(eq.family.measured_at(plan("avx2-runtime")));
        assert!(eq_scalar.family.measured_at(plan("avx2-runtime")));
        assert!(scalar.family.measured_at(plan("avx2-runtime")));
        // Every level of the four entries is listed in `benches/limits.json`, the ones that are
        // not judged with an `info_reason`.
        let limits = Limits::parse(include_str!("../../../benches/limits.json")).unwrap();
        for name in [
            "dot_complex",
            "dot_complex_scalar",
            "equalize",
            "equalize_scalar",
        ] {
            for p in PLANS
                .iter()
                .filter(|p| p.role == LevelRole::Simd && kernel(name).family.measured_at(p))
            {
                let Some(limit) = limits.get(name, p.level) else {
                    assert!(
                        p.baseline.is_some(),
                        "{name} at {}: no entry in limits.json",
                        p.level
                    );
                    continue;
                };
                if limit.status == Status::Info {
                    assert!(limit.info_reason.is_some(), "{name} at {}", p.level);
                }
            }
        }
        // The VOLK pins name the complex dot product on every pinned level.
        for pin in [VolkPin::Sse2, VolkPin::Sse42, VolkPin::Avx2, VolkPin::Neon] {
            assert!(
                pin.config().contains("volk_32fc_x2_dot_prod_32fc "),
                "{pin:?}"
            );
        }
        assert!(VOLK_FUNCTIONS.contains(&"volk_32fc_x2_dot_prod_32fc"));
    }

    #[test]
    fn the_fast_convolution_is_judged_against_liquid_on_every_level() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        let limits = Limits::parse(include_str!("../../../benches/limits.json")).unwrap();
        for n in ["n512", "n4096"] {
            let name = format!("xcorr_fft_{n}");
            let simd = kernel(&name);
            let scalar = kernel(&format!("{name}_scalar"));
            assert_eq!(simd.family.measured(), "ours");
            assert_eq!(scalar.family.measured(), "scalar");
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                assert_eq!(
                    comparisons(plan(level), simd),
                    (Reference::Liquid, vec![Reference::Scalar]),
                    "{name} at {level}"
                );
                assert_eq!(
                    comparisons(plan(level), scalar),
                    (Reference::Liquid, Vec::new()),
                    "{name}_scalar at {level}"
                );
            }
            assert!(scalar.family.measured_at(plan("avx2-runtime")));
            for spec in [simd, scalar] {
                for p in PLANS
                    .iter()
                    .filter(|p| p.role == LevelRole::Simd && spec.family.measured_at(p))
                {
                    let limit = limits.get(spec.name, p.level);
                    assert!(
                        limit.is_some(),
                        "{} at {}: no entry in limits.json",
                        spec.name,
                        p.level
                    );
                    if let Some(limit) = limit.filter(|l| l.status == Status::Info) {
                        assert!(limit.info_reason.is_some(), "{} at {}", spec.name, p.level);
                    }
                }
            }
        }
        // No FFTW build on wasm32: liquid's own FFT is no SIMD reference of `simd128`; as the
        // best available opponent it judges there, marked `unequal` (R007).
        let wasm = limits.get("xcorr_fft_n512", "simd128").unwrap();
        assert_eq!(wasm.status, Status::Release);
        assert!(wasm.unequal.is_some());
    }

    #[test]
    fn the_channelizer_is_judged_against_liquid_on_every_level() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        let simd = kernel("channelize");
        let scalar = kernel("channelize_scalar");
        assert_eq!(simd.family.measured(), "ours");
        assert_eq!(scalar.family.measured(), "scalar");
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            assert_eq!(
                comparisons(plan(level), simd),
                (Reference::Liquid, vec![Reference::Scalar]),
                "channelize at {level}"
            );
            assert_eq!(
                comparisons(plan(level), scalar),
                (Reference::Liquid, Vec::new()),
                "channelize_scalar at {level}"
            );
        }
        assert_eq!(
            comparisons(plan("avx2-runtime"), simd).0,
            Reference::OwnLevel("avx2")
        );
        assert!(scalar.family.measured_at(plan("avx2-runtime")));
        let limits = Limits::parse(include_str!("../../../benches/limits.json")).unwrap();
        for name in ["channelize", "channelize_scalar"] {
            for p in PLANS
                .iter()
                .filter(|p| p.role == LevelRole::Simd && kernel(name).family.measured_at(p))
            {
                let limit = limits.get(name, p.level);
                assert!(
                    limit.is_some(),
                    "{name} at {}: no entry in limits.json",
                    p.level
                );
                if let Some(limit) = limit.filter(|l| l.status == Status::Info) {
                    assert!(limit.info_reason.is_some(), "{name} at {}", p.level);
                }
            }
        }
    }

    #[test]
    fn scramble_is_judged_against_the_library_compositions_on_every_level() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        let limits = Limits::parse(include_str!("../../../benches/limits.json")).unwrap();
        // `C32`: the phasor lookup plus VOLK's product without FMA where the level has FMA, VOLK's
        // dispatcher elsewhere; the scalars against VOLK's generic product.
        // KFR at `avx512` (the protokernel without FMA is AVX code), at `sse2` (VOLK's
        // product is `generic` there) and at `simd128`.
        for name in ["scramble_c32_b2", "scramble_c32_b8"] {
            for level in ["avx2", "neon"] {
                assert_eq!(
                    comparisons(plan(level), kernel(name)).0,
                    Reference::VolkNoFma,
                    "{name} at {level}"
                );
            }
            assert_eq!(comparisons(plan("avx512"), kernel(name)).0, Reference::Kfr);
            for level in ["sse2", "sse4.2", "simd128"] {
                let want = if level == "sse4.2" {
                    Reference::Volk
                } else {
                    Reference::Kfr
                };
                assert_eq!(
                    comparisons(plan(level), kernel(name)).0,
                    want,
                    "{name} at {level}"
                );
            }
            let scalar = kernel(&format!("{name}_scalar"));
            assert_eq!(scalar.family.measured(), "scalar");
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                assert_eq!(
                    comparisons(plan(level), scalar),
                    (Reference::VolkGeneric, Vec::new()),
                    "{name}_scalar at {level}"
                );
            }
        }
        // `CQ15`: the same lookup plus CMSIS-DSP's `arm_cmplx_mult_cmplx_q15`, the scalar as
        // information beside it.
        for name in ["scramble_cq15_b2", "scramble_cq15_b8"] {
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                assert_eq!(
                    comparisons(plan(level), kernel(name)),
                    (Reference::Cmsis, vec![Reference::Scalar]),
                    "{name} at {level}"
                );
                assert_eq!(
                    comparisons(plan(level), kernel(&format!("{name}_scalar"))),
                    (Reference::Cmsis, Vec::new()),
                    "{name}_scalar at {level}"
                );
            }
            assert_eq!(
                comparisons(plan("avx2-runtime"), kernel(name)).0,
                Reference::OwnLevel("avx2")
            );
        }
        // GNU Radio's DVB-S2 switch: information (reference does different work), not measured
        // with run-time detection.
        let dvbs2 = kernel("scramble_c32_b2_dvbs2");
        assert_eq!(dvbs2.family.measured(), "ours");
        assert!(!dvbs2.family.measured_at(plan("avx2-runtime")));
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            assert_eq!(
                comparisons(plan(level), dvbs2),
                (Reference::GnuRadio, Vec::new()),
                "scramble_c32_b2_dvbs2 at {level}"
            );
            let limit = limits.get("scramble_c32_b2_dvbs2", level).unwrap();
            assert_eq!(limit.status, Status::Info, "at {level}");
            assert!(
                limit
                    .info_reason
                    .as_deref()
                    .is_some_and(|w| w.contains("reference does different work"))
            );
        }
        for name in [
            "scramble_c32_b1",
            "scramble_c32_b2",
            "scramble_c32_b8",
            "scramble_cq15_b2",
            "scramble_cq15_b8",
            "scramble_c32_b1_scalar",
            "scramble_c32_b2_scalar",
            "scramble_c32_b8_scalar",
            "scramble_cq15_b2_scalar",
            "scramble_cq15_b8_scalar",
            "scramble_c32_b2_dvbs2",
            "scramble_block",
        ] {
            for p in PLANS
                .iter()
                .filter(|p| p.role == LevelRole::Simd && kernel(name).family.measured_at(p))
            {
                assert!(
                    limits.get(name, p.level).is_some(),
                    "{name} at {}: no entry",
                    p.level
                );
            }
        }
    }

    #[test]
    fn scramble_rows_are_fair_and_gated() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        let limits = Limits::parse(include_str!("../../../benches/limits.json")).unwrap();
        // `bits = 1`: the `±1.0` sequence plus VOLK's `volk_32fc_32f_multiply_32fc`
        // through the dispatcher on every level (no FMA in it), the scalar against its generic
        // protokernel. With `scramble_c32_b8` the rows are fair and gated at every level with a
        // SIMD reference.
        // At `avx512` VOLK's best protokernel is AVX: KFR gates there; at `simd128`, where
        // VOLK's wasm32 build is `generic`, KFR's Emscripten build gates.
        let b1 = kernel("scramble_c32_b1");
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            let want = if matches!(level, "avx512" | "simd128") {
                Reference::Kfr
            } else {
                Reference::Volk
            };
            assert_eq!(comparisons(plan(level), b1).0, want, "b1 at {level}");
            assert_eq!(
                comparisons(plan(level), kernel("scramble_c32_b1_scalar")),
                (Reference::VolkGeneric, Vec::new()),
                "b1 scalar at {level}"
            );
        }
        // The scalar entries are information at the SIMD levels and on the proxy (R009). Where
        // VOLK runs its `generic` protokernel (`simd128`, `b8` at `sse2`) KFR's build of the
        // level is the SIMD opponent and judges, so no entry is `unequal`.
        let simd = ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"];
        let scalar = [
            "sse2",
            "sse4.2",
            "avx2",
            "avx512",
            "neon",
            "simd128",
            "scalar-a72",
        ];
        for (name, info, unequal) in [
            ("scramble_c32_b1", &[][..], &[][..]),
            ("scramble_c32_b8", &[][..], &[][..]),
            ("scramble_c32_b1_scalar", &scalar[..], &[][..]),
            ("scramble_c32_b8_scalar", &scalar[..], &[][..]),
        ] {
            let levels: &[&str] = if name.ends_with("_scalar") {
                &scalar
            } else {
                &simd
            };
            for &level in levels {
                let limit = limits.get(name, level).unwrap();
                // `scramble_c32_b8` is `release` at `avx512` too.
                let want = if info.contains(&level) {
                    Status::Info
                } else {
                    Status::Release
                };
                assert_eq!(limit.status, want, "{name} at {level}");
                assert_eq!(
                    limit.unequal.is_some(),
                    unequal.contains(&level),
                    "{name} at {level}"
                );
                assert!(
                    !limit
                        .info_reason
                        .as_deref()
                        .or(limit.waiver.as_deref())
                        .is_some_and(|w| w.contains("reference does less work")),
                    "{name} at {level}"
                );
            }
        }
        // `CQ15` at `bits = 8` stays information: CMSIS-DSP truncates to Q3.13, on the proxy as
        // well; the scalar entry at the SIMD levels is information by R009, which its
        // `info_reason` names.
        for name in ["scramble_cq15_b8", "scramble_cq15_b8_scalar"] {
            for level in [
                "sse2",
                "sse4.2",
                "avx2",
                "avx512",
                "neon",
                "simd128",
                "scalar-a72",
            ] {
                let Some(limit) = limits.get(name, level) else {
                    assert!(!name.ends_with("_scalar") && level == "scalar-a72");
                    continue;
                };
                assert_eq!(limit.status, Status::Info, "{name} at {level}");
                let reason = if name.ends_with("_scalar") && level != "scalar-a72" {
                    "R009"
                } else {
                    "reference does less work"
                };
                assert!(
                    limit
                        .info_reason
                        .as_deref()
                        .is_some_and(|w| w.contains(reason)),
                    "{name} at {level}"
                );
            }
        }
    }

    #[test]
    fn gauss_noise_is_information_against_liquid_on_every_level() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        let limits = Limits::parse(include_str!("../../../benches/limits.json")).unwrap();
        for name in ["gauss_noise_c32", "gauss_noise_f32"] {
            let spec = kernel(name);
            assert_eq!(spec.family.measured(), "ours");
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                assert_eq!(
                    comparisons(plan(level), spec),
                    (Reference::Liquid, vec![Reference::Scalar]),
                    "{name} at {level}"
                );
            }
            assert_eq!(
                comparisons(plan("avx2-runtime"), spec).0,
                Reference::OwnLevel("avx2")
            );
        }
        // `Q15` noise has no library row: the SIMD paths against our own scalar.
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            assert_eq!(
                comparisons(plan(level), kernel("gauss_noise_q15")),
                (Reference::Scalar, Vec::new()),
                "gauss_noise_q15 at {level}"
            );
        }
        // Its scalar entry, the pair of the R013 cycle gate, compares the scalar with
        // itself.
        let spec = kernel("gauss_noise_q15_scalar");
        assert_eq!(spec.family.measured(), "scalar");
        assert!(spec.family.measured_at(plan("avx2-runtime")));
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            assert_eq!(
                comparisons(plan(level), spec),
                (Reference::Scalar, Vec::new()),
                "gauss_noise_q15_scalar at {level}"
            );
        }
        for name in ["gauss_noise_c32_scalar", "gauss_noise_f32_scalar"] {
            let spec = kernel(name);
            assert_eq!(spec.family.measured(), "scalar");
            assert!(spec.family.measured_at(plan("avx2-runtime")));
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                assert_eq!(
                    comparisons(plan(level), spec),
                    (Reference::Liquid, Vec::new()),
                    "{name} at {level}"
                );
            }
        }
        // The rows of GNU Radio's `fastnoise_source` (less work) and of rand_distr's Ziggurat
        // (different work): entries of their own, so that the cycles are simulated against them.
        for (name, reference) in [
            ("gauss_noise_c32_fastnoise", Reference::GnuRadio),
            ("gauss_noise_f32_fastnoise", Reference::GnuRadio),
            ("gauss_noise_f32_ziggurat", Reference::RandDistr),
        ] {
            let spec = kernel(name);
            assert_eq!(spec.family.measured(), "ours");
            assert!(!spec.family.measured_at(plan("avx2-runtime")));
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                assert_eq!(
                    comparisons(plan(level), spec),
                    (reference, Vec::new()),
                    "{name} at {level}"
                );
            }
        }
        assert_eq!(Reference::RandDistr.implementation(), "rand-distr");
        for name in [
            "gauss_noise_c32",
            "gauss_noise_f32",
            "gauss_noise_q15",
            "noise_block",
            "gauss_noise_c32_scalar",
            "gauss_noise_f32_scalar",
            "gauss_noise_q15_scalar",
            "gauss_noise_c32_fastnoise",
            "gauss_noise_f32_fastnoise",
            "gauss_noise_f32_ziggurat",
        ] {
            for p in PLANS
                .iter()
                .filter(|p| p.role == LevelRole::Simd && kernel(name).family.measured_at(p))
            {
                let limit = limits.get(name, p.level);
                let limit = limit.unwrap_or_else(|| panic!("{name} at {}: no entry", p.level));
                // Information at every level against liquid and rand_distr, which do different
                // work, and GNU Radio's `fastnoise_source`, which does less, and for the
                // block, which no library has; the run-time-detection build too, judged against
                // the library of the `avx2` record as every level (R016).
                assert_eq!(limit.status, Status::Info, "{name} at {}", p.level);
                assert!(limit.info_reason.is_some(), "{name} at {}", p.level);
            }
        }
    }

    #[test]
    fn the_fft_scalar_entries_are_judged_against_cmsis_with_the_restore_subtracted() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
            for k in [
                "fft_64_scalar",
                "fft_1024_scalar",
                "fft_4096_scalar",
                "rfft_1024_scalar",
            ] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Cmsis, Vec::new()),
                    "{k} at {level}"
                );
            }
            for k in ["fft_cq15_1024_scalar", "fft_cq15_1024_default_scalar"] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Cmsis, vec![Reference::KissFft]),
                    "{k} at {level}"
                );
            }
        }
        for k in [
            "fft_1024_scalar",
            "fft_cq15_1024_scalar",
            "rfft_1024_scalar",
        ] {
            let family = kernel(k).family;
            assert!(family.is_fft(), "{k}");
            assert_eq!(family.measured(), "scalar", "{k}");
            assert!(family.measured_at(plan("avx2-runtime")), "{k}");
        }
        assert_eq!(kernel("fft_1024").family.measured(), "ours");
    }

    #[test]
    fn the_dot_and_scale_scalars_are_judged_against_cmsis_dsp() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        for k in [
            "dot_scalar",
            "dot_cq15_scalar",
            "dot_real_scalar",
            "dot_real_q15_scalar",
            "scale_scalar",
            "scale_cq15_scalar",
        ] {
            assert_eq!(kernel(k).family.measured(), "scalar", "{k}");
            for level in ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Cmsis, Vec::new()),
                    "{k} at {level}"
                );
            }
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
        }
    }

    #[test]
    fn the_library_audit_comparisons() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        let levels = ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"];
        for level in levels {
            for f in ["cs16", "cs8", "cu8", "real_rs16", "real_rs8", "real_ru8"] {
                let name = format!("convert_out_{f}_scalar");
                assert_eq!(
                    comparisons(plan(level), kernel(&name)),
                    (Reference::VolkGeneric, vec![Reference::Cmsis]),
                    "{name} at {level}"
                );
            }
            for k in ["resample_scalar", "resample_real_scalar"] {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Liquid, vec![Reference::Cmsis]),
                    "{k} at {level}"
                );
            }
            assert_eq!(
                comparisons(plan(level), kernel("quad_demod_scalar")),
                (
                    Reference::VolkGeneric,
                    vec![Reference::GnuRadio, Reference::Cmsis]
                )
            );
            let power_db = match level {
                // KFR at `sse2` and at `simd128`.
                "sse2" | "simd128" => (Reference::Kfr, vec![Reference::Volk]),
                _ => (Reference::Sleef, vec![Reference::Volk]),
            };
            assert_eq!(
                comparisons(plan(level), kernel("power_db")),
                power_db,
                "power_db at {level}"
            );
            let quad = match level {
                "sse2" | "sse4.2" => (Reference::Sleef, vec![Reference::Volk]),
                // KFR's `carg` of the conjugate product at `avx512` and at `simd128`.
                "avx512" | "simd128" => (Reference::Kfr, vec![Reference::Volk]),
                _ => (Reference::Volk, Vec::new()),
            };
            assert_eq!(
                comparisons(plan(level), kernel("quad_demod")),
                quad,
                "quad_demod at {level}"
            );
        }
        // KFR's 16-bit `make_complex` and SLEEF's `sincosf` where SLEEF has a vector
        // extension, our scalar as information.
        for level in levels {
            assert_eq!(
                comparisons(plan(level), kernel("interleave_cq15")),
                (Reference::Kfr, vec![Reference::Scalar]),
                "interleave_cq15 at {level}"
            );
            let want = if level == "simd128" {
                (Reference::Scalar, Vec::new())
            } else {
                (Reference::Sleef, vec![Reference::Scalar])
            };
            assert_eq!(
                comparisons(plan(level), kernel("oscillate")),
                want,
                "oscillate at {level}"
            );
        }
        // Every entry of `KFR_AT_AVX512` that VOLK would judge runs a VOLK protokernel below
        // `avx512` there (or VOLK's AVX protokernel without FMA).
        for name in KFR_AT_AVX512 {
            let spec = kernel(name);
            assert!(spec.family.measured_at(plan("avx512")), "{name}");
            assert_eq!(
                comparisons(plan("avx512"), spec).0,
                Reference::Kfr,
                "{name}"
            );
        }
        assert_eq!(Reference::Sleef.implementation(), "sleef");
        assert_eq!(Reference::Sleef.kind(), ComparisonKind::Library);
        assert_eq!(
            reference_level(Reference::VolkNoFma, plan("avx512"), kernel("mul")),
            Some(SimdLevel::Level("avx2"))
        );
    }

    #[test]
    fn the_two_port_entries_have_the_comparisons_of_their_decisions() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let kernel = |k: &str| KERNELS.iter().find(|s| s.name == k).unwrap();
        let levels = ["sse2", "sse4.2", "avx2", "avx512", "neon", "simd128"];
        // VOLK has the function: the gate at every level, but KFR at `avx512` where VOLK's best
        // protokernel is of a lower level.
        for k in [
            "add",
            "add_cq15",
            "add_real",
            "add_real_q15",
            "mul_real",
            "interleave",
            "deinterleave",
            "deinterleave_cq15",
        ] {
            for level in levels {
                // KFR gates at `avx512` and at `simd128`, VOLK is information.
                if level == "simd128" {
                    assert_eq!(comparisons(plan(level), kernel(k)).0, Reference::Kfr, "{k}");
                    continue;
                }
                let want = if level == "avx512" && KFR_AT_AVX512.contains(&k) {
                    (Reference::Kfr, vec![Reference::Volk])
                } else {
                    (Reference::Volk, Vec::new())
                };
                assert_eq!(comparisons(plan(level), kernel(k)), want, "{k} at {level}");
            }
        }
        // `mul`: VOLK's dispatch, fused where ours is (K-mul-4); its protokernel without FMA as
        // information at those levels.
        // At `sse2` VOLK's machine has only the `generic` protokernel: KFR is the gate, VOLK
        // information.
        assert_eq!(
            comparisons(plan("sse2"), kernel("mul")),
            (Reference::Kfr, vec![Reference::Volk])
        );
        assert_eq!(
            comparisons(plan("avx512"), kernel("mul")),
            (Reference::Kfr, vec![Reference::Volk, Reference::VolkNoFma])
        );
        // At `simd128` KFR gates as well.
        assert_eq!(
            comparisons(plan("simd128"), kernel("mul")),
            (Reference::Kfr, vec![Reference::Volk])
        );
        for level in ["sse4.2", "avx2", "neon"] {
            let (gate, extras) = comparisons(plan(level), kernel("mul"));
            assert_eq!(gate, Reference::Volk, "mul at {level}");
            if matches!(level, "avx2" | "neon") {
                assert_eq!(
                    extras.first(),
                    Some(&Reference::VolkNoFma),
                    "mul at {level}"
                );
            } else {
                assert!(!extras.contains(&Reference::VolkNoFma), "mul at {level}");
            }
        }
        // No library has the function: our scalar, as information.
        for k in ["mul_cq15", "mul_real_q15", "oscillate_cq15"] {
            for level in levels {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Scalar, Vec::new()),
                    "{k} at {level}"
                );
            }
        }
        // The scalars against CMSIS-DSP's generic C; measured at `avx2-runtime` too, as the
        // scalar side of R013 there (R014).
        for k in [
            "add_scalar",
            "add_cq15_scalar",
            "add_real_scalar",
            "add_real_q15_scalar",
            "mul_scalar",
            "mul_cq15_scalar",
            "mul_real_scalar",
            "mul_real_q15_scalar",
            "oscillate_scalar",
            "oscillate_cq15_scalar",
        ] {
            assert_eq!(kernel(k).family.measured(), "scalar", "{k}");
            for level in levels {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::Cmsis, Vec::new()),
                    "{k} at {level}"
                );
            }
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
        }
        // The `interleave` and `deinterleave` scalars against VOLK's `generic` protokernels;
        // measured at `avx2-runtime` too, as the scalar side of R013 there (R014).
        for k in [
            "interleave_scalar",
            "interleave_cq15_scalar",
            "deinterleave_scalar",
            "deinterleave_cq15_scalar",
        ] {
            assert_eq!(kernel(k).family.measured(), "scalar", "{k}");
            for level in levels {
                assert_eq!(
                    comparisons(plan(level), kernel(k)),
                    (Reference::VolkGeneric, Vec::new()),
                    "{k} at {level}"
                );
            }
            assert!(kernel(k).family.measured_at(plan("avx2-runtime")), "{k}");
        }
    }

    #[test]
    fn check_b_takes_the_foreign_opponent_of_the_scalar_entry_where_ours_is_the_comparison() {
        // R007: the SIMD entries whose judged comparison is our own scalar while their
        // `_scalar` entry at the level has a foreign opponent, by level.
        const EVERY_LEVEL: [&str; 35] = [
            "am_mod",
            "am_mod_cq15",
            "biquad_cq15",
            "biquad_real_q15",
            "costas",
            "costas_qam1024",
            "costas_qam16",
            "costas_qam256",
            "costas_qam64",
            "ddc_cq15",
            "dot_cq15",
            "dot_real_q15",
            "duc_cq15",
            "equalize_qam1024",
            "equalize_qam256",
            "fir_cq15",
            "fir_decimate_cq15",
            "fir_interpolate_cq15",
            "fir_interpolate_real_q15",
            "fm_mod_cq15",
            "halfband_decimate_cq15",
            "halfband_decimate_real_q15",
            "mag_sq_q15",
            "mul_cq15",
            "mul_real_q15",
            "oscillate_cq15",
            "power_db_q15",
            "quad_demod_cq15",
            "resample_cq15",
            "resample_real_q15",
            "rotate_cq15",
            "scale_cq15",
            "stereo_matrix_cq15",
            "symbol_sync",
            "window_cq15",
        ];
        const SIMD128_ONLY: [&str; 4] =
            ["equalize", "equalize_qam16", "equalize_qam64", "oscillate"];
        for plan in PLANS
            .iter()
            .filter(|p| p.role == LevelRole::Simd && p.baseline.is_none())
        {
            let mut resolved = Vec::new();
            for spec in KERNELS.iter().filter(|s| measured(plan, s)) {
                let (gate, opponent) = judged_comparison(plan, spec);
                let (own, _) = comparisons(plan, spec);
                if opponent.name == spec.name {
                    assert_eq!(gate, own, "{} at {}", spec.name, plan.level);
                    continue;
                }
                // The opponent is the judged library of the `_scalar` entry at the level.
                assert_eq!(own, Reference::Scalar, "{} at {}", spec.name, plan.level);
                assert_eq!(opponent.name, format!("{}_scalar", spec.name));
                assert!(opponent.family.is_scalar_entry());
                assert_eq!(gate, comparisons(plan, &opponent).0);
                assert_eq!(gate.kind(), ComparisonKind::Library);
                resolved.push(spec.name);
            }
            resolved.sort_unstable();
            let mut want: Vec<&str> = EVERY_LEVEL.to_vec();
            if plan.refs == "wasm32" {
                want.extend(SIMD128_ONLY);
            }
            want.sort_unstable();
            assert_eq!(resolved, want, "{}", plan.level);
        }
        // A level with a baseline is judged through the baseline, and a scalar entry
        // keeps its own comparison.
        let rt = PLANS.iter().find(|p| p.baseline.is_some()).unwrap();
        let biquad = KERNELS.iter().find(|s| s.name == "biquad_cq15").unwrap();
        assert!(matches!(
            judged_comparison(rt, biquad).0,
            Reference::OwnLevel(_)
        ));
        let scalar = KERNELS
            .iter()
            .find(|s| s.name == "biquad_cq15_scalar")
            .unwrap();
        assert_eq!(
            judged_comparison(&PLANS[0], scalar),
            (Reference::Cmsis, *scalar)
        );
    }

    #[test]
    fn both_runs_of_a_measurement_have_arguments_of_the_same_length() {
        let variant = Variant {
            samples: 64,
            misaligned: true,
            explicit_n: true,
        };
        let empty = run_args("fir", "ours", 0, 1024, &variant);
        let full = run_args("fir", "ours", 1024, 1024, &variant);
        assert_eq!(
            empty,
            ["run", "fir", "ours", "0000", "--n", "64", "--misaligned"]
        );
        assert_eq!(
            full,
            ["run", "fir", "ours", "1024", "--n", "64", "--misaligned"]
        );
    }

    #[test]
    fn the_measurement_build_remaps_the_paths_of_the_checkout() {
        let flags = encoded_rustflags(
            "-C target-cpu=x86-64-v3",
            Path::new("/work/my tree"),
            Some(Path::new("/home/u/.cargo")),
        );
        let args: Vec<&str> = flags.to_str().unwrap_or_default().split('\u{1f}').collect();
        assert_eq!(
            args,
            [
                "-C",
                "target-cpu=x86-64-v3",
                "--remap-path-prefix=/work/my tree=/sdrk",
                "--remap-path-prefix=/home/u/.cargo=/cargo",
            ]
        );
        let without_flags = encoded_rustflags("", Path::new("/w"), None);
        assert_eq!(without_flags, "--remap-path-prefix=/w=/sdrk");
    }

    #[test]
    fn the_kernel_table_names_the_kernels_of_the_measurement_binary() {
        let source = include_str!("../../../benches/kernels/src/lib.rs");
        let table = source
            .split("pub const KERNELS")
            .nth(1)
            .and_then(|t| t.split("];").next())
            .unwrap();
        let mut binary: Vec<&str> = table.split('"').skip(1).step_by(2).collect();
        binary.sort_unstable();
        let mut ours: Vec<&str> = KERNELS.iter().map(|k| k.name).collect();
        ours.sort_unstable();
        assert_eq!(binary, ours);
    }

    #[test]
    fn the_kernel_table_is_consistent() {
        let names: Vec<&str> = KERNELS.iter().map(|k| k.name).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len());
        for spec in &KERNELS {
            let scalar = spec.family.is_fft() && spec.family.is_scalar_entry();
            let complex = matches!(spec.family, Family::FftC32 | Family::FftCq15)
                || (scalar && spec.name.starts_with("fft_"));
            let real = spec.family == Family::RealFft || (scalar && spec.name.starts_with("rfft_"));
            assert_eq!(scalar, spec.name.ends_with("_scalar") && (complex || real));
            assert_eq!(complex, spec.name.starts_with("fft_"), "{}", spec.name);
            assert_eq!(real, spec.name.starts_with("rfft_"), "{}", spec.name);
            let fft = spec.family.is_fft();
            assert_eq!(fft, complex || real);
            // The FFT sizes are fixed by the name; their buffers are always aligned.
            assert!(!(fft && spec.misaligned), "{}", spec.name);
        }
    }

    #[test]
    fn the_cpuid_definitions_hide_everything_above_their_level() {
        let leaf1_ecx = |text: &str| -> u32 {
            let line = text.lines().find(|l| l.starts_with("00000001")).unwrap();
            u32::from_str_radix(line.split_whitespace().nth(5).unwrap(), 16).unwrap()
        };
        // SSE3 (bit 0), SSSE3 (9), SSE4.1 (19), SSE4.2 (20), AVX (28): none at sse2.
        let sse2 = leaf1_ecx(CPUID_SSE2);
        assert_eq!(sse2 & (1 | 1 << 9 | 1 << 19 | 1 << 20 | 1 << 28), 0);
        // OSXSAVE (27) keeps cpu_features off the host's /proc/cpuinfo.
        assert_ne!(sse2 & 1 << 27, 0);
        let v2 = leaf1_ecx(CPUID_SSE42);
        assert_eq!(
            v2 & (1 | 1 << 9 | 1 << 19 | 1 << 20 | 1 << 23),
            1 | 1 << 9 | 1 << 19 | 1 << 20 | 1 << 23
        );
        assert_eq!(v2 & (1 << 28 | 1 << 12), 0, "no AVX, no FMA");
    }

    #[test]
    fn the_scalar_levels_measure_the_scalar_code_against_its_opponents_or_its_own_build() {
        let plan = |l: &str| PLANS.iter().find(|p| p.level == l).unwrap();
        let proxy = plan("scalar-a72");
        let neon = plan("neon");
        assert_eq!(proxy.role, LevelRole::Proxy);
        assert!(proxy.rustflags.contains("--cfg sdrk_scalar_only"));
        assert!(proxy.rustflags.contains(NO_VECTORIZER));
        assert_eq!(
            crate::mca::models("scalar-a72").unwrap().reference,
            "cortex-a72"
        );
        for spec in &KERNELS {
            // Only the scalar code, at every level of the scalar code.
            for level in ["scalar-a72", "avx2-novec", "neon-novec"] {
                assert_eq!(
                    measured(plan(level), spec),
                    scalar_code(spec),
                    "{}",
                    spec.name
                );
                assert!(!simd_level(level));
            }
            if !scalar_code(spec) {
                continue;
            }
            // The proxy compares an entry with the opponent it has at `neon`, built as plain
            // scalar C.
            assert_eq!(
                comparisons(proxy, spec),
                comparisons(neon, spec),
                "{}",
                spec.name
            );
            let (gate, _) = comparisons(proxy, spec);
            assert!(
                matches!(
                    reference_level(gate, proxy, spec),
                    None | Some(SimdLevel::Scalar)
                ),
                "{}",
                spec.name
            );
            // The levels with the vectorizers off compare with the same entry of their level.
            assert_eq!(
                comparisons(plan("avx2-novec"), spec),
                (Reference::OwnLevel("avx2"), Vec::new())
            );
            assert_eq!(
                comparisons(plan("neon-novec"), spec),
                (Reference::OwnLevel("neon"), Vec::new())
            );
        }
        for level in ["avx2-novec", "neon-novec"] {
            assert!(plan(level).rustflags.contains(NO_VECTORIZER), "{level}");
        }
        // The proxy is judged (R009); the levels with the vectorizers off are information.
        assert!(!information_level("scalar-a72"));
        assert!(information_level("avx2-novec") && information_level("neon-novec"));
        assert!(!information_level("neon"));
        assert!(simd_level("neon") && simd_level("simd128") && simd_level("avx2-runtime"));
        assert!(is_scalar_entry("add_scalar") && is_scalar_entry("gauss_noise_q15_scalar"));
        assert!(!is_scalar_entry("add") && !is_scalar_entry("crc32"));
    }
}
