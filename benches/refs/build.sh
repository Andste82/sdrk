#!/usr/bin/env bash
# Builds the C reference libraries of `cargo xtask count` from pinned release tarballs.
#
#   benches/refs/build.sh <x86_64|aarch64|aarch64-scalar|wasm32|cortex-m4> <prefix>
#
# xtask runs this script before it builds the measurement binary of a platform; it returns at
# once when <prefix> already holds a build of this script with the same compilers. CI caches
# <prefix>. Every tarball is checked against its SHA-256 before it is unpacked.
#
# The references are bench-only: never linked into the library crates or published, the GPL
# ones (FFTW, the GNU Radio sources such as gr-agc.c) included.
#
# | Library | Version | License | Platforms | Use |
# | --- | --- | --- | --- | --- |
# | VOLK | 3.3.0 | LGPL-3.0-or-later | x86_64, aarch64 (shared, CMake Release, no ORC); wasm32 (the `generic` protokernels, static, see volk-wasm.c; since the fallback round with the multiply, log2, scalar multiply and add, dot product and 8i-to-16i kernels; also the complex and real adds, the real and complex multiplies, the saturated 16-bit add and the 16-bit complex deinterleave; since #406 the K = 7, rate 1/2 Viterbi decoder) | the reference of the streaming kernels and of `viterbi_k7n2`; VOLK's generic `multiply_conjugate` in gr-quad-demod.c |
# | FFTW | 3.3.10 | GPL-2.0-or-later | x86_64 (one library per level: `--enable-sse2` for `sse2` and `sse4.2`, also `--enable-avx --enable-avx2` for `avx2`, also `--enable-avx512` for `avx512`, the -march of the level), aarch64 (`--enable-neon`); static, single precision | the C32 FFT reference at `sse2`, the real-input one at `sse2` and `sse4.2`, the FFT of the channelizer and fast-convolution references, information on `neon` |
# | KissFFT | 131.1.0 | BSD-3-Clause | all (static, `FIXED_POINT=16`) | the CQ15 FFT reference |
# | Ne10 | 1f059a7 (last commit of the archived repository) | BSD-3-Clause | aarch64 (static, DSP module) | the CQ15 FFT reference on `neon`, KissFFT as information there |
# | VOLK generic | 3.3.0 (the `generic` protokernels of `volk_32f_x2_interleave_32fc`, `volk_32fc_deinterleave_32f_x2`, `volk_16ic_deinterleave_16i_x2`, `volk_32fc_x2_multiply_32fc`, `volk_32fc_32f_multiply_32fc`, `volk_8u_x4_conv_k7_r2_8u`, and their 16-bit interleave loop), see volk-generic.c | LGPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one library per level) | the scalar references of the `interleave` and `deinterleave` scalars, with a phasor lookup (or a `±1.0` sequence at `bits = 1`) of the `C32` `scramble` scalar, and with the traceback of the measurement binary of `viterbi_k7n2_scalar` |
# | VOLK without FMA | 3.3.0 (the protokernels of `volk_32fc_x2_multiply_32fc`, `volk_32fc_x2_multiply_conjugate_32fc` and `volk_32fc_x2_dot_prod_32fc` without fused operations: `u_avx` on x86_64, `neon` on aarch64), see volk-nofma.c | LGPL-3.0-or-later | x86_64 (`avx2`, `avx512`), aarch64 (`neon`) (static, one library per level) | information for `mul` `C32` and the gate of `dot_complex` at the levels where VOLK's dispatcher picks a fused implementation, the gate of `differential_detect` at `avx2` and `neon` |
# | GNU Radio `agc_cc` | main at ec1bf15 (agc.h of gr-analog), see gr-agc.c | GPL-3.0-or-later | all (static, one object file) | the reference of the `C32` `agc` |
# | GNU Radio `costas_loop_cc` | main at ec1bf15 (costas_loop_cc_impl.cc of gr-digital, control_loop of gr-blocks), see gr-costas.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the reference of `costas_scalar` |
# | GNU Radio `symbol_sync_cc` | main at ec1bf15 (symbol_sync_cc_impl.cc, clock_tracking_loop.cc and .h, the Gardner detector of timing_error_detector.cc and .h, interpolating_resampler.cc with the MMSE 8-tap interpolator and its table of gr-filter, VOLK's generic `volk_32fc_32f_dot_prod_32fc`), see gr-symbol-sync.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the reference of `symbol_sync_scalar` (reference does different work: an 8-tap MMSE interpolator against our 4-point Lagrange polynomial); with `fir_filter_ccf` and the QPSK `constellation_decoder_cb` of gr-psk-chain.c the chain `psk_demod_block` is counted against, as information |
# | GNU Radio `linear_equalizer` | main at ec1bf15 (linear_equalizer_impl.cc and the NLMS of adaptive_algorithm_nlms.h of gr-digital, the decision of constellation_qpsk, fir_filter_ccc of gr-filter, VOLK's generic dot products), see gr-equalizer.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the reference of `equalize_scalar` |
# | GNU Radio `constellation_receiver_cb` and `linear_equalizer` on a `constellation_rect` | main at ec1bf15 (constellation_receiver_cb_impl.cc, the `constellation_rect` decision and `decision_maker_pe` of constellation.cc, linear_equalizer_impl.cc with adaptive_algorithm_nlms.h of gr-digital, control_loop of gr-blocks, VOLK's generic dot products), see gr-constellation.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the references of `costas_qam16_scalar`, `equalize_qam16_scalar`, `costas_qam64_scalar`, `equalize_qam64_scalar`, `costas_qam256_scalar` and `equalize_qam256_scalar` |
# | GNU Radio `fastnoise_source_f` and `fastnoise_source_c` | main at ec1bf15 (fastnoise_source_impl.cc of gr-analog, xoroshiro128p.h of gnuradio-runtime; the pool filled by a stand-in for `gr::random::gasdev`), see gr-fastnoise.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the information reference of `gauss_noise` (reference does less work: one copy from a precomputed pool per sample) |
# | GNU Radio `dvbs2_physical_cc` PL scrambling | main at ec1bf15 (the per-symbol switch on `R_n` of `general_work` in dvbs2_physical_cc_impl.cc of gr-dtv), see gr-dvbs2-plscramble.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the information reference of `scramble` at `bits = 2` (reference does different work: a switch per symbol on a precomputed `int` sequence) |
# | GNU Radio `pwr_squelch_cc` | main at ec1bf15 (squelch_base_cc_impl.cc and pwr_squelch_cc_impl of gr-analog), see gr-squelch.c | GPL-3.0-or-later | all (static, one object file) | the reference of the `C32` `squelch` |
# | GNU Radio `rotator` | main at ec1bf15 (rotator.h of gr-blocks, the scalar `rotate`), see gr-rotator.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the scalar reference of the `C32` `rotate` scalar |
# | GNU Radio `frequency_modulator_fc` | main at ec1bf15 (frequency_modulator_fc_impl.cc of gr-analog with `gr::fxpt` and its sine table), see gr-fm-mod.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the scalar reference of `fm_mod` |
# | GNU Radio `quadrature_demod_cf` | main at ec1bf15 (quadrature_demod_cf_impl.cc of gr-analog, `fast_atan2f` of gnuradio-runtime, VOLK's generic `multiply_conjugate`), see gr-quad-demod.c and gr-fast-atan2f.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, two object files) | the scalar reference of `quad_demod` |
# | GNU Radio `fm_deemph` | main at ec1bf15 (fm_emph.py of gr-analog, `iir_filter_ffd` of gr-filter), see gr-deemph.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the scalar reference of `deemphasis` |
# | GNU Radio `crc` | main at ec1bf15 (crc.cc and crc.h of gr-digital, the generic table-driven CRC), see gr-crc.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the reference of the CRCs of `sdrk-proto` (`crc16_ccitt_false`, `crc16_x25`, `crc32`, `crc24_adsb`) |
# | GNU Radio `scrambler_bb` and `descrambler_bb` | main at ec1bf15 (scrambler_bb_impl.cc, descrambler_bb_impl.cc and lfsr.h of gr-digital, the multiplicative scrambler with `__builtin_parityl`), see gr-scrambler.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the scalar reference of `bit_scramble_block` and `bit_descramble_block` |
# | GNU Radio `mpsk_snr_est_cc` with the estimators M2M4 and SVR | main at ec1bf15 (mpsk_snr_est_cc_impl.cc and mpsk_snr_est.cc of gr-digital, `abs` as `cabsf`), see gr-snr-est.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the references of `snr_estimate_block` (M2M4) and `snr_estimate_block_svr` (SVR) |
# | GNU Radio `moving_average_ff` and `moving_average_cc` | main at ec1bf15 (moving_average_impl.cc of gr-blocks, vector length 1), see gr-moving-average.c | GPL-3.0-or-later | x86_64, aarch64, wasm32 (static, one object file) | the reference of `moving_sum` and `moving_sum_c32` and of their scalars (the same running sum, formed anew at the start of every call instead of every `L` outputs, and a product with the scale per output) |
# | liquid-dsp `iirfilt` DC blocker | 1.8.3 (iirfilt.proto.c and dotprod.proto.c, portable dot products), see liquid-dcblock.c and liquid-dotprod.c | MIT | x86_64, aarch64, wasm32 (static, two object files) | the scalar reference of `dc_block` and `dc_block_real` |
# | liquid-dsp `ampmodem` (DSB with carrier) | 1.8.3 (ampmodem.c: `ampmodem_modulate` and `_modulate_block` of `LIQUID_AMPMODEM_DSB`), see liquid-ampmodem.c | MIT | x86_64, aarch64, wasm32 (static, one object file) | the scalar reference of the `C32` `am_mod` scalar |
# | liquid-dsp `randnf` and `crandnf` | 1.8.3 (randn.c: `randnf`, `crandnf`; rand.c: `randf` over libc `rand()`), see liquid-randn.c | MIT | x86_64, aarch64, wasm32 (static, one object file) | the information reference of `gauss_noise` (reference does different work: libc `rand()`, `f32` Box-Muller, no random access) |
# | liquid-dsp halfband decimators | 1.8.3 (the release tarball: `resamp2.proto.c`, `firhilb.proto.c`, the dot products `dotprod_crcf.c` and `dotprod_rrrf.c` with their SSE, AVX, AVX-512F and NEON loops, the window buffers and the support files), see liquid-halfband.c | MIT | x86_64, aarch64, wasm32 (static, one library per level, built from the unpacked release) | the reference of `halfband_decimate` (`resamp2_crcf`), `halfband_decimate_real` (`resamp2_rrrf`) and `real_to_complex` (`firhilbf`) with the SIMD dot product of the level (the portable loop at `simd128`), and the scalar reference of their scalars (the portable dot product) |
# | liquid-dsp `firpfbch2_crcf` (analysis channelizer, output rate 2 Fs / M) | 1.8.3 (the release tarball: `firpfbch2.proto.c` with the window buffers and dot products of the halfband library, and liquid's FFT `fftf.c`, `fft_utilities.c` with `dotprod_cccf.c` and `modular_arithmetic.c`), see liquid-channelizer.c | MIT | x86_64, aarch64, wasm32 (in the halfband library of each level) | the reference of `channelize` (the SIMD dot product of the level and FFTW 3.3.10, liquid's default build where FFTW is found; on wasm32 liquid's own FFT) and of `channelize_scalar` (the portable dot product and liquid's own FFT) |
# | liquid-dsp `fftfilt_cccf` (FFT-based FIR filter, overlap-add with a transform of 2 n points per block of n samples) | 1.8.3 (the release tarball: `fftfilt.proto.c` with liquid's FFT of the channelizer row above), see liquid-fftfilt.c | MIT | x86_64, aarch64, wasm32 (in the halfband library of each level) | the reference of `xcorr_fft_n512` and `xcorr_fft_n4096` (FFTW 3.3.10; on wasm32 liquid's own FFT, information) and of their `_scalar` entries (liquid's own FFT) |
# | liquid-dsp `nco_crcf` (`LIQUID_VCO_INTERP`) | 1.8.3 (nco.proto.c: the interpolated sine table, `_sincos`, `_adjust_frequency`, `_adjust_phase`, `_constrain` and `_step`), see liquid-nco.c | MIT | x86_64, aarch64, wasm32 (static, one object file) | the scalar reference of the `f32` `stereo_pll` scalar (the loop gains of SDRk applied through `_adjust_frequency` and `_adjust_phase`) |
# | libairspy | 1.0.10 (iqconverter_float.c and iqconverter_int16.c; the last release under the MIT licence, later ones are under a restrictive licence and must not be used) | MIT | x86_64, aarch64, wasm32 (static, one library per level), see airspy-iqconv.c | the SSE2 reference of the `C32` `real_to_complex` and information next to the scalar; the `CQ15` `real_to_complex` (`iqconverter_int16`, a lower accuracy class), conversion only, without `remove_dc` |
# | KFR | 7.2.0 | GPL-2.0-or-later | x86_64 (one library per level), aarch64 (clang++), wasm32 (clang++, KFR's Emscripten configuration: `sse41` over the SSE headers of Emscripten); the header-only `kfr::iir`, see kfr-biquad.cpp, and its element-wise expressions, see kfr-ops.cpp (libkfrops-<level>.a) | the SIMD reference of `biquad` and `biquad_real`, of `dc_block`, `dc_block_real` and `deemphasis` (one section), of the entries whose VOLK protokernel is generic at `sse2` or below `avx512`, of `interleave_cq15`, and of the element-wise entries at `simd128` |
# | SLEEF | 3.9.0 | BSL-1.0 | x86_64, aarch64 (CMake, static, libm only, one build per level with the -march of the level; on aarch64 cross-compiled with the host tools of a native configuration), see sleef-ops.c | the SIMD references of `power_db` (`Sleef_log10f*_u10`), `quad_demod` at `sse2` and `sse4.2` (`Sleef_atan2f4_u10`) and `oscillate` (`Sleef_sincosf*_u10`) |
# | CMSIS-DSP | 1.18.0 | Apache-2.0 | x86_64, aarch64, wasm32 (one library per level), generic C; cortex-m4 with the DSP extension and the FPU (biquads only); see cmsis-biquad.c and cmsis-dsp.c | the scalar reference of the biquad scalars; the gate of `biquad` and `biquad_real` at `simd128`; the comparison of the Cortex-M4 report; the scalar references of the fallback round (conversions, products, magnitudes, sine and arc tangent, logarithm, FIR filters, FFTs: libcmsisdsp-<level>.a); the composition `arm_clip_f32`, `arm_scale_f32`, `arm_offset_f32` of the `C32` `am_mod` scalar |
# | wasi-sdk sysroot | 34.0 | Apache-2.0 WITH LLVM-exception (libc++), the licenses of wasi-libc | wasm32 (headers only: libc++ and wasi-libc for the KFR shim, which needs no C++ run-time library) | KFR needs a C++ standard library |
# | Emscripten | 6.0.12 | MIT or NCSA | wasm32 (headers only: the `*intrin.h` of system/include/compat, SSE written with SIMD128) | KFR's x86 code on wasm32, as emcc builds it with `-msse4.1 -msimd128` |
# | CMSIS 6 (CMSIS-Core) | 6.3.0 | Apache-2.0 | cortex-m4 (headers only: `cmsis_compiler.h` and the intrinsics such as `__SMLALD` that CMSIS-DSP uses with the DSP extension) | needed by CMSIS-DSP outside its host configuration |
#
# The libraries are linked only into the measurement binary of `benches/kernels`, which is
# built on the measuring machine and never distributed; none of them is a dependency of a
# library crate of SDRk.
# KFR on wasm32 is its own Emscripten configuration (`-msse4.1 -msimd128`) and no strawman: its
# filter is written with clang's vector extensions, which clang compiles to SIMD128 directly;
# KFR's generic architecture does not compile in 7.2.0.
#
# Compilers: x86_64 `${CC:-gcc}`/`${CXX:-g++}`, aarch64 `aarch64-linux-gnu-gcc`/`-g++` (KFR with
# `${KFR_AARCH64_CXX:-clang++} --target=aarch64-linux-gnu`: GCC rejects KFR's NEON code), wasm32
# `${WASM_CC:-clang}` with the wasi-libc headers (KFR with `${WASM_CXX:-clang++}` and the wasi-sdk
# sysroot above), cortex-m4 `${M4_CC:-arm-none-eabi-gcc}` with the
# newlib headers (`libnewlib-arm-none-eabi`: CMSIS-DSP includes `string.h` and `math.h`; the
# biquad sources need only `memset`, which `compiler_builtins` of the Rust workload provides).
# Their versions are part of the stamp and of <prefix>/refs.json, which xtask copies into the
# results; the count jobs of CI pin them with a container image and an apt snapshot (see
# .github/workflows/ci.yml).
#
# Needs curl, sha256sum, tar, make, cmake, ninja and python3 with mako (VOLK), and for the
# platforms aarch64, wasm32 and cortex-m4 the cross compilers above. Environment:
# SDRK_REFS_DOWNLOADS (download cache, default <prefix>/../downloads), SDRK_REFS_JOBS (default 2).
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "usage: $0 <x86_64|aarch64|aarch64-scalar|wasm32|cortex-m4> <prefix>" >&2
    exit 2
fi
platform=$1
mkdir -p "$2"
prefix=$(cd "$2" && pwd)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
downloads=${SDRK_REFS_DOWNLOADS:-$prefix/../downloads}
jobs=${SDRK_REFS_JOBS:-2}

VOLK_VERSION=3.3.0
VOLK_URL=https://github.com/gnuradio/volk/releases/download/v$VOLK_VERSION/volk-$VOLK_VERSION.tar.gz
VOLK_SHA256=89d11c8c8d4213b1b780354cfdbda1fed0c0b65c82847e710638eb3e21418628
FFTW_VERSION=3.3.10
FFTW_URL=https://www.fftw.org/fftw-$FFTW_VERSION.tar.gz
FFTW_SHA256=56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467
KISSFFT_VERSION=131.1.0
KISSFFT_URL=https://github.com/mborgerding/kissfft/archive/refs/tags/$KISSFFT_VERSION.tar.gz
KISSFFT_SHA256=76c1aac87ddb7258f34b08a13f0eebf9e53afa299857568346aa5c82bcafaf1a
NE10_COMMIT=1f059a764d0e1bc2481c0055c0e71538470baa83
NE10_URL=https://github.com/projectNe10/Ne10/archive/$NE10_COMMIT.tar.gz
NE10_SHA256=faf28b2555105224eb76968bad555f7df32cb5b5580b40ed974bbaa2e997f480
KFR_VERSION=7.2.0
KFR_URL=https://github.com/kfrlib/kfr/archive/refs/tags/$KFR_VERSION.tar.gz
KFR_SHA256=4f1603d5b6e609c25d25cff58fe7154a371583fd6d379615b342e44223be0763
CMSISDSP_VERSION=1.18.0
CMSISDSP_URL=https://github.com/ARM-software/CMSIS-DSP/archive/refs/tags/v$CMSISDSP_VERSION.tar.gz
CMSISDSP_SHA256=b60944180f51f9bb50df1a8cccad19d7c1ef8c14ed13da50b9b3f141032c3f56
# The CMSIS release that was current when CMSIS-DSP 1.18.0 came out (2026-09-10).
CMSISCORE_VERSION=6.3.0
CMSISCORE_URL=https://github.com/ARM-software/CMSIS_6/archive/refs/tags/v$CMSISCORE_VERSION.tar.gz
CMSISCORE_SHA256=331df74000876b8fb07933658cbf402c4d9f831b429258792d2c34ab5a6c5bf7
# KFR on wasm32: the C++ standard library of wasi-sdk and the SSE headers of Emscripten, the
# releases that were current when KFR 7.2.0 came out (2026-10-12).
WASISYSROOT_VERSION=34.0
WASISYSROOT_URL=https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-34/wasi-sysroot-$WASISYSROOT_VERSION.tar.gz
WASISYSROOT_SHA256=9d813544eeebe38b7b8f2244ed591de46b6db812c6dd1a257ff9f0d2a905a2be
EMSCRIPTEN_VERSION=6.0.12
EMSCRIPTEN_URL=https://github.com/emscripten-core/emscripten/archive/refs/tags/$EMSCRIPTEN_VERSION.tar.gz
EMSCRIPTEN_SHA256=795ef929e4dee52bf03de3742c4252bb121e742afac896378d969b5da2db86eb
# liquid-dsp (the halfband decimators; the DC blocker below is vendored from the same release).
LIQUID_VERSION=1.8.3
LIQUID_URL=https://github.com/jgaeddert/liquid-dsp/archive/refs/tags/v$LIQUID_VERSION.tar.gz
LIQUID_SHA256=18fa83b73db8bb6fe6ea0376e4b5aecf8645970f4604d10d9dadbf609f3f95e2
# SLEEF: the vectorized math functions of power_db, quad_demod and oscillate.
SLEEF_VERSION=3.9.0
SLEEF_URL=https://github.com/shibatch/sleef/archive/refs/tags/$SLEEF_VERSION.tar.gz
SLEEF_SHA256=af60856abac08a3b5e72a8d156dd71fec1f7ac23de8ee67793f45f9edcdf0908
# libairspy: the last release under the MIT licence.
AIRSPY_VERSION=1.0.10
AIRSPY_URL=https://github.com/airspy/airspyone_host/archive/refs/tags/v$AIRSPY_VERSION.tar.gz
AIRSPY_SHA256=fcca23911c9a9da71cebeffeba708c59d1d6401eec6eb2dd73cae35b8ea3c613

# The flags of the plain scalar C of the proxy `scalar-a72`: no Advanced SIMD and no
# vectorizer, so that the scalar opponents are compared scalar with scalar.
SCALAR_FLAGS="-march=armv8-a+nosimd -fno-tree-vectorize"

# The optimisation flags of the libraries built here without their own build system or with a
# build system that would tune for the build machine (FFTW adds -mtune=native otherwise).
OPT_FLAGS="-O3 -fomit-frame-pointer -fstrict-aliasing"

case $platform in
    x86_64)
        cc=${CC:-gcc}
        cxx=${CXX:-g++}
        kfr_cxx=$cxx
        ar=${AR:-ar}
        ;;
    aarch64)
        cc=aarch64-linux-gnu-gcc
        cxx=aarch64-linux-gnu-g++
        kfr_cxx="${KFR_AARCH64_CXX:-clang++} --target=aarch64-linux-gnu"
        ar=aarch64-linux-gnu-ar
        ;;
    # The microcontroller proxy (`scalar-a72`): the scalar references only, built
    # as plain scalar C for AArch64 without Advanced SIMD (SCALAR_FLAGS); no VOLK library (its
    # headers only), no FFTW, Ne10, KFR or SLEEF. The compilers are those of aarch64 (the
    # manifest names them as there; no C++ is compiled).
    aarch64-scalar)
        cc=aarch64-linux-gnu-gcc
        cxx=aarch64-linux-gnu-g++
        kfr_cxx="${KFR_AARCH64_CXX:-clang++} --target=aarch64-linux-gnu"
        ar=aarch64-linux-gnu-ar
        ;;
    wasm32)
        cc="${WASM_CC:-clang} --target=wasm32-wasip1"
        cxx=""
        kfr_cxx="${WASM_CXX:-clang++} --target=wasm32-wasip1"
        ar=${WASM_AR:-llvm-ar}
        ;;
    cortex-m4)
        cc=${M4_CC:-arm-none-eabi-gcc}
        cxx=""
        kfr_cxx=""
        ar=${M4_AR:-arm-none-eabi-ar}
        ;;
    *)
        echo "unknown platform $platform" >&2
        exit 2
        ;;
esac

version_of() { $1 --version 2>/dev/null | head -n 1; }
cc_version=$(version_of "${cc%% *}")
cxx_version=""
if [ -n "$cxx" ]; then
    cxx_version=$(version_of "$cxx")
fi
kfr_cxx_version=""
if [ -n "$kfr_cxx" ]; then
    kfr_cxx_version=$(version_of "${kfr_cxx%% *}")
fi

stamp="$prefix/refs.stamp"
want=$( (cat "${BASH_SOURCE[0]}" "$here/volk-wasm.c" "$here/gr-agc.c" "$here/gr-squelch.c" "$here/kfr-biquad.cpp" "$here/kfr-ops.cpp" "$here/sleef-ops.c" "$here/liquid-rresamp.c" "$here/cmsis-biquad.c" "$here/cmsis-m4-heap.c" \
    "$here/cmsis-dsp.c" "$here/gr-rotator.c" "$here/gr-fm-mod.c" "$here/gr-quad-demod.c" "$here/gr-fast-atan2f.c" "$here/gr-deemph.c" "$here/gr-crc.c" "$here/gr-scrambler.c" "$here/gr-snr-est.c" "$here/gr-moving-average.c" \
    "$here/liquid-dotprod.c" "$here/liquid-dcblock.c" "$here/liquid-halfband.c" "$here/liquid-fir.c" "$here/liquid-nco.c" "$here/liquid-ampmodem.c" "$here/liquid-randn.c" "$here/gr-fastnoise.c" "$here/gr-dvbs2-plscramble.c" "$here/airspy-iqconv.c" \
    "$here/volk-nofma.c" "$here/volk-generic.c" "$here/gr-costas.c" "$here/gr-equalizer.c" "$here/gr-constellation.c" "$here/liquid-channelizer.c" "$here/liquid-fftfilt.c" "$here/gr-symbol-sync.c" "$here/gr-psk-chain.c" "$here/gr-fir.c" "$here/gr-chunks.c" "$here/gr-softdec.c" "$here/liquid-modem.c" "$here/gr-fir-volk.h"; echo "$platform|$cc_version|$cxx_version|$kfr_cxx_version") | sha256sum | cut -d ' ' -f 1)
if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$want" ]; then
    exit 0
fi
echo "==> building the C references for $platform into $prefix"
rm -rf "$prefix/lib" "$prefix/include" "$prefix/refs.json" "$stamp"
work="$prefix/build"
rm -rf "$work"
mkdir -p "$work" "$downloads" "$prefix/lib/pkgconfig" "$prefix/include"

# fetch <url> <sha256> <file name>: downloads into the cache once, then checks the checksum.
fetch() {
    local file="$downloads/$3"
    if [ ! -f "$file" ]; then
        curl -fsSL --retry 3 "$1" -o "$file.part"
        mv "$file.part" "$file"
    fi
    echo "$2  $file" | sha256sum -c --quiet -
}

# unpack <file name> <directory>: the tarball's single top-level directory becomes <directory>.
unpack() {
    mkdir -p "$work/$2"
    tar -xzf "$downloads/$1" -C "$work/$2" --strip-components=1
}

build_volk() {
    fetch "$VOLK_URL" "$VOLK_SHA256" "volk-$VOLK_VERSION.tar.gz"
    unpack "volk-$VOLK_VERSION.tar.gz" volk
    local toolchain=()
    if [ "$platform" = aarch64 ]; then
        toolchain=(-DCMAKE_TOOLCHAIN_FILE="$work/volk/cmake/Toolchains/aarch64-linux-gnu.cmake")
    else
        toolchain=(-DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx")
    fi
    cmake -S "$work/volk" -B "$work/volk-build" -G Ninja "${toolchain[@]}" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
        -DENABLE_TESTING=OFF -DENABLE_MODTOOL=OFF -DENABLE_ORC=OFF >"$work/volk-configure.log"
    grep -m 1 'Available machines' "$work/volk-configure.log" || true
    cmake --build "$work/volk-build" -j "$jobs" >"$work/volk-build.log"
    cmake --install "$work/volk-build" >/dev/null
}

# The headers and the protokernels of the VOLK release without a library (the proxy
# `scalar-a72`: the GNU Radio references include VOLK's generic protokernels).
unpack_volk() {
    fetch "$VOLK_URL" "$VOLK_SHA256" "volk-$VOLK_VERSION.tar.gz"
    unpack "volk-$VOLK_VERSION.tar.gz" volk
}

# The generic protokernels of VOLK for wasm32, where VOLK has no machine of its own.
build_volk_wasm() {
    fetch "$VOLK_URL" "$VOLK_SHA256" "volk-$VOLK_VERSION.tar.gz"
    unpack "volk-$VOLK_VERSION.tar.gz" volk
    local flags="-O3 -msimd128"
    $cc $flags -DSDRK_VOLK_FLAGS="\"$cc_version: $flags\"" -DSDRK_VOLK_VERSION="\"$VOLK_VERSION\"" \
        -I "$work/volk/include" -I "$work/volk/kernels" -c "$here/volk-wasm.c" -o "$work/volk-wasm.o"
    $ar rcs "$prefix/lib/libvolk.a" "$work/volk-wasm.o"
    cat >"$prefix/lib/pkgconfig/volk.pc" <<EOF
prefix=$prefix
libdir=\${prefix}/lib

Name: volk
Description: The generic protokernels of VOLK $VOLK_VERSION for wasm32 (benches/refs/volk-wasm.c)
Version: $VOLK_VERSION
Libs: -L\${libdir} -lvolk
EOF
}

# FFTW, one library per level on x86_64 (libfftw3f-<level>.a), so that a level is compared with
# FFTW's codelets of that level (the maintainer's measurement order of 2026-11-24):
# `fftw_simd <level>` are the configure options of the SIMD codelets FFTW has up to the level
# (FFTW has none for SSE3 to SSE4.2, so `sse4.2` has the SSE2 codelets of `sse2`), compiled with
# the `-march` of the level (biquad_levels) for the rest of the library. FFTW selects among the
# enabled codelets from the CPUID at run time (the CPU of the level's profiler). On aarch64 one
# library with the NEON codelets (libfftw3f-neon.a).
fftw_simd() {
    case $1 in
        sse2 | sse4.2) echo "--enable-sse2" ;;
        avx2) echo "--enable-sse2 --enable-avx --enable-avx2" ;;
        avx512) echo "--enable-sse2 --enable-avx --enable-avx2 --enable-avx512" ;;
        neon) echo "--enable-neon" ;;
    esac
}

build_fftw() {
    fetch "$FFTW_URL" "$FFTW_SHA256" "fftw-$FFTW_VERSION.tar.gz"
    local host=() entry level march simd dir
    if [ "$platform" = aarch64 ]; then
        host=(--host=aarch64-linux-gnu)
    fi
    for entry in $(biquad_levels); do
        level=${entry%%:*}
        march=${entry#*:}
        march=${march//,/ }
        read -r -a simd <<<"$(fftw_simd "$level")"
        dir="fftw-$level"
        unpack "fftw-$FFTW_VERSION.tar.gz" "$dir"
        (cd "$work/$dir" && ./configure "${host[@]}" --prefix="$work/$dir-install" --libdir="$work/$dir-install/lib" \
            --enable-float "${simd[@]}" --enable-static --disable-shared --disable-fortran \
            --disable-doc --disable-threads CC="$cc" CFLAGS="$OPT_FLAGS $march" >"$work/$dir-configure.log")
        make -C "$work/$dir" -j "$jobs" >"$work/$dir-build.log"
        make -C "$work/$dir" install >/dev/null
        cp "$work/$dir-install/lib/libfftw3f.a" "$prefix/lib/libfftw3f-$level.a"
        cp "$work/$dir-install/include/fftw3.h" "$prefix/include/"
        rm -rf "$work/$dir"
    done
}

build_kissfft() {
    fetch "$KISSFFT_URL" "$KISSFFT_SHA256" "kissfft-$KISSFFT_VERSION.tar.gz"
    unpack "kissfft-$KISSFFT_VERSION.tar.gz" kissfft
    local flags="-O3"
    if [ "$platform" = wasm32 ]; then
        flags="-O3 -msimd128"
    elif [ "$platform" = aarch64-scalar ]; then
        flags="-O3 $SCALAR_FLAGS"
    fi
    $cc $flags -DFIXED_POINT=16 -I "$work/kissfft" -c "$work/kissfft/kiss_fft.c" -o "$work/kiss_fft.o"
    $ar rcs "$prefix/lib/libkissfft16.a" "$work/kiss_fft.o"
    cp "$work/kissfft/kiss_fft.h" "$prefix/include/"
    KISSFFT_FLAGS="$flags -DFIXED_POINT=16"
}

build_ne10() {
    fetch "$NE10_URL" "$NE10_SHA256" "Ne10-$NE10_COMMIT.tar.gz"
    unpack "Ne10-$NE10_COMMIT.tar.gz" ne10
    NE10_LINUX_TARGET_ARCH=aarch64 cmake -S "$work/ne10" -B "$work/ne10-build" -G Ninja \
        -DCMAKE_TOOLCHAIN_FILE="$work/ne10/GNUlinux_config.cmake" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_BUILD_TYPE=Release -DGNULINUX_PLATFORM=ON -DNE10_LINUX_TARGET_ARCH=aarch64 \
        -DNE10_ENABLE_DSP=ON -DNE10_ENABLE_MATH=OFF -DNE10_ENABLE_IMGPROC=OFF \
        -DNE10_ENABLE_PHYSICS=OFF -DNE10_BUILD_UNIT_TEST=OFF -DNE10_BUILD_EXAMPLES=OFF \
        -DNE10_BUILD_SHARED=OFF >"$work/ne10-configure.log"
    cmake --build "$work/ne10-build" -j "$jobs" >"$work/ne10-build.log"
    cp "$(find "$work/ne10-build" -name libNE10.a | head -n 1)" "$prefix/lib/"
}

# The loop of GNU Radio's agc_cc, compiled with the generic flags of GNU Radio's own build.
build_gr_agc() {
    GR_AGC_FLAGS="-O3"
    if [ "$platform" = wasm32 ]; then
        GR_AGC_FLAGS="-O3 -msimd128"
    elif [ "$platform" = aarch64-scalar ]; then
        GR_AGC_FLAGS="-O3 $SCALAR_FLAGS"
    fi
    $cc $GR_AGC_FLAGS -c "$here/gr-agc.c" -o "$work/gr-agc.o"
    $ar rcs "$prefix/lib/libgragc.a" "$work/gr-agc.o"
}

# The loop of GNU Radio's pwr_squelch_cc, compiled with the same generic flags.
build_gr_squelch() {
    $cc $GR_AGC_FLAGS -c "$here/gr-squelch.c" -o "$work/gr-squelch.o"
    $ar rcs "$prefix/lib/libgrsquelch.a" "$work/gr-squelch.o"
}

# The scalar references of the fallback round from GNU Radio, compiled with the same generic
# flags as agc_cc: the scalar rotator, frequency_modulator_fc, quadrature_demod_cf (with
# fast_atan2f in an object file of its own, as in libgnuradio-runtime, and VOLK's generic
# multiply_conjugate from the unpacked VOLK release, so it runs after build_volk or
# build_volk_wasm) and the IIR filter of fm_deemph. One library per block.
build_gr_scalar() {
    local volk_inc=(-I "$work/volk/include" -I "$work/volk/kernels")
    $cc $GR_AGC_FLAGS -c "$here/gr-rotator.c" -o "$work/gr-rotator.o"
    $ar rcs "$prefix/lib/libgrrotator.a" "$work/gr-rotator.o"
    $cc $GR_AGC_FLAGS -c "$here/gr-fm-mod.c" -o "$work/gr-fm-mod.o"
    $ar rcs "$prefix/lib/libgrfmmod.a" "$work/gr-fm-mod.o"
    $cc $GR_AGC_FLAGS "${volk_inc[@]}" -c "$here/gr-quad-demod.c" -o "$work/gr-quad-demod.o"
    $cc $GR_AGC_FLAGS -c "$here/gr-fast-atan2f.c" -o "$work/gr-fast-atan2f.o"
    $ar rcs "$prefix/lib/libgrquaddemod.a" "$work/gr-quad-demod.o" "$work/gr-fast-atan2f.o"
    $cc $GR_AGC_FLAGS -c "$here/gr-deemph.c" -o "$work/gr-deemph.o"
    $ar rcs "$prefix/lib/libgrdeemph.a" "$work/gr-deemph.o"
}

# The loop of GNU Radio's symbol_sync_cc (Gardner, MMSE 8-tap), compiled with the same generic
# flags as agc_cc: the reference of the symbol_sync scalar; with it fir_filter_ccf and the QPSK
# constellation_decoder_cb (gr-psk-chain.c), the other blocks of the receiver chain that
# psk_demod_block is counted against.
build_gr_symbol_sync() {
    $cc $GR_AGC_FLAGS -c "$here/gr-symbol-sync.c" -o "$work/gr-symbol-sync.o"
    $cc $GR_AGC_FLAGS -c "$here/gr-psk-chain.c" -o "$work/gr-psk-chain.o"
    $cc $GR_AGC_FLAGS -I "$work/volk/include" -I "$work/volk/kernels" -c "$here/gr-fir.c" -o "$work/gr-fir.o"
    $cc $GR_AGC_FLAGS -c "$here/gr-chunks.c" -o "$work/gr-chunks.o"
    $cc $GR_AGC_FLAGS -c "$here/gr-softdec.c" -o "$work/gr-softdec.o"
    $ar rcs "$prefix/lib/libgrsymsync.a" "$work/gr-symbol-sync.o" "$work/gr-psk-chain.o" "$work/gr-fir.o" "$work/gr-chunks.o" "$work/gr-softdec.o"
}

# The loop of GNU Radio's costas_loop_cc, compiled with the same generic flags as agc_cc: the
# reference of the costas scalar.
build_gr_costas() {
    $cc $GR_AGC_FLAGS -c "$here/gr-costas.c" -o "$work/gr-costas.o"
    $ar rcs "$prefix/lib/libgrcostas.a" "$work/gr-costas.o"
}

# The loop of GNU Radio's linear_equalizer with the NLMS of adaptive_algorithm_nlms and VOLK's
# generic dot products from the unpacked VOLK release (so it runs after build_volk or
# build_volk_wasm), compiled with the same generic flags as agc_cc: the reference of the
# equalize scalar.
build_gr_equalizer() {
    $cc $GR_AGC_FLAGS -I "$work/volk/include" -I "$work/volk/kernels" -c "$here/gr-equalizer.c" -o "$work/gr-equalizer.o"
    $ar rcs "$prefix/lib/libgrequalizer.a" "$work/gr-equalizer.o"
}

# The same two files with VOLK's dispatcher instead of the generic protokernels
# (-DSDRK_GR_VOLK, gr-fir-volk.h: the aligned tap copies and the dispatched dot products of
# GNU Radio's fir_filter on a machine with SIMD), linked to libvolk at run time, so the
# volk_config of the level selects the implementation: the references of the SIMD entries
# `equalize`, `equalize_qam16` and `equalize_qam64`. Every exported name gets the prefix
# sdrk_gr_volk_ so that it can sit next to the generic build in one binary.
build_gr_volk_equalizers() {
    local f names defs
    for f in gr-equalizer gr-constellation gr-fir; do
        names=$(grep -o 'sdrk_gr_[a-z0-9_]*' "$here/$f.c" | sort -u)
        defs=()
        for n in $names; do
            defs+=("-D$n=sdrk_gr_volk_${n#sdrk_gr_}")
        done
        $cc $GR_AGC_FLAGS -DSDRK_GR_VOLK "${defs[@]}" -I "$here" -I "$prefix/include" -I "$work/volk/include" -I "$work/volk/kernels" \
            -c "$here/$f.c" -o "$work/$f-volk.o"
    done
    $ar rcs "$prefix/lib/libgrvolk.a" "$work/gr-equalizer-volk.o" "$work/gr-constellation-volk.o" "$work/gr-fir-volk.o"
}

# GNU Radio's square-QAM receivers (constellation_receiver_cb and linear_equalizer on a
# constellation_rect) with VOLK's generic dot products from the unpacked VOLK release (so it runs
# after build_volk or build_volk_wasm), compiled with the same generic flags as agc_cc: the
# references of the QAM paths of the costas and equalize scalars.
build_gr_constellation() {
    $cc $GR_AGC_FLAGS -I "$work/volk/include" -I "$work/volk/kernels" -c "$here/gr-constellation.c" -o "$work/gr-constellation.o"
    $ar rcs "$prefix/lib/libgrconstellation.a" "$work/gr-constellation.o"
}

# GNU Radio's generic CRC (gr::digital::crc of gr-digital), compiled with the same generic
# flags as agc_cc: the reference of the CRCs of sdrk-proto.
build_gr_crc() {
    $cc $GR_AGC_FLAGS -c "$here/gr-crc.c" -o "$work/gr-crc.o"
    $ar rcs "$prefix/lib/libgrcrc.a" "$work/gr-crc.o"
}

# GNU Radio's multiplicative scrambler and descrambler (scrambler_bb and descrambler_bb of
# gr-digital with gr::digital::lfsr), compiled with the same generic flags as agc_cc: the scalar
# reference of the blocks bit_scramble and bit_descramble.
build_gr_scrambler() {
    $cc $GR_AGC_FLAGS -c "$here/gr-scrambler.c" -o "$work/gr-scrambler.o"
    $ar rcs "$prefix/lib/libgrscrambler.a" "$work/gr-scrambler.o"
}

# GNU Radio's SNR estimator block (mpsk_snr_est_cc of gr-digital with the estimators M2M4 and
# SVR of mpsk_snr_est.cc), compiled with the same generic flags as agc_cc: the reference of the
# block snr_estimate.
build_gr_snr_est() {
    $cc $GR_AGC_FLAGS -c "$here/gr-snr-est.c" -o "$work/gr-snr-est.o"
    $ar rcs "$prefix/lib/libgrsnrest.a" "$work/gr-snr-est.o"
}

# GNU Radio's moving_average_ff and moving_average_cc (gr-blocks), compiled with the same generic
# flags as agc_cc: the reference of moving_sum and its scalar.
build_gr_moving_average() {
    $cc $GR_AGC_FLAGS -c "$here/gr-moving-average.c" -o "$work/gr-moving-average.o"
    $ar rcs "$prefix/lib/libgrmovingaverage.a" "$work/gr-moving-average.o"
}

# liquid-dsp's DC blocker (iirfilt with its portable dot products, liquid-dcblock.c and
# liquid-dotprod.c), with liquid's own optimisation level (-O3 in its CMakeLists.txt), the
# generic flags of the GNU Radio references.
build_liquid_dcblock() {
    $cc $GR_AGC_FLAGS -c "$here/liquid-dotprod.c" -o "$work/liquid-dotprod.o"
    $cc $GR_AGC_FLAGS -c "$here/liquid-dcblock.c" -o "$work/liquid-dcblock.o"
    $ar rcs "$prefix/lib/libliquiddc.a" "$work/liquid-dotprod.o" "$work/liquid-dcblock.o"
}

# liquid-dsp's interpolated-table NCO (nco_crcf of type LIQUID_VCO_INTERP, liquid-nco.c), with
# liquid's own optimisation level and the generic flags of the GNU Radio references.
build_liquid_nco() {
    $cc $GR_AGC_FLAGS -c "$here/liquid-nco.c" -o "$work/liquid-nco.o"
    $ar rcs "$prefix/lib/libliquidnco.a" "$work/liquid-nco.o"
}

# liquid-dsp's amplitude modulator (ampmodem of type LIQUID_AMPMODEM_DSB with the carrier,
# liquid-ampmodem.c), with the same generic flags.
build_liquid_ampmodem() {
    $cc $GR_AGC_FLAGS -c "$here/liquid-ampmodem.c" -o "$work/liquid-ampmodem.o"
    $ar rcs "$prefix/lib/libliquidam.a" "$work/liquid-ampmodem.o"
}

# liquid-dsp's Gaussian generators (randnf and crandnf over libc rand(), liquid-randn.c), with the
# same generic flags.
build_liquid_randn() {
    $cc $GR_AGC_FLAGS -c "$here/liquid-randn.c" -o "$work/liquid-randn.o"
    $ar rcs "$prefix/lib/libliquidrandn.a" "$work/liquid-randn.o"
}

# The work loop of GNU Radio's fastnoise_source_f and fastnoise_source_c (gr-fastnoise.c), with
# the same generic flags as agc_cc.
build_gr_fastnoise() {
    $cc $GR_AGC_FLAGS -c "$here/gr-fastnoise.c" -o "$work/gr-fastnoise.o"
    $ar rcs "$prefix/lib/libgrfastnoise.a" "$work/gr-fastnoise.o"
}

# The per-symbol PL scrambling switch of GNU Radio's dvbs2_physical_cc (gr-dvbs2-plscramble.c),
# with the same generic flags as agc_cc.
build_gr_dvbs2() {
    $cc $GR_AGC_FLAGS -c "$here/gr-dvbs2-plscramble.c" -o "$work/gr-dvbs2-plscramble.o"
    $ar rcs "$prefix/lib/libgrdvbs2.a" "$work/gr-dvbs2-plscramble.o"
}

# The levels of the biquad references with their instruction-set flags: those of the measured
# SDRk level (the `-C target-cpu` of xtask's plan), so that a reference uses what the level
# allows and nothing above it. A comma stands for a space (the list is split at spaces); the
# Cortex-M4 entry is the M4F of the report with its DSP extension and its single-precision FPU.
biquad_levels() {
    case $platform in
        x86_64) echo "sse2:-march=x86-64 sse4.2:-march=x86-64-v2 avx2:-march=x86-64-v3 avx512:-march=sapphirerapids" ;;
        aarch64) echo "neon:-march=armv8-a" ;;
        aarch64-scalar) echo "scalar-a72:${SCALAR_FLAGS// /,}" ;;
        wasm32) echo "simd128:-msimd128" ;;
        cortex-m4) echo "cortex-m4:-mcpu=cortex-m4,-mfpu=fpv4-sp-d16,-mfloat-abi=hard,-mthumb" ;;
    esac
}

# The common flags of the biquad references: no contraction into FMA (R079 forbids it on our
# side, so neither side may fuse).
BIQUAD_OPT="-O3 -ffp-contract=off"
# KFR without exceptions, RTTI and thread-safe statics: the shim then needs no C++ run-time
# library (its filter loop throws nothing).
KFR_CXX_FLAGS="-std=c++20 -fno-exceptions -fno-rtti -fno-threadsafe-statics"
CMSISDSP_SOURCES="arm_biquad_cascade_df2T_f32 arm_biquad_cascade_df2T_init_f32 arm_biquad_cascade_stereo_df2T_f32 arm_biquad_cascade_stereo_df2T_init_f32 arm_biquad_cascade_df1_q15 arm_biquad_cascade_df1_init_q15"
# The configuration of CMSIS-DSP's own CMake build for a host (its Python wrapper): no CMSIS
# Core, generic C, loop unrolling on (the default of its option LOOPUNROLL).
CMSISDSP_DEFINES="-D__GNUC_PYTHON__ -DARM_MATH_LOOPUNROLL"
# On the Cortex-M4 the configuration of a device build: CMSIS-Core instead of __GNUC_PYTHON__,
# so that arm_math_types.h sets ARM_MATH_DSP from __ARM_FEATURE_DSP and the Q15 cascade takes its
# DSP-extension path (__SMLAD, __SMLALD, __PKHBT on two samples per word); loop unrolling on.
if [ "$platform" = cortex-m4 ]; then
    CMSISDSP_DEFINES="-DARM_MATH_LOOPUNROLL"
fi

# CMSIS-DSP's biquad cascades (no CMake: the six sources and the handles of cmsis-biquad.c),
# one library per level: libcmsisbq-<level>.a. Generic C on the hosts; on the Cortex-M4 with
# CMSIS-Core and the bump allocator of cmsis-m4-heap.c (there is no C library on the target).
build_cmsis_biquad() {
    fetch "$CMSISDSP_URL" "$CMSISDSP_SHA256" "CMSIS-DSP-$CMSISDSP_VERSION.tar.gz"
    mkdir -p "$work/cmsis"
    tar -xzf "$downloads/CMSIS-DSP-$CMSISDSP_VERSION.tar.gz" -C "$work/cmsis" --strip-components=1 \
        "CMSIS-DSP-$CMSISDSP_VERSION/Include" "CMSIS-DSP-$CMSISDSP_VERSION/PrivateInclude" \
        "CMSIS-DSP-$CMSISDSP_VERSION/Source/FilteringFunctions"
    local inc=(-I "$work/cmsis/Include" -I "$work/cmsis/PrivateInclude")
    if [ "$platform" = cortex-m4 ]; then
        fetch "$CMSISCORE_URL" "$CMSISCORE_SHA256" "CMSIS_6-$CMSISCORE_VERSION.tar.gz"
        mkdir -p "$work/cmsis-core"
        tar -xzf "$downloads/CMSIS_6-$CMSISCORE_VERSION.tar.gz" -C "$work/cmsis-core" --strip-components=4 \
            "CMSIS_6-$CMSISCORE_VERSION/CMSIS/Core/Include"
        inc+=(-I "$work/cmsis-core")
    fi
    local entry level march dir src objects
    for entry in $(biquad_levels); do
        level=${entry%%:*}
        march=${entry#*:}
        march=${march//,/ }
        dir="$work/cmsis-$level"
        objects=()
        mkdir -p "$dir"
        for src in $CMSISDSP_SOURCES; do
            $cc $BIQUAD_OPT $march $CMSISDSP_DEFINES "${inc[@]}" \
                -c "$work/cmsis/Source/FilteringFunctions/$src.c" -o "$dir/$src.o"
            objects+=("$dir/$src.o")
        done
        if [ "$platform" = cortex-m4 ]; then
            $cc $BIQUAD_OPT $march -c "$here/cmsis-m4-heap.c" -o "$dir/heap.o"
            objects+=("$dir/heap.o")
        fi
        $cc $BIQUAD_OPT $march $CMSISDSP_DEFINES "${inc[@]}" -c "$here/cmsis-biquad.c" -o "$dir/handles.o"
        $ar rcs "$prefix/lib/libcmsisbq-$level.a" "${objects[@]}" "$dir/handles.o"
    done
}

# The CMSIS-DSP sources of the scalar references of the fallback round (below Source/), with
# the sources they need (arm_sqrt_q31, arm_divide_q15, arm_abs_q15, the radix kernels, the
# bit reversals and the common tables and constant structures of the transforms).
CMSISDSP_SCALAR_SOURCES="SupportFunctions/arm_q7_to_float SupportFunctions/arm_q15_to_float SupportFunctions/arm_q7_to_q15
    SupportFunctions/arm_float_to_q15 SupportFunctions/arm_float_to_q7 SupportFunctions/arm_q15_to_q7
    BasicMathFunctions/arm_dot_prod_f32 BasicMathFunctions/arm_dot_prod_q15 BasicMathFunctions/arm_scale_f32
    BasicMathFunctions/arm_scale_q15 BasicMathFunctions/arm_mult_f32 BasicMathFunctions/arm_mult_q15
    BasicMathFunctions/arm_abs_q15 BasicMathFunctions/arm_add_q15 BasicMathFunctions/arm_offset_q15
    BasicMathFunctions/arm_clip_f32 BasicMathFunctions/arm_offset_f32
    BasicMathFunctions/arm_add_f32 BasicMathFunctions/arm_sub_f32 BasicMathFunctions/arm_sub_q15
    ComplexMathFunctions/arm_cmplx_dot_prod_f32 ComplexMathFunctions/arm_cmplx_dot_prod_q15
    ComplexMathFunctions/arm_cmplx_mult_real_f32 ComplexMathFunctions/arm_cmplx_mult_real_q15
    ComplexMathFunctions/arm_cmplx_mult_cmplx_f32 ComplexMathFunctions/arm_cmplx_mult_cmplx_q15
    ComplexMathFunctions/arm_cmplx_conj_f32 ComplexMathFunctions/arm_cmplx_mag_squared_f32
    ComplexMathFunctions/arm_cmplx_mag_squared_q15 ComplexMathFunctions/arm_cmplx_mag_f32 ComplexMathFunctions/arm_cmplx_mag_q15
    ControllerFunctions/arm_sin_cos_f32 ControllerFunctions/arm_sin_cos_q31
    FastMathFunctions/arm_sin_f32 FastMathFunctions/arm_cos_f32 FastMathFunctions/arm_sin_q15 FastMathFunctions/arm_cos_q15
    FastMathFunctions/arm_atan2_f32 FastMathFunctions/arm_atan2_q15 FastMathFunctions/arm_vlog_f32
    FastMathFunctions/arm_sqrt_q31 FastMathFunctions/arm_divide_q15
    FilteringFunctions/arm_fir_f32 FilteringFunctions/arm_fir_q15 FilteringFunctions/arm_fir_init_f32 FilteringFunctions/arm_fir_init_q15
    FilteringFunctions/arm_fir_decimate_f32 FilteringFunctions/arm_fir_decimate_q15
    FilteringFunctions/arm_fir_decimate_init_f32 FilteringFunctions/arm_fir_decimate_init_q15
    FilteringFunctions/arm_fir_interpolate_f32 FilteringFunctions/arm_fir_interpolate_q15
    FilteringFunctions/arm_fir_interpolate_init_f32 FilteringFunctions/arm_fir_interpolate_init_q15
    TransformFunctions/arm_cfft_f32 TransformFunctions/arm_cfft_q15 TransformFunctions/arm_cfft_radix8_f32
    TransformFunctions/arm_cfft_radix4_q15 TransformFunctions/arm_bitreversal TransformFunctions/arm_bitreversal2
    TransformFunctions/arm_cfft_init_f32 TransformFunctions/arm_rfft_fast_f32 TransformFunctions/arm_rfft_fast_init_f32
    CommonTables/arm_common_tables CommonTables/arm_const_structs"

# The scalar references from CMSIS-DSP (generic C with the defines and
# flags of the biquad references), one library per level: libcmsisdsp-<level>.a with the
# sources above and the handles of cmsis-dsp.c. Not on the Cortex-M4 (its report compares the
# biquads only). Runs after build_cmsis_biquad, which unpacks the headers.
build_cmsis_dsp() {
    local dirs=() src
    for src in $CMSISDSP_SCALAR_SOURCES; do
        dirs+=("CMSIS-DSP-$CMSISDSP_VERSION/Source/${src%%/*}")
    done
    tar -xzf "$downloads/CMSIS-DSP-$CMSISDSP_VERSION.tar.gz" -C "$work/cmsis" --strip-components=1 \
        $(printf '%s\n' "${dirs[@]}" | sort -u)
    local inc=(-I "$work/cmsis/Include" -I "$work/cmsis/PrivateInclude")
    local entry level march dir objects pids
    for entry in $(biquad_levels); do
        level=${entry%%:*}
        march=${entry#*:}
        march=${march//,/ }
        dir="$work/cmsisdsp-$level"
        mkdir -p "$dir"
        objects=()
        pids=()
        # The sources are independent: compile them $jobs at a time.
        for src in $CMSISDSP_SCALAR_SOURCES; do
            $cc $BIQUAD_OPT $march $CMSISDSP_DEFINES "${inc[@]}" \
                -c "$work/cmsis/Source/$src.c" -o "$dir/${src##*/}.o" &
            pids+=($!)
            objects+=("$dir/${src##*/}.o")
            if [ ${#pids[@]} -ge "$jobs" ]; then
                wait "${pids[0]}"
                pids=("${pids[@]:1}")
            fi
        done
        for pid in "${pids[@]}"; do
            wait "$pid"
        done
        $cc $BIQUAD_OPT $march $CMSISDSP_DEFINES "${inc[@]}" -c "$here/cmsis-dsp.c" -o "$dir/handles.o"
        $ar rcs "$prefix/lib/libcmsisdsp-$level.a" "${objects[@]}" "$dir/handles.o"
    done
}

# The flags of KFR on wasm32 beyond those of the level. KFR has no wasm32 code of its own: its
# CMake build for Emscripten sets KFR_ARCH=sse41 and compiles with `-msse4.1 -msimd128`, which
# emcc turns into the macros below and Emscripten's SSE headers (SSE intrinsics written with
# SIMD128). KFR_WASM_FLAGS repeats that with the headers of the pinned Emscripten release and the
# libc++ and wasi-libc headers of the pinned wasi-sdk sysroot. Without exceptions and RTTI the
# shim needs no library of either: it calls aligned_alloc and free of the Rust target's wasi-libc.
# KFR's generic architecture is no alternative: it does not compile in 7.2.0 (bitshuffle.hpp
# names an intr::bitpermute_pair that only the x86 and ARM code define).
KFR_WASM_FLAGS=""
prepare_kfr_wasm() {
    fetch "$WASISYSROOT_URL" "$WASISYSROOT_SHA256" "wasi-sysroot-$WASISYSROOT_VERSION.tar.gz"
    fetch "$EMSCRIPTEN_URL" "$EMSCRIPTEN_SHA256" "emscripten-$EMSCRIPTEN_VERSION.tar.gz"
    local sysroot="$work/wasi-sysroot" sse="$work/emscripten-sse"
    mkdir -p "$sysroot" "$sse"
    tar -xzf "$downloads/wasi-sysroot-$WASISYSROOT_VERSION.tar.gz" -C "$sysroot" --strip-components=1 \
        "wasi-sysroot-$WASISYSROOT_VERSION/include/wasm32-wasip1" \
        "wasi-sysroot-$WASISYSROOT_VERSION/include/c++"
    tar -xzf "$downloads/emscripten-$EMSCRIPTEN_VERSION.tar.gz" -C "$sse" --strip-components=4 \
        --wildcards "emscripten-$EMSCRIPTEN_VERSION/system/include/compat/*intrin.h"
    KFR_WASM_FLAGS="--sysroot=$sysroot -nostdinc++ -isystem $sysroot/include/wasm32-wasip1/noeh/c++/v1"
    KFR_WASM_FLAGS+=" -isystem $sysroot/include/c++/v1 -isystem $sse"
    KFR_WASM_FLAGS+=" -D__SSE__=1 -D__SSE2__=1 -D__SSE3__=1 -D__SSSE3__=1 -D__SSE4_1__=1"
}

# KFR's `iir` (header-only, see kfr-biquad.cpp), one library per level: libkfrbq-<level>.a.
build_kfr_biquad() {
    fetch "$KFR_URL" "$KFR_SHA256" "kfr-$KFR_VERSION.tar.gz"
    mkdir -p "$work/kfr"
    tar -xzf "$downloads/kfr-$KFR_VERSION.tar.gz" -C "$work/kfr" --strip-components=1 \
        "kfr-$KFR_VERSION/include"
    if [ "$platform" = wasm32 ]; then
        prepare_kfr_wasm
    fi
    local entry level march
    for entry in $(biquad_levels); do
        level=${entry%%:*}
        march=${entry#*:}
        $kfr_cxx $KFR_CXX_FLAGS $BIQUAD_OPT $march $KFR_WASM_FLAGS -I "$work/kfr/include" \
            -c "$here/kfr-biquad.cpp" -o "$work/kfr-$level.o"
        $ar rcs "$prefix/lib/libkfrbq-$level.a" "$work/kfr-$level.o"
        # KFR's element-wise expressions (kfr-ops.cpp), the references where
        # VOLK runs a generic or lower-level protokernel and where no other SIMD library has the
        # operation, with the flags of the biquad (on wasm32 its Emscripten configuration).
        # KFR_DISABLE_CHECKS drops the size checks of the expression assignment, whose error path
        # needs the C++ run-time library (the sizes always match here).
        $kfr_cxx $KFR_CXX_FLAGS $BIQUAD_OPT $march $KFR_WASM_FLAGS -DKFR_DISABLE_CHECKS -I "$work/kfr/include" \
            -c "$here/kfr-ops.cpp" -o "$work/kfr-ops-$level.o"
        $ar rcs "$prefix/lib/libkfrops-$level.a" "$work/kfr-ops-$level.o"
    done
}

# liquid-dsp's halfband decimators (liquid-halfband.c) from the unpacked release, one library per
# level: libliquidhb-<level>.a. The level selects the dot product that the wrapper's `method` 1
# runs (SSE for sse2 and sse4.2, AVX for avx2, AVX-512F for avx512, NEON for neon; liquid has no
# SIMD loop for wasm32, there the portable loop compiled with -msimd128 is the reference) and
# the instruction set the library is compiled for. The portable method (the reference of the
# scalar entries) is compiled for the same level, with the same flags as the SIMD loops, and
# without contraction into FMA (BIQUAD_OPT: R079 forbids it on our side, so neither side fuses).
# liquid's own build selects the dot product at run time from the CPU; the measured CPUs are
# pinned, so the method is fixed by the level. The SSE loop of `dotprod_rrrf` (`resamp2_rrrf`
# and `firhilbf`) needs SSE3 for its horizontal add (HAVE_SSE3, which liquid's autotools build
# defines where the compiler has SSE3): it is the reference from sse4.2 (compiled with
# -DHAVE_SSE3=1) and at sse2 the portable loop is (maintainer decision of 2026-10-31).
# `liquid_simd <level> <crcf|rrrf>` is the method of the wrapper's SIMD choice.
liquid_simd() {
    case $1 in
        sse2) if [ "$2" = rrrf ]; then echo LIQUID_RUNTIME_PORT; else echo LIQUID_RUNTIME_SSE; fi ;;
        sse4.2) echo LIQUID_RUNTIME_SSE ;;
        avx2) echo LIQUID_RUNTIME_AVX ;;
        avx512) echo LIQUID_RUNTIME_AVX512 ;;
        neon) echo LIQUID_RUNTIME_NEON ;;
        *) echo LIQUID_RUNTIME_PORT ;;
    esac
}

# The vendored portable dot products of the DC blocker (liquid-dotprod.c) define the functions
# below under liquid's names; the halfband library renames its own (the macros apply to the
# whole translation unit, definitions and uses alike) so that both link into one binary.
LIQUID_HB_RENAME=""
for _f in crcf rrrf; do
    for _g in create destroy execute; do
        LIQUID_HB_RENAME+=" -Ddotprod_${_f}_${_g}=sdrk_hb_dotprod_${_f}_${_g}"
    done
done

build_liquid_halfband() {
    fetch "$LIQUID_URL" "$LIQUID_SHA256" "liquid-dsp-$LIQUID_VERSION.tar.gz"
    unpack "liquid-dsp-$LIQUID_VERSION.tar.gz" liquid
    local src="$work/liquid" entry level march dir objects f simd build sse3
    for entry in $(biquad_levels); do
        level=${entry%%:*}
        march=${entry#*:}
        march=${march//,/ }
        dir="$work/liquidhb-$level"
        mkdir -p "$dir/cfg"
        build=""
        case $platform in
            x86_64) build="BUILD_SSE BUILD_AVX BUILD_AVX512" ;;
            aarch64) build="BUILD_NEON" ;;
        esac
        cp "$src/scripts/liquid.config.h" "$dir/cfg/liquid.config.h"
        for f in $build; do
            sed -i "s/^#define $f  *0/#define $f 1/" "$dir/cfg/liquid.config.h"
        done
        sse3=""
        if [ "$level" != sse2 ] && [ "$platform" = x86_64 ]; then
            sse3="-DHAVE_SSE3=1"
        fi
        local inc=(-I "$dir/cfg" -I "$src/include")
        objects=()
        for f in dotprod/src/dotprod_crcf dotprod/src/dotprod_rrrf buffer/src/buffercf buffer/src/bufferf \
            utility/src/msb_index utility/src/memory core/src/error core/src/logging core/src/runtime; do
            $cc $BIQUAD_OPT $march "${inc[@]}" -I "$src/src/buffer/src" -I "$src/src/dotprod/src" \
                -Wno-unused-result $LIQUID_HB_RENAME $([ "$f" = dotprod/src/dotprod_rrrf ] && echo "$sse3") \
                -c "$src/src/$f.c" -o "$dir/${f##*/}.o"
            objects+=("$dir/${f##*/}.o")
        done
        $cc $BIQUAD_OPT $march "${inc[@]}" -I "$src/src" -c "$src/src/libliquid.c" -o "$dir/libliquid.o"
        objects+=("$dir/libliquid.o")
        # The channelizer firpfbch2_crcf (liquid-channelizer.c): liquid's own FFT with the complex
        # dot products of its DFT and the factorizations of its plans, and the wrapper once with
        # that FFT (the reference of `channelize_scalar`, with the portable dot products) and,
        # where FFTW is built, once with FFTW (the reference of `channelize`, with the SIMD dot
        # products of the level).
        for f in dotprod/src/dotprod_cccf fft/src/fftf fft/src/fft_utilities math/src/modular_arithmetic; do
            $cc $BIQUAD_OPT $march "${inc[@]}" -I "$src/src/dotprod/src" -Wno-unused-result \
                -c "$src/src/$f.c" -o "$dir/${f##*/}.o"
            objects+=("$dir/${f##*/}.o")
        done
        for f in 0 1; do
            # The FFTW builds only where FFTW is built (not on wasm32 and not on the proxy).
            if [ "$f" = 1 ] && { [ "$platform" = wasm32 ] || [ "$platform" = aarch64-scalar ]; }; then
                continue
            fi
            $cc $BIQUAD_OPT $march "${inc[@]}" -I "$prefix/include" -I "$src/src/multichannel/src" \
                -DSDRK_LIQUID_FFTW=$f -DSDRK_LIQUID_SIMD="$(liquid_simd "$level" crcf)" $LIQUID_HB_RENAME \
                -c "$here/liquid-channelizer.c" -o "$dir/channelizer$f.o"
            objects+=("$dir/channelizer$f.o")
            # The fast convolution fftfilt_cccf (liquid-fftfilt.c), the reference of `xcorr_fft`
            # (with FFTW) and of its scalar entries (with liquid's own FFT).
            $cc $BIQUAD_OPT $march "${inc[@]}" -I "$prefix/include" -I "$src/src/filter/src" \
                -DSDRK_LIQUID_FFTW=$f -c "$here/liquid-fftfilt.c" -o "$dir/fftfilt$f.o"
            objects+=("$dir/fftfilt$f.o")
        done
        # The symbol mapper modemcf (liquid-modem.c): liquid's modulation tables and
        # gray code with the wrapper that includes liquid's modem sources.
        for f in modem/src/modem_utilities modem/src/modem_arb_const modem/src/modem_apsk_const; do
            $cc $BIQUAD_OPT $march "${inc[@]}" -I "$src/src/modem/src" -Wno-unused-result \
                -c "$src/src/$f.c" -o "$dir/${f##*/}.o"
            objects+=("$dir/${f##*/}.o")
        done
        $cc $BIQUAD_OPT $march "${inc[@]}" -I "$src/src/modem/src" -Wno-unused-result \
            -c "$here/liquid-modem.c" -o "$dir/liquid-modem.o"
        objects+=("$dir/liquid-modem.o")
        # The pulse filters firinterp_crcf and firfilt_crcf (liquid-fir.c).
        for f in 1 2; do
            $cc $BIQUAD_OPT $march "${inc[@]}" -I "$src/src/filter/src" -DSDRK_LIQUID_KIND=$f \
                -DSDRK_LIQUID_SIMD="$(liquid_simd "$level" crcf)" $LIQUID_HB_RENAME -Wno-unused-result \
                -c "$here/liquid-fir.c" -o "$dir/fir$f.o"
            objects+=("$dir/fir$f.o")
        done
        for f in 1 2 3; do
            if [ "$f" = 1 ]; then
                simd=$(liquid_simd "$level" crcf)
            else
                simd=$(liquid_simd "$level" rrrf)
            fi
            $cc $BIQUAD_OPT $march "${inc[@]}" -I "$src/src/filter/src" -DSDRK_LIQUID_KIND=$f \
                -DSDRK_LIQUID_SIMD=$simd $LIQUID_HB_RENAME -c "$here/liquid-halfband.c" -o "$dir/halfband$f.o"
            objects+=("$dir/halfband$f.o")
        done
        # The rational-rate resamplers rresamp_crcf and rresamp_rrrf (liquid-rresamp.c) with the
        # portable dot products, the references of the resample scalars.
        for f in 1 2; do
            $cc $BIQUAD_OPT $march "${inc[@]}" -I "$src/src/filter/src" -DSDRK_LIQUID_KIND=$f \
                $LIQUID_HB_RENAME -Wno-unused-result -c "$here/liquid-rresamp.c" -o "$dir/rresamp$f.o"
            objects+=("$dir/rresamp$f.o")
        done
        $ar rcs "$prefix/lib/libliquidhb-$level.a" "${objects[@]}"
    done
}

# libairspy's real-to-complex converters (airspy-iqconv.c) from the unpacked release, one
# library per level: libairspy-<level>.a with the generic float converter, the SSE2 float
# converter (x86_64 only) and the int16 converter, compiled for the level.
build_airspy() {
    fetch "$AIRSPY_URL" "$AIRSPY_SHA256" "airspy-$AIRSPY_VERSION.tar.gz"
    mkdir -p "$work/airspy"
    tar -xzf "$downloads/airspy-$AIRSPY_VERSION.tar.gz" -C "$work/airspy" --strip-components=3 \
        "airspyone_host-$AIRSPY_VERSION/libairspy/src/iqconverter_float.c" \
        "airspyone_host-$AIRSPY_VERSION/libairspy/src/iqconverter_float.h" \
        "airspyone_host-$AIRSPY_VERSION/libairspy/src/iqconverter_int16.c" \
        "airspyone_host-$AIRSPY_VERSION/libairspy/src/iqconverter_int16.h"
    local entry level march dir kinds kind objects
    kinds="1 3"
    if [ "$platform" = x86_64 ]; then
        kinds="1 2 3"
    fi
    for entry in $(biquad_levels); do
        level=${entry%%:*}
        march=${entry#*:}
        march=${march//,/ }
        dir="$work/airspy-$level"
        mkdir -p "$dir"
        objects=()
        for kind in $kinds; do
            $cc $BIQUAD_OPT $march -I "$work/airspy" -DSDRK_AIRSPY_KIND=$kind \
                -c "$here/airspy-iqconv.c" -o "$dir/iqconv$kind.o"
            objects+=("$dir/iqconv$kind.o")
        done
        $ar rcs "$prefix/lib/libairspy-$level.a" "${objects[@]}"
    done
}

# VOLK's complex products and complex dot product without fused multiply-add (volk-nofma.c), one
# library per level with FMA: libvolknofma-<level>.a. The protokernels from the unpacked VOLK
# release (so it runs after build_volk), compiled with the flags of the other per-level
# references (no contraction, the instruction set of the measured level).
build_volk_nofma() {
    local entry level march
    for entry in $(biquad_levels); do
        level=${entry%%:*}
        case $level in
            avx2 | avx512 | neon) ;;
            *) continue ;;
        esac
        march=${entry#*:}
        march=${march//,/ }
        $cc $BIQUAD_OPT $march -I "$work/volk/include" -I "$work/volk/kernels" \
            -c "$here/volk-nofma.c" -o "$work/volk-nofma-$level.o"
        $ar rcs "$prefix/lib/libvolknofma-$level.a" "$work/volk-nofma-$level.o"
    done
}

# VOLK's generic interleave, deinterleave, complex multiply and complex-by-real multiply protokernels (volk-generic.c), one library per level:
# libvolkgeneric-<level>.a. From the unpacked VOLK release (so it runs after build_volk or
# build_volk_wasm), compiled with the flags of the other per-level scalar references.
build_volk_generic() {
    local entry level march
    for entry in $(biquad_levels); do
        level=${entry%%:*}
        march=${entry#*:}
        march=${march//,/ }
        $cc $BIQUAD_OPT $march -I "$work/volk/include" -I "$work/volk/kernels" \
            -c "$here/volk-generic.c" -o "$work/volk-generic-$level.o"
        $ar rcs "$prefix/lib/libvolkgeneric-$level.a" "$work/volk-generic-$level.o"
    done
}

# SLEEF (CMake, libm only, static), one build per level with the -march of the level, and the
# wrapper sleef-ops.c compiled for the level into the same archive: libsleefops-<level>.a. Every
# build has SLEEF's vector extensions of the platform; the wrapper calls the one of the level
# (sse2, sse4, avx2, avx512f, advsimd). On aarch64 SLEEF is cross-compiled with the host tools of
# a native configuration (its NATIVE_BUILD_DIR); the tests, the DFT, the quad-precision and the
# GNU ABI libraries are not built.
SLEEF_CMAKE="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DSLEEF_BUILD_TESTS=OFF -DSLEEF_BUILD_GNUABI_LIBS=OFF -DSLEEF_BUILD_DFT=OFF -DSLEEF_BUILD_QUAD=OFF -DSLEEF_ENABLE_TLFLOAT=OFF -DSLEEF_SHOW_CONFIG=OFF"
build_sleef() {
    fetch "$SLEEF_URL" "$SLEEF_SHA256" "sleef-$SLEEF_VERSION.tar.gz"
    unpack "sleef-$SLEEF_VERSION.tar.gz" sleef
    local entry level march cross=()
    if [ "$platform" = aarch64 ]; then
        # shellcheck disable=SC2086
        cmake -S "$work/sleef" -B "$work/sleef-native" -G Ninja $SLEEF_CMAKE \
            -DCMAKE_C_COMPILER="${HOST_CC:-gcc}" >"$work/sleef-native.log"
        cmake --build "$work/sleef-native" -j "$jobs" --target sleef >>"$work/sleef-native.log"
        cross=(-DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 -DCMAKE_CROSSCOMPILING=TRUE
            -DCMAKE_CXX_COMPILER="$cxx" -DNATIVE_BUILD_DIR="$work/sleef-native")
    fi
    for entry in $(biquad_levels); do
        level=${entry%%:*}
        march=${entry#*:}
        march=${march//,/ }
        # shellcheck disable=SC2086
        cmake -S "$work/sleef" -B "$work/sleef-$level" -G Ninja $SLEEF_CMAKE "${cross[@]}" \
            -DCMAKE_C_COMPILER="$cc" -DCMAKE_C_FLAGS="$march" >"$work/sleef-$level.log"
        cmake --build "$work/sleef-$level" -j "$jobs" --target sleef >>"$work/sleef-$level.log"
        $cc $BIQUAD_OPT $march -I "$work/sleef-$level/include" -c "$here/sleef-ops.c" -o "$work/sleef-ops-$level.o"
        cp "$work/sleef-$level/lib/libsleef.a" "$prefix/lib/libsleefops-$level.a"
        $ar rs "$prefix/lib/libsleefops-$level.a" "$work/sleef-ops-$level.o"
    done
}

KISSFFT_FLAGS=""
GR_AGC_FLAGS=""
libraries=()
case $platform in
    x86_64)
        build_volk
        build_fftw
        build_kissfft
        build_gr_agc
        build_gr_squelch
        build_gr_scalar
        build_gr_crc
        build_gr_scrambler
        build_gr_snr_est
        build_gr_moving_average
        build_gr_costas
        build_gr_symbol_sync
        build_gr_equalizer
        build_gr_constellation
        build_gr_volk_equalizers
        build_liquid_dcblock
        build_liquid_nco
        build_liquid_ampmodem
        build_liquid_randn
        build_gr_fastnoise
        build_gr_dvbs2
        build_kfr_biquad
        build_cmsis_biquad
        build_cmsis_dsp
        build_liquid_halfband
        build_airspy
        build_volk_nofma
        build_volk_generic
        build_sleef
        libraries=(volk fftw kissfft gragc grsquelch grscalar grcrc grscrambler grsnrest grmovingaverage grcostas grsymsync grequalizer grconstellation grvolk liquiddc liquidnco liquidam liquidrandn grfastnoise grdvbs2 kfr cmsisdsp liquidhb airspy volknofma volkgeneric sleef)
        ;;
    aarch64)
        build_volk
        build_fftw
        build_kissfft
        build_ne10
        build_gr_agc
        build_gr_squelch
        build_gr_scalar
        build_gr_crc
        build_gr_scrambler
        build_gr_snr_est
        build_gr_moving_average
        build_gr_costas
        build_gr_symbol_sync
        build_gr_equalizer
        build_gr_constellation
        build_gr_volk_equalizers
        build_liquid_dcblock
        build_liquid_nco
        build_liquid_ampmodem
        build_liquid_randn
        build_gr_fastnoise
        build_gr_dvbs2
        build_kfr_biquad
        build_cmsis_biquad
        build_cmsis_dsp
        build_liquid_halfband
        build_airspy
        build_volk_nofma
        build_volk_generic
        build_sleef
        libraries=(volk fftw kissfft ne10 gragc grsquelch grscalar grcrc grscrambler grsnrest grmovingaverage grcostas grsymsync grequalizer grconstellation grvolk liquiddc liquidnco liquidam liquidrandn grfastnoise grdvbs2 kfr cmsisdsp liquidhb airspy volknofma volkgeneric sleef)
        ;;
    wasm32)
        build_volk_wasm
        build_kissfft
        build_gr_agc
        build_gr_squelch
        build_gr_scalar
        build_gr_crc
        build_gr_scrambler
        build_gr_snr_est
        build_gr_moving_average
        build_gr_costas
        build_gr_symbol_sync
        build_gr_equalizer
        build_gr_constellation
        build_liquid_dcblock
        build_liquid_nco
        build_liquid_ampmodem
        build_liquid_randn
        build_gr_fastnoise
        build_gr_dvbs2
        build_kfr_biquad
        build_cmsis_biquad
        build_cmsis_dsp
        build_liquid_halfband
        build_airspy
        build_volk_generic
        libraries=(volk kissfft gragc grsquelch grscalar grcrc grscrambler grsnrest grmovingaverage grcostas grsymsync grequalizer grconstellation liquiddc liquidnco liquidam liquidrandn grfastnoise grdvbs2 kfr wasisysroot emscripten cmsisdsp liquidhb airspy volkgeneric)
        ;;
    aarch64-scalar)
        unpack_volk
        build_kissfft
        build_gr_agc
        build_gr_squelch
        build_gr_scalar
        build_gr_crc
        build_gr_scrambler
        build_gr_snr_est
        build_gr_moving_average
        build_gr_costas
        build_gr_symbol_sync
        build_gr_equalizer
        build_gr_constellation
        build_liquid_dcblock
        build_liquid_nco
        build_liquid_ampmodem
        build_liquid_randn
        build_gr_fastnoise
        build_gr_dvbs2
        build_cmsis_biquad
        build_cmsis_dsp
        build_liquid_halfband
        build_airspy
        build_volk_generic
        libraries=(kissfft gragc grsquelch grscalar grcrc grscrambler grsnrest grmovingaverage grcostas grsymsync grequalizer grconstellation liquiddc liquidnco liquidam liquidrandn grfastnoise grdvbs2 cmsisdsp liquidhb airspy volkgeneric)
        ;;
    cortex-m4)
        build_cmsis_biquad
        libraries=(cmsisdsp cmsiscore)
        ;;
esac

# `simd_levels <same|scalar|liquid|airspy>`: the JSON members `"<level>": "<SIMD level>"` of the
# levels of the platform for the manifest below.
simd_levels() {
    local e level v sep=""
    simd_of() { if [ "$1" = LIQUID_RUNTIME_PORT ]; then echo scalar; else echo "$2"; fi; }
    for e in $(biquad_levels); do
        level=${e%%:*}
        case $1 in
            same) v=$level ;;
            scalar) v=scalar ;;
            liquid) v="$(simd_of "$(liquid_simd "$level" crcf)" "$level") / $(simd_of "$(liquid_simd "$level" rrrf)" "$level")" ;;
            airspy) v="$([ "$platform" = x86_64 ] && echo sse2 || echo scalar) / scalar" ;;
        esac
        printf '%s"%s": "%s"' "$sep" "$level" "$v"
        sep=", "
    done
}

# The manifest that xtask records in benches/results/<platform>.json.
{
    echo "{"
    echo "  \"platform\": \"$platform\","
    echo "  \"cc\": \"$cc_version\","
    echo "  \"cxx\": \"$cxx_version\","
    echo "  \"kfr_cxx\": \"$kfr_cxx_version\","
    echo "  \"libraries\": {"
    sep=""
    for lib in "${libraries[@]}"; do
        case $lib in
            volk) entry="\"volk\": { \"version\": \"$VOLK_VERSION\", \"sha256\": \"$VOLK_SHA256\", \"build\": \"$([ "$platform" = wasm32 ] && echo "generic protokernels, -O3 -msimd128" || echo "CMake Release, ENABLE_ORC=OFF")\" }" ;;
            fftw) entry="\"fftw\": { \"version\": \"$FFTW_VERSION\", \"sha256\": \"$FFTW_SHA256\", \"build\": \"--enable-float, CFLAGS=$OPT_FLAGS and the -march of the level, per level $(for e in $(biquad_levels); do printf '%s:%s ' "${e%%:*}" "$(fftw_simd "${e%%:*}" | tr ' ' ',')"; done | sed 's/ $//')\" }" ;;
            kissfft) entry="\"kissfft\": { \"version\": \"$KISSFFT_VERSION\", \"sha256\": \"$KISSFFT_SHA256\", \"build\": \"$KISSFFT_FLAGS\" }" ;;
            gragc) entry="\"gnuradio_agc_cc\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-agc.c" | cut -d ' ' -f 1)\", \"build\": \"$GR_AGC_FLAGS\" }" ;;
            grsquelch) entry="\"gnuradio_pwr_squelch_cc\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-squelch.c" | cut -d ' ' -f 1)\", \"build\": \"$GR_AGC_FLAGS\" }" ;;
            grscalar) entry="\"gnuradio_scalar_references\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(cat "$here/gr-rotator.c" "$here/gr-fm-mod.c" "$here/gr-quad-demod.c" "$here/gr-fast-atan2f.c" "$here/gr-deemph.c" | sha256sum | cut -d ' ' -f 1)\", \"build\": \"gr-rotator.c gr-fm-mod.c gr-quad-demod.c gr-fast-atan2f.c gr-deemph.c (VOLK $VOLK_VERSION generic multiply_conjugate): $GR_AGC_FLAGS\" }" ;;
            grcostas) entry="\"gnuradio_costas_loop_cc\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-costas.c" | cut -d ' ' -f 1)\", \"build\": \"gr-costas.c (costas_loop_cc, order 2 and 4, use_snr false): $GR_AGC_FLAGS\" }" ;;
            grvolk) entry="\"gnuradio_linear_equalizer_volk\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(cat "$here/gr-equalizer.c" "$here/gr-constellation.c" "$here/gr-fir.c" "$here/gr-fir-volk.h" | sha256sum | cut -d ' ' -f 1)\", \"build\": \"gr-equalizer.c, gr-constellation.c and gr-fir.c with -DSDRK_GR_VOLK (linear_equalizer, fir_filter_ccf and interp_fir_filter_ccf with the dispatched VOLK dot products and the aligned tap copies of fir_filter, linked to libvolk): $GR_AGC_FLAGS\" }" ;;
            grsymsync) entry="\"gnuradio_symbol_sync_cc\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(cat "$here/gr-symbol-sync.c" "$here/gr-psk-chain.c" | sha256sum | cut -d ' ' -f 1)\", \"build\": \"gr-symbol-sync.c (symbol_sync_cc, TED_GARDNER, IR_MMSE_8TAP, one output per symbol, no tags) and gr-psk-chain.c (fir_filter_ccf, constellation_decoder_cb with constellation_qpsk): $GR_AGC_FLAGS\" }" ;;
            grequalizer) entry="\"gnuradio_linear_equalizer\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-equalizer.c" | cut -d ' ' -f 1)\", \"build\": \"gr-equalizer.c (linear_equalizer with adaptive_algorithm_nlms, QPSK, decision-directed, VOLK $VOLK_VERSION generic dot products): $GR_AGC_FLAGS\" }" ;;
            grconstellation) entry="\"gnuradio_constellation\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-constellation.c" | cut -d ' ' -f 1)\", \"build\": \"gr-constellation.c (constellation_receiver_cb and linear_equalizer with adaptive_algorithm_nlms on a constellation_rect, VOLK $VOLK_VERSION generic dot products): $GR_AGC_FLAGS\" }" ;;
            grscrambler) entry="\"gnuradio_scrambler\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-scrambler.c" | cut -d ' ' -f 1)\", \"build\": \"gr-scrambler.c (gr::digital::scrambler_bb, descrambler_bb): $GR_AGC_FLAGS\" }" ;;
            grsnrest) entry="\"gnuradio_mpsk_snr_est_cc\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-snr-est.c" | cut -d ' ' -f 1)\", \"build\": \"gr-snr-est.c (gr::digital::mpsk_snr_est_cc, SNR_EST_M2M4 and SNR_EST_SVR): $GR_AGC_FLAGS\" }" ;;
            grmovingaverage) entry="\"gnuradio_moving_average\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-moving-average.c" | cut -d ' ' -f 1)\", \"build\": \"gr-moving-average.c (gr::blocks::moving_average_ff, moving_average_cc): $GR_AGC_FLAGS\" }" ;;
            grcrc) entry="\"gnuradio_crc\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-crc.c" | cut -d ' ' -f 1)\", \"build\": \"gr-crc.c (gr::digital::crc): $GR_AGC_FLAGS\" }" ;;
            liquiddc) entry="\"liquid_dsp_dc_blocker\": { \"version\": \"$LIQUID_VERSION\", \"sha256\": \"$(cat "$here/liquid-dotprod.c" "$here/liquid-dcblock.c" | sha256sum | cut -d ' ' -f 1)\", \"build\": \"liquid-dotprod.c liquid-dcblock.c (portable dot products): $GR_AGC_FLAGS\" }" ;;
            liquidnco) entry="\"liquid_dsp_nco\": { \"version\": \"$LIQUID_VERSION\", \"sha256\": \"$(sha256sum "$here/liquid-nco.c" | cut -d ' ' -f 1)\", \"build\": \"liquid-nco.c (nco_crcf, LIQUID_VCO_INTERP): $GR_AGC_FLAGS\" }" ;;
            liquidam) entry="\"liquid_dsp_ampmodem\": { \"version\": \"$LIQUID_VERSION\", \"sha256\": \"$(sha256sum "$here/liquid-ampmodem.c" | cut -d ' ' -f 1)\", \"build\": \"liquid-ampmodem.c (ampmodem, LIQUID_AMPMODEM_DSB with the carrier): $GR_AGC_FLAGS\" }" ;;
            grfastnoise) entry="\"gnuradio_fastnoise_source\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-fastnoise.c" | cut -d ' ' -f 1)\", \"build\": \"$GR_AGC_FLAGS\" }" ;;
            grdvbs2) entry="\"gnuradio_dvbs2_plscramble\": { \"version\": \"main at ec1bf15\", \"sha256\": \"$(sha256sum "$here/gr-dvbs2-plscramble.c" | cut -d ' ' -f 1)\", \"build\": \"$GR_AGC_FLAGS\" }" ;;
            liquidrandn) entry="\"liquid_dsp_randn\": { \"version\": \"$LIQUID_VERSION\", \"sha256\": \"$(sha256sum "$here/liquid-randn.c" | cut -d ' ' -f 1)\", \"build\": \"liquid-randn.c (randnf, crandnf over libc rand()): $GR_AGC_FLAGS\" }" ;;
            liquidhb) entry="\"liquid_dsp_halfband\": { \"version\": \"$LIQUID_VERSION\", \"sha256\": \"$LIQUID_SHA256\", \"build\": \"liquid-halfband.c over resamp2.proto.c, firhilb.proto.c and the dot products of the release, liquid-channelizer.c over firpfbch2.proto.c and liquid-fftfilt.c over fftfilt.proto.c, each with FFTW (not on wasm32) and with the FFT of the release, liquid-rresamp.c over firpfb.proto.c and rresamp.proto.c (portable dot products): $BIQUAD_OPT, per level $(biquad_levels | tr , ' '), dot products (crcf / rrrf) $(for e in $(biquad_levels); do printf '%s=%s/%s ' "${e%%:*}" "$(liquid_simd "${e%%:*}" crcf)" "$(liquid_simd "${e%%:*}" rrrf)"; done)\" }" ;;
            airspy) entry="\"libairspy\": { \"version\": \"$AIRSPY_VERSION\", \"sha256\": \"$AIRSPY_SHA256\", \"build\": \"airspy-iqconv.c over iqconverter_float.c and iqconverter_int16.c (conversion without remove_dc; the SSE2 converter with the FreeBSD branch, x86_64 only): $BIQUAD_OPT, per level $(biquad_levels | tr , ' ')\" }" ;;
            kfr) entry="\"kfr\": { \"version\": \"$KFR_VERSION\", \"sha256\": \"$KFR_SHA256\", \"build\": \"kfr-biquad.cpp and kfr-ops.cpp (-DKFR_DISABLE_CHECKS): ${kfr_cxx} $KFR_CXX_FLAGS $BIQUAD_OPT$([ "$platform" = wasm32 ] && echo ", KFR_ARCH sse41 as emcc -msse4.1 (wasi-sdk sysroot and the SSE headers of Emscripten)"), per level $(biquad_levels)\" }" ;;
            wasisysroot) entry="\"wasi_sysroot\": { \"version\": \"$WASISYSROOT_VERSION\", \"sha256\": \"$WASISYSROOT_SHA256\", \"build\": \"headers of libc++ and wasi-libc for KFR\" }" ;;
            emscripten) entry="\"emscripten\": { \"version\": \"$EMSCRIPTEN_VERSION\", \"sha256\": \"$EMSCRIPTEN_SHA256\", \"build\": \"SSE headers of system/include/compat for KFR\" }" ;;
            cmsisdsp) entry="\"cmsis_dsp\": { \"version\": \"$CMSISDSP_VERSION\", \"sha256\": \"$CMSISDSP_SHA256\", \"build\": \"$([ "$platform" = cortex-m4 ] && echo "CMSIS-Core, DSP extension and FPU, cmsis-biquad.c and cmsis-m4-heap.c" || echo "generic C with cmsis-biquad.c and cmsis-dsp.c"): $CMSISDSP_DEFINES $BIQUAD_OPT, per level $(biquad_levels | tr , ' ')\" }" ;;
            cmsiscore) entry="\"cmsis_core\": { \"version\": \"$CMSISCORE_VERSION\", \"sha256\": \"$CMSISCORE_SHA256\", \"build\": \"headers of CMSIS/Core/Include\" }" ;;
            volknofma) entry="\"volk_nofma\": { \"version\": \"$VOLK_VERSION\", \"sha256\": \"$(sha256sum "$here/volk-nofma.c" | cut -d ' ' -f 1)\", \"build\": \"volk-nofma.c over volk_32fc_x2_multiply_32fc.h, volk_32fc_x2_multiply_conjugate_32fc.h and volk_32fc_x2_dot_prod_32fc.h ($([ "$platform" = aarch64 ] && echo neon || echo u_avx)): $BIQUAD_OPT, per level $(biquad_levels | tr , ' ' | tr ' ' '\n' | grep -E '^(avx2|avx512|neon):' | tr '\n' ' ' | sed 's/ $//')\" }" ;;
            volkgeneric) entry="\"volk_generic\": { \"version\": \"$VOLK_VERSION\", \"sha256\": \"$(sha256sum "$here/volk-generic.c" | cut -d ' ' -f 1)\", \"build\": \"volk-generic.c over the generic protokernels of volk_32f_x2_interleave_32fc.h, volk_32fc_deinterleave_32f_x2.h, volk_16ic_deinterleave_16i_x2.h, volk_32fc_x2_multiply_32fc.h, volk_32fc_32f_multiply_32fc.h, volk_32f_s32f_convert_16i.h, volk_32f_s32f_convert_8i.h, volk_32f_s32f_x2_convert_8u.h, volk_32fc_x2_multiply_conjugate_32fc.h, volk_32fc_s32f_atan2_32f.h and volk_8u_x4_conv_k7_r2_8u.h: $BIQUAD_OPT, per level $(biquad_levels | tr , ' ')\" }" ;;
            sleef) entry="\"sleef\": { \"version\": \"$SLEEF_VERSION\", \"sha256\": \"$SLEEF_SHA256\", \"build\": \"CMake Release, static, libm only ($SLEEF_CMAKE), CMAKE_C_FLAGS the -march of the level, with sleef-ops.c ($(sha256sum "$here/sleef-ops.c" | cut -d ' ' -f 1)): $BIQUAD_OPT, per level $(biquad_levels | tr , ' '); vector extension per level $([ "$platform" = aarch64 ] && echo "neon=advsimd" || echo "sse2=sse2 sse4.2=sse4 avx2=avx2 avx512=avx512f")\" }" ;;
            ne10) entry="\"ne10\": { \"version\": \"$NE10_COMMIT\", \"sha256\": \"$NE10_SHA256\", \"build\": \"CMake Release, DSP module\" }" ;;
        esac
        # The SIMD level each build is compiled for, per measured level (G7 of the measurement
        # order): the level where the library's SIMD code of that level is built and
        # selected, `scalar` where only its portable C runs (whatever the compiler flags), and
        # for liquid-dsp the crcf / rrrf dot products, for libairspy the float / int16
        # converters. xtask's table of the judged references (bench.rs, reference_level) is
        # the same.
        case $lib in
            volk) mode=$([ "$platform" = wasm32 ] && echo scalar || echo same) ;;
            fftw | kfr | volknofma | ne10 | grvolk | sleef) mode=same ;;
            liquidhb) mode=liquid ;;
            airspy) mode=airspy ;;
            cmsisdsp) mode=$([ "$platform" = cortex-m4 ] && echo same || echo scalar) ;;
            wasisysroot | emscripten | cmsiscore) mode="" ;;
            *) mode=scalar ;;
        esac
        if [ -n "$mode" ]; then
            entry="${entry% \}}, \"simd_level\": { $(simd_levels "$mode") } }"
        fi
        printf '%s    %s' "$sep" "$entry"
        sep=$',\n'
    done
    echo
    echo "  }"
    echo "}"
} >"$prefix/refs.json"
rm -rf "$work"
echo "$want" >"$stamp"
echo "==> C references for $platform ready"
