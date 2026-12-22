# sdrk-kernels-simd

The SIMD backend of SDRk: the vectorised kernels for x86-64 (SSE2, SSE4.2, AVX2 with FMA, AVX-512), AArch64 (NEON) and wasm32 (SIMD128). `no_std`, heap-free; only `sdrk-kernels` uses it, and it depends only on `sdrk-core`, `sdrk-io` and `sdrk-kernels-scalar`.

`pub struct Simd;` implements the kernel traits of `sdrk-core` for the variants it accelerates. Everything else (the other kernels, formats and filter shapes the vector code does not cover, and invalid calls) is delegated by the backend itself to `sdrk_kernels_scalar::Scalar`, so a call that the vector path cannot take returns exactly the result and the errors of the scalar. `sdrk_kernels::backend_for(kernel, sample_type)` names the implementation that runs (`"simd"`, `"scalar"` or `"chained"`).

```rust
use sdrk_kernels_simd::Simd;
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_core::C32;
let mut out = [0.0f32; 2];
Simd.mag_sq(&[C32::new(3.0, 4.0), C32::new(0.0, -2.0)], &mut out)?;
assert_eq!(out, [25.0, 4.0]);
# Ok::<(), sdrk_core::Error>(())
```

## Levels and dispatch

| Target | Levels |
| --- | --- |
| x86-64 | `sse2` (baseline), `sse4.2` (`x86-64-v2`), `avx2` with FMA (`x86-64-v3`), `avx512` (the Ice Lake feature set of `fearless_simd`: `avx512f`, `bw`, `dq`, `vl`, `vbmi`, `vnni`, ...; a CPU with only Skylake-X features runs `avx2`) |
| AArch64 | `neon` |
| wasm32 | `simd128` (compile-time only; without the target feature the level is `scalar`, the generic code) |
| anything else (32-bit x86, Cortex-M, RISC-V, ...) | none; `sdrk-kernels` uses `Scalar` and does not build the backend |

Level dispatch is `fearless_simd::dispatch!` at every kernel entry. Without the feature `std` the level is `Level::baseline()`, fixed at compile time by the target features (`-C target-cpu=x86-64-v3` gives AVX2); with `std` it is `Level::new()`, the run-time detection that `fearless_simd` caches, so the cost per call is one load and one branch and the state is not SDRk's. `sdrk_kernels_simd::level_name()` returns the level the kernels run at.

`--cfg sdrk_scalar_only` (set through `RUSTFLAGS`, not a cargo feature, because `cargo test --all-features` would switch a feature on and silently disable the backend) makes `sdrk-kernels` use the scalar everywhere; `sdrk_kernels::SIMD_BACKEND` tells whether the backend runs in a build.

## Contract

"Bit-exact" means the output equals the output of `Scalar` bit for bit; "tolerance" means the minimum SNR of the kernel's contract against the f64 reference. Every kernel is block-size invariant except the `f32`/`C32` recursions that round their state at the call boundary. FMA is used by tolerance kernels on the levels that have it, never in a bit-exact kernel; FMA and the vector width change the roundings, so the tolerance kernels give different bits on different levels. Which of the two applies, and every kernel's form, is in the kernel's file under `docs/kernels/`.

## Code

The vector code is written once against the `Simd` trait of `fearless_simd` (pinned). Where the portable operations are not enough, a kernel may add a path for one level with the intrinsics of `core::arch`; the module documentation of `src/level.rs` gives the rules and an example. The crate is sorted by architecture, one file per kernel per architecture folder with the kernel's name: `src/generic/` the code against the `Simd` trait (every kernel, the fallback of every level path), `src/x86/`, `src/aarch64/` and `src/wasm32/` the paths of those architectures (the FFT in `fft/` in each folder). Every path has a test against its generic code at every level (natively, under Intel SDE, QEMU and wasmtime). The module `sign` holds the vector helpers of the exact `±1`/`±j` operations, shared by several kernels.

Helpers called from a level path must be `#[inline(always)]` functions or local macros. Closures may be defined inside the body of the `kernel!` function, whose target features they inherit, but must not be passed to generic functions compiled outside it: with the level detected at run time such a function is compiled without the level's target features. The exception is the `C32` FFT in builds with debug assertions, whose large helpers are `#[inline(always)]` only without them, so that an unoptimised downstream build keeps small stack frames (correct, but slower). Plain code replaces `asm!`; the remaining `asm!` blocks stay until a normal form costs no entry more than about 1 %.

## Features

- `std`: the level is detected at run time at every kernel entry; also the square roots of `sdrk-core` from the standard library.
- `relaxed-simd`: for builds with `RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd"`. The `C32` variants of `fir`, `fir_decimate` and `fir_interpolate` (`resample`) and the `f32` variants of `fir_interpolate_real` (`resample_real`) accumulate with the relaxed multiply-add (`f32x4.relaxed_madd`), and every `mul_add` of `fearless_simd` becomes the relaxed instruction. The engine may fuse or not, so the results are not bit-exact and differ between hosts, but stay within the contracts; block-size invariance holds, because every path through the window uses the same instruction. A no-op on every other target. Forwarded by `sdrk-kernels` and `sdrk-js` (`cargo xtask wasm-pkg --relaxed`).
- `fft-tables`: the static per-span twiddle tables of the `C32` FFT (41 KiB, 81 KiB on x86-64 with the copy in the lane order of the AVX2 passes).
- `nco-tables`: the static interpolation tables of the NCO lookups (64 KiB `f32`, 32 KiB `Q15`).

`sdrk-kernels` enables both tables on every target that builds the backend; they are left out only where flash is scarce, on the microcontrollers, which do not build it.

## How to add a backend

1. A crate `crates/sdrk-kernels-<name>` that depends on `sdrk-core` (and `sdrk-io`), `#![no_std]`, implementing the traits for the variants it accelerates with `pub struct <Name>;`.
2. In `sdrk-kernels`: `impl BackendName for <Name>` with the name, and the entries of `src/delegations.rs` for the accelerated kernels (`=> <Name>`, guarded by `#[cfg(...)]`).
3. The cases `backend_vs_scalar_*` of the suite apply to `Sdrk`, so they exercise the backend; add the platform to `cargo measure` (its profiler and core models) and to the CI matrix.
