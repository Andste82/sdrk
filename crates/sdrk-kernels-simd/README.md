# sdrk-kernels-simd

The SIMD backend of SDRk: the vectorised kernels for x86-64 (SSE2, AVX2 with FMA, AVX-512), AArch64 (NEON) and wasm32 (SIMD128). `no_std`, heap-free; only `sdrk-kernels` uses it.

Features:

- `std`: the SIMD level is detected at run time at every kernel entry; without it the level is fixed at compile time by the target features of the build (for example `-C target-cpu=x86-64-v3` selects AVX2);
- `relaxed-simd`: relaxed multiply-add in the `C32` variants of `fir`, `fir_decimate` and `fir_interpolate` on wasm32 built with the target feature `relaxed-simd` (not bit-exact); a no-op elsewhere;
- `fft-tables`: static per-span twiddle tables of the `C32` FFT (41 KiB, 81 KiB on x86-64);
- `nco-tables`: static interpolation tables of the NCO lookups (64 KiB `f32`, 32 KiB `Q15`).

```rust
use sdrk_kernels_simd::Simd;
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_core::C32;
let mut out = [0.0f32; 2];
Simd.mag_sq(&[C32::new(3.0, 4.0), C32::new(0.0, -2.0)], &mut out)?;
assert_eq!(out, [25.0, 4.0]);
# Ok::<(), sdrk_core::Error>(())
```
