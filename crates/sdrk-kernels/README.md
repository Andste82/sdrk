# sdrk-kernels

The kernels of SDRk on the fastest path of the platform: `Sdrk` runs each kernel on the SIMD backend where it has a SIMD path and on the portable scalar otherwise. `no_std`, heap-free.

Features:

- `simd` (default): the SIMD backend on x86-64, AArch64 and wasm32 with `simd128`;
- `std`: the SIMD level is detected at run time; without it the target features of the build fix it;
- `relaxed-simd`: relaxed multiply-add in the `C32` kernels on wasm32 with the target feature `relaxed-simd`.

`RUSTFLAGS="--cfg sdrk_scalar_only"` forces the scalar everywhere (`SIMD_BACKEND` tells which is built in).

```rust
use sdrk_kernels::{kernels::basic::Scale, Sdrk, C32};
let mut out = [C32::default()];
Sdrk.scale(&[C32::new(2.0, 4.0)], &mut out, 0.5)?;
assert_eq!(out[0], C32::new(1.0, 2.0));
# Ok::<(), sdrk_kernels::Error>(())
```
