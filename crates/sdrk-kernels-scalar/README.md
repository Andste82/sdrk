# sdrk-kernels-scalar

The portable scalar implementation `Scalar` of every SDRk kernel: the code on targets without SIMD (microcontrollers included), and below the SIMD paths of `sdrk-kernels-simd` for their remainder loops and the levels without SIMD. `no_std`, heap-free, no `unsafe`; depends on `sdrk-core` and `sdrk-io`.

Feature `std`: the square roots of `sdrk-core` from the standard library (`sdrk-core/std`).

```rust
use sdrk_core::{kernels::spectrum::MagSq, C32};
use sdrk_kernels_scalar::Scalar;
let mut out = [0.0f32; 1];
Scalar.mag_sq(&[C32::new(3.0, 4.0)], &mut out)?;
assert_eq!(out, [25.0]);
# Ok::<(), sdrk_core::Error>(())
```
