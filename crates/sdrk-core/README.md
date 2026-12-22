# sdrk-core

The core of SDRk: the sample types (`C32`, `CQ15`, `f32`, `Q15`), the kernel traits, the kernel states, the shared math of the kernels and the reference kernels. `no_std`, heap-free; depends on `sdrk-io` only. The scalar kernels are in `sdrk-kernels-scalar`.

Features:

- `reference`: the reference kernels, an executable specification in `f64` and exact integers (for tests);
- `static-twiddles`: the 4096-point twiddle tables (16 KiB `C32`, 8 KiB `CQ15` of flash) for `FftPlan::from_static_4096`;
- `std`: the square roots `num::sqrt_f32` and `num::sqrt_f64` from the standard library instead of `libm` (the same bits, but an instruction the compiler vectorises); nothing else uses `std`.

```rust
use sdrk_core::{num::q15_mul, Q15};
assert_eq!(q15_mul(Q15(16384), Q15(16384)), Q15(8192));
```
