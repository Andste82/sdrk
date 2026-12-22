# sdrk-testkit

The tools to test code that uses SDRk, for users and driver authors: signal generators, meters, deterministic random numbers, the block-size-invariance harness, the channel impairments and the conformance checks of the device interface. `no_std` by default.

Feature `std`: the golden-vector reader (`golden`) and the impairments (`impair`).

```rust
use sdrk_testkit::rng::Pcg32;
let mut rng = Pcg32::new(42, 54);
assert_eq!(rng.next_u32(), 0xa15c_02b7);
```
