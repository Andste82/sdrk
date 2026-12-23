# sdrk-testkit

The tools to test code that uses SDRk, for users and driver authors: signal generators, meters, deterministic random numbers, the block-size-invariance harness, the channel impairments and the conformance checks of the device interface. `no_std` by default.

The meters are direct `f64` sums and do not use the FFT kernel: `meters::ToneMeter` fits `a cos + b sin + dc` by least squares, `meters::sinad_db`, `fit_frequency`, `estimate_frequency` and `spectral_mask`. `fm::fm_baseband` writes a unit-amplitude FM signal whose phase is integrated analytically, so chunked generation is exact. Test inputs come from generators (`gen::tone`, `noise`, `chirp`, ...) that depend only on the absolute sample index; raw device formats are checked against the independent oracle `encode::encode` / `encode::decode_reference`.

`check_block_invariance` runs a step once over the whole input and once over the random chunk sizes of a `ChunkPlan` (the step may consume less than it is offered; the harness resubmits the rest) and reports the first differing output index; `check_block_tolerance` compares by SNR instead, for the recursions whose bits depend on the split. `gen::extreme` gives silence, full scale and the `f32` specials, which every kernel must take without a panic, with saturated `Q15` results and a finite feedback state.

Feature `std`: the golden-vector reader (`golden`) and the impairments (`impair`).

```rust
use sdrk_testkit::rng::Pcg32;
let mut rng = Pcg32::new(42, 54);
assert_eq!(rng.next_u32(), 0xa15c_02b7);
```
