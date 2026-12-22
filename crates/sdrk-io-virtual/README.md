# sdrk-io-virtual

Virtual SDRk devices: a receiver and a transmitter that implement the device interface of `sdrk-io` without hardware, and the `Loopback` channel between them (delay, attenuation, frequency offset, noise). `no_std` by default.

Feature `std`: the `Loopback`.

```rust
use num_complex::Complex64;
use sdrk_io::{formats, Rate, RxStream};
use sdrk_io_virtual::{ToneSource, VirtualRx};
use sdrk_testkit::ChunkPlan;

let mut scratch = [Complex64::new(0.0, 0.0); 64];
let tone = ToneSource { freq: 0.1, amp: 0.5, phase: 0.0 };
let mut rx = VirtualRx::new(
    formats::CS16, Rate::hz(48_000)?, tone, &mut scratch, ChunkPlan::new(1, 32), &[], None,
)?;
let mut buf = [0u8; 128];
let (n, meta) = rx.read(&mut buf)?;
assert!(n > 0 && meta.start.0 == 0);
# Ok::<(), Box<dyn std::error::Error>>(())
```
