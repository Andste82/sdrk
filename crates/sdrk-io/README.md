# sdrk-io

The device interface of SDRk: sample formats, time types, the RX and TX stream traits (synchronous and async) and the optional control capabilities of a device. The lowest layer: `no_std`, heap-free, without dependencies, so that drivers outside SDRk can rely on it. No features.

```rust
use sdrk_io::{formats, Rate};
assert_eq!(formats::CU8.bytes_for_samples(10)?, 20);
assert_eq!(Rate::new(96_000, 2)?, Rate::hz(48_000)?);
# Ok::<(), sdrk_io::Error>(())
```
