# sdrk-io-files

Files as SDRk devices: raw sample files, SigMF recordings (with captures and annotations) and WAV files as RX and TX streams, and packet files in the JSON Lines format. Readers implement `sdrk_io::RxStream`, writers `sdrk_io::TxStream`, so they plug into a pipeline like a device. Needs `std`; depends on `sdrk-io` only. No features.

```rust
use sdrk_io::{formats, Rate, RxStream, SampleIndex};
use sdrk_io_files::RawReader;
let bytes = [128u8, 128, 255, 0];
let mut rx = RawReader::new(&bytes[..], formats::CU8, Rate::hz(2_400_000)?, SampleIndex(0), 1024)?;
let mut buf = [0u8; 16];
let (n, meta) = rx.read(&mut buf)?;
assert_eq!((n, meta.start.0), (4, 0));
# Ok::<(), sdrk_io_files::Error>(())
```
