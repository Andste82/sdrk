# sdrk-io-files

Files as SDRk devices: raw sample files, SigMF recordings (with captures and annotations) and WAV files as RX and TX streams, and packet files in the JSON Lines format. Readers implement `sdrk_io::RxStream`, writers `sdrk_io::TxStream`, so they plug into a pipeline like a device. Needs `std`; depends on `sdrk-io` and `serde_json`. No features. The rules of each format are on its types and modules.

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

- **Raw files.** `RawReader` returns at most `chunk_samples` whole samples (whole packing groups) per `read`; a partial sample at the end of the file is dropped. `RawWriter` ignores timing and counts the flags of the blocks.
- **SigMF.** The datatypes `cu8`, `ci8`, `ci16_le`, `cf32_le`, `ri16_le` and `rf32_le`. Captures map to blocks with exact stream indices, gaps, `RETUNED` and anchors; versions other than 1.x, `core:dataset`, `core:metadata_only` and `core:header_bytes` other than 0 are `Unsupported`. The metadata is written by a small emitter (sorted keys, two spaces, LF, final newline), so that the bytes equal those of Python's `json.dumps(sort_keys=True, indent=2)` whatever `serde_json` features the dependency graph switches on.
- **WAV.** PCM 16-bit and IEEE float 32-bit, mono as a real signal, stereo as IQ only with `iq: true`; 8-bit, 24-bit, 32-bit integer and 64-bit float data are `Unsupported`.
- **Packet files.** One `PacketRecord` (`index`, `flags`, `data`) per line, in one canonical form: lower-case hex, the fields in any order and CRLF accepted on reading; empty lines are skipped but counted; a key that appears twice in one line is not detected (the last value counts). `to_hex` and `from_hex` are shared with the WebAssembly binding, so both representations are the same.

`examples/fm-receiver` and `examples/fm-transmitter` use these readers and writers.
