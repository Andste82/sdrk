# sdrk-io

The device interface of SDRk: the shared error classification, raw sample formats, exact time types, the RX and TX stream traits (synchronous and async) and the optional control capabilities of a device. The lowest layer: `no_std`, heap-free, without dependencies, so that drivers outside SDRk can rely on it. No features. Sample conversion (`convert`, `view_cq15`, `view_c32`) is in `sdrk-core`; the conformance checks that drivers run against these traits are `sdrk_testkit::conformance`.

```rust
use sdrk_io::{formats, Rate};
assert_eq!(formats::CU8.bytes_for_samples(10)?, 20);
assert_eq!(Rate::new(96_000, 2)?, Rate::hz(48_000)?);
# Ok::<(), sdrk_io::Error>(())
```

## Errors

`ErrorKind` classifies every error in the workspace (`invalid_argument`, `length_mismatch`, ...). Each crate has its own `Error` that implements `SdrkError::kind`.

## Formats

`SampleFormat` describes raw bytes: amplitude = (raw - offset) / full scale; packed containers are LSB-first and little-endian, values in the order I0, Q0, I1, Q1, ... The rules are on the type, the devices of the constants on `formats`. Big-endian hosts fail to compile.

**Packing rules.** `Packed12` (2 values in 3 bytes):

```text
byte:   b0        b1        b2
bits:   7......0  7..4 3..0  7......0
        v0[7:0]   v1[3:0]   v1[11:4]
                  v0[11:8]
v0 = b0 | (b1 & 0x0F) << 8
v1 = (b1 >> 4) | b2 << 4        (both sign-extended from 12 bits)
```

`Packed10` (4 values in 5 bytes): the 40 bits are read LSB-first as four consecutive 10-bit values, each sign-extended from 10 bits. `Bits1`: 8 values per byte, bit 0 first.

**Real inputs.** A device that delivers real samples (`RS16`, `RF32`) puts the whole band from 0 to `fs / 2` into one value per sample. `convert` and the automatic conversion of a raw pipeline input produce `f32` or `Q15` from them; the block `real_to_iq` then shifts the signal by `fs / 4` and halves the rate, so a station at the real frequency `f` is tuned with a `ddc` frequency of `f - fs / 4` (the flow `real_input_fm_receiver`). Planar layouts cannot be streamed. On the output side a real stream takes a real format (`rs16`, `rf32`) through the real `convert_out`, a complex stream a complex one.

## Time model

`SampleIndex(u64)` is the position of a sample in a stream, `Rate` an exact reduced fraction of samples per second, `Ratio` the exact out/in factor of a rate-changing block. Floats are never used for time. `TimeAnchor { index, unix_ns, source }` states that sample `index` was taken at `unix_ns`; `time_of` extrapolates to any other index, rounding toward negative infinity. A timestamp in the ISO 8601 form `YYYY-MM-DDTHH:MM:SS[.f+]Z` (UTC only) is converted by `sdrk-io-files`.

## Streams and control

`RxStream::read` fills a buffer with whole samples (and whole packing groups) and returns the bytes written plus a `BlockMeta` (start index, `BlockFlags`, optional anchor). `TxStream::write` accepts whole samples and a `BlockMeta` (optionally `tx_time_ns` for timed bursts); `poll_status` reports underruns, late bursts and burst completion. `AsyncRxStream` and `AsyncTxStream` (module `asyncio`) mirror them for transports that cannot block (WebUSB, Web Serial, async USB stacks), without a `Send` bound and without an executor.

A driver implements only the control traits its hardware supports: `Device`, `Tuner`, `RateControl`, `GainControl` (`set_gain(stage, db)`, `None` = overall gain), `BandwidthControl`, `HardwareTime`, `TimedCommands`. `Capabilities` is built from `static` data and returned by reference. Device discovery and creation belong to the driver crates.

## Drivers

The drivers of this repository are `sdrk-io-rtlsdr`, `sdrk-io-hackrf` (USB) and `sdrk-io-espiq` (ESP32 boards with the ESPIQ firmware, on USB or a serial port); they need `std` and depend on `sdrk-io` alone. Each reports the first block of a stream with a host-time anchor (`TimeSource::Host`), drops transfers the reader does not take in time (`OVERFLOW` and `GAP_BEFORE` on the next block, the index advanced by the lost samples) and fails a stream with `Disconnected` when the device is unplugged.
