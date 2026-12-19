# File I/O (`sdrk-io-files`)

The crate `sdrk-io-files` (layer `io-impl`, std, depends on `sdrk-device` and `serde_json`) reads and writes sample files as streams: readers implement `RxStream`, writers implement `TxStream`. They plug into the pipeline (`push_with_meta`, `pull`) and into the driver conformance checks like a device does ([device.md](device.md#conformance-checks)). Packet files (JSON Lines) are read and written as a whole by `sdrk_io_files::packets`.

Errors: `sdrk_io_files::Error` is `Io(String)` (kind `Io`), `Parse { file, reason }` (kind `Parse`), `Unsupported(&'static str)` (kind `Unsupported`), `InvalidArgument(String)` and `Device(sdrk_device::Error)` (kind forwarded).

## Raw files

`RawReader::new(reader, format, rate, start, chunk_samples)` reads any `Read`. Every `read` returns at most `chunk_samples` samples and only whole samples (whole packing groups); a partial sample at the end of the file is dropped; at the end `read` returns zero bytes. The first block carries the anchor given to `with_anchor`. `RawWriter` writes any `Write`, ignores timing and counts the flags of the blocks (`flag_counts`).

## SigMF

`SigmfReader` opens `<base>.sigmf-meta` and `<base>.sigmf-data` (`open` accepts the base path with or without either extension; `new` takes the metadata text and any `Read`). `SigmfWriter::create(base, format, rate)` writes the data file while blocks arrive; `finish()` writes the metadata (`new` and `finish` work on any `Write` and return the text).

| `core:datatype` | Format |
| --- | --- |
| `cu8` | `CU8` |
| `ci8` | `CS8` |
| `ci16_le` | `CS16` |
| `cf32_le` | `CF32` |
| `ri16_le` | `RS16` |
| `rf32_le` | `RF32` |

Every other datatype (big-endian, 32-bit integer, 64-bit float, `ru8`, ...) is `Unsupported`. A format without a datatype cannot be written.

- **Sample rate.** `core:sample_rate` becomes an exact `Rate` when it is an integer or a decimal with at most six fractional digits (`num / 10^k`, reduced: `44100.5` is `88201/2`); anything else is `InvalidArgument`. The writer refuses rates it cannot write exactly.
- **Captures.** The sample at data position `p` of a capture with `core:sample_start = s` and `core:global_index = g` (default `s`) has the stream index `g + (p - s)`; that is `BlockMeta::start`. A block never spans two captures. A capture that starts above the end of the previous one sets `GAP_BEFORE`; one that starts below it is a `Parse` error. A changed `core:frequency` sets `RETUNED`. `core:datetime` becomes `TimeAnchor { index: g, unix_ns, source: Host }` on the first block of the capture. The first capture must start at sample 0.
- **Writer.** A new capture starts at the first block and whenever a block is not contiguous with the previous one (a gap), carries an anchor, carries `RETUNED`, or the frequency set by `set_frequency` changed. `core:global_index` is written only when it differs from `core:sample_start`. `OVERFLOW`, `UNDERRUN` and the burst flags have no place in SigMF and are not stored; `GAP_BEFORE` without a jump of the index cannot be represented.
- **Annotations.** `Annotation { sample_start, sample_count, freq_lower_edge, freq_upper_edge, label, comment }`, written by `annotate` and exposed by `annotations()`. Positions are positions in the data file, as in the SigMF specification, not stream indices; a missing `core:sample_count` reads as 0.
- **Time.** `core:datetime` is `YYYY-MM-DDTHH:MM:SS[.fraction]Z` (UTC). `parse_iso8601_ns` and `format_iso8601_ns` convert to and from unix nanoseconds with their own calendar arithmetic (no date crate); the fraction has one or more digits, digits beyond the ninth are cut off, the writer uses the shortest exact fraction. Years 0001 to 9999 are accepted as long as the value fits an `i64` (1677 to 2262).
- **JSON.** The metadata is written with sorted keys, two-space indentation and LF line ends; the golden vector `io/sigmf_cu8_meta` contains the expected bytes produced by Python's `json`.
- **Not supported.** Versions other than 1.x, `core:dataset` (non-conforming datasets), `core:metadata_only` and `core:header_bytes` other than 0.

## WAV

`WavReader::new(reader, iq, chunk_samples)` reads PCM 16-bit and IEEE float 32-bit, plain or `WAVE_FORMAT_EXTENSIBLE`, one or two channels; unknown chunks before `data` are skipped. A mono file is a real signal (`RS16`, `RF32`); a stereo file must be read with `iq: true` and gives `CS16` or `CF32` (I = left channel); the other combinations are `InvalidArgument`. A data size of `0xFFFFFFFF` (streamed files) reads to the end of the input; a size larger than the data reads what is there.

`WavWriter::new(writer, format, rate)` writes `RS16`, `RF32`, `CS16` or `CF32` with the canonical 44-byte header (the `fmt ` chunk has 16 bytes also for float data) and patches the sizes in `finish()`. The rate must be a whole number of hertz that fits 32 bits; data beyond 4 GiB is `Unsupported`. The golden vectors `io/wav_pcm16_mono` (written with the Python `wave` module) and `io/wav_float32_stereo` (built with `struct`) contain the expected files.

## Packet files (JSON Lines)

`sdrk_io_files::packets::write_jsonl(writer, &records)` writes one `PacketRecord` per line and `read_jsonl(reader)` reads them back (any `BufRead`), for the packet inputs and outputs of the pipeline ([pipeline.md](pipeline.md)). A `PacketRecord` holds the three fields of a line (`index`, `flags`, `data`); `sdrk-io-files` stays on the core types (R2) and does not know the packet type `Packet` of `sdrk-proto`, so the caller converts, for example `Packet::new(r.index(), PacketFlags::from_bits(r.flags()), r.data())`:

```text
{"index":123,"flags":1,"data":"1acf"}
{"index":2280,"flags":2,"data":""}
```

- **Fields.** Exactly `index` (the sample index of the packet, an unsigned 64-bit integer), `flags` (the bits of `PacketFlags` of `sdrk-proto`: `CRC_OK = 1`, `CRC_FAIL = 2`, `CORRECTED = 4`, `TRUNCATED = 8`; any unsigned 32-bit value is kept) and `data` (the payload as lower-case hex, two digits per byte, no spaces, at most `MAX_DATA_BYTES` = 256 bytes, the capacity of a packet). The writer emits them in this order without spaces and ends every line with LF; the reader accepts any field order and CRLF line ends.
- **Errors.** An unknown or missing field, a value of the wrong type or range (a negative or fractional `index`, `flags` above 2^32 - 1), hex with upper-case letters, other characters or an odd number of digits, data longer than 256 bytes and text that is not a JSON object are `Parse { file: "line <n>", reason }`, with `n` counted from 1 (for example `cannot parse line 3: unknown field \`extra\``). Input that is not UTF-8 is an `Io` error.
- **Empty lines.** Lines that are empty or hold only white space are skipped; they still count for the line numbers.
- **Helpers.** `to_hex(&[u8])` and `from_hex(hex)` convert the `data` field; the WebAssembly binding uses them for its packet objects ([wasm.md](wasm.md#packets)), so the two representations are the same.

## Command-line examples

`examples/fm-receiver` and `examples/fm-transmitter` use these readers and writers; see [README of the examples](../examples/README.md).
