# sdrk

SDRk for JavaScript. Describe a software-defined-radio signal chain as JSON (or with the
`FlowBuilder`), build it, push samples in and read samples, frames and events out. All the signal
processing runs in WebAssembly built from Rust; JavaScript only configures and moves blocks of
data (one copy per block).

```js
import { init, Pipeline } from "sdrk";

await init(); // loads the SIMD128 build where the engine has it, the scalar build otherwise

const pipeline = Pipeline.fromJson(flowJson); // throws SdrkError with diagnostics if invalid
pipeline.push("rf", cu8Bytes); // Uint8Array from the radio
const audio = new Float32Array(4096);
const n = pipeline.readStream("audio", audio); // samples read
pipeline.setParam("tune", "frequency_hz", 610_000); // retune now ...
pipeline.setParam("tune", "frequency_hz", 620_000, { input: "rf", index: 1_000_000n }); // ... or at a sample
for (let e; (e = pipeline.pollEvent()); ) console.log(e.type, e.output, e.index);
```

The bindings only configure: they build a pipeline from JSON (or from the `FlowBuilder`), set parameters, push and pull data and read streams, frames, packets and events. Data crosses the boundary once per block: `push` copies the typed array into a buffer that was allocated when the pipeline was built, `readStream` copies out of one; nothing allocates per call. The complete types are in `index.d.ts` and `builder.d.ts`; the description of a flow is that of the Rust crate `sdrk-pipeline` and its JSON Schema (`schema()`). Beyond the pipeline the package has `chunkSize` and `dropped` (to size the buffers and to see what a drop policy discarded), `BlockFlags`, `PacketFlags`, `backends()` (kernel to `"simd"`, `"scalar"` or `"chained"` for the loaded build), `simdSupported()`, `defaultVariant()` and `loadedVariant()`.

## Typed arrays

The typed array must match the stream; a mismatch throws `SdrkError` with `kind` `"InvalidArgument"`.

| Stream | Typed array | Layout |
| --- | --- | --- |
| raw bytes (an input with a `format`) | `Uint8Array` | bytes of the format, for example CU8 `I Q I Q ...` |
| `c32` (complex `f32`) | `Float32Array` | interleaved `re, im, re, im, ...` |
| `f32` (real) | `Float32Array` | one value per sample |
| `cq15` (complex Q15) | `Int16Array` | interleaved `re, im, ...`, value = raw / 32768 |
| `q15` (real Q15) | `Int16Array` | one value per sample |

Counts are in samples (bytes for raw streams): a complex stream of 100 samples is a typed array
of length 200, and a complex array of odd length throws `LengthMismatch`. `push` takes at most
`settings.max_chunk` samples; more throws `LengthMismatch`. `readStream` reads as much as fits
`out`, through the output buffer of `chunkSize(output)` samples in as many steps as needed.
`readFrame` needs a `Float32Array` of exactly the frame length and returns
`{ firstSample, averaged, exponent }` or `null`.

## Metadata, time and events

`meta` of `push` is `{ start?, flags?, anchor?, txTimeNs? }`. Without `start` the block follows
the previous one, so that a block with only an `anchor` or `flags` does not create a gap. An
`anchor` is `{ index, unixNs, source? }` with `source` one of `"device"`, `"host"`, `"gps"`,
`"unknown"` (default). 64-bit values (`index`, `start`, `txTimeNs`, `unixNs`, `firstSample`,
`missing`, `count`, the counters of `stats()`) are `bigint` in everything the library returns;
where it takes a value, a `number` that is a safe integer is accepted as well.

`setParam(node, name, value, at)`: `at` is `undefined` (the next sample the node processes),
`{ input, index }` (a sample index of a pipeline input) or `{ unixNs }` (an absolute time; needs
an anchor). The change shows up as a `paramApplied` event. `pollEvent()` returns `null` or an
`SdrkEvent` with `type`, `output` and `index`.

`resetNode(node)` resets the state of one node that reads frames, for example a
`spectrum_hold` after a retune; the queues, the indices and the other nodes are kept. A node on
samples counts its indices from its reset and throws `InvalidState`; `reset()` resets the whole
pipeline.

## Packets

Packet inputs and outputs (`"type": "packets"`) carry no typed array: a packet is the object
`{ index, flags, data }`, the fields of a line of the JSON Lines packet files of `sdrk-io-files`.
`data` is the payload as lower-case hex (at most 256 bytes), `flags` an OR of `PacketFlags`,
`index` the sample index where the packet starts. `pushPackets(input, packets)` takes an `Array`
(`index` and `flags` default to 0); bad hex or a missing `data` throws `InvalidArgument`, more
than `max_chunk` packets `LengthMismatch`, and all of them are taken or none.
`readPackets(output)` returns every waiting packet, oldest first. The sample calls on a packet
port and the packet calls on a sample port throw `InvalidArgument`; `available` and `dropped`
count packets.

`new RdsDecoder()` exposes the RDS helpers of `sdrk_proto::rds`, so that a page shows the station
data of an `rds_decode` output with the rules and the character set of Rust:
`push(pipeline.readPackets("rds"))`, then `pi()`, `pty()`, `tp()`, `ps(charset)`,
`rt(charset)`, `psPartial(charset)`, `rtPartial(charset)`; `rdsDecodeText` and `rdsEncodeText`
convert text. `charset` is `"rds"` (IEC 62106 Annex E, the default), `"utf8"` or `"auto"`.

## Pull mode

`pull(output, out, source)` makes one pull call of a transmit output and may return fewer
samples than `out` holds. `source(input, max)` returns a typed array of at most `max` samples,
or `null` when the input is exhausted; for a packet input an `Array` of packets, where `null`
or an empty array means "nothing to send now" (the encoder sends its idle signal). An exception
of the source comes out of `pull` unchanged. `pull` returns `{ samples, meta }`;
`beginBurst(output, txTimeNs?)` and `endBurst(output)` frame bursts, and a burst boundary ends a
pull call.

## Errors

Every failing call throws an `SdrkError` (`name === "SdrkError"`) with `kind` (the Rust
`ErrorKind`: `"InvalidArgument"`, `"LengthMismatch"`, `"CapacityExceeded"` for a full output with
the drop policy `error`, `"Validation"`, ...), for a failed build `code`, `path` and all
`diagnostics` (`{ path, code, message }`), and `message`. `validate()` returns the same
diagnostics in the `errors` of its `Report` and never throws, so a UI can show every problem at
once, syntax errors included (`code: "syntax"`). Calls that throw leave the pipeline usable.

## Variants

| File | Build | Used when |
| --- | --- | --- |
| `sdrk_simd.wasm` | WebAssembly SIMD128 | automatically, if the engine validates a v128 instruction |
| `sdrk_scalar.wasm` | no SIMD, portable scalar only | automatically otherwise |
| `sdrk_relaxed.wasm` | SIMD128 and relaxed SIMD | only with `init({ variant: "relaxed" })` (if the package was built with `--relaxed`) |

The scalar build gives the same bits on every platform. The SIMD builds meet the numeric contracts
of the kernels but differ in the last bits; the relaxed build lets the engine fuse
multiply-adds, so its last bits depend on the host CPU.

## Workers

A `Pipeline` belongs to one thread. Run one pipeline per Worker and move data with transferable
`ArrayBuffer`s (`postMessage(buffer, [buffer])`). When the page is cross-origin isolated (headers
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`) you can use
`SharedArrayBuffer` ring buffers between a producer (for example a WebUSB reader) and the Worker
instead. The WebAssembly memory itself is not shared; the Worker copies from the ring buffer into
the pipeline.

## Serving the files

`init({ variant: "auto" })` (the default) validates a one-function module with a `v128`
instruction. `init` returns the API of the build it loaded, and the first successful call also
binds the module-level exports. Two builds can be loaded side by side, each with its own
`SdrkError` class. In a browser `init()` fetches `sdrk_<variant>.wasm` next to `index.js`. Serve it as
`application/wasm`. To load it from elsewhere pass `init({ wasm: url })`. In Node 20 or later
the file is read from disk.
