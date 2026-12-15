# Architecture

## Layers

The folder of a crate is its layer. A crate may depend only on crates in lower layers; `cargo xtask check layers` enforces this.

| Layer (folder) | Crates | May depend on | `no_std`, no heap |
| --- | --- | --- | --- |
| `crates/core` | `sdrk-device` (rank 0), `sdrk-core` (rank 1) | lower rank | yes |
| `crates/backends` | `sdrk-backend-*` | `sdrk-core`, `sdrk-device` | yes |
| `crates/facade` | `sdrk` | core, backends | yes |
| `crates/proto` | `sdrk-proto` | `sdrk-device` | yes |
| `crates/blocks` | `sdrk-blocks` | facade, core, proto | yes |
| `crates/pipeline` | `sdrk-pipeline` | blocks, proto, facade, core | no |
| `crates/io` | `sdrk-io` | core (types only) | no |
| `crates/drivers` | `sdrk-rtlsdr`, `sdrk-hackrf` | `sdrk-device` only | no (`std`, USB) |
| `crates/testing` | `sdrk-testkit` | any library crate | `no_std` by default, feature `std` |
| `bindings/*`, `examples/*`, `targets/*`, `benches/*`, `xtask` | — | anything | no |

`sdrk-proto` (M37) holds protocol logic without signal processing: the packet type `Packet` with its flags, table-driven CRCs (CRC-16/CCITT-FALSE, CRC-16/X-25, CRC-32/ISO-HDLC, the Mode S CRC-24) and the test framing `frame`. It depends on `sdrk-device` only, and nothing below `crates/blocks` depends on it: `cargo xtask check layers` ranks the folder above the facade and below the blocks and allows it the device crate alone. It is heap-free, so `cargo xtask bare-metal` builds it for `thumbv7em-none-eabihf`. `sdrk-io` does not use it: its JSON Lines packet files have their own record type ([io.md](io.md#packet-files-json-lines)), and `check layers` allows `crates/io` the crates of `crates/core` only.

`crates/drivers` (D1708) holds the hardware drivers: each implements the traits of `sdrk-device` for one family of devices over USB (`nusb`, pure Rust, no C libraries) and depends on `sdrk-device` alone, so a driver never pulls in the kernels and never another driver. The folder ranks with `crates/io` and `crates/pipeline`; only the top layer (applications, examples, `tests/system`) and hosts outside this repository such as sdrk-remote use the drivers. Keeping them in this workspace means that the traits and their implementations change in one pull request and that a host pins one revision for both. Each driver separates its logic from the transport (`Driver`/`Radio` traits) and has a simulated bus (`fake`) for tests without hardware; tests that need the device are behind the feature `hw-tests` and `#[ignore]`.

## Principles

1. Kernels, not a SIMD abstraction: a reference, a scalar and optional protokernels per backend.
2. Four internal sample types: `C32`, `CQ15`, `f32`, `Q15`; conversion only at the edges.
3. Everything up to and including `blocks` is `no_std` and heap-free; states are generic over their storage.
4. Traits per sample type; the facade composes per kernel which backend runs it.
5. Receive and transmit are equal citizens.
6. The sample index is the time base; the pipeline never reads a clock.
7. Deterministic: same backend, bit-identical output regardless of block size or partitioning.
8. Bindings configure, Rust processes. The WebAssembly bindings (`bindings/wasm`) are the first: see [wasm.md](wasm.md).

Port types: the input and the output of a block are not sample types but port types (`Ports` in `sdrk-blocks`, see [blocks.md](blocks.md#the-block-interface)). They are resolved at compile time: a stream of one sample type (`StreamElem`: `C32`, `CQ15`, `f32`, `Q15`, `u8`), a pair of streams that advance together (`Two<A, B>`) and frames of `f32` values (`Frame`). One `Block` trait therefore covers stream blocks, blocks with two inputs or outputs (M30, M33) and the spectrum; a later milestone adds packets as a further port type (`Packets`, M38).

Compositions: blocks combine into blocks in Rust, without the pipeline and without a heap. `Chain` (M27, macro `chain!`) puts two blocks in a row and passes a stream or, since M31, a pair of streams (`Two`) between them; `Fork` (M31) sends one stream into two branches and joins their outputs as a pair, with automatic delay alignment; `ParamMap` (M31) maps the flat parameter names of a composite block to the paths of its inner blocks. `Chain` and `Fork` take their buffers from the block's `Storage`, are themselves `Block`s and nest; `ParamMap` is a const table that holds no state. None of them is a pipeline kind. A *composite block* is a Rust block that computes exactly what such a composition of primitive blocks computes (rebuilding the existing composite blocks this way is in the backlog, D358). See [blocks.md](blocks.md#composite-blocks).

See [PLAN.md](PLAN.md) for the full list and the reasoning.

## Extensibility rules

- The node group is the single extension point (threads, MCU cores, GPU and network splits); kernels, backends and blocks stay untouched.
- No global mutable state.
- Everything is `Send`.
- Edges are interfaces.
- Determinism is independent of partitioning.

## Partitioning

A **node group** is a set of nodes that run together. The model has groups today (`groups`, `nodes.<name>.group`, see [pipeline.md](pipeline.md#groups-and-backend-preferences)); they have no runtime effect yet. `split_by_groups` turns a description into one ordinary description per group. Every edge between nodes of different groups becomes an output of the producer part and an input of the consumer part, with the type and the exact rate. The parts are normal pipelines: they validate, build and run like any other, and the **edges are the interfaces**. What crosses an edge is described by the [wire format](wire-format.md): a hello with the stream description, samples with their start index, and events (gaps, overflows, anchors) in band. Because the index mapping and the anchor arithmetic are exact node by node, and because every block is block-size invariant, a split pipeline gives bit-identical results and the same events as the single pipeline. The integration test `crates/pipeline/sdrk-pipeline/tests/probe_two_threads.rs` proves this for the FM receiver: group `front` in one thread, group `audio` in another, connected by `std::sync::mpsc` carrying wire-encoded messages cut at random places, ten random chunk plans, anchors and flags included.

The paper check below shows that two more kinds of partitioning need no change of kernels, blocks or the model. Nothing of this is code.

**A GPU group.** One group is mapped to a device queue. The runner of that group is a different implementation of the same contract: it takes the nodes of the group as data (the kind, the parameters and the exact rates are in the description), compiles or selects device kernels for them (the kernel names are those of `BlockFactory::kernels`, and the backend preference `{"require": "gpu"}` already expresses the wish), and keeps the group's state in device memory. Its edges are buffers: the input edge is an upload (the wire samples message is the layout of the buffer: start index, count, element type), the output edge a download. The hello of an edge stream describes the buffer (type, rate), the start indices tell the runner where a gap is, and the events that cross an edge in band are applied on the host side of the edge. The mapping rule needs only `L/M`, the delay and the origin of each node, all of which the group's description provides; `map_index` of a node stays a property of the block. Determinism is a requirement on the device kernels (they must match the scalar within the declared class of the kernel); the pipeline above does not change.

**A network split.** The two parts run on different machines. The edge is a byte stream (TCP) or a message stream (WebSocket): the sender encodes the hello, then the samples and events with `wire::encode`, the receiver appends the received bytes to a buffer and calls `wire::decode_stream`, keeping the bytes of an incomplete message for the next read, exactly as the probe does with its randomly cut pieces. Anchors and events travel in band, so the absolute time of a sample is known on both sides without a clock on the receiving machine; timed parameters cross as `param_set` messages and are acknowledged with `param_ack`. A lost connection is a gap: the receiver sees a jump of the start index and the `Gap` event of its own pipeline. Unknown message types are skipped, so a newer sender can add messages without breaking an older receiver. Compression, encryption and authentication belong to the transport and are not part of the format.

In both cases the changes are on the *outside* of the model: a new runner for a group and a new transport for an edge. The description, the blocks, the kernels and the wire format stay as they are.

## Automatic checks

`cargo xtask check` runs `layers`, `heap`, `global-state`, `names` (the block names of `docs/blocks.md`, section "Names"), `cycles` (the gates of [rules.md](rules.md) on the committed cycle results), `own-code` (no status against our own code in the documents, D2767) and `docs` (`cargo doc` with warnings as errors, the two lists of `docs/backends.md` against `xtask/src/not_accelerated.rs`, and no decision number in `docs/rules.md`; each can be run alone as `cargo xtask check <name>`); `heap` also rejects every use of `std` in the core layer but the two square roots of `sdrk_core::num` behind the feature `std` (D67: a new one needs a maintainer decision); `cargo xtask bare-metal` builds every heap-free crate for `thumbv7em-none-eabihf`. `cargo xtask schema` writes the JSON Schema of the pipeline description from the block descriptions (`schema/sdrk-pipeline-v1.json`); `cargo xtask schema --check` fails if the committed file is out of date. `cargo measure` (alias of `cargo xtask measure`) simulates the cycles per sample of every kernel and level with a core model against the comparison libraries and writes `benches/results/cycles`; `cargo xtask check cycles` judges them with `benches/limits.json` ([performance.md](performance.md)); `cargo xtask count --platform cortex-m4` counts instructions per sample where no core model exists (the Cortex-M4; `simd128` is measured in cycles since O4, D3306); `cargo xtask wasm-pkg` and `cargo xtask wasm-test` build and test the WebAssembly package ([wasm.md](wasm.md)).
