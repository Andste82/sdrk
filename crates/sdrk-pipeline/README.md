# sdrk-pipeline

Signal-processing graphs described as data. A pipeline is a JSON or YAML document (inputs, nodes, edges, outputs); this crate validates it with machine-readable diagnostics, builds it into a `Pipeline` over the blocks of `sdrk-blocks` and runs it in push mode, or in pull mode for transmit. Edges carry sample streams, frames, lane streams or packets. Memory is allocated once, in `build`; processing does not allocate.

Feature `yaml` (default): YAML input (`PipelineSpec::from_yaml`).

```rust
use sdrk_pipeline::{BuildOptions, InputData, Registry};

let json = r#"{
  "sdrk": 1,
  "name": "tone-level",
  "settings": { "precision": "f32", "max_chunk": 1024 },
  "inputs": { "rf": { "format": "cu8", "rate_hz": 48000 } },
  "nodes": { "gain": { "kind": "scale", "params": { "gain_db": -6 } } },
  "edges": [ { "from": "rf", "to": "gain" }, { "from": "gain", "to": "out" } ],
  "outputs": { "out": { "type": "stream" } }
}"#;
let registry = Registry::standard();
let report = registry.validate_json(json, &BuildOptions::default());
assert!(report.is_ok(), "{}", report.to_json());
let mut pipeline = registry.build_json(json, &BuildOptions::default())?;
pipeline.push("rf", InputData::Raw(&[255, 128, 255, 128]))?;
let mut out = [sdrk_kernels::C32::default(); 4];
assert_eq!(pipeline.read_stream("out", &mut out)?, 2);
# Ok::<(), sdrk_pipeline::Error>(())
```

The fields, codes, limits and errors are documented on their types (`PipelineSpec`, `DiagCode`, `Limits`, `Error`); the block kinds and their parameters in the JSON Schema (`schema/sdrk-pipeline-v1.json`). The sample-index time base is in `docs/architecture.md`.

## The description

`name` is required; the sections `settings`, `inputs`, `nodes`, `edges` and `outputs` may be absent on load but are always written (`groups` only when not empty), the optional fields only when given, so that `to_json(config())` of an unchanged pipeline equals `to_json(from_json(input))`. Duplicate keys inside one JSON object are not detected (the last one wins): `serde_json` does not report them.

- **Inputs** take raw bytes in a `format` (an automatic `<input>__convert` node follows, the real variant for a real layout) or converted samples of a `type`, or packets. Inputs, nodes and outputs share one namespace; `<input>__convert`, `<output>__convert_out` and `<node>__align` are reserved.
- **Stereo audio.** A stereo audio stream is a stream of the complex sample type of the precision: `re` is the left channel, `im` the right, the interleaved layout of sound cards and WAV files. No port type `stereo` exists: every block on complex streams treats both channels alike.
- **Edges.** A source may fan out (all readers share one buffer, each at its own position); every input port and every output has exactly one incoming edge; an edge names its port in the field `port` (`a` without it); the short form `"to": "pll.b"` is not supported, one way is enough. A node may have a second output that carries packets beside its samples (`tags` of `subcarrier_demap` and `ofdm_demod`): an edge names the output port of its source in the field `from_port`, by the name in the description of the kind (the first one without it). An output port without a reader is discarded, as long as another one of the node is read. Two inputs of a node have the same type (unless the kind's ports accept different lists, as `fm_stereo_rds_mod`: then each port is checked against its own list), the same exact rate and the same clock domain (the pipeline input they derive from). Their group delays from the input are added up exactly; a whole difference inserts `<node>__align` (kind `delay`) in front of the port with the smaller delay, `"align": "none"` turns it into a warning.
- **Packet edges** connect only packet ports. A packet stream has a nominal rate for buffer sizing only: a packet input its `rate_hz` (1 Hz without it), the stream of an encoder the `rate_hz`, the stream of a decoder its input rate times `max_per_input`. `rate_hz` is required where an encoder reads the input at port `a` and ignored with a warning where only port `b` of a clocked encoder reads it. A node with packets in and packets out (`sensor_decode`) keeps the indices of the packets it reads (`NodeRt::packets_in`); an encoder maps them.
- **Structured parameters** (`frame` of `to_lanes` and `from_lanes`, `active` and `permutation` of `subcarrier_demap` and `subcarrier_map`, `reference` of `differential_mod`, and those of the composites `ofdm_demod` and `ofdm_mod`) are JSON lists or objects of a form fixed by their shape (`ParamShape`), complex values as a list of pairs `[re, im]`; they are build parameters.
- **Lane edges** carry M streams side by side, each step with its tag; a reading factory learns the width, and the steps of a frame if they are known, through `BlockFactory::check`, which takes the `PortKind` arriving at port `a`. A width that the kind does not take is a `type_mismatch` of the node. `differential_mod` with `start` `reference` adds a step to every frame, `differential_demod` with `reset_on_frame` takes one away, and the rate behind them counts it. Rates, delays and buffer sizes of a lane stream are in time steps.
- **Frame edges** carry the frames of a frame node (`spectrum`) to an output or to nodes that read frames (`spectrum_reduce`, `spectrum_hold`, `spectrum_smooth`). The length of a frame is part of the type: a reading node names it by its parameter `fft_size`, and a frame of another length from the node that feeds it, whatever its kind, is a `type_mismatch` at the port that names both nodes and both lengths; samples into a frame port and frames into a sample port are one too. A frame node read by nodes writes a buffer of 4 frames (`FRAME_SLOTS`), with back-pressure like a sample stream; an output on the same frames drains it into its own queue. A node that reads frames takes one per call and passes its `FrameMeta` on, so a frames output behind it reports the indices of the frame node in front; a timed change of one of its parameters applies before the first frame whose first sample lies at or after the change.
- **Outputs** have their own queue behind the shared buffer of their source, so each output has its own drop policy without changing what other readers see. Under `error`, `push` fails before it consumes anything when `ceil(len * R) + 1` elements (capped at the capacity) might not fit; a block that still produces more keeps its data (back-pressure) and reading continues the processing. `Pipeline::dropped(output)` counts what `drop_oldest` and `drop_newest` discard.

## Validation and build

`validate` reports all problems at once in two stages, the graph only when the structure is sound; every code has a corpus file in `tests/invalid`. `rate_unsupported` is a rejection by the block for the rate at its input, at the path of the named parameter; `out_of_range` a limit of the description; `invalid_value` the right type with an impossible value. The figures of `validate` are estimates of the factories (group delay, memory with the factory's `min_input`); the report of the built pipeline has the exact values of the blocks.

- **Order.** The automatic nodes are placed in this order: input converters (inputs sorted by name), user nodes in topological order (ties by the first appearance in `edges`), output converters (outputs sorted by name).
- **Buffers.** The buffer after node `k` holds `ceil(max_chunk * R_k) + min_input + 64` elements (`min_input` the largest of its readers, at build each the larger of the factory's estimate and the built block's `min_input()`), at least `min_room + 64` (`min_room`, the smallest output of its writer, which only a block with large output blocks such as `correlate` reaches); a packet buffer `ceil(max_chunk * R) + 4` packets.
- **Cost** (`cost_per_input_sample`) is an estimate in multiply-accumulates: the sum of every node's cost per input sample weighted by the sample rate at the node, divided by the input samples per second; each factory gives the cost of its kind.
- **Backend preferences** (`backend.require`, `backend.prefer`) look up every kernel of `BlockFactory::kernels_for` (the kernels a node with these parameters calls, such as `psk_demod` with `variant` `offset`) for the complex and the real type of the precision; a fused kernel (`chained`) is not judged, its parts are. A composite kind has no kernel of its own: their factories name the kernels they call.

## Running

- **Push mode.** `push` consumes all of its data or fails before consuming anything; nodes run until none can progress. Blocks count elements, the pipeline sample indices: `map_rel` converts with the packing groups of the raw streams, and `Block::map_index(rel_in) -> u64` (default `ceil(rel_in * L / M)`) maps an index through a block. Each stream keeps its `origin_idx`, each node its origin pair, each output queue up to 64 marks where its indices are not contiguous.
- **Gaps.** A start above the expected index is a gap: the missing samples map with the nominal ratio, `ceil(missing * L / M)` of the previous stream, data waiting in a buffer is discarded, and the result equals two separately reset runs. A node that reads frames stands at the first sample after the gap until its next frame.
- **Parameters.** `set_param` checks the node, the name, that the parameter is a runtime parameter (`ReadOnlyParameter` otherwise), then type and range; `config()` writes back only the runtime parameters that were changed (one bit per parameter). A timed change ends the next `process` call of the node at its sample; one whose target has passed at the time of the call applies at once with `late: true`.
- **Pull mode.** `Pipeline::pull` asks `provide` for `ceil(missing / R) + min_input` elements of the input, at most `max_chunk`; `underrun: zeros` fills with silence in the format of the output (made by a second `convert_out` over zeros at build), outside the index space of the output. A packet input never underruns: with no packet waiting, the encoder at the start of the path sends its idle signal, called again up to 64 rounds per step when one round does not move the output. Bursts: the state is `Continuous`, `Idle`, `Armed`, `Active` or `Ending`; `end_burst` flushes the filter tails with zeros (an encoder sends idle samples instead), resets every node the output depends on, the branches into port `b` included, and the output index continues across bursts.
- **`Pipeline::reset()`** also clears events, anchors, pending parameter changes and the burst state, and starts every index at 0 again; statistics are kept.
- **`Pipeline::reset_node(name)`** resets the block of one node that reads frames and nothing else, for example `spectrum_hold` or `spectrum_smooth` after a retune: the streams, queues, indices, events, pending parameter changes and the other nodes are kept, so the next output follows on without a gap. An unknown name is `UnknownNode`; a node that reads samples is `InvalidState`, since it counts its indices from its reset and its reset would move the indices of everything behind it (`reset` resets the whole pipeline). There is no run-time parameter for it. `sdrk-js` has it as `resetNode`.
- **Clock drift.** `drift::PipelineDrift` steers the `ppm` of a tunable `resample` from the fill of a stream output; call `update` before every push and every read.

## Groups and the wire format

Groups and backend preferences are part of the model only, without a runtime effect yet. Inputs and outputs have no group: an input is copied into every part whose nodes read it, an output belongs to the group of the node that feeds it (`main` when an input feeds it directly). `split_by_groups` returns one description per group, a cut edge `a -> b` becoming the output and the input `edge__a__b`; an edge that carries packets cannot cross groups yet. The module `wire` is the versioned format of the messages between the parts of a split pipeline.

## Examples

The flows in `examples/flows`, each with a commented YAML twin, are valid against the schema and covered by the tests; the YAML comments explain their parameters.
