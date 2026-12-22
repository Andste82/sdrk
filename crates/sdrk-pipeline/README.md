# sdrk-pipeline

Signal-processing graphs described as data. A pipeline is a JSON or YAML document (inputs, nodes, edges, outputs); this crate validates it with machine-readable diagnostics, builds it into a `Pipeline` over the blocks of `sdrk-blocks` and runs it in push mode, or in pull mode for transmit. Edges carry sample streams, frames or packets. Memory is allocated once, in `build`; processing does not allocate.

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
