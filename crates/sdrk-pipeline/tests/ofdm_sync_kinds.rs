//! The kind `ofdm_sync` (seed 949), on the small frame of the golden case
//! `ofdm_sync/integer_offset` (256 points, a guard interval of 64, a null symbol of 320 and four
//! symbols at 256 kS/s).
//!
//! A flow validates, lists every parameter of the description in the schema, and gives the
//! samples and the packets of the block outside the pipeline, whole and in 20 chunk plans; the
//! rejected parameters have their codes and paths; the runtime parameters reach the block.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::needless_pass_by_value,
    clippy::large_stack_frames
)]

use sdrk_blocks::{Block, FrameSegment, OfdmSyncBlock, OfdmSyncConfig, Packet, PortType};
use sdrk_kernels::{C32, Rate};
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Pipeline, Registry, Report, VecStorage};
use sdrk_testkit::ChunkPlan;
use sdrk_testkit::golden::{self, Array};
use serde_json::{Value, json};

const SEED: u64 = 949;
const RATE: u64 = 256_000;

fn validate(spec: &Value) -> Report {
    Registry::standard().validate_json(&spec.to_string(), &BuildOptions::default())
}

fn build(spec: &Value) -> Pipeline {
    match Registry::standard().build_json(&spec.to_string(), &BuildOptions::default()) {
        Ok(p) => p,
        Err(e) => panic!("{e}"),
    }
}

/// The code and path of the only error of `spec`.
fn error_of(spec: &Value) -> (DiagCode, String) {
    let report = validate(spec);
    assert_eq!(report.errors.len(), 1, "{}", report.to_json());
    (report.errors[0].code, report.errors[0].path.clone())
}

/// The reference and the input of the golden case.
fn case() -> (Vec<C32>, Vec<C32>) {
    let case = golden::load("ofdm_sync", "integer_offset").unwrap();
    let cf32 = |name: &str| match case.array(name).unwrap() {
        Array::CF32(v) => v.clone(),
        _ => panic!("{name} must be cf32"),
    };
    (cf32("reference"), cf32("input"))
}

const FRAME: [FrameSegment; 5] = [
    FrameSegment {
        len: 320,
        keep: false,
    },
    FrameSegment {
        len: 320,
        keep: true,
    },
    FrameSegment {
        len: 320,
        keep: true,
    },
    FrameSegment {
        len: 320,
        keep: true,
    },
    FrameSegment {
        len: 320,
        keep: true,
    },
];

fn params(reference: &[C32]) -> Value {
    let symbol = json!({ "len": 320, "keep": true });
    let frame = json!([{ "len": 320, "keep": false }, symbol, symbol, symbol, symbol]);
    let reference: Vec<[f32; 2]> = reference.iter().map(|v| [v.re, v.im]).collect();
    json!({ "fft_size": 256, "guard_len": 64, "frame": frame, "reference": reference })
}

fn flow(params: Value) -> Value {
    json!({
        "sdrk": 1, "name": "sync",
        "settings": { "max_chunk": 4096 },
        "inputs": { "iq": { "type": "c32", "rate_hz": RATE } },
        "nodes": { "sync": { "kind": "ofdm_sync", "params": params } },
        "edges": [
            { "from": "iq", "to": "sync" },
            { "from": "sync", "to": "out" },
            { "from": "sync", "to": "frames", "from_port": "frames" }
        ],
        "outputs": {
            "out": { "type": "stream", "capacity": 20_000 },
            "frames": { "type": "packets" }
        }
    })
}

type Tag = (u64, Vec<u8>);

/// The block outside the pipeline.
fn reference(cfg: &OfdmSyncConfig<'_>, x: &[C32]) -> (Vec<C32>, Vec<Tag>) {
    let mut block = OfdmSyncBlock::new(cfg, Rate::hz(RATE).unwrap(), &mut VecStorage).unwrap();
    let mut out = vec![C32::default(); x.len()];
    let mut frames = vec![Packet::default(); 16];
    let mut tags = Vec::new();
    let (mut used, mut made) = (0, 0);
    while used < x.len() {
        let p = block
            .process(&x[used..], (&mut out[made..], &mut frames))
            .unwrap();
        tags.extend(
            frames[..block.produced_packets()]
                .iter()
                .map(|p| (p.index, p.data().to_vec())),
        );
        used += p.consumed;
        made += p.produced;
    }
    out.truncate(made);
    (out, tags)
}

fn run(
    p: &mut Pipeline,
    x: &[C32],
    sizes: &mut dyn Iterator<Item = usize>,
) -> (Vec<C32>, Vec<Tag>) {
    let (mut out, mut tags) = (Vec::new(), Vec::new());
    let mut buf = vec![C32::default(); 20_000];
    let mut packets = vec![Packet::default(); 16];
    let mut at = 0;
    while at < x.len() {
        let n = sizes.next().unwrap().min(x.len() - at);
        p.push("iq", InputData::C32(&x[at..at + n])).unwrap();
        at += n;
        let k = p.read_stream("out", &mut buf).unwrap();
        out.extend_from_slice(&buf[..k]);
        let k = p.read_packets("frames", &mut packets).unwrap();
        tags.extend(packets[..k].iter().map(|p| (p.index, p.data().to_vec())));
    }
    (out, tags)
}

#[test]
fn the_flow_equals_the_block_in_every_chunk() {
    let (r, x) = case();
    let cfg = OfdmSyncConfig {
        fft_size: 256,
        guard_len: 64,
        frame: &FRAME,
        reference: &r,
        ..OfdmSyncConfig::default()
    };
    let want = reference(&cfg, &x);
    assert!(want.1.len() >= 2, "{:?}", want.1);
    let spec = flow(params(&r));
    assert!(validate(&spec).is_ok(), "{}", validate(&spec).to_json());
    let got = run(&mut build(&spec), &x, &mut std::iter::repeat(4096));
    assert!(got == want, "whole");
    for k in 0..20 {
        let plan = ChunkPlan::new(SEED * 100 + k, [1, 7, 100, 333, 1000, 4096][k as usize % 6]);
        let got = run(&mut build(&spec), &x, &mut plan.sizes());
        assert!(got == want, "{plan:?}");
    }
}

#[test]
fn every_parameter_is_listed_and_checked() {
    let registry = Registry::standard();
    let factory = registry.factory("ofdm_sync").unwrap();
    let d = factory.description();
    assert_eq!((d.outputs[0].name, d.outputs[1].name), ("out", "frames"));
    assert_eq!(d.outputs[1].types, [PortType::Packets]);
    let schema = registry.json_schema();
    let kinds = schema["properties"]["nodes"]["additionalProperties"]["oneOf"].clone();
    let entry = kinds
        .as_array()
        .unwrap()
        .iter()
        .map(|k| &k["properties"])
        .find(|p| p["kind"]["const"] == "ofdm_sync")
        .unwrap();
    let mut listed: Vec<String> = entry["params"]["properties"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    let mut described: Vec<String> = d.params.iter().map(|p| p.name.into()).collect();
    listed.sort();
    described.sort();
    assert_eq!(listed, described);
    let (r, _) = case();
    let with = |v: Value| {
        let mut p = params(&r);
        p.as_object_mut()
            .unwrap()
            .extend(v.as_object().unwrap().clone());
        flow(p)
    };
    let path = |name: &str| format!("nodes.sync.params.{name}");
    for (v, code, name) in [
        (
            json!({ "guard_margin": 33 }),
            DiagCode::OutOfRange,
            "guard_margin",
        ),
        (
            json!({ "max_integer_offset": 128 }),
            DiagCode::OutOfRange,
            "max_integer_offset",
        ),
        (
            json!({ "lock_ratio_db": 45.0 }),
            DiagCode::OutOfRange,
            "lock_ratio_db",
        ),
        (
            json!({ "null_ratio_db": "low" }),
            DiagCode::WrongType,
            "null_ratio_db",
        ),
        (json!({ "nothing": 1 }), DiagCode::UnknownParam, "nothing"),
    ] {
        assert_eq!(error_of(&with(v.clone())), (code, path(name)), "{v}");
    }
    let mut missing = params(&r);
    missing.as_object_mut().unwrap().remove("reference");
    assert_eq!(error_of(&flow(missing)).0, DiagCode::MissingParam);
    let mut short = params(&r);
    short["reference"] = json!([[1, 0]]);
    assert_eq!(error_of(&flow(short)).1, path("reference"));
}

#[test]
fn runtime_parameters_reach_the_block() {
    let (r, x) = case();
    let mut p = build(&flow(params(&r)));
    p.set_param("sync", "guard_margin", json!(16)).unwrap();
    let cfg = OfdmSyncConfig {
        fft_size: 256,
        guard_len: 64,
        frame: &FRAME,
        reference: &r,
        guard_margin: 16,
        ..OfdmSyncConfig::default()
    };
    let got = run(&mut p, &x, &mut std::iter::repeat(4096));
    assert_eq!(got, reference(&cfg, &x));
    assert!(p.set_param("sync", "guard_margin", json!(40)).is_err());
    assert!(p.set_param("sync", "fft_size", json!(512)).is_err());
    p.set_param("sync", "clock_loop_gain", json!(0.25)).unwrap();
}
