//! The kinds `differential_demod`, `moving_sum` and `ofdm_demod`.
//!
//! The flow of the building blocks, the composite in a flow and the block outside the pipeline
//! give the same soft bits and tag packets, whole and with 20 chunk plans (seed 938); the guard
//! interval correlation `differential_demod` -> `moving_sum` equals its blocks; every rejected
//! parameter and input with its code and path; `frame_start` and `soft_scale` at run time; the
//! index behind an input gap after `frame_start` was written; anchors, rates and gaps behind the
//! symbols without output.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::needless_pass_by_value,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::large_stack_frames,
    clippy::large_stack_arrays,
    clippy::manual_assert_eq
)]

#[path = "../../sdrk-blocks/tests/common/dab.rs"]
mod dab;
#[path = "common/dab.rs"]
mod dab_params;

use sdrk_blocks::{
    Block, DifferentialDemodBlock, DifferentialDemodConfig, MovingSumBlock, MovingSumConfig,
    MovingSumOutput, OfdmDemodBlock, OfdmDemodConfig, Packet, PortType,
};
use sdrk_io::{BlockMeta, SampleIndex, TimeAnchor, TimeSource};
use sdrk_kernels::{C32, Rate};
use sdrk_pipeline::{
    BuildOptions, DiagCode, EventKind, InputData, Pipeline, Registry, Report, VecStorage,
};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

const SEED: u64 = 938;
const FIRST: usize = 777;
const FRAME: usize = 196_608;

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

fn noise(n: usize, seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 3);
    (0..n)
        .map(|_| C32::new(rng.normal() as f32 * 0.5, rng.normal() as f32 * 0.5))
        .collect()
}

fn outputs() -> Value {
    json!({ "soft": { "type": "stream", "capacity": 40_000 }, "frames": { "type": "packets" } })
}

/// The five building blocks as nodes.
fn chain_flow() -> Value {
    json!({
        "sdrk": 1, "name": "dab",
        "settings": { "max_chunk": 4096 },
        "inputs": { "iq": { "type": "c32", "rate_hz": 2_048_000 } },
        "nodes": {
            "cut": { "kind": "to_lanes",
                "params": dab_params::with(dab_params::to_lanes(), json!({ "frame_start": FIRST })) },
            "fft": { "kind": "fft" },
            "diff": { "kind": "differential_demod", "params": { "reset_on_frame": true } },
            "carriers": { "kind": "subcarrier_demap", "params": dab_params::subcarrier_demap() },
            "bits": { "kind": "symbol_demap", "params": dab_params::symbol_demap() }
        },
        "edges": [
            { "from": "iq", "to": "cut" },
            { "from": "cut", "to": "fft" },
            { "from": "fft", "to": "diff" },
            { "from": "diff", "to": "carriers" },
            { "from": "carriers", "to": "bits" },
            { "from": "carriers", "to": "frames", "from_port": "tags" },
            { "from": "bits", "to": "soft" }
        ],
        "outputs": outputs()
    })
}

/// The composite as the only node.
fn ofdm_flow(params: Value) -> Value {
    json!({
        "sdrk": 1, "name": "dab",
        "settings": { "max_chunk": 4096 },
        "inputs": { "iq": { "type": "c32", "rate_hz": 2_048_000 } },
        "nodes": { "ofdm": { "kind": "ofdm_demod", "params": params } },
        "edges": [
            { "from": "iq", "to": "ofdm" },
            { "from": "ofdm", "to": "soft" },
            { "from": "ofdm", "to": "frames", "from_port": "tags" }
        ],
        "outputs": outputs()
    })
}

type Tag = (u64, Vec<u8>);

/// The block outside the pipeline.
fn reference(cfg: &OfdmDemodConfig<'_>, x: &[C32]) -> (Vec<f32>, Vec<Tag>) {
    let fs = Rate::hz(2_048_000).unwrap();
    let mut block = OfdmDemodBlock::new(cfg, fs, &mut VecStorage).unwrap();
    let mut bits = vec![0.0; 2 * x.len()];
    let mut tags = vec![Packet::default(); 200];
    let p = block.process(x, (&mut bits, &mut tags)).unwrap();
    assert_eq!(p.consumed, x.len());
    bits.truncate(p.produced);
    let tags = tags[..block.produced_packets()].iter();
    (bits, tags.map(|p| (p.index, p.data().to_vec())).collect())
}

fn run(
    p: &mut Pipeline,
    x: &[C32],
    sizes: &mut dyn Iterator<Item = usize>,
) -> (Vec<f32>, Vec<Tag>) {
    let (mut bits, mut tags) = (Vec::new(), Vec::new());
    let mut buf = vec![0.0f32; 50_000];
    let mut packets = vec![Packet::default(); 64];
    let mut at = 0;
    while at < x.len() {
        let n = sizes.next().unwrap().min(x.len() - at);
        p.push("iq", InputData::C32(&x[at..at + n])).unwrap();
        at += n;
        let k = p.read_stream("soft", &mut buf).unwrap();
        bits.extend_from_slice(&buf[..k]);
        let k = p.read_packets("frames", &mut packets).unwrap();
        tags.extend(packets[..k].iter().map(|p| (p.index, p.data().to_vec())));
    }
    (bits, tags)
}

#[test]
fn the_composite_the_flow_and_the_block_agree_in_every_chunk() {
    let mut cfg = dab::ofdm_demod();
    cfg.to_lanes.frame_start = FIRST as u64;
    let x = noise(FIRST + 2 * FRAME + 9000, SEED);
    let want = reference(&cfg, &x);
    // Two frames of 75 symbols, and one symbol behind the third reference.
    assert_eq!(want.0.len(), (2 * 75 + 1) * 3072);
    let tag = vec![1, 0, 0, 0x80];
    let frame = 75 * 3072;
    assert_eq!(
        want.1,
        [(0, tag.clone()), (frame, tag.clone()), (2 * frame, tag)]
    );
    // The tags of the chain are counted in carriers, two soft bits each.
    let halved = |w: &(Vec<f32>, Vec<Tag>)| -> (Vec<f32>, Vec<Tag>) {
        let tags = w.1.iter().map(|(i, d)| (i / 2, d.clone())).collect();
        (w.0.clone(), tags)
    };
    let one = ofdm_flow(dab_params::with(
        dab_params::ofdm_demod(),
        json!({ "frame_start": FIRST }),
    ));
    let chain = chain_flow();
    for spec in [&one, &chain] {
        let report = validate(spec);
        assert!(report.is_ok(), "{}", report.to_json());
    }
    for (spec, want) in [(&one, want.clone()), (&chain, halved(&want))] {
        let got = run(&mut build(spec), &x, &mut std::iter::repeat(4096));
        assert!(got == want, "whole");
    }
    let short = &x[..12_000];
    let few = reference(&cfg, short);
    for k in 0..20usize {
        let max = [1500, 2, 3000, 4096, 777][k % 5] + k;
        // Very small chunks over a shorter input.
        let (x, want) = if max < 100 {
            (short, &few)
        } else {
            (&x[..], &want)
        };
        let plan = ChunkPlan::new(SEED + k as u64, max.min(4096));
        let got = run(&mut build(&one), x, &mut plan.sizes());
        assert!(got == *want, "composite {plan:?}");
        if k < 5 {
            let got = run(&mut build(&chain), x, &mut plan.sizes());
            assert!(got == halved(want), "chain {plan:?}");
        }
    }
}

#[test]
fn ofdm_demod_reports_its_rate_and_keeps_its_buffers_small() {
    let report = validate(&ofdm_flow(dab_params::ofdm_demod()));
    let node = &report.nodes[0];
    // 75 symbols of 3072 soft bits in 96 ms.
    assert_eq!(node.rate_out, Rate::hz(2_400_000).unwrap());
    // A packet per symbol at most, not one per sample.
    assert!(report.memory_bytes < 1 << 20, "{}", report.memory_bytes);
}

/// A 64 sample lag against the end of the symbol, summed over a guard interval.
#[test]
fn the_correlation_of_the_guard_interval_equals_its_blocks() {
    let spec = json!({
        "sdrk": 1, "name": "guard",
        "settings": { "max_chunk": 1000 },
        "inputs": { "iq": { "type": "c32", "rate_hz": 1_000_000 } },
        "nodes": {
            "diff": { "kind": "differential_demod", "params": { "lag": 64 } },
            "sum": { "kind": "moving_sum",
                "params": { "length": 16, "output": "mean", "decimation": 3 } }
        },
        "edges": [
            { "from": "iq", "to": "diff" },
            { "from": "diff", "to": "sum" },
            { "from": "sum", "to": "out" }
        ],
        "outputs": { "out": { "type": "stream" } }
    });
    let report = validate(&spec);
    assert!(report.is_ok(), "{}", report.to_json());
    let sum = report.nodes.iter().find(|n| n.name == "sum").unwrap();
    assert_eq!(sum.rate_out, Rate::new(1_000_000, 3).unwrap());
    let x = noise(10_000, SEED + 1);
    let st = &mut VecStorage;
    let differential = DifferentialDemodConfig {
        lag: 64,
        ..DifferentialDemodConfig::default()
    };
    let window = MovingSumConfig {
        length: 16,
        output: MovingSumOutput::Mean,
        decimation: 3,
    };
    let mut y = vec![C32::default(); x.len()];
    DifferentialDemodBlock::new(&differential, st)
        .unwrap()
        .process(&x, &mut y)
        .unwrap();
    let mut want = vec![C32::default(); x.len() / 3];
    let p = MovingSumBlock::<C32, _>::new(&window, st)
        .unwrap()
        .process(&y, &mut want)
        .unwrap();
    assert_eq!(p.produced, want.len());
    for k in 0..20u64 {
        let mut p = build(&spec);
        let mut sizes = ChunkPlan::new(SEED + k, 1 + 49 * k as usize).sizes();
        let (mut got, mut at) = (Vec::new(), 0);
        let mut buf = vec![C32::default(); 1000];
        while at < x.len() {
            let n = sizes.next().unwrap().min(x.len() - at);
            p.push("iq", InputData::C32(&x[at..at + n])).unwrap();
            at += n;
            let n = p.read_stream("out", &mut buf).unwrap();
            got.extend_from_slice(&buf[..n]);
        }
        assert!(got == want, "{k}");
    }
}

/// One node of `kind` between a `ty` input and a stream output.
fn one_node(kind: &str, ty: &str, params: Value) -> Value {
    json!({
        "sdrk": 1, "name": "t",
        "inputs": { "in": { "type": ty, "rate_hz": 2_048_000 } },
        "nodes": { "n": { "kind": kind, "params": params } },
        "edges": [ { "from": "in", "to": "n" }, { "from": "n", "to": "out" } ],
        "outputs": { "out": { "type": "stream" } }
    })
}

#[test]
fn parameters_are_checked_with_their_paths() {
    use DiagCode::{InvalidValue, MissingParam, OutOfRange, UnknownParam, WrongType};
    for (kind, params) in [
        ("moving_sum", json!({ "length": 504 })),
        ("differential_demod", json!({})),
        ("ofdm_demod", dab_params::ofdm_demod()),
        (
            "ofdm_demod",
            json!({ "fft_size": 64, "guard_len": 16, "window_offset": -8, "fft_scale": "unitary",
                "frame": [{ "len": 100, "keep": false }, { "len": 80, "keep": true }],
                "equalize": "none", "active": [[-26, 26]], "skip_dc": true, "constellation": "8psk",
                "permutation": { "table": (0..52u32).rev().collect::<Vec<_>>() },
                "soft_scale": 2.0, "invert": true }),
        ),
    ] {
        let report = validate(&one_node(kind, "c32", params));
        assert!(report.is_ok(), "{}", report.to_json());
    }
    let report = validate(&one_node("moving_sum", "f32", json!({ "length": 504 })));
    assert!(report.is_ok(), "{}", report.to_json());
    let reference = json!([{ "len": 64, "keep": true }]);
    let cases = [
        ("moving_sum", json!({}), MissingParam, "length"),
        ("moving_sum", json!({ "length": 0 }), OutOfRange, "length"),
        (
            "moving_sum",
            json!({ "length": 4, "output": "max" }),
            InvalidValue,
            "output",
        ),
        (
            "moving_sum",
            json!({ "length": 4, "decimation": 65_537 }),
            OutOfRange,
            "decimation",
        ),
        ("differential_demod", json!({ "lag": 0 }), OutOfRange, "lag"),
        // The frame-start bit belongs to lanes.
        (
            "differential_demod",
            json!({ "reset_on_frame": true }),
            InvalidValue,
            "reset_on_frame",
        ),
        ("ofdm_demod", json!({}), MissingParam, "fft_size"),
        (
            "ofdm_demod",
            json!({ "fft_size": 64, "guard_len": 65 }),
            OutOfRange,
            "guard_len",
        ),
        // Nothing but the reference symbol.
        (
            "ofdm_demod",
            json!({ "fft_size": 64, "frame": reference }),
            InvalidValue,
            "frame",
        ),
        (
            "ofdm_demod",
            json!({ "fft_size": 64, "active": [[-33, 5]] }),
            OutOfRange,
            "active",
        ),
        // The interleaving has 2048 carriers.
        (
            "ofdm_demod",
            dab_params::with(
                dab_params::ofdm_demod(),
                json!({ "fft_size": 4096, "frame": [] }),
            ),
            InvalidValue,
            "permutation",
        ),
        (
            "ofdm_demod",
            json!({ "fft_size": 64, "active": [[1, 3]], "permutation": { "table": [0, 1, 1] } }),
            InvalidValue,
            "permutation",
        ),
        (
            "ofdm_demod",
            dab_params::with(dab_params::ofdm_demod(), json!({ "planar_block": 1000 })),
            InvalidValue,
            "planar_block",
        ),
        (
            "ofdm_demod",
            json!({ "fft_size": 64, "constellation": "fsk4" }),
            InvalidValue,
            "constellation",
        ),
        // QAM needs equalize none.
        (
            "ofdm_demod",
            json!({ "fft_size": 64, "constellation": "qam16" }),
            InvalidValue,
            "constellation",
        ),
        (
            "ofdm_demod",
            json!({ "fft_size": 64, "soft_scale": 0 }),
            OutOfRange,
            "soft_scale",
        ),
        (
            "ofdm_demod",
            json!({ "fft_size": 64, "frame": 3 }),
            WrongType,
            "frame",
        ),
        // The composite fixes them.
        (
            "ofdm_demod",
            json!({ "fft_size": 64, "shift": true }),
            UnknownParam,
            "shift",
        ),
    ];
    for (kind, params, code, name) in cases {
        assert_eq!(
            error_of(&one_node(kind, "c32", params.clone())),
            (code, format!("nodes.n.params.{name}")),
            "{kind} {params}"
        );
    }
}

#[test]
fn other_inputs_are_a_type_mismatch() {
    for (kind, ty, params) in [
        ("differential_demod", "f32", json!({})),
        ("ofdm_demod", "f32", dab_params::ofdm_demod()),
        ("moving_sum", "cq15", json!({ "length": 4 })),
    ] {
        let (code, path) = error_of(&one_node(kind, ty, params));
        assert_eq!(code, DiagCode::TypeMismatch, "{kind} {path}");
    }
    // Lanes into a stream block.
    for (kind, params) in [
        ("moving_sum", json!({ "length": 4 })),
        ("ofdm_demod", json!({ "fft_size": 64 })),
    ] {
        let mut spec = one_node(kind, "c32", params);
        spec["nodes"]["cut"] = json!({ "kind": "to_lanes", "params": { "fft_size": 64 } });
        spec["edges"] = json!([
            { "from": "in", "to": "cut" }, { "from": "cut", "to": "n" }, { "from": "n", "to": "out" }
        ]);
        let report = validate(&spec);
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.code == DiagCode::TypeMismatch),
            "{}",
            report.to_json()
        );
    }
}

/// `differential_demod` takes lanes of any width and gives the same width.
#[test]
fn differential_demod_keeps_the_width_of_its_lanes() {
    let mut spec = one_node("channel_select", "c32", json!({ "channel": 0 }));
    spec["nodes"]["cut"] = json!({ "kind": "to_lanes", "params": { "fft_size": 64 } });
    spec["nodes"]["few"] = json!({ "kind": "subcarrier_demap",
        "params": { "active": [[-26, 26]], "output": "lanes" } });
    spec["nodes"]["diff"] = json!({ "kind": "differential_demod", "params": { "lag": 2 } });
    spec["edges"] = json!([
        { "from": "in", "to": "cut" }, { "from": "cut", "to": "few" },
        { "from": "few", "to": "diff" }, { "from": "diff", "to": "n" }, { "from": "n", "to": "out" }
    ]);
    let report = validate(&spec);
    assert!(report.is_ok(), "{}", report.to_json());
    let diff = report.nodes.iter().find(|n| n.name == "diff").unwrap();
    assert_eq!(diff.lanes, Some(52));
}

#[test]
fn runtime_parameters_reach_the_building_blocks() {
    let mut p = build(&ofdm_flow(dab_params::ofdm_demod()));
    let mut cfg = dab::ofdm_demod();
    cfg.to_lanes.frame_start = FIRST as u64;
    cfg.to_lanes.window_offset = -252;
    cfg.symbol_demap.scale = 0.5;
    p.set_param("ofdm", "frame_start", json!(FIRST)).unwrap();
    p.set_param("ofdm", "window_offset", json!(-252)).unwrap();
    p.set_param("ofdm", "soft_scale", json!(0.5)).unwrap();
    let x = noise(20_000, SEED + 2);
    let got = run(&mut p, &x, &mut std::iter::repeat(4096));
    assert!(got == reference(&cfg, &x));
    assert!(p.set_param("ofdm", "frame_start", json!(5)).is_err());
    assert!(p.set_param("ofdm", "equalize", json!("none")).is_err());
}

fn push_at(p: &mut Pipeline, x: &[C32], start: u64) {
    let meta = BlockMeta {
        start: SampleIndex(start),
        ..BlockMeta::default()
    };
    p.push_with_meta("iq", InputData::C32(x), &meta).unwrap();
}

/// The steps before a written `frame_start` are not counted among the missing ones.
#[test]
fn a_gap_after_frame_start_keeps_the_output_index() {
    let mut chain = chain_flow();
    chain["nodes"]["cut"]["params"] = json!({ "fft_size": 64 });
    chain["nodes"]["diff"]["params"] = json!({});
    chain["nodes"]["carriers"]["params"] = json!({});
    chain["nodes"]["bits"]["params"] = json!({});
    let one = ofdm_flow(json!({ "fft_size": 64 }));
    for (spec, node) in [(chain, "cut"), (one, "ofdm")] {
        let mut p = build(&spec);
        let x = noise(640, SEED + 4);
        let mut packets = [Packet::default(); 32];
        let mut tags = |p: &mut Pipeline| {
            let n = p.read_packets("frames", &mut packets).unwrap();
            packets[..n].iter().map(|p| p.index).collect::<Vec<u64>>()
        };
        let steps = |from: u64| (from..from + 10).map(|i| i * 63).collect::<Vec<_>>();
        push_at(&mut p, &x, 0);
        assert_eq!(tags(&mut p), steps(0), "{node}");
        p.set_param(node, "frame_start", json!(640)).unwrap();
        push_at(&mut p, &x, 640);
        assert_eq!(tags(&mut p), steps(10), "{node}");
        while p.poll_event().is_some() {}
        // 64 samples are missing, one symbol.
        push_at(&mut p, &x, 1344);
        assert_eq!(tags(&mut p), steps(21), "{node}");
        let mut gaps = 0;
        while let Some(e) = p.poll_event() {
            if let EventKind::Gap { missing } = e.kind {
                assert_eq!((missing, e.index), (64, 21 * 63), "{node}");
                gaps += 1;
            }
        }
        assert_eq!(gaps, 2, "{node}");
    }
}

/// Behind a gap the frame pattern starts again, and the reference symbols among the missing ones
/// have no soft bits.
#[test]
fn a_gap_leaves_the_reference_symbols_out() {
    let frame = json!([
        { "len": 40, "keep": false }, { "len": 64, "keep": true },
        { "len": 64, "keep": true }, { "len": 64, "keep": true }
    ]);
    let mut p = build(&ofdm_flow(json!({ "fft_size": 64, "frame": frame })));
    let x = noise(232 * 3, SEED + 5);
    let mut packets = [Packet::default(); 8];
    push_at(&mut p, &x, 0);
    assert_eq!(p.read_packets("frames", &mut packets).unwrap(), 3);
    // Two frames are missing: four symbols with bits.
    push_at(&mut p, &x, 232 * 5);
    assert_eq!(p.read_packets("frames", &mut packets).unwrap(), 3);
    assert_eq!(packets[0].index, 5 * 2 * 63);
    assert_eq!(packets[2].index, 7 * 2 * 63);
}

#[test]
fn the_kinds_name_their_kernels_and_ports() {
    let registry = Registry::standard();
    let kernels = |kind: &str, v: Value| {
        registry
            .factory(kind)
            .unwrap()
            .kernels_for(v.as_object().unwrap())
    };
    assert_eq!(kernels("moving_sum", json!({})), ["moving_sum"]);
    assert_eq!(
        kernels("differential_demod", json!({})),
        ["differential_detect"]
    );
    assert_eq!(
        kernels("ofdm_demod", dab_params::ofdm_demod()),
        ["fft", "differential_detect"]
    );
    assert_eq!(
        kernels(
            "ofdm_demod",
            json!({ "equalize": "none", "constellation": "qam16" })
        ),
        ["fft", "qam_soft_bits"]
    );
    let d = registry.factory("ofdm_demod").unwrap().description();
    assert_eq!((d.outputs[0].name, d.outputs[1].name), ("out", "tags"));
    assert_eq!(d.outputs[1].types, [PortType::Packets]);
}

/// Pushes `x` in blocks of 4096, each with the exact time of its first sample, and returns every
/// anchor that an output reports with the first index and the number of the soft bits read behind
/// it.
fn anchored(p: &mut Pipeline, x: &[C32], start: u64) -> Vec<(TimeAnchor, u64)> {
    let mut buf = vec![0.0f32; 50_000];
    let id = p.output_id("soft").unwrap();
    let mut anchors = Vec::new();
    let mut read = 0;
    for (i, block) in x.chunks(4096).enumerate() {
        let index = start + 4096 * i as u64;
        let meta = BlockMeta {
            start: SampleIndex(index),
            anchor: Some(TimeAnchor {
                index: SampleIndex(index),
                unix_ns: time_of_input(index as f64) as i64,
                source: TimeSource::Host,
            }),
            ..BlockMeta::default()
        };
        p.push_with_meta("iq", InputData::C32(block), &meta)
            .unwrap();
        let n = p.read_stream("soft", &mut buf).unwrap();
        read += n as u64;
        while p
            .read_packets("frames", &mut [Packet::default(); 8])
            .unwrap()
            > 0
        {}
        while let Some(e) = p.poll_event() {
            if let EventKind::Anchor(a) = e.kind
                && e.output == id
            {
                anchors.push((a, read));
            }
        }
    }
    anchors
}

/// The time of the input samples at 2.048 MS/s, in nanoseconds: 1e9 / 2.048e6 = 15625 / 32.
fn time_of_input(sample: f64) -> f64 {
    1e9 + sample * 15_625.0 / 32.0
}

/// The input sample at which soft bit `i` of DAB mode I starts, for a frame at `first`.
fn sample_of(first: u64, i: u64) -> f64 {
    let (symbol, bit) = (i / 3072, i % 3072);
    let (frame, k) = (symbol / 75, symbol % 75);
    let start = first + frame * FRAME as u64 + 2656 + (k + 1) * 2552;
    start as f64 + bit as f64 * 2552.0 / 3072.0
}

/// The anchors behind the OFDM kinds are the times of the symbols, with the null symbol and the
/// reference symbols left out, for the composite and for the building blocks, over many frames.
#[test]
fn anchors_behind_ofdm_demod_are_the_times_of_the_symbols() {
    let x = noise(6 * FRAME, SEED + 6);
    for written in [false, true] {
        for first in [0, FIRST as u64] {
            let start = if written { 0 } else { first };
            let params = |p: Value| dab_params::with(p, json!({ "frame_start": start }));
            let mut chain = chain_flow();
            chain["nodes"]["cut"]["params"] = params(dab_params::to_lanes());
            let one = ofdm_flow(params(dab_params::ofdm_demod()));
            for (spec, node) in [(one, "ofdm"), (chain, "cut")] {
                let mut p = build(&spec);
                if written {
                    p.set_param(node, "frame_start", json!(first)).unwrap();
                }
                let anchors = anchored(&mut p, &x, 0);
                assert!(anchors.len() > 200, "{}", anchors.len());
                let what = format!("{node} {first} written {written}");
                for (a, _) in &anchors {
                    let want = time_of_input(sample_of(first, a.index.0));
                    // Every node rounds to a nanosecond. An anchor on a reference step moves on by
                    // one step in the chain, whose rate has the null symbol spread over the frame.
                    let moved = node == "cut" && a.index.0 % (75 * 3072) == 0;
                    let spread = if moved { 2656.0 / 76.0 } else { 0.0 };
                    let error = a.unix_ns as f64 - want;
                    let limit = 5.0 + spread * 15_625.0 / 32.0;
                    assert!(error.abs() <= limit, "{what} {}: {error} ns", a.index.0);
                }
                // Between the anchors at the nominal rate: off by the symbols without bits and
                // the difference of the rates at most, in the last frame as in the first.
                let (_, end) = anchors.last().unwrap();
                let last = p.time_of("soft", end - 1).unwrap().unwrap();
                let error = last as f64 - time_of_input(sample_of(first, end - 1));
                let limit = (2656.0 + 2552.0) * 15_625.0 / 32.0;
                assert!(error.abs() < limit, "{what}: {error} ns");
            }
        }
    }
}

/// `frame_start` written in the middle of a frame: the composite is exact at once; in the chain
/// `differential_demod` learns of the new frame with its reference step, so an anchor before that
/// is off by one symbol at most.
#[test]
fn anchors_behind_a_frame_start_in_the_middle_of_a_frame() {
    const WRITTEN: usize = 20 * 4096;
    // 31 whole symbols lie before the write, the first of them the reference.
    const BEFORE: u64 = 30 * 3072;
    let x = noise(WRITTEN + 3 * FRAME, SEED + 9);
    let first = (WRITTEN + 100) as u64;
    let mut chain = chain_flow();
    chain["nodes"]["cut"]["params"] = dab_params::to_lanes();
    let one = ofdm_flow(dab_params::ofdm_demod());
    for (spec, node) in [(one, "ofdm"), (chain, "cut")] {
        let mut p = build(&spec);
        anchored(&mut p, &x[..WRITTEN], 0);
        p.set_param(node, "frame_start", json!(first)).unwrap();
        let anchors = anchored(&mut p, &x[WRITTEN..], WRITTEN as u64);
        assert!(anchors.len() > 100, "{node}: {}", anchors.len());
        for (a, _) in &anchors {
            let bit = a.index.0 - BEFORE;
            let samples = match (node, bit) {
                ("cut", 0) => 2552.0,
                // An anchor on a later reference step, as without a write.
                ("cut", b) if b % (75 * 3072) == 0 => 2656.0 / 76.0,
                _ => 0.0,
            };
            let error = a.unix_ns as f64 - time_of_input(sample_of(first, bit));
            let limit = 5.0 + samples * 15_625.0 / 32.0;
            assert!(error.abs() <= limit, "{node} {bit}: {error} ns");
        }
    }
}

/// The rate behind the reference steps is exact: 75 of 76 symbols of a frame.
#[test]
fn the_rate_leaves_the_reference_steps_out() {
    let mut spec = chain_flow();
    let rates = |spec: &Value| {
        let report = validate(spec);
        assert!(report.is_ok(), "{}", report.to_json());
        ["cut", "fft", "diff", "carriers", "bits"].map(|name| {
            let node = report.nodes.iter().find(|n| n.name == name).unwrap();
            node.rate_out.num() as f64 / node.rate_out.den() as f64
        })
    };
    let frames = 2_048_000.0 / FRAME as f64;
    let (all, data) = (76.0 * frames, 75.0 * frames);
    let near = |got: [f64; 5], want: [f64; 5]| {
        for (g, w) in got.into_iter().zip(want) {
            assert!((g / w - 1.0).abs() < 1e-12, "{got:?} {want:?}");
        }
    };
    near(rates(&spec), [all, all, data, data * 1536.0, 2_400_000.0]);
    // Lanes behind subcarrier_demap have the frame too.
    let order = json!([
        { "from": "iq", "to": "cut" }, { "from": "cut", "to": "fft" },
        { "from": "fft", "to": "few" }, { "from": "few", "to": "diff" },
        { "from": "diff", "to": "carriers" }, { "from": "carriers", "to": "bits" },
        { "from": "carriers", "to": "frames", "from_port": "tags" },
        { "from": "bits", "to": "soft" }
    ]);
    spec["nodes"]["few"] = json!({ "kind": "subcarrier_demap",
        "params": { "active": [[-768, 768]], "output": "lanes" } });
    spec["nodes"]["carriers"]["params"] = json!({});
    spec["edges"] = order;
    spec["nodes"]["bits"]["params"] = json!({});
    let got = rates(&spec);
    near(got, [all, all, data, data * 1535.0, data * 1535.0]);

    // A frame of a reference alone has nothing left.
    let mut spec = chain_flow();
    spec["nodes"]["cut"]["params"] =
        json!({ "fft_size": 2048, "frame": [{ "len": 2048, "keep": true }] });
    let (code, path) = error_of(&spec);
    assert_eq!(code, DiagCode::InvalidValue);
    assert_eq!(path, "nodes.diff.params.reset_on_frame");
}

/// Behind a gap the building blocks count as the composite does: the reference symbols among the
/// missing ones have no output.
#[test]
fn a_gap_moves_the_building_blocks_as_the_composite() {
    let frame = json!([
        { "len": 40, "keep": false }, { "len": 64, "keep": true },
        { "len": 64, "keep": true }, { "len": 64, "keep": true }
    ]);
    let params = json!({ "fft_size": 64, "frame": frame });
    let mut chain = chain_flow();
    chain["nodes"]["cut"]["params"] = params.clone();
    chain["nodes"]["carriers"]["params"] = json!({});
    chain["nodes"]["bits"]["params"] = json!({});
    let x = noise(232 * 3, SEED + 7);
    for spec in [ofdm_flow(params), chain] {
        let mut p = build(&spec);
        let mut packets = [Packet::default(); 8];
        for (start, first) in [(0, 0), (232 * 5, 10)] {
            push_at(&mut p, &x, start);
            let n = p.read_packets("frames", &mut packets).unwrap();
            let got: Vec<u64> = packets[..n].iter().map(|p| p.index).collect();
            let want = [first, first + 2, first + 4].map(|i| i * 63);
            assert_eq!(got, want, "{spec}");
        }
    }
}

/// The anchor behind `moving_sum` is the time of the center of the window of the output, also with
/// a decimation, whose output `m` ends with input `m d + d - 1`.
#[test]
fn anchors_behind_moving_sum_are_the_centers_of_the_windows() {
    for decimation in [1u64, 3, 504] {
        let spec = json!({
            "sdrk": 1, "name": "sum",
            "inputs": { "iq": { "type": "c32", "rate_hz": 2_048_000 } },
            "nodes": { "n": { "kind": "moving_sum",
                "params": { "length": 504, "decimation": decimation } } },
            "edges": [ { "from": "iq", "to": "n" }, { "from": "n", "to": "soft" } ],
            "outputs": { "soft": { "type": "stream" } }
        });
        let mut p = build(&spec);
        let mut anchors = 0;
        for start in [0u64, 1000, 2000, 3000] {
            let anchor = TimeAnchor {
                index: SampleIndex(start),
                unix_ns: time_of_input(start as f64) as i64,
                source: TimeSource::Host,
            };
            let meta = BlockMeta {
                start: SampleIndex(start),
                anchor: Some(anchor),
                ..BlockMeta::default()
            };
            p.push_with_meta("iq", InputData::C32(&noise(1000, SEED)), &meta)
                .unwrap();
            while let Some(e) = p.poll_event() {
                if let EventKind::Anchor(a) = e.kind {
                    let end = a.index.0 * decimation + decimation - 1;
                    let want = time_of_input(end as f64 - 251.5);
                    // The input time is cut to a nanosecond, the output time rounded.
                    assert!((a.unix_ns as f64 - want).abs() <= 1.5, "{decimation} {a:?}");
                    anchors += 1;
                }
            }
        }
        assert_eq!(anchors, 4);
    }
}
