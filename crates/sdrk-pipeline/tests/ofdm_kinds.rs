//! The kinds `to_lanes`, `fft` and `subcarrier_demap`, the output port `tags` with
//! `from_port`, the structured parameters, and `bit_order`, `planar_block` and
//! `invert` of `symbol_demap` and `invert` of `symbol_map`.
//!
//! A flow equals the blocks run outside the pipeline, whole and with 20 chunk plans (seed 938),
//! also with full output queues; wrong widths are `type_mismatch`; every rejected parameter with
//! its code and path; `frame_start` and `window_offset` at run time; the new defaults leave
//! `symbol_demap` and `symbol_map` as they were (seed 939).
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::needless_pass_by_value,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::large_stack_frames,
    clippy::large_stack_arrays,
    clippy::manual_assert_eq,
    clippy::assert_is_empty
)]

#[path = "../../sdrk-blocks/tests/common/dab.rs"]
mod dab;
#[path = "common/dab.rs"]
mod dab_params;

use sdrk_blocks::{
    Block, FftBlock, FftConfig, LanesMut, LanesRef, Packet, PortType, SubcarrierDemapBlock,
    SymbolDemapBlock, ToLanesBlock, ToLanesConfig,
};
use sdrk_io::{BlockMeta, SampleIndex};
use sdrk_kernels::{C32, Rate};
use sdrk_pipeline::{
    BuildOptions, DiagCode, EventKind, InputData, Pipeline, PipelineSpec, Registry, Report,
    VecStorage,
};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

const SEED: u64 = 938;
const START: u32 = 0x8000_0000;
/// The start of the first frame, in the middle of nothing in particular.
const FIRST: usize = 777;

fn validate(spec: &Value) -> Report {
    Registry::standard().validate_json(&spec.to_string(), &BuildOptions::default())
}

fn build(spec: &Value) -> Pipeline {
    let r = Registry::standard().build_json(&spec.to_string(), &BuildOptions::default());
    match r {
        Ok(p) => p,
        Err(e) => panic!("{e}"),
    }
}

fn noise(n: usize, seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 3);
    (0..n)
        .map(|_| C32::new(rng.normal() as f32 * 0.5, rng.normal() as f32 * 0.5))
        .collect()
}

/// The DAB receive chain without the differential detection: soft bits and tag packets.
fn dab_flow() -> Value {
    json!({
        "sdrk": 1, "name": "dab",
        "settings": { "max_chunk": 4096 },
        "inputs": { "iq": { "type": "c32", "rate_hz": 2_048_000 } },
        "nodes": {
            "cut": { "kind": "to_lanes",
                "params": dab_params::with(dab_params::to_lanes(), json!({ "frame_start": FIRST })) },
            "fft": { "kind": "fft" },
            "carriers": { "kind": "subcarrier_demap", "params": dab_params::subcarrier_demap() },
            "bits": { "kind": "symbol_demap", "params": dab_params::symbol_demap() }
        },
        "edges": [
            { "from": "iq", "to": "cut" },
            { "from": "cut", "to": "fft" },
            { "from": "fft", "to": "carriers" },
            { "from": "carriers", "to": "bits", "from_port": "out" },
            { "from": "carriers", "to": "frames", "from_port": "tags" },
            { "from": "bits", "to": "soft" }
        ],
        "outputs": {
            "soft": { "type": "stream", "capacity": 40_000 },
            "frames": { "type": "packets" }
        }
    })
}

type Tag = (u64, Vec<u8>);

/// The blocks of [`dab_flow`] outside the pipeline.
fn reference(x: &[C32]) -> (Vec<f32>, Vec<Tag>) {
    let st = &mut VecStorage;
    let cut = ToLanesConfig {
        frame_start: FIRST as u64,
        ..dab::to_lanes()
    };
    let mut cut = ToLanesBlock::new(&cut, st).unwrap();
    let steps = x.len() / 2048;
    let mut a = vec![C32::default(); steps * 2048];
    let mut a_tags = vec![0; steps];
    let n = cut
        .process(x, LanesMut::new(&mut a, &mut a_tags, 2048).unwrap())
        .unwrap()
        .produced;
    let mut b = vec![C32::default(); n * 2048];
    let mut b_tags = vec![0; n];
    FftBlock::new(&FftConfig::default(), 2048, st)
        .unwrap()
        .process(
            LanesRef::new(&a[..n * 2048], &a_tags[..n], 2048).unwrap(),
            LanesMut::new(&mut b, &mut b_tags, 2048).unwrap(),
        )
        .unwrap();
    let mut gather = SubcarrierDemapBlock::new(&dab::subcarrier_demap(), 2048, st).unwrap();
    let mut c = vec![C32::default(); n * 1536];
    let mut packets = vec![Packet::default(); n];
    gather
        .process(
            LanesRef::new(&b, &b_tags, 2048).unwrap(),
            (&mut c, &mut packets),
        )
        .unwrap();
    packets.truncate(gather.produced_packets());
    let mut bits = vec![0.0; 2 * c.len()];
    SymbolDemapBlock::<C32, _>::new(&dab::symbol_demap(), Rate::hz(1).unwrap(), st)
        .unwrap()
        .process(&c, &mut bits)
        .unwrap();
    let tags = packets
        .iter()
        .map(|p| (p.index, p.data().to_vec()))
        .collect();
    (bits, tags)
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
fn a_flow_equals_the_blocks_in_every_chunk() {
    let spec = dab_flow();
    let report = validate(&spec);
    assert!(report.is_ok(), "{}", report.to_json());
    // Two frames and a bit.
    let x = noise(FIRST + 2 * 196_608 + 9000, SEED);
    let want = reference(&x);
    assert_eq!(want.0.len(), (2 * 76 + 2) * 3072);
    let start = START.to_le_bytes().to_vec();
    let step = 76 * 1536;
    assert_eq!(
        want.1,
        [(0, start.clone()), (step, start.clone()), (2 * step, start)]
    );
    let got = run(&mut build(&spec), &x, &mut std::iter::repeat(4096));
    assert!(got == want, "whole");
    for k in 0..20usize {
        let max = [1500, 2, 3000, 4096, 777][k % 5] + k;
        // Very small chunks over a shorter input.
        let x = if max < 100 { &x[..9000] } else { &x[..] };
        let want = if max < 100 {
            reference(x)
        } else {
            want.clone()
        };
        let plan = ChunkPlan::new(SEED + k as u64, max.min(4096));
        let got = run(&mut build(&spec), x, &mut plan.sizes());
        assert!(got == want, "{plan:?}");
    }
}

#[test]
fn full_queues_hold_the_nodes_back() {
    // The queues take one step and one packet: whoever reads slowly loses nothing.
    let mut spec = dab_flow();
    spec["nodes"]["cut"]["params"] = json!({ "fft_size": 64 });
    spec["nodes"]["carriers"] = json!({ "kind": "subcarrier_demap" });
    spec["nodes"]["bits"] = json!({ "kind": "symbol_demap" });
    spec["outputs"]["soft"] = json!({ "type": "stream", "capacity": 70 });
    spec["outputs"]["frames"] = json!({ "type": "packets", "queue": 2 });
    spec["settings"] = json!({ "max_chunk": 64 });
    let x = noise(64 * 200, SEED + 1);
    let mut p = build(&spec);
    let (mut bits, mut tags) = (Vec::new(), Vec::new());
    let mut rng = Pcg32::new(SEED, 9);
    let mut at = 0;
    let mut one = [Packet::default(); 1];
    let mut refused = 0;
    let mut buf = [0.0f32; 40];
    while at < x.len() || bits.len() < 200 * 63 {
        if at < x.len() {
            let n = (1 + rng.next_u32() as usize % 64).min(x.len() - at);
            match p.push("iq", InputData::C32(&x[at..at + n])) {
                Ok(()) => at += n,
                Err(_) => refused += 1,
            }
        } else {
            p.push("iq", InputData::C32(&[])).unwrap();
        }
        let k = p.read_stream("soft", &mut buf).unwrap();
        bits.extend_from_slice(&buf[..k]);
        if p.read_packets("frames", &mut one).unwrap() == 1 {
            tags.push(one[0].index);
        }
    }
    while p.read_packets("frames", &mut one).unwrap() == 1 {
        tags.push(one[0].index);
    }
    assert!(refused > 0);
    // Without a frame every step has a packet.
    assert_eq!(tags, (0..200).map(|i| i * 63).collect::<Vec<u64>>());
    assert_eq!(bits.len(), 200 * 63);
}

#[test]
fn an_output_port_may_stay_unread() {
    let x = noise(FIRST + 20_000, SEED + 2);
    let want = reference(&x);
    // Only the stream.
    let mut spec = dab_flow();
    spec["edges"].as_array_mut().unwrap().remove(4);
    spec["outputs"].as_object_mut().unwrap().remove("frames");
    let mut p = build(&spec);
    let mut buf = vec![0.0f32; 50_000];
    let mut bits = Vec::new();
    for c in x.chunks(4096) {
        p.push("iq", InputData::C32(c)).unwrap();
        let k = p.read_stream("soft", &mut buf).unwrap();
        bits.extend_from_slice(&buf[..k]);
    }
    assert!(bits == want.0);
    // Only the tags.
    let mut spec = dab_flow();
    spec["edges"] = json!([
        { "from": "iq", "to": "cut" },
        { "from": "cut", "to": "fft" },
        { "from": "fft", "to": "carriers" },
        { "from": "carriers", "to": "frames", "from_port": "tags" }
    ]);
    spec["nodes"].as_object_mut().unwrap().remove("bits");
    spec["outputs"].as_object_mut().unwrap().remove("soft");
    let mut p = build(&spec);
    for c in x.chunks(4096) {
        p.push("iq", InputData::C32(c)).unwrap();
    }
    let mut packets = [Packet::default(); 4];
    assert_eq!(p.read_packets("frames", &mut packets).unwrap(), 1);
    assert_eq!(packets[0].data(), START.to_le_bytes());
}

#[test]
fn the_tags_stay_in_the_index_of_the_samples_behind_a_gap() {
    let mut spec = dab_flow();
    spec["nodes"]["cut"]["params"] = json!({ "fft_size": 64 });
    spec["nodes"]["carriers"] = json!({ "kind": "subcarrier_demap" });
    spec["nodes"]["bits"] = json!({ "kind": "symbol_demap" });
    let mut p = build(&spec);
    let x = noise(640, SEED + 4);
    let mut packets = [Packet::default(); 32];
    let mut push = |start: u64| {
        let meta = BlockMeta {
            start: SampleIndex(start),
            ..BlockMeta::default()
        };
        p.push_with_meta("iq", InputData::C32(&x), &meta).unwrap();
        let events: Vec<_> = std::iter::from_fn(|| p.poll_event()).collect();
        let events: Vec<(String, u64)> = events
            .iter()
            .filter(|e| matches!(e.kind, EventKind::Gap { .. }))
            .map(|e| (p.output_name(e.output).to_string(), e.index))
            .collect();
        let n = p.read_packets("frames", &mut packets).unwrap();
        let first: Vec<u64> = packets[..n].iter().map(|p| p.index).collect();
        (events, first)
    };
    let steps = |from: u64| (from..from + 10).map(|i| i * 63).collect::<Vec<_>>();
    assert_eq!(push(0), (vec![], steps(0)));
    // Ten steps are missing.
    let gap = vec![("frames".to_string(), 1260), ("soft".to_string(), 1260)];
    assert_eq!(push(1280), (gap, steps(20)));
}

#[test]
fn the_output_port_survives_the_configuration() {
    let spec = PipelineSpec::from_json(&dab_flow().to_string()).unwrap();
    assert_eq!(spec.edges[4].from_port.as_deref(), Some("tags"));
    let again = PipelineSpec::from_json(&spec.to_json()).unwrap();
    assert_eq!(again, spec);
    let p = build(&dab_flow());
    assert_eq!(p.config().edges, spec.edges);
}

#[test]
fn frame_start_and_window_offset_change_at_run_time() {
    let mut spec = dab_flow();
    spec["nodes"]["cut"]["params"]["frame_start"] = json!(0);
    let mut p = build(&spec);
    let x = noise(20_000, SEED + 3);
    // Before the first sample.
    p.set_param("cut", "frame_start", json!(FIRST)).unwrap();
    let got = run(&mut p, &x, &mut std::iter::repeat(4096));
    assert!(got == reference(&x));
    // In the past.
    let e = p.set_param("cut", "frame_start", json!(100)).unwrap_err();
    assert!(e.to_string().contains("frame_start"), "{e}");
    assert!(p.set_param("cut", "window_offset", json!(-505)).is_err());
    p.set_param("cut", "window_offset", json!(-252)).unwrap();
    assert_eq!(p.config().nodes["cut"].params["window_offset"], json!(-252));
}

fn chain(cut: Value, fft: Value, demap: Value) -> Value {
    json!({
        "sdrk": 1, "name": "t",
        "inputs": { "iq": { "type": "c32", "rate_hz": 2_048_000 } },
        "nodes": {
            "cut": { "kind": "to_lanes", "params": cut },
            "fft": { "kind": "fft", "params": fft },
            "demap": { "kind": "subcarrier_demap", "params": demap }
        },
        "edges": [
            { "from": "iq", "to": "cut" },
            { "from": "cut", "to": "fft" },
            { "from": "fft", "to": "demap" },
            { "from": "demap", "to": "out" }
        ],
        "outputs": { "out": { "type": "stream" } }
    })
}

/// The code and path of the only error of `spec`.
fn error_of(spec: &Value) -> (DiagCode, String) {
    let report = validate(spec);
    assert_eq!(report.errors.len(), 1, "{}", report.to_json());
    (report.errors[0].code, report.errors[0].path.clone())
}

#[test]
fn parameters_are_checked_with_their_paths() {
    let cut = json!({ "fft_size": 64, "guard_len": 16 });
    let ok = chain(
        json!({ "fft_size": 64, "guard_len": 16,
            "frame": [{ "len": 100, "keep": false }, { "len": 80, "keep": true }] }),
        json!({ "shift": false, "scale": "unitary" }),
        json!({ "active": [[-26, 26]], "permutation": { "table":
            (0..52u32).rev().collect::<Vec<_>>() } }),
    );
    let report = validate(&ok);
    assert!(report.is_ok(), "{}", report.to_json());
    let node = |name: &str| report.nodes.iter().find(|n| n.name == name).unwrap();
    assert_eq!(node("cut").lanes, Some(64));
    assert_eq!(node("fft").lanes, Some(64));
    assert_eq!(node("demap").lanes, None);
    assert_eq!(node("cut").rate_out, Rate::new(2_048_000, 180).unwrap());
    assert_eq!(
        node("demap").rate_out,
        Rate::new(2_048_000 * 52, 180).unwrap()
    );

    let cuts = [
        (json!({}), DiagCode::MissingParam, "fft_size"),
        (
            json!({ "fft_size": 100 }),
            DiagCode::InvalidValue,
            "fft_size",
        ),
        (json!({ "fft_size": 8 }), DiagCode::OutOfRange, "fft_size"),
        (
            json!({ "fft_size": 64, "guard_len": 65 }),
            DiagCode::OutOfRange,
            "guard_len",
        ),
        (
            json!({ "fft_size": 64, "guard_len": 16, "window_offset": -17 }),
            DiagCode::OutOfRange,
            "window_offset",
        ),
        (
            json!({ "fft_size": 64, "guard": "none", "guard_len": 16 }),
            DiagCode::InvalidValue,
            "guard_len",
        ),
        (
            json!({ "fft_size": 64, "frame": [{ "len": 65, "keep": true }] }),
            DiagCode::InvalidValue,
            "frame",
        ),
        (
            json!({ "fft_size": 64, "frame": [{ "len": 65 }] }),
            DiagCode::InvalidValue,
            "frame",
        ),
        (
            json!({ "fft_size": 64, "frame": "dab" }),
            DiagCode::WrongType,
            "frame",
        ),
    ];
    for (params, code, name) in cuts {
        let mut spec = chain(params.clone(), json!({}), json!({}));
        // Only the node under test.
        spec["nodes"].as_object_mut().unwrap().remove("demap");
        spec["nodes"]["fft"] = json!({ "kind": "channel_select", "params": { "channel": 0 } });
        spec["edges"] = json!([
            { "from": "iq", "to": "cut" }, { "from": "cut", "to": "fft" },
            { "from": "fft", "to": "out" }
        ]);
        assert_eq!(
            error_of(&spec),
            (code, format!("nodes.cut.params.{name}")),
            "{params}"
        );
    }
    let demaps = [
        (
            json!({ "active": [[-33, 5]] }),
            DiagCode::OutOfRange,
            "active",
        ),
        (
            json!({ "active": [[1, 2], [2, 3]] }),
            DiagCode::InvalidValue,
            "active",
        ),
        (
            json!({ "active": [1, 2] }),
            DiagCode::InvalidValue,
            "active",
        ),
        (json!({ "active": 1 }), DiagCode::WrongType, "active"),
        (
            json!({ "permutation": "bit_reverse" }),
            DiagCode::InvalidValue,
            "permutation",
        ),
        (
            json!({ "permutation": "random" }),
            DiagCode::InvalidValue,
            "permutation",
        ),
        (
            json!({ "permutation": { "table": [0, 1] } }),
            DiagCode::InvalidValue,
            "permutation",
        ),
    ];
    for (params, code, name) in demaps {
        let spec = chain(cut.clone(), json!({}), params.clone());
        assert_eq!(
            error_of(&spec),
            (code, format!("nodes.demap.params.{name}")),
            "{params}"
        );
    }
}

#[test]
fn a_width_that_does_not_fit_is_a_type_mismatch() {
    // The interleaving has 2048 lanes.
    let spec = chain(
        json!({ "fft_size": 1024 }),
        json!({}),
        dab_params::subcarrier_demap(),
    );
    assert_eq!(
        error_of(&spec),
        (DiagCode::TypeMismatch, "nodes.demap".to_string())
    );
    // 52 lanes are no size of the transform.
    let mut spec = chain(
        json!({ "fft_size": 64 }),
        json!({}),
        json!({ "active": [[-26, 26]], "output": "lanes" }),
    );
    spec["nodes"]["again"] = json!({ "kind": "fft" });
    spec["nodes"]["sel"] = json!({ "kind": "channel_select", "params": { "channel": 0 } });
    spec["edges"][3] = json!({ "from": "demap", "to": "again" });
    spec["edges"].as_array_mut().unwrap().extend([
        json!({ "from": "again", "to": "sel" }),
        json!({ "from": "sel", "to": "out" }),
    ]);
    assert_eq!(
        error_of(&spec),
        (DiagCode::TypeMismatch, "nodes.again".to_string())
    );
    // Lanes of 52 carriers are lanes for whoever takes any width.
    spec["edges"][3] = json!({ "from": "demap", "to": "sel" });
    spec["edges"].as_array_mut().unwrap().remove(4);
    spec["nodes"].as_object_mut().unwrap().remove("again");
    let report = validate(&spec);
    assert!(report.is_ok(), "{}", report.to_json());
    let demap = report.nodes.iter().find(|n| n.name == "demap").unwrap();
    assert_eq!(demap.lanes, Some(52));
    // A stream into fft.
    let mut spec = chain(json!({ "fft_size": 64 }), json!({}), json!({}));
    spec["edges"][1] = json!({ "from": "iq", "to": "fft" });
    spec["edges"][0] = json!({ "from": "cut", "to": "demap" });
    let codes: Vec<DiagCode> = validate(&spec).errors.iter().map(|e| e.code).collect();
    assert!(!codes.is_empty(), "{codes:?}");
}

#[test]
fn an_output_port_that_does_not_exist_is_unknown() {
    let mut spec = dab_flow();
    spec["edges"][4]["from_port"] = json!("tag");
    assert!(validate(&spec).errors.iter().any(|e| {
        e.code == DiagCode::UnknownPort
            && e.path == "edges[4].from_port"
            && e.message.contains("out, tags")
    }));
    // An input has no ports.
    let mut spec = dab_flow();
    spec["edges"][0]["from_port"] = json!("out");
    assert!(
        validate(&spec)
            .errors
            .iter()
            .any(|e| e.code == DiagCode::UnknownPort && e.path == "edges[0].from_port")
    );
    // With `output` `lanes` nothing goes to `tags`.
    let mut spec = dab_flow();
    spec["nodes"]["carriers"]["params"]["output"] = json!("lanes");
    spec["nodes"]["bits"] = json!({ "kind": "channel_select", "params": { "channel": 0 } });
    let report = validate(&spec);
    assert!(
        report
            .errors
            .iter()
            .any(|e| e.code == DiagCode::UnknownPort && e.path == "edges[4].from_port"),
        "{}",
        report.to_json()
    );
    // Packets into a stream block, a stream into a packets output.
    let mut spec = dab_flow();
    spec["edges"][3]["from_port"] = json!("tags");
    assert!(
        validate(&spec)
            .errors
            .iter()
            .any(|e| e.code == DiagCode::TypeMismatch && e.path == "edges[3].to")
    );
}

#[test]
fn without_a_frame_every_symbol_is_kept() {
    let spec = chain(
        dab_params::with(dab_params::to_lanes(), json!({ "frame": [] })),
        json!({}),
        dab_params::with(
            dab_params::subcarrier_demap(),
            json!({ "permutation": "none" }),
        ),
    );
    let report = validate(&spec);
    assert!(report.is_ok(), "{}", report.to_json());
    let node = |name: &str| report.nodes.iter().find(|n| n.name == name).unwrap();
    // No frame: every symbol of 2552 samples.
    assert_eq!(node("cut").rate_out, Rate::new(2_048_000, 2552).unwrap());
    build(&spec);
}

fn demap_flow(kind: &str, input: &str, params: Value) -> Value {
    json!({
        "sdrk": 1, "name": "t",
        "inputs": { "in": { "type": input, "rate_hz": 1000 } },
        "nodes": { "n": { "kind": kind, "params": params } },
        "edges": [ { "from": "in", "to": "n" }, { "from": "n", "to": "out" } ],
        "outputs": { "out": { "type": "stream" } }
    })
}

#[test]
fn the_defaults_of_symbol_demap_change_nothing() {
    let x = noise(500, SEED + 1);
    let run = |params: Value| {
        let mut p = build(&demap_flow("symbol_demap", "c32", params));
        p.push("in", InputData::C32(&x)).unwrap();
        let mut out = vec![0.0f32; 8192];
        let n = p.read_stream("out", &mut out).unwrap();
        out.truncate(n);
        out
    };
    for (name, bits) in [("bpsk", 1), ("qpsk", 2), ("8psk", 3), ("qam64", 6)] {
        let old = run(json!({ "constellation": name }));
        assert_eq!(old.len(), 500 * bits);
        let new = run(json!({ "constellation": name,
            "bit_order": "interleaved", "planar_block": 0, "invert": false }));
        assert!(old == new, "{name}");
        let inverted = run(json!({ "constellation": name, "invert": true }));
        assert!(old.iter().zip(&inverted).all(|(a, b)| *a == -*b), "{name}");
    }
    // The bits of the points, by the definition of qpsk.
    let r2 = std::f32::consts::SQRT_2;
    let want: Vec<f32> = x.iter().flat_map(|v| [v.re * r2, v.im * r2]).collect();
    assert!(run(json!({ "constellation": "qpsk" })) == want);
    // Planar over blocks of 100 symbols.
    let planar: Vec<f32> = x
        .chunks(100)
        .flat_map(|b| {
            let re = b.iter().map(|v| v.re * r2);
            re.chain(b.iter().map(|v| v.im * r2)).collect::<Vec<_>>()
        })
        .collect();
    let got = run(json!({ "constellation": "qpsk", "bit_order": "planar", "planar_block": 100 }));
    assert!(got == planar);

    for (params, path) in [
        (
            json!({ "constellation": "qam16", "bit_order": "planar", "planar_block": 4 }),
            "nodes.n.params.bit_order",
        ),
        (
            json!({ "constellation": "qpsk", "bit_order": "planar" }),
            "nodes.n.params.planar_block",
        ),
    ] {
        assert_eq!(
            error_of(&demap_flow("symbol_demap", "c32", params)),
            (DiagCode::InvalidValue, path.to_string())
        );
    }
}

#[test]
fn symbol_map_swaps_the_bits_with_invert() {
    let run = |bits: &[f32], params: Value| {
        let mut p = build(&demap_flow("symbol_map", "f32", params));
        p.push("in", InputData::F32(bits)).unwrap();
        let mut out = vec![C32::default(); 1024];
        let n = p.read_stream("out", &mut out).unwrap();
        out.truncate(n);
        out
    };
    let mut rng = Pcg32::new(SEED + 1, 1);
    let bits: Vec<f32> = (0..480)
        .map(|_| f32::from(rng.next_u32() % 2 == 1))
        .collect();
    let other: Vec<f32> = bits.iter().map(|b| 1.0 - b).collect();
    for name in ["bpsk", "qpsk", "8psk", "qam16", "qam1024"] {
        let old = run(&bits, json!({ "constellation": name }));
        assert!(old == run(&bits, json!({ "constellation": name, "invert": false })));
        assert!(
            run(&other, json!({ "constellation": name }))
                == run(&bits, json!({ "constellation": name, "invert": true })),
            "{name}"
        );
    }
}

#[test]
fn the_kinds_are_registered() {
    let registry = Registry::standard();
    assert_eq!(registry.descriptions().count(), 106);
    assert_eq!(registry.factory("fft").unwrap().kernels(), ["fft"]);
    for kind in ["to_lanes", "subcarrier_demap"] {
        assert!(registry.factory(kind).unwrap().kernels().is_empty());
    }
    let outputs = registry
        .factory("subcarrier_demap")
        .unwrap()
        .description()
        .outputs;
    assert_eq!(outputs.len(), 2);
    assert_eq!((outputs[0].name, outputs[1].name), ("out", "tags"));
    assert_eq!(outputs[1].types, [PortType::Packets]);
    let demap = registry.factory("symbol_demap").unwrap();
    let names = |v: Value| demap.kernels_for(v.as_object().unwrap());
    assert_eq!(names(json!({ "constellation": "qpsk" })), ["qam_soft_bits"]);
    assert!(names(dab_params::symbol_demap()).is_empty());
}
