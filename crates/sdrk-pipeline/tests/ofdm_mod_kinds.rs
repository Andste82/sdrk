//! The kinds `subcarrier_map`, `differential_mod`, `ifft`, `from_lanes` and `ofdm_mod`, and
//! `bit_order` and `planar_block` of `symbol_map` (seed 999).
//!
//! The flow of the building blocks, the composite in a flow and the block outside the pipeline
//! give the same samples, whole and with 20 chunk plans, pushed and pulled; `ofdm_mod` ->
//! `ofdm_demod` gives the bits back; every parameter is listed and every rejected one has its code
//! and path; wrong widths are `type_mismatch`; the frame length and the rates on the lane edges;
//! anchors and gaps through the transmit kinds; the defaults of `symbol_map` change nothing.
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

use sdrk_blocks::{Block, OfdmModBlock, OfdmModConfig, Packet, PortType, SymbolMapBlock};
use sdrk_io::{BlockMeta, SampleIndex, TimeAnchor, TimeSource};
use sdrk_kernels::{C32, Rate, SampleType, backend_for};
use sdrk_pipeline::{
    BuildOptions, DiagCode, EventKind, InputData, Pipeline, PipelineSpec, PortKind, Precision,
    PullError, PullSource, Registry, Report, VecStorage,
};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

const SEED: u64 = 999;
/// The samples of a transmission frame of DAB mode I, its symbols with data and their soft bits.
const FRAME: usize = 196_608;
const DATA_SYMBOLS: usize = 75;
const STEP_BITS: usize = 3072;
const FRAME_BITS: usize = DATA_SYMBOLS * STEP_BITS;
/// The samples in front of the first symbol with data: the null symbol and the reference symbol.
const LEAD: usize = 2656 + 2552;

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

/// Hard bits, 1.0 and 0.0.
fn hard_bits(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Pcg32::new(seed, 5);
    (0..n).map(|_| f32::from(rng.next_u32() & 1 == 1)).collect()
}

fn flow(nodes: Value, edges: Value) -> Value {
    json!({
        "sdrk": 1, "name": "dab",
        "settings": { "max_chunk": 4096 },
        "inputs": { "bits": { "type": "f32", "rate_hz": 2_400_000 } },
        "nodes": nodes,
        "edges": edges,
        "outputs": { "iq": { "type": "stream", "capacity": 60_000 } }
    })
}

/// The five building blocks as nodes.
fn chain_flow() -> Value {
    flow(
        json!({
            "map": { "kind": "symbol_map", "params": dab_params::symbol_map() },
            "carriers": { "kind": "subcarrier_map", "params": dab_params::subcarrier_map() },
            "diff": { "kind": "differential_mod", "params": dab_params::differential_mod() },
            "ifft": { "kind": "ifft" },
            "write": { "kind": "from_lanes", "params": dab_params::from_lanes() }
        }),
        json!([
            { "from": "bits", "to": "map" },
            { "from": "map", "to": "carriers" },
            { "from": "carriers", "to": "diff" },
            { "from": "diff", "to": "ifft" },
            { "from": "ifft", "to": "write" },
            { "from": "write", "to": "iq" }
        ]),
    )
}

/// The composite as the only node.
fn ofdm_flow(params: Value) -> Value {
    flow(
        json!({ "ofdm": { "kind": "ofdm_mod", "params": params } }),
        json!([{ "from": "bits", "to": "ofdm" }, { "from": "ofdm", "to": "iq" }]),
    )
}

/// The composite and the building blocks, with the same symbols on 64 lanes: a silence, a
/// reference symbol and two symbols of 52 carriers, one bit each.
fn small_flows() -> [Value; 2] {
    let symbol = json!({ "len": 80, "keep": true });
    let frame = json!([{ "len": 40, "keep": false }, symbol, symbol, symbol]);
    let write = json!({ "fft_size": 64, "guard_len": 16, "frame": frame });
    let start = json!({ "start": "reference", "reference": vec![[1, 0]; 64] });
    let active = json!({ "fft_size": 64, "active": [[-26, 26]] });
    let mut chain = chain_flow();
    chain["nodes"]["map"]["params"] = json!({});
    chain["nodes"]["carriers"]["params"] =
        dab_params::with(active.clone(), json!({ "frame_len": 2 }));
    chain["nodes"]["diff"]["params"] = start.clone();
    chain["nodes"]["write"]["params"] = write.clone();
    let one = dab_params::with(dab_params::with(write, active), start);
    [ofdm_flow(one), chain]
}

/// The block outside the pipeline.
fn reference(cfg: &OfdmModConfig<'_>, bits: &[f32]) -> Vec<C32> {
    let rate = Rate::hz(2_400_000).unwrap();
    let mut block = OfdmModBlock::new(cfg, rate, &mut VecStorage).unwrap();
    let mut out = vec![C32::default(); 2 * bits.len() + 60_000];
    let p = block.process(bits, &mut out).unwrap();
    assert_eq!(p.consumed, bits.len());
    out.truncate(p.produced);
    out
}

fn run(p: &mut Pipeline, bits: &[f32], sizes: &mut dyn Iterator<Item = usize>) -> Vec<C32> {
    let mut out = Vec::new();
    let mut buf = vec![C32::default(); 60_000];
    let mut at = 0;
    while at < bits.len() {
        let n = sizes.next().unwrap().min(bits.len() - at);
        p.push("bits", InputData::F32(&bits[at..at + n])).unwrap();
        at += n;
        let k = p.read_stream("iq", &mut buf).unwrap();
        out.extend_from_slice(&buf[..k]);
    }
    out
}

/// Raw bits, so that a zero of the other sign shows.
fn same(a: &[C32], b: &[C32]) -> bool {
    let raw = |v: &C32| (v.re.to_bits(), v.im.to_bits());
    a.len() == b.len() && a.iter().map(raw).eq(b.iter().map(raw))
}

#[test]
fn the_composite_the_flow_and_the_block_agree_in_every_chunk() {
    let bits = hard_bits(2 * FRAME_BITS + STEP_BITS, SEED);
    for window in [0, 32] {
        let mut cfg = dab::ofdm_mod();
        cfg.from_lanes.window_len = window;
        let want = reference(&cfg, &bits);
        assert_eq!(want.len(), 2 * FRAME + LEAD + 2552);
        let edges = json!({ "window_len": window });
        let one = ofdm_flow(dab_params::with(dab_params::ofdm_mod(), edges.clone()));
        let mut chain = chain_flow();
        chain["nodes"]["write"]["params"] = dab_params::with(dab_params::from_lanes(), edges);
        for spec in [&one, &chain] {
            let report = validate(spec);
            assert!(report.is_ok(), "{}", report.to_json());
            let got = run(&mut build(spec), &bits, &mut std::iter::repeat(4096));
            assert!(same(&got, &want), "whole, window {window}");
        }
        if window == 0 {
            continue;
        }
        let short = &bits[..3 * STEP_BITS + 100];
        let few = reference(&cfg, short);
        assert_eq!(few.len(), LEAD + 3 * 2552);
        for k in 0..20usize {
            let max = [1500, 2, 3000, 4096, 777][k % 5] + k;
            // Very small chunks over a shorter input.
            let (x, want) = if max < 100 {
                (short, &few)
            } else {
                (&bits[..], &want)
            };
            let plan = ChunkPlan::new(SEED + k as u64, max.min(4096));
            for (spec, what) in [(&one, "composite"), (&chain, "chain")] {
                let got = run(&mut build(spec), x, &mut plan.sizes());
                assert!(same(&got, want), "{what} {plan:?}");
            }
        }
    }
}

/// A queue that takes a part of a symbol loses nothing.
#[test]
fn a_full_queue_holds_the_nodes_back() {
    let bits = hard_bits(52 * 40, SEED + 1);
    for mut spec in small_flows() {
        let want = run(&mut build(&spec), &bits, &mut std::iter::repeat(500));
        assert_eq!(want.len(), 20 * 280);
        spec["outputs"]["iq"] = json!({ "type": "stream", "capacity": 70 });
        spec["settings"] = json!({ "max_chunk": 20 });
        let mut p = build(&spec);
        let (mut got, mut at, mut refused) = (Vec::new(), 0, 0);
        let mut buf = [C32::default(); 33];
        while got.len() < want.len() {
            let n = (bits.len() - at).min(20);
            match p.push("bits", InputData::F32(&bits[at..at + n])) {
                Ok(()) => at += n,
                Err(_) => refused += 1,
            }
            let k = p.read_stream("iq", &mut buf).unwrap();
            got.extend_from_slice(&buf[..k]);
        }
        assert!(refused > 0);
        assert!(same(&got, &want));
    }
}

struct Bits {
    data: Vec<f32>,
    at: usize,
}

impl PullSource for Bits {
    fn provide(&mut self, _input: &str, max: usize) -> Result<InputData<'_>, PullError> {
        let from = self.at;
        self.at = (from + max).min(self.data.len());
        Ok(InputData::F32(&self.data[from..self.at]))
    }
}

/// A transmitter pulls: the samples in blocks of the device, less than a symbol of bits at a time.
#[test]
fn pulled_samples_equal_the_pushed_ones() {
    let bits = hard_bits(FRAME_BITS + 5 * STEP_BITS, SEED + 2);
    let want = reference(&dab::ofdm_mod(), &bits);
    for (mut spec, chunk) in [
        (ofdm_flow(dab_params::ofdm_mod()), 4096),
        (ofdm_flow(dab_params::ofdm_mod()), 1000),
        (chain_flow(), 1000),
    ] {
        spec["settings"]["max_chunk"] = json!(chunk);
        let mut p = build(&spec);
        let mut source = Bits {
            data: bits.clone(),
            at: 0,
        };
        let mut got = Vec::new();
        let mut buf = vec![C32::default(); 5000];
        while got.len() < FRAME + LEAD {
            let n = 1 + (got.len() * 37) % 5000;
            let (k, meta) = p.pull_samples("iq", &mut buf[..n], &mut source).unwrap();
            assert_eq!((k, meta.start.0), (n, got.len() as u64));
            got.extend_from_slice(&buf[..k]);
        }
        assert!(same(&got, &want[..got.len()]), "{chunk}");
    }
}

/// The receiver behind the transmitter in one flow, both from the numbers of `sdrk_proto::dab`: the
/// composites and the building blocks of either side.
#[test]
fn ofdm_demod_gives_the_bits_of_ofdm_mod_back() {
    let bits = hard_bits(3 * FRAME_BITS, SEED + 3);
    let mut one = ofdm_flow(dab_params::with(
        dab_params::ofdm_mod(),
        json!({ "window_len": 32 }),
    ));
    let mut chain = chain_flow();
    for (spec, last) in [(&mut one, "ofdm"), (&mut chain, "write")] {
        spec["nodes"]["receive"] =
            json!({ "kind": "ofdm_demod", "params": dab_params::ofdm_demod() });
        let edges = spec["edges"].as_array_mut().unwrap();
        edges.pop();
        edges.extend([
            json!({ "from": last, "to": "receive" }),
            json!({ "from": "receive", "to": "soft" }),
            json!({ "from": "receive", "to": "frames", "from_port": "tags" }),
        ]);
        spec["outputs"] = json!({ "soft": { "type": "stream", "capacity": 40_000 },
            "frames": { "type": "packets" } });
        let report = validate(spec);
        assert!(report.is_ok(), "{}", report.to_json());
        let receive = report.nodes.iter().find(|n| n.name == "receive").unwrap();
        assert_eq!(receive.rate_out, Rate::hz(2_400_000).unwrap());

        let mut p = build(spec);
        let mut soft = Vec::new();
        let mut frames = Vec::new();
        let mut buf = vec![0.0f32; 40_000];
        let mut packets = [Packet::default(); 8];
        for block in bits.chunks(4096) {
            p.push("bits", InputData::F32(block)).unwrap();
            let k = p.read_stream("soft", &mut buf).unwrap();
            soft.extend_from_slice(&buf[..k]);
            let k = p.read_packets("frames", &mut packets).unwrap();
            frames.extend(packets[..k].iter().map(|p| p.index));
        }
        // Every symbol, and the first of every frame behind its reference.
        assert_eq!(soft.len(), bits.len());
        assert_eq!(frames, [0, 1, 2].map(|i| i * FRAME_BITS as u64));
        let wrong = soft
            .iter()
            .zip(&bits)
            .filter(|(s, b)| (**s > 0.0) != (**b > 0.0));
        assert_eq!(wrong.count(), 0);
        // All of one magnitude: no carrier leaks into another.
        let level = soft[0].abs();
        assert!(level > 0.0);
        assert!(soft.iter().all(|s| (s.abs() / level - 1.0).abs() < 1e-3));
    }
}

#[test]
fn the_rates_and_the_frames_count_the_reference_steps() {
    let rates = |spec: &Value| {
        let report = validate(spec);
        assert!(report.is_ok(), "{}", report.to_json());
        ["map", "carriers", "diff", "ifft", "write"].map(|name| {
            let node = report.nodes.iter().find(|n| n.name == name).unwrap();
            (node.rate_out, node.lanes)
        })
    };
    let hz = |num, den| Rate::new(num, den).unwrap();
    // 75 steps in 96 ms, 76 behind the encoder.
    let (data, all) = ((hz(3125, 4), Some(2048)), (hz(2375, 3), Some(2048)));
    let map = (hz(1_200_000, 1), None);
    let iq = (hz(2_048_000, 1), None);
    let mut spec = chain_flow();
    assert_eq!(rates(&spec), [map, data, all, all, iq]);
    let report = validate(&ofdm_flow(dab_params::ofdm_mod()));
    assert_eq!(report.nodes[0].rate_out, iq.0);
    assert!(report.memory_bytes < 1 << 20, "{}", report.memory_bytes);

    // Without a frame the encoder does not know where a reference comes.
    spec["nodes"]["carriers"]["params"]["frame_len"] = json!(0);
    assert_eq!(rates(&spec)[2], data);
    // `ones` adds no step.
    let mut spec = chain_flow();
    spec["nodes"]["diff"]["params"] = json!({});
    assert_eq!(rates(&spec)[2], data);

    // The frame of the port kinds, factory by factory.
    let registry = Registry::standard();
    let output = |kind: &str, params: Value, input: PortKind| {
        let factory = registry.factory(kind).unwrap();
        let rate = Rate::hz(1_200_000).unwrap();
        let checked = factory.check(params.as_object().unwrap(), input, rate, Precision::F32);
        checked.unwrap().output
    };
    let lanes = |frame| PortKind::Lanes {
        elem: PortType::C32,
        width: 2048,
        frame,
    };
    let c32 = PortKind::Stream(PortType::C32);
    let map = dab_params::subcarrier_map();
    assert_eq!(output("subcarrier_map", map.clone(), c32), lanes(Some(75)));
    let endless = dab_params::with(map, json!({ "frame_len": 0 }));
    assert_eq!(output("subcarrier_map", endless, c32), lanes(None));
    let start = dab_params::differential_mod();
    for (params, frame, want) in [
        (start.clone(), Some(75), Some(76)),
        (start, None, None),
        (json!({}), Some(75), Some(75)),
        (json!({}), None, None),
    ] {
        assert_eq!(
            output("differential_mod", params, lanes(frame)),
            lanes(want)
        );
    }
    for frame in [None, Some(76)] {
        assert_eq!(output("ifft", json!({}), lanes(frame)), lanes(frame));
    }
    let write = dab_params::from_lanes();
    assert_eq!(output("from_lanes", write, lanes(Some(76))), c32);
}

/// The receive kinds take the frame of the transmit kinds: lanes into lanes, without samples.
#[test]
fn differential_demod_undoes_differential_mod_on_the_lanes() {
    let mut spec = chain_flow();
    spec["nodes"]["undo"] =
        json!({ "kind": "differential_demod", "params": { "reset_on_frame": true } });
    spec["nodes"]["gather"] =
        json!({ "kind": "subcarrier_demap", "params": dab_params::subcarrier_demap() });
    spec["nodes"].as_object_mut().unwrap().remove("ifft");
    spec["nodes"].as_object_mut().unwrap().remove("write");
    spec["edges"] = json!([
        { "from": "bits", "to": "map" }, { "from": "map", "to": "carriers" },
        { "from": "carriers", "to": "diff" }, { "from": "diff", "to": "undo" },
        { "from": "undo", "to": "gather" }, { "from": "gather", "to": "iq" }
    ]);
    let report = validate(&spec);
    assert!(report.is_ok(), "{}", report.to_json());
    let node = |name: &str| report.nodes.iter().find(|n| n.name == name).unwrap();
    // The reference step comes and goes.
    assert_eq!(node("undo").rate_out, node("carriers").rate_out);
    let bits = hard_bits(FRAME_BITS + 2 * STEP_BITS, SEED + 4);
    let got = run(&mut build(&spec), &bits, &mut std::iter::repeat(4000));
    let mut want = vec![C32::default(); bits.len() / 2];
    SymbolMapBlock::new(&dab::symbol_map(), Rate::hz(1).unwrap(), &mut VecStorage)
        .unwrap()
        .process(&bits, &mut want)
        .unwrap();
    assert_eq!(got.len(), want.len());
    assert!(got.iter().zip(&want).all(|(g, w)| (g - w).norm() < 1e-4));
}

/// One node of `kind` between a `ty` input and a stream output.
fn one_node(kind: &str, ty: &str, params: Value) -> Value {
    json!({
        "sdrk": 1, "name": "t",
        "inputs": { "in": { "type": ty, "rate_hz": 1_000_000 } },
        "nodes": { "n": { "kind": kind, "params": params } },
        "edges": [ { "from": "in", "to": "n" }, { "from": "n", "to": "out" } ],
        "outputs": { "out": { "type": "stream" } }
    })
}

/// The node `n` of `kind` in a chain from a stream to a stream with lanes of 64 at its port.
fn lane_node(kind: &str, params: Value) -> Value {
    let mut spec = one_node(kind, "c32", params);
    let (cut, sel) = (
        json!({ "kind": "to_lanes", "params": { "fft_size": 64 } }),
        json!({ "kind": "channel_select", "params": { "channel": 0 } }),
    );
    match kind {
        "subcarrier_map" => {
            spec["nodes"]["sel"] = sel;
            spec["edges"] = json!([
                { "from": "in", "to": "n" }, { "from": "n", "to": "sel" },
                { "from": "sel", "to": "out" }
            ]);
        }
        "from_lanes" => {
            spec["nodes"]["cut"] = cut;
            spec["edges"] = json!([
                { "from": "in", "to": "cut" }, { "from": "cut", "to": "n" },
                { "from": "n", "to": "out" }
            ]);
        }
        "differential_mod" | "ifft" => {
            spec["nodes"]["cut"] = cut;
            spec["nodes"]["sel"] = sel;
            spec["edges"] = json!([
                { "from": "in", "to": "cut" }, { "from": "cut", "to": "n" },
                { "from": "n", "to": "sel" }, { "from": "sel", "to": "out" }
            ]);
        }
        _ => spec["inputs"]["in"]["type"] = json!("f32"),
    }
    spec
}

/// Every kind with a value for each of its parameters.
fn all_parameters() -> [(&'static str, Value); 6] {
    let symbol = json!({ "len": 80, "keep": true });
    let frame = json!([{ "len": 100, "keep": false }, symbol, symbol]);
    let write = json!({ "fft_size": 64, "guard": "cp", "guard_len": 16, "frame": frame,
        "window_len": 4 });
    let table: Vec<u32> = (0..52).rev().collect();
    let carriers = json!({ "fft_size": 64, "active": [[-26, 26]], "skip_dc": true,
        "permutation": { "table": table } });
    let bits = json!({ "constellation": "qpsk", "bit_order": "planar", "planar_block": 26,
        "invert": true });
    let start = json!({ "start": "reference", "reference": vec![[0.5, -1.0]; 64] });
    let with = dab_params::with;
    let all = with(with(write.clone(), carriers.clone()), bits.clone());
    let all = with(
        with(all, start.clone()),
        json!({ "modulation": "differential" }),
    );
    [
        (
            "symbol_map",
            with(bits, json!({ "differential": true, "variant": "pi4" })),
        ),
        ("subcarrier_map", with(carriers, json!({ "frame_len": 3 }))),
        ("differential_mod", start),
        ("ifft", json!({ "shift": true, "scale": "unitary" })),
        ("from_lanes", write),
        ("ofdm_mod", with(all, json!({ "scale": "none" }))),
    ]
}

#[test]
fn every_kind_lists_its_parameters() {
    let registry = Registry::standard();
    assert_eq!(registry.descriptions().count(), 112);
    let schema = registry.json_schema();
    let kinds = schema["properties"]["nodes"]["additionalProperties"]["oneOf"].clone();
    for (kind, params) in all_parameters() {
        let report = validate(&lane_node(kind, params.clone()));
        assert!(report.is_ok(), "{kind} {}", report.to_json());
        // The names of the description, no more and no less.
        let factory = registry.factory(kind).unwrap();
        let names = |it: &mut dyn Iterator<Item = String>| {
            let mut v: Vec<String> = it.collect();
            v.sort();
            v
        };
        let given = names(&mut params.as_object().unwrap().keys().cloned());
        let described = names(&mut factory.description().params.iter().map(|p| p.name.into()));
        assert_eq!(given, described, "{kind}");
        // The same in the schema.
        let entry = kinds.as_array().unwrap().iter();
        let entry = entry
            .map(|k| &k["properties"])
            .find(|p| p["kind"]["const"] == *kind)
            .unwrap();
        let listed = &entry["params"]["properties"];
        let listed = names(&mut listed.as_object().unwrap().keys().cloned());
        assert_eq!(listed, described, "{kind}");
        // All of them are fixed when the pipeline is built.
        let mut p = build(&lane_node(kind, params.clone()));
        for (name, value) in params.as_object().unwrap() {
            assert!(p.set_param("n", name, value.clone()).is_err(), "{name}");
        }
        let config = p.config().to_json();
        assert_eq!(config, PipelineSpec::from_json(&config).unwrap().to_json());
        assert_eq!(
            json!(p.config().nodes["n"].params),
            params,
            "{kind} keeps its parameters"
        );
    }
    // Without a parameter where none is required.
    for kind in ["symbol_map", "differential_mod", "ifft"] {
        let report = validate(&lane_node(kind, json!({})));
        assert!(report.is_ok(), "{kind} {}", report.to_json());
    }
}

#[test]
fn parameters_are_checked_with_their_paths() {
    use DiagCode::{InvalidValue, MissingParam, OutOfRange, UnknownParam, WrongType};
    let one = |v: Value| dab_params::with(json!({ "fft_size": 64 }), v);
    let referenced = |n: usize| json!({ "start": "reference", "reference": vec![[1, 0]; n] });
    let cases = [
        (
            "symbol_map",
            json!({ "bit_order": "planar", "constellation": "qpsk" }),
            InvalidValue,
            "planar_block",
        ),
        (
            "symbol_map",
            json!({ "bit_order": "planar", "constellation": "qam16", "planar_block": 4 }),
            InvalidValue,
            "bit_order",
        ),
        (
            "symbol_map",
            json!({ "bit_order": "odd" }),
            InvalidValue,
            "bit_order",
        ),
        (
            "symbol_map",
            json!({ "planar_block": 65_537 }),
            OutOfRange,
            "planar_block",
        ),
        ("subcarrier_map", json!({}), MissingParam, "fft_size"),
        (
            "subcarrier_map",
            json!({ "fft_size": 100 }),
            InvalidValue,
            "fft_size",
        ),
        (
            "subcarrier_map",
            one(json!({ "active": [[-33, 5]] })),
            OutOfRange,
            "active",
        ),
        (
            "subcarrier_map",
            one(json!({ "active": [[1, 2], [2, 3]] })),
            InvalidValue,
            "active",
        ),
        (
            "subcarrier_map",
            one(json!({ "active": [[1, 3]], "permutation": { "table": [0, 1, 1] } })),
            InvalidValue,
            "permutation",
        ),
        // The interleaving has 2048 carriers.
        (
            "subcarrier_map",
            dab_params::with(dab_params::subcarrier_map(), json!({ "fft_size": 4096 })),
            InvalidValue,
            "permutation",
        ),
        (
            "subcarrier_map",
            one(json!({ "frame_len": 65_537 })),
            OutOfRange,
            "frame_len",
        ),
        (
            "differential_mod",
            json!({ "start": "zeros" }),
            InvalidValue,
            "start",
        ),
        (
            "differential_mod",
            json!({ "start": "reference" }),
            InvalidValue,
            "reference",
        ),
        (
            "differential_mod",
            json!({ "reference": [[1, 0]] }),
            InvalidValue,
            "reference",
        ),
        (
            "differential_mod",
            json!({ "start": "reference", "reference": 1 }),
            WrongType,
            "reference",
        ),
        (
            "differential_mod",
            json!({ "start": "reference", "reference": [1, 0] }),
            InvalidValue,
            "reference",
        ),
        // Beyond the largest f32.
        (
            "differential_mod",
            json!({ "start": "reference", "reference": vec![[1e39, 0.0]; 64] }),
            InvalidValue,
            "reference",
        ),
        ("ifft", json!({ "scale": "half" }), InvalidValue, "scale"),
        ("ifft", json!({ "shift": 1 }), WrongType, "shift"),
        ("from_lanes", json!({}), MissingParam, "fft_size"),
        (
            "from_lanes",
            one(json!({ "guard_len": 65 })),
            OutOfRange,
            "guard_len",
        ),
        (
            "from_lanes",
            one(json!({ "guard_len": 16, "window_len": 17 })),
            OutOfRange,
            "window_len",
        ),
        (
            "from_lanes",
            one(json!({ "guard": "zp", "guard_len": 16, "window_len": 4 })),
            InvalidValue,
            "window_len",
        ),
        (
            "from_lanes",
            one(json!({ "frame": [{ "len": 65, "keep": true }] })),
            InvalidValue,
            "frame",
        ),
        ("ofdm_mod", json!({}), MissingParam, "fft_size"),
        (
            "ofdm_mod",
            one(json!({ "guard_len": 65 })),
            OutOfRange,
            "guard_len",
        ),
        (
            "ofdm_mod",
            one(json!({ "active": [[-33, 5]] })),
            OutOfRange,
            "active",
        ),
        (
            "ofdm_mod",
            one(json!({ "active": [[1, 3]], "permutation": { "table": [0, 1, 1] } })),
            InvalidValue,
            "permutation",
        ),
        ("ofdm_mod", one(referenced(63)), InvalidValue, "reference"),
        (
            "ofdm_mod",
            dab_params::with(one(referenced(64)), json!({ "modulation": "coherent" })),
            InvalidValue,
            "start",
        ),
        // QAM needs modulation coherent.
        (
            "ofdm_mod",
            one(json!({ "constellation": "qam16" })),
            InvalidValue,
            "constellation",
        ),
        // Nothing but the reference symbol.
        (
            "ofdm_mod",
            dab_params::with(
                one(referenced(64)),
                json!({ "frame": [{ "len": 64, "keep": true }] }),
            ),
            InvalidValue,
            "frame",
        ),
        (
            "ofdm_mod",
            dab_params::with(dab_params::ofdm_mod(), json!({ "planar_block": 1000 })),
            InvalidValue,
            "planar_block",
        ),
        // The composite fixes them.
        (
            "ofdm_mod",
            one(json!({ "frame_len": 75 })),
            UnknownParam,
            "frame_len",
        ),
        (
            "ofdm_mod",
            one(json!({ "shift": true })),
            UnknownParam,
            "shift",
        ),
        (
            "ofdm_mod",
            one(json!({ "differential": true })),
            UnknownParam,
            "differential",
        ),
    ];
    for (kind, params, code, name) in cases {
        let mut spec = lane_node(kind, params.clone());
        if kind == "subcarrier_map" {
            // The reader behind it has nothing to say about a node that failed.
            spec["nodes"]["sel"]["params"] = json!({ "channel": 0 });
        }
        assert_eq!(
            error_of(&spec),
            (code, format!("nodes.n.params.{name}")),
            "{kind} {params}"
        );
    }
}

#[test]
fn a_width_that_does_not_fit_is_a_type_mismatch() {
    let mismatch = (DiagCode::TypeMismatch, "nodes.n".to_string());
    // The lanes have the width 64.
    for (kind, params) in [
        ("from_lanes", json!({ "fft_size": 128 })),
        ("from_lanes", json!({ "fft_size": 32 })),
        (
            "differential_mod",
            json!({ "start": "reference", "reference": vec![[1, 0]; 63] }),
        ),
    ] {
        assert_eq!(error_of(&lane_node(kind, params)), mismatch, "{kind}");
    }
    let mut spec = lane_node("from_lanes", json!({ "fft_size": 128 }));
    let message = validate(&spec).errors[0].message.clone();
    assert!(message.contains("fft_size"), "{message}");
    // 52 lanes: no size of a transform, but a stream of lanes like any other.
    spec = lane_node("ifft", json!({}));
    let few = json!({ "kind": "subcarrier_demap",
        "params": { "active": [[-26, 26]], "output": "lanes" } });
    spec["nodes"]["few"] = few.clone();
    spec["edges"][1] = json!({ "from": "cut", "to": "few" });
    let edges = spec["edges"].as_array_mut().unwrap();
    edges.push(json!({ "from": "few", "to": "n" }));
    assert_eq!(error_of(&spec), mismatch);
    spec["nodes"]["n"] = json!({ "kind": "differential_mod" });
    let report = validate(&spec);
    assert!(report.is_ok(), "{}", report.to_json());
    let n = report.nodes.iter().find(|n| n.name == "n").unwrap();
    assert_eq!(n.lanes, Some(52));

    // A stream where lanes belong, lanes where a stream belongs, and other samples.
    for kind in ["differential_mod", "ifft"] {
        let mut spec = lane_node(kind, json!({}));
        spec["nodes"].as_object_mut().unwrap().remove("cut");
        spec["edges"][1] = json!({ "from": "in", "to": "n" });
        spec["edges"].as_array_mut().unwrap().remove(0);
        assert_eq!(error_of(&spec).0, DiagCode::TypeMismatch, "{kind}");
    }
    let size = json!({ "fft_size": 64 });
    for (kind, ty) in [
        ("from_lanes", "c32"),
        ("subcarrier_map", "f32"),
        ("ofdm_mod", "c32"),
        ("ofdm_mod", "q15"),
    ] {
        let mut spec = one_node(kind, ty, size.clone());
        if kind == "subcarrier_map" {
            spec = lane_node(kind, size.clone());
            spec["inputs"]["in"]["type"] = json!(ty);
        }
        assert_eq!(error_of(&spec).0, DiagCode::TypeMismatch, "{kind} {ty}");
    }
    for kind in ["subcarrier_map", "ofdm_mod"] {
        let mut spec = lane_node("from_lanes", size.clone());
        spec["nodes"]["n"]["kind"] = json!(kind);
        let errors = validate(&spec).errors;
        assert!(
            errors.iter().any(|e| e.code == DiagCode::TypeMismatch),
            "{kind}"
        );
    }
}

#[test]
fn the_kinds_name_their_kernels() {
    let registry = Registry::standard();
    let edges = json!({ "window_len": 32 });
    let with = dab_params::with;
    for (kind, params, want) in [
        ("symbol_map", dab_params::symbol_map(), &[][..]),
        ("subcarrier_map", dab_params::subcarrier_map(), &[]),
        (
            "differential_mod",
            dab_params::differential_mod(),
            &["differential_encode"],
        ),
        ("ifft", json!({}), &["fft"]),
        ("from_lanes", dab_params::from_lanes(), &[]),
        ("from_lanes", edges.clone(), &["window", "add"]),
        (
            "ofdm_mod",
            dab_params::ofdm_mod(),
            &["fft", "differential_encode"],
        ),
        (
            "ofdm_mod",
            with(dab_params::ofdm_mod(), edges.clone()),
            &["fft", "differential_encode", "window", "add"],
        ),
        ("ofdm_mod", json!({ "modulation": "coherent" }), &["fft"]),
        (
            "ofdm_mod",
            with(edges, json!({ "modulation": "coherent" })),
            &["fft", "window", "add"],
        ),
    ] {
        let factory = registry.factory(kind).unwrap();
        let got = factory.kernels_for(params.as_object().unwrap());
        assert_eq!(got, want, "{kind}");
        for kernel in got {
            assert_ne!(backend_for(kernel, SampleType::C32), "none", "{kernel}");
        }
    }
}

/// The time of the soft bits at 2.4 MS/s, in nanoseconds.
fn time_of_bit(bit: f64) -> f64 {
    1e9 + bit * 1250.0 / 3.0
}

/// Pushes `bits` from `start` on in blocks of 4096, each with the time of its first bit, and
/// returns the anchors of the output with the bit that each one was given for.
fn anchored(p: &mut Pipeline, bits: &[f32], start: u64) -> Vec<(TimeAnchor, u64)> {
    let mut buf = vec![C32::default(); 60_000];
    let mut anchors = Vec::new();
    for (i, block) in bits.chunks(4096).enumerate() {
        let index = start + 4096 * i as u64;
        let meta = BlockMeta {
            start: SampleIndex(index),
            anchor: Some(TimeAnchor {
                index: SampleIndex(index),
                unix_ns: time_of_bit(index as f64).round() as i64,
                source: TimeSource::Host,
            }),
            ..BlockMeta::default()
        };
        p.push_with_meta("bits", InputData::F32(block), &meta)
            .unwrap();
        p.read_stream("iq", &mut buf).unwrap();
        while let Some(e) = p.poll_event() {
            if let EventKind::Anchor(a) = e.kind {
                anchors.push((a, index));
            }
        }
    }
    anchors
}

/// The first sample of the symbol of soft bit `i` of DAB mode I.
fn sample_of(i: u64) -> u64 {
    let symbol = i / STEP_BITS as u64;
    let (frame, k) = (symbol / DATA_SYMBOLS as u64, symbol % DATA_SYMBOLS as u64);
    frame * FRAME as u64 + LEAD as u64 + k * 2552
}

/// An anchor on a bit names the first sample of its symbol, whose time is that of the first bit
/// of the symbol: for the composite and for the building blocks, over many frames, without a
/// drift by the null symbols and the reference symbols.
#[test]
fn anchors_behind_ofdm_mod_are_the_times_of_the_symbols() {
    let bits = hard_bits(5 * FRAME_BITS, SEED + 5);
    for spec in [ofdm_flow(dab_params::ofdm_mod()), chain_flow()] {
        let mut p = build(&spec);
        let anchors = anchored(&mut p, &bits, 0);
        assert_eq!(anchors.len(), bits.len().div_ceil(4096));
        for (a, bit) in &anchors {
            assert_eq!(a.index.0, sample_of(*bit), "{bit}");
            let first = bit / STEP_BITS as u64 * STEP_BITS as u64;
            let error = a.unix_ns as f64 - time_of_bit(first as f64);
            // Every node rounds to a nanosecond.
            assert!(error.abs() <= 5.0, "{bit}: {error} ns");
        }
        // Between the anchors at the nominal rate: off by the silence and the reference at most.
        let end = 5 * FRAME as u64 - 2552;
        let last = p.time_of("iq", end).unwrap().unwrap();
        let error = last as f64 - time_of_bit((5 * FRAME_BITS - STEP_BITS) as f64);
        assert!(error.abs() < LEAD as f64 * 1e9 / 2.048e6, "{error} ns");
    }
}

/// Behind a gap the frame starts again with its silence and its reference symbol. The composite and
/// the building blocks count alike, and the receiver behind them finds the index of the bits
/// again.
#[test]
fn a_gap_starts_a_frame_and_keeps_the_index_of_the_bits() {
    // Two symbols of 52 bits per frame of 280 samples, 120 of them before the first bit.
    let bits = hard_bits(3 * 104, SEED + 6);
    let sample = |step: u64| step / 2 * 280 + 120 + step % 2 * 80;
    let mut received = Vec::new();
    for spec in small_flows() {
        let fresh = run(&mut build(&spec), &bits, &mut std::iter::repeat(4096));
        assert_eq!(fresh.len(), 3 * 280);
        // Whole frames are missing, a symbol, and less than a symbol behind a part of one.
        for (len, missing) in [(312, 520), (312, 52), (300, 12)] {
            let mut p = build(&spec);
            let mut buf = vec![C32::default(); 10_000];
            let mut push = |x: &[f32], start: u64| {
                let meta = BlockMeta {
                    start: SampleIndex(start),
                    anchor: Some(TimeAnchor {
                        index: SampleIndex(start),
                        unix_ns: time_of_bit(start as f64).round() as i64,
                        source: TimeSource::Host,
                    }),
                    ..BlockMeta::default()
                };
                p.push_with_meta("bits", InputData::F32(x), &meta).unwrap();
                let mut gap = None;
                let mut anchor = None;
                while let Some(e) = p.poll_event() {
                    match e.kind {
                        EventKind::Gap { missing } => gap = Some((missing, e.index)),
                        EventKind::Anchor(a) => anchor = Some(a),
                        _ => {}
                    }
                }
                let index = p.read_index("iq").unwrap();
                let n = p.read_stream("iq", &mut buf).unwrap();
                (buf[..n].to_vec(), index, gap, anchor.unwrap())
            };
            let (first, at, gap, _) = push(&bits[..len], 0);
            assert_eq!((at, gap), (0, None));
            let whole = len / 52;
            let written = (whole / 2 * 280 + whole % 2 * 200) as u64;
            assert!(same(&first, &fresh[..written as usize]));

            let start = len as u64 + missing;
            let (second, at, gap, anchor) = push(&bits, start);
            assert!(same(&second, &fresh), "{len} {missing}");
            // The missing bits move the output by the samples in front of the symbol that the bit
            // behind them would have.
            let origin = written + sample(missing / 52);
            assert_eq!(at, origin, "{len} {missing}");
            assert_eq!(gap, Some((missing, origin + 120)), "{len} {missing}");
            assert_eq!(anchor.index.0, origin + 120);
            let error = anchor.unix_ns as f64 - time_of_bit(start as f64);
            assert!(error.abs() <= 5.0, "{error}");
        }

        // The receiver in the same flow.
        let mut loop_flow = spec.clone();
        let last = if spec["nodes"]["ofdm"].is_object() {
            "ofdm"
        } else {
            "write"
        };
        let symbol = json!({ "len": 80, "keep": true });
        loop_flow["nodes"]["receive"] = json!({ "kind": "ofdm_demod", "params": {
            "fft_size": 64, "guard_len": 16, "active": [[-26, 26]],
            "frame": [{ "len": 40, "keep": false }, symbol, symbol, symbol] } });
        let edges = loop_flow["edges"].as_array_mut().unwrap();
        edges.pop();
        edges.extend([
            json!({ "from": last, "to": "receive" }),
            json!({ "from": "receive", "to": "soft" }),
            json!({ "from": "receive", "to": "frames", "from_port": "tags" }),
        ]);
        loop_flow["outputs"] =
            json!({ "soft": { "type": "stream" }, "frames": { "type": "packets" } });
        let mut p = build(&loop_flow);
        let mut packets = [Packet::default(); 8];
        let mut soft = vec![0.0f32; 1000];
        for start in [0u64, 312 + 1040] {
            let meta = BlockMeta {
                start: SampleIndex(start),
                ..BlockMeta::default()
            };
            p.push_with_meta("bits", InputData::F32(&bits), &meta)
                .unwrap();
            let n = p.read_packets("frames", &mut packets).unwrap();
            let got: Vec<u64> = packets[..n].iter().map(|p| p.index).collect();
            assert_eq!(got, [0, 104, 208].map(|i| start + i));
            assert_eq!(p.read_index("soft").unwrap(), start);
            let n = p.read_stream("soft", &mut soft).unwrap();
            assert_eq!(n, bits.len());
            let hard = soft[..n].iter().map(|s| f32::from(*s > 0.0));
            assert!(hard.eq(bits.iter().copied()));
            received.extend_from_slice(&soft[..n]);
        }
    }
    let (one, chain) = received.split_at(2 * bits.len());
    assert!(one == chain);
}

/// The missing bits of a gap move the composite to the OFDM symbol of the bit behind them. In the
/// building blocks `symbol_map` counts the interleaved bits of a point that is not complete as a
/// whole point, so a gap that ends within the last point of an OFDM symbol moves them to the
/// symbol behind it. The samples and the times of the anchors are exact in both.
#[test]
fn a_gap_that_ends_within_a_point_counts_it_whole_behind_symbol_map() {
    // 40 samples of silence and three symbols, with modulation differential the first of them the
    // reference: samples in front of the first bit, symbols with bits.
    let planar = json!({ "constellation": "qpsk", "bit_order": "planar", "planar_block": 26 });
    for (map, point, modulation, (lead, symbols)) in [
        (json!({}), 1u64, "differential", (120, 2)),
        (
            json!({ "constellation": "qpsk" }),
            2,
            "differential",
            (120, 2),
        ),
        (planar, 2, "differential", (120, 2)),
        (
            json!({ "constellation": "8psk" }),
            3,
            "differential",
            (120, 2),
        ),
        (json!({ "constellation": "qam64" }), 6, "coherent", (40, 3)),
    ] {
        let step = 52 * point;
        let interleaved = map.get("bit_order").is_none();
        let sample = |s: u64| s / symbols * 280 + lead + s % symbols * 80;
        let bits = hard_bits((2 * symbols * step) as usize, SEED + 9);
        let [mut one, mut chain] = small_flows();
        let params = one["nodes"]["ofdm"]["params"].take();
        one["nodes"]["ofdm"]["params"] = dab_params::with(params, map.clone());
        chain["nodes"]["map"]["params"] = map.clone();
        if modulation == "coherent" {
            let params = one["nodes"]["ofdm"]["params"].as_object_mut().unwrap();
            params.insert("modulation".into(), json!(modulation));
            params.remove("start");
            params.remove("reference");
            chain["nodes"]["carriers"]["params"]["frame_len"] = json!(symbols);
            chain["nodes"].as_object_mut().unwrap().remove("diff");
            chain["edges"].as_array_mut().unwrap().remove(2);
            chain["edges"][2]["from"] = json!("carriers");
        }
        let fresh = run(&mut build(&one), &bits, &mut std::iter::repeat(4096));
        assert_eq!(fresh.len(), 2 * 280);
        let mut apart = 0;
        for missing in [
            1,
            step - point,
            step - point + 1,
            step - 1,
            step,
            step + 1,
            2 * step - 1,
            5 * step - 1,
        ] {
            for (spec, by_points) in [(&one, false), (&chain, interleaved)] {
                let mut p = build(spec);
                let start = bits.len() as u64;
                assert_eq!(anchored(&mut p, &bits, 0)[0].0.index.0, lead);
                let anchors = anchored(&mut p, &bits, start + missing);
                let symbol = if by_points {
                    missing.div_ceil(point) / 52
                } else {
                    missing / step
                };
                apart += u32::from(symbol != missing / step);
                // The frame behind the gap begins at the first sample of that symbol.
                let origin = 2 * 280 + sample(symbol);
                let what = format!("{map} {missing} {by_points}");
                assert_eq!(anchors[0].0.index.0, origin + lead, "{what}");
                let error = anchors[0].0.unix_ns as f64 - time_of_bit((start + missing) as f64);
                assert!(error.abs() <= 5.0, "{what}: {error}");
            }
        }
        // The gaps of `step - point + 1`, `step - 1`, `2 step - 1` and `5 step - 1` bits.
        assert_eq!(apart, if interleaved && point > 1 { 4 } else { 0 }, "{map}");
    }
}

/// Flows written before `bit_order` and `planar_block` give the same symbols, and the new order
/// gives the symbols of the old one from the bits in another order.
#[test]
fn the_defaults_of_symbol_map_change_nothing() {
    let run = |x: &[f32], params: Value| {
        let mut p = build(&one_node("symbol_map", "f32", params));
        let mut buf = vec![C32::default(); 5000];
        let mut out = Vec::new();
        for block in x.chunks(997) {
            p.push("in", InputData::F32(block)).unwrap();
            let n = p.read_stream("out", &mut buf).unwrap();
            out.extend_from_slice(&buf[..n]);
        }
        out
    };
    let bits = hard_bits(4800, SEED + 7);
    for (name, per_symbol) in [
        ("bpsk", 1),
        ("qpsk", 2),
        ("8psk", 3),
        ("qam16", 4),
        ("qam64", 6),
        ("qam256", 8),
        ("qam1024", 10),
    ] {
        let old = run(&bits, json!({ "constellation": name }));
        assert_eq!(old.len(), 4800 / per_symbol);
        let new = json!({ "constellation": name, "bit_order": "interleaved", "planar_block": 0 });
        assert!(same(&old, &run(&bits, new)), "{name}");
    }
    // The points of qpsk by its definition: a 1 is the positive level.
    let level = |b: f32| if b > 0.0 { 1.0 } else { -1.0 } * std::f32::consts::FRAC_1_SQRT_2;
    let want: Vec<C32> = bits
        .chunks(2)
        .map(|b| C32::new(level(b[0]), level(b[1])))
        .collect();
    let qpsk = run(&bits, json!({ "constellation": "qpsk" }));
    assert!(same(&qpsk, &want));
    // Blocks of 100 symbols: their first bits, then their second ones.
    let planar: Vec<f32> = bits
        .chunks(200)
        .flat_map(|b| {
            let first = b.iter().step_by(2);
            first
                .chain(b[1..].iter().step_by(2))
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    let order = json!({ "constellation": "qpsk", "bit_order": "planar", "planar_block": 100 });
    assert!(same(&run(&planar, order.clone()), &want));
    let report = validate(&one_node("symbol_map", "f32", order));
    assert_eq!(report.nodes[0].rate_out, Rate::hz(500_000).unwrap());
    // `symbol_demap` in the same order gives the bits back.
    let mut spec = one_node("symbol_map", "f32", dab_params::symbol_map());
    spec["nodes"]["back"] = json!({ "kind": "symbol_demap", "params": dab_params::symbol_demap() });
    spec["edges"] = json!([
        { "from": "in", "to": "n" }, { "from": "n", "to": "back" }, { "from": "back", "to": "out" }
    ]);
    let mut p = build(&spec);
    let x = hard_bits(2 * STEP_BITS, SEED + 8);
    let mut got = vec![0.0f32; 8192];
    let mut n = 0;
    for block in x.chunks(1000) {
        p.push("in", InputData::F32(block)).unwrap();
        n += p.read_stream("out", &mut got[n..]).unwrap();
    }
    assert_eq!(n, x.len());
    assert!(
        got[..n]
            .iter()
            .zip(&x)
            .all(|(s, b)| (*s > 0.0) == (*b > 0.0))
    );
}
