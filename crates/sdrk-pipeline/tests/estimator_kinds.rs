//! The kinds `symbol_rate_estimate`, `carrier_estimate`, `constellation_stats` and
//! `snr_estimate` with `blind`: registration, the output `packets` (of `snr_estimate` only with
//! `blind`), `c32` only (`cq15` is `type_mismatch`), the bound of the records, a lane input of
//! `constellation_stats`, the
//! rejected parameters with their codes and paths, and five flows that give the packets of the
//! blocks wired by hand, whole and in 3 chunk plans (seed 4651): `source -> symbol_rate_estimate`,
//! `source -> carrier_estimate`, `source -> snr_estimate (blind)`,
//! `source -> symbol_sync -> costas -> constellation_stats` and
//! `source -> to_lanes -> fft -> constellation_stats`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::large_stack_frames,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use num_complex::Complex64;
use sdrk_blocks::{
    Block, CarrierEstimateBlock, CarrierEstimateConfig, ConstellationStatsBlock,
    ConstellationStatsConfig, ConstellationStatsLanesBlock, CostasBlock, CostasConfig,
    CostasConstellation, FftBlock, FftConfig, LanesMut, LanesRef, Packet, PortType,
    SnrEstimateBlindBlock, SnrEstimateConfig, SnrEstimateConstellation, SymbolMapConstellation,
    SymbolRateEstimateBlock, SymbolRateEstimateConfig, SymbolSyncBlock, SymbolSyncConfig,
    ToLanesBlock, ToLanesConfig,
};
use sdrk_kernels::{C32, Rate};
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Pipeline, PortKind, Registry, VecStorage};
use sdrk_testkit::r#gen::{Psk, PskTest};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

const SEED: u64 = 4651;
const RATE: u64 = 1_000_000;

fn build(doc: &Value) -> Pipeline {
    Registry::standard()
        .build_json(&doc.to_string(), &BuildOptions::default())
        .unwrap_or_else(|e| panic!("{e}"))
}

fn validate(doc: &Value) -> sdrk_pipeline::Report {
    Registry::standard().validate_json(&doc.to_string(), &BuildOptions::default())
}

/// A one-node flow of `kind` on an input of `ty` with a packet output.
fn single(kind: &str, ty: &str, params: &Value) -> Value {
    json!({
        "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "in": { "type": ty, "rate_hz": RATE } },
        "nodes": { "n": { "kind": kind, "params": params } },
        "edges": [ { "from": "in", "to": "n" }, { "from": "n", "to": "out" } ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    })
}

/// QPSK with a raised-cosine pulse of roll-off 0.35 at `sps` samples per symbol, amplitude
/// 0.3, with a little noise and the frequency offset `offset` in cycles per sample.
fn qpsk(n: usize, sps: f64, offset: f64, seed: u64) -> Vec<C32> {
    let g = PskTest::new(Psk::Qpsk, sps, 0.35);
    let mut rng = Pcg32::new(seed, 3);
    let bits: Vec<u8> = (0..2 * (n as f64 / sps) as usize + 64)
        .map(|_| (rng.next_u32() & 1) as u8)
        .collect();
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    g.generate(&bits, 0, &mut x);
    x.iter()
        .enumerate()
        .map(|(i, v)| {
            let p = std::f64::consts::TAU * offset * i as f64;
            let z = v * Complex64::new(p.cos(), p.sin()) * 0.3
                + Complex64::new(rng.normal(), rng.normal()) * 0.01;
            C32::new(z.re as f32, z.im as f32)
        })
        .collect()
}

/// The packets of a stream block over `x` at once.
fn by_hand<B: Block<In = C32, Out = sdrk_blocks::Packets>>(b: &mut B, x: &[C32]) -> Vec<Packet> {
    let mut out = Vec::new();
    let mut room = vec![Packet::default(); 256];
    let mut rest = x;
    loop {
        let p = b.process(rest, &mut room).unwrap();
        out.extend_from_slice(&room[..p.produced]);
        rest = &rest[p.consumed..];
        if rest.is_empty() && p.produced == 0 {
            break;
        }
    }
    out
}

/// The packets of the flow `doc` over `x`, pushed in the pieces of `plan` (4096 for `None`)
/// and read into a room of 7 packets.
fn through(doc: &Value, x: &[C32], plan: Option<ChunkPlan>) -> Vec<Packet> {
    let mut p = build(doc);
    let mut got = Vec::new();
    let mut room = [Packet::default(); 7];
    let mut pos = 0;
    let mut sizes = plan.map(|c| c.sizes());
    while pos < x.len() {
        let n = sizes
            .as_mut()
            .map_or(4096, |s| s.next().unwrap())
            .min(x.len() - pos);
        p.push("in", InputData::C32(&x[pos..pos + n])).unwrap();
        pos += n;
        loop {
            let k = p.read_packets("out", &mut room).unwrap();
            got.extend_from_slice(&room[..k]);
            if k < room.len() {
                break;
            }
        }
    }
    assert_eq!(p.dropped("out").unwrap(), 0);
    got
}

/// The flow gives `want`, whole and in three chunk plans.
fn check_flow(doc: &Value, x: &[C32], want: &[Packet], what: &str) {
    assert!(!want.is_empty(), "{what}");
    assert_eq!(through(doc, x, None), want, "{what}");
    for (i, max) in [1usize, 700, 4096].into_iter().enumerate() {
        let plan = ChunkPlan::new(SEED + i as u64, max);
        assert_eq!(through(doc, x, Some(plan)), want, "{what}: plan {max}");
    }
}

#[test]
fn the_kinds_are_registered_with_packet_outputs() {
    let registry = Registry::standard();
    assert_eq!(registry.descriptions().count(), 120);
    for (kind, kernels, params) in [
        (
            "symbol_rate_estimate",
            &["mag_sq", "differential_detect", "fft"][..],
            json!({}),
        ),
        ("carrier_estimate", &["fft", "mag_sq"][..], json!({})),
        ("constellation_stats", &[][..], json!({})),
        ("snr_estimate", &[][..], json!({ "constellation": "blind" })),
    ] {
        let f = registry.factory(kind).unwrap();
        assert_eq!(f.kernels(), kernels, "{kind}");
        assert_eq!(f.description().kind, kind);
        let p = build(&single(kind, "c32", &params));
        assert_eq!(
            p.output_port("out").unwrap(),
            PortKind::Stream(PortType::Packets),
            "{kind}"
        );
        // cq15 is a type mismatch
        let report = validate(&single(kind, "cq15", &params));
        assert_eq!(report.errors[0].code, DiagCode::TypeMismatch, "{kind}");
    }
    // snr_estimate passes c32 with a grid constellation
    let doc = json!({
        "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "in": { "type": "c32", "rate_hz": RATE } },
        "nodes": { "n": { "kind": "snr_estimate", "params": { "constellation": "qpsk" } } },
        "edges": [ { "from": "in", "to": "n" }, { "from": "n", "to": "out" } ],
        "outputs": { "out": { "type": "stream" } }
    });
    assert_eq!(
        build(&doc).output_port("out").unwrap(),
        PortKind::Stream(PortType::C32)
    );
    // the bound of the records
    let report = validate(&single("symbol_rate_estimate", "c32", &json!({})));
    assert!(report.is_ok(), "{}", report.to_json());
    let node = &report.nodes[0];
    assert_eq!(
        node.rate_out,
        Rate::hz(RATE)
            .unwrap()
            .scale(sdrk_kernels::Ratio::new(17, 65_536).unwrap())
            .unwrap()
    );
}

#[test]
fn the_parameters_are_checked() {
    for (kind, params, code, path) in [
        (
            "symbol_rate_estimate",
            json!({ "fft_size": 1000 }),
            DiagCode::InvalidValue,
            "fft_size",
        ),
        (
            "symbol_rate_estimate",
            json!({ "fft_size": 32 }),
            DiagCode::OutOfRange,
            "fft_size",
        ),
        (
            "symbol_rate_estimate",
            json!({ "averages": 4097 }),
            DiagCode::OutOfRange,
            "averages",
        ),
        (
            "symbol_rate_estimate",
            json!({ "nonlinearity": "square" }),
            DiagCode::InvalidValue,
            "nonlinearity",
        ),
        (
            "symbol_rate_estimate",
            json!({ "nonlinearity": "delay_product", "fft_size": 64, "lag": 64 }),
            DiagCode::InvalidValue,
            "lag",
        ),
        (
            "symbol_rate_estimate",
            json!({ "min_rate_hz": 100_000, "max_rate_hz": 101_000 }),
            DiagCode::InvalidValue,
            "min_rate_hz",
        ),
        (
            "symbol_rate_estimate",
            json!({ "max_lines": 17 }),
            DiagCode::OutOfRange,
            "max_lines",
        ),
        (
            "carrier_estimate",
            json!({ "power": 3 }),
            DiagCode::InvalidValue,
            "power",
        ),
        (
            "carrier_estimate",
            json!({ "tone_hz": 1000 }),
            DiagCode::InvalidValue,
            "tone_hz",
        ),
        (
            "carrier_estimate",
            json!({ "min_strength_db": 0.5 }),
            DiagCode::OutOfRange,
            "min_strength_db",
        ),
        (
            "constellation_stats",
            json!({ "window": 63 }),
            DiagCode::OutOfRange,
            "window",
        ),
        (
            "constellation_stats",
            json!({ "constellation": "qam4" }),
            DiagCode::InvalidValue,
            "constellation",
        ),
        (
            "constellation_stats",
            json!({ "max_clusters": 65 }),
            DiagCode::OutOfRange,
            "max_clusters",
        ),
        (
            "snr_estimate",
            json!({ "constellation": "bpsk" }),
            DiagCode::InvalidValue,
            "constellation",
        ),
        (
            "snr_estimate",
            json!({ "constellation": "8psk" }),
            DiagCode::InvalidValue,
            "constellation",
        ),
        (
            "snr_estimate",
            json!({ "constellation": "blind", "window": 63 }),
            DiagCode::OutOfRange,
            "window",
        ),
    ] {
        let report = validate(&single(kind, "c32", &params));
        let e = report
            .errors
            .first()
            .unwrap_or_else(|| panic!("{kind} {params}: no error"));
        assert_eq!(e.code, code, "{kind} {params}: {}", report.to_json());
        assert!(
            e.path.starts_with("nodes.n.params."),
            "{kind} {params}: {}",
            e.path
        );
        assert!(e.path.ends_with(path), "{kind} {params}: {}", e.path);
    }
    // the rate above 2^32 Hz
    for (kind, params) in [
        ("symbol_rate_estimate", json!({})),
        ("carrier_estimate", json!({})),
        ("constellation_stats", json!({})),
        ("snr_estimate", json!({ "constellation": "blind" })),
    ] {
        let mut doc = single(kind, "c32", &params);
        doc["inputs"]["in"]["rate_hz"] = json!(4_294_967_297u64);
        assert!(!validate(&doc).is_ok(), "{kind}");
        doc["inputs"]["in"]["rate_hz"] = json!(4_294_967_296u64);
        assert!(
            validate(&doc).is_ok(),
            "{kind}: {}",
            validate(&doc).to_json()
        );
    }
}

#[test]
fn symbol_rate_carrier_and_blind_flows_equal_the_blocks() {
    let x = qpsk(256 * 4 * 5 + 300, 7.3, 0.012, SEED);
    let rate = Rate::hz(RATE).unwrap();
    let st = &mut VecStorage;
    let c = SymbolRateEstimateConfig {
        fft_size: 256,
        averages: 4,
        ..SymbolRateEstimateConfig::default()
    };
    let want = by_hand(&mut SymbolRateEstimateBlock::new(&c, rate, st).unwrap(), &x);
    check_flow(
        &single(
            "symbol_rate_estimate",
            "c32",
            &json!({ "fft_size": 256, "averages": 4 }),
        ),
        &x,
        &want,
        "symbol_rate_estimate",
    );
    let c = CarrierEstimateConfig {
        fft_size: 256,
        averages: 4,
        ..CarrierEstimateConfig::default()
    };
    let want = by_hand(&mut CarrierEstimateBlock::new(&c, rate, st).unwrap(), &x);
    check_flow(
        &single(
            "carrier_estimate",
            "c32",
            &json!({ "fft_size": 256, "averages": 4 }),
        ),
        &x,
        &want,
        "carrier_estimate",
    );
    let c = SnrEstimateConfig {
        constellation: SnrEstimateConstellation::Blind,
        window: 512,
    };
    let want = by_hand(&mut SnrEstimateBlindBlock::new(&c, rate, st).unwrap(), &x);
    check_flow(
        &single(
            "snr_estimate",
            "c32",
            &json!({ "constellation": "blind", "window": 512 }),
        ),
        &x,
        &want,
        "snr_estimate blind",
    );
}

#[test]
fn a_flow_behind_symbol_sync_and_costas_equals_the_blocks() {
    let rate = Rate::hz(RATE).unwrap();
    let x = qpsk(64 * 4 * 12, 4.0, 0.0004, SEED + 1);
    let st = &mut VecStorage;
    let sync = SymbolSyncConfig {
        symbol_rate_hz: 250_000.0,
        ..SymbolSyncConfig::default()
    };
    let mut s = SymbolSyncBlock::<C32, _>::new(&sync, rate, st).unwrap();
    let mut symbols = vec![C32::default(); x.len()];
    let n = s.process(&x, &mut symbols).unwrap().produced;
    let costas = CostasConfig {
        constellation: CostasConstellation::Qpsk,
        ..CostasConfig::default()
    };
    let srate = Rate::hz(250_000).unwrap();
    let mut c = CostasBlock::new(&costas, srate, st).unwrap();
    let mut locked = vec![C32::default(); n];
    c.process(&symbols[..n], &mut locked).unwrap();
    let cs = ConstellationStatsConfig {
        constellation: SymbolMapConstellation::Qpsk,
        window: 256,
        ..ConstellationStatsConfig::default()
    };
    let want = by_hand(
        &mut ConstellationStatsBlock::new(&cs, srate, st).unwrap(),
        &locked,
    );
    let doc = json!({
        "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "in": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "sync": { "kind": "symbol_sync", "params": { "symbol_rate_hz": 250_000 } },
            "costas": { "kind": "costas", "params": { "constellation": "qpsk" } },
            "stats": { "kind": "constellation_stats", "params": { "constellation": "qpsk", "window": 256 } }
        },
        "edges": [
            { "from": "in", "to": "sync" },
            { "from": "sync", "to": "costas" },
            { "from": "costas", "to": "stats" },
            { "from": "stats", "to": "out" }
        ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    });
    check_flow(
        &doc,
        &x,
        &want,
        "symbol_sync -> costas -> constellation_stats",
    );
}

#[test]
fn a_flow_behind_to_lanes_and_fft_equals_the_blocks() {
    let n = 64;
    let x = qpsk(80 * 64 * 5 + 50, 3.3, 0.0, SEED + 2);
    let st = &mut VecStorage;
    let cut = ToLanesConfig {
        fft_size: n,
        guard_len: 16,
        window_offset: -4,
        ..ToLanesConfig::default()
    };
    let steps = x.len() / 80 + 1;
    let mut a = vec![C32::default(); steps * n];
    let mut a_tags = vec![0; steps];
    let steps = ToLanesBlock::new(&cut, st)
        .unwrap()
        .process(&x, LanesMut::new(&mut a, &mut a_tags, n).unwrap())
        .unwrap()
        .produced;
    let mut b = vec![C32::default(); steps * n];
    let mut b_tags = vec![0; steps];
    FftBlock::new(&FftConfig::default(), n, st)
        .unwrap()
        .process(
            LanesRef::new(&a[..steps * n], &a_tags[..steps], n).unwrap(),
            LanesMut::new(&mut b, &mut b_tags, n).unwrap(),
        )
        .unwrap();
    let cs = ConstellationStatsConfig {
        constellation: SymbolMapConstellation::Qpsk,
        window: 64,
        blind_phase: true,
        group_lanes: 16,
        lane_records: true,
        min_lane_db: 30.0,
        ..ConstellationStatsConfig::default()
    };
    let mut block = ConstellationStatsLanesBlock::new(&cs, n, st).unwrap();
    let mut want = Vec::new();
    let mut room = vec![Packet::default(); 256];
    let mut at = 0;
    loop {
        let p = block
            .process(
                LanesRef::new(&b[at * n..steps * n], &b_tags[at..steps], n).unwrap(),
                &mut room,
            )
            .unwrap();
        want.extend_from_slice(&room[..p.produced]);
        at += p.consumed;
        if at == steps && p.produced == 0 {
            break;
        }
    }
    // A window ends with 64 lane and 4 group records at once; the packet buffer of the node
    // holds the records of `max_chunk` input samples at the mean rate plus 4 (68 from 4819
    // samples on), and the runner calls a node only with input, so a smaller `max_chunk` holds
    // the rest of the last window back until the next push.
    let doc = json!({
        "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 8192 },
        "inputs": { "in": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "cut": { "kind": "to_lanes", "params": { "fft_size": 64, "guard_len": 16, "window_offset": -4 } },
            "fft": { "kind": "fft" },
            "stats": { "kind": "constellation_stats", "params": {
                "constellation": "qpsk", "window": 64, "blind_phase": true, "group_lanes": 16,
                "lane_records": true, "min_lane_db": 30 } }
        },
        "edges": [
            { "from": "in", "to": "cut" },
            { "from": "cut", "to": "fft" },
            { "from": "fft", "to": "stats" },
            { "from": "stats", "to": "out" }
        ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    });
    let report = validate(&doc);
    assert!(report.is_ok(), "{}", report.to_json());
    let node = report.nodes.iter().find(|n| n.name == "stats").unwrap();
    assert_eq!(node.kind, "constellation_stats");
    check_flow(&doc, &x, &want, "to_lanes -> fft -> constellation_stats");
}
