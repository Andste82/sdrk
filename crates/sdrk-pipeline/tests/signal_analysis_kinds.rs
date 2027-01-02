//! The kinds `rolloff_estimate`, `cumulants`, `modulation_estimate` and `cyclic_spectrum`:
//! registration, the output `packets`, `c32` only (`cq15` is `type_mismatch`), the block each
//! builds (`CumulantsLanesBlock` for a lane input, `CyclicSpectrumLagBlock` for `method: lag`),
//! rejected parameters with their codes and paths, and flows that give the packets of the
//! blocks wired by hand, whole and in 3 chunk plans (seed 4661): `source -> rolloff_estimate`,
//! `source -> symbol_sync -> cumulants`, `source -> to_lanes -> fft -> cumulants`,
//! `source -> modulation_estimate` and `source -> cyclic_spectrum` with both methods.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::large_stack_frames,
    clippy::too_many_lines
)]

use num_complex::Complex64;
use sdrk_blocks::{
    Block, CumulantsBlock, CumulantsConfig, CumulantsLanesBlock, CumulantsNoise,
    CyclicSpectrumBlock, CyclicSpectrumConfig, CyclicSpectrumLagBlock, CyclicSpectrumMethod,
    FftBlock, FftConfig, LanesMut, LanesRef, ModulationEstimateBlock, ModulationEstimateConfig,
    Packet, PortType, RolloffEstimateBlock, RolloffEstimateConfig, SymbolSyncBlock,
    SymbolSyncConfig, ToLanesBlock, ToLanesConfig,
};
use sdrk_kernels::{C32, Rate};
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Pipeline, PortKind, Registry, VecStorage};
use sdrk_testkit::r#gen::{Psk, PskTest, Pulse};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

const SEED: u64 = 4661;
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

/// QPSK with a root-raised-cosine pulse of roll-off 0.35 at `sps` samples per symbol,
/// amplitude 0.3, with a little noise.
fn qpsk(n: usize, sps: f64, seed: u64) -> Vec<C32> {
    let mut g = PskTest::new(Psk::Qpsk, sps, 0.35);
    g.pulse = Pulse::RootRaisedCosine;
    let mut rng = Pcg32::new(seed, 3);
    let bits: Vec<u8> = (0..2 * (n as f64 / sps) as usize + 64)
        .map(|_| (rng.next_u32() & 1) as u8)
        .collect();
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    g.generate(&bits, 0, &mut x);
    x.iter()
        .map(|v| {
            let z = v * 0.3 + Complex64::new(rng.normal(), rng.normal()) * 0.01;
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

fn rate() -> Rate {
    Rate::hz(RATE).unwrap()
}

#[test]
fn the_kinds_are_registered_with_packet_outputs() {
    let registry = Registry::standard();
    assert_eq!(registry.descriptions().count(), 120);
    for (kind, kernels, params) in [
        (
            "rolloff_estimate",
            &["fft"][..],
            json!({ "symbol_rate_hz": 100_000 }),
        ),
        ("cumulants", &[][..], json!({})),
        (
            "modulation_estimate",
            &["mag_sq", "differential_detect", "fft", "fir", "symbol_sync"][..],
            json!({ "symbol_rate_hz": 100_000 }),
        ),
        (
            "cyclic_spectrum",
            &["fft", "differential_detect"][..],
            json!({}),
        ),
        (
            "cyclic_spectrum",
            &["fft", "differential_detect"][..],
            json!({ "method": "lag" }),
        ),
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
        let report = validate(&single(kind, "cq15", &params));
        assert_eq!(report.errors[0].code, DiagCode::TypeMismatch, "{kind}");
    }
}

#[test]
fn each_kind_builds_its_block() {
    // cyclic_spectrum: the memory of the block the method picks (the flows differ only in it).
    let fam_bytes =
        CyclicSpectrumBlock::<VecStorage>::storage_bytes(&CyclicSpectrumConfig::default(), rate())
            .unwrap();
    let lag_bytes = CyclicSpectrumLagBlock::<VecStorage>::storage_bytes(
        &CyclicSpectrumConfig {
            method: CyclicSpectrumMethod::Lag,
            ..CyclicSpectrumConfig::default()
        },
        rate(),
    )
    .unwrap();
    let fam = validate(&single("cyclic_spectrum", "c32", &json!({ "method": "fam" })));
    let lag = validate(&single("cyclic_spectrum", "c32", &json!({ "method": "lag" })));
    assert!(fam.is_ok() && lag.is_ok(), "{}", lag.to_json());
    assert!(fam.memory_bytes >= fam_bytes);
    assert_eq!(
        lag.memory_bytes as i64 - fam.memory_bytes as i64,
        lag_bytes as i64 - fam_bytes as i64
    );
    // cumulants: the lane block behind lanes of 64 (inactive_lanes only there), the stream
    // block on c32.
    let doc = json!({
        "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "in": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "cut": { "kind": "to_lanes", "params": { "fft_size": 64, "guard_len": 16 } },
            "fft": { "kind": "fft" },
            "cum": { "kind": "cumulants", "params": { "window": 256, "noise": "inactive_lanes" } }
        },
        "edges": [
            { "from": "in", "to": "cut" },
            { "from": "cut", "to": "fft" },
            { "from": "fft", "to": "cum" },
            { "from": "cum", "to": "out" }
        ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    });
    let report = validate(&doc);
    assert!(report.is_ok(), "{}", report.to_json());
    let node = report.nodes.iter().find(|n| n.name == "cum").unwrap();
    assert_eq!(node.lanes, Some(64));
    let report = validate(&single("cumulants", "c32", &json!({})));
    assert!(
        report.memory_bytes
            >= CumulantsBlock::<VecStorage>::storage_bytes(&CumulantsConfig::default(), rate())
                .unwrap()
    );
}

#[test]
fn the_parameters_are_checked() {
    for (kind, params, code, path) in [
        (
            "rolloff_estimate",
            json!({ "symbol_rate_hz": 100_000, "fft_size": 1000 }),
            DiagCode::InvalidValue,
            "fft_size",
        ),
        (
            "rolloff_estimate",
            json!({ "symbol_rate_hz": 900_000 }),
            DiagCode::OutOfRange,
            "symbol_rate_hz",
        ),
        (
            "cumulants",
            json!({ "noise": "inactive_lanes" }),
            DiagCode::InvalidValue,
            "noise",
        ),
        (
            "cumulants",
            json!({ "window": 32 }),
            DiagCode::OutOfRange,
            "window",
        ),
        (
            "modulation_estimate",
            json!({ "symbol_rate_hz": 10_000 }),
            DiagCode::OutOfRange,
            "window",
        ),
        (
            "modulation_estimate",
            json!({ "fft_size": 3000 }),
            DiagCode::InvalidValue,
            "fft_size",
        ),
        (
            "cyclic_spectrum",
            json!({ "method": "lag", "averages": 4, "cycle_fft_size": 32_768 }),
            DiagCode::OutOfRange,
            "cycle_fft_size",
        ),
        (
            "cyclic_spectrum",
            json!({ "channels": 48 }),
            DiagCode::InvalidValue,
            "channels",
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
}

#[test]
fn stream_flows_equal_the_blocks() {
    let st = &mut VecStorage;
    // source -> rolloff_estimate
    let c = RolloffEstimateConfig {
        symbol_rate_hz: 100_000.0,
        fft_size: 1024,
        averages: 4,
        ..RolloffEstimateConfig::default()
    };
    let x = qpsk(3 * 4096 + 100, 10.0, SEED);
    let want = by_hand(&mut RolloffEstimateBlock::new(&c, rate(), st).unwrap(), &x);
    let doc = single(
        "rolloff_estimate",
        "c32",
        &json!({ "symbol_rate_hz": 100_000, "fft_size": 1024, "averages": 4 }),
    );
    check_flow(&doc, &x, &want, "rolloff_estimate");
    // source -> modulation_estimate
    let c = ModulationEstimateConfig {
        symbol_rate_hz: 100_000.0,
        window: 16_384,
        fft_size: 1024,
        ..ModulationEstimateConfig::default()
    };
    let x = qpsk(3 * 16_384 + 100, 10.0, SEED + 1);
    let want = by_hand(&mut ModulationEstimateBlock::new(&c, rate(), st).unwrap(), &x);
    let doc = single(
        "modulation_estimate",
        "c32",
        &json!({ "symbol_rate_hz": 100_000, "window": 16_384, "fft_size": 1024 }),
    );
    check_flow(&doc, &x, &want, "modulation_estimate");
    // source -> cyclic_spectrum, both methods
    let fam = CyclicSpectrumConfig {
        channels: 16,
        hops: 64,
        blocks: 3,
        ..CyclicSpectrumConfig::default()
    };
    let x = qpsk(4 * 3 * 64 * 4 + 100, 5.0, SEED + 2);
    let want = by_hand(&mut CyclicSpectrumBlock::new(&fam, rate(), st).unwrap(), &x);
    let doc = single(
        "cyclic_spectrum",
        "c32",
        &json!({ "channels": 16, "hops": 64, "blocks": 3 }),
    );
    check_flow(&doc, &x, &want, "cyclic_spectrum fam");
    let lag = CyclicSpectrumConfig {
        method: CyclicSpectrumMethod::Lag,
        max_lag: 256,
        averages: 5,
        cycle_fft_size: 1024,
        min_lag: 8,
        ..CyclicSpectrumConfig::default()
    };
    let x = qpsk(4 * 5 * 256 + 100, 5.0, SEED + 3);
    let want = by_hand(&mut CyclicSpectrumLagBlock::new(&lag, rate(), st).unwrap(), &x);
    let doc = single(
        "cyclic_spectrum",
        "c32",
        &json!({ "method": "lag", "max_lag": 256, "averages": 5, "cycle_fft_size": 1024, "min_lag": 8 }),
    );
    check_flow(&doc, &x, &want, "cyclic_spectrum lag");
}

#[test]
fn a_flow_behind_symbol_sync_equals_the_blocks() {
    let st = &mut VecStorage;
    let x = qpsk(64 * 4 * 24, 4.0, SEED + 4);
    let sync = SymbolSyncConfig {
        symbol_rate_hz: 250_000.0,
        ..SymbolSyncConfig::default()
    };
    let mut s = SymbolSyncBlock::<C32, _>::new(&sync, rate(), st).unwrap();
    let mut symbols = vec![C32::default(); x.len()];
    let n = s.process(&x, &mut symbols).unwrap().produced;
    let c = CumulantsConfig {
        window: 256,
        noise: CumulantsNoise::None,
        ..CumulantsConfig::default()
    };
    let srate = Rate::hz(250_000).unwrap();
    let want = by_hand(
        &mut CumulantsBlock::new(&c, srate, st).unwrap(),
        &symbols[..n],
    );
    let doc = json!({
        "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "in": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "sync": { "kind": "symbol_sync", "params": { "symbol_rate_hz": 250_000 } },
            "cum": { "kind": "cumulants", "params": { "window": 256, "noise": "none" } }
        },
        "edges": [
            { "from": "in", "to": "sync" },
            { "from": "sync", "to": "cum" },
            { "from": "cum", "to": "out" }
        ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    });
    check_flow(&doc, &x, &want, "symbol_sync -> cumulants");
}

#[test]
fn a_flow_behind_to_lanes_and_fft_equals_the_blocks() {
    let n = 64;
    let x = qpsk(80 * 256 * 3 + 50, 3.3, SEED + 5);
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
    let c = CumulantsConfig {
        window: 256,
        noise: CumulantsNoise::InactiveLanes,
        group_lanes: 16,
        lane_records: true,
        ..CumulantsConfig::default()
    };
    let mut block = CumulantsLanesBlock::new(&c, n, st).unwrap();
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
    let doc = json!({
        "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 32_768 },
        "inputs": { "in": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "cut": { "kind": "to_lanes", "params": { "fft_size": 64, "guard_len": 16, "window_offset": -4 } },
            "fft": { "kind": "fft" },
            "cum": { "kind": "cumulants", "params": {
                "window": 256, "noise": "inactive_lanes", "group_lanes": 16, "lane_records": true } }
        },
        "edges": [
            { "from": "in", "to": "cut" },
            { "from": "cut", "to": "fft" },
            { "from": "fft", "to": "cum" },
            { "from": "cum", "to": "out" }
        ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    });
    check_flow(&doc, &x, &want, "to_lanes -> fft -> cumulants");
}
