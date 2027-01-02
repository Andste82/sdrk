//! The kinds `inst_freq_fit`, `pulse_describe` and `eye_stats`: registration, the output
//! `packets`, the input types (`c32` only for the first two, `cq15` a `type_mismatch`; `f32`
//! only for `eye_stats`), the bounds of the records, the rejected parameters with their codes
//! and paths, and three flows that give the packets of the blocks wired by hand, whole and in 3
//! chunk plans (seed 4672): `source -> inst_freq_fit`, `source -> pulse_describe` and
//! `source -> quad_demod -> eye_stats`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::large_stack_frames,
    clippy::too_many_lines
)]

use num_complex::Complex64;
use sdrk_blocks::{
    Block, EyeStatsConfig, EyeStatsRealBlock, InstFreqFitBlock, InstFreqFitConfig, Packet,
    PortType, PulseDescribeBlock, PulseDescribeConfig, QuadDemodBlock, QuadDemodConfig,
};
use sdrk_kernels::{C32, Rate, Ratio};
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Pipeline, PortKind, Registry, VecStorage};
use sdrk_testkit::r#gen as signals;
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

const SEED: u64 = 4672;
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

/// Noise at -40 dBFS with tone and chirp pulses of 300 to 3000 samples at 20 dB, and a train
/// of 2-FSK at 125 kBd, 20 kHz deviation.
fn scene(n: usize) -> Vec<C32> {
    let mut rng = Pcg32::new(SEED, 1);
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    signals::noise(&mut x, &mut rng, 1e-4);
    let mut at = 10_000usize;
    let mut k = 0u32;
    while at + 4000 < n {
        let len = 300 + rng.below(2700) as usize;
        let mut p = vec![Complex64::new(0.0, 0.0); len];
        if k % 2 == 0 {
            signals::tone(&mut p, 0.01 * f64::from(k % 7), 0.1, 0.0, 0);
        } else {
            signals::chirp(&mut p, -0.1, 0.1, len as u64, 0.1, 0);
        }
        for (d, s) in x[at..].iter_mut().zip(&p) {
            *d += s;
        }
        at += len + 500 + rng.below(3000) as usize;
        k += 1;
    }
    let mut out = vec![C32::default(); n];
    signals::write_as(&x, &mut out);
    out
}

/// 2-FSK of 8 samples per symbol, deviation 0.02 cycles per sample, continuous phase.
fn fsk(n: usize) -> Vec<C32> {
    let mut rng = Pcg32::new(SEED, 2);
    let mut ph = 0.0f64;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let s = if rng.below(2) == 1 { 1.0 } else { -1.0 };
        for _ in 0..8 {
            ph += std::f64::consts::TAU * 0.02 * s;
            out.push(C32::new(0.5 * ph.cos() as f32, 0.5 * ph.sin() as f32));
        }
    }
    out.truncate(n);
    out
}

/// The packets of a packet block over `x` at once.
fn by_hand<I: sdrk_blocks::StreamElem, B: Block<In = I, Out = sdrk_blocks::Packets>>(
    b: &mut B,
    x: &[I],
) -> Vec<Packet> {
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
    assert_eq!(registry.descriptions().count(), 119);
    for (kind, ty, refused, kernels, params) in [
        (
            "inst_freq_fit",
            "c32",
            "cq15",
            &["differential_detect", "mag_sq", "fft"][..],
            json!({}),
        ),
        (
            "pulse_describe",
            "c32",
            "cq15",
            &["mag_sq", "moving_sum", "differential_detect", "fft"][..],
            json!({}),
        ),
        (
            "eye_stats",
            "f32",
            "q15",
            &[][..],
            json!({ "symbol_rate_hz": 125_000 }),
        ),
    ] {
        let f = registry.factory(kind).unwrap();
        assert_eq!(f.kernels(), kernels, "{kind}");
        assert_eq!(f.description().kind, kind);
        let p = build(&single(kind, ty, &params));
        assert_eq!(
            p.output_port("out").unwrap(),
            PortKind::Stream(PortType::Packets),
            "{kind}"
        );
        for other in [refused, if ty == "c32" { "f32" } else { "c32" }] {
            let report = validate(&single(kind, other, &params));
            assert_eq!(
                report.errors[0].code,
                DiagCode::TypeMismatch,
                "{kind} {other}"
            );
        }
    }
    // The bounds of the records.
    let rate = Rate::hz(RATE).unwrap();
    for (kind, ty, params, ratio) in [
        (
            "inst_freq_fit",
            "c32",
            json!({}),
            Ratio::new(2, 65_536).unwrap(),
        ),
        (
            "eye_stats",
            "f32",
            json!({ "symbol_rate_hz": 125_000 }),
            Ratio::new(1, 8192).unwrap(),
        ),
        (
            "pulse_describe",
            "c32",
            json!({}),
            Ratio::new(2, 17).unwrap(),
        ),
    ] {
        let report = validate(&single(kind, ty, &params));
        assert!(report.is_ok(), "{}", report.to_json());
        assert_eq!(
            report.nodes[0].rate_out,
            rate.scale(ratio).unwrap(),
            "{kind}"
        );
    }
    // eye_stats needs its symbol rate.
    let report = validate(&single("eye_stats", "f32", &json!({})));
    assert!(!report.is_ok());
}

#[test]
fn the_parameters_are_checked() {
    for (kind, params, code, path) in [
        (
            "inst_freq_fit",
            json!({ "points": 63 }),
            DiagCode::OutOfRange,
            "points",
        ),
        (
            "inst_freq_fit",
            json!({ "block": 0 }),
            DiagCode::OutOfRange,
            "block",
        ),
        (
            "inst_freq_fit",
            json!({ "points": 4096, "block": 2048 }),
            DiagCode::InvalidValue,
            "block",
        ),
        (
            "pulse_describe",
            json!({ "points": 8 }),
            DiagCode::OutOfRange,
            "points",
        ),
        (
            "pulse_describe",
            json!({ "edge_smooth": 65 }),
            DiagCode::OutOfRange,
            "edge_smooth",
        ),
        (
            "pulse_describe",
            json!({ "edge_span": 4 }),
            DiagCode::OutOfRange,
            "edge_span",
        ),
        (
            "pulse_describe",
            json!({ "threshold_db": 10, "hysteresis_db": 12 }),
            DiagCode::InvalidValue,
            "hysteresis_db",
        ),
        (
            "eye_stats",
            json!({ "symbol_rate_hz": 600_000 }),
            DiagCode::RateUnsupported,
            "symbol_rate_hz",
        ),
        (
            "eye_stats",
            json!({ "symbol_rate_hz": 125_000, "levels": 3 }),
            DiagCode::InvalidValue,
            "levels",
        ),
        (
            "eye_stats",
            json!({ "symbol_rate_hz": 125_000, "phase_bins": 4 }),
            DiagCode::OutOfRange,
            "phase_bins",
        ),
        (
            "eye_stats",
            json!({ "symbol_rate_hz": 100, "window": 65_536 }),
            DiagCode::InvalidValue,
            "window",
        ),
    ] {
        let ty = if kind == "eye_stats" { "f32" } else { "c32" };
        let report = validate(&single(kind, ty, &params));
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
    // The rate above 2^32 Hz (inst_freq_fit) and 2^32 - 1 Hz (pulse_describe).
    for (kind, ok) in [
        ("inst_freq_fit", 4_294_967_296u64),
        ("pulse_describe", 4_294_967_295),
    ] {
        let mut doc = single(kind, "c32", &json!({}));
        doc["inputs"]["in"]["rate_hz"] = json!(ok + 1);
        assert!(!validate(&doc).is_ok(), "{kind}");
        doc["inputs"]["in"]["rate_hz"] = json!(ok);
        assert!(
            validate(&doc).is_ok(),
            "{kind}: {}",
            validate(&doc).to_json()
        );
    }
}

#[test]
fn the_flows_equal_the_blocks() {
    let rate = Rate::hz(RATE).unwrap();
    let st = &mut VecStorage;
    let x = scene(120_000);
    // source -> inst_freq_fit
    let c = InstFreqFitConfig {
        points: 256,
        block: 16,
    };
    let want = by_hand(&mut InstFreqFitBlock::new(&c, rate, st).unwrap(), &x);
    assert_eq!(want.len(), 2 * (120_000 / 4096));
    check_flow(
        &single(
            "inst_freq_fit",
            "c32",
            &json!({ "points": 256, "block": 16 }),
        ),
        &x,
        &want,
        "inst_freq_fit",
    );
    // source -> pulse_describe
    let c = PulseDescribeConfig {
        noise_window_s: 0.005,
        points: 64,
        ..PulseDescribeConfig::default()
    };
    let want = by_hand(&mut PulseDescribeBlock::new(&c, rate, st).unwrap(), &x);
    let pulses = want
        .iter()
        .filter(|p| p.data().starts_with(b"{\"type\":\"pulse\""))
        .count();
    assert!(pulses >= 20, "{pulses}");
    check_flow(
        &single(
            "pulse_describe",
            "c32",
            &json!({ "noise_window_s": 0.005, "points": 64 }),
        ),
        &x,
        &want,
        "pulse_describe",
    );
    // source -> quad_demod -> eye_stats
    let x = fsk(8 * 256 * 4 + 100);
    let mut fm =
        QuadDemodBlock::<C32, VecStorage>::new(&QuadDemodConfig::default(), rate, st).unwrap();
    let mut f = vec![0.0f32; x.len()];
    assert_eq!(fm.process(&x, &mut f).unwrap().produced, x.len());
    let c = EyeStatsConfig {
        symbol_rate_hz: 125_000.0,
        window: 256,
        ..EyeStatsConfig::default()
    };
    let want = by_hand(&mut EyeStatsRealBlock::new(&c, rate, st).unwrap(), &f);
    assert_eq!(want.len(), 4);
    let doc = json!({
        "sdrk": 1, "name": "eye", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "in": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "fm": { "kind": "quad_demod" },
            "eye": { "kind": "eye_stats", "params": { "symbol_rate_hz": 125_000, "window": 256 } }
        },
        "edges": [
            { "from": "in", "to": "fm" },
            { "from": "fm", "to": "eye" },
            { "from": "eye", "to": "out" }
        ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    });
    check_flow(&doc, &x, &want, "quad_demod -> eye_stats");
    let v: Value = serde_json::from_slice(want[1].data()).unwrap();
    assert_eq!(v["type"], "eye");
    assert!(v["open"].as_f64().unwrap() > 0.5, "{v}");
}
