//! The kinds `noise_floor` and `emission_detect` in flows: registered with frame input, the flow
//! `spectrum` -> `noise_floor` and `spectrum` -> `emission_detect` against the blocks wired by
//! hand in 20 chunk plans (the packets carry the index of the first sample of their frame), a
//! frame stream behind `spectrum_reduce`, and the frame length checked at their input.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::large_stack_frames,
    clippy::cast_possible_truncation
)]

mod common;

use num_complex::Complex64;
use sdrk_blocks::{
    Block, EmissionDetectBlock, EmissionDetectConfig, FrameIn, FrameMeta, FrameOut,
    NoiseFloorBlock, NoiseFloorConfig, Packet, SpectrumBlock, SpectrumConfig,
};
use sdrk_kernels::{C32, ComplexSample, Rate};
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Pipeline, PortKind, Registry, VecStorage};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

use common::bits;

const RATE: u64 = 2_400_000;

fn build(doc: &Value) -> Pipeline {
    Registry::standard()
        .build_json(&doc.to_string(), &BuildOptions::default())
        .unwrap_or_else(|e| panic!("{e}"))
}

/// `iq` -> `fft` (`spectrum`, 256 points) -> `floor` -> `floors`, and `fft` -> `det` ->
/// `records`.
fn flow() -> Value {
    json!({
        "sdrk": 1, "name": "measure", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "iq": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "fft": { "kind": "spectrum", "params": { "fft_size": 256, "interval_samples": 192, "averaging": 2 } },
            "floor": { "kind": "noise_floor", "params": { "fft_size": 256, "time_frames": 8 } },
            "det": { "kind": "emission_detect", "params": { "fft_size": 256, "time_frames": 8, "max_emissions": 5 } }
        },
        "edges": [
            { "from": "iq", "to": "fft" },
            { "from": "fft", "to": "floor" },
            { "from": "fft", "to": "det" },
            { "from": "floor", "to": "floors" },
            { "from": "det", "to": "records" }
        ],
        "outputs": {
            "floors": { "type": "frames", "queue": 64 },
            "records": { "type": "packets", "queue": 512 }
        }
    })
}

fn signal<T: ComplexSample>(n: usize, seed: u64) -> Vec<T> {
    let mut rng = Pcg32::new(seed, 3);
    (0..n)
        .map(|i| {
            let t = i as f64;
            let a = std::f64::consts::TAU * 0.11 * t;
            let b = std::f64::consts::TAU * -0.27 * t;
            T::from_c64_round(Complex64::new(
                0.3 * a.cos() + 0.05 * b.cos() + 0.01 * rng.normal(),
                0.3 * a.sin() + 0.05 * b.sin() + 0.01 * rng.normal(),
            ))
        })
        .collect()
}

/// The flow wired by hand: the floors and the packets.
fn by_hand(input: &[C32]) -> (Vec<(Vec<f32>, FrameMeta)>, Vec<Packet>) {
    let rate = Rate::hz(RATE).unwrap();
    let cfg = SpectrumConfig {
        fft_size: 256,
        averaging: 2,
        interval_samples: Some(192),
        ..SpectrumConfig::default()
    };
    let mut spectrum = SpectrumBlock::<C32, _>::new(&cfg, rate, &mut VecStorage).unwrap();
    let fcfg = NoiseFloorConfig {
        fft_size: 256,
        time_frames: 8,
        ..NoiseFloorConfig::default()
    };
    let mut floor = NoiseFloorBlock::new(&fcfg, rate, &mut VecStorage).unwrap();
    let dcfg = EmissionDetectConfig {
        floor: fcfg,
        max_emissions: 5,
        ..EmissionDetectConfig::default()
    };
    let mut det = EmissionDetectBlock::new(&dcfg, rate, &mut VecStorage).unwrap();
    let (mut floors, mut packets) = (Vec::new(), Vec::new());
    let mut frame = vec![0.0f32; 256];
    let mut rest = input;
    while !rest.is_empty() {
        let mut meta = None;
        let p = spectrum
            .process(
                rest,
                FrameOut {
                    values: &mut frame,
                    meta: &mut meta,
                },
            )
            .unwrap();
        rest = &rest[p.consumed..];
        let Some(m) = meta else { continue };
        let mut y = vec![0.0f32; 256];
        let mut m1 = None;
        floor
            .process(
                FrameIn {
                    values: &frame,
                    meta: m,
                },
                FrameOut {
                    values: &mut y,
                    meta: &mut m1,
                },
            )
            .unwrap();
        floors.push((y, m1.unwrap()));
        let mut out = [Packet::default(); 8];
        let p = det
            .process(
                FrameIn {
                    values: &frame,
                    meta: m,
                },
                &mut out,
            )
            .unwrap();
        assert_eq!(p.consumed, 1);
        packets.extend_from_slice(&out[..p.produced]);
    }
    (floors, packets)
}

#[test]
fn the_kinds_are_registered_and_take_frames() {
    let registry = Registry::standard();
    for kind in ["noise_floor", "emission_detect"] {
        let f = registry.factory(kind).unwrap();
        assert!(f.kernels().is_empty(), "{kind}");
        assert_eq!(f.description().kind, kind);
    }
    let p = build(&flow());
    assert_eq!(
        p.output_port("floors").unwrap(),
        PortKind::Frames { len: 256 }
    );
    assert_eq!(
        p.output_port("records").unwrap(),
        PortKind::Stream(sdrk_blocks::PortType::Packets)
    );
}

#[test]
fn the_flow_equals_the_blocks_wired_by_hand_in_every_chunk_plan() {
    let input: Vec<C32> = signal(40_000, 4631);
    let (floors_want, packets_want) = by_hand(&input);
    assert!(floors_want.len() >= 100, "{}", floors_want.len());
    assert!(packets_want.len() >= 2 * floors_want.len());
    let mut plans: Vec<Option<ChunkPlan>> = vec![None];
    plans.extend((0..20).map(|i| {
        Some(ChunkPlan::new(
            4632 * 100 + i,
            [1, 7, 191, 192, 193, 500, 1000, 4096][i as usize % 8],
        ))
    }));
    for plan in plans {
        let mut p = build(&flow());
        let (mut floors, mut packets) = (Vec::new(), Vec::new());
        let mut frame = vec![0.0f32; 256];
        let mut room = [Packet::default(); 7];
        let mut pos = 0;
        let mut sizes = plan.map(|c| c.sizes());
        while pos < input.len() {
            let n = sizes
                .as_mut()
                .map_or(4096, |s| s.next().unwrap())
                .min(input.len() - pos);
            p.push("iq", InputData::C32(&input[pos..pos + n])).unwrap();
            pos += n;
            while let Some(meta) = p.read_frame("floors", &mut frame).unwrap() {
                floors.push((frame.clone(), meta));
            }
            loop {
                let got = p.read_packets("records", &mut room).unwrap();
                packets.extend_from_slice(&room[..got]);
                if got < room.len() {
                    break;
                }
            }
        }
        assert_eq!(floors.len(), floors_want.len());
        for (k, (a, b)) in floors.iter().zip(&floors_want).enumerate() {
            assert_eq!(bits(&a.0), bits(&b.0), "floor {k}");
            assert_eq!(a.1, b.1, "meta of floor {k}");
        }
        assert_eq!(packets.len(), packets_want.len());
        for (k, (a, b)) in packets.iter().zip(&packets_want).enumerate() {
            assert_eq!(
                (a.index, a.flags, a.data()),
                (b.index, b.flags, b.data()),
                "packet {k}"
            );
        }
        assert_eq!(p.dropped("records").unwrap(), 0);
        assert_eq!(p.dropped("floors").unwrap(), 0);
    }
    // The summaries carry the index of the first sample of their frame.
    let summaries: Vec<&Packet> = packets_want
        .iter()
        .filter(|q| q.data().starts_with(b"{\"count\""))
        .collect();
    assert_eq!(summaries.len(), floors_want.len());
    for (s, (_, m)) in summaries.iter().zip(&floors_want) {
        assert_eq!(s.index, m.first_sample);
    }
}

#[test]
fn emission_detect_reads_the_frames_of_spectrum_reduce() {
    let doc = json!({
        "sdrk": 1, "name": "reduced", "settings": { "precision": "f32" },
        "inputs": { "iq": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "fft": { "kind": "spectrum", "params": { "fft_size": 1024 } },
            "reduce": { "kind": "spectrum_reduce", "params": { "fft_size": 1024, "bins": 512 } },
            "det": { "kind": "emission_detect", "params": { "fft_size": 512, "bias": "none" } }
        },
        "edges": [
            { "from": "iq", "to": "fft" },
            { "from": "fft", "to": "reduce" },
            { "from": "reduce", "to": "det" },
            { "from": "det", "to": "records" }
        ],
        "outputs": { "records": { "type": "packets", "queue": 256 } }
    });
    let mut p = build(&doc);
    let input: Vec<C32> = signal(16 * 1024, 4633);
    for chunk in input.chunks(4096) {
        p.push("iq", InputData::C32(chunk)).unwrap();
    }
    let mut room = vec![Packet::default(); 256];
    let got = p.read_packets("records", &mut room).unwrap();
    let summaries = room[..got]
        .iter()
        .filter(|q| q.data().starts_with(b"{\"count\""))
        .count();
    assert_eq!(summaries, 16);
    // The tone at 0.11 cycles per sample is found in every frame.
    let tone = room[..got]
        .iter()
        .filter(|q| q.data().starts_with(b"{\"rank\":1,"))
        .count();
    assert_eq!(tone, 16);
}

#[test]
fn a_wrong_frame_length_at_the_input_is_a_type_mismatch() {
    let mut doc = flow();
    doc["nodes"]["det"]["params"]["fft_size"] = json!(512);
    let report = Registry::standard().validate_json(&doc.to_string(), &BuildOptions::default());
    let e = report.errors.first().expect("an error");
    assert_eq!(e.code, DiagCode::TypeMismatch, "{}", report.to_json());
    assert!(
        e.message.contains("512") && e.message.contains("256"),
        "{}",
        e.message
    );
    // A stream of samples is no frame input.
    let doc = json!({
        "sdrk": 1, "name": "bad", "settings": { "precision": "f32" },
        "inputs": { "iq": { "type": "c32", "rate_hz": RATE } },
        "nodes": { "floor": { "kind": "noise_floor" } },
        "edges": [ { "from": "iq", "to": "floor" }, { "from": "floor", "to": "out" } ],
        "outputs": { "out": { "type": "frames" } }
    });
    let report = Registry::standard().validate_json(&doc.to_string(), &BuildOptions::default());
    assert!(!report.is_ok(), "{}", report.to_json());
}

#[test]
fn a_timed_change_of_emission_detect_in_the_past_applies_at_once_and_late() {
    use sdrk_pipeline::{EventKind, ParamTime};
    let doc = json!({
        "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 1024 },
        "inputs": { "iq": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "fft": { "kind": "spectrum", "params": { "fft_size": 256 } },
            "det": { "kind": "emission_detect", "params": { "fft_size": 256 } }
        },
        "edges": [
            { "from": "iq", "to": "fft" },
            { "from": "fft", "to": "det" },
            { "from": "det", "to": "records" }
        ],
        "outputs": { "records": { "type": "packets", "queue": 256 } }
    });
    let mut p = build(&doc);
    let input: Vec<C32> = signal(4 * 256, 4634);
    p.push("iq", InputData::C32(&input)).unwrap();
    // Four frames taken: index 100 lies in the past of the node.
    let time = ParamTime::InputIndex {
        input: "iq".into(),
        index: 100,
    };
    p.set_param_at("det", "threshold_db", json!(20.0), time)
        .unwrap();
    let mut applied = Vec::new();
    while let Some(e) = p.poll_event() {
        if let EventKind::ParamApplied { late, .. } = e.kind {
            applied.push(late);
        }
    }
    assert_eq!(applied, [true]);
}
