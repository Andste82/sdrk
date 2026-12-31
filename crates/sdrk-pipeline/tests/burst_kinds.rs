//! The kind `burst_detect` in flows: registered with its kernels, the flow `iq` ->
//! `burst_detect` against the block called in Rust in 20 chunk plans for both outputs, and a
//! `cq15` input refused as a type mismatch.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::large_stack_frames
)]

use sdrk_blocks::{Block, BurstDetectBlock, BurstDetectConfig, BurstDetectOutput, Packet};
use sdrk_kernels::{C32, Rate};
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Pipeline, PortKind, Registry, VecStorage};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

const RATE: u64 = 1_000_000;

fn build(doc: &Value) -> Pipeline {
    Registry::standard()
        .build_json(&doc.to_string(), &BuildOptions::default())
        .unwrap_or_else(|e| panic!("{e}"))
}

fn flow(output: &str, input: &str) -> Value {
    json!({
        "sdrk": 1, "name": "bursts", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "iq": { "type": input, "rate_hz": RATE } },
        "nodes": {
            "det": { "kind": "burst_detect", "params": {
                "noise_window_s": 0.01, "max_duration_s": 0.005, "output": output,
                "max_pulses": 40, "train_gap_s": 0.002
            } }
        },
        "edges": [ { "from": "iq", "to": "det" }, { "from": "det", "to": "out" } ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    })
}

/// Noise at -40 dBFS and tone bursts of 50 to 3000 samples at 15 to 30 dB above it, one long
/// one that is cut.
fn signal(n: usize, seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 5);
    let sigma = (1e-4f64 / 2.0).sqrt();
    let mut x: Vec<C32> = (0..n)
        .map(|_| C32::new((sigma * rng.normal()) as f32, (sigma * rng.normal()) as f32))
        .collect();
    let mut s = 20_000;
    while s + 20_000 < n {
        let len = 50 + rng.below(3000) as usize;
        let amp = (1e-4 * 10f64.powf((15.0 + f64::from(rng.below(16))) / 10.0)).sqrt();
        let f = f64::from(rng.below(200)) / 1000.0 - 0.1;
        for (i, v) in x[s..s + len].iter_mut().enumerate() {
            let ph = std::f64::consts::TAU * f * i as f64;
            *v += C32::new((amp * ph.cos()) as f32, (amp * ph.sin()) as f32);
        }
        s += len + 100 + rng.below(4000) as usize;
    }
    let amp = 0.1f32;
    for v in &mut x[150_000..162_000] {
        *v += C32::new(amp, 0.0);
    }
    x
}

fn by_hand(output: BurstDetectOutput, x: &[C32]) -> Vec<Packet> {
    let cfg = BurstDetectConfig {
        noise_window_s: 0.01,
        max_duration_s: 0.005,
        output,
        max_pulses: 40,
        train_gap_s: 0.002,
        ..BurstDetectConfig::default()
    };
    let mut det = BurstDetectBlock::new(&cfg, Rate::hz(RATE).unwrap(), &mut VecStorage).unwrap();
    let mut out = Vec::new();
    let mut room = vec![Packet::default(); 64];
    let mut rest = x;
    loop {
        let p = det.process(rest, &mut room).unwrap();
        out.extend_from_slice(&room[..p.produced]);
        rest = &rest[p.consumed..];
        if rest.is_empty() && p.produced == 0 {
            break;
        }
    }
    out
}

#[test]
fn the_kind_is_registered_with_its_kernels() {
    let registry = Registry::standard();
    let f = registry.factory("burst_detect").unwrap();
    assert_eq!(f.kernels(), ["mag_sq", "moving_sum", "differential_detect"]);
    assert_eq!(f.description().kind, "burst_detect");
    let p = build(&flow("records", "c32"));
    assert_eq!(
        p.output_port("out").unwrap(),
        PortKind::Stream(sdrk_blocks::PortType::Packets)
    );
}

#[test]
fn the_flow_equals_the_block_in_every_chunk_plan() {
    let x = signal(240_000, 4641);
    for (output, name) in [
        (BurstDetectOutput::Records, "records"),
        (BurstDetectOutput::Pulses, "pulses"),
    ] {
        let want = by_hand(output, &x);
        assert!(want.len() >= 20, "{name}: {}", want.len());
        let mut plans: Vec<Option<ChunkPlan>> = vec![None];
        plans.extend((0..20).map(|i| {
            Some(ChunkPlan::new(
                4642 * 100 + i,
                [1, 7, 1023, 1024, 1025, 3000, 4096][i as usize % 7],
            ))
        }));
        for plan in plans {
            let mut p = build(&flow(name, "c32"));
            let mut got = Vec::new();
            let mut room = [Packet::default(); 7];
            let mut pos = 0;
            let mut sizes = plan.map(|c| c.sizes());
            while pos < x.len() {
                let n = sizes
                    .as_mut()
                    .map_or(4096, |s| s.next().unwrap())
                    .min(x.len() - pos);
                p.push("iq", InputData::C32(&x[pos..pos + n])).unwrap();
                pos += n;
                loop {
                    let k = p.read_packets("out", &mut room).unwrap();
                    got.extend_from_slice(&room[..k]);
                    if k < room.len() {
                        break;
                    }
                }
            }
            assert_eq!(got.len(), want.len(), "{name}");
            for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    (a.index, a.flags, a.data()),
                    (b.index, b.flags, b.data()),
                    "{name}: packet {k}"
                );
            }
            assert_eq!(p.dropped("out").unwrap(), 0);
        }
    }
}

#[test]
fn a_cq15_input_is_a_type_mismatch() {
    let report = Registry::standard().validate_json(
        &flow("records", "cq15").to_string(),
        &BuildOptions::default(),
    );
    let e = report.errors.first().expect("an error");
    assert_eq!(e.code, DiagCode::TypeMismatch, "{}", report.to_json());
}
