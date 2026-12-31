//! The kind `signal_stats` in flows: registered with its kernels for `c32` and `cq15`, the flow
//! `iq` -> `signal_stats` against the block called in Rust in 20 chunk plans for both types, the
//! parameter checks at the node, and a real input refused as a type mismatch.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::large_stack_frames
)]

use num_complex::Complex64;
use sdrk_blocks::{Block, Packet, SignalStatsBlock, SignalStatsConfig, SignalStatsSample};
use sdrk_core::kernels::dot::DotReal;
use sdrk_core::kernels::iq_moments::IqMoments;
use sdrk_kernels::{C32, CQ15, ComplexSample, Rate, Sdrk};
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Pipeline, PortKind, Registry, VecStorage};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

const RATE: u64 = 1_000_000;

fn build(doc: &Value) -> Pipeline {
    Registry::standard()
        .build_json(&doc.to_string(), &BuildOptions::default())
        .unwrap_or_else(|e| panic!("{e}"))
}

fn flow(input: &str, precision: &str, params: &Value) -> Value {
    json!({
        "sdrk": 1, "name": "stats", "settings": { "precision": precision, "max_chunk": 4096 },
        "inputs": { "iq": { "type": input, "rate_hz": RATE } },
        "nodes": { "stats": { "kind": "signal_stats", "params": params } },
        "edges": [ { "from": "iq", "to": "stats" }, { "from": "stats", "to": "out" } ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    })
}

fn params() -> Value {
    json!({ "interval_s": 0.02, "level_rate_hz": 300, "period_points": 128, "clip_level": 0.9 })
}

fn cfg() -> SignalStatsConfig {
    SignalStatsConfig {
        interval_s: 0.02,
        level_rate_hz: 300.0,
        period_points: 128,
        clip_level: 0.9,
        ..SignalStatsConfig::default()
    }
}

/// Noise and a tone that is on for 30 % of every 3 ms, near the full scale.
fn signal<T: ComplexSample>(n: usize, seed: u64) -> Vec<T> {
    let mut rng = Pcg32::new(seed, 5);
    (0..n)
        .map(|i| {
            let on = if i % 3000 < 900 { 0.92 } else { 0.0 };
            let ph = std::f64::consts::TAU * 0.0173 * i as f64;
            T::from_c64_round(Complex64::new(
                on * ph.cos() + 0.01 * rng.normal(),
                on * ph.sin() + 0.01 * rng.normal(),
            ))
        })
        .collect()
}

fn by_hand<T: SignalStatsSample>(x: &[T]) -> Vec<Packet>
where
    Sdrk: IqMoments<T> + DotReal<f32>,
{
    let mut b =
        SignalStatsBlock::<T, _>::new(&cfg(), Rate::hz(RATE).unwrap(), &mut VecStorage).unwrap();
    let mut out = Vec::new();
    let mut room = vec![Packet::default(); 64];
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

#[test]
fn the_kind_is_registered_with_its_kernels() {
    let registry = Registry::standard();
    let f = registry.factory("signal_stats").unwrap();
    assert_eq!(f.kernels(), ["iq_moments", "dot"]);
    assert_eq!(f.description().kind, "signal_stats");
    for (input, precision) in [("c32", "f32"), ("cq15", "q15")] {
        let p = build(&flow(input, precision, &params()));
        assert_eq!(
            p.output_port("out").unwrap(),
            PortKind::Stream(sdrk_blocks::PortType::Packets)
        );
    }
}

fn through_the_flow<'a>(
    input: &str,
    precision: &str,
    data: &dyn Fn(usize, usize) -> InputData<'a>,
    len: usize,
    plan: Option<ChunkPlan>,
) -> Vec<Packet> {
    let mut p = build(&flow(input, precision, &params()));
    let mut got = Vec::new();
    let mut room = [Packet::default(); 7];
    let mut pos = 0;
    let mut sizes = plan.map(|c| c.sizes());
    while pos < len {
        let n = sizes
            .as_mut()
            .map_or(4096, |s| s.next().unwrap())
            .min(len - pos);
        p.push("iq", data(pos, pos + n)).unwrap();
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

#[test]
fn the_flow_equals_the_block_in_every_chunk_plan() {
    let n = 130_000;
    let c: Vec<C32> = signal(n, 4651);
    let q: Vec<CQ15> = signal(n, 4651);
    for (input, precision) in [("c32", "f32"), ("cq15", "q15")] {
        let want = if input == "c32" {
            by_hand(&c)
        } else {
            by_hand(&q)
        };
        // 6 intervals of 2 records, 39 level records.
        assert_eq!(want.len(), 6 * 2 + 39, "{input}");
        let mut plans: Vec<Option<ChunkPlan>> = vec![None];
        plans.extend((0..20).map(|i| {
            Some(ChunkPlan::new(
                4652 * 100 + i,
                [1, 7, 1023, 1024, 1025, 3000, 4096][i as usize % 7],
            ))
        }));
        for plan in plans {
            let data = |a: usize, b: usize| {
                if input == "c32" {
                    InputData::C32(&c[a..b])
                } else {
                    InputData::CQ15(&q[a..b])
                }
            };
            let got = through_the_flow(input, precision, &data, n, plan);
            assert_eq!(got.len(), want.len(), "{input}");
            for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    (a.index, a.flags, a.data()),
                    (b.index, b.flags, b.data()),
                    "{input}: packet {k}"
                );
            }
        }
    }
}

#[test]
fn the_node_checks_its_parameters() {
    let registry = Registry::standard();
    for (params, code) in [
        (
            json!({ "interval_s": 0, "level_rate_hz": 0 }),
            DiagCode::InvalidValue,
        ),
        // 1000 samples at 1 MHz: below the 1024 of an interval.
        (json!({ "interval_s": 0.001 }), DiagCode::InvalidValue),
        // Between 0 and the lower limit: checked by the block.
        (json!({ "interval_s": 0.0005 }), DiagCode::RateUnsupported),
        (json!({ "level_rate_hz": 0.05 }), DiagCode::RateUnsupported),
        (json!({ "level_rate_hz": 1001 }), DiagCode::OutOfRange),
        (json!({ "period_points": 32 }), DiagCode::OutOfRange),
    ] {
        let report = registry.validate_json(
            &flow("c32", "f32", &params).to_string(),
            &BuildOptions::default(),
        );
        let e = report.errors.first().expect("an error");
        assert_eq!(e.code, code, "{params}: {}", report.to_json());
    }
    let report = registry.validate_json(
        &flow("f32", "f32", &params()).to_string(),
        &BuildOptions::default(),
    );
    let e = report.errors.first().expect("an error");
    assert_eq!(e.code, DiagCode::TypeMismatch, "{}", report.to_json());
}
