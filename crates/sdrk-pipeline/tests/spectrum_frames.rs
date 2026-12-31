//! Frames as node input: the kinds `spectrum_reduce`, `spectrum_hold` and `spectrum_smooth`,
//! the check of the frame length against the node that feeds the port, whatever its kind, the
//! type error of a source that is not a frame port, and the flow `spectrum` ->
//! `spectrum_reduce` -> `spectrum_hold` against the blocks wired by hand, in 20 chunk plans,
//! with the frames of one node at an output and at other nodes (seeds 4651 to 4655).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::large_stack_frames,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::items_after_statements
)]

mod common;

use num_complex::Complex64;
use sdrk_blocks::{
    Block, FrameIn, FrameMeta, FrameOut, SpectrumBlock, SpectrumConfig, SpectrumHoldBlock,
    SpectrumHoldConfig, SpectrumReduceBlock, SpectrumReduceConfig, SpectrumSmoothBlock,
    SpectrumSmoothConfig,
};
use sdrk_kernels::{C32, CQ15, ComplexSample, Rate};
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Pipeline, PortKind, Registry, VecStorage};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

use common::bits;

const RATE: u64 = 2_400_000;

fn validate(doc: &Value) -> sdrk_pipeline::Report {
    Registry::standard().validate_json(&doc.to_string(), &BuildOptions::default())
}

fn build(doc: &Value) -> Pipeline {
    Registry::standard()
        .build_json(&doc.to_string(), &BuildOptions::default())
        .unwrap_or_else(|e| panic!("{e}"))
}

/// `iq` -> `fft` (`spectrum`, 256 points, `interval_samples` 192) -> `reduce` (`bins`) ->
/// `hold` (`hold_size`) -> `held`, and the frames of `fft` also at `raw` when `raw` is set.
fn chain_flow(bins: usize, hold_size: usize, raw: bool) -> Value {
    let mut doc = json!({
        "sdrk": 1, "name": "display", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "iq": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "fft": { "kind": "spectrum", "params": { "fft_size": 256, "interval_samples": 192, "averaging": 2 } },
            "reduce": { "kind": "spectrum_reduce", "params": { "fft_size": 256, "bins": bins } },
            "hold": { "kind": "spectrum_hold", "params": { "fft_size": hold_size } }
        },
        "edges": [
            { "from": "iq", "to": "fft" },
            { "from": "fft", "to": "reduce" },
            { "from": "reduce", "to": "hold" },
            { "from": "hold", "to": "held" }
        ],
        "outputs": { "held": { "type": "frames", "queue": 64 } }
    });
    if raw {
        doc["edges"]
            .as_array_mut()
            .unwrap()
            .push(json!({ "from": "fft", "to": "raw" }));
        doc["outputs"]["raw"] = json!({ "type": "frames", "queue": 64 });
    }
    doc
}

/// Frames with their metas.
type Frames = Vec<(Vec<f32>, FrameMeta)>;

/// Every frame waiting at `output`.
fn drain(p: &mut Pipeline, output: &str, len: usize) -> Vec<(Vec<f32>, FrameMeta)> {
    let mut frames = Vec::new();
    let mut frame = vec![0.0f32; len];
    while let Some(meta) = p.read_frame(output, &mut frame).unwrap() {
        frames.push((frame.clone(), meta));
    }
    frames
}

fn noise_and_tone<T: ComplexSample>(n: usize, seed: u64) -> Vec<T> {
    let mut rng = Pcg32::new(seed, 3);
    (0..n)
        .map(|i| {
            let p = std::f64::consts::TAU * 0.11 * i as f64;
            T::from_c64_round(Complex64::new(
                0.3 * p.cos() + 0.01 * rng.normal(),
                0.3 * p.sin() + 0.01 * rng.normal(),
            ))
        })
        .collect()
}

/// The same chain as [`chain_flow`] wired by hand: the frames of `spectrum` and those of
/// `spectrum_hold`.
fn by_hand(input: &[C32], bins: usize) -> (Frames, Frames) {
    let rate = Rate::hz(RATE).unwrap();
    let cfg = SpectrumConfig {
        fft_size: 256,
        averaging: 2,
        interval_samples: Some(192),
        ..SpectrumConfig::default()
    };
    let mut spectrum = SpectrumBlock::<C32, _>::new(&cfg, rate, &mut VecStorage).unwrap();
    let red_cfg = SpectrumReduceConfig {
        fft_size: 256,
        bins,
    };
    let mut reduce = SpectrumReduceBlock::new(&red_cfg, rate, &mut VecStorage).unwrap();
    let mut hold = SpectrumHoldBlock::new(
        &SpectrumHoldConfig { fft_size: bins },
        rate,
        &mut VecStorage,
    )
    .unwrap();
    let (mut raw, mut held) = (Vec::new(), Vec::new());
    let mut frame = vec![0.0f32; 256];
    let mut reduced = vec![0.0f32; bins];
    let mut out = vec![0.0f32; bins];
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
        raw.push((frame.clone(), m));
        let mut m1 = None;
        reduce
            .process(
                FrameIn {
                    values: &frame,
                    meta: m,
                },
                FrameOut {
                    values: &mut reduced,
                    meta: &mut m1,
                },
            )
            .unwrap();
        let mut m2 = None;
        hold.process(
            FrameIn {
                values: &reduced,
                meta: m1.unwrap(),
            },
            FrameOut {
                values: &mut out,
                meta: &mut m2,
            },
        )
        .unwrap();
        held.push((out.clone(), m2.unwrap()));
    }
    (raw, held)
}

/// One call of a frame block on `x`; the output frame, whose meta must be `meta`.
fn once<B: Block<In = sdrk_blocks::Frame, Out = sdrk_blocks::Frame>>(
    block: &mut B,
    x: &[f32],
    meta: FrameMeta,
) -> Vec<f32> {
    let mut out = vec![0.0f32; block.frame_len()];
    let mut m = None;
    block
        .process(
            FrameIn { values: x, meta },
            FrameOut {
                values: &mut out,
                meta: &mut m,
            },
        )
        .unwrap();
    assert_eq!(m, Some(meta));
    out
}

fn same_frames(got: &[(Vec<f32>, FrameMeta)], want: &[(Vec<f32>, FrameMeta)], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: frame count");
    for (k, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(bits(&a.0), bits(&b.0), "{what}: frame {k}");
        assert_eq!(a.1, b.1, "{what}: meta of frame {k}");
    }
}

#[test]
fn the_kinds_are_registered_and_take_frames() {
    let registry = Registry::standard();
    for kind in ["spectrum_reduce", "spectrum_hold", "spectrum_smooth"] {
        let f = registry.factory(kind).unwrap();
        assert!(f.kernels().is_empty(), "{kind}");
        assert_eq!(f.description().kind, kind);
    }
    let report = validate(&chain_flow(100, 100, false));
    assert!(report.is_ok(), "{}", report.to_json());
    let p = build(&chain_flow(100, 100, true));
    assert_eq!(
        p.output_port("held").unwrap(),
        PortKind::Frames { len: 100 }
    );
    assert_eq!(p.output_port("raw").unwrap(), PortKind::Frames { len: 256 });
    assert_eq!(p.output_rate("held").unwrap(), Rate::hz(RATE).unwrap());
}

#[test]
fn the_flow_equals_the_blocks_wired_by_hand_in_every_chunk_plan() {
    let input: Vec<C32> = noise_and_tone(30_000, 4651);
    for bins in [100usize, 256, 77, 1] {
        let (raw_want, held_want) = by_hand(&input, bins);
        assert!(held_want.len() >= 70, "{}", held_want.len());
        let mut plans: Vec<Option<ChunkPlan>> = vec![None];
        plans.extend((0..20).map(|i| {
            Some(ChunkPlan::new(
                4652 * 100 + i,
                [1, 7, 191, 192, 193, 500, 1000, 4096][i as usize % 8],
            ))
        }));
        for plan in plans {
            let mut p = build(&chain_flow(bins, bins, true));
            let mut held = Vec::new();
            let mut raw = Vec::new();
            let mut pos = 0;
            let mut sizes = plan.map(|c| c.sizes());
            while pos < input.len() {
                let n = sizes
                    .as_mut()
                    .map_or(4096, |s| s.next().unwrap())
                    .min(input.len() - pos);
                p.push("iq", InputData::C32(&input[pos..pos + n])).unwrap();
                pos += n;
                held.extend(drain(&mut p, "held", bins));
                raw.extend(drain(&mut p, "raw", 256));
            }
            same_frames(&held, &held_want, &format!("held, bins {bins}"));
            same_frames(&raw, &raw_want, &format!("raw, bins {bins}"));
            assert_eq!(p.dropped("held").unwrap(), 0);
        }
    }
}

#[test]
fn a_wrong_frame_length_names_both_nodes_and_both_lengths() {
    let report = validate(&chain_flow(100, 1024, false));
    let e = report.errors.first().expect("an error");
    assert_eq!(e.code, DiagCode::TypeMismatch, "{}", report.to_json());
    assert_eq!(e.path, "edges[2].to");
    for part in ["`hold`", "`reduce`", "1024", "100", "fft_size"] {
        assert!(e.message.contains(part), "{part}: {}", e.message);
    }
    // The default fft_size (1024) against a spectrum of 256 points, behind any kind.
    let mut doc = chain_flow(100, 100, false);
    doc["nodes"]["reduce"]["params"] = json!({ "bins": 100 });
    let report = validate(&doc);
    let e = report.errors.first().expect("an error");
    assert_eq!(e.code, DiagCode::TypeMismatch);
    assert_eq!(e.path, "edges[1].to");
    for part in ["`reduce`", "`fft`", "1024", "256"] {
        assert!(e.message.contains(part), "{part}: {}", e.message);
    }
}

#[test]
fn a_source_that_is_not_a_frame_port_is_a_type_error() {
    for kind in ["spectrum_reduce", "spectrum_hold", "spectrum_smooth"] {
        let params = if kind == "spectrum_reduce" {
            json!({ "bins": 10 })
        } else {
            json!({})
        };
        let doc = json!({
            "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 1024 },
            "inputs": { "iq": { "type": "c32", "rate_hz": 48000 } },
            "nodes": { "x": { "kind": kind, "params": params } },
            "edges": [ { "from": "iq", "to": "x" }, { "from": "x", "to": "out" } ],
            "outputs": { "out": { "type": "frames" } }
        });
        let report = validate(&doc);
        let e = report.errors.first().expect("an error");
        assert_eq!(
            e.code,
            DiagCode::TypeMismatch,
            "{kind}: {}",
            report.to_json()
        );
        assert_eq!(e.path, "edges[0].to");
        assert!(e.message.contains("frames"), "{}", e.message);
    }
    // Frames into a stream port stay a type error.
    let doc = json!({
        "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 1024 },
        "inputs": { "iq": { "type": "c32", "rate_hz": 48000 } },
        "nodes": {
            "fft": { "kind": "spectrum", "params": { "fft_size": 64 } },
            "g": { "kind": "scale", "params": {} }
        },
        "edges": [ { "from": "iq", "to": "fft" }, { "from": "fft", "to": "g" }, { "from": "g", "to": "out" } ],
        "outputs": { "out": { "type": "stream" } }
    });
    let report = validate(&doc);
    let e = report.errors.first().expect("an error");
    assert_eq!(e.code, DiagCode::TypeMismatch);
    assert_eq!(e.path, "edges[1].to");
}

#[test]
fn the_frames_of_one_node_feed_several_nodes_and_an_output() {
    // `fft` feeds `reduce`, `smooth` and `raw`; `reduce` feeds `hold` and `small`.
    let doc = json!({
        "sdrk": 1, "name": "fan", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "iq": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "fft": { "kind": "spectrum", "params": { "fft_size": 64 } },
            "reduce": { "kind": "spectrum_reduce", "params": { "fft_size": 64, "bins": 10 } },
            "hold": { "kind": "spectrum_hold", "params": { "fft_size": 10 } },
            "smooth": { "kind": "spectrum_smooth", "params": { "fft_size": 64, "alpha": 0.5 } }
        },
        "edges": [
            { "from": "iq", "to": "fft" },
            { "from": "fft", "to": "reduce" },
            { "from": "fft", "to": "smooth" },
            { "from": "fft", "to": "raw" },
            { "from": "reduce", "to": "hold" },
            { "from": "reduce", "to": "small" },
            { "from": "hold", "to": "held" },
            { "from": "smooth", "to": "smoothed" }
        ],
        "outputs": {
            "raw": { "type": "frames", "queue": 256 },
            "small": { "type": "frames", "queue": 256 },
            "held": { "type": "frames", "queue": 256 },
            "smoothed": { "type": "frames", "queue": 256 }
        }
    });
    let mut p = build(&doc);
    let input: Vec<C32> = noise_and_tone(64 * 100, 4653);
    for piece in input.chunks(4096) {
        p.push("iq", InputData::C32(piece)).unwrap();
    }
    let raw = drain(&mut p, "raw", 64);
    let small = drain(&mut p, "small", 10);
    let held = drain(&mut p, "held", 10);
    let smoothed = drain(&mut p, "smoothed", 64);
    assert_eq!(raw.len(), 100);
    // The blocks on the frames of `raw`.
    let rate = Rate::hz(RATE).unwrap();
    let mut reduce = SpectrumReduceBlock::new(
        &SpectrumReduceConfig {
            fft_size: 64,
            bins: 10,
        },
        rate,
        &mut VecStorage,
    )
    .unwrap();
    let mut hold =
        SpectrumHoldBlock::new(&SpectrumHoldConfig { fft_size: 10 }, rate, &mut VecStorage)
            .unwrap();
    let mut smooth = SpectrumSmoothBlock::new(
        &SpectrumSmoothConfig {
            fft_size: 64,
            alpha: 0.5,
        },
        rate,
        &mut VecStorage,
    )
    .unwrap();
    let run = |b: &mut dyn FnMut(&[f32], FrameMeta) -> Vec<f32>,
               frames: &[(Vec<f32>, FrameMeta)]| {
        frames
            .iter()
            .map(|(v, m)| (b(v, *m), *m))
            .collect::<Vec<_>>()
    };
    let small_want = run(&mut |x, m| once(&mut reduce, x, m), &raw);
    let held_want = run(&mut |x, m| once(&mut hold, x, m), &small_want);
    let smoothed_want = run(&mut |x, m| once(&mut smooth, x, m), &raw);
    same_frames(&small, &small_want, "small");
    same_frames(&held, &held_want, "held");
    same_frames(&smoothed, &smoothed_want, "smoothed");
}

#[test]
fn frames_of_one_bin_and_q15_samples() {
    let doc = json!({
        "sdrk": 1, "name": "one", "settings": { "precision": "q15", "max_chunk": 1024 },
        "inputs": { "iq": { "type": "cq15", "rate_hz": 48000 } },
        "nodes": {
            "fft": { "kind": "spectrum", "params": { "fft_size": 16 } },
            "reduce": { "kind": "spectrum_reduce", "params": { "fft_size": 16, "bins": 1 } },
            "hold": { "kind": "spectrum_hold", "params": { "fft_size": 1 } },
            "smooth": { "kind": "spectrum_smooth", "params": { "fft_size": 1 } }
        },
        "edges": [
            { "from": "iq", "to": "fft" },
            { "from": "fft", "to": "reduce" },
            { "from": "reduce", "to": "hold" },
            { "from": "hold", "to": "smooth" },
            { "from": "smooth", "to": "out" },
            { "from": "fft", "to": "raw" }
        ],
        "outputs": {
            "out": { "type": "frames", "queue": 64 },
            "raw": { "type": "frames", "queue": 64 }
        }
    });
    let mut p = build(&doc);
    let input: Vec<CQ15> = noise_and_tone(16 * 20, 4654);
    p.push("iq", InputData::CQ15(&input)).unwrap();
    let frames = drain(&mut p, "out", 1);
    let raw = drain(&mut p, "raw", 16);
    assert_eq!(frames.len(), 20);
    assert!(frames.iter().all(|(v, _)| v[0].is_finite()));
    // The blocks wired by hand on the frames of `spectrum`.
    let rate = Rate::hz(48_000).unwrap();
    let mut reduce = SpectrumReduceBlock::new(
        &SpectrumReduceConfig {
            fft_size: 16,
            bins: 1,
        },
        rate,
        &mut VecStorage,
    )
    .unwrap();
    let mut hold =
        SpectrumHoldBlock::new(&SpectrumHoldConfig { fft_size: 1 }, rate, &mut VecStorage).unwrap();
    let mut smooth = SpectrumSmoothBlock::new(
        &SpectrumSmoothConfig {
            fft_size: 1,
            ..SpectrumSmoothConfig::default()
        },
        rate,
        &mut VecStorage,
    )
    .unwrap();
    let want: Frames = raw
        .iter()
        .map(|(x, m)| {
            let r = once(&mut reduce, x, *m);
            let h = once(&mut hold, &r, *m);
            (once(&mut smooth, &h, *m), *m)
        })
        .collect();
    same_frames(&frames, &want, "one bin");
    // The meta of the spectrum frame travels through every node.
    for (k, (_, m)) in frames.iter().enumerate() {
        assert_eq!(m.first_sample, 16 * k as u64);
    }
}

#[test]
fn alpha_is_a_run_time_parameter_of_the_flow_and_fft_size_is_not() {
    let doc = json!({
        "sdrk": 1, "name": "s", "settings": { "precision": "f32", "max_chunk": 1024 },
        "inputs": { "iq": { "type": "c32", "rate_hz": 48000 } },
        "nodes": {
            "fft": { "kind": "spectrum", "params": { "fft_size": 16 } },
            "smooth": { "kind": "spectrum_smooth", "params": { "fft_size": 16, "alpha": 1.0 } }
        },
        "edges": [ { "from": "iq", "to": "fft" }, { "from": "fft", "to": "smooth" }, { "from": "smooth", "to": "out" } ],
        "outputs": { "out": { "type": "frames", "queue": 64 } }
    });
    let mut p = build(&doc);
    p.set_param("smooth", "alpha", json!(0.25)).unwrap();
    assert!(p.set_param("smooth", "fft_size", json!(32)).is_err());
    assert!(p.set_param("smooth", "alpha", json!(0.0)).is_err());
    assert_eq!(p.config().nodes["smooth"].params["alpha"], json!(0.25));
    let input: Vec<C32> = noise_and_tone(64, 4655);
    p.push("iq", InputData::C32(&input)).unwrap();
    assert_eq!(drain(&mut p, "out", 16).len(), 4);
}

#[test]
fn a_gap_resets_the_hold() {
    use sdrk_io::{BlockMeta, SampleIndex};
    let mut doc = chain_flow(256, 256, false);
    doc["nodes"]["fft"]["params"] = json!({ "fft_size": 256 });
    let mut p = build(&doc);
    let loud: Vec<C32> = (0..256).map(|_| C32::new(0.9, 0.0)).collect();
    let quiet = vec![C32::new(1e-3, 0.0); 256];
    let at = |i: u64| BlockMeta {
        start: SampleIndex(i),
        ..BlockMeta::default()
    };
    p.push_with_meta("iq", InputData::C32(&loud), &at(0))
        .unwrap();
    p.push_with_meta("iq", InputData::C32(&quiet), &at(256))
        .unwrap();
    let before = drain(&mut p, "held", 256);
    assert_eq!(before.len(), 2);
    assert!(before[1].0.iter().zip(&before[0].0).all(|(b, a)| b >= a));
    assert_eq!(before[1].0[128], before[0].0[128]);
    // After a gap the hold shows the quiet frame alone, as a flow that saw only it.
    p.push_with_meta("iq", InputData::C32(&quiet), &at(10_000))
        .unwrap();
    let after = drain(&mut p, "held", 256);
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].1.first_sample, 10_000);
    let mut fresh = build(&doc);
    fresh.push("iq", InputData::C32(&quiet)).unwrap();
    let alone = drain(&mut fresh, "held", 256);
    assert_eq!(bits(&after[0].0), bits(&alone[0].0));
    assert!(after[0].0[128] < before[0].0[128] - 40.0);
}

/// `iq` -> `fft` (`spectrum`, 256 points) -> `hold` -> `held` and `fft` -> `smooth` ->
/// `smoothed`.
fn hold_and_smooth_flow() -> Value {
    json!({
        "sdrk": 1, "name": "display", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "iq": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "fft": { "kind": "spectrum", "params": { "fft_size": 256 } },
            "hold": { "kind": "spectrum_hold", "params": { "fft_size": 256 } },
            "smooth": { "kind": "spectrum_smooth", "params": { "fft_size": 256, "alpha": 0.25 } }
        },
        "edges": [
            { "from": "iq", "to": "fft" },
            { "from": "fft", "to": "hold" },
            { "from": "fft", "to": "smooth" },
            { "from": "hold", "to": "held" },
            { "from": "smooth", "to": "smoothed" }
        ],
        "outputs": {
            "held": { "type": "frames", "queue": 8 },
            "smoothed": { "type": "frames", "queue": 8 }
        }
    })
}

#[test]
fn reset_node_clears_one_node_and_keeps_the_others_and_the_indices() {
    let doc = hold_and_smooth_flow();
    let mut p = build(&doc);
    let mut twin = build(&doc);
    let loud: Vec<C32> = (0..256).map(|_| C32::new(0.9, 0.0)).collect();
    let quiet = vec![C32::new(1e-3, 0.0); 256];
    for q in [&mut p, &mut twin] {
        q.push("iq", InputData::C32(&loud)).unwrap();
        q.push("iq", InputData::C32(&quiet)).unwrap();
    }
    assert_eq!(drain(&mut p, "held", 256).len(), 2);
    assert_eq!(drain(&mut p, "smoothed", 256).len(), 2);
    let _ = (
        drain(&mut twin, "held", 256),
        drain(&mut twin, "smoothed", 256),
    );
    // After a retune: the hold starts again, as a fresh one that sees the next frame alone.
    p.reset_node("hold").unwrap();
    for q in [&mut p, &mut twin] {
        q.push("iq", InputData::C32(&quiet)).unwrap();
    }
    let held = drain(&mut p, "held", 256);
    let mut fresh = build(&doc);
    fresh.push("iq", InputData::C32(&quiet)).unwrap();
    let alone = drain(&mut fresh, "held", 256);
    assert_eq!(held.len(), 1);
    assert_eq!(bits(&held[0].0), bits(&alone[0].0));
    let kept = drain(&mut twin, "held", 256);
    assert!(held[0].0[128] < kept[0].0[128] - 40.0);
    // The indices go on: the frame starts at sample 512, not at 0 as after `reset`.
    assert_eq!(held[0].1.first_sample, 512);
    assert_eq!(held[0].1, kept[0].1);
    // The smoothing kept its state: it equals the flow without the reset.
    let smoothed = drain(&mut p, "smoothed", 256);
    let twin_smoothed = drain(&mut twin, "smoothed", 256);
    same_frames(&smoothed, &twin_smoothed, "smooth beside a reset hold");
    // And the other way round.
    p.reset_node("smooth").unwrap();
    for q in [&mut p, &mut fresh] {
        q.push("iq", InputData::C32(&loud)).unwrap();
    }
    let smoothed = drain(&mut p, "smoothed", 256);
    let mut alone = build(&doc);
    alone.push("iq", InputData::C32(&loud)).unwrap();
    let want = drain(&mut alone, "smoothed", 256);
    assert_eq!((smoothed.len(), want.len()), (1, 1));
    assert_eq!(bits(&smoothed[0].0), bits(&want[0].0));
    // The hold, untouched this time, holds the loud frame over the quiet one.
    let held = drain(&mut p, "held", 256);
    let want = drain(&mut fresh, "held", 256);
    assert_eq!((held.len(), want.len()), (1, 1));
    assert_eq!(bits(&held[0].0), bits(&want[0].0));
    assert!(matches!(
        p.reset_node("nope"),
        Err(sdrk_pipeline::Error::UnknownNode(n)) if n == "nope"
    ));
    // A node that reads samples counts its indices from its reset: not reset alone.
    assert!(matches!(
        p.reset_node("fft"),
        Err(sdrk_pipeline::Error::InvalidState(_))
    ));
}

#[test]
fn after_a_gap_a_frame_reader_is_at_the_first_sample_after_it() {
    use sdrk_io::{BlockMeta, SampleIndex};
    use sdrk_pipeline::{EventKind, ParamTime};
    let mut p = build(&hold_and_smooth_flow());
    let at = |i: u64| BlockMeta {
        start: SampleIndex(i),
        ..BlockMeta::default()
    };
    let tone: Vec<C32> = noise_and_tone(256, 4656);
    p.push_with_meta("iq", InputData::C32(&tone), &at(0))
        .unwrap();
    // A gap to 10 000, and too few samples after it for a frame.
    p.push_with_meta("iq", InputData::C32(&tone[..100]), &at(10_000))
        .unwrap();
    while p.poll_event().is_some() {}
    // A change at a sample before the end of the gap has passed: it applies at once, late,
    // at the first sample after the gap, not at the start of the stream.
    let time = ParamTime::InputIndex {
        input: "iq".into(),
        index: 5_000,
    };
    p.set_param_at("smooth", "alpha", json!(0.5), time).unwrap();
    let mut applied = Vec::new();
    while let Some(e) = p.poll_event() {
        if let EventKind::ParamApplied { late, .. } = e.kind {
            applied.push((e.index, late));
        }
    }
    assert_ne!(applied.len(), 0);
    assert!(
        applied.iter().all(|&(i, late)| i == 10_000 && late),
        "{applied:?}"
    );
}

#[test]
fn an_invalid_frame_length_is_only_a_parameter_error() {
    for bad in [json!(0), json!(70_000), json!(1.5), json!("256")] {
        let mut doc = chain_flow(256, 256, false);
        doc["nodes"]["hold"]["params"]["fft_size"] = bad.clone();
        let report = validate(&doc);
        assert!(!report.errors.is_empty(), "{bad}");
        assert!(
            report
                .errors
                .iter()
                .all(|e| e.code != DiagCode::TypeMismatch),
            "{bad}: {}",
            report.to_json()
        );
    }
}

#[test]
fn two_frame_outputs_of_one_node_both_get_every_frame() {
    let doc = json!({
        "sdrk": 1, "name": "two", "settings": { "precision": "f32", "max_chunk": 1024 },
        "inputs": { "iq": { "type": "c32", "rate_hz": 48000 } },
        "nodes": { "fft": { "kind": "spectrum", "params": { "fft_size": 16 } } },
        "edges": [
            { "from": "iq", "to": "fft" },
            { "from": "fft", "to": "one" },
            { "from": "fft", "to": "two" }
        ],
        "outputs": {
            "one": { "type": "frames", "queue": 64 },
            "two": { "type": "frames", "queue": 64 }
        }
    });
    let mut p = build(&doc);
    let input: Vec<C32> = noise_and_tone(16 * 30, 4656);
    p.push("iq", InputData::C32(&input)).unwrap();
    let one = drain(&mut p, "one", 16);
    let two = drain(&mut p, "two", 16);
    assert_eq!(one.len(), 30);
    same_frames(&two, &one, "two outputs");
}

/// `fft` (16 points) -> `smooth` -> `out` and `fft` -> `raw` with `queue` 2 and `drop`.
fn small_queue(drop: &str) -> Value {
    json!({
        "sdrk": 1, "name": "q", "settings": { "precision": "f32", "max_chunk": 1024 },
        "inputs": { "iq": { "type": "c32", "rate_hz": 48000 } },
        "nodes": {
            "fft": { "kind": "spectrum", "params": { "fft_size": 16 } },
            "smooth": { "kind": "spectrum_smooth", "params": { "fft_size": 16 } }
        },
        "edges": [
            { "from": "iq", "to": "fft" },
            { "from": "fft", "to": "smooth" },
            { "from": "smooth", "to": "out" },
            { "from": "fft", "to": "raw" }
        ],
        "outputs": {
            "out": { "type": "frames", "queue": 64 },
            "raw": { "type": "frames", "queue": 2, "drop": drop }
        }
    })
}

#[test]
fn an_output_on_a_frame_stream_applies_its_drop_policy() {
    let input: Vec<C32> = noise_and_tone(16 * 10, 4657);
    let mut all = build(&small_queue("drop_oldest"));
    all.push("iq", InputData::C32(&input[..16 * 2])).unwrap();
    let mut first = drain(&mut all, "raw", 16);
    for k in 2..10 {
        all.push("iq", InputData::C32(&input[16 * k..16 * (k + 1)]))
            .unwrap();
        first.extend(drain(&mut all, "raw", 16));
    }
    assert_eq!(first.len(), 10);
    for (drop, keep) in [("drop_oldest", 8..10), ("drop_newest", 0..2)] {
        let mut p = build(&small_queue(drop));
        p.push("iq", InputData::C32(&input)).unwrap();
        let raw = drain(&mut p, "raw", 16);
        same_frames(&raw, &first[keep], drop);
        assert_eq!(p.dropped("raw").unwrap(), 8, "{drop}");
        // The node beside the output got every frame.
        assert_eq!(drain(&mut p, "out", 16).len(), 10, "{drop}");
    }
}

#[test]
fn a_full_output_on_a_frame_stream_holds_back_the_frames_and_the_push() {
    let input: Vec<C32> = noise_and_tone(16 * 11, 4658);
    let mut p = build(&small_queue("error"));
    // The queue of `raw` takes 2 frames; the frames behind them wait in the frame stream and
    // the input (back-pressure), and nothing is lost.
    p.push("iq", InputData::C32(&input[..16 * 10])).unwrap();
    assert_eq!(p.available("raw").unwrap(), 2);
    // A full `error` output refuses the next push before it consumes anything.
    let e = p.push("iq", InputData::C32(&input[16 * 10..])).unwrap_err();
    assert!(
        matches!(e, sdrk_pipeline::Error::OutputFull(ref o) if o == "raw"),
        "{e}"
    );
    // Reading continues the processing: every frame arrives at both outputs.
    let mut raw = drain(&mut p, "raw", 16);
    p.push("iq", InputData::C32(&input[16 * 10..])).unwrap();
    raw.extend(drain(&mut p, "raw", 16));
    let out = drain(&mut p, "out", 16);
    assert_eq!((raw.len(), out.len()), (11, 11));
    assert_eq!(p.dropped("raw").unwrap(), 0);
    for (k, (_, m)) in raw.iter().enumerate() {
        assert_eq!(m.first_sample, 16 * k as u64);
    }
}

#[test]
fn a_timed_change_applies_from_the_first_frame_at_or_after_its_sample() {
    use sdrk_pipeline::{EventKind, ParamTime};
    let input: Vec<C32> = noise_and_tone(16 * 8, 4659);
    for (at, from_frame) in [(40u64, 3usize), (48, 3), (49, 4), (0, 0)] {
        let doc = json!({
            "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 1024 },
            "inputs": { "iq": { "type": "c32", "rate_hz": 48000 } },
            "nodes": {
                "fft": { "kind": "spectrum", "params": { "fft_size": 16 } },
                "smooth": { "kind": "spectrum_smooth", "params": { "fft_size": 16, "alpha": 0.25 } }
            },
            "edges": [
                { "from": "iq", "to": "fft" },
                { "from": "fft", "to": "smooth" },
                { "from": "smooth", "to": "out" },
                { "from": "fft", "to": "raw" }
            ],
            "outputs": {
                "out": { "type": "frames", "queue": 64 },
                "raw": { "type": "frames", "queue": 64 }
            }
        });
        let mut p = build(&doc);
        let time = ParamTime::InputIndex {
            input: "iq".into(),
            index: at,
        };
        p.set_param_at("smooth", "alpha", json!(0.75), time)
            .unwrap();
        for piece in input.chunks(5) {
            p.push("iq", InputData::C32(piece)).unwrap();
        }
        let out = drain(&mut p, "out", 16);
        let raw = drain(&mut p, "raw", 16);
        assert_eq!(raw.len(), 8);
        let mut block = SpectrumSmoothBlock::new(
            &SpectrumSmoothConfig {
                fft_size: 16,
                alpha: 0.25,
            },
            Rate::hz(48_000).unwrap(),
            &mut VecStorage,
        )
        .unwrap();
        let want: Frames = raw
            .iter()
            .enumerate()
            .map(|(k, (x, m))| {
                if k == from_frame {
                    block
                        .set_param("alpha", sdrk_blocks::ParamValue::F64(0.75))
                        .unwrap();
                }
                (once(&mut block, x, *m), *m)
            })
            .collect();
        same_frames(&out, &want, &format!("change at {at}"));
        let mut applied = Vec::new();
        while let Some(e) = p.poll_event() {
            if let EventKind::ParamApplied { late, .. } = e.kind {
                applied.push(late);
            }
        }
        assert_eq!(applied, [false], "change at {at}");
    }
}
