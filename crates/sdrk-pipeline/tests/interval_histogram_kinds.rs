//! The kinds `interval_stats` and `histogram` in flows: registered, the flows `iq` ->
//! `burst_detect` (`pulses`) -> `interval_stats` and `iq` -> `quad_demod` -> `histogram`
//! against the blocks wired by hand in 20 chunk plans, `channelize` -> `band_pulse_detect` ->
//! `interval_stats` and `burst_detect` on a PWM scene (coding `pwm`, the rate within 2 %), and
//! the type mismatches.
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

use sdrk_blocks::{
    BandPulseDetectBlock, BandPulseDetectConfig, Block, BurstDetectBlock, BurstDetectConfig,
    BurstDetectOutput, ChannelizeBlock, ChannelizeConfig, HistogramConfig, HistogramRealBlock,
    IntervalStatsBlock, IntervalStatsConfig, LanesMut, LanesRef, Packet, QuadDemodBlock,
    QuadDemodConfig,
};
use sdrk_kernels::{C32, Rate};
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Pipeline, PortKind, Registry, VecStorage};
use sdrk_testkit::ism::{Coding, Placed, Scene, Transmission};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

const RATE: u64 = 1_000_000;

fn build(doc: &Value) -> Pipeline {
    Registry::standard()
        .build_json(&doc.to_string(), &BuildOptions::default())
        .unwrap_or_else(|e| panic!("{e}"))
}

fn intervals_flow() -> Value {
    json!({
        "sdrk": 1, "name": "intervals", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "iq": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "det": { "kind": "burst_detect", "params": { "output": "pulses" } },
            "iv": { "kind": "interval_stats", "params": { "tolerance": 0.25 } }
        },
        "edges": [
            { "from": "iq", "to": "det" },
            { "from": "det", "to": "iv" },
            { "from": "iv", "to": "out" }
        ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    })
}

fn histogram_flow() -> Value {
    json!({
        "sdrk": 1, "name": "fsk_levels", "settings": { "precision": "f32", "max_chunk": 4096 },
        "inputs": { "iq": { "type": "c32", "rate_hz": RATE } },
        "nodes": {
            "fm": { "kind": "quad_demod" },
            "hist": { "kind": "histogram", "params": { "window": 20000, "decay": 0.5 } }
        },
        "edges": [
            { "from": "iq", "to": "fm" },
            { "from": "fm", "to": "hist" },
            { "from": "hist", "to": "out" }
        ],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    })
}

/// PWM, PPM and Manchester transmissions with noise at 1 MHz, 600 ms.
fn ook_scene() -> Vec<C32> {
    let mut rng = Pcg32::new(4800, 0);
    let bits: Vec<bool> = (0..48).map(|_| rng.below(2) == 1).collect();
    let tx = |coding, freq: f64| Transmission {
        coding,
        bits: &bits,
        repeats: 2,
        repeat_gap_us: 5000.0,
        freq_offset_hz: freq,
        level_db: -20.0,
        timing_error: 0.0,
    };
    let placed = [
        Placed {
            start_s: 0.02,
            transmission: tx(
                Coding::Pwm {
                    short_us: 500.0,
                    long_us: 1000.0,
                    gap_us: 500.0,
                },
                20e3,
            ),
        },
        Placed {
            start_s: 0.25,
            transmission: tx(
                Coding::Ppm {
                    pulse_us: 400.0,
                    short_gap_us: 800.0,
                    long_gap_us: 1600.0,
                },
                -50e3,
            ),
        },
        Placed {
            start_s: 0.45,
            transmission: tx(Coding::Manchester { half_bit_us: 250.0 }, 0.0),
        },
    ];
    let scene = Scene {
        fs: RATE as f64,
        center_hz: 433.92e6,
        clock_error_ppm: 0.0,
        noise_db: -40.0,
        transmissions: &placed,
        interferers: &[],
        seed: 4801,
    };
    let mut x = vec![C32::default(); 600_000];
    scene.renderer().unwrap().render(&mut x);
    x
}

/// Two-level FSK at ±50 kHz with noise: the instantaneous frequency has two levels.
fn fsk_samples(n: usize) -> Vec<C32> {
    let mut rng = Pcg32::new(4802, 0);
    let sigma = (1e-3f64 / 2.0).sqrt();
    let mut phase = 0.0f64;
    let mut f = 0.05;
    (0..n)
        .map(|i| {
            if i % 100 == 0 {
                f = if rng.below(2) == 1 { 0.05 } else { -0.05 };
            }
            phase += std::f64::consts::TAU * f;
            C32::new(
                (0.5 * phase.cos() + sigma * rng.normal()) as f32,
                (0.5 * phase.sin() + sigma * rng.normal()) as f32,
            )
        })
        .collect()
}

/// Calls `process` until the input is taken and no packet comes out.
macro_rules! drain {
    ($b:expr, $x:expr) => {{
        let mut out = Vec::new();
        let mut room = vec![Packet::default(); 64];
        let mut x = &$x[..];
        loop {
            let p = $b.process(x, &mut room).unwrap();
            out.extend_from_slice(&room[..p.produced]);
            x = &x[p.consumed..];
            if x.is_empty() && p.produced == 0 {
                break;
            }
        }
        out
    }};
}

fn intervals_by_hand(x: &[C32]) -> Vec<Packet> {
    let cfg = BurstDetectConfig {
        output: BurstDetectOutput::Pulses,
        ..BurstDetectConfig::default()
    };
    let mut det = BurstDetectBlock::new(&cfg, Rate::hz(RATE).unwrap(), &mut VecStorage).unwrap();
    let trains = drain!(det, x);
    let cfg = IntervalStatsConfig {
        tolerance: 0.25,
        ..IntervalStatsConfig::default()
    };
    let mut iv = IntervalStatsBlock::new(&cfg, &mut VecStorage).unwrap();
    drain!(iv, trains)
}

fn histogram_by_hand(x: &[C32]) -> Vec<Packet> {
    let rate = Rate::hz(RATE).unwrap();
    let mut fm =
        QuadDemodBlock::<C32, VecStorage>::new(&QuadDemodConfig::default(), rate, &mut VecStorage)
            .unwrap();
    let mut f = vec![0.0f32; x.len()];
    let p = fm.process(x, &mut f).unwrap();
    assert_eq!(p.produced, x.len());
    let cfg = HistogramConfig {
        window: 20_000,
        decay: 0.5,
        ..HistogramConfig::default()
    };
    let mut h = HistogramRealBlock::<f32, _>::new(&cfg, rate, &mut VecStorage).unwrap();
    drain!(h, f)
}

/// Runs the flow over `x` in the chunks of `plan` (4096 without one), reading 7 packets at a
/// time.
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
    assert_eq!(p.dropped("out").unwrap(), 0);
    got
}

fn same(got: &[Packet], want: &[Packet], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (k, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            (a.index, a.flags, a.data()),
            (b.index, b.flags, b.data()),
            "{what}: packet {k}"
        );
    }
}

fn records(packets: &[Packet]) -> Vec<Value> {
    packets
        .iter()
        .map(|p| serde_json::from_slice(p.data()).unwrap())
        .collect()
}

#[test]
fn the_kinds_are_registered() {
    let registry = Registry::standard();
    for kind in ["interval_stats", "histogram"] {
        let f = registry.factory(kind).unwrap();
        assert_eq!(f.kernels().len(), 0);
        assert_eq!(f.description().kind, kind);
    }
    for doc in [intervals_flow(), histogram_flow()] {
        let p = build(&doc);
        assert_eq!(
            p.output_port("out").unwrap(),
            PortKind::Stream(sdrk_blocks::PortType::Packets)
        );
    }
}

#[test]
fn the_interval_flow_equals_the_blocks_in_every_chunk_plan() {
    let x = ook_scene();
    let want = intervals_by_hand(&x);
    let r = records(&want);
    let codings: Vec<&str> = r
        .iter()
        .filter(|v| v["type"] == "intervals")
        .map(|v| v["coding"].as_str().unwrap_or("null"))
        .collect();
    assert_eq!(codings, ["pwm", "ppm", "manchester"], "{r:?}");
    let mut plans: Vec<Option<ChunkPlan>> = vec![None];
    plans.extend((0..20).map(|i| {
        Some(ChunkPlan::new(
            4803 * 100 + i,
            [1, 7, 1023, 1024, 1025, 3000, 4096][i as usize % 7],
        ))
    }));
    for plan in plans {
        same(
            &through(&intervals_flow(), &x, plan),
            &want,
            "interval_stats",
        );
    }
}

#[test]
fn the_histogram_flow_equals_the_blocks_in_every_chunk_plan() {
    let x = fsk_samples(100_000);
    let want = histogram_by_hand(&x);
    let r = records(&want);
    assert_eq!(r.iter().filter(|v| v["type"] == "histogram").count(), 5);
    // Two levels at ±50 kHz of 75 kHz full scale.
    let last: Vec<f64> = r
        .iter()
        .rev()
        .take(2)
        .map(|v| v["center"].as_f64().unwrap())
        .collect();
    assert!((last[0] - 2.0 / 3.0).abs() < 0.02, "{r:?}");
    assert!((last[1] + 2.0 / 3.0).abs() < 0.02, "{r:?}");
    let mut plans: Vec<Option<ChunkPlan>> = vec![None];
    plans.extend((0..20).map(|i| {
        Some(ChunkPlan::new(
            4804 * 100 + i,
            [1, 7, 255, 256, 257, 3000, 4096][i as usize % 7],
        ))
    }));
    for plan in plans {
        same(&through(&histogram_flow(), &x, plan), &want, "histogram");
    }
}

/// One PWM transmission, three copies 15 ms apart (more than the `train_gap_s` of
/// `burst_detect`), in the 433 MHz band at 2 MHz.
fn pwm_scene() -> (Vec<C32>, f64) {
    let mut rng = Pcg32::new(4805, 0);
    let bits: Vec<bool> = (0..40).map(|_| rng.below(2) == 1).collect();
    let placed = [Placed {
        start_s: 0.01,
        transmission: Transmission {
            coding: Coding::Pwm {
                short_us: 300.0,
                long_us: 600.0,
                gap_us: 300.0,
            },
            bits: &bits,
            repeats: 3,
            repeat_gap_us: 15_000.0,
            freq_offset_hz: 190e3,
            level_db: -20.0,
            timing_error: 0.0,
        },
    }];
    let scene = Scene {
        fs: 2e6,
        center_hz: 433.92e6,
        clock_error_ppm: 20.0,
        noise_db: -30.0,
        transmissions: &placed,
        interferers: &[],
        seed: 4806,
    };
    let mut x = vec![C32::default(); 400_000];
    scene.renderer().unwrap().render(&mut x);
    (x, 1e6 / scene.apparent_us(300.0))
}

#[test]
fn both_detectors_give_pwm_and_its_rate_on_a_scene() {
    let (x, rate) = pwm_scene();
    // channelize -> band_pulse_detect -> interval_stats.
    let mut chan = ChannelizeBlock::new(&ChannelizeConfig::default(), &mut VecStorage).unwrap();
    let mut lanes = vec![C32::default(); x.len() / 8 * 16];
    let mut tags = vec![0; x.len() / 8];
    let p = chan
        .process(&x, LanesMut::new(&mut lanes, &mut tags, 16).unwrap())
        .unwrap();
    assert_eq!(p.produced, x.len() / 8);
    let cfg = BandPulseDetectConfig {
        center_hz: 433.92e6,
        ..BandPulseDetectConfig::default()
    };
    let mut det =
        BandPulseDetectBlock::new(&cfg, Rate::hz(250_000).unwrap(), 16, &mut VecStorage).unwrap();
    let mut band = vec![Packet::default(); 4096];
    let p = det
        .process(LanesRef::new(&lanes, &tags, 16).unwrap(), &mut band)
        .unwrap();
    band.truncate(p.produced);
    // burst_detect (pulses) on the whole band.
    let mut bd = BurstDetectBlock::new(
        &BurstDetectConfig {
            output: BurstDetectOutput::Pulses,
            ..BurstDetectConfig::default()
        },
        Rate::hz(2_000_000).unwrap(),
        &mut VecStorage,
    )
    .unwrap();
    let wide = drain!(bd, x);
    for (name, trains) in [("band_pulse_detect", band), ("burst_detect", wide)] {
        let mut iv =
            IntervalStatsBlock::new(&IntervalStatsConfig::default(), &mut VecStorage).unwrap();
        let r = records(&drain!(iv, trains));
        let summaries: Vec<&Value> = r.iter().filter(|v| v["type"] == "intervals").collect();
        assert_eq!(summaries.len(), 3, "{name}: {r:?}");
        for s in summaries {
            assert_eq!(s["coding"], "pwm", "{name}: {s}");
            let got = s["rate_hz"].as_f64().unwrap();
            assert!((got - rate).abs() <= 0.02 * rate, "{name}: {got} {rate}");
        }
    }
}

#[test]
fn the_type_mismatches() {
    let mut doc = intervals_flow();
    doc["edges"] = json!([
        { "from": "iq", "to": "iv" },
        { "from": "iv", "to": "out" }
    ]);
    doc["nodes"].as_object_mut().unwrap().remove("det");
    let mut hist = histogram_flow();
    hist["edges"] = json!([
        { "from": "iq", "to": "hist" },
        { "from": "hist", "to": "out" }
    ]);
    hist["nodes"].as_object_mut().unwrap().remove("fm");
    for d in [doc, hist] {
        let report = Registry::standard().validate_json(&d.to_string(), &BuildOptions::default());
        let e = report.errors.first().expect("an error");
        assert_eq!(e.code, DiagCode::TypeMismatch, "{}", report.to_json());
    }
}
