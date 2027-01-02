//! The stack guard of R061 (#444): every kernel and every block kind runs once on a thread whose
//! stack is [`STACK`] bytes, so that frames beyond the 4 KiB of R061 that add up to more fail
//! here (the thread overflows its stack and the test binary aborts) instead of on a
//! microcontroller or in WASM. `clippy::large_stack_frames` reads the unoptimised MIR and does
//! not see the frames of an optimised build; this test runs in the profiles `emulated` and
//! `release` in the pull request CI (`tree.yml`, job `small_stack`). Builds with debug
//! assertions (the `dev` profile) skip it: there the crates below the backend are not
//! optimised and their frames are not what R061 bounds.
//!
//! - The kernels: every case of the suite (`sdrk_suite::all_cases`: a case per kernel, R100,
//!   and the end-to-end chains), the cases the embedded targets run.
//! - The blocks: one node of every kind of the registry, for each precision whose types its
//!   ports take, built from its description (see [`flow`], the required parameters from
//!   [`required`]; a frame port behind a `spectrum` node of 64 points) and fed with [`SAMPLES`]
//!   samples in chunks of [`CHUNK`]. The test fails if a
//!   flow does not build or run, or a kind runs in neither precision.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::collections::BTreeSet;

use sdrk::blocks::{BlockDescription, PortType, all_descriptions};
use sdrk::pipeline::{BuildOptions, InputData, Packet, PacketFlags, Pipeline, Registry};
use sdrk::testkit::arena::Arena;
use sdrk::{C32, CQ15, ComplexSample, Q15};
use sdrk_suite::{StdReporter, Tier, all_cases, run_suite};
use serde_json::{Map, Value, json};

/// The stack of the thread: 64 KiB. The embedded targets give their stack the rest of their RAM
/// (MiB on the QEMU boards, hundreds of KiB on the ESP32 boards), so 64 KiB is the smaller one.
const STACK: usize = 64 * 1024;
/// Input samples per run of a block.
const SAMPLES: usize = 4096;
/// Samples per `push`, the `max_chunk` of the flows.
const CHUNK: usize = 512;
/// The sample rate of the inputs (see [`rate_hz`]).
const RATE_HZ: u32 = 240_000;

/// Runs `f` on a thread with a stack of [`STACK`] bytes.
fn on_small_stack<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    std::thread::Builder::new()
        .name("small-stack".into())
        .stack_size(STACK)
        .spawn(f)
        .expect("thread")
        .join()
        .expect("the run on the small stack panicked")
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "R061 bounds the optimised frames; the dev build runs the crates below the backend \
              unoptimised (the kernel suite needs 256 KiB there), so this guard runs in the \
              profiles `emulated` and `release`"
)]
fn every_kernel_runs_on_a_small_stack() {
    let summary = on_small_stack(|| {
        let mut mem = vec![0u8; 256 * 1024];
        let mut arena = Arena::new(&mut mem);
        run_suite(all_cases(), Tier::Full, &mut arena, &mut StdReporter::new())
    });
    assert_eq!(summary.failed, 0);
    assert_eq!(summary.passed as usize, all_cases().len());
}

/// A value for the required parameter `name` of a node at [`RATE_HZ`].
fn required(name: &str) -> Value {
    match name {
        "symbol_rate_hz" => json!(4800),
        "deviation_hz" => json!(2400),
        "frequency_hz" => json!(1000),
        "factor" | "decimation" | "interpolation" => json!(2),
        "cutoff_hz" => json!(20_000),
        "transition_hz" => json!(10_000),
        // `guard_len` of `ofdm_sync`: a quarter of the 64 points.
        "samples" | "length" | "guard_len" => json!(16),
        "samples_per_symbol" => json!(8),
        "fft_size" => json!(64),
        "bins" => json!(32),
        "pi" => json!(4660),
        "format" => json!("cs16"),
        "channel" => json!(0),
        "max_offset_hz" => json!(500),
        "rate_out_hz" => json!(48_000),
        // `ofdm_sync`: a frame of a null symbol and four symbols, a reference of 64 lanes.
        "frame" => json!([
            { "len": 80, "keep": false },
            { "len": 80, "keep": true },
            { "len": 80, "keep": true },
            { "len": 80, "keep": true },
            { "len": 80, "keep": true }
        ]),
        // `field_demux` and `frame_clock`: a frame of 80 samples with one field.
        "period" => json!(80),
        "fields" => json!([{ "name": "a", "offset": 0, "length": 16 }]),
        "reference" => json!(vec![[1.0, 0.0]; 64]),
        other => panic!("no value for the required parameter {other}"),
    }
}

/// The parameters whose defaults exceed the limits that the required values above set:
/// `ofdm_sync` searches at most `fft_size / 2 - 1` carriers and keeps its window at most
/// `guard_len / 2` samples inside the guard interval.
fn limits(kind: &str) -> Vec<(&'static str, Value)> {
    match kind {
        "ofdm_sync" => vec![("max_integer_offset", json!(8)), ("guard_margin", json!(4))],
        _ => Vec::new(),
    }
}

/// The sample rate of the flow of `kind`: the rates the kinds need (`adsb_decode` 2 MHz,
/// `dab_demod` 2.048 MHz, the
/// stereo audio filter of `fm_stereo_demod`, the default filters of SSB), 240 kHz (above the
/// lowest rate of the FM and RDS blocks) for the others.
fn rate_hz(kind: &str) -> u32 {
    match kind {
        "adsb_decode" | "band_pulse_detect" => 2_000_000,
        "fm_stereo_demod" => 480_000,
        "dab_demod" => 2_048_000,
        "ssb_demod" | "ssb_mod" => 48_000,
        _ => RATE_HZ,
    }
}

/// The stream type of a port type at `precision`, if a pipeline input can deliver it.
fn stream_type(t: PortType, precision: &str) -> Option<&'static str> {
    match (t, precision) {
        (PortType::C32, "f32") => Some("c32"),
        (PortType::F32, "f32") => Some("f32"),
        (PortType::CQ15, "q15") => Some("cq15"),
        (PortType::Q15, "q15") => Some("q15"),
        _ => None,
    }
}

/// The node that turns a stream of type `from` into `to` of the same precision; `None` when
/// the types are equal.
fn conversion(from: &str, to: &str) -> Option<(&'static str, Value)> {
    match (from, to) {
        ("c32", "f32") | ("cq15", "q15") => Some(("real_part", json!({}))),
        ("f32", "c32") | ("q15", "cq15") => Some(("to_complex", json!({}))),
        _ => None,
    }
}

/// The flow of one node of `desc` with the parameters `params` at `precision`, or `None` if no
/// input can feed one of its ports at that precision.
///
/// Every stream port is fed from the one stream input `i` (one clock), through `real_part` or
/// `to_complex` where its type differs from the first stream port, a lane port through
/// `to_lanes` (64 lanes; `channelize` for `band_pulse_detect`, whose step rate must be high),
/// a packet port from a packet input of its own. A lane output goes through `channel_select`
/// (lane 0). `convert` and `convert_out` are the nodes that an input and an output with a
/// `format` (cs16) add around a `scale` node.
#[allow(
    clippy::large_stack_frames,
    reason = "the unoptimised temporaries of `json!`; the frame runs on the small stack too"
)]
fn flow(desc: &BlockDescription, params: &Value, precision: &str) -> Option<Value> {
    let rate = rate_hz(desc.kind);
    let mut inputs = Map::new();
    let mut nodes = Map::new();
    let mut edges = Vec::new();
    let mut outputs = Map::new();
    let raw = matches!(desc.kind, "convert" | "convert_out");
    if raw {
        inputs.insert("i".into(), json!({ "format": "cs16", "rate_hz": rate }));
        nodes.insert("n".into(), json!({ "kind": "scale", "params": {} }));
        outputs.insert(
            "o".into(),
            json!({ "type": "stream", "format": "cs16", "drop": "drop_oldest" }),
        );
        edges.push(json!({ "from": "i", "to": "n" }));
        edges.push(json!({ "from": "n", "to": "o" }));
        return Some(json!({
            "sdrk": 1,
            "name": desc.kind,
            "settings": { "precision": precision, "max_chunk": CHUNK },
            "inputs": inputs,
            "nodes": nodes,
            "edges": edges,
            "outputs": outputs
        }));
    }
    let mut main: Option<&'static str> = None;
    let mut params = params.clone();
    for (k, port) in desc.inputs.iter().enumerate() {
        let mut edge = json!({ "to": "n" });
        if desc.inputs.len() > 1 {
            edge["port"] = json!(if k == 0 { "a" } else { "b" });
        }
        let stream = port.types.iter().find_map(|&t| stream_type(t, precision));
        let lanes = precision == "f32" && port.types.iter().any(PortType::is_lanes);
        let packets = port.types.contains(&PortType::Packets);
        let frames = port
            .types
            .iter()
            .any(|t| matches!(t, PortType::Frame { .. }));
        if let Some(ty) = stream {
            let first = *main.get_or_insert(ty);
            if !inputs.contains_key("i") {
                inputs.insert("i".into(), json!({ "type": first, "rate_hz": rate }));
            }
            let mut from = "i".to_string();
            if let Some((kind, p)) = conversion(first, ty) {
                from = format!("conv_{}", port.name);
                nodes.insert(from.clone(), json!({ "kind": kind, "params": p }));
                edges.push(json!({ "from": "i", "to": from }));
            }
            edge["from"] = json!(from);
        } else if lanes {
            main.get_or_insert("c32");
            inputs.insert("i".into(), json!({ "type": "c32", "rate_hz": rate }));
            let head = format!("lanes_{}", port.name);
            let node = if desc.kind == "band_pulse_detect" {
                json!({ "kind": "channelize", "params": {} })
            } else {
                json!({ "kind": "to_lanes", "params": { "fft_size": 64 } })
            };
            nodes.insert(head.clone(), node);
            edges.push(json!({ "from": "i", "to": head }));
            edge["from"] = json!(head);
        } else if frames {
            // Frames of 64 values from `spectrum`; the node takes them with its `fft_size`.
            let ty = if precision == "f32" { "c32" } else { "cq15" };
            main.get_or_insert(ty);
            inputs.insert("i".into(), json!({ "type": ty, "rate_hz": rate }));
            let head = format!("spectrum_{}", port.name);
            nodes.insert(
                head.clone(),
                json!({ "kind": "spectrum", "params": { "fft_size": 64 } }),
            );
            edges.push(json!({ "from": "i", "to": head }));
            edge["from"] = json!(head);
            params["fft_size"] = json!(64);
        } else if packets {
            let name = format!("p_{}", port.name);
            let mut spec = json!({ "type": "packets" });
            if desc.inputs.len() == 1 {
                spec["rate_hz"] = json!(rate);
            }
            inputs.insert(name.clone(), spec);
            edge["from"] = json!(name);
        } else {
            return None;
        }
        edges.push(edge);
    }
    nodes.insert("n".into(), json!({ "kind": desc.kind, "params": params }));
    for port in desc.outputs {
        let out = format!("o_{}", port.name);
        // A port of packets or a stream (`additive_scramble`) gives what its input takes.
        let first = if main.is_some() {
            port.types.iter().find(|t| **t != PortType::Packets)
        } else {
            None
        };
        let spec = match first.or(port.types.first())? {
            PortType::Frame { .. } => {
                json!({ "type": "frames", "queue": 2, "drop": "drop_oldest" })
            }
            PortType::Packets => json!({ "type": "packets", "drop": "drop_oldest" }),
            _ => json!({ "type": "stream", "drop": "drop_oldest" }),
        };
        let mut edge = json!({ "from": "n" });
        if desc.outputs.len() > 1 {
            edge["from_port"] = json!(port.name);
        }
        if port.types.iter().all(PortType::is_lanes) {
            let tail = format!("lane_{}", port.name);
            nodes.insert(
                tail.clone(),
                json!({ "kind": "channel_select", "params": { "channel": 0 } }),
            );
            edge["to"] = json!(tail);
            edges.push(edge);
            edge = json!({ "from": tail });
        }
        edge["to"] = json!(out);
        outputs.insert(out, spec);
        edges.push(edge);
    }
    Some(json!({
        "sdrk": 1,
        "name": desc.kind,
        "settings": { "precision": precision, "max_chunk": CHUNK },
        "inputs": inputs,
        "nodes": nodes,
        "edges": edges,
        "outputs": outputs
    }))
}

/// A test signal of `n` samples (a tone, a slow chirp and a second tone), complex.
fn signal(n: usize) -> Vec<C32> {
    (0..n)
        .map(|i| {
            let t = i as f32;
            C32::new(
                0.4 * (0.031 * t).cos() + 0.2 * (0.0003 * t * t).sin(),
                0.4 * (0.031 * t).sin() - 0.2 * (0.17 * t).cos(),
            )
        })
        .collect()
}

/// Pushes [`SAMPLES`] samples (raw: cs16 bytes; packets: one small packet per chunk) to the
/// input `name` of type `ty`.
fn feed(p: &mut Pipeline, name: &str, ty: &str) -> Result<(), String> {
    let x = signal(SAMPLES);
    let q = |v: f32| Q15((v * 32767.0) as i16);
    for part in x.chunks(CHUNK) {
        let pushed = match ty {
            "c32" => p.push(name, InputData::C32(part)),
            "f32" => {
                let r: Vec<f32> = part.iter().map(|c| c.re).collect();
                p.push(name, InputData::F32(&r))
            }
            "cq15" => {
                let c: Vec<CQ15> = part.iter().map(|c| CQ15::new(q(c.re), q(c.im))).collect();
                p.push(name, InputData::CQ15(&c))
            }
            "q15" => {
                let r: Vec<Q15> = part.iter().map(|c| q(c.re)).collect();
                p.push(name, InputData::Q15(&r))
            }
            "raw" => {
                let b: Vec<u8> = part
                    .iter()
                    .flat_map(|c| {
                        let (re, im) = (q(c.re).0.to_le_bytes(), q(c.im).0.to_le_bytes());
                        [re[0], re[1], im[0], im[1]]
                    })
                    .collect();
                p.push(name, InputData::Raw(&b))
            }
            "packets" => {
                let pk = [Packet::new(0, PacketFlags::NONE, &[0x5a, 0x0f, 0xc3, 0x81])
                    .map_err(|e| e.to_string())?];
                p.push_packets(name, &pk)
            }
            other => return Err(format!("no input of type {other}")),
        };
        pushed.map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Builds the flow `doc` and feeds every input; `Err` with the reason if it does not build or
/// run.
fn run(doc: &Value) -> Result<(), String> {
    let mut p = Registry::standard()
        .build_json(&doc.to_string(), &BuildOptions::default())
        .map_err(|e| e.to_string())?;
    let inputs = doc["inputs"].as_object().ok_or("no inputs")?;
    for (name, spec) in inputs {
        feed(&mut p, name, spec["type"].as_str().unwrap_or("raw"))?;
    }
    Ok(())
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "R061 bounds the optimised frames; the dev build runs the crates below the backend \
              unoptimised (the kernel suite needs 256 KiB there), so this guard runs in the \
              profiles `emulated` and `release`"
)]
fn every_block_kind_runs_on_a_small_stack() {
    let (ran, failed) = on_small_stack(|| {
        let mut ran = BTreeSet::new();
        let mut failed = Vec::new();
        for desc in all_descriptions() {
            let mut params = Map::new();
            for name in desc.required {
                params.insert((*name).into(), required(name));
            }
            for (name, value) in limits(desc.kind) {
                params.insert(name.into(), value);
            }
            let params = Value::Object(params);
            for precision in ["f32", "q15"] {
                let Some(doc) = flow(desc, &params, precision) else {
                    continue;
                };
                match run(&doc) {
                    Ok(()) => {
                        ran.insert(desc.kind);
                    }
                    Err(e) => failed.push(format!("{} ({precision}): {e}", desc.kind)),
                }
            }
        }
        (ran, failed)
    });
    let missing: Vec<&str> = all_descriptions()
        .iter()
        .map(|d| d.kind)
        .filter(|k| !ran.contains(k))
        .collect();
    assert!(
        missing.is_empty() && failed.is_empty(),
        "kinds that ran in no precision: {missing:?}\n{}",
        failed.join("\n")
    );
}
