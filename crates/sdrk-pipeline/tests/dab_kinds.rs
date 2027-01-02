//! The kinds on the frames of a transmission, `field_demux`, `bitfield_parse`, `frame_clock`,
//! `dab_fic_decode` and `dab_demod` (seed 968), and the flow `dab_ensemble` (seed 969):
//!
//! - every kind validates, lists the parameters of its description in the schema, and names the
//!   parameter that it rejects;
//! - a flow of `ofdm_demod`-like soft bits and frame starts equals the blocks in 20 chunk plans,
//!   also behind a gap, where the packets keep the index of the stream;
//! - `dab_ensemble` validates without warnings and gives `DabService` the ensemble of a `cu8`
//!   rendering of the transmitter of the suite.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::needless_pass_by_value,
    clippy::large_stack_frames
)]

use sdrk_blocks::{
    Block, DabFicDecodeBlock, DabFicDecodeConfig, DabService, FieldDemuxBlock, FieldDemuxConfig,
    FrameField, Packet, PacketFlags,
};
use sdrk_io::{BlockMeta, SampleIndex};
use sdrk_kernels::Rate;
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Pipeline, Registry, Report, VecStorage};
use sdrk_proto::dab::FRAME_BITS;
use sdrk_suite::dab::{
    Ensemble, EnsembleAudio, EnsembleProtection, EnsembleService, EnsembleSource, encode_fic,
};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::{Value, json};

fn validate(spec: &Value) -> Report {
    Registry::standard().validate_json(&spec.to_string(), &BuildOptions::default())
}

fn build(spec: &str) -> Pipeline {
    match Registry::standard().build_json(spec, &BuildOptions::default()) {
        Ok(p) => p,
        Err(e) => panic!("{e}"),
    }
}

fn ensemble() -> Ensemble {
    let audio = |subchid, start_cu| EnsembleAudio {
        subchid,
        start_cu,
        protection: EnsembleProtection::Eep {
            option: 0,
            level: 2,
            size: 72,
        },
        ascty: 63,
    };
    let service = |sid, label: &str, a| EnsembleService {
        sid,
        label: label.into(),
        pty: 10,
        components: vec![a],
    };
    Ensemble {
        eid: 0x10BC,
        label: "SDRk".into(),
        services: vec![
            service(0xD210, "Radio Eins", audio(5, 54)),
            service(0xD220, "Radio Zwei", audio(6, 126)),
        ],
    }
}

/// A flow of soft bits and frame starts into `node`.
fn clocked(node: Value, out: Value) -> Value {
    json!({
        "sdrk": 1, "name": "frames",
        "settings": { "max_chunk": 5000 },
        "inputs": {
            "soft": { "type": "f32", "rate_hz": 2_400_000 },
            "starts": { "type": "packets", "rate_hz": 100 }
        },
        "nodes": { "node": node },
        "edges": [
            { "from": "soft", "to": "node" },
            { "from": "starts", "to": "node", "port": "b" },
            { "from": "node", "to": "out" }
        ],
        "outputs": { "out": out }
    })
}

/// A flow of packets through `node`.
fn packets(node: Value) -> Value {
    json!({
        "sdrk": 1, "name": "packets",
        "settings": { "max_chunk": 64 },
        "inputs": { "p": { "type": "packets", "rate_hz": 100 } },
        "nodes": { "node": node },
        "edges": [{ "from": "p", "to": "node" }, { "from": "node", "to": "out" }],
        "outputs": { "out": { "type": "packets", "queue": 4096 } }
    })
}

fn demux(params: Value) -> Value {
    clocked(
        json!({ "kind": "field_demux", "params": params }),
        json!({ "type": "stream", "capacity": 50_000 }),
    )
}

#[test]
fn every_kind_validates_and_lists_its_parameters() {
    let fields = json!([{ "name": "a", "offset": 0, "length": 4 }]);
    let counters = json!([{ "name": "a", "modulo": 4 }]);
    let fic = json!({ "kind": "dab_fic_decode" });
    let text = json!({ "type": "packets", "queue": 4096 });
    let dab = json!({
        "sdrk": 1, "name": "dab",
        "inputs": { "iq": { "type": "c32", "rate_hz": 2_048_000 } },
        "nodes": { "node": { "kind": "dab_demod" } },
        "edges": [
            { "from": "iq", "to": "node" },
            { "from": "node", "to": "bits" },
            { "from": "node", "to": "fic", "from_port": "fic" }
        ],
        "outputs": { "bits": { "type": "stream" }, "fic": { "type": "packets" } }
    });
    let clock = json!({ "kind": "frame_clock", "params": { "period": 10, "counters": counters } });
    let specs = [
        (
            "field_demux",
            demux(json!({ "period": 10, "fields": fields })),
        ),
        (
            "bitfield_parse",
            packets(json!({ "kind": "bitfield_parse" })),
        ),
        ("frame_clock", packets(clock)),
        ("dab_fic_decode", clocked(fic, text)),
        ("dab_demod", dab.clone()),
    ];
    let registry = Registry::standard();
    let schema = registry.json_schema();
    let kinds = schema["properties"]["nodes"]["additionalProperties"]["oneOf"]
        .as_array()
        .unwrap();
    for (kind, spec) in &specs {
        let report = validate(spec);
        assert!(report.is_ok(), "{kind}: {}", report.to_json());
        let mut kinds = kinds.iter().map(|k| &k["properties"]);
        let entry = kinds.find(|p| p["kind"]["const"] == *kind).unwrap();
        let listed = entry["params"]["properties"].as_object();
        let mut listed: Vec<&str> =
            listed.map_or(Vec::new(), |p| p.keys().map(String::as_str).collect());
        let d = registry.factory(kind).unwrap().description();
        let mut described: Vec<&str> = d.params.iter().map(|p| p.name).collect();
        listed.sort_unstable();
        described.sort_unstable();
        assert_eq!(listed, described, "{kind}");
    }

    let error = |spec: &Value| {
        let report = validate(spec);
        assert_eq!(report.errors.len(), 1, "{}", report.to_json());
        (report.errors[0].code, report.errors[0].path.clone())
    };
    let long = json!([{ "name": "a", "offset": 8, "length": 4 }]);
    for (spec, name) in [
        (demux(json!({ "period": 10, "fields": long })), "fields"),
        (
            packets(json!({ "kind": "frame_clock", "params": { "period": 10,
                "counters": [{ "name": "frame", "modulo": 4 }] } })),
            "counters",
        ),
        (
            packets(json!({ "kind": "bitfield_parse", "params": { "table": "none" } })),
            "table",
        ),
    ] {
        assert_eq!(error(&spec).1, format!("nodes.node.params.{name}"));
    }
    let missing = demux(json!({ "period": 10 }));
    assert_eq!(error(&missing).0, DiagCode::MissingParam);
    let mut slow = dab;
    slow["inputs"]["iq"]["rate_hz"] = json!(2_000_000);
    assert!(!validate(&slow).is_ok());
}

/// Pushes the soft bits and the starts that lie in them, and reads the output `out`.
fn run<T>(
    p: &mut Pipeline,
    soft: &[f32],
    starts: &[Packet],
    sizes: &mut dyn Iterator<Item = usize>,
    read: impl Fn(&mut Pipeline) -> Vec<T>,
) -> Vec<T> {
    let (mut at, mut tag, mut out) = (0, 0, Vec::new());
    while at < soft.len() {
        let end = soft.len().min(at + sizes.next().unwrap());
        let n = starts[tag..]
            .iter()
            .take_while(|s| s.index < end as u64)
            .count();
        p.push_packets("starts", &starts[tag..tag + n]).unwrap();
        p.push("soft", InputData::F32(&soft[at..end])).unwrap();
        (at, tag) = (end, tag + n);
        out.extend(read(p));
    }
    out
}

fn read_packets(p: &mut Pipeline) -> Vec<Packet> {
    let mut buf = vec![Packet::EMPTY; 4096];
    let n = p.read_packets("out", &mut buf).unwrap();
    buf.truncate(n);
    buf
}

fn field(name: &str, offset: usize, length: usize, every: u32) -> FrameField<'_> {
    FrameField {
        name,
        offset,
        length,
        every,
    }
}

/// The soft bits of two frames of the ensemble behind 300 others, and their starts.
fn fic_frames() -> (Vec<f32>, Vec<Packet>) {
    let mut source = EnsembleSource::new(968, ensemble(), None, 0);
    let mut rng = Pcg32::new(968, 1);
    let mut soft: Vec<f32> = (0..300 + 2 * FRAME_BITS)
        .map(|_| rng.next_f64() as f32 - 0.5)
        .collect();
    let starts = [300, 300 + FRAME_BITS];
    for s in starts {
        let bits = encode_fic(&source.next_frame().fibs);
        for (to, b) in soft[s..].iter_mut().zip(bits) {
            *to = if b { 1.0 } else { -1.0 };
        }
    }
    let start = |s| Packet::new(s as u64, PacketFlags::NONE, &[]).unwrap();
    (soft, starts.map(start).to_vec())
}

#[test]
fn the_flow_equals_the_blocks_in_every_chunk() {
    let (soft, starts) = fic_frames();
    let rate = Rate::hz(2_400_000).unwrap();
    let mut block =
        DabFicDecodeBlock::new(&DabFicDecodeConfig::default(), rate, &mut VecStorage).unwrap();
    let mut want = vec![Packet::EMPTY; 4096];
    let p = block.process((&soft, &starts), &mut want).unwrap();
    assert_eq!((p.consumed, block.fibs_ok()), (soft.len(), 24));
    want.truncate(p.produced);

    let fic = clocked(
        json!({ "kind": "dab_fic_decode" }),
        json!({ "type": "packets", "queue": 4096 }),
    )
    .to_string();
    let fields = json!([{ "name": "a", "offset": 10, "length": 300 },
        { "name": "b", "offset": 500, "length": 7, "every": 2 }]);
    let cut = demux(json!({ "period": 1000, "fields": fields })).to_string();
    let read_soft = |p: &mut Pipeline| {
        let mut buf = vec![0.0f32; 50_000];
        let n = p.read_stream("out", &mut buf).unwrap();
        buf.truncate(n);
        buf
    };
    let list = [field("a", 10, 300, 1), field("b", 500, 7, 2)];
    let cfg = FieldDemuxConfig {
        period: 1000,
        fields: &list,
        ..FieldDemuxConfig::default()
    };
    let mut block = FieldDemuxBlock::new(&cfg, &mut VecStorage).unwrap();
    let mut want_soft = vec![0.0; soft.len()];
    let p = block.process((&soft, &starts), &mut want_soft).unwrap();
    assert_eq!(p.consumed, soft.len());
    want_soft.truncate(p.produced);

    for k in 0..20 {
        let plan = ChunkPlan::new(968 * 100 + k, [97, 1000, 2304, 5000][k as usize % 4]);
        let got = run(
            &mut build(&fic),
            &soft,
            &starts,
            &mut plan.sizes(),
            read_packets,
        );
        assert_eq!(got, want, "dab_fic_decode, {plan:?}");
        let plan = ChunkPlan::new(968 * 100 + k, [97, 1000, 2304, 5000][k as usize % 4]);
        let got = run(
            &mut build(&cut),
            &soft,
            &starts,
            &mut plan.sizes(),
            read_soft,
        );
        assert!(got == want_soft, "field_demux, {plan:?}");
    }
}

#[test]
fn the_flow_dab_ensemble_gives_the_table_of_the_ensemble() {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/flows/dab_ensemble.json"
    ))
    .unwrap();
    let report = Registry::standard().validate_json(&text, &BuildOptions::default());
    assert!(
        report.is_ok() && report.warnings.is_empty(),
        "{}",
        report.to_json()
    );
    let sent = ensemble();
    let mut source = EnsembleSource::new(969, sent.clone(), None, 0);
    let mut iq = Vec::new();
    for _ in 0..14 {
        for v in source.next_frame().frame.samples {
            // The peaks of the symbols are about 100 times the mean of a carrier.
            let level = |v: f32| (127.5 + 127.5 * 0.7 * v).round().clamp(0.0, 255.0) as u8;
            iq.extend([level(v.re), level(v.im)]);
        }
    }
    let mut p = build(&text);
    let mut table = DabService::new(&mut VecStorage).unwrap();
    table.select_id(0xD220);
    let mut buf = vec![Packet::EMPTY; 1024];
    let mut count = 0;
    for chunk in iq.chunks(2 * 8192) {
        p.push("rf", InputData::Raw(chunk)).unwrap();
        let n = p.read_packets("fic", &mut buf).unwrap();
        for packet in &buf[..n] {
            table.update(packet).unwrap();
        }
        count += n;
    }
    assert!(count > 100, "{count} texts");
    assert!(table.is_complete());
    assert_eq!(table.ensemble_id(), Some(sent.eid));
    assert_eq!(table.ensemble_label(), sent.label);
    let got: Vec<(u32, String)> = table.services().map(|s| (s.sid, s.label.into())).collect();
    let want: Vec<(u32, String)> = sent
        .services
        .iter()
        .map(|s| (s.sid, s.label.clone()))
        .collect();
    assert_eq!(got, want);
    assert_eq!(
        table.selected().map(|s| (s.start_cu, s.kbps())),
        Some((126, 96))
    );
}

#[test]
fn a_flow_without_a_reader_of_the_texts_gives_every_soft_bit() {
    let mut source = EnsembleSource::new(969, ensemble(), None, 0);
    let iq: Vec<_> = (0..4)
        .flat_map(|_| source.next_frame().frame.samples)
        .collect();
    let bits = |max_chunk: usize| {
        let spec = json!({
            "sdrk": 1, "name": "bits",
            "settings": { "max_chunk": max_chunk },
            "inputs": { "rf": { "type": "c32", "rate_hz": 2_048_000 } },
            "nodes": { "dab": { "kind": "dab_demod" } },
            "edges": [{ "from": "rf", "to": "dab" }, { "from": "dab", "to": "bits" }],
            "outputs": { "bits": { "type": "stream", "capacity": 1_000_000 } }
        });
        let mut p = build(&spec.to_string());
        for chunk in iq.chunks(max_chunk) {
            p.push("rf", InputData::C32(chunk)).unwrap();
        }
        let mut out = vec![0.0f32; 1_000_000];
        let n = p.read_stream("bits", &mut out).unwrap();
        out.truncate(n);
        out
    };
    let want = bits(16_384);
    assert!(want.len() > 400_000, "{}", want.len());
    for max_chunk in [64, 700, 2552] {
        assert!(bits(max_chunk) == want, "{max_chunk}");
    }
}

#[test]
fn the_frame_starts_keep_the_index_of_the_stream_over_a_gap() {
    let (soft, starts) = fic_frames();
    let fic = clocked(
        json!({ "kind": "dab_fic_decode" }),
        json!({ "type": "packets", "queue": 4096 }),
    );
    let mut p = build(&fic.to_string());
    let mut got = Vec::new();
    // The input begins at 7000, and 1_000_000 soft bits are missing before the second run.
    for base in [7000u64, 1_500_000] {
        let moved: Vec<Packet> = (starts.iter())
            .map(|s| Packet::new(base + s.index, PacketFlags::NONE, &[]).unwrap())
            .collect();
        let mut tag = 0;
        for (k, x) in soft.chunks(5000).enumerate() {
            let from = base + k as u64 * 5000;
            let meta = BlockMeta {
                start: SampleIndex(from),
                ..BlockMeta::default()
            };
            let end = from + x.len() as u64;
            let n = moved[tag..].iter().take_while(|s| s.index < end).count();
            if k == 0 {
                // The gap empties the queue of the packets too: first the samples, then the start.
                p.push_with_meta("soft", InputData::F32(&x[..300]), &meta)
                    .unwrap();
                p.push_packets("starts", &moved[..n]).unwrap();
                p.push("soft", InputData::F32(&x[300..])).unwrap();
            } else {
                p.push_packets("starts", &moved[tag..tag + n]).unwrap();
                p.push_with_meta("soft", InputData::F32(x), &meta).unwrap();
            }
            tag += n;
            got.extend(read_packets(&mut p));
        }
    }
    let (first, second) = got.split_at(got.len() / 2);
    assert!(first.len() > 50, "{} texts", first.len());
    assert_eq!(first[0].index, 7300);
    for (a, b) in first.iter().zip(second) {
        assert_eq!((a.index + 1_493_000, a.data()), (b.index, b.data()));
    }
}
