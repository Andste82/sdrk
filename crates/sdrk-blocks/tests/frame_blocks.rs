//! The blocks that work on the frames of a transmission:
//!
//! - `field_demux` (seed 963): the fields of every DAB layout hold the bits that a model places
//!   there, a change of the window takes the next frame, the starts of port b align the period
//!   and a frame cut short is filled with erasures;
//! - `frame_clock` (seed 966): the predicted starts lie within one sample of the true ones
//!   behind gaps and jitter, `lost` after `max_misses`, a counter set from a field;
//! - `bitfield_parse`: the texts of `parse`, the flags of the packets, little room;
//! - block-size invariance of these and of `dab_fic_decode` and `dab_demod` (seed 967) in 20
//!   chunk plans with random room for the output and the packets;
//! - parameters, `reset`, exact storage.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

mod common;
#[path = "common/dab.rs"]
mod configs;

use common::{VecStorage, check_exact_storage};
use sdrk_blocks::{
    BitfieldParseBlock, BitfieldParseConfig, Block, Clocked, Counter, DabDemodBlock,
    DabDemodConfig, DabFicDecodeBlock, DabFicDecodeConfig, DabService, Error, FieldDemuxBlock,
    FieldDemuxConfig, FrameClockBlock, FrameClockConfig, FrameField, OfdmModBlock, Packet,
    PacketFlags, Packets, ParamValue,
};
use sdrk_kernels::{C32, Delay, Rate};
use sdrk_proto::bit_fields::{Fields, parse};
use sdrk_proto::dab::{self, FRAME_BITS, MODE_I, cif_field, subchannel_field};
use sdrk_testkit::Pcg32;
use sdrk_testkit::golden::{self, Array};

fn start(index: u64) -> Packet {
    Packet::new(index, PacketFlags::NONE, &[]).unwrap()
}

fn field(name: &str, offset: usize, length: usize) -> FrameField<'_> {
    FrameField {
        name,
        offset,
        length,
        every: 1,
    }
}

/// A block with a stream and packets at the input over the whole input in calls of random length
/// with random room: the output. Every packet is handed over with its sample.
fn run_clocked<B, T>(
    b: &mut B,
    soft: &[f32],
    starts: &[Packet],
    mut step: impl FnMut() -> (usize, usize),
) -> Vec<T>
where
    B: Block<In = Clocked<f32, Packets>>,
    B::Out: for<'a> Room<'a, T>,
    T: Copy + Default,
{
    let (mut at, mut tag, mut out) = (0, 0, Vec::new());
    loop {
        let (n, room) = step();
        let end = (at + n).min(soft.len());
        let mut buf = vec![T::default(); room];
        let known = starts[tag..]
            .iter()
            .take_while(|p| p.index < end as u64)
            .count();
        let input = (&soft[at..end], &starts[tag..tag + known]);
        let p = b.process(input, B::Out::slice(&mut buf)).unwrap();
        out.extend_from_slice(&buf[..p.produced]);
        at += p.consumed;
        tag += b.consumed_packets();
        if at == soft.len() && p.produced == 0 && room > 0 {
            return out;
        }
    }
}

/// The output slice of a block with one port.
trait Room<'a, T>: sdrk_blocks::Ports {
    fn slice(buf: &'a mut [T]) -> Self::Mut<'a>;
}
impl<'a> Room<'a, f32> for f32 {
    fn slice(buf: &'a mut [f32]) -> &'a mut [f32] {
        buf
    }
}
impl<'a> Room<'a, Packet> for Packets {
    fn slice(buf: &'a mut [Packet]) -> &'a mut [Packet] {
        buf
    }
}

fn demux(cfg: &FieldDemuxConfig<'_>) -> FieldDemuxBlock<VecStorage> {
    FieldDemuxBlock::new(cfg, &mut VecStorage).unwrap()
}

fn random_soft(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = Pcg32::new(seed, 1);
    (0..n).map(|_| rng.next_f64() as f32 - 0.5).collect()
}

#[test]
fn every_dab_layout_cuts_its_bits() {
    let soft = random_soft(963, 3 * FRAME_BITS + 1000);
    let lag = 700;
    let starts = [start(lag as u64)];
    let cif: Vec<dab::FrameField> = (0..4).map(|k| cif_field(k).unwrap()).collect();
    let part = subchannel_field(54, 72).unwrap();
    let names = ["a", "b", "c", "d"];
    let whole: Vec<FrameField<'_>> = (names.iter().zip(&cif))
        .map(|(n, f)| field(n, f.offset, f.length))
        .collect();
    let layouts: [(Vec<FrameField<'_>>, usize, usize); 4] = [
        (
            vec![field("fic", dab::FIC_FIELD.offset, dab::FIC_FIELD.length)],
            0,
            0,
        ),
        (whole.clone(), 0, 0),
        (vec![whole[2]], 0, 0),
        (whole, part.offset, part.length),
    ];
    for (fields, offset, length) in &layouts {
        let cfg = FieldDemuxConfig {
            period: FRAME_BITS,
            fields,
            offset: *offset,
            length: *length,
        };
        let got: Vec<f32> = run_clocked(&mut demux(&cfg), &soft, &starts, || (50_000, 7_000));
        let mut want = Vec::new();
        for frame in soft[lag..].chunks(FRAME_BITS) {
            for f in fields {
                let n = if *length == 0 { f.length } else { *length };
                let from = (f.offset + offset).min(frame.len());
                want.extend_from_slice(&frame[from..(from + n).min(frame.len())]);
            }
        }
        common::same_bits(&got, &want, "layout");
    }
}

#[test]
fn a_change_takes_the_next_frame_and_a_start_aligns_the_period() {
    let soft: Vec<f32> = (0..100u8).map(f32::from).collect();
    let fields = [field("x", 2, 3), field("y", 8, 2)];
    let cfg = FieldDemuxConfig {
        period: 20,
        fields: &fields,
        ..FieldDemuxConfig::default()
    };
    let mut b = demux(&cfg);
    let mut out = [0.0; 64];
    // The start at 50 cuts the frame from 43 on; the one at 3 and its repetition begin one.
    let starts = [start(3), start(3), start(50)];
    let p = b.process((&soft[..10], &starts), &mut out).unwrap();
    assert_eq!((p.consumed, p.produced, b.consumed_packets()), (10, 3, 2));
    assert_eq!(out[..3], [5.0, 6.0, 7.0]);
    b.set_param("offset", ParamValue::I64(1)).unwrap();
    assert_eq!(b.param("offset").unwrap(), ParamValue::I64(1));
    let p = b.process((&soft[10..], &starts[2..]), &mut out).unwrap();
    assert_eq!((p.consumed, b.consumed_packets()), (90, 1));
    assert_eq!(
        out[..p.produced],
        [
            11.0, 12.0, // the old window to the end of its frame
            26.0, 27.0, 28.0, 32.0, 33.0, // the frame at 23, moved by 1
            46.0, 47.0, 48.0, 0.0, 0.0, // the frame at 43, cut at 50
            53.0, 54.0, 55.0, 59.0, 60.0, // the frame at 50
            73.0, 74.0, 75.0, 79.0, 80.0, 93.0, 94.0, 95.0, 99.0
        ]
    );
    assert_eq!(b.reading(0), Some(("frames", 6.0)));
    assert_eq!(b.reading(1), Some(("cut", 1.0)));
    // The fields would overlap or leave the frame.
    for (name, v) in [("length", 7), ("offset", 11)] {
        let v = ParamValue::I64(v);
        assert!(b.check_param(name, &v).is_err() && b.set_param(name, v).is_err());
    }
    assert_eq!(
        b.set_param("period", ParamValue::I64(9)),
        Err(Error::ReadOnlyParameter)
    );
}

#[test]
fn every_second_frame_and_the_index_maps() {
    let soft: Vec<f32> = (0..90u8).map(f32::from).collect();
    let fields = [
        field("x", 1, 2),
        FrameField {
            every: 2,
            ..field("y", 5, 3)
        },
    ];
    let cfg = FieldDemuxConfig {
        period: 10,
        fields: &fields,
        ..FieldDemuxConfig::default()
    };
    let mut b = demux(&cfg);
    let mut out = [0.0; 64];
    // The maps of the state behind 24 samples tell where the later outputs come from.
    let p = b.process((&soft[..24], &[start(4)]), &mut out).unwrap();
    assert_eq!(out[..p.produced], [5.0, 6.0, 9.0, 10.0, 11.0, 15.0, 16.0]);
    let mut ahead = demux(&cfg);
    let all: Vec<f32> = run_clocked(&mut ahead, &soft, &[start(4)], || (64, 64));
    for (i, &v) in all.iter().enumerate().skip(7) {
        let at = b.input_position(i as u64).unwrap();
        assert_eq!(at, Delay::new(v as u64, 1).unwrap(), "output {i}");
        assert_eq!(b.map_index(v as u64), i as u64, "input {v}");
    }
    b.reset();
    let again = b.process((&soft[..24], &[start(4)]), &mut out).unwrap();
    assert_eq!(again, p);
}

#[test]
fn the_packets_count_from_the_origin() {
    let fields = [field("x", 0, 2)];
    let cfg = FieldDemuxConfig {
        period: 5,
        fields: &fields,
        ..FieldDemuxConfig::default()
    };
    let mut b = demux(&cfg);
    b.set_packet_origin(1000);
    let soft: Vec<f32> = (0..8u8).map(f32::from).collect();
    let mut out = [0.0; 8];
    // The first start lies before the stream.
    let starts = [start(999), start(1002)];
    let p = b.process((&soft, &starts), &mut out).unwrap();
    assert_eq!(
        (b.consumed_packets(), &out[..p.produced]),
        (2, &[2.0, 3.0, 7.0][..])
    );
}

#[test]
fn a_frame_needs_named_fields_in_their_order() {
    let ok = field("a", 0, 4);
    let bad: [&[FrameField<'_>]; 7] = [
        &[],
        &[field("", 0, 4)],
        &[ok, field("a", 4, 4)],
        &[ok, field("b", 3, 4)],
        &[field("b", 4, 4), ok],
        &[field("a", 7, 4)],
        &[FrameField { every: 0, ..ok }],
    ];
    for fields in bad {
        let cfg = FieldDemuxConfig {
            period: 10,
            fields,
            ..FieldDemuxConfig::default()
        };
        let e = cfg.validate();
        assert!(
            matches!(e, Err(Error::InvalidParameter { name: "fields", .. })),
            "{fields:?}: {e:?}"
        );
    }
    let fields = [ok, field("b", 4, 4)];
    let cfg = FieldDemuxConfig {
        period: 10,
        fields: &fields,
        ..FieldDemuxConfig::default()
    };
    check_exact_storage(
        FieldDemuxBlock::<VecStorage>::storage_bytes(&cfg).unwrap(),
        |s| FieldDemuxBlock::new(&cfg, s).map(|_| ()),
    );
}

static COUNTERS: [Counter<'static>; 2] = [
    Counter {
        name: "high",
        modulo: 20,
    },
    Counter {
        name: "low",
        modulo: 250,
    },
];

fn clock(period: f64, max_misses: u32) -> FrameClockBlock<VecStorage> {
    let cfg = FrameClockConfig {
        period,
        counters: &COUNTERS,
        step: 4,
        max_misses,
        ..FrameClockConfig::default()
    };
    FrameClockBlock::new(&cfg, &mut VecStorage).unwrap()
}

fn all(b: &mut FrameClockBlock<VecStorage>, starts: &[Packet]) -> Vec<(u64, String)> {
    let mut out = vec![Packet::EMPTY; 4 * starts.len() + 64];
    let p = b.process(starts, &mut out).unwrap();
    assert_eq!(p.consumed, starts.len());
    (out[..p.produced].iter())
        .map(|p| (p.index, String::from_utf8(p.data().to_vec()).unwrap()))
        .collect()
}

#[test]
fn the_clock_predicts_missing_frames_within_one_sample() {
    let mut rng = Pcg32::new(966, 1);
    for period in [1966.08, 196_608.0] {
        let mut b = clock(period, 10);
        b.set_count(4990);
        let (mut starts, mut sent) = (Vec::new(), Vec::new());
        let mut gap = 0;
        for k in 0..2000u32 {
            // After 16 starts one frame in four is missing, at most 10 in a row.
            let missing = k > 16 && gap < 10 && rng.next_u32().is_multiple_of(4);
            gap = if missing { gap + 1 } else { 0 };
            sent.push(missing);
            if !missing {
                // The start of the frame rounded, with a jitter of up to one sample.
                let jitter = rng.next_f64() * 2.0 - 1.0;
                let at = 5000.0 + f64::from(k) * period + jitter;
                starts.push(start(at.round() as u64));
            }
        }
        let got = all(&mut b, &starts);
        let last = sent.iter().rposition(|m| !m).unwrap();
        assert_eq!(got.len(), last + 1);
        for (k, (index, text)) in got.iter().enumerate() {
            let f = Fields::new(text);
            let count = (4990 + 4 * k as u32) % 5000;
            assert_eq!(f.uint("frame"), Some(k as u32));
            assert_eq!(f.uint("count"), Some(count));
            assert_eq!(
                (f.uint("high"), f.uint("low")),
                (Some(count / 250), Some(count % 250))
            );
            assert_eq!(f.flag("predicted"), Some(sent[k]), "frame {k}");
            let want = 5000.0 + k as f64 * period;
            if sent[k] {
                assert!((*index as f64 - want).abs() <= 1.0, "frame {k}: {index}");
            }
        }
    }
}

#[test]
fn more_misses_than_allowed_and_a_start_beside_the_grid_lose_the_clock() {
    let mut b = clock(100.0, 2);
    let got = all(&mut b, &[0, 100, 500, 640, 740].map(start));
    let want: [(u64, &str); 10] = [
        (
            0,
            r#"{"frame":0,"count":0,"high":0,"low":0,"predicted":false}"#,
        ),
        (
            100,
            r#"{"frame":1,"count":4,"high":0,"low":4,"predicted":false}"#,
        ),
        (
            200,
            r#"{"frame":2,"count":8,"high":0,"low":8,"predicted":true}"#,
        ),
        (
            300,
            r#"{"frame":3,"count":12,"high":0,"low":12,"predicted":true}"#,
        ),
        (500, r#"{"lost":true}"#),
        (
            500,
            r#"{"frame":5,"count":20,"high":0,"low":20,"predicted":false}"#,
        ),
        (640, r#"{"lost":true}"#),
        (
            640,
            r#"{"frame":6,"count":24,"high":0,"low":24,"predicted":false}"#,
        ),
        (
            740,
            r#"{"frame":7,"count":28,"high":0,"low":28,"predicted":false}"#,
        ),
        (0, ""),
    ];
    let want: Vec<(u64, String)> = want[..9].iter().map(|w| (w.0, w.1.into())).collect();
    assert_eq!(got, want);
    // The counter of the last frame from a field of it; 5020 is 20 in its range.
    b.set_param("count", ParamValue::I64(5020)).unwrap();
    assert_eq!(b.param("count").unwrap(), ParamValue::I64(20));
    assert_eq!(b.periods_to(961), Some(2));
    let got = all(&mut b, &[start(741), start(840)]);
    assert_eq!(got.len(), 1, "the start of a frame twice is one frame");
    assert!(got[0].1.contains(r#""frame":8,"count":24,"#));
    b.reset();
    assert!(
        all(&mut b, &[start(9)])[0]
            .1
            .contains(r#""frame":0,"count":0,"#)
    );
}

#[test]
fn a_counter_needs_a_field_name_of_its_own() {
    let c = |name, modulo| Counter { name, modulo };
    let bad: [&[Counter<'_>]; 6] = [
        &[c("", 2)],
        &[c("A", 2)],
        &[c("frame", 2)],
        &[c("a", 2), c("a", 3)],
        &[c("a", 0)],
        &[c("a", 2); 5],
    ];
    for counters in bad {
        let cfg = FrameClockConfig {
            period: 10.0,
            counters,
            ..FrameClockConfig::default()
        };
        assert!(cfg.validate().is_err(), "{counters:?}");
    }
    let counters = [c("a", u32::MAX), c("b", u32::MAX)];
    let cfg = FrameClockConfig {
        period: 10.0,
        counters: &counters,
        ..FrameClockConfig::default()
    };
    assert!(FrameClockBlock::new(&cfg, &mut VecStorage).is_err());
}

fn bytes(case: &str, name: &str) -> Vec<u8> {
    match golden::load("dab", case).unwrap().array(name).unwrap() {
        Array::U8(v) => v.clone(),
        other => panic!("{name}: {}", other.dtype()),
    }
}

/// The blocks of the golden case `dab/fig` as packets, every seventh one with a wrong CRC.
fn fib_packets() -> Vec<Packet> {
    (bytes("fig", "fibs").chunks_exact(30).enumerate())
        .map(|(i, f)| {
            let flags = match i % 7 {
                3 => PacketFlags::CRC_FAIL,
                4 => PacketFlags::NONE,
                _ => PacketFlags::CRC_OK,
            };
            Packet::new(i as u64 * 10, flags, f).unwrap()
        })
        .collect()
}

fn parser() -> BitfieldParseBlock<VecStorage> {
    BitfieldParseBlock::new(&BitfieldParseConfig::default(), &mut VecStorage).unwrap()
}

#[test]
fn bitfield_parse_writes_the_texts_of_its_table() {
    let input = fib_packets();
    let mut want = Vec::new();
    for p in input.iter().filter(|p| p.flags != PacketFlags::CRC_FAIL) {
        parse(&dab::FIB, p.data(), &mut |j| {
            want.push(Packet::new(p.index, p.flags, j.as_bytes()).unwrap());
        });
    }
    let mut b = parser();
    let mut out = vec![Packet::EMPTY; want.len() + 1];
    let p = b.process(&input, &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (input.len(), want.len()));
    assert_eq!(out[..p.produced], want);
    let errors = (want.iter())
        .filter(|p| p.data().windows(9).any(|w| w == b"\"error\":\""))
        .count();
    let skipped = input.len()
        - input
            .iter()
            .filter(|p| p.flags != PacketFlags::CRC_FAIL)
            .count();
    assert!(errors > 0 && skipped > 0);
    assert_eq!(
        (b.parsed(), b.errors(), b.ignored()),
        (want.len() as u64, errors as u64, skipped as u64)
    );
}

/// The packets of a block with packets on both sides in calls of random length and room.
fn run_packets<B: Block<In = Packets, Out = Packets>>(
    b: &mut B,
    input: &[Packet],
    mut step: impl FnMut() -> (usize, usize),
) -> Vec<Packet> {
    let (mut at, mut out) = (0, Vec::new());
    while at < input.len() {
        let (n, room) = step();
        let mut buf = vec![Packet::EMPTY; room];
        let end = (at + n).min(input.len());
        let p = b.process(&input[at..end], &mut buf).unwrap();
        out.extend_from_slice(&buf[..p.produced]);
        at += p.consumed;
    }
    out
}

/// The soft bits of the golden case `dab/fic` at the start of three frames, the second one cut
/// behind its FIC, and their starts.
fn fic_frames() -> (Vec<f32>, Vec<Packet>) {
    let case = golden::load("dab", "fic").unwrap();
    let Array::I8(fic) = case.array("soft").unwrap() else {
        panic!("i8 expected");
    };
    let mut soft = random_soft(967, 430 + FRAME_BITS + 30_000 + 9300);
    let starts = [400, 400 + FRAME_BITS, 430 + FRAME_BITS + 30_000];
    for s in starts {
        for (to, &v) in soft[s..].iter_mut().zip(fic) {
            *to = f32::from(v);
        }
    }
    (soft, starts.map(|s| start(s as u64)).to_vec())
}

#[test]
fn the_fic_of_the_model_gives_its_blocks() {
    let (soft, starts) = fic_frames();
    let rate = Rate::hz(2_400_000).unwrap();
    let cfg = DabFicDecodeConfig::default();
    let mut b = DabFicDecodeBlock::new(&cfg, rate, &mut VecStorage).unwrap();
    let got: Vec<Packet> = run_clocked(&mut b, &soft, &starts, || (60_000, 500));
    let mut want = Vec::new();
    for s in &starts {
        for (i, fib) in bytes("fic", "fibs").chunks_exact(32).enumerate() {
            let index = s.index + (i / 3 * 2304) as u64;
            parse(&dab::FIB, &fib[..30], &mut |j| {
                want.push(Packet::new(index, PacketFlags::CRC_OK, j.as_bytes()).unwrap());
            });
        }
    }
    // The soft bits behind the cut belong to the frame before it only up to the new start.
    assert_eq!((b.fibs(), b.fibs_ok()), (36, 36));
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "text {i}");
    }
    check_exact_storage(
        DabFicDecodeBlock::<VecStorage>::storage_bytes(&cfg, rate).unwrap(),
        |s| DabFicDecodeBlock::new(&cfg, rate, s).map(|_| ()),
    );
}

#[test]
fn a_start_inside_the_fic_does_not_move_the_index() {
    let case = golden::load("dab", "fic").unwrap();
    let Array::I8(fic) = case.array("soft").unwrap() else {
        panic!("i8 expected");
    };
    // The first frame is cut in its first block; its erasures are 4 blocks without a text.
    let mut soft = vec![0.0; 1000 + 9300];
    for (to, &v) in soft[1000..].iter_mut().zip(fic) {
        *to = f32::from(v);
    }
    let rate = Rate::hz(2_400_000).unwrap();
    let mut b =
        DabFicDecodeBlock::new(&DabFicDecodeConfig::default(), rate, &mut VecStorage).unwrap();
    let got: Vec<Packet> = run_clocked(&mut b, &soft, &[start(0), start(1000)], || (20_000, 500));
    assert_eq!((b.fibs(), b.fibs_ok()), (24, 12));
    let mut at: Vec<u64> = got.iter().map(|p| p.index).collect();
    at.dedup();
    assert_eq!(at, [1000, 3304, 5608, 7912]);
}

#[test]
fn no_text_stays_behind_at_the_end_of_the_input() {
    let (soft, starts) = fic_frames();
    let soft = &soft[..starts[0].index as usize + 9216];
    let rate = Rate::hz(2_400_000).unwrap();
    let run = |slots: usize| {
        let mut b =
            DabFicDecodeBlock::new(&DabFicDecodeConfig::default(), rate, &mut VecStorage).unwrap();
        let (mut at, mut taken, mut got) = (0, 0, Vec::new());
        // As a flow does it: no call once the input is used up.
        while at < soft.len() {
            let mut out = vec![Packet::EMPTY; slots];
            let p = b
                .process((&soft[at..], &starts[taken..1]), &mut out)
                .unwrap();
            at += p.consumed;
            taken += b.consumed_packets();
            got.extend_from_slice(&out[..p.produced]);
        }
        got
    };
    let all = run(500);
    assert!(all.len() > 30, "{}", all.len());
    assert_eq!(run(1), all);
}

#[test]
fn no_text_of_dab_demod_stays_behind_at_the_end_of_the_input() {
    let x = ensemble_samples(4);
    let rate = Rate::hz(2_048_000).unwrap();
    let run = |x: &[C32], slots: usize| {
        let mut b = DabDemodBlock::new(&DabDemodConfig::default(), rate, &mut VecStorage).unwrap();
        let (mut at, mut bits, mut got) = (0, 0, Vec::new());
        let (mut buf, mut texts) = (vec![0.0; 1 << 16], vec![Packet::EMPTY; slots]);
        while at < x.len() {
            let p = b.process(&x[at..], (&mut buf, &mut texts)).unwrap();
            at += p.consumed;
            bits += p.produced;
            got.extend_from_slice(&texts[..b.produced_packets()]);
        }
        (bits, got)
    };
    // The input ends with the sample that completes the last block of the channel.
    let texts = |n: usize| run(&x[..n], 64).1.len();
    let (mut low, mut high) = (x.len() - MODE_I.frame_len(), x.len());
    let most = texts(low + 20_000);
    assert!(most > texts(low));
    high = high.min(low + 20_000);
    while high - low > 1 {
        let mid = low.midpoint(high);
        if texts(mid) < most {
            low = mid;
        } else {
            high = mid;
        }
    }
    assert_eq!(run(&x[..high], 1), run(&x[..high], 64));
}

#[test]
fn the_index_maps_count_the_erasures_of_a_cut() {
    let fields = [field("x", 0, 6)];
    let cfg = FieldDemuxConfig {
        period: 10,
        fields: &fields,
        ..FieldDemuxConfig::default()
    };
    let soft: Vec<f32> = (1..41u8).map(f32::from).collect();
    let mut b = demux(&cfg);
    let mut out = [0.0; 4];
    // The start at 2 cuts the frame behind 2 of 6 bits; 2 of the 4 erasures have no room.
    let starts = [start(0), start(2)];
    let p = b.process((&soft, &starts), &mut out).unwrap();
    assert_eq!((p.consumed, out), (2, [1.0, 2.0, 0.0, 0.0]));
    assert_eq!((b.map_index(2), b.map_index(5)), (6, 9));
    assert_eq!(b.input_position(5), Delay::new(2, 1).ok());
    assert_eq!(b.input_position(7), Delay::new(3, 1).ok());
    let mut rest = [0.0; 4];
    b.process((&soft[2..], &[]), &mut rest).unwrap();
    assert_eq!(rest, [0.0, 0.0, 3.0, 4.0]);
}

#[test]
fn a_cut_begins_the_count_of_the_frames_anew() {
    let fields = [FrameField {
        every: 2,
        ..field("x", 0, 2)
    }];
    let cfg = FieldDemuxConfig {
        period: 10,
        fields: &fields,
        ..FieldDemuxConfig::default()
    };
    let soft: Vec<f32> = (1..41u8).map(f32::from).collect();
    // The frames begin at 0, 10 (cut at 15), 15, 25 and 35: the first, the third and the fifth.
    let got: Vec<f32> = run_clocked(&mut demux(&cfg), &soft, &[start(0), start(15)], || (64, 64));
    assert_eq!(got, [1.0, 2.0, 16.0, 17.0, 36.0, 37.0]);
    let mut b = demux(&cfg);
    for bad in [(usize::MAX, 0), (0, usize::MAX), (9, 0)] {
        assert!(b.set_window(bad.0, bad.1).is_err(), "{bad:?}");
    }
    b.set_window(8, 0).unwrap();
}

#[test]
fn a_change_between_the_packets_of_a_start_keeps_them_all() {
    let mut out = [Packet::EMPTY; 3];
    let starts = [start(0), start(600)];
    let mut b = clock(100.0, 10);
    let p = b.process(&starts, &mut out).unwrap();
    assert_eq!((p.consumed, p.produced, b.count()), (1, 3, 8));
    b.set_param("max_misses", ParamValue::I64(1)).unwrap();
    b.set_count(50);
    let rest = all(&mut b, &starts[1..]);
    let seen: Vec<_> = (rest.iter())
        .map(|(i, t)| {
            let f = Fields::new(t);
            (*i, f.uint("count").unwrap(), f.flag("predicted").unwrap())
        })
        .collect();
    assert_eq!(
        seen,
        [
            (300, 54, true),
            (400, 58, true),
            (500, 62, true),
            (600, 66, false)
        ]
    );
    assert_eq!(b.count(), 66);

    // The number of the frames does not overflow.
    let mut b = clock(1.0, 0);
    let end = all(&mut b, &[start(0), start(1), start(u64::MAX)]);
    assert_eq!(end.last().unwrap().0, u64::MAX);
}

#[test]
fn every_block_gives_the_same_in_every_chunk_plan() {
    let rate = Rate::hz(2_400_000).unwrap();
    let fields = [field("x", 3, 40), field("y", 90, 7)];
    let cfg = FieldDemuxConfig {
        period: 120,
        fields: &fields,
        ..FieldDemuxConfig::default()
    };
    let soft = random_soft(967, 20_000);
    let starts = [11, 131, 1000, 1000, 1050, 7777].map(start);
    let (fic, fic_starts) = fic_frames();
    let clock_starts = [5, 105, 306, 400, 950, 1055, 1160].map(start);
    let fibs = fib_packets();
    let big = || (1 << 20, 1 << 12);

    let fields: Vec<f32> = run_clocked(&mut demux(&cfg), &soft, &starts, big);
    let clocked = run_packets(&mut clock(100.0, 3), &clock_starts, big);
    let parsed = run_packets(&mut parser(), &fibs, big);
    let decoder =
        || DabFicDecodeBlock::new(&DabFicDecodeConfig::default(), rate, &mut VecStorage).unwrap();
    let fic_texts: Vec<Packet> = run_clocked(&mut decoder(), &fic, &fic_starts, big);
    let counts = (fields.len(), clocked.len(), parsed.len());
    assert!(
        counts.0 > 7000 && counts.1 > 10 && counts.2 > 500,
        "{counts:?}"
    );
    assert!(fic_texts.len() > 30);

    for k in 0..20usize {
        let max = [1, 2, 3, 7, 16, 100, 257, 1000, 4000][k % 9];
        let mut rng = Pcg32::new(967, k as u64);
        let mut step = |most: usize| {
            let n = rng.next_u32() as usize % (most + 1);
            (n, rng.next_u32() as usize % (max + 2))
        };
        let got: Vec<f32> = run_clocked(&mut demux(&cfg), &soft, &starts, || step(max));
        common::same_bits(&got, &fields, &format!("field_demux, plan {k}"));
        let got = run_packets(&mut clock(100.0, 3), &clock_starts, || step(4));
        assert_eq!(got, clocked, "frame_clock, plan {k}");
        let got = run_packets(&mut parser(), &fibs, || step(9));
        assert_eq!(got, parsed, "bitfield_parse, plan {k}");
        let got: Vec<Packet> = run_clocked(&mut decoder(), &fic, &fic_starts, || step(1000 * max));
        assert_eq!(got, fic_texts, "dab_fic_decode, plan {k}");
    }
}

/// Frames of random bits with the FIC of the golden case, and a silence before them.
fn ensemble_samples(frames: usize) -> Vec<C32> {
    let case = golden::load("dab", "fic").unwrap();
    let Array::I8(fic) = case.array("soft").unwrap() else {
        panic!("i8 expected");
    };
    let rate = Rate::hz(2_048_000).unwrap();
    let mut modulator = OfdmModBlock::new(&configs::ofdm_mod(), rate, &mut VecStorage).unwrap();
    let mut soft = random_soft(967, frames * FRAME_BITS);
    for frame in soft.chunks_exact_mut(FRAME_BITS) {
        for v in frame.iter_mut() {
            *v = v.signum();
        }
        for (to, &v) in frame.iter_mut().zip(fic) {
            *to = f32::from(v);
        }
    }
    let mut out = vec![C32::default(); 1234 + frames * MODE_I.frame_len()];
    let (mut used, mut done) = (0, 1234);
    while done < out.len() {
        let p = modulator.process(&soft[used..], &mut out[done..]).unwrap();
        used += p.consumed;
        done += p.produced;
    }
    out
}

#[allow(
    clippy::large_stack_frames,
    reason = "the unoptimised temporaries of the constructor; the real frame is small"
)]
fn run_dab(x: &[C32], mut step: impl FnMut() -> (usize, usize, usize)) -> (Vec<f32>, Vec<Packet>) {
    let rate = Rate::hz(2_048_000).unwrap();
    let mut b = DabDemodBlock::new(&DabDemodConfig::default(), rate, &mut VecStorage).unwrap();
    let (mut at, mut bits, mut packets) = (0, Vec::new(), Vec::new());
    loop {
        let (n, room, slots) = step();
        let end = (at + n).min(x.len());
        let (mut buf, mut texts) = (vec![0.0; room], vec![Packet::EMPTY; slots]);
        let p = b.process(&x[at..end], (&mut buf, &mut texts)).unwrap();
        bits.extend_from_slice(&buf[..p.produced]);
        packets.extend_from_slice(&texts[..b.produced_packets()]);
        at += p.consumed;
        let idle = p.produced == 0 && b.produced_packets() == 0;
        if at == x.len() && idle && room > 0 && slots > 0 {
            return (bits, packets);
        }
    }
}

#[test]
fn dab_demod_gives_the_same_in_every_chunk_plan() {
    let x = ensemble_samples(4);
    let (bits, packets) = run_dab(&x, || (1 << 20, 1 << 16, 64));
    assert!(bits.len() >= 2 * FRAME_BITS, "{}", bits.len());
    assert!(packets.len() > 30, "{}", packets.len());
    let plan = |k: usize| {
        let most = [700, 2552, 5000, 20_000, 196_608][k % 5];
        let mut rng = Pcg32::new(967, 100 + k as u64);
        let mut upto = |n: usize| rng.next_u32() as usize % (n + 1);
        let got = run_dab(&x, || (upto(most), upto(most), upto(5)));
        common::same_bits(&got.0, &bits, &format!("bits, plan {k}"));
        assert_eq!(got.1, packets, "packets, plan {k}");
    };
    // WASI has no threads.
    if cfg!(target_family = "wasm") {
        (0..20).for_each(plan);
    } else {
        std::thread::scope(|s| {
            for k in 0..20 {
                s.spawn(move || plan(k));
            }
        });
    }
}

#[test]
fn dab_demod_finds_the_frames_again_after_a_gap() {
    let frame = MODE_I.frame_len();
    let x = ensemble_samples(6);
    // Noise of more frames than `max_misses`, then the ensemble at another place in the frame.
    let mut rng = Pcg32::new(967, 7);
    let mut y = x.clone();
    y.extend((0..5 * frame + 4321).map(|_| {
        let mut v = || rng.next_f64() as f32 * 0.02 - 0.01;
        C32::new(v(), v())
    }));
    y.extend(&x);
    let (bits, packets) = run_dab(&y, || (1 << 20, 1 << 16, 64));
    let frames: Vec<(u64, bool)> = (packets.iter())
        .filter_map(|p| {
            let f = Fields::new(core::str::from_utf8(p.data()).unwrap());
            f.uint("frame")
                .map(|_| (p.index, f.flag("locked").unwrap()))
        })
        .collect();
    let lost = frames.iter().position(|f| !f.1).expect("the lock is lost");
    let again = lost + frames[lost..].iter().position(|f| f.1).expect("a new lock");
    assert!(lost >= 3 && frames.len() - again >= 3, "{frames:?}");
    assert!(frames[again..].iter().all(|f| f.1), "{frames:?}");
    // Once the loops have settled again, every frame gives its FIC at its own soft bits.
    let case = golden::load("dab", "fic").unwrap();
    let Array::I8(fic) = case.array("soft").unwrap() else {
        panic!("i8 expected");
    };
    for &(at, _) in &frames[frames.len() - 2..] {
        let mut soft = bits[at as usize..].iter().zip(fic);
        assert!(soft.all(|(s, &v)| (*s > 0.0) == (v > 0)), "{at}");
        assert!(packets.iter().filter(|p| p.index == at).count() > 1, "{at}");
    }
}

#[test]
fn dab_demod_has_its_rate_its_parameters_and_exact_storage() {
    let rate = Rate::hz(2_048_000).unwrap();
    let cfg = DabDemodConfig::default();
    assert!(cfg.rate_out(Rate::hz(2_000_000).unwrap()).is_err());
    for fic in [true, false] {
        let cfg = DabDemodConfig { fic, ..cfg };
        check_exact_storage(
            DabDemodBlock::<VecStorage>::storage_bytes(&cfg, rate).unwrap(),
            |s| DabDemodBlock::new(&cfg, rate, s).map(|_| ()),
        );
    }
    let mut b = DabDemodBlock::new(&cfg, rate, &mut VecStorage).unwrap();
    for (name, v) in [
        ("null_ratio_db", ParamValue::F64(-4.0)),
        ("max_integer_offset", ParamValue::I64(20)),
        ("guard_margin", ParamValue::I64(40)),
        ("max_misses", ParamValue::I64(5)),
    ] {
        b.set_param(name, v).unwrap();
        assert_eq!(b.param(name).unwrap(), v);
    }
    assert_eq!(
        b.set_param("fic", ParamValue::Bool(false)),
        Err(Error::ReadOnlyParameter)
    );
    check_exact_storage(DabService::<VecStorage>::storage_bytes().unwrap(), |s| {
        DabService::new(s).map(|_| ())
    });
}
