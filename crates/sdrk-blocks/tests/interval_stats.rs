//! The block `IntervalStatsBlock` (the tests of the specification; seeds 4691 on): PWM, PPM
//! with a sync gap, Manchester and random widths with ±5 % jitter, a train over 4 fragments
//! against the same train in other fragments, one pair, the classes against a direct
//! computation, `max_pairs`, a lost fragment and packets that are no pulse train, the extremes,
//! a full output, `burst_detect` (`pulses`) into the block on a PWM transmission, the chunk
//! invariance with 20 plans of input and output room, and the checks of the configuration.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]

mod common;

use common::VecStorage;
use sdrk_blocks::{
    Block, BurstDetectBlock, BurstDetectConfig, BurstDetectOutput, IntervalClassFigures,
    IntervalCoding, IntervalFigures, IntervalSet, IntervalStatsBlock, IntervalStatsConfig, Packet,
    ParamValue,
};
use sdrk_kernels::{C32, Rate, Ratio, RatioKind};
use sdrk_proto::PacketFlags;
use sdrk_proto::pulses::{self, Header, Modulation, Pair};
use sdrk_testkit::ism::{Coding, Level, Transmission};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::Value;

const FS: u32 = 1_000_000;

fn header(rate_hz: u32) -> Header {
    Header {
        modulation: Modulation::Ook,
        channel: 0,
        freq_offset_hz: 0,
        level_db10: -200,
        noise_db10: -400,
        rate_hz,
    }
}

fn block(cfg: &IntervalStatsConfig) -> IntervalStatsBlock<VecStorage> {
    IntervalStatsBlock::new(cfg, &mut VecStorage).unwrap()
}

/// The packets of a train of `pairs` at index `index`.
fn train(index: u64, pairs: &[Pair]) -> Vec<Packet> {
    pulses::packets(index, PacketFlags::NONE, &header(FS), pairs)
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

/// The pairs of a transmission at 1 MHz, every width scaled by `1 + u` with `u` uniform in
/// ±`jitter`; a leading gap is dropped, the last gap is 0.
fn pairs_of(t: &Transmission<'_>, rng: &mut Pcg32, jitter: f64) -> Vec<Pair> {
    let mut out = Vec::new();
    let mut open = None;
    let mut w = |us: f64| (us * (1.0 + jitter * (2.0 * rng.next_f64() - 1.0))).round() as u32;
    for r in t.runs() {
        match r.level {
            Level::Off => {
                if let Some(p) = open.take() {
                    out.push(Pair {
                        pulse: p,
                        gap: w(r.us),
                    });
                }
            }
            _ => open = Some(w(r.us)),
        }
    }
    out.push(Pair {
        pulse: open.unwrap(),
        gap: 0,
    });
    out
}

fn bits(rng: &mut Pcg32, n: usize) -> Vec<bool> {
    (0..n).map(|_| rng.below(2) == 1).collect()
}

fn transmission(coding: Coding, bits: &[bool]) -> Transmission<'_> {
    Transmission {
        coding,
        bits,
        repeats: 1,
        repeat_gap_us: 0.0,
        freq_offset_hz: 0.0,
        level_db: -20.0,
        timing_error: 0.0,
    }
}

type Train = (IntervalFigures, Vec<IntervalClassFigures>);

/// Runs the block over `input` in the chunks of `chunks`, each call with the room of `room`
/// packets; returns the packets.
fn run(
    b: &mut IntervalStatsBlock<VecStorage>,
    input: &[Packet],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn Iterator<Item = usize>,
) -> Vec<Packet> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut idle = 0;
    loop {
        let n = chunks.next().unwrap().min(input.len() - pos);
        let mut buf = vec![Packet::default(); room.next().unwrap()];
        let p = b.process(&input[pos..pos + n], &mut buf).unwrap();
        out.extend_from_slice(&buf[..p.produced]);
        pos += p.consumed;
        idle = if p.consumed == 0 && p.produced == 0 {
            idle + 1
        } else {
            0
        };
        assert!(idle < 1000, "no progress");
        if pos == input.len() && p.produced == 0 && n == 0 {
            break;
        }
    }
    out
}

/// The records and the figures of one train, fed packet by packet.
fn analyse(cfg: &IntervalStatsConfig, input: &[Packet]) -> (Vec<Value>, Train) {
    let mut b = block(cfg);
    let mut out = vec![Packet::default(); 17];
    let mut records = Vec::new();
    for p in input {
        let r = b.process(std::slice::from_ref(p), &mut out).unwrap();
        assert_eq!(r.consumed, 1);
        records.extend(out[..r.produced].iter().map(json));
    }
    let (f, c) = b.last_train().unwrap();
    (records, (*f, c.to_vec()))
}

fn json(p: &Packet) -> Value {
    let v: Value = serde_json::from_slice(p.data()).unwrap();
    assert!(p.data().len() <= 256);
    v
}

fn near(got: Option<f64>, want: f64, rel: f64) -> bool {
    got.is_some_and(|g| (g - want).abs() <= rel * want)
}

#[test]
fn pwm_has_two_pulse_classes_one_gap_class_and_its_unit() {
    for seed in 4691..4701 {
        let mut rng = Pcg32::new(seed, 0);
        let b = bits(&mut rng, 64);
        let t = transmission(
            Coding::Pwm {
                short_us: 500.0,
                long_us: 1000.0,
                gap_us: 500.0,
            },
            &b,
        );
        let pairs = pairs_of(&t, &mut rng, 0.05);
        let (records, (f, c)) = analyse(&IntervalStatsConfig::default(), &train(7, &pairs));
        assert_eq!(
            (f.pairs, f.pulse_classes, f.gap_classes, f.unclassed),
            (64, 2, 1, 0),
            "seed {seed}"
        );
        assert!(near(f.unit_us, 500.0, 0.01), "seed {seed}: {f:?}");
        assert!(near(f.rate_hz, 2000.0, 0.01), "seed {seed}: {f:?}");
        assert_eq!(f.coding, Some(IntervalCoding::Pwm));
        assert!(f.residual.unwrap() < 0.05);
        assert_eq!(
            c.iter().map(|c| (c.of, c.k, c.units)).collect::<Vec<_>>(),
            [
                (IntervalSet::Pulse, 0, Some(1)),
                (IntervalSet::Pulse, 1, Some(2)),
                (IntervalSet::Gap, 0, Some(1)),
            ]
        );
        assert_eq!(records.len(), 4);
        assert_eq!(records[0]["type"], "intervals");
        assert_eq!(records[0]["coding"], "pwm");
        assert_eq!(records[1]["of"], "pulse");
        assert_eq!(records[3]["of"], "gap");
        assert_eq!(
            records[1]["count"].as_u64().unwrap() + records[2]["count"].as_u64().unwrap(),
            64
        );
        assert_eq!(records[3]["count"], 63);
    }
}

#[test]
fn ppm_with_a_sync_gap_per_copy() {
    for seed in 4701..4711 {
        let mut rng = Pcg32::new(seed, 0);
        let mut w = |us: f64| (us * (1.0 + 0.05 * (2.0 * rng.next_f64() - 1.0))).round() as u32;
        let mut pairs = Vec::new();
        for _ in 0..3 {
            pairs.push(Pair {
                pulse: w(500.0),
                gap: w(9000.0),
            });
            for k in 0..24 {
                let one = (k * 7 + 3) % 5 < 2;
                pairs.push(Pair {
                    pulse: w(500.0),
                    gap: w(if one { 2000.0 } else { 1000.0 }),
                });
            }
        }
        pairs.last_mut().unwrap().gap = 0;
        let (records, (f, c)) = analyse(&IntervalStatsConfig::default(), &train(0, &pairs));
        assert_eq!(f.coding, Some(IntervalCoding::Ppm), "seed {seed}: {f:?}");
        assert_eq!((f.pulse_classes, f.gap_classes), (1, 3), "seed {seed}");
        let sync = c
            .iter()
            .find(|c| c.of == IntervalSet::Gap && c.k == 2)
            .unwrap();
        assert_eq!(sync.count, 3);
        assert!(near(sync.width_us, 9000.0, 0.05));
        assert_eq!(records.len(), 5);
    }
}

#[test]
fn manchester_has_its_half_bit_as_the_unit() {
    for seed in 4711..4721 {
        let mut rng = Pcg32::new(seed, 0);
        let b = bits(&mut rng, 64);
        let t = transmission(Coding::Manchester { half_bit_us: 250.0 }, &b);
        let pairs = pairs_of(&t, &mut rng, 0.05);
        let (_, (f, c)) = analyse(&IntervalStatsConfig::default(), &train(0, &pairs));
        assert!(near(f.unit_us, 250.0, 0.01), "seed {seed}: {f:?}");
        assert_eq!(f.coding, Some(IntervalCoding::Manchester), "seed {seed}");
        assert!(c.iter().all(|c| matches!(c.units, Some(1 | 2))));
    }
}

#[test]
fn random_widths_have_no_unit() {
    for seed in 4721..4731 {
        let mut rng = Pcg32::new(seed, 0);
        // Uniform from 200 µs to 2 ms.
        let mut w = || (200.0 + 1800.0 * rng.next_f64()).round() as u32;
        let mut pairs: Vec<Pair> = (0..100)
            .map(|_| Pair {
                pulse: w(),
                gap: w(),
            })
            .collect();
        pairs.last_mut().unwrap().gap = 0;
        let (records, (f, _)) = analyse(&IntervalStatsConfig::default(), &train(0, &pairs));
        assert_eq!(f.coding, Some(IntervalCoding::Other), "seed {seed}: {f:?}");
        assert_eq!(f.unit_us, None, "seed {seed}: {f:?}");
        assert_eq!(
            (
                &records[0]["unit_us"],
                &records[0]["rate_hz"],
                &records[0]["residual"]
            ),
            (&Value::Null, &Value::Null, &Value::Null)
        );
        assert!(records[1..].iter().all(|r| r["units"] == Value::Null));
    }
}

/// The pairs of a PWM train of `n` pairs with jitter.
fn pwm_pairs(seed: u64, n: usize) -> Vec<Pair> {
    let mut rng = Pcg32::new(seed, 0);
    let mut w = |us: f64| (us * (1.0 + 0.05 * (2.0 * rng.next_f64() - 1.0))).round() as u32;
    let mut pairs: Vec<Pair> = (0..n)
        .map(|k| Pair {
            pulse: w(if k % 3 == 0 { 1000.0 } else { 500.0 }),
            gap: w(500.0),
        })
        .collect();
    pairs.last_mut().unwrap().gap = 0;
    pairs
}

#[test]
fn a_train_over_four_fragments_gives_the_records_of_other_fragments() {
    let pairs = pwm_pairs(4731, 100);
    let four = train(9, &pairs);
    assert_eq!(four.len(), 4);
    assert!(
        four[..3]
            .iter()
            .all(|p| p.flags.contains(PacketFlags::CONTINUED))
    );
    // The same train in fragments of 7, 13, 30 and 50 pairs.
    let mut other = Vec::new();
    let mut at = 0;
    for len in [7, 13, 30, 30, 20] {
        let flags = if at + len < 100 {
            PacketFlags::CONTINUED
        } else {
            PacketFlags::NONE
        };
        other.push(pulses::encode_packet(9, flags, &header(FS), &pairs[at..at + len]).unwrap());
        at += len;
    }
    let cfg = IntervalStatsConfig::default();
    let mut a = block(&cfg);
    let mut b = block(&cfg);
    let ra = run(
        &mut a,
        &four,
        &mut std::iter::repeat(1),
        &mut std::iter::repeat(17),
    );
    let rb = run(
        &mut b,
        &other,
        &mut std::iter::repeat(4),
        &mut std::iter::repeat(17),
    );
    assert_eq!(ra.len(), 4);
    for (x, y) in ra.iter().zip(&rb) {
        assert_eq!((x.index, x.flags, x.data()), (y.index, y.flags, y.data()));
    }
    assert_eq!(ra[0].index, 9);
    assert_eq!(json(&ra[0])["pairs"], 100);
}

#[test]
fn the_classes_equal_a_direct_computation() {
    let pairs = pwm_pairs(4732, 90);
    let (_, (f, c)) = analyse(&IntervalStatsConfig::default(), &train(0, &pairs));
    // Pulses: 1000 every third pair, else 500; the gaps 500, without the last.
    let set = |v: Vec<f64>| {
        let n = v.len() as f64;
        let m = v.iter().sum::<f64>() / n;
        let s = (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n).sqrt();
        (v.len() as u64, m, s)
    };
    let short = set(pairs
        .iter()
        .filter(|p| p.pulse < 750)
        .map(|p| f64::from(p.pulse))
        .collect());
    let long = set(pairs
        .iter()
        .filter(|p| p.pulse >= 750)
        .map(|p| f64::from(p.pulse))
        .collect());
    let gaps = set(pairs[..89].iter().map(|p| f64::from(p.gap)).collect());
    for (got, want) in c.iter().zip([short, long, gaps]) {
        assert_eq!(got.count, want.0);
        assert!(
            (got.width_us.unwrap() - want.1).abs() < 1e-9,
            "{got:?} {want:?}"
        );
        assert!(
            (got.spread_us.unwrap() - want.2).abs() < 1e-9,
            "{got:?} {want:?}"
        );
    }
    // The fitted unit: T = sum n k c / sum n k^2 over the classes with k = 1, 2, 1.
    let (n, k, m) = (
        [short.0 as f64, long.0 as f64, gaps.0 as f64],
        [1.0, 2.0, 1.0],
        [short.1, long.1, gaps.1],
    );
    let t = (0..3).map(|i| n[i] * k[i] * m[i]).sum::<f64>()
        / (0..3).map(|i| n[i] * k[i] * k[i]).sum::<f64>();
    assert!((f.unit_us.unwrap() - t).abs() < 1e-9);
    let r = ((0..3)
        .map(|i| n[i] * ((m[i] - k[i] * t) / t).powi(2))
        .sum::<f64>()
        / n.iter().sum::<f64>())
    .sqrt();
    assert!((f.residual.unwrap() - r).abs() < 1e-12);
    // A width at the sample rate of the train: 2 MHz halves every µs.
    let packets: Vec<Packet> = pulses::packets(0, PacketFlags::NONE, &header(2 * FS), &pairs)
        .collect::<Result<_, _>>()
        .unwrap();
    let (_, (g, _)) = analyse(&IntervalStatsConfig::default(), &packets);
    assert!((g.unit_us.unwrap() - t / 2.0).abs() < 1e-9);
}

#[test]
fn one_pair_gives_a_summary_with_nulls_and_no_class() {
    let p = [Pair { pulse: 500, gap: 0 }];
    let (records, (f, c)) = analyse(&IntervalStatsConfig::default(), &train(3, &p));
    assert_eq!(c.len(), 0);
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0].to_string(),
        r#"{"coding":null,"gap_classes":0,"pairs":1,"pulse_classes":0,"rate_hz":null,"residual":null,"type":"intervals","unclassed":1,"unit_us":null}"#
    );
    assert_eq!((f.pairs, f.unclassed, f.coding), (1, 1, None));
    // Two pairs: a pulse class, the single gap unclassed, no valid unit (fewer than 4
    // classed widths) and no coding (fewer than 4 pairs).
    let p = [
        Pair {
            pulse: 500,
            gap: 500,
        },
        Pair { pulse: 510, gap: 0 },
    ];
    let (records, (f, _)) = analyse(&IntervalStatsConfig::default(), &train(3, &p));
    assert_eq!(
        (
            f.pulse_classes,
            f.gap_classes,
            f.unclassed,
            f.coding,
            f.unit_us
        ),
        (1, 0, 1, None, None)
    );
    // The units need only the unit accepted (here 505 us).
    assert_eq!(records[1]["units"], 1);
    assert_eq!(records[1]["width_us"], 505.0);
    // Three pairs: 5 classed widths and a unit, still no coding.
    let p: Vec<Pair> = (0..3)
        .map(|k| Pair {
            pulse: 500,
            gap: if k < 2 { 500 } else { 0 },
        })
        .collect();
    let (records, (f, _)) = analyse(&IntervalStatsConfig::default(), &train(3, &p));
    assert_eq!(
        (f.pulse_classes, f.gap_classes, f.coding, f.unit_us),
        (1, 1, None, Some(500.0))
    );
    assert_eq!(records[1]["units"], 1);
    // Four pairs: 7 widths and a coding; one pulse and one gap class of 1 and 3 units are
    // constant, of 1 and 1 unit manchester (its rule comes first).
    let four = |gap: u32| -> Vec<Pair> {
        (0..4)
            .map(|k| Pair {
                pulse: 500,
                gap: if k < 3 { gap } else { 0 },
            })
            .collect()
    };
    let (_, (f, _)) = analyse(&IntervalStatsConfig::default(), &train(3, &four(1500)));
    assert_eq!(
        (f.coding, f.unit_us),
        (Some(IntervalCoding::Constant), Some(500.0))
    );
    let (_, (f, _)) = analyse(&IntervalStatsConfig::default(), &train(3, &four(500)));
    assert_eq!(
        (f.coding, f.unit_us),
        (Some(IntervalCoding::Manchester), Some(500.0))
    );
}

#[test]
fn a_long_train_is_cut_at_max_pairs() {
    let cfg = IntervalStatsConfig {
        max_pairs: 40,
        ..IntervalStatsConfig::default()
    };
    let pairs = pwm_pairs(4733, 100);
    let mut b = block(&cfg);
    let out = run(
        &mut b,
        &train(5, &pairs),
        &mut std::iter::repeat(4),
        &mut std::iter::repeat(17),
    );
    assert_eq!(out[0].flags, PacketFlags::TRUNCATED);
    assert!(out[1..].iter().all(|p| p.flags == PacketFlags::NONE));
    let s = json(&out[0]);
    assert_eq!(s["pairs"], 40);
    // The first 40 pairs as a whole train give the same figures (the last gap of the cut
    // train is left out as the last gap of every train).
    let (_, (want, want_classes)) = analyse(&cfg, &train(5, &pairs[..40]));
    let (got, got_classes) = b.last_train().unwrap();
    assert!(got.truncated && !want.truncated);
    assert_eq!(
        *got,
        IntervalFigures {
            truncated: true,
            ..want
        }
    );
    assert_eq!(got_classes, &want_classes[..]);
}

#[test]
fn other_packets_are_ignored_and_a_lost_fragment_drops_its_train() {
    let pairs = pwm_pairs(4734, 70);
    let parts = train(1, &pairs);
    let text = Packet::new(2, PacketFlags::NONE, b"{\"type\":\"noise\"}").unwrap();
    let zero_rate = pulses::encode_packet(3, PacketFlags::NONE, &header(0), &pairs[..10]).unwrap();
    // A train cut by another one after its first fragment (dropped), a train of rate 0
    // (ignored), the tail of the first (a train of its own: nothing marks it as a tail), then
    // a whole one; the text packet in the middle of a train does not break it.
    let mut input = vec![text, parts[0], zero_rate, parts[2]];
    input.extend(train(100, &pairs));
    let mut b = block(&IntervalStatsConfig::default());
    let out = run(
        &mut b,
        &input,
        &mut std::iter::repeat(2),
        &mut std::iter::repeat(3),
    );
    let summaries: Vec<u64> = out
        .iter()
        .filter(|p| json(p)["type"] == "intervals")
        .map(|p| p.index)
        .collect();
    assert_eq!(summaries, [1, 100]);
    assert_eq!(b.reading(0), Some(("ignored", 2.0)));
    assert_eq!(b.reading(1), Some(("dropped", 1.0)));
    let whole = train(100, &pairs);
    let mut mixed = vec![whole[0], text, whole[1], whole[2]];
    mixed.insert(2, text);
    let mut c = block(&IntervalStatsConfig::default());
    let out = run(
        &mut c,
        &mixed,
        &mut std::iter::repeat(1),
        &mut std::iter::repeat(17),
    );
    assert_eq!(json(&out[0])["pairs"], 70);
    assert_eq!((c.ignored(), c.dropped()), (2, 0));
    assert_eq!(b.reading(2), None);
    b.reset();
    assert_eq!(b.ignored(), 0);
}

#[test]
fn the_extremes() {
    let cfg = IntervalStatsConfig::default();
    // The widest widths at the lowest rate, 2^32 - 1 samples at 1 Hz, and widths of 0.
    let wide = Header {
        rate_hz: 1,
        ..header(1)
    };
    let widest = f64::from(u32::MAX) * 1e6;
    for (pairs, classes, unit) in [
        (
            vec![
                Pair {
                    pulse: u32::MAX,
                    gap: u32::MAX
                };
                30
            ],
            (1, 1),
            Some(widest),
        ),
        // A class of width 0 has no unit.
        (vec![Pair { pulse: 0, gap: 0 }; 30], (1, 1), None),
        (
            (0..30)
                .map(|k| Pair {
                    pulse: if k % 2 == 0 { 0 } else { u32::MAX },
                    gap: k,
                })
                .collect(),
            // The gaps 0 to 28: the five below 5 are singles, unclassed; 5 classes from 5 on.
            (2, 5),
            None,
        ),
    ] {
        let p = pulses::encode_packet(0, PacketFlags::NONE, &wide, &pairs).unwrap();
        let (records, (f, c)) = analyse(&cfg, &[p]);
        assert_eq!(f.pairs, 30);
        assert_eq!((f.pulse_classes, f.gap_classes), classes, "{f:?}");
        assert_eq!(f.unit_us, unit, "{f:?}");
        assert_eq!(records.len(), 1 + classes.0 + classes.1);
        if unit.is_some() {
            assert_eq!(records[0]["coding"], "manchester");
            assert_eq!(c[0].width_us, Some(widest));
            assert_eq!(c[0].spread_us, Some(0.0));
        }
    }
    // 16 classes per set: 8 kept each, the rest unclassed.
    let mut pairs: Vec<Pair> = (0..64)
        .map(|k| {
            let w = 100 * 2u32.pow(k / 4);
            Pair { pulse: w, gap: w }
        })
        .collect();
    pairs.last_mut().unwrap().gap = 0;
    let (records, (f, c)) = analyse(&cfg, &train(0, &pairs));
    assert_eq!((f.pulse_classes, f.gap_classes), (8, 8));
    assert_eq!(f.unclassed, 32 + 31);
    assert_eq!(records.len(), 17);
    // The 8 largest: the first 8 sizes of 4, of the gaps the one of 3 is lost first.
    assert!(c[..8].iter().all(|c| c.count == 4));
    assert_eq!(c[0].width_us, Some(100.0));
    // The most pairs: 65 536 in one train.
    let cfg = IntervalStatsConfig {
        max_pairs: 65_536,
        min_count: 1000,
        ..cfg
    };
    let pairs = pwm_pairs(4735, 65_536);
    let mut b = block(&cfg);
    let out = run(
        &mut b,
        &train(0, &pairs),
        &mut std::iter::repeat(500),
        &mut std::iter::repeat(17),
    );
    assert_eq!(out.len(), 4);
    assert_eq!(json(&out[0])["pairs"], 65_536);
    assert_eq!(json(&out[0])["coding"], "pwm");
}

#[test]
fn a_full_output_holds_the_input_back() {
    let a = train(1, &pwm_pairs(4736, 20));
    let b2 = train(2, &pwm_pairs(4737, 20));
    let input = [a[0], b2[0]];
    let mut b = block(&IntervalStatsConfig::default());
    let p = b.process(&input, &mut []).unwrap();
    assert_eq!((p.consumed, p.produced), (1, 0));
    let p = b.process(&input[1..], &mut []).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
    let mut two = [Packet::default(); 2];
    let p = b.process(&input[1..], &mut two).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 2));
    let mut out = vec![Packet::default(); 17];
    let p = b.process(&input[1..], &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (1, 2 + 4));
    assert_eq!((out[1].index, out[2].index), (1, 2));
}

#[test]
fn the_records_do_not_depend_on_the_cut() {
    let mut input = Vec::new();
    for k in 0..12u64 {
        let n = [1, 2, 3, 29, 30, 31, 61, 100][k as usize % 8];
        input.extend(train(1000 * k, &pwm_pairs(4740 + k, n)));
    }
    let cfg = IntervalStatsConfig::default();
    let want = run(
        &mut block(&cfg),
        &input,
        &mut std::iter::repeat(input.len()),
        &mut std::iter::repeat(1000),
    );
    assert!(want.len() > 30);
    for seed in 0..20 {
        let chunks = ChunkPlan::new(4760 + seed, 7);
        let room = ChunkPlan::new(4780 + seed, 5);
        let got = run(
            &mut block(&cfg),
            &input,
            &mut chunks.sizes(),
            &mut room.sizes(),
        );
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(
                (g.index, g.flags, g.data()),
                (w.index, w.flags, w.data()),
                "plan {seed}"
            );
        }
    }
}

#[test]
fn burst_detect_pulses_into_interval_stats_on_a_pwm_transmission() {
    let mut rng = Pcg32::new(4790, 0);
    let b = bits(&mut rng, 64);
    let t = Transmission {
        freq_offset_hz: 30_000.0,
        ..transmission(
            Coding::Pwm {
                short_us: 500.0,
                long_us: 1000.0,
                gap_us: 500.0,
            },
            &b,
        )
    };
    let start = 150_000;
    let n = start + t.duration_us() as usize + 100_000;
    let mut x = vec![C32::default(); n];
    let mut noise = vec![num_complex::Complex64::new(0.0, 0.0); n];
    sdrk_testkit::r#gen::noise(&mut noise, &mut Pcg32::new(4791, 7), 1e-4);
    sdrk_testkit::r#gen::write_as(&noise, &mut x);
    let mut tx = vec![C32::default(); n - start];
    t.render(f64::from(FS), &mut tx).unwrap();
    for (d, s) in x[start..].iter_mut().zip(&tx) {
        *d += s;
    }
    let cfg = BurstDetectConfig {
        output: BurstDetectOutput::Pulses,
        ..BurstDetectConfig::default()
    };
    let mut det =
        BurstDetectBlock::new(&cfg, Rate::hz(u64::from(FS)).unwrap(), &mut VecStorage).unwrap();
    let mut trains = Vec::new();
    let mut buf = vec![Packet::default(); 16];
    for c in x.chunks(4096) {
        let mut at = 0;
        while at < c.len() {
            let p = det.process(&c[at..], &mut buf).unwrap();
            trains.extend_from_slice(&buf[..p.produced]);
            at += p.consumed;
        }
    }
    let (records, (f, _)) = analyse(&IntervalStatsConfig::default(), &trains);
    assert_eq!(f.pairs, 64);
    assert_eq!(f.coding, Some(IntervalCoding::Pwm), "{records:?}");
    assert!(near(f.rate_hz, 2000.0, 0.02), "{f:?}");
    // Two pulse classes and one gap class.
    assert_eq!(records.len(), 4, "{records:?}");
}

#[test]
fn the_configuration_is_checked() {
    let ok = IntervalStatsConfig::default();
    assert!(ok.validate().is_ok());
    for (name, value) in [
        ("tolerance", ParamValue::F64(0.019)),
        ("tolerance", ParamValue::F64(0.51)),
        ("unit_tolerance", ParamValue::F64(0.019)),
        ("unit_tolerance", ParamValue::F64(0.41)),
        ("min_count", ParamValue::I64(0)),
        ("min_count", ParamValue::I64(1001)),
        ("max_pairs", ParamValue::I64(1)),
        ("max_pairs", ParamValue::I64(65_537)),
        ("tolerance", ParamValue::F64(f64::NAN)),
    ] {
        let mut c = ok;
        assert!(c.set(name, value).is_err(), "{name} {value:?}");
        assert_eq!(c, ok);
    }
    for (name, value) in [
        ("tolerance", ParamValue::F64(0.02)),
        ("tolerance", ParamValue::F64(0.5)),
        ("unit_tolerance", ParamValue::F64(0.4)),
        ("min_count", ParamValue::I64(1000)),
        ("max_pairs", ParamValue::I64(2)),
    ] {
        let mut c = ok;
        c.set(name, value).unwrap();
        assert!(c.validate().is_ok());
    }
    let mut b = block(&ok);
    b.set_param("tolerance", ParamValue::F64(0.1)).unwrap();
    b.set_param("min_count", ParamValue::I64(3)).unwrap();
    assert_eq!(b.param("min_count").unwrap(), ParamValue::I64(3));
    assert!(b.set_param("max_pairs", ParamValue::I64(64)).is_err());
    let t = b.timing();
    assert_eq!(t.ratio, Ratio::new(17, 1).unwrap());
    assert_eq!(
        t.kind,
        RatioKind::Packets {
            max_per_input: Ratio::new(17, 1).unwrap()
        }
    );
    // The assembler and the two sets, each rounded up to the arena alignment.
    let bytes = IntervalStatsBlock::<sdrk_blocks::ArenaStorage<'_>>::storage_bytes(&ok).unwrap();
    assert!(bytes >= 16 + 16 * 1200);
    assert!(bytes <= 16 + 16 * 1200 + 3 * 64);
    let mut mem = vec![0u8; bytes + 64];
    assert!(IntervalStatsBlock::new(&ok, &mut sdrk_blocks::ArenaStorage::new(&mut mem)).is_ok());
}

#[test]
fn a_runtime_parameter_applies_from_the_next_train() {
    // Pulses of 500 and 560 us: one class at tolerance 0.2, two at 0.1.
    let pairs: Vec<Pair> = (0..40)
        .map(|k| Pair {
            pulse: if k % 2 == 0 { 500 } else { 560 },
            gap: if k < 39 { 500 } else { 0 },
        })
        .collect();
    let mut b = block(&IntervalStatsConfig::default());
    let mut out = vec![Packet::default(); 17];
    b.process(&train(0, &pairs), &mut out).unwrap();
    assert_eq!(b.last_train().unwrap().0.pulse_classes, 1);
    b.set_param("tolerance", ParamValue::F64(0.1)).unwrap();
    b.process(&train(1, &pairs), &mut out).unwrap();
    assert_eq!(b.last_train().unwrap().0.pulse_classes, 2);
    b.set_param("min_count", ParamValue::I64(21)).unwrap();
    b.process(&train(2, &pairs), &mut out).unwrap();
    let (f, _) = b.last_train().unwrap();
    assert_eq!((f.pulse_classes, f.unclassed), (0, 40));
}
