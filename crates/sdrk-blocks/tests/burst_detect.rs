//! The block `BurstDetectBlock` at 1 MHz with noise at -40 dBFS (the tests of the
//! specification; seeds 4621 on): noise alone, bursts of 200 to 50 000 samples at 20, 15 and
//! 6 dB SNR, the frequency of a tone burst, the gap and duration rules, a carrier that becomes
//! the noise, a PWM transmission as one pulse train, the extremes, the chunk invariance with 20
//! plans of input and output room in both outputs, and the checks of the configuration.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::large_stack_frames,
    clippy::assert_is_empty
)]

mod common;

use common::VecStorage;
use num_complex::Complex64;
use sdrk_blocks::{
    Block, BurstDetectBlock, BurstDetectConfig, BurstDetectOutput, BurstFigures, Error, Packet,
    ParamValue,
};
use sdrk_kernels::{C32, Rate, Ratio, RatioKind};
use sdrk_proto::PacketFlags;
use sdrk_proto::packet::Assembler;
use sdrk_proto::pulses::{self, HEADER_BYTES, Header, Modulation, Pair};
use sdrk_testkit::r#gen as signals;
use sdrk_testkit::ism::{Coding, Level, Transmission};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::Value;

const FS: u64 = 1_000_000;
const NOISE: f64 = 1e-4;

fn rate() -> Rate {
    Rate::hz(FS).unwrap()
}

fn block(cfg: &BurstDetectConfig) -> BurstDetectBlock<VecStorage> {
    BurstDetectBlock::new(cfg, rate(), &mut VecStorage).unwrap()
}

/// A tone burst: start, length, power, frequency in cycles per sample.
#[derive(Debug, Clone, Copy)]
struct Burst {
    start: usize,
    len: usize,
    power: f64,
    freq: f64,
}

/// `n` samples of noise at `noise` with the bursts added.
fn signal(n: usize, noise: f64, bursts: &[Burst], seed: u64) -> Vec<C32> {
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    signals::noise(&mut x, &mut Pcg32::new(seed, 7), noise);
    for b in bursts {
        let mut t = vec![Complex64::new(0.0, 0.0); b.len];
        signals::tone(&mut t, b.freq, b.power.sqrt(), 0.3, b.start as u64);
        for (d, s) in x[b.start..b.start + b.len].iter_mut().zip(&t) {
            *d += s;
        }
    }
    let mut out = vec![C32::default(); n];
    signals::write_as(&x, &mut out);
    out
}

/// Runs the block over `x` in the chunks of `chunks`, each call with the room of `room`
/// packets; returns the packets and the figures of the bursts in order.
fn run(
    det: &mut BurstDetectBlock<VecStorage>,
    x: &[C32],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn Iterator<Item = usize>,
) -> (Vec<Packet>, Vec<BurstFigures>) {
    let mut out = Vec::new();
    let mut figs = Vec::new();
    let mut pos = 0usize;
    let mut idle = 0;
    let mut seen = det.bursts_measured();
    let mut lost = false;
    loop {
        let n = chunks.next().unwrap().min(x.len() - pos);
        let mut buf = vec![Packet::default(); room.next().unwrap()];
        let p = det.process(&x[pos..pos + n], &mut buf).unwrap();
        out.extend_from_slice(&buf[..p.produced]);
        pos += p.consumed;
        // The figures of a burst are kept until the next one: calls of a few samples see
        // each.
        let m = det.bursts_measured();
        if m == seen + 1 {
            figs.push(*det.last_burst().unwrap());
        }
        lost |= m > seen + 1;
        seen = m;
        idle = if p.consumed == 0 && p.produced == 0 {
            idle + 1
        } else {
            0
        };
        assert!(idle < 3, "no progress");
        if pos == x.len() && p.produced == 0 && n == 0 {
            break;
        }
    }
    (out, if lost { Vec::new() } else { figs })
}

/// [`run`] in calls of 64 samples with room for 16 packets.
fn detect(
    cfg: &BurstDetectConfig,
    x: &[C32],
) -> (Vec<Value>, Vec<(u64, Value)>, Vec<BurstFigures>) {
    let mut det = block(cfg);
    let (packets, figs) = run(
        &mut det,
        x,
        &mut std::iter::repeat(64),
        &mut std::iter::repeat(16),
    );
    assert_eq!(figs.len() as u64, det.bursts_measured());
    let mut noise = Vec::new();
    let mut bursts = Vec::new();
    for p in &packets {
        let v: Value = serde_json::from_slice(p.data()).unwrap();
        if v["type"] == "noise" {
            noise.push(v);
        } else {
            assert_eq!(v["type"], "burst");
            bursts.push((p.index, v));
        }
    }
    (noise, bursts, figs)
}

fn db(p: f64) -> f64 {
    10.0 * p.log10()
}

#[test]
fn noise_alone_gives_its_level_and_no_burst() {
    let x = signal(1_000_000, NOISE, &[], 4621);
    let (noise, bursts, _) = detect(&BurstDetectConfig::default(), &x);
    assert!(bursts.is_empty());
    let span = 16 * block(&BurstDetectConfig::default()).segment_len();
    assert_eq!(noise.len(), (1_000_000 / span) as usize);
    for v in &noise {
        assert_eq!(v["bursts"], 0);
        assert_eq!(v["n"], span);
        let nz = v["noise_dbfs"].as_f64().unwrap();
        assert!((nz + 40.0).abs() <= 0.3, "{v}");
    }
}

fn spec_bursts(power: f64) -> Vec<Burst> {
    let lens = [200, 500, 1000, 2000, 5000, 20_000, 50_000];
    let mut start = 30_000;
    let mut out = Vec::new();
    for (k, &len) in lens.iter().enumerate() {
        out.push(Burst {
            start: start + 37 * k,
            len,
            power,
            freq: 0.013 * (k as f64 - 3.0),
        });
        start += len + 30_000;
    }
    out
}

#[test]
fn bursts_at_20_db_are_measured_within_the_tolerances() {
    let bursts = spec_bursts(NOISE * 100.0);
    let end = bursts.last().map(|b| b.start + b.len).unwrap() + 30_000;
    let x = signal(end, NOISE, &bursts, 4622);
    let (_, recs, figs) = detect(&BurstDetectConfig::default(), &x);
    assert_eq!(recs.len(), bursts.len());
    assert_eq!(figs.len(), bursts.len());
    let level = db(NOISE * 100.0 + NOISE);
    for ((b, f), (index, v)) in bursts.iter().zip(&figs).zip(&recs) {
        assert_eq!(*index, f.start);
        assert!((f.start as i64 - b.start as i64).abs() <= 2, "{b:?} {f:?}");
        assert!((f.len as i64 - b.len as i64).abs() <= 2, "{b:?} {f:?}");
        assert!((f.level_dbfs.unwrap() - level).abs() <= 0.2, "{b:?} {f:?}");
        assert!((f.snr_db.unwrap() - 20.0).abs() <= 0.5, "{b:?} {f:?}");
        assert!(!f.truncated);
        assert_eq!(v["len"], f.len);
        assert_eq!(f.dur_s, f.len as f64 / FS as f64);
    }
}

#[test]
fn bursts_at_15_db_are_detected_and_at_6_db_not() {
    for (snr, found) in [(15.0, true), (6.0, false)] {
        let bursts = spec_bursts(NOISE * 10f64.powf(snr / 10.0));
        let end = bursts.last().map(|b| b.start + b.len).unwrap() + 30_000;
        let x = signal(end, NOISE, &bursts, 4623);
        let (_, recs, figs) = detect(&BurstDetectConfig::default(), &x);
        if found {
            assert_eq!(recs.len(), bursts.len(), "{snr} dB");
            for (b, f) in bursts.iter().zip(&figs) {
                assert!((f.start as i64 - b.start as i64).abs() <= 2, "{b:?} {f:?}");
            }
        } else {
            assert!(recs.is_empty(), "{snr} dB: {recs:?}");
        }
    }
}

#[test]
fn the_frequency_of_a_tone_burst() {
    let b = Burst {
        start: 200_000,
        len: 5000,
        power: NOISE * 100.0,
        freq: 12_500.0 / FS as f64,
    };
    let x = signal(300_000, NOISE, &[b], 4624);
    let (_, recs, figs) = detect(&BurstDetectConfig::default(), &x);
    assert_eq!(recs.len(), 1);
    assert!(
        (figs[0].freq_hz.unwrap() - 12_500.0).abs() <= 500.0,
        "{:?}",
        figs[0]
    );
    assert!((recs[0].1["freq_hz"].as_f64().unwrap() - 12_500.0).abs() <= 500.0);
    // At 3 dB SNR (detected with a threshold of 3 dB over a window of 256) the frequency is
    // null.
    let cfg = BurstDetectConfig {
        threshold_db: 3.0,
        hysteresis_db: 1.0,
        window: 256,
        ..BurstDetectConfig::default()
    };
    let b = Burst {
        power: NOISE * 2.0,
        ..b
    };
    let x = signal(300_000, NOISE, &[b], 4625);
    let (_, recs, figs) = detect(&cfg, &x);
    assert_eq!(recs.len(), 1, "{recs:?}");
    assert!(figs[0].snr_db.unwrap() < 6.0);
    assert_eq!(figs[0].freq_hz, None);
    assert!(recs[0].1["freq_hz"].is_null());
}

#[test]
fn a_short_gap_joins_two_bursts() {
    let two = |gap: usize| {
        vec![
            Burst {
                start: 200_000,
                len: 1000,
                power: NOISE * 100.0,
                freq: 0.01,
            },
            Burst {
                start: 201_000 + gap,
                len: 1000,
                power: NOISE * 100.0,
                freq: 0.01,
            },
        ]
    };
    let x = signal(300_000, NOISE, &two(10), 4626);
    let cfg = BurstDetectConfig {
        min_gap_s: 20e-6,
        ..BurstDetectConfig::default()
    };
    let (_, recs, figs) = detect(&cfg, &x);
    assert_eq!(recs.len(), 1);
    assert!((figs[0].len as i64 - 2010).abs() <= 2, "{:?}", figs[0]);
    // With a window of one sample (bursts 40 dB above the noise and a threshold of 25 dB, so
    // that the noise of single samples does not start bursts) the gap of 10 samples is
    // resolved, and min_gap_s joins it.
    let loud: Vec<Burst> = two(10)
        .into_iter()
        .map(|b| Burst {
            power: NOISE * 1e4,
            ..b
        })
        .collect();
    let x = signal(300_000, NOISE, &loud, 4626);
    let one = BurstDetectConfig {
        window: 1,
        threshold_db: 25.0,
        ..BurstDetectConfig::default()
    };
    let (_, recs, _) = detect(&one, &x);
    assert_eq!(recs.len(), 2);
    let (_, recs, figs) = detect(
        &BurstDetectConfig {
            min_gap_s: 20e-6,
            ..one
        },
        &x,
    );
    assert_eq!(recs.len(), 1);
    assert!((figs[0].len as i64 - 2010).abs() <= 2, "{:?}", figs[0]);
}

#[test]
fn a_burst_shorter_than_min_duration_gives_no_record() {
    let bursts = [
        Burst {
            start: 200_000,
            len: 300,
            power: NOISE * 100.0,
            freq: 0.0,
        },
        Burst {
            start: 250_000,
            len: 3000,
            power: NOISE * 100.0,
            freq: 0.0,
        },
    ];
    let x = signal(450_000, NOISE, &bursts, 4627);
    let cfg = BurstDetectConfig {
        min_duration_s: 1e-3,
        ..BurstDetectConfig::default()
    };
    let (noise, recs, _) = detect(&cfg, &x);
    assert_eq!(recs.len(), 1);
    assert!((recs[0].0 as i64 - 250_000).abs() <= 2);
    // Both started: the noise records count them.
    let started: u64 = noise.iter().map(|v| v["bursts"].as_u64().unwrap()).sum();
    assert_eq!(started, 2);
}

#[test]
fn a_carrier_is_cut_and_then_becomes_the_noise() {
    let carrier = Burst {
        start: 300_000,
        len: 900_000,
        power: NOISE * 100.0,
        freq: 0.02,
    };
    let x = signal(1_200_000, NOISE, &[carrier], 4628);
    let cfg = BurstDetectConfig {
        max_duration_s: 0.02,
        ..BurstDetectConfig::default()
    };
    let (noise, recs, figs) = detect(&cfg, &x);
    assert!(!recs.is_empty());
    // The first bursts are cut at max_duration_s, one after the other.
    assert!(figs[0].truncated);
    assert!((figs[0].start as i64 - 300_000).abs() <= 2);
    for w in figs.windows(2) {
        if w[0].truncated {
            assert_eq!(w[1].start, w[0].start + w[0].len, "{w:?}");
        }
    }
    // Within 0.2 s the carrier is the noise: no burst starts after it.
    for f in &figs {
        assert!(f.start < 500_000, "{f:?}");
    }
    let level = db(NOISE * 100.0 + NOISE);
    for (k, v) in noise.iter().enumerate() {
        let index = k as u64 * v["n"].as_u64().unwrap();
        if index >= 500_000 && index + v["n"].as_u64().unwrap() <= 1_200_000 {
            let nz = v["noise_dbfs"].as_f64().unwrap();
            assert!((nz - level).abs() <= 0.3, "{v}");
            assert_eq!(v["bursts"], 0);
        }
    }
}

/// The trains of `packets`, joined.
fn trains(packets: &[Packet]) -> Vec<(u64, PacketFlags, Header, Vec<Pair>)> {
    let mut asm = Assembler::with_header(vec![0u8; pulses::payload_len(4096)], HEADER_BYTES);
    let mut out = Vec::new();
    for p in packets {
        if let Some(j) = asm.push(p) {
            let t = pulses::decode(j.data).unwrap();
            out.push((j.index, j.flags, t.header(), t.pairs().collect()));
        }
    }
    out
}

#[test]
fn a_pwm_transmission_is_one_pulse_train() {
    let mut rng = Pcg32::new(4629, 1);
    let bits: Vec<bool> = (0..40).map(|_| rng.below(2) == 1).collect();
    let t = Transmission {
        coding: Coding::Pwm {
            short_us: 500.0,
            long_us: 1000.0,
            gap_us: 500.0,
        },
        bits: &bits,
        repeats: 1,
        repeat_gap_us: 0.0,
        freq_offset_hz: 20_000.0,
        level_db: -20.0,
        timing_error: 0.0,
    };
    let start = 150_000;
    let n = start + t.duration_us() as usize + 100_000;
    let mut x = signal(n, NOISE, &[], 4630);
    let mut tx = vec![C32::default(); n - start];
    t.render(FS as f64, &mut tx).unwrap();
    for (d, s) in x[start..].iter_mut().zip(&tx) {
        *d += s;
    }
    let cfg = BurstDetectConfig {
        output: BurstDetectOutput::Pulses,
        ..BurstDetectConfig::default()
    };
    let mut det = block(&cfg);
    let (packets, _) = run(
        &mut det,
        &x,
        &mut std::iter::repeat(64),
        &mut std::iter::repeat(16),
    );
    let got = trains(&packets);
    assert_eq!(got.len(), 1, "{got:?}");
    let (index, flags, header, pairs) = &got[0];
    assert!((*index as i64 - start as i64).abs() <= 2);
    assert_eq!(*flags, PacketFlags::NONE);
    assert_eq!(header.modulation, Modulation::Ook);
    assert_eq!(header.channel, 0);
    assert_eq!(header.rate_hz, 1_000_000);
    assert!((header.freq_offset_hz - 20_000).abs() <= 100, "{header:?}");
    assert!((header.level_db10 + 200).abs() <= 3, "{header:?}");
    assert!((header.noise_db10 + 400).abs() <= 3, "{header:?}");
    let mut want = Vec::new();
    let mut open = None;
    for r in t.runs() {
        match r.level {
            Level::Off => want.push((open.take().unwrap(), r.us)),
            _ => open = Some(r.us),
        }
    }
    want.push((open.unwrap(), 0.0));
    assert_eq!(pairs.len(), want.len());
    for (k, (g, w)) in pairs.iter().zip(&want).enumerate() {
        assert!(
            (f64::from(g.pulse) - w.0).abs() <= 2.0,
            "pair {k}: {g:?} {w:?}"
        );
        assert!(
            (f64::from(g.gap) - w.1).abs() <= 2.0,
            "pair {k}: {g:?} {w:?}"
        );
    }
    // No noise records in this output.
    assert!(packets.iter().all(|p| !p.data().starts_with(b"{")));
}

#[test]
fn trains_end_at_max_pulses_and_at_a_cut_burst() {
    // 70 bursts of 300 samples, 700 apart; then a carrier that is cut.
    let mut bursts: Vec<Burst> = (0..70)
        .map(|k| Burst {
            start: 120_000 + 1000 * k,
            len: 300,
            power: NOISE * 100.0,
            freq: 0.0,
        })
        .collect();
    bursts.push(Burst {
        start: 300_000,
        len: 25_000,
        power: NOISE * 100.0,
        freq: 0.0,
    });
    let x = signal(400_000, NOISE, &bursts, 4631);
    let cfg = BurstDetectConfig {
        output: BurstDetectOutput::Pulses,
        max_pulses: 32,
        max_duration_s: 0.01,
        ..BurstDetectConfig::default()
    };
    let mut det = block(&cfg);
    let (packets, _) = run(
        &mut det,
        &x,
        &mut std::iter::repeat(500),
        &mut std::iter::repeat(3),
    );
    let got = trains(&packets);
    let lens: Vec<usize> = got.iter().map(|t| t.3.len()).collect();
    // 32 + 32 + 6, then the carrier: cut twice at 10 000 samples, one train each, and its
    // rest.
    assert_eq!(lens, [32, 32, 6, 1, 1, 1], "{got:?}");
    let truncated: Vec<bool> = got
        .iter()
        .map(|t| t.1.contains(PacketFlags::TRUNCATED))
        .collect();
    assert_eq!(truncated, [true, true, false, true, true, false]);
    // A train of 32 pairs is two packets, the first CONTINUED.
    assert!(packets[0].flags.contains(PacketFlags::CONTINUED));
    assert!((got[1].0 as i64 - got[0].0 as i64 - 32_000).abs() <= 2);
}

#[test]
fn extremes_do_not_break_the_detector() {
    let cfg = BurstDetectConfig {
        noise_window_s: 0.01,
        ..BurstDetectConfig::default()
    };
    // An empty capture.
    let mut det = block(&cfg);
    let mut out = vec![Packet::default(); 4];
    assert_eq!(det.process(&[], &mut out).unwrap().produced, 0);
    // Silence: noise records at the floor of -200 dBFS, no burst.
    let (noise, recs, _) = detect(&cfg, &vec![C32::default(); 100_000]);
    assert!(recs.is_empty());
    assert!(!noise.is_empty());
    for v in &noise {
        assert_eq!(v["noise_dbfs"], -200.0);
        assert_eq!(v["bursts"], 0);
    }
    // Full scale everywhere: a constant level, no burst.
    let (_, recs, _) = detect(&cfg, &vec![C32::new(1.0, -1.0); 100_000]);
    assert!(recs.is_empty());
    // NaN and infinities inside a burst: its level is null, the next burst is valid.
    let bursts = [
        Burst {
            start: 50_000,
            len: 2000,
            power: NOISE * 100.0,
            freq: 0.0,
        },
        Burst {
            start: 150_000,
            len: 2000,
            power: NOISE * 100.0,
            freq: 0.0,
        },
    ];
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = signal(200_000, NOISE, &bursts, 4632);
        x[51_000] = C32::new(bad, 0.0);
        let (_, recs, figs) = detect(&cfg, &x);
        assert_eq!(figs.len(), 2, "{bad}: {figs:?}");
        assert_eq!(figs[0].level_dbfs, None, "{bad}");
        assert!(recs[0].1["level_dbfs"].is_null());
        assert!((figs[1].level_dbfs.unwrap() - db(NOISE * 101.0)).abs() <= 0.2);
        assert!((figs[1].start as i64 - 150_000).abs() <= 2);
    }
    // NaN in the noise: the noise estimate is valid again later.
    let mut x = signal(200_000, NOISE, &bursts[1..], 4633);
    x[20_000] = C32::new(f32::NAN, f32::NAN);
    let (noise, _, figs) = detect(&cfg, &x);
    assert_eq!(figs.len(), 1);
    assert!((figs[0].snr_db.unwrap() - 20.0).abs() <= 0.5);
    assert!(noise.last().unwrap()["noise_dbfs"].as_f64().is_some());
}

fn scene(seed: u64) -> Vec<C32> {
    let mut bursts = Vec::new();
    let mut s = 30_000;
    let mut rng = Pcg32::new(seed, 2);
    while s < 380_000 {
        let len = 20 + rng.below(4000) as usize;
        bursts.push(Burst {
            start: s,
            len,
            power: NOISE * (20.0 + f64::from(rng.below(1000))),
            freq: f64::from(rng.below(100)) / 1000.0 - 0.05,
        });
        s += len + 30 + rng.below(3000) as usize;
    }
    // A long one that is cut.
    bursts.push(Burst {
        start: 390_000,
        len: 60_000,
        power: NOISE * 100.0,
        freq: 0.01,
    });
    signal(500_000, NOISE, &bursts, seed)
}

#[test]
fn the_records_do_not_depend_on_the_chunks_with_20_plans() {
    let x = scene(4634);
    for output in [BurstDetectOutput::Records, BurstDetectOutput::Pulses] {
        let cfg = BurstDetectConfig {
            output,
            noise_window_s: 0.01,
            max_duration_s: 0.02,
            max_pulses: 40,
            min_gap_s: 5e-6,
            ..BurstDetectConfig::default()
        };
        let mut det = block(&cfg);
        let (want, _) = run(
            &mut det,
            &x,
            &mut std::iter::repeat(1 << 20),
            &mut std::iter::repeat(10_000),
        );
        let least = if output == BurstDetectOutput::Records {
            50
        } else {
            4
        };
        assert!(want.len() >= least, "{output:?}: {}", want.len());
        for k in 0..20u64 {
            det.reset();
            let chunks = ChunkPlan::new(4635 + k, 1 + 211 * k as usize);
            let room = ChunkPlan::new(4735 + k, 1 + k as usize / 4);
            let (got, _) = run(&mut det, &x, &mut chunks.sizes(), &mut room.sizes());
            assert!(got == want, "{output:?} plan {k}");
        }
        // A call without output room consumes up to the first record and writes nothing.
        det.reset();
        let p = det.process(&x, &mut []).unwrap();
        assert_eq!(p.produced, 0);
        assert!(p.consumed > 0 && p.consumed < x.len());
        let mut one = [Packet::default()];
        let q = det.process(&x[p.consumed..], &mut one).unwrap();
        assert_eq!(one[0], want[0]);
        assert_eq!(q.produced, 1);
    }
}

#[test]
fn the_configuration_is_checked() {
    let ok = BurstDetectConfig::default();
    assert!(ok.validate(rate()).is_ok());
    let out_of_range = |c: BurstDetectConfig| {
        assert!(
            matches!(c.validate(rate()), Err(Error::OutOfRange { .. })),
            "{c:?}"
        );
    };
    for (name, lo, hi) in [
        ("threshold_db", 1.0, 60.0),
        ("noise_window_s", 1e-3, 60.0),
        ("min_duration_s", 0.0, 3600.0),
        ("min_gap_s", 0.0, 3600.0),
        ("max_duration_s", 1e-6, 3600.0),
        ("train_gap_s", 1e-6, 10.0),
    ] {
        let mut c = ok;
        c.set(name, ParamValue::F64(lo)).unwrap();
        c.set(name, ParamValue::F64(hi)).unwrap();
        assert!(c.set(name, ParamValue::F64(lo - 1e-9)).is_err(), "{name}");
        assert!(c.set(name, ParamValue::F64(hi * 1.0001)).is_err(), "{name}");
    }
    for (name, lo, hi) in [("window", 1, 1024), ("max_pulses", 1, 65_536)] {
        let mut c = ok;
        c.set(name, ParamValue::I64(lo)).unwrap();
        assert!(c.validate(rate()).is_ok());
        c.set(name, ParamValue::I64(hi)).unwrap();
        assert!(c.validate(rate()).is_ok());
        assert!(c.set(name, ParamValue::I64(lo - 1)).is_err(), "{name}");
        assert!(c.set(name, ParamValue::I64(hi + 1)).is_err(), "{name}");
    }
    out_of_range(BurstDetectConfig { window: 0, ..ok });
    out_of_range(BurstDetectConfig {
        threshold_db: 0.5,
        ..ok
    });
    out_of_range(BurstDetectConfig {
        hysteresis_db: -1.0,
        ..ok
    });
    // The hysteresis at most the threshold.
    let c = BurstDetectConfig {
        threshold_db: 10.0,
        hysteresis_db: 10.0,
        ..ok
    };
    assert!(c.validate(rate()).is_ok());
    assert!(matches!(
        BurstDetectConfig {
            hysteresis_db: 10.5,
            ..c
        }
        .validate(rate()),
        Err(Error::InvalidParameter {
            name: "hysteresis_db",
            ..
        })
    ));
    // The rate: 1 Hz to 2^32 - 1 Hz.
    assert!(ok.validate(Rate::hz(1).unwrap()).is_ok());
    assert!(ok.validate(Rate::hz(4_294_967_295).unwrap()).is_ok());
    assert!(matches!(
        ok.validate(Rate::hz(4_294_967_296).unwrap()),
        Err(Error::OutOfRange { .. })
    ));
    // max_duration_s: 1 to 2^40 samples.
    let short = BurstDetectConfig {
        max_duration_s: 1e-6,
        ..ok
    };
    assert!(short.validate(rate()).is_ok());
    assert!(matches!(
        short.validate(Rate::hz(400_000).unwrap()),
        Err(Error::InvalidParameter {
            name: "max_duration_s",
            ..
        })
    ));
    let long = BurstDetectConfig {
        max_duration_s: 3600.0,
        ..ok
    };
    assert!(long.validate(Rate::hz(305_000_000).unwrap()).is_ok());
    assert!(matches!(
        long.validate(Rate::hz(306_000_000).unwrap()),
        Err(Error::InvalidParameter { .. })
    ));
    // Run time: the thresholds and the gap rules; the rest is a build parameter.
    let mut det = block(&ok);
    det.set_param("threshold_db", ParamValue::F64(20.0))
        .unwrap();
    assert_eq!(det.param("threshold_db"), Ok(ParamValue::F64(20.0)));
    assert!(matches!(
        det.set_param("hysteresis_db", ParamValue::F64(25.0)),
        Err(Error::InvalidParameter { .. })
    ));
    assert_eq!(det.param("hysteresis_db"), Ok(ParamValue::F64(3.0)));
    det.set_param("min_gap_s", ParamValue::F64(1e-3)).unwrap();
    det.set_param("min_duration_s", ParamValue::F64(1e-3))
        .unwrap();
    assert_eq!(
        det.set_param("window", ParamValue::I64(8)),
        Err(Error::ReadOnlyParameter)
    );
}

#[test]
fn the_timing_and_the_storage() {
    let cfg = BurstDetectConfig::default();
    let det = block(&cfg);
    // S = 16 round(0.1 1e6 / 256) = 6256; B = min(1 + 16, 1e6, 16 S) = 17.
    assert_eq!(det.segment_len(), 6256);
    let t = det.timing();
    assert_eq!(t.ratio, Ratio::new(2, 17).unwrap());
    assert_eq!(
        t.kind,
        RatioKind::Packets {
            max_per_input: Ratio::new(2, 17).unwrap()
        }
    );
    let pulses = BurstDetectConfig {
        output: BurstDetectOutput::Pulses,
        min_gap_s: 1e-3,
        ..cfg
    };
    // B = 1 + 1000; 1200 pairs are 40 fragments.
    assert_eq!(block(&pulses).timing().ratio, Ratio::new(80, 1001).unwrap());
    let records = BurstDetectBlock::<VecStorage>::storage_bytes(&cfg, rate()).unwrap();
    assert_eq!(
        records,
        4 * 1024 * 2 + 8 * 1024 + 4 * 16 * 2 + 8 + 3 * 4 * 33
    );
    assert_eq!(
        BurstDetectBlock::<VecStorage>::storage_bytes(&pulses, rate()).unwrap(),
        records + 8 * 1200
    );
    assert_eq!(
        BurstDetectBlock::<VecStorage>::rate_out(&cfg, rate()).unwrap(),
        Rate::new(2_000_000, 17).unwrap()
    );
}

#[test]
fn reset_starts_over() {
    let x = scene(4636);
    let cfg = BurstDetectConfig::default();
    let mut det = block(&cfg);
    let (a, _) = run(
        &mut det,
        &x,
        &mut std::iter::repeat(4096),
        &mut std::iter::repeat(64),
    );
    det.reset();
    assert_eq!(det.bursts_measured(), 0);
    assert!(det.noise().is_nan());
    let (b, _) = run(
        &mut det,
        &x,
        &mut std::iter::repeat(4096),
        &mut std::iter::repeat(64),
    );
    assert_eq!(a, b);
}

#[test]
fn the_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BurstDetectBlock<VecStorage>>();
    assert_send_sync::<BurstDetectConfig>();
    assert_send_sync::<BurstFigures>();
}

/// FNV-1a over the index, the flags and the bytes of every packet.
fn digest(packets: &[Packet]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |b: u8| {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for p in packets {
        p.index.to_le_bytes().into_iter().for_each(&mut eat);
        p.flags.bits().to_le_bytes().into_iter().for_each(&mut eat);
        p.data().iter().copied().for_each(&mut eat);
    }
    h
}

/// The detector is shared with `pulse_describe`; its records stay those of the block before it
/// was shared, bit for bit: the digests of the records of four scenes in both outputs, with
/// cuts, joined gaps, dropped short bursts and a changed threshold, as `main` wrote them.
#[test]
fn the_records_are_those_of_the_detector_before_it_was_shared() {
    let mut got = Vec::new();
    for (k, seed) in [4637u64, 4638, 4639, 4640].into_iter().enumerate() {
        let x = scene(seed);
        for output in [BurstDetectOutput::Records, BurstDetectOutput::Pulses] {
            let cfg = BurstDetectConfig {
                output,
                noise_window_s: [0.01, 0.1, 0.003, 0.02][k],
                max_duration_s: [0.02, 1.0, 0.005, 0.0015][k],
                min_gap_s: [5e-6, 0.0, 1e-4, 2e-5][k],
                min_duration_s: [0.0, 1e-4, 0.0, 5e-5][k],
                window: [16, 1, 64, 7][k],
                hysteresis_db: [3.0, 0.0, 6.0, 1.0][k],
                max_pulses: [40, 1200, 3, 100][k],
                ..BurstDetectConfig::default()
            };
            let mut det = block(&cfg);
            let (mut packets, _) = run(
                &mut det,
                &x[..250_000],
                &mut std::iter::repeat(777),
                &mut std::iter::repeat(5),
            );
            det.set_param("threshold_db", ParamValue::F64(14.0))
                .unwrap();
            let (rest, _) = run(
                &mut det,
                &x[250_000..],
                &mut std::iter::repeat(4096),
                &mut std::iter::repeat(64),
            );
            packets.extend(rest);
            got.push(digest(&packets));
        }
    }
    let want: [u64; 8] = [
        0x2c94_5781_5956_1f78,
        0x1e1a_c470_9706_5f28,
        0xdd59_48ee_f440_3bcc,
        0xd889_64fa_ab3d_5496,
        0xc914_414e_1431_b64d,
        0x7dcf_58bf_0196_b3d5,
        0x0f0d_dae1_3c40_341b,
        0x1373_2448_c4b2_5543,
    ];
    assert_eq!(got, want, "{got:#x?}");
}
