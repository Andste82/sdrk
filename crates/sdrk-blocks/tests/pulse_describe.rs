//! The block `PulseDescribeBlock` at 1 MHz with noise at -40 dBFS and `window` 16 (the tests
//! of the specification, seeds 1 to 16): the pulses against the bursts of `burst_detect` bit
//! for bit, the rise and fall of raised-cosine edges, a linear FM pulse, a tone pulse, the
//! repetition interval, the droop, the extremes, the chunk invariance with 20 plans of input
//! and output room, and the checks of the configuration.
#![allow(
    clippy::many_single_char_names,
    clippy::print_stderr,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

mod common;

use common::{VecStorage, check_exact_storage, records, run_packets, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    ArenaStorage, Block, BurstDetectBlock, BurstDetectConfig, Error, FreqModel, Packet, ParamValue,
    PulseDescribeBlock, PulseDescribeConfig, PulseFigures,
};
use sdrk_kernels::{C32, Rate, RatioKind};
use sdrk_testkit::r#gen as signals;
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::Value;

const FS: f64 = 1e6;
const NOISE: f64 = 1e-4;

fn rate() -> Rate {
    Rate::hz(1_000_000).unwrap()
}

/// The defaults with the noise estimate over 10 ms.
fn cfg() -> PulseDescribeConfig {
    PulseDescribeConfig {
        noise_window_s: 0.01,
        ..PulseDescribeConfig::default()
    }
}

fn block(cfg: &PulseDescribeConfig) -> PulseDescribeBlock<VecStorage> {
    PulseDescribeBlock::new(cfg, rate(), &mut VecStorage).unwrap()
}

/// The detector of `cfg` as `burst_detect` (`output` `records`).
fn burst_cfg(c: &PulseDescribeConfig) -> BurstDetectConfig {
    BurstDetectConfig {
        threshold_db: c.threshold_db,
        hysteresis_db: c.hysteresis_db,
        window: c.window,
        noise_window_s: c.noise_window_s,
        min_duration_s: c.min_duration_s,
        min_gap_s: c.min_gap_s,
        max_duration_s: c.max_duration_s,
        ..BurstDetectConfig::default()
    }
}

/// `n` samples of complex noise at -40 dBFS with `add` added.
fn noisy(n: usize, seed: u64, add: impl Fn(&mut [Complex64])) -> Vec<C32> {
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    signals::noise(&mut x, &mut Pcg32::new(seed, 7), NOISE);
    add(&mut x);
    let mut out = vec![C32::default(); n];
    signals::write_as(&x, &mut out);
    out
}

/// Adds `s` to `x` from `at`.
fn put(x: &mut [Complex64], at: usize, s: &[Complex64]) {
    for (d, v) in x[at..].iter_mut().zip(s) {
        *d += v;
    }
}

/// The records of `x` in calls of 333 samples with room for 3 packets.
fn describe(cfg: &PulseDescribeConfig, x: &[C32]) -> Vec<(u64, Value)> {
    let mut b = block(cfg);
    records(&run_packets(
        &mut b,
        x,
        &mut std::iter::repeat(333),
        &mut std::iter::repeat(3),
    ))
}

/// The pulse figures of `x` in order (their records written with room to spare).
fn pulses(cfg: &PulseDescribeConfig, x: &[C32]) -> Vec<PulseFigures> {
    let mut b = block(cfg);
    let mut figs = Vec::new();
    for c in x.chunks(500).chain(core::iter::once(&[][..])) {
        let mut out = vec![Packet::default(); 8];
        let p = b.process(c, &mut out).unwrap();
        assert_eq!(p.consumed, c.len());
        let n = out[..p.produced]
            .iter()
            .filter(|q| q.data().starts_with(b"{\"type\":\"pulse\""))
            .count();
        assert!(n <= 1, "several pulses in one call");
        if n == 1 {
            figs.push(*b.last_pulse().unwrap());
        }
    }
    figs
}

/// The mean of `e` within `mean`, each value within `mean` of the truth or within 4 measured
/// standard deviations of the mean, the RMS (the precision about the truth) at most `rms`.
fn check(what: &str, e: &[f64], mean: f64, rms: f64) {
    let n = e.len() as f64;
    let m = e.iter().sum::<f64>() / n;
    let r = (e.iter().map(|v| v * v).sum::<f64>() / n).sqrt();
    let sd = (e.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n).sqrt();
    eprintln!("{what}: mean {m:+.3e} rms {r:.3e}");
    assert!(m.abs() <= mean, "{what}: mean {m:e} above {mean:e} ({e:?})");
    for v in e {
        assert!(
            v.abs() <= mean || (v - m).abs() <= 4.0 * sd,
            "{what}: {v:e} beyond {mean:e} and 4 sd {sd:e} about {m:e}"
        );
    }
    assert!(r <= rms, "{what}: rms {r:e} above {rms:e}");
}

/// The scenes of the `burst_detect` tests: tone bursts of 20 to 4000 samples at 13 to 30 dB,
/// gaps of 30 to 3000 samples, a carrier of 60 000 samples that is cut.
fn scene(seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 2);
    let mut bursts = Vec::new();
    let mut s = 30_000usize;
    while s < 380_000 {
        let len = 20 + rng.below(4000) as usize;
        let power = NOISE * (20.0 + f64::from(rng.below(1000)));
        let freq = f64::from(rng.below(100)) / 1000.0 - 0.05;
        bursts.push((s, len, power, freq));
        s += len + 30 + rng.below(3000) as usize;
    }
    bursts.push((390_000, 60_000, NOISE * 100.0, 0.01));
    noisy(500_000, seed, |x| {
        for &(start, len, power, freq) in &bursts {
            let mut t = vec![Complex64::new(0.0, 0.0); len];
            signals::tone(&mut t, freq, power.sqrt(), 0.3, start as u64);
            put(x, start, &t);
        }
    })
}

/// The records of `burst_detect` of the same detector.
fn bursts(c: &PulseDescribeConfig, x: &[C32]) -> Vec<(u64, Value)> {
    let mut b = BurstDetectBlock::new(&burst_cfg(c), rate(), &mut VecStorage).unwrap();
    records(&run_packets(
        &mut b,
        x,
        &mut std::iter::repeat(4096),
        &mut std::iter::repeat(16),
    ))
}

#[test]
fn the_pulses_are_the_bursts_of_burst_detect() {
    let configs = [
        cfg(),
        PulseDescribeConfig {
            max_duration_s: 0.02,
            min_gap_s: 5e-6,
            ..cfg()
        },
        PulseDescribeConfig {
            window: 64,
            hysteresis_db: 6.0,
            min_duration_s: 1e-4,
            max_duration_s: 0.005,
            points: 16,
            edge_span: 8,
            ..cfg()
        },
        PulseDescribeConfig {
            window: 1,
            threshold_db: 14.0,
            max_duration_s: 0.0015,
            points: 4096,
            edge_smooth: 64,
            edge_span: 4096,
            ..cfg()
        },
        PulseDescribeConfig {
            window: 7,
            noise_window_s: 0.003,
            min_gap_s: 2e-5,
            points: 17,
            edge_span: 1000,
            ..cfg()
        },
    ];
    for (k, c) in configs.iter().enumerate() {
        let x = scene(4671 + k as u64);
        let want = bursts(c, &x);
        let got = describe(c, &x);
        let b: Vec<_> = want.iter().filter(|r| r.1["type"] == "burst").collect();
        let p: Vec<_> = got.iter().filter(|r| r.1["type"] == "pulse").collect();
        assert!(b.len() >= 20, "config {k}: {}", b.len());
        assert_eq!(b.len(), p.len(), "config {k}");
        for ((bi, bv), (pi, pv)) in b.iter().zip(&p) {
            assert_eq!(bi, pi, "config {k}");
            for key in ["len", "level_dbfs", "snr_db", "truncated"] {
                assert_eq!(bv[key], pv[key], "config {k} {key}: {bv} {pv}");
            }
            match (bv["freq_hz"].as_f64(), pv["freq_hz"].as_f64()) {
                (Some(a), Some(b)) => assert!((a - b).abs() <= 1.0, "config {k}: {bv} {pv}"),
                (None, None) => {}
                other => panic!("config {k}: {other:?}"),
            }
        }
        // The noise records: those of burst_detect with bursts named pulses.
        let nb: Vec<_> = want.iter().filter(|r| r.1["type"] == "noise").collect();
        let np: Vec<_> = got.iter().filter(|r| r.1["type"] == "noise").collect();
        assert_eq!(nb.len(), np.len());
        for (a, b) in nb.iter().zip(&np) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1["n"], b.1["n"]);
            assert_eq!(a.1["noise_dbfs"], b.1["noise_dbfs"]);
            assert_eq!(a.1["bursts"], b.1["pulses"]);
        }
    }
}

/// A pulse of raised-cosine edges of the 10–90 % time `tr`, 2000 samples at the SNR `snr`
/// from sample 20 000.3, of a random phase.
fn edge(tr: f64, snr: f64, seed: u64) -> Vec<C32> {
    let amp = (NOISE * 10f64.powf(snr / 10.0)).sqrt();
    let ph = f64::from(Pcg32::new(seed, 3).next_u32()) / 4_294_967_296.0 * core::f64::consts::TAU;
    noisy(30_000, seed, |x| {
        let mut p = vec![Complex64::new(0.0, 0.0); 30_000];
        signals::edge_pulse(&mut p, 0.0, amp, ph, 20_000.3, 2000.0, tr, 0);
        put(x, 0, &p);
    })
}

#[test]
fn the_rise_and_the_fall_of_raised_cosine_edges() {
    for (tr, snr, mean, rms) in [
        (10.0, 30.0, 1.0, 1.2),
        (10.0, 20.0, 1.5, 2.4),
        (50.0, 30.0, 1.5, 1.8),
        (50.0, 20.0, 3.0, 6.5),
    ] {
        let (mut rise, mut fall) = (Vec::new(), Vec::new());
        for s in 1..=16u64 {
            let f = pulses(&cfg(), &edge(tr, snr, s));
            assert_eq!(f.len(), 1, "{tr} {snr} dB seed {s}: {f:?}");
            let f = f[0];
            let (r, d) = (f.rise_s, f.fall_s);
            assert!(r.is_some() && d.is_some(), "{tr} {snr} dB seed {s}: {f:?}");
            rise.push(r.unwrap() * FS - tr);
            fall.push(d.unwrap() * FS - tr);
        }
        check(&format!("rise {tr} at {snr} dB"), &rise, mean, rms);
        check(&format!("fall {tr} at {snr} dB"), &fall, mean, rms);
    }
    for s in 1..=16u64 {
        let f = pulses(&cfg(), &edge(10.0, 15.0, s));
        assert_eq!(f.len(), 1);
        assert_eq!((f[0].rise_s, f[0].fall_s), (None, None), "seed {s}");
    }
}

#[test]
fn a_linear_fm_pulse_is_linear_with_its_slope() {
    let k = 2e8;
    for (snr, mean, rms) in [(20.0, 1e-3, 1.4e-3), (10.0, 5e-3, 7.7e-3)] {
        let mut err = Vec::new();
        for s in 1..=16u64 {
            let amp = (NOISE * 10f64.powf(snr / 10.0)).sqrt();
            let x = noisy(30_000, s, |x| {
                let mut p = vec![Complex64::new(0.0, 0.0); 1024];
                signals::chirp(&mut p, -0.1, -0.1 + k * 1024.0 / FS / FS, 1024, amp, 0);
                put(x, 20_000, &p);
            });
            let f = pulses(&cfg(), &x);
            assert_eq!(f.len(), 1, "{snr} dB seed {s}: {f:?}");
            assert_eq!(
                f[0].model,
                Some(FreqModel::Linear),
                "{snr} dB seed {s}: {f:?}"
            );
            err.push(f[0].slope_hz_s.unwrap() / k - 1.0);
        }
        check(&format!("slope at {snr} dB"), &err, mean, rms);
    }
}

#[test]
fn a_tone_pulse_is_constant_at_its_frequency() {
    for s in 1..=16u64 {
        let amp = (NOISE * 100.0).sqrt();
        let x = noisy(30_000, s, |x| {
            let mut p = vec![Complex64::new(0.0, 0.0); 2000];
            signals::tone(&mut p, 0.0125, amp, 0.0, 0);
            put(x, 20_000, &p);
        });
        let f = pulses(&cfg(), &x);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].model, Some(FreqModel::Constant), "seed {s}: {f:?}");
        assert!((f[0].freq_hz.unwrap() - 12_500.0).abs() <= 500.0, "{f:?}");
    }
}

#[test]
fn pulses_every_1000_samples_give_their_interval() {
    let amp = (NOISE * 100.0).sqrt();
    let x = noisy(40_000, 9, |x| {
        let mut p = vec![Complex64::new(0.0, 0.0); 300];
        signals::tone(&mut p, 0.01, amp, 0.0, 0);
        for k in 0..20 {
            put(x, 20_000 + 1000 * k, &p);
        }
    });
    let f = pulses(&cfg(), &x);
    assert_eq!(f.len(), 20);
    assert_eq!(f[0].pri_s, None);
    for g in &f[1..] {
        assert!((g.pri_s.unwrap() - 1e-3).abs() <= 2e-6, "{g:?}");
    }
}

#[test]
fn a_falling_level_gives_the_droop() {
    let mut droop = Vec::new();
    for s in 1..=16u64 {
        let x = noisy(30_000, s, |x| {
            let p: Vec<Complex64> = (0..4000)
                .map(|n| {
                    let db = 30.0 - f64::from(n) / 4000.0;
                    Complex64::new((NOISE * 10f64.powf(db / 10.0)).sqrt(), 0.0)
                })
                .collect();
            put(x, 20_000, &p);
        });
        let f = pulses(&cfg(), &x);
        assert_eq!(f.len(), 1);
        let d = f[0].droop_db.unwrap();
        assert!((d + 0.56).abs() <= 0.1, "seed {s}: {d}");
        droop.push(d);
    }
    eprintln!("droop {droop:?}");
}

#[test]
fn the_extremes() {
    let c = cfg();
    let mut b = block(&c);
    let mut out = vec![Packet::default(); 4];
    assert_eq!(b.process(&[], &mut out).unwrap().produced, 0);
    // Silence: noise records, no pulse.
    let r = describe(&c, &vec![C32::default(); 100_000]);
    assert!(
        r.iter()
            .all(|r| r.1["type"] == "noise" && r.1["pulses"] == 0)
    );
    // A NaN or an infinity in a pulse: every figure but len and truncated null; the next
    // pulse is valid.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let amp = (NOISE * 100.0).sqrt();
        let mut x = noisy(60_000, 3, |x| {
            let mut p = vec![Complex64::new(0.0, 0.0); 2000];
            signals::tone(&mut p, 0.01, amp, 0.0, 0);
            put(x, 20_000, &p);
            put(x, 40_000, &p);
        });
        x[21_000] = C32::new(bad, 0.0);
        let f = pulses(&c, &x);
        assert_eq!(f.len(), 2, "{bad}: {f:?}");
        let r = describe(&c, &x);
        let p: Vec<_> = r.iter().filter(|r| r.1["type"] == "pulse").collect();
        for key in [
            "level_dbfs",
            "snr_db",
            "freq_hz",
            "rise_s",
            "fall_s",
            "droop_db",
            "pri_s",
            "model",
            "slope_hz_s",
        ] {
            assert!(p[0].1[key].is_null(), "{bad} {key}: {}", p[0].1);
        }
        assert!(p[0].1["len"].as_u64().unwrap() > 1000);
        assert_eq!(p[0].1["truncated"], false);
        assert_eq!(f[1].model, Some(FreqModel::Constant));
        assert!((f[1].pri_s.unwrap() - 0.02).abs() < 1e-5);
        assert!(f[1].rise_s.is_none_or(|v| v > 0.0));
    }
    // A pulse of one sample far above the noise, with the window of one sample.
    let one = PulseDescribeConfig {
        window: 1,
        threshold_db: 25.0,
        ..c
    };
    let mut x = noisy(30_000, 4, |_| {});
    x[20_000] = C32::new(0.5, 0.0);
    let f = pulses(&one, &x);
    assert_eq!(f.len(), 1);
    assert_eq!(f[0].len, 1);
    assert_eq!((f[0].freq_hz, f[0].model), (None, None));
    // Full scale everywhere: no pulse.
    assert_eq!(pulses(&c, &vec![C32::new(1.0, -1.0); 100_000]), Vec::new());
}

#[test]
fn the_records_do_not_depend_on_the_chunks_with_20_plans() {
    let x = scene(4690);
    let c = PulseDescribeConfig {
        max_duration_s: 0.02,
        min_gap_s: 5e-6,
        points: 64,
        edge_span: 300,
        ..cfg()
    };
    let mut b = block(&c);
    let want = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(1 << 20),
        &mut std::iter::repeat(10_000),
    );
    assert!(want.len() >= 60, "{}", want.len());
    for (k, plan) in twenty_plans(4691).into_iter().enumerate() {
        b.reset();
        let room = ChunkPlan::new(4791 + k as u64, 1 + k / 4);
        let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
        assert!(got == want, "plan {k}");
    }
    // A call without output room consumes up to the first record and writes nothing.
    b.reset();
    let p = b.process(&x, &mut []).unwrap();
    assert_eq!(p.produced, 0);
    assert!(p.consumed > 0 && p.consumed < x.len());
    let mut one = [Packet::default()];
    let q = b.process(&x[p.consumed..], &mut one).unwrap();
    assert_eq!(q.produced, 1);
    assert_eq!(one[0], want[0]);
}

#[test]
fn the_configuration_is_checked() {
    let ok = PulseDescribeConfig::default();
    assert!(ok.validate(rate()).is_ok());
    let range = |c: PulseDescribeConfig| {
        assert!(
            matches!(c.validate(rate()), Err(Error::OutOfRange { .. })),
            "{c:?}"
        );
    };
    range(PulseDescribeConfig { points: 15, ..ok });
    range(PulseDescribeConfig { points: 4097, ..ok });
    range(PulseDescribeConfig {
        edge_smooth: 0,
        ..ok
    });
    range(PulseDescribeConfig {
        edge_smooth: 65,
        ..ok
    });
    range(PulseDescribeConfig { edge_span: 7, ..ok });
    range(PulseDescribeConfig {
        edge_span: 4097,
        ..ok
    });
    range(PulseDescribeConfig { window: 0, ..ok });
    range(PulseDescribeConfig { window: 1025, ..ok });
    range(PulseDescribeConfig {
        threshold_db: 0.5,
        ..ok
    });
    assert!(matches!(
        PulseDescribeConfig {
            hysteresis_db: 11.0,
            ..ok
        }
        .validate(rate()),
        Err(Error::InvalidParameter { .. })
    ));
    assert!(matches!(
        ok.validate(Rate::hz(4_294_967_296).unwrap()),
        Err(Error::OutOfRange { .. })
    ));
    let mut c = ok;
    c.set("edge_span", ParamValue::I64(100)).unwrap();
    assert_eq!(c.get("edge_span").unwrap(), ParamValue::I64(100));
    assert_eq!(
        c.set("nope", ParamValue::I64(1)),
        Err(Error::UnknownParameter)
    );
    let mut b = block(&ok);
    assert_eq!(
        b.set_param("points", ParamValue::I64(64)),
        Err(Error::ReadOnlyParameter)
    );
    b.set_param("threshold_db", ParamValue::F64(14.0)).unwrap();
    assert_eq!(b.param("threshold_db").unwrap(), ParamValue::F64(14.0));
    assert!(b.set_param("hysteresis_db", ParamValue::F64(20.0)).is_err());
    assert_eq!(b.param("hysteresis_db").unwrap(), ParamValue::F64(3.0));
}

#[test]
fn the_timing_and_the_storage() {
    let c = cfg();
    let b = block(&c);
    let bd = BurstDetectBlock::new(&burst_cfg(&c), rate(), &mut VecStorage).unwrap();
    assert_eq!(b.timing().ratio, bd.timing().ratio);
    assert!(matches!(b.timing().kind, RatioKind::Packets { .. }));
    assert_eq!(
        PulseDescribeBlock::<VecStorage>::rate_out(&c, rate()).unwrap(),
        BurstDetectBlock::<VecStorage>::rate_out(&burst_cfg(&c), rate()).unwrap()
    );
    let bytes = PulseDescribeBlock::<VecStorage>::storage_bytes(&c, rate()).unwrap();
    let det = BurstDetectBlock::<VecStorage>::storage_bytes(&burst_cfg(&c), rate()).unwrap();
    // The series and engine at 256 points (Nf 512, the twiddles of Nf / 2 too), the three
    // snapshots of 2 E + L + 1; the detector ends on 4 bytes short of the alignment of f64.
    assert_eq!(bytes, det + 4 + 24 * 256 + 20 * 512 + 2 * 512 + 3 * 4 * 145);
    for c in [
        c,
        PulseDescribeConfig {
            points: 17,
            window: 3,
            edge_span: 9,
            ..c
        },
    ] {
        let bytes = PulseDescribeBlock::<ArenaStorage<'_>>::storage_bytes(&c, rate()).unwrap();
        check_exact_storage(bytes, |arena| {
            PulseDescribeBlock::new(&c, rate(), arena).map(|_| ())
        });
    }
}

#[test]
fn reset_starts_over() {
    let x = scene(4692);
    let mut b = block(&cfg());
    let a = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(999),
        &mut std::iter::repeat(3),
    );
    b.reset();
    assert!(b.last_pulse().is_none());
    let c = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(999),
        &mut std::iter::repeat(3),
    );
    assert_eq!(a, c);
}

#[test]
fn the_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PulseDescribeBlock<VecStorage>>();
    assert_send_sync::<PulseDescribeConfig>();
    assert_send_sync::<PulseFigures>();
}
