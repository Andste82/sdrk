//! The block `CarrierEstimateBlock` at 1 MHz (the tests of the specification): BPSK, QPSK,
//! 8PSK and 16-QAM with root-raised-cosine pulses at 7.3 samples per symbol and the offsets
//! `12 300 + 700 s` Hz, an offset beyond `fs / (2 p)`, a lost line, a known tone, the limit of
//! the offset, the precision against the spread over seeds, noise alone, the extremes, the chunk
//! invariance with 20 plans and the checks of the configuration.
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

use common::{VecStorage, map_points, records, run_packets, shape, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    Block, CarrierEstimateBlock, CarrierEstimateConfig, CarrierFigures, Error, Packet, ParamValue,
    SymbolMapConstellation,
};
use sdrk_kernels::{C32, Rate};
use sdrk_testkit::r#gen::{self as signals, Psk, PskTest, Pulse};
use sdrk_testkit::impair::{Awgn, FrequencyOffset, Impairment};
use sdrk_testkit::{ChunkPlan, Pcg32};

const FS: u64 = 1_000_000;
const SPS: f64 = 7.3;
/// The samples of an estimate at the defaults, `A N`.
const EST: usize = 16 * 4096;
const N: f64 = 4096.0;

fn rate() -> Rate {
    Rate::hz(FS).unwrap()
}

fn block(cfg: &CarrierEstimateConfig) -> CarrierEstimateBlock<VecStorage> {
    CarrierEstimateBlock::new(cfg, rate(), &mut VecStorage).unwrap()
}

fn cfg(power: u32) -> CarrierEstimateConfig {
    CarrierEstimateConfig {
        power,
        ..CarrierEstimateConfig::default()
    }
}

fn f0(seed: u64) -> f64 {
    12_300.0 + 700.0 * seed as f64
}

fn c32(x: &[Complex64]) -> Vec<C32> {
    let mut out = vec![C32::default(); x.len()];
    signals::write_as(x, &mut out);
    out
}

/// The signal of power 0.1 mixed to `offset`, with noise for the Es/N0 `snr_db` (none for
/// infinity).
fn channel(mut x: Vec<Complex64>, offset: f64, snr_db: f64, seed: u64) -> Vec<C32> {
    let n = x.len();
    let p = x.iter().map(Complex64::norm_sqr).sum::<f64>() / n as f64;
    let k = (0.1 / p).sqrt();
    for v in &mut x {
        *v *= k;
    }
    let mut y = Vec::with_capacity(n);
    FrequencyOffset::new(offset, FS as f64)
        .unwrap()
        .process(&x, &mut y);
    if snr_db.is_finite() {
        let sigma = (0.1 * SPS / (2.0 * 10f64.powf(snr_db / 10.0))).sqrt();
        let mut z = Vec::with_capacity(n);
        Awgn::new(sigma, seed).unwrap().process(&y, &mut z);
        y = z;
    }
    c32(&y)
}

/// BPSK or QPSK of `PskTest` with the root-raised cosine of roll-off 0.35.
fn psk(m: Psk, n: usize, offset: f64, snr_db: f64, seed: u64) -> Vec<C32> {
    let mut g = PskTest::new(m, SPS, 0.35);
    g.pulse = Pulse::RootRaisedCosine;
    g.offset = -(g.span as f64 + 1.0) * SPS;
    let symbols = (n as f64 / SPS) as usize + 2 * g.span + 4;
    let mut rng = Pcg32::new(seed, 11);
    let bits: Vec<u8> = (0..m.bits_per_symbol() * symbols)
        .map(|_| (rng.next_u32() & 1) as u8)
        .collect();
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    g.generate(&bits, 0, &mut x);
    channel(x, offset, snr_db, seed)
}

/// 8PSK or 16-QAM: the points of `symbol_map` shaped by the root-raised cosine of roll-off 0.35.
fn mapped(c: SymbolMapConstellation, n: usize, offset: f64, snr_db: f64, seed: u64) -> Vec<C32> {
    let points = map_points(c, (n as f64 / SPS) as usize + 40, seed);
    channel(shape(&points, SPS, 0.35, n), offset, snr_db, seed)
}

/// The figures of every estimate of `x`, run in calls of one estimate each.
fn estimates(cfg: &CarrierEstimateConfig, x: &[C32]) -> Vec<CarrierFigures> {
    let mut b = block(cfg);
    let span = cfg.averages * cfg.fft_size;
    let mut out = vec![Packet::default(); 1];
    let mut figs = Vec::new();
    for chunk in x.chunks(span) {
        let p = b.process(chunk, &mut out).unwrap();
        assert_eq!(p.consumed, chunk.len());
        if chunk.len() == span {
            figs.push(*b.last_figures().unwrap());
        }
    }
    figs
}

/// The error in bins of the line of `x^p`, `(offset_hz - f0) p N / fs`.
fn line_bins(f: &CarrierFigures, f0: f64) -> f64 {
    (f.offset_hz.unwrap_or(f64::NAN) - f0) * f64::from(f.power) * N / FS as f64
}

fn check(power: u32, signal: &dyn Fn(u64) -> Vec<C32>, tol: f64, what: &str) {
    for seed in 1..=16 {
        let f = estimates(&cfg(power), &signal(seed))[0];
        let e = line_bins(&f, f0(seed));
        assert!(e.abs() <= tol, "{what} seed {seed}: {e} line bins, {f:?}");
        assert!(f.resolved, "{what} seed {seed}: {f:?}");
        assert_eq!((f.bad, f.n, f.power), (0, EST as u64, power));
    }
}

#[test]
fn bpsk_and_qpsk() {
    for (snr, tol) in [(20.0, 0.04), (6.0, 0.06)] {
        check(2, &|s| psk(Psk::Bpsk, EST, f0(s), snr, s), tol, "bpsk");
    }
    for (snr, tol) in [(20.0, 0.05), (10.0, 0.2)] {
        check(4, &|s| psk(Psk::Qpsk, EST, f0(s), snr, s), tol, "qpsk");
    }
}

#[test]
fn psk8_and_qam16() {
    for (snr, tol) in [(30.0, 0.06), (20.0, 0.2)] {
        check(
            8,
            &|s| mapped(SymbolMapConstellation::Psk8, EST, f0(s), snr, s),
            tol,
            "8psk",
        );
    }
    for seed in 1..=16 {
        let x = mapped(SymbolMapConstellation::Qam16, EST, f0(seed), 30.0, seed);
        let f = estimates(&cfg(4), &x)[0];
        let e = line_bins(&f, f0(seed));
        assert!(e.abs() <= 0.1, "qam16 seed {seed}: {e} line bins, {f:?}");
    }
}

#[test]
fn an_offset_beyond_a_candidate_spacing() {
    // 0.2 fs is beyond fs / (2 p): the line of x^4 wraps, the centroid picks the candidate.
    for seed in 1..=16 {
        let f = estimates(&cfg(4), &psk(Psk::Qpsk, EST, 200_000.0, 20.0, seed))[0];
        let e = line_bins(&f, 200_000.0);
        assert!(e.abs() <= 0.05, "seed {seed}: {f:?}");
        assert!(f.resolved);
        assert!((f.centroid_hz.unwrap() - 200_000.0).abs() < 2000.0, "{f:?}");
    }
    // max_offset_hz of fs / (2 p) leaves one candidate at 0.1 fs.
    let c = CarrierEstimateConfig {
        max_offset_hz: FS as f64 / 8.0,
        ..cfg(4)
    };
    for seed in 1..=16 {
        let f = estimates(&c, &psk(Psk::Qpsk, EST, 100_000.0, 20.0, seed))[0];
        assert!(line_bins(&f, 100_000.0).abs() <= 0.05, "seed {seed}: {f:?}");
        assert!(f.resolved);
    }
}

#[test]
fn a_lost_line_and_noise_alone() {
    for seed in 1..=16 {
        let f = estimates(&cfg(4), &psk(Psk::Qpsk, EST, f0(seed), 3.0, seed))[0];
        assert_eq!(f.offset_hz, None, "seed {seed}: {f:?}");
        assert_eq!(f.precision_hz, None);
        assert!(!f.resolved);
        assert!(f.strength_db.unwrap() < 6.0);
    }
    for seed in 1..=16 {
        let mut x = vec![Complex64::new(0.0, 0.0); 2 * EST];
        signals::noise(&mut x, &mut Pcg32::new(seed, 7), 0.1);
        for power in [1, 2, 4, 8] {
            for f in estimates(&cfg(power), &c32(&x)) {
                assert_eq!(f.offset_hz, None, "seed {seed} power {power}: {f:?}");
                assert!(!f.resolved);
            }
        }
    }
}

#[test]
fn a_known_tone() {
    let tone = 67_708.0;
    let c = CarrierEstimateConfig {
        power: 1,
        tone_hz: tone,
        ..CarrierEstimateConfig::default()
    };
    for seed in 1..=16 {
        let mut x = vec![Complex64::new(0.0, 0.0); EST];
        signals::tone(
            &mut x,
            (tone - 5000.0) / FS as f64,
            0.3,
            0.1 * seed as f64,
            0,
        );
        let sigma = (0.09 / (2.0 * 10f64.powf(1.0))).sqrt();
        let mut y = Vec::new();
        Awgn::new(sigma, seed).unwrap().process(&x, &mut y);
        let f = estimates(&c, &c32(&y))[0];
        let e = (f.offset_hz.unwrap() + 5000.0) * N / FS as f64;
        assert!(e.abs() <= 0.05, "seed {seed}: {e} bins, {f:?}");
        assert!(f.resolved);
    }
}

/// The RMS of the errors in Hz over seeds 1 ..= 32 about the true offset (which holds the bias
/// of the interpolation that the floor of 0.015 bins of `precision_hz` models) and the median
/// of `precision_hz`.
fn spread(power: u32, m: Psk, snr_db: f64) -> (f64, f64) {
    let mut errs = Vec::new();
    let mut prec = Vec::new();
    for seed in 1..=32 {
        let f = estimates(&cfg(power), &psk(m, EST, f0(seed), snr_db, seed))[0];
        errs.push(f.offset_hz.unwrap() - f0(seed));
        prec.push(f.precision_hz.unwrap());
    }
    let rms = (errs.iter().map(|e| e * e).sum::<f64>() / errs.len() as f64).sqrt();
    prec.sort_by(f64::total_cmp);
    (rms, prec[prec.len() / 2])
}

#[test]
fn the_precision_matches_the_spread() {
    for (power, m) in [(2, Psk::Bpsk), (4, Psk::Qpsk)] {
        for snr in [10.0, 20.0] {
            let (rms, p) = spread(power, m, snr);
            assert!(
                (0.5 * p..=2.0 * p).contains(&rms),
                "{m:?} {snr} dB: rms {rms} Hz, precision {p} Hz"
            );
        }
    }
}

#[test]
fn the_record() {
    let x = psk(Psk::Qpsk, 2 * EST, f0(3), 20.0, 3);
    let mut b = block(&cfg(4));
    let packets = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(10_000),
        &mut std::iter::repeat(4),
    );
    let recs = records(&packets);
    assert_eq!(recs.len(), 2);
    assert_eq!((recs[0].0, recs[1].0), (0, EST as u64));
    let f = *b.last_figures().unwrap();
    let r = &recs[1].1;
    assert_eq!(r["type"], "carrier");
    assert_eq!(r["n"], EST as u64);
    assert_eq!(r["power"], 4);
    assert_eq!(r["bin_hz"], 244);
    assert_eq!(
        r["offset_hz"].as_f64().unwrap(),
        f.offset_hz.unwrap().round()
    );
    assert_eq!(
        r["centroid_hz"].as_f64().unwrap(),
        f.centroid_hz.unwrap().round()
    );
    assert_eq!(r["resolved"], true);
    assert_eq!(r["bad"], 0);
    let text = std::str::from_utf8(packets[1].data()).unwrap();
    assert!(text.starts_with("{\"type\":\"carrier\",\"n\":65536,\"power\":4,\"bin_hz\":244,"));
}

#[test]
fn chunks_and_room_do_not_change_the_records() {
    let x = psk(Psk::Qpsk, 256 * 3 * 4 + 100, 30_000.0, 15.0, 2);
    for power in [1, 4] {
        let c = CarrierEstimateConfig {
            fft_size: 256,
            averages: 3,
            ..cfg(power)
        };
        let mut b = block(&c);
        let want = run_packets(
            &mut b,
            &x,
            &mut std::iter::repeat(x.len()),
            &mut std::iter::repeat(8),
        );
        assert_eq!(want.len(), 4);
        for (i, plan) in twenty_plans(5).into_iter().enumerate() {
            let mut b = block(&c);
            let room = ChunkPlan::new(plan.seed() + 1, 2);
            let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
            assert_eq!(got, want, "plan {i}");
        }
        b.reset();
        let again = run_packets(
            &mut b,
            &x,
            &mut std::iter::repeat(333),
            &mut std::iter::repeat(1),
        );
        assert_eq!(again, want);
    }
}

#[test]
fn the_extremes() {
    let c = CarrierEstimateConfig {
        fft_size: 256,
        averages: 2,
        ..cfg(4)
    };
    let span = 512;
    // silence: no segment is added, every real figure but bin_hz is null
    let f = estimates(&c, &vec![C32::default(); span])[0];
    assert_eq!(f.bad, 0);
    assert_eq!(
        (
            f.offset_hz,
            f.precision_hz,
            f.strength_db,
            f.centroid_hz,
            f.resolved
        ),
        (None, None, None, None, false)
    );
    assert_eq!(f.bin_hz, FS as f64 / 256.0);
    // full scale: a carrier at 1.0 per component
    let x: Vec<C32> = (0..span)
        .map(|i| {
            let p = std::f64::consts::TAU * 0.01 * i as f64;
            C32::new(p.cos() as f32, p.sin() as f32)
        })
        .collect();
    for power in [1, 2, 4, 8] {
        let f = estimates(&CarrierEstimateConfig { power, ..c }, &x)[0];
        // within 0.05 bins of the line of x^p
        let e = f.offset_hz.unwrap() - 10_000.0;
        assert!(
            e.abs() < 0.05 * f.bin_hz / f64::from(power),
            "power {power}: {f:?}"
        );
        assert!(f.resolved);
    }
    // a tiny level is scaled to unit power
    let small: Vec<C32> = x
        .iter()
        .map(|v| C32::new(v.re * 1e-12, v.im * 1e-12))
        .collect();
    let f = estimates(&CarrierEstimateConfig { power: 4, ..c }, &small)[0];
    assert!(
        (f.offset_hz.unwrap() - 10_000.0).abs() < 0.05 * f.bin_hz / 4.0,
        "{f:?}"
    );
    // NaN and infinities: the segment is bad, the next estimate is valid again
    let mut y = psk(Psk::Qpsk, 3 * span, 30_000.0, 30.0, 4);
    y[5] = C32::new(f32::NAN, 0.0);
    y[260] = C32::new(0.0, f32::INFINITY);
    y[700] = C32::new(f32::NEG_INFINITY, 0.0);
    let f = estimates(&c, &y);
    assert_eq!(f[0].bad, 2);
    assert_eq!((f[0].offset_hz, f[0].centroid_hz), (None, None));
    assert_eq!(f[1].bad, 1);
    assert_eq!(f[2].bad, 0);
    assert!(f[2].offset_hz.is_some() && f[2].centroid_hz.is_some());
    let mut b = block(&c);
    let p = run_packets(
        &mut b,
        &y[..span],
        &mut std::iter::repeat(99),
        &mut std::iter::repeat(1),
    );
    let r = &records(&p)[0].1;
    assert!(r["offset_hz"].is_null() && r["strength_db"].is_null() && r["centroid_hz"].is_null());
    assert_eq!(
        (r["resolved"].as_bool(), r["bad"].as_u64()),
        (Some(false), Some(2))
    );
    // an empty capture gives no record, and a partial estimate none either
    let mut b = block(&c);
    assert_eq!(
        run_packets(
            &mut b,
            &[],
            &mut std::iter::repeat(1),
            &mut std::iter::repeat(1)
        ),
        []
    );
    let mut out = [Packet::default(); 1];
    let p = b.process(&y[..span - 1], &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (span - 1, 0));
    // a full output: the record waits and no input is taken
    let mut b = block(&c);
    let mut none: [Packet; 0] = [];
    assert_eq!(b.process(&y, &mut none).unwrap().consumed, span);
    assert_eq!(b.process(&y[span..], &mut none).unwrap().consumed, 0);
    let p = b.process(&y[span..], &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (span, 1));
}

#[test]
fn the_configuration_is_checked() {
    let ok = |c: CarrierEstimateConfig| c.validate(rate()).is_ok();
    let d = CarrierEstimateConfig::default();
    assert!(ok(d));
    for (fft_size, good) in [
        (32, false),
        (64, true),
        (65_536, true),
        (131_072, false),
        (3000, false),
    ] {
        assert_eq!(
            ok(CarrierEstimateConfig { fft_size, ..d }),
            good,
            "{fft_size}"
        );
    }
    for (averages, good) in [(0, false), (1, true), (4096, true), (4097, false)] {
        assert_eq!(
            ok(CarrierEstimateConfig { averages, ..d }),
            good,
            "{averages}"
        );
    }
    for (power, good) in [
        (0, false),
        (1, true),
        (2, true),
        (3, false),
        (4, true),
        (8, true),
        (9, false),
    ] {
        assert_eq!(ok(CarrierEstimateConfig { power, ..d }), good, "{power}");
    }
    // tone_hz only with power 1, within fs / 2
    assert!(matches!(
        CarrierEstimateConfig {
            tone_hz: 1000.0,
            ..d
        }
        .validate(rate()),
        Err(Error::InvalidParameter { .. })
    ));
    let p1 = cfg(1);
    for (hz, good) in [
        (-500_001.0, false),
        (-500_000.0, true),
        (500_000.0, true),
        (500_001.0, false),
    ] {
        assert_eq!(
            ok(CarrierEstimateConfig { tone_hz: hz, ..p1 }),
            good,
            "{hz}"
        );
    }
    for (hz, good) in [
        (-1.0, false),
        (0.0, true),
        (500_000.0, true),
        (500_001.0, false),
    ] {
        assert_eq!(
            ok(CarrierEstimateConfig {
                max_offset_hz: hz,
                ..d
            }),
            good,
            "{hz}"
        );
    }
    for (db, good) in [(0.9, false), (1.0, true), (60.0, true), (60.1, false)] {
        assert_eq!(
            ok(CarrierEstimateConfig {
                min_strength_db: db,
                ..d
            }),
            good,
            "{db}"
        );
    }
    assert!(matches!(
        d.validate(Rate::hz((1u64 << 32) + 1).unwrap()),
        Err(Error::InvalidParameter { .. })
    ));
    assert!(d.validate(Rate::hz(1u64 << 32).unwrap()).is_ok());
    let mut b = block(&d);
    b.set_param("max_offset_hz", ParamValue::F64(1000.0))
        .unwrap();
    assert!(
        b.set_param("max_offset_hz", ParamValue::F64(600_000.0))
            .is_err()
    );
    assert_eq!(b.param("max_offset_hz").unwrap(), ParamValue::F64(1000.0));
    assert_eq!(
        b.set_param("power", ParamValue::I64(2)),
        Err(Error::ReadOnlyParameter)
    );
    assert_eq!(
        b.timing().ratio,
        sdrk_kernels::Ratio::new(1, EST as u64).unwrap()
    );
}
