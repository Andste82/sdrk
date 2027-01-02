//! The block `SymbolRateEstimateBlock` at 1 MHz (the tests of the specification): QPSK of
//! root-raised-cosine and raised-cosine pulses with `power` and `delay_product`, 2-FSK, noise
//! alone, a tone, the search range, the precision against the spread over seeds, the extremes,
//! the chunk invariance with 20 plans of input and output room, and the checks of the
//! configuration.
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

use common::{VecStorage, records, run_packets, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    Block, Error, FskModBlock, FskModConfig, Packet, ParamValue, ResampleBlock, ResampleConfig,
    SymbolRateEstimateBlock, SymbolRateEstimateConfig, SymbolRateEstimateNonlinearity,
    SymbolRateFigures,
};
use sdrk_kernels::{C32, Rate};
use sdrk_testkit::r#gen::{self as signals, Psk, PskTest, Pulse};
use sdrk_testkit::impair::{Awgn, Impairment};
use sdrk_testkit::{ChunkPlan, Pcg32};

const FS: u64 = 1_000_000;
const SPS: f64 = 7.3;
/// The samples of an estimate at the defaults, `A N`.
const EST: usize = 16 * 4096;

fn rate() -> Rate {
    Rate::hz(FS).unwrap()
}

fn rs() -> f64 {
    FS as f64 / SPS
}

fn block(cfg: &SymbolRateEstimateConfig) -> SymbolRateEstimateBlock<VecStorage> {
    SymbolRateEstimateBlock::new(cfg, rate(), &mut VecStorage).unwrap()
}

fn c32(x: &[Complex64]) -> Vec<C32> {
    let mut out = vec![C32::default(); x.len()];
    signals::write_as(x, &mut out);
    out
}

/// `n` samples of QPSK with the pulse, of power 0.1, with noise for the Es/N0 `snr_db` (none
/// for infinity); the signal is full from the first sample.
fn qpsk(n: usize, pulse: Pulse, rolloff: f64, snr_db: f64, seed: u64) -> Vec<C32> {
    let mut g = PskTest::new(Psk::Qpsk, SPS, rolloff);
    g.pulse = pulse;
    g.offset = -(g.span as f64 + 1.0) * SPS;
    let symbols = (n as f64 / SPS) as usize + 2 * g.span + 4;
    let mut rng = Pcg32::new(seed, 11);
    let bits: Vec<u8> = (0..2 * symbols)
        .map(|_| (rng.next_u32() & 1) as u8)
        .collect();
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    g.generate(&bits, 0, &mut x);
    let p = x.iter().map(Complex64::norm_sqr).sum::<f64>() / n as f64;
    let k = (0.1 / p).sqrt();
    for v in &mut x {
        *v *= k;
    }
    add_noise(&mut x, 0.1 * SPS, snr_db, seed);
    c32(&x)
}

/// Adds complex Gaussian noise of `sigma^2 = es / (2 10^(snr_db / 10))` per component.
fn add_noise(x: &mut Vec<Complex64>, es: f64, snr_db: f64, seed: u64) {
    if snr_db.is_finite() {
        let sigma = (es / (2.0 * 10f64.powf(snr_db / 10.0))).sqrt();
        let mut out = Vec::with_capacity(x.len());
        Awgn::new(sigma, seed).unwrap().process(x, &mut out);
        *x = out;
    }
}

/// The figures of every estimate of `x`, run in calls of one estimate each.
fn estimates(cfg: &SymbolRateEstimateConfig, x: &[C32]) -> Vec<SymbolRateFigures> {
    let mut b = block(cfg);
    let span = cfg.averages * cfg.fft_size;
    let mut out = vec![Packet::default(); 17];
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

fn power() -> SymbolRateEstimateConfig {
    SymbolRateEstimateConfig::default()
}

fn delay(lag: usize) -> SymbolRateEstimateConfig {
    SymbolRateEstimateConfig {
        nonlinearity: SymbolRateEstimateNonlinearity::DelayProduct,
        lag,
        ..SymbolRateEstimateConfig::default()
    }
}

/// The error of the rate in bins, `(rate_hz - Rs) N / fs`.
fn err_bins(f: &SymbolRateFigures, rate: f64) -> f64 {
    (f.rate_hz.unwrap_or(f64::NAN) - rate) / f.bin_hz
}

/// Every seed of `seeds`: one estimate; the rate within `tol` bins and `strength_db` at least
/// `strength`.
fn check(
    cfg: &SymbolRateEstimateConfig,
    pulse: Pulse,
    rolloff: f64,
    snr_db: f64,
    tol: f64,
    strength: f64,
) {
    for seed in 1..=16 {
        let f = estimates(cfg, &qpsk(EST, pulse, rolloff, snr_db, seed))[0];
        let e = err_bins(&f, rs());
        assert!(
            e.abs() <= tol,
            "{pulse:?} {rolloff} {snr_db} dB seed {seed}: error {e} bins, {f:?}"
        );
        assert!(
            f.strength_db.unwrap() >= strength,
            "{pulse:?} {rolloff} {snr_db} dB seed {seed}: {f:?}"
        );
        assert!(f.lines >= 1 && f.bad == 0 && f.n == EST as u64);
    }
}

#[test]
fn rrc_035_by_the_power() {
    check(&power(), Pulse::RootRaisedCosine, 0.35, 20.0, 0.05, 17.0);
    check(&power(), Pulse::RootRaisedCosine, 0.35, 10.0, 0.25, 10.0);
    check(&power(), Pulse::RootRaisedCosine, 0.35, 8.0, 0.4, 6.0);
}

#[test]
fn rrc_02_by_the_power_and_the_delay_product() {
    check(&power(), Pulse::RootRaisedCosine, 0.2, 20.0, 0.1, 6.0);
    check(&power(), Pulse::RootRaisedCosine, 0.2, 10.0, 0.35, 6.0);
    check(&delay(4), Pulse::RootRaisedCosine, 0.2, 20.0, 0.05, 6.0);
    check(&delay(4), Pulse::RootRaisedCosine, 0.2, 12.0, 0.2, 6.0);
}

#[test]
fn raised_cosine_after_a_matched_filter() {
    check(&power(), Pulse::RaisedCosine, 0.35, 20.0, 0.15, 6.0);
}

/// 2-FSK of index 0.5 at 8.7 samples per symbol: `fsk_mod` at 29 samples per symbol, resampled
/// by 3 / 10 (the output of `fsk_mod` has an integer number of samples per symbol); a constant
/// envelope.
fn fsk(n: usize, snr_db: f64, seed: u64) -> Vec<C32> {
    let bit_rate = 100_000u64;
    let cfg = FskModConfig {
        levels: 2,
        samples_per_symbol: 29,
        deviation_hz: 0.25 * bit_rate as f64,
        ..FskModConfig::default()
    };
    let mut m = FskModBlock::new(&cfg, Rate::hz(bit_rate).unwrap(), &mut VecStorage).unwrap();
    let symbols = n * 10 / 3 / 29 + 64;
    let mut rng = Pcg32::new(seed, 13);
    let bits: Vec<f32> = (0..symbols).map(|_| (rng.next_u32() & 1) as f32).collect();
    let high = common::run_block(&mut m, &bits, None);
    let rc = ResampleConfig {
        rate_out_hz: 870_000.0,
        ..ResampleConfig::default()
    };
    let mut r =
        ResampleBlock::<C32, _>::new(&rc, Rate::hz(2_900_000).unwrap(), &mut VecStorage).unwrap();
    let low = common::run_block(&mut r, &high, None);
    // Past the start of the filters.
    let mut x: Vec<Complex64> = low[256..256 + n]
        .iter()
        .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
        .collect();
    add_noise(&mut x, 8.7, snr_db, seed);
    c32(&x)
}

#[test]
fn fsk_by_the_delay_product_not_by_the_power() {
    let rate = FS as f64 / 8.7;
    for seed in 1..=16 {
        let x = fsk(EST, 20.0, seed);
        let f = estimates(&delay(4), &x)[0];
        let e = err_bins(&f, rate);
        assert!(e.abs() <= 0.1, "seed {seed}: {e} bins, {f:?}");
        let f = estimates(&power(), &x)[0];
        assert_eq!(f.rate_hz, None, "seed {seed}: {f:?}");
        assert_eq!(f.lines, 0);
    }
}

#[test]
fn noise_alone_and_a_tone_have_no_line() {
    for seed in 1..=30 {
        let mut x = vec![Complex64::new(0.0, 0.0); EST];
        signals::noise(&mut x, &mut Pcg32::new(seed, 7), 0.1);
        let x = c32(&x);
        for cfg in [power(), delay(4)] {
            let f = estimates(&cfg, &x)[0];
            assert_eq!(f.lines, 0, "seed {seed}: {f:?}");
            assert_eq!((f.rate_hz, f.precision_hz), (None, None));
            assert!(f.strength_db.unwrap() < 5.0, "seed {seed}: {f:?}");
        }
    }
    for seed in 1..=16 {
        let mut x = vec![Complex64::new(0.0, 0.0); EST];
        signals::tone(&mut x, 0.0371, 0.3, 0.2, 0);
        add_noise(&mut x, 0.09, 20.0, seed);
        let f = estimates(&power(), &c32(&x))[0];
        assert_eq!(f.lines, 0, "seed {seed}: {f:?}");
    }
}

#[test]
fn the_search_range_leaves_out_the_rate() {
    let cfg = SymbolRateEstimateConfig {
        min_rate_hz: 150_000.0,
        ..power()
    };
    for seed in 1..=16 {
        let x = qpsk(EST, Pulse::RootRaisedCosine, 0.35, 20.0, seed);
        let f = estimates(&cfg, &x)[0];
        let mut b = block(&cfg);
        let mut out = vec![Packet::default(); 17];
        b.process(&x, &mut out).unwrap();
        for k in 0..f.lines as usize {
            let l = b.line_figures(k).unwrap();
            assert!(l.freq_hz >= 150_000.0 - f.bin_hz, "seed {seed}: {l:?}");
            assert!(
                (l.freq_hz - rs()).abs() > 4.0 * f.bin_hz,
                "seed {seed}: {l:?}"
            );
        }
        assert!(f.rate_hz.is_none_or(|r| (r - rs()).abs() > 4.0 * f.bin_hz));
        // Without the limit the rate line is the first.
        let f = estimates(&power(), &x)[0];
        assert!(err_bins(&f, rs()).abs() < 0.05, "seed {seed}");
    }
}

/// The spread of the errors in Hz over seeds 1 ..= 32, about the true rate (their RMS, which
/// holds the bias of the interpolation that the floor of 0.015 bins of `precision_hz` models),
/// and the median of `precision_hz`.
fn spread(cfg: &SymbolRateEstimateConfig, rolloff: f64, snr_db: f64) -> (f64, f64) {
    let mut errs = Vec::new();
    let mut prec = Vec::new();
    for seed in 1..=32 {
        let f = estimates(
            cfg,
            &qpsk(EST, Pulse::RootRaisedCosine, rolloff, snr_db, seed),
        )[0];
        errs.push(f.rate_hz.unwrap() - rs());
        prec.push(f.precision_hz.unwrap());
    }
    let rms = (errs.iter().map(|e| e * e).sum::<f64>() / errs.len() as f64).sqrt();
    prec.sort_by(f64::total_cmp);
    (rms, prec[prec.len() / 2])
}

#[test]
fn the_precision_matches_the_spread() {
    for snr in [10.0, 20.0] {
        let (sd, p) = spread(&power(), 0.35, snr);
        assert!(
            (0.5 * p..=2.0 * p).contains(&sd),
            "power {snr} dB: sd {sd} Hz, precision {p} Hz"
        );
    }
    for snr in [12.0, 20.0] {
        let (sd, p) = spread(&delay(4), 0.2, snr);
        assert!(
            sd <= 2.0 * p,
            "delay {snr} dB: sd {sd} Hz, precision {p} Hz"
        );
    }
}

#[test]
fn the_records_and_the_lines() {
    let x = qpsk(2 * EST, Pulse::RootRaisedCosine, 0.35, 20.0, 5);
    let mut b = block(&power());
    let packets = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(10_000),
        &mut std::iter::repeat(64),
    );
    let recs = records(&packets);
    let f = *b.last_figures().unwrap();
    assert!(f.lines >= 1);
    // Two estimates, each the summary and its lines; the index of the first sample.
    let first = 1 + recs[0].1["lines"].as_u64().unwrap() as usize;
    assert_eq!(recs.len(), first + 1 + f.lines as usize);
    assert_eq!(recs[0].0, 0);
    assert_eq!(recs[first].0, EST as u64);
    let (_, r) = &recs[first];
    assert_eq!(r["type"], "rate");
    assert_eq!(r["n"], EST as u64);
    assert_eq!(r["bin_hz"], 244);
    assert_eq!(r["rate_hz"].as_f64().unwrap(), f.rate_hz.unwrap().round());
    assert_eq!(r["bad"], 0);
    for k in 0..f.lines as usize {
        let (i, l) = &recs[first + 1 + k];
        let want = b.line_figures(k).unwrap();
        assert_eq!(*i, EST as u64);
        assert_eq!(l["type"], "line");
        assert_eq!(l["k"], k as u64);
        assert_eq!(l["freq_hz"].as_f64().unwrap(), want.freq_hz.round());
        assert!(want.strength_db >= 6.0);
    }
    assert_eq!(b.line_figures(0).unwrap().freq_hz, f.rate_hz.unwrap());
    assert!(b.line_figures(f.lines as usize).is_none());
    // The text of a record.
    let text = std::str::from_utf8(packets[first].data()).unwrap();
    assert!(text.starts_with("{\"type\":\"rate\",\"n\":65536,\"bin_hz\":244,\"rate_hz\":"));
}

#[test]
fn chunks_and_room_do_not_change_the_records() {
    let cfg = SymbolRateEstimateConfig {
        fft_size: 256,
        averages: 3,
        ..power()
    };
    let x = qpsk(256 * 3 * 4 + 100, Pulse::RootRaisedCosine, 0.35, 15.0, 2);
    for cfg in [
        cfg,
        SymbolRateEstimateConfig {
            nonlinearity: SymbolRateEstimateNonlinearity::DelayProduct,
            lag: 3,
            ..cfg
        },
    ] {
        let mut b = block(&cfg);
        let want = run_packets(
            &mut b,
            &x,
            &mut std::iter::repeat(x.len()),
            &mut std::iter::repeat(64),
        );
        assert!(want.len() >= 4);
        for (i, plan) in twenty_plans(4).into_iter().enumerate() {
            let mut b = block(&cfg);
            let room = ChunkPlan::new(plan.seed() + 1, 3);
            let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
            assert_eq!(got, want, "plan {i}");
        }
        // reset starts again
        b.reset();
        let again = run_packets(
            &mut b,
            &x,
            &mut std::iter::repeat(777),
            &mut std::iter::repeat(1),
        );
        assert_eq!(again, want);
    }
}

#[test]
fn the_extremes() {
    let cfg = SymbolRateEstimateConfig {
        fft_size: 256,
        averages: 2,
        ..power()
    };
    let span = 512;
    for c in [
        cfg,
        SymbolRateEstimateConfig {
            nonlinearity: SymbolRateEstimateNonlinearity::DelayProduct,
            ..cfg
        },
    ] {
        // silence: no line, null figures but bin_hz
        let f = estimates(&c, &vec![C32::default(); span]);
        assert_eq!(f[0].lines, 0);
        assert_eq!((f[0].rate_hz, f[0].precision_hz), (None, None));
        assert_eq!(f[0].bin_hz, FS as f64 / 256.0);
        // a constant envelope of full scale: |x|^2 less its mean is 0, no floor, no strength;
        // the delay product of the period of three samples has its lines
        let x: Vec<C32> = (0..span)
            .map(|i| {
                if i % 3 == 0 {
                    C32::new(1.0, -1.0)
                } else {
                    C32::new(-1.0, 1.0)
                }
            })
            .collect();
        let f = estimates(&c, &x);
        assert_eq!(f[0].bad, 0);
        if c.nonlinearity == SymbolRateEstimateNonlinearity::Power {
            assert_eq!((f[0].lines, f[0].strength_db), (0, None));
        }
        // QPSK with its largest component at full scale
        let mut x = qpsk(span, Pulse::RootRaisedCosine, 0.35, 30.0, 3);
        let peak = x
            .iter()
            .map(|v| v.re.abs().max(v.im.abs()))
            .fold(0.0, f32::max);
        for v in &mut x {
            *v = C32::new(v.re / peak, v.im / peak);
        }
        let f = estimates(&c, &x);
        assert_eq!(f[0].bad, 0);
        assert!(f[0].strength_db.is_some() && f[0].strength_db.unwrap().is_finite());
        // NaN and infinities: the segment is bad; the next estimate is valid again
        let mut x = qpsk(3 * span, Pulse::RootRaisedCosine, 0.35, 20.0, 9);
        x[10] = C32::new(f32::NAN, 0.0);
        x[300] = C32::new(f32::INFINITY, 0.0);
        x[600] = C32::new(0.0, f32::NEG_INFINITY);
        let f = estimates(&c, &x);
        assert_eq!(f[0].bad, 2);
        assert_eq!(
            (f[0].rate_hz, f[0].strength_db, f[0].precision_hz),
            (None, None, None)
        );
        assert_eq!(f[0].bin_hz, FS as f64 / 256.0);
        assert_eq!(f[1].bad, 1);
        assert_eq!(f[2].bad, 0);
        assert!(f[2].strength_db.is_some());
        let mut b = block(&c);
        let p = run_packets(
            &mut b,
            &x[..span],
            &mut std::iter::repeat(64),
            &mut std::iter::repeat(4),
        );
        let r = &records(&p)[0].1;
        assert!(
            r["rate_hz"].is_null() && r["strength_db"].is_null() && r["precision_hz"].is_null()
        );
        assert_eq!(r["bad"], 2);
        // an empty capture gives no record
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
        let p = b.process(&x[..span - 1], &mut out).unwrap();
        assert_eq!((p.consumed, p.produced), (span - 1, 0));
    }
}

#[test]
fn a_full_packet_output_waits() {
    let x = qpsk(EST, Pulse::RootRaisedCosine, 0.35, 20.0, 5);
    let cfg = SymbolRateEstimateConfig {
        max_lines: 16,
        min_strength_db: 1.0,
        ..power()
    };
    let mut b = block(&cfg);
    let mut none: [Packet; 0] = [];
    // No room: the estimate ends, its records wait and no input is taken.
    let p = b.process(&x, &mut none).unwrap();
    assert_eq!((p.consumed, p.produced), (EST, 0));
    let lines = b.last_figures().unwrap().lines as usize;
    assert!(lines >= 2);
    let p = b.process(&x[..10], &mut none).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
    // One record per call; the call that writes the last one takes the input again.
    let mut one = [Packet::default(); 1];
    for _ in 0..lines {
        let p = b.process(&x[..10], &mut one).unwrap();
        assert_eq!((p.consumed, p.produced), (0, 1));
    }
    let p = b.process(&x[..10], &mut one).unwrap();
    assert_eq!((p.consumed, p.produced), (10, 1));
}

#[test]
fn the_configuration_is_checked() {
    let ok = |c: SymbolRateEstimateConfig| c.validate(rate()).is_ok();
    let d = power();
    assert!(ok(d));
    for (fft_size, good) in [
        (32, false),
        (64, true),
        (65_536, true),
        (131_072, false),
        (1000, false),
    ] {
        assert_eq!(
            ok(SymbolRateEstimateConfig { fft_size, ..d }),
            good,
            "{fft_size}"
        );
    }
    for (averages, good) in [(0, false), (1, true), (4096, true), (4097, false)] {
        assert_eq!(
            ok(SymbolRateEstimateConfig { averages, ..d }),
            good,
            "{averages}"
        );
    }
    let dp = delay(1);
    for (lag, good) in [(0, false), (1, true), (4095, true), (4096, false)] {
        assert_eq!(ok(SymbolRateEstimateConfig { lag, ..dp }), good, "{lag}");
    }
    // lag below N
    assert!(!ok(SymbolRateEstimateConfig {
        fft_size: 64,
        lag: 64,
        ..dp
    }));
    assert!(ok(SymbolRateEstimateConfig {
        fft_size: 64,
        lag: 63,
        ..dp
    }));
    for (hz, good) in [
        (-1.0, false),
        (0.0, true),
        (400_000.0, true),
        (500_000.0, false),
        (500_001.0, false),
    ] {
        assert_eq!(
            ok(SymbolRateEstimateConfig {
                min_rate_hz: hz,
                ..d
            }),
            good,
            "min {hz}"
        );
    }
    for (hz, good) in [
        (-1.0, false),
        (0.0, true),
        (500_000.0, true),
        (500_001.0, false),
    ] {
        assert_eq!(
            ok(SymbolRateEstimateConfig {
                max_rate_hz: hz,
                ..d
            }),
            good,
            "max {hz}"
        );
    }
    // a search range under 8 bins (bin 244 Hz)
    assert!(!ok(SymbolRateEstimateConfig {
        min_rate_hz: 100_000.0,
        max_rate_hz: 101_500.0,
        ..d
    }));
    assert!(ok(SymbolRateEstimateConfig {
        min_rate_hz: 100_000.0,
        max_rate_hz: 102_500.0,
        ..d
    }));
    for (db, good) in [(0.9, false), (1.0, true), (60.0, true), (60.1, false)] {
        assert_eq!(
            ok(SymbolRateEstimateConfig {
                min_strength_db: db,
                ..d
            }),
            good,
            "{db}"
        );
    }
    for (n, good) in [(0, false), (1, true), (16, true), (17, false)] {
        assert_eq!(
            ok(SymbolRateEstimateConfig { max_lines: n, ..d }),
            good,
            "{n}"
        );
    }
    // the rate: above 2^32 Hz
    assert!(matches!(
        d.validate(Rate::hz((1u64 << 32) + 1).unwrap()),
        Err(Error::InvalidParameter { .. })
    ));
    assert!(d.validate(Rate::hz(1u64 << 32).unwrap()).is_ok());
    // a run-time change is checked against the rate; the search range stays 8 bins
    let mut b = block(&d);
    assert!(b.set_param("max_rate_hz", ParamValue::F64(2000.0)).is_err());
    assert_eq!(b.param("max_rate_hz").unwrap(), ParamValue::F64(0.0));
    b.set_param("max_rate_hz", ParamValue::F64(300_000.0))
        .unwrap();
    assert_eq!(b.param("max_rate_hz").unwrap(), ParamValue::F64(300_000.0));
    assert_eq!(
        b.set_param("fft_size", ParamValue::I64(1024)),
        Err(Error::ReadOnlyParameter)
    );
    // the bound: the summary and 16 lines per estimate
    let t = b.timing();
    assert_eq!(t.ratio, sdrk_kernels::Ratio::new(17, EST as u64).unwrap());
}
