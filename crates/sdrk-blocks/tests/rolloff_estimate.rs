//! The block `RolloffEstimateBlock` at 1 MHz (the tests of the specification): QPSK of
//! root-raised-cosine and raised-cosine pulses at 7.3 samples per symbol, the roll-off against
//! its bounds, the precision against the spread over seeds, the SNR, the centre, noise alone, a
//! wrong rate, the extremes, the chunk invariance with 20 plans of input and output room, a gap
//! and the checks of the configuration.
//!
//! The signals are not filtered to their band: the fit reads the flat noise beside the signal
//! up to `1.1 Rs` from the centre.
#![allow(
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

use common::{VecStorage, records, run_packets, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    Block, Error, Packet, ParamValue, RolloffEstimateBlock, RolloffEstimateConfig,
    RolloffEstimatePulse, RolloffFigures,
};
use sdrk_kernels::{C32, Rate};
use sdrk_testkit::impair::{Awgn, FrequencyOffset, Impairment};
use sdrk_testkit::r#gen::{self as signals, Psk, PskTest, Pulse};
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

fn cfg(pulse: RolloffEstimatePulse) -> RolloffEstimateConfig {
    RolloffEstimateConfig {
        symbol_rate_hz: rs(),
        pulse,
        ..RolloffEstimateConfig::default()
    }
}

fn block(cfg: &RolloffEstimateConfig) -> RolloffEstimateBlock<VecStorage> {
    RolloffEstimateBlock::new(cfg, rate(), &mut VecStorage).unwrap()
}

fn c32(x: &[Complex64]) -> Vec<C32> {
    let mut out = vec![C32::default(); x.len()];
    signals::write_as(x, &mut out);
    out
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

/// `n` samples of QPSK with the pulse, of power 0.1 (the Es of the RRC signal `0.1 sps`), with
/// noise for the Es/N0 `snr_db`; the signal is full from the first sample.
fn qpsk_c64(n: usize, pulse: Pulse, rolloff: f64, snr_db: f64, seed: u64) -> Vec<Complex64> {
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
    x
}

fn qpsk(n: usize, pulse: Pulse, rolloff: f64, snr_db: f64, seed: u64) -> Vec<C32> {
    c32(&qpsk_c64(n, pulse, rolloff, snr_db, seed))
}

/// The figures of every estimate of `x`, run in calls of one estimate each.
fn estimates(cfg: &RolloffEstimateConfig, x: &[C32]) -> Vec<RolloffFigures> {
    let mut b = block(cfg);
    let span = cfg.averages * cfg.fft_size;
    let mut out = vec![Packet::default(); 2];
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

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn std(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt()
}

fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// The roll-off errors and the precisions of seeds 1 ..= 16: the mean error within `bound`,
/// each within max(bound, 4 sigma), the RMS at most `max_rms`, the RMS between 0.4 and 1.6
/// times the median precision.
fn check(pulse: Pulse, rolloff: f64, snr_db: f64, averages: usize, bound: f64, max_rms: f64) {
    let shape = if pulse == Pulse::RaisedCosine {
        RolloffEstimatePulse::Rc
    } else {
        RolloffEstimatePulse::Rrc
    };
    let c = RolloffEstimateConfig {
        averages,
        ..cfg(shape)
    };
    let (mut err, mut prec) = (Vec::new(), Vec::new());
    for seed in 1..=16 {
        let x = qpsk(averages * 4096, pulse, rolloff, snr_db, seed);
        let f = estimates(&c, &x)[0];
        let r = f
            .rolloff
            .unwrap_or_else(|| panic!("{pulse:?} {rolloff} {snr_db} dB seed {seed}: {f:?}"));
        err.push(r - rolloff);
        prec.push(f.precision.unwrap_or(f64::NAN));
        assert_eq!((f.bad, f.n), (0, (averages * 4096) as u64));
    }
    let what = format!("{pulse:?} {rolloff} {snr_db} dB A {averages}: errors {err:?}");
    let (m, s) = (mean(&err), std(&err));
    assert!(m.abs() <= bound, "mean {m}, {what}");
    for e in &err {
        assert!(e.abs() <= bound.max(4.0 * s), "{e}, {what}");
    }
    assert!(rms(&err) <= max_rms, "rms {}, {what}", rms(&err));
    let p = median(&prec);
    let ratio = rms(&err) / p;
    assert!(
        (0.4..=1.6).contains(&ratio),
        "rms {} over the median precision {p}: {ratio}, {what}, precisions {prec:?}",
        rms(&err)
    );
}

#[test]
fn rrc_at_20_and_30_db() {
    for rolloff in [0.2, 0.35, 0.5] {
        for snr in [20.0, 30.0] {
            check(Pulse::RootRaisedCosine, rolloff, snr, 16, 0.005, 0.006);
        }
    }
}

#[test]
fn rrc_at_10_db() {
    for rolloff in [0.2, 0.35, 0.5] {
        check(Pulse::RootRaisedCosine, rolloff, 10.0, 16, 0.006, 0.015);
    }
}

#[test]
fn rc_at_20_and_30_db() {
    for rolloff in [0.2, 0.35, 0.5] {
        for snr in [20.0, 30.0] {
            check(Pulse::RaisedCosine, rolloff, snr, 16, 0.008, 0.012);
        }
    }
}

#[test]
fn rc_at_10_db() {
    for rolloff in [0.2, 0.35, 0.5] {
        check(Pulse::RaisedCosine, rolloff, 10.0, 16, 0.02, 0.04);
    }
}

#[test]
fn more_averages_a_smaller_spread() {
    check(Pulse::RootRaisedCosine, 0.35, 20.0, 64, 0.003, 0.003);
}

#[test]
fn the_snr_of_rrc() {
    for snr in [5.0, 10.0, 15.0, 20.0, 25.0, 30.0] {
        let mut e = Vec::new();
        for seed in 1..=16 {
            let x = qpsk(EST, Pulse::RootRaisedCosine, 0.35, snr, seed);
            let f = estimates(&cfg(RolloffEstimatePulse::Rrc), &x)[0];
            e.push(f.snr_db.unwrap() - snr);
        }
        let (m, s) = (mean(&e), std(&e));
        assert!(m.abs() <= 0.15, "{snr} dB: mean {m}, {e:?}");
        for v in &e {
            assert!(v.abs() <= 0.15f64.max(4.0 * s), "{snr} dB: {v}, {e:?}");
        }
    }
}

#[test]
fn the_centre_follows_an_offset() {
    let mut e = Vec::new();
    for seed in 1..=16 {
        let x = qpsk_c64(EST, Pulse::RootRaisedCosine, 0.35, 20.0, seed);
        let mut y = Vec::new();
        FrequencyOffset::new(12_300.0, FS as f64)
            .unwrap()
            .process(&x, &mut y);
        let f = estimates(&cfg(RolloffEstimatePulse::Rrc), &c32(&y))[0];
        e.push(f.center_hz.unwrap() - 12_300.0);
        assert!(f.rolloff.is_some(), "seed {seed}: {f:?}");
    }
    let (m, s) = (mean(&e), std(&e));
    assert!(m.abs() <= 300.0, "mean {m}, {e:?}");
    for v in &e {
        assert!(v.abs() <= 300f64.max(4.0 * s), "{v}, {e:?}");
    }
}

#[test]
fn noise_alone_has_no_rolloff() {
    for seed in 1..=16 {
        let mut x = vec![Complex64::new(0.0, 0.0); EST];
        signals::noise(&mut x, &mut Pcg32::new(seed, 7), 0.1);
        let f = estimates(&cfg(RolloffEstimatePulse::Rrc), &c32(&x))[0];
        assert_eq!(f.rolloff, None, "seed {seed}: {f:?}");
        assert_eq!(f.precision, None, "seed {seed}: {f:?}");
        assert!(f.snr_db.is_none_or(|s| s < 3.0), "seed {seed}: {f:?}");
    }
}

#[test]
fn a_wrong_rate_ends_with_a_larger_precision() {
    let right = cfg(RolloffEstimatePulse::Rrc);
    let wrong = RolloffEstimateConfig {
        symbol_rate_hz: 1.1 * rs(),
        ..right
    };
    let (mut pr, mut pw) = (Vec::new(), Vec::new());
    for seed in 1..=16 {
        let x = qpsk(EST, Pulse::RootRaisedCosine, 0.35, 20.0, seed);
        let r = estimates(&right, &x)[0];
        let w = estimates(&wrong, &x)[0];
        assert!(w.rolloff.is_none_or(|v| (0.0..=1.0).contains(&v)), "{w:?}");
        pr.push(r.precision.unwrap());
        pw.push(w.precision.unwrap_or(f64::INFINITY));
    }
    assert!(median(&pw) > median(&pr), "{pw:?} against {pr:?}");
}

#[test]
fn the_record_follows_the_figures() {
    let x = qpsk(EST, Pulse::RootRaisedCosine, 0.35, 20.0, 3);
    let mut b = block(&cfg(RolloffEstimatePulse::Rrc));
    let mut out = vec![Packet::default(); 2];
    let p = b.process(&x, &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (EST, 1));
    let f = *b.last_figures().unwrap();
    let text = format!(
        "{{\"type\":\"rolloff\",\"n\":65536,\"rate_hz\":{:.0},\"rolloff\":{:.3},\"precision\":{:.4},\"center_hz\":{:.0},\"snr_db\":{:.1},\"bad\":0}}",
        rs(),
        f.rolloff.unwrap(),
        f.precision.unwrap(),
        f.center_hz.unwrap(),
        f.snr_db.unwrap()
    )
    .replace(":-0,", ":0,");
    assert_eq!(core::str::from_utf8(out[0].data()).unwrap(), text);
    assert_eq!(out[0].index, 0);
}

#[test]
fn extremes() {
    let c = RolloffEstimateConfig {
        averages: 2,
        ..cfg(RolloffEstimatePulse::Rrc)
    };
    let span = 2 * 4096;
    let mut out = vec![Packet::default(); 4];
    // Silence: every real figure null, no panic.
    let f = estimates(&c, &vec![C32::default(); span])[0];
    assert_eq!(
        (f.rolloff, f.precision, f.center_hz, f.snr_db),
        (None, None, None, None)
    );
    // Full scale: a valid roll-off.
    let mut x = qpsk(span, Pulse::RootRaisedCosine, 0.35, 30.0, 1);
    let peak = x.iter().map(|v| v.re.abs().max(v.im.abs())).fold(0.0, f32::max);
    for v in &mut x {
        *v = C32::new(v.re / peak, v.im / peak);
    }
    let f = estimates(&c, &x)[0];
    assert!(f.rolloff.is_some(), "{f:?}");
    // NaN and infinity: the segments bad, the estimate of the rest; all bad: null.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut y = x.clone();
        y[100] = C32::new(bad, 0.0);
        let f = estimates(&c, &y)[0];
        assert_eq!(f.bad, 1, "{f:?}");
        assert!(f.rolloff.is_some(), "{f:?}");
        let mut z = x.clone();
        z[100] = C32::new(0.0, bad);
        z[4096 + 7] = C32::new(bad, bad);
        let mut b = block(&c);
        b.process(&z, &mut out).unwrap();
        let f = *b.last_figures().unwrap();
        assert_eq!(f.bad, 2);
        assert_eq!(
            (f.rolloff, f.precision, f.center_hz, f.snr_db),
            (None, None, None, None)
        );
        // The next estimate is valid again.
        b.process(&x, &mut out).unwrap();
        let f = *b.last_figures().unwrap();
        assert!(f.rolloff.is_some() && f.bad == 0, "{f:?}");
        let r = records(&out[..1]);
        assert_eq!(r[0].0, span as u64);
    }
    // An empty capture: no record.
    let mut b = block(&c);
    assert_eq!(b.process(&[], &mut out).unwrap().produced, 0);
    assert!(b.last_figures().is_none());
}

#[test]
fn a_full_output_keeps_the_record() {
    let c = RolloffEstimateConfig {
        averages: 1,
        ..cfg(RolloffEstimatePulse::Rrc)
    };
    let x = qpsk(3 * 4096, Pulse::RootRaisedCosine, 0.35, 20.0, 2);
    let mut b = block(&c);
    let p = b.process(&x, &mut []).unwrap();
    // The first estimate ends and waits: no input after it.
    assert_eq!((p.consumed, p.produced), (4096, 0));
    let mut out = vec![Packet::default(); 4];
    let p = b.process(&x[4096..], &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (2 * 4096, 3));
    let r = records(&out[..3]);
    assert_eq!(
        r.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        [0, 4096, 8192]
    );
}

#[test]
fn records_do_not_depend_on_the_chunks() {
    let c = RolloffEstimateConfig {
        fft_size: 1024,
        averages: 3,
        ..cfg(RolloffEstimatePulse::Rc)
    };
    let x = qpsk(7 * 3072 + 500, Pulse::RaisedCosine, 0.35, 20.0, 5);
    let mut b = block(&c);
    let want = run_packets(
        &mut b,
        &x,
        &mut core::iter::repeat(x.len()),
        &mut core::iter::repeat(64),
    );
    assert_eq!(want.len(), 7);
    for plan in twenty_plans(9) {
        let mut b = block(&c);
        let room = ChunkPlan::new(plan.seed() + 1, 3);
        let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
        assert_eq!(got, want, "{plan:?}");
    }
}

#[test]
fn a_reset_at_a_gap_starts_the_grid_again() {
    let c = RolloffEstimateConfig {
        fft_size: 1024,
        averages: 2,
        ..cfg(RolloffEstimatePulse::Rrc)
    };
    let x = qpsk(6 * 2048, Pulse::RootRaisedCosine, 0.35, 20.0, 4);
    let mut b = block(&c);
    let mut out = vec![Packet::default(); 8];
    // Part of an estimate, then the gap: it gives no record.
    assert_eq!(b.process(&x[..3000], &mut out).unwrap().produced, 1);
    b.reset();
    let p = b.process(&x[3000..], &mut out).unwrap();
    let mut fresh = block(&c);
    let mut want = vec![Packet::default(); 8];
    let q = fresh.process(&x[3000..], &mut want).unwrap();
    assert_eq!(p, q);
    assert_eq!(out[..p.produced], want[..q.produced]);
}

#[test]
fn the_configuration_is_checked() {
    let fs = rate();
    let ok = cfg(RolloffEstimatePulse::Rrc);
    assert!(ok.validate(fs).is_ok());
    let bad = |c: RolloffEstimateConfig| c.validate(fs).is_err();
    assert!(bad(RolloffEstimateConfig { fft_size: 128, ..ok }));
    assert!(bad(RolloffEstimateConfig { fft_size: 3000, ..ok }));
    assert!(bad(RolloffEstimateConfig {
        fft_size: 131_072,
        ..ok
    }));
    assert!(!bad(RolloffEstimateConfig {
        fft_size: 65_536,
        symbol_rate_hz: 1000.0,
        ..ok
    }));
    assert!(bad(RolloffEstimateConfig { averages: 0, ..ok }));
    assert!(bad(RolloffEstimateConfig {
        averages: 4097,
        ..ok
    }));
    assert!(!bad(RolloffEstimateConfig {
        averages: 4096,
        ..ok
    }));
    // The rate from 32 fs / N to fs / 2.5.
    let at = |r: f64| RolloffEstimateConfig {
        symbol_rate_hz: r,
        ..ok
    };
    assert!(!bad(at(32.0 * 1e6 / 4096.0)) && bad(at(32.0 * 1e6 / 4096.0 - 1.0)));
    assert!(!bad(at(400_000.0)) && bad(at(400_001.0)));
    assert!(bad(at(f64::NAN)));
    let mut c = RolloffEstimateConfig::default();
    assert!(c.validate(fs).is_err(), "the rate is required");
    c.set("symbol_rate_hz", ParamValue::F64(100_000.0)).unwrap();
    c.set("pulse", ParamValue::Choice(1)).unwrap();
    assert_eq!(c.pulse, RolloffEstimatePulse::Rc);
    assert_eq!(c.get("pulse").unwrap(), ParamValue::Choice(1));
    assert!(matches!(
        c.set("nope", ParamValue::I64(1)),
        Err(Error::UnknownParameter)
    ));
    // Above 2^32 Hz.
    assert!(ok.validate(Rate::hz(1 << 33).unwrap()).is_err());
    // At run time: refused outside the range, taken inside.
    let mut b = block(&ok);
    assert!(
        b.set_param("symbol_rate_hz", ParamValue::F64(500_000.0))
            .is_err()
    );
    assert_eq!(b.config().symbol_rate_hz, rs());
    b.set_param("symbol_rate_hz", ParamValue::F64(120_000.0))
        .unwrap();
    assert_eq!(
        b.param("symbol_rate_hz").unwrap(),
        ParamValue::F64(120_000.0)
    );
    assert!(b.set_param("fft_size", ParamValue::I64(1024)).is_err());
}

#[test]
fn storage_is_exact() {
    let c = cfg(RolloffEstimatePulse::Rrc);
    let bytes = RolloffEstimateBlock::<sdrk_blocks::ArenaStorage<'_>>::storage_bytes(&c, rate())
        .unwrap();
    assert!((24 * 4096..24 * 4096 + 64).contains(&bytes), "{bytes}");
    common::check_exact_storage(bytes, |s| {
        RolloffEstimateBlock::new(&c, rate(), s).map(|_| ())
    });
}
