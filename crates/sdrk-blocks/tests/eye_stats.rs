//! The block `EyeStatsRealBlock` at 1 MHz (the tests of the specification, seeds 1 to 16, one
//! window of 1024 symbols per seed): the real part of BPSK of raised-cosine pulses at 8 samples
//! per symbol with real noise of `sigma` against the level 1, the roll-offs 1 and 0.35, jittered
//! symbol times, a symbol rate off the nominal, four levels, the extremes, the chunk invariance
//! with 20 plans of input and output room, and the checks of the configuration.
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
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]

mod common;

use common::{VecStorage, check_exact_storage, records, run_packets, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    ArenaStorage, Block, Error, EyeFigures, EyeStatsConfig, EyeStatsRealBlock, Packet, ParamValue,
};
use sdrk_kernels::{Rate, Ratio, RatioKind};
use sdrk_testkit::r#gen::{self as signals, Psk, PskTest};
use sdrk_testkit::{ChunkPlan, Pcg32};

const FS: f64 = 1e6;
const W: usize = 1024;

fn rate() -> Rate {
    Rate::hz(1_000_000).unwrap()
}

fn cfg(sps: f64) -> EyeStatsConfig {
    EyeStatsConfig {
        symbol_rate_hz: FS / sps,
        ..EyeStatsConfig::default()
    }
}

fn block(cfg: &EyeStatsConfig) -> EyeStatsRealBlock<VecStorage> {
    EyeStatsRealBlock::new(cfg, rate(), &mut VecStorage).unwrap()
}

/// The figures of the first window of `x`.
fn eye(cfg: &EyeStatsConfig, x: &[f32]) -> EyeFigures {
    let mut b = block(cfg);
    let mut out = vec![Packet::default(); 2];
    let p = b.process(x, &mut out).unwrap();
    assert!(p.produced >= 1);
    *b.last_figures().unwrap()
}

/// Real noise of `sigma` added.
fn add_noise(x: &mut [f64], sigma: f64, seed: u64) {
    if sigma > 0.0 {
        let mut n = vec![0.0; x.len()];
        signals::real_noise(&mut n, &mut Pcg32::new(seed, 13), sigma * sigma);
        for (a, b) in x.iter_mut().zip(&n) {
            *a += b;
        }
    }
}

fn f32s(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

/// The real part of BPSK of `psk_test` (raised cosine, `rolloff`) at the true `sps`, symbol
/// 16 at sample 0 (the pulses of the symbols before in), `n` samples, with noise.
fn bpsk(sps: f64, rolloff: f64, sigma: f64, n: usize, seed: u64) -> Vec<f32> {
    let mut g = PskTest::new(Psk::Bpsk, sps, rolloff);
    g.offset = -16.0 * sps;
    let symbols = (n as f64 / sps) as usize + 40;
    let mut rng = Pcg32::new(seed, 11);
    let bits: Vec<u8> = (0..symbols).map(|_| (rng.next_u32() & 1) as u8).collect();
    let mut c = vec![Complex64::new(0.0, 0.0); n];
    g.generate(&bits, 0, &mut c);
    let mut x: Vec<f64> = c.iter().map(|v| v.re).collect();
    add_noise(&mut x, sigma, seed);
    f32s(&x)
}

/// The raised cosine of roll-off 1.
fn rc1(t: f64) -> f64 {
    if (t.abs() - 0.5).abs() < 1e-9 {
        return 0.5;
    }
    if t == 0.0 {
        return 1.0;
    }
    let p = core::f64::consts::PI * t;
    (p.sin() / p) * p.cos() / (1.0 - 4.0 * t * t)
}

/// Raised-cosine pulses of roll-off 1 at 8 samples per symbol of the levels `a`, symbol
/// `k + 16` at sample `8 k` moved by a Gaussian of `jit` symbols, with noise.
fn pulses(a: &[f64], jit: f64, sigma: f64, n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Pcg32::new(seed, 17);
    let t: Vec<f64> = (0..a.len())
        .map(|k| k as f64 - 16.0 + jit * rng.normal())
        .collect();
    let mut x = vec![0.0f64; n];
    for (i, v) in x.iter_mut().enumerate() {
        let u = i as f64 / 8.0;
        let lo = (u + 16.0 - 20.0).max(0.0) as usize;
        let hi = ((u + 16.0 + 20.0) as usize).min(a.len());
        *v = (lo..hi).map(|k| a[k] * rc1(u - t[k])).sum();
    }
    add_noise(&mut x, sigma, seed);
    f32s(&x)
}

fn levels(m: u32, count: usize, seed: u64) -> Vec<f64> {
    let mut rng = Pcg32::new(seed, 19);
    (0..count)
        .map(|_| (2.0 * f64::from(rng.below(m)) - f64::from(m - 1)) / f64::from(m - 1))
        .collect()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The errors `e` over the seeds: the mean within `bound`, each within `bound` of the truth or
/// within 4 measured standard deviations of the mean.
fn check(what: &str, e: &[f64], bound: f64) {
    let m = mean(e);
    let sd = (e.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / e.len() as f64).sqrt();
    eprintln!("{what}: mean {m:+.4} sd {sd:.4}");
    assert!(m.abs() <= bound, "{what}: mean {m} ({e:?})");
    for v in e {
        assert!(
            v.abs() <= bound || (v - m).abs() <= 4.0 * sd,
            "{what}: {v} ({e:?})"
        );
    }
}

#[test]
fn roll_off_1_gives_the_opening_q_jitter_and_width() {
    for (snr, open_tol, jit_max) in [
        (30.0, 0.003, 0.011),
        (20.0, 0.01, 0.03),
        (14.0, 0.025, 0.058),
    ] {
        let sigma = 10f64.powf(-snr / 20.0);
        let f: Vec<EyeFigures> = (1..=16u64)
            .map(|s| eye(&cfg(8.0), &bpsk(8.0, 1.0, sigma, 8 * W, s)))
            .collect();
        let open: Vec<f64> = f
            .iter()
            .map(|f| f.open.unwrap() - (1.0 - 3.0 * sigma))
            .collect();
        let q: Vec<f64> = f
            .iter()
            .map(|f| f.q_db.unwrap() - 20.0 * (1.0 / sigma).log10())
            .collect();
        check(&format!("open at {snr} dB"), &open, open_tol);
        check(&format!("q at {snr} dB"), &q, 0.35);
        let jit = mean(&f.iter().map(|f| f.jitter_ui.unwrap()).collect::<Vec<_>>());
        eprintln!("{snr} dB: jitter {jit}");
        assert!(jit <= jit_max, "{snr} dB: jitter {jit}");
        for f in &f {
            assert_eq!((f.n, f.levels, f.bad), (W as u64, 2, 0));
            // The levels of the stream less its mean.
            assert!(
                (f.high.unwrap() - f.low.unwrap() - 2.0).abs() < 0.05,
                "{f:?}"
            );
            assert!(f.rate_ppm.unwrap().abs() < 200.0, "{f:?}");
            let p = f.phase_ui.unwrap();
            assert!(p.min(1.0 - p) < 0.03, "{f:?}");
            if snr >= 20.0 {
                assert!(f.width_ui.unwrap() >= 0.85, "{snr} dB: {f:?}");
            }
        }
    }
}

#[test]
fn roll_off_035_carries_the_pattern_in_its_crossings() {
    let sigma = 10f64.powf(-30.0 / 20.0);
    let f: Vec<EyeFigures> = (1..=16u64)
        .map(|s| eye(&cfg(8.0), &bpsk(8.0, 0.35, sigma, 8 * W, s)))
        .collect();
    let open: Vec<f64> = f
        .iter()
        .map(|f| f.open.unwrap() - (1.0 - 3.0 * sigma))
        .collect();
    check("open at 0.35", &open, 0.003);
    let jit = mean(&f.iter().map(|f| f.jitter_ui.unwrap()).collect::<Vec<_>>());
    eprintln!("0.35: jitter {jit}");
    assert!((jit - 0.088).abs() <= 0.004, "jitter {jit}");
}

#[test]
fn jittered_symbol_times_give_their_jitter() {
    for j in [0.02, 0.05] {
        let r: Vec<f64> = (1..=16u64)
            .map(|s| {
                let x = pulses(&levels(2, W + 40, s), j, 0.0, 8 * W, s);
                eye(&cfg(8.0), &x).jitter_ui.unwrap() / j
            })
            .collect();
        let m = mean(&r);
        eprintln!("jitter {j}: ratio {m}");
        assert!((m - 0.72).abs() <= 0.03, "{j}: {m}");
    }
}

#[test]
fn a_symbol_rate_off_the_nominal_gives_its_offset() {
    let sigma = 0.1;
    for ppm in [100.0, -300.0] {
        let r: Vec<f64> = (1..=16u64)
            .map(|s| {
                let x = bpsk(7.3 / (1.0 + ppm * 1e-6), 1.0, sigma, 7475, s);
                eye(&cfg(7.3), &x).rate_ppm.unwrap()
            })
            .collect();
        let m = mean(&r);
        eprintln!("{ppm} ppm: {m}");
        assert!((m - ppm).abs() <= 5.0, "{ppm}: {m}");
    }
}

#[test]
fn four_levels() {
    let sigma = 10f64.powf(-30.0 / 20.0);
    let c = EyeStatsConfig {
        levels: 4,
        ..cfg(8.0)
    };
    let (mut open, mut q) = (Vec::new(), Vec::new());
    for s in 1..=16u64 {
        let x = pulses(&levels(4, W + 40, s), 0.0, sigma, 8 * W, s);
        let f = eye(&c, &x);
        assert_eq!(f.levels, 4);
        open.push(f.open.unwrap() - (1.0 - 9.0 * sigma));
        q.push(f.q_db.unwrap() - 20.0 * (1.0 / (3.0 * sigma)).log10());
        assert!(
            (f.high.unwrap() - f.low.unwrap() - 2.0).abs() < 0.05,
            "{f:?}"
        );
    }
    check("4 levels open", &open, 0.01);
    check("4 levels q", &q, 0.3);
}

#[test]
fn the_extremes() {
    let c = cfg(8.0);
    let mut b = block(&c);
    let mut out = vec![Packet::default(); 2];
    assert_eq!(b.process(&[], &mut out).unwrap().produced, 0);
    // Silence: every real figure null.
    let f = eye(&c, &vec![0.0f32; 8 * W]);
    assert_eq!(f.bad, 0);
    for v in [
        f.open,
        f.q_db,
        f.width_ui,
        f.jitter_ui,
        f.rate_ppm,
        f.phase_ui,
        f.low,
        f.high,
    ] {
        assert_eq!(v, None, "{f:?}");
    }
    // A clean eye: Q of 999.9.
    let x = bpsk(8.0, 1.0, 0.0, 8 * W, 1);
    let f = eye(&c, &x);
    assert!(f.q_db.unwrap() > 60.0, "{f:?}");
    let x: Vec<f32> = (0..8 * W)
        .map(|n| if (n / 8) % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let f = eye(&c, &x);
    assert_eq!(f.q_db, Some(999.9), "{f:?}");
    assert_eq!(f.open, Some(1.0));
    // A NaN or an infinity nulls its window; the next is valid.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = bpsk(8.0, 1.0, 0.03, 16 * W, 2);
        x[100] = bad;
        let mut b = block(&c);
        let p = run_packets(
            &mut b,
            &x,
            &mut std::iter::repeat(3000),
            &mut std::iter::repeat(1),
        );
        let r = records(&p);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].1["bad"], 1);
        for key in [
            "open",
            "q_db",
            "width_ui",
            "jitter_ui",
            "rate_ppm",
            "phase_ui",
            "low",
            "high",
        ] {
            assert!(r[0].1[key].is_null(), "{bad} {key}");
            assert!(!r[1].1[key].is_null(), "{bad} {key}");
        }
        assert_eq!(r[1].0, 8 * W as u64);
    }
    // The smallest and the largest samples per symbol.
    for (sps, w) in [(2.0, 256usize), (64.0, 1024)] {
        let c = EyeStatsConfig {
            window: w,
            ..cfg(sps)
        };
        let x = bpsk(sps, 1.0, 0.03, (w as f64 * sps) as usize, 3);
        let f = eye(&c, &x);
        assert!(f.open.is_some_and(|o| o > 0.8), "sps {sps}: {f:?}");
    }
}

#[test]
fn the_records_do_not_depend_on_the_chunks_with_20_plans() {
    let c = EyeStatsConfig {
        window: 256,
        ..cfg(7.3)
    };
    let mut x = bpsk(7.3, 1.0, 0.05, 4 * 1869, 5);
    x.extend(vec![0.0f32; 1869]);
    let mut b = block(&c);
    assert_eq!(b.window_samples(), 1869);
    let want = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(1 << 20),
        &mut std::iter::repeat(64),
    );
    assert_eq!(want.len(), 5);
    for (k, plan) in twenty_plans(4671).into_iter().enumerate() {
        b.reset();
        let room = ChunkPlan::new(4800 + k as u64, 1 + k / 4);
        let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
        assert!(got == want, "plan {k}");
    }
    // Without output room the first window is taken and its record waits; then no input.
    b.reset();
    let p = b.process(&x, &mut []).unwrap();
    assert_eq!((p.consumed, p.produced), (1869, 0));
    assert_eq!(b.process(&x[1869..], &mut []).unwrap().consumed, 0);
    let mut one = [Packet::default()];
    let q = b.process(&x[1869..], &mut one).unwrap();
    assert_eq!(q.produced, 1);
    assert_eq!(one[0], want[0]);
}

#[test]
fn the_configuration_is_checked() {
    let ok = cfg(8.0);
    assert!(ok.validate(rate()).is_ok());
    let range = |c: EyeStatsConfig| {
        assert!(
            matches!(c.validate(rate()), Err(Error::OutOfRange { .. })),
            "{c:?}"
        );
    };
    range(EyeStatsConfig {
        symbol_rate_hz: 500_001.0,
        ..ok
    });
    range(EyeStatsConfig {
        symbol_rate_hz: 15.25,
        ..ok
    });
    range(EyeStatsConfig { window: 63, ..ok });
    range(EyeStatsConfig {
        window: 65_537,
        ..ok
    });
    range(EyeStatsConfig {
        phase_bins: 7,
        ..ok
    });
    range(EyeStatsConfig {
        phase_bins: 129,
        ..ok
    });
    for l in [3, 5, 6, 7] {
        assert!(matches!(
            EyeStatsConfig { levels: l, ..ok }.validate(rate()),
            Err(Error::InvalidParameter { .. })
        ));
    }
    assert!(
        EyeStatsConfig {
            symbol_rate_hz: 500_000.0,
            ..ok
        }
        .validate(rate())
        .is_ok()
    );
    // round(W sps) at most 2^22.
    assert!(
        EyeStatsConfig {
            window: 65_536,
            symbol_rate_hz: FS / 64.0,
            ..ok
        }
        .validate(rate())
        .is_ok()
    );
    assert!(matches!(
        EyeStatsConfig {
            window: 65_536,
            symbol_rate_hz: FS / 64.01,
            ..ok
        }
        .validate(rate()),
        Err(Error::InvalidParameter { .. })
    ));
    let mut c = ok;
    c.set("levels", ParamValue::I64(4)).unwrap();
    assert_eq!(c.get("levels").unwrap(), ParamValue::I64(4));
    assert_eq!(
        c.set("nope", ParamValue::I64(1)),
        Err(Error::UnknownParameter)
    );
    let mut b = block(&ok);
    assert_eq!(
        b.set_param("window", ParamValue::I64(64)),
        Err(Error::ReadOnlyParameter)
    );
    assert_eq!(b.param("window").unwrap(), ParamValue::I64(1024));
}

#[test]
fn the_timing_and_the_storage() {
    let c = cfg(8.0);
    let b = block(&c);
    let r = Ratio::new(1, 8192).unwrap();
    assert_eq!(b.timing().ratio, r);
    assert_eq!(b.timing().kind, RatioKind::Packets { max_per_input: r });
    let bytes = EyeStatsRealBlock::<VecStorage>::storage_bytes(&c, rate()).unwrap();
    // The window, the instants (values, labels, scratch), the bins.
    assert_eq!(bytes, 4 * 8192 + 9 * 1028 + 16 * 32);
    for c in [
        c,
        EyeStatsConfig {
            levels: 8,
            window: 100,
            phase_bins: 9,
            ..cfg(7.3)
        },
    ] {
        let bytes = EyeStatsRealBlock::<ArenaStorage<'_>>::storage_bytes(&c, rate()).unwrap();
        check_exact_storage(bytes, |arena| {
            EyeStatsRealBlock::new(&c, rate(), arena).map(|_| ())
        });
    }
}

#[test]
fn reset_starts_over() {
    let x = bpsk(8.0, 1.0, 0.1, 3 * 8192, 7);
    let mut b = block(&cfg(8.0));
    let a = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(999),
        &mut std::iter::repeat(1),
    );
    b.reset();
    assert!(b.last_figures().is_none());
    let c = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(999),
        &mut std::iter::repeat(1),
    );
    assert_eq!(a, c);
}

#[test]
fn the_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<EyeStatsRealBlock<VecStorage>>();
    assert_send_sync::<EyeStatsConfig>();
    assert_send_sync::<EyeFigures>();
}
