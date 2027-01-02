//! The block `InstFreqFitBlock` at 1 MHz (the tests of the specification, seeds 1 to 16, one
//! window of 65 536 samples per seed): a tone, a linear chirp, chirp trains of SF 7 to 12 and a
//! train of down-chirps, a sinusoidal FM, 2-FSK and 4-FSK, noise alone, the extremes, the chunk
//! invariance with 20 plans of input and output room, and the checks of the configuration.
#![allow(
    clippy::print_stderr,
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

use common::{VecStorage, check_exact_storage, records, run_packets, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    Block, Error, FreqModel, InstFreqFitBlock, InstFreqFitConfig, InstFreqFitFigures,
    InstFreqModelFigures, Packet, ParamValue,
};
use sdrk_kernels::{C32, Rate, Ratio, RatioKind};
use sdrk_testkit::r#gen as signals;
use sdrk_testkit::impair::{Awgn, Impairment};
use sdrk_testkit::{ChunkPlan, Pcg32};

const FS: f64 = 1e6;
const N: usize = 65_536;

fn rate() -> Rate {
    Rate::hz(1_000_000).unwrap()
}

fn block(cfg: &InstFreqFitConfig) -> InstFreqFitBlock<VecStorage> {
    InstFreqFitBlock::new(cfg, rate(), &mut VecStorage).unwrap()
}

/// `x` (of unit power) with the noise of the SNR per sample `snr_db`: `sigma^2 = 1 / (2
/// 10^(snr_db / 10))` per component.
fn noisy(x: &[Complex64], snr_db: f64, seed: u64) -> Vec<C32> {
    let sigma = (1.0 / (2.0 * 10f64.powf(snr_db / 10.0))).sqrt();
    let mut y = Vec::new();
    Awgn::new(sigma, seed).unwrap().process(x, &mut y);
    let mut out = vec![C32::default(); y.len()];
    signals::write_as(&y, &mut out);
    out
}

/// The figures of the one window of `x` (65 536 samples at the defaults).
fn fit(cfg: &InstFreqFitConfig, x: &[C32]) -> (InstFreqFitFigures, InstFreqModelFigures) {
    let mut b = block(cfg);
    let mut out = vec![Packet::default(); 4];
    let p = b.process(x, &mut out).unwrap();
    assert_eq!(p.produced, 2);
    (*b.last_figures().unwrap(), *b.last_model().unwrap())
}

/// The bounds of the specification on the errors `e` (about the truth) over the seeds: the mean
/// within `mean`, the precision (the RMS) at most `rms`, each window within `mean` of the truth
/// or within four measured standard deviations of the mean.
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

fn polar(r: f64, p: f64) -> Complex64 {
    Complex64::new(r * p.cos(), r * p.sin())
}

fn rng_phase(seed: u64) -> f64 {
    f64::from(Pcg32::new(seed, 3).next_u32()) / 4_294_967_296.0 * core::f64::consts::TAU
}

#[test]
fn a_tone_is_constant_at_its_frequency() {
    let cfg = InstFreqFitConfig::default();
    for (snr, mean, rms) in [(20.0, 5.0, 6.5), (10.0, 45.0, 65.0)] {
        let mut err = Vec::new();
        for s in 1..=16u64 {
            let f0 = 12_300.0 + 700.0 * s as f64;
            let mut x = vec![Complex64::new(0.0, 0.0); N];
            signals::tone(&mut x, f0 / FS, 1.0, rng_phase(s), 0);
            let (f, _) = fit(&cfg, &noisy(&x, snr, s));
            assert_eq!(
                f.model,
                Some(FreqModel::Constant),
                "{snr} dB seed {s}: {f:?}"
            );
            err.push(f.center_hz.unwrap() - f0);
        }
        check(&format!("tone {snr} dB"), &err, mean, rms);
    }
}

#[test]
fn a_linear_chirp_is_linear_with_its_slope() {
    let cfg = InstFreqFitConfig::default();
    let k = 200e3 / (N as f64 / FS);
    for (snr, mean, rms) in [(20.0, 6e-5, 8.2e-5), (10.0, 6e-4, 8.5e-4)] {
        let mut err = Vec::new();
        for s in 1..=16u64 {
            let mut x = vec![Complex64::new(0.0, 0.0); N];
            signals::chirp(&mut x, -0.1, 0.1, N as u64, 1.0, 0);
            let ph = polar(1.0, rng_phase(s));
            for v in &mut x {
                *v *= ph;
            }
            let (f, m) = fit(&cfg, &noisy(&x, snr, s));
            assert_eq!(f.model, Some(FreqModel::Linear), "{snr} dB seed {s}: {f:?}");
            err.push(m.slope_hz_s.unwrap() / k - 1.0);
        }
        check(&format!("linear {snr} dB"), &err, mean, rms);
    }
}

/// A chirp train of the span 125 kHz and the spreading factor `sf` over one window, random
/// shifts of the seed (none with `shifts` false).
fn lora(sf: u32, shifts: bool, seed: u64) -> Vec<Complex64> {
    let t = (1usize << sf) * 8;
    let mut rng = Pcg32::new(seed, 5);
    let v: Vec<f64> = (0..=N / t)
        .map(|_| {
            if shifts {
                f64::from(rng.below(1 << sf)) / f64::from(1u32 << sf)
            } else {
                0.0
            }
        })
        .collect();
    let mut x = vec![Complex64::new(0.0, 0.0); N];
    signals::chirp_train(&mut x, 0.125, t, &v, 1.0, rng_phase(seed), 0);
    x
}

#[test]
fn chirp_trains_give_their_slope_and_spreading_factor() {
    let cfg = InstFreqFitConfig::default();
    for (snr, mean, rms, pmean, prms) in [
        (20.0, 4e-3, 7e-3, 0.005, 0.015),
        (10.0, 4e-2, 5e-2, 0.04, 0.06),
    ] {
        for sf in 7..=12u32 {
            let k = 125e3 * 125e3 / f64::from(1u32 << sf);
            let (mut err, mut perr) = (Vec::new(), Vec::new());
            for s in 1..=16u64 {
                let (f, m) = fit(&cfg, &noisy(&lora(sf, true, s), snr, s));
                assert_eq!(
                    f.model,
                    Some(FreqModel::Chirp),
                    "SF {sf} {snr} dB seed {s}: {f:?}"
                );
                err.push(m.slope_hz_s.unwrap() / k - 1.0);
                let l = m.product.unwrap().log2();
                assert_eq!(l.round(), f64::from(sf), "SF {sf} {snr} dB seed {s}: {m:?}");
                perr.push(l - f64::from(sf));
            }
            check(&format!("SF {sf} {snr} dB slope"), &err, mean, rms);
            check(&format!("SF {sf} {snr} dB product"), &perr, pmean, prms);
        }
    }
}

#[test]
fn down_chirps_have_a_negative_slope() {
    let cfg = InstFreqFitConfig::default();
    let k = -125e3 * 125e3 / 256.0;
    let mut err = Vec::new();
    for s in 1..=16u64 {
        let x: Vec<Complex64> = lora(8, false, s).iter().map(Complex64::conj).collect();
        let (f, m) = fit(&cfg, &noisy(&x, 20.0, s));
        assert_eq!(f.model, Some(FreqModel::Chirp), "seed {s}: {f:?}");
        assert!(m.slope_hz_s.unwrap() < 0.0);
        err.push(m.slope_hz_s.unwrap() / k - 1.0);
    }
    check("down-chirps", &err, 2e-3, 2e-3);
}

#[test]
fn a_sinusoidal_fm_gives_its_rate_and_deviation() {
    let cfg = InstFreqFitConfig::default();
    for (snr, mm, mr, dm, dr) in [
        (20.0, 1e-4, 1.4e-4, 1.2e-3, 1.7e-3),
        (10.0, 1.3e-4, 1.9e-4, 1.2e-2, 1.7e-2),
    ] {
        let (mut em, mut ed) = (Vec::new(), Vec::new());
        for s in 1..=16u64 {
            let fm = 1000.0 + 37.0 * s as f64;
            let ph0 = rng_phase(s);
            let x: Vec<Complex64> = (0..N)
                .map(|n| {
                    let t = n as f64 / FS;
                    let p = 5000.0 / fm * (core::f64::consts::TAU * fm * t + ph0).sin();
                    polar(1.0, p)
                })
                .collect();
            let (f, m) = fit(&cfg, &noisy(&x, snr, s));
            assert_eq!(
                f.model,
                Some(FreqModel::Sinusoid),
                "{snr} dB seed {s}: {f:?}"
            );
            em.push(m.mod_hz.unwrap() / fm - 1.0);
            ed.push(m.dev_hz.unwrap() / 5000.0 - 1.0);
        }
        check(&format!("sinusoid {snr} dB mod"), &em, mm, mr);
        check(&format!("sinusoid {snr} dB dev"), &ed, dm, dr);
    }
}

/// FSK of `levels` levels with the outer deviation 10 kHz, 128 samples per symbol and no
/// pulse shaping (the signal of `fsk_mod` with `bt` 0, which takes at most 64 samples per
/// symbol): a continuous phase.
fn fsk(levels: u32, seed: u64) -> Vec<Complex64> {
    let mut rng = Pcg32::new(seed, 9);
    let mut ph = rng_phase(seed);
    let mut x = Vec::with_capacity(N);
    while x.len() < N {
        let sym = rng.below(levels);
        let lv = (2.0 * f64::from(sym) - f64::from(levels - 1)) / f64::from(levels - 1);
        for _ in 0..128 {
            ph += core::f64::consts::TAU * lv * 10e3 / FS;
            x.push(polar(1.0, ph));
        }
    }
    x.truncate(N);
    x
}

#[test]
fn fsk_gives_steps_with_their_levels() {
    let cfg = InstFreqFitConfig {
        points: 4096,
        block: 16,
    };
    for levels in [2u32, 4] {
        for s in 1..=16u64 {
            let (f, m) = fit(&cfg, &noisy(&fsk(levels, s), 20.0, s));
            assert_eq!(
                f.model,
                Some(FreqModel::Steps),
                "{levels}-FSK seed {s}: {f:?}"
            );
            assert_eq!(m.levels, Some(levels), "{levels}-FSK seed {s}: {m:?}");
            if levels == 4 {
                // Two bins of the histogram over the range of the points and its margins.
                let bin = 1.2 * 20e3 / 64.0;
                let sp = m.spacing_hz.unwrap();
                assert!((sp - 20e3 / 3.0).abs() <= 2.0 * bin, "seed {s}: {sp}");
            }
        }
    }
}

#[test]
fn noise_alone_is_none() {
    for block in [16usize, 64] {
        let cfg = InstFreqFitConfig {
            points: N / block,
            block,
        };
        for s in 1..=30u64 {
            let mut x = vec![Complex64::new(0.0, 0.0); N];
            signals::noise(&mut x, &mut Pcg32::new(s, 7), 1.0);
            let mut y = vec![C32::default(); N];
            signals::write_as(&x, &mut y);
            let (f, m) = fit(&cfg, &y);
            assert_eq!(f.model, Some(FreqModel::None), "D {block} seed {s}: {f:?}");
            assert_eq!((f.resid_hz, f.jumps), (None, None));
            assert_eq!(m, fit(&cfg, &y).1);
            assert_eq!(m.slope_hz_s, None);
        }
    }
}

#[test]
fn the_extremes() {
    let cfg = InstFreqFitConfig::default();
    // An empty capture.
    let mut b = block(&cfg);
    let mut out = vec![Packet::default(); 4];
    assert_eq!(b.process(&[], &mut out).unwrap().produced, 0);
    // Silence: every figure and the model null.
    let (f, m) = fit(&cfg, &vec![C32::default(); N]);
    assert_eq!(f.model, None);
    assert_eq!(
        (f.center_hz, f.noise_hz, f.resid_hz, f.jumps),
        (None, None, None, None)
    );
    assert_eq!(m.slope_hz_s, None);
    assert_eq!(f.bad, 0);
    // A full-scale tone is constant.
    let mut x = vec![Complex64::new(0.0, 0.0); N];
    signals::tone(&mut x, 0.01, 1.0, 0.0, 0);
    let mut y = vec![C32::default(); N];
    signals::write_as(&x, &mut y);
    let (f, _) = fit(&cfg, &y);
    assert_eq!(f.model, Some(FreqModel::Constant));
    assert!((f.center_hz.unwrap() - 10_000.0).abs() < 1.0);
    // A NaN or an infinity nulls its window; the next window is valid.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut two = y.clone();
        two.extend_from_slice(&y);
        two[1000] = C32::new(bad, 0.0);
        let mut b = block(&cfg);
        let p = run_packets(
            &mut b,
            &two,
            &mut std::iter::repeat(5000),
            &mut std::iter::repeat(8),
        );
        let r = records(&p);
        assert_eq!(r.len(), 4);
        assert_eq!(r[0].1["model"], serde_json::Value::Null, "{bad}");
        assert_eq!(r[0].1["bad"], 1);
        assert!(r[0].1["center_hz"].is_null());
        assert!(r[1].1["slope_hz_s"].is_null());
        assert_eq!(r[2].0, N as u64);
        assert_eq!(r[2].1["model"], "constant");
        assert_eq!(r[2].1["bad"], 0);
    }
}

#[test]
fn the_records_do_not_depend_on_the_chunks_with_20_plans() {
    let cfg = InstFreqFitConfig {
        points: 512,
        block: 16,
    };
    // Windows of a chirp train, a tone, noise and FSK.
    let mut x = noisy(&lora(7, true, 3)[..16_384], 15.0, 3);
    let mut t = vec![Complex64::new(0.0, 0.0); 16_384];
    signals::tone(&mut t, 0.02, 1.0, 0.0, 0);
    x.extend(noisy(&t, 10.0, 4));
    x.extend(noisy(&vec![Complex64::new(0.0, 0.0); 16_384], 0.0, 5));
    x.extend(noisy(&fsk(2, 6)[..16_384], 20.0, 6));
    let mut b = block(&cfg);
    let want = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(1 << 20),
        &mut std::iter::repeat(64),
    );
    assert_eq!(want.len(), 16);
    let models: Vec<_> = records(&want)
        .iter()
        .filter(|r| r.1["type"] == "ifreq")
        .map(|r| r.1["model"].clone())
        .collect();
    assert_eq!(
        models,
        [
            "chirp", "chirp", "constant", "constant", "none", "none", "steps", "steps"
        ],
        "{models:?}"
    );
    for (k, plan) in twenty_plans(4671).into_iter().enumerate() {
        b.reset();
        let room = ChunkPlan::new(4700 + k as u64, 1 + k / 4);
        let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
        assert!(got == want, "plan {k}");
    }
    // A call without output room takes the first window and writes nothing; the next one
    // writes its records first and takes no input while one waits.
    b.reset();
    let p = b.process(&x, &mut []).unwrap();
    assert_eq!((p.consumed, p.produced), (8192, 0));
    let mut one = [Packet::default()];
    let q = b.process(&x[8192..], &mut one).unwrap();
    assert_eq!((q.consumed, q.produced), (0, 1));
    assert_eq!(one[0], want[0]);
}

#[test]
fn the_configuration_is_checked() {
    let ok = InstFreqFitConfig::default();
    assert!(ok.validate(rate()).is_ok());
    let range = |c: InstFreqFitConfig| {
        assert!(
            matches!(c.validate(rate()), Err(Error::OutOfRange { .. })),
            "{c:?}"
        );
    };
    range(InstFreqFitConfig { points: 63, ..ok });
    range(InstFreqFitConfig { points: 4097, ..ok });
    range(InstFreqFitConfig { block: 0, ..ok });
    range(InstFreqFitConfig {
        points: 64,
        block: 65_537,
    });
    for c in [
        InstFreqFitConfig {
            points: 64,
            block: 65_536,
        },
        InstFreqFitConfig {
            points: 4096,
            block: 1024,
        },
        InstFreqFitConfig {
            points: 4096,
            block: 1,
        },
    ] {
        assert!(c.validate(rate()).is_ok(), "{c:?}");
    }
    assert!(matches!(
        InstFreqFitConfig {
            points: 4096,
            block: 1025
        }
        .validate(rate()),
        Err(Error::InvalidParameter { .. })
    ));
    assert!(ok.validate(Rate::hz(4_294_967_296).unwrap()).is_ok());
    assert!(matches!(
        ok.validate(Rate::hz(4_294_967_297).unwrap()),
        Err(Error::InvalidParameter { .. })
    ));
    let mut c = ok;
    c.set("points", ParamValue::I64(256)).unwrap();
    assert_eq!(c.get("points").unwrap(), ParamValue::I64(256));
    assert_eq!(
        c.set("nope", ParamValue::I64(1)),
        Err(Error::UnknownParameter)
    );
    let mut b = block(&ok);
    assert_eq!(
        b.set_param("block", ParamValue::I64(8)),
        Err(Error::ReadOnlyParameter)
    );
    assert_eq!(b.param("block").unwrap(), ParamValue::I64(64));
}

#[test]
fn the_timing_and_the_storage() {
    let cfg = InstFreqFitConfig::default();
    let b = block(&cfg);
    let t = b.timing();
    assert_eq!(t.ratio, Ratio::new(2, 65_536).unwrap());
    assert_eq!(
        t.kind,
        RatioKind::Packets {
            max_per_input: Ratio::new(2, 65_536).unwrap()
        }
    );
    let bytes = InstFreqFitBlock::<VecStorage>::storage_bytes(&cfg, rate()).unwrap();
    // The engine at M = 1024, Nf = 2048, and the chunk buffers.
    assert_eq!(bytes, 24 * 1024 + 20 * 2048 + 12 * 1024 + 8);
    for c in [
        cfg,
        InstFreqFitConfig {
            points: 100,
            block: 3,
        },
    ] {
        let bytes =
            InstFreqFitBlock::<sdrk_blocks::ArenaStorage<'_>>::storage_bytes(&c, rate()).unwrap();
        check_exact_storage(bytes, |arena| {
            InstFreqFitBlock::new(&c, rate(), arena).map(|_| ())
        });
    }
}

#[test]
fn reset_starts_over() {
    let cfg = InstFreqFitConfig {
        points: 256,
        block: 16,
    };
    let x = noisy(&lora(7, true, 9)[..20_000], 10.0, 9);
    let mut b = block(&cfg);
    let a = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(999),
        &mut std::iter::repeat(3),
    );
    b.reset();
    assert!(b.last_figures().is_none());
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
    assert_send_sync::<InstFreqFitBlock<VecStorage>>();
    assert_send_sync::<InstFreqFitConfig>();
    assert_send_sync::<InstFreqFitFigures>();
    assert_send_sync::<InstFreqModelFigures>();
    assert_send_sync::<FreqModel>();
}
