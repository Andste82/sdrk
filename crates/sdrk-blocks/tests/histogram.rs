//! The block `HistogramRealBlock` (the tests of the specification; seeds 4691 on): a Gaussian,
//! four levels, the counts below, above and bad, the decay, `q15` against `f32`, the extremes,
//! a full output, the chunk invariance with 20 plans of input and output room, and the checks
//! of the configuration.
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
    Block, Error, HistogramConfig, HistogramFigures, HistogramModeFigures, HistogramRealBlock,
    HistogramSample, Packet, ParamValue,
};
use sdrk_kernels::{Q15, Rate, Ratio, RatioKind};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::Value;

fn rate() -> Rate {
    Rate::hz(1_000_000).unwrap()
}

fn block<T: HistogramSample>(cfg: &HistogramConfig) -> HistogramRealBlock<T, VecStorage> {
    HistogramRealBlock::new(cfg, rate(), &mut VecStorage).unwrap()
}

type Window = (HistogramFigures, Vec<HistogramModeFigures>);

/// Runs the block over `x` in the chunks of `chunks`, each call with the room of `room`
/// packets; returns the packets and the figures of every window.
fn run<T: HistogramSample>(
    b: &mut HistogramRealBlock<T, VecStorage>,
    x: &[T],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn Iterator<Item = usize>,
) -> (Vec<Packet>, Vec<Window>) {
    let mut out = Vec::new();
    let mut figs: Vec<Window> = Vec::new();
    let mut pos = 0usize;
    let mut idle = 0;
    loop {
        let n = chunks.next().unwrap().min(x.len() - pos);
        let mut buf = vec![Packet::default(); room.next().unwrap()];
        let p = b.process(&x[pos..pos + n], &mut buf).unwrap();
        out.extend_from_slice(&buf[..p.produced]);
        pos += p.consumed;
        if let Some((f, m)) = b.last_window()
            && figs.last().map(|w| w.0.index) != Some(f.index)
        {
            figs.push((*f, m.to_vec()));
        }
        idle = if p.consumed == 0 && p.produced == 0 {
            idle + 1
        } else {
            0
        };
        assert!(idle < 1000, "no progress");
        if pos == x.len() && p.produced == 0 && n == 0 {
            break;
        }
    }
    (out, figs)
}

fn run_all<T: HistogramSample>(cfg: &HistogramConfig, x: &[T]) -> (Vec<Packet>, Vec<Window>) {
    run(
        &mut block::<T>(cfg),
        x,
        &mut std::iter::repeat(4096),
        &mut std::iter::repeat(17),
    )
}

fn json(p: &Packet) -> Value {
    serde_json::from_slice(p.data()).unwrap()
}

fn gauss(rng: &mut Pcg32, n: usize, mean: f64, sigma: f64) -> Vec<f32> {
    (0..n)
        .map(|_| (mean + sigma * rng.normal()) as f32)
        .collect()
}

#[test]
fn a_gaussian_has_one_mode_of_its_mean_and_width() {
    // A window of 2^20 samples: the half-height crossings of the specification are taken on the
    // noisy histogram, and at 65 536 samples their distance scatters by about one bin (and the
    // highest bin lies above the mean curve, so the width comes out short by about 0.9 bin).
    let n = 1 << 20;
    let cfg = HistogramConfig {
        window: n,
        ..HistogramConfig::default()
    };
    let w = 2.0 / 256.0;
    for seed in 4691..4696 {
        let x = gauss(&mut Pcg32::new(seed, 0), n as usize, 0.1, 0.2);
        let (out, figs) = run_all(&cfg, &x);
        assert_eq!(out.len(), 2, "seed {seed}");
        let (f, m) = &figs[0];
        assert_eq!((f.index, f.n, f.modes), (0, n, 1));
        assert!(
            (m[0].center.unwrap() - 0.1).abs() <= w,
            "seed {seed}: {m:?}"
        );
        assert!(
            (m[0].width.unwrap() - 2.355 * 0.2).abs() <= 2.0 * w,
            "seed {seed}: {m:?}"
        );
        assert!((f.mean.unwrap() - 0.1).abs() < 0.01);
        assert!((f.std.unwrap() - 0.2).abs() < 0.01);
        assert_eq!(f.spacing, None);
        let s = json(&out[0]);
        assert_eq!(s["type"], "histogram");
        assert_eq!(s["modes"], 1);
        assert_eq!(s["spacing"], Value::Null);
        let r = json(&out[1]);
        assert_eq!(
            (r["type"].as_str(), r["k"].as_u64()),
            (Some("mode"), Some(0))
        );
    }
}

#[test]
fn four_levels_have_four_modes_of_equal_weight_and_spacing() {
    let cfg = HistogramConfig::default();
    let w = 2.0 / 256.0;
    for seed in 4700..4705 {
        let mut rng = Pcg32::new(seed, 0);
        let levels = [-0.75, -0.25, 0.25, 0.75];
        let x: Vec<f32> = (0..65_536)
            .map(|_| (levels[rng.below(4) as usize] + 0.03 * rng.normal()) as f32)
            .collect();
        let (out, figs) = run_all(&cfg, &x);
        let (f, m) = &figs[0];
        assert_eq!(f.modes, 4, "seed {seed}: {m:?}");
        assert_eq!(out.len(), 5);
        for (k, (mode, level)) in m.iter().zip(levels).enumerate() {
            assert_eq!(mode.k, k);
            assert!((mode.weight.unwrap() - 0.25).abs() <= 0.02, "{mode:?}");
            assert!((mode.center.unwrap() - level).abs() <= w, "{mode:?}");
        }
        assert!((f.spacing.unwrap() - 0.5).abs() <= w, "{f:?}");
    }
}

#[test]
fn below_above_and_bad_are_counted_exactly() {
    let cfg = HistogramConfig {
        window: 1000,
        ..HistogramConfig::default()
    };
    let mut x = vec![0.0f32; 1000];
    // 7 below (-inf, -1 - 1e-6, -2, -f32::MAX), 5 at or above (1, inf, 3), 3 NaN.
    for (i, v) in [
        f32::NEG_INFINITY,
        -1.000_001,
        -2.0,
        -f32::MAX,
        -1.5,
        -1e30,
        -1.01,
    ]
    .into_iter()
    .enumerate()
    {
        x[10 * i] = v;
    }
    for (i, v) in [1.0, f32::INFINITY, 3.0, f32::MAX, 1.000_001]
        .into_iter()
        .enumerate()
    {
        x[10 * i + 1] = v;
    }
    for i in 0..3 {
        x[10 * i + 2] = f32::NAN;
    }
    x[3] = -1.0;
    x[4] = 0.999_999;
    let (out, figs) = run_all(&cfg, &x);
    let f = figs[0].0;
    assert_eq!((f.n, f.below, f.above, f.bad), (1000, 7, 5, 3));
    let s = json(&out[0]);
    assert_eq!(
        (&s["n"], &s["below"], &s["above"], &s["bad"]),
        (
            &Value::from(1000),
            &Value::from(7),
            &Value::from(5),
            &Value::from(3)
        )
    );
    let b = {
        let mut b = block::<f32>(&cfg);
        let mut o = vec![Packet::default(); 17];
        b.process(&x, &mut o).unwrap();
        b
    };
    let h = b.histogram();
    assert_eq!(h.iter().sum::<f32>(), 985.0);
    assert_eq!((h[0], h[255]), (1.0, 1.0));
    assert_eq!(h[128], 983.0);
}

#[test]
fn the_old_modes_fall_by_the_decay() {
    let cfg = HistogramConfig {
        window: 4096,
        decay: 0.5,
        ..HistogramConfig::default()
    };
    let mut rng = Pcg32::new(4710, 0);
    let mut x = gauss(&mut rng, 4096, 0.5, 0.03);
    x.extend(gauss(&mut rng, 3 * 4096, -0.5, 0.03));
    let mut b = block::<f32>(&cfg);
    let mut out = vec![Packet::default(); 17];
    let mut old: Vec<f32> = Vec::new();
    for (k, w) in x.chunks(4096).enumerate() {
        let p = b.process(w, &mut out).unwrap();
        assert_eq!(p.consumed, 4096);
        let h = b.histogram();
        let upper = &h[128..];
        if k == 0 {
            old = upper.to_vec();
            continue;
        }
        let f = 0.5f32.powi(k as i32);
        for (a, b) in upper.iter().zip(&old) {
            assert_eq!(*a, b * f, "window {k}");
        }
        // The weight of the old mode: 0.5^k of its counts against the sum of the new.
        let (_, m) = b.last_window().unwrap();
        let fk = 0.5f64.powi(k as i32);
        let want = fk / (fk + 2.0 * (1.0 - fk));
        let top = m.iter().find(|m| m.center.unwrap() > 0.0).unwrap();
        assert!((top.weight.unwrap() - want).abs() < 1e-3, "{k}: {top:?}");
    }
    // decay 0: every window stands alone.
    let mut b = block::<f32>(&HistogramConfig { decay: 0.0, ..cfg });
    for w in x.chunks(4096) {
        b.process(w, &mut out).unwrap();
    }
    assert!(b.histogram()[128..].iter().all(|&v| v == 0.0));
}

#[test]
fn q15_gives_the_records_of_its_f32_values() {
    let cfg = HistogramConfig {
        window: 8192,
        ..HistogramConfig::default()
    };
    let mut rng = Pcg32::new(4720, 0);
    let q: Vec<Q15> = (0..4 * 8192)
        .map(|i| {
            let level = if i % 3 == 0 { -0.4 } else { 0.3 };
            Q15((32768.0 * (level + 0.05 * rng.normal())).clamp(-32768.0, 32767.0) as i16)
        })
        .collect();
    let f: Vec<f32> = q.iter().map(|v| f32::from(v.0) / 32768.0).collect();
    let (a, _) = run_all(&cfg, &q);
    let (b, _) = run_all(&cfg, &f);
    assert_eq!(a.len(), b.len());
    assert!(a.len() >= 12);
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.data(), y.data());
        assert_eq!(x.index, y.index);
    }
}

#[test]
fn the_records_do_not_depend_on_the_cut() {
    let cfg = HistogramConfig {
        window: 3000,
        decay: 0.3,
        ..HistogramConfig::default()
    };
    let mut rng = Pcg32::new(4730, 0);
    let mut x: Vec<f32> = (0..20_000)
        .map(|i| {
            let level = [-0.6, 0.0, 0.5][i % 3];
            (level + 0.04 * rng.normal()) as f32
        })
        .collect();
    x[17] = f32::NAN;
    x[3001] = 7.0;
    let (want, figs) = run(
        &mut block::<f32>(&cfg),
        &x,
        &mut std::iter::repeat(x.len()),
        &mut std::iter::repeat(64),
    );
    assert_ne!(figs.len(), 0);
    let starts: Vec<u64> = want
        .iter()
        .filter(|p| json(p)["type"] == "histogram")
        .map(|p| p.index)
        .collect();
    assert_eq!(starts, [0, 3000, 6000, 9000, 12_000, 15_000]);
    for seed in 0..20 {
        let chunks = ChunkPlan::new(4731 + seed, 700);
        let room = ChunkPlan::new(4771 + seed, 3);
        let mut b = block::<f32>(&cfg);
        let (got, _) = run(&mut b, &x, &mut chunks.sizes(), &mut room.sizes());
        assert_eq!(got.len(), want.len(), "plan {seed}");
        for (g, w) in got.iter().zip(&want) {
            assert_eq!((g.index, g.data()), (w.index, w.data()), "plan {seed}");
        }
        // reset: the same records again.
        b.reset();
        let (again, _) = run(&mut b, &x, &mut chunks.sizes(), &mut room.sizes());
        assert_eq!(again.len(), want.len());
        for (g, w) in again.iter().zip(&want) {
            assert_eq!(
                (g.index, g.data()),
                (w.index, w.data()),
                "plan {seed} after reset"
            );
        }
    }
}

#[test]
fn a_full_output_holds_the_input_back() {
    let cfg = HistogramConfig {
        window: 64,
        ..HistogramConfig::default()
    };
    let x: Vec<f32> = (0..256)
        .map(|i| if i % 2 == 0 { -0.5 } else { 0.5 })
        .collect();
    let mut b = block::<f32>(&cfg);
    // No room: the first window is kept, nothing past it is taken.
    let p = b.process(&x, &mut []).unwrap();
    assert_eq!((p.consumed, p.produced), (64, 0));
    let p = b.process(&x[64..], &mut []).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
    let mut one = [Packet::default()];
    let p = b.process(&x[64..], &mut one).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 1));
    assert_eq!(json(&one[0])["type"], "histogram");
    let mut out = vec![Packet::default(); 17];
    let p = b.process(&x[64..], &mut out).unwrap();
    assert_eq!(p.produced, 2 + 3 * 3);
    assert_eq!(p.consumed, 192);
    assert!(out[..2].iter().all(|p| json(p)["type"] == "mode"));
    assert_eq!(out[2].index, 64);
}

#[test]
fn the_extremes() {
    let mut out = vec![Packet::default(); 17];
    // Only NaN and values out of range: no figure, no mode.
    let cfg = HistogramConfig {
        window: 64,
        ..HistogramConfig::default()
    };
    let mut b = block::<f32>(&cfg);
    let x: Vec<f32> = (0..64)
        .map(|i| [f32::NAN, f32::INFINITY, -5.0][i % 3])
        .collect();
    let p = b.process(&x, &mut out).unwrap();
    assert_eq!(p.produced, 1);
    let s = json(&out[0]);
    assert_eq!(
        (s["bad"].as_u64(), s["above"].as_u64(), s["below"].as_u64()),
        (Some(22), Some(21), Some(21))
    );
    assert_eq!(
        (&s["mean"], &s["std"], &s["modes"]),
        (&Value::Null, &Value::Null, &Value::from(0))
    );
    // The widest range and the most bins: every value in its bin, the records parse.
    let cfg = HistogramConfig {
        bins: 4096,
        min: -f64::from(f32::MAX),
        max: f64::from(f32::MAX),
        window: 64,
        smooth: 8,
        max_modes: 16,
        min_height: 0.0,
        min_prominence: 0.0,
        decay: 0.999,
    };
    let mut b = block::<f32>(&cfg);
    let x: Vec<f32> = (0..64)
        .map(|i| [f32::MAX, -f32::MAX, 0.0, 1e38, -3e38, f32::MIN_POSITIVE][i % 6])
        .collect();
    for _ in 0..3 {
        let p = b.process(&x, &mut out).unwrap();
        assert!(p.produced >= 2);
        for p in &out[..p.produced] {
            assert!(p.data().len() <= 256);
            let _ = json(p);
        }
    }
    let (f, m) = b.last_window().unwrap();
    // `v - min` in f32 overflows to infinity for f32::MAX and 1e38: above the range.
    assert_eq!((f.n, f.below, f.above, f.bad), (64, 0, 22, 0));
    assert_ne!(m.len(), 0);
    // The narrowest range: 16 bins over one step of f32 near 1.
    let cfg = HistogramConfig {
        bins: 16,
        min: 1.0,
        max: 1.0 + f64::from(f32::EPSILON),
        window: 64,
        ..HistogramConfig::default()
    };
    let mut b = block::<f32>(&cfg);
    let p = b.process(&[1.0f32; 64], &mut out).unwrap();
    assert_eq!(p.produced, 2);
    assert_eq!(b.histogram()[0], 64.0);
    // q15 at its ends.
    let mut b = block::<Q15>(&HistogramConfig {
        window: 64,
        ..HistogramConfig::default()
    });
    let x: Vec<Q15> = (0..64)
        .map(|i| Q15(if i % 2 == 0 { i16::MIN } else { i16::MAX }))
        .collect();
    let p = b.process(&x, &mut out).unwrap();
    assert!(p.produced >= 1);
    assert_eq!((b.histogram()[0], b.histogram()[255]), (32.0, 32.0));
}

#[test]
fn the_configuration_is_checked() {
    let ok = HistogramConfig::default();
    assert!(ok.validate().is_ok());
    for (name, value) in [
        ("bins", ParamValue::I64(15)),
        ("bins", ParamValue::I64(4097)),
        ("window", ParamValue::I64(63)),
        ("window", ParamValue::I64((1 << 40) + 1)),
        ("decay", ParamValue::F64(1.0)),
        ("smooth", ParamValue::I64(9)),
        ("max_modes", ParamValue::I64(0)),
        ("max_modes", ParamValue::I64(17)),
        ("min_height", ParamValue::F64(1.1)),
        ("min_prominence", ParamValue::F64(-0.1)),
        ("min", ParamValue::F64(f64::MAX)),
        ("max", ParamValue::F64(f64::NAN)),
    ] {
        let mut c = ok;
        assert!(c.set(name, value).is_err(), "{name} {value:?}");
        assert_eq!(c, ok);
    }
    assert!(matches!(
        ok.set_clone("max", -1.0).validate(),
        Err(Error::InvalidParameter { name: "max", .. })
    ));
    // bins / (max - min) below the smallest f32.
    let tiny = HistogramConfig {
        bins: 16,
        min: -f64::from(f32::MAX),
        max: f64::from(f32::MAX),
        ..ok
    };
    assert!(tiny.validate().is_ok());
    // A step of f64 below f32 resolution overflows bins / (max - min).
    let narrow = HistogramConfig {
        min: 0.0,
        max: 1e-300,
        ..ok
    };
    assert!(matches!(
        narrow.validate(),
        Err(Error::InvalidParameter { name: "max", .. })
    ));
    // Runtime parameters are taken by the block, build parameters refused.
    let mut b = block::<f32>(&ok);
    b.set_param("decay", ParamValue::F64(0.5)).unwrap();
    b.set_param("min_height", ParamValue::F64(0.1)).unwrap();
    assert_eq!(b.param("decay").unwrap(), ParamValue::F64(0.5));
    assert!(b.set_param("bins", ParamValue::I64(64)).is_err());
    assert!(b.set_param("window", ParamValue::I64(64)).is_err());
    let t = b.timing();
    assert_eq!(t.ratio, Ratio::new(17, 65_536).unwrap());
    assert_eq!(
        t.kind,
        RatioKind::Packets {
            max_per_input: Ratio::new(17, 65_536).unwrap()
        }
    );
}

trait SetClone {
    fn set_clone(&self, name: &str, v: f64) -> Self;
}

impl SetClone for HistogramConfig {
    fn set_clone(&self, name: &str, v: f64) -> Self {
        let mut c = *self;
        match name {
            "max" => c.max = v,
            "min" => c.min = v,
            _ => unreachable!(),
        }
        c
    }
}

#[test]
fn the_default_window_finds_the_gaussian_mode_and_its_centre() {
    // At the default window of 65 536 samples the centre holds within w; the width scatters
    // by about a bin (see the test of 2^20 samples).
    let cfg = HistogramConfig::default();
    let w = 2.0 / 256.0;
    for seed in 4696..4706 {
        let x = gauss(&mut Pcg32::new(seed, 0), 65_536, 0.1, 0.2);
        let (_, figs) = run_all(&cfg, &x);
        let (f, m) = &figs[0];
        assert_eq!(f.modes, 1, "seed {seed}");
        assert!(
            (m[0].center.unwrap() - 0.1).abs() <= w,
            "seed {seed}: {m:?}"
        );
        assert!(m[0].width.is_some());
    }
}

#[test]
fn silence_an_empty_capture_and_a_valid_window_after_a_bad_one() {
    let cfg = HistogramConfig {
        window: 256,
        ..HistogramConfig::default()
    };
    let mut b = block::<f32>(&cfg);
    let mut out = vec![Packet::default(); 17];
    // An empty capture: no record.
    let p = b.process(&[], &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
    assert!(b.last_window().is_none());
    // Silence: one mode at the bin of 0, its centre the centre of that bin.
    let p = b.process(&[0.0f32; 256], &mut out).unwrap();
    assert_eq!(p.produced, 2);
    let (f, m) = b.last_window().unwrap();
    assert_eq!((f.n, f.modes), (256, 1));
    assert!((m[0].center.unwrap() - 1.0 / 256.0).abs() < 1e-12, "{m:?}");
    assert_eq!(m[0].weight, Some(1.0));
    // A window of NaN: no figure; the next one valid again.
    let p = b.process(&[f32::NAN; 256], &mut out).unwrap();
    assert_eq!(p.produced, 1);
    let (f, _) = b.last_window().unwrap();
    assert_eq!((f.bad, f.mean, f.modes), (256, None, 0));
    let x: Vec<f32> = (0..256)
        .map(|i| if i % 2 == 0 { -0.5 } else { 0.5 })
        .collect();
    let p = b.process(&x, &mut out).unwrap();
    assert_eq!(p.produced, 3);
    let (f, _) = b.last_window().unwrap();
    assert_eq!((f.bad, f.modes), (0, 2));
    // The bin centres of -0.5 and 0.5: their mean is half a bin above 0.
    assert!((f.mean.unwrap() - 1.0 / 256.0).abs() < 1e-12);
}

#[test]
fn a_runtime_parameter_applies_from_the_next_window() {
    let cfg = HistogramConfig {
        window: 1024,
        ..HistogramConfig::default()
    };
    // Two levels, one of a tenth of the other.
    let x: Vec<f32> = (0..1024)
        .map(|i| if i % 11 == 0 { 0.5 } else { -0.5 })
        .collect();
    let mut b = block::<f32>(&cfg);
    let mut out = vec![Packet::default(); 17];
    b.process(&x, &mut out).unwrap();
    assert_eq!(b.last_window().unwrap().0.modes, 2);
    b.set_param("min_height", ParamValue::F64(0.2)).unwrap();
    b.process(&x, &mut out).unwrap();
    assert_eq!(b.last_window().unwrap().0.modes, 1);
    b.set_param("max_modes", ParamValue::I64(1)).unwrap();
    b.set_param("min_height", ParamValue::F64(0.0)).unwrap();
    b.process(&x, &mut out).unwrap();
    assert_eq!(b.last_window().unwrap().0.modes, 1);
}
