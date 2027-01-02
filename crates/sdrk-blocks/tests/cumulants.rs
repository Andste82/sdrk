//! The blocks `CumulantsBlock` and `CumulantsLanesBlock` (the tests of the specification):
//! the normalised cumulants of the grids of `symbol_map` at unit power with a random phase per
//! seed against the theory at 30 to 5 dB with the noise removed, the noise left in, Gaussian
//! noise, a mean, the SNR; on lanes the groups with their own gains, the inactive lanes as the
//! noise, mixed groups, the lane records against the stream block and OFDM behind `to_lanes`
//! and `fft`; the extremes, the chunk invariance with 20 plans, a gap and the checks of the
//! configuration.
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

use common::{VecStorage, map_points, records, run_packets, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    Block, CumulantFigures, CumulantGroupFigures, CumulantsBlock, CumulantsConfig,
    CumulantsLanesBlock, CumulantsNoise, Error, LanesRef, Packet, ParamValue,
    SymbolMapConstellation,
};
use sdrk_kernels::{C32, Rate};
use sdrk_testkit::impair::{Awgn, Impairment};
use sdrk_testkit::{ChunkPlan, Pcg32};

const W: usize = 4096;

fn rate() -> Rate {
    Rate::hz(10_000).unwrap()
}

fn block(cfg: &CumulantsConfig) -> CumulantsBlock<VecStorage> {
    CumulantsBlock::new(cfg, rate(), &mut VecStorage).unwrap()
}

fn to_c64(x: &[C32]) -> Vec<Complex64> {
    x.iter()
        .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
        .collect()
}

fn to_c32(x: &[Complex64]) -> Vec<C32> {
    x.iter()
        .map(|v| C32::new(v.re as f32, v.im as f32))
        .collect()
}

fn polar(r: f64, phi: f64) -> Complex64 {
    Complex64::new(r * phi.cos(), r * phi.sin())
}

/// The noise power of a signal of power `p` at `snr_db`.
fn noise_power(p: f64, snr_db: f64) -> f64 {
    p / 10f64.powf(snr_db / 10.0)
}

/// The points times `gain` with complex Gaussian noise for the SNR `snr_db` (none for
/// infinity).
fn channel(points: &[C32], gain: Complex64, snr_db: f64, seed: u64) -> Vec<Complex64> {
    let x: Vec<Complex64> = to_c64(points).iter().map(|v| v * gain).collect();
    if !snr_db.is_finite() {
        return x;
    }
    let sigma = (noise_power(gain.norm_sqr(), snr_db) / 2.0).sqrt();
    let mut y = Vec::with_capacity(x.len());
    Awgn::new(sigma, seed).unwrap().process(&x, &mut y);
    y
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Grid {
    Map(SymbolMapConstellation),
    Pi4Qpsk,
}

/// `n` symbols of the grid at unit power, turned by every odd symbol by pi / 4 for pi/4-QPSK.
fn points(g: Grid, n: usize, seed: u64) -> Vec<C32> {
    match g {
        Grid::Map(c) => map_points(c, n, seed),
        Grid::Pi4Qpsk => {
            let r = polar(1.0, std::f64::consts::FRAC_PI_4);
            let p = to_c64(&map_points(SymbolMapConstellation::Qpsk, n, seed));
            to_c32(
                &p.iter()
                    .enumerate()
                    .map(|(i, v)| if i % 2 == 1 { v * r } else { *v })
                    .collect::<Vec<_>>(),
            )
        }
    }
}

/// `windows` windows of the grid at unit power with a random phase and noise.
fn symbols(g: Grid, windows: usize, snr_db: f64, seed: u64) -> Vec<C32> {
    let phase = std::f64::consts::TAU * Pcg32::new(seed, 31).next_f64();
    to_c32(&channel(
        &points(g, windows * W, seed),
        polar(1.0, phase),
        snr_db,
        seed,
    ))
}

/// The figures of the second window of every seed 1 ..= 16.
fn second_windows(g: Grid, snr_db: f64, noise: CumulantsNoise) -> Vec<CumulantFigures> {
    let cfg = CumulantsConfig {
        noise,
        noise_power: if snr_db.is_finite() {
            noise_power(1.0, snr_db)
        } else {
            0.0
        },
        ..CumulantsConfig::default()
    };
    (1..=16)
        .map(|seed| {
            let x = symbols(g, 2, snr_db, seed);
            let mut b = block(&cfg);
            let mut out = vec![Packet::default(); 4];
            assert_eq!(b.process(&x, &mut out).unwrap().produced, 2);
            let f = *b.last_figures().unwrap();
            assert_eq!((f.index, f.n, f.bad), (W as u64, W as u64, 0));
            f
        })
        .collect()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn std(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt()
}

/// The mean of `v` within `bound` of `want`, each value within max(bound, 4 sigma).
fn near(v: &[f64], want: f64, bound: f64, what: &str) {
    let (m, s) = (mean(v), std(v));
    assert!((m - want).abs() <= bound, "{what}: mean {m}, want {want}, {v:?}");
    for x in v {
        assert!(
            (x - want).abs() <= bound.max(4.0 * s),
            "{what}: {x}, want {want}, {v:?}"
        );
    }
}

/// The values of `v` below `bound` in mean and each below max(bound, mean + 4 sigma).
fn below(v: &[f64], bound: f64, what: &str) {
    let (m, s) = (mean(v), std(v));
    assert!(m < bound, "{what}: mean {m}, {v:?}");
    for x in v {
        assert!(*x < bound.max(m + 4.0 * s), "{what}: {x}, {v:?}");
    }
}

/// The theory of `c20`, `c40`, `c42` and `c63` at no noise (§4), and the `c40` of the test.
fn theory(g: Grid) -> (f64, f64, f64, f64) {
    use SymbolMapConstellation as C;
    match g {
        Grid::Map(C::Bpsk) => (1.0, 2.0, -2.0, 16.0),
        Grid::Map(C::Qpsk) | Grid::Pi4Qpsk => (0.0, 1.0, -1.0, 4.0),
        Grid::Map(C::Psk8) => (0.0, 0.0, -1.0, 4.0),
        Grid::Map(C::Qam16) => (0.0, 0.68, -0.68, 2.08),
        Grid::Map(C::Qam64) => (0.0, 0.612, -0.619, 1.797),
        Grid::Map(_) => unreachable!(),
    }
}

const GRIDS: [Grid; 6] = [
    Grid::Map(SymbolMapConstellation::Bpsk),
    Grid::Map(SymbolMapConstellation::Qpsk),
    Grid::Map(SymbolMapConstellation::Psk8),
    Grid::Map(SymbolMapConstellation::Qam16),
    Grid::Map(SymbolMapConstellation::Qam64),
    Grid::Pi4Qpsk,
];

fn field(f: &[CumulantFigures], get: impl Fn(&CumulantFigures) -> Option<f64>) -> Vec<f64> {
    f.iter().map(|x| get(x).unwrap()).collect()
}

#[test]
fn the_grids_at_30_and_20_db() {
    for g in GRIDS {
        for snr in [30.0, 20.0] {
            let f = second_windows(g, snr, CumulantsNoise::Power);
            let (c20, c40, c42, c63) = theory(g);
            let what = format!("{g:?} {snr} dB");
            near(&field(&f, |x| x.c42), c42, 0.01, &what);
            near(&field(&f, |x| x.c63), c63, 0.03, &what);
            let qam = matches!(
                g,
                Grid::Map(SymbolMapConstellation::Qam16 | SymbolMapConstellation::Qam64)
            );
            // pi/4-QPSK: the fourth power turns by pi from symbol to symbol, its mean is 0.
            let c40 = if g == Grid::Pi4Qpsk { 0.0 } else { c40 };
            near(
                &field(&f, |x| x.c40),
                c40,
                if qam { 0.02 } else { 0.03 },
                &what,
            );
            if c20 > 0.0 {
                near(&field(&f, |x| x.c20), 1.0, 0.005, &what);
            } else {
                below(&field(&f, |x| x.c20), 0.05, &what);
            }
        }
    }
}

#[test]
fn the_grids_at_10_and_5_db() {
    for g in GRIDS {
        let bpsk = g == Grid::Map(SymbolMapConstellation::Bpsk);
        for (snr, b42, b63, bb63) in [(10.0, 0.015, 0.06, 0.15), (5.0, 0.03, 0.15, 0.5)] {
            let f = second_windows(g, snr, CumulantsNoise::Power);
            let (_, _, c42, c63) = theory(g);
            let what = format!("{g:?} {snr} dB");
            near(&field(&f, |x| x.c42), c42, b42, &what);
            near(
                &field(&f, |x| x.c63),
                c63,
                if bpsk { bb63 } else { b63 },
                &what,
            );
        }
    }
}

#[test]
fn the_noise_left_in() {
    let f = second_windows(
        Grid::Map(SymbolMapConstellation::Qpsk),
        10.0,
        CumulantsNoise::None,
    );
    let s = 1.0 / (1.0 + noise_power(1.0, 10.0));
    // -(S / (S + s))^2 of the specification.
    near(&field(&f, |x| x.c42), -s * s, 0.02, "QPSK 10 dB, noise none");
    assert!(f.iter().all(|x| x.snr_db.is_none()));
}

#[test]
fn gaussian_noise_has_no_higher_cumulants() {
    let cfg = CumulantsConfig::default();
    let (mut c42, mut c63) = (Vec::new(), Vec::new());
    for seed in 1..=16 {
        let mut x = vec![Complex64::new(0.0, 0.0); 2 * W];
        sdrk_testkit::r#gen::noise(&mut x, &mut Pcg32::new(seed, 7), 0.3);
        let mut b = block(&cfg);
        let mut out = vec![Packet::default(); 4];
        b.process(&to_c32(&x), &mut out).unwrap();
        let f = b.last_figures().unwrap();
        c42.push(f.c42.unwrap());
        c63.push(f.c63.unwrap());
    }
    near(&c42, 0.0, 0.1, "c42 of noise");
    near(&c63, 0.0, 0.1, "c63 of noise");
}

#[test]
fn a_mean_shows_in_dc_db() {
    let cfg = CumulantsConfig::default();
    let mut dc = Vec::new();
    for seed in 1..=16 {
        let x: Vec<C32> = symbols(Grid::Map(SymbolMapConstellation::Qpsk), 2, 30.0, seed)
            .iter()
            .map(|v| C32::new(v.re + 0.1, v.im))
            .collect();
        let mut b = block(&cfg);
        let mut out = vec![Packet::default(); 4];
        b.process(&x, &mut out).unwrap();
        dc.push(b.last_figures().unwrap().dc_db.unwrap());
    }
    near(&dc, -20.0, 0.2, "dc_db");
}

#[test]
fn the_snr_with_the_noise_power() {
    for snr in [5.0, 10.0, 20.0, 30.0] {
        let f = second_windows(
            Grid::Map(SymbolMapConstellation::Qam16),
            snr,
            CumulantsNoise::Power,
        );
        near(&field(&f, |x| x.snr_db), snr, 0.1, &format!("snr {snr} dB"));
    }
}

#[test]
fn the_record_follows_the_figures() {
    let x = symbols(Grid::Map(SymbolMapConstellation::Qpsk), 1, 20.0, 2);
    let cfg = CumulantsConfig {
        noise: CumulantsNoise::Power,
        noise_power: 0.01,
        ..CumulantsConfig::default()
    };
    let mut b = block(&cfg);
    let mut out = vec![Packet::default(); 2];
    b.process(&x, &mut out).unwrap();
    let f = *b.last_figures().unwrap();
    let e = |v: Option<f64>| format!("{:.4e}", v.unwrap());
    let text = format!(
        "{{\"type\":\"cumulants\",\"n\":4096,\"power_dbfs\":{:.1},\"snr_db\":{:.1},\"c20\":{},\"c40\":{},\"c41\":{},\"c42\":{},\"c63\":{},\"dc_db\":{:.1},\"bad\":0}}",
        f.power_dbfs.unwrap(),
        f.snr_db.unwrap(),
        e(f.c20),
        e(f.c40),
        e(f.c41),
        e(f.c42),
        e(f.c63),
        f.dc_db.unwrap()
    );
    assert_eq!(core::str::from_utf8(out[0].data()).unwrap(), text);
    assert!(f.power_dbfs.unwrap().abs() < 0.2);
}

#[test]
fn the_figures_do_not_depend_on_the_level() {
    // The gain follows the level: the normalised figures are those at unit power, the power
    // follows the level.
    let x = symbols(Grid::Map(SymbolMapConstellation::Qam16), 3, 20.0, 5);
    let run = |k: f32| {
        let y: Vec<C32> = x.iter().map(|v| C32::new(v.re * k, v.im * k)).collect();
        let mut b = block(&CumulantsConfig::default());
        let mut out = vec![Packet::default(); 4];
        b.process(&y, &mut out).unwrap();
        *b.last_figures().unwrap()
    };
    let one = run(1.0);
    // Down to a mean power of 1e-24 (a power below 1e-30 keeps the gain 1); the power in dB
    // is floored at -200.
    for k in [1e-12f32, 1e-6, 1e6, 1e12] {
        let f = run(k);
        for (a, b) in [(f.c42, one.c42), (f.c63, one.c63), (f.c40, one.c40)] {
            assert!((a.unwrap() - b.unwrap()).abs() < 1e-4, "{k}: {f:?} {one:?}");
        }
        let want = (one.power_dbfs.unwrap() + 20.0 * f64::from(k).log10()).max(-200.0);
        assert!((f.power_dbfs.unwrap() - want).abs() < 0.01, "{k}: {f:?}");
    }
}

#[test]
fn extremes() {
    let cfg = CumulantsConfig {
        window: 64,
        ..CumulantsConfig::default()
    };
    let mut out = vec![Packet::default(); 8];
    // Silence: null figures, no panic.
    let mut b = block(&cfg);
    b.process(&[C32::default(); 64], &mut out).unwrap();
    let f = *b.last_figures().unwrap();
    assert_eq!((f.power_dbfs, f.c42, f.c63, f.dc_db), (None, None, None, None));
    assert_eq!(f.bad, 0);
    // Full scale: valid.
    let x = symbols(Grid::Map(SymbolMapConstellation::Qpsk), 1, 30.0, 1);
    let peak = x.iter().map(|v| v.re.abs().max(v.im.abs())).fold(0.0, f32::max);
    let full: Vec<C32> = x[..192]
        .iter()
        .map(|v| C32::new(v.re / peak, v.im / peak))
        .collect();
    let mut b = block(&cfg);
    b.process(&full, &mut out).unwrap();
    assert!((b.last_figures().unwrap().c42.unwrap() + 1.0).abs() < 0.2);
    // NaN, infinities and an overflow of p^3: the window bad, the next one valid again.
    for bad in [
        C32::new(f32::NAN, 0.0),
        C32::new(0.0, f32::INFINITY),
        C32::new(f32::NEG_INFINITY, 1.0),
        C32::new(1e13, 0.0),
    ] {
        let mut y = full.clone();
        y[70] = bad;
        let mut b = block(&cfg);
        let p = b.process(&y, &mut out).unwrap();
        assert_eq!(p.produced, 3);
        let r = records(&out[..3]);
        assert_eq!(r[1].1["bad"], 1, "{bad:?}");
        assert!(r[1].1["c42"].is_null() && r[1].1["power_dbfs"].is_null());
        assert!(r[1].1["snr_db"].is_null() && r[1].1["dc_db"].is_null());
        assert!(r[2].1["c42"].is_number(), "{bad:?}: {:?}", r[2]);
        assert_eq!(r[2].1["bad"], 0);
    }
    // An empty capture: no record.
    let mut b = block(&cfg);
    assert_eq!(b.process(&[], &mut out).unwrap().produced, 0);
    assert!(b.last_figures().is_none());
    // A full output: the record waits, no input taken.
    let mut b = block(&cfg);
    let p = b.process(&full, &mut []).unwrap();
    assert_eq!((p.consumed, p.produced), (64, 0));
    let p = b.process(&full[64..], &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (128, 3));
}

#[test]
fn records_do_not_depend_on_the_chunks() {
    let cfg = CumulantsConfig {
        window: 1500,
        ..CumulantsConfig::default()
    };
    let x = symbols(Grid::Map(SymbolMapConstellation::Qam16), 2, 20.0, 9);
    let mut b = block(&cfg);
    let want = run_packets(
        &mut b,
        &x,
        &mut core::iter::repeat(x.len()),
        &mut core::iter::repeat(8),
    );
    assert_eq!(want.len(), 5);
    for plan in twenty_plans(3) {
        let mut b = block(&cfg);
        let room = ChunkPlan::new(plan.seed() + 1, 3);
        let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
        assert_eq!(got, want, "{plan:?}");
    }
}

#[test]
fn a_reset_at_a_gap_starts_the_grid_again() {
    let cfg = CumulantsConfig {
        window: 1000,
        ..CumulantsConfig::default()
    };
    let x = symbols(Grid::Map(SymbolMapConstellation::Qpsk), 2, 20.0, 4);
    let mut b = block(&cfg);
    let mut out = vec![Packet::default(); 8];
    assert_eq!(b.process(&x[..1500], &mut out).unwrap().produced, 1);
    b.reset();
    let p = b.process(&x[1500..], &mut out).unwrap();
    let mut fresh = block(&cfg);
    let mut want = vec![Packet::default(); 8];
    let q = fresh.process(&x[1500..], &mut want).unwrap();
    assert_eq!(p, q);
    assert_eq!(out[..p.produced], want[..q.produced]);
}

#[test]
fn the_configuration_is_checked() {
    let ok = CumulantsConfig::default();
    assert!(ok.validate(false).is_ok());
    let bad = |c: CumulantsConfig| c.validate(false).is_err();
    assert!(bad(CumulantsConfig { window: 63, ..ok }));
    assert!(!bad(CumulantsConfig { window: 64, ..ok }));
    assert!(!bad(CumulantsConfig {
        window: 1 << 20,
        ..ok
    }));
    assert!(bad(CumulantsConfig {
        window: (1 << 20) + 1,
        ..ok
    }));
    assert!(bad(CumulantsConfig {
        noise_power: -1.0,
        ..ok
    }));
    assert!(bad(CumulantsConfig {
        noise_power: 2e12,
        ..ok
    }));
    assert!(bad(CumulantsConfig {
        group_lanes: 65_537,
        ..ok
    }));
    assert!(bad(CumulantsConfig {
        min_lane_db: 61.0,
        ..ok
    }));
    let inactive = CumulantsConfig {
        noise: CumulantsNoise::InactiveLanes,
        ..ok
    };
    assert!(bad(inactive) && inactive.validate(true).is_ok());
    assert!(CumulantsBlock::new(&inactive, rate(), &mut VecStorage).is_err());
    assert!(CumulantsBlock::new(&ok, Rate::hz(1 << 33).unwrap(), &mut VecStorage).is_err());
    let mut c = ok;
    c.set("noise", ParamValue::Choice(1)).unwrap();
    c.set("noise_power", ParamValue::F64(0.5)).unwrap();
    assert_eq!((c.noise, c.noise_power), (CumulantsNoise::Power, 0.5));
    assert_eq!(c.get("noise").unwrap(), ParamValue::Choice(1));
    assert!(matches!(
        c.set("nope", ParamValue::I64(1)),
        Err(Error::UnknownParameter)
    ));
    // At run time: inactive_lanes refused on a stream, taken on lanes.
    let mut b = block(&ok);
    assert!(b.set_param("noise", ParamValue::Choice(2)).is_err());
    b.set_param("noise", ParamValue::Choice(1)).unwrap();
    assert!(b.set_param("window", ParamValue::I64(128)).is_err());
    let mut l = CumulantsLanesBlock::new(&ok, 4, &mut VecStorage).unwrap();
    l.set_param("noise", ParamValue::Choice(2)).unwrap();
    assert_eq!(l.param("noise").unwrap(), ParamValue::Choice(2));
    assert!(CumulantsLanesBlock::new(&ok, 0, &mut VecStorage).is_err());
    assert!(CumulantsLanesBlock::new(&ok, 65_537, &mut VecStorage).is_err());
}

#[test]
fn storage_is_exact() {
    let c = CumulantsConfig::default();
    let bytes = CumulantsBlock::<sdrk_blocks::ArenaStorage<'_>>::storage_bytes(&c, rate()).unwrap();
    assert!((384..384 + 16).contains(&bytes), "{bytes}");
    common::check_exact_storage(bytes, |s| CumulantsBlock::new(&c, rate(), s).map(|_| ()));
    let bytes =
        CumulantsLanesBlock::<sdrk_blocks::ArenaStorage<'_>>::storage_bytes(&c, 2048).unwrap();
    assert!((100 * 2048..100 * 2048 + 32).contains(&bytes), "{bytes}");
    common::check_exact_storage(bytes, |s| CumulantsLanesBlock::new(&c, 2048, s).map(|_| ()));
}

// ------------------------------------------------------------------ lanes

const WL: usize = 64;
const WLANE: usize = 256;

/// `steps` steps of `WL` lanes, lane `l` of the grid `grid(l)` with its own gain and phase and
/// white noise of power 0.01 in every lane (the noise behind `fft`); the lanes of `noise` carry
/// the noise alone. The gains are drawn from 0.5 to 2 and scaled per group of 32 so that the
/// mean signal power of the group is 1: 20 dB over the noise.
fn lanes(
    steps: usize,
    noise: &[usize],
    grid: impl Fn(usize) -> SymbolMapConstellation,
    seed: u64,
) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 21);
    let mut gains: Vec<(f64, f64)> = (0..WL)
        .map(|_| {
            let g = 0.5 + 1.5 * rng.next_f64();
            (g, std::f64::consts::TAU * rng.next_f64())
        })
        .collect();
    for group in gains.chunks_mut(32).enumerate().map(|(i, g)| (i * 32, g)) {
        let (first, g) = group;
        let active: Vec<usize> = (0..g.len()).filter(|i| !noise.contains(&(first + i))).collect();
        let p = active.iter().map(|&i| g[i].0 * g[i].0).sum::<f64>() / active.len().max(1) as f64;
        for v in g.iter_mut() {
            v.0 /= p.sqrt();
        }
    }
    let mut data = vec![Complex64::new(0.0, 0.0); steps * WL];
    for (l, &(gain, phase)) in gains.iter().enumerate() {
        let x = if noise.contains(&l) {
            vec![Complex64::new(0.0, 0.0); steps]
        } else {
            let points = map_points(grid(l), steps, seed * 100 + l as u64);
            channel(&points, polar(gain, phase), f64::INFINITY, 0)
        };
        let mut lane = Vec::with_capacity(steps);
        Awgn::new(0.005f64.sqrt(), seed * 1000 + l as u64)
            .unwrap()
            .process(&x, &mut lane);
        for (s, v) in lane.into_iter().enumerate() {
            data[s * WL + l] = v;
        }
    }
    to_c32(&data)
}

/// The group figures of every window, run in calls of one window each.
fn group_windows(
    cfg: &CumulantsConfig,
    data: &[C32],
    width: usize,
) -> Vec<Vec<CumulantGroupFigures>> {
    let mut b = CumulantsLanesBlock::new(cfg, width, &mut VecStorage).unwrap();
    let tags = vec![0u32; data.len() / width];
    let mut out = vec![Packet::default(); 2 + 2 * width];
    let mut figs = Vec::new();
    for chunk in data.chunks(cfg.window * width) {
        let n = chunk.len() / width;
        let p = b
            .process(LanesRef::new(chunk, &tags[..n], width).unwrap(), &mut out)
            .unwrap();
        assert_eq!(p.consumed, n);
        if n == cfg.window {
            let per = if cfg.group_lanes == 0 {
                width
            } else {
                cfg.group_lanes
            };
            figs.push(
                (0..width.div_ceil(per))
                    .map(|g| b.group_figures(g).unwrap())
                    .collect(),
            );
        }
    }
    figs
}

fn lanes_cfg(noise: CumulantsNoise) -> CumulantsConfig {
    CumulantsConfig {
        window: WLANE,
        noise,
        noise_power: noise_power(1.0, 20.0),
        group_lanes: 32,
        ..CumulantsConfig::default()
    }
}

/// The group figures over seeds 1 ..= 16, the second window of each.
fn groups_over_seeds(
    cfg: &CumulantsConfig,
    noise: &[usize],
    grid: impl Fn(usize) -> SymbolMapConstellation + Copy,
) -> Vec<CumulantGroupFigures> {
    (1..=16)
        .flat_map(|seed| {
            let data = lanes(2 * WLANE, noise, grid, seed);
            group_windows(cfg, &data, WL).pop().unwrap()
        })
        .collect()
}

#[test]
fn lanes_with_their_own_gains_and_phases() {
    let qam = |_| SymbolMapConstellation::Qam16;
    let g = groups_over_seeds(&lanes_cfg(CumulantsNoise::Power), &[], qam);
    for x in &g {
        assert_eq!((x.lanes, x.active, x.bad), (32, 32, 0), "{x:?}");
    }
    let get = |f: fn(&CumulantGroupFigures) -> Option<f64>| -> Vec<f64> {
        g.iter().map(|x| f(x).unwrap()).collect()
    };
    eprintln!("c42 {:?}\nc63 {:?}\nsnr {:?}", get(|x| x.c42), get(|x| x.c63), get(|x| x.snr_db));
    near(&get(|x| x.c42), -0.70, 0.02, "c42");
    near(&get(|x| x.c63), 2.19, 0.08, "c63");
    near(&get(|x| x.snr_db), 20.0, 0.3, "snr_db");
}

#[test]
fn lanes_with_the_inactive_lanes_as_the_noise() {
    let qam = |_| SymbolMapConstellation::Qam16;
    let noise: Vec<usize> = (28..36).collect();
    let g = groups_over_seeds(&lanes_cfg(CumulantsNoise::InactiveLanes), &noise, qam);
    for x in &g {
        assert_eq!(x.active, 28, "{x:?}");
    }
    let get = |f: fn(&CumulantGroupFigures) -> Option<f64>| -> Vec<f64> {
        g.iter().map(|x| f(x).unwrap()).collect()
    };
    near(&get(|x| x.snr_db), 20.0, 0.3, "snr_db");
    near(&get(|x| x.c42), -0.70, 0.02, "c42");
    near(&get(|x| x.c63), 2.19, 0.08, "c63");
}

#[test]
fn mixed_groups_show_in_c42_std() {
    // 20 dB per lane (the noise follows the gain of the lane): the noise left in biases every
    // lane alike, so the spread of c42 is that of the grids.
    let mixed = |l: usize| {
        if l < 32 {
            SymbolMapConstellation::Qpsk
        } else {
            SymbolMapConstellation::Qam16
        }
    };
    let lane_snr = |cfg: &CumulantsConfig| -> Vec<CumulantGroupFigures> {
        (1..=16)
            .flat_map(|seed| {
                let mut rng = Pcg32::new(seed, 21);
                let mut data = vec![Complex64::new(0.0, 0.0); 2 * WLANE * WL];
                for l in 0..WL {
                    let gain = 0.5 + 1.5 * rng.next_f64();
                    let phase = std::f64::consts::TAU * rng.next_f64();
                    let p = map_points(mixed(l), 2 * WLANE, seed * 100 + l as u64);
                    let lane = channel(&p, polar(gain, phase), 20.0, seed * 1000 + l as u64);
                    for (s, v) in lane.into_iter().enumerate() {
                        data[s * WL + l] = v;
                    }
                }
                group_windows(cfg, &to_c32(&data), WL).pop().unwrap()
            })
            .collect()
    };
    let one = CumulantsConfig {
        group_lanes: 0,
        ..lanes_cfg(CumulantsNoise::None)
    };
    for x in lane_snr(&one) {
        assert!(x.c42_std.unwrap() > 0.1, "{x:?}");
    }
    let stds: Vec<f64> = lane_snr(&lanes_cfg(CumulantsNoise::None))
        .iter()
        .map(|x| x.c42_std.unwrap())
        .collect();
    below(&stds, 0.03, "c42_std of one grid");
}

#[test]
fn the_lane_records_are_the_stream_block_per_lane() {
    let noise: Vec<usize> = (28..36).collect();
    let data = lanes(3 * WLANE, &noise, |_| SymbolMapConstellation::Qam16, 3);
    let cf = CumulantsConfig {
        lane_records: true,
        ..lanes_cfg(CumulantsNoise::Power)
    };
    let mut b = CumulantsLanesBlock::new(&cf, WL, &mut VecStorage).unwrap();
    let tags = vec![0u32; data.len() / WL];
    let mut all = Vec::new();
    let mut out = vec![Packet::default(); 2 + WL];
    for (chunk, t) in data.chunks(WLANE * WL).zip(tags.chunks(WLANE)) {
        let p = b
            .process(LanesRef::new(chunk, t, WL).unwrap(), &mut out)
            .unwrap();
        all.extend_from_slice(&out[..p.produced]);
    }
    let recs = records(&all);
    // Three windows: per group its record and its 28 active lanes.
    assert_eq!(recs.len(), 3 * (2 + 56));
    assert_eq!(recs[0].1["type"], "cumulant_group");
    assert_eq!((recs[0].1["active"].as_u64(), recs[0].0), (Some(28), 0));
    assert_eq!(recs[1].1["type"], "cumulant_lane");
    assert_eq!(recs[29].1["group"], 1);
    assert_eq!(recs[30].1["lane"], 36);
    assert_eq!(recs[58].0, WLANE as u64);
    for l in (0..WL).filter(|l| !noise.contains(l)) {
        let lane: Vec<C32> = data.iter().skip(l).step_by(WL).copied().collect();
        let mut s = block(&cf);
        let mut out = vec![Packet::default(); 4];
        assert_eq!(s.process(&lane, &mut out).unwrap().produced, 3);
        let want = s.last_figures().unwrap();
        let got = b.lane_figures(l).unwrap();
        // The lane sums are f64 per lane, the stream sums f32 lanes folded every 1024 values:
        // the figures agree to the rounding of f32.
        for (a, w) in [
            (got.c20, want.c20),
            (got.c40, want.c40),
            (got.c42, want.c42),
            (got.c63, want.c63),
        ] {
            let (a, w) = (a.unwrap(), w.unwrap());
            assert!((a - w).abs() <= 2e-5 * w.abs().max(1e-3), "lane {l}: {got:?} {want:?}");
        }
        assert!((got.power_dbfs.unwrap() - want.power_dbfs.unwrap()).abs() <= 1e-4);
        assert_eq!(got.bad, want.bad);
        assert!(b.lane_active(l));
    }
    assert!(!b.lane_active(30));
}

#[test]
fn lanes_records_do_not_depend_on_the_chunks() {
    let width = 5;
    let mut rng = Pcg32::new(31, 1);
    let steps = 100 * 3 + 13;
    let data: Vec<C32> = (0..steps * width)
        .map(|i| {
            let s = |b: bool| if b { 0.3 } else { -0.3 };
            let n = 0.01 * (rng.next_f64() - 0.5) as f32;
            C32::new(s(i % 3 == 0) + n, s((i * 7) % 5 < 2) - n)
        })
        .collect();
    let tags = vec![0u32; steps];
    let cf = CumulantsConfig {
        window: 100,
        group_lanes: 2,
        lane_records: true,
        noise: CumulantsNoise::InactiveLanes,
        ..CumulantsConfig::default()
    };
    let run = |plan: &mut dyn Iterator<Item = usize>, room: &mut dyn Iterator<Item = usize>| {
        let mut b = CumulantsLanesBlock::new(&cf, width, &mut VecStorage).unwrap();
        let mut out = Vec::new();
        let mut pos = 0;
        loop {
            let n = if pos < steps {
                plan.next().unwrap().min(steps - pos)
            } else {
                0
            };
            let mut buf = vec![Packet::default(); room.next().unwrap().max(1)];
            let x = LanesRef::new(
                &data[pos * width..(pos + n) * width],
                &tags[pos..pos + n],
                width,
            )
            .unwrap();
            let p = b.process(x, &mut buf).unwrap();
            out.extend_from_slice(&buf[..p.produced]);
            pos += p.consumed;
            if pos == steps && n == 0 && p.produced == 0 {
                break;
            }
        }
        out
    };
    let want = run(&mut std::iter::repeat(steps), &mut std::iter::repeat(64));
    assert_eq!(want.len(), 3 * (3 + 5));
    for (i, plan) in twenty_plans(8).into_iter().enumerate() {
        let room = ChunkPlan::new(plan.seed() + 1, 4);
        assert_eq!(run(&mut plan.sizes(), &mut room.sizes()), want, "plan {i}");
    }
}

#[test]
fn lanes_extremes() {
    let cf = CumulantsConfig {
        window: 64,
        lane_records: true,
        group_lanes: 0,
        ..CumulantsConfig::default()
    };
    let width = 4;
    let mut data = vec![C32::default(); 3 * 64 * width];
    let p1 = to_c32(&channel(
        &map_points(SymbolMapConstellation::Qpsk, 192, 41),
        Complex64::new(0.5, 0.0),
        25.0,
        41,
    ));
    let p2 = to_c32(&channel(
        &map_points(SymbolMapConstellation::Qpsk, 192, 42),
        Complex64::new(0.5, 0.0),
        25.0,
        42,
    ));
    for s in 0..192 {
        data[s * width + 1] = p1[s];
        data[s * width + 2] = p2[s];
    }
    data[70 * width + 2] = C32::new(f32::NAN, 0.0);
    let f = group_windows(&cf, &data, width);
    assert_eq!(f.len(), 3);
    assert_eq!((f[1][0].active, f[1][0].bad), (1, 1));
    assert_eq!((f[2][0].active, f[2][0].bad), (2, 0));
    assert!(f[2][0].c42.is_some());
    // Silence everywhere: no active lane, null group figures.
    let f = group_windows(&cf, &vec![C32::default(); 64 * width], width);
    let g = f[0][0];
    assert_eq!(g.active, 0);
    assert_eq!((g.power_dbfs, g.c42, g.c42_std, g.snr_db), (None, None, None, None));
    // A mismatched width is refused.
    let mut b = CumulantsLanesBlock::new(&cf, width, &mut VecStorage).unwrap();
    let tags = [0u32; 2];
    let mut out = [Packet::default(); 4];
    assert!(
        b.process(LanesRef::new(&data[..6], &tags, 3).unwrap(), &mut out)
            .is_err()
    );
    // A full output: the records wait, no step taken.
    let mut b = CumulantsLanesBlock::new(&cf, width, &mut VecStorage).unwrap();
    let steps = 128;
    let tags = vec![0u32; steps];
    let x = LanesRef::new(&data[..steps * width], &tags, width).unwrap();
    let p = b.process(x, &mut out[..1]).unwrap();
    assert_eq!((p.consumed, p.produced), (64, 1));
    let x = LanesRef::new(&data[64 * width..steps * width], &tags[64..], width).unwrap();
    let p = b.process(x, &mut out).unwrap();
    // The two lane records of the first window, then the second window: its group and lane 1
    // (lane 2 bad).
    assert_eq!((p.consumed, p.produced), (64, 4));
}

const OFDM_ACTIVE: [sdrk_blocks::CarrierRange; 1] = [sdrk_blocks::CarrierRange {
    first: -100,
    last: 100,
}];

/// QPSK carriers of `ofdm_mod` (`N` 256, guard 32, 200 carriers without DC) with noise for
/// 25 dB per carrier, cut by `to_lanes` with `window_offset` -8 (each carrier turned by a
/// constant phase) and transformed by `fft`: the lanes of `steps` steps.
fn ofdm_lanes(steps: usize, seed: u64) -> (Vec<C32>, Vec<u32>) {
    use sdrk_blocks::{
        FftBlock, FftConfig, FromLanesConfig, LanesMut, OfdmModBlock, OfdmModConfig,
        OfdmModulation, SubcarrierMapConfig, SymbolMapConfig, ToLanesBlock, ToLanesConfig,
    };
    let n = 256;
    let cfg = OfdmModConfig {
        symbol_map: SymbolMapConfig {
            constellation: SymbolMapConstellation::Qpsk,
            ..SymbolMapConfig::default()
        },
        subcarrier_map: SubcarrierMapConfig {
            active: &OFDM_ACTIVE,
            skip_dc: true,
            ..SubcarrierMapConfig::default()
        },
        modulation: OfdmModulation::Coherent,
        from_lanes: FromLanesConfig {
            fft_size: n,
            guard_len: 32,
            ..FromLanesConfig::default()
        },
        ..OfdmModConfig::default()
    };
    let mut m = OfdmModBlock::new(&cfg, rate(), &mut VecStorage).unwrap();
    let mut rng = Pcg32::new(seed, 5);
    let bits: Vec<f32> = (0..(steps + 2) * 400)
        .map(|_| if rng.next_u32() & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    let x = to_c64(&common::run_block(&mut m, &bits, None));
    // Per carrier: the power of a sample times N over the 200 carriers, against the noise power
    // of a sample (both per bin of a unitary transform).
    let p = x.iter().map(Complex64::norm_sqr).sum::<f64>() / x.len() as f64;
    let sigma = (p * n as f64 / 200.0 / 10f64.powf(2.5) / 2.0).sqrt();
    let mut y = Vec::new();
    Awgn::new(sigma, seed).unwrap().process(&x, &mut y);
    let y = to_c32(&y);
    let cut = ToLanesConfig {
        fft_size: n,
        guard_len: 32,
        window_offset: -8,
        ..ToLanesConfig::default()
    };
    let mut a = vec![C32::default(); (steps + 2) * n];
    let mut a_tags = vec![0u32; steps + 2];
    let p = ToLanesBlock::new(&cut, &mut VecStorage)
        .unwrap()
        .process(&y, LanesMut::new(&mut a, &mut a_tags, n).unwrap())
        .unwrap();
    assert!(p.produced >= steps);
    let mut b = vec![C32::default(); steps * n];
    let mut b_tags = vec![0u32; steps];
    FftBlock::new(&FftConfig::default(), n, &mut VecStorage)
        .unwrap()
        .process(
            LanesRef::new(&a[..steps * n], &a_tags[..steps], n).unwrap(),
            LanesMut::new(&mut b, &mut b_tags, n).unwrap(),
        )
        .unwrap();
    (b, b_tags)
}

#[test]
fn ofdm_behind_to_lanes_and_fft() {
    let cf = CumulantsConfig {
        window: WLANE,
        noise: CumulantsNoise::InactiveLanes,
        ..CumulantsConfig::default()
    };
    let (mut c42, mut c63) = (Vec::new(), Vec::new());
    for seed in 1..=16 {
        let (data, _) = ofdm_lanes(2 * WLANE, seed);
        let g = group_windows(&cf, &data, 256).pop().unwrap()[0];
        assert_eq!((g.lanes, g.active), (256, 200), "{g:?}");
        c42.push(g.c42.unwrap());
        c63.push(g.c63.unwrap());
    }
    near(&c42, -1.0, 0.02, "c42");
    near(&c63, 4.0, 0.1, "c63");
}
