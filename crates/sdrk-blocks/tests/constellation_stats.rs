//! The blocks `ConstellationStatsBlock` and `ConstellationStatsLanesBlock` (the tests of the
//! specification): every grid at its reliable level plus 2 dB and at 30 dB, a reading below the
//! reliable level, phase noise, a residual frequency, the clusters of an offset grid, the blind
//! phase; on lanes per-lane gains and phases, inactive lanes, the lane records against the
//! stream block, OFDM behind `to_lanes` and `fft`; the records, the extremes, the chunk
//! invariance with 20 plans of input and output room and the checks of the configuration.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::large_stack_frames
)]

mod common;

use common::{VecStorage, map_points, records, run_packets, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    Block, ClusterFigures, ConstellationFigures, ConstellationStatsBlock, ConstellationStatsConfig,
    ConstellationStatsLanesBlock, Error, GroupFigures, LanesRef, Packet, ParamValue,
    SymbolMapConstellation,
};
use sdrk_kernels::{C32, Rate};
use sdrk_testkit::impair::{Awgn, Impairment, PhaseNoise};
use sdrk_testkit::{ChunkPlan, Pcg32};

/// The seeds of the signals, 1 to 16 unless a case states others.
const SEEDS: std::ops::RangeInclusive<u64> = 1..=16;
const W: usize = 1024;

/// The grids, their reliable levels `T` in dB.
const GRIDS: [(SymbolMapConstellation, f64); 7] = [
    (SymbolMapConstellation::Bpsk, 8.0),
    (SymbolMapConstellation::Qpsk, 11.0),
    (SymbolMapConstellation::Psk8, 16.0),
    (SymbolMapConstellation::Qam16, 18.0),
    (SymbolMapConstellation::Qam64, 24.0),
    (SymbolMapConstellation::Qam256, 30.0),
    (SymbolMapConstellation::Qam1024, 36.0),
];

/// `r exp(j phi)`.
fn polar(r: f64, phi: f64) -> Complex64 {
    Complex64::new(r * phi.cos(), r * phi.sin())
}

fn rate() -> Rate {
    Rate::hz(10_000).unwrap()
}

fn cfg(c: SymbolMapConstellation, window: usize) -> ConstellationStatsConfig {
    ConstellationStatsConfig {
        constellation: c,
        window,
        ..ConstellationStatsConfig::default()
    }
}

fn block(cfg: &ConstellationStatsConfig) -> ConstellationStatsBlock<VecStorage> {
    ConstellationStatsBlock::new(cfg, rate(), &mut VecStorage).unwrap()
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

/// The points times `gain` with complex Gaussian noise for the Es/N0 `snr_db` (none for
/// infinity).
fn channel(points: &[C32], gain: Complex64, snr_db: f64, seed: u64) -> Vec<Complex64> {
    let x: Vec<Complex64> = to_c64(points).iter().map(|v| v * gain).collect();
    if !snr_db.is_finite() {
        return x;
    }
    let sigma = (gain.norm_sqr() / (2.0 * 10f64.powf(snr_db / 10.0))).sqrt();
    let mut y = Vec::with_capacity(x.len());
    Awgn::new(sigma, seed).unwrap().process(&x, &mut y);
    y
}

/// The summary figures and the cluster figures of every window after the first, run in calls
/// of one window each.
fn windows(
    cfg: &ConstellationStatsConfig,
    x: &[C32],
) -> Vec<(ConstellationFigures, Vec<ClusterFigures>)> {
    let mut b = block(cfg);
    let mut out = vec![Packet::default(); 65];
    let mut figs = Vec::new();
    for (i, chunk) in x.chunks(cfg.window).enumerate() {
        let p = b.process(chunk, &mut out).unwrap();
        assert_eq!(p.consumed, chunk.len());
        if chunk.len() == cfg.window && i > 0 {
            let f = *b.last_figures().unwrap();
            assert_eq!(p.produced, 1 + f.clusters as usize);
            assert_eq!(f.index, (i * cfg.window) as u64);
            let c = (0..f.clusters as usize)
                .map(|k| b.cluster_figures(k).unwrap())
                .collect();
            figs.push((f, c));
        } else {
            assert_eq!(p.produced, 0);
        }
    }
    figs
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = v.collect();
    v.iter().sum::<f64>() / v.len() as f64
}

/// The windows from the second record on: the mean MER within 0.15 dB of `snr` and every
/// window within 0.5 dB or four times its spread, the EVM from the MER, the mean level within 0.05 dB of `level_db` and
/// the mean drift within 0.2 degrees of 0, reliable. The level and the drift of one window
/// spread with the noise of a window (the drift with that of two, the window and the one
/// before whose fit gave the gain): `sigma = sqrt(N0 / (2 W))` in the gain per component at the
/// Es/N0 `snr`; every window within four of it.
fn check_mer(
    f: &[(ConstellationFigures, Vec<ClusterFigures>)],
    snr: f64,
    level_db: f64,
    what: &str,
) {
    let f: Vec<&ConstellationFigures> = f.iter().skip(1).map(|(f, _)| f).collect();
    assert_eq!(f.len(), 20, "{what}");
    let m = mean(f.iter().map(|f| f.mer_db.unwrap()));
    assert!((m - snr).abs() <= 0.15, "{what}: mean MER {m}");
    let level = mean(f.iter().map(|f| f.level_dbfs.unwrap()));
    assert!(
        (level - level_db).abs() <= 0.05,
        "{what}: mean level {level}"
    );
    let drift = mean(f.iter().map(|f| f.drift_deg.unwrap()));
    assert!(drift.abs() <= 0.2, "{what}: mean drift {drift}");
    let sigma = (10f64.powf(-snr / 10.0) / (2.0 * f[0].n as f64)).sqrt();
    // The MER of one window spreads by `10 log10(e) / sqrt(W)` dB (0.136 dB at 1024): the bound
    // of 0.5 dB is 3.7 of it, and at seeds 1 to 16 one window of qam256 reads 0.51 dB high.
    let mer_sd = 10.0 * std::f64::consts::LOG10_E / (f[0].n as f64).sqrt();
    for (i, f) in f.iter().enumerate() {
        let mer = f.mer_db.unwrap();
        assert!(
            (mer - snr).abs() <= 0.5f64.max(4.0 * mer_sd),
            "{what} window {i}: {f:?}"
        );
        let evm = 100.0 * 10f64.powf(-mer / 20.0);
        assert!(
            (f.evm_pct.unwrap() / evm - 1.0).abs() <= 0.005,
            "{what}: {f:?}"
        );
        let level_sd = 20.0 * (1.0 + sigma).log10();
        assert!(
            (f.level_dbfs.unwrap() - level_db).abs() <= 4.0 * level_sd,
            "{what}: {f:?}"
        );
        let drift_sd = (2.0f64.sqrt() * sigma).to_degrees();
        assert!(
            f.drift_deg.unwrap().abs() <= 4.0 * drift_sd,
            "{what}: {f:?}"
        );
        assert!(f.reliable, "{what}: {f:?}");
        assert_eq!(f.bad, 0);
    }
}

#[test]
fn every_grid_at_its_level_and_at_30_db() {
    for (c, t) in GRIDS {
        // 30 dB is below `T + 2` for qam256 and qam1024: their row is the one at `T + 2`.
        for (snr, seed) in [t + 2.0, 30.0]
            .into_iter()
            .flat_map(|s| SEEDS.map(move |k| (s, k)))
        {
            if snr < t + 2.0 {
                continue;
            }
            let points = map_points(c, 22 * W, seed);
            let x = to_c32(&channel(&points, Complex64::new(0.3, 0.0), snr, seed));
            let f = windows(&cfg(c, W), &x);
            check_mer(
                &f,
                snr,
                20.0 * 0.3f64.log10(),
                &format!("{c:?} {snr} dB seed {seed}"),
            );
        }
    }
}

#[test]
fn below_the_reliable_level() {
    let c = SymbolMapConstellation::Qam64;
    for seed in SEEDS {
        let x = to_c32(&channel(
            &map_points(c, 8 * W, seed),
            Complex64::new(0.3, 0.0),
            15.0,
            seed,
        ));
        for (f, clusters) in windows(&cfg(c, W), &x) {
            assert!(!f.reliable, "{f:?}");
            assert!(f.mer_db.unwrap() > 15.0, "{f:?}");
            assert_eq!(f.phase_noise_deg, None);
            assert_eq!(f.clusters, 0);
            assert_eq!(clusters, []);
        }
    }
}

#[test]
fn phase_noise() {
    let w = 4096;
    for (seed, c) in [SymbolMapConstellation::Qpsk, SymbolMapConstellation::Qam16]
        .into_iter()
        .flat_map(|c| SEEDS.map(move |k| (k, c)))
    {
        let points = map_points(c, 6 * w, seed);
        for sigma in [0.0, 1.0, 3.0] {
            let x = channel(&points, Complex64::new(0.3, 0.0), 30.0, seed);
            let mut y = Vec::new();
            PhaseNoise::new(sigma, seed).unwrap().process(&x, &mut y);
            let f = windows(&cfg(c, w), &to_c32(&y));
            for (f, _) in f.iter().skip(1) {
                let pn = f.phase_noise_deg.unwrap();
                if sigma == 0.0 {
                    assert!(pn <= 0.5, "{c:?} seed {seed}: {f:?}");
                } else {
                    assert!(
                        (pn - sigma).abs() <= 0.15,
                        "{c:?} {sigma} deg seed {seed}: {f:?}"
                    );
                }
            }
        }
    }
}

/// The mean drift of the windows of a seed within 0.1 degrees of `360 f W` (3.69), every window
/// within four times the spread of the drift of one window, the noise of two windows
/// (`sqrt(2) sqrt(N0 / (2 W))` rad at 30 dB, 0.057 degrees): at seeds 1 to 16 one window's
/// drift spreads over 0.1 degrees.
#[test]
fn a_residual_frequency_drifts() {
    let c = SymbolMapConstellation::Qam16;
    let drift_sd = (2.0 * 1e-3 / (2.0 * W as f64)).sqrt().to_degrees();
    for seed in SEEDS {
        let points = map_points(c, 12 * W, seed);
        let x = channel(&points, Complex64::new(0.3, 0.0), 30.0, seed);
        let y: Vec<Complex64> = x
            .iter()
            .enumerate()
            .map(|(n, v)| v * polar(1.0, std::f64::consts::TAU * 1e-5 * n as f64))
            .collect();
        let f = windows(&cfg(c, W), &to_c32(&y));
        let drift = mean(f.iter().skip(1).map(|(f, _)| f.drift_deg.unwrap()));
        assert!(
            (drift - 3.69).abs() <= 0.1,
            "seed {seed}: mean drift {drift}"
        );
        for (f, _) in f.iter().skip(1) {
            assert!(
                (f.drift_deg.unwrap() - 3.69).abs() <= 4.0 * drift_sd,
                "seed {seed}: {f:?}"
            );
            assert!(f.reliable);
        }
    }
}

/// A window of 4096 symbols: a cluster of 256 symbols has the spread `0.0316 / sqrt(2 256)`
/// in its centre per component, so that the bound of 0.005 is 3.6 of it (1.8 in a window of
/// 1024). The spread of a cluster spreads by `1 / sqrt(4 count)` of itself (3.1 % at 256
/// symbols), so that at seeds 1 to 16 the bound of 10 % holds for the mean over the clusters
/// of a record, every cluster within four times that spread.
#[test]
fn the_clusters_of_an_offset_grid() {
    let c = SymbolMapConstellation::Qam16;
    let w = 4096;
    for seed in SEEDS {
        let points = map_points(c, 6 * w, seed);
        let x: Vec<Complex64> = channel(&points, Complex64::new(1.0, 0.0), 30.0, seed)
            .iter()
            .map(|v| v + 0.02)
            .collect();
        let f = windows(&cfg(c, w), &to_c32(&x));
        for (f, clusters) in &f {
            assert!(f.reliable);
            assert_eq!(f.clusters, 16);
            assert_eq!(clusters.len(), 16);
            let count: u64 = clusters.iter().map(|k| k.count).sum();
            assert_eq!(count, w as u64);
            let spread = mean(clusters.iter().map(|k| k.spread.unwrap()));
            assert!(
                (spread / 0.0316 - 1.0).abs() <= 0.1,
                "seed {seed}: {spread}"
            );
            for (k, cl) in clusters.iter().enumerate() {
                assert_eq!(cl.k, k as u32);
                assert!(
                    (cl.di.unwrap() - 0.02).abs() <= 0.005,
                    "seed {seed}: {cl:?}"
                );
                assert!(cl.dq.unwrap().abs() <= 0.005, "seed {seed}: {cl:?}");
                let sd = 1.0 / (4.0 * cl.count as f64).sqrt();
                assert!(
                    (cl.spread.unwrap() / 0.0316 - 1.0).abs() <= 4.0 * sd,
                    "seed {seed}: {cl:?}"
                );
            }
        }
    }
}

#[test]
fn the_cluster_index_is_the_point() {
    // Each point of the grid alone decides to its own cluster, in the order of k.
    for (c, m) in [
        (SymbolMapConstellation::Bpsk, 2),
        (SymbolMapConstellation::Qpsk, 4),
        (SymbolMapConstellation::Psk8, 8),
        (SymbolMapConstellation::Qam16, 16),
    ] {
        let points = map_points(c, 3 * W, 8);
        let x = to_c32(&channel(&points, Complex64::new(0.5, 0.0), 35.0, 8));
        let mut b = block(&cfg(c, W));
        let mut out = vec![Packet::default(); 65];
        b.process(&x, &mut out).unwrap();
        for k in 0..m {
            let cl = b.cluster_figures(k).unwrap();
            assert!(cl.count > 0, "{c:?} {k}");
        }
        // the point of every symbol by the index of its cluster
        let levels = |v: f32, m: usize| -> usize {
            let s = ((2 * (m * m - 1)) as f64 / 3.0).sqrt() as f32;
            f32::midpoint(v * s, m as f32 - 1.0).round() as usize
        };
        let last = &points[2 * W..];
        let mut want = vec![0u64; m];
        for p in last {
            let k = match c {
                SymbolMapConstellation::Bpsk => usize::from(p.re > 0.0),
                SymbolMapConstellation::Psk8 => {
                    let a = f64::from(p.im).atan2(f64::from(p.re)).to_degrees();
                    (((a - 22.5).rem_euclid(360.0)) / 45.0).round() as usize % 8
                }
                _ => {
                    let side = if m == 4 { 2 } else { 4 };
                    side * levels(p.im, side) + levels(p.re, side)
                }
            };
            want[k] += 1;
        }
        let got: Vec<u64> = (0..m)
            .map(|k| b.cluster_figures(k).unwrap().count)
            .collect();
        assert_eq!(got, want, "{c:?}");
    }
}

#[test]
fn the_blind_phase() {
    let c = SymbolMapConstellation::Qam16;
    for seed in SEEDS {
        let points = map_points(c, 23 * W, seed);
        let turn = polar(0.3, 17f64.to_radians());
        let x = to_c32(&channel(&points, turn, 25.0, seed));
        let blind = ConstellationStatsConfig {
            blind_phase: true,
            ..cfg(c, W)
        };
        let f = windows(&blind, &x);
        check_mer(
            &f[1..],
            25.0,
            20.0 * 0.3f64.log10(),
            &format!("qam16 turned, blind phase, seed {seed}"),
        );
        for (f, _) in windows(&cfg(c, W), &x) {
            assert!(!f.reliable, "{f:?}");
        }
    }
    for (c, t) in [
        (SymbolMapConstellation::Psk8, 16.0),
        (SymbolMapConstellation::Bpsk, 8.0),
    ] {
        for (snr, seed) in [t + 2.0, 30.0]
            .into_iter()
            .flat_map(|s| SEEDS.map(move |k| (s, k)))
        {
            let points = map_points(c, 23 * W, seed);
            let turn = polar(0.3, 10f64.to_radians());
            let x = to_c32(&channel(&points, turn, snr, seed));
            let blind = ConstellationStatsConfig {
                blind_phase: true,
                ..cfg(c, W)
            };
            let f = windows(&blind, &x);
            check_mer(
                &f[1..],
                snr,
                20.0 * 0.3f64.log10(),
                &format!("{c:?} {snr} dB turned, seed {seed}"),
            );
        }
    }
}

#[test]
fn the_records() {
    let c = SymbolMapConstellation::Qpsk;
    let points = map_points(c, 3 * 256, 12);
    let x = to_c32(&channel(&points, Complex64::new(0.3, 0.0), 25.0, 12));
    let mut b = block(&cfg(c, 256));
    let packets = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(100),
        &mut std::iter::repeat(3),
    );
    let recs = records(&packets);
    // two windows with a record each: the summary and four clusters
    assert_eq!(recs.len(), 10);
    assert!(recs[..5].iter().all(|r| r.0 == 256));
    assert!(recs[5..].iter().all(|r| r.0 == 512));
    let f = *b.last_figures().unwrap();
    let r = &recs[5].1;
    assert_eq!(r["type"], "constellation");
    assert_eq!(r["n"], 256);
    assert_eq!(
        r["mer_db"].as_f64().unwrap(),
        (f.mer_db.unwrap() * 10.0).round() / 10.0
    );
    assert_eq!(r["reliable"], true);
    assert_eq!(r["clusters"], 4);
    assert_eq!(r["bad"], 0);
    assert!(r["phase_noise_deg"].is_number());
    for k in 0..4 {
        let (_, cl) = &recs[6 + k];
        assert_eq!(cl["type"], "cluster");
        assert_eq!(cl["k"], k as u64);
        assert_eq!(cl["count"], b.cluster_figures(k).unwrap().count);
    }
    let text = std::str::from_utf8(packets[5].data()).unwrap();
    assert!(text.starts_with("{\"type\":\"constellation\",\"n\":256,\"mer_db\":"));
    // a window of 128 has no phase noise
    let mut b = block(&cfg(c, 128));
    run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(100),
        &mut std::iter::repeat(8),
    );
    assert_eq!(b.last_figures().unwrap().phase_noise_deg, None);
    // max_clusters below the grid: no cluster records
    let mut b = block(&ConstellationStatsConfig {
        max_clusters: 2,
        ..cfg(c, 256)
    });
    let p = run_packets(
        &mut b,
        &x,
        &mut std::iter::repeat(100),
        &mut std::iter::repeat(3),
    );
    assert_eq!(p.len(), 2);
    b.set_param("max_clusters", ParamValue::I64(4)).unwrap();
    b.reset();
    assert_eq!(
        run_packets(
            &mut b,
            &x,
            &mut std::iter::repeat(999),
            &mut std::iter::repeat(64)
        ),
        packets
    );
}

#[test]
fn chunks_and_room_do_not_change_the_records() {
    for (c, blind) in [
        (SymbolMapConstellation::Qam16, false),
        (SymbolMapConstellation::Psk8, true),
        (SymbolMapConstellation::Qam256, true),
    ] {
        let points = map_points(c, 2100 * 4 + 77, 13);
        let turn = polar(0.4, 0.2);
        let x = to_c32(&channel(&points, turn, 32.0, 13));
        let cf = ConstellationStatsConfig {
            blind_phase: blind,
            ..cfg(c, 2100)
        };
        let mut b = block(&cf);
        let want = run_packets(
            &mut b,
            &x,
            &mut std::iter::repeat(x.len()),
            &mut std::iter::repeat(65),
        );
        assert!(want.len() >= 3, "{c:?}");
        for (i, plan) in twenty_plans(7).into_iter().enumerate() {
            let room = ChunkPlan::new(plan.seed() + 1, 5);
            let mut b = block(&cf);
            let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
            assert_eq!(got, want, "{c:?} plan {i}");
        }
    }
}

#[test]
fn the_extremes() {
    let c = SymbolMapConstellation::Qpsk;
    let cf = cfg(c, 64);
    // silence: null figures, not reliable, no clusters
    for (f, cl) in windows(&cf, &[C32::default(); 256]) {
        assert_eq!(
            (f.mer_db, f.evm_pct, f.level_dbfs, f.drift_deg),
            (None, None, None, None)
        );
        assert!(!f.reliable && cl.is_empty() && f.bad == 0);
    }
    // full scale without noise: E is 0, so the figures are null
    let points = map_points(c, 256, 14);
    let full: Vec<C32> = points
        .iter()
        .map(|p| C32::new(p.re.signum(), p.im.signum()))
        .collect();
    for (f, _) in windows(&cf, &full) {
        assert_eq!(f.mer_db, None, "{f:?}");
        assert_eq!(f.bad, 0);
    }
    // NaN and infinities: the window is bad, its figures null, the gain kept
    let mut x = to_c32(&channel(
        &map_points(c, 6 * 64, 15),
        Complex64::new(0.5, 0.0),
        25.0,
        15,
    ));
    x[130] = C32::new(f32::NAN, 0.0);
    x[200] = C32::new(f32::INFINITY, 0.0);
    x[201] = C32::new(0.0, f32::NEG_INFINITY);
    let f = windows(&cf, &x);
    assert!(f[0].0.reliable);
    assert_eq!(f[1].0.bad, 1);
    assert_eq!(f[2].0.bad, 2);
    for (g, _) in &f[1..3] {
        assert_eq!(
            (
                g.mer_db,
                g.evm_pct,
                g.level_dbfs,
                g.drift_deg,
                g.phase_noise_deg
            ),
            (None, None, None, None, None)
        );
        assert!(!g.reliable && g.clusters == 0);
    }
    assert!(f[3].0.reliable && f[3].0.bad == 0, "{:?}", f[3]);
    let mut b = block(&cf);
    let p = run_packets(
        &mut b,
        &x[..192],
        &mut std::iter::repeat(64),
        &mut std::iter::repeat(1),
    );
    let recs = records(&p);
    let r = &recs.last().unwrap().1;
    assert!(r["mer_db"].is_null() && r["level_dbfs"].is_null() && r["phase_noise_deg"].is_null());
    assert_eq!(
        (r["reliable"].as_bool(), r["bad"].as_u64()),
        (Some(false), Some(1))
    );
    // a bad first window keeps the gain it has not measured: the record of the second window
    // has no figures, the third is measured again
    let mut y = to_c32(&channel(
        &map_points(c, 4 * 64, 16),
        Complex64::new(0.5, 0.0),
        25.0,
        16,
    ));
    y[3] = C32::new(f32::NAN, f32::NAN);
    let mut b = block(&cf);
    let p = run_packets(
        &mut b,
        &y,
        &mut std::iter::repeat(50),
        &mut std::iter::repeat(8),
    );
    let r = records(&p);
    assert_eq!(r[0].0, 64);
    assert!(r[0].1["mer_db"].is_null() && r[0].1["level_dbfs"].is_null());
    assert_eq!(
        (r[0].1["reliable"].as_bool(), r[0].1["bad"].as_u64()),
        (Some(false), Some(0))
    );
    let third = r.iter().find(|(i, _)| *i == 128).unwrap();
    assert_eq!(third.1["reliable"], true);
    // an empty capture gives no record; a full output waits without taking input
    let mut b = block(&cf);
    assert_eq!(
        run_packets(
            &mut b,
            &[],
            &mut std::iter::repeat(1),
            &mut std::iter::repeat(1)
        ),
        []
    );
    let mut none: [Packet; 0] = [];
    assert_eq!(b.process(&x, &mut none).unwrap().consumed, 128);
    assert_eq!(b.process(&x[128..], &mut none).unwrap().consumed, 0);
    let mut one = [Packet::default(); 1];
    for _ in 0..4 {
        assert_eq!(b.process(&x[128..], &mut one).unwrap().consumed, 0);
    }
    let p = b.process(&x[128..], &mut one).unwrap();
    assert_eq!((p.consumed, p.produced), (64, 1));
}

#[test]
fn the_configuration_is_checked() {
    let d = ConstellationStatsConfig::default();
    assert!(d.validate().is_ok());
    // the rate: at most 2^32 Hz
    let too_fast = Rate::hz((1u64 << 32) + 1).unwrap();
    let fastest = Rate::hz(1u64 << 32).unwrap();
    for bad in [
        ConstellationStatsBlock::<VecStorage>::storage_bytes(&d, too_fast).err(),
        ConstellationStatsBlock::<VecStorage>::rate_out(&d, too_fast).err(),
        ConstellationStatsBlock::new(&d, too_fast, &mut VecStorage).err(),
        ConstellationStatsLanesBlock::<VecStorage>::rate_out(&d, 64, too_fast).err(),
    ] {
        assert!(
            matches!(bad, Some(Error::InvalidParameter { .. })),
            "{bad:?}"
        );
    }
    assert!(ConstellationStatsBlock::new(&d, fastest, &mut VecStorage).is_ok());
    assert!(ConstellationStatsLanesBlock::<VecStorage>::rate_out(&d, 64, fastest).is_ok());
    for (window, ok) in [
        (63, false),
        (64, true),
        (1 << 20, true),
        ((1 << 20) + 1, false),
    ] {
        assert_eq!(
            ConstellationStatsConfig { window, ..d }.validate().is_ok(),
            ok,
            "{window}"
        );
    }
    for (n, ok) in [(0, true), (64, true), (65, false)] {
        assert_eq!(
            ConstellationStatsConfig {
                max_clusters: n,
                ..d
            }
            .validate()
            .is_ok(),
            ok
        );
    }
    for (n, ok) in [(0, true), (65_536, true), (65_537, false)] {
        assert_eq!(
            ConstellationStatsConfig {
                group_lanes: n,
                ..d
            }
            .validate()
            .is_ok(),
            ok
        );
    }
    for (db, ok) in [(-0.1, false), (0.0, true), (60.0, true), (60.1, false)] {
        assert_eq!(
            ConstellationStatsConfig {
                min_lane_db: db,
                ..d
            }
            .validate()
            .is_ok(),
            ok
        );
    }
    for width in [0, 65_537] {
        assert!(matches!(
            ConstellationStatsLanesBlock::<VecStorage>::new(&d, width, &mut VecStorage),
            Err(Error::InvalidParameter { name: "width", .. })
        ));
    }
    let mut b = block(&d);
    assert_eq!(
        b.set_param("window", ParamValue::I64(64)),
        Err(Error::ReadOnlyParameter)
    );
    assert!(b.set_param("max_clusters", ParamValue::I64(65)).is_err());
    assert_eq!(
        b.timing().ratio,
        sdrk_kernels::Ratio::new(65, 1024).unwrap()
    );
    let l = ConstellationStatsLanesBlock::<VecStorage>::new(
        &ConstellationStatsConfig {
            group_lanes: 30,
            lane_records: true,
            ..d
        },
        64,
        &mut VecStorage,
    )
    .unwrap();
    // three groups and 64 lanes per window
    assert_eq!(
        l.timing().ratio,
        sdrk_kernels::Ratio::new(67, 1024).unwrap()
    );
    let l = ConstellationStatsLanesBlock::<VecStorage>::new(&d, 64, &mut VecStorage).unwrap();
    assert_eq!(l.timing().ratio, sdrk_kernels::Ratio::new(1, 1024).unwrap());
}

// ------------------------------------------------------------------ lanes

const WL: usize = 64;
const WLANE: usize = 256;

/// `steps` steps of `WL` lanes of QPSK, lane `l` with its own gain (0.5 to 2) and phase, at
/// the SNR `snr_db` per lane; the lanes of `noise` carry only noise of power 0.01.
fn lanes(steps: usize, snr_db: f64, noise: &[usize], seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 21);
    let mut data = vec![Complex64::new(0.0, 0.0); steps * WL];
    for l in 0..WL {
        let gain = 0.5 + 1.5 * rng.next_f64();
        let phase = std::f64::consts::TAU * rng.next_f64();
        let lane = if noise.contains(&l) {
            let mut x = vec![Complex64::new(0.0, 0.0); steps];
            sdrk_testkit::r#gen::noise(&mut x, &mut Pcg32::new(seed * 100 + l as u64, 3), 0.01);
            x
        } else {
            let points = map_points(SymbolMapConstellation::Qpsk, steps, seed * 100 + l as u64);
            channel(&points, polar(gain, phase), snr_db, seed * 1000 + l as u64)
        };
        for (s, v) in lane.into_iter().enumerate() {
            data[s * WL + l] = v;
        }
    }
    to_c32(&data)
}

fn lanes_cfg() -> ConstellationStatsConfig {
    ConstellationStatsConfig {
        constellation: SymbolMapConstellation::Qpsk,
        window: WLANE,
        blind_phase: true,
        group_lanes: 32,
        ..ConstellationStatsConfig::default()
    }
}

/// The group figures of every window after the first, run in calls of one window each.
fn group_windows(
    cfg: &ConstellationStatsConfig,
    data: &[C32],
    width: usize,
) -> Vec<Vec<GroupFigures>> {
    let mut b = ConstellationStatsLanesBlock::new(cfg, width, &mut VecStorage).unwrap();
    let tags = vec![0u32; data.len() / width];
    let mut out = vec![Packet::default(); 2 + width];
    let mut figs = Vec::new();
    let steps = cfg.window;
    for (i, chunk) in data.chunks(steps * width).enumerate() {
        let n = chunk.len() / width;
        let p = b
            .process(LanesRef::new(chunk, &tags[..n], width).unwrap(), &mut out)
            .unwrap();
        assert_eq!(p.consumed, n);
        if n == steps && i > 0 {
            let groups = width.div_ceil(if cfg.group_lanes == 0 {
                width
            } else {
                cfg.group_lanes
            });
            figs.push((0..groups).map(|g| b.group_figures(g).unwrap()).collect());
        } else {
            assert_eq!(p.produced, 0);
        }
    }
    figs
}

#[test]
fn lanes_with_their_own_gains_and_phases() {
    let data = lanes(11 * WLANE, 20.0, &[], 1);
    let f = group_windows(&lanes_cfg(), &data, WL);
    assert_eq!(f.len(), 10);
    for groups in f.iter().skip(1) {
        assert_eq!(groups.len(), 2);
        for (g, gf) in groups.iter().enumerate() {
            assert_eq!(
                (gf.group, gf.first, gf.lanes),
                (g as u32, 32 * g as u32, 32)
            );
            assert_eq!(gf.active, 32, "{gf:?}");
            assert!((gf.mer_db.unwrap() - 20.0).abs() <= 0.3, "{gf:?}");
            assert!(gf.reliable);
            assert!(
                (gf.evm_pct.unwrap() - 100.0 * 10f64.powf(-gf.mer_db.unwrap() / 20.0)).abs() < 1e-9
            );
            assert_eq!(gf.bad, 0);
        }
    }
    // lanes 28 to 35 carry only noise
    let noise: Vec<usize> = (28..36).collect();
    let data = lanes(11 * WLANE, 20.0, &noise, 2);
    for groups in group_windows(&lanes_cfg(), &data, WL).iter().skip(1) {
        for gf in groups {
            assert_eq!(gf.active, 28, "{gf:?}");
            assert!((gf.mer_db.unwrap() - 20.0).abs() <= 0.3, "{gf:?}");
            assert!(gf.reliable);
        }
    }
}

#[test]
fn the_lane_records_are_the_stream_block_per_lane() {
    let noise: Vec<usize> = (28..36).collect();
    let data = lanes(4 * WLANE, 20.0, &noise, 3);
    let cf = ConstellationStatsConfig {
        lane_records: true,
        ..lanes_cfg()
    };
    let mut b = ConstellationStatsLanesBlock::new(&cf, WL, &mut VecStorage).unwrap();
    let tags = vec![0u32; data.len() / WL];
    let packets = {
        let mut out = vec![Packet::default(); 2 + WL];
        let mut all = Vec::new();
        for (chunk, t) in data.chunks(WLANE * WL).zip(tags.chunks(WLANE)) {
            let p = b
                .process(LanesRef::new(chunk, t, WL).unwrap(), &mut out)
                .unwrap();
            all.extend_from_slice(&out[..p.produced]);
        }
        all
    };
    let recs = records(&packets);
    // three windows with records: per group its record and then its 28 active lanes
    assert_eq!(recs.len(), 3 * (2 + 56));
    let (_, g) = &recs[0];
    assert_eq!(
        (
            g["type"].as_str(),
            g["group"].as_u64(),
            g["active"].as_u64()
        ),
        (Some("group"), Some(0), Some(28))
    );
    let lanes_of_first: Vec<u64> = recs[1..29]
        .iter()
        .map(|r| r.1["lane"].as_u64().unwrap())
        .collect();
    assert_eq!(lanes_of_first, (0..28).collect::<Vec<u64>>());
    assert_eq!(recs[29].1["group"], 1);
    assert_eq!(recs[30].1["lane"], 36);
    // each lane record against the stream block on that lane
    for l in (0..WL).filter(|l| !noise.contains(l)) {
        let lane: Vec<C32> = data.iter().skip(l).step_by(WL).copied().collect();
        let sc = ConstellationStatsConfig {
            max_clusters: 0,
            ..cf
        };
        let mut s = block(&sc);
        let mut out = vec![Packet::default(); 8];
        assert_eq!(s.process(&lane, &mut out).unwrap().produced, 3);
        let want = s.last_figures().unwrap();
        assert_eq!(want.index, 3 * WLANE as u64);
        let got = b.lane_figures(l).unwrap();
        assert!(
            (got.mer_db.unwrap() - want.mer_db.unwrap()).abs() <= 0.01,
            "lane {l}: {got:?} {want:?}"
        );
        assert!(
            (got.level_dbfs.unwrap() - want.level_dbfs.unwrap()).abs() <= 0.01,
            "lane {l}"
        );
        assert!(
            (got.drift_deg.unwrap() - want.drift_deg.unwrap()).abs() <= 0.01,
            "lane {l}"
        );
        assert_eq!(got.reliable, want.reliable);
        assert!(b.lane_active(l));
    }
    assert!(!b.lane_active(30));
}

#[test]
fn lanes_chunks_and_room_do_not_change_the_records() {
    let width = 5;
    let mut rng = Pcg32::new(31, 1);
    let steps = 100 * 4 + 13;
    let data: Vec<C32> = (0..steps * width)
        .map(|i| {
            let s = |b: bool| if b { 0.3 } else { -0.3 };
            let n = 0.01 * (rng.next_f64() - 0.5) as f32;
            C32::new(s(i % 3 == 0) + n, s((i * 7) % 5 < 2) - n)
        })
        .collect();
    let tags = vec![0u32; steps];
    let cf = ConstellationStatsConfig {
        constellation: SymbolMapConstellation::Qpsk,
        window: 100,
        blind_phase: true,
        group_lanes: 2,
        lane_records: true,
        ..ConstellationStatsConfig::default()
    };
    let run = |plan: &mut dyn Iterator<Item = usize>, room: &mut dyn Iterator<Item = usize>| {
        let mut b = ConstellationStatsLanesBlock::new(&cf, width, &mut VecStorage).unwrap();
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
    let cf = ConstellationStatsConfig {
        window: 64,
        lane_records: true,
        ..lanes_cfg()
    };
    let width = 4;
    let mut data = vec![C32::default(); 3 * 64 * width];
    // lane 1 QPSK at 25 dB, lane 2 a NaN in the second window, lanes 0 and 3 silent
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
    assert_eq!(f.len(), 2);
    assert_eq!((f[0][0].active, f[0][0].bad), (1, 1));
    assert!(f[0][0].reliable);
    assert_eq!((f[1][0].active, f[1][0].bad), (2, 0));
    // silence everywhere: no active lane, null group figures
    let f = group_windows(&cf, &vec![C32::default(); 3 * 64 * width], width);
    for g in &f[0] {
        assert_eq!((g.mer_db, g.evm_pct, g.phase_noise_deg), (None, None, None));
        assert!(!g.reliable);
    }
    // a mismatched width is refused
    let mut b = ConstellationStatsLanesBlock::new(&cf, width, &mut VecStorage).unwrap();
    let tags = [0u32; 2];
    let mut out = [Packet::default(); 4];
    assert!(
        b.process(LanesRef::new(&data[..6], &tags, 3).unwrap(), &mut out)
            .is_err()
    );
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
    let (data, _) = ofdm_lanes(4 * WLANE, 1);
    let cf = ConstellationStatsConfig {
        group_lanes: 0,
        ..lanes_cfg()
    };
    let f = group_windows(&cf, &data, 256);
    assert_eq!(f.len(), 3);
    for groups in f.iter().skip(1) {
        let g = &groups[0];
        assert_eq!((g.lanes, g.active), (256, 200), "{g:?}");
        assert!((g.mer_db.unwrap() - 25.0).abs() <= 0.5, "{g:?}");
        assert!(g.reliable, "{g:?}");
    }
}
