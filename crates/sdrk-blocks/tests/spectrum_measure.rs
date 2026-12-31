//! `noise_floor` and `emission_detect` behind `spectrum`: the floor against the noise level of
//! the frame, continuous and bursty emissions, the speed of the tracker and its bias, models in
//! `f64` of both stages and of the figures, the validity of the figures as the SNR falls, the
//! limit and the ranking, the merging of runs, the extremes, the records and the invariance to
//! the chunking of the samples and the size of the packet buffer.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::manual_midpoint
)]

mod common;

use common::{VecStorage, check_exact_storage, rate, run_frames, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    Block, EmissionDetectBlock, EmissionDetectConfig, EmissionFigures, Error, FrameIn, FrameMeta,
    FrameOut, NoiseFloorBias, NoiseFloorBlock, NoiseFloorConfig, Packet, ParamValue, SpectrumBlock,
    SpectrumConfig,
};
use sdrk_kernels::C32;
use sdrk_testkit::r#gen::{self, Psk, PskTest, Pulse};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::Value;

const N: usize = 1024;
const FS: u64 = 2_400_000;
const BIN_HZ: f64 = FS as f64 / N as f64;

// ------------------------------------------------------------------------ the signals

/// The noise level per bin of `spectrum` (Hann, `n` points) for complex noise of `power`:
/// `10 log10(power sum w^2 / (sum w)^2)`.
fn noise_level(power: f64, n: usize) -> f64 {
    let w: Vec<f64> = (0..n)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos())
        .collect();
    let s1: f64 = w.iter().sum();
    let s2: f64 = w.iter().map(|v| v * v).sum();
    10.0 * (power * s2 / (s1 * s1)).log10()
}

/// Complex noise of `power`.
fn noise(len: usize, power: f64, seed: u64) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); len];
    r#gen::noise(&mut out, &mut Pcg32::new(seed, 3), power);
    out
}

/// Adds a tone at `bin` (relative to DC, fractional) whose level in a frame of `spectrum` at
/// its bin centre is `level_db`.
fn add_tone(x: &mut [Complex64], bin: f64, level_db: f64) {
    let mut t = vec![Complex64::new(0.0, 0.0); x.len()];
    r#gen::tone(&mut t, bin / N as f64, 10f64.powf(level_db / 20.0), 0.3, 0);
    for (a, b) in x.iter_mut().zip(&t) {
        *a += b;
    }
}

/// A QPSK of `sps` samples per symbol with root-raised-cosine pulses (roll-off `rolloff`,
/// span 32) mixed to `bin`, scaled to the mean power `power`.
fn qpsk(len: usize, sps: f64, rolloff: f64, bin: f64, power: f64, seed: u64) -> Vec<Complex64> {
    let mut rng = Pcg32::new(seed, 5);
    let symbols = (len as f64 / sps) as usize + 80;
    let bits: Vec<u8> = (0..2 * symbols)
        .map(|_| (rng.next_u32() & 1) as u8)
        .collect();
    let g = PskTest {
        pulse: Pulse::RootRaisedCosine,
        span: 32,
        offset: -32.0 * sps,
        ..PskTest::new(Psk::Qpsk, sps, rolloff)
    };
    let mut s = vec![Complex64::new(0.0, 0.0); len];
    g.generate(&bits, 0, &mut s);
    let mut mix = vec![Complex64::new(0.0, 0.0); len];
    r#gen::tone(&mut mix, bin / N as f64, 1.0, 0.0, 0);
    let p = s.iter().map(Complex64::norm_sqr).sum::<f64>() / len as f64;
    let k = (power / p).sqrt();
    s.iter().zip(&mix).map(|(a, b)| a * b * k).collect()
}

/// The frames of `spectrum` (Hann, `n` points, `interval_samples` = `n`).
fn spectrum(x: &[Complex64], averaging: usize, n: usize) -> Vec<(Vec<f32>, FrameMeta)> {
    let cfg = SpectrumConfig {
        fft_size: n,
        averaging,
        ..SpectrumConfig::default()
    };
    let mut b = SpectrumBlock::<C32, _>::new(&cfg, rate(FS), &mut VecStorage).unwrap();
    let mut input = vec![C32::new(0.0, 0.0); x.len()];
    r#gen::write_as(x, &mut input);
    run_frames(&mut b, &input, None)
}

fn sum(a: &[Complex64], b: &[Complex64]) -> Vec<Complex64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

// ------------------------------------------------------------------------- the blocks

fn floor_cfg(n: usize) -> NoiseFloorConfig {
    NoiseFloorConfig {
        fft_size: n,
        ..NoiseFloorConfig::default()
    }
}

fn detect_cfg(n: usize) -> EmissionDetectConfig {
    EmissionDetectConfig {
        floor: floor_cfg(n),
        ..EmissionDetectConfig::default()
    }
}

fn floor_block(cfg: &NoiseFloorConfig) -> NoiseFloorBlock<VecStorage> {
    NoiseFloorBlock::new(cfg, rate(FS), &mut VecStorage).unwrap()
}

fn detect_block(cfg: &EmissionDetectConfig) -> EmissionDetectBlock<VecStorage> {
    EmissionDetectBlock::new(cfg, rate(FS), &mut VecStorage).unwrap()
}

/// One frame through `noise_floor`.
fn floor_of(b: &mut NoiseFloorBlock<VecStorage>, x: &[f32], meta: FrameMeta) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    let mut m = None;
    let p = b
        .process(
            FrameIn { values: x, meta },
            FrameOut {
                values: &mut y,
                meta: &mut m,
            },
        )
        .unwrap();
    assert_eq!((p.consumed, p.produced, m), (1, 1, Some(meta)));
    y
}

/// What `emission_detect` reports for a frame: the records parsed, the figures and the floor.
struct Report {
    records: Vec<Value>,
    figures: Vec<EmissionFigures>,
    floor: Vec<f32>,
}

impl Report {
    fn summary(&self, key: &str) -> &Value {
        &self.records[0][key]
    }
    fn count(&self) -> usize {
        self.summary("count").as_u64().unwrap() as usize
    }
}

/// The records of one packet: valid JSON of at most 256 bytes, with the index of the frame.
fn parse(p: &Packet, meta: FrameMeta) -> Value {
    assert_eq!(p.index, meta.first_sample);
    assert_eq!(p.flags.bits(), 0);
    assert!(p.data().len() <= 256);
    serde_json::from_slice(p.data()).unwrap()
}

/// One frame through `emission_detect`, with room for every packet.
fn detect(b: &mut EmissionDetectBlock<VecStorage>, x: &[f32], meta: FrameMeta) -> Report {
    let mut out = vec![Packet::default(); 70];
    let p = b.process(FrameIn { values: x, meta }, &mut out).unwrap();
    assert_eq!(p.consumed, 1);
    let records: Vec<Value> = out[..p.produced].iter().map(|q| parse(q, meta)).collect();
    assert_eq!(
        records.len(),
        1 + records[0]["count"].as_u64().unwrap() as usize
    );
    for (i, r) in records.iter().enumerate().skip(1) {
        assert_eq!(r["rank"].as_u64().unwrap() as usize, i);
    }
    Report {
        records,
        figures: b.emissions().collect(),
        floor: b.floor().to_vec(),
    }
}

/// A figure of a record as `f64`, `None` for `null`.
fn fig(r: &Value, key: &str) -> Option<f64> {
    r[key].as_f64()
}

fn meta(k: u64, averaged: u32) -> FrameMeta {
    FrameMeta {
        first_sample: k * N as u64,
        averaged,
        exponent: 0,
    }
}

/// The floor model of a noise bin: `x_q` and the density `f` at `K = 1` in closed form.
fn model_k1(q: f64) -> (f64, f64) {
    let x = -(1.0 - q).ln();
    (x, (1.0 - q) * x * std::f64::consts::LN_10 / 10.0)
}

// -------------------------------------------------------------------- noise_floor 1 to 7

#[test]
fn the_floor_of_white_noise_is_its_level() {
    let power = 1e-3;
    let ln = noise_level(power, N);
    for averaging in [1usize, 16] {
        let frames = spectrum(&noise(4 * 64 * averaging * N, power, 1), averaging, N);
        assert_eq!(frames.len(), 256);
        let mut b = floor_block(&floor_cfg(N));
        let mut y = Vec::new();
        for (x, m) in &frames {
            y = floor_of(&mut b, x, *m);
        }
        let mean = y.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
        assert!(
            (mean - ln).abs() <= 0.3,
            "averaging {averaging}: {mean} vs {ln}"
        );
        let within1 = y
            .iter()
            .filter(|&&v| (f64::from(v) - ln).abs() <= 1.0)
            .count();
        assert!(within1 * 100 >= 99 * N, "averaging {averaging}: {within1}");
        assert!(y.iter().all(|&v| (f64::from(v) - ln).abs() <= 2.0));
    }
}

#[test]
fn tones_are_no_part_of_the_floor() {
    let power = 1e-3;
    let ln = noise_level(power, N);
    let mut x = noise(256 * N, power, 2);
    let tones = [-300.0, -100.0, 50.0, 250.0];
    for t in tones {
        add_tone(&mut x, t, ln + 40.0);
    }
    let mut b = floor_block(&floor_cfg(N));
    let mut y = Vec::new();
    for (f, m) in spectrum(&x, 1, N) {
        y = floor_of(&mut b, &f, m);
    }
    for t in tones {
        let k = (N as f64 / 2.0 + t) as usize;
        for v in &y[k - 2..=k + 2] {
            assert!((f64::from(*v) - ln).abs() <= 1.0, "tone {t}: {v} vs {ln}");
        }
    }
}

#[test]
fn a_wide_emission_is_interpolated_over() {
    let power = 1e-3;
    let ln = noise_level(power, N);
    // 150 kBd at 2.4 MS/s: 64 bins; in-band 30 dB above the noise: P 1.5 / 64 = 1000 L_n.
    let p = 1000.0 * power * 64.0 / N as f64;
    let x = sum(
        &noise(256 * N, power, 3),
        &qpsk(256 * N, 16.0, 0.35, 200.0, p, 3),
    );
    let mut b = floor_block(&floor_cfg(N));
    let mut y = Vec::new();
    for (f, m) in spectrum(&x, 1, N) {
        y = floor_of(&mut b, &f, m);
    }
    let centre = N / 2 + 200;
    for v in &y[centre - 43..=centre + 43] {
        assert!((f64::from(*v) - ln).abs() <= 1.5, "{v} vs {ln}");
    }
}

#[test]
fn a_burst_half_of_the_time_does_not_raise_the_floor() {
    let power = 1e-3;
    let ln = noise_level(power, N);
    let mut x = noise(256 * N, power, 4);
    let mut tone = vec![Complex64::new(0.0, 0.0); x.len()];
    add_tone(&mut tone, 123.0, ln + 30.0);
    for (k, chunk) in x.chunks_mut(8 * N).enumerate() {
        if k % 2 == 0 {
            for (a, b) in chunk.iter_mut().zip(&tone[k * 8 * N..]) {
                *a += b;
            }
        }
    }
    let mut b = floor_block(&floor_cfg(N));
    let k0 = N / 2 + 123;
    for (i, (f, m)) in spectrum(&x, 1, N).into_iter().enumerate() {
        let y = floor_of(&mut b, &f, m);
        if i >= 128 {
            for v in &y[k0 - 2..=k0 + 2] {
                assert!((f64::from(*v) - ln).abs() <= 1.0, "frame {i}: {v} vs {ln}");
            }
        }
    }
}

#[test]
fn the_floor_follows_a_rise_of_the_noise_at_the_documented_speed() {
    let power = 1e-3;
    let (low, high) = (noise_level(power, N), noise_level(10.0 * power, N));
    let step = 256;
    let after = 280;
    let mut x = noise((step + after) * N, power, 5);
    for v in &mut x[step * N..] {
        *v *= 10f64.sqrt();
    }
    let (_, f) = model_k1(0.25);
    let speed = 0.25 / f / 64.0;
    let (not_before, by) = (10.0 / speed - 64.0, 10.0 / speed + 128.0);
    let mut b = floor_block(&floor_cfg(N));
    for (i, (fr, m)) in spectrum(&x, 1, N).into_iter().enumerate() {
        let y = floor_of(&mut b, &fr, m);
        let mean = y.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
        if i + 1 == step {
            assert!((mean - low).abs() <= 0.3, "{mean} vs {low}");
        }
        let since = (i + 1).saturating_sub(step) as f64;
        if i >= step && since < not_before {
            assert!(
                mean < high - 1.0,
                "{since} frames after the step: {mean} vs {high}"
            );
        }
        if since >= by {
            assert!(
                (mean - high).abs() <= 1.0,
                "{since} frames after the step: {mean}"
            );
        }
    }
}

#[test]
fn bias_none_is_the_gamma_floor_without_its_correction() {
    let power = 1e-3;
    let ln = noise_level(power, N);
    let mut x = noise(40 * N, power, 6);
    add_tone(&mut x, 77.0, ln + 30.0);
    let mut gamma = floor_block(&floor_cfg(N));
    let mut none = floor_block(&NoiseFloorConfig {
        bias: NoiseFloorBias::None,
        ..floor_cfg(N)
    });
    let b32 = (10.0 * model_k1(0.25).0.log10()) as f32;
    for (f, m) in spectrum(&x, 1, N) {
        let g = floor_of(&mut gamma, &f, m);
        let n = floor_of(&mut none, &f, m);
        for (a, b) in g.iter().zip(&n) {
            assert_eq!(a.to_bits(), (b - b32).to_bits());
        }
    }
}

/// The floor of §1 in `f64`, for integer `K`.
struct FloorModel {
    cfg: NoiseFloorConfig,
    m: Vec<f64>,
    c: Vec<u64>,
}

/// `P(K, z)` for an integer `K`: `1 - e^-z sum_{i < K} z^i / i!`.
fn gamma_p_int(k: u32, z: f64) -> f64 {
    let (mut term, mut s) = (1.0, 0.0);
    for i in 0..k {
        if i > 0 {
            term *= z / f64::from(i);
        }
        s += term;
    }
    1.0 - (-z).exp() * s
}

/// `x_q` and the density of the dB value at it, for an integer `K`.
fn model_int(k: u32, q: f64) -> (f64, f64) {
    let kf = f64::from(k);
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if gamma_p_int(k, kf * mid) < q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let x = 0.5 * (lo + hi);
    let mut fact = 1.0;
    for i in 1..k {
        fact *= f64::from(i);
    }
    let g = kf.powf(kf) * x.powf(kf - 1.0) * (-kf * x).exp() / fact;
    (x, g * x * std::f64::consts::LN_10 / 10.0)
}

/// The order statistic of rank `r(count)` of the finite values.
fn order(v: &[f64], r: impl Fn(usize) -> usize) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(f64::total_cmp);
    s[r(s.len())]
}

impl FloorModel {
    fn new(cfg: NoiseFloorConfig) -> Self {
        Self {
            cfg,
            m: vec![f64::NAN; cfg.fft_size],
            c: vec![0; cfg.fft_size],
        }
    }

    fn update(&mut self, x: &[f32], k: u32) -> Vec<f64> {
        let (xq, f) = model_int(k.max(1), self.cfg.time_quantile);
        let q = self.cfg.time_quantile;
        let t = self.cfg.time_frames as u64;
        for i in 0..x.len() {
            let v = f64::from(x[i]);
            if !v.is_finite() {
                continue;
            }
            self.c[i] += 1;
            if self.c[i] == 1 {
                self.m[i] = v;
            } else {
                let ind = if v < self.m[i] { 1.0 } else { 0.0 };
                self.m[i] += (q - ind) / f / self.c[i].min(t) as f64;
            }
        }
        let b = match self.cfg.bias {
            NoiseFloorBias::Gamma => 10.0 * xq.log10(),
            _ => 0.0,
        };
        let n = x.len();
        let segs = (n / self.cfg.segment_bins).max(1);
        let g = order(&self.m, |c| (c - 1) / 4);
        if g.is_nan() {
            return vec![f64::NAN; n];
        }
        let mut pts = Vec::new();
        for j in 0..segs {
            let (s0, s1) = (j * n / segs, (j + 1) * n / segs);
            let mu = order(&self.m[s0..s1], |c| (c - 1) / 2);
            if mu.is_finite() && mu <= g + self.cfg.occupied_db {
                pts.push(((s0 + s1 - 1) as f64 / 2.0, mu));
            }
        }
        (0..n)
            .map(|k| {
                let kf = k as f64;
                let v = match pts.iter().position(|p| p.0 > kf) {
                    None if pts.is_empty() => g,
                    None => pts.last().unwrap().1,
                    Some(0) => pts[0].1,
                    Some(i) => {
                        let (a, c) = (pts[i - 1], pts[i]);
                        a.1 + (c.1 - a.1) * (kf - a.0) / (c.0 - a.0)
                    }
                };
                v - b
            })
            .collect()
    }
}

/// Random dB frames: noise of one window around -80 dB, a band 25 dB above it over five
/// segments, and NaN, +inf and -inf in about one bin in 40.
fn random_frames(rng: &mut Pcg32, n: usize, count: usize) -> Vec<Vec<f32>> {
    (0..count)
        .map(|_| {
            (0..n)
                .map(|k| {
                    let e = -(1.0 - rng.next_f64()).ln();
                    let band = if (100..180).contains(&k) { 25.0 } else { 0.0 };
                    let v = (-80.0 + band + 10.0 * e.log10()) as f32;
                    match rng.next_u32() % 120 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        _ => v,
                    }
                })
                .collect()
        })
        .collect()
}

#[test]
fn the_floor_equals_its_f64_model_on_random_frames() {
    let mut rng = Pcg32::new(4637, 1);
    for (k, t, bias) in [
        (1u32, 8usize, NoiseFloorBias::Gamma),
        (4, 64, NoiseFloorBias::Gamma),
        (3, 1, NoiseFloorBias::None),
    ] {
        let cfg = NoiseFloorConfig {
            fft_size: 256,
            time_frames: t,
            bias,
            ..NoiseFloorConfig::default()
        };
        let mut b = floor_block(&cfg);
        let mut model = FloorModel::new(cfg);
        for (i, x) in random_frames(&mut rng, 256, 40).iter().enumerate() {
            let y = floor_of(&mut b, x, meta(i as u64, k));
            let want = model.update(x, k);
            check(&y, &want, &format!("K {k}, frame {i}"));
        }
    }
    // The model is computed again when K or the quantile changes: K from frame to frame, the
    // quantile at run time.
    let cfg = NoiseFloorConfig {
        fft_size: 256,
        time_frames: 8,
        ..NoiseFloorConfig::default()
    };
    let mut b = floor_block(&cfg);
    let mut model = FloorModel::new(cfg);
    for (i, x) in random_frames(&mut rng, 256, 60).iter().enumerate() {
        if let Some(q) = [(20, 0.1), (40, 0.5)]
            .iter()
            .find(|&&(at, _)| at == i)
            .map(|&(_, q)| q)
        {
            b.set_param("time_quantile", ParamValue::F64(q)).unwrap();
            model.cfg.time_quantile = q;
        }
        let k = [1u32, 4, 16, 4, 64][i % 5];
        let y = floor_of(&mut b, x, meta(i as u64, k));
        let want = model.update(x, k);
        check(&y, &want, &format!("changing K {k}, frame {i}"));
    }
}

/// The floor within 0.001 dB of its model.
fn check(y: &[f32], want: &[f64], what: &str) {
    for (a, w) in y.iter().zip(want) {
        assert!((f64::from(*a) - w).abs() <= 0.001, "{what}: {a} vs {w}");
    }
}

// ---------------------------------------------------------------- continuous emissions

#[test]
fn a_continuous_carrier_and_station_are_reported_in_every_frame() {
    let power = 1e-3;
    let ln = noise_level(power, N);
    // The carrier, at the default averaging of one window.
    let mut x = noise(24 * N, power, 8);
    add_tone(&mut x, 150.0, ln + 30.0);
    let mut b = detect_block(&detect_cfg(N));
    for (i, (f, m)) in spectrum(&x, 1, N).into_iter().enumerate() {
        let r = detect(&mut b, &f, m);
        let hit = r.records[1..]
            .iter()
            .any(|e| fig(e, "center_hz").is_some_and(|c| (c / BIN_HZ - 150.0).abs() <= 1.0));
        assert!(hit, "carrier, frame {i}: {:?}", r.records);
    }
    // A broadcast station: FM by six audio tones of 1.1 to 4.3 kHz, each of 18.8 kHz peak
    // deviation (an rms deviation of 32.6 kHz, a nearly Gaussian spectrum about 200 kHz wide
    // at its 99 % width), its peak about 30 dB above the noise. `fm_multitone_baseband` is
    // the phase of `fm_mod` (the integral of the audio times the deviation) in closed form,
    // so the spectrum and its 99 % width are known exactly: with modulation indices of 4 to
    // 17 the spectrum is the distribution of the instantaneous frequency to within the
    // highest tone. 64 windows per frame for the widths of a noise-like emission.
    let len = 2 * 1024 * N;
    let deviation = 18_800.0;
    let sigma_hz = deviation * 3f64.sqrt();
    let freqs = [1100.0, 1700.0, 2300.0, 3100.0, 3700.0, 4300.0];
    let tones: Vec<sdrk_testkit::fm::Tone> = freqs
        .iter()
        .enumerate()
        .map(|(i, &f)| sdrk_testkit::fm::Tone {
            amplitude: 1.0,
            freq_hz: f,
            phase_rad: 0.7 * i as f64,
        })
        .collect();
    // The 99 % width of that distribution in `f64`, over one period of the audio (10 ms).
    let period = FS as usize / 100;
    let mut inst: Vec<f64> = (0..period)
        .map(|n| {
            let t = n as f64 / FS as f64;
            deviation
                * freqs
                    .iter()
                    .enumerate()
                    .map(|(i, f)| (std::f64::consts::TAU * f * t + 0.7 * i as f64).cos())
                    .sum::<f64>()
        })
        .collect();
    inst.sort_by(f64::total_cmp);
    let bw99 = inst[period * 995 / 1000] - inst[period * 5 / 1000];
    assert!((bw99 - 200_000.0).abs() < 2.0 * BIN_HZ, "{bw99}");
    let mut fm = vec![Complex64::new(0.0, 0.0); len];
    sdrk_testkit::fm::fm_multitone_baseband(
        &mut fm,
        FS as f64,
        -120.0 * BIN_HZ,
        deviation,
        &tones,
        0,
    )
    .unwrap();
    // The peak of a Gaussian spectrum of the power p: p / (sqrt(2 pi) sigma) per Hz, which
    // reads p 1.5 BIN_HZ / (sqrt(2 pi) sigma) per bin.
    let p =
        10f64.powf((ln + 30.0) / 10.0) * (std::f64::consts::TAU.sqrt() * sigma_hz) / (1.5 * BIN_HZ);
    for v in &mut fm {
        *v *= p.sqrt();
    }
    let x = sum(&noise(len, power, 10), &fm);
    // 1024 windows per frame: the centre from the -6 dB edges to within 1 bin, the 99 % width
    // to within 3 bins. A window of 1024 samples sees 0.43 ms of the frequency trajectory, so
    // a frame is a sample of the distribution of the instantaneous frequency at `averaging`
    // instants: at one window per frame the station is a narrow chirp somewhere in its band.
    for averaging in [1024, 1] {
        let mut b = detect_block(&detect_cfg(N));
        for (i, (f, m)) in spectrum(&x, averaging, N).into_iter().enumerate() {
            let r = detect(&mut b, &f, m);
            if averaging == 1 {
                // Reported in every frame, its peak inside the band of the station.
                let inside = r.records[1..].iter().any(|e| {
                    fig(e, "peak_hz").is_some_and(|c| (c + 120.0 * BIN_HZ).abs() <= 0.5 * bw99)
                });
                assert!(inside, "station, one window, frame {i}: {:?}", r.records);
                continue;
            }
            let e = r.records[1..]
                .iter()
                .find(|e| fig(e, "center_hz").is_some_and(|c| (c / BIN_HZ + 120.0).abs() <= 1.0))
                .unwrap_or_else(|| panic!("station, frame {i}: {:?}", r.records));
            let w = fig(e, "bw99_hz").expect("bw99_hz");
            assert!(
                (w - bw99).abs() <= 3.0 * BIN_HZ,
                "frame {i}: bw99 {w} vs {bw99}"
            );
        }
    }
}

// ------------------------------------------------------------------- emission_detect 1 to 4

#[test]
fn the_floor_of_emission_detect_is_that_of_noise_floor() {
    let power = 1e-3;
    let ln = noise_level(power, N);
    let mut x = sum(
        &noise(48 * N, power, 11),
        &qpsk(48 * N, 16.0, 0.35, -150.0, 0.3, 11),
    );
    add_tone(&mut x, 300.5, ln + 25.0);
    for cfg in [
        detect_cfg(N),
        EmissionDetectConfig {
            floor: NoiseFloorConfig {
                time_quantile: 0.1,
                time_frames: 4,
                segment_bins: 40,
                occupied_db: 3.0,
                bias: NoiseFloorBias::None,
                fft_size: N,
            },
            ..detect_cfg(N)
        },
    ] {
        let mut d = detect_block(&cfg);
        let mut f = floor_block(&cfg.floor);
        for (fr, m) in spectrum(&x, 2, N) {
            let want = floor_of(&mut f, &fr, m);
            let got = detect(&mut d, &fr, m).floor;
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn a_tone_is_one_narrow_emission_at_its_frequency() {
    let power = 1e-3;
    let ln = noise_level(power, N);
    let bin = N as f64 / 8.0 + 0.3;
    let mut x = noise(8 * 16 * N, power, 12);
    add_tone(&mut x, bin, ln + 40.0);
    let mut b = detect_block(&detect_cfg(N));
    for (f, m) in spectrum(&x, 16, N) {
        let r = detect(&mut b, &f, m);
        assert_eq!(r.count(), 1, "{:?}", r.records);
        let e = &r.records[1];
        assert!(
            (fig(e, "peak_hz").unwrap() / BIN_HZ - bin).abs() <= 0.1,
            "{e}"
        );
        assert!(
            (fig(e, "center_hz").unwrap() / BIN_HZ - bin).abs() <= 0.25,
            "{e}"
        );
        assert!(fig(e, "bw3_hz").unwrap() / BIN_HZ < 2.0, "{e}");
    }
}

/// The raised-cosine spectrum of roll-off `a` at `f` symbol rates from the centre.
fn raised_cosine(a: f64, f: f64) -> f64 {
    let f = f.abs();
    if f <= (1.0 - a) / 2.0 {
        1.0
    } else if f <= (1.0 + a) / 2.0 {
        0.5 * (1.0 + (std::f64::consts::PI / a * (f - (1.0 - a) / 2.0)).cos())
    } else {
        0.0
    }
}

/// The QPSK of the tests of §5 3 and 4: `Rs` 64 bins, roll-off 0.35, at -100.3 bins, its
/// flat part `above_db` above the noise, `averaging` windows per frame. The frames and the
/// noise level.
fn qpsk_frames(
    above_db: f64,
    frames: usize,
    averaging: usize,
    seed: u64,
) -> (Vec<(Vec<f32>, FrameMeta)>, f64) {
    let power = 1e-3;
    let ln = noise_level(power, N);
    // The flat part reads P 1.5 / 64.
    let p = 10f64.powf((ln + above_db) / 10.0) * 64.0 / 1.5;
    let len = frames * averaging * N;
    let x = sum(
        &noise(len, power, seed),
        &qpsk(len, 16.0, 0.35, -100.3, p, seed),
    );
    (spectrum(&x, averaging, N), ln)
}

#[test]
fn the_figures_of_a_raised_cosine_emission() {
    // 1024 windows per frame: the peak, the largest bin of the flat top, lies above its mean
    // by about 2.4 times the spread of a bin (0.54 dB at 64 windows, 0.14 dB at 1024), and the
    // -3 and -6 dB widths are taken from the peak.
    let (frames, ln) = qpsk_frames(40.0, 2, 1024, 13);
    let (a, rs, offset) = (0.35, 64.0, -100.3);
    let mut b = detect_block(&detect_cfg(N));
    let bw = |l: f64| {
        rs * (1.0 - a + 2.0 * a * (2.0 * 10f64.powf(-l / 10.0) - 1.0).acos() / std::f64::consts::PI)
    };
    // The 99 % width of the shape, in f64.
    let steps = 200_000;
    let shape: Vec<f64> = (0..=steps)
        .map(|i| raised_cosine(a, i as f64 / steps as f64))
        .collect();
    let total: f64 = shape.iter().sum();
    let mut acc = 0.0;
    let half99 = shape
        .iter()
        .position(|v| {
            acc += v;
            acc >= 0.99 * total
        })
        .unwrap() as f64
        / steps as f64;
    let bw99 = 2.0 * half99 * rs;
    assert!((bw99 / rs - 1.167).abs() < 0.002);
    for (i, (f, m)) in frames.iter().enumerate() {
        let r = detect(&mut b, f, *m);
        assert_eq!(r.count(), 1, "frame {i}: {:?}", r.records);
        let e = &r.records[1];
        for (key, l) in [
            ("bw3_hz", 3.0),
            ("bw6_hz", 6.0),
            ("bw10_hz", 10.0),
            ("bw20_hz", 20.0),
        ] {
            let got = fig(e, key).unwrap() / BIN_HZ;
            assert!(
                (got - bw(l)).abs() <= 2.0,
                "frame {i}: {key} {got} vs {}",
                bw(l)
            );
        }
        let got99 = fig(e, "bw99_hz").unwrap() / BIN_HZ;
        assert!(
            (got99 - bw99).abs() <= 2.0,
            "frame {i}: bw99 {got99} vs {bw99}"
        );
        for key in ["center_hz", "centroid_hz"] {
            let got = fig(e, key).unwrap() / BIN_HZ;
            assert!((got - offset).abs() <= 0.5, "frame {i}: {key} {got}");
        }
        assert!(fig(e, "ripple_db").unwrap() <= 3.0, "frame {i}: {e}");
        // The SNR over the extent of the rule: the bins around the peak at or above the floor.
        let kp = (0..N)
            .filter(|&k| f[k].is_finite())
            .max_by(|&p, &q| f[p].total_cmp(&f[q]))
            .unwrap();
        let (mut lo, mut hi) = (kp, kp);
        while lo > 0 && f[lo - 1] >= r.floor[lo - 1] {
            lo -= 1;
        }
        while hi + 1 < N && f[hi + 1] >= r.floor[hi + 1] {
            hi += 1;
        }
        let flat = 10f64.powf((ln + 40.0) / 10.0);
        let noise_bin = 10f64.powf(ln / 10.0);
        let s: f64 = (lo..=hi)
            .map(|k| flat * raised_cosine(a, (k as f64 - N as f64 / 2.0 - offset) / rs))
            .sum();
        let want = 10.0 * (s / (noise_bin * (hi - lo + 1) as f64)).log10();
        let got = fig(e, "snr_db").unwrap();
        assert!((got - want).abs() <= 1.0, "frame {i}: snr {got} vs {want}");
    }
}

#[test]
fn the_widths_drop_out_as_the_snr_falls() {
    let keys = [
        "center_hz",
        "peak_hz",
        "centroid_hz",
        "peak_db",
        "floor_db",
        "snr_db",
        "bw3_hz",
        "bw6_hz",
        "bw10_hz",
        "bw20_hz",
        "bw99_hz",
        "ripple_db",
    ];
    for (above, nulls) in [
        (35.0, &[][..]),
        (25.0, &["bw20_hz"][..]),
        (18.0, &["bw10_hz", "bw20_hz", "bw99_hz", "ripple_db"][..]),
    ] {
        let (frames, _) = qpsk_frames(above, 4, 64, 14);
        let mut b = detect_block(&detect_cfg(N));
        // Every frame, the first included.
        for (i, (f, m)) in frames.iter().enumerate() {
            let r = detect(&mut b, f, *m);
            assert_eq!(r.count(), 1, "{above} dB, frame {i}: {:?}", r.records);
            let e = &r.records[1];
            for key in keys {
                assert_eq!(
                    e[key].is_null(),
                    nulls.contains(&key),
                    "{above} dB, frame {i}: {key} in {e}"
                );
            }
        }
    }
    let (frames, _) = qpsk_frames(8.0, 4, 64, 15);
    let mut b = detect_block(&detect_cfg(N));
    for (f, m) in &frames {
        assert_eq!(detect(&mut b, f, *m).count(), 0);
    }
}

// ------------------------------------------------------------------ emission_detect 5 to 8

#[test]
fn white_noise_raises_at_most_one_false_alarm_in_1000_frames() {
    let frames = spectrum(&noise(1000 * N, 1e-3, 16), 1, N);
    assert_eq!(frames.len(), 1000);
    let mut b = detect_block(&detect_cfg(N));
    let alarms: usize = frames
        .iter()
        .map(|(f, m)| detect(&mut b, f, *m).count())
        .sum();
    assert!(alarms <= 1, "{alarms} false alarms");
}

#[test]
fn the_strongest_emissions_are_reported_by_falling_power() {
    let power = 1e-3;
    let ln = noise_level(power, N);
    let mut x = noise(4 * 16 * N, power, 17);
    // 20 tones 48 bins apart, 30 to 49 dB above the noise, in a shuffled order of levels.
    let order = [
        7, 13, 2, 19, 0, 11, 5, 16, 9, 3, 18, 1, 14, 6, 10, 17, 4, 12, 8, 15,
    ];
    for (i, lvl) in order.iter().enumerate() {
        add_tone(&mut x, -480.0 + 48.0 * i as f64, ln + 30.0 + *lvl as f64);
    }
    let cfg = detect_cfg(N);
    assert_eq!(cfg.max_emissions, 16);
    let mut b = detect_block(&cfg);
    let mut last = None;
    for (f, m) in spectrum(&x, 16, N) {
        last = Some(detect(&mut b, &f, m));
    }
    let r = last.unwrap();
    assert_eq!(r.count(), 16);
    assert_eq!(r.summary("detected").as_u64(), Some(20));
    assert_eq!(r.records.len(), 17);
    for w in r.figures.windows(2) {
        assert!(w[0].power > w[1].power);
    }
    // The 16 reported are the 16 strongest tones, strongest first.
    for (rank, e) in r.records[1..].iter().enumerate() {
        let bin = fig(e, "peak_hz").unwrap() / BIN_HZ;
        let i = ((bin + 480.0) / 48.0).round() as usize;
        assert_eq!(order[i], 19 - rank, "rank {}: {e}", rank + 1);
    }
}

/// A frame of `n` bins at -80 dB with the bins of `runs` at -40 dB.
fn synthetic(n: usize, runs: &[(usize, usize)]) -> Vec<f32> {
    let mut x = vec![-80.0f32; n];
    for &(a, b) in runs {
        for v in &mut x[a..=b] {
            *v = -40.0;
        }
    }
    x
}

#[test]
fn runs_closer_than_merge_bins_are_one_emission() {
    let cfg = detect_cfg(N);
    for g in 0..=cfg.merge_bins + 1 {
        let mut b = detect_block(&cfg);
        let x = synthetic(N, &[(100, 102), (103 + g, 105 + g), (500, 501)]);
        let r = detect(&mut b, &x, meta(0, 1));
        let want = if g <= cfg.merge_bins { 1 } else { 2 };
        assert_eq!(r.count(), want, "gap {g}: {:?}", r.records);
        assert_eq!(r.summary("detected").as_u64(), Some(want as u64));
        // The two bins at 500 are shorter than min_bins.
        assert!(r.figures.iter().all(|e| e.first_bin < 500));
    }
    // With min_bins 1 the single bin is an emission too.
    let mut b = detect_block(&EmissionDetectConfig { min_bins: 1, ..cfg });
    let r = detect(&mut b, &synthetic(N, &[(500, 500)]), meta(0, 1));
    assert_eq!(r.count(), 1);
}

#[test]
fn the_extremes() {
    // Silence: every bin at the floor of power_db, nothing detected.
    let frames = spectrum(&vec![Complex64::new(0.0, 0.0); 4 * N], 1, N);
    let mut b = detect_block(&detect_cfg(N));
    for (f, m) in &frames {
        let r = detect(&mut b, f, *m);
        assert_eq!(r.count(), 0);
        assert!(r.summary("level_db").is_f64());
        assert_eq!(r.summary("no_value_bins").as_u64(), Some(0));
    }
    // A full-scale tone on a bin centre: one emission at 0 dB.
    let mut x = vec![Complex64::new(0.0, 0.0); 4 * N];
    r#gen::tone(&mut x, 64.0 / N as f64, 1.0, 0.0, 0);
    let mut b = detect_block(&detect_cfg(N));
    for (f, m) in spectrum(&x, 1, N) {
        let r = detect(&mut b, &f, m);
        // The tone first; the others are spurs of the f32 arithmetic far below it.
        assert!(r.count() >= 1, "{:?}", r.records);
        assert!(fig(&r.records[1], "peak_db").unwrap().abs() <= 0.1);
        assert!(
            r.records[2..]
                .iter()
                .all(|e| fig(e, "peak_db").unwrap() < -120.0)
        );
        assert!((fig(&r.records[1], "peak_hz").unwrap() / BIN_HZ - 64.0).abs() <= 0.01);
    }
    // A frame of NaN: no floor, no level, every bin without value.
    let mut b = detect_block(&detect_cfg(N));
    let r = detect(&mut b, &vec![f32::NAN; N], meta(0, 1));
    assert_eq!(r.count(), 0);
    assert!(r.summary("level_db").is_null());
    assert_eq!(r.summary("no_value_bins").as_u64(), Some(N as u64));
    assert!(r.floor.iter().all(|v| v.is_nan()));
    // +inf and -inf inside an emission: no value, the widths end there.
    let mut b = detect_block(&detect_cfg(N));
    let mut x = synthetic(N, &[(100, 120)]);
    x[110] = -30.0;
    x[109] = f32::INFINITY;
    x[111] = f32::NEG_INFINITY;
    let r = detect(&mut b, &x, meta(0, 1));
    assert_eq!(r.count(), 1, "{:?}", r.records);
    assert_eq!(r.summary("no_value_bins").as_u64(), Some(2));
    let e = &r.records[1];
    assert_eq!(fig(e, "peak_db"), Some(-30.0));
    for key in [
        "bw3_hz",
        "bw6_hz",
        "bw10_hz",
        "bw20_hz",
        "center_hz",
        "ripple_db",
    ] {
        assert!(e[key].is_null(), "{key} in {e}");
    }
    // Frames of 1 and 16 bins.
    for n in [1usize, 16] {
        let mut b = detect_block(&detect_cfg(n));
        let mut x = vec![-80.0f32; n];
        if n > 1 {
            x[5] = -40.0;
            x[6] = -40.0;
            x[7] = -40.0;
        }
        for k in 0..3 {
            let r = detect(&mut b, &x, meta(k, 1));
            assert_eq!(r.count(), usize::from(n > 1), "{n} bins: {:?}", r.records);
            assert_eq!(r.summary("bins").as_u64(), Some(n as u64));
        }
    }
    // Emissions at both edges of the frame: their widths do not close, nothing panics.
    let mut b = detect_block(&detect_cfg(N));
    let r = detect(&mut b, &synthetic(N, &[(0, 3), (N - 3, N - 1)]), meta(0, 1));
    assert_eq!(r.count(), 2);
    for e in &r.records[1..] {
        for key in ["bw3_hz", "bw20_hz", "center_hz", "bw99_hz"] {
            assert!(e[key].is_null(), "{key} in {e}");
        }
    }
}

#[test]
fn fft_size_65536_builds_with_exact_storage_and_runs() {
    let cfg = detect_cfg(65_536);
    let bytes = EmissionDetectBlock::<VecStorage>::storage_bytes(&cfg, rate(FS)).unwrap();
    assert!(bytes > 16 * 65_536 && bytes < 17 * 65_536, "{bytes}");
    check_exact_storage(bytes, |arena| {
        EmissionDetectBlock::new(&cfg, rate(FS), arena).map(|_| ())
    });
    let fcfg = floor_cfg(65_536);
    let fbytes = NoiseFloorBlock::<VecStorage>::storage_bytes(&fcfg, rate(FS)).unwrap();
    check_exact_storage(fbytes, |arena| {
        NoiseFloorBlock::new(&fcfg, rate(FS), arena).map(|_| ())
    });
    let mut b = detect_block(&cfg);
    let x = synthetic(65_536, &[(1000, 1010), (40_000, 40_100)]);
    let r = detect(&mut b, &x, meta(0, 1));
    assert_eq!(r.count(), 2);
}

#[test]
fn the_storage_at_the_defaults() {
    let fb = NoiseFloorBlock::<VecStorage>::storage_bytes(&floor_cfg(N), rate(FS)).unwrap();
    assert_eq!(fb, 12_544);
    let db = EmissionDetectBlock::<VecStorage>::storage_bytes(&detect_cfg(N), rate(FS)).unwrap();
    assert_eq!(db, 12_544 + 4 * N + 16 * 112);
    check_exact_storage(db, |arena| {
        EmissionDetectBlock::new(&detect_cfg(N), rate(FS), arena).map(|_| ())
    });
}

// ----------------------------------------------------------------- emission_detect 10

/// The emissions of §2 in `f64` from a frame and its floor: (P, first bin, the figures in
/// bins and dB: centre, peak, centroid, peak dB, floor dB, SNR, bw3, bw6, bw10, bw20, bw99,
/// ripple), NaN where not valid, by rank.
#[allow(clippy::large_stack_frames, reason = "a test model, run on the host")]
fn emissions_model(x: &[f32], n: &[f32], cfg: &EmissionDetectConfig) -> (usize, Vec<[f64; 14]>) {
    let len = x.len();
    let xv = |k: usize| f64::from(x[k]);
    let nv = |k: usize| f64::from(n[k]);
    let fin = |k: usize| x[k].is_finite();
    let det: Vec<bool> = (0..len)
        .map(|k| fin(k) && n[k].is_finite() && xv(k) - nv(k) >= cfg.threshold_db)
        .collect();
    // Maximal runs, joined over gaps of at most merge_bins, kept from min_bins on.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut k = 0;
    while k < len {
        if det[k] {
            let a = k;
            while k + 1 < len && det[k + 1] {
                k += 1;
            }
            match runs.last_mut() {
                Some(last) if a - last.1 - 1 <= cfg.merge_bins => last.1 = k,
                _ => runs.push((a, k)),
            }
        }
        k += 1;
    }
    runs.retain(|r| r.1 - r.0 + 1 >= cfg.min_bins);
    let mut out = Vec::new();
    for (i, &(a, b)) in runs.iter().enumerate() {
        let lo = if i == 0 {
            0
        } else {
            (runs[i - 1].1 + a) / 2 + 1
        };
        let hi = if i + 1 == runs.len() {
            len - 1
        } else {
            (b + runs[i + 1].0) / 2
        };
        let kp = (a..=b).filter(|&k| fin(k)).fold(a, |best, k| {
            if xv(k) > xv(best) || !fin(best) {
                k
            } else {
                best
            }
        });
        let peak = xv(kp);
        let mut delta = 0.0;
        if kp >= 1 && kp + 1 < len && fin(kp - 1) && fin(kp + 1) {
            let den = xv(kp - 1) - 2.0 * peak + xv(kp + 1);
            if den < 0.0 {
                delta = (0.5 * (xv(kp - 1) - xv(kp + 1)) / den).clamp(-0.5, 0.5);
            }
        }
        let ok = |k: usize| fin(k) && n[k].is_finite() && xv(k) >= nv(k);
        let (mut r0, mut r1) = (a, b);
        while r0 > lo && ok(r0 - 1) {
            r0 -= 1;
        }
        while r1 < hi && ok(r1 + 1) {
            r1 += 1;
        }
        let s: Vec<f64> = (r0..=r1)
            .map(|k| {
                if fin(k) {
                    (10f64.powf(xv(k) / 10.0) - 10f64.powf(nv(k) / 10.0)).max(0.0)
                } else {
                    0.0
                }
            })
            .collect();
        let p: f64 = s.iter().sum();
        let q: f64 = (r0..=r1).map(|k| 10f64.powf(nv(k) / 10.0)).sum();
        let snr = 10.0 * (p / q).log10();
        let nan_unless = |v: f64, c: bool| if c { v } else { f64::NAN };
        let mut row = [f64::NAN; 14];
        row[0] = p;
        row[1] = a as f64;
        row[3] = kp as f64 + delta;
        row[5] = peak;
        row[6] = nv(kp);
        row[7] = nan_unless(snr, snr >= 3.0);
        let centroid: f64 = s
            .iter()
            .enumerate()
            .map(|(j, v)| (r0 + j) as f64 * v)
            .sum::<f64>()
            / p;
        row[4] = nan_unless(centroid, snr >= 10.0);
        let mut e10 = None;
        for (j, l_db) in [3.0, 6.0, 10.0, 20.0].iter().enumerate() {
            let l = peak - l_db;
            let mut right = None;
            for k in kp + 1..=hi {
                if !fin(k) {
                    break;
                }
                if xv(k) < l {
                    right = Some(k);
                    break;
                }
            }
            let mut left = None;
            for k in (lo..kp).rev() {
                if !fin(k) {
                    break;
                }
                if xv(k) < l {
                    left = Some(k);
                    break;
                }
            }
            if let (Some(kr), Some(kl)) = (right, left)
                && l - nv(kr) >= 10.0
                && l - nv(kl) >= 10.0
            {
                let rp = (kr - 1) as f64 + (xv(kr - 1) - l) / (xv(kr - 1) - xv(kr));
                let lp = (kl + 1) as f64 - (xv(kl + 1) - l) / (xv(kl + 1) - xv(kl));
                row[8 + j] = rp - lp;
                if j == 1 {
                    row[2] = (lp + rp) / 2.0;
                }
                if j == 2 {
                    e10 = Some((lp, rp));
                }
            }
        }
        let mut cum = 0.0;
        let (mut u0, mut u1) = (f64::NAN, f64::NAN);
        for (j, &v) in s.iter().enumerate() {
            let k = (r0 + j) as f64;
            if u0.is_nan() && v > 0.0 && cum + v >= 0.005 * p {
                u0 = k - 0.5 + (0.005 * p - cum) / v;
            }
            if u1.is_nan() && v > 0.0 && cum + v >= 0.995 * p {
                u1 = k - 0.5 + (0.995 * p - cum) / v;
            }
            cum += v;
        }
        row[12] = nan_unless(u1 - u0, snr >= 20.0 && r0 > lo && r1 < hi);
        if let Some((lp, rp)) = e10 {
            let (c, w) = ((lp + rp) / 2.0, rp - lp);
            let ks: Vec<usize> = (0..len)
                .filter(|&k| (k as f64 - c).abs() <= w / 4.0)
                .collect();
            if ks.len() >= 3 {
                let vals: Vec<f64> = ks.iter().map(|&k| xv(k)).collect();
                row[13] = vals.iter().copied().fold(f64::MIN, f64::max)
                    - vals.iter().copied().fold(f64::MAX, f64::min);
            }
        }
        out.push(row);
    }
    let detected = out.len();
    out.sort_by(|p, q| q[0].total_cmp(&p[0]).then(p[1].total_cmp(&q[1])));
    out.truncate(cfg.max_emissions);
    (detected, out)
}

#[test]
fn the_emissions_equal_their_f64_model_on_random_frames() {
    let mut rng = Pcg32::new(46310, 1);
    let n = 512;
    let cfg = EmissionDetectConfig {
        max_emissions: 6,
        ..detect_cfg(n)
    };
    let mut b = detect_block(&cfg);
    let hz = FS as f64 / n as f64;
    let mut seen = 0;
    for i in 0..60 {
        // Noise around -80 dB with up to ten raised-cosine emissions of random widths and
        // levels, and a few bins without value.
        let mut x: Vec<f64> = (0..n)
            .map(|_| -80.0 + 10.0 * (-(1.0 - rng.next_f64()).ln()).log10() / 4.0)
            .collect();
        for _ in 0..(rng.next_u32() % 10) {
            let c = rng.next_f64() * n as f64;
            let w = 1.0 + rng.next_f64() * 40.0;
            let lvl = 5.0 + rng.next_f64() * 45.0;
            for (k, v) in x.iter_mut().enumerate() {
                let sh = raised_cosine(0.5, (k as f64 - c) / w);
                if sh > 0.0 {
                    let lin = 10f64.powf(*v / 10.0) + 10f64.powf((-80.0 + lvl) / 10.0) * sh;
                    *v = 10.0 * lin.log10();
                }
            }
        }
        let mut x: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        for _ in 0..(rng.next_u32() % 3) {
            x[(rng.next_u32() as usize) % n] = f32::NAN;
        }
        let r = detect(&mut b, &x, meta(i, 4));
        let (detected, want) = emissions_model(&x, &r.floor, &cfg);
        assert_eq!(
            r.summary("detected").as_u64(),
            Some(detected as u64),
            "frame {i}"
        );
        assert_eq!(r.figures.len(), want.len(), "frame {i}");
        for (got, w) in r.figures.iter().zip(&want) {
            seen += 1;
            assert_eq!(got.first_bin as f64, w[1], "frame {i}");
            assert!((got.power - w[0]).abs() <= 1e-9 * w[0], "frame {i}");
            let bins = [
                (got.center_hz / hz + n as f64 / 2.0, w[2]),
                (got.peak_hz / hz + n as f64 / 2.0, w[3]),
                (got.centroid_hz / hz + n as f64 / 2.0, w[4]),
                (got.bw_hz[0] / hz, w[8]),
                (got.bw_hz[1] / hz, w[9]),
                (got.bw_hz[2] / hz, w[10]),
                (got.bw_hz[3] / hz, w[11]),
                (got.bw99_hz / hz, w[12]),
            ];
            let dbs = [
                (got.peak_db, w[5]),
                (got.floor_db, w[6]),
                (got.snr_db, w[7]),
                (got.ripple_db, w[13]),
            ];
            for (j, (a, e)) in bins.iter().chain(&dbs).enumerate() {
                assert_eq!(a.is_nan(), e.is_nan(), "frame {i}, figure {j}: {a} vs {e}");
                if e.is_finite() {
                    assert!((a - e).abs() <= 0.01, "frame {i}, figure {j}: {a} vs {e}");
                }
            }
        }
    }
    assert!(seen >= 100, "{seen} emissions compared");
}

// ------------------------------------------------------------------------- both

/// `spectrum` -> `noise_floor` and `emission_detect`, the samples in pieces of `plan` and the
/// packets into buffers whose sizes follow `room` (1 to 70 packets).
#[allow(clippy::large_stack_frames, reason = "a test harness, run on the host")]
fn chain(
    input: &[C32],
    plan: Option<ChunkPlan>,
    room: Option<u64>,
) -> (Vec<Vec<u32>>, Vec<Packet>) {
    let n = 256;
    let cfg = SpectrumConfig {
        fft_size: n,
        averaging: 2,
        interval_samples: Some(192),
        ..SpectrumConfig::default()
    };
    let mut spec = SpectrumBlock::<C32, _>::new(&cfg, rate(FS), &mut VecStorage).unwrap();
    let mut fl = floor_block(&NoiseFloorConfig {
        time_frames: 8,
        ..floor_cfg(n)
    });
    let dcfg = EmissionDetectConfig {
        floor: NoiseFloorConfig {
            time_frames: 8,
            ..floor_cfg(n)
        },
        max_emissions: 5,
        ..detect_cfg(n)
    };
    let mut det = detect_block(&dcfg);
    let mut rng = room.map(|s| Pcg32::new(s, 11));
    let mut floors = Vec::new();
    let mut packets = Vec::new();
    for (frame, meta) in run_frames(&mut spec, input, plan) {
        floors.push(
            floor_of(&mut fl, &frame, meta)
                .iter()
                .map(|v| v.to_bits())
                .collect(),
        );
        loop {
            let size = rng
                .as_mut()
                .map_or(70, |r| 1 + (r.next_u32() % 70) as usize);
            let mut out = vec![Packet::default(); size];
            let p = det
                .process(
                    FrameIn {
                        values: &frame,
                        meta,
                    },
                    &mut out,
                )
                .unwrap();
            packets.extend_from_slice(&out[..p.produced]);
            if p.consumed == 1 {
                break;
            }
            assert!(p.produced > 0);
        }
        // No frame, no room: nothing is consumed.
        let mut none: [Packet; 0] = [];
        let p = det
            .process(
                FrameIn {
                    values: &frame,
                    meta,
                },
                &mut none,
            )
            .unwrap();
        assert_eq!((p.consumed, p.produced), (0, 0));
        let p = det
            .process(FrameIn::none(), &mut [Packet::default(); 2])
            .unwrap();
        assert_eq!((p.consumed, p.produced), (0, 0));
    }
    (floors, packets)
}

#[test]
fn the_chain_is_independent_of_the_chunks_and_the_packet_buffers() {
    let power = 1e-3;
    let mut x = noise(30_000, power, 20);
    for t in [-40.0, 13.0, 60.0, 90.0] {
        let mut t2 = vec![Complex64::new(0.0, 0.0); x.len()];
        r#gen::tone(&mut t2, t / 256.0, 0.05, 0.0, 0);
        x = sum(&x, &t2);
    }
    let mut input = vec![C32::new(0.0, 0.0); x.len()];
    r#gen::write_as(&x, &mut input);
    let (floors, packets) = chain(&input, None, None);
    assert!(floors.len() >= 70);
    assert!(packets.len() >= 4 * floors.len());
    for (i, plan) in twenty_plans(4639).into_iter().enumerate() {
        let (f, p) = chain(&input, Some(plan), Some(i as u64));
        assert_eq!(f, floors);
        assert_eq!(p.len(), packets.len());
        for (a, b) in p.iter().zip(&packets) {
            assert_eq!((a.index, a.data()), (b.index, b.data()));
        }
    }
}

#[test]
fn the_parameters_check_their_ranges() {
    let r = rate(FS);
    let ok = |c: EmissionDetectConfig| c.validate(r).is_ok();
    let f = |c: NoiseFloorConfig| EmissionDetectConfig {
        floor: c,
        ..detect_cfg(N)
    };
    let base = floor_cfg(N);
    for (good, cfg) in [
        (
            true,
            f(NoiseFloorConfig {
                fft_size: 1,
                ..base
            }),
        ),
        (
            true,
            f(NoiseFloorConfig {
                fft_size: 65_536,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                fft_size: 0,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                fft_size: 65_537,
                ..base
            }),
        ),
        (
            true,
            f(NoiseFloorConfig {
                time_quantile: 0.05,
                ..base
            }),
        ),
        (
            true,
            f(NoiseFloorConfig {
                time_quantile: 0.5,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                time_quantile: 0.049,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                time_quantile: 0.51,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                time_quantile: f64::NAN,
                ..base
            }),
        ),
        (
            true,
            f(NoiseFloorConfig {
                time_frames: 1,
                ..base
            }),
        ),
        (
            true,
            f(NoiseFloorConfig {
                time_frames: 65_536,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                time_frames: 0,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                time_frames: 65_537,
                ..base
            }),
        ),
        (
            true,
            f(NoiseFloorConfig {
                segment_bins: 8,
                ..base
            }),
        ),
        (
            true,
            f(NoiseFloorConfig {
                segment_bins: 65_536,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                segment_bins: 7,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                segment_bins: 65_537,
                ..base
            }),
        ),
        (
            true,
            f(NoiseFloorConfig {
                occupied_db: 0.5,
                ..base
            }),
        ),
        (
            true,
            f(NoiseFloorConfig {
                occupied_db: 60.0,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                occupied_db: 0.4,
                ..base
            }),
        ),
        (
            false,
            f(NoiseFloorConfig {
                occupied_db: 60.5,
                ..base
            }),
        ),
        (
            true,
            EmissionDetectConfig {
                threshold_db: 0.5,
                ..detect_cfg(N)
            },
        ),
        (
            true,
            EmissionDetectConfig {
                threshold_db: 100.0,
                ..detect_cfg(N)
            },
        ),
        (
            false,
            EmissionDetectConfig {
                threshold_db: 0.4,
                ..detect_cfg(N)
            },
        ),
        (
            false,
            EmissionDetectConfig {
                threshold_db: 101.0,
                ..detect_cfg(N)
            },
        ),
        (
            true,
            EmissionDetectConfig {
                min_bins: 1,
                ..detect_cfg(N)
            },
        ),
        (
            true,
            EmissionDetectConfig {
                min_bins: 65_536,
                ..detect_cfg(N)
            },
        ),
        (
            false,
            EmissionDetectConfig {
                min_bins: 0,
                ..detect_cfg(N)
            },
        ),
        (
            false,
            EmissionDetectConfig {
                min_bins: 65_537,
                ..detect_cfg(N)
            },
        ),
        (
            true,
            EmissionDetectConfig {
                merge_bins: 0,
                ..detect_cfg(N)
            },
        ),
        (
            true,
            EmissionDetectConfig {
                merge_bins: 65_536,
                ..detect_cfg(N)
            },
        ),
        (
            false,
            EmissionDetectConfig {
                merge_bins: 65_537,
                ..detect_cfg(N)
            },
        ),
        (
            true,
            EmissionDetectConfig {
                max_emissions: 1,
                ..detect_cfg(N)
            },
        ),
        (
            true,
            EmissionDetectConfig {
                max_emissions: 64,
                ..detect_cfg(N)
            },
        ),
        (
            false,
            EmissionDetectConfig {
                max_emissions: 0,
                ..detect_cfg(N)
            },
        ),
        (
            false,
            EmissionDetectConfig {
                max_emissions: 65,
                ..detect_cfg(N)
            },
        ),
        (
            true,
            EmissionDetectConfig {
                level_quantile: 0.0,
                ..detect_cfg(N)
            },
        ),
        (
            true,
            EmissionDetectConfig {
                level_quantile: 1.0,
                ..detect_cfg(N)
            },
        ),
        (
            false,
            EmissionDetectConfig {
                level_quantile: -0.1,
                ..detect_cfg(N)
            },
        ),
        (
            false,
            EmissionDetectConfig {
                level_quantile: 1.1,
                ..detect_cfg(N)
            },
        ),
    ] {
        assert_eq!(ok(cfg), good, "{cfg:?}");
        assert_eq!(
            cfg.floor.validate(r).is_ok(),
            good || cfg.floor == base,
            "{cfg:?}"
        );
    }
    // The rate: up to 2^32 Hz for both, from 1 Hz for emission_detect.
    let top = sdrk_kernels::Rate::hz(1 << 32).unwrap();
    let above = sdrk_kernels::Rate::hz((1 << 32) + 1).unwrap();
    assert!(detect_cfg(N).validate(top).is_ok() && base.validate(top).is_ok());
    assert!(detect_cfg(N).validate(above).is_err() && base.validate(above).is_err());
    let slow = sdrk_kernels::Rate::new(1, 2).unwrap();
    assert!(detect_cfg(N).validate(slow).is_err() && base.validate(slow).is_ok());
    assert!(detect_cfg(N).validate(rate(1)).is_ok());
}

#[test]
fn run_time_changes_apply_from_the_next_frame_and_reset_restarts() {
    let power = 1e-3;
    let ln = noise_level(power, N);
    let mut x = noise(12 * N, power, 21);
    add_tone(&mut x, 33.0, ln + 25.0);
    add_tone(&mut x, -200.0, ln + 15.0);
    let frames = spectrum(&x, 1, N);
    let records = |b: &mut EmissionDetectBlock<VecStorage>, f: &(Vec<f32>, FrameMeta)| {
        detect(b, &f.0, f.1).records
    };
    // The detection parameters: after the change the frames equal those of a block that had
    // the new value from the start (the floor does not depend on them).
    for (name, value, set) in [
        (
            "threshold_db",
            ParamValue::F64(20.0),
            EmissionDetectConfig {
                threshold_db: 20.0,
                ..detect_cfg(N)
            },
        ),
        (
            "min_bins",
            ParamValue::I64(8),
            EmissionDetectConfig {
                min_bins: 8,
                ..detect_cfg(N)
            },
        ),
        (
            "merge_bins",
            ParamValue::I64(0),
            EmissionDetectConfig {
                merge_bins: 0,
                ..detect_cfg(N)
            },
        ),
        (
            "level_quantile",
            ParamValue::F64(0.9),
            EmissionDetectConfig {
                level_quantile: 0.9,
                ..detect_cfg(N)
            },
        ),
    ] {
        let mut a = detect_block(&detect_cfg(N));
        let mut fresh = detect_block(&set);
        let mut plain = detect_block(&detect_cfg(N));
        for (i, f) in frames.iter().enumerate() {
            if i == 4 {
                a.set_param(name, value).unwrap();
                assert_eq!(a.param(name).unwrap(), value);
            }
            let (got, new, old) = (
                records(&mut a, f),
                records(&mut fresh, f),
                records(&mut plain, f),
            );
            if i < 4 {
                assert_eq!(got, old, "{name}, frame {i}");
            } else {
                assert_eq!(got, new, "{name}, frame {i}");
            }
        }
    }
    // The floor parameters change the next frame on, not the one before.
    for (name, value) in [
        ("time_quantile", ParamValue::F64(0.1)),
        ("time_frames", ParamValue::I64(2)),
        ("occupied_db", ParamValue::F64(0.5)),
    ] {
        let mut a = floor_block(&floor_cfg(N));
        let mut plain = floor_block(&floor_cfg(N));
        let mut d = detect_block(&detect_cfg(N));
        let mut changed = false;
        for (i, (f, m)) in frames.iter().enumerate() {
            if i == 4 {
                a.set_param(name, value).unwrap();
                d.set_param(name, value).unwrap();
                assert_eq!(a.param(name).unwrap(), value);
                assert_eq!(d.param(name).unwrap(), value);
            }
            let (got, old) = (floor_of(&mut a, f, *m), floor_of(&mut plain, f, *m));
            assert_eq!(detect(&mut d, f, *m).floor, got, "{name}, frame {i}");
            if i < 4 {
                assert_eq!(got, old, "{name}, frame {i}");
            } else {
                changed |= got != old;
            }
        }
        assert!(changed, "{name} changed nothing");
    }
    // The build parameters are read-only at run time.
    let mut d = detect_block(&detect_cfg(N));
    let mut a = floor_block(&floor_cfg(N));
    for (name, value) in [
        ("fft_size", ParamValue::I64(512)),
        ("segment_bins", ParamValue::I64(32)),
        ("bias", ParamValue::Choice(1)),
        ("max_emissions", ParamValue::I64(4)),
    ] {
        assert_eq!(
            d.set_param(name, value),
            Err(Error::ReadOnlyParameter),
            "{name}"
        );
        if name != "max_emissions" {
            assert_eq!(
                a.set_param(name, value),
                Err(Error::ReadOnlyParameter),
                "{name}"
            );
        }
    }
    // reset: the frames after it equal those of a fresh block.
    let mut fresh = detect_block(&detect_cfg(N));
    let mut ffresh = floor_block(&floor_cfg(N));
    for (i, f) in frames.iter().enumerate() {
        if i == 6 {
            d.reset();
            a.reset();
        }
        let got = records(&mut d, f);
        let fl = floor_of(&mut a, &f.0, f.1);
        if i >= 6 {
            assert_eq!(got, records(&mut fresh, f), "frame {i}");
            assert_eq!(fl, floor_of(&mut ffresh, &f.0, f.1), "frame {i}");
        }
    }
    // reset in the middle of the packets of a frame drops them.
    let mut d = detect_block(&detect_cfg(N));
    let mut one = [Packet::default(); 1];
    let p = d
        .process(
            FrameIn {
                values: &frames[0].0,
                meta: frames[0].1,
            },
            &mut one,
        )
        .unwrap();
    assert_eq!((p.consumed, p.produced), (0, 1));
    d.reset();
    let mut fresh = detect_block(&detect_cfg(N));
    assert_eq!(records(&mut d, &frames[1]), records(&mut fresh, &frames[1]));
}

#[test]
fn frames_of_another_length_are_length_mismatch() {
    let mut d = detect_block(&detect_cfg(64));
    let mut out = [Packet::default(); 4];
    let e = d
        .process(
            FrameIn {
                values: &[0.0; 63],
                meta: meta(0, 1),
            },
            &mut out,
        )
        .unwrap_err();
    assert!(matches!(e, Error::Core(_)), "{e:?}");
    let mut a = floor_block(&floor_cfg(64));
    let mut y = [0.0f32; 64];
    let mut m = None;
    let e = a
        .process(
            FrameIn {
                values: &[0.0; 65],
                meta: meta(0, 1),
            },
            FrameOut {
                values: &mut y,
                meta: &mut m,
            },
        )
        .unwrap_err();
    assert!(matches!(e, Error::Core(_)), "{e:?}");
}
