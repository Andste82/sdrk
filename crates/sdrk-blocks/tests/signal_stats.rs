//! The block `SignalStatsBlock` at 1 MHz (the tests of the specification; seeds 4621 on): a
//! tone, noise, two tones, DC, an IQ imbalance of noise and QPSK, BPSK and a real signal,
//! clipping by hand and of the integer codes, an on-off envelope and a level ramp, the level
//! records, `cq15` against `c32`, the extremes, the chunk invariance with 20 plans of input and
//! output room, and the checks of the configuration.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::large_stack_frames,
    clippy::many_single_char_names,
    clippy::type_complexity
)]

mod common;

use common::VecStorage;
use num_complex::Complex64;
use sdrk_blocks::{
    Block, Error, Packet, ParamValue, SignalPowerFigures, SignalShapeFigures, SignalStatsBlock,
    SignalStatsConfig, SignalStatsSample,
};
use sdrk_core::kernels::convert::Convert;
use sdrk_core::kernels::dot::DotReal;
use sdrk_core::kernels::iq_moments::IqMoments;
use sdrk_io::formats;
use sdrk_kernels::{C32, CQ15, Rate, Ratio, RatioKind, Sdrk};
use sdrk_testkit::r#gen::{self as signals, Psk, PskTest};
use sdrk_testkit::impair::{Impairment, IqImbalance};
use sdrk_testkit::{ChunkPlan, Pcg32};
use serde_json::Value;

const FS: u64 = 1_000_000;

fn rate() -> Rate {
    Rate::hz(FS).unwrap()
}

fn block<T: SignalStatsSample>(cfg: &SignalStatsConfig) -> SignalStatsBlock<T, VecStorage>
where
    Sdrk: IqMoments<T> + DotReal<f32>,
{
    SignalStatsBlock::new(cfg, rate(), &mut VecStorage).unwrap()
}

/// Runs the block over `x` in the chunks of `chunks`, each call with the room of `room`
/// packets; returns the packets and the figures of every interval.
fn run<T: SignalStatsSample>(
    b: &mut SignalStatsBlock<T, VecStorage>,
    x: &[T],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn Iterator<Item = usize>,
) -> (Vec<Packet>, Vec<(SignalPowerFigures, SignalShapeFigures)>)
where
    Sdrk: IqMoments<T> + DotReal<f32>,
{
    let mut out = Vec::new();
    let mut figs = Vec::new();
    let mut pos = 0usize;
    let mut idle = 0;
    loop {
        let n = chunks.next().unwrap().min(x.len() - pos);
        let mut buf = vec![Packet::default(); room.next().unwrap()];
        let before = b.last_interval().copied();
        let p = b.process(&x[pos..pos + n], &mut buf).unwrap();
        out.extend_from_slice(&buf[..p.produced]);
        pos += p.consumed;
        let now = b.last_interval().copied();
        if let Some(f) = now
            && before.map(|b| b.0.index) != Some(f.0.index)
        {
            figs.push(f);
        }
        idle = if p.consumed == 0 && p.produced == 0 {
            idle + 1
        } else {
            0
        };
        assert!(idle < 3, "no progress");
        if pos == x.len() && p.produced == 0 && n == 0 {
            break;
        }
    }
    (out, figs)
}

/// [`run`] in calls of 10 000 samples with room for 64 packets: the figures of the intervals
/// and the records as JSON.
fn stats<T: SignalStatsSample>(
    cfg: &SignalStatsConfig,
    x: &[T],
) -> (
    Vec<(SignalPowerFigures, SignalShapeFigures)>,
    Vec<(u64, Value)>,
)
where
    Sdrk: IqMoments<T> + DotReal<f32>,
{
    let mut b = block::<T>(cfg);
    let (packets, figs) = run(
        &mut b,
        x,
        &mut std::iter::repeat(10_000),
        &mut std::iter::repeat(64),
    );
    let recs = packets
        .iter()
        .map(|p| (p.index, serde_json::from_slice(p.data()).unwrap()))
        .collect();
    (figs, recs)
}

fn c32(x: &[Complex64]) -> Vec<C32> {
    let mut out = vec![C32::default(); x.len()];
    signals::write_as(x, &mut out);
    out
}

fn cq15(x: &[Complex64]) -> Vec<CQ15> {
    let mut out = vec![CQ15::default(); x.len()];
    signals::write_as(x, &mut out);
    out
}

fn tone(n: usize, freq: f64, amp: f64) -> Vec<Complex64> {
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    signals::tone(&mut x, freq, amp, 0.3, 0);
    x
}

fn noise(n: usize, power: f64, seed: u64) -> Vec<Complex64> {
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    signals::noise(&mut x, &mut Pcg32::new(seed, 7), power);
    x
}

fn psk(n: usize, modulation: Psk, seed: u64) -> Vec<Complex64> {
    let g = PskTest::new(modulation, 4.0, 0.35);
    let mut rng = Pcg32::new(seed, 3);
    let bits: Vec<u8> = (0..n / 2 + 64)
        .map(|_| (rng.next_u32() & 1) as u8)
        .collect();
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    g.generate(&bits, 0, &mut x);
    // About -6 dBFS.
    x.iter().map(|v| v * 0.5).collect()
}

/// One interval of 1 s: its figures.
fn one<T: SignalStatsSample>(x: &[T]) -> (SignalPowerFigures, SignalShapeFigures)
where
    Sdrk: IqMoments<T> + DotReal<f32>,
{
    let (figs, _) = stats(&SignalStatsConfig::default(), x);
    assert_eq!(figs.len(), x.len() / FS as usize);
    *figs.last().unwrap()
}

fn near(got: Option<f64>, want: f64, tol: f64, what: &str) {
    let g = got.unwrap_or_else(|| panic!("{what}: null"));
    assert!(
        (g - want).abs() <= tol,
        "{what}: {g} against {want} ± {tol}"
    );
}

const N: usize = FS as usize;

#[test]
fn a_tone() {
    let (p, s) = one(&c32(&tone(N, 0.01, 0.5)));
    near(p.mean_dbfs, -6.0206, 0.01, "mean_dbfs");
    assert!(p.papr_db.unwrap() <= 0.01, "{p:?}");
    assert!(s.cv.unwrap() <= 1e-3, "{s:?}");
    assert_eq!((s.kurt, s.period_s, s.period_rho), (None, None, None));
    near(s.duty, 1.0, 0.0, "duty");
    near(p.peak_dbfs, -6.0206, 0.01, "peak_dbfs");
    assert_eq!((p.n, p.clip, p.bad), (1_000_000, 0, 0));
}

#[test]
fn complex_gaussian_noise() {
    let x = c32(&noise(2 * N, 1e-3, 4621));
    // The first interval (its first slice runs twice for the shift) and the second.
    let (figs, _) = stats(&SignalStatsConfig::default(), &x);
    assert_eq!(figs.len(), 2);
    for (p, s) in figs {
        near(p.mean_dbfs, -30.0, 0.05, "mean_dbfs");
        near(s.cv, 1.0, 0.01, "cv");
        near(s.kurt, 9.0, 0.5, "kurt");
        near(s.iq_amp_db, 0.0, 0.02, "iq_amp_db");
        near(s.iq_phase_deg, 0.0, 0.1, "iq_phase_deg");
        // The standard deviation of an exponential power is its mean.
        near(p.std_dbfs, -30.0, 0.1, "std_dbfs");
    }
}

#[test]
fn two_equal_tones() {
    let mut x = tone(N, 0.0, 0.25);
    for (a, b) in x.iter_mut().zip(tone(N, 1.0 / 64.0, 0.25)) {
        *a += b;
    }
    let (p, _) = one(&c32(&x));
    near(p.papr_db, 3.0103, 0.02, "papr_db");
}

#[test]
fn a_tone_with_dc() {
    let x: Vec<Complex64> = tone(N, 0.0123, 0.5)
        .into_iter()
        .map(|v| v + Complex64::new(0.01, 0.02))
        .collect();
    let (_, s) = one(&c32(&x));
    near(s.dc_i, 0.01, 1e-4, "dc_i");
    near(s.dc_q, 0.02, 1e-4, "dc_q");
    near(s.dc_db, 10.0 * (5e-4f64 / 0.2505).log10(), 0.05, "dc_db");
}

#[test]
fn an_iq_imbalance_of_noise_and_qpsk() {
    for (what, x) in [
        ("noise", noise(N, 1e-2, 4622)),
        ("qpsk", psk(N, Psk::Qpsk, 4623)),
    ] {
        let mut y = Vec::new();
        IqImbalance::new(0.5, 3.0).unwrap().process(&x, &mut y);
        let (_, s) = one(&c32(&y));
        near(s.iq_amp_db, 0.5, 0.02, what);
        near(s.iq_phase_deg, 3.0, 0.1, what);
        // Without the imbalance: none.
        let (_, s) = one(&c32(&x));
        near(s.iq_amp_db, 0.0, 0.02, what);
        near(s.iq_phase_deg, 0.0, 0.1, what);
    }
}

#[test]
fn bpsk_and_a_real_signal_have_no_imbalance() {
    let real: Vec<Complex64> = noise(N, 1e-2, 4624)
        .into_iter()
        .map(|v| Complex64::new(v.re, 0.0))
        .collect();
    for (what, x) in [("bpsk", psk(N, Psk::Bpsk, 4625)), ("real", real)] {
        let (p, s) = one(&c32(&x));
        assert_eq!((s.iq_amp_db, s.iq_phase_deg), (None, None), "{what}");
        assert!(p.mean_dbfs.is_some(), "{what}");
    }
}

#[test]
fn a_clamped_tone_counts_its_clamped_samples() {
    let x: Vec<C32> = c32(&tone(N, 0.00731, 1.2))
        .into_iter()
        .map(|v| C32::new(v.re.clamp(-1.0, 1.0), v.im.clamp(-1.0, 1.0)))
        .collect();
    let want = x
        .iter()
        .filter(|v| v.re.abs() >= 1.0 || v.im.abs() >= 1.0)
        .count() as u64;
    let cfg = SignalStatsConfig {
        clip_level: 1.0,
        ..SignalStatsConfig::default()
    };
    let (figs, recs) = stats(&cfg, &x);
    assert!(want > 100_000);
    assert_eq!(figs[0].0.clip, want);
    // The level records count the same samples.
    let level: u64 = recs
        .iter()
        .filter(|(_, v)| v["type"] == "level")
        .map(|(_, v)| v["clip"].as_u64().unwrap())
        .sum();
    assert_eq!(level, want);
    near(figs[0].0.peak_dbfs, 0.0, 1e-9, "peak_dbfs");
}

#[test]
fn clip_level_counts_the_integer_codes_it_names() {
    // Every code of cu8 and cs8 as the real part, the code nearest 0 as the imaginary part:
    // 0.99 counts the two extremes of cu8 (±0.996) and the three largest magnitudes of cs8
    // (-1.0, ±0.992), and no other code (the next magnitudes are 0.988 and 0.984).
    let cfg = SignalStatsConfig {
        interval_s: 0.0,
        level_rate_hz: 1000.0,
        ..SignalStatsConfig::default()
    };
    for (format, clipped) in [
        (formats::CU8, vec![0u8, 255]),
        (formats::CS8, vec![0x80u8, 0x81, 0x7f]),
    ] {
        let value = |code: u8| {
            let mut v = [C32::default()];
            Sdrk.convert(&format, &[code, code], &mut v).unwrap();
            f64::from(v[0].re)
        };
        let mid = (0..=255u8)
            .min_by(|&a, &b| value(a).abs().total_cmp(&value(b).abs()))
            .unwrap();
        for code in 0..=255u8 {
            let bytes: Vec<u8> = (0..1000).flat_map(|_| [code, mid]).collect();
            let mut x = vec![C32::default(); 1000];
            Sdrk.convert(&format, &bytes, &mut x).unwrap();
            let mut b = block::<C32>(&cfg);
            let mut out = vec![Packet::default(); 2];
            b.process(&x, &mut out).unwrap();
            let want = if clipped.contains(&code) { 1000 } else { 0 };
            assert_eq!(b.last_level().unwrap().clip, want, "{format:?} code {code}");
        }
    }
}

/// The on-off square wave: 25 % on at 0 dBFS, off at -60 dBFS noise, period 10 ms.
fn square(n: usize, seed: u64) -> Vec<Complex64> {
    let mut x = noise(n, 1e-6, seed);
    let on = tone(n, 0.0371, 1.0);
    for (i, v) in x.iter_mut().enumerate() {
        if i % 10_000 < 2_500 {
            *v += on[i];
        }
    }
    x
}

#[test]
fn an_on_off_envelope() {
    let x = c32(&square(N, 4626));
    // With envelope steps that divide the edges (D = 500 for 2000 points), the defaults
    // otherwise.
    let cfg = SignalStatsConfig {
        period_points: 2000,
        ..SignalStatsConfig::default()
    };
    let (figs, _) = stats(&cfg, &x);
    let s = figs[0].1;
    near(s.duty, 0.25, 0.01, "duty");
    near(s.period_s, 0.01, 0.01 * 0.005, "period_s");
    assert!(s.period_rho.unwrap() >= 0.9, "{s:?}");
    // At the defaults the steps of 977 samples do not divide the period: a step across an
    // edge is on from a share of 10^(-duty_db / 10) = 0.1 on, so each edge adds up to a step.
    let (p, s) = one(&x);
    let duty = s.duty.unwrap();
    assert!(
        (0.25..=0.25 + 2.0 * 977.0 / 10_000.0).contains(&duty),
        "{duty}"
    );
    near(s.period_s, 0.01, 0.01 * 0.005, "period_s");
    assert!(s.period_rho.unwrap() >= 0.9, "{s:?}");
    assert!(s.kurt.is_some() && s.cv.is_some(), "{s:?}");
    near(
        p.mean_dbfs,
        10.0 * (0.25f64 + 1e-6).log10(),
        0.05,
        "mean_dbfs",
    );
}

#[test]
fn a_level_ramp_has_no_period() {
    let x: Vec<Complex64> = tone(N, 0.0213, 1.0)
        .into_iter()
        .enumerate()
        .map(|(i, v)| v * (0.1 + 0.4 * i as f64 / N as f64))
        .collect();
    let (_, s) = one(&c32(&x));
    assert_eq!((s.period_s, s.period_rho), (None, None), "{s:?}");
    assert!(s.cv.unwrap() > 0.1);
}

#[test]
fn the_level_records_at_25_hz() {
    let samples = 1_234_567;
    let x = c32(&square(samples, 4627));
    let (_, recs) = stats(&SignalStatsConfig::default(), &x);
    let levels: Vec<&(u64, Value)> = recs.iter().filter(|(_, v)| v["type"] == "level").collect();
    let m = 40_000usize;
    assert_eq!(levels.len(), samples / m);
    for (k, (index, v)) in levels.iter().enumerate() {
        assert_eq!(*index, (k * m) as u64);
        assert_eq!(v["n"], m);
        let step = &x[k * m..(k + 1) * m];
        let mean = step
            .iter()
            .map(|c| f64::from(c.re).powi(2) + f64::from(c.im).powi(2))
            .sum::<f64>()
            / m as f64;
        let peak = step
            .iter()
            .map(|c| f64::from(c.re.abs().max(c.im.abs())))
            .fold(0.0, f64::max);
        // The records round to 0.1 dB: the figures within 0.01 dB, the text within 0.05.
        assert!((v["mean_dbfs"].as_f64().unwrap() - 10.0 * mean.log10()).abs() <= 0.05 + 1e-9);
        assert!((v["peak_dbfs"].as_f64().unwrap() - 20.0 * peak.log10()).abs() <= 0.05 + 1e-9);
        let clip = step
            .iter()
            .filter(|c| c.re.abs() >= 0.99 || c.im.abs() >= 0.99)
            .count();
        assert_eq!(v["clip"], clip);
        assert_eq!(v["bad"], 0);
    }
    // The unrounded figures of every record: one call per level step.
    let mut b = block::<C32>(&SignalStatsConfig::default());
    let mut out = vec![Packet::default(); 64];
    for (k, step) in x.chunks_exact(m).enumerate() {
        b.process(step, &mut out).unwrap();
        let l = *b.last_level().unwrap();
        assert_eq!(l.index, (k * m) as u64);
        let mean = step
            .iter()
            .map(|c| f64::from(c.re).powi(2) + f64::from(c.im).powi(2))
            .sum::<f64>()
            / m as f64;
        let peak = step
            .iter()
            .map(|c| f64::from(c.re.abs().max(c.im.abs())))
            .fold(0.0, f64::max);
        near(l.mean_dbfs, 10.0 * mean.log10(), 0.01, "level mean_dbfs");
        near(l.peak_dbfs, 20.0 * peak.log10(), 0.01, "level peak_dbfs");
    }
    // A level record comes before the records of an interval that ends at the same sample.
    let k = recs.iter().position(|(_, v)| v["type"] == "power").unwrap();
    assert_eq!(
        (recs[k - 1].0, &recs[k - 1].1["type"]),
        (960_000, &Value::from("level"))
    );
    assert_eq!((recs[k].0, recs[k + 1].0), (0, 0));
    assert_eq!(recs[k + 1].1["type"], "shape");
    assert_eq!(
        (recs[k + 2].0, &recs[k + 2].1["type"]),
        (1_000_000, &Value::from("level"))
    );
}

/// Every figure of `q` within 0.05 dB (dB figures) or 1 % (ratios) of `c`.
fn close(
    c: &(SignalPowerFigures, SignalShapeFigures),
    q: &(SignalPowerFigures, SignalShapeFigures),
    what: &str,
) {
    let db = |a: Option<f64>, b: Option<f64>, k: &str| match (a, b) {
        (Some(a), Some(b)) => assert!((a - b).abs() <= 0.05, "{what} {k}: {a} {b}"),
        (None, None) => {}
        _ => panic!("{what} {k}: {a:?} {b:?}"),
    };
    let ratio = |a: Option<f64>, b: Option<f64>, abs: f64, k: &str| match (a, b) {
        (Some(a), Some(b)) => {
            assert!(
                (a - b).abs() <= 0.01 * a.abs().max(b.abs()) + abs,
                "{what} {k}: {a} {b}"
            );
        }
        (None, None) => {}
        _ => panic!("{what} {k}: {a:?} {b:?}"),
    };
    let (p, s) = c;
    let (pq, sq) = q;
    db(p.mean_dbfs, pq.mean_dbfs, "mean_dbfs");
    // The figures below the resolution of Q15 are those of its rounding, not of the signal:
    // the spread of a steady envelope (cv below 1e-3, where the kurtosis is not valid either;
    // a tone at -6 dBFS has a cv of 3.5e-5 from the rounding alone) and powers below -60 dBFS.
    let steady = s.cv.is_some_and(|v| v < 1e-3);
    if !steady {
        db(p.std_dbfs, pq.std_dbfs, "std_dbfs");
        ratio(s.cv, sq.cv, 1e-5, "cv");
    }
    if p.min_dbfs.is_some_and(|v| v >= -60.0) {
        db(p.min_dbfs, pq.min_dbfs, "min_dbfs");
    }
    if s.dc_db.is_some_and(|v| v >= -60.0) {
        db(s.dc_db, sq.dc_db, "dc_db");
    }
    db(p.max_dbfs, pq.max_dbfs, "max_dbfs");
    db(p.peak_dbfs, pq.peak_dbfs, "peak_dbfs");
    db(p.papr_db, pq.papr_db, "papr_db");
    db(s.iq_amp_db, sq.iq_amp_db, "iq_amp_db");
    // The DC and the phase are near 0: 1 % plus 1e-6 of the full scale (the mean of the Q15
    // rounding over 10^6 samples is near 1e-8) and 0.01 of a degree.
    ratio(s.dc_i, sq.dc_i, 1e-6, "dc_i");
    ratio(s.dc_q, sq.dc_q, 1e-6, "dc_q");
    ratio(s.iq_phase_deg, sq.iq_phase_deg, 0.01, "iq_phase_deg");
    ratio(s.kurt, sq.kurt, 0.0, "kurt");
    ratio(s.duty, sq.duty, 0.0, "duty");
    ratio(s.period_s, sq.period_s, 0.0, "period_s");
    ratio(s.period_rho, sq.period_rho, 0.0, "period_rho");
    assert_eq!((p.n, p.bad, pq.bad), (pq.n, 0, 0), "{what}");
    // The clip level of cq15 is a code, ceil(32768 clip_level): within 1 %.
    let (c, cq) = (p.clip as f64, pq.clip as f64);
    assert!((c - cq).abs() <= 0.01 * c.max(cq), "{what}: clip {c} {cq}");
}

#[test]
fn cq15_gives_the_figures_of_c32() {
    let mut noise_imb = Vec::new();
    IqImbalance::new(0.5, 3.0)
        .unwrap()
        .process(&noise(N, 1e-2, 4628), &mut noise_imb);
    let mut qpsk_imb = Vec::new();
    IqImbalance::new(0.5, 3.0)
        .unwrap()
        .process(&psk(N, Psk::Qpsk, 4634), &mut qpsk_imb);
    let mut two = tone(N, 0.0, 0.25);
    for (a, b) in two.iter_mut().zip(tone(N, 1.0 / 64.0, 0.25)) {
        *a += b;
    }
    let dc: Vec<Complex64> = tone(N, 0.0123, 0.5)
        .into_iter()
        .map(|v| v + Complex64::new(0.01, 0.02))
        .collect();
    for (what, x) in [
        ("tone", tone(N, 0.01, 0.5)),
        ("noise", noise(N, 1e-3, 4629)),
        ("two tones", two),
        ("dc", dc),
        ("noise imbalance", noise_imb),
        ("qpsk imbalance", qpsk_imb),
        ("bpsk", psk(N, Psk::Bpsk, 4635)),
        ("square", square(N, 4630)),
    ] {
        close(&one(&c32(&x)), &one(&cq15(&x)), what);
    }
}

#[test]
fn extremes_give_null_and_the_next_interval_is_valid() {
    let cfg = SignalStatsConfig {
        interval_s: 0.01,
        level_rate_hz: 1000.0,
        period_points: 64,
        ..SignalStatsConfig::default()
    };
    let n = 10_000;
    // Silence: valid figures at the floor.
    let (figs, _) = stats(&cfg, &vec![C32::default(); 2 * n]);
    let (p, s) = figs[1];
    assert_eq!(p.mean_dbfs, Some(-200.0));
    assert_eq!(
        (p.papr_db, s.dc_db, s.cv, s.kurt, s.duty),
        (None, None, None, None, None)
    );
    assert_eq!((s.iq_amp_db, s.period_s), (None, None));
    // Full scale: |re| = |im| = 1, p = 2.
    let (figs, _) = stats(&cfg, &vec![C32::new(1.0, -1.0); n]);
    let (p, _) = figs[0];
    near(p.mean_dbfs, 10.0 * 2f64.log10(), 1e-9, "full scale");
    near(p.peak_dbfs, 0.0, 1e-9, "full scale");
    assert_eq!(p.clip, n as u64);
    // NaN and infinities in one sample: every real figure of the interval null, the counts
    // stay, the next interval valid again.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = c32(&noise(3 * n, 1e-2, 4631));
        x[n + 77].im = bad;
        let (figs, recs) = stats(&cfg, &x);
        let (p, s) = figs[1];
        assert_eq!(p.bad, 1);
        assert_eq!(
            [
                p.mean_dbfs,
                p.std_dbfs,
                p.min_dbfs,
                p.max_dbfs,
                p.peak_dbfs,
                p.papr_db
            ],
            [None; 6]
        );
        assert_eq!(
            [
                s.dc_i,
                s.dc_q,
                s.dc_db,
                s.cv,
                s.kurt,
                s.iq_amp_db,
                s.iq_phase_deg,
                s.duty
            ],
            [None; 8]
        );
        assert!(figs[0].0.mean_dbfs.is_some() && figs[2].0.mean_dbfs.is_some());
        near(figs[2].1.cv, 1.0, 0.1, "after a bad sample");
        let power: Vec<&Value> = recs
            .iter()
            .filter(|(_, v)| v["type"] == "power")
            .map(|(_, v)| v)
            .collect();
        assert!(power[1]["mean_dbfs"].is_null() && power[1]["bad"] == 1);
        let level = recs
            .iter()
            .find(|(i, v)| v["type"] == "level" && *i == 10_000)
            .unwrap();
        assert!(level.1["peak_dbfs"].is_null() && level.1["mean_dbfs"].is_null());
    }
    // An empty capture: no record.
    let mut b = block::<C32>(&cfg);
    let mut out = vec![Packet::default(); 4];
    assert_eq!(b.process(&[], &mut out).unwrap().produced, 0);
    // CQ15 at the corner -32768 - 32768j: p = 2, peak 0 dBFS.
    let (figs, _) = stats(
        &cfg,
        &vec![
            CQ15 {
                re: sdrk_kernels::Q15(i16::MIN),
                im: sdrk_kernels::Q15(i16::MIN)
            };
            n
        ],
    );
    near(figs[0].0.max_dbfs, 10.0 * 2f64.log10(), 1e-9, "corner");
    near(figs[0].0.peak_dbfs, 0.0, 1e-9, "corner");
}

/// Noise with an on-off envelope over 23 intervals of 10 ms with a bad sample in one.
fn scene(seed: u64) -> Vec<C32> {
    let mut x = c32(&square(230_017, seed));
    x[91_234].re = f32::NAN;
    x
}

#[test]
fn the_records_do_not_depend_on_the_chunks_with_20_plans() {
    let x = scene(4632);
    for cfg in [
        SignalStatsConfig {
            interval_s: 0.01,
            level_rate_hz: 700.0,
            period_points: 64,
            ..SignalStatsConfig::default()
        },
        SignalStatsConfig {
            interval_s: 0.0,
            level_rate_hz: 100.0,
            ..SignalStatsConfig::default()
        },
        SignalStatsConfig {
            interval_s: 0.05,
            level_rate_hz: 0.0,
            period_points: 4096,
            ..SignalStatsConfig::default()
        },
    ] {
        let mut b = block::<C32>(&cfg);
        let (want, _) = run(
            &mut b,
            &x,
            &mut std::iter::repeat(1 << 20),
            &mut std::iter::repeat(10_000),
        );
        assert!(want.len() >= 8, "{cfg:?}: {}", want.len());
        for k in 0..20u64 {
            b.reset();
            let chunks = ChunkPlan::new(4635 + k, 1 + 2111 * k as usize);
            let room = ChunkPlan::new(4735 + k, 1 + k as usize / 4);
            let (got, _) = run(&mut b, &x, &mut chunks.sizes(), &mut room.sizes());
            assert!(got == want, "{cfg:?} plan {k}");
        }
        // A call without output room consumes up to the first record and writes nothing.
        b.reset();
        let p = b.process(&x, &mut []).unwrap();
        assert_eq!(p.produced, 0);
        assert!(p.consumed > 0 && p.consumed < x.len());
        let mut one = [Packet::default()];
        let q = b.process(&x[p.consumed..], &mut one).unwrap();
        assert_eq!(one[0], want[0]);
        assert_eq!(q.produced, 1);
    }
}

#[test]
fn a_runtime_clip_level_applies_from_the_next_call() {
    let cfg = SignalStatsConfig {
        interval_s: 0.0,
        level_rate_hz: 100.0,
        ..SignalStatsConfig::default()
    };
    // A level step of 10 000 samples at 0.995 per component: clipped at 0.99, not at 1.
    let x = vec![C32::new(0.995, 0.0); 10_000];
    let mut b = block::<C32>(&cfg);
    let mut out = vec![Packet::default(); 4];
    b.process(&x[..3000], &mut out).unwrap();
    b.set_param("clip_level", ParamValue::F64(1.0)).unwrap();
    b.process(&x[3000..], &mut out).unwrap();
    assert_eq!(b.last_level().unwrap().clip, 3000);
    assert_eq!(b.param("clip_level").unwrap(), ParamValue::F64(1.0));
    assert!(b.set_param("interval_s", ParamValue::F64(2.0)).is_err());
}

#[test]
fn the_configuration_is_checked() {
    let ok = SignalStatsConfig::default();
    assert!(ok.validate(rate()).is_ok());
    let bad = |c: SignalStatsConfig| c.validate(rate()).is_err();
    for v in [-1.0, 5e-4, 86_400.1, f64::NAN] {
        assert!(
            bad(SignalStatsConfig {
                interval_s: v,
                ..ok
            }),
            "interval_s {v}"
        );
    }
    for v in [2e-3, 86_400.0, 0.0] {
        assert!(
            !bad(SignalStatsConfig {
                interval_s: v,
                ..ok
            }),
            "interval_s {v}"
        );
    }
    for v in [-1.0, 0.05, 1000.1] {
        assert!(
            bad(SignalStatsConfig {
                level_rate_hz: v,
                ..ok
            }),
            "level_rate_hz {v}"
        );
    }
    for v in [0.1, 1000.0, 0.0] {
        assert!(
            !bad(SignalStatsConfig {
                level_rate_hz: v,
                ..ok
            }),
            "level_rate_hz {v}"
        );
    }
    for v in [63, 4097] {
        assert!(
            bad(SignalStatsConfig {
                period_points: v,
                ..ok
            }),
            "period_points {v}"
        );
    }
    for v in [64, 4096] {
        assert!(
            !bad(SignalStatsConfig {
                period_points: v,
                ..ok
            }),
            "period_points {v}"
        );
    }
    for v in [0.49, 1.01] {
        assert!(
            bad(SignalStatsConfig {
                clip_level: v,
                ..ok
            }),
            "clip_level {v}"
        );
    }
    for v in [0.09, 60.1] {
        assert!(bad(SignalStatsConfig { duty_db: v, ..ok }), "duty_db {v}");
    }
    for v in [0.5, 1.0] {
        let c = SignalStatsConfig {
            clip_level: v,
            ..ok
        };
        assert!(!bad(c), "clip_level {v}");
    }
    for v in [0.1, 60.0] {
        assert!(!bad(SignalStatsConfig { duty_db: v, ..ok }), "duty_db {v}");
    }
    // Both grids off.
    assert!(matches!(
        SignalStatsConfig {
            interval_s: 0.0,
            level_rate_hz: 0.0,
            ..ok
        }
        .validate(rate()),
        Err(Error::InvalidParameter { .. })
    ));
    // The derived sample ranges: an interval of 1023 samples, 1024 samples; a level record of
    // 15 and 16 samples.
    let at = |hz: u64, c: SignalStatsConfig| c.validate(Rate::hz(hz).unwrap());
    let ms = SignalStatsConfig {
        interval_s: 1e-3,
        ..ok
    };
    assert!(matches!(
        at(1_023_000, ms),
        Err(Error::InvalidParameter { .. })
    ));
    assert!(
        at(
            1_024_000,
            SignalStatsConfig {
                level_rate_hz: 1000.0,
                ..ms
            }
        )
        .is_ok()
    );
    let fast = SignalStatsConfig {
        level_rate_hz: 1000.0,
        interval_s: 0.0,
        ..ok
    };
    assert!(matches!(
        at(15_000, fast),
        Err(Error::InvalidParameter { .. })
    ));
    assert!(at(16_000, fast).is_ok());
    // 2^40 samples at most.
    let long = SignalStatsConfig {
        interval_s: 86_400.0,
        ..ok
    };
    assert!(matches!(
        at(20_000_000, long),
        Err(Error::InvalidParameter { .. })
    ));
    assert!(at(12_000_000, long).is_ok());
    // set and get by name.
    let mut c = ok;
    c.set("period_points", ParamValue::I64(256)).unwrap();
    c.set("duty_db", ParamValue::F64(20.0)).unwrap();
    assert_eq!(c.get("period_points").unwrap(), ParamValue::I64(256));
    assert_eq!(c.get("duty_db").unwrap(), ParamValue::F64(20.0));
    assert!(c.set("clip_level", ParamValue::F64(0.2)).is_err());
    assert!(c.set("nothing", ParamValue::F64(0.2)).is_err());
}

#[test]
fn the_timing_and_the_storage() {
    let b = block::<C32>(&SignalStatsConfig::default());
    let t = b.timing();
    // 2 / 1e6 + 1 / 40 000.
    let r = Ratio::new(2 * 40_000 + 1_000_000, 1_000_000 * 40_000).unwrap();
    assert_eq!(t.kind, RatioKind::Packets { max_per_input: r });
    assert_eq!(b.grid(), (1_000_000, 40_000, 977, 1023));
    let cfg = SignalStatsConfig::default();
    // The envelope series and the longest slice, 977 samples.
    let bytes = SignalStatsBlock::<C32, VecStorage>::storage_bytes(&cfg, rate()).unwrap();
    assert!(
        (1023 * 4 + 977 * 8..1023 * 4 + 977 * 8 + 64).contains(&bytes),
        "{bytes}"
    );
    let q = SignalStatsBlock::<CQ15, VecStorage>::storage_bytes(&cfg, rate()).unwrap();
    assert!(q >= 1023 * 4 + 977 * 4 && q < bytes, "{q}");
    let level = SignalStatsConfig {
        interval_s: 0.0,
        ..cfg
    };
    let bytes = SignalStatsBlock::<C32, VecStorage>::storage_bytes(&level, rate()).unwrap();
    assert!(bytes <= 4096 * 8 + 16, "{bytes}");
}

#[test]
fn reset_starts_over() {
    let cfg = SignalStatsConfig {
        interval_s: 0.01,
        level_rate_hz: 1000.0,
        ..SignalStatsConfig::default()
    };
    let x = c32(&square(25_000, 4633));
    let mut b = block::<C32>(&cfg);
    let mut out = vec![Packet::default(); 64];
    let first = b.process(&x[..10_500], &mut out).unwrap();
    let a: Vec<Packet> = out[..first.produced].to_vec();
    b.reset();
    let again = b.process(&x[..10_500], &mut out).unwrap();
    assert_eq!(out[..again.produced], a[..]);
    assert_eq!(a[0].index, 0);
}

#[test]
fn the_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SignalStatsBlock<C32, VecStorage>>();
    assert_send_sync::<SignalStatsBlock<CQ15, VecStorage>>();
}
