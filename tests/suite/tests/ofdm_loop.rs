//! `ofdm_mod` into `ofdm_demod` with the numbers of DAB transmission mode I, and what the
//! transmitted signal looks like.
//!
//! - Seed 996: 20 frames of random bits come back without an error; the bit error rate in white
//!   noise against the theory of differentially detected QPSK.
//! - Seed 997: a window on the edges of the symbols changes no soft bit; the spectrum outside the
//!   carriers with and without it, by Welch's method (the block `spectrum`), against the theory of
//!   the pulse and beside the masks of EN 302 077; the drift of `differential_mod` over 10^5
//!   steps of QPSK, and of any phase, without a frame.
//!
//! `--nocapture` prints the measured values.
#![cfg(feature = "std")]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::large_stack_frames,
    clippy::print_stderr
)]

#[path = "common/ofdm.rs"]
mod common;
#[path = "../../../crates/sdrk-blocks/tests/common/dab.rs"]
mod dab;

use common::{FRAME_BITS, composite, errors, receive, theory};
use core::f64::consts::PI;
use num_complex::Complex64;
use sdrk_blocks::{
    Block, DifferentialModBlock, DifferentialModConfig, FrameOut, LanesMut, LanesRef, OfdmModBlock,
    SpectrumBlock, SpectrumConfig, SpectrumWindow, SymbolMapBlock, SymbolMapConfig,
    SymbolMapConstellation,
};
use sdrk_kernels::{C32, Rate};
use sdrk_proto::dab::MODE_I;
use sdrk_suite::VecStorage;
use sdrk_testkit::Pcg32;
use sdrk_testkit::impair::{Awgn, Impairment};

const N: usize = MODE_I.fft_size;
const START: u32 = 0x8000_0000;

/// The transmitter with an edge window of `window_len` samples.
fn modulator(window_len: usize) -> OfdmModBlock<VecStorage> {
    let mut cfg = dab::ofdm_mod();
    cfg.from_lanes.window_len = window_len;
    OfdmModBlock::new(&cfg, Rate::hz(2_400_000).unwrap(), &mut VecStorage).unwrap()
}

fn random_bits(rng: &mut Pcg32) -> Vec<bool> {
    (0..FRAME_BITS).map(|_| rng.next_u32() >> 31 == 1).collect()
}

/// One frame of samples for the bits of one frame.
fn transmit(block: &mut OfdmModBlock<VecStorage>, bits: &[bool]) -> Vec<C32> {
    let soft: Vec<f32> = bits.iter().map(|b| if *b { 1.0 } else { -1.0 }).collect();
    let mut x = vec![C32::default(); MODE_I.frame_len()];
    let p = block.process(&soft, &mut x).unwrap();
    assert_eq!((p.consumed, p.produced), (soft.len(), x.len()));
    x
}

fn wide(v: C32) -> Complex64 {
    Complex64::new(v.re.into(), v.im.into())
}

fn norm(v: Complex64) -> f64 {
    v.re.hypot(v.im)
}

/// `exp(j 2 pi t)`.
fn turn(t: f64) -> Complex64 {
    Complex64::new((2.0 * PI * t).cos(), (2.0 * PI * t).sin())
}

fn bits_of(v: &[C32]) -> Vec<(u32, u32)> {
    v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect()
}

#[test]
fn twenty_frames_come_back() {
    let mut rng = Pcg32::new(996, 1);
    let mut tx = modulator(0);
    let mut rx = composite(&dab::ofdm_demod());
    for frame in 0..20u64 {
        let bits = random_bits(&mut rng);
        let (soft, tags) = receive(&mut rx, &transmit(&mut tx, &bits));
        assert_eq!(errors(&soft, &bits), 0, "frame {frame}");
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0].data(), (START | 1).to_le_bytes());
        assert_eq!(tags[0].index, frame * FRAME_BITS as u64);
    }
}

#[test]
fn the_error_rate_in_noise_is_that_of_the_theory() {
    let mut rng = Pcg32::new(996, 2);
    // More frames where the errors are few.
    for (k, (esn0_db, frames)) in [(4.0, 1), (6.0, 1), (8.0, 2), (10.0, 4), (12.0, 20)]
        .into_iter()
        .enumerate()
    {
        // The carriers have the magnitude 1 behind the plain sum of the receiver, the noise there
        // the power 2 N sigma^2.
        let sigma = (0.5 / N as f64 / 10f64.powf(esn0_db / 10.0)).sqrt();
        let mut channel = Awgn::new(sigma, 996 + k as u64).unwrap();
        let mut tx = modulator(0);
        let mut rx = composite(&dab::ofdm_demod());
        let mut wrong = 0;
        for _ in 0..frames {
            let bits = random_bits(&mut rng);
            let x: Vec<Complex64> = transmit(&mut tx, &bits).iter().map(|v| wide(*v)).collect();
            let mut noisy = Vec::new();
            channel.process(&x, &mut noisy);
            let noisy: Vec<C32> = noisy
                .iter()
                .map(|v| C32::new(v.re as f32, v.im as f32))
                .collect();
            wrong += errors(&receive(&mut rx, &noisy).0, &bits);
        }
        let rate = wrong as f64 / (frames * FRAME_BITS) as f64;
        let ratio = rate / theory(esn0_db);
        eprintln!(
            "Es/N0 {esn0_db} dB: {wrong} errors in {frames} frames, rate {rate:.4e}, theory \
             {:.4e}, ratio {ratio:.4}",
            theory(esn0_db)
        );
        // The noise of a symbol is in two decisions, so errors come in pairs: the standard
        // deviation of the count is at most that of half as many independent pairs, 2 % of 5000
        // errors and a fifth of the bound.
        assert!(wrong > 5000, "{esn0_db} dB: {wrong} errors");
        // A rate below the theory would be a wrong noise.
        assert!(
            (1.0 / 1.1..=1.1).contains(&ratio),
            "{esn0_db} dB: {rate:e}, {ratio} times the theory"
        );
    }
}

#[test]
fn an_edge_window_changes_no_soft_bit() {
    let mut rng = Pcg32::new(997, 1);
    let (mut plain, mut windowed) = (modulator(0), modulator(32));
    let mut rx = [composite(&dab::ofdm_demod()), composite(&dab::ofdm_demod())];
    for frame in 0..3 {
        let bits = random_bits(&mut rng);
        let (x, w) = (transmit(&mut plain, &bits), transmit(&mut windowed, &bits));
        // The symbols differ in their first 32 samples alone, and so does the null symbol behind
        // a frame, on which the last edge falls.
        for (i, (a, b)) in bits_of(&x).iter().zip(&bits_of(&w)).enumerate() {
            let place = match i.checked_sub(MODE_I.null_len) {
                None => i + if frame == 0 { N } else { 0 },
                Some(i) => i % MODE_I.symbol_len(),
            };
            assert!(a == b || place < 32, "frame {frame}: sample {i}");
        }
        assert_ne!(bits_of(&x), bits_of(&w));
        let (want, tags) = receive(&mut rx[0], &x);
        let (got, same_tags) = receive(&mut rx[1], &w);
        assert_eq!(errors(&got, &bits), 0, "frame {frame}");
        assert!(got == want, "frame {frame}: a soft bit differs");
        assert_eq!(same_tags, tags);
    }
}

/// The power in 4 kHz around `offset_hz` over the whole power, in dB, from the power per bin of
/// `step_hz` with DC in the middle. The mean of both sides.
fn level(power: &[f64], step_hz: f64, offset_hz: f64) -> f64 {
    let half = (2000.0 / step_hz) as usize;
    let middle = power.len() / 2;
    let offset = (offset_hz / step_hz).round() as usize;
    let band = |centre: usize| {
        let inner: f64 = power[centre - half + 1..centre + half].iter().sum();
        inner + f64::midpoint(power[centre - half], power[(centre + half) % power.len()])
    };
    let sides = f64::midpoint(band(middle - offset), band(middle + offset));
    10.0 * (sides / power.iter().sum::<f64>()).log10()
}

/// The power beyond 0.77 MHz, where the masks begin, over the whole power, in dB.
fn beyond(power: &[f64], step_hz: f64) -> f64 {
    let edge = 770e3;
    let middle = power.len() as f64 / 2.0;
    let outside: f64 = power
        .iter()
        .enumerate()
        .filter(|(i, _)| ((*i as f64 - middle) * step_hz).abs() > edge)
        .map(|(_, p)| p)
        .sum();
    10.0 * (outside / power.iter().sum::<f64>()).log10()
}

/// The power per bin of 250 Hz over `frames` frames: Welch's method with Blackman-Harris windows
/// that overlap by half.
fn measured(window_len: usize, frames: usize) -> Vec<f64> {
    const SIZE: usize = 8192;
    let mut rng = Pcg32::new(997, 2);
    let mut tx = modulator(window_len);
    let cfg = SpectrumConfig {
        fft_size: SIZE,
        window: SpectrumWindow::BlackmanHarris,
        averaging: frames * MODE_I.frame_len() / (SIZE / 2) - 1,
        interval_samples: Some(SIZE / 2),
        ..SpectrumConfig::default()
    };
    let rate = Rate::hz(2_048_000).unwrap();
    let mut spectrum = SpectrumBlock::<C32, _>::new(&cfg, rate, &mut VecStorage).unwrap();
    let mut db = vec![0.0f32; SIZE];
    let mut meta = None;
    for _ in 0..frames {
        let x = transmit(&mut tx, &random_bits(&mut rng));
        let mut at = 0;
        while at < x.len() {
            let out = FrameOut {
                values: &mut db,
                meta: &mut meta,
            };
            at += spectrum.process(&x[at..], out).unwrap().consumed;
        }
    }
    assert!(meta.is_some());
    db.iter()
        .map(|v| 10f64.powf(f64::from(*v) / 10.0))
        .collect()
}

/// The power per 500 Hz of independent carriers with the pulse of a symbol: the sum of the power
/// spectra of the pulse, one per carrier.
fn pulse_theory(window_len: usize) -> Vec<f64> {
    const SIZE: usize = 2 * N;
    let len = MODE_I.symbol_len() + window_len;
    let pulse: Vec<f64> = (0..len)
        .map(|i| {
            let edge = i.min(len - 1 - i);
            if edge < window_len {
                0.5 - 0.5 * (PI * (edge as f64 + 0.5) / window_len as f64).cos()
            } else {
                1.0
            }
        })
        .collect();
    let turns: Vec<Complex64> = (0..SIZE).map(|k| turn(-(k as f64) / SIZE as f64)).collect();
    let of_pulse: Vec<f64> = (0..SIZE)
        .map(|k| {
            let sum: Complex64 = pulse
                .iter()
                .enumerate()
                .map(|(n, g)| turns[n * k % SIZE] * g)
                .sum();
            sum.norm_sqr()
        })
        .collect();
    let half = MODE_I.carriers / 2;
    (0..SIZE)
        .map(|i| {
            (0..=2 * half)
                .filter(|k| *k != half)
                // Bin i is at i - N, carrier k at 2 (k - half), in steps of 500 Hz.
                .map(|k| of_pulse[(i + N + 2 * half + SIZE - 2 * k) % SIZE])
                .sum()
        })
        .collect()
}

/// A mask of EN 302 077 V2.3.1, clause 4.2.5.2: the relative level in dBc in 4 kHz at an offset in
/// MHz, straight between the points (medium power).
fn mask(points: &[(f64, f64)], offset: f64) -> f64 {
    let next = points.iter().position(|p| p.0 > offset).unwrap();
    let Some(before) = next.checked_sub(1) else {
        return points[0].1;
    };
    let ((x0, y0), (x1, y1)) = (points[before], points[next]);
    y0 + (y1 - y0) * (offset - x0) / (x1 - x0)
}

/// Table 2, critical cases.
const CASE_1: [(f64, f64); 4] = [(0.77, -26.0), (0.97, -71.0), (1.75, -106.0), (3.0, -106.0)];
/// Table 3, the other cases.
const CASE_2: [(f64, f64); 3] = [(0.97, -26.0), (0.97, -56.0), (3.0, -106.0)];

#[test]
fn an_edge_window_lowers_the_power_outside_the_carriers() {
    let windows = [0, 32];
    let spectra = windows.map(|w| measured(w, 20));
    let theories = windows.map(pulse_theory);
    eprintln!("offset MHz | window 0, theory | window 32, theory | case 1 | case 2 (dBc in 4 kHz)");
    // The rate of 2.048 MHz ends the spectrum at 1.024 MHz.
    for khz in [
        0, 400, 774, 780, 790, 800, 820, 850, 900, 950, 970, 1000, 1022,
    ] {
        let offset = f64::from(khz) * 1e3;
        let got = [0, 1].map(|i| level(&spectra[i], 250.0, offset));
        let want = [0, 1].map(|i| level(&theories[i], 500.0, offset));
        let mhz = offset / 1e6;
        eprintln!(
            "{mhz:.3} | {:.2} {:.2} | {:.2} {:.2} | {:.1} | {:.1}",
            got[0],
            want[0],
            got[1],
            want[1],
            mask(&CASE_1, mhz),
            mask(&CASE_2, mhz)
        );
        for (got, want) in got.iter().zip(want) {
            assert!(
                (got - want).abs() < 1.0,
                "{khz} kHz: {got} dB, theory {want}"
            );
        }
    }
    let outside = [0, 1].map(|i| beyond(&spectra[i], 250.0));
    let want = [0, 1].map(|i| beyond(&theories[i], 500.0));
    eprintln!("all beyond 0.77 MHz: {outside:.2?} dB, theory {want:.2?}");
    assert!(outside[1] < outside[0]);
}

/// The inputs of the drift.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Inputs {
    /// The points of QPSK as `symbol_map` writes them.
    Qpsk,
    /// Points of magnitude 1 with any phase, rounded to `f32`.
    AnyPhase,
}

/// Runs `differential_mod` from ones over 10^5 steps of unit inputs without a frame.
fn drift(inputs: Inputs) {
    const LANES: usize = 128;
    const STEPS: usize = 100_000;
    const CALL: usize = 100;
    let st = &mut VecStorage;
    let mut encoder =
        DifferentialModBlock::new(&DifferentialModConfig::default(), LANES, st).unwrap();
    let mut rng = Pcg32::new(997, 3);
    // Turns, and the point there.
    let mut point = || {
        let t = match inputs {
            Inputs::Qpsk => f64::from(rng.below(4)) / 4.0 + 0.125,
            Inputs::AnyPhase => rng.next_f64(),
        };
        let p = turn(t);
        (t, C32::new(p.re as f32, p.im as f32))
    };
    let tags = [0u32; CALL];
    let mut out_tags = [0u32; CALL];
    let mut x = vec![C32::default(); CALL * LANES];
    let mut y = x.clone();
    // The exact phases in turns.
    let mut exact = vec![0.0f64; LANES];
    eprintln!(
        "{inputs:?}: steps | magnitude, dB: lowest, mean, highest | largest phase error, degrees"
    );
    for call in 1..=STEPS / CALL {
        for step in x.chunks_mut(LANES) {
            for (x, e) in step.iter_mut().zip(&mut exact) {
                let (t, p) = point();
                *x = p;
                *e = (*e + t).fract();
            }
        }
        encoder
            .process(
                LanesRef::new(&x, &tags, LANES).unwrap(),
                LanesMut::new(&mut y, &mut out_tags, LANES).unwrap(),
            )
            .unwrap();
        let steps = call * CALL;
        if ![100, 1000, 10_000, STEPS].contains(&steps) {
            continue;
        }
        let last = &y[(CALL - 1) * LANES..];
        let db = |v: f64| 20.0 * v.log10();
        let level: Vec<f64> = last.iter().map(|v| db(norm(wide(*v)))).collect();
        let lowest = level.iter().copied().fold(f64::INFINITY, f64::min);
        let highest = level.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean = level.iter().sum::<f64>() / LANES as f64;
        let phase = last
            .iter()
            .zip(&exact)
            .map(|(v, e)| {
                let d = wide(*v) * turn(-*e);
                d.im.atan2(d.re).abs()
            })
            .fold(0.0, f64::max);
        eprintln!(
            "{steps} | {lowest:.2e}, {mean:.2e}, {highest:.2e} | {:.2e}",
            phase.to_degrees()
        );
        // The rounded point is off by at most 2^-24 of its magnitude, a complex product by
        // sqrt(5) 2^-24 (Brent, Percival, Zimmermann, Math. Comp. 76, 2007).
        let bound = steps as f64 * (1.0 + 5f64.sqrt()) * 2f64.powi(-24);
        assert!(
            lowest > db(1.0 - bound) && highest < db(1.0 + bound),
            "{steps}"
        );
        assert!(phase < bound, "{steps} steps: {phase} rad");
        // The receiver compares neighbours and sees the magnitude alone.
        let before = &y[(CALL - 2) * LANES..(CALL - 1) * LANES];
        for ((a, b), x) in last.iter().zip(before).zip(&x[(CALL - 1) * LANES..]) {
            let d = wide(*a) * wide(*b).conj();
            assert!(norm(d - wide(*x)) < 2.0 * bound + 1e-6, "{d} for {x}");
        }
    }
    // The start of a frame ends the drift.
    let p = encoder
        .process(
            LanesRef::new(&x[..LANES], &[START], LANES).unwrap(),
            LanesMut::new(&mut y[..LANES], &mut out_tags[..1], LANES).unwrap(),
        )
        .unwrap();
    assert_eq!((p.consumed, p.produced), (1, 1));
    assert_eq!(bits_of(&y[..LANES]), bits_of(&x[..LANES]));
}

#[test]
fn the_drift_of_qpsk_without_frames_stays_within_the_rounding() {
    // The points of the drift are those of the transmitter.
    let cfg = SymbolMapConfig {
        constellation: SymbolMapConstellation::Qpsk,
        ..SymbolMapConfig::default()
    };
    let mut map = SymbolMapBlock::new(&cfg, Rate::hz(1000).unwrap(), &mut VecStorage).unwrap();
    let mut points = [C32::default(); 4];
    map.process(&[1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0], &mut points)
        .unwrap();
    for (k, p) in points.iter().enumerate() {
        let want = turn(k as f64 / 4.0 + 0.125);
        assert_eq!(*p, C32::new(want.re as f32, want.im as f32));
    }
    drift(Inputs::Qpsk);
}

#[test]
fn the_drift_of_any_phase_without_frames_stays_within_the_rounding() {
    drift(Inputs::AnyPhase);
}
