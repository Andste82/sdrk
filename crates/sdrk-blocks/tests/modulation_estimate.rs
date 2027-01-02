//! The block `ModulationEstimateBlock` at 1 MHz (the tests of the specification): the classes
//! over the SNR from -5 to 30 dB in 16 seeds, the FSK index, noise alone, a residual carrier,
//! a rate off by 1 %, the features against their definitions, the scores, the extremes, the
//! chunk invariance with 20 plans of input and output room, a gap, the checks of the
//! configuration and the storage.
//!
//! The linear modulations other than BPSK and QPSK are shaped here with the RRC pulse of the
//! testkit at 7.3 samples per symbol (`psk_mod` and `qam_mod` take a whole number of samples per
//! symbol); their symbols are those of the modulators: 8PSK, the phase steps of pi/4-DQPSK and
//! the square grids of unit mean power.
#![allow(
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

use std::collections::HashMap;
use std::f64::consts::PI;

use common::{VecStorage, records, run_packets, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    AmModBlock, AmModConfig, Block, CarrierRange, Error, FirBlock, FirConfig, FmModBlock,
    FmModConfig, FromLanesConfig, FskModBlock, FskModConfig, ModulationClass,
    ModulationEstimateBlock, ModulationEstimateConfig, ModulationFigures, OfdmModBlock,
    OfdmModConfig, OfdmModulation, OokModBlock, OokModConfig, Packet, ParamValue,
    SampleFeatures, SubcarrierMapConfig, SymbolFeatures, SymbolMapConfig, SymbolMapConstellation,
};
use sdrk_kernels::{C32, Rate};
use sdrk_testkit::impair::{Awgn, FrequencyOffset, Impairment};
use sdrk_testkit::r#gen::{self as signals, Psk, PskTest, Pulse};
use sdrk_testkit::{ChunkPlan, Pcg32};

const FS: f64 = 1_000_000.0;
const SPS: f64 = 7.3;
/// The samples of an estimate at the defaults.
const WINDOW: usize = 65_536;
/// The samples dropped at the start (the transients of the filters).
const LEAD: usize = 2048;

fn rate() -> Rate {
    Rate::hz(1_000_000).unwrap()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Signal {
    Bpsk,
    Qpsk,
    Pi4Qpsk,
    Psk8,
    Qam16,
    Qam64,
    Ook,
    Fsk2,
    Fsk4,
    Am,
    Fm,
    Ofdm,
    Noise,
}

impl Signal {
    fn truth(self) -> ModulationClass {
        match self {
            Self::Bpsk => ModulationClass::Bpsk,
            Self::Qpsk => ModulationClass::Qpsk,
            Self::Pi4Qpsk => ModulationClass::Pi4Qpsk,
            Self::Psk8 => ModulationClass::Psk8,
            Self::Qam16 => ModulationClass::Qam16,
            Self::Qam64 => ModulationClass::Qam64,
            Self::Ook => ModulationClass::Ook,
            Self::Fsk2 => ModulationClass::Fsk2,
            Self::Fsk4 => ModulationClass::Fsk4,
            Self::Am => ModulationClass::Am,
            Self::Fm => ModulationClass::Fm,
            Self::Ofdm | Self::Noise => ModulationClass::Multicarrier,
        }
    }

    /// The symbol rate given to the block (0 for the analog classes, OFDM and noise).
    fn rate_hz(self) -> f64 {
        match self {
            Self::Ook | Self::Fsk2 | Self::Fsk4 => FS / 8.0,
            Self::Am | Self::Fm | Self::Ofdm | Self::Noise => 0.0,
            _ => FS / SPS,
        }
    }

    /// The occupied band in Hz (the band of the SNR and of the filter).
    fn band_hz(self) -> f64 {
        match self {
            Self::Ook => 2.0 * FS / 8.0,
            Self::Fsk2 => 2.0 * 0.25 * FS / 8.0 + FS / 8.0,
            Self::Fsk4 => 2.0 * 0.405 * FS / 8.0 + FS / 8.0,
            Self::Am => 20_000.0,
            Self::Fm => 2.0 * (2.0 * 20_000.0 + 5_000.0),
            Self::Ofdm => 48.0 / 64.0 * FS,
            Self::Noise => FS / 4.0,
            _ => 1.35 * FS / SPS,
        }
    }

    /// Whether the SNR is Es/N0 (the digital signals) rather than the SNR in the band.
    fn es_n0(self) -> bool {
        !matches!(self, Self::Am | Self::Fm | Self::Ofdm | Self::Noise)
    }

    fn samples_per_symbol(self) -> f64 {
        match self {
            Self::Ook | Self::Fsk2 | Self::Fsk4 => 8.0,
            _ => SPS,
        }
    }
}

fn to64(x: &[C32]) -> Vec<Complex64> {
    x.iter()
        .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
        .collect()
}

fn c32(x: &[Complex64]) -> Vec<C32> {
    let mut out = vec![C32::default(); x.len()];
    signals::write_as(x, &mut out);
    out
}

fn polar(phase: f64) -> Complex64 {
    Complex64::new(phase.cos(), phase.sin())
}

fn power(x: &[Complex64]) -> f64 {
    x.iter().map(Complex64::norm_sqr).sum::<f64>() / x.len() as f64
}

/// Soft bits of a seed (above 0 a 1).
fn soft_bits(n: usize, rng: &mut Pcg32) -> Vec<f32> {
    (0..n)
        .map(|_| if rng.next_u32() & 1 == 1 { 1.0 } else { -1.0 })
        .collect()
}

/// The symbols of the linear modulations other than BPSK and QPSK, of unit mean power.
fn symbols(s: Signal, n: usize, rng: &mut Pcg32) -> Vec<Complex64> {
    let mut phase = 0.0f64;
    (0..n)
        .map(|_| {
            let r = rng.next_u32();
            match s {
                Signal::Psk8 => polar(PI / 4.0 * f64::from(r % 8)),
                Signal::Pi4Qpsk => {
                    // pi/4-DQPSK: steps of +-pi/4 and +-3 pi/4.
                    let step = [1.0, 3.0, -3.0, -1.0][(r % 4) as usize] * PI / 4.0;
                    phase += step;
                    polar(phase)
                }
                Signal::Qam16 | Signal::Qam64 => {
                    let m = if s == Signal::Qam16 { 4 } else { 8 };
                    let top = f64::from(m - 1);
                    let norm = (2.0 * f64::from(m * m - 1) / 3.0).sqrt();
                    let i = f64::from(r % m);
                    let q = f64::from((r / m) % m);
                    Complex64::new((2.0 * i - top) / norm, (2.0 * q - top) / norm)
                }
                _ => unreachable!(),
            }
        })
        .collect()
}

/// `n` samples of the symbols shaped by the RRC pulse of 0.35 at 7.3 samples per symbol over 16
/// symbols per side (the pulse of the testkit, tabulated on the grid of `1 / 73` symbols), from
/// the symbol `16` on.
fn shape(sy: &[Complex64], n: usize) -> Vec<Complex64> {
    let span = 16i64;
    // t = (10 i - 73 k) / 73 symbols for sample i and symbol k.
    let mut table: HashMap<i64, f64> = HashMap::new();
    let mut pulse = |m: i64| -> f64 {
        *table
            .entry(m)
            .or_insert_with(|| signals::pulse(Pulse::RootRaisedCosine, 0.35, m as f64 / 73.0))
    };
    (0..n)
        .map(|j| {
            let i = j as i64 + 73 * span / 10 + 1;
            let centre = (10 * i) / 73;
            let mut acc = Complex64::new(0.0, 0.0);
            for k in (centre - span).max(0)..=(centre + span).min(sy.len() as i64 - 1) {
                acc += sy[k as usize] * pulse(10 * i - 73 * k);
            }
            acc
        })
        .collect()
}

/// A real Gaussian message low-passed to `cutoff_hz`, of unit standard deviation.
fn message(n: usize, cutoff_hz: f64, rng: &mut Pcg32) -> Vec<f32> {
    let mut w = vec![Complex64::new(0.0, 0.0); n + LEAD];
    signals::noise(&mut w, rng, 2.0);
    // The real part through the complex `fir` (real taps).
    let re: Vec<C32> = w.iter().map(|v| C32::new(v.re as f32, 0.0)).collect();
    let cfg = FirConfig {
        cutoff_hz,
        transition_hz: 0.4 * cutoff_hz,
        attenuation_db: 60.0,
        max_taps: 4095,
    };
    let mut f = FirBlock::<C32, _>::new(&cfg, rate(), &mut VecStorage).unwrap();
    let y = common::run_block(&mut f, &re, None);
    let y = &y[LEAD..LEAD + n];
    let sd = (y.iter().map(|v| f64::from(v.re) * f64::from(v.re)).sum::<f64>() / n as f64).sqrt();
    y.iter().map(|v| (f64::from(v.re) / sd) as f32).collect()
}

fn ofdm(n: usize, rng: &mut Pcg32) -> Vec<Complex64> {
    let carriers = [CarrierRange {
        first: -24,
        last: 24,
    }];
    let cfg = OfdmModConfig {
        symbol_map: SymbolMapConfig {
            constellation: SymbolMapConstellation::Qpsk,
            ..SymbolMapConfig::default()
        },
        subcarrier_map: SubcarrierMapConfig {
            active: &carriers,
            skip_dc: true,
            ..SubcarrierMapConfig::default()
        },
        modulation: OfdmModulation::Coherent,
        from_lanes: FromLanesConfig {
            fft_size: 64,
            guard_len: 16,
            ..FromLanesConfig::default()
        },
        ..OfdmModConfig::default()
    };
    let mut m = OfdmModBlock::new(&cfg, rate(), &mut VecStorage).unwrap();
    let bits = soft_bits((n / 80 + 2) * 96, rng);
    to64(&common::run_block(&mut m, &bits, None)[..n])
}

/// The clean signal of `n` samples, of a random constant phase for the linear modulations.
fn clean(s: Signal, n: usize, seed: u64) -> Vec<Complex64> {
    let mut rng = Pcg32::new(seed, 21);
    let nsym = (n as f64 / s.samples_per_symbol()) as usize + 40;
    let turn = polar(2.0 * PI * f64::from(rng.next_u32()) / 4_294_967_296.0);
    match s {
        Signal::Bpsk | Signal::Qpsk => {
            let psk = if s == Signal::Bpsk { Psk::Bpsk } else { Psk::Qpsk };
            let mut g = PskTest::new(psk, SPS, 0.35);
            g.pulse = Pulse::RootRaisedCosine;
            g.offset = -(g.span as f64 + 1.0) * SPS;
            let bits: Vec<u8> = (0..psk.bits_per_symbol() * nsym)
                .map(|_| (rng.next_u32() & 1) as u8)
                .collect();
            let mut x = vec![Complex64::new(0.0, 0.0); n];
            g.generate(&bits, 0, &mut x);
            x.iter().map(|v| v * turn).collect()
        }
        Signal::Psk8 | Signal::Pi4Qpsk | Signal::Qam16 | Signal::Qam64 => {
            let sy = symbols(s, nsym, &mut rng);
            shape(&sy, n).iter().map(|v| v * turn).collect()
        }
        Signal::Ook => {
            let cfg = OokModConfig {
                samples_per_symbol: 8,
                level: 0.9,
            };
            let mut m = OokModBlock::new(&cfg, rate(), &mut VecStorage).unwrap();
            let bits = soft_bits(n / 8 + 1, &mut rng);
            to64(&common::run_block(&mut m, &bits, None)[..n])
        }
        Signal::Fsk2 | Signal::Fsk4 => {
            let (levels, dev) = if s == Signal::Fsk2 {
                (2, 0.25)
            } else {
                (4, 0.405)
            };
            let cfg = FskModConfig {
                levels,
                samples_per_symbol: 8,
                deviation_hz: dev * FS / 8.0,
                bt: 0.0,
                ..FskModConfig::default()
            };
            // The input rate of the modulator is the bit rate.
            let bit_rate = Rate::hz(125_000 * levels as u64 / 2).unwrap();
            let mut m = FskModBlock::new(&cfg, bit_rate, &mut VecStorage).unwrap();
            let bits = soft_bits((n / 8 + 1) * (levels / 2), &mut rng);
            to64(&common::run_block(&mut m, &bits, None)[..n])
        }
        Signal::Am => {
            let msg = message(n, 10_000.0, &mut rng);
            let cfg = AmModConfig {
                carrier: 0.5,
                depth: 0.3,
            };
            let mut m = AmModBlock::<C32, _>::new(&cfg, rate(), &mut VecStorage).unwrap();
            to64(&common::run_block(&mut m, &msg, None))
        }
        Signal::Fm => {
            let msg = message(n, 5_000.0, &mut rng);
            let cfg = FmModConfig {
                deviation_hz: 20_000.0,
            };
            let mut m = FmModBlock::<C32, _>::new(&cfg, rate(), &mut VecStorage).unwrap();
            to64(&common::run_block(&mut m, &msg, None))
        }
        Signal::Ofdm => ofdm(n, &mut rng),
        Signal::Noise => vec![Complex64::new(0.0, 0.0); n],
    }
}

/// The signal of `n` samples with noise for the SNR (Es/N0 for the digital signals, in the
/// band otherwise; unit noise for noise alone), filtered to 1.25 times its band by `fir`.
fn signal(s: Signal, snr_db: f64, n: usize, seed: u64) -> Vec<C32> {
    let x = clean(s, n + LEAD, seed);
    let p = power(&x);
    let var = match s {
        Signal::Noise => 1.0,
        _ if s.es_n0() => p * s.samples_per_symbol() / 10f64.powf(snr_db / 10.0),
        _ => p * FS / (s.band_hz() * 10f64.powf(snr_db / 10.0)),
    };
    let mut y = Vec::new();
    Awgn::new((var / 2.0).sqrt(), seed + 1000)
        .unwrap()
        .process(&x, &mut y);
    lowpass(&c32(&y), s.band_hz())[LEAD..LEAD + n].to_vec()
}

/// `fir` to 1.25 times the band: the cutoff at 1.25 times the half band, a transition of 0.4
/// times the cutoff (the pass band to the edge of the signal), 60 dB; none where the cutoff
/// is above 0.4 fs.
fn lowpass(x: &[C32], band_hz: f64) -> Vec<C32> {
    let cutoff_hz = 0.625 * band_hz;
    if cutoff_hz > 0.4 * FS {
        return x.to_vec();
    }
    let cfg = FirConfig {
        cutoff_hz,
        transition_hz: 0.4 * cutoff_hz,
        attenuation_db: 60.0,
        max_taps: 1023,
    };
    let mut f = FirBlock::<C32, _>::new(&cfg, rate(), &mut VecStorage).unwrap();
    common::run_block(&mut f, x, None)
}

fn config(s: Signal) -> ModulationEstimateConfig {
    ModulationEstimateConfig {
        symbol_rate_hz: s.rate_hz(),
        ..ModulationEstimateConfig::default()
    }
}

/// The figures of the second estimate (the first only measures).
fn estimate(
    cfg: &ModulationEstimateConfig,
    x: &[C32],
) -> (ModulationFigures, SampleFeatures, SymbolFeatures) {
    let mut b = ModulationEstimateBlock::new(cfg, rate(), &mut VecStorage).unwrap();
    let mut out = vec![Packet::default(); 8];
    let p = b.process(x, &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (x.len(), 4));
    (
        *b.last_figures().unwrap(),
        *b.sample_features().unwrap(),
        *b.symbol_features().unwrap(),
    )
}

/// The classes of the 16 seeds of a signal at an SNR.
fn classes(s: Signal, snr_db: f64) -> Vec<ModulationClass> {
    (1..=16)
        .map(|seed| estimate(&config(s), &signal(s, snr_db, 2 * WINDOW, seed)).0.class)
        .collect()
}

/// The row of a class: correct in at least 15 of 16 seeds from `from_db`, another class than
/// the truth or unknown in at most 1 of 16 seeds from `wrong_from_db`.
fn row(s: Signal, from_db: f64, wrong_from_db: f64) {
    let mut report = Vec::new();
    let mut fail = false;
    for step in 0..8 {
        let snr = -5.0 + 5.0 * f64::from(step);
        let c = classes(s, snr);
        let right = c.iter().filter(|&&k| k == s.truth()).count();
        let wrong = c
            .iter()
            .filter(|&&k| k != s.truth() && k != ModulationClass::Unknown)
            .count();
        report.push(format!("{snr} dB: {right} right, {wrong} wrong {c:?}"));
        fail |= (snr >= from_db && right < 15) || (snr >= wrong_from_db && wrong > 1);
    }
    assert!(!fail, "{s:?}:\n{}", report.join("\n"));
}

#[test]
fn bpsk_from_8_db() {
    row(Signal::Bpsk, 8.0, 0.0);
}

#[test]
fn qpsk_from_8_db() {
    row(Signal::Qpsk, 8.0, 0.0);
}

#[test]
fn pi4qpsk_from_8_db() {
    row(Signal::Pi4Qpsk, 8.0, 0.0);
}

#[test]
fn ook_from_8_db() {
    row(Signal::Ook, 8.0, 0.0);
}

#[test]
fn psk8_from_13_db() {
    row(Signal::Psk8, 13.0, 0.0);
}

#[test]
fn fsk2_from_13_db() {
    row(Signal::Fsk2, 13.0, 0.0);
}

#[test]
fn qam16_from_18_db() {
    row(Signal::Qam16, 18.0, 0.0);
}

#[test]
fn fsk4_from_18_db() {
    row(Signal::Fsk4, 18.0, 0.0);
}

#[test]
fn qam64_from_28_db() {
    row(Signal::Qam64, 28.0, 0.0);
}

#[test]
fn am_from_3_db() {
    row(Signal::Am, 3.0, 0.0);
}

#[test]
fn fm_from_8_db() {
    row(Signal::Fm, 8.0, 5.0);
}

#[test]
fn multicarrier_from_minus_5_db() {
    row(Signal::Ofdm, -5.0, 0.0);
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The mean within `bound` of `want`, each value within `max(bound, 4 sigma)`.
fn near(v: &[f64], want: f64, bound: f64, what: &str) {
    let m = mean(v);
    let s = (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt();
    assert!((m - want).abs() <= bound, "{what}: mean {m}, {v:?}");
    for x in v {
        assert!((x - want).abs() <= bound.max(4.0 * s), "{what}: {x}, {v:?}");
    }
}

#[test]
fn the_fsk_index_from_18_db() {
    for (s, want, bound) in [(Signal::Fsk2, 0.50, 0.03), (Signal::Fsk4, 0.27, 0.02)] {
        for snr in [20.0, 25.0, 30.0] {
            let v: Vec<f64> = (1..=16)
                .map(|seed| {
                    let (f, _, _) = estimate(&config(s), &signal(s, snr, 2 * WINDOW, seed));
                    f.fsk_index
                        .unwrap_or_else(|| panic!("{s:?} {snr} dB seed {seed}: {f:?}"))
                })
                .collect();
            near(&v, want, bound, &format!("{s:?} {snr} dB"));
        }
    }
}

#[test]
fn noise_alone() {
    for seed in 1..=16 {
        let x = signal(Signal::Noise, 0.0, 2 * WINDOW, seed);
        let (f, _, _) = estimate(&config(Signal::Noise), &x);
        assert!(
            matches!(
                f.class,
                ModulationClass::Multicarrier | ModulationClass::Unknown
            ),
            "seed {seed}: {f:?}"
        );
        let cfg = ModulationEstimateConfig {
            symbol_rate_hz: FS / SPS,
            ..ModulationEstimateConfig::default()
        };
        let (f, _, _) = estimate(&cfg, &x);
        assert_eq!(f.class, ModulationClass::Unknown, "seed {seed}: {f:?}");
    }
}

#[test]
fn a_residual_carrier_on_16_qam() {
    for seed in 1..=16 {
        let x = to64(&signal(Signal::Qam16, 25.0, 2 * WINDOW, seed));
        let mut y = Vec::new();
        FrequencyOffset::new(1e-4 * FS / SPS, FS)
            .unwrap()
            .process(&x, &mut y);
        let (f, _, _) = estimate(&config(Signal::Qam16), &c32(&y));
        assert_eq!(f.class, ModulationClass::Qam16, "seed {seed}: {f:?}");
    }
}

#[test]
fn a_rate_one_percent_off() {
    for seed in 1..=16 {
        let x = signal(Signal::Qpsk, 15.0, 2 * WINDOW, seed);
        let cfg = ModulationEstimateConfig {
            symbol_rate_hz: 1.01 * FS / SPS,
            ..ModulationEstimateConfig::default()
        };
        let (f, _, _) = estimate(&cfg, &x);
        assert_eq!(f.class, ModulationClass::Qpsk, "seed {seed}: {f:?}");
    }
}

#[test]
fn the_features_against_their_definitions() {
    // kappa of a constant envelope without noise: FSK.
    let fsk = lowpass(&c32(&clean(Signal::Fsk2, 2 * WINDOW, 1)), Signal::Fsk2.band_hz());
    let (_, s, _) = estimate(&config(Signal::Fsk2), &fsk);
    let kappa = s.kappa.unwrap();
    assert!((kappa - 1.0).abs() <= 0.01, "{s:?}");
    // carrier of AM at a depth of 0.3 without noise.
    let am = c32(&clean(Signal::Am, 2 * WINDOW, 1));
    let (_, s, _) = estimate(&config(Signal::Am), &am);
    assert!((s.carrier.unwrap() - 0.96).abs() <= 0.02, "{s:?}");
    // r63 of QPSK at 30 dB.
    let r63: Vec<f64> = (1..=16)
        .map(|seed| {
            let (_, _, y) = estimate(
                &config(Signal::Qpsk),
                &signal(Signal::Qpsk, 30.0, 2 * WINDOW, seed),
            );
            y.r63.unwrap()
        })
        .collect();
    near(&r63, 4.0, 0.02, "r63 of QPSK");
    // x4_freq of pi/4-QPSK.
    for seed in 1..=16 {
        let (_, _, y) = estimate(
            &config(Signal::Pi4Qpsk),
            &signal(Signal::Pi4Qpsk, 30.0, 2 * WINDOW, seed),
        );
        let f = y.x4_freq.unwrap();
        assert!((f.abs() - 0.5).abs() <= 0.001, "seed {seed}: {y:?}");
    }
}

#[test]
fn the_scores_sum_to_one() {
    for s in [
        Signal::Bpsk,
        Signal::Qam16,
        Signal::Fsk4,
        Signal::Ook,
        Signal::Am,
        Signal::Fm,
        Signal::Ofdm,
        Signal::Noise,
    ] {
        for snr in [0.0, 15.0, 30.0] {
            let x = signal(s, snr, 4 * WINDOW, 3);
            let mut b = ModulationEstimateBlock::new(&config(s), rate(), &mut VecStorage).unwrap();
            let mut out = vec![Packet::default(); 16];
            let p = b.process(&x, &mut out).unwrap();
            assert_eq!(p.produced, 12);
            for (_, r) in records(&out[..p.produced]) {
                if r["type"] == "scores" {
                    let sum: f64 = r
                        .as_object()
                        .unwrap()
                        .iter()
                        .filter(|(k, _)| *k != "type")
                        .map(|(_, v)| v.as_f64().unwrap())
                        .sum();
                    // Each score rounded to 0.001.
                    assert!((sum - 1.0).abs() <= 0.007, "{s:?} {snr} dB: {r}");
                }
            }
            let scores = b.last_figures().unwrap().scores.unwrap();
            assert!((scores.iter().sum::<f64>() - 1.0).abs() <= 1e-9, "{scores:?}");
        }
    }
}

#[test]
fn the_records() {
    let x = signal(Signal::Qam16, 30.0, 2 * WINDOW, 2);
    let mut b =
        ModulationEstimateBlock::new(&config(Signal::Qam16), rate(), &mut VecStorage).unwrap();
    let mut out = vec![Packet::default(); 8];
    let p = b.process(&x, &mut out).unwrap();
    let r = records(&out[..p.produced]);
    let types: Vec<&str> = r.iter().map(|(_, v)| v["type"].as_str().unwrap()).collect();
    assert_eq!(
        types,
        ["modulation", "scores", "sample_features", "symbol_features"]
    );
    assert!(r.iter().all(|(i, _)| *i == WINDOW as u64));
    assert_eq!(r[0].1["class"], "qam16");
    assert_eq!(r[0].1["n"], WINDOW);
    assert_eq!(r[0].1["bad"], 0);
    assert!(r[0].1["index"].is_null());
    let k = r[0].1["symbols"].as_u64().unwrap();
    assert!(k % 1024 == 0 && k >= 8192, "{k}");
    // Without a rate the symbol features are null and symbols 0.
    let x = signal(Signal::Am, 20.0, 2 * WINDOW, 2);
    let mut b = ModulationEstimateBlock::new(&config(Signal::Am), rate(), &mut VecStorage).unwrap();
    let p = b.process(&x, &mut out).unwrap();
    let r = records(&out[..p.produced]);
    assert_eq!(r[0].1["symbols"], 0);
    assert!(r[3].1.as_object().unwrap().iter().all(|(k, v)| k == "type" || v.is_null()));
    assert!(r[2].1["power_line_db"].is_null() && r[2].1["kappa"].is_number());
}

fn small() -> ModulationEstimateConfig {
    ModulationEstimateConfig {
        symbol_rate_hz: FS / SPS,
        window: 16_384,
        fft_size: 1024,
        ..ModulationEstimateConfig::default()
    }
}

#[test]
fn extremes() {
    let c = small();
    let n = 16_384;
    // Silence: no panic, the figures null, unknown.
    let mut b = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
    let mut out = vec![Packet::default(); 8];
    let p = b.process(&vec![C32::default(); 2 * n], &mut out).unwrap();
    assert_eq!(p.produced, 4);
    let f = b.last_figures().unwrap();
    assert_eq!(f.class, ModulationClass::Unknown, "{f:?}");
    let s = b.sample_features().unwrap();
    assert!(s.kappa.is_none() && s.carrier.is_none(), "{s:?}");
    // Full scale: valid figures.
    let x = signal(Signal::Qpsk, 30.0, 3 * n, 1);
    let peak = x.iter().map(|v| v.re.abs().max(v.im.abs())).fold(0.0, f32::max);
    let full: Vec<C32> = x.iter().map(|v| C32::new(v.re / peak, v.im / peak)).collect();
    let mut b = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
    let p = b.process(&full[..2 * n], &mut out).unwrap();
    assert_eq!(p.produced, 4);
    assert!(b.sample_features().unwrap().kappa.is_some());
    // NaN and infinities: every figure null, unknown, bad the count; the next one valid.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut y = full.clone();
        y[n + 100] = C32::new(bad, 0.0);
        y[n + 5000] = C32::new(0.0, bad);
        let mut b = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
        let p = b.process(&y[..2 * n], &mut out).unwrap();
        assert_eq!(p.produced, 4);
        let r = records(&out[..4]);
        let f = b.last_figures().unwrap();
        assert_eq!((f.class, f.bad, f.score), (ModulationClass::Unknown, 2, None));
        assert!(r[0].1["score"].is_null() && r[0].1["second"].is_null());
        for rec in &r[1..] {
            assert!(
                rec.1.as_object().unwrap().iter().all(|(k, v)| k == "type" || v.is_null()),
                "{bad}: {}",
                rec.1
            );
        }
        let p = b.process(&y[2 * n..], &mut out).unwrap();
        assert_eq!(p.produced, 4);
        assert_eq!(b.last_figures().unwrap().bad, 0);
        assert!(b.sample_features().unwrap().kappa.is_some());
    }
    // An empty capture: no record.
    let mut b = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
    assert_eq!(b.process(&[], &mut out).unwrap().produced, 0);
    assert!(b.last_figures().is_none());
    // A full output: the records wait, no input taken.
    let mut b = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
    let p = b.process(&full, &mut []).unwrap();
    assert_eq!((p.consumed, p.produced), (2 * n, 0));
    let p = b.process(&full[2 * n..], &mut out[..3]).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 3));
    // The last record, then the third estimate with its four.
    let p = b.process(&full[2 * n..], &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (n, 5));
}

#[test]
fn records_do_not_depend_on_the_chunks() {
    let c = small();
    let x = signal(Signal::Qam16, 25.0, 4 * 16_384, 5);
    let mut b = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
    let want = run_packets(
        &mut b,
        &x,
        &mut core::iter::repeat(x.len()),
        &mut core::iter::repeat(64),
    );
    assert_eq!(want.len(), 12);
    for plan in twenty_plans(7) {
        let mut b = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
        let room = ChunkPlan::new(plan.seed() + 1, 3);
        let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
        assert_eq!(got, want, "{plan:?}");
    }
    let c = ModulationEstimateConfig {
        symbol_rate_hz: 0.0,
        ..small()
    };
    let x = signal(Signal::Am, 20.0, 3 * 16_384, 5);
    let mut b = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
    let want = run_packets(
        &mut b,
        &x,
        &mut core::iter::repeat(x.len()),
        &mut core::iter::repeat(64),
    );
    for plan in twenty_plans(8) {
        let mut b = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
        let room = ChunkPlan::new(plan.seed() + 1, 3);
        let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
        assert_eq!(got, want, "{plan:?}");
    }
}

#[test]
fn a_reset_at_a_gap_starts_the_grid_again() {
    let c = small();
    let x = signal(Signal::Qpsk, 20.0, 4 * 16_384, 6);
    let mut b = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
    let mut out = vec![Packet::default(); 16];
    assert_eq!(b.process(&x[..20_000], &mut out).unwrap().produced, 0);
    b.reset();
    let p = b.process(&x[20_000..], &mut out).unwrap();
    let mut fresh = ModulationEstimateBlock::new(&c, rate(), &mut VecStorage).unwrap();
    let mut want = vec![Packet::default(); 16];
    let q = fresh.process(&x[20_000..], &mut want).unwrap();
    assert_eq!(p, q);
    assert_eq!(out[..p.produced], want[..q.produced]);
}

#[test]
fn the_configuration_is_checked() {
    let fs = rate();
    let ok = ModulationEstimateConfig {
        symbol_rate_hz: FS / SPS,
        ..ModulationEstimateConfig::default()
    };
    assert!(ok.validate(fs).is_ok());
    assert!(ModulationEstimateConfig::default().validate(fs).is_ok());
    let bad = |c: ModulationEstimateConfig| c.validate(fs).is_err();
    // The rate: 0, or fs / 64 to fs / 2.5.
    let at = |r: f64| ModulationEstimateConfig {
        symbol_rate_hz: r,
        window: 1 << 22,
        ..ok
    };
    assert!(!bad(at(FS / 64.0)) && bad(at(FS / 64.0 - 1.0)));
    assert!(!bad(at(FS / 2.5)) && bad(at(FS / 2.5 + 1.0)));
    assert!(bad(at(-1.0)) && bad(at(f64::NAN)));
    // The window: 16384 to 2^22, a multiple of fft_size, at least 1024 fs / Rs.
    let w = |window: usize| ModulationEstimateConfig { window, ..ok };
    assert!(bad(w(16_384 - 4096)) && bad(w((1 << 22) + 4096)) && !bad(w(1 << 22)));
    assert!(bad(w(65_536 + 1024)));
    let slow = ModulationEstimateConfig {
        symbol_rate_hz: 20_000.0,
        ..ok
    };
    // 1024 fs / Rs = 51200 samples.
    assert!(!bad(slow));
    assert!(bad(ModulationEstimateConfig { window: 49_152, ..slow }));
    assert!(!bad(ModulationEstimateConfig { window: 53_248, ..slow }));
    // fft_size: a power of two, 1024 to 65536, at most window / 4.
    let f = |fft_size: usize| ModulationEstimateConfig { fft_size, ..ok };
    assert!(bad(f(512)) && bad(f(3072)) && bad(f(32_768)) && !bad(f(16_384)));
    assert!(!bad(ModulationEstimateConfig {
        fft_size: 65_536,
        window: 1 << 18,
        ..ok
    }));
    assert!(bad(ModulationEstimateConfig {
        fft_size: 131_072,
        window: 1 << 22,
        ..ok
    }));
    // rolloff and min_score.
    assert!(bad(ModulationEstimateConfig { rolloff: 0.04, ..ok }));
    assert!(bad(ModulationEstimateConfig { rolloff: 1.01, ..ok }));
    assert!(!bad(ModulationEstimateConfig { rolloff: 0.05, ..ok }));
    assert!(bad(ModulationEstimateConfig { min_score: 0.33, ..ok }));
    assert!(!bad(ModulationEstimateConfig { min_score: 1.0, ..ok }));
    // fs above 2^32.
    let big = Rate::hz(5_000_000_000).unwrap();
    assert!(ModulationEstimateConfig::default().validate(big).is_err());
    // At run time: min_score only.
    let mut b = ModulationEstimateBlock::new(&ok, fs, &mut VecStorage).unwrap();
    b.set_param("min_score", ParamValue::F64(0.8)).unwrap();
    assert_eq!(b.param("min_score").unwrap(), ParamValue::F64(0.8));
    assert!(matches!(
        b.set_param("min_score", ParamValue::F64(0.2)),
        Err(Error::OutOfRange { .. })
    ));
    assert!(b.set_param("window", ParamValue::I64(32_768)).is_err());
    assert!(b.set_param("symbol_rate_hz", ParamValue::F64(1e5)).is_err());
    let mut c = ModulationEstimateConfig::default();
    c.set("rolloff", ParamValue::F64(0.5)).unwrap();
    assert_eq!(c.get("rolloff").unwrap(), ParamValue::F64(0.5));
    assert!(c.set("nothing", ParamValue::F64(0.5)).is_err());
}

#[test]
fn storage_is_exact() {
    let c = ModulationEstimateConfig {
        symbol_rate_hz: FS / SPS,
        ..ModulationEstimateConfig::default()
    };
    let bytes =
        ModulationEstimateBlock::<sdrk_blocks::ArenaStorage<'_>>::storage_bytes(&c, rate()).unwrap();
    assert!(bytes < 600 * 1024, "{bytes}");
    common::check_exact_storage(bytes, |s| {
        ModulationEstimateBlock::new(&c, rate(), s).map(|_| ())
    });
    let c = ModulationEstimateConfig::default();
    let bytes =
        ModulationEstimateBlock::<sdrk_blocks::ArenaStorage<'_>>::storage_bytes(&c, rate()).unwrap();
    assert!((24 * 4096..24 * 4096 + 64).contains(&bytes), "{bytes}");
    common::check_exact_storage(bytes, |s| {
        ModulationEstimateBlock::new(&c, rate(), s).map(|_| ())
    });
}
