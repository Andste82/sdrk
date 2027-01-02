//! The blocks `CyclicSpectrumLagBlock` (`method: lag`) and `CyclicSpectrumBlock` (`method:
//! fam`) at 1 MHz (the tests of the specification): OFDM of `ofdm_mod` with its cyclic prefix,
//! its frequency offset, the FFT and guard lengths and the precision of the period, DSSS with
//! its code period, QPSK and DSSS with their rates in the cyclic spectrum, filtered noise
//! without a line, the extremes, the chunk invariance with 20 plans, a gap and the checks of
//! the configuration. Every signal is filtered to 1.25 times its occupied band by a `fir`
//! low-pass from `design`.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

mod common;

use common::{VecStorage, records, run_packets, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    Block, CarrierRange, CycleFigures, CyclesFigures, CyclicFigures, CyclicSpectrumBlock,
    CyclicSpectrumConfig, CyclicSpectrumLagBlock, CyclicSpectrumMethod, DesignSpec, Error,
    FromLanesConfig, LagFigures, OfdmFigures, OfdmModBlock, OfdmModConfig, OfdmModulation,
    Packet, ParamValue, SubcarrierMapConfig, SymbolMapConfig, SymbolMapConstellation,
};
use sdrk_kernels::{C32, Rate};
use sdrk_testkit::impair::{Awgn, FrequencyOffset, Impairment};
use sdrk_testkit::r#gen::{self as signals, Psk, PskTest, Pulse};
use sdrk_testkit::{ChunkPlan, Pcg32};

const FS: f64 = 1_000_000.0;

fn rate() -> Rate {
    Rate::hz(1_000_000).unwrap()
}

fn lag_cfg() -> CyclicSpectrumConfig {
    CyclicSpectrumConfig {
        method: CyclicSpectrumMethod::Lag,
        ..CyclicSpectrumConfig::default()
    }
}

fn c32(x: &[Complex64]) -> Vec<C32> {
    let mut out = vec![C32::default(); x.len()];
    signals::write_as(x, &mut out);
    out
}

/// The signal filtered to 1.25 times its band `band_hz`: a low-pass of `design` with the
/// cutoff (the -6 dB point) at 1.25 times the half band and a transition of 0.4 times the
/// cutoff, so that the pass band ends at the edge of the signal (60 dB), in `f64`; unfiltered
/// where the cutoff is above 0.4 fs (the band fills the stream).
fn lowpass(x: &[Complex64], band_hz: f64) -> Vec<Complex64> {
    let cutoff_hz = 0.625 * band_hz;
    if cutoff_hz > 0.4 * FS {
        return x.to_vec();
    }
    filter(x, cutoff_hz, 0.4 * cutoff_hz)
}

/// The signal through a low-pass of `design` (60 dB), in `f64`.
fn filter(x: &[Complex64], cutoff_hz: f64, transition_hz: f64) -> Vec<Complex64> {
    let spec = DesignSpec {
        cutoff_hz,
        transition_hz,
        attenuation_db: 60.0,
    };
    let mut h = vec![0.0f64; spec.num_taps(FS, 1023).unwrap()];
    spec.design(FS, 1023, &mut h).unwrap();
    (0..x.len())
        .map(|n| {
            h.iter()
                .enumerate()
                .filter(|&(i, _)| i <= n)
                .fold(Complex64::new(0.0, 0.0), |a, (i, &t)| a + x[n - i] * t)
        })
        .collect()
}

/// Adds complex Gaussian noise for the SNR `snr_db` in the band `band_hz` of a signal of power
/// `p`: `sigma^2 = p fs / (2 B 10^(snr / 10))` per component.
fn add_noise(x: &[Complex64], p: f64, band_hz: f64, snr_db: f64, seed: u64) -> Vec<Complex64> {
    let sigma = (p * FS / (2.0 * band_hz * 10f64.powf(snr_db / 10.0))).sqrt();
    let mut out = Vec::with_capacity(x.len());
    Awgn::new(sigma, seed).unwrap().process(x, &mut out);
    out
}

fn power(x: &[Complex64]) -> f64 {
    x.iter().map(Complex64::norm_sqr).sum::<f64>() / x.len() as f64
}

/// `n` samples of OFDM of `ofdm_mod` (QPSK, FFT `fft`, guard `guard`, the carriers
/// `-active / 2 ..= active / 2` without DC), shifted by 0.0123 carriers, with noise for the SNR
/// in the occupied band, filtered to 1.25 times it.
fn ofdm(n: usize, fft: usize, guard: usize, active: usize, snr_db: f64, seed: u64) -> Vec<C32> {
    let half = (active / 2) as i32;
    let carriers = [CarrierRange {
        first: -half,
        last: half,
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
            fft_size: fft,
            guard_len: guard,
            ..FromLanesConfig::default()
        },
        ..OfdmModConfig::default()
    };
    let mut m = OfdmModBlock::new(&cfg, rate(), &mut VecStorage).unwrap();
    let symbols = n / (fft + guard) + 2;
    let mut rng = Pcg32::new(seed, 5);
    let bits: Vec<f32> = (0..symbols * 2 * active)
        .map(|_| if rng.next_u32() & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    let out = common::run_block(&mut m, &bits, None);
    let x: Vec<Complex64> = out[..n]
        .iter()
        .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
        .collect();
    let mut y = Vec::new();
    FrequencyOffset::new(0.0123 * FS / fft as f64, FS)
        .unwrap()
        .process(&x, &mut y);
    let band = active as f64 * FS / fft as f64;
    let y = add_noise(&y, power(&x), band, snr_db, seed);
    c32(&lowpass(&y, band))
}

/// Complex Gaussian noise filtered to half the band: the cutoff at a quarter of the rate, a
/// transition as wide, whose short response leaves the lags from 16 on uncorrelated.
fn noise(n: usize, seed: u64) -> Vec<C32> {
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    signals::noise(&mut x, &mut Pcg32::new(seed, 7), 0.1);
    c32(&filter(&x, 0.25 * FS, 0.25 * FS))
}

/// BPSK bits spread by a seeded code of `chips` chips of 4 samples (rectangular), one code
/// period per bit, with noise for the SNR in the occupied band (the main lobe, twice the chip
/// rate), filtered to 1.25 times it.
fn dsss(n: usize, chips: usize, snr_db: f64, seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 9);
    let code: Vec<f64> = (0..chips)
        .map(|_| if rng.next_u32() & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    let period = 4 * chips;
    let mut bits = Pcg32::new(seed, 10);
    let mut bit = 1.0;
    let x: Vec<Complex64> = (0..n)
        .map(|i| {
            if i % period == 0 {
                bit = if bits.next_u32() & 1 == 1 { 1.0 } else { -1.0 };
            }
            Complex64::new(bit * code[(i % period) / 4] * 0.3, 0.0)
        })
        .collect();
    let band = FS / 2.0;
    let y = add_noise(&x, power(&x), band, snr_db, seed);
    c32(&lowpass(&y, band))
}

/// QPSK RRC 0.35 at 7.3 samples per symbol with noise for the Es/N0 `snr_db`, filtered to 1.25
/// times its band.
fn qpsk(n: usize, snr_db: f64, seed: u64) -> Vec<C32> {
    let sps = 7.3;
    let mut g = PskTest::new(Psk::Qpsk, sps, 0.35);
    g.pulse = Pulse::RootRaisedCosine;
    g.offset = -(g.span as f64 + 1.0) * sps;
    let symbols = (n as f64 / sps) as usize + 2 * g.span + 4;
    let mut rng = Pcg32::new(seed, 11);
    let bits: Vec<u8> = (0..2 * symbols)
        .map(|_| (rng.next_u32() & 1) as u8)
        .collect();
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    g.generate(&bits, 0, &mut x);
    let p = power(&x);
    let sigma = (p * sps / (2.0 * 10f64.powf(snr_db / 10.0))).sqrt();
    let mut y = Vec::new();
    Awgn::new(sigma, seed).unwrap().process(&x, &mut y);
    c32(&lowpass(&y, 1.35 * FS / sps))
}

/// The summary, the coherent and fluctuation lags and the ofdm figures of every estimate,
/// the input given in calls of one segment each.
#[derive(Debug, Clone)]
struct LagEstimate {
    summary: CyclicFigures,
    lags: Vec<LagFigures>,
    fluct: Vec<LagFigures>,
    ofdm: Option<OfdmFigures>,
}

fn lag_estimates(cfg: &CyclicSpectrumConfig, x: &[C32]) -> Vec<LagEstimate> {
    let mut b = CyclicSpectrumLagBlock::new(cfg, rate(), &mut VecStorage).unwrap();
    let mut out = vec![Packet::default(); 40];
    let mut all = Vec::new();
    for chunk in x.chunks(cfg.max_lag) {
        let p = b.process(chunk, &mut out).unwrap();
        assert_eq!(p.consumed, chunk.len());
        if p.produced > 0 {
            let s = *b.last_figures().unwrap();
            all.push(LagEstimate {
                summary: s,
                lags: (0..s.lags as usize)
                    .map(|k| b.line_figures(k).unwrap())
                    .collect(),
                fluct: (0..s.fluctuations as usize)
                    .map(|k| b.fluctuation_figures(k).unwrap())
                    .collect(),
                ofdm: b.ofdm_figures().copied(),
            });
        }
    }
    all
}

const EST: usize = 64 * 4096;

#[test]
fn ofdm_the_cyclic_prefix_from_minus_5_db() {
    for snr in [-5.0, 0.0, 10.0, 20.0] {
        for seed in 1..=16 {
            let x = ofdm(EST + 4096, 256, 32, 192, snr, seed);
            let e = &lag_estimates(&lag_cfg(), &x)[0];
            assert_eq!(
                e.lags.first().map(|l| l.lag),
                Some(256),
                "{snr} dB seed {seed}: {e:?}"
            );
        }
    }
}

#[test]
fn ofdm_rho_and_offset_at_20_db() {
    let (mut rho, mut off) = (Vec::new(), Vec::new());
    for seed in 1..=16 {
        let x = ofdm(EST + 4096, 256, 32, 192, 20.0, seed);
        let l = lag_estimates(&lag_cfg(), &x)[0].lags[0];
        rho.push(l.rho.unwrap());
        off.push(l.offset_hz.unwrap() / (FS / 256.0));
    }
    near(&rho, 0.110, 0.005, "rho");
    // `offset_hz = -arg(Rc(lag)) fs / (2 pi lag)` with `Rc(tau) = sum x[i + tau] conj(x[i])`:
    // the copy turned against its original, the negative of the shift of the signal.
    near(&off, -0.0123, 0.005, "offset in carriers");
}

#[test]
fn ofdm_lengths_from_the_second_estimate() {
    for snr in [0.0, 10.0, 20.0] {
        for seed in 1..=16 {
            let x = ofdm(2 * EST + 4096, 256, 32, 192, snr, seed);
            let e = lag_estimates(&lag_cfg(), &x);
            assert!(e[0].ofdm.is_none());
            let o = e[1].ofdm.unwrap_or_else(|| panic!("{snr} dB seed {seed}: {e:?}"));
            assert_eq!(
                (o.fft_len, o.guard_len),
                (256, Some(32)),
                "{snr} dB seed {seed}: {o:?}"
            );
        }
    }
}

#[test]
fn ofdm_of_2048_with_a_guard_of_504() {
    let cfg = CyclicSpectrumConfig {
        cycle_fft_size: 65_536,
        averages: 256,
        ..lag_cfg()
    };
    let n = 256 * 4096;
    for seed in 1..=16 {
        let x = ofdm(2 * n + 4096, 2048, 504, 1536, 10.0, seed);
        let e = lag_estimates(&cfg, &x);
        let o = e[1].ofdm.unwrap_or_else(|| panic!("seed {seed}: {:?}", e[1]));
        assert_eq!((o.fft_len, o.guard_len), (2048, Some(504)), "seed {seed}: {o:?}");
    }
}

#[test]
fn the_precision_of_the_period() {
    for (cfg, fft, guard, active, snr, n) in [
        (lag_cfg(), 256, 32, 192, 0.0, EST),
        (
            CyclicSpectrumConfig {
                cycle_fft_size: 65_536,
                averages: 256,
                ..lag_cfg()
            },
            2048,
            504,
            1536,
            10.0,
            256 * 4096,
        ),
    ] {
        let (mut err, mut prec) = (Vec::new(), Vec::new());
        for seed in 1..=32 {
            let x = ofdm(2 * n + 4096, fft, guard, active, snr, seed);
            let o = lag_estimates(&cfg, &x)[1].ofdm.unwrap();
            err.push(o.period - (fft + guard) as f64);
            prec.push(o.period_precision);
        }
        let rms = (err.iter().map(|e| e * e).sum::<f64>() / err.len() as f64).sqrt();
        let mut p = prec.clone();
        p.sort_by(f64::total_cmp);
        let med = 0.5 * (p[15] + p[16]);
        assert!(
            (0.4..=2.0).contains(&(rms / med)),
            "N {fft}: rms {rms}, median precision {med}, errors {err:?}"
        );
    }
}

#[test]
fn dsss_the_code_period_in_the_fluctuations() {
    for seed in 1..=16 {
        let x = dsss(EST + 4096, 127, -5.0, seed);
        let e = &lag_estimates(&lag_cfg(), &x)[0];
        let f = e.fluct.first().unwrap_or_else(|| panic!("seed {seed}: {e:?}"));
        assert_eq!(f.lag % 508, 0, "seed {seed}: {e:?}");
        assert!(e.lags.iter().all(|l| l.lag != 508), "seed {seed}: {e:?}");
    }
}

#[test]
fn noise_has_no_lag() {
    for seed in 1..=30 {
        let x = noise(2 * EST + 4096, seed);
        for e in lag_estimates(&lag_cfg(), &x) {
            assert_eq!(
                (e.summary.lags, e.summary.fluctuations),
                (0, 0),
                "seed {seed}: {e:?}"
            );
            assert!(e.ofdm.is_none());
        }
    }
}

#[test]
fn a_given_lag_gives_the_ofdm_record_from_the_first_estimate() {
    let cfg = CyclicSpectrumConfig {
        lag: 256,
        ..lag_cfg()
    };
    let x = ofdm(EST + 4096, 256, 32, 192, 10.0, 3);
    let o = lag_estimates(&cfg, &x)[0].ofdm.unwrap();
    assert_eq!((o.fft_len, o.guard_len), (256, Some(32)));
    let mut b = CyclicSpectrumLagBlock::new(&cfg, rate(), &mut VecStorage).unwrap();
    let mut out = vec![Packet::default(); 40];
    let p = b.process(&x, &mut out).unwrap();
    let r = records(&out[..p.produced]);
    let last = &r[p.produced - 1].1;
    assert_eq!(last["type"], "ofdm");
    assert_eq!(last["guard_len"], 32);
    assert_eq!(r[0].1["type"], "cyclic");
    assert_eq!(r[1].1["type"], "lag");
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn near(v: &[f64], want: f64, bound: f64, what: &str) {
    let m = mean(v);
    let s = (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt();
    assert!((m - want).abs() <= bound, "{what}: mean {m}, {v:?}");
    for x in v {
        assert!((x - want).abs() <= bound.max(4.0 * s), "{what}: {x}, {v:?}");
    }
}

// ------------------------------------------------------------------ fam

/// The summary and the lines of every estimate.
fn fam_estimates(
    cfg: &CyclicSpectrumConfig,
    x: &[C32],
) -> Vec<(CyclesFigures, Vec<CycleFigures>)> {
    let mut b = CyclicSpectrumBlock::new(cfg, rate(), &mut VecStorage).unwrap();
    let mut out = vec![Packet::default(); 20];
    let mut all = Vec::new();
    // A chunk of one block: at most one estimate ends in it.
    for chunk in x.chunks(cfg.hops * cfg.channels / 4) {
        let p = b.process(chunk, &mut out).unwrap();
        assert_eq!(p.consumed, chunk.len());
        if p.produced > 0 {
            let s = *b.last_figures().unwrap();
            all.push((
                s,
                (0..s.lines as usize)
                    .map(|k| b.line_figures(k).unwrap())
                    .collect(),
            ));
        }
    }
    all
}

/// The samples of a `fam` estimate at the defaults, `B P L`, and the cyclic bin in Hz.
const FAM: usize = 16 * 512 * 16;
const FAM_BIN: f64 = FS / (512.0 * 16.0);

#[test]
fn fam_qpsk_at_3_db() {
    let cfg = CyclicSpectrumConfig::default();
    for seed in 1..=16 {
        let x = qpsk(FAM + 64, 3.0, seed);
        let (s, lines) = &fam_estimates(&cfg, &x)[0];
        let first = lines.first().unwrap_or_else(|| panic!("seed {seed}: {s:?}"));
        assert!(
            (first.alpha_hz - FS / 7.3).abs() <= FAM_BIN,
            "seed {seed}: {lines:?}"
        );
    }
}

#[test]
fn fam_dsss_at_the_chip_rate() {
    let cfg = CyclicSpectrumConfig::default();
    for seed in 1..=16 {
        let x = dsss(FAM + 64, 31, 0.0, seed);
        let (_, lines) = &fam_estimates(&cfg, &x)[0];
        assert!(
            lines.iter().any(|l| (l.alpha_hz - FS / 4.0).abs() <= FAM_BIN),
            "seed {seed}: {lines:?}"
        );
    }
}

#[test]
fn fam_noise_has_no_line() {
    let cfg = CyclicSpectrumConfig::default();
    for seed in 1..=30 {
        let x = noise(2 * FAM + 64, seed);
        for (s, l) in fam_estimates(&cfg, &x) {
            assert_eq!(s.lines, 0, "seed {seed}: {l:?}");
        }
    }
}

#[test]
fn fam_all_channels_of_a_half_band() {
    let cfg = CyclicSpectrumConfig {
        min_channel_db: 0.0,
        ..CyclicSpectrumConfig::default()
    };
    let x = noise(FAM + 64, 4);
    let (s, lines) = &fam_estimates(&cfg, &x)[0];
    // A channel is used at most 0 dB below the strongest: only the strongest.
    assert!(s.channels >= 1 && s.channels <= 32, "{s:?}");
    for l in lines {
        assert!(l.alpha_hz.is_finite() && l.coherence.is_finite(), "{l:?}");
    }
    let cfg = CyclicSpectrumConfig {
        min_channel_db: 30.0,
        ..CyclicSpectrumConfig::default()
    };
    let (s, _) = &fam_estimates(&cfg, &x)[0];
    // The pass band and the transition band of the filter (up to three eighths of the rate on
    // either side): 16 to 48 of the 64 channels.
    assert!((16..=48).contains(&s.channels), "{s:?}");
}

// ------------------------------------------------------------------ both

fn small_lag() -> CyclicSpectrumConfig {
    CyclicSpectrumConfig {
        max_lag: 256,
        averages: 5,
        cycle_fft_size: 1024,
        lag: 0,
        min_lag: 8,
        ..lag_cfg()
    }
}

fn small_fam() -> CyclicSpectrumConfig {
    CyclicSpectrumConfig {
        channels: 16,
        hops: 64,
        blocks: 3,
        ..CyclicSpectrumConfig::default()
    }
}

#[test]
fn records_do_not_depend_on_the_chunks() {
    let x = ofdm(4 * 5 * 256 + 300, 64, 16, 48, 10.0, 7);
    let lag = small_lag();
    let mut b = CyclicSpectrumLagBlock::new(&lag, rate(), &mut VecStorage).unwrap();
    let want = run_packets(
        &mut b,
        &x,
        &mut core::iter::repeat(x.len()),
        &mut core::iter::repeat(64),
    );
    assert!(want.len() >= 4);
    for plan in twenty_plans(5) {
        let mut b = CyclicSpectrumLagBlock::new(&lag, rate(), &mut VecStorage).unwrap();
        let room = ChunkPlan::new(plan.seed() + 1, 3);
        let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
        assert_eq!(got, want, "{plan:?}");
    }
    let fam = small_fam();
    let mut b = CyclicSpectrumBlock::new(&fam, rate(), &mut VecStorage).unwrap();
    let want = run_packets(
        &mut b,
        &x,
        &mut core::iter::repeat(x.len()),
        &mut core::iter::repeat(64),
    );
    assert!(want.len() >= 3);
    for plan in twenty_plans(6) {
        let mut b = CyclicSpectrumBlock::new(&fam, rate(), &mut VecStorage).unwrap();
        let room = ChunkPlan::new(plan.seed() + 1, 3);
        let got = run_packets(&mut b, &x, &mut plan.sizes(), &mut room.sizes());
        assert_eq!(got, want, "{plan:?}");
    }
}

#[test]
fn extremes() {
    let lag = small_lag();
    let fam = small_fam();
    let span = 5 * 256;
    // Silence: no line, no panic.
    let e = lag_estimates(&lag, &vec![C32::default(); 3 * span]);
    assert_eq!(e.len(), 2);
    for x in &e {
        assert_eq!((x.summary.lags, x.summary.fluctuations, x.summary.bad), (0, 0, 0));
    }
    let f = fam_estimates(&fam, &vec![C32::default(); 3 * 3 * 64 * 4]);
    for (s, _) in &f {
        assert_eq!((s.lines, s.channels, s.bad), (0, 0, 0));
    }
    // Full scale: finite figures.
    let x = ofdm(3 * span, 64, 16, 48, 30.0, 1);
    let peak = x.iter().map(|v| v.re.abs().max(v.im.abs())).fold(0.0, f32::max);
    let full: Vec<C32> = x.iter().map(|v| C32::new(v.re / peak, v.im / peak)).collect();
    for e in lag_estimates(&lag, &full) {
        assert!(e.lags.iter().all(|l| l.rho.unwrap().is_finite()));
    }
    // NaN and infinities: the segment and the one before it bad (lag), the block bad (fam);
    // the next estimate valid again.
    for bad in [
        C32::new(f32::NAN, 0.0),
        C32::new(0.0, f32::INFINITY),
        C32::new(f32::NEG_INFINITY, 0.0),
    ] {
        let mut y = full.clone();
        y[300] = bad;
        let e = lag_estimates(&lag, &y);
        assert_eq!(e[0].summary.bad, 2, "{bad:?}: {:?}", e[0].summary);
        assert_eq!(e[1].summary.bad, 0);
        let mut z = full.clone();
        z[300] = bad;
        let f = fam_estimates(&fam, &z[..2 * 3 * 64 * 4 + 12]);
        assert!(f[0].0.bad >= 1, "{bad:?}");
        assert_eq!(f[1].0.bad, 0);
        // Every segment bad: no line.
        let nan = vec![bad; 3 * span];
        let e = lag_estimates(&lag, &nan);
        assert_eq!((e[0].summary.bad, e[0].summary.lags), (5, 0));
        let f = fam_estimates(&fam, &nan);
        assert_eq!((f[0].0.bad, f[0].0.lines), (3, 0));
    }
    // An empty capture: no record.
    let mut b = CyclicSpectrumLagBlock::new(&lag, rate(), &mut VecStorage).unwrap();
    let mut out = vec![Packet::default(); 4];
    assert_eq!(b.process(&[], &mut out).unwrap().produced, 0);
    assert!(b.last_figures().is_none());
    // A full output: the records wait, no input taken.
    let mut b = CyclicSpectrumLagBlock::new(&lag, rate(), &mut VecStorage).unwrap();
    let p = b.process(&full, &mut []).unwrap();
    assert_eq!((p.consumed, p.produced), (6 * 256, 0));
    let p = b.process(&full[6 * 256..], &mut out).unwrap();
    assert!(p.produced >= 1);
}

#[test]
fn a_reset_at_a_gap_starts_the_grid_again() {
    let x = ofdm(4 * 5 * 256, 64, 16, 48, 10.0, 8);
    for fam in [false, true] {
        let run = |b: &mut dyn FnMut(&[C32], &mut [Packet]) -> usize, x: &[C32]| {
            let mut out = vec![Packet::default(); 64];
            let n = b(x, &mut out);
            out.truncate(n);
            out
        };
        let (mut a, mut fresh): (Box<dyn Block<In = C32, Out = sdrk_blocks::Packets>>, Box<dyn Block<In = C32, Out = sdrk_blocks::Packets>>) = if fam {
            (
                Box::new(CyclicSpectrumBlock::new(&small_fam(), rate(), &mut VecStorage).unwrap()),
                Box::new(CyclicSpectrumBlock::new(&small_fam(), rate(), &mut VecStorage).unwrap()),
            )
        } else {
            (
                Box::new(CyclicSpectrumLagBlock::new(&small_lag(), rate(), &mut VecStorage).unwrap()),
                Box::new(CyclicSpectrumLagBlock::new(&small_lag(), rate(), &mut VecStorage).unwrap()),
            )
        };
        let mut out = vec![Packet::default(); 64];
        a.process(&x[..2000], &mut out).unwrap();
        a.reset();
        let got = run(&mut |x, o| a.process(x, o).unwrap().produced, &x[2000..]);
        let want = run(&mut |x, o| fresh.process(x, o).unwrap().produced, &x[2000..]);
        assert_eq!(got, want, "fam {fam}");
        assert!(!got.is_empty());
    }
}

#[test]
fn the_configuration_is_checked() {
    let fs = rate();
    let ok = lag_cfg();
    assert!(ok.validate(fs).is_ok());
    let bad = |c: CyclicSpectrumConfig| c.validate(fs).is_err();
    for c in [
        CyclicSpectrumConfig { false_alarm: 1e-13, ..ok },
        CyclicSpectrumConfig { false_alarm: 0.02, ..ok },
        CyclicSpectrumConfig { max_lines: 0, ..ok },
        CyclicSpectrumConfig { max_lines: 17, ..ok },
        CyclicSpectrumConfig { channels: 8, ..ok },
        CyclicSpectrumConfig { channels: 48, ..ok },
        CyclicSpectrumConfig { channels: 512, ..ok },
        CyclicSpectrumConfig { hops: 32, ..ok },
        CyclicSpectrumConfig { hops: 100, ..ok },
        CyclicSpectrumConfig { hops: 8192, ..ok },
        CyclicSpectrumConfig { blocks: 0, ..ok },
        CyclicSpectrumConfig { blocks: 4097, ..ok },
        CyclicSpectrumConfig { min_channel_db: 61.0, ..ok },
        CyclicSpectrumConfig { max_lag: 32, ..ok },
        CyclicSpectrumConfig { max_lag: 3000, ..ok },
        CyclicSpectrumConfig { max_lag: 65_536, ..ok },
        CyclicSpectrumConfig { averages: 0, ..ok },
        CyclicSpectrumConfig { min_lag: 0, ..ok },
        CyclicSpectrumConfig { min_lag: 2049, ..ok },
        CyclicSpectrumConfig { cycle_fft_size: 512, ..ok },
        CyclicSpectrumConfig { cycle_fft_size: 20_000, ..ok },
        CyclicSpectrumConfig { lag: 4097, ..ok },
        // cycle_fft_size above A M
        CyclicSpectrumConfig { averages: 2, ..ok },
    ] {
        assert!(bad(c), "{c:?}");
    }
    for c in [
        CyclicSpectrumConfig { min_lag: 2048, ..ok },
        CyclicSpectrumConfig { lag: 4096, ..ok },
        CyclicSpectrumConfig { averages: 4, ..ok },
        CyclicSpectrumConfig { max_lag: 32_768, ..ok },
        CyclicSpectrumConfig { channels: 256, hops: 4096, ..CyclicSpectrumConfig::default() },
    ] {
        assert!(!bad(c), "{c:?}");
    }
    assert!(ok.validate(Rate::hz(1 << 33).unwrap()).is_err());
    let mut c = CyclicSpectrumConfig::default();
    c.set("method", ParamValue::Choice(1)).unwrap();
    assert_eq!(c.method, CyclicSpectrumMethod::Lag);
    assert!(matches!(c.set("nope", ParamValue::I64(1)), Err(Error::UnknownParameter)));
    // At run time.
    let mut b = CyclicSpectrumLagBlock::new(&ok, rate(), &mut VecStorage).unwrap();
    b.set_param("false_alarm", ParamValue::F64(1e-3)).unwrap();
    assert!(b.set_param("min_lag", ParamValue::I64(4000)).is_err());
    assert!(b.set_param("max_lag", ParamValue::I64(1024)).is_err());
    b.set_param("lag", ParamValue::I64(256)).unwrap();
    assert_eq!(b.param("lag").unwrap(), ParamValue::I64(256));
}

#[test]
fn storage_is_exact() {
    let lag = lag_cfg();
    let bytes =
        CyclicSpectrumLagBlock::<sdrk_blocks::ArenaStorage<'_>>::storage_bytes(&lag, rate())
            .unwrap();
    assert!(bytes < 800 * 1024, "{bytes}");
    common::check_exact_storage(bytes, |s| {
        CyclicSpectrumLagBlock::new(&lag, rate(), s).map(|_| ())
    });
    let fam = CyclicSpectrumConfig::default();
    let bytes =
        CyclicSpectrumBlock::<sdrk_blocks::ArenaStorage<'_>>::storage_bytes(&fam, rate()).unwrap();
    assert!(bytes < 450 * 1024, "{bytes}");
    common::check_exact_storage(bytes, |s| CyclicSpectrumBlock::new(&fam, rate(), s).map(|_| ()));
}
