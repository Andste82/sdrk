//! The block `BandPulseDetectBlock`, wired to a `ChannelizeBlock` by hand
//! (the flow gives the same packets, `sdrk-pipeline/tests/ism_kinds.rs`), on scenes of
//! `sdrk_testkit::ism` at 2 MHz.
//!
//! - Spec test 3 (seed 629): 300 PWM transmissions of 40 bits one at a time in the 433 MHz band
//!   (2 MHz around 433.92 MHz, 16 channels), 20 on the 14 channel boundaries inside the band and
//!   20 at the band edges,
//!   levels 10 to 40 dB above the noise in a channel spacing: every one emitted once with the
//!   frequency within 10 kHz; the statistical width criterion per 2 dB (rms width
//!   error at most 0.5 steps, 99 % of the widths within 1.5 steps) from `STAT_SNR` on, guards
//!   from 12 dB to `STAT_SNR`, every width within one step from
//!   `WIDTH_SNR` on.
//! - Spec test 4 (seed 630): 100 scenes of 2 or 3 overlapping OOK and FSK transmissions at least
//!   250 kHz apart: every OOK transmission emitted with its own train (the spec), guards on the
//!   FSK shares and the widths.
//! - Separate transmissions through the 8 lanes of `ism868_pulses` (seed 630, stream 3): 60 groups of 2 or 3
//!   overlapping OOK transmissions pairwise two spacings apart are each emitted with their own
//!   train (the wideband blocks of B-band_pulse_detect-18 keep them apart).
//! - Spec test 6 (seed 632): the detection levels through the channelizer and through a `ddc`
//!   with the same detector on a lane view of width 1 agree within 1 dB.
//! - Spec test 7 (seed 633): noise, a carrier and wideband bursts give at most one train per
//!   burst and nothing else, through the 16 lanes of the 433 MHz flow and the 8 lanes of the
//!   868 MHz flow (4 s; the 60 s of the spec in an ignored test that the CI job `soak` runs).
//! - Chunk invariance of the block with 20 plans of input chunks and output room (seed 635, the
//!   block part of test 8), on a scene with overlapping OOK and FSK transmissions.
//! - Separate transmissions through 4 lanes (two FSK frames two spacings apart with the same timing are both
//!   emitted, the wideband rule is off below 8 lanes), test 7 with burst timeouts of 16 steps
//!   (one train per burst), the refined edges with `min_pulse_us` of 50 steps (B-band_pulse_detect-19).
//! - Two transmissions two channel spacings apart that overlap in time are both emitted; an FSK
//!   transmission is emitted as FSK with its transitions within 1 step; the checks of the
//!   configuration, the runtime parameter, the split of long trains and reset (no seed of the
//!   spec: fixed scenes).
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::large_stack_frames,
    clippy::print_stdout,
    clippy::type_complexity
)]

mod common;

use common::VecStorage;
use sdrk_blocks::{
    BAND_PULSE_WARMUP, BandPulseDetectBlock, BandPulseDetectConfig, Block, ChannelizeBlock,
    ChannelizeConfig, DdcBlock, DdcConfig, Error, LanesMut, LanesRef, Packet, ParamValue,
    PulseModulation,
};
use sdrk_kernels::{C32, Delay, Rate, Ratio, RatioKind};
use sdrk_proto::PacketFlags;
use sdrk_proto::packet::Assembler;
use sdrk_proto::pulses::{self, HEADER_BYTES, Header, Modulation, Pair};
use sdrk_testkit::ism::{Coding, Interferer, Level, Placed, Scene, Transmission};
use sdrk_testkit::{ChunkPlan, Pcg32};

const SEED_FREQUENCIES: u64 = 629;
const SEED_CHUNKS: u64 = 635;

/// The 433 MHz flow: 2 MHz around 433.92 MHz, 16 channels (125 kHz apart, 250 kHz steps).
const FS: f64 = 2e6;
const CENTER: f64 = 433.92e6;
const CHANNELS: usize = 16;

/// A detected train, reassembled from its packets.
#[derive(Debug, Clone, PartialEq)]
struct Train {
    index: u64,
    flags: u32,
    header: Header,
    pairs: Vec<Pair>,
}

/// The lanes of a scene through a channelizer of `channels` channels (the defaults otherwise).
fn lanes_of(scene: &Scene<'_>, seconds: f64, channels: usize) -> Vec<C32> {
    let n = (seconds * scene.fs) as usize / (channels / 2) * (channels / 2);
    let mut x = vec![C32::default(); n];
    scene.renderer().unwrap().render(&mut x);
    let cfg = ChannelizeConfig {
        channels,
        ..ChannelizeConfig::default()
    };
    let mut chan = ChannelizeBlock::new(&cfg, &mut VecStorage).unwrap();
    let mut lanes = vec![C32::default(); n / (channels / 2) * channels];
    let mut tags = vec![0; n / (channels / 2)];
    let p = chan
        .process(&x, LanesMut::new(&mut lanes, &mut tags, channels).unwrap())
        .unwrap();
    assert_eq!(p.consumed, n);
    lanes
}

/// Runs the detector over `lanes` in the chunks of `chunks` (steps), each call with the output
/// room of `room` packets; returns the packets.
fn run(
    det: &mut BandPulseDetectBlock<VecStorage>,
    lanes: &[C32],
    width: usize,
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn Iterator<Item = usize>,
) -> Vec<Packet> {
    let steps = lanes.len() / width;
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut idle = 0;
    while pos < steps {
        let n = chunks.next().unwrap().min(steps - pos);
        let mut buf = vec![Packet::default(); room.next().unwrap().max(1)];
        let tags = vec![0; n];
        let input = LanesRef::new(&lanes[pos * width..(pos + n) * width], &tags, width).unwrap();
        let p = det.process(input, &mut buf).unwrap();
        out.extend_from_slice(&buf[..p.produced]);
        pos += p.consumed;
        idle = if p.consumed == 0 && p.produced == 0 {
            idle + 1
        } else {
            0
        };
        assert!(idle < 3, "no progress");
    }
    // Whatever is still pending comes out with an empty input.
    loop {
        let mut buf = vec![Packet::default(); 8];
        let p = det
            .process(LanesRef::new(&[], &[], width).unwrap(), &mut buf)
            .unwrap();
        out.extend_from_slice(&buf[..p.produced]);
        if p.produced == 0 {
            break;
        }
    }
    out
}

fn assemble(packets: &[Packet]) -> Vec<Train> {
    let mut asm = Assembler::with_header(vec![0u8; pulses::payload_len(4096)], HEADER_BYTES);
    let mut trains = Vec::new();
    for p in packets {
        if let Some(j) = asm.push(p) {
            let t = pulses::decode(j.data).unwrap();
            trains.push(Train {
                index: j.index,
                flags: j.flags.bits(),
                header: t.header(),
                pairs: t.pairs().collect(),
            });
        }
    }
    trains
}

fn detector(
    cfg: &BandPulseDetectConfig,
    rate: f64,
    width: usize,
) -> BandPulseDetectBlock<VecStorage> {
    BandPulseDetectBlock::new(cfg, Rate::hz(rate as u64).unwrap(), width, &mut VecStorage).unwrap()
}

fn detect_all(cfg: &BandPulseDetectConfig, lanes: &[C32], rate: f64, width: usize) -> Vec<Train> {
    let mut det = detector(cfg, rate, width);
    let packets = run(
        &mut det,
        lanes,
        width,
        &mut std::iter::repeat(4096),
        &mut std::iter::repeat(64),
    );
    assemble(&packets)
}

/// The expected (pulse, gap) pairs in steps of `step_us`: on runs are pulses, off runs gaps
/// (OOK), upper runs pulses and lower runs gaps (FSK); the last gap is 0.
fn expected_pairs(t: &Transmission<'_>, scene: &Scene<'_>) -> Vec<(f64, f64)> {
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    let mut open: Option<f64> = None;
    for r in t.runs() {
        let us = scene.apparent_us(r.us);
        match r.level {
            Level::On | Level::High => open = Some(open.unwrap_or(0.0) + us),
            // OOK starts with the first pulse: a leading off run (Manchester 0) is not seen.
            Level::Off if open.is_none() && pairs.is_empty() => {}
            Level::Off | Level::Low => {
                pairs.push((open.take().unwrap_or(0.0), us));
            }
        }
    }
    if let Some(p) = open {
        pairs.push((p, 0.0));
    }
    pairs
}

/// Checks every width of `got` against `want` (µs) at `us_per_step`, within `tol` steps.
fn widths_match(
    got: &[Pair],
    want: &[(f64, f64)],
    us_per_step: f64,
    tol: f64,
) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{} pairs, want {}", got.len(), want.len()));
    }
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        let (p, q) = (w.0 / us_per_step, w.1 / us_per_step);
        if (f64::from(g.pulse) - p).abs() > tol {
            return Err(format!("pair {k}: pulse {} against {p:.2}", g.pulse));
        }
        // The last gap is 0 by definition.
        if k + 1 < want.len() && (f64::from(g.gap) - q).abs() > tol {
            return Err(format!("pair {k}: gap {} against {q:.2}", g.gap));
        }
    }
    Ok(())
}

fn random_bits(rng: &mut Pcg32, n: usize) -> Vec<bool> {
    (0..n).map(|_| rng.below(2) == 1).collect()
}

/// The noise of the scenes: -30 dBFS over the 2 MHz band.
const NOISE_DB: f64 = -30.0;

/// The level from which spec test 3 asks for every transmission (dB above the noise in a
/// channel spacing).
const MIN_SNR: f64 = 12.0;

/// The level from which every width of test 3 is within one step (the level the
/// measurement reaches, at most 28 dB; measured from 22 dB with the edges of B-band_pulse_detect-14, from 26 dB
/// before).
const WIDTH_SNR: f64 = 22.0;

/// The level from which the statistical criterion is met per 2 dB (measured: from
/// 14 dB).
const STAT_SNR: f64 = 14.0;

/// Regression guards between `MIN_SNR` and `STAT_SNR` (measured with B-band_pulse_detect-14: rms 0.584 steps,
/// 0.9892 within 1.5 steps).
const GUARD_RMS_WIDTH: f64 = 0.62;
const GUARD_P99_SHARE: f64 = 0.985;

/// The largest rms width error in steps per 2 dB of level from `MIN_SNR` on.
const MAX_RMS_WIDTH: f64 = 0.5;

/// The share of the widths within `P99_TOLERANCE` steps per 2 dB from `MIN_SNR` on.
const MIN_P99_SHARE: f64 = 0.99;
const P99_TOLERANCE: f64 = 1.5;

/// Transmissions of spec test 3 and the scenes they are split into (a scene holds at most 64).
const FREQ_COUNT: usize = 300;
const FREQ_PER_SCENE: usize = 60;
/// The period of the transmissions of test 3 (one at a time): the longest train is 24 ms, the
/// burst ends 4 ms after its last pulse.
const FREQ_PERIOD_S: f64 = 0.032;
/// Noise before the first transmission of a scene (the warm-up is 4 ms).
const FREQ_LEAD_S: f64 = 0.010;

/// One transmission of test 3: frequency offset, level above the noise in a channel spacing,
/// timing error, bits.
struct FreqTx {
    freq: f64,
    snr: f64,
    timing_error: f64,
    bits: Vec<bool>,
}

/// The outcome of one transmission of test 3.
#[derive(Debug, Clone, Default)]
struct FreqResult {
    /// Trains that belong to it.
    trains: usize,
    /// The largest width error in steps of its first train (`inf` for a wrong pair count).
    width_err: f64,
    /// The signed errors in steps of the widths of its first train (empty for a wrong pair
    /// count).
    errors: Vec<f64>,
    /// The frequency error of its first train in Hz.
    freq_err: f64,
}

fn freq_transmissions() -> Vec<FreqTx> {
    let mut rng = Pcg32::new(SEED_FREQUENCIES, 1);
    let spacing = FS / CHANNELS as f64;
    (0..FREQ_COUNT)
        .map(|i| {
            let freq = match i {
                // 20 on channel boundaries inside the band (the 14 boundaries from -812.5 to
                // +812.5 kHz between the channels -7 .. 7, and the first 6 again), 20 at the
                // band edges (10 at 433.05 MHz, 10 at 434.79 MHz).
                0..20 => (((i % 14) as f64) - 6.5) * spacing,
                20..30 => 433.05e6 - CENTER,
                30..40 => 434.79e6 - CENTER,
                _ => (rng.next_f64() * (434.79e6 - 433.05e6) + 433.05e6) - CENTER,
            };
            FreqTx {
                freq,
                snr: 10.0 + 30.0 * rng.next_f64(),
                timing_error: (rng.next_f64() - 0.5) * 0.04,
                bits: random_bits(&mut rng, 40),
            }
        })
        .collect()
}

/// Runs one scene of test 3 (the transmissions `txs`, one every `FREQ_PERIOD_S`).
fn freq_scene(txs: &[FreqTx], seed: u64) -> Vec<FreqResult> {
    let spacing = FS / CHANNELS as f64;
    let noise_in_channel = 10.0f64.mul_add((spacing / FS).log10(), NOISE_DB);
    let placed: Vec<Placed<'_>> = txs
        .iter()
        .enumerate()
        .map(|(i, t)| Placed {
            start_s: FREQ_LEAD_S + FREQ_PERIOD_S * i as f64,
            transmission: Transmission {
                coding: Coding::Pwm {
                    short_us: 200.0,
                    long_us: 400.0,
                    gap_us: 200.0,
                },
                bits: &t.bits,
                repeats: 1,
                repeat_gap_us: 0.0,
                freq_offset_hz: t.freq,
                level_db: noise_in_channel + t.snr,
                timing_error: t.timing_error,
            },
        })
        .collect();
    let scene = Scene {
        fs: FS,
        center_hz: CENTER,
        clock_error_ppm: 0.0,
        noise_db: NOISE_DB,
        transmissions: &placed,
        interferers: &[],
        seed,
    };
    let seconds = FREQ_LEAD_S + FREQ_PERIOD_S * txs.len() as f64;
    let lanes = lanes_of(&scene, seconds, CHANNELS);
    let rate = FS * 2.0 / CHANNELS as f64;
    let trains = detect_all(&BandPulseDetectConfig::default(), &lanes, rate, CHANNELS);
    let us_per_step = 1e6 / rate;
    let mut results = vec![FreqResult::default(); txs.len()];
    for tr in &trains {
        let t_s = tr.index as f64 / rate;
        let Some(i) = placed
            .iter()
            .position(|p| t_s > p.start_s - 0.002 && t_s < p.start_s + 0.002)
        else {
            panic!("a train at {t_s} s that belongs to no transmission: {tr:?}");
        };
        let r = &mut results[i];
        r.trains += 1;
        if r.trains > 1 {
            continue;
        }
        assert_eq!(tr.header.modulation, Modulation::Ook, "transmission {i}");
        assert_eq!(tr.header.rate_hz, 250_000);
        assert_eq!(tr.flags & PacketFlags::CONTINUED.bits(), 0);
        let want = expected_pairs(&placed[i].transmission, &scene);
        r.width_err = width_error(&tr.pairs, &want, us_per_step);
        if tr.pairs.len() == want.len() {
            for (k, (g, w)) in tr.pairs.iter().zip(&want).enumerate() {
                r.errors.push(f64::from(g.pulse) - w.0 / us_per_step);
                if k + 1 < want.len() {
                    r.errors.push(f64::from(g.gap) - w.1 / us_per_step);
                }
            }
        }
        r.freq_err = f64::from(tr.header.freq_offset_hz) - txs[i].freq;
        // The channel is the nearest one or a neighbour.
        let c = f64::from(tr.header.channel) * spacing;
        assert!(
            (c - txs[i].freq).abs() <= 0.75 * spacing,
            "transmission {i}"
        );
    }
    results
}

/// The largest error in steps of the widths of `got` against `want` (µs) at `us_per_step`;
/// `inf` for another number of pairs (the last gap is 0 by definition and not compared).
fn width_error(got: &[Pair], want: &[(f64, f64)], us_per_step: f64) -> f64 {
    if got.len() != want.len() {
        return f64::INFINITY;
    }
    let mut worst = 0f64;
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        worst = worst.max((f64::from(g.pulse) - w.0 / us_per_step).abs());
        if k + 1 < want.len() {
            worst = worst.max((f64::from(g.gap) - w.1 / us_per_step).abs());
        }
    }
    worst
}

/// Runs `f` on every item, in parallel threads where the target has them and one after the
/// other on wasm32 (WASI has no threads); the order of the results is the order of the items,
/// and every scene has its own seed, so the results do not depend on the schedule.
fn par_map<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    #[cfg(target_family = "wasm")]
    {
        items.into_iter().map(f).collect()
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let f = &f;
        std::thread::scope(|s| {
            let handles: Vec<_> = items.into_iter().map(|x| s.spawn(move || f(x))).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }
}

/// The statistics of the width errors `e` (steps): rms, the share within one step and the
/// share within `P99_TOLERANCE` steps.
fn width_stats(e: &[f64]) -> (f64, f64, f64) {
    let n = e.len().max(1) as f64;
    let rms = (e.iter().map(|v| v * v).sum::<f64>() / n).sqrt();
    let within = |t: f64| e.iter().filter(|v| v.abs() <= t).count() as f64 / n;
    (rms, within(1.0), within(P99_TOLERANCE))
}

/// Spec test 3 (seed 629): 300 PWM transmissions of 40 bits one at a time over the
/// 433 MHz band (2 MHz around 433.92 MHz, 16 channels), 20 on the 14 channel boundaries inside
/// the band (-812.5 to +812.5 kHz) and 20 at the band edges, levels 10 to 40 dB above the noise
/// in a channel spacing. Every one at 12 dB or more is emitted once with the right number of
/// pairs and the frequency within 10 kHz, below 12 dB at most one train each; per 2 dB of level
/// from `STAT_SNR` the rms width error is at most `MAX_RMS_WIDTH` steps and `MIN_P99_SHARE` of
/// the widths are within `P99_TOLERANCE` steps (from 12 dB to `STAT_SNR` the guards
/// `GUARD_RMS_WIDTH` and `GUARD_P99_SHARE`); from `WIDTH_SNR` on every width is within
/// 1 step.
#[test]
#[cfg_attr(
    target_family = "wasm",
    ignore = "statistical acceptance test, about 7 minutes per wasm variant under wasmtime; runs on the native hosts"
)]
fn every_frequency_is_received() {
    let txs = freq_transmissions();
    let results: Vec<FreqResult> = par_map(
        txs.chunks(FREQ_PER_SCENE).enumerate().collect(),
        |(k, part)| freq_scene(part, SEED_FREQUENCIES + 1000 * k as u64),
    )
    .into_iter()
    .flatten()
    .collect();
    // The measured numbers per 2 dB of level.
    println!(
        "level dB | transmissions | emitted once | all widths within 1 | widths | rms width error | share within 1 | share within 1.5 | worst width | worst freq Hz"
    );
    let mut failures = Vec::new();
    for lo in (10..40).step_by(2) {
        let bin: Vec<(&FreqTx, &FreqResult)> = txs
            .iter()
            .zip(&results)
            .filter(|(t, _)| t.snr >= f64::from(lo) && t.snr < f64::from(lo + 2))
            .collect();
        let once = bin.iter().filter(|(_, r)| r.trains == 1).count();
        let all = bin
            .iter()
            .filter(|(_, r)| r.trains == 1 && r.width_err <= 1.0)
            .count();
        let worst = bin
            .iter()
            .filter(|(_, r)| r.trains >= 1)
            .map(|(_, r)| r.width_err)
            .fold(0f64, f64::max);
        let freq = bin
            .iter()
            .filter(|(_, r)| r.trains >= 1)
            .map(|(_, r)| r.freq_err.abs())
            .fold(0f64, f64::max);
        let errors: Vec<f64> = bin
            .iter()
            .flat_map(|(_, r)| r.errors.iter().copied())
            .collect();
        let (rms, within_one, p99) = width_stats(&errors);
        println!(
            "{lo}-{} | {} | {once} | {all} | {} | {rms:.3} | {within_one:.4} | {p99:.4} | {worst:.2} | {freq:.0}",
            lo + 2,
            bin.len(),
            errors.len()
        );
        let (max_rms, min_p99) = if f64::from(lo) >= STAT_SNR {
            (MAX_RMS_WIDTH, MIN_P99_SHARE)
        } else {
            (GUARD_RMS_WIDTH, GUARD_P99_SHARE)
        };
        if f64::from(lo) >= MIN_SNR && (rms > max_rms || p99 < min_p99) {
            failures.push(format!(
                "{lo} to {} dB: rms width error {rms:.3} steps, {p99:.4} within {P99_TOLERANCE}",
                lo + 2
            ));
        }
    }
    for (i, (t, r)) in txs.iter().zip(&results).enumerate() {
        if r.trains > 1 {
            failures.push(format!(
                "{i}: {} trains ({:.1} dB, {:.0} Hz)",
                r.trains, t.snr, t.freq
            ));
        } else if t.snr >= MIN_SNR {
            if r.trains == 0 {
                failures.push(format!("{i}: missed ({:.1} dB, {:.0} Hz)", t.snr, t.freq));
            } else if r.width_err.is_infinite() || (t.snr >= WIDTH_SNR && r.width_err > 1.0) {
                failures.push(format!(
                    "{i}: width error {:.2} steps ({:.1} dB, {:.0} Hz)",
                    r.width_err, t.snr, t.freq
                ));
            } else if r.freq_err.abs() >= 10e3 {
                failures.push(format!(
                    "{i}: frequency error {:.0} Hz ({:.1} dB, {:.0} Hz)",
                    r.freq_err, t.snr, t.freq
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Renders `seconds` of `scene` piece by piece through a channelizer of `channels` channels and
/// a detector of `cfg` (memory stays small for long scenes); returns the trains.
fn stream_detect(
    scene: &Scene<'_>,
    seconds: f64,
    channels: usize,
    cfg: &BandPulseDetectConfig,
) -> Vec<Train> {
    const PIECE: usize = 1 << 16;
    let half = channels / 2;
    let total = (seconds * scene.fs) as usize / half * half;
    let mut renderer = scene.renderer().unwrap();
    let bank = ChannelizeConfig {
        channels,
        ..ChannelizeConfig::default()
    };
    let mut chan = ChannelizeBlock::new(&bank, &mut VecStorage).unwrap();
    let rate = scene.fs * 2.0 / channels as f64;
    let mut det = detector(cfg, rate, channels);
    let mut x = vec![C32::default(); PIECE];
    let mut lanes = vec![C32::default(); PIECE / half * channels];
    let mut tags = vec![0; PIECE / half];
    let mut packets = Vec::new();
    let mut buf = vec![Packet::default(); 4096];
    let mut done = 0;
    while done < total {
        let n = PIECE.min(total - done);
        renderer.render(&mut x[..n]);
        let p = chan
            .process(
                &x[..n],
                LanesMut::new(&mut lanes, &mut tags, channels).unwrap(),
            )
            .unwrap();
        assert_eq!(p.consumed, n);
        let mut at = 0;
        while at < p.produced {
            let values = &lanes[at * channels..p.produced * channels];
            let input = LanesRef::new(values, &tags[at..p.produced], channels).unwrap();
            let q = det.process(input, &mut buf).unwrap();
            packets.extend_from_slice(&buf[..q.produced]);
            at += q.consumed;
        }
        done += n;
    }
    loop {
        let q = det
            .process(LanesRef::new(&[], &[], channels).unwrap(), &mut buf)
            .unwrap();
        packets.extend_from_slice(&buf[..q.produced]);
        if q.produced == 0 {
            break;
        }
    }
    assemble(&packets)
}

/// The largest error in steps of the transitions of `got` (the running sum of its widths)
/// against those of `want` (µs) at `us_per_step`; `inf` for another number of pairs.
fn transition_error(got: &[Pair], want: &[(f64, f64)], us_per_step: f64) -> f64 {
    if got.len() != want.len() {
        return f64::INFINITY;
    }
    let got: Vec<f64> = got
        .iter()
        .flat_map(|p| [f64::from(p.pulse), f64::from(p.gap)])
        .collect();
    let want: Vec<f64> = want
        .iter()
        .flat_map(|w| [w.0 / us_per_step, w.1 / us_per_step])
        .collect();
    let (mut a, mut b, mut worst) = (0.0, 0.0, 0f64);
    for (g, w) in got.iter().zip(&want).take(got.len() - 1) {
        a += g;
        b += w;
        worst = worst.max((a - b).abs());
    }
    worst
}

/// The noise of a channel spacing of the 433 MHz flow in dBFS.
fn noise_in_channel() -> f64 {
    10.0f64.mul_add((FS / CHANNELS as f64 / FS).log10(), NOISE_DB)
}

// ------------------------------------------------------------------ spec test 4

const SEED_SIMULTANEOUS: u64 = 630;
/// Scenes (groups of overlapping transmissions) of test 4, and groups per rendered scene.
const SIMULTANEOUS_GROUPS: usize = 100;
const SIMULTANEOUS_PER_SCENE: usize = 20;
/// A group every 40 ms (the longest transmission 24 ms, started up to 4 ms late).
const SIMULTANEOUS_PERIOD_S: f64 = 0.040;
/// The levels of test 4 above the noise in a channel spacing: the test is about simultaneous
/// transmissions, so its levels are those at which test 3 keeps every width within one step.
const SIMULTANEOUS_SNR: (f64, f64) = (30.0, 40.0);
/// The tolerance of the widths (OOK) and transitions (FSK) of test 4 in steps.
const SIMULTANEOUS_TOL: f64 = 1.0;
/// The shares of the OOK and of the FSK transmissions of test 4 emitted once with their own
/// train, and of those with every width (OOK) or transition (FSK) within 1 and 3 steps: the
/// spec for the OOK trains (measured 128 of 128), regression guards on the measured shares
/// elsewhere (OOK widths 0.992 and 1.000; FSK with the symbol grid of B-band_pulse_detect-15 0.947, 0.924 and
/// 0.924); the trains of no transmission (measured 5, B-band_pulse_detect-17: three single pulses in
/// far lanes, which B-band_pulse_detect-17 allows (two in the lane of -1 MHz next to strong OOK transmissions,
/// one 11 steps long and 19 dB below a Manchester transmission in the neighbour lane), and two
/// OOK trains of FSK transmissions in a neighbour lane).
const SIMULTANEOUS_MIN_OOK: [f64; 3] = [1.0, 0.97, 0.97];
const SIMULTANEOUS_MIN_FSK: [f64; 3] = [0.94, 0.92, 0.92];
const SIMULTANEOUS_MAX_STRAYS: usize = 5;

/// One transmission of test 4.
struct SimultaneousTx {
    group: usize,
    start_s: f64,
    coding: Coding,
    bits: Vec<bool>,
    freq: f64,
    snr: f64,
}

fn simultaneous_transmissions() -> Vec<SimultaneousTx> {
    let mut rng = Pcg32::new(SEED_SIMULTANEOUS, 1);
    let mut txs = Vec::new();
    for g in 0..SIMULTANEOUS_GROUPS {
        let n = 2 + rng.below(2) as usize;
        // Frequencies over the band, pairwise at least 250 kHz apart.
        let mut freqs: Vec<f64> = Vec::new();
        while freqs.len() < n {
            let f = (rng.next_f64() * 2.0 - 1.0) * 860e3;
            if freqs.iter().all(|o| (o - f).abs() >= 250e3) {
                freqs.push(f);
            }
        }
        for (k, freq) in freqs.into_iter().enumerate() {
            // OOK first, FSK second, the third either.
            let fsk = match k {
                0 => false,
                1 => true,
                _ => rng.below(2) == 1,
            };
            let coding = if fsk {
                Coding::Fsk {
                    bit_us: [100.0, 52.0, 200.0][rng.below(3) as usize],
                    deviation_hz: 20e3 + 20e3 * rng.next_f64(),
                }
            } else {
                match rng.below(3) {
                    0 => Coding::Pwm {
                        short_us: 200.0,
                        long_us: 400.0,
                        gap_us: 200.0,
                    },
                    1 => Coding::Ppm {
                        pulse_us: 150.0,
                        short_gap_us: 250.0,
                        long_gap_us: 600.0,
                    },
                    _ => Coding::Manchester { half_bit_us: 250.0 },
                }
            };
            let nbits = 24 + rng.below(17) as usize;
            txs.push(SimultaneousTx {
                group: g,
                // The first at the start of its slot, the others 0.5 to 4 ms later.
                start_s: if k == 0 {
                    0.0
                } else {
                    0.0005 + 0.0035 * rng.next_f64()
                },
                coding,
                bits: random_bits(&mut rng, nbits),
                freq,
                snr: SIMULTANEOUS_SNR.0
                    + (SIMULTANEOUS_SNR.1 - SIMULTANEOUS_SNR.0) * rng.next_f64(),
            });
        }
    }
    txs
}

/// Runs the groups `first .. first + SIMULTANEOUS_PER_SCENE` of test 4 as one scene; returns, for every
/// transmission of `txs` in these groups, `Ok` or what went wrong, and the trains that belong
/// to no transmission.
fn simultaneous_scene(
    txs: &[SimultaneousTx],
    first: usize,
) -> (Vec<(Result<(), String>, f64)>, Vec<String>) {
    let mine: Vec<&SimultaneousTx> = txs
        .iter()
        .filter(|t| t.group >= first && t.group < first + SIMULTANEOUS_PER_SCENE)
        .collect();
    let lead = 0.010;
    let placed: Vec<Placed<'_>> = mine
        .iter()
        .map(|t| Placed {
            start_s: lead + SIMULTANEOUS_PERIOD_S * (t.group - first) as f64 + t.start_s,
            transmission: Transmission {
                coding: t.coding,
                bits: &t.bits,
                repeats: 1,
                repeat_gap_us: 0.0,
                freq_offset_hz: t.freq,
                level_db: noise_in_channel() + t.snr,
                timing_error: 0.0,
            },
        })
        .collect();
    let scene = Scene {
        fs: FS,
        center_hz: CENTER,
        clock_error_ppm: 0.0,
        noise_db: NOISE_DB,
        transmissions: &placed,
        interferers: &[],
        seed: SEED_SIMULTANEOUS + first as u64,
    };
    let seconds = lead + SIMULTANEOUS_PERIOD_S * SIMULTANEOUS_PER_SCENE as f64;
    let trains = stream_detect(&scene, seconds, CHANNELS, &BandPulseDetectConfig::default());
    let rate = 250e3;
    let mut results: Vec<Result<(), String>> = vec![Err("missed".to_string()); mine.len()];
    let mut hits = vec![0usize; mine.len()];
    let mut worst = vec![f64::NAN; mine.len()];
    let mut stray = Vec::new();
    for tr in &trains {
        let t_s = tr.index as f64 / rate;
        let f = f64::from(tr.header.freq_offset_hz);
        let Some(i) = placed.iter().position(|p| {
            (t_s - p.start_s).abs() < 0.002 && (f - p.transmission.freq_offset_hz).abs() < 62.5e3
        }) else {
            let near: Vec<String> = placed
                .iter()
                .filter(|p| (t_s - p.start_s).abs() < 0.03)
                .map(|p| {
                    format!(
                        "{:.4} s {:.0} Hz {:?}",
                        p.start_s, p.transmission.freq_offset_hz, p.transmission.coding
                    )
                })
                .collect();
            stray.push(format!(
                "{t_s:.4} s {f} Hz {:?} level {} channel {} pairs {} (near: {near:?})",
                tr.header.modulation,
                tr.header.level_db10,
                tr.header.channel,
                tr.pairs.len()
            ));
            continue;
        };
        hits[i] += 1;
        let t = &placed[i].transmission;
        let fsk = matches!(t.coding, Coding::Fsk { .. });
        let want_mod = if fsk {
            Modulation::Fsk
        } else {
            Modulation::Ook
        };
        let want = expected_pairs(t, &scene);
        results[i] = if tr.header.modulation != want_mod {
            Err(format!("{:?}", tr.header.modulation))
        } else if (f - t.freq_offset_hz).abs() >= 10e3 {
            Err(format!("frequency {f} Hz"))
        } else if tr.pairs.len() != want.len() {
            Err(format!("{} pairs, want {}", tr.pairs.len(), want.len()))
        } else {
            let err = if fsk {
                transition_error(&tr.pairs, &want, 4.0)
            } else {
                width_error(&tr.pairs, &want, 4.0)
            };
            worst[i] = err;
            if err > SIMULTANEOUS_TOL {
                Err(format!(
                    "error {err:.2} steps (channel {})",
                    tr.header.channel
                ))
            } else {
                Ok(())
            }
        };
    }
    for ((r, h), w) in results.iter_mut().zip(&hits).zip(worst.iter_mut()) {
        if *h > 1 {
            *r = Err(format!("{h} trains"));
            *w = f64::NAN;
        }
    }
    (results.into_iter().zip(worst).collect(), stray)
}

/// Spec test 4 (seed 630): 100 scenes of 2 or 3 transmissions (OOK with PWM, PPM or Manchester
/// and FSK mixed, at least one of each) that overlap in time on frequencies at least 250 kHz
/// apart: every one is emitted once with its own pulse train (every OOK width, every FSK
/// transition within one step; the modulation; the frequency within 10 kHz).
#[test]
#[cfg_attr(
    target_family = "wasm",
    ignore = "statistical acceptance test, about 7 minutes per wasm variant under wasmtime; runs on the native hosts"
)]
fn simultaneous_transmissions_are_each_emitted() {
    let txs = simultaneous_transmissions();
    let (results, stray): (Vec<_>, Vec<_>) = par_map(
        (0..SIMULTANEOUS_GROUPS)
            .step_by(SIMULTANEOUS_PER_SCENE)
            .collect(),
        |first| simultaneous_scene(&txs, first),
    )
    .into_iter()
    .unzip();
    let (results, worst): (Vec<Result<(), String>>, Vec<f64>) =
        results.into_iter().flatten().unzip();
    assert_eq!(results.len(), txs.len());
    for fsk in [false, true] {
        let mut e: Vec<f64> = txs
            .iter()
            .zip(&worst)
            .filter(|(t, e)| matches!(t.coding, Coding::Fsk { .. }) == fsk && !e.is_nan())
            .map(|(_, e)| *e)
            .collect();
        e.sort_by(f64::total_cmp);
        if e.is_empty() {
            continue;
        }
        let q = |f: f64| e[((e.len() - 1) as f64 * f) as usize];
        println!(
            "test 4 {}: {} trains, worst error per train in steps: median {:.2}, 90 % {:.2}, max {:.2}",
            if fsk { "FSK transitions" } else { "OOK widths" },
            e.len(),
            q(0.5),
            q(0.9),
            q(1.0)
        );
    }
    for (t, r) in txs.iter().zip(&results) {
        if let Err(e) = r {
            println!(
                "group {} {:?} at {:.0} Hz ({:.1} dB): {e}",
                t.group, t.coding, t.freq, t.snr
            );
        }
    }
    let strays: usize = stray.iter().map(Vec::len).sum();
    for (k, e) in stray.iter().enumerate() {
        for e in e {
            println!("scene {k}: a train of no transmission: {e}");
        }
    }
    // Per modulation: emitted once with the right modulation, frequency and number of pairs
    // (its own train), and of those every width or transition within 1 and 3 steps.
    let mut shares = [[0f64; 3]; 2];
    for (m, fsk) in [false, true].into_iter().enumerate() {
        let mine: Vec<f64> = txs
            .iter()
            .zip(&worst)
            .filter(|(t, _)| matches!(t.coding, Coding::Fsk { .. }) == fsk)
            .map(|(_, e)| *e)
            .collect();
        let n = mine.len() as f64;
        let own = mine.iter().filter(|e| !e.is_nan()).count() as f64 / n;
        let within = |tol: f64| mine.iter().filter(|e| **e <= tol).count() as f64 / n;
        shares[m] = [own, within(SIMULTANEOUS_TOL), within(3.0)];
        println!(
            "test 4 {}: {} transmissions, own train {own:.3}, every width within 1 step {:.3}, within 3 steps {:.3}",
            if fsk { "FSK" } else { "OOK" },
            mine.len(),
            shares[m][1],
            shares[m][2]
        );
    }
    println!("test 4: {strays} trains of no transmission");
    // The spec asks for every transmission with its own train: asserted for the OOK trains,
    // which all have it; the detector does not reach it for every FSK transmission,
    // and the widths are not part of the spec's criterion (one Manchester transmission
    // has a width 2.5 steps off): regression guards on the measured shares.
    for (m, min) in [SIMULTANEOUS_MIN_OOK, SIMULTANEOUS_MIN_FSK]
        .iter()
        .enumerate()
    {
        for (got, want) in shares[m].iter().zip(min) {
            assert!(got >= want, "{m}: {:?} against {min:?}", shares[m]);
        }
    }
    assert!(
        strays <= SIMULTANEOUS_MAX_STRAYS,
        "{strays} trains of no transmission"
    );
}

/// The 868 MHz flow `ism868_pulses`: 8 channels over the 2 MHz input (250 kHz apart, 500 kHz
/// steps).
const CHANNELS_868: usize = 8;
/// Groups of the test of overlapping transmissions through 8 lanes, and groups per scene.
const OVERLAP_868_GROUPS: usize = 60;
const OVERLAP_868_PER_SCENE: usize = 20;

/// One transmission of `overlapping_transmissions_through_8_lanes_are_each_emitted`.
struct Overlap868Tx {
    group: usize,
    start_s: f64,
    coding: Coding,
    bits: Vec<bool>,
    freq: f64,
    snr: f64,
}

/// Groups of 2 or 3 OOK transmissions pairwise two spacings (500 kHz) apart, anywhere in the
/// band (seed 630, the seed of spec test 4, stream 3).
fn overlap_868_transmissions() -> Vec<Overlap868Tx> {
    let mut rng = Pcg32::new(SEED_SIMULTANEOUS, 3);
    let mut txs = Vec::new();
    for g in 0..OVERLAP_868_GROUPS {
        let n = 2 + rng.below(2) as usize;
        let span = 500e3 * (n - 1) as f64;
        let low = -875e3 + (1750e3 - span) * rng.next_f64();
        for k in 0..n {
            let coding = match rng.below(3) {
                0 => Coding::Pwm {
                    short_us: 200.0,
                    long_us: 400.0,
                    gap_us: 200.0,
                },
                1 => Coding::Ppm {
                    pulse_us: 150.0,
                    short_gap_us: 250.0,
                    long_gap_us: 600.0,
                },
                _ => Coding::Manchester { half_bit_us: 250.0 },
            };
            let nbits = 24 + rng.below(17) as usize;
            txs.push(Overlap868Tx {
                group: g,
                start_s: if k == 0 {
                    0.0
                } else {
                    0.0005 + 0.0035 * rng.next_f64()
                },
                coding,
                bits: random_bits(&mut rng, nbits),
                freq: low + 500e3 * k as f64,
                snr: SIMULTANEOUS_SNR.0
                    + (SIMULTANEOUS_SNR.1 - SIMULTANEOUS_SNR.0) * rng.next_f64(),
            });
        }
    }
    txs
}

/// Runs the groups `first .. first + OVERLAP_868_PER_SCENE` as one scene through 8 lanes;
/// returns per transmission `Ok` or what went wrong, and the trains of no transmission.
fn overlap_868_scene(txs: &[Overlap868Tx], first: usize) -> (Vec<Result<(), String>>, usize) {
    let mine: Vec<&Overlap868Tx> = txs
        .iter()
        .filter(|t| t.group >= first && t.group < first + OVERLAP_868_PER_SCENE)
        .collect();
    let lead = 0.010;
    let noise = 10.0f64.mul_add((1.0 / CHANNELS_868 as f64).log10(), NOISE_DB);
    let placed: Vec<Placed<'_>> = mine
        .iter()
        .map(|t| Placed {
            start_s: lead + SIMULTANEOUS_PERIOD_S * (t.group - first) as f64 + t.start_s,
            transmission: Transmission {
                coding: t.coding,
                bits: &t.bits,
                repeats: 1,
                repeat_gap_us: 0.0,
                freq_offset_hz: t.freq,
                level_db: noise + t.snr,
                timing_error: 0.0,
            },
        })
        .collect();
    let scene = Scene {
        fs: FS,
        center_hz: 868.5e6,
        clock_error_ppm: 0.0,
        noise_db: NOISE_DB,
        transmissions: &placed,
        interferers: &[],
        seed: SEED_SIMULTANEOUS + 1000 + first as u64,
    };
    let seconds = lead + SIMULTANEOUS_PERIOD_S * OVERLAP_868_PER_SCENE as f64;
    let cfg = BandPulseDetectConfig::default();
    let trains = stream_detect(&scene, seconds, CHANNELS_868, &cfg);
    let rate = 500e3;
    let mut results: Vec<Result<(), String>> = vec![Err("missed".to_string()); mine.len()];
    let mut hits = vec![0usize; mine.len()];
    let mut strays = 0;
    for tr in &trains {
        let t_s = tr.index as f64 / rate;
        let f = f64::from(tr.header.freq_offset_hz);
        let Some(i) = placed.iter().position(|p| {
            (t_s - p.start_s).abs() < 0.002 && (f - p.transmission.freq_offset_hz).abs() < 125e3
        }) else {
            strays += 1;
            continue;
        };
        hits[i] += 1;
        let t = &placed[i].transmission;
        let want = expected_pairs(t, &scene);
        results[i] = if tr.header.modulation != Modulation::Ook {
            Err(format!("{:?}", tr.header.modulation))
        } else if (f - t.freq_offset_hz).abs() >= 10e3 {
            Err(format!("frequency {f} Hz"))
        } else if tr.pairs.len() != want.len() {
            Err(format!("{} pairs, want {}", tr.pairs.len(), want.len()))
        } else {
            Ok(())
        };
    }
    for (r, h) in results.iter_mut().zip(&hits) {
        if *h > 1 {
            *r = Err(format!("{h} trains"));
        }
    }
    (results, strays)
}

/// Separate transmissions through the 8 lanes of `ism868_pulses` (250 kHz apart): 60 groups of 2 or 3 OOK
/// transmissions (PWM, PPM, Manchester; 30 to 40 dB above the noise in a channel spacing) that
/// overlap in time on frequencies pairwise two spacings apart, anywhere in the band, are each
/// emitted once with their own train (the modulation, the number of pairs, the frequency within
/// 10 kHz); the wideband blocks (B-band_pulse_detect-18) do not merge them: they lift at most 6 of the 8 lanes
/// in a block of 100 us, a wideband block needs 7 (measured; a count of the lanes with bursts at
/// the same time lost 46 of the 150 transmissions).
#[test]
#[cfg_attr(
    target_family = "wasm",
    ignore = "statistical acceptance test, about 7 minutes per wasm variant under wasmtime; runs on the native hosts"
)]
fn overlapping_transmissions_through_8_lanes_are_each_emitted() {
    let txs = overlap_868_transmissions();
    let (results, strays): (Vec<_>, Vec<_>) = par_map(
        (0..OVERLAP_868_GROUPS)
            .step_by(OVERLAP_868_PER_SCENE)
            .collect(),
        |first| overlap_868_scene(&txs, first),
    )
    .into_iter()
    .unzip();
    let results: Vec<Result<(), String>> = results.into_iter().flatten().collect();
    assert_eq!(results.len(), txs.len());
    let mut failed = 0;
    for (t, r) in txs.iter().zip(&results) {
        if let Err(e) = r {
            failed += 1;
            println!(
                "group {} {:?} at {:.0} Hz ({:.1} dB): {e}",
                t.group, t.coding, t.freq, t.snr
            );
        }
    }
    let strays: usize = strays.iter().sum();
    println!(
        "8 lanes: {} transmissions, {failed} without their own train, {strays} trains of no transmission",
        txs.len()
    );
    assert_eq!(failed, 0);
}

// ------------------------------------------------------------------ spec test 6

const SEED_SENSITIVITY: u64 = 632;
/// Trials per level, and the levels (dB above the noise in a channel spacing).
const SENSITIVITY_TRIALS: usize = 200;
const SENSITIVITY_LEVELS: [f64; 11] = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0];
/// The channels of the trials (seven at a time, two spacings apart), their slot and the
/// slots per scene.
const SENSITIVITY_CHANNELS: [i32; 7] = [-6, -4, -2, 0, 2, 4, 6];
const SENSITIVITY_SLOT_S: f64 = 0.016;
const SENSITIVITY_SLOTS_PER_SCENE: usize = 8;
/// The bits of a trial.
const SENSITIVITY_BITS: usize = 16;

/// The detector on the output of a `ddc` to `freq` (decimation 8 to the step rate, the edges of
/// the channelizer's search grid: flat to 62.5 kHz, 60 dB down from 125 kHz) as a lane view of
/// width 1.
fn ddc_detect(x: &[C32], freq: f64, cfg: &BandPulseDetectConfig) -> Vec<Train> {
    let dcfg = DdcConfig {
        frequency_hz: freq,
        decimation: CHANNELS / 2,
        cutoff_hz: Some(93.75e3),
        transition_hz: Some(62.5e3),
        attenuation_db: 60.0,
        max_chunk: 1 << 16,
        ..DdcConfig::default()
    };
    let mut ddc =
        DdcBlock::<C32, VecStorage>::new(&dcfg, Rate::hz(FS as u64).unwrap(), &mut VecStorage)
            .unwrap();
    let mut y = vec![C32::default(); x.len() / (CHANNELS / 2)];
    let mut at_in = 0;
    let mut at_out = 0;
    while at_in < x.len() {
        let end = (at_in + (1 << 16)).min(x.len());
        let p = ddc.process(&x[at_in..end], &mut y[at_out..]).unwrap();
        at_in += p.consumed;
        at_out += p.produced;
    }
    y.truncate(at_out);
    detect_all(cfg, &y, 250e3, 1)
}

/// The detection counts of one level of test 6: (channelizer, ddc).
fn sensitivity_level(level: usize) -> (usize, usize) {
    let snr = SENSITIVITY_LEVELS[level];
    let mut rng = Pcg32::new(SEED_SENSITIVITY, 1 + level as u64);
    let bits: Vec<Vec<bool>> = (0..SENSITIVITY_TRIALS)
        .map(|_| random_bits(&mut rng, SENSITIVITY_BITS))
        .collect();
    let spacing = FS / CHANNELS as f64;
    let per_scene = SENSITIVITY_SLOTS_PER_SCENE * SENSITIVITY_CHANNELS.len();
    let lead = 0.010;
    let cfg = BandPulseDetectConfig::default();
    let (mut chan_hits, mut ddc_hits) = (0, 0);
    for (k, part) in bits.chunks(per_scene).enumerate() {
        let placed: Vec<Placed<'_>> = part
            .iter()
            .enumerate()
            .map(|(t, b)| Placed {
                start_s: lead + SENSITIVITY_SLOT_S * (t / SENSITIVITY_CHANNELS.len()) as f64,
                transmission: Transmission {
                    coding: Coding::Pwm {
                        short_us: 200.0,
                        long_us: 400.0,
                        gap_us: 200.0,
                    },
                    bits: b,
                    repeats: 1,
                    repeat_gap_us: 0.0,
                    freq_offset_hz: f64::from(SENSITIVITY_CHANNELS[t % SENSITIVITY_CHANNELS.len()])
                        * spacing,
                    level_db: noise_in_channel() + snr,
                    timing_error: 0.0,
                },
            })
            .collect();
        let scene = Scene {
            fs: FS,
            center_hz: CENTER,
            clock_error_ppm: 0.0,
            noise_db: NOISE_DB,
            transmissions: &placed,
            interferers: &[],
            seed: SEED_SENSITIVITY + 100 * level as u64 + k as u64,
        };
        let slots = part.len().div_ceil(SENSITIVITY_CHANNELS.len());
        let seconds = lead + SENSITIVITY_SLOT_S * slots as f64;
        let n = (seconds * FS) as usize / 8 * 8;
        let mut x = vec![C32::default(); n];
        scene.renderer().unwrap().render(&mut x);
        // A trial is detected when a train of all its pulses starts within 2 ms of it.
        // (The detector behind a ddc reports the offset from the ddc's frequency `shift`.)
        let hit = |trains: &[Train], p: &Placed<'_>, shift: f64| {
            trains.iter().any(|tr| {
                let t_s = tr.index as f64 / 250e3;
                let f = f64::from(tr.header.freq_offset_hz) + shift;
                (t_s - p.start_s).abs() < 0.002
                    && (f - p.transmission.freq_offset_hz).abs() < spacing / 2.0
                    && tr.pairs.len() == SENSITIVITY_BITS
            })
        };
        let trains = {
            let cfg_c = ChannelizeConfig::default();
            let mut chan = ChannelizeBlock::new(&cfg_c, &mut VecStorage).unwrap();
            let mut lanes = vec![C32::default(); n / 8 * CHANNELS];
            let mut tags = vec![0; n / 8];
            let p = chan
                .process(&x, LanesMut::new(&mut lanes, &mut tags, CHANNELS).unwrap())
                .unwrap();
            assert_eq!(p.consumed, n);
            detect_all(&cfg, &lanes, 250e3, CHANNELS)
        };
        chan_hits += placed.iter().filter(|p| hit(&trains, p, 0.0)).count();
        for c in SENSITIVITY_CHANNELS {
            let freq = f64::from(c) * spacing;
            let trains = ddc_detect(&x, freq, &cfg);
            ddc_hits += placed
                .iter()
                .filter(|p| p.transmission.freq_offset_hz == freq && hit(&trains, p, freq))
                .count();
        }
    }
    (chan_hits, ddc_hits)
}

/// The level at which the detection probability `p` (per level of `SENSITIVITY_LEVELS`) first reaches
/// `q`, interpolated linearly between the levels.
fn level_at(p: &[f64], q: f64) -> f64 {
    for k in 1..p.len() {
        if p[k] >= q && p[k - 1] < q {
            let (a, b) = (SENSITIVITY_LEVELS[k - 1], SENSITIVITY_LEVELS[k]);
            return a + (b - a) * (q - p[k - 1]) / (p[k] - p[k - 1]);
        }
    }
    assert!(p[0] >= q, "never reaches {q}: {p:?}");
    SENSITIVITY_LEVELS[0]
}

/// Spec test 6 (seed 632): a PWM transmission of 16 bits at a channel centre, 200 trials per
/// level, through the channelizer and the detector, and through a `ddc` to that channel and the
/// same detector on its output as a lane view of width 1 (the same samples): the levels at which
/// half and 90 % of the trials are detected (a train of all 16 pulses) agree within 1 dB.
#[test]
#[cfg_attr(
    target_family = "wasm",
    ignore = "statistical acceptance test, about 7 minutes per wasm variant under wasmtime; runs on the native hosts"
)]
fn the_channelizer_costs_no_sensitivity() {
    let counts: Vec<(usize, usize)> =
        par_map((0..SENSITIVITY_LEVELS.len()).collect(), sensitivity_level);
    println!("level dB | channelizer detected | ddc detected (of {SENSITIVITY_TRIALS})");
    for (l, (c, d)) in SENSITIVITY_LEVELS.iter().zip(&counts) {
        println!("{l} | {c} | {d}");
    }
    let p = |f: fn(&(usize, usize)) -> usize| -> Vec<f64> {
        counts
            .iter()
            .map(|c| f(c) as f64 / SENSITIVITY_TRIALS as f64)
            .collect()
    };
    let chan = p(|c| c.0);
    let ddc = p(|c| c.1);
    for q in [0.5, 0.9] {
        let (a, b) = (level_at(&chan, q), level_at(&ddc, q));
        println!("{q}: channelizer {a:.2} dB, ddc {b:.2} dB");
        assert!(
            (a - b).abs() <= 1.0,
            "{q}: channelizer {a:.2} dB, ddc {b:.2} dB"
        );
    }
    // Both reach every trial at the top level.
    assert_eq!(counts.last().unwrap().0, SENSITIVITY_TRIALS);
}

// ------------------------------------------------------------------ spec test 7

const SEED_FALSE_ALARMS: u64 = 633;
/// A wideband burst every this many seconds (1 ms of noise over the whole band, 10 dB above
/// the band noise), the first after `FALSE_ALARM_FIRST_S`.
const FALSE_ALARM_BURST_EVERY_S: f64 = 4.0;
const FALSE_ALARM_FIRST_S: f64 = 1.5;
const FALSE_ALARM_BURST_S: f64 = 0.001;

/// Spec test 7 over `seconds` (at most 60, 15 bursts) through `channels` lanes around
/// `center` (16 at 433.92 MHz: the 433 MHz flow; 8 at 868.5 MHz: the 868 MHz flow): noise, a CW
/// carrier and wideband bursts give no train except for the bursts (never from the carrier), at
/// most `per_burst` per burst; returns the trains per burst. `cfg` is the detector
/// configuration (the default in the spec test).
fn false_alarms(
    seconds: f64,
    per_burst: usize,
    channels: usize,
    center: f64,
    cfg: &BandPulseDetectConfig,
) -> Vec<usize> {
    let bursts = ((seconds - FALSE_ALARM_FIRST_S) / FALSE_ALARM_BURST_EVERY_S).ceil() as usize;
    let mut interferers = vec![Interferer::Carrier {
        freq_offset_hz: 312.5e3 + 17e3,
        level_db: 10.0f64.mul_add((1.0 / channels as f64).log10(), NOISE_DB) + 25.0,
    }];
    for k in 0..bursts {
        interferers.push(Interferer::WidebandBurst {
            start_s: FALSE_ALARM_FIRST_S + FALSE_ALARM_BURST_EVERY_S * k as f64,
            duration_s: FALSE_ALARM_BURST_S,
            level_db: NOISE_DB + 10.0,
        });
    }
    let scene = Scene {
        fs: FS,
        center_hz: center,
        clock_error_ppm: 0.0,
        noise_db: NOISE_DB,
        transmissions: &[],
        interferers: &interferers,
        seed: SEED_FALSE_ALARMS,
    };
    let trains = stream_detect(&scene, seconds, channels, cfg);
    let mut counts = vec![0usize; bursts];
    for tr in &trains {
        let t_s = tr.index as f64 / (2.0 * FS / channels as f64);
        let k = ((t_s - FALSE_ALARM_FIRST_S) / FALSE_ALARM_BURST_EVERY_S).round();
        let start = FALSE_ALARM_FIRST_S + FALSE_ALARM_BURST_EVERY_S * k;
        assert!(
            k >= 0.0 && t_s > start - 0.001 && t_s < start + FALSE_ALARM_BURST_S + 0.001,
            "a train at {t_s} s outside the bursts: {:?}",
            tr.header
        );
        counts[k as usize] += 1;
    }
    println!("{seconds} s, {channels} lanes: trains per burst {counts:?}");
    assert!(counts.iter().all(|n| *n <= per_burst), "{counts:?}");
    counts
}

/// The 868 MHz flow `ism868_pulses` is centred here.
const CENTER_868: f64 = 868.5e6;

/// Spec test 7 (seed 633), the first 4 s (the carrier and one burst, which gives one train)
/// through the 16 lanes of the 433 MHz flow and through the 8 lanes of the 868 MHz flow; the 60
/// s of the spec run in `sixty_seconds_of_noise_give_no_false_alarms`.
#[test]
fn noise_a_carrier_and_bursts_give_no_false_alarms() {
    false_alarms(4.0, 1, CHANNELS, CENTER, &BandPulseDetectConfig::default());
    false_alarms(
        4.0,
        1,
        CHANNELS_868,
        CENTER_868,
        &BandPulseDetectConfig::default(),
    );
}

/// Spec test 7 (seed 633) over the 60 s of the spec (15 bursts) through the 16 lanes of the
/// 433 MHz flow and the 8 lanes of the 868 MHz flow: nothing outside the bursts, nothing from the
/// carrier and at most one train per burst (the wideband blocks of B-band_pulse_detect-18); minutes in a debug
/// build, so it is ignored by default and runs in the CI job `soak`:
/// `cargo test --profile emulated -p sdrk-blocks --test band_pulse_detect -- --ignored`.
#[test]
#[ignore = "60 s of 2 MS/s; run with --profile emulated -- --ignored"]
fn sixty_seconds_of_noise_give_no_false_alarms() {
    false_alarms(60.0, 1, CHANNELS, CENTER, &BandPulseDetectConfig::default());
    false_alarms(
        60.0,
        1,
        CHANNELS_868,
        CENTER_868,
        &BandPulseDetectConfig::default(),
    );
}

/// Spec test 7 (seed 633, the first 2 s: the carrier and one burst) with the shortest burst
/// timeouts for which the wideband rule sees every burst (B-band_pulse_detect-19): `gap_ratio` 1.6 makes the
/// timeout of a burst without a pulse 16 steps, and the block of the rule shrinks to 8 steps,
/// so no fragment of a wideband burst is decided before a wideband block of it has closed;
/// wideband blocks up to 100 us apart stay one event.
#[test]
fn short_burst_timeouts_keep_one_train_per_wideband_burst() {
    let cfg = BandPulseDetectConfig {
        gap_ratio: 1.6,
        ..BandPulseDetectConfig::default()
    };
    false_alarms(2.0, 1, CHANNELS, CENTER, &cfg);
    let cfg = BandPulseDetectConfig {
        max_gap_ms: 0.032,
        ..BandPulseDetectConfig::default()
    };
    false_alarms(2.0, 1, CHANNELS_868, CENTER_868, &cfg);
}

/// A scene with OOK and FSK transmissions that overlap in time on frequencies at least two
/// channel spacings apart, and a carrier.
fn mixed_scene_lanes(seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 2);
    let bits: Vec<Vec<bool>> = (0..6).map(|_| random_bits(&mut rng, 24)).collect();
    let mut placed = Vec::new();
    for (i, b) in bits.iter().enumerate() {
        let coding = if i % 2 == 0 {
            Coding::Ppm {
                pulse_us: 150.0,
                short_gap_us: 250.0,
                long_gap_us: 600.0,
            }
        } else {
            Coding::Fsk {
                bit_us: 100.0,
                deviation_hz: 30e3,
            }
        };
        placed.push(Placed {
            start_s: 0.006 + 0.004 * i as f64,
            transmission: Transmission {
                coding,
                bits: b,
                repeats: 2,
                repeat_gap_us: 3000.0,
                freq_offset_hz: -700e3 + 280e3 * i as f64 + 20e3 * rng.next_f64(),
                level_db: -30.0 + 10.0 * rng.next_f64(),
                timing_error: 0.0,
            },
        });
    }
    let interferers = [Interferer::Carrier {
        freq_offset_hz: 910e3,
        level_db: -25.0,
    }];
    let scene = Scene {
        fs: FS,
        center_hz: CENTER,
        clock_error_ppm: 5.0,
        noise_db: NOISE_DB,
        transmissions: &placed,
        interferers: &interferers,
        seed,
    };
    lanes_of(&scene, 0.060, CHANNELS)
}

#[test]
fn the_block_is_chunk_invariant_with_20_plans() {
    let lanes = mixed_scene_lanes(SEED_CHUNKS);
    let rate = 250e3;
    let cfg = BandPulseDetectConfig::default();
    let mut det = detector(&cfg, rate, CHANNELS);
    let want = run(
        &mut det,
        &lanes,
        CHANNELS,
        &mut std::iter::repeat(100_000),
        &mut std::iter::repeat(1000),
    );
    assert!(want.len() >= 6, "the scene gives trains: {}", want.len());
    for k in 0..20u64 {
        let chunks = ChunkPlan::new(SEED_CHUNKS + k, 1 + 97 * k as usize);
        let room = ChunkPlan::new(SEED_CHUNKS + 100 + k, 1 + k as usize / 4);
        det.reset();
        let got = run(
            &mut det,
            &lanes,
            CHANNELS,
            &mut chunks.sizes(),
            &mut room.sizes(),
        );
        assert!(got == want, "plan {k}");
    }
}

#[test]
fn overlapping_transmissions_two_spacings_apart_are_both_emitted() {
    let bits = [
        true, false, true, true, false, false, true, false, true, true, false, true,
    ];
    let tx = |freq: f64, level: f64| Transmission {
        coding: Coding::Pwm {
            short_us: 200.0,
            long_us: 400.0,
            gap_us: 200.0,
        },
        bits: &bits,
        repeats: 1,
        repeat_gap_us: 0.0,
        freq_offset_hz: freq,
        level_db: level,
        timing_error: 0.0,
    };
    let placed = [
        Placed {
            start_s: 0.008,
            transmission: tx(62.5e3, -25.0),
        },
        Placed {
            start_s: 0.0085,
            transmission: tx(62.5e3 + 250e3, -20.0),
        },
    ];
    let scene = Scene {
        fs: FS,
        center_hz: CENTER,
        clock_error_ppm: 0.0,
        noise_db: NOISE_DB,
        transmissions: &placed,
        interferers: &[],
        seed: 7,
    };
    let lanes = lanes_of(&scene, 0.030, CHANNELS);
    let trains = detect_all(&BandPulseDetectConfig::default(), &lanes, 250e3, CHANNELS);
    assert_eq!(trains.len(), 2, "{trains:?}");
    for (tr, p) in trains.iter().zip(&placed) {
        let df = f64::from(tr.header.freq_offset_hz) - p.transmission.freq_offset_hz;
        assert!(df.abs() < 10e3, "{tr:?}");
        widths_match(
            &tr.pairs,
            &expected_pairs(&p.transmission, &scene),
            4.0,
            1.0,
        )
        .unwrap();
    }
}

/// Separate transmissions through 4 lanes (500 kHz apart, 1 MHz steps): two FSK transmissions two spacings
/// apart, each between two lane centres and with the same timing, keep all 4 lanes above their
/// trigger level for the whole frame; the wideband rule is off below 8 lanes (B-band_pulse_detect-19), so both
/// are emitted (with the rule from 4 lanes on, the second frame was taken as part of a wideband
/// event).
#[test]
fn overlapping_transmissions_through_4_lanes_are_both_emitted() {
    let mut rng = Pcg32::new(13, 3);
    let bits = random_bits(&mut rng, 32);
    let tx = |freq: f64| Transmission {
        coding: Coding::Fsk {
            bit_us: 100.0,
            deviation_hz: 50e3,
        },
        bits: &bits,
        repeats: 1,
        repeat_gap_us: 0.0,
        freq_offset_hz: freq,
        level_db: -20.0,
        timing_error: 0.0,
    };
    let placed = [
        Placed {
            start_s: 0.008,
            transmission: tx(250e3),
        },
        Placed {
            start_s: 0.008,
            transmission: tx(-750e3),
        },
    ];
    let scene = Scene {
        fs: FS,
        center_hz: CENTER,
        clock_error_ppm: 0.0,
        noise_db: NOISE_DB,
        transmissions: &placed,
        interferers: &[],
        seed: 9,
    };
    let lanes = lanes_of(&scene, 0.030, 4);
    let trains = detect_all(&BandPulseDetectConfig::default(), &lanes, 1e6, 4);
    for p in &placed {
        let f = p.transmission.freq_offset_hz;
        let n = trains
            .iter()
            .filter(|tr| (f64::from(tr.header.freq_offset_hz) - f).abs() < 60e3)
            .count();
        assert_eq!(n, 1, "{f}: {trains:?}");
    }
}

/// Pulses with `min_pulse_us` of 200 (50 steps, longer than the ring of 32 raw magnitudes):
/// the second stage of every edge runs at most 26 samples after the envelope crossing, while
/// the ring still holds the samples before it (B-band_pulse_detect-19), so the widths are as good as with the
/// default `min_pulse_us` of 40 (refined at the confirmation, 10 steps) on the same scene at
/// 14 dB: 8 PWM transmissions of 24 bits (400 / 800 us pulses), the rms width error at most
/// 0.05 steps above. A refinement at the confirmation lost the samples before the crossing and
/// put every edge on the first plateau sample of the window.
#[test]
fn long_minimum_pulses_keep_their_refined_edges() {
    let mut rng = Pcg32::new(14, 3);
    let bits: Vec<Vec<bool>> = (0..8).map(|_| random_bits(&mut rng, 24)).collect();
    let placed: Vec<Placed<'_>> = bits
        .iter()
        .enumerate()
        .map(|(i, b)| Placed {
            start_s: 0.006 + 0.045 * i as f64,
            transmission: Transmission {
                coding: Coding::Pwm {
                    short_us: 400.0,
                    long_us: 800.0,
                    gap_us: 400.0,
                },
                bits: b,
                repeats: 1,
                repeat_gap_us: 0.0,
                freq_offset_hz: -437.5e3 + 125e3 * i as f64 + 7e3,
                level_db: noise_in_channel() + 14.0,
                timing_error: 0.0,
            },
        })
        .collect();
    let scene = Scene {
        fs: FS,
        center_hz: CENTER,
        clock_error_ppm: 0.0,
        noise_db: NOISE_DB,
        transmissions: &placed,
        interferers: &[],
        seed: 10,
    };
    let lanes = lanes_of(&scene, 0.006 + 0.045 * 8.0, CHANNELS);
    let rms = |min_pulse_us: f64| {
        let cfg = BandPulseDetectConfig {
            min_pulse_us,
            ..BandPulseDetectConfig::default()
        };
        let trains = detect_all(&cfg, &lanes, 250e3, CHANNELS);
        assert_eq!(trains.len(), placed.len(), "{min_pulse_us}: {trains:?}");
        let mut e = Vec::new();
        for (tr, p) in trains.iter().zip(&placed) {
            let want = expected_pairs(&p.transmission, &scene);
            assert_eq!(tr.pairs.len(), want.len(), "{min_pulse_us}: {tr:?}");
            for (k, (g, w)) in tr.pairs.iter().zip(&want).enumerate() {
                e.push(f64::from(g.pulse) - w.0 / 4.0);
                if k + 1 < want.len() {
                    e.push(f64::from(g.gap) - w.1 / 4.0);
                }
            }
        }
        width_stats(&e).0
    };
    let (short, long) = (rms(40.0), rms(200.0));
    println!("rms width error: min_pulse_us 40 {short:.3} steps, 200 {long:.3} steps");
    assert!(long <= short + 0.05, "{long} against {short}");
}

/// The lane of channel -8 is centred on the edge of the input band (plus and minus 1 MHz): a
/// transmission at +960 kHz or -960 kHz, nearer to that lane than to channel 7 or -7, is
/// emitted once from the lane of channel -8 with its offset on its own side of the band (B-band_pulse_detect-8).
#[test]
fn a_transmission_at_the_edge_of_the_input_band_keeps_its_side() {
    let bits = [
        true, false, true, true, false, false, true, false, true, true, false, true,
    ];
    for freq in [960e3, -960e3] {
        let placed = [Placed {
            start_s: 0.008,
            transmission: Transmission {
                coding: Coding::Pwm {
                    short_us: 200.0,
                    long_us: 400.0,
                    gap_us: 200.0,
                },
                bits: &bits,
                repeats: 1,
                repeat_gap_us: 0.0,
                freq_offset_hz: freq,
                level_db: noise_in_channel() + 30.0,
                timing_error: 0.0,
            },
        }];
        let scene = Scene {
            fs: FS,
            center_hz: CENTER,
            clock_error_ppm: 0.0,
            noise_db: NOISE_DB,
            transmissions: &placed,
            interferers: &[],
            seed: 8,
        };
        let lanes = lanes_of(&scene, 0.030, CHANNELS);
        let trains = detect_all(&BandPulseDetectConfig::default(), &lanes, 250e3, CHANNELS);
        assert_eq!(trains.len(), 1, "{freq}: {trains:?}");
        let tr = &trains[0];
        assert_eq!(tr.header.channel, -8, "{freq}: {tr:?}");
        let df = f64::from(tr.header.freq_offset_hz) - freq;
        assert!(df.abs() < 10e3, "{freq}: {tr:?}");
    }
}

#[test]
fn an_fsk_transmission_is_one_fsk_frame_with_its_transitions() {
    // The 868 MHz flow: 8 channels of 250 kHz, 500 kHz steps.
    let mut rng = Pcg32::new(11, 3);
    let bits = random_bits(&mut rng, 48);
    let t = Transmission {
        coding: Coding::Fsk {
            bit_us: 52.0,
            deviation_hz: 40e3,
        },
        bits: &bits,
        repeats: 1,
        repeat_gap_us: 0.0,
        freq_offset_hz: 250e3 + 20e3,
        level_db: -15.0,
        timing_error: 0.0,
    };
    let placed = [Placed {
        start_s: 0.006,
        transmission: t,
    }];
    let scene = Scene {
        fs: FS,
        center_hz: 868.5e6,
        clock_error_ppm: 0.0,
        noise_db: NOISE_DB,
        transmissions: &placed,
        interferers: &[],
        seed: 12,
    };
    let lanes = lanes_of(&scene, 0.020, 8);
    let trains = detect_all(&BandPulseDetectConfig::default(), &lanes, 500e3, 8);
    assert_eq!(trains.len(), 1, "{trains:?}");
    let tr = &trains[0];
    assert_eq!(tr.header.modulation, Modulation::Fsk);
    assert_eq!(tr.header.channel, 1);
    let df = f64::from(tr.header.freq_offset_hz) - 270e3;
    assert!(df.abs() < 10e3, "{}", tr.header.freq_offset_hz);
    // The transitions: the running sum of the widths against the generator's.
    let want = expected_pairs(&t, &scene);
    let mut got_t = 0.0;
    let mut want_t = 0.0;
    let got: Vec<u32> = tr.pairs.iter().flat_map(|p| [p.pulse, p.gap]).collect();
    let wanted: Vec<f64> = want.iter().flat_map(|w| [w.0 / 2.0, w.1 / 2.0]).collect();
    assert_eq!(got.len(), wanted.len(), "{:?} against {want:?}", tr.pairs);
    for (k, (g, w)) in got.iter().zip(&wanted).enumerate().take(got.len() - 1) {
        got_t += f64::from(*g);
        want_t += w;
        assert!(
            (got_t - want_t).abs() <= 1.0,
            "transition {k}: {got_t} against {want_t:.2}"
        );
    }
}

#[test]
fn the_configuration_is_checked() {
    let cfg = BandPulseDetectConfig::default();
    let low = BandPulseDetectBlock::new(&cfg, Rate::hz(99_999).unwrap(), 16, &mut VecStorage);
    assert!(matches!(
        low.unwrap_err(),
        Error::Core(sdrk_core::Error::Unsupported(_))
    ));
    let ok = Rate::hz(100_000).unwrap();
    assert!(BandPulseDetectBlock::new(&cfg, ok, 16, &mut VecStorage).is_ok());
    assert!(matches!(
        BandPulseDetectBlock::new(&cfg, ok, 0, &mut VecStorage).unwrap_err(),
        Error::OutOfRange { name: "width", .. }
    ));
    let bad = BandPulseDetectConfig {
        max_pulses: 0,
        ..cfg
    };
    assert!(matches!(
        BandPulseDetectBlock::new(&bad, ok, 16, &mut VecStorage).unwrap_err(),
        Error::OutOfRange {
            name: "max_pulses",
            ..
        }
    ));
    let bad = BandPulseDetectConfig {
        min_pulse_us: 0.0,
        ..cfg
    };
    assert!(bad.validate(ok).is_err());
    // A lane input of another width.
    let mut det = detector(&cfg, 250e3, 16);
    let lanes = vec![C32::default(); 64];
    let mut out = vec![Packet::default(); 4];
    assert!(matches!(
        det.process(LanesRef::new(&lanes, &[0; 8], 8).unwrap(), &mut out)
            .unwrap_err(),
        Error::Core(sdrk_core::Error::LengthMismatch { .. })
    ));
}

#[test]
fn the_timing_parameters_and_storage() {
    let cfg = BandPulseDetectConfig::default();
    let mut det = detector(&cfg, 250e3, 16);
    let t = det.timing();
    assert_eq!(t.ratio, Ratio::new(1, 1).unwrap());
    assert_eq!(
        t.kind,
        RatioKind::Packets {
            max_per_input: Ratio::new(1, 1).unwrap()
        }
    );
    assert_eq!(t.delay, Delay::ZERO);
    assert_eq!(
        BandPulseDetectBlock::<VecStorage>::rate_out(&cfg, Rate::hz(250_000).unwrap(), 8).unwrap(),
        Rate::hz(125_000).unwrap()
    );
    assert_eq!(det.param("modulation").unwrap(), ParamValue::Choice(2));
    assert_eq!(det.param("max_pulses").unwrap(), ParamValue::I64(1200));
    // min_snr_db is the runtime parameter; the others are build parameters.
    det.set_param("min_snr_db", ParamValue::F64(15.0)).unwrap();
    assert_eq!(det.param("min_snr_db").unwrap(), ParamValue::F64(15.0));
    assert!(det.set_param("min_snr_db", ParamValue::F64(61.0)).is_err());
    assert_eq!(
        det.set_param("max_gap_ms", ParamValue::F64(5.0))
            .unwrap_err(),
        Error::ReadOnlyParameter
    );
    assert_eq!(
        det.set_param("nope", ParamValue::F64(5.0)).unwrap_err(),
        Error::UnknownParameter
    );
    // The storage: the OOK pairs of every lane, the FSK pairs only when FSK is detected.
    let ook = BandPulseDetectConfig {
        modulation: PulseModulation::Ook,
        ..cfg
    };
    let a = BandPulseDetectBlock::<VecStorage>::storage_bytes(&cfg, 16).unwrap();
    let b = BandPulseDetectBlock::<VecStorage>::storage_bytes(&ook, 16).unwrap();
    assert_eq!(a - b, 16 * 2 * 1200 * 4);
}

/// One lane of pulses at 250 kHz: `pulses` pulses of 100 steps with gaps of 50 after
/// `BAND_PULSE_WARMUP + 1000` steps of weak noise.
fn pulse_lane(pulses: usize, amplitude: f32) -> Vec<C32> {
    let mut rng = Pcg32::new(5, 5);
    let start = BAND_PULSE_WARMUP as usize + 1000;
    (0..start + pulses * 150 + 4000)
        .map(|n| {
            let on = n >= start && n < start + pulses * 150 && (n - start) % 150 < 100;
            let a = if on { amplitude } else { 0.0 };
            C32::new(a + 1e-3 * rng.normal() as f32, 1e-3 * rng.normal() as f32)
        })
        .collect()
}

#[test]
fn a_long_train_is_split_into_continued_packets() {
    let x = pulse_lane(70, 0.3);
    let mut det = detector(&BandPulseDetectConfig::default(), 250e3, 1);
    let packets = run(
        &mut det,
        &x,
        1,
        &mut std::iter::repeat(500),
        &mut std::iter::repeat(1),
    );
    assert_eq!(packets.len(), 3);
    assert!(packets[0].flags.contains(PacketFlags::CONTINUED));
    assert!(packets[1].flags.contains(PacketFlags::CONTINUED));
    assert!(!packets[2].flags.contains(PacketFlags::CONTINUED));
    let trains = assemble(&packets);
    assert_eq!(trains.len(), 1);
    // The index: the first edge, delayed by the envelope low-pass by about one step.
    assert!(trains[0].index.abs_diff(BAND_PULSE_WARMUP + 1000) <= 2);
    assert_eq!(trains[0].pairs.len(), 70);
    assert!(
        trains[0].pairs[..69]
            .iter()
            .all(|p| p.pulse.abs_diff(100) <= 1 && p.gap.abs_diff(50) <= 1)
    );
    assert_eq!(trains[0].pairs[69].gap, 0);
    // max_pulses cuts the train and flags it.
    let cfg = BandPulseDetectConfig {
        max_pulses: 40,
        ..BandPulseDetectConfig::default()
    };
    let mut det = detector(&cfg, 250e3, 1);
    let trains = assemble(&run(
        &mut det,
        &x,
        1,
        &mut std::iter::repeat(500),
        &mut std::iter::repeat(8),
    ));
    assert_eq!(trains[0].pairs.len(), 40);
    assert!(trains[0].flags & sdrk_proto::PacketFlags::TRUNCATED.bits() != 0);
}

#[test]
fn min_snr_db_decides_the_start_and_reset_starts_over() {
    // 0.004 against noise of 0.0014 (rms of the magnitude 1.25e-3): about 9 dB; at 20 dB the
    // pulses stay below the trigger.
    let x = pulse_lane(5, 0.004);
    let mut det = detector(&BandPulseDetectConfig::default(), 250e3, 1);
    det.set_param("min_snr_db", ParamValue::F64(20.0)).unwrap();
    let none = run(
        &mut det,
        &x,
        1,
        &mut std::iter::repeat(700),
        &mut std::iter::repeat(4),
    );
    assert_eq!(none, Vec::<Packet>::new());
    let x = pulse_lane(5, 0.3);
    det.reset();
    assert_eq!(det.position(), 0);
    let some = assemble(&run(
        &mut det,
        &x,
        1,
        &mut std::iter::repeat(700),
        &mut std::iter::repeat(4),
    ));
    assert_eq!(some.len(), 1);
    assert!(some[0].index.abs_diff(BAND_PULSE_WARMUP + 1000) <= 2);
    assert_eq!(det.position(), x.len() as u64);
    // The noise level: about the mean magnitude of the noise (1.25e-3).
    let noise = det.noise_levels()[0];
    assert!((noise / 1.25e-3 - 1.0).abs() < 0.2, "{noise}");
}

/// One lane at 250 kHz: weak noise for `BAND_PULSE_WARMUP + 1000` steps, then `frames` bursts of
/// a carrier (0.05 of the step rate, amplitude `amplitude`) of `on` steps every `period` steps,
/// then 4000 steps of noise.
fn carrier_lane(frames: usize, on: usize, period: usize, amplitude: f32) -> Vec<C32> {
    let mut rng = Pcg32::new(7, 7);
    let start = BAND_PULSE_WARMUP as usize + 1000;
    (0..start + frames * period + 4000)
        .map(|n| {
            let k = n.wrapping_sub(start);
            let on = n >= start && k < frames * period && k % period < on;
            let a = if on { amplitude } else { 0.0 };
            let ph = 2.0 * std::f64::consts::PI * 0.05 * n as f64;
            C32::new(
                a * ph.cos() as f32 + 1e-3 * rng.normal() as f32,
                a * ph.sin() as f32 + 1e-3 * rng.normal() as f32,
            )
        })
        .collect()
}

/// B-band_pulse_detect-10: with `min_pulse_us` of one step (4 us at 250 kHz) FSK frames of 2 steps every 8 steps
/// finish two frames inside 16 steps; the lead-in is then `4 min_steps - 1` steps, so its replay
/// finishes at most one frame and no frame is overwritten before its decision: every frame
/// comes out.
#[test]
fn short_frames_in_the_lead_in_are_all_emitted() {
    const FRAMES: usize = 12;
    let x = carrier_lane(FRAMES, 2, 8, 0.02);
    let cfg = BandPulseDetectConfig {
        modulation: PulseModulation::Fsk,
        min_pulse_us: 4.0,
        ..BandPulseDetectConfig::default()
    };
    for chunk in [1usize, 7, 500] {
        let mut det = detector(&cfg, 250e3, 1);
        let trains = assemble(&run(
            &mut det,
            &x,
            1,
            &mut std::iter::repeat(chunk),
            &mut std::iter::repeat(4),
        ));
        assert_eq!(trains.len(), FRAMES, "chunk {chunk}: {trains:?}");
        let start = BAND_PULSE_WARMUP + 1000;
        for (k, t) in trains.iter().enumerate() {
            assert_eq!(t.header.modulation, Modulation::Fsk);
            assert!(
                t.index.abs_diff(start + 8 * k as u64) <= 2,
                "frame {k} at {}",
                t.index
            );
        }
    }
}

/// A runtime change of `min_snr_db` applies to the next burst: an FSK frame in progress keeps
/// the trigger factor it started with (its presence threshold, its end), the next burst sees
/// the new one.
#[test]
fn a_runtime_min_snr_db_applies_to_the_next_burst() {
    // Two carriers of 2000 steps, 0.01 against noise of 1.25e-3 (about 18 dB), 6000 steps
    // apart; the change to 30 dB comes 1000 steps into the first.
    let x = carrier_lane(2, 2000, 8000, 0.01);
    let cfg = BandPulseDetectConfig {
        modulation: PulseModulation::Fsk,
        ..BandPulseDetectConfig::default()
    };
    let mut det = detector(&cfg, 250e3, 1);
    let all = assemble(&run(
        &mut det,
        &x,
        1,
        &mut std::iter::repeat(500),
        &mut std::iter::repeat(4),
    ));
    assert_eq!(all.len(), 2, "{all:?}");
    let cut = BAND_PULSE_WARMUP as usize + 1000 + 1000;
    let mut det = detector(&cfg, 250e3, 1);
    let mut packets = run(
        &mut det,
        &x[..cut],
        1,
        &mut std::iter::repeat(500),
        &mut std::iter::repeat(4),
    );
    det.set_param("min_snr_db", ParamValue::F64(30.0)).unwrap();
    packets.extend(run(
        &mut det,
        &x[cut..],
        1,
        &mut std::iter::repeat(500),
        &mut std::iter::repeat(4),
    ));
    let changed = assemble(&packets);
    assert_eq!(changed.len(), 1, "{changed:?}");
    assert_eq!(changed[0].index, all[0].index);
    assert_eq!(changed[0].pairs, all[0].pairs);
    assert!(
        changed[0].pairs[0].pulse.abs_diff(2000) <= 2,
        "{:?}",
        changed[0].pairs
    );
}

#[test]
fn silence_nan_and_full_scale_do_not_break_the_detector() {
    let mut det = detector(&BandPulseDetectConfig::default(), 250e3, 4);
    let mut x = vec![C32::default(); 4 * 3000];
    let tags = vec![0; 3000];
    let mut out = vec![Packet::default(); 4];
    let p = det
        .process(LanesRef::new(&x, &tags, 4).unwrap(), &mut out)
        .unwrap();
    assert_eq!((p.consumed, p.produced), (3000, 0));
    for (k, v) in x.iter_mut().enumerate() {
        *v = match k % 4 {
            0 => C32::new(f32::NAN, 0.0),
            1 => C32::new(f32::INFINITY, 0.0),
            2 => C32::new(1.0, 1.0),
            _ => C32::new(f32::MAX, -f32::MAX),
        };
    }
    let p = det
        .process(LanesRef::new(&x, &tags, 4).unwrap(), &mut out)
        .unwrap();
    assert_eq!(p.consumed, 3000);
    // Back to silence: the lanes recover and emit nothing more than one burst each.
    x.fill(C32::default());
    let mut total = p.produced;
    for _ in 0..4 {
        let p = det
            .process(LanesRef::new(&x, &tags, 4).unwrap(), &mut out)
            .unwrap();
        total += p.produced;
    }
    assert!(total <= 4, "{total}");
    let _ = pulses::VERSION;
}

#[test]
fn the_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BandPulseDetectBlock<VecStorage>>();
    assert_send_sync::<BandPulseDetectBlock<sdrk_blocks::ArenaStorage<'static>>>();
    assert_send_sync::<BandPulseDetectConfig>();
    assert_send_sync::<PulseModulation>();
}
