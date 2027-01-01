//! `ofdm_sync` in DAB transmission mode I (the numbers of `sdrk_proto::dab`, EN 300 401 clause
//! 14), behind it `ofdm_demod` with the frame start of the packets.
//!
//! - Acquisition (seed 942): frequency offsets from -20 to +20 kHz in steps of 2.5 kHz, a sample
//!   clock of -50 and +50 ppm, no noise: the first packet belongs to one of the first three
//!   frames, no bit error from it on, the last estimate within 5 Hz and 0.5 ppm.
//! - Noise and echoes (seeds 943 to 945): Es/N0 of 6, 10 and 15 dB behind single-frequency
//!   networks of 8, 8 and 4 paths with echoes up to 200 us: the bit error rate of the
//!   hard decisions of the soft bits is at most 1.5 times that of a receiver with ideal
//!   synchronisation on the same channel; at 8 dB, with an offset that drifts by 20 Hz per
//!   second, the lock holds over 12 frames without a miss, over 1000 frames in the ignored
//!   `lock_holds_over_1000_frames`.
//! - False lock (seed 946): noise and OFDM of another transform size give no packet, 1 s each
//!   here and 60 s each in the ignored `no_false_lock_over_two_minutes`.
//! - The cross-check (seed 942): `correlate` in the time domain finds the reference symbol where
//!   the packets put it.
//! - Loss (seed 947): a gap of 2 s of noise loses the lock after `max_misses` frames, and the
//!   block locks again within three frames of the signal.
//! - A recording (ignored): `SDRK_DAB_RECORDING` names a file of interleaved little-endian `f32`
//!   I/Q at 2.048 MS/s.
#![cfg(feature = "std")]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::print_stderr,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]

#[path = "common/sync.rs"]
mod sync;

use num_complex::Complex64;
use sdrk_blocks::{Block, CorrelateBlock, OfdmSyncBlock, OfdmSyncFrame, OfdmSyncState, Packet};
use sdrk_kernels::kernels::fft::{Direction, Fft, FftPlan, Scaling};
use sdrk_kernels::{C32, Sdrk};
use sdrk_suite::VecStorage;
use sdrk_suite::dab::{self, FrameSource};
use sdrk_testkit::Pcg32;
use sdrk_testkit::impair::{Awgn, ChannelChain, ClockDrift, FrequencyOffset, Multipath};
use sync::{
    FRAME, FS, ber, frame_start, ideal, narrow, receive, sigma, source_frame, synchronise,
    synchroniser, through, transmit, wide,
};

/// The samples of 200 us, the longest echo of the networks.
const ECHO: usize = 410;
const CHUNK: usize = 4096;

/// The checks of an acquisition without noise.
fn check_lock(
    frames: &[OfdmSyncFrame],
    received: &[(u64, Vec<f32>)],
    bits: &[Vec<bool>],
    cfo_hz: f64,
    ppm: f64,
    what: &str,
) {
    let first = frames
        .first()
        .unwrap_or_else(|| panic!("{what}: no packet"));
    let lock = source_frame(frame_start(first));
    assert!(lock <= 2, "{what}: the first packet is for frame {lock}");
    assert!(
        frames
            .iter()
            .all(|f| f.state == OfdmSyncState::FineTiming || f.state == OfdmSyncState::Tracking)
    );
    let (e, n) = ber(received, bits, lock);
    assert!(n >= 3 * dab::FRAME_BITS, "{what}: {n} bits");
    assert_eq!(e, 0, "{what}: {e} errors in {n} bits");
    let last = frames.last().unwrap();
    assert_eq!(last.state, OfdmSyncState::Tracking, "{what}");
    assert!(
        (f64::from(last.cfo_hz) - cfo_hz).abs() < 5.0,
        "{what}: {} Hz",
        last.cfo_hz
    );
    assert!(
        (f64::from(last.clock_ppm) - ppm).abs() < 0.5,
        "{what}: {} ppm",
        last.clock_ppm
    );
}

#[test]
fn acquisition_over_the_offsets_and_clocks() {
    let (x, bits) = transmit(942, 6);
    for ppm in [-50.0, 50.0] {
        let drifted = through(&x, &mut ClockDrift::new(ppm).unwrap());
        for step in -8i32..=8 {
            let cfo = 2_500.0 * f64::from(step);
            let y = narrow(&through(
                &drifted,
                &mut FrequencyOffset::new(cfo, FS).unwrap(),
            ));
            let mut s = synchroniser(&dab::ofdm_sync());
            let (out, frames) = synchronise(&mut s, &y, CHUNK);
            let received = receive(&out, &frames);
            check_lock(
                &frames,
                &received,
                &bits,
                cfo,
                ppm,
                &format!("{cfo} Hz {ppm} ppm"),
            );
        }
    }
}

/// A channel of the noise tests: `taps` paths (1 without echoes), the offset and the clock.
struct Channel {
    es_n0_db: f64,
    taps: usize,
    cfo_hz: f64,
    /// The drift of the offset in Hz per second.
    drift_hz_per_s: f64,
    ppm: f64,
    seed: u64,
}

impl Channel {
    fn network(&self) -> Multipath {
        Multipath::single_frequency_network(self.taps, ECHO, self.seed).unwrap()
    }

    /// The received samples, and those of the same channel without offset and clock for the
    /// receiver with ideal synchronisation.
    fn run(&self, x: &[Complex64]) -> (Vec<C32>, Vec<C32>) {
        let noise = self.noise();
        let mut real = self.real();
        let mut perfect = ChannelChain::new()
            .with(self.network())
            .with(Awgn::new(noise, self.seed).unwrap());
        (
            narrow(&through(x, &mut real)),
            narrow(&through(x, &mut perfect)),
        )
    }

    /// The standard deviation of the noise for the Es/N0 behind the network.
    fn noise(&self) -> f64 {
        let h = self.network();
        let power: f64 = h.response().iter().map(Complex64::norm_sqr).sum();
        sigma(self.es_n0_db, power)
    }

    /// The channel with offset and clock.
    fn real(&self) -> ChannelChain {
        let noise = self.noise();
        let mut real = ChannelChain::new().with(self.network());
        // The resampler of the clock is the slowest part of the channel: only where asked.
        if self.ppm != 0.0 {
            real = real.with(ClockDrift::new(self.ppm).unwrap());
        }
        real.with(FrequencyOffset::with_drift(self.cfo_hz, self.drift_hz_per_s, FS).unwrap())
            .with(Awgn::new(noise, self.seed).unwrap())
    }
}

/// The bit error rate behind the synchroniser against that of ideal synchronisation, from the
/// frame after the lock on; the packets.
fn against_ideal(ch: &Channel, frames: usize) -> (f64, f64, Vec<OfdmSyncFrame>) {
    let (x, bits) = transmit(ch.seed, frames);
    let (y, perfect) = ch.run(&x);
    let mut s = synchroniser(&dab::ofdm_sync());
    let (out, packets) = synchronise(&mut s, &y, CHUNK);
    let first = packets.first().expect("a packet");
    let lock = source_frame(frame_start(first)) + 1;
    let (e, n) = ber(&receive(&out, &packets), &bits, lock);
    let (ei, ni) = ber(&receive(&perfect, &ideal(frames, 0)), &bits, lock);
    assert!(n >= 3 * dab::FRAME_BITS && ni >= n, "{n} and {ni} bits");
    (e as f64 / n as f64, ei as f64 / ni as f64, packets)
}

#[test]
fn noise_and_echoes_cost_at_most_half_the_ideal_bit_errors_more() {
    let channels = [
        Channel {
            es_n0_db: 6.0,
            taps: 8,
            cfo_hz: 3_300.0,
            drift_hz_per_s: 0.0,
            ppm: 0.0,
            seed: 943,
        },
        Channel {
            es_n0_db: 10.0,
            taps: 8,
            cfo_hz: -7_100.0,
            drift_hz_per_s: 0.0,
            ppm: 0.0,
            seed: 944,
        },
        Channel {
            es_n0_db: 15.0,
            taps: 4,
            cfo_hz: 12_600.0,
            drift_hz_per_s: 0.0,
            ppm: -30.0,
            seed: 945,
        },
    ];
    for ch in &channels {
        let (got, want, _) = against_ideal(ch, 7);
        eprintln!(
            "Es/N0 {} dB, {} paths: BER {got:.3e}, ideal {want:.3e}",
            ch.es_n0_db, ch.taps
        );
        assert!(
            got <= 1.5 * want,
            "Es/N0 {} dB: {got} against {want}",
            ch.es_n0_db
        );
    }
}

/// The channel of the lock: 8 dB behind a network of 8 paths, the offset drifting by 20 Hz per
/// second.
const HOLD: Channel = Channel {
    es_n0_db: 8.0,
    taps: 8,
    cfo_hz: 5_000.0,
    drift_hz_per_s: 20.0,
    ppm: 0.0,
    seed: 943,
};

/// Every packet after the first one is a tracking packet, one per frame, the counter without a
/// gap; at most three frames without a packet (the acquisition).
fn check_hold(packets: &[OfdmSyncFrame], frames: usize) {
    for (k, p) in packets.iter().enumerate() {
        assert_eq!(p.counter, k as u32);
        if k > 0 {
            assert_eq!(p.state, OfdmSyncState::Tracking, "{p:?}");
            let period = p.index - packets[k - 1].index;
            assert!(period.abs_diff(FRAME as u64) < 8, "{p:?}");
        }
    }
    assert!(packets.len() + 3 >= frames, "{} packets", packets.len());
}

/// At 8 dB the bits behind the synchroniser against the ideal over 12 frames, and the lock.
#[test]
fn lock_holds_at_8_db() {
    let (got, want, packets) = against_ideal(&HOLD, 12);
    eprintln!("8 dB over 12 frames: BER {got:.3e}, ideal {want:.3e}");
    assert!(got <= 1.5 * want, "{got} against {want}");
    check_hold(&packets, 12);
}

/// The lock over 1000 frames, the signal made, sent and synchronised ten frames at a time.
#[test]
#[ignore = "1000 frames (96 s of signal): the soak job of the nightly CI runs it optimised"]
fn lock_holds_over_1000_frames() {
    const FRAMES: usize = 1000;
    let mut source = FrameSource::new(HOLD.seed);
    let mut channel = HOLD.real();
    let mut s = synchroniser(&dab::ofdm_sync());
    let mut packets = Vec::new();
    let mut stream = Streamer::new();
    for _ in 0..FRAMES / 10 {
        let mut x = Vec::with_capacity(10 * FRAME);
        for _ in 0..10 {
            x.extend(wide(&source.next_frame().samples));
        }
        let y = narrow(&through(&x, &mut channel));
        packets.extend(stream.feed(&mut s, &y));
    }
    let misses = packets.iter().filter(|p| p.quality < 0.25).count();
    eprintln!(
        "8 dB over {FRAMES} frames: {} packets, {misses} of a low quality",
        packets.len()
    );
    check_hold(&packets, FRAMES);
}

/// Feeds a stream to the synchroniser piece by piece: the packets, the output dropped.
struct Streamer {
    out: Vec<C32>,
    room: [Packet; 4],
}

impl Streamer {
    fn new() -> Self {
        Self {
            out: vec![C32::default(); CHUNK],
            room: [Packet::default(); 4],
        }
    }

    fn feed(&mut self, s: &mut OfdmSyncBlock<VecStorage>, x: &[C32]) -> Vec<OfdmSyncFrame> {
        let mut frames = Vec::new();
        let mut at = 0;
        loop {
            let end = (at + CHUNK).min(x.len());
            let p = s
                .process(&x[at..end], (&mut self.out, &mut self.room))
                .unwrap();
            for pk in &self.room[..s.produced_packets()] {
                frames.push(OfdmSyncFrame::from_packet(pk).unwrap());
            }
            at += p.consumed;
            if at == x.len() && p.produced == 0 && s.produced_packets() == 0 {
                return frames;
            }
        }
    }
}

const OTHER: usize = 512;

/// OFDM of 512 points with a guard interval of 128, a null symbol of 640 and 76 symbols, QPSK on
/// 384 carriers: another transform size than that of mode I, a frame at a time.
struct OtherOfdm {
    plan: FftPlan<C32, Vec<C32>>,
    rng: Pcg32,
    lanes: Vec<C32>,
}

impl OtherOfdm {
    fn new(seed: u64) -> Self {
        Self {
            plan: FftPlan::new(OTHER, vec![C32::default(); OTHER / 2]).unwrap(),
            rng: Pcg32::new(seed, 7),
            lanes: vec![C32::default(); OTHER],
        }
    }

    /// At least `samples` samples: whole frames.
    fn frames(&mut self, samples: usize) -> Vec<C32> {
        let (plan, rng, lanes) = (&self.plan, &mut self.rng, &mut self.lanes);
        let mut x = Vec::with_capacity(samples + 50_000);
        while x.len() < samples {
            x.resize(x.len() + 640, C32::default());
            for _ in 0..76 {
                for (l, v) in lanes.iter_mut().enumerate() {
                    let k = if l < OTHER / 2 {
                        l as i64
                    } else {
                        l as i64 - OTHER as i64
                    };
                    *v = if k != 0 && k.abs() <= 192 {
                        let q = rng.below(4) as f32 * core::f32::consts::FRAC_PI_2
                            + core::f32::consts::FRAC_PI_4;
                        C32::new(q.cos(), q.sin())
                    } else {
                        C32::default()
                    };
                }
                Sdrk.fft(plan, lanes, Direction::Inverse, Scaling::Default)
                    .unwrap();
                x.extend_from_slice(&lanes[OTHER - 128..]);
                x.extend_from_slice(lanes);
            }
        }
        x
    }
}

/// `seconds` of noise, then `seconds` of the other OFDM, a second at a time: no packet.
fn no_false_lock(seconds: usize) {
    let second = FS as usize;
    let mut rng = Pcg32::new(946, 3);
    let mut s = synchroniser(&dab::ofdm_sync());
    let mut stream = Streamer::new();
    for _ in 0..seconds {
        let noise: Vec<C32> = (0..second)
            .map(|_| C32::new(rng.normal() as f32 * 0.02, rng.normal() as f32 * 0.02))
            .collect();
        let frames = stream.feed(&mut s, &noise);
        assert!(frames.is_empty(), "noise: {frames:?}");
    }
    let mut other = OtherOfdm::new(946);
    let mut awgn = Awgn::new(0.002, 946).unwrap();
    let mut pending: Vec<C32> = Vec::new();
    for _ in 0..seconds {
        if pending.len() < second {
            let more = other.frames(second - pending.len());
            pending.extend(narrow(&through(&wide(&more), &mut awgn)));
        }
        let rest = pending.split_off(second);
        let frames = stream.feed(&mut s, &pending);
        assert!(frames.is_empty(), "other OFDM: {frames:?}");
        pending = rest;
    }
    assert_eq!(s.state(), OfdmSyncState::Search);
}

#[test]
fn no_false_lock_on_noise_and_other_ofdm() {
    no_false_lock(1);
}

#[test]
#[ignore = "two minutes of signal: the soak job of the nightly CI runs it optimised"]
fn no_false_lock_over_two_minutes() {
    no_false_lock(60);
}

#[test]
fn a_gap_of_noise_loses_the_lock_and_it_comes_back() {
    let before = 4;
    let after = 6;
    let (x, bits) = transmit(947, before + after);
    let gap = 2 * FS as usize;
    let mut y = x[..before * FRAME].to_vec();
    y.resize(y.len() + gap, Complex64::new(0.0, 0.0));
    y.extend_from_slice(&x[before * FRAME..]);
    let mut ch = ChannelChain::new()
        .with(FrequencyOffset::new(-4_400.0, FS).unwrap())
        .with(Awgn::new(sigma(20.0, 1.0), 947).unwrap());
    let y = narrow(&through(&y, &mut ch));
    let cfg = dab::ofdm_sync();
    let mut s = synchroniser(&cfg);
    let (out, frames) = synchronise(&mut s, &y, CHUNK);
    let gap_start = (before * FRAME) as u64;
    let back = gap_start + gap as u64;
    // Into the gap the packets go on for max_misses - 1 frames with a low quality (noise against
    // the reference gives about 1 / sqrt(1536), a reference symbol close to 1), then the search
    // starts again.
    let lost: Vec<&OfdmSyncFrame> = frames
        .iter()
        .filter(|f| f.index > gap_start && f.index < back)
        .collect();
    assert!(!lost.is_empty() && lost.len() <= cfg.max_misses, "{lost:?}");
    let misses = lost.iter().filter(|f| f.quality < 0.25).count();
    assert!(
        misses + 1 >= lost.len() && misses < cfg.max_misses,
        "{lost:?}"
    );
    // Behind the gap: the first packet within three frames, the bits of the frames right.
    let relock = frames
        .iter()
        .find(|f| f.index > back)
        .expect("a lock after the gap");
    let first = (frame_start(relock) - back) as f64 / FRAME as f64;
    assert!(first < 3.0, "{relock:?}");
    let received = receive(&out, &frames);
    let mut checked = 0;
    for (start, soft) in received.iter().filter(|r| r.0 >= back) {
        let k = before + ((start - back) as f64 / FRAME as f64).round() as usize;
        if k < bits.len() {
            assert_eq!(sync::errors(soft, &bits[k]), 0, "frame {k}");
            checked += 1;
        }
    }
    assert!(checked >= 3, "{checked} frames");
}

#[test]
#[ignore = "needs SDRK_DAB_RECORDING, a recording of DAB (interleaved little-endian f32 I/Q at 2.048 MS/s)"]
fn a_recording_locks() {
    let path = std::env::var("SDRK_DAB_RECORDING").expect("SDRK_DAB_RECORDING is not set");
    let bytes = std::fs::read(path).unwrap();
    let x: Vec<C32> = bytes
        .chunks_exact(8)
        .map(|c| {
            let f = |i: usize| f32::from_le_bytes(c[i..i + 4].try_into().unwrap());
            C32::new(f(0), f(4))
        })
        .collect();
    let mut s = synchroniser(&dab::ofdm_sync());
    let (_, frames) = synchronise(&mut s, &x, CHUNK);
    for f in &frames {
        eprintln!("{f:?}");
    }
    let tracking: Vec<&OfdmSyncFrame> = frames
        .iter()
        .filter(|f| f.state == OfdmSyncState::Tracking)
        .collect();
    assert!(!tracking.is_empty(), "no lock");
    let first = frames
        .iter()
        .position(|f| f.state == OfdmSyncState::Tracking)
        .unwrap();
    assert!(
        frames[first..]
            .iter()
            .all(|f| f.state == OfdmSyncState::Tracking),
        "the lock is lost"
    );
    eprintln!(
        "{} frames tracked, offset {} Hz, clock {} ppm",
        tracking.len(),
        s.cfo_hz(),
        s.clock_ppm()
    );
}

/// The cross-check of the reference correlation in the frequency domain (seed 942): the
/// correlation in the time domain (`correlate`) of the corrected stream with the useful part of
/// the phase reference symbol peaks where the packets put it, the window offset behind the index.
#[test]
fn correlate_in_the_time_domain_finds_the_reference_where_the_packets_put_it() {
    let (x, _) = transmit(942, 5);
    let mut ch = FrequencyOffset::new(7_300.0, FS).unwrap();
    let y = narrow(&through(&x, &mut ch));
    let mut s = synchroniser(&dab::ofdm_sync());
    let (out, frames) = synchronise(&mut s, &y, CHUNK);
    // The useful part of the reference symbol: the inverse transform of its lanes.
    let cfg = dab::ofdm_sync();
    let mut prs = cfg.reference.to_vec();
    let twiddles = vec![C32::default(); prs.len() / 2];
    let plan = FftPlan::<C32, Vec<C32>>::new(prs.len(), twiddles).unwrap();
    Sdrk.fft(&plan, &mut prs, Direction::Inverse, Scaling::Default)
        .unwrap();
    let mut corr = CorrelateBlock::with_reference(&prs, 0, &mut VecStorage).unwrap();
    let delay = prs.len() as u64 - 1;
    let mut c = vec![C32::default(); out.len()];
    let (mut used, mut made) = (0, 0);
    while used < out.len() {
        let p = corr.process(&out[used..], &mut c[made..]).unwrap();
        (used, made) = (used + p.consumed, made + p.produced);
        if p.consumed == 0 {
            break;
        }
    }
    let tracking: Vec<&OfdmSyncFrame> = frames
        .iter()
        .filter(|f| f.state == OfdmSyncState::Tracking)
        .filter(|f| (f.index + FRAME as u64 / 2) < made as u64)
        .collect();
    assert!(tracking.len() >= 2, "{frames:?}");
    for f in tracking {
        let useful = f
            .index
            .checked_add_signed(-i64::from(f.window_offset))
            .unwrap();
        // The strongest correlation within half a frame of the useful part.
        let from = useful.saturating_sub(FRAME as u64 / 2) as usize;
        let to = (useful + FRAME as u64 / 2) as usize;
        let peak = (from..to)
            .max_by(|a, b| c[*a].norm_sqr().total_cmp(&c[*b].norm_sqr()))
            .unwrap();
        assert_eq!(peak as u64, useful + delay, "{f:?}");
    }
}
