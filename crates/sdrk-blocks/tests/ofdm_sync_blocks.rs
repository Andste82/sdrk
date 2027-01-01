//! The composite `OfdmSyncBlock` on a small OFDM frame of its own (256 points, a guard interval of
//! 64, a null symbol of 320 and four symbols, 256 kS/s). The DAB tests are in the suite
//! (`tests/suite/tests/ofdm_sync.rs`).
//!
//! - The golden cases: the integer frequency search finds the exact shift (seed 940), the window
//!   follows the first of two paths, not the stronger one (seed 941).
//! - Block-size invariance: the output and the packets are the same bits for 20 chunk plans with
//!   random output and packet room, 0 included (seed 948), on this frame and on one of 64 points
//!   whose symbols are shorter than a chunk of the block, with and without a null symbol; `reset`
//!   gives the run of a new block.
//! - Without a null symbol the guard correlation finds the frames.
//! - Parameters: every runtime parameter is read back, `guard_margin` changes the packets of the
//!   next call; every rejected value and configuration; exact storage.
//! - Extremes: empty input, silence (no packet, the output is that of the resampler), NaN and
//!   infinity in the input (no error, the block locks on the signal behind them).
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]

mod common;

use common::{VecStorage, check_exact_storage, rate, same_bits, twenty_plans};
use num_complex::Complex64;
use sdrk_blocks::{
    Block, Error, FrameSegment, OfdmSyncBlock, OfdmSyncConfig, OfdmSyncFrame, OfdmSyncState,
    Packet, ParamValue, ResampleBlock,
};
use sdrk_kernels::C32;
use sdrk_testkit::Pcg32;
use sdrk_testkit::golden::{self, Array, GoldenCase};
use sdrk_testkit::impair::{Awgn, ChannelChain, FrequencyOffset, Impairment};

/// The seed of the block-size invariance.
const SEED: u64 = 948;
const N: usize = 256;
const G: usize = 64;
const NULL: usize = 320;
const SYMBOLS: usize = 4;
const FS: u64 = 256_000;
const SYMBOL: usize = N + G;
const FRAME_LEN: usize = NULL + SYMBOLS * SYMBOL;

const fn keep(len: u32) -> FrameSegment {
    FrameSegment { len, keep: true }
}

const fn drop(len: u32) -> FrameSegment {
    FrameSegment { len, keep: false }
}

static FRAME: [FrameSegment; SYMBOLS + 1] = [
    drop(NULL as u32),
    keep(SYMBOL as u32),
    keep(SYMBOL as u32),
    keep(SYMBOL as u32),
    keep(SYMBOL as u32),
];
static NO_NULL: [FrameSegment; SYMBOLS] = [
    keep(SYMBOL as u32),
    keep(SYMBOL as u32),
    keep(SYMBOL as u32),
    keep(SYMBOL as u32),
];

/// The sizes of a test frame: the transform, the guard interval, the null symbol (when there is
/// one) and the highest carrier.
#[derive(Clone, Copy, Debug)]
struct Shape {
    n: usize,
    g: usize,
    null: usize,
    half: i64,
}

/// The frame of the golden cases.
const WIDE: Shape = Shape {
    n: N,
    g: G,
    null: NULL,
    half: 64,
};
/// A frame whose symbols are shorter than a chunk of the block.
const SHORT: Shape = Shape {
    n: 64,
    g: 16,
    null: 80,
    half: 16,
};
static SHORT_FRAME: [FrameSegment; SYMBOLS + 1] =
    [drop(80), keep(80), keep(80), keep(80), keep(80)];
static SHORT_NO_NULL: [FrameSegment; SYMBOLS] = [keep(80), keep(80), keep(80), keep(80)];

fn cfg<'a>(frame: &'a [FrameSegment], reference: &'a [C32]) -> OfdmSyncConfig<'a> {
    cfg_of(WIDE, frame, reference)
}

fn cfg_of<'a>(shape: Shape, frame: &'a [FrameSegment], reference: &'a [C32]) -> OfdmSyncConfig<'a> {
    OfdmSyncConfig {
        fft_size: shape.n,
        guard_len: shape.g,
        frame,
        reference,
        guard_margin: 32.min(shape.g / 2),
        max_integer_offset: 32.min(shape.n / 2 - 1),
        ..OfdmSyncConfig::default()
    }
}

fn block(cfg: &OfdmSyncConfig<'_>) -> OfdmSyncBlock<VecStorage> {
    OfdmSyncBlock::new(cfg, rate(FS), &mut VecStorage).unwrap()
}

fn cf32(case: &GoldenCase, name: &str) -> Vec<C32> {
    let Array::CF32(v) = case.array(name).unwrap() else {
        panic!("{name} must be cf32");
    };
    v.clone()
}

fn cis(phase: f64) -> Complex64 {
    Complex64::new(phase.cos(), phase.sin())
}

/// QPSK of magnitude 1 on the carriers -64 ..= 64 without 0, on the lanes `k mod N`.
fn qpsk(rng: &mut Pcg32) -> Vec<Complex64> {
    qpsk_of(WIDE, rng)
}

/// QPSK of magnitude 1 on the carriers `-half ..= half` without 0 of a shape.
fn qpsk_of(shape: Shape, rng: &mut Pcg32) -> Vec<Complex64> {
    let mut lanes = vec![Complex64::new(0.0, 0.0); shape.n];
    for k in (-shape.half..=shape.half).filter(|k| *k != 0) {
        let q = f64::from(rng.below(4));
        lanes[k.rem_euclid(shape.n as i64) as usize] =
            cis(core::f64::consts::FRAC_PI_2 * q + core::f64::consts::FRAC_PI_4);
    }
    lanes
}

/// The inverse transform in `f64`, with the factor `1 / N`, of the length of `lanes`.
fn ifft(lanes: &[Complex64]) -> Vec<Complex64> {
    let n = lanes.len();
    (0..n)
        .map(|t| {
            lanes
                .iter()
                .enumerate()
                .fold(Complex64::new(0.0, 0.0), |acc, (l, x)| {
                    let turn = ((l * t) % n) as f64 / n as f64;
                    acc + x * cis(core::f64::consts::TAU * turn)
                })
                / n as f64
        })
        .collect()
}

/// `frames` frames with the reference symbol first, with or without the null symbol, through
/// `channel`.
fn signal(
    reference: &[Complex64],
    frames: usize,
    null: bool,
    seed: u64,
    channel: &mut dyn Impairment,
) -> Vec<C32> {
    signal_of(WIDE, reference, frames, null, seed, channel)
}

fn signal_of(
    shape: Shape,
    reference: &[Complex64],
    frames: usize,
    null: bool,
    seed: u64,
    channel: &mut dyn Impairment,
) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 1);
    let mut x = Vec::new();
    for _ in 0..frames {
        if null {
            x.resize(x.len() + shape.null, Complex64::new(0.0, 0.0));
        }
        for s in 0..SYMBOLS {
            let lanes = if s == 0 {
                reference.to_vec()
            } else {
                qpsk_of(shape, &mut rng)
            };
            let useful = ifft(&lanes);
            x.extend_from_slice(&useful[shape.n - shape.g..]);
            x.extend_from_slice(&useful);
        }
    }
    let mut y = Vec::new();
    channel.process(&x, &mut y);
    y.iter()
        .map(|v| C32::new(v.re as f32, v.im as f32))
        .collect()
}

fn narrow(v: &[Complex64]) -> Vec<C32> {
    v.iter()
        .map(|v| C32::new(v.re as f32, v.im as f32))
        .collect()
}

/// The whole input in one call with room for everything; the output and the frames.
fn at_once(b: &mut OfdmSyncBlock<VecStorage>, x: &[C32]) -> (Vec<C32>, Vec<Packet>) {
    let mut out = vec![C32::default(); x.len() + 64];
    let mut frames = vec![Packet::default(); x.len() / FRAME_LEN + 8];
    let (mut used, mut made) = (0, 0);
    let mut packets = Vec::new();
    loop {
        let p = b
            .process(&x[used..], (&mut out[made..], &mut frames))
            .unwrap();
        packets.extend_from_slice(&frames[..b.produced_packets()]);
        used += p.consumed;
        made += p.produced;
        if p.consumed == 0 && p.produced == 0 && b.produced_packets() == 0 {
            break;
        }
    }
    assert_eq!(used, x.len());
    out.truncate(made);
    (out, packets)
}

/// The input in chunks of `sizes`, the output and packet room of every call from `room`.
fn chunked(
    b: &mut OfdmSyncBlock<VecStorage>,
    x: &[C32],
    sizes: &mut impl Iterator<Item = usize>,
    room: &mut impl FnMut() -> (usize, usize),
) -> (Vec<C32>, Vec<Packet>) {
    let mut out = Vec::new();
    let mut packets = Vec::new();
    let mut used = 0;
    let mut idle = 0;
    while used < x.len() || idle < 4 {
        let end = (used + sizes.next().unwrap()).min(x.len());
        let (o, f) = room();
        let mut buf = vec![C32::default(); o];
        let mut frames = vec![Packet::default(); f];
        let p = b.process(&x[used..end], (&mut buf, &mut frames)).unwrap();
        out.extend_from_slice(&buf[..p.produced]);
        packets.extend_from_slice(&frames[..b.produced_packets()]);
        used += p.consumed;
        idle = if used == x.len() && p.produced == 0 && b.produced_packets() == 0 {
            idle + 1
        } else {
            0
        };
    }
    (out, packets)
}

fn decode(packets: &[Packet]) -> Vec<OfdmSyncFrame> {
    packets
        .iter()
        .map(|p| OfdmSyncFrame::from_packet(p).unwrap())
        .collect()
}

/// The delay of the inner resampler, rounded to a sample.
fn resample_lag() -> u64 {
    let r = ResampleBlock::<C32, VecStorage>::new(
        &OfdmSyncConfig::resample(rate(FS)),
        rate(FS),
        &mut VecStorage,
    )
    .unwrap();
    r.timing().delay.as_f64().round() as u64
}

#[test]
fn golden_integer_offset_is_exact() {
    let case = golden::load("ofdm_sync", "integer_offset").unwrap();
    let reference = cf32(&case, "reference");
    let x = cf32(&case, "input");
    let shift = case.param_f64("shift").unwrap();
    let fraction = case.param_f64("fraction").unwrap();
    let want_hz = case.param_f64("cfo_hz").unwrap();
    let spacing = FS as f64 / N as f64;
    let golden::Tolerance::MaxAbsErr { max: max_hz, .. } = case.tolerance else {
        panic!("the case bounds the offset in Hz");
    };
    assert!(max_hz <= 0.01 * spacing, "{max_hz}");
    let mut b = block(&cfg(&FRAME, &reference));
    let (_, packets) = at_once(&mut b, &x);
    let frames = decode(&packets);
    assert!(frames.len() >= 2, "{frames:?}");
    assert_eq!(frames[0].state, OfdmSyncState::FineTiming);
    for f in &frames {
        let carriers = f64::from(f.cfo_hz) / spacing;
        assert_eq!((carriers - fraction).round(), shift, "{f:?}");
        // The tolerance of the case: the fraction comes from the guard intervals of two or three
        // short symbols, whose first samples hold the tail of the resampler.
        assert!((f64::from(f.cfo_hz) - want_hz).abs() <= max_hz, "{f:?}");
        assert!(f.quality > 0.99, "{f:?}");
    }
    assert_eq!(frames[1].state, OfdmSyncState::Tracking);
}

#[test]
fn golden_two_path_window_follows_the_first_path() {
    let case = golden::load("ofdm_sync", "two_path").unwrap();
    let reference = cf32(&case, "reference");
    let x = cf32(&case, "input");
    let window = case.param_u64("window").unwrap();
    let margin = case.param_u64("guard_margin").unwrap();
    let mut b = block(&cfg(&FRAME, &reference));
    let (_, packets) = at_once(&mut b, &x);
    let frames = decode(&packets);
    assert!(frames.len() >= 2, "{frames:?}");
    let lag = resample_lag();
    for (k, f) in frames.iter().enumerate() {
        // The first packet is sent for frame 2: frame 0 has no signal before its null symbol.
        let frame = (k + 2) as u64;
        assert_eq!(f.index, window + lag + frame * FRAME_LEN as u64, "{f:?}");
        assert_eq!(i64::from(f.window_offset), -(margin as i64));
        assert_eq!(f.counter, k as u32);
    }
}

/// A reference and three frames behind a frequency offset and noise.
fn noisy(null: bool, seed: u64) -> (Vec<C32>, Vec<C32>) {
    noisy_of(WIDE, 6, null, seed)
}

/// `frames` frames of a shape at an offset of 3217 Hz with a little noise; the reference and the
/// input.
fn noisy_of(shape: Shape, frames: usize, null: bool, seed: u64) -> (Vec<C32>, Vec<C32>) {
    let mut rng = Pcg32::new(seed, 2);
    let reference = qpsk_of(shape, &mut rng);
    let mut channel = ChannelChain::new()
        .with(FrequencyOffset::new(3_217.0, FS as f64).unwrap())
        .with(Awgn::new(0.002, seed).unwrap());
    let x = signal_of(shape, &reference, frames, null, seed, &mut channel);
    (narrow(&reference), x)
}

#[test]
fn block_size_invariance() {
    // The frame of the golden cases and one whose symbols are shorter than a chunk of the block.
    let cases: [(Shape, usize, bool, &[FrameSegment]); 4] = [
        (WIDE, 6, true, &FRAME),
        (WIDE, 6, false, &NO_NULL),
        (SHORT, 16, true, &SHORT_FRAME),
        (SHORT, 16, false, &SHORT_NO_NULL),
    ];
    for (shape, frames, null, frame) in cases {
        let (reference, x) = noisy_of(shape, frames, null, SEED);
        let c = cfg_of(shape, frame, &reference);
        let mut b = block(&c);
        let want = at_once(&mut b, &x);
        let locked = decode(&want.1)
            .iter()
            .filter(|f| f.state == OfdmSyncState::Tracking)
            .count();
        assert!(locked >= 2, "{shape:?} null {null}: {:?}", decode(&want.1));
        // A reset gives the run of a new block.
        b.reset();
        let again = at_once(&mut b, &x);
        same_bits(&want.0, &again.0, "after reset");
        assert_eq!(want.1, again.1);
        for (k, plan) in twenty_plans(SEED).into_iter().enumerate() {
            let mut rng = Pcg32::new(SEED + k as u64, 10);
            let got = chunked(&mut block(&c), &x, &mut plan.sizes(), &mut || {
                (rng.below(700) as usize, rng.below(3) as usize)
            });
            same_bits(&want.0, &got.0, &format!("{shape:?} null {null} {plan:?}"));
            assert_eq!(want.1, got.1, "{shape:?} null {null} {plan:?}");
        }
    }
}

#[test]
fn without_a_null_symbol_the_guard_correlation_finds_the_frames() {
    let (reference, x) = noisy(false, SEED + 1);
    let mut b = block(&cfg(&NO_NULL, &reference));
    let (_, packets) = at_once(&mut b, &x);
    let frames = decode(&packets);
    assert!(frames.len() >= 3, "{frames:?}");
    let period = (SYMBOLS * SYMBOL) as u64;
    let lag = resample_lag();
    let spacing = FS as f64 / N as f64;
    for f in &frames {
        assert!(matches!(
            f.state,
            OfdmSyncState::FineTiming | OfdmSyncState::Tracking
        ));
        // The window of the reference symbol, the margin inside its guard interval.
        let useful = (G as u64 + lag) % period;
        let at = f
            .index
            .checked_add_signed(-i64::from(f.window_offset))
            .unwrap();
        assert_eq!(at % period, useful, "{f:?}");
        assert!(
            (f64::from(f.cfo_hz) - 3_217.0).abs() < 0.05 * spacing,
            "{f:?}"
        );
    }
    assert_eq!(b.state(), OfdmSyncState::Tracking);
}

#[test]
fn runtime_parameters() {
    let (reference, x) = noisy(true, SEED + 2);
    let c = cfg(&FRAME, &reference);
    let mut b = block(&c);
    let values = [
        ("null_ratio_db", ParamValue::F64(-6.0)),
        ("guard_threshold", ParamValue::F64(0.7)),
        ("max_integer_offset", ParamValue::I64(20)),
        ("path_threshold_db", ParamValue::F64(-15.0)),
        ("guard_margin", ParamValue::I64(16)),
        ("freq_loop_gain", ParamValue::F64(0.25)),
        ("clock_loop_gain", ParamValue::F64(0.125)),
        ("lock_ratio_db", ParamValue::F64(9.0)),
        ("max_misses", ParamValue::I64(5)),
    ];
    for (name, v) in values {
        b.set_param(name, v).unwrap();
        assert_eq!(b.param(name).unwrap(), v, "{name}");
    }
    assert_eq!(b.param("fft_size").unwrap(), ParamValue::I64(N as i64));
    assert_eq!(b.param("guard_len").unwrap(), ParamValue::I64(G as i64));
    // The margin of the packets follows the parameter.
    let (_, packets) = at_once(&mut b, &x);
    let frames = decode(&packets);
    assert_ne!(frames.len(), 0);
    assert!(frames.iter().all(|f| f.window_offset == -16), "{frames:?}");
    // Rejected: the limits that follow from the sizes, the ranges, the build parameters.
    for (name, v) in [
        ("guard_margin", ParamValue::I64(33)),
        ("max_integer_offset", ParamValue::I64(128)),
        ("null_ratio_db", ParamValue::F64(0.0)),
        ("lock_ratio_db", ParamValue::F64(41.0)),
        ("max_integer_offset", ParamValue::I64(0)),
        ("max_misses", ParamValue::I64(0)),
        ("freq_loop_gain", ParamValue::F64(f64::NAN)),
    ] {
        assert!(
            matches!(b.set_param(name, v), Err(Error::OutOfRange { .. })),
            "{name} {v:?}"
        );
    }
    assert!(b.set_param("fft_size", ParamValue::I64(128)).is_err());
    assert!(b.set_param("nothing", ParamValue::F64(1.0)).is_err());
    assert_eq!(b.param("guard_margin").unwrap(), ParamValue::I64(16));
    assert!(b.param("frame").is_err());
}

#[test]
fn construction() {
    let reference = vec![C32::new(1.0, 0.0); N];
    let good = cfg(&FRAME, &reference);
    good.validate().unwrap();
    let one = [C32::new(1.0, 0.0)];
    let mut lonely = vec![C32::default(); N];
    lonely[0] = C32::new(1.0, 0.0);
    lonely[2] = C32::new(1.0, 0.0);
    let short = [drop(NULL as u32), keep(SYMBOL as u32), keep(SYMBOL as u32)];
    let inner = [
        keep(SYMBOL as u32),
        drop(NULL as u32),
        keep(SYMBOL as u32),
        keep(SYMBOL as u32),
    ];
    let bad = [
        OfdmSyncConfig {
            fft_size: 100,
            ..good
        },
        OfdmSyncConfig {
            guard_len: 0,
            frame: &[],
            ..good
        },
        OfdmSyncConfig {
            frame: &short,
            ..good
        },
        OfdmSyncConfig {
            frame: &inner,
            ..good
        },
        OfdmSyncConfig { frame: &[], ..good },
        OfdmSyncConfig {
            reference: &one,
            ..good
        },
        OfdmSyncConfig {
            reference: &lonely,
            ..good
        },
        OfdmSyncConfig {
            guard_margin: G / 2 + 1,
            ..good
        },
        OfdmSyncConfig {
            max_integer_offset: N / 2,
            ..good
        },
        OfdmSyncConfig {
            null_ratio_db: 1.0,
            ..good
        },
        OfdmSyncConfig {
            guard_threshold: 0.0,
            ..good
        },
        OfdmSyncConfig {
            path_threshold_db: 1.0,
            ..good
        },
        OfdmSyncConfig {
            freq_loop_gain: 0.0,
            ..good
        },
        OfdmSyncConfig {
            clock_loop_gain: 2.0,
            ..good
        },
        OfdmSyncConfig {
            lock_ratio_db: -1.0,
            ..good
        },
        OfdmSyncConfig {
            max_integer_offset: 0,
            ..good
        },
        OfdmSyncConfig {
            max_misses: 0,
            ..good
        },
    ];
    for (i, c) in bad.iter().enumerate() {
        assert!(c.validate().is_err(), "config {i}");
        assert!(
            OfdmSyncBlock::new(c, rate(FS), &mut VecStorage).is_err(),
            "config {i}"
        );
        assert!(
            OfdmSyncBlock::<VecStorage>::storage_bytes(c, rate(FS)).is_err(),
            "config {i}"
        );
    }
    // A rate that is not a whole number of Hz.
    let third = sdrk_kernels::Rate::new(1_000_000, 3).unwrap();
    assert!(OfdmSyncBlock::new(&good, third, &mut VecStorage).is_err());
    for frame in [&FRAME[..], &NO_NULL[..]] {
        let c = cfg(frame, &reference);
        let bytes = OfdmSyncBlock::<VecStorage>::storage_bytes(&c, rate(FS)).unwrap();
        check_exact_storage(bytes, |arena| {
            OfdmSyncBlock::new(&c, rate(FS), arena).map(|_| ())
        });
        assert_eq!(
            OfdmSyncBlock::<VecStorage>::rate_out(&c, rate(FS)).unwrap(),
            rate(FS)
        );
    }
}

#[test]
fn extremes() {
    let (reference, x) = noisy(true, SEED + 3);
    let c = cfg(&FRAME, &reference);
    // Empty input and no room: nothing happens.
    let mut b = block(&c);
    let p = b.process(&[], (&mut [], &mut [])).unwrap();
    assert_eq!((p.consumed, p.produced, b.produced_packets()), (0, 0, 0));
    let p = b.process(&x, (&mut [], &mut [])).unwrap();
    assert_eq!((p.produced, b.produced_packets()), (0, 0));
    // Silence: no packet, the output of the resampler alone.
    let silence = vec![C32::default(); 5 * FRAME_LEN];
    let mut quiet = block(&c);
    let (out, packets) = at_once(&mut quiet, &silence);
    assert_eq!(packets.len(), 0);
    assert!(out.iter().all(|v| *v == C32::default()));
    assert_eq!(quiet.state(), OfdmSyncState::Search);
    // Full scale and NaN and infinity in front of the signal: no error, and the block locks on
    // the signal behind them.
    let mut dirty = vec![C32::new(1.0, -1.0); FRAME_LEN];
    dirty[100] = C32::new(f32::NAN, 0.0);
    dirty[900] = C32::new(f32::INFINITY, f32::NEG_INFINITY);
    dirty.extend_from_slice(&x);
    let mut b = block(&c);
    let (out, packets) = at_once(&mut b, &dirty);
    assert_eq!(out.len() as u64, b.position());
    let frames = decode(&packets);
    assert!(frames.len() >= 2, "{frames:?}");
    assert_eq!(b.state(), OfdmSyncState::Tracking);
    // The readings.
    let names: Vec<&str> = (0..).map_while(|i| b.reading(i)).map(|r| r.0).collect();
    assert_eq!(names, ["cfo_hz", "clock_ppm", "quality", "state"]);
    assert_eq!(b.reading(3).unwrap().1, 5.0);
    assert!((b.reading(0).unwrap().1 - 3_217.0).abs() < 20.0);
}
