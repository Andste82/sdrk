//! What the tests of `ofdm_sync` in DAB transmission mode I share: the transmitter, the
//! channel, the synchroniser over a whole signal, and the receiver behind it that sets the frame
//! start of `ofdm_demod` from the packets.
#![allow(dead_code, reason = "not every test takes every helper")]

use num_complex::Complex64;
use sdrk_blocks::{
    Block, OfdmDemodBlock, OfdmSyncBlock, OfdmSyncConfig, OfdmSyncFrame, OfdmSyncState, Packet,
    ParamValue,
};
use sdrk_kernels::C32;
use sdrk_proto::dab::MODE_I;
use sdrk_suite::VecStorage;
use sdrk_suite::dab::{self, FRAME_BITS, FrameSource};
use sdrk_testkit::impair::Impairment;

pub const FRAME: usize = MODE_I.frame_len();
pub const FS: f64 = 2_048_000.0;
pub const N: usize = MODE_I.fft_size;
/// The window offset of the default `guard_margin`.
pub const MARGIN: i64 = 32;

pub fn wide(v: &[C32]) -> Vec<Complex64> {
    v.iter()
        .map(|v| Complex64::new(v.re.into(), v.im.into()))
        .collect()
}

pub fn narrow(v: &[Complex64]) -> Vec<C32> {
    v.iter()
        .map(|v| C32::new(v.re as f32, v.im as f32))
        .collect()
}

/// `frames` frames of the source: the samples and the bits of every frame.
pub fn transmit(seed: u64, frames: usize) -> (Vec<Complex64>, Vec<Vec<bool>>) {
    let mut source = FrameSource::new(seed);
    let mut x = Vec::with_capacity(frames * FRAME);
    let mut bits = Vec::with_capacity(frames);
    for _ in 0..frames {
        let f = source.next_frame();
        x.extend(wide(&f.samples));
        bits.push(f.bits);
    }
    (x, bits)
}

/// `x` through `channel`.
pub fn through(x: &[Complex64], channel: &mut dyn Impairment) -> Vec<Complex64> {
    let mut y = Vec::with_capacity(x.len() + 64);
    channel.process(x, &mut y);
    y
}

/// The standard deviation per component of noise at `es_n0_db` for carriers of power `power`
/// after the transform of `ofdm_demod` (1 for the transmitter alone): the transform without a
/// factor adds up the noise of `N` samples.
pub fn sigma(es_n0_db: f64, power: f64) -> f64 {
    (power / (2.0 * N as f64 * 10f64.powf(es_n0_db / 10.0))).sqrt()
}

pub fn synchroniser(cfg: &OfdmSyncConfig<'_>) -> OfdmSyncBlock<VecStorage> {
    OfdmSyncBlock::new(cfg, dab::rate(), &mut VecStorage).unwrap()
}

/// The output and the frames of `sync` over `x`, in calls of `chunk` samples.
pub fn synchronise(
    sync: &mut OfdmSyncBlock<VecStorage>,
    x: &[C32],
    chunk: usize,
) -> (Vec<C32>, Vec<OfdmSyncFrame>) {
    let mut out = Vec::with_capacity(x.len());
    let mut frames = Vec::new();
    let mut buf = vec![C32::default(); chunk];
    let mut packets = [Packet::default(); 4];
    let mut at = 0;
    loop {
        let end = (at + chunk).min(x.len());
        let p = sync.process(&x[at..end], (&mut buf, &mut packets)).unwrap();
        out.extend_from_slice(&buf[..p.produced]);
        for pk in &packets[..sync.produced_packets()] {
            frames.push(OfdmSyncFrame::from_packet(pk).unwrap());
        }
        at += p.consumed;
        if at == x.len() && p.produced == 0 && sync.produced_packets() == 0 {
            break;
        }
    }
    (out, frames)
}

/// The frame start of `to_lanes` for a packet: the window of the reference symbol less the null
/// symbol, the guard interval and the window offset.
pub fn frame_start(f: &OfdmSyncFrame) -> u64 {
    let back = MODE_I.null_len as i64 + MODE_I.guard_len as i64 + i64::from(f.window_offset);
    f.index.checked_sub(back as u64).unwrap()
}

/// The packets of a receiver with ideal synchronisation: the frames start at `k FRAME + lag`.
pub fn ideal(frames: usize, lag: u64) -> Vec<OfdmSyncFrame> {
    (0..frames)
        .map(|k| OfdmSyncFrame {
            index: (k * FRAME) as u64 + lag + (MODE_I.null_len + MODE_I.guard_len) as u64
                - MARGIN as u64,
            cfo_hz: 0.0,
            clock_ppm: 0.0,
            quality: 1.0,
            state: OfdmSyncState::Tracking,
            counter: k as u32,
            window_offset: -(MARGIN as i16),
        })
        .collect()
}

/// `ofdm_demod` behind the synchroniser: at every packet of fine timing or tracking the frame
/// starts where the packet says. Per such frame its start and its soft bits, complete frames
/// only.
pub fn receive(out: &[C32], frames: &[OfdmSyncFrame]) -> Vec<(u64, Vec<f32>)> {
    let mut demod = OfdmDemodBlock::new(&dab::ofdm_demod(), dab::rate(), &mut VecStorage).unwrap();
    let mut soft = vec![0.0f32; FRAME_BITS];
    let mut tags = vec![Packet::default(); 200];
    let mut pos = 0usize;
    let mut result: Vec<(u64, Vec<f32>)> = Vec::new();
    let mut feed =
        |demod: &mut OfdmDemodBlock<VecStorage>, to: usize, result: &mut Vec<(u64, Vec<f32>)>| {
            while pos < to {
                let p = demod
                    .process(&out[pos..to], (&mut soft, &mut tags))
                    .unwrap();
                pos += p.consumed;
                if let Some(last) = result.last_mut() {
                    last.1.extend_from_slice(&soft[..p.produced]);
                }
                if p.consumed == 0 && p.produced == 0 {
                    break;
                }
            }
        };
    for f in frames {
        if !matches!(f.state, OfdmSyncState::FineTiming | OfdmSyncState::Tracking) {
            continue;
        }
        let start = frame_start(f) as usize;
        if start > out.len() {
            break;
        }
        feed(&mut demod, start, &mut result);
        demod
            .set_param("frame_start", ParamValue::I64(start as i64))
            .unwrap();
        demod
            .set_param("window_offset", ParamValue::I64(f.window_offset.into()))
            .unwrap();
        result.push((start as u64, Vec::new()));
    }
    feed(&mut demod, out.len(), &mut result);
    for r in &mut result {
        r.1.truncate(FRAME_BITS);
    }
    result.retain(|r| r.1.len() == FRAME_BITS);
    result
}

/// The transmitted frame that a frame start of the output belongs to.
pub fn source_frame(start: u64) -> usize {
    ((start as f64) / FRAME as f64).round() as usize
}

pub fn errors(soft: &[f32], bits: &[bool]) -> usize {
    soft.iter()
        .zip(bits)
        .filter(|(s, b)| (**s > 0.0) != **b)
        .count()
}

/// The bit errors and the bits of the received frames from the transmitted frame `from` on.
pub fn ber(received: &[(u64, Vec<f32>)], bits: &[Vec<bool>], from: usize) -> (usize, usize) {
    received
        .iter()
        .map(|(start, soft)| (source_frame(*start), soft))
        .filter(|(k, _)| *k >= from && *k < bits.len())
        .fold((0, 0), |(e, n), (k, soft)| {
            (e + errors(soft, &bits[k]), n + soft.len())
        })
}
