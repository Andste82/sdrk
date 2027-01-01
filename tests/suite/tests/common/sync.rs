//! What the tests of `ofdm_sync` share: the channel, the synchroniser over a whole signal, and the
//! receiver behind it that sets the frame start of `ofdm_demod` from the packets.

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

pub fn wide(v: C32) -> Complex64 {
    Complex64::new(v.re.into(), v.im.into())
}

pub fn narrow(v: Complex64) -> C32 {
    C32::new(v.re as f32, v.im as f32)
}

/// `frames` frames of the source through `channel`; the bits of every frame.
pub fn transmit(
    source: &mut FrameSource,
    frames: usize,
    channel: &mut dyn Impairment,
) -> (Vec<C32>, Vec<Vec<bool>>) {
    let mut x = Vec::with_capacity(frames * FRAME);
    let mut bits = Vec::new();
    let mut y = Vec::new();
    for _ in 0..frames {
        let f = source.next_frame();
        let wide: Vec<Complex64> = f.samples.iter().map(|v| wide(*v)).collect();
        y.clear();
        channel.process(&wide, &mut y);
        x.extend(y.iter().map(|v| narrow(*v)));
        bits.push(f.bits);
    }
    (x, bits)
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
    let mut buf = vec![C32::default(); chunk.max(1) + 64];
    let mut packets = [Packet::default(); 4];
    let mut at = 0;
    loop {
        let end = (at + chunk).min(x.len());
        let p = sync
            .process(&x[at..end], (&mut buf, &mut packets))
            .unwrap();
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

/// The frame start of `to_lanes` for a packet: the window of the reference symbol minus the null
/// symbol, the guard interval and the window offset.
pub fn frame_start(f: &OfdmSyncFrame) -> u64 {
    let back = MODE_I.null_len as i64 + MODE_I.guard_len as i64 + i64::from(f.window_offset);
    f.index.checked_sub(back as u64).unwrap()
}

/// `ofdm_demod` behind the synchroniser: from every packet in `states` on, the frame starts where
/// the packet says. The soft bits of each such frame with the sample at which it starts.
pub fn receive(out: &[C32], frames: &[OfdmSyncFrame]) -> Vec<(u64, Vec<f32>)> {
    let mut demod = OfdmDemodBlock::new(&dab::ofdm_demod(), dab::rate(), &mut VecStorage).unwrap();
    let mut soft = vec![0.0f32; FRAME_BITS + 4 * FRAME];
    let mut tags = [Packet::default(); 200];
    let mut pos = 0usize;
    let mut result: Vec<(u64, Vec<f32>)> = Vec::new();
    let mut feed = |demod: &mut OfdmDemodBlock<VecStorage>, to: usize, result: &mut Vec<(u64, Vec<f32>)>| {
        while pos < to {
            let p = demod.process(&out[pos..to], (&mut soft, &mut tags)).unwrap();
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
    let end = out.len();
    feed(&mut demod, end, &mut result);
    result
}

/// The source frame of a frame start in `out` (the resampler delays by a few samples).
pub fn source_frame(start: u64) -> usize {
    ((start as f64) / FRAME as f64).round() as usize
}

pub fn errors(soft: &[f32], bits: &[bool]) -> usize {
    soft.iter()
        .zip(bits)
        .filter(|(s, b)| (**s > 0.0) != **b)
        .count()
}
