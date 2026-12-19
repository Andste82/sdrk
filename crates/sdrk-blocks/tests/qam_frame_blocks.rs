//! M44.1 §7: the composites `qam_frame_encode` and `qam_frame_decode` and the frame watch.
//!
//! - `qam_frame_encode` equals the pair `frame_encode` -> `qam_mod` bit for bit with `scrambler`
//!   `none`, and the chain `frame_encode` -> `bit_scramble` -> `qam_mod` with the scrambler (M44.2),
//!   whole and in 20 cut plans of packets, idle calls and output room (seed 851), for 16-QAM and
//!   64-QAM (and 256-QAM with the scrambler), every `idle` and both whitenings.
//! - The flat parameters of both composites through their `ParamMap`, read-only at run time.
//! - `FrameWatch` (test 6 for §7): scripted frames, the deadline, the restart, the frames that
//!   end before a restart or after the timeout ran out.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::too_many_lines
)]

mod common;

use common::VecStorage;
use sdrk_blocks::SymbolMapConstellation;
use sdrk_blocks::{
    BitScrambleBlock, Block, Error, FrameEncodeBlock, FrameEncodeConfig, FrameIdle, FrameWatch,
    Packet, ParamValue, QAM_FRAME_DECODE_PARAMS, QAM_FRAME_ENCODE_PARAMS, QamFrameDecodeBlock,
    QamFrameDecodeConfig, QamFrameEncodeBlock, QamFrameEncodeConfig, QamModBlock, QamModConfig,
    Scrambler,
};
use sdrk_kernels::{C32, Rate};
use sdrk_proto::PacketFlags;
use sdrk_proto::frame::Whitening;
use sdrk_testkit::Pcg32;

/// One step of a transmission: packets, or an idle call for `n` output samples.
#[derive(Clone, Debug)]
enum Step {
    Packets(Vec<Packet>),
    Idle(usize),
}

fn script(seed: u64) -> Vec<Step> {
    let mut rng = Pcg32::new(seed, 5);
    let mut steps = vec![Step::Idle(37)];
    for _ in 0..24 {
        let n = 1 + rng.below(4) as usize;
        let packets = (0..n)
            .map(|_| {
                let len = rng.below(40) as usize;
                let data: Vec<u8> = (0..len).map(|_| rng.next_u32() as u8).collect();
                Packet::new(0, PacketFlags::NONE, &data).unwrap()
            })
            .collect();
        steps.push(Step::Packets(packets));
        if rng.below(2) == 0 {
            steps.push(Step::Idle(1 + rng.below(300) as usize));
        }
    }
    steps.push(Step::Idle(200));
    steps
}

/// The pair (the chain with the scrambler) by hand: the bits of `frame_encode` (through
/// `bit_scramble` for `scrambler` `multiplicative`) into a queue, `qam_mod` takes whole symbols.
/// An idle step of `n` samples gives the idle bits of the whole symbols of `n` samples that the
/// waiting bits do not fill.
fn pair(cfg: &QamFrameEncodeConfig, steps: &[Step]) -> Vec<C32> {
    let rate = Rate::hz(4800).unwrap();
    let mut enc = FrameEncodeBlock::new(&cfg.frame, rate, &mut VecStorage).unwrap();
    let mut scramble = (cfg.scrambler == Scrambler::Multiplicative)
        .then(|| BitScrambleBlock::new(&cfg.scramble(), rate, &mut VecStorage).unwrap());
    let mut scrambled = vec![0.0f32; 1 << 16];
    let mut qam = QamModBlock::new(&cfg.qam, rate, &mut VecStorage).unwrap();
    let (bps, sps) = (cfg.qam.bits_per_symbol(), cfg.qam.samples_per_symbol);
    let mut bits: Vec<f32> = Vec::new();
    let mut out = Vec::new();
    let mut buf = vec![0.0f32; 1 << 16];
    let mut samples = vec![C32::default(); 1 << 18];
    let mut modulate = |bits: &mut Vec<f32>, out: &mut Vec<C32>| {
        let p = qam.process(bits, &mut samples).unwrap();
        out.extend_from_slice(&samples[..p.produced]);
        bits.drain(..p.consumed);
    };
    for step in steps {
        match step {
            Step::Packets(packets) => {
                let p = enc.process(packets, &mut buf).unwrap();
                assert_eq!(p.consumed, packets.len());
                bits.extend_from_slice(scramble_bits(
                    &mut scramble,
                    &buf[..p.produced],
                    &mut scrambled,
                ));
                modulate(&mut bits, &mut out);
            }
            Step::Idle(n) => {
                let want = (n / sps * bps).saturating_sub(bits.len());
                let p = enc.process(&[], &mut buf[..want]).unwrap();
                bits.extend_from_slice(scramble_bits(
                    &mut scramble,
                    &buf[..p.produced],
                    &mut scrambled,
                ));
                modulate(&mut bits, &mut out);
            }
        }
    }
    out
}

/// The bits through the scrambler of the chain (unchanged without it).
fn scramble_bits<'a>(
    scramble: &mut Option<BitScrambleBlock<VecStorage>>,
    bits: &'a [f32],
    room: &'a mut [f32],
) -> &'a [f32] {
    match scramble {
        Some(s) => {
            let p = s.process(bits, &mut room[..bits.len()]).unwrap();
            &room[..p.produced]
        }
        None => bits,
    }
}

fn composite(cfg: &QamFrameEncodeConfig, steps: &[Step], plans: Option<&mut Pcg32>) -> Vec<C32> {
    let rate = Rate::hz(4800).unwrap();
    let mut tx = QamFrameEncodeBlock::new(cfg, rate, &mut VecStorage).unwrap();
    let sps = cfg.qam.samples_per_symbol;
    let mut out = Vec::new();
    let mut buf = vec![C32::default(); 1 << 18];
    let mut plans = plans;
    for step in steps {
        match step {
            Step::Packets(packets) => {
                let mut rest = &packets[..];
                while !rest.is_empty() {
                    let room = match plans.as_deref_mut() {
                        Some(r) => 1 + r.below(3000) as usize,
                        None => buf.len(),
                    };
                    let p = tx.process(rest, &mut buf[..room]).unwrap();
                    out.extend_from_slice(&buf[..p.produced]);
                    rest = &rest[p.consumed..];
                }
                // the whole symbols that wait (the room was short)
                let n = drain_symbols(&mut tx, &mut buf, cfg.qam.bits_per_symbol());
                out.extend_from_slice(&buf[..n]);
            }
            Step::Idle(n) => {
                let p = tx.process(&[], &mut buf[..*n]).unwrap();
                assert_eq!(p.produced, n / sps * sps);
                out.extend_from_slice(&buf[..p.produced]);
            }
        }
    }
    out
}

/// Writes the whole symbols that wait in the composite without taking idle bits: an idle call
/// with room for exactly those symbols.
fn drain_symbols(tx: &mut QamFrameEncodeBlock<VecStorage>, buf: &mut [C32], bps: usize) -> usize {
    let sps = tx.config().qam.samples_per_symbol;
    let n = tx.waiting() / bps * sps;
    tx.process(&[], &mut buf[..n]).unwrap().produced
}

#[test]
fn qam_frame_encode_equals_the_pair() {
    let mut plans = Pcg32::new(851, 11);
    for (order, sps, idle, whitening, scrambler) in [
        (16, 8, FrameIdle::Pn9, Whitening::None, Scrambler::Off),
        (64, 4, FrameIdle::Pn9, Whitening::Pn9, Scrambler::Off),
        (16, 3, FrameIdle::Zero, Whitening::None, Scrambler::Off),
        (64, 5, FrameIdle::Preamble, Whitening::None, Scrambler::Off),
        (
            16,
            8,
            FrameIdle::Pn9,
            Whitening::None,
            Scrambler::Multiplicative,
        ),
        (
            64,
            5,
            FrameIdle::Preamble,
            Whitening::Pn9,
            Scrambler::Multiplicative,
        ),
        (
            256,
            4,
            FrameIdle::Zero,
            Whitening::None,
            Scrambler::Multiplicative,
        ),
    ] {
        let cfg = QamFrameEncodeConfig {
            scrambler,
            frame: FrameEncodeConfig {
                preamble_bytes: 3,
                idle,
                whitening,
            },
            qam: QamModConfig {
                constellation: c_of(order),
                samples_per_symbol: sps,
                ..QamModConfig::default()
            },
            ..QamFrameEncodeConfig::default()
        };
        let steps = script(u64::from(order) + sps as u64);
        let want = pair(&cfg, &steps);
        assert!(want.len() > 1000);
        let got = composite(&cfg, &steps, None);
        assert!(
            got.len() == want.len()
                && got
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.re.to_bits() == b.re.to_bits()
                        && a.im.to_bits() == b.im.to_bits()),
            "{order} {sps}: whole"
        );
        for _ in 0..20 {
            let got = composite(&cfg, &steps, Some(&mut plans));
            assert_eq!(got.len(), want.len(), "{order} {sps}: a cut plan");
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.re.to_bits() == b.re.to_bits()
                        && a.im.to_bits() == b.im.to_bits()),
                "{order} {sps}: a cut plan"
            );
        }
    }
}

#[test]
fn the_flat_parameters_go_through_the_param_maps() {
    let rate = Rate::hz(4800).unwrap();
    let mut cfg = QamFrameEncodeConfig::default();
    for (name, value) in [
        ("preamble_bytes", ParamValue::I64(6)),
        ("idle", ParamValue::Choice(2)),
        ("whitening", ParamValue::Choice(1)),
        ("constellation", ParamValue::Choice(4)),
        ("samples_per_symbol", ParamValue::I64(5)),
        ("rolloff", ParamValue::F64(0.25)),
        ("span", ParamValue::I64(8)),
        ("scrambler", ParamValue::Choice(1)),
        ("polynomial", ParamValue::Choice(3)),
    ] {
        assert!(QAM_FRAME_ENCODE_PARAMS.path(name).is_some());
        cfg.set(name, value).unwrap();
        assert_eq!(cfg.get(name).unwrap(), value, "{name}");
    }
    assert_eq!(
        cfg.set("rotations", ParamValue::Choice(0)),
        Err(Error::UnknownParameter)
    );
    let mut tx = QamFrameEncodeBlock::new(&cfg, rate, &mut VecStorage).unwrap();
    assert_eq!(tx.config(), cfg);
    for &(name, _) in QAM_FRAME_ENCODE_PARAMS.entries() {
        assert_eq!(tx.param(name).unwrap(), cfg.get(name).unwrap(), "{name}");
        assert_eq!(
            tx.set_param(name, cfg.get(name).unwrap()),
            Err(Error::ReadOnlyParameter)
        );
    }
    assert_eq!(tx.param("frame_timeout"), Err(Error::UnknownParameter));

    let mut cfg = QamFrameDecodeConfig::default();
    for (name, value) in [
        ("constellation", ParamValue::Choice(4)),
        ("symbol_rate_hz", ParamValue::F64(1200.0)),
        ("rolloff", ParamValue::F64(0.25)),
        ("span", ParamValue::I64(8)),
        ("equalizer_taps", ParamValue::I64(15)),
        ("sync_bw", ParamValue::F64(0.002)),
        ("carrier_bw", ParamValue::F64(0.003)),
        ("max_sync_errors", ParamValue::I64(2)),
        ("emit_bad", ParamValue::Bool(true)),
        ("whitening", ParamValue::Choice(1)),
        ("frame_timeout", ParamValue::I64(8192)),
        ("scrambler", ParamValue::Choice(1)),
        ("polynomial", ParamValue::Choice(2)),
    ] {
        cfg.set(name, value).unwrap();
        assert_eq!(cfg.get(name).unwrap(), value, "{name}");
    }
    // since M44.1.1 the frame watch is stage 2 of the map (D1805)
    assert_eq!(
        QAM_FRAME_DECODE_PARAMS.path("frame_timeout"),
        Some("2.frame_timeout")
    );
    assert_eq!(
        cfg.set("rotations", ParamValue::Choice(0)),
        Err(Error::UnknownParameter)
    );
    assert_eq!(
        cfg.set("bits_per_symbol", ParamValue::I64(4)),
        Err(Error::UnknownParameter)
    );
    assert!(matches!(
        cfg.set("frame_timeout", ParamValue::I64(-1)),
        Err(Error::OutOfRange { .. })
    ));
    // `constellation` reaches the demodulator and the decoder (M44.1.1, D1824) and the
    // descrambler (M44.2, D1531)
    assert_eq!(
        QAM_FRAME_DECODE_PARAMS
            .paths("constellation")
            .collect::<Vec<_>>(),
        ["0.constellation", "1.constellation", "3.constellation"]
    );
    assert_eq!(
        cfg.descramble().get("constellation"),
        Ok(ParamValue::Choice(4))
    );
    assert_eq!(cfg.frame.get("constellation"), Ok(ParamValue::Choice(4)));
    assert_eq!(cfg.decoder().bits_per_symbol(), 6);
    // a value the demodulator refuses reaches neither (all or none)
    assert!(cfg.set("constellation", ParamValue::Choice(2)).is_err());
    assert_eq!(cfg.frame.get("constellation"), Ok(ParamValue::Choice(4)));
    let rx = QamFrameDecodeBlock::new(&cfg, rate, &mut VecStorage).unwrap();
    // `rotations` of the decoder is set by the composite, its constellation is the demodulator's
    let got = rx.config();
    assert_eq!(
        (got.demod, got.decoder(), got.frame_timeout),
        (cfg.demod, cfg.decoder(), cfg.frame_timeout)
    );
    assert_eq!(
        (got.scrambler, got.descramble()),
        (cfg.scrambler, cfg.descramble())
    );
    assert!(rx.descrambler().is_none());
    for name in [
        "constellation",
        "equalizer_taps",
        "max_sync_errors",
        "whitening",
        "frame_timeout",
        "scrambler",
        "polynomial",
    ] {
        assert_eq!(rx.param(name).unwrap(), cfg.get(name).unwrap(), "{name}");
    }
}

#[test]
fn the_frame_watch_follows_the_frames() {
    let mut w = FrameWatch::new(1000);
    assert_eq!(
        (w.timeout(), w.expected(), w.deadline()),
        (1000, false, None)
    );
    // nothing is expected before the first frame with CRC_OK
    w.frame_ok(500);
    assert_eq!((w.expected(), w.deadline()), (true, Some(1500)));
    w.frame_ok(900);
    w.frame_ok(700); // decoded late: the deadline stays
    assert_eq!(w.deadline(), Some(1900));
    // a frame that ends after the timeout ran out does not move it: the restart follows
    w.frame_ok(1950);
    assert_eq!(w.deadline(), Some(1900));
    w.restarted(2156);
    assert_eq!((w.expected(), w.deadline(), w.restarts()), (false, None, 1));
    // frames that end before the restart do not count
    w.frame_ok(2100);
    assert!(!w.expected());
    w.frame_ok(3000);
    assert_eq!(w.deadline(), Some(4000));
    w.reset();
    assert_eq!((w.expected(), w.restarts()), (false, 0));
    // timeout 0: the watch is off
    let mut off = FrameWatch::new(0);
    off.frame_ok(10);
    assert_eq!(off.deadline(), None);
}

/// The constellation of a numeric order of the tables of this file (2, 4, 8, 16, 64 or 256).
fn c_of(order: u32) -> SymbolMapConstellation {
    match order {
        2 => SymbolMapConstellation::Bpsk,
        4 => SymbolMapConstellation::Qpsk,
        8 => SymbolMapConstellation::Psk8,
        16 => SymbolMapConstellation::Qam16,
        64 => SymbolMapConstellation::Qam64,
        256 => SymbolMapConstellation::Qam256,
        other => unreachable!("no constellation of the order {other}"),
    }
}

/// D1537 (review of M44.2): the default `frame_timeout` is four checks of the demodulator of the
/// constellation (`qam_frame_timeout`), derived in the block; a set value wins, and the
/// configuration of the block keeps the default unset. The same for `sync_bw` (D1527) and the
/// polynomial, the one field of the descrambler stage (its constellation is the demodulator's).
#[test]
fn frame_timeout_and_sync_bw_follow_the_constellation() {
    let rate = Rate::hz(200_000).unwrap();
    for (c, timeout) in [
        (SymbolMapConstellation::Qpsk, 16_384),
        (SymbolMapConstellation::Qam16, 16_384),
        (SymbolMapConstellation::Qam64, 16_384),
        (SymbolMapConstellation::Qam256, 49_152),
        (SymbolMapConstellation::Qam1024, 81_920),
    ] {
        let mut cfg = QamFrameDecodeConfig::default();
        cfg.demod.symbol_rate_hz = 25_000.0;
        cfg.demod.constellation = c;
        assert_eq!(cfg.frame_timeout(), timeout, "{c:?}");
        assert_eq!(sdrk_blocks::qam_frame_timeout(c), timeout, "{c:?}");
        assert_eq!(timeout, 4 * sdrk_blocks::qam_acquisition_check(c), "{c:?}");
        let rx = QamFrameDecodeBlock::new(&cfg, rate, &mut VecStorage).unwrap();
        // The configuration as built (the decoder's `rotations` are `four`, set by the composite).
        let same = |a: &QamFrameDecodeConfig, b: &QamFrameDecodeConfig| {
            (
                a.demod,
                a.decoder(),
                a.frame_timeout,
                a.scrambler,
                a.polynomial,
            ) == (
                b.demod,
                b.decoder(),
                b.frame_timeout,
                b.scrambler,
                b.polynomial,
            )
        };
        assert!(same(&rx.config(), &cfg), "{c:?}");
        assert_eq!(rx.config().frame_timeout, None);
        assert_eq!(rx.config().demod.sync_bw, None);
        assert_eq!(
            rx.param("frame_timeout"),
            Ok(ParamValue::I64(timeout as i64)),
            "{c:?}"
        );
        assert_eq!(
            rx.param("sync_bw"),
            Ok(ParamValue::F64(sdrk_blocks::qam_sync_bw(c))),
            "{c:?}"
        );
        // A rebuild from the configuration with another constellation takes its defaults.
        let mut next = rx.config();
        next.demod.constellation = SymbolMapConstellation::Qam1024;
        assert_eq!(next.frame_timeout(), 81_920);
        assert_eq!(next.demod.sync_bw(), 0.002);
        assert_eq!(
            next.descramble().constellation,
            SymbolMapConstellation::Qam1024
        );
        // Set values stay.
        let set = QamFrameDecodeConfig {
            frame_timeout: Some(0),
            ..cfg
        };
        let mut set = set;
        set.demod.sync_bw = Some(0.004);
        let rx = QamFrameDecodeBlock::new(&set, rate, &mut VecStorage).unwrap();
        assert!(same(&rx.config(), &set), "{c:?}");
        assert_eq!(rx.param("frame_timeout"), Ok(ParamValue::I64(0)));
    }
    // The transmitter keeps only the polynomial; its constellation is the modulator's.
    let mut tx = QamFrameEncodeConfig::default();
    tx.qam.samples_per_symbol = 4;
    tx.qam.constellation = SymbolMapConstellation::Qam256;
    assert_eq!(tx.scramble().constellation, SymbolMapConstellation::Qam256);
    let b = QamFrameEncodeBlock::new(&tx, Rate::hz(9600).unwrap(), &mut VecStorage).unwrap();
    assert_eq!(b.config(), tx);
}
