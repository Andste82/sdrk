//! The blocks `DifferentialDemodBlock`, `DifferentialDemodLanesBlock` and `MovingSumBlock`, and the
//! composite `OfdmDemodBlock`.
//!
//! - Construction: every rejected parameter, exact storage.
//! - `differential_demod` against the formula, on a stream and per lane, with reference steps and
//!   their tags; `moving_sum` against the kernel; 20 chunk plans each (seed 937).
//! - `ofdm_demod` equals the chain of its building blocks bit for bit, with its packets, for 20
//!   chunk plans with random room on both outputs; `frame_start` and `window_offset` while it runs;
//!   the index mapping.
//! - `min_input` against the longest wait, fed sample by sample.
//! - Extremes: empty input, silence, full scale, NaN and infinity.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::large_stack_frames,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

mod common;
#[path = "common/dab.rs"]
mod dab;

use common::{VecStorage, check_block, check_exact_storage, rate, same_bits, twenty_plans};
use sdrk_blocks::{
    BitOrder, Block, CarrierRange, DifferentialDemodBlock, DifferentialDemodConfig,
    DifferentialDemodLanesBlock, Error, FftBlock, FftConfig, FftScaling, FrameSegment, LanesMut,
    LanesRef, MovingSumBlock, MovingSumConfig, MovingSumOutput, OfdmDemodBlock, OfdmDemodConfig,
    OfdmEqualize, Packet, ParamValue, Permutation, SubcarrierDemapBlock, SubcarrierDemapConfig,
    SymbolDemapBlock, SymbolDemapConfig, SymbolDemapConstellation, ToLanesBlock, ToLanesConfig,
};
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumState};
use sdrk_kernels::{C32, Rate, RatioKind, Sdrk};
use sdrk_testkit::Pcg32;

const SEED: u64 = 937;
const START: u32 = 0x8000_0000;

fn noise(n: usize, seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 3);
    (0..n)
        .map(|_| C32::new(rng.normal() as f32 * 0.5, rng.normal() as f32 * 0.5))
        .collect()
}

fn keep(len: u32) -> FrameSegment {
    FrameSegment { len, keep: true }
}

fn drop(len: u32) -> FrameSegment {
    FrameSegment { len, keep: false }
}

/// `x conj(p)`, the four products first.
fn product(x: C32, p: C32) -> C32 {
    C32::new(x.re * p.re + x.im * p.im, x.im * p.re - x.re * p.im)
}

fn name_of<T>(r: Result<T, Error>) -> &'static str {
    match r.err() {
        Some(Error::InvalidParameter { name, .. } | Error::OutOfRange { name, .. }) => name,
        other => panic!("{other:?}"),
    }
}

#[test]
fn differential_demod_on_a_stream_is_the_formula() {
    let x = noise(6000, SEED);
    for lag in [1usize, 7, 2048] {
        let cfg = DifferentialDemodConfig {
            lag,
            ..DifferentialDemodConfig::default()
        };
        let want: Vec<C32> = (0..x.len())
            .map(|n| product(x[n], n.checked_sub(lag).map_or(C32::default(), |i| x[i])))
            .collect();
        let make = || DifferentialDemodBlock::new(&cfg, &mut VecStorage).unwrap();
        check_block(&want, &x, SEED, make, &format!("lag {lag}"));
        let mut block = make();
        assert_eq!(block.param("lag").unwrap(), ParamValue::I64(lag as i64));
        assert_eq!(
            block.set_param("lag", ParamValue::I64(2)),
            Err(Error::ReadOnlyParameter)
        );
        assert_eq!(block.map_index(12_345), 12_345);
        common::run_block(&mut block, &x[..3000], None);
        block.reset();
        same_bits(&want, &common::run_block(&mut block, &x, None), "reset");
        let bytes = DifferentialDemodBlock::<VecStorage>::storage_bytes(&cfg).unwrap();
        assert_eq!(bytes, lag * 8);
        check_exact_storage(bytes, |arena| {
            DifferentialDemodBlock::new(&cfg, arena).map(|_| ())
        });
    }
}

#[test]
fn differential_demod_rejects_what_it_cannot_do() {
    let good = DifferentialDemodConfig::default();
    for lag in [0, 65_537] {
        let cfg = DifferentialDemodConfig { lag, ..good };
        assert_eq!(
            name_of(DifferentialDemodBlock::new(&cfg, &mut VecStorage)),
            "lag"
        );
        assert_eq!(
            name_of(DifferentialDemodLanesBlock::new(&cfg, 4, &mut VecStorage)),
            "lag"
        );
    }
    let frames = DifferentialDemodConfig {
        reset_on_frame: true,
        ..good
    };
    // A stream has no frame-start bit.
    assert_eq!(
        name_of(DifferentialDemodBlock::new(&frames, &mut VecStorage)),
        "reset_on_frame"
    );
    assert_eq!(
        name_of(DifferentialDemodBlock::<VecStorage>::storage_bytes(&frames)),
        "reset_on_frame"
    );
    for width in [0, 65_537] {
        assert_eq!(
            name_of(DifferentialDemodLanesBlock::new(
                &good,
                width,
                &mut VecStorage
            )),
            "width"
        );
    }
    let mut block = DifferentialDemodLanesBlock::new(&good, 4, &mut VecStorage).unwrap();
    let x = noise(8, SEED);
    let (mut data, mut tags) = ([C32::default(); 8], [0; 2]);
    // Another width on either side.
    let narrow = LanesRef::new(&x, &[0; 4], 2).unwrap();
    let out = LanesMut::new(&mut data, &mut tags, 4).unwrap();
    assert!(matches!(block.process(narrow, out), Err(Error::Core(_))));
    let input = LanesRef::new(&x, &[0; 2], 4).unwrap();
    let out = LanesMut::new(&mut data, &mut tags[..1], 8).unwrap();
    assert!(matches!(block.process(input, out), Err(Error::Core(_))));
}

/// Runs the lane form with `chunks` steps per call and `room` steps of output.
fn differential(
    block: &mut DifferentialDemodLanesBlock<VecStorage>,
    x: &[C32],
    tags: &[u32],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn FnMut() -> usize,
) -> (Vec<C32>, Vec<u32>) {
    let width = block.width();
    let (mut out, mut out_tags) = (Vec::new(), Vec::new());
    let mut buf = vec![C32::default(); 64 * width];
    let mut tag_buf = [0; 64];
    let mut at = 0;
    while at < tags.len() {
        let end = (at + chunks.next().unwrap()).min(tags.len());
        while at < end {
            let steps = room();
            let input = LanesRef::new(&x[at * width..end * width], &tags[at..end], width).unwrap();
            let view =
                LanesMut::new(&mut buf[..steps * width], &mut tag_buf[..steps], width).unwrap();
            let p = block.process(input, view).unwrap();
            out.extend_from_slice(&buf[..p.produced * width]);
            out_tags.extend_from_slice(&tag_buf[..p.produced]);
            at += p.consumed;
        }
    }
    (out, out_tags)
}

#[test]
fn differential_demod_takes_the_first_step_of_a_frame_as_the_reference() {
    // Two steps before the first frame, frames of five, one of a reference alone, one cut short.
    let mut tags = vec![3, 4];
    for len in [5u32, 5, 1, 3, 5, 5] {
        tags.extend((0..len).map(|i| if i == 0 { START } else { i }));
    }
    for (width, lag) in [(6usize, 1usize), (3, 2), (1, 1)] {
        let x = noise(tags.len() * width, SEED + 1);
        let at = |t: usize, k: usize| x[t * width + k];
        for reset_on_frame in [false, true] {
            let cfg = DifferentialDemodConfig {
                lag,
                reset_on_frame,
            };
            let (mut want, mut want_tags) = (Vec::new(), Vec::new());
            let mut first = false;
            for (t, &tag) in tags.iter().enumerate() {
                if reset_on_frame && tag & START != 0 {
                    first = true;
                    continue;
                }
                want_tags.push(if first { START | tag } else { tag });
                first = false;
                want.extend((0..width).map(|k| {
                    let p = t.checked_sub(lag).map_or(C32::default(), |r| at(r, k));
                    product(at(t, k), p)
                }));
            }
            let what = format!("{cfg:?} {width}");
            let make = || DifferentialDemodLanesBlock::new(&cfg, width, &mut VecStorage).unwrap();
            let mut block = make();
            let kind = if reset_on_frame {
                RatioKind::Variable
            } else {
                RatioKind::Constant
            };
            assert_eq!(block.timing().kind, kind);
            for _ in 0..2 {
                let got = differential(
                    &mut block,
                    &x,
                    &tags,
                    &mut std::iter::repeat(100),
                    &mut || 64,
                );
                same_bits(&want, &got.0, &what);
                same_bits(&want_tags, &got.1, &what);
                assert_eq!(block.map_index(tags.len() as u64), want_tags.len() as u64);
                block.reset();
            }
            for (k, plan) in twenty_plans(SEED).into_iter().enumerate() {
                let mut rng = Pcg32::new(SEED + k as u64, 9);
                let got = differential(&mut make(), &x, &tags, &mut plan.sizes(), &mut || {
                    rng.below(4) as usize
                });
                same_bits(&want, &got.0, &format!("{what} {plan:?}"));
                same_bits(&want_tags, &got.1, &format!("{what} {plan:?} tags"));
            }
            let bytes =
                DifferentialDemodLanesBlock::<VecStorage>::storage_bytes(&cfg, width).unwrap();
            check_exact_storage(bytes, |arena| {
                DifferentialDemodLanesBlock::new(&cfg, width, arena).map(|_| ())
            });
        }
    }
}

#[test]
fn moving_sum_is_the_kernel_at_every_chunk_size() {
    let x = noise(5000, SEED + 2);
    let re: Vec<f32> = x.iter().map(|v| v.re).collect();
    for (length, output, decimation) in [
        (1usize, MovingSumOutput::Sum, 1usize),
        (504, MovingSumOutput::Sum, 1),
        (504, MovingSumOutput::Mean, 5),
        (333, MovingSumOutput::Sum, 504),
    ] {
        let cfg = MovingSumConfig {
            length,
            output,
            decimation,
        };
        let what = format!("{cfg:?}");
        let n = x.len() / decimation;
        let mut want = vec![C32::default(); n];
        let state = |storage| MovingSumState::new(length, output, decimation, storage);
        Sdrk.moving_sum(
            &mut state(vec![C32::default(); length]).unwrap(),
            &x,
            &mut want,
        )
        .unwrap();
        let make = || MovingSumBlock::<C32, _>::new(&cfg, &mut VecStorage).unwrap();
        check_block(&want, &x, SEED + 3, make, &what);
        let mut want_re = vec![0.0f32; n];
        Sdrk.moving_sum(
            &mut MovingSumState::new(length, output, decimation, vec![0.0; length]).unwrap(),
            &re,
            &mut want_re,
        )
        .unwrap();
        let real = || MovingSumBlock::<f32, _>::new(&cfg, &mut VecStorage).unwrap();
        check_block(&want_re, &re, SEED + 4, real, &what);

        let mut block = make();
        assert_eq!(block.config(), cfg);
        // `m` inputs give `map_index(m)` outputs.
        for m in [0, 1, decimation - 1, decimation, decimation + 1, 4999] {
            let mut out = vec![C32::default(); 5000];
            let p = block.process(&x[..m], &mut out).unwrap();
            assert_eq!(p.consumed, m);
            assert_eq!(block.map_index(m as u64), p.produced as u64, "{what} {m}");
            block.reset();
        }
        let fs = rate(1_000_000);
        assert_eq!(
            MovingSumBlock::<C32, VecStorage>::rate_out(&cfg, fs).unwrap(),
            Rate::new(1_000_000, decimation as u64).unwrap()
        );
        assert_eq!(
            block.timing().delay.reduced().as_f64(),
            (length as f64 - 1.0) / 2.0
        );
        check_exact_storage(
            MovingSumBlock::<f32, VecStorage>::storage_bytes(&cfg).unwrap(),
            |arena| MovingSumBlock::<f32, _>::new(&cfg, arena).map(|_| ()),
        );
    }
    let good = MovingSumConfig {
        length: 4,
        ..MovingSumConfig::default()
    };
    for bad in [0, 65_537] {
        let length = MovingSumConfig {
            length: bad,
            ..good
        };
        assert_eq!(name_of(length.validate()), "length");
        let decimation = MovingSumConfig {
            decimation: bad,
            ..good
        };
        assert_eq!(name_of(decimation.validate()), "decimation");
    }
    let mut block = MovingSumBlock::<f32, _>::new(&good, &mut VecStorage).unwrap();
    assert_eq!(
        block.set_param("length", ParamValue::I64(5)),
        Err(Error::ReadOnlyParameter)
    );
    assert_eq!(
        block.set_param("size", ParamValue::I64(5)),
        Err(Error::UnknownParameter)
    );
}

type Tagged = (u64, Vec<u8>);

/// The outputs of a demodulator.
type Soft = (Vec<f32>, Vec<Tagged>);

/// Runs the composite with the chunks of `chunks`, `room` soft bits and packets of output.
fn demod(
    block: &mut OfdmDemodBlock<VecStorage>,
    x: &[C32],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn FnMut() -> (usize, usize),
) -> Soft {
    let (mut bits, mut packets) = (Vec::new(), Vec::new());
    let mut buf = vec![0.0f32; 8192];
    let mut packet_buf = [Packet::default(); 8];
    let mut at = 0;
    while at < x.len() {
        let end = (at + chunks.next().unwrap()).min(x.len());
        while at < end {
            let (n, m) = room();
            let p = block
                .process(&x[at..end], (&mut buf[..n], &mut packet_buf[..m]))
                .unwrap();
            assert!(p.produced <= n && p.consumed <= end - at);
            bits.extend_from_slice(&buf[..p.produced]);
            for p in &packet_buf[..block.produced_packets()] {
                packets.push((p.index, p.data().to_vec()));
            }
            at += p.consumed;
        }
    }
    (bits, packets)
}

fn at_once(block: &mut OfdmDemodBlock<VecStorage>, x: &[C32]) -> Soft {
    demod(
        block,
        x,
        &mut std::iter::repeat(usize::MAX / 2),
        &mut || (8192, 8),
    )
}

/// The building blocks one after the other, each over the whole input.
fn chain(cfg: &OfdmDemodConfig<'_>, x: &[C32]) -> Soft {
    let n = cfg.to_lanes.fft_size;
    let steps = x.len() / cfg.to_lanes.symbol_len() + 1;
    let lanes = |steps: usize| (vec![C32::default(); steps * n], vec![0u32; steps]);
    let (mut a, mut a_tags) = lanes(steps);
    let mut cut = ToLanesBlock::new(&cfg.to_lanes, &mut VecStorage).unwrap();
    let out = LanesMut::new(&mut a, &mut a_tags, n).unwrap();
    let p = cut.process(x, out).unwrap();
    assert_eq!(p.consumed, x.len());
    let steps = p.produced;
    let (mut b, mut b_tags) = lanes(steps);
    FftBlock::new(&cfg.fft, n, &mut VecStorage)
        .unwrap()
        .process(
            LanesRef::new(&a[..steps * n], &a_tags[..steps], n).unwrap(),
            LanesMut::new(&mut b, &mut b_tags, n).unwrap(),
        )
        .unwrap();
    if cfg.equalize == OfdmEqualize::Differential {
        let differential = DifferentialDemodConfig {
            lag: 1,
            reset_on_frame: true,
        };
        let (mut c, mut c_tags) = lanes(steps);
        let steps = DifferentialDemodLanesBlock::new(&differential, n, &mut VecStorage)
            .unwrap()
            .process(
                LanesRef::new(&b, &b_tags, n).unwrap(),
                LanesMut::new(&mut c, &mut c_tags, n).unwrap(),
            )
            .unwrap()
            .produced;
        c.truncate(steps * n);
        c_tags.truncate(steps);
        (b, b_tags) = (c, c_tags);
    }
    let mut gather = SubcarrierDemapBlock::new(&cfg.subcarrier_demap, n, &mut VecStorage).unwrap();
    let mut carriers = vec![C32::default(); b_tags.len() * gather.carriers()];
    let mut packets = vec![Packet::default(); b_tags.len()];
    let p = gather
        .process(
            LanesRef::new(&b, &b_tags, n).unwrap(),
            (&mut carriers, &mut packets),
        )
        .unwrap();
    assert_eq!(p.produced, carriers.len());
    let bits = cfg.symbol_demap.constellation.bits_per_symbol();
    let mut soft = vec![0.0; carriers.len() * bits];
    let mut demap =
        SymbolDemapBlock::<C32, _>::new(&cfg.symbol_demap, rate(1000), &mut VecStorage).unwrap();
    let p = demap.process(&carriers, &mut soft).unwrap();
    assert_eq!(p.produced, soft.len());
    let packets = packets[..gather.produced_packets()]
        .iter()
        .map(|p| (p.index * bits as u64, p.data().to_vec()))
        .collect();
    (soft, packets)
}

const ACTIVE: [CarrierRange; 1] = [CarrierRange {
    first: -24,
    last: 24,
}];

/// 64 lanes, 48 carriers, with and without a frame and an equalisation.
fn configs(frame: &[FrameSegment]) -> [OfdmDemodConfig<'_>; 5] {
    let qpsk = OfdmDemodConfig {
        to_lanes: ToLanesConfig {
            fft_size: 64,
            guard_len: 16,
            frame,
            ..ToLanesConfig::default()
        },
        subcarrier_demap: SubcarrierDemapConfig {
            active: &ACTIVE,
            ..SubcarrierDemapConfig::default()
        },
        symbol_demap: SymbolDemapConfig {
            constellation: SymbolDemapConstellation::Qpsk,
            ..SymbolDemapConfig::default()
        },
        ..OfdmDemodConfig::default()
    };
    let planar = SymbolDemapConfig {
        bit_order: BitOrder::Planar,
        planar_block: 24,
        invert: true,
        scale: 0.3,
        ..qpsk.symbol_demap
    };
    [
        qpsk,
        OfdmDemodConfig {
            symbol_demap: planar,
            fft: FftConfig {
                scale: FftScaling::Unitary,
                ..FftConfig::default()
            },
            ..qpsk
        },
        OfdmDemodConfig {
            to_lanes: ToLanesConfig {
                frame: &[],
                frame_start: 77,
                window_offset: -5,
                ..qpsk.to_lanes
            },
            symbol_demap: planar,
            ..qpsk
        },
        OfdmDemodConfig {
            equalize: OfdmEqualize::None,
            symbol_demap: SymbolDemapConfig {
                constellation: SymbolDemapConstellation::Psk8,
                ..qpsk.symbol_demap
            },
            ..qpsk
        },
        OfdmDemodConfig {
            equalize: OfdmEqualize::None,
            to_lanes: ToLanesConfig {
                frame: &[],
                ..qpsk.to_lanes
            },
            ..qpsk
        },
    ]
}

#[test]
fn ofdm_demod_is_the_chain_of_its_building_blocks() {
    let frame = [drop(75), keep(80), keep(80), drop(9), keep(80)];
    let x = noise(12_000, SEED + 5);
    for (c, cfg) in configs(&frame).iter().enumerate() {
        let make = || OfdmDemodBlock::new(cfg, rate(48_000), &mut VecStorage).unwrap();
        let want = chain(cfg, &x);
        assert!(want.0.len() > 5000, "{}", want.0.len());
        let mut block = make();
        for round in 0..2 {
            let got = at_once(&mut block, &x);
            same_bits(&want.0, &got.0, &format!("config {c} round {round}"));
            assert_eq!(want.1, got.1, "config {c} round {round}");
            assert_eq!(block.map_index(x.len() as u64), want.0.len() as u64);
            block.reset();
        }
        for (k, plan) in twenty_plans(SEED + 6).into_iter().enumerate() {
            let mut rng = Pcg32::new(SEED + k as u64, 10);
            let got = demod(&mut make(), &x, &mut plan.sizes(), &mut || {
                (rng.below(200) as usize, rng.below(3) as usize)
            });
            same_bits(&want.0, &got.0, &format!("config {c} {plan:?}"));
            assert_eq!(want.1, got.1, "config {c} {plan:?}");
        }
        // The packets begin a frame: at the first symbol with bits, in soft bits.
        let bits = 48 * cfg.symbol_demap.constellation.bits_per_symbol() as u64;
        let per_frame = match (cfg.to_lanes.frame.is_empty(), cfg.equalize) {
            (true, _) => 1,
            (false, OfdmEqualize::Differential) => 2,
            (false, _) => 3,
        };
        for (i, p) in want.1.iter().enumerate() {
            assert_eq!(p.0, i as u64 * per_frame * bits, "config {c}");
        }
        // Over whole frames the rate is exact.
        let len = cfg.to_lanes.frame.iter().map(|s| u64::from(s.len)).sum();
        let len = if len == 0 { 80 } else { len };
        assert_eq!(
            OfdmDemodBlock::<VecStorage>::rate_out(cfg, rate(1)).unwrap(),
            Rate::new(per_frame * bits, len).unwrap()
        );
        assert_eq!(
            block.timing().ratio,
            sdrk_kernels::Ratio::new(per_frame * bits, len).unwrap()
        );
        let bytes = OfdmDemodBlock::<VecStorage>::storage_bytes(cfg).unwrap();
        check_exact_storage(bytes, |arena| {
            OfdmDemodBlock::new(cfg, rate(48_000), arena).map(|_| ())
        });
    }
}

/// A reset takes back that the last step was a reference, and clears the past.
#[test]
fn a_reset_behind_a_reference_step_starts_no_frame() {
    let cfg = DifferentialDemodConfig {
        reset_on_frame: true,
        ..DifferentialDemodConfig::default()
    };
    let x = noise(8, SEED + 20);
    let mut block = DifferentialDemodLanesBlock::new(&cfg, 4, &mut VecStorage).unwrap();
    let one = |block: &mut _, x: &[C32], tag: u32| {
        differential(block, x, &[tag], &mut std::iter::repeat(1), &mut || 1)
    };
    assert_eq!(one(&mut block, &x[..4], START), (vec![], vec![]));
    block.reset();
    let (data, tags) = one(&mut block, &x[4..], 1);
    assert_eq!(tags, [1]);
    assert!(data.iter().all(|v| v.re == 0.0 && v.im == 0.0), "{data:?}");
}

/// With the length of a frame the mapping counts the reference steps to come, and the position
/// of an output is its step, before and behind frames that are cut short.
#[test]
fn differential_demod_with_a_frame_maps_the_steps_to_come() {
    let cfg = DifferentialDemodConfig {
        reset_on_frame: true,
        ..DifferentialDemodConfig::default()
    };
    let make = || {
        DifferentialDemodLanesBlock::new(&cfg, 1, &mut VecStorage)
            .unwrap()
            .with_frame(5)
            .unwrap()
    };
    let position = |n: usize| sdrk_kernels::Delay::new(n as u64, 1).unwrap();
    // The third frame is cut short: its rest is not known before.
    let tags: Vec<u32> = [5u32, 5, 3, 5, 5, 5]
        .iter()
        .flat_map(|&len| (0..len).map(|i| if i == 0 { START } else { i }))
        .collect();
    let mut block = make();
    assert_eq!(
        block.timing().ratio,
        sdrk_kernels::Ratio::new(4, 5).unwrap()
    );
    let x = noise(tags.len(), SEED + 21);
    let mut done = 0u64;
    for at in 0..tags.len() {
        // As far as no frame ends early.
        let known = match at {
            0..=12 => 13,
            13 => 14,
            _ => tags.len(),
        };
        let mut m = done;
        for (n, tag) in tags.iter().enumerate().take(known).skip(at) {
            assert_eq!(block.map_index(n as u64), m, "step {n} at {at}");
            if tag & START == 0 {
                assert_eq!(block.input_position(m).unwrap(), position(n), "at {at}");
                m += 1;
            }
        }
        let mut chunks = std::iter::repeat(1);
        let step = differential(
            &mut block,
            &x[at..=at],
            &tags[at..=at],
            &mut chunks,
            &mut || 1,
        );
        done += step.1.len() as u64;
    }
    assert_eq!(done, 22);
    let one = DifferentialDemodLanesBlock::new(&cfg, 1, &mut VecStorage).unwrap();
    assert_eq!(name_of(one.with_frame(1)), "reset_on_frame");
}

/// `min_input` is the longest wait between two outputs, no less and no more.
#[test]
fn min_input_is_the_longest_wait_for_a_symbol() {
    let two_runs = [drop(75), keep(80), drop(30), keep(80), drop(9), keep(80)];
    let last = [keep(80), keep(80), drop(200)];
    let dab = dab::ofdm_demod();
    let [a, _, no_frame, plain, _] = configs(&two_runs);
    let [b, ..] = configs(&last);
    for (cfg, want) in [
        (a, 75 + 80 + 30 + 80),
        (b, 200 + 80 + 80),
        (no_frame, 80),
        (plain, 75 + 80),
        (dab, 2656 + 2 * 2552),
    ] {
        let mut block = OfdmDemodBlock::new(&cfg, rate(48_000), &mut VecStorage).unwrap();
        assert_eq!(block.min_input(), want);
        let period: u32 = cfg.to_lanes.frame.iter().map(|s| s.len).sum();
        let x = noise(500 + 3 * period as usize, SEED + 22);
        // From the end of the first symbol on, behind `frame_start`.
        let (mut last, mut longest) = (None, 0);
        for (n, v) in x.iter().enumerate() {
            if !at_once(&mut block, std::slice::from_ref(v)).0.is_empty() {
                longest = longest.max(last.map_or(0, |l| n - l));
                last = Some(n);
            }
        }
        assert_eq!(longest, want);
    }
}

/// `map_index(n)` is the first soft bit that is computed from sample `n` or a later one.
#[test]
fn the_index_mapping_of_ofdm_demod_leaves_the_reference_symbols_out() {
    let frame = [drop(75), keep(80), keep(80), drop(9), keep(80)];
    let x = noise(1000, SEED + 7);
    for cfg in &configs(&frame) {
        let mut block = OfdmDemodBlock::new(cfg, rate(48_000), &mut VecStorage).unwrap();
        let mut whole = 0;
        // The end of the window of a symbol that starts at sample 0.
        let window_end = 80 + cfg.to_lanes.window_offset;
        // One sample: `map_index` before it, `input_position` at the first and the middle bit.
        let feed = |block: &mut OfdmDemodBlock<VecStorage>, whole: &mut u64, n, v| {
            assert_eq!(block.map_index(n), *whole, "{n}");
            let start = block.input_position(*whole).unwrap().as_f64();
            let written = at_once(block, std::slice::from_ref(v)).0.len() as u64;
            if written > 0 {
                assert_eq!(start as i64 + window_end, n as i64 + 1);
                let middle = block.input_position(*whole + written / 2).unwrap();
                assert_eq!(middle.as_f64(), start + 40.0);
            }
            *whole += written;
        };
        for (n, v) in x.iter().enumerate() {
            feed(&mut block, &mut whole, n as u64, v);
        }
        assert!(whole > 0);
        // A write in the middle of a symbol: the mapping goes on from the bits before it.
        block
            .set_param("frame_start", ParamValue::I64(1100))
            .unwrap();
        assert_eq!(block.map_index(1000), whole);
        for (n, v) in x.iter().enumerate() {
            feed(&mut block, &mut whole, 1000 + n as u64, v);
        }
    }
}

#[test]
fn ofdm_demod_takes_the_runtime_parameters_of_its_building_blocks() {
    let frame = [drop(75), keep(80), keep(80), drop(9), keep(80)];
    let cfg = configs(&frame)[0];
    let x = noise(3000, SEED + 8);
    let make = |cfg: &OfdmDemodConfig<'_>| {
        OfdmDemodBlock::new(cfg, rate(48_000), &mut VecStorage).unwrap()
    };
    // Written before the first sample: as if built so.
    let mut block = make(&cfg);
    block
        .set_param("window_offset", ParamValue::I64(-16))
        .unwrap();
    block
        .set_param("frame_start", ParamValue::I64(123))
        .unwrap();
    block.set_param("soft_scale", ParamValue::F64(2.0)).unwrap();
    let mut other = cfg;
    other.to_lanes.window_offset = -16;
    other.to_lanes.frame_start = 123;
    other.symbol_demap.scale = 2.0;
    assert_eq!(at_once(&mut block, &x), chain(&other, &x));
    assert_eq!(block.param("frame_start").unwrap(), ParamValue::I64(123));
    assert_eq!(block.param("soft_scale").unwrap(), ParamValue::F64(2.0));

    // While it runs: the frame begins again, with its reference symbol and its packet.
    let mut block = make(&cfg);
    let before = at_once(&mut block, &x[..700]);
    assert_eq!(block.position(), 700);
    assert!(matches!(
        block.set_param("frame_start", ParamValue::I64(699)),
        Err(Error::OutOfRange {
            name: "frame_start",
            ..
        })
    ));
    block
        .set_param("frame_start", ParamValue::I64(1001))
        .unwrap();
    let after = at_once(&mut block, &x[700..]);
    let fresh = chain(&cfg, &x[1001..]);
    same_bits(&fresh.0, &after.0, "after frame_start");
    let shifted: Vec<Tagged> = fresh
        .1
        .into_iter()
        .map(|(i, d)| (i + before.0.len() as u64, d))
        .collect();
    assert_eq!(after.1, shifted);

    for name in ["fft_size", "equalize", "constellation", "invert"] {
        let value = block.param(name).unwrap();
        assert_eq!(
            block.set_param(name, value),
            Err(Error::ReadOnlyParameter),
            "{name}"
        );
    }
    for name in ["frame", "active", "permutation"] {
        assert_eq!(block.param(name), Err(Error::WrongParamType), "{name}");
    }
    // The names of the building blocks that the composite renames or fixes.
    for name in ["scale", "output", "shift", "lag", "0.fft_size"] {
        assert_eq!(block.param(name), Err(Error::UnknownParameter), "{name}");
    }
}

#[test]
fn ofdm_demod_rejects_parts_that_do_not_fit() {
    let frame = [drop(75), keep(80), keep(80)];
    let good = configs(&frame)[1];
    assert_eq!(good.validate(), Ok(()));
    let real = SymbolDemapConstellation::Real;
    let one = [drop(75), keep(80)];
    let cases: [(OfdmDemodConfig<'_>, &str); 7] = [
        (OfdmDemodConfig::default(), "fft_size"),
        (
            OfdmDemodConfig {
                to_lanes: ToLanesConfig {
                    window_offset: -17,
                    ..good.to_lanes
                },
                ..good
            },
            "window_offset",
        ),
        // The one symbol is the reference: no bits.
        (
            OfdmDemodConfig {
                to_lanes: ToLanesConfig {
                    frame: &one,
                    ..good.to_lanes
                },
                ..good
            },
            "frame",
        ),
        // The width of the interleaver is the fft size.
        (
            OfdmDemodConfig {
                subcarrier_demap: dab::subcarrier_demap(),
                ..good
            },
            "permutation",
        ),
        (
            OfdmDemodConfig {
                subcarrier_demap: SubcarrierDemapConfig {
                    permutation: Permutation::BitReverse,
                    ..good.subcarrier_demap
                },
                ..good
            },
            "permutation",
        ),
        (
            OfdmDemodConfig {
                symbol_demap: SymbolDemapConfig {
                    constellation: real,
                    ..SymbolDemapConfig::default()
                },
                ..good
            },
            "constellation",
        ),
        (
            OfdmDemodConfig {
                symbol_demap: SymbolDemapConfig {
                    planar_block: 36,
                    ..good.symbol_demap
                },
                ..good
            },
            "planar_block",
        ),
    ];
    for (cfg, want) in cases {
        let got = OfdmDemodBlock::new(&cfg, rate(1000), &mut VecStorage);
        assert_eq!(name_of(got), want);
    }
    // The product of two symbols has no levels: QAM only without the differential.
    for constellation in [
        SymbolDemapConstellation::Bpsk,
        SymbolDemapConstellation::Qpsk,
        SymbolDemapConstellation::Psk8,
        SymbolDemapConstellation::Qam16,
        SymbolDemapConstellation::Qam64,
        SymbolDemapConstellation::Qam256,
        SymbolDemapConstellation::Qam1024,
    ] {
        let cfg = OfdmDemodConfig {
            symbol_demap: SymbolDemapConfig {
                constellation,
                ..SymbolDemapConfig::default()
            },
            ..good
        };
        assert_eq!(cfg.equalize, OfdmEqualize::Differential);
        if constellation.is_psk() {
            assert_eq!(cfg.validate(), Ok(()));
        } else {
            let got = OfdmDemodBlock::new(&cfg, rate(1000), &mut VecStorage);
            assert_eq!(name_of(got), "constellation");
            assert!(OfdmDemodBlock::<VecStorage>::storage_bytes(&cfg).is_err());
        }
        let none = OfdmDemodConfig {
            equalize: OfdmEqualize::None,
            ..cfg
        };
        assert_eq!(none.validate(), Ok(()));
    }
    // Without the differential the one symbol of a frame has bits.
    let single = OfdmDemodConfig {
        equalize: OfdmEqualize::None,
        ..cases[2].0
    };
    assert_eq!(single.validate(), Ok(()));
    // The composite fixes the order of the transform and the form of the carriers.
    let mut set = good;
    assert_eq!(
        set.set("soft_scale", ParamValue::F64(0.0)),
        Err(Error::OutOfRange {
            name: "soft_scale",
            min: 1e-9,
            max: 1e9,
            got: 0.0
        })
    );
    assert_eq!(
        set.set("shift", ParamValue::Bool(true)),
        Err(Error::UnknownParameter)
    );
}

#[test]
fn ofdm_demod_of_dab_mode_i_gives_one_packet_per_frame() {
    let cfg = dab::ofdm_demod();
    let fs = rate(2_048_000);
    // 75 symbols of 3072 bits in 96 ms.
    assert_eq!(cfg.rate_out(fs).unwrap(), rate(2_400_000));
    let x = noise(2 * 196_608, SEED + 9);
    let mut block = OfdmDemodBlock::new(&cfg, fs, &mut VecStorage).unwrap();
    let got = at_once(&mut block, &x);
    assert_eq!(got.0.len(), 2 * 75 * 3072);
    let first = vec![1, 0, 0, 0x80];
    assert_eq!(got.1, [(0, first.clone()), (75 * 3072, first)]);
    let want = chain(&cfg, &x);
    same_bits(&want.0, &got.0, "dab");
    assert_eq!(want.1, got.1);
}

#[test]
fn extremes_pass_through() {
    // One NaN or infinity leaves the sums within the window and a segment.
    for bad in [f32::NAN, f32::INFINITY] {
        let cfg = MovingSumConfig {
            length: 50,
            ..MovingSumConfig::default()
        };
        let mut x = vec![1.0f32; 400];
        x[120] = bad;
        let mut block = MovingSumBlock::<f32, _>::new(&cfg, &mut VecStorage).unwrap();
        let out = common::run_block(&mut block, &x, None);
        assert!(out[49..120].iter().all(|v| *v == 50.0));
        assert!(!out[120].is_finite() && !out[169].is_finite());
        // Sample 170 is the first without it; the next segment starts at 200.
        assert!(out[200..].iter().all(|v| *v == 50.0));

        // The differential of a sample touches two outputs.
        let mut x = vec![C32::new(1.0, 0.0); 9];
        x[4].re = bad;
        let cfg = DifferentialDemodConfig::default();
        let mut block = DifferentialDemodBlock::new(&cfg, &mut VecStorage).unwrap();
        let out = common::run_block(&mut block, &x, None);
        for (n, v) in out.iter().enumerate() {
            assert_eq!(v.re.is_finite(), n != 4 && n != 5, "{n}");
        }
    }
    let frame = [drop(75), keep(80), keep(80), keep(80)];
    let cfg = configs(&frame)[0];
    let make = || OfdmDemodBlock::new(&cfg, rate(1000), &mut VecStorage).unwrap();
    // Silence is silence, full scale is finite.
    let quiet = at_once(&mut make(), &[C32::default(); 315]);
    assert_eq!(quiet.0.len(), 2 * 96);
    assert!(quiet.0.iter().all(|v| *v == 0.0));
    let loud = at_once(&mut make(), &[C32::new(1.0, -1.0); 315]);
    assert!(loud.0.iter().all(|v| v.is_finite()));
    // A NaN in the second symbol of a frame is in no bit of the next frame.
    let mut x = noise(630, SEED);
    x[200] = C32::new(f32::NAN, 0.0);
    let got = at_once(&mut make(), &x).0;
    assert!(got[..192].iter().all(|v| v.is_nan()));
    assert!(got[192..].iter().all(|v| v.is_finite()));
    // Nothing in, nothing out.
    let mut block = make();
    let p = block
        .process(&[], (&mut [0.0; 4], &mut [Packet::default(); 1]))
        .unwrap();
    assert_eq!(
        (p.consumed, p.produced, block.produced_packets()),
        (0, 0, 0)
    );
}
