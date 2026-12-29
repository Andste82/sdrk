//! The block `DifferentialModBlock` and the composite `OfdmModBlock`. Their loops with the receive
//! blocks are in `ofdm_mirror_blocks.rs`.
//!
//! - `differential_mod` against the formula with both start steps, frames that start inside a call,
//!   their tags, and the golden cases of the kernel; 20 chunk plans with random output room, 0
//!   included (seed 998); the index mapping with and without a known frame.
//! - `ofdm_mod` equals the chain of its building blocks bit for bit, for 20 chunk plans with random
//!   output room and with the smallest buffers (seed 998); the golden case of DAB transmission mode
//!   I; the index mapping against the samples that change with a bit.
//! - Construction: every rejected parameter, exact storage.
//! - Extremes: empty input, silence, full scale, NaN and infinity, which stay in their lane until
//!   the next frame.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::large_stack_frames,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

mod common;
#[path = "common/dab.rs"]
mod dab;

use common::{VecStorage, check_exact_storage, rate, same_bits, twenty_plans};
use sdrk_blocks::{
    BitOrder, Block, CarrierRange, DifferentialModBlock, DifferentialModConfig, DifferentialStart,
    Error, FftScaling, FrameSegment, FromLanesBlock, FromLanesConfig, Guard, IfftBlock, IfftConfig,
    LanesMut, LanesRef, OfdmModBlock, OfdmModConfig, OfdmModulation, ParamValue, Permutation,
    SubcarrierMapBlock, SubcarrierMapConfig, SymbolMapBlock, SymbolMapConfig,
    SymbolMapConstellation, SymbolMapVariant,
};
use sdrk_kernels::{C32, Delay, Ratio, RatioKind};
use sdrk_testkit::Pcg32;
use sdrk_testkit::golden::{self, Array, GoldenCase, Tolerance};

/// The seed of the block-size invariance; the others count on from it.
const SEED: u64 = 998;
const START: u32 = 0x8000_0000;
const ZERO: C32 = C32::new(0.0, 0.0);
const ONE: C32 = C32::new(1.0, 0.0);
/// What a block does not write must not come out as a value by chance.
const JUNK: C32 = C32::new(f32::NAN, f32::NAN);

fn noise(n: usize, seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 3);
    (0..n)
        .map(|_| C32::new(rng.normal() as f32 * 0.7, rng.normal() as f32 * 0.7))
        .collect()
}

fn hard_bits(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Pcg32::new(seed, 5);
    (0..n).map(|_| rng.below(2) as f32).collect()
}

fn keep(len: u32) -> FrameSegment {
    FrameSegment { len, keep: true }
}

fn drop(len: u32) -> FrameSegment {
    FrameSegment { len, keep: false }
}

fn bits_of(v: &[C32]) -> Vec<(u32, u32)> {
    v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect()
}

fn name_of<T>(r: Result<T, Error>) -> &'static str {
    match r.err() {
        Some(Error::InvalidParameter { name, .. } | Error::OutOfRange { name, .. }) => name,
        other => panic!("{other:?}"),
    }
}

fn cf32<'a>(case: &'a GoldenCase, name: &str) -> &'a [C32] {
    match case.array(name).unwrap() {
        Array::CF32(v) => v,
        other => panic!("{name}: {}", other.dtype()),
    }
}

// ---------------------------------------------------------------------------------------------
// differential_mod

type Steps = (Vec<C32>, Vec<u32>);

/// `y[n - 1] x[n]`, the four products first.
fn product(p: C32, x: C32) -> C32 {
    C32::new(p.re * x.re - p.im * x.im, p.re * x.im + p.im * x.re)
}

/// The steps and the tags by the description.
fn model(cfg: &DifferentialModConfig<'_>, x: &[C32], tags: &[u32], width: usize) -> Steps {
    let reference = cfg.start == DifferentialStart::Reference;
    let first = if reference {
        cfg.reference.to_vec()
    } else {
        vec![ONE; width]
    };
    let (mut y, mut out) = (Vec::new(), Vec::new());
    let mut last = Vec::new();
    let mut index = 0;
    for (n, (step, &tag)) in x.chunks(width).zip(tags).enumerate() {
        if n == 0 || tag & START != 0 {
            last.clone_from(&first);
            if reference {
                y.extend_from_slice(&first);
                out.push(START);
                index = 0;
            }
        }
        index += 1;
        out.push(if reference { index } else { tag });
        for (p, &x) in last.iter_mut().zip(step) {
            *p = product(*p, x);
        }
        y.extend_from_slice(&last);
    }
    (y, out)
}

fn differential(cfg: &DifferentialModConfig<'_>, width: usize) -> DifferentialModBlock<VecStorage> {
    DifferentialModBlock::new(cfg, width, &mut VecStorage).unwrap()
}

/// Runs the block with `chunks` steps per call and `room` steps of output.
fn run_steps(
    block: &mut DifferentialModBlock<VecStorage>,
    x: &[C32],
    tags: &[u32],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn FnMut() -> usize,
) -> Steps {
    let width = block.width();
    let (mut out, mut out_tags) = (Vec::new(), Vec::new());
    let mut at = 0;
    while at < tags.len() {
        let end = at.saturating_add(chunks.next().unwrap()).min(tags.len());
        while at < end {
            let steps = room();
            let (mut buf, mut tag_buf) = (vec![JUNK; steps * width], vec![7; steps]);
            let input = LanesRef::new(&x[at * width..end * width], &tags[at..end], width).unwrap();
            let view = LanesMut::new(&mut buf, &mut tag_buf, width).unwrap();
            let p = block.process(input, view).unwrap();
            // It fills the output unless the input ends.
            assert!(p.produced == steps || at + p.consumed == end);
            out.extend_from_slice(&buf[..p.produced * width]);
            out_tags.extend_from_slice(&tag_buf[..p.produced]);
            at += p.consumed;
        }
    }
    (out, out_tags)
}

fn all_steps(block: &mut DifferentialModBlock<VecStorage>, x: &[C32], tags: &[u32]) -> Steps {
    let mut forever = std::iter::repeat(usize::MAX);
    run_steps(block, x, tags, &mut forever, &mut || 2 * tags.len() + 1)
}

/// The tags of frames of these lengths.
fn frames(lens: &[u32]) -> Vec<u32> {
    let frame = |&len: &u32| (0..len).map(|i| if i == 0 { START } else { i });
    lens.iter().flat_map(frame).collect()
}

/// Tags whose first step starts no frame by its bit, frames of one step, one right behind the
/// other, and a long run without a frame.
fn tag_patterns() -> Vec<Vec<u32>> {
    let mut late = vec![3, 4];
    late.extend(frames(&[5, 1, 1, 3, 5]));
    vec![frames(&[4, 4, 4, 4, 4]), late, vec![0; 23], frames(&[23])]
}

#[test]
fn differential_mod_is_the_formula_with_both_start_steps() {
    for (c, width) in [1usize, 3, 16, 131].into_iter().enumerate() {
        let reference = noise(width, SEED + 1);
        let start = DifferentialStart::Reference;
        for cfg in [
            DifferentialModConfig::default(),
            DifferentialModConfig {
                start,
                reference: &reference,
            },
        ] {
            for tags in tag_patterns() {
                let what = format!("{width} {:?} {tags:?}", cfg.start);
                let x = noise(tags.len() * width, SEED + 10 + c as u64);
                let want = model(&cfg, &x, &tags, width);
                let mut block = differential(&cfg, width);
                for _ in 0..2 {
                    let got = all_steps(&mut block, &x, &tags);
                    assert_eq!(bits_of(&got.0), bits_of(&want.0), "{what}");
                    assert_eq!(got.1, want.1, "{what}");
                    block.reset();
                }
                for (k, plan) in twenty_plans(SEED).into_iter().enumerate() {
                    let mut rng = Pcg32::new(SEED + 2, k as u64);
                    // The first plan has one step of room, the next ones none at times.
                    let most = [0, 1, 2, 3, 9][k % 5];
                    let got = run_steps(
                        &mut differential(&cfg, width),
                        &x,
                        &tags,
                        &mut plan.sizes(),
                        &mut || {
                            if most == 0 {
                                1
                            } else {
                                rng.below(most + 1) as usize
                            }
                        },
                    );
                    assert_eq!(bits_of(&got.0), bits_of(&want.0), "{what} {plan:?}");
                    assert_eq!(got.1, want.1, "{what} {plan:?}");
                }
            }
        }
    }
}

#[test]
fn differential_mod_writes_the_golden_frames() {
    for name in ["lanes_ones", "lanes_reference"] {
        let case = golden::load("differential_encode", name).unwrap();
        let param = |n: &str| case.param_u64(n).unwrap() as usize;
        let (width, frame) = (param("width"), param("steps_per_frame"));
        let tags = frames(&vec![frame as u32; param("frames")]);
        let expected = cf32(&case, "expected");
        let (cfg, want) = if name == "lanes_ones" {
            (DifferentialModConfig::default(), expected.to_vec())
        } else {
            let reference = cf32(&case, "reference");
            let cfg = DifferentialModConfig {
                start: DifferentialStart::Reference,
                reference,
            };
            // The case holds the products alone.
            let mut want = Vec::new();
            for products in expected.chunks(frame * width) {
                want.extend_from_slice(reference);
                want.extend_from_slice(products);
            }
            (cfg, want)
        };
        let got = all_steps(&mut differential(&cfg, width), cf32(&case, "input"), &tags);
        assert_eq!(bits_of(&got.0), bits_of(&want), "{name}");
    }
}

/// A reference that has no room for its data step is written once, and a reset in between
/// starts anew.
#[test]
fn differential_mod_writes_the_reference_once() {
    let reference = [C32::new(0.0, 1.0), C32::new(-1.0, 0.0)];
    let cfg = DifferentialModConfig {
        start: DifferentialStart::Reference,
        reference: &reference,
    };
    let x = noise(4, SEED + 3);
    let tags = [START, 1];
    let mut block = differential(&cfg, 2);
    let one = |block: &mut DifferentialModBlock<VecStorage>, x: &[C32], tags: &[u32]| {
        let (mut data, mut tag) = ([JUNK; 2], [7]);
        let input = LanesRef::new(x, tags, 2).unwrap();
        let p = block
            .process(input, LanesMut::new(&mut data, &mut tag, 2).unwrap())
            .unwrap();
        ((p.consumed, p.produced), data, tag[0])
    };
    for _ in 0..2 {
        assert_eq!(one(&mut block, &x, &tags), ((0, 1), reference, START));
        block.reset();
    }
    assert_eq!(one(&mut block, &x, &tags), ((0, 1), reference, START));
    let first = [product(reference[0], x[0]), product(reference[1], x[1])];
    assert_eq!(one(&mut block, &x, &tags), ((1, 1), first, 1));
    let second = [product(first[0], x[2]), product(first[1], x[3])];
    assert_eq!(one(&mut block, &x[2..], &tags[1..]), ((1, 1), second, 2));
    // Nothing in, nothing out: the reference waits for the step behind it.
    block.reset();
    assert_eq!(one(&mut block, &[], &[]).0, (0, 0));
    assert_eq!(block.min_input(), 1);
}

/// The index of a frame that a tag cannot count stays at its largest value; the bits that a tag
/// does not define pass.
#[test]
fn differential_mod_counts_the_steps_in_16_bits() {
    let cfg = DifferentialModConfig {
        start: DifferentialStart::Reference,
        reference: &[ONE],
    };
    let mut tags = frames(&[65_540, 2]);
    tags[65_536..65_540].fill(65_535);
    tags[5] |= 0x0100_0000;
    let x = vec![ONE; tags.len()];
    let (_, out) = all_steps(&mut differential(&cfg, 1), &x, &tags);
    assert_eq!(out.len(), tags.len() + 2);
    assert_eq!(out[..3], [START, 1, 2]);
    assert_eq!(out[6], 0x0100_0006);
    assert_eq!(out[65_534..65_538], [65_534, 65_535, 65_535, 65_535]);
    assert_eq!(out[65_540..], [65_535, START, 1, 2]);
}

/// Step by step: what the mapping says of every step to come and of every output from there on.
#[test]
fn differential_mod_maps_the_steps_to_come() {
    let cfg = DifferentialModConfig {
        start: DifferentialStart::Reference,
        reference: &[ONE],
    };
    let position = |n: usize| Some(Delay::new(n as u64, 1).unwrap());
    // The third frame is cut short, which nobody knows before its end.
    let cut = frames(&[4, 4, 2, 4, 4]);
    for (tags, frame, cut_at) in [
        (frames(&[4, 4, 4, 4]), Some(4), usize::MAX),
        (cut, Some(4), 10),
        // One frame without an end.
        (vec![0; 12], None, usize::MAX),
    ] {
        // The input step of every output, and whether it is a reference.
        let mut outputs = Vec::new();
        for (n, tag) in tags.iter().enumerate() {
            if n == 0 || tag & START != 0 {
                outputs.push((n, true));
            }
            outputs.push((n, false));
        }
        let new = || {
            let block = differential(&cfg, 1);
            match frame {
                Some(steps) => block.with_frame(steps).unwrap(),
                None => block,
            }
        };
        // One output at a time, so that the block also stands behind a reference step.
        let mut block = new();
        let (mut read, mut written) = (0, 0);
        while read < tags.len() {
            // Until the reference behind the frame that is cut short, the block expects its rest.
            let sent = outputs[..written].contains(&(cut_at, true));
            let known = if sent { usize::MAX } else { cut_at };
            for (m, &(n, reference)) in outputs.iter().enumerate().skip(written) {
                if n >= known {
                    break;
                }
                assert_eq!(block.input_position(m as u64), position(n), "{read}: {m}");
                if !reference {
                    assert_eq!(block.map_index(n as u64), m as u64, "{read}: step {n}");
                }
            }
            let (mut data, mut tag) = ([JUNK], [0]);
            let p = block
                .process(
                    LanesRef::new(&vec![ONE; tags.len() - read], &tags[read..], 1).unwrap(),
                    LanesMut::new(&mut data, &mut tag, 1).unwrap(),
                )
                .unwrap();
            read += p.consumed;
            written += p.produced;
        }
        assert_eq!(written, outputs.len());
        block.reset();
        assert_eq!(
            (block.map_index(0), block.input_position(0)),
            (1, position(0))
        );
    }
    // A frame that is not known: the reference steps so far.
    let mut block = differential(&cfg, 1);
    let x = [ONE; 9];
    all_steps(&mut block, &x, &frames(&[3, 3, 3]));
    assert_eq!((block.map_index(9), block.map_index(20)), (12, 23));
    // start ones: step for step.
    let block = differential(&DifferentialModConfig::default(), 1);
    assert_eq!((block.map_index(9), block.input_position(9)), (9, None));
}

#[test]
fn differential_mod_rejects_what_it_cannot_do() {
    let reference = noise(4, SEED);
    let start = DifferentialStart::Reference;
    let good = DifferentialModConfig {
        start,
        reference: &reference,
    };
    let ones = DifferentialModConfig::default();
    let new = |cfg: DifferentialModConfig<'_>, width| {
        assert_eq!(
            DifferentialModBlock::<VecStorage>::storage_bytes(&cfg, width).is_ok(),
            DifferentialModBlock::new(&cfg, width, &mut VecStorage).is_ok()
        );
        name_of(DifferentialModBlock::new(&cfg, width, &mut VecStorage))
    };
    for width in [0, 65_537] {
        assert_eq!(new(ones, width), "width");
    }
    for width in [0, 3, 8] {
        assert_eq!(new(good, width), "width");
    }
    let start = DifferentialStart::Ones;
    assert_eq!(new(DifferentialModConfig { start, ..good }, 4), "reference");
    let mut bad = reference.clone();
    for value in [f32::NAN, f32::INFINITY] {
        bad[2].im = value;
        let cfg = DifferentialModConfig {
            reference: &bad,
            ..good
        };
        assert_eq!(new(cfg, 4), "reference");
    }
    let empty = DifferentialModConfig {
        reference: &[],
        ..good
    };
    assert_eq!(new(empty, 4), "reference");

    // Another width on either side.
    let mut block = differential(&good, 4);
    let (mut data, mut tags) = ([ZERO; 8], [0; 2]);
    let x = noise(8, SEED);
    let input = LanesRef::new(&x, &[0; 4], 2).unwrap();
    let out = LanesMut::new(&mut data, &mut tags, 4).unwrap();
    assert!(matches!(block.process(input, out), Err(Error::Core(_))));
    let input = LanesRef::new(&x, &[0; 2], 4).unwrap();
    let out = LanesMut::new(&mut data, &mut tags[..1], 8).unwrap();
    assert!(matches!(block.process(input, out), Err(Error::Core(_))));

    // Storage, timing and rate, without and with a known frame.
    let ratio = |a, b| Ratio::new(a, b).unwrap();
    let hz = rate(750);
    let rate_out = DifferentialModBlock::<VecStorage>::rate_out;
    for (cfg, steps, kind) in [
        (ones, 1, RatioKind::Constant),
        (good, 2, RatioKind::Variable),
    ] {
        let bytes = DifferentialModBlock::<VecStorage>::storage_bytes(&cfg, 4).unwrap();
        assert_eq!(bytes, 32 * steps);
        check_exact_storage(bytes, |arena| {
            DifferentialModBlock::new(&cfg, 4, arena).map(|_| ())
        });
        let t = differential(&cfg, 4).timing();
        assert_eq!((t.ratio, t.kind, t.delay), (Ratio::ONE, kind, Delay::ZERO));
        assert_eq!(rate_out(&cfg, None, hz).unwrap(), hz);
    }
    let known = differential(&good, 4).with_frame(75).unwrap();
    assert_eq!(known.timing().ratio, ratio(76, 75));
    assert_eq!(rate_out(&good, Some(75), hz).unwrap(), rate(760));
    let known = differential(&ones, 4).with_frame(75).unwrap();
    assert_eq!(known.timing().ratio, Ratio::ONE);
    assert_eq!(rate_out(&ones, Some(75), hz).unwrap(), hz);
    // The longest frame has 65 536 steps with its reference.
    assert!(differential(&good, 4).with_frame(65_535).is_ok());
    for steps in [0, 65_536] {
        assert_eq!(name_of(differential(&good, 4).with_frame(steps)), "start");
        assert_eq!(name_of(rate_out(&good, Some(steps), hz)), "start");
    }
}

// ---------------------------------------------------------------------------------------------
// ofdm_mod

/// Runs the composite with the chunks of `chunks` and `room` samples of output.
fn modulate(
    block: &mut OfdmModBlock<VecStorage>,
    x: &[f32],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn FnMut() -> usize,
) -> Vec<C32> {
    let mut out = Vec::new();
    let mut buf = vec![JUNK; 1 << 16];
    let (mut at, mut end) = (0, 0);
    while end < x.len() {
        end = end.saturating_add(chunks.next().unwrap()).min(x.len());
        while at < end {
            let n = room();
            buf[..n].fill(JUNK);
            let p = block.process(&x[at..end], &mut buf[..n]).unwrap();
            assert!(p.produced <= n && p.consumed <= end - at);
            out.extend_from_slice(&buf[..p.produced]);
            at += p.consumed;
            if n > 0 && p.consumed == 0 && p.produced == 0 {
                // Less than a point of the constellation.
                break;
            }
        }
    }
    assert_eq!(at, x.len());
    out
}

fn at_once(block: &mut OfdmModBlock<VecStorage>, x: &[f32]) -> Vec<C32> {
    let mut forever = std::iter::repeat(usize::MAX);
    modulate(block, x, &mut forever, &mut || 1 << 16)
}

fn modulator(cfg: &OfdmModConfig<'_>) -> OfdmModBlock<VecStorage> {
    OfdmModBlock::new(cfg, rate(48_000), &mut VecStorage).unwrap()
}

/// The building blocks one after the other, each over the whole input.
fn chain(cfg: &OfdmModConfig<'_>, x: &[f32]) -> Vec<C32> {
    let n = cfg.from_lanes.fft_size;
    let mut map = SymbolMapBlock::new(&cfg.symbol_map, rate(1000), &mut VecStorage).unwrap();
    let mut points = vec![ZERO; x.len()];
    let p = map.process(x, &mut points).unwrap();
    assert_eq!(p.consumed, x.len());

    let reference = cfg.differential_mod.start == DifferentialStart::Reference;
    let kept = cfg.from_lanes.frame.iter().filter(|s| s.keep).count();
    let scatter = SubcarrierMapConfig {
        fft_size: n,
        frame_len: kept - usize::from(reference && kept > 0),
        ..cfg.subcarrier_map
    };
    let mut scatter = SubcarrierMapBlock::new(&scatter, &mut VecStorage).unwrap();
    let steps = p.produced / scatter.carriers();
    let (mut a, mut a_tags) = (vec![ZERO; steps * n], vec![0; steps]);
    let q = scatter
        .process(
            &points[..p.produced],
            LanesMut::new(&mut a, &mut a_tags, n).unwrap(),
        )
        .unwrap();
    assert_eq!((q.consumed, q.produced), (p.produced, steps));

    if cfg.modulation == OfdmModulation::Differential {
        let mut block = differential(&cfg.differential_mod, n);
        (a, a_tags) = all_steps(&mut block, &a, &a_tags);
    }
    let (mut b, mut b_tags) = (vec![ZERO; a.len()], vec![0; a_tags.len()]);
    IfftBlock::new(&cfg.ifft, n, &mut VecStorage)
        .unwrap()
        .process(
            LanesRef::new(&a, &a_tags, n).unwrap(),
            LanesMut::new(&mut b, &mut b_tags, n).unwrap(),
        )
        .unwrap();
    let silence: u32 = cfg.from_lanes.frame.iter().map(|s| s.len).sum();
    let mut out = vec![JUNK; a_tags.len() * (cfg.from_lanes.symbol_len() + silence as usize)];
    let p = FromLanesBlock::new(&cfg.from_lanes, &mut VecStorage)
        .unwrap()
        .process(LanesRef::new(&b, &b_tags, n).unwrap(), &mut out)
        .unwrap();
    assert_eq!(p.consumed, b_tags.len());
    out.truncate(p.produced);
    out
}

const ACTIVE: [CarrierRange; 1] = [CarrierRange {
    first: -24,
    last: 24,
}];

/// 64 lanes, 48 carriers: both modulations and start steps, with and without a frame and a window.
fn configs<'a>(frame: &'a [FrameSegment], reference: &'a [C32]) -> [OfdmModConfig<'a>; 6] {
    let ones = OfdmModConfig {
        symbol_map: SymbolMapConfig {
            constellation: SymbolMapConstellation::Qpsk,
            ..SymbolMapConfig::default()
        },
        subcarrier_map: SubcarrierMapConfig {
            active: &ACTIVE,
            ..SubcarrierMapConfig::default()
        },
        from_lanes: FromLanesConfig {
            fft_size: 64,
            guard_len: 16,
            frame,
            ..FromLanesConfig::default()
        },
        ..OfdmModConfig::default()
    };
    let start = DifferentialModConfig {
        start: DifferentialStart::Reference,
        reference,
    };
    let planar = SymbolMapConfig {
        bit_order: BitOrder::Planar,
        planar_block: 24,
        invert: true,
        ..ones.symbol_map
    };
    let qam = |constellation| SymbolMapConfig {
        constellation,
        ..SymbolMapConfig::default()
    };
    [
        ones,
        OfdmModConfig {
            symbol_map: planar,
            differential_mod: start,
            ifft: IfftConfig {
                scale: FftScaling::Unitary,
                ..IfftConfig::default()
            },
            ..ones
        },
        OfdmModConfig {
            symbol_map: qam(SymbolMapConstellation::Psk8),
            differential_mod: start,
            from_lanes: FromLanesConfig {
                window_len: 7,
                ..ones.from_lanes
            },
            ..ones
        },
        // One reference at the start of a stream without frames.
        OfdmModConfig {
            symbol_map: planar,
            differential_mod: start,
            from_lanes: FromLanesConfig {
                frame: &[],
                ..ones.from_lanes
            },
            ..ones
        },
        OfdmModConfig {
            modulation: OfdmModulation::Coherent,
            symbol_map: qam(SymbolMapConstellation::Qam16),
            from_lanes: FromLanesConfig {
                guard: Guard::Zp,
                ..ones.from_lanes
            },
            ..ones
        },
        OfdmModConfig {
            modulation: OfdmModulation::Coherent,
            symbol_map: qam(SymbolMapConstellation::Bpsk),
            from_lanes: FromLanesConfig {
                frame: &[],
                window_len: 16,
                ..ones.from_lanes
            },
            ..ones
        },
    ]
}

/// The phases of a reference symbol on 64 lanes.
fn quarter_turns(n: usize) -> Vec<C32> {
    let mut rng = Pcg32::new(SEED, 4);
    let turns = [ONE, C32::new(0.0, 1.0), -ONE, C32::new(0.0, -1.0)];
    (0..n).map(|_| turns[rng.below(4) as usize]).collect()
}

const FRAME: [FrameSegment; 5] = [
    FrameSegment {
        len: 75,
        keep: false,
    },
    FrameSegment {
        len: 80,
        keep: true,
    },
    FrameSegment {
        len: 80,
        keep: true,
    },
    FrameSegment {
        len: 9,
        keep: false,
    },
    FrameSegment {
        len: 80,
        keep: true,
    },
];

/// The soft bits of a symbol of a configuration of [`configs`].
fn step_bits(cfg: &OfdmModConfig<'_>) -> usize {
    48 * cfg.symbol_map.constellation.bits_per_symbol()
}

#[test]
fn ofdm_mod_is_the_chain_of_its_building_blocks() {
    let reference = quarter_turns(64);
    for (c, cfg) in configs(&FRAME, &reference).iter().enumerate() {
        let steps = 13;
        let x = hard_bits(steps * step_bits(cfg), SEED + 20);
        let want = bits_of(&chain(cfg, &x));
        let mut block = modulator(cfg);
        for round in 0..2 {
            let got = at_once(&mut block, &x);
            assert_eq!(bits_of(&got), want, "config {c} round {round}");
            block.reset();
        }
        for (k, plan) in twenty_plans(SEED + 1).into_iter().enumerate() {
            let mut rng = Pcg32::new(SEED + 21, k as u64);
            let most = [1, 3, 50, 81, 1000][k % 5];
            let got = modulate(&mut modulator(cfg), &x, &mut plan.sizes(), &mut || {
                rng.below(most + 1) as usize
            });
            assert_eq!(bits_of(&got), want, "config {c} {plan:?} room {most}");
        }
        // The smallest buffers: one bit more per call, one sample of room.
        let got = modulate(
            &mut modulator(cfg),
            &x,
            &mut std::iter::repeat(1),
            &mut || 1,
        );
        assert_eq!(bits_of(&got), want, "config {c} with buffers of one");

        // A reset at any place starts the same stream again.
        for cut in [
            1,
            step_bits(cfg) - 1,
            step_bits(cfg),
            3 * step_bits(cfg) + 5,
        ] {
            let mut block = modulator(cfg);
            block.process(&x[..cut], &mut [JUNK; 100]).unwrap();
            block.reset();
            let got = at_once(&mut block, &x);
            assert_eq!(bits_of(&got), want, "config {c} reset after {cut}");
        }
    }
}

#[test]
fn ofdm_mod_states_its_rate_its_timing_and_its_storage() {
    let reference = quarter_turns(64);
    let all = configs(&FRAME, &reference);
    // The samples and the symbols with bits of a frame.
    let frames = [(324, 3), (324, 2), (324, 2), (80, 1), (324, 3), (80, 1)];
    for (c, (cfg, (len, steps))) in all.iter().zip(frames).enumerate() {
        let bits = steps * step_bits(cfg) as u64;
        let block = modulator(cfg);
        let t = block.timing();
        assert_eq!(t.ratio, Ratio::new(len, bits).unwrap(), "config {c}");
        assert_eq!(t.delay, Delay::ZERO);
        // Constant without a frame and without a reference symbol.
        assert_eq!(t.kind == RatioKind::Constant, c == 5, "config {c}");
        assert_eq!(
            OfdmModBlock::<VecStorage>::rate_out(cfg, rate(bits)).unwrap(),
            rate(len)
        );
        assert_eq!(block.min_input(), step_bits(cfg));
        let bytes = OfdmModBlock::<VecStorage>::storage_bytes(cfg).unwrap();
        check_exact_storage(bytes, |arena| {
            OfdmModBlock::new(cfg, rate(48_000), arena).map(|_| ())
        });
    }
}

/// `min_input` bits give the first sample, one bit less gives none.
#[test]
fn ofdm_mod_writes_a_symbol_with_its_last_bit() {
    let reference = quarter_turns(64);
    for cfg in &configs(&FRAME, &reference) {
        let mut block = modulator(cfg);
        let n = block.min_input();
        let x = hard_bits(2 * n, SEED + 22);
        let mut out = vec![JUNK; 1000];
        let p = block.process(&x[..n - 1], &mut out).unwrap();
        assert_eq!(p.produced, 0);
        let p = block.process(&x[p.consumed..n], &mut out).unwrap();
        // All that the pattern has up to the end of the symbol.
        assert_eq!(p.produced as u64, block.map_index(0) + 80);
        // The last bit waits for the last sample.
        let mut block = modulator(cfg);
        let end = out[..p.produced].len();
        let q = block.process(&x[..n], &mut out[..end - 1]).unwrap();
        assert_eq!((q.consumed, q.produced), (n - 1, end - 1));
        let q = block.process(&x[n - 1..n], &mut out).unwrap();
        assert_eq!((q.consumed, q.produced), (1, 1));
    }
}

/// `map_index(n)` is the first sample that changes with bit `n`, `input_position` runs from bit to
/// bit over the samples of a symbol.
#[test]
fn the_index_mapping_of_ofdm_mod_goes_to_the_symbol_of_the_bit() {
    let reference = quarter_turns(64);
    for (c, cfg) in configs(&FRAME, &reference).iter().enumerate() {
        let (bits, steps) = (step_bits(cfg), 8);
        let x = hard_bits(steps * bits, SEED + 23);
        // The mapping holds before, while and after the block runs.
        let mut block = modulator(cfg);
        let plain = at_once(&mut block, &x);
        let fresh = modulator(cfg);
        let quiet = if cfg.from_lanes.guard == Guard::Zp {
            16
        } else {
            0
        };
        let mut end = 0;
        for step in 0..steps {
            for bit in [0, 1, bits / 2, bits - 1] {
                let n = step * bits + bit;
                let mut other = x.clone();
                other[n] = 1.0 - other[n];
                let changed = at_once(&mut modulator(cfg), &other);
                let first = plain.iter().zip(&changed).position(|(a, b)| a != b);
                for b in [&block, &fresh] {
                    let at = b.map_index(n as u64);
                    assert_eq!(Some(at as usize + quiet), first, "config {c} bit {n}");
                }
            }
            let start = fresh.map_index((step * bits) as u64);
            // What lies in front of the symbol belongs to its first bit.
            for sample in end..start {
                assert_eq!(
                    fresh.input_position(sample).unwrap().as_f64(),
                    (step * bits) as f64,
                    "config {c} sample {sample}"
                );
            }
            for at in 0..80 {
                assert_eq!(
                    fresh.input_position(start + at).unwrap(),
                    Delay::new((step as u64 * 80 + at) * bits as u64, 80).unwrap(),
                    "config {c} step {step} at {at}"
                );
            }
            end = start + 80;
        }
        assert_eq!(end, plain.len() as u64);
    }
}

#[test]
fn ofdm_mod_writes_the_golden_frames() {
    let case = golden::load("ofdm_mod", "dab_mode1").unwrap();
    let cfg = dab::ofdm_mod();
    let param = |n: &str| case.param_u64(n).unwrap() as usize;
    for (name, value) in [
        ("fft_size", cfg.from_lanes.fft_size),
        ("guard_len", cfg.from_lanes.guard_len),
        ("window_len", cfg.from_lanes.window_len),
        ("null_len", cfg.from_lanes.frame[0].len as usize),
        ("carriers", cfg.symbol_map.planar_block),
    ] {
        assert_eq!(param(name), value, "{name}");
    }
    let Array::U8(packed) = case.array("bits").unwrap() else {
        panic!("bits");
    };
    let bits: Vec<f32> = packed
        .iter()
        .flat_map(|b| (0..8).rev().map(move |i| f32::from(b >> i & 1)))
        .collect();
    assert_eq!(bits.len(), param("soft_bits"));
    let got = at_once(&mut modulator(&cfg), &bits);
    assert_eq!(got.len(), param("samples"));
    same_bits(&chain(&cfg, &bits), &got, "chain");
    let Array::CF64(want) = case.array("expected").unwrap() else {
        panic!("expected");
    };
    let got = got.iter().skip(param("sample_offset"));
    let got: Vec<_> = got.step_by(param("sample_stride")).collect();
    assert_eq!(got.len(), want.len());
    let (mut signal, mut error) = (0.0, 0.0);
    for (a, b) in got.iter().zip(want) {
        signal += b.norm_sqr();
        error += (f64::from(a.re) - b.re).powi(2) + (f64::from(a.im) - b.im).powi(2);
    }
    let snr = 10.0 * (signal / error).log10();
    let Tolerance::Snr {
        min_db, skip: 0, ..
    } = case.tolerance
    else {
        panic!("{:?}", case.tolerance);
    };
    assert!(snr >= min_db, "{snr:.1} dB below {min_db}");
}

#[test]
fn ofdm_mod_with_the_numbers_of_dab_mode_i() {
    let cfg = dab::ofdm_mod();
    // 75 symbols of 3072 bits in 96 ms.
    assert_eq!(cfg.rate_out(rate(2_400_000)).unwrap(), rate(2_048_000));
    let block = modulator(&cfg);
    assert_eq!(block.min_input(), 3072);
    // Bit 0 lies behind the null symbol and the reference symbol, the next frame 196 608 later.
    let first = 2656 + 2552;
    assert_eq!(block.map_index(0), first);
    assert_eq!(block.map_index(75 * 3072), 196_608 + first);
    assert_eq!(block.map_index(76 * 3072), 196_608 + first + 2552);
}

#[test]
fn ofdm_mod_rejects_parts_that_do_not_fit() {
    let reference = quarter_turns(64);
    let good = configs(&FRAME, &reference)[1];
    assert_eq!(good.validate(), Ok(()));
    let one = [drop(75), keep(80)];
    let from = good.from_lanes;
    let carriers = good.subcarrier_map;
    let symbols = good.symbol_map;
    let cases = [
        (OfdmModConfig::default(), "fft_size"),
        (
            OfdmModConfig {
                from_lanes: FromLanesConfig {
                    window_len: 17,
                    ..from
                },
                ..good
            },
            "window_len",
        ),
        // The one symbol is the reference: no bits.
        (
            OfdmModConfig {
                from_lanes: FromLanesConfig {
                    frame: &one,
                    ..from
                },
                ..good
            },
            "frame",
        ),
        (
            OfdmModConfig {
                differential_mod: DifferentialModConfig {
                    reference: &reference[..63],
                    ..good.differential_mod
                },
                ..good
            },
            "reference",
        ),
        (
            OfdmModConfig {
                differential_mod: DifferentialModConfig {
                    start: DifferentialStart::Ones,
                    ..good.differential_mod
                },
                ..good
            },
            "reference",
        ),
        // No differential_mod, no start step.
        (
            OfdmModConfig {
                modulation: OfdmModulation::Coherent,
                ..good
            },
            "start",
        ),
        (
            OfdmModConfig {
                subcarrier_map: SubcarrierMapConfig {
                    active: &[CarrierRange { first: 0, last: 32 }],
                    ..carriers
                },
                ..good
            },
            "active",
        ),
        // The modulus of the recursion is the fft size.
        (
            OfdmModConfig {
                subcarrier_map: dab::subcarrier_map(),
                ..good
            },
            "permutation",
        ),
        (
            OfdmModConfig {
                subcarrier_map: SubcarrierMapConfig {
                    permutation: Permutation::BitReverse,
                    ..carriers
                },
                ..good
            },
            "permutation",
        ),
        (
            OfdmModConfig {
                symbol_map: SymbolMapConfig {
                    constellation: SymbolMapConstellation::Qam16,
                    ..symbols
                },
                ..good
            },
            "bit_order",
        ),
        (
            OfdmModConfig {
                symbol_map: SymbolMapConfig {
                    planar_block: 36,
                    ..symbols
                },
                ..good
            },
            "planar_block",
        ),
    ];
    for (cfg, want) in cases {
        let got = OfdmModBlock::new(&cfg, rate(1000), &mut VecStorage);
        assert_eq!(name_of(got), want);
    }
    // A phase step has no levels: QAM is coherent only, with either start step.
    for constellation in [
        SymbolMapConstellation::Bpsk,
        SymbolMapConstellation::Qpsk,
        SymbolMapConstellation::Psk8,
        SymbolMapConstellation::Qam16,
        SymbolMapConstellation::Qam64,
        SymbolMapConstellation::Qam256,
        SymbolMapConstellation::Qam1024,
    ] {
        let symbol_map = SymbolMapConfig {
            constellation,
            ..SymbolMapConfig::default()
        };
        for start in [good.differential_mod, DifferentialModConfig::default()] {
            let cfg = OfdmModConfig {
                symbol_map,
                differential_mod: start,
                ..good
            };
            if constellation.is_psk() {
                assert_eq!(cfg.validate(), Ok(()));
            } else {
                let got = OfdmModBlock::new(&cfg, rate(1000), &mut VecStorage);
                assert_eq!(name_of(got), "constellation");
                assert!(OfdmModBlock::<VecStorage>::storage_bytes(&cfg).is_err());
            }
        }
        let coherent = OfdmModConfig {
            symbol_map,
            modulation: OfdmModulation::Coherent,
            differential_mod: DifferentialModConfig::default(),
            ..good
        };
        assert_eq!(coherent.validate(), Ok(()));
    }
    // With start ones the one symbol of a frame has bits.
    let single = OfdmModConfig {
        differential_mod: DifferentialModConfig::default(),
        ..cases[2].0
    };
    assert_eq!(single.validate(), Ok(()));
}

#[test]
fn ofdm_mod_takes_the_flat_names_of_its_building_blocks() {
    let reference = quarter_turns(64);
    let cfg = configs(&FRAME, &reference)[1];
    // The names that the composite fixes or derives.
    let mut set = cfg;
    for name in [
        "shift",
        "differential",
        "variant",
        "frame_len",
        "5.fft_size",
    ] {
        let value = ParamValue::Bool(true);
        assert_eq!(set.set(name, value), Err(Error::UnknownParameter), "{name}");
        assert_eq!(set.get(name), Err(Error::UnknownParameter), "{name}");
    }
    // What a literal says of them changes nothing.
    let x = hard_bits(5 * 96, SEED + 24);
    let want = at_once(&mut modulator(&cfg), &x);
    set.symbol_map.differential = true;
    set.symbol_map.variant = SymbolMapVariant::Pi4;
    set.subcarrier_map.fft_size = 128;
    set.subcarrier_map.frame_len = 1;
    set.ifft.shift = true;
    same_bits(&want, &at_once(&mut modulator(&set), &x), "fixed");
    // One name for the size of the symbols and of the transform.
    set.set("fft_size", ParamValue::I64(256)).unwrap();
    assert_eq!(
        (set.from_lanes.fft_size, set.subcarrier_map.fft_size),
        (256, 256)
    );
    assert_eq!(set.get("fft_size"), Ok(ParamValue::I64(256)));

    let mut block = modulator(&cfg);
    for name in ["fft_size", "modulation", "start", "scale", "invert"] {
        let value = block.param(name).unwrap();
        assert_eq!(value, cfg.get(name).unwrap(), "{name}");
        assert_eq!(
            block.set_param(name, value),
            Err(Error::ReadOnlyParameter),
            "{name}"
        );
    }
    for name in ["frame", "reference", "active", "permutation"] {
        assert_eq!(block.param(name), Err(Error::WrongParamType), "{name}");
    }
}

// ---------------------------------------------------------------------------------------------
// Extremes

/// A NaN or an infinity stays in its lane until the next start of a frame.
#[test]
fn a_bad_value_stays_in_its_lane_until_the_next_frame() {
    let width = 5;
    let reference = noise(width, SEED + 30);
    let start = DifferentialStart::Reference;
    let with_reference = DifferentialModConfig {
        start,
        reference: &reference,
    };
    let tags = frames(&[6, 6]);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (cfg, extra) in [(DifferentialModConfig::default(), 0), (with_reference, 1)] {
            let clean = noise(12 * width, SEED + 31);
            let mut x = clean.clone();
            x[2 * width + 3].re = bad;
            let want = all_steps(&mut differential(&cfg, width), &clean, &tags).0;
            let got = all_steps(&mut differential(&cfg, width), &x, &tags).0;
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                let (step, lane) = (i / width, i % width);
                if lane == 3 && (2 + extra..6 + extra).contains(&step) {
                    assert!(!a.re.is_finite() || !a.im.is_finite(), "{step} {lane}");
                } else {
                    assert_eq!(a, b, "{step} {lane}");
                }
            }
        }
    }
}

#[test]
fn extremes_pass_through() {
    let reference = quarter_turns(64);
    let all = configs(&FRAME, &reference);
    // Nothing in or no room: nothing happens.
    let mut block = differential(&all[1].differential_mod, 64);
    let input = LanesRef::new(&reference, &[START], 64).unwrap();
    let empty = LanesRef::new(&[], &[], 64).unwrap();
    let (mut data, mut tags) = ([JUNK; 64], [0]);
    for (x, y) in [
        (empty, LanesMut::new(&mut data, &mut tags, 64).unwrap()),
        (input, LanesMut::new(&mut [], &mut [], 64).unwrap()),
    ] {
        let p = block.process(x, y).unwrap();
        assert_eq!((p.consumed, p.produced), (0, 0));
    }
    // Silence: the reference, then zeros. Full scale is finite as long as the product is.
    let quiet = all_steps(&mut block, &[ZERO; 128], &[START, 1]).0;
    assert_eq!(quiet[..64], reference);
    assert!(quiet[64..].iter().all(|v| *v == ZERO));
    let full = [C32::new(f32::MAX, 0.0); 64];
    let mut block = differential(&DifferentialModConfig::default(), 64);
    assert_eq!(all_steps(&mut block, &full, &[START]).0, full);

    for cfg in &all {
        let bits = step_bits(cfg);
        let mut block = modulator(cfg);
        let p = block.process(&[], &mut [JUNK; 4]).unwrap();
        assert_eq!((p.consumed, p.produced), (0, 0));
        // Every bit is a sign: 1 above 0, everything else 0.
        let odd = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            0.0,
            -0.0,
            1e-30,
        ];
        let x: Vec<f32> = (0..4 * bits).map(|i| odd[i % 7]).collect();
        let hard: Vec<f32> = x.iter().map(|&b| f32::from(u8::from(b > 0.0))).collect();
        let got = at_once(&mut block, &x);
        assert!(got.iter().all(|v| v.re.is_finite() && v.im.is_finite()));
        same_bits(&at_once(&mut modulator(cfg), &hard), &got, "signs");
    }
}
