//! The transmit blocks of OFDM: the planar order of `SymbolMapBlock`, `SubcarrierMapBlock`,
//! `IfftBlock` and `FromLanesBlock`. Their loops with the receive blocks are in
//! `ofdm_mirror_blocks.rs`.
//!
//! - Construction: every rejected parameter, exact storage.
//! - The golden cases of the scatter and of the symbols, with and without a window on the edges.
//! - 20 chunk plans with random output room, 0 included, give the whole run (seed 998).
//! - The index mapping against the outputs that change with an input.
//! - Extremes: empty input, silence, full scale, NaN and infinity in one lane.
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
    clippy::similar_names,
    clippy::too_many_lines
)]

mod common;
#[path = "common/dab.rs"]
mod dab;

use common::{
    VecStorage, check_block, check_exact_storage, rate, run_block, same_bits, twenty_plans,
};
use sdrk_blocks::{
    BitOrder, Block, CarrierRange, Error, FftScaling, FrameSegment, FromLanesBlock,
    FromLanesConfig, Guard, IfftBlock, IfftConfig, LanesMut, LanesRef, Lcg, ParamValue,
    Permutation, SubcarrierMapBlock, SubcarrierMapConfig, SymbolMapBlock, SymbolMapConfig,
    SymbolMapConstellation, SymbolMapVariant,
};
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
use sdrk_kernels::{C32, Delay, Rate, RatioKind, Sdrk};
use sdrk_testkit::Pcg32;
use sdrk_testkit::golden::{self, Array, GoldenCase};

/// The seed of the block-size invariance; the others count on from it.
const SEED: u64 = 998;
const START: u32 = 0x8000_0000;
const ZERO: C32 = C32::new(0.0, 0.0);

fn noise(n: usize, seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 3);
    (0..n)
        .map(|_| C32::new(rng.normal() as f32 * 0.5, rng.normal() as f32 * 0.5))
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

fn cf32<'a>(case: &'a GoldenCase, name: &str) -> &'a [C32] {
    match case.array(name).unwrap() {
        Array::CF32(v) => v,
        other => panic!("{name}: {}", other.dtype()),
    }
}

fn i32s<'a>(case: &'a GoldenCase, name: &str) -> &'a [i32] {
    match case.array(name).unwrap() {
        Array::I32(v) => v,
        other => panic!("{name}: {}", other.dtype()),
    }
}

// ---------------------------------------------------------------------------------------------
// symbol_map, bit_order planar

fn planar(block: usize) -> SymbolMapConfig {
    SymbolMapConfig {
        constellation: SymbolMapConstellation::Qpsk,
        bit_order: BitOrder::Planar,
        planar_block: block,
        ..SymbolMapConfig::default()
    }
}

fn mapper(cfg: &SymbolMapConfig) -> SymbolMapBlock<VecStorage> {
    SymbolMapBlock::new(cfg, rate(2000), &mut VecStorage).unwrap()
}

/// Bits `b0 b1 b0 b1 ...` of whole blocks as `b0 b0 ... b1 b1 ...`.
fn to_planar(bits: &[f32], block: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for b in bits.chunks(2 * block) {
        out.extend(b.iter().step_by(2));
        out.extend(b.iter().skip(1).step_by(2));
    }
    out
}

/// The planar order gives the symbols of the interleaved one, for every option of qpsk and in
/// every chunk plan.
#[test]
fn planar_maps_the_bits_of_a_block() {
    for (i, block) in [1usize, 2, 59, 60, 61, 130, 1536].into_iter().enumerate() {
        let bits = hard_bits(2 * block * 1500_usize.div_ceil(block), SEED + i as u64);
        for (differential, variant, invert) in [
            (false, SymbolMapVariant::Plain, false),
            (false, SymbolMapVariant::Plain, true),
            (true, SymbolMapVariant::Plain, false),
            (true, SymbolMapVariant::Pi4, true),
        ] {
            let cfg = SymbolMapConfig {
                differential,
                variant,
                invert,
                ..planar(block)
            };
            let interleaved = SymbolMapConfig {
                bit_order: BitOrder::Interleaved,
                ..cfg
            };
            let want = run_block(&mut mapper(&interleaved), &bits, None);
            assert_eq!(want.len(), bits.len() / 2);
            check_block(
                &want,
                &to_planar(&bits, block),
                SEED + i as u64,
                || mapper(&cfg),
                &format!("block {block} differential {differential} invert {invert}"),
            );
        }
    }
}

#[test]
fn planar_waits_for_the_room_and_starts_again_after_a_reset() {
    let cfg = planar(4);
    let mut block = mapper(&cfg);
    assert_eq!(block.min_input(), 5);
    let bits = [1., 1., 0., 0., 1., 0., 1., 0.];
    // The first half is read without room; a bit of the second half is a symbol.
    let p = block.process(&bits, &mut []).unwrap();
    assert_eq!((p.consumed, p.produced), (4, 0));
    let mut out = [ZERO; 3];
    let p = block.process(&bits[4..], &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (3, 3));
    block.reset();
    assert_eq!(block.min_input(), 5);
    let mut again = [ZERO; 4];
    let p = block.process(&bits, &mut again).unwrap();
    assert_eq!((p.consumed, p.produced), (8, 4));
    assert_eq!(again[..3], out);
    let signs: Vec<_> = again.iter().map(|v| (v.re < 0.0, v.im < 0.0)).collect();
    // Bit 1 is the positive level.
    assert_eq!(
        signs,
        [(false, false), (false, true), (true, false), (true, true)]
    );
}

#[test]
fn planar_is_defined_for_qpsk_and_bpsk() {
    let name = |cfg: &SymbolMapConfig| match cfg.validate() {
        Err(Error::InvalidParameter { name, .. } | Error::OutOfRange { name, .. }) => name,
        other => panic!("{other:?}"),
    };
    assert_eq!(name(&planar(0)), "planar_block");
    assert_eq!(name(&planar(65_537)), "planar_block");
    planar(65_536).validate().unwrap();
    for constellation in [
        SymbolMapConstellation::Psk8,
        SymbolMapConstellation::Qam16,
        SymbolMapConstellation::Qam1024,
    ] {
        let cfg = SymbolMapConfig {
            constellation,
            ..planar(8)
        };
        assert_eq!(name(&cfg), "bit_order");
    }
    // One bit per symbol: the order says nothing, with a block length or without.
    let bits = hard_bits(100, SEED);
    for block in [0, 8] {
        let bpsk = SymbolMapConfig {
            constellation: SymbolMapConstellation::Bpsk,
            ..planar(block)
        };
        let one = SymbolMapConfig {
            constellation: SymbolMapConstellation::Bpsk,
            ..SymbolMapConfig::default()
        };
        assert_eq!(mapper(&bpsk).min_input(), 1);
        same_bits(
            &run_block(&mut mapper(&one), &bits, None),
            &run_block(&mut mapper(&bpsk), &bits, None),
            "bpsk",
        );
        assert_eq!(
            SymbolMapBlock::<VecStorage>::storage_bytes(&bpsk, rate(2000)).unwrap(),
            0
        );
    }
    // The defaults: interleaved, no storage.
    let default = SymbolMapConfig::default();
    assert_eq!(
        (default.bit_order, default.planar_block),
        (BitOrder::Interleaved, 0)
    );
    let bytes = SymbolMapBlock::<VecStorage>::storage_bytes(&planar(1536), rate(2000)).unwrap();
    assert_eq!(bytes, 4 * 1536);
    check_exact_storage(bytes, |arena| {
        SymbolMapBlock::new(&planar(1536), rate(2000), arena).map(|_| ())
    });
}

/// `map_index(n)` is the symbol that changes with bit `n`; the symbols are evenly spaced as in the
/// interleaved order.
#[test]
fn the_index_mapping_of_planar_goes_to_the_symbol_of_the_bit() {
    let cfg = planar(12);
    let bits = hard_bits(96, SEED);
    let block = mapper(&cfg);
    let plain = run_block(&mut mapper(&cfg), &bits, None);
    for n in 0..bits.len() {
        let mut other = bits.clone();
        other[n] = 1.0 - other[n];
        let changed = run_block(&mut mapper(&cfg), &other, None);
        let m = plain
            .iter()
            .zip(&changed)
            .position(|(a, b)| a != b)
            .unwrap();
        assert_eq!(block.map_index(n as u64), m as u64, "bit {n}");
    }
    assert_eq!(block.input_position(3), None);
    let plain = mapper(&SymbolMapConfig {
        bit_order: BitOrder::Interleaved,
        ..cfg
    });
    assert_eq!(plain.input_position(3), None);
    assert_eq!((plain.map_index(4), plain.map_index(5)), (2, 3));
}

// ---------------------------------------------------------------------------------------------
// subcarrier_map

const ACTIVE: [CarrierRange; 2] = [
    CarrierRange {
        first: -26,
        last: -3,
    },
    CarrierRange {
        first: -1,
        last: 25,
    },
];

fn small_map() -> SubcarrierMapConfig<'static> {
    SubcarrierMapConfig {
        fft_size: 64,
        active: &ACTIVE,
        frame_len: 3,
        ..SubcarrierMapConfig::default()
    }
}

fn map_new(cfg: &SubcarrierMapConfig<'_>) -> SubcarrierMapBlock<VecStorage> {
    SubcarrierMapBlock::new(cfg, &mut VecStorage).unwrap()
}

/// Runs a block onto lanes over `x` in the chunks of `chunks` with an output of `room` steps.
fn onto_lanes<B: Block<In = C32, Out = sdrk_blocks::Lanes<C32>>>(
    block: &mut B,
    width: usize,
    x: &[C32],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn FnMut() -> usize,
) -> (Vec<C32>, Vec<u32>) {
    let (mut data, mut tags) = (Vec::new(), Vec::new());
    // What the block does not write must not come out as zeros by chance.
    let junk = C32::new(f32::NAN, f32::NAN);
    let mut at = 0;
    while at < x.len() {
        let end = (at + chunks.next().unwrap()).min(x.len());
        let mut stuck = 0;
        while at < end {
            let steps = if stuck > 0 { 1 } else { room() };
            let (mut buf, mut tag_buf) = (vec![junk; steps * width], vec![7; steps]);
            let out = LanesMut::new(&mut buf, &mut tag_buf, width).unwrap();
            let p = block.process(&x[at..end], out).unwrap();
            data.extend_from_slice(&buf[..p.produced * width]);
            tags.extend_from_slice(&tag_buf[..p.produced]);
            at += p.consumed;
            stuck = if p.consumed == 0 { stuck + 1 } else { 0 };
            assert!(stuck < 2, "no progress with a step of room");
        }
    }
    (data, tags)
}

fn map_all(cfg: &SubcarrierMapConfig<'_>, x: &[C32]) -> (Vec<C32>, Vec<u32>) {
    onto_lanes(
        &mut map_new(cfg),
        cfg.fft_size,
        x,
        &mut std::iter::repeat(usize::MAX / 2),
        &mut || 8,
    )
}

#[test]
fn subcarrier_map_scatters_the_golden_steps() {
    let case = golden::load("subcarrier_map", "dab_mode1").unwrap();
    let cfg = dab::subcarrier_map();
    assert_eq!(cfg.fft_size as u64, case.param_u64("fft_size").unwrap());
    assert_eq!(
        cfg.carriers().unwrap() as u64,
        case.param_u64("carriers").unwrap()
    );
    let (data, tags) = map_all(&cfg, cf32(&case, "input"));
    assert_eq!(bits_of(&data), bits_of(cf32(&case, "expected")));
    assert_eq!(tags, [START, 1]);
    // The lanes one by one, by the written table.
    let input: Vec<C32> = (0..1536).map(|i| C32::new(i as f32 + 1.0, 0.0)).collect();
    let (data, _) = map_all(&cfg, &input);
    for (i, &lane) in i32s(&case, "lane").iter().enumerate() {
        assert_eq!(data[lane as usize], input[i], "value {i}");
    }
}

#[test]
fn subcarrier_map_counts_the_steps_of_a_frame() {
    let cfg = small_map();
    let k = cfg.carriers().unwrap();
    assert_eq!(k, 50);
    let x = noise(k * 7, SEED);
    let mut block = map_new(&cfg);
    let mut forever = std::iter::repeat(usize::MAX / 2);
    let (data, tags) = onto_lanes(&mut block, 64, &x[..k * 7 - 1], &mut forever, &mut || 8);
    assert_eq!(tags, [START, 1, 2, START, 1, 2]);
    // The guard carriers and carriers 0 and -2 are +0.
    for step in data.chunks(64) {
        for lane in (26..38).chain([0, 62]) {
            assert_eq!(bits_of(&step[lane..=lane]), [(0, 0)], "lane {lane}");
        }
    }
    // A reset drops the values that wait and starts a frame.
    block.reset();
    let (again, tags) = onto_lanes(&mut block, 64, &x[..k], &mut forever, &mut || 8);
    assert_eq!((bits_of(&again), tags), (bits_of(&data[..64]), vec![START]));
    for (frame_len, want) in [(0, [0; 3]), (1, [START; 3]), (65_536, [START, 1, 2])] {
        assert_eq!(
            map_all(&SubcarrierMapConfig { frame_len, ..cfg }, &x[..3 * k]).1,
            want
        );
    }
    // The last index of the longest frame uses all 16 bits.
    let cfg = SubcarrierMapConfig {
        fft_size: 16,
        active: &[CarrierRange { first: 1, last: 1 }],
        frame_len: 65_536,
        ..cfg
    };
    let tags = map_all(&cfg, &vec![ZERO; 65_538]).1;
    assert_eq!(tags[65_534..], [65_534, 65_535, START, 1]);
}

/// The last value of a step stays in the input until there is room.
#[test]
fn subcarrier_map_holds_no_finished_step() {
    let cfg = small_map();
    let x = noise(50, SEED + 1);
    let mut block = map_new(&cfg);
    let none = |b: &mut SubcarrierMapBlock<VecStorage>, x: &[C32]| {
        let p = b
            .process(x, LanesMut::new(&mut [], &mut [], 64).unwrap())
            .unwrap();
        (p.consumed, p.produced)
    };
    assert_eq!(none(&mut block, &x), (49, 0));
    assert_eq!(none(&mut block, &x[49..]), (0, 0));
    let (mut data, mut tags) = ([ZERO; 64], [0]);
    let p = block
        .process(&x[49..], LanesMut::new(&mut data, &mut tags, 64).unwrap())
        .unwrap();
    assert_eq!((p.consumed, p.produced, tags[0]), (1, 1, START));
    assert_eq!(bits_of(&data), bits_of(&map_all(&cfg, &x).0));
    assert_eq!(block.min_input(), 50);
}

#[test]
fn subcarrier_map_does_not_depend_on_the_chunks_nor_on_the_room() {
    let bits = SubcarrierMapConfig {
        fft_size: 64,
        active: &[CarrierRange {
            first: -16,
            last: 16,
        }],
        permutation: Permutation::BitReverse,
        ..SubcarrierMapConfig::default()
    };
    for (cfg, steps) in [(small_map(), 60), (bits, 90), (dab::subcarrier_map(), 5)] {
        let x = noise(cfg.carriers().unwrap() * steps, SEED + 2);
        let want = map_all(&cfg, &x);
        assert_eq!(want.1.len(), steps);
        for (i, plan) in twenty_plans(SEED).into_iter().enumerate() {
            let mut rng = Pcg32::new(SEED + 3, i as u64);
            let mut sizes = plan.sizes();
            let got = onto_lanes(
                &mut map_new(&cfg),
                cfg.fft_size,
                &x,
                &mut sizes,
                &mut || rng.below(4) as usize,
            );
            same_bits(&want.1, &got.1, &format!("tags {plan:?}"));
            assert_eq!(bits_of(&want.0), bits_of(&got.0), "{plan:?}");
        }
    }
}

#[test]
fn subcarrier_map_rejects_what_it_cannot_map() {
    let name = |cfg: SubcarrierMapConfig<'_>| match SubcarrierMapBlock::new(&cfg, &mut VecStorage) {
        Err(Error::InvalidParameter { name, .. } | Error::OutOfRange { name, .. }) => name,
        other => panic!("{other:?}"),
    };
    let ok = small_map();
    for fft_size in [0, 8, 48, 131_072] {
        assert_eq!(name(SubcarrierMapConfig { fft_size, ..ok }), "fft_size");
        assert!(
            SubcarrierMapBlock::<VecStorage>::storage_bytes(&SubcarrierMapConfig {
                fft_size,
                ..ok
            })
            .is_err()
        );
    }
    assert_eq!(
        name(SubcarrierMapConfig {
            frame_len: 65_537,
            ..ok
        }),
        "frame_len"
    );
    for active in [
        &[CarrierRange {
            first: -33,
            last: 0,
        }][..],
        &[CarrierRange { first: 0, last: 32 }],
        &[CarrierRange { first: 3, last: 2 }],
        &[CarrierRange { first: 0, last: 0 }],
        &[
            CarrierRange { first: 1, last: 5 },
            CarrierRange { first: 5, last: 9 },
        ],
    ] {
        assert_eq!(
            name(SubcarrierMapConfig { active, ..ok }),
            "active",
            "{active:?}"
        );
    }
    let lcg = Lcg {
        a: 13,
        c: 511,
        modulus: 2048,
        keep_min: 256,
        keep_max: 1792,
        skip: 1024,
    };
    for permutation in [
        // 50 carriers are not a power of two.
        Permutation::BitReverse,
        Permutation::Table(&[0, 1, 2]),
        Permutation::Table(&[0; 50]),
        // The modulus is not the size.
        Permutation::Lcg(lcg),
    ] {
        assert_eq!(
            name(SubcarrierMapConfig { permutation, ..ok }),
            "permutation"
        );
    }
    // A width of the output that is not the size.
    let (mut data, mut tags) = ([ZERO; 32], [0]);
    assert!(matches!(
        map_new(&ok).process(&[], LanesMut::new(&mut data, &mut tags, 32).unwrap()),
        Err(Error::Core(sdrk_core::Error::LengthMismatch {
            expected: 64,
            got: 32
        }))
    ));
    // Storage, rate and timing.
    for cfg in [ok, dab::subcarrier_map()] {
        let k = cfg.carriers().unwrap();
        let bytes = SubcarrierMapBlock::<VecStorage>::storage_bytes(&cfg).unwrap();
        assert_eq!(bytes, 10 * k);
        check_exact_storage(bytes, |arena| {
            SubcarrierMapBlock::new(&cfg, arena).map(|_| ())
        });
        let block = map_new(&cfg);
        let t = block.timing();
        assert_eq!((t.ratio.num(), t.ratio.den()), (1, k as u64));
        assert_eq!((t.kind, t.delay), (RatioKind::Constant, Delay::ZERO));
        assert_eq!(
            SubcarrierMapBlock::<VecStorage>::rate_out(&cfg, rate(1_536_000)).unwrap(),
            Rate::new(1_536_000, k as u64).unwrap()
        );
        assert_eq!((block.width(), block.carriers()), (cfg.fft_size, k));
        let k = k as u64;
        assert_eq!(
            [0, k - 1, k, 5 * k - 1].map(|n| block.map_index(n)),
            [0, 0, 1, 4]
        );
    }
}

// ---------------------------------------------------------------------------------------------
// ifft

/// Runs a block of lanes over whole steps, in calls of `chunk` steps.
fn ifft_steps(
    cfg: IfftConfig,
    n: usize,
    x: &[C32],
    tags: &[u32],
    chunk: usize,
) -> (Vec<C32>, Vec<u32>) {
    let mut block = IfftBlock::new(&cfg, n, &mut VecStorage).unwrap();
    let (mut data, mut out_tags) = (vec![ZERO; x.len()], vec![0; tags.len()]);
    for (((x, t), y), u) in x
        .chunks(n * chunk)
        .zip(tags.chunks(chunk))
        .zip(data.chunks_mut(n * chunk))
        .zip(out_tags.chunks_mut(chunk))
    {
        let p = block
            .process(
                LanesRef::new(x, t, n).unwrap(),
                LanesMut::new(y, u, n).unwrap(),
            )
            .unwrap();
        assert_eq!((p.consumed, p.produced), (t.len(), t.len()));
    }
    (data, out_tags)
}

#[test]
fn ifft_is_the_kernel_step_by_step() {
    for n in [16usize, 64, 2048] {
        let steps = 20;
        let x = noise(n * steps, SEED + n as u64);
        let tags: Vec<u32> = (0..steps as u32).map(|i| START ^ i).collect();
        let mut twiddles = vec![ZERO; n / 2];
        let plan = FftPlan::<C32, _>::new(n, &mut twiddles[..]).unwrap();
        for shift in [false, true] {
            for (scale, factor) in [
                (FftScaling::Inverse, 1.0f32),
                (FftScaling::Unitary, (n as f64).sqrt() as f32),
                (FftScaling::None, n as f32),
            ] {
                let cfg = IfftConfig { shift, scale };
                let mut want = x.clone();
                for step in want.chunks_mut(n) {
                    if shift {
                        step.rotate_left(n / 2);
                    }
                    Sdrk.fft(&plan, step, Direction::Inverse, Scaling::Default)
                        .unwrap();
                    if scale != FftScaling::Inverse {
                        for v in step {
                            *v = C32::new(v.re * factor, v.im * factor);
                        }
                    }
                }
                for chunk in [1, 3, steps] {
                    let (got, got_tags) = ifft_steps(cfg, n, &x, &tags, chunk);
                    assert_eq!(bits_of(&got), bits_of(&want), "{n} {cfg:?}");
                    assert_eq!(got_tags, tags);
                }
            }
        }
    }
}

#[test]
fn ifft_does_not_depend_on_the_chunks_nor_on_the_room() {
    for (n, steps, shift, scale) in [
        (16usize, 300usize, false, FftScaling::Inverse),
        (64, 90, true, FftScaling::Unitary),
        (2048, 9, false, FftScaling::Inverse),
        (2048, 9, true, FftScaling::None),
    ] {
        let cfg = IfftConfig { shift, scale };
        let x = noise(n * steps, SEED + 4);
        let tags: Vec<u32> = (0..steps as u32).map(|i| START ^ i).collect();
        let want = ifft_steps(cfg, n, &x, &tags, steps);
        for (i, plan) in twenty_plans(SEED).into_iter().enumerate() {
            let mut rng = Pcg32::new(SEED + 5, i as u64);
            let mut sizes = plan.sizes();
            let mut block = IfftBlock::new(&cfg, n, &mut VecStorage).unwrap();
            let (mut data, mut out_tags) = (Vec::new(), Vec::new());
            let (mut at, mut end) = (0, 0);
            while end < steps {
                end = (end + sizes.next().unwrap()).min(steps);
                while at < end {
                    let room = rng.below(5) as usize;
                    // What the block does not write must not come out as zeros by chance.
                    let mut y = vec![C32::new(f32::NAN, f32::NAN); room * n];
                    let mut u = vec![7; room];
                    let p = block
                        .process(
                            LanesRef::new(&x[at * n..end * n], &tags[at..end], n).unwrap(),
                            LanesMut::new(&mut y, &mut u, n).unwrap(),
                        )
                        .unwrap();
                    let done = room.min(end - at);
                    assert_eq!((p.consumed, p.produced), (done, done), "{plan:?}");
                    data.extend_from_slice(&y[..done * n]);
                    out_tags.extend_from_slice(&u[..done]);
                    at += done;
                }
            }
            assert_eq!(bits_of(&data), bits_of(&want.0), "{n} {cfg:?} {plan:?}");
            assert_eq!(out_tags, want.1, "{n} {cfg:?} {plan:?}");
        }
    }
}

/// One carrier is a complex exponential, by the formula of the description.
#[test]
fn ifft_turns_a_carrier_into_its_tone() {
    let n = 64usize;
    for k in [0i32, 1, 5, -1, -32, 31] {
        for (shift, lane) in [
            (false, k.rem_euclid(64) as usize),
            (true, (k + 32) as usize),
        ] {
            let mut x = vec![ZERO; n];
            x[lane] = C32::new(1.0, 0.0);
            let cfg = IfftConfig {
                shift,
                scale: FftScaling::None,
            };
            let (y, _) = ifft_steps(cfg, n, &x, &[0], 1);
            for (i, v) in y.iter().enumerate() {
                let phase = std::f64::consts::TAU * f64::from(k) * i as f64 / n as f64;
                let e = (f64::from(v.re) - phase.cos()).hypot(f64::from(v.im) - phase.sin());
                assert!(e < 1e-6, "carrier {k} sample {i}: {e}");
            }
        }
    }
}

#[test]
fn ifft_rejects_other_widths_and_a_short_output_leaves_steps() {
    for width in [0, 8, 48, 131_072] {
        assert!(matches!(
            IfftBlock::new(&IfftConfig::default(), width, &mut VecStorage),
            Err(Error::InvalidParameter { name: "width", .. })
        ));
        assert!(IfftBlock::<VecStorage>::storage_bytes(width).is_err());
    }
    let bytes = IfftBlock::<VecStorage>::storage_bytes(2048).unwrap();
    assert_eq!(bytes, 8 * 1024);
    check_exact_storage(bytes, |arena| {
        IfftBlock::new(&IfftConfig::default(), 2048, arena).map(|_| ())
    });
    let mut block = IfftBlock::new(&IfftConfig::default(), 16, &mut VecStorage).unwrap();
    let x = noise(48, SEED);
    let (mut data, mut tags) = (vec![ZERO; 32], [0; 2]);
    let p = block
        .process(
            LanesRef::new(&x, &[1, 2, 3], 16).unwrap(),
            LanesMut::new(&mut data, &mut tags, 16).unwrap(),
        )
        .unwrap();
    assert_eq!((p.consumed, p.produced, tags), (2, 2, [1, 2]));
    for (in_width, out_width) in [(32, 16), (16, 32)] {
        let x = noise(in_width, SEED);
        let (mut data, mut tags) = (vec![ZERO; out_width], [0]);
        let r = block.process(
            LanesRef::new(&x, &[0], in_width).unwrap(),
            LanesMut::new(&mut data, &mut tags, out_width).unwrap(),
        );
        assert!(matches!(
            r,
            Err(Error::Core(sdrk_core::Error::LengthMismatch {
                expected: 16,
                got: 32
            }))
        ));
    }
    assert!(matches!(
        block.set_param("scale", ParamValue::Choice(0)),
        Err(Error::ReadOnlyParameter)
    ));
}

// ---------------------------------------------------------------------------------------------
// from_lanes

fn writer(cfg: &FromLanesConfig<'_>) -> FromLanesBlock<VecStorage> {
    FromLanesBlock::new(cfg, &mut VecStorage).unwrap()
}

/// Runs a block over whole steps of width `n`: the calls take the numbers of steps of `chunks`
/// with an output of `room` samples.
fn from_steps(
    block: &mut FromLanesBlock<VecStorage>,
    x: &[C32],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn FnMut() -> usize,
) -> Vec<C32> {
    let n = block.width();
    // The tags are not read.
    let tags = vec![0xdead_beef; x.len() / n];
    let mut out = Vec::new();
    let mut at = 0;
    while at < tags.len() {
        let end = at.saturating_add(chunks.next().unwrap()).min(tags.len());
        while at < end {
            let room = room();
            let mut buf = vec![C32::new(f32::NAN, f32::NAN); room];
            let input = LanesRef::new(&x[at * n..end * n], &tags[at..end], n).unwrap();
            let p = block.process(input, &mut buf).unwrap();
            // It fills the output unless the input ends.
            assert!(p.produced == room || at + p.consumed == end);
            out.extend_from_slice(&buf[..p.produced]);
            at += p.consumed;
        }
    }
    out
}

fn write_all(cfg: &FromLanesConfig<'_>, x: &[C32]) -> Vec<C32> {
    let mut forever = std::iter::repeat(usize::MAX);
    from_steps(&mut writer(cfg), x, &mut forever, &mut || 1 << 16)
}

fn golden_symbols(name: &str, window_len: usize) {
    let case = golden::load("from_lanes", name).unwrap();
    let cfg = FromLanesConfig {
        window_len,
        ..dab::from_lanes()
    };
    for (param, value) in [
        ("fft_size", cfg.fft_size),
        ("guard_len", cfg.guard_len),
        ("window_len", window_len),
        ("null_len", cfg.frame[0].len as usize),
        ("symbols_per_frame", cfg.steps_per_frame().unwrap()),
    ] {
        assert_eq!(case.param_u64(param).unwrap(), value as u64, "{param}");
    }
    let pool = cf32(&case, "symbols");
    let Array::U8(order) = case.array("order").unwrap() else {
        panic!("order");
    };
    let steps: Vec<C32> = order
        .iter()
        .flat_map(|&s| pool[usize::from(s) * 2048..][..2048].iter().copied())
        .collect();
    let y = write_all(&cfg, &steps);
    assert_eq!(y.len() as u64, case.param_u64("samples").unwrap());
    let (starts, lens) = (i32s(&case, "section_start"), i32s(&case, "section_len"));
    let sections: Vec<C32> = starts
        .iter()
        .zip(lens)
        .flat_map(|(&s, &l)| y[s as usize..][..l as usize].iter().copied())
        .collect();
    let want = cf32(&case, "expected");
    assert_eq!(sections.len(), want.len());
    let first = bits_of(&sections)
        .iter()
        .zip(&bits_of(want))
        .position(|(a, b)| a != b);
    assert_eq!(first, None, "{name}");
}

#[test]
fn from_lanes_writes_the_golden_frame() {
    golden_symbols("dab_mode1", 0);
}

#[test]
fn from_lanes_writes_the_golden_edges() {
    golden_symbols("dab_mode1_window32", 32);
}

/// The samples of `steps` symbols by the description: every symbol with its two edges on its
/// own, added up in `f64`. Exact in the samples that one symbol alone gives.
fn model(cfg: &FromLanesConfig<'_>, x: &[C32]) -> Vec<(f64, f64)> {
    let (n, g, w) = (cfg.fft_size, cfg.guard_len, cfg.window_len);
    let one = [keep((n + g) as u32)];
    let frame = if cfg.frame.is_empty() {
        &one
    } else {
        cfg.frame
    };
    let mut out: Vec<(f64, f64)> = Vec::new();
    let mut at = 0;
    let mut segments = frame.iter().cycle();
    for step in x.chunks(n) {
        for s in segments.by_ref() {
            if s.keep {
                break;
            }
            at += s.len as usize;
        }
        out.resize(at + g + n + w, (0.0, 0.0));
        for i in 0..g + n + w {
            let v = match cfg.guard {
                Guard::Zp if i < g => continue,
                _ => step[(i + n - g) % n],
            };
            let edge = |i: usize| {
                let phase = std::f64::consts::PI * (2 * i + 1) as f64 / (2 * w) as f64;
                (1.0 - phase.cos()) / 2.0
            };
            let t = match i {
                i if i < w => edge(i),
                i if i >= g + n => edge(w - 1 - (i - g - n)),
                _ => 1.0,
            };
            out[at + i].0 += f64::from(v.re) * t;
            out[at + i].1 += f64::from(v.im) * t;
        }
        at += g + n;
    }
    // The last falling edge waits for the next step.
    out.truncate(at);
    out
}

/// Frames that begin and end with either segment, with silences shorter than an edge.
fn small_frames() -> Vec<Vec<FrameSegment>> {
    vec![
        vec![],
        vec![keep(80)],
        vec![drop(100), keep(80), keep(80)],
        vec![keep(80), drop(3), drop(2), keep(80), drop(9)],
        vec![drop(1), keep(80), drop(16), keep(80), keep(80)],
    ]
}

fn small_configs(frames: &[Vec<FrameSegment>]) -> Vec<FromLanesConfig<'_>> {
    let mut out = Vec::new();
    for frame in frames {
        for (guard, window_len) in [
            (Guard::Cp, 0),
            (Guard::Cp, 1),
            (Guard::Cp, 7),
            (Guard::Cp, 16),
            (Guard::Zp, 0),
        ] {
            out.push(FromLanesConfig {
                fft_size: 64,
                guard,
                guard_len: 16,
                frame,
                window_len,
            });
        }
    }
    out.push(FromLanesConfig {
        fft_size: 64,
        guard: Guard::None,
        ..FromLanesConfig::default()
    });
    out
}

#[test]
fn from_lanes_writes_the_symbols_of_the_model() {
    let frames = small_frames();
    let x = noise(64 * 9, SEED + 4);
    for cfg in small_configs(&frames) {
        let y = write_all(&cfg, &x);
        let want = model(&cfg, &x);
        assert_eq!(y.len(), want.len(), "{cfg:?}");
        for (i, (a, b)) in y.iter().zip(&want).enumerate() {
            let e = (f64::from(a.re) - b.0).hypot(f64::from(a.im) - b.1);
            // Without a window every sample is a copy.
            let limit = if cfg.window_len == 0 { 0.0 } else { 3e-7 };
            assert!(e <= limit, "{cfg:?} sample {i}: {e}");
        }
    }
    // An edge longer than the piece that is computed at a time.
    let cfg = FromLanesConfig {
        fft_size: 1024,
        guard: Guard::Cp,
        guard_len: 700,
        window_len: 700,
        ..FromLanesConfig::default()
    };
    let x = noise(1024 * 3, SEED + 5);
    for (a, b) in write_all(&cfg, &x).iter().zip(model(&cfg, &x)) {
        assert!((f64::from(a.re) - b.0).hypot(f64::from(a.im) - b.1) <= 3e-7);
    }
}

#[test]
fn from_lanes_does_not_depend_on_the_chunks_nor_on_the_room() {
    let frames = small_frames();
    let mut configs: Vec<_> = small_configs(&frames)
        .into_iter()
        .map(|c| (c, 40))
        .collect();
    configs.push((dab::from_lanes(), 3));
    configs.push((
        FromLanesConfig {
            window_len: 400,
            ..dab::from_lanes()
        },
        3,
    ));
    for (c, (cfg, steps)) in configs.iter().enumerate() {
        let x = noise(cfg.fft_size * steps, SEED + c as u64);
        let want = bits_of(&write_all(cfg, &x));
        for (i, plan) in twenty_plans(SEED).into_iter().enumerate() {
            let mut rng = Pcg32::new(SEED + 6, i as u64);
            let most = [1, 2, 5, 17, 80, 300, 5000][i % 7];
            let mut sizes = plan.sizes();
            let got = from_steps(&mut writer(cfg), &x, &mut sizes, &mut || {
                rng.below(most + 1) as usize
            });
            assert_eq!(bits_of(&got), want, "{cfg:?} {plan:?} room {most}");
        }
    }
}

#[test]
fn a_reset_of_from_lanes_starts_a_frame_without_an_edge() {
    let frames = small_frames();
    let x = noise(64 * 3, SEED + 7);
    for cfg in small_configs(&frames) {
        let want = bits_of(&write_all(&cfg, &x));
        for cut in [1, 5, 81, 90, 170, 190] {
            let mut block = writer(&cfg);
            let mut head = vec![ZERO; cut];
            let input = LanesRef::new(&x, &[0; 3], 64).unwrap();
            block.process(input, &mut head).unwrap();
            assert_eq!(bits_of(&head), want[..cut]);
            block.reset();
            let mut forever = std::iter::repeat(3);
            let again = from_steps(&mut block, &x, &mut forever, &mut || 1000);
            assert_eq!(bits_of(&again), want, "{cfg:?} after {cut}");
        }
    }
}

#[test]
fn from_lanes_rejects_what_it_cannot_write() {
    let name = |cfg: FromLanesConfig<'_>| match FromLanesBlock::new(&cfg, &mut VecStorage) {
        Err(Error::InvalidParameter { name, .. } | Error::OutOfRange { name, .. }) => name,
        other => panic!("{other:?}"),
    };
    let ok = FromLanesConfig {
        fft_size: 64,
        guard_len: 16,
        window_len: 16,
        ..FromLanesConfig::default()
    };
    ok.validate().unwrap();
    for fft_size in [0, 8, 48, 131_072] {
        assert_eq!(name(FromLanesConfig { fft_size, ..ok }), "fft_size");
    }
    assert_eq!(
        name(FromLanesConfig {
            guard_len: 65,
            ..ok
        }),
        "guard_len"
    );
    assert_eq!(
        name(FromLanesConfig {
            window_len: 17,
            ..ok
        }),
        "window_len"
    );
    assert_eq!(
        name(FromLanesConfig {
            guard: Guard::Zp,
            ..ok
        }),
        "window_len"
    );
    let none = FromLanesConfig {
        guard: Guard::None,
        ..ok
    };
    assert!(["guard_len", "guard"].contains(&name(none)));
    for frame in [&[drop(5)][..], &[keep(79)], &[keep(80), drop(0)]] {
        assert_eq!(name(FromLanesConfig { frame, ..ok }), "frame", "{frame:?}");
    }
    let x = noise(32, SEED);
    assert!(matches!(
        writer(&ok).process(LanesRef::new(&x, &[0], 32).unwrap(), &mut [ZERO; 8]),
        Err(Error::Core(sdrk_core::Error::LengthMismatch {
            expected: 64,
            got: 32
        }))
    ));
    assert!(matches!(
        writer(&ok).set_param("window_len", ParamValue::I64(0)),
        Err(Error::ReadOnlyParameter)
    ));
    // Storage, rate and timing.
    let frames = small_frames();
    for cfg in small_configs(&frames) {
        let bytes = FromLanesBlock::<VecStorage>::storage_bytes(&cfg).unwrap();
        assert_eq!(bytes, 4 * cfg.frame.len() + 16 * cfg.window_len);
        check_exact_storage(bytes, |arena| FromLanesBlock::new(&cfg, arena).map(|_| ()));
        let (len, kept) = if cfg.frame.is_empty() {
            (cfg.symbol_len() as u64, 1)
        } else {
            (
                cfg.frame.iter().map(|s| u64::from(s.len)).sum(),
                cfg.frame.iter().filter(|s| s.keep).count() as u64,
            )
        };
        let t = writer(&cfg).timing();
        assert_eq!(t.ratio, sdrk_kernels::Ratio::new(len, kept).unwrap());
        assert_eq!(t.kind == RatioKind::Constant, cfg.frame.is_empty());
        assert_eq!(t.delay, Delay::ZERO);
        assert_eq!(
            FromLanesBlock::<VecStorage>::rate_out(&cfg, rate(7000)).unwrap(),
            Rate::new(7000 * len, kept).unwrap()
        );
    }
}

/// `map_index(step)` is the first sample of the symbol: nothing before it changes with the step.
/// `input_position` runs from step to step over the samples of a symbol.
#[test]
fn the_index_mapping_of_from_lanes_goes_to_the_symbol() {
    let frames = small_frames();
    let x = noise(64 * 12, SEED + 8);
    for cfg in small_configs(&frames) {
        let block = writer(&cfg);
        let plain = write_all(&cfg, &x);
        // The guard interval zp is silence whatever the step holds.
        let quiet = if cfg.guard == Guard::Zp { 16 } else { 0 };
        for step in 0..12 {
            let mut other = x.clone();
            for v in &mut other[step * 64..][..64] {
                *v = -*v;
            }
            let changed = write_all(&cfg, &other);
            let first = plain
                .iter()
                .zip(&changed)
                .position(|(a, b)| a != b)
                .unwrap();
            let start = block.map_index(step as u64);
            assert_eq!(start + quiet, first as u64, "{cfg:?} step {step}");
            let len = cfg.symbol_len() as u64;
            for at in [0, 1, len - 1] {
                assert_eq!(
                    block.input_position(start + at).unwrap(),
                    Delay::new(step as u64 * len + at, len).unwrap(),
                    "{cfg:?} step {step} at {at}"
                );
            }
        }
    }
    // The silence belongs to the start of the symbol behind it.
    let cfg = FromLanesConfig {
        fft_size: 64,
        guard_len: 16,
        frame: &frames[2],
        ..FromLanesConfig::default()
    };
    let block = writer(&cfg);
    for (sample, step) in [(0, 0), (99, 0), (260, 2), (359, 2), (360, 2)] {
        assert_eq!(
            block.input_position(sample),
            Some(Delay::new(step * 80, 80).unwrap())
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Extremes

#[test]
fn extremes_pass_through() {
    // Empty input and no room.
    let mut none: [C32; 0] = [];
    let mut map = map_new(&small_map());
    let mut ifft = IfftBlock::new(&IfftConfig::default(), 64, &mut VecStorage).unwrap();
    let window = FromLanesConfig {
        fft_size: 64,
        guard_len: 16,
        window_len: 8,
        ..FromLanesConfig::default()
    };
    let mut from = writer(&window);
    let empty = LanesRef::new(&[], &[], 64).unwrap();
    let mut symbols = mapper(&planar(4));
    for p in [
        symbols.process(&[], &mut [ZERO; 4]).unwrap(),
        map.process(&[], LanesMut::new(&mut [], &mut [], 64).unwrap())
            .unwrap(),
        ifft.process(empty, LanesMut::new(&mut [], &mut [], 64).unwrap())
            .unwrap(),
        from.process(empty, &mut [ZERO; 10]).unwrap(),
        from.process(LanesRef::new(&[ZERO; 64], &[0], 64).unwrap(), &mut none)
            .unwrap(),
    ] {
        assert_eq!((p.consumed, p.produced), (0, 0));
    }
    // Silence stays silence.
    let silence = vec![ZERO; 64 * 3];
    assert!(
        map_all(&small_map(), &silence[..150])
            .0
            .iter()
            .all(|v| *v == ZERO)
    );
    let cfg = IfftConfig::default();
    assert!(
        ifft_steps(cfg, 64, &silence, &[0; 3], 3)
            .0
            .iter()
            .all(|v| *v == ZERO)
    );
    assert!(write_all(&window, &silence).iter().all(|v| *v == ZERO));
    // Full scale: the edges of a constant add up to it.
    let full = vec![C32::new(1.0, -1.0); 64 * 3];
    for v in &write_all(&window, &full)[8..] {
        assert!(
            (v.re - 1.0).abs() < 1e-6 && (v.im + 1.0).abs() < 1e-6,
            "{v}"
        );
    }
    let mut big = vec![ZERO; 64];
    big[3] = C32::new(f32::MAX, 0.0);
    assert!(
        ifft_steps(cfg, 64, &big, &[0], 1)
            .0
            .iter()
            .all(|v| v.re.is_finite())
    );
    // NaN and infinity stay in their lane, their step and their edge.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = noise(150, SEED + 9);
        x[50 + 7] = C32::new(bad, 0.0);
        let (data, _) = map_all(&small_map(), &x);
        let hits: Vec<usize> = (0..data.len())
            .filter(|&i| !data[i].re.is_finite())
            .collect();
        // Value 7 is carrier -19.
        assert_eq!(hits, [64 + 64 - 19]);
        let mut x = noise(64 * 3, SEED + 9);
        x[64 + 2] = C32::new(bad, 0.0);
        let (data, _) = ifft_steps(cfg, 64, &x, &[0; 3], 3);
        assert!(
            data[..64]
                .iter()
                .chain(&data[128..])
                .all(|v| v.re.is_finite())
        );
        let y = write_all(&window, &x);
        let hits: Vec<usize> = (0..y.len()).filter(|&i| !y[i].re.is_finite()).collect();
        // In the symbol, and in the falling edge behind it.
        assert_eq!(hits, [80 + 16 + 2, 160 + 2]);
    }
    // Every bit is a sign: 1 above 0, everything else 0.
    let odd = [
        f32::NAN,
        2.0,
        -1.0,
        f32::INFINITY,
        1.0,
        f32::NEG_INFINITY,
        0.0,
        1e-30,
    ];
    let hard = odd.map(|b| if b > 0.0 { 1.0 } else { 0.0 });
    let run = |x: &[f32]| run_block(&mut mapper(&planar(4)), x, None);
    same_bits(&run(&hard), &run(&odd), "bits");
}
