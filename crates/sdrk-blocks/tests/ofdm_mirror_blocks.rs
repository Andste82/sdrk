//! The transmit blocks of OFDM in front of their receive blocks with the same parameters: the
//! input comes back (seed 995), exact where the pair only copies, otherwise within the rounding
//! that the test states.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::similar_names
)]

mod common;
#[path = "common/dab.rs"]
mod dab;

use common::{VecStorage, rate, run_block};
use sdrk_blocks::{
    BitOrder, Block, CarrierRange, FftBlock, FftConfig, FftScaling, FrameSegment, FromLanesBlock,
    FromLanesConfig, Guard, IfftBlock, IfftConfig, Lanes, LanesMut, LanesRef, Lcg, Permutation,
    SubcarrierDemapConfig, SubcarrierDemapLanesBlock, SubcarrierMapBlock, SubcarrierMapConfig,
    SymbolDemapBlock, SymbolDemapConfig, SymbolDemapConstellation, SymbolMapBlock, SymbolMapConfig,
    SymbolMapConstellation, ToLanesBlock, ToLanesConfig,
};
use sdrk_kernels::C32;
use sdrk_proto::dab::MODE_I;
use sdrk_testkit::Pcg32;

const SEED: u64 = 995;
const START: u32 = 0x8000_0000;

fn noise(n: usize, seed: u64) -> Vec<C32> {
    let mut rng = Pcg32::new(seed, 3);
    (0..n)
        .map(|_| C32::new(rng.normal() as f32 * 0.5, rng.normal() as f32 * 0.5))
        .collect()
}

fn bits_of(v: &[C32]) -> Vec<(u32, u32)> {
    v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect()
}

/// All of `x` through a block from lanes to lanes.
fn lanes<B: Block<In = Lanes<C32>, Out = Lanes<C32>>>(
    block: &mut B,
    (x, tags): (&[C32], &[u32]),
    (from, to): (usize, usize),
) -> (Vec<C32>, Vec<u32>) {
    let (mut y, mut t) = (vec![C32::default(); tags.len() * to], vec![0; tags.len()]);
    let p = block
        .process(
            LanesRef::new(x, tags, from).unwrap(),
            LanesMut::new(&mut y, &mut t, to).unwrap(),
        )
        .unwrap();
    assert_eq!((p.consumed, p.produced), (tags.len(), tags.len()));
    (y, t)
}

#[test]
fn symbol_demap_reads_the_bits_of_symbol_map() {
    let mut rng = Pcg32::new(SEED, 1);
    for (qpsk, bit_order, planar_block) in [
        (true, BitOrder::Planar, 1),
        (true, BitOrder::Planar, 48),
        (true, BitOrder::Planar, MODE_I.carriers),
        (true, BitOrder::Interleaved, 0),
        (false, BitOrder::Planar, 48),
    ] {
        for invert in [false, true] {
            let bits: Vec<f32> = (0..4 * MODE_I.carriers)
                .map(|_| rng.below(2) as f32)
                .collect();
            let map = SymbolMapConfig {
                constellation: if qpsk {
                    SymbolMapConstellation::Qpsk
                } else {
                    SymbolMapConstellation::Bpsk
                },
                invert,
                bit_order,
                planar_block,
                ..SymbolMapConfig::default()
            };
            let demap = SymbolDemapConfig {
                constellation: if qpsk {
                    SymbolDemapConstellation::Qpsk
                } else {
                    SymbolDemapConstellation::Bpsk
                },
                invert,
                bit_order,
                planar_block,
                ..SymbolDemapConfig::default()
            };
            let mut mapper = SymbolMapBlock::new(&map, rate(2000), &mut VecStorage).unwrap();
            let mut demapper =
                SymbolDemapBlock::<C32, _>::new(&demap, rate(1000), &mut VecStorage).unwrap();
            let soft = run_block(&mut demapper, &run_block(&mut mapper, &bits, None), None);
            let hard: Vec<f32> = soft.iter().map(|&s| f32::from(u8::from(s > 0.0))).collect();
            assert_eq!(hard, bits, "{map:?}");
        }
    }
}

/// Every form of the permutation, with the values and the tags exact.
#[test]
fn subcarrier_demap_gathers_what_subcarrier_map_scatters() {
    let ranges = [
        CarrierRange {
            first: -26,
            last: -2,
        },
        CarrierRange { first: 0, last: 26 },
    ];
    let half = [CarrierRange {
        first: -16,
        last: 16,
    }];
    // The active carriers in a shuffled order.
    let mut rng = Pcg32::new(SEED, 2);
    let mut table: Vec<u16> = (0..52).collect();
    for i in (1..table.len()).rev() {
        table.swap(i, rng.below(i as u32 + 1) as usize);
    }
    let lcg = Lcg {
        a: 5,
        c: 3,
        modulus: 64,
        keep_min: 8,
        keep_max: 56,
        skip: 32,
    };
    let around = [CarrierRange {
        first: -24,
        last: 24,
    }];
    let base = SubcarrierMapConfig {
        fft_size: 64,
        frame_len: 4,
        ..SubcarrierMapConfig::default()
    };
    let configs = [
        base,
        SubcarrierMapConfig {
            skip_dc: false,
            ..base
        },
        SubcarrierMapConfig {
            active: &ranges,
            skip_dc: false,
            ..base
        },
        SubcarrierMapConfig {
            active: &half,
            permutation: Permutation::BitReverse,
            ..base
        },
        SubcarrierMapConfig {
            active: &ranges,
            skip_dc: false,
            permutation: Permutation::Table(&table),
            ..base
        },
        SubcarrierMapConfig {
            active: &around,
            permutation: Permutation::Lcg(lcg),
            ..base
        },
        dab::subcarrier_map(),
    ];
    for cfg in configs {
        let (n, k) = (cfg.fft_size, cfg.carriers().unwrap());
        let steps = 9;
        let x = noise(k * steps, SEED);
        let mut map = SubcarrierMapBlock::new(&cfg, &mut VecStorage).unwrap();
        let (mut y, mut tags) = (vec![C32::default(); n * steps], vec![0; steps]);
        let out = LanesMut::new(&mut y, &mut tags, n).unwrap();
        assert_eq!(map.process(&x, out).unwrap().produced, steps);
        let want: Vec<u32> = (0..steps)
            .map(|i| match i % cfg.frame_len {
                0 => START,
                i => i as u32,
            })
            .collect();
        assert_eq!(tags, want);
        let demap = SubcarrierDemapConfig {
            output: sdrk_blocks::DemapOutput::Lanes,
            active: cfg.active,
            skip_dc: cfg.skip_dc,
            permutation: cfg.permutation,
        };
        let mut demap = SubcarrierDemapLanesBlock::new(&demap, n, &mut VecStorage).unwrap();
        let (back, back_tags) = lanes(&mut demap, (&y, &tags), (n, k));
        assert_eq!(bits_of(&back), bits_of(&x), "{cfg:?}");
        assert_eq!(back_tags, tags);
    }
}

/// `fft` and `ifft` with factors whose product is `1 / N`. The two transforms and their
/// factors round: 130 dB for these sizes.
#[test]
fn fft_gives_back_the_carriers_of_ifft() {
    for n in [16usize, 256, 2048] {
        let steps = 4;
        let x = noise(n * steps, SEED + n as u64);
        let tags = [START, 1, 2, START];
        for shift in [false, true] {
            for (tx, rx) in [
                (FftScaling::Inverse, FftScaling::None),
                (FftScaling::Unitary, FftScaling::Unitary),
                (FftScaling::None, FftScaling::Inverse),
            ] {
                let mut ifft =
                    IfftBlock::new(&IfftConfig { shift, scale: tx }, n, &mut VecStorage).unwrap();
                let mut fft =
                    FftBlock::new(&FftConfig { shift, scale: rx }, n, &mut VecStorage).unwrap();
                let (y, t) = lanes(&mut ifft, (&x, &tags), (n, n));
                let power = |v: &[C32]| v.iter().map(|c| f64::from(c.norm_sqr())).sum::<f64>();
                if tx == FftScaling::Unitary {
                    assert!((power(&y) / power(&x) - 1.0).abs() < 1e-5);
                }
                let (back, t) = lanes(&mut fft, (&y, &t), (n, n));
                assert_eq!(t, tags);
                let error: Vec<C32> = back.iter().zip(&x).map(|(a, b)| a - b).collect();
                let snr = 10.0 * (power(&x) / power(&error)).log10();
                assert!(snr >= 130.0, "{n} {shift} {tx:?}: {snr:.1} dB");
            }
        }
    }
}

/// Every guard and the pattern of DAB transmission mode I: the steps come back bit for bit with
/// the tags of their places, also behind a window on the edges, which the receiver does not
/// see.
#[test]
fn to_lanes_cuts_what_from_lanes_writes() {
    let symbol = FrameSegment {
        len: 80,
        keep: true,
    };
    let silence = FrameSegment {
        len: 30,
        keep: false,
    };
    let frame = [silence, symbol, symbol, silence, symbol];
    let mut configs = Vec::new();
    for (guard, guard_len, window_len, frame) in [
        (Guard::Cp, 16, 0, &[][..]),
        (Guard::Cp, 16, 16, &[]),
        (Guard::Cp, 16, 0, &frame),
        (Guard::Cp, 16, 5, &frame),
        (Guard::Zp, 16, 0, &[]),
        (Guard::Zp, 16, 0, &frame),
        (Guard::None, 0, 0, &[]),
    ] {
        let cfg = FromLanesConfig {
            fft_size: 64,
            guard,
            guard_len,
            frame,
            window_len,
        };
        configs.push((cfg, 11));
    }
    configs.push((dab::from_lanes(), 2 * MODE_I.symbols_per_frame));
    configs.push((
        FromLanesConfig {
            window_len: 32,
            ..dab::from_lanes()
        },
        2 * MODE_I.symbols_per_frame,
    ));
    for (cfg, steps) in configs {
        let n = cfg.fft_size;
        let x = noise(n * steps, SEED);
        let tags = vec![0; steps];
        let mut from = FromLanesBlock::new(&cfg, &mut VecStorage).unwrap();
        let mut y = vec![C32::default(); steps * (cfg.symbol_len() + MODE_I.null_len)];
        let p = from
            .process(LanesRef::new(&x, &tags, n).unwrap(), &mut y)
            .unwrap();
        assert_eq!(p.consumed, steps);
        let receiver = ToLanesConfig {
            fft_size: n,
            guard: cfg.guard,
            guard_len: cfg.guard_len,
            frame: cfg.frame,
            ..ToLanesConfig::default()
        };
        let mut to = ToLanesBlock::new(&receiver, &mut VecStorage).unwrap();
        let (mut back, mut back_tags) = (vec![C32::default(); n * (steps + 1)], vec![0; steps + 1]);
        let q = to
            .process(
                &y[..p.produced],
                LanesMut::new(&mut back, &mut back_tags, n).unwrap(),
            )
            .unwrap();
        assert_eq!((q.consumed, q.produced), (p.produced, steps), "{cfg:?}");
        assert_eq!(bits_of(&back[..n * steps]), bits_of(&x), "{cfg:?}");
        for (i, &tag) in back_tags[..steps].iter().enumerate() {
            let want = match cfg.steps_per_frame() {
                None => 0,
                Some(k) if i % k == 0 => START,
                Some(k) => (i % k) as u32,
            };
            assert_eq!(tag, want, "{cfg:?} step {i}");
        }
        // The samples of both blocks lie at the same places.
        for step in 0..steps as u64 {
            let start = from.map_index(step);
            assert_eq!(
                to.input_position(step),
                Some(sdrk_kernels::Delay::new(start, 1).unwrap())
            );
        }
    }
}
