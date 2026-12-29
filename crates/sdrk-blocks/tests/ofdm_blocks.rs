//! The blocks `ToLanesBlock`, `FftBlock`, `SubcarrierDemapBlock` and
//! `SubcarrierDemapLanesBlock`, and the planar order and `invert` of `SymbolDemapBlock` and
//! `SymbolMapBlock`.
//!
//! - Construction: every rejected parameter, exact storage.
//! - `to_lanes`: windows and tags against a model of the pattern, `window_offset`, `frame_start`
//!   during a symbol, backwards and repeated, 20 chunk plans with random output room (seed 937).
//! - `fft` equals the kernel call for call; `subcarrier_demap` against the written permutation,
//!   its tag packets, a full output on either port.
//! - Extremes: empty input, silence, full scale, NaN and infinity.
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

use common::{VecStorage, check_exact_storage, rate, same_bits, twenty_plans};
use sdrk_blocks::{
    BitOrder, Block, CarrierRange, DemapOutput, Error, FftBlock, FftConfig, FftScaling,
    FrameSegment, Guard, LanesMut, LanesRef, Lcg, Packet, ParamValue, Permutation,
    SubcarrierDemapBlock, SubcarrierDemapConfig, SubcarrierDemapLanesBlock, SymbolDemapBlock,
    SymbolDemapConfig, SymbolDemapConstellation, SymbolMapBlock, SymbolMapConfig,
    SymbolMapConstellation, ToLanesBlock, ToLanesConfig,
};
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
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

/// The sample `n` has the value `n`.
fn ramp(n: usize) -> Vec<C32> {
    (0..n).map(|i| C32::new(i as f32, 0.0)).collect()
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

/// Runs `to_lanes` over `x`: the calls take the chunks of `chunks` with an output of
/// `room` steps (0 included). What the block leaves in the input comes again.
fn to_lanes(
    block: &mut ToLanesBlock<VecStorage>,
    x: &[C32],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn FnMut() -> usize,
) -> (Vec<C32>, Vec<u32>) {
    let n = block.width();
    let (mut data, mut tags) = (Vec::new(), Vec::new());
    let mut buf = vec![C32::default(); n * 8];
    let mut tag_buf = [0u32; 8];
    let mut at = 0;
    while at < x.len() {
        let end = (at + chunks.next().unwrap()).min(x.len());
        let mut full = false;
        while at < end {
            let steps = if full { 1 } else { room() };
            let out = LanesMut::new(&mut buf[..steps * n], &mut tag_buf[..steps], n).unwrap();
            let p = block.process(&x[at..end], out).unwrap();
            assert!(p.produced <= steps);
            data.extend_from_slice(&buf[..p.produced * n]);
            tags.extend_from_slice(&tag_buf[..p.produced]);
            at += p.consumed;
            // Nothing read: the output was too small, and a step of room lets the block go on.
            assert!(p.consumed > 0 || steps == 0 || p.produced == steps || !full);
            full = p.consumed == 0;
        }
    }
    (data, tags)
}

fn all_at_once(block: &mut ToLanesBlock<VecStorage>, x: &[C32]) -> (Vec<C32>, Vec<u32>) {
    to_lanes(block, x, &mut std::iter::repeat(usize::MAX / 2), &mut || 8)
}

/// The first sample and the tag of every window of `cfg` that lies within `len` samples.
fn model(cfg: &ToLanesConfig<'_>, len: usize) -> Vec<(usize, u32)> {
    let mut out = Vec::new();
    let mut at = cfg.frame_start as usize;
    let one = [keep(cfg.symbol_len() as u32)];
    let frame = if cfg.frame.is_empty() {
        &one
    } else {
        cfg.frame
    };
    while at < len {
        let mut index = 0;
        for s in frame {
            if s.keep {
                let first = (at + cfg.guard_len).wrapping_add_signed(cfg.window_offset as isize);
                let tag = match index {
                    _ if cfg.frame.is_empty() => 0,
                    0 => START,
                    i => i,
                };
                if first + cfg.fft_size <= len {
                    out.push((first, tag));
                }
                index += 1;
            }
            at += s.len as usize;
        }
    }
    out
}

fn check_model(cfg: &ToLanesConfig<'_>, x: &[C32], data: &[C32], tags: &[u32], what: &str) {
    let want = model(cfg, x.len());
    let want_tags: Vec<u32> = want.iter().map(|w| w.1).collect();
    same_bits(&want_tags, tags, &format!("{what} tags"));
    let want: Vec<C32> = want
        .iter()
        .flat_map(|&(first, _)| x[first..first + cfg.fft_size].iter().copied())
        .collect();
    same_bits(&want, data, what);
}

#[test]
fn to_lanes_rejects_what_it_cannot_cut() {
    let good = ToLanesConfig {
        fft_size: 64,
        guard_len: 16,
        ..ToLanesConfig::default()
    };
    assert_eq!(good.validate(), Ok(()));
    let new = |cfg: &ToLanesConfig<'_>| ToLanesBlock::new(cfg, &mut VecStorage).err();
    let name = |e: Option<Error>| match e {
        Some(Error::InvalidParameter { name, .. } | Error::OutOfRange { name, .. }) => name,
        other => panic!("{other:?}"),
    };
    for fft_size in [0, 8, 63, 96, 131_072] {
        let cfg = ToLanesConfig {
            fft_size,
            guard_len: 0,
            ..good
        };
        assert_eq!(name(new(&cfg)), "fft_size", "{fft_size}");
    }
    for (cfg, want) in [
        (
            ToLanesConfig {
                guard_len: 65,
                ..good
            },
            "guard_len",
        ),
        (
            ToLanesConfig {
                guard: Guard::None,
                ..good
            },
            "guard_len",
        ),
        (
            ToLanesConfig {
                window_offset: 1,
                ..good
            },
            "window_offset",
        ),
        (
            ToLanesConfig {
                window_offset: -17,
                ..good
            },
            "window_offset",
        ),
        (
            ToLanesConfig {
                frame_start: u64::MAX,
                ..good
            },
            "frame_start",
        ),
        (
            ToLanesConfig {
                frame: &[drop(80)],
                ..good
            },
            "frame",
        ),
        (
            ToLanesConfig {
                frame: &[keep(80), keep(81)],
                ..good
            },
            "frame",
        ),
        (
            ToLanesConfig {
                frame: &[drop(0), keep(80)],
                ..good
            },
            "frame",
        ),
        (
            ToLanesConfig {
                frame: &[drop(1 << 31), keep(80)],
                ..good
            },
            "frame",
        ),
    ] {
        assert_eq!(name(new(&cfg)), want, "{cfg:?}");
    }
    // Both ends of the window are allowed, and the largest frame.
    for window_offset in [-16, 0] {
        assert!(
            new(&ToLanesConfig {
                window_offset,
                ..good
            })
            .is_none()
        );
    }
    let most = vec![keep(80); 65_536];
    assert!(
        new(&ToLanesConfig {
            frame: &most,
            ..good
        })
        .is_none()
    );
    let more = vec![keep(80); 65_537];
    assert_eq!(
        name(new(&ToLanesConfig {
            frame: &more,
            ..good
        })),
        "frame"
    );
    // The width of the output is the fft size.
    let mut block = ToLanesBlock::new(&good, &mut VecStorage).unwrap();
    let (mut data, mut tags) = ([C32::default(); 32], [0]);
    let out = LanesMut::new(&mut data, &mut tags, 32).unwrap();
    assert!(matches!(block.process(&[], out), Err(Error::Core(_))));
}

#[test]
fn to_lanes_cuts_the_frame_of_dab_mode_i() {
    let cfg = dab::to_lanes();
    assert_eq!(cfg.frame.len(), 77);
    assert_eq!(cfg.frame[0], drop(2656));
    assert!(cfg.frame[1..].iter().all(|s| *s == keep(2552)));
    let fs = rate(2_048_000);
    // 76 steps in 96 ms.
    let steps = ToLanesBlock::<VecStorage>::rate_out(&cfg, fs).unwrap();
    assert_eq!(steps, Rate::new(76_000, 96).unwrap());
    check_exact_storage(
        ToLanesBlock::<VecStorage>::storage_bytes(&cfg).unwrap(),
        |arena| ToLanesBlock::new(&cfg, arena).map(|_| ()),
    );

    let x = noise(2 * 196_608 + 6000, SEED);
    let mut block = ToLanesBlock::new(&cfg, &mut VecStorage).unwrap();
    assert_eq!(block.timing().kind, RatioKind::Variable);
    assert_eq!(block.min_input(), 2656 + 2552);
    let (data, tags) = all_at_once(&mut block, &x);
    assert_eq!(tags.len(), 153);
    assert_eq!((tags[0], tags[1], tags[75]), (START, 1, 75));
    assert_eq!((tags[76], tags[152]), (START, START));
    check_model(&cfg, &x, &data, &tags, "dab");
}

/// Patterns with and without a frame, windows at both ends, a start inside a chunk.
fn configs<'a>(frame: &'a [FrameSegment], split: &'a [FrameSegment]) -> [ToLanesConfig<'a>; 6] {
    let plain = ToLanesConfig {
        fft_size: 64,
        guard_len: 16,
        ..ToLanesConfig::default()
    };
    [
        plain,
        ToLanesConfig {
            guard: Guard::None,
            guard_len: 0,
            ..plain
        },
        ToLanesConfig {
            guard: Guard::Zp,
            window_offset: -16,
            frame_start: 333,
            ..plain
        },
        ToLanesConfig { frame, ..plain },
        ToLanesConfig {
            frame,
            window_offset: -7,
            frame_start: 1000,
            ..plain
        },
        ToLanesConfig {
            frame: split,
            guard_len: 64,
            window_offset: -64,
            ..plain
        },
    ]
}

#[test]
fn to_lanes_does_not_depend_on_the_chunks_nor_on_the_room() {
    let frame = [drop(75), keep(80), keep(80), drop(3), keep(80)];
    // A dropped run across the end of the frame.
    let split = [drop(10), keep(128), drop(200)];
    let x = noise(20_000, SEED + 1);
    for (c, cfg) in configs(&frame, &split).iter().enumerate() {
        let make = || ToLanesBlock::new(cfg, &mut VecStorage).unwrap();
        let (data, tags) = all_at_once(&mut make(), &x);
        check_model(cfg, &x, &data, &tags, &format!("config {c}"));
        for (k, plan) in twenty_plans(SEED).into_iter().enumerate() {
            let mut rng = Pcg32::new(SEED + k as u64, 5);
            let mut block = make();
            let got = to_lanes(&mut block, &x, &mut plan.sizes(), &mut || {
                (rng.next_u32() % 4) as usize
            });
            same_bits(&data, &got.0, &format!("config {c} {plan:?}"));
            same_bits(&tags, &got.1, &format!("config {c} {plan:?} tags"));
        }
    }
}

#[test]
fn to_lanes_keeps_the_last_sample_until_there_is_room() {
    let cfg = ToLanesConfig {
        fft_size: 16,
        guard_len: 4,
        window_offset: -1,
        ..ToLanesConfig::default()
    };
    let mut block = ToLanesBlock::new(&cfg, &mut VecStorage).unwrap();
    let x = ramp(40);
    let none = LanesMut::new(&mut [], &mut [], 16).unwrap();
    let p = block.process(&x, none).unwrap();
    // The window is samples 3 to 18.
    assert_eq!((p.consumed, p.produced), (18, 0));
    let none = LanesMut::new(&mut [], &mut [], 16).unwrap();
    let p = block.process(&x[18..], none).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
    let (mut data, mut tags) = ([C32::default(); 16], [9]);
    let out = LanesMut::new(&mut data, &mut tags, 16).unwrap();
    let p = block.process(&x[18..], out).unwrap();
    assert_eq!((p.consumed, p.produced), (20, 1));
    assert_eq!((data[0].re, data[15].re, tags[0]), (3.0, 18.0, 0));
    assert_eq!(block.position(), 38);
}

#[test]
fn frame_start_restarts_the_pattern() {
    let frame = [drop(10), keep(20), keep(20)];
    let cfg = ToLanesConfig {
        fft_size: 16,
        guard_len: 4,
        frame: &frame,
        ..ToLanesConfig::default()
    };
    let x = ramp(400);
    let mut block = ToLanesBlock::new(&cfg, &mut VecStorage).unwrap();
    // 45 samples: the first symbol is complete, the second is in progress.
    let (data, tags) = all_at_once(&mut block, &x[..45]);
    assert_eq!((data[0].re, &tags[..]), (14.0, &[START][..]));
    // Backwards: refused with the position, and nothing changes.
    assert_eq!(
        block.set_param("frame_start", ParamValue::I64(44)),
        Err(Error::OutOfRange {
            name: "frame_start",
            min: 45.0,
            max: i64::MAX as f64,
            got: 44.0
        })
    );
    // The value it has: nothing changes, although it is in the past.
    block.set_param("frame_start", ParamValue::I64(0)).unwrap();
    let mut same = ToLanesBlock::new(&cfg, &mut VecStorage).unwrap();
    all_at_once(&mut same, &x[..45]);
    let go_on = all_at_once(&mut same, &x[45..]);
    assert_eq!((go_on.0[0].re, go_on.1[0]), (34.0, 1));

    // During the symbol: it is lost, and the frame begins at sample 100.
    let mapped = block.map_index(400);
    block
        .set_param("frame_start", ParamValue::I64(100))
        .unwrap();
    assert_eq!(block.param("frame_start").unwrap(), ParamValue::I64(100));
    let (data, tags) = all_at_once(&mut block, &x[45..]);
    assert_eq!((data[0].re, data[16].re), (114.0, 134.0));
    assert_eq!(tags[..4], [START, 1, START, 1]);
    // 1 step before, then 300 samples of 50 with two symbols each.
    assert_eq!(tags.len(), 12);
    assert_eq!(block.map_index(400), 13);
    assert_ne!(mapped, 13);
    // At the position itself.
    block
        .set_param("frame_start", ParamValue::I64(400))
        .unwrap();
    // The construction's value is back after a reset.
    block.reset();
    assert_eq!(block.position(), 0);
    assert_eq!(block.param("frame_start").unwrap(), ParamValue::I64(0));
    let again = all_at_once(&mut block, &x);
    let fresh = all_at_once(&mut ToLanesBlock::new(&cfg, &mut VecStorage).unwrap(), &x);
    assert_eq!(again, fresh);
}

#[test]
fn window_offset_moves_from_the_next_symbol_on() {
    let cfg = ToLanesConfig {
        fft_size: 16,
        guard_len: 4,
        ..ToLanesConfig::default()
    };
    let x = ramp(60);
    let mut block = ToLanesBlock::new(&cfg, &mut VecStorage).unwrap();
    let mut got = all_at_once(&mut block, &x[..5]).0;
    assert!(matches!(
        block.set_param("window_offset", ParamValue::I64(-5)),
        Err(Error::OutOfRange { min: -4.0, .. })
    ));
    block
        .set_param("window_offset", ParamValue::I64(-3))
        .unwrap();
    got.extend(all_at_once(&mut block, &x[5..]).0);
    let firsts: Vec<f32> = got.chunks(16).map(|s| s[0].re).collect();
    assert_eq!(firsts, [4.0, 21.0, 41.0]);
}

/// Without a channel, a window inside the cyclic prefix turns every carrier by a phase that does
/// not change from symbol to symbol, so the phase steps stay.
#[test]
fn a_window_in_the_prefix_keeps_the_phase_steps() {
    let steps = |window_offset: i64| {
        let mut rng = Pcg32::new(SEED, 11);
        let mut x = Vec::new();
        for _ in 0..4 {
            let symbol: Vec<C32> = (0..2048)
                .map(|_| C32::new(rng.normal() as f32, rng.normal() as f32))
                .collect();
            x.extend_from_slice(&symbol[2048 - 504..]);
            x.extend_from_slice(&symbol);
        }
        let cfg = ToLanesConfig {
            fft_size: 2048,
            guard_len: 504,
            window_offset,
            ..ToLanesConfig::default()
        };
        let mut cut = ToLanesBlock::new(&cfg, &mut VecStorage).unwrap();
        let (data, tags) = all_at_once(&mut cut, &x);
        assert_eq!(tags.len(), 4);
        let mut fft = FftBlock::new(&FftConfig::default(), 2048, &mut VecStorage).unwrap();
        let mut out = vec![C32::default(); data.len()];
        let mut out_tags = [0; 4];
        fft.process(
            LanesRef::new(&data, &tags, 2048).unwrap(),
            LanesMut::new(&mut out, &mut out_tags, 2048).unwrap(),
        )
        .unwrap();
        (2048..out.len())
            .map(|i| out[i] * out[i - 2048].conj())
            .collect::<Vec<C32>>()
    };
    let (a, b) = (steps(0), steps(-252));
    let power: f32 = a.iter().map(C32::norm_sqr).sum();
    let error: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).norm_sqr()).sum();
    assert!(error < power * 1e-10, "{error} of {power}");
}

#[test]
fn fft_is_the_kernel_step_by_step() {
    for n in [16usize, 256, 2048] {
        let x = noise(3 * n, SEED + 2);
        let plan = FftPlan::<C32, _>::new(n, vec![C32::default(); n / 2]).unwrap();
        for (shift, scale, factor) in [
            (false, FftScaling::None, None),
            (true, FftScaling::None, None),
            (
                false,
                FftScaling::Unitary,
                Some((1.0 / (n as f64).sqrt()) as f32),
            ),
            (true, FftScaling::Inverse, Some((1.0 / n as f64) as f32)),
        ] {
            let mut want = x.clone();
            for step in want.chunks_exact_mut(n) {
                Sdrk.fft(&plan, step, Direction::Forward, Scaling::Default)
                    .unwrap();
                if shift {
                    step.rotate_left(n / 2);
                }
                if let Some(f) = factor {
                    for v in step {
                        *v = C32::new(v.re * f, v.im * f);
                    }
                }
            }
            let cfg = FftConfig { shift, scale };
            let mut block = FftBlock::new(&cfg, n, &mut VecStorage).unwrap();
            // Two steps of room, then the third step.
            let tags = [START, 7, u32::MAX];
            let mut got = vec![C32::default(); 3 * n];
            let mut got_tags = [0; 3];
            let input = LanesRef::new(&x, &tags, n).unwrap();
            let p = block
                .process(
                    input,
                    LanesMut::new(&mut got[..2 * n], &mut got_tags[..2], n).unwrap(),
                )
                .unwrap();
            assert_eq!((p.consumed, p.produced), (2, 2));
            let p = block
                .process(
                    LanesRef::new(&x[2 * n..], &tags[2..], n).unwrap(),
                    LanesMut::new(&mut got[2 * n..], &mut got_tags[2..], n).unwrap(),
                )
                .unwrap();
            assert_eq!((p.consumed, p.produced), (1, 1));
            assert_eq!(bits_of(&got), bits_of(&want), "{n} {cfg:?}");
            assert_eq!(got_tags, tags);
        }
    }
    for width in [0, 8, 24, 100, 131_072] {
        assert!(matches!(
            FftBlock::new(&FftConfig::default(), width, &mut VecStorage),
            Err(Error::InvalidParameter { name: "width", .. })
        ));
    }
    let bytes = FftBlock::<VecStorage>::storage_bytes(2048).unwrap();
    check_exact_storage(bytes, |arena| {
        FftBlock::new(&FftConfig::default(), 2048, arena).map(|_| ())
    });
    let mut block = FftBlock::new(&FftConfig::default(), 16, &mut VecStorage).unwrap();
    let (mut data, mut tags) = ([C32::default(); 32], [0]);
    assert!(
        block
            .process(
                LanesRef::new(&[C32::default(); 32], &[0], 32).unwrap(),
                LanesMut::new(&mut data, &mut tags, 32).unwrap()
            )
            .is_err()
    );
}

fn range(first: i32, last: i32) -> CarrierRange {
    CarrierRange { first, last }
}

/// The carriers in the order of the output, read from a step whose lane holds its number.
fn order(cfg: &SubcarrierDemapConfig<'_>, width: usize) -> Result<Vec<i32>, Error> {
    let mut block = SubcarrierDemapBlock::new(cfg, width, &mut VecStorage)?;
    let step = ramp(width);
    let mut out = vec![C32::default(); block.carriers()];
    let mut tags = [Packet::default(); 1];
    let p = block.process(
        LanesRef::new(&step, &[0], width).unwrap(),
        (&mut out, &mut tags),
    )?;
    assert_eq!((p.consumed, p.produced), (1, out.len()));
    let half = width - width / 2;
    Ok(out
        .iter()
        .map(|v| {
            let lane = v.re as usize;
            if lane < half {
                lane as i32
            } else {
                lane as i32 - width as i32
            }
        })
        .collect())
}

#[test]
fn subcarrier_demap_gives_the_carriers_in_the_written_order() {
    let base = SubcarrierDemapConfig::default();
    assert_eq!(order(&base, 8).unwrap(), [-4, -3, -2, -1, 1, 2, 3]);
    let with_dc = SubcarrierDemapConfig {
        skip_dc: false,
        ..base
    };
    assert_eq!(order(&with_dc, 5).unwrap(), [-2, -1, 0, 1, 2]);
    // The ranges in the order in which they are written.
    let active = [range(1, 3), range(-3, -1)];
    let ranges = SubcarrierDemapConfig {
        active: &active,
        ..base
    };
    assert_eq!(order(&ranges, 16).unwrap(), [1, 2, 3, -3, -2, -1]);
    let table = SubcarrierDemapConfig {
        permutation: Permutation::Table(&[5, 0, 4, 1, 3, 2]),
        ..ranges
    };
    assert_eq!(order(&table, 16).unwrap(), [-1, 1, -2, 2, -3, 3]);
    let around = [range(-4, 4)];
    let reversed = SubcarrierDemapConfig {
        active: &around,
        permutation: Permutation::BitReverse,
        ..base
    };
    // The numbers 0, 4, 2, 6, 1, 5, 3, 7 of -4 .. -1, 1 .. 4.
    assert_eq!(order(&reversed, 16).unwrap(), [-4, 1, -2, 3, -3, 2, -1, 4]);

    // The recursion of the clause, written out.
    let dab = dab::subcarrier_demap();
    let mut want = Vec::new();
    let mut p = 0i32;
    for _ in 0..2048 {
        if (256..=1792).contains(&p) && p != 1024 {
            want.push(p - 1024);
        }
        p = (13 * p + 511) % 2048;
    }
    assert_eq!(want.len(), 1536);
    assert_eq!(order(&dab, 2048).unwrap(), want);
    let bytes = SubcarrierDemapBlock::<VecStorage>::storage_bytes(&dab, 2048).unwrap();
    assert_eq!(bytes, 3072);
    check_exact_storage(bytes, |arena| {
        SubcarrierDemapBlock::new(&dab, 2048, arena).map(|_| ())
    });
}

#[test]
fn subcarrier_demap_rejects_lists_that_do_not_fit() {
    let base = SubcarrierDemapConfig::default();
    let dab = dab::subcarrier_demap();
    let Permutation::Lcg(lcg) = dab.permutation else {
        panic!("the interleaving is an lcg");
    };
    let wide: [CarrierRange; 2] = [range(-8, 7), range(-8, 7)];
    let cases: [(SubcarrierDemapConfig<'_>, usize, &str); 14] = [
        (base, 0, "width"),
        (base, 65_537, "width"),
        (base, 1, "active"),
        (dab, 1024, "width"),
        (
            SubcarrierDemapConfig {
                active: &[range(3, 2)],
                ..base
            },
            16,
            "active",
        ),
        (
            SubcarrierDemapConfig {
                active: &[range(1, 8)],
                ..base
            },
            16,
            "active",
        ),
        (
            SubcarrierDemapConfig {
                active: &[range(-9, -1)],
                ..base
            },
            16,
            "active",
        ),
        (
            SubcarrierDemapConfig {
                active: &[range(1, 4), range(4, 5)],
                ..base
            },
            16,
            "active",
        ),
        (
            SubcarrierDemapConfig {
                active: &wide,
                ..base
            },
            16,
            "active",
        ),
        (
            SubcarrierDemapConfig {
                active: &[range(0, 0)],
                ..base
            },
            16,
            "active",
        ),
        (
            SubcarrierDemapConfig {
                permutation: Permutation::BitReverse,
                ..base
            },
            16,
            "permutation",
        ),
        (
            SubcarrierDemapConfig {
                active: &[range(1, 3)],
                permutation: Permutation::Table(&[0, 1, 1]),
                ..base
            },
            16,
            "permutation",
        ),
        (
            SubcarrierDemapConfig {
                active: &[range(1, 3)],
                permutation: Permutation::Table(&[0, 1, 3]),
                ..base
            },
            16,
            "permutation",
        ),
        (
            SubcarrierDemapConfig {
                active: &[range(1, 3)],
                permutation: Permutation::Table(&[0, 1]),
                ..base
            },
            16,
            "permutation",
        ),
    ];
    for (cfg, width, want) in cases {
        match order(&cfg, width) {
            Err(Error::InvalidParameter { name, .. } | Error::OutOfRange { name, .. }) => {
                assert_eq!(name, want, "{cfg:?}");
            }
            other => panic!("{cfg:?}: {other:?}"),
        }
    }
    // An lcg of other carriers, and one that repeats.
    for bad in [
        Lcg {
            keep_max: 1791,
            ..lcg
        },
        Lcg { skip: 1000, ..lcg },
        Lcg { a: 0, ..lcg },
        Lcg { a: 2, ..lcg },
    ] {
        let cfg = SubcarrierDemapConfig {
            permutation: Permutation::Lcg(bad),
            ..dab
        };
        assert!(
            matches!(
                order(&cfg, 2048),
                Err(Error::InvalidParameter {
                    name: "permutation",
                    ..
                })
            ),
            "{bad:?}"
        );
    }
    // Each block writes its own form only.
    let lanes = SubcarrierDemapConfig {
        output: DemapOutput::Lanes,
        ..base
    };
    assert!(SubcarrierDemapBlock::new(&lanes, 16, &mut VecStorage).is_err());
    assert!(SubcarrierDemapLanesBlock::new(&base, 16, &mut VecStorage).is_err());
}

type Tagged = (u64, Vec<u8>);

/// Runs the block over `steps` lane steps with `chunks` steps per call, `room` samples and
/// `packets` packets of output.
fn demap(
    block: &mut SubcarrierDemapBlock<VecStorage>,
    x: &[C32],
    tags: &[u32],
    chunks: &mut dyn Iterator<Item = usize>,
    room: &mut dyn FnMut() -> (usize, usize),
) -> (Vec<C32>, Vec<Tagged>) {
    let width = x.len() / tags.len();
    let (mut out, mut packets) = (Vec::new(), Vec::new());
    let mut buf = vec![C32::default(); 4096];
    let mut packet_buf = [Packet::default(); 8];
    let mut at = 0;
    while at < tags.len() {
        let end = (at + chunks.next().unwrap()).min(tags.len());
        while at < end {
            let (samples, n) = room();
            let input = LanesRef::new(&x[at * width..end * width], &tags[at..end], width).unwrap();
            let p = block
                .process(input, (&mut buf[..samples], &mut packet_buf[..n]))
                .unwrap();
            out.extend_from_slice(&buf[..p.produced]);
            for p in &packet_buf[..block.produced_packets()] {
                packets.push((p.index, p.data().to_vec()));
            }
            at += p.consumed;
        }
    }
    (out, packets)
}

#[test]
fn subcarrier_demap_does_not_depend_on_the_chunks_nor_on_the_room() {
    let active = [range(-20, 20)];
    let cfg = SubcarrierDemapConfig {
        active: &active,
        ..SubcarrierDemapConfig::default()
    };
    let x = noise(64 * 50, SEED + 3);
    // Frames of seven steps; the first tag after a frame's reference symbol carries both.
    let tags: Vec<u32> = (0..50u32)
        .map(|i| match i % 7 {
            0 => START,
            _ if i == 15 => START | 1,
            k => k,
        })
        .collect();
    let make = || SubcarrierDemapBlock::new(&cfg, 64, &mut VecStorage).unwrap();
    let all = &mut || (4096, 8);
    let (want, packets) = demap(&mut make(), &x, &tags, &mut std::iter::repeat(100), all);
    let direct: Vec<C32> = x
        .chunks_exact(64)
        .flat_map(|s| s[44..].iter().chain(&s[1..=20]).copied())
        .collect();
    same_bits(&direct, &want, "direct");
    let expected: Vec<Tagged> = tags
        .iter()
        .enumerate()
        .filter(|(_, t)| **t & START != 0)
        .map(|(i, t)| (i as u64 * 40, t.to_le_bytes().to_vec()))
        .collect();
    assert_eq!(expected.len(), 9);
    assert_eq!(packets, expected);
    for (k, plan) in twenty_plans(SEED + 4).into_iter().enumerate() {
        let mut rng = Pcg32::new(SEED + k as u64, 6);
        let got = demap(&mut make(), &x, &tags, &mut plan.sizes(), &mut || {
            (
                (rng.next_u32() % 90) as usize,
                (rng.next_u32() % 3) as usize,
            )
        });
        same_bits(&want, &got.0, &format!("{plan:?}"));
        assert_eq!(packets, got.1, "{plan:?}");
    }

    // Without a frame every step has the tag 0 and gives a packet.
    let zeros = [0u32; 50];
    let mut block = make();
    let got = demap(&mut block, &x, &zeros, &mut std::iter::repeat(3), all);
    assert_eq!(got.1.len(), 50);
    assert_eq!(got.1[49], (49 * 40, vec![0; 4]));
    // The count starts at 0 again after a reset, also in the middle of a step.
    let one = LanesRef::new(&x[..64], &tags[..1], 64).unwrap();
    let mut few = [C32::default(); 5];
    let mut packet = [Packet::default(); 1];
    let p = block.process(one, (&mut few, &mut packet)).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 5));
    block.reset();
    let again = demap(&mut block, &x, &tags, &mut std::iter::repeat(100), all);
    assert_eq!(again, (want, packets));
}

#[test]
fn a_full_packet_port_stops_before_the_step() {
    let cfg = SubcarrierDemapConfig::default();
    let mut block = SubcarrierDemapBlock::new(&cfg, 4, &mut VecStorage).unwrap();
    let x = ramp(12);
    let tags = [START, 1, START];
    let mut out = [C32::default(); 9];
    let mut one = [Packet::default(); 1];
    let input = LanesRef::new(&x, &tags, 4).unwrap();
    let p = block.process(input, (&mut out, &mut one)).unwrap();
    assert_eq!((p.consumed, p.produced), (2, 6));
    assert_eq!(block.produced_packets(), 1);
    let rest = LanesRef::new(&x[8..], &tags[2..], 4).unwrap();
    let p = block.process(rest, (&mut out, &mut [])).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
    assert_eq!(block.produced_packets(), 0);
    let p = block.process(rest, (&mut out, &mut one)).unwrap();
    assert_eq!((p.consumed, p.produced, one[0].index), (1, 3, 6));
}

#[test]
fn subcarrier_demap_lanes_passes_the_tags() {
    let dab = dab::subcarrier_demap();
    let lanes = SubcarrierDemapConfig {
        output: DemapOutput::Lanes,
        ..dab
    };
    let x = noise(2048 * 3, SEED + 5);
    let tags = [START, 1, 77];
    let mut stream = SubcarrierDemapBlock::new(&dab, 2048, &mut VecStorage).unwrap();
    let want = demap(
        &mut stream,
        &x,
        &tags,
        &mut std::iter::repeat(3),
        &mut || (4096, 8),
    )
    .0;
    let mut block = SubcarrierDemapLanesBlock::new(&lanes, 2048, &mut VecStorage).unwrap();
    let k = block.carriers();
    assert_eq!(k, 1536);
    let mut out = vec![C32::default(); 3 * k];
    let mut out_tags = [0; 3];
    let p = block
        .process(
            LanesRef::new(&x, &tags, 2048).unwrap(),
            LanesMut::new(&mut out, &mut out_tags, k).unwrap(),
        )
        .unwrap();
    assert_eq!((p.consumed, p.produced), (3, 3));
    same_bits(&want, &out, "lanes");
    assert_eq!(out_tags, tags);
    let mut narrow = [C32::default(); 8];
    let view = LanesMut::new(&mut narrow, &mut out_tags[..1], 8).unwrap();
    assert!(
        block
            .process(LanesRef::new(&x, &tags, 2048).unwrap(), view)
            .is_err()
    );
}

#[test]
fn extremes_pass_through() {
    let special = [
        C32::default(),
        C32::new(f32::NAN, 1.0),
        C32::new(f32::INFINITY, f32::NEG_INFINITY),
        C32::new(f32::MAX, f32::MIN_POSITIVE),
        C32::new(-0.0, 1.0),
    ];
    let x: Vec<C32> = (0..80).map(|i| special[i % 5]).collect();
    let cfg = ToLanesConfig {
        fft_size: 16,
        guard_len: 4,
        ..ToLanesConfig::default()
    };
    let mut cut = ToLanesBlock::new(&cfg, &mut VecStorage).unwrap();
    let (data, tags) = all_at_once(&mut cut, &x);
    let want: Vec<C32> = x.chunks(20).flat_map(|s| s[4..].to_vec()).collect();
    assert_eq!(bits_of(&data), bits_of(&want));

    let mut fft = FftBlock::new(&FftConfig::default(), 16, &mut VecStorage).unwrap();
    let mut out = vec![C32::default(); data.len()];
    let mut out_tags = vec![0; tags.len()];
    let lanes = LanesRef::new(&data, &tags, 16).unwrap();
    fft.process(lanes, LanesMut::new(&mut out, &mut out_tags, 16).unwrap())
        .unwrap();
    // The block has no memory: silence after it is silence.
    let silence = [C32::default(); 16];
    let mut quiet = [C32::new(1.0, 1.0); 16];
    fft.process(
        LanesRef::new(&silence, &[0], 16).unwrap(),
        LanesMut::new(&mut quiet, &mut out_tags[..1], 16).unwrap(),
    )
    .unwrap();
    assert_eq!(quiet, silence);

    let mut demapper =
        SubcarrierDemapBlock::new(&SubcarrierDemapConfig::default(), 16, &mut VecStorage).unwrap();
    let got = demap(
        &mut demapper,
        &data,
        &tags,
        &mut std::iter::repeat(4),
        &mut || (4096, 8),
    );
    let want: Vec<C32> = data
        .chunks(16)
        .flat_map(|s| s[8..].iter().chain(&s[1..8]).copied().collect::<Vec<_>>())
        .collect();
    assert_eq!(bits_of(&got.0), bits_of(&want));

    // Nothing in, nothing out.
    let empty = LanesRef::<C32>::new(&[], &[], 16).unwrap();
    let p = fft
        .process(empty, LanesMut::new(&mut out, &mut out_tags, 16).unwrap())
        .unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
    let p = demapper.process(empty, (&mut out, &mut [])).unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
    let p = cut
        .process(&[], LanesMut::new(&mut out, &mut out_tags, 16).unwrap())
        .unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
}

fn soft_bits(cfg: &SymbolDemapConfig, x: &[C32]) -> Vec<f32> {
    let mut block = SymbolDemapBlock::<C32, _>::new(cfg, rate(1000), &mut VecStorage).unwrap();
    common::run_block(&mut block, x, None)
}

#[test]
fn planar_groups_the_bits_of_a_block() {
    let block = 48usize;
    let planar = SymbolDemapConfig {
        constellation: SymbolDemapConstellation::Qpsk,
        scale: 1.7,
        bit_order: BitOrder::Planar,
        planar_block: block,
        ..SymbolDemapConfig::default()
    };
    let x = noise(block * 40, SEED + 6);
    // The interleaved bits in the other order.
    let plain = soft_bits(
        &SymbolDemapConfig {
            bit_order: BitOrder::Interleaved,
            ..planar
        },
        &x,
    );
    let want: Vec<f32> = plain
        .chunks(2 * block)
        .flat_map(|b| {
            let even = b.iter().step_by(2);
            even.chain(b.iter().skip(1).step_by(2))
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    common::check_block(
        &want,
        &x,
        SEED + 7,
        || SymbolDemapBlock::<C32, _>::new(&planar, rate(1000), &mut VecStorage).unwrap(),
        "planar",
    );
    // Any room, 0 included: the last symbol waits in the input.
    let mut demapper =
        SymbolDemapBlock::<C32, _>::new(&planar, rate(1000), &mut VecStorage).unwrap();
    let mut rng = Pcg32::new(SEED, 8);
    let (mut got, mut at) = (Vec::new(), 0);
    let mut buf = [0.0f32; 128];
    while at < x.len() {
        let end = (at + (rng.next_u32() % 100) as usize).min(x.len());
        let room = (rng.next_u32() % 128) as usize;
        let p = demapper.process(&x[at..end], &mut buf[..room]).unwrap();
        got.extend_from_slice(&buf[..p.produced]);
        at += p.consumed;
        assert!(got.len() <= 2 * at + 2 * block);
    }
    same_bits(&want, &got, "planar with little room");
    let p = {
        let mut one = SymbolDemapBlock::<C32, _>::new(
            &SymbolDemapConfig {
                planar_block: 1,
                ..planar
            },
            rate(1000),
            &mut VecStorage,
        )
        .unwrap();
        let mut single = [0.0f32; 1];
        let first = one.process(&x[..1], &mut single).unwrap();
        assert_eq!((first.consumed, first.produced), (0, 1));
        // A reset in the middle of a block starts a block.
        one.reset();
        let first = one.process(&x[..1], &mut single).unwrap();
        assert_eq!((first.consumed, first.produced), (0, 1));
        one.process(&x[..1], &mut single).unwrap()
    };
    assert_eq!((p.consumed, p.produced), (1, 1));

    let bytes = SymbolDemapBlock::<C32, VecStorage>::storage_bytes(&planar, rate(1000)).unwrap();
    assert_eq!(bytes, 4 * block);
    check_exact_storage(bytes, |arena| {
        SymbolDemapBlock::<C32, _>::new(&planar, rate(1000), arena).map(|_| ())
    });
}

#[test]
fn planar_is_defined_for_qpsk_and_bpsk() {
    let planar = SymbolDemapConfig {
        bit_order: BitOrder::Planar,
        planar_block: 10,
        ..SymbolDemapConfig::default()
    };
    // One bit per symbol: no order to change.
    let x = noise(100, SEED);
    assert_eq!(
        soft_bits(&planar, &x),
        soft_bits(&SymbolDemapConfig::default(), &x)
    );
    for constellation in [
        SymbolDemapConstellation::Psk8,
        SymbolDemapConstellation::Qam16,
        SymbolDemapConstellation::Qam1024,
        SymbolDemapConstellation::Real,
        SymbolDemapConstellation::Fsk4,
    ] {
        let cfg = SymbolDemapConfig {
            constellation,
            ..planar
        };
        assert!(matches!(
            cfg.validate(),
            Err(Error::InvalidParameter {
                name: "bit_order",
                ..
            })
        ));
    }
    let qpsk = SymbolDemapConfig {
        constellation: SymbolDemapConstellation::Qpsk,
        planar_block: 0,
        ..planar
    };
    assert!(matches!(
        qpsk.validate(),
        Err(Error::InvalidParameter {
            name: "planar_block",
            ..
        })
    ));
    assert!(matches!(
        SymbolDemapConfig {
            planar_block: 65_537,
            ..planar
        }
        .validate(),
        Err(Error::OutOfRange {
            name: "planar_block",
            ..
        })
    ));
}

#[test]
fn the_dab_mapping_is_planar_and_inverted() {
    let dab = dab::symbol_demap();
    // Set by name as by field.
    let mut set = SymbolDemapConfig::default();
    for (name, value) in [
        ("constellation", ParamValue::Choice(1)),
        ("bit_order", ParamValue::Choice(1)),
        ("planar_block", ParamValue::I64(1536)),
        ("invert", ParamValue::Bool(true)),
    ] {
        set.set(name, value).unwrap();
        assert_eq!(set.get(name), Ok(value));
    }
    assert_eq!(set, dab);
    assert_eq!(
        (
            dab.constellation,
            dab.bit_order,
            dab.planar_block,
            dab.invert
        ),
        (SymbolDemapConstellation::Qpsk, BitOrder::Planar, 1536, true)
    );
    // EN 300 401, clause 14.5: the bit 0 is the positive level.
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let mut x = vec![C32::new(h, h); 1536];
    x[1] = C32::new(-h, h);
    x[2] = C32::new(h, -h);
    let bits = soft_bits(&dab, &x);
    assert_eq!(bits.len(), 3072);
    let ones: Vec<usize> = (0..3072).filter(|&i| bits[i] > 0.0).collect();
    assert_eq!(ones, [1, 1536 + 2]);
}

#[test]
fn invert_of_the_demapper_undoes_invert_of_the_mapper() {
    let mut rng = Pcg32::new(SEED + 8, 1);
    let bits: Vec<f32> = (0..2400)
        .map(|_| f32::from(rng.next_u32() % 2 == 1))
        .collect();
    let flipped: Vec<f32> = bits.iter().map(|b| 1.0 - b).collect();
    for constellation in [
        SymbolMapConstellation::Bpsk,
        SymbolMapConstellation::Qpsk,
        SymbolMapConstellation::Psk8,
        SymbolMapConstellation::Qam16,
        SymbolMapConstellation::Qam64,
        SymbolMapConstellation::Qam256,
        SymbolMapConstellation::Qam1024,
    ] {
        let map = |invert: bool, differential: bool, bits: &[f32]| {
            let cfg = SymbolMapConfig {
                constellation,
                differential,
                invert,
                ..SymbolMapConfig::default()
            };
            let make = || SymbolMapBlock::new(&cfg, rate(1000), &mut VecStorage).unwrap();
            let whole = common::run_block(&mut make(), bits, None);
            for plan in twenty_plans(SEED + 9) {
                let got = common::run_block(&mut make(), bits, Some(plan));
                same_bits(&whole, &got, "symbol_map");
            }
            whole
        };
        let inverted = map(true, false, &bits);
        // The mapping of the other bits.
        same_bits(&map(false, false, &flipped), &inverted, "invert");
        if matches!(
            constellation,
            SymbolMapConstellation::Bpsk
                | SymbolMapConstellation::Qpsk
                | SymbolMapConstellation::Psk8
        ) {
            same_bits(
                &map(false, true, &flipped),
                &map(true, true, &bits),
                "differential",
            );
        }
        let demap = |invert: bool| {
            soft_bits(
                &SymbolDemapConfig {
                    constellation: constellation.into(),
                    invert,
                    ..SymbolDemapConfig::default()
                },
                &inverted,
            )
        };
        let (plain, back) = (demap(false), demap(true));
        assert!(plain.iter().zip(&back).all(|(a, b)| *a == -*b));
        let hard: Vec<f32> = back.iter().map(|v| f32::from(*v > 0.0)).collect();
        same_bits(&bits, &hard, &format!("{constellation:?}"));
    }
}

/// `map_index(n)` is the first soft bit that changes with symbol `n`, and `input_position` leads
/// back to the symbol.
#[test]
fn the_index_mapping_of_planar_goes_to_the_place_of_the_symbol() {
    let block = 12;
    let cfg = SymbolDemapConfig {
        constellation: SymbolDemapConstellation::Qpsk,
        bit_order: BitOrder::Planar,
        planar_block: block,
        ..SymbolDemapConfig::default()
    };
    let x = noise(4 * block, SEED + 20);
    let plain = soft_bits(&cfg, &x);
    let demapper = SymbolDemapBlock::<C32, _>::new(&cfg, rate(1000), &mut VecStorage).unwrap();
    for n in 0..x.len() {
        let mut other = x.clone();
        other[n] = -other[n];
        let changed = soft_bits(&cfg, &other);
        let first = plain.iter().zip(&changed).position(|(a, b)| a != b);
        assert_eq!(demapper.map_index(n as u64), first.unwrap() as u64, "{n}");
        for (m, _) in (0..)
            .zip(plain.iter().zip(&changed))
            .filter(|(_, (a, b))| a != b)
        {
            let at = demapper.input_position(m).unwrap();
            assert_eq!(at, sdrk_kernels::Delay::new(n as u64, 1).unwrap(), "{m}");
        }
    }
}

/// Every step comes with the sample that ends its window: `map_index` says so before the sample,
/// and `input_position` gives the start of the symbol, also after writes of `window_offset` and
/// `frame_start` at any place of a symbol.
#[test]
fn the_index_mapping_of_to_lanes_follows_the_writes() {
    let frame = [drop(75), keep(80), keep(80), drop(9), keep(80)];
    let x = ramp(6000);
    for frame in [&frame[..], &[]] {
        let mut rng = Pcg32::new(SEED + 21, 4);
        let cfg = ToLanesConfig {
            fft_size: 64,
            guard_len: 16,
            frame,
            ..ToLanesConfig::default()
        };
        let mut block = ToLanesBlock::new(&cfg, &mut VecStorage).unwrap();
        let (mut steps, mut offset) = (0u64, 0i64);
        // The offset that is set when the sample is read.
        let mut offsets = Vec::new();
        for (n, v) in x.iter().enumerate() {
            if rng.below(30) == 0 {
                offset = -i64::from(rng.below(17));
                block
                    .set_param("window_offset", ParamValue::I64(offset))
                    .unwrap();
            }
            if rng.below(700) == 0 {
                let start = (n + rng.below(100) as usize) as i64;
                block
                    .set_param("frame_start", ParamValue::I64(start))
                    .unwrap();
            }
            offsets.push(offset);
            assert_eq!(block.map_index(n as u64), steps, "sample {n}");
            let next = block.input_position(steps).unwrap();
            assert_eq!(next.den(), 1);
            let written = all_at_once(&mut block, std::slice::from_ref(v)).1.len();
            if written == 1 {
                let window_end = next.num() as i64 + 80 + offsets[next.num() as usize];
                assert_eq!(window_end, n as i64 + 1, "step {steps}");
            }
            steps += written as u64;
        }
        assert!(steps > 40, "{steps}");
    }
}
