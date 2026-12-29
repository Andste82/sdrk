//! `differential_encode` against the scalar, bit for bit (a NaN is a NaN) at every level: the
//! widths of every tail, step counts from 0 to 67, both start steps, frame starts inside a call,
//! unaligned buffers, special values in every position, the state after every call, chunk plans
//! and invalid calls.
#![allow(clippy::indexing_slicing, clippy::unwrap_used)]

mod common;

use common::{Rng, c32_noise};
use sdrk_core::C32;
use sdrk_core::kernels::differential_encode::{
    DifferentialEncode, DifferentialEncodeState, FRAME_START,
};
use sdrk_kernels_scalar::Scalar;
use sdrk_kernels_simd::Simd;

/// The seed of the signals.
const SEED: u64 = 994;
/// The seed of the chunk plans.
const SEED_PLANS: u64 = 998;

const WIDTHS: [usize; 4] = [1, 3, 1536, 2048];

/// Values whose products and sums are NaN, infinite, subnormal, a signed zero or rounded there.
const SPECIAL: [f32; 14] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    0.0,
    -0.0,
    1.0,
    -1.0,
    f32::MAX,
    f32::MIN,
    f32::MIN_POSITIVE,
    1e-45,
    -1e-40,
    1e-20,
    -3e-23,
];

type State = DifferentialEncodeState<Vec<C32>>;

/// A state that starts at ones, or at `start`.
fn state(width: usize, start: Option<&[C32]>) -> State {
    let storage = vec![C32::default(); width];
    match start {
        Some(start) => DifferentialEncodeState::with_start(width, start.to_vec(), storage),
        None => DifferentialEncodeState::new(width, storage),
    }
    .unwrap()
}

/// The bits of the samples, every NaN the same.
fn bits(x: &[C32]) -> Vec<(u32, u32)> {
    let b = |v: f32| if v.is_nan() { u32::MAX } else { v.to_bits() };
    x.iter().map(|v| (b(v.re), b(v.im))).collect()
}

fn assert_same(a: &[C32], b: &[C32], what: &str) {
    // The comparison of the bits first: the vectors of a failure only.
    let b32 = |v: f32| if v.is_nan() { u32::MAX } else { v.to_bits() };
    let same = a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| b32(x.re) == b32(y.re) && b32(x.im) == b32(y.im));
    if !same {
        assert_eq!(bits(a), bits(b), "{what}");
    }
}

/// One call of both implementations; the output starts at `offset` samples into its buffer.
fn call(a: &mut State, b: &mut State, tags: &[u32], x: &[C32], offset: usize, what: &str) {
    let mark = C32::new(77.0, 77.0);
    let mut ya = vec![mark; x.len() + offset + 1];
    let mut yb = ya.clone();
    let range = offset..offset + x.len();
    Scalar
        .differential_encode(a, tags, x, &mut ya[range.clone()])
        .unwrap();
    Simd.differential_encode(b, tags, x, &mut yb[range])
        .unwrap();
    assert_same(&ya, &yb, what);
    assert_same(a.last(), b.last(), what);
}

/// Noise of a magnitude about 1, which many steps neither overflow nor lose.
fn unit_noise(rng: &mut Rng, n: usize) -> Vec<C32> {
    let mut x = c32_noise(rng, n, 1.0);
    for v in &mut x {
        let mag = (v.re * v.re + v.im * v.im).sqrt().max(1e-3);
        *v = C32::new(v.re / mag, v.im / mag);
    }
    x
}

/// Noise with a special value in about one of `every` components.
fn mixed(rng: &mut Rng, n: usize, every: usize) -> Vec<C32> {
    let mut x = unit_noise(rng, n);
    for v in &mut x {
        for c in [&mut v.re, &mut v.im] {
            if rng.below(every) == 0 {
                *c = SPECIAL[rng.below(SPECIAL.len())];
            }
        }
    }
    x
}

/// Tags with a frame start on about one of `every` steps, with other bits set on all.
fn tags(rng: &mut Rng, steps: usize, every: usize) -> Vec<u32> {
    (0..steps)
        .map(|_| {
            let start = if rng.below(every) == 0 {
                FRAME_START
            } else {
                0
            };
            start | rng.below(1 << 20) as u32
        })
        .collect()
}

#[test]
fn every_width_and_step_count_gives_the_bits_of_the_scalar() {
    let mut rng = Rng::new(SEED);
    let noise = unit_noise(&mut rng, 2 * 68 * 2048);
    // Special values stay in their lane, so few of them leave most lanes finite over 67 steps.
    let special = mixed(&mut rng, 2 * 68 * 2048, 100);
    let start = mixed(&mut rng, 2048, 50);
    for width in WIDTHS {
        for signal in [&noise, &special] {
            for start in [None, Some(&start[..width])] {
                let (mut a, mut b) = (state(width, start), state(width, start));
                for steps in 0..=67 {
                    let n = steps * width;
                    let at = rng.below(signal.len() - n);
                    let x = &signal[at..at + n];
                    let step_tags = match steps % 3 {
                        0 => Vec::new(),
                        1 => tags(&mut rng, steps, 4),
                        _ => tags(&mut rng, steps, 20),
                    };
                    let what = format!("width {width} steps {steps} table {}", start.is_some());
                    call(&mut a, &mut b, &step_tags, x, steps % 5, &what);
                }
            }
        }
    }
}

/// Every single step of a call as the start of a frame, and every step at once.
#[test]
fn a_frame_start_at_every_step_of_a_call() {
    let mut rng = Rng::new(SEED + 1);
    for width in [1, 3, 37, 1536] {
        let table = unit_noise(&mut rng, width);
        for start in [None, Some(&table[..])] {
            let x = mixed(&mut rng, 9 * width, 200);
            for at in 0..=9 {
                let t: Vec<u32> = (0..9)
                    .map(|k| {
                        if at == 9 || k == at {
                            FRAME_START | k
                        } else {
                            k
                        }
                    })
                    .collect();
                let (mut a, mut b) = (state(width, start), state(width, start));
                let before = unit_noise(&mut rng, width);
                a.load(&before).unwrap();
                b.load(&before).unwrap();
                call(&mut a, &mut b, &t, &x, 1, &format!("width {width} at {at}"));
            }
        }
    }
}

/// Runs of every length up to 67 and longer ones, one step per call and several.
#[test]
fn a_loaded_step_of_every_width() {
    let mut rng = Rng::new(SEED + 2);
    for width in (1..=67).chain([255, 257, 1536, 2048, 4096]) {
        let (mut a, mut b) = (state(width, None), state(width, None));
        let before = mixed(&mut rng, width, 5);
        for steps in [1, 1, 3] {
            a.load(&before).unwrap();
            b.load(&before).unwrap();
            let x = mixed(&mut rng, steps * width, 5);
            let what = format!("width {width} steps {steps}");
            call(&mut a, &mut b, &[], &x, 1, &what);
        }
    }
}

/// Every pair of special values as every pair of components, in every lane.
#[test]
fn special_values_in_every_lane() {
    let count = SPECIAL.len();
    let mut inputs = Vec::new();
    let mut before = Vec::new();
    for i in 0..count.pow(4) {
        let at = |k: u32| SPECIAL[i / count.pow(k) % count];
        inputs.push(C32::new(at(0), at(1)));
        before.push(C32::new(at(2), at(3)));
    }
    // A shift of one sample moves every pair to another lane.
    for shift in 0..8 {
        let (x, p) = (&inputs[shift..], &before[shift..]);
        for start in [None, Some(p)] {
            let (mut a, mut b) = (state(p.len(), start), state(p.len(), start));
            let what = format!("shift {shift} table {}", start.is_some());
            // One step, and two that both start a frame.
            call(&mut a, &mut b, &[FRAME_START], x, 0, &what);
            let twice = [x, x].concat();
            call(&mut a, &mut b, &[FRAME_START; 2], &twice, 0, &what);
        }
    }
}

#[test]
fn any_chunk_plan_gives_the_bits_of_one_scalar_call() {
    for width in [1, 3, 48, 1536] {
        let mut rng = Rng::new(SEED_PLANS);
        let steps = 300;
        let input = mixed(&mut rng, steps * width, 400);
        let all_tags = tags(&mut rng, steps, 30);
        let table = unit_noise(&mut rng, width);
        for start in [None, Some(&table[..])] {
            let mut want = vec![C32::default(); input.len()];
            let mut whole = state(width, start);
            Scalar
                .differential_encode(&mut whole, &all_tags, &input, &mut want)
                .unwrap();
            for plan in 0..20 {
                let mut rng = Rng::new(SEED_PLANS * 1000 + plan);
                let mut chunked = state(width, start);
                let mut got = vec![C32::default(); input.len()];
                let mut pos = 0;
                while pos < steps {
                    // Also empty calls and many calls of one step.
                    let n = rng.below([2, 40][plan as usize % 2]).min(steps - pos);
                    let at = pos * width..(pos + n) * width;
                    Simd.differential_encode(
                        &mut chunked,
                        &all_tags[pos..pos + n],
                        &input[at.clone()],
                        &mut got[at],
                    )
                    .unwrap();
                    pos += n;
                }
                let what = format!("width {width} plan {plan}");
                assert_same(&got, &want, &what);
                assert_same(chunked.last(), whole.last(), &what);
            }
        }
    }
}

#[test]
fn invalid_calls_give_the_errors_of_the_scalar_and_write_nothing() {
    let x = [C32::new(1.0, 2.0); 9];
    for (t, n, m) in [
        (0, 6, 5),
        (0, 5, 5),
        (0, 0, 3),
        (0, 9, 6),
        (0, 1, 1),
        (1, 0, 0),
        (1, 6, 6),
        (3, 6, 6),
        (2, 3, 3),
    ] {
        let (mut a, mut b) = (state(3, None), state(3, None));
        let before = [C32::new(3.0, 4.0); 3];
        a.load(&before).unwrap();
        b.load(&before).unwrap();
        let (mut ya, mut yb) = ([C32::default(); 9], [C32::default(); 9]);
        let t = &[FRAME_START; 3][..t];
        let want = Scalar.differential_encode(&mut a, t, &x[..n], &mut ya[..m]);
        let got = Simd.differential_encode(&mut b, t, &x[..n], &mut yb[..m]);
        assert!(want.is_err(), "{n} {m}");
        assert_eq!(got, want, "{n} {m}");
        assert_eq!(yb, [C32::default(); 9]);
        assert_eq!(b.last(), before);
    }
}
