//! `differential_encode`: the rules of `DifferentialEncodeState` (construction, start step,
//! `load`, `reset`), the length checks, the formula against a model of one lane at a time, the
//! frame starts inside a call, the inverse by `differential_detect`, block-size invariance, the
//! extremes (silence, full scale, NaN, infinities) and the bits of `Reference`.

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::differential_encode::{
    DifferentialEncode, DifferentialEncodeState, FRAME_START,
};
use sdrk_core::{C32, Delay, Error, Ratio, Reference, Timing};
use sdrk_kernels_scalar::Scalar;

/// The seed of the signals.
const SEED: u64 = 990;
/// The seed of the chunk plans.
const SEED_PLANS: u64 = 998;

const ONE: C32 = C32::new(1.0, 0.0);

/// Deterministic generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11
    }

    /// Uniform in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() as f64 / (1u64 << 52) as f64 - 1.0) as f32
    }

    fn signal(&mut self, n: usize) -> Vec<C32> {
        (0..n).map(|_| C32::new(self.unit(), self.unit())).collect()
    }

    /// One of the four odd multiples of 45 degrees per sample, of magnitude 1.
    fn qpsk(&mut self, n: usize) -> Vec<C32> {
        let a = core::f32::consts::FRAC_1_SQRT_2;
        (0..n)
            .map(|_| {
                let r = self.next();
                let sign = |bit: u64| if r >> bit & 1 == 0 { a } else { -a };
                C32::new(sign(3), sign(4))
            })
            .collect()
    }

    /// Tags with a frame start on about one of `every` steps, the index in the other bits.
    fn tags(&mut self, steps: usize, every: u64) -> Vec<u32> {
        (0..steps as u32)
            .map(|k| {
                if self.next().is_multiple_of(every) {
                    FRAME_START | k
                } else {
                    k
                }
            })
            .collect()
    }
}

/// The bits of the samples, every NaN the same.
fn bits(x: &[C32]) -> Vec<(u32, u32)> {
    let b = |v: f32| if v.is_nan() { u32::MAX } else { v.to_bits() };
    x.iter().map(|v| (b(v.re), b(v.im))).collect()
}

type State = DifferentialEncodeState<Vec<C32>>;

/// A state that starts at ones, or at `start`; the storage holds something else before.
fn state(width: usize, start: Option<&[C32]>) -> State {
    let storage = vec![C32::new(9.0, 9.0); width];
    match start {
        Some(start) => DifferentialEncodeState::with_start(width, start.to_vec(), storage),
        None => DifferentialEncodeState::new(width, storage),
    }
    .unwrap()
}

fn encode(s: &mut State, tags: &[u32], x: &[C32]) -> Vec<C32> {
    let mut y = vec![C32::default(); x.len()];
    Scalar.differential_encode(s, tags, x, &mut y).unwrap();
    y
}

/// The contract, one lane at a time over all steps from the start step `start`.
fn model(start: &[C32], tags: &[u32], x: &[C32]) -> Vec<C32> {
    let width = start.len();
    let mut y = vec![C32::default(); x.len()];
    for l in 0..width {
        let mut p = start[l];
        for n in 0..x.len() / width {
            if tags.get(n).is_some_and(|t| t >> 31 == 1) {
                p = start[l];
            }
            let x = x[n * width + l];
            let (rr, ii) = (p.re * x.re, p.im * x.im);
            let (ri, ir) = (p.re * x.im, p.im * x.re);
            p = C32::new(rr - ii, ri + ir);
            y[n * width + l] = p;
        }
    }
    y
}

#[test]
fn the_constructor_checks_the_width_the_storage_and_the_start_step() {
    for width in [0, 65_537] {
        assert!(matches!(
            DifferentialEncodeState::new(width, vec![C32::default(); width]),
            Err(Error::InvalidParameter(_))
        ));
        let table = vec![ONE; width];
        assert!(matches!(
            DifferentialEncodeState::with_start(width, table.clone(), table),
            Err(Error::InvalidParameter(_))
        ));
    }
    for (width, got) in [(1, 0), (1, 2), (5, 4), (5, 6), (65_536, 1)] {
        let want = Some(Error::LengthMismatch {
            expected: width,
            got,
        });
        let (right, wrong) = (vec![ONE; width], vec![ONE; got]);
        assert_eq!(
            DifferentialEncodeState::new(width, wrong.clone()).err(),
            want
        );
        assert_eq!(
            DifferentialEncodeState::with_start(width, right.clone(), wrong.clone()).err(),
            want
        );
        assert_eq!(
            DifferentialEncodeState::with_start(width, wrong, right).err(),
            want
        );
    }
    let mut rng = Rng::new(SEED);
    for width in [1, 3, 2048, 65_536] {
        let s = state(width, None);
        assert_eq!((s.width(), s.start()), (width, None));
        assert_eq!(s.last(), vec![ONE; width]);
        // The table may lie in storage of another type, which is only read.
        let table = rng.signal(width);
        let s = DifferentialEncodeState::with_start(width, &table[..], vec![ONE; width]).unwrap();
        assert_eq!((s.width(), s.start()), (width, Some(&table[..])));
        assert_eq!(s.last(), table);
    }
}

#[test]
fn the_state_is_send_and_sync_and_reports_its_timing() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DifferentialEncodeState<Vec<C32>>>();
    assert_send_sync::<DifferentialEncodeState<[C32; 4], &'static [C32]>>();
    let s = state(3, None);
    assert_eq!(s.ratio(), Ratio::ONE);
    assert_eq!(s.group_delay(), Delay::ZERO);
}

#[test]
fn a_wrong_length_gives_length_mismatch_and_writes_nothing() {
    let mut rng = Rng::new(SEED + 1);
    let x = rng.signal(12);
    let mut s = state(3, None);
    encode(&mut s, &[], &x[..6]);
    let before = s.last().to_vec();
    let mark = C32::new(5.0, 5.0);
    let tags = [FRAME_START; 4];
    for (steps, input, output, expected, got) in [
        (0, 6, 3, 6, 3),
        (0, 3, 6, 3, 6),
        (0, 4, 4, 6, 4),
        (0, 1, 1, 3, 1),
        (0, 0, 3, 0, 3),
        // The tags are one per step or none.
        (1, 6, 6, 2, 1),
        (3, 6, 6, 2, 3),
        (2, 3, 3, 1, 2),
        (1, 0, 0, 0, 1),
    ] {
        let mut out = vec![mark; output];
        let want = Err(Error::LengthMismatch { expected, got });
        let (tags, x) = (&tags[..steps], &x[..input]);
        assert_eq!(
            Scalar.differential_encode(&mut s, tags, x, &mut out),
            want,
            "{steps} {input} {output}"
        );
        assert_eq!(
            Reference.differential_encode(&mut s, tags, x, &mut out),
            want
        );
        assert_eq!(out, vec![mark; output]);
        assert_eq!(s.last(), before);
    }
    for n in [0, 1, 2, 4, 6] {
        assert_eq!(
            s.load(&x[..n]),
            Err(Error::LengthMismatch {
                expected: 3,
                got: n
            })
        );
        assert_eq!(s.last(), before);
    }
}

#[test]
fn the_output_is_the_formula_and_the_state_the_last_output_step() {
    let mut rng = Rng::new(SEED + 2);
    for width in [1, 3, 128, 131, 1536] {
        let table = rng.signal(width);
        for start in [None, Some(&table[..])] {
            for steps in [0, 1, 2, 3, 7, 8, 20, 67] {
                let x = rng.signal(steps * width);
                for tags in [Vec::new(), rng.tags(steps, 5)] {
                    let mut s = state(width, start);
                    let y = encode(&mut s, &tags, &x);
                    let first = start.map_or(vec![ONE; width], <[C32]>::to_vec);
                    let want = model(&first, &tags, &x);
                    let what = format!("{width} {steps} {}", tags.len());
                    assert_eq!(bits(&y), bits(&want), "{what}");
                    let last = [first, y].concat();
                    assert_eq!(s.last(), &last[last.len() - width..], "{what}");
                }
            }
        }
    }
}

#[test]
fn a_quarter_turn_per_step_walks_around_the_circle() {
    let j = C32::new(0.0, 1.0);
    // Lane 0 from 1, lane 1 from -j; the second frame begins at step 3.
    let mut s = state(2, Some(&[ONE, -j]));
    let y = encode(&mut s, &[FRAME_START, 1, 2, FRAME_START, 1], &[j; 10]);
    assert_eq!(y, [j, ONE, -ONE, j, -j, -ONE, j, ONE, -ONE, j]);
    assert_eq!(s.last(), [-ONE, j]);
}

/// A frame start inside a call is a new state from there on, wherever it lies, and only bit 31
/// starts a frame.
#[test]
fn a_frame_start_inside_a_call_is_a_new_state() {
    let mut rng = Rng::new(SEED + 3);
    for width in [1, 3, 200] {
        let table = rng.signal(width);
        for start in [None, Some(&table[..])] {
            let x = rng.signal(10 * width);
            for at in 0..10 {
                let tags: Vec<u32> = (0..10)
                    .map(|k| if k == at { FRAME_START } else { !FRAME_START })
                    .collect();
                let mut s = state(width, start);
                s.load(&table).unwrap();
                let y = encode(&mut s, &tags, &x);
                let (x0, x1) = x.split_at(at as usize * width);
                let mut before = state(width, start);
                before.load(&table).unwrap();
                let mut after = state(width, start);
                let want = [encode(&mut before, &[], x0), encode(&mut after, &[], x1)].concat();
                assert_eq!(bits(&y), bits(&want), "{width} {at}");
                assert_eq!(s.last(), after.last());
            }
        }
    }
}

#[test]
fn load_takes_a_step_as_the_last_output() {
    let mut rng = Rng::new(SEED + 4);
    let x = rng.signal(50);
    let mut whole = state(5, None);
    let y = encode(&mut whole, &[], &x);
    for step in 1..10 {
        let mut s = state(5, None);
        s.load(&y[(step - 1) * 5..step * 5]).unwrap();
        assert_eq!(encode(&mut s, &[], &x[step * 5..]), y[step * 5..]);
        assert_eq!(s.last(), whole.last());
    }
}

#[test]
fn reset_gives_a_new_state() {
    let mut rng = Rng::new(SEED + 5);
    let x = rng.signal(50);
    let table = rng.signal(2);
    for start in [None, Some(&table[..])] {
        let mut s = state(2, start);
        let y = encode(&mut s, &[], &x);
        s.reset();
        assert_eq!(s.last(), state(2, start).last());
        assert_eq!(bits(&y), bits(&encode(&mut s, &[], &x)));
    }
}

/// `x[n] = y[n] conj(y[n - 1])` for symbols of magnitude 1: the detection gives the input back
/// within the rounding, the first step against the start step.
#[test]
fn differential_detect_is_the_inverse() {
    let mut rng = Rng::new(SEED + 6);
    let width = 24;
    let table = rng.qpsk(width);
    let x = rng.qpsk(75 * width);
    let y = encode(&mut state(width, Some(&table)), &[], &x);
    let mut s = DifferentialState::new(1, width, vec![C32::default(); width]).unwrap();
    s.load(&table).unwrap();
    let mut back = vec![C32::default(); x.len()];
    Scalar.differential_detect(&mut s, &y, &mut back).unwrap();
    for (a, b) in back.iter().zip(&x) {
        // One rounding of a few parts in 10^8 per step and product.
        assert!(
            (a - b).norm_sqr().sqrt() < 75.0 * 4.0 * f32::EPSILON,
            "{a} {b}"
        );
    }
}

#[test]
fn any_chunk_plan_gives_the_output_of_one_call() {
    for width in [1, 3, 48, 1536] {
        let mut rng = Rng::new(SEED_PLANS);
        let steps = 200;
        let x = rng.qpsk(steps * width);
        let tags = rng.tags(steps, 30);
        let table = rng.qpsk(width);
        for start in [None, Some(&table[..])] {
            let mut end = state(width, start);
            let whole = encode(&mut end, &tags, &x);
            for plan in 0..20 {
                let mut rng = Rng::new(SEED_PLANS * 1000 + plan);
                let mut s = state(width, start);
                let mut y = Vec::new();
                let mut pos = 0;
                while pos < steps {
                    // Also empty calls and many calls of one step.
                    let most = if plan % 2 == 0 { 2 } else { 40 };
                    let n = (rng.next() as usize % most).min(steps - pos);
                    let x = &x[pos * width..(pos + n) * width];
                    y.extend(encode(&mut s, &tags[pos..pos + n], x));
                    pos += n;
                }
                assert_eq!(bits(&y), bits(&whole), "{width} plan {plan}");
                assert_eq!(s.last(), end.last(), "{width} plan {plan}");
            }
        }
    }
}

#[test]
fn silence_full_scale_and_non_finite_samples() {
    // Silence stays silence until the next frame.
    let mut s = state(5, None);
    assert_eq!(encode(&mut s, &[], &[]), []);
    let y = encode(&mut s, &[], &[C32::default(); 300]);
    assert_eq!(y, vec![C32::default(); 300]);
    assert_eq!(encode(&mut s, &[], &[ONE; 5]), [C32::default(); 5]);
    assert_eq!(encode(&mut s, &[FRAME_START], &[ONE; 5]), [ONE; 5]);
    // Full scale: (1 - j)^n grows by sqrt(2) per step, exact in `f32`.
    let y = encode(&mut state(4, None), &[], &[C32::new(1.0, -1.0); 16]);
    let step = |k: usize| &y[4 * k..4 * (k + 1)];
    assert_eq!(step(1), [C32::new(0.0, -2.0); 4]);
    assert_eq!(step(3), [C32::new(-4.0, 0.0); 4]);
    // An overflow, then NaN.
    let y = encode(&mut state(1, None), &[], &[C32::new(f32::MAX, f32::MAX); 3]);
    assert!(y[1].re.is_nan() || y[1].re.is_infinite());
    assert!(y[2].re.is_nan() && y[2].im.is_nan());
    // A bad sample stays in its lane until the next start of a frame.
    let (width, steps) = (130, 12);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for lane in [0, 64, 127, 129] {
            let mut x = vec![C32::new(0.0, 1.0); width * steps];
            x[3 * width + lane].im = bad;
            let mut tags = vec![0; steps];
            tags[9] = FRAME_START;
            let y = encode(&mut state(width, None), &tags, &x);
            for (i, v) in y.iter().enumerate() {
                let finite = v.re.is_finite() && v.im.is_finite();
                let hit = i % width == lane && (3..9).contains(&(i / width));
                assert_eq!(finite, !hit, "{bad} lane {lane} at {i}");
            }
        }
    }
}

#[test]
fn the_reference_gives_the_bits_of_the_scalar() {
    let mut rng = Rng::new(SEED + 7);
    for width in [1, 3, 100, 300] {
        let table = rng.signal(width);
        for start in [None, Some(&table[..])] {
            let (mut a, mut b) = (state(width, start), state(width, start));
            for steps in [0, 1, 5, 2, 67] {
                let mut x = rng.signal(steps * width);
                for v in x.iter_mut().step_by(37) {
                    v.im = f32::from_bits((rng.next() >> 8) as u32);
                }
                let tags = rng.tags(steps, 6);
                let ya = encode(&mut a, &tags, &x);
                let mut yb = vec![C32::default(); x.len()];
                Reference
                    .differential_encode(&mut b, &tags, &x, &mut yb)
                    .unwrap();
                assert_eq!(bits(&ya), bits(&yb), "{width} {steps}");
                assert_eq!(bits(a.last()), bits(b.last()));
            }
        }
    }
}
