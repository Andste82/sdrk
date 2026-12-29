//! Suite cases: the kernel `differential_encode`, its SIMD backend and its extreme inputs.
//!
//! The kernel is bit-exact and accelerated by the SIMD backend (the facade delegates to it), so
//! `Scalar` and the facade must give the bits and the last step of `Reference`: with both start
//! steps, without frames and with frames that start inside a call, in one call and in 20 chunk
//! plans of whole steps (seed 998). The signals are random phases of a magnitude near 1 from
//! `Pcg32` (seed 994), so the products neither overflow nor vanish.

#![allow(clippy::cast_possible_truncation)]

use core::f64::consts::PI;

use sdrk_core::kernels::differential_encode::{
    DifferentialEncode, DifferentialEncodeState, FRAME_START,
};
use sdrk_core::{C32, Error, Reference};
use sdrk_kernels::Sdrk;
use sdrk_kernels_scalar::Scalar;
use sdrk_testkit::arena::{Arena, Carver};
use sdrk_testkit::failure::Failure;
use sdrk_testkit::invariance::ChunkPlan;
use sdrk_testkit::rng::Pcg32;

use super::backend::{fail, lengths};
use super::ensure;

/// The seed of the signals.
const SEED: u64 = 994;
/// The seed of the chunk plans.
const PLAN_SEED: u64 = 998;
/// Chunk plans per width, start step and frame length.
const PLANS: u64 = 20;
/// Samples per signal.
const N: usize = 1536;
/// The largest width.
const WIDTH: usize = 512;
/// The widths in lanes.
const WIDTHS: [usize; 5] = [1, 3, 16, 131, WIDTH];
/// The steps of a frame; 0 passes no tags.
const FRAMES: [usize; 3] = [0, 1, 5];

/// The state over the buffers of a case, its start step a table `R` or, without one, ones.
type State<'a, R> = DifferentialEncodeState<&'a mut [C32], R>;

/// Bit equality; NaN equals NaN.
fn same(a: &[C32], b: &[C32]) -> bool {
    let eq = |p: f32, q: f32| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan());
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| eq(x.re, y.re) && eq(x.im, y.im))
}

fn get<X>(s: &[X], from: usize, to: usize) -> Result<&[X], Failure> {
    s.get(from..to)
        .ok_or_else(|| Failure::new("differential_encode", "slice range"))
}

fn get_mut<X>(s: &mut [X], from: usize, to: usize) -> Result<&mut [X], Failure> {
    s.get_mut(from..to)
        .ok_or_else(|| Failure::new("differential_encode", "slice range"))
}

/// Random phases with a magnitude from 0.95 to 1.05.
fn near_one(rng: &mut Pcg32, x: &mut [C32]) {
    for v in x {
        let r = 0.95 + 0.1 * rng.next_f64();
        let angle = 2.0 * PI * rng.next_f64();
        *v = C32::new((r * libm::cos(angle)) as f32, (r * libm::sin(angle)) as f32);
    }
}

/// The tags of frames of `len` steps, their indices beside the frame start; the first frame
/// begins at step 2. No tags for `len` 0.
fn frames(tags: &mut [u32], len: usize) -> &[u32] {
    if len == 0 {
        return &[];
    }
    for (n, tag) in tags.iter_mut().enumerate() {
        let index = (n + len - 2 % len) % len;
        *tag = index as u32 | if index == 0 { FRAME_START } else { 0 };
    }
    tags
}

/// The buffers of a comparison.
struct Buffers<'a> {
    /// The output of the implementation that the others are compared with.
    want: &'a mut [C32],
    /// The output under test.
    out: &'a mut [C32],
    /// The last step behind `want`.
    want_last: &'a mut [C32],
    /// The last step under test.
    last: &'a mut [C32],
}

impl<'a> Buffers<'a> {
    fn new(c: &mut Carver<'a>, n: usize, width: usize) -> Result<Self, Failure> {
        Ok(Self {
            want: c.take::<C32>(n)?,
            out: c.take::<C32>(n)?,
            want_last: c.take::<C32>(width)?,
            last: c.take::<C32>(width)?,
        })
    }
}

/// What a comparison runs on.
#[derive(Clone, Copy)]
struct Input<'a> {
    case: &'static str,
    width: usize,
    /// The start step; ones without it.
    start: Option<&'a [C32]>,
    tags: &'a [u32],
    x: &'a [C32],
}

impl Input<'_> {
    fn fail(&self, msg: &'static str) -> Failure {
        Failure::new(self.case, msg).detail(format_args!(
            "width {}, {} samples, {} tags, table {}",
            self.width,
            self.x.len(),
            self.tags.len(),
            self.start.is_some()
        ))
    }
}

/// `Reference` in one call, `Scalar` and the facade against it in one call, and the facade in
/// chunk plans.
fn agree(i: Input<'_>, plans: u64, b: &mut Buffers<'_>) -> Result<(), Failure> {
    let (want, out) = (
        get_mut(b.want, 0, i.x.len())?,
        get_mut(b.out, 0, i.x.len())?,
    );
    let (want_last, last) = (
        get_mut(b.want_last, 0, i.width)?,
        get_mut(b.last, 0, i.width)?,
    );
    if let Some(start) = i.start {
        let start = get(start, 0, i.width)?;
        let reference = DifferentialEncodeState::with_start(i.width, start, want_last)?;
        let st = DifferentialEncodeState::with_start(i.width, start, last)?;
        agree_from(i, plans, reference, st, (want, out))
    } else {
        let reference = DifferentialEncodeState::new(i.width, want_last)?;
        let st = DifferentialEncodeState::new(i.width, last)?;
        agree_from(i, plans, reference, st, (want, out))
    }
}

/// [`agree`] with two fresh states.
fn agree_from<R: AsRef<[C32]>>(
    i: Input<'_>,
    plans: u64,
    mut reference: State<'_, R>,
    mut st: State<'_, R>,
    (want, out): (&mut [C32], &mut [C32]),
) -> Result<(), Failure> {
    Reference.differential_encode(&mut reference, i.tags, i.x, want)?;
    Scalar.differential_encode(&mut st, i.tags, i.x, out)?;
    ensure(same(want, out) && same(reference.last(), st.last()), || {
        i.fail("the scalar differs from the reference")
    })?;
    st.reset();
    Sdrk.differential_encode(&mut st, i.tags, i.x, out)?;
    ensure(same(want, out) && same(reference.last(), st.last()), || {
        i.fail("the facade differs from the reference")
    })?;
    let steps = i.x.len() / i.width;
    for k in 0..plans {
        st.reset();
        let mut pos = 0;
        let mut sizes = ChunkPlan::new(PLAN_SEED * 1000 + k, 9).sizes();
        while pos < steps {
            let end = (pos + sizes.next().unwrap_or(1).max(1)).min(steps);
            let (from, to) = (pos * i.width, end * i.width);
            let tags = if i.tags.is_empty() {
                i.tags
            } else {
                get(i.tags, pos, end)?
            };
            Sdrk.differential_encode(&mut st, tags, get(i.x, from, to)?, get_mut(out, from, to)?)?;
            pos = end;
        }
        ensure(same(want, out) && same(reference.last(), st.last()), || {
            i.fail("a chunk plan differs from one call")
        })?;
    }
    Ok(())
}

/// Lanes with and without frames from ones and from a table, whole and in chunks, and a loaded
/// step.
pub(super) fn differential_encode_c32(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "differential_encode_c32";
    let mut c = arena.carver();
    let (x, start) = (c.take::<C32>(N)?, c.take::<C32>(WIDTH)?);
    let all_tags = c.take::<u32>(N)?;
    let mut b = Buffers::new(&mut c, N, WIDTH)?;
    let mut rng = Pcg32::new(SEED, 1);
    near_one(&mut rng, x);
    near_one(&mut rng, start);
    for width in WIDTHS {
        let steps = N / width;
        for frame in FRAMES {
            let tags = frames(get_mut(all_tags, 0, steps)?, frame);
            for start in [None, Some(&*start)] {
                let i = Input {
                    case: CASE,
                    width,
                    start,
                    tags,
                    x: get(x, 0, steps * width)?,
                };
                agree(i, PLANS, &mut b)?;
            }
        }
    }
    // A loaded step is the output step before the next one: ones there give the input.
    let mut st = DifferentialEncodeState::with_start(WIDTH, &*start, &mut *b.last)?;
    let (ones, out) = (get_mut(b.want, 0, WIDTH)?, get_mut(b.out, 0, WIDTH)?);
    ones.fill(C32::new(1.0, 0.0));
    st.load(ones)?;
    let step = get(x, 0, WIDTH)?;
    Sdrk.differential_encode(&mut st, &[], step, out)?;
    ensure(same(step, out) && same(step, st.last()), || {
        Failure::new(CASE, "a step behind ones is not the step")
    })
}

/// The SIMD path of the facade against `Scalar` on every tail of its vector loops, the loop of a
/// call of one step and that of several, with extreme values among the inputs.
pub(super) fn backend_vs_scalar_differential_encode(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "backend_vs_scalar_differential_encode";
    /// Steps of the longer call; a frame starts at step 2.
    const STEPS: usize = 3;
    const SPECIALS: [f32; 10] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        1e-45,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut rng = Pcg32::new(SEED, 2);
    // Per lane: three steps of input and of two outputs, the start step and two states.
    for width in lengths(arena.remaining(), 8 * (3 * STEPS + 3)).chain(1..=67) {
        // The case of no lanes is that of no steps.
        let width = width.max(1);
        let mut c = arena.carver();
        let (x, start) = (c.take::<C32>(STEPS * width)?, c.take::<C32>(width)?);
        let (want, out) = (c.take::<C32>(STEPS * width)?, c.take::<C32>(STEPS * width)?);
        let (want_last, last) = (c.take::<C32>(width)?, c.take::<C32>(width)?);
        near_one(&mut rng, x);
        near_one(&mut rng, start);
        for k in 0..x.len() / 7 {
            let special = SPECIALS.get(k % SPECIALS.len()).copied().unwrap_or(0.0);
            let at = rng.below(x.len() as u32) as usize;
            if let Some(v) = x.get_mut(at) {
                if k % 3 == 0 {
                    v.re = special;
                } else {
                    v.im = special;
                }
            }
        }
        let mut a = DifferentialEncodeState::with_start(width, &*start, want_last)?;
        let mut d = DifferentialEncodeState::with_start(width, &*start, last)?;
        // The state goes on from call to call.
        for (steps, tags) in [
            (STEPS, &[][..]),
            (1, &[]),
            (0, &[]),
            (STEPS, &[1, 2, FRAME_START]),
            (1, &[FRAME_START | 3]),
        ] {
            let x = get(x, 0, steps * width)?;
            let want = get_mut(want, 0, steps * width)?;
            let out = get_mut(out, 0, steps * width)?;
            Scalar.differential_encode(&mut a, tags, x, want)?;
            Sdrk.differential_encode(&mut d, tags, x, out)?;
            ensure(same(want, out) && same(a.last(), d.last()), || {
                fail(CASE, "the facade differs from the scalar", width)
            })?;
        }
    }
    Ok(())
}

/// Empty input, silence, full scale, the largest and the smallest numbers, NaN and infinities in
/// one lane, which stay there until the next frame starts, and calls that are no whole steps.
pub(super) fn extremes_differential_encode(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "extremes_differential_encode";
    const W: usize = 21;
    const STEPS: usize = 14;
    const FRAME: usize = 5;
    let mut c = arena.carver();
    let (x, start) = (c.take::<C32>(W * STEPS)?, c.take::<C32>(W)?);
    let tags = frames(c.take::<u32>(STEPS)?, FRAME);
    let mut b = Buffers::new(&mut c, W * STEPS, W)?;
    start.fill(C32::new(0.0, 1.0));
    let base = Input {
        case: CASE,
        width: W,
        start: Some(&*start),
        tags,
        x: &[],
    };
    agree(Input { tags: &[], ..base }, 0, &mut b)?;
    for v in [0.0, 1.0, -1.0, f32::MAX, f32::MIN_POSITIVE, 1e-45] {
        x.fill(C32::new(v, -v));
        agree(Input { x, ..base }, 1, &mut b)?;
        agree(
            Input {
                start: None,
                tags: &[],
                x,
                ..base
            },
            1,
            &mut b,
        )?;
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Frames start at the steps 2, 7 and 12.
        for (step, clean) in [(0, 2), (2, 7), (5, 7), (11, 12), (STEPS - 1, STEPS)] {
            for lane in [0, 8, W - 1] {
                x.fill(C32::new(0.6, -0.8));
                if let Some(v) = x.get_mut(step * W + lane) {
                    v.im = bad;
                }
                agree(Input { x, ..base }, 1, &mut b)?;
                ensure(
                    b.out.iter().enumerate().all(|(i, y)| {
                        let hit = i % W == lane && (step..clean).contains(&(i / W));
                        (y.re.is_finite() && y.im.is_finite()) != hit
                    }),
                    || Failure::new(CASE, "a bad sample in another lane or frame"),
                )?;
            }
        }
    }
    let mut st = DifferentialEncodeState::new(3, get_mut(b.last, 0, 3)?)?;
    let out = get_mut(b.out, 0, 6)?;
    out.fill(C32::new(7.0, 7.0));
    for (tags, len) in [(&[][..], 4), (&[], 3), (&[0], 6), (&[0, 0, 0], 6)] {
        let r = Sdrk.differential_encode(&mut st, tags, get(x, 0, len)?, out);
        ensure(matches!(r, Err(Error::LengthMismatch { .. })), || {
            Failure::new(CASE, "a wrong length was accepted")
        })?;
    }
    ensure(
        out.iter().all(|y| *y == C32::new(7.0, 7.0))
            && st.last().iter().all(|y| *y == C32::new(1.0, 0.0)),
        || Failure::new(CASE, "a rejected call wrote"),
    )
}
