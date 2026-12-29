//! `moving_sum`, with the bits of the scalar on every level: the segments of the contract are
//! independent of each other, so the lanes take consecutive segments of the call.
//!
//! A segment inside a call is a *piece*: its first sum is formed from its window (or is the last
//! sum of the call before), every other one is `(s + x) - x[L before]`. The `W` lanes of
//! [`bundle`] each run one piece; a lane whose piece ends takes the next one (K-moving_sum-4). One
//! round moves all lanes forward by the same number of steps, at most what [`SCRATCH`] holds, in
//! [`steps`]: the samples of four floats per lane are loaded as rows and turned into one vector
//! per step, and the sums are turned back. A lane without a piece runs along on the inputs of
//! another one and writes to the scratch, and so do the lanes of a call with decimation, from whose
//! rows the outputs are picked. The last piece alone runs the recursion sample by sample, and so
//! does a call without a segment start after its first input, whose sums are one recursion. Windows
//! below [`shortest_window`] run in [`blocks`], whole segments in every lane.
//!
//! The data movement is a [`Turn`]: on 128-bit vectors four segments, of `f32` in one vector and of
//! `C32` in two; on AVX2 (also at AVX-512, K-moving_sum-5) eight segments of `f32` and four of
//! `C32` in one 256-bit vector.

use fearless_simd::{Simd as SimdToken, f32x4, f32x8, f64x2, prelude::*};
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_core::num::dot_complex_tree;
use sdrk_core::{C32, Error, Progress, Result};

use crate::Simd;
use crate::level::dispatch_fn;

/// The floats of the scratch of all lanes (R061): its steps are the most of a round, 96 for four
/// lanes of `f32`, 48 for eight and for `C32`.
const SCRATCH: usize = 384;
/// The steps of a round are a multiple of this: whole rows of four floats, two of them.
const STEP: usize = 8;
/// The shortest call that [`bundle`] takes (K-moving_sum-6).
const SHORTEST_CALL: usize = 256;
/// The floats of each of the two buffers of [`blocks`] (R061).
const BLOCK: usize = 352;

/// The shortest window of samples of `parts` floats that [`bundle`] takes; those below it run in
/// [`blocks`] (K-moving_sum-9), whose buffers hold a segment of every lane. The lanes of AVX2 have
/// eight floats together, those of `f32` elsewhere four.
const fn shortest_window(parts: usize) -> usize {
    if parts == 1 && !cfg!(target_arch = "x86_64") {
        BLOCK / 4
    } else {
        BLOCK / 8
    }
}

/// One sample: one `f32`, or the two parts of a `C32`.
type Sample<const C: usize> = [f32; C];
/// One row of a lane: four samples of `f32` or two of `C32`.
type Row = [f32; 4];

/// The data movement of one level: `W` lanes, `R` steps per row.
pub(crate) trait Turn<S: SimdToken, const W: usize, const R: usize>: Copy {
    /// The samples of one step, lane by lane.
    type V: Copy + core::ops::Add<Output = Self::V> + core::ops::Sub<Output = Self::V>;
    /// The samples of one step from memory.
    fn load(self, simd: S, v: &[f32]) -> Self::V;
    /// The samples of one step to memory.
    fn store(self, v: Self::V, to: &mut [f32]);
    /// The rows of the lanes as the vectors of the steps.
    fn steps(self, simd: S, rows: [&Row; W]) -> [Self::V; R];
    /// The vectors of the steps as the rows of the lanes.
    fn rows(self, simd: S, steps: [Self::V; R]) -> [f32x4<S>; W];
    /// The last lane of `before`, then all but the last one of `now`.
    fn next_lane(self, before: Self::V, now: Self::V) -> Self::V;
}

/// The [`Turn`]s of 128-bit vectors, with the zips of the token.
#[derive(Clone, Copy)]
pub(crate) struct Zips;

/// The 4 x 4 matrix `m` with rows and columns exchanged.
#[inline(always)]
fn transpose<S: SimdToken>([a, b, c, d]: [f32x4<S>; 4]) -> [f32x4<S>; 4] {
    let (ac, bd) = (a.zip_low(c), b.zip_low(d));
    let (ca, db) = (a.zip_high(c), b.zip_high(d));
    [
        ac.zip_low(bd),
        ac.zip_high(bd),
        ca.zip_low(db),
        ca.zip_high(db),
    ]
}

/// The first complex samples of `a` and `b`, and the second ones.
#[inline(always)]
fn exchange<S: SimdToken>(a: f32x4<S>, b: f32x4<S>) -> (f32x4<S>, f32x4<S>) {
    let (a, b): (f64x2<S>, f64x2<S>) = (a.bitcast(), b.bitcast());
    (a.zip_low(b).bitcast(), a.zip_high(b).bitcast())
}

impl<S: SimdToken> Turn<S, 4, 4> for Zips {
    type V = f32x4<S>;

    #[inline(always)]
    fn load(self, simd: S, v: &[f32]) -> f32x4<S> {
        f32x4::from_slice(simd, v)
    }

    #[inline(always)]
    fn store(self, v: f32x4<S>, to: &mut [f32]) {
        v.store_slice(to);
    }

    #[inline(always)]
    fn steps(self, simd: S, rows: [&Row; 4]) -> [f32x4<S>; 4] {
        transpose(rows.map(|r| f32x4::from_slice(simd, r)))
    }

    #[inline(always)]
    fn rows(self, _: S, steps: [f32x4<S>; 4]) -> [f32x4<S>; 4] {
        transpose(steps)
    }

    #[inline(always)]
    fn next_lane(self, before: f32x4<S>, now: f32x4<S>) -> f32x4<S> {
        before.slide::<3>(now)
    }
}

impl<S: SimdToken> Turn<S, 4, 2> for Zips {
    /// Two 128-bit vectors on every level that runs this.
    type V = f32x8<S>;

    #[inline(always)]
    fn load(self, simd: S, v: &[f32]) -> f32x8<S> {
        f32x8::from_slice(simd, v)
    }

    #[inline(always)]
    fn store(self, v: f32x8<S>, to: &mut [f32]) {
        v.store_slice(to);
    }

    #[inline(always)]
    fn steps(self, simd: S, rows: [&Row; 4]) -> [f32x8<S>; 2] {
        let [a, b, c, d] = rows.map(|r| f32x4::from_slice(simd, r));
        let ((a, b), (c, d)) = (exchange(a, b), exchange(c, d));
        [a.combine(c), b.combine(d)]
    }

    #[inline(always)]
    fn rows(self, _: S, [first, second]: [f32x8<S>; 2]) -> [f32x4<S>; 4] {
        let ((a, c), (b, d)) = (first.split(), second.split());
        let ((a, b), (c, d)) = (exchange(a, b), exchange(c, d));
        [a, b, c, d]
    }

    #[inline(always)]
    fn next_lane(self, before: f32x8<S>, now: f32x8<S>) -> f32x8<S> {
        before.slide::<6>(now)
    }
}

/// `sum = (sum + x) - old` for `x` and `old` of `W` lanes, all slices of the same length, a
/// multiple of [`STEP`]; every sum to `out`.
#[inline(always)]
fn steps<S: SimdToken, T: Turn<S, W, R>, const C: usize, const W: usize, const R: usize>(
    simd: S,
    turn: T,
    x: [&[Sample<C>]; W],
    old: [&[Sample<C>]; W],
    out: [&mut [Sample<C>]; W],
    sum: &mut [Sample<C>; W],
) {
    let n = x.first().map_or(0, |x| x.len()) * C / 4;
    // The slices as `n` rows each, so that the loop needs no other bound.
    let x = x.map(|v| v.as_flattened().as_chunks::<4>().0.split_at(n).0);
    let old = old.map(|v| v.as_flattened().as_chunks::<4>().0.split_at(n).0);
    let mut out = out.map(|v| {
        v.as_flattened_mut()
            .as_chunks_mut::<4>()
            .0
            .split_at_mut(n)
            .0
    });
    let mut s = turn.load(simd, sum.as_flattened());
    for i in 0..n {
        let x = turn.steps(simd, x.map(|v| v.get(i).unwrap_or(&[0.0; 4])));
        let old = turn.steps(simd, old.map(|v| v.get(i).unwrap_or(&[0.0; 4])));
        let mut sums = [s; R];
        for ((o, x), old) in sums.iter_mut().zip(x).zip(old) {
            s = (s + x) - old;
            *o = s;
        }
        for (o, row) in out.iter_mut().zip(turn.rows(simd, sums)) {
            if let Some(o) = o.get_mut(i) {
                row.store_slice(o);
            }
        }
    }
    turn.store(s, sum.as_flattened_mut());
}

/// `acc + block` per value: a block of eight samples to the eight partial sums of a window.
#[inline(always)]
fn add_block<S: SimdToken, const C: usize>(simd: S, acc: &mut [f32x8<S>; C], block: &[f32]) {
    for (a, x) in acc.iter_mut().zip(block.as_chunks::<8>().0) {
        *a += f32x8::from_slice(simd, x);
    }
}

/// The partial sums of a window whose newest sample is `newest`, before any other sample.
///
/// Sample `r` of a block of eight, which stays in the order of the memory, belongs to partial
/// sum `(8 - r) mod 8` of the contract: the newest sample is partial sum 0 alone, the one before
/// it (`r = 7`) the first of partial sum 1.
#[inline(always)]
fn begin<S: SimdToken, const C: usize>(simd: S, newest: &Sample<C>) -> [f32x8<S>; C] {
    let mut first = [[0.0f32; C]; 8];
    let [f, ..] = &mut first;
    for (f, x) in f.iter_mut().zip(newest) {
        *f += x;
    }
    let mut acc = [f32x8::splat(simd, 0.0); C];
    for (a, x) in acc.iter_mut().zip(first.as_flattened().as_chunks::<8>().0) {
        *a = f32x8::from_slice(simd, x);
    }
    acc
}

/// The rest of a window, oldest sample first, into the partial sums, and their tree. The oldest
/// block is filled up with zeros, which change no partial sum (K-dot_complex-2).
#[inline(always)]
fn finish<S: SimdToken, const C: usize>(
    simd: S,
    mut acc: [f32x8<S>; C],
    older: &[Sample<C>],
) -> Sample<C> {
    let (oldest, blocks) = older.as_rchunks::<8>();
    for block in blocks.iter().rev() {
        add_block(simd, &mut acc, block.as_flattened());
    }
    let mut block = [[0.0f32; C]; 8];
    for (b, x) in block.iter_mut().rev().zip(oldest.iter().rev()) {
        *b = *x;
    }
    add_block(simd, &mut acc, block.as_flattened());
    let mut sums = [[0.0f32; C]; 8];
    for (s, a) in sums
        .as_flattened_mut()
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(acc)
    {
        a.store_slice(s);
    }
    let [a0, a7, a6, a5, a4, a3, a2, a1] = sums;
    let mut sum = [0.0; C];
    for (c, s) in sum.iter_mut().enumerate() {
        let part = |a: Sample<C>| a.get(c).copied().unwrap_or(0.0);
        *s = dot_complex_tree([a0, a1, a2, a3, a4, a5, a6, a7].map(part));
    }
    sum
}

/// The first sums of `K` segments, whose windows are the samples `older`, all of the same length,
/// and `newest`: the partial sums of all of them in one loop, as each alone waits for its own
/// additions.
#[inline(always)]
fn starts<S: SimdToken, const C: usize, const K: usize>(
    simd: S,
    older: [&[Sample<C>]; K],
    newest: [Sample<C>; K],
) -> [Sample<C>; K] {
    let mut acc = newest.map(|x| begin(simd, &x));
    let blocks = older.map(|w| w.as_rchunks::<8>().1);
    let n = blocks.iter().map(|b| b.len()).min().unwrap_or(0);
    for i in (0..n).rev() {
        for (acc, blocks) in acc.iter_mut().zip(&blocks) {
            if let Some(block) = blocks.get(i) {
                add_block(simd, acc, block.as_flattened());
            }
        }
    }
    let mut sums = newest;
    for ((s, acc), w) in sums.iter_mut().zip(acc).zip(older) {
        *s = finish(simd, acc, w.as_rchunks::<8>().0);
    }
    sums
}

/// The samples of a call: its inputs and the `L` before them.
#[derive(Clone, Copy)]
struct Samples<'a, const C: usize> {
    /// The ring of the state; value `t` is the last input at position `t` of a segment.
    hist: &'a [Sample<C>],
    /// The position of input 0 in its segment.
    position: usize,
    input: &'a [Sample<C>],
}

impl<'a, const C: usize> Samples<'a, C> {
    /// The samples that leave the windows of the inputs from `at` on, `L` before them: as many as
    /// lie together, at least one, and at least to the end of the segment from input `L` on.
    #[inline(always)]
    fn leaving(&self, at: usize) -> &'a [Sample<C>] {
        let length = self.hist.len();
        if let Some(i) = at.checked_sub(length) {
            return self.input.get(i..).unwrap_or_default();
        }
        let t = self.position + at;
        let t = t.checked_sub(length).unwrap_or(t);
        // Up to input `L`, the first one that does not replace a sample of the ring.
        let end = length.min(t + (length - at));
        self.hist.get(t..end).unwrap_or_default()
    }

    /// The window before the segment start at input `at` where it reaches before the call: the
    /// samples of the ring, then those of the call.
    #[inline(always)]
    fn split_window(&self, at: usize) -> (&'a [Sample<C>], &'a [Sample<C>]) {
        let end = if at == 0 {
            self.hist.len()
        } else {
            self.position
        };
        (
            self.hist.get(1..end).unwrap_or_default(),
            self.input.get(..at).unwrap_or_default(),
        )
    }

    /// The first sum of the segment that starts at input `at`, whose window reaches before the
    /// call.
    #[inline(always)]
    fn first_start<S: SimdToken>(&self, simd: S, at: usize) -> Sample<C> {
        let newest = self.input.get(at).unwrap_or(&[0.0; C]);
        let (mut ring, call) = self.split_window(at);
        let mut acc = begin(simd, newest);
        let (rest, blocks) = call.as_rchunks::<8>();
        for block in blocks.iter().rev() {
            add_block(simd, &mut acc, block.as_flattened());
        }
        if !rest.is_empty() {
            // The block that is in both.
            let mut block = [[0.0f32; C]; 8];
            let mut to = block.iter_mut().rev();
            // `rest` first: the zip takes no value of `to` after its end.
            for (x, b) in rest.iter().rev().zip(to.by_ref()) {
                *b = *x;
            }
            let (older, newer) = ring.split_at(ring.len().saturating_sub(8 - rest.len()));
            for (b, x) in to.zip(newer.iter().rev()) {
                *b = *x;
            }
            ring = older;
            add_block(simd, &mut acc, block.as_flattened());
        }
        finish(simd, acc, ring)
    }
}

/// The outputs of a run of sums: every `decimation`-th of them, the first after `countdown` others.
struct Outputs<'a, const C: usize> {
    to: &'a mut [Sample<C>],
    decimation: usize,
    countdown: usize,
}

impl<'a, const C: usize> Outputs<'a, C> {
    /// The outputs of the next `n` sums, taken off.
    #[inline(always)]
    fn take(&mut self, n: usize) -> Outputs<'a, C> {
        let (count, left) = if self.decimation == 1 {
            (n, 0)
        } else {
            let count = n.saturating_sub(self.countdown).div_ceil(self.decimation);
            (count, self.countdown + count * self.decimation - n)
        };
        let to = core::mem::take(&mut self.to);
        let (to, rest) = to.split_at_mut(count.min(to.len()));
        self.to = rest;
        Outputs {
            to,
            decimation: self.decimation,
            countdown: core::mem::replace(&mut self.countdown, left),
        }
    }

    /// Writes the outputs of `sums`, the next ones.
    #[inline(always)]
    fn write(&mut self, sums: &[Sample<C>]) {
        let decimation = self.decimation;
        let run = self.take(sums.len());
        let picked = sums.iter().skip(run.countdown).step_by(decimation);
        for (o, s) in run.to.iter_mut().zip(picked) {
            *o = *s;
        }
    }
}

/// The recursion sample by sample: the sums of the inputs `x` after `sum`, with the samples `old`
/// that leave the window. Returns the last sum.
#[inline(always)]
fn recursion<const C: usize>(
    mut sum: Sample<C>,
    x: &[Sample<C>],
    old: &[Sample<C>],
    out: &mut Outputs<'_, C>,
) -> Sample<C> {
    let mut next = |x: &Sample<C>, old: &Sample<C>| {
        for ((s, x), old) in sum.iter_mut().zip(x).zip(old) {
            *s = (*s + x) - old;
        }
        sum
    };
    let mut run = out.take(x.len().min(old.len()));
    if run.decimation == 1 {
        for ((o, x), old) in run.to.iter_mut().zip(x).zip(old) {
            *o = next(x, old);
        }
    } else {
        for (x, old) in x.iter().zip(old) {
            let s = next(x, old);
            if run.countdown == 0 {
                run.write(&[s]);
            } else {
                run.countdown -= 1;
            }
        }
    }
    sum
}

/// The sums of a window of one sample: every one is a segment start, the input added to `+0.0`.
/// Returns the last sum, `sum` without inputs.
#[inline(always)]
fn single<const C: usize>(
    input: &[Sample<C>],
    sum: Sample<C>,
    out: &mut Outputs<'_, C>,
) -> Sample<C> {
    let start = |x: &Sample<C>| x.map(|x| 0.0 + x);
    let run = out.take(input.len());
    if run.decimation == 1 {
        for (o, x) in run.to.iter_mut().zip(input) {
            *o = start(x);
        }
    } else {
        let picked = input.iter().skip(run.countdown).step_by(run.decimation);
        for (o, x) in run.to.iter_mut().zip(picked) {
            *o = start(x);
        }
    }
    input.last().map_or(sum, start)
}

/// A lane: the rest of its piece.
struct Lane<'a, const C: usize> {
    /// The next input.
    at: usize,
    /// The inputs left.
    left: usize,
    out: Outputs<'a, C>,
}

impl<const C: usize> Lane<'_, C> {
    /// The next inputs of the piece whose samples `L` before them lie together.
    #[inline(always)]
    fn run(&self, samples: Samples<'_, C>) -> usize {
        self.left.min(samples.leaving(self.at).len())
    }

    /// The next `n` inputs, at most a [`run`](Self::run), after `sum`, sample by sample.
    /// Returns their last sum.
    #[inline(always)]
    fn alone(&mut self, samples: Samples<'_, C>, n: usize, sum: Sample<C>) -> Sample<C> {
        let x = samples.input.get(self.at..self.at + n);
        let old = samples.leaving(self.at);
        self.at += n;
        self.left -= n;
        recursion(sum, x.unwrap_or_default(), old, &mut self.out)
    }

    /// [`alone`](Self::alone) for the rest of the piece.
    #[inline(always)]
    fn rest(&mut self, samples: Samples<'_, C>, mut sum: Sample<C>) -> Sample<C> {
        while self.left > 0 {
            sum = self.alone(samples, self.run(samples).max(1), sum);
        }
        sum
    }
}

/// The pieces of a call that no lane has taken yet.
struct Pieces<'a, const C: usize, const K: usize> {
    samples: Samples<'a, C>,
    /// The first input of the next piece.
    at: usize,
    out: Outputs<'a, C>,
    /// The first sums of the next segments, `ready` of them, the next one last.
    starts: [Sample<C>; K],
    ready: usize,
}

impl<'a, const C: usize, const K: usize> Pieces<'a, C, K> {
    /// The next piece that has an input after its segment start, and the sum before that input;
    /// the outputs of the starts are written. `sum` is the last sum before the call, which
    /// the first piece may go on from, and becomes the last start.
    #[inline(always)]
    fn next<S: SimdToken>(&mut self, simd: S, sum: &mut Sample<C>) -> Option<Lane<'a, C>> {
        let length = self.samples.hist.len();
        loop {
            let left = self.samples.input.len() - self.at;
            if left == 0 {
                return None;
            }
            let at = self.at;
            let position = if at == 0 { self.samples.position } else { 0 };
            let n = left.min(length - position);
            self.at += n;
            let mut out = self.out.take(n);
            if position > 0 {
                return Some(Lane { at, left: n, out });
            }
            *sum = self.start(simd, at);
            out.write(core::slice::from_ref(sum));
            if n > 1 {
                return Some(Lane {
                    at: at + 1,
                    left: n - 1,
                    out,
                });
            }
        }
    }

    /// The first sum of the segment that starts at input `at`.
    #[inline(always)]
    fn start<S: SimdToken>(&mut self, simd: S, at: usize) -> Sample<C> {
        let Samples { hist, input, .. } = self.samples;
        let before = hist.len() - 1;
        if at < before {
            return self.samples.first_start(simd, at);
        }
        if self.ready == 0 {
            // The windows of the next `K` segments; past the end of the call that of this one.
            let window = |k: usize| {
                let at = at + (K - 1 - k) * hist.len();
                let (older, from) = input.split_at_checked(at)?;
                Some((older.get(at - before..)?, *from.first()?))
            };
            let this = window(K - 1).unwrap_or((&[], [0.0; C]));
            // The last segment of the call: its window alone.
            if K.checked_sub(2).is_none_or(|k| window(k).is_none()) {
                let [sum] = starts(simd, [this.0], [this.1]);
                return sum;
            }
            let windows: [_; K] = core::array::from_fn(|k| window(k).unwrap_or(this));
            self.starts = starts(simd, windows.map(|w| w.0), windows.map(|w| w.1));
            self.ready = K;
        }
        self.ready -= 1;
        self.starts.get(self.ready).copied().unwrap_or([0.0; C])
    }
}

/// The sums of the pieces of a call on `W` lanes; `sum` is the last one before the call. Returns the
/// last one.
#[inline(always)]
fn bundle<
    'a,
    S: SimdToken,
    T: Turn<S, W, R>,
    const C: usize,
    const W: usize,
    const R: usize,
    const K: usize,
>(
    simd: S,
    turn: T,
    mut pieces: Pieces<'a, C, K>,
    sum: Sample<C>,
) -> Sample<C> {
    let samples = pieces.samples;
    let input = samples.input;
    let decimation = pieces.out.decimation;
    let mut lanes: [Lane<'a, C>; W] = core::array::from_fn(|_| Lane {
        at: 0,
        left: 0,
        out: Outputs {
            to: &mut [],
            decimation,
            countdown: 0,
        },
    });
    // The last sum of every lane; `last` is the lane of the last piece.
    let mut sums = [sum; W];
    let mut last = 0;
    let round = const { SCRATCH / (W * C) };
    let mut scratch = [0.0f32; SCRATCH];
    let (scratch, _) = scratch.as_chunks_mut::<C>();
    loop {
        // Every lane to a run of a whole block, or to the end of the pieces.
        let (mut n, mut active, mut some) = (round, 0, 0);
        for (j, (lane, sum)) in lanes.iter_mut().zip(&mut sums).enumerate() {
            loop {
                if lane.left == 0 {
                    if pieces.at == input.len() {
                        break;
                    }
                    last = j;
                    if let Some(piece) = pieces.next(simd, sum) {
                        *lane = piece;
                    }
                }
                let run = lane.run(samples);
                if run >= STEP {
                    (n, active, some) = (n.min(run), active + 1, lane.at);
                    break;
                }
                *sum = lane.alone(samples, run, *sum);
            }
        }
        if active < 2 {
            // The last piece.
            for (lane, sum) in lanes.iter_mut().zip(&mut sums) {
                *sum = lane.rest(samples, *sum);
            }
            break;
        }
        let n = n - n % STEP;
        // A lane without a piece reads what another one reads.
        let from: [usize; W] = core::array::from_fn(|j| match lanes.get(j) {
            Some(lane) if lane.left > 0 => lane.at,
            _ => some,
        });
        let x = from.map(|at| input.get(at..at + n).unwrap_or_default());
        let old = from.map(|at| samples.leaving(at).get(..n).unwrap_or_default());
        let direct = decimation == 1;
        let mut to = lanes.iter_mut().zip(scratch.chunks_exact_mut(round));
        let out: [&mut [Sample<C>]; W] = core::array::from_fn(|_| match to.next() {
            Some((lane, _)) if direct && lane.left > 0 => lane.out.take(n).to,
            Some((_, scratch)) => scratch.split_at_mut(n).0,
            None => &mut [],
        });
        let before = sums;
        steps(simd, turn, x, old, out, &mut sums);
        let all = lanes
            .iter_mut()
            .zip(scratch.chunks_exact(round))
            .zip(&mut sums)
            .zip(before);
        for (((lane, scratch), sum), before) in all {
            if lane.left == 0 {
                // It ran along; its sum may be the last one of the call.
                *sum = before;
                continue;
            }
            if !direct {
                lane.out.write(scratch.split_at(n).0);
            }
            lane.at += n;
            lane.left -= n;
        }
    }
    sums.get(last).copied().unwrap_or(sum)
}

/// The rows of `W` segments of `length` samples, the first one at `from`; the last row of a segment
/// may go past its end.
#[inline(always)]
fn segment_rows<const C: usize, const W: usize>(
    input: &[Sample<C>],
    from: usize,
    length: usize,
    rows: usize,
) -> [&[Row]; W] {
    core::array::from_fn(|j| {
        let v = input.get(from + j * length..).unwrap_or_default();
        v.as_flattened().as_chunks::<4>().0.split_at(rows).0
    })
}

/// The first sums of the segments in the lanes: `newest`, then the steps `older` of their windows
/// (oldest first, `W C` floats each) from the end, in the order of [`begin`] and [`finish`].
#[inline(always)]
fn starts_in_lanes<S: SimdToken, T: Turn<S, W, R>, const W: usize, const R: usize>(
    simd: S,
    turn: T,
    newest: T::V,
    older: &[f32],
    floats: usize,
) -> T::V {
    let zero = turn.load(simd, [0.0; 8].split_at(floats).0);
    let mut acc = [zero; 8];
    let [first, ..] = &mut acc;
    *first = zero + newest;
    let blocks = older.rchunks_exact(8 * floats);
    let oldest = blocks.remainder();
    for block in blocks {
        for (a, x) in acc.iter_mut().zip(block.chunks_exact(floats)) {
            *a = *a + turn.load(simd, x);
        }
    }
    let rest = acc.iter_mut().rev().zip(oldest.rchunks_exact(floats));
    for (a, x) in rest {
        *a = *a + turn.load(simd, x);
    }
    let [a0, a7, a6, a5, a4, a3, a2, a1] = acc;
    ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7))
}

/// Whole segments shorter than [`shortest_window`] from input `at` on, `W` of them at a time, whose
/// starts are formed in the lanes too (K-moving_sum-9). `at` is a segment start whose window lies in
/// the call. Returns the input behind the last block and `sum` or the last sum of the block.
///
/// Where `L` is no multiple of the steps of a row, the last row of a segment goes past its end: what
/// it reads there is not used, and what it writes there is written over by the next segment, since
/// the rows are written from the last to the first. The last segment writes past the block, so the
/// block needs as many inputs behind it.
#[allow(
    clippy::large_stack_frames,
    reason = "the lint counts the temporaries of the inlined vector steps before optimization; \
              the buffers are two arrays of 352 `f32` (2816 bytes)"
)]
#[inline(always)]
fn blocks<S: SimdToken, T: Turn<S, W, R>, const C: usize, const W: usize, const R: usize>(
    simd: S,
    turn: T,
    samples: Samples<'_, C>,
    mut at: usize,
    out: &mut Outputs<'_, C>,
    mut sum: Sample<C>,
) -> (usize, Sample<C>) {
    let (input, length) = (samples.input, samples.hist.len());
    let rows = length.div_ceil(R);
    let (size, span) = (W * length, (W - 1) * length + rows * R);
    // The floats of a step, of a row of the lanes and of a segment in the lanes.
    let (step, row, segment) = (W * C, W * C * R, W * C * length);
    if at + span > input.len() {
        return (at, sum);
    }
    // Step `t`: the samples `t` of the segments of the last block, of which the last lane is the
    // segment before the next one, and those one window before the segments in the lanes, whose
    // sums take their places.
    let (mut x, mut sums) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
    let direct = out.decimation == 1;
    let mut filled = false;
    while at + span <= input.len() {
        if !filled {
            let [before] = segment_rows::<C, 1>(input, at - length, length, rows);
            for (x, before) in x.chunks_exact_mut(row).zip(before) {
                let steps = turn.steps(simd, [before; W]);
                for (x, v) in x.chunks_exact_mut(step).zip(steps) {
                    turn.store(v, x);
                }
            }
        }
        let now = segment_rows::<C, W>(input, at, length, rows);
        let (x_rows, _) = x.split_at_mut(rows * row);
        let (sums_rows, _) = sums.split_at_mut(rows * row);
        let to = x_rows
            .chunks_exact_mut(row)
            .zip(sums_rows.chunks_exact_mut(row));
        for (i, (x, old)) in to.enumerate() {
            let now = turn.steps(simd, now.map(|v| v.get(i).unwrap_or(&[0.0; 4])));
            let old = old.chunks_exact_mut(step);
            for ((x, old), now) in x.chunks_exact_mut(step).zip(old).zip(now) {
                turn.store(turn.next_lane(turn.load(simd, x), now), old);
                turn.store(now, x);
            }
        }
        let (newest, older) = x.split_at(segment).0.split_at(step);
        let (first, old) = sums.split_at_mut(segment).0.split_at_mut(step);
        let mut s = starts_in_lanes(simd, turn, turn.load(simd, newest), old, step);
        turn.store(s, first);
        for (x, old) in older.chunks_exact(step).zip(old.chunks_exact_mut(step)) {
            s = (s + turn.load(simd, x)) - turn.load(simd, old);
            turn.store(s, old);
        }
        let mut last = [[0.0f32; C]; W];
        turn.store(s, last.as_flattened_mut());
        sum = last.last().copied().unwrap_or(sum);
        let to = if direct {
            &mut *out.to
        } else {
            x.as_chunks_mut::<C>().0
        };
        let (sums, _) = sums.split_at(rows * row);
        for (i, sums) in sums.chunks_exact(row).enumerate().rev() {
            let mut to = to.get_mut(i * R..).unwrap_or_default();
            let sums = core::array::from_fn(|t| {
                turn.load(simd, sums.split_at(t * step).1.split_at(step).0)
            });
            for (j, row) in turn.rows(simd, sums).iter().enumerate() {
                if j > 0 {
                    to = to.split_at_mut(length).1;
                }
                if let Some(to) = to.as_flattened_mut().first_chunk_mut::<4>() {
                    row.store_slice(to);
                }
            }
        }
        if direct {
            out.take(size);
        } else {
            out.write(x.as_chunks::<C>().0.split_at(size).0);
        }
        filled = direct;
        at += size;
    }
    (at, sum)
}

/// A call: the sums of `input` to `out`, one per `decimation` inputs, divided by `divisor` for the
/// mean. Returns the last sum. `SHORT`: the window is shorter than [`shortest_window`]; the two
/// cases are functions of their own, since the stack of both together is beyond R061.
#[inline(always)]
pub(crate) fn whole_call<
    S: SimdToken,
    T: Turn<S, W, R>,
    const C: usize,
    const W: usize,
    const R: usize,
    const K: usize,
    const SHORT: bool,
>(
    simd: S,
    turn: T,
    call: Call<'_, C>,
) {
    let one = call.segments() <= 1;
    let Call {
        samples,
        sum,
        decimation,
        countdown,
        divisor,
        output,
    } = call;
    let mut out = Outputs {
        to: &mut *output,
        decimation,
        countdown,
    };
    let Samples {
        hist,
        position,
        input,
    } = samples;
    *sum = if position > 0 && input.len() <= hist.len() - position {
        let old = hist.get(position..).unwrap_or_default();
        recursion(*sum, input, old, &mut out)
    } else if SHORT && hist.len() == 1 {
        single(input, *sum, &mut out)
    } else {
        let mut pieces = Pieces::<C, K> {
            samples,
            at: 0,
            out,
            starts: [[0.0; C]; K],
            ready: 0,
        };
        if one || SHORT || input.len() < SHORTEST_CALL {
            let mut last = *sum;
            while let Some(mut piece) = pieces.next(simd, &mut last) {
                last = piece.rest(samples, last);
                if SHORT && pieces.at >= hist.len() {
                    let at = pieces.at;
                    (pieces.at, last) = blocks(simd, turn, samples, at, &mut pieces.out, last);
                    if pieces.at > at {
                        // Those of segments that are done.
                        pieces.ready = 0;
                    }
                }
            }
            last
        } else {
            bundle(simd, turn, pieces, *sum)
        }
    };
    if let Some(divisor) = divisor {
        let d = f32x8::splat(simd, divisor);
        let (blocks, rest) = output.as_flattened_mut().as_chunks_mut::<8>();
        for block in blocks {
            (f32x8::from_slice(simd, block) / d).store_slice(block);
        }
        for v in rest {
            *v /= divisor;
        }
    }
}

/// The arguments of a call.
pub(crate) struct Call<'a, const C: usize> {
    samples: Samples<'a, C>,
    /// The last sum, before and after the call.
    sum: &'a mut Sample<C>,
    decimation: usize,
    countdown: usize,
    /// The length of the window for the mean.
    divisor: Option<f32>,
    output: &'a mut [Sample<C>],
}

impl<const C: usize> Call<'_, C> {
    /// The segments that the call has a part of.
    #[inline(always)]
    pub(crate) fn segments(&self) -> usize {
        let Samples {
            hist,
            position,
            input,
        } = self.samples;
        (position + input.len()).div_ceil(hist.len())
    }
}

/// The segment starts formed in one loop: `most`, on NEON one (K-moving_sum-7).
const fn starts_at_once(most: usize) -> usize {
    if cfg!(target_arch = "aarch64") {
        1
    } else {
        most
    }
}

/// `f32` at the level of `simd`.
#[inline(always)]
fn call_f32<S: SimdToken, const SHORT: bool>(simd: S, call: Call<'_, 1>) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = simd.level().as_avx2() {
        if SHORT {
            crate::x86::moving_sum::call_short_f32(t, call);
        } else {
            crate::x86::moving_sum::call_f32(t, call);
        }
        return;
    }
    whole_call::<_, _, 1, 4, 4, { starts_at_once(4) }, SHORT>(simd, Zips, call);
}

/// `C32` at the level of `simd`.
#[inline(always)]
fn call_c32<S: SimdToken, const SHORT: bool>(simd: S, call: Call<'_, 2>) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = simd.level().as_avx2() {
        if SHORT {
            crate::x86::moving_sum::call_short_c32(t, call);
        } else {
            crate::x86::moving_sum::call_c32(t, call);
        }
        return;
    }
    whole_call::<_, _, 2, 4, 2, { starts_at_once(2) }, SHORT>(simd, Zips, call);
}

dispatch_fn!(fn run_f32(call: Call<'_, 1>) => call_f32::<_, false>);
dispatch_fn!(fn run_short_f32(call: Call<'_, 1>) => call_f32::<_, true>);
dispatch_fn!(fn run_c32(call: Call<'_, 2>) => call_c32::<_, false>);
dispatch_fn!(fn run_short_c32(call: Call<'_, 2>) => call_c32::<_, true>);

macro_rules! impl_moving_sum {
    ($t:ty, $parts:literal, $run:ident, $short:ident) => {
        impl MovingSum<$t> for Simd {
            fn moving_sum<S: AsRef<[$t]> + AsMut<[$t]>>(
                &self,
                state: &mut MovingSumState<$t, S>,
                input: &[$t],
                output: &mut [$t],
            ) -> Result<Progress> {
                const RANGE: Error = Error::Internal("moving sum range");
                let done = state.progress(input.len(), output.len());
                let (n, m) = (done.consumed, done.produced);
                let input = input.get(..n).ok_or(RANGE)?;
                let output = output.get_mut(..m).ok_or(RANGE)?;
                if n == 0 {
                    return Ok(done);
                }
                let p = state.parts_mut();
                let length = p.hist.len();
                let position = *p.position;
                let run = if length < shortest_window($parts) {
                    $short
                } else {
                    $run
                };
                run(Call {
                    samples: Samples {
                        hist: bytemuck::cast_slice(p.hist),
                        position,
                        input: bytemuck::cast_slice(input),
                    },
                    sum: bytemuck::cast_mut(p.sum),
                    decimation: p.decimation,
                    countdown: *p.countdown,
                    divisor: match p.output {
                        MovingSumOutput::Sum => None,
                        // At most 65 536, exact in `f32`.
                        MovingSumOutput::Mean => Some(length as f32),
                    },
                    output: bytemuck::cast_slice_mut(output),
                });
                *p.countdown = *p.countdown + m * p.decimation - n;
                // The last inputs into the ring, at most once around its end.
                let from = n.saturating_sub(length);
                let start = position + from;
                let start = if start < length {
                    start
                } else {
                    start % length
                };
                let last = input.get(from..).ok_or(RANGE)?;
                let (a, b) = last.split_at(last.len().min(length - start));
                p.hist
                    .get_mut(start..start + a.len())
                    .ok_or(RANGE)?
                    .copy_from_slice(a);
                p.hist.get_mut(..b.len()).ok_or(RANGE)?.copy_from_slice(b);
                let end = position + n;
                *p.position = if end < length { end } else { end % length };
                Ok(done)
            }
        }
    };
}
impl_moving_sum!(f32, 1, run_f32, run_short_f32);
impl_moving_sum!(C32, 2, run_c32, run_short_c32);
