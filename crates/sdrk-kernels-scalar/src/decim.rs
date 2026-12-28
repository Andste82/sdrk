//! Scalar implementations of `fir_decimate` and `resample`.

use super::block;
use super::target::{Native, Target};
use crate::Scalar;
use sdrk_core::kernels::decim::{
    FirDecimState, FirDecimate, Resample, ResampleReal, ResampleRealState, ResampleState,
};
use sdrk_core::kernels::filter::update_history;
use sdrk_core::num::Acc64;
use sdrk_core::timing::Progress;
use sdrk_core::{C32, CQ15, Q15};
use sdrk_core::{Error, Result};

/// Multiply-accumulate rules of the scalar for one sample type.
pub(super) trait FbMac: Copy {
    /// Tap type.
    type Tap: Copy + Default;
    /// Accumulator.
    type Acc: Copy;
    /// Whether [`WIDE_GROUP`] outputs are computed together (the real types, whose outputs
    /// take one accumulator each) instead of [`NARROW_GROUP`].
    const WIDE: bool;
    /// The consecutive outputs of one step of [`tap_blocks`] (4 or 8), or 0 where the groups of
    /// windows one sample apart load the samples of every output for each tap (the integer
    /// types).
    const STEP: usize = 0;
    /// Whether the groups other than taps and windows both one apart (`(l, s) != (1, 1)`:
    /// [`group_rows`], taps `l > 1` apart, and [`group_strided`], windows `s > 1` apart for
    /// every `l`, so pure decimation by the polyphase engine too) take [`branch_dots`]: each output
    /// the dot product of a chunk of gathered taps with its consecutive samples, instead of the
    /// products of one tap with the samples of every output (K-resample-6: faster for `Q15`, whose
    /// outputs take one exact `i64` sum each; slower for `CQ15`, CI run 50021949250).
    const BRANCH_DOTS: bool = false;
    /// Partial sums per output of `fir_decimate` (1 or 4; 4 for `C32`, K-fir_decimate-9): tap `k`
    /// of `N` adds to sum `(N - 1 - k) mod SUMS`, and the sums are added at the end in a fixed
    /// tree ([`tree`]). `fir` and the polyphase filters keep one sum.
    const SUMS: usize = 1;
    fn zero() -> Self::Acc;
    /// The sum of two accumulators (the tree of [`FbMac::SUMS`]).
    fn combine(a: Self::Acc, b: Self::Acc) -> Self::Acc;
    fn mac(acc: &mut Self::Acc, h: Self::Tap, x: Self);
    /// [`FbMac::mac`] where the caller guarantees that the sum cannot saturate (fewer than
    /// 2^32 products of at most 2^30 each in an `i64`): the same result without the check.
    #[inline]
    fn mac_exact(acc: &mut Self::Acc, h: Self::Tap, x: Self) {
        Self::mac(acc, h, x);
    }
    fn finish(acc: Self::Acc) -> Self;
    /// The `count` outputs of `fir_decimate` (windows `s` samples apart, the first one after
    /// `seen` samples of `input`): [`progression`], unless the type has a faster form with the
    /// same bits for the target.
    #[inline]
    fn decimate_outputs(
        taps: &[Self::Tap],
        hist: &[Self],
        input: &[Self],
        seen: usize,
        s: usize,
        out: &mut [Self],
    ) -> Result<()> {
        let count = out.len();
        decimation_progression(taps, hist, input, seen, s, count, out.iter_mut())
    }
}

impl FbMac for C32 {
    const WIDE: bool = false;
    // Four outputs per step: eight accumulators, the eight taps of a block and the samples of a
    // step fit the 32 floating-point registers of AArch64.
    const STEP: usize = 4;
    const SUMS: usize = 4;
    type Tap = f32;
    type Acc = (f32, f32);
    #[inline]
    fn zero() -> Self::Acc {
        (0.0, 0.0)
    }
    #[inline]
    fn mac(acc: &mut Self::Acc, h: f32, x: C32) {
        acc.0 += h * x.re;
        acc.1 += h * x.im;
    }
    #[inline]
    fn combine(a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (a.0 + b.0, a.1 + b.1)
    }
    #[inline]
    fn finish(acc: Self::Acc) -> C32 {
        C32::new(acc.0, acc.1)
    }
}

impl FbMac for CQ15 {
    const WIDE: bool = false;
    type Tap = Q15;
    type Acc = (Acc64, Acc64);
    #[inline]
    fn zero() -> Self::Acc {
        (Acc64::default(), Acc64::default())
    }
    #[inline]
    fn mac(acc: &mut Self::Acc, h: Q15, x: CQ15) {
        acc.0.mac(h, x.re);
        acc.1.mac(h, x.im);
    }
    #[inline]
    fn mac_exact(acc: &mut Self::Acc, h: Q15, x: CQ15) {
        acc.0.0 = acc.0.0.wrapping_add(i64::from(h.0) * i64::from(x.re.0));
        acc.1.0 = acc.1.0.wrapping_add(i64::from(h.0) * i64::from(x.im.0));
    }
    #[inline]
    fn combine(a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (
            Acc64(a.0.0.wrapping_add(b.0.0)),
            Acc64(a.1.0.wrapping_add(b.1.0)),
        )
    }
    #[inline]
    fn finish(acc: Self::Acc) -> CQ15 {
        CQ15 {
            re: acc.0.finish(),
            im: acc.1.finish(),
        }
    }
    /// With a 64-bit integer word the exact lanes of [`exact`] and the groups of seven of
    /// [`groups7`] (K-fir_decimate-5); with a
    /// 32-bit word (`cfg(sdrk_word32)`, a hardware class, R029) the engine of the trait: the
    /// fourteen `i64` sums of a group of seven take 28 registers there.
    #[cfg(not(sdrk_word32))]
    #[inline]
    fn decimate_outputs(
        taps: &[Q15],
        hist: &[CQ15],
        input: &[CQ15],
        seen: usize,
        s: usize,
        out: &mut [CQ15],
    ) -> Result<()> {
        if let Some(done) = exact::decimate(taps, hist, input, seen, s, out) {
            return done;
        }
        groups7::decimate(taps, hist, input, seen, s, out)
    }
}

impl FbMac for f32 {
    const WIDE: bool = true;
    // Eight outputs per step: eight independent sums, so that `cortex-a72` (two pipes) is bound by
    // the throughput instead of the chains of the additions.
    const STEP: usize = 8;
    type Tap = f32;
    type Acc = f32;
    #[inline]
    fn zero() -> f32 {
        0.0
    }
    #[inline]
    fn mac(acc: &mut f32, h: f32, x: f32) {
        *acc += h * x;
    }
    #[inline]
    fn combine(a: f32, b: f32) -> f32 {
        a + b
    }
    #[inline]
    fn finish(acc: f32) -> f32 {
        acc
    }
}

impl FbMac for Q15 {
    const WIDE: bool = true;
    const BRANCH_DOTS: bool = true;
    type Tap = Q15;
    type Acc = Acc64;
    #[inline]
    fn zero() -> Acc64 {
        Acc64::default()
    }
    #[inline]
    fn mac(acc: &mut Acc64, h: Q15, x: Q15) {
        acc.mac(h, x);
    }
    #[inline]
    fn mac_exact(acc: &mut Acc64, h: Q15, x: Q15) {
        acc.0 = acc.0.wrapping_add(i64::from(h.0) * i64::from(x.0));
    }
    #[inline]
    fn combine(a: Acc64, b: Acc64) -> Acc64 {
        Acc64(a.0.wrapping_add(b.0))
    }
    #[inline]
    fn finish(acc: Acc64) -> Q15 {
        acc.finish()
    }
}

/// Outputs that [`group`] computes together: 16 for the real types ([`FbMac::WIDE`]) with
/// windows one sample apart, 8 otherwise.
///
/// The outputs of a group share their branch of taps, and their windows lie `s` samples apart
/// (`s = 1` for `fir` and `fir_interpolate`, whose windows of one tap are then consecutive
/// samples). Each output keeps its own accumulator and adds its products in ascending tap order,
/// exactly as it would alone, so the outputs do not depend on the grouping (nor on the split into
/// calls). The group gives the core independent add chains (one output alone is bound by the
/// latency of its chain), and for `s = 1` the products of a tap are an element-wise product of
/// the tap with consecutive samples, which the compiler turns into vector operations.
const WIDE_GROUP: usize = 16;
/// See [`WIDE_GROUP`].
const NARROW_GROUP: usize = 8;
/// Steps of [`FbMac::STEP`] outputs in a group of [`tap_blocks`] (the types with a step, windows
/// one sample apart; K-fir-9): seven, a constant trip count below 16 that is not a multiple of a
/// vector width, so that LLVM's loop vectorizer leaves the loop over the steps (it would take
/// the outputs of a step as interleaved groups, `zip` / `uzp` shuffles at `neon`) and the SLP
/// vectorizer turns each step into vector products of the taps with consecutive samples. At
/// `avx512` the loop vectorizer still folded the seven steps into one masked step of gathers and
/// scatters; each step of the contiguous taps ends with [`block::end_block`], which keeps it off
/// the loop (#404).
const TAP_STEPS: usize = 7;
/// Taps per block of [`tap_blocks`] (K-fir-9): the accumulators of a step are loaded and stored
/// once per eight taps.
const TAP_BLOCK: usize = 8;
/// The groups of the outputs after the last group of [`TAP_STEPS`] steps (K-fir-9).
const TAP_REST_GROUP: usize = 8;

/// One output of a polyphase branch: `y = sum_{i >= 0, phase + i l < N} taps[phase + i l] x(i)`,
/// where `x(i)` is the `i`-th sample before the newest one: `input[seen - 1 - i]` while
/// `i < seen`, then the history from its newest sample backwards. `fir` and `fir_decimate` are
/// the case `l = 1`, `phase = 0`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Out {
    /// Index of the first tap of the branch (`< l`).
    pub(super) phase: usize,
    /// Number of samples of `input` up to the newest one of the output.
    pub(super) seen: usize,
}

/// Number of taps of the branch of `phase`: `ceil((N - phase) / l)`.
#[inline]
pub(super) fn branch_len(n_taps: usize, l: usize, phase: usize) -> usize {
    n_taps.saturating_sub(phase).div_ceil(l)
}

/// The sum of `out` over its whole branch, in ascending order: the samples of `input` first,
/// then those of the history.
#[inline]
pub(super) fn single<T: FbMac>(
    taps: &[T::Tap],
    l: usize,
    hist: &[T],
    input: &[T],
    out: Out,
) -> Result<T> {
    let internal = || Error::Internal("filter window");
    let mut acc = T::zero();
    let len = branch_len(taps.len(), l, out.phase);
    let in_end = len.min(out.seen);
    // A branch beyond the taps (`L > N`) is empty.
    let ts = taps.get(out.phase..).unwrap_or_default();
    if in_end > 0 {
        let xs = input
            .get(out.seen - in_end..out.seen)
            .ok_or_else(internal)?;
        for (h, x) in ts.iter().step_by(l).zip(xs.iter().rev()) {
            T::mac(&mut acc, *h, *x);
        }
    }
    if out.seen < len {
        let h_len = hist.len();
        let xs = hist
            .get(h_len.checked_sub(len - out.seen).ok_or_else(internal)?..)
            .ok_or_else(internal)?;
        let ts = taps.get(out.phase + out.seen * l..).ok_or_else(internal)?;
        for (h, x) in ts.iter().step_by(l).zip(xs.iter().rev()) {
            T::mac(&mut acc, *h, *x);
        }
    }
    Ok(T::finish(acc))
}

/// `G` accumulators plus the products of the tap `h` with the consecutive samples `xs`.
#[allow(
    clippy::inline_always,
    reason = "the group size and the strides must be constants in the hot loops"
)]
#[inline(always)]
fn add_consecutive<T: FbMac, const G: usize>(
    acc: &mut [T::Acc; G],
    h: T::Tap,
    xs: &[T],
) -> Result<()> {
    let xs: &[T; G] = xs.try_into().map_err(|_| Error::Internal("filter group"))?;
    for (a, x) in acc.iter_mut().zip(xs) {
        T::mac_exact(a, h, *x);
    }
    Ok(())
}

// The three forms of a group are separate functions, so that each hot loop is compiled on its
// own (inlined into one function they changed each other's register allocation).

// Each form is the out-of-line function of the build for [`Native`], and the same loop through
// [`Target::hot`] for another target.

/// The `G` outputs of contiguous taps (`fir`): output `t` has the window `w[t..t + taps.len()]`.
#[allow(
    clippy::inline_always,
    reason = "the choice of the out-of-line function must vanish"
)]
#[inline(always)]
fn group_unit<B: Target, T: FbMac, const G: usize>(
    target: B,
    taps: &[T::Tap],
    w: &[T],
) -> Result<[T; G]> {
    if B::NATIVE {
        group_unit_native::<T, G>(taps, w)
    } else {
        target.hot(
            #[inline(always)]
            move || group_unit_loop::<T, G>(taps, w),
        )
    }
}

/// [`group_unit`] in the build.
#[inline(never)]
fn group_unit_native<T: FbMac, const G: usize>(taps: &[T::Tap], w: &[T]) -> Result<[T; G]> {
    group_unit_loop::<T, G>(taps, w)
}

/// The loop of [`group_unit`].
#[allow(
    clippy::inline_always,
    reason = "the loop is compiled in the function of its target"
)]
#[inline(always)]
fn group_unit_loop<T: FbMac, const G: usize>(taps: &[T::Tap], w: &[T]) -> Result<[T; G]> {
    if T::STEP == 8 && G.is_multiple_of(8) {
        return tap_blocks::<T, G, TAP_BLOCK, 8, true>(taps.len(), w, |c| {
            block::unit_taps::<_, TAP_BLOCK>(taps, c)
        });
    }
    if T::STEP == 4 && G.is_multiple_of(4) {
        return tap_blocks::<T, G, TAP_BLOCK, 4, true>(taps.len(), w, |c| {
            block::unit_taps::<_, TAP_BLOCK>(taps, c)
        });
    }
    let mut acc = [T::zero(); G];
    // Tap `i` multiplies the consecutive samples `len - 1 - i .. len - 1 - i + G`.
    let w = w
        .get(..taps.len() + G - 1)
        .ok_or(Error::Internal("filter group"))?;
    for (h, xs) in taps.iter().zip(w.windows(G).rev()) {
        add_consecutive::<T, G>(&mut acc, *h, xs)?;
    }
    Ok(acc.map(T::finish))
}

/// The `G` outputs with the windows `w[t..t + len]` (output `t`), the taps of block `c` from
/// `taps(c)` (`R` taps; past the last whole block the taps that remain), in blocks of `R` taps
/// and steps of `P` consecutive outputs (K-fir-9): for each block of taps and each step, the `P`
/// outputs add the products of the `R` taps in ascending order to their accumulators. Each
/// output keeps its own accumulator and adds its products in ascending tap order, so it has the
/// bits of [`single`].
///
/// The `R` taps of a block and the `P` outputs of a step take `P + R - 1` consecutive samples
/// (tap `c R + j` takes the sample `len - 1 - c R - j + t` of output `t`): without
/// vectorisation each sample is loaded once and multiplied by up to `R` taps from registers,
/// with no moves of a ring (a ring of samples took a register move per sample and tap on
/// `cortex-a72`); with vectorisation the `P` products of a tap are a product of the tap with `P`
/// consecutive samples, one vector each, and the steps are independent of each other, so the
/// sums of different steps overlap instead of forming one chain per vector of accumulators.
///
/// With `FENCE` each step ends with [`block::end_block`] (the contiguous taps of `fir`, #404);
/// the strided taps of `fir_interpolate` take the steps without it, as with the fence they lost
/// up to 62 % at `avx2` and 35 % at `avx512` (K-fir-9). `FENCE` is chosen per caller, the same on
/// every target.
#[allow(
    clippy::inline_always,
    reason = "the group size and the block sizes must be constants in the hot loops"
)]
#[inline(always)]
fn tap_blocks<T: FbMac, const G: usize, const R: usize, const P: usize, const FENCE: bool>(
    len: usize,
    w: &[T],
    taps: impl Fn(usize) -> [T::Tap; R],
) -> Result<[T; G]> {
    let internal = || Error::Internal("filter group");
    let w = w.get(..len + G - 1).ok_or_else(internal)?;
    let mut acc = [T::zero(); G];
    let blocks = len / R;
    for c in 0..blocks {
        let hs = taps(c);
        // The samples of the block from the oldest one of the last tap of output 0.
        let win = w.get(len - (c + 1) * R..).ok_or_else(internal)?;
        for (s, a) in acc.as_chunks_mut::<P>().0.iter_mut().enumerate() {
            let xs = win.get(s * P..s * P + P + R - 1).ok_or_else(internal)?;
            for (j, h) in hs.iter().enumerate() {
                // A slice of `P + R - 1` samples: the compiler removes the check.
                let x = xs
                    .get(R - 1 - j..)
                    .and_then(<[T]>::first_chunk::<P>)
                    .ok_or_else(internal)?;
                for (a, x) in a.iter_mut().zip(x) {
                    T::mac_exact(a, *h, *x);
                }
            }
            if FENCE {
                block::end_block();
            }
        }
    }
    let done = blocks * R;
    for (j, h) in taps(blocks).iter().take(len - done).enumerate() {
        let xs = (len - 1 - done)
            .checked_sub(j)
            .and_then(|at| w.get(at..))
            .and_then(<[T]>::first_chunk::<G>)
            .ok_or_else(internal)?;
        for (a, x) in acc.iter_mut().zip(xs) {
            T::mac_exact(a, *h, *x);
        }
    }
    Ok(acc.map(T::finish))
}

/// The `G` outputs of a branch with the taps `branch[i l]` (`len` of them, `l > 1`), output `t`
/// with the window `w[t..t + len]` (`fir_interpolate`).
#[allow(
    clippy::inline_always,
    reason = "the choice of the out-of-line function must vanish"
)]
#[inline(always)]
fn group_rows<B: Target, T: FbMac, const G: usize>(
    target: B,
    branch: &[T::Tap],
    l: usize,
    len: usize,
    w: &[T],
) -> Result<[T; G]> {
    if B::NATIVE {
        group_rows_native::<T, G>(branch, l, len, w)
    } else {
        target.hot(
            #[inline(always)]
            move || group_rows_loop::<T, G>(branch, l, len, w),
        )
    }
}

/// [`group_rows`] in the build.
#[inline(never)]
fn group_rows_native<T: FbMac, const G: usize>(
    branch: &[T::Tap],
    l: usize,
    len: usize,
    w: &[T],
) -> Result<[T; G]> {
    group_rows_loop::<T, G>(branch, l, len, w)
}

/// The loop of [`group_rows`].
#[allow(
    clippy::inline_always,
    reason = "the loop is compiled in the function of its target"
)]
#[inline(always)]
fn group_rows_loop<T: FbMac, const G: usize>(
    branch: &[T::Tap],
    l: usize,
    len: usize,
    w: &[T],
) -> Result<[T; G]> {
    let internal = || Error::Internal("filter group");
    if T::BRANCH_DOTS {
        return branch_dots::<T, G>(branch, l, len, w, 1);
    }
    if T::STEP == 8 && G.is_multiple_of(8) {
        return tap_blocks::<T, G, TAP_BLOCK, 8, false>(len, w, |c| {
            block::strided_taps::<_, TAP_BLOCK>(branch, l, c)
        });
    }
    if T::STEP == 4 && G.is_multiple_of(4) {
        return tap_blocks::<T, G, TAP_BLOCK, 4, false>(len, w, |c| {
            block::strided_taps::<_, TAP_BLOCK>(branch, l, c)
        });
    }
    let mut acc = [T::zero(); G];
    // Tap `i` is the first of row `i` of `l` taps; the last tap may be a partial row.
    let rows = branch.chunks_exact(l);
    let last = rows.remainder().first();
    let w = w.get(..len + G - 1).ok_or_else(internal)?;
    let mut wins = w.windows(G).rev();
    for (row, xs) in rows.zip(wins.by_ref()) {
        add_consecutive::<T, G>(&mut acc, *row.first().ok_or_else(internal)?, xs)?;
    }
    if let (Some(h), Some(xs)) = (last, wins.next()) {
        add_consecutive::<T, G>(&mut acc, *h, xs)?;
    }
    Ok(acc.map(T::finish))
}

/// The `G` outputs of a branch with the taps `branch[i l]` (`len` of them), output `t` with the
/// window `w[t s..t s + len]` (`fir_decimate`, `resample`).
#[allow(
    clippy::inline_always,
    reason = "the choice of the out-of-line function must vanish"
)]
#[inline(always)]
fn group_strided<B: Target, T: FbMac, const G: usize>(
    target: B,
    branch: &[T::Tap],
    l: usize,
    len: usize,
    w: &[T],
    s: usize,
) -> Result<[T; G]> {
    if B::NATIVE {
        group_strided_native::<T, G>(branch, l, len, w, s)
    } else {
        target.hot(
            #[inline(always)]
            move || group_strided_loop::<T, G>(branch, l, len, w, s),
        )
    }
}

/// [`group_strided`] in the build.
#[inline(never)]
fn group_strided_native<T: FbMac, const G: usize>(
    branch: &[T::Tap],
    l: usize,
    len: usize,
    w: &[T],
    s: usize,
) -> Result<[T; G]> {
    group_strided_loop::<T, G>(branch, l, len, w, s)
}

/// The loop of [`group_strided`].
#[allow(
    clippy::inline_always,
    reason = "the loop is compiled in the function of its target"
)]
#[inline(always)]
fn group_strided_loop<T: FbMac, const G: usize>(
    branch: &[T::Tap],
    l: usize,
    len: usize,
    w: &[T],
    s: usize,
) -> Result<[T; G]> {
    let internal = || Error::Internal("filter group");
    if T::BRANCH_DOTS {
        return branch_dots::<T, G>(branch, l, len, w, s);
    }
    let mut acc = [T::zero(); G];
    let rows = branch.chunks_exact(l);
    let last = rows.remainder().first();
    let mut win: [&[T]; G] = [&[]; G];
    for (t, v) in win.iter_mut().enumerate() {
        *v = w.get(t * s..t * s + len).ok_or_else(internal)?;
    }
    let mut back = len;
    // Blocks of `STRIDED_BLOCK` taps (K-resample-4, K-resample-5): the windows'
    // samples of a block are one load each from the address of the block (immediate offsets),
    // instead of an address per window and tap; every output still adds its products in
    // ascending tap order.
    let blocks = len / STRIDED_BLOCK;
    for c in 0..blocks {
        let hs = block::strided_taps::<_, STRIDED_BLOCK>(branch, l, c);
        back -= STRIDED_BLOCK;
        for (a, v) in acc.iter_mut().zip(&win) {
            let xs: &[T; STRIDED_BLOCK] = v
                .get(back..back + STRIDED_BLOCK)
                .and_then(|x| x.try_into().ok())
                .ok_or_else(internal)?;
            for (h, x) in hs.iter().zip(xs.iter().rev()) {
                T::mac_exact(a, *h, *x);
            }
        }
    }
    let mut rows = rows.skip(blocks * STRIDED_BLOCK);
    for row in rows.by_ref().take(len - blocks * STRIDED_BLOCK) {
        back -= 1;
        add_strided::<T, G>(&mut acc, *row.first().ok_or_else(internal)?, &win, back)?;
    }
    if let (Some(h), Some(b)) = (last, back.checked_sub(1)) {
        add_strided::<T, G>(&mut acc, *h, &win, b)?;
    }
    Ok(acc.map(T::finish))
}

/// Taps per block of [`sum_blocks`] for `fir_decimate`.
const SUM_BLOCK: usize = 4;

/// Taps per block of [`group_strided_loop`].
const STRIDED_BLOCK: usize = 4;

/// Taps per chunk of [`branch_dots`].
const DOT_CHUNK: usize = 32;

/// The `G` outputs of a branch (tap `i` at `branch[i l]`, `len` taps) with the windows
/// `w[t s..t s + len]` of a type whose sums are exact ([`FbMac::BRANCH_DOTS`]; their order is
/// free): the taps of a chunk of [`DOT_CHUNK`] gathered once in reverse order, then each output
/// takes the dot product of the chunk with its consecutive samples.
#[allow(
    clippy::inline_always,
    reason = "the group size and the strides must be constants in the hot loops"
)]
#[inline(always)]
fn branch_dots<T: FbMac, const G: usize>(
    branch: &[T::Tap],
    l: usize,
    len: usize,
    w: &[T],
    s: usize,
) -> Result<[T; G]> {
    let internal = || Error::Internal("filter group");
    let mut acc = [T::zero(); G];
    let mut win: [&[T]; G] = [&[]; G];
    for (t, v) in win.iter_mut().enumerate() {
        *v = w.get(t * s..t * s + len).ok_or_else(internal)?;
    }
    let chunks = len / DOT_CHUNK;
    for c in 0..chunks {
        let mut hs = block::strided_taps::<_, DOT_CHUNK>(branch, l, c);
        hs.reverse();
        let lo = len - (c + 1) * DOT_CHUNK;
        for (a, v) in acc.iter_mut().zip(&win) {
            let xs: &[T; DOT_CHUNK] = v
                .get(lo..lo + DOT_CHUNK)
                .and_then(|x| x.try_into().ok())
                .ok_or_else(internal)?;
            for (h, x) in hs.iter().zip(xs) {
                T::mac_exact(a, *h, *x);
            }
        }
    }
    for i in chunks * DOT_CHUNK..len {
        let h = *branch.get(i * l).ok_or_else(internal)?;
        for (a, v) in acc.iter_mut().zip(&win) {
            T::mac_exact(a, h, *v.get(len - 1 - i).ok_or_else(internal)?);
        }
    }
    Ok(acc.map(T::finish))
}

/// `G` accumulators plus the products of the tap `h` with the samples `back` of the windows
/// `win` (inlined: as a closure the compiler kept it out of line, one call per tap).
#[allow(
    clippy::inline_always,
    reason = "the group size and the strides must be constants in the hot loops"
)]
#[inline(always)]
fn add_strided<T: FbMac, const G: usize>(
    acc: &mut [T::Acc; G],
    h: T::Tap,
    win: &[&[T]; G],
    back: usize,
) -> Result<()> {
    for (a, v) in acc.iter_mut().zip(win) {
        T::mac_exact(a, h, *v.get(back).ok_or(Error::Internal("filter group"))?);
    }
    Ok(())
}

/// The `G` outputs of one branch (its tap `i` is `branch[i l]`, `len` taps) whose windows
/// begin at the samples `t s` of `w` (`t < G`) and lie inside it.
#[allow(
    clippy::inline_always,
    reason = "the group size and the strides must be constants in the hot loops"
)]
#[inline(always)]
fn group<B: Target, T: FbMac, const G: usize, const S: usize>(
    target: B,
    branch: &[T::Tap],
    l: usize,
    len: usize,
    w: &[T],
    s: usize,
) -> Result<[T; G]> {
    if S > 1 {
        let branch = branch.get(..len).unwrap_or_default();
        return match (l, s) {
            (1, 1) => group_unit_sums::<B, T, G, S>(target, branch, w),
            (1, _) => group_strided_sums::<B, T, G, S>(target, branch, w, s),
            _ => Err(Error::Internal("filter sums")),
        };
    }
    match (l, s) {
        (1, 1) => group_unit::<B, T, G>(target, branch.get(..len).unwrap_or_default(), w),
        (_, 1) => group_rows::<B, T, G>(target, branch, l, len, w),
        _ => group_strided::<B, T, G>(target, branch, l, len, w, s),
    }
}

/// The sum of the partial sums `a` in a fixed tree of adjacent pairs:
/// `((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))` for eight.
#[allow(
    clippy::inline_always,
    reason = "the number of sums must be a constant in the hot loops"
)]
#[inline(always)]
fn tree<A: Copy>(a: &[A], add: impl Fn(A, A) -> A) -> Result<A> {
    Ok(match *a {
        [a0] => a0,
        [a0, a1] => add(a0, a1),
        [a0, a1, a2, a3] => add(add(a0, a1), add(a2, a3)),
        [a0, a1, a2, a3, a4, a5, a6, a7] => {
            add(add(add(a0, a1), add(a2, a3)), add(add(a4, a5), add(a6, a7)))
        }
        _ => return Err(Error::Internal("filter sums")),
    })
}

/// One output of `fir_decimate` (`l = 1`) after `seen` samples of `input`, with `S`
/// partial sums: tap `k` adds to sum `(len - 1 - k) mod S` (the position of its sample in the
/// window; taps ascending, no FMA), then [`tree`].
#[inline]
fn single_sums<T: FbMac, const S: usize>(
    taps: &[T::Tap],
    hist: &[T],
    input: &[T],
    seen: usize,
) -> Result<T> {
    let internal = || Error::Internal("filter window");
    let len = taps.len();
    let in_end = len.min(seen);
    let xs = input.get(seen - in_end..seen).ok_or_else(internal)?;
    let old = len - in_end;
    let hs = hist
        .get(hist.len().checked_sub(old).ok_or_else(internal)?..)
        .ok_or_else(internal)?;
    let mut acc = [T::zero(); S];
    for (k, (h, x)) in taps
        .iter()
        .zip(xs.iter().rev().chain(hs.iter().rev()))
        .enumerate()
    {
        T::mac(acc.get_mut((len - 1 - k) % S).ok_or_else(internal)?, *h, *x);
    }
    Ok(T::finish(tree(&acc, T::combine)?))
}

/// [`group_unit`] with `S` partial sums per output.
#[allow(
    clippy::inline_always,
    reason = "the choice of the out-of-line function must vanish"
)]
#[inline(always)]
fn group_unit_sums<B: Target, T: FbMac, const G: usize, const S: usize>(
    target: B,
    taps: &[T::Tap],
    w: &[T],
) -> Result<[T; G]> {
    if B::NATIVE {
        group_unit_sums_native::<T, G, S>(taps, w)
    } else {
        target.hot(
            #[inline(always)]
            move || group_unit_sums_loop::<T, G, S>(taps, w),
        )
    }
}

/// [`group_unit_sums`] in the build.
#[inline(never)]
fn group_unit_sums_native<T: FbMac, const G: usize, const S: usize>(
    taps: &[T::Tap],
    w: &[T],
) -> Result<[T; G]> {
    group_unit_sums_loop::<T, G, S>(taps, w)
}

/// The loop of [`group_unit_sums`]: [`sum_blocks`] in blocks of [`TAP_BLOCK`] taps.
#[allow(
    clippy::inline_always,
    reason = "the loop is compiled in the function of its target"
)]
#[inline(always)]
fn group_unit_sums_loop<T: FbMac, const G: usize, const S: usize>(
    taps: &[T::Tap],
    w: &[T],
) -> Result<[T; G]> {
    sum_blocks::<T, G, TAP_BLOCK, S>(taps, w, 1)
}

/// The `G` outputs with the windows `w[t s..t s + len]` (output `t`) of the contiguous taps
/// `taps` with `S` partial sums per output: the sample at position `p` of a window (tap
/// `len - 1 - p`) adds to sum `p mod S`, each sum in ascending tap order, and the sums are added
/// at the end by [`tree`]. The positions from the last multiple of `R` up (the first taps, fewer
/// than `R`) go first, into an array of their own; the rest in blocks of `R` consecutive
/// positions from the top, the `R` taps of a block reversed once for all outputs, so that the
/// samples of a block and the sums lie in the same order (one product of vectors per `S`
/// samples).
#[allow(
    clippy::inline_always,
    reason = "the group size and the block sizes must be constants in the hot loops"
)]
#[inline(always)]
fn sum_blocks<T: FbMac, const G: usize, const R: usize, const S: usize>(
    taps: &[T::Tap],
    w: &[T],
    s: usize,
) -> Result<[T; G]> {
    let internal = || Error::Internal("filter group");
    let len = taps.len();
    let mut win: [&[T]; G] = [&[]; G];
    for (t, v) in win.iter_mut().enumerate() {
        *v = w.get(t * s..t * s + len).ok_or_else(internal)?;
    }
    let blocks = len / R;
    let top = blocks * R;
    // The positions `top..len` by index (they stay in memory, and the loop below starts from
    // vector loads of them; built in its accumulators they kept it to pairs at `neon`).
    let mut head = [[T::zero(); S]; G];
    for (a, v) in head.iter_mut().zip(&win) {
        for p in (top..len).rev() {
            let h = *taps.get(len - 1 - p).ok_or_else(internal)?;
            let x = *v.get(p).ok_or_else(internal)?;
            T::mac_exact(a.get_mut(p % S).ok_or_else(internal)?, h, x);
        }
    }
    let mut acc = head;
    for c in (0..blocks).rev() {
        let lo = c * R;
        let mut hs: [T::Tap; R] = *taps
            .get(len - lo - R..)
            .and_then(<[T::Tap]>::first_chunk::<R>)
            .ok_or_else(internal)?;
        hs.reverse();
        for (a, v) in acc.iter_mut().zip(&win) {
            let xs = v
                .get(lo..)
                .and_then(<[T]>::first_chunk::<R>)
                .ok_or_else(internal)?;
            // The chunks of `S` positions from the last one: each sum adds its taps in
            // ascending order.
            for (hq, xq) in hs
                .as_chunks::<S>()
                .0
                .iter()
                .zip(xs.as_chunks::<S>().0)
                .rev()
            {
                for ((a, h), x) in a.iter_mut().zip(hq).zip(xq) {
                    T::mac_exact(a, *h, *x);
                }
            }
        }
    }
    let mut out = [T::zero(); G];
    for (o, a) in out.iter_mut().zip(&acc) {
        *o = tree(a, T::combine)?;
    }
    Ok(out.map(T::finish))
}

/// [`group_strided`] of contiguous taps (`l = 1`, `fir_decimate`) with `S` partial sums per
/// output.
#[allow(
    clippy::inline_always,
    reason = "the choice of the out-of-line function must vanish"
)]
#[inline(always)]
fn group_strided_sums<B: Target, T: FbMac, const G: usize, const S: usize>(
    target: B,
    taps: &[T::Tap],
    w: &[T],
    s: usize,
) -> Result<[T; G]> {
    if B::NATIVE {
        group_strided_sums_native::<T, G, S>(taps, w, s)
    } else {
        target.hot(
            #[inline(always)]
            move || group_strided_sums_loop::<T, G, S>(taps, w, s),
        )
    }
}

/// [`group_strided_sums`] in the build.
#[inline(never)]
fn group_strided_sums_native<T: FbMac, const G: usize, const S: usize>(
    taps: &[T::Tap],
    w: &[T],
    s: usize,
) -> Result<[T; G]> {
    group_strided_sums_loop::<T, G, S>(taps, w, s)
}

/// The loop of [`group_strided_sums`]: [`sum_blocks`] in blocks of [`SUM_BLOCK`] taps.
#[allow(
    clippy::inline_always,
    reason = "the loop is compiled in the function of its target"
)]
#[inline(always)]
fn group_strided_sums_loop<T: FbMac, const G: usize, const S: usize>(
    taps: &[T::Tap],
    w: &[T],
    s: usize,
) -> Result<[T; G]> {
    sum_blocks::<T, G, SUM_BLOCK, S>(taps, w, s)
}

/// The `count` outputs of one phase whose windows lie `s` samples apart, the first one after
/// `seen` samples of `input`, written to `dst` in order. The outputs whose windows reach into the
/// history are computed one by one, the rest `G` at a time.
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::inline_always,
    reason = "the group size and the strides must be constants in the hot loops"
)]
#[cfg(not(sdrk_word32))]
#[inline(always)]
fn progression_of<'a, T: FbMac + 'a, const G: usize>(
    taps: &[T::Tap],
    l: usize,
    hist: &[T],
    input: &[T],
    phase: usize,
    seen: usize,
    s: usize,
    count: usize,
    dst: impl Iterator<Item = &'a mut T>,
) -> Result<()> {
    progression_at::<Native, T, G, false, 1>(
        Native, taps, l, hist, input, phase, seen, s, count, dst,
    )
}

/// [`progression_of`] with the groups compiled for the target `B`.
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::inline_always,
    reason = "the group size and the strides must be constants in the hot loops"
)]
#[inline(always)]
fn progression_at<
    'a,
    B: Target,
    T: FbMac + 'a,
    const G: usize,
    const HEAD: bool,
    const S: usize,
>(
    target: B,
    taps: &[T::Tap],
    l: usize,
    hist: &[T],
    input: &[T],
    phase: usize,
    seen: usize,
    s: usize,
    count: usize,
    mut dst: impl Iterator<Item = &'a mut T>,
) -> Result<()> {
    let internal = || Error::Internal("filter progression");
    let len = branch_len(taps.len(), l, phase);
    let branch = taps.get(phase..).unwrap_or(&[]);
    // A group sums `Q15` products in an `i64` without saturation: exact while the sum of their
    // magnitudes (at most 2^30 each) stays below 2^63, so for fewer than 2^32 taps.
    let grouped = u32::try_from(len).is_ok();
    let mut t = 0;
    // Only for windows one sample apart (`fir`, `fir_interpolate`; `HEAD` is set by the callers
    // of those): with `s > 1` the copy moved a `resample_real` record on `sapphirerapids` past
    // its limit (CI run 46155369153), and the instantiations without it keep their code (the
    // Cortex-M4 count of `fir_decimate`, CI run 46157162937).
    if HEAD && grouped && s == 1 && seen < len {
        t = head_groups::<B, T, G, S>(
            target, branch, l, len, hist, input, seen, s, count, &mut dst,
        )?;
    }
    while t < count {
        let at = seen + t * s;
        if grouped && at >= len && t + G <= count {
            let w = input.get(at - len..at + (G - 1) * s).ok_or_else(internal)?;
            let ys = group::<B, T, G, S>(target, branch, l, len, w, s)?;
            for y in ys {
                *dst.next().ok_or_else(internal)? = y;
            }
            t += G;
        } else if T::STEP > 0
            && G > TAP_REST_GROUP
            && grouped
            && at >= len
            && t + TAP_REST_GROUP <= count
        {
            // The outputs after the last whole group of `tap_blocks`, in groups of
            // [`TAP_REST_GROUP`] (K-fir-9).
            let w = input
                .get(at - len..at + (TAP_REST_GROUP - 1) * s)
                .ok_or_else(internal)?;
            let ys = group::<B, T, TAP_REST_GROUP, S>(target, branch, l, len, w, s)?;
            for y in ys {
                *dst.next().ok_or_else(internal)? = y;
            }
            t += TAP_REST_GROUP;
        } else {
            let y = if S == 1 {
                single(taps, l, hist, input, Out { phase, seen: at })?
            } else {
                single_sums::<T, S>(taps, hist, input, at)?
            };
            *dst.next().ok_or_else(internal)? = y;
            t += 1;
        }
    }
    Ok(())
}

/// Samples of the stack copy of [`head_groups`]: below 2 KiB for `C32` (a zeroed array of
/// 2 KiB or more is a `memset` that glibc runs as `rep stosb` from AVX2 on, which `llvm-mca`
/// takes as about 100 cycles per byte on the AMD models, K-fir-6).
const HEAD_COPY: usize = 240;

/// The first outputs of a progression whose windows reach into the history, in groups of `G`
/// (K-fir-8): the end of the history and the start of the input are copied once into a stack
/// buffer, in which the windows of these groups are contiguous, and [`group`] computes them as
/// it computes the groups inside the input, so with the same sums in the same order as
/// [`single`] (each output its own accumulator, ascending taps). One output alone is a chain of
/// dependent additions (on `cortex-a72` five cycles per tap of `f32`), so the groups take a
/// fraction of the time. Returns the number of outputs written (whole groups; 0 when the copy
/// does not fit [`HEAD_COPY`]).
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::inline_always,
    reason = "the group size and the strides must be constants in the hot loops"
)]
#[inline(always)]
fn head_groups<'a, B: Target, T: FbMac + 'a, const G: usize, const S: usize>(
    target: B,
    branch: &[T::Tap],
    l: usize,
    len: usize,
    hist: &[T],
    input: &[T],
    seen: usize,
    s: usize,
    count: usize,
    dst: &mut impl Iterator<Item = &'a mut T>,
) -> Result<usize> {
    let internal = || Error::Internal("filter progression");
    let groups = (len - seen).div_ceil(s).div_ceil(G).min(count / G);
    if groups == 0 {
        return Ok(0);
    }
    // Output `t` has the window of the `len` samples before `seen + t s`: in the copy
    // `hist[.. len - seen from its end] ++ input[..end]` it begins at `t s`.
    let old = len - seen;
    let end = seen + (groups * G - 1) * s;
    let (Some(first), Some(from), Some(new)) =
        (input.first(), hist.len().checked_sub(old), input.get(..end))
    else {
        return Ok(0);
    };
    if old + end > HEAD_COPY {
        return Ok(0);
    }
    let mut copy = [*first; HEAD_COPY];
    let (ch, ci) = copy
        .get_mut(..old + end)
        .ok_or_else(internal)?
        .split_at_mut(old);
    ch.copy_from_slice(hist.get(from..).ok_or_else(internal)?);
    ci.copy_from_slice(new);
    for g in 0..groups {
        let at = g * G * s;
        let w = copy.get(at..at + len + (G - 1) * s).ok_or_else(internal)?;
        for y in group::<B, T, G, S>(target, branch, l, len, w, s)? {
            *dst.next().ok_or_else(internal)? = y;
        }
    }
    Ok(groups * G)
}

/// The progression of `fir_decimate` (`l = 1`, phase 0): the groups of [`progression_with`]
/// without the head groups of K-fir-8, the code of the decimators before it (with the head groups
/// in the same function the Cortex-M4 count of `fir_decimate` rose by 2.8 % to 4.2 %, CI runs
/// 46157162937 and 46161987773).
#[allow(
    clippy::inline_always,
    reason = "the same code as `progression_at` itself"
)]
#[inline(always)]
fn decimation_progression<'a, T: FbMac + 'a>(
    taps: &[T::Tap],
    hist: &[T],
    input: &[T],
    seen: usize,
    s: usize,
    count: usize,
    dst: impl Iterator<Item = &'a mut T>,
) -> Result<()> {
    if T::WIDE && s == 1 {
        progression_at::<Native, T, WIDE_GROUP, false, 1>(
            Native, taps, 1, hist, input, 0, seen, s, count, dst,
        )
    } else if T::SUMS == 4 {
        progression_at::<Native, T, NARROW_GROUP, false, 4>(
            Native, taps, 1, hist, input, 0, seen, s, count, dst,
        )
    } else {
        progression_at::<Native, T, NARROW_GROUP, false, 1>(
            Native, taps, 1, hist, input, 0, seen, s, count, dst,
        )
    }
}

/// [`progression_of`] with the group size of `T`.
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::inline_always,
    reason = "the same code as `progression_with` itself"
)]
#[cfg(not(sdrk_word32))]
#[inline(always)]
fn progression<'a, T: FbMac + 'a>(
    taps: &[T::Tap],
    l: usize,
    hist: &[T],
    input: &[T],
    phase: usize,
    seen: usize,
    s: usize,
    count: usize,
    dst: impl Iterator<Item = &'a mut T>,
) -> Result<()> {
    progression_with(Native, taps, l, hist, input, phase, seen, s, count, dst)
}

/// [`progression`] with the groups compiled for the target `B`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn progression_with<'a, B: Target, T: FbMac + 'a>(
    target: B,
    taps: &[T::Tap],
    l: usize,
    hist: &[T],
    input: &[T],
    phase: usize,
    seen: usize,
    s: usize,
    count: usize,
    dst: impl Iterator<Item = &'a mut T>,
) -> Result<()> {
    // Windows `s > 1` samples apart take one slice per output: 16 of them spilled.
    if T::STEP == 8 && s == 1 {
        progression_at::<B, T, { TAP_STEPS * 8 }, true, 1>(
            target, taps, l, hist, input, phase, seen, s, count, dst,
        )
    } else if T::STEP == 4 && s == 1 {
        progression_at::<B, T, { TAP_STEPS * 4 }, true, 1>(
            target, taps, l, hist, input, phase, seen, s, count, dst,
        )
    } else if T::WIDE && s == 1 {
        progression_at::<B, T, WIDE_GROUP, true, 1>(
            target, taps, l, hist, input, phase, seen, s, count, dst,
        )
    } else if s == 1 {
        progression_at::<B, T, NARROW_GROUP, true, 1>(
            target, taps, l, hist, input, phase, seen, s, count, dst,
        )
    } else {
        progression_at::<B, T, NARROW_GROUP, false, 1>(
            target, taps, l, hist, input, phase, seen, s, count, dst,
        )
    }
}

/// `fir`: one output per input sample; the history holds the last `N - 1` samples. The groups
/// are compiled for the target `B`.
pub(super) fn fir<B: Target, T: FbMac>(
    target: B,
    taps: &[T::Tap],
    hist: &mut [T],
    input: &[T],
    output: &mut [T],
) -> Result<()> {
    if input.len() != output.len() {
        return Err(Error::LengthMismatch {
            expected: input.len(),
            got: output.len(),
        });
    }
    let len = input.len();
    progression_with(
        target,
        taps,
        1,
        hist,
        input,
        0,
        1,
        1,
        len,
        output.iter_mut(),
    )?;
    update_history(hist, input)
}

fn decimate<T: FbMac>(
    taps: &[T::Tap],
    hist: &mut [T],
    factor: usize,
    countdown: &mut usize,
    input: &[T],
    output: &mut [T],
) -> Result<Progress> {
    let internal = || Error::Internal("decimation window");
    let len = input.len();
    // The samples that produce an output are `first, first + M, ...`.
    let first = *countdown;
    let avail = if first < len {
        (len - 1 - first) / factor + 1
    } else {
        0
    };
    let produced = avail.min(output.len());
    let (consumed, next) = if produced < avail {
        // The output is full: stop right before the next producing sample.
        (first + produced * factor, 0)
    } else {
        (len, first + produced * factor - len)
    };
    let out = output.get_mut(..produced).ok_or_else(internal)?;
    T::decimate_outputs(taps, hist, input, first + 1, factor, out)?;
    *countdown = next;
    update_history(hist, input.get(..consumed).ok_or_else(internal)?)?;
    Ok(Progress { consumed, produced })
}

/// `fir_decimate` `CQ15` with a 64-bit integer word (K-fir_decimate-5; see
/// [`FbMac::decimate_outputs`] of `CQ15`): the grouped engine with
/// [`groups7::GROUP`] outputs per group, and the first outputs of a call, whose windows reach into
/// the history, grouped as well in a stack copy of the history and the start of the input.
///
/// The hot loop is the one of [`group_strided`]: per tap one `smaddl` for each component of
/// every output of the group and two `ldrsh` for its sample. With 8 outputs the 16
/// accumulators, the tap and the window pointers do not fit into the 31 integer registers of
/// AArch64 (two accumulators spilled, four more loads and stores per tap); 7 outputs fit. The
/// history outputs (`ceil(N / M)` per call, 13 of 410 at 127 taps and decimation by 10) took
/// the one-output loop of [`single`]. The sums are the same exact `i64` sums, so the outputs are
/// those of every other form bit for bit.
#[cfg(not(sdrk_word32))]
mod groups7 {
    use super::{progression, progression_of};
    use sdrk_core::{CQ15, Q15};
    use sdrk_core::{Error, Result};

    /// Outputs per group.
    pub(super) const GROUP: usize = 7;
    /// Longest filter whose first outputs are grouped in the stack copy (it holds `2 (N - 1)`
    /// samples).
    const HEAD_TAPS: usize = 256;

    /// [`super::FbMac::decimate_outputs`] of `CQ15`.
    pub(super) fn decimate(
        taps: &[Q15],
        hist: &[CQ15],
        input: &[CQ15],
        seen: usize,
        s: usize,
        out: &mut [CQ15],
    ) -> Result<()> {
        let len = taps.len();
        // Outputs `t` with `seen + t s < len` reach into the history.
        let n_head = if seen < len && s > 0 {
            (len - seen).div_ceil(s).min(out.len())
        } else {
            0
        };
        let (oh, ob) = out.split_at_mut(n_head);
        if n_head > 0 {
            if len <= HEAD_TAPS && hist.len() + 1 == len {
                head(taps, hist, input, seen, s, oh)?;
            } else {
                progression(taps, 1, hist, input, 0, seen, s, n_head, oh.iter_mut())?;
            }
        }
        grouped(taps, hist, input, seen + n_head * s, s, ob)
    }

    /// The outputs of `out` (the first one after `at` samples) in groups of [`GROUP`], the
    /// remaining fewer than [`GROUP`] in groups of 4 and 2 (a single output is bound by the
    /// latency of its two sums).
    fn grouped(
        taps: &[Q15],
        hist: &[CQ15],
        input: &[CQ15],
        at: usize,
        s: usize,
        out: &mut [CQ15],
    ) -> Result<()> {
        let main = out.len() - out.len() % GROUP;
        let (om, rest) = out.split_at_mut(main);
        progression_of::<CQ15, GROUP>(taps, 1, hist, input, 0, at, s, main, om.iter_mut())?;
        let at = at + main * s;
        let fours = rest.len() & !3;
        let (o4, o2) = rest.split_at_mut(fours);
        progression_of::<CQ15, 4>(taps, 1, hist, input, 0, at, s, fours, o4.iter_mut())?;
        let count = o2.len();
        progression_of::<CQ15, 2>(
            taps,
            1,
            hist,
            input,
            0,
            at + fours * s,
            s,
            count,
            o2.iter_mut(),
        )
    }

    /// The first outputs, whose windows end before sample `N` of the input: in the stack copy
    /// `history ++ input[..N - 1]`, where every window lies inside the copy.
    #[inline(never)]
    fn head(
        taps: &[Q15],
        hist: &[CQ15],
        input: &[CQ15],
        seen: usize,
        s: usize,
        out: &mut [CQ15],
    ) -> Result<()> {
        let internal = || Error::Internal("decimation head");
        let mut buf = [CQ15::default(); 2 * HEAD_TAPS];
        let n = hist.len();
        let take = input.len().min(n);
        let buf = buf.get_mut(..n + take).ok_or_else(internal)?;
        let (bh, bi) = buf.split_at_mut(n);
        bh.copy_from_slice(hist);
        bi.copy_from_slice(input.get(..take).ok_or_else(internal)?);
        grouped(taps, &[], buf, seen + n, s, out)
    }
}

/// `fir_decimate` `CQ15` with a 64-bit integer word: every output as one exact dot product over
/// its window, in lanes of 32-bit pair sums (K-fir_decimate-5).
///
/// The taps are reversed once per call (`r[k] = h[N - 1 - k]` against the samples of the
/// window, oldest first) and padded with zero taps in front to a multiple of [`PAD`], so that
/// the lanes need no remainder; a zero tap gives a zero product whatever its sample. A lane sums
/// the products of one component of two samples: a product of two `Q15` values lies in
/// `[-2^30 + 2^15, 2^30]`, so a pair sum lies in `[-2^31 + 2^16, 2^31]`. That does not fit
/// `i32` (only `2^31` itself is out), but its `i32` sum with wrap-around plus
/// `K = 2^31 - 2^16`, read as `u32`, is the pair sum plus `K` exactly (`0 ..= 2^32 - 2^16`).
/// These offset pair sums are added in `u64`, and the offsets are taken off once per output.
/// Fewer than `2^32` pairs per lane cannot overflow it, so each component is the exact `i64`
/// sum of its products, the sum of [`super::FbMac::mac_exact`] in every order: the bits of the
/// grouped engine and of [`super::single`].
///
/// Pairs of consecutive samples with their two taps (on AArch64 with NEON `ld4`, `ld2`,
/// `smull`, `smlal`, `uaddw` on sixteen samples per step), the offset pair sums above.
///
/// The offset passes through [`core::hint::black_box`]: with the constant visible the
/// compiler proves the `u32` sums equal to `i64` sums and returns to scalar `i64` products
/// (x86-64). The outputs whose windows reach into the history are computed in a stack copy of
/// the zero padding, the history and the start of the input, as the others.
#[cfg(not(sdrk_word32))]
mod exact {
    use sdrk_core::num::Acc64;
    use sdrk_core::{CQ15, Q15};
    use sdrk_core::{Error, Result};

    /// Longest filter of the stack buffers (the prepared taps, the copy of the first windows);
    /// longer filters take the other forms. 240 so that the copy of [`head`] (`2 P` samples,
    /// `P` at most 255) stays below 2 KiB (K-fir_decimate-8): a zeroed array of 2 KiB or more is a
    /// `memset` that glibc runs as `rep stosb` from AVX2 on, which `llvm-mca` takes as about 100
    /// cycles per byte on the AMD models (K-fir-6; with 256 taps the copy would be 2168 bytes).
    pub(super) const MAX_TAPS: usize = 240;

    /// The padded length is a multiple of this: eight pairs (one vector step of the compiled
    /// loop on AArch64).
    const PAD: usize = 16;

    /// The longest padded filter.
    const MAX_PADDED: usize = MAX_TAPS + PAD - 1;

    /// Offset of the pair sums, `2^31 - 2^16`.
    const K: i32 = 0x7FFF_0000;

    /// A prepared unit of taps: a pair.
    type Unit = [i16; 2];

    /// Samples per [`Unit`].
    const PER_UNIT: usize = 2;

    /// The sums of the offset pair sums of the window `x` (two samples per unit of `td`) per
    /// component, `(re, im)`, `k` the offset `K`: each holds `P / 2` offsets.
    #[inline(never)]
    fn lanes(td: &[Unit], x: &[CQ15], k: i32) -> (u64, u64) {
        let (x, _) = x.as_chunks::<2>();
        let (mut re, mut im) = (0u64, 0u64);
        for (&[t0, t1], &[x0, x1]) in td.iter().zip(x) {
            let (t0, t1) = (i32::from(t0), i32::from(t1));
            let pr = (t0 * i32::from(x0.re.0)).wrapping_add(t1 * i32::from(x1.re.0));
            let pi = (t0 * i32::from(x0.im.0)).wrapping_add(t1 * i32::from(x1.im.0));
            re += u64::from(pr.wrapping_add(k).cast_unsigned());
            im += u64::from(pi.wrapping_add(k).cast_unsigned());
        }
        (re, im)
    }

    /// The prepared taps of one call.
    struct Taps<'a> {
        /// The padded reversed taps in units.
        td: &'a [Unit],
        /// The offsets in the sum of a component, wrapped.
        off: u64,
        /// [`K`], through [`core::hint::black_box`].
        k: i32,
    }

    impl Taps<'_> {
        /// The output of the window `w` (`P` samples, oldest first).
        #[inline]
        fn output(&self, w: &[CQ15]) -> CQ15 {
            let (re, im) = lanes(self.td, w, self.k);
            CQ15 {
                re: Acc64(re.wrapping_sub(self.off).cast_signed()).finish(),
                im: Acc64(im.wrapping_sub(self.off).cast_signed()).finish(),
            }
        }
    }

    /// [`super::FbMac::decimate_outputs`] of `CQ15` for filters of at most [`MAX_TAPS`] taps
    /// with a history of `N - 1` samples; `None` for the others.
    pub(super) fn decimate(
        taps: &[Q15],
        hist: &[CQ15],
        input: &[CQ15],
        seen: usize,
        s: usize,
        out: &mut [CQ15],
    ) -> Option<Result<()>> {
        let len = taps.len();
        if len == 0 || len > MAX_TAPS || hist.len() + 1 != len || s == 0 {
            return None;
        }
        Some(run::<{ 2 * MAX_PADDED }>(taps, hist, input, seen, s, out))
    }

    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporary of every `?` separately; the real frame is the \
                  prepared taps and the copy of the first windows"
    )]
    fn run<const C: usize>(
        taps: &[Q15],
        hist: &[CQ15],
        input: &[CQ15],
        seen: usize,
        s: usize,
        out: &mut [CQ15],
    ) -> Result<()> {
        let internal = || Error::Internal("decimation window");
        let len = taps.len();
        let padded = len.next_multiple_of(PAD);
        let pad = padded - len;
        // The padded reversed taps `r`: `pad` zeros, then `r[pad + k] = taps[N - 1 - k]`, so
        // `r[k] = taps[P - 1 - k]` from `k = pad` on.
        let r = |k: usize| -> Result<i16> {
            if k < pad {
                Ok(0)
            } else {
                Ok(taps.get(padded - 1 - k).ok_or_else(internal)?.0)
            }
        };
        let mut units = [Unit::default(); MAX_PADDED / PER_UNIT];
        let prepared = {
            let td = units.get_mut(..padded / PER_UNIT).ok_or_else(internal)?;
            for (u, unit) in td.iter_mut().enumerate() {
                for (j, slot) in unit.iter_mut().enumerate() {
                    *slot = r(u * PER_UNIT + j)?;
                }
            }
            let k = core::hint::black_box(K);
            Taps {
                td,
                off: ((padded / 2) as u64).wrapping_mul(u64::from(k.cast_unsigned())),
                k,
            }
        };
        // Output `t` ends after `e = seen + t s` samples of the input. Its window is
        // `input[e - P..e]` when `e >= P`, else it reaches into the history.
        let n_head = if seen < padded {
            (padded - seen).div_ceil(s).min(out.len())
        } else {
            0
        };
        let (oh, ob) = out.split_at_mut(n_head);
        if n_head > 0 {
            head::<C>(&prepared, padded, hist, input, seen, s, oh)?;
        }
        let first = seen + n_head * s;
        for (t, y) in ob.iter_mut().enumerate() {
            let e = first + t * s;
            *y = prepared.output(input.get(e - padded..e).ok_or_else(internal)?);
        }
        Ok(())
    }

    /// The outputs whose windows reach into the history (`e < P`): in the stack copy
    /// `zeros(P - N) ++ history ++ input[..P - 1]` the window of `e` is `copy[e - 1..e - 1 + P]`.
    #[inline(never)]
    fn head<const C: usize>(
        prepared: &Taps<'_>,
        padded: usize,
        hist: &[CQ15],
        input: &[CQ15],
        seen: usize,
        s: usize,
        out: &mut [CQ15],
    ) -> Result<()> {
        let internal = || Error::Internal("decimation head");
        let mut copy = [CQ15::default(); C];
        let take = input.len().min(padded - 1);
        let copy = copy.get_mut(..padded - 1 + take).ok_or_else(internal)?;
        let (ch, ci) = copy.split_at_mut(padded - 1);
        ch.get_mut(padded - 1 - hist.len()..)
            .ok_or_else(internal)?
            .copy_from_slice(hist);
        ci.copy_from_slice(input.get(..take).ok_or_else(internal)?);
        for (t, y) in out.iter_mut().enumerate() {
            let e = seen + t * s;
            *y = prepared.output(copy.get(e - 1..e - 1 + padded).ok_or_else(internal)?);
        }
        Ok(())
    }
}

/// Greatest common divisor.
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::inline_always,
    reason = "the same code as `polyphase_at` itself"
)]
#[inline(always)]
pub(super) fn polyphase<T: FbMac>(
    taps: &[T::Tap],
    hist: &mut [T],
    up: usize,
    down: usize,
    q: &mut i64,
    input: &[T],
    output: &mut [T],
) -> Result<Progress> {
    polyphase_at(Native, taps, hist, up, down, q, input, output)
}

/// [`polyphase`] with the groups compiled for the target `B`.
#[allow(clippy::too_many_arguments)]
pub(super) fn polyphase_at<B: Target, T: FbMac>(
    target: B,
    taps: &[T::Tap],
    hist: &mut [T],
    up: usize,
    down: usize,
    q: &mut i64,
    input: &[T],
    output: &mut [T],
) -> Result<Progress> {
    let internal = || Error::Internal("resampler window");
    let (l, m) = (up as i64, down as i64);
    let q0 = *q;
    // The plan: the state machine without the sums.
    let (mut consumed, mut produced) = (0usize, 0usize);
    loop {
        if *q < 0 {
            if produced == output.len() {
                break;
            }
            produced += 1;
            *q += m;
        } else {
            if consumed == input.len() {
                break;
            }
            consumed += 1;
            *q -= l;
        }
    }
    // Output `j` is ready after `c_j` samples (the fewest that make `q0 + j M - L c_j` negative)
    // with the branch `q0 + j M - L c_j + L`. Outputs `j` and `j + L'` (`L' = L / gcd`) share the
    // branch, and their windows lie `M' = M / gcd` samples apart.
    let div = gcd(up, down);
    let (lp, mp) = (up / div, down / div);
    let out = output.get_mut(..produced).ok_or_else(internal)?;
    for first in 0..lp.min(produced) {
        let at = i128::from(q0) + first as i128 * i128::from(m);
        let ready = if at < 0 { 0 } else { at / i128::from(l) + 1 };
        let phase =
            usize::try_from(at - i128::from(l) * ready + i128::from(l)).map_err(|_| internal())?;
        let seen = usize::try_from(ready).map_err(|_| internal())?;
        let count = (produced - first).div_ceil(lp);
        let dst = out
            .get_mut(first..)
            .unwrap_or_default()
            .iter_mut()
            .step_by(lp);
        progression_with(target, taps, up, hist, input, phase, seen, mp, count, dst)?;
    }
    update_history(hist, input.get(..consumed).ok_or_else(internal)?)?;
    Ok(Progress { consumed, produced })
}

macro_rules! fir_decimate_impl {
    ($t:ty, $tap:ty) => {
        impl FirDecimate<$t> for Scalar {
            fn fir_decimate<Taps, Hist>(
                &self,
                state: &mut FirDecimState<$t, Taps, Hist>,
                input: &[$t],
                output: &mut [$t],
            ) -> Result<Progress>
            where
                Taps: AsRef<[$tap]>,
                Hist: AsRef<[$t]> + AsMut<[$t]>,
            {
                let p = state.parts_mut();
                decimate::<$t>(p.taps, p.hist, p.factor, p.countdown, input, output)
            }
        }
    };
}

fir_decimate_impl!(C32, f32);
fir_decimate_impl!(CQ15, Q15);

macro_rules! resample_impl {
    ($tr:ident, $method:ident, $state:ident, $t:ty, $tap:ty) => {
        impl $tr<$t> for Scalar {
            fn $method<Taps, Hist>(
                &self,
                state: &mut $state<$t, Taps, Hist>,
                input: &[$t],
                output: &mut [$t],
            ) -> Result<Progress>
            where
                Taps: AsRef<[$tap]>,
                Hist: AsRef<[$t]> + AsMut<[$t]>,
            {
                let p = state.parts_mut();
                polyphase::<$t>(p.taps, p.hist, p.up, p.down, p.q, input, output)
            }
        }
    };
}

resample_impl!(Resample, resample, ResampleState, C32, f32);
resample_impl!(Resample, resample, ResampleState, CQ15, Q15);
resample_impl!(ResampleReal, resample_real, ResampleRealState, f32, f32);
resample_impl!(ResampleReal, resample_real, ResampleRealState, Q15, Q15);

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::panic,
    clippy::many_single_char_names
)]
mod tests {
    //! The batched engine must give the bits of the definition evaluated one output at a time
    //! (taps ascending into `SUMS` partial sums per output, tap `k` of `N` to sum
    //! `(N - 1 - k) mod SUMS`, combined in the fixed tree of `FbMac`, no FMA: one sum for `fir`,
    //! four for the `C32` of `fir_decimate`) for every split into calls, every output buffer
    //! size, every phase and every tail.

    use std::vec;
    use std::vec::Vec;

    use super::{C32, CQ15, FbMac, Q15, decimate, fir, polyphase};

    /// A small linear congruential generator.
    fn next(s: &mut u32) -> u32 {
        *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *s >> 8
    }

    /// Sample types of the tests, with a random value and an exact bit pattern to compare.
    trait Sample: FbMac + Default + core::fmt::Debug {
        fn random(s: &mut u32, extreme: bool) -> Self;
        fn tap(s: &mut u32, extreme: bool) -> Self::Tap;
        fn bits(self) -> (u32, u32);
    }

    fn f(s: &mut u32) -> f32 {
        (next(s) as f32 / 8_388_608.0) - 1.0
    }

    fn q(s: &mut u32, extreme: bool) -> Q15 {
        if extreme {
            if next(s) & 1 == 0 {
                Q15(i16::MIN)
            } else {
                Q15(i16::MAX)
            }
        } else {
            Q15(next(s) as i16)
        }
    }

    impl Sample for C32 {
        fn random(s: &mut u32, _: bool) -> Self {
            C32::new(f(s), f(s))
        }
        fn tap(s: &mut u32, _: bool) -> f32 {
            f(s) * 0.3
        }
        fn bits(self) -> (u32, u32) {
            (self.re.to_bits(), self.im.to_bits())
        }
    }

    impl Sample for f32 {
        fn random(s: &mut u32, _: bool) -> Self {
            f(s)
        }
        fn tap(s: &mut u32, _: bool) -> f32 {
            f(s) * 0.3
        }
        fn bits(self) -> (u32, u32) {
            (self.to_bits(), 0)
        }
    }

    impl Sample for CQ15 {
        fn random(s: &mut u32, extreme: bool) -> Self {
            CQ15 {
                re: q(s, extreme),
                im: q(s, extreme),
            }
        }
        fn tap(s: &mut u32, extreme: bool) -> Q15 {
            q(s, extreme)
        }
        fn bits(self) -> (u32, u32) {
            (self.re.0 as u32, self.im.0 as u32)
        }
    }

    impl Sample for Q15 {
        fn random(s: &mut u32, extreme: bool) -> Self {
            q(s, extreme)
        }
        fn tap(s: &mut u32, extreme: bool) -> Q15 {
            q(s, extreme)
        }
        fn bits(self) -> (u32, u32) {
            (self.0 as u32, 0)
        }
    }

    /// `upfirdn(h, x, up, down)` up to the outputs of the received input, one output at a time:
    /// `y[j] = sum_i h[p + i up] x[b - i]` (taps ascending, zeros before the start).
    fn model<T: Sample>(taps: &[T::Tap], up: usize, down: usize, x: &[T], sums: usize) -> Vec<T> {
        if x.is_empty() {
            return Vec::new();
        }
        let outputs = (x.len() * up - 1) / down + 1;
        (0..outputs)
            .map(|j| {
                let (p, b) = ((j * down) % up, (j * down) / up);
                let mut acc = vec![T::zero(); sums];
                for (i, h) in taps.iter().skip(p).step_by(up).enumerate() {
                    let x = if i <= b { x[b - i] } else { T::default() };
                    T::mac(&mut acc[(taps.len() - 1 - i) % sums], *h, x);
                }
                T::finish(halves::<T>(&acc))
            })
            .collect()
    }

    /// The partial sums added as the sum of the sums of both halves.
    fn halves<T: Sample>(a: &[T::Acc]) -> T::Acc {
        if a.len() == 1 {
            return a[0];
        }
        let (l, r) = a.split_at(a.len() / 2);
        T::combine(halves::<T>(l), halves::<T>(r))
    }

    /// Which entry point runs.
    #[derive(Clone, Copy)]
    enum Kind {
        Fir,
        Decimate(usize),
        Resample(usize, usize),
    }

    /// Runs `kind` over `x` in calls of random lengths with output buffers of random sizes
    /// (resubmitting what was not consumed) and compares the bits with [`model`].
    fn check<T: Sample>(seed: u32, n_taps: usize, kind: Kind, extreme: bool) {
        let s = &mut (seed.wrapping_mul(2_654_435_761) | 1);
        let taps: Vec<T::Tap> = (0..n_taps).map(|_| T::tap(s, extreme)).collect();
        let x: Vec<T> = (0..700).map(|_| T::random(s, extreme)).collect();
        let (up, down) = match kind {
            Kind::Fir => (1, 1),
            Kind::Decimate(m) => (1, m),
            Kind::Resample(l, m) => (l, m),
        };
        // `fir_decimate` takes the partial sums of the type, `fir` and `resample` one sum.
        let sums = match kind {
            Kind::Decimate(_) => T::SUMS,
            _ => 1,
        };
        let want = model::<T>(&taps, up, down, &x, sums);
        let hist_len = match kind {
            Kind::Resample(l, _) => n_taps.div_ceil(l),
            _ => n_taps - 1,
        };
        let mut hist = vec![T::default(); hist_len];
        let (mut countdown, mut q) = (0usize, 0i64);
        let mut got: Vec<T> = Vec::new();
        let mut at = 0;
        let mut stalls = 0;
        while at < x.len() {
            // Short calls (windows in the history) and long ones (groups in the input).
            let take =
                (next(s) as usize % if next(s) & 1 == 0 { 40 } else { 300 }).min(x.len() - at);
            let input = &x[at..at + take];
            let room = match kind {
                Kind::Fir => take,
                _ => next(s) as usize % 400,
            };
            let mut out = vec![T::default(); room];
            let (consumed, produced) = match kind {
                Kind::Fir => {
                    fir(super::Native, &taps, &mut hist, input, &mut out).unwrap();
                    (take, take)
                }
                Kind::Decimate(m) => {
                    let p = decimate(&taps, &mut hist, m, &mut countdown, input, &mut out).unwrap();
                    (p.consumed, p.produced)
                }
                Kind::Resample(l, m) => {
                    let p = polyphase(&taps, &mut hist, l, m, &mut q, input, &mut out).unwrap();
                    (p.consumed, p.produced)
                }
            };
            got.extend_from_slice(&out[..produced]);
            at += consumed;
            stalls = if consumed == 0 { stalls + 1 } else { 0 };
            assert!(stalls < 1000, "no progress");
        }
        // The outputs pending after the last sample.
        if let Kind::Resample(l, m) = kind {
            let mut out = vec![T::default(); 4096];
            let p = polyphase(&taps, &mut hist, l, m, &mut q, &[], &mut out).unwrap();
            got.extend_from_slice(&out[..p.produced]);
        }
        assert_eq!(got.len(), want.len(), "output count, {n_taps} taps");
        for (j, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.bits(), w.bits(), "output {j} of {n_taps} taps");
        }
    }

    fn all<T: Sample>(extreme: bool) {
        for n_taps in [1, 2, 3, 4, 5, 7, 8, 13, 31, 64, 65] {
            let seed = n_taps as u32;
            check::<T>(seed, n_taps, Kind::Fir, extreme);
            for m in [1, 2, 3, 5, 8] {
                check::<T>(seed + 100 * m as u32, n_taps, Kind::Decimate(m), extreme);
            }
            for (l, m) in [
                (1, 1),
                (2, 1),
                (3, 1),
                (5, 1),
                (3, 2),
                (2, 3),
                (4, 3),
                (7, 5),
            ] {
                check::<T>(
                    seed + 7 * l as u32 + m as u32,
                    n_taps,
                    Kind::Resample(l, m),
                    extreme,
                );
            }
        }
    }

    #[test]
    fn c32_batches_equal_the_definition_bit_for_bit() {
        all::<C32>(false);
    }

    #[test]
    fn f32_batches_equal_the_definition_bit_for_bit() {
        all::<f32>(false);
    }

    #[test]
    fn cq15_batches_equal_the_definition_bit_for_bit() {
        all::<CQ15>(false);
        all::<CQ15>(true);
    }

    /// `CQ15` decimation of longer filters: the first outputs of a call in the stack copy of
    /// the exact form of x86-64 and AArch64 (up to 256 taps, padded) and beyond it (257, 300:
    /// the grouped forms, on AArch64 the groups of 7, 4 and 2 and the single outputs at the
    /// start and the end of a call), every factor.
    #[test]
    fn cq15_decimation_of_long_filters_equals_the_definition_bit_for_bit() {
        for n_taps in [127, 255, 256, 257, 300] {
            for m in [1, 2, 6, 10, 13, 40] {
                for extreme in [false, true] {
                    check::<CQ15>(
                        n_taps as u32 + 1000 * m as u32,
                        n_taps,
                        Kind::Decimate(m),
                        extreme,
                    );
                }
            }
        }
    }

    #[test]
    fn q15_batches_equal_the_definition_bit_for_bit() {
        all::<Q15>(false);
        all::<Q15>(true);
    }

    /// `Q15` branches of several chunks of [`DOT_CHUNK`] taps (200 taps: up to seven chunks
    /// per branch): decimation, and resampling with taps or windows more than one apart
    /// (`L = 1`, `M > 1` included).
    #[test]
    fn q15_branches_of_several_chunks_equal_the_definition_bit_for_bit() {
        let n_taps = 200;
        for extreme in [false, true] {
            for m in [2, 3, 5] {
                check::<Q15>(2000 + m as u32, n_taps, Kind::Decimate(m), extreme);
            }
            for (l, m) in [
                (1, 2),
                (1, 5),
                (2, 1),
                (3, 1),
                (3, 2),
                (2, 3),
                (4, 3),
                (7, 5),
            ] {
                check::<Q15>(
                    3000 + 7 * l as u32 + m as u32,
                    n_taps,
                    Kind::Resample(l, m),
                    extreme,
                );
            }
        }
    }
}
