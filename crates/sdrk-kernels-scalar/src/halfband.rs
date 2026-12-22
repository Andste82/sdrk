//! Scalar implementations of `halfband_decimate`, `halfband_decimate_real` and
//! `real_to_complex`: only the non-zero taps (the even indices and the centre), in ascending
//! tap order (the centre tap last, K-halfband_decimate-4), one accumulator per output, no FMA.

use super::decim::FbMac;
use crate::Scalar;
use sdrk_core::kernels::filter::update_history;
use sdrk_core::kernels::halfband::{
    HalfbandDecimate, HalfbandDecimateReal, HalfbandRealState, HalfbandState, RealToComplex,
    RealToComplexState, ShiftNeg, shifted,
};
use sdrk_core::num::Acc64;
use sdrk_core::timing::Progress;
use sdrk_core::{C32, CQ15, ComplexSample, Q15, Sample};
use sdrk_core::{Error, Result};

/// Outputs that a group computes together: their windows lie two samples apart and share the
/// taps; each output keeps its own accumulator. Eight on every target (R029).
const GROUP: usize = 8;

/// The non-zero taps of a halfband filter with their index: the even indices ascending, then
/// the centre `m` (K-halfband_decimate-4: the large centre tap enters the sum last, as in
/// liquid-dsp's `resamp2`).
#[inline]
fn nonzero<P: Copy>(taps: &[P]) -> impl Iterator<Item = (usize, P)> + '_ {
    let m = taps.len().saturating_sub(1) / 2;
    evens(taps).chain(taps.get(m).map(|h| (m, *h)))
}

/// The even-index taps, ascending.
#[inline]
fn evens<P: Copy>(taps: &[P]) -> impl Iterator<Item = (usize, P)> + '_ {
    taps.iter().copied().enumerate().step_by(2)
}

/// Where the outputs of a call are: `first` is the input index of the first one, `produced` their
/// number, `consumed` the input samples used and `next` the countdown after the call.
struct Plan {
    first: usize,
    produced: usize,
    consumed: usize,
    next: usize,
}

/// The decimation by 2: the producing samples are `first, first + 2, ...`; if the output is full
/// the call stops right before the next producing sample.
fn plan(countdown: usize, input_len: usize, output_len: usize) -> Plan {
    let first = countdown;
    let avail = if first < input_len {
        (input_len - 1 - first) / 2 + 1
    } else {
        0
    };
    let produced = avail.min(output_len);
    let (consumed, next) = if produced < avail {
        (first + produced * 2, 0)
    } else {
        (input_len, first + produced * 2 - input_len)
    };
    Plan {
        first,
        produced,
        consumed,
        next,
    }
}

/// The sample `i` places before the newest of the `seen` samples of `input`, reaching into the
/// history (oldest first) after the input.
#[inline]
fn back<T: Copy>(hist: &[T], input: &[T], seen: usize, i: usize) -> Result<T> {
    let found = if i < seen {
        input.get(seen - 1 - i)
    } else {
        hist.len()
            .checked_sub(i - seen + 1)
            .and_then(|at| hist.get(at))
    };
    found.copied().ok_or(Error::Internal("halfband window"))
}

/// One output of the halfband decimator, `seen` input samples up to its newest sample.
fn single<T: FbMac>(taps: &[T::Tap], hist: &[T], input: &[T], seen: usize) -> Result<T> {
    let mut acc = T::zero();
    for (k, h) in nonzero(taps) {
        T::mac(&mut acc, h, back(hist, input, seen, k)?);
    }
    Ok(T::finish(acc))
}

/// Length of the even-offset samples of a run window (`m` plus `GROUP` per group of the run): 255,
/// so that the zeroed buffer of a `C32` run stays below 2 KiB (2040 bytes). From 2 KiB on,
/// glibc's `memset` of the zeroing is `rep stosb`, which the simulated cycles cost per byte (as
/// `rep movsb`): the 263 samples (2104 bytes) of a group window per group cost
/// `halfband_decimate_scalar` about 48 cycles per sample on `znver3` (K-halfband_decimate-8).
const RUN_EVEN: usize = 255;
/// The longest filter that a group handles (`m + GROUP <= RUN_EVEN`, `m <= 247`); longer ones
/// are computed one output at a time.
const GROUP_MAX_TAPS: usize = 2 * (RUN_EVEN - GROUP) + 1;
/// The longest filter that a group of `real_to_complex` handles (`m <= 255`); longer ones are
/// computed one output at a time.
const R2C_MAX_TAPS: usize = 511;
/// Length of the even-offset samples of a group window of `real_to_complex`: `m + GROUP` (real
/// samples, at most 1052 bytes).
const GROUP_EVEN: usize = (R2C_MAX_TAPS - 1) / 2 + GROUP;
/// The most groups of a run of the decimator: their samples are split into the even and the
/// centre samples once for the run, not once per group (K-halfband_decimate-8); a run has as many
/// groups as `RUN_EVEN` holds for the filter, at most `RUN`.
const RUN: usize = 8;

/// `GROUP` accumulators plus the products of the tap `h` with the consecutive samples `xs`.
#[allow(
    clippy::inline_always,
    reason = "the group size must be a constant in the hot loops"
)]
#[inline(always)]
fn add_taps<T: FbMac>(acc: &mut [T::Acc; GROUP], h: T::Tap, xs: &[T]) -> Result<()> {
    let xs: &[T; GROUP] = xs
        .try_into()
        .map_err(|_| Error::Internal("halfband group"))?;
    for (a, x) in acc.iter_mut().zip(xs) {
        T::mac_exact(a, h, *x);
    }
    Ok(())
}

/// The sums of a group, per sample type. `even[j]` is the sample at the offset `2 j` of the
/// window, `mid[t]` the one the centre tap multiplies (`None`: no centre tap in the sum).
trait GroupSum: FbMac {
    /// Whether [`GroupSum::sum`] may be called with `narrow` for these taps.
    fn narrow(_taps: &[Self::Tap]) -> bool {
        false
    }

    /// The sums: the even taps in ascending order, then the centre (if `mid`). Output `t` pairs
    /// the even tap `2 i` with `even[m - i + t]` (`even` holds at least `m + GROUP` samples).
    fn sum(
        taps: &[Self::Tap],
        even: &[Self],
        mid: Option<&[Self; GROUP]>,
        _narrow: bool,
    ) -> Result<[Self; GROUP]> {
        sum_wide::<Self>(taps, even, mid)
    }
}

/// [`GroupSum::sum`] with the accumulators of [`FbMac`].
#[inline(always)]
#[allow(
    clippy::inline_always,
    reason = "the group size must be a constant in the hot loops"
)]
fn sum_wide<T: FbMac>(taps: &[T::Tap], even: &[T], mid: Option<&[T; GROUP]>) -> Result<[T; GROUP]> {
    let m = taps.len().saturating_sub(1) / 2;
    let mut acc = [T::zero(); GROUP];
    let windows = even
        .get(..m + GROUP)
        .ok_or(Error::Internal("halfband group"))?
        .windows(GROUP)
        .rev();
    for (h, win) in taps.chunks(2).zip(windows) {
        let h = *h.first().ok_or(Error::Internal("halfband group"))?;
        add_taps::<T>(&mut acc, h, win)?;
    }
    if let Some(mid) = mid {
        let h = *taps.get(m).ok_or(Error::Internal("halfband centre"))?;
        add_taps::<T>(&mut acc, h, mid)?;
    }
    Ok(acc.map(T::finish))
}

impl GroupSum for f32 {}
impl GroupSum for C32 {}

/// The `Q15` taps whose absolute sum is at most 65535 (raw): every partial sum of products with
/// samples of at most 32768 and the rounding constant stay below `2^31`, so `i32` sums are
/// exact (`32768 * 65535 + 2^14 < 2^31`) and equal the `i64` sums.
fn narrow_taps(taps: &[Q15]) -> bool {
    taps.iter().map(|h| i64::from(h.0).abs()).sum::<i64>() <= 65535
}

/// `sat16(round_shift(a, 15))` of an exact `i32` sum.
#[inline(always)]
#[allow(
    clippy::inline_always,
    reason = "the group size must be a constant in the hot loops"
)]
fn finish_i32(a: i32) -> Q15 {
    Acc64(i64::from(a)).finish()
}

impl GroupSum for Q15 {
    fn narrow(taps: &[Q15]) -> bool {
        narrow_taps(taps)
    }

    fn sum(
        taps: &[Q15],
        even: &[Q15],
        mid: Option<&[Q15; GROUP]>,
        narrow: bool,
    ) -> Result<[Q15; GROUP]> {
        if !narrow {
            return sum_wide::<Q15>(taps, even, mid);
        }
        let m = taps.len().saturating_sub(1) / 2;
        let mut acc = [0i32; GROUP];
        if let Some(mid) = mid {
            let h = i32::from(taps.get(m).ok_or(Error::Internal("halfband centre"))?.0);
            for (a, x) in acc.iter_mut().zip(mid) {
                *a += h * i32::from(x.0);
            }
        }
        let windows = even
            .get(..m + GROUP)
            .ok_or(Error::Internal("halfband group"))?
            .windows(GROUP)
            .rev();
        for (h, win) in taps.chunks(2).zip(windows) {
            let h = i32::from(h.first().ok_or(Error::Internal("halfband group"))?.0);
            let win: &[Q15; GROUP] = win
                .try_into()
                .map_err(|_| Error::Internal("halfband group"))?;
            for (a, x) in acc.iter_mut().zip(win) {
                *a += h * i32::from(x.0);
            }
        }
        Ok(acc.map(finish_i32))
    }
}

impl GroupSum for CQ15 {
    fn narrow(taps: &[Q15]) -> bool {
        narrow_taps(taps)
    }

    fn sum(
        taps: &[Q15],
        even: &[CQ15],
        mid: Option<&[CQ15; GROUP]>,
        narrow: bool,
    ) -> Result<[CQ15; GROUP]> {
        if !narrow {
            return sum_wide::<CQ15>(taps, even, mid);
        }
        let m = taps.len().saturating_sub(1) / 2;
        let mut re = [0i32; GROUP];
        let mut im = [0i32; GROUP];
        if let Some(mid) = mid {
            let h = i32::from(taps.get(m).ok_or(Error::Internal("halfband centre"))?.0);
            for ((r, i), x) in re.iter_mut().zip(im.iter_mut()).zip(mid) {
                *r += h * i32::from(x.re.0);
                *i += h * i32::from(x.im.0);
            }
        }
        let windows = even
            .get(..m + GROUP)
            .ok_or(Error::Internal("halfband group"))?
            .windows(GROUP)
            .rev();
        for (h, win) in taps.chunks(2).zip(windows) {
            let h = i32::from(h.first().ok_or(Error::Internal("halfband group"))?.0);
            let win: &[CQ15; GROUP] = win
                .try_into()
                .map_err(|_| Error::Internal("halfband group"))?;
            for ((r, i), x) in re.iter_mut().zip(im.iter_mut()).zip(win) {
                *r += h * i32::from(x.re.0);
                *i += h * i32::from(x.im.0);
            }
        }
        let mut out = [<CQ15 as Sample>::ZERO; GROUP];
        for ((o, r), i) in out.iter_mut().zip(re).zip(im) {
            *o = CQ15 {
                re: finish_i32(r),
                im: finish_i32(i),
            };
        }
        Ok(out)
    }
}

/// The samples at the even offsets and the centre samples of a group window into `even` and
/// `mid` (`fe` and `fm` map a sample from its index).
#[inline(always)]
#[allow(
    clippy::inline_always,
    reason = "the group size must be a constant in the hot loops"
)]
fn split_window<T: Copy>(
    w: &[T],
    m: usize,
    even: &mut [T; GROUP_EVEN],
    mid: &mut [T; GROUP],
    fe: impl Fn(usize, T) -> T,
    fm: impl Fn(usize, T) -> T,
) -> Result<()> {
    // `w` has an odd length `N + 2 (GROUP - 1)`: pairs (even offset, odd offset), then one more.
    let pairs = w.chunks_exact(2);
    let last = pairs.remainder().first().copied();
    for (j, (d, x)) in even.iter_mut().zip(pairs).enumerate() {
        if let [a, _] = x {
            *d = fe(j, *a);
        }
    }
    if let (Some(x), Some(d)) = (last, even.get_mut(m + GROUP - 1)) {
        *d = fe(m + GROUP - 1, x);
    }
    for (t, (d, x)) in mid
        .iter_mut()
        .zip(w.get(m..).unwrap_or(&[]).chunks(2))
        .enumerate()
    {
        *d = fm(t, *x.first().ok_or(Error::Internal("halfband group"))?);
    }
    Ok(())
}

/// `GROUP` outputs per group, `out.len() / GROUP` groups (at most `RUN`), whose windows lie in
/// `w` (two samples apart, `N <= GROUP_MAX_TAPS`): output `t` has the window `w[2 t .. 2 t + N]`,
/// tap `k` multiplies `w[2 t + N - 1 - k]`. The even taps (`k = 2 i`) all read samples at even
/// offsets of `w` (`N - 1` is even), so those are copied once for the run (into `even`, whose
/// first `m + out.len()` places are written), and the products of a tap are then with `GROUP`
/// consecutive samples; the centre tap (`k = m`, odd) reads the odd offsets `m + 2 t`, copied
/// into `mid`. Group `g` reads `even[GROUP g ..]` and `mid[GROUP g ..]`.
#[inline(never)]
fn run<T: GroupSum>(
    taps: &[T::Tap],
    w: &[T],
    narrow: bool,
    even: &mut [T; RUN_EVEN],
    mid: &mut [T; GROUP * RUN],
    out: &mut [T],
) -> Result<()> {
    let m = taps.len().saturating_sub(1) / 2;
    // `w` has the odd length `N + 2 (out.len() - 1)`: pairs (even offset, odd offset), then one
    // more even one; the centre samples are the first of the pairs from `m` on.
    let pairs = w.chunks_exact(2);
    let last = pairs.remainder().first().copied();
    let evens = m + out.len();
    for (d, x) in even.iter_mut().zip(pairs) {
        if let [a, _] = x {
            *d = *a;
        }
    }
    if let (Some(x), Some(d)) = (last, even.get_mut(evens - 1)) {
        *d = x;
    }
    let mid = mid
        .get_mut(..out.len())
        .ok_or(Error::Internal("halfband run"))?;
    for (d, x) in mid
        .iter_mut()
        .zip(w.get(m..).unwrap_or(&[]).chunks_exact(2))
    {
        if let [a, _] = x {
            *d = *a;
        }
    }
    for ((g, dst), centre) in out
        .chunks_exact_mut(GROUP)
        .enumerate()
        .zip(mid.chunks_exact(GROUP))
    {
        let centre: &[T; GROUP] = centre
            .try_into()
            .map_err(|_| Error::Internal("halfband run"))?;
        let window = even
            .get(GROUP * g..)
            .ok_or(Error::Internal("halfband run"))?;
        dst.copy_from_slice(&group_sum::<T>(taps, window, centre, narrow)?);
    }
    Ok(())
}

/// [`GroupSum::sum`] of one group of a run, not inlined into the run (one call per group):
/// inlined, the SLP vectorizer split the `C32` sums of a group into pieces of one, two and eight
/// lanes after the stores into the output, and the vector code of
/// `halfband_decimate` got slower (K-halfband_decimate-8).
#[inline(never)]
fn group_sum<T: GroupSum>(
    taps: &[T::Tap],
    even: &[T],
    mid: &[T; GROUP],
    narrow: bool,
) -> Result<[T; GROUP]> {
    T::sum(taps, even, Some(mid), narrow)
}

fn halfband<T: GroupSum>(
    taps: &[T::Tap],
    hist: &mut [T],
    countdown: &mut usize,
    input: &[T],
    output: &mut [T],
) -> Result<Progress> {
    let p = plan(*countdown, input.len(), output.len());
    let n = taps.len();
    // A group sums `Q15` products in an `i64` without saturation: exact for fewer than 2^32 taps.
    let grouped = n <= GROUP_MAX_TAPS;
    let narrow = grouped && T::narrow(taps);
    // The groups of a run: `m + GROUP runs <= RUN_EVEN` (at least one for a grouped filter).
    let runs = (RUN_EVEN.saturating_sub(n / 2) / GROUP).min(RUN);
    let mut even = [T::finish(T::zero()); RUN_EVEN];
    let mut mid = [T::finish(T::zero()); GROUP * RUN];
    let out = output
        .get_mut(..p.produced)
        .ok_or(Error::Internal("halfband output"))?;
    let mut t = 0;
    while t < p.produced {
        let seen = p.first + 1 + 2 * t;
        if grouped && seen >= n && t + GROUP <= p.produced {
            let len = GROUP * ((p.produced - t) / GROUP).min(runs);
            let w = input
                .get(seen - n..seen + 2 * (len - 1))
                .ok_or(Error::Internal("halfband window"))?;
            let dst = out
                .get_mut(t..t + len)
                .ok_or(Error::Internal("halfband output"))?;
            run::<T>(taps, w, narrow, &mut even, &mut mid, dst)?;
            t += len;
        } else {
            let slot = out.get_mut(t).ok_or(Error::Internal("halfband output"))?;
            *slot = single(taps, hist, input, seen)?;
            t += 1;
        }
    }
    *countdown = p.next;
    update_history(
        hist,
        input
            .get(..p.consumed)
            .ok_or(Error::Internal("halfband input"))?,
    )?;
    Ok(Progress {
        consumed: p.consumed,
        produced: p.produced,
    })
}

macro_rules! halfband_impl {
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
                halfband::<$t>(p.taps, p.hist, p.countdown, input, output)
            }
        }
    };
}

halfband_impl!(HalfbandDecimate, halfband_decimate, HalfbandState, C32, f32);
halfband_impl!(
    HalfbandDecimate,
    halfband_decimate,
    HalfbandState,
    CQ15,
    Q15
);
halfband_impl!(
    HalfbandDecimateReal,
    halfband_decimate_real,
    HalfbandRealState,
    f32,
    f32
);
halfband_impl!(
    HalfbandDecimateReal,
    halfband_decimate_real,
    HalfbandRealState,
    Q15,
    Q15
);

/// `x` or its shift negation.
#[inline]
fn signed<R: ShiftNeg>(x: R, neg: bool) -> R {
    if neg { x.shift_neg() } else { x }
}

/// One output of `real_to_complex`. `q0` is `n mod 4` of the newest sample of the window.
/// Every `u[n - k]` at an even `k` has only a real part (`n` is even at an output), the centre
/// tap sees an odd index and only an imaginary part.
fn r2c_single<C>(
    taps: &[C::Real],
    hist: &[C],
    input: &[C::Real],
    seen: usize,
    q0: usize,
) -> Result<C>
where
    C: ComplexSample,
    C::Real: FbMac<Tap = C::Real> + ShiftNeg,
{
    let m = taps.len().saturating_sub(1) / 2;
    let mut re = <C::Real as FbMac>::zero();
    for (k, h) in evens(taps) {
        let x = if k < seen {
            let v = input
                .get(seen - 1 - k)
                .copied()
                .ok_or(Error::Internal("real_to_complex window"))?;
            signed(v, (q0 + 4 - (k & 3)) & 3 == 2)
        } else {
            back(hist, &[], seen, k)?.re()
        };
        <C::Real as FbMac>::mac(&mut re, h, x);
    }
    let mut im = <C::Real as FbMac>::zero();
    let h = taps
        .get(m)
        .copied()
        .ok_or(Error::Internal("real_to_complex centre"))?;
    let x = if m < seen {
        let v = input
            .get(seen - 1 - m)
            .copied()
            .ok_or(Error::Internal("real_to_complex window"))?;
        signed(v, (q0 + 4 - (m & 3)) & 3 == 1)
    } else {
        back(hist, &[], seen, m)?.im()
    };
    <C::Real as FbMac>::mac(&mut im, h, x);
    Ok(C::new(
        <C::Real as FbMac>::finish(re),
        <C::Real as FbMac>::finish(im),
    ))
}

/// `GROUP` outputs of `real_to_complex` with the windows in `w` (real input, two samples apart,
/// `N <= R2C_MAX_TAPS`); `q0` is `n mod 4` of the newest sample of the first window. The real
/// part sums the even taps over the sign-shifted samples at the even offsets of `w`, the
/// imaginary part is the centre tap alone.
#[inline(never)]
fn r2c_group<C>(
    taps: &[C::Real],
    w: &[C::Real],
    q0: usize,
    narrow: bool,
    even: &mut [C::Real; GROUP_EVEN],
) -> Result<[C; GROUP]>
where
    C: ComplexSample,
    C::Real: GroupSum<Tap = C::Real> + ShiftNeg,
{
    type R<C> = <C as ComplexSample>::Real;
    let last = taps.len().saturating_sub(1);
    let m = last / 2;
    let zero = <R<C> as FbMac>::finish(<R<C> as FbMac>::zero());
    // `w[2 j]` has `n mod 4 = q0 + 2 j - last`; the real part is negated when that is 2.
    let centre_flips = (q0 + 4 - (m & 3)) & 3 == 1;
    let mut mid = [zero; GROUP];
    split_window(
        w,
        m,
        even,
        &mut mid,
        |j, x| signed(x, (q0 + 2 * j + 3 * last) & 3 == 2),
        |t, x| signed(x, centre_flips ^ (t & 1 == 1)),
    )?;
    let re = <R<C> as GroupSum>::sum(taps, even, None, narrow)?;
    let mut im = [<R<C> as FbMac>::zero(); GROUP];
    let h = *taps
        .get(m)
        .ok_or(Error::Internal("real_to_complex centre"))?;
    add_taps::<R<C>>(&mut im, h, &mid)?;
    let mut out = [C::ZERO; GROUP];
    for ((o, r), i) in out.iter_mut().zip(re).zip(im) {
        *o = C::new(r, <R<C> as FbMac>::finish(i));
    }
    Ok(out)
}

fn real_to_complex<C>(
    taps: &[C::Real],
    hist: &mut [C],
    n4: &mut usize,
    input: &[C::Real],
    output: &mut [C],
) -> Result<Progress>
where
    C: ComplexSample,
    C::Real: GroupSum<Tap = C::Real> + ShiftNeg,
{
    let err = |what| Error::Internal(what);
    let p = plan(*n4 & 1, input.len(), output.len());
    let n = taps.len();
    let grouped = n <= R2C_MAX_TAPS;
    let narrow = grouped && <C::Real as GroupSum>::narrow(taps);
    let mut even = [<C::Real as FbMac>::finish(<C::Real as FbMac>::zero()); GROUP_EVEN];
    let out = output
        .get_mut(..p.produced)
        .ok_or_else(|| err("real_to_complex output"))?;
    let mut t = 0;
    while t < p.produced {
        let seen = p.first + 1 + 2 * t;
        // `n mod 4` of the newest sample of this output's window.
        let q0 = (*n4 + seen - 1) & 3;
        if grouped && seen >= n && t + GROUP <= p.produced {
            let w = input
                .get(seen - n..seen + 2 * (GROUP - 1))
                .ok_or_else(|| err("real_to_complex window"))?;
            let ys = r2c_group::<C>(taps, w, q0, narrow, &mut even)?;
            out.get_mut(t..t + GROUP)
                .ok_or_else(|| err("real_to_complex output"))?
                .copy_from_slice(&ys);
            t += GROUP;
        } else {
            *out.get_mut(t)
                .ok_or_else(|| err("real_to_complex output"))? =
                r2c_single::<C>(taps, hist, input, seen, q0)?;
            t += 1;
        }
    }
    // The history holds the shifted samples of the last `N - 1` consumed inputs.
    let keep = hist.len();
    let count = keep.min(p.consumed);
    hist.rotate_left(count);
    let dst = hist
        .get_mut(keep - count..)
        .ok_or_else(|| err("real_to_complex history"))?;
    let src = input
        .get(p.consumed - count..p.consumed)
        .ok_or_else(|| err("real_to_complex history"))?;
    for (i, (d, x)) in dst.iter_mut().zip(src).enumerate() {
        *d = shifted::<C>(*x, *n4 + (p.consumed - count) + i);
    }
    *n4 = (*n4 + p.consumed) & 3;
    Ok(Progress {
        consumed: p.consumed,
        produced: p.produced,
    })
}

macro_rules! real_to_complex_impl {
    ($t:ty) => {
        impl RealToComplex<$t> for Scalar {
            fn real_to_complex<Taps, Hist>(
                &self,
                state: &mut RealToComplexState<$t, Taps, Hist>,
                input: &[<$t as ComplexSample>::Real],
                output: &mut [$t],
            ) -> Result<Progress>
            where
                Taps: AsRef<[<$t as ComplexSample>::Real]>,
                Hist: AsRef<[$t]> + AsMut<[$t]>,
            {
                let p = state.parts_mut();
                real_to_complex::<$t>(p.taps, p.hist, p.n4, input, output)
            }
        }
    };
}

real_to_complex_impl!(C32);
real_to_complex_impl!(CQ15);
