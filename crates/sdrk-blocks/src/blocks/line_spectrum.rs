//! The line engine of `symbol_rate_estimate` and `carrier_estimate` (its contract stands in
//! `docs/blocks/symbol_rate_estimate.md`): segments of `N` samples without overlap, each
//! transformed by its kind into the FFT buffer times a periodic Hann window, the averaged
//! periodogram of `A` segments, the local maxima ranked by their strength over a local median
//! floor corrected to the mean of a bin by the gamma model of `noise_floor`, and the frequency of
//! a line by Gaussian interpolation.

use sdrk_core::C32;
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_core::window::{Symmetry, hann};
use sdrk_kernels::Sdrk;

use super::noise_floor::noise_model;
use crate::error::{Error, Result};
use crate::storage::{Plan, Storage};

/// The smallest `fft_size`.
pub(crate) const LINE_MIN_FFT: usize = 64;
/// The largest `fft_size`.
pub(crate) const LINE_MAX_FFT: usize = 65_536;
/// The most segments of an estimate.
pub(crate) const LINE_MAX_AVERAGES: usize = 4096;
/// The most lines of a search.
pub(crate) const LINE_MAX_LINES: usize = 16;
/// The bins on each side of a bin of which its local floor takes the median.
const FLOOR_HALF: usize = 32;
/// The bins on each side of a bin that its local floor leaves out (the Hann main lobe).
const FLOOR_GUARD: usize = 2;
/// The most bins of a local floor: `2 (FLOOR_HALF - FLOOR_GUARD)`.
const FLOOR_MAX: usize = 2 * (FLOOR_HALF - FLOOR_GUARD);
/// The spread of a peak in noise, `0.36 / (K (r - 1))` bins squared, and the floor of the
/// interpolation bias, 0.015 bins.
const PRECISION_NOISE: f64 = 0.36;
const PRECISION_BIAS: f64 = 0.015;
/// The relative margin of the bound of a maximum that cannot enter a full list: far above the
/// rounding of `S[k] x_K / F`, so a skipped one ranks strictly below the last.
const PRUNE_MARGIN: f64 = 1e-9;

/// The place of the search: a range of the folded spectrum (`symbol_rate_estimate`, the floor
/// clipped to it), of a linear profile with the range of its floor (`cyclic_spectrum`), or of
/// the circular spectrum (`carrier_estimate`, the floor and the neighbours modulo `N`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Search {
    /// The bins `lo ..= hi` of the folded spectrum, `lo >= 3`, `hi <= N / 2 - 2`.
    Folded { lo: usize, hi: usize },
    /// The bins `lo ..= hi` of a linear profile, the floor clipped to `flo ..= fhi`.
    Linear {
        lo: usize,
        hi: usize,
        flo: usize,
        fhi: usize,
    },
    /// Every bin of the circular spectrum.
    Circular,
    /// The bins of the signed index `-k ..= k` of the circular spectrum, `k < N / 2`.
    Around { k: usize },
}

/// A local maximum of the search: its bin, its strength `r` over the local floor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Peak {
    pub(crate) bin: usize,
    pub(crate) r: f64,
}

/// The ranked local maxima of a search, at most [`LINE_MAX_LINES`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Peaks {
    list: [Peak; LINE_MAX_LINES],
    len: usize,
}

impl Peaks {
    const EMPTY: Peaks = Peaks {
        list: [Peak { bin: 0, r: 0.0 }; LINE_MAX_LINES],
        len: 0,
    };

    /// The kept maxima by rank.
    pub(crate) fn as_slice(&self) -> &[Peak] {
        self.list.get(..self.len).unwrap_or_default()
    }

    /// The strength of the last kept maximum when the list holds `cap` of them.
    fn full(&self, cap: usize) -> Option<f64> {
        if self.len < cap {
            return None;
        }
        self.as_slice().last().map(|p| p.r)
    }

    /// Whether `a` ranks above `b`: the larger strength, equal the lower bin.
    fn above(a: &Peak, b: &Peak) -> bool {
        a.r > b.r || (a.r == b.r && a.bin < b.bin)
    }

    /// Takes the maximum `p` into the ranked list of at most `cap` entries: dropped when a kept
    /// one within two bins ranks above it, else the kept ones within two bins that rank below it
    /// leave and it enters at its rank when there is room or it ranks above the last.
    fn offer(&mut self, p: Peak, cap: usize, dist: impl Fn(usize, usize) -> usize) {
        let near = |q: &Peak| dist(q.bin, p.bin) <= FLOOR_GUARD;
        if self
            .as_slice()
            .iter()
            .any(|q| near(q) && Self::above(q, &p))
        {
            return;
        }
        let mut kept = 0;
        for i in 0..self.len {
            if let Some(&q) = self.list.get(i)
                && !near(&q)
                && let Some(slot) = self.list.get_mut(kept)
            {
                *slot = q;
                kept += 1;
            }
        }
        self.len = kept;
        let at = self
            .as_slice()
            .iter()
            .position(|q| Self::above(&p, q))
            .unwrap_or(self.len);
        if at >= cap {
            return;
        }
        let end = (self.len + 1).min(cap);
        if let Some(tail) = self.list.get_mut(at..end) {
            tail.rotate_right(1);
            if let Some(first) = tail.first_mut() {
                *first = p;
            }
        }
        self.len = end;
    }
}

/// The FFT buffers and the averaged periodogram of the segments of an estimate, all in the
/// block's storage.
pub(crate) struct LineEngine<S: Storage> {
    n: usize,
    plan: FftPlan<C32, S::Buf<C32>>,
    /// The FFT buffer: the kind writes the windowed transform of a segment here.
    pub(crate) work: S::Buf<C32>,
    /// The power of the bins of the last segment, then the spectrum of the estimate; free for
    /// the kind between the transforms.
    pub(crate) pw: S::Buf<f32>,
    acc: S::Buf<f32>,
    /// The periodic Hann window.
    pub(crate) window: S::Buf<f32>,
    /// The median of a gamma variable of order `K` and mean 1, and `K`.
    x_k: f64,
    k: f64,
    /// The segments added and the segments not finite of the current estimate.
    pub(crate) used: u32,
    pub(crate) bad: u32,
}

impl<S: Storage> LineEngine<S> {
    /// The engine for segments of `n` samples (a power of two, 64 to 65536) and a floor of the
    /// gamma order `k`.
    pub(crate) fn new(n: usize, k: u32, storage: &mut S) -> Result<Self> {
        let work = storage.alloc::<C32>(n)?;
        let pw = storage.alloc::<f32>(n)?;
        let acc = storage.alloc::<f32>(n)?;
        let mut window = storage.alloc::<f32>(n)?;
        hann(window.as_mut(), Symmetry::Periodic)?;
        let plan = FftPlan::new(n, storage.alloc::<C32>(n / 2)?)?;
        Ok(Self {
            n,
            plan,
            work,
            pw,
            acc,
            window,
            x_k: noise_model(k, 0.5).0,
            k: f64::from(k),
            used: 0,
            bad: 0,
        })
    }

    /// The storage of [`LineEngine::new`].
    pub(crate) fn plan(n: usize, plan: &mut Plan) -> Result<()> {
        plan.add::<C32>(n)?;
        plan.add::<f32>(n)?;
        plan.add::<f32>(n)?;
        plan.add::<f32>(n)?;
        plan.add::<C32>(n / 2)?;
        Ok(())
    }

    /// Sets the gamma order `k` of the floor (for an engine whose segments per estimate vary).
    pub(crate) fn set_order(&mut self, k: u32) {
        self.x_k = noise_model(k, 0.5).0;
        self.k = f64::from(k);
    }

    /// The segment length `N`.
    pub(crate) fn len(&self) -> usize {
        self.n
    }

    /// Clears the periodogram and the counts of the estimate.
    pub(crate) fn clear(&mut self) {
        self.acc.as_mut().fill(0.0);
        self.used = 0;
        self.bad = 0;
    }

    /// Transforms the segment in `work` in place and adds its power to the periodogram.
    pub(crate) fn add_segment(&mut self) -> Result<()> {
        Sdrk.fft(
            &self.plan,
            self.work.as_mut(),
            Direction::Forward,
            Scaling::Default,
        )?;
        <Sdrk as MagSq<C32>>::mag_sq(&Sdrk, self.work.as_ref(), self.pw.as_mut())?;
        for (a, &p) in self.acc.as_mut().iter_mut().zip(self.pw.as_ref()) {
            *a += p;
        }
        self.used += 1;
        Ok(())
    }

    /// Ends the estimate: the spectrum `S[k] = acc[k] / used` into `pw`, folded over the sign
    /// (`S[k] + S[N - k]` at `k = 1 .. N / 2 - 1`) where `fold`, and the periodogram cleared for
    /// the next estimate. Nothing with `used = 0`.
    pub(crate) fn spectrum(&mut self, fold: bool) {
        #[allow(
            clippy::cast_precision_loss,
            reason = "at most 4096 segments, exact in f32"
        )]
        let used = self.used as f32;
        if self.used > 0 {
            let acc = self.acc.as_ref();
            let pw = self.pw.as_mut();
            if fold {
                let half = self.n / 2;
                for (k, s) in pw.iter_mut().enumerate().take(half).skip(1) {
                    let a = acc.get(k).copied().unwrap_or(0.0);
                    let b = acc.get(self.n - k).copied().unwrap_or(0.0);
                    *s = a / used + b / used;
                }
            } else {
                for (s, &a) in pw.iter_mut().zip(acc) {
                    *s = a / used;
                }
            }
        }
        self.acc.as_mut().fill(0.0);
    }

    /// The value of rank `rank` (from 0, ascending) of the spectrum in `pw`, by a selection in
    /// the periodogram buffer as scratch (free after [`Self::spectrum`], cleared again); 0 for a
    /// rank outside.
    pub(crate) fn rank_value(&mut self, rank: usize) -> f32 {
        let scratch = self.acc.as_mut();
        scratch.copy_from_slice(self.pw.as_ref());
        let v = if rank < scratch.len() {
            let (_, v, _) = scratch.select_nth_unstable_by(rank, f32::total_cmp);
            *v
        } else {
            0.0
        };
        scratch.fill(0.0);
        v
    }

    /// The `m` bins of the spectrum in `pw` from the signed bin `first` up (wrapped modulo
    /// `N`), copied in that order into the periodogram buffer (free after [`Self::spectrum`]);
    /// [`Self::clear_range`] clears it again.
    pub(crate) fn range(&mut self, first: i64, m: usize) -> &[f32] {
        let n = self.n;
        let pw = self.pw.as_ref();
        let out = self.acc.as_mut();
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "rem_euclid of N is in 0 .. N"
        )]
        let start = first.rem_euclid(n as i64) as usize;
        let m = m.min(n);
        let a = (n - start).min(m);
        if let (Some(d), Some(s)) = (out.get_mut(..a), pw.get(start..start + a)) {
            d.copy_from_slice(s);
        }
        if let (Some(d), Some(s)) = (out.get_mut(a..m), pw.get(..m - a)) {
            d.copy_from_slice(s);
        }
        out.get(..m).unwrap_or_default()
    }

    /// Clears the periodogram buffer after [`Self::range`].
    pub(crate) fn clear_range(&mut self) {
        self.acc.as_mut().fill(0.0);
    }

    /// The spectrum of the estimate (in `pw` after [`Self::spectrum`]) as a profile with the
    /// gamma model of the engine.
    pub(crate) fn profile(&self) -> Profile<'_, Gamma> {
        Profile {
            s: self.pw.as_ref(),
            model: Gamma(self.x_k),
        }
    }

    /// The ranked local maxima of the spectrum in the search range, at most `cap` (see
    /// [`Profile::search`]).
    pub(crate) fn search(&self, search: Search, cap: usize) -> Peaks {
        self.profile().search(search, cap)
    }

    /// The offset of the line at bin `k` in bins (see [`Profile::refine`]).
    pub(crate) fn refine(&self, k: usize, search: Search) -> f64 {
        self.profile().refine(k, search)
    }

    /// The precision of a line of strength `r` in bins: `sqrt(0.36 / (K (r - 1)) + 0.015^2)`;
    /// `None` unless `r > 1` and it is at most one bin.
    pub(crate) fn precision_bins(&self, r: f64) -> Option<f64> {
        if r <= 1.0 {
            return None;
        }
        let p =
            libm::sqrt(PRECISION_NOISE / (self.k * (r - 1.0)) + PRECISION_BIAS * PRECISION_BIAS);
        (p <= 1.0).then_some(p)
    }
}

/// The gamma model of the noise of a profile: per bin the median `x_K` of a gamma variable of
/// mean 1 whose order `K` the noise of that bin has, and which bins the search and the floors
/// take.
pub(crate) trait Model {
    /// The median `x_K` of the gamma model of bin `k`.
    fn x_k(&self, k: usize) -> f64;
    /// Whether bin `k` is searched for a maximum.
    fn searched(&self, _k: usize) -> bool {
        true
    }
    /// Whether bin `k` enters the local floors.
    fn in_floor(&self, _k: usize) -> bool {
        true
    }
    /// Whether a maximum of strength `r` at bin `k` enters the ranked list.
    fn accept(&self, _k: usize, _r: f64) -> bool {
        true
    }
}

/// The model of a profile whose every bin has the same gamma order: its median `x_K`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Gamma(pub(crate) f64);

impl Model for Gamma {
    fn x_k(&self, _k: usize) -> f64 {
        self.0
    }
}

/// A profile of non-negative values (a spectrum, the power of a lag or of a cyclic frequency)
/// with the model of its noise: the floor, the search and the refinement of the line engine.
pub(crate) struct Profile<'a, M: Model> {
    /// The values; 0 outside.
    pub(crate) s: &'a [f32],
    pub(crate) model: M,
}

impl<M: Model> Profile<'_, M> {
    /// The value at bin `k`; 0 outside.
    fn s(&self, k: usize) -> f32 {
        self.s.get(k).copied().unwrap_or(0.0)
    }

    /// The bin `k + d` modulo the length (a power of two).
    fn wrap(&self, k: usize, d: isize) -> usize {
        k.wrapping_add_signed(d) & (self.s.len().wrapping_sub(1))
    }

    /// The neighbours of bin `k` of the search.
    fn neighbours(&self, k: usize, search: Search) -> (f32, f32) {
        match search {
            Search::Folded { .. } | Search::Linear { .. } => {
                (self.s(k.wrapping_sub(1)), self.s(k + 1))
            }
            Search::Circular | Search::Around { .. } => {
                (self.s(self.wrap(k, -1)), self.s(self.wrap(k, 1)))
            }
        }
    }

    /// The local floor of bin `k`: the lower median of the bins `k - 32 ..= k + 32` without
    /// `k - 2 ..= k + 2` that enter the floors, clipped to the range of the floor (folded,
    /// linear) or modulo the length, over the median `x_K` of the gamma model of `k`: the mean
    /// noise power of a bin; 0 without such a bin. With `bound`, infinity where the median is at
    /// least `bound` (found by a count, without the selection).
    #[inline(never)]
    pub(crate) fn floor(&self, k: usize, search: Search, bound: Option<f64>) -> f64 {
        let mut scratch = [0u32; FLOOR_MAX];
        let mut m = 0usize;
        let mut take = |j: usize, m: &mut usize| {
            if self.model.in_floor(j)
                && let Some(slot) = scratch.get_mut(*m)
            {
                // The profile is non-negative: its bits order as its values.
                *slot = self.s(j).to_bits();
                *m += 1;
            }
        };
        let clipped = match search {
            Search::Folded { lo, hi } => Some((lo, hi)),
            Search::Linear { flo, fhi, .. } => Some((flo, fhi)),
            Search::Circular | Search::Around { .. } => None,
        };
        if let Some((lo, hi)) = clipped {
            let a = k.saturating_sub(FLOOR_HALF).max(lo);
            let b = (k + FLOOR_HALF).min(hi);
            for j in a..=b {
                if j.abs_diff(k) > FLOOR_GUARD {
                    take(j, &mut m);
                }
            }
        } else {
            #[allow(clippy::cast_possible_wrap, reason = "32")]
            let half = FLOOR_HALF as isize;
            for d in -half..=half {
                if d.unsigned_abs() > FLOOR_GUARD {
                    take(self.wrap(k, d), &mut m);
                }
            }
        }
        let Some(values) = scratch.get_mut(..m) else {
            return 0.0;
        };
        if m == 0 {
            return 0.0;
        }
        if let Some(t) = bound {
            // Fewer than `(m - 1) / 2 + 1` values below `t`: the lower median is at least `t`.
            let below = values
                .iter()
                .map(|&v| usize::from(f64::from(f32::from_bits(v)) < t))
                .sum::<usize>();
            if below <= (m - 1) / 2 {
                return f64::INFINITY;
            }
        }
        let (_, median, _) = values.select_nth_unstable((m - 1) / 2);
        f64::from(f32::from_bits(*median)) / self.model.x_k(k)
    }

    /// The ranked local maxima of the profile in the search range, at most `cap`: a searched
    /// bin above its left neighbour and not below its right one, with a floor above 0 and a
    /// finite value, that the model accepts with its strength `r = S[k] / F(k)`.
    pub(crate) fn search(&self, search: Search, cap: usize) -> Peaks {
        self.search_with(search, cap, true)
    }

    /// [`Self::search`], with `prune` false every floor by the selection.
    fn search_with(&self, search: Search, cap: usize, prune: bool) -> Peaks {
        let mut peaks = Peaks::EMPTY;
        let n = self.s.len();
        let dist = |a: usize, b: usize| match search {
            Search::Folded { .. } | Search::Linear { .. } => a.abs_diff(b),
            Search::Circular | Search::Around { .. } => {
                let d = a.abs_diff(b);
                d.min(n - d)
            }
        };
        let mut visit = |k: usize| {
            if !self.model.searched(k) {
                return;
            }
            let s = self.s(k);
            let (left, right) = self.neighbours(k, search);
            if !(s > left && s >= right && s.is_finite()) {
                return;
            }
            // With the list full, a maximum that ranks below its last changes nothing: its floor
            // is not needed when it is at least `S[k] x_K / r_last` (with a margin that keeps
            // every skipped one strictly below).
            let bound = peaks
                .full(cap)
                .filter(|_| prune)
                .map(|last| f64::from(s) * self.model.x_k(k) / last * (1.0 + PRUNE_MARGIN));
            let f = self.floor(k, search, bound);
            if f > 0.0 && f.is_finite() {
                let r = f64::from(s) / f;
                if self.model.accept(k, r) {
                    peaks.offer(Peak { bin: k, r }, cap, dist);
                }
            }
        };
        match search {
            Search::Folded { lo, hi } | Search::Linear { lo, hi, .. } => {
                (lo..=hi).for_each(&mut visit);
            }
            Search::Circular => (0..n).for_each(&mut visit),
            Search::Around { k } => {
                (n - k..n).for_each(&mut visit);
                (0..=k).for_each(&mut visit);
            }
        }
        peaks
    }

    /// The offset of the line at bin `k` in bins from the parabola through the logarithms of
    /// its three bins, clamped to ±0.5; 0 where the parabola does not open downwards.
    pub(crate) fn refine(&self, k: usize, search: Search) -> f64 {
        let (left, right) = self.neighbours(k, search);
        let a = libm::log(f64::from(left));
        let b = libm::log(f64::from(self.s(k)));
        let c = libm::log(f64::from(right));
        let den = a - 2.0 * b + c;
        if den < 0.0 && den.is_finite() {
            (0.5 * (a - c) / den).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    }
}

/// Checks `fft_size` (a power of two, 64 to 65536) and `averages` (1 to 4096).
pub(crate) fn check_segments(fft_size: usize, averages: usize) -> Result<()> {
    if !fft_size.is_power_of_two() {
        return Err(Error::InvalidParameter {
            name: "fft_size",
            reason: "the fft size must be a power of two",
        });
    }
    super::check_count("fft_size", fft_size, LINE_MIN_FFT, LINE_MAX_FFT)?;
    super::check_count("averages", averages, 1, LINE_MAX_AVERAGES)
}

/// Checks the rate of the input, at most 2^32 Hz, and gives the decimals of a frequency in a
/// record, `max(0, ceil(log10(1e5 / fs)))`.
pub(crate) fn hz_decimals(rate_hz: f64) -> Result<usize> {
    if !(rate_hz > 0.0 && rate_hz <= super::noise_floor::MAX_FRAME_RATE_HZ) {
        return Err(Error::InvalidParameter {
            name: "rate",
            reason: "the input rate must be at most 2^32 Hz",
        });
    }
    let d = libm::ceil(libm::log10(1e5 / rate_hz)).max(0.0);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "at most 5 decimals for a rate of at least 1 Hz"
    )]
    Ok(d as usize)
}

/// Checks the rate of the input, at most 2^32 Hz, which bounds the records of every estimator.
pub(crate) fn check_rate(rate: sdrk_core::Rate) -> Result<()> {
    hz_decimals(rate.as_f64()).map(|_| ())
}

/// The dB value of a strength ratio, `None` where it is not finite.
pub(crate) fn strength_db(r: f64) -> Option<f64> {
    let v = 10.0 * libm::log10(r);
    v.is_finite().then_some(v)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "unit tests on the host"
)]
mod tests {
    use super::*;

    #[test]
    fn the_ranked_list_keeps_the_strongest_apart() {
        let lin = |a: usize, b: usize| a.abs_diff(b);
        let mut p = Peaks::EMPTY;
        for (bin, r) in [
            (10, 2.0),
            (12, 3.0),
            (20, 5.0),
            (30, 1.5),
            (40, 4.0),
            (42, 4.5),
        ] {
            p.offer(Peak { bin, r }, 3, lin);
        }
        let got: [usize; 3] = core::array::from_fn(|i| p.as_slice()[i].bin);
        assert_eq!((p.as_slice().len(), got), (3, [20, 42, 12]));
        // Equal strengths: the lower bin first.
        let mut p = Peaks::EMPTY;
        p.offer(Peak { bin: 9, r: 2.0 }, 4, lin);
        p.offer(Peak { bin: 5, r: 2.0 }, 4, lin);
        assert_eq!(p.as_slice()[0].bin, 5);
        // A weaker one within two bins of a kept one is dropped.
        p.offer(Peak { bin: 7, r: 1.0 }, 4, lin);
        assert_eq!(p.as_slice().len(), 2);
    }

    #[test]
    #[allow(
        clippy::large_stack_arrays,
        reason = "the storage of a test engine on the host"
    )]
    fn the_pruned_search_finds_what_the_full_one_finds() {
        use crate::storage::ArenaStorage;
        const N: usize = 1024;
        let mut mem = [0u8; 24 * N + 64];
        let mut st = ArenaStorage::new(&mut mem);
        let e = LineEngine::new(N, 4, &mut st).unwrap();
        // Noise of exponential power with ties and lines, from a fixed sequence.
        let mut x = 0x9e37_79b9_u32;
        for (i, v) in e.pw.as_mut().iter_mut().enumerate() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = (f64::from(x >> 8) + 0.5) / 16_777_216.0;
            *v = (-libm::log(u)) as f32;
            if i % 97 == 0 {
                *v = 1.0;
            }
            if i % 131 == 7 {
                *v *= 30.0;
            }
        }
        let same = |a: &Peaks, b: &Peaks| {
            a.as_slice().len() == b.as_slice().len()
                && a.as_slice()
                    .iter()
                    .zip(b.as_slice())
                    .all(|(p, q)| p.bin == q.bin && p.r.to_bits() == q.r.to_bits())
        };
        for search in [
            Search::Folded {
                lo: 3,
                hi: N / 2 - 2,
            },
            Search::Linear {
                lo: 40,
                hi: 900,
                flo: 0,
                fhi: N - 1,
            },
            Search::Circular,
            Search::Around { k: 100 },
        ] {
            for cap in [1, 2, 4, 16] {
                let full = e.profile().search_with(search, cap, false);
                assert_eq!(full.as_slice().len(), cap);
                assert!(
                    same(&e.profile().search_with(search, cap, true), &full),
                    "{search:?} {cap}"
                );
            }
        }
    }
}
