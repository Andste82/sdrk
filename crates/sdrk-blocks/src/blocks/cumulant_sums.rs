//! The cumulant sums of `cumulants` and `modulation_estimate` (their contract stands in
//! `docs/blocks/cumulants.md`): per value `u = g x` in `f32` the sums of `u`, `u^2`,
//! `p = |u|^2`, `u^2 u^2`, `u^2 p`, `p p` and `p p p` and the count of the values whose `p^3`
//! is not finite, in eight `f32` lanes by the position of the value in its window (`i mod 8`),
//! added to `f64` every 1024 values of the window and at its end; on lanes one step at a time
//! into `f64` arrays per lane. From the sums the moments, the cumulants of the zero-mean
//! formulas and their normalised figures.

use sdrk_core::C32;

/// Lanes of the partial sums: value `i` of a window goes to lane `i % LANES`.
pub(crate) const LANES: usize = 8;
/// Values of a window after which the `f32` lanes are added to the `f64` sums.
pub(crate) const FOLD: usize = 1024;
/// The sums of a value: `u` (2), `u^2` (2), `p`, `u^2 u^2` (2), `u^2 p` (2), `p p`, `p p p`
/// and the bad count.
pub(crate) const SUMS: usize = 12;
/// The least mean power (in input units) from which the gain follows a window.
const MIN_POWER: f64 = 1e-30;

/// The sums of a window (of one lane on lanes) in `f64`, in the units of `u`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Sums {
    pub(crate) v: [f64; SUMS],
}

/// The terms of one value.
#[derive(Debug, Clone, Copy)]
struct Terms([f32; SUMS]);

/// The terms of `x` at the gain `g`.
#[inline]
fn terms(x: C32, g: f32) -> Terms {
    let (a, b) = (x.re * g, x.im * g);
    let t = a * b;
    let (c, d) = (a * a - b * b, t + t);
    let p = a * a + b * b;
    let (e, f) = (c * c - d * d, c * d + c * d);
    let pp = p * p;
    let ppp = pp * p;
    Terms([
        a,
        b,
        c,
        d,
        p,
        e,
        f,
        c * p,
        d * p,
        pp,
        ppp,
        // `ppp` is a product of squares: finite exactly when below infinity (NaN compares false).
        if ppp < f32::INFINITY { 0.0 } else { 1.0 },
    ])
}

/// The partial sums of the current group of [`FOLD`] values of a window, one per lane.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Partial([[f32; LANES]; SUMS]);

impl Partial {
    /// The values of the partial sums in the storage.
    const VALUES: usize = SUMS * LANES;

    #[inline]
    #[allow(clippy::indexing_slicing, reason = "j & 7 is below 8")]
    fn add(&mut self, j: usize, t: &Terms) {
        let j = j & (LANES - 1);
        for (lane, v) in self.0.iter_mut().zip(t.0) {
            lane[j] += v;
        }
    }

    /// The lanes from the storage (zero where it is short).
    fn load(v: &[f32]) -> Partial {
        let mut p = Partial::default();
        for (dst, src) in p.0.iter_mut().zip(v.chunks_exact(LANES)) {
            dst.copy_from_slice(src);
        }
        p
    }

    /// The lanes into the storage.
    fn store(&self, v: &mut [f32]) {
        for (dst, src) in v.chunks_exact_mut(LANES).zip(&self.0) {
            dst.copy_from_slice(src);
        }
    }

    /// Adds the lanes to `s` in lane order and clears them.
    fn fold_into(&mut self, s: &mut Sums) {
        for (sum, lane) in s.v.iter_mut().zip(&self.0) {
            *sum += lane.iter().fold(0.0f64, |a, &x| a + f64::from(x));
        }
        *self = Partial::default();
    }
}

/// Whole groups of [`LANES`] values into the lanes, held in local arrays over all groups.
#[inline]
fn groups(l: &mut Partial, x: &[C32], g: f32) {
    let mut lanes = *l;
    for grp in x.chunks_exact(LANES) {
        for (j, &v) in grp.iter().enumerate().take(LANES) {
            lanes.add(j, &terms(v, g));
        }
    }
    *l = lanes;
}

/// The sums of a stream in windows: the partial sums in the caller's storage
/// ([`StreamSums::VALUES`] `f32`) and the `f64` sums of the current window.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StreamSums {
    pub(crate) sums: Sums,
}

impl StreamSums {
    /// The `f32` values of the partial sums in the storage.
    pub(crate) const VALUES: usize = Partial::VALUES;

    /// Adds the values `x`, which lie in the current window from its value `seen` on, at the
    /// gain `g`; `partial` is the storage of the partial sums.
    pub(crate) fn add(&mut self, partial: &mut [f32], seen: usize, x: &[C32], g: f32) {
        let mut lanes = Partial::load(partial);
        let mut pos = seen;
        let mut rest = x;
        while let Some((&v, tail)) = rest.split_first() {
            let lane = pos % LANES;
            let to_fold = FOLD - pos % FOLD;
            if lane == 0 && rest.len() >= LANES && to_fold >= LANES {
                let n = LANES * (rest.len() / LANES).min(to_fold / LANES);
                let (now, later) = rest.split_at(n);
                groups(&mut lanes, now, g);
                pos += n;
                rest = later;
            } else {
                lanes.add(lane, &terms(v, g));
                pos += 1;
                rest = tail;
            }
            if pos.is_multiple_of(FOLD) {
                lanes.fold_into(&mut self.sums);
            }
        }
        lanes.store(partial);
    }

    /// Ends the window: the partial sums folded and cleared; returns the sums of the window and
    /// clears them.
    pub(crate) fn take(&mut self, partial: &mut [f32]) -> Sums {
        let mut lanes = Partial::load(partial);
        lanes.fold_into(&mut self.sums);
        lanes.store(partial);
        core::mem::take(&mut self.sums)
    }
}

/// One step of `w` lanes into the `f64` sums of the lanes (`SUMS` arrays of `w` values in
/// `sums`), each lane at its own gain: the loop runs over the lanes.
#[inline(never)]
#[allow(
    clippy::indexing_slicing,
    reason = "every slice is cut to the width first, so the bounds are those of the loop"
)]
pub(crate) fn lanes_step(x: &[C32], g: &[f32], sums: &mut [f64]) {
    let w = x.len().min(g.len());
    if sums.len() < SUMS * w {
        return;
    }
    let (s0, rest) = sums.split_at_mut(w);
    let (s1, rest) = rest.split_at_mut(w);
    let (s2, rest) = rest.split_at_mut(w);
    let (s3, rest) = rest.split_at_mut(w);
    let (s4, rest) = rest.split_at_mut(w);
    let (s5, rest) = rest.split_at_mut(w);
    let (s6, rest) = rest.split_at_mut(w);
    let (s7, rest) = rest.split_at_mut(w);
    let (s8, rest) = rest.split_at_mut(w);
    let (s9, rest) = rest.split_at_mut(w);
    let (s10, rest) = rest.split_at_mut(w);
    let s11 = &mut rest[..w];
    let (x, g) = (&x[..w], &g[..w]);
    for l in 0..w {
        let t = terms(x[l], g[l]).0;
        s0[l] += f64::from(t[0]);
        s1[l] += f64::from(t[1]);
        s2[l] += f64::from(t[2]);
        s3[l] += f64::from(t[3]);
        s4[l] += f64::from(t[4]);
        s5[l] += f64::from(t[5]);
        s6[l] += f64::from(t[6]);
        s7[l] += f64::from(t[7]);
        s8[l] += f64::from(t[8]);
        s9[l] += f64::from(t[9]);
        s10[l] += f64::from(t[10]);
        s11[l] += f64::from(t[11]);
    }
}

/// The sums of lane `l` of `w` lanes from the storage of [`lanes_step`].
pub(crate) fn lane_sums(all: &[f64], w: usize, l: usize) -> Sums {
    let mut s = Sums::default();
    for (k, v) in s.v.iter_mut().enumerate() {
        *v = all.get(k * w + l).copied().unwrap_or(f64::NAN);
    }
    s
}

/// The moments and cumulants of a window of `n` values at the gain `g` (in `f64`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Cumulants {
    /// The gain of the window.
    pub(crate) g: f64,
    /// `M10`, the mean, in the units of `u`.
    pub(crate) m10: (f64, f64),
    /// `C20 = M20`, `C21 = M21`, `C40`, `C41`, `C42` and `C63` in the units of `u`.
    pub(crate) c20: (f64, f64),
    pub(crate) c21: f64,
    pub(crate) c40: (f64, f64),
    pub(crate) c41: (f64, f64),
    pub(crate) c42: f64,
    pub(crate) c63: f64,
    /// The values whose `p^3` is not finite.
    pub(crate) bad: f64,
}

/// The normalised figures of a window with the noise `s` (in the units of `u`) removed: `None`
/// where a figure is not valid.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Normalised {
    pub(crate) c20: Option<f64>,
    pub(crate) c40: Option<f64>,
    pub(crate) c41: Option<f64>,
    pub(crate) c42: Option<f64>,
    pub(crate) c63: Option<f64>,
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

fn abs2(z: (f64, f64)) -> f64 {
    z.0 * z.0 + z.1 * z.1
}

impl Cumulants {
    /// The cumulants of the sums `s` of `n` values at the gain `g` by the zero-mean formulas of
    /// Swami and Sadler (with `M22 = conj(M20)` and `M43 = conj(M41)`).
    pub(crate) fn of(s: &Sums, n: f64, g: f64) -> Cumulants {
        let m = |k: usize| s.v.get(k).copied().unwrap_or(f64::NAN) / n;
        let m10 = (m(0), m(1));
        let m20 = (m(2), m(3));
        let m21 = m(4);
        let m40 = (m(5), m(6));
        let m41 = (m(7), m(8));
        let m42 = m(9);
        let m63 = m(10);
        let m20sq = (m20.0 * m20.0 - m20.1 * m20.1, 2.0 * m20.0 * m20.1);
        let a20 = abs2(m20);
        Cumulants {
            g,
            m10,
            c20: m20,
            c21: m21,
            c40: (m40.0 - 3.0 * m20sq.0, m40.1 - 3.0 * m20sq.1),
            c41: (m41.0 - 3.0 * m20.0 * m21, m41.1 - 3.0 * m20.1 * m21),
            c42: m42 - a20 - 2.0 * m21 * m21,
            c63: m63 - 9.0 * m21 * m42 + 12.0 * m21 * m21 * m21
                - 6.0 * (m20.0 * m41.0 + m20.1 * m41.1)
                + 18.0 * a20 * m21,
            bad: s.v.get(SUMS - 1).copied().unwrap_or(f64::NAN),
        }
    }

    /// Whether the window holds a value whose `p^3` is not finite.
    pub(crate) fn is_bad(&self) -> bool {
        !(self.bad == 0.0)
    }

    /// The mean power in input units, `C21 / g^2`.
    pub(crate) fn power(&self) -> f64 {
        self.c21 / (self.g * self.g)
    }

    /// The normalised figures with the noise `s` (in the units of `u`) removed: valid when the
    /// window has no bad value and the signal `S = C21 - s` is at least a fifth of `C21`.
    pub(crate) fn normalised(&self, s: f64) -> Normalised {
        let sig = self.c21 - s;
        if self.is_bad() || !(self.c21 > 0.0 && sig >= 0.2 * self.c21) {
            return Normalised::default();
        }
        let s2 = sig * sig;
        Normalised {
            c20: finite(libm::sqrt(abs2(self.c20)) / sig),
            c40: finite(libm::sqrt(abs2(self.c40)) / s2),
            c41: finite(libm::sqrt(abs2(self.c41)) / s2),
            c42: finite(self.c42 / s2),
            c63: finite(self.c63 / (s2 * sig)),
        }
    }

    /// The gain of the next window: `(1 / P)^(1/2)` of the mean power `P` in input units where
    /// that is finite and at least `1e-30`, 1 where it is smaller; the gain kept where it is not
    /// finite (a NaN or an infinity in the window).
    pub(crate) fn next_gain(&self) -> f64 {
        let p = self.power();
        if !p.is_finite() {
            self.g
        } else if p >= MIN_POWER {
            libm::sqrt(1.0 / p)
        } else {
            1.0
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    clippy::indexing_slicing,
    reason = "unit tests on the host"
)]
mod tests {
    extern crate std;

    use super::*;
    use std::vec::Vec;

    /// The sums of `x` added one value at a time in `f64`.
    fn direct(x: &[C32], g: f32) -> Sums {
        let mut s = Sums::default();
        for &v in x {
            for (a, t) in s.v.iter_mut().zip(terms(v, g).0) {
                *a += f64::from(t);
            }
        }
        s
    }

    #[test]
    fn the_stream_sums_do_not_depend_on_the_split() {
        let mut state = 0x1234_5678_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from(u16::try_from(state >> 16).unwrap()) / 32768.0 - 1.0
        };
        let x: Vec<C32> = (0..3001).map(|_| C32::new(next(), next())).collect();
        let whole = {
            let mut p = [0.0f32; StreamSums::VALUES];
            let mut s = StreamSums::default();
            s.add(&mut p, 0, &x, 0.7);
            s.take(&mut p)
        };
        for cut in [1, 7, 8, 1000, 1024, 1025, 2047] {
            let mut p = [0.0f32; StreamSums::VALUES];
            let mut s = StreamSums::default();
            s.add(&mut p, 0, &x[..cut], 0.7);
            s.add(&mut p, cut, &x[cut..], 0.7);
            assert_eq!(s.take(&mut p), whole, "cut {cut}");
        }
        // Against the direct sums: the same within the rounding of the lanes.
        let d = direct(&x, 0.7);
        for (a, b) in whole.v.iter().zip(d.v) {
            assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "{a} {b}");
        }
    }

    #[test]
    fn the_cumulants_of_the_constellations() {
        let h = core::f32::consts::FRAC_1_SQRT_2;
        let bpsk = [C32::new(1.0, 0.0), C32::new(-1.0, 0.0)];
        let qpsk = [
            C32::new(h, h),
            C32::new(-h, h),
            C32::new(-h, -h),
            C32::new(h, -h),
        ];
        for (pts, c42, c63, c40) in [(&bpsk[..], -2.0, 16.0, 2.0), (&qpsk[..], -1.0, 4.0, 1.0)] {
            let x: Vec<C32> = (0..4096).map(|i| pts[i % pts.len()]).collect();
            let mut p = [0.0f32; StreamSums::VALUES];
            let mut s = StreamSums::default();
            s.add(&mut p, 0, &x, 1.0);
            let c = Cumulants::of(&s.take(&mut p), 4096.0, 1.0);
            let f = c.normalised(0.0);
            assert!((f.c42.unwrap() - c42).abs() < 1e-5, "{f:?}");
            assert!((f.c63.unwrap() - c63).abs() < 1e-4, "{f:?}");
            assert!((f.c40.unwrap() - c40).abs() < 1e-5, "{f:?}");
        }
    }

    #[test]
    fn a_bad_value_is_counted_and_keeps_the_gain() {
        let mut x = [C32::new(0.5, 0.5); 64];
        x[3] = C32::new(f32::NAN, 0.0);
        x[9] = C32::new(1e7, 0.0);
        let mut p = [0.0f32; StreamSums::VALUES];
        let mut s = StreamSums::default();
        s.add(&mut p, 0, &x, 1.0);
        let c = Cumulants::of(&s.take(&mut p), 64.0, 0.5);
        assert_eq!(c.bad, 2.0);
        assert!(c.is_bad());
        assert_eq!(c.next_gain(), 0.5);
        assert_eq!(c.normalised(0.0), Normalised::default());
    }
}
