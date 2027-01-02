//! The frequency fit engine of `inst_freq_fit` and `pulse_describe` (its contract stands in
//! `docs/blocks/inst_freq_fit.md`): the series of the block sums `Y_j` of the lag products and
//! `P_j` of the powers, its frequencies `f_j = fs arg(Y_j) / (2 pi)` weighted by `P_j`, and the
//! model of the instantaneous frequency: constant, linear, a chirp train (a piecewise-linear
//! fit with one common slope), steps (the mode search of `histogram`) or a sinusoid (the
//! periodogram of the series and a weighted least-squares fit). Every sum, statistic and
//! search in `f64`.

#![allow(
    clippy::many_single_char_names,
    reason = "the names of the formulas of the specification (f, w, t, k, h, m, d, R, J)"
)]

use core::cmp::Ordering;

use sdrk_core::C32;
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_kernels::Sdrk;

use super::histogram::{self, Peak, Search};
use super::line_spectrum::gauss_offset;
use crate::error::{Error, Result};
use crate::storage::{Plan, Storage};

/// The fewest valid points of a model.
pub(crate) const FIT_MIN_POINTS: usize = 16;
/// The bins of the histogram of the steps.
const STEP_BINS: usize = 64;
/// The most modes of the steps.
const STEP_MODES: usize = 16;
/// A frequency figure beyond this magnitude cannot come from a stream of at most `2^32` Hz: it
/// is not valid (and keeps every record within its size).
pub(crate) const FIT_MAX_HZ: f64 = 8_589_934_592.0;

/// The model of the instantaneous frequency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FreqModel {
    /// The series is noise (its point spread above a tenth of the rate).
    None,
    /// A constant frequency.
    Constant,
    /// A linear sweep.
    Linear,
    /// A chirp train: segments of one common slope with jumps between them.
    Chirp,
    /// Frequency steps (FSK).
    Steps,
    /// A sinusoidal frequency modulation.
    Sinusoid,
}

impl FreqModel {
    /// The name in a record.
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Constant => "constant",
            Self::Linear => "linear",
            Self::Chirp => "chirp",
            Self::Steps => "steps",
            Self::Sinusoid => "sinusoid",
        }
    }
}

/// The result of a fit, unrounded; `None` for a figure the model does not name or that is not
/// finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Fit {
    /// The valid points `M'`.
    pub(crate) valid: usize,
    /// The power-weighted mean frequency in Hz, `fs arg(sum Y) / (2 pi)`.
    pub(crate) center: Option<f64>,
    /// The spread of one point, `sigma_n`, in Hz.
    pub(crate) noise: Option<f64>,
    pub(crate) model: FreqModel,
    pub(crate) resid: Option<f64>,
    pub(crate) slope: Option<f64>,
    pub(crate) span: Option<f64>,
    pub(crate) product: Option<f64>,
    pub(crate) modf: Option<f64>,
    pub(crate) dev: Option<f64>,
    pub(crate) levels: Option<u32>,
    pub(crate) spacing: Option<f64>,
    pub(crate) jumps: Option<u32>,
}

impl Fit {
    const EMPTY: Fit = Fit {
        valid: 0,
        center: None,
        noise: None,
        model: FreqModel::None,
        resid: None,
        slope: None,
        span: None,
        product: None,
        modf: None,
        dev: None,
        levels: None,
        spacing: None,
        jumps: None,
    };
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// A frequency figure within [`FIT_MAX_HZ`].
fn freq(v: f64) -> Option<f64> {
    finite(v).filter(|v| v.abs() <= FIT_MAX_HZ)
}

/// The order statistic of rank `floor(q (n - 1))` of `v` (reordered), NaN for an empty slice.
pub(crate) fn quantile(v: &mut [f64], q: f64) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let r = (libm::floor(q * (n - 1) as f64) as usize).min(n - 1);
    let (_, k, _) = v.select_nth_unstable_by(r, f64::total_cmp);
    *k
}

/// The sums of a segment of the series: its weight, the weighted means of `t` and `f`, the
/// centred sums `Stt`, `Stf`.
#[derive(Debug, Clone, Copy, Default)]
struct Seg {
    w: f64,
    tb: f64,
    fb: f64,
    stt: f64,
    stf: f64,
}

/// The series of the valid points: the frequencies, the point numbers `j` and the weights; the
/// time of a point is `t_j = (j D + (D - 1) / 2) / fs`.
struct Series<'a> {
    f: &'a [f64],
    j: &'a [f64],
    w: &'a [f64],
    d: f64,
    fs: f64,
}

impl Series<'_> {
    fn len(&self) -> usize {
        self.f.len()
    }

    fn at(&self, i: usize) -> (f64, f64, f64) {
        let j = self.j.get(i).copied().unwrap_or(0.0);
        (
            self.f.get(i).copied().unwrap_or(0.0),
            (j * self.d + (self.d - 1.0) / 2.0) / self.fs,
            self.w.get(i).copied().unwrap_or(0.0),
        )
    }

    /// The sums of the points `s .. e`.
    fn seg(&self, s: usize, e: usize) -> Seg {
        let (mut w, mut wt, mut wf) = (0.0, 0.0, 0.0);
        for i in s..e {
            let (f, t, wi) = self.at(i);
            w += wi;
            wt += wi * t;
            wf += wi * f;
        }
        let (tb, fb) = (wt / w, wf / w);
        let (mut stt, mut stf) = (0.0, 0.0);
        for i in s..e {
            let (f, t, wi) = self.at(i);
            stt += wi * (t - tb) * (t - tb);
            stf += wi * (t - tb) * (f - fb);
        }
        Seg {
            w,
            tb,
            fb,
            stt,
            stf,
        }
    }

    /// Calls `each` with the kept segments (runs of at least 3 points without a jump inside) of
    /// the slope `k`: a jump lies between `i` and `i + 1` where `|f[i + 1] - f[i] - k h| > tj`.
    fn segments(&self, kh: f64, tj: f64, mut each: impl FnMut(usize, usize)) {
        let n = self.len();
        let mut s = 0usize;
        for i in 0..n {
            let end = i + 1 == n || {
                let (a, b) = (self.at(i).0, self.at(i + 1).0);
                (b - a - kh).abs() > tj
            };
            if end {
                if i + 1 - s >= 3 {
                    each(s, i + 1);
                }
                s = i + 1;
            }
        }
    }

    /// The common slope of the kept segments of the slope `k`.
    fn slope(&self, kh: f64, tj: f64) -> f64 {
        let (mut stt, mut stf) = (0.0, 0.0);
        self.segments(kh, tj, |s, e| {
            let g = self.seg(s, e);
            stt += g.stt;
            stf += g.stf;
        });
        if stt > 0.0 { stf / stt } else { 0.0 }
    }
}

/// The working buffers of the fit, all in the block's storage: the series (the real and
/// imaginary parts of `Y_j`, `P_j`), a scratch of `Nf / 2` values, the FFT buffer, the
/// periodogram, the twiddles of the largest `Nf` and, where the series length varies, those of
/// a smaller one.
pub(crate) struct FitEngine<S: Storage> {
    max_points: usize,
    nf_max: usize,
    /// The real parts of `Y_j`; the engine writes the frequencies of the valid points here.
    pub(crate) yre: S::Buf<f64>,
    /// The imaginary parts of `Y_j`; the engine writes the point numbers of the valid points
    /// here, then the sines of the sinusoid.
    pub(crate) yim: S::Buf<f64>,
    /// The powers `P_j`; the engine writes the weights of the valid points here.
    pub(crate) pw: S::Buf<f64>,
    scratch: S::Buf<f64>,
    work: S::Buf<C32>,
    spec: S::Buf<f32>,
    plan: FftPlan<C32, S::Buf<C32>>,
    sub: S::Buf<C32>,
}

/// `Nf = 2^ceil(log2(2 M))`, at least 16.
pub(crate) fn nf_of(points: usize) -> usize {
    (2 * points).next_power_of_two().max(16)
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("freq_fit"))
}

impl<S: Storage> FitEngine<S> {
    /// The engine for series of at most `max_points` points (16 to 4096); `variable` when the
    /// length of the series varies (the twiddles of a smaller `Nf` are then kept too).
    pub(crate) fn new(max_points: usize, variable: bool, storage: &mut S) -> Result<Self> {
        let nf = nf_of(max_points);
        Ok(Self {
            max_points,
            nf_max: nf,
            yre: storage.alloc::<f64>(max_points)?,
            yim: storage.alloc::<f64>(max_points)?,
            pw: storage.alloc::<f64>(max_points)?,
            scratch: storage.alloc::<f64>(nf / 2)?,
            work: storage.alloc::<C32>(nf)?,
            spec: storage.alloc::<f32>(nf)?,
            plan: FftPlan::new(nf, storage.alloc::<C32>(nf / 2)?)?,
            sub: storage.alloc::<C32>(if variable { nf / 4 } else { 0 })?,
        })
    }

    /// The storage of [`FitEngine::new`].
    pub(crate) fn plan(max_points: usize, variable: bool, plan: &mut Plan) -> Result<()> {
        let nf = nf_of(max_points);
        plan.add::<f64>(max_points)?;
        plan.add::<f64>(max_points)?;
        plan.add::<f64>(max_points)?;
        plan.add::<f64>(nf / 2)?;
        plan.add::<C32>(nf)?;
        plan.add::<f32>(nf)?;
        plan.add::<C32>(nf / 2)?;
        plan.add::<C32>(if variable { nf / 4 } else { 0 })?;
        Ok(())
    }

    /// Fits the series of the first `m` points (blocks of `d` samples at the rate `fs`); `rest`
    /// the lag sum of samples after them that are no point (it enters `center` only). The
    /// series buffers are overwritten.
    #[inline(never)]
    pub(crate) fn run(&mut self, m: usize, d: usize, fs: f64, rest: [f64; 2]) -> Result<Fit> {
        let m = m.min(self.max_points);
        let (mut sy, valid) = self.compact(m, fs);
        sy[0] += rest[0];
        sy[1] += rest[1];
        let mut fit = Fit::EMPTY;
        fit.valid = valid;
        fit.center = freq(fs * libm::atan2(sy[1], sy[0]) / core::f64::consts::TAU);
        if valid < FIT_MIN_POINTS {
            return Ok(fit);
        }
        let h = d as f64 / fs;
        let noise = self.noise(valid);
        fit.noise = freq(noise);
        let (range, fbar, std, wsum) = self.spread(valid);
        // The piecewise-linear fit with a common slope, two passes.
        let k0 = self.median_step(valid) / h;
        let tj = (6.0 * core::f64::consts::SQRT_2 * noise)
            .max(0.02 * range)
            .max(1e-6 * fs);
        let k = {
            let s = self.series(valid, d, fs)?;
            let k1 = s.slope(k0 * h, tj);
            s.slope(k1 * h, tj)
        };
        let pl = self.piecewise(valid, d, fs, k, tj)?;
        let sin = self.sinusoid(m, valid, d, fs, fbar, wsum)?;
        // The levels are the modes; rule 5 needs them apart by the spread of six points, at
        // least by the floor of the jump threshold: the rounding of a clean tone is no step
        // (B-inst_freq_fit-2).
        let steps = self.steps(valid, (6.0 * noise).max(1e-6 * fs))?;
        let sigma_k = pl.r / libm::sqrt(pl.stt / pl.wbar);
        let slope_sig = k.abs() > 5.0 * sigma_k;
        // Noise, or a spread that is not finite.
        let model = if !matches!(
            noise.partial_cmp(&(0.1 * fs)),
            Some(Ordering::Less | Ordering::Equal)
        ) {
            FreqModel::None
        } else if pl.jumps >= 1 {
            let within = k.abs() * m as f64 * h / f64::from(pl.jumps + 1);
            if slope_sig && within >= 0.25 * pl.med_abs_drop {
                FreqModel::Chirp
            } else {
                FreqModel::Steps
            }
        } else if sin.strength >= 100.0
            && sin.r * sin.r - noise * noise < 0.25 * (pl.r * pl.r - noise * noise)
        {
            FreqModel::Sinusoid
        } else if slope_sig {
            FreqModel::Linear
        } else if steps.levels >= 2 && steps.apart {
            FreqModel::Steps
        } else {
            FreqModel::Constant
        };
        fit.model = model;
        if model == FreqModel::None {
            return Ok(fit);
        }
        fit.jumps = Some(pl.jumps);
        match model {
            FreqModel::Constant => fit.resid = freq(std),
            FreqModel::Linear => {
                fit.resid = freq(pl.r);
                fit.slope = finite(k);
            }
            FreqModel::Chirp => {
                fit.resid = freq(pl.r);
                fit.slope = finite(k);
                fit.span = freq(pl.span);
                fit.product = finite(pl.span * pl.span / k.abs());
            }
            FreqModel::Steps => {
                fit.resid = freq(pl.r);
                fit.levels = Some(steps.levels);
                fit.spacing = steps.spacing.and_then(freq);
            }
            FreqModel::Sinusoid => {
                fit.resid = freq(sin.r);
                fit.modf = freq(sin.modf);
                fit.dev = freq(sin.dev);
            }
            FreqModel::None => {}
        }
        Ok(fit)
    }

    /// The frequencies of the points, the valid ones (a finite power that is not 0) moved to
    /// the front with their point numbers and weights; returns `sum Y` and the valid count.
    fn compact(&mut self, m: usize, fs: f64) -> ([f64; 2], usize) {
        let scale = fs / core::f64::consts::TAU;
        let mut sy = [0.0f64; 2];
        let mut valid = 0usize;
        for j in 0..m {
            let (Some(&re), Some(&im), Some(&p)) = (
                self.yre.as_ref().get(j),
                self.yim.as_ref().get(j),
                self.pw.as_ref().get(j),
            ) else {
                break;
            };
            if !(p.is_finite() && p != 0.0) {
                continue;
            }
            sy[0] += re;
            sy[1] += im;
            let f = scale * libm::atan2(im, re);
            if let (Some(a), Some(b), Some(c)) = (
                self.yre.as_mut().get_mut(valid),
                self.yim.as_mut().get_mut(valid),
                self.pw.as_mut().get_mut(valid),
            ) {
                *a = f;
                *b = j as f64;
                *c = p;
            }
            valid += 1;
        }
        (sy, valid)
    }

    /// The valid series.
    fn series(&self, valid: usize, d: usize, fs: f64) -> Result<Series<'_>> {
        Ok(Series {
            f: self.yre.as_ref().get(..valid).ok_or_else(internal)?,
            j: self.yim.as_ref().get(..valid).ok_or_else(internal)?,
            w: self.pw.as_ref().get(..valid).ok_or_else(internal)?,
            d: d as f64,
            fs,
        })
    }

    /// `sigma_n = 1.4826 median |f[i + 1] - 2 f[i] + f[i - 1]| / sqrt(6)`.
    fn noise(&mut self, valid: usize) -> f64 {
        let f = self.yre.as_ref();
        let s = self.scratch.as_mut();
        let mut n = 0usize;
        for (d, w) in s.iter_mut().zip(f.windows(3).take(valid.saturating_sub(2))) {
            if let [a, b, c] = *w {
                *d = (c - 2.0 * b + a).abs();
                n += 1;
            }
        }
        1.4826 * quantile(s.get_mut(..n).unwrap_or_default(), 0.5) / libm::sqrt(6.0)
    }

    /// `R = q(0.99) - q(0.01)`, the weighted mean and standard deviation and the weight sum.
    fn spread(&mut self, valid: usize) -> (f64, f64, f64, f64) {
        let f = self.yre.as_ref().get(..valid).unwrap_or_default();
        let w = self.pw.as_ref().get(..valid).unwrap_or_default();
        let s = self.scratch.as_mut().get_mut(..valid).unwrap_or_default();
        s.copy_from_slice(f);
        let hi = quantile(s, 0.99);
        let lo = quantile(s, 0.01);
        let wsum: f64 = w.iter().sum();
        let fbar = f.iter().zip(w).map(|(f, w)| w * f).sum::<f64>() / wsum;
        let var = f
            .iter()
            .zip(w)
            .map(|(f, w)| w * (f - fbar) * (f - fbar))
            .sum::<f64>()
            / wsum;
        (hi - lo, fbar, libm::sqrt(var), wsum)
    }

    /// The median step `f[i + 1] - f[i]`.
    fn median_step(&mut self, valid: usize) -> f64 {
        let f = self.yre.as_ref();
        let s = self.scratch.as_mut();
        let mut n = 0usize;
        for (d, w) in s.iter_mut().zip(f.windows(2).take(valid.saturating_sub(1))) {
            if let [a, b] = *w {
                *d = b - a;
                n += 1;
            }
        }
        quantile(s.get_mut(..n).unwrap_or_default(), 0.5)
    }

    /// The figures of the piecewise-linear fit of the slope `k`: the residual, `Stt`, the mean
    /// weight of the kept points, the jumps `J`, the span and the median absolute drop.
    fn piecewise(&mut self, valid: usize, d: usize, fs: f64, k: f64, tj: f64) -> Result<Pl> {
        let h = d as f64 / fs;
        let (mut stt, mut res, mut wk, mut nk) = (0.0, 0.0, 0.0, 0usize);
        let mut kept = 0usize;
        // The intercepts of the kept segments into the scratch.
        let rest = self.scratch.as_mut();
        {
            let s = Series {
                f: self.yre.as_ref().get(..valid).ok_or_else(internal)?,
                j: self.yim.as_ref().get(..valid).ok_or_else(internal)?,
                w: self.pw.as_ref().get(..valid).ok_or_else(internal)?,
                d: d as f64,
                fs,
            };
            s.segments(k * h, tj, |a, e| {
                let g = s.seg(a, e);
                stt += g.stt;
                wk += g.w;
                nk += e - a;
                for i in a..e {
                    let (f, t, w) = s.at(i);
                    let r = f - g.fb - k * (t - g.tb);
                    res += w * r * r;
                }
                if let Some(slot) = rest.get_mut(kept) {
                    *slot = g.fb - k * g.tb;
                }
                kept += 1;
            });
        }
        let jumps = kept.saturating_sub(1);
        // The drops `Delta_s = b_s - b_(s + 1)` in place, then sign(k) Delta_s behind them.
        let (drops, signed) = rest.split_at_mut(jumps.min(rest.len()));
        for s in 0..drops.len() {
            let next = drops
                .get(s + 1)
                .copied()
                .or_else(|| signed.first().copied());
            if let (Some(a), Some(b)) = (drops.get_mut(s), next) {
                *a -= b;
            }
        }
        let sign = if k > 0.0 {
            1.0
        } else if k < 0.0 {
            -1.0
        } else {
            0.0
        };
        let mut nd = 0usize;
        let mut top = f64::NEG_INFINITY;
        for (dst, &v) in signed.iter_mut().zip(drops.iter()) {
            *dst = sign * v;
            top = top.max(sign * v);
            nd += 1;
        }
        let mut na = 0usize;
        let signed = signed.get_mut(..nd).unwrap_or_default();
        for i in 0..nd {
            if let Some(&v) = signed.get(i)
                && v >= 0.5 * top
                && let Some(slot) = signed.get_mut(na)
            {
                *slot = v;
                na += 1;
            }
        }
        let span = if jumps >= 1 {
            quantile(signed.get_mut(..na).unwrap_or_default(), 0.5)
        } else {
            f64::NAN
        };
        for v in drops.iter_mut() {
            *v = v.abs();
        }
        let med_abs_drop = quantile(drops, 0.5);
        Ok(Pl {
            r: libm::sqrt(res / wk),
            stt,
            wbar: wk / nk as f64,
            jumps: u32::try_from(jumps).unwrap_or(u32::MAX),
            span,
            med_abs_drop,
        })
    }

    /// The sinusoid: the periodogram of the weighted deviations, its peak by Gaussian
    /// interpolation and the weighted least squares of `c + a cos + b sin` at that frequency.
    #[allow(
        clippy::too_many_arguments,
        clippy::large_stack_frames,
        reason = "the figures of the series; clippy counts the temporary of every `?` separately, the real frame is small"
    )]
    fn sinusoid(
        &mut self,
        m: usize,
        valid: usize,
        d: usize,
        fs: f64,
        fbar: f64,
        wsum: f64,
    ) -> Result<Sin> {
        let nf = nf_of(m);
        let h = d as f64 / fs;
        let wbar = wsum / valid as f64;
        let work = self.work.as_mut().get_mut(..nf).ok_or_else(internal)?;
        work.fill(C32::default());
        let f = self.yre.as_ref().get(..valid).ok_or_else(internal)?;
        let w = self.pw.as_ref().get(..valid).ok_or_else(internal)?;
        let j = self.yim.as_ref().get(..valid).ok_or_else(internal)?;
        for ((&f, &w), &j) in f.iter().zip(w).zip(j) {
            if let Some(slot) = work.get_mut(j as usize) {
                *slot = C32::new(((f - fbar) * w / wbar) as f32, 0.0);
            }
        }
        if nf == self.nf_max {
            Sdrk.fft(&self.plan, work, Direction::Forward, Scaling::Default)?;
        } else {
            // The twiddles of `Nf` are every `Nf_max / Nf`-th of the largest plan.
            let stride = self.nf_max / nf;
            let sub = self.sub.as_mut().get_mut(..nf / 2).ok_or_else(internal)?;
            for (d, s) in sub
                .iter_mut()
                .zip(self.plan.twiddles().iter().step_by(stride))
            {
                *d = *s;
            }
            let plan = FftPlan::from_twiddles(nf, &*sub)?;
            Sdrk.fft(&plan, work, Direction::Forward, Scaling::Default)?;
        }
        let spec = self.spec.as_mut().get_mut(..nf).ok_or_else(internal)?;
        <Sdrk as MagSq<C32>>::mag_sq(&Sdrk, work, spec)?;
        let at = |k: usize| f64::from(spec.get(k).copied().unwrap_or(0.0));
        let mut kk = 1usize;
        for k in 2..nf / 2 {
            if at(k) > at(kk) {
                kk = k;
            }
        }
        let delta = gauss_offset(at(kk - 1), at(kk), at(kk + 1));
        let modf = (kk as f64 + delta) / (nf as f64 * h);
        let s = self
            .scratch
            .as_mut()
            .get_mut(..nf / 2)
            .ok_or_else(internal)?;
        for (k, v) in s.iter_mut().enumerate() {
            *v = at(k + 1);
        }
        let strength = at(kk) / quantile(s, 0.5);
        // The weighted least squares: the cosines into the scratch, the sines over the point
        // numbers.
        let half = (d as f64 - 1.0) / 2.0;
        let om = core::f64::consts::TAU * modf;
        let cs = self
            .scratch
            .as_mut()
            .get_mut(..valid)
            .ok_or_else(internal)?;
        let sn = self.yim.as_mut().get_mut(..valid).ok_or_else(internal)?;
        let mut a = [[0.0f64; 4]; 3];
        for ((c, s), (&f, &w)) in cs.iter_mut().zip(sn.iter_mut()).zip(f.iter().zip(w)) {
            let t = (*s * d as f64 + half) / fs;
            let (cv, sv) = (libm::cos(om * t), libm::sin(om * t));
            *c = cv;
            *s = sv;
            let row = [1.0, cv, sv];
            for (r, &x) in a.iter_mut().zip(&row) {
                for (e, &y) in r.iter_mut().zip(row.iter().chain(core::iter::once(&f))) {
                    *e += w * x * y;
                }
            }
        }
        let Some([c0, ca, cb]) = solve3(a) else {
            return Ok(Sin {
                modf,
                strength,
                r: f64::NAN,
                dev: f64::NAN,
            });
        };
        let mut res = 0.0;
        for ((&c, &s), (&f, &w)) in cs.iter().zip(sn.iter()).zip(f.iter().zip(w)) {
            let e = f - c0 - ca * c - cb * s;
            res += w * e * e;
        }
        let x = core::f64::consts::PI * modf * h;
        let sinc = if x == 0.0 { 1.0 } else { libm::sin(x) / x };
        Ok(Sin {
            modf,
            strength,
            r: libm::sqrt(res / wsum),
            dev: libm::hypot(ca, cb) / sinc,
        })
    }

    /// The steps: the modes of the histogram of the frequencies in 64 bins; the levels and
    /// their spacing.
    fn steps(&mut self, valid: usize, apart: f64) -> Result<Steps> {
        let f = self.yre.as_ref().get(..valid).ok_or_else(internal)?;
        let s = self
            .scratch
            .as_mut()
            .get_mut(..valid)
            .ok_or_else(internal)?;
        s.copy_from_slice(f);
        let hi = quantile(s, 0.995);
        let lo = quantile(s, 0.005);
        let rr = hi - lo;
        let (lo, hi) = (lo - 0.1 * rr, hi + 0.1 * rr);
        Ok(step_levels(f, lo, hi, apart))
    }
}

/// The modes of the steps.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Steps {
    /// The modes (at least 1).
    levels: u32,
    /// The mean distance of neighbouring centres when their standard deviation is at most a
    /// tenth of it.
    spacing: Option<f64>,
    /// Whether every distance of neighbouring centres is at least `apart`.
    apart: bool,
}

/// The modes of the histogram of `f` over `[lo, hi)` in 64 bins (smoothed once, `min_height`
/// 0.05, `min_prominence` 0.25, the mode search of `histogram`).
#[inline(never)]
fn step_levels(f: &[f64], lo: f64, hi: f64, apart: f64) -> Steps {
    let one = Steps {
        levels: 1,
        spacing: None,
        apart: false,
    };
    if hi.partial_cmp(&lo) != Some(Ordering::Greater) {
        return one;
    }
    let mut h = [0.0f32; STEP_BINS];
    let k = STEP_BINS as f64 / (hi - lo);
    for &v in f {
        let b = libm::floor((v - lo) * k);
        if b >= 0.0
            && b < STEP_BINS as f64
            && let Some(c) = h.get_mut(b as usize)
        {
            *c += 1.0;
        }
    }
    let mut s = [0.0f32; STEP_BINS];
    histogram::smooth(&h, &mut s, 1);
    let mut scratch = [0u32; 2 * STEP_BINS];
    let mut peaks = [Peak::default(); STEP_MODES];
    let p = Search {
        min_height: 0.05,
        min_prominence: 0.25,
        max_modes: STEP_MODES,
    };
    let found = histogram::search(&s, &mut scratch, p, &mut peaks);
    let total: f64 = h.iter().map(|&v| f64::from(v)).sum();
    let w = (hi - lo) / STEP_BINS as f64;
    let x = |b: usize| lo + (b as f64 + 0.5) * w;
    let mut centres = [0.0f64; STEP_MODES];
    let mut n = 0usize;
    for pk in peaks.iter().take(found) {
        if let Some(c) = histogram::mode_figures(&s, &h, pk, total, w, x).center
            && let Some(slot) = centres.get_mut(n)
        {
            *slot = c;
            n += 1;
        }
    }
    let centres = centres.get_mut(..n).unwrap_or_default();
    centres.sort_unstable_by(f64::total_cmp);
    if n < 2 {
        return one;
    }
    let dist = |i: usize| {
        centres.get(i + 1).copied().unwrap_or(0.0) - centres.get(i).copied().unwrap_or(0.0)
    };
    let apart = (0..n - 1).all(|i| dist(i) >= apart);
    let mean = (0..n - 1).map(dist).sum::<f64>() / (n - 1) as f64;
    let var = (0..n - 1)
        .map(|i| (dist(i) - mean) * (dist(i) - mean))
        .sum::<f64>()
        / (n - 1) as f64;
    Steps {
        levels: u32::try_from(n).unwrap_or(u32::MAX),
        spacing: finite(mean).filter(|&m| libm::sqrt(var) <= 0.1 * m),
        apart,
    }
}

/// The piecewise-linear figures.
#[derive(Debug, Clone, Copy)]
struct Pl {
    r: f64,
    stt: f64,
    wbar: f64,
    jumps: u32,
    span: f64,
    med_abs_drop: f64,
}

/// The sinusoid figures.
#[derive(Debug, Clone, Copy)]
struct Sin {
    modf: f64,
    strength: f64,
    r: f64,
    dev: f64,
}

/// Solves the 3x3 system of the augmented rows `a` by Gaussian elimination with partial
/// pivoting; `None` when it is singular (a pivot at most `1e-12` of the largest diagonal).
fn solve3(mut a: [[f64; 4]; 3]) -> Option<[f64; 3]> {
    let at = |a: &[[f64; 4]; 3], r: usize, c: usize| a.get(r).and_then(|x| x.get(c)).copied();
    let scale = (0..3)
        .filter_map(|i| at(&a, i, i))
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for c in 0..3 {
        let mut p = c;
        for r in c + 1..3 {
            if at(&a, r, c)?.abs() > at(&a, p, c)?.abs() {
                p = r;
            }
        }
        a.swap(c, p);
        let pivot = *a.get(c)?;
        let piv = *pivot.get(c)?;
        if piv.abs().partial_cmp(&(1e-12 * scale)) != Some(Ordering::Greater) {
            return None;
        }
        for row in a.iter_mut().skip(c + 1) {
            let q = *row.get(c)? / piv;
            for (e, &v) in row.iter_mut().zip(&pivot).skip(c) {
                *e -= q * v;
            }
        }
    }
    let mut x = [0.0f64; 3];
    for c in (0..3).rev() {
        let row = a.get(c)?;
        let mut v = *row.get(3)?;
        for k in c + 1..3 {
            v -= row.get(k)? * x.get(k)?;
        }
        *x.get_mut(c)? = v / row.get(c)?;
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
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
    fn the_quantile_is_the_order_statistic() {
        let mut v = [5.0, 1.0, 4.0, 2.0, 3.0, 6.0];
        assert_eq!(quantile(&mut v, 0.5), 3.0);
        assert_eq!(quantile(&mut v, 0.0), 1.0);
        assert_eq!(quantile(&mut v, 1.0), 6.0);
        assert!(quantile(&mut [], 0.5).is_nan());
    }

    #[test]
    fn the_system_is_solved_and_singular_is_none() {
        let x = solve3([
            [2.0, 1.0, 0.0, 3.0],
            [1.0, 3.0, 1.0, 5.0],
            [0.0, 1.0, 4.0, 5.0],
        ])
        .unwrap();
        for (a, b) in x.iter().zip([1.0, 1.0, 1.0]) {
            assert!((a - b).abs() < 1e-12);
        }
        assert_eq!(
            solve3([
                [1.0, 1.0, 0.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0]
            ]),
            None
        );
    }

    #[test]
    fn two_levels_are_steps() {
        let f: [f64; 400] =
            core::array::from_fn(|i| if i % 50 < 25 { -5000.0 } else { 5000.0 } + (i % 7) as f64);
        let s = step_levels(&f, -7000.0, 7000.0, 60.0);
        assert_eq!((s.levels, s.apart), (2, true));
        assert!((s.spacing.unwrap() - 10_000.0).abs() < 300.0);
        assert!(!step_levels(&f, -7000.0, 7000.0, 30_000.0).apart);
    }
}
