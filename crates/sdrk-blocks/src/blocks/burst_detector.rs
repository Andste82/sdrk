//! The burst detector of `burst_detect`, shared with `pulse_describe` (its contract stands in
//! `docs/blocks/burst_detect.md`): per chunk of [`BURST_DETECT_CHUNK`] samples (aligned to the
//! sample index) `mag_sq` gives the power `p`, `moving_sum` (length `L`, mean) the energy `e`,
//! and in a chunk in which the detector is busy `differential_detect` (lag 1) the lag products
//! `y`. The noise is the smallest of the last 16 segment means (minimum statistics) with the
//! bias correction of the minimum of 16 Gaussian means. Everything after the kernels runs per
//! sample on the energies, so the bursts do not depend on how the input is cut. A block that
//! runs the detector is its [`DetectorSink`]: it sees every sample with the events of the
//! detector and writes its own packets.

use sdrk_core::C32;
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_core::num::dot_complex_tree;
use sdrk_kernels::{Progress, Rate, Sdrk};
use sdrk_proto::Packet;

use super::burst_detect::{BURST_DETECT_CHUNK, BURST_DETECT_SEGMENTS, BurstFigures, NoiseFigures};
use crate::error::{Error, Result};
use crate::storage::{Plan, Storage};

/// The floor of a power, as `power_db` (−200 dB).
pub(crate) const POWER_FLOOR: f64 = 1e-20;

/// The constant of the bias of the minimum of 16 Gaussian means: `E[min] = mu - 1.766 sigma`.
const MIN16_BIAS: f64 = 1.766;

/// `round(seconds fs)` in samples, saturating.
pub(crate) fn samples(seconds: f64, fs: f64) -> u64 {
    let v = libm::round(seconds * fs);
    if v >= 1.8e19 {
        u64::MAX
    } else {
        v.max(0.0) as u64
    }
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// `10 log10(max(p, 1e-20))`.
fn power_db(p: f64) -> f64 {
    10.0 * libm::log10(if p > POWER_FLOOR { p } else { POWER_FLOOR })
}

/// [`power_db`] of a finite power, else `None`.
pub(crate) fn dbfs(p: f64) -> Option<f64> {
    p.is_finite().then(|| power_db(p))
}

/// The parameters of the detector, as the kinds that run it name them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DetectorParams {
    pub(crate) threshold_db: f64,
    pub(crate) hysteresis_db: f64,
    pub(crate) window: usize,
    pub(crate) noise_window_s: f64,
    pub(crate) min_duration_s: f64,
    pub(crate) min_gap_s: f64,
    pub(crate) max_duration_s: f64,
}

/// The derived constants (samples) of a configuration.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Derived {
    pub(crate) fs: f64,
    pub(crate) l: usize,
    pub(crate) seg: u64,
    corr: f64,
    pub(crate) max_dur: u64,
    min_dur: u64,
    min_gap: u64,
    pub(crate) decimals: usize,
    t_on: f64,
    t_off: f64,
}

impl Derived {
    /// The constants of a checked configuration at the rate `fs`.
    pub(crate) fn new(c: &DetectorParams, fs: f64) -> Self {
        let l = c.window;
        let k = libm::round(c.noise_window_s * fs / (16.0 * l as f64)).max(1.0);
        let seg = (l as u64).saturating_mul(k as u64);
        let corr = 1.0 / (1.0 - MIN16_BIAS / libm::sqrt((seg as f64).max(64.0)));
        let decimals = libm::ceil(libm::log10(1e5 / fs)).max(0.0) as usize;
        let mut d = Self {
            fs,
            l,
            seg,
            corr,
            max_dur: samples(c.max_duration_s, fs),
            min_dur: 0,
            min_gap: 0,
            decimals,
            t_on: 0.0,
            t_off: 0.0,
        };
        d.runtime(c);
        d
    }

    /// The parameters that change at run time.
    pub(crate) fn runtime(&mut self, c: &DetectorParams) {
        self.min_dur = samples(c.min_duration_s, self.fs);
        self.min_gap = samples(c.min_gap_s, self.fs);
        self.t_on = libm::pow(10.0, c.threshold_db / 10.0);
        self.t_off = libm::pow(10.0, (c.threshold_db - c.hysteresis_db) / 10.0);
    }

    /// Samples after a tentative end that make it the end.
    pub(crate) fn end_after(&self) -> u64 {
        self.min_gap.max(self.l as u64)
    }
}

/// The burst in progress.
#[derive(Debug, Clone, Copy, Default)]
struct Run {
    active: bool,
    /// Its first busy sample: the detection, or the sample after a cut.
    on: u64,
    /// Whether it started by a detection (and has a rise edge).
    rise_edge: bool,
    /// The energies of the rise snapshot, from `on - L` (0 until taken).
    rise_len: usize,
    /// The noise at its start.
    nz: f64,
    sum_e: f64,
    max_e: f64,
    /// The lag products: eight partial sums per component by `n mod 8`, added to `y` at the
    /// end of every chunk.
    yr: [f32; 8],
    yi: [f32; 8],
    y: [f64; 2],
    /// The tentative end and the sums before it.
    off: Option<u64>,
    off_sum_e: f64,
    off_max_e: f64,
    off_y: [f64; 2],
    fall_taken: bool,
}

impl Run {
    fn y_now(&self) -> [f64; 2] {
        [
            self.y[0] + f64::from(dot_complex_tree(self.yr)),
            self.y[1] + f64::from(dot_complex_tree(self.yi)),
        ]
    }

    fn fold(&mut self) {
        self.y = self.y_now();
        self.yr = [0.0; 8];
        self.yi = [0.0; 8];
    }
}

/// What the detector did at one sample, in this order: a burst began at the sample (`begun`),
/// its tentative end was set (`off_set`) or cancelled (`off_cleared`), a burst ended (`ended`,
/// with the noise `nz` at its start; `burst` its figures with whether it was cut at the sample,
/// `None` for one shorter than `min_duration_s`), a burst begins at the next sample after a cut
/// (`rebegun`), a noise record is due (`noise`).
#[derive(Debug, Clone, Copy, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "the events of one sample, each independent of the others"
)]
pub(crate) struct Step {
    pub(crate) begun: bool,
    pub(crate) off_set: bool,
    pub(crate) off_cleared: bool,
    pub(crate) ended: bool,
    pub(crate) nz: f64,
    pub(crate) burst: Option<(BurstFigures, bool)>,
    pub(crate) rebegun: bool,
    pub(crate) noise: Option<NoiseFigures>,
}

/// A block that runs the detector: it sees each sample after the detector stepped, and it
/// writes its packets.
pub(crate) trait DetectorSink {
    /// Before the detector steps at sample `n`; `active` whether a burst is in progress.
    fn before(&mut self, n: u64, active: bool, d: &Derived);
    /// After the detector stepped at sample `n` with the raw power `p` and the lag product `y`
    /// (zero in a chunk in which the detector was idle so far).
    fn after(&mut self, n: u64, p: f32, y: C32, step: &Step, nz: f64);
    /// Whether packets wait for room.
    fn pending(&self) -> bool;
    /// Writes the waiting packets into `out`; returns the number written.
    fn flush(&mut self, out: &mut [Packet]) -> Result<usize>;
}

/// The detector of `burst_detect`. Storage: the chunk buffers `p`, `e` (`f32`) and `y`
/// (`C32`), the `moving_sum` history and its copy, the history of `differential_detect`, the
/// last `2 L + 1` energies and the two edge snapshots.
pub(crate) struct Detector<S: Storage> {
    pub(crate) d: Derived,
    pos: u64,
    p: S::Buf<f32>,
    e: S::Buf<f32>,
    y: S::Buf<C32>,
    sum: MovingSumState<f32, S::Buf<f32>>,
    /// The `moving_sum` history at the start of the chunk, its position and sum.
    snap: S::Buf<f32>,
    snap_pos: usize,
    snap_sum: f32,
    diff: DifferentialState<S::Buf<C32>>,
    ring: S::Buf<f32>,
    rise: S::Buf<f32>,
    fall: S::Buf<f32>,
    segs: [f64; BURST_DETECT_SEGMENTS],
    segs_n: usize,
    seg_sum: f64,
    nz: f64,
    span_bursts: u64,
    run: Run,
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("burst_detect"))
}

impl<S: Storage> Detector<S> {
    /// The detector of a checked configuration at the rate `rate_in`.
    pub(crate) fn new(c: &DetectorParams, rate_in: Rate, storage: &mut S) -> Result<Self> {
        let d = Derived::new(c, rate_in.as_f64());
        let l = c.window;
        let w = 2 * l + 1;
        Ok(Self {
            d,
            pos: 0,
            p: storage.alloc::<f32>(BURST_DETECT_CHUNK)?,
            e: storage.alloc::<f32>(BURST_DETECT_CHUNK)?,
            y: storage.alloc::<C32>(BURST_DETECT_CHUNK)?,
            sum: MovingSumState::new(l, MovingSumOutput::Mean, 1, storage.alloc::<f32>(l)?)?,
            snap: storage.alloc::<f32>(l)?,
            snap_pos: 0,
            snap_sum: 0.0,
            diff: DifferentialState::new(1, 1, storage.alloc::<C32>(1)?)?,
            ring: storage.alloc::<f32>(w)?,
            rise: storage.alloc::<f32>(w)?,
            fall: storage.alloc::<f32>(w)?,
            segs: [0.0; BURST_DETECT_SEGMENTS],
            segs_n: 0,
            seg_sum: 0.0,
            nz: f64::NAN,
            span_bursts: 0,
            run: Run::default(),
        })
    }

    /// The storage of [`Detector::new`] with the moving mean of `window` samples.
    pub(crate) fn plan(window: usize, plan: &mut Plan) -> Result<()> {
        let l = window;
        plan.add::<f32>(BURST_DETECT_CHUNK)?;
        plan.add::<f32>(BURST_DETECT_CHUNK)?;
        plan.add::<C32>(BURST_DETECT_CHUNK)?;
        plan.add::<f32>(l)?;
        plan.add::<f32>(l)?;
        plan.add::<C32>(1)?;
        for _ in 0..3 {
            plan.add::<f32>(2 * l + 1)?;
        }
        Ok(())
    }

    /// The noise estimate in linear power (`NaN` before the first segment ended).
    pub(crate) fn noise(&self) -> f64 {
        self.nz
    }

    /// The samples taken since construction or `reset`.
    pub(crate) fn position(&self) -> u64 {
        self.pos
    }

    /// Clears every state and sum.
    pub(crate) fn reset(&mut self) {
        self.pos = 0;
        self.sum.reset();
        self.diff.reset();
        self.ring.as_mut().fill(0.0);
        self.segs = [0.0; BURST_DETECT_SEGMENTS];
        self.segs_n = 0;
        self.seg_sum = 0.0;
        self.nz = f64::NAN;
        self.span_bursts = 0;
        self.run = Run::default();
    }

    /// The `2 L + 1` energies of the ring that end at `n` into `dst` (`len` of them, the
    /// oldest first).
    fn snapshot(ring: &[f32], dst: &mut [f32], n: u64, len: usize) {
        let w = ring.len() as u64;
        for (k, d) in dst.iter_mut().take(len).enumerate() {
            let at = n + w - len as u64 + k as u64 + 1;
            *d = ring.get((at % w) as usize).copied().unwrap_or(0.0);
        }
    }

    /// The start and the length of the burst in progress for the middle level `mid` (cut at
    /// `n`, or ended at its tentative end).
    fn edges(&self, n: u64, cut: bool, mid: f64) -> (u64, u64) {
        let r = &self.run;
        let l = self.d.l as f64;
        let t_r = if r.rise_edge {
            let base = r.on.saturating_sub(self.d.l as u64) as f64;
            let rise = self.rise.as_ref().get(..r.rise_len).unwrap_or_default();
            rise_crossing(rise, mid).map_or(r.on as f64, |t| base + t)
        } else {
            r.on as f64 + l / 2.0 - 1.0
        };
        let start = if r.rise_edge {
            libm::round(t_r - l / 2.0 + 1.0).max(0.0) as u64
        } else {
            r.on
        };
        let len = if cut {
            (n + 1).saturating_sub(start)
        } else {
            let off = r.off.unwrap_or(n);
            let base = off.saturating_sub(self.d.l as u64) as f64;
            let t_f = fall_crossing(self.fall.as_ref(), mid).map_or(off as f64, |t| base + t);
            libm::round(t_f - t_r).max(0.0) as u64
        };
        (start, len)
    }

    /// Ends the burst in progress: at its tentative end, or cut at `n`; `None` for a burst
    /// shorter than `min_duration_s`.
    fn finish(&mut self, n: u64, cut: bool) -> Option<BurstFigures> {
        let r = self.run;
        let (sum_e, max_e, y) = if cut {
            (r.sum_e, r.max_e, r.y_now())
        } else {
            (r.off_sum_e, r.off_max_e, r.off_y)
        };
        // The edges at the middle between the noise and the largest energy, then once more at
        // the middle between the noise and the mean energy over that length
        // (B-burst_detect-4).
        let first = self.edges(n, cut, f64::midpoint(r.nz, max_e));
        let top = sum_e / first.1.max(1) as f64;
        let (start, len) = if top.is_finite() {
            self.edges(n, cut, f64::midpoint(r.nz, top))
        } else {
            first
        };
        if len < self.d.min_dur {
            return None;
        }
        let fs = self.d.fs;
        let level = sum_e / len as f64;
        let snr = finite(10.0 * libm::log10((level - r.nz).max(POWER_FLOOR * r.nz) / r.nz));
        let freq = finite(libm::atan2(y[1], y[0]) * fs / core::f64::consts::TAU)
            .filter(|_| snr.is_some_and(|s| s >= 6.0) && len >= 2);
        Some(BurstFigures {
            start,
            len,
            dur_s: len as f64 / fs,
            level_dbfs: dbfs(level),
            snr_db: snr,
            noise_dbfs: dbfs(r.nz),
            freq_hz: freq,
            truncated: cut,
        })
    }

    fn begin(&mut self, on: u64, rise_edge: bool) {
        self.run = Run {
            active: true,
            on,
            rise_edge,
            nz: self.nz,
            max_e: f64::NEG_INFINITY,
            ..Run::default()
        };
    }

    /// The detector at sample `n` with energy `e` and lag product `y` (zero while idle).
    #[allow(
        clippy::many_single_char_names,
        clippy::too_many_lines,
        reason = "the names of the specification; the state machine of one sample"
    )]
    fn step(&mut self, n: u64, e: f32, y: C32) -> Step {
        let mut out = Step::default();
        let d = self.d;
        let l = d.l as u64;
        let w = 2 * l + 1;
        if let Some(r) = self.ring.as_mut().get_mut((n % w) as usize) {
            *r = e;
        }
        let ev = f64::from(e);
        let warm = self.segs_n > 0;
        let (t_on, t_off) = (self.nz * d.t_on, self.nz * d.t_off);
        if !self.run.active && warm && ev >= t_on {
            self.begin(n, true);
            out.begun = true;
        }
        if self.run.active {
            if n == self.run.on {
                self.span_bursts += 1;
            }
            let run = &mut self.run;
            if run.off.is_none() && ev < t_off {
                run.off = Some(n);
                run.off_sum_e = run.sum_e;
                run.off_max_e = run.max_e;
                run.off_y = run.y_now();
                run.fall_taken = false;
                out.off_set = true;
            }
            run.sum_e += ev;
            if ev > run.max_e {
                run.max_e = ev;
            }
            let k = (n % 8) as usize;
            if let (Some(a), Some(b)) = (run.yr.get_mut(k), run.yi.get_mut(k)) {
                *a += y.re;
                *b += y.im;
            }
            if n % BURST_DETECT_CHUNK as u64 == BURST_DETECT_CHUNK as u64 - 1 {
                run.fold();
            }
            let run = self.run;
            if run.rise_edge && run.rise_len == 0 && n == run.on + l {
                Self::snapshot(self.ring.as_ref(), self.rise.as_mut(), n, w as usize);
                self.run.rise_len = w as usize;
            }
            if let Some(off) = run.off {
                if off != n && ev >= t_on {
                    self.run.off = None;
                    out.off_cleared = true;
                } else {
                    if !run.fall_taken && n == off + l {
                        Self::snapshot(self.ring.as_ref(), self.fall.as_mut(), n, w as usize);
                        self.run.fall_taken = true;
                    }
                    if n == off + d.end_after() {
                        self.run.active = false;
                        out.ended = true;
                        out.nz = self.run.nz;
                        out.burst = self.finish(n, false).map(|f| (f, false));
                    }
                }
            }
            if self.run.active && n + 1 - self.run.on >= d.max_dur {
                let run = self.run;
                if run.rise_edge && run.rise_len == 0 {
                    let len = (n + 1 - run.on.saturating_sub(l)) as usize;
                    Self::snapshot(self.ring.as_ref(), self.rise.as_mut(), n, len);
                    self.run.rise_len = len;
                }
                self.run.active = false;
                out.ended = true;
                out.nz = self.run.nz;
                out.burst = self.finish(n, true).map(|f| (f, true));
                if ev >= t_off {
                    self.begin(n + 1, false);
                    out.rebegun = true;
                }
            }
        }
        // The noise: a segment ends every S samples.
        if n % l == l - 1 {
            self.seg_sum += ev;
        }
        if (n + 1).is_multiple_of(d.seg) {
            let mean = self.seg_sum / (d.seg / l) as f64;
            self.seg_sum = 0.0;
            let at = (n / d.seg) as usize % BURST_DETECT_SEGMENTS;
            if let Some(s) = self.segs.get_mut(at) {
                *s = mean;
            }
            self.segs_n = (self.segs_n + 1).min(BURST_DETECT_SEGMENTS);
            let mut m = f64::INFINITY;
            let mut any = false;
            for &v in self.segs.iter().take(self.segs_n) {
                if v < m {
                    m = v;
                }
                any |= !v.is_nan();
            }
            let nz = m * d.corr;
            self.nz = if any {
                if nz > POWER_FLOOR { nz } else { POWER_FLOOR }
            } else {
                f64::NAN
            };
            let span = BURST_DETECT_SEGMENTS as u64 * d.seg;
            if (n + 1).is_multiple_of(span) {
                out.noise = Some(NoiseFigures {
                    index: n + 1 - span,
                    n: span,
                    noise_dbfs: dbfs(self.nz),
                    bursts: self.span_bursts,
                });
                self.span_bursts = 0;
            }
        }
        out
    }

    /// Restores the `moving_sum` state of the start of the chunk.
    fn restore(&mut self) {
        let parts = self.sum.parts_mut();
        parts.hist.copy_from_slice(self.snap.as_ref());
        *parts.position = self.snap_pos;
        *parts.sum = self.snap_sum;
    }

    fn save(&mut self) {
        let parts = self.sum.parts_mut();
        self.snap.as_mut().copy_from_slice(parts.hist);
        self.snap_pos = *parts.position;
        self.snap_sum = *parts.sum;
    }
}

/// The first upward crossing of `mid` in `r`, interpolated, in samples from `r[0]`.
fn rise_crossing(r: &[f32], mid: f64) -> Option<f64> {
    r.windows(2).enumerate().find_map(|(k, w)| {
        let (a, b) = (f64::from(*w.first()?), f64::from(*w.get(1)?));
        (a < mid && b >= mid).then_some(k as f64 + (mid - a) / (b - a))
    })
}

/// The last downward crossing of `mid` in `f`, interpolated, in samples from `f[0]`.
fn fall_crossing(f: &[f32], mid: f64) -> Option<f64> {
    f.windows(2).enumerate().rev().find_map(|(k, w)| {
        let (a, b) = (f64::from(*w.first()?), f64::from(*w.get(1)?));
        (a >= mid && b < mid).then_some(k as f64 + (a - mid) / (a - b))
    })
}

impl<S: Storage> Detector<S>
where
    Sdrk: MagSq<C32> + MovingSum<f32> + DifferentialDetect<C32>,
{
    /// The detector over the piece `x` whose kernels have run (`p` and `e` hold its values),
    /// from input position `consumed`: `Some` progress when it stopped for the output room.
    #[allow(
        clippy::many_single_char_names,
        reason = "the names of the specification"
    )]
    fn scan<K: DetectorSink>(
        &mut self,
        x: &[C32],
        consumed: usize,
        output: &mut [Packet],
        produced: &mut usize,
        sink: &mut K,
    ) -> Result<Option<Progress>> {
        let m = x.len();
        let mut have_y = false;
        for i in 0..m {
            let ev = self.e.as_ref().get(i).copied().ok_or_else(internal)?;
            let busy =
                self.run.active || (self.segs_n > 0 && f64::from(ev) >= self.nz * self.d.t_on);
            if busy && !have_y {
                let y = self.y.as_mut().get_mut(..m).ok_or_else(internal)?;
                Sdrk.differential_detect(&mut self.diff, x, y)?;
                have_y = true;
            }
            let y = if have_y {
                self.y.as_ref().get(i).copied().unwrap_or_default()
            } else {
                C32::default()
            };
            sink.before(self.pos, self.run.active, &self.d);
            let st = self.step(self.pos, ev, y);
            let p = self.p.as_ref().get(i).copied().unwrap_or_default();
            sink.after(self.pos, p, y, &st, self.nz);
            self.pos += 1;
            if sink.pending() {
                *produced += sink.flush(output.get_mut(*produced..).unwrap_or_default())?;
                if sink.pending() && i + 1 < m {
                    // Stop after this sample: the kernel states go back to it.
                    self.restore();
                    let e = self.e.as_mut().get_mut(..=i).ok_or_else(internal)?;
                    let p = self.p.as_ref().get(..=i).unwrap_or_default();
                    Sdrk.moving_sum(&mut self.sum, p, e)?;
                    self.diff.load(x.get(i..=i).ok_or_else(internal)?)?;
                    return Ok(Some(Progress {
                        consumed: consumed + i + 1,
                        produced: *produced,
                    }));
                }
                if sink.pending() {
                    if !have_y {
                        self.diff.load(x.get(m - 1..m).ok_or_else(internal)?)?;
                    }
                    return Ok(Some(Progress {
                        consumed: consumed + m,
                        produced: *produced,
                    }));
                }
            }
        }
        if !have_y {
            self.diff.load(x.get(m - 1..m).ok_or_else(internal)?)?;
        }
        Ok(None)
    }

    /// Runs the detector over `input`, the sink `sink` writing into `output`: the packets that
    /// wait first, no input while they wait.
    pub(crate) fn process<K: DetectorSink>(
        &mut self,
        input: &[C32],
        output: &mut [Packet],
        sink: &mut K,
    ) -> Result<Progress> {
        let mut produced = sink.flush(output)?;
        if sink.pending() {
            return Ok(Progress {
                consumed: 0,
                produced,
            });
        }
        let mut consumed = 0usize;
        while consumed < input.len() {
            let room = BURST_DETECT_CHUNK - (self.pos % BURST_DETECT_CHUNK as u64) as usize;
            let m = (input.len() - consumed).min(room);
            let x = input.get(consumed..consumed + m).ok_or_else(internal)?;
            let p = self.p.as_mut().get_mut(..m).ok_or_else(internal)?;
            Sdrk.mag_sq(x, p)?;
            self.save();
            let e = self.e.as_mut().get_mut(..m).ok_or_else(internal)?;
            Sdrk.moving_sum(
                &mut self.sum,
                self.p.as_ref().get(..m).unwrap_or_default(),
                e,
            )?;
            if let Some(progress) = self.scan(x, consumed, output, &mut produced, sink)? {
                return Ok(progress);
            }
            consumed += m;
        }
        Ok(Progress { consumed, produced })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit tests on the host")]
mod tests {
    use super::*;

    #[test]
    fn crossings_interpolate() {
        let r = [0.0f32, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0];
        assert_eq!(rise_crossing(&r, 0.5), Some(3.0));
        assert_eq!(rise_crossing(&r, 0.375), Some(2.5));
        let f = [1.0f32, 1.0, 0.75, 0.5, 0.25, 0.0];
        assert_eq!(fall_crossing(&f, 0.5), Some(3.0));
        assert_eq!(fall_crossing(&f, 2.0), None);
    }
}
