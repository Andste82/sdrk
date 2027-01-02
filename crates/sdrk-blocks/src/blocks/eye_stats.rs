//! `eye_stats`: the eye of a real stream before the slicer per stored window — its symbol
//! phase and drift fitted from the crossings, the levels of the symbol instants, the opening,
//! Q, the crossing jitter and the open width, as JSON records.

#![allow(
    clippy::many_single_char_names,
    reason = "the names of the formulas of the specification (y, c, v, s, m, L, b, a, u)"
)]

use core::f64::consts::TAU;
use core::fmt::Write as _;

use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::record::{db, num, sci};
use super::{check_count, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// The fewest symbols of a window.
pub const EYE_STATS_MIN_WINDOW: usize = 64;
/// The most symbols of a window.
pub const EYE_STATS_MAX_WINDOW: usize = 65_536;
/// The most samples of a window, `round(window sps)`.
pub const EYE_STATS_MAX_SAMPLES: usize = 1 << 22;
/// The fewest and the most `phase_bins`.
pub const EYE_STATS_MIN_BINS: usize = 8;
/// The most `phase_bins`.
pub const EYE_STATS_MAX_BINS: usize = 128;

/// The parts of the window of the phase fit.
const PARTS: usize = 8;
/// The passes of the k-means.
const PASSES: usize = 8;
/// The most levels.
const MAX_LEVELS: usize = 8;

/// Description of the `eye_stats` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "eye_stats",
    summary: "Measures the eye of a real stream before the slicer per window: opening, Q, jitter, width, rate offset and symbol phase.",
    details: "A sink of the stream. Window e holds the samples e Ws .. (e + 1) Ws - 1 (Ws = \
        round(W sps), W = window symbols, sps = fs / symbol_rate_hz), stored and analysed when \
        its last sample arrives: y = x - mean; the crossings of y through 0, interpolated, in \
        symbols; in 8 equal parts of the window the circular mean of their phase, unwrapped, \
        and the least-squares line a + b u over the part centres (no loop); the symbol \
        instants u_k = (k + 0.5 + a) / (1 - b) with the values of y there by 4-point Lagrange \
        interpolation; the levels by a one-dimensional k-means (initial means at the quantiles \
        (i + 0.5) / M, 8 passes), per level the mean L_i and the standard deviation s_i. One \
        record per window with the index of its first sample: {type eye, n (W), levels (M), \
        open (min over neighbouring levels of ((L_(i+1) - 3 s_(i+1)) - (L_i + 3 s_i)) / \
        (L_(i+1) - L_i), 4 decimals, at least -9.9999), q_db (min of 20 log10((L_(i+1) - L_i) \
        / (s_i + s_(i+1))), 999.9 without noise), width_ui (the share of the phase_bins of the \
        symbol period where the values of every pair of neighbouring levels do not overlap), \
        jitter_ui (the RMS distance from the midpoint of two instants of the crossing of their \
        mid level, over the transitions between neighbouring levels), rate_ppm (-b 1e6, the \
        true rate over the nominal), phase_ui (frac(0.5 + a), the symbol instant of the window \
        start), low (L_0), high (L_(M-1)), bad (the samples that are not finite; every real \
        figure is null then)}. The phase needs 4 crossings in every part, the levels 4 instants \
        each, the jitter 8 transitions. The interpolation averages white noise wider than the \
        signal: q_db and open read high for it (up to 1.9 dB at half a sample), not for noise \
        behind a matched filter. Storage: 4 Ws bytes for the window, 9 (W + 4) for the \
        instants, 16 P (M - 1) for the bins.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::F32],
        description: "The real stream before the slicer: quad_demod, a matched filter, the real \
            part of PSK.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "The eye records as JSON text packets.",
    }],
    params: &[
        ParamDesc {
            name: "symbol_rate_hz",
            unit: Unit::Hz,
            kind: ParamKind::F64 {
                min: 0.001,
                max: super::HZ_LIMIT,
                default: None,
            },
            typical: "9600",
            mutability: Mutability::Build,
            description: "The nominal symbol rate, fs / 65536 to fs / 2; sps = fs / \
                symbol_rate_hz.",
        },
        ParamDesc {
            name: "levels",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 2,
                max: MAX_LEVELS as i64,
                default: Some(2),
            },
            typical: "2; 4 for 4-FSK",
            mutability: Mutability::Build,
            description: "M, the levels of the eye: 2, 4 or 8.",
        },
        ParamDesc {
            name: "window",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: EYE_STATS_MIN_WINDOW as i64,
                max: EYE_STATS_MAX_WINDOW as i64,
                default: Some(1024),
            },
            typical: "1024",
            mutability: Mutability::Build,
            description: "W, the symbols of a window, 64 to 65536; round(W sps) at most 2^22 \
                samples.",
        },
        ParamDesc {
            name: "phase_bins",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: EYE_STATS_MIN_BINS as i64,
                max: EYE_STATS_MAX_BINS as i64,
                default: Some(32),
            },
            typical: "32",
            mutability: Mutability::Build,
            description: "P, the bins of the symbol period for the eye width, 8 to 128.",
        },
    ],
    required: &["symbol_rate_hz"],
};

/// Configuration of [`EyeStatsRealBlock`].
///
/// ```
/// use sdrk_blocks::EyeStatsConfig;
/// use sdrk_kernels::Rate;
/// let cfg = EyeStatsConfig { symbol_rate_hz: 125_000.0, ..EyeStatsConfig::default() };
/// assert!(cfg.validate(Rate::hz(1_000_000)?).is_ok());
/// let bad = EyeStatsConfig { levels: 3, ..cfg };
/// assert!(bad.validate(Rate::hz(1_000_000)?).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeStatsConfig {
    /// The nominal symbol rate in Hz, `fs / 65536` to `fs / 2` (required by the pipeline).
    pub symbol_rate_hz: f64,
    /// `M`, the levels: 2, 4 or 8.
    pub levels: usize,
    /// `W`, the symbols of a window, 64 to 65536 (`round(W sps)` at most `2^22`).
    pub window: usize,
    /// `P`, the bins of the symbol period for the width, 8 to 128.
    pub phase_bins: usize,
}

impl Default for EyeStatsConfig {
    /// `symbol_rate_hz` 9600 (a placeholder: the pipeline requires it), 2 levels, 1024
    /// symbols, 32 bins.
    fn default() -> Self {
        Self {
            symbol_rate_hz: 9600.0,
            levels: 2,
            window: 1024,
            phase_bins: 32,
        }
    }
}

impl EyeStatsConfig {
    /// Checks the configuration against the input rate; returns the samples per symbol and
    /// of a window.
    fn derive(&self, rate_in: Rate) -> Result<(f64, usize)> {
        let fs = rate_in.as_f64();
        let r = self.symbol_rate_hz;
        if !(r >= fs / 65_536.0 && r <= fs / 2.0) {
            return Err(Error::OutOfRange {
                name: "symbol_rate_hz",
                min: fs / 65_536.0,
                max: fs / 2.0,
                got: r,
            });
        }
        if !matches!(self.levels, 2 | 4 | 8) {
            return Err(Error::InvalidParameter {
                name: "levels",
                reason: "must be 2, 4 or 8",
            });
        }
        check_count(
            "window",
            self.window,
            EYE_STATS_MIN_WINDOW,
            EYE_STATS_MAX_WINDOW,
        )?;
        check_count(
            "phase_bins",
            self.phase_bins,
            EYE_STATS_MIN_BINS,
            EYE_STATS_MAX_BINS,
        )?;
        let sps = fs / r;
        let ws = libm::round(self.window as f64 * sps);
        if ws > EYE_STATS_MAX_SAMPLES as f64 {
            return Err(Error::InvalidParameter {
                name: "window",
                reason: "the window of round(window sps) samples must be at most 2^22",
            });
        }
        Ok((sps, ws as usize))
    }

    /// Checks the configuration against the input rate.
    ///
    /// # Errors
    /// `OutOfRange` for a parameter outside its range, `InvalidParameter` for `levels` other
    /// than 2, 4 and 8 or a window above `2^22` samples.
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        self.derive(rate_in).map(|_| ())
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "symbol_rate_hz" => self.symbol_rate_hz = value.as_f64()?,
            "levels" => self.levels = value.as_usize()?,
            "window" => self.window = value.as_usize()?,
            "phase_bins" => self.phase_bins = value.as_usize()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        let count = |v: usize| Ok(ParamValue::I64(i64::try_from(v).unwrap_or(i64::MAX)));
        match name {
            "symbol_rate_hz" => Ok(ParamValue::F64(self.symbol_rate_hz)),
            "levels" => count(self.levels),
            "window" => count(self.window),
            "phase_bins" => count(self.phase_bins),
            _ => unknown(),
        }
    }
}

/// The figures of one `eye` record, unrounded; `None` for a figure that is not valid (written
/// `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeFigures {
    /// The first sample of the window (the packet index of the record).
    pub index: u64,
    /// The symbols of the window, `W`.
    pub n: u64,
    /// The levels, `M`.
    pub levels: u32,
    /// The opening: 1 for a clean eye, 0 or below for a closed one.
    pub open: Option<f64>,
    /// The Q of the closest neighbouring levels in dB (999.9 without noise).
    pub q_db: Option<f64>,
    /// The share of the symbol period where the eye is open.
    pub width_ui: Option<f64>,
    /// The RMS of the crossing times of the transitions between neighbouring levels, in
    /// symbols.
    pub jitter_ui: Option<f64>,
    /// The true symbol rate over the nominal in ppm.
    pub rate_ppm: Option<f64>,
    /// The symbol instant of the window start in symbols, in `[0, 1)`.
    pub phase_ui: Option<f64>,
    /// The lowest level.
    pub low: Option<f64>,
    /// The highest level.
    pub high: Option<f64>,
    /// The samples of the window that are not finite.
    pub bad: u64,
}

impl EyeFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        let v = |o: Option<f64>| o.unwrap_or(f64::NAN);
        write!(
            j,
            "{{\"type\":\"eye\",\"n\":{},\"levels\":{},",
            self.n, self.levels
        )?;
        num(j, "open", v(self.open).clamp(-9.9999, 1.0), 4)?;
        j.write_char(',')?;
        db(j, "q_db", v(self.q_db))?;
        j.write_char(',')?;
        num(j, "width_ui", v(self.width_ui), 4)?;
        j.write_char(',')?;
        num(j, "jitter_ui", v(self.jitter_ui), 4)?;
        j.write_char(',')?;
        num(j, "rate_ppm", v(self.rate_ppm), 1)?;
        j.write_char(',')?;
        num(j, "phase_ui", v(self.phase_ui), 4)?;
        j.write_char(',')?;
        sci(j, "low", v(self.low))?;
        j.write_char(',')?;
        sci(j, "high", v(self.high))?;
        write!(j, ",\"bad\":{}}}", self.bad)
    }
}

/// The eye of real samples (the kind `eye_stats`, `f32`): the `eye` records of
/// `docs/blocks/eye_stats.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, EyeStatsConfig, EyeStatsRealBlock, Packet};
/// use sdrk_kernels::Rate;
/// let cfg = EyeStatsConfig { symbol_rate_hz: 125_000.0, window: 256, ..EyeStatsConfig::default() };
/// let rate = Rate::hz(1_000_000)?;
/// let bytes = EyeStatsRealBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut eye = EyeStatsRealBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // Alternating symbols of 8 samples: a cosine of 4 samples per half period, peaks at 0.
/// let x: Vec<f32> = (0..2048)
///     .map(|n| (core::f64::consts::PI * n as f64 / 8.0).cos() as f32)
///     .collect();
/// let mut out = vec![Packet::default(); 2];
/// eye.process(&x, &mut out)?;
/// let f = eye.last_figures().unwrap();
/// assert!((f.low.unwrap() + 1.0).abs() < 1e-3 && (f.high.unwrap() - 1.0).abs() < 1e-3);
/// assert!(f.phase_ui.unwrap() < 1e-3 || f.phase_ui.unwrap() > 0.999);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct EyeStatsRealBlock<S: Storage> {
    config: EyeStatsConfig,
    sps: f64,
    ws: usize,
    window: S::Buf<f32>,
    /// The values, labels and a scratch of the instants.
    v: S::Buf<f32>,
    labels: S::Buf<u8>,
    scratch: S::Buf<f32>,
    /// Per bin and pair of neighbouring levels: the smallest upper and the largest lower
    /// value, their counts.
    ext: S::Buf<f32>,
    counts: S::Buf<u32>,
    fill: usize,
    pos: u64,
    last: Option<EyeFigures>,
    pending: bool,
}

impl<S: Storage> core::fmt::Debug for EyeStatsRealBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EyeStatsRealBlock")
            .field("config", &self.config)
            .field("position", &self.pos)
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("eye_stats"))
}

/// The phase fit of the crossings: `a`, `b` of `theta(u) = a + b u`.
#[derive(Debug, Clone, Copy)]
struct Phase {
    a: f64,
    b: f64,
}

/// The levels: means, standard deviations, counts.
#[derive(Debug, Clone, Copy, Default)]
struct Levels {
    mean: [f64; MAX_LEVELS],
    sd: [f64; MAX_LEVELS],
    count: [usize; MAX_LEVELS],
}

/// The value of `y` at `pos` by the 4-point Lagrange interpolation of the samples
/// `floor(pos) - 1 ..= floor(pos) + 2` (`1 <= pos <= len - 3`).
fn lagrange(y: &[f32], c: f64, pos: f64) -> f64 {
    let i = libm::floor(pos);
    let mu = pos - i;
    let i = i as usize;
    let s = |k: usize| f64::from(y.get(k).copied().unwrap_or(0.0)) - c;
    let (xm, x0, x1, x2) = (s(i.wrapping_sub(1)), s(i), s(i + 1), s(i + 2));
    -mu * (mu - 1.0) * (mu - 2.0) / 6.0 * xm + (mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0 * x0
        - (mu + 1.0) * mu * (mu - 2.0) / 2.0 * x1
        + (mu + 1.0) * mu * (mu - 1.0) / 6.0 * x2
}

/// Whether `y` crosses 0 between `a` and `b`.
fn crosses(a: f64, b: f64) -> bool {
    (a < 0.0 && b >= 0.0) || (a >= 0.0 && b < 0.0)
}

/// The order statistic of rank `floor(q (n - 1))` of `v` (reordered).
fn quantile(v: &mut [f32], q: f64) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let r = (libm::floor(q * (n - 1) as f64) as usize).min(n - 1);
    let (_, k, _) = v.select_nth_unstable_by(r, f32::total_cmp);
    f64::from(*k)
}

impl<S: Storage> EyeStatsRealBlock<S> {
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`EyeStatsConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &EyeStatsConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        let (sps, ws) = config.derive(rate_in)?;
        let inst = config.window + 4;
        let pairs = config.phase_bins * (config.levels - 1);
        Ok(Self {
            config: *config,
            sps,
            ws,
            window: storage.alloc::<f32>(ws)?,
            v: storage.alloc::<f32>(inst)?,
            labels: storage.alloc::<u8>(inst)?,
            scratch: storage.alloc::<f32>(inst)?,
            ext: storage.alloc::<f32>(2 * pairs)?,
            counts: storage.alloc::<u32>(2 * pairs)?,
            fill: 0,
            pos: 0,
            last: None,
            pending: false,
        })
    }

    /// Bytes of storage that [`EyeStatsRealBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`EyeStatsConfig::validate`].
    pub fn storage_bytes(config: &EyeStatsConfig, rate_in: Rate) -> Result<usize> {
        let (_, ws) = config.derive(rate_in)?;
        let inst = config.window + 4;
        let pairs = config.phase_bins * (config.levels - 1);
        let mut plan = Plan::default();
        plan.add::<f32>(ws)?;
        plan.add::<f32>(inst)?;
        plan.add::<u8>(inst)?;
        plan.add::<f32>(inst)?;
        plan.add::<f32>(2 * pairs)?;
        plan.add::<u32>(2 * pairs)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate over the samples of a window.
    ///
    /// # Errors
    /// See [`EyeStatsConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &EyeStatsConfig, rate_in: Rate) -> Result<Rate> {
        let (_, ws) = config.derive(rate_in)?;
        Ok(rate_in.scale(Ratio::new(1, ws as u64)?)?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &EyeStatsConfig {
        &self.config
    }

    /// The samples of a window, `round(W sps)`.
    pub fn window_samples(&self) -> usize {
        self.ws
    }

    /// The figures of the last record, unrounded.
    pub fn last_figures(&self) -> Option<&EyeFigures> {
        self.last.as_ref()
    }

    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let (true, Some(f), Some(slot)) = (self.pending, self.last, out.first_mut()) else {
            return Ok(0);
        };
        let mut j = JsonBuf::new();
        // Cannot fail: the longest record is 194 bytes (tested).
        f.write(&mut j).map_err(|_| internal())?;
        *slot = Packet::new(f.index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)?;
        self.pending = false;
        Ok(1)
    }

    /// The crossings of `y` through 0 in the parts of the window and the line of their phase;
    /// `None` when a part has fewer than 4.
    #[inline(never)]
    fn phase(&self, c: f64) -> Option<Phase> {
        let y = self.window.as_ref();
        let w = self.config.window as f64;
        let mut cs = [0.0f64; PARTS];
        let mut sn = [0.0f64; PARTS];
        let mut cnt = [0usize; PARTS];
        let mut prev = f64::from(*y.first()?) - c;
        for (n, &x) in y.iter().enumerate().skip(1) {
            let cur = f64::from(x) - c;
            if crosses(prev, cur) {
                let tc = ((n - 1) as f64 + prev / (prev - cur)) / self.sps;
                let i = ((tc * PARTS as f64 / w) as usize).min(PARTS - 1);
                let (s, co) = libm::sincos(TAU * tc);
                if let (Some(a), Some(b), Some(k)) = (cs.get_mut(i), sn.get_mut(i), cnt.get_mut(i))
                {
                    *a += co;
                    *b += s;
                    *k += 1;
                }
            }
            prev = cur;
        }
        if cnt.iter().any(|&k| k < 4) {
            return None;
        }
        let mut th = [0.0f64; PARTS];
        for i in 0..PARTS {
            let t = libm::atan2(sn.get(i).copied()?, cs.get(i).copied()?) / TAU;
            let v = if i == 0 {
                t
            } else {
                let p = th.get(i - 1).copied()?;
                let d = t - p;
                p + (d - libm::floor(d + 0.5))
            };
            *th.get_mut(i)? = v;
        }
        let u = |i: usize| (i as f64 + 0.5) * w / PARTS as f64;
        let ub = (0..PARTS).map(u).sum::<f64>() / PARTS as f64;
        let tb = th.iter().sum::<f64>() / PARTS as f64;
        let (mut suu, mut sut) = (0.0, 0.0);
        for (i, t) in th.iter().enumerate() {
            suu += (u(i) - ub) * (u(i) - ub);
            sut += (u(i) - ub) * (t - tb);
        }
        let b = sut / suu;
        Some(Phase { a: tb - b * ub, b })
    }

    /// The first instant index and the count of the instants inside the window.
    fn instants(&self, ph: Phase) -> (i64, usize) {
        let s = 1.0 - ph.b;
        let lo = libm::ceil(s / self.sps - 0.5 - ph.a) as i64;
        let hi = libm::floor((self.ws as f64 - 3.0) * s / self.sps - 0.5 - ph.a) as i64;
        let mut first = lo;
        // The bounds on the rounded values: the instants as computed.
        while Self::at(ph, first) * self.sps < 1.0 {
            first += 1;
        }
        let mut last = hi;
        while last >= first && Self::at(ph, last) * self.sps > self.ws as f64 - 3.0 {
            last -= 1;
        }
        let cap = self.v.as_ref().len();
        let n = if last >= first {
            ((last - first + 1) as usize).min(cap)
        } else {
            0
        };
        (first, n)
    }

    fn at(ph: Phase, k: i64) -> f64 {
        (k as f64 + 0.5 + ph.a) / (1.0 - ph.b)
    }

    /// The values at the instants, their levels by the k-means, the labels.
    #[inline(never)]
    fn levels(&mut self, c: f64, ph: Phase, first: i64, n: usize) -> Levels {
        let m = self.config.levels;
        for i in 0..n {
            let pos = Self::at(ph, first + i as i64) * self.sps;
            let val = lagrange(self.window.as_ref(), c, pos) as f32;
            if let Some(d) = self.v.as_mut().get_mut(i) {
                *d = val;
            }
        }
        let v = self.v.as_ref().get(..n).unwrap_or_default();
        let s = self.scratch.as_mut().get_mut(..n).unwrap_or_default();
        s.copy_from_slice(v);
        let mut mean = [0.0f64; MAX_LEVELS];
        for (i, q) in mean.iter_mut().enumerate().take(m) {
            *q = quantile(s, (i as f64 + 0.5) / m as f64);
        }
        let mut lv = Levels::default();
        for _ in 0..PASSES {
            let mut th = [f64::INFINITY; MAX_LEVELS];
            for i in 0..m - 1 {
                if let Some(t) = th.get_mut(i) {
                    *t = f64::midpoint(
                        mean.get(i).copied().unwrap_or(0.0),
                        mean.get(i + 1).copied().unwrap_or(0.0),
                    );
                }
            }
            let mut sum = [0.0f64; MAX_LEVELS];
            let mut cnt = [0usize; MAX_LEVELS];
            for (k, &x) in v.iter().enumerate() {
                let x = f64::from(x);
                let l = th.iter().take(m - 1).filter(|&&t| t < x).count();
                if let (Some(s), Some(c), Some(d)) = (
                    sum.get_mut(l),
                    cnt.get_mut(l),
                    self.labels.as_mut().get_mut(k),
                ) {
                    *s += x;
                    *c += 1;
                    *d = l as u8;
                }
            }
            for i in 0..m {
                if let (Some(q), Some(&s), Some(&c)) = (mean.get_mut(i), sum.get(i), cnt.get(i))
                    && c > 0
                {
                    *q = s / c as f64;
                }
            }
            lv.count = cnt;
        }
        lv.mean = mean;
        let mut var = [0.0f64; MAX_LEVELS];
        let labels = self.labels.as_ref();
        for (&x, &l) in v.iter().zip(labels) {
            let l = usize::from(l);
            if let (Some(s), Some(&mu)) = (var.get_mut(l), mean.get(l)) {
                let d = f64::from(x) - mu;
                *s += d * d;
            }
        }
        for i in 0..m {
            if let (Some(d), Some(&s), Some(&c)) = (lv.sd.get_mut(i), var.get(i), lv.count.get(i))
                && c > 0
            {
                *d = libm::sqrt(s / c as f64);
            }
        }
        lv
    }

    /// The RMS distance of the mid-level crossings of the transitions between neighbouring
    /// levels from the midpoints of their instants, with their count.
    #[inline(never)]
    fn jitter(&self, c: f64, ph: Phase, first: i64, n: usize, lv: &Levels) -> (f64, usize) {
        let y = self.window.as_ref();
        let labels = self.labels.as_ref();
        let (mut sum, mut cnt) = (0.0f64, 0usize);
        for j in 0..n.saturating_sub(1) {
            let (Some(&l0), Some(&l1)) = (labels.get(j), labels.get(j + 1)) else {
                break;
            };
            if l0.abs_diff(l1) != 1 {
                continue;
            }
            let i = usize::from(l0.min(l1));
            let thr = f64::midpoint(
                lv.mean.get(i).copied().unwrap_or(0.0),
                lv.mean.get(i + 1).copied().unwrap_or(0.0),
            );
            let (u0, u1) = (
                Self::at(ph, first + j as i64),
                Self::at(ph, first + j as i64 + 1),
            );
            let mid = f64::midpoint(u0, u1);
            let lo = libm::floor(u0 * self.sps) as usize;
            let hi = (libm::ceil(u1 * self.sps) as usize).min(y.len() - 1);
            let mut best = f64::INFINITY;
            let s = |k: usize| f64::from(y.get(k).copied().unwrap_or(0.0)) - c - thr;
            let mut prev = s(lo);
            for k in lo + 1..=hi {
                let cur = s(k);
                if crosses(prev, cur) {
                    let t = ((k - 1) as f64 + prev / (prev - cur)) / self.sps - mid;
                    if t.abs() < best.abs() {
                        best = t;
                    }
                }
                prev = cur;
            }
            if best.is_finite() {
                sum += best * best;
                cnt += 1;
            }
        }
        (libm::sqrt(sum / cnt as f64), cnt)
    }

    /// The share of the phase bins where the eye is open, over those where every pair of
    /// neighbouring levels has 2 samples of each; `None` without such a bin.
    #[inline(never)]
    fn width(&mut self, c: f64, ph: Phase, first: i64, n: usize) -> Option<f64> {
        let pairs = self.config.levels - 1;
        let p = self.config.phase_bins;
        self.counts.as_mut().fill(0);
        let ext = self.ext.as_mut();
        for (k, e) in ext.iter_mut().enumerate() {
            // Even: the smallest upper value; odd: the largest lower value.
            *e = if k % 2 == 0 {
                f32::INFINITY
            } else {
                f32::NEG_INFINITY
            };
        }
        let s = 1.0 - ph.b;
        let y = self.window.as_ref();
        let labels = self.labels.as_ref();
        for (i, &x) in y.iter().enumerate() {
            let g = i as f64 / self.sps * s - 0.5 - ph.a;
            let kk = libm::floor(g + 0.5);
            let phi = g - kk;
            let idx = kk as i64 - first;
            if idx < 0 || idx >= n as i64 {
                continue;
            }
            let Some(&l) = labels.get(idx as usize) else {
                continue;
            };
            let bin = (libm::floor((phi + 0.5) * p as f64) as usize) % p;
            let x = (f64::from(x) - c) as f32;
            let l = usize::from(l);
            // As the upper level of the pair below, as the lower level of the pair above.
            if l >= 1 {
                let at = 2 * (bin * pairs + l - 1);
                if let (Some(e), Some(k)) = (ext.get_mut(at), self.counts.as_mut().get_mut(at)) {
                    *e = e.min(x);
                    *k += 1;
                }
            }
            if l < pairs {
                let at = 2 * (bin * pairs + l) + 1;
                if let (Some(e), Some(k)) = (ext.get_mut(at), self.counts.as_mut().get_mut(at)) {
                    *e = e.max(x);
                    *k += 1;
                }
            }
        }
        let (mut open, mut full) = (0usize, 0usize);
        let counts = self.counts.as_ref();
        for bin in 0..p {
            let mut all = true;
            let mut clear = true;
            for q in 0..pairs {
                let at = 2 * (bin * pairs + q);
                let (up, upn) = (ext.get(at).copied(), counts.get(at).copied().unwrap_or(0));
                let (dn, dnn) = (
                    ext.get(at + 1).copied(),
                    counts.get(at + 1).copied().unwrap_or(0),
                );
                if upn < 2 || dnn < 2 {
                    all = false;
                    break;
                }
                clear &= matches!((up, dn), (Some(u), Some(d)) if u > d);
            }
            if all {
                full += 1;
                open += usize::from(clear);
            }
        }
        (full > 0).then_some(open as f64 / full as f64)
    }

    /// Analyses the stored window.
    #[inline(never)]
    fn analyse(&mut self) -> EyeFigures {
        let c = self.config;
        let mut f = EyeFigures {
            index: self.pos - self.ws as u64,
            n: c.window as u64,
            levels: u32::try_from(c.levels).unwrap_or(u32::MAX),
            open: None,
            q_db: None,
            width_ui: None,
            jitter_ui: None,
            rate_ppm: None,
            phase_ui: None,
            low: None,
            high: None,
            bad: 0,
        };
        let mut sum = 0.0f64;
        let mut bad = 0u64;
        for &x in self.window.as_ref() {
            bad += u64::from(!x.is_finite());
            sum += f64::from(x);
        }
        f.bad = bad;
        if bad > 0 {
            return f;
        }
        let mean = sum / self.ws as f64;
        let Some(ph) = self.phase(mean) else {
            return f;
        };
        f.rate_ppm = Some(-ph.b * 1e6);
        let pu = 0.5 + ph.a;
        f.phase_ui = Some(pu - libm::floor(pu));
        let (first, n) = self.instants(ph);
        let lv = self.levels(mean, ph, first, n);
        let m = c.levels;
        if lv.count.iter().take(m).all(|&k| k >= 4) {
            let (mut open, mut q) = (f64::INFINITY, f64::INFINITY);
            for i in 0..m - 1 {
                let (l0, l1) = (lv.mean.get(i).copied(), lv.mean.get(i + 1).copied());
                let (s0, s1) = (lv.sd.get(i).copied(), lv.sd.get(i + 1).copied());
                if let (Some(l0), Some(l1), Some(s0), Some(s1)) = (l0, l1, s0, s1) {
                    open = open.min(((l1 - 3.0 * s1) - (l0 + 3.0 * s0)) / (l1 - l0));
                    let qi = if s0 + s1 > 0.0 {
                        20.0 * libm::log10((l1 - l0) / (s0 + s1))
                    } else {
                        999.9
                    };
                    q = q.min(qi);
                }
            }
            f.open = open.is_finite().then_some(open);
            f.q_db = q.is_finite().then_some(q);
            f.low = lv.mean.first().copied();
            f.high = lv.mean.get(m - 1).copied();
        }
        let (jit, k) = self.jitter(mean, ph, first, n, &lv);
        f.jitter_ui = (k >= 8 && jit.is_finite()).then_some(jit);
        f.width_ui = self.width(mean, ph, first, n);
        f
    }
}

impl<S: Storage> Block for EyeStatsRealBlock<S> {
    type In = f32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[f32], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        let mut consumed = 0usize;
        while !self.pending && consumed < input.len() {
            let take = (self.ws - self.fill).min(input.len() - consumed);
            let src = input.get(consumed..consumed + take).ok_or_else(internal)?;
            self.window
                .as_mut()
                .get_mut(self.fill..self.fill + take)
                .ok_or_else(internal)?
                .copy_from_slice(src);
            self.fill += take;
            self.pos += take as u64;
            consumed += take;
            if self.fill == self.ws {
                self.fill = 0;
                self.last = Some(self.analyse());
                self.pending = true;
                produced += self.flush(output.get_mut(produced..).unwrap_or_default())?;
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        let r = Ratio::new(1, self.ws as u64).unwrap_or(Ratio::ONE);
        BlockTiming {
            ratio: r,
            kind: RatioKind::Packets { max_per_input: r },
            delay: Delay::ZERO,
        }
    }

    fn min_input(&self) -> usize {
        1
    }

    fn reset(&mut self) {
        self.fill = 0;
        self.pos = 0;
        self.last = None;
        self.pending = false;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        runtime_param(&DESCRIPTION, name, &value)?;
        Err(Error::ReadOnlyParameter)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit tests on the host")]
mod tests {
    use super::*;

    #[test]
    fn the_longest_record_fits_and_parses() {
        let f = EyeFigures {
            index: 0,
            n: 65_536,
            levels: 8,
            open: Some(-1e9),
            q_db: Some(-5000.0),
            width_ui: Some(0.123_456),
            jitter_ui: Some(0.499_99),
            rate_ppm: Some(-62_500.05),
            phase_ui: Some(0.999_94),
            low: Some(-1.2345e-300),
            high: Some(-1.2345e-300),
            bad: 1 << 22,
        };
        let mut j = JsonBuf::new();
        f.write(&mut j).unwrap();
        assert!(j.len() <= 194, "{}", j.len());
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert_eq!(v["open"], -9.9999);
    }

    #[test]
    fn the_record_follows_the_figures() {
        let f = EyeFigures {
            index: 0,
            n: 1024,
            levels: 2,
            open: Some(0.702_21),
            q_db: Some(20.1),
            width_ui: Some(0.875),
            jitter_ui: Some(0.0261),
            rate_ppm: Some(-0.3),
            phase_ui: Some(0.4993),
            low: Some(-0.978_4),
            high: Some(1.02),
            bad: 0,
        };
        let mut j = JsonBuf::new();
        f.write(&mut j).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"eye\",\"n\":1024,\"levels\":2,\"open\":0.7022,\"q_db\":20.1,\
              \"width_ui\":0.8750,\"jitter_ui\":0.0261,\"rate_ppm\":-0.3,\"phase_ui\":0.4993,\
              \"low\":-9.7840e-1,\"high\":1.0200e0,\"bad\":0}"
        );
    }

    #[test]
    fn lagrange_is_exact_for_a_cubic() {
        let y: [f32; 6] = core::array::from_fn(|i| {
            let t = i as f32;
            t * t * t - 2.0 * t
        });
        let v = lagrange(&y, 0.0, 2.25);
        let t = 2.25f64;
        assert!((v - (t * t * t - 2.0 * t)).abs() < 1e-9);
    }
}
