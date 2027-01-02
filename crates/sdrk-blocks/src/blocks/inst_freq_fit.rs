//! `inst_freq_fit`: the instantaneous frequency of a `c32` stream per window, fitted as
//! constant, linear, a chirp train, steps or a sinusoid, as JSON records. The series of the
//! block sums and the fit are the engine `freq_fit`.

#![allow(
    clippy::many_single_char_names,
    reason = "the names of the formulas of the specification (M, D, m, d, y, p)"
)]

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_core::num::dot_complex_tree;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::freq_fit::{Fit, FitEngine, FreqModel};
use super::line_spectrum::hz_decimals;
use super::record::{hz, sci};
use super::{check_count, head, head_mut, tail, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// Samples per call of the kernels.
pub const INST_FREQ_FIT_CHUNK: usize = 1024;
/// The fewest points of a window.
pub const INST_FREQ_FIT_MIN_POINTS: usize = 64;
/// The most points of a window.
pub const INST_FREQ_FIT_MAX_POINTS: usize = 4096;
/// The largest `block`.
pub const INST_FREQ_FIT_MAX_BLOCK: usize = 65_536;
/// The longest window, `points · block` samples.
pub const INST_FREQ_FIT_MAX_WINDOW: usize = 1 << 22;

/// Description of the `inst_freq_fit` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "inst_freq_fit",
    summary: "Fits the instantaneous frequency of a c32 stream per window as constant, linear, chirp train, steps or sinusoid.",
    details: "A sink of the stream. Window e holds the samples e M D .. (e + 1) M D - 1 (M = \
        points, D = block, counted since construction or reset). Its series: per block j of D \
        samples Y_j = sum x[n] conj(x[n - 1]) (the sample before the first is 0) and P_j = sum \
        |x[n]|^2 (f32, eight partial sums by n mod 8, added to f64 per block), the point f_j = \
        fs arg(Y_j) / (2 pi) at t_j = (j D + (D - 1) / 2) / fs with the weight P_j (a point \
        with P_j not finite or 0 is not valid). The fit (f64): the point spread sigma_n = \
        1.4826 median |f_(j+1) - 2 f_j + f_(j-1)| / sqrt(6); segments without a jump \
        (|f_(j+1) - f_j - k h| > max(6 sqrt(2) sigma_n, 0.02 (q99 - q01), 1e-6 fs), h = D / \
        fs) of at least 3 points with one common slope k (pooled regression, twice, from the \
        median step); J the jumps between kept segments, the span the median of the drops of \
        the upper half; the sinusoid from the peak of the periodogram of the weighted \
        deviations (2^ceil(log2 2M) points, Gaussian interpolation) and the weighted least \
        squares at it; the steps from the modes of the histogram of the f_j (64 bins, the \
        mode search of histogram). The model is the first that holds: none (the spread above \
        fs / 10), chirp (J >= 1, |k| > 5 sigma_k, the slope moving the frequency within a \
        segment by a quarter of the median drop) else steps, sinusoid (the peak 100 times the \
        median of the periodogram and its residual clearly below that of the line), linear \
        (|k| > 5 sigma_k), steps (two modes or more at least 6 sigma_n apart), constant. Per \
        window two records with the index of its first sample: {type ifreq, n, model (null \
        below 16 valid points), center_hz (fs arg(sum Y) / (2 pi)), noise_hz (sigma_n), \
        resid_hz (of the model), jumps, bad (the samples whose power is not finite; every \
        real figure and the model are null then)} and {type ifmodel, slope_hz_s (linear, \
        chirp), span_hz, product (span^2 / |k| = BW T of a chirp, 2^SF for LoRa), mod_hz, \
        dev_hz (sinusoid), levels, spacing_hz (steps)}; a figure the model does not name is \
        null. Frequencies have max(0, ceil(log10(1e5 / fs))) decimals. The rate is at most \
        2^32 Hz. Storage: 24 M + 20 Nf bytes for the engine (Nf = 2^ceil(log2 2M)), 12 KiB \
        for the chunk buffers (64 KiB and 12 KiB at the defaults).",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "The complex samples of the signal.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "The ifreq and ifmodel records as JSON text packets.",
    }],
    params: &[
        ParamDesc {
            name: "points",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: INST_FREQ_FIT_MIN_POINTS as i64,
                max: INST_FREQ_FIT_MAX_POINTS as i64,
                default: Some(1024),
            },
            typical: "1024",
            mutability: Mutability::Build,
            description: "M, the points of the series per window, 64 to 4096.",
        },
        ParamDesc {
            name: "block",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 1,
                max: INST_FREQ_FIT_MAX_BLOCK as i64,
                default: Some(64),
            },
            typical: "64; 8 to 16 for FSK",
            mutability: Mutability::Build,
            description: "D, the samples per point, 1 to 65536; the window of points · block \
                samples is at most 2^22.",
        },
    ],
    required: &[],
};

/// Configuration of [`InstFreqFitBlock`].
///
/// ```
/// use sdrk_blocks::InstFreqFitConfig;
/// use sdrk_kernels::Rate;
/// assert!(InstFreqFitConfig::default().validate(Rate::hz(1_000_000)?).is_ok());
/// let long = InstFreqFitConfig { points: 4096, block: 2048 };
/// assert!(long.validate(Rate::hz(1_000_000)?).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstFreqFitConfig {
    /// `M`, the points per window (64 to 4096).
    pub points: usize,
    /// `D`, the samples per point (1 to 65536); `points · block` at most `2^22`.
    pub block: usize,
}

impl Default for InstFreqFitConfig {
    fn default() -> Self {
        Self {
            points: 1024,
            block: 64,
        }
    }
}

impl InstFreqFitConfig {
    /// Checks the configuration against the input rate (at most `2^32` Hz).
    ///
    /// # Errors
    /// `OutOfRange` for a parameter outside its range, `InvalidParameter` for a window above
    /// `2^22` samples or a rate above `2^32` Hz.
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        check_count(
            "points",
            self.points,
            INST_FREQ_FIT_MIN_POINTS,
            INST_FREQ_FIT_MAX_POINTS,
        )?;
        check_count("block", self.block, 1, INST_FREQ_FIT_MAX_BLOCK)?;
        if self.points * self.block > INST_FREQ_FIT_MAX_WINDOW {
            return Err(Error::InvalidParameter {
                name: "block",
                reason: "the window of points · block samples must be at most 2^22",
            });
        }
        hz_decimals(rate_in.as_f64()).map(|_| ())
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "points" => self.points = value.as_usize()?,
            "block" => self.block = value.as_usize()?,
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
            "points" => count(self.points),
            "block" => count(self.block),
            _ => unknown(),
        }
    }

    fn window(&self) -> u64 {
        (self.points * self.block) as u64
    }
}

/// The figures of an `ifreq` record, unrounded; `None` for a figure that is not valid or not
/// finite (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstFreqFitFigures {
    /// The first sample of the window (the packet index of both records).
    pub index: u64,
    /// Its samples, `M D`.
    pub n: u64,
    /// The model (`None` below 16 valid points or with a bad sample).
    pub model: Option<FreqModel>,
    /// The power-weighted mean frequency in Hz.
    pub center_hz: Option<f64>,
    /// The spread of one point, `sigma_n`, in Hz.
    pub noise_hz: Option<f64>,
    /// The residual of the model in Hz.
    pub resid_hz: Option<f64>,
    /// The jumps `J` between the kept segments (every model but `none`).
    pub jumps: Option<u32>,
    /// The samples whose power is not finite.
    pub bad: u64,
}

/// The figures of an `ifmodel` record, unrounded; `None` where the model does not name the
/// figure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstFreqModelFigures {
    /// The slope in Hz/s (`linear`, `chirp`).
    pub slope_hz_s: Option<f64>,
    /// The span of a chirp in Hz.
    pub span_hz: Option<f64>,
    /// `span^2 / |slope|`: `BW T` of a chirp (`2^SF` for `LoRa`).
    pub product: Option<f64>,
    /// The modulating frequency of a sinusoid in Hz.
    pub mod_hz: Option<f64>,
    /// Its deviation in Hz.
    pub dev_hz: Option<f64>,
    /// The levels of the steps.
    pub levels: Option<u32>,
    /// Their spacing in Hz.
    pub spacing_hz: Option<f64>,
}

/// Writes `"key":` and an integer or `null`.
pub(crate) fn int(j: &mut JsonBuf, key: &str, v: Option<u32>) -> core::fmt::Result {
    match v {
        Some(v) => write!(j, "\"{key}\":{v}"),
        None => write!(j, "\"{key}\":null"),
    }
}

/// Writes `"key":` and a model name or `null`.
pub(crate) fn model(j: &mut JsonBuf, key: &str, m: Option<FreqModel>) -> core::fmt::Result {
    match m {
        Some(m) => write!(j, "\"{key}\":\"{}\"", m.name()),
        None => write!(j, "\"{key}\":null"),
    }
}

fn nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

impl InstFreqFitFigures {
    fn write(&self, j: &mut JsonBuf, d: usize) -> core::fmt::Result {
        write!(j, "{{\"type\":\"ifreq\",\"n\":{},", self.n)?;
        model(j, "model", self.model)?;
        j.write_char(',')?;
        hz(j, "center_hz", nan(self.center_hz), d)?;
        j.write_char(',')?;
        hz(j, "noise_hz", nan(self.noise_hz), d)?;
        j.write_char(',')?;
        hz(j, "resid_hz", nan(self.resid_hz), d)?;
        j.write_char(',')?;
        int(j, "jumps", self.jumps)?;
        write!(j, ",\"bad\":{}}}", self.bad)
    }
}

impl InstFreqModelFigures {
    const NONE: Self = Self {
        slope_hz_s: None,
        span_hz: None,
        product: None,
        mod_hz: None,
        dev_hz: None,
        levels: None,
        spacing_hz: None,
    };

    fn of(fit: &Fit) -> Self {
        Self {
            slope_hz_s: fit.slope,
            span_hz: fit.span,
            product: fit.product,
            mod_hz: fit.modf,
            dev_hz: fit.dev,
            levels: fit.levels,
            spacing_hz: fit.spacing,
        }
    }

    fn write(&self, j: &mut JsonBuf, d: usize) -> core::fmt::Result {
        j.write_str("{\"type\":\"ifmodel\",")?;
        sci(j, "slope_hz_s", nan(self.slope_hz_s))?;
        j.write_char(',')?;
        hz(j, "span_hz", nan(self.span_hz), d)?;
        j.write_char(',')?;
        sci(j, "product", nan(self.product))?;
        j.write_char(',')?;
        hz(j, "mod_hz", nan(self.mod_hz), d)?;
        j.write_char(',')?;
        hz(j, "dev_hz", nan(self.dev_hz), d)?;
        j.write_char(',')?;
        int(j, "levels", self.levels)?;
        j.write_char(',')?;
        hz(j, "spacing_hz", nan(self.spacing_hz), d)?;
        j.write_char('}')
    }
}

/// The sums of the block in progress: eight partial sums per component by `n mod 8`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Lanes {
    pub(crate) yr: [f32; 8],
    pub(crate) yi: [f32; 8],
    pub(crate) p: [f32; 8],
}

impl Lanes {
    /// Adds the samples `y`, `p` of the absolute positions `n0 ..` to their lanes; counts the
    /// powers that are not finite.
    #[inline]
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "one comparison counts infinity and NaN"
    )]
    pub(crate) fn add(&mut self, n0: u64, y: &[C32], p: &[f32]) -> u64 {
        let mut bad = 0u64;
        let head = ((8 - (n0 % 8) as usize) % 8).min(y.len());
        let (yh, yt) = y.split_at(head);
        let (ph, pt) = p.split_at(head.min(p.len()));
        for (k, (y, &p)) in ((n0 % 8) as usize..).zip(yh.iter().zip(ph)) {
            self.one(k, *y, p);
            bad += u64::from(!(p <= f32::MAX));
        }
        let mut yc = yt.chunks_exact(8);
        let mut pc = pt.chunks_exact(8);
        let mut nb = [0u32; 8];
        for (y8, p8) in (&mut yc).zip(&mut pc) {
            for l in 0..8 {
                if let (Some(y), Some(&p), Some(a), Some(b), Some(c), Some(e)) = (
                    y8.get(l),
                    p8.get(l),
                    self.yr.get_mut(l),
                    self.yi.get_mut(l),
                    self.p.get_mut(l),
                    nb.get_mut(l),
                ) {
                    *a += y.re;
                    *b += y.im;
                    *c += p;
                    *e += u32::from(!(p <= f32::MAX));
                }
            }
        }
        bad += nb.iter().map(|&v| u64::from(v)).sum::<u64>();
        for (l, (y, &p)) in yc.remainder().iter().zip(pc.remainder()).enumerate() {
            self.one(l, *y, p);
            bad += u64::from(!(p <= f32::MAX));
        }
        bad
    }

    fn one(&mut self, k: usize, y: C32, p: f32) {
        if let (Some(a), Some(b), Some(c)) =
            (self.yr.get_mut(k), self.yi.get_mut(k), self.p.get_mut(k))
        {
            *a += y.re;
            *b += y.im;
            *c += p;
        }
    }

    /// The sums of the block in `f64`: `Y` and `P`.
    pub(crate) fn fold(&self) -> (f64, f64, f64) {
        (
            f64::from(dot_complex_tree(self.yr)),
            f64::from(dot_complex_tree(self.yi)),
            f64::from(dot_complex_tree(self.p)),
        )
    }
}

/// The kind `inst_freq_fit`: the `ifreq` and `ifmodel` records of
/// `docs/blocks/inst_freq_fit.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, FreqModel, InstFreqFitBlock, InstFreqFitConfig};
/// use sdrk_kernels::{C32, Rate};
/// use sdrk_proto::Packet;
/// let cfg = InstFreqFitConfig { points: 256, block: 16 };
/// let rate = Rate::hz(1_000_000)?;
/// let bytes = InstFreqFitBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut fit = InstFreqFitBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // A tone at 12.5 kHz.
/// let x: Vec<C32> = (0..4096)
///     .map(|n| {
///         let p = core::f64::consts::TAU * 12_500.0 * n as f64 / 1e6;
///         C32::new(p.cos() as f32, p.sin() as f32)
///     })
///     .collect();
/// let mut out = vec![Packet::default(); 4];
/// fit.process(&x, &mut out)?;
/// let f = fit.last_figures().unwrap();
/// assert_eq!(f.model, Some(FreqModel::Constant));
/// assert!((f.center_hz.unwrap() - 12_500.0).abs() < 1.0);
/// assert!(out[0].data().starts_with(b"{\"type\":\"ifreq\",\"n\":4096,\"model\":\"constant\""));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct InstFreqFitBlock<S: Storage> {
    config: InstFreqFitConfig,
    fs: f64,
    decimals: usize,
    engine: FitEngine<S>,
    y: S::Buf<C32>,
    p: S::Buf<f32>,
    diff: DifferentialState<S::Buf<C32>>,
    lanes: Lanes,
    /// The sample position since construction or `reset`.
    pos: u64,
    /// The points of the window so far, its bad samples.
    points: usize,
    bad: u64,
    last: Option<InstFreqFitFigures>,
    last_model: Option<InstFreqModelFigures>,
    /// The next record of the last window to write (0 `ifreq`, 1 `ifmodel`); `None` when both
    /// are written.
    next: Option<usize>,
}

impl<S: Storage> core::fmt::Debug for InstFreqFitBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("InstFreqFitBlock")
            .field("config", &self.config)
            .field("position", &self.pos)
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("inst_freq_fit"))
}

impl<S: Storage> InstFreqFitBlock<S> {
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`InstFreqFitConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &InstFreqFitConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        let fs = rate_in.as_f64();
        Ok(Self {
            config: *config,
            fs,
            decimals: hz_decimals(fs)?,
            engine: FitEngine::new(config.points, false, storage)?,
            y: storage.alloc::<C32>(INST_FREQ_FIT_CHUNK)?,
            p: storage.alloc::<f32>(INST_FREQ_FIT_CHUNK)?,
            diff: DifferentialState::new(1, 1, storage.alloc::<C32>(1)?)?,
            lanes: Lanes::default(),
            pos: 0,
            points: 0,
            bad: 0,
            last: None,
            last_model: None,
            next: None,
        })
    }

    /// Bytes of storage that [`InstFreqFitBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`InstFreqFitConfig::validate`].
    pub fn storage_bytes(config: &InstFreqFitConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        FitEngine::<S>::plan(config.points, false, &mut plan)?;
        plan.add::<C32>(INST_FREQ_FIT_CHUNK)?;
        plan.add::<f32>(INST_FREQ_FIT_CHUNK)?;
        plan.add::<C32>(1)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound `2 / (M D)`.
    ///
    /// # Errors
    /// See [`InstFreqFitConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &InstFreqFitConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in.scale(Self::bound(config))?)
    }

    fn bound(config: &InstFreqFitConfig) -> Ratio {
        Ratio::new(2, config.window()).unwrap_or(Ratio::ONE)
    }

    /// The configuration in use.
    pub fn config(&self) -> &InstFreqFitConfig {
        &self.config
    }

    /// The figures of the last `ifreq` record, unrounded.
    pub fn last_figures(&self) -> Option<&InstFreqFitFigures> {
        self.last.as_ref()
    }

    /// The figures of the last `ifmodel` record, unrounded.
    pub fn last_model(&self) -> Option<&InstFreqModelFigures> {
        self.last_model.as_ref()
    }

    /// Writes the waiting records of the last window into `out`; returns the number written.
    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let (Some(f), Some(m), Some(mut i)) = (self.last, self.last_model, self.next) else {
            return Ok(0);
        };
        let mut produced = 0;
        while i < 2 {
            let Some(slot) = out.get_mut(produced) else {
                break;
            };
            let mut j = JsonBuf::new();
            // Cannot fail: the longest records are 144 and 165 bytes (tested).
            let fits = if i == 0 {
                f.write(&mut j, self.decimals)
            } else {
                m.write(&mut j, self.decimals)
            };
            fits.map_err(|_| internal())?;
            *slot = Packet::new(f.index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)?;
            produced += 1;
            i += 1;
        }
        self.next = (i < 2).then_some(i);
        Ok(produced)
    }

    /// Takes the samples `x` (within one window): the kernels, then the sums of the blocks.
    fn take(&mut self, x: &[C32]) -> Result<()> {
        let m = x.len();
        let y = head_mut(self.y.as_mut(), m)?;
        Sdrk.differential_detect(&mut self.diff, x, y)?;
        let p = head_mut(self.p.as_mut(), m)?;
        <Sdrk as MagSq<C32>>::mag_sq(&Sdrk, x, p)?;
        let d = self.config.block as u64;
        let mut i = 0usize;
        while i < m {
            let seg = ((d - self.pos % d) as usize).min(m - i);
            let y = head(tail(self.y.as_ref(), i)?, seg)?;
            let p = head(tail(self.p.as_ref(), i)?, seg)?;
            self.bad += self.lanes.add(self.pos, y, p);
            self.pos += seg as u64;
            i += seg;
            if self.pos.is_multiple_of(d) {
                self.block_end();
            }
        }
        Ok(())
    }

    /// Ends a block of the series: its sums into the point.
    fn block_end(&mut self) {
        let (re, im, p) = self.lanes.fold();
        self.lanes = Lanes::default();
        let j = self.points;
        if let (Some(a), Some(b), Some(c)) = (
            self.engine.yre.as_mut().get_mut(j),
            self.engine.yim.as_mut().get_mut(j),
            self.engine.pw.as_mut().get_mut(j),
        ) {
            *a = re;
            *b = im;
            *c = p;
        }
        self.points += 1;
    }

    /// Ends a window: the fit and the figures of its records.
    #[inline(never)]
    fn window_end(&mut self) -> Result<()> {
        let c = self.config;
        let n = c.window();
        let mut f = InstFreqFitFigures {
            index: self.pos - n,
            n,
            model: None,
            center_hz: None,
            noise_hz: None,
            resid_hz: None,
            jumps: None,
            bad: self.bad,
        };
        let mut m = InstFreqModelFigures::NONE;
        if self.bad == 0 {
            let fit = self.engine.run(c.points, c.block, self.fs, [0.0; 2])?;
            if fit.valid >= super::freq_fit::FIT_MIN_POINTS {
                f.model = Some(fit.model);
                f.center_hz = fit.center;
                f.noise_hz = fit.noise;
                f.resid_hz = fit.resid;
                f.jumps = fit.jumps;
                m = InstFreqModelFigures::of(&fit);
            }
        }
        self.points = 0;
        self.bad = 0;
        self.last = Some(f);
        self.last_model = Some(m);
        self.next = Some(0);
        Ok(())
    }
}

impl<S: Storage> Block for InstFreqFitBlock<S>
where
    Sdrk: MagSq<C32> + DifferentialDetect<C32>,
{
    type In = C32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        let mut consumed = 0usize;
        let window = self.config.window();
        while self.next.is_none() && consumed < input.len() {
            let left = (window - self.pos % window) as usize;
            let take = left.min(INST_FREQ_FIT_CHUNK).min(input.len() - consumed);
            let x = head(tail(input, consumed)?, take)?;
            self.take(x)?;
            consumed += take;
            if self.points == self.config.points {
                self.window_end()?;
                produced += self.flush(output.get_mut(produced..).ok_or_else(internal)?)?;
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        let r = Self::bound(&self.config);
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
        self.diff.reset();
        self.lanes = Lanes::default();
        self.pos = 0;
        self.points = 0;
        self.bad = 0;
        self.last = None;
        self.last_model = None;
        self.next = None;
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
    fn the_longest_records_fit_and_parse() {
        let f = InstFreqFitFigures {
            index: 0,
            n: 1 << 22,
            model: Some(FreqModel::Sinusoid),
            center_hz: Some(-8_589_934_592.0),
            noise_hz: Some(-8_589_934_592.0),
            resid_hz: Some(-8_589_934_592.0),
            jumps: Some(4095),
            bad: 1 << 22,
        };
        let mut j = JsonBuf::new();
        f.write(&mut j, 0).unwrap();
        assert!(j.len() <= 144, "{}", j.len());
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert_eq!(v["model"], "sinusoid");
        let m = InstFreqModelFigures {
            slope_hz_s: Some(-1.2345e-300),
            span_hz: Some(-8_589_934_592.0),
            product: Some(-1.2345e-300),
            mod_hz: Some(-8_589_934_592.0),
            dev_hz: Some(-8_589_934_592.0),
            levels: Some(16),
            spacing_hz: Some(-8_589_934_592.0),
        };
        let mut j = JsonBuf::new();
        m.write(&mut j, 0).unwrap();
        assert!(j.len() <= 165, "{}", j.len());
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert_eq!(v["levels"], 16);
        // The decimals of a low rate with the largest frequency of that rate.
        let mut j = JsonBuf::new();
        InstFreqModelFigures {
            span_hz: Some(-0.5),
            mod_hz: Some(-0.5),
            dev_hz: Some(-0.5),
            spacing_hz: Some(-0.5),
            ..m
        }
        .write(&mut j, 5)
        .unwrap();
        assert!(j.len() <= 165);
    }

    #[test]
    fn the_records_follow_the_figures() {
        let f = InstFreqFitFigures {
            index: 0,
            n: 65_536,
            model: Some(FreqModel::Chirp),
            center_hz: Some(-412.3),
            noise_hz: Some(1214.0),
            resid_hz: Some(1380.2),
            jumps: Some(97),
            bad: 0,
        };
        let mut j = JsonBuf::new();
        f.write(&mut j, 0).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"ifreq\",\"n\":65536,\"model\":\"chirp\",\"center_hz\":-412,\
              \"noise_hz\":1214,\"resid_hz\":1380,\"jumps\":97,\"bad\":0}"
        );
        let m = InstFreqModelFigures {
            slope_hz_s: Some(1.220_7e8),
            span_hz: Some(124_985.2),
            product: Some(127.97),
            ..InstFreqModelFigures::NONE
        };
        let mut j = JsonBuf::new();
        m.write(&mut j, 0).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"ifmodel\",\"slope_hz_s\":1.2207e8,\"span_hz\":124985,\
              \"product\":1.2797e2,\"mod_hz\":null,\"dev_hz\":null,\"levels\":null,\
              \"spacing_hz\":null}"
        );
        let none = InstFreqFitFigures {
            model: None,
            center_hz: None,
            noise_hz: None,
            resid_hz: None,
            jumps: None,
            bad: 3,
            ..f
        };
        let mut j = JsonBuf::new();
        none.write(&mut j, 0).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"ifreq\",\"n\":65536,\"model\":null,\"center_hz\":null,\
              \"noise_hz\":null,\"resid_hz\":null,\"jumps\":null,\"bad\":3}"
        );
    }
}
