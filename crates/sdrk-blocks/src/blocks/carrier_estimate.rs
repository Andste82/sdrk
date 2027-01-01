//! `carrier_estimate`: the carrier offset of a `c32` stream from the line of `x^p` (or of a
//! known tone), with the `1 / p` ambiguity resolved against the centroid from the lag-1
//! correlation, as JSON records. The line engine is `line_spectrum`.

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_core::num::dot_complex_tree;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::line_spectrum::{
    LINE_MAX_AVERAGES, LINE_MAX_FFT, LINE_MIN_FFT, LineEngine, Search, check_segments, hz_decimals,
    strength_db,
};
use super::noise_floor::check_f64;
use super::record::{db, hz};
use super::{head, tail, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// The largest `fft_size`.
pub const CARRIER_ESTIMATE_MAX_FFT: usize = LINE_MAX_FFT;
/// The smallest `fft_size`.
pub const CARRIER_ESTIMATE_MIN_FFT: usize = LINE_MIN_FFT;
/// The most segments per estimate.
pub const CARRIER_ESTIMATE_MAX_AVERAGES: usize = LINE_MAX_AVERAGES;
/// The highest frequency of a parameter, `2^31` Hz (half the highest rate).
const MAX_HZ: f64 = 2_147_483_648.0;
/// Below this mean power a segment is silent: not added and not bad.
const SILENT: f64 = 1e-30;
/// The partial sums of a segment, in the order of K-dot_complex-2.
const PARTIALS: usize = 8;

/// Description of the `carrier_estimate` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "carrier_estimate",
    summary: "Estimates the carrier offset of a c32 stream from the spectral line of x^p or of a known tone.",
    details: "A sink of the stream; the emission is mixed near 0 Hz and filtered to its band \
        first, so that the centroid is that of the emission. Segment s holds the samples s N .. \
        (s + 1) N - 1 (N = fft_size, counted from the start); an estimate averages A = averages \
        segments. Per segment P = sum |x|^2 and R1 = sum x[n] conj(x[n - 1]) (the pair across \
        the segment boundary with the last sample before it) in eight partial sums; a segment \
        whose P is not finite is bad, one with P / N below 1e-30 is silent (neither is added), \
        else (g x)^p with g = sqrt(N / P) times a periodic Hann window is transformed and its \
        power added to the periodogram, and R1 to the centroid. The spectrum S of an estimate \
        is searched over all N bins circularly, with max_offset_hz above 0 and p max_offset_hz \
        below fs / 2 only where |f| <= p max_offset_hz: a local maximum has the strength r = S / \
        F over its local floor F, the lower median of the bins k - 32 .. k + 32 without k - 2 \
        .. k + 2 modulo N, corrected to the mean of a bin by the gamma model of A averages. The \
        strongest maximum of at least min_strength_db is the line; its frequency f_p comes from \
        the parabola through the logarithms of its three bins. The candidates f_p / p + j fs / \
        p (wrapped into [-fs / 2, fs / 2), with max_offset_hz only those within it) are \
        resolved against the centroid fs arg(R1) / (2 pi): one candidate is chosen (resolved); \
        of several the nearest to a valid centroid on the circle of fs, resolved when it is at \
        most fs / (4 p) away, without a centroid the smallest, not resolved. offset_hz is the \
        candidate less tone_hz (power 1: a known tone at tone_hz from the carrier). Per \
        estimate a record {type carrier, n (A N), power, bin_hz (fs / N), offset_hz, \
        precision_hz ((fs / N) sqrt(0.36 / (A (r - 1)) + 0.015^2) / p), strength_db (of the \
        strongest maximum, also below the threshold), centroid_hz, resolved, bad} with the \
        index of the first sample of the estimate; a figure that is not valid is null \
        (offset_hz and precision_hz without a line, precision_hz also above one bin of the \
        line, centroid_hz for R1 zero or not finite, every real figure but bin_hz when no \
        segment was added). Frequencies have max(0, ceil(log10(1e5 / fs))) decimals. The rate \
        is at most 2^32 Hz. Storage: 32 N bytes for the FFT, the spectrum, the periodogram, the \
        window and the samples of a segment, 4 N for the twiddles (128 KiB at the defaults).",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "The complex samples of the emission, mixed near 0 Hz.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "The carrier records as JSON text packets.",
    }],
    params: &[
        ParamDesc {
            name: "fft_size",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: LINE_MIN_FFT as i64,
                max: LINE_MAX_FFT as i64,
                default: Some(4096),
            },
            typical: "4096; more for a finer bin",
            mutability: Mutability::Build,
            description: "N, the samples of a segment, a power of two from 64 to 65536; the \
                bin is fs / N.",
        },
        ParamDesc {
            name: "averages",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: LINE_MAX_AVERAGES as i64,
                default: Some(16),
            },
            typical: "16",
            mutability: Mutability::Build,
            description: "A, the segments per estimate, 1 to 4096.",
        },
        ParamDesc {
            name: "power",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: 8,
                default: Some(4),
            },
            typical: "1 a residual carrier or a tone (CW, AM, a pilot), 2 BPSK, 4 QPSK and \
                square QAM, 8 8PSK and pi/4-QPSK",
            mutability: Mutability::Build,
            description: "p, the power of the samples whose line is the carrier times p: 1, \
                2, 4 or 8.",
        },
        ParamDesc {
            name: "tone_hz",
            unit: Unit::Hz,
            kind: ParamKind::F64 {
                min: -MAX_HZ,
                max: MAX_HZ,
                default: Some(0.0),
            },
            typical: "0; the offset of a pilot from the carrier",
            mutability: Mutability::Build,
            description: "With power 1 the known offset of the tone from the carrier, -fs / 2 \
                to fs / 2; 0 with any other power.",
        },
        ParamDesc {
            name: "max_offset_hz",
            unit: Unit::Hz,
            kind: ParamKind::F64 {
                min: 0.0,
                max: MAX_HZ,
                default: Some(0.0),
            },
            typical: "0: any offset",
            mutability: Mutability::Runtime,
            description: "Only offsets within this are searched and chosen, 0 to fs / 2; 0 \
                is any offset.",
        },
        ParamDesc {
            name: "min_strength_db",
            unit: Unit::Decibel,
            kind: ParamKind::F64 {
                min: 1.0,
                max: 60.0,
                default: Some(6.0),
            },
            typical: "6",
            mutability: Mutability::Runtime,
            description: "The strength over the local floor the line needs, 1 to 60 dB.",
        },
    ],
    required: &[],
};

/// Configuration of [`CarrierEstimateBlock`].
///
/// ```
/// use sdrk_blocks::CarrierEstimateConfig;
/// use sdrk_kernels::Rate;
/// let cfg = CarrierEstimateConfig { power: 2, ..CarrierEstimateConfig::default() };
/// assert!(cfg.validate(Rate::hz(1_000_000)?).is_ok());
/// // A known tone only with power 1.
/// assert!(CarrierEstimateConfig { tone_hz: 1000.0, ..cfg }.validate(Rate::hz(1_000_000)?).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrierEstimateConfig {
    /// `N`, the samples of a segment (a power of two, 64 to 65536).
    pub fft_size: usize,
    /// `A`, the segments per estimate (1 to 4096).
    pub averages: usize,
    /// `p`: 1, 2, 4 or 8.
    pub power: u32,
    /// With `power` 1 the offset of the tone from the carrier in Hz, else 0.
    pub tone_hz: f64,
    /// Only offsets within this in Hz (0 to `fs / 2`, 0 any; runtime).
    pub max_offset_hz: f64,
    /// The strength the line needs in dB (1 to 60, runtime).
    pub min_strength_db: f64,
}

impl Default for CarrierEstimateConfig {
    fn default() -> Self {
        Self {
            fft_size: 4096,
            averages: 16,
            power: 4,
            tone_hz: 0.0,
            max_offset_hz: 0.0,
            min_strength_db: 6.0,
        }
    }
}

impl CarrierEstimateConfig {
    /// Checks the configuration against the input rate.
    ///
    /// # Errors
    /// `InvalidParameter` for an `fft_size` that is not a power of two, a `power` other than 1,
    /// 2, 4 or 8, a `tone_hz` other than 0 with a `power` above 1 or a rate above 2^32 Hz;
    /// `OutOfRange` for a parameter outside its range.
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        let fs = rate_in.as_f64();
        hz_decimals(fs)?;
        check_segments(self.fft_size, self.averages)?;
        if !matches!(self.power, 1 | 2 | 4 | 8) {
            return Err(Error::InvalidParameter {
                name: "power",
                reason: "the power must be 1, 2, 4 or 8",
            });
        }
        check_f64("tone_hz", self.tone_hz, -fs / 2.0, fs / 2.0)?;
        if self.power != 1 && self.tone_hz != 0.0 {
            return Err(Error::InvalidParameter {
                name: "tone_hz",
                reason: "a known tone needs power 1",
            });
        }
        check_f64("max_offset_hz", self.max_offset_hz, 0.0, fs / 2.0)?;
        check_f64("min_strength_db", self.min_strength_db, 1.0, 60.0)
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        self.put(p.name, value)
    }

    fn put(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "fft_size" => self.fft_size = value.as_usize()?,
            "averages" => self.averages = value.as_usize()?,
            "power" => {
                self.power =
                    u32::try_from(value.as_usize()?).map_err(|_| Error::InvalidParameter {
                        name: "power",
                        reason: "the power must be 1, 2, 4 or 8",
                    })?;
            }
            "tone_hz" => self.tone_hz = value.as_f64()?,
            "max_offset_hz" => self.max_offset_hz = value.as_f64()?,
            "min_strength_db" => self.min_strength_db = value.as_f64()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        let int = |v: usize| ParamValue::I64(i64::try_from(v).unwrap_or(i64::MAX));
        match name {
            "fft_size" => Ok(int(self.fft_size)),
            "averages" => Ok(int(self.averages)),
            "power" => Ok(ParamValue::I64(i64::from(self.power))),
            "tone_hz" => Ok(ParamValue::F64(self.tone_hz)),
            "max_offset_hz" => Ok(ParamValue::F64(self.max_offset_hz)),
            "min_strength_db" => Ok(ParamValue::F64(self.min_strength_db)),
            _ => unknown(),
        }
    }
}

/// The figures of a `carrier` record, unrounded; `None` for a figure that is not valid or not
/// finite (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrierFigures {
    /// The first sample of the estimate (the packet index).
    pub index: u64,
    /// Its samples, `A N`.
    pub n: u64,
    /// `p`.
    pub power: u32,
    /// The bin, `fs / N`, in Hz.
    pub bin_hz: f64,
    /// The carrier offset, in Hz.
    pub offset_hz: Option<f64>,
    /// Its precision, in Hz.
    pub precision_hz: Option<f64>,
    /// The strength of the strongest local maximum over its floor, in dB.
    pub strength_db: Option<f64>,
    /// The power-weighted mean frequency of the input, in Hz.
    pub centroid_hz: Option<f64>,
    /// Whether the `1 / p` ambiguity is resolved.
    pub resolved: bool,
    /// The segments not added for a power that is not finite.
    pub bad: u32,
}

impl CarrierFigures {
    fn write(&self, j: &mut JsonBuf, d: usize) -> core::fmt::Result {
        let nan = |v: Option<f64>| v.unwrap_or(f64::NAN);
        write!(
            j,
            "{{\"type\":\"carrier\",\"n\":{},\"power\":{},",
            self.n, self.power
        )?;
        hz(j, "bin_hz", self.bin_hz, d)?;
        j.write_char(',')?;
        hz(j, "offset_hz", nan(self.offset_hz), d)?;
        j.write_char(',')?;
        hz(j, "precision_hz", nan(self.precision_hz), d)?;
        j.write_char(',')?;
        db(j, "strength_db", nan(self.strength_db))?;
        j.write_char(',')?;
        hz(j, "centroid_hz", nan(self.centroid_hz), d)?;
        write!(j, ",\"resolved\":{},\"bad\":{}}}", self.resolved, self.bad)
    }
}

/// `f` wrapped into `[-fs / 2, fs / 2)`.
fn wrap(f: f64, fs: f64) -> f64 {
    let v = f - fs * libm::floor(f / fs + 0.5);
    if v >= fs / 2.0 { v - fs } else { v }
}

/// The kind `carrier_estimate`: the carrier records of `docs/blocks/carrier_estimate.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, CarrierEstimateBlock, CarrierEstimateConfig};
/// use sdrk_kernels::{C32, Rate};
/// use sdrk_proto::Packet;
/// let cfg = CarrierEstimateConfig { fft_size: 256, averages: 4, power: 1, ..Default::default() };
/// let rate = Rate::hz(1_000_000)?;
/// let bytes = CarrierEstimateBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut est = CarrierEstimateBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // A carrier at -50 kHz.
/// let x: Vec<C32> = (0..1024)
///     .map(|n| {
///         let p = -core::f64::consts::TAU * 0.05 * n as f64;
///         C32::new(p.cos() as f32, p.sin() as f32)
///     })
///     .collect();
/// let mut out = vec![Packet::default(); 2];
/// est.process(&x, &mut out)?;
/// let f = est.last_figures().unwrap();
/// // Within its precision: the interpolation of the Hann lobe is off by 0.014 bins here.
/// assert!((f.offset_hz.unwrap() + 50_000.0).abs() < f.precision_hz.unwrap());
/// assert!(f.resolved);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct CarrierEstimateBlock<S: Storage> {
    config: CarrierEstimateConfig,
    rate: Rate,
    fs: f64,
    decimals: usize,
    engine: LineEngine<S>,
    /// The samples of the current segment.
    seg: S::Buf<C32>,
    /// The last sample of the previous segment, where it is finite.
    prev: Option<C32>,
    /// `R1` of the added segments of the estimate.
    r1: (f64, f64),
    fill: usize,
    segments: usize,
    start: u64,
    last: Option<CarrierFigures>,
    pending: bool,
}

impl<S: Storage> core::fmt::Debug for CarrierEstimateBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CarrierEstimateBlock")
            .field("config", &self.config)
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("carrier_estimate"))
}

/// `P` and `R1` of a segment: eight partial sums per component by the position in the
/// segment, the tree of K-dot_complex-2, the first pair with `prev` (none without it).
#[inline(never)]
#[allow(
    clippy::indexing_slicing,
    reason = "the lanes of arrays of eight, indexed below eight"
)]
fn segment_sums(seg: &[C32], prev: Option<C32>) -> (f32, f32, f32) {
    let mut p = [0.0f32; PARTIALS];
    let mut rr = [0.0f32; PARTIALS];
    let mut ri = [0.0f32; PARTIALS];
    let (Some(&first), Some(rest)) = (seg.first(), seg.get(1..)) else {
        return (0.0, 0.0, 0.0);
    };
    if let Some(q) = prev {
        rr[0] = first.re * q.re + first.im * q.im;
        ri[0] = first.im * q.re - first.re * q.im;
    }
    p[0] = first.re * first.re + first.im * first.im;
    // The pairs (x[n], x[n - 1]) for n = 1 .. N - 1 by n mod 8, in whole groups of eight from
    // n = 8 after the seven of the first group.
    let head_len = (PARTIALS - 1).min(rest.len());
    for (i, (x, q)) in rest.iter().zip(seg).take(head_len).enumerate() {
        let l = i + 1;
        if let (Some(a), Some(b), Some(c)) = (p.get_mut(l), rr.get_mut(l), ri.get_mut(l)) {
            *a += x.re * x.re + x.im * x.im;
            *b += x.re * q.re + x.im * q.im;
            *c += x.im * q.re - x.re * q.im;
        }
    }
    let body = rest.get(head_len..).unwrap_or_default();
    let before = seg.get(head_len..).unwrap_or_default();
    for (xs, qs) in body
        .chunks_exact(PARTIALS)
        .zip(before.chunks_exact(PARTIALS))
    {
        let (Ok(xs), Ok(qs)) = (
            <&[C32; PARTIALS]>::try_from(xs),
            <&[C32; PARTIALS]>::try_from(qs),
        ) else {
            continue;
        };
        for l in 0..PARTIALS {
            let (x, q) = (xs[l], qs[l]);
            p[l] += x.re * x.re + x.im * x.im;
            rr[l] += x.re * q.re + x.im * q.im;
            ri[l] += x.im * q.re - x.re * q.im;
        }
    }
    (
        dot_complex_tree(p),
        dot_complex_tree(rr),
        dot_complex_tree(ri),
    )
}

/// `(g x)^p` times the window into the FFT buffer: `log2 p` complex squarings in `f32`.
#[inline(never)]
fn form(work: &mut [C32], seg: &[C32], window: &[f32], g: f32, power: u32) {
    let sq = |z: C32| {
        let t = z.re * z.im;
        C32::new(z.re * z.re - z.im * z.im, t + t)
    };
    macro_rules! each {
        ($f:expr) => {
            for ((w, x), &h) in work.iter_mut().zip(seg).zip(window) {
                let z = C32::new(g * x.re, g * x.im);
                let y: C32 = $f(z);
                *w = C32::new(y.re * h, y.im * h);
            }
        };
    }
    match power {
        1 => each!(|z| z),
        2 => each!(sq),
        4 => each!(|z| sq(sq(z))),
        _ => each!(|z| sq(sq(sq(z)))),
    }
}

impl<S: Storage> CarrierEstimateBlock<S> {
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`CarrierEstimateConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &CarrierEstimateConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        let fs = rate_in.as_f64();
        let n = config.fft_size;
        let k = u32::try_from(config.averages).map_err(|_| internal())?;
        Ok(Self {
            config: *config,
            rate: rate_in,
            fs,
            decimals: hz_decimals(fs)?,
            engine: LineEngine::new(n, k, storage)?,
            seg: storage.alloc::<C32>(n)?,
            prev: None,
            r1: (0.0, 0.0),
            fill: 0,
            segments: 0,
            start: 0,
            last: None,
            pending: false,
        })
    }

    /// Bytes of storage that [`CarrierEstimateBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`CarrierEstimateConfig::validate`].
    pub fn storage_bytes(config: &CarrierEstimateConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        LineEngine::<S>::plan(config.fft_size, &mut plan)?;
        plan.add::<C32>(config.fft_size)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate over `A N`.
    ///
    /// # Errors
    /// See [`CarrierEstimateConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &CarrierEstimateConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in.scale(Self::bound(config)?)?)
    }

    fn bound(config: &CarrierEstimateConfig) -> Result<Ratio> {
        Ok(Ratio::new(1, (config.averages * config.fft_size) as u64)?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &CarrierEstimateConfig {
        &self.config
    }

    /// The figures of the last record, unrounded.
    pub fn last_figures(&self) -> Option<&CarrierFigures> {
        self.last.as_ref()
    }

    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let (true, Some(f), Some(slot)) = (self.pending, self.last, out.first_mut()) else {
            return Ok(0);
        };
        let mut j = JsonBuf::new();
        // Cannot fail: the longest record is 189 bytes (tested).
        f.write(&mut j, self.decimals).map_err(|_| internal())?;
        *slot = Packet::new(f.index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)?;
        self.pending = false;
        Ok(1)
    }

    /// Ends a segment: its sums, and where its power is finite and not silent its transform
    /// into the periodogram and its `R1` into the centroid.
    #[inline(never)]
    fn segment_end(&mut self) -> Result<()> {
        let seg = self.seg.as_ref();
        let (p, rr, ri) = segment_sums(seg, self.prev);
        let last = seg.last().copied();
        self.prev = last.filter(|v| v.re.is_finite() && v.im.is_finite());
        let p = f64::from(p);
        let n = seg.len() as f64;
        if !p.is_finite() {
            self.engine.bad += 1;
            return Ok(());
        }
        if p / n < SILENT {
            return Ok(());
        }
        let g = libm::sqrt(n / p) as f32;
        let e = &mut self.engine;
        form(
            e.work.as_mut(),
            seg,
            e.window.as_ref(),
            g,
            self.config.power,
        );
        self.engine.add_segment()?;
        self.r1.0 += f64::from(rr);
        self.r1.1 += f64::from(ri);
        Ok(())
    }

    /// Ends an estimate: the spectrum, the line, the candidates and the figures of its record.
    #[inline(never)]
    fn estimate_end(&mut self) {
        let c = self.config;
        let n = c.fft_size;
        let fs = self.fs;
        let p = f64::from(c.power);
        let bin_hz = fs / n as f64;
        let mut f = CarrierFigures {
            index: self.start,
            n: (c.averages * n) as u64,
            power: c.power,
            bin_hz,
            offset_hz: None,
            precision_hz: None,
            strength_db: None,
            centroid_hz: None,
            resolved: false,
            bad: self.engine.bad,
        };
        if self.engine.used > 0 {
            let (re, im) = self.r1;
            if re.is_finite() && im.is_finite() && (re != 0.0 || im != 0.0) {
                f.centroid_hz = Some(fs * libm::atan2(im, re) / core::f64::consts::TAU);
            }
            self.engine.spectrum(false);
            // The bins of the search: all, or those within p max_offset_hz.
            let limit = p * c.max_offset_hz;
            let restricted = c.max_offset_hz > 0.0 && limit < fs / 2.0;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "below N / 2"
            )]
            let search = if restricted {
                Search::Around {
                    k: (libm::floor(limit * n as f64 / fs) as usize).min(n / 2 - 1),
                }
            } else {
                Search::Circular
            };
            let peaks = self.engine.search(search, 1);
            if let Some(top) = peaks.as_slice().first() {
                f.strength_db = strength_db(top.r);
                if f.strength_db.is_some_and(|s| s >= c.min_strength_db) {
                    let signed = if top.bin < n / 2 {
                        top.bin as f64
                    } else {
                        top.bin as f64 - n as f64
                    };
                    let fp = wrap((signed + self.engine.refine(top.bin, search)) * bin_hz, fs);
                    f.precision_hz = self.engine.precision_bins(top.r).map(|b| b * bin_hz / p);
                    let (chosen, resolved) = self.resolve(fp, restricted, f.centroid_hz);
                    f.offset_hz = Some(chosen - c.tone_hz);
                    f.resolved = resolved;
                }
            }
        }
        self.engine.clear();
        self.r1 = (0.0, 0.0);
        self.last = Some(f);
        self.pending = true;
        self.start += f.n;
    }

    /// The candidate of the line `fp` of `x^p` and whether the `1 / p` ambiguity is resolved.
    /// With the search restricted to `p max_offset_hz` the line leaves one candidate, `fp / p`.
    fn resolve(&self, fp: f64, restricted: bool, centroid: Option<f64>) -> (f64, bool) {
        let fs = self.fs;
        let power = self.config.power;
        let p = f64::from(power);
        if power == 1 || restricted {
            return (fp / p, true);
        }
        let max = self.config.max_offset_hz;
        let mut best: Option<(f64, f64)> = None;
        let mut count = 0u32;
        for j in 0..power {
            let cj = wrap(fp / p + f64::from(j) * fs / p, fs);
            if max > 0.0 && cj.abs() > max {
                continue;
            }
            count += 1;
            // The distance on the circle of fs to the centroid, or |c_j| without one.
            let d = centroid.map_or(cj.abs(), |m| wrap(cj - m, fs).abs());
            let better = best.is_none_or(|(bc, bd)| d < bd || (d == bd && cj.abs() < bc.abs()));
            if better {
                best = Some((cj, d));
            }
        }
        match best {
            Some((cj, _)) if count == 1 => (cj, true),
            Some((cj, d)) => (cj, centroid.is_some() && d <= fs / (4.0 * p)),
            None => (fp / p, false),
        }
    }
}

impl<S: Storage> Block for CarrierEstimateBlock<S> {
    type In = C32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        let mut consumed = 0usize;
        let n = self.config.fft_size;
        while !self.pending && consumed < input.len() {
            let take = (n - self.fill).min(input.len() - consumed);
            let x = head(tail(input, consumed)?, take)?;
            super::head_mut(super::tail_mut(self.seg.as_mut(), self.fill)?, take)?
                .copy_from_slice(x);
            self.fill += take;
            consumed += take;
            if self.fill == n {
                self.fill = 0;
                self.segment_end()?;
                self.segments += 1;
                if self.segments == self.config.averages {
                    self.segments = 0;
                    self.estimate_end();
                    produced += self.flush(output.get_mut(produced..).ok_or_else(internal)?)?;
                }
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        let r = Self::bound(&self.config).unwrap_or(Ratio::ONE);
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
        self.engine.clear();
        self.prev = None;
        self.r1 = (0.0, 0.0);
        self.fill = 0;
        self.segments = 0;
        self.start = 0;
        self.last = None;
        self.pending = false;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        let mut c = self.config;
        c.put(name, value)?;
        c.validate(self.rate)?;
        self.config = c;
        Ok(())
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
        let w = -4_294_967_296.0;
        let f = CarrierFigures {
            index: 0,
            n: 268_435_456,
            power: 8,
            bin_hz: w,
            offset_hz: Some(w),
            precision_hz: Some(w),
            strength_db: Some(-999.9),
            centroid_hz: Some(w),
            resolved: false,
            bad: 4096,
        };
        let mut j = JsonBuf::new();
        f.write(&mut j, 0).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"carrier\",\"n\":268435456,\"power\":8,\"bin_hz\":-4294967296,\
              \"offset_hz\":-4294967296,\"precision_hz\":-4294967296,\"strength_db\":-999.9,\
              \"centroid_hz\":-4294967296,\"resolved\":false,\"bad\":4096}"
        );
        assert_eq!(j.as_bytes().len(), 189);
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert!(v.is_object());
    }

    #[test]
    fn frequencies_wrap_into_the_half_open_band() {
        assert_eq!(wrap(0.5, 1.0), -0.5);
        assert_eq!(wrap(-0.5, 1.0), -0.5);
        assert!((wrap(0.7, 1.0) + 0.3).abs() < 1e-12);
        assert!((wrap(-1.2, 1.0) + 0.2).abs() < 1e-12);
    }
}
