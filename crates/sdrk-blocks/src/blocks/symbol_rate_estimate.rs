//! `symbol_rate_estimate`: the symbol rate of a `c32` stream from the lines of `|x|^2` or of the
//! delay product `x[n] conj(x[n - lag])` (the cyclic autocorrelation at one lag), their strength
//! and the runner-up lines, as JSON records. The line engine is `line_spectrum`.

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::line_spectrum::{
    LINE_MAX_AVERAGES, LINE_MAX_FFT, LINE_MAX_LINES, LINE_MIN_FFT, LineEngine, Search,
    check_segments, hz_decimals, strength_db,
};
use super::noise_floor::check_f64;
use super::record::{db, hz};
use super::{check_count, head, head_mut, tail, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// The largest `fft_size`.
pub const SYMBOL_RATE_ESTIMATE_MAX_FFT: usize = LINE_MAX_FFT;
/// The smallest `fft_size`.
pub const SYMBOL_RATE_ESTIMATE_MIN_FFT: usize = LINE_MIN_FFT;
/// The most segments per estimate.
pub const SYMBOL_RATE_ESTIMATE_MAX_AVERAGES: usize = LINE_MAX_AVERAGES;
/// The largest `lag`.
pub const SYMBOL_RATE_ESTIMATE_MAX_LAG: usize = 4096;
/// The most `line` records of an estimate.
pub const SYMBOL_RATE_ESTIMATE_MAX_LINES: usize = LINE_MAX_LINES;
/// The fewest bins of the search range.
const MIN_RANGE: usize = 8;
/// The lowest bin of the search (the neighbours and the floor of bin 3 reach bin 1).
const LOWEST_BIN: usize = 3;
/// The highest frequency of a parameter, `2^31` Hz (half the highest rate).
const MAX_HZ: f64 = 2_147_483_648.0;

const NONLINEARITIES: &[&str] = &["power", "delay_product"];

/// Description of the `symbol_rate_estimate` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "symbol_rate_estimate",
    summary: "Estimates the symbol rate of a c32 stream from the spectral lines of the power or of a delay product.",
    details: "A sink of the stream. Segment s holds the samples s N .. (s + 1) N - 1 (N = \
        fft_size, counted from the start); an estimate averages A = averages segments. The \
        transform of a segment is y = |x|^2 (nonlinearity power) or y = x[n] conj(x[n - lag]) \
        (delay_product, the cyclic autocorrelation at one lag: its line is stronger for small \
        roll-offs and it exists for FSK and GMSK, whose |x|^2 has none), less its mean, times a \
        periodic Hann window; the power of its FFT is added to the periodogram, and a segment \
        whose mean is not finite is not added (bad). The spectrum S of an estimate is folded \
        over the sign and searched from bin max(3, ceil(min_rate_hz N / fs)) to N / 2 - 2 or \
        floor(max_rate_hz N / fs): a local maximum (above its left and not below its right \
        neighbour) has the strength r = S / F over its local floor F, the lower median of the \
        bins k - 32 .. k + 32 without k - 2 .. k + 2 within the range, corrected to the mean of \
        a bin by the gamma model of A (power) or 2 A (delay_product) averages; the maxima are \
        ranked by r, a maximum within two bins of a stronger one is dropped, and those with \
        strength_db = 10 log10 r of at least min_strength_db are the lines, at most max_lines. \
        The frequency of a line comes from the parabola through the logarithms of its three \
        bins. The strongest line is the symbol rate (which one is the rate is the reading of \
        the consumer when it is a harmonic). Per estimate a record {type rate, n (A N), bin_hz \
        (fs / N), rate_hz, precision_hz ((fs / N) sqrt(0.36 / (K (r - 1)) + 0.015^2)), \
        strength_db (of the strongest maximum, also below the threshold), lines, bad} and then \
        one record {type line, k, freq_hz, strength_db} per line by rank, all with the index of \
        the first sample of the estimate; a figure that is not valid is null (rate_hz and \
        precision_hz without a line, precision_hz also above one bin, every real figure but \
        bin_hz when no segment was added). Frequencies have max(0, ceil(log10(1e5 / fs))) \
        decimals. The rate is at most 2^32 Hz. Storage: 24 N bytes for the FFT, the spectrum, \
        the periodogram, the window and the twiddles, 256 bytes for the lines, and for \
        delay_product 8 N for the products of a segment and 8 lag for the history (96 KiB and \
        256 bytes at the defaults).",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "The complex samples of the signal.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "The rate and line records as JSON text packets.",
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
            name: "nonlinearity",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: NONLINEARITIES,
                default: 0,
            },
            typical: "power; delay_product for small roll-offs and constant-envelope signals",
            mutability: Mutability::Build,
            description: "The transform of a segment: power (|x|^2) or delay_product \
                (x[n] conj(x[n - lag])).",
        },
        ParamDesc {
            name: "lag",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 1,
                max: SYMBOL_RATE_ESTIMATE_MAX_LAG as i64,
                default: Some(1),
            },
            typical: "near half a symbol for the strongest line",
            mutability: Mutability::Build,
            description: "The lag of delay_product, 1 to 4096 samples and below fft_size.",
        },
        ParamDesc {
            name: "min_rate_hz",
            unit: Unit::Hz,
            kind: ParamKind::F64 {
                min: 0.0,
                max: MAX_HZ,
                default: Some(0.0),
            },
            typical: "0",
            mutability: Mutability::Runtime,
            description: "The lower end of the search, 0 to fs / 2.",
        },
        ParamDesc {
            name: "max_rate_hz",
            unit: Unit::Hz,
            kind: ParamKind::F64 {
                min: 0.0,
                max: MAX_HZ,
                default: Some(0.0),
            },
            typical: "0: fs / 2",
            mutability: Mutability::Runtime,
            description: "The upper end of the search, 0 to fs / 2; 0 is fs / 2. The range \
                must hold at least 8 bins.",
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
            description: "The strength over the local floor a line needs, 1 to 60 dB.",
        },
        ParamDesc {
            name: "max_lines",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: LINE_MAX_LINES as i64,
                default: Some(4),
            },
            typical: "4",
            mutability: Mutability::Runtime,
            description: "The most line records of an estimate, 1 to 16.",
        },
    ],
    required: &[],
};

/// The transform of a segment of [`SymbolRateEstimateBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SymbolRateEstimateNonlinearity {
    /// `|x|^2`: the cyclic autocorrelation at lag 0.
    #[default]
    Power,
    /// `x[n] conj(x[n - lag])`: the cyclic autocorrelation at lag `lag`.
    DelayProduct,
}

/// Configuration of [`SymbolRateEstimateBlock`].
///
/// ```
/// use sdrk_blocks::{SymbolRateEstimateConfig, SymbolRateEstimateNonlinearity};
/// use sdrk_kernels::Rate;
/// let cfg = SymbolRateEstimateConfig {
///     nonlinearity: SymbolRateEstimateNonlinearity::DelayProduct,
///     lag: 4,
///     ..SymbolRateEstimateConfig::default()
/// };
/// assert!(cfg.validate(Rate::hz(1_000_000)?).is_ok());
/// // A search range of fewer than 8 bins.
/// let narrow = SymbolRateEstimateConfig { min_rate_hz: 1000.0, max_rate_hz: 2000.0, ..cfg };
/// assert!(narrow.validate(Rate::hz(1_000_000)?).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymbolRateEstimateConfig {
    /// `N`, the samples of a segment (a power of two, 64 to 65536).
    pub fft_size: usize,
    /// `A`, the segments per estimate (1 to 4096).
    pub averages: usize,
    /// The transform of a segment.
    pub nonlinearity: SymbolRateEstimateNonlinearity,
    /// The lag of `delay_product` in samples (1 to 4096, below `fft_size`).
    pub lag: usize,
    /// The lower end of the search in Hz (0 to `fs / 2`, runtime).
    pub min_rate_hz: f64,
    /// The upper end of the search in Hz (0 to `fs / 2`, 0 is `fs / 2`; runtime).
    pub max_rate_hz: f64,
    /// The strength a line needs in dB (1 to 60, runtime).
    pub min_strength_db: f64,
    /// The most `line` records (1 to 16, runtime).
    pub max_lines: usize,
}

impl Default for SymbolRateEstimateConfig {
    fn default() -> Self {
        Self {
            fft_size: 4096,
            averages: 16,
            nonlinearity: SymbolRateEstimateNonlinearity::Power,
            lag: 1,
            min_rate_hz: 0.0,
            max_rate_hz: 0.0,
            min_strength_db: 6.0,
            max_lines: 4,
        }
    }
}

impl SymbolRateEstimateConfig {
    /// Checks the configuration against the input rate.
    ///
    /// # Errors
    /// `InvalidParameter` for an `fft_size` that is not a power of two, a `lag` not below
    /// `fft_size`, a search range of fewer than 8 bins or a rate above 2^32 Hz; `OutOfRange`
    /// for a parameter outside its range.
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        let fs = rate_in.as_f64();
        hz_decimals(fs)?;
        check_segments(self.fft_size, self.averages)?;
        check_count("lag", self.lag, 1, SYMBOL_RATE_ESTIMATE_MAX_LAG)?;
        if self.lag >= self.fft_size {
            return Err(Error::InvalidParameter {
                name: "lag",
                reason: "the lag must be below fft_size",
            });
        }
        check_f64("min_rate_hz", self.min_rate_hz, 0.0, fs / 2.0)?;
        check_f64("max_rate_hz", self.max_rate_hz, 0.0, fs / 2.0)?;
        check_f64("min_strength_db", self.min_strength_db, 1.0, 60.0)?;
        check_count("max_lines", self.max_lines, 1, LINE_MAX_LINES)?;
        self.range(fs)?;
        Ok(())
    }

    /// The search range `k_lo ..= k_hi` of the folded spectrum.
    fn range(&self, fs: f64) -> Result<(usize, usize)> {
        let n = self.fft_size;
        let nf = n as f64;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "at most N / 2, checked against fs / 2"
        )]
        let lo = (libm::ceil(self.min_rate_hz * nf / fs) as usize).max(LOWEST_BIN);
        let top = n / 2 - 2;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "at most N / 2, checked against fs / 2"
        )]
        let hi = if self.max_rate_hz == 0.0 {
            top
        } else {
            (libm::floor(self.max_rate_hz * nf / fs) as usize).min(top)
        };
        if hi < lo || hi - lo < MIN_RANGE {
            return Err(Error::InvalidParameter {
                name: "min_rate_hz",
                reason: "the search range must hold at least 8 bins",
            });
        }
        Ok((lo, hi))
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
            "nonlinearity" => {
                self.nonlinearity = if value.as_choice()? == 1 {
                    SymbolRateEstimateNonlinearity::DelayProduct
                } else {
                    SymbolRateEstimateNonlinearity::Power
                };
            }
            "lag" => self.lag = value.as_usize()?,
            "min_rate_hz" => self.min_rate_hz = value.as_f64()?,
            "max_rate_hz" => self.max_rate_hz = value.as_f64()?,
            "min_strength_db" => self.min_strength_db = value.as_f64()?,
            "max_lines" => self.max_lines = value.as_usize()?,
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
            "nonlinearity" => Ok(ParamValue::Choice(match self.nonlinearity {
                SymbolRateEstimateNonlinearity::Power => 0,
                SymbolRateEstimateNonlinearity::DelayProduct => 1,
            })),
            "lag" => Ok(int(self.lag)),
            "min_rate_hz" => Ok(ParamValue::F64(self.min_rate_hz)),
            "max_rate_hz" => Ok(ParamValue::F64(self.max_rate_hz)),
            "min_strength_db" => Ok(ParamValue::F64(self.min_strength_db)),
            "max_lines" => Ok(int(self.max_lines)),
            _ => unknown(),
        }
    }

    fn is_delay(&self) -> bool {
        self.nonlinearity == SymbolRateEstimateNonlinearity::DelayProduct
    }

    /// The gamma order of the floor: `A` for the real `|x|^2`, `2 A` for the delay product.
    fn gamma_order(&self) -> u32 {
        let a = u32::try_from(self.averages).unwrap_or(u32::MAX);
        if self.is_delay() { 2 * a } else { a }
    }
}

/// The figures of a `rate` record, unrounded; `None` for a figure that is not valid or not
/// finite (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymbolRateFigures {
    /// The first sample of the estimate (the packet index).
    pub index: u64,
    /// Its samples, `A N`.
    pub n: u64,
    /// The bin, `fs / N`, in Hz.
    pub bin_hz: f64,
    /// The frequency of the strongest line, in Hz.
    pub rate_hz: Option<f64>,
    /// Its precision, in Hz.
    pub precision_hz: Option<f64>,
    /// The strength of the strongest local maximum over its floor, in dB.
    pub strength_db: Option<f64>,
    /// The `line` records that follow.
    pub lines: u32,
    /// The segments not added (not finite).
    pub bad: u32,
}

/// The figures of a `line` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymbolRateLineFigures {
    /// The rank, 0 the rate line.
    pub k: u32,
    /// The frequency of the line, in Hz.
    pub freq_hz: f64,
    /// Its strength over the local floor, in dB.
    pub strength_db: f64,
}

impl SymbolRateFigures {
    fn write(&self, j: &mut JsonBuf, d: usize) -> core::fmt::Result {
        let nan = |v: Option<f64>| v.unwrap_or(f64::NAN);
        write!(j, "{{\"type\":\"rate\",\"n\":{},", self.n)?;
        hz(j, "bin_hz", self.bin_hz, d)?;
        j.write_char(',')?;
        hz(j, "rate_hz", nan(self.rate_hz), d)?;
        j.write_char(',')?;
        hz(j, "precision_hz", nan(self.precision_hz), d)?;
        j.write_char(',')?;
        db(j, "strength_db", nan(self.strength_db))?;
        write!(j, ",\"lines\":{},\"bad\":{}}}", self.lines, self.bad)
    }
}

impl SymbolRateLineFigures {
    fn write(&self, j: &mut JsonBuf, d: usize) -> core::fmt::Result {
        write!(j, "{{\"type\":\"line\",\"k\":{},", self.k)?;
        hz(j, "freq_hz", self.freq_hz, d)?;
        j.write_char(',')?;
        db(j, "strength_db", self.strength_db)?;
        j.write_char('}')
    }
}

/// The kind `symbol_rate_estimate`: the rate and line records of
/// `docs/blocks/symbol_rate_estimate.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, SymbolRateEstimateBlock, SymbolRateEstimateConfig};
/// use sdrk_kernels::{C32, Rate};
/// use sdrk_proto::Packet;
/// let cfg = SymbolRateEstimateConfig { fft_size: 256, averages: 4, ..Default::default() };
/// let rate = Rate::hz(1_000_000)?;
/// let bytes = SymbolRateEstimateBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut est = SymbolRateEstimateBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // An envelope that pulses at 62.5 kHz (16 samples): a line in bin 16.
/// let x: Vec<C32> = (0..1024)
///     .map(|n| C32::new(1.0 + 0.5 * (core::f32::consts::TAU * n as f32 / 16.0).cos(), 0.0))
///     .collect();
/// let mut out = vec![Packet::default(); 8];
/// let p = est.process(&x, &mut out)?;
/// assert_eq!(p.consumed, 1024);
/// let f = est.last_figures().unwrap();
/// assert!((f.rate_hz.unwrap() - 62_500.0).abs() < 100.0);
/// assert!(out[0].data().starts_with(b"{\"type\":\"rate\",\"n\":1024,\"bin_hz\":3906,"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SymbolRateEstimateBlock<S: Storage> {
    config: SymbolRateEstimateConfig,
    rate: Rate,
    fs: f64,
    decimals: usize,
    engine: LineEngine<S>,
    /// The products of the current segment (`delay_product`).
    seg: S::Buf<C32>,
    delay: Option<DifferentialState<S::Buf<C32>>>,
    /// The samples of the current segment so far, the segments of the current estimate.
    fill: usize,
    segments: usize,
    /// The first sample of the current estimate.
    start: u64,
    last: Option<SymbolRateFigures>,
    /// The frequency and the strength of each line of the last estimate, by rank (in the
    /// storage, which keeps the block small).
    lines: S::Buf<f64>,
    /// The next packet of the last estimate to write (0 its summary); `None` when it is done.
    next: Option<usize>,
}

impl<S: Storage> core::fmt::Debug for SymbolRateEstimateBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SymbolRateEstimateBlock")
            .field("config", &self.config)
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("symbol_rate_estimate"))
}

impl<S: Storage> SymbolRateEstimateBlock<S> {
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`SymbolRateEstimateConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &SymbolRateEstimateConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        let fs = rate_in.as_f64();
        let n = config.fft_size;
        let engine = LineEngine::new(n, config.gamma_order(), storage)?;
        let lines = storage.alloc::<f64>(2 * LINE_MAX_LINES)?;
        let (seg, delay) = if config.is_delay() {
            let seg = storage.alloc::<C32>(n)?;
            let hist = storage.alloc::<C32>(config.lag)?;
            (seg, Some(DifferentialState::new(config.lag, 1, hist)?))
        } else {
            (storage.alloc::<C32>(0)?, None)
        };
        Ok(Self {
            config: *config,
            rate: rate_in,
            fs,
            decimals: hz_decimals(fs)?,
            engine,
            seg,
            delay,
            fill: 0,
            segments: 0,
            start: 0,
            last: None,
            lines,
            next: None,
        })
    }

    /// Bytes of storage that [`SymbolRateEstimateBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`SymbolRateEstimateConfig::validate`].
    pub fn storage_bytes(config: &SymbolRateEstimateConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        LineEngine::<S>::plan(config.fft_size, &mut plan)?;
        plan.add::<f64>(2 * LINE_MAX_LINES)?;
        if config.is_delay() {
            plan.add::<C32>(config.fft_size)?;
            plan.add::<C32>(config.lag)?;
        } else {
            plan.add::<C32>(0)?;
        }
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound `17 / (A N)`.
    ///
    /// # Errors
    /// See [`SymbolRateEstimateConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &SymbolRateEstimateConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in.scale(Self::bound(config)?)?)
    }

    fn bound(config: &SymbolRateEstimateConfig) -> Result<Ratio> {
        let span = (config.averages * config.fft_size) as u64;
        Ok(Ratio::new(1 + LINE_MAX_LINES as u64, span)?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &SymbolRateEstimateConfig {
        &self.config
    }

    /// The figures of the last `rate` record, unrounded.
    pub fn last_figures(&self) -> Option<&SymbolRateFigures> {
        self.last.as_ref()
    }

    /// The figures of the `line` record `k` of the last estimate (by rank, 0 the rate line),
    /// unrounded.
    pub fn line_figures(&self, k: usize) -> Option<SymbolRateLineFigures> {
        if k >= self.last.map_or(0, |f| f.lines as usize) {
            return None;
        }
        let v = self.lines.as_ref().get(2 * k..2 * k + 2)?;
        Some(SymbolRateLineFigures {
            k: u32::try_from(k).ok()?,
            freq_hz: *v.first()?,
            strength_db: *v.get(1)?,
        })
    }

    /// Writes the waiting records of the last estimate into `out`; returns the number written.
    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let (Some(f), Some(mut i)) = (self.last, self.next) else {
            return Ok(0);
        };
        let total = 1 + f.lines as usize;
        let mut produced = 0;
        while i < total {
            let Some(slot) = out.get_mut(produced) else {
                break;
            };
            let mut j = JsonBuf::new();
            // Cannot fail: the longest records are 142 and 65 bytes (tested).
            let fits = if i == 0 {
                f.write(&mut j, self.decimals)
            } else {
                self.line_figures(i - 1)
                    .ok_or(core::fmt::Error)
                    .and_then(|l| l.write(&mut j, self.decimals))
            };
            fits.map_err(|_| internal())?;
            *slot = Packet::new(f.index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)?;
            produced += 1;
            i += 1;
        }
        self.next = (i < total).then_some(i);
        Ok(produced)
    }

    /// Takes the samples `x` of the current segment into its transform.
    fn take(&mut self, x: &[C32]) -> Result<()> {
        let at = self.fill;
        if let Some(state) = self.delay.as_mut() {
            let y = head_mut(super::tail_mut(self.seg.as_mut(), at)?, x.len())?;
            Sdrk.differential_detect(state, x, y)?;
        } else {
            let y = head_mut(super::tail_mut(self.engine.pw.as_mut(), at)?, x.len())?;
            <Sdrk as MagSq<C32>>::mag_sq(&Sdrk, x, y)?;
        }
        Ok(())
    }

    /// Ends a segment: its mean (`f64`, ascending), the windowed transform less the mean into the
    /// FFT buffer and its power into the periodogram; a segment whose mean is not finite counts
    /// in `bad`.
    #[inline(never)]
    fn segment_end(&mut self) -> Result<()> {
        let n = self.engine.len() as f64;
        let e = &mut self.engine;
        let finite = if self.delay.is_some() {
            let (re, im) = self
                .seg
                .as_ref()
                .iter()
                .fold((0.0f64, 0.0f64), |(a, b), y| {
                    (a + f64::from(y.re), b + f64::from(y.im))
                });
            let mu = C32::new((re / n) as f32, (im / n) as f32);
            if mu.re.is_finite() && mu.im.is_finite() {
                for ((w, y), &h) in e
                    .work
                    .as_mut()
                    .iter_mut()
                    .zip(self.seg.as_ref())
                    .zip(e.window.as_ref())
                {
                    *w = C32::new((y.re - mu.re) * h, (y.im - mu.im) * h);
                }
                true
            } else {
                false
            }
        } else {
            let sum = e.pw.as_ref().iter().fold(0.0f64, |a, &y| a + f64::from(y));
            let mu = (sum / n) as f32;
            if mu.is_finite() {
                for ((w, &y), &h) in e
                    .work
                    .as_mut()
                    .iter_mut()
                    .zip(e.pw.as_ref())
                    .zip(e.window.as_ref())
                {
                    *w = C32::new((y - mu) * h, 0.0);
                }
                true
            } else {
                false
            }
        };
        if finite {
            self.engine.add_segment()?;
        } else {
            self.engine.bad += 1;
        }
        Ok(())
    }

    /// Ends an estimate: the folded spectrum, the search and the figures of its records.
    #[inline(never)]
    fn estimate_end(&mut self) -> Result<()> {
        let c = self.config;
        let n = c.fft_size;
        let bin_hz = self.fs / n as f64;
        let mut f = SymbolRateFigures {
            index: self.start,
            n: (c.averages * n) as u64,
            bin_hz,
            rate_hz: None,
            precision_hz: None,
            strength_db: None,
            lines: 0,
            bad: self.engine.bad,
        };
        if self.engine.used > 0 {
            self.engine.spectrum(true);
            let (lo, hi) = c.range(self.fs)?;
            let search = Search::Folded { lo, hi };
            let peaks = self.engine.search(search, c.max_lines);
            let list = peaks.as_slice();
            f.strength_db = list.first().and_then(|p| strength_db(p.r));
            let mut lines = 0usize;
            for p in list {
                let Some(s) = strength_db(p.r).filter(|&s| s >= c.min_strength_db) else {
                    continue;
                };
                let freq = (p.bin as f64 + self.engine.refine(p.bin, search)) * bin_hz;
                if lines == 0 {
                    f.rate_hz = Some(freq);
                    f.precision_hz = self.engine.precision_bins(p.r).map(|b| b * bin_hz);
                }
                if let Some(slot) = self.lines.as_mut().get_mut(2 * lines..2 * lines + 2) {
                    slot.copy_from_slice(&[freq, s]);
                    lines += 1;
                }
            }
            f.lines = u32::try_from(lines).unwrap_or(0);
        }
        self.engine.clear();
        self.last = Some(f);
        self.next = Some(0);
        self.start += f.n;
        Ok(())
    }
}

impl<S: Storage> Block for SymbolRateEstimateBlock<S> {
    type In = C32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        let mut consumed = 0usize;
        let n = self.config.fft_size;
        while self.next.is_none() && consumed < input.len() {
            let take = (n - self.fill).min(input.len() - consumed);
            let x = head(tail(input, consumed)?, take)?;
            self.take(x)?;
            self.fill += take;
            consumed += take;
            if self.fill == n {
                self.fill = 0;
                self.segment_end()?;
                self.segments += 1;
                if self.segments == self.config.averages {
                    self.segments = 0;
                    self.estimate_end()?;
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
        if let Some(d) = self.delay.as_mut() {
            d.reset();
        }
        self.fill = 0;
        self.segments = 0;
        self.start = 0;
        self.last = None;
        self.next = None;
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
    fn the_longest_records_fit_and_parse() {
        let w = -4_294_967_296.0;
        let rate = SymbolRateFigures {
            index: 0,
            n: 268_435_456,
            bin_hz: w,
            rate_hz: Some(w),
            precision_hz: Some(w),
            strength_db: Some(-999.9),
            lines: 16,
            bad: 4096,
        };
        let line = SymbolRateLineFigures {
            k: 15,
            freq_hz: w,
            strength_db: -999.9,
        };
        let mut j = JsonBuf::new();
        rate.write(&mut j, 0).unwrap();
        assert_eq!(j.as_bytes().len(), 142);
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert!(v.is_object());
        let mut j = JsonBuf::new();
        line.write(&mut j, 0).unwrap();
        assert_eq!(
            j.as_bytes().len(),
            65,
            "{:?}",
            core::str::from_utf8(j.as_bytes())
        );
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert!(v.is_object());
    }

    #[test]
    fn invalid_figures_are_null() {
        let rate = SymbolRateFigures {
            index: 0,
            n: 65536,
            bin_hz: 244.140_625,
            rate_hz: None,
            precision_hz: None,
            strength_db: Some(3.04),
            lines: 0,
            bad: 0,
        };
        let mut j = JsonBuf::new();
        rate.write(&mut j, 0).unwrap();
        assert_eq!(
            j.as_bytes(),
            b"{\"type\":\"rate\",\"n\":65536,\"bin_hz\":244,\"rate_hz\":null,\"precision_hz\":null,\"strength_db\":3.0,\"lines\":0,\"bad\":0}"
        );
    }
}
