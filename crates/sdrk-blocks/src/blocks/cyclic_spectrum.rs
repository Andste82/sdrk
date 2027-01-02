//! `cyclic_spectrum`: the second-order cyclostationarity of a stream with a significance test
//! against noise, as JSON records: the spectral correlation density by the FFT accumulation
//! method (`method: fam`, [`CyclicSpectrumBlock`]) with its cyclic frequencies, or the cyclic
//! autocorrelation over the lags (`method: lag`, [`CyclicSpectrumLagBlock`]) with its coherent
//! lags, its fluctuation lags and the symbol period of OFDM from the delay product at the FFT
//! lag. The searches are the profile functions of the line engine (`line_spectrum`).

#![allow(
    clippy::many_single_char_names,
    reason = "the names of the formulas of the specification (P, L, J, K, G, R)"
)]

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
use sdrk_core::window::{Symmetry, hann};
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::line_spectrum::{
    LINE_MAX_LINES, LineEngine, Model, Profile, Search, hz_decimals, strength_db,
};
use super::noise_floor::{check_f64, gamma_tail, noise_model_order};
use super::record::{db, hz, num};
use super::{check_count, head, head_mut, tail, tail_mut, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// The most lines per list.
pub const CYCLIC_SPECTRUM_MAX_LINES: usize = LINE_MAX_LINES;
/// The fewest and the most channels of `fam`.
pub const CYCLIC_SPECTRUM_MIN_CHANNELS: usize = 16;
/// The most channels of `fam`.
pub const CYCLIC_SPECTRUM_MAX_CHANNELS: usize = 256;
/// The fewest hops per block of `fam`.
pub const CYCLIC_SPECTRUM_MIN_HOPS: usize = 64;
/// The most hops per block of `fam`.
pub const CYCLIC_SPECTRUM_MAX_HOPS: usize = 4096;
/// The most blocks (`fam`) or segments (`lag`) per estimate.
pub const CYCLIC_SPECTRUM_MAX_AVERAGES: usize = 4096;
/// The smallest `max_lag`.
pub const CYCLIC_SPECTRUM_MIN_LAG: usize = 64;
/// The largest `max_lag`: the transform of `2 M` points is at most the largest FFT, 65 536.
pub const CYCLIC_SPECTRUM_MAX_LAG: usize = 32_768;
/// The smallest `cycle_fft_size`.
pub const CYCLIC_SPECTRUM_MIN_CYCLE_FFT: usize = 1024;
/// The largest `cycle_fft_size`.
pub const CYCLIC_SPECTRUM_MAX_CYCLE_FFT: usize = 65_536;
/// The mirrored cyclic bins before the profile of `fam`: the floor of the smallest searched
/// bins reaches 32 bins below them.
const MIRROR: usize = 64;
/// The floor neighbours of a searched cyclic bin that must have enough pairs.
const MIN_FLOOR_PAIRS: usize = 48;
/// The entries of the cache of the gamma medians of `fam`, keyed by the pairs of a bin.
const MEDIANS: usize = 512;
/// The harmonics of the OFDM symbol rate and the strength that enters the fit, in dB.
const HARMONICS: usize = 8;
const HARMONIC_DB: f64 = 6.0;
/// The precision of a line of the engine: `sqrt(0.36 / (K (r - 1)) + 0.015^2)` bins.
const PRECISION_NOISE: f64 = 0.36;
const PRECISION_BIAS: f64 = 0.015;
/// The largest period precision that gives the guard length, in samples.
const GUARD_PRECISION: f64 = 0.25;

const METHODS: &[&str] = &["fam", "lag"];

/// Description of the `cyclic_spectrum` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "cyclic_spectrum",
    summary: "Finds cyclic frequencies and lags of a stream with a significance test against noise: symbol and chip rates, the cyclic prefix of OFDM, code periods.",
    details: "A sink of the stream: one emission mixed near 0 Hz and filtered to its band. Every \
        search forms a profile Z whose values in noise alone are gamma variables of a known \
        order K about a local level, the strength r = Z / F over the local floor F of the line \
        engine (the lower median of the 60 neighbours without +-2, over the median x_K of the \
        order), and a line is significant when the tail Q(K, K r) of noise alone is at most \
        false_alarm / R with R the bins searched (at most false_alarm lines of noise per \
        estimate); strength_db = 10 log10 r, the lines the local maxima ranked by r, one \
        within two bins of a higher one dropped, at most max_lines. method fam: at every hop \
        of L = N' / 4 samples (N' = channels) the FFT of N' samples times a periodic Hann \
        window, turned to the time of the hop by (-j)^(k' m); per block of P = hops hops the \
        power S0 of every channel, the used channels U (at most min_channel_db below the \
        strongest), and for every pair k' >= l' of U the FFT of P points of X_k conj(X_l) g \
        (g periodic Hann): the coherence |Y[q]|^2 / ((P / 2)^2 S0(k) S0(l)) at |q| <= P / 8 is \
        added at the cyclic bin j = (k' - l') P / 4 + q (alpha = j fs / (P L)). Per estimate \
        of B = blocks blocks the profile is the mean coherence per bin, searched over j >= 4 \
        where J, the pairs of the bin, is at least 4 per block in the bin and in 48 of its 60 \
        floor neighbours, with K = max(B, J / 4); records {type cycles, n, lines, channels, \
        bad} and per line {type cycle, k, alpha_hz, freq_hz, coherence, strength_db}. method \
        lag: segments of M = max_lag samples, R_s(tau) = sum_{i < M} x[s M + i + tau] \
        conj(x[s M + i]) for tau 0 .. M by FFTs of 2 M points when the next segment is \
        complete; per estimate of A = averages segments Rc = sum R_s and Rf = sum |R_s|^2; the \
        coherent lags from |Rc|^2 (K = 1) with rho = |Rc(lag)| / Rc(0) and offset_hz = \
        -arg(Rc(lag)) fs / (2 pi lag), the fluctuation lags from Rf (K the segments added), \
        both over min_lag .. M; with N (lag, or the strongest coherent lag of the estimate \
        before) the delay product x[n] conj(x[n - N]) through a line engine of cycle_fft_size \
        gives the harmonics of the OFDM symbol rate, their fit through the origin the period, \
        its precision and guard_len = round(period) - N (with a precision of at most 0.25 \
        samples); records {type cyclic, n, lags, fluctuations, bad}, per line {type lag, k, \
        lag, rho, strength_db, offset_hz} and {type fluctuation, k, lag, strength_db}, then \
        {type ofdm, fft_len, period, period_precision, guard_len, strength_db, harmonics}. A \
        block (segment) with a NaN or an infinity is not added and counts in bad. Every record \
        has the index of the first sample of its estimate. The rate is at most 2^32 Hz.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "The complex samples of one emission near 0 Hz.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "The cycles and cycle records (fam), the cyclic, lag, fluctuation and \
            ofdm records (lag) as JSON text packets.",
    }],
    params: &[
        ParamDesc {
            name: "method",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: METHODS,
                default: 0,
            },
            typical: "fam for rates; lag for OFDM and code periods",
            mutability: Mutability::Build,
            description: "fam: the spectral correlation density; lag: the cyclic \
                autocorrelation over the lags.",
        },
        ParamDesc {
            name: "false_alarm",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: 1e-12,
                max: 1e-2,
                default: Some(1e-6),
            },
            typical: "1e-6",
            mutability: Mutability::Runtime,
            description: "The probability of one line in noise alone per estimate, 1e-12 to \
                1e-2.",
        },
        ParamDesc {
            name: "max_lines",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: CYCLIC_SPECTRUM_MAX_LINES as i64,
                default: Some(8),
            },
            typical: "8",
            mutability: Mutability::Runtime,
            description: "The most line records per list, 1 to 16.",
        },
        ParamDesc {
            name: "channels",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: CYCLIC_SPECTRUM_MIN_CHANNELS as i64,
                max: CYCLIC_SPECTRUM_MAX_CHANNELS as i64,
                default: Some(64),
            },
            typical: "64",
            mutability: Mutability::Build,
            description: "fam: N', the channels, a power of two from 16 to 256; the hop is N' / \
                4.",
        },
        ParamDesc {
            name: "hops",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: CYCLIC_SPECTRUM_MIN_HOPS as i64,
                max: CYCLIC_SPECTRUM_MAX_HOPS as i64,
                default: Some(512),
            },
            typical: "512",
            mutability: Mutability::Build,
            description: "fam: P, the hops per block, a power of two from 64 to 4096.",
        },
        ParamDesc {
            name: "blocks",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: CYCLIC_SPECTRUM_MAX_AVERAGES as i64,
                default: Some(16),
            },
            typical: "16",
            mutability: Mutability::Build,
            description: "fam: B, the blocks per estimate, 1 to 4096.",
        },
        ParamDesc {
            name: "min_channel_db",
            unit: Unit::Decibel,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 60.0,
                default: Some(10.0),
            },
            typical: "10",
            mutability: Mutability::Runtime,
            description: "fam: a channel is used when its power is at most this far below the \
                strongest, 0 to 60 dB.",
        },
        ParamDesc {
            name: "max_lag",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: CYCLIC_SPECTRUM_MIN_LAG as i64,
                max: CYCLIC_SPECTRUM_MAX_LAG as i64,
                default: Some(4096),
            },
            typical: "4096; above the FFT length plus the guard of the OFDM in view",
            mutability: Mutability::Build,
            description: "lag: M, the segment and the largest lag, a power of two from 64 to \
                32768.",
        },
        ParamDesc {
            name: "averages",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: CYCLIC_SPECTRUM_MAX_AVERAGES as i64,
                default: Some(64),
            },
            typical: "64",
            mutability: Mutability::Build,
            description: "lag: A, the segments per estimate, 1 to 4096.",
        },
        ParamDesc {
            name: "min_lag",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 1,
                max: (CYCLIC_SPECTRUM_MAX_LAG / 2) as i64,
                default: Some(16),
            },
            typical: "16, above the correlation of the band filter",
            mutability: Mutability::Runtime,
            description: "lag: the smallest lag searched, 1 to M / 2.",
        },
        ParamDesc {
            name: "cycle_fft_size",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: CYCLIC_SPECTRUM_MIN_CYCLE_FFT as i64,
                max: CYCLIC_SPECTRUM_MAX_CYCLE_FFT as i64,
                default: Some(16_384),
            },
            typical: "16384",
            mutability: Mutability::Build,
            description: "lag: Nc, the FFT of the delay product at the FFT lag, a power of two \
                from 1024 to 65536, at most A M.",
        },
        ParamDesc {
            name: "lag",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: 0,
                max: CYCLIC_SPECTRUM_MAX_LAG as i64,
                default: Some(0),
            },
            typical: "0; the FFT length of a known OFDM",
            mutability: Mutability::Runtime,
            description: "lag: the lag N of the delay product, 0 to M; 0 the strongest \
                coherent lag of the estimate before.",
        },
    ],
    required: &[],
};

/// The variant of `cyclic_spectrum`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CyclicSpectrumMethod {
    /// The spectral correlation density by the FFT accumulation method
    /// ([`CyclicSpectrumBlock`]).
    #[default]
    Fam,
    /// The cyclic autocorrelation over the lags ([`CyclicSpectrumLagBlock`]).
    Lag,
}

/// Configuration of [`CyclicSpectrumBlock`] and [`CyclicSpectrumLagBlock`].
///
/// ```
/// use sdrk_blocks::{CyclicSpectrumConfig, CyclicSpectrumMethod};
/// use sdrk_kernels::Rate;
/// let fs = Rate::hz(1_000_000)?;
/// let cfg = CyclicSpectrumConfig { method: CyclicSpectrumMethod::Lag, ..Default::default() };
/// assert!(cfg.validate(fs).is_ok());
/// // The delay product needs a cycle FFT of at most the samples of an estimate.
/// assert!(CyclicSpectrumConfig { averages: 2, ..cfg }.validate(fs).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CyclicSpectrumConfig {
    /// The variant.
    pub method: CyclicSpectrumMethod,
    /// The probability of one line in noise alone per estimate (1e-12 to 1e-2, runtime).
    pub false_alarm: f64,
    /// The most line records per list (1 to 16, runtime).
    pub max_lines: usize,
    /// `fam`: `N'`, the channels (a power of two, 16 to 256).
    pub channels: usize,
    /// `fam`: `P`, the hops per block (a power of two, 64 to 4096).
    pub hops: usize,
    /// `fam`: `B`, the blocks per estimate (1 to 4096).
    pub blocks: usize,
    /// `fam`: the channels used, in dB below the strongest (0 to 60, runtime).
    pub min_channel_db: f64,
    /// `lag`: `M`, the segment and the largest lag (a power of two, 64 to 32768).
    pub max_lag: usize,
    /// `lag`: `A`, the segments per estimate (1 to 4096).
    pub averages: usize,
    /// `lag`: the smallest lag searched (1 to `M / 2`, runtime).
    pub min_lag: usize,
    /// `lag`: `Nc`, the FFT of the delay product (a power of two, 1024 to 65536, at most
    /// `A M`).
    pub cycle_fft_size: usize,
    /// `lag`: the lag of the delay product, 0 to `M`; 0 the strongest coherent lag of the
    /// estimate before (runtime).
    pub lag: usize,
}

impl Default for CyclicSpectrumConfig {
    fn default() -> Self {
        Self {
            method: CyclicSpectrumMethod::Fam,
            false_alarm: 1e-6,
            max_lines: 8,
            channels: 64,
            hops: 512,
            blocks: 16,
            min_channel_db: 10.0,
            max_lag: 4096,
            averages: 64,
            min_lag: 16,
            cycle_fft_size: 16_384,
            lag: 0,
        }
    }
}

fn power_of_two(name: &'static str, v: usize, min: usize, max: usize) -> Result<()> {
    if !v.is_power_of_two() {
        return Err(Error::InvalidParameter {
            name,
            reason: "must be a power of two",
        });
    }
    check_count(name, v, min, max)
}

impl CyclicSpectrumConfig {
    /// Checks the configuration against the input rate: every range, the powers of two, and
    /// for `lag` `min_lag <= M / 2`, `lag <= M` and `cycle_fft_size <= A M`.
    ///
    /// # Errors
    /// `InvalidParameter` for a size that is not a power of two or a rate above 2^32 Hz;
    /// `OutOfRange` for a parameter outside its range.
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        hz_decimals(rate_in.as_f64())?;
        check_f64("false_alarm", self.false_alarm, 1e-12, 1e-2)?;
        check_count("max_lines", self.max_lines, 1, CYCLIC_SPECTRUM_MAX_LINES)?;
        power_of_two(
            "channels",
            self.channels,
            CYCLIC_SPECTRUM_MIN_CHANNELS,
            CYCLIC_SPECTRUM_MAX_CHANNELS,
        )?;
        power_of_two(
            "hops",
            self.hops,
            CYCLIC_SPECTRUM_MIN_HOPS,
            CYCLIC_SPECTRUM_MAX_HOPS,
        )?;
        check_count("blocks", self.blocks, 1, CYCLIC_SPECTRUM_MAX_AVERAGES)?;
        check_f64("min_channel_db", self.min_channel_db, 0.0, 60.0)?;
        power_of_two(
            "max_lag",
            self.max_lag,
            CYCLIC_SPECTRUM_MIN_LAG,
            CYCLIC_SPECTRUM_MAX_LAG,
        )?;
        check_count("averages", self.averages, 1, CYCLIC_SPECTRUM_MAX_AVERAGES)?;
        power_of_two(
            "cycle_fft_size",
            self.cycle_fft_size,
            CYCLIC_SPECTRUM_MIN_CYCLE_FFT,
            CYCLIC_SPECTRUM_MAX_CYCLE_FFT,
        )?;
        if self.method == CyclicSpectrumMethod::Lag {
            check_count("min_lag", self.min_lag, 1, self.max_lag / 2)?;
            check_count("lag", self.lag, 0, self.max_lag)?;
            check_count(
                "cycle_fft_size",
                self.cycle_fft_size,
                CYCLIC_SPECTRUM_MIN_CYCLE_FFT,
                self.averages * self.max_lag,
            )?;
        } else {
            check_count("min_lag", self.min_lag, 1, CYCLIC_SPECTRUM_MAX_LAG / 2)?;
            check_count("lag", self.lag, 0, CYCLIC_SPECTRUM_MAX_LAG)?;
        }
        Ok(())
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
            "method" => {
                self.method = if value.as_choice()? == 1 {
                    CyclicSpectrumMethod::Lag
                } else {
                    CyclicSpectrumMethod::Fam
                };
            }
            "false_alarm" => self.false_alarm = value.as_f64()?,
            "max_lines" => self.max_lines = value.as_usize()?,
            "channels" => self.channels = value.as_usize()?,
            "hops" => self.hops = value.as_usize()?,
            "blocks" => self.blocks = value.as_usize()?,
            "min_channel_db" => self.min_channel_db = value.as_f64()?,
            "max_lag" => self.max_lag = value.as_usize()?,
            "averages" => self.averages = value.as_usize()?,
            "min_lag" => self.min_lag = value.as_usize()?,
            "cycle_fft_size" => self.cycle_fft_size = value.as_usize()?,
            "lag" => self.lag = value.as_usize()?,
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
            "method" => Ok(ParamValue::Choice(match self.method {
                CyclicSpectrumMethod::Fam => 0,
                CyclicSpectrumMethod::Lag => 1,
            })),
            "false_alarm" => Ok(ParamValue::F64(self.false_alarm)),
            "max_lines" => Ok(int(self.max_lines)),
            "channels" => Ok(int(self.channels)),
            "hops" => Ok(int(self.hops)),
            "blocks" => Ok(int(self.blocks)),
            "min_channel_db" => Ok(ParamValue::F64(self.min_channel_db)),
            "max_lag" => Ok(int(self.max_lag)),
            "averages" => Ok(int(self.averages)),
            "min_lag" => Ok(int(self.min_lag)),
            "cycle_fft_size" => Ok(int(self.cycle_fft_size)),
            "lag" => Ok(int(self.lag)),
            _ => unknown(),
        }
    }

    /// A runtime change: checked, then taken.
    fn change(&mut self, name: &str, value: ParamValue, rate: Rate) -> Result<()> {
        let mut c = *self;
        c.put(name, value)?;
        c.validate(rate)?;
        *self = c;
        Ok(())
    }

    /// The bins of the cyclic profile of `fam`: `j = -P / 8 ..= (N' - 1) P / 4 + P / 8`.
    fn cyclic_bins(&self) -> usize {
        self.channels * self.hops / 4 + 1
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("cyclic_spectrum"))
}

fn packet(index: u64, j: &JsonBuf) -> Result<Packet> {
    Packet::new(index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)
}

fn nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

fn count_u32(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// The sum of `(v - v)` over the values: NaN exactly when one is NaN or infinite.
#[inline]
fn check_of(x: &[C32]) -> f32 {
    let mut c = [0.0f32; 4];
    let mut quads = x.chunks_exact(4);
    for q in &mut quads {
        for (a, v) in c.iter_mut().zip(q) {
            *a += (v.re - v.re) + (v.im - v.im);
        }
    }
    for v in quads.remainder() {
        c[0] += (v.re - v.re) + (v.im - v.im);
    }
    (c[0] + c[1]) + (c[2] + c[3])
}

/// The model of a profile with one gamma order: its median, its order and the tail a line may
/// have at most.
#[derive(Debug, Clone, Copy)]
struct Significance {
    x_k: f64,
    k: f64,
    tail: f64,
}

impl Model for Significance {
    fn x_k(&self, _k: usize) -> f64 {
        self.x_k
    }

    fn accept(&self, _k: usize, r: f64) -> bool {
        gamma_tail(self.k, r) <= self.tail
    }
}

// ------------------------------------------------------------------ the records

/// The figures of a `cycles` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CyclesFigures {
    /// The first sample of the estimate (the packet index).
    pub index: u64,
    /// Its samples, `B P L`.
    pub n: u64,
    /// The significant lines.
    pub lines: u32,
    /// The used channels of the last block added.
    pub channels: u32,
    /// The blocks not added (not finite).
    pub bad: u32,
}

/// The figures of a `cycle` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CycleFigures {
    /// The rank, from 0.
    pub k: u32,
    /// The cyclic frequency, refined, in Hz.
    pub alpha_hz: f64,
    /// The frequency of the strongest pair of the cyclic bin, in Hz.
    pub freq_hz: f64,
    /// The mean coherence of the bin.
    pub coherence: f64,
    /// The strength over the local floor, in dB.
    pub strength_db: f64,
}

/// The figures of a `cyclic` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CyclicFigures {
    /// The first sample of the estimate (the packet index).
    pub index: u64,
    /// Its samples, `A M`.
    pub n: u64,
    /// The significant coherent lags.
    pub lags: u32,
    /// The significant fluctuation lags.
    pub fluctuations: u32,
    /// The segments not added (not finite, or before a segment that is not).
    pub bad: u32,
}

/// The figures of a `lag` or `fluctuation` record, unrounded; `rho` and `offset_hz` are those
/// of a coherent lag (`None` for a fluctuation lag).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LagFigures {
    /// The rank, from 0.
    pub k: u32,
    /// The lag in samples.
    pub lag: u32,
    /// `|Rc(lag)| / Rc(0)`.
    pub rho: Option<f64>,
    /// The strength over the local floor, in dB.
    pub strength_db: f64,
    /// `-arg(Rc(lag)) fs / (2 pi lag)`, in Hz.
    pub offset_hz: Option<f64>,
}

/// The figures of an `ofdm` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OfdmFigures {
    /// The lag of the delay product, `N`.
    pub fft_len: u32,
    /// The symbol period in samples.
    pub period: f64,
    /// Its precision in samples.
    pub period_precision: f64,
    /// `round(period) - N` when the precision is at most 0.25 samples.
    pub guard_len: Option<i64>,
    /// The strength of the fundamental, in dB.
    pub strength_db: f64,
    /// The harmonics in the fit.
    pub harmonics: u32,
}

impl CyclesFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(
            j,
            "{{\"type\":\"cycles\",\"n\":{},\"lines\":{},\"channels\":{},\"bad\":{}}}",
            self.n, self.lines, self.channels, self.bad
        )
    }
}

impl CycleFigures {
    fn write(&self, j: &mut JsonBuf, d: usize) -> core::fmt::Result {
        write!(j, "{{\"type\":\"cycle\",\"k\":{},", self.k)?;
        hz(j, "alpha_hz", self.alpha_hz, d)?;
        j.write_char(',')?;
        hz(j, "freq_hz", self.freq_hz, d)?;
        j.write_char(',')?;
        num(j, "coherence", self.coherence.clamp(0.0, 9.9999), 4)?;
        j.write_char(',')?;
        db(j, "strength_db", self.strength_db)?;
        j.write_char('}')
    }
}

impl CyclicFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(
            j,
            "{{\"type\":\"cyclic\",\"n\":{},\"lags\":{},\"fluctuations\":{},\"bad\":{}}}",
            self.n, self.lags, self.fluctuations, self.bad
        )
    }
}

impl LagFigures {
    fn write_lag(&self, j: &mut JsonBuf, d: usize) -> core::fmt::Result {
        write!(j, "{{\"type\":\"lag\",\"k\":{},\"lag\":{},", self.k, self.lag)?;
        num(j, "rho", nan(self.rho).clamp(0.0, 9.9999), 4)?;
        j.write_char(',')?;
        db(j, "strength_db", self.strength_db)?;
        j.write_char(',')?;
        hz(j, "offset_hz", nan(self.offset_hz), d)?;
        j.write_char('}')
    }

    fn write_fluctuation(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(
            j,
            "{{\"type\":\"fluctuation\",\"k\":{},\"lag\":{},",
            self.k, self.lag
        )?;
        db(j, "strength_db", self.strength_db)?;
        j.write_char('}')
    }
}

impl OfdmFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(j, "{{\"type\":\"ofdm\",\"fft_len\":{},", self.fft_len)?;
        num(j, "period", self.period.clamp(0.0, 999_999.999), 3)?;
        j.write_char(',')?;
        num(
            j,
            "period_precision",
            self.period_precision.clamp(0.0, 999_999.999),
            3,
        )?;
        j.write_str(",\"guard_len\":")?;
        match self.guard_len {
            Some(g) => write!(j, "{g}")?,
            None => j.write_str("null")?,
        }
        j.write_char(',')?;
        db(j, "strength_db", self.strength_db)?;
        write!(j, ",\"harmonics\":{}}}", self.harmonics)
    }
}

// ------------------------------------------------------------------ method fam

/// The model of the cyclic profile of `fam`: per bin its pairs `J`, the order
/// `K = max(B, J / 4)` and its median from the cache, the search and floor conditions.
struct Cyclic<'a> {
    /// The pairs per stored cyclic bin (`j + P / 8`).
    pairs: &'a [u32],
    /// `P / 8`: the stored index of `j = 0`.
    zero: usize,
    /// The blocks added and the fewest pairs of a bin, `4 B`.
    blocks: f64,
    min_pairs: u32,
    /// The cache of the medians: the pairs of the entry and the median.
    keys: &'a [u32],
    medians: &'a [f64],
    tail: f64,
}

impl Cyclic<'_> {
    /// The cyclic bin `j` of a profile index (the profile starts [`MIRROR`] bins below
    /// `j = -P / 8`).
    #[allow(clippy::cast_possible_wrap, reason = "below 2^20")]
    fn j(&self, i: usize) -> isize {
        i as isize - (MIRROR + self.zero) as isize
    }

    /// The pairs of the bin `j`, mirrored below `-P / 8`.
    fn pairs_at(&self, j: isize) -> u32 {
        let stored = if j < -(self.zero as isize) {
            j.unsigned_abs() + self.zero
        } else {
            (j + self.zero as isize).unsigned_abs()
        };
        self.pairs.get(stored).copied().unwrap_or(0)
    }

    fn order(&self, pairs: u32) -> f64 {
        (f64::from(pairs) / 4.0).max(self.blocks)
    }

    /// The median of the order of `pairs`, from the cache or computed.
    fn median(&self, pairs: u32) -> f64 {
        let slot = pairs as usize % MEDIANS;
        if self.keys.get(slot) == Some(&pairs)
            && let Some(&m) = self.medians.get(slot)
        {
            return m;
        }
        noise_model_order(self.order(pairs), 0.5).0
    }

    /// The floor neighbours of the index `i` with enough pairs (none outside the profile).
    fn floor_pairs(&self, i: usize) -> usize {
        (i.saturating_sub(32)..=i + 32)
            .filter(|&t| t.abs_diff(i) > 2 && self.pairs_at(self.j(t)) >= self.min_pairs)
            .count()
    }
}

impl Model for Cyclic<'_> {
    fn x_k(&self, i: usize) -> f64 {
        self.median(self.pairs_at(self.j(i)))
    }

    fn searched(&self, i: usize) -> bool {
        self.j(i) >= 4 && self.pairs_at(self.j(i)) >= self.min_pairs
    }

    fn in_floor(&self, i: usize) -> bool {
        self.pairs_at(self.j(i)) >= self.min_pairs
    }

    fn accept(&self, i: usize, r: f64) -> bool {
        let pairs = self.pairs_at(self.j(i));
        self.floor_pairs(i) >= MIN_FLOOR_PAIRS
            && gamma_tail(self.order(pairs), r) <= self.tail
    }
}

/// The kind `cyclic_spectrum` with `method: fam`: the cycles and cycle records of
/// `docs/blocks/cyclic_spectrum.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, CyclicSpectrumBlock, CyclicSpectrumConfig};
/// use sdrk_kernels::{C32, Rate};
/// use sdrk_proto::Packet;
/// let rate = Rate::hz(1_000_000)?;
/// let cfg = CyclicSpectrumConfig { channels: 16, hops: 64, blocks: 2, ..Default::default() };
/// let bytes = CyclicSpectrumBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut b = CyclicSpectrumBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // Silence: no channel, no line.
/// let x = vec![C32::default(); 2 * 64 * 4 + 12];
/// let mut out = vec![Packet::default(); 4];
/// assert_eq!(b.process(&x, &mut out)?.produced, 1);
/// assert_eq!(out[0].data(), b"{\"type\":\"cycles\",\"n\":512,\"lines\":0,\"channels\":0,\"bad\":0}");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct CyclicSpectrumBlock<S: Storage> {
    config: CyclicSpectrumConfig,
    rate: Rate,
    fs: f64,
    decimals: usize,
    /// The last `N'` samples and how many of them are new.
    buf: S::Buf<C32>,
    have: usize,
    /// NaN when a sample of the current block is not finite.
    check: f32,
    /// The FFT of a hop and its plan, the window.
    work: S::Buf<C32>,
    plan: FftPlan<C32, S::Buf<C32>>,
    window: S::Buf<f32>,
    /// `X[k][m]` of the current block, channel by channel.
    x: S::Buf<C32>,
    /// The pair product and its plan, the window of `P`.
    pair: S::Buf<C32>,
    pair_plan: FftPlan<C32, S::Buf<C32>>,
    taper: S::Buf<f32>,
    s0: S::Buf<f32>,
    /// Per stored cyclic bin: the sum of the coherence, the pairs, the largest coherence and
    /// the `k' + l'` of its pair.
    sum: S::Buf<f32>,
    pairs: S::Buf<u32>,
    best: S::Buf<f32>,
    best_at: S::Buf<i16>,
    /// The profile with the mirrored bins before it.
    profile: S::Buf<f32>,
    keys: S::Buf<u32>,
    medians: S::Buf<f64>,
    /// The figures of the lines of the last estimate: alpha, freq, coherence, strength.
    lines: S::Buf<f64>,
    /// The hop since construction or reset, the blocks of the estimate (added, bad).
    hop: u64,
    used: u32,
    bad: u32,
    channels: u32,
    start: u64,
    last: Option<CyclesFigures>,
    next: Option<usize>,
}

impl<S: Storage> core::fmt::Debug for CyclicSpectrumBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CyclicSpectrumBlock")
            .field("config", &self.config)
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> CyclicSpectrumBlock<S> {
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`CyclicSpectrumConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &CyclicSpectrumConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        let fs = rate_in.as_f64();
        let (n, p, bins) = (config.channels, config.hops, config.cyclic_bins());
        let buf = storage.alloc::<C32>(n)?;
        let work = storage.alloc::<C32>(n)?;
        let plan = FftPlan::new(n, storage.alloc::<C32>(n / 2)?)?;
        let mut window = storage.alloc::<f32>(n)?;
        hann(window.as_mut(), Symmetry::Periodic)?;
        let x = storage.alloc::<C32>(n * p)?;
        let pair = storage.alloc::<C32>(p)?;
        let pair_plan = FftPlan::new(p, storage.alloc::<C32>(p / 2)?)?;
        let mut taper = storage.alloc::<f32>(p)?;
        hann(taper.as_mut(), Symmetry::Periodic)?;
        Ok(Self {
            config: *config,
            rate: rate_in,
            fs,
            decimals: hz_decimals(fs)?,
            buf,
            have: 0,
            check: 0.0,
            work,
            plan,
            window,
            x,
            pair,
            pair_plan,
            taper,
            s0: storage.alloc::<f32>(n)?,
            sum: storage.alloc::<f32>(bins)?,
            pairs: storage.alloc::<u32>(bins)?,
            best: storage.alloc::<f32>(bins)?,
            best_at: storage.alloc::<i16>(bins)?,
            profile: storage.alloc::<f32>(bins + MIRROR)?,
            keys: storage.alloc::<u32>(MEDIANS)?,
            medians: storage.alloc::<f64>(MEDIANS)?,
            lines: storage.alloc::<f64>(4 * CYCLIC_SPECTRUM_MAX_LINES)?,
            hop: 0,
            used: 0,
            bad: 0,
            channels: 0,
            start: 0,
            last: None,
            next: None,
        })
    }

    /// Bytes of storage that [`CyclicSpectrumBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`CyclicSpectrumConfig::validate`].
    pub fn storage_bytes(config: &CyclicSpectrumConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let (n, p, bins) = (config.channels, config.hops, config.cyclic_bins());
        let mut plan = Plan::default();
        plan.add::<C32>(n)?;
        plan.add::<C32>(n)?;
        plan.add::<C32>(n / 2)?;
        plan.add::<f32>(n)?;
        plan.add::<C32>(n * p)?;
        plan.add::<C32>(p)?;
        plan.add::<C32>(p / 2)?;
        plan.add::<f32>(p)?;
        plan.add::<f32>(n)?;
        plan.add::<f32>(bins)?;
        plan.add::<u32>(bins)?;
        plan.add::<f32>(bins)?;
        plan.add::<i16>(bins)?;
        plan.add::<f32>(bins + MIRROR)?;
        plan.add::<u32>(MEDIANS)?;
        plan.add::<f64>(MEDIANS)?;
        plan.add::<f64>(4 * CYCLIC_SPECTRUM_MAX_LINES)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound `17 / (B P L)`.
    ///
    /// # Errors
    /// See [`CyclicSpectrumConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &CyclicSpectrumConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in.scale(Self::bound(config)?)?)
    }

    fn samples(config: &CyclicSpectrumConfig) -> u64 {
        (config.blocks * config.hops * (config.channels / 4)) as u64
    }

    fn bound(config: &CyclicSpectrumConfig) -> Result<Ratio> {
        Ok(Ratio::new(
            1 + CYCLIC_SPECTRUM_MAX_LINES as u64,
            Self::samples(config),
        )?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &CyclicSpectrumConfig {
        &self.config
    }

    /// The figures of the last `cycles` record, unrounded.
    pub fn last_figures(&self) -> Option<&CyclesFigures> {
        self.last.as_ref()
    }

    /// The figures of line `k` of the last estimate, unrounded.
    pub fn line_figures(&self, k: usize) -> Option<CycleFigures> {
        if k >= self.last?.lines as usize {
            return None;
        }
        let v = self.lines.as_ref().get(4 * k..4 * k + 4)?;
        Some(CycleFigures {
            k: count_u32(k),
            alpha_hz: *v.first()?,
            freq_hz: *v.get(1)?,
            coherence: *v.get(2)?,
            strength_db: *v.get(3)?,
        })
    }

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
            // Cannot fail: the longest records are 85 and 108 bytes (tested).
            if i == 0 {
                f.write(&mut j).map_err(|_| internal())?;
            } else {
                let l = self.line_figures(i - 1).ok_or_else(internal)?;
                l.write(&mut j, self.decimals).map_err(|_| internal())?;
            }
            *slot = packet(f.index, &j)?;
            produced += 1;
            i += 1;
        }
        self.next = (i < total).then_some(i);
        Ok(produced)
    }

    /// The hop of the `N'` samples in the buffer: windowed, transformed, turned to the time of
    /// the hop and stored at its place in the block.
    #[inline(never)]
    fn take_hop(&mut self) -> Result<()> {
        let p = self.config.hops;
        self.check += check_of(self.buf.as_ref());
        for ((w, v), &h) in self
            .work
            .as_mut()
            .iter_mut()
            .zip(self.buf.as_ref())
            .zip(self.window.as_ref())
        {
            *w = C32::new(v.re * h, v.im * h);
        }
        Sdrk.fft(
            &self.plan,
            self.work.as_mut(),
            Direction::Forward,
            Scaling::Default,
        )?;
        let m = usize::try_from(self.hop % p as u64).map_err(|_| internal())?;
        let turn = self.hop % 4;
        let x = self.x.as_mut();
        for (k, &v) in self.work.as_ref().iter().enumerate() {
            // The rotation (-j)^(k' m) with the signed k': k' m mod 4 from k m mod 4, since
            // k' = k - N' and N' is a multiple of 4.
            let r = (k as u64 * turn) % 4;
            let y = match r {
                0 => v,
                1 => C32::new(v.im, -v.re),
                2 => C32::new(-v.re, -v.im),
                _ => C32::new(-v.im, v.re),
            };
            if let Some(slot) = x.get_mut(k * p + m) {
                *slot = y;
            }
        }
        self.hop += 1;
        Ok(())
    }

    /// The signed index of channel `k`.
    #[allow(clippy::cast_possible_wrap, reason = "at most 256")]
    fn signed(&self, k: usize) -> isize {
        let n = self.config.channels;
        if k < n / 2 { k as isize } else { k as isize - n as isize }
    }

    /// Ends a block: the power of the channels, the used channels and the pairs into the
    /// cyclic bins; a block with a sample that is not finite counts in `bad`.
    #[inline(never)]
    fn block_end(&mut self) -> Result<()> {
        if core::mem::replace(&mut self.check, 0.0).is_nan() {
            self.bad += 1;
            return Ok(());
        }
        let (n, p) = (self.config.channels, self.config.hops);
        let pf = p as f64;
        let mut max = 0.0f32;
        for (k, s) in self.s0.as_mut().iter_mut().enumerate() {
            let row = self.x.as_ref().get(k * p..(k + 1) * p).unwrap_or_default();
            let sum = row.iter().fold(0.0f64, |a, v| {
                a + f64::from(v.re) * f64::from(v.re) + f64::from(v.im) * f64::from(v.im)
            });
            #[allow(clippy::cast_possible_truncation, reason = "the mean power in f32")]
            let mean = (sum / pf) as f32;
            *s = mean;
            max = max.max(mean);
        }
        #[allow(clippy::cast_possible_truncation, reason = "a threshold in f32")]
        let level = (f64::from(max) * libm::pow(10.0, -self.config.min_channel_db / 10.0)) as f32;
        let used = |s: f32| s > 0.0 && s >= level && s.is_finite();
        let mut channels = 0u32;
        for k in 0..n {
            let sk = self.s0.as_ref().get(k).copied().unwrap_or(0.0);
            if !used(sk) {
                continue;
            }
            channels += 1;
            for l in 0..n {
                let sl = self.s0.as_ref().get(l).copied().unwrap_or(0.0);
                let d = self.signed(k) - self.signed(l);
                if used(sl) && d >= 0 {
                    self.pair(k, l, d.unsigned_abs(), f64::from(sk) * f64::from(sl))?;
                }
            }
        }
        self.channels = channels;
        self.used += 1;
        Ok(())
    }

    /// The pair `k, l` with `d = k' - l' >= 0` and `S0(k) S0(l)` into the cyclic bins.
    #[inline(never)]
    fn pair(&mut self, k: usize, l: usize, d: usize, s0: f64) -> Result<()> {
        let p = self.config.hops;
        let x = self.x.as_ref();
        let (a, b) = (
            x.get(k * p..(k + 1) * p).ok_or_else(internal)?,
            x.get(l * p..(l + 1) * p).ok_or_else(internal)?,
        );
        for (((v, a), b), &g) in self
            .pair
            .as_mut()
            .iter_mut()
            .zip(a)
            .zip(b)
            .zip(self.taper.as_ref())
        {
            // a conj(b) g
            *v = C32::new(
                (a.re * b.re + a.im * b.im) * g,
                (a.im * b.re - a.re * b.im) * g,
            );
        }
        Sdrk.fft(
            &self.pair_plan,
            self.pair.as_mut(),
            Direction::Forward,
            Scaling::Default,
        )?;
        let half = p as f64 / 2.0;
        #[allow(clippy::cast_possible_truncation, reason = "the scale in f32")]
        let scale = (1.0 / (half * half * s0)) as f32;
        let eighth = p / 8;
        let base = d * p / 4;
        #[allow(clippy::cast_possible_truncation, reason = "k' + l' within +-256")]
        let at = (self.signed(k) + self.signed(l)) as i16;
        let y = self.pair.as_ref();
        // q = -P / 8 ..= P / 8 at the stored bins base + q + P / 8 = base .. base + P / 4.
        for i in 0..=2 * eighth {
            let q = (i + p - eighth) % p;
            let v = y.get(q).copied().unwrap_or_default();
            let c2 = (v.re * v.re + v.im * v.im) * scale;
            let bin = base + i;
            if let (Some(s), Some(j), Some(m), Some(f)) = (
                self.sum.as_mut().get_mut(bin),
                self.pairs.as_mut().get_mut(bin),
                self.best.as_mut().get_mut(bin),
                self.best_at.as_mut().get_mut(bin),
            ) {
                *s += c2;
                *j = j.saturating_add(1);
                if c2 > *m {
                    *m = c2;
                    *f = at;
                }
            }
        }
        Ok(())
    }

    /// Ends an estimate: the profile, the search and the figures of its records.
    #[inline(never)]
    fn estimate_end(&mut self) {
        let c = self.config;
        let mut f = CyclesFigures {
            index: self.start,
            n: Self::samples(&c),
            lines: 0,
            channels: self.channels,
            bad: self.bad,
        };
        if self.used > 0 {
            f.lines = self.search();
        } else {
            f.channels = 0;
        }
        self.sum.as_mut().fill(0.0);
        self.pairs.as_mut().fill(0);
        self.best.as_mut().fill(0.0);
        self.best_at.as_mut().fill(0);
        self.used = 0;
        self.bad = 0;
        self.last = Some(f);
        self.next = Some(0);
        self.start += f.n;
    }

    /// The profile of the mean coherence, the medians of its orders, the search and the lines;
    /// gives their count.
    fn search(&mut self) -> u32 {
        let c = self.config;
        let zero = c.hops / 8;
        let min_pairs = 4 * self.used;
        // The profile: Z = G / J, the bins below -P / 8 mirrored.
        {
            let (sum, pairs) = (self.sum.as_ref(), self.pairs.as_ref());
            for (t, v) in self.profile.as_mut().iter_mut().enumerate() {
                let stored = if t < MIRROR {
                    MIRROR + 2 * zero - t
                } else {
                    t - MIRROR
                };
                *v = match (sum.get(stored), pairs.get(stored)) {
                    #[allow(clippy::cast_precision_loss, reason = "a count of pairs")]
                    (Some(&g), Some(&j)) if j > 0 => g / j as f32,
                    _ => 0.0,
                };
            }
        }
        // The medians of the orders of the bins that can be searched, into the cache.
        let blocks = f64::from(self.used);
        for (i, &pairs) in self.pairs.as_ref().iter().enumerate() {
            if i < zero + 4 || pairs < min_pairs {
                continue;
            }
            let slot = pairs as usize % MEDIANS;
            if let (Some(k), Some(v)) = (
                self.keys.as_mut().get_mut(slot),
                self.medians.as_mut().get_mut(slot),
            ) && (*k != pairs || *v <= 0.0)
            {
                *k = pairs;
                *v = noise_model_order((f64::from(pairs) / 4.0).max(blocks), 0.5).0;
            }
        }
        let mut model = Cyclic {
            pairs: self.pairs.as_ref(),
            zero,
            blocks,
            min_pairs,
            keys: self.keys.as_ref(),
            medians: self.medians.as_ref(),
            tail: 0.0,
        };
        let len = self.profile.as_ref().len();
        let searched = (MIRROR + zero + 4..len)
            .filter(|&i| model.searched(i) && model.floor_pairs(i) >= MIN_FLOOR_PAIRS)
            .count();
        if searched == 0 {
            return 0;
        }
        model.tail = c.false_alarm / searched as f64;
        let profile = Profile {
            s: self.profile.as_ref(),
            model,
        };
        let search = Search::Linear {
            lo: MIRROR + zero + 4,
            hi: len - 1,
            flo: 0,
            fhi: len - 1,
        };
        let peaks = profile.search(search, c.max_lines);
        let unit = self.fs / (c.hops * (c.channels / 4)) as f64;
        let half = self.fs / (2 * c.channels) as f64;
        let mut lines = 0usize;
        for pk in peaks.as_slice() {
            let Some(s) = strength_db(pk.r) else {
                continue;
            };
            let j = profile.model.j(pk.bin);
            #[allow(clippy::cast_precision_loss, reason = "below 2^20")]
            let alpha = (j as f64 + profile.refine(pk.bin, search)) * unit;
            let stored = pk.bin - MIRROR;
            let at = self.best_at.as_ref().get(stored).copied().unwrap_or(0);
            let z = f64::from(profile.s.get(pk.bin).copied().unwrap_or(0.0));
            if let Some(slot) = self.lines.as_mut().get_mut(4 * lines..4 * lines + 4) {
                slot.copy_from_slice(&[alpha, f64::from(at) * half, z, s]);
                lines += 1;
            }
        }
        count_u32(lines)
    }
}

impl<S: Storage> Block for CyclicSpectrumBlock<S> {
    type In = C32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        let mut consumed = 0usize;
        let (n, p) = (self.config.channels, self.config.hops as u64);
        while self.next.is_none() && consumed < input.len() {
            let take = (n - self.have).min(input.len() - consumed);
            let x = head(tail(input, consumed)?, take)?;
            head_mut(tail_mut(self.buf.as_mut(), self.have)?, take)?.copy_from_slice(x);
            self.have += take;
            consumed += take;
            if self.have == n {
                self.take_hop()?;
                self.buf.as_mut().copy_within(n / 4.., 0);
                self.have = n - n / 4;
                if self.hop % p == 0 {
                    self.block_end()?;
                    if (self.used + self.bad) as usize == self.config.blocks {
                        self.estimate_end();
                        produced +=
                            self.flush(output.get_mut(produced..).ok_or_else(internal)?)?;
                    }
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
        self.buf.as_mut().fill(C32::default());
        self.have = 0;
        self.check = 0.0;
        self.sum.as_mut().fill(0.0);
        self.pairs.as_mut().fill(0);
        self.best.as_mut().fill(0.0);
        self.best_at.as_mut().fill(0);
        self.hop = 0;
        self.used = 0;
        self.bad = 0;
        self.channels = 0;
        self.start = 0;
        self.last = None;
        self.next = None;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        self.config.change(name, value, self.rate)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}

// ------------------------------------------------------------------ method lag

/// The kind `cyclic_spectrum` with `method: lag`: the cyclic, lag, fluctuation and ofdm records
/// of `docs/blocks/cyclic_spectrum.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, CyclicSpectrumConfig, CyclicSpectrumLagBlock, CyclicSpectrumMethod};
/// use sdrk_kernels::{C32, Rate};
/// use sdrk_proto::Packet;
/// let rate = Rate::hz(1_000_000)?;
/// let cfg = CyclicSpectrumConfig {
///     method: CyclicSpectrumMethod::Lag,
///     max_lag: 256,
///     averages: 4,
///     cycle_fft_size: 1024,
///     ..Default::default()
/// };
/// let bytes = CyclicSpectrumLagBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut b = CyclicSpectrumLagBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // Silence: the records of the first estimate wait for the segment after it.
/// let x = vec![C32::default(); 5 * 256];
/// let mut out = vec![Packet::default(); 4];
/// assert_eq!(b.process(&x, &mut out)?.produced, 1);
/// assert_eq!(out[0].data(), b"{\"type\":\"cyclic\",\"n\":1024,\"lags\":0,\"fluctuations\":0,\"bad\":0}");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct CyclicSpectrumLagBlock<S: Storage> {
    config: CyclicSpectrumConfig,
    rate: Rate,
    fs: f64,
    decimals: usize,
    /// The two segments: the one filling (`cur`) and the one before it.
    seg: S::Buf<C32>,
    cur: usize,
    fill: usize,
    /// NaN for a half with a sample that is not finite.
    checks: [f32; 2],
    /// The FFT buffers of `2 M` points and their plan.
    fa: S::Buf<C32>,
    fb: S::Buf<C32>,
    plan: FftPlan<C32, S::Buf<C32>>,
    /// `Rc` (complex) and `Rf` of the lags `0 ..= M`, and the profile of a search.
    rc: S::Buf<f64>,
    rf: S::Buf<f64>,
    profile: S::Buf<f32>,
    /// The history of the delay product at the FFT lag.
    hist: S::Buf<C32>,
    /// The line engine of the delay product, its samples in the current segment, its
    /// segments of the estimate and their most.
    engine: LineEngine<S>,
    cfill: usize,
    csegs: usize,
    cmax: usize,
    /// The FFT lag of the current estimate.
    fft_lag: Option<usize>,
    /// The segments completed since construction or reset; of the estimate added and bad.
    segments: u64,
    used: u32,
    bad: u32,
    /// The coherent lags (lag, rho, strength, offset) and the fluctuation lags (lag, strength)
    /// of the last estimate.
    lags: S::Buf<f64>,
    fluct: S::Buf<f64>,
    ofdm: Option<OfdmFigures>,
    start: u64,
    last: Option<CyclicFigures>,
    next: Option<usize>,
}

impl<S: Storage> core::fmt::Debug for CyclicSpectrumLagBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CyclicSpectrumLagBlock")
            .field("config", &self.config)
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> CyclicSpectrumLagBlock<S> {
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`CyclicSpectrumConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &CyclicSpectrumConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        let c = Self::checked(config, rate_in)?;
        let fs = rate_in.as_f64();
        let m = c.max_lag;
        let cmax = c.averages * m / c.cycle_fft_size;
        Ok(Self {
            config: c,
            rate: rate_in,
            fs,
            decimals: hz_decimals(fs)?,
            seg: storage.alloc::<C32>(2 * m)?,
            cur: 0,
            fill: 0,
            checks: [0.0; 2],
            fa: storage.alloc::<C32>(2 * m)?,
            fb: storage.alloc::<C32>(2 * m)?,
            plan: FftPlan::new(2 * m, storage.alloc::<C32>(m)?)?,
            rc: storage.alloc::<f64>(2 * (m + 1))?,
            rf: storage.alloc::<f64>(m + 1)?,
            profile: storage.alloc::<f32>(m + 1)?,
            hist: storage.alloc::<C32>(m)?,
            engine: LineEngine::new(c.cycle_fft_size, count_u32(2 * cmax), storage)?,
            cfill: 0,
            csegs: 0,
            cmax,
            fft_lag: (c.lag > 0).then_some(c.lag),
            segments: 0,
            used: 0,
            bad: 0,
            lags: storage.alloc::<f64>(4 * CYCLIC_SPECTRUM_MAX_LINES)?,
            fluct: storage.alloc::<f64>(2 * CYCLIC_SPECTRUM_MAX_LINES)?,
            ofdm: None,
            start: 0,
            last: None,
            next: None,
        })
    }

    fn checked(config: &CyclicSpectrumConfig, rate_in: Rate) -> Result<CyclicSpectrumConfig> {
        let c = CyclicSpectrumConfig {
            method: CyclicSpectrumMethod::Lag,
            ..*config
        };
        c.validate(rate_in)?;
        Ok(c)
    }

    /// Bytes of storage that [`CyclicSpectrumLagBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`CyclicSpectrumConfig::validate`] (with `method: lag`).
    pub fn storage_bytes(config: &CyclicSpectrumConfig, rate_in: Rate) -> Result<usize> {
        let c = Self::checked(config, rate_in)?;
        let m = c.max_lag;
        let mut plan = Plan::default();
        plan.add::<C32>(2 * m)?;
        plan.add::<C32>(2 * m)?;
        plan.add::<C32>(2 * m)?;
        plan.add::<C32>(m)?;
        plan.add::<f64>(2 * (m + 1))?;
        plan.add::<f64>(m + 1)?;
        plan.add::<f32>(m + 1)?;
        plan.add::<C32>(m)?;
        LineEngine::<S>::plan(c.cycle_fft_size, &mut plan)?;
        plan.add::<f64>(4 * CYCLIC_SPECTRUM_MAX_LINES)?;
        plan.add::<f64>(2 * CYCLIC_SPECTRUM_MAX_LINES)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound
    /// `(2 max_lines + 2) / (A M)` with the largest `max_lines`.
    ///
    /// # Errors
    /// See [`CyclicSpectrumConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &CyclicSpectrumConfig, rate_in: Rate) -> Result<Rate> {
        let c = Self::checked(config, rate_in)?;
        Ok(rate_in.scale(Self::bound(&c)?)?)
    }

    fn bound(config: &CyclicSpectrumConfig) -> Result<Ratio> {
        Ok(Ratio::new(
            2 * CYCLIC_SPECTRUM_MAX_LINES as u64 + 2,
            (config.averages * config.max_lag) as u64,
        )?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &CyclicSpectrumConfig {
        &self.config
    }

    /// The figures of the last `cyclic` record, unrounded.
    pub fn last_figures(&self) -> Option<&CyclicFigures> {
        self.last.as_ref()
    }

    /// The figures of the coherent lag `k` of the last estimate, unrounded.
    pub fn line_figures(&self, k: usize) -> Option<LagFigures> {
        if k >= self.last?.lags as usize {
            return None;
        }
        let v = self.lags.as_ref().get(4 * k..4 * k + 4)?;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a lag of at most 32768"
        )]
        let lag = *v.first()? as u32;
        Some(LagFigures {
            k: count_u32(k),
            lag,
            rho: v.get(1).copied().filter(|x| x.is_finite()),
            strength_db: *v.get(2)?,
            offset_hz: v.get(3).copied().filter(|x| x.is_finite()),
        })
    }

    /// The figures of the fluctuation lag `k` of the last estimate, unrounded.
    pub fn fluctuation_figures(&self, k: usize) -> Option<LagFigures> {
        if k >= self.last?.fluctuations as usize {
            return None;
        }
        let v = self.fluct.as_ref().get(2 * k..2 * k + 2)?;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a lag of at most 32768"
        )]
        let lag = *v.first()? as u32;
        Some(LagFigures {
            k: count_u32(k),
            lag,
            rho: None,
            strength_db: *v.get(1)?,
            offset_hz: None,
        })
    }

    /// The figures of the `ofdm` record of the last estimate, when it has one.
    pub fn ofdm_figures(&self) -> Option<&OfdmFigures> {
        self.ofdm.as_ref()
    }

    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let (Some(f), Some(mut i)) = (self.last, self.next) else {
            return Ok(0);
        };
        let (a, b) = (f.lags as usize, f.fluctuations as usize);
        let total = 1 + a + b + usize::from(self.ofdm.is_some());
        let mut produced = 0;
        while i < total {
            let Some(slot) = out.get_mut(produced) else {
                break;
            };
            let mut j = JsonBuf::new();
            // Cannot fail: the longest records are 87, 91, 62 and 134 bytes (tested).
            let r = if i == 0 {
                f.write(&mut j)
            } else if i <= a {
                let l = self.line_figures(i - 1).ok_or_else(internal)?;
                l.write_lag(&mut j, self.decimals)
            } else if i <= a + b {
                let l = self.fluctuation_figures(i - 1 - a).ok_or_else(internal)?;
                l.write_fluctuation(&mut j)
            } else {
                self.ofdm.ok_or_else(internal)?.write(&mut j)
            };
            r.map_err(|_| internal())?;
            *slot = packet(f.index, &j)?;
            produced += 1;
            i += 1;
        }
        self.next = (i < total).then_some(i);
        Ok(produced)
    }

    /// The correlation of the segment before the current one with both: `R_s(tau)` for
    /// `tau = 0 ..= M` into `Rc` and `Rf`; not added when either half is not finite.
    #[inline(never)]
    fn lag_transform(&mut self) -> Result<()> {
        let m = self.config.max_lag;
        let prev = 1 - self.cur;
        if self.checks.iter().any(|c| c.is_nan()) {
            self.bad += 1;
            return Ok(());
        }
        let seg = self.seg.as_ref();
        let (p, c) = (
            seg.get(prev * m..(prev + 1) * m).ok_or_else(internal)?,
            seg.get(self.cur * m..(self.cur + 1) * m).ok_or_else(internal)?,
        );
        let (fa, fb) = (self.fa.as_mut(), self.fb.as_mut());
        head_mut(fa, m)?.copy_from_slice(p);
        tail_mut(fa, m)?.copy_from_slice(c);
        head_mut(fb, m)?.copy_from_slice(p);
        tail_mut(fb, m)?.fill(C32::default());
        Sdrk.fft(&self.plan, fa, Direction::Forward, Scaling::Default)?;
        Sdrk.fft(&self.plan, fb, Direction::Forward, Scaling::Default)?;
        for (a, b) in fa.iter_mut().zip(fb.iter()) {
            *a = C32::new(a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im);
        }
        Sdrk.fft(&self.plan, fa, Direction::Inverse, Scaling::Default)?;
        let (rc, rf) = (self.rc.as_mut(), self.rf.as_mut());
        for ((r, c), f) in fa.iter().zip(rc.chunks_exact_mut(2)).zip(rf.iter_mut()) {
            let (re, im) = (f64::from(r.re), f64::from(r.im));
            if let [a, b] = c {
                *a += re;
                *b += im;
            }
            *f += re * re + im * im;
        }
        self.used += 1;
        Ok(())
    }

    /// The delay product of the current segment at the FFT lag `lag` into the line engine
    /// (the history from the segment before it, zeros after construction or reset), up to the
    /// segments of an estimate.
    #[inline(never)]
    fn products(&mut self, lag: usize) -> Result<()> {
        let m = self.config.max_lag;
        let nc = self.config.cycle_fft_size;
        let mut state = DifferentialState::new(lag, 1, head_mut(self.hist.as_mut(), lag)?)?;
        let seg = self.seg.as_ref();
        let prev = 1 - self.cur;
        if self.segments > 0 {
            let p = seg.get(prev * m..(prev + 1) * m).ok_or_else(internal)?;
            let h = tail(p, m - lag)?;
            Sdrk.differential_detect(&mut state, h, head_mut(self.fa.as_mut(), lag)?)?;
        }
        let mut x = seg.get(self.cur * m..(self.cur + 1) * m).ok_or_else(internal)?;
        while !x.is_empty() && self.csegs < self.cmax {
            let take = (nc - self.cfill).min(x.len());
            let (now, rest) = x.split_at(take);
            let y = head_mut(tail_mut(self.engine.work.as_mut(), self.cfill)?, take)?;
            Sdrk.differential_detect(&mut state, now, y)?;
            self.cfill += take;
            x = rest;
            if self.cfill == nc {
                self.cfill = 0;
                self.csegs += 1;
                cycle_segment(&mut self.engine)?;
            }
        }
        Ok(())
    }

    /// Ends a segment: the transform of the one before it, the end of an estimate, the delay
    /// product of this one; then the other half fills.
    #[inline(never)]
    fn segment_end(&mut self) -> Result<()> {
        let a = self.config.averages as u64;
        if self.segments > 0 {
            self.lag_transform()?;
            if self.segments % a == 0 {
                self.estimate_end()?;
            }
        }
        if let Some(lag) = self.fft_lag {
            self.products(lag)?;
        }
        self.segments += 1;
        self.cur = 1 - self.cur;
        self.fill = 0;
        self.checks[self.cur] = 0.0;
        Ok(())
    }

    /// The ranked lines of a profile of the lags `min_lag ..= M` with the gamma order `k`.
    fn lag_search(&self, k: f64) -> super::line_spectrum::Peaks {
        let c = self.config;
        let bins = c.max_lag - c.min_lag + 1;
        let model = Significance {
            x_k: noise_model_order(k, 0.5).0,
            k,
            tail: c.false_alarm / bins as f64,
        };
        let profile = Profile {
            s: self.profile.as_ref(),
            model,
        };
        profile.search(self.lag_range(), c.max_lines)
    }

    fn lag_range(&self) -> Search {
        let c = self.config;
        Search::Linear {
            lo: c.min_lag,
            hi: c.max_lag,
            flo: c.min_lag,
            fhi: c.max_lag,
        }
    }

    /// Ends an estimate: the coherent and the fluctuation lags, the OFDM analysis, the FFT lag
    /// of the next estimate.
    #[inline(never)]
    fn estimate_end(&mut self) -> Result<()> {
        let c = self.config;
        let mut f = CyclicFigures {
            index: self.start,
            n: (c.averages * c.max_lag) as u64,
            lags: 0,
            fluctuations: 0,
            bad: self.bad,
        };
        let mut strongest = None;
        if self.used > 0 {
            strongest = self.coherent(&mut f);
            self.fluctuations(&mut f);
        }
        self.ofdm = match self.fft_lag {
            Some(lag) if self.engine.used > 0 => {
                self.engine.spectrum(true);
                self.ofdm_fit(lag)
            }
            _ => None,
        };
        self.engine.clear();
        self.cfill = 0;
        self.csegs = 0;
        self.fft_lag = if c.lag > 0 { Some(c.lag) } else { strongest };
        self.rc.as_mut().fill(0.0);
        self.rf.as_mut().fill(0.0);
        self.used = 0;
        self.bad = 0;
        self.last = Some(f);
        self.next = Some(0);
        self.start += f.n;
        Ok(())
    }

    /// The coherent lags from `|Rc|^2`; gives the strongest.
    fn coherent(&mut self, f: &mut CyclicFigures) -> Option<usize> {
        let rc = self.rc.as_ref();
        let r0 = rc.first().copied().unwrap_or(0.0);
        let scale = if r0 > 0.0 && r0.is_finite() {
            1.0 / (r0 * r0)
        } else {
            1.0
        };
        for (v, c) in self.profile.as_mut().iter_mut().zip(rc.chunks_exact(2)) {
            let (re, im) = (c.first().copied().unwrap_or(0.0), c.get(1).copied().unwrap_or(0.0));
            #[allow(clippy::cast_possible_truncation, reason = "the profile in f32")]
            let z = ((re * re + im * im) * scale) as f32;
            *v = z;
        }
        let peaks = self.lag_search(1.0);
        let mut n = 0usize;
        for p in peaks.as_slice() {
            let Some(s) = strength_db(p.r) else {
                continue;
            };
            let re = rc.get(2 * p.bin).copied().unwrap_or(0.0);
            let im = rc.get(2 * p.bin + 1).copied().unwrap_or(0.0);
            let (rho, offset) = if r0 > 0.0 {
                let lag = p.bin as f64;
                (
                    libm::sqrt(re * re + im * im) / r0,
                    -libm::atan2(im, re) * self.fs / (2.0 * core::f64::consts::PI * lag),
                )
            } else {
                (f64::NAN, f64::NAN)
            };
            #[allow(clippy::cast_precision_loss, reason = "a lag of at most 32768")]
            let lag = p.bin as f64;
            if let Some(slot) = self.lags.as_mut().get_mut(4 * n..4 * n + 4) {
                slot.copy_from_slice(&[lag, rho, s, offset]);
                n += 1;
            }
        }
        f.lags = count_u32(n);
        peaks.as_slice().first().filter(|_| n > 0).map(|p| p.bin)
    }

    /// The fluctuation lags from `Rf`.
    fn fluctuations(&mut self, f: &mut CyclicFigures) {
        let rf = self.rf.as_ref();
        let r0 = rf.first().copied().unwrap_or(0.0);
        let scale = if r0 > 0.0 && r0.is_finite() { 1.0 / r0 } else { 1.0 };
        for (v, &r) in self.profile.as_mut().iter_mut().zip(rf) {
            #[allow(clippy::cast_possible_truncation, reason = "the profile in f32")]
            let z = (r * scale) as f32;
            *v = z;
        }
        let peaks = self.lag_search(f64::from(self.used));
        let mut n = 0usize;
        for p in peaks.as_slice() {
            let Some(s) = strength_db(p.r) else {
                continue;
            };
            #[allow(clippy::cast_precision_loss, reason = "a lag of at most 32768")]
            let lag = p.bin as f64;
            if let Some(slot) = self.fluct.as_mut().get_mut(2 * n..2 * n + 2) {
                slot.copy_from_slice(&[lag, s]);
                n += 1;
            }
        }
        f.fluctuations = count_u32(n);
    }

    /// The symbol period of OFDM from the harmonics of the delay product at the FFT lag `lag`.
    fn ofdm_fit(&self, lag: usize) -> Option<OfdmFigures> {
        let nc = self.config.cycle_fft_size;
        let half = nc / 2;
        let lo = nc.div_ceil(2 * lag).max(3);
        let hi = (nc / (lag + 1)).min(half - 2);
        if lo > hi {
            return None;
        }
        let profile = self.engine.profile();
        let range = |lo: usize, hi: usize| Search::Linear {
            lo,
            hi,
            flo: 1,
            fhi: half - 1,
        };
        let peaks = profile.search(range(lo, hi), 1);
        let fund = *peaks.as_slice().first()?;
        let unit = self.fs / nc as f64;
        let k = f64::from(count_u32(2 * self.cmax));
        #[allow(clippy::cast_precision_loss, reason = "a bin below 2^16")]
        let alpha1 = (fund.bin as f64 + profile.refine(fund.bin, range(lo, hi))) * unit;
        let (mut sa, mut sb, mut count) = (0.0f64, 0.0f64, 0u32);
        for h in 1..=HARMONICS {
            let hf = h as f64;
            let centre = libm::round(hf * alpha1 / unit);
            if !(centre >= 1.0 && centre + 2.0 < half as f64) {
                break;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "checked")]
            let c = centre as usize;
            let s = |b: usize| profile.s.get(b).copied().unwrap_or(0.0);
            let kh = [c.saturating_sub(1).max(1), c, c + 1]
                .into_iter()
                .fold(c, |best, b| if s(b) > s(best) { b } else { best });
            let search = range(1, half - 1);
            let floor = profile.floor(kh, search, None);
            if !(floor > 0.0 && floor.is_finite()) {
                continue;
            }
            let r = f64::from(s(kh)) / floor;
            if strength_db(r).is_none_or(|d| d < HARMONIC_DB) {
                continue;
            }
            #[allow(clippy::cast_precision_loss, reason = "a bin below 2^16")]
            let alpha = (kh as f64 + profile.refine(kh, search)) * unit;
            let var =
                unit * unit * (PRECISION_NOISE / (k * (r - 1.0)) + PRECISION_BIAS * PRECISION_BIAS);
            sa += hf * alpha / var;
            sb += hf * hf / var;
            count += 1;
        }
        if count == 0 || !(sb > 0.0) {
            return None;
        }
        let alpha0 = sa / sb;
        let period = self.fs / alpha0;
        let precision = self.fs / (alpha0 * alpha0) / libm::sqrt(sb);
        #[allow(clippy::cast_precision_loss, reason = "a lag of at most 32768")]
        let n = lag as f64;
        if !(period >= n + 1.0 && period <= 2.0 * n && precision.is_finite()) {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, reason = "a period below 2^16")]
        let guard = (precision <= GUARD_PRECISION).then(|| libm::round(period) as i64 - lag as i64);
        Some(OfdmFigures {
            fft_len: count_u32(lag),
            period,
            period_precision: precision,
            guard_len: guard,
            strength_db: strength_db(fund.r).unwrap_or(0.0),
            harmonics: count,
        })
    }
}

/// Ends a segment of the delay product in the FFT buffer of the engine: its mean (`f64`,
/// ascending) removed, the window, the transform into the periodogram; a segment whose mean is
/// not finite counts in the engine's `bad`.
fn cycle_segment<S: Storage>(e: &mut LineEngine<S>) -> Result<()> {
    let n = e.len() as f64;
    let (re, im) = e
        .work
        .as_ref()
        .iter()
        .fold((0.0f64, 0.0f64), |(a, b), y| {
            (a + f64::from(y.re), b + f64::from(y.im))
        });
    #[allow(clippy::cast_possible_truncation, reason = "the mean in f32")]
    let mu = C32::new((re / n) as f32, (im / n) as f32);
    if !(mu.re.is_finite() && mu.im.is_finite()) {
        e.bad += 1;
        return Ok(());
    }
    let window = e.window.as_ref();
    for (w, &h) in e.work.as_mut().iter_mut().zip(window) {
        *w = C32::new((w.re - mu.re) * h, (w.im - mu.im) * h);
    }
    e.add_segment()
}

impl<S: Storage> Block for CyclicSpectrumLagBlock<S> {
    type In = C32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        let mut consumed = 0usize;
        let m = self.config.max_lag;
        while self.next.is_none() && consumed < input.len() {
            let take = (m - self.fill).min(input.len() - consumed);
            let x = head(tail(input, consumed)?, take)?;
            let at = self.cur * m + self.fill;
            head_mut(tail_mut(self.seg.as_mut(), at)?, take)?.copy_from_slice(x);
            if let Some(c) = self.checks.get_mut(self.cur) {
                *c += check_of(x);
            }
            self.fill += take;
            consumed += take;
            if self.fill == m {
                self.segment_end()?;
                produced += self.flush(output.get_mut(produced..).ok_or_else(internal)?)?;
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
        self.cur = 0;
        self.fill = 0;
        self.checks = [0.0; 2];
        self.rc.as_mut().fill(0.0);
        self.rf.as_mut().fill(0.0);
        self.engine.clear();
        self.cfill = 0;
        self.csegs = 0;
        self.fft_lag = (self.config.lag > 0).then_some(self.config.lag);
        self.segments = 0;
        self.used = 0;
        self.bad = 0;
        self.ofdm = None;
        self.start = 0;
        self.last = None;
        self.next = None;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        self.config.change(name, value, self.rate)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit tests on the host")]
mod tests {
    use super::*;

    fn parse(j: &JsonBuf) -> usize {
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert!(v.is_object());
        j.as_bytes().len()
    }

    #[test]
    fn the_longest_records_fit_and_parse() {
        let big = u32::MAX;
        let hz = -2_147_483_648.0;
        let mut j = JsonBuf::new();
        CyclesFigures {
            index: 0,
            n: u64::MAX,
            lines: 16,
            channels: 256,
            bad: big,
        }
        .write(&mut j)
        .unwrap();
        assert_eq!(parse(&j), 85);
        let mut j = JsonBuf::new();
        CycleFigures {
            k: 15,
            alpha_hz: hz,
            freq_hz: hz,
            coherence: 9.9999,
            strength_db: -999.9,
        }
        .write(&mut j, 0)
        .unwrap();
        assert_eq!(parse(&j), 108);
        let mut j = JsonBuf::new();
        CyclicFigures {
            index: 0,
            n: u64::MAX,
            lags: 16,
            fluctuations: 16,
            bad: big,
        }
        .write(&mut j)
        .unwrap();
        assert_eq!(parse(&j), 87);
        let l = LagFigures {
            k: 15,
            lag: 65_536,
            rho: Some(9.9999),
            strength_db: -999.9,
            offset_hz: Some(hz),
        };
        let mut j = JsonBuf::new();
        l.write_lag(&mut j, 0).unwrap();
        assert_eq!(parse(&j), 91);
        let mut j = JsonBuf::new();
        l.write_fluctuation(&mut j).unwrap();
        assert_eq!(parse(&j), 62);
        let mut j = JsonBuf::new();
        OfdmFigures {
            fft_len: 65_536,
            period: 999_999.999,
            period_precision: 999_999.999,
            guard_len: Some(65_536),
            strength_db: -999.9,
            harmonics: 8,
        }
        .write(&mut j)
        .unwrap();
        assert_eq!(parse(&j), 134);
    }
}
