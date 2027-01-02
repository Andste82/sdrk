//! `modulation_estimate`: the class of one emission and a score per class by a tree of soft
//! tests on features it measures itself: on the samples (the kurtosis of the power, the carrier
//! line, the rate lines of the power and the delay product, the instantaneous frequency) and,
//! with a symbol rate, on the symbols of its own matched filter and timing (the lines of `z^p`,
//! the cumulant ratios, the raw MER of two QAM grids), as JSON records.

#![allow(
    clippy::many_single_char_names,
    reason = "the names of the formulas of the specification"
)]

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::filter::{Fir, FirState};
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_core::kernels::symbol_sync::{SymbolSync, SymbolSyncState, Ted};
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::constellation_stats::{Decide, Grid, GridKind};
use super::cumulant_sums::{Cumulants, StreamSums};
use super::histogram::{
    HistogramModeFigures, ModeSearch, bin_indices, count, find_modes, smooth, spacing,
};
use super::line_spectrum::{LineEngine, Search, hz_decimals, strength_db};
use super::noise_floor::check_f64;
use super::record::{db, num, sci};
use super::symbol_map::SymbolMapConstellation;
use super::{head, head_mut, tail, tail_mut, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::design::rrc_at;
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// The smallest `window`.
pub const MODULATION_ESTIMATE_MIN_WINDOW: usize = 16_384;
/// The largest `window`.
pub const MODULATION_ESTIMATE_MAX_WINDOW: usize = 1 << 22;
/// The smallest `fft_size`.
pub const MODULATION_ESTIMATE_MIN_FFT: usize = 1024;
/// The largest `fft_size`.
pub const MODULATION_ESTIMATE_MAX_FFT: usize = 65_536;
/// The symbols of a segment of the `z^p` lines and the grain of the symbols used.
const SYMBOL_FFT: usize = 1024;
/// The histogram of the instantaneous frequency: bins over `-2 .. 2` symbol rates.
const IF_BINS: u16 = 256;
const IF_MIN: f64 = -2.0;
const IF_MAX: f64 = 2.0;
const IF_MAX_MODES: usize = 8;
/// The values of a chunk of the instantaneous frequency on the stack.
const IF_CHUNK: usize = 256;
/// The samples of a chunk of the symbol chain.
const CHAIN: usize = 256;
/// The symbols of a piece of the blind phase of the QAM grids.
const PIECE: usize = 256;
/// The default damping of `symbol_sync`.
#[allow(clippy::approx_constant, reason = "the value 0.7071 of symbol_sync")]
const DAMPING: f64 = 0.7071;
/// The highest frequency of a parameter, `2^31` Hz.
const MAX_HZ: f64 = 2_147_483_648.0;

/// The classes in the order of the scores (and of equal scores).
const CLASSES: [&str; 13] = [
    "am",
    "fm",
    "fsk2",
    "fsk4",
    "ook",
    "bpsk",
    "qpsk",
    "pi4qpsk",
    "8psk",
    "qam16",
    "qam64",
    "multicarrier",
    "unknown",
];

/// Description of the `modulation_estimate` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "modulation_estimate",
    summary: "Classifies one emission (AM, FM, FSK, OOK, PSK, QAM, multicarrier) with a score per class by a tree of soft tests on features it measures.",
    details: "A sink of the stream: one emission mixed near 0 Hz and filtered to about 1.25 \
        times its band. Estimate e is the samples e n .. (e + 1) n - 1 (n = window); the first \
        after construction or reset only measures. Sample features: kappa = mean |x|^4 / \
        (mean |x|^2)^2; the carrier line (the largest bin of the averaged spectrum of N = \
        fft_size within N / 64 bins of 0, its floor F, carrier_db and the amplitude of the \
        line over the RMS, carrier); with symbol_rate_hz Rs the strengths of the line at Rs of \
        the power and of the delay product x[n] conj(x[n - L]), L = max(1, round(fs / (2 \
        Rs))) (power_line_db, delay_line_db), and the instantaneous frequency of the delay \
        product in units of Rs into a histogram of 256 bins over -2 .. 2: if_modes, \
        if_spacing, if_kurt (its kurtosis). The symbol chain (with a rate): the gain of the \
        estimate before, a matched RRC filter of rolloff, symbol_sync (Gardner); over the \
        first K = 1024 floor(k / 1024) symbols of an estimate z over its RMS: zero_share \
        (|z|^2 < 0.1), the lines of z^2, z^4, z^8 over segments of 1024 symbols (x2_db .. \
        x8_db, x2_freq, x4_freq in cycles per symbol), the derotation by the first of them of \
        at least 10 dB, the cumulant ratios r20 = |C20| / |C42|^(1/2), r40 = |C40| / |C42|, \
        r63 = C63 / |C42|^(3/2), and the raw MER of the 16-QAM and 64-QAM grids at the gain \
        of the moments and the blind phase per piece of 256 symbols (mer16_db, mer64_db). The \
        tree of soft tests sg(t) = 1 / (1 + e^-t) gives the scores, which sum to 1: without a \
        rate am, fm, multicarrier; with a rate a rate line, then ook, the FSK by if_kurt and \
        if_modes, bpsk by z^2, pi4qpsk, qpsk, qam16, qam64 by z^4, r63 and the MER, 8psk by \
        z^8 and r40; a test without its feature passes its share to unknown. The class has \
        the largest score (unknown below min_score), second the next; index the FSK index \
        (if_spacing). Per estimate after the first four records with the index of its first \
        sample: {type modulation, n, class, score, second, second_score, index, symbols, bad}, \
        {type scores, am .. unknown}, {type sample_features, kappa, carrier, carrier_db, \
        power_line_db, delay_line_db, if_kurt, if_modes, if_spacing} and {type \
        symbol_features, zero_share, x2_db, x4_db, x8_db, x2_freq, x4_freq, r20, r40, r63, \
        mer16_db, mer64_db}. A figure that is not valid is null; an estimate with a NaN or an \
        infinity has every figure null, the class unknown, and keeps its gain. The rate is at \
        most 2^32 Hz.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "The complex samples of one emission near 0 Hz, filtered to about 1.25 \
            times its band.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "The modulation, scores, sample_features and symbol_features records as \
            JSON text packets.",
    }],
    params: &[
        ParamDesc {
            name: "symbol_rate_hz",
            unit: Unit::Hz,
            kind: ParamKind::F64 {
                min: 0.0,
                max: MAX_HZ,
                default: Some(0.0),
            },
            typical: "the rate of symbol_rate_estimate; 0 for the analog classes",
            mutability: Mutability::Build,
            description: "Rs, 0 or fs / 64 to fs / 2.5; 0 no rate (the analog classes and \
                multicarrier).",
        },
        ParamDesc {
            name: "rolloff",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: 0.05,
                max: 1.0,
                default: Some(0.35),
            },
            typical: "the rolloff of rolloff_estimate",
            mutability: Mutability::Build,
            description: "The roll-off of the matched filter, 0.05 to 1.",
        },
        ParamDesc {
            name: "window",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: MODULATION_ESTIMATE_MIN_WINDOW as i64,
                max: MODULATION_ESTIMATE_MAX_WINDOW as i64,
                default: Some(65_536),
            },
            typical: "65536",
            mutability: Mutability::Build,
            description: "n, the samples per estimate, 16384 to 2^22, a multiple of fft_size; \
                with a rate at least 1024 fs / Rs.",
        },
        ParamDesc {
            name: "fft_size",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: MODULATION_ESTIMATE_MIN_FFT as i64,
                max: MODULATION_ESTIMATE_MAX_FFT as i64,
                default: Some(4096),
            },
            typical: "4096",
            mutability: Mutability::Build,
            description: "N of the sample spectra, a power of two from 1024 to 65536, at most \
                window / 4.",
        },
        ParamDesc {
            name: "min_score",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: 0.34,
                max: 1.0,
                default: Some(0.5),
            },
            typical: "0.5",
            mutability: Mutability::Runtime,
            description: "Below this score the class is unknown, 0.34 to 1.",
        },
    ],
    required: &[],
};

/// Configuration of [`ModulationEstimateBlock`].
///
/// ```
/// use sdrk_blocks::ModulationEstimateConfig;
/// use sdrk_kernels::Rate;
/// let fs = Rate::hz(1_000_000)?;
/// let cfg = ModulationEstimateConfig { symbol_rate_hz: 136_986.0, ..Default::default() };
/// assert!(cfg.validate(fs).is_ok());
/// // The window holds at least 1024 symbols.
/// assert!(ModulationEstimateConfig { symbol_rate_hz: 10_000.0, ..cfg }.validate(fs).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModulationEstimateConfig {
    /// `Rs` in Hz: 0 (no rate) or `fs / 64` to `fs / 2.5`.
    pub symbol_rate_hz: f64,
    /// The roll-off of the matched filter (0.05 to 1).
    pub rolloff: f64,
    /// `n`, the samples per estimate (16384 to 2^22, a multiple of `fft_size`; with a rate at
    /// least `1024 fs / Rs`).
    pub window: usize,
    /// `N` of the sample spectra (a power of two, 1024 to 65536, at most `window / 4`).
    pub fft_size: usize,
    /// Below this score the class is unknown (0.34 to 1, runtime).
    pub min_score: f64,
}

impl Default for ModulationEstimateConfig {
    fn default() -> Self {
        Self {
            symbol_rate_hz: 0.0,
            rolloff: 0.35,
            window: 65_536,
            fft_size: 4096,
            min_score: 0.5,
        }
    }
}

impl ModulationEstimateConfig {
    /// Checks the configuration against the input rate.
    ///
    /// # Errors
    /// `InvalidParameter` for an `fft_size` that is not a power of two, a `window` that is not a
    /// multiple of it, or a rate above 2^32 Hz; `OutOfRange` for a parameter outside its range
    /// (`window` below `1024 fs / Rs` with a rate).
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        let fs = rate_in.as_f64();
        hz_decimals(fs)?;
        check_f64("rolloff", self.rolloff, 0.05, 1.0)?;
        check_f64("min_score", self.min_score, 0.34, 1.0)?;
        if !self.fft_size.is_power_of_two() {
            return Err(Error::InvalidParameter {
                name: "fft_size",
                reason: "the fft size must be a power of two",
            });
        }
        super::check_count(
            "window",
            self.window,
            MODULATION_ESTIMATE_MIN_WINDOW,
            MODULATION_ESTIMATE_MAX_WINDOW,
        )?;
        super::check_count(
            "fft_size",
            self.fft_size,
            MODULATION_ESTIMATE_MIN_FFT,
            MODULATION_ESTIMATE_MAX_FFT.min(self.window / 4),
        )?;
        if self.window % self.fft_size != 0 {
            return Err(Error::InvalidParameter {
                name: "window",
                reason: "the window must be a multiple of the fft size",
            });
        }
        if self.symbol_rate_hz != 0.0 {
            check_f64("symbol_rate_hz", self.symbol_rate_hz, fs / 64.0, fs / 2.5)?;
            let min = 1024.0 * fs / self.symbol_rate_hz;
            if (self.window as f64) < min {
                return Err(Error::OutOfRange {
                    name: "window",
                    min,
                    max: MODULATION_ESTIMATE_MAX_WINDOW as f64,
                    got: self.window as f64,
                });
            }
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
            "symbol_rate_hz" => self.symbol_rate_hz = value.as_f64()?,
            "rolloff" => self.rolloff = value.as_f64()?,
            "window" => self.window = value.as_usize()?,
            "fft_size" => self.fft_size = value.as_usize()?,
            "min_score" => self.min_score = value.as_f64()?,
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
            "symbol_rate_hz" => Ok(ParamValue::F64(self.symbol_rate_hz)),
            "rolloff" => Ok(ParamValue::F64(self.rolloff)),
            "window" => Ok(int(self.window)),
            "fft_size" => Ok(int(self.fft_size)),
            "min_score" => Ok(ParamValue::F64(self.min_score)),
            _ => unknown(),
        }
    }

    fn has_rate(&self) -> bool {
        self.symbol_rate_hz > 0.0
    }

    /// The samples per symbol `s`, the lag `L`, the taps `T` of the matched filter and the
    /// room of the symbol buffer `Kmax`.
    fn derived(&self, fs: f64) -> (f64, usize, usize, usize) {
        let s = fs / self.symbol_rate_hz;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "s from 2.5 to 64 by the ranges"
        )]
        let (lag, taps, kmax) = (
            (libm::round(fs / (2.0 * self.symbol_rate_hz)) as usize).max(1),
            2 * (libm::ceil(4.0 * s) as usize) + 1,
            SYMBOL_FFT
                * (libm::ceil(self.window as f64 / (s * SYMBOL_FFT as f64) + 1.0) as usize),
        );
        (s, lag, taps, kmax)
    }
}

/// A class of `modulation_estimate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ModulationClass {
    /// Amplitude modulation with a carrier.
    Am,
    /// Frequency modulation (analog).
    Fm,
    /// 2-FSK.
    Fsk2,
    /// 4-FSK.
    Fsk4,
    /// On-off keying.
    Ook,
    /// BPSK.
    Bpsk,
    /// QPSK.
    Qpsk,
    /// pi/4-QPSK.
    Pi4Qpsk,
    /// 8PSK.
    Psk8,
    /// 16-QAM.
    Qam16,
    /// 64-QAM.
    Qam64,
    /// Several carriers, or any Gaussian signal (noise alone included).
    Multicarrier,
    /// None of them.
    Unknown,
}

impl ModulationClass {
    const ALL: [ModulationClass; 13] = [
        Self::Am,
        Self::Fm,
        Self::Fsk2,
        Self::Fsk4,
        Self::Ook,
        Self::Bpsk,
        Self::Qpsk,
        Self::Pi4Qpsk,
        Self::Psk8,
        Self::Qam16,
        Self::Qam64,
        Self::Multicarrier,
        Self::Unknown,
    ];

    /// The name of the class in the records.
    pub fn name(self) -> &'static str {
        let i = Self::ALL.iter().position(|&c| c == self).unwrap_or(12);
        CLASSES.get(i).copied().unwrap_or("unknown")
    }
}

/// The figures of a `modulation` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModulationFigures {
    /// The first sample of the estimate (the packet index).
    pub index: u64,
    /// Its samples, `n`.
    pub n: u64,
    /// The class of the largest score (unknown below `min_score` or for a bad estimate).
    pub class: ModulationClass,
    /// Its score; `None` for a bad estimate.
    pub score: Option<f64>,
    /// The class of the second score.
    pub second: Option<ModulationClass>,
    /// Its score.
    pub second_score: Option<f64>,
    /// The FSK index (`if_spacing`) for `fsk2` and `fsk4`.
    pub fsk_index: Option<f64>,
    /// The symbols of the symbol features, `K`.
    pub symbols: u32,
    /// The samples that are not finite.
    pub bad: u32,
    /// The scores in the order of [`ModulationClass`]; `None` for a bad estimate.
    pub scores: Option<[f64; 13]>,
}

/// The figures of a `sample_features` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SampleFeatures {
    /// The kurtosis of the power.
    pub kappa: Option<f64>,
    /// The amplitude of the carrier line over the RMS.
    pub carrier: Option<f64>,
    /// The carrier line over its floor, in dB.
    pub carrier_db: Option<f64>,
    /// The strength of the line at the rate in the power spectrum, in dB.
    pub power_line_db: Option<f64>,
    /// The same in the spectrum of the delay product.
    pub delay_line_db: Option<f64>,
    /// The kurtosis of the instantaneous frequency.
    pub if_kurt: Option<f64>,
    /// The modes of its histogram.
    pub if_modes: Option<u32>,
    /// Their spacing in symbol rates.
    pub if_spacing: Option<f64>,
}

/// The figures of a `symbol_features` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SymbolFeatures {
    /// The share of `|z|^2 < 0.1`.
    pub zero_share: Option<f64>,
    /// The strength of the strongest line of `z^2`, in dB.
    pub x2_db: Option<f64>,
    /// The same of `z^4`.
    pub x4_db: Option<f64>,
    /// The same of `z^8`.
    pub x8_db: Option<f64>,
    /// The frequency of the line of `z^2` in cycles per symbol.
    pub x2_freq: Option<f64>,
    /// The same of `z^4`.
    pub x4_freq: Option<f64>,
    /// The frequency of the line of `z^8` (not in the record; the derotation).
    pub x8_freq: Option<f64>,
    /// `|C20| / |C42|^(1/2)`.
    pub r20: Option<f64>,
    /// `|C40| / |C42|`.
    pub r40: Option<f64>,
    /// `C63 / |C42|^(3/2)`.
    pub r63: Option<f64>,
    /// The raw MER of the 16-QAM grid, in dB.
    pub mer16_db: Option<f64>,
    /// The same of the 64-QAM grid.
    pub mer64_db: Option<f64>,
}

fn nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

fn comma_sci(j: &mut JsonBuf, key: &str, v: Option<f64>) -> core::fmt::Result {
    j.write_char(',')?;
    sci(j, key, nan(v))
}

fn comma_db(j: &mut JsonBuf, key: &str, v: Option<f64>) -> core::fmt::Result {
    j.write_char(',')?;
    db(j, key, nan(v))
}

fn comma_num(j: &mut JsonBuf, key: &str, v: Option<f64>, d: usize, lim: f64) -> core::fmt::Result {
    j.write_char(',')?;
    num(j, key, nan(v).clamp(-lim, lim), d)
}

fn class_text(j: &mut JsonBuf, key: &str, c: Option<ModulationClass>) -> core::fmt::Result {
    match c {
        Some(c) => write!(j, ",\"{key}\":\"{}\"", c.name()),
        None => write!(j, ",\"{key}\":null"),
    }
}

impl ModulationFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(j, "{{\"type\":\"modulation\",\"n\":{}", self.n)?;
        class_text(j, "class", Some(self.class))?;
        comma_num(j, "score", self.score.map(|v| v.clamp(0.0, 1.0)), 3, 1.0)?;
        class_text(j, "second", self.second)?;
        comma_num(
            j,
            "second_score",
            self.second_score.map(|v| v.clamp(0.0, 1.0)),
            3,
            1.0,
        )?;
        comma_num(j, "index", self.fsk_index, 4, 9.9999)?;
        write!(j, ",\"symbols\":{},\"bad\":{}}}", self.symbols, self.bad)
    }

    fn write_scores(&self, j: &mut JsonBuf) -> core::fmt::Result {
        j.write_str("{\"type\":\"scores\"")?;
        for (i, name) in CLASSES.iter().enumerate() {
            let v = self.scores.and_then(|s| s.get(i).copied());
            comma_num(j, name, v.map(|v| v.clamp(0.0, 1.0)), 3, 1.0)?;
        }
        j.write_char('}')
    }
}

impl SampleFeatures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        j.write_str("{\"type\":\"sample_features\"")?;
        comma_sci(j, "kappa", self.kappa)?;
        comma_num(j, "carrier", self.carrier.map(|v| v.clamp(0.0, 9.9999)), 4, 9.9999)?;
        comma_db(j, "carrier_db", self.carrier_db)?;
        comma_db(j, "power_line_db", self.power_line_db)?;
        comma_db(j, "delay_line_db", self.delay_line_db)?;
        comma_sci(j, "if_kurt", self.if_kurt)?;
        match self.if_modes {
            Some(m) => write!(j, ",\"if_modes\":{m}")?,
            None => j.write_str(",\"if_modes\":null")?,
        }
        comma_sci(j, "if_spacing", self.if_spacing)?;
        j.write_char('}')
    }
}

impl SymbolFeatures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        j.write_str("{\"type\":\"symbol_features\"")?;
        comma_num(
            j,
            "zero_share",
            self.zero_share.map(|v| v.clamp(0.0, 9.9999)),
            4,
            9.9999,
        )?;
        comma_db(j, "x2_db", self.x2_db)?;
        comma_db(j, "x4_db", self.x4_db)?;
        comma_db(j, "x8_db", self.x8_db)?;
        comma_num(j, "x2_freq", self.x2_freq, 4, 9.9999)?;
        comma_num(j, "x4_freq", self.x4_freq, 4, 9.9999)?;
        comma_sci(j, "r20", self.r20)?;
        comma_sci(j, "r40", self.r40)?;
        comma_sci(j, "r63", self.r63)?;
        comma_db(j, "mer16_db", self.mer16_db)?;
        comma_db(j, "mer64_db", self.mer64_db)?;
        j.write_char('}')
    }
}

/// `1 / (1 + e^-t)`.
fn sg(t: f64) -> f64 {
    1.0 / (1.0 + libm::exp(-t))
}

/// The scores of the tree over the features (§5 of the contract).
fn tree(rate: bool, s: &SampleFeatures, y: &SymbolFeatures) -> [f64; 13] {
    let mut sc = [0.0f64; 13];
    let mut add = |c: usize, v: f64| {
        if let Some(x) = sc.get_mut(c) {
            *x += v;
        }
    };
    const AM: usize = 0;
    const FM: usize = 1;
    const FSK2: usize = 2;
    const FSK4: usize = 3;
    const OOK: usize = 4;
    const BPSK: usize = 5;
    const QPSK: usize = 6;
    const PI4: usize = 7;
    const PSK8: usize = 8;
    const QAM16: usize = 9;
    const QAM64: usize = 10;
    const MULTI: usize = 11;
    const UNKNOWN: usize = 12;
    if !rate {
        let Some(carrier) = s.carrier else {
            add(UNKNOWN, 1.0);
            return sc;
        };
        let am = sg((carrier - 0.3) / 0.05);
        add(AM, am);
        let rest = 1.0 - am;
        let Some(kappa) = s.kappa else {
            add(UNKNOWN, rest);
            return sc;
        };
        let mc = rest * sg((kappa - 1.85) / 0.03);
        let fm = rest * sg((1.55 - kappa) / 0.03);
        add(MULTI, mc);
        add(FM, fm);
        add(UNKNOWN, (rest - mc - fm).max(0.0));
        return sc;
    }
    let line = match (s.power_line_db, s.delay_line_db) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let Some(line) = line else {
        add(UNKNOWN, 1.0);
        return sc;
    };
    let mut d = sg(line - 8.0);
    add(UNKNOWN, 1.0 - d);
    // OOK
    let Some(carrier) = s.carrier else {
        add(UNKNOWN, d);
        return sc;
    };
    let t = sg((carrier - 0.3) / 0.05);
    add(OOK, d * t);
    d *= 1.0 - t;
    // FSK
    let Some(kurt) = s.if_kurt else {
        add(UNKNOWN, d);
        return sc;
    };
    let t = sg((2.3 - kurt) / 0.1);
    match s.if_modes {
        Some(2) => add(FSK2, d * t),
        Some(4) => add(FSK4, d * t),
        _ => add(UNKNOWN, d * t),
    }
    d *= 1.0 - t;
    // BPSK
    let (Some(x2), Some(f2)) = (y.x2_db, y.x2_freq) else {
        add(UNKNOWN, d);
        return sc;
    };
    let t = sg(x2 - 10.0);
    if f2.abs() < 0.25 {
        add(BPSK, d * t);
    } else {
        add(UNKNOWN, d * t);
    }
    d *= 1.0 - t;
    // The fourth power.
    let (Some(x4), Some(f4)) = (y.x4_db, y.x4_freq) else {
        add(UNKNOWN, d);
        return sc;
    };
    let t4 = sg(x4 - 10.0);
    if f4.abs() > 0.25 {
        add(PI4, d * t4);
    } else if let Some(r63) = y.r63 {
        let tq = sg((0.15 - (r63 - 4.0).abs()) / 0.03);
        let ta = sg((r63 - 3.5) / 0.03) * sg((3.85 - r63) / 0.03);
        add(QPSK, d * t4 * tq);
        if let (Some(m16), Some(m64)) = (y.mer16_db, y.mer64_db) {
            let t64 = sg(m64 - 24.0);
            let t16 = sg(m16 - 15.0) * sg(m16 - m64 + 3.0) * (1.0 - t64);
            add(QAM64, d * t4 * ta * t64);
            add(QAM16, d * t4 * ta * t16);
            add(UNKNOWN, d * t4 * (1.0 - tq - ta * (t64 + t16)).max(0.0));
        } else {
            add(UNKNOWN, d * t4 * (1.0 - tq).max(0.0));
        }
    } else {
        add(UNKNOWN, d * t4);
    }
    // 8PSK
    let rest = d * (1.0 - t4);
    match (y.x8_db, y.r40) {
        (Some(x8), Some(r40)) => {
            let t8 = sg(x8 - 10.0) * sg((0.3 - r40) / 0.05);
            add(PSK8, rest * t8);
            add(UNKNOWN, rest * (1.0 - t8));
        }
        _ => add(UNKNOWN, rest),
    }
    sc
}

/// The class of the largest and of the second score (equal: the first in the order).
fn ranked(scores: &[f64; 13]) -> (usize, usize) {
    let mut first = 0usize;
    for (i, &v) in scores.iter().enumerate() {
        if v > scores.get(first).copied().unwrap_or(0.0) {
            first = i;
        }
    }
    let mut second = usize::from(first == 0);
    for (i, &v) in scores.iter().enumerate() {
        if i != first && v > scores.get(second).copied().unwrap_or(0.0) {
            second = i;
        }
    }
    (first, second)
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("modulation_estimate"))
}

fn packet(index: u64, j: &JsonBuf) -> Result<Packet> {
    Packet::new(index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)
}

/// The sums of `p = |u|^2` and `p p` of an estimate in eight `f32` lanes, folded to `f64`
/// every 1024 samples.
#[derive(Debug, Clone, Copy, Default)]
struct PowerSums {
    lanes: [[f32; 8]; 2],
    seen: usize,
    p: f64,
    pp: f64,
}

impl PowerSums {
    #[inline(never)]
    fn add(&mut self, x: &[C32], g: f32) {
        let mut rest = x;
        while !rest.is_empty() {
            let take = (1024 - self.seen % 1024).min(rest.len());
            let (now, later) = rest.split_at(take);
            let [a, b] = &mut self.lanes;
            let start = self.seen;
            for (i, v) in now.iter().enumerate() {
                let (re, im) = (v.re * g, v.im * g);
                let p = re * re + im * im;
                let j = (start + i) & 7;
                if let (Some(s), Some(t)) = (a.get_mut(j), b.get_mut(j)) {
                    *s += p;
                    *t += p * p;
                }
            }
            self.seen += take;
            rest = later;
            if self.seen % 1024 == 0 {
                self.fold();
            }
        }
    }

    fn fold(&mut self) {
        let [a, b] = &mut self.lanes;
        self.p += a.iter().map(|&v| f64::from(v)).sum::<f64>();
        self.pp += b.iter().map(|&v| f64::from(v)).sum::<f64>();
        *a = [0.0; 8];
        *b = [0.0; 8];
    }
}

/// The sums of the instantaneous frequency `v`, `v^2`, `v^3`, `v^4` of an estimate in `f64`.
#[derive(Debug, Clone, Copy, Default)]
struct IfSums {
    v: [f64; 4],
    n: f64,
}

/// The parts of the symbol chain.
struct Chain<S: Storage> {
    taps_fir: FirState<C32, S::Buf<f32>, S::Buf<C32>>,
    sync: SymbolSyncState<C32>,
    scaled: S::Buf<C32>,
    filtered: S::Buf<C32>,
    symbols: S::Buf<C32>,
    /// The symbols of the current estimate.
    k: usize,
}

/// The parts with a rate: the power and the delay engines, the delay product, the histogram of
/// the instantaneous frequency and the symbol engine.
struct Rated<S: Storage> {
    power: LineEngine<S>,
    delay: LineEngine<S>,
    product: S::Buf<C32>,
    state: DifferentialState<S::Buf<C32>>,
    counts: S::Buf<u32>,
    hist: S::Buf<f32>,
    smoothed: S::Buf<f32>,
    sym: LineEngine<S>,
    chain: Chain<S>,
    ifs: IfSums,
    /// The instantaneous frequency in symbol rates per radian.
    if_scale: f32,
}

/// The kind `modulation_estimate`: the records of `docs/blocks/modulation_estimate.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, ModulationClass, ModulationEstimateBlock, ModulationEstimateConfig};
/// use sdrk_kernels::{C32, Rate};
/// use sdrk_proto::Packet;
/// let rate = Rate::hz(1_000_000)?;
/// let cfg = ModulationEstimateConfig { window: 16_384, ..Default::default() };
/// let bytes = ModulationEstimateBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut b = ModulationEstimateBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // A carrier at 0.3 of the level, modulated by a slow tone: AM, from the second estimate.
/// let x: Vec<C32> = (0..2 * 16_384)
///     .map(|n| C32::new(0.3 + 0.1 * (n as f32 * 0.003).sin() + 0.01 * ((n * 7919 % 13) as f32 - 6.0), 0.01 * ((n * 104_729 % 11) as f32 - 5.0)))
///     .collect();
/// let mut out = vec![Packet::default(); 8];
/// assert_eq!(b.process(&x, &mut out)?.produced, 4);
/// assert_eq!(b.last_figures().unwrap().class, ModulationClass::Am);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ModulationEstimateBlock<S: Storage> {
    config: ModulationEstimateConfig,
    rate: Rate,
    fs: f64,
    carrier: LineEngine<S>,
    rated: Option<Rated<S>>,
    power: PowerSums,
    /// The gain of the estimate, rounded to `f32`; the samples of the current segment and of
    /// the estimate; NaN after a sample of the estimate that is not finite, and their count.
    g: f32,
    fill: usize,
    seen: usize,
    check: f32,
    bad: u32,
    estimates: u64,
    start: u64,
    modes: [HistogramModeFigures; IF_MAX_MODES],
    last: Option<ModulationFigures>,
    sample: SampleFeatures,
    symbol: SymbolFeatures,
    next: Option<usize>,
}

impl<S: Storage> core::fmt::Debug for ModulationEstimateBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ModulationEstimateBlock")
            .field("config", &self.config)
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

const NO_MODE: HistogramModeFigures = HistogramModeFigures {
    index: 0,
    k: 0,
    peak: 0,
    center: None,
    width: None,
    weight: None,
};

impl<S: Storage> ModulationEstimateBlock<S> {
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`ModulationEstimateConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(
        config: &ModulationEstimateConfig,
        rate_in: Rate,
        storage: &mut S,
    ) -> Result<Self> {
        config.validate(rate_in)?;
        let fs = rate_in.as_f64();
        let n = config.fft_size;
        let a = u32::try_from(config.window / n).map_err(|_| internal())?;
        let carrier = LineEngine::new(n, a, storage)?;
        let rated = if config.has_rate() {
            Some(Self::rated(config, fs, a, storage)?)
        } else {
            None
        };
        Ok(Self {
            config: *config,
            rate: rate_in,
            fs,
            carrier,
            rated,
            power: PowerSums::default(),
            g: 1.0,
            fill: 0,
            seen: 0,
            check: 0.0,
            bad: 0,
            estimates: 0,
            start: 0,
            modes: [NO_MODE; IF_MAX_MODES],
            last: None,
            sample: SampleFeatures::default(),
            symbol: SymbolFeatures::default(),
            next: None,
        })
    }

    fn rated(
        config: &ModulationEstimateConfig,
        fs: f64,
        a: u32,
        storage: &mut S,
    ) -> Result<Rated<S>> {
        let n = config.fft_size;
        let (s, lag, t, kmax) = config.derived(fs);
        let power = LineEngine::new(n, a, storage)?;
        let delay = LineEngine::new(n, 2 * a, storage)?;
        let product = storage.alloc::<C32>(n)?;
        let state = DifferentialState::new(lag, 1, storage.alloc::<C32>(lag)?)?;
        let stride = usize::from(IF_BINS) + 3;
        let counts = storage.alloc::<u32>(4 * stride)?;
        let hist = storage.alloc::<f32>(usize::from(IF_BINS))?;
        let smoothed = storage.alloc::<f32>(usize::from(IF_BINS))?;
        let sym = LineEngine::new(SYMBOL_FFT, 1, storage)?;
        // The matched filter: the RRC pulse at (i - (T - 1) / 2) / s, unit energy.
        let mut taps = storage.alloc::<f32>(t)?;
        let mid = (t - 1) as f64 / 2.0;
        let energy = (0..t)
            .map(|i| {
                let v = rrc_at(config.rolloff, (i as f64 - mid) / s);
                v * v
            })
            .sum::<f64>();
        let norm = 1.0 / libm::sqrt(energy);
        for (i, tap) in taps.as_mut().iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation, reason = "a tap rounded once to f32")]
            let v = (rrc_at(config.rolloff, (i as f64 - mid) / s) * norm) as f32;
            *tap = v;
        }
        let hist_fir = storage.alloc::<C32>(t - 1)?;
        let chain = Chain {
            taps_fir: FirState::new(taps, hist_fir)?,
            // The detector slope is the symbol power at the output of the filter: `s` for an
            // input of unit power through taps of unit energy (the loop then has its bandwidth).
            sync: SymbolSyncState::new(s, Ted::Gardner, 0.01, DAMPING, 0.005, s)?,
            scaled: storage.alloc::<C32>(CHAIN)?,
            filtered: storage.alloc::<C32>(CHAIN)?,
            symbols: storage.alloc::<C32>(kmax)?,
            k: 0,
        };
        #[allow(clippy::cast_possible_truncation, reason = "a scale in f32")]
        let if_scale = (fs / (2.0 * core::f64::consts::PI * lag as f64 * config.symbol_rate_hz))
            as f32;
        Ok(Rated {
            power,
            delay,
            product,
            state,
            counts,
            hist,
            smoothed,
            sym,
            chain,
            ifs: IfSums::default(),
            if_scale,
        })
    }

    /// Bytes of storage that [`ModulationEstimateBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`ModulationEstimateConfig::validate`].
    pub fn storage_bytes(config: &ModulationEstimateConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let n = config.fft_size;
        let mut plan = Plan::default();
        LineEngine::<S>::plan(n, &mut plan)?;
        if config.has_rate() {
            let (_, lag, t, kmax) = config.derived(rate_in.as_f64());
            LineEngine::<S>::plan(n, &mut plan)?;
            LineEngine::<S>::plan(n, &mut plan)?;
            plan.add::<C32>(n)?;
            plan.add::<C32>(lag)?;
            plan.add::<u32>(4 * (usize::from(IF_BINS) + 3))?;
            plan.add::<f32>(usize::from(IF_BINS))?;
            plan.add::<f32>(usize::from(IF_BINS))?;
            LineEngine::<S>::plan(SYMBOL_FFT, &mut plan)?;
            plan.add::<f32>(t)?;
            plan.add::<C32>(t - 1)?;
            plan.add::<C32>(CHAIN)?;
            plan.add::<C32>(CHAIN)?;
            plan.add::<C32>(kmax)?;
        }
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound `4 / n`.
    ///
    /// # Errors
    /// See [`ModulationEstimateConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &ModulationEstimateConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in.scale(Self::bound(config)?)?)
    }

    fn bound(config: &ModulationEstimateConfig) -> Result<Ratio> {
        Ok(Ratio::new(4, config.window as u64)?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &ModulationEstimateConfig {
        &self.config
    }

    /// The figures of the last `modulation` record (with its scores), unrounded.
    pub fn last_figures(&self) -> Option<&ModulationFigures> {
        self.last.as_ref()
    }

    /// The sample features of the last record, unrounded.
    pub fn sample_features(&self) -> Option<&SampleFeatures> {
        self.last.as_ref().map(|_| &self.sample)
    }

    /// The symbol features of the last record, unrounded.
    pub fn symbol_features(&self) -> Option<&SymbolFeatures> {
        self.last.as_ref().map(|_| &self.symbol)
    }

    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let (Some(f), Some(mut i)) = (self.last, self.next) else {
            return Ok(0);
        };
        let mut produced = 0;
        while i < 4 {
            let Some(slot) = out.get_mut(produced) else {
                break;
            };
            let mut j = JsonBuf::new();
            // Cannot fail: the longest records are 182, 197, 189 and 217 bytes (tested).
            match i {
                0 => f.write(&mut j),
                1 => f.write_scores(&mut j),
                2 => self.sample.write(&mut j),
                _ => self.symbol.write(&mut j),
            }
            .map_err(|_| internal())?;
            *slot = packet(f.index, &j)?;
            produced += 1;
            i += 1;
        }
        self.next = (i < 4).then_some(i);
        Ok(produced)
    }

    /// Takes the samples `x` of the current segment: the check, the power sums, the carrier
    /// engine, the power and delay products and the symbol chain.
    #[inline(never)]
    fn take(&mut self, x: &[C32]) -> Result<()> {
        let at = self.fill;
        let mut c = [0.0f32; 4];
        for (i, v) in x.iter().enumerate() {
            if let Some(s) = c.get_mut(i & 3) {
                *s += (v.re - v.re) + (v.im - v.im);
            }
        }
        let check = (c[0] + c[1]) + (c[2] + c[3]);
        if check.is_nan() {
            let bad = x
                .iter()
                .filter(|v| ((v.re - v.re) + (v.im - v.im)).is_nan())
                .count();
            self.bad = self.bad.saturating_add(u32::try_from(bad).unwrap_or(u32::MAX));
        }
        self.check += check;
        self.power.add(x, self.g);
        let e = &mut self.carrier;
        let work = head_mut(tail_mut(e.work.as_mut(), at)?, x.len())?;
        let window = head(tail(e.window.as_ref(), at)?, x.len())?;
        for ((o, v), &h) in work.iter_mut().zip(x).zip(window) {
            *o = C32::new(v.re * h, v.im * h);
        }
        if let Some(r) = self.rated.as_mut() {
            let pw = head_mut(tail_mut(r.power.pw.as_mut(), at)?, x.len())?;
            <Sdrk as MagSq<C32>>::mag_sq(&Sdrk, x, pw)?;
            let y = head_mut(tail_mut(r.product.as_mut(), at)?, x.len())?;
            Sdrk.differential_detect(&mut r.state, x, y)?;
            chain(&mut r.chain, x, self.g)?;
        }
        Ok(())
    }

    /// Ends a segment: the carrier engine, the power and delay engines (the mean of the segment
    /// removed), the instantaneous frequency into its histogram and sums.
    #[inline(never)]
    fn segment_end(&mut self) -> Result<()> {
        if self.check.is_nan() {
            // The estimate is bad: nothing is added.
            return Ok(());
        }
        self.carrier.add_segment()?;
        if let Some(r) = self.rated.as_mut() {
            power_segment(&mut r.power)?;
            let n = r.product.as_ref().len() as f64;
            let (re, im) = r
                .product
                .as_ref()
                .iter()
                .fold((0.0f64, 0.0f64), |(a, b), y| {
                    (a + f64::from(y.re), b + f64::from(y.im))
                });
            #[allow(clippy::cast_possible_truncation, reason = "the mean in f32")]
            let mu = C32::new((re / n) as f32, (im / n) as f32);
            instantaneous(r)?;
            let (work, window) = (r.delay.work.as_mut(), r.delay.window.as_ref());
            for ((w, y), &h) in work.iter_mut().zip(r.product.as_ref()).zip(window) {
                *w = C32::new((y.re - mu.re) * h, (y.im - mu.im) * h);
            }
            r.delay.add_segment()?;
        }
        Ok(())
    }

    /// Ends an estimate: the features, the tree and the records (after the first), the gain
    /// of the next estimate.
    #[inline(never)]
    fn estimate_end(&mut self) -> Result<()> {
        self.power.fold();
        let n = self.config.window as f64;
        let g = f64::from(self.g);
        let bad = self.check.is_nan();
        let p2 = self.power.p / (g * g);
        let p4 = self.power.pp / (g * g * g * g);
        let mut symbols = 0usize;
        if bad {
            self.sample = SampleFeatures::default();
            self.symbol = SymbolFeatures::default();
        } else {
            self.sample = self.sample_features_of(p2, p4);
            self.symbol = SymbolFeatures::default();
            if let Some(r) = self.rated.as_mut() {
                let k = SYMBOL_FFT * (r.chain.k / SYMBOL_FFT);
                symbols = k;
                if k >= SYMBOL_FFT {
                    self.symbol = symbol_features(r, k);
                }
            }
        }
        if self.estimates > 0 {
            let f = self.figures(bad, symbols);
            self.last = Some(f);
            self.next = Some(0);
        }
        // The gain of the next estimate.
        if !bad && p2 > 0.0 && p2.is_finite() {
            #[allow(clippy::cast_possible_truncation, reason = "the gain rounded once to f32")]
            let next = libm::sqrt(n / p2) as f32;
            if next.is_finite() && next > 0.0 {
                self.g = next;
            }
        }
        self.clear_estimate();
        self.estimates += 1;
        self.start += self.config.window as u64;
        Ok(())
    }

    fn clear_estimate(&mut self) {
        self.carrier.clear();
        self.power = PowerSums::default();
        self.check = 0.0;
        self.bad = 0;
        if let Some(r) = self.rated.as_mut() {
            r.power.clear();
            r.delay.clear();
            r.counts.as_mut().fill(0);
            r.ifs = IfSums::default();
            r.chain.k = 0;
        }
    }

    /// The figures of the `modulation` record from the features.
    fn figures(&self, bad: bool, symbols: usize) -> ModulationFigures {
        let mut f = ModulationFigures {
            index: self.start,
            n: self.config.window as u64,
            class: ModulationClass::Unknown,
            score: None,
            second: None,
            second_score: None,
            fsk_index: None,
            symbols: u32::try_from(symbols).unwrap_or(u32::MAX),
            bad: self.bad,
            scores: None,
        };
        if bad {
            return f;
        }
        let scores = tree(self.config.has_rate(), &self.sample, &self.symbol);
        let (a, b) = ranked(&scores);
        let sa = scores.get(a).copied().unwrap_or(0.0);
        let class = ModulationClass::ALL
            .get(a)
            .copied()
            .unwrap_or(ModulationClass::Unknown);
        f.class = if sa < self.config.min_score {
            ModulationClass::Unknown
        } else {
            class
        };
        f.score = Some(sa);
        f.second = ModulationClass::ALL.get(b).copied();
        f.second_score = scores.get(b).copied();
        if matches!(f.class, ModulationClass::Fsk2 | ModulationClass::Fsk4) {
            f.fsk_index = self.sample.if_spacing;
        }
        f.scores = Some(scores);
        f
    }

    /// The sample features from the engines and the sums.
    fn sample_features_of(&mut self, p2: f64, p4: f64) -> SampleFeatures {
        let n = self.config.window as f64;
        let mut s = SampleFeatures {
            kappa: (p2 > 0.0)
                .then(|| (p4 / n) / ((p2 / n) * (p2 / n)))
                .and_then(finite),
            ..SampleFeatures::default()
        };
        if self.carrier.used > 0 {
            self.carrier.spectrum(false);
            let (c, db) = carrier_line(&self.carrier, p2 / n);
            s.carrier = c;
            s.carrier_db = db;
        }
        if let Some(r) = self.rated.as_mut() {
            let nf = self.config.fft_size;
            let centre = libm::round(self.config.symbol_rate_hz * nf as f64 / self.fs);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "below N / 2")]
            let c = centre as usize;
            if r.power.used > 0 {
                r.power.spectrum(true);
                s.power_line_db = rate_line(&r.power, c);
            }
            if r.delay.used > 0 {
                r.delay.spectrum(true);
                s.delay_line_db = rate_line(&r.delay, c);
            }
            let (kurt, modes, spacing) = if_features(r, &mut self.modes);
            s.if_kurt = kurt;
            s.if_modes = modes;
            s.if_spacing = spacing;
        }
        s
    }
}

/// The symbol chain over `x`: the gain, the matched filter and the timing into the symbol
/// buffer (symbols beyond its room are dropped).
fn chain<S: Storage>(c: &mut Chain<S>, x: &[C32], g: f32) -> Result<()> {
    for part in x.chunks(CHAIN) {
        let scaled = head_mut(c.scaled.as_mut(), part.len())?;
        for (o, v) in scaled.iter_mut().zip(part) {
            *o = C32::new(v.re * g, v.im * g);
        }
        let filtered = head_mut(c.filtered.as_mut(), part.len())?;
        Sdrk.fir(&mut c.taps_fir, scaled, filtered)?;
        let mut rest: &[C32] = filtered;
        let mut spare = [C32::default(); 8];
        while !rest.is_empty() {
            let room = c.symbols.as_mut().get_mut(c.k..).unwrap_or_default();
            let out: &mut [C32] = if room.is_empty() { &mut spare } else { room };
            let p = Sdrk.symbol_sync(&mut c.sync, rest, out)?;
            if !out.is_empty() && core::ptr::eq(out.as_ptr(), spare.as_ptr()) {
                // Dropped: the buffer is full.
            } else {
                c.k += p.produced;
            }
            rest = rest.get(p.consumed..).unwrap_or_default();
            if p.consumed == 0 && p.produced == 0 {
                break;
            }
        }
    }
    Ok(())
}

/// Ends a segment of the power engine: `|x|^2` in `pw` less its mean, windowed into `work`,
/// transformed; a segment whose mean is not finite counts in `bad`.
fn power_segment<S: Storage>(e: &mut LineEngine<S>) -> Result<()> {
    let n = e.len() as f64;
    let sum = e.pw.as_ref().iter().fold(0.0f64, |a, &y| a + f64::from(y));
    #[allow(clippy::cast_possible_truncation, reason = "the mean in f32")]
    let mu = (sum / n) as f32;
    if !mu.is_finite() {
        e.bad += 1;
        return Ok(());
    }
    let (pw, window) = (e.pw.as_ref(), e.window.as_ref());
    for ((w, &y), &h) in e.work.as_mut().iter_mut().zip(pw).zip(window) {
        *w = C32::new((y - mu) * h, 0.0);
    }
    e.add_segment()
}

/// The instantaneous frequency of the products of a segment into the histogram and the sums.
fn instantaneous<S: Storage>(r: &mut Rated<S>) -> Result<()> {
    let stride = usize::from(IF_BINS) + 3;
    #[allow(clippy::cast_possible_truncation, reason = "the binning constants in f32")]
    let (lo, k) = (IF_MIN as f32, (f64::from(IF_BINS) / (IF_MAX - IF_MIN)) as f32);
    let mut v = [0.0f32; IF_CHUNK];
    let mut idx = [0u16; IF_CHUNK];
    for part in r.product.as_ref().chunks(IF_CHUNK) {
        let vs = head_mut(&mut v, part.len())?;
        for (o, y) in vs.iter_mut().zip(part) {
            *o = libm::atan2f(y.im, y.re) * r.if_scale;
        }
        let mut s = [0.0f32; 4];
        for &x in vs.iter() {
            let x2 = x * x;
            s[0] += x;
            s[1] += x2;
            s[2] += x2 * x;
            s[3] += x2 * x2;
        }
        for (a, b) in r.ifs.v.iter_mut().zip(s) {
            *a += f64::from(b);
        }
        r.ifs.n += part.len() as f64;
        let ids = head_mut(&mut idx, part.len())?;
        bin_indices(vs, lo, k, IF_BINS, ids);
        count(ids, r.counts.as_mut(), stride);
    }
    Ok(())
}

/// The kurtosis, the modes and their spacing of the instantaneous frequency of the estimate.
fn if_features<S: Storage>(
    r: &mut Rated<S>,
    modes: &mut [HistogramModeFigures; IF_MAX_MODES],
) -> (Option<f64>, Option<u32>, Option<f64>) {
    let n = r.ifs.n;
    let kurt = if n > 0.0 {
        let m = |i: usize| r.ifs.v.get(i).copied().unwrap_or(0.0) / n;
        let (m1, m2, m3, m4) = (m(0), m(1), m(2), m(3));
        let var = m2 - m1 * m1;
        let c4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1 * m1 * m1 * m1;
        (var > 0.0).then(|| c4 / (var * var)).and_then(finite)
    } else {
        None
    };
    let bins = usize::from(IF_BINS);
    let stride = bins + 3;
    {
        let counts = r.counts.as_ref();
        for (b, h) in r.hist.as_mut().iter_mut().enumerate() {
            let c = (0..4)
                .map(|a| counts.get(a * stride + b).copied().unwrap_or(0))
                .fold(0u32, u32::wrapping_add);
            #[allow(clippy::cast_precision_loss, reason = "a count below 2^24")]
            let v = c as f32;
            *h = v;
        }
    }
    smooth(r.hist.as_ref(), r.smoothed.as_mut(), 1);
    let total: f64 = r.hist.as_ref().iter().map(|&v| f64::from(v)).sum();
    let w = (IF_MAX - IF_MIN) / f64::from(IF_BINS);
    let p = ModeSearch {
        min_height: 0.5,
        min_prominence: 0.25,
        max_modes: IF_MAX_MODES,
    };
    let found = find_modes(
        r.smoothed.as_ref(),
        r.hist.as_ref(),
        r.counts.as_mut(),
        p,
        total,
        IF_MIN,
        w,
        modes,
    );
    r.counts.as_mut().fill(0);
    let list = modes.get(..found).unwrap_or_default();
    (
        kurt,
        (total >= 1.0).then(|| u32::try_from(found).unwrap_or(0)),
        spacing(list),
    )
}

/// The carrier line of the spectrum in `pw`: the amplitude over the RMS and the strength.
fn carrier_line<S: Storage>(e: &LineEngine<S>, mean_power: f64) -> (Option<f64>, Option<f64>) {
    let n = e.len();
    let s = e.pw.as_ref();
    let span = n / 64;
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    // |k'| ascending: equal values keep the smaller |k'|.
    for d in 0..=span {
        for k in [d, (n - d) % n] {
            let v = s.get(k).copied().unwrap_or(0.0);
            if v > best_v {
                best_v = v;
                best = k;
            }
        }
    }
    let profile = e.profile();
    let floor = profile.floor(best, Search::Circular, None);
    let sk = f64::from(best_v);
    if !(floor > 0.0 && floor.is_finite() && sk.is_finite()) {
        return (None, None);
    }
    let db = strength_db(sk / floor);
    let delta = profile.refine(best, Search::Circular);
    let pd = core::f64::consts::PI * delta;
    let sinc = if delta == 0.0 { 1.0 } else { libm::sin(pd) / pd };
    let lobe = (n as f64 / 2.0) * (sinc / (1.0 - delta * delta)).abs();
    let amp = libm::sqrt((sk - floor).max(0.0)) / lobe;
    let carrier = (mean_power > 0.0)
        .then(|| amp / libm::sqrt(mean_power))
        .and_then(finite);
    (carrier, db)
}

/// The largest strength over the folded bins `c - 2 ..= c + 2`.
fn rate_line<S: Storage>(e: &LineEngine<S>, c: usize) -> Option<f64> {
    let half = e.len() / 2;
    let search = Search::Folded {
        lo: 3,
        hi: half - 2,
    };
    let profile = e.profile();
    let mut best: Option<f64> = None;
    for k in c.saturating_sub(2)..=c + 2 {
        if !(3..=half - 2).contains(&k) {
            continue;
        }
        let floor = profile.floor(k, search, None);
        if floor > 0.0 && floor.is_finite() {
            let r = f64::from(profile.s.get(k).copied().unwrap_or(0.0)) / floor;
            if r.is_finite() && best.is_none_or(|b| r > b) {
                best = Some(r);
            }
        }
    }
    best.and_then(strength_db)
}

/// The symbol features over the first `k` symbols of the buffer (a multiple of 1024).
fn symbol_features<S: Storage>(r: &mut Rated<S>, k: usize) -> SymbolFeatures {
    let mut y = SymbolFeatures::default();
    let Some(z) = r.chain.symbols.as_mut().get_mut(..k) else {
        return y;
    };
    let m2 = z
        .iter()
        .map(|v| f64::from(v.re) * f64::from(v.re) + f64::from(v.im) * f64::from(v.im))
        .sum::<f64>()
        / k as f64;
    if !(m2 > 0.0 && m2.is_finite()) {
        return y;
    }
    #[allow(clippy::cast_possible_truncation, reason = "the scale in f32")]
    let scale = (1.0 / libm::sqrt(m2)) as f32;
    let mut zeros = 0usize;
    for v in z.iter_mut() {
        *v = C32::new(v.re * scale, v.im * scale);
        zeros += usize::from(v.re * v.re + v.im * v.im < 0.1);
    }
    y.zero_share = Some(zeros as f64 / k as f64);
    let segments = u32::try_from(k / SYMBOL_FFT).unwrap_or(1);
    r.sym.set_order(segments);
    let mut lines = [(None, None); 3];
    for (slot, p) in lines.iter_mut().zip([2u32, 4, 8]) {
        *slot = power_line(&mut r.sym, z, p);
    }
    let [(x2, f2), (x4, f4), (x8, f8)] = lines;
    (y.x2_db, y.x2_freq, y.x4_db, y.x4_freq, y.x8_db, y.x8_freq) = (x2, f2, x4, f4, x8, f8);
    // The derotation by the first line of at least 10 dB.
    let f0 = [(x2, f2, 2.0), (x4, f4, 4.0), (x8, f8, 8.0)]
        .into_iter()
        .find_map(|(d, f, p)| match (d, f) {
            (Some(d), Some(f)) if d >= 10.0 => Some(f / p),
            _ => None,
        })
        .unwrap_or(0.0);
    if f0 != 0.0 {
        for (i, v) in z.iter_mut().enumerate() {
            let ph = -2.0 * core::f64::consts::PI * f0 * i as f64;
            let (s, c) = (libm::sin(ph), libm::cos(ph));
            let (re, im) = (f64::from(v.re), f64::from(v.im));
            #[allow(clippy::cast_possible_truncation, reason = "the symbol in f32")]
            let w = C32::new((re * c - im * s) as f32, (re * s + im * c) as f32);
            *v = w;
        }
    }
    // The cumulant ratios.
    let mut sums = StreamSums::default();
    let mut partial = [0.0f32; StreamSums::VALUES];
    for (i, part) in z.chunks(1024).enumerate() {
        sums.add(&mut partial, i * 1024, part, 1.0);
    }
    let c = Cumulants::of(&sums.take(&mut partial), k as f64, 1.0);
    if !c.is_bad() && c.c42.abs() >= 1e-3 * c.c21 * c.c21 {
        let a42 = c.c42.abs();
        y.r20 = finite(libm::hypot(c.c20.0, c.c20.1) / libm::sqrt(a42));
        y.r40 = finite(libm::hypot(c.c40.0, c.c40.1) / a42);
        y.r63 = finite(c.c63 / (a42 * libm::sqrt(a42)));
    }
    // The QAM grids.
    let (m2, m4) = z.iter().fold((0.0f64, 0.0f64), |(a, b), v| {
        let p = f64::from(v.re) * f64::from(v.re) + f64::from(v.im) * f64::from(v.im);
        (a + p, b + p * p)
    });
    let (m2, m4) = (m2 / k as f64, m4 / k as f64);
    y.mer16_db = grid_mer(z, Grid::of(SymbolMapConstellation::Qam16), m2, m4);
    y.mer64_db = grid_mer(z, Grid::of(SymbolMapConstellation::Qam64), m2, m4);
    y
}

/// The strongest line of `z^p` over the segments of 1024 symbols: its strength in dB and its
/// frequency in cycles per symbol.
fn power_line<S: Storage>(e: &mut LineEngine<S>, z: &[C32], p: u32) -> (Option<f64>, Option<f64>) {
    let sq = |v: C32| C32::new(v.re * v.re - v.im * v.im, 2.0 * v.re * v.im);
    for seg in z.chunks_exact(SYMBOL_FFT) {
        let (work, window) = (e.work.as_mut(), e.window.as_ref());
        for ((o, &v), &h) in work.iter_mut().zip(seg).zip(window) {
            let mut y = sq(v);
            if p >= 4 {
                y = sq(y);
            }
            if p >= 8 {
                y = sq(y);
            }
            *o = C32::new(y.re * h, y.im * h);
        }
        if e.add_segment().is_err() {
            return (None, None);
        }
    }
    e.spectrum(false);
    let peaks = e.search(Search::Circular, 1);
    let out = peaks.as_slice().first().map_or((None, None), |pk| {
        let n = SYMBOL_FFT;
        #[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss, reason = "below 1024")]
        let signed = if pk.bin < n / 2 {
            pk.bin as f64
        } else {
            pk.bin as f64 - n as f64
        };
        let f = (signed + e.refine(pk.bin, Search::Circular)) / n as f64;
        (strength_db(pk.r), Some(f))
    });
    e.clear();
    out
}

/// The raw MER of the grid over `z` at the gain of the moments and the blind phase per piece.
fn grid_mer(z: &[C32], grid: Grid, m2: f64, m4: f64) -> Option<f64> {
    let GridKind::Square(sq) = grid.kind else {
        return None;
    };
    let s = ((2.0 * m2 * m2 - m4) / (2.0 - grid.ka)).clamp(m2 / 11.0, m2);
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let gain = grid.scale / libm::sqrt(s);
    let ep_arg = libm::atan2(grid.ep.1, grid.ep.0);
    let (mut d, mut e) = (0.0f64, 0.0f64);
    for piece in z.chunks(PIECE) {
        let q = piece.iter().fold((0.0f64, 0.0f64), |(a, b), v| {
            let (re, im) = (f64::from(v.re), f64::from(v.im));
            let (r2, i2) = (re * re - im * im, 2.0 * re * im);
            (a + r2 * r2 - i2 * i2, b + 2.0 * r2 * i2)
        });
        let phi = (libm::atan2(q.1, q.0) - ep_arg) / 4.0;
        let (sn, cs) = (libm::sin(-phi) * gain, libm::cos(-phi) * gain);
        #[allow(clippy::cast_possible_truncation, reason = "the rotation in f32")]
        let (sn, cs) = (sn as f32, cs as f32);
        for v in piece {
            let y = C32::new(v.re * cs - v.im * sn, v.re * sn + v.im * cs);
            let (dd, err) = sq.decide(y);
            d += f64::from(dd.re * dd.re + dd.im * dd.im);
            e += f64::from(err.re * err.re + err.im * err.im);
        }
    }
    (e > 0.0).then(|| 10.0 * libm::log10(d / e)).and_then(finite)
}

impl<S: Storage> Block for ModulationEstimateBlock<S> {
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
            self.seen += take;
            consumed += take;
            if self.fill == n {
                self.fill = 0;
                self.segment_end()?;
                if self.seen == self.config.window {
                    self.seen = 0;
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
        self.clear_estimate();
        if let Some(r) = self.rated.as_mut() {
            r.state.reset();
            r.chain.sync.reset();
            r.chain.taps_fir.reset();
        }
        self.g = 1.0;
        self.fill = 0;
        self.seen = 0;
        self.bad = 0;
        self.estimates = 0;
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

    fn len(f: impl FnOnce(&mut JsonBuf) -> core::fmt::Result) -> usize {
        let mut j = JsonBuf::new();
        f(&mut j).unwrap();
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert!(v.is_object());
        j.as_bytes().len()
    }

    #[test]
    fn the_longest_records_fit_and_parse() {
        let m = ModulationFigures {
            index: 0,
            n: u64::MAX,
            class: ModulationClass::Multicarrier,
            score: Some(0.5),
            second: Some(ModulationClass::Multicarrier),
            second_score: Some(0.5),
            fsk_index: Some(-9.9999),
            symbols: u32::MAX,
            bad: u32::MAX,
            scores: Some([0.5; 13]),
        };
        assert_eq!(len(|j| m.write(j)), 182);
        assert_eq!(len(|j| m.write_scores(j)), 197);
        // The longest `{:.4e}`: 11 characters (below 1e-30 a value prints as 0).
        let w = Some(-1.2345e300);
        let d = Some(-999.9);
        let s = SampleFeatures {
            kappa: w,
            carrier: Some(9.9999),
            carrier_db: d,
            power_line_db: d,
            delay_line_db: d,
            if_kurt: w,
            if_modes: Some(8),
            if_spacing: w,
        };
        assert_eq!(len(|j| s.write(j)), 189);
        let y = SymbolFeatures {
            zero_share: Some(1.0),
            x2_db: d,
            x4_db: d,
            x8_db: d,
            x2_freq: Some(-9.9999),
            x4_freq: Some(-9.9999),
            x8_freq: None,
            r20: w,
            r40: w,
            r63: w,
            mer16_db: d,
            mer64_db: d,
        };
        assert_eq!(len(|j| y.write(j)), 217);
    }

    #[test]
    fn the_scores_sum_to_one() {
        let s = SampleFeatures {
            kappa: Some(1.5),
            carrier: Some(0.05),
            carrier_db: Some(3.0),
            power_line_db: Some(20.0),
            delay_line_db: Some(18.0),
            if_kurt: Some(3.2),
            if_modes: Some(1),
            if_spacing: None,
        };
        let y = SymbolFeatures {
            zero_share: Some(0.0),
            x2_db: Some(5.0),
            x4_db: Some(20.0),
            x8_db: Some(21.0),
            x2_freq: Some(0.01),
            x4_freq: Some(0.0),
            x8_freq: Some(0.0),
            r20: Some(0.02),
            r40: Some(0.98),
            r63: Some(3.72),
            mer16_db: Some(30.0),
            mer64_db: Some(15.0),
        };
        let sc = tree(true, &s, &y);
        assert!((sc.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(ranked(&sc).0, 9, "{sc:?}");
        let sc = tree(false, &s, &y);
        assert!((sc.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let none = tree(true, &SampleFeatures::default(), &SymbolFeatures::default());
        assert_eq!(none[12], 1.0);
    }
}
