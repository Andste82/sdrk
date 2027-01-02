//! `cumulants`: the normalised cumulants C20, C21, C40, C41, C42 and C63 of a `c32` stream of
//! symbols per window, or per lane of a lane stream and pooled over groups of lanes, with the
//! bias of the noise removed, as JSON records. The sums are `cumulant_sums`.

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::cumulant_sums::{Cumulants, Normalised, SUMS, StreamSums, lane_sums, lanes_step};
use super::line_spectrum::check_rate;
use super::noise_floor::check_f64;
use super::record::{db, power_db, sci};
use super::{check_count, head, tail, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Lanes, LanesRef, Packets};
use crate::storage::{Plan, Storage};

/// The fewest symbols (steps) of a window.
pub const CUMULANTS_MIN_WINDOW: usize = 64;
/// The most symbols (steps) of a window.
pub const CUMULANTS_MAX_WINDOW: usize = 1 << 20;
/// The most lanes of a lane input and of a group.
pub const CUMULANTS_MAX_LANES: usize = 65_536;
/// The largest `noise_power`.
const MAX_NOISE_POWER: f64 = 1e12;

const NOISES: &[&str] = &["none", "power", "inactive_lanes"];

/// Description of the `cumulants` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "cumulants",
    summary: "Measures the normalised cumulants C20, C40, C41, C42 and C63 of symbols, per window or per lane.",
    details: "A sink of the stream: c32 symbols (one sample per symbol, after symbol_sync), or \
        lanes of c32 (one symbol per lane and step, the output of fft behind to_lanes). Per \
        window of window symbols (steps), counted from the start, every value x is scaled by \
        the gain g = P^(-1/2) of the mean power P of the window before (1 after the start, \
        where P is below 1e-30, and kept behind a window with a NaN or an infinity), u = g x in \
        f32, and the sums of u, u^2, p = |u|^2, u^2 u^2, u^2 p, p p and p p p give the moments \
        M10 .. M63 of the window (eight f32 lanes by the position of the value, added to f64 \
        every 1024 values; on lanes f64 per lane). The cumulants by the zero-mean formulas: C20 \
        = M20, C21 = M21, C40 = M40 - 3 M20^2, C41 = M41 - 3 M20 M21, C42 = M42 - |M20|^2 - 2 \
        M21^2, C63 = M63 - 9 M21 M42 + 12 M21^3 - 6 Re(M20 conj(M41)) + 18 |M20|^2 M21. \
        Circular Gaussian noise of power s2 adds s2 to C21 only: with s = g^2 s2 the signal is \
        S = C21 - s and the figures are c20 = |C20| / S, c40 = |C40| / S^2, c41 = |C41| / S^2, \
        c42 = C42 / S^2, c63 = C63 / S^3 (BPSK 1, 2, 2, -2, 16; QPSK 0, 1, 0, -1, 4; 8PSK 0, 0, \
        0, -1, 4; 16-QAM 0, 0.68, 0, -0.68, 2.08; Gaussian 0), power_dbfs = 10 log10(C21 / g^2), \
        snr_db = 10 log10(S / s), dc_db = 10 log10(|M10|^2 / C21) (the mean that the formulas \
        leave in). s2 is 0 (noise none), noise_power (power) or the mean power of the inactive \
        lanes (inactive_lanes, lanes only). Stream: per window a record {type cumulants, n, \
        power_dbfs, snr_db, c20, c40, c41, c42, c63, dc_db, bad}. Lanes: every lane has its own \
        gain and figures; a lane is active when it has no bad value and its mean power is at \
        most min_lane_db below that of the strongest lane (and above 0); per group of group_lanes \
        consecutive lanes (0: all) a record {type cumulant_group, group, first, lanes, active, \
        power_dbfs (of the mean power), snr_db (of the mean signal power over s2), c20, c40, \
        c42, c63 (the means over the active lanes), c42_std (the standard deviation of their \
        c42), bad} and with lane_records one record {type cumulant_lane, lane, power_dbfs, c20, \
        c40, c42, c63, bad} per active lane. Every record has the index of the first symbol \
        (step) of its window. A figure is null where it is not valid: every real figure with a \
        value whose p^3 is not finite (NaN, an infinity or an overflow of f32; bad counts \
        them); power_dbfs and dc_db need C21 > 0; c20 .. c63 need S >= 0.2 C21; snr_db also s \
        > 0. dB to one decimal, the cumulants {:.4e}. Storage: 384 bytes for the partial sums \
        of a stream, 100 bytes per lane on lanes.",
    inputs: &[PortDesc {
        name: "in",
        types: &[
            PortType::C32,
            PortType::Lanes {
                elem: LaneElem::C32,
                width_param: "",
            },
        ],
        description: "Symbols, one sample per symbol, or lanes of symbols, one per lane and \
            step.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "The cumulants, cumulant_group and cumulant_lane records as JSON text \
            packets.",
    }],
    params: &[
        ParamDesc {
            name: "window",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: CUMULANTS_MIN_WINDOW as i64,
                max: CUMULANTS_MAX_WINDOW as i64,
                default: Some(4096),
            },
            typical: "4096",
            mutability: Mutability::Build,
            description: "Symbols (stream) or steps (lanes) per record, 64 to 2^20.",
        },
        ParamDesc {
            name: "noise",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: NOISES,
                default: 0,
            },
            typical: "none; inactive_lanes behind fft with guard carriers",
            mutability: Mutability::Runtime,
            description: "The noise power removed: none, noise_power (power) or the mean power \
                of the inactive lanes (inactive_lanes, lanes only).",
        },
        ParamDesc {
            name: "noise_power",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: 0.0,
                max: MAX_NOISE_POWER,
                default: Some(0.0),
            },
            typical: "the noise power of the symbols in the units of |x|^2",
            mutability: Mutability::Runtime,
            description: "s2 for noise power, in the units of |x|^2, 0 to 1e12.",
        },
        ParamDesc {
            name: "group_lanes",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 0,
                max: CUMULANTS_MAX_LANES as i64,
                default: Some(0),
            },
            typical: "0; the carriers of a group",
            mutability: Mutability::Build,
            description: "Lanes only: lanes per group, consecutive in lane order, 0 to 65536; \
                0 one group of all lanes.",
        },
        ParamDesc {
            name: "lane_records",
            unit: Unit::None,
            kind: ParamKind::Bool { default: false },
            typical: "false",
            mutability: Mutability::Build,
            description: "Lanes only: a record per active lane.",
        },
        ParamDesc {
            name: "min_lane_db",
            unit: Unit::Decibel,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 60.0,
                default: Some(20.0),
            },
            typical: "20",
            mutability: Mutability::Runtime,
            description: "Lanes only: a lane is active when its mean power is at most this far \
                below the strongest lane, 0 to 60 dB.",
        },
    ],
    required: &[],
};

/// The noise power that [`CumulantsBlock`] and [`CumulantsLanesBlock`] remove.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CumulantsNoise {
    /// None: the figures keep the noise.
    #[default]
    None,
    /// The power `noise_power`.
    Power,
    /// The mean power of the inactive lanes (lanes only).
    InactiveLanes,
}

impl CumulantsNoise {
    fn index(self) -> u16 {
        match self {
            Self::None => 0,
            Self::Power => 1,
            Self::InactiveLanes => 2,
        }
    }

    fn from_index(i: u16) -> Self {
        match i {
            1 => Self::Power,
            2 => Self::InactiveLanes,
            _ => Self::None,
        }
    }
}

/// Configuration of [`CumulantsBlock`] and [`CumulantsLanesBlock`].
///
/// ```
/// use sdrk_blocks::{CumulantsConfig, CumulantsNoise};
/// let cfg = CumulantsConfig { noise: CumulantsNoise::Power, noise_power: 0.1, ..Default::default() };
/// assert!(cfg.validate(false).is_ok());
/// // The inactive lanes exist only on lanes.
/// let lanes = CumulantsConfig { noise: CumulantsNoise::InactiveLanes, ..cfg };
/// assert!(lanes.validate(false).is_err() && lanes.validate(true).is_ok());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CumulantsConfig {
    /// `W`, symbols (stream) or steps (lanes) per record, 64 to 2^20.
    pub window: usize,
    /// The noise power removed (runtime).
    pub noise: CumulantsNoise,
    /// `s2` for [`CumulantsNoise::Power`], in the units of `|x|^2` (0 to 1e12, runtime).
    pub noise_power: f64,
    /// Lanes only: lanes per group (0 to 65536; 0 all).
    pub group_lanes: usize,
    /// Lanes only: a record per active lane.
    pub lane_records: bool,
    /// Lanes only: the activity threshold below the strongest lane in dB (0 to 60, runtime).
    pub min_lane_db: f64,
}

impl Default for CumulantsConfig {
    fn default() -> Self {
        Self {
            window: 4096,
            noise: CumulantsNoise::None,
            noise_power: 0.0,
            group_lanes: 0,
            lane_records: false,
            min_lane_db: 20.0,
        }
    }
}

impl CumulantsConfig {
    /// Checks the configuration for a stream (`lanes` false) or a lane input.
    ///
    /// # Errors
    /// `OutOfRange` for a parameter outside its range; `InvalidParameter` (`noise`) for
    /// `inactive_lanes` on a stream.
    pub fn validate(&self, lanes: bool) -> Result<()> {
        check_count("window", self.window, CUMULANTS_MIN_WINDOW, CUMULANTS_MAX_WINDOW)?;
        check_f64("noise_power", self.noise_power, 0.0, MAX_NOISE_POWER)?;
        check_count("group_lanes", self.group_lanes, 0, CUMULANTS_MAX_LANES)?;
        check_f64("min_lane_db", self.min_lane_db, 0.0, 60.0)?;
        if !lanes && self.noise == CumulantsNoise::InactiveLanes {
            return Err(Error::InvalidParameter {
                name: "noise",
                reason: "inactive_lanes needs a lane input",
            });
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
            "window" => self.window = value.as_usize()?,
            "noise" => self.noise = CumulantsNoise::from_index(value.as_choice()?),
            "noise_power" => self.noise_power = value.as_f64()?,
            "group_lanes" => self.group_lanes = value.as_usize()?,
            "lane_records" => self.lane_records = value.as_bool()?,
            "min_lane_db" => self.min_lane_db = value.as_f64()?,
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
            "window" => Ok(int(self.window)),
            "noise" => Ok(ParamValue::Choice(self.noise.index())),
            "noise_power" => Ok(ParamValue::F64(self.noise_power)),
            "group_lanes" => Ok(int(self.group_lanes)),
            "lane_records" => Ok(ParamValue::Bool(self.lane_records)),
            "min_lane_db" => Ok(ParamValue::F64(self.min_lane_db)),
            _ => unknown(),
        }
    }

    /// The noise power `s2` in input units for the stream and `noise: power`.
    fn stream_noise(&self) -> f64 {
        if self.noise == CumulantsNoise::Power {
            self.noise_power
        } else {
            0.0
        }
    }

    /// A runtime change: checked against the input kind, then taken.
    fn change(&mut self, name: &str, value: ParamValue, lanes: bool) -> Result<()> {
        let mut c = *self;
        c.put(name, value)?;
        c.validate(lanes)?;
        *self = c;
        Ok(())
    }
}

/// The figures of a `cumulants` record, unrounded; `None` for a figure that is not valid or
/// not finite (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CumulantFigures {
    /// The first symbol of the window (the packet index).
    pub index: u64,
    /// The symbols of the window, `W`.
    pub n: u64,
    /// The mean power, in dBFS.
    pub power_dbfs: Option<f64>,
    /// The signal power over the noise power, in dB.
    pub snr_db: Option<f64>,
    /// `|C20| / S`.
    pub c20: Option<f64>,
    /// `|C40| / S^2`.
    pub c40: Option<f64>,
    /// `|C41| / S^2`.
    pub c41: Option<f64>,
    /// `C42 / S^2`.
    pub c42: Option<f64>,
    /// `C63 / S^3`.
    pub c63: Option<f64>,
    /// The power of the mean over the mean power, in dB.
    pub dc_db: Option<f64>,
    /// The values whose `p^3` is not finite.
    pub bad: u32,
}

/// The figures of a `cumulant_group` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CumulantGroupFigures {
    /// The group.
    pub group: u32,
    /// Its first lane.
    pub first: u32,
    /// Its lanes.
    pub lanes: u32,
    /// Its active lanes.
    pub active: u32,
    /// The mean power of the active lanes, in dBFS.
    pub power_dbfs: Option<f64>,
    /// Their mean signal power over the noise power, in dB.
    pub snr_db: Option<f64>,
    /// The mean of their `c20`.
    pub c20: Option<f64>,
    /// The mean of their `c40`.
    pub c40: Option<f64>,
    /// The mean of their `c42`.
    pub c42: Option<f64>,
    /// The mean of their `c63`.
    pub c63: Option<f64>,
    /// The standard deviation of their `c42`.
    pub c42_std: Option<f64>,
    /// The values of the lanes of the group whose `p^3` is not finite.
    pub bad: u32,
}

/// The figures of a `cumulant_lane` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CumulantLaneFigures {
    /// The lane.
    pub lane: u32,
    /// Its mean power, in dBFS.
    pub power_dbfs: Option<f64>,
    /// `|C20| / S`.
    pub c20: Option<f64>,
    /// `|C40| / S^2`.
    pub c40: Option<f64>,
    /// `C42 / S^2`.
    pub c42: Option<f64>,
    /// `C63 / S^3`.
    pub c63: Option<f64>,
    /// Its values whose `p^3` is not finite.
    pub bad: u32,
}

fn nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// Writes `,"key":` and a cumulant in the form `{:.4e}`.
fn cum(j: &mut JsonBuf, key: &str, v: Option<f64>) -> core::fmt::Result {
    j.write_char(',')?;
    sci(j, key, nan(v))
}

impl CumulantFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(j, "{{\"type\":\"cumulants\",\"n\":{},", self.n)?;
        db(j, "power_dbfs", nan(self.power_dbfs))?;
        j.write_char(',')?;
        db(j, "snr_db", nan(self.snr_db))?;
        cum(j, "c20", self.c20)?;
        cum(j, "c40", self.c40)?;
        cum(j, "c41", self.c41)?;
        cum(j, "c42", self.c42)?;
        cum(j, "c63", self.c63)?;
        j.write_char(',')?;
        db(j, "dc_db", nan(self.dc_db))?;
        write!(j, ",\"bad\":{}}}", self.bad)
    }
}

impl CumulantGroupFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(
            j,
            "{{\"type\":\"cumulant_group\",\"group\":{},\"first\":{},\"lanes\":{},\"active\":{},",
            self.group, self.first, self.lanes, self.active
        )?;
        db(j, "power_dbfs", nan(self.power_dbfs))?;
        j.write_char(',')?;
        db(j, "snr_db", nan(self.snr_db))?;
        cum(j, "c20", self.c20)?;
        cum(j, "c40", self.c40)?;
        cum(j, "c42", self.c42)?;
        cum(j, "c63", self.c63)?;
        cum(j, "c42_std", self.c42_std)?;
        write!(j, ",\"bad\":{}}}", self.bad)
    }
}

impl CumulantLaneFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(j, "{{\"type\":\"cumulant_lane\",\"lane\":{},", self.lane)?;
        db(j, "power_dbfs", nan(self.power_dbfs))?;
        cum(j, "c20", self.c20)?;
        cum(j, "c40", self.c40)?;
        cum(j, "c42", self.c42)?;
        cum(j, "c63", self.c63)?;
        write!(j, ",\"bad\":{}}}", self.bad)
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("cumulants"))
}

fn packet(index: u64, j: &JsonBuf) -> Result<Packet> {
    Packet::new(index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a count of values, saturated to u32"
)]
fn count(v: f64) -> u32 {
    if v >= f64::from(u32::MAX) {
        u32::MAX
    } else if v > 0.0 {
        v as u32
    } else {
        0
    }
}

/// `power_dbfs` and `dc_db` of a window: `C21 > 0` and no bad value.
fn power_figures(c: &Cumulants) -> (Option<f64>, Option<f64>) {
    if c.is_bad() || !(c.c21 > 0.0) {
        return (None, None);
    }
    let dc = (c.m10.0 * c.m10.0 + c.m10.1 * c.m10.1) / c.c21;
    (power_db(c.power()), power_db(dc))
}

// ------------------------------------------------------------------ the stream block

/// The kind `cumulants` on a `C32` stream of symbols: the `cumulants` records of
/// `docs/blocks/cumulants.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, CumulantsBlock, CumulantsConfig};
/// use sdrk_kernels::{C32, Rate};
/// use sdrk_proto::Packet;
/// let cfg = CumulantsConfig { window: 256, ..Default::default() };
/// let rate = Rate::hz(10_000)?;
/// let bytes = CumulantsBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut b = CumulantsBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // BPSK: c42 = -2, c63 = 16.
/// let x: Vec<C32> = (0..256u32).map(|n| C32::new(if n * 7919 % 13 < 6 { 0.5 } else { -0.5 }, 0.0)).collect();
/// let mut out = vec![Packet::default(); 2];
/// assert_eq!(b.process(&x, &mut out)?.produced, 1);
/// let f = b.last_figures().unwrap();
/// assert!((f.c42.unwrap() + 2.0).abs() < 1e-3 && (f.c63.unwrap() - 16.0).abs() < 1e-2);
/// assert!(out[0].data().starts_with(b"{\"type\":\"cumulants\",\"n\":256,\"power_dbfs\":-6.0,"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct CumulantsBlock<S: Storage> {
    config: CumulantsConfig,
    /// The gain of the current window, rounded to `f32`.
    g: f32,
    seen: usize,
    start: u64,
    sums: StreamSums,
    /// The partial sums of the current group of values (in the storage).
    partial: S::Buf<f32>,
    last: Option<CumulantFigures>,
    /// Whether the record of the last window waits for room.
    pending: bool,
}

impl<S: Storage> core::fmt::Debug for CumulantsBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CumulantsBlock")
            .field("config", &self.config)
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> CumulantsBlock<S> {
    /// Creates the block.
    ///
    /// # Errors
    /// See [`CumulantsConfig::validate`]; `InvalidParameter` for a rate above 2^32 Hz;
    /// `Storage` if the storage is too small.
    pub fn new(config: &CumulantsConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(false)?;
        check_rate(rate_in)?;
        Ok(Self {
            config: *config,
            g: 1.0,
            seen: 0,
            start: 0,
            sums: StreamSums::default(),
            partial: storage.alloc::<f32>(StreamSums::VALUES)?,
            last: None,
            pending: false,
        })
    }

    /// Bytes of storage that [`CumulantsBlock::new`] takes from an arena: 384 for the partial
    /// sums.
    ///
    /// # Errors
    /// As [`CumulantsBlock::new`].
    pub fn storage_bytes(config: &CumulantsConfig, rate_in: Rate) -> Result<usize> {
        config.validate(false)?;
        check_rate(rate_in)?;
        let mut plan = Plan::default();
        plan.add::<f32>(StreamSums::VALUES)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound `1 / W`.
    ///
    /// # Errors
    /// As [`CumulantsBlock::new`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &CumulantsConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(false)?;
        check_rate(rate_in)?;
        Ok(rate_in.scale(Self::bound(config)?)?)
    }

    fn bound(config: &CumulantsConfig) -> Result<Ratio> {
        Ok(Ratio::new(1, config.window as u64)?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &CumulantsConfig {
        &self.config
    }

    /// The figures of the last `cumulants` record, unrounded.
    pub fn last_figures(&self) -> Option<&CumulantFigures> {
        self.last.as_ref()
    }

    /// Ends a window: its figures and the gain of the next one.
    #[cold]
    #[inline(never)]
    fn window_end(&mut self) {
        let w = self.config.window;
        let s = self.sums.take(self.partial.as_mut());
        let g = f64::from(self.g);
        let c = Cumulants::of(&s, w as f64, g);
        let noise = g * g * self.config.stream_noise();
        let f: Normalised = c.normalised(noise);
        let (power_dbfs, dc_db) = power_figures(&c);
        let snr = if noise > 0.0 && f.c42.is_some() {
            power_db((c.c21 - noise) / noise)
        } else {
            None
        };
        self.last = Some(CumulantFigures {
            index: self.start,
            n: w as u64,
            power_dbfs,
            snr_db: snr,
            c20: f.c20,
            c40: f.c40,
            c41: f.c41,
            c42: f.c42,
            c63: f.c63,
            dc_db,
            bad: count(c.bad),
        });
        #[allow(clippy::cast_possible_truncation, reason = "the gain rounded once to f32")]
        let next = c.next_gain() as f32;
        self.g = next;
        self.pending = true;
        self.seen = 0;
        self.start += w as u64;
    }

    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let (Some(f), true) = (self.last, self.pending) else {
            return Ok(0);
        };
        let Some(slot) = out.first_mut() else {
            return Ok(0);
        };
        let mut j = JsonBuf::new();
        // Cannot fail: the longest record is 203 bytes (tested).
        f.write(&mut j).map_err(|_| internal())?;
        *slot = packet(f.index, &j)?;
        self.pending = false;
        Ok(1)
    }
}

impl<S: Storage> Block for CumulantsBlock<S> {
    type In = C32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        let mut consumed = 0usize;
        while !self.pending && consumed < input.len() {
            let n = (input.len() - consumed).min(self.config.window - self.seen);
            let x = head(tail(input, consumed)?, n)?;
            self.sums.add(self.partial.as_mut(), self.seen, x, self.g);
            self.seen += n;
            consumed += n;
            if self.seen == self.config.window {
                self.window_end();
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
        self.g = 1.0;
        self.seen = 0;
        self.start = 0;
        self.sums = StreamSums::default();
        self.partial.as_mut().fill(0.0);
        self.last = None;
        self.pending = false;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        self.config.change(name, value, false)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}

// ------------------------------------------------------------------ the lanes block

/// The kind `cumulants` on a lane stream: per lane its own gain and figures, the group and lane
/// records of `docs/blocks/cumulants.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, CumulantsConfig, CumulantsLanesBlock, LanesRef};
/// use sdrk_kernels::C32;
/// use sdrk_proto::Packet;
/// let cfg = CumulantsConfig { window: 64, lane_records: true, ..Default::default() };
/// let bytes = CumulantsLanesBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, 2)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut b = CumulantsLanesBlock::new(&cfg, 2, &mut ArenaStorage::new(&mut mem))?;
/// // Two lanes of QPSK at different levels and phases.
/// let h = core::f32::consts::FRAC_1_SQRT_2;
/// let mut data = Vec::new();
/// for n in 0..64u32 {
///     let (a, b) = (if n * 7 % 5 < 2 { h } else { -h }, if n * 3 % 7 < 3 { h } else { -h });
///     data.push(C32::new(a, b));
///     data.push(C32::new(0.5 * b, -0.5 * a));
/// }
/// let tags = vec![0u32; 64];
/// let mut out = vec![Packet::default(); 8];
/// let p = b.process(LanesRef::new(&data, &tags, 2)?, &mut out)?;
/// // One group and two lane records.
/// assert_eq!((p.consumed, p.produced), (64, 3));
/// assert!(b.group_figures(0).unwrap().c42.unwrap() < -0.8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct CumulantsLanesBlock<S: Storage> {
    config: CumulantsConfig,
    width: usize,
    /// Lanes per group and the groups.
    per_group: usize,
    groups: usize,
    /// The twelve sums per lane, `width` values each.
    sums: S::Buf<f64>,
    /// The gain per lane, rounded to `f32`.
    gain: S::Buf<f32>,
    seen: usize,
    start: u64,
    /// The window whose records are written and whose gains are updated before the next step.
    done: bool,
    /// The activity level and the noise power `s2` of the last window, in input units.
    level: f64,
    noise: f64,
    /// The next record of the last window: its group and the next lane of it (`None` before the
    /// group record).
    cursor: Option<(usize, Option<usize>)>,
    last: Option<CumulantGroupFigures>,
}

impl<S: Storage> core::fmt::Debug for CumulantsLanesBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CumulantsLanesBlock")
            .field("config", &self.config)
            .field("width", &self.width)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> CumulantsLanesBlock<S> {
    /// Creates the block for an input of `width` lanes.
    ///
    /// # Errors
    /// See [`CumulantsConfig::validate`]; `InvalidParameter` (`width`) for 0 or more than 65 536
    /// lanes; `Storage` if the storage is too small.
    pub fn new(config: &CumulantsConfig, width: usize, storage: &mut S) -> Result<Self> {
        let (per_group, groups) = Self::shape(config, width)?;
        let sums = storage.alloc::<f64>(SUMS * width)?;
        let mut gain = storage.alloc::<f32>(width)?;
        gain.as_mut().fill(1.0);
        Ok(Self {
            config: *config,
            width,
            per_group,
            groups,
            sums,
            gain,
            seen: 0,
            start: 0,
            done: false,
            level: 0.0,
            noise: 0.0,
            cursor: None,
            last: None,
        })
    }

    fn shape(config: &CumulantsConfig, width: usize) -> Result<(usize, usize)> {
        config.validate(true)?;
        if !(1..=CUMULANTS_MAX_LANES).contains(&width) {
            return Err(Error::InvalidParameter {
                name: "width",
                reason: "the lane stream must have 1 to 65536 lanes",
            });
        }
        let per = if config.group_lanes == 0 {
            width
        } else {
            config.group_lanes.min(width)
        };
        Ok((per, width.div_ceil(per)))
    }

    /// Bytes of storage that [`CumulantsLanesBlock::new`] takes from an arena: 100 bytes per
    /// lane.
    ///
    /// # Errors
    /// As [`CumulantsLanesBlock::new`].
    pub fn storage_bytes(config: &CumulantsConfig, width: usize) -> Result<usize> {
        Self::shape(config, width)?;
        let mut plan = Plan::default();
        plan.add::<f64>(SUMS * width)?;
        plan.add::<f32>(width)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the step rate times the bound `(G + W_l) / W` with
    /// `lane_records`, `G / W` without.
    ///
    /// # Errors
    /// As [`CumulantsLanesBlock::new`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &CumulantsConfig, width: usize, rate_in: Rate) -> Result<Rate> {
        let (_, groups) = Self::shape(config, width)?;
        check_rate(rate_in)?;
        Ok(rate_in.scale(Self::bound(config, groups, width)?)?)
    }

    fn bound(config: &CumulantsConfig, groups: usize, width: usize) -> Result<Ratio> {
        let per = groups + if config.lane_records { width } else { 0 };
        Ok(Ratio::new(per as u64, config.window as u64)?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &CumulantsConfig {
        &self.config
    }

    /// The width of the input.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The figures of the last `cumulant_group` record, unrounded.
    pub fn last_figures(&self) -> Option<&CumulantGroupFigures> {
        self.last.as_ref()
    }

    /// The cumulants of lane `l` of the last window.
    fn lane(&self, l: usize) -> Cumulants {
        let s = lane_sums(self.sums.as_ref(), self.width, l);
        let g = f64::from(self.gain.as_ref().get(l).copied().unwrap_or(1.0));
        Cumulants::of(&s, self.config.window as f64, g)
    }

    /// Whether a lane of the last window is active: no bad value, a power above 0 and at
    /// least the activity level.
    fn is_active(&self, c: &Cumulants) -> bool {
        !c.is_bad() && c.c21 > 0.0 && c.power() >= self.level
    }

    /// The normalised figures of a lane with the noise of the last window removed.
    fn normalised(&self, c: &Cumulants) -> Normalised {
        c.normalised(c.g * c.g * self.noise)
    }

    /// The figures of lane `l` of the last window, unrounded, until the next window takes its
    /// first step.
    pub fn lane_figures(&self, l: usize) -> Option<CumulantLaneFigures> {
        if !self.done || l >= self.width {
            return None;
        }
        let c = self.lane(l);
        let f = self.normalised(&c);
        Some(CumulantLaneFigures {
            lane: u32::try_from(l).unwrap_or(0),
            power_dbfs: power_figures(&c).0,
            c20: f.c20,
            c40: f.c40,
            c42: f.c42,
            c63: f.c63,
            bad: count(c.bad),
        })
    }

    /// Whether lane `l` of the last window is active, until the next window takes its first
    /// step.
    pub fn lane_active(&self, l: usize) -> bool {
        self.done && l < self.width && self.is_active(&self.lane(l))
    }

    /// The figures of group `g` of the last window, unrounded, until the next window takes its
    /// first step.
    pub fn group_figures(&self, g: usize) -> Option<CumulantGroupFigures> {
        if !self.done || g >= self.groups {
            return None;
        }
        let first = g * self.per_group;
        let end = (first + self.per_group).min(self.width);
        let (mut power, mut active, mut bad) = (0.0f64, 0u32, 0.0f64);
        // The sums of the valid normalised figures: count, c20, c40, c42, c42^2, c63.
        let mut m = [0.0f64; 6];
        for l in first..end {
            let c = self.lane(l);
            bad += c.bad;
            if !self.is_active(&c) {
                continue;
            }
            active += 1;
            power += c.power();
            let f = self.normalised(&c);
            if let (Some(a), Some(b), Some(d), Some(e)) = (f.c20, f.c40, f.c42, f.c63) {
                for (s, v) in m.iter_mut().zip([1.0, a, b, d, d * d, e]) {
                    *s += v;
                }
            }
        }
        let mean = |v: f64| (m[0] > 0.0).then(|| v / m[0]).and_then(finite);
        let (power_dbfs, snr_db) = if active > 0 {
            let p = power / f64::from(active);
            let snr = (self.noise > 0.0 && m[0] > 0.0)
                .then(|| power_db((p - self.noise) / self.noise))
                .flatten();
            (power_db(p), snr)
        } else {
            (None, None)
        };
        let c42 = mean(m[3]);
        let std = c42.and_then(|c| mean(m[4]).map(|q| libm::sqrt((q - c * c).max(0.0))));
        let u = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        Some(CumulantGroupFigures {
            group: u(g),
            first: u(first),
            lanes: u(end - first),
            active,
            power_dbfs,
            snr_db,
            c20: mean(m[1]),
            c40: mean(m[2]),
            c42,
            c63: mean(m[5]),
            c42_std: std,
            bad: count(bad),
        })
    }

    /// Ends a window: the activity level and the noise power; the records follow, then
    /// [`Self::finish`].
    #[cold]
    #[inline(never)]
    fn window_end(&mut self) {
        let mut max = f64::NEG_INFINITY;
        for l in 0..self.width {
            let c = self.lane(l);
            if !c.is_bad() && c.power() > max {
                max = c.power();
            }
        }
        self.level = max * libm::pow(10.0, -self.config.min_lane_db / 10.0);
        self.noise = match self.config.noise {
            CumulantsNoise::None => 0.0,
            CumulantsNoise::Power => self.config.noise_power,
            CumulantsNoise::InactiveLanes => {
                let (mut sum, mut k) = (0.0f64, 0u32);
                for l in 0..self.width {
                    let c = self.lane(l);
                    if !c.is_bad() && !self.is_active(&c) {
                        sum += c.power();
                        k += 1;
                    }
                }
                if k > 0 { sum / f64::from(k) } else { 0.0 }
            }
        };
        self.done = true;
        self.cursor = Some((0, None));
        self.seen = 0;
    }

    /// Updates the gain of every lane from its window and clears the sums for the next window.
    #[cold]
    #[inline(never)]
    fn finish(&mut self) {
        for l in 0..self.width {
            let c = self.lane(l);
            #[allow(clippy::cast_possible_truncation, reason = "the gain rounded once to f32")]
            let g = c.next_gain() as f32;
            if let Some(slot) = self.gain.as_mut().get_mut(l) {
                *slot = g;
            }
        }
        self.sums.as_mut().fill(0.0);
        self.done = false;
        self.start += self.config.window as u64;
    }

    /// The first active lane of `from .. end` of the last window.
    fn next_active(&self, from: usize, end: usize) -> Option<usize> {
        (from..end).find(|&l| self.is_active(&self.lane(l)))
    }

    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let mut produced = 0;
        while let Some((g, lane)) = self.cursor {
            let Some(slot) = out.get_mut(produced) else {
                break;
            };
            let first = g * self.per_group;
            let end = (first + self.per_group).min(self.width);
            let mut j = JsonBuf::new();
            let next = match lane {
                None => {
                    let f = self.group_figures(g).ok_or_else(internal)?;
                    // Cannot fail: the longest record is 229 bytes (tested).
                    f.write(&mut j).map_err(|_| internal())?;
                    self.last = Some(f);
                    if self.config.lane_records {
                        self.next_active(first, end)
                    } else {
                        None
                    }
                }
                Some(l) => {
                    let f = self.lane_figures(l).ok_or_else(internal)?;
                    // Cannot fail: the longest record is 146 bytes (tested).
                    f.write(&mut j).map_err(|_| internal())?;
                    self.next_active(l + 1, end)
                }
            };
            self.cursor = match next {
                Some(l) => Some((g, Some(l))),
                None => (g + 1 < self.groups).then_some((g + 1, None)),
            };
            *slot = packet(self.start, &j)?;
            produced += 1;
        }
        Ok(produced)
    }
}

impl<S: Storage> Block for CumulantsLanesBlock<S> {
    type In = Lanes<C32>;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: LanesRef<'_, C32>, output: &mut [Packet]) -> Result<Progress> {
        if input.width() != self.width {
            return Err(Error::Core(sdrk_core::Error::LengthMismatch {
                expected: self.width,
                got: input.width(),
            }));
        }
        let mut produced = self.flush(output)?;
        let mut consumed = 0usize;
        while self.cursor.is_none() && consumed < input.steps() {
            if self.done {
                self.finish();
            }
            let x = input.step(consumed).ok_or_else(internal)?;
            lanes_step(x, self.gain.as_ref(), self.sums.as_mut());
            consumed += 1;
            self.seen += 1;
            if self.seen == self.config.window {
                self.window_end();
                produced += self.flush(output.get_mut(produced..).ok_or_else(internal)?)?;
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        let r = Self::bound(&self.config, self.groups, self.width).unwrap_or(Ratio::ONE);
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
        self.sums.as_mut().fill(0.0);
        self.gain.as_mut().fill(1.0);
        self.seen = 0;
        self.start = 0;
        self.done = false;
        self.level = 0.0;
        self.noise = 0.0;
        self.cursor = None;
        self.last = None;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        self.config.change(name, value, true)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit tests on the host")]
mod tests {
    use super::*;

    fn text(f: impl FnOnce(&mut JsonBuf) -> core::fmt::Result) -> JsonBuf {
        let mut j = JsonBuf::new();
        f(&mut j).unwrap();
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert!(v.is_object());
        j
    }

    #[test]
    fn the_longest_records_fit_and_parse() {
        // The longest `{:.4e}`: 11 characters (below 1e-30 a value prints as 0).
        let w = Some(-1.2345e300);
        let d = Some(-999.9);
        let s = CumulantFigures {
            index: 0,
            n: u64::MAX,
            power_dbfs: d,
            snr_db: d,
            c20: w,
            c40: w,
            c41: w,
            c42: w,
            c63: w,
            dc_db: d,
            bad: u32::MAX,
        };
        assert_eq!(text(|j| s.write(j)).as_bytes().len(), 203);
        let g = CumulantGroupFigures {
            group: 65535,
            first: 65535,
            lanes: 65536,
            active: 65536,
            power_dbfs: d,
            snr_db: d,
            c20: w,
            c40: w,
            c42: w,
            c63: w,
            c42_std: w,
            bad: u32::MAX,
        };
        assert_eq!(text(|j| g.write(j)).as_bytes().len(), 229);
        let l = CumulantLaneFigures {
            lane: 65535,
            power_dbfs: d,
            c20: w,
            c40: w,
            c42: w,
            c63: w,
            bad: u32::MAX,
        };
        assert_eq!(text(|j| l.write(j)).as_bytes().len(), 146);
    }

    #[test]
    fn the_records_follow_the_figures() {
        let s = CumulantFigures {
            index: 0,
            n: 4096,
            power_dbfs: Some(-3.1),
            snr_db: None,
            c20: Some(0.014),
            c40: Some(0.997),
            c41: Some(0.028),
            c42: Some(-1.0),
            c63: Some(4.003),
            dc_db: Some(-36.2),
            bad: 0,
        };
        assert_eq!(
            text(|j| s.write(j)).as_bytes(),
            b"{\"type\":\"cumulants\",\"n\":4096,\"power_dbfs\":-3.1,\"snr_db\":null,\"c20\":1.4000e-2,\"c40\":9.9700e-1,\"c41\":2.8000e-2,\"c42\":-1.0000e0,\"c63\":4.0030e0,\"dc_db\":-36.2,\"bad\":0}"
        );
    }
}
