//! `constellation_stats`: the quality of a constellation after a demodulator (MER and EVM
//! against the fitted grid, the level, the drift of the phase, the phase noise, the clusters),
//! per window of symbols on a stream or per lane of a lane stream and pooled over groups of lanes,
//! as JSON records.
//!
//! Every symbol is decided at the gain of the window before it, so no window is stored; the
//! sums of a window are eight `f32` lanes by the position of the symbol on a stream (added to
//! `f64` every 1024 symbols and at the end of the window) and `f64` per lane on lanes.

#![allow(
    clippy::many_single_char_names,
    reason = "the names of the formulas of the specification (D, C, E, R, Q, h, u, z, d, e)"
)]

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::decision::decide_axis;
use super::line_spectrum::check_rate;
use super::noise_floor::check_f64;
use super::record::{db, num, power_db, sci};
use super::symbol_map::{CONSTELLATION_OPTIONS, SymbolMapConstellation};
use super::{check_count, head, tail, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Lanes, LanesRef, Packets};
use crate::storage::{Plan, Storage};

/// The fewest symbols (steps) of a window.
pub const CONSTELLATION_STATS_MIN_WINDOW: usize = 64;
/// The most symbols (steps) of a window.
pub const CONSTELLATION_STATS_MAX_WINDOW: usize = 1 << 20;
/// The most points of a grid with cluster sums.
pub const CONSTELLATION_STATS_MAX_CLUSTERS: usize = 64;
/// The most lanes of a lane input and of a group.
pub const CONSTELLATION_STATS_MAX_LANES: usize = 65_536;
/// Lanes of the partial sums on a stream: symbol `j` of a window goes to lane `j % LANES`.
const LANES: usize = 8;
/// Symbols of a window after which the `f32` lanes are added to the `f64` sums.
const FOLD: usize = 1024;
/// The share of the signal in the mean power at the floor of the moments, `M2 / 11`.
const FLOOR_SIGNAL_SHARE: f64 = 1.0 / 11.0;
/// The least window of a valid phase noise.
const PHASE_NOISE_MIN_WINDOW: usize = 256;
/// `cos(pi / 8)` and `sin(pi / 8)`, the coordinates of the 8PSK points.
const C8: f32 = 0.923_879_5;
const S8: f32 = 0.382_683_43;

/// Description of the `constellation_stats` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "constellation_stats",
    summary: "Measures a constellation after a demodulator: MER, EVM, level, drift, phase noise, clusters.",
    details: "A sink of the stream: c32 symbols (one sample per symbol, after symbol_sync and \
        costas or equalize), or lanes of c32 (one symbol per lane and step, the output of fft \
        behind to_lanes or of channelize). Per window of window symbols (steps), counted from \
        the start, every symbol x is decided on the grid of constellation (the points of \
        symbol_map, unit mean power) at the gain gamma fitted in the window before: z = x / \
        gamma, d the nearest point, e = z - d. The window gives D = sum |d|^2, C = sum e d*, E0 \
        = sum |e|^2, R0 = sum Re(e d*)^2 / |d|^2, the moments M2, M4 and with blind_phase Q = \
        sum x^p (p 2 for bpsk, 8 for 8psk, 4 otherwise); the fit h = 1 + C / D, the residual E \
        = E0 - |C|^2 / D and its radial part Er = R0 - Re(C)^2 / D. Figures: mer_db = 10 \
        log10(|h|^2 D / E), evm_pct = 100 sqrt(E / (|h|^2 D)), level_dbfs = 10 log10 |gamma \
        h|^2, drift_deg = arg h (a residual frequency of f cycles per symbol gives 360 f window \
        degrees), phase_noise_deg = sqrt(max(E - 2 Er, 0) / (|h|^2 D)) in degrees (phase noise \
        adds only to the tangential error), reliable when mer_db is at least the level of the \
        grid (bpsk 8, qpsk 11, 8psk 16, qam16 18, qam64 24, qam256 30, qam1024 36 dB, about a \
        symbol error rate of 1e-3; below it the reading is high). The gain of the next window \
        is gamma h when reliable, else of the signal power of the moments sqrt((2 M2^2 - M4) / (2 - \
        ka)) held between M2 / 11 and M2 with the phase (arg Q - arg Ep) / p (blind_phase, behind an \
        fft without equalisation) or 0 (behind a carrier loop). The first window only measures \
        the gain and gives no record. Stream: per window a record {type constellation, n, \
        mer_db, evm_pct, level_dbfs, drift_deg, phase_noise_deg, reliable, clusters, bad} and, \
        for a reliable window of a grid of at most max_clusters points, one record {type \
        cluster, k, count, di, dq (the offset of the cluster centre from its point of the \
        fitted grid), spread (its RMS distance from the centre)} per point; k is m i_q + i_i of \
        the axis levels of a square grid, 0 for -1 and 1 for +1 of bpsk, the point exp(j (pi / \
        8 + k pi / 4)) of 8psk. Lanes: every lane has its own gain and figures; a lane is \
        active when its M2 is at most min_lane_db below that of the strongest lane; per group \
        of group_lanes consecutive lanes (0: all) a record {type group, group, first, lanes, \
        active, mer_db, evm_pct, phase_noise_deg, reliable, bad} that pools the active lanes \
        (sum |h|^2 D over sum E), and with lane_records one record {type lane, lane, mer_db, \
        level_dbfs, drift_deg, phase_noise_deg, reliable, bad} per active lane. Every record \
        has the index of the first symbol (step) of its window. A window (lane) with a NaN or \
        infinite symbol has null figures and keeps its gain; a figure is null where it is not \
        valid (D and E above 0; phase_noise_deg also reliable and a window of at least 256; di, \
        dq a count of at least 1, spread 2). dB to one decimal, evm_pct and degrees to two, di, \
        dq and spread {:.4e}. Storage: 320 bytes for the partial sums and 28 bytes per point of a grid of at most 64 points for the cluster sums of a stream, 104 bytes per \
        lane on lanes.",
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
        description: "The constellation, cluster, group and lane records as JSON text packets.",
    }],
    params: &[
        ParamDesc {
            name: "constellation",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: CONSTELLATION_OPTIONS,
                default: 1,
            },
            typical: "qpsk; the grid of the modulation",
            mutability: Mutability::Build,
            description: "The grid of the decisions: bpsk, qpsk, 8psk, qam16, qam64, qam256 or \
                qam1024, the points of symbol_map.",
        },
        ParamDesc {
            name: "window",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: CONSTELLATION_STATS_MIN_WINDOW as i64,
                max: CONSTELLATION_STATS_MAX_WINDOW as i64,
                default: Some(1024),
            },
            typical: "1024; 4096 for the phase noise",
            mutability: Mutability::Build,
            description: "Symbols (stream) or steps (lanes) per record, 64 to 2^20.",
        },
        ParamDesc {
            name: "blind_phase",
            unit: Unit::None,
            kind: ParamKind::Bool { default: false },
            typical: "true behind fft without equalisation, false behind a carrier loop",
            mutability: Mutability::Build,
            description: "Take the phase of the gain from the p-th power of the symbols when \
                the decisions are not reliable, instead of 0.",
        },
        ParamDesc {
            name: "max_clusters",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 0,
                max: CONSTELLATION_STATS_MAX_CLUSTERS as i64,
                default: Some(16),
            },
            typical: "16",
            mutability: Mutability::Runtime,
            description: "Stream only: cluster records for a grid of at most this many points, \
                0 to 64; 0 none.",
        },
        ParamDesc {
            name: "group_lanes",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 0,
                max: CONSTELLATION_STATS_MAX_LANES as i64,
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

/// Configuration of [`ConstellationStatsBlock`] and [`ConstellationStatsLanesBlock`].
///
/// ```
/// use sdrk_blocks::{ConstellationStatsConfig, SymbolMapConstellation};
/// let cfg = ConstellationStatsConfig {
///     constellation: SymbolMapConstellation::Qam16,
///     ..ConstellationStatsConfig::default()
/// };
/// assert!(cfg.validate().is_ok());
/// assert!(ConstellationStatsConfig { window: 63, ..cfg }.validate().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstellationStatsConfig {
    /// The grid of the decisions (default `qpsk`).
    pub constellation: SymbolMapConstellation,
    /// `W`, symbols (stream) or steps (lanes) per record, 64 to 2^20.
    pub window: usize,
    /// The phase of the gain from the `p`-th power when the decisions are not reliable.
    pub blind_phase: bool,
    /// Stream only: cluster records for a grid of at most this many points (0 to 64, runtime).
    pub max_clusters: usize,
    /// Lanes only: lanes per group (0 to 65536; 0 all).
    pub group_lanes: usize,
    /// Lanes only: a record per active lane.
    pub lane_records: bool,
    /// Lanes only: the activity threshold below the strongest lane in dB (0 to 60, runtime).
    pub min_lane_db: f64,
}

impl Default for ConstellationStatsConfig {
    fn default() -> Self {
        Self {
            constellation: SymbolMapConstellation::Qpsk,
            window: 1024,
            blind_phase: false,
            max_clusters: 16,
            group_lanes: 0,
            lane_records: false,
            min_lane_db: 20.0,
        }
    }
}

impl ConstellationStatsConfig {
    /// Checks the configuration.
    ///
    /// # Errors
    /// `OutOfRange` for a parameter outside its range.
    pub fn validate(&self) -> Result<()> {
        check_count(
            "window",
            self.window,
            CONSTELLATION_STATS_MIN_WINDOW,
            CONSTELLATION_STATS_MAX_WINDOW,
        )?;
        check_count(
            "max_clusters",
            self.max_clusters,
            0,
            CONSTELLATION_STATS_MAX_CLUSTERS,
        )?;
        check_count(
            "group_lanes",
            self.group_lanes,
            0,
            CONSTELLATION_STATS_MAX_LANES,
        )?;
        check_f64("min_lane_db", self.min_lane_db, 0.0, 60.0)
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
            "constellation" => {
                self.constellation = SymbolMapConstellation::from_index(value.as_choice()?);
            }
            "window" => self.window = value.as_usize()?,
            "blind_phase" => self.blind_phase = value.as_bool()?,
            "max_clusters" => self.max_clusters = value.as_usize()?,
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
            "constellation" => Ok(ParamValue::Choice(self.constellation.index())),
            "window" => Ok(int(self.window)),
            "blind_phase" => Ok(ParamValue::Bool(self.blind_phase)),
            "max_clusters" => Ok(int(self.max_clusters)),
            "group_lanes" => Ok(int(self.group_lanes)),
            "lane_records" => Ok(ParamValue::Bool(self.lane_records)),
            "min_lane_db" => Ok(ParamValue::F64(self.min_lane_db)),
            _ => unknown(),
        }
    }
}

// ------------------------------------------------------------------ the grids

/// The decision of one grid, in the units of its sums: the unit grid for the PSK, the integer
/// grid of odd levels for the square QAM (the input times `sqrt(E)`).
trait Decide: Copy {
    /// The symmetry order `p`.
    const P: u32;
    /// The decision `d` and the error `e = z - d` of `z`.
    fn decide(self, z: C32) -> (C32, C32);
    /// `Re(e d*)^2 / |d|^2` from `c = Re(e d*)` and `dd = |d|^2`.
    fn radial(self, c: f32, dd: f32) -> f32;
    /// The index of the point of a decision as an `f32` (an integer below 64 for the grids with
    /// cluster sums), by selects and exact arithmetic, so that it vectorises.
    fn index(self, d: C32) -> f32;
    /// The index of the point of a decision: the integer of [`Decide::index`] from the low
    /// mantissa bits of `index + 2^23`, without a conversion.
    #[inline]
    fn point(self, d: C32) -> usize {
        (self.index(d) + INDEX_ROUND).to_bits() as usize & INDEX_MASK
    }
}

/// `2^23`: an integer `k` below `2^23` is the low mantissa bits of `k + 2^23`.
const INDEX_ROUND: f32 = 8_388_608.0;
const INDEX_MASK: usize = 0x007F_FFFF;

/// `z^2` in `f32`.
#[inline]
fn sq(z: C32) -> C32 {
    let t = z.re * z.im;
    C32::new(z.re * z.re - z.im * z.im, t + t)
}

/// `x^p` for the symmetry order `p` of a grid (2, 4 or 8).
#[inline]
fn power_p<G: Decide>(x: C32) -> C32 {
    match G::P {
        2 => sq(x),
        8 => sq(sq(sq(x))),
        _ => sq(sq(x)),
    }
}

/// `±1` on the real axis.
#[derive(Debug, Clone, Copy)]
struct Bpsk;

impl Decide for Bpsk {
    const P: u32 = 2;
    #[inline]
    fn decide(self, z: C32) -> (C32, C32) {
        let d = if z.re < 0.0 { -1.0 } else { 1.0 };
        (C32::new(d, 0.0), C32::new(z.re - d, z.im))
    }
    #[inline]
    fn radial(self, c: f32, _dd: f32) -> f32 {
        c * c
    }
    #[inline]
    fn index(self, d: C32) -> f32 {
        if d.re >= 0.0 { 1.0 } else { 0.0 }
    }
}

/// The points `exp(j (pi / 8 + k pi / 4))`.
#[derive(Debug, Clone, Copy)]
struct Psk8;

impl Decide for Psk8 {
    const P: u32 = 8;
    /// The octant of `z` from the signs of its parts and of `|Re z| - |Im z|`.
    #[inline]
    fn decide(self, z: C32) -> (C32, C32) {
        let big = z.re.abs() > z.im.abs();
        let (a, b) = if big { (C8, S8) } else { (S8, C8) };
        let d = C32::new(
            if z.re < 0.0 { -a } else { a },
            if z.im < 0.0 { -b } else { b },
        );
        (d, C32::new(z.re - d.re, z.im - d.im))
    }
    #[inline]
    fn radial(self, c: f32, _dd: f32) -> f32 {
        c * c
    }
    /// Counter-clockwise from the octant above the positive real axis: in the upper half
    /// 0, 1 (right) and 3, 2 (left), in the lower half 4, 5 (left) and 7, 6 (right), the first
    /// of each pair where `|Re| > |Im|`.
    #[inline]
    fn index(self, d: C32) -> f32 {
        let big = d.re.abs() > d.im.abs();
        let right = d.re >= 0.0;
        let upper = d.im >= 0.0;
        let (near, far) = if big { (0.0, 3.0) } else { (1.0, 2.0) };
        let half = if right { near } else { far };
        if upper {
            half
        } else {
            // 0 -> 7, 1 -> 6, 2 -> 5, 3 -> 4
            7.0 - half
        }
    }
}

/// A square QAM of `m` levels per axis on the integer grid, decided per axis by
/// [`decide_axis`].
#[derive(Debug, Clone, Copy)]
struct Square {
    m: f32,
    half: f32,
    top: f32,
}

impl Decide for Square {
    const P: u32 = 4;
    #[inline]
    fn decide(self, z: C32) -> (C32, C32) {
        let (dr, er) = decide_axis(z.re, 0.5, self.half, self.top);
        let (di, ei) = decide_axis(z.im, 0.5, self.half, self.top);
        (C32::new(dr, di), C32::new(er, ei))
    }
    #[inline]
    fn radial(self, c: f32, dd: f32) -> f32 {
        c * c / dd
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "levels 0 .. m - 1 of at most 32"
    )]
    /// `m q + i` of the levels `i = (d_re + top) / 2` and `q = (d_im + top) / 2`, exact.
    #[inline]
    #[allow(
        clippy::manual_midpoint,
        reason = "small integers, exact in f32; the f64 form of midpoint would not vectorise"
    )]
    fn index(self, d: C32) -> f32 {
        let i = (d.re + self.top) * 0.5;
        let q = (d.im + self.top) * 0.5;
        self.m * q + i
    }
}

/// The grid of a constellation and its constants, computed in `f64` at construction.
#[derive(Debug, Clone, Copy)]
struct Grid {
    kind: GridKind,
    /// The points.
    points: usize,
    /// The symmetry order `p`, `Ep = mean d^p` and the kurtosis `ka = mean |d|^4`.
    p: u32,
    ep: (f64, f64),
    ka: f64,
    /// The reliable level `T` in dB.
    t_db: f64,
    /// The factor from the unit grid to the units of the sums (`sqrt(E)` of a square QAM, 1).
    scale: f64,
}

#[derive(Debug, Clone, Copy)]
enum GridKind {
    Bpsk,
    Psk8,
    Square(Square),
}

/// `(a + jb)^p` in `f64` by `log2 p` squarings.
fn pow_f64(mut z: (f64, f64), p: u32) -> (f64, f64) {
    let mut k = p;
    while k > 1 {
        z = (z.0 * z.0 - z.1 * z.1, 2.0 * z.0 * z.1);
        k /= 2;
    }
    z
}

impl Grid {
    fn of(c: SymbolMapConstellation) -> Grid {
        // The reliable level and the bits per axis of a square QAM (0 the PSK).
        let (t_db, bits) = match c {
            SymbolMapConstellation::Bpsk => (8.0, 0),
            SymbolMapConstellation::Psk8 => (16.0, 0),
            SymbolMapConstellation::Qpsk => (11.0, 1),
            SymbolMapConstellation::Qam16 => (18.0, 2),
            SymbolMapConstellation::Qam64 => (24.0, 3),
            SymbolMapConstellation::Qam256 => (30.0, 4),
            _ => (36.0, 5),
        };
        let psk8 = matches!(c, SymbolMapConstellation::Psk8);
        let p = match (psk8, bits) {
            (true, _) => 8,
            (false, 0) => 2,
            _ => 4,
        };
        // The constants over the points in f64, unit mean power.
        let mut sum_p = (0.0f64, 0.0f64);
        let mut sum4 = 0.0f64;
        let mut count = 0usize;
        let mut add = |z: (f64, f64)| {
            let q = pow_f64(z, p);
            sum_p.0 += q.0;
            sum_p.1 += q.1;
            let r = z.0 * z.0 + z.1 * z.1;
            sum4 += r * r;
            count += 1;
        };
        let (kind, scale) = if psk8 {
            for k in 0..8 {
                let a = core::f64::consts::PI * (0.125 + 0.25 * f64::from(k));
                add((libm::cos(a), libm::sin(a)));
            }
            (GridKind::Psk8, 1.0)
        } else if bits == 0 {
            add((-1.0, 0.0));
            add((1.0, 0.0));
            (GridKind::Bpsk, 1.0)
        } else {
            let m = 1u32 << bits;
            let top = f64::from(m - 1);
            let s = libm::sqrt(2.0 * f64::from(m * m - 1) / 3.0);
            for q in 0..m {
                for i in 0..m {
                    add((
                        (2.0 * f64::from(i) - top) / s,
                        (2.0 * f64::from(q) - top) / s,
                    ));
                }
            }
            #[allow(clippy::cast_precision_loss, reason = "at most 32 levels")]
            let mf = m as f32;
            let square = Square {
                m: mf,
                half: 0.5 * mf,
                top: mf - 1.0,
            };
            (GridKind::Square(square), s)
        };
        let n = count as f64;
        Grid {
            kind,
            points: count,
            p,
            ep: (sum_p.0 / n, sum_p.1 / n),
            ka: sum4 / n,
            t_db,
            scale,
        }
    }

    /// Whether the grid has cluster sums.
    fn clustered(&self) -> bool {
        self.points <= CONSTELLATION_STATS_MAX_CLUSTERS
    }

    /// The factor of the decisions of the window from its gain: `scale / gamma`, in `f32`; NaN
    /// without a gain (so that the decisions of a window without one give no figures).
    fn u_of(&self, gamma: (f64, f64)) -> C32 {
        let g2 = gamma.0 * gamma.0 + gamma.1 * gamma.1;
        if !(g2 > 0.0 && g2.is_finite()) {
            return C32::new(f32::NAN, f32::NAN);
        }
        let k = self.scale / g2;
        C32::new((gamma.0 * k) as f32, (-gamma.1 * k) as f32)
    }
}

// ------------------------------------------------------------------ the sums

/// The sums of a window (of one lane on lanes), `f64`, in the units of the grid: `D`, `C`,
/// `E0`, `R0`, `sum |x|^2`, `sum |x|^4`, `Q` and the bad symbols.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Sums {
    d: f64,
    cr: f64,
    ci: f64,
    e0: f64,
    r0: f64,
    m2: f64,
    m4: f64,
    qr: f64,
    qi: f64,
    bad: f64,
}

/// The per-symbol terms of the sums.
#[derive(Debug, Clone, Copy)]
struct Terms {
    d: f32,
    cr: f32,
    ci: f32,
    e0: f32,
    r0: f32,
    m2: f32,
    m4: f32,
    qr: f32,
    qi: f32,
    bad: f32,
}

/// The terms of symbol `x` decided at `u` (`z = x u`); `Q` only with `BLIND`.
#[inline]
fn terms<G: Decide, const BLIND: bool>(x: C32, u: C32, g: G) -> Terms {
    let z = C32::new(x.re * u.re - x.im * u.im, x.re * u.im + x.im * u.re);
    let (d, e) = g.decide(z);
    let dd = d.re * d.re + d.im * d.im;
    let cr = e.re * d.re + e.im * d.im;
    let ci = e.im * d.re - e.re * d.im;
    let p = x.re * x.re + x.im * x.im;
    let q = if BLIND {
        power_p::<G>(x)
    } else {
        C32::new(0.0, 0.0)
    };
    Terms {
        d: dd,
        cr,
        ci,
        e0: e.re * e.re + e.im * e.im,
        r0: g.radial(cr, dd),
        m2: p,
        m4: p * p,
        qr: q.re,
        qi: q.im,
        // `p` is a sum of squares: finite exactly when below infinity (NaN compares false).
        bad: if p < f32::INFINITY { 0.0 } else { 1.0 },
    }
}

/// The partial sums of the current group of [`FOLD`] symbols of a stream, one per lane.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct SymLanes {
    d: [f32; LANES],
    cr: [f32; LANES],
    ci: [f32; LANES],
    e0: [f32; LANES],
    r0: [f32; LANES],
    m2: [f32; LANES],
    m4: [f32; LANES],
    qr: [f32; LANES],
    qi: [f32; LANES],
    bad: [f32; LANES],
}

impl SymLanes {
    #[inline]
    #[allow(clippy::indexing_slicing, reason = "j & 7 is below 8")]
    fn add(&mut self, j: usize, t: &Terms) {
        let j = j & (LANES - 1);
        self.d[j] += t.d;
        self.cr[j] += t.cr;
        self.ci[j] += t.ci;
        self.e0[j] += t.e0;
        self.r0[j] += t.r0;
        self.m2[j] += t.m2;
        self.m4[j] += t.m4;
        self.qr[j] += t.qr;
        self.qi[j] += t.qi;
        self.bad[j] += t.bad;
    }

    /// The values of the lanes in the storage: the ten sums of eight lanes each.
    const VALUES: usize = 10 * LANES;

    /// The lanes from the storage (zero where it is short).
    fn load(v: &[f32]) -> SymLanes {
        // One copy of eight values per sum.
        let at = |k: usize| -> [f32; LANES] {
            v.get(k * LANES..(k + 1) * LANES)
                .and_then(|s| <[f32; LANES]>::try_from(s).ok())
                .unwrap_or([0.0; LANES])
        };
        SymLanes {
            d: at(0),
            cr: at(1),
            ci: at(2),
            e0: at(3),
            r0: at(4),
            m2: at(5),
            m4: at(6),
            qr: at(7),
            qi: at(8),
            bad: at(9),
        }
    }

    /// The lanes into the storage.
    fn store(&self, v: &mut [f32]) {
        let all = [
            &self.d, &self.cr, &self.ci, &self.e0, &self.r0, &self.m2, &self.m4, &self.qr,
            &self.qi, &self.bad,
        ];
        for (dst, src) in v.chunks_exact_mut(LANES).zip(all) {
            dst.copy_from_slice(src);
        }
    }

    /// Adds the lanes to `s` in lane order and clears them.
    fn fold_into(&mut self, s: &mut Sums) {
        let total = |v: &[f32; LANES]| v.iter().fold(0.0f64, |a, &x| a + f64::from(x));
        s.d += total(&self.d);
        s.cr += total(&self.cr);
        s.ci += total(&self.ci);
        s.e0 += total(&self.e0);
        s.r0 += total(&self.r0);
        s.m2 += total(&self.m2);
        s.m4 += total(&self.m4);
        s.qr += total(&self.qr);
        s.qi += total(&self.qi);
        s.bad += total(&self.bad);
        *self = SymLanes::default();
    }
}

/// Whole groups of [`LANES`] symbols into the lanes, held in local arrays over all groups.
#[inline]
fn groups<G: Decide, const BLIND: bool>(l: &mut SymLanes, x: &[C32], u: C32, g: G) {
    let mut lanes = *l;
    for grp in x.chunks_exact(LANES) {
        for (j, &v) in grp.iter().enumerate().take(LANES) {
            lanes.add(j, &terms::<G, BLIND>(v, u, g));
        }
    }
    *l = lanes;
}

/// Symbols of a piece of [`scatter`].
const SCATTER_PIECE: usize = 128;

/// The cluster sums of the symbols `x` decided at `u`: per point its count and `sum e`,
/// `sum |e|^2` (three `f64` per point), a scatter by the index of the point. Per piece the
/// decisions, their points and errors in a loop that vectorises, then the scatter, the index
/// clamped to the last point so that the stores need no branch.
#[inline(never)]
#[allow(
    clippy::indexing_slicing,
    reason = "points is the length of both, and every index is clamped to the last"
)]
fn scatter<G: Decide>(counts: &mut [u32], sums: &mut [f64], x: &[C32], u: C32, g: G) {
    let (clusters, _) = sums.as_chunks_mut::<3>();
    let points = clusters.len().min(counts.len());
    let Some(last) = points.checked_sub(1) else {
        return;
    };
    let (counts, clusters) = (&mut counts[..points], &mut clusters[..points]);
    let mut ks = [0usize; SCATTER_PIECE];
    let mut es = [C32::new(0.0, 0.0); SCATTER_PIECE];
    for piece in x.chunks(SCATTER_PIECE) {
        for ((&v, k), e) in piece.iter().zip(&mut ks).zip(&mut es) {
            let z = C32::new(v.re * u.re - v.im * u.im, v.re * u.im + v.im * u.re);
            let (d, err) = g.decide(z);
            *k = g.point(d);
            *e = err;
        }
        for (&k, e) in ks.iter().zip(&es).take(piece.len()) {
            let k = k.min(last);
            counts[k] += 1;
            let [a, b, q] = &mut clusters[k];
            *a += f64::from(e.re);
            *b += f64::from(e.im);
            *q += f64::from(e.re * e.re + e.im * e.im);
        }
    }
}

// ------------------------------------------------------------------ the figures

/// The fit of a window against the gain it was decided at.
#[derive(Debug, Clone, Copy)]
struct Fit {
    /// `h = 1 + C / D`.
    h: (f64, f64),
    h2: f64,
    /// `D`, `E`, `Er`, `Et` in the unit grid.
    d: f64,
    e: f64,
    er: f64,
    et: f64,
    mer_db: Option<f64>,
    reliable: bool,
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

impl Fit {
    /// The fit of the sums `s` of a window of the grid `g`; `None` with a bad symbol.
    fn of(s: &Sums, g: &Grid) -> Option<Fit> {
        if s.bad > 0.0 {
            return None;
        }
        let k = 1.0 / (g.scale * g.scale);
        let (d, cr, ci, e0, r0) = (s.d * k, s.cr * k, s.ci * k, s.e0 * k, s.r0 * k);
        let h = (1.0 + cr / d, ci / d);
        let h2 = h.0 * h.0 + h.1 * h.1;
        let e = e0 - (cr * cr + ci * ci) / d;
        let er = r0 - cr * cr / d;
        let valid = d > 0.0 && e > 0.0;
        let mer_db = if valid {
            finite(10.0 * libm::log10(h2 * d / e))
        } else {
            None
        };
        Some(Fit {
            h,
            h2,
            d,
            e,
            er,
            et: e - er,
            mer_db,
            reliable: mer_db.is_some_and(|m| m >= g.t_db),
        })
    }

    fn valid(&self) -> bool {
        self.mer_db.is_some()
    }

    fn evm_pct(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        finite(100.0 * libm::sqrt(self.e / (self.h2 * self.d)))
    }

    fn level_dbfs(&self, gamma: (f64, f64)) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        let (a, b) = (
            gamma.0 * self.h.0 - gamma.1 * self.h.1,
            gamma.0 * self.h.1 + gamma.1 * self.h.0,
        );
        power_db(a * a + b * b)
    }

    fn drift_deg(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        finite(libm::atan2(self.h.1, self.h.0).to_degrees())
    }

    fn phase_noise_deg(&self, window: usize) -> Option<f64> {
        if !(self.reliable && window >= PHASE_NOISE_MIN_WINDOW) {
            return None;
        }
        phase_noise(self.et - self.er, self.h2 * self.d)
    }
}

/// `(180 / pi) sqrt(max(diff, 0) / norm)`.
fn phase_noise(diff: f64, norm: f64) -> Option<f64> {
    finite(libm::sqrt(diff.max(0.0) / norm).to_degrees())
}

/// The gain of the next window from the fit of the window (`None`: the first window or a bad
/// one), its moments and the gain it was decided at.
fn next_gain(
    fit: Option<&Fit>,
    s: &Sums,
    gamma: (f64, f64),
    g: &Grid,
    blind: bool,
    n: f64,
) -> (f64, f64) {
    if s.bad > 0.0 {
        return gamma;
    }
    if let Some(f) = fit
        && f.reliable
    {
        return (
            gamma.0 * f.h.0 - gamma.1 * f.h.1,
            gamma.0 * f.h.1 + gamma.1 * f.h.0,
        );
    }
    // The signal power of the moments as in `snr_estimate` (B-snr_estimate-2): M2M4 gives the
    // square of the power, `(2 M2^2 - M4) / (2 - ka)`, held between M2 / 11 and M2.
    let m2 = s.m2 / n;
    let m4 = s.m4 / n;
    let low = m2 * FLOOR_SIGNAL_SHARE;
    let s2 = (2.0 * m2 * m2 - m4) / (2.0 - g.ka);
    let power = if s2 > 0.0 {
        libm::sqrt(s2).max(low).min(m2)
    } else {
        low
    };
    let amp = libm::sqrt(power);
    let phase = if blind {
        (libm::atan2(s.qi, s.qr) - libm::atan2(g.ep.1, g.ep.0)) / f64::from(g.p)
    } else {
        0.0
    };
    if !(amp.is_finite() && phase.is_finite()) {
        return (0.0, 0.0);
    }
    (amp * libm::cos(phase), amp * libm::sin(phase))
}

/// The figures of a `constellation` record, unrounded; `None` for a figure that is not valid
/// or not finite (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstellationFigures {
    /// The first symbol of the window (the packet index).
    pub index: u64,
    /// The symbols of the window, `W`.
    pub n: u64,
    /// The MER against the fitted grid, in dB.
    pub mer_db: Option<f64>,
    /// The RMS error against the RMS of the fitted points, in percent.
    pub evm_pct: Option<f64>,
    /// The mean power of the fitted grid, in dBFS.
    pub level_dbfs: Option<f64>,
    /// The rotation of the window against the one before, in degrees.
    pub drift_deg: Option<f64>,
    /// The RMS phase noise without the additive noise, in degrees.
    pub phase_noise_deg: Option<f64>,
    /// Whether `mer_db` is at least the reliable level of the grid.
    pub reliable: bool,
    /// The `cluster` records that follow.
    pub clusters: u32,
    /// The symbols whose power is NaN or infinite.
    pub bad: u64,
}

/// The figures of a `cluster` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterFigures {
    /// The index of the point.
    pub k: u32,
    /// The symbols decided to it.
    pub count: u64,
    /// The offset of the cluster centre from its point of the fitted grid, in the unit grid.
    pub di: Option<f64>,
    /// The quadrature part of that offset.
    pub dq: Option<f64>,
    /// The RMS distance of the cluster from its centre, in the unit grid.
    pub spread: Option<f64>,
}

/// The figures of a `lane` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaneFigures {
    /// The lane.
    pub lane: u32,
    /// The MER of the lane, in dB.
    pub mer_db: Option<f64>,
    /// The mean power of its fitted grid, in dBFS.
    pub level_dbfs: Option<f64>,
    /// Its rotation against the window before, in degrees.
    pub drift_deg: Option<f64>,
    /// Its RMS phase noise, in degrees.
    pub phase_noise_deg: Option<f64>,
    /// Whether its `mer_db` is at least the reliable level of the grid.
    pub reliable: bool,
    /// Its symbols whose power is NaN or infinite.
    pub bad: u64,
}

/// The figures of a `group` record, unrounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupFigures {
    /// The group.
    pub group: u32,
    /// Its first lane.
    pub first: u32,
    /// Its lanes.
    pub lanes: u32,
    /// Its active lanes.
    pub active: u32,
    /// The MER pooled over the active lanes, in dB.
    pub mer_db: Option<f64>,
    /// The EVM pooled over the active lanes, in percent.
    pub evm_pct: Option<f64>,
    /// The phase noise pooled over the active lanes, in degrees.
    pub phase_noise_deg: Option<f64>,
    /// Whether `mer_db` is at least the reliable level of the grid.
    pub reliable: bool,
    /// The symbols of its lanes whose power is NaN or infinite.
    pub bad: u64,
}

fn nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

fn evm(j: &mut JsonBuf, v: Option<f64>) -> core::fmt::Result {
    num(j, "evm_pct", nan(v).clamp(0.0, 9999.99), 2)
}

fn drift(j: &mut JsonBuf, v: Option<f64>) -> core::fmt::Result {
    num(j, "drift_deg", nan(v).clamp(-180.0, 180.0), 2)
}

fn pn(j: &mut JsonBuf, v: Option<f64>) -> core::fmt::Result {
    num(j, "phase_noise_deg", nan(v).clamp(0.0, 999.99), 2)
}

impl ConstellationFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(j, "{{\"type\":\"constellation\",\"n\":{},", self.n)?;
        db(j, "mer_db", nan(self.mer_db))?;
        j.write_char(',')?;
        evm(j, self.evm_pct)?;
        j.write_char(',')?;
        db(j, "level_dbfs", nan(self.level_dbfs))?;
        j.write_char(',')?;
        drift(j, self.drift_deg)?;
        j.write_char(',')?;
        pn(j, self.phase_noise_deg)?;
        write!(
            j,
            ",\"reliable\":{},\"clusters\":{},\"bad\":{}}}",
            self.reliable, self.clusters, self.bad
        )
    }
}

impl ClusterFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(
            j,
            "{{\"type\":\"cluster\",\"k\":{},\"count\":{},",
            self.k, self.count
        )?;
        sci(j, "di", nan(self.di))?;
        j.write_char(',')?;
        sci(j, "dq", nan(self.dq))?;
        j.write_char(',')?;
        sci(j, "spread", nan(self.spread))?;
        j.write_char('}')
    }
}

impl LaneFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(j, "{{\"type\":\"lane\",\"lane\":{},", self.lane)?;
        db(j, "mer_db", nan(self.mer_db))?;
        j.write_char(',')?;
        db(j, "level_dbfs", nan(self.level_dbfs))?;
        j.write_char(',')?;
        drift(j, self.drift_deg)?;
        j.write_char(',')?;
        pn(j, self.phase_noise_deg)?;
        write!(j, ",\"reliable\":{},\"bad\":{}}}", self.reliable, self.bad)
    }
}

impl GroupFigures {
    fn write(&self, j: &mut JsonBuf) -> core::fmt::Result {
        write!(
            j,
            "{{\"type\":\"group\",\"group\":{},\"first\":{},\"lanes\":{},\"active\":{},",
            self.group, self.first, self.lanes, self.active
        )?;
        db(j, "mer_db", nan(self.mer_db))?;
        j.write_char(',')?;
        evm(j, self.evm_pct)?;
        j.write_char(',')?;
        pn(j, self.phase_noise_deg)?;
        write!(j, ",\"reliable\":{},\"bad\":{}}}", self.reliable, self.bad)
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("constellation_stats"))
}

fn packet(index: u64, j: &JsonBuf) -> Result<Packet> {
    Packet::new(index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a count of at most 2^36 symbols, exact in f64"
)]
fn count(v: f64) -> u64 {
    v as u64
}

// ------------------------------------------------------------------ the stream block

/// The kind `constellation_stats` on a `C32` stream of symbols: the constellation and cluster
/// records of `docs/blocks/constellation_stats.md`.
///
/// ```
/// use sdrk_blocks::{
///     ArenaStorage, Block, ConstellationStatsBlock, ConstellationStatsConfig,
/// };
/// use sdrk_kernels::{C32, Rate};
/// use sdrk_proto::Packet;
/// let cfg = ConstellationStatsConfig { window: 256, ..Default::default() };
/// let rate = Rate::hz(10_000)?;
/// let bytes = ConstellationStatsBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut cs = ConstellationStatsBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // QPSK at half amplitude with a small deterministic error.
/// let h = 0.5 * core::f32::consts::FRAC_1_SQRT_2;
/// let x: Vec<C32> = (0..768u32)
///     .map(|n| {
///         let e = 0.01 * ((n * 7919 % 101) as f32 / 50.0 - 1.0);
///         let (a, b) = (if n & 1 == 0 { h } else { -h }, if n & 2 == 0 { h } else { -h });
///         C32::new(a + e, b - e)
///     })
///     .collect();
/// let mut out = vec![Packet::default(); 16];
/// let p = cs.process(&x, &mut out)?;
/// // The first window measures the gain; two records with four clusters each.
/// assert_eq!((p.consumed, p.produced), (768, 10));
/// let f = cs.last_figures().unwrap();
/// assert!(f.reliable && f.mer_db.unwrap() > 30.0);
/// assert!((f.level_dbfs.unwrap() + 6.02).abs() < 0.05);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ConstellationStatsBlock<S: Storage> {
    config: ConstellationStatsConfig,
    grid: Grid,
    /// The gain of the current window (`(0, 0)` while the first window measures it) and its
    /// factor of the decisions.
    gamma: (f64, f64),
    u: C32,
    /// Whether the current window is the first after construction or `reset`.
    first: bool,
    seen: usize,
    start: u64,
    sums: Sums,
    /// The partial sums of the current group of [`FOLD`] symbols (a [`SymLanes`] in the
    /// storage, which keeps the block small; a local copy during a call).
    lanes: S::Buf<f32>,
    /// The cluster sums per point, its count and (`sum e`, `sum |e|^2`) in three `f64`, kept
    /// until the next window takes its first symbol.
    counts: S::Buf<u32>,
    clusters: S::Buf<f64>,
    /// Whether the sums belong to the last window, which ended (cleared when the next one
    /// starts).
    ended: bool,
    /// The fit of the last window with a record (for its clusters).
    fit: Option<Fit>,
    last: Option<ConstellationFigures>,
    /// The next packet of the last window to write (0 its summary); `None` when it is done.
    next: Option<usize>,
}

impl<S: Storage> core::fmt::Debug for ConstellationStatsBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ConstellationStatsBlock")
            .field("config", &self.config)
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> ConstellationStatsBlock<S> {
    /// Creates the block.
    ///
    /// # Errors
    /// See [`ConstellationStatsConfig::validate`]; `InvalidParameter` for a rate above 2^32 Hz;
    /// `Storage` if the storage is too small.
    pub fn new(config: &ConstellationStatsConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate()?;
        check_rate(rate_in)?;
        let grid = Grid::of(config.constellation);
        let points = if grid.clustered() { grid.points } else { 0 };
        Ok(Self {
            config: *config,
            grid,
            gamma: (0.0, 0.0),
            u: grid.u_of((0.0, 0.0)),
            first: true,
            seen: 0,
            start: 0,
            sums: Sums::default(),
            lanes: storage.alloc::<f32>(SymLanes::VALUES)?,
            counts: storage.alloc::<u32>(points)?,
            clusters: storage.alloc::<f64>(3 * points)?,
            ended: false,
            fit: None,
            last: None,
            next: None,
        })
    }

    /// Bytes of storage that [`ConstellationStatsBlock::new`] takes from an arena: 320 for the
    /// partial sums and the cluster sums of a grid of at most 64 points, 28 bytes per point.
    ///
    /// # Errors
    /// See [`ConstellationStatsConfig::validate`].
    pub fn storage_bytes(config: &ConstellationStatsConfig, rate_in: Rate) -> Result<usize> {
        config.validate()?;
        check_rate(rate_in)?;
        let grid = Grid::of(config.constellation);
        let mut plan = Plan::default();
        plan.add::<f32>(SymLanes::VALUES)?;
        let points = if grid.clustered() { grid.points } else { 0 };
        plan.add::<u32>(points)?;
        plan.add::<f64>(3 * points)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound `65 / W`.
    ///
    /// # Errors
    /// See [`ConstellationStatsConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &ConstellationStatsConfig, rate_in: Rate) -> Result<Rate> {
        config.validate()?;
        check_rate(rate_in)?;
        Ok(rate_in.scale(Self::bound(config)?)?)
    }

    fn bound(config: &ConstellationStatsConfig) -> Result<Ratio> {
        Ok(Ratio::new(
            1 + CONSTELLATION_STATS_MAX_CLUSTERS as u64,
            config.window as u64,
        )?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &ConstellationStatsConfig {
        &self.config
    }

    /// The figures of the last `constellation` record, unrounded.
    pub fn last_figures(&self) -> Option<&ConstellationFigures> {
        self.last.as_ref()
    }

    /// The figures of the cluster of point `k` of the last window, unrounded, until the next
    /// window takes its first symbol; `None` for a grid without cluster sums or after that.
    pub fn cluster_figures(&self, k: usize) -> Option<ClusterFigures> {
        if !self.ended {
            return None;
        }
        let fit = self.fit?;
        let n = f64::from(*self.counts.as_ref().get(k)?);
        let [er, ei, e2] = *self.clusters.as_ref().get(3 * k..3 * k + 3)? else {
            return None;
        };
        let s = self.grid.scale;
        let (mr, mi) = (er / (n * s), ei / (n * s));
        let d = self.point(k);
        // (mk - (h - 1) d) / h
        let (ar, ai) = (
            mr - ((fit.h.0 - 1.0) * d.0 - fit.h.1 * d.1),
            mi - ((fit.h.0 - 1.0) * d.1 + fit.h.1 * d.0),
        );
        let (hr, hi) = fit.h;
        let di = (ar * hr + ai * hi) / fit.h2;
        let dq = (ai * hr - ar * hi) / fit.h2;
        let var = e2 / (n * s * s) - (mr * mr + mi * mi);
        let spread = libm::sqrt(var.max(0.0)) / libm::sqrt(fit.h2);
        Some(ClusterFigures {
            k: u32::try_from(k).unwrap_or(0),
            count: count(n),
            di: finite(di).filter(|_| n >= 1.0),
            dq: finite(dq).filter(|_| n >= 1.0),
            spread: finite(spread).filter(|_| n >= 2.0),
        })
    }

    /// The point `k` of the unit grid.
    fn point(&self, k: usize) -> (f64, f64) {
        match self.grid.kind {
            GridKind::Bpsk => (if k == 0 { -1.0 } else { 1.0 }, 0.0),
            GridKind::Psk8 => {
                let a = core::f64::consts::PI * (0.125 + 0.25 * k as f64);
                (libm::cos(a), libm::sin(a))
            }
            GridKind::Square(q) => {
                let m = f64::from(q.m);
                let (i, qq) = ((k % q.m as usize) as f64, (k / q.m as usize) as f64);
                let s = self.grid.scale;
                ((2.0 * i - (m - 1.0)) / s, (2.0 * qq - (m - 1.0)) / s)
            }
        }
    }

    /// The sums of the symbols `x`, which lie in the current window from its symbol `seen` on.
    fn accumulate(&mut self, x: &[C32]) {
        if self.ended {
            self.counts.as_mut().fill(0);
            self.clusters.as_mut().fill(0.0);
            self.ended = false;
        }
        let blind = self.config.blind_phase;
        match (self.grid.kind, blind) {
            (GridKind::Bpsk, false) => self.run::<Bpsk, false>(x, Bpsk),
            (GridKind::Bpsk, true) => self.run::<Bpsk, true>(x, Bpsk),
            (GridKind::Psk8, false) => self.run::<Psk8, false>(x, Psk8),
            (GridKind::Psk8, true) => self.run::<Psk8, true>(x, Psk8),
            (GridKind::Square(q), false) => self.run::<Square, false>(x, q),
            (GridKind::Square(q), true) => self.run::<Square, true>(x, q),
        }
    }

    fn run<G: Decide, const BLIND: bool>(&mut self, x: &[C32], g: G) {
        let u = self.u;
        let mut lanes = SymLanes::load(self.lanes.as_ref());
        let mut pos = self.seen;
        let mut rest = x;
        while let Some((&v, tail)) = rest.split_first() {
            let lane = pos % LANES;
            let to_fold = FOLD - pos % FOLD;
            if lane == 0 && rest.len() >= LANES && to_fold >= LANES {
                let n = LANES * (rest.len() / LANES).min(to_fold / LANES);
                let (now, later) = rest.split_at(n);
                groups::<G, BLIND>(&mut lanes, now, u, g);
                pos += n;
                rest = later;
            } else {
                lanes.add(lane, &terms::<G, BLIND>(v, u, g));
                pos += 1;
                rest = tail;
            }
            if pos.is_multiple_of(FOLD) {
                lanes.fold_into(&mut self.sums);
            }
        }
        lanes.store(self.lanes.as_mut());
        if self.grid.clustered() {
            scatter(self.counts.as_mut(), self.clusters.as_mut(), x, u, g);
        }
    }

    /// Ends a window: its figures (after the first), the gain of the next window.
    #[cold]
    #[inline(never)]
    fn window_end(&mut self) {
        let mut lanes = SymLanes::load(self.lanes.as_ref());
        lanes.fold_into(&mut self.sums);
        lanes.store(self.lanes.as_mut());
        let s = core::mem::take(&mut self.sums);
        let w = self.config.window;
        let first = core::mem::replace(&mut self.first, false);
        let fit = if first { None } else { Fit::of(&s, &self.grid) };
        if !first {
            let reliable = fit.is_some_and(|f| f.reliable);
            let clusters = if reliable && self.grid.points <= self.config.max_clusters {
                u32::try_from(self.grid.points).unwrap_or(0)
            } else {
                0
            };
            let f = ConstellationFigures {
                index: self.start,
                n: w as u64,
                mer_db: fit.and_then(|f| f.mer_db),
                evm_pct: fit.and_then(|f| f.evm_pct()),
                level_dbfs: fit.and_then(|f| f.level_dbfs(self.gamma)),
                drift_deg: fit.and_then(|f| f.drift_deg()),
                phase_noise_deg: fit.and_then(|f| f.phase_noise_deg(w)),
                reliable,
                clusters,
                bad: count(s.bad),
            };
            self.last = Some(f);
            self.next = Some(0);
        }
        self.fit = fit;
        self.first = false;
        self.gamma = next_gain(
            fit.as_ref(),
            &s,
            self.gamma,
            &self.grid,
            self.config.blind_phase,
            w as f64,
        );
        self.u = self.grid.u_of(self.gamma);
        self.ended = true;
        self.seen = 0;
        self.start += w as u64;
    }

    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let (Some(f), Some(mut i)) = (self.last, self.next) else {
            return Ok(0);
        };
        let total = 1 + f.clusters as usize;
        let mut produced = 0;
        while i < total {
            let Some(slot) = out.get_mut(produced) else {
                break;
            };
            let mut j = JsonBuf::new();
            // Cannot fail: the longest records are 180 and 96 bytes (tested).
            let fits = if i == 0 {
                f.write(&mut j)
            } else {
                self.cluster_figures(i - 1)
                    .ok_or(core::fmt::Error)
                    .and_then(|c| c.write(&mut j))
            };
            fits.map_err(|_| internal())?;
            *slot = packet(f.index, &j)?;
            produced += 1;
            i += 1;
        }
        self.next = (i < total).then_some(i);
        Ok(produced)
    }
}

impl<S: Storage> Block for ConstellationStatsBlock<S> {
    type In = C32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: &mut [Packet]) -> Result<Progress> {
        let mut produced = self.flush(output)?;
        let mut consumed = 0usize;
        while self.next.is_none() && consumed < input.len() {
            let n = (input.len() - consumed).min(self.config.window - self.seen);
            let x = head(tail(input, consumed)?, n)?;
            self.accumulate(x);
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
        self.gamma = (0.0, 0.0);
        self.u = self.grid.u_of(self.gamma);
        self.first = true;
        self.seen = 0;
        self.start = 0;
        self.sums = Sums::default();
        self.lanes.as_mut().fill(0.0);
        self.counts.as_mut().fill(0);
        self.clusters.as_mut().fill(0.0);
        self.ended = false;
        self.fit = None;
        self.last = None;
        self.next = None;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        self.config.put(name, value)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}

// ------------------------------------------------------------------ the lanes block

/// The index of each sum in the storage of the lanes, `W_l` values each.
const SUMS: usize = 10;

/// The sums of one lane from the storage.
#[allow(
    clippy::indexing_slicing,
    reason = "the ten sums of a lane below SUMS * width"
)]
fn lane_sums(all: &[f64], w: usize, l: usize) -> Sums {
    let at = |k: usize| all.get(k * w + l).copied().unwrap_or(f64::NAN);
    Sums {
        d: at(0),
        cr: at(1),
        ci: at(2),
        e0: at(3),
        r0: at(4),
        m2: at(5),
        m4: at(6),
        qr: at(7),
        qi: at(8),
        bad: at(9),
    }
}

/// Lanes of a tile of [`lanes_steps`]: the ten sums of a tile stay in registers.
const TILE: usize = 4;

/// The terms of one symbol of a lane into its ten sums `acc` (`Q` only with `BLIND`).
#[inline]
fn add_terms<G: Decide, const BLIND: bool>(acc: &mut [f64; SUMS], x: C32, u: C32, g: G) {
    let t = terms::<G, BLIND>(x, u, g);
    let [d, cr, ci, e0, r0, m2, m4, qr, qi, bad] = acc;
    *d += f64::from(t.d);
    *cr += f64::from(t.cr);
    *ci += f64::from(t.ci);
    *e0 += f64::from(t.e0);
    *r0 += f64::from(t.r0);
    *m2 += f64::from(t.m2);
    *m4 += f64::from(t.m4);
    if BLIND {
        *qr += f64::from(t.qr);
        *qi += f64::from(t.qi);
    }
    *bad += f64::from(t.bad);
}

/// The steps `x` of `w` lanes each into the `f64` sums of the lanes. Per tile of [`TILE`]
/// lanes the sums are loaded, the steps added in order and the sums stored, so each sum of a
/// lane takes the symbols of the lane in step order as one step at a time would; the lanes
/// past the last whole tile one by one.
#[inline(never)]
#[allow(
    clippy::indexing_slicing,
    reason = "the lanes of a tile are below w, the steps below x.len() / w, the sums SUMS * w"
)]
fn lanes_steps<G: Decide, const BLIND: bool>(
    x: &[C32],
    w: usize,
    u: &[C32],
    sums: &mut [f64],
    g: G,
) {
    if w == 0 || u.len() < w || sums.len() < SUMS * w {
        return;
    }
    let steps = x.len() / w;
    let x = &x[..steps * w];
    let mut l0 = 0;
    while l0 + TILE <= w {
        let mut acc = [[0.0f64; SUMS]; TILE];
        for (j, a) in acc.iter_mut().enumerate() {
            for (s, v) in a.iter_mut().enumerate() {
                *v = sums[s * w + l0 + j];
            }
        }
        let uu: [C32; TILE] = core::array::from_fn(|j| u[l0 + j]);
        for row in x.chunks_exact(w) {
            let row = &row[l0..l0 + TILE];
            for j in 0..TILE {
                add_terms::<G, BLIND>(&mut acc[j], row[j], uu[j], g);
            }
        }
        for (j, a) in acc.iter().enumerate() {
            for (s, &v) in a.iter().enumerate() {
                sums[s * w + l0 + j] = v;
            }
        }
        l0 += TILE;
    }
    for l in l0..w {
        let mut acc: [f64; SUMS] = core::array::from_fn(|s| sums[s * w + l]);
        for row in x.chunks_exact(w) {
            add_terms::<G, BLIND>(&mut acc, row[l], u[l], g);
        }
        for (s, &v) in acc.iter().enumerate() {
            sums[s * w + l] = v;
        }
    }
}

/// The kind `constellation_stats` on a lane stream: per lane its own gain and figures, the
/// group and lane records of `docs/blocks/constellation_stats.md`.
///
/// ```
/// use sdrk_blocks::{
///     ArenaStorage, Block, ConstellationStatsConfig, ConstellationStatsLanesBlock, LanesRef,
/// };
/// use sdrk_kernels::C32;
/// use sdrk_proto::Packet;
/// let cfg = ConstellationStatsConfig { window: 64, lane_records: true, ..Default::default() };
/// let bytes = ConstellationStatsLanesBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, 2)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut cs = ConstellationStatsLanesBlock::new(&cfg, 2, &mut ArenaStorage::new(&mut mem))?;
/// // Two lanes of QPSK at different levels with a small error.
/// let h = core::f32::consts::FRAC_1_SQRT_2;
/// let mut data = Vec::new();
/// for n in 0..192u32 {
///     let e = 0.01 * ((n * 7919 % 101) as f32 / 50.0 - 1.0);
///     let (a, b) = (if n & 1 == 0 { h } else { -h }, if n & 2 == 0 { h } else { -h });
///     data.push(C32::new(a + e, b));
///     data.push(C32::new(0.5 * b, 0.5 * a - e));
/// }
/// let tags = vec![0u32; 192];
/// let mut out = vec![Packet::default(); 8];
/// let p = cs.process(LanesRef::new(&data, &tags, 2)?, &mut out)?;
/// // After the first window: per window one group and two lane records.
/// assert_eq!((p.consumed, p.produced), (192, 6));
/// assert!(cs.group_figures(0).unwrap().mer_db.unwrap() > 30.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ConstellationStatsLanesBlock<S: Storage> {
    config: ConstellationStatsConfig,
    grid: Grid,
    width: usize,
    /// Lanes per group and the groups.
    per_group: usize,
    groups: usize,
    /// The ten sums per lane (`D`, `C`, `E0`, `R0`, `M2`, `M4`, `Q`, the bad symbols), `width`
    /// values each.
    sums: S::Buf<f64>,
    /// The gain per lane (`2 width` values) and the factor of its decisions.
    gamma: S::Buf<f64>,
    u: S::Buf<C32>,
    first: bool,
    seen: usize,
    start: u64,
    /// The window whose records are written and whose gains are updated before the next step.
    done: bool,
    /// The activity level of the last window, `max M2 10^(-min_lane_db / 10)`.
    level: f64,
    /// The next record of the last window: its group and the next lane of it (`None` before the
    /// group record).
    cursor: Option<(usize, Option<usize>)>,
    last: Option<GroupFigures>,
}

impl<S: Storage> core::fmt::Debug for ConstellationStatsLanesBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ConstellationStatsLanesBlock")
            .field("config", &self.config)
            .field("width", &self.width)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> ConstellationStatsLanesBlock<S> {
    /// Creates the block for an input of `width` lanes.
    ///
    /// # Errors
    /// See [`ConstellationStatsConfig::validate`]; `InvalidParameter` (`width`) for 0 or more
    /// than 65 536 lanes; `Storage` if the storage is too small.
    pub fn new(config: &ConstellationStatsConfig, width: usize, storage: &mut S) -> Result<Self> {
        let (per_group, groups) = Self::shape(config, width)?;
        let grid = Grid::of(config.constellation);
        let sums = storage.alloc::<f64>(SUMS * width)?;
        let gamma = storage.alloc::<f64>(2 * width)?;
        let mut u = storage.alloc::<C32>(width)?;
        u.as_mut().fill(grid.u_of((0.0, 0.0)));
        Ok(Self {
            config: *config,
            grid,
            width,
            per_group,
            groups,
            sums,
            gamma,
            u,
            first: true,
            seen: 0,
            start: 0,
            done: false,
            level: 0.0,
            cursor: None,
            last: None,
        })
    }

    fn shape(config: &ConstellationStatsConfig, width: usize) -> Result<(usize, usize)> {
        config.validate()?;
        if !(1..=CONSTELLATION_STATS_MAX_LANES).contains(&width) {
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

    /// Bytes of storage that [`ConstellationStatsLanesBlock::new`] takes from an arena: 104
    /// bytes per lane.
    ///
    /// # Errors
    /// As [`ConstellationStatsLanesBlock::new`].
    pub fn storage_bytes(config: &ConstellationStatsConfig, width: usize) -> Result<usize> {
        Self::shape(config, width)?;
        let mut plan = Plan::default();
        plan.add::<f64>(SUMS * width)?;
        plan.add::<f64>(2 * width)?;
        plan.add::<C32>(width)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the step rate times the bound `(G + W_l) / W` with
    /// `lane_records`, `G / W` without.
    ///
    /// # Errors
    /// As [`ConstellationStatsLanesBlock::new`]; `Core` if the rate does not fit.
    pub fn rate_out(
        config: &ConstellationStatsConfig,
        width: usize,
        rate_in: Rate,
    ) -> Result<Rate> {
        let (_, groups) = Self::shape(config, width)?;
        check_rate(rate_in)?;
        Ok(rate_in.scale(Self::bound(config, groups, width)?)?)
    }

    fn bound(config: &ConstellationStatsConfig, groups: usize, width: usize) -> Result<Ratio> {
        let per = groups + if config.lane_records { width } else { 0 };
        Ok(Ratio::new(per as u64, config.window as u64)?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &ConstellationStatsConfig {
        &self.config
    }

    /// The width of the input.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The figures of the last `group` record, unrounded.
    pub fn last_figures(&self) -> Option<&GroupFigures> {
        self.last.as_ref()
    }

    fn gamma_of(&self, l: usize) -> (f64, f64) {
        let g = self.gamma.as_ref();
        (
            g.get(2 * l).copied().unwrap_or(0.0),
            g.get(2 * l + 1).copied().unwrap_or(0.0),
        )
    }

    /// The sums, the fit and whether lane `l` of the last window is active.
    fn lane(&self, l: usize) -> (Sums, Option<Fit>, bool) {
        let s = lane_sums(self.sums.as_ref(), self.width, l);
        let fit = Fit::of(&s, &self.grid);
        let m2 = s.m2 / self.config.window as f64;
        let active = fit.is_some() && m2 >= self.level;
        (s, fit, active)
    }

    /// The figures of lane `l` of the last window, unrounded, until the next window takes its
    /// first step.
    pub fn lane_figures(&self, l: usize) -> Option<LaneFigures> {
        if !self.done || l >= self.width {
            return None;
        }
        let (s, fit, _) = self.lane(l);
        let w = self.config.window;
        Some(LaneFigures {
            lane: u32::try_from(l).unwrap_or(0),
            mer_db: fit.and_then(|f| f.mer_db),
            level_dbfs: fit.and_then(|f| f.level_dbfs(self.gamma_of(l))),
            drift_deg: fit.and_then(|f| f.drift_deg()),
            phase_noise_deg: fit.and_then(|f| f.phase_noise_deg(w)),
            reliable: fit.is_some_and(|f| f.reliable),
            bad: count(s.bad),
        })
    }

    /// Whether lane `l` of the last window is active, until the next window takes its first
    /// step.
    pub fn lane_active(&self, l: usize) -> bool {
        self.done && l < self.width && self.lane(l).2
    }

    /// The figures of group `g` of the last window, unrounded, until the next window takes its
    /// first step.
    pub fn group_figures(&self, g: usize) -> Option<GroupFigures> {
        if !self.done || g >= self.groups {
            return None;
        }
        let first = g * self.per_group;
        let end = (first + self.per_group).min(self.width);
        let (mut dg, mut eg, mut diff, mut active, mut bad) = (0.0, 0.0, 0.0, 0u32, 0.0);
        for l in first..end {
            let (s, fit, is_active) = self.lane(l);
            bad += s.bad;
            if let (Some(f), true) = (fit, is_active) {
                dg += f.h2 * f.d;
                eg += f.e;
                diff += f.et - f.er;
                active += 1;
            }
        }
        let mer = if active > 0 && dg > 0.0 && eg > 0.0 {
            finite(10.0 * libm::log10(dg / eg))
        } else {
            None
        };
        let reliable = mer.is_some_and(|m| m >= self.grid.t_db);
        let evm = mer.and_then(|_| finite(100.0 * libm::sqrt(eg / dg)));
        let pn = if reliable && self.config.window >= PHASE_NOISE_MIN_WINDOW {
            phase_noise(diff, dg)
        } else {
            None
        };
        let u = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        Some(GroupFigures {
            group: u(g),
            first: u(first),
            lanes: u(end - first),
            active,
            mer_db: mer,
            evm_pct: evm,
            phase_noise_deg: pn,
            reliable,
            bad: count(bad),
        })
    }

    /// Ends a window: the activity level; the records follow, then [`Self::finish`].
    #[cold]
    #[inline(never)]
    fn window_end(&mut self) {
        let n = self.config.window as f64;
        let w = self.width;
        let mut max = f64::NEG_INFINITY;
        for l in 0..w {
            let s = lane_sums(self.sums.as_ref(), w, l);
            let m2 = s.m2 / n;
            if s.bad == 0.0 && m2 > max {
                max = m2;
            }
        }
        self.level = max * libm::pow(10.0, -self.config.min_lane_db / 10.0);
        self.done = true;
        self.cursor = (!self.first).then_some((0, None));
        self.seen = 0;
    }

    /// Updates the gain of every lane from its window and clears the sums for the next window.
    #[cold]
    #[inline(never)]
    fn finish(&mut self) {
        let n = self.config.window as f64;
        let first = self.first;
        for l in 0..self.width {
            let s = lane_sums(self.sums.as_ref(), self.width, l);
            let fit = if first { None } else { Fit::of(&s, &self.grid) };
            let g = next_gain(
                fit.as_ref(),
                &s,
                self.gamma_of(l),
                &self.grid,
                self.config.blind_phase,
                n,
            );
            let gm = self.gamma.as_mut();
            if let Some(slot) = gm.get_mut(2 * l..2 * l + 2) {
                slot.copy_from_slice(&[g.0, g.1]);
            }
            let u = self.grid.u_of(g);
            if let Some(slot) = self.u.as_mut().get_mut(l) {
                *slot = u;
            }
        }
        self.sums.as_mut().fill(0.0);
        self.first = false;
        self.done = false;
        self.start += self.config.window as u64;
    }

    /// The first active lane of `from .. end` of the last window.
    fn next_active(&self, from: usize, end: usize) -> Option<usize> {
        (from..end).find(|&l| self.lane(l).2)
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
            match lane {
                None => {
                    let f = self.group_figures(g).ok_or_else(internal)?;
                    // Cannot fail: the longest record is 167 bytes (tested).
                    f.write(&mut j).map_err(|_| internal())?;
                    self.last = Some(f);
                    let next = if self.config.lane_records {
                        self.next_active(first, end)
                    } else {
                        None
                    };
                    self.cursor = match next {
                        Some(l) => Some((g, Some(l))),
                        None => (g + 1 < self.groups).then_some((g + 1, None)),
                    };
                }
                Some(l) => {
                    let f = self.lane_figures(l).ok_or_else(internal)?;
                    // Cannot fail: the longest record is 140 bytes (tested).
                    f.write(&mut j).map_err(|_| internal())?;
                    self.cursor = match self.next_active(l + 1, end) {
                        Some(k) => Some((g, Some(k))),
                        None => (g + 1 < self.groups).then_some((g + 1, None)),
                    };
                }
            }
            *slot = packet(self.start, &j)?;
            produced += 1;
        }
        Ok(produced)
    }

    /// The steps `x` (whole steps of the width) into the sums of the lanes.
    fn steps(&mut self, x: &[C32]) {
        let blind = self.config.blind_phase;
        let w = self.width;
        let u = self.u.as_ref();
        let s = self.sums.as_mut();
        match (self.grid.kind, blind) {
            (GridKind::Bpsk, false) => lanes_steps::<Bpsk, false>(x, w, u, s, Bpsk),
            (GridKind::Bpsk, true) => lanes_steps::<Bpsk, true>(x, w, u, s, Bpsk),
            (GridKind::Psk8, false) => lanes_steps::<Psk8, false>(x, w, u, s, Psk8),
            (GridKind::Psk8, true) => lanes_steps::<Psk8, true>(x, w, u, s, Psk8),
            (GridKind::Square(q), false) => lanes_steps::<Square, false>(x, w, u, s, q),
            (GridKind::Square(q), true) => lanes_steps::<Square, true>(x, w, u, s, q),
        }
    }
}

impl<S: Storage> Block for ConstellationStatsLanesBlock<S> {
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
            // The steps up to the end of the window at once.
            let n = (input.steps() - consumed).min(self.config.window - self.seen);
            let w = self.width;
            let x = input
                .data()
                .get(consumed * w..(consumed + n) * w)
                .ok_or_else(internal)?;
            self.steps(x);
            consumed += n;
            self.seen += n;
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
        self.gamma.as_mut().fill(0.0);
        let u = self.grid.u_of((0.0, 0.0));
        self.u.as_mut().fill(u);
        self.first = true;
        self.seen = 0;
        self.start = 0;
        self.done = false;
        self.level = 0.0;
        self.cursor = None;
        self.last = None;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        self.config.put(name, value)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "unit tests on the host"
)]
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
        let worst = -1.2345e-30;
        let c = ConstellationFigures {
            index: 0,
            n: 1 << 20,
            mer_db: Some(-999.9),
            evm_pct: Some(9999.99),
            level_dbfs: Some(-999.9),
            drift_deg: Some(-180.0),
            phase_noise_deg: Some(999.99),
            reliable: false,
            clusters: 64,
            bad: 1 << 20,
        };
        assert_eq!(text(|j| c.write(j)).as_bytes().len(), 180);
        let k = ClusterFigures {
            k: 63,
            count: 1 << 20,
            di: Some(worst),
            dq: Some(worst),
            spread: Some(worst),
        };
        assert_eq!(text(|j| k.write(j)).as_bytes().len(), 96);
        let g = GroupFigures {
            group: 65_535,
            first: 65_535,
            lanes: 65_536,
            active: 65_536,
            mer_db: Some(-999.9),
            evm_pct: Some(9999.99),
            phase_noise_deg: Some(999.99),
            reliable: false,
            bad: 1 << 36,
        };
        assert_eq!(text(|j| g.write(j)).as_bytes().len(), 167);
        let l = LaneFigures {
            lane: 65_535,
            mer_db: Some(-999.9),
            level_dbfs: Some(-999.9),
            drift_deg: Some(-180.0),
            phase_noise_deg: Some(999.99),
            reliable: false,
            bad: 1 << 20,
        };
        assert_eq!(text(|j| l.write(j)).as_bytes().len(), 140);
    }

    #[test]
    fn the_constants_of_the_grids() {
        let g = Grid::of(SymbolMapConstellation::Bpsk);
        assert_eq!((g.p, g.points, g.ka), (2, 2, 1.0));
        assert!((g.ep.0 - 1.0).abs() < 1e-12 && g.ep.1.abs() < 1e-12);
        for c in [SymbolMapConstellation::Qpsk, SymbolMapConstellation::Psk8] {
            let g = Grid::of(c);
            assert!(
                (g.ep.0 + 1.0).abs() < 1e-12 && g.ep.1.abs() < 1e-12,
                "{c:?}"
            );
            assert!((g.ka - 1.0).abs() < 1e-12);
        }
        let g = Grid::of(SymbolMapConstellation::Qam16);
        assert_eq!((g.p, g.points), (4, 16));
        assert!((g.ka - 1.32).abs() < 1e-12);
        assert!(g.ep.0 < 0.0 && g.ep.1.abs() < 1e-12);
        assert_eq!(Grid::of(SymbolMapConstellation::Qam1024).points, 1024);
        // The 8PSK octants give the index of the point.
        for k in 0..8 {
            let a = core::f32::consts::PI * (0.125 + 0.25 * k as f32);
            let z = C32::new(0.9 * a.cos(), 0.9 * a.sin());
            let (d, _) = Psk8.decide(z);
            assert_eq!(Psk8.point(d), k, "{z:?}");
            assert!((d.re - a.cos()).abs() < 1e-6 && (d.im - a.sin()).abs() < 1e-6);
        }
    }
}
