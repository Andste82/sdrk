//! `rolloff_estimate`: the roll-off of a raised-cosine signal from a weighted least-squares fit
//! of its averaged spectrum, given the symbol rate, with its precision, the centre and the SNR,
//! as JSON records. The spectrum is the line engine of `line_spectrum` with the transform
//! `y = x`.

#![allow(
    clippy::many_single_char_names,
    reason = "the names of the formulas of the specification (S, P, a, c, u, v, J)"
)]

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::line_spectrum::{LineEngine, check_segments, hz_decimals};
use super::noise_floor::check_f64;
use super::record::{db, hz, num, power_db};
use super::{head, tail, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// The smallest `fft_size`.
pub const ROLLOFF_ESTIMATE_MIN_FFT: usize = 256;
/// The largest `fft_size`.
pub const ROLLOFF_ESTIMATE_MAX_FFT: usize = 65_536;
/// The most segments per estimate.
pub const ROLLOFF_ESTIMATE_MAX_AVERAGES: usize = 4096;
/// The roll-offs of the grid of the fit, `i / 100`.
const GRID: usize = 100;
/// The half-width of the fit range in symbol rates.
const FIT_HALF: f64 = 1.1;
/// The share of the signal level added to the model in the weights.
const WEIGHT_FLOOR: f64 = 0.03;
/// The factor of the precision for the correlation of neighbouring Hann bins.
const PRECISION_FACTOR: f64 = 1.6;
/// The largest valid precision.
const MAX_PRECISION: f64 = 0.1;
/// The least SNR of a valid roll-off, in dB.
const MIN_SNR_DB: f64 = 3.0;
/// The highest frequency of a parameter, `2^31` Hz (half the highest rate).
const MAX_HZ: f64 = 2_147_483_648.0;

const PULSES: &[&str] = &["rrc", "rc"];

/// Description of the `rolloff_estimate` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "rolloff_estimate",
    summary: "Estimates the roll-off of a raised-cosine signal from its averaged spectrum, given the symbol rate.",
    details: "A sink of the stream: one emission mixed near 0 Hz and filtered to its band. \
        Segment s holds the samples s N .. (s + 1) N - 1 (N = fft_size, counted from the \
        start); an estimate averages A = averages segments of x times a periodic Hann window \
        (a segment with a NaN or an infinity is not added, bad): S[k] the averaged power of bin \
        k at the signed frequency f(k). The centre: q the value of rank N / 4 of S, the weights \
        v = max(S - 2 q, 0), fc = sum f v / sum v over all bins, then twice over the bins \
        within Rs of fc (valid when sum v > 0 and |fc| + 1.1 Rs <= fs / 2). The model over the \
        M bins F within 1.1 Rs of fc, u = |f - fc|: m = a P_b(u) + c with P_b the raised-cosine \
        shape H_b (pulse rrc, the signal of a root-raised-cosine transmitter) or its square \
        (rc, after a matched filter): H_b = 1 up to (1 - b) Rs / 2, (1 + cos(pi (u - (1 - b) Rs \
        / 2) / (b Rs))) / 2 up to (1 + b) Rs / 2, 0 beyond. For b = i / 100, i = 0 .. 100: \
        (a, c) by least squares over F, then twice by least squares of v (S - m) with v = 1 / \
        (max(m, 0) + 0.03 a) from the solution before (every bin by its relative error, the \
        stop band held by the 0.03 a), and the cost J = sum v^2 (S - m)^2 (infinite for a <= \
        0 or a singular system). i* the smallest J (equal: the lower i); with 0 < i* < 100 and \
        d2 = J(i* - 1) - 2 J(i*) + J(i* + 1) > 0 the parabola gives delta = (J(i* - 1) - J(i* \
        + 1)) / (2 d2) within 0.5. Figures: rolloff = (i* + delta) / 100, precision = 1.6 \
        sqrt(2 (J(i*) / (M - 4)) / (d2 / 0.01^2)), center_hz = fc, snr_db = 10 log10(a sum_F \
        P / (c Rs N / fs)) (Es/N0 for rrc). Per estimate a record {type rolloff, n (A N), \
        rate_hz (symbol_rate_hz), rolloff, precision, center_hz, snr_db, bad} with the index of \
        the first sample of the estimate; a figure that is not valid is null: center_hz as the \
        centre; rolloff also a > 0, c > 0 and snr_db at least 3; precision also 0 < i* < 100, \
        d2 > 0 and at most 0.1; snr_db a > 0 and c > 0; every real figure without a segment \
        added. rolloff with three decimals, precision four, frequencies max(0, ceil(log10(1e5 \
        / fs))), dB one. The rate is at most 2^32 Hz. Storage: 24 N bytes for the FFT, the \
        spectrum, the periodogram, the window and the twiddles, (96 KiB at the defaults).",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "The complex samples of one emission near 0 Hz.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "The rolloff records as JSON text packets.",
    }],
    params: &[
        ParamDesc {
            name: "symbol_rate_hz",
            unit: Unit::Hz,
            kind: ParamKind::F64 {
                min: 0.0,
                max: MAX_HZ,
                default: None,
            },
            typical: "the rate of symbol_rate_estimate",
            mutability: Mutability::Runtime,
            description: "Rs, the symbol rate, 32 fs / N to fs / 2.5.",
        },
        ParamDesc {
            name: "pulse",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: PULSES,
                default: 0,
            },
            typical: "rrc; rc after a matched filter",
            mutability: Mutability::Runtime,
            description: "The spectrum of the signal: rrc the raised-cosine shape (the signal \
                of an RRC transmitter), rc its square (after a matched filter or a raised-cosine \
                transmitter).",
        },
        ParamDesc {
            name: "fft_size",
            unit: Unit::Samples,
            kind: ParamKind::I64 {
                min: ROLLOFF_ESTIMATE_MIN_FFT as i64,
                max: ROLLOFF_ESTIMATE_MAX_FFT as i64,
                default: Some(4096),
            },
            typical: "4096",
            mutability: Mutability::Build,
            description: "N, the samples of a segment, a power of two from 256 to 65536.",
        },
        ParamDesc {
            name: "averages",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: ROLLOFF_ESTIMATE_MAX_AVERAGES as i64,
                default: Some(16),
            },
            typical: "16; more for a smaller spread",
            mutability: Mutability::Build,
            description: "A, the segments per estimate, 1 to 4096.",
        },
    ],
    required: &["symbol_rate_hz"],
};

/// The spectrum of the signal that [`RolloffEstimateBlock`] fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum RolloffEstimatePulse {
    /// The raised-cosine shape `H`: the signal of a root-raised-cosine transmitter.
    #[default]
    Rrc,
    /// Its square `H^2`: after a matched filter, or a raised-cosine transmitter.
    Rc,
}

/// Configuration of [`RolloffEstimateBlock`].
///
/// ```
/// use sdrk_blocks::RolloffEstimateConfig;
/// use sdrk_kernels::Rate;
/// let fs = Rate::hz(1_000_000)?;
/// let cfg = RolloffEstimateConfig { symbol_rate_hz: 136_986.0, ..Default::default() };
/// assert!(cfg.validate(fs).is_ok());
/// // Above fs / 2.5 the band leaves no noise beside the signal.
/// assert!(RolloffEstimateConfig { symbol_rate_hz: 500_000.0, ..cfg }.validate(fs).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RolloffEstimateConfig {
    /// `Rs`, the symbol rate in Hz (`32 fs / N` to `fs / 2.5`, runtime).
    pub symbol_rate_hz: f64,
    /// The spectrum of the signal (runtime).
    pub pulse: RolloffEstimatePulse,
    /// `N`, the samples of a segment (a power of two, 256 to 65536).
    pub fft_size: usize,
    /// `A`, the segments per estimate (1 to 4096).
    pub averages: usize,
}

impl Default for RolloffEstimateConfig {
    fn default() -> Self {
        Self {
            symbol_rate_hz: 0.0,
            pulse: RolloffEstimatePulse::Rrc,
            fft_size: 4096,
            averages: 16,
        }
    }
}

impl RolloffEstimateConfig {
    /// Checks the configuration against the input rate.
    ///
    /// # Errors
    /// `InvalidParameter` for an `fft_size` that is not a power of two or a rate above 2^32 Hz;
    /// `OutOfRange` for a parameter outside its range (`symbol_rate_hz` from `32 fs / N` to
    /// `fs / 2.5`).
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        let fs = rate_in.as_f64();
        hz_decimals(fs)?;
        check_segments(self.fft_size, self.averages)?;
        if self.fft_size < ROLLOFF_ESTIMATE_MIN_FFT {
            return Err(Error::OutOfRange {
                name: "fft_size",
                min: ROLLOFF_ESTIMATE_MIN_FFT as f64,
                max: ROLLOFF_ESTIMATE_MAX_FFT as f64,
                got: self.fft_size as f64,
            });
        }
        check_f64(
            "symbol_rate_hz",
            self.symbol_rate_hz,
            32.0 * fs / self.fft_size as f64,
            fs / 2.5,
        )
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
            "pulse" => {
                self.pulse = if value.as_choice()? == 1 {
                    RolloffEstimatePulse::Rc
                } else {
                    RolloffEstimatePulse::Rrc
                };
            }
            "fft_size" => self.fft_size = value.as_usize()?,
            "averages" => self.averages = value.as_usize()?,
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
            "pulse" => Ok(ParamValue::Choice(match self.pulse {
                RolloffEstimatePulse::Rrc => 0,
                RolloffEstimatePulse::Rc => 1,
            })),
            "fft_size" => Ok(int(self.fft_size)),
            "averages" => Ok(int(self.averages)),
            _ => unknown(),
        }
    }
}

/// The figures of a `rolloff` record, unrounded; `None` for a figure that is not valid or not
/// finite (written `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RolloffFigures {
    /// The first sample of the estimate (the packet index).
    pub index: u64,
    /// Its samples, `A N`.
    pub n: u64,
    /// The symbol rate of the estimate, in Hz.
    pub rate_hz: f64,
    /// The roll-off, 0 to 1.
    pub rolloff: Option<f64>,
    /// Its precision.
    pub precision: Option<f64>,
    /// The centre of the signal, in Hz.
    pub center_hz: Option<f64>,
    /// The signal power over the noise power in a band of `Rs`, in dB.
    pub snr_db: Option<f64>,
    /// The segments not added (not finite).
    pub bad: u32,
}

fn nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

impl RolloffFigures {
    fn write(&self, j: &mut JsonBuf, d: usize) -> core::fmt::Result {
        write!(j, "{{\"type\":\"rolloff\",\"n\":{},", self.n)?;
        hz(j, "rate_hz", self.rate_hz, d)?;
        j.write_char(',')?;
        num(j, "rolloff", nan(self.rolloff).clamp(0.0, 1.0), 3)?;
        j.write_char(',')?;
        num(j, "precision", nan(self.precision).clamp(0.0, 9.9999), 4)?;
        j.write_char(',')?;
        hz(j, "center_hz", nan(self.center_hz), d)?;
        j.write_char(',')?;
        db(j, "snr_db", nan(self.snr_db))?;
        write!(j, ",\"bad\":{}}}", self.bad)
    }
}

/// The weighted sums of a least-squares solution: `sum w`, `sum w P`, `sum w P^2`, `sum w S`,
/// `sum w P S`, `sum w S^2`.
#[derive(Debug, Clone, Copy, Default)]
struct Normal {
    w: f64,
    wp: f64,
    wpp: f64,
    ws: f64,
    wps: f64,
    wss: f64,
}

impl Normal {
    /// `(a, c)` of the normal equations; `None` when singular.
    fn solve(&self) -> Option<(f64, f64)> {
        let det = self.wpp * self.w - self.wp * self.wp;
        if !(det > 0.0 && det.is_finite()) {
            return None;
        }
        let a = (self.wps * self.w - self.wp * self.ws) / det;
        let c = (self.wpp * self.ws - self.wp * self.wps) / det;
        (a.is_finite() && c.is_finite()).then_some((a, c))
    }

    /// The cost `sum w (S - a P - c)^2` of `(a, c)` from the sums.
    fn cost(&self, a: f64, c: f64) -> f64 {
        self.wss - 2.0 * a * self.wps - 2.0 * c * self.ws
            + a * a * self.wpp
            + 2.0 * a * c * self.wp
            + c * c * self.w
    }
}

/// The sums `n`, `sum S`, `sum S^2` of a run of bins of the spectrum, in four partial sums.
#[derive(Debug, Clone, Copy, Default)]
struct Region {
    n: f64,
    s: f64,
    ss: f64,
}

impl Region {
    fn of(s: &[f32]) -> Region {
        let mut a = [0.0f64; 4];
        let mut b = [0.0f64; 4];
        let mut quads = s.chunks_exact(4);
        for q in &mut quads {
            for ((x, y), &v) in a.iter_mut().zip(&mut b).zip(q) {
                let v = f64::from(v);
                *x += v;
                *y += v * v;
            }
        }
        for (i, &v) in quads.remainder().iter().enumerate() {
            let v = f64::from(v);
            if let (Some(x), Some(y)) = (a.get_mut(i), b.get_mut(i)) {
                *x += v;
                *y += v * v;
            }
        }
        Region {
            n: s.len() as f64,
            s: (a[0] + a[1]) + (a[2] + a[3]),
            ss: (b[0] + b[1]) + (b[2] + b[3]),
        }
    }

    fn add(self, o: Region) -> Region {
        Region {
            n: self.n + o.n,
            s: self.s + o.s,
            ss: self.ss + o.ss,
        }
    }
}

/// One side of the fit range in the copy of the range (bins in signed order): bin `i` of the
/// side at `u = u0 + i du`, `i < len`; the upper side from `base` up, the lower side from
/// `base - 1` down.
#[derive(Debug, Clone, Copy)]
struct Side {
    base: usize,
    up: bool,
    u0: f64,
    len: usize,
}

impl Side {
    /// The bins `i .. j` of the side as a slice of the range.
    fn slice(self, s: &[f32], i: usize, j: usize) -> &[f32] {
        let (a, b) = if self.up {
            (self.base + i, self.base + j)
        } else {
            (self.base - j, self.base - i)
        };
        s.get(a..b).unwrap_or_default()
    }

    /// The spectrum at bin `i` of the side.
    fn at(self, s: &[f32], i: usize) -> f64 {
        let k = if self.up {
            Some(self.base + i)
        } else {
            (self.base - 1).checked_sub(i)
        };
        f64::from(k.and_then(|k| s.get(k)).copied().unwrap_or(0.0))
    }

    /// The count of the bins of the side with `u <= x` (`above` false: `u < x`), at most `len`.
    fn count_to(self, x: f64, du: f64, above: bool) -> usize {
        let t = (x - self.u0) / du;
        let v = if above {
            libm::floor(t) + 1.0
        } else {
            libm::ceil(t)
        };
        if !(v > 0.0) {
            0
        } else if v >= self.len as f64 {
            self.len
        } else {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "between 0 and len"
            )]
            let i = v as usize;
            i
        }
    }
}

/// The evaluation of one roll-off of the grid.
#[derive(Debug, Clone, Copy)]
struct Eval {
    cost: f64,
    a: f64,
    c: f64,
    /// `sum_F P`.
    sum_p: f64,
}

const INFINITE: Eval = Eval {
    cost: f64::INFINITY,
    a: 0.0,
    c: 0.0,
    sum_p: 0.0,
};

/// The fit of an estimate: the range in signed order, its two sides and the constants.
struct Fit<'a> {
    s: &'a [f32],
    sides: [Side; 2],
    du: f64,
    rs: f64,
    rc: bool,
}

/// The sums of the transition bins of one solution: `sum w`, `sum w P`, `sum w P^2`, `sum w S`,
/// `sum w P S`, `sum w S^2` with the weight `w(P)`.
fn transition<W: Fn(f64) -> f64>(fit: &Fit<'_>, b: f64, weight: W) -> Normal {
    let u1 = (1.0 - b) * fit.rs / 2.0;
    let u2 = (1.0 + b) * fit.rs / 2.0;
    let mut n = Normal::default();
    for side in fit.sides {
        let i1 = side.count_to(u1, fit.du, true);
        let i2 = side.count_to(u2, fit.du, false).max(i1);
        if i2 == i1 {
            continue;
        }
        // cos(pi (u - u1) / (b Rs)) by the rotation of its angle from bin to bin.
        let step = core::f64::consts::PI * fit.du / (b * fit.rs);
        let (sd, cd) = (libm::sin(step), libm::cos(step));
        let th = core::f64::consts::PI * (side.u0 + i1 as f64 * fit.du - u1) / (b * fit.rs);
        let (mut sn, mut cs) = (libm::sin(th), libm::cos(th));
        for i in i1..i2 {
            let h = 0.5 * (1.0 + cs);
            let p = if fit.rc { h * h } else { h };
            let s = side.at(fit.s, i);
            let w = weight(p);
            let wp = w * p;
            n.w += w;
            n.wp += wp;
            n.wpp += wp * p;
            n.ws += w * s;
            n.wps += wp * s;
            n.wss += w * s * s;
            let c2 = cs * cd - sn * sd;
            sn = sn * cd + cs * sd;
            cs = c2;
        }
    }
    n
}

impl Fit<'_> {
    /// The cost and the solution of the roll-off `b`: the flat part (`P = 1`) and the stop
    /// band (`P = 0`) by their sums, the transition bin by bin.
    #[inline(never)]
    fn eval(&self, b: f64) -> Eval {
        let u1 = (1.0 - b) * self.rs / 2.0;
        let u2 = (1.0 + b) * self.rs / 2.0;
        let (mut flat, mut stop) = (Region::default(), Region::default());
        for side in self.sides {
            let i1 = side.count_to(u1, self.du, true);
            let i2 = side.count_to(u2, self.du, false).max(i1);
            flat = flat.add(Region::of(side.slice(self.s, 0, i1)));
            stop = stop.add(Region::of(side.slice(self.s, i2, side.len)));
        }
        let regions = |wf: f64, ws: f64, t: Normal| Normal {
            w: wf * flat.n + ws * stop.n + t.w,
            wp: wf * flat.n + t.wp,
            wpp: wf * flat.n + t.wpp,
            ws: wf * flat.s + ws * stop.s + t.ws,
            wps: wf * flat.s + t.wps,
            wss: wf * flat.ss + ws * stop.ss + t.wss,
        };
        let first = regions(1.0, 1.0, transition(self, b, |_| 1.0));
        let sum_p = first.wp;
        let Some(mut sol) = first.solve() else {
            return INFINITE;
        };
        let mut last = first;
        for _ in 0..2 {
            let (a, c) = sol;
            if !(a > 0.0) {
                return INFINITE;
            }
            let floor = WEIGHT_FLOOR * a;
            let weight = move |p: f64| {
                let v = 1.0 / ((a * p + c).max(0.0) + floor);
                v * v
            };
            last = regions(weight(1.0), weight(0.0), transition(self, b, weight));
            let Some(next) = last.solve() else {
                return INFINITE;
            };
            sol = next;
        }
        let (a, c) = sol;
        let cost = last.cost(a, c);
        if !(a > 0.0) || !cost.is_finite() {
            return INFINITE;
        }
        Eval { cost, a, c, sum_p }
    }
}

/// The kind `rolloff_estimate`: the rolloff records of `docs/blocks/rolloff_estimate.md`.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, RolloffEstimateBlock, RolloffEstimateConfig};
/// use sdrk_kernels::{C32, Rate};
/// use sdrk_proto::Packet;
/// let rate = Rate::hz(1_000_000)?;
/// let cfg = RolloffEstimateConfig { symbol_rate_hz: 100_000.0, fft_size: 1024, averages: 4, ..Default::default() };
/// let bytes = RolloffEstimateBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut b = RolloffEstimateBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// let x = vec![C32::new(0.0, 0.0); 4096];
/// let mut out = vec![Packet::default(); 2];
/// assert_eq!(b.process(&x, &mut out)?.produced, 1);
/// // Silence: no centre, no roll-off.
/// assert_eq!(b.last_figures().unwrap().rolloff, None);
/// assert!(out[0].data().starts_with(b"{\"type\":\"rolloff\",\"n\":4096,\"rate_hz\":100000,\"rolloff\":null,"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct RolloffEstimateBlock<S: Storage> {
    config: RolloffEstimateConfig,
    rate: Rate,
    fs: f64,
    decimals: usize,
    engine: LineEngine<S>,
    /// The samples of the current segment so far, the segments of the current estimate.
    fill: usize,
    segments: usize,
    /// NaN when a sample of the current segment is not finite.
    check: f32,
    /// The first sample of the current estimate.
    start: u64,
    last: Option<RolloffFigures>,
    /// Whether the record of the last estimate waits for room.
    pending: bool,
}

impl<S: Storage> core::fmt::Debug for RolloffEstimateBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RolloffEstimateBlock")
            .field("config", &self.config)
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("rolloff_estimate"))
}

/// The windowed samples `x w` into `work` and the check of the samples: `(x - x)` is NaN
/// exactly for a NaN or an infinity.
#[inline(never)]
fn take_segment(x: &[C32], window: &[f32], work: &mut [C32], check: f32) -> f32 {
    let mut chk = [check, 0.0, 0.0, 0.0];
    let mut quads = x.chunks_exact(4).zip(window.chunks_exact(4)).zip(work.chunks_exact_mut(4));
    for ((xs, ws), os) in &mut quads {
        for (((v, &h), o), c) in xs.iter().zip(ws).zip(os.iter_mut()).zip(&mut chk) {
            *o = C32::new(v.re * h, v.im * h);
            *c += (v.re - v.re) + (v.im - v.im);
        }
    }
    let done = x.len() / 4 * 4;
    for ((v, &h), o) in x
        .iter()
        .zip(window)
        .zip(work.iter_mut())
        .skip(done)
    {
        *o = C32::new(v.re * h, v.im * h);
        chk[0] += (v.re - v.re) + (v.im - v.im);
    }
    (chk[0] + chk[1]) + (chk[2] + chk[3])
}

impl<S: Storage> RolloffEstimateBlock<S> {
    /// Creates the block for the input rate `rate_in`.
    ///
    /// # Errors
    /// See [`RolloffEstimateConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &RolloffEstimateConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        let fs = rate_in.as_f64();
        let n = config.fft_size;
        let k = u32::try_from(config.averages).unwrap_or(u32::MAX);
        let engine = LineEngine::new(n, k, storage)?;
        Ok(Self {
            config: *config,
            rate: rate_in,
            fs,
            decimals: hz_decimals(fs)?,
            engine,
            fill: 0,
            segments: 0,
            check: 0.0,
            start: 0,
            last: None,
            pending: false,
        })
    }

    /// Bytes of storage that [`RolloffEstimateBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`RolloffEstimateConfig::validate`].
    pub fn storage_bytes(config: &RolloffEstimateConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        LineEngine::<S>::plan(config.fft_size, &mut plan)?;
        Ok(plan.bytes())
    }

    /// The rate of the packet stream: the input rate times the bound `1 / (A N)`.
    ///
    /// # Errors
    /// See [`RolloffEstimateConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &RolloffEstimateConfig, rate_in: Rate) -> Result<Rate> {
        config.validate(rate_in)?;
        Ok(rate_in.scale(Self::bound(config)?)?)
    }

    fn bound(config: &RolloffEstimateConfig) -> Result<Ratio> {
        Ok(Ratio::new(1, (config.averages * config.fft_size) as u64)?)
    }

    /// The configuration in use.
    pub fn config(&self) -> &RolloffEstimateConfig {
        &self.config
    }

    /// The figures of the last `rolloff` record, unrounded.
    pub fn last_figures(&self) -> Option<&RolloffFigures> {
        self.last.as_ref()
    }

    fn flush(&mut self, out: &mut [Packet]) -> Result<usize> {
        let (Some(f), true) = (self.last, self.pending) else {
            return Ok(0);
        };
        let Some(slot) = out.first_mut() else {
            return Ok(0);
        };
        let mut j = JsonBuf::new();
        // Cannot fail: the longest record is 167 bytes (tested).
        f.write(&mut j, self.decimals).map_err(|_| internal())?;
        *slot = Packet::new(f.index, PacketFlags::NONE, j.as_bytes()).map_err(Error::Proto)?;
        self.pending = false;
        Ok(1)
    }

    /// Ends a segment: added to the periodogram, or counted in `bad`.
    #[inline(never)]
    fn segment_end(&mut self) -> Result<()> {
        if core::mem::replace(&mut self.check, 0.0).is_nan() {
            self.engine.bad += 1;
        } else {
            self.engine.add_segment()?;
        }
        Ok(())
    }

    /// The signed frequency of bin `k` in Hz.
    fn freq(&self, k: usize) -> f64 {
        let n = self.config.fft_size;
        let signed = if k < n / 2 {
            k as f64
        } else {
            k as f64 - n as f64
        };
        signed * self.fs / n as f64
    }

    /// The centre of the spectrum in `pw`: `None` when it is not valid.
    fn centre(&mut self) -> Option<f64> {
        let n = self.config.fft_size;
        let q = f64::from(self.engine.rank_value(n / 4));
        let rs = self.config.symbol_rate_hz;
        let mut fc = 0.0f64;
        for pass in 0..3 {
            let (mut sv, mut sfv) = (0.0f64, 0.0f64);
            for (k, &s) in self.engine.pw.as_ref().iter().enumerate() {
                let f = self.freq(k);
                if pass > 0 && (f - fc).abs() > rs {
                    continue;
                }
                let v = (f64::from(s) - 2.0 * q).max(0.0);
                sv += v;
                sfv += f * v;
            }
            if !(sv > 0.0) {
                return None;
            }
            fc = sfv / sv;
        }
        (fc.is_finite() && fc.abs() + FIT_HALF * rs <= self.fs / 2.0).then_some(fc)
    }

    /// Ends an estimate: the spectrum, the centre, the fit and the figures of its record.
    #[inline(never)]
    fn estimate_end(&mut self) {
        let c = self.config;
        let mut f = RolloffFigures {
            index: self.start,
            n: (c.averages * c.fft_size) as u64,
            rate_hz: c.symbol_rate_hz,
            rolloff: None,
            precision: None,
            center_hz: None,
            snr_db: None,
            bad: self.engine.bad,
        };
        if self.engine.used > 0 {
            self.engine.spectrum(false);
            if let Some(fc) = self.centre() {
                f.center_hz = Some(fc);
                self.fit(fc, &mut f);
            }
        }
        self.engine.clear();
        self.last = Some(f);
        self.pending = true;
        self.start += f.n;
    }

    /// The fit about the centre `fc` into the figures `f`: the range copied in signed order
    /// into the periodogram buffer (free at the end of the estimate, cleared after), the grid
    /// of roll-offs, the parabola and the figures.
    fn fit(&mut self, fc: f64, f: &mut RolloffFigures) {
        let n = self.config.fft_size;
        let du = self.fs / n as f64;
        let rs = self.config.symbol_rate_hz;
        let umax = FIT_HALF * rs;
        // The first bin at or above fc: |kf| <= N / 2 as the centre lies within fs / 2.
        let kf = libm::ceil(fc / du);
        let u0 = kf * du - fc;
        let side_len = |u0: f64| -> usize {
            let v = libm::floor((umax - u0) / du) + 1.0;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "at most 1.1 Rs / du + 1, below N / 2"
            )]
            let l = if v > 0.0 { v as usize } else { 0 };
            l
        };
        let (up, lo) = (side_len(u0), side_len(du - u0));
        let m = up + lo;
        #[allow(clippy::cast_possible_truncation, reason = "|kf| <= N / 2")]
        let first = kf as i64 - lo as i64;
        let range = self.engine.range(first, m);
        let fit = Fit {
            s: range,
            sides: [
                Side {
                    base: lo,
                    up: true,
                    u0,
                    len: up,
                },
                Side {
                    base: lo,
                    up: false,
                    u0: du - u0,
                    len: lo,
                },
            ],
            du,
            rs,
            rc: self.config.pulse == RolloffEstimatePulse::Rc,
        };
        let mut costs = [f64::INFINITY; GRID + 1];
        let mut best = (0usize, INFINITE);
        for (i, slot) in costs.iter_mut().enumerate() {
            let e = fit.eval(i as f64 / GRID as f64);
            *slot = e.cost;
            if e.cost < best.1.cost {
                best = (i, e);
            }
        }
        self.engine.clear_range();
        let (i, e) = best;
        let j = e.cost;
        if !j.is_finite() {
            return;
        }
        let at = |k: usize| costs.get(k).copied().unwrap_or(f64::INFINITY);
        let inner = i > 0 && i < GRID;
        let d2 = if inner {
            at(i - 1) - 2.0 * j + at(i + 1)
        } else {
            f64::NAN
        };
        let curved = d2 > 0.0 && d2.is_finite();
        let delta = if curved {
            ((at(i - 1) - at(i + 1)) / (2.0 * d2)).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        if e.c > 0.0 {
            f.snr_db = power_db(e.a * e.sum_p / (e.c * rs * n as f64 / self.fs));
        }
        if f.snr_db.is_some_and(|s| s >= MIN_SNR_DB) {
            f.rolloff = Some(((i as f64 + delta) / GRID as f64).clamp(0.0, 1.0));
            if curved && m > 4 {
                let var = j / (m as f64 - 4.0);
                let p = PRECISION_FACTOR * libm::sqrt(2.0 * var / (d2 / 1e-4));
                f.precision = (p.is_finite() && p <= MAX_PRECISION).then_some(p);
            }
        }
    }
}

impl<S: Storage> Block for RolloffEstimateBlock<S> {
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
            let at = self.fill;
            let e = &mut self.engine;
            let work = head_mut_at(e.work.as_mut(), at, take)?;
            let window = head(tail(e.window.as_ref(), at)?, take)?;
            self.check = take_segment(x, window, work, self.check);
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
        self.fill = 0;
        self.segments = 0;
        self.check = 0.0;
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

/// `take` elements of `slice` from `at`.
fn head_mut_at<T>(slice: &mut [T], at: usize, take: usize) -> Result<&mut [T]> {
    slice.get_mut(at..at + take).ok_or_else(internal)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit tests on the host")]
mod tests {
    use super::*;

    #[test]
    fn the_longest_record_fits_and_parses() {
        let w = -2_147_483_648.0;
        let f = RolloffFigures {
            index: 0,
            n: (ROLLOFF_ESTIMATE_MAX_AVERAGES * ROLLOFF_ESTIMATE_MAX_FFT) as u64,
            rate_hz: 1_717_986_918.4,
            rolloff: Some(0.5),
            precision: Some(0.0031),
            center_hz: Some(w),
            snr_db: Some(-999.9),
            bad: u32::MAX,
        };
        let mut j = JsonBuf::new();
        f.write(&mut j, 0).unwrap();
        assert_eq!(
            j.as_bytes().len(),
            167,
            "{:?}",
            core::str::from_utf8(j.as_bytes())
        );
        let v: serde_json::Value = serde_json::from_slice(j.as_bytes()).unwrap();
        assert!(v.is_object());
    }
}
