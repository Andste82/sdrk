//! `ofdm_sync`: the timing, frequency and sample-clock synchronisation of OFDM, the composite
//! `rotate` -> `resample` with a controller that reads the corrected stream and steers both.

use sdrk_core::C32;
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::dot::DotComplex;
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
use sdrk_core::kernels::math::Mul;
use sdrk_core::kernels::mix::{Nco, Rotate};
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_core::kernels::spectrum::MagSq;
use sdrk_kernels::{Progress, Rate, RatioKind, Sdrk};
use sdrk_proto::{Packet, PacketFlags};

use super::resample::{ResampleBlock, ResampleConfig};
use super::to_lanes::{FFT_SIZE_PARAM, MAX_FFT, ToLanesConfig};
use super::{check_count, head, head_mut, hz, tail, tail_mut, unknown};
use crate::FrameSegment;
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, ParamShape, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Clocked, Packets};
use crate::storage::{Plan, Storage};

/// Output samples per step of the chain and of the controller.
pub const OFDM_SYNC_CHUNK: usize = 2048;

/// Bytes of the data of a `frames` packet.
pub const OFDM_SYNC_PACKET_BYTES: usize = 19;

/// The states of the controller, as the packets and the reading `state` carry them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OfdmSyncState {
    /// Coarse timing: the null symbol, or without one the correlation of the guard intervals.
    Search,
    /// The fractional frequency offset: the guard correlation summed over the symbols of a frame.
    Fractional,
    /// The integer frequency offset: without a null symbol, the symbols are tried one after the
    /// other against the reference.
    Integer,
    /// The first reference symbol is analysed; the sample clock follows from the next one.
    FineTiming,
    /// Every frame updates the frequency, the timing and the sample clock.
    Tracking,
}

impl OfdmSyncState {
    /// The number of the state, 1 to 5 in the order of the variants.
    ///
    /// ```
    /// use sdrk_blocks::OfdmSyncState;
    /// assert_eq!((OfdmSyncState::Search.number(), OfdmSyncState::Tracking.number()), (1, 5));
    /// ```
    pub const fn number(self) -> u8 {
        match self {
            Self::Search => 1,
            Self::Fractional => 2,
            Self::Integer => 3,
            Self::FineTiming => 4,
            Self::Tracking => 5,
        }
    }
}

/// One `frames` packet of [`OfdmSyncBlock`], decoded.
///
/// ```
/// use sdrk_blocks::{OfdmSyncFrame, OfdmSyncState, Packet, PacketFlags};
/// let mut data = [0u8; 19];
/// data[..4].copy_from_slice(&1000.0f32.to_le_bytes());
/// data[12] = 5;
/// data[17..].copy_from_slice(&(-32i16).to_le_bytes());
/// let p = Packet::new(196_608, PacketFlags::NONE, &data)?;
/// let f = OfdmSyncFrame::from_packet(&p).expect("a frames packet");
/// assert_eq!((f.index, f.cfo_hz, f.state, f.window_offset), (196_608, 1000.0, OfdmSyncState::Tracking, -32));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OfdmSyncFrame {
    /// The sample of `out` at which the window of the first kept symbol of the frame starts.
    pub index: u64,
    /// The estimated carrier frequency offset in Hz (`rotate` runs at its negative).
    pub cfo_hz: f32,
    /// The estimated sample-clock error in ppm: the `ppm` of `resample`.
    pub clock_ppm: f32,
    /// The quality of the reference correlation, 0 to 1.
    pub quality: f32,
    /// The state of the controller.
    pub state: OfdmSyncState,
    /// The packets since the construction or the last reset, the first one 0.
    pub counter: u32,
    /// The start of the window relative to the end of the guard interval.
    pub window_offset: i16,
}

impl OfdmSyncFrame {
    /// Decodes a `frames` packet; `None` for a packet of another length or state.
    pub fn from_packet(p: &Packet) -> Option<Self> {
        let d: &[u8; OFDM_SYNC_PACKET_BYTES] = p.data().try_into().ok()?;
        let f32_at = |i: usize| -> Option<f32> {
            Some(f32::from_le_bytes(d.get(i..i + 4)?.try_into().ok()?))
        };
        let state = match d.get(12)? {
            1 => OfdmSyncState::Search,
            2 => OfdmSyncState::Fractional,
            3 => OfdmSyncState::Integer,
            4 => OfdmSyncState::FineTiming,
            5 => OfdmSyncState::Tracking,
            _ => return None,
        };
        Some(Self {
            index: p.index,
            cfo_hz: f32_at(0)?,
            clock_ppm: f32_at(4)?,
            quality: f32_at(8)?,
            state,
            counter: u32::from_le_bytes(d.get(13..17)?.try_into().ok()?),
            window_offset: i16::from_le_bytes(d.get(17..19)?.try_into().ok()?),
        })
    }

    /// The packet of the frame.
    fn packet(&self) -> Result<Packet> {
        let mut d = [0u8; OFDM_SYNC_PACKET_BYTES];
        let parts: [&[u8]; 6] = [
            &self.cfo_hz.to_le_bytes(),
            &self.clock_ppm.to_le_bytes(),
            &self.quality.to_le_bytes(),
            &[self.state.number()],
            &self.counter.to_le_bytes(),
            &self.window_offset.to_le_bytes(),
        ];
        let mut at = 0;
        for part in parts {
            let end = at + part.len();
            d.get_mut(at..end).ok_or(internal())?.copy_from_slice(part);
            at = end;
        }
        Packet::new(self.index, PacketFlags::NONE, &d).map_err(Error::Proto)
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("ofdm_sync"))
}

/// The `frame` parameter.
const FRAME_PARAM: ParamDesc = ParamDesc {
    name: "frame",
    unit: Unit::None,
    kind: ParamKind::Structured(ParamShape::FrameSegments),
    typical: "a dropped null symbol, then the kept symbols; the first kept one is the reference",
    mutability: Mutability::Build,
    description: "The transmission frame as the list of segments {len, keep} of to_lanes: an \
        optional dropped null symbol first, then at least three kept symbols of guard_len + \
        fft_size samples, the first of them the reference symbol. Required.",
};

/// The `reference` parameter.
const REFERENCE_PARAM: ParamDesc = ParamDesc {
    name: "reference",
    unit: Unit::None,
    kind: ParamKind::Structured(ParamShape::ComplexValues),
    typical: "the phase reference symbol of the transmission, one value per lane",
    mutability: Mutability::Build,
    description: "The carriers of the reference symbol, fft_size values in the order of the lanes \
        of fft (lane k is carrier k, the negative carriers in the upper half). Required.",
};

pub(crate) const NULL_RATIO_DB_PARAM: ParamDesc = ParamDesc {
    name: "null_ratio_db",
    unit: Unit::Decibel,
    kind: ParamKind::F64 {
        min: -40.0,
        max: -0.5,
        default: Some(-3.0),
    },
    typical: "-3",
    mutability: Mutability::Runtime,
    description: "The null symbol is found where the mean power over its length falls below \
        this ratio to the mean power of the symbol before it; the minimum below it is the end \
        of the null symbol.",
};

pub(crate) const MAX_INTEGER_OFFSET_PARAM: ParamDesc = ParamDesc {
    name: "max_integer_offset",
    unit: Unit::None,
    kind: ParamKind::I64 {
        min: 1,
        max: 32_767,
        default: Some(32),
    },
    typical: "32 carriers",
    mutability: Mutability::Runtime,
    description: "The largest shift in carriers that the integer frequency search tries in \
        either direction; below fft_size / 2.",
};

pub(crate) const PATH_THRESHOLD_DB_PARAM: ParamDesc = ParamDesc {
    name: "path_threshold_db",
    unit: Unit::Decibel,
    kind: ParamKind::F64 {
        min: -40.0,
        max: 0.0,
        default: Some(-10.0),
    },
    typical: "-10",
    mutability: Mutability::Runtime,
    description: "A path of the impulse response counts from this power relative to the \
        strongest one; the window follows the first of them.",
};

pub(crate) const GUARD_MARGIN_PARAM: ParamDesc = ParamDesc {
    name: "guard_margin",
    unit: Unit::Samples,
    kind: ParamKind::I64 {
        min: 0,
        max: 32_768,
        default: Some(32),
    },
    typical: "32",
    mutability: Mutability::Runtime,
    description: "The window starts this many samples before the end of the guard interval of \
        the first path, at most guard_len / 2; the frames packets carry its negative as the \
        window offset.",
};

pub(crate) const FREQ_LOOP_GAIN_PARAM: ParamDesc = ParamDesc {
    name: "freq_loop_gain",
    unit: Unit::Ratio,
    kind: ParamKind::F64 {
        min: 0.01,
        max: 1.0,
        default: Some(0.5),
    },
    typical: "0.5",
    mutability: Mutability::Runtime,
    description: "The share of the fractional frequency offset measured in a frame that the \
        tracking corrects at the next one.",
};

pub(crate) const CLOCK_LOOP_GAIN_PARAM: ParamDesc = ParamDesc {
    name: "clock_loop_gain",
    unit: Unit::Ratio,
    kind: ParamKind::F64 {
        min: 0.01,
        max: 1.0,
        default: Some(0.5),
    },
    typical: "0.5",
    mutability: Mutability::Runtime,
    description: "The share of the sample-clock error measured between two reference symbols \
        that the tracking corrects; the first measurement is taken whole.",
};

pub(crate) const LOCK_RATIO_DB_PARAM: ParamDesc = ParamDesc {
    name: "lock_ratio_db",
    unit: Unit::Decibel,
    kind: ParamKind::F64 {
        min: 0.0,
        max: 40.0,
        default: Some(12.0),
    },
    typical: "12",
    mutability: Mutability::Runtime,
    description: "The smallest ratio of the peak of the reference correlation over the carrier \
        shifts to its mean (in dB of the magnitude) that counts as a reference symbol; below \
        it a frame is a miss.",
};

pub(crate) const MAX_MISSES_PARAM: ParamDesc = ParamDesc {
    name: "max_misses",
    unit: Unit::None,
    kind: ParamKind::I64 {
        min: 1,
        max: 255,
        default: Some(3),
    },
    typical: "3",
    mutability: Mutability::Runtime,
    description: "The frames in a row without a reference symbol after which the lock is lost \
        and the search starts again.",
};

const PARAMS: &[ParamDesc] = &[
    FFT_SIZE_PARAM,
    ParamDesc {
        name: "guard_len",
        unit: Unit::Samples,
        kind: ParamKind::I64 {
            min: 1,
            max: MAX_FFT as i64,
            default: None,
        },
        typical: "fft_size / 4",
        mutability: Mutability::Build,
        description: "Length of the guard interval, 1 to fft_size: the search and the fractional \
            offset correlate it.",
    },
    FRAME_PARAM,
    REFERENCE_PARAM,
    NULL_RATIO_DB_PARAM,
    ParamDesc {
        name: "guard_threshold",
        unit: Unit::Ratio,
        kind: ParamKind::F64 {
            min: 0.05,
            max: 1.0,
            default: Some(0.5),
        },
        typical: "0.5",
        mutability: Mutability::Runtime,
        description: "Without a null symbol: the smallest magnitude of the guard correlation, \
            normalised by the energy of its window, at which the largest one of a symbol length \
            sets the symbol timing.",
    },
    MAX_INTEGER_OFFSET_PARAM,
    PATH_THRESHOLD_DB_PARAM,
    GUARD_MARGIN_PARAM,
    FREQ_LOOP_GAIN_PARAM,
    CLOCK_LOOP_GAIN_PARAM,
    LOCK_RATIO_DB_PARAM,
    MAX_MISSES_PARAM,
];

/// Description of the `ofdm_sync` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "ofdm_sync",
    summary: "OFDM synchronisation: corrects the frequency and the sample clock of an OFDM stream \
        and finds the timing of its frames.",
    details: "A composite of rotate (the frequency correction) and resample (tunable, the \
        sample-clock correction in ppm) with a controller that reads the corrected stream and \
        writes both between its calls, once per frame. Search: the null symbol (the power over \
        its length against that of the symbol before it, below null_ratio_db) or, without a null \
        symbol, the correlation of every guard interval with the end of its symbol, normalised \
        by the energy. Then the fractional frequency offset from the guard correlation summed \
        over the symbols of a frame, the integer offset from the differential products of the \
        neighbouring carriers of the reference symbol against those of reference, the fine \
        timing from the impulse response (the first path above path_threshold_db, guard_margin \
        samples inside the guard interval), and from the next reference symbol on the \
        sample-clock error from the slope of the phase difference over the carriers. A frame \
        whose reference correlation peaks less than lock_ratio_db above its mean over the \
        shifts is a miss; max_misses in a row \
        lose the lock. The output out is the corrected stream at the input rate; frames sends \
        one packet per frame ahead of it: its index is the sample of out at which the window of \
        the first kept symbol starts, its data (little endian) the offset in Hz (f32), the clock \
        error in ppm (f32), the quality (f32), the state (u8, 4 fine timing, 5 tracking), the \
        counter of the packets (u32) and the window offset in samples (i16). A receiver sets \
        frame_start of to_lanes to the index minus the samples in front of the first kept symbol, \
        guard_len and the window offset. Delay: that of resample.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "Complex baseband at the nominal sample rate of the transmission.",
    }],
    outputs: &[
        PortDesc {
            name: "out",
            types: &[PortType::C32],
            description: "The stream corrected in frequency and sample clock, at the input rate.",
        },
        PortDesc {
            name: "frames",
            types: &[PortType::Packets],
            description: "One packet per frame, sent before its samples: the window of its first \
                kept symbol and the state of the synchronisation.",
        },
    ],
    params: PARAMS,
    required: &["fft_size", "guard_len", "frame", "reference"],
};

/// Configuration of [`OfdmSyncBlock`].
///
/// ```
/// use sdrk_blocks::{FrameSegment, OfdmSyncConfig, ParamValue};
/// use sdrk_kernels::C32;
/// // A null symbol of 80 samples and four symbols of 80.
/// let symbol = FrameSegment { len: 80, keep: true };
/// let frame = [FrameSegment { len: 80, keep: false }, symbol, symbol, symbol, symbol];
/// let reference = [C32::new(1.0, 0.0); 64];
/// let mut cfg = OfdmSyncConfig { frame: &frame, reference: &reference, ..OfdmSyncConfig::default() };
/// cfg.set("fft_size", ParamValue::I64(64))?;
/// cfg.set("guard_len", ParamValue::I64(16))?;
/// cfg.set("guard_margin", ParamValue::I64(4))?;
/// // The integer search stays below fft_size / 2 carriers.
/// assert!(cfg.validate().is_err());
/// cfg.set("max_integer_offset", ParamValue::I64(8))?;
/// assert!(cfg.validate().is_ok());
/// assert_eq!(cfg.frame_len(), 400);
/// // The margin is at most half the guard interval.
/// cfg.guard_margin = 9;
/// assert!(cfg.validate().is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OfdmSyncConfig<'a> {
    /// Length of the useful part of a symbol, a power of two from 16 to 65 536.
    pub fft_size: usize,
    /// Length of the cyclic prefix, 1 to `fft_size`.
    pub guard_len: usize,
    /// The frame: an optional dropped null symbol, then at least three kept symbols.
    pub frame: &'a [FrameSegment],
    /// The reference symbol, `fft_size` values in the order of the lanes.
    pub reference: &'a [C32],
    /// The threshold of the null detector in dB.
    pub null_ratio_db: f64,
    /// The threshold of the guard correlation without a null symbol, 0.05 to 1.
    pub guard_threshold: f64,
    /// The largest integer shift in carriers, below `fft_size / 2`.
    pub max_integer_offset: usize,
    /// The power of a path relative to the strongest one, in dB.
    pub path_threshold_db: f64,
    /// Samples of the window inside the guard interval of the first path, at most `guard_len / 2`.
    pub guard_margin: usize,
    /// The gain of the frequency loop.
    pub freq_loop_gain: f64,
    /// The gain of the sample-clock loop.
    pub clock_loop_gain: f64,
    /// The smallest ratio of the peak of the reference correlation to its mean, in dB.
    pub lock_ratio_db: f64,
    /// The misses in a row that lose the lock.
    pub max_misses: usize,
}

impl Default for OfdmSyncConfig<'_> {
    fn default() -> Self {
        Self {
            fft_size: 0,
            guard_len: 0,
            frame: &[],
            reference: &[],
            null_ratio_db: -3.0,
            guard_threshold: 0.5,
            max_integer_offset: 32,
            path_threshold_db: -10.0,
            guard_margin: 32,
            freq_loop_gain: 0.5,
            clock_loop_gain: 0.5,
            lock_ratio_db: 12.0,
            max_misses: 3,
        }
    }
}

/// The runtime parameters of the controller.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Tuning {
    null_ratio: f32,
    guard_threshold: f32,
    max_integer_offset: usize,
    path_threshold: f32,
    guard_margin: usize,
    freq_loop_gain: f64,
    clock_loop_gain: f64,
    lock_ratio: f64,
    max_misses: usize,
}

impl OfdmSyncConfig<'_> {
    /// The samples of a symbol, `guard_len + fft_size`.
    pub const fn symbol_len(&self) -> usize {
        self.guard_len.saturating_add(self.fft_size)
    }

    /// The samples of a frame.
    pub fn frame_len(&self) -> usize {
        self.frame
            .iter()
            .fold(0usize, |n, s| n.saturating_add(s.len as usize))
    }

    /// The length of the null symbol, 0 without one.
    pub fn null_len(&self) -> usize {
        match self.frame.first() {
            Some(s) if !s.keep => s.len as usize,
            _ => 0,
        }
    }

    /// The kept symbols of a frame.
    pub fn symbols(&self) -> usize {
        self.frame.iter().filter(|s| s.keep).count()
    }

    fn lanes(&self) -> ToLanesConfig<'_> {
        ToLanesConfig {
            fft_size: self.fft_size,
            guard_len: self.guard_len,
            frame: self.frame,
            ..ToLanesConfig::default()
        }
    }

    fn tuning(&self) -> Tuning {
        Tuning {
            null_ratio: libm::pow(10.0, self.null_ratio_db / 10.0) as f32,
            guard_threshold: self.guard_threshold as f32,
            max_integer_offset: self.max_integer_offset,
            path_threshold: libm::pow(10.0, self.path_threshold_db / 10.0) as f32,
            guard_margin: self.guard_margin,
            freq_loop_gain: self.freq_loop_gain,
            clock_loop_gain: self.clock_loop_gain,
            lock_ratio: libm::pow(10.0, self.lock_ratio_db / 20.0),
            max_misses: self.max_misses,
        }
    }

    /// Checks the configuration.
    ///
    /// # Errors
    /// As [`ToLanesConfig::validate`] for `fft_size`, `guard_len` and `frame`; `InvalidParameter`
    /// for a `guard_len` of 0, a frame with fewer than three kept symbols or with a dropped
    /// segment that is not the first one, a `reference` without `fft_size` values or without two
    /// neighbouring carriers; `OutOfRange` for the runtime parameters, a `max_integer_offset` from
    /// `fft_size / 2` on and a `guard_margin` above `guard_len / 2`.
    pub fn validate(&self) -> Result<()> {
        let invalid = |name, reason| Err(Error::InvalidParameter { name, reason });
        self.lanes().validate()?;
        if self.guard_len == 0 {
            return invalid("guard_len", "the synchronisation needs a cyclic prefix");
        }
        if self.symbols() < 3 {
            return invalid("frame", "a frame needs at least three kept symbols");
        }
        if self.frame.iter().skip(1).any(|s| !s.keep) {
            return invalid("frame", "only the first segment of a frame may be dropped");
        }
        if self.reference.len() != self.fft_size {
            return invalid("reference", "the reference has fft_size values");
        }
        let n = self.fft_size;
        let pairs = (0..n).any(|l| {
            let next = (l + 1) % n;
            let on = |i: usize| self.reference.get(i).is_some_and(|v| v.norm_sqr() > 0.0);
            on(l) && on(next)
        });
        if !pairs {
            return invalid(
                "reference",
                "the reference needs two neighbouring carriers that are sent",
            );
        }
        for d in PARAMS {
            if let Some(v) = self.runtime_value(d.name) {
                d.check(&v)?;
            }
        }
        self.check_limits(self.max_integer_offset, self.guard_margin)
    }

    /// The limits of the runtime parameters that depend on the sizes.
    fn check_limits(&self, max_integer_offset: usize, guard_margin: usize) -> Result<()> {
        check_count(
            "max_integer_offset",
            max_integer_offset,
            1,
            (self.fft_size / 2).saturating_sub(1),
        )?;
        check_count(
            "guard_margin",
            guard_margin,
            0,
            (self.guard_len / 2).min(i16::MAX as usize),
        )
    }

    fn runtime_value(&self, name: &str) -> Option<ParamValue> {
        let count = |v: usize| ParamValue::I64(i64::try_from(v).unwrap_or(i64::MAX));
        Some(match name {
            "null_ratio_db" => ParamValue::F64(self.null_ratio_db),
            "guard_threshold" => ParamValue::F64(self.guard_threshold),
            "max_integer_offset" => count(self.max_integer_offset),
            "path_threshold_db" => ParamValue::F64(self.path_threshold_db),
            "guard_margin" => count(self.guard_margin),
            "freq_loop_gain" => ParamValue::F64(self.freq_loop_gain),
            "clock_loop_gain" => ParamValue::F64(self.clock_loop_gain),
            "lock_ratio_db" => ParamValue::F64(self.lock_ratio_db),
            "max_misses" => count(self.max_misses),
            _ => return None,
        })
    }

    /// Sets a parameter by its description name; checks kind and range. `frame` and
    /// `reference` are structured parameters (`WrongParamType`): assign the fields.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "fft_size" => self.fft_size = value.as_usize()?,
            "guard_len" => self.guard_len = value.as_usize()?,
            "null_ratio_db" => self.null_ratio_db = value.as_f64()?,
            "guard_threshold" => self.guard_threshold = value.as_f64()?,
            "max_integer_offset" => self.max_integer_offset = value.as_usize()?,
            "path_threshold_db" => self.path_threshold_db = value.as_f64()?,
            "guard_margin" => self.guard_margin = value.as_usize()?,
            "freq_loop_gain" => self.freq_loop_gain = value.as_f64()?,
            "clock_loop_gain" => self.clock_loop_gain = value.as_f64()?,
            "lock_ratio_db" => self.lock_ratio_db = value.as_f64()?,
            "max_misses" => self.max_misses = value.as_usize()?,
            "frame" | "reference" => return Err(Error::WrongParamType),
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for the structured parameters.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        let count = |v: usize| ParamValue::I64(i64::try_from(v).unwrap_or(i64::MAX));
        match name {
            "fft_size" => Ok(count(self.fft_size)),
            "guard_len" => Ok(count(self.guard_len)),
            "frame" | "reference" => Err(Error::WrongParamType),
            _ => self.runtime_value(name).ok_or(Error::UnknownParameter),
        }
    }

    /// The configuration of the inner resampler: the input rate out, tunable.
    pub fn resample(rate_in: Rate) -> ResampleConfig {
        ResampleConfig {
            rate_out_hz: hz(rate_in),
            tunable: true,
            ..ResampleConfig::default()
        }
    }
}

/// The numbers of the frame that the controller uses.
#[derive(Debug, Clone, Copy)]
struct Geometry {
    n: usize,
    g: usize,
    ts: u64,
    null: u64,
    symbols: u64,
    frame: u64,
    /// The carrier spacing in Hz.
    spacing: f64,
}

/// A capture of `len` samples of `out` from `start` on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window {
    start: u64,
    len: usize,
}

impl Window {
    fn end(&self) -> u64 {
        self.start.saturating_add(self.len as u64)
    }

    /// Copies what `chunk` (from the sample `t0` of `out` on) holds of the window into `dst`, or
    /// its conjugate; whether the window is complete at the end of the chunk.
    fn copy(&self, chunk: &[C32], t0: u64, dst: &mut [C32], conjugate: bool) -> Result<bool> {
        let t1 = t0 + chunk.len() as u64;
        let from = self.start.max(t0);
        let to = self.end().min(t1);
        if from < to {
            let src = chunk
                .get((from - t0) as usize..(to - t0) as usize)
                .ok_or(internal())?;
            let dst = dst
                .get_mut((from - self.start) as usize..(to - self.start) as usize)
                .ok_or(internal())?;
            if conjugate {
                for (d, s) in dst.iter_mut().zip(src) {
                    *d = s.conj();
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
        Ok(self.end() <= t1)
    }
}

/// The correlation of the guard intervals of `left` symbols in a row, the first from `start` on:
/// the guard interval (conjugated) and the end of its symbol are captured, then multiplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GuardRun {
    start: u64,
    left: u64,
}

/// What happens at the end of the window capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Event {
    /// The first reference symbol, found by the null symbol: at the end of the guard run of its
    /// frame, with the fractional offset of the run.
    Acquire,
    /// The end of the guard run of the search without a null symbol: the fractional offset,
    /// then the symbols behind the run are tried as the reference.
    Guard,
    /// A symbol that may be the reference (no null symbol), with the fractional offset of the
    /// guard run before it; `left` symbols remain to try.
    Hunt { left: u64 },
    /// The reference symbol of a frame in fine timing or tracking.
    Reference,
}

/// The detectors of the search.
enum Search<S: Storage> {
    /// The null symbol: the power over the null symbol and over the null symbol and the symbol
    /// in front of it.
    Null {
        power: S::Buf<f32>,
        short: MovingSumState<f32, S::Buf<f32>>,
        long: MovingSumState<f32, S::Buf<f32>>,
        short_out: S::Buf<f32>,
        long_out: S::Buf<f32>,
    },
    /// The guard correlation: the products of every sample with the one `fft_size` before it, summed
    /// over `guard_len`, and the power over `guard_len`.
    Guard {
        products: DifferentialState<S::Buf<C32>>,
        corr: MovingSumState<C32, S::Buf<C32>>,
        energy: MovingSumState<f32, S::Buf<f32>>,
        prod_out: S::Buf<C32>,
        corr_out: S::Buf<C32>,
        power: S::Buf<f32>,
        energy_out: S::Buf<f32>,
    },
}

/// The best candidate of the search so far.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Candidate {
    at: u64,
    value: f32,
}

/// OFDM synchronisation: `C32` in, the corrected `C32` stream and one `frames` packet per frame
/// out.
///
/// A composite block: [`RotateBlock`](crate::RotateBlock)'s kernel `rotate` and a tunable
/// [`ResampleBlock`] in a row, with the controller of `docs/blocks/ofdm_sync.md` that reads the
/// output and writes the frequency of `rotate` and the `ppm` of `resample` at fixed samples of
/// the output (the end of a reference symbol), so the output does not depend on how the input is
/// cut. The input is rotated only as far as the resampler needs it for the output up to the next
/// such sample. Storage: the resampler, a chunk of [`OFDM_SYNC_CHUNK`] rotated samples, the
/// transform of `fft_size` points, six buffers of `fft_size` complex values (the conjugate
/// reference, its differential products, the window, two rounds of products, the last channel
/// estimate) and one of `fft_size` powers (the impulse response), two of `guard_len`, and the
/// detectors of the search with their buffers of one chunk.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, FrameSegment, OfdmSyncBlock, OfdmSyncConfig, Packet};
/// use sdrk_kernels::{C32, Rate};
/// let symbol = FrameSegment { len: 80, keep: true };
/// let frame = [FrameSegment { len: 80, keep: false }, symbol, symbol, symbol, symbol];
/// let reference = [C32::new(1.0, 0.0); 64];
/// let cfg = OfdmSyncConfig {
///     fft_size: 64,
///     guard_len: 16,
///     frame: &frame,
///     reference: &reference,
///     guard_margin: 4,
///     max_integer_offset: 8,
///     ..OfdmSyncConfig::default()
/// };
/// let rate = Rate::hz(64_000)?;
/// let mut mem = vec![0u8; OfdmSyncBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)? + 15];
/// let mut sync = OfdmSyncBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// let (mut out, mut frames) = ([C32::default(); 1000], [Packet::default(); 4]);
/// let p = sync.process(&[C32::default(); 1000], (&mut out, &mut frames))?;
/// // Silence: no frame, the output follows the input behind the delay of the resampler.
/// assert_eq!((p.consumed, sync.produced_packets()), (1000, 0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct OfdmSyncBlock<S: Storage> {
    /// The parameters, without the frame and the reference.
    config: OfdmSyncConfig<'static>,
    geometry: Geometry,
    tuning: Tuning,
    rate: Rate,
    nco: Nco,
    resample: ResampleBlock<C32, S>,
    /// Rotated input that the resampler has not taken yet.
    rotated: S::Buf<C32>,
    rotated_at: usize,
    rotated_len: usize,
    plan: FftPlan<C32, S::Buf<C32>>,
    /// The conjugate of the reference.
    reference: S::Buf<C32>,
    /// The conjugate of the differential products of the neighbouring reference carriers.
    differential: S::Buf<C32>,
    /// The energy of `differential`.
    differential_energy: f64,
    /// The captured window, then its carriers and its impulse response.
    window: S::Buf<C32>,
    /// Two rounds of the differential products of the received carriers, and work.
    work: S::Buf<C32>,
    /// The conjugate of the channel estimate of the last reference symbol.
    previous: S::Buf<C32>,
    power: S::Buf<f32>,
    guard: S::Buf<C32>,
    copy: S::Buf<C32>,
    search: Search<S>,
    ctl: Controller,
    packets: usize,
}

/// The state of the controller (no storage).
#[derive(Debug, Clone, Copy)]
struct Controller {
    state: OfdmSyncState,
    /// The next sample of `out`.
    t: u64,
    /// The sample at which the search started.
    search_from: u64,
    candidate: Option<Candidate>,
    /// The end of the block of the guard search.
    block_end: u64,
    capture: Option<Window>,
    /// The start of the window that the next event analyses.
    window_at: u64,
    event: Option<(u64, Event)>,
    guard_run: Option<GuardRun>,
    /// The guard correlation summed over a run, and whether it is complete and belongs to a
    /// frame whose reference symbol was found.
    sum: (f64, f64),
    sum_valid: bool,
    /// The fractional offset of the acquisition, in carriers.
    fraction: f64,
    cfo_hz: f64,
    ppm: f64,
    quality: f64,
    /// The capture of the last reference symbol that was found, whose estimate `previous` holds.
    previous_at: Option<u64>,
    misses: usize,
    /// Whether the reference symbol of the frame whose guard intervals are summed was found.
    last_hit: bool,
    counter: u32,
}

impl Controller {
    fn new() -> Self {
        Self {
            state: OfdmSyncState::Search,
            t: 0,
            search_from: 0,
            candidate: None,
            block_end: 0,
            capture: None,
            window_at: 0,
            event: None,
            guard_run: None,
            sum: (0.0, 0.0),
            sum_valid: false,
            fraction: 0.0,
            cfo_hz: 0.0,
            ppm: 0.0,
            quality: 0.0,
            previous_at: None,
            misses: 0,
            last_hit: false,
            counter: 0,
        }
    }
}

impl<S: Storage> core::fmt::Debug for OfdmSyncBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("OfdmSyncBlock")
            .field("geometry", &self.geometry)
            .field("tuning", &self.tuning)
            .field("controller", &self.ctl)
            .finish_non_exhaustive()
    }
}

/// `|z|^2` in `f64`.
fn norm2(re: f64, im: f64) -> f64 {
    re * re + im * im
}

impl<S: Storage> OfdmSyncBlock<S> {
    /// Creates the block for an input at `rate_in`; the frame is copied.
    ///
    /// # Errors
    /// As [`OfdmSyncConfig::validate`]; as [`ResampleBlock::new`] for a rate that is not a whole
    /// number of Hz; `Storage` if the storage is too small.
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporary of every `?` separately; the real frame is small"
    )]
    pub fn new(config: &OfdmSyncConfig<'_>, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate()?;
        let n = config.fft_size;
        let g = config.guard_len;
        let geometry = Geometry {
            n,
            g,
            ts: config.symbol_len() as u64,
            null: config.null_len() as u64,
            symbols: config.symbols() as u64,
            frame: config.frame_len() as u64,
            spacing: hz(rate_in) / n as f64,
        };
        let resample = ResampleBlock::new(&OfdmSyncConfig::resample(rate_in), rate_in, storage)?;
        let rotated = storage.alloc::<C32>(OFDM_SYNC_CHUNK)?;
        let plan = FftPlan::new(n, storage.alloc::<C32>(n / 2)?)?;
        let mut reference = storage.alloc::<C32>(n)?;
        let mut differential = storage.alloc::<C32>(n)?;
        let mut differential_energy = 0.0;
        for (l, (r, d)) in reference
            .as_mut()
            .iter_mut()
            .zip(differential.as_mut())
            .enumerate()
        {
            let p = *config.reference.get(l).ok_or(internal())?;
            let next = *config.reference.get((l + 1) % n).ok_or(internal())?;
            *r = p.conj();
            // conj(P[l + 1] conj(P[l])) = conj(P[l + 1]) P[l].
            *d = next.conj() * p;
            differential_energy += f64::from(d.norm_sqr());
        }
        let window = storage.alloc::<C32>(n)?;
        let work = storage.alloc::<C32>(2 * n)?;
        let previous = storage.alloc::<C32>(n)?;
        let power = storage.alloc::<f32>(n)?;
        let guard = storage.alloc::<C32>(g)?;
        let copy = storage.alloc::<C32>(g)?;
        let search = if geometry.null > 0 {
            let null = geometry.null as usize;
            let long = null + config.symbol_len();
            Search::Null {
                power: storage.alloc::<f32>(OFDM_SYNC_CHUNK)?,
                short: MovingSumState::new(null, MovingSumOutput::Sum, 1, storage.alloc(null)?)?,
                long: MovingSumState::new(long, MovingSumOutput::Sum, 1, storage.alloc(long)?)?,
                short_out: storage.alloc::<f32>(OFDM_SYNC_CHUNK)?,
                long_out: storage.alloc::<f32>(OFDM_SYNC_CHUNK)?,
            }
        } else {
            Search::Guard {
                products: DifferentialState::new(n, 1, storage.alloc::<C32>(n)?)?,
                corr: MovingSumState::new(g, MovingSumOutput::Sum, 1, storage.alloc(g)?)?,
                energy: MovingSumState::new(g, MovingSumOutput::Sum, 1, storage.alloc(g)?)?,
                prod_out: storage.alloc::<C32>(OFDM_SYNC_CHUNK)?,
                corr_out: storage.alloc::<C32>(OFDM_SYNC_CHUNK)?,
                power: storage.alloc::<f32>(OFDM_SYNC_CHUNK)?,
                energy_out: storage.alloc::<f32>(OFDM_SYNC_CHUNK)?,
            }
        };
        Ok(Self {
            config: OfdmSyncConfig {
                frame: &[],
                reference: &[],
                ..*config
            },
            geometry,
            tuning: config.tuning(),
            rate: rate_in,
            nco: Nco::new(0.0, rate_in)?,
            resample,
            rotated,
            rotated_at: 0,
            rotated_len: 0,
            plan,
            reference,
            differential,
            differential_energy,
            window,
            work,
            previous,
            power,
            guard,
            copy,
            search,
            ctl: Controller::new(),
            packets: 0,
        })
    }

    /// Bytes of storage that [`OfdmSyncBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// As [`OfdmSyncBlock::new`].
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporary of every `?` separately; the real frame is small"
    )]
    pub fn storage_bytes(config: &OfdmSyncConfig<'_>, rate_in: Rate) -> Result<usize> {
        config.validate()?;
        let n = config.fft_size;
        let g = config.guard_len;
        let mut plan = Plan::default();
        plan.add::<u8>(ResampleBlock::<C32, S>::storage_bytes(
            &OfdmSyncConfig::resample(rate_in),
            rate_in,
        )?)?;
        plan.add::<C32>(OFDM_SYNC_CHUNK)?;
        plan.add::<C32>(n / 2)?;
        for len in [n, n, n, 2 * n, n] {
            plan.add::<C32>(len)?;
        }
        plan.add::<f32>(n)?;
        plan.add::<C32>(g)?;
        plan.add::<C32>(g)?;
        let null = config.null_len();
        if null > 0 {
            plan.add::<f32>(OFDM_SYNC_CHUNK)?;
            plan.add::<f32>(null)?;
            plan.add::<f32>(null + config.symbol_len())?;
            plan.add::<f32>(OFDM_SYNC_CHUNK)?;
            plan.add::<f32>(OFDM_SYNC_CHUNK)?;
        } else {
            plan.add::<C32>(n)?;
            plan.add::<C32>(g)?;
            plan.add::<f32>(g)?;
            plan.add::<C32>(OFDM_SYNC_CHUNK)?;
            plan.add::<C32>(OFDM_SYNC_CHUNK)?;
            plan.add::<f32>(OFDM_SYNC_CHUNK)?;
            plan.add::<f32>(OFDM_SYNC_CHUNK)?;
        }
        Ok(plan.bytes())
    }

    /// The output rate, the input rate.
    ///
    /// # Errors
    /// As [`OfdmSyncConfig::validate`].
    pub fn rate_out(config: &OfdmSyncConfig<'_>, rate_in: Rate) -> Result<Rate> {
        config.validate()?;
        Ok(rate_in)
    }

    /// The state of the controller.
    pub fn state(&self) -> OfdmSyncState {
        self.ctl.state
    }

    /// The estimated carrier frequency offset in Hz.
    pub fn cfo_hz(&self) -> f64 {
        self.ctl.cfo_hz
    }

    /// The estimated sample-clock error in ppm, the `ppm` of the resampler.
    pub fn clock_ppm(&self) -> f64 {
        self.ctl.ppm
    }

    /// The quality of the last reference correlation, 0 to 1.
    pub fn quality(&self) -> f64 {
        self.ctl.quality
    }

    /// The samples written to `out` since the construction or the last reset.
    pub fn position(&self) -> u64 {
        self.ctl.t
    }

    /// The samples of `out` up to the next sample at which the controller acts.
    fn until_event(&self) -> u64 {
        self.ctl
            .event
            .map_or(u64::MAX, |(at, _)| at.saturating_sub(self.ctl.t))
    }

    /// Produces up to `want` samples into `out` from `input`; returns the input consumed and the
    /// samples written.
    fn produce(&mut self, input: &[C32], out: &mut [C32]) -> Result<(usize, usize)> {
        let mut consumed = 0;
        if self.rotated_at == self.rotated_len {
            let need = self
                .resample
                .input_for(out.len())
                .ok_or(internal())?
                .min(self.rotated.as_ref().len() as u64) as usize;
            let take = need.min(input.len());
            let src = head(input, take)?;
            let dst = head_mut(self.rotated.as_mut(), take)?;
            Sdrk.rotate(&mut self.nco, src, dst)?;
            self.rotated_at = 0;
            self.rotated_len = take;
            consumed = take;
        }
        let pending = self
            .rotated
            .as_ref()
            .get(self.rotated_at..self.rotated_len)
            .ok_or(internal())?;
        let p = self.resample.process(pending, out)?;
        self.rotated_at += p.consumed;
        Ok((consumed, p.produced))
    }

    /// Sets the frequency of the rotation to the negative of the estimate.
    fn steer_frequency(&mut self) -> Result<()> {
        let half = hz(self.rate) / 2.0;
        let limit = half * (1.0 - 1e-9);
        self.ctl.cfo_hz = self.ctl.cfo_hz.clamp(-limit, limit);
        self.nco.set_frequency(-self.ctl.cfo_hz, self.rate)?;
        Ok(())
    }

    /// Sets the `ppm` of the resampler to the estimate.
    fn steer_clock(&mut self) -> Result<()> {
        self.ctl.ppm = self.ctl.ppm.clamp(-1000.0, 1000.0);
        self.resample
            .set_param("ppm", ParamValue::F64(self.ctl.ppm))
    }

    /// The search from the current sample on: the detectors start from zero, the frequency and
    /// the clock from their nominal values.
    fn start_search(&mut self) -> Result<()> {
        let ctl = &mut self.ctl;
        ctl.state = OfdmSyncState::Search;
        ctl.search_from = ctl.t;
        ctl.candidate = None;
        ctl.block_end = 0;
        ctl.capture = None;
        ctl.event = None;
        ctl.guard_run = None;
        ctl.sum = (0.0, 0.0);
        ctl.sum_valid = false;
        ctl.previous_at = None;
        ctl.misses = 0;
        ctl.cfo_hz = 0.0;
        ctl.ppm = 0.0;
        match &mut self.search {
            Search::Null { short, long, .. } => {
                short.reset();
                long.reset();
            }
            Search::Guard {
                products,
                corr,
                energy,
                ..
            } => {
                products.reset();
                corr.reset();
                energy.reset();
            }
        }
        self.steer_frequency()?;
        self.steer_clock()
    }

    /// Reads a chunk of `out` that starts at the sample `t0`.
    fn observe(&mut self, chunk: &[C32], t0: u64) -> Result<()> {
        if self.ctl.state == OfdmSyncState::Search {
            self.search_chunk(chunk, t0)?;
        }
        if let Some(w) = self.ctl.capture
            && w.copy(chunk, t0, self.window.as_mut(), false)?
        {
            self.ctl.capture = None;
        }
        if let Some(run) = self.ctl.guard_run {
            self.guard_chunk(run, chunk, t0)?;
        }
        Ok(())
    }

    /// The guard run in `chunk`.
    fn guard_chunk(&mut self, mut run: GuardRun, chunk: &[C32], t0: u64) -> Result<()> {
        let (n, g) = (self.geometry.n as u64, self.geometry.g);
        let end = t0 + chunk.len() as u64;
        // A chunk may hold the end of one symbol and the guard interval of the next.
        loop {
            let guard = Window {
                start: run.start,
                len: g,
            };
            let copy = Window {
                start: run.start + n,
                len: g,
            };
            guard.copy(chunk, t0, self.guard.as_mut(), true)?;
            if !copy.copy(chunk, t0, self.copy.as_mut(), false)? {
                self.ctl.guard_run = Some(run);
                return Ok(());
            }
            let c = Sdrk.dot_complex(self.copy.as_ref(), self.guard.as_ref())?;
            self.ctl.sum.0 += f64::from(c.re);
            self.ctl.sum.1 += f64::from(c.im);
            run.left -= 1;
            run.start += self.geometry.ts;
            if run.left == 0 {
                self.ctl.guard_run = None;
                self.ctl.sum_valid = true;
                return Ok(());
            }
            if run.start >= end {
                self.ctl.guard_run = Some(run);
                return Ok(());
            }
        }
    }

    /// The fractional offset of the summed guard correlation, in carriers; 0 for a sum that is
    /// not finite (a NaN or an infinity in the input).
    fn fraction(&self) -> f64 {
        let f = libm::atan2(self.ctl.sum.1, self.ctl.sum.0) / core::f64::consts::TAU;
        if f.is_finite() { f } else { 0.0 }
    }

    fn schedule_window(&mut self, start: u64, event: Event) {
        let w = Window {
            start,
            len: self.geometry.n,
        };
        self.ctl.capture = Some(w);
        self.ctl.window_at = start;
        self.ctl.event = Some((w.end(), event));
    }

    /// The detectors of the search over a chunk of `out` from the sample `t0` on.
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporary of every `?` separately; the real frame is small"
    )]
    fn search_chunk(&mut self, chunk: &[C32], t0: u64) -> Result<()> {
        let (geometry, tuning) = (self.geometry, self.tuning);
        let found = match &mut self.search {
            Search::Null {
                power,
                short,
                long,
                short_out,
                long_out,
            } => {
                let len = chunk.len();
                let power = head_mut(power.as_mut(), len)?;
                Sdrk.mag_sq(chunk, power)?;
                let inside = head_mut(short_out.as_mut(), len)?;
                Sdrk.moving_sum(short, power, inside)?;
                let both = head_mut(long_out.as_mut(), len)?;
                Sdrk.moving_sum(long, power, both)?;
                null_search(&mut self.ctl, geometry, tuning, inside, both, t0)
            }
            Search::Guard {
                products,
                corr,
                energy,
                prod_out,
                corr_out,
                power,
                energy_out,
            } => {
                let len = chunk.len();
                let lagged = head_mut(prod_out.as_mut(), len)?;
                Sdrk.differential_detect(products, chunk, lagged)?;
                let sums = head_mut(corr_out.as_mut(), len)?;
                Sdrk.moving_sum(corr, lagged, sums)?;
                let power = head_mut(power.as_mut(), len)?;
                Sdrk.mag_sq(chunk, power)?;
                let energies = head_mut(energy_out.as_mut(), len)?;
                Sdrk.moving_sum(energy, power, energies)?;
                guard_search(&mut self.ctl, geometry, tuning, sums, energies, t0)
            }
        };
        match (found, geometry.null) {
            (Some((end, at)), 0) => self.found_symbol(end, at),
            (Some((end, _)), _) => self.found_null(end),
            (None, _) => {}
        }
        Ok(())
    }

    /// The null symbol ends at the sample `end`: the window of the first kept symbol behind it,
    /// and the guard run over the symbols of the frame but the first and the last one.
    fn found_null(&mut self, end: u64) {
        let g = self.geometry;
        let first = end + 1;
        self.ctl.state = OfdmSyncState::Fractional;
        self.ctl.candidate = None;
        self.ctl.sum = (0.0, 0.0);
        self.ctl.sum_valid = false;
        self.schedule_window(
            first + (g.g - self.tuning.guard_margin) as u64,
            Event::Acquire,
        );
        self.ctl.guard_run = Some(GuardRun {
            start: first + g.ts,
            left: g.symbols - 2,
        });
        // The acquisition waits for the guard run, which ends a symbol before the next frame.
        self.ctl.event = Some((first + (g.symbols - 1) * g.ts, Event::Acquire));
    }

    /// The guard correlation peaks at the sample `end`, the last one of a symbol, found at the
    /// sample `at`: the guard run over a frame of symbols from the first one that begins behind
    /// `at`, and the event at its end.
    fn found_symbol(&mut self, end: u64, at: u64) {
        let g = self.geometry;
        let next = end + 1;
        let start = next + at.saturating_sub(next).div_ceil(g.ts) * g.ts;
        self.ctl.state = OfdmSyncState::Fractional;
        self.ctl.candidate = None;
        self.ctl.sum = (0.0, 0.0);
        self.ctl.sum_valid = false;
        self.ctl.guard_run = Some(GuardRun {
            start,
            left: g.symbols - 1,
        });
        self.ctl.event = Some((start + (g.symbols - 1) * g.ts, Event::Guard));
    }

    /// Carries out the event at the current sample; a packet goes to the first of `frames`.
    fn run_event(&mut self, event: Event, frames: &mut [Packet]) -> Result<()> {
        self.ctl.event = None;
        if event == Event::Guard {
            let g = self.geometry;
            self.ctl.fraction = self.fraction();
            self.ctl.state = OfdmSyncState::Integer;
            let start = self.ctl.t + (g.g - self.tuning.guard_margin) as u64;
            self.schedule_window(
                start,
                Event::Hunt {
                    left: g.symbols - 1,
                },
            );
            return Ok(());
        }
        let acquire = match event {
            Event::Acquire => Some(self.fraction()),
            Event::Hunt { .. } => Some(self.ctl.fraction),
            Event::Reference | Event::Guard => None,
        };
        let found = self.analyse(acquire)?;
        match (event, found) {
            (_, Some(found)) => self.update(acquire, found, frames),
            (Event::Hunt { left }, None) if left > 0 => {
                let start = self.ctl.window_at + self.geometry.ts;
                self.schedule_window(start, Event::Hunt { left: left - 1 });
                Ok(())
            }
            (Event::Reference, None) => self.miss(frames),
            (_, None) => self.start_search(),
        }
    }

    /// Analyses the captured window: with `acquire` its fractional offset in carriers is taken out
    /// first. `None` if the peak of the reference correlation is less than `lock_ratio_db` above
    /// its mean over the shifts.
    fn analyse(&mut self, acquire: Option<f64>) -> Result<Option<Found>> {
        let n = self.geometry.n;
        if let Some(fraction) = acquire.filter(|f| *f != 0.0) {
            let mut nco = Nco::new(-fraction * self.geometry.spacing, self.rate)?;
            let work = head_mut(self.work.as_mut(), n)?;
            work.copy_from_slice(self.window.as_ref());
            Sdrk.rotate(&mut nco, work, self.window.as_mut())?;
        }
        Sdrk.fft(
            &self.plan,
            self.window.as_mut(),
            Direction::Forward,
            Scaling::Default,
        )?;
        let (shift, quality, ratio) = self.integer_search()?;
        self.ctl.quality = quality;
        if ratio.is_nan() || ratio < self.tuning.lock_ratio {
            return Ok(None);
        }
        let drift = self.channel(shift)?;
        let first = self.first_path()?;
        Ok(Some(Found {
            shift,
            first,
            drift,
        }))
    }

    /// The integer offset of the carriers of the window, the quality of its correlation and the
    /// ratio of its peak to its mean over the shifts: the differential products of the
    /// neighbouring carriers, twice in a row in `work`, against those of the reference, shifted by
    /// every offset up to `max_integer_offset`.
    fn integer_search(&mut self) -> Result<(i64, f64, f64)> {
        let n = self.geometry.n;
        let window = self.window.as_ref();
        let (work, second) = self.work.as_mut().split_at_mut(n);
        let second = head_mut(second, n)?;
        let mut energy = 0.0;
        // Lane l + 1 against lane l; the last lane against lane 0 behind the loop.
        for (d, (x, next)) in work
            .iter_mut()
            .zip(window.iter().zip(window.iter().skip(1)))
        {
            *d = *next * x.conj();
            energy += f64::from(d.norm_sqr());
        }
        let (Some(&first), Some(&last), Some(d)) = (window.first(), window.last(), work.last_mut())
        else {
            return Err(internal());
        };
        *d = first * last.conj();
        energy += f64::from(d.norm_sqr());
        second.copy_from_slice(work);
        let products = self.work.as_ref();
        let limit = self.tuning.max_integer_offset as i64;
        let (mut shift, mut best, mut sum) = (0i64, -1.0f64, 0.0f64);
        for m in -limit..=limit {
            let at = m.rem_euclid(n as i64) as usize;
            let lanes = products.get(at..at + n).ok_or(internal())?;
            let c = Sdrk.dot_complex(lanes, self.differential.as_ref())?;
            let power = norm2(f64::from(c.re), f64::from(c.im));
            sum += libm::sqrt(power);
            if power > best {
                (shift, best) = (m, power);
            }
        }
        let norm = energy * self.differential_energy;
        let quality = if norm > 0.0 {
            libm::sqrt(best / norm).min(1.0)
        } else {
            0.0
        };
        let mean = sum / (2 * limit + 1) as f64;
        let ratio = if mean > 0.0 {
            libm::sqrt(best) / mean
        } else {
            0.0
        };
        Ok((shift, quality, ratio))
    }

    /// The channel estimate of the window (its carrier `l + shift` against the reference carrier
    /// `l`) into `window`, its conjugate into `previous`; the relative error of the frame period
    /// since the last reference symbol from the slope of the phase of `H conj(H_prev)`.
    fn channel(&mut self, shift: i64) -> Result<Option<f64>> {
        let n = self.geometry.n;
        let at = shift.rem_euclid(n as i64) as usize;
        let (work, rest) = self.work.as_mut().split_at_mut(n);
        let window = self.window.as_mut();
        let (low, high) = window.split_at(at);
        head_mut(work, n - at)?.copy_from_slice(high);
        tail_mut(work, n - at)?.copy_from_slice(low);
        Sdrk.mul(work, self.reference.as_ref(), window)?;
        let mut drift = None;
        if let Some(previous_at) = self.ctl.previous_at {
            let a = head_mut(rest, n)?;
            Sdrk.mul(window, self.previous.as_ref(), a)?;
            let (mut re, mut im) = (0.0f64, 0.0f64);
            let mut add = |x: C32, next: C32| {
                let z = next * x.conj();
                re += f64::from(z.re);
                im += f64::from(z.im);
            };
            // The neighbours in the order of the lanes: carrier n/2 - 1 and the carrier -n/2
            // behind it are none, the last lane (carrier -1) and lane 0 are.
            let (low, high) = a.split_at(n / 2);
            for (x, next) in low.iter().zip(low.iter().skip(1)) {
                add(*x, *next);
            }
            for (x, next) in high.iter().zip(high.iter().skip(1)) {
                add(*x, *next);
            }
            let (Some(&first), Some(&last)) = (a.first(), a.last()) else {
                return Err(internal());
            };
            add(last, first);
            let delta = libm::atan2(im, re) / core::f64::consts::TAU * n as f64;
            let spacing = self.ctl.window_at.saturating_sub(previous_at) as f64;
            let frame = self.geometry.frame as f64;
            let nominal = libm::round(spacing / frame).max(1.0) * frame;
            drift = Some((spacing - delta - nominal) / nominal).filter(|d| d.is_finite());
        }
        for (p, h) in self.previous.as_mut().iter_mut().zip(window.iter()) {
            *p = h.conj();
        }
        Ok(drift)
    }

    /// The lag of the first path of the impulse response of the channel in `window`, at most
    /// `guard_len` samples before the strongest one.
    fn first_path(&mut self) -> Result<i64> {
        let n = self.geometry.n;
        let window = self.window.as_mut();
        Sdrk.fft(&self.plan, window, Direction::Inverse, Scaling::Default)?;
        let power = self.power.as_mut();
        Sdrk.mag_sq(window, power)?;
        let (mut peak, mut strongest) = (0usize, -1.0f32);
        for (i, &p) in power.iter().enumerate() {
            if p > strongest {
                (peak, strongest) = (i, p);
            }
        }
        let peak = if peak < n / 2 {
            peak as i64
        } else {
            peak as i64 - n as i64
        };
        // A path is a local maximum of the power: the samples on the flank of a path (the
        // carriers fill only part of the band, so a path is wider than a sample) are not paths.
        let threshold = strongest * self.tuning.path_threshold;
        let at = |d: i64| power.get(d.rem_euclid(n as i64) as usize).copied();
        for d in (peak - self.geometry.g as i64)..peak {
            let p = at(d).ok_or(internal())?;
            if p >= threshold && p >= at(d + 1).ok_or(internal())? {
                return Ok(d);
            }
        }
        Ok(peak)
    }

    /// The reference symbol was found: the estimates, the next window, the guard run over the
    /// frame and the packet of the next frame.
    fn update(&mut self, acquire: Option<f64>, found: Found, frames: &mut [Packet]) -> Result<()> {
        let g = self.geometry;
        let spacing = g.spacing;
        // The first path of the reference symbol starts its useful part at `window_at + first`; a
        // guard interval before the first sample of the stream is no symbol.
        let Some(useful) = (self.ctl.window_at)
            .checked_add_signed(found.first)
            .filter(|u| *u >= g.g as u64)
        else {
            return self.miss(frames);
        };
        if let Some(fraction) = acquire {
            self.ctl.cfo_hz = (fraction + found.shift as f64) * spacing;
            self.ctl.state = OfdmSyncState::FineTiming;
        } else {
            let fraction = if self.ctl.sum_valid && self.ctl.last_hit {
                self.fraction()
            } else {
                0.0
            };
            self.ctl.cfo_hz +=
                self.tuning.freq_loop_gain * (fraction + found.shift as f64) * spacing;
            if let Some(drift) = found.drift {
                let gain = if self.ctl.state == OfdmSyncState::Tracking {
                    self.tuning.clock_loop_gain
                } else {
                    1.0
                };
                self.ctl.ppm -= gain * drift * 1e6;
                self.ctl.state = OfdmSyncState::Tracking;
            }
        }
        self.steer_frequency()?;
        self.steer_clock()?;
        self.ctl.misses = 0;
        self.ctl.last_hit = true;
        self.ctl.previous_at = Some(self.ctl.window_at);
        self.next_frame(useful, frames)
    }

    /// A frame without its reference symbol: the timing goes on, the estimates stay.
    fn miss(&mut self, frames: &mut [Packet]) -> Result<()> {
        self.ctl.misses += 1;
        self.ctl.last_hit = false;
        if self.ctl.misses >= self.tuning.max_misses {
            return self.start_search();
        }
        let useful = self.ctl.window_at + self.tuning.guard_margin as u64;
        self.next_frame(useful, frames)
    }

    /// The reference symbol of this frame has its useful part from `useful` on: the guard run over
    /// the rest of the frame, the window of the next reference symbol and its packet.
    fn next_frame(&mut self, useful: u64, frames: &mut [Packet]) -> Result<()> {
        let g = self.geometry;
        let t = self.ctl.t;
        let start = useful.checked_sub(g.g as u64).ok_or(internal())?;
        // The symbols whose guard interval has not begun.
        let first = (1..g.symbols).find(|s| start + s * g.ts >= t);
        self.ctl.sum = (0.0, 0.0);
        self.ctl.sum_valid = false;
        self.ctl.guard_run = first.map(|s| GuardRun {
            start: start + s * g.ts,
            left: g.symbols - s,
        });
        let next = useful + g.frame - self.tuning.guard_margin as u64;
        self.schedule_window(next, Event::Reference);
        let frame = OfdmSyncFrame {
            index: next,
            cfo_hz: self.ctl.cfo_hz as f32,
            clock_ppm: self.ctl.ppm as f32,
            quality: self.ctl.quality as f32,
            state: self.ctl.state,
            counter: self.ctl.counter,
            window_offset: -(self.tuning.guard_margin.min(i16::MAX as usize) as i16),
        };
        self.ctl.counter = self.ctl.counter.wrapping_add(1);
        let slot = frames.first_mut().ok_or(internal())?;
        *slot = frame.packet()?;
        self.packets += 1;
        Ok(())
    }
}

/// The null detector over the sums of the power over the null length (`inside`) and over the
/// null length and the symbol before it (`both`) from the sample `t0` on: the last sample of the
/// null symbol and the sample at which it is confirmed.
fn null_search(
    ctl: &mut Controller,
    geometry: Geometry,
    tuning: Tuning,
    inside: &[f32],
    both: &[f32],
    t0: u64,
) -> Option<(u64, u64)> {
    let ready = ctl.search_from + geometry.null + geometry.ts - 1;
    let confirm = (geometry.g as u64 / 4).max(1);
    let (null, ts) = (geometry.null as f32, geometry.ts as f32);
    for (i, (&a, &b)) in inside.iter().zip(both).enumerate() {
        let t = t0 + i as u64;
        if t < ready {
            continue;
        }
        let before = (b - a) / ts;
        let mean = a / null;
        if before > 0.0 && mean < tuning.null_ratio * before {
            let ratio = mean / before;
            if ctl.candidate.is_none_or(|c| ratio < c.value) {
                ctl.candidate = Some(Candidate {
                    at: t,
                    value: ratio,
                });
            }
        }
        if let Some(c) = ctl.candidate
            && t >= c.at + confirm
        {
            return Some((c.at, t + 1));
        }
    }
    None
}

/// The guard detector over the guard correlation (`sums`) and the energy over the guard length
/// (`energies`) from the sample `t0` on: per block of a symbol length its largest normalised
/// magnitude; the last sample of the symbol whose value reaches `guard_threshold` and the sample
/// after the block.
fn guard_search(
    ctl: &mut Controller,
    geometry: Geometry,
    tuning: Tuning,
    sums: &[C32],
    energies: &[f32],
    t0: u64,
) -> Option<(u64, u64)> {
    let ready = ctl.search_from + (geometry.n + geometry.g) as u64 - 1;
    if ctl.block_end == 0 {
        ctl.block_end = ready + geometry.ts;
    }
    let threshold = tuning.guard_threshold * tuning.guard_threshold;
    for (i, (c, &e)) in sums.iter().zip(energies).enumerate() {
        let t = t0 + i as u64;
        if t < ready {
            continue;
        }
        let metric = c.norm_sqr() / (e * e);
        if e > 0.0 && metric.is_finite() && ctl.candidate.is_none_or(|b| metric > b.value) {
            ctl.candidate = Some(Candidate {
                at: t,
                value: metric,
            });
        }
        if t + 1 == ctl.block_end {
            match ctl.candidate.take() {
                Some(b) if b.value >= threshold => return Some((b.at, t + 1)),
                _ => ctl.block_end += geometry.ts,
            }
        }
    }
    None
}

/// What the analysis of a reference symbol found.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Found {
    /// The integer offset in carriers.
    shift: i64,
    /// The lag of the first path against the start of the window.
    first: i64,
    /// The relative error of the frame period since the last reference symbol.
    drift: Option<f64>,
}

impl<S: Storage> Block for OfdmSyncBlock<S> {
    type In = C32;
    type Out = Clocked<C32, Packets>;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: (&mut [C32], &mut [Packet])) -> Result<Progress> {
        self.packets = 0;
        let (out, frames) = output;
        let (mut consumed, mut produced) = (0usize, 0usize);
        loop {
            let until = self.until_event();
            if until == 0 {
                let Some((_, event)) = self.ctl.event else {
                    return Err(internal());
                };
                let room = tail_mut(frames, self.packets)?;
                // Every event but the end of a guard run may send a packet.
                if room.is_empty() && event != Event::Guard {
                    break;
                }
                self.run_event(event, room)?;
                continue;
            }
            // Without a pending event (the search) a chunk ends within a symbol: a detection sets
            // its event at least two symbols less a quarter guard interval later (a frame has at
            // least three kept symbols), so the event never lies inside the chunk that found it.
            let limit = if self.ctl.event.is_none() {
                OFDM_SYNC_CHUNK.min(self.geometry.ts as usize)
            } else {
                OFDM_SYNC_CHUNK
            };
            let want = (out.len() - produced)
                .min(limit)
                .min(usize::try_from(until).unwrap_or(usize::MAX));
            if want == 0 {
                break;
            }
            let dst = out.get_mut(produced..produced + want).ok_or(internal())?;
            let (c, p) = self.produce(tail(input, consumed)?, dst)?;
            consumed += c;
            if p > 0 {
                let chunk = out.get(produced..produced + p).ok_or(internal())?;
                let t0 = self.ctl.t;
                self.ctl.t += p as u64;
                self.observe(chunk, t0)?;
                produced += p;
            } else if c == 0 {
                break;
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: sdrk_kernels::Ratio::ONE,
            kind: RatioKind::Variable,
            delay: self.resample.timing().delay,
        }
    }

    fn reset(&mut self) {
        self.nco.reset();
        self.resample.reset();
        self.rotated_at = 0;
        self.rotated_len = 0;
        self.ctl = Controller::new();
        self.packets = 0;
        // Only a frequency or a ppm beyond their limits fails, and both are 0 here.
        let _ = self.start_search();
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        let mut config = self.config;
        config.set(name, value)?;
        let size = OfdmSyncConfig {
            fft_size: self.geometry.n,
            guard_len: self.geometry.g,
            ..config
        };
        size.check_limits(config.max_integer_offset, config.guard_margin)?;
        self.config = config;
        self.tuning = config.tuning();
        Ok(())
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }

    fn min_input(&self) -> usize {
        self.resample.min_input()
    }

    fn map_index(&self, rel_in: u64) -> u64 {
        self.resample.map_index(rel_in)
    }

    fn produced_packets(&self) -> usize {
        self.packets
    }

    /// `cfo_hz`, `clock_ppm`, `quality` and `state` (1 to 5).
    fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        match index {
            0 => Some(("cfo_hz", self.ctl.cfo_hz)),
            1 => Some(("clock_ppm", self.ctl.ppm)),
            2 => Some(("quality", self.ctl.quality)),
            3 => Some(("state", f64::from(self.ctl.state.number()))),
            _ => None,
        }
    }
}
