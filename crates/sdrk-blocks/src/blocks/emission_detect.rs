//! `emission_detect`: the emissions of spectrum frames, found by a CFAR against the noise floor
//! of `noise_floor`, with their centre, widths, SNR and ripple as JSON records.

use core::fmt::Write as _;

use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::noise_floor::{
    BIAS, Floor, NoiseFloorConfig, OCCUPIED_DB, SEGMENT_BINS, TIME_FRAMES, TIME_QUANTILE,
    check_f64, floor_details, select_finite,
};
use super::{FRAME_FFT_SIZE, check_count};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Frame, FrameIn, Packets};
use crate::storage::{Plan, Storage};

/// Largest `max_emissions`.
pub const EMISSION_DETECT_MAX_EMISSIONS: usize = 64;

/// Smallest rate of the frames, in Hz: below it the frequencies of a record would need more
/// decimals than a packet holds.
const MIN_RATE_HZ: f64 = 1.0;

/// The figures kept per emission: `P`, the first bin, then the figures of the record.
const W: usize = 14;

/// Description of the `emission_detect` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "emission_detect",
    summary: "Finds the emissions of spectrum frames (CFAR against the noise floor) and reports their centre, widths and SNR.",
    details: concat!(
        "Reads frames of fft_size dB values in the order of spectrum (DC at fft_size / 2) and \
        writes per frame a summary record and one record per reported emission, strongest \
        first, as JSON text packets with the index of the first sample of the frame. The \
        floor n[k] is that of noise_floor with the same parameters, bit for bit. ",
        floor_details!(),
        " A bin is detected where x - n >= threshold_db; runs of detected bins whose gap is at \
        most merge_bins are joined (the gap included), and a joined run of at least min_bins \
        bins is an emission. The bins between two emissions are split in the middle, and \
        every search of an emission stays in its share. The extent of an emission grows from \
        its run while the bins hold at least the floor. Records: summary {count, detected, \
        level_db, bins, rate_hz, averaged, no_value_bins}; emission {rank, center_hz (midpoint \
        of the -6 dB edges), peak_hz (parabola over three bins), centroid_hz, peak_db, \
        floor_db, snr_db (over the extent), bw3_hz, bw6_hz, bw10_hz, bw20_hz (first crossing \
        below the peak, linear in dB), bw99_hz (99 % of the power over the extent), \
        ripple_db (max - min over the middle half of the -10 dB band)}. Frequencies are in Hz \
        relative to the centre of the capture, (bin - fft_size / 2) * rate / fft_size, \
        rounded to 0.01 bin or finer; dB to 0.1. A figure that is not valid is null: snr_db \
        below 3 dB, a width whose edges are not both found in the share or lie less than \
        10 dB above the floor, center_hz without bw6_hz, centroid_hz below 10 dB SNR, \
        bw99_hz below 20 dB SNR or where the extent reached the share, ripple_db without \
        bw10_hz or with fewer than 3 bins. The emissions are ranked by their power over the \
        floor, and only max_emissions are reported (count; detected counts all). level_db is \
        the level_quantile quantile of the floor of the frame, for the level range of a \
        display. The records of a frame stay in the storage until all are written, so any \
        packet buffer works. Pitfall: the widths of a noise-like emission spread as its bins \
        do; average enough windows (averaging of spectrum) for stable widths. The rate of the \
        frames is 1 Hz to 2^32 Hz. Storage: 16 fft_size bytes, 4 bytes per segment and 112 \
        bytes per reported emission (18 KiB at the defaults)."
    ),
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Frame {
            len_param: "fft_size",
        }],
        description: "Spectrum frames of fft_size dB values, as spectrum writes them.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "Per frame a summary record, then one record per reported emission.",
    }],
    params: &[
        FRAME_FFT_SIZE,
        TIME_QUANTILE,
        TIME_FRAMES,
        SEGMENT_BINS,
        OCCUPIED_DB,
        BIAS,
        ParamDesc {
            name: "threshold_db",
            unit: Unit::Decibel,
            kind: ParamKind::F64 {
                min: 0.5,
                max: 100.0,
                default: Some(10.0),
            },
            typical: "10",
            mutability: Mutability::Runtime,
            description: "CFAR threshold above the floor, 0.5 to 100 dB.",
        },
        ParamDesc {
            name: "min_bins",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: 65_536,
                default: Some(3),
            },
            typical: "3: a noise peak of a Hann spectrum often spans two bins",
            mutability: Mutability::Runtime,
            description: "Smallest emission in bins, gaps included, 1 to 65536.",
        },
        ParamDesc {
            name: "merge_bins",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 0,
                max: 65_536,
                default: Some(2),
            },
            typical: "2",
            mutability: Mutability::Runtime,
            description: "Largest gap of undetected bins that joins two runs, 0 to 65536.",
        },
        ParamDesc {
            name: "max_emissions",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: EMISSION_DETECT_MAX_EMISSIONS as i64,
                default: Some(16),
            },
            typical: "16",
            mutability: Mutability::Build,
            description: "Emissions reported per frame, strongest first, 1 to 64.",
        },
        ParamDesc {
            name: "level_quantile",
            unit: Unit::Ratio,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 1.0,
                default: Some(0.25),
            },
            typical: "0.25",
            mutability: Mutability::Runtime,
            description: "Quantile of the floor of a frame that the summary reports as \
                level_db, 0 to 1.",
        },
    ],
    required: &[],
};

/// Configuration of [`EmissionDetectBlock`].
///
/// ```
/// use sdrk_blocks::{EmissionDetectConfig, NoiseFloorConfig};
/// let cfg = EmissionDetectConfig {
///     floor: NoiseFloorConfig { fft_size: 4096, ..NoiseFloorConfig::default() },
///     threshold_db: 12.0,
///     ..EmissionDetectConfig::default()
/// };
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(2_400_000)?).is_ok());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmissionDetectConfig {
    /// The parameters of the floor, those of `noise_floor`.
    pub floor: NoiseFloorConfig,
    /// CFAR threshold above the floor in dB, 0.5 to 100.
    pub threshold_db: f64,
    /// Smallest emission in bins, 1 to 65536.
    pub min_bins: usize,
    /// Largest gap that joins two runs, 0 to 65536.
    pub merge_bins: usize,
    /// Emissions reported per frame, 1 to 64.
    pub max_emissions: usize,
    /// Quantile of the floor for `level_db`, 0 to 1.
    pub level_quantile: f64,
}

impl Default for EmissionDetectConfig {
    fn default() -> Self {
        Self {
            floor: NoiseFloorConfig::default(),
            threshold_db: 10.0,
            min_bins: 3,
            merge_bins: 2,
            max_emissions: 16,
            level_quantile: 0.25,
        }
    }
}

impl EmissionDetectConfig {
    /// Checks the configuration and the rate of the frames (1 Hz to 2^32 Hz).
    pub fn validate(&self, rate_in: Rate) -> Result<()> {
        self.floor.validate(rate_in)?;
        check_f64("threshold_db", self.threshold_db, 0.5, 100.0)?;
        check_count("min_bins", self.min_bins, 1, 65_536)?;
        check_count("merge_bins", self.merge_bins, 0, 65_536)?;
        check_count(
            "max_emissions",
            self.max_emissions,
            1,
            EMISSION_DETECT_MAX_EMISSIONS,
        )?;
        check_f64("level_quantile", self.level_quantile, 0.0, 1.0)?;
        check_f64(
            "rate_hz",
            rate_in.as_f64(),
            MIN_RATE_HZ,
            super::noise_floor::MAX_FRAME_RATE_HZ,
        )
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// ```
    /// use sdrk_blocks::{EmissionDetectConfig, ParamValue};
    /// let mut cfg = EmissionDetectConfig::default();
    /// cfg.set("max_emissions", ParamValue::I64(4))?;
    /// cfg.set("time_frames", ParamValue::I64(32))?;
    /// assert_eq!((cfg.max_emissions, cfg.floor.time_frames), (4, 32));
    /// # Ok::<(), sdrk_blocks::Error>(())
    /// ```
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        self.put(p.name, value)
    }

    /// Writes a checked value.
    fn put(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "threshold_db" => self.threshold_db = value.as_f64()?,
            "min_bins" => self.min_bins = value.as_usize()?,
            "merge_bins" => self.merge_bins = value.as_usize()?,
            "max_emissions" => self.max_emissions = value.as_usize()?,
            "level_quantile" => self.level_quantile = value.as_f64()?,
            _ => return self.floor.put(name, value),
        }
        Ok(())
    }

    /// Current value of a parameter.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "threshold_db" => Ok(ParamValue::F64(self.threshold_db)),
            "min_bins" => Ok(ParamValue::I64(self.min_bins as i64)),
            "merge_bins" => Ok(ParamValue::I64(self.merge_bins as i64)),
            "max_emissions" => Ok(ParamValue::I64(self.max_emissions as i64)),
            "level_quantile" => Ok(ParamValue::F64(self.level_quantile)),
            _ => self.floor.get(name),
        }
    }
}

/// The figures of one reported emission of the last frame, unrounded; `NaN` for a figure that
/// is not valid (written as `null` in the record).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmissionFigures {
    /// The power of the emission over the floor, summed over its extent (linear, in the units
    /// of the frame), by which the emissions are ranked.
    pub power: f64,
    /// The first bin of the run of the emission.
    pub first_bin: usize,
    /// Midpoint of the -6 dB edges in Hz.
    pub center_hz: f64,
    /// Interpolated peak in Hz.
    pub peak_hz: f64,
    /// Power centroid over the extent in Hz.
    pub centroid_hz: f64,
    /// Peak in dB.
    pub peak_db: f64,
    /// Floor at the peak in dB.
    pub floor_db: f64,
    /// SNR over the extent in dB.
    pub snr_db: f64,
    /// Widths at 3, 6, 10 and 20 dB below the peak in Hz.
    pub bw_hz: [f64; 4],
    /// 99 % power width in Hz.
    pub bw99_hz: f64,
    /// Ripple over the middle half of the -10 dB band in dB.
    pub ripple_db: f64,
}

impl EmissionFigures {
    fn from_row(r: &[f64]) -> Self {
        let v = |i: usize| r.get(i).copied().unwrap_or(f64::NAN);
        Self {
            power: v(0),
            first_bin: v(1) as usize,
            center_hz: v(2),
            peak_hz: v(3),
            centroid_hz: v(4),
            peak_db: v(5),
            floor_db: v(6),
            snr_db: v(7),
            bw_hz: [v(8), v(9), v(10), v(11)],
            bw99_hz: v(12),
            ripple_db: v(13),
        }
    }
}

/// The summary of the last frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Summary {
    index: u64,
    count: usize,
    detected: usize,
    level_db: f32,
    averaged: u32,
    no_value: usize,
}

/// The positions of a frame: bins to Hz.
#[derive(Debug, Clone, Copy)]
struct Geo {
    n: usize,
    half: f64,
    bin_hz: f64,
}

impl Geo {
    fn hz(&self, b: f64) -> f64 {
        (b - self.half) * self.bin_hz
    }
}

/// The value of bin `k` of `s`, NaN outside.
fn at(s: &[f32], k: usize) -> f64 {
    s.get(k).map_or(f64::NAN, |&v| f64::from(v))
}

/// A run of bins `[a, b]`.
#[derive(Debug, Clone, Copy)]
struct Run {
    a: usize,
    b: usize,
}

/// The emissions of spectrum frames, by a CFAR against their noise floor.
///
/// ```
/// use sdrk_blocks::{
///     ArenaStorage, Block, EmissionDetectBlock, EmissionDetectConfig, FrameIn, FrameMeta,
///     NoiseFloorConfig, Packet,
/// };
/// use sdrk_kernels::Rate;
/// let cfg = EmissionDetectConfig {
///     floor: NoiseFloorConfig { fft_size: 64, ..NoiseFloorConfig::default() },
///     ..EmissionDetectConfig::default()
/// };
/// let rate = Rate::hz(64_000)?;
/// let bytes = EmissionDetectBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
/// let mut mem = vec![0u8; bytes + 16];
/// let mut arena = ArenaStorage::new(&mut mem);
/// let mut block = EmissionDetectBlock::new(&cfg, rate, &mut arena)?;
/// let mut frame = [-80.0f32; 64];
/// frame[40..43].copy_from_slice(&[-50.0, -40.0, -50.0]);
/// let meta = FrameMeta { first_sample: 4096, averaged: 1, exponent: 0 };
/// let mut out = [Packet::default(); 4];
/// let p = block.process(FrameIn { values: &frame, meta }, &mut out)?;
/// assert_eq!((p.consumed, p.produced), (1, 2));
/// assert!(out[0].data().starts_with(b"{\"count\":1,\"detected\":1,"));
/// assert!(out[1].data().starts_with(b"{\"rank\":1,\"center_hz\":9000,\"peak_hz\":9000,"));
/// assert_eq!(out[1].index, 4096);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct EmissionDetectBlock<S: Storage> {
    config: EmissionDetectConfig,
    floor: Floor<S>,
    /// The floor of the last frame.
    n: S::Buf<f32>,
    /// The kept emissions of the last frame, `W` values each, by rank.
    list: S::Buf<f64>,
    geo: Geo,
    /// Decimals of a frequency in a record.
    decimals: usize,
    rate_hz: f64,
    summary: Summary,
    /// The next packet of the last frame to write; `None` when the frame is done.
    next: Option<usize>,
}

impl<S: Storage> core::fmt::Debug for EmissionDetectBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EmissionDetectBlock")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> EmissionDetectBlock<S> {
    /// Creates the block; the floor, the figures and the scratch come from `storage`.
    pub fn new(config: &EmissionDetectConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        let floor = Floor::new(&config.floor, storage)?;
        let n = storage.alloc::<f32>(config.floor.fft_size)?;
        let list = storage.alloc::<f64>(config.max_emissions * W)?;
        let fs = rate_in.as_f64();
        let len = config.floor.fft_size;
        let d = libm::ceil(libm::log10(100.0 * len as f64 / fs)).max(0.0);
        Ok(Self {
            config: *config,
            floor,
            n,
            list,
            geo: Geo {
                n: len,
                half: (len / 2) as f64,
                bin_hz: fs / len as f64,
            },
            decimals: d as usize,
            rate_hz: fs,
            summary: Summary::default(),
            next: None,
        })
    }

    /// Exact bytes of storage the block needs for an arena that starts at a 16-byte aligned
    /// address.
    pub fn storage_bytes(config: &EmissionDetectConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        Floor::<S>::plan(&config.floor, &mut plan)?;
        plan.add::<f32>(config.floor.fft_size)?;
        plan.add::<f64>(config.max_emissions * W)?;
        Ok(plan.bytes())
    }

    /// The configuration in use.
    pub fn config(&self) -> &EmissionDetectConfig {
        &self.config
    }

    /// The floor of the last frame, `fft_size` values in dB.
    pub fn floor(&self) -> &[f32] {
        self.n.as_ref()
    }

    /// The figures of the emissions reported for the last frame, by rank, unrounded.
    pub fn emissions(&self) -> impl Iterator<Item = EmissionFigures> + '_ {
        self.list
            .as_ref()
            .chunks_exact(W)
            .take(self.summary.count)
            .map(EmissionFigures::from_row)
    }

    /// Runs the floor, the detection and the figures on a frame and keeps them.
    fn analyse(&mut self, x: &[f32], meta: crate::block::FrameMeta) {
        self.floor.update(x, meta.averaged, self.n.as_mut());
        let n = self.n.as_ref();
        let quantile = self.config.level_quantile;
        let level = select_finite(n, self.floor.scratch.as_mut(), |cnt| {
            libm::floor(quantile * (cnt - 1) as f64) as usize
        });
        let (count, detected) = self.scan(x);
        self.summary = Summary {
            index: meta.first_sample,
            count,
            detected,
            level_db: level,
            averaged: meta.averaged.max(1),
            no_value: self.floor.no_value,
        };
    }

    /// Finds the runs of detected bins, joins and keeps them, and measures each emission with
    /// its share (one run of lookahead). Returns the kept count and `J`.
    fn scan(&mut self, x: &[f32]) -> (usize, usize) {
        let (n, list) = (self.n.as_ref(), self.list.as_mut());
        let len = self.geo.n;
        let thr = self.config.threshold_db;
        let (merge, min_bins) = (self.config.merge_bins, self.config.min_bins);
        let max = self.config.max_emissions;
        let mut st = Scan {
            pending: None,
            lo: 0,
            kept: 0,
            detected: 0,
        };
        // A detected bin, in `f64` as the specification compares.
        let hit =
            |v: f32, f: f32| v.is_finite() && f.is_finite() && f64::from(v) - f64::from(f) >= thr;
        let mut cur: Option<Run> = None;
        for (c, (xc, nc)) in x.chunks(SCAN_CHUNK).zip(n.chunks(SCAN_CHUNK)).enumerate() {
            // Most chunks hold no detected bin: a fold without branches skips them.
            if !xc.iter().zip(nc).fold(false, |a, (&v, &f)| a | hit(v, f)) {
                continue;
            }
            for (i, (&v, &f)) in xc.iter().zip(nc).enumerate() {
                if !hit(v, f) {
                    continue;
                }
                let k = c * SCAN_CHUNK + i;
                cur = match cur {
                    Some(r) if k - r.b - 1 <= merge => Some(Run { a: r.a, b: k }),
                    Some(r) => {
                        if r.b - r.a + 1 >= min_bins {
                            st.push(r, x, n, list, max, &self.geo);
                        }
                        Some(Run { a: k, b: k })
                    }
                    None => Some(Run { a: k, b: k }),
                };
            }
        }
        if let Some(r) = cur.filter(|r| r.b - r.a + 1 >= min_bins) {
            st.push(r, x, n, list, max, &self.geo);
        }
        if let Some(p) = st.pending.take() {
            st.measure(p, len.saturating_sub(1), x, n, list, max, &self.geo);
        }
        (st.kept, st.detected)
    }

    /// The record of packet `i` of the last frame (0 the summary).
    fn record(&self, i: usize, j: &mut JsonBuf) -> core::fmt::Result {
        let d = self.decimals;
        if i == 0 {
            let s = &self.summary;
            write!(j, "{{\"count\":{},\"detected\":{},", s.count, s.detected)?;
            db(j, "level_db", f64::from(s.level_db))?;
            write!(j, ",\"bins\":{},", self.geo.n)?;
            // The rate is an integer unless it is a fraction of a hertz.
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss,
                reason = "the rate is at most 2^32 Hz"
            )]
            let whole = (self.rate_hz as u64) as f64 == self.rate_hz;
            let rd = if whole { 0 } else { d };
            hz(j, "rate_hz", self.rate_hz, rd)?;
            return write!(
                j,
                ",\"averaged\":{},\"no_value_bins\":{}}}",
                s.averaged, s.no_value
            );
        }
        let row = self
            .list
            .as_ref()
            .get((i - 1) * W..i * W)
            .ok_or(core::fmt::Error)?;
        let v = |k: usize| row.get(k).copied().unwrap_or(f64::NAN);
        write!(j, "{{\"rank\":{i},")?;
        hz(j, "center_hz", v(2), d)?;
        j.write_char(',')?;
        hz(j, "peak_hz", v(3), d)?;
        j.write_char(',')?;
        hz(j, "centroid_hz", v(4), d)?;
        j.write_char(',')?;
        db(j, "peak_db", v(5))?;
        j.write_char(',')?;
        db(j, "floor_db", v(6))?;
        j.write_char(',')?;
        db(j, "snr_db", v(7))?;
        for (k, key) in ["bw3_hz", "bw6_hz", "bw10_hz", "bw20_hz", "bw99_hz"]
            .into_iter()
            .enumerate()
        {
            j.write_char(',')?;
            hz(j, key, v(8 + k), d)?;
        }
        j.write_char(',')?;
        db(j, "ripple_db", v(13))?;
        j.write_char('}')
    }
}

/// The bins of a chunk of the scan.
const SCAN_CHUNK: usize = 16;

/// The state of a scan over the runs of a frame.
struct Scan {
    /// The kept run that waits for the next one (its share ends half way to it).
    pending: Option<Run>,
    /// The first bin of the share of `pending`.
    lo: usize,
    /// Emissions in the list.
    kept: usize,
    /// `J`.
    detected: usize,
}

impl Scan {
    /// A kept run: the one before it gets its share and is measured.
    fn push(&mut self, r: Run, x: &[f32], n: &[f32], list: &mut [f64], max: usize, geo: &Geo) {
        if let Some(p) = self.pending {
            let hi = usize::midpoint(p.b, r.a);
            self.measure(p, hi, x, n, list, max, geo);
            self.lo = hi + 1;
        }
        self.pending = Some(r);
    }

    /// Measures the emission `r` in the share `[self.lo, hi]` and keeps it if it is among the
    /// `max` strongest.
    #[allow(clippy::too_many_arguments, reason = "the slices of one frame")]
    fn measure(
        &mut self,
        r: Run,
        hi: usize,
        x: &[f32],
        n: &[f32],
        list: &mut [f64],
        max: usize,
        geo: &Geo,
    ) {
        self.detected += 1;
        let ext = extent(x, n, r, self.lo, hi);
        let p = ext.p;
        // The first kept emission with less power; at equal power the earlier run stays first.
        let pos = list
            .chunks_exact(W)
            .take(self.kept)
            .position(|e| p > e.first().copied().unwrap_or(f64::NAN))
            .unwrap_or(self.kept);
        // Not among the `max` strongest: only counted, its other figures are not needed.
        if pos >= max {
            return;
        }
        let row = figures(x, n, r, &ext, self.lo, hi, geo);
        let end = self.kept.min(max - 1);
        list.copy_within(pos * W..end * W, (pos + 1) * W);
        if let Some(slot) = list.get_mut(pos * W..(pos + 1) * W) {
            slot.copy_from_slice(&row);
        }
        self.kept = (self.kept + 1).min(max);
    }
}

/// The peak, the extent and the power sums of an emission.
struct Extent {
    /// The peak bin and its value.
    kp: usize,
    peak: f64,
    /// The extent `R`.
    r_lo: usize,
    r_hi: usize,
    /// `P`, `Q` and `sum k s_k` over `R`.
    p: f64,
    q: f64,
    moment: f64,
}

/// The peak, the extent and the power sums of the emission of run `r` in the share
/// `[lo, hi]`: what ranks it.
#[allow(
    clippy::many_single_char_names,
    reason = "the symbols of the specification"
)]
fn extent(x: &[f32], n: &[f32], r: Run, lo: usize, hi: usize) -> Extent {
    // The peak: the largest finite value of the run, the lowest bin at a tie.
    let (mut kp, mut peak) = (r.a, f64::NAN);
    for k in r.a..=r.b {
        let v = at(x, k);
        if v.is_finite() && (peak.is_nan() || v > peak) {
            (kp, peak) = (k, v);
        }
    }
    // The extent: grown from the run while a bin holds at least the floor.
    let holds = |k: usize| {
        let (v, f) = (at(x, k), at(n, k));
        v.is_finite() && f.is_finite() && v >= f
    };
    let (mut r_lo, mut r_hi) = (r.a, r.b);
    while r_lo > lo && holds(r_lo - 1) {
        r_lo -= 1;
    }
    while r_hi < hi && holds(r_hi + 1) {
        r_hi += 1;
    }
    let (mut p, mut q, mut moment) = (0.0f64, 0.0f64, 0.0f64);
    for k in r_lo..=r_hi {
        let (qk, sk) = powers(x, n, k);
        p += sk;
        q += qk;
        moment += k as f64 * sk;
    }
    Extent {
        kp,
        peak,
        r_lo,
        r_hi,
        p,
        q,
        moment,
    }
}

/// The floor power `10^(n/10)` and the power over it `max(10^(x/10) - 10^(n/10), 0)` of bin
/// `k`, 0 for a bin without value.
fn powers(x: &[f32], n: &[f32], k: usize) -> (f64, f64) {
    let (xk, nk) = (at(x, k), at(n, k));
    let qk = if nk.is_finite() {
        libm::exp10(nk / 10.0)
    } else {
        0.0
    };
    let sk = if xk.is_finite() {
        (libm::exp10(xk / 10.0) - qk).max(0.0)
    } else {
        0.0
    };
    (qk, sk)
}

/// The figures of the emission of run `r` with its extent `e` in the share `[lo, hi]`: `P`,
/// `a`, then the figures of the record in their order, NaN where not valid.
#[allow(
    clippy::many_single_char_names,
    reason = "the symbols of the specification"
)]
fn figures(x: &[f32], n: &[f32], r: Run, e: &Extent, lo: usize, hi: usize, geo: &Geo) -> [f64; W] {
    let mut row = [f64::NAN; W];
    let (kp, peak) = (e.kp, e.peak);
    let (xl, xr) = (
        kp.checked_sub(1).map_or(f64::NAN, |k| at(x, k)),
        at(x, kp + 1),
    );
    let den = xl - 2.0 * peak + xr;
    let delta = if xl.is_finite() && xr.is_finite() && den < 0.0 {
        (0.5 * (xl - xr) / den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let snr = 10.0 * libm::log10(e.p / e.q);
    row[0] = e.p;
    row[1] = r.a as f64;
    row[3] = geo.hz(kp as f64 + delta);
    row[5] = peak;
    row[6] = at(n, kp);
    row[7] = valid(snr, snr >= 3.0);
    row[4] = valid(geo.hz(e.moment / e.p), snr >= 10.0);
    let mut edges10 = None;
    // The levels fall, so each search starts at the bins that stopped the one before.
    let (mut right, mut left) = (kp + 1, kp.checked_sub(1));
    for (i, level) in [3.0, 6.0, 10.0, 20.0].into_iter().enumerate() {
        let l = peak - level;
        let stops = |k: usize| {
            let v = at(x, k);
            !(v.is_finite() && v >= l)
        };
        right = (right..=hi).find(|&k| stops(k)).unwrap_or(hi + 1);
        left = left.and_then(|from| (lo..=from).rev().find(|&k| stops(k)));
        let Some((l_pos, r_pos)) = edges(x, n, left, right, hi, l) else {
            continue;
        };
        if let Some(slot) = row.get_mut(8 + i) {
            *slot = (r_pos - l_pos) * geo.bin_hz;
        }
        if i == 1 {
            row[2] = geo.hz(f64::midpoint(l_pos, r_pos));
        }
        if i == 2 {
            edges10 = Some((l_pos, r_pos));
        }
    }
    // The 99 % width only where it is valid: its sums cost two powers per bin.
    if snr >= 20.0 && e.r_lo > lo && e.r_hi < hi {
        row[12] = bw99(x, n, e.r_lo, e.r_hi, e.p) * geo.bin_hz;
    }
    if let Some((l_pos, r_pos)) = edges10 {
        row[13] = ripple(x, f64::midpoint(l_pos, r_pos), r_pos - l_pos);
    }
    row
}

/// `v` if `ok`, NaN otherwise.
fn valid(v: f64, ok: bool) -> f64 {
    if ok { v } else { f64::NAN }
}

/// The edges at the level `l` from the bins `left` and `right` that stopped the searches
/// from the peak (`right` beyond `hi` and `left` `None`: no stop found), linear in dB between
/// the two bins of each crossing; `None` unless both are found and lie at least 10 dB above
/// the floor at the stopping bins.
fn edges(
    x: &[f32],
    n: &[f32],
    left: Option<usize>,
    right: usize,
    hi: usize,
    l: f64,
) -> Option<(f64, f64)> {
    let ok = |k: usize| l - at(n, k) >= 10.0;
    if right > hi {
        return None;
    }
    let (inner, outer) = (at(x, right - 1), at(x, right));
    if !outer.is_finite() || !ok(right) {
        return None;
    }
    let r_pos = (right - 1) as f64 + (inner - l) / (inner - outer);
    let left = left?;
    let (inner, outer) = (at(x, left + 1), at(x, left));
    if !outer.is_finite() || !ok(left) {
        return None;
    }
    let l_pos = (left + 1) as f64 - (inner - l) / (inner - outer);
    Some((l_pos, r_pos))
}

/// The 99 % width in bins: each `s_k` spread evenly over `[k - 0.5, k + 0.5]`, between the
/// positions where the running sum from `r_lo` reaches 0.5 % and 99.5 % of `p`.
fn bw99(x: &[f32], n: &[f32], r_lo: usize, r_hi: usize, p: f64) -> f64 {
    let (t_lo, t_hi) = (0.005 * p, 0.995 * p);
    let (mut u_lo, mut u_hi) = (f64::NAN, f64::NAN);
    let mut cum = 0.0f64;
    for k in r_lo..=r_hi {
        let (_, sk) = powers(x, n, k);
        let next = cum + sk;
        if u_lo.is_nan() && sk > 0.0 && next >= t_lo {
            u_lo = k as f64 - 0.5 + (t_lo - cum) / sk;
        }
        if u_hi.is_nan() && sk > 0.0 && next >= t_hi {
            u_hi = k as f64 - 0.5 + (t_hi - cum) / sk;
        }
        cum = next;
    }
    u_hi - u_lo
}

/// Max - min of the bins within a quarter of the width `w` of the centre `c` (both in bins);
/// NaN with fewer than 3 bins.
fn ripple(x: &[f32], c: f64, w: f64) -> f64 {
    let from = libm::ceil(c - 0.25 * w).max(0.0) as usize;
    let to = libm::floor(c + 0.25 * w);
    if to < 0.0 {
        return f64::NAN;
    }
    let to = to as usize;
    let (mut lo, mut hi, mut cnt) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
    for k in from..=to {
        let v = at(x, k);
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
            cnt += 1;
        }
    }
    if cnt >= 3 { hi - lo } else { f64::NAN }
}

/// Writes `"key":` and a frequency in Hz with `d` decimals, or `null`.
fn hz(j: &mut JsonBuf, key: &str, v: f64, d: usize) -> core::fmt::Result {
    write!(j, "\"{key}\":")?;
    fixed(j, v, d)
}

/// Writes `"key":` and a value in dB with one decimal, clamped to `[-999.9, 999.9]`, or
/// `null`.
fn db(j: &mut JsonBuf, key: &str, v: f64) -> core::fmt::Result {
    write!(j, "\"{key}\":")?;
    fixed(j, v.clamp(-999.9, 999.9), 1)
}

/// Writes `v` with `d` decimals (`-0` as `0`), or `null` when it is not finite: the text of
/// `format!("{v:.d$}")`, the exact binary value rounded half to even, from the integer
/// `round(|v| 10^d)` computed exactly on the mantissa ([`scaled`]); the formatter of `core`
/// where that does not fit.
fn fixed(j: &mut JsonBuf, v: f64, decimals: usize) -> core::fmt::Result {
    if !v.is_finite() {
        return j.write_str("null");
    }
    let Some((q, pow)) = scaled(v, decimals) else {
        return fixed_fmt(j, v, decimals);
    };
    if v.is_sign_negative() && q != 0 {
        j.write_char('-')?;
    }
    write!(j, "{}", q / pow)?;
    if decimals > 0 {
        write!(j, ".{:0decimals$}", q % pow)?;
    }
    Ok(())
}

/// `round(|v| 10^d)` rounded half to even on the exact binary value, with `10^d`; `None` for
/// more than 9 decimals or a result beyond `u64`.
fn scaled(v: f64, decimals: usize) -> Option<(u64, u64)> {
    let pow = 10u64.checked_pow(u32::try_from(decimals).ok().filter(|&d| d <= 9)?)?;
    let bits = v.to_bits();
    let field = (bits >> 52) & 0x7ff;
    let frac = bits & ((1 << 52) - 1);
    let (mant, exp) = if field == 0 {
        (frac, -1074i64)
    } else {
        (frac | (1 << 52), field.cast_signed() - 1075)
    };
    // `mant 10^d` is below 2^83.
    let x = u128::from(mant) * u128::from(pow);
    let q = if exp >= 0 {
        if exp > 40 {
            return None;
        }
        x << exp
    } else if exp <= -128 {
        0
    } else {
        let sh = exp.unsigned_abs();
        let (whole, rem) = (x >> sh, x & ((1u128 << sh) - 1));
        let half = 1u128 << (sh - 1);
        whole + u128::from(rem > half || (rem == half && whole & 1 == 1))
    };
    Some((u64::try_from(q).ok()?, pow))
}

/// [`fixed`] by the formatter of `core`.
fn fixed_fmt(j: &mut JsonBuf, v: f64, decimals: usize) -> core::fmt::Result {
    let mut piece = JsonBuf::new();
    write!(piece, "{v:.decimals$}")?;
    let bytes = piece.as_bytes();
    let digits = bytes.get(1..).unwrap_or_default();
    let neg_zero = bytes.first() == Some(&b'-') && digits.iter().all(|&c| c == b'0' || c == b'.');
    let text = core::str::from_utf8(if neg_zero { digits } else { bytes })
        .map_err(|_| core::fmt::Error)?;
    j.write_str(text)
}

impl<S: Storage> Block for EmissionDetectBlock<S> {
    type In = Frame;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: FrameIn<'_>, output: &mut [Packet]) -> Result<Progress> {
        let none = Progress {
            consumed: 0,
            produced: 0,
        };
        if input.values.is_empty() || output.is_empty() {
            return Ok(none);
        }
        if input.values.len() != self.geo.n {
            return Err(Error::Core(sdrk_core::Error::LengthMismatch {
                expected: self.geo.n,
                got: input.values.len(),
            }));
        }
        let first = if let Some(i) = self.next {
            i
        } else {
            self.analyse(input.values, input.meta);
            0
        };
        let total = 1 + self.summary.count;
        let mut i = first;
        for slot in output.iter_mut().take(total.saturating_sub(first)) {
            let mut j = JsonBuf::new();
            // Cannot fail: the longest record is 256 bytes, the capacity of a packet (tested).
            let fits = self.record(i, &mut j).is_ok();
            debug_assert!(fits, "record {i} longer than a packet");
            *slot = Packet::new(self.summary.index, PacketFlags::NONE, j.as_bytes())
                .map_err(Error::Proto)?;
            i += 1;
        }
        let done = i >= total;
        self.next = if done { None } else { Some(i) };
        Ok(Progress {
            consumed: usize::from(done),
            produced: i - first,
        })
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: Ratio::ONE,
            kind: RatioKind::Packets {
                max_per_input: Ratio::new(1 + self.config.max_emissions as u64, 1)
                    .unwrap_or(Ratio::ONE),
            },
            delay: Delay::ZERO,
        }
    }

    fn min_input(&self) -> usize {
        1
    }

    fn map_index(&self, rel_in: u64) -> u64 {
        rel_in
    }

    fn reset(&mut self) {
        self.floor.reset();
        self.next = None;
        self.summary = Summary::default();
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        match name {
            "time_quantile" | "time_frames" | "occupied_db" => {
                self.config.floor.put(name, value)?;
                self.floor.set_runtime(name, value)
            }
            _ => self.config.put(name, value),
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::large_stack_arrays,
    clippy::large_stack_frames,
    reason = "unit tests on the host"
)]
mod tests {
    use super::*;
    use crate::storage::ArenaStorage;

    /// A block of 64 bins at 2^32 Hz with 64 emissions.
    fn with_block(f: impl FnOnce(&mut EmissionDetectBlock<ArenaStorage<'_>>)) {
        let cfg = EmissionDetectConfig {
            floor: NoiseFloorConfig {
                fft_size: 64,
                ..NoiseFloorConfig::default()
            },
            max_emissions: EMISSION_DETECT_MAX_EMISSIONS,
            ..EmissionDetectConfig::default()
        };
        let mut mem = [0u8; 9000];
        let mut arena = ArenaStorage::new(&mut mem);
        let rate = Rate::hz(1 << 32).unwrap();
        let mut b = EmissionDetectBlock::new(&cfg, rate, &mut arena).unwrap();
        f(&mut b);
    }

    #[test]
    fn the_longest_records_fit_a_packet() {
        with_block(|b| {
            assert_eq!(b.decimals, 0);
            b.geo.n = 65_536;
            b.summary = Summary {
                index: 0,
                count: 64,
                detected: 65_536,
                level_db: -5000.0,
                averaged: u32::MAX,
                no_value: 65_536,
            };
            let mut j = JsonBuf::new();
            b.record(0, &mut j).unwrap();
            assert_eq!(
                j.as_bytes(),
                b"{\"count\":64,\"detected\":65536,\"level_db\":-999.9,\"bins\":65536,\
                  \"rate_hz\":4294967296,\"averaged\":4294967295,\"no_value_bins\":65536}"
            );
            assert_eq!(j.len(), 125);
            let row = &mut b.list[63 * W..64 * W];
            let half = -2_147_483_648.0;
            let full = 4_294_967_296.0;
            row.copy_from_slice(&[
                1.0, 0.0, half, half, half, -5000.0, -1000.0, -999.94, full, full, full, full,
                full, -999.9,
            ]);
            let mut j = JsonBuf::new();
            b.record(64, &mut j).unwrap();
            assert_eq!(
                j.as_bytes(),
                b"{\"rank\":64,\"center_hz\":-2147483648,\"peak_hz\":-2147483648,\
                  \"centroid_hz\":-2147483648,\"peak_db\":-999.9,\"floor_db\":-999.9,\
                  \"snr_db\":-999.9,\"bw3_hz\":4294967296,\"bw6_hz\":4294967296,\
                  \"bw10_hz\":4294967296,\"bw20_hz\":4294967296,\"bw99_hz\":4294967296,\
                  \"ripple_db\":-999.9}"
            );
            assert_eq!(j.len(), JsonBuf::CAPACITY);
        });
    }

    /// The text of the formatter of `core`, `-0` as `0`.
    fn reference(v: f64, d: usize) -> JsonBuf {
        let mut j = JsonBuf::new();
        fixed_fmt(&mut j, v, d).unwrap();
        j
    }

    #[test]
    fn integer_formatting_equals_the_formatter_of_core() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let check = |v: f64, d: usize| {
            let mut j = JsonBuf::new();
            fixed(&mut j, v, d).unwrap();
            assert_eq!(j.as_bytes(), reference(v, d).as_bytes(), "{v:e} to {d}");
        };
        for _ in 0..200_000 {
            let r = next();
            let d = (r % 10) as usize;
            // Random values of every scale up to 2^40, random bit patterns near them, and exact
            // ties `k / 2^s` at the rounding position.
            let scale = libm::exp2(((r >> 8) % 90) as f64 - 50.0);
            let u = (next() >> 11) as f64 / (1u64 << 53) as f64;
            let v = if r & 1 == 0 { -u * scale } else { u * scale };
            check(v, d);
            check(f64::from_bits(v.to_bits() ^ (next() & 0xff)), d);
            let tie = ((next() % 2_000_001) as f64 - 1e6 + 0.5) / 10f64.powi(d as i32);
            check(tie, d);
            check((next() % 4096) as f64 / 256.0 - 8.0, d);
        }
        for v in [
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            5e-324,
            -5e-324,
            0.5,
            1.5,
            2.5,
            -2.5,
            0.125,
            0.375,
            999.95,
            -999.95,
            4_294_967_296.0,
            -2_147_483_648.0,
            1e12,
            1.1e12,
        ] {
            for d in 0..=12 {
                check(v, d);
            }
        }
    }

    #[test]
    fn numbers_round_and_minus_zero_is_zero() {
        let mut j = JsonBuf::new();
        for (v, d) in [
            (-0.004, 2),
            (-0.0, 0),
            (-0.4, 0),
            (2.5, 0),
            (1.25, 1),
            (f64::NAN, 1),
        ] {
            fixed(&mut j, v, d).unwrap();
            j.write_char(' ').unwrap();
        }
        db(&mut j, "x", 1234.5).unwrap();
        hz(&mut j, "y", f64::INFINITY, 3).unwrap();
        assert_eq!(j.as_bytes(), b"0.00 0 0 2 1.2 null \"x\":999.9\"y\":null");
    }
}
