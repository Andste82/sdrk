//! The entries of the signal statistics: the kernel `iq_moments` and the blocks
//! `signal_stats`, `interval_stats`, `histogram`, `inst_freq_fit`, `pulse_describe` and
//! `eye_stats`.
//!
//! | entry | measured | comparison | unit of a "sample" |
//! | --- | --- | --- | --- |
//! | `iq_moments`, `iq_moments_cq15` | facade (the SIMD path of the level), 4096 samples per call (`IQ_MOMENTS_MAX_LEN`) | our scalar (`info`; no library has the same work) | one input sample |
//! | `iq_moments_scalar`, `iq_moments_cq15_scalar` | `Scalar` | the same scalar (`info`, ratio 1; the pair of the SIMD entry for the R013 cycle gate) | one input sample |
//! | `signal_stats_block` | `sdrk_blocks::SignalStatsBlock` (`c32`, 1 MHz, the defaults: intervals of 1 s, level records at 25 Hz, 1024 envelope points) | none (`info`) | one input sample |
//! | `interval_stats_block` | `sdrk_blocks::IntervalStatsBlock` (the defaults), `n / 64` PWM trains of 64 pairs per call | none (`info`) | one input pair |
//! | `histogram_block` | `sdrk_blocks::HistogramRealBlock` (`f32`, the defaults: 256 bins over `[-1, 1)`, windows of 65 536 samples) | none (`info`) | one input sample |
//! | `inst_freq_fit_block` | `sdrk_blocks::InstFreqFitBlock` (`c32`, 1 MHz, the defaults: 1024 points of 64 samples) | none (`info`) | one input sample |
//! | `pulse_describe_block` | `sdrk_blocks::PulseDescribeBlock` (`c32`, 1 MHz, the defaults) | none (`info`) | one input sample |
//! | `eye_stats_block` | `sdrk_blocks::EyeStatsRealBlock` (`f32`, 1 MHz, 125 kBd, the defaults: 2 levels, 1024 symbols, 32 phase bins) | none (`info`) | one input sample |
//!
//! No library forms these sums in one pass: VOLK, liquid-dsp, KFR and CMSIS-DSP have the power,
//! the mean or the variance of a real vector one by one (several passes over the input), none
//! the moments of the power, the component sums, the extremes and the counts of a complex one.
//!
//! The workload is noise with components uniform in `[-0.98, 0.98)` of the full scale (power
//! 0.64), with the shift and scale of `signal_stats` for that power (`shift` the mean power,
//! `scale` its inverse) and the default clip level of `signal_stats` (−0.1 dBFS). Accuracy: the four power moments and the five
//! sums of the components against an `f64` loop over the same samples, the smallest SNR of the
//! figures (each figure one value; 999 when it is exact).
//!
//! `signal_stats_block` reads `n` samples per call cyclically from a buffer of 2^18 samples:
//! a tone at −6 dBFS (a whole number of cycles in the buffer) plus noise with components
//! uniform in `[-0.01, 0.01)`. The block keeps its state across the calls, so an interval ends
//! about every 244 calls of 4096 samples: the figure is the mean over the calls, with the
//! envelope, the period search and the records of an interval spread over them. No library has
//! these records; the entry is our own code as information.
//!
//! `interval_stats_block` reads `n / 64` trains per call cyclically from 64 PWM trains of 64
//! pairs at 1 MHz (three packets each: 30, 30 and 4 pairs), pulses of 500 or 1000 µs and gaps
//! of 500 µs with ±5 % jitter: per train the assembler, the two sorts and scans, the unit, the
//! coding and four records. Accuracy: 999 when every train of the buffer gives `pwm` and a unit
//! within 1 % of 500 µs, else 0.
//!
//! `histogram_block` reads `n` samples per call cyclically from a buffer of 2^18 samples: the
//! sum of four values uniform in `[-0.2, 0.2)` (a near-Gaussian of standard deviation 0.23).
//! A window ends every 16 calls of 4096 samples, so the figure is the binning plus a sixteenth
//! of the mode search and the records. Accuracy: 999 when the counts of the first window equal
//! those of a direct binning, else 0.
//!
//! The three entries of the description read `n` samples per call cyclically from a buffer of
//! 2^18 samples with complex (real for `eye_stats`) Gaussian noise:
//! - `inst_freq_fit_block`: a chirp train of SF 9 (symbols of 4096 samples, a span of 0.125
//!   cycles per sample, a random cyclic shift per symbol, amplitude 0.3) at 10 dB; a window
//!   ends every 16 calls of 4096 samples. Accuracy: 999 when every window of the buffer from a
//!   reset is `chirp` with its slope within 5 %, else 0.
//! - `pulse_describe_block`: linear FM pulses from -0.1 to 0.1 cycles per sample over 16 384
//!   samples every 32 768 (50 % duty; long enough that a noise segment of the defaults falls
//!   into every gap) at 20 dB, amplitude 0.3. Accuracy: 999 when the buffer from a reset gives
//!   at least 4 pulses, each `linear` with its slope within 1 %, else 0.
//! - `eye_stats_block`: binary symbols at 8 samples per symbol with a raised-cosine pulse of
//!   roll-off 1 (over 8 symbols each way, taken cyclically) at 20 dB; a window ends every 2
//!   calls of 4096 samples. Accuracy: 999 when every window of the buffer from a reset has an
//!   opening above 0.5 and a rate offset within 100 ppm, else 0.

use std::hint::black_box;

use sdrk_blocks::{
    ArenaStorage, Block, EyeStatsConfig, EyeStatsRealBlock, HistogramConfig, HistogramRealBlock,
    InstFreqFitBlock, InstFreqFitConfig, IntervalCoding, IntervalStatsBlock, IntervalStatsConfig,
    Packet, Packets, PulseDescribeBlock, PulseDescribeConfig, SignalStatsBlock, SignalStatsConfig,
    StreamElem,
};
use sdrk_kernels::kernels::iq_moments::{
    IQ_MOMENTS_MAX_LEN, IqMoments, IqMomentsParams, IqMomentsSample, IqMomentsSums,
};
use sdrk_kernels::{C32, CQ15, Q15, Rate, Scalar, Sdrk};
use sdrk_proto::PacketFlags;
use sdrk_proto::pulses::{self, Header, Modulation, Pair};

use super::{Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32};

/// The mean power of the workload: two components uniform in `[-0.98, 0.98)`.
const POWER: f32 = 0.64;

/// A sample type of the entries.
pub(crate) trait Moments: IqMomentsSample + Copy + Default {
    fn noise(rng: &mut Pcg32) -> Self;
    /// The components as `f64` (full scale 1).
    fn parts(self) -> (f64, f64);
    /// The clip level of −0.1 dBFS.
    fn clip() -> Self::Abs;
    /// The `f64` figures of a call that the kernel returns in `f32` or exactly: the five sums
    /// of the components (full scale 1) and the four moments.
    fn figures(s: &IqMomentsSums<Self>) -> [f64; 9];
}

impl Moments for C32 {
    fn noise(rng: &mut Pcg32) -> C32 {
        C32::new(rng.unit() * 0.98, rng.unit() * 0.98)
    }
    fn parts(self) -> (f64, f64) {
        (f64::from(self.re), f64::from(self.im))
    }
    fn clip() -> f32 {
        10f32.powf(-0.1 / 20.0)
    }
    fn figures(s: &IqMomentsSums<C32>) -> [f64; 9] {
        [
            s.sum_i, s.sum_q, s.sum_ii, s.sum_qq, s.sum_iq, s.sum_d1, s.sum_d2, s.sum_d3, s.sum_d4,
        ]
        .map(f64::from)
    }
}

impl Moments for CQ15 {
    fn noise(rng: &mut Pcg32) -> CQ15 {
        let q = |v: f32| Q15((v * 0.98 * 32_768.0) as i16);
        CQ15 {
            re: q(rng.unit()),
            im: q(rng.unit()),
        }
    }
    fn parts(self) -> (f64, f64) {
        (
            f64::from(self.re.0) / 32_768.0,
            f64::from(self.im.0) / 32_768.0,
        )
    }
    fn clip() -> u16 {
        (32_768.0 * 10f64.powf(-0.1 / 20.0)).round() as u16
    }
    fn figures(s: &IqMomentsSums<CQ15>) -> [f64; 9] {
        let a = 1.0 / 32_768.0;
        [
            s.sum_i as f64 * a,
            s.sum_q as f64 * a,
            s.sum_ii as f64 * a * a,
            s.sum_qq as f64 * a * a,
            s.sum_iq as f64 * a * a,
            f64::from(s.sum_d1),
            f64::from(s.sum_d2),
            f64::from(s.sum_d3),
            f64::from(s.sum_d4),
        ]
    }
}

/// `iq_moments` of 4096 samples per call.
pub(crate) struct IqMomentsK<T: Moments> {
    entry: BiquadEntry,
    input: Aligned<T>,
    params: IqMomentsParams<T>,
}

impl<T: Moments> IqMomentsK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let n = layout.n.min(IQ_MOMENTS_MAX_LEN);
        let mut input = Aligned::skewed(n, layout.skew(core::mem::size_of::<T>()));
        input.fill_with(|| T::noise(rng));
        IqMomentsK {
            entry,
            input,
            params: IqMomentsParams {
                shift: POWER,
                scale: 1.0 / POWER,
                clip: T::clip(),
            },
        }
    }
}

#[inline(never)]
fn moments<T: Moments, B: IqMoments<T>>(backend: &B, x: &[T], p: &IqMomentsParams<T>) {
    let _ = black_box(backend.iq_moments(black_box(x), black_box(p)));
}

impl<T: Moments> Kernel for IqMomentsK<T>
where
    Sdrk: IqMoments<T>,
    Scalar: IqMoments<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => moments(&Sdrk, &self.input, &self.params),
                Impl::Scalar => moments(&Scalar, &self.input, &self.params),
                other => unreachable!("iq_moments has no {other:?}"),
            }
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        let s = match which {
            Impl::Ours => Sdrk.iq_moments(&self.input, &self.params),
            Impl::Scalar => Scalar.iq_moments(&self.input, &self.params),
            _ => return 0.0,
        };
        let Ok(s) = s else { return 0.0 };
        let got = T::figures(&s);
        let (shift, scale) = (f64::from(self.params.shift), f64::from(self.params.scale));
        let mut want = [0.0f64; 9];
        for v in self.input.iter() {
            let (re, im) = v.parts();
            let d = (re * re + im * im - shift) * scale;
            for (w, x) in want.iter_mut().zip([
                re,
                im,
                re * re,
                im * im,
                re * im,
                d,
                d * d,
                d * d * d,
                d * d * d * d,
            ]) {
                *w += x;
            }
        }
        want.iter()
            .zip(&got)
            .map(|(&w, &g)| super::snr_db(&[w], &[g]))
            .fold(999.0, f64::min)
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours => self.entry == BiquadEntry::Simd,
            Impl::Scalar => true,
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// Samples of the buffer of `signal_stats_block`.
const STATS_BUFFER: usize = 1 << 18;
/// The rate of `signal_stats_block`.
const STATS_FS: u64 = 1_000_000;

/// The block `signal_stats` over `n` input samples per call.
pub(crate) struct SignalStatsBlockK {
    block: SignalStatsBlock<C32, ArenaStorage<'static>>,
    /// The buffer and then `n` more samples.
    x: Vec<C32>,
    n: usize,
    at: usize,
    got: Vec<Packet>,
}

impl SignalStatsBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let n = layout.n.max(1);
        let f = 4099.0 / STATS_BUFFER as f64;
        let mut x: Vec<C32> = (0..STATS_BUFFER)
            .map(|i| {
                let ph = std::f64::consts::TAU * f * i as f64;
                C32::new(
                    (0.5 * ph.cos()) as f32 + rng.unit() * 0.01,
                    (0.5 * ph.sin()) as f32 + rng.unit() * 0.01,
                )
            })
            .collect();
        while x.len() < STATS_BUFFER + n {
            x.extend_from_within(..STATS_BUFFER);
        }
        let cfg = SignalStatsConfig::default();
        let rate = Rate::hz(STATS_FS).expect("rate");
        let bytes = SignalStatsBlock::<C32, ArenaStorage<'static>>::storage_bytes(&cfg, rate)
            .expect("bytes");
        let mem: &'static mut [u8] = Box::leak(vec![0u8; bytes + 16].into_boxed_slice());
        let block =
            SignalStatsBlock::new(&cfg, rate, &mut ArenaStorage::new(mem)).expect("signal_stats");
        SignalStatsBlockK {
            block,
            x,
            n,
            at: 0,
            got: vec![Packet::default(); 64],
        }
    }
}

#[inline(never)]
fn stats_call(
    block: &mut SignalStatsBlock<C32, ArenaStorage<'static>>,
    x: &[C32],
    got: &mut [Packet],
) -> usize {
    block
        .process(black_box(x), got)
        .map_or(x.len(), |p| p.consumed)
}

impl Kernel for SignalStatsBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    let input = &self.x[self.at..self.at + self.n];
                    let consumed = stats_call(&mut self.block, input, &mut self.got);
                    self.at = (self.at + consumed.max(1)) % STATS_BUFFER;
                }
                other => unreachable!("signal_stats_block has no {other:?}"),
            }
            black_box(&self.got);
        }
    }

    /// The SNR of the mean power of the first interval from a reset (one second of the
    /// buffer, read cyclically) against an `f64` sum over the same samples.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if !self.supports(which) {
            return 0.0;
        }
        self.block.reset();
        self.at = 0;
        let interval = STATS_FS as usize;
        let mut read = 0;
        while self.block.last_interval().is_none() && read < 2 * interval {
            let before = self.at;
            self.run(which, 1);
            read += (self.at + STATS_BUFFER - before) % STATS_BUFFER;
        }
        let Some((p, _)) = self.block.last_interval() else {
            return 0.0;
        };
        let Some(got) = p.mean_dbfs else { return 0.0 };
        let want = (0..interval)
            .map(|i| {
                let v = self.x[i % STATS_BUFFER];
                f64::from(v.re).powi(2) + f64::from(v.im).powi(2)
            })
            .sum::<f64>()
            / interval as f64;
        super::snr_db(&[want], &[10f64.powf(got / 10.0)])
    }

    fn supports(&self, which: Impl) -> bool {
        matches!(which, Impl::Ours | Impl::Scalar)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// Trains of the buffer of `interval_stats_block`.
const TRAINS: usize = 64;
/// Pairs of one train of `interval_stats_block`.
const TRAIN_PAIRS: usize = 64;

/// The block `interval_stats` over `n / 64` trains of 64 pairs per call.
pub(crate) struct IntervalStatsBlockK {
    block: IntervalStatsBlock<ArenaStorage<'static>>,
    /// The packets of the trains, then those of as many trains as a call reads.
    packets: Vec<Packet>,
    /// Packets per train.
    per_train: usize,
    /// Trains per call.
    trains: usize,
    at: usize,
    got: Vec<Packet>,
}

impl IntervalStatsBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let trains = (layout.n / TRAIN_PAIRS).max(1);
        let header = Header {
            modulation: Modulation::Ook,
            channel: 0,
            freq_offset_hz: 0,
            level_db10: -200,
            noise_db10: -400,
            rate_hz: 1_000_000,
        };
        let mut packets = Vec::new();
        let mut jitter = |us: f32| (us * (1.0 + 0.05 * rng.unit())).round() as u32;
        for t in 0..TRAINS {
            let mut pairs: Vec<Pair> = (0..TRAIN_PAIRS)
                .map(|k| Pair {
                    pulse: jitter(if (k * 7 + t) % 3 == 0 { 1000.0 } else { 500.0 }),
                    gap: jitter(500.0),
                })
                .collect();
            if let Some(last) = pairs.last_mut() {
                last.gap = 0;
            }
            let index = (t * 100_000) as u64;
            packets.extend(
                pulses::packets(index, PacketFlags::NONE, &header, &pairs)
                    .map(|p| p.expect("train")),
            );
        }
        let per_train = packets.len() / TRAINS;
        let whole = packets.len();
        while packets.len() < whole + trains * per_train {
            packets.extend_from_within(..whole);
        }
        let cfg = IntervalStatsConfig::default();
        let bytes =
            IntervalStatsBlock::<ArenaStorage<'static>>::storage_bytes(&cfg).expect("bytes");
        let mem: &'static mut [u8] = Box::leak(vec![0u8; bytes + 16].into_boxed_slice());
        let block = IntervalStatsBlock::new(&cfg, &mut ArenaStorage::new(mem)).expect("block");
        IntervalStatsBlockK {
            block,
            packets,
            per_train,
            trains,
            at: 0,
            got: vec![Packet::default(); 17 * trains * per_train],
        }
    }
}

#[inline(never)]
fn interval_call(
    block: &mut IntervalStatsBlock<ArenaStorage<'static>>,
    x: &[Packet],
    got: &mut [Packet],
) -> usize {
    block
        .process(black_box(x), got)
        .map_or(x.len(), |p| p.consumed)
}

impl Kernel for IntervalStatsBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        let len = self.trains * self.per_train;
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    let input = &self.packets[self.at..self.at + len];
                    let consumed = interval_call(&mut self.block, input, &mut self.got);
                    self.at = (self.at + consumed.max(1)) % (TRAINS * self.per_train);
                }
                other => unreachable!("interval_stats_block has no {other:?}"),
            }
            black_box(&self.got);
        }
    }

    /// 999 when every train of the buffer gives `pwm` and a unit within 1 % of 500 µs.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if !self.supports(which) {
            return 0.0;
        }
        self.block.reset();
        let mut out = [Packet::default(); 17];
        let mut good = 0;
        for train in self.packets[..TRAINS * self.per_train].chunks(self.per_train) {
            let p = self.block.process(train, &mut out).expect("process");
            if p.consumed != train.len() {
                return 0.0;
            }
            if let Some((f, _)) = self.block.last_train()
                && f.coding == Some(IntervalCoding::Pwm)
                && f.unit_us.is_some_and(|u| (u - 500.0).abs() <= 5.0)
            {
                good += 1;
            }
        }
        self.block.reset();
        self.at = 0;
        if good == TRAINS { 999.0 } else { 0.0 }
    }

    fn supports(&self, which: Impl) -> bool {
        matches!(which, Impl::Ours | Impl::Scalar)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// Samples of the buffer of `histogram_block`.
const HISTOGRAM_BUFFER: usize = 1 << 18;

/// The block `histogram` over `n` input samples per call.
pub(crate) struct HistogramBlockK {
    block: HistogramRealBlock<f32, ArenaStorage<'static>>,
    /// The buffer and then `n` more samples.
    x: Vec<f32>,
    n: usize,
    at: usize,
    got: Vec<Packet>,
}

impl HistogramBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let n = layout.n.max(1);
        let mut x: Vec<f32> = (0..HISTOGRAM_BUFFER)
            .map(|_| 0.2 * (rng.unit() + rng.unit() + rng.unit() + rng.unit()))
            .collect();
        while x.len() < HISTOGRAM_BUFFER + n {
            x.extend_from_within(..HISTOGRAM_BUFFER);
        }
        let cfg = HistogramConfig::default();
        let rate = Rate::hz(STATS_FS).expect("rate");
        let bytes = HistogramRealBlock::<f32, ArenaStorage<'static>>::storage_bytes(&cfg, rate)
            .expect("bytes");
        let mem: &'static mut [u8] = Box::leak(vec![0u8; bytes + 16].into_boxed_slice());
        let block =
            HistogramRealBlock::new(&cfg, rate, &mut ArenaStorage::new(mem)).expect("histogram");
        HistogramBlockK {
            block,
            x,
            n,
            at: 0,
            got: vec![Packet::default(); 64],
        }
    }
}

#[inline(never)]
fn histogram_call(
    block: &mut HistogramRealBlock<f32, ArenaStorage<'static>>,
    x: &[f32],
    got: &mut [Packet],
) -> usize {
    block
        .process(black_box(x), got)
        .map_or(x.len(), |p| p.consumed)
}

impl Kernel for HistogramBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    let input = &self.x[self.at..self.at + self.n];
                    let consumed = histogram_call(&mut self.block, input, &mut self.got);
                    self.at = (self.at + consumed.max(1)) % HISTOGRAM_BUFFER;
                }
                other => unreachable!("histogram_block has no {other:?}"),
            }
            black_box(&self.got);
        }
    }

    /// 999 when the counts of the first window from a reset equal a direct binning.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if !self.supports(which) {
            return 0.0;
        }
        self.block.reset();
        let window = 65_536;
        let p = self
            .block
            .process(&self.x[..window], &mut self.got)
            .expect("process");
        let mut want = [0.0f32; 256];
        // The bin of the contract: `(v - min) (bins / (max - min))` in `f32`, both exact here.
        for &v in &self.x[..window] {
            let t = (v + 1.0) * 128.0;
            if (0.0..256.0).contains(&t) {
                want[t as usize] += 1.0;
            }
        }
        let exact = p.consumed == window && self.block.histogram() == want.as_slice();
        self.block.reset();
        self.at = 0;
        if exact { 999.0 } else { 0.0 }
    }

    fn supports(&self, which: Impl) -> bool {
        matches!(which, Impl::Ours | Impl::Scalar)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// The samples in the buffers of the entries of #467 (a whole number of their periods).
const DESCRIBE_BUFFER: usize = 1 << 18;

/// A Gaussian value of standard deviation 1 (Box-Muller from two uniform values).
fn gauss(rng: &mut Pcg32) -> f64 {
    let u = (f64::from(rng.next_u32()) + 1.0) / 4_294_967_297.0;
    let v = f64::from(rng.next_u32()) / 4_294_967_296.0;
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// `x` with complex Gaussian noise at `snr_db` below the mean power of `x`, as `C32`, repeated
/// until it holds `n` more samples than its length.
fn with_noise(x: &[(f64, f64)], snr_db: f64, n: usize, rng: &mut Pcg32) -> Vec<C32> {
    let p = x.iter().map(|v| v.0 * v.0 + v.1 * v.1).sum::<f64>() / x.len() as f64;
    let s = (p / (2.0 * 10f64.powf(snr_db / 10.0))).sqrt();
    let mut out: Vec<C32> = x
        .iter()
        .map(|v| C32::new((v.0 + s * gauss(rng)) as f32, (v.1 + s * gauss(rng)) as f32))
        .collect();
    let len = out.len();
    while out.len() < len + n {
        out.extend_from_within(..len);
    }
    out
}

/// A block of #467 over `n` input samples per call, the input read cyclically from a buffer.
pub(crate) struct DescribeBlockK<I: StreamElem, B: Block<In = I, Out = Packets> + Send> {
    block: B,
    name: &'static str,
    x: Vec<I>,
    n: usize,
    at: usize,
    got: Vec<Packet>,
    /// Whether the records of the buffer read from a reset are right (see each entry).
    check: fn(&mut B, &[I], &mut [Packet]) -> bool,
}

#[inline(never)]
fn describe_call<I: StreamElem, B: Block<In = I, Out = Packets>>(
    block: &mut B,
    x: &[I],
    got: &mut [Packet],
) -> usize {
    block
        .process(black_box(x), got)
        .map_or(x.len(), |p| p.consumed)
}

impl<I: StreamElem, B: Block<In = I, Out = Packets> + Send> Kernel for DescribeBlockK<I, B> {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    let input = &self.x[self.at..self.at + self.n];
                    let consumed = describe_call(&mut self.block, input, &mut self.got);
                    self.at = (self.at + consumed.max(1)) % DESCRIBE_BUFFER;
                }
                other => unreachable!("{} has no {other:?}", self.name),
            }
            black_box(&self.got);
        }
    }

    /// 999 when the check of the entry passes on its buffer from a reset, else 0.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if !self.supports(which) {
            return 0.0;
        }
        self.block.reset();
        let good = (self.check)(&mut self.block, &self.x[..DESCRIBE_BUFFER], &mut self.got);
        self.block.reset();
        self.at = 0;
        if good { 999.0 } else { 0.0 }
    }

    fn supports(&self, which: Impl) -> bool {
        matches!(which, Impl::Ours | Impl::Scalar)
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// The records of `x` through `block` from a reset, as JSON values.
fn describe_records<I: StreamElem, B: Block<In = I, Out = Packets>>(
    block: &mut B,
    x: &[I],
    got: &mut [Packet],
) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    let mut rest = x;
    loop {
        let Ok(p) = block.process(rest, got) else {
            return Vec::new();
        };
        for r in &got[..p.produced] {
            out.push(serde_json::from_slice(r.data()).unwrap_or_default());
        }
        rest = &rest[p.consumed..];
        if rest.is_empty() && p.produced == 0 {
            return out;
        }
    }
}

/// The symbol of the chirp train of `inst_freq_fit_block`: SF 9 at 8 samples per chip.
const CHIRP_SYMBOL: usize = 4096;
/// The span of its chirps in cycles per sample.
const CHIRP_SPAN: f64 = 0.125;

/// `inst_freq_fit_block`: `InstFreqFitBlock` at its defaults over a chirp train at 10 dB.
pub(crate) fn inst_freq_fit_block(
    rng: &mut Pcg32,
    layout: Layout,
) -> DescribeBlockK<C32, InstFreqFitBlock<ArenaStorage<'static>>> {
    let n = layout.n.max(1);
    let mut x = Vec::with_capacity(DESCRIBE_BUFFER);
    let mut phase = 0.0f64;
    for _ in 0..DESCRIBE_BUFFER / CHIRP_SYMBOL {
        let shift = f64::from(rng.next_u32() % 512) / 512.0;
        for m in 0..CHIRP_SYMBOL {
            let u = (m as f64 / CHIRP_SYMBOL as f64 + shift).fract();
            phase += std::f64::consts::TAU * CHIRP_SPAN * (u - 0.5);
            x.push((0.3 * phase.cos(), 0.3 * phase.sin()));
        }
    }
    let x = with_noise(&x, 10.0, n, rng);
    let cfg = InstFreqFitConfig::default();
    let rate = Rate::hz(STATS_FS).expect("rate");
    let bytes =
        InstFreqFitBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate).expect("bytes");
    let mem: &'static mut [u8] = Box::leak(vec![0u8; bytes + 16].into_boxed_slice());
    let block = InstFreqFitBlock::new(&cfg, rate, &mut ArenaStorage::new(mem)).expect("block");
    DescribeBlockK {
        block,
        name: "inst_freq_fit_block",
        x,
        n,
        at: 0,
        got: vec![Packet::default(); 64],
        // Every window a chirp train with its slope within 5 % (a window of 16 symbols at
        // 10 dB spreads it by about 2 %).
        check: |block, x, got| {
            let slope = CHIRP_SPAN * STATS_FS as f64 / (CHIRP_SYMBOL as f64 / STATS_FS as f64);
            let r = describe_records(block, x, got);
            let windows = r.iter().filter(|v| v["type"] == "ifreq").count();
            let chirps = r
                .iter()
                .filter(|v| v["type"] == "ifreq" && v["model"] == "chirp")
                .count();
            let slopes = r
                .iter()
                .filter(|v| {
                    v["type"] == "ifmodel"
                        && v["slope_hz_s"]
                            .as_f64()
                            .is_some_and(|s| (s / slope - 1.0).abs() < 0.05)
                })
                .count();
            windows == DESCRIBE_BUFFER / 65_536 && chirps == windows && slopes == windows
        },
    }
}

/// The period of the pulses of `pulse_describe_block`, half of it on.
const PULSE_PERIOD: usize = 32_768;

/// `pulse_describe_block`: `PulseDescribeBlock` at its defaults over linear FM pulses at 50 %
/// duty and 20 dB.
pub(crate) fn pulse_describe_block(
    rng: &mut Pcg32,
    layout: Layout,
) -> DescribeBlockK<C32, PulseDescribeBlock<ArenaStorage<'static>>> {
    let n = layout.n.max(1);
    let on = PULSE_PERIOD / 2;
    let mut x = Vec::with_capacity(DESCRIBE_BUFFER);
    for _ in 0..DESCRIBE_BUFFER / PULSE_PERIOD {
        let mut phase = 0.0f64;
        for m in 0..PULSE_PERIOD {
            if m < on {
                phase += std::f64::consts::TAU * (-0.1 + 0.2 * m as f64 / on as f64);
                x.push((0.3 * phase.cos(), 0.3 * phase.sin()));
            } else {
                x.push((0.0, 0.0));
            }
        }
    }
    // 20 dB below the pulses: 23 dB below the mean power at 50 % duty.
    let x = with_noise(&x, 20.0 + 10.0 * 2f64.log10(), n, rng);
    let cfg = PulseDescribeConfig::default();
    let rate = Rate::hz(STATS_FS).expect("rate");
    let bytes =
        PulseDescribeBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate).expect("bytes");
    let mem: &'static mut [u8] = Box::leak(vec![0u8; bytes + 16].into_boxed_slice());
    let block = PulseDescribeBlock::new(&cfg, rate, &mut ArenaStorage::new(mem)).expect("block");
    DescribeBlockK {
        block,
        name: "pulse_describe_block",
        x,
        n,
        at: 0,
        got: vec![Packet::default(); 64],
        // The pulses after the first noise estimate linear with their slope within 1 %.
        check: |block, x, got| {
            let slope = 0.2 * (STATS_FS as f64) * (STATS_FS as f64) / (PULSE_PERIOD / 2) as f64;
            let r = describe_records(block, x, got);
            let pulses: Vec<_> = r.iter().filter(|v| v["type"] == "pulse").collect();
            pulses.len() >= 4
                && pulses.iter().all(|v| {
                    v["model"] == "linear"
                        && v["slope_hz_s"]
                            .as_f64()
                            .is_some_and(|s| (s / slope - 1.0).abs() < 0.01)
                })
        },
    }
}

/// The samples per symbol of `eye_stats_block`.
const EYE_SPS: usize = 8;

/// `eye_stats_block`: `EyeStatsRealBlock` at its defaults and 125 kBd over binary symbols
/// with a raised-cosine pulse of roll-off 1 at 8 samples per symbol and 20 dB.
pub(crate) fn eye_stats_block(
    rng: &mut Pcg32,
    layout: Layout,
) -> DescribeBlockK<f32, EyeStatsRealBlock<ArenaStorage<'static>>> {
    let n = layout.n.max(1);
    let symbols = DESCRIBE_BUFFER / EYE_SPS;
    let a: Vec<f64> = (0..symbols)
        .map(|_| if rng.next_u32() & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    // The raised cosine of roll-off 1 over 8 symbols each way, the symbols taken cyclically.
    let rc = |t: f64| {
        if (t.abs() - 0.5).abs() < 1e-9 {
            0.5
        } else if t == 0.0 {
            1.0
        } else {
            let p = std::f64::consts::PI * t;
            (p.sin() / p) * p.cos() / (1.0 - 4.0 * t * t)
        }
    };
    let clean: Vec<f64> = (0..DESCRIBE_BUFFER)
        .map(|i| {
            let k = i / EYE_SPS;
            let frac = (i % EYE_SPS) as f64 / EYE_SPS as f64;
            (-8i64..=8)
                .map(|d| {
                    let s = (k as i64 + d).rem_euclid(symbols as i64) as usize;
                    a[s] * rc(frac - d as f64)
                })
                .sum()
        })
        .collect();
    let p = clean.iter().map(|v| v * v).sum::<f64>() / clean.len() as f64;
    let s = (p / 100.0).sqrt();
    let mut x: Vec<f32> = clean.iter().map(|v| (v + s * gauss(rng)) as f32).collect();
    while x.len() < DESCRIBE_BUFFER + n {
        x.extend_from_within(..DESCRIBE_BUFFER);
    }
    let cfg = EyeStatsConfig {
        symbol_rate_hz: STATS_FS as f64 / EYE_SPS as f64,
        ..EyeStatsConfig::default()
    };
    let rate = Rate::hz(STATS_FS).expect("rate");
    let bytes =
        EyeStatsRealBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate).expect("bytes");
    let mem: &'static mut [u8] = Box::leak(vec![0u8; bytes + 16].into_boxed_slice());
    let block = EyeStatsRealBlock::new(&cfg, rate, &mut ArenaStorage::new(mem)).expect("block");
    DescribeBlockK {
        block,
        name: "eye_stats_block",
        x,
        n,
        at: 0,
        got: vec![Packet::default(); 64],
        // Every window an open eye with a rate offset within 100 ppm.
        check: |block, x, got| {
            let r = describe_records(block, x, got);
            r.len() == DESCRIBE_BUFFER / (1024 * EYE_SPS)
                && r.iter().all(|v| {
                    v["open"].as_f64().is_some_and(|o| o > 0.5)
                        && v["rate_ppm"].as_f64().is_some_and(|p| p.abs() < 100.0)
                })
        },
    }
}
