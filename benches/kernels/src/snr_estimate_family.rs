//! The SNR estimate and the estimators of signal analysis: `snr_estimate_block`,
//! `snr_estimate_block_svr`, `snr_estimate_blind_block`, `symbol_rate_estimate_block`,
//! `carrier_estimate_block`, `constellation_stats_block` and `constellation_stats_lanes_block`.
//!
//! | entry | measured | comparison | unit of a "sample" |
//! | --- | --- | --- | --- |
//! | `snr_estimate_block` | `SnrEstimateBlock::process` | GNU Radio `mpsk_snr_est_cc` with `SNR_EST_M2M4` (`info`, reference does different work) | one input symbol |
//! | `snr_estimate_block_svr` | `SnrEstimateBlock::process` | GNU Radio `mpsk_snr_est_cc` with `SNR_EST_SVR` (`info`, reference does different work) | one input symbol |
//! | `snr_estimate_blind_block` | `SnrEstimateBlindBlock` (`c32`, window 4096), QPSK symbols at 10 dB | none (`info`) | one input sample |
//! | `symbol_rate_estimate_block` | `SymbolRateEstimateBlock` (`c32`, 1 MHz, the defaults), QPSK with a root-raised-cosine pulse of roll-off 0.35 at 8 samples per symbol, 10 dB | none (`info`) | one input sample |
//! | `carrier_estimate_block` | `CarrierEstimateBlock` (`c32`, 1 MHz, the defaults: `power` 4), the same signal turned by 12.3 kHz | none (`info`) | one input sample |
//! | `constellation_stats_block` | `ConstellationStatsBlock` (`c32`, `qam16`, the defaults), 16-QAM symbols at 25 dB | none (`info`) | one input symbol |
//! | `constellation_stats_lanes_block` | `ConstellationStatsLanesBlock` (256 lanes, `qam16`, `group_lanes` 64, the defaults), 16-QAM at 25 dB | none (`info`) | one input lane value |
//!
//! The estimators read `n` samples (the lane entry `n / 256` steps) per call cyclically from a
//! buffer of 2^18 that repeats without a seam, the state kept across the calls, so the figure is
//! the mean over the calls, with the estimates, windows and records spread over them. No
//! library has these blocks; the entries are our own code as information. Accuracy:
//! `symbol_rate_estimate_block` and `carrier_estimate_block` 999 when the last estimate over the
//! buffer lies within three times its precision of the truth, else 0; the others the SNR of the
//! estimate as a power ratio against the `Es/N0` of the input, as below.
//!
//! The block runs `qam16` (its default) with a window of 4096 symbols on 4096 16-QAM symbols per
//! call at Es/N0 20 dB (unit power, complex Gaussian noise), the estimate carried from call to
//! call, through `process` (the copy of the pass-through and the estimate; GNU Radio copies its
//! input to its output likewise); it has no kernel and no backend, so `ours` and `scalar` run the
//! same code. GNU Radio's block runs the same symbols with `tag_nsamples` 4096 (an estimate per window,
//! as ours) and its default `alpha` 0.001. The work differs (B-snr_estimate-4): GNU Radio's
//! estimators average moments of `|x|` (M2M4: `|x|^2` and `|x|^4`, SVR: `|x|^4` and `|x_n|^2
//! |x_(n-1)|^2`, with a `cabsf` per `abs` of the source, six per symbol for M2M4 and two for SVR)
//! and assume a PSK constellation (kurtosis 1), so they read 16-QAM 13.5 dB low at 20 dB; ours
//! decides every symbol on the grid and sums the error, the decisions and the second and fourth
//! powers. The accuracy is the SNR of the estimate as a power ratio against the true Es/N0, `10
//! log10(rho^2 / (rho_est - rho)^2)`.

use std::hint::black_box;

use cref_sys::GrMpskSnrEstCc;
use sdrk_blocks::{
    ArenaStorage, Block, CarrierEstimateBlock, CarrierEstimateConfig, ConstellationStatsBlock,
    ConstellationStatsConfig, ConstellationStatsLanesBlock, LanesRef, Packet,
    SnrEstimateBlindBlock, SnrEstimateBlock, SnrEstimateConfig, SnrEstimateConstellation,
    SymbolMapConstellation, SymbolRateEstimateBlock, SymbolRateEstimateConfig,
};
use sdrk_core::kernels::constellation::Qam;
use sdrk_kernels::{C32, Rate};

use super::{Impl, Kernel, Layout, Pcg32};

/// The window of ours and the `tag_nsamples` of GNU Radio.
const WINDOW: usize = 4096;
/// Es/N0 of the input in dB.
const ES_N0_DB: f64 = 20.0;
/// GNU Radio's default `alpha` of `mpsk_snr_est_cc`.
const GR_ALPHA: f64 = 0.001;

#[inline(never)]
fn ours_call(b: &mut SnrEstimateBlock<ArenaStorage<'static>>, x: &[C32], y: &mut [C32]) {
    let _ = b.process(black_box(x), y);
}

#[inline(never)]
fn gr_call(gr: &mut GrMpskSnrEstCc, x: &[[f32; 2]], y: &mut [[f32; 2]]) {
    let _ = gr.work(black_box(x), y);
}

fn block() -> SnrEstimateBlock<ArenaStorage<'static>> {
    let cfg = SnrEstimateConfig {
        window: WINDOW,
        ..SnrEstimateConfig::default()
    };
    SnrEstimateBlock::new(
        &cfg,
        Rate::hz(10_000).expect("rate"),
        &mut ArenaStorage::new(&mut []),
    )
    .expect("block")
}

/// `snr_estimate_block` (`svr` false) or `snr_estimate_block_svr` over `n` symbols per call.
pub(crate) struct SnrEstimateBlockK {
    svr: bool,
    ours: SnrEstimateBlock<ArenaStorage<'static>>,
    gr: Option<GrMpskSnrEstCc>,
    x: Vec<C32>,
    /// The output of ours.
    y: Vec<C32>,
    /// The symbols for GNU Radio: the history item (the last symbol) and then `x`.
    gr_in: Vec<[f32; 2]>,
    /// The output of GNU Radio.
    gr_out: Vec<[f32; 2]>,
}

impl SnrEstimateBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, svr: bool) -> Self {
        let q = Qam::Qam16;
        let sd = (10f64.powf(-ES_N0_DB / 10.0) / 2.0).sqrt();
        let mut unit = || (f64::from(rng.next_u32()) + 0.5) / 4_294_967_296.0;
        let x: Vec<C32> = (0..layout.n)
            .map(|_| {
                let p = q.point((unit() * 16.0) as u32);
                // Box-Muller
                let (u, v) = (unit(), unit());
                let r = (-2.0 * u.ln()).sqrt() * sd;
                let t = std::f64::consts::TAU * v;
                C32::new(
                    (f64::from(p.re) + r * t.cos()) as f32,
                    (f64::from(p.im) + r * t.sin()) as f32,
                )
            })
            .collect();
        let mut gr_in = Vec::with_capacity(layout.n + 1);
        let last = x.last().copied().unwrap_or_default();
        gr_in.push([last.re, last.im]);
        gr_in.extend(x.iter().map(|c| [c.re, c.im]));
        SnrEstimateBlockK {
            svr,
            ours: block(),
            gr: GrMpskSnrEstCc::new(svr, WINDOW, GR_ALPHA),
            y: vec![C32::default(); x.len()],
            gr_out: vec![[0.0; 2]; x.len()],
            x,
            gr_in,
        }
    }
}

impl Kernel for SnrEstimateBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => ours_call(&mut self.ours, &self.x, &mut self.y),
                Impl::GnuRadio => gr_call(
                    self.gr.as_mut().expect("gnuradio"),
                    &self.gr_in,
                    &mut self.gr_out,
                ),
                other => unreachable!("snr_estimate has no {other:?}"),
            }
            black_box(&self.ours);
            black_box(&self.y);
            black_box(&self.gr_out);
        }
    }

    /// The SNR of the estimate after eight calls (as a power ratio) against the true Es/N0; 0
    /// when `process` does not pass the input through (ours) or the estimate is not finite.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if !self.supports(which) {
            return 0.0;
        }
        let est = match which {
            Impl::GnuRadio => {
                self.gr = GrMpskSnrEstCc::new(self.svr, WINDOW, GR_ALPHA);
                self.run(which, 8);
                self.gr.as_ref().expect("gnuradio").last_snr()
            }
            _ => {
                self.ours = block();
                self.y.fill(C32::default());
                self.run(which, 8);
                if self.y != self.x {
                    return 0.0;
                }
                self.ours.snr_db()
            }
        };
        let rho = 10f64.powf(ES_N0_DB / 10.0);
        let got = 10f64.powf(est / 10.0);
        if !got.is_finite() {
            return 0.0;
        }
        (10.0 * (rho * rho / ((got - rho) * (got - rho))).log10()).clamp(0.0, 999.0)
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours | Impl::Scalar => true,
            Impl::GnuRadio => self.gr.is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match (which, self.svr) {
            (Impl::Scalar, _) => "sdrk scalar",
            (Impl::GnuRadio, false) => {
                "GNU Radio mpsk_snr_est_cc(SNR_EST_M2M4, 4096, 0.001): the moments |x|^2 and |x|^4 averaged in double, six cabsf per symbol (reference does different work: no decisions, a PSK kurtosis; generic compiler flags)"
            }
            (Impl::GnuRadio, true) => {
                "GNU Radio mpsk_snr_est_cc(SNR_EST_SVR, 4096, 0.001): |x|^4 and |x_n|^2 |x_(n-1)|^2 averaged in double, two cabsf per symbol (reference does different work: no decisions, a PSK constellation; generic compiler flags)"
            }
            _ => "sdrk",
        }
    }
}

/// Samples (symbols, lane values) of the buffers of the estimator entries, read cyclically.
pub(crate) const EST_BUFFER: usize = 1 << 18;
/// The rate of the estimator entries.
pub(crate) const EST_FS: u64 = 1_000_000;
/// Samples per symbol of the shaped QPSK.
pub(crate) const EST_SPS: usize = 8;
/// The frequency offset of `carrier_estimate_block` in cycles per sample, a whole number of
/// cycles in the buffer.
const EST_OFFSET: f64 = 3224.0 / EST_BUFFER as f64;

/// A complex Gaussian value of power `power` (Box-Muller).
pub(crate) fn est_noise(rng: &mut Pcg32, power: f64) -> (f64, f64) {
    let mut unit = || (f64::from(rng.next_u32()) + 0.5) / 4_294_967_296.0;
    let (u, v) = (unit(), unit());
    let r = (-2.0 * u.ln() * power / 2.0).sqrt();
    let t = std::f64::consts::TAU * v;
    (r * t.cos(), r * t.sin())
}

/// Symbols of `points` (one per value) with complex noise for `es_n0_db`, `len` of them: the
/// points have unit mean power.
pub(crate) fn est_symbols(rng: &mut Pcg32, points: &[C32], es_n0_db: f64, len: usize) -> Vec<C32> {
    let power = 10f64.powf(-es_n0_db / 10.0);
    (0..len)
        .map(|_| {
            let p = points[rng.next_u32() as usize % points.len()];
            let (a, b) = est_noise(rng, power);
            C32::new((f64::from(p.re) + a) as f32, (f64::from(p.im) + b) as f32)
        })
        .collect()
}

/// QPSK with a root-raised-cosine pulse of roll-off 0.35 over 8 symbols at [`EST_SPS`]
/// samples per symbol, at 10 dB `Es/N0` and −10 dBFS, turned by `offset` cycles per sample:
/// [`EST_BUFFER`] samples that repeat without a seam (the pulse wraps around).
fn est_shaped(rng: &mut Pcg32, offset: f64) -> Vec<C32> {
    let mut h = vec![0.0f64; sdrk_blocks::design::rrc_len(EST_SPS, 8).expect("rrc")];
    sdrk_blocks::design::rrc(0.35, EST_SPS, 8, &mut h).expect("rrc");
    let symbols = EST_BUFFER / EST_SPS;
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let s: Vec<(f64, f64)> = (0..symbols)
        .map(|_| {
            let b = rng.next_u32();
            (
                if b & 1 == 0 { q } else { -q },
                if b & 2 == 0 { q } else { -q },
            )
        })
        .collect();
    // The pulse of unit energy per symbol: a signal of power 1 / EST_SPS per sample.
    let mut x = vec![(0.0f64, 0.0f64); EST_BUFFER];
    for (k, &(re, im)) in s.iter().enumerate() {
        for (j, &t) in h.iter().enumerate() {
            let at = (k * EST_SPS + j) % EST_BUFFER;
            x[at].0 += re * t;
            x[at].1 += im * t;
        }
    }
    // Es = 1, N0 = Es / 10 per sample; then scaled to a signal power of 0.1.
    let scale = (0.1 * EST_SPS as f64).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &(re, im))| {
            let (a, b) = est_noise(rng, 0.1);
            let p = std::f64::consts::TAU * ((offset * i as f64) % 1.0);
            let (c, d) = (p.cos(), p.sin());
            let (re, im) = (re * c - im * d + a, re * d + im * c + b);
            C32::new((re * scale) as f32, (im * scale) as f32)
        })
        .collect()
}

pub(crate) fn est_arena(bytes: usize) -> ArenaStorage<'static> {
    ArenaStorage::new(Box::leak(vec![0u8; bytes + 64].into_boxed_slice()))
}

/// The SNR of an estimate `got` of `want` as a power ratio, `10 log10(want^2 / (got - want)^2)`
/// in dB from dB values, 0 when it is missing, at most 999.
fn est_snr(want_db: f64, got_db: Option<f64>) -> f64 {
    let Some(got) = got_db.map(|v| 10f64.powf(v / 10.0)) else {
        return 0.0;
    };
    let rho = 10f64.powf(want_db / 10.0);
    (10.0 * (rho * rho / ((got - rho) * (got - rho))).log10()).clamp(0.0, 999.0)
}

/// Which estimator a [`EstimatorBlockK`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Estimator {
    /// `symbol_rate_estimate_block`.
    SymbolRate,
    /// `carrier_estimate_block`.
    Carrier,
    /// `snr_estimate_blind_block`.
    Blind,
    /// `constellation_stats_block`.
    Constellation,
}

/// The stream block of an [`Estimator`].
enum EstBlock {
    SymbolRate(SymbolRateEstimateBlock<ArenaStorage<'static>>),
    Carrier(CarrierEstimateBlock<ArenaStorage<'static>>),
    Blind(SnrEstimateBlindBlock<ArenaStorage<'static>>),
    Constellation(ConstellationStatsBlock<ArenaStorage<'static>>),
}

impl EstBlock {
    fn new(which: Estimator) -> Self {
        let rate = Rate::hz(EST_FS).expect("rate");
        match which {
            Estimator::SymbolRate => {
                let c = SymbolRateEstimateConfig::default();
                let bytes =
                    SymbolRateEstimateBlock::<ArenaStorage<'static>>::storage_bytes(&c, rate)
                        .expect("bytes");
                Self::SymbolRate(
                    SymbolRateEstimateBlock::new(&c, rate, &mut est_arena(bytes)).expect("block"),
                )
            }
            Estimator::Carrier => {
                let c = CarrierEstimateConfig::default();
                let bytes = CarrierEstimateBlock::<ArenaStorage<'static>>::storage_bytes(&c, rate)
                    .expect("bytes");
                Self::Carrier(
                    CarrierEstimateBlock::new(&c, rate, &mut est_arena(bytes)).expect("block"),
                )
            }
            Estimator::Blind => {
                let c = SnrEstimateConfig {
                    constellation: SnrEstimateConstellation::Blind,
                    ..SnrEstimateConfig::default()
                };
                let bytes = SnrEstimateBlindBlock::<ArenaStorage<'static>>::storage_bytes(&c, rate)
                    .expect("bytes");
                Self::Blind(
                    SnrEstimateBlindBlock::new(&c, rate, &mut est_arena(bytes)).expect("block"),
                )
            }
            Estimator::Constellation => {
                let c = ConstellationStatsConfig {
                    constellation: SymbolMapConstellation::Qam16,
                    ..ConstellationStatsConfig::default()
                };
                let bytes =
                    ConstellationStatsBlock::<ArenaStorage<'static>>::storage_bytes(&c, rate)
                        .expect("bytes");
                Self::Constellation(
                    ConstellationStatsBlock::new(&c, rate, &mut est_arena(bytes)).expect("block"),
                )
            }
        }
    }
}

#[inline(never)]
fn est_call(block: &mut EstBlock, x: &[C32], got: &mut [Packet]) -> usize {
    let x = black_box(x);
    let p = match block {
        EstBlock::SymbolRate(b) => b.process(x, got),
        EstBlock::Carrier(b) => b.process(x, got),
        EstBlock::Blind(b) => b.process(x, got),
        EstBlock::Constellation(b) => b.process(x, got),
    };
    p.map_or(x.len(), |p| p.consumed)
}

/// `symbol_rate_estimate_block`, `carrier_estimate_block`, `snr_estimate_blind_block` and
/// `constellation_stats_block`: the block at its defaults over `n` samples per call, read
/// cyclically from a buffer of [`EST_BUFFER`] samples, the state kept across the calls.
pub(crate) struct EstimatorBlockK {
    which: Estimator,
    block: EstBlock,
    /// The buffer and then `n` more samples.
    x: Vec<C32>,
    n: usize,
    at: usize,
    got: Vec<Packet>,
}

impl EstimatorBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, which: Estimator) -> Self {
        let n = layout.n.max(1);
        let mut x = match which {
            Estimator::SymbolRate => est_shaped(rng, 0.0),
            Estimator::Carrier => est_shaped(rng, EST_OFFSET),
            Estimator::Blind => {
                let q = std::f32::consts::FRAC_1_SQRT_2;
                let points = [
                    C32::new(q, q),
                    C32::new(-q, q),
                    C32::new(-q, -q),
                    C32::new(q, -q),
                ];
                est_symbols(rng, &points, 10.0, EST_BUFFER)
            }
            Estimator::Constellation => {
                let points: Vec<C32> = (0..16).map(|i| Qam::Qam16.point(i)).collect();
                est_symbols(rng, &points, 25.0, EST_BUFFER)
            }
        };
        while x.len() < EST_BUFFER + n {
            x.extend_from_within(..EST_BUFFER);
        }
        EstimatorBlockK {
            which,
            block: EstBlock::new(which),
            x,
            n,
            at: 0,
            got: vec![Packet::default(); 64],
        }
    }

    /// The figure of the estimator after the whole buffer from a new block: the rate in Hz, the
    /// offset in Hz, the SNR or the MER in dB, and the precision in Hz of the first two.
    fn figure(&mut self) -> (Option<f64>, Option<f64>) {
        self.block = EstBlock::new(self.which);
        let mut rest = &self.x[..EST_BUFFER];
        while !rest.is_empty() {
            let c = est_call(&mut self.block, rest, &mut self.got);
            rest = &rest[c..];
        }
        let got = match &self.block {
            EstBlock::SymbolRate(b) => b.last_figures().map(|f| (f.rate_hz, f.precision_hz)),
            EstBlock::Carrier(b) => b.last_figures().map(|f| (f.offset_hz, f.precision_hz)),
            EstBlock::Blind(b) => b.last_figures().map(|f| (f.snr_db, None)),
            EstBlock::Constellation(b) => b.last_figures().map(|f| (f.mer_db, None)),
        };
        self.block = EstBlock::new(self.which);
        self.at = 0;
        got.unwrap_or((None, None))
    }
}

impl Kernel for EstimatorBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    let input = &self.x[self.at..self.at + self.n];
                    let consumed = est_call(&mut self.block, input, &mut self.got);
                    self.at = (self.at + consumed.max(1)) % EST_BUFFER;
                }
                other => unreachable!("the estimators have no {other:?}"),
            }
            black_box(&self.got);
        }
    }

    /// `symbol_rate_estimate_block` and `carrier_estimate_block`: 999 when the last estimate
    /// over the buffer lies within three times its precision of the truth, else 0. The other
    /// two: the SNR of the estimate as a power ratio against the `Es/N0` of the input.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if !self.supports(which) {
            return 0.0;
        }
        let (got, precision) = self.figure();
        let near = |want: f64| match (got, precision) {
            (Some(g), Some(p)) if (g - want).abs() <= 3.0 * p => 999.0,
            _ => 0.0,
        };
        match self.which {
            Estimator::SymbolRate => near(EST_FS as f64 / EST_SPS as f64),
            Estimator::Carrier => near(EST_OFFSET * EST_FS as f64),
            Estimator::Blind => est_snr(10.0, got),
            Estimator::Constellation => est_snr(25.0, got),
        }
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

/// The lanes of `constellation_stats_lanes_block`.
const EST_LANES: usize = 256;

/// `constellation_stats_lanes_block`: 256 lanes of 16-QAM at 25 dB, `group_lanes` 64, the other
/// parameters at their defaults, `n / 256` steps per call read cyclically from a buffer of
/// [`EST_BUFFER`] values (one window).
pub(crate) struct ConstellationStatsLanesBlockK {
    block: ConstellationStatsLanesBlock<ArenaStorage<'static>>,
    x: Vec<C32>,
    tags: Vec<u32>,
    steps: usize,
    at: usize,
    got: Vec<Packet>,
}

fn lanes_block() -> ConstellationStatsLanesBlock<ArenaStorage<'static>> {
    let c = ConstellationStatsConfig {
        constellation: SymbolMapConstellation::Qam16,
        group_lanes: 64,
        ..ConstellationStatsConfig::default()
    };
    let bytes = ConstellationStatsLanesBlock::<ArenaStorage<'static>>::storage_bytes(&c, EST_LANES)
        .expect("bytes");
    ConstellationStatsLanesBlock::new(&c, EST_LANES, &mut est_arena(bytes)).expect("block")
}

#[inline(never)]
fn lanes_call(
    block: &mut ConstellationStatsLanesBlock<ArenaStorage<'static>>,
    x: &[C32],
    tags: &[u32],
    got: &mut [Packet],
) -> usize {
    let input = LanesRef::new(black_box(x), tags, EST_LANES).expect("lanes");
    block.process(input, got).map_or(tags.len(), |p| p.consumed)
}

impl ConstellationStatsLanesBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let steps = (layout.n / EST_LANES).max(1);
        let points: Vec<C32> = (0..16).map(|i| Qam::Qam16.point(i)).collect();
        let mut x = est_symbols(rng, &points, 25.0, EST_BUFFER);
        while x.len() < EST_BUFFER + steps * EST_LANES {
            x.extend_from_within(..EST_BUFFER);
        }
        ConstellationStatsLanesBlockK {
            block: lanes_block(),
            x,
            tags: vec![0; EST_BUFFER / EST_LANES + steps],
            steps,
            at: 0,
            got: vec![Packet::default(); 64],
        }
    }
}

impl Kernel for ConstellationStatsLanesBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        let buffer_steps = EST_BUFFER / EST_LANES;
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    let x = &self.x[self.at * EST_LANES..(self.at + self.steps) * EST_LANES];
                    let tags = &self.tags[self.at..self.at + self.steps];
                    let consumed = lanes_call(&mut self.block, x, tags, &mut self.got);
                    self.at = (self.at + consumed.max(1)) % buffer_steps;
                }
                other => unreachable!("constellation_stats_lanes_block has no {other:?}"),
            }
            black_box(&self.got);
        }
    }

    /// The SNR of the MER of the first group after the buffer (one window) twice from a new
    /// block, as a power ratio against the 25 dB of the input.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if !self.supports(which) {
            return 0.0;
        }
        self.block = lanes_block();
        let steps = EST_BUFFER / EST_LANES;
        // The first window only measures: the buffer twice gives the records of the second.
        for _ in 0..2 {
            let mut at = 0;
            while at < steps {
                at += lanes_call(
                    &mut self.block,
                    &self.x[at * EST_LANES..EST_BUFFER],
                    &self.tags[at..steps],
                    &mut self.got,
                );
            }
        }
        // The call that ends the window writes its records; the group of lanes 0 to 63 is the
        // first of them.
        let got = self.block.group_figures(0).and_then(|g| g.mer_db);
        self.block = lanes_block();
        self.at = 0;
        est_snr(25.0, got)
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
