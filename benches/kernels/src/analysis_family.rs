//! The blocks of signal analysis: `rolloff_estimate_block`, `cumulants_block`,
//! `cumulants_lanes_block`, `modulation_estimate_block`, `cyclic_spectrum_block` and
//! `cyclic_spectrum_lag_block`.
//!
//! | entry | measured | comparison | unit of a "sample" |
//! | --- | --- | --- | --- |
//! | `rolloff_estimate_block` | `RolloffEstimateBlock` (`c32`, 1 MHz, the defaults, the rate given), QPSK with a root-raised-cosine pulse of roll-off 0.35 at 8 samples per symbol, 20 dB | none (`info`) | one input sample |
//! | `cumulants_block` | `CumulantsBlock` (`c32`, the defaults), 16-QAM symbols at 20 dB | none (`info`) | one input symbol |
//! | `cumulants_lanes_block` | `CumulantsLanesBlock` (256 lanes, `group_lanes` 64, the defaults), 16-QAM at 20 dB | none (`info`) | one input lane value |
//! | `modulation_estimate_block` | `ModulationEstimateBlock` (`c32`, 1 MHz, the defaults, the rate given), 16-QAM with a root-raised-cosine pulse of roll-off 0.35 at 8 samples per symbol, 20 dB | none (`info`) | one input sample |
//! | `cyclic_spectrum_block` | `CyclicSpectrumBlock` (`c32`, 1 MHz, the defaults, `fam`), QPSK as above at 10 dB | none (`info`) | one input sample |
//! | `cyclic_spectrum_lag_block` | `CyclicSpectrumLagBlock` (`c32`, 1 MHz, the defaults, `lag`), OFDM of 256 points, a guard of 32 and 192 QPSK carriers at 10 dB in its band | none (`info`) | one input sample |
//!
//! Each entry reads `n` samples (the lane entry `n / 256` steps) per call cyclically from a
//! buffer that repeats without a seam, the state kept across the calls, so the figure is the
//! mean over the calls with the segments, windows, estimates and records spread over them. No
//! library has these blocks; the entries are our own code as information. Accuracy: 999 when
//! the figure read from the buffer from a new block is right (the roll-off within three times
//! its precision of 0.35, the `c42` of 16-QAM within 0.03 of -0.68, the class `qam16`, the
//! first cyclic frequency within one bin of the symbol rate, the first lag the 256 points of
//! the OFDM), else 0.

use std::hint::black_box;

use sdrk_blocks::{
    ArenaStorage, Block, CumulantsBlock, CumulantsConfig, CumulantsLanesBlock,
    CyclicSpectrumBlock, CyclicSpectrumConfig, CyclicSpectrumLagBlock, CyclicSpectrumMethod,
    LanesRef, ModulationClass, ModulationEstimateBlock, ModulationEstimateConfig, Packet,
    RolloffEstimateBlock, RolloffEstimateConfig,
};
use sdrk_core::kernels::constellation::Qam;
use sdrk_kernels::{C32, Rate};

use super::snr_estimate_family::{
    EST_BUFFER, EST_FS, EST_SPS, est_arena, est_noise, est_symbols,
};
use super::{Impl, Kernel, Layout, Pcg32};

/// The OFDM of `cyclic_spectrum_lag_block`: points, guard and active carriers.
const OFDM_N: usize = 256;
const OFDM_GUARD: usize = 32;
const OFDM_ACTIVE: usize = 192;
/// Its buffer: whole symbols, just below [`EST_BUFFER`].
const OFDM_BUFFER: usize = (EST_BUFFER / (OFDM_N + OFDM_GUARD)) * (OFDM_N + OFDM_GUARD);

/// Symbols of `points` shaped by a root-raised-cosine pulse of roll-off 0.35 over 8 symbols
/// at [`EST_SPS`] samples per symbol, with complex noise for `es_n0_db`, at a signal power of
/// 0.1: [`EST_BUFFER`] samples that repeat without a seam (the pulse wraps around).
fn shaped(rng: &mut Pcg32, points: &[C32], es_n0_db: f64) -> Vec<C32> {
    let mut h = vec![0.0f64; sdrk_blocks::design::rrc_len(EST_SPS, 8).expect("rrc")];
    sdrk_blocks::design::rrc(0.35, EST_SPS, 8, &mut h).expect("rrc");
    let mut x = vec![(0.0f64, 0.0f64); EST_BUFFER];
    for k in 0..EST_BUFFER / EST_SPS {
        let p = points[rng.next_u32() as usize % points.len()];
        for (j, &t) in h.iter().enumerate() {
            let at = (k * EST_SPS + j) % EST_BUFFER;
            x[at].0 += f64::from(p.re) * t;
            x[at].1 += f64::from(p.im) * t;
        }
    }
    // The pulse of unit energy: Es = 1 per symbol, N0 per sample.
    let n0 = 10f64.powf(-es_n0_db / 10.0);
    let scale = (0.1 * EST_SPS as f64).sqrt();
    x.iter()
        .map(|&(re, im)| {
            let (a, b) = est_noise(rng, n0);
            C32::new(((re + a) * scale) as f32, ((im + b) * scale) as f32)
        })
        .collect()
}

fn qpsk_points() -> Vec<C32> {
    let q = std::f32::consts::FRAC_1_SQRT_2;
    vec![
        C32::new(q, q),
        C32::new(-q, q),
        C32::new(-q, -q),
        C32::new(q, -q),
    ]
}

fn qam16_points() -> Vec<C32> {
    (0..16).map(|i| Qam::Qam16.point(i)).collect()
}

/// OFDM of [`OFDM_N`] points, a guard of [`OFDM_GUARD`] and [`OFDM_ACTIVE`] QPSK carriers
/// (the half on either side of the unused DC), 10 dB in its band: [`OFDM_BUFFER`] samples of
/// whole symbols.
fn ofdm(rng: &mut Pcg32) -> Vec<C32> {
    let n = OFDM_N;
    let half = OFDM_ACTIVE / 2;
    let carriers: Vec<usize> = (1..=half).chain(n - half..n).collect();
    let (cos, sin): (Vec<f64>, Vec<f64>) = (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            (a.cos(), a.sin())
        })
        .unzip();
    let q = std::f64::consts::FRAC_1_SQRT_2;
    // Unit power per sample.
    let scale = 1.0 / (OFDM_ACTIVE as f64).sqrt();
    let noise = (n as f64 / OFDM_ACTIVE as f64) / 10.0;
    let mut out = Vec::with_capacity(OFDM_BUFFER);
    let mut symbol = vec![(0.0f64, 0.0f64); n];
    while out.len() < OFDM_BUFFER {
        let data: Vec<(f64, f64)> = carriers
            .iter()
            .map(|_| {
                let b = rng.next_u32();
                (
                    if b & 1 == 0 { q } else { -q },
                    if b & 2 == 0 { q } else { -q },
                )
            })
            .collect();
        for (t, s) in symbol.iter_mut().enumerate() {
            let mut acc = (0.0, 0.0);
            for (&k, &(re, im)) in carriers.iter().zip(&data) {
                let i = (k * t) % n;
                acc.0 += re * cos[i] - im * sin[i];
                acc.1 += re * sin[i] + im * cos[i];
            }
            *s = (acc.0 * scale, acc.1 * scale);
        }
        for t in (n - OFDM_GUARD..n).chain(0..n) {
            let (a, b) = est_noise(rng, noise);
            let (re, im) = symbol[t];
            out.push(C32::new(((re + a) * 0.3) as f32, ((im + b) * 0.3) as f32));
        }
    }
    out
}

/// Which block an [`AnalysisBlockK`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Analysis {
    /// `rolloff_estimate_block`.
    Rolloff,
    /// `cumulants_block`.
    Cumulants,
    /// `modulation_estimate_block`.
    Modulation,
    /// `cyclic_spectrum_block`.
    Fam,
    /// `cyclic_spectrum_lag_block`.
    Lag,
}

enum AnBlock {
    Rolloff(RolloffEstimateBlock<ArenaStorage<'static>>),
    Cumulants(CumulantsBlock<ArenaStorage<'static>>),
    Modulation(ModulationEstimateBlock<ArenaStorage<'static>>),
    Fam(CyclicSpectrumBlock<ArenaStorage<'static>>),
    Lag(CyclicSpectrumLagBlock<ArenaStorage<'static>>),
}

fn symbol_rate() -> f64 {
    EST_FS as f64 / EST_SPS as f64
}

impl AnBlock {
    fn new(which: Analysis) -> Self {
        let rate = Rate::hz(EST_FS).expect("rate");
        match which {
            Analysis::Rolloff => {
                let c = RolloffEstimateConfig {
                    symbol_rate_hz: symbol_rate(),
                    ..RolloffEstimateConfig::default()
                };
                let bytes = RolloffEstimateBlock::<ArenaStorage<'static>>::storage_bytes(&c, rate)
                    .expect("bytes");
                Self::Rolloff(
                    RolloffEstimateBlock::new(&c, rate, &mut est_arena(bytes)).expect("block"),
                )
            }
            Analysis::Cumulants => {
                let c = CumulantsConfig::default();
                let bytes =
                    CumulantsBlock::<ArenaStorage<'static>>::storage_bytes(&c, rate).expect("bytes");
                Self::Cumulants(
                    CumulantsBlock::new(&c, rate, &mut est_arena(bytes)).expect("block"),
                )
            }
            Analysis::Modulation => {
                let c = ModulationEstimateConfig {
                    symbol_rate_hz: symbol_rate(),
                    ..ModulationEstimateConfig::default()
                };
                let bytes =
                    ModulationEstimateBlock::<ArenaStorage<'static>>::storage_bytes(&c, rate)
                        .expect("bytes");
                Self::Modulation(
                    ModulationEstimateBlock::new(&c, rate, &mut est_arena(bytes)).expect("block"),
                )
            }
            Analysis::Fam => {
                let c = CyclicSpectrumConfig::default();
                let bytes = CyclicSpectrumBlock::<ArenaStorage<'static>>::storage_bytes(&c, rate)
                    .expect("bytes");
                Self::Fam(CyclicSpectrumBlock::new(&c, rate, &mut est_arena(bytes)).expect("block"))
            }
            Analysis::Lag => {
                let c = CyclicSpectrumConfig {
                    method: CyclicSpectrumMethod::Lag,
                    ..CyclicSpectrumConfig::default()
                };
                let bytes =
                    CyclicSpectrumLagBlock::<ArenaStorage<'static>>::storage_bytes(&c, rate)
                        .expect("bytes");
                Self::Lag(
                    CyclicSpectrumLagBlock::new(&c, rate, &mut est_arena(bytes)).expect("block"),
                )
            }
        }
    }
}

#[inline(never)]
fn an_call(block: &mut AnBlock, x: &[C32], got: &mut [Packet]) -> usize {
    let x = black_box(x);
    let p = match block {
        AnBlock::Rolloff(b) => b.process(x, got),
        AnBlock::Cumulants(b) => b.process(x, got),
        AnBlock::Modulation(b) => b.process(x, got),
        AnBlock::Fam(b) => b.process(x, got),
        AnBlock::Lag(b) => b.process(x, got),
    };
    p.map_or(x.len(), |p| p.consumed)
}

/// The stream blocks of signal analysis at their defaults over `n` samples per call, read
/// cyclically from their buffer, the state kept across the calls.
pub(crate) struct AnalysisBlockK {
    which: Analysis,
    block: AnBlock,
    /// The buffer and then `n` more samples.
    x: Vec<C32>,
    len: usize,
    n: usize,
    at: usize,
    got: Vec<Packet>,
}

impl AnalysisBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, which: Analysis) -> Self {
        let n = layout.n.max(1);
        let mut x = match which {
            Analysis::Rolloff => shaped(rng, &qpsk_points(), 20.0),
            Analysis::Cumulants => est_symbols(rng, &qam16_points(), 20.0, EST_BUFFER),
            Analysis::Modulation => shaped(rng, &qam16_points(), 20.0),
            Analysis::Fam => shaped(rng, &qpsk_points(), 10.0),
            Analysis::Lag => ofdm(rng),
        };
        let len = x.len();
        while x.len() < len + n {
            x.extend_from_within(..len);
        }
        AnalysisBlockK {
            which,
            block: AnBlock::new(which),
            x,
            len,
            n,
            at: 0,
            got: vec![Packet::default(); 64],
        }
    }

    /// Whether the figure after the buffer twice from a new block is right.
    fn right(&mut self) -> bool {
        self.block = AnBlock::new(self.which);
        for _ in 0..2 {
            let mut rest = &self.x[..self.len];
            while !rest.is_empty() {
                let c = an_call(&mut self.block, rest, &mut self.got);
                rest = &rest[c..];
            }
        }
        let bin = EST_FS as f64 / (512.0 * 16.0);
        let ok = match &self.block {
            AnBlock::Rolloff(b) => b.last_figures().is_some_and(|f| {
                matches!((f.rolloff, f.precision), (Some(r), Some(p)) if (r - 0.35).abs() <= 3.0 * p)
            }),
            AnBlock::Cumulants(b) => b
                .last_figures()
                .and_then(|f| f.c42)
                .is_some_and(|c| (c + 0.68).abs() <= 0.03),
            AnBlock::Modulation(b) => b
                .last_figures()
                .is_some_and(|f| f.class == ModulationClass::Qam16),
            AnBlock::Fam(b) => b
                .line_figures(0)
                .is_some_and(|l| (l.alpha_hz - symbol_rate()).abs() <= bin),
            AnBlock::Lag(b) => b.line_figures(0).is_some_and(|l| l.lag as usize == OFDM_N),
        };
        self.block = AnBlock::new(self.which);
        self.at = 0;
        ok
    }
}

impl Kernel for AnalysisBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    let input = &self.x[self.at..self.at + self.n];
                    let consumed = an_call(&mut self.block, input, &mut self.got);
                    self.at = (self.at + consumed.max(1)) % self.len;
                }
                other => unreachable!("the blocks of signal analysis have no {other:?}"),
            }
            black_box(&self.got);
        }
    }

    /// 999 when the figure of the block over the buffer is right, else 0.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if !self.supports(which) {
            return 0.0;
        }
        if self.right() { 999.0 } else { 0.0 }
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

/// The lanes of `cumulants_lanes_block`.
const AN_LANES: usize = 256;

fn cumulants_lanes() -> CumulantsLanesBlock<ArenaStorage<'static>> {
    let c = CumulantsConfig {
        group_lanes: 64,
        ..CumulantsConfig::default()
    };
    let bytes =
        CumulantsLanesBlock::<ArenaStorage<'static>>::storage_bytes(&c, AN_LANES).expect("bytes");
    CumulantsLanesBlock::new(&c, AN_LANES, &mut est_arena(bytes)).expect("block")
}

#[inline(never)]
fn cumulants_lanes_call(
    block: &mut CumulantsLanesBlock<ArenaStorage<'static>>,
    x: &[C32],
    tags: &[u32],
    got: &mut [Packet],
) -> usize {
    let input = LanesRef::new(black_box(x), tags, AN_LANES).expect("lanes");
    block.process(input, got).map_or(tags.len(), |p| p.consumed)
}

/// `cumulants_lanes_block`: 256 lanes of 16-QAM at 20 dB, `group_lanes` 64, the other
/// parameters at their defaults, `n / 256` steps per call read cyclically from a buffer of
/// [`EST_BUFFER`] values.
pub(crate) struct CumulantsLanesBlockK {
    block: CumulantsLanesBlock<ArenaStorage<'static>>,
    x: Vec<C32>,
    tags: Vec<u32>,
    steps: usize,
    at: usize,
    got: Vec<Packet>,
}

impl CumulantsLanesBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let steps = (layout.n / AN_LANES).max(1);
        let mut x = est_symbols(rng, &qam16_points(), 20.0, EST_BUFFER);
        while x.len() < EST_BUFFER + steps * AN_LANES {
            x.extend_from_within(..EST_BUFFER);
        }
        CumulantsLanesBlockK {
            block: cumulants_lanes(),
            x,
            tags: vec![0; EST_BUFFER / AN_LANES + steps],
            steps,
            at: 0,
            got: vec![Packet::default(); 512],
        }
    }
}

impl Kernel for CumulantsLanesBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        let buffer_steps = EST_BUFFER / AN_LANES;
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    let x = &self.x[self.at * AN_LANES..(self.at + self.steps) * AN_LANES];
                    let tags = &self.tags[self.at..self.at + self.steps];
                    let consumed = cumulants_lanes_call(&mut self.block, x, tags, &mut self.got);
                    self.at = (self.at + consumed.max(1)) % buffer_steps;
                }
                other => unreachable!("cumulants_lanes_block has no {other:?}"),
            }
            black_box(&self.got);
        }
    }

    /// 999 when the `c42` of the first group after the buffer from a new block lies within
    /// 0.03 of the -0.68 of 16-QAM, else 0.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if !self.supports(which) {
            return 0.0;
        }
        self.block = cumulants_lanes();
        let steps = EST_BUFFER / AN_LANES;
        // The buffer until the first window has ended.
        for _ in 0..=CumulantsConfig::default().window / steps {
            let mut at = 0;
            while at < steps {
                at += cumulants_lanes_call(
                    &mut self.block,
                    &self.x[at * AN_LANES..EST_BUFFER],
                    &self.tags[at..steps],
                    &mut self.got,
                );
            }
        }
        let got = self.block.group_figures(0).and_then(|g| g.c42);
        self.block = cumulants_lanes();
        self.at = 0;
        if got.is_some_and(|c| (c + 0.68).abs() <= 0.03) {
            999.0
        } else {
            0.0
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
