//! The OFDM receiver on model frames of DAB transmission mode I.
//!
//! The frames carry random bits: the QPSK symbols of EN 300 401 clause 14.5 on the carriers of the
//! frequency interleaving (14.6.1), modulated differentially from symbol to symbol (14.7), an
//! inverse transform and a cyclic prefix, behind a null symbol (14.3). The phases of the first
//! symbol are random multiples of a quarter turn instead of the table of clause 14.3.2, since the
//! receiver sees differences only.
//!
//! - Seed 935, 10 frames: the hard decisions of the chain `to_lanes` -> `fft` ->
//!   `differential_demod` -> `subcarrier_demap` -> `symbol_demap` and of `ofdm_demod` equal the
//!   bits, and the tags count the symbols of each frame.
//! - Seed 936: the bit error rate in white noise against the theory of differentially detected
//!   QPSK; `window_offset` inside the guard interval changes nothing; `frame_start` restarts the
//!   pattern.
#![cfg(feature = "std")]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::large_stack_frames
)]

use core::f64::consts::{FRAC_1_SQRT_2, PI};
use num_complex::Complex64;
use sdrk_blocks::{
    Block, DifferentialDemodConfig, DifferentialDemodLanesBlock, FftBlock, FftConfig, LanesMut,
    LanesRef, OfdmDemodBlock, OfdmDemodConfig, Packet, ParamValue, SubcarrierDemapBlock,
    SubcarrierDemapConfig, SymbolDemapBlock, SymbolDemapConfig, ToLanesBlock, ToLanesConfig,
};
use sdrk_kernels::{C32, Rate};
use sdrk_proto::dab::MODE_I;
use sdrk_suite::VecStorage;
use sdrk_testkit::Pcg32;
use sdrk_testkit::impair::{Awgn, Impairment};

const N: usize = MODE_I.fft_size;
const CARRIERS: usize = MODE_I.carriers;
/// The symbols of a frame that carry bits.
const DATA_SYMBOLS: usize = MODE_I.symbols_per_frame - 1;
/// The bits of a frame.
const FRAME_BITS: usize = DATA_SYMBOLS * 2 * CARRIERS;
const START: u32 = 0x8000_0000;

/// The modulator: frames of random bits, the energy of every carrier behind the transform of the
/// receiver `N`.
struct Source {
    rng: Pcg32,
    /// The bin of the QPSK symbol `n` of a symbol.
    bins: Vec<usize>,
    /// `exp(j 2 pi k / N)`.
    turns: Vec<Complex64>,
}

impl Source {
    fn new(seed: u64) -> Self {
        let i = MODE_I.interleaving;
        let mut p = 0;
        let mut bins = Vec::with_capacity(CARRIERS);
        for _ in 0..i.modulus {
            if (i.keep_min..=i.keep_max).contains(&p) && p != i.skip {
                // Carrier `p - N / 2` in the bins of a transform.
                bins.push((p as usize + N / 2) % N);
            }
            p = (i.a * p + i.c) % i.modulus;
        }
        assert_eq!(bins.len(), CARRIERS);
        let angle = |k: usize| 2.0 * PI * k as f64 / N as f64;
        Self {
            rng: Pcg32::new(seed, 1),
            bins,
            turns: (0..N)
                .map(|k| Complex64::new(angle(k).cos(), angle(k).sin()))
                .collect(),
        }
    }

    /// The inverse transform times `N`, by recursion over the even and the odd bins.
    fn inverse(&self, x: &[Complex64]) -> Vec<Complex64> {
        if let [one] = x {
            return vec![*one];
        }
        let half = x.len() / 2;
        let part = |odd: usize| {
            let bins: Vec<Complex64> = x.iter().skip(odd).step_by(2).copied().collect();
            self.inverse(&bins)
        };
        let (even, odd) = (part(0), part(1));
        let step = N / x.len();
        (0..x.len())
            .map(|n| even[n % half] + self.turns[n * step] * odd[n % half])
            .collect()
    }

    /// One frame and its bits.
    fn frame(&mut self) -> (Vec<Complex64>, Vec<bool>) {
        let mut x = vec![Complex64::default(); MODE_I.null_len];
        let mut bits = Vec::with_capacity(FRAME_BITS);
        let mut z = vec![Complex64::default(); N];
        for bin in &self.bins {
            z[*bin] = self.turns[N / 4 * (self.rng.next_u32() % 4) as usize];
        }
        self.symbol(&z, &mut x);
        for _ in 0..DATA_SYMBOLS {
            let at = bits.len();
            bits.extend((0..2 * CARRIERS).map(|_| self.rng.next_u32() >> 31 == 1));
            let sign = |b: bool| if b { -FRAC_1_SQRT_2 } else { FRAC_1_SQRT_2 };
            for (n, bin) in self.bins.iter().enumerate() {
                z[*bin] *= Complex64::new(sign(bits[at + n]), sign(bits[at + CARRIERS + n]));
            }
            self.symbol(&z, &mut x);
        }
        assert_eq!(x.len(), MODE_I.frame_len());
        (x, bits)
    }

    fn symbol(&self, z: &[Complex64], x: &mut Vec<Complex64>) {
        let mut y = self.inverse(z);
        for v in &mut y {
            *v /= (N as f64).sqrt();
        }
        x.extend_from_slice(&y[N - MODE_I.guard_len..]);
        x.extend_from_slice(&y);
    }
}

fn narrow(x: &[Complex64]) -> Vec<C32> {
    x.iter()
        .map(|v| C32::new(v.re as f32, v.im as f32))
        .collect()
}

fn composite(cfg: &OfdmDemodConfig<'_>) -> OfdmDemodBlock<VecStorage> {
    OfdmDemodBlock::new(cfg, Rate::hz(2_048_000).unwrap(), &mut VecStorage).unwrap()
}

/// All soft bits of `x`, and the packets.
fn receive(block: &mut OfdmDemodBlock<VecStorage>, x: &[C32]) -> (Vec<f32>, Vec<Packet>) {
    let mut soft = vec![0.0; FRAME_BITS + 2 * x.len()];
    let mut packets = vec![Packet::default(); 100];
    let p = block.process(x, (&mut soft, &mut packets)).unwrap();
    assert_eq!(p.consumed, x.len());
    soft.truncate(p.produced);
    packets.truncate(block.produced_packets());
    (soft, packets)
}

fn errors(soft: &[f32], bits: &[bool]) -> usize {
    assert_eq!(soft.len(), bits.len());
    soft.iter()
        .zip(bits)
        .filter(|(s, b)| (**s > 0.0) != **b)
        .count()
}

#[test]
fn ten_frames_come_back() {
    let mut source = Source::new(935);
    let st = &mut VecStorage;
    let mut cut = ToLanesBlock::new(&ToLanesConfig::dab_mode1(), st).unwrap();
    let mut fft = FftBlock::new(&FftConfig::default(), N, st).unwrap();
    let differential = DifferentialDemodConfig {
        reset_on_frame: true,
        ..DifferentialDemodConfig::default()
    };
    let mut diff = DifferentialDemodLanesBlock::new(&differential, N, st).unwrap();
    let mut gather = SubcarrierDemapBlock::new(&SubcarrierDemapConfig::dab_mode1(), N, st).unwrap();
    let rate = Rate::hz(2_400_000).unwrap();
    let mut demap =
        SymbolDemapBlock::<C32, _>::new(&SymbolDemapConfig::dab_mode1(), rate, st).unwrap();
    let mut one = composite(&OfdmDemodConfig::dab_mode1());

    let all = MODE_I.symbols_per_frame;
    let lanes = || (vec![C32::default(); all * N], vec![0u32; all]);
    let ((mut a, mut ta), (mut b, mut tb), (mut c, mut tc)) = (lanes(), lanes(), lanes());
    let mut carriers = vec![C32::default(); DATA_SYMBOLS * CARRIERS];
    let mut soft = vec![0.0f32; FRAME_BITS];
    let mut packets = [Packet::default(); 4];
    for frame in 0..10u64 {
        let (x, bits) = source.frame();
        let x = narrow(&x);
        let out = LanesMut::new(&mut a, &mut ta, N).unwrap();
        let p = cut.process(&x, out).unwrap();
        assert_eq!((p.consumed, p.produced), (x.len(), all));
        let count: Vec<u32> = (0..76).map(|l| if l == 0 { START } else { l }).collect();
        assert_eq!(ta, count, "frame {frame}");
        fft.process(
            LanesRef::new(&a, &ta, N).unwrap(),
            LanesMut::new(&mut b, &mut tb, N).unwrap(),
        )
        .unwrap();
        let p = diff
            .process(
                LanesRef::new(&b, &tb, N).unwrap(),
                LanesMut::new(&mut c, &mut tc, N).unwrap(),
            )
            .unwrap();
        assert_eq!((p.consumed, p.produced), (all, DATA_SYMBOLS));
        let input = LanesRef::new(&c[..DATA_SYMBOLS * N], &tc[..DATA_SYMBOLS], N).unwrap();
        gather
            .process(input, (&mut carriers, &mut packets))
            .unwrap();
        assert_eq!(gather.produced_packets(), 1);
        assert_eq!(packets[0].data(), (START | 1).to_le_bytes());
        assert_eq!(packets[0].index, frame * carriers.len() as u64);
        let p = demap.process(&carriers, &mut soft).unwrap();
        assert_eq!(p.produced, bits.len());
        assert_eq!(errors(&soft, &bits), 0, "frame {frame}");

        let (same, tags) = receive(&mut one, &x);
        assert!(same == soft, "frame {frame}");
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0].data(), (START | 1).to_le_bytes());
        assert_eq!(tags[0].index, frame * FRAME_BITS as u64);
    }
}

/// `I0(z) exp(-z)` from the power series.
fn i0_scaled(z: f64) -> f64 {
    let mut term = (-z).exp();
    let mut sum = term;
    let mut k = 1.0;
    while k < 2.0 * z + 40.0 {
        term *= 0.25 * z * z / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// The bit error rate of Gray coded QPSK with differential detection (Proakis, Digital
/// Communications): `Q1(a, b) - I0(a b) exp(-(a^2 + b^2) / 2) / 2` with
/// `a, b = sqrt(2 g (1 -+ sqrt(1/2)))`, `g = Es / (2 N0)`; the Marcum function by Simpson's rule.
fn theory(esn0_db: f64) -> f64 {
    let g = 10f64.powf(esn0_db / 10.0) / 2.0;
    let a = (2.0 * g * (1.0 - FRAC_1_SQRT_2)).sqrt();
    let b = (2.0 * g * (1.0 + FRAC_1_SQRT_2)).sqrt();
    let f = |x: f64| x * (-(x - a).powi(2) / 2.0).exp() * i0_scaled(a * x);
    let n = 8000;
    let h = 20.0 / f64::from(n);
    let inner: f64 = (1..n)
        .map(|i| f(b + f64::from(i) * h) * if i % 2 == 1 { 4.0 } else { 2.0 })
        .sum();
    let marcum = (f(b) + inner + f(b + 20.0)) * h / 3.0;
    marcum - 0.5 * i0_scaled(a * b) * (-(b - a).powi(2) / 2.0).exp()
}

#[test]
fn the_theory_has_its_known_values() {
    // The same formula with the non-central chi-squared distribution of scipy.
    for (esn0_db, want) in [
        (4.0, 0.130_666_701_461_034_98),
        (12.0, 0.001_282_471_074_761_331_1),
    ] {
        assert!((theory(esn0_db) / want - 1.0).abs() < 1e-9);
    }
}

#[test]
fn the_error_rate_in_noise_is_that_of_the_theory() {
    let mut source = Source::new(936);
    // More frames where the errors are few.
    for (k, (esn0_db, frames)) in [(4.0, 1), (6.0, 1), (8.0, 1), (10.0, 2), (12.0, 6)]
        .into_iter()
        .enumerate()
    {
        // Behind the transform a carrier has the energy N and the noise 2 N sigma^2.
        let sigma = (0.5 / 10f64.powf(esn0_db / 10.0)).sqrt();
        let mut channel = Awgn::new(sigma, 936 + k as u64).unwrap();
        let mut block = composite(&OfdmDemodConfig::dab_mode1());
        let mut wrong = 0;
        for _ in 0..frames {
            let (x, bits) = source.frame();
            let mut noisy = Vec::new();
            channel.process(&x, &mut noisy);
            wrong += errors(&receive(&mut block, &narrow(&noisy)).0, &bits);
        }
        let rate = wrong as f64 / (frames * FRAME_BITS) as f64;
        let ratio = rate / theory(esn0_db);
        assert!(wrong > 1000, "{esn0_db} dB: {wrong} errors");
        // A rate below the theory would be a wrong noise.
        assert!(
            (1.0 / 1.1..=1.1).contains(&ratio),
            "{esn0_db} dB: {rate:e}, {ratio} times the theory"
        );
    }
}

#[test]
fn a_window_inside_the_guard_interval_changes_nothing() {
    let (x, bits) = Source::new(936).frame();
    let x = narrow(&x);
    let want = receive(&mut composite(&OfdmDemodConfig::dab_mode1()), &x);
    let mut cfg = OfdmDemodConfig::dab_mode1();
    cfg.to_lanes.window_offset = -252;
    let got = receive(&mut composite(&cfg), &x);
    assert_eq!(errors(&got.0, &bits), 0);
    assert_eq!(got.1, want.1);
    // The turn of the carriers is the same in every symbol and leaves the differences.
    let scale = want.0.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for (g, w) in got.0.iter().zip(&want.0) {
        assert!((g - w).abs() < 1e-4 * scale, "{g} {w}");
    }
}

#[test]
fn frame_start_restarts_the_pattern() {
    let mut source = Source::new(936);
    let (first, _) = source.frame();
    let (second, bits) = source.frame();
    // The first frame breaks off in the middle of a symbol.
    let cut = 50_001;
    let mut x = narrow(&first[..cut]);
    x.extend(narrow(&second));
    let mut block = composite(&OfdmDemodConfig::dab_mode1());
    let before = receive(&mut block, &x[..40_000]).0.len();
    assert_eq!(before, (40_000 - 2656) / 2552 * 3072 - 3072);
    block
        .set_param("frame_start", ParamValue::I64(cut as i64))
        .unwrap();
    let (soft, tags) = receive(&mut block, &x[40_000..]);
    assert_eq!(errors(&soft, &bits), 0);
    assert_eq!(tags.len(), 1);
    assert_eq!(tags[0].index, before as u64);
}
