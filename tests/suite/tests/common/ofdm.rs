//! What the tests of whole OFDM chains share: the receiver of DAB transmission mode I, its bit
//! errors, and the theory of differentially detected QPSK.

use core::f64::consts::FRAC_1_SQRT_2;
use sdrk_blocks::{Block, OfdmDemodBlock, OfdmDemodConfig, Packet};
use sdrk_kernels::{C32, Rate};
use sdrk_proto::dab::MODE_I;
use sdrk_suite::VecStorage;

/// The symbols of a frame that carry bits.
pub const DATA_SYMBOLS: usize = MODE_I.symbols_per_frame - 1;
/// The bits of a frame.
pub const FRAME_BITS: usize = DATA_SYMBOLS * 2 * MODE_I.carriers;

pub fn composite(cfg: &OfdmDemodConfig<'_>) -> OfdmDemodBlock<VecStorage> {
    OfdmDemodBlock::new(cfg, Rate::hz(2_048_000).unwrap(), &mut VecStorage).unwrap()
}

/// All soft bits of `x`, and the packets.
pub fn receive(block: &mut OfdmDemodBlock<VecStorage>, x: &[C32]) -> (Vec<f32>, Vec<Packet>) {
    let mut soft = vec![0.0; FRAME_BITS + 2 * x.len()];
    let mut packets = vec![Packet::default(); 100];
    let p = block.process(x, (&mut soft, &mut packets)).unwrap();
    assert_eq!(p.consumed, x.len());
    soft.truncate(p.produced);
    packets.truncate(block.produced_packets());
    (soft, packets)
}

pub fn errors(soft: &[f32], bits: &[bool]) -> usize {
    assert_eq!(soft.len(), bits.len());
    soft.iter()
        .zip(bits)
        .filter(|(s, b)| (**s > 0.0) != **b)
        .count()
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
pub fn theory(esn0_db: f64) -> f64 {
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
