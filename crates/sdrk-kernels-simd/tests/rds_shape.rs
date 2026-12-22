//! `rds_shape` against the scalar (K-rds_shape-6): bit-exact output, the same calls of the bit
//! callback in the same order (the callback records the number of output samples the shaper
//! had asked for when it was called, per call of the kernel), and the same state after every
//! call, at the lowest rate, the rates of the blocks and odd rates, for whole calls, for split
//! calls of random lengths and for every length from 0 to 70 from a new state.
#![allow(clippy::indexing_slicing, clippy::unwrap_used)]

mod common;

use common::Rng;
use sdrk_core::Rate;
use sdrk_core::kernels::rds::{RDS_TABLE_LEN, RdsShape, RdsShapeState, rds_pulse_table};
use sdrk_kernels_scalar::Scalar;
use sdrk_kernels_simd::Simd;

const RATES: [u64; 7] = [4_750, 9_501, 48_000, 171_000, 192_000, 228_000, 1_000_003];

fn table() -> Vec<f32> {
    let mut t = vec![0.0f32; RDS_TABLE_LEN];
    rds_pulse_table(&mut t).unwrap();
    t
}

/// The bits of the cycle `bits` in order; every call is logged with the call of the kernel
/// it belongs to.
struct Source<'a> {
    bits: &'a [i8],
    at: usize,
    log: Vec<(usize, usize)>,
    call: usize,
}

impl Source<'_> {
    fn next(&mut self) -> i8 {
        let b = self.bits[self.at % self.bits.len()];
        self.log.push((self.call, self.at));
        self.at += 1;
        b
    }
}

/// The output, the bit log and the states after every call of a run.
type Trace = (Vec<f32>, Vec<(usize, usize)>, Vec<(u64, u64)>);

/// Runs `k` on the calls of the lengths `lens` and returns the output, the bit log and the
/// state after every call.
fn run<K: RdsShape>(k: &K, t: &[f32], rate: u64, bits: &[i8], lens: &[usize]) -> Trace {
    let mut st = RdsShapeState::new(t, Rate::hz(rate).unwrap()).unwrap();
    let mut src = Source {
        bits,
        at: 0,
        log: Vec::new(),
        call: 0,
    };
    let mut out = Vec::new();
    let mut states = Vec::new();
    for (c, &len) in lens.iter().enumerate() {
        src.call = c;
        let mut o = vec![f32::NAN; len];
        k.rds_shape(&mut st, &mut || src.next(), &mut o).unwrap();
        out.extend_from_slice(&o);
        states.push((st.position(), st.next_bit()));
    }
    (out, src.log, states)
}

fn check(t: &[f32], rate: u64, bits: &[i8], lens: &[usize], what: &str) {
    let (w, wl, ws) = run(&Scalar, t, rate, bits, lens);
    let (g, gl, gs) = run(&Simd, t, rate, bits, lens);
    assert_eq!(wl, gl, "{what}: bit calls");
    assert_eq!(ws, gs, "{what}: states");
    for (k, (a, b)) in w.iter().zip(&g).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}: sample {k}: {a:e} against {b:e}"
        );
    }
}

fn random_bits(rng: &mut Rng, n: usize) -> Vec<i8> {
    (0..n)
        .map(|_| match rng.below(5) {
            0 => -1,
            1 => 1,
            2 => 0,
            3 => 127,
            _ => -128,
        })
        .collect()
}

#[test]
fn whole_calls_are_bit_exact_at_every_rate() {
    let t = table();
    let mut rng = Rng::new(9310);
    let bits = random_bits(&mut rng, 997);
    for rate in RATES {
        check(&t, rate, &bits, &[20_000], &format!("rate={rate}"));
    }
}

#[test]
fn split_calls_are_bit_exact_with_the_same_bit_calls() {
    let t = table();
    let mut rng = Rng::new(9311);
    let bits = random_bits(&mut rng, 501);
    for rate in RATES {
        let lens: Vec<usize> = (0..300).map(|_| rng.below(90)).collect();
        check(&t, rate, &bits, &lens, &format!("rate={rate} split"));
    }
}

#[test]
fn every_short_length_from_a_new_state_is_bit_exact() {
    let t = table();
    let mut rng = Rng::new(9312);
    let bits = random_bits(&mut rng, 64);
    for rate in [4_750, 192_000] {
        for n in 0..=70 {
            check(&t, rate, &bits, &[n, n, 3], &format!("rate={rate} n={n}"));
        }
    }
}

#[test]
fn any_table_is_read_as_the_scalar_reads_it() {
    // Every entry distinct, with signed zeros, denormals and the largest values, so that a
    // wrong index or a wrong neighbour shows.
    let mut rng = Rng::new(9313);
    let mut t: Vec<f32> = (0..RDS_TABLE_LEN)
        .map(|i| (i as f32 + 1.0) * (1.0 + rng.unit() * 1.0e-3))
        .collect();
    t[0] = -0.0;
    t[1] = 1.0e-40;
    t[512] = f32::MAX;
    t[513] = -f32::MAX;
    t[1024] = f32::MIN_POSITIVE;
    let bits = random_bits(&mut rng, 333);
    for rate in RATES {
        check(&t, rate, &bits, &[7_001, 13], &format!("rate={rate} table"));
    }
}
