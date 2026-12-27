//! Tests of the kernel `viterbi` and of `convolutional_encode` (seed 916): the rules of
//! `ConvCode::new`, the codes of the test against the coefficients of their generators, the
//! errors and their order, noiseless blocks of every code decoding to their input,
//! all-erasure input, the equality with an exhaustive zero-start maximum-likelihood search, the
//! correction of every pattern of up to `floor((d_free − 1) / 2)` hard errors, the modulo
//! comparison against the exact one, and `Scalar` against `Reference`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use sdrk_core::kernels::conv::{
    ConvCode, ConvolutionalEncode, Viterbi, ViterbiInfo, metric_better,
};
use sdrk_core::{Error, Reference};
use sdrk_kernels_scalar::Scalar;

const SEED: u64 = 916;

/// K = 5, rate 1/4: `1 + D + D^4`, `1 + D^2 + D^3 + D^4`, `1 + D + D^2 + D^4`,
/// `1 + D + D^3 + D^4`.
fn k5_r4() -> ConvCode {
    ConvCode::new(5, &[0b10011, 0b11101, 0b10111, 0b11011], 0).unwrap()
}

/// K = 7, rate 1/4: 133, 171, 145 and 133 octal (the current input bit the most significant
/// tap), bit-reversed into the convention of `ConvCode`.
fn k7_r4() -> ConvCode {
    ConvCode::new(7, &[0o155, 0o117, 0o123, 0o155], 0).unwrap()
}

/// The codes of the test: K = 5 and K = 7 of rate 1/4 and the preset `K7_R2`.
fn codes() -> [ConvCode; 3] {
    [k5_r4(), ConvCode::K7_R2, k7_r4()]
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// `info` random bits followed by the `k − 1` zero tail bits.
fn block(rng: &mut Rng, code: &ConvCode, steps: usize) -> Vec<u8> {
    let tail = code.constraint_length() as usize - 1;
    let mut b: Vec<u8> = (0..steps - tail).map(|_| (rng.next() & 1) as u8).collect();
    b.resize(steps, 0);
    b
}

fn encode(code: &ConvCode, bits: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; code.outputs() * bits.len()];
    Scalar.convolutional_encode(code, bits, &mut out).unwrap();
    out
}

fn decode(be: &dyn Viterbi, code: &ConvCode, soft: &[i8]) -> (Vec<u8>, ViterbiInfo) {
    let steps = soft.len() / code.outputs();
    let mut dec = vec![0u32; steps * code.decision_words()];
    let mut out = vec![0u8; steps];
    let info = be
        .viterbi_zero_tail(code, soft, &mut dec, &mut out)
        .unwrap();
    (out, info)
}

fn hard(coded: &[u8]) -> Vec<i8> {
    coded
        .iter()
        .map(|&c| if c == 1 { 127 } else { -127 })
        .collect()
}

#[test]
fn conv_code_new_rules() {
    assert_eq!(
        ConvCode::new(7, ConvCode::K7_R2.generators(), 0).unwrap(),
        ConvCode::K7_R2
    );
    for k in [0, 1, 2, 10, 16] {
        assert!(
            ConvCode::new(k, &[1 | (1 << 2), 1 | (1 << 2)], 0).is_err(),
            "k {k}"
        );
    }
    for k in 3..=9 {
        let g = 1u16 | (1 << (k - 1));
        assert!(ConvCode::new(k, &[g, g], 0).is_ok());
        assert!(ConvCode::new(k, &[g], 0).is_err());
        assert!(ConvCode::new(k, &[g; 5], 0).is_err());
        assert!(ConvCode::new(k, &[g, g & !1], 0).is_err(), "bit 0 missing");
        assert!(
            ConvCode::new(k, &[g, g & !(1 << (k - 1))], 0).is_err(),
            "bit k-1 missing"
        );
        assert!(
            ConvCode::new(k, &[g, g | (1 << k)], 0).is_err(),
            "bit above k"
        );
        assert!(ConvCode::new(k, &[g, g, g], 0b111).is_ok());
        assert!(
            ConvCode::new(k, &[g, g, g], 0b1000).is_err(),
            "inverted beyond n"
        );
        let c = ConvCode::new(k, &[g, g, g, g], 0b0101).unwrap();
        assert_eq!(c.states(), 1 << (k - 1));
        assert_eq!(c.decision_words(), (1usize << (k - 1)).div_ceil(32));
        assert_eq!(c.inverted(), 0b0101);
    }
}

#[test]
fn codes_give_the_first_output_bits_of_their_generators() {
    // The coefficients of D^0, D^1, ... of the generators: those of `k5_r4`, the octal 171 and
    // 133 (current bit first) and 133, 171, 145, 133 octal.
    let k5 = [
        [1, 1, 0, 0, 1],
        [1, 0, 1, 1, 1],
        [1, 1, 1, 0, 1],
        [1, 1, 0, 1, 1],
    ];
    let o171 = [1, 1, 1, 1, 0, 0, 1];
    let o133 = [1, 0, 1, 1, 0, 1, 1];
    let o145 = [1, 1, 0, 0, 1, 0, 1];
    let want: [(ConvCode, Vec<Vec<u8>>); 3] = [
        (k5_r4(), k5.iter().map(|g| g.to_vec()).collect()),
        (ConvCode::K7_R2, vec![o171.to_vec(), o133.to_vec()]),
        (
            k7_r4(),
            vec![o133.to_vec(), o171.to_vec(), o145.to_vec(), o133.to_vec()],
        ),
    ];
    for (code, gens) in want {
        let k = code.constraint_length() as usize;
        let mut impulse = vec![0u8; k];
        impulse[0] = 1;
        let out = encode(&code, &impulse);
        for (j, step) in out.chunks(code.outputs()).enumerate() {
            let expected: Vec<u8> = gens.iter().map(|g| g[j]).collect();
            assert_eq!(step, &expected[..], "{code:?} step {j}");
        }
    }
}

#[test]
fn encoder_checks_the_length_and_writes_nothing_on_error() {
    let mut out = vec![7u8; 11];
    assert_eq!(
        Scalar.convolutional_encode(&k5_r4(), &[1, 0, 1], &mut out),
        Err(Error::LengthMismatch {
            expected: 12,
            got: 11
        })
    );
    assert!(out.iter().all(|&v| v == 7));
    // The inverted outputs.
    let c = ConvCode::new(3, &[0b111, 0b101], 0b10).unwrap();
    let mut out = [0u8; 2];
    Scalar.convolutional_encode(&c, &[0], &mut out).unwrap();
    assert_eq!(out, [0, 1]);
}

#[test]
fn viterbi_errors_in_order_and_nothing_written() {
    for be in [&Scalar as &dyn Viterbi, &Reference] {
        let code = ConvCode::K7_R2;
        let mut dec = vec![5u32; 4];
        let mut out = vec![9u8; 5];
        // Too few steps comes first, even with a wrong soft length and a short buffer.
        assert!(matches!(
            be.viterbi_zero_tail(&code, &[0; 3], &mut dec, &mut out),
            Err(Error::InvalidParameter(_))
        ));
        let mut out = vec![9u8; 10];
        assert!(matches!(
            be.viterbi_zero_tail(&code, &[0; 19], &mut dec, &mut out),
            Err(Error::LengthMismatch {
                expected: 20,
                got: 19
            })
        ));
        assert!(matches!(
            be.viterbi_zero_tail(&code, &[0; 20], &mut dec, &mut out),
            Err(Error::BufferTooSmall { needed: 20, got: 4 })
        ));
        assert!(dec.iter().all(|&w| w == 5) && out.iter().all(|&v| v == 9));
        // Exactly k - 1 steps decode.
        let mut dec = vec![0u32; 12];
        let mut out = vec![9u8; 6];
        be.viterbi_zero_tail(&code, &[0; 12], &mut dec, &mut out)
            .unwrap();
        assert_eq!(out, [0; 6]);
    }
}

#[test]
fn noiseless_blocks_decode_to_their_input() {
    let mut rng = Rng::new(SEED);
    for code in codes() {
        for i in 0..1000 {
            let steps = 8 + rng.below(80);
            let bits = block(&mut rng, &code, steps);
            let soft = hard(&encode(&code, &bits));
            let (out, info) = decode(&Scalar, &code, &soft);
            assert_eq!(out, bits, "{code:?} block {i}");
            assert!(info.margin > 0);
            if i % 10 == 0 {
                assert_eq!(decode(&Reference, &code, &soft), (out, info));
            }
        }
    }
}

#[test]
fn all_erasures_give_zeros_and_margin_zero() {
    for code in codes() {
        for steps in [code.constraint_length() as usize - 1, 20, 300] {
            let soft = vec![0i8; steps * code.outputs()];
            for be in [&Scalar as &dyn Viterbi, &Reference] {
                let (out, info) = decode(be, &code, &soft);
                assert_eq!(out, vec![0; steps]);
                assert_eq!(info.margin, 0);
            }
        }
    }
}

/// The correlation metric of the zero-start path of `bits` against `soft`.
fn path_metric(code: &ConvCode, bits: &[u8], soft: &[i8]) -> i64 {
    encode(code, bits)
        .iter()
        .zip(soft)
        .map(|(&c, &q)| (2 * i64::from(c) - 1) * i64::from(q))
        .sum()
}

#[test]
fn viterbi_equals_an_exhaustive_maximum_likelihood_search() {
    let mut rng = Rng::new(SEED + 1);
    let steps = 12;
    for code in codes() {
        let tail = code.constraint_length() as usize - 1;
        let info = steps - tail;
        for b in 0..1000 {
            let soft: Vec<i8> = (0..steps * code.outputs())
                .map(|_| rng.next() as i8)
                .collect();
            let (out, _) = decode(&Scalar, &code, &soft);
            assert!(out[info..].iter().all(|&v| v == 0), "tail");
            let mut best = i64::MIN;
            let mut count = 0;
            let mut arg = Vec::new();
            for m in 0..1u32 << info {
                let mut bits: Vec<u8> = (0..info).map(|i| ((m >> i) & 1) as u8).collect();
                bits.resize(steps, 0);
                let p = path_metric(&code, &bits, &soft);
                if p > best {
                    (best, count, arg) = (p, 1, bits);
                } else if p == best {
                    count += 1;
                }
            }
            assert_eq!(path_metric(&code, &out, &soft), best, "{code:?} block {b}");
            if count == 1 {
                assert_eq!(out, arg, "{code:?} block {b}");
            }
        }
    }
}

/// The free distance: the smallest output weight of a path that leaves state 0 and returns
/// to it (Dijkstra over the states).
fn free_distance(code: &ConvCode) -> u32 {
    let states = code.states();
    let mask = (states - 1) as u32;
    let mut dist = vec![u32::MAX; states];
    let first = code.output_bits(1).count_ones();
    dist[1] = first;
    let mut done = vec![false; states];
    let mut best = u32::MAX;
    loop {
        let Some(s) = (0..states)
            .filter(|&s| !done[s] && dist[s] != u32::MAX)
            .min_by_key(|&s| dist[s])
        else {
            return best;
        };
        done[s] = true;
        for u in 0..2u32 {
            let r = ((s as u32) << 1) | u;
            let w = dist[s] + code.output_bits(r).count_ones();
            let next = (r & mask) as usize;
            if next == 0 {
                best = best.min(w);
            } else if w < dist[next] {
                dist[next] = w;
            }
        }
    }
}

#[test]
fn every_pattern_of_up_to_t_hard_errors_is_corrected() {
    let mut rng = Rng::new(SEED + 2);
    for code in codes() {
        let d = free_distance(&code);
        let t = ((d - 1) / 2) as usize;
        assert!(t >= 2, "{code:?} d_free {d}");
        for p in 0..1000 {
            let bits = block(&mut rng, &code, 80);
            let mut soft = hard(&encode(&code, &bits));
            let errors = 1 + rng.below(t);
            let mut flipped = Vec::new();
            while flipped.len() < errors {
                let at = rng.below(soft.len());
                if !flipped.contains(&at) {
                    flipped.push(at);
                    soft[at] = -soft[at];
                }
            }
            assert_eq!(
                decode(&Scalar, &code, &soft).0,
                bits,
                "{code:?} pattern {p}"
            );
        }
    }
    assert_eq!(free_distance(&ConvCode::K7_R2), 10);
}

#[test]
fn the_modulo_comparison_equals_the_exact_one_within_the_bound() {
    let mut rng = Rng::new(SEED + 3);
    for _ in 0..1_000_000 {
        let a = (rng.next() % 2_000_000) as i64 - 1_000_000;
        let spread = (rng.next() % 65_535) as i64 - 32_767;
        let b = a + spread;
        assert_eq!(metric_better(a as i16, b as i16), a > b, "{a} {b}");
        assert_eq!(metric_better(b as i16, a as i16), b > a, "{a} {b}");
    }
}

#[test]
fn scalar_equals_reference_with_extremes() {
    let mut rng = Rng::new(SEED + 4);
    let mut codes = codes().to_vec();
    codes.push(ConvCode::new(3, &[0b111, 0b101], 0b01).unwrap());
    codes.push(ConvCode::new(9, &[0o463, 0o535, 0o733, 0o745], 0b1001).unwrap());
    for code in codes {
        for steps in [code.constraint_length() as usize - 1, 33, 200] {
            let len = steps * code.outputs();
            let inputs: [Vec<i8>; 4] = [
                (0..len).map(|_| rng.next() as i8).collect(),
                vec![-128; len],
                vec![127; len],
                (0..len)
                    .map(|_| if rng.next() & 1 == 1 { 127 } else { -128 })
                    .collect(),
            ];
            for soft in inputs {
                let words = steps * code.decision_words();
                let mut d1 = vec![1u32; words];
                let mut d2 = vec![2u32; words];
                let mut o1 = vec![0u8; steps];
                let mut o2 = vec![1u8; steps];
                let i1 = Scalar
                    .viterbi_zero_tail(&code, &soft, &mut d1, &mut o1)
                    .unwrap();
                let i2 = Reference
                    .viterbi_zero_tail(&code, &soft, &mut d2, &mut o2)
                    .unwrap();
                assert_eq!((d1, o1, i1), (d2, o2, i2), "{code:?} {steps}");
            }
        }
    }
}

#[test]
fn the_public_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ConvCode>();
    assert_send_sync::<ViterbiInfo>();
}
