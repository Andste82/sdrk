//! The bit helpers of the convolutional codes (seed 917): `crc_bits` against the byte CRCs and
//! `tetra::CRC` (CRC-16/GENIBUS) against the literal model of formulas 8.14 to 8.18 of
//! EN 300 392-2 (the golden case `crc_bits/tetra`); the mother codes of `tetra` and `dab`
//! against the coefficients of their clauses; the multiplicative interleavers `{120, 11}`, `{216, 101}`
//! and `{432, 103}` as permutations with their inverses, and the rejected multipliers; the
//! puncturing rules of TETRA (`depuncture(puncture(v))`); `Lfsr` against the golden
//! `lfsr/degree32` (formula 8.41) and, with the taps and seeds of `Prbs`, against
//! `Prbs::next_bit`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation
)]

use sdrk_proto::crc::{
    CrcSpec, crc_bits, crc16_ibm_3740, crc16_ibm_sdlc, crc24_fff409, crc32_iso_hdlc,
};
use sdrk_proto::fec::{IndexPuncture, MultiplicativeInterleaver};
use sdrk_proto::lfsr::{Lfsr, additive_descramble_soft, additive_scramble_bits};
use sdrk_proto::prbs::{Poly, Prbs};
use sdrk_proto::{adsb, dab, tetra};
use sdrk_testkit::golden::{self, Array, GoldenCase};

const SEED: u64 = 917;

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
}

fn u8s(c: &GoldenCase, name: &str) -> Vec<u8> {
    match c.array(name).unwrap() {
        Array::U8(v) => v.clone(),
        other => panic!("{name}: u8 expected, got {}", other.dtype()),
    }
}

fn bits_of(spec: &CrcSpec, bytes: &[u8]) -> Vec<u8> {
    bytes.iter().flat_map(|&b| spec.byte_bits(b)).collect()
}

#[test]
fn crc_bits_equals_the_byte_crcs() {
    let mut rng = Rng::new(SEED);
    for len in [0usize, 1, 2, 9, 14, 100, 255] {
        let msg: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        assert_eq!(
            crc_bits(
                &CrcSpec::CRC16_IBM_3740,
                &bits_of(&CrcSpec::CRC16_IBM_3740, &msg)
            ),
            u32::from(crc16_ibm_3740(&msg))
        );
        assert_eq!(
            crc_bits(
                &CrcSpec::CRC16_IBM_SDLC,
                &bits_of(&CrcSpec::CRC16_IBM_SDLC, &msg)
            ),
            u32::from(crc16_ibm_sdlc(&msg))
        );
        assert_eq!(
            crc_bits(
                &CrcSpec::CRC32_ISO_HDLC,
                &bits_of(&CrcSpec::CRC32_ISO_HDLC, &msg)
            ),
            crc32_iso_hdlc(&msg)
        );
        assert_eq!(
            crc_bits(
                &CrcSpec::CRC24_FFF409,
                &bits_of(&CrcSpec::CRC24_FFF409, &msg)
            ),
            crc24_fff409(&msg)
        );
    }
}

#[test]
fn crc_spec_tetra_equals_the_literal_model() {
    let c = golden::load("crc_bits", "tetra").unwrap();
    let bits = u8s(&c, "bits");
    let parity = u8s(&c, "parity");
    let lengths: Vec<usize> = c.params["lengths"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let mut at = 0;
    for (m, &len) in lengths.iter().enumerate() {
        let crc = crc_bits(&tetra::CRC, &bits[at..at + len]);
        let sent: Vec<u8> = (0..16).map(|j| ((crc >> (15 - j)) & 1) as u8).collect();
        assert_eq!(sent, parity[16 * m..16 * m + 16], "K1 = {len}");
        at += len;
    }
    assert_eq!(at, bits.len());
    assert!(CrcSpec::new(0, 1, 0, false, false, 0).is_err());
    let s = CrcSpec::new(16, 0x1_1021, 0x1_FFFF, false, false, 0x1_FFFF).unwrap();
    assert_eq!(s, CrcSpec::CRC16_GENIBUS);
    assert_eq!(tetra::CRC, CrcSpec::CRC16_GENIBUS);
    assert_eq!(adsb::CRC, CrcSpec::CRC24_FFF409);
}

/// The generator `g` (bit `j` the coefficient of `D^j`) as its coefficients of `D^0 … D^(k−1)`.
fn coefficients(g: u16, k: u32) -> Vec<u8> {
    (0..k).map(|j| ((g >> j) & 1) as u8).collect()
}

#[test]
fn mother_codes_have_the_coefficients_of_their_clauses() {
    // EN 300 392-2 clause 8.2.3.1.1: G1 = 1 + D + D^4, G2 = 1 + D^2 + D^3 + D^4,
    // G3 = 1 + D + D^2 + D^4, G4 = 1 + D + D^3 + D^4.
    let want = [
        [1, 1, 0, 0, 1],
        [1, 0, 1, 1, 1],
        [1, 1, 1, 0, 1],
        [1, 1, 0, 1, 1],
    ];
    assert_eq!(tetra::MOTHER_CODE_K, 5);
    for (g, w) in tetra::MOTHER_CODE_GENERATORS.iter().zip(want) {
        assert_eq!(coefficients(*g, 5), w);
    }
    // EN 300 401 clause 11.1: 133, 171, 145 and 133 octal, the current input bit the most
    // significant digit, so the octal digits read from the left are D^0, D^1, ...
    assert_eq!(dab::MOTHER_CODE_K, 7);
    for (g, octal) in dab::MOTHER_CODE_GENERATORS
        .iter()
        .zip([0o133u16, 0o171, 0o145, 0o133])
    {
        let msb_first: Vec<u8> = (0..7).map(|j| ((octal >> (6 - j)) & 1) as u8).collect();
        assert_eq!(coefficients(*g, 7), msb_first);
    }
}

#[test]
fn multiplicative_interleavers_are_permutations_and_invert() {
    for (k, a) in [(120usize, 11usize), (216, 101), (432, 103)] {
        let il = MultiplicativeInterleaver::new(k, a).unwrap();
        assert_eq!((il.k(), il.a()), (k, a));
        let input: Vec<u32> = (0..k as u32).collect();
        let mut out = vec![u32::MAX; k];
        il.interleave(&input, &mut out).unwrap();
        let mut seen = vec![false; k];
        for &v in &out {
            assert!(!seen[v as usize], "{k} {a}");
            seen[v as usize] = true;
        }
        // The rule of clause 8.2.4.1 directly: b4(k') = b3(i), k' = 1 + ((a i) mod K).
        for i in 1..=k {
            assert_eq!(out[(a * i) % k], input[i - 1]);
        }
        let mut back = vec![0u32; k];
        il.deinterleave(&out, &mut back).unwrap();
        assert_eq!(back, input);
        assert!(il.interleave(&input[1..], &mut out).is_err());
        assert!(il.deinterleave(&out, &mut back[1..]).is_err());
    }
    for (k, a) in [(120, 12), (216, 102), (432, 104), (432, 0), (0, 1)] {
        assert!(MultiplicativeInterleaver::new(k, a).is_err(), "{k} {a}");
    }
}

#[test]
fn depuncture_of_puncture_keeps_the_kept_values_and_erases_the_rest() {
    // The rules of clauses 8.2.3.1.2 to 8.2.3.1.6: rate 2/3, rate 1/3, rate 292/432 and
    // rate 148/432 of the TETRA mother code (432 mother bits for the last two).
    let rules = [
        (IndexPuncture::new(&[1, 2, 5], 8, None).unwrap(), 320, 120),
        (
            IndexPuncture::new(&[1, 2, 3, 5, 6, 7], 8, None).unwrap(),
            320,
            240,
        ),
        (
            IndexPuncture::new(&[1, 2, 5], 8, Some(65)).unwrap(),
            4 * 292,
            432,
        ),
        (
            IndexPuncture::new(&[1, 2, 3, 5, 6, 7], 8, Some(35)).unwrap(),
            4 * 148,
            432,
        ),
    ];
    for (p, mother_len, kept_len) in rules {
        let mother: Vec<f32> = (1..=mother_len).map(|v| v as f32).collect();
        let mut kept = vec![0.0f32; kept_len];
        p.puncture(&mother, &mut kept).unwrap();
        let positions: Vec<usize> = (0..kept_len).map(|j| p.mother_index(j)).collect();
        assert!(positions.windows(2).all(|w| w[0] < w[1]));
        assert!(*positions.last().unwrap() < mother_len);
        let mut back = vec![9.0f32; mother_len];
        p.depuncture(&kept, &mut back).unwrap();
        for (i, (&b, &m)) in back.iter().zip(&mother).enumerate() {
            if positions.contains(&i) {
                assert_eq!(b, m);
            } else {
                assert_eq!(b, 0.0);
            }
        }
        // A mother code too short for the last kept value: an error, nothing written.
        let mut short = vec![9.0f32; *positions.last().unwrap()];
        assert!(p.depuncture(&kept, &mut short).is_err());
        assert!(short.iter().all(|&v| v == 9.0));
        assert!(p.puncture(&short, &mut kept).is_err());
    }
}

#[test]
fn lfsr_equals_the_golden_degree32_register() {
    let c = golden::load("lfsr", "degree32").unwrap();
    let want = u8s(&c, "bits");
    let taps = u64::from_str_radix(c.param_str("taps_hex").unwrap(), 16).unwrap();
    let history = u32::from_str_radix(c.param_str("history_hex").unwrap(), 16).unwrap();
    let mut l = Lfsr::new(32, taps, history).unwrap();
    let got: Vec<u8> = (0..want.len()).map(|_| l.next_bit()).collect();
    assert_eq!(got, want);
    // The scrambler XORs that sequence; the soft descrambler flips the same signs.
    let mut bits = vec![1u8; want.len()];
    additive_scramble_bits(&mut Lfsr::new(32, taps, history).unwrap(), &mut bits);
    assert!(bits.iter().zip(&want).all(|(&b, &w)| b == 1 ^ w));
    let mut soft = vec![0.5f32; want.len()];
    soft[3] = 0.0;
    additive_descramble_soft(&mut Lfsr::new(32, taps, history).unwrap(), &mut soft);
    for (i, (&s, &w)) in soft.iter().zip(&want).enumerate() {
        if i == 3 {
            assert!(s == 0.0 && s.is_sign_positive());
        } else {
            assert_eq!(s, if w == 1 { -0.5 } else { 0.5 });
        }
    }
}

#[test]
fn prbs_generators_are_presets_of_lfsr() {
    let mut rng = Rng::new(SEED + 1);
    for poly in [
        Poly::Prbs5,
        Poly::Prbs7,
        Poly::Prbs9,
        Poly::Prbs10,
        Poly::Prbs11,
        Poly::Prbs15,
    ] {
        let n = poly.degree();
        let taps = (1u64 << n) | (1u64 << poly.second_tap());
        for _ in 0..8 {
            let seed = ((rng.next() as u32) & ((1 << n) - 1)) | 1;
            let mut p = Prbs::new(poly, seed).unwrap();
            let mut l = Lfsr::new(n, taps, seed).unwrap();
            for _ in 0..3000 {
                assert_eq!(l.next_bit(), p.next_bit(), "{poly:?} seed {seed}");
            }
            assert_eq!(l.history(), p.state());
        }
    }
}

#[test]
fn lfsr_rejects_invalid_registers() {
    assert!(Lfsr::new(0, 1, 0).is_err());
    assert!(Lfsr::new(33, 1 << 33, 0).is_err());
    assert!(Lfsr::new(5, 0b10_0100 | 1 << 6, 1).is_err());
    let l = Lfsr::new(5, 0b10_0100, 0xFFFF_FFFF).unwrap();
    assert_eq!(
        (l.degree(), l.taps(), l.history()),
        (5, 0b10_0100, 0b1_1111)
    );
}

#[test]
fn the_public_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CrcSpec>();
    assert_send_sync::<Lfsr>();
    assert_send_sync::<MultiplicativeInterleaver>();
    assert_send_sync::<IndexPuncture>();
}
