//! Tests of `iq_moments` (K-iq_moments-1): the scalar against `Reference` bit for bit over
//! lengths, shifts and special values, the `CQ15` sums against an independent integer model,
//! the extremes of R100 and the length limit.

#![allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    clippy::many_single_char_names
)]

use sdrk_core::kernels::iq_moments::{
    IQ_MOMENTS_MAX_LEN, IqMoments, IqMomentsParams, IqMomentsSums,
};
use sdrk_core::{C32, CQ15, Error, Q15, Reference};
use sdrk_kernels_scalar::Scalar;

/// Deterministic generator (xorshift64*), uniform in [-1, 1).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next(&mut self) -> f32 {
        let v = self.u64() >> 11;
        (v as f64 / (1u64 << 52) as f64 - 1.0) as f32
    }
}

/// The bits of every figure, so that a NaN compares by its bits too.
fn bits_c32(s: &IqMomentsSums<C32>) -> [u32; 15] {
    [
        s.sum_i.to_bits(),
        s.sum_q.to_bits(),
        s.sum_ii.to_bits(),
        s.sum_qq.to_bits(),
        s.sum_iq.to_bits(),
        s.sum_d1.to_bits(),
        s.sum_d2.to_bits(),
        s.sum_d3.to_bits(),
        s.sum_d4.to_bits(),
        s.min_p.to_bits(),
        s.max_p.to_bits(),
        s.max_abs.to_bits(),
        s.count,
        s.clip,
        s.bad,
    ]
}

/// Noise of the amplitude `a`, with special values at the positions of `special` (every
/// `special`-th sample, rotating through NaN, ±∞, −0 and the full scale).
fn signal(rng: &mut Rng, n: usize, a: f32, special: usize) -> Vec<C32> {
    let extra = [
        C32::new(f32::NAN, 0.25),
        C32::new(0.5, f32::INFINITY),
        C32::new(f32::NEG_INFINITY, -0.5),
        C32::new(-0.0, -0.0),
        C32::new(1.0, -1.0),
        C32::new(f32::MAX, 1.0),
    ];
    (0..n)
        .map(|i| {
            if special > 0 && i % special == special - 1 {
                extra[(i / special) % extra.len()]
            } else {
                C32::new(a * rng.next(), a * rng.next())
            }
        })
        .collect()
}

#[test]
fn c32_is_the_reference_bit_for_bit() {
    let mut rng = Rng::new(7101);
    for &n in &[0usize, 1, 7, 8, 9, 15, 16, 17, 63, 1023, 1024, 4095, 4096] {
        for (a, special) in [(1.0f32, 0usize), (0.01, 0), (1.0, 37), (3.0, 5)] {
            let x = signal(&mut rng, n, a, special);
            for (shift, scale) in [(0.0f32, 1.0f32), (0.6, 1.0 / 0.6), (1e-4, 1e4), (-2.0, 0.5)] {
                for clip in [0.99f32, 0.5, 0.0, f32::INFINITY] {
                    let p = IqMomentsParams::<C32> { shift, scale, clip };
                    let r = Reference.iq_moments(&x, &p).unwrap();
                    let s = Scalar.iq_moments(&x, &p).unwrap();
                    assert_eq!(
                        bits_c32(&s),
                        bits_c32(&r),
                        "n {n} a {a} sp {special} shift {shift}"
                    );
                }
            }
        }
    }
}

/// The exact sums of the components of `x`, the powers in Q30 and the clipped samples.
fn integer_model(x: &[CQ15], clip: u16) -> (i64, i64, i64, i64, i64, u32, u32, u16, u32) {
    let mut s = (0i64, 0i64, 0i64, 0i64, 0i64, u32::MAX, 0u32, 0u16, 0u32);
    for v in x {
        let (re, im) = (i64::from(v.re.0), i64::from(v.im.0));
        s.0 += re;
        s.1 += im;
        s.2 += re * re;
        s.3 += im * im;
        s.4 += re * im;
        let p = u32::try_from(re * re + im * im).unwrap();
        s.5 = s.5.min(p);
        s.6 = s.6.max(p);
        let m = re.unsigned_abs().max(im.unsigned_abs()) as u16;
        s.7 = s.7.max(m);
        s.8 +=
            u32::from(re.unsigned_abs() >= u64::from(clip) || im.unsigned_abs() >= u64::from(clip));
    }
    s
}

#[test]
fn cq15_is_the_reference_and_exact() {
    let mut rng = Rng::new(7102);
    for &n in &[0usize, 1, 7, 8, 9, 1023, 4096] {
        for kind in 0..3 {
            let x: Vec<CQ15> = (0..n)
                .map(|_| {
                    let r = rng.u64();
                    let (re, im) = match kind {
                        0 => (r as i16, (r >> 16) as i16),
                        // Full scale, the corners included.
                        1 => (
                            if r & 1 == 0 { i16::MIN } else { i16::MAX },
                            if r & 2 == 0 { i16::MIN } else { i16::MAX },
                        ),
                        _ => ((r % 64) as i16 - 32, ((r >> 8) % 64) as i16 - 32),
                    };
                    CQ15 {
                        re: Q15(re),
                        im: Q15(im),
                    }
                })
                .collect();
            for clip in [32440u16, 32768, 0, 16384, 1] {
                for (shift, scale) in [(0.0f32, 1.0f32), (0.3, 3.0)] {
                    let p = IqMomentsParams::<CQ15> { shift, scale, clip };
                    let r = Reference.iq_moments(&x, &p).unwrap();
                    let s = Scalar.iq_moments(&x, &p).unwrap();
                    assert_eq!(s, r, "n {n} kind {kind} clip {clip}");
                    let m = integer_model(&x, clip);
                    assert_eq!(
                        (
                            s.sum_i, s.sum_q, s.sum_ii, s.sum_qq, s.sum_iq, s.min_p, s.max_p,
                            s.max_abs, s.clip
                        ),
                        m
                    );
                    assert_eq!((s.count, s.bad), (n as u32, 0));
                }
            }
        }
    }
}

#[test]
fn extremes() {
    let p = IqMomentsParams::<C32> {
        shift: 0.0,
        scale: 1.0,
        clip: 0.99,
    };
    // Empty.
    let e = Scalar.iq_moments(&[], &p).unwrap();
    assert_eq!(bits_c32(&e), bits_c32(&IqMomentsSums::<C32>::empty()));
    assert_eq!(
        (e.min_p, e.max_p, e.max_abs, e.count),
        (f32::INFINITY, 0.0, 0.0, 0)
    );
    // Silence.
    let s = Scalar.iq_moments(&[C32::new(0.0, 0.0); 100], &p).unwrap();
    assert_eq!(
        (s.sum_i, s.sum_ii, s.sum_d1, s.min_p, s.max_p, s.clip, s.bad),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
    );
    // Full scale: p = 2, every sample clipped.
    let f = Scalar.iq_moments(&[C32::new(1.0, -1.0); 100], &p).unwrap();
    assert_eq!(
        (f.min_p, f.max_p, f.max_abs, f.clip, f.sum_d1),
        (2.0, 2.0, 1.0, 100, 200.0)
    );
    // NaN and ±∞ count in `bad` and never enter the extremes; the sums are not finite.
    let x = [
        C32::new(0.5, 0.0),
        C32::new(f32::NAN, 0.0),
        C32::new(0.0, f32::INFINITY),
        C32::new(f32::NEG_INFINITY, 0.0),
    ];
    let b = Scalar.iq_moments(&x, &p).unwrap();
    assert_eq!(
        (b.bad, b.min_p, b.max_p, b.clip),
        (3, 0.25, f32::INFINITY, 2)
    );
    assert!(b.sum_d1.is_nan() || b.sum_d1.is_infinite());
    assert!(b.max_abs.is_infinite());
    // CQ15 full scale: p = 2^31, max_abs 32768.
    let q = IqMomentsParams::<CQ15> {
        shift: 0.0,
        scale: 1.0,
        clip: 32768,
    };
    let c = Scalar
        .iq_moments(
            &[CQ15 {
                re: Q15(i16::MIN),
                im: Q15(i16::MIN),
            }; 9],
            &q,
        )
        .unwrap();
    assert_eq!(
        (c.min_p, c.max_p, c.max_abs, c.clip, c.sum_d1),
        (1 << 31, 1 << 31, 32768, 9, 18.0)
    );
    let ce = Scalar.iq_moments(&[], &q).unwrap();
    assert_eq!((ce.min_p, ce.max_p, ce.count), (u32::MAX, 0, 0));
}

#[test]
fn longer_slices_are_refused() {
    let x = vec![C32::new(0.0, 0.0); IQ_MOMENTS_MAX_LEN + 1];
    let p = IqMomentsParams::<C32> {
        shift: 0.0,
        scale: 1.0,
        clip: 1.0,
    };
    assert!(matches!(
        Scalar.iq_moments(&x, &p),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        Reference.iq_moments(&x, &p),
        Err(Error::InvalidParameter(_))
    ));
    let y = vec![CQ15::default(); IQ_MOMENTS_MAX_LEN + 1];
    let q = IqMomentsParams::<CQ15> {
        shift: 0.0,
        scale: 1.0,
        clip: 1,
    };
    assert!(matches!(
        Scalar.iq_moments(&y, &q),
        Err(Error::InvalidParameter(_))
    ));
}
