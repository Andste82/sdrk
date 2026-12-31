//! Suite cases: the kernel `iq_moments` (`C32` and `CQ15`) and its extreme inputs.
//!
//! The kernel is bit-exact and accelerated by the SIMD backend (the facade delegates to it), so
//! `Scalar` and the facade must give the figures of `Reference`, the `f32` figures bit for bit
//! (a NaN by its class): every length up to 67 and the longest slice, from offsets 0 to 3, with
//! and without a shift, and slices cut from one signal in 20 chunk plans (seed 1123), whose
//! integer sums and counts add up to those of the whole. The signals are noise from `Pcg32`
//! (seed 1122).

#![allow(clippy::cast_possible_truncation)]

use sdrk_core::kernels::iq_moments::{
    IQ_MOMENTS_MAX_LEN, IqMoments, IqMomentsParams, IqMomentsSample, IqMomentsSums,
};
use sdrk_core::{C32, CQ15, Q15, Reference};
use sdrk_kernels::Sdrk;
use sdrk_kernels_scalar::Scalar;
use sdrk_testkit::arena::Arena;
use sdrk_testkit::failure::Failure;
use sdrk_testkit::invariance::ChunkPlan;
use sdrk_testkit::rng::Pcg32;

use super::ensure;

/// The seed of the signals.
const SEED: u64 = 1122;
/// The seed of the chunk plans.
const PLAN_SEED: u64 = 1123;
/// Chunk plans per type.
const PLANS: u64 = 20;
/// Samples per signal: the longest slice and the offsets.
const N: usize = IQ_MOMENTS_MAX_LEN + 4;

/// Equality of the figures; NaN equals NaN.
trait Same: IqMomentsSample {
    fn same(a: &IqMomentsSums<Self>, b: &IqMomentsSums<Self>) -> bool;
    /// The integer figures that add up over slices: count, clip, bad and, for `CQ15`, the sums
    /// of the components.
    fn ints(s: &IqMomentsSums<Self>) -> [i64; 8];
}

fn f(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

impl Same for C32 {
    fn same(a: &IqMomentsSums<C32>, b: &IqMomentsSums<C32>) -> bool {
        let x = [
            a.sum_i, a.sum_q, a.sum_ii, a.sum_qq, a.sum_iq, a.sum_d1, a.sum_d2, a.sum_d3, a.sum_d4,
            a.min_p, a.max_p, a.max_abs,
        ];
        let y = [
            b.sum_i, b.sum_q, b.sum_ii, b.sum_qq, b.sum_iq, b.sum_d1, b.sum_d2, b.sum_d3, b.sum_d4,
            b.min_p, b.max_p, b.max_abs,
        ];
        x.iter().zip(&y).all(|(&p, &q)| f(p, q))
            && (a.count, a.clip, a.bad) == (b.count, b.clip, b.bad)
    }
    fn ints(s: &IqMomentsSums<C32>) -> [i64; 8] {
        [
            i64::from(s.count),
            i64::from(s.clip),
            i64::from(s.bad),
            0,
            0,
            0,
            0,
            0,
        ]
    }
}

impl Same for CQ15 {
    fn same(a: &IqMomentsSums<CQ15>, b: &IqMomentsSums<CQ15>) -> bool {
        let x = [a.sum_d1, a.sum_d2, a.sum_d3, a.sum_d4];
        let y = [b.sum_d1, b.sum_d2, b.sum_d3, b.sum_d4];
        x.iter().zip(&y).all(|(&p, &q)| f(p, q))
            && (a.sum_i, a.sum_q, a.sum_ii, a.sum_qq, a.sum_iq)
                == (b.sum_i, b.sum_q, b.sum_ii, b.sum_qq, b.sum_iq)
            && (a.min_p, a.max_p, a.max_abs) == (b.min_p, b.max_p, b.max_abs)
            && (a.count, a.clip, a.bad) == (b.count, b.clip, b.bad)
    }
    fn ints(s: &IqMomentsSums<CQ15>) -> [i64; 8] {
        [
            i64::from(s.count),
            i64::from(s.clip),
            i64::from(s.bad),
            s.sum_i,
            s.sum_q,
            s.sum_ii,
            s.sum_qq,
            s.sum_iq,
        ]
    }
}

fn get<X>(s: &[X], from: usize, to: usize) -> Result<&[X], Failure> {
    s.get(from..to)
        .ok_or_else(|| Failure::new("iq_moments", "slice range"))
}

/// `Scalar` and the facade against `Reference` on `x`.
fn agree<T: Same>(case: &'static str, x: &[T], p: &IqMomentsParams<T>) -> Result<(), Failure>
where
    Reference: IqMoments<T>,
    Scalar: IqMoments<T>,
    Sdrk: IqMoments<T>,
{
    let want = Reference.iq_moments(x, p)?;
    ensure(T::same(&want, &Scalar.iq_moments(x, p)?), || {
        Failure::new(case, "the scalar differs from the reference")
            .detail(format_args!("n {}", x.len()))
    })?;
    ensure(T::same(&want, &Sdrk.iq_moments(x, p)?), || {
        Failure::new(case, "the facade differs from the reference")
            .detail(format_args!("n {}", x.len()))
    })
}

/// Every length up to 67 and the longest from four offsets, and the chunk plans.
fn lengths<T: Same>(
    case: &'static str,
    x: &[T],
    params: &[IqMomentsParams<T>],
) -> Result<(), Failure>
where
    Reference: IqMoments<T>,
    Scalar: IqMoments<T>,
    Sdrk: IqMoments<T>,
{
    for p in params {
        for off in 0..4 {
            for n in (0..68).chain([1000, IQ_MOMENTS_MAX_LEN]) {
                agree(case, get(x, off, off + n)?, p)?;
            }
        }
    }
    let p = params
        .first()
        .ok_or_else(|| Failure::new(case, "no parameters"))?;
    let whole = T::ints(&Sdrk.iq_moments(get(x, 0, IQ_MOMENTS_MAX_LEN)?, p)?);
    for k in 0..PLANS {
        let mut sizes = ChunkPlan::new(PLAN_SEED * 1000 + k, 700).sizes();
        let (mut pos, mut sum) = (0usize, [0i64; 8]);
        while pos < IQ_MOMENTS_MAX_LEN {
            let n = sizes
                .next()
                .unwrap_or(1)
                .max(1)
                .min(IQ_MOMENTS_MAX_LEN - pos);
            let s = get(x, pos, pos + n)?;
            agree(case, s, p)?;
            for (a, b) in sum.iter_mut().zip(T::ints(&Sdrk.iq_moments(s, p)?)) {
                *a += b;
            }
            pos += n;
        }
        ensure(sum == whole, || {
            Failure::new(case, "the slices do not add up to the whole")
        })?;
    }
    Ok(())
}

pub(super) fn iq_moments_c32(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "iq_moments_c32";
    let mut c = arena.carver();
    let x = c.take::<C32>(N)?;
    let mut rng = Pcg32::new(SEED, 1);
    for v in x.iter_mut() {
        *v = C32::new(0.4 * rng.normal() as f32, 0.4 * rng.normal() as f32);
    }
    let params = [
        IqMomentsParams {
            shift: 0.0,
            scale: 1.0,
            clip: 0.99,
        },
        IqMomentsParams {
            shift: 0.32,
            scale: 1.0 / 0.32,
            clip: 0.5,
        },
    ];
    lengths(CASE, x, &params)
}

pub(super) fn iq_moments_cq15(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "iq_moments_cq15";
    let mut c = arena.carver();
    let x = c.take::<CQ15>(N)?;
    let mut rng = Pcg32::new(SEED, 2);
    let q = |v: f64| Q15((v * 13_000.0).clamp(-32_768.0, 32_767.0) as i16);
    for v in x.iter_mut() {
        *v = CQ15 {
            re: q(rng.normal()),
            im: q(rng.normal()),
        };
    }
    let params = [
        IqMomentsParams {
            shift: 0.0,
            scale: 1.0,
            clip: 32_440,
        },
        IqMomentsParams {
            shift: 0.32,
            scale: 1.0 / 0.32,
            clip: 16_384,
        },
    ];
    lengths(CASE, x, &params)
}

/// Silence, full scale, the corner −32768 − 32768j, NaN, infinities and the largest numbers in
/// every lane of a block, a longer slice (refused), and the figures of an empty slice.
#[allow(
    clippy::many_single_char_names,
    reason = "the inputs, the parameters and the results of the cases"
)]
pub(super) fn extremes_iq_moments(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "extremes_iq_moments";
    const M: usize = 40;
    let mut c = arena.carver();
    let x = c.take::<C32>(IQ_MOMENTS_MAX_LEN + 1)?;
    let y = c.take::<CQ15>(IQ_MOMENTS_MAX_LEN + 1)?;
    let pc = IqMomentsParams::<C32> {
        shift: 0.5,
        scale: 2.0,
        clip: 0.99,
    };
    let pq = IqMomentsParams::<CQ15> {
        shift: 0.5,
        scale: 2.0,
        clip: 32_440,
    };
    let e = Sdrk.iq_moments(&[] as &[C32], &pc)?;
    ensure(
        C32::same(&e, &IqMomentsSums::empty()) && e.min_p == f32::INFINITY,
        || Failure::new(CASE, "an empty C32 slice"),
    )?;
    let e = Sdrk.iq_moments(&[] as &[CQ15], &pq)?;
    ensure(e == IqMomentsSums::empty() && e.min_p == u32::MAX, || {
        Failure::new(CASE, "an empty CQ15 slice")
    })?;
    ensure(
        Sdrk.iq_moments(&*x, &pc).is_err() && Sdrk.iq_moments(&*y, &pq).is_err(),
        || Failure::new(CASE, "a slice longer than the limit was taken"),
    )?;
    for v in [0.0, -0.0, 1.0, -1.0, f32::MAX, f32::MIN_POSITIVE, 1e-45] {
        x.fill(C32::new(v, -v));
        agree(CASE, get(x, 0, IQ_MOMENTS_MAX_LEN)?, &pc)?;
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        for at in 0..17 {
            x.fill(C32::new(0.5, -0.25));
            if let Some(v) = x.get_mut(at) {
                v.im = bad;
            }
            agree(CASE, get(x, 0, M)?, &pc)?;
            let s = Sdrk.iq_moments(get(x, 0, M)?, &pc)?;
            ensure(
                !bad.is_nan() || (s.bad == 1 && s.max_p == 0.3125 && s.min_p == 0.3125),
                || Failure::new(CASE, "a NaN entered an extreme"),
            )?;
        }
    }
    for (re, im) in [
        (i16::MIN, i16::MIN),
        (i16::MAX, i16::MIN),
        (0, 0),
        (i16::MAX, i16::MAX),
    ] {
        y.fill(CQ15 {
            re: Q15(re),
            im: Q15(im),
        });
        agree(CASE, get(y, 0, IQ_MOMENTS_MAX_LEN)?, &pq)?;
    }
    y.fill(CQ15 {
        re: Q15(i16::MIN),
        im: Q15(i16::MIN),
    });
    let s = Sdrk.iq_moments(get(y, 0, IQ_MOMENTS_MAX_LEN)?, &pq)?;
    let n = IQ_MOMENTS_MAX_LEN as i64;
    ensure(
        s.max_p == 1 << 31
            && s.min_p == 1 << 31
            && s.max_abs == 32_768
            && s.sum_ii == n << 30
            && s.sum_i == -n * 32_768
            && s.clip == IQ_MOMENTS_MAX_LEN as u32,
        || Failure::new(CASE, "the corner of CQ15"),
    )
}
