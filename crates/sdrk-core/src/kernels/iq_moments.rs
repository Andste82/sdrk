//! The moments of a slice of complex samples in one pass: the sums of the components, of their
//! squares and of their product, the sums of the powers of the shifted power, the smallest and
//! the largest power, the largest component and the counts of clipped and of bad samples.

use crate::error::Result;
use crate::types::{C32, CQ15, ComplexSample};

/// The longest slice of [`IqMoments`]: a longer one is `InvalidParameter`. It bounds the sums
/// of `CQ15` so that the integer forms of every level need no wide accumulators per sample.
///
/// ```
/// assert_eq!(sdrk_core::kernels::iq_moments::IQ_MOMENTS_MAX_LEN, 4096);
/// ```
pub const IQ_MOMENTS_MAX_LEN: usize = 4096;

/// The partial sums of every `f32` sum of [`IqMoments`]: sample `i` goes to the partial sum
/// `i mod IQ_MOMENTS_PARTIALS`, the order of `dot_complex` (K-iq_moments-1).
///
/// ```
/// assert_eq!(sdrk_core::kernels::iq_moments::IQ_MOMENTS_PARTIALS, 8);
/// ```
pub const IQ_MOMENTS_PARTIALS: usize = 8;

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::C32 {}
    impl Sealed for super::CQ15 {}
}

/// The complex sample types of [`IqMoments`] with the types of their figures. Sealed:
/// implemented for `C32` and `CQ15`.
pub trait IqMomentsSample: ComplexSample + sealed::Sealed {
    /// The type of the sums of the components, their squares and their product: `f32` for
    /// `C32`, `i64` (exact) for `CQ15`.
    type Sum: Copy + Default + PartialEq + core::fmt::Debug + Send + Sync + 'static;
    /// The type of the power `re^2 + im^2`: `f32` for `C32`, `u32` in Q30 for `CQ15`.
    type Power: Copy + Default + PartialEq + core::fmt::Debug + Send + Sync + 'static;
    /// The type of a component's magnitude and of the clipping threshold: `f32` for `C32`,
    /// `u16` for `CQ15` (so that −32768 has 32768).
    type Abs: Copy + Default + PartialEq + core::fmt::Debug + Send + Sync + 'static;
    /// `min_p` of an empty slice: `+inf` for `C32`, `u32::MAX` for `CQ15`.
    const MIN_P_EMPTY: Self::Power;
}

impl IqMomentsSample for C32 {
    type Sum = f32;
    type Power = f32;
    type Abs = f32;
    const MIN_P_EMPTY: f32 = f32::INFINITY;
}

impl IqMomentsSample for CQ15 {
    type Sum = i64;
    type Power = u32;
    type Abs = u16;
    const MIN_P_EMPTY: u32 = u32::MAX;
}

/// The parameters of [`IqMoments`]: the power moments are those of `d = (p - shift) * scale`;
/// `clip` is the threshold of a clipped component.
///
/// ```
/// use sdrk_core::kernels::iq_moments::IqMomentsParams;
/// use sdrk_core::{C32, CQ15};
/// let p = IqMomentsParams::<C32> { shift: 0.0, scale: 1.0, clip: 0.99 };
/// let q = IqMomentsParams::<CQ15> { shift: 0.0, scale: 1.0, clip: 32440 };
/// assert_eq!((p.clip, q.clip), (0.99, 32440));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IqMomentsParams<T: IqMomentsSample> {
    /// Subtracted from the power before the moments.
    pub shift: f32,
    /// Multiplies the shifted power.
    pub scale: f32,
    /// A sample is clipped when `|re| >= clip` or `|im| >= clip` (`CQ15`: the code, compared
    /// with the components as `u16`).
    pub clip: T::Abs,
}

/// The sums of [`IqMoments`] over one slice.
///
/// ```
/// use sdrk_core::kernels::iq_moments::{IqMomentsSums};
/// use sdrk_core::C32;
/// let s = IqMomentsSums::<C32>::empty();
/// assert_eq!((s.count, s.min_p, s.max_p, s.max_abs), (0, f32::INFINITY, 0.0, 0.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IqMomentsSums<T: IqMomentsSample> {
    /// `Σ re`.
    pub sum_i: T::Sum,
    /// `Σ im`.
    pub sum_q: T::Sum,
    /// `Σ re^2`.
    pub sum_ii: T::Sum,
    /// `Σ im^2`.
    pub sum_qq: T::Sum,
    /// `Σ re im`.
    pub sum_iq: T::Sum,
    /// `Σ d`, `d = (p - shift) * scale`.
    pub sum_d1: f32,
    /// `Σ d^2`.
    pub sum_d2: f32,
    /// `Σ d^3`.
    pub sum_d3: f32,
    /// `Σ d^4`.
    pub sum_d4: f32,
    /// The smallest power (a NaN never enters).
    pub min_p: T::Power,
    /// The largest power (a NaN never enters).
    pub max_p: T::Power,
    /// The largest `max(|re|, |im|)` (a NaN never enters).
    pub max_abs: T::Abs,
    /// The samples of the slice.
    pub count: u32,
    /// The samples with `|re| >= clip` or `|im| >= clip`.
    pub clip: u32,
    /// `C32`: the samples whose power is NaN or infinite (`!(p <= f32::MAX)`); `CQ15`: 0.
    pub bad: u32,
}

impl<T: IqMomentsSample> IqMomentsSums<T> {
    /// The sums of an empty slice: zero sums and counts, `min_p` [`IqMomentsSample::MIN_P_EMPTY`],
    /// `max_p` and `max_abs` zero.
    pub fn empty() -> Self {
        Self {
            sum_i: T::Sum::default(),
            sum_q: T::Sum::default(),
            sum_ii: T::Sum::default(),
            sum_qq: T::Sum::default(),
            sum_iq: T::Sum::default(),
            sum_d1: 0.0,
            sum_d2: 0.0,
            sum_d3: 0.0,
            sum_d4: 0.0,
            min_p: T::MIN_P_EMPTY,
            max_p: T::Power::default(),
            max_abs: T::Abs::default(),
            count: 0,
            clip: 0,
            bad: 0,
        }
    }
}

/// The moments of a slice of complex samples (K-iq_moments-1 to K-iq_moments-3).
pub trait IqMoments<T: IqMomentsSample> {
    /// The sums of `x` (at most [`IQ_MOMENTS_MAX_LEN`] samples, `InvalidParameter` above).
    ///
    /// Per sample `p = re * re + im * im` (`C32`: `f32`, the two products, then their sum, no
    /// fused multiply-add: the bits of `mag_sq`; `CQ15`: the raw values exact in `u32`, at
    /// most `2^31`, then `pf = p as f32 * 2^-30`), `d = (pf - shift) * scale`, `d2 = d * d`,
    /// `d3 = d2 * d`, `d4 = d2 * d2`.
    ///
    /// Bit-exact on every backend and level: each `f32` sum has [`IQ_MOMENTS_PARTIALS`]
    /// partial sums from `+0.0`, sample `i` ascending added to partial `i mod 8`, then
    /// `s[k] = a[k] + a[k + 4]`, `t[k] = s[k] + s[k + 2]`, `t[0] + t[1]`. The `CQ15` sums of
    /// the components are exact in `i64`. `min_p`, `max_p` and `max_abs` take
    /// `if v < m { v } else { m }` and `if v > m { v } else { m }` (`max_abs` over `|re|`,
    /// then `|im|`), so a NaN never enters them and they do not depend on the order; a bad
    /// sample still enters the `f32` sums. An empty slice gives [`IqMomentsSums::empty`].
    fn iq_moments(&self, x: &[T], p: &IqMomentsParams<T>) -> Result<IqMomentsSums<T>>;
}

/// `InvalidParameter` for a slice longer than [`IQ_MOMENTS_MAX_LEN`]. Public for backend crates.
///
/// ```
/// use sdrk_core::kernels::iq_moments::check_iq_moments_len;
/// assert!(check_iq_moments_len(4096).is_ok());
/// assert!(check_iq_moments_len(4097).is_err());
/// ```
pub fn check_iq_moments_len(n: usize) -> Result<()> {
    if n <= IQ_MOMENTS_MAX_LEN {
        Ok(())
    } else {
        Err(crate::error::Error::InvalidParameter(
            "iq_moments takes at most 4096 samples",
        ))
    }
}

/// `pf = p as f32 * 2^-30` of a `CQ15` power `p` in Q30 (the rounding of the conversion, then
/// an exact scaling). Public for backend crates.
///
/// ```
/// use sdrk_core::kernels::iq_moments::q30_to_f32;
/// assert_eq!(q30_to_f32(1 << 31), 2.0);
/// assert_eq!(q30_to_f32(1 << 30), 1.0);
/// ```
#[inline]
pub fn q30_to_f32(p: u32) -> f32 {
    p as f32 * (1.0 / 1_073_741_824.0)
}
