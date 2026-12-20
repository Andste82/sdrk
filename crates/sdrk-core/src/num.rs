//! Q15 arithmetic and numeric helpers. All rules are exact (see the numeric conventions).

use crate::kernels::dot::DOT_COMPLEX_PARTIALS;
use crate::tables::{COS_F32, COS_Q15, PHASE_UNIT_F32};
use crate::types::{C32, CQ15, Q15};

/// Clamps `x` to `[-32768, 32767]`.
///
/// ```
/// assert_eq!(sdrk_core::num::sat16(40_000), 32767);
/// ```
#[inline]
pub const fn sat16(x: i64) -> i16 {
    if x > 32767 {
        32767
    } else if x < -32768 {
        -32768
    } else {
        x as i16
    }
}

/// `s == 0 -> x`, otherwise `(x + (1 << (s - 1))) >> s` (arithmetic shift, round half up).
/// `s` must be below 63; larger shifts saturate to the sign.
///
/// ```
/// assert_eq!(sdrk_core::num::round_shift(3, 1), 2);
/// assert_eq!(sdrk_core::num::round_shift(-3, 1), -1);
/// ```
#[inline]
pub const fn round_shift(x: i64, s: u32) -> i64 {
    if s == 0 {
        x
    } else if s >= 63 {
        if x < 0 { -1 } else { 0 }
    } else {
        x.saturating_add(1 << (s - 1)) >> s
    }
}

/// `sat16(round_shift(a * b, 15))`; `-1 * -1 = 32767`.
///
/// ```
/// use sdrk_core::{num::q15_mul, Q15};
/// assert_eq!(q15_mul(Q15(16384), Q15(16384)), Q15(8192));
/// assert_eq!(q15_mul(Q15::MIN, Q15::MIN), Q15::MAX);
/// ```
#[inline]
pub const fn q15_mul(a: Q15, b: Q15) -> Q15 {
    Q15(sat16(round_shift(a.0 as i64 * b.0 as i64, 15)))
}

/// Saturating addition.
#[inline]
pub const fn q15_add_sat(a: Q15, b: Q15) -> Q15 {
    Q15(a.0.saturating_add(b.0))
}

/// Saturating subtraction.
#[inline]
pub const fn q15_sub_sat(a: Q15, b: Q15) -> Q15 {
    Q15(a.0.saturating_sub(b.0))
}

/// `floor(x)`, bit for bit the result of `libm::floor` (also for `-0.0`, NaN and the
/// infinities), by the truncating conversion to `i64` and a correction of one below zero.
/// `libm` takes its generic floor on x86-64 and aarch64, an out-of-line call; the conversion is
/// one instruction there (`cvttsd2si`, `fcvtzs`) and keeps the values of a recursion in
/// registers (the strobes of `symbol_sync`, issue #169).
#[inline]
pub fn floor_f64(x: f64) -> f64 {
    // 2^52: from here on every f64 is an integer (and NaN and the infinities fail the test).
    if x.abs() < 4_503_599_627_370_496.0 {
        #[allow(clippy::cast_possible_truncation, reason = "|x| < 2^52 fits an i64")]
        #[allow(clippy::cast_precision_loss, reason = "|t| < 2^52 is exact in f64")]
        let t = x as i64 as f64;
        if t > x {
            t - 1.0
        } else if t == 0.0 {
            // the sign of the zero of `x` (`-0.0` stays `-0.0`, `0.5` gives `+0.0`)
            x * 0.0
        } else {
            t
        }
    } else {
        x
    }
}

/// f64 to Q15: NaN gives 0, otherwise `floor(x * 32768 + 0.5)` clamped to the Q15 range.
#[inline]
pub fn q15_from_f64(x: f64) -> Q15 {
    if x.is_nan() {
        return Q15(0);
    }
    let v = libm::floor(x * 32768.0 + 0.5);
    if v >= 32767.0 {
        Q15(32767)
    } else if v <= -32768.0 {
        Q15(-32768)
    } else {
        Q15(v as i16)
    }
}

/// f64 to a Q2.14 coefficient (scale `2^14`): `floor(x * 16384 + 0.5)`, or `None` if the
/// result is outside `-32768 ..= 32767` or `x` is NaN (so `-2.0` is exact and `+2.0` is
/// rejected).
///
/// ```
/// use sdrk_core::num::q14_from_f64;
/// assert_eq!(q14_from_f64(0.5), Some(8192));
/// assert_eq!(q14_from_f64(-2.0), Some(-32768));
/// assert_eq!(q14_from_f64(2.0), None);
/// ```
#[inline]
pub fn q14_from_f64(x: f64) -> Option<i16> {
    let v = libm::floor(x * 16384.0 + 0.5);
    if (-32768.0..=32767.0).contains(&v) {
        Some(v as i16)
    } else {
        None
    }
}

/// f32 to Q15, computed in f64 (`floor(x * 32768 + 0.5)`, NaN gives 0, saturating).
///
/// ```
/// use sdrk_core::{num::q15_from_f32, Q15};
/// assert_eq!(q15_from_f32(1.0), Q15(32767));
/// assert_eq!(q15_from_f32(f32::NAN), Q15(0));
/// ```
#[inline]
pub fn q15_from_f32(x: f32) -> Q15 {
    q15_from_f64(f64::from(x))
}

/// Complex multiplication with a single rounding and saturation per component.
///
/// ```
/// use sdrk_core::{num::cq15_mul, CQ15, Q15};
/// let j = CQ15 { re: Q15(0), im: Q15(32767) };
/// let x = CQ15 { re: Q15(1000), im: Q15(0) };
/// assert_eq!(cq15_mul(x, j).im, Q15(1000));
/// ```
#[inline]
pub const fn cq15_mul(a: CQ15, b: CQ15) -> CQ15 {
    let (ar, ai, br, bi) = (a.re.0 as i64, a.im.0 as i64, b.re.0 as i64, b.im.0 as i64);
    CQ15 {
        re: Q15(sat16(round_shift(ar * br - ai * bi, 15))),
        im: Q15(sat16(round_shift(ar * bi + ai * br, 15))),
    }
}

/// `a * conj(b)` with a single rounding and saturation per component.
#[inline]
pub const fn cq15_mul_conj(a: CQ15, b: CQ15) -> CQ15 {
    let (ar, ai, br, bi) = (a.re.0 as i64, a.im.0 as i64, b.re.0 as i64, b.im.0 as i64);
    CQ15 {
        re: Q15(sat16(round_shift(ar * br + ai * bi, 15))),
        im: Q15(sat16(round_shift(ai * br - ar * bi, 15))),
    }
}

/// Q30 accumulator: products are summed exactly in `i64`, rounded and saturated once.
///
/// ```
/// use sdrk_core::{num::Acc64, Q15};
/// let mut acc = Acc64::default();
/// acc.mac(Q15(16384), Q15(16384));
/// assert_eq!(acc.finish(), Q15(8192));
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Acc64(pub i64);

impl Acc64 {
    /// Adds the product `a * b` (Q30).
    #[inline]
    pub const fn mac(&mut self, a: Q15, b: Q15) {
        self.0 = self.0.saturating_add(a.0 as i64 * b.0 as i64);
    }

    /// `sat16(round_shift(acc, 15))`.
    #[inline]
    pub const fn finish(self) -> Q15 {
        Q15(sat16(round_shift(self.0, 15)))
    }
}

/// The correctly rounded square root of `x` in single precision (the same value as
/// `libm::sqrtf`: IEEE 754 rounds the square root correctly, so every conforming instruction or
/// library gives the same bits; a negative or NaN `x` gives a NaN).
///
/// With the feature `std` it is `f32::sqrt`, LLVM's own square root (`llvm.sqrt.f32`): the
/// compiler vectorizes loops over it (`vsqrtps`, `fsqrt .4s`, `f32x4.sqrt`) and emits the
/// scalar instruction on every target that has one. Without `std` there is no stable safe way
/// to it in `core` (`core::f32::math::sqrt` is unstable, the `core::arch` intrinsics of x86 and
/// AArch64 need `unsafe` outside a `#[target_feature]` function): there `libm` computes it,
/// which is inline assembly on x86-64 (`sqrtss`) and AArch64 (`fsqrt`) that the compiler
/// cannot vectorize, and software on wasm32 (189 fuel per `agc` sample instead of 25) and the
/// Cortex-M and RISC-V targets (O6b: the `core::arch` square root of wasm32 with `simd128`
/// without `std` is gone; the measured builds have `std`).
///
/// ```
/// assert_eq!(sdrk_core::num::sqrt_f32(2.25), 1.5);
/// ```
#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        libm::sqrtf(x)
    }
}

/// The correctly rounded square root of `x` in double precision (the same value as
/// `libm::sqrt`; `f64::sqrt` with the feature `std`, see [`sqrt_f32`]).
///
/// ```
/// assert_eq!(sdrk_core::num::sqrt_f64(2.25), 1.5);
/// ```
#[inline]
pub fn sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        libm::sqrt(x)
    }
}

/// The exact floor of the square root of `x`.
///
/// An f64 estimate is corrected with exact integer products, so the result is right for
/// every `u64`.
///
/// ```
/// use sdrk_core::num::isqrt_u64;
/// assert_eq!(isqrt_u64(0), 0);
/// assert_eq!(isqrt_u64(15), 3);
/// assert_eq!(isqrt_u64(16), 4);
/// assert_eq!(isqrt_u64(u64::MAX), u32::MAX as u64);
/// ```
pub fn isqrt_u64(x: u64) -> u64 {
    let mut r = sqrt_f64(x as f64) as u64;
    // The estimate is within one of the root; `r * r` is computed in u128 so that the
    // correction cannot overflow near `u64::MAX`.
    while u128::from(r) * u128::from(r) > u128::from(x) {
        r -= 1;
    }
    while u128::from(r + 1) * u128::from(r + 1) <= u128::from(x) {
        r += 1;
    }
    r
}

/// The square root of `s >= 0` rounded to the nearest integer (a tie is impossible for
/// integers): `r = isqrt(s)`, then `r + 1` when `s - r^2 > r`. Not saturated. The rule of
/// `mag` `CQ15` as written in the contract; the kernels compute it in faster forms with the same
/// results, and their tests compare them with it. Public for backend crates and tests.
pub fn round_sqrt(s: i64) -> i64 {
    let s = s.max(0) as u64;
    let r = isqrt_u64(s);
    let rem = s - r * r;
    (r + u64::from(rem > r)) as i64
}

/// Saturating `Q15` negation, `i16::saturating_neg`: `-(-32768) = 32767`, `-x` otherwise.
///
/// The negation of the exact `±1`/`±j` operations (shared conventions §A, introduced in M49)
/// wherever the result is stored as `Q15`. Public for backend crates and tests.
///
/// ```
/// use sdrk_core::{num::q15_neg_sat, Q15};
/// assert_eq!(q15_neg_sat(Q15(-32768)), Q15(32767));
/// assert_eq!(q15_neg_sat(Q15(5)), Q15(-5));
/// ```
#[inline]
pub const fn q15_neg_sat(x: Q15) -> Q15 {
    Q15(x.0.saturating_neg())
}

/// The lane masks of the quadrant map `j^(q & 3)`: `(swap, negate re, negate im)` as `0` or
/// `-1`. Swap where `q & 1`, then negate `re` where `(q ^ (q >> 1)) & 1` and `im` where
/// `(q >> 1) & 1`; this equals the table of [`cq15_quadrant`].
#[inline]
const fn quadrant_masks(q: u32) -> (bool, i32, i32) {
    let swap = q & 1 != 0;
    let neg_re = (((q ^ (q >> 1)) & 1) as i32).wrapping_neg();
    let neg_im = (((q >> 1) & 1) as i32).wrapping_neg();
    (swap, neg_re, neg_im)
}

/// `x` negated (saturating) where `m = -1`, unchanged where `m = 0`: `xor(x, m) - m` in `i32`,
/// which is at most 32768 (the negated -32768) and never below -32767 where it negates, so only
/// the upper limit can clamp (O6c, D3459: one compare and select fewer than the saturating
/// subtraction in `i16`, the same value for every `x` and `m`).
#[inline]
const fn q15_neg_where(x: i16, m: i32) -> i16 {
    let v = ((x as i32) ^ m) - m;
    if v > 32767 { 32767 } else { v as i16 }
}

/// Multiplication by `j^(q & 3)` by exact sign and swap operations (shared conventions §A.1),
/// never by a product. Public for backend crates and tests.
///
/// | `q & 3` | factor | result `(re, im)` |
/// | --- | --- | --- |
/// | 0 | `+1` | `(x.re, x.im)` |
/// | 1 | `+j` | `(−x.im, x.re)` |
/// | 2 | `−1` | `(−x.re, −x.im)` |
/// | 3 | `−j` | `(x.im, −x.re)` |
///
/// Every `−` is [`q15_neg_sat`], so a component −32768 that is negated becomes 32767. The
/// inverse of `q` is `(4 − q) & 3`; the round trip returns `x` exactly except that a
/// component −32768 that is negated on the way (`re` for `q ∈ {2, 3}`, `im` for
/// `q ∈ {1, 2}`) returns as −32767.
///
/// ```
/// use sdrk_core::{num::cq15_quadrant, CQ15, Q15};
/// let x = CQ15 { re: Q15(100), im: Q15(-32768) };
/// assert_eq!(cq15_quadrant(x, 1), CQ15 { re: Q15(32767), im: Q15(100) });
/// assert_eq!(cq15_quadrant(x, 6), CQ15 { re: Q15(-100), im: Q15(32767) });
/// ```
#[inline]
pub fn cq15_quadrant(x: CQ15, q: u32) -> CQ15 {
    let (swap, neg_re, neg_im) = quadrant_masks(q);
    let (re, im) = if swap {
        (x.im.0, x.re.0)
    } else {
        (x.re.0, x.im.0)
    };
    CQ15 {
        re: Q15(q15_neg_where(re, neg_re)),
        im: Q15(q15_neg_where(im, neg_im)),
    }
}

/// Multiplication by `j^(q & 3)` by exact sign and swap operations (shared conventions §A.2),
/// never by a product. Public for backend crates and tests.
///
/// The table of [`cq15_quadrant`] with IEEE negation (only the sign bit flips): exact for every
/// value, `±0`, `±∞` and NaN payloads included, so `±∞` stays `±∞` (never NaN) and a
/// component that is only swapped keeps its bits. The round trip `q`, then `(4 − q) & 3`
/// returns `x` bit for bit.
///
/// ```
/// use sdrk_core::{num::c32_quadrant, C32};
/// let x = C32::new(1.0, f32::INFINITY);
/// let y = c32_quadrant(x, 1);
/// assert_eq!((y.re, y.im), (f32::NEG_INFINITY, 1.0));
/// assert_eq!(c32_quadrant(y, 3), x);
/// ```
#[inline]
pub fn c32_quadrant(x: C32, q: u32) -> C32 {
    // On the 64 bits of the sample (`re` low, `im` high): the swap is a rotation by 32, the
    // negations flip bit 31 (`re`) and bit 63 (`im`), so the scalar code is a handful of
    // integer operations.
    let v = u64::from(x.re.to_bits()) | (u64::from(x.im.to_bits()) << 32);
    let v = if q & 1 != 0 { v.rotate_left(32) } else { v };
    let sign_re = u64::from((q ^ (q >> 1)) & 1) << 31;
    let sign_im = u64::from((q >> 1) & 1) << 63;
    let v = v ^ sign_re ^ sign_im;
    C32::new(f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32))
}

/// The binary chip `1 − 2 (b & 1)` applied to `x` (shared conventions §A.1): `x` for `b = 0`,
/// [`cq15_quadrant`]`(x, 2)` (both components negated, saturating) for `b = 1`. Public for
/// backend crates and tests.
///
/// ```
/// use sdrk_core::{num::cq15_chip, CQ15, Q15};
/// let x = CQ15 { re: Q15(-32768), im: Q15(7) };
/// assert_eq!(cq15_chip(x, 0), x);
/// assert_eq!(cq15_chip(x, 1), CQ15 { re: Q15(32767), im: Q15(-7) });
/// ```
#[inline]
pub fn cq15_chip(x: CQ15, b: u32) -> CQ15 {
    cq15_quadrant(x, (b & 1) << 1)
}

/// The binary chip `1 − 2 (b & 1)` applied to `x` (shared conventions §A.2): `x` for `b = 0`,
/// `(−x.re, −x.im)` by IEEE negation for `b = 1`. Public for backend crates and tests.
///
/// ```
/// use sdrk_core::{num::c32_chip, C32};
/// let y = c32_chip(C32::new(0.0, f32::NEG_INFINITY), 1);
/// assert_eq!(y.re.to_bits(), (-0.0f32).to_bits());
/// assert_eq!(y.im, f32::INFINITY);
/// ```
#[inline]
pub fn c32_chip(x: C32, b: u32) -> C32 {
    c32_quadrant(x, (b & 1) << 1)
}

/// Returns 0.0 when `|x| < 1e-30` (NaN is unchanged), otherwise `x`.
///
/// ```
/// assert_eq!(sdrk_core::num::flush_denormal(1e-31), 0.0);
/// ```
#[inline]
pub fn flush_denormal(x: f32) -> f32 {
    if libm::fabsf(x) < 1e-30 { 0.0 } else { x }
}

/// f64 variant of [`flush_denormal`].
#[inline]
pub fn flush_denormal_f64(x: f64) -> f64 {
    if libm::fabs(x) < 1e-30 { 0.0 } else { x }
}

// The shared math of the kernels: the helpers that the public part of the core (`equalize`)
// and the scalar kernels both use, and the table lookups of the oscillators, one home each
// (R1 step 7).

/// `1.5 * 2^52`: adding it to an `f64` of magnitude below `2^51` rounds to the nearest integer
/// and leaves that integer in two's complement in the low mantissa bits.
const MAGIC: f64 = 6_755_399_441_055_744.0;

/// `2^51`, the magnitude below which [`MAGIC`] gives the integer exactly.
const MAGIC_RANGE: f64 = 2_251_799_813_685_248.0;

/// The phase step `floor(x * k + 0.5)` as `i64`, wrapped into `u32`.
///
/// For `|v| < 2^51` (every finite step of an ordinary signal) the floor is taken without
/// `libm::floor`, whose portable bit manipulation has several data-dependent branches, and
/// without the saturating `f64` to `i64` conversion: `v + MAGIC` rounds to the nearest integer
/// `n`, whose low 32 bits are the wrapped step; where that rounded up (`n > v`) one is
/// subtracted. The result equals `(libm::floor(v) as i64) as u32` bit for bit; larger
/// magnitudes, the infinities and NaN take that formula. Public for backend crates and tests.
#[inline]
pub fn phase_step(x: f64, k: f64) -> u32 {
    match phase_step_fast(x, k) {
        (step, true) => step,
        (_, false) => phase_step_wide(x * k + 0.5),
    }
}

/// The fast path of [`phase_step`] without a branch: the step and whether `|x k + 0.5|` lies in
/// its range (`false` for NaN); outside the range the step is meaningless. Public for backend
/// crates (the runs of `fm_mod` take it for a whole run without a branch) and tests.
#[inline]
pub fn phase_step_fast(x: f64, k: f64) -> (u32, bool) {
    let v = x * k + 0.5;
    let m = v + MAGIC;
    let up = u32::from(m - MAGIC > v);
    (
        (m.to_bits() as u32).wrapping_sub(up),
        libm::fabs(v) < MAGIC_RANGE,
    )
}

/// [`phase_step`] of `v = x * k + 0.5` outside the range of the fast path.
#[cold]
#[inline(never)]
fn phase_step_wide(v: f64) -> u32 {
    (libm::floor(v) as i64) as u32
}

/// One turn of the `u32` phase, `2^32`.
const TURN: f64 = 4_294_967_296.0;

/// `v.clamp(-limit, limit)` for a limit that is not negative, as two selects (a NaN cannot
/// occur: `freq` and `ki e` are finite).
#[inline]
fn clamp_f32(v: f32, limit: f32) -> f32 {
    let v = if v > limit { limit } else { v };
    if v < -limit { -limit } else { v }
}

/// `clamp_f32(flush_denormal(t), limit)` with the test of the flush beside the clamp instead
/// of before it: a flushed `t` is 0, and the clamp of 0 is 0 for every limit that is not
/// negative, so `flush ? 0 : clamp(t)` is the same value, one select after the clamp on the
/// chain from symbol to symbol instead of the whole flush (D1100).
#[inline]
fn flush_clamp(t: f32, limit: f32) -> f32 {
    let flushed = flush_denormal(t) == 0.0;
    let c = clamp_f32(t, limit);
    if flushed { 0.0 } else { c }
}

/// The integrator `clamp_f32(flush_denormal(t), limit)`: inside the limit and above the flush
/// threshold (the case of a running loop) it is `t` itself, so the common case takes `t` after
/// one well-predicted branch and the selects of `flush_clamp` leave the chain from symbol to
/// symbol (D1100). The integrators of `costas` and of the phase loop of `equalize`. Public for
/// backend crates and tests.
#[inline]
pub fn integrate(t: f32, limit: f32) -> f32 {
    let a = libm::fabsf(t);
    if a <= limit && a >= 1e-30 {
        t
    } else {
        flush_clamp(t, limit)
    }
}

/// The detector value of a non-finite `e` (D603), out of line: the phase detectors of `costas`
/// and `equalize`. Public for backend crates and tests.
#[cold]
#[inline(never)]
pub fn not_finite() -> f32 {
    0.0
}

/// The phase step `(floor(f64(v) 2^32 + 0.5) as i64) as u32` of the contract, from the bits of
/// the `f32` `v` with integer operations (D1100). `v = +-m 2^(exp - 150)` with the 24-bit
/// significand `m`, so `X = v 2^32 = S 2^-(157 - exp)` with `S = +-(m << 39)` (`|S| < 2^63`);
/// `X` and `X + 0.5` are exact in `f64` wherever the step can be other than 0 (`X + 0.5` loses
/// bits only for `X < 2^-30`). With the arithmetic shift, `q = S >> (156 - exp)` is
/// `floor(2 X)` for both signs, and `floor(X + 0.5) = floor((2 X + 1) / 2) = (q + 1) >> 1`. The
/// shift is capped at 63: for `exp < 94` (`|X| < 0.5`, zero and the subnormals with their
/// wrong leading bit included) `q` is 0 or -1 and the step 0, as the formula gives. Exponents
/// above 140 (`|v| >= 2^14`, where `X` reaches `2^46`), the infinities and NaN take
/// [`phase_step`]. One form on every target (O6b; wasm32 took the `f64` form of
/// [`phase_step`]). Public for backend crates and tests.
#[inline]
pub fn phase_step_f32(v: f32) -> u32 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp > 140 {
        return phase_step(f64::from(v), TURN);
    }
    let m = (i64::from((bits & 0x7F_FFFF) | 0x80_0000)) << 39;
    let s = if bits >> 31 == 0 { m } else { -m };
    let q = s >> (156 - exp).min(63);
    ((q + 1) >> 1) as u32
}

/// The final sum of the eight partial sums of `dot_complex` (the tree of the contract), also
/// that of the filter of `equalize`. Public for backend crates and tests.
#[inline]
pub fn dot_complex_tree(a: [f32; DOT_COMPLEX_PARTIALS]) -> f32 {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = a;
    let (s0, s1, s2, s3) = (a0 + a4, a1 + a5, a2 + a6, a3 + a7);
    (s0 + s2) + (s1 + s3)
}

/// The cosine of the phase `p` from [`COS_F32`] with linear interpolation, in f32 without FMA.
/// `None` never occurs (the index is at most 4095 and the table has 4097 entries). Public for
/// backend crates and tests.
#[inline]
pub fn interp_f32(p: u32) -> Option<f32> {
    let idx = (p >> 20) as usize;
    let f = (p & 0xF_FFFF) as f32 * (1.0 / 1_048_576.0);
    let a = *COS_F32.get(idx)?;
    let b = *COS_F32.get(idx + 1)?;
    Some(a + (b - a) * f)
}

/// `(cos, sin)` of the phase `p` as [`interp_f32`] gives them for `p` and `p - 2^30` (a
/// quarter turn), with the fraction computed once: `p - 2^30` has the same low 20 bits and the
/// table index `(idx + 3072) mod 4096` of the top 12 bits. Public for backend crates and tests.
#[inline]
pub fn interp_f32_pair(p: u32) -> Option<(f32, f32)> {
    let idx = (p >> 20) as usize;
    let sidx = (idx + 3072) & 4095;
    let f = (p & 0xF_FFFF) as f32 * (1.0 / 1_048_576.0);
    let a = *COS_F32.get(idx)?;
    let b = *COS_F32.get(idx + 1)?;
    let sa = *COS_F32.get(sidx)?;
    let sb = *COS_F32.get(sidx + 1)?;
    Some((a + (b - a) * f, sa + (sb - sa) * f))
}

/// `(cos, sin)` of the phase for the `C32` oscillator of `rotate` and `oscillate`: the
/// second-order Taylor step from the table point below the phase, in f32 without FMA.
///
/// With `C = COS_F32[i]` and `S = COS_F32[(i + 3072) mod 4096]` (`cos a`, `sin a` of the table
/// point `a` of the top 12 bits `i` of the phase) and `d` the angle of the low 20 bits
/// (`(phase & 0xF_FFFF) * PHASE_UNIT_F32`, at most `2 pi / 4096`), `h = d / 2`:
///
/// `cos(a + d) = C - d (S + C h)`, `sin(a + d) = S + d (C - S h)`
///
/// up to the third-order terms `d^3 / 6` (below `6e-10`). The table values and the final
/// rounding limit the error (about 150 dB against the exact phasor, against 133 dB of the
/// linear interpolation [`interp_f32_pair`]), and two table reads replace four. Public for
/// backend crates and tests.
#[inline]
pub fn nco_f32(phase: u32) -> Option<(f32, f32)> {
    let idx = (phase >> 20) as usize;
    let sidx = (idx + 3072) & 4095;
    let d = (phase & 0xF_FFFF) as f32 * PHASE_UNIT_F32;
    let h = d * 0.5;
    let c = *COS_F32.get(idx)?;
    let s = *COS_F32.get(sidx)?;
    Some((c - d * (s + c * h), s + d * (c - s * h)))
}

/// The sine of [`nco_f32`] alone (the imaginary part of `oscillate`, bit for bit): the encoders
/// of `stereo_encode` and `stereo_encode_rds` need no cosine. Public for backend crates and
/// tests.
#[inline]
pub fn nco_sin_f32(phase: u32) -> Option<f32> {
    let idx = (phase >> 20) as usize;
    let sidx = (idx + 3072) & 4095;
    let d = (phase & 0xF_FFFF) as f32 * PHASE_UNIT_F32;
    let h = d * 0.5;
    let c = *COS_F32.get(idx)?;
    let s = *COS_F32.get(sidx)?;
    Some(s + d * (c - s * h))
}

/// The cosine of the phase `p` from [`COS_Q15`], `sat16(a + round_shift((b - a) f15, 15))` of the
/// contract, in `i32`: the product cannot overflow (`|b - a| < 2^16`, `f15 < 2^15`), and the
/// result lies between `a` and `b`, so the saturation never acts. This avoids the 64-bit
/// multiplications on 32-bit targets and the sign extensions and the two comparisons of the
/// saturation (data-dependent branches on x86-64) on 64-bit targets. Public for backend crates
/// and tests.
#[inline]
pub fn interp_q15(p: u32) -> Option<i32> {
    let idx = (p >> 20) as usize;
    let f15 = ((p >> 5) & 0x7FFF) as i32;
    match COS_Q15.get(idx..idx + 2) {
        Some(&[a, b]) => {
            let (a, b) = (i32::from(a), i32::from(b));
            Some(a + (((b - a) * f15 + (1 << 14)) >> 15))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)]

    use super::{
        MAGIC_RANGE, TURN, clamp_f32, floor_f64, flush_clamp, flush_denormal, integrate,
        phase_step, phase_step_f32, sqrt_f32, sqrt_f64,
    };
    use std::vec;
    use std::vec::Vec;

    /// The formula of the contract, `(floor(x * k + 0.5) as i64) as u32`.
    fn exact(x: f64, k: f64) -> u32 {
        (libm::floor(x * k + 0.5) as i64) as u32
    }

    /// Special values and boundaries of `f32`.
    fn specials() -> Vec<f32> {
        let mut v = std::vec![
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            1e-30,
            -1e-30,
            0.999_999_9e-30,
            f32::EPSILON,
            0.5,
            -0.5,
            1.0,
            -1.0,
            0.05,
            -0.05,
            0.25,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        // Ties of the phase step (X = v 2^32 = k + 0.5) and their neighbours.
        for k in [0u32, 1, 2, 3, 1000, 1 << 20, (1 << 23) - 1] {
            for s in [1.0f64, -1.0] {
                let f = ((s * (f64::from(k) + 0.5)) / TURN) as f32;
                v.extend([
                    f,
                    f32::from_bits(f.to_bits() + 1),
                    f32::from_bits(f.to_bits() - 1),
                ]);
            }
        }
        v
    }

    #[test]
    fn phase_step_equals_the_floor_formula() {
        let mut values = vec![
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            1.5,
            -1.5,
            2.5,
            -2.5,
            0.499_999_999_999_999_9,
            -0.499_999_999_999_999_9,
            MAGIC_RANGE,
            -MAGIC_RANGE,
            MAGIC_RANGE - 0.5,
            -MAGIC_RANGE + 0.5,
            MAGIC_RANGE - 1.0,
            -MAGIC_RANGE + 1.0,
            MAGIC_RANGE * 2.0,
            -MAGIC_RANGE * 2.0,
            4_294_967_295.5,
            -4_294_967_296.5,
            9.3e18,
            -9.3e18,
            1e300,
            -1e300,
            f64::MAX,
            f64::MIN,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            5e-324,
            -5e-324,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        // The neighbours of integers and half integers over the magnitudes of the fast path and
        // at its bound.
        for base in [1.0, 3.0, 1e6, 1.34e9, 4.3e9, 1e15, 2.2e15, MAGIC_RANGE] {
            for d in [-1.0f64, -0.5, 0.0, 0.5, 1.0] {
                let v: f64 = base + d;
                for w in [v, -v] {
                    values.extend([w, w.next_up(), w.next_down()]);
                }
            }
        }
        // A pseudo-random sweep over many magnitudes, with fractions.
        let mut s = 0x2545_f491_4f6c_dd1d_u64;
        for _ in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let e = (s >> 58) as i32 - 8;
            let m = (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
            values.push(m * libm::exp2(f64::from(e)));
        }
        for x in values {
            // `k = 1`: the step of `x` itself; `k = 0.5`; the scale of 75 kHz at 240 kHz.
            for k in [1.0, 0.5, 1_342_177_280.0] {
                assert_eq!(phase_step(x, k), exact(x, k), "x = {x:e}, k = {k}");
            }
        }
    }

    #[test]
    fn phase_step_from_the_bits_equals_the_f64_formula() {
        let mut values = specials();
        // Every exponent and both signs, with low, high, shifted and random significands.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for exp in 0u32..=255 {
            for sign in [0u32, 1] {
                let top = (sign << 31) | (exp << 23);
                for low in 0u32..4096 {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    values.extend([
                        f32::from_bits(top | low),
                        f32::from_bits(top | (0x7F_FFFF - low)),
                        f32::from_bits(top | (low << 11)),
                        f32::from_bits(top | (seed as u32 & 0x7F_FFFF)),
                    ]);
                }
            }
        }
        for v in values {
            assert_eq!(
                phase_step_f32(v),
                phase_step(f64::from(v), TURN),
                "{v:e} ({:#010x})",
                v.to_bits()
            );
        }
    }

    #[test]
    fn flush_beside_the_clamp_equals_flush_then_clamp() {
        for t in specials().into_iter().filter(|t| t.is_finite()) {
            for limit in [0.0f32, 1e-31, 1e-30, 0.05, 0.25, t.abs(), f32::MAX] {
                let want = clamp_f32(flush_denormal(t), limit);
                assert_eq!(
                    flush_clamp(t, limit).to_bits(),
                    want.to_bits(),
                    "{t:e} {limit:e}"
                );
                assert_eq!(
                    integrate(t, limit).to_bits(),
                    want.to_bits(),
                    "{t:e} {limit:e}"
                );
            }
        }
    }

    /// The roots of `x` through a loop over a slice (the form that vectorizes, as in `mag`), each
    /// compared with `libm` and with the standard library: the same bits, or a NaN for all.
    fn check_f32(x: &[f32]) {
        let mut r = [0.0f32; 256];
        for chunk in x.chunks(r.len()) {
            for (o, &v) in r.iter_mut().zip(chunk) {
                *o = sqrt_f32(v);
            }
            for (&v, &o) in chunk.iter().zip(&r) {
                for want in [libm::sqrtf(v), v.sqrt()] {
                    assert!(
                        o.to_bits() == want.to_bits() || (o.is_nan() && want.is_nan()),
                        "sqrt_f32({v:e} = {:#010x}) = {o:e}, expected {want:e}",
                        v.to_bits()
                    );
                }
            }
        }
    }

    /// [`check_f32`] for [`sqrt_f64`].
    fn check_f64(x: &[f64]) {
        let mut r = [0.0f64; 256];
        for chunk in x.chunks(r.len()) {
            for (o, &v) in r.iter_mut().zip(chunk) {
                *o = sqrt_f64(v);
            }
            for (&v, &o) in chunk.iter().zip(&r) {
                for want in [libm::sqrt(v), v.sqrt()] {
                    assert!(
                        o.to_bits() == want.to_bits() || (o.is_nan() && want.is_nan()),
                        "sqrt_f64({v:e} = {:#018x}) = {o:e}, expected {want:e}",
                        v.to_bits()
                    );
                }
            }
        }
    }

    const SPECIAL_F32: [f32; 12] = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::EPSILON,
        -1.0,
        -f32::MIN_POSITIVE,
        -1.0e-45,
    ];

    #[test]
    fn sqrt_f32_is_bit_identical_to_libm() {
        check_f32(&SPECIAL_F32);
        // Every 7th subnormal and every 251st finite positive pattern up to the infinity, a
        // sample of the NaN payloads and of the negative patterns.
        let mut x = Vec::new();
        for (from, to, step) in [
            (0, 0x007f_ffff, 7),
            (0x0080_0000, 0x7f80_0000, 251),
            (0x7f80_0001, 0x7fff_ffff, 65_521),
            (0x8000_0000, 0xffff_ffff, 65_521),
        ] {
            x.extend((from..=to).step_by(step).map(f32::from_bits));
        }
        check_f32(&x);
    }

    #[test]
    fn sqrt_f64_is_bit_identical_to_libm() {
        check_f64(&SPECIAL_F32.map(f64::from));
        check_f64(&[f64::MIN_POSITIVE, f64::MAX, 5.0e-324, -5.0e-324, 1.8e19]);
        // A walk over all bit patterns (Weyl sequence), the subnormals and the integers below
        // 2^53 (the estimates of `isqrt_u64`).
        let mut x = Vec::new();
        let mut b = 0u64;
        for _ in 0..1 << 20 {
            b = b.wrapping_add(0x9e37_79b9_7f4a_7c15);
            x.push(f64::from_bits(b));
            x.push(f64::from_bits(b >> 12));
            x.push((b >> 11) as f64);
        }
        check_f64(&x);
    }

    #[test]
    fn floor_f64_is_libm_floor_bit_for_bit() {
        let mut xs: Vec<f64> = Vec::from([
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            0.999_999_999_999_999_9,
            -0.999_999_999_999_999_9,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            5e-324,
            -5e-324,
            4_503_599_627_370_495.5,
            -4_503_599_627_370_495.5,
            4_503_599_627_370_496.0,
            -4_503_599_627_370_496.0,
            9.007_199_254_740_993e15,
            1e300,
            -1e300,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]);
        // around the integers and random values over many magnitudes
        for k in -40i32..=40 {
            let v = f64::from(k);
            xs.extend([v, v.next_up(), v.next_down()]);
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            xs.push(f64::from_bits(state));
            #[allow(clippy::cast_precision_loss, reason = "a test value")]
            xs.push((state >> 11) as f64 / 2_097_152.0 - 2.0e9);
        }
        for x in xs {
            let (a, b) = (floor_f64(x), libm::floor(x));
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "floor({x:e}): {a:e} against {b:e}"
            );
        }
    }
}
