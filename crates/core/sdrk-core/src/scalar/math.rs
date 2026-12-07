//! Scalar implementations of `add`, `add_real`, `mul`, `mul_real`, `interleave` and
//! `deinterleave`.
//!
//! The loops are plain zips over the three slices (no indexing, no branches in the body), the
//! form the compilers vectorize on every target and that is fast without SIMD on 64-bit ARM.

use crate::Scalar;
use crate::error::Result;
use crate::kernels::check_len;
use crate::kernels::math::{Add, AddReal, Interleave, Mul, MulReal};
use crate::types::{C32, CQ15, ComplexSample, Q15, Sample};

fn check3<T>(a: &[T], b: &[T], out: &[T]) -> Result<()> {
    check_len(a.len(), b.len())?;
    check_len(a.len(), out.len())
}

impl Add<C32> for Scalar {
    fn add(&self, a: &[C32], b: &[C32], out: &mut [C32]) -> Result<()> {
        check3(a, b, out)?;
        for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
            *o = C32::new(x.re + y.re, x.im + y.im);
        }
        Ok(())
    }
}

impl Add<CQ15> for Scalar {
    fn add(&self, a: &[CQ15], b: &[CQ15], out: &mut [CQ15]) -> Result<()> {
        check3(a, b, out)?;
        for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
            *o = CQ15 {
                re: Q15(x.re.0.saturating_add(y.re.0)),
                im: Q15(x.im.0.saturating_add(y.im.0)),
            };
        }
        Ok(())
    }
}

impl AddReal<f32> for Scalar {
    fn add_real(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        check3(a, b, out)?;
        for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *o = x + y;
        }
        Ok(())
    }
}

impl AddReal<Q15> for Scalar {
    fn add_real(&self, a: &[Q15], b: &[Q15], out: &mut [Q15]) -> Result<()> {
        check3(a, b, out)?;
        zip_q15(a, b, out, i16::saturating_add);
        Ok(())
    }
}

/// `out[i] = f(a[i], b[i])` for the real `Q15` kernels, in the order of the samples: the plain
/// loop over the three slices.
#[inline]
fn zip_q15(a: &[Q15], b: &[Q15], out: &mut [Q15], f: impl Fn(i16, i16) -> i16) {
    for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
        *o = Q15(f(x.0, y.0));
    }
}

impl Mul<C32> for Scalar {
    fn mul(&self, a: &[C32], b: &[C32], out: &mut [C32]) -> Result<()> {
        check3(a, b, out)?;
        mul_c32(a, b, out);
        Ok(())
    }
}

/// The `C32` product in groups of four samples, the four products of every sample before its
/// two sums, one form on every target (O6b). Where both terms of the imaginary sum are NaN the
/// result must be the NaN of `re·im'`, the first term, as the `Reference` fixes it (D2838,
/// D2951): an addition commutes, and LLVM swapped the operands of the plain loop's
/// `re·im' + im·re'` at AVX-512 (`sapphirerapids`: the NaN of `im·re'`, the M30 specials case
/// under SDE), while the sum of the two product arrays keeps its written order on every target
/// (the M30 case runs on every target of CI). The last samples are padded to a group, so that
/// every sample takes the same form.
fn mul_c32(a: &[C32], b: &[C32], out: &mut [C32]) {
    let (ac, ar) = a.as_chunks::<MUL_GROUP>();
    let (bc, br) = b.as_chunks::<MUL_GROUP>();
    let (oc, or) = out.as_chunks_mut::<MUL_GROUP>();
    for ((o, x), y) in oc.iter_mut().zip(ac).zip(bc) {
        *o = mul_group(x, y);
    }
    if !or.is_empty() {
        let (mut x, mut y) = ([C32::default(); MUL_GROUP], [C32::default(); MUL_GROUP]);
        for (d, s) in x.iter_mut().zip(ar) {
            *d = *s;
        }
        for (d, s) in y.iter_mut().zip(br) {
            *d = *s;
        }
        for (o, p) in or.iter_mut().zip(mul_group(&x, &y)) {
            *o = p;
        }
    }
}

/// The samples per group of [`mul_c32`].
const MUL_GROUP: usize = 4;

/// One group of [`mul_c32`]: the products `re·re'`, `re·im'` and `im·im'`, `im·re'` of every
/// sample, then the sums `re·re' - im·im'` and `re·im' + im·re'`.
#[inline]
fn mul_group(a: &[C32; MUL_GROUP], b: &[C32; MUL_GROUP]) -> [C32; MUL_GROUP] {
    let mut first = [C32::default(); MUL_GROUP];
    let mut second = [C32::default(); MUL_GROUP];
    for (((p, q), x), y) in first.iter_mut().zip(&mut second).zip(a).zip(b) {
        *p = C32::new(x.re * y.re, x.re * y.im);
        *q = C32::new(x.im * y.im, x.im * y.re);
    }
    let mut out = [C32::default(); MUL_GROUP];
    for ((o, p), q) in out.iter_mut().zip(&first).zip(&second) {
        *o = C32::new(p.re - q.re, p.im + q.im);
    }
    out
}

/// The `Q15` product of the numeric conventions in `i32`: `|a·b| <= 2^30`, so the rounding term
/// cannot overflow, and the result is at least `-32768`, so only `32768` (`-1 · -1`) needs the
/// saturation.
#[inline]
fn mul_q15(a: i16, b: i16) -> i16 {
    ((i32::from(a) * i32::from(b) + (1 << 14)) >> 15).min(32767) as i16
}

impl Mul<CQ15> for Scalar {
    fn mul(&self, a: &[CQ15], b: &[CQ15], out: &mut [CQ15]) -> Result<()> {
        check3(a, b, out)?;
        mul_cq15(a, b, out);
        Ok(())
    }
}

/// The complex `Q15` product of R7 with the exact sums in `i32` (D292): `ar br - ai bi` lies in
/// `[-2^31 + 2^15, 2^31 - 2^15]`, so it and its rounding term fit. `ar bi + ai br` reaches `2^31`
/// (all four parts `-1`), so the imaginary part is computed negated, `t = (-ar) bi - ai br` in
/// `[-2^31, 2^31 - 2^16]`, and `floor((s + 2^14) / 2^15) = -floor((t + 2^14 - 1) / 2^15)` for
/// `s = -t`. Bit for bit the `i64` form of the reference; returns `(re, im)` before the
/// saturation.
#[inline]
fn mul_cq15_parts(ar: i32, ai: i32, br: i32, bi: i32) -> (i32, i32) {
    let re = (ar * br - ai * bi + (1 << 14)) >> 15;
    let im = -((-ar * bi - ai * br + ((1 << 14) - 1)) >> 15);
    (re.clamp(-32768, 32767), im.clamp(-32768, 32767))
}

/// The plain loop over the samples: products of 16-bit values in 32-bit lanes, which LLVM
/// vectorizes on every target (the `i64` sums before D292 stayed scalar at `sse2`, `sse4.2`,
/// `neon` and `simd128`).
fn mul_cq15(a: &[CQ15], b: &[CQ15], out: &mut [CQ15]) {
    for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
        let (ar, ai) = (i32::from(x.re.0), i32::from(x.im.0));
        let (br, bi) = (i32::from(y.re.0), i32::from(y.im.0));
        let (re, im) = mul_cq15_parts(ar, ai, br, bi);
        *o = CQ15 {
            re: Q15(re as i16),
            im: Q15(im as i16),
        };
    }
}

impl MulReal<f32> for Scalar {
    fn mul_real(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        check3(a, b, out)?;
        for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *o = x * y;
        }
        Ok(())
    }
}

impl MulReal<Q15> for Scalar {
    fn mul_real(&self, a: &[Q15], b: &[Q15], out: &mut [Q15]) -> Result<()> {
        check3(a, b, out)?;
        zip_q15(a, b, out, mul_q15);
        Ok(())
    }
}

/// `interleave` of both parts, or of the real part with zeros.
fn interleave_impl<T: ComplexSample>(
    re: &[T::Real],
    im: Option<&[T::Real]>,
    out: &mut [T],
) -> Result<()> {
    check_len(re.len(), out.len())?;
    match im {
        Some(im) => {
            check_len(re.len(), im.len())?;
            for ((o, &r), &i) in out.iter_mut().zip(re).zip(im) {
                *o = T::new(r, i);
            }
        }
        None => {
            for (o, &r) in out.iter_mut().zip(re) {
                *o = T::new(r, <T::Real as Sample>::ZERO);
            }
        }
    }
    Ok(())
}

fn deinterleave_impl<T: ComplexSample>(
    input: &[T],
    re: Option<&mut [T::Real]>,
    im: Option<&mut [T::Real]>,
) -> Result<()> {
    if let Some(re) = &re {
        check_len(input.len(), re.len())?;
    }
    if let Some(im) = &im {
        check_len(input.len(), im.len())?;
    }
    match (re, im) {
        // One pass over the input for both outputs, as VOLK's `generic` protokernels.
        (Some(re), Some(im)) => {
            for ((r, i), x) in re.iter_mut().zip(im.iter_mut()).zip(input) {
                *r = x.re();
                *i = x.im();
            }
        }
        (Some(re), None) => {
            for (o, x) in re.iter_mut().zip(input) {
                *o = x.re();
            }
        }
        (None, Some(im)) => {
            for (o, x) in im.iter_mut().zip(input) {
                *o = x.im();
            }
        }
        (None, None) => {}
    }
    Ok(())
}

impl Interleave<C32> for Scalar {
    fn interleave(&self, re: &[f32], im: Option<&[f32]>, out: &mut [C32]) -> Result<()> {
        interleave_impl::<C32>(re, im, out)
    }

    fn deinterleave(
        &self,
        input: &[C32],
        re: Option<&mut [f32]>,
        im: Option<&mut [f32]>,
    ) -> Result<()> {
        deinterleave_impl(input, re, im)
    }
}

impl Interleave<CQ15> for Scalar {
    fn interleave(&self, re: &[Q15], im: Option<&[Q15]>, out: &mut [CQ15]) -> Result<()> {
        interleave_impl::<CQ15>(re, im, out)
    }

    fn deinterleave(
        &self,
        input: &[CQ15],
        re: Option<&mut [Q15]>,
        im: Option<&mut [Q15]>,
    ) -> Result<()> {
        deinterleave_impl(input, re, im)
    }
}
