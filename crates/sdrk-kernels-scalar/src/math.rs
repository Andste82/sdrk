//! Scalar implementations of `add`, `add_real`, `mul`, `mul_real`, `interleave` and
//! `deinterleave`.
//!
//! The loops take the samples in blocks ([`block`]): the form that the compilers vectorize on
//! every target (R030). The samples per step `K` of each kernel are constants below; the kernels
//! take them in runs of `L` lanes, which LLVM's loop vectorizer takes, but `mul` `C32`, which
//! keeps its groups of eight consecutive samples for the SLP vectorizer (K-mul-2).

use super::block::{self, LANES_32};
use crate::Scalar;
use sdrk_core::Result;
use sdrk_core::kernels::check_len;
use sdrk_core::kernels::math::{Add, AddReal, Interleave, Mul, MulReal};
use sdrk_core::{C32, CQ15, ComplexSample, Q15, Sample};

/// Samples per block of `add_real` and `mul_real` `Q15`.
const BLOCK_16: usize = 16;
/// Runs per block of `add` `C32`, `add_real` `f32` and `mul_real` `f32`: four runs of
/// [`LANES_32`] samples (K-add-6). In blocks of 16 consecutive samples LLVM vectorised the loop
/// over the blocks at `avx512` with a gather and a scatter per lane of the block (#400).
const F32_RUNS: usize = 4;
/// Samples per block of `add` `CQ15`, `interleave` `CQ15`, `mul` `C32` and `mul` `CQ15`.
const BLOCK_8: usize = 8;
/// Samples per step of `deinterleave` `CQ15` (four: two left the proxy above its limit on
/// `cortex-a76`), in runs of [`DEINTERLEAVE_CQ15_LANES`].
const DEINTERLEAVE_CQ15_BLOCK: usize = 4;
/// Runs per block of the `C32` kernels `interleave` and `deinterleave` (K-interleave-4): two
/// runs of [`C32_LANES`] samples. Blocks of consecutive samples served the paired loads of the
/// microcontroller proxy, but LLVM unrolled them before the loop vectorizer saw them, so these
/// kernels had no vector loop at `neon` and `simd128`; the vectorised levels come first and the
/// proxy is reported only (R030).
const C32_RUNS: usize = 2;
/// Lanes of the runs of [`C32_RUNS`]: 64 samples, a multiple of the vector width of every level
/// and long enough that LLVM keeps the loop over the lanes for the loop vectorizer (in runs of
/// 16 it unrolled the loop of `deinterleave` `CQ15` first).
const C32_LANES: usize = 64;
/// Lanes of `interleave` `CQ15`: 64, so that a block of the runs holds 512 samples. The step
/// from one block to the next costs the proxy about 4.6 cycles on `cortex-a72` (the exit of the
/// loop over the lanes): 0.9 % in blocks of 256 samples (runs of 32, CI run 48045952038).
const INTERLEAVE_CQ15_LANES: usize = 64;
/// Lanes of `deinterleave` `CQ15`: 128, so that a block of the runs holds 512 samples, as in
/// `interleave` `CQ15` (in runs of 64 the proxy was 0.9 % / 0.5 % slower on `cortex-a72` /
/// `cortex-a76`, CI run 48046782962; in runs of 16 the loop over the lanes was unrolled before
/// the loop vectorizer saw it and the kernel stayed scalar at `neon`).
const DEINTERLEAVE_CQ15_LANES: usize = 128;

fn check3<T>(a: &[T], b: &[T], out: &[T]) -> Result<()> {
    check_len(a.len(), b.len())?;
    check_len(a.len(), out.len())
}

impl Add<C32> for Scalar {
    fn add(&self, a: &[C32], b: &[C32], out: &mut [C32]) -> Result<()> {
        check3(a, b, out)?;
        block::zip::<_, _, _, F32_RUNS, LANES_32>(a, b, out, |x: C32, y: C32| {
            C32::new(x.re + y.re, x.im + y.im)
        });
        Ok(())
    }
}

impl Add<CQ15> for Scalar {
    fn add(&self, a: &[CQ15], b: &[CQ15], out: &mut [CQ15]) -> Result<()> {
        check3(a, b, out)?;
        block::zip::<_, _, _, BLOCK_8, LANES_32>(a, b, out, |x: CQ15, y: CQ15| CQ15 {
            re: Q15(x.re.0.saturating_add(y.re.0)),
            im: Q15(x.im.0.saturating_add(y.im.0)),
        });
        Ok(())
    }
}

impl AddReal<f32> for Scalar {
    fn add_real(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        check3(a, b, out)?;
        block::zip::<_, _, _, F32_RUNS, LANES_32>(a, b, out, |x: f32, y: f32| x + y);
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

/// `out[i] = f(a[i], b[i])` for the real `Q15` kernels, in blocks of 16 samples.
#[inline]
fn zip_q15(a: &[Q15], b: &[Q15], out: &mut [Q15], f: impl Fn(i16, i16) -> i16) {
    block::zip::<_, _, _, BLOCK_16, LANES_32>(a, b, out, |x: Q15, y: Q15| Q15(f(x.0, y.0)));
}

impl Mul<C32> for Scalar {
    fn mul(&self, a: &[C32], b: &[C32], out: &mut [C32]) -> Result<()> {
        check3(a, b, out)?;
        mul_c32(a, b, out);
        Ok(())
    }
}

/// The `C32` product in groups of eight samples, the four products of every sample before its
/// two sums, one form on every target (K-mul-2). Where both terms of the imaginary sum are NaN the
/// result must be the NaN of `re·im'`, the first term, as the `Reference` fixes it (K-mul-1):
/// an addition commutes, and LLVM swapped the operands of the plain loop's `re·im' + im·re'` at
/// AVX-512 (`sapphirerapids`: the NaN of `im·re'`, the specials case under SDE), while the sum
/// of the two product arrays keeps its written order on every target with the order of the
/// products of [`mul_group`] (#437). This rests on how LLVM forms and allocates the code, not on
/// a guarantee of the language; the specials case of the suite checks it optimised in CI. The
/// last samples are padded to a group, so that every sample takes the same form, the vector code
/// of a whole group ([`mul_padded`]). Each group ends with [`block::end_block`], which keeps the
/// loop vectorizer off the loop over the groups: it took that loop at `avx512` with a gather and
/// a scatter per member of a group (#400, #404), while the runs of lanes that it takes without
/// gathers deinterleave the samples and about halve the speed at `avx2` (K-mul-2).
fn mul_c32(a: &[C32], b: &[C32], out: &mut [C32]) {
    let (ac, ar) = a.as_chunks::<MUL_GROUP>();
    let (bc, br) = b.as_chunks::<MUL_GROUP>();
    let (oc, or) = out.as_chunks_mut::<MUL_GROUP>();
    for ((o, x), y) in oc.iter_mut().zip(ac).zip(bc) {
        *o = mul_group(x, y);
        block::end_block();
    }
    if !or.is_empty() {
        let (mut x, mut y) = ([C32::default(); MUL_GROUP], [C32::default(); MUL_GROUP]);
        for (d, s) in x.iter_mut().zip(ar) {
            *d = *s;
        }
        for (d, s) in y.iter_mut().zip(br) {
            *d = *s;
        }
        for (o, p) in or.iter_mut().zip(mul_padded(&x, &y)) {
            *o = p;
        }
    }
}

/// The samples per group of [`mul_c32`]: eight (K-mul-2); four vectorised badly and took more
/// cycles on the microcontroller proxy.
const MUL_GROUP: usize = BLOCK_8;

/// One group of [`mul_c32`]: the products `re·re'`, `re·im'` and `im·im'`, `im·re'` of every
/// sample, then the sums `re·re' - im·im'` and `re·im' + im·re'`.
///
/// The products are written in the order `re·im'`, `im·im'`, `im·re'`, `re·re'` (K-mul-2). The
/// SLP vectorizer pairs `re·im'` with `re·re'` when `re·im'` comes before `im·re'`, so that the
/// vector sum keeps `re·im'` first. At `sse2`, which has no `addsubps`, the two-address `addps` of
/// that sum is commuted when the vector of its second operand (`im·im'`, `im·re'`) is computed
/// after that of its first (`re·re'`, `re·im'`); with `re·re'` last it is not (#437).
#[inline]
fn mul_group(a: &[C32; MUL_GROUP], b: &[C32; MUL_GROUP]) -> [C32; MUL_GROUP] {
    let mut first = [C32::default(); MUL_GROUP];
    let mut second = [C32::default(); MUL_GROUP];
    for (((p, q), x), y) in first.iter_mut().zip(&mut second).zip(a).zip(b) {
        let ri = x.re * y.im;
        let ii = x.im * y.im;
        let ir = x.im * y.re;
        let rr = x.re * y.re;
        *p = C32::new(rr, ri);
        *q = C32::new(ii, ir);
    }
    let mut out = [C32::default(); MUL_GROUP];
    for ((o, p), q) in out.iter_mut().zip(&first).zip(&second) {
        *o = C32::new(p.re - q.re, p.im + q.im);
    }
    out
}

/// The padded last group of [`mul_c32`], out of line: inlined, the copies of the last samples
/// into the padded arrays let LLVM compute the group in single lanes, whose two-address `addss`
/// it commuted at `sse2` and `sse4.2` (the NaN of `im·re'`, #437). Out of line the group loads
/// its arrays and takes the vector code of a whole group; one call per call of the kernel.
#[inline(never)]
fn mul_padded(a: &[C32; MUL_GROUP], b: &[C32; MUL_GROUP]) -> [C32; MUL_GROUP] {
    mul_group(a, b)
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

/// The complex `Q15` product of R084 with the exact sums in `i32` (K-mul-3): `ar br - ai bi` lies
/// in `[-2^31 + 2^15, 2^31 - 2^15]`, so it and its rounding term fit. `ar bi + ai br` reaches
/// `2^31` (all four parts `-1`), so the imaginary part is computed negated, `t = (-ar) bi - ai br`
/// in `[-2^31, 2^31 - 2^16]`, and `floor((s + 2^14) / 2^15) = -floor((t + 2^14 - 1) / 2^15)`
/// for `s = -t`. Bit for bit the `i64` form of the reference; returns `(re, im)` before the
/// saturation.
#[inline]
fn mul_cq15_parts(ar: i32, ai: i32, br: i32, bi: i32) -> (i32, i32) {
    let re = (ar * br - ai * bi + (1 << 14)) >> 15;
    let im = -((-ar * bi - ai * br + ((1 << 14) - 1)) >> 15);
    (re.clamp(-32768, 32767), im.clamp(-32768, 32767))
}

/// Eight samples per step ([`block`], K-mul-3): products of 16-bit values in 32-bit lanes,
/// the fastest step on the microcontroller proxy (two took about 8 % more cycles), in runs of
/// 32 lanes, which the loop vectorizer takes (blocks of eight consecutive samples made the
/// vector code about three times slower).
fn mul_cq15(a: &[CQ15], b: &[CQ15], out: &mut [CQ15]) {
    block::zip::<_, _, _, BLOCK_8, LANES_32>(a, b, out, |x: CQ15, y: CQ15| {
        let (ar, ai) = (i32::from(x.re.0), i32::from(x.im.0));
        let (br, bi) = (i32::from(y.re.0), i32::from(y.im.0));
        let (re, im) = mul_cq15_parts(ar, ai, br, bi);
        CQ15 {
            re: Q15(re as i16),
            im: Q15(im as i16),
        }
    });
}

impl MulReal<f32> for Scalar {
    fn mul_real(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        check3(a, b, out)?;
        block::zip::<_, _, _, F32_RUNS, LANES_32>(a, b, out, |x: f32, y: f32| x * y);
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

/// `interleave` of both parts, or of the real part with zeros, in blocks of `N` samples.
fn interleave_impl<T: ComplexSample, const N: usize, const L: usize>(
    re: &[T::Real],
    im: Option<&[T::Real]>,
    out: &mut [T],
) -> Result<()> {
    check_len(re.len(), out.len())?;
    match im {
        Some(im) => {
            check_len(re.len(), im.len())?;
            block::zip::<_, _, _, N, L>(re, im, out, T::new);
        }
        None => {
            block::map::<_, _, N, L>(re, out, |r| T::new(r, <T::Real as Sample>::ZERO));
        }
    }
    Ok(())
}

/// The lengths of the outputs of `deinterleave` against the input.
fn check_deinterleave<T: ComplexSample>(
    input: &[T],
    re: Option<&[T::Real]>,
    im: Option<&[T::Real]>,
) -> Result<()> {
    if let Some(re) = re {
        check_len(input.len(), re.len())?;
    }
    if let Some(im) = im {
        check_len(input.len(), im.len())?;
    }
    Ok(())
}

/// `deinterleave` in blocks of `N` samples.
fn deinterleave_impl<T: ComplexSample, const N: usize, const L: usize>(
    input: &[T],
    re: Option<&mut [T::Real]>,
    im: Option<&mut [T::Real]>,
) -> Result<()> {
    check_deinterleave(input, re.as_deref(), im.as_deref())?;
    match (re, im) {
        // One pass over the input for both outputs, as VOLK's `generic` protokernels.
        (Some(re), Some(im)) => {
            block::unzip::<_, _, N, L>(input, re, im, |x: T| (x.re(), x.im()));
        }
        (Some(re), None) => {
            block::map::<_, _, N, L>(input, re, |x: T| x.re());
        }
        (None, Some(im)) => {
            block::map::<_, _, N, L>(input, im, |x: T| x.im());
        }
        (None, None) => {}
    }
    Ok(())
}

impl Interleave<C32> for Scalar {
    fn interleave(&self, re: &[f32], im: Option<&[f32]>, out: &mut [C32]) -> Result<()> {
        interleave_impl::<C32, C32_RUNS, C32_LANES>(re, im, out)
    }

    fn deinterleave(
        &self,
        input: &[C32],
        re: Option<&mut [f32]>,
        im: Option<&mut [f32]>,
    ) -> Result<()> {
        deinterleave_impl::<C32, C32_RUNS, C32_LANES>(input, re, im)
    }
}

impl Interleave<CQ15> for Scalar {
    fn interleave(&self, re: &[Q15], im: Option<&[Q15]>, out: &mut [CQ15]) -> Result<()> {
        interleave_impl::<CQ15, BLOCK_8, INTERLEAVE_CQ15_LANES>(re, im, out)
    }

    fn deinterleave(
        &self,
        input: &[CQ15],
        re: Option<&mut [Q15]>,
        im: Option<&mut [Q15]>,
    ) -> Result<()> {
        deinterleave_impl::<CQ15, DEINTERLEAVE_CQ15_BLOCK, DEINTERLEAVE_CQ15_LANES>(input, re, im)
    }
}
