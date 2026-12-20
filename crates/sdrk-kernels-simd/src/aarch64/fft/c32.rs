//! The NEON data movement: rows and results move between interleaved samples and split vectors
//! with the structure loads and stores `ld2` and `st2` (one instruction for two vectors, against
//! two loads or stores and two `uzp`/`zip`).

use core::arch::aarch64::{float32x4x2_t, vld2q_f32, vst2q_f32};

use fearless_simd::{Neon, f32x4, f64x2, prelude::*};

use crate::generic::fft::c32::{Cv, Lanes, Portable};

fearless_simd::kernel!(
    /// The real and imaginary parts of the 4 interleaved complex numbers of `src`.
    #[inline(always)]
    fn ld2(neon: Neon, src: &[f32; 8]) -> (f32x4<Neon>, f32x4<Neon>) {
        // SAFETY: `src` holds the 8 floats that `vld2q_f32` reads.
        let v = unsafe { vld2q_f32(src.as_ptr()) };
        (f32x4::simd_from(neon, v.0), f32x4::simd_from(neon, v.1))
    }
);

fearless_simd::kernel!(
    /// Stores 4 complex numbers given as real and imaginary parts interleaved into `dst`.
    #[inline(always)]
    fn st2(_neon: Neon, re: f32x4<Neon>, im: f32x4<Neon>, dst: &mut [f32; 8]) {
        // SAFETY: `dst` holds the 8 floats that `vst2q_f32` writes.
        unsafe { vst2q_f32(dst.as_mut_ptr(), float32x4x2_t(re.into(), im.into())) }
    }
);

/// [`Lanes`] of NEON: [`Portable`] with `ld2` for the rows and `st2` for the results.
#[derive(Clone, Copy)]
pub(crate) struct Ld2;

type Base = Portable<f32x4<Neon>, f64x2<Neon>>;

impl Lanes<Neon> for Ld2 {
    type V = f32x4<Neon>;
    type D = f64x2<Neon>;
    type Block = [[f32; 4]; 2];
    type Lane = [f32; 4];

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn lanes(simd: Neon, x: &[f32; 4]) -> f32x4<Neon> {
        <Base as Lanes<Neon>>::lanes(simd, x)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load(simd: Neon, b: &Self::Block) -> Cv<f32x4<Neon>> {
        <Base as Lanes<Neon>>::load(simd, b)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn store(v: Cv<f32x4<Neon>>, b: &mut Self::Block) {
        <Base as Lanes<Neon>>::store(v, b);
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load_row(simd: Neon, b: &Self::Block) -> Cv<f32x4<Neon>> {
        match b.as_flattened().try_into() {
            Ok(src) => ld2(simd, src),
            Err(_) => <Base as Lanes<Neon>>::load_row(simd, b),
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn transpose(simd: Neon, rows: &mut [f32x4<Neon>; 16]) {
        <Base as Lanes<Neon>>::transpose(simd, rows);
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn store_interleaved(v: Cv<f32x4<Neon>>, b: &mut Self::Block) {
        match b.as_flattened_mut().try_into() {
            Ok(dst) => st2(v.0.token(), v.0, v.1, dst),
            Err(_) => <Base as Lanes<Neon>>::store_interleaved(v, b),
        }
    }
}
