//! The AVX2 branch sums (also run at AVX-512): blocks of sixteen columns with four 256-bit
//! accumulators of four samples over all rows; each half of a block (eight columns) is
//! stored at its place after the parity shift.

use core::arch::x86_64::{
    __m128, __m256, __m256i, _mm256_castps128_ps256, _mm256_fmadd_ps, _mm256_insertf128_ps,
    _mm256_permutevar_ps, _mm256_setr_epi32, _mm256_setzero_ps,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x8};
use sdrk_core::Result;

use crate::generic::channelize::{column_sums, store};

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn sums_avx2(
        t: Avx2,
        taps: &[f32],
        window: &[f32],
        m: usize,
        s: usize,
        out: &mut [f32],
    ) -> Result<()> {
        // In-lane `vpermilps` indices on four taps in both halves: `0 0 1 1` in the low half,
        // `2 2 3 3` in the high half.
        let dup: __m256i = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
        let zero = _mm256_setzero_ps();
        let mut buf = [0.0f32; 32];
        for c in (0..m).step_by(16) {
            let acc = column_sums::<_, 16, 32>(taps, window, m, c, [zero; 4], |acc, g, w| {
                for ((a, g), w) in acc.iter_mut().zip(g.chunks_exact(4)).zip(w.chunks_exact(8)) {
                    let g4: __m128 = f32x4::from_slice(t, g).into();
                    let g = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(g4), g4);
                    let w: __m256 = f32x8::from_slice(t, w).into();
                    *a = _mm256_fmadd_ps(w, _mm256_permutevar_ps(g, dup), *a);
                }
            })?;
            for (d, a) in buf.chunks_exact_mut(8).zip(acc) {
                f32x8::simd_from(t, a).store_slice(d);
            }
            // The two blocks of eight columns go to their halves separately: the parity
            // shift moves each by `s`.
            let (b0, b1) = buf.split_at(16);
            store(out, m, c, s, b0)?;
            store(out, m, c + 8, s, b1)?;
        }
        Ok(())
    }
);
