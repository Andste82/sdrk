use crate::generic::scale::blocks;
use core::arch::aarch64::{vdupq_n_s16, vqrdmulhq_s16};
use fearless_simd::i16x8;
use fearless_simd::prelude::*;

fearless_simd::kernel!(
    pub(crate) fn scale(t: Neon, input: &[i16], out: &mut [i16], gain: i16) -> usize {
        let g = vdupq_n_s16(gain);
        blocks!(input, out, 8, |i, o| {
            let x = i16x8::from_slice(t, i).into();
            i16x8::simd_from(t, vqrdmulhq_s16(x, g)).store_array(o);
        })
    }
);
