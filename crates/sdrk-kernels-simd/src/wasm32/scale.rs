use crate::generic::scale::blocks;
use core::arch::wasm32::{i16x8_q15mulr_sat, i16x8_splat};
use fearless_simd::i16x8;
use fearless_simd::prelude::*;

fearless_simd::kernel!(
    pub(crate) fn scale(t: WasmSimd128, input: &[i16], out: &mut [i16], gain: i16) -> usize {
        let g = i16x8_splat(gain);
        blocks!(input, out, 8, |i, o| {
            let x = i16x8::from_slice(t, i).into();
            i16x8::simd_from(t, i16x8_q15mulr_sat(x, g)).store_array(o);
        })
    }
);
