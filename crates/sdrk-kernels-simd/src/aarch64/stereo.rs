//! NEON: `ld2` and `st2` deinterleave and interleave in the load and the store, so a block is
//! one load, the arithmetic and one store per vector of pairs.

use crate::generic::stereo::blocks;
use core::arch::aarch64::{
    float32x4x2_t, int16x8x2_t, vaddq_f32, vld2q_f32, vld2q_s16, vqaddq_s16, vqsubq_s16, vst2q_f32,
    vst2q_s16, vsubq_f32,
};

fearless_simd::kernel!(
    pub(crate) fn matrix_f32(t: Neon, input: &[f32], out: &mut [f32]) -> usize {
        let _ = t;
        // Four pairs (8 floats) per `ld2`/`st2`; two per iteration, then one that may remain.
        let pair = |i: &[f32], o: &mut [f32]| {
            // SAFETY: `i` and `o` are chunks of exactly 8 floats, which `vld2q_f32` reads
            // and `vst2q_f32` writes.
            unsafe {
                let float32x4x2_t(s, d) = vld2q_f32(i.as_ptr());
                let d2 = vaddq_f32(d, d);
                vst2q_f32(
                    o.as_mut_ptr(),
                    float32x4x2_t(vaddq_f32(s, d2), vsubq_f32(s, d2)),
                );
            }
        };
        let n = blocks!(f32, input, out, 16, |i, o| {
            let ((i0, i1), (o0, o1)) = (i.split_at(8), o.split_at_mut(8));
            pair(i0, o0);
            pair(i1, o1);
        });
        let rest = (input.get(n..), out.get_mut(n..));
        let (Some(ri), Some(ro)) = rest else {
            return n;
        };
        n + blocks!(f32, ri, ro, 8, |i, o| {
            pair(i, o);
        })
    }
);

fearless_simd::kernel!(
    pub(crate) fn matrix(t: Neon, input: &[i16], out: &mut [i16]) -> usize {
        let _ = t;
        // Eight pairs (16 values) per `ld2`/`st2`; two per iteration, then one that may
        // remain.
        let pair = |i: &[i16], o: &mut [i16]| {
            // SAFETY: `i` and `o` are chunks of exactly 16 values, which `vld2q_s16` reads
            // and `vst2q_s16` writes.
            unsafe {
                let int16x8x2_t(s, d) = vld2q_s16(i.as_ptr());
                let l = vqaddq_s16(vqaddq_s16(s, d), d);
                let r = vqsubq_s16(vqsubq_s16(s, d), d);
                vst2q_s16(o.as_mut_ptr(), int16x8x2_t(l, r));
            }
        };
        let n = blocks!(i16, input, out, 32, |i, o| {
            let ((i0, i1), (o0, o1)) = (i.split_at(16), o.split_at_mut(16));
            pair(i0, o0);
            pair(i1, o1);
        });
        let rest = (input.get(n..), out.get_mut(n..));
        let (Some(ri), Some(ro)) = rest else {
            return n;
        };
        n + blocks!(i16, ri, ro, 16, |i, o| {
            pair(i, o);
        })
    }
);
