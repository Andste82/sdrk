use core::arch::aarch64::{
    int16x8x2_t, vcombine_s16, vget_low_s16, vld2q_s16, vmlsl_high_s16, vmlsl_s16, vmull_high_s16,
    vmull_s16, vqaddq_s32, vqrshrn_n_s32, vst2q_s16,
};

use crate::generic::math::{mul_cq15_sample, whole_zip_token};

fearless_simd::kernel!(
    /// The `CQ15` complex product (`ld2`, widening products, `sqrshrn`, `st2`; see the
    /// module documentation), eight samples per vector, the whole call in
    /// [`whole_zip_token`].
    pub(crate) fn mul_cq15(_t: Neon, a: &[[i16; 2]], b: &[[i16; 2]], out: &mut [[i16; 2]]) {
        whole_zip_token(
            8,
            8,
            a,
            b,
            out,
            |a, b, o| {
                assert!(a.len() >= 8 && b.len() >= 8 && o.len() >= 8);
                // SAFETY: `a` and `b` hold the eight samples (16 values) that `vld2q_s16` reads
                // and `o` the eight that `vst2q_s16` writes (asserted above).
                unsafe {
                    let (x, y) = (vld2q_s16(a.as_ptr().cast()), vld2q_s16(b.as_ptr().cast()));
                    let (ar, ai, br, bi) = (x.0, x.1, y.0, y.1);
                    let re_lo = vmlsl_s16(
                        vmull_s16(vget_low_s16(ar), vget_low_s16(br)),
                        vget_low_s16(ai),
                        vget_low_s16(bi),
                    );
                    let re_hi = vmlsl_high_s16(vmull_high_s16(ar, br), ai, bi);
                    let im_lo = vqaddq_s32(
                        vmull_s16(vget_low_s16(ar), vget_low_s16(bi)),
                        vmull_s16(vget_low_s16(ai), vget_low_s16(br)),
                    );
                    let im_hi = vqaddq_s32(vmull_high_s16(ar, bi), vmull_high_s16(ai, br));
                    let re = vcombine_s16(vqrshrn_n_s32::<15>(re_lo), vqrshrn_n_s32::<15>(re_hi));
                    let im = vcombine_s16(vqrshrn_n_s32::<15>(im_lo), vqrshrn_n_s32::<15>(im_hi));
                    vst2q_s16(o.as_mut_ptr().cast(), int16x8x2_t(re, im));
                }
            },
            mul_cq15_sample,
        );
    }
);

/// The NEON paths of the element-wise sums and products: [`whole_zip`] with the groups taken in
/// pairs of vectors, each operand loaded by two plain loads (which LLVM pairs into one `ldp`)
/// and the pair stored by one `st1` of two registers (`vst1q_f32_x2`, `vst1q_s16_x2`). LLVM stores the token's pairs with
/// single `str` (or `stp`), which the `cortex-a76` model (`neoverse-n1`) rates at four (six)
/// micro-ops against four of `st1`; the plain loop of the scalar was faster there (K-add-4).
/// The `Q15` product of real streams runs here too (K-mul-8: 0.41 instead of 0.44 cycles per
/// sample on both models; the token's loop inlined into the entry took 0.46 on `cortex-a76`).
/// The same `fadd`, `fmul`, `sqadd` and `sqrdmulh` of the same lanes, so the same bits.
#[allow(unsafe_code)]
pub(crate) mod zip_neon {
    use core::arch::aarch64::{
        float32x4_t, float32x4x2_t, int16x8x2_t, int16x8x4_t, vaddq_f32, vdupq_n_f32, vld1q_f32,
        vld1q_s16, vmulq_f32, vqaddq_s16, vqrdmulhq_s16, vst1q_f32, vst1q_f32_x2, vst1q_s16,
        vst1q_s16_x2, vst1q_s16_x4,
    };

    use crate::generic::math::whole_zip;

    /// One kernel: `$op` on `$v` lanes of `$e` loaded by `$ld`, stored by `$st` (one vector)
    /// and `$st2` (two vectors).
    macro_rules! zip_kernel {
        ($name:ident, $e:ty, $v:literal, $ld:ident, $st:ident, $st2:ident, $pair:ident, $op:ident, $scalar:expr) => {
            fearless_simd::kernel!(
                #[inline(always)]
                pub(crate) fn $name(_t: Neon, a: &[$e], b: &[$e], out: &mut [$e]) {
                    whole_zip(
                        $v,
                        8,
                        a,
                        b,
                        out,
                        |a: &[$e], b: &[$e], o: &mut [$e]| {
                            for ((a, b), o) in a
                                .chunks_exact(2 * $v)
                                .zip(b.chunks_exact(2 * $v))
                                .zip(o.chunks_exact_mut(2 * $v))
                            {
                                // SAFETY: `a` and `b` are the `2 $v` values that the four loads
                                // read and `o` the `2 $v` that the store writes (chunks of
                                // exactly that length).
                                unsafe {
                                    let (pa, pb) = (a.as_ptr(), b.as_ptr());
                                    let x0 = $ld(pa);
                                    let x1 = $ld(pa.add($v));
                                    let y0 = $ld(pb);
                                    let y1 = $ld(pb.add($v));
                                    $st2(o.as_mut_ptr(), $pair($op(x0, y0), $op(x1, y1)));
                                }
                            }
                        },
                        |a: &[$e], b: &[$e], o: &mut [$e]| {
                            assert!(a.len() >= $v && b.len() >= $v && o.len() >= $v);
                            // SAFETY: `a` and `b` hold the `$v` values that the loads read and
                            // `o` the `$v` that the store writes (asserted above).
                            unsafe { $st(o.as_mut_ptr(), $op($ld(a.as_ptr()), $ld(b.as_ptr()))) }
                        },
                        $scalar,
                    );
                }
            );
        };
    }

    zip_kernel!(
        add_f32_rest,
        f32,
        4,
        vld1q_f32,
        vst1q_f32,
        vst1q_f32_x2,
        float32x4x2_t,
        vaddq_f32,
        |x: f32, y: f32| x + y
    );
    zip_kernel!(
        mul_f32_rest,
        f32,
        4,
        vld1q_f32,
        vst1q_f32,
        vst1q_f32_x2,
        float32x4x2_t,
        vmulq_f32,
        |x: f32, y: f32| x * y
    );

    /// Floats per block of [`zip_blocks_f32`] and [`map_blocks_f32`]: 32 vectors.
    const F32_BLOCK: usize = 128;

    /// `out = op(a, b)` of the whole blocks of [`F32_BLOCK`] floats; returns the number of
    /// floats done (K-add-8). Each input loads its even vectors through its own pointer and its
    /// odd vectors through that pointer plus one vector, which the compiler cannot relate to it
    /// (`core::hint::black_box` once per call, as `split_neon`): no two loads of one pointer
    /// are neighbours, so LLVM pairs none into an `ldp`, which both core models issue as three
    /// micro-operations against one of a single `ldr` / `ldur` (the plain loads of the scalar's
    /// four runs, which LLVM cannot pair either). Each pair of results is stored by one `st1`
    /// of two registers, which `cortex-a76` issues at half the cost of two `str`. Out of line:
    /// inlined into its caller, the loop of `mul_real` came out slower than that of `add_real`.
    #[inline(never)]
    fn zip_blocks_f32(
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        op: impl Fn(float32x4_t, float32x4_t) -> float32x4_t,
    ) -> usize {
        let g = a.len().min(b.len()).min(out.len()) / F32_BLOCK * F32_BLOCK;
        let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
        let (qa, qb) = (
            core::hint::black_box(pa.wrapping_add(4)),
            core::hint::black_box(pb.wrapping_add(4)),
        );
        let mut k = 0;
        while k < g {
            let mut j = k;
            while j < k + F32_BLOCK {
                // SAFETY: `j + 8 <= g`: the eight floats at `j` of `a`, `b` and `out` (`qa`
                // is `pa + 4`, `qb` is `pb + 4`).
                unsafe {
                    let (x0, x1) = (vld1q_f32(pa.add(j)), vld1q_f32(qa.add(j)));
                    let (y0, y1) = (vld1q_f32(pb.add(j)), vld1q_f32(qb.add(j)));
                    vst1q_f32_x2(po.add(j), float32x4x2_t(op(x0, y0), op(x1, y1)));
                }
                j += 8;
            }
            k += F32_BLOCK;
        }
        g
    }

    /// `out = op(input)` of the whole blocks of [`F32_BLOCK`] floats in the form of
    /// [`zip_blocks_f32`]; returns the number of floats done.
    #[inline(always)]
    fn map_blocks_f32(
        input: &[f32],
        out: &mut [f32],
        op: impl Fn(float32x4_t) -> float32x4_t,
    ) -> usize {
        let g = input.len().min(out.len()) / F32_BLOCK * F32_BLOCK;
        let (pi, po) = (input.as_ptr(), out.as_mut_ptr());
        let qi = core::hint::black_box(pi.wrapping_add(4));
        let mut k = 0;
        while k < g {
            let mut j = k;
            while j < k + F32_BLOCK {
                // SAFETY: `j + 8 <= g`: the eight floats at `j` of `input` and `out` (`qi` is
                // `pi + 4`).
                unsafe {
                    let (x0, x1) = (vld1q_f32(pi.add(j)), vld1q_f32(qi.add(j)));
                    vst1q_f32_x2(po.add(j), float32x4x2_t(op(x0), op(x1)));
                }
                j += 8;
            }
            k += F32_BLOCK;
        }
        g
    }

    /// One `f32` sum or product: the blocks of [`zip_blocks_f32`], the rest in `$rest`.
    macro_rules! zip_f32_kernel {
        ($name:ident, $rest:ident, $op:ident) => {
            fearless_simd::kernel!(
                #[inline(always)]
                pub(crate) fn $name(t: Neon, a: &[f32], b: &[f32], out: &mut [f32]) {
                    let done = zip_blocks_f32(a, b, out, |x, y| $op(x, y));
                    $rest(
                        t,
                        a.get(done..).unwrap_or_default(),
                        b.get(done..).unwrap_or_default(),
                        out.get_mut(done..).unwrap_or_default(),
                    );
                }
            );
        };
    }

    zip_f32_kernel!(add_f32, add_f32_rest, vaddq_f32);
    zip_f32_kernel!(mul_f32, mul_f32_rest, vmulq_f32);

    fearless_simd::kernel!(
        /// `x * gain` of the whole blocks of [`F32_BLOCK`] floats of `input` (`scale` `C32`,
        /// K-scale-4); returns the number of floats done.
        #[inline(always)]
        pub(crate) fn scale_f32(_t: Neon, input: &[f32], out: &mut [f32], gain: f32) -> usize {
            let g = vdupq_n_f32(gain);
            map_blocks_f32(input, out, |x| vmulq_f32(x, g))
        }
    );
    /// The saturating sums of 256 values (32 vectors) in groups of four vectors, one `st1` of
    /// four registers per group (`vst1q_s16_x4`). The vectors of `x` come from one pointer, so
    /// LLVM pairs them into `ldp`; the odd vectors of `y` come from a second pointer `py + 8`
    /// that the compiler cannot relate to `py` (`black_box`), so those loads stay single `ldr`.
    /// `cortex-a72` issues an `ldp` of two vectors as three micro-operations and an `ldr` as one
    /// (K-add-4: 0.551 / 0.625 cycles per `CQ15` sample in `llvm-mca` on `cortex-a72` /
    /// `cortex-a76`, against 0.641 / 0.645 with `ldp` and `stp` only, 0.653 / 0.652 with
    /// `st1` of four registers and `ldp` only, 0.633 / 0.656 with `st1` of two registers;
    /// single `ldr` for both inputs gave 0.508 / 0.758 in a hand-written loop).
    #[inline(always)]
    fn add_i16_256(x: &[i16; 256], y: &[i16; 256], o: &mut [i16; 256]) {
        let (px, py, po) = (x.as_ptr(), y.as_ptr(), o.as_mut_ptr());
        let py1 = core::hint::black_box(py.wrapping_add(8));
        let mut k = 0;
        while k < 256 {
            // SAFETY: `k + 32 <= 256`: the 32 values at `k` of each array (`py1` is `py + 8`).
            unsafe {
                let a = [
                    vld1q_s16(px.add(k)),
                    vld1q_s16(px.add(k + 8)),
                    vld1q_s16(px.add(k + 16)),
                    vld1q_s16(px.add(k + 24)),
                ];
                let b = [
                    vld1q_s16(py.add(k)),
                    vld1q_s16(py1.add(k)),
                    vld1q_s16(py.add(k + 16)),
                    vld1q_s16(py1.add(k + 16)),
                ];
                vst1q_s16_x4(
                    po.add(k),
                    int16x8x4_t(
                        vqaddq_s16(a[0], b[0]),
                        vqaddq_s16(a[1], b[1]),
                        vqaddq_s16(a[2], b[2]),
                        vqaddq_s16(a[3], b[3]),
                    ),
                );
            }
            k += 32;
        }
    }

    fearless_simd::kernel!(
        /// `out = a + b`, saturating, of every `Q15` value: the whole blocks of 512 values (64
        /// vectors, two halves of [`add_i16_256`]) first, the rest in [`add_i16_rest`]. The
        /// loop of the blocks advances each stream once per 512 values, so that its overhead
        /// (five instructions) is spread over 64 vectors, as in the loop that LLVM makes of the
        /// scalar (K-add-4: with `ldp` and `stp` 0.641 / 0.645 cycles per `CQ15` sample in
        /// `llvm-mca` against 0.658 / 0.658 of the groups of eight vectors, `cortex-a72` /
        /// `cortex-a76`; a block of 128 or 256 values 0.673 / 0.688 and 0.657 / 0.664). The same
        /// `sqadd` of the same lanes.
        #[inline(always)]
        pub(crate) fn add_i16(t: Neon, a: &[i16], b: &[i16], out: &mut [i16]) {
            let (ac, _) = a.as_chunks::<512>();
            let (bc, _) = b.as_chunks::<512>();
            let (oc, _) = out.as_chunks_mut::<512>();
            let n = ac.len().min(bc.len()).min(oc.len());
            let (ac, bc, oc) = (
                ac.get(..n).unwrap_or_default(),
                bc.get(..n).unwrap_or_default(),
                oc.get_mut(..n).unwrap_or_default(),
            );
            for ((x, y), o) in ac.iter().zip(bc).zip(oc) {
                let ([x0, x1], [y0, y1], [o0, o1]) = (
                    x.as_chunks::<256>().0,
                    y.as_chunks::<256>().0,
                    o.as_chunks_mut::<256>().0,
                ) else {
                    continue;
                };
                add_i16_256(x0, y0, o0);
                add_i16_256(x1, y1, o1);
            }
            let done = 512 * n;
            add_i16_rest(
                t,
                a.get(done..).unwrap_or_default(),
                b.get(done..).unwrap_or_default(),
                out.get_mut(done..).unwrap_or_default(),
            );
        }
    );

    zip_kernel!(
        add_i16_rest,
        i16,
        8,
        vld1q_s16,
        vst1q_s16,
        vst1q_s16_x2,
        int16x8x2_t,
        vqaddq_s16,
        i16::saturating_add
    );
    zip_kernel!(
        mul_i16,
        i16,
        8,
        vld1q_s16,
        vst1q_s16,
        vst1q_s16_x2,
        int16x8x2_t,
        vqrdmulhq_s16,
        crate::generic::math::mul_q15
    );
}

/// The NEON paths of `interleave` and `deinterleave`: `ld2` and `st2` deinterleave and interleave
/// while loading and storing; each does the whole call as on x86. `interleave` runs groups of
/// sixteen steps (K-interleave-2): one plain `ldr` of each input and one `st2` per step. From the
/// intrinsics LLVM pairs the loads of neighbouring steps into `ldp`, three micro-ops each on the
/// `cortex-a72` model against one per `ldr`, and the group then took 1.06 cycles per sample against
/// 1.01 of the scalar's loop (which reuses its registers, so LLVM pairs nothing there); so the odd
/// steps load through pointers that the compiler cannot relate to those of the even steps
/// (`core::hint::black_box` once per call, as `add_i16_256`), and no two loads of one pointer are
/// neighbours. With four input pointers a group of eight steps has two integer operations more than
/// the former `asm!` block of eight steps (`cortex-a76` 0.438 against 0.407 cycles per `CQ15`
/// sample in `llvm-mca`); sixteen steps spread them (0.407, `cortex-a72` 0.500 against 0.501). The
/// group replaced that `asm!` block (R036); the `x2` loads of two steps (`ld1` of two registers)
/// cost `cortex-a76` 7.7 %.
#[allow(unsafe_code)]
pub(crate) mod split_neon {
    use core::arch::aarch64::{
        float32x4x2_t, int16x8x2_t, vld1q_f32, vld1q_s16, vld2q_f32, vld2q_s16, vst1q_f32,
        vst1q_s16, vst2q_f32, vst2q_s16,
    };

    use crate::generic::math::{blocks3m, split_scalar, whole_deint};

    /// `whole_int` with groups of sixteen steps: `$v` samples per step (16 bytes of each input),
    /// `$step` one step by the intrinsics on pointers: from `r` and `i` to `o`.
    macro_rules! whole_int_st2 {
        ($re:expr, $im:expr, $out:expr, $v:literal, $step:expr) => {{
            let n = $re.len().min($im.len()).min($out.len() / 2);
            let ((re, _), (im, _), (out, _)) =
                ($re.split_at(n), $im.split_at(n), $out.split_at_mut(2 * n));
            if n < $v {
                split_scalar::int(re, im, out);
            } else {
                let step = $step;
                let g = n / (16 * $v) * (16 * $v);
                let (pr, pi, po) = (re.as_ptr(), im.as_ptr(), out.as_mut_ptr());
                // The inputs of the odd steps: `pr + $v` and `pi + $v`, opaque to the compiler.
                let (qr, qi) = (
                    core::hint::black_box(pr.wrapping_add($v)),
                    core::hint::black_box(pi.wrapping_add($v)),
                );
                let mut k = 0;
                while k < g {
                    let mut j = 0;
                    while j < 16 * $v {
                        // SAFETY: `k + j + 2 $v <= g <= n`: the `$v` values at `k + j` and at
                        // `k + j + $v` (`qr` is `pr + $v`, `qi` is `pi + $v`) of each input and
                        // the `4 $v` values at `2 (k + j)` of `out` (`2 n` long).
                        unsafe {
                            step(pr.add(k + j), pi.add(k + j), po.add(2 * (k + j)));
                            step(qr.add(k + j), qi.add(k + j), po.add(2 * (k + j + $v)));
                        }
                        j += 2 * $v;
                    }
                    k += 16 * $v;
                }
                let mut k = g;
                while k + $v <= n {
                    // SAFETY: `k + $v <= n`: the `$v` values at `k` of each input and the
                    // `2 $v` at `2 k` of `out`.
                    unsafe { step(pr.add(k), pi.add(k), po.add(2 * k)) };
                    k += $v;
                }
                if n % $v != 0 {
                    // SAFETY: `n >= $v`: the last `$v` values of each input and the last `2 $v`
                    // of `out`.
                    unsafe { step(pr.add(n - $v), pi.add(n - $v), po.add(2 * (n - $v))) };
                }
            }
        }};
    }

    fearless_simd::kernel!(
        #[inline]
        pub(crate) fn int_f32(_t: Neon, re: &[f32], im: &[f32], out: &mut [f32]) {
            whole_int_st2!(
                re,
                im,
                out,
                4,
                |r: *const f32, i: *const f32, o: *mut f32| {
                    // SAFETY: the caller passes 4 readable values at `r` and `i` and 8
                    // writable at `o`, which `vld1q_f32` reads and `vst2q_f32` writes.
                    unsafe { vst2q_f32(o, float32x4x2_t(vld1q_f32(r), vld1q_f32(i))) }
                }
            );
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn deint_f32(_t: Neon, input: &[f32], re: &mut [f32], im: &mut [f32]) {
            // Sixteen samples per step: four `ld2`, and the parts stored as `stp` of two `q`
            // registers (`vst1q_f32` of neighbouring addresses), in groups of eight steps (128
            // samples per pass, the pass of the scalar's vectorised loop; the steps of four
            // samples took 1.05 / 1.12 cycles per sample against 1.04 / 1.05 of the
            // scalar). The `cortex-a72` model stores 16 bytes per two cycles, so the loop is
            // bound at 1.0 cycles per sample there in every form; `cortex-a76` dispatches the
            // micro-ops of the `ld2` and the `stp` at its limit. `ldp` with `uzp1` / `uzp2`
            // (three micro-ops per `uzp` on `cortex-a72`) and `st1` of two registers (two `mov`
            // per eight samples to pair the parts of two `ld2`) were slower in `llvm-mca`
            // (K-deinterleave-1).
            whole_deint!(
                input,
                re,
                im,
                16,
                32,
                |c: &[f32; 32], r: &mut [f32; 16], i: &mut [f32; 16]| {
                    // SAFETY: `c` is the 32 values that the four `vld2q_f32` read, `r` and `i`
                    // the 16 that the four `vst1q_f32` of each write.
                    unsafe {
                        for k in 0..4 {
                            let v = vld2q_f32(c.as_ptr().add(8 * k));
                            vst1q_f32(r.as_mut_ptr().add(4 * k), v.0);
                            vst1q_f32(i.as_mut_ptr().add(4 * k), v.1);
                        }
                    }
                }
            );
        }
    );

    fearless_simd::kernel!(
        #[inline]
        pub(crate) fn int_i16(_t: Neon, re: &[i16], im: &[i16], out: &mut [i16]) {
            whole_int_st2!(
                re,
                im,
                out,
                8,
                |r: *const i16, i: *const i16, o: *mut i16| {
                    // SAFETY: the caller passes 8 readable values at `r` and `i` and 16
                    // writable at `o`, which `vld1q_s16` reads and `vst2q_s16` writes.
                    unsafe { vst2q_s16(o, int16x8x2_t(vld1q_s16(r), vld1q_s16(i))) }
                }
            );
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn deint_i16(_t: Neon, input: &[i16], re: &mut [i16], im: &mut [i16]) {
            whole_deint!(
                input,
                re,
                im,
                8,
                16,
                |c: &[i16; 16], r: &mut [i16; 8], i: &mut [i16; 8]| {
                    // SAFETY: `c` is the 16 values that `vld2q_s16` reads, `r` and `i` the 8 that
                    // `vst1q_s16` writes.
                    unsafe {
                        let v = vld2q_s16(c.as_ptr());
                        vst1q_s16(r.as_mut_ptr(), v.0);
                        vst1q_s16(i.as_mut_ptr(), v.1);
                    }
                }
            );
        }
    );
}

/// The NEON path of the `C32` oscillator (see [`osc_x86`]): the cosines and the sines of four
/// samples planar from the pairs of the table, stored interleaved by `st2` (K-oscillate-4).
#[cfg(feature = "nco-tables")]
#[allow(unsafe_code)]
pub(crate) mod osc_neon {
    use core::arch::aarch64::{float32x4x2_t, uint32x4_t, vaddq_u32, vdupq_n_u32, vst2q_f32};

    use fearless_simd::{prelude::*, u32x4};

    use crate::aarch64::table::nco_f32_x4;

    fearless_simd::kernel!(
        pub(crate) fn f32(t: Neon, phase: u32, step: u32, out: &mut [f32]) -> usize {
            let s = |k: u32| phase.wrapping_add(k.wrapping_mul(step));
            let mut p: uint32x4_t = u32x4::simd_from(t, [s(0), s(1), s(2), s(3)]).into();
            let inc = vdupq_n_u32(step.wrapping_mul(4));
            let (vectors, _) = out.as_chunks_mut::<8>();
            for y in vectors.iter_mut() {
                let (cos, sin) = nco_f32_x4(t, p);
                // SAFETY: `y` is a chunk of exactly 8 floats, which `vst2q_f32` writes.
                unsafe { vst2q_f32(y.as_mut_ptr(), float32x4x2_t(cos, sin)) };
                p = vaddq_u32(p, inc);
            }
            vectors.len() * 4
        }
    );
}
