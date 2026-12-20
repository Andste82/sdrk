//! The soft bits per component lane, interleaved by `st2` (16-QAM), `st3` (64-QAM), `st4`
//! (256-QAM) and transposed pairs (1024-QAM); 4-QAM is a product per component. A loop for
//! the scale 1 without the products, as on x86.
#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the slices of the unrolled bodies before optimization; the loops \
              keep them in registers"
)]
#![allow(unsafe_code)]

use crate::generic::qam::blocks;
use core::arch::aarch64::{
    float32x2_t, float32x4_t, float32x4x2_t, float32x4x3_t, float32x4x4_t, uint32x4_t, vabsq_f32,
    vandq_u32, vdupq_n_f32, vdupq_n_u32, vget_high_f32, vget_low_f32, vld1q_f32_x4, vmulq_f32,
    vreinterpretq_f32_u32, vreinterpretq_u32_f32, vst1_f32, vst1q_f32_x4, vst1q_lane_f32,
    vst2q_f32, vst3q_f32, vst4q_f32, vsubq_f32, vtrn1q_f32, vtrn2q_f32,
};
use core::arch::asm;
use fearless_simd::f32x4;
use fearless_simd::prelude::*;

/// `$v` times the scale `$sv`, or `$v` itself in the loop of the scale 1.
macro_rules! scaled {
    (true, $sv:expr, $v:expr) => {
        $v
    };
    (false, $sv:expr, $v:expr) => {
        vmulq_f32($sv, $v)
    };
}

/// Stores the two soft bits of four components interleaved into `o`.
#[inline(always)]
fn store2(o: &mut [f32; 8], a: float32x4_t, b: float32x4_t) {
    // SAFETY: `vst2q_f32` writes 8 consecutive `f32` with no alignment requirement beyond
    // that of `f32`, and `o` holds exactly 8 and is borrowed exclusively.
    unsafe { vst2q_f32(o.as_mut_ptr(), float32x4x2_t(a, b)) }
}

/// Stores the three soft bits of four components interleaved into `o`.
#[inline(always)]
fn store3(o: &mut [f32; 12], a: float32x4_t, b: float32x4_t, c: float32x4_t) {
    // SAFETY: `vst3q_f32` writes 12 consecutive `f32` with no alignment requirement beyond
    // that of `f32`, and `o` holds exactly 12 and is borrowed exclusively.
    unsafe { vst3q_f32(o.as_mut_ptr(), float32x4x3_t(a, b, c)) }
}

fearless_simd::kernel!(
    pub(crate) fn qam16(t: Neon, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv, two) = (vdupq_n_f32(s), vdupq_n_f32(c), vdupq_n_f32(2.0));
        macro_rules! run {
            ($unit:tt) => {
                // Four steps per iteration (O7, D3537): with two, the loop was the
                // scalar's own vectorised loop, as fast on both models.
                blocks!(x, out, 4, 8, 4, |i, o| {
                    let xv: float32x4_t = f32x4::from_slice(t, i).into();
                    let v = vmulq_f32(xv, cv);
                    let b0 = scaled!($unit, sv, v);
                    let b1 = scaled!($unit, sv, vsubq_f32(two, vabsq_f32(v)));
                    store2(o, b0, b1);
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

/// Stores the `B` soft-bit vectors `r` of four components interleaved into `o` (`4 B`
/// values): `st2` or `st3` (the generic instance runs for 64-QAM only; 4-QAM, 256-QAM and
/// 1024-QAM have paths of their own below).
macro_rules! store {
    (2, $t:expr, $o:expr, $r:expr) => {{
        let [a, b] = $r;
        store2($o, a, b);
    }};
    (3, $t:expr, $o:expr, $r:expr) => {{
        let [a, b, c] = $r;
        store3($o, a, b, c);
    }};
}

/// The generic instance of `$b` bits per axis (M44.2 §2): the recursion per component lane
/// (`t_0 = x c`, `t_i = 2^(B - i) - |t_(i - 1)|`), the products with the scale, and the
/// interleaved store of [`store!`].
macro_rules! generic {
    ($name:ident, $b:tt) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(t: Neon, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
                const B: usize = $b;
                let (sv, cv) = (vdupq_n_f32(s), vdupq_n_f32(c));
                let knees: [float32x4_t; 4] =
                    core::array::from_fn(|i| vdupq_n_f32((1u32 << B.saturating_sub(i + 1)) as f32));
                macro_rules! run {
                    ($unit:tt) => {
                        blocks!(x, out, 4, { 4 * B }, 2, |i, o| {
                            let xv: float32x4_t = f32x4::from_slice(t, i).into();
                            let mut v = vmulq_f32(xv, cv);
                            let mut r = [v; B];
                            for (r, &k) in r.iter_mut().skip(1).zip(&knees) {
                                v = vsubq_f32(k, vabsq_f32(v));
                                *r = v;
                            }
                            let r = r.map(|v| scaled!($unit, sv, v));
                            store!($b, t, o, r);
                        })
                    };
                }
                if s == 1.0 { run!(true) } else { run!(false) }
            }
        );
    };
}
generic!(g3, 3);

/// One step of the recursion, `k - |v|`.
macro_rules! step {
    ($k:expr, $v:expr) => {
        vsubq_f32($k, vabsq_f32($v))
    };
}

/// `v`, unchanged, as a value the compiler cannot look into (an empty `asm!` block in the
/// vector register, no instruction), for 1024-QAM: a step's output passes through here
/// before its absolute value is taken, so that it stays `fsub` and `fabs` (see
/// [`step_and!`] for the fold it prevents). The block stays for 1024-QAM (open item IDOC-1,
/// D3647): with [`step_and!`] in its place the loop took 4.51 against 4.39 cycles per eight
/// symbols on `cortex-a76` in `llvm-mca` (CI run 49164156615: 9.03 against 8.78 cycles per
/// symbol, +2.8 %; `cortex-a72` the same), and the `bic` with the sign bit, the mask for
/// the first step too and the folded `fabd` for the last step were no better (`fabd` costs
/// `cortex-a72` 5.5 %). 256-QAM takes [`step_and!`] at no cost.
#[inline(always)]
fn kept(v: float32x4_t) -> float32x4_t {
    let mut r = v;
    // SAFETY: an empty block: no instruction, no memory, stack or flags.
    unsafe {
        asm!(
            "/* {r:v} */",
            r = inout(vreg) r,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    r
}

/// A step of the recursion, `k - |v|`, whose absolute value is the `and` of the bits of `v`
/// with `abs`, the mask `0x7fff_ffff` of [`abs_mask`]. LLVM folds `|k - a|` into `fabd`,
/// which takes two cycles of a vector pipe on `cortex-a72` (`fabs` one): where the
/// recursion needs both `k - a` (a soft bit) and its absolute value (the next step), the
/// folded form is an `fsub` and an `fabd` per step instead of an `fsub` and an `fabs`. With
/// a mask the compiler does not see as the sign mask, the absolute value is an `and` (one
/// cycle, as `fabs`) that it cannot fold. The same bits as `fabs`, which clears the sign
/// bit only. (Until O9 the step's output of 256-QAM passed through the empty `asm!` block of
/// [`kept`], as that of 1024-QAM still does; D3647.)
macro_rules! step_and {
    ($k:expr, $v:expr, $abs:expr) => {
        vsubq_f32(
            $k,
            vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32($v), $abs)),
        )
    };
}

/// The mask `0x7fff_ffff` of every lane for [`step_and!`], made once per call through
/// [`core::hint::black_box`] (outside the loops), so that the compiler does not turn the
/// `and` with it into `fabs`.
#[target_feature(enable = "neon")]
#[inline]
fn abs_mask() -> uint32x4_t {
    core::hint::black_box(vdupq_n_u32(0x7fff_ffff))
}

fearless_simd::kernel!(
    /// 4-QAM: the soft bits are `s x c`, one product per component (none for the scale 1
    /// but the one with `c`); 16 components per step, loaded and stored by one `ld1` and
    /// one `st1` of four registers each (the compiler's loop of the scalar takes two
    /// pairs of registers per step and a product by an element of a register).
    pub(crate) fn qpsk(t: Neon, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let _ = t;
        let (sv, cv) = (vdupq_n_f32(s), vdupq_n_f32(c));
        macro_rules! run {
            ($unit:tt) => {
                blocks!(x, out, 16, 16, 1, |i, o| {
                    // SAFETY: `i` holds the 16 values that `vld1q_f32_x4` reads and `o`
                    // the 16 that `vst1q_f32_x4` writes.
                    let v = unsafe { vld1q_f32_x4(i.as_ptr()) };
                    let r = float32x4x4_t(
                        scaled!($unit, sv, vmulq_f32(v.0, cv)),
                        scaled!($unit, sv, vmulq_f32(v.1, cv)),
                        scaled!($unit, sv, vmulq_f32(v.2, cv)),
                        scaled!($unit, sv, vmulq_f32(v.3, cv)),
                    );
                    // SAFETY: as above.
                    unsafe { vst1q_f32_x4(o.as_mut_ptr(), r) };
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

fearless_simd::kernel!(
    /// 256-QAM: the recursion per component lane (see [`step_and!`]) and `st4`, four steps of four
    /// components per iteration (the loop overhead of `cortex-a76`, which dispatches three
    /// micro-ops per cycle and splits `st4` into 13).
    pub(crate) fn qam256(t: Neon, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (vdupq_n_f32(s), vdupq_n_f32(c));
        let (k8, k4, k2) = (vdupq_n_f32(8.0), vdupq_n_f32(4.0), vdupq_n_f32(2.0));
        let abs = abs_mask();
        macro_rules! run {
            ($unit:tt) => {
                blocks!(x, out, 4, 16, 4, |i, o| {
                    let xv: float32x4_t = f32x4::from_slice(t, i).into();
                    let r0 = vmulq_f32(xv, cv);
                    let r1 = step!(k8, r0);
                    let r2 = step_and!(k4, r1, abs);
                    let r3 = step_and!(k2, r2, abs);
                    let [a, b, c, d] = [r0, r1, r2, r3].map(|v| scaled!($unit, sv, v));
                    // SAFETY: `vst4q_f32` writes 16 consecutive `f32`, and `o` holds
                    // exactly 16 and is borrowed exclusively.
                    unsafe { vst4q_f32(o.as_mut_ptr(), float32x4x4_t(a, b, c, d)) }
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

fearless_simd::kernel!(
    /// 1024-QAM: the recursion per component lane (see [`kept`]); the first four soft bits of
    /// the four components transposed by `trn1` / `trn2` of 32-bit lanes and stored as
    /// pairs (`o[5 j ..]`, two lanes of one stream pair each), the fifth stored lane by
    /// lane (the scalar's loop builds the output vectors by element insertions, two
    /// micro-ops each on `cortex-a72`).
    pub(crate) fn qam1024(t: Neon, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (vdupq_n_f32(s), vdupq_n_f32(c));
        let (k16, k8) = (vdupq_n_f32(16.0), vdupq_n_f32(8.0));
        let (k4, k2) = (vdupq_n_f32(4.0), vdupq_n_f32(2.0));
        macro_rules! run {
            ($unit:tt) => {
                blocks!(x, out, 4, 20, 2, |i, o| {
                    let xv: float32x4_t = f32x4::from_slice(t, i).into();
                    let r0 = vmulq_f32(xv, cv);
                    let r1 = kept(step!(k16, r0));
                    let r2 = kept(step!(k8, r1));
                    let r3 = kept(step!(k4, r2));
                    let r4 = step!(k2, r3);
                    let [r0, r1, r2, r3, r4] = [r0, r1, r2, r3, r4].map(|v| scaled!($unit, sv, v));
                    // `[r0 r1]` and `[r2 r3]` of the components 0 and 2 (`trn1`), 1 and 3
                    // (`trn2`).
                    let (e0, o0) = (vtrn1q_f32(r0, r1), vtrn2q_f32(r0, r1));
                    let (e1, o1) = (vtrn1q_f32(r2, r3), vtrn2q_f32(r2, r3));
                    let (o, _) = o.as_chunks_mut::<5>();
                    if let [p0, p1, p2, p3] = o {
                        store5(p0, vget_low_f32(e0), vget_low_f32(e1), r4, 0);
                        store5(p1, vget_low_f32(o0), vget_low_f32(o1), r4, 1);
                        store5(p2, vget_high_f32(e0), vget_high_f32(e1), r4, 2);
                        store5(p3, vget_high_f32(o0), vget_high_f32(o1), r4, 3);
                    }
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

/// Stores the five soft bits of one component: `lo` (the first two), `hi` (the next two)
/// and lane `lane` of `last`.
#[inline(always)]
fn store5(o: &mut [f32; 5], lo: float32x2_t, hi: float32x2_t, last: float32x4_t, lane: usize) {
    let p = o.as_mut_ptr();
    // SAFETY: the stores write `o[0..2]`, `o[2..4]` and `o[4]`, all within the five values
    // of `o`, which is borrowed exclusively.
    unsafe {
        vst1_f32(p, lo);
        vst1_f32(p.add(2), hi);
        match lane {
            0 => vst1q_lane_f32::<0>(p.add(4), last),
            1 => vst1q_lane_f32::<1>(p.add(4), last),
            2 => vst1q_lane_f32::<2>(p.add(4), last),
            _ => vst1q_lane_f32::<3>(p.add(4), last),
        }
    }
}
