//! The `f32` pair of NEON in 64-bit vectors, as KFR's `iir_state<float, 2>` on NEON: one
//! `float32x2_t` `[A, B]` per quantity, so that every operation of a step is one instruction
//! of one micro-operation. With the 128-bit vectors of [`PairF32`] every operation is two
//! micro-operations on the Cortex-A72, and the compiler moved their unused upper halves
//! through a general register on the chain from one output to the next.

use core::arch::aarch64::{
    float32x2_t, vadd_f32, vbic_u32, vbsl_f32, vcalt_f32, vcreate_u32, vdup_n_f32, vext_f32,
    vget_lane_f32, vget_lane_u64, vmul_f32, vorr_u32, vreinterpret_f32_u32, vreinterpret_u32_f32,
    vreinterpret_u64_u32, vset_lane_f32, vsub_f32,
};

use fearless_simd::Neon;

use crate::generic::biquad::{BLOCK, Pair, PairReal, cascade_pairs, coef, store_f32};

fearless_simd::kernel!(
    pub(crate) fn cascade(
        t: Neon,
        coefs: &[[f32; 5]],
        hist: &mut [f32],
        phase: usize,
        input: &[f32],
        out: &mut [f32],
    ) {
        cascade_pairs::<PairNeon>(t, coefs, hist, phase, input, out);
    }
);

/// Functions of the token around intrinsics (see `fearless_simd::kernel!`), as in the
/// module `int`.
macro_rules! kernels {
    ($($(#[$m:meta])* fn $name:ident($tok:ident $(, $a:ident: $ty:ty)*) -> $ret:ty {
        $($body:tt)*
    })*) => {$(
        $(#[$m])*
        #[inline(always)]
        fn $name(t: $tok $(, $a: $ty)*) -> $ret {
            fearless_simd::kernel!(
                #[inline(always)]
                fn inner(_t: $tok $(, $a: $ty)*) -> $ret { $($body)* }
            );
            inner(t $(, $a)*)
        }
    )*};
}

kernels! {
    /// `[a, b]`.
    fn ab(Neon, a: f32, b: f32) -> float32x2_t { vset_lane_f32::<1>(b, vdup_n_f32(a)) }
    /// `[x, y A]`: the input of A and the last output of A as the input of B.
    fn feed(Neon, x: f32, y: float32x2_t) -> float32x2_t { vext_f32::<1>(vdup_n_f32(x), y) }
    /// The lane A (`a`) or B (`!a`) of `x`, the other one of `y`.
    fn pick(Neon, a: bool, x: float32x2_t, y: float32x2_t) -> float32x2_t {
        let m = vcreate_u32(if a { 0x0000_0000_ffff_ffff } else { 0xffff_ffff_0000_0000 });
        vbsl_f32(m, x, y)
    }
    /// `[lane A, lane B]`.
    fn lanes(Neon, v: float32x2_t) -> [f32; 2] {
        [vget_lane_f32::<0>(v), vget_lane_f32::<1>(v)]
    }
    /// The lane B.
    fn lane_b(Neon, v: float32x2_t) -> f32 { vget_lane_f32::<1>(v) }
    /// `flush_denormal` on both lanes, as [`crate::generic::biquad::flushed`]: `|s| < limit`
    /// becomes `+0.0`.
    fn flushed(Neon, s: float32x2_t, limit: float32x2_t) -> float32x2_t {
        let tiny = vcalt_f32(s, limit);
        vreinterpret_f32_u32(vbic_u32(vreinterpret_u32_f32(s), tiny))
    }
    /// Whether a lane of `a` or of `b` is below `limit` in magnitude.
    fn any_tiny(Neon, a: float32x2_t, b: float32x2_t, limit: float32x2_t) -> bool {
        vget_lane_u64::<0>(vreinterpret_u64_u32(vorr_u32(
            vcalt_f32(a, limit),
            vcalt_f32(b, limit),
        ))) != 0
    }
    /// `y = b0 x + s1`, `s1 = (b1 x + s2) - a1 y`, `s2 = b2 x - a2 y` in both lanes: the
    /// scalar's `df2t`; `c` is `[b0, b1, b2, a1, a2]`, `s` is `[s1, s2]`.
    fn df2t(Neon, c: &[float32x2_t; 5], s: [float32x2_t; 2], x: float32x2_t)
        -> (float32x2_t, [float32x2_t; 2])
    {
        let [b0, b1, b2, a1, a2] = *c;
        let [s1, s2] = s;
        let y = vadd_f32(vmul_f32(b0, x), s1);
        let s1 = vsub_f32(vadd_f32(vmul_f32(b1, x), s2), vmul_f32(a1, y));
        let s2 = vsub_f32(vmul_f32(b2, x), vmul_f32(a2, y));
        (y, [s1, s2])
    }
}

/// Two `f32` sections A and B: every vector is `[A, B]`.
struct PairNeon {
    t: Neon,
    /// `[b0, b1, b2, a1, a2]`.
    c: [float32x2_t; 5],
    limit: float32x2_t,
    /// `[s1, s2]`.
    s: [float32x2_t; 2],
    /// The outputs of the last step.
    y: float32x2_t,
}

impl PairNeon {
    /// A step that changes only the state of A (`first`) or only that of B.
    #[inline(always)]
    fn masked(&mut self, xv: float32x2_t, flush: bool, first: bool) -> float32x2_t {
        let (y, mut s) = df2t(self.t, &self.c, self.s, xv);
        if flush {
            s = s.map(|v| flushed(self.t, v, self.limit));
        }
        let [s1, s2] = s;
        let [o1, o2] = self.s;
        self.s = [pick(self.t, first, s1, o1), pick(self.t, first, s2, o2)];
        y
    }
}

impl PairReal for PairNeon {
    type Tok = Neon;

    #[inline(always)]
    fn new(t: Neon, a: &[f32; 5], b: &[f32; 5], h: &[f32]) -> Self {
        let at = |i: usize| h.get(i).copied().unwrap_or(0.0);
        let c = |i: usize| ab(t, coef(a, i), coef(b, i));
        PairNeon {
            t,
            c: [c(0), c(1), c(2), c(3), c(4)],
            limit: ab(t, 1e-30, 1e-30),
            s: [ab(t, at(0), at(4)), ab(t, at(1), at(5))],
            y: ab(t, 0.0, 0.0),
        }
    }

    #[inline(always)]
    fn store(&self, h: &mut [f32]) {
        let [[s1a, s1b], [s2a, s2b]] = self.s.map(|v| lanes(self.t, v));
        store_f32(h, [s1a, s2a, s1b, s2b]);
    }
}

impl Pair for PairNeon {
    type T = f32;

    #[inline(always)]
    fn fill(&mut self, x: f32, flush: bool) {
        self.y = self.masked(ab(self.t, x, 0.0), flush, true);
    }

    #[inline(always)]
    fn step(&mut self, x: f32) -> f32 {
        let (y, s) = df2t(self.t, &self.c, self.s, feed(self.t, x, self.y));
        self.s = s;
        self.y = y;
        lane_b(self.t, y)
    }

    #[inline(always)]
    fn drain(&mut self, flush: bool) -> f32 {
        let xv = feed(self.t, 0.0, self.y);
        lane_b(self.t, self.masked(xv, flush, false))
    }

    #[inline(always)]
    fn block(&mut self, x: &[f32; BLOCK], o: &mut [f32; BLOCK]) {
        for (o, x) in o.iter_mut().zip(x) {
            *o = self.step(*x);
        }
        self.flush();
    }

    #[inline(always)]
    /// The flush behind a branch, as for [`crate::generic::biquad::PairF32`].
    fn flush(&mut self) {
        let [s1, s2] = self.s;
        if any_tiny(self.t, s1, s2, self.limit) {
            self.s = self.s.map(|v| flushed(self.t, v, self.limit));
        }
    }
}
