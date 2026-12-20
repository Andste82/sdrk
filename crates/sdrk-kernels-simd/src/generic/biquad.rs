//! `biquad` (`C32`, `CQ15`) and `biquad_real` (`f32`, `Q15`): a wavefront over the sections of
//! the cascade (decision D18).
//!
//! The sections of a cascade are in series, and each is a recursion: every output depends on
//! the previous output of the same section. Two consecutive sections still run side by side in
//! the lanes of one vector when the second one is one sample behind the first: at step `t` the
//! lanes of section `k0` filter the sample `t` and those of section `k0 + 1` the sample `t - 1`,
//! whose input is the output of section `k0` from step `t - 1`. Every lane does exactly the
//! operations of the scalar in the same order, so the result is the scalar's, bit for bit.
//! A call runs one step more than it has samples: the first step (the fill) leaves the state of
//! the second section unchanged, the last one (the drain) that of the first, with a lane mask,
//! so that the state after the call is the scalar's and the next call starts from it (the
//! result does not depend on how the input is split into calls).
//!
//! The cascade runs pair by pair over the whole buffer (the first pair reads the input, the
//! others filter the output in place); an odd last section runs alone (the two-lane path of
//! `C32` and `CQ15`, the scalar code of the scalar for `f32` and `Q15`). Padding a missing
//! section with a pass-through section would not do: `x + 0.0` turns `-0.0` into `+0.0`.
//!
//! - **`f32`:** the layout of KFR's `iir_state<float, 2>`: one vector per quantity (`s1`, `s2`,
//!   `y`, each coefficient) with the two sections in two lanes, `float32x2_t` on NEON and the
//!   lanes 0 and 1 of an `f32x4` elsewhere. A step is the five products and four sums of the
//!   scalar and one shuffle for the input `[x, y A]`; the chain from one output to the next
//!   is only the product with `a1`, the difference and the sum with `b0 x` (the recursion
//!   itself), the shuffle is off it. The flush after a block of sixteen steps is behind a
//!   branch on whether any state is below the limit, so its compare is off the chain as well.
//! - **`C32`:** one `f32x4` per state, `[re, im]` of the first and of the second section: the
//!   five products and four sums of the scalar per step, on four lanes.
//! - **`f32` flush:** both kinds flush on the schedule of [`FLUSH_PERIOD`]: section `k` after
//!   the sample `n` with `(n + k) % 16 == 15`. In a pair the section `k0 + 1` is at sample
//!   `t - 1` when the section `k0` is at `t`, so both flush after the same step: the loop runs in
//!   blocks of 16 steps between two flushes.
//! - **`Q15`, `CQ15` on x86 from SSE4.1, on NEON and on SIMD128, `Q15` at plain SSE2:** the
//!   pairs run the integer arithmetic of the scalar itself in 64-bit integer lanes (the module
//!   `int`; SIMD128 since O7, D3533; `Q15` at plain SSE2 since O9 with `pmaddwd` and the
//!   feedback coefficients subtracted, `int::x86::Sse2Q`). `CQ15` at plain SSE2 runs the
//!   integer code that LLVM generates for the scalar there, written out (the module
//!   `sse2_int`, D3015).
//! - **`Q15`, `CQ15` elsewhere** (the portable level, and an odd last `CQ15` section
//!   everywhere): the integer arithmetic of the scalar is exact in `f64`: the
//!   products of two 16-bit values have at most 30 bits and five of them sum to less than 2^33, far
//!   below the 53 bits of the mantissa. The coefficients are scaled by 2^-14 (exact), so that the
//!   accumulator is `acc / 2^14`, and `round_shift(acc, 14) = floor(acc / 2^14 + 1/2)`. Where the
//!   level has a vector floor (SSE4.1, NEON, SIMD128) that is one addition and one `floor`; at SSE2
//!   and the portable level it is the round-to-nearest-even of `acc / 2^14 + 2^-15` (the addition
//!   and subtraction of 1.5 * 2^52), which is never on a tie: the value is
//!   `k + (r - 8191.5) / 2^14` for `acc + 2^13 = 2^14 k + r`. A round-to-nearest instruction on
//!   `acc / 2^14 + 1/2` would round the ties to even and is not used. The saturation is a minimum
//!   and a maximum. `Q15` holds the two sections in one `f64x2`, `CQ15` the four components
//!   (`[re, im]` of both) in one `f64x4`; one conversion from and to `i16` per sample serves both
//!   sections. Inside a block of sixteen steps a pair runs the transposed form of the same sum
//!   (`acc = b0 x + s1`, `s1 = (b1 x + s2) - a1 y`, `s2 = b2 x - a2 y`), which is exact as well
//!   and so gives the same accumulator, with two state vectors instead of four; the direct form I
//!   state is rebuilt from the last two steps of the block.

use fearless_simd::{
    Simd as SimdToken, f32x4, f64x2, f64x4, i16x8, i32x4, mask32x4, mask64x2, mask64x4, prelude::*,
};
use sdrk_core::kernels::biquad::{
    Biquad, BiquadReal, BiquadRealState, BiquadSample, BiquadState, FLUSH_PERIOD,
};
use sdrk_core::num::{flush_denormal, round_shift, sat16};
use sdrk_core::{C32, CQ15, Q15, Result};

use crate::Simd;
use crate::level::dispatch_fn;
use crate::util::check_len;

/// The steps between two flushes.
const BLOCK: usize = 16;
const _: () = assert!(FLUSH_PERIOD == BLOCK);

/// The coefficient `i` of a section (zero outside, which never happens).
#[inline(always)]
fn coef<T: Copy + Default>(c: &[T; 5], i: usize) -> T {
    c.get(i).copied().unwrap_or_default()
}

/// Whether the flush is due after the step `t` of a call; `phase` is the phase of the state
/// plus the index of the (first) section, modulo the period.
#[inline(always)]
fn due(phase: usize, t: usize) -> bool {
    (phase + t) % BLOCK == BLOCK - 1
}

// The entries of the four kernels, one function per level (see `dispatch_fn!`): with the level
// detected at run time, `dispatch!` hands the kernel a closure over references, and the state of
// the sections then stays in memory instead of in registers (about a third more instructions per
// sample for `Q15` and `CQ15` at AVX2).
dispatch_fn!(
    fn run_f32(coefs: &[[f32; 5]], hist: &mut [f32], phase: usize, input: &[f32], out: &mut [f32])
        => cascade_f32
);
dispatch_fn!(
    fn run_c32(coefs: &[[f32; 5]], hist: &mut [C32], phase: usize, input: &[C32], out: &mut [C32])
        => cascade_c32
);
dispatch_fn!(
    fn run_q15(coefs: &[[i16; 5]], hist: &mut [i16], input: &[i16], out: &mut [i16])
        => cascade_q15
);
dispatch_fn!(
    fn run_cq15(
        coefs: &[[i16; 5]],
        hist: &mut [[i16; 2]],
        input: &[[i16; 2]],
        out: &mut [[i16; 2]],
    ) => cascade_cq15
);

// ---------------------------------------------------------------------------------------------
// The two drivers

/// Two consecutive sections in the lanes of one vector, the second one sample behind.
trait Pair {
    /// One sample.
    type T: Copy + Default;
    /// The first step of a call: the first section filters `x`, the second one keeps its
    /// state; both are flushed if `flush` (the second one was flushed after the same sample
    /// already, and the flush does not change a flushed value).
    fn fill(&mut self, x: Self::T, flush: bool);
    /// One step: the first section filters `x`, the second one the output of the first from
    /// the step before, which is returned.
    fn step(&mut self, x: Self::T) -> Self::T;
    /// The last step of a call: only the second section filters (and is flushed if `flush`);
    /// returns its output.
    fn drain(&mut self, flush: bool) -> Self::T;
    /// Sixteen steps and the flush after the last one: `x` the inputs of the first section,
    /// `o` the outputs of the second section, one sample earlier.
    fn block(&mut self, x: &[Self::T; BLOCK], o: &mut [Self::T; BLOCK]);
    /// The flush of both sections.
    fn flush(&mut self);
}

/// One section.
trait One {
    /// One sample.
    type T: Copy + Default;
    fn step(&mut self, x: Self::T) -> Self::T;
    /// Sixteen samples and the flush after the last one.
    fn block(&mut self, x: &[Self::T; BLOCK], o: &mut [Self::T; BLOCK]);
    fn flush(&mut self);
}

/// The sample `t` of the input of a pass: of `input` for the first pass, else of `io`.
#[inline(always)]
fn sample<T: Copy + Default>(input: Option<&[T]>, io: &[T], t: usize) -> T {
    input.unwrap_or(io).get(t).copied().unwrap_or_default()
}

/// One step of a pair at the step `t` of a pass, the output to the sample `t - 1` (`t >= 1`).
/// A function, not a closure: with the level detected at run time a closure is not compiled with
/// the target features of the level.
#[inline(always)]
fn pair_single<P: Pair>(p: &mut P, input: Option<&[P::T]>, io: &mut [P::T], t: usize) {
    let y = p.step(sample(input, io, t));
    if let Some(o) = io.get_mut(t.wrapping_sub(1)) {
        *o = y;
    }
}

/// One step of a single section at the sample `t` of a pass.
#[inline(always)]
fn one_single<O: One>(s: &mut O, input: Option<&[O::T]>, io: &mut [O::T], t: usize) {
    let y = s.step(sample(input, io, t));
    if let Some(o) = io.get_mut(t) {
        *o = y;
    }
}

/// One pass of a pair over the buffer: from `input` to `io`, or in place if `input` is `None`.
/// `phase` is the phase of the state plus the index of the first section of the pair.
#[inline(always)]
fn run_pair<P: Pair>(p: &mut P, phase: usize, input: Option<&[P::T]>, io: &mut [P::T]) {
    let n = io.len();
    if n == 0 {
        return;
    }
    p.fill(sample(input, io, 0), due(phase, 0));
    // The steps 1 ..= n - 1 have both sections; the first flush is after the step `lead`.
    let last = n - 1;
    let lead = BLOCK - (phase + 1) % BLOCK;
    if lead > last {
        for t in 1..=last {
            pair_single(p, input, io, t);
        }
    } else {
        for t in 1..=lead {
            pair_single(p, input, io, t);
        }
        p.flush();
        let mut t = lead + 1;
        while t + BLOCK <= n {
            match input {
                Some(input) => {
                    if let (Some(x), Some(o)) =
                        (input.get(t..t + BLOCK), io.get_mut(t - 1..t + BLOCK - 1))
                        && let (Ok(x), Ok(o)) = (
                            <&[P::T; BLOCK]>::try_from(x),
                            <&mut [P::T; BLOCK]>::try_from(o),
                        )
                    {
                        p.block(x, o);
                    }
                }
                None => {
                    // The inputs `t ..= t + 15` are read before the outputs `t - 1 ..= t + 14`
                    // are written.
                    if let Some(w) = io.get_mut(t - 1..t + BLOCK) {
                        let mut x = [P::T::default(); BLOCK];
                        if let Some(src) = w.get(1..) {
                            x.copy_from_slice(src);
                        }
                        if let Some(o) = w.get_mut(..BLOCK)
                            && let Ok(o) = <&mut [P::T; BLOCK]>::try_from(o)
                        {
                            p.block(&x, o);
                        }
                    }
                }
            }
            t += BLOCK;
        }
        for t in t..=last {
            pair_single(p, input, io, t);
        }
    }
    let y = p.drain(due(phase, n));
    if let Some(o) = io.get_mut(last) {
        *o = y;
    }
}

/// One pass of a single section over the buffer, as [`run_pair`]; `phase` is the phase of the
/// state plus the index of the section.
#[inline(always)]
fn run_one<O: One>(s: &mut O, phase: usize, input: Option<&[O::T]>, io: &mut [O::T]) {
    let n = io.len();
    // The first flush is after the sample `lead - 1`.
    let lead = BLOCK - phase % BLOCK;
    if lead > n {
        for t in 0..n {
            one_single(s, input, io, t);
        }
        return;
    }
    for t in 0..lead {
        one_single(s, input, io, t);
    }
    s.flush();
    let mut t = lead;
    while t + BLOCK <= n {
        let mut x = [O::T::default(); BLOCK];
        if let Some(src) = input.unwrap_or(io).get(t..t + BLOCK) {
            x.copy_from_slice(src);
        }
        if let Some(o) = io.get_mut(t..t + BLOCK)
            && let Ok(o) = <&mut [O::T; BLOCK]>::try_from(o)
        {
            s.block(&x, o);
        }
        t += BLOCK;
    }
    for t in t..n {
        one_single(s, input, io, t);
    }
}

/// A mask of the lanes `0 .. lanes / 2` (the first section of a pair) or of the others.
#[inline(always)]
fn first_half_f32<S: SimdToken>(simd: S, first: bool) -> mask32x4<S> {
    let idx = f32x4::simd_from(simd, [0.0, 0.0, 1.0, 1.0]);
    if first {
        idx.simd_lt(f32x4::splat(simd, 0.5))
    } else {
        idx.simd_gt(f32x4::splat(simd, 0.5))
    }
}

/// `flush_denormal` on every lane: the lanes below `1e-30` become `+0.0`, the others (NaN
/// included) stay. The mask is used as the bits it is: `select` would add a compare of the
/// mask with zero (`pcmpgtd`) to turn it into the representation of a boolean vector.
#[inline(always)]
fn flushed<S: SimdToken>(s: f32x4<S>, limit: f32x4<S>) -> f32x4<S> {
    let tiny = s.abs().simd_lt(limit).to_vector();
    (s.bitcast::<i32x4<S>>() & !tiny).bitcast()
}

// ---------------------------------------------------------------------------------------------
// f32

/// Transposed direct form II of one `f32` component without the flush: the scalar's code.
#[inline(always)]
fn df2t(c: &[f32; 5], s: &mut [f32; 2], x: f32) -> f32 {
    let [b0, b1, b2, a1, a2] = *c;
    let y = b0 * x + s[0];
    s[0] = (b1 * x + s[1]) - a1 * y;
    s[1] = b2 * x - a2 * y;
    y
}

/// A mask of the lane 0 (the first section of an `f32` pair) or of the others.
#[inline(always)]
fn lane0_f32<S: SimdToken>(simd: S, first: bool) -> mask32x4<S> {
    let idx = f32x4::simd_from(simd, [0.0, 1.0, 1.0, 1.0]);
    if first {
        idx.simd_lt(f32x4::splat(simd, 0.5))
    } else {
        idx.simd_gt(f32x4::splat(simd, 0.5))
    }
}

/// Two `f32` sections A and B in the lanes 0 and 1 of one vector per quantity, as KFR's
/// `iir_state<float, 2>`: `s1 = [s1 A, s1 B, ..]`, `s2 = [s2 A, s2 B, ..]`, the coefficients
/// `[c A, c B, 0, 0]`; the lanes 2 and 3 are never read. The chain from one output to the next
/// is the product with `a1`, the difference and the sum with `b0 x`, the arithmetic of the
/// recursion itself; the input `[x, y A, x, y B]` (one `unpcklps` of the broadcast `x` and
/// the last output) is off that chain. The flush after a block is behind a branch, and the
/// state passes [`PairF32::opaque`] between two blocks.
struct PairF32<S: SimdToken> {
    simd: S,
    b0: f32x4<S>,
    b1: f32x4<S>,
    b2: f32x4<S>,
    a1: f32x4<S>,
    a2: f32x4<S>,
    limit: f32x4<S>,
    s1: f32x4<S>,
    s2: f32x4<S>,
    /// The outputs of the last step: A in the lane 0, B in the lane 1.
    y: f32x4<S>,
    /// SIMD128: the indices of a swizzle that writes zero to the lane 0 and the lane 0 to the
    /// others ([`PairF32::input`]), through `black_box` once per pass of a pair, so that LLVM
    /// does not turn the swizzle into a shuffle (it does with constant indices) and merge it with
    /// the insertion of `x` into one two-input shuffle.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    lane0: core::arch::wasm32::v128,
    /// x86-64 from SSE4.2: the identity indices of a byte swizzle (`pshufb`), through
    /// `black_box` once per pass of a pair, so that [`PairF32::opaque`] keeps the state in its
    /// register (O11, D3745).
    #[cfg(target_arch = "x86_64")]
    ident: fearless_simd::u8x16<S>,
    /// Plain SSE2: zero, through `black_box` once per pass of a pair, the count of the 64-bit
    /// shift (`psrlq`) of [`PairF32::opaque`].
    #[cfg(target_arch = "x86_64")]
    zero: u32,
}

/// A pair of `f32` sections: [`PairF32`], or the `float32x2_t` pair of NEON.
trait PairReal: Pair<T = f32> {
    type Tok: Copy;
    /// `h` holds the eight history entries of the two sections.
    fn new(t: Self::Tok, a: &[f32; 5], b: &[f32; 5], h: &[f32]) -> Self;
    fn store(&self, h: &mut [f32]);
}

impl<S: SimdToken> PairReal for PairF32<S> {
    type Tok = S;

    #[inline(always)]
    fn new(simd: S, a: &[f32; 5], b: &[f32; 5], h: &[f32]) -> Self {
        let at = |i: usize| h.get(i).copied().unwrap_or(0.0);
        let c = |i: usize| f32x4::simd_from(simd, [coef(a, i), coef(b, i), 0.0, 0.0]);
        PairF32 {
            simd,
            b0: c(0),
            b1: c(1),
            b2: c(2),
            a1: c(3),
            a2: c(4),
            limit: f32x4::splat(simd, 1e-30),
            // `[s A, s B, s A, s B]` by vector operations: written lane by lane (`simd_from`) the
            // state was split into its lanes across the loop of the blocks (O11, D3745). The
            // lanes 2 and 3 are never read.
            s1: f32x4::splat(simd, at(0)).zip_low(f32x4::splat(simd, at(4))),
            s2: f32x4::splat(simd, at(1)).zip_low(f32x4::splat(simd, at(5))),
            y: f32x4::splat(simd, 0.0),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            lane0: core::hint::black_box(core::arch::wasm32::u8x16(
                0x80, 0x80, 0x80, 0x80, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
            )),
            // `black_box` keeps the compiler from seeing that the indices are the identity, so
            // that it neither removes the swizzle nor looks through it (see `opaque`).
            #[cfg(target_arch = "x86_64")]
            ident: fearless_simd::u8x16::simd_from(
                simd,
                core::hint::black_box([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
            ),
            // The same for the shift count of plain SSE2.
            #[cfg(target_arch = "x86_64")]
            zero: core::hint::black_box(0),
        }
    }

    #[inline(always)]
    fn store(&self, h: &mut [f32]) {
        // `[s1 A, s2 A, s1 B, s2 B]` by one vector operation, not by reading the lanes of the
        // state in place.
        store_f32(h, self.s1.zip_low(self.s2).into());
    }
}

/// Writes `[s1 A, s2 A, s1 B, s2 B]` to the history entries of a pair.
#[inline(always)]
fn store_f32(h: &mut [f32], s: [f32; 4]) {
    for (i, v) in [0, 1, 4, 5].into_iter().zip(s) {
        if let Some(d) = h.get_mut(i) {
            *d = v;
        }
    }
}

impl<S: SimdToken> PairF32<S> {
    /// The outputs and the new state for the inputs `xv = [x A, x B, ..]`: the scalar's
    /// `df2t` in every lane.
    #[inline(always)]
    fn next(&self, xv: f32x4<S>) -> (f32x4<S>, f32x4<S>, f32x4<S>) {
        let y = self.b0 * xv + self.s1;
        let s1 = (self.b1 * xv + self.s2) - self.a1 * y;
        let s2 = self.b2 * xv - self.a2 * y;
        (y, s1, s2)
    }

    /// One step: the outputs `[y A, y B, ..]`, the new state.
    #[inline(always)]
    fn advance(&mut self, x: f32) -> f32x4<S> {
        let (y, s1, s2) = self.next(self.input(x));
        self.s1 = s1;
        self.s2 = s2;
        self.y = y;
        y
    }

    /// `[x, y A, ..]`: the input of A and the last output of A as the input of B.
    ///
    /// SIMD128 (O5, D3360): `[x, y A, y A, y A]` as `[x, 0, 0, 0] | swizzle(y, lane0)`, two
    /// instructions in Cranelift's code (`vpshufb` with the indices in a register and `vpor`,
    /// one cycle each), where the shuffle of `zip_low` was two `vpshufb` with a mask in memory
    /// and a `vpor` on the chain from one output to the next (LLVM folds the splat of `x` into the
    /// shuffle, `[x, y A, x, y B]` becomes the lane pattern `[0, 4, 0, 5]`, which has no
    /// instruction of its own; and every shuffle of shuffles is merged into one). The indices
    /// are not constants to the compiler ([`PairF32::lane0`]), so the swizzle stays a swizzle.
    /// The lanes 2 and 3 are never read (their coefficients are zero).
    #[inline(always)]
    fn input(&self, x: f32) -> f32x4<S> {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32 as w;
            let [a, b, c, d] = *self.y;
            let v = w::v128_or(
                w::f32x4(x, 0.0, 0.0, 0.0),
                w::i8x16_swizzle(w::f32x4(a, b, c, d), self.lane0),
            );
            f32x4::simd_from(
                self.simd,
                [
                    w::f32x4_extract_lane::<0>(v),
                    w::f32x4_extract_lane::<1>(v),
                    w::f32x4_extract_lane::<2>(v),
                    w::f32x4_extract_lane::<3>(v),
                ],
            )
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            f32x4::splat(self.simd, x).zip_low(self.y)
        }
    }

    #[inline(always)]
    fn masked(&mut self, xv: f32x4<S>, flush: bool, first: bool) -> f32x4<S> {
        let (y, mut s1, mut s2) = self.next(xv);
        if flush {
            s1 = flushed(s1, self.limit);
            s2 = flushed(s2, self.limit);
        }
        let m = lane0_f32(self.simd, first);
        self.s1 = m.select(s1, self.s1);
        self.s2 = m.select(s2, self.s2);
        y
    }
}

impl<S: SimdToken> Pair for PairF32<S> {
    type T = f32;

    #[inline(always)]
    fn fill(&mut self, x: f32, flush: bool) {
        self.y = self.masked(f32x4::simd_from(self.simd, [x, 0.0, 0.0, 0.0]), flush, true);
    }

    #[inline(always)]
    fn step(&mut self, x: f32) -> f32 {
        let [_, yb, ..] = *self.advance(x);
        yb
    }

    #[inline(always)]
    fn drain(&mut self, flush: bool) -> f32 {
        let xv = self.input(0.0);
        let [_, yb, ..] = *self.masked(xv, flush, false);
        yb
    }

    #[inline(always)]
    fn block(&mut self, x: &[f32; BLOCK], o: &mut [f32; BLOCK]) {
        // SIMD128: the sixteen steps written out (O5, D3360): in a loop of four steps LLVM's
        // wasm code carried the lanes A and B of the output from one iteration to the next in
        // general registers and rebuilt the vector at the top (`vpextrd`, `vmovd`,
        // `vpbroadcastd`, `vpinsrd` on the chain, once per four steps). The other levels keep
        // the loop of four steps (written out, `sse2` was 3 % slower on `skylake`).
        #[cfg(target_arch = "wasm32")]
        {
            macro_rules! steps {
                ($($i:literal)*) => {$( o[$i] = self.step(x[$i]); )*};
            }
            steps!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (xs, _) = x.as_chunks::<4>();
            let (os, _) = o.as_chunks_mut::<4>();
            for (x, o) in xs.iter().zip(os) {
                let [a, b, c, d] = *x;
                let (y0, y1) = (self.advance(a), self.advance(b));
                let (y2, y3) = (self.advance(c), self.advance(d));
                // The four outputs `[y0 B, y1 B, y2 B, y3 B]` as one vector: the lanes 2 and 3
                // of `[y0 A, y1 A, y0 B, y1 B]` and of `[y2 A, y3 A, y2 B, y3 B]` (O11, D3745),
                // off the chain. Read lane by lane in place (`*y`), the output made the compiler
                // split the vector `y` into lanes across the loop of the blocks and carry them
                // in general registers (`vmovd`, `vpextrd`, `vpinsrd` on the chain once per
                // block).
                let lo = y0.zip_low(y1).bitcast::<f64x2<S>>();
                let hi = y2.zip_low(y3).bitcast::<f64x2<S>>();
                *o = lo.zip_high(hi).bitcast::<f32x4<S>>().into();
            }
        }
        self.flush();
        self.y = self.opaque(self.y);
        self.s1 = self.opaque(self.s1);
        self.s2 = self.opaque(self.s2);
    }

    /// The flush behind a branch on whether a state of A or B is below the limit (the lanes 2
    /// and 3 are not looked at): the branch is predicted, so the compare is off the chain from
    /// `s1` to the next output; the result is the same, a flush changes no other value.
    #[inline(always)]
    fn flush(&mut self) {
        let tiny = self.s1.abs().simd_lt(self.limit) | self.s2.abs().simd_lt(self.limit);
        if tiny.to_bitmask() & 0b11 != 0 {
            self.s1 = flushed(self.s1, self.limit);
            self.s2 = flushed(self.s2, self.limit);
        }
    }
}

impl<S: SimdToken> PairF32<S> {
    /// `v`, unchanged, as a value the compiler cannot look into: the state passes through this
    /// after every block of sixteen steps. Without it the compiler tracked the lanes of the state
    /// across the loop of the blocks and rebuilt the vectors between two blocks from their halves
    /// and the output of A through a general register, on the chain from one output to the next
    /// (0.8 cycles per sample at AVX2 on the Alder Lake model; an `or` with an opaque zero did
    /// not help, the compiler tracks the lanes through an operation per lane). On x86-64 from
    /// SSE4.2 a byte swizzle with the identity indices of [`PairF32::ident`] (one `pshufb`,
    /// O11, D3745): the compiler cannot look through a swizzle whose indices it does not know,
    /// and the vector stays in its register. Until O11 this was [`core::hint::black_box`] of the
    /// vector, which goes through the stack: the state was stored and loaded again once per block,
    /// a chain through memory on the recursion (at AVX-512 lane by lane; IMEM-1, closed by O11).
    /// Plain SSE2 has no byte swizzle (`fearless_simd` runs it lane by lane there); it takes a
    /// 64-bit shift right by the count [`PairF32::zero`] (one `psrlq`), opaque for the same
    /// reason. The value itself on the other targets: there `self` is not read, the method
    /// keeps one signature for every target.
    #[cfg_attr(not(target_arch = "x86_64"), allow(clippy::unused_self))]
    #[inline(always)]
    fn opaque(&self, v: f32x4<S>) -> f32x4<S> {
        #[cfg(target_arch = "x86_64")]
        {
            if self.simd.level().as_sse4_2().is_some() {
                v.swizzle_dyn_within_blocks(self.ident)
            } else {
                self.simd
                    .shr_u64x2(v.bitcast::<fearless_simd::u64x2<S>>(), self.zero)
                    .bitcast()
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            v
        }
    }
}

/// One `f32` section: the scalar's scalar code.
struct OneF32 {
    c: [f32; 5],
    s: [f32; 2],
}

impl One for OneF32 {
    type T = f32;

    #[inline(always)]
    fn step(&mut self, x: f32) -> f32 {
        df2t(&self.c, &mut self.s, x)
    }

    #[inline(always)]
    fn block(&mut self, x: &[f32; BLOCK], o: &mut [f32; BLOCK]) {
        for (o, x) in o.iter_mut().zip(x) {
            *o = df2t(&self.c, &mut self.s, *x);
        }
        self.flush();
    }

    #[inline(always)]
    fn flush(&mut self) {
        self.s = self.s.map(flush_denormal);
    }
}

#[inline(always)]
fn cascade_f32<S: SimdToken>(
    simd: S,
    coefs: &[[f32; 5]],
    hist: &mut [f32],
    phase: usize,
    input: &[f32],
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        return f32_neon::cascade(t, coefs, hist, phase, input, out);
    }
    cascade_pairs::<PairF32<S>>(simd, coefs, hist, phase, input, out);
}

/// The `f32` cascade with the pairs `P`: pair by pair, an odd last section alone.
#[inline(always)]
fn cascade_pairs<P: PairReal>(
    t: P::Tok,
    coefs: &[[f32; 5]],
    hist: &mut [f32],
    phase: usize,
    input: &[f32],
    out: &mut [f32],
) {
    for (j, (c, h)) in coefs.chunks(2).zip(hist.chunks_mut(8)).enumerate() {
        let ph = (phase + 2 * j) % BLOCK;
        let src = (j == 0).then_some(input);
        match c {
            [a, b] => {
                let mut p = P::new(t, a, b, h);
                run_pair(&mut p, ph, src, out);
                p.store(h);
            }
            [a] => {
                let s = [h.first(), h.get(1)].map(|v| v.copied().unwrap_or(0.0));
                let mut one = OneF32 { c: *a, s };
                run_one(&mut one, ph, src, out);
                for (d, v) in h.iter_mut().zip(one.s) {
                    *d = v;
                }
            }
            _ => {}
        }
    }
}

/// The `f32` pair of NEON in 64-bit vectors, as KFR's `iir_state<float, 2>` on NEON: one
/// `float32x2_t` `[A, B]` per quantity, so that every operation of a step is one instruction
/// of one micro-operation. With the 128-bit vectors of [`PairF32`] every operation is two
/// micro-operations on the Cortex-A72, and the compiler moved their unused upper halves
/// through a general register on the chain from one output to the next.
#[cfg(target_arch = "aarch64")]
mod f32_neon {
    use core::arch::aarch64::{
        float32x2_t, vadd_f32, vbic_u32, vbsl_f32, vcalt_f32, vcreate_u32, vdup_n_f32, vext_f32,
        vget_lane_f32, vget_lane_u64, vmul_f32, vorr_u32, vreinterpret_f32_u32,
        vreinterpret_u32_f32, vreinterpret_u64_u32, vset_lane_f32, vsub_f32,
    };

    use fearless_simd::Neon;

    use super::{BLOCK, Pair, PairReal, cascade_pairs, coef, store_f32};

    fearless_simd::kernel!(
        pub(super) fn cascade(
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
        /// `flush_denormal` on both lanes, as [`super::flushed`]: `|s| < limit` becomes `+0.0`.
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
        /// The flush behind a branch, as for [`super::PairF32`].
        fn flush(&mut self) {
            let [s1, s2] = self.s;
            if any_tiny(self.t, s1, s2, self.limit) {
                self.s = self.s.map(|v| flushed(self.t, v, self.limit));
            }
        }
    }
}

impl BiquadReal<f32> for Simd {
    fn biquad_real<C, H>(
        &self,
        s: &mut BiquadRealState<f32, C, H>,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()>
    where
        C: AsRef<[[<f32 as BiquadSample>::Coef; 5]]>,
        H: AsRef<[f32]> + AsMut<[f32]>,
    {
        check_len(input.len(), output.len())?;
        let (coefs, hist, phase) = s.parts_phase_mut();
        run_f32(coefs, hist, phase, input, output);
        s.advance_phase(input.len());
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// C32

/// Two `C32` sections A and B: every vector is `[re A, im A, re B, im B]`.
struct PairC32<S: SimdToken> {
    simd: S,
    b0: f32x4<S>,
    b1: f32x4<S>,
    b2: f32x4<S>,
    a1: f32x4<S>,
    a2: f32x4<S>,
    limit: f32x4<S>,
    s1: f32x4<S>,
    s2: f32x4<S>,
    /// The outputs of the last step.
    y: f32x4<S>,
}

impl<S: SimdToken> PairC32<S> {
    /// `h` holds the eight history entries of the two sections.
    #[inline(always)]
    fn new(simd: S, a: &[f32; 5], b: &[f32; 5], h: &[C32]) -> Self {
        let at = |i: usize| h.get(i).copied().unwrap_or_default();
        let c = |i: usize| {
            let (u, v) = (coef(a, i), coef(b, i));
            f32x4::simd_from(simd, [u, u, v, v])
        };
        let pair = |i: usize, j: usize| {
            let (u, v) = (at(i), at(j));
            f32x4::simd_from(simd, [u.re, u.im, v.re, v.im])
        };
        PairC32 {
            simd,
            b0: c(0),
            b1: c(1),
            b2: c(2),
            a1: c(3),
            a2: c(4),
            limit: f32x4::splat(simd, 1e-30),
            s1: pair(0, 4),
            s2: pair(1, 5),
            y: f32x4::splat(simd, 0.0),
        }
    }

    #[inline(always)]
    fn store(&self, h: &mut [C32]) {
        let [r1a, i1a, r1b, i1b] = *self.s1;
        let [r2a, i2a, r2b, i2b] = *self.s2;
        for (i, re, im) in [(0, r1a, i1a), (1, r2a, i2a), (4, r1b, i1b), (5, r2b, i2b)] {
            if let Some(d) = h.get_mut(i) {
                *d = C32::new(re, im);
            }
        }
    }

    /// The outputs and the new states for the inputs `xv`.
    #[inline(always)]
    fn next(&self, xv: f32x4<S>) -> (f32x4<S>, f32x4<S>, f32x4<S>) {
        let y = xv * self.b0 + self.s1;
        let s1 = (xv * self.b1 + self.s2) - self.a1 * y;
        let s2 = xv * self.b2 - self.a2 * y;
        (y, s1, s2)
    }

    #[inline(always)]
    fn input(&self, re: f32, im: f32) -> f32x4<S> {
        let [ya, yb, _, _] = *self.y;
        f32x4::simd_from(self.simd, [re, im, ya, yb])
    }

    #[inline(always)]
    fn masked(&mut self, xv: f32x4<S>, flush: bool, first: bool) {
        let (y, mut s1, mut s2) = self.next(xv);
        if flush {
            s1 = flushed(s1, self.limit);
            s2 = flushed(s2, self.limit);
        }
        let m = first_half_f32(self.simd, first);
        self.s1 = m.select(s1, self.s1);
        self.s2 = m.select(s2, self.s2);
        self.y = y;
    }
}

impl<S: SimdToken> Pair for PairC32<S> {
    type T = C32;

    #[inline(always)]
    fn fill(&mut self, x: C32, flush: bool) {
        self.masked(
            f32x4::simd_from(self.simd, [x.re, x.im, 0.0, 0.0]),
            flush,
            true,
        );
    }

    #[inline(always)]
    fn step(&mut self, x: C32) -> C32 {
        let (y, s1, s2) = self.next(self.input(x.re, x.im));
        (self.s1, self.s2, self.y) = (s1, s2, y);
        let [_, _, re, im] = *y;
        C32::new(re, im)
    }

    #[inline(always)]
    fn drain(&mut self, flush: bool) -> C32 {
        self.masked(self.input(0.0, 0.0), flush, false);
        let [_, _, re, im] = *self.y;
        C32::new(re, im)
    }

    #[inline(always)]
    fn block(&mut self, x: &[C32; BLOCK], o: &mut [C32; BLOCK]) {
        let x: &[f32; 2 * BLOCK] = bytemuck::cast_ref(x);
        let o: &mut [f32; 2 * BLOCK] = bytemuck::cast_mut(o);
        let (xs, _) = x.as_chunks::<4>();
        let (os, _) = o.as_chunks_mut::<4>();
        for (x, o) in xs.iter().zip(os) {
            let [ar, ai, br, bi] = *x;
            let a = self.step(C32::new(ar, ai));
            let b = self.step(C32::new(br, bi));
            *o = *f32x4::simd_from(self.simd, [a.re, a.im, b.re, b.im]);
        }
        self.flush();
    }

    #[inline(always)]
    fn flush(&mut self) {
        self.s1 = flushed(self.s1, self.limit);
        self.s2 = flushed(self.s2, self.limit);
    }
}

/// One `C32` section in one vector, `s = [s1.re, s1.im, s2.re, s2.im]`: the step is the sum
/// for `y`, the duplicate of `y`, the products with `[b1, b1, b2, b2]` and `[a1, a1, a2, a2]`,
/// the sum with the shifted `s2` (and `-0.0` in the lanes of the new `s2`) and the difference.
struct OneC32<S: SimdToken> {
    simd: S,
    b0: f32x4<S>,
    /// `[b1, b1, b2, b2]`.
    b12: f32x4<S>,
    /// `[a1, a1, a2, a2]`.
    a: f32x4<S>,
    limit: f32x4<S>,
    s: f32x4<S>,
}

impl<S: SimdToken> OneC32<S> {
    #[inline(always)]
    fn new(simd: S, c: &[f32; 5], h: &[C32]) -> Self {
        let [b0, b1, b2, a1, a2] = *c;
        let at = |i: usize| h.get(i).copied().unwrap_or_default();
        let (s1, s2) = (at(0), at(1));
        OneC32 {
            simd,
            b0: f32x4::splat(simd, b0),
            b12: f32x4::simd_from(simd, [b1, b1, b2, b2]),
            a: f32x4::simd_from(simd, [a1, a1, a2, a2]),
            limit: f32x4::splat(simd, 1e-30),
            s: f32x4::simd_from(simd, [s1.re, s1.im, s2.re, s2.im]),
        }
    }

    #[inline(always)]
    fn store(&self, h: &mut [C32]) {
        let [r1, i1, r2, i2] = *self.s;
        if let [h1, h2, ..] = h {
            (*h1, *h2) = (C32::new(r1, i1), C32::new(r2, i2));
        }
    }

    /// One sample; returns the vector with the output in the lanes 0 and 1.
    #[inline(always)]
    fn next(&mut self, re: f32, im: f32) -> f32x4<S> {
        let d = f32x4::simd_from(self.simd, [re, im, re, im]);
        let y = d * self.b0 + self.s;
        let [yr, yi, _, _] = *y;
        let yd = f32x4::simd_from(self.simd, [yr, yi, yr, yi]);
        let [_, _, s2r, s2i] = *self.s;
        let sh = f32x4::simd_from(self.simd, [s2r, s2i, -0.0, -0.0]);
        self.s = (d * self.b12 + sh) - self.a * yd;
        y
    }
}

impl<S: SimdToken> One for OneC32<S> {
    type T = C32;

    #[inline(always)]
    fn step(&mut self, x: C32) -> C32 {
        let y = self.next(x.re, x.im);
        let [re, im, _, _] = *y;
        C32::new(re, im)
    }

    #[inline(always)]
    fn block(&mut self, x: &[C32; BLOCK], o: &mut [C32; BLOCK]) {
        let x: &[f32; 2 * BLOCK] = bytemuck::cast_ref(x);
        let o: &mut [f32; 2 * BLOCK] = bytemuck::cast_mut(o);
        let (xs, _) = x.as_chunks::<4>();
        let (os, _) = o.as_chunks_mut::<4>();
        for (x, o) in xs.iter().zip(os) {
            let [ar, ai, br, bi] = *x;
            let [a0, a1, _, _] = *self.next(ar, ai);
            let [b0, b1, _, _] = *self.next(br, bi);
            *o = [a0, a1, b0, b1];
        }
        self.flush();
    }

    #[inline(always)]
    fn flush(&mut self) {
        self.s = flushed(self.s, self.limit);
    }
}

#[inline(always)]
fn cascade_c32<S: SimdToken>(
    simd: S,
    coefs: &[[f32; 5]],
    hist: &mut [C32],
    phase: usize,
    input: &[C32],
    out: &mut [C32],
) {
    for (j, (c, h)) in coefs.chunks(2).zip(hist.chunks_mut(8)).enumerate() {
        let ph = (phase + 2 * j) % BLOCK;
        let src = (j == 0).then_some(input);
        match c {
            [a, b] => {
                let mut p = PairC32::new(simd, a, b, h);
                run_pair(&mut p, ph, src, out);
                p.store(h);
            }
            [a] => {
                let mut one = OneC32::new(simd, a, h);
                run_one(&mut one, ph, src, out);
                one.store(h);
            }
            _ => {}
        }
    }
}

impl Biquad<C32> for Simd {
    fn biquad<C, H>(
        &self,
        s: &mut BiquadState<C32, C, H>,
        input: &[C32],
        output: &mut [C32],
    ) -> Result<()>
    where
        C: AsRef<[[<C32 as BiquadSample>::Coef; 5]]>,
        H: AsRef<[C32]> + AsMut<[C32]>,
    {
        check_len(input.len(), output.len())?;
        let (coefs, hist, phase) = s.parts_phase_mut();
        run_c32(coefs, hist, phase, input, output);
        s.advance_phase(input.len());
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Q15 and CQ15

/// `1.5 * 2^52`: adding and subtracting it rounds an `f64` of smaller magnitude to the nearest
/// integer, ties to even.
const MAGIC: f64 = 6_755_399_441_055_744.0;
/// `2^-14`: the scale of the coefficients.
const SCALE: f64 = 1.0 / 16_384.0;

/// Whether the level has a vector `floor` of `f64` (SSE4.1, NEON, SIMD128); SSE2 and the
/// portable level round with [`MAGIC`] instead.
#[inline(always)]
fn has_floor<S: SimdToken>(simd: S) -> bool {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        level.as_sse4_2().is_some()
    }
    #[cfg(target_arch = "aarch64")]
    {
        level.as_neon().is_some()
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        level.as_wasm_simd128().is_some()
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let _ = level;
        false
    }
}

/// The rounding constants of [`has_floor`]: the half added before the rounding.
#[inline(always)]
fn half<S: SimdToken>(simd: S) -> f64 {
    if has_floor(simd) { 0.5 } else { 1.0 / 32_768.0 }
}

/// An integer-valued `f64` within the `i16` range as `i16`.
#[inline(always)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the value is an integer in range"
)]
fn to_i16(v: f64) -> i16 {
    v as i16
}

/// The coefficients of a section scaled by 2^-14.
#[inline(always)]
fn scaled(c: &[i16; 5]) -> [f64; 5] {
    c.map(|v| f64::from(v) * SCALE)
}

macro_rules! q15_arith {
    ($name:ident, $v:ident) => {
        /// The arithmetic of the `Q15` sections on one vector type.
        struct $name<S: SimdToken> {
            simd: S,
            half: $v<S>,
            magic: $v<S>,
            hi: $v<S>,
            lo: $v<S>,
        }

        impl<S: SimdToken> $name<S> {
            #[inline(always)]
            fn new(simd: S) -> Self {
                $name {
                    simd,
                    half: $v::splat(simd, half(simd)),
                    magic: $v::splat(simd, MAGIC),
                    hi: $v::splat(simd, 32767.0),
                    lo: $v::splat(simd, -32768.0),
                }
            }

            /// `sat16(round_shift(acc, 14))` of `acc / 2^14`.
            #[inline(always)]
            fn round(&self, v: $v<S>) -> $v<S> {
                let r = if has_floor(self.simd) {
                    (v + self.half).floor()
                } else {
                    ((v + self.half) + self.magic) - self.magic
                };
                r.min(self.hi).max(self.lo)
            }
        }
    };
}

q15_arith!(Arith2, f64x2);
q15_arith!(Arith4, f64x4);

/// The direct form I state of the lanes of one vector type: the scaled coefficients and the
/// last two inputs and outputs.
macro_rules! df1_state {
    ($name:ident, $v:ident, $arith:ident) => {
        struct $name<S: SimdToken> {
            ar: $arith<S>,
            b0: $v<S>,
            b1: $v<S>,
            b2: $v<S>,
            a1: $v<S>,
            a2: $v<S>,
            x1: $v<S>,
            x2: $v<S>,
            y1: $v<S>,
            y2: $v<S>,
        }

        impl<S: SimdToken> $name<S> {
            /// The output for the input `x` (the state is not changed).
            #[inline(always)]
            fn out(&self, x: $v<S>) -> $v<S> {
                let acc = x * self.b0 + self.x1 * self.b1 + self.x2 * self.b2
                    - self.y1 * self.a1
                    - self.y2 * self.a2;
                self.ar.round(acc)
            }

            /// One step: returns the output.
            #[inline(always)]
            fn step(&mut self, x: $v<S>) -> $v<S> {
                let y = self.out(x);
                (self.x2, self.x1, self.y2, self.y1) = (self.x1, x, self.y1, y);
                y
            }

            /// The state in the transposed form `(s1, s2)` that [`step_t`](Self::step_t)
            /// runs: `s1 = b1 x1 + b2 x2 - a1 y1 - a2 y2` and `s2 = b2 x1 - a2 y1`. Every
            /// product and sum is exact in `f64` (see the module description), so both forms
            /// give the same accumulator and the same output.
            #[inline(always)]
            fn transposed(&self) -> ($v<S>, $v<S>) {
                let s1 =
                    self.x1 * self.b1 + self.x2 * self.b2 - self.y1 * self.a1 - self.y2 * self.a2;
                let s2 = self.x1 * self.b2 - self.y1 * self.a2;
                (s1, s2)
            }

            /// One step in the transposed form: two state vectors instead of four, which
            /// leaves registers for the coefficients and the constants.
            #[inline(always)]
            fn step_t(&self, s: &mut ($v<S>, $v<S>), x: $v<S>) -> $v<S> {
                let y = self.ar.round(x * self.b0 + s.0);
                s.0 = (x * self.b1 + s.1) - y * self.a1;
                s.1 = x * self.b2 - y * self.a2;
                y
            }

            /// One step that changes the state of the lanes of `m` only.
            #[inline(always)]
            fn masked(&mut self, x: $v<S>, m: <$v<S> as SimdBase<S>>::Mask) -> $v<S> {
                let y = self.out(x);
                self.x2 = m.select(self.x1, self.x2);
                self.x1 = m.select(x, self.x1);
                self.y2 = m.select(self.y1, self.y2);
                self.y1 = m.select(y, self.y1);
                y
            }
        }
    };
}

df1_state!(Df1x2, f64x2, Arith2);
df1_state!(Df1x4, f64x4, Arith4);

/// The `f64` of the four `i16` values `x` (a widened half of an `i16x8`).
#[inline(always)]
fn to_f64<S: SimdToken>(x: i32x4<S>) -> (f64x2<S>, f64x2<S>) {
    f32x4::float_from(x).widen()
}

/// The eight `i16` of four pairs of integer-valued `f64` within range.
#[inline(always)]
fn to_i16x8<S: SimdToken>(v: [f64x2<S>; 4]) -> i16x8<S> {
    let [a, b, c, d] = v;
    let lo = i32x4::truncate_from(a.narrow(b));
    let hi = i32x4::truncate_from(c.narrow(d));
    lo.saturating_narrow(hi)
}

/// The input and the output vector of one step of a `Q15` pair.
type Io2<S> = (f64x2<S>, f64x2<S>);
/// The input and the output vector of one step of a `CQ15` pair.
type Io4<S> = (f64x4<S>, f64x4<S>);

/// Two `Q15` sections A and B in the lanes 0 and 1 of an `f64x2`.
struct PairQ15<S: SimdToken> {
    simd: S,
    d: Df1x2<S>,
}

impl<S: SimdToken> PairQ15<S> {
    /// `h` holds the eight history entries `[x1, x2, y1, y2]` of A and of B.
    #[inline(always)]
    fn new(simd: S, a: &[i16; 5], b: &[i16; 5], h: &[i16]) -> Self {
        let (ca, cb) = (scaled(a), scaled(b));
        let c = |i: usize| f64x2::simd_from(simd, [coef(&ca, i), coef(&cb, i)]);
        let at = |i: usize| f64::from(h.get(i).copied().unwrap_or(0));
        let st = |i: usize| f64x2::simd_from(simd, [at(i), at(i + 4)]);
        PairQ15 {
            simd,
            d: Df1x2 {
                ar: Arith2::new(simd),
                b0: c(0),
                b1: c(1),
                b2: c(2),
                a1: c(3),
                a2: c(4),
                x1: st(0),
                x2: st(1),
                y1: st(2),
                y2: st(3),
            },
        }
    }

    #[inline(always)]
    fn store(&self, h: &mut [i16]) {
        let d = &self.d;
        for (i, v) in [d.x1, d.x2, d.y1, d.y2].into_iter().enumerate() {
            let [a, b] = *v;
            for (j, w) in [(i, a), (i + 4, b)] {
                if let Some(o) = h.get_mut(j) {
                    *o = to_i16(w);
                }
            }
        }
    }

    /// One step in the transposed form: `x` the input of the first section, `ya` the output of
    /// the first section from the step before (updated); returns the input vector and the
    /// output vector of the step.
    #[inline(always)]
    fn step_t(&self, s: &mut (f64x2<S>, f64x2<S>), ya: &mut f64, x: f64) -> (f64x2<S>, f64x2<S>) {
        let xv = f64x2::simd_from(self.simd, [x, *ya]);
        let y = self.d.step_t(s, xv);
        let [a, _] = *y;
        *ya = a;
        (xv, y)
    }

    /// Two steps on the inputs `p = [x0, x1]`: the two outputs of the second section, and the
    /// input and output vectors of both steps.
    #[inline(always)]
    fn two_t(
        &self,
        s: &mut (f64x2<S>, f64x2<S>),
        ya: &mut f64,
        p: f64x2<S>,
    ) -> (f64x2<S>, [Io2<S>; 2]) {
        let [x0, x1] = *p;
        let a = self.step_t(s, ya, x0);
        let b = self.step_t(s, ya, x1);
        let ([_, ya], [_, yb]) = (*a.1, *b.1);
        (f64x2::simd_from(self.simd, [ya, yb]), [a, b])
    }

    /// Eight steps in the transposed form; returns the input and output vectors of the last
    /// two steps.
    #[inline(always)]
    fn eight(
        &self,
        s: &mut (f64x2<S>, f64x2<S>),
        ya: &mut f64,
        x: &[i16; 8],
        o: &mut [i16; 8],
    ) -> (Io2<S>, Io2<S>) {
        let (lo, hi) = i16x8::simd_from(self.simd, *x).widen();
        let (p0, p1) = to_f64(lo);
        let (p2, p3) = to_f64(hi);
        let (r0, _) = self.two_t(s, ya, p0);
        let (r1, _) = self.two_t(s, ya, p1);
        let (r2, _) = self.two_t(s, ya, p2);
        let (r3, [prev, last]) = self.two_t(s, ya, p3);
        *o = *to_i16x8([r0, r1, r2, r3]);
        (prev, last)
    }

    #[inline(always)]
    fn input(&self, x: f64) -> f64x2<S> {
        let [ya, _] = *self.d.y1;
        f64x2::simd_from(self.simd, [x, ya])
    }

    #[inline(always)]
    fn mask(&self, first: bool) -> mask64x2<S> {
        let idx = f64x2::simd_from(self.simd, [0.0, 1.0]);
        let half = f64x2::splat(self.simd, 0.5);
        if first {
            idx.simd_lt(half)
        } else {
            idx.simd_gt(half)
        }
    }
}

impl<S: SimdToken> Pair for PairQ15<S> {
    type T = i16;

    #[inline(always)]
    fn fill(&mut self, x: i16, _flush: bool) {
        let xv = f64x2::simd_from(self.simd, [f64::from(x), 0.0]);
        let m = self.mask(true);
        self.d.masked(xv, m);
    }

    #[inline(always)]
    fn step(&mut self, x: i16) -> i16 {
        let [_, yb] = *self.d.step(self.input(f64::from(x)));
        to_i16(yb)
    }

    #[inline(always)]
    fn drain(&mut self, _flush: bool) -> i16 {
        let xv = self.input(0.0);
        let m = self.mask(false);
        let [_, yb] = *self.d.masked(xv, m);
        to_i16(yb)
    }

    #[inline(always)]
    fn block(&mut self, x: &[i16; BLOCK], o: &mut [i16; BLOCK]) {
        // The sixteen steps run in the transposed form; the direct form I state is rebuilt
        // from the inputs and outputs of the last two steps. Written out with methods, not
        // closures or loops over arrays: with the level detected at run time a closure is not
        // compiled with the target features of the level, and a loop would carry the last
        // values in registers through every iteration.
        let mut s = self.d.transposed();
        let [mut ya, _] = *self.d.y1;
        let ((x0, x1), (o0, o1)) = (x.split_at(8), o.split_at_mut(8));
        let (Ok(x0), Ok(x1), Ok(o0), Ok(o1)) = (
            <&[i16; 8]>::try_from(x0),
            <&[i16; 8]>::try_from(x1),
            <&mut [i16; 8]>::try_from(o0),
            <&mut [i16; 8]>::try_from(o1),
        ) else {
            return;
        };
        let _ = self.eight(&mut s, &mut ya, x0, o0);
        let ((xv2, y2), (xv1, y1)) = self.eight(&mut s, &mut ya, x1, o1);
        (self.d.x1, self.d.x2, self.d.y1, self.d.y2) = (xv1, xv2, y1, y2);
    }

    #[inline(always)]
    fn flush(&mut self) {}
}

/// One `Q15` section: the scalar's integer code.
struct OneQ15 {
    c: [i64; 5],
    /// `[x1, x2, y1, y2]`.
    h: [i64; 4],
}

impl OneQ15 {
    #[inline(always)]
    fn df1(&mut self, x: i16) -> i16 {
        let [b0, b1, b2, a1, a2] = self.c;
        let [x1, x2, y1, y2] = self.h;
        let x = i64::from(x);
        let acc = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        let y = sat16(round_shift(acc, 14));
        self.h = [x, x1, i64::from(y), y1];
        y
    }
}

impl One for OneQ15 {
    type T = i16;

    #[inline(always)]
    fn step(&mut self, x: i16) -> i16 {
        self.df1(x)
    }

    #[inline(always)]
    fn block(&mut self, x: &[i16; BLOCK], o: &mut [i16; BLOCK]) {
        for (o, x) in o.iter_mut().zip(x) {
            *o = self.df1(*x);
        }
    }

    #[inline(always)]
    fn flush(&mut self) {}
}

/// The state of a `Q15` section as `i64`.
#[inline(always)]
fn load_q15(h: &[i16]) -> [i64; 4] {
    let at = |i: usize| i64::from(h.get(i).copied().unwrap_or(0));
    [at(0), at(1), at(2), at(3)]
}

#[inline(always)]
#[allow(clippy::cast_possible_truncation, reason = "the values are within i16")]
fn store_q15(state: &[i64; 4], h: &mut [i16]) {
    for (d, v) in h.iter_mut().zip(state) {
        *d = *v as i16;
    }
}

#[inline(always)]
fn cascade_q15<S: SimdToken>(
    simd: S,
    coefs: &[[i16; 5]],
    hist: &mut [i16],
    input: &[i16],
    out: &mut [i16],
) {
    #[cfg(target_arch = "x86_64")]
    {
        // The 128-bit lanes at every level; the saturation differs with and without AVX.
        let level = simd.level();
        if let Some(t) = level.as_sse4_2() {
            return if level.as_avx2().is_some() {
                int::cascade_q15::<core::arch::x86_64::__m128i>(t, coefs, hist, input, out);
            } else {
                int::cascade_q15::<int::x86::Sse>(t, coefs, hist, input, out);
            };
        }
        // Plain SSE2 (O9): the lanes of `pmaddwd` (`int::x86::Sse2Q`).
        if let Some(t) = crate::level::sse2_only(level) {
            return int::cascade_q15::<int::x86::Sse2Q>(t, coefs, hist, input, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        return int::cascade_q15::<core::arch::aarch64::int32x2_t>(t, coefs, hist, input, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = simd.level().as_wasm_simd128() {
        return int::cascade_q15::<int::wasm::Q>(t, coefs, hist, input, out);
    }
    for (j, (c, h)) in coefs.chunks(2).zip(hist.chunks_mut(8)).enumerate() {
        let src = (j == 0).then_some(input);
        match c {
            [a, b] => {
                let mut p = PairQ15::new(simd, a, b, h);
                run_pair(&mut p, 0, src, out);
                p.store(h);
            }
            [a] => {
                let mut one = OneQ15 {
                    c: a.map(i64::from),
                    h: load_q15(h),
                };
                run_one(&mut one, 0, src, out);
                store_q15(&one.h, h);
            }
            _ => {}
        }
    }
}

impl BiquadReal<Q15> for Simd {
    fn biquad_real<C, H>(
        &self,
        s: &mut BiquadRealState<Q15, C, H>,
        input: &[Q15],
        output: &mut [Q15],
    ) -> Result<()>
    where
        C: AsRef<[[<Q15 as BiquadSample>::Coef; 5]]>,
        H: AsRef<[Q15]> + AsMut<[Q15]>,
    {
        check_len(input.len(), output.len())?;
        let (coefs, hist) = s.parts_mut();
        let hist: &mut [i16] = bytemuck::cast_slice_mut(hist);
        let x: &[i16] = bytemuck::cast_slice(input);
        let y: &mut [i16] = bytemuck::cast_slice_mut(output);
        run_q15(coefs, hist, x, y);
        Ok(())
    }
}

/// Two `CQ15` sections A and B: `[re A, im A, re B, im B]` in an `f64x4`.
struct PairCq15<S: SimdToken> {
    simd: S,
    d: Df1x4<S>,
}

impl<S: SimdToken> PairCq15<S> {
    /// `h` holds the sixteen history values `[x1, x2, y1, y2]` (`[re, im]` each) of A and B.
    #[inline(always)]
    fn new(simd: S, a: &[i16; 5], b: &[i16; 5], h: &[[i16; 2]]) -> Self {
        let (ca, cb) = (scaled(a), scaled(b));
        let c = |i: usize| {
            let (u, v) = (coef(&ca, i), coef(&cb, i));
            f64x4::simd_from(simd, [u, u, v, v])
        };
        let at = |i: usize| h.get(i).copied().unwrap_or_default().map(f64::from);
        let st = |i: usize| {
            let ([ra, ia], [rb, ib]) = (at(i), at(i + 4));
            f64x4::simd_from(simd, [ra, ia, rb, ib])
        };
        PairCq15 {
            simd,
            d: Df1x4 {
                ar: Arith4::new(simd),
                b0: c(0),
                b1: c(1),
                b2: c(2),
                a1: c(3),
                a2: c(4),
                x1: st(0),
                x2: st(1),
                y1: st(2),
                y2: st(3),
            },
        }
    }

    #[inline(always)]
    fn store(&self, h: &mut [[i16; 2]]) {
        let d = &self.d;
        for (i, v) in [d.x1, d.x2, d.y1, d.y2].into_iter().enumerate() {
            let [ra, ia, rb, ib] = *v;
            for (j, re, im) in [(i, ra, ia), (i + 4, rb, ib)] {
                if let Some(o) = h.get_mut(j) {
                    *o = [to_i16(re), to_i16(im)];
                }
            }
        }
    }

    /// One step in the transposed form: `p = [re, im]` the input of the first section, `ya`
    /// the output of the first section from the step before (updated); returns the input and
    /// the output vector of the step.
    #[inline(always)]
    fn step_t(
        &self,
        s: &mut (f64x4<S>, f64x4<S>),
        ya: &mut f64x2<S>,
        p: f64x2<S>,
    ) -> (f64x4<S>, f64x4<S>) {
        let xv = p.combine(*ya);
        let y = self.d.step_t(s, xv);
        *ya = y.split().0;
        (xv, y)
    }

    /// Four steps (eight `i16`) in the transposed form; returns the input and output vectors
    /// of the last two steps.
    #[inline(always)]
    fn four(
        &self,
        s: &mut (f64x4<S>, f64x4<S>),
        ya: &mut f64x2<S>,
        x: &[i16; 8],
        o: &mut [i16; 8],
    ) -> (Io4<S>, Io4<S>) {
        let (lo, hi) = i16x8::simd_from(self.simd, *x).widen();
        let (p0, p1) = to_f64(lo);
        let (p2, p3) = to_f64(hi);
        let a = self.step_t(s, ya, p0);
        let b = self.step_t(s, ya, p1);
        let c = self.step_t(s, ya, p2);
        let d = self.step_t(s, ya, p3);
        *o = *to_i16x8([a.1.split().1, b.1.split().1, c.1.split().1, d.1.split().1]);
        (c, d)
    }

    /// The input vector: `x` for A, the last output of A for B.
    #[inline(always)]
    fn input(&self, x: f64x2<S>) -> f64x4<S> {
        let (ya, _) = self.d.y1.split();
        x.combine(ya)
    }

    #[inline(always)]
    fn mask(&self, first: bool) -> mask64x4<S> {
        let idx = f64x4::simd_from(self.simd, [0.0, 0.0, 1.0, 1.0]);
        let half = f64x4::splat(self.simd, 0.5);
        if first {
            idx.simd_lt(half)
        } else {
            idx.simd_gt(half)
        }
    }

    #[inline(always)]
    fn pair(&self, x: [i16; 2]) -> f64x2<S> {
        f64x2::simd_from(self.simd, x.map(f64::from))
    }
}

impl<S: SimdToken> Pair for PairCq15<S> {
    type T = [i16; 2];

    #[inline(always)]
    fn fill(&mut self, x: [i16; 2], _flush: bool) {
        let xv = self.pair(x).combine(f64x2::splat(self.simd, 0.0));
        let m = self.mask(true);
        self.d.masked(xv, m);
    }

    #[inline(always)]
    fn step(&mut self, x: [i16; 2]) -> [i16; 2] {
        let y = self.d.step(self.input(self.pair(x)));
        let [_, _, re, im] = *y;
        [to_i16(re), to_i16(im)]
    }

    #[inline(always)]
    fn drain(&mut self, _flush: bool) -> [i16; 2] {
        let xv = self.input(f64x2::splat(self.simd, 0.0));
        let m = self.mask(false);
        let y = self.d.masked(xv, m);
        let [_, _, re, im] = *y;
        [to_i16(re), to_i16(im)]
    }

    #[inline(always)]
    fn block(&mut self, x: &[[i16; 2]; BLOCK], o: &mut [[i16; 2]; BLOCK]) {
        // As for `PairQ15`: the transposed form, written out in four steps of four samples.
        let x: &[i16; 2 * BLOCK] = bytemuck::cast_ref(x);
        let o: &mut [i16; 2 * BLOCK] = bytemuck::cast_mut(o);
        let (xs, _) = x.as_chunks::<8>();
        let (os, _) = o.as_chunks_mut::<8>();
        let ([x0, x1, x2, x3], [o0, o1, o2, o3]) = (xs, os) else {
            return;
        };
        let mut s = self.d.transposed();
        let mut ya = self.d.y1.split().0;
        let _ = self.four(&mut s, &mut ya, x0, o0);
        let _ = self.four(&mut s, &mut ya, x1, o1);
        let _ = self.four(&mut s, &mut ya, x2, o2);
        let ((xv2, y2), (xv1, y1)) = self.four(&mut s, &mut ya, x3, o3);
        (self.d.x1, self.d.x2, self.d.y1, self.d.y2) = (xv1, xv2, y1, y2);
    }

    #[inline(always)]
    fn flush(&mut self) {}
}

/// One `CQ15` section on `[re, im]` in an `f64x2`.
struct OneCq15<S: SimdToken> {
    simd: S,
    d: Df1x2<S>,
}

impl<S: SimdToken> OneCq15<S> {
    #[inline(always)]
    fn new(simd: S, c: &[i16; 5], h: &[[i16; 2]]) -> Self {
        let c = scaled(c);
        let at =
            |i: usize| f64x2::simd_from(simd, h.get(i).copied().unwrap_or_default().map(f64::from));
        OneCq15 {
            simd,
            d: Df1x2 {
                ar: Arith2::new(simd),
                b0: f64x2::splat(simd, c[0]),
                b1: f64x2::splat(simd, c[1]),
                b2: f64x2::splat(simd, c[2]),
                a1: f64x2::splat(simd, c[3]),
                a2: f64x2::splat(simd, c[4]),
                x1: at(0),
                x2: at(1),
                y1: at(2),
                y2: at(3),
            },
        }
    }

    #[inline(always)]
    fn store(&self, h: &mut [[i16; 2]]) {
        let d = &self.d;
        for (o, v) in h.iter_mut().zip([d.x1, d.x2, d.y1, d.y2]) {
            *o = (*v).map(to_i16);
        }
    }
}

impl<S: SimdToken> One for OneCq15<S> {
    type T = [i16; 2];

    #[inline(always)]
    fn step(&mut self, x: [i16; 2]) -> [i16; 2] {
        (*self.d.step(f64x2::simd_from(self.simd, x.map(f64::from)))).map(to_i16)
    }

    #[inline(always)]
    fn block(&mut self, x: &[[i16; 2]; BLOCK], o: &mut [[i16; 2]; BLOCK]) {
        let x: &[i16; 2 * BLOCK] = bytemuck::cast_ref(x);
        let o: &mut [i16; 2 * BLOCK] = bytemuck::cast_mut(o);
        let (xs, _) = x.as_chunks::<8>();
        let (os, _) = o.as_chunks_mut::<8>();
        for (x, o) in xs.iter().zip(os) {
            let (lo, hi) = i16x8::simd_from(self.simd, *x).widen();
            let (p0, p1) = to_f64(lo);
            let (p2, p3) = to_f64(hi);
            // Written out, as for `PairQ15`.
            let out = [
                self.d.step(p0),
                self.d.step(p1),
                self.d.step(p2),
                self.d.step(p3),
            ];
            *o = *to_i16x8(out);
        }
    }

    #[inline(always)]
    fn flush(&mut self) {}
}

#[inline(always)]
fn cascade_cq15<S: SimdToken>(
    simd: S,
    coefs: &[[i16; 5]],
    hist: &mut [[i16; 2]],
    input: &[[i16; 2]],
    out: &mut [[i16; 2]],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let level = simd.level();
        if let Some(t) = level.as_avx2() {
            return int::cascade_cq15::<core::arch::x86_64::__m256i>(t, coefs, hist, input, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return int::cascade_cq15::<int::x86::Two>(t, coefs, hist, input, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        return int::cascade_cq15::<int::neon::Two>(t, coefs, hist, input, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = simd.level().as_wasm_simd128() {
        return int::cascade_cq15::<int::wasm::C>(t, coefs, hist, input, out);
    }
    for (j, (c, h)) in coefs.chunks(2).zip(hist.chunks_mut(8)).enumerate() {
        let src = (j == 0).then_some(input);
        match c {
            [a, b] => {
                let mut p = PairCq15::new(simd, a, b, h);
                run_pair(&mut p, 0, src, out);
                p.store(h);
            }
            [a] => {
                let mut one = OneCq15::new(simd, a, h);
                run_one(&mut one, 0, src, out);
                one.store(h);
            }
            _ => {}
        }
    }
}

impl Biquad<CQ15> for Simd {
    fn biquad<C, H>(
        &self,
        s: &mut BiquadState<CQ15, C, H>,
        input: &[CQ15],
        output: &mut [CQ15],
    ) -> Result<()>
    where
        C: AsRef<[[<CQ15 as BiquadSample>::Coef; 5]]>,
        H: AsRef<[CQ15]> + AsMut<[CQ15]>,
    {
        // Plain SSE2: the integer code of its own (D3015, the module `sse2_int`).
        #[cfg(target_arch = "x86_64")]
        if crate::level::sse2_only(crate::level::current()).is_some() {
            let (coefs, hist) = s.parts_mut();
            return sse2_int::cascade_q15(coefs, hist, input, output);
        }
        check_len(input.len(), output.len())?;
        let (coefs, hist) = s.parts_mut();
        let hist: &mut [[i16; 2]] = bytemuck::cast_slice_mut(hist);
        let x: &[[i16; 2]] = bytemuck::cast_slice(input);
        let y: &mut [[i16; 2]] = bytemuck::cast_slice_mut(output);
        run_cq15(coefs, hist, x, y);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Q15 and CQ15 at plain SSE2

/// `biquad_real` `Q15` and `biquad` `CQ15` at plain SSE2 (the maintainer's decision D3015 on
/// IO2-21; it replaces the switch of D341 to the scalar): the code that LLVM generates for
/// the scalar at this level, written out. That code is not vectorized: LLVM keeps the
/// recursion of the scalar (`q15_wide` in `sdrk-core`) in general-purpose registers, five
/// `imul r64` per section and component and step (no `xmm` instruction in the hot loop), so
/// this module is the same integer arithmetic: direct form I with the carried partial sums
/// `s = b1 x1 + b2 x2 - a1 y1 - a2 y2 + 2^13` and `q = b2 x1 - a2 y1 + 2^13`, the step
/// `y = sat16((b0 x + s) >> 14)`, `s' = (b1 x + q) - a1 y`, `q' = b2 x - a2 y + 2^13` in `i64`
/// (every sum exact, so the bits of the specification), `Q15` sections in pairs (each sample
/// through both, two chains in flight), `CQ15` one section per pass with both components; the
/// history is moved only by the last two samples of a buffer. An SSE2 vector form has no
/// signed 32 x 32 -> 64-bit product (`pmuldq` is SSE4.1) and no 16-bit form of `-a1 = 32768`
/// for `pmaddwd`, and its product with the output lies on the recursion chain (IO2-21), so
/// there are no lane shuffles to save: the gain of this path is that it is compiled here, as the
/// explicit form of the level (D3019), not that it is faster.
#[cfg(target_arch = "x86_64")]
mod sse2_int {
    use sdrk_core::kernels::biquad::BiquadSample;
    use sdrk_core::{CQ15, Error, Q15, Result, Sample};

    /// The lengths of `input` and `output` must be equal.
    #[inline(always)]
    fn check_len(a: usize, b: usize) -> Result<()> {
        crate::util::check_len(a, b)
    }

    /// `f(x)` of every sample: from `input` to `output`, or in place if `input` is `None`.
    #[inline(always)]
    fn apply<T: Copy>(input: Option<&[T]>, output: &mut [T], mut f: impl FnMut(T) -> T) {
        match input {
            Some(input) => {
                for (o, x) in output.iter_mut().zip(input) {
                    *o = f(*x);
                }
            }
            None => {
                for o in output.iter_mut() {
                    *o = f(*o);
                }
            }
        }
    }

    /// `input` split at `n` (an empty tail if it is shorter).
    #[inline(always)]
    fn split<T>(input: Option<&[T]>, n: usize) -> (Option<&[T]>, Option<&[T]>) {
        match input {
            Some(x) => {
                let (a, b) = x.split_at(n.min(x.len()));
                (Some(a), Some(b))
            }
            None => (None, None),
        }
    }

    /// The rounding constant of `round_shift(acc, 14)`.
    const ROUND: i64 = 1 << 13;

    /// One Q15 component of one section: direct form I with the history `x1, x2, y1, y2` and two
    /// carried partial sums, `s = b1 x1 + b2 x2 - a1 y1 - a2 y2 + 2^13` (the part of the next
    /// accumulator that is known before the next input) and `q = b2 x1 - a2 y1 + 2^13` (the part
    /// of the `s` after it that is known before the next output).
    ///
    /// `y = sat16((b0 x + s) >> 14)` is `sat16(round_shift(b0 x + b1 x1 + b2 x2 - a1 y1 - a2 y2,
    /// 14))` of the specification: the five products of 16-bit values sum to less than 2^33 in
    /// magnitude, every sum is exact in `i64`, so the grouping does not change the value. It
    /// changes the dependency chain from one output to the next to one product, a subtraction,
    /// the addition of `b0 x` and the shift: the next `s` is `(b1 x + q) - a1 y`, with `y` in a
    /// single term. The compiler regroups the terms of one expression (written as one sum, it
    /// adds `a1 y1 + a2 y2` first and the rounding constant after the subtraction, three more
    /// steps in the chain), but not across the iterations of the loop, so the carried sums keep
    /// their grouping.
    ///
    /// The step needs only `s` and `q`. The history `x1, x2, y1, y2` is the caller's state; it
    /// is kept up to date only by the steps of the last two samples of a buffer
    /// ([`Df1::step_tracked`]), so that the loop does not move it every sample (on wasm32 every
    /// move is an instruction).
    #[derive(Clone, Copy)]
    pub(super) struct Df1 {
        x1: i64,
        x2: i64,
        y1: i64,
        y2: i64,
        s: i64,
        q: i64,
    }

    impl Df1 {
        #[inline(always)]
        fn new(c: &[i64; 5], [x1, x2, y1, y2]: [i64; 4]) -> Df1 {
            let [_, b1, b2, a1, a2] = *c;
            Df1 {
                x1,
                x2,
                y1,
                y2,
                s: b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2 + ROUND,
                q: b2 * x1 - a2 * y1 + ROUND,
            }
        }

        #[inline(always)]
        fn history(&self) -> [i64; 4] {
            [self.x1, self.x2, self.y1, self.y2]
        }

        /// One sample; the history is left behind (see [`Df1::step_tracked`]).
        #[inline(always)]
        fn step(&mut self, c: &[i64; 5], x: i64) -> i64 {
            let [b0, b1, b2, a1, a2] = *c;
            let y = ((b0 * x + self.s) >> 14).clamp(-32768, 32767);
            self.s = (b1 * x + self.q) - a1 * y;
            self.q = b2 * x - a2 * y + ROUND;
            y
        }

        /// [`Df1::step`] that also moves the history; the last two samples of a buffer take it,
        /// so that the history is that of the last two samples afterwards (or, after a shorter
        /// buffer, moved on by its samples).
        #[inline(always)]
        fn step_tracked(&mut self, c: &[i64; 5], x: i64) -> i64 {
            let y = self.step(c, x);
            self.x2 = self.x1;
            self.y2 = self.y1;
            self.x1 = x;
            self.y1 = y;
            y
        }
    }

    /// One section of a Q15 sample type (`Q15`, `CQ15`): direct form I, the state as `i64`.
    pub(super) trait Q15Section: Sample + BiquadSample<Coef = i16> {
        /// Whether the cascade runs two sections per pass: `Q15` has one dependency chain per
        /// section, so a pair keeps two in flight; `CQ15` already has two (its components).
        const PAIRED: bool;
        type State: Copy;

        fn load(c: &[i64; 5], hist: &[Self]) -> Option<Self::State>;
        fn store(state: &Self::State, hist: &mut [Self]);
        /// One sample; the history is complete only after [`Q15Section::step_tracked`] of the
        /// last two samples.
        fn step(c: &[i64; 5], state: &mut Self::State, x: Self) -> Self;
        /// One sample that moves the history (the last two samples of a buffer).
        fn step_tracked(c: &[i64; 5], state: &mut Self::State, x: Self) -> Self;
    }

    /// An `i64` that holds an `i16` (the output of `sat16`).
    #[inline(always)]
    #[allow(clippy::cast_possible_truncation, reason = "the value is within i16")]
    fn to_i16(v: i64) -> i16 {
        v as i16
    }

    impl Q15Section for Q15 {
        const PAIRED: bool = true;
        type State = Df1;

        #[inline]
        fn load(c: &[i64; 5], hist: &[Q15]) -> Option<Df1> {
            let [x1, x2, y1, y2] = *hist else { return None };
            Some(Df1::new(c, [x1, x2, y1, y2].map(|v| i64::from(v.0))))
        }

        #[inline]
        fn store(state: &Df1, hist: &mut [Q15]) {
            for (h, v) in hist.iter_mut().zip(state.history()) {
                *h = Q15(to_i16(v));
            }
        }

        #[inline(always)]
        fn step(c: &[i64; 5], state: &mut Df1, x: Q15) -> Q15 {
            Q15(to_i16(state.step(c, i64::from(x.0))))
        }

        #[inline(always)]
        fn step_tracked(c: &[i64; 5], state: &mut Df1, x: Q15) -> Q15 {
            Q15(to_i16(state.step_tracked(c, i64::from(x.0))))
        }
    }

    impl Q15Section for CQ15 {
        const PAIRED: bool = false;
        type State = [Df1; 2];

        #[inline]
        fn load(c: &[i64; 5], hist: &[CQ15]) -> Option<[Df1; 2]> {
            let [x1, x2, y1, y2] = *hist else { return None };
            let h = [x1, x2, y1, y2];
            Some([
                Df1::new(c, h.map(|v| i64::from(v.re.0))),
                Df1::new(c, h.map(|v| i64::from(v.im.0))),
            ])
        }

        #[inline]
        fn store(state: &[Df1; 2], hist: &mut [CQ15]) {
            let [re, im] = state;
            for ((h, r), i) in hist.iter_mut().zip(re.history()).zip(im.history()) {
                *h = CQ15 {
                    re: Q15(to_i16(r)),
                    im: Q15(to_i16(i)),
                };
            }
        }

        #[inline(always)]
        fn step(c: &[i64; 5], state: &mut [Df1; 2], x: CQ15) -> CQ15 {
            let [re, im] = state;
            CQ15 {
                re: Q15(to_i16(re.step(c, i64::from(x.re.0)))),
                im: Q15(to_i16(im.step(c, i64::from(x.im.0)))),
            }
        }

        #[inline(always)]
        fn step_tracked(c: &[i64; 5], state: &mut [Df1; 2], x: CQ15) -> CQ15 {
            let [re, im] = state;
            CQ15 {
                re: Q15(to_i16(re.step_tracked(c, i64::from(x.re.0)))),
                im: Q15(to_i16(im.step_tracked(c, i64::from(x.im.0)))),
            }
        }
    }

    /// `f(x, tracked)` of every sample, `tracked` being `true` for the last two only: from
    /// `input` to `output`, or in place in `output` if `input` is `None`.
    #[inline(always)]
    fn apply_tracked<T: Copy>(
        input: Option<&[T]>,
        output: &mut [T],
        mut f: impl FnMut(T, bool) -> T,
    ) {
        let (head, tail) = output.split_at_mut(output.len().saturating_sub(2));
        let (xh, xt) = split(input, head.len());
        apply(xh, head, |x| f(x, false));
        apply(xt, tail, |x| f(x, true));
    }

    pub(super) fn cascade_q15<T: Q15Section>(
        coefs: &[[i16; 5]],
        hist: &mut [T],
        input: &[T],
        output: &mut [T],
    ) -> Result<()> {
        check_len(input.len(), output.len())?;
        let internal = || Error::Internal("biquad history");
        let per = if T::PAIRED { 2 } else { 1 };
        for (j, (c, h)) in coefs.chunks(per).zip(hist.chunks_mut(4 * per)).enumerate() {
            let src = (j == 0).then_some(input);
            match c {
                [a, b] => {
                    let (ca, cb) = (a.map(i64::from), b.map(i64::from));
                    let (ha, hb) = h.split_at_mut(4.min(h.len()));
                    let mut sa = T::load(&ca, ha).ok_or_else(internal)?;
                    let mut sb = T::load(&cb, hb).ok_or_else(internal)?;
                    apply_tracked(src, output, |x, tracked| {
                        if tracked {
                            let y = T::step_tracked(&ca, &mut sa, x);
                            T::step_tracked(&cb, &mut sb, y)
                        } else {
                            let y = T::step(&ca, &mut sa, x);
                            T::step(&cb, &mut sb, y)
                        }
                    });
                    T::store(&sa, ha);
                    T::store(&sb, hb);
                }
                [a] => {
                    let ca = a.map(i64::from);
                    let mut sa = T::load(&ca, h).ok_or_else(internal)?;
                    apply_tracked(src, output, |x, tracked| {
                        if tracked {
                            T::step_tracked(&ca, &mut sa, x)
                        } else {
                            T::step(&ca, &mut sa, x)
                        }
                    });
                    T::store(&sa, h);
                }
                _ => return Err(internal()),
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Q15 and CQ15 in integer lanes (x86 from SSE4.1 on, NEON)

/// The `Q15` and `CQ15` pairs in 64-bit integer lanes, on x86 from SSE4.1 on and on NEON: the
/// arithmetic of the scalar (`q15_wide`) itself instead of its image in `f64`.
///
/// Every value that enters a product is an `i16` (an input, an output, a coefficient) or a
/// negated feedback coefficient (at most 2^15), held in 32 bits; the product of two of them is
/// formed in 64 bits (`pmuldq` on x86, `smlal` on NEON), exactly, and the sums of five products
/// stay below 2^34 in magnitude. The transposed form of the scalar,
/// `y = sat16((b0 x + s) >> 14)`, `s = (b1 x + q) - a1 y`, `q = b2 x - a2 y + 2^13`, is therefore
/// exact here as there, and so is the output, bit for bit. Only the shift and the saturation
/// differ by level:
///
/// - **x86:** the shift is the logical one (`psrlq`, SSE and AVX2 have no arithmetic shift of
///   64-bit lanes); its low 32 bits are those of the arithmetic shift, because `acc >> 14` fits
///   in 21 bits, and the saturation (`pminsd`, `pmaxsd`; for `Q15` at SSE4.2 `packssdw` and
///   `pmovsxwd`, see `x86::Sse`) works on the 32-bit elements. The high half of a lane is left
///   with garbage that no product reads (`pmuldq` reads the low half).
/// - **NEON:** the coefficients and the rounding constant are scaled by 4 (exact, at most 2^17),
///   so the accumulator is `4 acc`; its saturating narrowing to 32 bits (`sqxtn`) and the
///   arithmetic shift by 16 give `sat16(acc >> 14)`: in range `floor(4 acc / 2^16)`, else the
///   bound (`(2^31 - 1) >> 16 = 32767`, `-2^31 >> 16 = -32768`).
///
/// A 128-bit block (two 32-bit halves on NEON) holds `[A, B]`, one value of each section: `Q15`
/// one block, `CQ15` one for `re` and one for `im`. The step is five products, the shift and
/// saturation and one shuffle that brings the last output of the first section into the input
/// of the second (`punpcklqdq`, `zip1`): the chain from one output to the next is a product, a
/// sum, the shift and the saturation, instead of the `f64` sums, `vroundpd` and the bounds.
/// Simulated cycles per sample (`llvm-mca`, two sections, against the scalar): `Q15` 8.2 /
/// 10.2 at AVX2 (Zen 3 / Alder Lake; scalar 11.1 / 12.1), `CQ15` 9.2 / 10.6 (21.2 / 21.3).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod int {
    use fearless_simd::Simd as SimdToken;

    use super::{BLOCK, OneCq15, OneQ15, Pair, coef, load_q15, run_one, run_pair, store_q15};

    /// Functions of a level's token around intrinsics (see `fearless_simd::kernel!`).
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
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

    /// Integer lanes, `[A, B]` (one value of each section of a pair) in every block: `Self`
    /// holds the inputs, outputs and coefficients (32 significant bits), `Acc` the sums (64).
    pub(super) trait Lanes: Copy {
        type Tok: SimdToken;
        type Acc: Copy;
        /// The scale of the coefficients and of the rounding constant, as a shift.
        const SHIFT: u32;
        /// `[a, b]` in every block.
        fn ab(t: Self::Tok, a: i32, b: i32) -> Self;
        /// The values `[a, b]` in every block (a history entry; [`Lanes::ab`] by default,
        /// which builds the coefficients).
        fn val(t: Self::Tok, a: i32, b: i32) -> Self {
            Self::ab(t, a, b)
        }
        /// `a` in every lane.
        fn acc(t: Self::Tok, a: i64) -> Self::Acc;
        /// `acc + x c`, the product exact in 64 bits.
        fn mla(t: Self::Tok, acc: Self::Acc, x: Self, c: Self) -> Self::Acc;
        /// `sat16(acc >> (14 + SHIFT))`; `lo` and `hi` hold the bounds where the level needs
        /// them.
        fn round(t: Self::Tok, acc: Self::Acc, lo: Self, hi: Self) -> Self;
        /// `[x A, y A]` in every block: the input of a step, `x` for the first section and the
        /// output of the first section from the step before for the second.
        fn feed(t: Self::Tok, x: Self, y: Self) -> Self;
        /// The lanes A of `a` and B of `b`.
        fn first(t: Self::Tok, a: Self, b: Self) -> Self;
        /// [`first`](Lanes::first) of the sums.
        fn first_acc(t: Self::Tok, a: Self::Acc, b: Self::Acc) -> Self::Acc;
        /// `v`, unchanged, as a value the compiler cannot look into (an empty `asm!` block at
        /// `sse4.2`, `avx2` and `neon`): it keeps a partial sum from being regrouped with the
        /// terms of the chain. The block stays (open item IDOC-1, D3647): every normal form
        /// measured in its place cost more than 1 % on a model. Without a fence (the value
        /// itself) LLVM regroups the sum, CI run 49164156615: `biquad_cq15` 18.64 / 16.76
        /// against 16.38 / 15.44 cycles per sample at `neon`, 9.74 / 11.63 against 9.12 / 10.82
        /// at `avx512`, `biquad_real_q15` 9.00 / 11.08 against 8.18 / 10.21 at `avx2`; an `or`
        /// with an opaque zero (CI run 49162019807) spilled at `avx2` (`biquad_cq15` 14.65 /
        /// 17.68, `biquad_real_q15` 20.26 / 23.27) and cost `neon` 18.41 / 18.02; `black_box`
        /// per step puts a store and a load on the chain.
        fn keep(t: Self::Tok, v: Self::Acc) -> Self::Acc;
        /// A zero sum that the compiler cannot see as zero (made once per call), for
        /// [`Lanes::fence`].
        fn opaque_zero(t: Self::Tok) -> Self::Acc {
            Self::acc(t, 0)
        }
        /// `v` as a value that the compiler does not regroup with the terms of the chain:
        /// [`Lanes::keep`] by default; `v | z` with the zero `z` of [`Lanes::opaque_zero`] where
        /// a level overrides it (one logical operation off the chain, normal code).
        fn fence(t: Self::Tok, v: Self::Acc, z: Self::Acc) -> Self::Acc {
            let _ = z;
            Self::keep(t, v)
        }
        /// Whether the blocks of [`run_pair_lag2`] take the products of the first coefficient
        /// by element ([`Core::step_lag2_lane`], `Q15` at NEON) instead of with the input
        /// vector of the next step ([`Core::step_lag2`]).
        const LAG2_LANE: bool = false;
        /// Whether the feedback coefficients are kept as `a1` and `a2` and their products
        /// subtracted ([`Lanes::mls`]) instead of `-a1` and `-a2` added: every coefficient is
        /// then an `i16` (`-a` of `a = -2.0` is 32768). The same integers, so the same sums.
        const SUB_A: bool = false;
        /// `acc - x c`, the product exact in 64 bits. Only called where [`Lanes::SUB_A`]
        /// holds, and every type that sets it implements it.
        fn mls(t: Self::Tok, acc: Self::Acc, x: Self, c: Self) -> Self::Acc {
            Self::mla(t, acc, x, c)
        }
        /// Whether the blocks take the product of the first coefficient by element
        /// ([`Lanes::mla_a`]: `Q15` at NEON, `Q15` and `CQ15` at SIMD128; O7, D3533, D3534).
        const BY_LANE: bool = false;
        /// `acc + c y_A` in every lane (`y_A` the lane A of `y`, the product by element). Only
        /// called where [`Lanes::BY_LANE`] holds.
        fn mla_a(t: Self::Tok, acc: Self::Acc, c: Self, y: Self) -> Self::Acc {
            Self::mla(t, acc, Self::feed(t, y, y), c)
        }
    }

    /// The `Q15` lanes: one block.
    pub(super) trait Real: Lanes {
        /// `x` in the lane A.
        fn one(t: Self::Tok, x: i16) -> Self;
        /// The lanes A and B as `i16` (values within range).
        fn get(t: Self::Tok, v: Self) -> [i16; 2];
        /// Four of the eight inputs (the last four if `high`), each in the lane A of a vector.
        /// Half a block at a time: the inputs of the second half are not live (in registers)
        /// during the first.
        fn load(t: Self::Tok, x: &[i16; 8], high: bool) -> [Self; 4];
        /// The lanes B of eight outputs.
        fn store(t: Self::Tok, y: [Self; 8]) -> [i16; 8];
    }

    /// The `CQ15` lanes: a block of `re` and one of `im`.
    pub(super) trait Complex: Lanes {
        /// `[re, im]` in the lanes A.
        fn one(t: Self::Tok, x: [i16; 2]) -> Self;
        /// `[re, im]` of the lanes A and of the lanes B (values within range).
        fn get(t: Self::Tok, v: Self) -> [[i16; 2]; 2];
        /// `[re, im]` of A and of B in the lanes.
        fn set(t: Self::Tok, a: [i16; 2], b: [i16; 2]) -> Self;
        /// Four samples (eight `i16`), each in the lanes A of a vector.
        fn load(t: Self::Tok, x: &[i16; 8]) -> [Self; 4];
        /// The lanes B of four outputs.
        fn store(t: Self::Tok, y: [Self; 4]) -> [i16; 8];
    }

    /// An `i32` that holds an `i16` (an input, an output or a state value).
    #[inline(always)]
    #[allow(clippy::cast_possible_truncation, reason = "the values are within i16")]
    fn narrow<const N: usize>(v: [i32; N]) -> [i16; N] {
        v.map(|v| v as i16)
    }

    /// The coefficients of a pair (`a1` and `a2` negated, which is exact in 32 bits also for
    /// `a = -2.0`, raw -32768) and the arithmetic of one step.
    struct Core<L: Lanes> {
        t: L::Tok,
        b0: L,
        /// `[b0 A, 0]` and `[0, b0 B]`: the first coefficient split by section, for
        /// [`Lanes::BY_LANE`].
        b0a: L,
        b0b: L,
        b1: L,
        b2: L,
        na1: L,
        na2: L,
        lo: L,
        hi: L,
        /// The rounding constant `2^13`.
        r: L::Acc,
        /// The zero of [`Lanes::fence`].
        z: L::Acc,
    }

    impl<L: Lanes> Core<L> {
        #[inline(always)]
        fn new(t: L::Tok, a: &[i16; 5], b: &[i16; 5]) -> Self {
            let c = |i: usize, sign: i32| {
                let v = |c: &[i16; 5]| (sign * i32::from(coef(c, i))) << L::SHIFT;
                L::ab(t, v(a), v(b))
            };
            let b0 = |c: &[i16; 5]| i32::from(coef(c, 0)) << L::SHIFT;
            Core {
                t,
                b0a: L::ab(t, b0(a), 0),
                b0b: L::ab(t, 0, b0(b)),
                b0: c(0, 1),
                b1: c(1, 1),
                b2: c(2, 1),
                na1: c(3, if L::SUB_A { 1 } else { -1 }),
                na2: c(4, if L::SUB_A { 1 } else { -1 }),
                lo: L::ab(t, -32768, -32768),
                hi: L::ab(t, 32767, 32767),
                r: L::acc(t, 1 << (13 + L::SHIFT)),
                z: L::opaque_zero(t),
            }
        }

        /// `acc - a y` for the feedback coefficient `na` (`-a`, or `a` where [`Lanes::SUB_A`]).
        #[inline(always)]
        fn fb(&self, acc: L::Acc, y: L, na: L) -> L::Acc {
            if L::SUB_A {
                L::mls(self.t, acc, y, na)
            } else {
                L::mla(self.t, acc, y, na)
            }
        }

        /// One step of the transposed form on the state `(s, q)`: `xv` the input vector;
        /// returns the outputs. The product with the output is the last term of each sum, so
        /// that the chain from one output to the next is a product and two sums (the second
        /// with the product of the next input vector, which holds the output of the first
        /// section). `q + b1 x` is kept apart from the products: the compiler would otherwise
        /// add `b1 x` after `-a1 y`, one product and sum more in the chain.
        #[inline(always)]
        fn step(&self, st: &mut State<L>, xv: L) -> L {
            let t = self.t;
            let y = L::round(t, L::mla(t, st.0, xv, self.b0), self.lo, self.hi);
            let s = L::keep(t, L::mla(t, st.1, xv, self.b1));
            let q = L::mla(t, self.r, xv, self.b2);
            st.0 = self.fb(s, y, self.na1);
            st.1 = self.fb(q, y, self.na2);
            y
        }

        /// [`Core::step`] for [`Lanes::BY_LANE`] inside a block: the sum `st.0` already holds
        /// the product of the input of the lane A (`b0 A x`), and the lane B takes the output
        /// of the lane A from the step before (`y`) by element, so that this output reaches the
        /// next one without the shuffle of [`Lanes::feed`] in the chain (on `cortex-a72` the
        /// shuffle, a product and the rounding were the chain from one output to the next).
        /// `next` is the input of the next step of the block, whose product with `b0 A` goes
        /// into the new `st.0` off the chain, or `None` at the end of the block (the sum is
        /// then that of [`Core::step`] again). Returns the input vector and the outputs.
        #[inline(always)]
        fn step_lane(&self, st: &mut State<L>, y: L, x: L, next: Option<L>) -> (L, L) {
            let t = self.t;
            let xv = L::feed(t, x, y);
            let y = L::round(t, L::mla_a(t, st.0, self.b0b, y), self.lo, self.hi);
            let s = L::keep(t, L::mla(t, st.1, xv, self.b1));
            let s = match next {
                Some(n) => L::mla(t, s, n, self.b0a),
                None => s,
            };
            let q = L::mla(t, self.r, xv, self.b2);
            st.0 = self.fb(s, y, self.na1);
            st.1 = self.fb(q, y, self.na2);
            (xv, y)
        }

        /// [`Core::step_lag2`] with the products of the first coefficient by section: the sum
        /// `st.0` already holds `b0 A x` of the input of the lane A and `b0 B` times the input of
        /// the lane B (the output of the lane A two steps before, `y2`); `next` is the input of
        /// the next step of the block, whose product with `b0 A` goes into the new `st.0`
        /// together with that of the output of the lane A from the step before (`y1`) with `b0
        /// B` (by element, [`Lanes::mla_a`]), off the chain. Inside a block the sum `st.1`
        /// leaves out the product of `-a2` with the output, which the next step adds with the
        /// output of the step before (`split`; `false` in the first step of a block, where
        /// `st.1` is complete): the output of a step then goes into one product in that step
        /// only, and the product of `-a1` on the chain does not wait for the one multiply pipe
        /// of `cortex-a72` (O9: 12.01 against 12.76 cycles per sample in `llvm-mca`). `None` at
        /// the end of the block (the sums are then those of [`Core::step`] again). Returns the
        /// input vector and the outputs.
        #[inline(always)]
        #[allow(
            clippy::too_many_arguments,
            reason = "the state and the five values of a step"
        )]
        fn step_lag2_lane(
            &self,
            st: &mut State<L>,
            y1: L,
            y2: L,
            x: L,
            split: bool,
            next: Option<L>,
        ) -> (L, L) {
            let t = self.t;
            let xv = L::feed(t, x, y2);
            let y = L::round(t, st.0, self.lo, self.hi);
            let s = L::mla(t, st.1, xv, self.b1);
            let s = if split { self.fb(s, y1, self.na2) } else { s };
            let s = match next {
                Some(n) => L::mla_a(t, L::mla(t, s, n, self.b0a), self.b0b, y1),
                None => s,
            };
            let s = L::fence(t, s, self.z);
            let q = L::mla(t, self.r, xv, self.b2);
            st.0 = self.fb(s, y, self.na1);
            st.1 = if next.is_some() {
                q
            } else {
                self.fb(q, y, self.na2)
            };
            (xv, y)
        }

        /// [`Core::step`] for the pairs whose second section runs two steps behind the first
        /// ([`run_pair_lag2`]) inside a block: `xv` is the input vector of the step, `[x A, y
        /// A]` with the output `y A` of the first section from two steps before, and the sum
        /// `st.0` already holds its product with `b0`, so that the chain from one output to the
        /// next is the rounding and one product. `next` is the input vector of the next step
        /// (its lane B is the output of the lane A from the step before, known before this step
        /// starts): its product with `b0` goes into the new `st.0` before the product of the
        /// output, off the chain; `None` where the next step is not a step of a block (the sum
        /// is then that of [`Core::step`] again). Returns the outputs.
        #[inline(always)]
        fn step_lag2(&self, st: &mut State<L>, xv: L, next: Option<L>) -> L {
            let t = self.t;
            let y = L::round(t, st.0, self.lo, self.hi);
            let s = L::mla(t, st.1, xv, self.b1);
            let s = match next {
                Some(n) => L::mla(t, s, n, self.b0),
                None => s,
            };
            let s = L::fence(t, s, self.z);
            let q = L::mla(t, self.r, xv, self.b2);
            st.0 = self.fb(s, y, self.na1);
            st.1 = self.fb(q, y, self.na2);
            y
        }

        /// The transposed state of the direct form I history `[x1, x2, y1, y2]`:
        /// `s = b1 x1 + b2 x2 - a1 y1 - a2 y2 + 2^13`, `q = b2 x1 - a2 y1 + 2^13`.
        #[inline(always)]
        fn transposed(&self, h: [L; 4]) -> State<L> {
            let t = self.t;
            let [x1, x2, y1, y2] = h;
            let q = self.fb(L::mla(t, self.r, x1, self.b2), y1, self.na2);
            let s = L::mla(t, L::mla(t, self.r, x1, self.b1), x2, self.b2);
            let s = self.fb(self.fb(s, y1, self.na1), y2, self.na2);
            (s, q)
        }
    }

    /// The transposed state of a pair.
    type State<L> = (<L as Lanes>::Acc, <L as Lanes>::Acc);
    /// The input vectors and the outputs of the last two steps of a block.
    type Io<L> = ((L, L), (L, L));

    /// Two sections in the lanes, the second one step behind: the transposed state and the
    /// direct form I history (the inputs and outputs of the last two steps), which the state
    /// after a call is stored as.
    struct IntPair<L: Lanes> {
        c: Core<L>,
        st: State<L>,
        x1: L,
        x2: L,
        y1: L,
        y2: L,
    }

    impl<L: Lanes> IntPair<L> {
        #[inline(always)]
        fn new(c: Core<L>, h: [L; 4]) -> Self {
            let st = c.transposed(h);
            let [x1, x2, y1, y2] = h;
            IntPair {
                c,
                st,
                x1,
                x2,
                y1,
                y2,
            }
        }

        /// One step that changes the lanes A only (`first`) or B only: returns the output.
        #[inline(always)]
        fn masked(&mut self, xv: L, first: bool) -> L {
            let t = self.c.t;
            let mut st = self.st;
            let y = self.c.step(&mut st, xv);
            if first {
                self.st = (
                    L::first_acc(t, st.0, self.st.0),
                    L::first_acc(t, st.1, self.st.1),
                );
                (self.x2, self.x1) = (L::first(t, self.x1, self.x2), L::first(t, xv, self.x1));
                (self.y2, self.y1) = (L::first(t, self.y1, self.y2), L::first(t, y, self.y1));
            } else {
                self.st = (
                    L::first_acc(t, self.st.0, st.0),
                    L::first_acc(t, self.st.1, st.1),
                );
                (self.x2, self.x1) = (L::first(t, self.x2, self.x1), L::first(t, self.x1, xv));
                (self.y2, self.y1) = (L::first(t, self.y2, self.y1), L::first(t, self.y1, y));
            }
            y
        }

        /// The first step of a call: only the first section filters (`x` in the lanes A).
        #[inline(always)]
        fn fill(&mut self, x: L) {
            let _ = self.masked(x, true);
        }

        /// One step: returns the outputs, those of the second section in the lanes B.
        #[inline(always)]
        fn step(&mut self, x: L) -> L {
            let xv = L::feed(self.c.t, x, self.y1);
            let y = self.c.step(&mut self.st, xv);
            (self.x2, self.x1, self.y2, self.y1) = (self.x1, xv, self.y1, y);
            y
        }

        /// One step with the second section two steps behind: its input is the output of the
        /// first from two steps before (the lanes A of `y2`). Returns the outputs.
        #[inline(always)]
        fn step2(&mut self, x: L) -> L {
            let xv = L::feed(self.c.t, x, self.y2);
            let y = self.c.step(&mut self.st, xv);
            (self.x2, self.x1, self.y2, self.y1) = (self.x1, xv, self.y1, y);
            y
        }

        /// The last step of a call: only the second section filters (the last output of the
        /// first); `zero` is any vector, its lanes A are not used.
        #[inline(always)]
        fn drain(&mut self, zero: L) -> L {
            let xv = L::feed(self.c.t, zero, self.y1);
            self.masked(xv, false)
        }

        /// One step inside a block (the history is set at its end): returns the input vector
        /// and the output.
        #[inline(always)]
        fn run(&self, st: &mut State<L>, y: &mut L, x: L) -> (L, L) {
            let xv = L::feed(self.c.t, x, *y);
            *y = self.c.step(st, xv);
            (xv, *y)
        }

        /// Four steps: the outputs and the input vectors of the last two steps.
        #[inline(always)]
        fn four(&self, st: &mut State<L>, y: &mut L, x: [L; 4]) -> ([L; 4], L, L) {
            let [x0, x1, x2, x3] = x;
            let (_, a) = self.run(st, y, x0);
            let (_, b) = self.run(st, y, x1);
            let (v2, c) = self.run(st, y, x2);
            let (v3, d) = self.run(st, y, x3);
            ([a, b, c, d], v2, v3)
        }

        /// Sets the state after the steps of a block.
        #[inline(always)]
        fn end(&mut self, st: State<L>, io: Io<L>) {
            self.st = st;
            ((self.x2, self.x1), (self.y2, self.y1)) = io;
        }

        /// The history `[x1, x2, y1, y2]`.
        #[inline(always)]
        fn history(&self) -> [L; 4] {
            [self.x1, self.x2, self.y1, self.y2]
        }
    }

    /// Two `Q15` sections.
    struct PairQ15<L: Real>(IntPair<L>);

    impl<L: Real> PairQ15<L> {
        /// `h` holds the eight history entries `[x1, x2, y1, y2]` of A and of B.
        #[inline(always)]
        fn new(t: L::Tok, a: &[i16; 5], b: &[i16; 5], h: &[i16]) -> Self {
            let at = |i: usize| i32::from(h.get(i).copied().unwrap_or(0));
            let st = |i: usize| L::val(t, at(i), at(i + 4));
            PairQ15(IntPair::new(
                Core::new(t, a, b),
                [st(0), st(1), st(2), st(3)],
            ))
        }

        #[inline(always)]
        fn store(&self, h: &mut [i16]) {
            for (i, v) in self.0.history().into_iter().enumerate() {
                let [a, b] = L::get(self.0.c.t, v);
                for (j, w) in [(i, a), (i + 4, b)] {
                    if let Some(o) = h.get_mut(j) {
                        *o = w;
                    }
                }
            }
        }

        /// Eight steps: the input vectors and outputs of the last two steps.
        #[inline(always)]
        fn eight(&self, st: &mut State<L>, y: &mut L, x: &[i16; 8], o: &mut [i16; 8]) -> Io<L> {
            let t = self.0.c.t;
            let ([a, b, c, d], _, _) = self.0.four(st, y, L::load(t, x, false));
            let ([e, f, g, h], v6, v7) = self.0.four(st, y, L::load(t, x, true));
            *o = L::store(t, [a, b, c, d, e, f, g, h]);
            ((v6, v7), (g, h))
        }
    }

    impl<L: Real> PairQ15<L> {
        /// The sixteen steps of a block with [`Core::step_lane`]: the product of the first
        /// input goes into the sum before the first step, that of each further input in the
        /// step before it.
        #[inline(always)]
        fn sixteen_lane(
            &mut self,
            x0: &[i16; 8],
            x1: &[i16; 8],
            o0: &mut [i16; 8],
            o1: &mut [i16; 8],
        ) {
            let c = &self.0.c;
            let t = c.t;
            let [a0, a1, a2, a3] = L::load(t, x0, false);
            let [a4, a5, a6, a7] = L::load(t, x0, true);
            let [a8, a9, a10, a11] = L::load(t, x1, false);
            let [a12, a13, a14, a15] = L::load(t, x1, true);
            let mut st = self.0.st;
            st.0 = L::mla(t, st.0, a0, c.b0a);
            let y = self.0.y1;
            // Written out, not a loop over arrays: LLVM keeps a loop of sixteen steps rolled,
            // with the outputs through memory and a register move in the chain.
            let (_, b0) = c.step_lane(&mut st, y, a0, Some(a1));
            let (_, b1) = c.step_lane(&mut st, b0, a1, Some(a2));
            let (_, b2) = c.step_lane(&mut st, b1, a2, Some(a3));
            let (_, b3) = c.step_lane(&mut st, b2, a3, Some(a4));
            let (_, b4) = c.step_lane(&mut st, b3, a4, Some(a5));
            let (_, b5) = c.step_lane(&mut st, b4, a5, Some(a6));
            let (_, b6) = c.step_lane(&mut st, b5, a6, Some(a7));
            let (_, b7) = c.step_lane(&mut st, b6, a7, Some(a8));
            *o0 = L::store(t, [b0, b1, b2, b3, b4, b5, b6, b7]);
            let (_, b8) = c.step_lane(&mut st, b7, a8, Some(a9));
            let (_, b9) = c.step_lane(&mut st, b8, a9, Some(a10));
            let (_, b10) = c.step_lane(&mut st, b9, a10, Some(a11));
            let (_, b11) = c.step_lane(&mut st, b10, a11, Some(a12));
            let (_, b12) = c.step_lane(&mut st, b11, a12, Some(a13));
            let (_, b13) = c.step_lane(&mut st, b12, a13, Some(a14));
            let (v14, b14) = c.step_lane(&mut st, b13, a14, Some(a15));
            let (v15, b15) = c.step_lane(&mut st, b14, a15, None);
            *o1 = L::store(t, [b8, b9, b10, b11, b12, b13, b14, b15]);
            self.0.end(st, ((v14, v15), (b14, b15)));
        }
    }

    impl<L: Real> PairQ15<L> {
        /// The sixteen steps of a block with [`Core::step_lag2`] (the second section two steps
        /// behind): the product of the first coefficient with the input vector of the first
        /// step goes into the sum before it, that of each further step in the step before it.
        #[inline(always)]
        fn sixteen_lag2(&mut self, x: &[i16; BLOCK], o: &mut [i16; BLOCK]) {
            let ((x0, x1), (o0, o1)) = (x.split_at(8), o.split_at_mut(8));
            let (Ok(x0), Ok(x1), Ok(o0), Ok(o1)) = (
                <&[i16; 8]>::try_from(x0),
                <&[i16; 8]>::try_from(x1),
                <&mut [i16; 8]>::try_from(o0),
                <&mut [i16; 8]>::try_from(o1),
            ) else {
                return;
            };
            if L::LAG2_LANE {
                return self.sixteen_lag2_lane([x0, x1], [o0, o1]);
            }
            let c = &self.0.c;
            let t = c.t;
            let [a0, a1, a2, a3] = L::load(t, x0, false);
            let [a4, a5, a6, a7] = L::load(t, x0, true);
            let [a8, a9, a10, a11] = L::load(t, x1, false);
            let [a12, a13, a14, a15] = L::load(t, x1, true);
            let mut st = self.0.st;
            // The input vectors: `v k` takes the output of the lane A from the step `k - 2`.
            let v0 = L::feed(t, a0, self.0.y2);
            let v1 = L::feed(t, a1, self.0.y1);
            st.0 = L::mla(t, st.0, v0, c.b0);
            // Written out, as [`PairQ15::sixteen_lane`].
            let b0 = c.step_lag2(&mut st, v0, Some(v1));
            let v2 = L::feed(t, a2, b0);
            let b1 = c.step_lag2(&mut st, v1, Some(v2));
            let v3 = L::feed(t, a3, b1);
            let b2 = c.step_lag2(&mut st, v2, Some(v3));
            let v4 = L::feed(t, a4, b2);
            let b3 = c.step_lag2(&mut st, v3, Some(v4));
            let v5 = L::feed(t, a5, b3);
            let b4 = c.step_lag2(&mut st, v4, Some(v5));
            let v6 = L::feed(t, a6, b4);
            let b5 = c.step_lag2(&mut st, v5, Some(v6));
            let v7 = L::feed(t, a7, b5);
            let b6 = c.step_lag2(&mut st, v6, Some(v7));
            let v8 = L::feed(t, a8, b6);
            let b7 = c.step_lag2(&mut st, v7, Some(v8));
            *o0 = L::store(t, [b0, b1, b2, b3, b4, b5, b6, b7]);
            let v9 = L::feed(t, a9, b7);
            let b8 = c.step_lag2(&mut st, v8, Some(v9));
            let v10 = L::feed(t, a10, b8);
            let b9 = c.step_lag2(&mut st, v9, Some(v10));
            let v11 = L::feed(t, a11, b9);
            let b10 = c.step_lag2(&mut st, v10, Some(v11));
            let v12 = L::feed(t, a12, b10);
            let b11 = c.step_lag2(&mut st, v11, Some(v12));
            let v13 = L::feed(t, a13, b11);
            let b12 = c.step_lag2(&mut st, v12, Some(v13));
            let v14 = L::feed(t, a14, b12);
            let b13 = c.step_lag2(&mut st, v13, Some(v14));
            let v15 = L::feed(t, a15, b13);
            let b14 = c.step_lag2(&mut st, v14, Some(v15));
            let b15 = c.step_lag2(&mut st, v15, None);
            *o1 = L::store(t, [b8, b9, b10, b11, b12, b13, b14, b15]);
            self.0.end(st, ((v14, v15), (b14, b15)));
        }

        /// [`PairQ15::sixteen_lag2`] with [`Core::step_lag2_lane`].
        #[inline(always)]
        fn sixteen_lag2_lane(&mut self, x: [&[i16; 8]; 2], o: [&mut [i16; 8]; 2]) {
            let c = &self.0.c;
            let t = c.t;
            let [x0, x1] = x;
            let [o0, o1] = o;
            let [a0, a1, a2, a3] = L::load(t, x0, false);
            let [a4, a5, a6, a7] = L::load(t, x0, true);
            let [a8, a9, a10, a11] = L::load(t, x1, false);
            let [a12, a13, a14, a15] = L::load(t, x1, true);
            let mut st = self.0.st;
            let (y1, y2) = (self.0.y1, self.0.y2);
            st.0 = L::mla_a(t, L::mla(t, st.0, a0, c.b0a), c.b0b, y2);
            // Written out, as [`PairQ15::sixteen_lane`].
            let (_, b0) = c.step_lag2_lane(&mut st, y1, y2, a0, false, Some(a1));
            let (_, b1) = c.step_lag2_lane(&mut st, b0, y1, a1, true, Some(a2));
            let (_, b2) = c.step_lag2_lane(&mut st, b1, b0, a2, true, Some(a3));
            let (_, b3) = c.step_lag2_lane(&mut st, b2, b1, a3, true, Some(a4));
            let (_, b4) = c.step_lag2_lane(&mut st, b3, b2, a4, true, Some(a5));
            let (_, b5) = c.step_lag2_lane(&mut st, b4, b3, a5, true, Some(a6));
            let (_, b6) = c.step_lag2_lane(&mut st, b5, b4, a6, true, Some(a7));
            let (_, b7) = c.step_lag2_lane(&mut st, b6, b5, a7, true, Some(a8));
            *o0 = L::store(t, [b0, b1, b2, b3, b4, b5, b6, b7]);
            let (_, b8) = c.step_lag2_lane(&mut st, b7, b6, a8, true, Some(a9));
            let (_, b9) = c.step_lag2_lane(&mut st, b8, b7, a9, true, Some(a10));
            let (_, b10) = c.step_lag2_lane(&mut st, b9, b8, a10, true, Some(a11));
            let (_, b11) = c.step_lag2_lane(&mut st, b10, b9, a11, true, Some(a12));
            let (_, b12) = c.step_lag2_lane(&mut st, b11, b10, a12, true, Some(a13));
            let (_, b13) = c.step_lag2_lane(&mut st, b12, b11, a13, true, Some(a14));
            let (v14, b14) = c.step_lag2_lane(&mut st, b13, b12, a14, true, Some(a15));
            let (v15, b15) = c.step_lag2_lane(&mut st, b14, b13, a15, true, None);
            *o1 = L::store(t, [b8, b9, b10, b11, b12, b13, b14, b15]);
            self.0.end(st, ((v14, v15), (b14, b15)));
        }

        /// The output of the second section in a vector of outputs.
        #[inline(always)]
        fn second(&self, y: L) -> i16 {
            let [_, b] = L::get(self.0.c.t, y);
            b
        }
    }

    /// One pass of a `Q15` pair over the buffer (from `input` to `io`, or in place if `input`
    /// is `None`) with the second section two steps behind the first (O9): the step `j` filters
    /// the input `j` in the first section and the output `j - 2` of the first section in the
    /// second, whose output is the sample `j - 2`. Its input is then known a step before it is
    /// used, so that its product with `b0` leaves the chain from one output to the next (with
    /// the second section one step behind, that product of the output just rounded was in the
    /// chain). The steps 0 and 1 filter in the first section only, the steps `n` and `n + 1` in
    /// the second only. The same arithmetic per section and sample as [`run_pair`], so the same
    /// bits.
    #[inline(always)]
    fn run_pair_lag2<L: Real>(p: &mut PairQ15<L>, input: Option<&[i16]>, io: &mut [i16]) {
        let n = io.len();
        if n < 2 {
            run_pair(p, 0, input, io);
            return;
        }
        let t = p.0.c.t;
        let at = |io: &[i16], j: usize| input.unwrap_or(io).get(j).copied().unwrap_or(0);
        for j in 0..2 {
            let x = at(io, j);
            let _ = p.0.masked(L::one(t, x), true);
        }
        let mut j = 2;
        while j + BLOCK <= n {
            let mut x = [0; BLOCK];
            if let Some(src) = input.unwrap_or(io).get(j..j + BLOCK) {
                x.copy_from_slice(src);
            }
            if let Some(o) = io.get_mut(j - 2..j + BLOCK - 2)
                && let Ok(o) = <&mut [i16; BLOCK]>::try_from(o)
            {
                p.sixteen_lag2(&x, o);
            }
            j += BLOCK;
        }
        while j < n {
            let x = at(io, j);
            let y = p.0.step2(L::one(t, x));
            if let Some(o) = io.get_mut(j - 2) {
                *o = p.second(y);
            }
            j += 1;
        }
        // The input of the second section in the step `n` is the lane A of `y2`, in the step
        // `n + 1` that of `y1` (the lanes A do not move in these steps).
        let zero = L::one(t, 0);
        let xv = L::feed(t, zero, p.0.y2);
        let y = p.0.masked(xv, false);
        if let Some(o) = io.get_mut(n - 2) {
            *o = p.second(y);
        }
        let xv = L::feed(t, zero, p.0.y1);
        let y = p.0.masked(xv, false);
        if let Some(o) = io.get_mut(n - 1) {
            *o = p.second(y);
        }
    }

    impl<L: Real> Pair for PairQ15<L> {
        type T = i16;

        #[inline(always)]
        fn fill(&mut self, x: i16, _flush: bool) {
            self.0.fill(L::one(self.0.c.t, x));
        }

        #[inline(always)]
        fn step(&mut self, x: i16) -> i16 {
            let t = self.0.c.t;
            let [_, y] = L::get(t, self.0.step(L::one(t, x)));
            y
        }

        #[inline(always)]
        fn drain(&mut self, _flush: bool) -> i16 {
            let t = self.0.c.t;
            let [_, y] = L::get(t, self.0.drain(L::one(t, 0)));
            y
        }

        #[inline(always)]
        fn block(&mut self, x: &[i16; BLOCK], o: &mut [i16; BLOCK]) {
            // Written out with methods, not closures or loops over arrays, as the `f64` path.
            let ((x0, x1), (o0, o1)) = (x.split_at(8), o.split_at_mut(8));
            let (Ok(x0), Ok(x1), Ok(o0), Ok(o1)) = (
                <&[i16; 8]>::try_from(x0),
                <&[i16; 8]>::try_from(x1),
                <&mut [i16; 8]>::try_from(o0),
                <&mut [i16; 8]>::try_from(o1),
            ) else {
                return;
            };
            if L::BY_LANE {
                return self.sixteen_lane(x0, x1, o0, o1);
            }
            let (mut st, mut y) = (self.0.st, self.0.y1);
            let _ = self.eight(&mut st, &mut y, x0, o0);
            let io = self.eight(&mut st, &mut y, x1, o1);
            self.0.end(st, io);
        }

        #[inline(always)]
        fn flush(&mut self) {}
    }

    /// Two `CQ15` sections.
    struct PairCq15<L: Complex>(IntPair<L>);

    impl<L: Complex> PairCq15<L> {
        /// `h` holds the sixteen history values `[x1, x2, y1, y2]` (`[re, im]` each) of A and B.
        #[inline(always)]
        fn new(t: L::Tok, a: &[i16; 5], b: &[i16; 5], h: &[[i16; 2]]) -> Self {
            let at = |i: usize| h.get(i).copied().unwrap_or_default();
            let st = |i: usize| L::set(t, at(i), at(i + 4));
            PairCq15(IntPair::new(
                Core::new(t, a, b),
                [st(0), st(1), st(2), st(3)],
            ))
        }

        #[inline(always)]
        fn store(&self, h: &mut [[i16; 2]]) {
            for (i, v) in self.0.history().into_iter().enumerate() {
                let [a, b] = L::get(self.0.c.t, v);
                for (j, w) in [(i, a), (i + 4, b)] {
                    if let Some(o) = h.get_mut(j) {
                        *o = w;
                    }
                }
            }
        }

        /// Four steps (eight `i16`): the input vectors and outputs of the last two steps.
        #[inline(always)]
        fn four(&self, st: &mut State<L>, y: &mut L, x: &[i16; 8], o: &mut [i16; 8]) -> Io<L> {
            let t = self.0.c.t;
            let ([a, b, c, d], v2, v3) = self.0.four(st, y, L::load(t, x));
            *o = L::store(t, [a, b, c, d]);
            ((v2, v3), (c, d))
        }
    }

    impl<L: Complex> PairCq15<L> {
        /// The sixteen steps of a block with [`Core::step_lane`], as
        /// [`PairQ15::sixteen_lane`].
        #[inline(always)]
        fn sixteen_lane(&mut self, x: [&[i16; 8]; 4], o: [&mut [i16; 8]; 4]) {
            let c = &self.0.c;
            let t = c.t;
            let [x0, x1, x2, x3] = x;
            let [a0, a1, a2, a3] = L::load(t, x0);
            let [a4, a5, a6, a7] = L::load(t, x1);
            let [a8, a9, a10, a11] = L::load(t, x2);
            let [a12, a13, a14, a15] = L::load(t, x3);
            let mut st = self.0.st;
            st.0 = L::mla(t, st.0, a0, c.b0a);
            let y = self.0.y1;
            // Written out, as for `Q15`.
            let (_, b0) = c.step_lane(&mut st, y, a0, Some(a1));
            let (_, b1) = c.step_lane(&mut st, b0, a1, Some(a2));
            let (_, b2) = c.step_lane(&mut st, b1, a2, Some(a3));
            let (_, b3) = c.step_lane(&mut st, b2, a3, Some(a4));
            let [o0, o1, o2, o3] = o;
            *o0 = L::store(t, [b0, b1, b2, b3]);
            let (_, b4) = c.step_lane(&mut st, b3, a4, Some(a5));
            let (_, b5) = c.step_lane(&mut st, b4, a5, Some(a6));
            let (_, b6) = c.step_lane(&mut st, b5, a6, Some(a7));
            let (_, b7) = c.step_lane(&mut st, b6, a7, Some(a8));
            *o1 = L::store(t, [b4, b5, b6, b7]);
            let (_, b8) = c.step_lane(&mut st, b7, a8, Some(a9));
            let (_, b9) = c.step_lane(&mut st, b8, a9, Some(a10));
            let (_, b10) = c.step_lane(&mut st, b9, a10, Some(a11));
            let (_, b11) = c.step_lane(&mut st, b10, a11, Some(a12));
            *o2 = L::store(t, [b8, b9, b10, b11]);
            let (_, b12) = c.step_lane(&mut st, b11, a12, Some(a13));
            let (_, b13) = c.step_lane(&mut st, b12, a13, Some(a14));
            let (v14, b14) = c.step_lane(&mut st, b13, a14, Some(a15));
            let (v15, b15) = c.step_lane(&mut st, b14, a15, None);
            *o3 = L::store(t, [b12, b13, b14, b15]);
            self.0.end(st, ((v14, v15), (b14, b15)));
        }
    }

    impl<L: Complex> Pair for PairCq15<L> {
        type T = [i16; 2];

        #[inline(always)]
        fn fill(&mut self, x: [i16; 2], _flush: bool) {
            self.0.fill(L::one(self.0.c.t, x));
        }

        #[inline(always)]
        fn step(&mut self, x: [i16; 2]) -> [i16; 2] {
            let t = self.0.c.t;
            let [_, y] = L::get(t, self.0.step(L::one(t, x)));
            y
        }

        #[inline(always)]
        fn drain(&mut self, _flush: bool) -> [i16; 2] {
            let t = self.0.c.t;
            let [_, y] = L::get(t, self.0.drain(L::one(t, [0, 0])));
            y
        }

        #[inline(always)]
        fn block(&mut self, x: &[[i16; 2]; BLOCK], o: &mut [[i16; 2]; BLOCK]) {
            let x: &[i16; 2 * BLOCK] = bytemuck::cast_ref(x);
            let o: &mut [i16; 2 * BLOCK] = bytemuck::cast_mut(o);
            let (xs, _) = x.as_chunks::<8>();
            let (os, _) = o.as_chunks_mut::<8>();
            let ([x0, x1, x2, x3], [o0, o1, o2, o3]) = (xs, os) else {
                return;
            };
            if L::BY_LANE {
                return self.sixteen_lane([x0, x1, x2, x3], [o0, o1, o2, o3]);
            }
            let (mut st, mut y) = (self.0.st, self.0.y1);
            let _ = self.four(&mut st, &mut y, x0, o0);
            let _ = self.four(&mut st, &mut y, x1, o1);
            let _ = self.four(&mut st, &mut y, x2, o2);
            let io = self.four(&mut st, &mut y, x3, o3);
            self.0.end(st, io);
        }

        #[inline(always)]
        fn flush(&mut self) {}
    }

    /// The `Q15` cascade with the pairs in the lanes of `L` (an odd last section runs the
    /// integer code of the scalar).
    #[inline(always)]
    pub(super) fn cascade_q15<L: Real>(
        t: L::Tok,
        coefs: &[[i16; 5]],
        hist: &mut [i16],
        input: &[i16],
        out: &mut [i16],
    ) {
        for (j, (c, h)) in coefs.chunks(2).zip(hist.chunks_mut(8)).enumerate() {
            let src = (j == 0).then_some(input);
            match c {
                [a, b] => {
                    let mut p = PairQ15::<L>::new(t, a, b, h);
                    if L::BY_LANE {
                        run_pair_lag2(&mut p, src, out);
                    } else {
                        run_pair(&mut p, 0, src, out);
                    }
                    p.store(h);
                }
                [a] => {
                    let mut one = OneQ15 {
                        c: a.map(i64::from),
                        h: load_q15(h),
                    };
                    run_one(&mut one, 0, src, out);
                    store_q15(&one.h, h);
                }
                _ => {}
            }
        }
    }

    /// The `CQ15` cascade with the pairs in the lanes of `L` (an odd last section runs the
    /// two-lane `f64` path).
    #[inline(always)]
    pub(super) fn cascade_cq15<L: Complex>(
        t: L::Tok,
        coefs: &[[i16; 5]],
        hist: &mut [[i16; 2]],
        input: &[[i16; 2]],
        out: &mut [[i16; 2]],
    ) {
        for (j, (c, h)) in coefs.chunks(2).zip(hist.chunks_mut(8)).enumerate() {
            let src = (j == 0).then_some(input);
            match c {
                [a, b] => {
                    let mut p = PairCq15::<L>::new(t, a, b, h);
                    run_pair(&mut p, 0, src, out);
                    p.store(h);
                }
                [a] => {
                    let mut one = OneCq15::new(t, a, h);
                    run_one(&mut one, 0, src, out);
                    one.store(h);
                }
                _ => {}
            }
        }
    }

    /// The lanes of x86: `__m128i` for `Q15` (as `Sse` at SSE4.2) and for `CQ15` at SSE4.2
    /// (two of them, `Two`), `__m256i` for `CQ15` at AVX2 and AVX-512 (`re` in the low block,
    /// `im` in the high one).
    #[cfg(target_arch = "x86_64")]
    #[allow(unsafe_code)]
    pub(super) mod x86 {
        use core::arch::asm;
        use core::arch::x86_64::{
            __m128i, __m256i, _mm_add_epi64, _mm_and_si128, _mm_andnot_si128, _mm_blend_epi16,
            _mm_castpd_si128, _mm_castps_si128, _mm_castsi128_pd, _mm_castsi128_ps,
            _mm_cvtepi16_epi32, _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_extract_epi32,
            _mm_madd_epi16, _mm_max_epi32, _mm_min_epi32, _mm_move_sd, _mm_mul_epi32, _mm_or_si128,
            _mm_packs_epi32, _mm_set_epi32, _mm_set1_epi32, _mm_set1_epi64x, _mm_setr_epi8,
            _mm_shuffle_epi8, _mm_shuffle_ps, _mm_slli_epi32, _mm_srai_epi32, _mm_srli_epi64,
            _mm_srli_si128, _mm_sub_epi64, _mm_unpackhi_epi64, _mm_unpacklo_epi16,
            _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm256_add_epi64, _mm256_blend_epi32,
            _mm256_castps_si256, _mm256_castsi256_ps, _mm256_castsi256_si128,
            _mm256_cvtepi16_epi32, _mm256_extract_epi32, _mm256_extracti128_si256,
            _mm256_max_epi32, _mm256_min_epi32, _mm256_mul_epi32, _mm256_packs_epi32,
            _mm256_set_epi32, _mm256_set1_epi64x, _mm256_shuffle_ps, _mm256_srli_epi64,
            _mm256_srli_si256, _mm256_unpackhi_epi64, _mm256_unpacklo_epi64,
        };

        use fearless_simd::{Avx2, Simd as SimdToken, Sse2, Sse4_2, i16x8, prelude::*};

        use super::{Complex, Lanes, Real, narrow};

        kernels! {
            fn ab1(Sse4_2, a: i32, b: i32) -> __m128i { _mm_set_epi32(0, b, 0, a) }
            fn acc1(Sse4_2, a: i64) -> __m128i { _mm_set1_epi64x(a) }
            fn mla1(Sse4_2, acc: __m128i, x: __m128i, c: __m128i) -> __m128i {
                _mm_add_epi64(acc, _mm_mul_epi32(x, c))
            }
            /// The bounds are constants here, not values of the pair: the compiler takes them
            /// from memory when the registers run out instead of moving a coefficient there.
            fn round1(Sse4_2, v: __m128i) -> __m128i {
                let v = _mm_srli_epi64::<14>(v);
                _mm_max_epi32(_mm_min_epi32(v, _mm_set1_epi32(32767)), _mm_set1_epi32(-32768))
            }
            /// `round1` with the bounds as values of the pair, which the register
            /// allocator of the build with run-time detection keeps in registers (see
            /// `Lanes::round` of `__m128i`).
            fn round1r(Sse4_2, v: __m128i, lo: __m128i, hi: __m128i) -> __m128i {
                _mm_max_epi32(_mm_min_epi32(_mm_srli_epi64::<14>(v), hi), lo)
            }
            /// The saturation as `packssdw` and its sign extension back (`pmovsxwd`): the low
            /// halves of the lanes A and B end up in the elements 0 and 2 again. As fast as
            /// `pminsd` and `pmaxsd` at SSE4.2 and without the bounds, whose registers the
            /// two-operand code needs for copies (`llvm-mca`: 12.1 against 18.0 cycles per sample
            /// on Skylake, 11.3 against 17.9 on Zen 2); with AVX `pmovsxwd` takes 3 cycles on
            /// Alder Lake (10.2 against 12.2 for the bounds).
            fn round1p(Sse4_2, v: __m128i) -> __m128i {
                let v = _mm_srli_epi64::<14>(v);
                _mm_cvtepi16_epi32(_mm_packs_epi32(v, v))
            }
            fn feed1(Sse4_2, x: __m128i, y: __m128i) -> __m128i { _mm_unpacklo_epi64(x, y) }
            fn first1(Sse4_2, a: __m128i, b: __m128i) -> __m128i {
                _mm_blend_epi16::<0xF0>(a, b)
            }
            fn keep1(Sse4_2, v: __m128i) -> __m128i {
                let mut v = v;
                // SAFETY: an empty block: no instruction, no memory, stack or flags.
                unsafe {
                    asm!(
                        "/* {v} */",
                        v = inout(xmm_reg) v,
                        options(pure, nomem, nostack, preserves_flags)
                    );
                };
                v
            }
            fn one1(Sse4_2, x: i32) -> __m128i { _mm_cvtsi32_si128(x) }
            fn get1(Sse4_2, v: __m128i) -> [i32; 2] {
                [_mm_cvtsi128_si32(v), _mm_extract_epi32::<2>(v)]
            }
            /// The `i16` 0 to 3 (4 to 7 if `high`) as `i32`, each in the low element of a vector.
            fn spread1(Sse4_2, v: __m128i, high: bool) -> [__m128i; 4] {
                let w = _mm_cvtepi16_epi32(if high { _mm_srli_si128::<8>(v) } else { v });
                [
                    w,
                    _mm_srli_si128::<4>(w),
                    _mm_srli_si128::<8>(w),
                    _mm_srli_si128::<12>(w),
                ]
            }
            /// The lanes B of four vectors, as `i32`.
            fn gather1(Sse4_2, a: __m128i, b: __m128i, c: __m128i, d: __m128i) -> __m128i {
                let ab = _mm_castsi128_ps(_mm_unpackhi_epi64(a, b));
                let cd = _mm_castsi128_ps(_mm_unpackhi_epi64(c, d));
                _mm_castps_si128(_mm_shuffle_ps::<0x88>(ab, cd))
            }
            fn packs1(Sse4_2, a: __m128i, b: __m128i) -> __m128i { _mm_packs_epi32(a, b) }
            /// `[r0, i0, r1, i1, ..]` to `[r0, r1, .., i0, i1, ..]`.
            fn split1(Sse4_2, v: __m128i) -> __m128i {
                let m = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
                _mm_shuffle_epi8(v, m)
            }
            /// `[r0, r1, .., i0, i1, ..]` to `[r0, i0, r1, i1, ..]`.
            fn join1(Sse4_2, v: __m128i) -> __m128i {
                let m = _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
                _mm_shuffle_epi8(v, m)
            }

            fn ab4(Avx2, a: i32, b: i32) -> __m256i { _mm256_set_epi32(0, b, 0, a, 0, b, 0, a) }
            fn acc4(Avx2, a: i64) -> __m256i { _mm256_set1_epi64x(a) }
            fn mla4(Avx2, acc: __m256i, x: __m256i, c: __m256i) -> __m256i {
                _mm256_add_epi64(acc, _mm256_mul_epi32(x, c))
            }
            fn round4(Avx2, v: __m256i, lo: __m256i, hi: __m256i) -> __m256i {
                _mm256_max_epi32(_mm256_min_epi32(_mm256_srli_epi64::<14>(v), hi), lo)
            }
            fn feed4(Avx2, x: __m256i, y: __m256i) -> __m256i { _mm256_unpacklo_epi64(x, y) }
            fn first4(Avx2, a: __m256i, b: __m256i) -> __m256i {
                _mm256_blend_epi32::<0b1100_1100>(a, b)
            }
            fn keep4(Avx2, v: __m256i) -> __m256i {
                let mut v = v;
                // SAFETY: an empty block: no instruction, no memory, stack or flags.
                unsafe {
                    asm!(
                        "/* {v} */",
                        v = inout(ymm_reg) v,
                        options(pure, nomem, nostack, preserves_flags)
                    );
                };
                v
            }
            fn one4(Avx2, re: i32, im: i32) -> __m256i {
                _mm256_set_epi32(0, 0, 0, im, 0, 0, 0, re)
            }
            /// `[re A, im A, re B, im B]`.
            fn get4(Avx2, v: __m256i) -> [i32; 4] {
                [
                    _mm256_extract_epi32::<0>(v),
                    _mm256_extract_epi32::<4>(v),
                    _mm256_extract_epi32::<2>(v),
                    _mm256_extract_epi32::<6>(v),
                ]
            }
            fn set4(Avx2, ra: i32, ia: i32, rb: i32, ib: i32) -> __m256i {
                _mm256_set_epi32(0, ib, 0, ia, 0, rb, 0, ra)
            }
            /// Four samples `[r0, i0, r1, i1, ..]`: `[rk, .. | ik, ..]` in the low elements of
            /// the blocks of the vector `k`.
            fn spread4(Avx2, v: __m128i) -> [__m256i; 4] {
                let m = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
                let w = _mm256_cvtepi16_epi32(_mm_shuffle_epi8(v, m));
                [
                    w,
                    _mm256_srli_si256::<4>(w),
                    _mm256_srli_si256::<8>(w),
                    _mm256_srli_si256::<12>(w),
                ]
            }
            /// The lanes B of four vectors as the samples `[r0, i0, r1, i1, ..]`.
            fn store4(Avx2, a: __m256i, b: __m256i, c: __m256i, d: __m256i) -> __m128i {
                let ab = _mm256_castsi256_ps(_mm256_unpackhi_epi64(a, b));
                let cd = _mm256_castsi256_ps(_mm256_unpackhi_epi64(c, d));
                let v = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(ab, cd));
                // `[r0, r1, r2, r3, ..]` and `[i0, i1, i2, i3, ..]` in the two blocks.
                let p = _mm256_packs_epi32(v, v);
                _mm_unpacklo_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p))
            }
        }

        #[inline(always)]
        fn to_m128<S: SimdToken>(t: S, x: &[i16; 8]) -> __m128i {
            i16x8::simd_from(t, *x).into()
        }

        #[inline(always)]
        fn from_m128<S: SimdToken>(t: S, v: __m128i) -> [i16; 8] {
            *i16x8::simd_from(t, v)
        }

        impl Lanes for __m128i {
            type Tok = Sse4_2;
            type Acc = __m128i;
            const SHIFT: u32 = 0;
            #[inline(always)]
            fn ab(t: Sse4_2, a: i32, b: i32) -> Self {
                ab1(t, a, b)
            }
            #[inline(always)]
            fn acc(t: Sse4_2, a: i64) -> Self {
                acc1(t, a)
            }
            #[inline(always)]
            fn mla(t: Sse4_2, acc: Self, x: Self, c: Self) -> Self {
                mla1(t, acc, x, c)
            }
            #[inline(always)]
            /// The bounds of the saturation as constants (`round1`) where the whole crate is
            /// compiled for AVX2 (`x86-64-v3` and above), as values of the pair (`round1r`)
            /// where only the function of the level is (the build with run-time detection,
            /// whose target `x86-64` schedules with another model). The instructions are the
            /// same; the register allocation is not: with the constants the run-time build
            /// spilled the lower bound and took it from the stack in every `vpmaxsd` of the
            /// chain from one output to the next (`biquad_real_q15` at `avx2-runtime` 14.38 /
            /// 15.84 cycles per sample on `znver3` / `alderlake`), with the values it keeps
            /// them in registers (`llvm-mca` of the loop: 9.2 / 10.5), while the fixed build
            /// spills a feedback coefficient onto the chain with the values (15.0 / 18.0
            /// against 8.1 / 10.1 with the constants). O10, D3663.
            fn round(t: Sse4_2, v: Self, lo: Self, hi: Self) -> Self {
                if cfg!(target_feature = "avx2") {
                    round1(t, v)
                } else {
                    round1r(t, v, lo, hi)
                }
            }
            #[inline(always)]
            fn feed(t: Sse4_2, x: Self, y: Self) -> Self {
                feed1(t, x, y)
            }
            #[inline(always)]
            fn first(t: Sse4_2, a: Self, b: Self) -> Self {
                first1(t, a, b)
            }
            #[inline(always)]
            fn first_acc(t: Sse4_2, a: Self, b: Self) -> Self {
                first1(t, a, b)
            }
            #[inline(always)]
            fn keep(t: Sse4_2, v: Self) -> Self {
                keep1(t, v)
            }
        }

        impl Real for __m128i {
            #[inline(always)]
            fn one(t: Sse4_2, x: i16) -> Self {
                one1(t, i32::from(x))
            }
            #[inline(always)]
            fn get(t: Sse4_2, v: Self) -> [i16; 2] {
                narrow(get1(t, v))
            }
            #[inline(always)]
            fn load(t: Sse4_2, x: &[i16; 8], high: bool) -> [Self; 4] {
                spread1(t, to_m128(t, x), high)
            }
            #[inline(always)]
            fn store(t: Sse4_2, y: [Self; 8]) -> [i16; 8] {
                let [a, b, c, d, e, f, g, h] = y;
                let (lo, hi) = (gather1(t, a, b, c, d), gather1(t, e, f, g, h));
                from_m128(t, packs1(t, lo, hi))
            }
        }

        /// `Q15` at SSE4.2 (two-operand code): the lanes of `__m128i` with the saturation of
        /// [`round1p`].
        #[derive(Clone, Copy)]
        pub(in super::super) struct Sse(__m128i);

        impl Lanes for Sse {
            type Tok = Sse4_2;
            type Acc = __m128i;
            const SHIFT: u32 = 0;
            #[inline(always)]
            fn ab(t: Sse4_2, a: i32, b: i32) -> Self {
                Sse(ab1(t, a, b))
            }
            #[inline(always)]
            fn acc(t: Sse4_2, a: i64) -> __m128i {
                acc1(t, a)
            }
            #[inline(always)]
            fn mla(t: Sse4_2, acc: __m128i, x: Self, c: Self) -> __m128i {
                mla1(t, acc, x.0, c.0)
            }
            #[inline(always)]
            fn round(t: Sse4_2, v: __m128i, _lo: Self, _hi: Self) -> Self {
                Sse(round1p(t, v))
            }
            #[inline(always)]
            fn feed(t: Sse4_2, x: Self, y: Self) -> Self {
                Sse(feed1(t, x.0, y.0))
            }
            #[inline(always)]
            fn first(t: Sse4_2, a: Self, b: Self) -> Self {
                Sse(first1(t, a.0, b.0))
            }
            #[inline(always)]
            fn first_acc(t: Sse4_2, a: __m128i, b: __m128i) -> __m128i {
                first1(t, a, b)
            }
            #[inline(always)]
            fn keep(t: Sse4_2, v: __m128i) -> __m128i {
                keep1(t, v)
            }
        }

        impl Real for Sse {
            #[inline(always)]
            fn one(t: Sse4_2, x: i16) -> Self {
                Sse(<__m128i as Real>::one(t, x))
            }
            #[inline(always)]
            fn get(t: Sse4_2, v: Self) -> [i16; 2] {
                <__m128i as Real>::get(t, v.0)
            }
            #[inline(always)]
            fn load(t: Sse4_2, x: &[i16; 8], high: bool) -> [Self; 4] {
                <__m128i as Real>::load(t, x, high).map(Sse)
            }
            #[inline(always)]
            fn store(t: Sse4_2, y: [Self; 8]) -> [i16; 8] {
                <__m128i as Real>::store(t, y.map(|v| v.0))
            }
        }

        /// `CQ15` at SSE4.2: the blocks of `re` and `im` in two registers.
        #[derive(Clone, Copy)]
        pub(in super::super) struct Two(__m128i, __m128i);

        impl Lanes for Two {
            type Tok = Sse4_2;
            type Acc = Two;
            const SHIFT: u32 = 0;
            #[inline(always)]
            fn ab(t: Sse4_2, a: i32, b: i32) -> Self {
                let v = ab1(t, a, b);
                Two(v, v)
            }
            #[inline(always)]
            fn acc(t: Sse4_2, a: i64) -> Self {
                let v = acc1(t, a);
                Two(v, v)
            }
            #[inline(always)]
            fn mla(t: Sse4_2, acc: Self, x: Self, c: Self) -> Self {
                Two(mla1(t, acc.0, x.0, c.0), mla1(t, acc.1, x.1, c.1))
            }
            #[inline(always)]
            fn round(t: Sse4_2, v: Self, _lo: Self, _hi: Self) -> Self {
                Two(round1(t, v.0), round1(t, v.1))
            }
            #[inline(always)]
            fn feed(t: Sse4_2, x: Self, y: Self) -> Self {
                Two(feed1(t, x.0, y.0), feed1(t, x.1, y.1))
            }
            #[inline(always)]
            fn first(t: Sse4_2, a: Self, b: Self) -> Self {
                Two(first1(t, a.0, b.0), first1(t, a.1, b.1))
            }
            #[inline(always)]
            fn first_acc(t: Sse4_2, a: Self, b: Self) -> Self {
                Two::first(t, a, b)
            }
            #[inline(always)]
            fn keep(t: Sse4_2, v: Self) -> Self {
                Two(keep1(t, v.0), keep1(t, v.1))
            }
        }

        impl Complex for Two {
            #[inline(always)]
            fn one(t: Sse4_2, x: [i16; 2]) -> Self {
                Two(one1(t, i32::from(x[0])), one1(t, i32::from(x[1])))
            }
            #[inline(always)]
            fn get(t: Sse4_2, v: Self) -> [[i16; 2]; 2] {
                let ([ra, rb], [ia, ib]) = (narrow(get1(t, v.0)), narrow(get1(t, v.1)));
                [[ra, ia], [rb, ib]]
            }
            #[inline(always)]
            fn set(t: Sse4_2, a: [i16; 2], b: [i16; 2]) -> Self {
                let w = |a: i16, b: i16| ab1(t, i32::from(a), i32::from(b));
                Two(w(a[0], b[0]), w(a[1], b[1]))
            }
            #[inline(always)]
            fn load(t: Sse4_2, x: &[i16; 8]) -> [Self; 4] {
                let v = split1(t, to_m128(t, x));
                let ([r0, r1, r2, r3], [i0, i1, i2, i3]) =
                    (spread1(t, v, false), spread1(t, v, true));
                [Two(r0, i0), Two(r1, i1), Two(r2, i2), Two(r3, i3)]
            }
            #[inline(always)]
            fn store(t: Sse4_2, y: [Self; 4]) -> [i16; 8] {
                let [a, b, c, d] = y;
                let re = gather1(t, a.0, b.0, c.0, d.0);
                let im = gather1(t, a.1, b.1, c.1, d.1);
                from_m128(t, join1(t, packs1(t, re, im)))
            }
        }

        kernels! {
            fn val2(Sse2, a: i32, b: i32) -> __m128i { _mm_set_epi32(b, a, b, a) }
            fn acc2(Sse2, a: i64) -> __m128i { _mm_set1_epi64x(a) }
            /// The products of the low halves of the lanes 0 and 1 of `x` with the `i16` of
            /// `c` (`[c, 0]` per lane: `pmaddwd`), sign-extended to 64 bits (`psrad` and
            /// `punpckldq`, as SSE2 has no `pmovsxdq`).
            fn prod2(Sse2, x: __m128i, c: __m128i) -> __m128i {
                let p = _mm_madd_epi16(x, c);
                _mm_unpacklo_epi32(p, _mm_srai_epi32::<31>(p))
            }
            fn add2(Sse2, a: __m128i, b: __m128i) -> __m128i { _mm_add_epi64(a, b) }
            fn sub2(Sse2, a: __m128i, b: __m128i) -> __m128i { _mm_sub_epi64(a, b) }
            fn or2(Sse2, a: __m128i, b: __m128i) -> __m128i { _mm_or_si128(a, b) }
            /// `sat16(v >> 14)` of the 64-bit lanes in the low halves of the lanes 0 and 1: the
            /// logical shift (the low 32 bits are those of the arithmetic shift, the sum shifted
            /// is far below 2^31 in magnitude) and `packssdw`.
            fn round2(Sse2, v: __m128i) -> __m128i {
                let p = _mm_srli_epi64::<14>(v);
                _mm_packs_epi32(p, p)
            }
            fn feed2(Sse2, x: __m128i, y: __m128i) -> __m128i { _mm_unpacklo_epi32(x, y) }
            /// The lanes 0 and 2 of `a`, 1 and 3 of `b` (`[A, B, A, B]`).
            fn first2(Sse2, a: __m128i, b: __m128i) -> __m128i {
                let m = _mm_set_epi32(0, -1, 0, -1);
                _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b))
            }
            /// The 64-bit lane 0 of `a`, 1 of `b` (`movsd`).
            fn first_acc2(Sse2, a: __m128i, b: __m128i) -> __m128i {
                _mm_castpd_si128(_mm_move_sd(_mm_castsi128_pd(b), _mm_castsi128_pd(a)))
            }
            fn one2(Sse2, x: i32) -> __m128i { _mm_cvtsi32_si128(x) }
            fn get2(Sse2, v: __m128i) -> [i32; 2] {
                [_mm_cvtsi128_si32(v), _mm_cvtsi128_si32(_mm_srli_si128::<4>(v))]
            }
            /// The `i16` 0 to 3 (4 to 7 if `high`), each in the low half of the lane 0 of a
            /// vector (the other halves are not used).
            fn spread2(Sse2, v: __m128i, high: bool) -> [__m128i; 4] {
                let w = if high { _mm_srli_si128::<8>(v) } else { v };
                [w, _mm_srli_si128::<2>(w), _mm_srli_si128::<4>(w), _mm_srli_si128::<6>(w)]
            }
            /// The low halves of the lanes 1 of eight vectors as `i16`.
            fn gather2(Sse2, y: [__m128i; 8]) -> __m128i {
                let [a, b, c, d, e, f, g, h] = y;
                let lanes = |a, b, c, d| {
                    let v = _mm_unpackhi_epi64(_mm_unpacklo_epi32(a, b), _mm_unpacklo_epi32(c, d));
                    _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(v))
                };
                _mm_packs_epi32(lanes(a, b, c, d), lanes(e, f, g, h))
            }
        }

        /// `Q15` at plain SSE2 (O9; before, the scalar's integer code of the module `sse2_int`,
        /// D3015): the lanes of [`super::wasm`]'s `Q` with SSE2's instructions. The values are
        /// the low halves of the `i32` lanes 0 (A) and 1 (B), the coefficients `[c, 0]`
        /// ([`Lanes::SUB_A`]: `a1` and `a2` subtracted, so every coefficient is an `i16`), a
        /// product is `pmaddwd` (exact in `i32`) sign-extended by `psrad` and `punpckldq`, the
        /// sums are `i64` (`paddq`, `psubq`), `sat16(acc >> 14)` is `psrlq` and `packssdw`. The
        /// second section of a pair runs two steps behind ([`run_pair_lag2`]). The same
        /// integers as the scalar's `i64` code, so the same bits.
        #[derive(Clone, Copy)]
        pub(in super::super) struct Sse2Q(__m128i);

        /// An `i16` coefficient as the lane `[c, 0]`.
        #[inline(always)]
        #[allow(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "an i16"
        )]
        fn coef16(c: i32) -> i32 {
            i32::from(c as i16 as u16)
        }

        impl Lanes for Sse2Q {
            type Tok = Sse2;
            type Acc = __m128i;
            const SHIFT: u32 = 0;
            #[inline(always)]
            fn ab(t: Sse2, a: i32, b: i32) -> Self {
                Sse2Q(val2(t, coef16(a), coef16(b)))
            }
            #[inline(always)]
            fn val(t: Sse2, a: i32, b: i32) -> Self {
                Sse2Q(val2(t, a, b))
            }
            #[inline(always)]
            fn acc(t: Sse2, a: i64) -> __m128i {
                acc2(t, a)
            }
            #[inline(always)]
            fn mla(t: Sse2, acc: __m128i, x: Self, c: Self) -> __m128i {
                add2(t, acc, prod2(t, x.0, c.0))
            }
            const SUB_A: bool = true;
            #[inline(always)]
            fn mls(t: Sse2, acc: __m128i, x: Self, c: Self) -> __m128i {
                sub2(t, acc, prod2(t, x.0, c.0))
            }
            #[inline(always)]
            fn round(t: Sse2, v: __m128i, _lo: Self, _hi: Self) -> Self {
                Sse2Q(round2(t, v))
            }
            /// `[x A, y A, .., ..]` (the lanes 2 and 3 are not used).
            #[inline(always)]
            fn feed(t: Sse2, x: Self, y: Self) -> Self {
                Sse2Q(feed2(t, x.0, y.0))
            }
            #[inline(always)]
            fn first(t: Sse2, a: Self, b: Self) -> Self {
                Sse2Q(first2(t, a.0, b.0))
            }
            #[inline(always)]
            fn first_acc(t: Sse2, a: __m128i, b: __m128i) -> __m128i {
                first_acc2(t, a, b)
            }
            #[inline(always)]
            fn keep(_t: Sse2, v: __m128i) -> __m128i {
                v
            }
            #[inline(always)]
            fn opaque_zero(t: Sse2) -> __m128i {
                core::hint::black_box(acc2(t, 0))
            }
            #[inline(always)]
            fn fence(t: Sse2, v: __m128i, z: __m128i) -> __m128i {
                or2(t, v, z)
            }
            const BY_LANE: bool = true;
        }

        impl Real for Sse2Q {
            #[inline(always)]
            fn one(t: Sse2, x: i16) -> Self {
                Sse2Q(one2(t, i32::from(x)))
            }
            #[inline(always)]
            fn get(t: Sse2, v: Self) -> [i16; 2] {
                narrow(get2(t, v.0))
            }
            #[inline(always)]
            fn load(t: Sse2, x: &[i16; 8], high: bool) -> [Self; 4] {
                spread2(t, to_m128(t, x), high).map(Sse2Q)
            }
            #[inline(always)]
            fn store(t: Sse2, y: [Self; 8]) -> [i16; 8] {
                from_m128(t, gather2(t, y.map(|v| v.0)))
            }
        }

        impl Lanes for __m256i {
            type Tok = Avx2;
            type Acc = __m256i;
            const SHIFT: u32 = 0;
            #[inline(always)]
            fn ab(t: Avx2, a: i32, b: i32) -> Self {
                ab4(t, a, b)
            }
            #[inline(always)]
            fn acc(t: Avx2, a: i64) -> Self {
                acc4(t, a)
            }
            #[inline(always)]
            fn mla(t: Avx2, acc: Self, x: Self, c: Self) -> Self {
                mla4(t, acc, x, c)
            }
            #[inline(always)]
            fn round(t: Avx2, v: Self, lo: Self, hi: Self) -> Self {
                round4(t, v, lo, hi)
            }
            #[inline(always)]
            fn feed(t: Avx2, x: Self, y: Self) -> Self {
                feed4(t, x, y)
            }
            #[inline(always)]
            fn first(t: Avx2, a: Self, b: Self) -> Self {
                first4(t, a, b)
            }
            #[inline(always)]
            fn first_acc(t: Avx2, a: Self, b: Self) -> Self {
                first4(t, a, b)
            }
            #[inline(always)]
            fn keep(t: Avx2, v: Self) -> Self {
                keep4(t, v)
            }
        }

        impl Complex for __m256i {
            #[inline(always)]
            fn one(t: Avx2, x: [i16; 2]) -> Self {
                one4(t, i32::from(x[0]), i32::from(x[1]))
            }
            #[inline(always)]
            fn get(t: Avx2, v: Self) -> [[i16; 2]; 2] {
                let [ra, ia, rb, ib] = narrow(get4(t, v));
                [[ra, ia], [rb, ib]]
            }
            #[inline(always)]
            fn set(t: Avx2, a: [i16; 2], b: [i16; 2]) -> Self {
                let w = i32::from;
                set4(t, w(a[0]), w(a[1]), w(b[0]), w(b[1]))
            }
            #[inline(always)]
            fn load(t: Avx2, x: &[i16; 8]) -> [Self; 4] {
                spread4(t, to_m128(t, x))
            }
            #[inline(always)]
            fn store(t: Avx2, y: [Self; 4]) -> [i16; 8] {
                let [a, b, c, d] = y;
                from_m128(t, store4(t, a, b, c, d))
            }
        }
    }

    /// The lanes of NEON: `int32x2_t` `[A, B]` with `int64x2_t` sums for `Q15`, a pair of
    /// each (`Two`, `re` and `im`) for `CQ15`.
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    pub(super) mod neon {
        use core::arch::aarch64::{
            int16x8_t, int32x2_t, int64x2_t, vcombine_s16, vcombine_s32, vcopy_lane_s32,
            vcopyq_laneq_s64, vdup_laneq_s32, vdup_n_s32, vdupq_n_s64, vget_high_s32,
            vget_lane_s32, vget_low_s16, vget_low_s32, vmlal_lane_s32, vmlal_s32, vmovl_high_s16,
            vmovl_s16, vmovn_s32, vorrq_s64, vqmovn_s64, vset_lane_s32, vshr_n_s32, vuzp1q_s16,
            vuzp2q_s16, vzip1_s32, vzip1q_s32, vzip2_s32, vzip2q_s32,
        };
        use core::arch::asm;

        use fearless_simd::{Neon, i16x8, prelude::*};

        use super::{Complex, Lanes, Real, narrow};

        kernels! {
            fn ab2(Neon, a: i32, b: i32) -> int32x2_t { vset_lane_s32::<1>(b, vdup_n_s32(a)) }
            fn acc2(Neon, a: i64) -> int64x2_t { vdupq_n_s64(a) }
            fn mla2(Neon, acc: int64x2_t, x: int32x2_t, c: int32x2_t) -> int64x2_t {
                vmlal_s32(acc, x, c)
            }
            /// `acc + c x[0]`: `smlal` by element.
            fn mla_lane2(Neon, acc: int64x2_t, c: int32x2_t, x: int32x2_t) -> int64x2_t {
                vmlal_lane_s32::<0>(acc, c, x)
            }
            /// `sat16(acc >> 16)` of the sum scaled by 4: the saturation to 32 bits and the
            /// arithmetic shift by 16.
            fn round2(Neon, v: int64x2_t) -> int32x2_t { vshr_n_s32::<16>(vqmovn_s64(v)) }
            fn feed2(Neon, x: int32x2_t, y: int32x2_t) -> int32x2_t { vzip1_s32(x, y) }
            fn first2(Neon, a: int32x2_t, b: int32x2_t) -> int32x2_t {
                vcopy_lane_s32::<1, 1>(a, b)
            }
            fn first_acc2(Neon, a: int64x2_t, b: int64x2_t) -> int64x2_t {
                vcopyq_laneq_s64::<1, 1>(a, b)
            }
            fn keep2(Neon, v: int64x2_t) -> int64x2_t {
                let mut v = v;
                // SAFETY: an empty block: no instruction, no memory, stack or flags.
                unsafe {
                    asm!(
                        "/* {v:v} */",
                        v = inout(vreg) v,
                        options(pure, nomem, nostack, preserves_flags)
                    );
                };
                v
            }
            fn or2(Neon, a: int64x2_t, b: int64x2_t) -> int64x2_t { vorrq_s64(a, b) }
            fn one2(Neon, x: i32) -> int32x2_t { vdup_n_s32(x) }
            fn get2(Neon, v: int32x2_t) -> [i32; 2] {
                [vget_lane_s32::<0>(v), vget_lane_s32::<1>(v)]
            }
            /// The `i16` 0 to 3 (4 to 7 if `high`) as `i32`, each in the lane A of a vector.
            fn spread2(Neon, v: int16x8_t, high: bool) -> [int32x2_t; 4] {
                let w = if high { vmovl_high_s16(v) } else { vmovl_s16(vget_low_s16(v)) };
                [
                    vget_low_s32(w),
                    vdup_laneq_s32::<1>(w),
                    vget_high_s32(w),
                    vdup_laneq_s32::<3>(w),
                ]
            }
            /// The lanes B of eight vectors as `i16`.
            fn gather2(Neon, y: [int32x2_t; 8]) -> int16x8_t {
                let [a, b, c, d, e, f, g, h] = y;
                let lo = vcombine_s32(vzip2_s32(a, b), vzip2_s32(c, d));
                let hi = vcombine_s32(vzip2_s32(e, f), vzip2_s32(g, h));
                vcombine_s16(vmovn_s32(lo), vmovn_s32(hi))
            }
            /// `[r0, i0, r1, i1, ..]` to `[r0, r1, .., i0, i1, ..]`.
            fn split2(Neon, v: int16x8_t) -> int16x8_t {
                vcombine_s16(vget_low_s16(vuzp1q_s16(v, v)), vget_low_s16(vuzp2q_s16(v, v)))
            }
            /// The lanes B of four pairs of vectors (`re`, `im`) as `[r0, i0, r1, i1, ..]`.
            fn gather2c(Neon, re: [int32x2_t; 4], im: [int32x2_t; 4]) -> int16x8_t {
                let [a, b, c, d] = re;
                let r = vcombine_s32(vzip2_s32(a, b), vzip2_s32(c, d));
                let [a, b, c, d] = im;
                let i = vcombine_s32(vzip2_s32(a, b), vzip2_s32(c, d));
                vcombine_s16(vmovn_s32(vzip1q_s32(r, i)), vmovn_s32(vzip2q_s32(r, i)))
            }
        }

        #[inline(always)]
        fn to_neon(t: Neon, x: &[i16; 8]) -> int16x8_t {
            i16x8::simd_from(t, *x).into()
        }

        #[inline(always)]
        fn from_neon(t: Neon, v: int16x8_t) -> [i16; 8] {
            *i16x8::simd_from(t, v)
        }

        impl Lanes for int32x2_t {
            type Tok = Neon;
            type Acc = int64x2_t;
            const SHIFT: u32 = 2;
            #[inline(always)]
            fn ab(t: Neon, a: i32, b: i32) -> Self {
                ab2(t, a, b)
            }
            #[inline(always)]
            fn acc(t: Neon, a: i64) -> int64x2_t {
                acc2(t, a)
            }
            #[inline(always)]
            fn mla(t: Neon, acc: int64x2_t, x: Self, c: Self) -> int64x2_t {
                mla2(t, acc, x, c)
            }
            #[inline(always)]
            fn round(t: Neon, v: int64x2_t, _lo: Self, _hi: Self) -> Self {
                round2(t, v)
            }
            #[inline(always)]
            fn feed(t: Neon, x: Self, y: Self) -> Self {
                feed2(t, x, y)
            }
            #[inline(always)]
            fn first(t: Neon, a: Self, b: Self) -> Self {
                first2(t, a, b)
            }
            #[inline(always)]
            fn first_acc(t: Neon, a: int64x2_t, b: int64x2_t) -> int64x2_t {
                first_acc2(t, a, b)
            }
            #[inline(always)]
            fn keep(t: Neon, v: int64x2_t) -> int64x2_t {
                keep2(t, v)
            }
            #[inline(always)]
            fn opaque_zero(t: Neon) -> int64x2_t {
                core::hint::black_box(acc2(t, 0))
            }
            #[inline(always)]
            fn fence(t: Neon, v: int64x2_t, z: int64x2_t) -> int64x2_t {
                or2(t, v, z)
            }

            const LAG2_LANE: bool = true;
            const BY_LANE: bool = true;
            #[inline(always)]
            fn mla_a(t: Neon, acc: int64x2_t, c: Self, y: Self) -> int64x2_t {
                mla_lane2(t, acc, c, y)
            }
        }

        impl Real for int32x2_t {
            #[inline(always)]
            fn one(t: Neon, x: i16) -> Self {
                one2(t, i32::from(x))
            }
            #[inline(always)]
            fn get(t: Neon, v: Self) -> [i16; 2] {
                narrow(get2(t, v))
            }
            #[inline(always)]
            fn load(t: Neon, x: &[i16; 8], high: bool) -> [Self; 4] {
                spread2(t, to_neon(t, x), high)
            }
            #[inline(always)]
            fn store(t: Neon, y: [Self; 8]) -> [i16; 8] {
                from_neon(t, gather2(t, y))
            }
        }

        /// `CQ15`: the lanes of `re` and of `im`.
        #[derive(Clone, Copy)]
        pub(in super::super) struct Two(int32x2_t, int32x2_t);

        impl Lanes for Two {
            type Tok = Neon;
            type Acc = (int64x2_t, int64x2_t);
            const SHIFT: u32 = 2;
            #[inline(always)]
            fn ab(t: Neon, a: i32, b: i32) -> Self {
                let v = ab2(t, a, b);
                Two(v, v)
            }
            #[inline(always)]
            fn acc(t: Neon, a: i64) -> Self::Acc {
                let v = acc2(t, a);
                (v, v)
            }
            #[inline(always)]
            fn mla(t: Neon, acc: Self::Acc, x: Self, c: Self) -> Self::Acc {
                (mla2(t, acc.0, x.0, c.0), mla2(t, acc.1, x.1, c.1))
            }
            #[inline(always)]
            fn round(t: Neon, v: Self::Acc, _lo: Self, _hi: Self) -> Self {
                Two(round2(t, v.0), round2(t, v.1))
            }
            #[inline(always)]
            fn feed(t: Neon, x: Self, y: Self) -> Self {
                Two(feed2(t, x.0, y.0), feed2(t, x.1, y.1))
            }
            #[inline(always)]
            fn first(t: Neon, a: Self, b: Self) -> Self {
                Two(first2(t, a.0, b.0), first2(t, a.1, b.1))
            }
            #[inline(always)]
            fn first_acc(t: Neon, a: Self::Acc, b: Self::Acc) -> Self::Acc {
                (first_acc2(t, a.0, b.0), first_acc2(t, a.1, b.1))
            }
            #[inline(always)]
            fn keep(t: Neon, v: Self::Acc) -> Self::Acc {
                (keep2(t, v.0), keep2(t, v.1))
            }
        }

        impl Complex for Two {
            #[inline(always)]
            fn one(t: Neon, x: [i16; 2]) -> Self {
                Two(one2(t, i32::from(x[0])), one2(t, i32::from(x[1])))
            }
            #[inline(always)]
            fn get(t: Neon, v: Self) -> [[i16; 2]; 2] {
                let ([ra, rb], [ia, ib]) = (narrow(get2(t, v.0)), narrow(get2(t, v.1)));
                [[ra, ia], [rb, ib]]
            }
            #[inline(always)]
            fn set(t: Neon, a: [i16; 2], b: [i16; 2]) -> Self {
                let w = |a: i16, b: i16| ab2(t, i32::from(a), i32::from(b));
                Two(w(a[0], b[0]), w(a[1], b[1]))
            }
            #[inline(always)]
            fn load(t: Neon, x: &[i16; 8]) -> [Self; 4] {
                let v = split2(t, to_neon(t, x));
                let ([r0, r1, r2, r3], [i0, i1, i2, i3]) =
                    (spread2(t, v, false), spread2(t, v, true));
                [Two(r0, i0), Two(r1, i1), Two(r2, i2), Two(r3, i3)]
            }
            #[inline(always)]
            fn store(t: Neon, y: [Self; 4]) -> [i16; 8] {
                let [a, b, c, d] = y;
                from_neon(t, gather2c(t, [a.0, b.0, c.0, d.0], [a.1, b.1, c.1, d.1]))
            }
        }
    }

    /// The lanes of SIMD128 (O7, D3533): the integer arithmetic of the scalar, as on x86 from
    /// SSE4.1, in place of the `f64` lanes (whose chain from one output to the next, a product,
    /// two sums, `floor`, `min` and `max` in `f64`, was more than twice that of the scalar's
    /// `i64` code). The sums are `i64x2`, `[A, B]` (`Q15`, the type `Q`) or one of `re` and one
    /// of `im` (`CQ15`, `C`); the inputs, outputs and coefficients are `i32` lanes, `[A, B, ..,
    /// ..]` for `Q15` and `[re A, re B, im A, im B]` for `CQ15`, each holding two 16-bit halves:
    /// a value `v` as `[v, v]`, a coefficient `c` (from -32768 to 32768, `-a1` and `-a2` of
    /// `a = -2.0` included) as `[c - h, h]` with `h = c >> 1`. A product is then one
    /// `i32x4.dot_i16x8_s`, `v (c - h) + v h = v c`, exact in `i32` (at most 2^30 in magnitude),
    /// widened to 64 bits. LLVM keeps the dot product as it is, while the 64-bit `extmul` it
    /// turns into a sign extension and an `i64x2.mul`, which Cranelift emulates with three
    /// `pmuludq`. `sat16(acc >> 14)` is the logical shift of the 64-bit lanes (the sum shifted is
    /// below 2^20 in magnitude, so the low 32 bits of the logical and of the arithmetic shift are
    /// the same), the saturating narrowing to 16 bits and a shift and two logical operations
    /// that write each output into both halves of its lane. The blocks take the input of the
    /// second section by element ([`Lanes::BY_LANE`]): a broadcast of the lanes A instead of the
    /// two-source shuffle of [`Lanes::feed`]. Every value is that of the scalar's `i64`
    /// arithmetic, bit for bit.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub(super) mod wasm {
        use core::arch::wasm32::{
            i8x16_shuffle, i16x8_narrow_i32x4, i16x8_splat, i32x4, i32x4_dot_i16x8,
            i32x4_extract_lane, i32x4_shl, i32x4_shuffle, i32x4_splat, i64x2_add,
            i64x2_extend_high_i32x4, i64x2_extend_low_i32x4, i64x2_shuffle, i64x2_splat, i64x2_sub,
            u64x2_shr, v128, v128_and, v128_or,
        };

        use fearless_simd::{WasmSimd128, i16x8, prelude::*};

        use super::{Complex, Lanes, Real, narrow};

        /// `i8x16.shuffle` of `a` and `b` with the 16 byte indices as a list.
        macro_rules! bytes {
            ($a:expr, $b:expr; $($i:literal)*) => {
                i8x16_shuffle::<$($i),*>($a, $b)
            };
        }

        /// A value as the lane `[v, v]`.
        #[inline(always)]
        #[allow(clippy::cast_sign_loss, reason = "the bits of the value")]
        fn val(v: i32) -> i32 {
            (v << 16) | i32::from(v as u16)
        }

        /// A coefficient (-32768 to 32768) as the lane `[c - h, h]`, `h = c >> 1`.
        #[inline(always)]
        #[allow(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "both halves are within i16"
        )]
        fn coef(c: i32) -> i32 {
            let h = c >> 1;
            (h << 16) | i32::from((c - h) as i16 as u16)
        }

        /// An `i16` coefficient as the lane `[c, 0]`: the dot product with a lane `[v, w]` is
        /// `v c` whatever `w` (the `Q15` lanes, [`Lanes::SUB_A`]).
        #[inline(always)]
        #[allow(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "an i16"
        )]
        fn coef16(c: i32) -> i32 {
            i32::from(c as i16 as u16)
        }

        /// The low halves of the `i32` lanes (the values), as `i32`.
        #[inline(always)]
        fn get4(v: v128) -> [i32; 4] {
            [
                i32x4_extract_lane::<0>(v),
                i32x4_extract_lane::<1>(v),
                i32x4_extract_lane::<2>(v),
                i32x4_extract_lane::<3>(v),
            ]
        }

        /// `sat16(a >> 14)` and `sat16(b >> 14)` of the 64-bit lanes as the values `[a0, a1, b0,
        /// b1]` (for `a = b`: `[a0, a1, a0, a1]`).
        #[inline(always)]
        fn shifted(a: v128, b: v128) -> v128 {
            let p = i16x8_narrow_i32x4(u64x2_shr(a, 14), u64x2_shr(b, 14));
            // The 16-bit elements 0, 2, 4 and 6 (the low halves of the lanes), each into both
            // halves of its lane. With shifts and logical operations, not a shuffle: LLVM merges
            // shuffles into two-source byte shuffles, which Cranelift compiles to two `pshufb`
            // and a `por` in the chain.
            v128_or(i32x4_shl(p, 16), v128_and(p, i32x4_splat(0xffff)))
        }

        #[inline(always)]
        fn to_v128(t: WasmSimd128, x: &[i16; 8]) -> v128 {
            i16x8::simd_from(t, *x).into()
        }

        #[inline(always)]
        fn from_v128(t: WasmSimd128, v: v128) -> [i16; 8] {
            *i16x8::simd_from(t, v)
        }

        /// The low halves of the lanes of `a` and `b` as eight `i16`.
        #[inline(always)]
        fn low_halves(a: v128, b: v128) -> v128 {
            bytes!(a, b; 0 1 4 5 8 9 12 13 16 17 20 21 24 25 28 29)
        }

        /// `Q15`: `[A, B, .., ..]`.
        #[derive(Clone, Copy)]
        pub(in super::super) struct Q(v128);

        impl Lanes for Q {
            type Tok = WasmSimd128;
            type Acc = v128;
            const SHIFT: u32 = 0;
            #[inline(always)]
            fn ab(_t: WasmSimd128, a: i32, b: i32) -> Self {
                Q(i32x4(coef16(a), coef16(b), coef16(a), coef16(b)))
            }
            #[inline(always)]
            fn val(_t: WasmSimd128, a: i32, b: i32) -> Self {
                Q(i32x4(val(a), val(b), val(a), val(b)))
            }
            #[inline(always)]
            fn acc(_t: WasmSimd128, a: i64) -> v128 {
                i64x2_splat(a)
            }
            #[inline(always)]
            fn mla(_t: WasmSimd128, acc: v128, x: Self, c: Self) -> v128 {
                i64x2_add(acc, i64x2_extend_low_i32x4(i32x4_dot_i16x8(x.0, c.0)))
            }
            #[inline(always)]
            fn opaque_zero(_t: WasmSimd128) -> v128 {
                core::hint::black_box(i64x2_splat(0))
            }
            #[inline(always)]
            fn fence(_t: WasmSimd128, v: v128, z: v128) -> v128 {
                v128_or(v, z)
            }
            const SUB_A: bool = true;
            #[inline(always)]
            fn mls(_t: WasmSimd128, acc: v128, x: Self, c: Self) -> v128 {
                i64x2_sub(acc, i64x2_extend_low_i32x4(i32x4_dot_i16x8(x.0, c.0)))
            }
            /// `sat16(v >> 14)` in the low half of each lane, the high half not used (the
            /// coefficients have a zero high half): the logical shift and the saturating
            /// narrowing only, without the copy into both halves of [`shifted`].
            #[inline(always)]
            fn round(_t: WasmSimd128, v: v128, _lo: Self, _hi: Self) -> Self {
                let p = u64x2_shr(v, 14);
                Q(i16x8_narrow_i32x4(p, p))
            }
            #[inline(always)]
            /// `[x A, y A, .., ..]`: the lanes 2 and 3 are not used (the sums take the lanes 0
            /// and 1 of the products), so the interleave of the low lanes (`punpckldq`), one
            /// instruction in Cranelift's code instead of two `pshufb` and a `por`.
            fn feed(_t: WasmSimd128, x: Self, y: Self) -> Self {
                Q(i32x4_shuffle::<0, 4, 1, 5>(x.0, y.0))
            }
            #[inline(always)]
            fn first(_t: WasmSimd128, a: Self, b: Self) -> Self {
                Q(i32x4_shuffle::<0, 5, 2, 7>(a.0, b.0))
            }
            #[inline(always)]
            fn first_acc(_t: WasmSimd128, a: v128, b: v128) -> v128 {
                i64x2_shuffle::<0, 3>(a, b)
            }
            #[inline(always)]
            fn keep(_t: WasmSimd128, v: v128) -> v128 {
                v
            }
            const BY_LANE: bool = true;
            /// The output of the lane A in every lane (one single-source shuffle, `pshufd`),
            /// times `c`: the input of the lane B reaches the product without the two-source
            /// shuffle of [`Lanes::feed`], which Cranelift compiles to two `pshufb` and a `por`
            /// in the chain.
            #[inline(always)]
            fn mla_a(t: WasmSimd128, acc: v128, c: Self, y: Self) -> v128 {
                Self::mla(t, acc, Q(i32x4_shuffle::<0, 0, 0, 0>(y.0, y.0)), c)
            }
        }

        impl Real for Q {
            #[inline(always)]
            fn one(_t: WasmSimd128, x: i16) -> Self {
                Q(i32x4_splat(val(i32::from(x))))
            }
            #[inline(always)]
            fn get(_t: WasmSimd128, v: Self) -> [i16; 2] {
                let [a, b, _, _] = get4(v.0);
                narrow([a, b])
            }
            /// The inputs `k` (`4 + k` if `high`) each in both halves of every lane of the
            /// vector `k`: one `v128.load16_splat` each, which LLVM does not merge with the
            /// shuffle of [`Lanes::feed`] into a shuffle of two sources.
            #[inline(always)]
            fn load(_t: WasmSimd128, x: &[i16; 8], high: bool) -> [Self; 4] {
                let o = if high { 4 } else { 0 };
                let at = |k: usize| {
                    let v = x.get(o + k).copied().unwrap_or(0);
                    Q(i16x8_splat(v))
                };
                [at(0), at(1), at(2), at(3)]
            }
            #[inline(always)]
            fn store(t: WasmSimd128, y: [Self; 8]) -> [i16; 8] {
                let [a, b, c, d, e, f, g, h] = y.map(|v| v.0);
                let lanes_b = |a, b, c, d| {
                    i32x4_shuffle::<0, 1, 4, 5>(
                        i32x4_shuffle::<1, 5, 1, 5>(a, b),
                        i32x4_shuffle::<1, 5, 1, 5>(c, d),
                    )
                };
                from_v128(t, low_halves(lanes_b(a, b, c, d), lanes_b(e, f, g, h)))
            }
        }

        /// `CQ15`: `[re A, re B, im A, im B]`, the sums of `re` and of `im`.
        #[derive(Clone, Copy)]
        pub(in super::super) struct C(v128);

        impl Lanes for C {
            type Tok = WasmSimd128;
            type Acc = (v128, v128);
            const SHIFT: u32 = 0;
            #[inline(always)]
            fn ab(_t: WasmSimd128, a: i32, b: i32) -> Self {
                C(i32x4(coef(a), coef(b), coef(a), coef(b)))
            }
            #[inline(always)]
            fn val(_t: WasmSimd128, a: i32, b: i32) -> Self {
                C(i32x4(val(a), val(b), val(a), val(b)))
            }
            #[inline(always)]
            fn acc(_t: WasmSimd128, a: i64) -> (v128, v128) {
                (i64x2_splat(a), i64x2_splat(a))
            }
            #[inline(always)]
            fn mla(_t: WasmSimd128, acc: (v128, v128), x: Self, c: Self) -> (v128, v128) {
                let p = i32x4_dot_i16x8(x.0, c.0);
                (
                    i64x2_add(acc.0, i64x2_extend_low_i32x4(p)),
                    i64x2_add(acc.1, i64x2_extend_high_i32x4(p)),
                )
            }
            #[inline(always)]
            fn round(_t: WasmSimd128, v: (v128, v128), _lo: Self, _hi: Self) -> Self {
                C(shifted(v.0, v.1))
            }
            #[inline(always)]
            fn feed(_t: WasmSimd128, x: Self, y: Self) -> Self {
                C(i32x4_shuffle::<0, 4, 2, 6>(x.0, y.0))
            }
            #[inline(always)]
            fn first(_t: WasmSimd128, a: Self, b: Self) -> Self {
                C(i32x4_shuffle::<0, 5, 2, 7>(a.0, b.0))
            }
            #[inline(always)]
            fn first_acc(_t: WasmSimd128, a: (v128, v128), b: (v128, v128)) -> (v128, v128) {
                (
                    i64x2_shuffle::<0, 3>(a.0, b.0),
                    i64x2_shuffle::<0, 3>(a.1, b.1),
                )
            }
            #[inline(always)]
            fn keep(_t: WasmSimd128, v: (v128, v128)) -> (v128, v128) {
                v
            }
            const BY_LANE: bool = true;
            /// `re A` and `im A` in the lanes of `re` and of `im`, as [`Q`].
            #[inline(always)]
            fn mla_a(t: WasmSimd128, acc: (v128, v128), c: Self, y: Self) -> (v128, v128) {
                Self::mla(t, acc, C(i32x4_shuffle::<0, 0, 2, 2>(y.0, y.0)), c)
            }
        }

        impl Complex for C {
            #[inline(always)]
            fn one(_t: WasmSimd128, x: [i16; 2]) -> Self {
                let [re, im] = x.map(|v| val(i32::from(v)));
                C(i32x4(re, re, im, im))
            }
            #[inline(always)]
            fn get(_t: WasmSimd128, v: Self) -> [[i16; 2]; 2] {
                let [ra, rb, ia, ib] = narrow(get4(v.0));
                [[ra, ia], [rb, ib]]
            }
            #[inline(always)]
            fn set(_t: WasmSimd128, a: [i16; 2], b: [i16; 2]) -> Self {
                let w = |v: i16| val(i32::from(v));
                C(i32x4(w(a[0]), w(b[0]), w(a[1]), w(b[1])))
            }
            /// Four samples `[r0, i0, r1, i1, ..]`: `rk` and `ik` in both halves of the lanes
            /// of `re` and of `im` of the vector `k`.
            #[inline(always)]
            fn load(t: WasmSimd128, x: &[i16; 8]) -> [Self; 4] {
                let v = to_v128(t, x);
                [
                    C(bytes!(v, v; 0 1 0 1 0 1 0 1 2 3 2 3 2 3 2 3)),
                    C(bytes!(v, v; 4 5 4 5 4 5 4 5 6 7 6 7 6 7 6 7)),
                    C(bytes!(v, v; 8 9 8 9 8 9 8 9 10 11 10 11 10 11 10 11)),
                    C(bytes!(v, v; 12 13 12 13 12 13 12 13 14 15 14 15 14 15 14 15)),
                ]
            }
            /// The lanes B (1 and 3) of four vectors as the samples `[r0, i0, r1, i1, ..]`.
            #[inline(always)]
            fn store(t: WasmSimd128, y: [Self; 4]) -> [i16; 8] {
                let [a, b, c, d] = y.map(|v| v.0);
                let ab = i32x4_shuffle::<1, 3, 5, 7>(a, b);
                let cd = i32x4_shuffle::<1, 3, 5, 7>(c, d);
                from_v128(t, low_halves(ab, cd))
            }
        }
    }
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    //! The integer paths of every x86 level the host has, each against the scalar: the facade
    //! tests reach only the path of the host's own level (not `Two` of SSE4.2 on an AVX2 host).

    extern crate std;

    use std::vec;
    use std::vec::Vec;

    use core::arch::x86_64::{__m128i, __m256i};
    use sdrk_core::kernels::biquad::{Biquad, BiquadReal, BiquadRealState, BiquadState};
    use sdrk_core::{CQ15, Q15};
    use sdrk_kernels_scalar::Scalar;

    use super::int;

    /// A small linear congruential generator.
    fn next(s: &mut u32) -> i16 {
        *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*s >> 16) as i16
    }

    /// Cascades of one to five sections: the extremes of Q2.14 (`a = -2.0`, raw -32768, whose
    /// negation needs 17 bits), a stable low-pass and random (unstable, saturating) sections.
    fn cascades(seed: &mut u32) -> Vec<Vec<[i16; 5]>> {
        let edge = [i16::MIN, i16::MAX, 0, 1, -1];
        let mut out = vec![
            vec![[i16::MIN; 5]; 2],
            vec![[i16::MAX; 5]; 2],
            vec![[i16::MIN, i16::MAX, i16::MIN, i16::MIN, i16::MAX]; 3],
            vec![
                [1277, 2554, 1277, -21642, 10367],
                [1014, 2028, 1014, -17180, 4852],
            ],
        ];
        for n in 1..=5 {
            out.push((0..n).map(|_| [(); 5].map(|()| next(seed))).collect());
            out.push(
                (0..n)
                    .map(|_| [(); 5].map(|()| edge[usize::from(next(seed).unsigned_abs()) % 5]))
                    .collect(),
            );
        }
        out
    }

    /// The input: the extremes, silence and random values.
    fn input(seed: &mut u32, n: usize) -> Vec<i16> {
        (0..n)
            .map(|i| match i % 7 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => 0,
                _ => next(seed),
            })
            .collect()
    }

    /// The calls of a run: lengths around the block of sixteen steps and the vector tails.
    const CALLS: [usize; 9] = [0, 1, 2, 3, 15, 16, 17, 33, 300];

    fn check_q15<L: int::Real>(t: L::Tok, coefs: &[[i16; 5]], x: &[i16]) {
        let n = coefs.len();
        let mut sw =
            BiquadRealState::<Q15, _, _>::new(coefs.to_vec(), vec![Q15(0); 4 * n]).unwrap();
        let mut hist = vec![0i16; 4 * n];
        let mut at = 0;
        for len in CALLS {
            let x = &x[at..at + len];
            at += len;
            let xq: Vec<Q15> = x.iter().map(|&v| Q15(v)).collect();
            let mut want = vec![Q15(0); len];
            Scalar.biquad_real(&mut sw, &xq, &mut want).unwrap();
            let mut got = vec![0i16; len];
            int::cascade_q15::<L>(t, coefs, &mut hist, x, &mut got);
            let want: Vec<i16> = want.iter().map(|v| v.0).collect();
            assert_eq!(want, got, "{coefs:?} len {len}");
            let wh: Vec<i16> = sw.history().iter().map(|v| v.0).collect();
            assert_eq!(wh, hist, "{coefs:?} len {len}");
        }
    }

    fn check_cq15<L: int::Complex>(t: L::Tok, coefs: &[[i16; 5]], x: &[i16]) {
        let n = coefs.len();
        let mut sw =
            BiquadState::<CQ15, _, _>::new(coefs.to_vec(), vec![CQ15::default(); 4 * n]).unwrap();
        let mut hist = vec![[0i16; 2]; 4 * n];
        let mut at = 0;
        for len in CALLS {
            let x: Vec<[i16; 2]> = x[at..at + 2 * len]
                .chunks_exact(2)
                .map(|c| [c[0], c[1]])
                .collect();
            at += 2 * len;
            let xq: Vec<CQ15> = x
                .iter()
                .map(|&[re, im]| CQ15 {
                    re: Q15(re),
                    im: Q15(im),
                })
                .collect();
            let mut want = vec![CQ15::default(); len];
            Scalar.biquad(&mut sw, &xq, &mut want).unwrap();
            let mut got = vec![[0i16; 2]; len];
            int::cascade_cq15::<L>(t, coefs, &mut hist, &x, &mut got);
            let want: Vec<[i16; 2]> = want.iter().map(|v| [v.re.0, v.im.0]).collect();
            assert_eq!(want, got, "{coefs:?} len {len}");
            let wh: Vec<[i16; 2]> = sw.history().iter().map(|v| [v.re.0, v.im.0]).collect();
            assert_eq!(wh, hist, "{coefs:?} len {len}");
        }
    }

    #[test]
    fn the_integer_lanes_of_every_x86_level_give_the_bits_of_the_scalar() {
        let level = crate::level::current();
        let mut seed = 0x1357_9bdf;
        let total: usize = CALLS.iter().sum();
        for coefs in cascades(&mut seed) {
            let x = input(&mut seed, 2 * total);
            if let Some(t) = level.as_sse4_2() {
                check_q15::<__m128i>(t, &coefs, &x);
                check_q15::<int::x86::Sse>(t, &coefs, &x);
                check_cq15::<int::x86::Two>(t, &coefs, &x);
            }
            if let Some(t) = level.as_avx2() {
                check_cq15::<__m256i>(t, &coefs, &x);
            }
        }
    }

    #[test]
    fn the_sse2_integer_code_gives_the_bits_of_the_scalar() {
        // D3015: the explicit path of plain SSE2, on every x86-64 host (it needs no feature),
        // over the calls of a run, the history included.
        let mut seed = 0x2468_ace1;
        let total: usize = CALLS.iter().sum();
        for coefs in cascades(&mut seed) {
            let x = input(&mut seed, 2 * total);
            let n = coefs.len();
            let mut sr =
                BiquadRealState::<Q15, _, _>::new(coefs.clone(), vec![Q15(0); 4 * n]).unwrap();
            let mut sc =
                BiquadState::<CQ15, _, _>::new(coefs.clone(), vec![CQ15::default(); 4 * n])
                    .unwrap();
            let (mut hr, mut hc) = (vec![Q15(0); 4 * n], vec![CQ15::default(); 4 * n]);
            let mut at = 0;
            for len in CALLS {
                let xr = &x[at..at + len];
                let xc: Vec<[i16; 2]> = x[at..at + 2 * len]
                    .chunks_exact(2)
                    .map(|c| [c[0], c[1]])
                    .collect();
                at += 2 * len;
                let xrq: Vec<Q15> = xr.iter().map(|&v| Q15(v)).collect();
                let xcq: Vec<CQ15> = xc
                    .iter()
                    .map(|&[re, im]| CQ15 {
                        re: Q15(re),
                        im: Q15(im),
                    })
                    .collect();
                let (mut wr, mut wc) = (vec![Q15(0); len], vec![CQ15::default(); len]);
                Scalar.biquad_real(&mut sr, &xrq, &mut wr).unwrap();
                Scalar.biquad(&mut sc, &xcq, &mut wc).unwrap();
                let (mut gr, mut gc) = (vec![Q15(0); len], vec![CQ15::default(); len]);
                super::sse2_int::cascade_q15(&coefs, &mut hr, &xrq, &mut gr).unwrap();
                super::sse2_int::cascade_q15(&coefs, &mut hc, &xcq, &mut gc).unwrap();
                assert_eq!(wr, gr, "{coefs:?} len {len}");
                assert_eq!(wc, gc, "{coefs:?} len {len}");
                assert_eq!(sr.history(), &hr[..], "{coefs:?} len {len}");
                assert_eq!(sc.history(), &hc[..], "{coefs:?} len {len}");
            }
        }
    }
}
