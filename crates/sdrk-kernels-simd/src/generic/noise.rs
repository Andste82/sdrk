//! `gauss_noise`, bit-exact with the scalar (the contract of the kernel is bit-exact,
//! `docs/kernels/gauss_noise.md`).
//!
//! Every lane runs the integer formula of the contract, so the bits follow from the arithmetic:
//!
//! 1. **Lane-parallel PCG32.** Lane `i` of a block of `L` lanes starts at the scalar state
//!    stepped `i` times, and every lane moves with the jump of `L` draws
//!    ([`Pcg32::jump`]), so lane `i` of block `b` holds draw `b · L + i`. The draw is the
//!    output function of the old state ([`sdrk_core::kernels::noise::pcg32_output`]): the
//!    xorshift on the 64-bit lanes and a rotation of 32-bit lanes (variable shifts, `vprorvd`,
//!    or a product with `2^(31 - rot)` where the level has no variable shift). At the end of
//!    the call the scalar generator advances by the draws of the vector part
//!    ([`Pcg32::advance`]) and the remainder shorter than one block runs the scalar
//!    [`normal_q17`].
//! 2. **The inverse CDF.** The octave `L`, the segment `sub` and the fraction `frac` of the
//!    odd `x = 2r + 1` come from `clz` and a variable shift where the level has them (AVX-512,
//!    NEON). Elsewhere they come from the bits of the exact `f64` value `x / 2 = v + 0.5`
//!    (`v = r & 0x7FFF_FFFF`, converted with `cvtdq2pd`): its high word is
//!    `sign | (1022 + L) << 20 | sub << 15 | frac`, so `(hi >> 15) & 0xFFFF` is the table index
//!    plus 32704 and `hi & 0x7FFF` the fraction. The table entry is gathered (AVX2, AVX-512) or
//!    loaded per lane, the interpolation is the rounding Q15 product of the contract
//!    (`pmulhrsw`, `vqrdmulh`, `q15mulr`; `pmaddwd` with the rounding constant on SSE2) and the
//!    sign is applied branch-free.
//! 3. **The output.** `f32`: `(zq as f32) · s17`, one conversion and one multiplication, no
//!    fused multiply-add. `Q15`: `floor((zq · ms + 2^(sh-1)) / 2^sh)` exactly, with a signed
//!    64-bit product and an arithmetic shift where the level has them (AVX-512, NEON), else
//!    (and at SIMD128, where Cranelift emulates the arithmetic shift) as
//!    `((zq + 2^20) · ms + k1) >> sh - k2` with unsigned products (see [`Q15Shift`]); the
//!    saturating pack to 16 bits is the clamp of the contract.
//!
//! A complex buffer is the real kernel on its `2n` values in draw order, as in the scalar.
//! `sigma` counting as 0 fills `+0.0` (or 0) and jumps the generator, as the scalar does.
// The helpers of the level paths are unused on a target without one (wasm32 without
// `simd128`, where the scalar loop of `fill_f32` and `fill_q15` runs).
#![cfg_attr(
    not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code)
)]

use fearless_simd::Simd as SimdToken;
use sdrk_core::kernels::noise::{
    GaussNoise, GaussNoiseState, GaussScale, PCG32_MULT, Pcg32, normal_q17,
};
use sdrk_core::{C32, CQ15, Q15, Result, Sample};

use crate::Simd;
use crate::level::dispatch_fn;

/// The states of `L` consecutive draws and the jump `s -> a · s + c` of `L` draws.
#[derive(Clone, Copy)]
pub(crate) struct Lanes<const L: usize> {
    pub(crate) s: [u64; L],
    pub(crate) a: u64,
    pub(crate) c: u64,
}

impl<const L: usize> Lanes<L> {
    #[inline(always)]
    fn new(rng: &Pcg32) -> Self {
        let inc = rng.increment();
        let mut s = [0; L];
        let mut x = rng.state();
        for v in &mut s {
            *v = x;
            x = x.wrapping_mul(PCG32_MULT).wrapping_add(inc);
        }
        let (a, c) = rng.jump(L as u64);
        Self { s, a, c }
    }
}

/// The exact `Q15` output with unsigned 64-bit products, for the levels without a signed
/// 64-bit product or a native arithmetic 64-bit shift.
///
/// `|zq| < 2^20`, `ms < 2^24` and `21 ≤ sh ≤ 44`, so `zq · ms + half + 2^44` lies in
/// `(0, 2^45 + 2^43]` and `2^44` is a multiple of `2^sh`:
/// `floor((zq · ms + half) / 2^sh) = ((zq + 2^20) · ms + k1) >> sh − k2` with
/// `k1 = half + 2^44 − 2^20 · ms` and `k2 = 2^(44 − sh)`. The result lies within
/// `[-2^23 - 1, 2^23]`, so the signed saturating pack to 16 bits is the clamp of the contract.
#[derive(Clone, Copy)]
// `half` is read by the x86 paths only.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct Q15Shift {
    pub(crate) ms: u32,
    pub(crate) sh: u32,
    pub(crate) half: u64,
    pub(crate) k1: u64,
    pub(crate) k2: i32,
}

impl Q15Shift {
    #[inline(always)]
    pub(crate) fn new(scale: GaussScale) -> Self {
        let (ms, sh) = (scale.ms(), scale.sh());
        let half = 1_u64 << (sh - 1);
        Self {
            ms,
            sh,
            half,
            k1: half + (1_u64 << 44) - (u64::from(ms) << 20),
            k2: 1_i32 << (44 - sh),
        }
    }
}

/// Fills `out` from the generator: the whole blocks of `W` values (`W` a multiple of `L`) with
/// `body`, which receives the lane states of the first block, then the scalar generator jumps
/// over the draws of the blocks and the remainder runs `scalar` on the next draws.
#[inline(always)]
pub(crate) fn drive<V, const L: usize, const W: usize>(
    rng: &mut Pcg32,
    out: &mut [V],
    scalar: impl Fn(u32) -> V,
    body: impl FnOnce(&Lanes<L>, &mut [V]),
) {
    let whole = out.len() - out.len() % W;
    let (head, tail) = out.split_at_mut(whole);
    if !head.is_empty() {
        body(&Lanes::<L>::new(rng), head);
        rng.advance(whole as u64);
    }
    for o in tail {
        *o = scalar(rng.next_u32());
    }
}

/// Runs `emit` on every chunk of `C` values of `body` with the results of its `K` blocks, in
/// block order, software-pipelined two blocks deep: `prepare` (the draws of the next block, the
/// generator step and the index arithmetic) runs two blocks ahead of `finish` (the table
/// lookups, the interpolation and the sign), so the long dependency chain of one block
/// overlaps with the next two blocks instead of filling the reorder window. The two extra
/// `prepare` at the end only compute. `C` is `K` times the values of a block.
#[inline(always)]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) fn pipeline<P: Copy, Z, V, const C: usize, const K: usize>(
    body: &mut [V],
    mut prepare: impl FnMut() -> P,
    mut finish: impl FnMut(P) -> Z,
    mut emit: impl FnMut([Z; K], &mut [V]),
) {
    let mut cur = prepare();
    let mut next = prepare();
    for chunk in body.chunks_exact_mut(C) {
        let z = core::array::from_fn(|_| {
            let after = prepare();
            let z = finish(cur);
            cur = next;
            next = after;
            z
        });
        emit(z, chunk);
    }
}

/// [`pipeline`] without the pipelining: every block is prepared and finished in order. The
/// `Q15` paths of AVX2 and AVX-512 use it, where the pipelined form was slower on the
/// counter-model (`alderlake` 4.04 against 3.09, `sapphirerapids` 3.67 against 1.86 cycles per
/// sample) and not faster on the reference model.
#[inline(always)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn in_order<P, Z, V, const C: usize, const K: usize>(
    body: &mut [V],
    mut prepare: impl FnMut() -> P,
    mut finish: impl FnMut(P) -> Z,
    mut emit: impl FnMut([Z; K], &mut [V]),
) {
    for chunk in body.chunks_exact_mut(C) {
        emit(core::array::from_fn(|_| finish(prepare())), chunk);
    }
}

/// The `f32` values of the draws, at the level of `simd`.
#[inline(always)]
fn fill_f32<S: SimdToken>(simd: S, rng: &mut Pcg32, scale: GaussScale, out: &mut [f32]) {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::noise::f32_avx512(t, rng, scale, out);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::noise::f32_avx2(t, rng, scale, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::noise::f32_sse4_2(t, rng, scale, out);
        }
        if let Some(t) = level.as_sse2() {
            return crate::x86::noise::f32_sse2(t, rng, scale, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::noise::f32_neon(t, rng, scale, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::noise::f32_simd128(t, rng, scale, out);
    }
    let _ = level;
    for o in out {
        *o = scale.f32_value(normal_q17(rng.next_u32()));
    }
}

/// The `Q15` values of the draws, at the level of `simd`.
#[inline(always)]
fn fill_q15<S: SimdToken>(simd: S, rng: &mut Pcg32, scale: GaussScale, out: &mut [i16]) {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::noise::q15_avx512(t, rng, scale, out);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::noise::q15_avx2(t, rng, scale, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::noise::q15_sse4_2(t, rng, scale, out);
        }
        if let Some(t) = level.as_sse2() {
            return crate::x86::noise::q15_sse2(t, rng, scale, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::noise::q15_neon(t, rng, scale, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return crate::wasm32::noise::q15_simd128(t, rng, scale, out);
    }
    let _ = level;
    for o in out {
        *o = scale.q15_value(normal_q17(rng.next_u32())).0;
    }
}

// The entries, one function per level (see `dispatch_fn!`).
dispatch_fn!(fn run_f32(rng: &mut Pcg32, scale: GaussScale, out: &mut [f32]) => fill_f32);
dispatch_fn!(fn run_q15(rng: &mut Pcg32, scale: GaussScale, out: &mut [i16]) => fill_q15);

/// One call over the real values `values` of an output of `len` samples of `T`: the rules of
/// the state, the zeros of a zero scale (the generator jumps over the draws), else `run`.
#[inline(always)]
fn call<T: Sample, V: Copy + Default>(
    state: &mut GaussNoiseState,
    len: usize,
    values: &mut [V],
    run: fn(&mut Pcg32, GaussScale, &mut [V]),
) -> Result<()> {
    let Some((rng, scale)) = state.begin(T::TYPE, len)? else {
        return Ok(());
    };
    if scale.is_zero() {
        // `V::default()` is `+0.0` or 0.
        values.fill(V::default());
        rng.advance(values.len() as u64);
        return Ok(());
    }
    run(rng, scale, values);
    Ok(())
}

impl GaussNoise<f32> for Simd {
    fn gauss_noise(&self, state: &mut GaussNoiseState, output: &mut [f32]) -> Result<()> {
        call::<f32, f32>(state, output.len(), output, run_f32)
    }
}

impl GaussNoise<Q15> for Simd {
    fn gauss_noise(&self, state: &mut GaussNoiseState, output: &mut [Q15]) -> Result<()> {
        let len = output.len();
        call::<Q15, i16>(state, len, bytemuck::cast_slice_mut(output), run_q15)
    }
}

impl GaussNoise<C32> for Simd {
    fn gauss_noise(&self, state: &mut GaussNoiseState, output: &mut [C32]) -> Result<()> {
        let len = output.len();
        call::<C32, f32>(state, len, bytemuck::cast_slice_mut(output), run_f32)
    }
}

impl GaussNoise<CQ15> for Simd {
    fn gauss_noise(&self, state: &mut GaussNoiseState, output: &mut [CQ15]) -> Result<()> {
        let len = output.len();
        call::<CQ15, i16>(state, len, bytemuck::cast_slice_mut(output), run_q15)
    }
}

/// The table entry of the index `i` (masked into the table, so the lookup never fails).
#[inline(always)]
pub(crate) fn entry(i: u32) -> u32 {
    let t = sdrk_core::kernels::noise::gauss_icdf_table();
    t.get((i & 1023) as usize).copied().unwrap_or(0)
}
