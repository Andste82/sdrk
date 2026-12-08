//! Scalar implementation of `stereo_pll` and `stereo_matrix`.
//!
//! The arithmetic is that of the contract, bit for bit (see `Reference`); only the form
//! differs. The cosine of the doubled phase pair is not computed (only `sin(2 theta)` is
//! needed), and `floor(f 2^32 + 0.5) as i64 as u32` is the `phase_step` of `fm_mod`, which equals
//! that formula bit for bit without a library call to `floor`.
//!
//! `stereo_encode` computes only the sines of the oscillator of `oscillate` (the Taylor step of
//! `nco_sin_f32`, two table reads per harmonic; the cosines are not needed), in passes of
//! `ENC_GROUP` samples at the phases `phase + k inc`, and runs the phase as a local
//! accumulator.

#![allow(clippy::many_single_char_names)]

use crate::Scalar;
use crate::error::{Error, Result};
use crate::kernels::check_len;
use crate::kernels::stereo::{
    StereoEncode, StereoEncodeRds, StereoEncodeRdsState, StereoEncodeState, StereoMatrix,
    StereoPll, StereoPllState,
};
use crate::num::flush_denormal;
use crate::scalar::block;
use crate::scalar::mix::{interp_f32, interp_f32_pair, interp_q15, nco_sin_f32};
use crate::scalar::modulate::phase_step;
use crate::types::{C32, CQ15, Q15};

const QUARTER: u32 = 1 << 30;
const TURN: f64 = 4_294_967_296.0;

#[cold]
fn table_error() -> Error {
    Error::Internal("cosine table index")
}

fn check_lengths<T>(mpx: &[T], pilot: &[T], out: usize) -> Result<()> {
    check_len(mpx.len(), pilot.len())?;
    check_len(mpx.len(), out)
}

/// `v.clamp(-limit, limit)` for a limit that is not negative, without the check of the bounds
/// that `f32::clamp` repeats in every call (a NaN stays a NaN). Written as two selects that the
/// compiler turns into `min` and `max` instructions.
#[inline]
fn clamp_f32(v: f32, limit: f32) -> f32 {
    let v = if v > limit { limit } else { v };
    if v < -limit { -limit } else { v }
}

/// `clamp_f32(flush_denormal(v), limit)` with the test of the flush beside the clamp instead of
/// before it: where `v` is flushed, the clamp of `+0` is `+0` (the limit is not negative), and
/// elsewhere the flush leaves `v` as it is, so the value is the same for every `v` (NaN stays a
/// NaN). The clamp no longer waits for the flush, which shortens the loop-carried chain of the
/// phase by the comparison and the select of the flush.
#[inline]
fn flush_clamp(v: f32, limit: f32) -> f32 {
    let c = clamp_f32(v, limit);
    if libm::fabsf(v) < 1e-30 { 0.0 } else { c }
}

/// The scalars of the `f32` loop.
struct LoopF32 {
    kp: f32,
    ki: f32,
    imax: f32,
    beta: f32,
    on: f32,
    off: f32,
    step0: u32,
    enabled: bool,
    phase: u32,
    integ: f32,
    level: f32,
    stereo: bool,
}

/// The loop over a run of samples; `CHECK` tells whether a pilot sample may be non-finite (the
/// run without a check is the same code minus the test, used when the whole block is finite),
/// `ENABLED` whether the difference channel is on (`StereoPllState::set_enabled`): the loop is
/// specialized for the flag, which saves instructions per sample on every target (D144; one
/// form on every target since O6b, before x86-64 below AVX-512 tested the flag per sample).
/// Returns `false` when a table index is out of range.
#[allow(
    clippy::inline_always,
    reason = "both variants must be compiled as loops of their own, without a call"
)]
#[inline(always)]
fn run_f32<const CHECK: bool, const ENABLED: bool>(
    l: &mut LoopF32,
    mpx: &[f32],
    pilot: &[f32],
    output: &mut [C32],
) -> bool {
    let (kp, ki, imax, beta) = (l.kp, l.ki, l.imax, l.beta);
    let (on, off, step0) = (l.on, l.off, l.step0);
    let diff = ENABLED;
    let (mut phase, mut integ, mut level, mut stereo) = (l.phase, l.integ, l.level, l.stereo);
    let mut ok = true;
    for ((o, &x), &p) in output.iter_mut().zip(mpx).zip(pilot) {
        let (Some((c, s)), Some(s2)) = (
            interp_f32_pair(phase),
            interp_f32(phase.wrapping_mul(2).wrapping_sub(QUARTER)),
        ) else {
            ok = false;
            break;
        };
        let e = if !CHECK || p.is_finite() {
            level = flush_denormal(level + beta * (p * s - level));
            if level >= on {
                stereo = true;
            } else if level < off {
                stereo = false;
            }
            p * c
        } else {
            0.0
        };
        *o = C32::new(x, if stereo && diff { x * s2 } else { 0.0 });
        integ = flush_clamp(integ + ki * e, imax);
        let f = kp * e + integ;
        let corr = phase_step(f64::from(f), TURN);
        phase = phase.wrapping_add(step0).wrapping_add(corr);
    }
    (l.phase, l.integ, l.level, l.stereo) = (phase, integ, level, stereo);
    ok
}

impl StereoPll<f32> for Scalar {
    fn stereo_pll(
        &self,
        state: &mut StereoPllState<f32>,
        mpx: &[f32],
        pilot: &[f32],
        output: &mut [C32],
    ) -> Result<()> {
        check_lengths(mpx, pilot, output.len())?;
        let g = state.parts_mut();
        let mut l = LoopF32 {
            kp: g.kp,
            ki: g.ki,
            imax: g.imax,
            beta: g.beta,
            on: g.on,
            off: g.off,
            step0: g.step0,
            enabled: g.enabled,
            phase: *g.phase,
            integ: *g.integ,
            level: *g.level,
            stereo: *g.stereo,
        };
        // One pass over the pilot decides whether the loop needs the test per sample: the
        // largest magnitude pattern is below the infinity pattern iff every sample is finite.
        let top = pilot
            .iter()
            .fold(0u32, |m, p| m.max(p.to_bits() & 0x7FFF_FFFF));
        let finite = top < 0x7F80_0000;
        let ok = match (finite, l.enabled) {
            (true, true) => run_f32::<false, true>(&mut l, mpx, pilot, output),
            (true, false) => run_f32::<false, false>(&mut l, mpx, pilot, output),
            (false, true) => run_f32::<true, true>(&mut l, mpx, pilot, output),
            (false, false) => run_f32::<true, false>(&mut l, mpx, pilot, output),
        };
        *g.phase = l.phase;
        *g.integ = l.integ;
        *g.level = l.level;
        *g.stereo = l.stereo;
        if ok { Ok(()) } else { Err(table_error()) }
    }
}

impl StereoPll<Q15> for Scalar {
    fn stereo_pll(
        &self,
        state: &mut StereoPllState<Q15>,
        mpx: &[Q15],
        pilot: &[Q15],
        output: &mut [CQ15],
    ) -> Result<()> {
        check_lengths(mpx, pilot, output.len())?;
        let g = state.parts_mut();
        let (kp, ki, imax, beta) = (g.kp_q, g.ki_q, g.imax_q, g.beta_q31);
        let (on, off, step0, enabled) = (g.on_q61, g.off_q61, g.step0, g.enabled);
        let (mut phase, mut integ, mut level, mut stereo) =
            (*g.phase, *g.integ_q, *g.level_q61, *g.stereo);
        let mut failed = false;
        for ((o, &x), &p) in output.iter_mut().zip(mpx).zip(pilot) {
            let (Some(c), Some(s), Some(s2)) = (
                interp_q15(phase),
                interp_q15(phase.wrapping_sub(QUARTER)),
                interp_q15(phase.wrapping_mul(2).wrapping_sub(QUARTER)),
            ) else {
                failed = true;
                break;
            };
            let pv = i64::from(p.0);
            let e = pv * i64::from(c);
            let q = pv * i64::from(s);
            level += beta * (q - ((level + (1 << 30)) >> 31));
            if level >= on {
                stereo = true;
            } else if level < off {
                stereo = false;
            }
            // |x s2| <= 2^30, so the rounded product is exact in i32; the saturation only acts
            // for -32768 * -32768.
            let diff = ((i32::from(x.0) * s2 + (1 << 14)) >> 15).clamp(-32768, 32767) as i16;
            *o = CQ15 {
                re: x,
                im: Q15(if stereo && enabled { diff } else { 0 }),
            };
            integ = (integ + ki * e).max(-imax).min(imax);
            let f = kp * e + integ;
            phase = phase
                .wrapping_add(step0)
                .wrapping_add(((f + (1 << 31)) >> 32) as u32);
        }
        *g.phase = phase;
        *g.integ_q = integ;
        *g.level_q61 = level;
        *g.stereo = stereo;
        if failed { Err(table_error()) } else { Ok(()) }
    }
}

/// One `C32` pair of the matrix: `d2 = d + d`, `l = s + d2`, `r = s - d2`.
#[inline]
fn matrix_c32(i: C32) -> C32 {
    let d2 = i.im + i.im;
    C32::new(i.re + d2, i.re - d2)
}

impl StereoMatrix<C32> for Scalar {
    fn stereo_matrix(&self, input: &[C32], output: &mut [C32]) -> Result<()> {
        check_len(input.len(), output.len())?;
        // The plain loop on every target (O6b; x86-64 below AVX-512 took shuffle intrinsics,
        // D2952, D3005).
        for (o, i) in output.iter_mut().zip(input) {
            *o = matrix_c32(*i);
        }
        Ok(())
    }
}

/// `sat16(s + 2 d)` and `sat16(s - 2 d)` of one pair: the exact `i32` sums clamped to the
/// `i16` range (O6c, D3457).
///
/// Before O6c the scalar took the saturating chains `(s + d) + d` and `(s - d) - d`, which
/// equal the clamp (the test below and the exhaustive sweep of the backend tests) and map to one
/// saturating instruction per step in vector code (D145); without vectorisation each step is an
/// addition and two compares and selects on AArch64 (12.0 cycles per sample on `cortex-a72`
/// against 7.5 for the clamp of the sum). The clamp of an `i32` sum to `i16` is the saturating
/// narrowing of the vector instruction sets (`sqxtn`, `packssdw`, `i16x8.narrow_i32x4_s`).
#[inline]
fn matrix_pair_q15(s: i16, d: i16) -> (i16, i16) {
    let (s, d2) = (i32::from(s), 2 * i32::from(d));
    (
        (s + d2).clamp(-32768, 32767) as i16,
        (s - d2).clamp(-32768, 32767) as i16,
    )
}

/// Samples per step of the `CQ15` matrix ([`block::map`]).
const MATRIX_Q15_BLOCK: usize = 4;
/// Lanes of the `CQ15` matrix: runs of 32 samples, which the loop vectorizer takes (O6d, D3483;
/// in runs of 16 the step from one block to the next cost the proxy 0.8 % on `cortex-a72`).
const MATRIX_Q15_LANES: usize = super::block::LANES_32;

impl StereoMatrix<CQ15> for Scalar {
    /// Four samples per step (D3472): the proxy took 5.9 cycles per sample against 7.5 for one
    /// sample per step of the loop; in runs of 32 lanes since O6d (D3483), which the loop
    /// vectorizer takes (the facade has its own `simd128` path since D3477).
    fn stereo_matrix(&self, input: &[CQ15], output: &mut [CQ15]) -> Result<()> {
        check_len(input.len(), output.len())?;
        block::map::<_, _, MATRIX_Q15_BLOCK, MATRIX_Q15_LANES>(input, output, |i: CQ15| {
            let (re, im) = matrix_pair_q15(i.re.0, i.im.0);
            CQ15 {
                re: Q15(re),
                im: Q15(im),
            }
        });
        Ok(())
    }
}

/// Samples per pass of `stereo_encode` and `stereo_encode_rds`: four samples of one pass share
/// the phase and the loop overhead, and the compiler interleaves their sines. CI runs
/// 46068881482 and 46062107651 (cycles per sample, reference / counter model): AArch64
/// 14.80 / 10.79 against 17.18 / 20.08 with one sample per pass (`cortex-a72` / `cortex-a76`),
/// `sse2` 8.30 / 7.55 against 12.73 / 13.41 (`skylake` / `znver2`). With AVX2 the pass of four
/// was slower (6.41 / 5.92 against 4.48 / 5.88 on `znver3` / `alderlake`) and on wasm32 it took
/// more instructions (46.30 against 45.79 per sample), so before O6b x86-64 with AVX2, wasm32
/// and the embedded targets kept one sample per pass. Every sample has the bits
/// of the contract at its own phase. Four on every target since O6b.
const ENC_GROUP: usize = 4;

/// One multiplex sample of `stereo_encode` at the pilot phase `phase`; `None` never happens
/// (the indices are below 4096 and the table has 4097 entries).
#[allow(
    clippy::inline_always,
    reason = "the sample is the body of the loops of both encoders"
)]
#[inline(always)]
fn encode_sample(x: C32, main: f32, pilot: f32, phase: u32) -> Option<f32> {
    let s1 = nco_sin_f32(phase)?;
    let s2 = nco_sin_f32(phase.wrapping_mul(2))?;
    #[allow(
        clippy::manual_midpoint,
        reason = "the contract fixes the f32 sum, then the halving; `midpoint` rounds differently"
    )]
    let m = (x.re + x.im) * 0.5;
    let d = (x.re - x.im) * 0.5;
    Some((main * m + main * d * s2) + pilot * s1)
}

/// One output sample of `stereo_encode_rds`: the multiplex of [`encode_sample`] plus
/// `(level b) s3`, added last.
#[allow(
    clippy::inline_always,
    reason = "the sample is the body of the loop of the encoder"
)]
#[inline(always)]
fn encode_rds_sample(x: C32, b: f32, main: f32, pilot: f32, level: f32, phase: u32) -> Option<f32> {
    let mpx = encode_sample(x, main, pilot, phase)?;
    let s3 = nco_sin_f32(phase.wrapping_mul(3))?;
    Some(mpx + (level * b) * s3)
}

impl StereoEncode for Scalar {
    fn stereo_encode(
        &self,
        state: &mut StereoEncodeState,
        input: &[C32],
        output: &mut [f32],
    ) -> Result<()> {
        check_len(input.len(), output.len())?;
        let (main, pilot, inc) = (state.main, state.pilot, state.nco.increment());
        let mut phase = state.nco.phase();
        let (groups, rest) = output.as_chunks_mut::<ENC_GROUP>();
        let (inputs, rest_in) = input.as_chunks::<ENC_GROUP>();
        for (g, xs) in groups.iter_mut().zip(inputs) {
            for (k, (o, &x)) in g.iter_mut().zip(xs).enumerate() {
                let p = phase.wrapping_add(inc.wrapping_mul(k as u32));
                *o = encode_sample(x, main, pilot, p).ok_or_else(table_error)?;
            }
            phase = phase.wrapping_add(inc.wrapping_mul(ENC_GROUP as u32));
        }
        for (o, &x) in rest.iter_mut().zip(rest_in) {
            *o = encode_sample(x, main, pilot, phase).ok_or_else(table_error)?;
            phase = phase.wrapping_add(inc);
        }
        state.nco.set_phase(phase);
        Ok(())
    }
}

impl StereoEncodeRds for Scalar {
    fn stereo_encode_rds(
        &self,
        state: &mut StereoEncodeRdsState,
        input: &[C32],
        rds: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        check_len(input.len(), rds.len())?;
        check_len(input.len(), output.len())?;
        let enc = &mut state.enc;
        let (main, pilot, level, inc) = (enc.main, enc.pilot, state.rds, enc.nco.increment());
        let mut phase = enc.nco.phase();
        let (groups, rest) = output.as_chunks_mut::<ENC_GROUP>();
        let (inputs, rest_in) = input.as_chunks::<ENC_GROUP>();
        let (bits, rest_rds) = rds.as_chunks::<ENC_GROUP>();
        for ((g, xs), bs) in groups.iter_mut().zip(inputs).zip(bits) {
            for (k, ((o, &x), &b)) in g.iter_mut().zip(xs).zip(bs).enumerate() {
                let p = phase.wrapping_add(inc.wrapping_mul(k as u32));
                *o = encode_rds_sample(x, b, main, pilot, level, p).ok_or_else(table_error)?;
            }
            phase = phase.wrapping_add(inc.wrapping_mul(ENC_GROUP as u32));
        }
        for ((o, &x), &b) in rest.iter_mut().zip(rest_in).zip(rest_rds) {
            *o = encode_rds_sample(x, b, main, pilot, level, phase).ok_or_else(table_error)?;
            phase = phase.wrapping_add(inc);
        }
        enc.nco.set_phase(phase);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scalar;

    /// The `C32` matrix of the scalar gives the pairs of the plain form bit for bit, for every
    /// length and every offset into the buffers, with signed zeros, infinities,
    /// denormals, the largest values and NaNs of both signs with payloads in either component.
    #[test]
    fn c32_matrix_equals_the_pairs() {
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let specials = [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xff80_0001),
            1e-45,
            -1e-45,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
        ];
        let mut input: std::vec::Vec<C32> = (0..300).map(|_| C32::new(next(), next())).collect();
        for (k, &v) in specials.iter().enumerate() {
            input[3 * k] = C32::new(v, next());
            input[3 * k + 1] = C32::new(next(), v);
            input[3 * k + 2] = C32::new(v, specials[(k + 5) % specials.len()]);
        }
        let bits = |v: &[C32]| -> std::vec::Vec<(u32, u32)> {
            v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect()
        };
        for offset in [0, 1, 3] {
            for n in [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64, 290, 297] {
                let x = &input[offset..offset + n];
                let want: std::vec::Vec<C32> = x.iter().map(|&i| matrix_c32(i)).collect();
                let mut got = std::vec![C32::default(); n + 1];
                Scalar.stereo_matrix(x, &mut got[1..]).unwrap();
                assert_eq!(bits(&got[1..]), bits(&want), "offset {offset} n {n}");
            }
        }
        // Every pair of a list of bit patterns, in steps and in the rest.
        let patterns: std::vec::Vec<f32> = specials
            .iter()
            .copied()
            .chain((0..=u32::MAX).step_by(65_537 * 251).map(f32::from_bits))
            .collect();
        let all: std::vec::Vec<C32> = patterns
            .iter()
            .flat_map(|&a| patterns.iter().map(move |&b| C32::new(a, b)))
            .collect();
        let want: std::vec::Vec<C32> = all.iter().map(|&i| matrix_c32(i)).collect();
        let mut got = std::vec![C32::default(); all.len()];
        Scalar.stereo_matrix(&all, &mut got).unwrap();
        assert_eq!(bits(&got), bits(&want));
    }

    /// `flush_clamp` is the clamp of the flushed value bit for bit: around the flush threshold
    /// and the limits, the signed zeros, the infinities and NaN, for limits from 0 to infinity
    /// and NaN, and every 4099th bit pattern.
    #[test]
    fn flush_clamp_equals_the_clamp_of_the_flushed_value() {
        let t = 1e-30f32;
        let specials = [
            0.0,
            -0.0,
            t,
            -t,
            f32::from_bits(t.to_bits() - 1),
            -f32::from_bits(t.to_bits() - 1),
            f32::from_bits(t.to_bits() + 1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e-45,
            -1e-45,
            0.25,
            -0.25,
            1.0,
            -1.0,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let limits = [
            0.0,
            1e-31,
            1e-30,
            1e-29,
            0.25,
            1.0,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ];
        let values = specials
            .into_iter()
            .chain((0..=u32::MAX).step_by(4099).map(f32::from_bits));
        for v in values {
            for &limit in &limits {
                let want = clamp_f32(flush_denormal(v), limit);
                let got = flush_clamp(v, limit);
                assert_eq!(got.to_bits(), want.to_bits(), "v {v:e} limit {limit:e}");
            }
        }
    }

    /// The `CQ15` matrix and the saturating chains equal the clamp of the exact `i32` sum for
    /// every `d` and every 97th `s` plus the corners (the exhaustive sweep of all 2^32 pairs is
    /// `crates/backends/sdrk-backend-simd/tests/stereo_matrix_sweep.rs`).
    #[test]
    fn the_saturating_chain_equals_the_clamp_of_the_exact_sum() {
        let corners = [i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX];
        let ss = (i16::MIN..=i16::MAX).step_by(97).chain(corners);
        let mut input = [CQ15::default(); 1024];
        let mut out = [CQ15::default(); 1024];
        for s in ss {
            for block in 0..64_i32 {
                for (k, i) in input.iter_mut().enumerate() {
                    let d = block * 1024 + k as i32 - 32768;
                    *i = CQ15 {
                        re: Q15(s),
                        im: Q15(d as i16),
                    };
                }
                Scalar.stereo_matrix(&input, &mut out).unwrap();
                for (i, o) in input.iter().zip(&out) {
                    let (s, d) = (i32::from(i.re.0), 2 * i32::from(i.im.0));
                    assert_eq!(i32::from(o.re.0), (s + d).clamp(-32768, 32767));
                    assert_eq!(i32::from(o.im.0), (s - d).clamp(-32768, 32767));
                    // The chain itself, whichever form the target compiles.
                    let (a, b) = (i.re.0, i.im.0);
                    assert_eq!(
                        i32::from(a.saturating_add(b).saturating_add(b)),
                        i32::from(o.re.0)
                    );
                    assert_eq!(
                        i32::from(a.saturating_sub(b).saturating_sub(b)),
                        i32::from(o.im.0)
                    );
                }
            }
        }
    }
}
