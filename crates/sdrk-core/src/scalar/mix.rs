//! Scalar implementation of the `rotate` and `oscillate` kernels.

use crate::Scalar;
use crate::error::{Error, Result};
use crate::kernels::mix::{Nco, Oscillate, Rotate, check_harmonic};
use crate::tables::{COS_F32, COS_Q15, PHASE_UNIT_F32};
use crate::types::{C32, CQ15, Q15};

const QUARTER: u32 = 1 << 30;

/// Lanes of the table lookups of `oscillate` `C32` (O17, D3955): a run of the lanes reads the
/// table points of its samples into two arrays first, then computes the Taylor step of
/// [`nco_f32`] from them in a loop of its own, which the loop vectorizer takes on every level
/// (CI run 50011932517). Every sample has the bits of [`nco_f32`] at its own phase.
const OSC_LANES: usize = 16;

fn table_error() -> Error {
    Error::Internal("cosine table index")
}

/// `(cos, sin)` of the phase with linear interpolation, in f32 without FMA.
#[inline]
pub(super) fn cos_sin_f32(phase: u32) -> Result<(f32, f32)> {
    let c = interp_f32(phase).ok_or_else(table_error)?;
    let s = interp_f32(phase.wrapping_sub(QUARTER)).ok_or_else(table_error)?;
    Ok((c, s))
}

/// The cosine of the phase `p` from `COS_F32` with linear interpolation, in f32 without FMA.
#[inline]
pub(super) fn interp_f32(p: u32) -> Option<f32> {
    let idx = (p >> 20) as usize;
    let f = (p & 0xF_FFFF) as f32 * (1.0 / 1_048_576.0);
    let a = *COS_F32.get(idx)?;
    let b = *COS_F32.get(idx + 1)?;
    Some(a + (b - a) * f)
}

/// `(cos, sin)` of the phase `p` as [`interp_f32`] gives them for `p` and `p - QUARTER`, with
/// the fraction computed once: `p - QUARTER` has the same low 20 bits and the table index
/// `(idx + 3072) mod 4096` of the top 12 bits.
#[inline]
pub(crate) fn interp_f32_pair(p: u32) -> Option<(f32, f32)> {
    let idx = (p >> 20) as usize;
    let sidx = (idx + 3072) & 4095;
    let f = (p & 0xF_FFFF) as f32 * (1.0 / 1_048_576.0);
    let a = *COS_F32.get(idx)?;
    let b = *COS_F32.get(idx + 1)?;
    let sa = *COS_F32.get(sidx)?;
    let sb = *COS_F32.get(sidx + 1)?;
    Some((a + (b - a) * f, sa + (sb - sa) * f))
}

/// `(cos, sin)` of the phase for the `C32` oscillator of `rotate` and `oscillate`: the
/// second-order Taylor step from the table point below the phase, in f32 without FMA.
///
/// With `C = COS_F32[i]` and `S = COS_F32[(i + 3072) mod 4096]` (`cos a`, `sin a` of the table
/// point `a` of the top 12 bits `i` of the phase) and `d` the angle of the low 20 bits
/// (`(phase & 0xF_FFFF) * PHASE_UNIT_F32`, at most `2 pi / 4096`), `h = d / 2`:
///
/// `cos(a + d) = C - d (S + C h)`, `sin(a + d) = S + d (C - S h)`
///
/// up to the third-order terms `d^3 / 6` (below `6e-10`). The table values and the final
/// rounding limit the error (about 150 dB against the exact phasor, against 133 dB of the
/// linear interpolation [`interp_f32_pair`]), and two table reads replace four.
#[inline]
pub(crate) fn nco_f32(phase: u32) -> Option<(f32, f32)> {
    let idx = (phase >> 20) as usize;
    let sidx = (idx + 3072) & 4095;
    let d = (phase & 0xF_FFFF) as f32 * PHASE_UNIT_F32;
    let h = d * 0.5;
    let c = *COS_F32.get(idx)?;
    let s = *COS_F32.get(sidx)?;
    Some((c - d * (s + c * h), s + d * (c - s * h)))
}

/// The sine of [`nco_f32`] alone (the imaginary part of `oscillate`, bit for bit): the encoders
/// of `stereo_encode` and `stereo_encode_rds` need no cosine.
#[inline]
pub(crate) fn nco_sin_f32(phase: u32) -> Option<f32> {
    let idx = (phase >> 20) as usize;
    let sidx = (idx + 3072) & 4095;
    let d = (phase & 0xF_FFFF) as f32 * PHASE_UNIT_F32;
    let h = d * 0.5;
    let c = *COS_F32.get(idx)?;
    let s = *COS_F32.get(sidx)?;
    Some(s + d * (c - s * h))
}

/// The cosine of the phase `p` from `COS_Q15`, `sat16(a + round_shift((b - a) f15, 15))` of the
/// contract, in `i32`: the product cannot overflow (`|b - a| < 2^16`, `f15 < 2^15`), and the
/// result lies between `a` and `b`, so the saturation never acts. This avoids the 64-bit
/// multiplications on 32-bit targets and the sign extensions and the two comparisons of the
/// saturation (data-dependent branches on x86-64) on 64-bit targets.
#[inline]
pub(super) fn interp_q15(p: u32) -> Option<i32> {
    let idx = (p >> 20) as usize;
    let f15 = ((p >> 5) & 0x7FFF) as i32;
    match COS_Q15.get(idx..idx + 2) {
        Some(&[a, b]) => {
            let (a, b) = (i32::from(a), i32::from(b));
            Some(a + (((b - a) * f15 + (1 << 14)) >> 15))
        }
        _ => None,
    }
}

/// `(cos, sin)` of the phase as Q15 with linear interpolation (see [`interp_q15`]).
#[inline]
pub(super) fn cos_sin_q15(phase: u32) -> Result<CQ15> {
    let c = interp_q15(phase).ok_or_else(table_error)?;
    let s = interp_q15(phase.wrapping_sub(QUARTER)).ok_or_else(table_error)?;
    Ok(CQ15 {
        re: Q15(c as i16),
        im: Q15(s as i16),
    })
}

fn check_len<T>(input: &[T], output: &[T]) -> Result<()> {
    if input.len() == output.len() {
        Ok(())
    } else {
        Err(Error::LengthMismatch {
            expected: input.len(),
            got: output.len(),
        })
    }
}

impl Rotate<C32> for Scalar {
    fn rotate(&self, nco: &mut Nco, input: &[C32], output: &mut [C32]) -> Result<()> {
        check_len(input, output)?;
        let inc = nco.increment();
        let mut phase = nco.phase();
        for (o, x) in output.iter_mut().zip(input) {
            let (c, s) = nco_f32(phase).ok_or_else(table_error)?;
            *o = C32::new(x.re * c - x.im * s, x.re * s + x.im * c);
            phase = phase.wrapping_add(inc);
        }
        nco.advance(input.len());
        Ok(())
    }
}

/// `x` rotated by the phase: `cq15_mul(x, cos_sin_q15(phase))` in `i32`, bit for bit.
///
/// The interpolation is that of [`interp_q15`]. The products `xr c - xi s` and `xr s + xi c` are below `|x| |(c, s)| <= 2^15 sqrt(2) (2^15 + 1)`
/// in magnitude, about `1.52e9`, so they and the rounding term are exact in `i32` as well; the
/// arithmetic shift and the clamp are `round_shift` and `sat16`. On 32-bit targets this avoids
/// the 64-bit multiplications of the generic helpers, on 64-bit targets the sign extensions and
/// the saturating addition.
#[inline]
fn rotate_q15(x: CQ15, phase: u32) -> Result<CQ15> {
    let c = interp_q15(phase).ok_or_else(table_error)?;
    let s = interp_q15(phase.wrapping_sub(QUARTER)).ok_or_else(table_error)?;
    let (xr, xi) = (i32::from(x.re.0), i32::from(x.im.0));
    let narrow = |v: i32| ((v + (1 << 14)) >> 15).clamp(-32768, 32767) as i16;
    Ok(CQ15 {
        re: Q15(narrow(xr * c - xi * s)),
        im: Q15(narrow(xr * s + xi * c)),
    })
}

impl Rotate<CQ15> for Scalar {
    fn rotate(&self, nco: &mut Nco, input: &[CQ15], output: &mut [CQ15]) -> Result<()> {
        check_len(input, output)?;
        let inc = nco.increment();
        let mut phase = nco.phase();
        for (o, x) in output.iter_mut().zip(input) {
            *o = rotate_q15(*x, phase)?;
            phase = phase.wrapping_add(inc);
        }
        nco.advance(input.len());
        Ok(())
    }
}

impl Oscillate<C32> for Scalar {
    fn oscillate(&self, nco: &mut Nco, harmonic: u32, out: &mut [C32]) -> Result<()> {
        check_harmonic(harmonic)?;
        // `k · (p + inc) = k · p + k · inc` modulo 2^32, so the scaled phase is an accumulator
        // of its own.
        let step = nco.increment().wrapping_mul(harmonic);
        let mut phase = nco.phase().wrapping_mul(harmonic);
        let (runs, rest) = out.as_chunks_mut::<OSC_LANES>();
        for run in runs.iter_mut() {
            // The table points of [`nco_f32`] of every lane, then its Taylor step.
            let mut cos_a = [0.0f32; OSC_LANES];
            let mut sin_a = [0.0f32; OSC_LANES];
            for (k, (ca, sa)) in cos_a.iter_mut().zip(sin_a.iter_mut()).enumerate() {
                let idx = (phase.wrapping_add(step.wrapping_mul(k as u32)) >> 20) as usize;
                *ca = *COS_F32.get(idx).ok_or_else(table_error)?;
                *sa = *COS_F32.get((idx + 3072) & 4095).ok_or_else(table_error)?;
            }
            for (k, ((o, &c), &s)) in run.iter_mut().zip(&cos_a).zip(&sin_a).enumerate() {
                let d = (phase.wrapping_add(step.wrapping_mul(k as u32)) & 0xF_FFFF) as f32
                    * PHASE_UNIT_F32;
                let h = d * 0.5;
                *o = C32::new(c - d * (s + c * h), s + d * (c - s * h));
            }
            phase = phase.wrapping_add(step.wrapping_mul(OSC_LANES as u32));
        }
        for o in rest.iter_mut() {
            let (c, s) = nco_f32(phase).ok_or_else(table_error)?;
            *o = C32::new(c, s);
            phase = phase.wrapping_add(step);
        }
        nco.advance(out.len());
        Ok(())
    }
}

impl Oscillate<CQ15> for Scalar {
    fn oscillate(&self, nco: &mut Nco, harmonic: u32, out: &mut [CQ15]) -> Result<()> {
        check_harmonic(harmonic)?;
        let step = nco.increment().wrapping_mul(harmonic);
        let mut phase = nco.phase().wrapping_mul(harmonic);
        for o in out.iter_mut() {
            *o = cos_sin_q15(phase)?;
            phase = phase.wrapping_add(step);
        }
        nco.advance(out.len());
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    //! The `i32` interpolation and rotation of the `CQ15` kernels against the `i64` formulas of
    //! the contract that define them.

    use super::{QUARTER, cos_sin_q15, rotate_q15};
    use crate::num::{cq15_mul, round_shift, sat16};
    use crate::tables::COS_Q15;
    use crate::types::{CQ15, Q15};

    /// `(cos, sin)` with the formula of the contract: `sat16(a + round_shift((b - a) f15, 15))`
    /// in `i64`.
    fn contract_cos_sin_q15(phase: u32) -> CQ15 {
        let interp = |p: u32| {
            let idx = (p >> 20) as usize;
            let f15 = i64::from((p >> 5) & 0x7FFF);
            let a = i64::from(COS_Q15[idx]);
            let b = i64::from(COS_Q15[idx + 1]);
            sat16(a + round_shift((b - a) * f15, 15))
        };
        CQ15 {
            re: Q15(interp(phase)),
            im: Q15(interp(phase.wrapping_sub(QUARTER))),
        }
    }

    fn check(x: CQ15, phase: u32) {
        let want = cq15_mul(x, contract_cos_sin_q15(phase));
        assert_eq!(
            rotate_q15(x, phase).unwrap(),
            want,
            "x={x:?} phase={phase:#x}"
        );
    }

    #[test]
    fn the_i32_interpolation_equals_the_formula_of_the_contract() {
        // Every table index with every 29th fraction and the ends of the fraction range (the
        // value depends on the index and `f15` only), then random phases.
        let fractions = (0..0x8000u32).step_by(29).chain([0x7FFE, 0x7FFF]);
        for f15 in fractions {
            for idx in 0..4096u32 {
                for low in [0u32, 0x1F] {
                    let phase = idx << 20 | f15 << 5 | low;
                    assert_eq!(
                        cos_sin_q15(phase).unwrap(),
                        contract_cos_sin_q15(phase),
                        "phase={phase:#x}"
                    );
                }
            }
        }
        let mut s = 0x0123_4567_89AB_CDEFu64;
        for _ in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let phase = (s >> 32) as u32;
            assert_eq!(cos_sin_q15(phase).unwrap(), contract_cos_sin_q15(phase));
        }
    }

    #[test]
    fn the_i32_rotation_equals_cq15_mul_of_the_table_value() {
        // Every table index at several fractions, with full-scale samples of every sign
        // (products and sums at their largest, saturation of both components).
        let edges = [-32768i16, -32767, -1, 0, 1, 32767];
        let mut samples = std::vec::Vec::new();
        for re in edges {
            for im in edges {
                samples.push(CQ15 {
                    re: Q15(re),
                    im: Q15(im),
                });
            }
        }
        for idx in 0..4096u32 {
            for frac in [0u32, 1, 0x1F, 0x20, 0x8_0000, 0xF_FFE0, 0xF_FFFF] {
                let phase = idx << 20 | frac;
                for &x in &samples {
                    check(x, phase);
                }
            }
        }
        // Random samples and phases (xorshift64).
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let x = CQ15 {
                re: Q15(s as i16),
                im: Q15((s >> 16) as i16),
            };
            check(x, (s >> 32) as u32);
        }
    }
}
