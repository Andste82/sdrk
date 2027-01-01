//! The decision of a square QAM grid per axis, shared by `snr_estimate` and
//! `constellation_stats`: the level of an axis value on the integer grid of odd levels and its
//! error, in `f32`, in a form that vectorises (B-snr_estimate-4, B-snr_estimate-5).

/// `2^23`: adding and subtracting it rounds an `f32` in `0 ..= 2^23` to an integer (to nearest,
/// ties to even).
const ROUND: f32 = 8_388_608.0;

/// `t` clamped to `0 ..= top`, NaN to 0. On AArch64 by `f32::max` and `f32::min` (`fmaxnm` and
/// `fminnm`, which return the other operand for NaN); elsewhere by two selects, which give the
/// same values (NaN and `-0.0` to `+0.0` in effect: the floor below takes the level `+0` for both
/// zeros) and vectorise on every target, where `f32::max` and `f32::min` have no lane form on
/// `simd128` and were extracted lane by lane (B-snr_estimate-5).
#[inline]
fn clamp_level(t: f32, top: f32) -> f32 {
    if cfg!(target_arch = "aarch64") {
        t.max(0.0).min(top)
    } else {
        let low = if t > 0.0 { t } else { 0.0 };
        if low < top { low } else { top }
    }
}

/// The decision of one axis value `v`: with `t = v k + half` the level `i = floor(t)` clamped to
/// `0 .. m - 1` (`top = m - 1`, [`clamp_level`]), the decision `2 i - top` and the error
/// `2 (t - i) - 1` in grid units. NaN takes level 0 (its error stays NaN). The floor of the
/// clamped value `c` is computed in `f32` without a conversion to an integer (which `as` makes
/// saturating, element by element): `r = (c + 2^23) - 2^23` is `c` rounded to an integer, and
/// the floor is `r - 1` where `r > c`, else `r`; exact for `0 <= c < 2^23`. So the decisions of
/// a group of symbols vectorise (B-snr_estimate-4).
#[inline]
pub(crate) fn decide_axis(value: f32, gain: f32, half: f32, top: f32) -> (f32, f32) {
    let t = value * gain + half;
    let clamped = clamp_level(t, top);
    let rounded = (clamped + ROUND) - ROUND;
    let level = if rounded > clamped {
        rounded - 1.0
    } else {
        rounded
    };
    (2.0 * level - top, 2.0 * (t - level) - 1.0)
}
