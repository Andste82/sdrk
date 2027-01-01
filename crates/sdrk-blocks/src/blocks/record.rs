//! The number formats of the JSON records of the measurement blocks (`emission_detect`,
//! `burst_detect`, `signal_stats`, the estimators): fixed decimals written from an exact integer, `-0` as `0`, `null` for a
//! value that is not finite, and the exponent form `{:.4e}`.

use core::fmt::Write as _;

use sdrk_proto::sensors::JsonBuf;

/// `10 log10(max(p, 1e-20))` of a finite power, else `None`.
pub(crate) fn power_db(p: f64) -> Option<f64> {
    p.is_finite()
        .then(|| 10.0 * libm::log10(if p > 1e-20 { p } else { 1e-20 }))
}

/// Writes `"key":` and a frequency in Hz with `d` decimals, or `null`.
pub(crate) fn hz(j: &mut JsonBuf, key: &str, v: f64, d: usize) -> core::fmt::Result {
    write!(j, "\"{key}\":")?;
    fixed(j, v, d)
}

/// Writes `"key":` and a value in dB with one decimal, clamped to `[-999.9, 999.9]`, or
/// `null`.
pub(crate) fn db(j: &mut JsonBuf, key: &str, v: f64) -> core::fmt::Result {
    write!(j, "\"{key}\":")?;
    fixed(j, v.clamp(-999.9, 999.9), 1)
}

/// Writes `v` with `d` decimals (`-0` as `0`), or `null` when it is not finite: the text of
/// `format!("{v:.d$}")`, the exact binary value rounded half to even, from the integer
/// `round(|v| 10^d)` computed exactly on the mantissa ([`scaled`]); the formatter of `core`
/// where that does not fit.
pub(crate) fn fixed(j: &mut JsonBuf, v: f64, decimals: usize) -> core::fmt::Result {
    if !v.is_finite() {
        return j.write_str("null");
    }
    let Some((q, pow)) = scaled(v, decimals) else {
        return fixed_fmt(j, v, decimals);
    };
    if v.is_sign_negative() && q != 0 {
        j.write_char('-')?;
    }
    write!(j, "{}", q / pow)?;
    if decimals > 0 {
        write!(j, ".{:0decimals$}", q % pow)?;
    }
    Ok(())
}

/// `round(|v| 10^d)` rounded half to even on the exact binary value, with `10^d`; `None` for
/// more than 9 decimals or a result beyond `u64`.
pub(crate) fn scaled(v: f64, decimals: usize) -> Option<(u64, u64)> {
    let pow = 10u64.checked_pow(u32::try_from(decimals).ok().filter(|&d| d <= 9)?)?;
    let bits = v.to_bits();
    let field = (bits >> 52) & 0x7ff;
    let frac = bits & ((1 << 52) - 1);
    let (mant, exp) = if field == 0 {
        (frac, -1074i64)
    } else {
        (frac | (1 << 52), field.cast_signed() - 1075)
    };
    // `mant 10^d` is below 2^83.
    let x = u128::from(mant) * u128::from(pow);
    let q = if exp >= 0 {
        if exp > 40 {
            return None;
        }
        x << exp
    } else if exp <= -128 {
        0
    } else {
        let sh = exp.unsigned_abs();
        let (whole, rem) = (x >> sh, x & ((1u128 << sh) - 1));
        let half = 1u128 << (sh - 1);
        whole + u128::from(rem > half || (rem == half && whole & 1 == 1))
    };
    Some((u64::try_from(q).ok()?, pow))
}

/// [`fixed`] by the formatter of `core`.
pub(crate) fn fixed_fmt(j: &mut JsonBuf, v: f64, decimals: usize) -> core::fmt::Result {
    let mut piece = JsonBuf::new();
    write!(piece, "{v:.decimals$}")?;
    let bytes = piece.as_bytes();
    let digits = bytes.get(1..).unwrap_or_default();
    let neg_zero = bytes.first() == Some(&b'-') && digits.iter().all(|&c| c == b'0' || c == b'.');
    let text = core::str::from_utf8(if neg_zero { digits } else { bytes })
        .map_err(|_| core::fmt::Error)?;
    j.write_str(text)
}

/// Writes `"key":` and `v` in the form `{:.4e}` of `core` (`1.2345e-3`, valid JSON), a
/// magnitude below `1e-30` (and `-0`) as `0.0000e0`, or `null` when it is not finite.
pub(crate) fn sci(j: &mut JsonBuf, key: &str, v: f64) -> core::fmt::Result {
    write!(j, "\"{key}\":")?;
    if !v.is_finite() {
        return j.write_str("null");
    }
    if v.abs() < 1e-30 {
        return j.write_str("0.0000e0");
    }
    write!(j, "{v:.4e}")
}

/// Writes `"key":` and `v` with `d` decimals ([`fixed`]), or `null`.
pub(crate) fn num(j: &mut JsonBuf, key: &str, v: f64, d: usize) -> core::fmt::Result {
    write!(j, "\"{key}\":")?;
    fixed(j, v, d)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit tests on the host")]
mod tests {
    use super::*;

    /// The text of the formatter of `core`, `-0` as `0`.
    fn reference(v: f64, d: usize) -> JsonBuf {
        let mut j = JsonBuf::new();
        fixed_fmt(&mut j, v, d).unwrap();
        j
    }

    #[test]
    fn integer_formatting_equals_the_formatter_of_core() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let check = |v: f64, d: usize| {
            let mut j = JsonBuf::new();
            fixed(&mut j, v, d).unwrap();
            assert_eq!(j.as_bytes(), reference(v, d).as_bytes(), "{v:e} to {d}");
        };
        for _ in 0..200_000 {
            let r = next();
            let d = (r % 10) as usize;
            // Random values of every scale up to 2^40, random bit patterns near them, and exact
            // ties `k / 2^s` at the rounding position.
            let scale = libm::exp2(((r >> 8) % 90) as f64 - 50.0);
            let u = (next() >> 11) as f64 / (1u64 << 53) as f64;
            let v = if r & 1 == 0 { -u * scale } else { u * scale };
            check(v, d);
            check(f64::from_bits(v.to_bits() ^ (next() & 0xff)), d);
            let tie = ((next() % 2_000_001) as f64 - 1e6 + 0.5) / 10f64.powi(d as i32);
            check(tie, d);
            check((next() % 4096) as f64 / 256.0 - 8.0, d);
        }
        for v in [
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            5e-324,
            -5e-324,
            0.5,
            1.5,
            2.5,
            -2.5,
            0.125,
            0.375,
            999.95,
            -999.95,
            4_294_967_296.0,
            -2_147_483_648.0,
            1e12,
            1.1e12,
        ] {
            for d in 0..=12 {
                check(v, d);
            }
        }
    }

    #[test]
    fn numbers_round_and_minus_zero_is_zero() {
        let mut j = JsonBuf::new();
        for (v, d) in [
            (-0.004, 2),
            (-0.0, 0),
            (-0.4, 0),
            (2.5, 0),
            (1.25, 1),
            (f64::NAN, 1),
        ] {
            fixed(&mut j, v, d).unwrap();
            j.write_char(' ').unwrap();
        }
        db(&mut j, "x", 1234.5).unwrap();
        hz(&mut j, "y", f64::INFINITY, 3).unwrap();
        assert_eq!(j.as_bytes(), b"0.00 0 0 2 1.2 null \"x\":999.9\"y\":null");
    }

    #[test]
    fn the_exponent_form_is_that_of_core() {
        let mut j = JsonBuf::new();
        for v in [
            1.2345e-3,
            -1.23456e-30,
            1e-31,
            -0.0,
            0.0,
            5.4e-1,
            3.12,
            f64::NAN,
            1e300,
        ] {
            sci(&mut j, "v", v).unwrap();
            j.write_char(' ').unwrap();
        }
        assert_eq!(
            j.as_bytes(),
            b"\"v\":1.2345e-3 \"v\":-1.2346e-30 \"v\":0.0000e0 \"v\":0.0000e0 \"v\":0.0000e0 \
              \"v\":5.4000e-1 \"v\":3.1200e0 \"v\":null \"v\":1.0000e300 "
        );
    }
}
