//! Integration tests of the facade `Sdrk`.

#![allow(
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::items_after_statements,
    clippy::too_many_lines
)]
use sdrk_kernels::kernels::basic::Scale;
use sdrk_kernels::{C32, CQ15, Error, Q15, Result, SampleType, Scalar, Sdrk, backend_for};

/// The kernels without a SIMD path at any level, shared with the gate of R013 in
/// `cargo xtask check cycles`.
#[allow(dead_code, reason = "the file also serves xtask, which uses the rest")]
#[path = "../../../tools/xtask/src/not_accelerated.rs"]
mod not_accelerated;

/// The name `backend_for` reports for the accelerated kernels.
const ACCEL: &str = if sdrk_kernels::SIMD_BACKEND {
    "simd"
} else {
    "scalar"
};

/// The two results agree to within `1e-5` of the largest magnitude (float kernels whose
/// accelerated variant forms its sums in a different order).
fn assert_close(want: &[f32], got: &[f32]) {
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        assert!((w - g).abs() <= 1e-5 * scale, "i={i} want={w} got={g}");
    }
    assert_eq!(want.len(), got.len());
}

fn flat(x: &[C32]) -> Vec<f32> {
    x.iter().flat_map(|v| [v.re, v.im]).collect()
}

fn lcg(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

#[test]
fn sdrk_matches_scalar() -> Result<()> {
    let mut s = 99u64;
    let c32: Vec<C32> = (0..1024)
        .map(|_| {
            C32::new(
                lcg(&mut s) as f32 / 1e9 - 2.0,
                lcg(&mut s) as f32 / 1e9 - 2.0,
            )
        })
        .collect();
    let (mut a, mut b) = (vec![C32::default(); 1024], vec![C32::default(); 1024]);
    Sdrk.scale(&c32, &mut a, 0.7)?;
    Scalar.scale(&c32, &mut b, 0.7)?;
    assert_eq!(a, b);

    let q: Vec<CQ15> = (0..1024)
        .map(|_| CQ15 {
            re: Q15(lcg(&mut s) as i16),
            im: Q15(lcg(&mut s) as i16),
        })
        .collect();
    let (mut a, mut b) = (vec![CQ15::default(); 1024], vec![CQ15::default(); 1024]);
    Sdrk.scale(&q, &mut a, Q15(-9999))?;
    Scalar.scale(&q, &mut b, Q15(-9999))?;
    assert_eq!(a, b);
    Ok(())
}

#[test]
fn facade_reports_length_mismatch() {
    let mut out = [C32::default(); 1];
    assert_eq!(
        Sdrk.scale(&[C32::default(); 2], &mut out, 1.0),
        Err(Error::LengthMismatch {
            expected: 2,
            got: 1
        })
    );
}

#[test]
fn backend_table() {
    assert_eq!(backend_for("scale", SampleType::C32), ACCEL);
    assert_eq!(backend_for("scale", SampleType::CQ15), ACCEL);
    assert_eq!(backend_for("scale", SampleType::F32), "none");
    assert_eq!(backend_for("scale", SampleType::Q15), "none");
    assert_eq!(backend_for("unknown", SampleType::C32), "none");
}

#[test]
fn sdrk_is_copy_default_send_sync() {
    fn assert_all<T: Copy + Default + Send + Sync>() {}
    assert_all::<Sdrk>();
}

#[test]
fn backend_table_lists_the_convert_rotate_fir_kernels() {
    for (kernel, ty) in [
        ("convert", SampleType::C32),
        ("convert", SampleType::CQ15),
        ("convert_real", SampleType::F32),
        ("convert_real", SampleType::Q15),
        ("rotate", SampleType::C32),
        ("rotate", SampleType::CQ15),
        ("fir", SampleType::C32),
        ("fir", SampleType::CQ15),
    ] {
        assert_eq!(backend_for(kernel, ty), ACCEL, "{kernel} {ty:?}");
    }
    assert_eq!(backend_for("convert", SampleType::F32), "none");
    assert_eq!(backend_for("convert_real", SampleType::C32), "none");
    assert_eq!(backend_for("rotate", SampleType::Q15), "none");
    assert_eq!(backend_for("fir", SampleType::F32), "none");
}

#[test]
fn the_convert_rotate_fir_kernels_agree_with_the_scalar() -> Result<()> {
    use sdrk_io::formats;
    use sdrk_kernels::kernels::convert::{Convert, ConvertReal};
    use sdrk_kernels::kernels::filter::{Fir, FirState};
    use sdrk_kernels::kernels::mix::{Nco, Rotate};

    let mut s = 4u64;
    let bytes: Vec<u8> = (0..256).map(|_| (lcg(&mut s) >> 24) as u8).collect();
    let (mut a, mut b) = (vec![C32::default(); 64], vec![C32::default(); 64]);
    assert_eq!(Sdrk.convert(&formats::CS16, &bytes, &mut a)?, 64);
    Scalar.convert(&formats::CS16, &bytes, &mut b)?;
    assert_eq!(a, b);
    let (mut a, mut b) = (vec![CQ15::default(); 64], vec![CQ15::default(); 64]);
    Sdrk.convert(&formats::CU8, &bytes[..128], &mut a)?;
    Scalar.convert(&formats::CU8, &bytes[..128], &mut b)?;
    assert_eq!(a, b);
    let (mut a, mut b) = ([0f32; 64], [0f32; 64]);
    Sdrk.convert_real(&formats::RS16, &bytes[..128], &mut a)?;
    Scalar.convert_real(&formats::RS16, &bytes[..128], &mut b)?;
    assert_eq!(a, b);
    let (mut a, mut b) = ([Q15(0); 64], [Q15(0); 64]);
    Sdrk.convert_real(&formats::RS16, &bytes[..128], &mut a)?;
    Scalar.convert_real(&formats::RS16, &bytes[..128], &mut b)?;
    assert_eq!(a, b);

    let c32: Vec<C32> = (0..200)
        .map(|_| C32::new(lcg(&mut s) as f32 / 4e9, lcg(&mut s) as f32 / 4e9))
        .collect();
    let (mut a, mut b) = (vec![C32::default(); 200], vec![C32::default(); 200]);
    let (mut na, mut nb) = (Nco::from_increment(1234567), Nco::from_increment(1234567));
    Sdrk.rotate(&mut na, &c32, &mut a)?;
    Scalar.rotate(&mut nb, &c32, &mut b)?;
    assert_close(&flat(&b), &flat(&a));
    assert_eq!(na, nb);

    let cq: Vec<CQ15> = (0..200)
        .map(|_| CQ15 {
            re: Q15(lcg(&mut s) as i16),
            im: Q15(lcg(&mut s) as i16),
        })
        .collect();
    let (mut a, mut b) = (vec![CQ15::default(); 200], vec![CQ15::default(); 200]);
    let (mut na, mut nb) = (Nco::from_increment(7654321), Nco::from_increment(7654321));
    Sdrk.rotate(&mut na, &cq, &mut a)?;
    Scalar.rotate(&mut nb, &cq, &mut b)?;
    assert_eq!((a, na), (b, nb));

    let taps = [0.1f32, 0.2, 0.4, 0.2, 0.1];
    let (mut sa, mut sb) = (
        FirState::<C32, _, _>::new(taps, [C32::default(); 4])?,
        FirState::<C32, _, _>::new(taps, [C32::default(); 4])?,
    );
    let (mut a, mut b) = (vec![C32::default(); 200], vec![C32::default(); 200]);
    Sdrk.fir(&mut sa, &c32, &mut a)?;
    Scalar.fir(&mut sb, &c32, &mut b)?;
    assert_close(&flat(&b), &flat(&a));
    assert_eq!(sa.history(), sb.history());

    let taps = [Q15(1000), Q15(-2000), Q15(30000)];
    let (mut sa, mut sb) = (
        FirState::<CQ15, _, _>::new(taps, [CQ15::default(); 2])?,
        FirState::<CQ15, _, _>::new(taps, [CQ15::default(); 2])?,
    );
    let (mut a, mut b) = (vec![CQ15::default(); 200], vec![CQ15::default(); 200]);
    Sdrk.fir(&mut sa, &cq, &mut a)?;
    Scalar.fir(&mut sb, &cq, &mut b)?;
    assert_eq!((a, sa.history()), (b, sb.history()));
    Ok(())
}

#[test]
fn backend_table_lists_the_receive_kernels() {
    for (kernel, ty) in [
        ("fir_decimate", SampleType::C32),
        ("fir_decimate", SampleType::CQ15),
        ("resample", SampleType::C32),
        ("resample", SampleType::CQ15),
        ("quad_demod", SampleType::C32),
        ("quad_demod", SampleType::CQ15),
        ("mag_sq", SampleType::C32),
        ("mag_sq", SampleType::CQ15),
        ("mag", SampleType::C32),
        ("mag", SampleType::CQ15),
        ("agc", SampleType::C32),
        ("biquad", SampleType::C32),
        ("biquad", SampleType::CQ15),
        ("biquad_real", SampleType::F32),
        ("biquad_real", SampleType::Q15),
        ("window", SampleType::C32),
        ("window", SampleType::CQ15),
        ("power_db", SampleType::F32),
        ("power_db", SampleType::Q15),
        ("resample_real", SampleType::F32),
        ("resample_real", SampleType::Q15),
        ("deemphasis", SampleType::F32),
        ("dc_block", SampleType::C32),
        ("dc_block_real", SampleType::F32),
    ] {
        assert_eq!(backend_for(kernel, ty), ACCEL, "{kernel} {ty:?}");
    }
    for (kernel, ty) in [
        ("deemphasis", SampleType::Q15),
        ("dc_block", SampleType::CQ15),
        ("squelch", SampleType::C32),
        ("squelch", SampleType::CQ15),
        ("dc_block_real", SampleType::Q15),
        ("agc", SampleType::CQ15),
    ] {
        assert_eq!(backend_for(kernel, ty), "scalar", "{kernel} {ty:?}");
    }
    assert_eq!(backend_for("fir_decimate", SampleType::F32), "none");
    assert_eq!(backend_for("deemphasis", SampleType::C32), "none");
    assert_eq!(backend_for("squelch", SampleType::F32), "none");
    assert_eq!(backend_for("agc", SampleType::F32), "none");
    assert_eq!(backend_for("biquad", SampleType::F32), "none");
    assert_eq!(backend_for("biquad_real", SampleType::C32), "none");
    assert_eq!(backend_for("dc_block_real", SampleType::C32), "none");
    assert_eq!(backend_for("resample_real", SampleType::C32), "none");
    assert_eq!(backend_for("power_db", SampleType::CQ15), "none");
}

#[test]
fn backend_table_lists_the_halfband_kernels() {
    for (kernel, ty) in [
        ("halfband_decimate", SampleType::C32),
        ("halfband_decimate", SampleType::CQ15),
        ("halfband_decimate_real", SampleType::F32),
        ("halfband_decimate_real", SampleType::Q15),
        ("real_to_complex", SampleType::C32),
        ("real_to_complex", SampleType::CQ15),
    ] {
        assert_eq!(backend_for(kernel, ty), ACCEL, "{kernel} {ty:?}");
    }
    assert_eq!(backend_for("halfband_decimate", SampleType::F32), "none");
    assert_eq!(
        backend_for("halfband_decimate_real", SampleType::C32),
        "none"
    );
    assert_eq!(backend_for("real_to_complex", SampleType::F32), "none");
}

#[test]
fn backend_table_lists_the_stereo_kernels() {
    // The pilot loop is a per-sample recursion and stays with the scalar.
    for (kernel, ty) in [
        ("stereo_pll", SampleType::F32),
        ("stereo_pll", SampleType::Q15),
    ] {
        assert_eq!(backend_for(kernel, ty), "scalar", "{kernel} {ty:?}");
    }
    for (kernel, ty) in [
        ("stereo_matrix", SampleType::C32),
        ("stereo_matrix", SampleType::CQ15),
    ] {
        assert_eq!(backend_for(kernel, ty), ACCEL, "{kernel} {ty:?}");
    }
    assert_eq!(backend_for("stereo_pll", SampleType::C32), "none");
    assert_eq!(backend_for("stereo_matrix", SampleType::F32), "none");
}

#[test]
fn backend_table_lists_preemph_limit() {
    // Both the pre-emphasis and the envelope are per-sample recursions: not accelerated.
    for (kernel, ty) in [
        ("preemph_limit", SampleType::F32),
        ("preemph_limit", SampleType::Q15),
    ] {
        assert_eq!(backend_for(kernel, ty), "scalar", "{kernel} {ty:?}");
    }
    assert_eq!(backend_for("preemph_limit", SampleType::C32), "none");
    assert_eq!(backend_for("preemph_limit", SampleType::CQ15), "none");
}

#[test]
fn backend_table_lists_the_noise_reduction_kernels() {
    // The noise blanker and the automatic notch are per-sample recursions: not accelerated.
    for (kernel, ty) in [
        ("noise_blank", SampleType::C32),
        ("noise_blank", SampleType::CQ15),
        ("auto_notch", SampleType::F32),
    ] {
        assert_eq!(backend_for(kernel, ty), "scalar", "{kernel} {ty:?}");
    }
    assert_eq!(backend_for("noise_blank", SampleType::F32), "none");
    assert_eq!(backend_for("auto_notch", SampleType::Q15), "none");
    assert_eq!(backend_for("auto_notch", SampleType::C32), "none");
}

#[test]
fn backend_table_lists_symbol_sync() {
    // The timing loop is a recursion over the strobes: not accelerated.
    for ty in [SampleType::C32, SampleType::F32] {
        assert_eq!(backend_for("symbol_sync", ty), "scalar", "{ty:?}");
    }
    assert_eq!(backend_for("symbol_sync", SampleType::CQ15), "none");
    assert_eq!(backend_for("symbol_sync", SampleType::Q15), "none");
}

#[test]
fn backend_table_lists_differential_detect() {
    assert_eq!(backend_for("differential_detect", SampleType::C32), ACCEL);
    assert_eq!(backend_for("differential_detect", SampleType::CQ15), "none");
}

#[test]
fn differential_detect_gives_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::differential::{DifferentialDetect, DifferentialState};

    let mut rng = 934u64;
    let mut value = || lcg(&mut rng) as f32 / 2_147_483_648.0 - 1.0;
    let x: Vec<C32> = (0..1001).map(|_| C32::new(value(), value())).collect();
    let mut a = DifferentialState::new(3, 7, [C32::default(); 21])?;
    let mut b = a.clone();
    let (mut ya, mut yb) = (vec![C32::default(); 1001], vec![C32::default(); 1001]);
    Sdrk.differential_detect(&mut a, &x, &mut ya)?;
    Scalar.differential_detect(&mut b, &x, &mut yb)?;
    assert_eq!(flat(&ya), flat(&yb));
    assert_eq!(a.history(), b.history());
    Ok(())
}

#[test]
fn backend_table_lists_differential_encode() {
    assert_eq!(backend_for("differential_encode", SampleType::C32), ACCEL);
    assert_eq!(backend_for("differential_encode", SampleType::CQ15), "none");
}

#[test]
fn differential_encode_gives_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::differential_encode::{
        DifferentialEncode, DifferentialEncodeState, FRAME_START,
    };

    let mut rng = 994u64;
    let mut value = || lcg(&mut rng) as f32 / 2_147_483_648.0 - 1.0;
    let x: Vec<C32> = (0..1001).map(|_| C32::new(value(), value())).collect();
    let start: Vec<C32> = (0..77).map(|_| C32::new(value(), value())).collect();
    let tags: Vec<u32> = (0..13)
        .map(|k| if k == 6 { FRAME_START } else { k })
        .collect();
    let mut a = DifferentialEncodeState::with_start(77, &start[..], [C32::default(); 77])?;
    let mut b = a.clone();
    let (mut ya, mut yb) = (vec![C32::default(); 1001], vec![C32::default(); 1001]);
    Sdrk.differential_encode(&mut a, &tags, &x, &mut ya)?;
    Scalar.differential_encode(&mut b, &tags, &x, &mut yb)?;
    assert_eq!(flat(&ya), flat(&yb));
    assert_eq!(a.last(), b.last());
    Ok(())
}

#[test]
fn backend_table_lists_moving_sum() {
    assert_eq!(backend_for("moving_sum", SampleType::F32), ACCEL);
    assert_eq!(backend_for("moving_sum", SampleType::C32), ACCEL);
    assert_eq!(backend_for("moving_sum", SampleType::CQ15), "none");
}

#[test]
fn moving_sum_gives_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};

    let mut rng = 934u64;
    let mut value = || lcg(&mut rng) as f32 / 2_147_483_648.0 - 1.0;
    let x: Vec<C32> = (0..1001).map(|_| C32::new(value(), value())).collect();
    let mut a = MovingSumState::new(100, MovingSumOutput::Mean, 3, [C32::default(); 100])?;
    let mut b = a.clone();
    let (mut ya, mut yb) = (vec![C32::default(); 333], vec![C32::default(); 333]);
    let p = Sdrk.moving_sum(&mut a, &x, &mut ya)?;
    assert_eq!(Scalar.moving_sum(&mut b, &x, &mut yb)?, p);
    assert_eq!(flat(&ya), flat(&yb));
    assert_eq!(a.history(), b.history());

    let x = flat(&x);
    let mut a = MovingSumState::new(100, MovingSumOutput::Sum, 1, [0.0f32; 100])?;
    let mut b = a.clone();
    let (mut ya, mut yb) = (vec![0.0f32; 2002], vec![0.0f32; 2002]);
    Sdrk.moving_sum(&mut a, &x, &mut ya)?;
    Scalar.moving_sum(&mut b, &x, &mut yb)?;
    assert_eq!(ya, yb);
    Ok(())
}

#[test]
fn iq_moments_gives_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::iq_moments::{IqMoments, IqMomentsParams};

    assert_eq!(backend_for("iq_moments", SampleType::C32), ACCEL);
    assert_eq!(backend_for("iq_moments", SampleType::CQ15), ACCEL);
    let mut rng = 1121u64;
    let mut value = || lcg(&mut rng) as f32 / 2_147_483_648.0 - 1.0;
    let x: Vec<C32> = (0..1001).map(|_| C32::new(value(), value())).collect();
    let p = IqMomentsParams::<C32> {
        shift: 0.6,
        scale: 1.0 / 0.6,
        clip: 0.99,
    };
    for n in [0usize, 1, 7, 8, 9, 1001] {
        let (a, b) = (
            Sdrk.iq_moments(&x[..n], &p)?,
            Scalar.iq_moments(&x[..n], &p)?,
        );
        assert_eq!(a, b, "{n}");
    }
    let y: Vec<CQ15> = x
        .iter()
        .map(|v| CQ15 {
            re: Q15((v.re * 32767.0) as i16),
            im: Q15((v.im * 32767.0) as i16),
        })
        .collect();
    let q = IqMomentsParams::<CQ15> {
        shift: 0.6,
        scale: 1.0 / 0.6,
        clip: 32440,
    };
    for n in [0usize, 1, 7, 8, 9, 1001] {
        assert_eq!(
            Sdrk.iq_moments(&y[..n], &q)?,
            Scalar.iq_moments(&y[..n], &q)?,
            "{n}"
        );
    }
    Ok(())
}

#[test]
fn backend_table_lists_gauss_noise() {
    // The inverse-CDF noise has a lane-parallel path on every SIMD level, with the bits of the
    // scalar.
    for ty in [
        SampleType::C32,
        SampleType::CQ15,
        SampleType::F32,
        SampleType::Q15,
    ] {
        assert_eq!(backend_for("gauss_noise", ty), ACCEL, "{ty:?}");
    }
}

#[test]
fn gauss_noise_gives_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::noise::{GaussNoise, GaussNoiseState};

    let mut a = GaussNoiseState::new(680, 1, 0.5)?;
    let mut b = a;
    let (mut ya, mut yb) = (vec![C32::default(); 1000], vec![C32::default(); 1000]);
    Sdrk.gauss_noise(&mut a, &mut ya)?;
    Scalar.gauss_noise(&mut b, &mut yb)?;
    assert_eq!(flat(&ya), flat(&yb));
    assert_eq!(a, b);

    let mut a = GaussNoiseState::new(681, 7, 0.6)?;
    a.seek(1_000_000_007);
    let mut b = a;
    let (mut qa, mut qb) = (vec![CQ15::default(); 1000], vec![CQ15::default(); 1000]);
    Sdrk.gauss_noise(&mut a, &mut qa)?;
    Scalar.gauss_noise(&mut b, &mut qb)?;
    assert_eq!(qa, qb);
    assert_eq!(a, b);

    let mut a = GaussNoiseState::new(682, 1, 1.0)?;
    let mut b = a;
    let (mut ra, mut rb) = (vec![0.0f32; 1000], vec![0.0f32; 1000]);
    Sdrk.gauss_noise(&mut a, &mut ra)?;
    Scalar.gauss_noise(&mut b, &mut rb)?;
    assert_eq!(
        ra.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        rb.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(a, b);

    let mut a = GaussNoiseState::new(684, 3, 0.6)?;
    let mut b = a;
    let (mut sa, mut sb) = (vec![Q15(0); 1000], vec![Q15(0); 1000]);
    Sdrk.gauss_noise(&mut a, &mut sa)?;
    Scalar.gauss_noise(&mut b, &mut sb)?;
    assert_eq!(sa, sb);
    assert_eq!(a, b);
    // A type change is refused through the facade as well.
    assert!(matches!(
        Sdrk.gauss_noise(&mut a, &mut ra),
        Err(Error::InvalidState(_))
    ));
    Ok(())
}

#[test]
fn backend_table_lists_scramble() {
    // `scramble` has SIMD paths on every level.
    for ty in [SampleType::C32, SampleType::CQ15] {
        assert_eq!(backend_for("scramble", ty), ACCEL, "{ty:?}");
    }
    assert_eq!(backend_for("scramble", SampleType::F32), "none");
    assert_eq!(backend_for("scramble", SampleType::Q15), "none");
}

#[test]
fn scramble_gives_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::scramble::Scramble;

    let x: Vec<C32> = (0..1000)
        .map(|i| C32::new((i as f32 * 0.37).sin(), (i as f32 * 0.11).cos()))
        .collect();
    let xq: Vec<CQ15> = (0..1000)
        .map(|i| CQ15 {
            re: Q15((i * 977 % 65536 - 32768) as i16),
            im: Q15((i * 331 % 65536 - 32768) as i16),
        })
        .collect();
    let p: Vec<u8> = (0..1000).map(|i| (i * 73 % 256) as u8).collect();
    for bits in 1..=8 {
        for inverse in [false, true] {
            let (mut ya, mut yb) = (vec![C32::default(); 1000], vec![C32::default(); 1000]);
            Sdrk.scramble(&x, &p, bits, inverse, &mut ya)?;
            Scalar.scramble(&x, &p, bits, inverse, &mut yb)?;
            assert_eq!(flat(&ya), flat(&yb));
            let (mut qa, mut qb) = (vec![CQ15::default(); 1000], vec![CQ15::default(); 1000]);
            Sdrk.scramble(&xq, &p, bits, inverse, &mut qa)?;
            Scalar.scramble(&xq, &p, bits, inverse, &mut qb)?;
            assert_eq!(qa, qb);
        }
    }
    assert!(matches!(
        Sdrk.scramble(&x, &p, 9, false, &mut vec![C32::default(); 1000]),
        Err(Error::InvalidParameter(_))
    ));
    Ok(())
}

#[test]
fn backend_table_lists_xcorr_fft() {
    // `xcorr_fft` (`C32` only) runs on the SIMD backend where the build has it (K-xcorr_fft-6).
    assert_eq!(backend_for("xcorr_fft", SampleType::C32), ACCEL);
    for ty in [SampleType::CQ15, SampleType::F32, SampleType::Q15] {
        assert_eq!(backend_for("xcorr_fft", ty), "none", "{ty:?}");
    }
}

#[test]
fn xcorr_fft_agrees_with_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::fft::{Direction, Fft, FftPlan, Scaling};
    use sdrk_kernels::kernels::xcorr::{XcorrFft, XcorrFftState};

    type State = XcorrFftState<C32, Vec<C32>, Vec<C32>, Vec<C32>, Vec<C32>>;
    /// A state whose `H` comes from `fft`, the FFT of the implementation that runs it.
    fn state(fft: &impl Fft<C32>, taps: &[C32]) -> Result<State> {
        XcorrFftState::new(
            fft,
            taps,
            vec![C32::default(); 256],
            vec![C32::default(); 99],
            vec![C32::default(); 256],
            FftPlan::new(256, vec![C32::default(); 128])?,
        )
    }

    let taps: Vec<C32> = (0..100)
        .map(|i| C32::new((i as f32 * 0.21).cos(), (i as f32 * 0.17).sin()))
        .collect();
    let x: Vec<C32> = (0..1000)
        .map(|i| C32::new((i as f32 * 0.37).sin(), (i as f32 * 0.11).cos()))
        .collect();
    let (mut a, mut b) = (state(&Sdrk, &taps)?, state(&Scalar, &taps)?);
    // `H` of the facade's state is the facade's forward FFT of the padded taps bit for bit.
    let mut h = vec![C32::default(); 256];
    h[..100].copy_from_slice(&taps);
    Sdrk.fft(
        &FftPlan::new(256, vec![C32::default(); 128])?,
        &mut h,
        Direction::Forward,
        Scaling::Default,
    )?;
    let bits = |x: &[C32]| flat(x).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(a.spectrum()), bits(&h));
    let (mut ya, mut yb) = (vec![C32::default(); 1000], vec![C32::default(); 1000]);
    let pa = Sdrk.xcorr_fft(&mut a, &x, &mut ya)?;
    let pb = Scalar.xcorr_fft(&mut b, &x, &mut yb)?;
    assert_eq!(pa, pb);
    assert_eq!(pa.consumed, 157 * 6);
    // Tolerance: the FFT of the SIMD level differs from the scalar's, in `H` and in
    // every block; the history is a copy of input samples on every backend.
    assert_close(&flat(&yb), &flat(&ya));
    assert_eq!(flat(a.history()), flat(b.history()));
    Ok(())
}

#[test]
fn backend_table_lists_costas() {
    // The carrier loop is a recursion over the symbols: not accelerated (`C32` only).
    assert_eq!(backend_for("costas", SampleType::C32), "scalar");
    for ty in [SampleType::CQ15, SampleType::F32, SampleType::Q15] {
        assert_eq!(backend_for("costas", ty), "none", "{ty:?}");
    }
}

#[test]
fn costas_gives_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::costas::{Costas, CostasConstellation, CostasState};

    let mut seed = 559u64;
    // QPSK symbols with a carrier offset of 0.003 cycles per symbol, a start phase and noise.
    let input: Vec<C32> = (0..3000)
        .map(|k| {
            let b = lcg(&mut seed);
            let n1 = (lcg(&mut seed) as f32 / u32::MAX as f32 - 0.5) * 0.2;
            let n2 = (lcg(&mut seed) as f32 / u32::MAX as f32 - 0.5) * 0.2;
            let r = core::f32::consts::FRAC_1_SQRT_2;
            let re = if b & 1 == 0 { r } else { -r };
            let im = if b & 2 == 0 { r } else { -r };
            let (s, c) = (0.7 + 0.003 * core::f32::consts::TAU * k as f32).sin_cos();
            C32::new(re * c - im * s + n1, re * s + im * c + n2)
        })
        .collect();
    for c in [
        CostasConstellation::Bpsk,
        CostasConstellation::Qpsk,
        CostasConstellation::Qam16,
    ] {
        let mut a = CostasState::new(c, 0.03, 0.75, 0.05)?;
        let mut b = a;
        let (mut ya, mut yb) = (vec![C32::default(); 3000], vec![C32::default(); 3000]);
        Sdrk.costas(&mut a, &input, &mut ya)?;
        Scalar.costas(&mut b, &input, &mut yb)?;
        assert_eq!(flat(&ya), flat(&yb));
        assert_eq!(a, b);
    }
    Ok(())
}

#[test]
fn symbol_sync_gives_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::symbol_sync::{SymbolSync, SymbolSyncState, Ted};

    let mut seed = 38u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 0.2 - 0.1
    };
    // Symbols +-1 held for 4.1 samples on average, with noise.
    let c32: Vec<C32> = (0..3000)
        .map(|n| {
            let k = (f64::from(n) / 4.1) as u32;
            let s = |b: u32| {
                if (k.wrapping_mul(2_654_435_761) >> b) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                }
            };
            C32::new(s(7) + next(), s(13) + next())
        })
        .collect();
    let real: Vec<f32> = c32.iter().map(|x| x.re).collect();
    for ted in [Ted::Gardner, Ted::MuellerMuller] {
        let mut a = SymbolSyncState::<C32>::new(
            4.1,
            ted,
            0.01,
            core::f64::consts::FRAC_1_SQRT_2,
            0.005,
            1.0,
        )?;
        let mut b = a;
        let (mut ya, mut yb) = (vec![C32::default(); 800], vec![C32::default(); 800]);
        let pa = Sdrk.symbol_sync(&mut a, &c32, &mut ya)?;
        let pb = Scalar.symbol_sync(&mut b, &c32, &mut yb)?;
        assert_eq!(pa, pb);
        assert_eq!(flat(&ya), flat(&yb));
        assert_eq!(a, b);
        let mut a = SymbolSyncState::<f32>::new(
            4.1,
            ted,
            0.01,
            core::f64::consts::FRAC_1_SQRT_2,
            0.005,
            1.0,
        )?;
        let mut b = a;
        let (mut ya, mut yb) = (vec![0.0f32; 800], vec![0.0f32; 800]);
        let pa = Sdrk.symbol_sync(&mut a, &real, &mut ya)?;
        let pb = Scalar.symbol_sync(&mut b, &real, &mut yb)?;
        assert_eq!(pa, pb);
        assert!(pa.produced > 700);
        assert_eq!(
            ya.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            yb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
fn the_noise_reduction_kernels_give_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::Rate;
    use sdrk_kernels::kernels::auto_notch::{AutoNotch, AutoNotchState};
    use sdrk_kernels::kernels::noise_blank::{NoiseBlank, NoiseBlankState};

    let mut seed = 33u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 0.2 - 0.1
    };
    let mut c32: Vec<C32> = (0..3000).map(|_| C32::new(next(), next())).collect();
    for n in (100..3000).step_by(400) {
        c32[n] = C32::new(0.9, -0.9);
    }
    let cq15: Vec<CQ15> = c32.iter().map(|&x| CQ15::from_c32(x)).collect();
    let rate = Rate::hz(48_000)?;
    let mut a = NoiseBlankState::<C32, _>::new(15.0, 0.01, 0.0002, vec![C32::default(); 5], rate)?;
    let mut b = a.clone();
    let (mut ya, mut yb) = (vec![C32::default(); 3000], vec![C32::default(); 3000]);
    Sdrk.noise_blank(&mut a, &c32, &mut ya)?;
    Scalar.noise_blank(&mut b, &c32, &mut yb)?;
    assert_eq!(flat(&ya), flat(&yb));
    assert!(a.blanked() > 0);
    let mut a =
        NoiseBlankState::<CQ15, _>::new(15.0, 0.01, 0.0002, vec![CQ15::default(); 5], rate)?;
    let mut b = a.clone();
    let (mut ya, mut yb) = (vec![CQ15::default(); 3000], vec![CQ15::default(); 3000]);
    Sdrk.noise_blank(&mut a, &cq15, &mut ya)?;
    Scalar.noise_blank(&mut b, &cq15, &mut yb)?;
    assert_eq!(ya, yb);
    let audio: Vec<f32> = c32.iter().map(|x| x.re).collect();
    let mut a = AutoNotchState::new(vec![0.0f32; 32], vec![0.0f32; 40], 8, 0.01)?;
    let mut b = a.clone();
    let (mut ya, mut yb) = (vec![0.0f32; 3000], vec![0.0f32; 3000]);
    Sdrk.auto_notch(&mut a, &audio, &mut ya)?;
    Scalar.auto_notch(&mut b, &audio, &mut yb)?;
    assert_eq!(
        ya.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        yb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn the_receive_kernels_agree_with_the_scalar() -> Result<()> {
    use sdrk_kernels::Rate;
    use sdrk_kernels::kernels::decim::work_len;
    use sdrk_kernels::kernels::decim::{
        FirDecimState, FirDecimate, Resample, ResampleReal, ResampleRealState, ResampleState,
    };
    use sdrk_kernels::kernels::demod::{
        DcBlock, DcBlockState, Deemphasis, DeemphasisState, QuadDemod, QuadDemodState,
    };
    use sdrk_kernels::kernels::spectrum::{MagSq, PowerDb, Window};

    let mut s = 8u64;
    let c32: Vec<C32> = (0..200)
        .map(|_| {
            C32::new(
                lcg(&mut s) as f32 / 4e9 - 0.5,
                lcg(&mut s) as f32 / 4e9 - 0.5,
            )
        })
        .collect();
    let cq: Vec<CQ15> = (0..200)
        .map(|_| CQ15 {
            re: Q15(lcg(&mut s) as i16),
            im: Q15(lcg(&mut s) as i16),
        })
        .collect();
    let taps = [0.1f32, 0.2, 0.4, 0.2, 0.1];
    let tapsq = [Q15(1000), Q15(-2000), Q15(30000)];

    let (mut sa, mut sb) = (
        FirDecimState::<C32, _, _>::new(taps, [C32::default(); 4], 3)?,
        FirDecimState::<C32, _, _>::new(taps, [C32::default(); 4], 3)?,
    );
    let (mut a, mut b) = (vec![C32::default(); 200], vec![C32::default(); 200]);
    let (pa, pb) = (
        Sdrk.fir_decimate(&mut sa, &c32, &mut a)?,
        Scalar.fir_decimate(&mut sb, &c32, &mut b)?,
    );
    assert_eq!(pa, pb);
    assert_close(&flat(&b[..pb.produced]), &flat(&a[..pa.produced]));
    assert_eq!(sa.history(), sb.history());
    let (mut sa, mut sb) = (
        FirDecimState::<CQ15, _, _>::new(tapsq, [CQ15::default(); 2], 4)?,
        FirDecimState::<CQ15, _, _>::new(tapsq, [CQ15::default(); 2], 4)?,
    );
    let (mut a, mut b) = (vec![CQ15::default(); 200], vec![CQ15::default(); 200]);
    let (pa, pb) = (
        Sdrk.fir_decimate(&mut sa, &cq, &mut a)?,
        Scalar.fir_decimate(&mut sb, &cq, &mut b)?,
    );
    assert_eq!((pa, a), (pb, b));

    let (mut sa, mut sb) = (
        ResampleState::<C32, _, _, _>::new(taps, [C32::default(); 2], [0.0f32; 0], 3, 2)?,
        ResampleState::<C32, _, _, _>::new(taps, [C32::default(); 2], [0.0f32; 0], 3, 2)?,
    );
    let (mut a, mut b) = (vec![C32::default(); 400], vec![C32::default(); 400]);
    let (pa, pb) = (
        Sdrk.resample(&mut sa, &c32, &mut a)?,
        Scalar.resample(&mut sb, &c32, &mut b)?,
    );
    assert_eq!(pa, pb);
    assert_close(&flat(&b[..pb.produced]), &flat(&a[..pa.produced]));
    assert_eq!(sa.phase(), sb.phase());
    let work_1 = vec![Q15(0); work_len::<CQ15>(tapsq.len(), 3)];
    let work = vec![Q15(0); work_len::<CQ15>(tapsq.len(), 3)];
    let (mut sa, mut sb) = (
        ResampleState::<CQ15, _, _, _>::new(tapsq, [CQ15::default(); 1], work, 3, 2)?,
        ResampleState::<CQ15, _, _, _>::new(tapsq, [CQ15::default(); 1], work_1, 3, 2)?,
    );
    let (mut a, mut b) = (vec![CQ15::default(); 400], vec![CQ15::default(); 400]);
    let (pa, pb) = (
        Sdrk.resample(&mut sa, &cq, &mut a)?,
        Scalar.resample(&mut sb, &cq, &mut b)?,
    );
    assert_eq!((pa, a), (pb, b));
    let xr: Vec<f32> = c32.iter().map(|v| v.re).collect();
    let (mut sa, mut sb) = (
        ResampleRealState::<f32, _, _, _>::new(taps, [0f32; 5], [0.0f32; 0], 1, 2)?,
        ResampleRealState::<f32, _, _, _>::new(taps, [0f32; 5], [0.0f32; 0], 1, 2)?,
    );
    let (mut a, mut b) = (vec![0f32; 200], vec![0f32; 200]);
    let (pa, pb) = (
        Sdrk.resample_real(&mut sa, &xr, &mut a)?,
        Scalar.resample_real(&mut sb, &xr, &mut b)?,
    );
    assert_eq!(pa, pb);
    assert_close(&b[..pb.produced], &a[..pa.produced]);
    assert_eq!(sa.phase(), sb.phase());
    let xq: Vec<Q15> = cq.iter().map(|v| v.re).collect();
    let work_3 = vec![Q15(0); work_len::<Q15>(tapsq.len(), 1)];
    let work = vec![Q15(0); work_len::<Q15>(tapsq.len(), 1)];
    let (mut sa, mut sb) = (
        ResampleRealState::<Q15, _, _, _>::new(tapsq, [Q15(0); 3], work, 1, 2)?,
        ResampleRealState::<Q15, _, _, _>::new(tapsq, [Q15(0); 3], work_3, 1, 2)?,
    );
    let (mut a, mut b) = (vec![Q15(0); 200], vec![Q15(0); 200]);
    let (pa, pb) = (
        Sdrk.resample_real(&mut sa, &xq, &mut a)?,
        Scalar.resample_real(&mut sb, &xq, &mut b)?,
    );
    assert_eq!((pa, a), (pb, b));

    let (mut sa, mut sb) = (QuadDemodState::<C32>::new(), QuadDemodState::<C32>::new());
    let (mut a, mut b) = (vec![0f32; 200], vec![0f32; 200]);
    Sdrk.quad_demod(&mut sa, &c32, &mut a, 0.7)?;
    Scalar.quad_demod(&mut sb, &c32, &mut b, 0.7)?;
    assert_close(&b, &a);
    assert_eq!(sa, sb);
    let (mut sa, mut sb) = (QuadDemodState::<CQ15>::new(), QuadDemodState::<CQ15>::new());
    let (mut a, mut b) = (vec![Q15(0); 200], vec![Q15(0); 200]);
    Sdrk.quad_demod(&mut sa, &cq, &mut a, Q15(20000))?;
    Scalar.quad_demod(&mut sb, &cq, &mut b, Q15(20000))?;
    for (w, g) in b.iter().zip(&a) {
        assert!((i32::from(w.0) - i32::from(g.0)).abs() <= 2);
    }
    assert_eq!(sa, sb);

    let rate = Rate::hz(48_000)?;
    let (mut sa, mut sb) = (
        DeemphasisState::<f32>::new(50e-6, rate)?,
        DeemphasisState::<f32>::new(50e-6, rate)?,
    );
    // `f32`/`C32` `deemphasis` and `dc_block` are tolerance kernels of the SIMD backend
    // (maintainer decision of 2026-10-29): close to the scalar, not its bits.
    let (mut a, mut b) = (vec![0f32; 200], vec![0f32; 200]);
    Sdrk.deemphasis(&mut sa, &xr, &mut a)?;
    Scalar.deemphasis(&mut sb, &xr, &mut b)?;
    assert_close(&b, &a);
    assert_close(&[sb.last()], &[sa.last()]);
    let (mut sa, mut sb) = (
        DeemphasisState::<Q15>::new(50e-6, rate)?,
        DeemphasisState::<Q15>::new(50e-6, rate)?,
    );
    let (mut a, mut b) = (vec![Q15(0); 200], vec![Q15(0); 200]);
    Sdrk.deemphasis(&mut sa, &xq, &mut a)?;
    Scalar.deemphasis(&mut sb, &xq, &mut b)?;
    assert_eq!((a, sa), (b, sb));

    let (mut sa, mut sb) = (
        DcBlockState::<C32>::new(0.99)?,
        DcBlockState::<C32>::new(0.99)?,
    );
    let (mut a, mut b) = (vec![C32::default(); 200], vec![C32::default(); 200]);
    Sdrk.dc_block(&mut sa, &c32, &mut a)?;
    Scalar.dc_block(&mut sb, &c32, &mut b)?;
    assert_close(&flat(&b), &flat(&a));
    assert_eq!(sa.x_prev(), sb.x_prev());
    assert_close(&flat(&[sb.y_prev()]), &flat(&[sa.y_prev()]));
    let (mut sa, mut sb) = (
        DcBlockState::<CQ15>::new(Q15(32000))?,
        DcBlockState::<CQ15>::new(Q15(32000))?,
    );
    let (mut a, mut b) = (vec![CQ15::default(); 200], vec![CQ15::default(); 200]);
    Sdrk.dc_block(&mut sa, &cq, &mut a)?;
    Scalar.dc_block(&mut sb, &cq, &mut b)?;
    assert_eq!((a, sa), (b, sb));

    let (mut a, mut b) = (vec![C32::default(); 200], vec![C32::default(); 200]);
    Sdrk.window(&c32, &mut a, &xr)?;
    Scalar.window(&c32, &mut b, &xr)?;
    assert_eq!(a, b);
    let (mut a, mut b) = (vec![CQ15::default(); 200], vec![CQ15::default(); 200]);
    Sdrk.window(&cq, &mut a, &xq)?;
    Scalar.window(&cq, &mut b, &xq)?;
    assert_eq!(a, b);
    let (mut a, mut b) = (vec![0f32; 200], vec![0f32; 200]);
    Sdrk.mag_sq(&c32, &mut a)?;
    Scalar.mag_sq(&c32, &mut b)?;
    // No multiply-add, so bit-exact also in the relaxed WASM build.
    assert_eq!(a, b);
    let (mut a, mut b) = (vec![Q15(0); 200], vec![Q15(0); 200]);
    Sdrk.mag_sq(&cq, &mut a)?;
    Scalar.mag_sq(&cq, &mut b)?;
    assert_eq!(a, b);
    let p: Vec<f32> = xr.iter().map(|v| v * v).collect();
    let (mut a, mut b) = (vec![0f32; 200], vec![0f32; 200]);
    Sdrk.power_db(&p, &mut a, 3.0)?;
    Scalar.power_db(&p, &mut b, 3.0)?;
    assert_eq!(a, b);
    Sdrk.power_db(&xq, &mut a, 3.0)?;
    Scalar.power_db(&xq, &mut b, 3.0)?;
    assert_eq!(a, b);
    Ok(())
}

#[test]
fn the_dot_kernels_delegate_to_the_accelerated_backend() -> Result<()> {
    use sdrk_kernels::kernels::dot::{Dot, DotReal};
    for (kernel, ty) in [
        ("dot", SampleType::C32),
        ("dot", SampleType::CQ15),
        ("dot_real", SampleType::F32),
        ("dot_real", SampleType::Q15),
    ] {
        assert_eq!(backend_for(kernel, ty), ACCEL, "{kernel} {ty:?}");
    }
    assert_eq!(backend_for("dot", SampleType::F32), "none");
    assert_eq!(backend_for("dot_real", SampleType::C32), "none");
    // Exact sums: the accelerated `C32` sum (another order) gives the same bits.
    let x = [C32::new(1.0, 2.0), C32::new(3.0, -1.0)];
    let taps = [0.5f32, 2.0];
    assert_eq!(Sdrk.dot(&x, &taps)?, Scalar.dot(&x, &taps)?);
    let q = [Q15(16384), Q15(-8192)];
    assert_eq!(Sdrk.dot_real(&q, &q)?, Scalar.dot_real(&q, &q)?);
    let xq = [CQ15 {
        re: Q15(1000),
        im: Q15(-2000),
    }; 2];
    assert_eq!(Sdrk.dot(&xq, &q)?, Scalar.dot(&xq, &q)?);
    assert_eq!(Sdrk.dot_real(&[1.0f32, 2.0], &[3.0, 4.0])?, 11.0);
    assert!(Sdrk.dot(&x, &taps[..1]).is_err());
    Ok(())
}

#[test]
fn every_accelerated_kernel_reports_the_simd_backend() {
    let accelerated = [
        "convert",
        "convert_out",
        "rotate",
        "fir",
        "fir_decimate",
        "fir_interpolate",
        "resample",
        "mag_sq",
        "quad_demod",
        "fm_mod",
        "dot",
        "scale",
        "fft",
    ];
    // `simd` unless the feature is off, the build forces the scalar (`--cfg
    // sdrk_scalar_only`) or the target has no SIMD instructions.
    let expected = ACCEL;
    #[cfg(sdrk_scalar_only)]
    assert_eq!(expected, "scalar");
    #[cfg(all(
        not(sdrk_scalar_only),
        feature = "simd",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    assert_eq!(expected, "simd");
    for kernel in accelerated {
        for ty in [SampleType::C32, SampleType::CQ15] {
            assert_eq!(backend_for(kernel, ty), expected, "{kernel} {ty:?}");
        }
    }
    // Everything else stays with the scalar or the chained fused kernels.
    for (kernel, ty) in [
        ("deemphasis", SampleType::Q15),
        ("dc_block", SampleType::CQ15),
        ("squelch", SampleType::C32),
    ] {
        assert_eq!(backend_for(kernel, ty), "scalar", "{kernel} {ty:?}");
    }
    assert_eq!(backend_for("ddc", SampleType::C32), "chained");
    // The real FFTs run on the backend of the complex FFT.
    assert_eq!(backend_for("rfft", SampleType::F32), expected);
    assert_eq!(backend_for("irfft", SampleType::F32), expected);
    assert_eq!(backend_for("dot_real", SampleType::F32), expected);
    assert_eq!(backend_for("dot_real", SampleType::Q15), expected);
}

#[test]
fn the_am_receive_kernels_agree_with_the_scalar() -> Result<()> {
    use sdrk_kernels::Rate;
    use sdrk_kernels::kernels::agc::{Agc, AgcState};
    use sdrk_kernels::kernels::demod::{DcBlockReal, DcBlockRealState};
    use sdrk_kernels::kernels::spectrum::Mag;

    let mut s = 20u64;
    let c32: Vec<C32> = (0..300)
        .map(|_| {
            C32::new(
                lcg(&mut s) as f32 / 4e9 - 0.5,
                lcg(&mut s) as f32 / 4e9 - 0.5,
            )
        })
        .collect();
    let cq: Vec<CQ15> = (0..300)
        .map(|_| CQ15 {
            re: Q15(lcg(&mut s) as i16),
            im: Q15(lcg(&mut s) as i16),
        })
        .collect();

    let (mut a, mut b) = (vec![0.0f32; 300], vec![0.0f32; 300]);
    Sdrk.mag(&c32, &mut a)?;
    Scalar.mag(&c32, &mut b)?;
    assert_eq!(a, b);
    let (mut a, mut b) = (vec![Q15(0); 300], vec![Q15(0); 300]);
    Sdrk.mag(&cq, &mut a)?;
    Scalar.mag(&cq, &mut b)?;
    assert_eq!(a, b);

    let r = Rate::hz(48_000)?;
    let new32 = || AgcState::<C32>::new(0.5, 0.005, 0.05, -20.0, 60.0, 0.0, r);
    let newq = || AgcState::<CQ15>::new(0.5, 0.005, 0.05, -20.0, 60.0, 0.0, r);
    let (mut sa, mut sb) = (new32()?, new32()?);
    let (mut a, mut b) = (vec![C32::default(); 300], vec![C32::default(); 300]);
    Sdrk.agc(&mut sa, &c32, &mut a)?;
    Scalar.agc(&mut sb, &c32, &mut b)?;
    assert_eq!((a, sa), (b, sb));
    let (mut sa, mut sb) = (newq()?, newq()?);
    let (mut a, mut b) = (vec![CQ15::default(); 300], vec![CQ15::default(); 300]);
    Sdrk.agc(&mut sa, &cq, &mut a)?;
    Scalar.agc(&mut sb, &cq, &mut b)?;
    assert_eq!((a, sa), (b, sb));

    let re: Vec<f32> = c32.iter().map(|v| v.re).collect();
    let rq: Vec<Q15> = cq.iter().map(|v| v.re).collect();
    let (mut sa, mut sb) = (
        DcBlockRealState::<f32>::new(0.99)?,
        DcBlockRealState::<f32>::new(0.99)?,
    );
    // A tolerance kernel of the SIMD backend for `f32`: close to the scalar.
    let (mut a, mut b) = (vec![0.0f32; 300], vec![0.0f32; 300]);
    Sdrk.dc_block_real(&mut sa, &re, &mut a)?;
    Scalar.dc_block_real(&mut sb, &re, &mut b)?;
    assert_close(&b, &a);
    assert_eq!(sa.x_prev(), sb.x_prev());
    assert_close(&[sb.y_prev()], &[sa.y_prev()]);
    let (mut sa, mut sb) = (
        DcBlockRealState::<Q15>::new(Q15(32000))?,
        DcBlockRealState::<Q15>::new(Q15(32000))?,
    );
    let (mut a, mut b) = (vec![Q15(0); 300], vec![Q15(0); 300]);
    Sdrk.dc_block_real(&mut sa, &rq, &mut a)?;
    Scalar.dc_block_real(&mut sb, &rq, &mut b)?;
    assert_eq!((a, sa), (b, sb));
    Ok(())
}

#[test]
fn the_biquad_kernels_agree_with_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::biquad::{Biquad, BiquadReal, BiquadRealState, BiquadState};
    let mut s = 0x2222_u32;
    let lcg = |s: &mut u32| {
        *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *s >> 16
    };
    let coefs = [[0.2f32, 0.4, 0.2, -0.5, 0.25], [0.1, 0.2, 0.1, -0.9, 0.3]];
    let c32: Vec<C32> = (0..300)
        .map(|_| {
            C32::new(
                lcg(&mut s) as f32 / 65536.0 - 0.5,
                lcg(&mut s) as f32 / 65536.0 - 0.5,
            )
        })
        .collect();
    let (mut sa, mut sb) = (
        BiquadState::<C32, _, _>::new(coefs, [C32::default(); 8])?,
        BiquadState::<C32, _, _>::new(coefs, [C32::default(); 8])?,
    );
    let (mut a, mut b) = (vec![C32::default(); 300], vec![C32::default(); 300]);
    Sdrk.biquad(&mut sa, &c32, &mut a)?;
    Scalar.biquad(&mut sb, &c32, &mut b)?;
    assert_eq!((a, sa.history()), (b, sb.history()));

    let re: Vec<f32> = c32.iter().map(|c| c.re).collect();
    let (mut sa, mut sb) = (
        BiquadRealState::<f32, _, _>::new(coefs, [0.0f32; 8])?,
        BiquadRealState::<f32, _, _>::new(coefs, [0.0f32; 8])?,
    );
    let (mut a, mut b) = (vec![0.0f32; 300], vec![0.0f32; 300]);
    Sdrk.biquad_real(&mut sa, &re, &mut a)?;
    Scalar.biquad_real(&mut sb, &re, &mut b)?;
    assert_eq!((a, sa.history()), (b, sb.history()));

    let qcoefs = [[3000i16, -5000, 3000, -20000, 8000]];
    let cq: Vec<CQ15> = (0..300)
        .map(|_| CQ15 {
            re: Q15(lcg(&mut s) as i16),
            im: Q15(lcg(&mut s) as i16),
        })
        .collect();
    let (mut sa, mut sb) = (
        BiquadState::<CQ15, _, _>::new(qcoefs, [CQ15::default(); 4])?,
        BiquadState::<CQ15, _, _>::new(qcoefs, [CQ15::default(); 4])?,
    );
    let (mut a, mut b) = (vec![CQ15::default(); 300], vec![CQ15::default(); 300]);
    Sdrk.biquad(&mut sa, &cq, &mut a)?;
    Scalar.biquad(&mut sb, &cq, &mut b)?;
    assert_eq!((a, sa.history()), (b, sb.history()));

    let rq: Vec<Q15> = cq.iter().map(|c| c.re).collect();
    let (mut sa, mut sb) = (
        BiquadRealState::<Q15, _, _>::new(qcoefs, [Q15(0); 4])?,
        BiquadRealState::<Q15, _, _>::new(qcoefs, [Q15(0); 4])?,
    );
    let (mut a, mut b) = (vec![Q15(0); 300], vec![Q15(0); 300]);
    Sdrk.biquad_real(&mut sa, &rq, &mut a)?;
    Scalar.biquad_real(&mut sb, &rq, &mut b)?;
    assert_eq!((a, sa.history()), (b, sb.history()));
    Ok(())
}

#[test]
fn backend_table_lists_the_two_port_kernels() {
    use sdrk_kernels::kernels::math::{Add, Interleave, Mul};
    use sdrk_kernels::kernels::mix::{Nco, Oscillate};
    for ty in [SampleType::C32, SampleType::CQ15] {
        for kernel in ["add", "mul", "interleave", "deinterleave"] {
            assert_eq!(backend_for(kernel, ty), ACCEL, "{kernel} {ty:?}");
        }
        assert_eq!(backend_for("oscillate", ty), ACCEL, "oscillate {ty:?}");
    }
    for ty in [SampleType::F32, SampleType::Q15] {
        for kernel in ["add_real", "mul_real"] {
            assert_eq!(backend_for(kernel, ty), ACCEL, "{kernel} {ty:?}");
        }
    }
    assert_eq!(backend_for("add", SampleType::F32), "none");

    // The facade gives the results of the scalar (bit-exact kernels; the products of these
    // `C32` values are exact, so the fused `mul` of K-mul-4 gives the same bits).
    let a = [C32::new(1.0, 2.0), C32::new(-0.5, 0.25)];
    let b = [C32::new(0.5, -1.0), C32::new(2.0, 2.0)];
    let (mut x, mut y) = ([C32::default(); 2], [C32::default(); 2]);
    Sdrk.add(&a, &b, &mut x).unwrap();
    Scalar.add(&a, &b, &mut y).unwrap();
    assert_eq!(x, y);
    Sdrk.mul(&a, &b, &mut x).unwrap();
    Scalar.mul(&a, &b, &mut y).unwrap();
    assert_eq!(x, y);
    let (mut n1, mut n2) = (Nco::from_increment(1 << 28), Nco::from_increment(1 << 28));
    Sdrk.oscillate(&mut n1, 2, &mut x).unwrap();
    Scalar.oscillate(&mut n2, 2, &mut y).unwrap();
    assert_eq!((x, n1), (y, n2));
    let mut out = [CQ15::default(); 2];
    Sdrk.interleave(&[Q15(1), Q15(2)], None, &mut out).unwrap();
    let mut re = [Q15(0); 2];
    Sdrk.deinterleave(&out, Some(&mut re), None).unwrap();
    assert_eq!(re, [Q15(1), Q15(2)]);
}

#[test]
fn backend_table_lists_am_mod_and_the_facade_gives_the_scalar_bits() {
    use sdrk_kernels::kernels::modulate::AmMod;
    for ty in [SampleType::C32, SampleType::CQ15] {
        assert_eq!(backend_for("am_mod", ty), ACCEL, "am_mod {ty:?}");
    }
    assert_eq!(backend_for("am_mod", SampleType::F32), "none");

    let mut s = 35u64;
    let x: Vec<f32> = (0..300)
        .map(|_| lcg(&mut s) as f32 / 1.4e9 - 1.5)
        .chain([f32::NAN, f32::INFINITY, -0.0])
        .collect();
    let (mut a, mut b) = (vec![C32::default(); x.len()], vec![C32::default(); x.len()]);
    Sdrk.am_mod(0.5, 0.8, &x, &mut a).unwrap();
    Scalar.am_mod(0.5, 0.8, &x, &mut b).unwrap();
    assert_eq!(flat(&a), flat(&b));
    let q: Vec<Q15> = (0..300).map(|_| Q15(lcg(&mut s) as i16)).collect();
    let (mut a, mut b) = (
        vec![CQ15::default(); q.len()],
        vec![CQ15::default(); q.len()],
    );
    Sdrk.am_mod(1.0, 1.0, &q, &mut a).unwrap();
    Scalar.am_mod(1.0, 1.0, &q, &mut b).unwrap();
    assert_eq!(a, b);
    assert!(matches!(
        Sdrk.am_mod(1.5, 0.5, &q, &mut a),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        Sdrk.am_mod(0.5, 0.5, &q[..1], &mut a),
        Err(Error::LengthMismatch { .. })
    ));
}

#[test]
fn backend_table_lists_the_stereo_tx_kernels() {
    // The stereo limiter is a per-sample recursion and stays with the scalar on every
    // backend; the encoder has no feedback and runs on the SIMD backend (K-stereo_encode-5).
    for (kernel, backend) in [("preemph_limit_stereo", "scalar"), ("stereo_encode", ACCEL)] {
        assert_eq!(backend_for(kernel, SampleType::C32), backend, "{kernel}");
        assert_eq!(backend_for(kernel, SampleType::F32), "none", "{kernel}");
        assert_eq!(backend_for(kernel, SampleType::CQ15), "none", "{kernel}");
    }
}

#[test]
fn the_stereo_tx_kernels_give_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::Rate;
    use sdrk_kernels::kernels::preemph_limit::{PreemphLimitStereo, PreemphLimitStereoState};
    use sdrk_kernels::kernels::stereo::{StereoEncode, StereoEncodeState};

    let mut seed = 36u64;
    let input: Vec<C32> = (0..3000)
        .map(|_| {
            let a = lcg(&mut seed) as f32 / 4_294_967_296.0 * 4.0 - 2.0;
            let b = lcg(&mut seed) as f32 / 4_294_967_296.0 * 2.0 - 1.0;
            C32::new(a, b)
        })
        .collect();
    let coefs = [5.4, -4.6, 0.13];
    let mut a = PreemphLimitStereoState::new(coefs, 0.9, 0.02, 0.2, Rate::hz(48_000)?)?;
    let mut b = a;
    let (mut ya, mut yb) = (vec![C32::default(); 3000], vec![C32::default(); 3000]);
    Sdrk.preemph_limit_stereo(&mut a, &input, &mut ya)?;
    Scalar.preemph_limit_stereo(&mut b, &input, &mut yb)?;
    assert_eq!(flat(&ya), flat(&yb));
    assert_eq!(a, b);
    let mut a = StereoEncodeState::new(19_000.0, 0.9, 0.09, Rate::hz(192_000)?)?;
    let mut b = a;
    let (mut ya, mut yb) = (vec![0.0f32; 3000], vec![0.0f32; 3000]);
    Sdrk.stereo_encode(&mut a, &input, &mut ya)?;
    Scalar.stereo_encode(&mut b, &input, &mut yb)?;
    assert_eq!(
        ya.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        yb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(a, b);
    Ok(())
}

#[test]
fn dot_complex_and_equalize_give_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::dot::DotComplex;
    use sdrk_kernels::kernels::equalize::{EqParams, Equalize, EqualizeState};

    assert_eq!(backend_for("dot_complex", SampleType::C32), ACCEL);
    assert_eq!(backend_for("equalize", SampleType::C32), ACCEL);
    assert_eq!(backend_for("dot_complex", SampleType::CQ15), "none");
    assert_eq!(backend_for("equalize", SampleType::CQ15), "none");

    let mut seed = 597u64;
    let mut draw = || lcg(&mut seed) as f32 / 4_294_967_296.0 * 2.0 - 1.0;
    let input: Vec<C32> = (0..3000).map(|_| C32::new(draw(), draw())).collect();
    for n in [0usize, 1, 7, 8, 9, 11, 63, 100] {
        let (x, w) = (&input[..n], &input[1000..1000 + n]);
        let (a, b) = (Sdrk.dot_complex(x, w)?, Scalar.dot_complex(x, w)?);
        assert_eq!(flat(&[a]), flat(&[b]), "{n}");
    }
    let mut a = EqualizeState::new(
        [C32::default(); 14],
        [C32::default(); 14],
        EqParams {
            feedback_taps: 3,
            ..EqParams::default()
        },
    )?;
    let mut b = a.clone();
    let (mut ya, mut yb) = (vec![C32::default(); 3000], vec![C32::default(); 3000]);
    Sdrk.equalize(&mut a, &input, &mut ya)?;
    Scalar.equalize(&mut b, &input, &mut yb)?;
    assert_eq!(flat(&ya), flat(&yb));
    assert_eq!(flat(a.weights()), flat(b.weights()));
    assert_eq!(flat(a.history()), flat(b.history()));
    assert_eq!(a.phase(), b.phase());
    Ok(())
}

#[test]
fn backend_table_lists_the_rds_tx_kernels() {
    // The RDS shaper and the encoder with RDS have no feedback and run on the SIMD backend
    // (K-rds_shape-6, K-stereo_encode-5).
    assert_eq!(backend_for("rds_shape", SampleType::F32), ACCEL);
    assert_eq!(backend_for("rds_shape", SampleType::C32), "none");
    assert_eq!(backend_for("stereo_encode_rds", SampleType::C32), ACCEL);
    assert_eq!(backend_for("stereo_encode_rds", SampleType::F32), "none");
}

#[test]
fn the_rds_tx_kernels_give_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::Rate;
    use sdrk_kernels::kernels::rds::{RDS_TABLE_LEN, RdsShape, RdsShapeState, rds_pulse_table};
    use sdrk_kernels::kernels::stereo::{StereoEncodeRds, StereoEncodeRdsState};

    let mut seed = 582u64;
    let input: Vec<C32> = (0..3000)
        .map(|_| {
            let a = lcg(&mut seed) as f32 / 4_294_967_296.0 * 2.0 - 1.0;
            let b = lcg(&mut seed) as f32 / 4_294_967_296.0 * 2.0 - 1.0;
            C32::new(a, b)
        })
        .collect();
    let mut table = vec![0.0f32; RDS_TABLE_LEN];
    rds_pulse_table(&mut table)?;
    let mut a = RdsShapeState::new(&table[..], Rate::hz(192_000)?)?;
    let mut b = a.clone();
    let (mut ra, mut rb) = (vec![0.0f32; 3000], vec![0.0f32; 3000]);
    let (mut sa, mut sb) = (seed, seed);
    Sdrk.rds_shape(&mut a, &mut || (lcg(&mut sa) >> 31) as i8 * 2 - 1, &mut ra)?;
    Scalar.rds_shape(&mut b, &mut || (lcg(&mut sb) >> 31) as i8 * 2 - 1, &mut rb)?;
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&ra), bits(&rb));
    assert_eq!(a, b);
    let mut a = StereoEncodeRdsState::new(19_000.0, 0.87, 0.09, 0.04, Rate::hz(192_000)?)?;
    let mut b = a;
    let (mut ya, mut yb) = (vec![0.0f32; 3000], vec![0.0f32; 3000]);
    Sdrk.stereo_encode_rds(&mut a, &input, &ra, &mut ya)?;
    Scalar.stereo_encode_rds(&mut b, &input, &ra, &mut yb)?;
    assert_eq!(bits(&ya), bits(&yb));
    assert_eq!(a, b);
    Ok(())
}

#[test]
fn channelize_agrees_with_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::channelize::{Channelize, ChannelizeState, history_len};

    assert_eq!(backend_for("channelize", SampleType::C32), ACCEL);
    assert_eq!(backend_for("channelize", SampleType::CQ15), "none");

    let mut seed = 662u64;
    let mut draw = || lcg(&mut seed) as f32 / 4_294_967_296.0 * 2.0 - 1.0;
    let input: Vec<C32> = (0..4096).map(|_| C32::new(draw(), draw())).collect();
    for (m, l) in [(4usize, 4usize), (8, 6), (16, 8), (64, 8), (256, 4)] {
        let taps: Vec<f32> = (0..m * l).map(|_| draw() / (m * l) as f32).collect();
        let mut a = ChannelizeState::<C32, _, _, _>::new(
            taps.clone(),
            m,
            vec![C32::default(); history_len(m, l)],
            vec![C32::default(); m / 2],
        )?;
        let mut b = ChannelizeState::<C32, _, _, _>::new(
            taps,
            m,
            vec![C32::default(); history_len(m, l)],
            vec![C32::default(); m / 2],
        )?;
        let steps = input.len() / (m / 2);
        let (mut ya, mut yb) = (
            vec![C32::default(); steps * m],
            vec![C32::default(); steps * m],
        );
        let pa = Sdrk.channelize(&mut a, &input, &mut ya)?;
        let pb = Scalar.channelize(&mut b, &input, &mut yb)?;
        assert_eq!((pa.consumed, pa.produced), (pb.consumed, pb.produced));
        assert_eq!(pa.produced, steps * m);
        assert_close(&flat(&yb), &flat(&ya));
    }
    Ok(())
}

#[test]
fn qam_soft_bits_gives_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::constellation::{Qam, QamSoftBits};

    assert_eq!(backend_for("qam_soft_bits", SampleType::C32), ACCEL);
    assert_eq!(backend_for("qam_soft_bits", SampleType::CQ15), "none");

    let mut seed = 775u64;
    let mut draw = || lcg(&mut seed) as f32 / 4_294_967_296.0 * 2.4 - 1.2;
    let input: Vec<C32> = (0..300).map(|_| C32::new(draw(), draw())).collect();
    for qam in [Qam::Qam16, Qam::Qam64] {
        let k = qam.bits_per_symbol();
        for n in [0usize, 1, 3, 4, 17, 64, 299] {
            for scale in [1.0f32, 5.3] {
                let (mut a, mut b) = (vec![0.0f32; n * k], vec![0.0f32; n * k]);
                Sdrk.qam_soft_bits(qam, &input[..n], &mut a, scale)?;
                Scalar.qam_soft_bits(qam, &input[..n], &mut b, scale)?;
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a), bits(&b), "{qam:?} {n} {scale}");
            }
        }
        assert!(
            Sdrk.qam_soft_bits(qam, &input[..2], &mut [0.0; 3], 1.0)
                .is_err()
        );
    }
    Ok(())
}

/// The sample type of a name of `tools/xtask/src/not_accelerated.rs`.
fn sample_type(name: &str) -> Option<SampleType> {
    match name {
        "f32" => Some(SampleType::F32),
        "Q15" => Some(SampleType::Q15),
        "C32" => Some(SampleType::C32),
        "CQ15" => Some(SampleType::CQ15),
        _ => None,
    }
}

#[test]
fn the_kernels_that_run_the_scalar_are_exactly_the_listed_ones() {
    // R013: a kernel runs the scalar on a SIMD build only if it is in
    // `NOT_ACCELERATED` (no SIMD path at any level, with its reason and decision) or in
    // `SIMD_OWED` (a SIMD form is possible and owed, tracked by its open issue); a listed kernel
    // that reports another backend is to be removed from its list.
    let mut listed = Vec::new();
    for k in not_accelerated::NOT_ACCELERATED {
        assert!(!k.reason.is_empty(), "{} {}", k.kernel, k.sample_type);
        // One `R###` or one `K-…` (checked in full by `cargo xtask check cycles`).
        assert!(
            k.decision.starts_with('R') || k.decision.starts_with("K-"),
            "{} {}",
            k.kernel,
            k.decision
        );
        let ty = sample_type(k.sample_type).expect("a known sample type");
        listed.push((k.kernel, ty, "NOT_ACCELERATED"));
    }
    for k in not_accelerated::SIMD_OWED {
        // An issue `#<n>` (open in CI: `cargo xtask check issues --online`).
        assert!(k.issue > 0, "{} {}", k.kernel, k.sample_type);
        let ty = sample_type(k.sample_type).expect("a known sample type");
        listed.push((k.kernel, ty, "SIMD_OWED"));
    }
    for &(kernel, ty, list) in &listed {
        assert_eq!(
            backend_for(kernel, ty),
            "scalar",
            "{kernel} {ty:?} is in {list} but does not run the scalar: remove it from the list"
        );
    }
    assert_ne!(sdrk_kernels::backend_table().len(), 0);
    for &(kernel, ty, backend) in sdrk_kernels::backend_table() {
        assert_eq!(backend_for(kernel, ty), backend, "{kernel} {ty:?}");
        let on_a_list = listed.iter().any(|&(k, t, _)| k == kernel && t == ty);
        if sdrk_kernels::SIMD_BACKEND {
            assert_eq!(
                backend == "scalar",
                on_a_list,
                "{kernel} {ty:?} reports `{backend}`: a kernel runs the scalar on a SIMD build exactly when it is in NOT_ACCELERATED or SIMD_OWED (tools/xtask/src/not_accelerated.rs)"
            );
        } else {
            assert_ne!(backend, "simd", "{kernel} {ty:?}");
        }
    }
    // Every listed entry and the entries of the lists are distinct.
    let mut seen = listed.clone();
    seen.sort_by_key(|&(k, t, _)| (k, format!("{t:?}")));
    seen.dedup_by_key(|&mut (k, t, _)| (k, t));
    assert_eq!(seen.len(), listed.len());
    assert!(not_accelerated::listed("costas"));
    assert!(!not_accelerated::listed("costas_scalar"));
}

#[test]
fn backend_table_lists_viterbi() {
    // `viterbi` has SIMD paths on every level, registered under `F32` (K-viterbi-7); the
    // encoder `convolutional_encode` is no kernel of the backends and has no row.
    assert_eq!(backend_for("viterbi", SampleType::F32), ACCEL);
    for ty in [SampleType::Q15, SampleType::C32, SampleType::CQ15] {
        assert_eq!(backend_for("viterbi", ty), "none", "{ty:?}");
    }
    assert_eq!(backend_for("convolutional_encode", SampleType::F32), "none");
}

#[test]
fn viterbi_and_the_encoder_give_the_bits_of_the_scalar() -> Result<()> {
    use sdrk_kernels::kernels::conv::{ConvCode, ConvolutionalEncode, Viterbi};
    let mut s = 7u64;
    // K = 5 and K = 7 of rate 1/4 (the second 133, 171, 145, 133 octal, bit-reversed) and K7_R2.
    for code in [
        ConvCode::new(5, &[0b10011, 0b11101, 0b10111, 0b11011], 0)?,
        ConvCode::K7_R2,
        ConvCode::new(7, &[0o155, 0o117, 0o123, 0o155], 0)?,
    ] {
        let steps = 100;
        let n = code.outputs();
        let bits: Vec<u8> = (0..steps)
            .map(|i| {
                if i + 6 < steps {
                    (lcg(&mut s) & 1) as u8
                } else {
                    0
                }
            })
            .collect();
        let mut a = vec![0u8; n * steps];
        let mut b = vec![1u8; n * steps];
        Sdrk.convolutional_encode(&code, &bits, &mut a)?;
        Scalar.convolutional_encode(&code, &bits, &mut b)?;
        assert_eq!(a, b);
        let soft: Vec<i8> = (0..n * steps).map(|_| (lcg(&mut s) >> 8) as i8).collect();
        let words = steps * code.decision_words();
        let (mut d1, mut d2) = (vec![0u32; words], vec![1u32; words]);
        let (mut o1, mut o2) = (vec![0u8; steps], vec![1u8; steps]);
        let i1 = Sdrk.viterbi_zero_tail(&code, &soft, &mut d1, &mut o1)?;
        let i2 = Scalar.viterbi_zero_tail(&code, &soft, &mut d2, &mut o2)?;
        assert_eq!((d1, o1, i1), (d2, o2, i2));
    }
    Ok(())
}
