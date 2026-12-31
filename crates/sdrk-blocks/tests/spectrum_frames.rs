//! The blocks that read spectrum frames: `spectrum_reduce`, `spectrum_hold` and
//! `spectrum_smooth` against direct models, with values that are not finite, frames of one bin,
//! the storage and the block-size invariance of a chain behind `spectrum`.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod common;

use common::{VecStorage, check_exact_storage, rate, run_frames, signal, twenty_plans};
use sdrk_blocks::{
    ArenaStorage, Block, Error, FrameIn, FrameMeta, FrameOut, ParamValue, SpectrumBlock,
    SpectrumConfig, SpectrumHoldBlock, SpectrumHoldConfig, SpectrumReduceBlock,
    SpectrumReduceConfig, SpectrumSmoothBlock, SpectrumSmoothConfig,
};
use sdrk_kernels::C32;
use sdrk_testkit::Pcg32;

const META: FrameMeta = FrameMeta {
    first_sample: 4096,
    averaged: 3,
    exponent: 0,
};

/// One call of a frame block on `x`; the output frame and its meta.
fn call<B: Block<In = sdrk_blocks::Frame, Out = sdrk_blocks::Frame>>(
    block: &mut B,
    x: &[f32],
    meta: FrameMeta,
) -> (Vec<f32>, Option<FrameMeta>) {
    let mut values = vec![0.0f32; block.frame_len()];
    let mut out_meta = None;
    let p = block
        .process(
            FrameIn { values: x, meta },
            FrameOut {
                values: &mut values,
                meta: &mut out_meta,
            },
        )
        .unwrap();
    assert_eq!((p.consumed, p.produced), (1, 1));
    (values, out_meta)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Random dB values from -120 to 0, with NaN, +inf and -inf in about one bin in 16 when
/// `holes` is set.
fn random_frame(rng: &mut Pcg32, n: usize, holes: bool) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let v = (rng.next_f64() * -120.0) as f32;
            if !holes {
                return v;
            }
            match rng.next_u32() % 48 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => v,
            }
        })
        .collect()
}

fn reduce(n: usize, m: usize) -> SpectrumReduceBlock<VecStorage> {
    let cfg = SpectrumReduceConfig {
        fft_size: n,
        bins: m,
    };
    SpectrumReduceBlock::new(&cfg, rate(48_000), &mut VecStorage).unwrap()
}

fn hold(n: usize) -> SpectrumHoldBlock<VecStorage> {
    SpectrumHoldBlock::new(
        &SpectrumHoldConfig { fft_size: n },
        rate(48_000),
        &mut VecStorage,
    )
    .unwrap()
}

fn smooth(n: usize, alpha: f64) -> SpectrumSmoothBlock<VecStorage> {
    let cfg = SpectrumSmoothConfig { fft_size: n, alpha };
    SpectrumSmoothBlock::new(&cfg, rate(48_000), &mut VecStorage).unwrap()
}

/// The model of `spectrum_reduce`: output bin `i` is the largest finite input bin of
/// `floor(i n / m) .. ceil((i + 1) n / m)` (boundaries in `f64`), NaN without one.
fn reduce_model(x: &[f32], m: usize) -> Vec<f32> {
    let n = x.len();
    (0..m)
        .map(|i| {
            let from = (i as f64 * n as f64 / m as f64).floor() as usize;
            let to = ((i + 1) as f64 * n as f64 / m as f64).ceil() as usize;
            let finite: Vec<f32> = x[from..to]
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            finite.into_iter().reduce(f32::max).unwrap_or(f32::NAN)
        })
        .collect()
}

/// The sizes of the tests: dividing and not dividing, a single output bin, frames of one bin.
const SIZES: [(usize, usize); 10] = [
    (1024, 256),
    (1024, 1000),
    (1000, 7),
    (4096, 1000),
    (17, 5),
    (16, 16),
    (5, 2),
    (7, 1),
    (2, 1),
    (1, 1),
];

#[test]
fn a_single_strong_bin_survives_the_reduction_at_every_position() {
    for (n, m) in SIZES {
        let mut block = reduce(n, m);
        for p in 0..n {
            let mut x = vec![-100.0f32; n];
            x[p] = 0.0;
            let (y, _) = call(&mut block, &x, META);
            // Output bin `i` spans `[i n / m, (i + 1) n / m)` of the input axis: every bin
            // whose span meets the input bin `[p, p + 1)` shows it, every other one does not
            // (compared in integers: `i n / m < p + 1` and `(i + 1) n / m > p`).
            let mut shown = 0;
            for (i, &v) in y.iter().enumerate() {
                let meets = i * n < (p + 1) * m && (i + 1) * n > p * m;
                let want = if meets { 0.0 } else { -100.0 };
                assert_eq!(v, want, "{n} -> {m}: bin {p}, output {i}");
                shown += usize::from(meets);
            }
            assert!(shown >= 1, "{n} -> {m}: bin {p} is not shown");
        }
    }
}

#[test]
fn every_input_bin_is_covered_and_the_ranges_overlap_only_where_m_does_not_divide_n() {
    for (n, m) in SIZES {
        let mut count = vec![0usize; n];
        for i in 0..m {
            for c in &mut count[i * n / m..((i + 1) * n).div_ceil(m)] {
                *c += 1;
            }
        }
        assert!(count.iter().all(|&c| c >= 1), "{n} -> {m}");
        if n % m == 0 {
            assert!(count.iter().all(|&c| c == 1), "{n} -> {m}");
        }
    }
}

#[test]
fn the_reduction_equals_the_model_on_random_frames() {
    let mut rng = Pcg32::new(4641, 1);
    for (n, m) in SIZES {
        let mut block = reduce(n, m);
        for holes in [false, true] {
            for _ in 0..8 {
                let x = random_frame(&mut rng, n, holes);
                let (y, meta) = call(&mut block, &x, META);
                assert_eq!(bits(&y), bits(&reduce_model(&x, m)), "{n} -> {m}");
                assert_eq!(meta, Some(META));
            }
        }
    }
}

/// The reduction in the form of its first version: both bounds by a division in `u64` per
/// output bin, the maximum folded from NaN with a branch, the first of equal values kept.
fn reduce_division_model(x: &[f32], m: usize) -> Vec<f32> {
    let n = x.len() as u64;
    (0..m as u64)
        .map(|i| {
            let from = (i * n / m as u64) as usize;
            let to = ((i + 1) * n).div_ceil(m as u64) as usize;
            x[from..to].iter().fold(f32::NAN, |acc, &v| {
                if v.is_finite() && (acc.is_nan() || v > acc) {
                    v
                } else {
                    acc
                }
            })
        })
        .collect()
}

/// Values that test the edges of the selects: ±0 (a tie of equal values), NaN, ±inf, and
/// otherwise dB values.
fn edge_frame(rng: &mut Pcg32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| match rng.next_u32() % 16 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 | 4 => 0.0,
            5 | 6 => -0.0,
            _ => (rng.next_f64() * -120.0) as f32,
        })
        .collect()
}

#[test]
fn the_reduction_is_bit_exact_to_the_bounds_by_division_on_random_sizes() {
    let mut rng = Pcg32::new(4645, 1);
    let mut sizes: Vec<(usize, usize)> = SIZES.to_vec();
    sizes.extend([
        (65_536, 1),
        (65_536, 65_535),
        (65_536, 1000),
        (65_535, 4096),
    ]);
    for _ in 0..60 {
        let n = 1 + (rng.next_u32() as usize) % 65_536;
        let m = 1 + (rng.next_u32() as usize) % n;
        sizes.push((n, m));
    }
    for (n, m) in sizes {
        let mut block = reduce(n, m);
        for k in 0..2 {
            let x = if k == 0 {
                random_frame(&mut rng, n, true)
            } else {
                edge_frame(&mut rng, n)
            };
            let (y, _) = call(&mut block, &x, META);
            assert_eq!(bits(&y), bits(&reduce_division_model(&x, m)), "{n} -> {m}");
        }
    }
}

#[test]
fn of_equal_values_the_first_stays() {
    // -0.0 and 0.0 are equal: the reduction and the hold keep the one that came first.
    let mut r = reduce(4, 2);
    let (y, _) = call(&mut r, &[-0.0, 0.0, 0.0, -0.0], META);
    assert_eq!(bits(&y), bits(&[-0.0, 0.0]));
    let mut h = hold(2);
    call(&mut h, &[-0.0, 0.0], META);
    let (y, _) = call(&mut h, &[0.0, -0.0], META);
    assert_eq!(bits(&y), bits(&[-0.0, 0.0]));
}

#[test]
fn the_hold_equals_the_model_on_random_frames() {
    let mut rng = Pcg32::new(4642, 1);
    for n in [1usize, 2, 17, 1000, 1024] {
        let mut block = hold(n);
        let mut model = vec![f32::NAN; n];
        for k in 0..40 {
            let x = random_frame(&mut rng, n, k % 2 == 1);
            for (h, v) in model.iter_mut().zip(&x) {
                if v.is_finite() {
                    *h = if h.is_nan() { *v } else { h.max(*v) };
                }
            }
            let meta = FrameMeta {
                first_sample: k * 1024,
                ..META
            };
            let (y, got) = call(&mut block, &x, meta);
            assert_eq!(bits(&y), bits(&model), "fft_size {n}, frame {k}");
            assert_eq!(got, Some(meta));
        }
    }
}

/// The model of `spectrum_smooth` in `f64`: the weighted mean `(1 - a) y + a x` for a finite
/// `x`, `x` while `y` is NaN, `y` otherwise.
fn smooth_model(y: &mut [f64], x: &[f32], a: f64) {
    for (s, &v) in y.iter_mut().zip(x) {
        if !v.is_finite() {
            continue;
        }
        let v = f64::from(v);
        *s = if s.is_nan() {
            v
        } else {
            (1.0 - a) * *s + a * v
        };
    }
}

#[test]
fn the_smoothing_equals_the_model_on_random_frames() {
    let mut rng = Pcg32::new(4643, 1);
    for (n, alpha) in [
        (1usize, 0.5),
        (3, 1.0),
        (17, 0.2),
        (1024, 0.05),
        (1000, 1e-6),
    ] {
        let mut block = smooth(n, alpha);
        let mut model = vec![f64::NAN; n];
        for k in 0..40 {
            let x = random_frame(&mut rng, n, k % 2 == 0);
            // The block rounds `alpha` to `f32` once.
            smooth_model(&mut model, &x, f64::from(alpha as f32));
            let (y, meta) = call(&mut block, &x, META);
            for (j, (&got, &want)) in y.iter().zip(&model).enumerate() {
                if want.is_nan() {
                    assert!(
                        got.is_nan(),
                        "fft_size {n}, alpha {alpha}, frame {k}, bin {j}"
                    );
                } else {
                    // At most about four roundings of `f32` (relative 6e-8 each) on values up to
                    // 120 dB per frame, added up over the frames.
                    let tol = 4.0 * 6e-8 * 120.0 * f64::from(k + 1);
                    let err = (f64::from(got) - want).abs();
                    assert!(
                        err <= tol,
                        "fft_size {n}, alpha {alpha}, frame {k}, bin {j}: {err}"
                    );
                }
            }
            assert_eq!(meta, Some(META));
        }
    }
}

/// The contract of `spectrum_smooth` in `f32`, step by step as the contract states it: a value
/// of `x` that is not finite leaves `y`, a NaN `y` takes `x`, otherwise `y + a (x - y)`, or
/// `(1 - a) y + a x` where `x - y` overflows, and a result below 1e-30 in magnitude is 0.
fn smooth_contract(y: &mut [f32], x: &[f32], a: f32) {
    for (s, &v) in y.iter_mut().zip(x) {
        if !v.is_finite() {
            continue;
        }
        if s.is_nan() {
            *s = v;
            continue;
        }
        let d = v - *s;
        let next = if d.is_finite() {
            *s + a * d
        } else {
            (1.0 - a) * *s + a * v
        };
        *s = if next.abs() < 1e-30 { 0.0 } else { next };
    }
}

/// Values for the edges of the smoothing: dB values, values near the range of `f32` (so that
/// `x - y` overflows), values near 1e-30 (so that the result is flushed), ±0, NaN and ±inf.
fn smooth_edge_frame(rng: &mut Pcg32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let sign = if rng.next_u32().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            match rng.next_u32() % 12 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => sign * f32::MAX * (1.0 - 0.25 * rng.next_f64() as f32),
                4 => sign * 1e-30 * (0.5 + 2.0 * rng.next_f64() as f32),
                5 => sign * 1e-38 * rng.next_f64() as f32,
                6 => sign * 0.0,
                _ => (rng.next_f64() * -120.0) as f32,
            }
        })
        .collect()
}

#[test]
fn the_smoothing_is_bit_exact_to_its_f32_contract() {
    let mut rng = Pcg32::new(4646, 1);
    let (mut overflowed, mut flushed) = (0usize, 0usize);
    for (n, alpha) in [
        (1usize, 0.5),
        (3, 1.0),
        (17, 0.2),
        (1024, 0.05),
        (1000, 1e-6),
        (33, 0.999),
    ] {
        let a = alpha as f32;
        let mut block = smooth(n, alpha);
        let mut model = vec![f32::NAN; n];
        for k in 0..60 {
            let x = match k % 3 {
                0 => random_frame(&mut rng, n, true),
                _ => smooth_edge_frame(&mut rng, n),
            };
            for (&s, &v) in model.iter().zip(&x) {
                let d = v - s;
                if s.is_finite() && v.is_finite() {
                    overflowed += usize::from(!d.is_finite());
                    let next = s + a * d;
                    flushed += usize::from(next != 0.0 && next.abs() < 1e-30);
                }
            }
            smooth_contract(&mut model, &x, a);
            let (y, _) = call(&mut block, &x, META);
            assert_eq!(
                bits(&y),
                bits(&model),
                "fft_size {n}, alpha {alpha}, frame {k}"
            );
            // A frame from a reset after every 20: the state starts again from "no value".
            if k % 20 == 19 {
                block.reset();
                model.fill(f32::NAN);
            }
        }
    }
    // The frames reached both special paths.
    assert!(overflowed > 50 && flushed > 50, "{overflowed} {flushed}");
}

#[test]
fn alpha_one_follows_every_finite_frame() {
    // `y + 1 (x - y)` is `x` up to the rounding of the difference.
    let mut rng = Pcg32::new(4644, 1);
    let mut block = smooth(64, 1.0);
    for _ in 0..4 {
        let x = random_frame(&mut rng, 64, false);
        let (y, _) = call(&mut block, &x, META);
        for (a, b) in y.iter().zip(&x) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{a} {b}");
        }
    }
}

#[test]
fn values_that_are_not_finite_leave_the_state_finite_and_it_recovers() {
    let n = 8;
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut h = hold(n);
        let mut s = smooth(n, 0.5);
        // A whole frame without values: nothing to hold, the outputs say "no value".
        let empty = vec![bad; n];
        assert!(call(&mut h, &empty, META).0.iter().all(|v| v.is_nan()));
        assert!(call(&mut s, &empty, META).0.iter().all(|v| v.is_nan()));
        // The first finite frame is taken as it is.
        let first = vec![-50.0f32; n];
        assert_eq!(call(&mut h, &first, META).0, first);
        assert_eq!(call(&mut s, &first, META).0, first);
        // A whole frame of the value changes nothing.
        assert_eq!(call(&mut h, &empty, META).0, first);
        assert_eq!(call(&mut s, &empty, META).0, first);
        // A single bin of it changes nothing there; the others move.
        let mut one = vec![-30.0f32; n];
        one[3] = bad;
        let (held, _) = call(&mut h, &one, META);
        let (smoothed, _) = call(&mut s, &one, META);
        for k in 0..n {
            let (want_h, want_s) = if k == 3 {
                (-50.0, -50.0)
            } else {
                (-30.0, -40.0)
            };
            assert_eq!((held[k], smoothed[k]), (want_h, want_s), "{bad} at bin {k}");
        }
        // The reduction skips it as well, and a range of only such values is NaN.
        let mut r = reduce(n, 4);
        let mut x = vec![-70.0f32; n];
        x[0] = bad;
        x[2] = bad;
        x[3] = bad;
        let (y, _) = call(&mut r, &x, META);
        assert_eq!(y[0], -70.0);
        assert!(y[1].is_nan());
        assert_eq!(&y[2..], &[-70.0, -70.0]);
    }
}

#[test]
fn finite_values_at_the_ends_of_the_range_keep_the_smoothing_finite() {
    let mut s = smooth(4, 0.5);
    let big = f32::MAX;
    call(&mut s, &[-big, big, -big, 0.0], META);
    for _ in 0..4 {
        let (y, _) = call(&mut s, &[big, -big, big, -big], META);
        assert!(y.iter().all(|v| v.is_finite()), "{y:?}");
    }
    let (y, _) = call(&mut s, &[0.0, 0.0, 0.0, 0.0], META);
    assert!(y.iter().all(|v| v.is_finite()), "{y:?}");
}

#[test]
fn frames_of_one_bin() {
    let mut r = reduce(1, 1);
    let mut h = hold(1);
    let mut s = smooth(1, 0.25);
    for (x, want_r, want_h, want_s) in [
        (-40.0f32, -40.0f32, -40.0f32, -40.0f32),
        (f32::NAN, f32::NAN, -40.0, -40.0),
        (-80.0, -80.0, -40.0, -50.0),
        (-20.0, -20.0, -20.0, -42.5),
    ] {
        assert_eq!(bits(&call(&mut r, &[x], META).0), bits(&[want_r]));
        assert_eq!(call(&mut h, &[x], META).0, [want_h]);
        assert_eq!(call(&mut s, &[x], META).0, [want_s]);
    }
}

#[test]
fn reset_clears_every_bin_to_no_value() {
    let mut h = hold(4);
    let mut s = smooth(4, 0.5);
    let x = [-10.0f32, -20.0, -30.0, -40.0];
    call(&mut h, &x, META);
    call(&mut s, &x, META);
    h.reset();
    s.reset();
    let later = [-60.0f32, f32::NAN, -60.0, -60.0];
    for b in [&call(&mut h, &later, META).0, &call(&mut s, &later, META).0] {
        assert_eq!(b[0], -60.0);
        assert!(b[1].is_nan());
    }
}

#[test]
fn a_call_without_a_frame_or_without_room_changes_nothing() {
    let mut h = hold(4);
    let x = [-10.0f32, -20.0, -30.0, -40.0];
    call(&mut h, &x, META);
    let mut values = [0.0f32; 4];
    let mut meta = None;
    // No frame.
    let p = h
        .process(
            FrameIn::none(),
            FrameOut {
                values: &mut values,
                meta: &mut meta,
            },
        )
        .unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
    assert_eq!(meta, None);
    // No room.
    let p = h
        .process(
            FrameIn {
                values: &[0.0; 4],
                meta: META,
            },
            FrameOut {
                values: &mut [],
                meta: &mut meta,
            },
        )
        .unwrap();
    assert_eq!((p.consumed, p.produced), (0, 0));
    assert_eq!(meta, None);
    // The state is as before.
    assert_eq!(call(&mut h, &[-90.0; 4], META).0, x);
}

#[test]
fn frames_of_another_length_are_length_mismatch() {
    let mut r = reduce(8, 4);
    let mut out = [0.0f32; 4];
    let mut wrong_out = [0.0f32; 3];
    let mut meta = None;
    for (input, values) in [
        (&[0.0f32; 7][..], &mut out[..]),
        (&[0.0f32; 8], &mut wrong_out),
    ] {
        let e = r
            .process(
                FrameIn {
                    values: input,
                    meta: META,
                },
                FrameOut {
                    values,
                    meta: &mut meta,
                },
            )
            .unwrap_err();
        assert!(matches!(
            e,
            Error::Core(sdrk_core::Error::LengthMismatch { .. })
        ));
    }
    assert_eq!(meta, None);
}

#[test]
fn the_configurations_check_their_ranges() {
    let r = rate(48_000);
    assert!(
        SpectrumReduceConfig {
            fft_size: 1000,
            bins: 1000
        }
        .validate(r)
        .is_ok()
    );
    assert!(
        SpectrumReduceConfig {
            fft_size: 1000,
            bins: 1001
        }
        .validate(r)
        .is_err()
    );
    assert!(
        SpectrumReduceConfig {
            fft_size: 1,
            bins: 0
        }
        .validate(r)
        .is_err()
    );
    assert!(
        SpectrumReduceConfig {
            fft_size: 65_537,
            bins: 1
        }
        .validate(r)
        .is_err()
    );
    assert!(SpectrumHoldConfig { fft_size: 0 }.validate(r).is_err());
    assert!(SpectrumHoldConfig { fft_size: 65_536 }.validate(r).is_ok());
    for alpha in [0.0, -0.5, 1.5, f64::NAN] {
        let cfg = SpectrumSmoothConfig { fft_size: 8, alpha };
        assert!(cfg.validate(r).is_err(), "{alpha}");
    }
    assert!(
        SpectrumSmoothConfig {
            fft_size: 8,
            alpha: 1e-6
        }
        .validate(r)
        .is_ok()
    );
}

#[test]
fn alpha_changes_at_run_time_and_fft_size_is_read_only() {
    let mut s = smooth(2, 0.5);
    call(&mut s, &[0.0, 0.0], META);
    s.set_param("alpha", ParamValue::F64(0.25)).unwrap();
    assert_eq!(s.param("alpha").unwrap(), ParamValue::F64(0.25));
    assert_eq!(call(&mut s, &[-40.0, -40.0], META).0, [-10.0, -10.0]);
    assert_eq!(
        s.set_param("fft_size", ParamValue::I64(4)),
        Err(Error::ReadOnlyParameter)
    );
    assert!(s.set_param("alpha", ParamValue::F64(0.0)).is_err());
    let mut h = hold(2);
    assert_eq!(
        h.set_param("fft_size", ParamValue::I64(4)),
        Err(Error::ReadOnlyParameter)
    );
    assert_eq!(h.param("fft_size").unwrap(), ParamValue::I64(2));
    let mut r = reduce(8, 3);
    assert_eq!(
        r.set_param("bins", ParamValue::I64(4)),
        Err(Error::ReadOnlyParameter)
    );
    assert_eq!(r.param("bins").unwrap(), ParamValue::I64(3));
}

#[test]
fn the_storage_is_exact() {
    let r = rate(48_000);
    for n in [1usize, 3, 1000, 1024] {
        let cfg = SpectrumHoldConfig { fft_size: n };
        let bytes = SpectrumHoldBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, r).unwrap();
        assert_eq!(bytes, n * 4);
        check_exact_storage(bytes, |a| SpectrumHoldBlock::new(&cfg, r, a).map(|_| ()));
        let cfg = SpectrumSmoothConfig {
            fft_size: n,
            alpha: 0.2,
        };
        let bytes = SpectrumSmoothBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, r).unwrap();
        assert_eq!(bytes, n * 4);
        check_exact_storage(bytes, |a| SpectrumSmoothBlock::new(&cfg, r, a).map(|_| ()));
        let cfg = SpectrumReduceConfig {
            fft_size: n,
            bins: 1,
        };
        let bytes = SpectrumReduceBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, r).unwrap();
        assert_eq!(bytes, 0);
        check_exact_storage(bytes, |a| SpectrumReduceBlock::new(&cfg, r, a).map(|_| ()));
    }
}

/// The reduced, the held and the smoothed frame and the meta of one spectrum frame.
type ChainFrame = (Vec<f32>, Vec<f32>, Vec<f32>, FrameMeta);

/// `spectrum` -> `spectrum_reduce` -> `spectrum_hold` and `spectrum_smooth`, the samples given
/// to `spectrum` in pieces of `plan`.
fn chain(input: &[C32], plan: Option<sdrk_testkit::ChunkPlan>) -> Vec<ChainFrame> {
    let r = rate(2_400_000);
    let cfg = SpectrumConfig {
        fft_size: 256,
        averaging: 2,
        interval_samples: Some(192),
        ..SpectrumConfig::default()
    };
    let mut spectrum = SpectrumBlock::<C32, _>::new(&cfg, r, &mut VecStorage).unwrap();
    let mut red = reduce(256, 100);
    let mut h = hold(100);
    let mut s = smooth(100, 0.3);
    run_frames(&mut spectrum, input, plan)
        .into_iter()
        .map(|(frame, meta)| {
            let (reduced, m1) = call(&mut red, &frame, meta);
            let (held, m2) = call(&mut h, &reduced, m1.unwrap());
            let (smoothed, m3) = call(&mut s, &reduced, m1.unwrap());
            assert_eq!((m1, m2, m3), (Some(meta), Some(meta), Some(meta)));
            (reduced, held, smoothed, meta)
        })
        .collect()
}

#[test]
fn a_chain_behind_spectrum_is_independent_of_the_block_size() {
    let input: Vec<C32> = signal(20_000, 4645, 0.07);
    let whole = chain(&input, None);
    assert!(whole.len() >= 50);
    for plan in twenty_plans(4646) {
        let got = chain(&input, Some(plan));
        assert_eq!(got.len(), whole.len());
        for (a, b) in got.iter().zip(&whole) {
            assert_eq!(bits(&a.0), bits(&b.0));
            assert_eq!(bits(&a.1), bits(&b.1));
            assert_eq!(bits(&a.2), bits(&b.2));
            assert_eq!(a.3, b.3);
        }
    }
    // The tone at 0.07 cycles per sample stays the strongest bin of the reduced frames.
    let (reduced, held, _, _) = whole.last().unwrap();
    let peak = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    let tone_bin = ((0.5 + 0.07) * 256.0) as usize;
    assert!((tone_bin * 100 / 256).abs_diff(peak(reduced)) <= 1);
    assert_eq!(peak(held), peak(reduced));
}
