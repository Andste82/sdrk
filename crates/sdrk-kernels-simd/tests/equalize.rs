//! `dot_complex` and `equalize` against the scalar, bit for bit at the level of the
//! running build: `dot_complex` at every length up to 200 (every tail of the blocks of eight
//! samples) and at every start offset within a vector, with mixed magnitudes and with special
//! values (signed zeros, infinities, NaN, denormals, huge values); `equalize` with every
//! constellation and tap count class, with and without feedback taps and phase tracker, on noisy
//! streams, with step sizes at both ends, and in chunks.
#![allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

mod common;

use common::{Rng, c32_noise};
use sdrk_core::kernels::constellation::Qam;
use sdrk_core::kernels::dot::DotComplex;
use sdrk_core::kernels::equalize::{EqConstellation, EqParams, Equalize, EqualizeState};
use sdrk_core::{C32, Error, Reference};
use sdrk_kernels_scalar::Scalar;
use sdrk_kernels_simd::Simd;

/// Start offsets in samples: the kernels must not depend on the alignment of the buffers.
const OFFSETS: [usize; 4] = [0, 1, 2, 3];

/// The bits of a result, with every NaN folded to one value (the sign and payload of a NaN are
/// not part of the contract).
fn bits(v: C32) -> (u32, u32) {
    let b = |x: f32| if x.is_nan() { u32::MAX } else { x.to_bits() };
    (b(v.re), b(v.im))
}

/// Samples of mixed magnitudes, so that the order of the additions shows in the bits.
fn mixed(rng: &mut Rng, n: usize) -> Vec<C32> {
    let scales = [1.0f32, -1e-3, 1e4, -7.5, 3e-20, 1e19];
    (0..n)
        .map(|_| {
            let s = scales[rng.below(scales.len())];
            C32::new(rng.unit() * s, rng.unit() * s)
        })
        .collect()
}

/// A special value or a plain one.
fn special(rng: &mut Rng) -> f32 {
    let v = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1e-40,
        -1e-45,
        f32::MAX,
        f32::MIN,
        1.0,
    ];
    if rng.below(4) == 0 {
        v[rng.below(v.len())]
    } else {
        rng.unit()
    }
}

#[test]
fn dot_complex_is_bit_exact_at_every_length_and_offset() {
    let mut rng = Rng::new(596);
    for n in 0..=200 {
        let x = mixed(&mut rng, n + 3);
        let w = mixed(&mut rng, n + 3);
        for off in OFFSETS {
            let (xs, ws) = (&x[off..off + n], &w[3 - off..3 - off + n]);
            assert_eq!(
                bits(Simd.dot_complex(xs, ws).unwrap()),
                bits(Scalar.dot_complex(xs, ws).unwrap()),
                "n {n} offset {off}"
            );
        }
    }
}

#[test]
fn dot_complex_is_bit_exact_with_special_values() {
    let mut rng = Rng::new(597);
    for n in [0usize, 1, 2, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65] {
        for _ in 0..200 {
            let x: Vec<C32> = (0..n)
                .map(|_| C32::new(special(&mut rng), special(&mut rng)))
                .collect();
            let w: Vec<C32> = (0..n)
                .map(|_| C32::new(special(&mut rng), special(&mut rng)))
                .collect();
            assert_eq!(
                bits(Simd.dot_complex(&x, &w).unwrap()),
                bits(Scalar.dot_complex(&x, &w).unwrap()),
                "n {n}"
            );
        }
    }
    // Signed zeros: the sum of `-0` products is `+0`, as in the scalar.
    let z = [C32::new(-0.0, -0.0); 3];
    let one = [C32::new(1.0, 0.0); 3];
    assert_eq!(
        bits(Simd.dot_complex(&z, &one).unwrap()),
        bits(Scalar.dot_complex(&z, &one).unwrap())
    );
    assert_eq!(Simd.dot_complex(&[], &[]).unwrap().re.to_bits(), 0);
}

#[test]
fn dot_complex_checks_the_lengths() {
    let x = [C32::new(1.0, 0.0); 4];
    assert_eq!(
        Simd.dot_complex(&x, &x[..3]),
        Err(Error::LengthMismatch {
            expected: 4,
            got: 3
        })
    );
}

/// A noisy QPSK, BPSK or 8PSK stream through a short channel, scaled by `gain`.
fn stream(rng: &mut Rng, n: usize, gain: f32) -> Vec<C32> {
    let noise = c32_noise(rng, n, 0.1);
    let mut prev = C32::new(0.0, 0.0);
    (0..n)
        .map(|k| {
            let a = rng.below(8) as f32 * core::f32::consts::FRAC_PI_4 + 0.3;
            let s = C32::new(libm::cosf(a), libm::sinf(a));
            let y = s + prev * C32::new(0.3, -0.2) + noise[k];
            prev = s;
            y * gain
        })
        .collect()
}

#[test]
fn equalize_is_bit_exact_with_the_scalar() {
    let mut rng = Rng::new(596);
    let constellations = [
        EqConstellation::Bpsk,
        EqConstellation::Qpsk,
        EqConstellation::Psk8,
        EqConstellation::Qam16,
        EqConstellation::Qam64,
        EqConstellation::Qam256,
        EqConstellation::Qam1024,
    ];
    for (case, taps) in [3usize, 5, 7, 9, 11, 15, 17, 23, 31, 63]
        .into_iter()
        .enumerate()
    {
        let c = constellations[case % constellations.len()];
        let feedback = [0usize, 3, 0, 5, 1][case % 5].min(63 - taps);
        for (mu_cma, mu_dd, cma, phase_bw) in [
            (0.05, 0.02, 300u32, 0.02),
            (1.0, 1.0, 50, 0.2),
            (1e-5, 1e-5, 0, 0.0),
        ] {
            let gain = [1.0f32, 0.5, 3.0][case % 3];
            let input = stream(&mut rng, 1500, gain);
            let mut a = EqualizeState::new(
                vec![C32::default(); taps + feedback],
                vec![C32::default(); taps + feedback],
                EqParams {
                    constellation: c,
                    feedback_taps: feedback,
                    mu_cma,
                    mu_dd,
                    cma_symbols: cma,
                    phase_bw,
                },
            )
            .unwrap();
            let mut b = a.clone();
            let mut out_a = vec![C32::default(); input.len()];
            let mut out_b = vec![C32::default(); input.len()];
            Scalar.equalize(&mut a, &input, &mut out_a).unwrap();
            // The SIMD run in chunks of 1 to 97 symbols.
            let mut at = 0;
            while at < input.len() {
                let len = (1 + rng.below(97)).min(input.len() - at);
                Simd.equalize(&mut b, &input[at..at + len], &mut out_b[at..at + len])
                    .unwrap();
                at += len;
            }
            let ob: Vec<_> = out_b.iter().map(|&v| bits(v)).collect();
            let oa: Vec<_> = out_a.iter().map(|&v| bits(v)).collect();
            assert_eq!(oa, ob, "taps {taps} mu {mu_cma}");
            let wa: Vec<_> = a.weights().iter().map(|&v| bits(v)).collect();
            let wb: Vec<_> = b.weights().iter().map(|&v| bits(v)).collect();
            assert_eq!(wa, wb, "taps {taps}");
            assert_eq!((a.mse().to_bits(), a.mode()), (b.mse().to_bits(), b.mode()));
            assert_eq!(
                (a.phase(), a.frequency().to_bits()),
                (b.phase(), b.frequency().to_bits())
            );
            let ha: Vec<_> = a.history().iter().map(|&v| bits(v)).collect();
            let hb: Vec<_> = b.history().iter().map(|&v| bits(v)).collect();
            assert_eq!(ha, hb, "taps {taps}");
        }
    }
}

#[test]
fn equalize_is_bit_exact_with_special_inputs() {
    let mut rng = Rng::new(597);
    let input: Vec<C32> = (0..3000)
        .map(|_| C32::new(special(&mut rng), special(&mut rng)))
        .collect();
    for c in [
        EqConstellation::Qpsk,
        EqConstellation::Psk8,
        EqConstellation::Qam16,
        EqConstellation::Qam64,
        EqConstellation::Qam256,
        EqConstellation::Qam1024,
    ] {
        let mut a = EqualizeState::new(
            [C32::default(); 13],
            [C32::default(); 13],
            EqParams {
                constellation: c,
                feedback_taps: 2,
                mu_cma: 0.1,
                mu_dd: 0.1,
                cma_symbols: 100,
                phase_bw: 0.05,
            },
        )
        .unwrap();
        let mut b = a.clone();
        let mut out_a = vec![C32::default(); input.len()];
        let mut out_b = vec![C32::default(); input.len()];
        Scalar.equalize(&mut a, &input, &mut out_a).unwrap();
        Simd.equalize(&mut b, &input, &mut out_b).unwrap();
        let oa: Vec<_> = out_a.iter().map(|&v| bits(v)).collect();
        let ob: Vec<_> = out_b.iter().map(|&v| bits(v)).collect();
        assert_eq!(oa, ob);
        assert!(
            a.weights()
                .iter()
                .all(|w| w.re.is_finite() && w.im.is_finite())
        );
    }
}

type Eq = EqualizeState<Vec<C32>, Vec<C32>>;

/// The bits of every value of `v`.
fn all_bits(v: &[C32]) -> Vec<(u32, u32)> {
    v.iter().map(|&x| bits(x)).collect()
}

/// The SIMD backend on a copy of `st`, in chunks of 1 to `max_chunk` symbols.
fn run_simd(rng: &mut Rng, st: &Eq, input: &[C32], max_chunk: usize) -> (Eq, Vec<C32>) {
    let mut b = st.clone();
    let mut out = vec![C32::default(); input.len()];
    let mut at = 0;
    while at < input.len() {
        let len = (1 + rng.below(max_chunk)).min(input.len() - at);
        Simd.equalize(&mut b, &input[at..at + len], &mut out[at..at + len])
            .unwrap();
        at += len;
    }
    (b, out)
}

/// `Scalar` (`reference` false) or `Reference` on a copy of `st`.
fn run_whole(st: &Eq, input: &[C32], reference: bool) -> (Eq, Vec<C32>) {
    let mut a = st.clone();
    let mut out = vec![C32::default(); input.len()];
    if reference {
        Reference.equalize(&mut a, input, &mut out).unwrap();
    } else {
        Scalar.equalize(&mut a, input, &mut out).unwrap();
    }
    (a, out)
}

/// The outputs and the whole state of `x` and of the SIMD run `b`, bit for bit.
fn compare(x: &(Eq, Vec<C32>), b: &(Eq, Vec<C32>), what: &str, name: &str) {
    assert_eq!(all_bits(&x.1), all_bits(&b.1), "{what}: outputs ({name})");
    assert_eq!(
        all_bits(x.0.weights()),
        all_bits(b.0.weights()),
        "{what}: weights ({name})"
    );
    assert_eq!(
        all_bits(x.0.history()),
        all_bits(b.0.history()),
        "{what}: history ({name})"
    );
    assert_eq!(
        (
            x.0.mse().to_bits(),
            x.0.mode(),
            x.0.phase(),
            x.0.frequency().to_bits()
        ),
        (
            b.0.mse().to_bits(),
            b.0.mode(),
            b.0.phase(),
            b.0.frequency().to_bits()
        ),
        "{what}: mse, mode and tracker ({name})"
    );
}

/// Runs `Scalar`, `Reference` and the SIMD backend (in chunks of 1 to `max_chunk` symbols) on
/// copies of `st` and compares the outputs and the whole state bit for bit.
fn check_all(rng: &mut Rng, st: &Eq, input: &[C32], max_chunk: usize, what: &str) {
    let b = run_simd(rng, st, input, max_chunk);
    compare(&run_whole(st, input, false), &b, what, "scalar");
    compare(&run_whole(st, input, true), &b, what, "reference");
}

const ALL: [EqConstellation; 7] = [
    EqConstellation::Bpsk,
    EqConstellation::Qpsk,
    EqConstellation::Psk8,
    EqConstellation::Qam16,
    EqConstellation::Qam64,
    EqConstellation::Qam256,
    EqConstellation::Qam1024,
];

fn state(
    c: EqConstellation,
    taps: usize,
    feedback: usize,
    cma: u32,
) -> EqualizeState<Vec<C32>, Vec<C32>> {
    EqualizeState::new(
        vec![C32::default(); taps + feedback],
        vec![C32::default(); taps + feedback],
        EqParams {
            constellation: c,
            feedback_taps: feedback,
            mu_cma: 0.05,
            mu_dd: 0.05,
            cma_symbols: cma,
            phase_bw: 0.05,
        },
    )
    .unwrap()
}

/// Points of the constellation `c` with noise, a carrier offset and a short channel: the
/// decisions see every level, and values near the thresholds.
fn grid_stream(rng: &mut Rng, c: EqConstellation, n: usize) -> Vec<C32> {
    let levels: &[f32] = match c {
        EqConstellation::Qam64 => Qam::Qam64.levels(),
        EqConstellation::Qam256 => Qam::Qam256.levels(),
        EqConstellation::Qam1024 => Qam::Qam1024.levels(),
        _ => Qam::Qam16.levels(),
    };
    let mut prev = C32::new(0.0, 0.0);
    (0..n)
        .map(|k| {
            let s = C32::new(
                levels[rng.below(levels.len())],
                levels[rng.below(levels.len())],
            );
            let turn = C32::new(libm::cosf(0.001 * k as f32), libm::sinf(0.001 * k as f32));
            let y = (s + prev * C32::new(0.1, 0.05)) * turn
                + C32::new(rng.unit() * 0.05, rng.unit() * 0.05);
            prev = s;
            y
        })
        .collect()
}

/// The linear path (no feedback taps) at every tap count, every constellation, blind start and
/// decision mode, in chunks that cross the runs of 64 symbols at every offset.
#[test]
fn equalize_linear_path_is_bit_exact_at_every_tap_count() {
    let mut rng = Rng::new(801);
    for taps in (3..=63).step_by(2) {
        let c = ALL[(taps / 2) % ALL.len()];
        let input = grid_stream(&mut rng, c, 700);
        for cma in [0u32, 150, u32::MAX] {
            let st = state(c, taps, 0, cma);
            check_all(
                &mut rng,
                &st,
                &input,
                130,
                &format!("taps {taps} {c:?} cma {cma}"),
            );
        }
    }
}

/// Every constellation in decision mode on its own points (the decisions of every level and
/// the values near the thresholds), linear and joint, with the tracker turned.
#[test]
fn equalize_decisions_are_bit_exact_on_every_constellation() {
    let mut rng = Rng::new(802);
    for c in ALL {
        let input = grid_stream(&mut rng, c, 3000);
        for feedback in [0usize, 4] {
            let mut st = state(c, 11, feedback, 0);
            st.set_phase(0x1234_5678);
            st.set_frequency(0.001);
            check_all(
                &mut rng,
                &st,
                &input,
                200,
                &format!("{c:?} feedback {feedback}"),
            );
        }
    }
}

/// Special inputs (NaN, infinities, huge values, denormals, zeros) on the linear path: outputs
/// of zero, silent windows, non-finite steps and weights that overflow and return to the start.
#[test]
fn equalize_linear_path_is_bit_exact_with_special_inputs() {
    let mut rng = Rng::new(803);
    for c in ALL {
        for taps in [3usize, 11, 13, 31] {
            let input: Vec<C32> = (0..1500)
                .map(|k| {
                    if k % 97 < 20 {
                        C32::new(0.0, 0.0)
                    } else {
                        C32::new(special(&mut rng), special(&mut rng))
                    }
                })
                .collect();
            let st = state(c, taps, 0, 100);
            check_all(&mut rng, &st, &input, 97, &format!("{c:?} taps {taps}"));
        }
    }
}

/// Signed zeros on the linear path: runs of one symbol of signed zeros (`(+0, -0)`,
/// `(-0, +0)`, `(-0, -0)`, `(+0, +0)`) in CMA mode, where a silent window adapts nothing, so the
/// filter outputs are sums of signed-zero products at the start weights; the tracker phase in
/// every quadrant shows the sign of each zero in the output. At tap counts below, at and above
/// a block of eight lanes (the partial sums 0 to 3 of the SIMD filter skip the addition to the
/// start value `+0`, K-equalize-19).
#[test]
fn equalize_signed_zero_sums_are_bit_exact() {
    let mut rng = Rng::new(806);
    let zeros = [
        C32::new(0.0, -0.0),
        C32::new(-0.0, 0.0),
        C32::new(-0.0, -0.0),
        C32::new(0.0, 0.0),
    ];
    for c in ALL {
        for taps in [3usize, 5, 7, 9, 11, 13, 15, 17, 21] {
            let input: Vec<C32> = (0..400)
                .map(|k| {
                    if k % 7 == 3 && k > 200 {
                        zeros[rng.below(4)]
                    } else {
                        zeros[(k / 25) % 4]
                    }
                })
                .collect();
            for phase in [0u32, 0x2000_0000, 0x6000_0000, 0xA000_0000, 0xE000_0000] {
                let mut st = state(c, taps, 0, u32::MAX);
                st.set_phase(phase);
                check_all(
                    &mut rng,
                    &st,
                    &input,
                    70,
                    &format!("{c:?} taps {taps} phase {phase:#x}"),
                );
            }
        }
    }
}

/// Inputs far beyond full scale with the largest step: the new weights overflow, the start
/// weights return, and the next filter runs on them (the rare path after a fused update).
#[test]
fn equalize_overflowing_weights_are_bit_exact() {
    let mut rng = Rng::new(804);
    for c in ALL {
        for feedback in [0usize, 2] {
            let input: Vec<C32> = (0..800)
                .map(|_| {
                    let s = [1.0f32, 1e18, 3e37, 1e-20][rng.below(4)];
                    C32::new(rng.unit() * s, rng.unit() * s)
                })
                .collect();
            let mut st = EqualizeState::new(
                vec![C32::default(); 11 + feedback],
                vec![C32::default(); 11 + feedback],
                EqParams {
                    constellation: c,
                    feedback_taps: feedback,
                    mu_cma: 1.0,
                    mu_dd: 1.0,
                    cma_symbols: 60,
                    phase_bw: 0.2,
                },
            )
            .unwrap();
            st.set_frequency(0.1);
            check_all(
                &mut rng,
                &st,
                &input,
                64,
                &format!("{c:?} feedback {feedback}"),
            );
        }
    }
}

/// Weights near the largest `f32` (set through the parts of the state, with a full history):
/// the update overflows a weight, the weights return to the start weights, and the next
/// symbols filter with them; on the linear path this is the rare path after the fused update
/// and filter.
#[test]
fn equalize_weights_that_overflow_return_to_the_start_bit_exactly() {
    let mut rng = Rng::new(805);
    let mut resets = 0;
    for trial in 0..3000 {
        let c = ALL[trial % ALL.len()];
        let feedback = [0usize, 0, 3][trial % 3];
        let taps = [3usize, 11, 13][(trial / 3) % 3];
        let mut st = EqualizeState::new(
            vec![C32::default(); taps + feedback],
            vec![C32::default(); taps + feedback],
            EqParams {
                constellation: c,
                feedback_taps: feedback,
                mu_cma: 1.0,
                mu_dd: 1.0,
                cma_symbols: [0u32, 2][trial % 2],
                phase_bw: 0.05,
            },
        )
        .unwrap();
        let parts = st.parts_mut();
        for h in parts.hist.iter_mut() {
            *h = C32::new(rng.unit(), rng.unit());
        }
        let len = parts.weights.len();
        for w in parts.weights.iter_mut() {
            *w = C32::new(0.1 * rng.unit(), 0.1 * rng.unit());
        }
        for _ in 0..2 {
            let s = if rng.below(2) == 0 {
                3.2e38f32
            } else {
                -3.2e38
            };
            parts.weights[rng.below(len)] = C32::new(s, s * rng.unit());
        }
        let input: Vec<C32> = (0..12).map(|_| C32::new(rng.unit(), rng.unit())).collect();
        check_all(&mut rng, &st, &input, 5, &format!("trial {trial}"));
        // Whether the scalar returned to the start weights in the first symbols.
        let mut a = st.clone();
        let mut out = [C32::default(); 2];
        Scalar.equalize(&mut a, &input[..2], &mut out).unwrap();
        if a.weights()[taps / 2] == C32::new(1.0, 0.0) {
            resets += 1;
        }
    }
    assert!(
        resets > 10,
        "only {resets} trials returned to the start weights"
    );
}
