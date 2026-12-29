//! The examples of the documentation of `sdrk-core` that run `Scalar`, by kernel module and by
//! the item they document (the doctests of this crate; the module holds no code).
//!
//! # `basic`
//!
//! `sdrk_core::kernels::basic::Scale`:
//!
//! ```
//! use sdrk_core::{kernels::basic::Scale, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let input = [C32::new(1.0, -2.0)];
//! let mut output = [C32::default()];
//! Scalar.scale(&input, &mut output, 0.5)?;
//! assert_eq!(output[0], C32::new(0.5, -1.0));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `agc`
//!
//! `sdrk_core::kernels::agc::AgcState::gains`:
//!
//! ```
//! use sdrk_core::{kernels::agc::{Agc, AgcState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let rate = Rate::hz(48_000)?;
//! let mut a = AgcState::<C32>::new(0.5, 0.001, 0.01, -20.0, 60.0, 0.0, rate)?;
//! let mut b = a;
//! let x = [C32::new(0.3, 0.4), C32::new(0.0, 0.0), C32::new(-1.2, 0.5)];
//! let mut y = [C32::default(); 3];
//! Scalar.agc(&mut a, &x, &mut y)?;
//! let mut gains = [0.0; 3];
//! b.gains(&[0.5, 0.0, 1.3], &mut gains)?;
//! assert_eq!(a, b);
//! assert_eq!(y[2], x[2] * gains[2]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::agc::Agc`:
//!
//! ```
//! use sdrk_core::{kernels::agc::{Agc, AgcState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = AgcState::<C32>::new(0.5, 0.001, 0.01, -20.0, 60.0, 0.0, Rate::hz(48_000)?)?;
//! let input = [C32::new(0.01, 0.0); 4800];
//! let mut output = [C32::default(); 4800];
//! Scalar.agc(&mut state, &input, &mut output)?;
//! // A weak signal is amplified towards the reference amplitude.
//! assert!(output[4799].re > 0.4);
//! assert!(state.gain_db() > 30.0);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `auto_notch`
//!
//! `sdrk_core::kernels::auto_notch::AutoNotch`:
//!
//! ```
//! use sdrk_core::kernels::auto_notch::{AutoNotch, AutoNotchState};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = AutoNotchState::new([0.0f32; 32], [0.0f32; 40], 8, 0.05)?;
//! let input: Vec<f32> =
//!     (0..8000).map(|n| 0.5 * libm::sinf(2.0 * core::f32::consts::PI * 0.125 * n as f32)).collect();
//! let mut output = vec![0.0f32; 8000];
//! Scalar.auto_notch(&mut state, &input, &mut output)?;
//! // After the adaptation the tone is gone.
//! assert!(output[7000..].iter().all(|y| y.abs() < 0.01));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `biquad`
//!
//! `sdrk_core::kernels::biquad::Biquad`:
//!
//! ```
//! use sdrk_core::{kernels::biquad::{Biquad, BiquadState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // b = [0.5, 0.5, 0], a = [0, 0]: a two-point average.
//! let coefs = [[0.5f32, 0.5, 0.0, 0.0, 0.0]];
//! let mut state = BiquadState::<C32, _, _>::new(coefs, [C32::default(); 4])?;
//! let input = [C32::new(2.0, 0.0), C32::new(4.0, 2.0)];
//! let mut output = [C32::default(); 2];
//! Scalar.biquad(&mut state, &input, &mut output)?;
//! assert_eq!(output, [C32::new(1.0, 0.0), C32::new(3.0, 1.0)]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::biquad::BiquadReal`:
//!
//! ```
//! use sdrk_core::kernels::biquad::{BiquadReal, BiquadRealState};
//! use sdrk_kernels_scalar::Scalar;
//! let coefs = [[0.5f32, 0.5, 0.0, 0.0, 0.0]];
//! let mut state = BiquadRealState::<f32, _, _>::new(coefs, [0.0f32; 4])?;
//! let mut output = [0.0f32; 3];
//! Scalar.biquad_real(&mut state, &[2.0, 4.0, 6.0], &mut output)?;
//! assert_eq!(output, [1.0, 3.0, 5.0]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `channelize`
//!
//! `sdrk_core::kernels::channelize::ChannelizeState`:
//!
//! ```
//! use sdrk_core::kernels::channelize::{Channelize, ChannelizeState};
//! use sdrk_core::C32;
//! use sdrk_kernels_scalar::Scalar;
//! // 4 channels with 4 taps per branch: a prototype of 16 taps (here a plain average).
//! let mut state =
//!     ChannelizeState::<C32, _, _, _>::new([1.0f32 / 16.0; 16], 4, [C32::default(); 32], [C32::default(); 2])?;
//! // A tone exactly on channel 1 (fs / 4).
//! let input: Vec<C32> = (0..64)
//!     .map(|n| {
//!         let p = core::f32::consts::FRAC_PI_2 * (n % 4) as f32;
//!         C32::new(p.cos(), p.sin())
//!     })
//!     .collect();
//! let mut output = vec![C32::default(); 4 * 32];
//! let p = Scalar.channelize(&mut state, &input, &mut output)?;
//! assert_eq!((p.consumed, p.produced), (64, 128)); // 32 steps of 4 channels
//! let last = &output[124..128];
//! assert!(last[0].norm_sqr() < 1e-12 && last[2].norm_sqr() < 1e-12 && last[3].norm_sqr() < 1e-12);
//! // The averaging prototype has gain 1 at DC; the mixer of channel 1 removes the tone.
//! assert!((last[1].norm_sqr() - 1.0).abs() < 1e-5);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `constellation`
//!
//! `sdrk_core::kernels::constellation::QamSoftBits`:
//!
//! ```
//! use sdrk_core::kernels::constellation::{Qam, QamSoftBits};
//! use sdrk_core::C32;
//! use sdrk_kernels_scalar::Scalar;
//! let q = Qam::Qam16;
//! let mut bits = [0.0f32; 4];
//! // The point of symbol 0b1110: in-phase level +1 (bits 11), quadrature level +3 (bits 10).
//! Scalar.qam_soft_bits(q, &[q.point(0b1110)], &mut bits, 1.0)?;
//! assert_eq!(bits.map(|b| b > 0.0), [true, true, true, false]);
//! assert!(Scalar.qam_soft_bits(q, &[q.point(0)], &mut [0.0; 3], 1.0).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `convert`
//!
//! `sdrk_core::kernels::convert::Convert`:
//!
//! ```
//! use sdrk_core::{kernels::convert::Convert, CQ15, Q15};
//! use sdrk_kernels_scalar::Scalar;
//! use sdrk_io::formats;
//!
//! // One CU8 sample: I = 255, Q = 0 (zero is at 127.5).
//! let mut out = [CQ15::default()];
//! let n = Scalar.convert(&formats::CU8, &[255, 0], &mut out)?;
//! assert_eq!(n, 1);
//! assert_eq!(out[0], CQ15 { re: Q15(32640), im: Q15(-32640) });
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::convert::ConvertReal`:
//!
//! ```
//! use sdrk_core::{kernels::convert::ConvertReal, Q15};
//! use sdrk_kernels_scalar::Scalar;
//! use sdrk_io::formats;
//!
//! let mut out = [Q15(0); 2];
//! let n = Scalar.convert_real(&formats::RS16, &[0x00, 0x40, 0x00, 0xC0], &mut out)?;
//! assert_eq!((n, out), (2, [Q15(16384), Q15(-16384)]));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::convert::ConvertOut`:
//!
//! ```
//! use sdrk_core::{kernels::convert::ConvertOut, C32};
//! use sdrk_kernels_scalar::Scalar;
//! use sdrk_io::formats;
//!
//! // Zero is at 127.5 for `U8`: 0.0 rounds to the even neighbour 128, -1.0 gives 0.
//! let mut bytes = [0u8; 2];
//! let n = Scalar.convert_out(&formats::CU8, &[C32::new(0.0, -1.0)], &mut bytes)?;
//! assert_eq!((n, bytes), (2, [128, 0]));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::convert::ConvertOutReal`:
//!
//! ```
//! use sdrk_core::{kernels::convert::ConvertOutReal, Q15};
//! use sdrk_kernels_scalar::Scalar;
//! use sdrk_io::formats;
//!
//! let mut bytes = [0u8; 4];
//! let n = Scalar.convert_out_real(&formats::RS16, &[Q15(16384), Q15(-16384)], &mut bytes)?;
//! assert_eq!((n, bytes), (4, [0x00, 0x40, 0x00, 0xC0]));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `costas`
//!
//! `sdrk_core::kernels::costas::CostasState::reset`:
//!
//! ```
//! use sdrk_core::{kernels::costas::{Costas, CostasConstellation, CostasState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut st = CostasState::new(CostasConstellation::Bpsk, 0.05, 0.7071, 0.05)?;
//! let input = [C32::new(0.6, 0.8); 64];
//! let mut out = [C32::default(); 64];
//! Scalar.costas(&mut st, &input, &mut out)?;
//! assert_ne!(st.phase(), 0);
//! st.reset();
//! assert_eq!(st, CostasState::new(CostasConstellation::Bpsk, 0.05, 0.7071, 0.05)?);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::costas::Costas`:
//!
//! ```
//! use sdrk_core::{kernels::costas::{Costas, CostasConstellation, CostasState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // QPSK symbols rotated by 30 degrees: the loop turns them back onto the diagonals.
//! let (s, c) = (0.5f32, 0.75f32.sqrt());
//! let input: Vec<C32> = (0..2000)
//!     .map(|k| {
//!         let p = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)][(k * 7 % 11) % 4];
//!         let (re, im) = (p.0 * 0.7071f32, p.1 * 0.7071f32);
//!         C32::new(re * c - im * s, re * s + im * c)
//!     })
//!     .collect();
//! let mut st = CostasState::new(CostasConstellation::Qpsk, 0.02, 0.7071, 0.05)?;
//! let mut out = vec![C32::default(); input.len()];
//! Scalar.costas(&mut st, &input, &mut out)?;
//! assert!(st.locked());
//! let y = out[1999];
//! assert!((y.re.abs() - 0.7071).abs() < 1e-3 && (y.im.abs() - 0.7071).abs() < 1e-3);
//!
//! // 16-QAM turned by 0.3 rad: the decision-directed loop turns it back onto the grid.
//! use sdrk_core::kernels::constellation::Qam;
//! let (s, c) = (0.3f32.sin(), 0.3f32.cos());
//! let input: Vec<C32> = (0u32..3000)
//!     .map(|k| Qam::Qam16.point(k.wrapping_mul(2_654_435_761) >> 28))
//!     .map(|p| C32::new(p.re * c - p.im * s, p.re * s + p.im * c))
//!     .collect();
//! let mut st = CostasState::new(CostasConstellation::Qam16, 0.02, 0.7071, 0.05)?;
//! let mut out = vec![C32::default(); input.len()];
//! Scalar.costas(&mut st, &input, &mut out)?;
//! assert!(st.locked());
//! let (y, d) = (out[2999], Qam::Qam16.decide(out[2999]));
//! assert!((y - d).norm_sqr() < 1e-6);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `decim`
//!
//! `sdrk_core::kernels::decim::FirDecimState`:
//!
//! ```
//! use sdrk_core::{kernels::decim::{FirDecimate, FirDecimState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = FirDecimState::<C32, _, _>::new([1.0f32, 1.0], [C32::default(); 1], 2)?;
//! let input: Vec<C32> = (1..=6).map(|v| C32::new(v as f32, 0.0)).collect();
//! let mut output = [C32::default(); 3];
//! let p = Scalar.fir_decimate(&mut state, &input, &mut output)?;
//! assert_eq!((p.consumed, p.produced), (6, 3));
//! assert_eq!(output.map(|s| s.re), [1.0, 5.0, 9.0]);
//! assert_eq!(state.factor(), 2);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::decim::ResampleState`:
//!
//! ```
//! use sdrk_core::{kernels::decim::{Resample, ResampleState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // Zero-order hold by 2: two taps of 1.
//! let mut state = ResampleState::<C32, _, _, _>::new([1.0f32, 1.0], [C32::default(); 1], [0.0f32; 0], 2, 1)?;
//! let input = [C32::new(1.0, 0.0), C32::new(2.0, 0.0)];
//! let mut output = [C32::default(); 4];
//! let p = Scalar.resample(&mut state, &input, &mut output)?;
//! assert_eq!((p.consumed, p.produced), (2, 4));
//! assert_eq!(output.map(|s| s.re), [1.0, 1.0, 2.0, 2.0]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::decim::ResampleRealState`:
//!
//! ```
//! use sdrk_core::kernels::decim::{ResampleReal, ResampleRealState};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = ResampleRealState::<f32, _, _, _>::new([1.0f32], [0.0f32; 1], [0.0f32; 0], 1, 2)?;
//! let mut output = [0.0f32; 2];
//! let p = Scalar.resample_real(&mut state, &[1.0, 2.0, 3.0, 4.0], &mut output)?;
//! assert_eq!((p.consumed, p.produced), (4, 2));
//! assert_eq!(output, [1.0, 3.0]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `demod`
//!
//! `sdrk_core::kernels::demod::QuadDemodState`:
//!
//! ```
//! use sdrk_core::{kernels::demod::{QuadDemod, QuadDemodState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = QuadDemodState::<C32>::new();
//! // A quarter turn per sample gives pi / 2 after the first sample.
//! let input = [C32::new(1.0, 0.0), C32::new(0.0, 1.0), C32::new(-1.0, 0.0)];
//! let mut output = [0.0f32; 3];
//! Scalar.quad_demod(&mut state, &input, &mut output, 1.0)?;
//! assert_eq!(output[0], 0.0);
//! assert!((output[1] - core::f32::consts::FRAC_PI_2).abs() < 1e-6);
//! assert!((output[2] - core::f32::consts::FRAC_PI_2).abs() < 1e-6);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::demod::QuadDemod`:
//!
//! ```
//! use sdrk_core::{kernels::demod::{QuadDemod, QuadDemodState}, CQ15, Q15};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = QuadDemodState::<CQ15>::new();
//! // A quarter turn per sample is 0.5 in units of pi.
//! let q = |re, im| CQ15 { re: Q15(re), im: Q15(im) };
//! let input = [q(16384, 0), q(0, 16384), q(-16384, 0)];
//! let mut output = [Q15(0); 3];
//! Scalar.quad_demod(&mut state, &input, &mut output, Q15(32767))?;
//! assert_eq!(output[0], Q15(0));
//! assert!((i32::from(output[1].0) - 16384).abs() <= 1);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::demod::Deemphasis`:
//!
//! ```
//! use sdrk_core::{kernels::demod::{Deemphasis, DeemphasisState}, Rate};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = DeemphasisState::<f32>::new(1.0, Rate::hz(1)?)?;
//! let mut output = [0.0f32; 2];
//! Scalar.deemphasis(&mut state, &[1.0, 1.0], &mut output)?;
//! assert!(output[0] > 0.6 && output[1] > output[0]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::demod::DcBlock`:
//!
//! ```
//! use sdrk_core::{kernels::demod::{DcBlock, DcBlockState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = DcBlockState::<C32>::new(0.5)?;
//! let input = [C32::new(1.0, 0.0); 3];
//! let mut output = [C32::default(); 3];
//! Scalar.dc_block(&mut state, &input, &mut output)?;
//! assert_eq!(output.map(|s| s.re), [1.0, 0.5, 0.25]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::demod::DcBlockReal`:
//!
//! ```
//! use sdrk_core::kernels::demod::{DcBlockReal, DcBlockRealState};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = DcBlockRealState::<f32>::new(0.5)?;
//! let mut output = [0.0f32; 3];
//! Scalar.dc_block_real(&mut state, &[1.0; 3], &mut output)?;
//! assert_eq!(output, [1.0, 0.5, 0.25]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `differential`
//!
//! `sdrk_core::kernels::differential::DifferentialDetect`:
//!
//! ```
//! use sdrk_core::{kernels::differential::{DifferentialDetect, DifferentialState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // Two lanes, each against its own sample of the step before.
//! let mut state = DifferentialState::new(1, 2, [C32::default(); 2])?;
//! state.load(&[C32::new(1.0, 0.0), C32::new(0.0, 1.0)])?;
//! // Lane 0 turns by a quarter turn, lane 1 by a half turn.
//! let input = [C32::new(0.0, 1.0), C32::new(0.0, -1.0)];
//! let mut output = [C32::default(); 2];
//! Scalar.differential_detect(&mut state, &input, &mut output)?;
//! assert_eq!(output, [C32::new(0.0, 1.0), C32::new(-1.0, 0.0)]);
//! // One sample is no whole step of two lanes.
//! assert!(Scalar.differential_detect(&mut state, &input[..1], &mut output[..1]).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `differential_encode`
//!
//! `sdrk_core::kernels::differential_encode::DifferentialEncode`:
//!
//! ```
//! use sdrk_core::kernels::differential_encode::{
//!     DifferentialEncode, DifferentialEncodeState, FRAME_START,
//! };
//! use sdrk_core::C32;
//! use sdrk_kernels_scalar::Scalar;
//! let (one, j) = (C32::new(1.0, 0.0), C32::new(0.0, 1.0));
//! // Two lanes, both from 1 at the start of a frame.
//! let mut state = DifferentialEncodeState::new(2, [C32::default(); 2])?;
//! // Lane 0 turns by a quarter turn per step, lane 1 by a half turn; the third step starts a
//! // frame.
//! let mut output = [C32::default(); 6];
//! Scalar.differential_encode(&mut state, &[0, 1, FRAME_START], &[j, -one, j, -one, j, -one], &mut output)?;
//! assert_eq!(output, [j, -one, -one, one, j, -one]);
//! assert_eq!(state.last(), [j, -one]);
//! // One tag per step, or none.
//! assert!(Scalar.differential_encode(&mut state, &[0, 1], &[j, j], &mut output[..2]).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `dot`
//!
//! `sdrk_core::kernels::dot::Dot`:
//!
//! ```
//! use sdrk_core::{kernels::dot::Dot, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let x = [C32::new(1.0, 2.0), C32::new(3.0, -1.0)];
//! let y = Scalar.dot(&x, &[0.5, 2.0])?;
//! assert_eq!(y, C32::new(6.5, -1.0));
//! assert!(Scalar.dot(&x, &[1.0]).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::dot::DotReal`:
//!
//! ```
//! use sdrk_core::{kernels::dot::DotReal, Q15};
//! use sdrk_kernels_scalar::Scalar;
//! let x = [Q15(16384), Q15(16384)];
//! let y = Scalar.dot_real(&x, &[Q15(16384), Q15(-8192)])?;
//! assert_eq!(y, Q15(4096)); // 0.5 * 0.5 + 0.5 * -0.25 = 0.125
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::dot::DotComplex`:
//!
//! ```
//! use sdrk_core::{kernels::dot::DotComplex, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let x = [C32::new(1.0, 2.0), C32::new(3.0, -1.0)];
//! let w = [C32::new(0.5, 0.0), C32::new(0.0, 1.0)];
//! // (1 + 2j) 0.5 + (3 - j) j = 0.5 + j + 1 + 3j
//! assert_eq!(Scalar.dot_complex(&x, &w)?, C32::new(1.5, 4.0));
//! assert!(Scalar.dot_complex(&x, &w[..1]).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `equalize`
//!
//! `sdrk_core::kernels::equalize::EqualizeState::reset`:
//!
//! ```
//! use sdrk_core::{kernels::equalize::{EqConstellation, EqMode, EqParams, Equalize,
//!     EqualizeState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let p = EqParams { constellation: EqConstellation::Bpsk, cma_symbols: 4, ..EqParams::default() };
//! let mut st = EqualizeState::new([C32::default(); 3], [C32::default(); 3], p)?;
//! let mut out = [C32::default(); 8];
//! Scalar.equalize(&mut st, &[C32::new(0.5, 0.0); 8], &mut out)?;
//! assert_eq!(st.mode(), EqMode::Decision);
//! st.reset();
//! assert_eq!((st.mode(), st.mse(), st.weights()[1]), (EqMode::Cma, 1.0, C32::new(1.0, 0.0)));
//! assert_eq!((st.phase(), st.frequency()), (0, 0.0));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::equalize::equalize_with`:
//!
//! ```
//! use sdrk_core::{kernels::equalize::{equalize_with, EqParams, EqualizeState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let p = EqParams { cma_symbols: 0, mu_dd: 1e-5, phase_bw: 0.0, ..EqParams::default() };
//! let mut st = EqualizeState::new([C32::default(); 3], [C32::default(); 3], p)?;
//! let mut out = [C32::default(); 3];
//! let x = C32::new(0.5, 0.5);
//! equalize_with(&Scalar, &mut st, &[x; 3], &mut out)?;
//! // The centre tap delays by one symbol.
//! assert_eq!(out[0], C32::new(0.0, 0.0));
//! assert!((out[1] - x).norm_sqr() < 1e-6);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::equalize::Equalize`:
//!
//! ```
//! use sdrk_core::{kernels::equalize::{EqMode, EqParams, Equalize, EqualizeState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // QPSK through the channel 1 + 0.4 z^-1, turned by 0.5 rad: CMA, then decisions with the
//! // phase tracker, remove the echo and the phase.
//! let h = core::f32::consts::FRAC_1_SQRT_2;
//! let sym: Vec<C32> = (0u32..6000)
//!     .map(|k| {
//!         let b = k.wrapping_mul(2_654_435_761) >> 30;
//!         C32::new(if b & 1 == 0 { h } else { -h }, if b & 2 == 0 { h } else { -h })
//!     })
//!     .collect();
//! let turn = C32::new(0.5f32.cos(), 0.5f32.sin());
//! let input: Vec<C32> = (0..sym.len())
//!     .map(|k| (if k == 0 { sym[0] } else { sym[k] + sym[k - 1] * 0.4 }) * turn)
//!     .collect();
//! let mut st = EqualizeState::new([C32::default(); 11], [C32::default(); 11], EqParams::default())?;
//! let mut out = vec![C32::default(); input.len()];
//! Scalar.equalize(&mut st, &input, &mut out)?;
//! assert_eq!(st.mode(), EqMode::Decision);
//! assert!(st.mse() < 1e-3);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `fft`
//!
//! `sdrk_core::kernels::fft::FftPlan`:
//!
//! ```
//! use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
//! use sdrk_core::C32;
//! use sdrk_kernels_scalar::Scalar;
//! let plan = FftPlan::<C32, _>::new(16, [C32::default(); 8])?;
//! let mut data = [C32::default(); 16];
//! data[0] = C32::new(1.0, 0.0);
//! Scalar.fft(&plan, &mut data, Direction::Forward, Scaling::Default)?;
//! assert!(data.iter().all(|x| (x.re - 1.0).abs() < 1e-6 && x.im.abs() < 1e-6));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::fft::Fft`:
//!
//! ```
//! use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
//! use sdrk_core::{CQ15, Q15};
//! use sdrk_kernels_scalar::Scalar;
//! let plan = FftPlan::<CQ15, _>::new(16, [CQ15::default(); 8])?;
//! let mut data = [CQ15::default(); 16];
//! data[1] = CQ15 { re: Q15(16384), im: Q15(0) };
//! let scale = Scalar.fft(&plan, &mut data, Direction::Forward, Scaling::BlockFloat)?;
//! // The impulse (value 0.5 at n = 1) has a flat spectrum of magnitude 0.5; BlockFloat did
//! // not have to shrink it much.
//! assert!(scale.exponent <= 4);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::fft::RealFft`:
//!
//! ```
//! use sdrk_core::kernels::fft::{RealFft, RealFftPlan};
//! use sdrk_core::C32;
//! use sdrk_kernels_scalar::Scalar;
//! let plan = RealFftPlan::new(32, [C32::default(); 8], [C32::default(); 16])?;
//! let x: Vec<f32> = (0..32).map(|n| (n % 2) as f32).collect(); // alternating 0, 1
//! let mut bins = [C32::default(); 17];
//! let mut scratch = [C32::default(); 16];
//! Scalar.rfft(&plan, &x, &mut bins, &mut scratch)?;
//! assert!((bins[0].re - 16.0).abs() < 1e-4); // DC = sum
//! assert!((bins[16].re + 16.0).abs() < 1e-4); // Nyquist = -sum of the odd samples
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `filter`
//!
//! `sdrk_core::kernels::filter::Fir`:
//!
//! ```
//! use sdrk_core::{kernels::filter::{Fir, FirState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = FirState::<C32, _, _>::new([0.5f32, 0.5], [C32::default(); 1])?;
//! let input = [C32::new(2.0, 0.0), C32::new(4.0, 2.0)];
//! let mut output = [C32::default(); 2];
//! Scalar.fir(&mut state, &input, &mut output)?;
//! assert_eq!(output, [C32::new(1.0, 0.0), C32::new(3.0, 1.0)]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `fused`
//!
//! `sdrk_core::fused::ddc_chained`:
//!
//! ```
//! use sdrk_core::{fused::ddc_chained, kernels::{decim::FirDecimState, mix::Nco}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut nco = Nco::from_increment(0);
//! let mut fir = FirDecimState::<C32, _, _>::new([1.0f32], [], 3)?;
//! let input = [C32::new(1.0, 0.0); 9];
//! let (mut output, mut scratch) = ([C32::default(); 2], [C32::default(); 9]);
//! // Two outputs fit: the call stops after 6 of the 9 input samples.
//! let p = ddc_chained(&Scalar, &mut nco, &mut fir, &input, &mut output, &mut scratch)?;
//! assert_eq!((p.consumed, p.produced), (6, 2));
//! assert_eq!(nco.phase(), 0);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::fused::duc_chained`:
//!
//! ```
//! use sdrk_core::{fused::duc_chained, kernels::{interp::FirInterpState, mix::Nco}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut nco = Nco::from_increment(0);
//! let mut fir = FirInterpState::<C32, _, _, _>::new([1.0f32; 4], [C32::default(); 1], [0.0f32; 0], 4)?;
//! let input = [C32::new(1.0, 0.0); 5];
//! let (mut output, mut scratch) = ([C32::default(); 10], [C32::default(); 20]);
//! // The output holds 10 samples, which is 2 whole input samples.
//! let p = duc_chained(&Scalar, &mut fir, &mut nco, &input, &mut output, &mut scratch)?;
//! assert_eq!((p.consumed, p.produced), (2, 8));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::fused::fm_demod_chained`:
//!
//! ```
//! use sdrk_core::{fused::fm_demod_chained, kernels::demod::{DeemphasisState, QuadDemodState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut quad = QuadDemodState::<C32>::new();
//! let mut deemph = DeemphasisState::<f32>::new(50e-6, Rate::hz(240_000)?)?;
//! let input = [C32::new(1.0, 0.0); 4];
//! let (mut audio, mut scratch) = ([1.0f32; 4], [0.0f32; 2]);
//! fm_demod_chained(&Scalar, &mut quad, &mut deemph, &input, &mut audio, &mut scratch, 1.0)?;
//! assert_eq!(audio, [0.0; 4]); // a constant carrier has no deviation
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::fused::Ddc`:
//!
//! ```
//! use sdrk_core::{kernels::{decim::FirDecimState, fused::Ddc, mix::Nco}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // Mix a tone at a quarter of the sample rate to DC and decimate by 2 (one tap).
//! let mut nco = Nco::from_increment(3 << 30); // -fs/4
//! let mut fir = FirDecimState::<C32, _, _>::new([1.0f32], [], 2)?;
//! let input: Vec<C32> = (0..8)
//!     .map(|n| C32::new([1.0, 0.0, -1.0, 0.0][n % 4], [0.0, 1.0, 0.0, -1.0][n % 4]))
//!     .collect();
//! let (mut output, mut scratch) = ([C32::default(); 4], [C32::default(); 8]);
//! let p = Scalar.ddc(&mut nco, &mut fir, &input, &mut output, &mut scratch)?;
//! assert_eq!((p.consumed, p.produced), (8, 4));
//! assert!(output.iter().all(|s| (s.re - 1.0).abs() < 1e-5 && s.im.abs() < 1e-5));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::fused::Duc`:
//!
//! ```
//! use sdrk_core::{kernels::{fused::Duc, interp::FirInterpState, mix::Nco}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // Zero-order hold by 2, then mix up by fs/4.
//! let mut nco = Nco::from_increment(1 << 30);
//! let mut fir = FirInterpState::<C32, _, _, _>::new([1.0f32, 1.0], [C32::default(); 1], [0.0f32; 0], 2)?;
//! let input = [C32::new(1.0, 0.0); 4];
//! let (mut output, mut scratch) = ([C32::default(); 8], [C32::default(); 8]);
//! let p = Scalar.duc(&mut fir, &mut nco, &input, &mut output, &mut scratch)?;
//! assert_eq!((p.consumed, p.produced), (4, 8));
//! assert!((output[1].im - 1.0).abs() < 1e-5);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::fused::FmDemod`:
//!
//! ```
//! use sdrk_core::{kernels::{demod::{DeemphasisState, QuadDemodState}, fused::FmDemod}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut quad = QuadDemodState::<C32>::new();
//! let mut deemph = DeemphasisState::<f32>::new(1e-9, Rate::hz(1000)?)?; // almost no filtering
//! let input = [C32::new(1.0, 0.0), C32::new(0.0, 1.0), C32::new(-1.0, 0.0)];
//! let (mut audio, mut scratch) = ([0.0f32; 3], [0.0f32; 3]);
//! Scalar.fm_demod(&mut quad, &mut deemph, &input, &mut audio, &mut scratch, 1.0)?;
//! assert!((audio[1] - core::f32::consts::FRAC_PI_2).abs() < 1e-5);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `halfband`
//!
//! `sdrk_core::kernels::halfband::HalfbandState`:
//!
//! ```
//! use sdrk_core::{kernels::halfband::{HalfbandDecimate, HalfbandState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // N = 3: h = [0.25, 0.5, 0.25] (the taps at the even offsets from the centre vanish only for i >= 1).
//! let mut state = HalfbandState::<C32, _, _>::new([0.25f32, 0.5, 0.25], [C32::default(); 2])?;
//! let input: Vec<C32> = (1..=6).map(|v| C32::new(v as f32, 0.0)).collect();
//! let mut output = [C32::default(); 3];
//! let p = Scalar.halfband_decimate(&mut state, &input, &mut output)?;
//! assert_eq!((p.consumed, p.produced), (6, 3));
//! assert_eq!(output.map(|s| s.re), [0.25, 2.0, 4.0]);
//! // Taps with a non-zero tap at an even offset from the centre are rejected.
//! assert!(HalfbandState::<C32, _, _>::new([0.1f32, 0.2, 0.4, 0.2, 0.1, 0.0, 0.0], [C32::default(); 6]).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::halfband::HalfbandRealState`:
//!
//! ```
//! use sdrk_core::kernels::halfband::{HalfbandDecimateReal, HalfbandRealState};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = HalfbandRealState::<f32, _, _>::new([0.25f32, 0.5, 0.25], [0.0f32; 2])?;
//! let mut output = [0.0f32; 2];
//! let p = Scalar.halfband_decimate_real(&mut state, &[4.0, 4.0, 4.0, 4.0], &mut output)?;
//! assert_eq!((p.consumed, p.produced), (4, 2));
//! assert_eq!(output, [1.0, 4.0]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::halfband::RealToComplexState`:
//!
//! ```
//! use sdrk_core::{kernels::halfband::{RealToComplex, RealToComplexState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = RealToComplexState::<C32, _, _>::new([0.25f32, 0.5, 0.25], [C32::default(); 2])?;
//! let mut output = [C32::default(); 2];
//! let p = Scalar.real_to_complex(&mut state, &[1.0, 2.0, 3.0, 4.0], &mut output)?;
//! assert_eq!((p.consumed, p.produced), (4, 2));
//! // y[0] = 0.25 u[0] = 0.25; y[1] = 0.25 u[2] + 0.5 u[1] + 0.25 u[0] = -0.75 - 1.0j + 0.25.
//! assert_eq!(output, [C32::new(0.25, 0.0), C32::new(-0.5, -1.0)]);
//! assert_eq!(state.n_mod_4(), 0);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `interp`
//!
//! `sdrk_core::kernels::interp::FirInterpState`:
//!
//! ```
//! use sdrk_core::{kernels::interp::{FirInterpolate, FirInterpState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // Zero-order hold by 3: three taps of 1.
//! let mut state = FirInterpState::<C32, _, _, _>::new([1.0f32; 3], [C32::default(); 1], [0.0f32; 0], 3)?;
//! let input = [C32::new(1.0, 0.0), C32::new(2.0, 0.0)];
//! let mut output = [C32::default(); 6];
//! let p = Scalar.fir_interpolate(&mut state, &input, &mut output)?;
//! assert_eq!((p.consumed, p.produced), (2, 6));
//! assert_eq!(output.map(|s| s.re), [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
//! assert_eq!(state.factor(), 3);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::interp::FirInterpRealState`:
//!
//! ```
//! use sdrk_core::kernels::interp::{FirInterpolateReal, FirInterpRealState};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = FirInterpRealState::<f32, _, _, _>::new([1.0f32, 1.0], [0.0f32; 1], [0.0f32; 0], 2)?;
//! let mut output = [0.0f32; 4];
//! let p = Scalar.fir_interpolate_real(&mut state, &[3.0, 4.0], &mut output)?;
//! assert_eq!((p.consumed, p.produced), (2, 4));
//! assert_eq!(output, [3.0, 3.0, 4.0, 4.0]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `math`
//!
//! `sdrk_core::kernels::math::Add`:
//!
//! ```
//! use sdrk_core::{kernels::math::Add, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let a = [C32::new(1.0, 2.0)];
//! let b = [C32::new(0.5, -1.0)];
//! let mut out = [C32::default()];
//! Scalar.add(&a, &b, &mut out)?;
//! assert_eq!(out[0], C32::new(1.5, 1.0));
//! assert!(Scalar.add(&a, &[], &mut out).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::math::AddReal`:
//!
//! ```
//! use sdrk_core::{kernels::math::AddReal, Q15};
//! use sdrk_kernels_scalar::Scalar;
//! let mut out = [Q15(0)];
//! Scalar.add_real(&[Q15(30000)], &[Q15(30000)], &mut out)?;
//! assert_eq!(out[0], Q15(32767));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::math::Mul`:
//!
//! ```
//! use sdrk_core::{kernels::math::Mul, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let a = [C32::new(0.0, 1.0)];
//! let mut out = [C32::default()];
//! Scalar.mul(&a, &a, &mut out)?;
//! assert_eq!(out[0], C32::new(-1.0, 0.0));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::math::MulReal`:
//!
//! ```
//! use sdrk_core::{kernels::math::MulReal, Q15};
//! use sdrk_kernels_scalar::Scalar;
//! let mut out = [Q15(0)];
//! Scalar.mul_real(&[Q15::MIN], &[Q15::MIN], &mut out)?;
//! assert_eq!(out[0], Q15::MAX);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::math::Interleave`:
//!
//! ```
//! use sdrk_core::{kernels::math::Interleave, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut out = [C32::default(); 2];
//! Scalar.interleave(&[1.0, 2.0], Some(&[3.0, 4.0]), &mut out)?;
//! assert_eq!(out, [C32::new(1.0, 3.0), C32::new(2.0, 4.0)]);
//! let mut re = [0.0; 2];
//! Scalar.deinterleave(&out, Some(&mut re), None)?;
//! assert_eq!(re, [1.0, 2.0]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `mix`
//!
//! `sdrk_core::kernels::mix::Rotate`:
//!
//! ```
//! use sdrk_core::{kernels::mix::{Nco, Rotate}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // A quarter turn per sample: 1 -> 1, j, -1, -j (up to table rounding).
//! let mut nco = Nco::from_increment(1 << 30);
//! let input = [C32::new(1.0, 0.0); 4];
//! let mut output = [C32::default(); 4];
//! Scalar.rotate(&mut nco, &input, &mut output)?;
//! assert!((output[1].im - 1.0).abs() < 1e-6);
//! assert!((output[2].re + 1.0).abs() < 1e-6);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::mix::Oscillate`:
//!
//! ```
//! use sdrk_core::{kernels::mix::{Nco, Oscillate}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // A quarter turn per sample: 1, j, -1, -j (up to table rounding).
//! let mut nco = Nco::from_increment(1 << 30);
//! let mut out = [C32::default(); 4];
//! Scalar.oscillate(&mut nco, 1, &mut out)?;
//! assert!((out[1].im - 1.0).abs() < 1e-6);
//! assert!((out[2].re + 1.0).abs() < 1e-6);
//! assert!(Scalar.oscillate(&mut nco, 0, &mut out).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `modulate`
//!
//! `sdrk_core::kernels::modulate::FmModState`:
//!
//! ```
//! use sdrk_core::{kernels::modulate::{FmMod, FmModState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! // Deviation of a quarter of the sample rate: an input of 1.0 turns 90 degrees per sample.
//! let mut state = FmModState::new(250.0, Rate::hz(1000)?)?;
//! let mut output = [C32::default(); 2];
//! Scalar.fm_mod(&mut state, &[1.0f32, 1.0], &mut output)?;
//! assert!((output[0].im - 1.0).abs() < 1e-6);
//! assert!((output[1].re + 1.0).abs() < 1e-6);
//! assert_eq!(state.phase(), 1 << 31);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::modulate::AmMod`:
//!
//! ```
//! use sdrk_core::{kernels::modulate::AmMod, C32, CQ15, Q15};
//! use sdrk_kernels_scalar::Scalar;
//! let mut out = [C32::default(); 3];
//! Scalar.am_mod(0.5, 0.8, &[1.0, -1.0, f32::NAN], &mut out)?;
//! assert_eq!(out[0], C32::new(0.5 * (1.0 + 0.8), 0.0));
//! assert_eq!(out[1], C32::new(0.5 * (1.0 - 0.8), 0.0));
//! assert_eq!(out[2], C32::new(0.5, 0.0)); // NaN counts as 0: the bare carrier
//!
//! let mut out = [CQ15::default(); 2];
//! Scalar.am_mod(1.0, 1.0, &[Q15::MIN, Q15::MAX], &mut out)?;
//! assert_eq!(out[0].re, Q15(1)); // the envelope touches 0 up to one LSB
//! assert_eq!(out[1].re, Q15::MAX); // saturated
//! assert!(Scalar.am_mod(1.5, 0.8, &[Q15(0)], &mut out[..1]).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `moving_sum`
//!
//! `sdrk_core::kernels::moving_sum::MovingSum`:
//!
//! ```
//! use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
//! use sdrk_kernels_scalar::Scalar;
//! // The sum of the last 3 samples; the samples before the first one are 0.
//! let mut state = MovingSumState::new(3, MovingSumOutput::Sum, 1, [0.0f32; 3])?;
//! let mut output = [0.0f32; 5];
//! Scalar.moving_sum(&mut state, &[1.0, 2.0, 3.0, 4.0, 5.0], &mut output)?;
//! assert_eq!(output, [1.0, 3.0, 6.0, 9.0, 12.0]);
//! // The mean, one output for every 2 inputs; the input that would give a third one waits.
//! let mut state = MovingSumState::new(4, MovingSumOutput::Mean, 2, [0.0f32; 4])?;
//! let mut output = [0.0f32; 2];
//! let p = Scalar.moving_sum(&mut state, &[4.0; 8], &mut output)?;
//! assert_eq!((p.consumed, p.produced), (5, 2));
//! assert_eq!(output, [2.0, 4.0]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `noise`
//!
//! `sdrk_core::kernels::noise`:
//!
//! ```
//! use sdrk_core::kernels::noise::{normal_q17, GaussNoise, GaussNoiseState};
//! use sdrk_kernels_scalar::Scalar;
//!
//! // The largest magnitude: draw 0 (and its mirror 0x8000_0000) maps to the first knot.
//! assert_eq!(normal_q17(0), 830_729);
//! assert_eq!(normal_q17(0x8000_0000), -830_729);
//! let zmax = 830_729.0 * (-17.0f64).exp2();
//! assert!((zmax - 6.337_959).abs() < 1e-6);
//!
//! // So no output exceeds 6.338 sigma.
//! let mut state = GaussNoiseState::new(1, 1, 0.5)?;
//! let mut out = [0.0f32; 4096];
//! Scalar.gauss_noise(&mut state, &mut out)?;
//! assert!(out.iter().all(|x| x.abs() <= 0.5 * 6.338));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::noise::GaussNoiseState`:
//!
//! ```
//! use sdrk_core::{kernels::noise::{GaussNoise, GaussNoiseState}, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = GaussNoiseState::new(680, 1, 0.5)?;
//! let mut whole = [C32::default(); 8];
//! Scalar.gauss_noise(&mut state, &mut whole)?;
//! assert_eq!(state.index(), 8);
//!
//! // Random access: sample 5 on its own.
//! state.seek(5);
//! let mut one = [C32::default(); 1];
//! Scalar.gauss_noise(&mut state, &mut one)?;
//! assert_eq!(one[0], whole[5]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::noise::GaussNoiseState::seek`:
//!
//! ```
//! use sdrk_core::kernels::noise::{GaussNoise, GaussNoiseState};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = GaussNoiseState::new(7, 3, 1.0)?;
//! state.seek(1 << 40);
//! assert_eq!(state.index(), 1 << 40);
//! let mut out = [0.0f32; 4];
//! Scalar.gauss_noise(&mut state, &mut out)?;
//! assert_eq!(state.index(), (1 << 40) + 4);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::noise::GaussNoise`:
//!
//! ```
//! use sdrk_core::{kernels::noise::{GaussNoise, GaussNoiseState}, Q15};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = GaussNoiseState::new(684, 3, 0.6)?;
//! let mut out = [Q15(0); 256];
//! Scalar.gauss_noise(&mut state, &mut out)?;
//! assert!(out.iter().any(|q| *q == Q15::MAX || *q == Q15::MIN)); // sigma 0.6 clips
//! // The type is fixed now.
//! assert!(Scalar.gauss_noise(&mut state, &mut [0.0f32; 4]).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `noise_blank`
//!
//! `sdrk_core::kernels::noise_blank::NoiseBlank`:
//!
//! ```
//! use sdrk_core::{kernels::noise_blank::{NoiseBlank, NoiseBlankState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let rate = Rate::hz(48_000)?;
//! let mut state = NoiseBlankState::<C32, _>::new(15.0, 0.01, 0.0, [C32::default(); 2], rate)?;
//! let mut input = [C32::new(0.01, 0.0); 1000];
//! input[500] = C32::new(1.0, 0.0);
//! let mut output = [C32::default(); 1000];
//! Scalar.noise_blank(&mut state, &input, &mut output)?;
//! // The output is the input delayed by D = 2; the impulse and the D samples before it
//! // are zero.
//! assert_eq!(output[1], C32::default());
//! assert_eq!(output[2], C32::new(0.01, 0.0));
//! assert!(output[500..503].iter().all(|y| *y == C32::default()));
//! assert_eq!(output[503], C32::new(0.01, 0.0));
//! assert_eq!(state.blanked(), 3);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `preemph_limit`
//!
//! `sdrk_core::kernels::preemph_limit::PreemphLimitState::gain`:
//!
//! ```
//! use sdrk_core::{kernels::preemph_limit::{PreemphLimit, PreemphLimitState}, Rate};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = PreemphLimitState::<f32>::new([1.0, 0.0, 0.0], 0.5, 0.0, 0.2, Rate::hz(48_000)?)?;
//! let mut out = [0.0f32; 1];
//! Scalar.preemph_limit(&mut state, &[1.0], &mut out)?;
//! assert_eq!(out[0], 0.5);
//! assert_eq!(state.gain(), 0.5);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::preemph_limit::PreemphLimit`:
//!
//! ```
//! use sdrk_core::{kernels::preemph_limit::{PreemphLimit, PreemphLimitState}, Rate};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = PreemphLimitState::<f32>::new([1.0, 0.0, 0.0], 0.5, 0.02, 0.2, Rate::hz(48_000)?)?;
//! let input = [0.25, -2.0, 0.25, 0.0];
//! let mut output = [0.0f32; 4];
//! Scalar.preemph_limit(&mut state, &input, &mut output)?;
//! assert_eq!(output[0], 0.25);
//! assert_eq!(output[1], -0.5);
//! // The gain stays down for the hold time.
//! assert_eq!(output[2], 0.0625);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::preemph_limit::PreemphLimitStereoState::gain`:
//!
//! ```
//! use sdrk_core::{kernels::preemph_limit::{PreemphLimitStereo, PreemphLimitStereoState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = PreemphLimitStereoState::new([1.0, 0.0, 0.0], 0.5, 0.0, 0.2, Rate::hz(48_000)?)?;
//! let mut out = [C32::new(0.0, 0.0); 1];
//! Scalar.preemph_limit_stereo(&mut state, &[C32::new(1.0, 0.25)], &mut out)?;
//! assert_eq!(out[0], C32::new(0.5, 0.125));
//! assert_eq!(state.gain(), 0.5);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::preemph_limit::PreemphLimitStereoState::reset`:
//!
//! ```
//! use sdrk_core::{kernels::preemph_limit::{PreemphLimitStereo, PreemphLimitStereoState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = PreemphLimitStereoState::new([1.0, 0.0, 0.0], 0.5, 0.0, 0.2, Rate::hz(48_000)?)?;
//! let mut out = [C32::new(0.0, 0.0); 1];
//! Scalar.preemph_limit_stereo(&mut state, &[C32::new(1.0, 1.0)], &mut out)?;
//! state.reset();
//! assert_eq!(state.gain(), 1.0);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::preemph_limit::PreemphLimitStereo`:
//!
//! ```
//! use sdrk_core::{kernels::preemph_limit::{PreemphLimitStereo, PreemphLimitStereoState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = PreemphLimitStereoState::new([1.0, 0.0, 0.0], 0.5, 0.02, 0.2, Rate::hz(48_000)?)?;
//! let input = [C32::new(0.25, 0.25), C32::new(-2.0, 0.5), C32::new(0.25, 0.0)];
//! let mut output = [C32::new(0.0, 0.0); 3];
//! Scalar.preemph_limit_stereo(&mut state, &input, &mut output)?;
//! assert_eq!(output[0], C32::new(0.25, 0.25));
//! // The loud left channel lowers the right channel by the same factor 1/4.
//! assert_eq!(output[1], C32::new(-0.5, 0.125));
//! assert_eq!(output[2], C32::new(0.0625, 0.0));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `rds`
//!
//! `sdrk_core::kernels::rds`:
//!
//! ```
//! use sdrk_core::kernels::rds::{rds_pulse_table, RdsShape, RdsShapeState, RDS_TABLE_LEN};
//! use sdrk_core::Rate;
//! use sdrk_kernels_scalar::Scalar;
//! let mut table = [0.0f32; RDS_TABLE_LEN];
//! rds_pulse_table(&mut table)?;
//! let mut st = RdsShapeState::new(table, Rate::hz(192_000)?)?;
//! // A steady stream of ones: the bits alternate in sign after the differential coding.
//! let mut t = 0i8;
//! let mut bits = || { t ^= 1; 2 * t - 1 };
//! let mut out = [0.0f32; 1024];
//! Scalar.rds_shape(&mut st, &mut bits, &mut out)?;
//! assert!(out.iter().all(|y| y.abs() <= 2.0));
//! assert_eq!(st.position(), 1024);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::rds::RdsShapeState::reset`:
//!
//! ```
//! use sdrk_core::kernels::rds::{rds_pulse_table, RdsShape, RdsShapeState, RDS_TABLE_LEN};
//! use sdrk_core::Rate;
//! use sdrk_kernels_scalar::Scalar;
//! let mut table = [0.0f32; RDS_TABLE_LEN];
//! rds_pulse_table(&mut table)?;
//! let mut st = RdsShapeState::new(table, Rate::hz(48_000)?)?;
//! let mut out = [0.0f32; 100];
//! Scalar.rds_shape(&mut st, &mut || 1, &mut out)?;
//! st.reset();
//! assert_eq!((st.position(), st.next_bit()), (0, 0));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::rds::RdsShape`:
//!
//! ```
//! use sdrk_core::kernels::rds::{rds_pulse_table, RdsShape, RdsShapeState, RDS_TABLE_LEN};
//! use sdrk_core::Rate;
//! use sdrk_kernels_scalar::Scalar;
//! let mut table = [0.0f32; RDS_TABLE_LEN];
//! rds_pulse_table(&mut table)?;
//! let mut st = RdsShapeState::new(table, Rate::hz(192_000)?)?;
//! // Bit 0 alone (+1), all others 0: the output is the pulse from its centre on.
//! let mut k = 0;
//! let mut bits = || { k += 1; if k == 1 { 1 } else { 0 } };
//! let mut out = [0.0f32; 400];
//! Scalar.rds_shape(&mut st, &mut bits, &mut out)?;
//! assert_eq!(out[0], 0.0);
//! // Samples 1..40 lie in the second chip of the bit, which is negative.
//! assert!(out[1..40].iter().all(|&y| y < 0.0));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `scramble`
//!
//! `sdrk_core::kernels::scramble::Scramble`:
//!
//! ```
//! use sdrk_core::{kernels::scramble::Scramble, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let x = [C32::new(1.0, 2.0); 4];
//! let mut y = [C32::default(); 4];
//! Scalar.scramble(&x, &[0, 1, 2, 3], 2, false, &mut y)?;
//! assert_eq!(y, [C32::new(1.0, 2.0), C32::new(-2.0, 1.0), C32::new(-1.0, -2.0), C32::new(2.0, -1.0)]);
//! let mut back = [C32::default(); 4];
//! Scalar.scramble(&y, &[0, 1, 2, 3], 2, true, &mut back)?;
//! assert_eq!(back, x);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `spectrum`
//!
//! `sdrk_core::kernels::spectrum::Window`:
//!
//! ```
//! use sdrk_core::{kernels::spectrum::Window, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let input = [C32::new(2.0, 4.0), C32::new(1.0, 1.0)];
//! let mut output = [C32::default(); 2];
//! Scalar.window(&input, &mut output, &[0.5, 0.0])?;
//! assert_eq!(output, [C32::new(1.0, 2.0), C32::new(0.0, 0.0)]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::spectrum::MagSq`:
//!
//! ```
//! use sdrk_core::{kernels::spectrum::MagSq, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut output = [0.0f32; 1];
//! Scalar.mag_sq(&[C32::new(3.0, 4.0)], &mut output)?;
//! assert_eq!(output, [25.0]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::spectrum::Mag`:
//!
//! ```
//! use sdrk_core::{kernels::spectrum::Mag, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut output = [0.0f32; 1];
//! Scalar.mag(&[C32::new(3.0, 4.0)], &mut output)?;
//! assert_eq!(output, [5.0]);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::spectrum::PowerDb`:
//!
//! ```
//! use sdrk_core::kernels::spectrum::PowerDb;
//! use sdrk_kernels_scalar::Scalar;
//! let mut output = [0.0f32; 3];
//! Scalar.power_db(&[1.0f32, 0.01, f32::NAN], &mut output, 0.0)?;
//! assert_eq!(output[0], 0.0);
//! assert!((output[1] + 20.0).abs() < 1e-4);
//! assert!((output[2] + 200.0).abs() < 1e-3); // NaN is treated as 1e-20
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `squelch`
//!
//! `sdrk_core::kernels::squelch::Squelch`:
//!
//! ```
//! use sdrk_core::{kernels::squelch::{Squelch, SquelchState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut state = SquelchState::<C32>::new(-20.0, 3.0, 0.001, Rate::hz(48_000)?)?;
//! let mut input = [C32::new(0.0, 0.0); 1000];
//! input[100..300].fill(C32::new(0.5, 0.5));
//! let mut output = [C32::new(9.0, 9.0); 1000];
//! Scalar.squelch(&mut state, &input, &mut output)?;
//! assert_eq!(output[0], C32::new(0.0, 0.0));
//! assert_eq!(output[299], C32::new(0.5, 0.5));
//! assert!(!state.is_open());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `stereo`
//!
//! `sdrk_core::kernels::stereo::StereoPll`:
//!
//! ```
//! use sdrk_core::{kernels::stereo::{StereoPll, StereoPllState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut st = StereoPllState::<f32>::new(19_000.0, 20.0, 0.1, Rate::hz(480_000)?)?;
//! let mpx = [0.5_f32; 64];
//! let pilot = [0.0_f32; 64];
//! let mut out = [C32::new(9.0, 9.0); 64];
//! Scalar.stereo_pll(&mut st, &mpx, &pilot, &mut out)?;
//! // no pilot: not stereo, the difference channel is zero
//! assert_eq!(out[63], C32::new(0.5, 0.0));
//! assert!(!st.is_stereo());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::stereo::StereoMatrix`:
//!
//! ```
//! use sdrk_core::{kernels::stereo::StereoMatrix, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let input = [C32::new(0.5, 0.125)];
//! let mut output = [C32::new(0.0, 0.0)];
//! Scalar.stereo_matrix(&input, &mut output)?;
//! assert_eq!(output[0], C32::new(0.75, 0.25));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::stereo::StereoEncode`:
//!
//! ```
//! use sdrk_core::{kernels::stereo::{StereoEncode, StereoEncodeState}, Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut st = StereoEncodeState::new(19_000.0, 0.9, 0.0, Rate::hz(192_000)?)?;
//! // Mono audio (L = R) without pilot is the sum signal alone.
//! let input = [C32::new(0.5, 0.5); 8];
//! let mut out = [0.0f32; 8];
//! Scalar.stereo_encode(&mut st, &input, &mut out)?;
//! assert!(out.iter().all(|&y| y == 0.45));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::stereo::StereoEncodeRds`:
//!
//! ```
//! use sdrk_core::kernels::stereo::{StereoEncode, StereoEncodeRds, StereoEncodeRdsState};
//! use sdrk_core::{Rate, C32};
//! use sdrk_kernels_scalar::Scalar;
//! let mut st = StereoEncodeRdsState::new(19_000.0, 0.87, 0.09, 0.0, Rate::hz(192_000)?)?;
//! let input = [C32::new(0.5, -0.25); 64];
//! let rds = [1.0f32; 64];
//! let mut out = [0.0f32; 64];
//! Scalar.stereo_encode_rds(&mut st, &input, &rds, &mut out)?;
//! // With the RDS level 0 the output is that of `stereo_encode`.
//! let mut plain = *st.encoder();
//! plain.reset();
//! let mut want = [0.0f32; 64];
//! Scalar.stereo_encode(&mut plain, &input, &mut want)?;
//! assert_eq!(out, want);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `symbol_sync`
//!
//! `sdrk_core::kernels::symbol_sync::SymbolSyncState::reset`:
//!
//! ```
//! use sdrk_core::kernels::symbol_sync::{SymbolSync, SymbolSyncState, Ted};
//! use sdrk_kernels_scalar::Scalar;
//! let mut st = SymbolSyncState::<f32>::new(4.0, Ted::Gardner, 0.05, 0.7071, 0.05, 1.0)?;
//! let input: Vec<f32> = (0..400).map(|n| if (n / 4) % 2 == 0 { 1.0 } else { -1.0 }).collect();
//! let mut out = [0.0f32; 128];
//! Scalar.symbol_sync(&mut st, &input, &mut out)?;
//! st.reset();
//! assert_eq!(st, SymbolSyncState::<f32>::new(4.0, Ted::Gardner, 0.05, 0.7071, 0.05, 1.0)?);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::symbol_sync::SymbolSyncState::next_strobe`:
//!
//! ```
//! use sdrk_core::kernels::symbol_sync::{SymbolSync, SymbolSyncState, Ted};
//! use sdrk_kernels_scalar::Scalar;
//! let mut st = SymbolSyncState::<f32>::new(4.0, Ted::Gardner, 0.01, 0.7071, 0.005, 1.0)?;
//! assert_eq!(st.next_strobe(), 1.0); // input sample 1, the first full window
//! let mut out = [0.0f32; 4];
//! let p = Scalar.symbol_sync(&mut st, &[0.0; 4], &mut out)?;
//! // The strobe at sample 1 is out (e = 0 on the first strobe), the next one is at 1 + sps.
//! assert_eq!((p.consumed, p.produced), (4, 1));
//! assert_eq!(p.consumed as f64 + st.next_strobe(), 5.0);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::symbol_sync::SymbolSync`:
//!
//! ```
//! use sdrk_core::kernels::symbol_sync::{SymbolSync, SymbolSyncState, Ted};
//! use sdrk_kernels_scalar::Scalar;
//! // Alternating symbols +1, -1 with 4 samples each (a square wave of period 8 samples).
//! let input: Vec<f32> = (0..4000).map(|n| if (n / 4) % 2 == 0 { 1.0 } else { -1.0 }).collect();
//! let mut st = SymbolSyncState::<f32>::new(4.0, Ted::Gardner, 0.01, 0.7071, 0.005, 1.0)?;
//! let mut out = vec![0.0f32; 1100];
//! let p = Scalar.symbol_sync(&mut st, &input, &mut out)?;
//! // All input is taken (the last 3 samples stay in the state), about one output per 4.
//! assert_eq!(p.consumed, 4000);
//! assert!((995..=1005).contains(&p.produced));
//! // The strobes settle in the middle of the symbols.
//! assert!(out[p.produced - 100..p.produced].iter().all(|y| y.abs() == 1.0));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! # `xcorr`
//!
//! `sdrk_core::kernels::xcorr::xcorr_spectrum`:
//!
//! ```
//! use sdrk_core::kernels::fft::FftPlan;
//! use sdrk_core::kernels::xcorr::xcorr_spectrum;
//! use sdrk_core::C32;
//! use sdrk_kernels_scalar::Scalar;
//! let plan = FftPlan::<C32, _>::new(16, [C32::default(); 8])?;
//! let mut h = [C32::default(); 16];
//! // One tap 1 at index 0: a flat spectrum.
//! xcorr_spectrum(&Scalar, &[C32::new(1.0, 0.0)], &mut h, &plan)?;
//! assert!(h.iter().all(|v| *v == C32::new(1.0, 0.0)));
//! assert!(xcorr_spectrum(&Scalar, &[C32::default(); 9], &mut h, &plan).is_err());
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::xcorr::XcorrFftState`:
//!
//! ```
//! use sdrk_core::kernels::fft::FftPlan;
//! use sdrk_core::kernels::xcorr::{XcorrFft, XcorrFftState};
//! use sdrk_core::C32;
//! use sdrk_kernels_scalar::Scalar;
//! // A two-tap filter h = [1, 0.5] with a 16-point FFT: B = 15 outputs per block.
//! let plan = FftPlan::<C32, _>::new(16, vec![C32::default(); 8])?;
//! let taps = [C32::new(1.0, 0.0), C32::new(0.5, 0.0)];
//! let mut state = XcorrFftState::new(&Scalar, &taps, vec![C32::default(); 16], vec![C32::default(); 1], vec![C32::default(); 16], plan)?;
//! assert_eq!(state.block_size(), 15);
//! let mut input = [C32::default(); 30];
//! input[3] = C32::new(1.0, 0.0); // an impulse at index 3
//! let mut output = [C32::default(); 30];
//! let p = Scalar.xcorr_fft(&mut state, &input, &mut output)?;
//! assert_eq!((p.consumed, p.produced), (30, 30));
//! // The impulse reproduces the taps at outputs 3 and 4 (within the FFT error).
//! assert!((output[3].re - 1.0).abs() < 1e-6 && (output[4].re - 0.5).abs() < 1e-6);
//! assert!(output[5].norm_sqr() < 1e-12);
//! # Ok::<(), sdrk_core::Error>(())
//! ```
//!
//! `sdrk_core::kernels::xcorr::XcorrFftState::new`:
//!
//! ```
//! use sdrk_core::kernels::fft::FftPlan;
//! use sdrk_core::kernels::xcorr::XcorrFftState;
//! use sdrk_core::C32;
//! use sdrk_kernels_scalar::Scalar;
//! let plan = || FftPlan::<C32, _>::new(64, vec![C32::default(); 32]).unwrap();
//! let z = |n: usize| vec![C32::default(); n];
//! assert!(XcorrFftState::new(&Scalar, &z(32), z(64), z(31), z(64), plan()).is_ok());
//! // 33 taps need at least 66 points; a history of 30 values is too short.
//! assert!(XcorrFftState::new(&Scalar, &z(33), z(64), z(32), z(64), plan()).is_err());
//! assert!(XcorrFftState::new(&Scalar, &z(32), z(64), z(30), z(64), plan()).is_err());
//! ```
//!
//! `sdrk_core::kernels::xcorr::XcorrFftState::from_spectrum`:
//!
//! ```
//! use sdrk_core::kernels::fft::FftPlan;
//! use sdrk_core::kernels::xcorr::{xcorr_spectrum, XcorrFftState};
//! use sdrk_core::C32;
//! use sdrk_kernels_scalar::Scalar;
//! let plan = FftPlan::<C32, _>::new(16, [C32::default(); 8])?;
//! let mut table = [C32::default(); 16];
//! xcorr_spectrum(&Scalar, &[C32::new(0.5, 0.0); 3], &mut table, &plan)?;
//! let state = XcorrFftState::from_spectrum(&table[..], 3, [C32::default(); 2], [C32::default(); 16], plan)?;
//! assert_eq!((state.taps_len(), state.block_size()), (3, 14));
//! # Ok::<(), sdrk_core::Error>(())
//! ```
