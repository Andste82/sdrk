//! Suite cases: the kernel `viterbi` with the encoder `convolutional_encode`, and their extremes.
//!
//! `viterbi_presets` (quick) runs a code K = 5 of rate 1/4, the preset `K7_R2`, a code K = 7
//! of rate 1/4, the code K = 3 (7, 5 octal) and a code K = 9 of rate 1/4: random blocks of 2
//! to 200 steps are encoded (the facade, `Scalar` and `Reference` give the same bits), received
//! as `±64` plus uniform noise of `±80` with erasures, and decoded by the facade, `Scalar` and
//! `Reference`, which must give the same decisions, output and `margin`; the noiseless blocks
//! (`±127`) decode to their input.
//! `extremes_viterbi` (full) checks `k − 1` steps, all-erasure input (zeros, `margin` 0), the
//! constant inputs −128 and 127 and alternating ±128 on every backend (all equal), and the
//! errors (too few steps, a wrong soft length, a short decisions buffer; in that order, nothing
//! written). Seed 916. No files are read.

use sdrk_core::Error;
use sdrk_core::Reference;
use sdrk_core::kernels::conv::{ConvCode, ConvolutionalEncode, Viterbi, ViterbiInfo};
use sdrk_kernels::Sdrk;
use sdrk_kernels_scalar::Scalar;
use sdrk_testkit::arena::Arena;
use sdrk_testkit::failure::Failure;
use sdrk_testkit::rng::Pcg32;

use super::ensure;

const SEED: u64 = 916;
/// The longest block.
const STEPS_MAX: usize = 200;
/// Blocks per code.
const BLOCKS: u64 = 6;

/// The codes of the cases.
fn codes() -> Result<[ConvCode; 5], Failure> {
    let k3 = ConvCode::new(3, &[0b111, 0b101], 0)?;
    let k9 = ConvCode::new(9, &[0o463, 0o535, 0o733, 0o745], 0)?;
    // 1 + D + D^4, 1 + D^2 + D^3 + D^4, 1 + D + D^2 + D^4, 1 + D + D^3 + D^4.
    let k5 = ConvCode::new(5, &[0b10011, 0b11101, 0b10111, 0b11011], 0)?;
    // 133, 171, 145 and 133 octal (the current input bit the most significant tap), reversed.
    let k7 = ConvCode::new(7, &[0o155, 0o117, 0o123, 0o155], 0)?;
    Ok([k5, ConvCode::K7_R2, k7, k3, k9])
}

/// The buffers of one decoder run.
struct Run<'s> {
    dec: &'s mut [u32],
    out: &'s mut [u8],
}

/// Decodes `soft` (of `steps` steps) on the three backends; all must agree. Returns the output
/// of `Scalar` in `runs[0]` and its info.
fn decode_all(
    case: &'static str,
    code: &ConvCode,
    soft: &[i8],
    steps: usize,
    runs: &mut [Run<'_>; 3],
) -> Result<ViterbiInfo, Failure> {
    let words = steps * code.decision_words();
    let backends: [&dyn Viterbi; 3] = [&Scalar, &Sdrk, &Reference];
    let mut infos = [ViterbiInfo { margin: 0 }; 3];
    for ((be, run), info) in backends.iter().zip(runs.iter_mut()).zip(infos.iter_mut()) {
        let dec = run
            .dec
            .get_mut(..words)
            .ok_or_else(|| Failure::new(case, "decisions range"))?;
        let out = run
            .out
            .get_mut(..steps)
            .ok_or_else(|| Failure::new(case, "output range"))?;
        *info = be.viterbi_zero_tail(code, soft, dec, out)?;
    }
    let [a, b, c] = runs;
    let same = |x: &Run<'_>, y: &Run<'_>| {
        x.dec.get(..words) == y.dec.get(..words) && x.out.get(..steps) == y.out.get(..steps)
    };
    ensure(same(a, b) && infos[0] == infos[1], || {
        Failure::new(case, "the facade differs from the scalar").detail(format_args!(
            "k {}, {steps} steps",
            code.constraint_length()
        ))
    })?;
    ensure(same(a, c) && infos[0] == infos[2], || {
        Failure::new(case, "the scalar differs from the reference").detail(format_args!(
            "k {}, {steps} steps",
            code.constraint_length()
        ))
    })?;
    Ok(infos[0])
}

/// The three backends encode `bits` alike into `coded`.
fn encode_all(
    case: &'static str,
    code: &ConvCode,
    bits: &[u8],
    coded: &mut [u8],
    other: &mut [u8],
) -> Result<(), Failure> {
    Scalar.convolutional_encode(code, bits, coded)?;
    let encoders: [&dyn ConvolutionalEncode; 2] = [&Sdrk, &Reference];
    for e in encoders {
        e.convolutional_encode(code, bits, other)?;
        ensure(coded == other, || {
            Failure::new(case, "the encoders differ")
                .detail(format_args!("k {}", code.constraint_length()))
        })?;
    }
    Ok(())
}

fn carve<'s>(
    c: &mut sdrk_testkit::arena::Carver<'s>,
    words: usize,
    steps: usize,
) -> Result<[Run<'s>; 3], Failure> {
    Ok([
        Run {
            dec: c.take::<u32>(words)?,
            out: c.take::<u8>(steps)?,
        },
        Run {
            dec: c.take::<u32>(words)?,
            out: c.take::<u8>(steps)?,
        },
        Run {
            dec: c.take::<u32>(words)?,
            out: c.take::<u8>(steps)?,
        },
    ])
}

/// Every code: random noisy and noiseless blocks.
pub(super) fn viterbi_presets(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "viterbi_presets";
    arena.reset();
    let mut c = arena.carver();
    let words = STEPS_MAX * 8;
    let bits = c.take::<u8>(STEPS_MAX)?;
    let coded = c.take::<u8>(4 * STEPS_MAX)?;
    let other = c.take::<u8>(4 * STEPS_MAX)?;
    let soft = c.take::<i8>(4 * STEPS_MAX)?;
    let mut runs = carve(&mut c, words, STEPS_MAX)?;
    let mut rng = Pcg32::new(SEED, 0);
    for code in codes()? {
        let n = code.outputs();
        let tail = code.constraint_length() as usize - 1;
        for b in 0..BLOCKS {
            let steps = tail + 1 + (rng.next_u32() as usize % (STEPS_MAX - tail));
            let bits = bits
                .get_mut(..steps)
                .ok_or_else(|| Failure::new(CASE, "bits range"))?;
            for (i, v) in bits.iter_mut().enumerate() {
                *v = if i + tail < steps {
                    (rng.next_u32() & 1) as u8
                } else {
                    0
                };
            }
            let coded = coded
                .get_mut(..n * steps)
                .ok_or_else(|| Failure::new(CASE, "coded range"))?;
            let other = other
                .get_mut(..n * steps)
                .ok_or_else(|| Failure::new(CASE, "coded range"))?;
            encode_all(CASE, &code, bits, coded, other)?;
            let soft = soft
                .get_mut(..n * steps)
                .ok_or_else(|| Failure::new(CASE, "soft range"))?;
            // Noiseless: the input comes back.
            for (s, &cb) in soft.iter_mut().zip(coded.iter()) {
                *s = if cb == 1 { 127 } else { -127 };
            }
            let info = decode_all(CASE, &code, soft, steps, &mut runs)?;
            ensure(
                runs[0].out.get(..steps) == Some(&*bits) && info.margin > 0,
                || {
                    Failure::new(CASE, "a noiseless block does not decode to its input")
                        .detail(format_args!("k {}, block {b}", code.constraint_length()))
                },
            )?;
            // Noisy with erasures: the backends agree.
            for (s, &cb) in soft.iter_mut().zip(coded.iter()) {
                let r = rng.next_u32();
                if r.is_multiple_of(11) {
                    *s = 0;
                } else {
                    let noise = (r >> 8) as i32 % 161 - 80;
                    let v = if cb == 1 { 64 } else { -64 } + noise;
                    *s = v.clamp(-128, 127) as i8;
                }
            }
            decode_all(CASE, &code, soft, steps, &mut runs)?;
        }
    }
    Ok(())
}

/// The extremes and the errors.
pub(super) fn extremes_viterbi(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "extremes_viterbi";
    arena.reset();
    let mut c = arena.carver();
    let steps_max = 40;
    let soft = c.take::<i8>(4 * steps_max)?;
    let mut runs = carve(&mut c, steps_max * 8, steps_max)?;
    for code in codes()? {
        let n = code.outputs();
        let tail = code.constraint_length() as usize - 1;
        for steps in [tail, steps_max] {
            let soft = soft
                .get_mut(..n * steps)
                .ok_or_else(|| Failure::new(CASE, "soft range"))?;
            soft.fill(0);
            let info = decode_all(CASE, &code, soft, steps, &mut runs)?;
            ensure(
                info.margin == 0 && runs[0].out.iter().take(steps).all(|&b| b == 0),
                || {
                    Failure::new(CASE, "all erasures do not give zeros with margin 0").detail(
                        format_args!("k {}, {steps} steps", code.constraint_length()),
                    )
                },
            )?;
            for fill in [-128i8, 127] {
                soft.fill(fill);
                decode_all(CASE, &code, soft, steps, &mut runs)?;
            }
            for (i, s) in soft.iter_mut().enumerate() {
                *s = if i % 2 == 0 { -128 } else { 127 };
            }
            decode_all(CASE, &code, soft, steps, &mut runs)?;
        }
        // The errors in their order; nothing written.
        let backends: [&dyn Viterbi; 3] = [&Scalar, &Sdrk, &Reference];
        for be in backends {
            let [run, ..] = &mut runs;
            run.dec.fill(7);
            run.out.fill(9);
            let short = soft
                .get(..n * 10 - 1)
                .ok_or_else(|| Failure::new(CASE, "soft range"))?;
            let ten = soft
                .get(..n * 10)
                .ok_or_else(|| Failure::new(CASE, "soft range"))?;
            let out_few = run
                .out
                .get_mut(..tail - 1)
                .ok_or_else(|| Failure::new(CASE, "output range"))?;
            // A wrong soft length and a short buffer too: the step count is checked first.
            let r1 = be.viterbi_zero_tail(&code, short, &mut [], out_few);
            let out10 = run
                .out
                .get_mut(..10)
                .ok_or_else(|| Failure::new(CASE, "output range"))?;
            let r2 = be.viterbi_zero_tail(&code, short, &mut [], out10);
            let dec_short = run
                .dec
                .get_mut(..10 * code.decision_words() - 1)
                .ok_or_else(|| Failure::new(CASE, "decisions range"))?;
            let r3 = be.viterbi_zero_tail(&code, ten, dec_short, out10);
            ensure(matches!(r1, Err(Error::InvalidParameter(_))), || {
                Failure::new(CASE, "too few steps is no InvalidParameter")
            })?;
            ensure(matches!(r2, Err(Error::LengthMismatch { .. })), || {
                Failure::new(CASE, "a wrong soft length is no LengthMismatch")
            })?;
            ensure(matches!(r3, Err(Error::BufferTooSmall { .. })), || {
                Failure::new(CASE, "a short decisions buffer is no BufferTooSmall")
            })?;
            ensure(
                run.dec.iter().all(|&w| w == 7) && run.out.iter().all(|&b| b == 9),
                || Failure::new(CASE, "an error wrote to the buffers"),
            )?;
        }
    }
    Ok(())
}
