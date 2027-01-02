//! The blocks.

pub mod add;
pub mod additive_descramble;
pub mod additive_scramble;
pub mod adsb_decode;
pub mod adsb_parse;
pub mod afc;
pub mod agc;
pub mod am_demod;
pub mod am_mod;
pub mod auto_notch;
pub mod band_pulse_detect;
pub mod biquad;
pub mod bit_deinterleave;
pub mod bit_descramble;
pub mod bit_interleave;
pub mod bit_scramble;
pub mod burst_detect;
pub mod carrier_estimate;
pub mod channel_select;
pub mod channelize;
#[cfg(test)]
mod composite_params;
pub mod constellation_stats;
pub mod convert;
pub mod convert_out;
pub mod correlate;
pub mod costas;
mod cumulant_sums;
pub mod cumulants;
pub mod cyclic_spectrum;
pub mod dc_block;
pub mod ddc;
pub mod decimate;
mod decision;
pub mod deemphasis;
pub mod delay;
pub mod depuncture;
pub mod differential_demod;
pub mod differential_mod;
pub mod duc;
pub mod emission_detect;
pub mod equalize;
pub mod fft;
pub mod fir;
pub mod fm_demod;
pub mod fm_mod;
pub mod fm_stereo_demod;
pub mod fm_stereo_mod;
pub mod fm_stereo_rds_mod;
pub mod frame_decode;
pub mod frame_encode;
pub mod from_lanes;
pub mod fsk_demod;
pub mod fsk_mod;
pub mod halfband_decimate;
pub mod hdlc_decode;
pub mod hdlc_encode;
pub mod histogram;
pub mod ifft;
pub mod imag_part;
pub mod interpolate;
pub mod interval_stats;
pub mod iq_offset;
mod line_spectrum;
pub mod mag;
pub mod make_complex;
pub mod modulation_estimate;
pub mod morse_decode;
pub mod morse_encode;
pub mod moving_sum;
pub mod mul;
pub mod nco;
pub mod noise;
pub mod noise_blank;
pub mod noise_floor;
pub mod ofdm_demod;
pub mod ofdm_mod;
pub mod ofdm_sync;
pub mod ook_demod;
pub mod ook_mod;
pub mod preemph_limit;
pub mod psk_demod;
pub mod psk_mod;
pub mod pulse_key;
pub mod pulse_match;
pub mod pulse_shape;
pub mod puncture;
pub mod qam_acquire;
pub mod qam_demod;
pub mod qam_frame_decode;
pub mod qam_frame_encode;
pub mod qam_mod;
pub mod quad_demod;
pub mod rds_decode;
pub mod rds_demod;
pub mod rds_encode;
pub mod real_part;
pub mod real_to_iq;
pub(crate) mod record;
pub mod resample;
pub mod rolloff_estimate;
pub mod rotate;
pub mod scale;
pub mod scramble;
pub mod sensor_decode;
pub mod sensor_encode;
pub mod signal_stats;
pub mod snr_estimate;
pub mod spectrum;
pub mod spectrum_hold;
pub mod spectrum_reduce;
pub mod spectrum_smooth;
pub mod squelch;
pub mod ssb_demod;
pub mod ssb_mod;
pub mod stereo_matrix;
pub mod stereo_pll;
pub mod subcarrier_demap;
pub mod subcarrier_map;
pub mod symbol_demap;
pub mod symbol_map;
pub mod symbol_rate_estimate;
pub mod symbol_sync;
pub mod to_complex;
pub mod to_lanes;
pub mod viterbi;

use sdrk_kernels::{Delay, Rate, Ratio, RatioKind};

use crate::block::{BlockTiming, FrameMeta};
use crate::describe::{Mutability, ParamDesc, ParamKind, Unit};
use crate::error::{Error, Result};
use crate::ports::{FrameIn, FrameOut};

/// Largest absolute value of a frequency, rate or width parameter (a schema limit only; the
/// real limits follow from the sample rate).
pub(crate) const HZ_LIMIT: f64 = 1e12;

/// Timing of a same-rate block without delay.
pub(crate) fn unit_timing() -> BlockTiming {
    BlockTiming {
        ratio: Ratio::ONE,
        kind: RatioKind::Constant,
        delay: Delay::ZERO,
    }
}

/// `slice[..n]`, or an internal error.
pub(crate) fn head<T>(slice: &[T], n: usize) -> Result<&[T]> {
    slice
        .get(..n)
        .ok_or(Error::Core(sdrk_core::Error::Internal("block split")))
}

/// `slice[..n]` (mutable), or an internal error.
pub(crate) fn head_mut<T>(slice: &mut [T], n: usize) -> Result<&mut [T]> {
    slice
        .get_mut(..n)
        .ok_or(Error::Core(sdrk_core::Error::Internal("block split")))
}

/// `slice[from..]`, or an internal error.
pub(crate) fn tail<T>(slice: &[T], from: usize) -> Result<&[T]> {
    slice
        .get(from..)
        .ok_or(Error::Core(sdrk_core::Error::Internal("block split")))
}

/// `slice[from..]` (mutable), or an internal error.
pub(crate) fn tail_mut<T>(slice: &mut [T], from: usize) -> Result<&mut [T]> {
    slice
        .get_mut(from..)
        .ok_or(Error::Core(sdrk_core::Error::Internal("block split")))
}

/// The common length of the two inputs of a [`Two`](crate::Two) port, or `LengthMismatch`
/// (the lockstep rule).
pub(crate) fn lockstep<A, B>(a: &[A], b: &[B]) -> Result<usize> {
    if a.len() == b.len() {
        Ok(a.len())
    } else {
        Err(Error::Core(sdrk_core::Error::LengthMismatch {
            expected: a.len(),
            got: b.len(),
        }))
    }
}

/// Sample rate in Hz as a float (parameters are floats, the rate itself stays exact).
pub(crate) fn hz(rate: Rate) -> f64 {
    rate.as_f64()
}

/// `rate / divisor` as an exact rate.
pub(crate) fn divide_rate(rate: Rate, divisor: usize) -> Result<Rate> {
    Ok(rate.scale(Ratio::new(1, divisor as u64)?)?)
}

/// `rate * factor` as an exact rate.
pub(crate) fn multiply_rate(rate: Rate, factor: usize) -> Result<Rate> {
    Ok(rate.scale(Ratio::new(factor as u64, 1)?)?)
}

/// Checks `|value| <= limit`, otherwise `OutOfRange`.
pub(crate) fn check_symmetric(name: &'static str, value: f64, limit: f64) -> Result<()> {
    if value >= -limit && value <= limit {
        Ok(())
    } else {
        Err(Error::OutOfRange {
            name,
            min: -limit,
            max: limit,
            got: value,
        })
    }
}

/// Checks `min <= value <= max` for an integer count parameter.
pub(crate) fn check_count(name: &'static str, value: usize, min: usize, max: usize) -> Result<()> {
    if (min..=max).contains(&value) {
        Ok(())
    } else {
        Err(Error::OutOfRange {
            name,
            min: min as f64,
            max: max as f64,
            got: value as f64,
        })
    }
}

/// Largest input frame of the kinds that read spectrum frames (`fft_size`).
pub(crate) const MAX_FRAME_LEN: usize = 65_536;

/// The parameter `fft_size` of a kind that reads spectrum frames: the length of its input
/// frame, any integer from 1 to [`MAX_FRAME_LEN`].
pub(crate) const FRAME_FFT_SIZE: ParamDesc = ParamDesc {
    name: "fft_size",
    unit: Unit::None,
    kind: ParamKind::I64 {
        min: 1,
        max: MAX_FRAME_LEN as i64,
        default: Some(1024),
    },
    typical: "the fft_size of the spectrum (or the bins of the spectrum_reduce) in front",
    mutability: Mutability::Build,
    description: "Number of values of an input frame, any integer from 1 to 65536; it must \
        equal the frame length of the node that feeds the input.",
};

/// The frame of one call of a block with a frame input and a frame output.
pub(crate) struct FrameCall<'a, 'b> {
    /// The values of the input frame.
    pub(crate) x: &'a [f32],
    /// The room of the output frame.
    pub(crate) y: &'b mut [f32],
    /// The meta slot of the output.
    pub(crate) meta: &'b mut Option<FrameMeta>,
}

/// The frame of one call of a block with a frame input and a frame output: `None` when the
/// call carries no frame or has no room for the result (nothing is consumed).
///
/// # Errors
/// `LengthMismatch` when the input frame does not hold `in_len` values or the output room
/// does not hold `out_len` values.
pub(crate) fn frame_call<'a, 'b>(
    input: FrameIn<'a>,
    output: FrameOut<'b>,
    in_len: usize,
    out_len: usize,
) -> Result<Option<FrameCall<'a, 'b>>> {
    let FrameOut { values, meta } = output;
    if input.values.is_empty() || values.is_empty() {
        return Ok(None);
    }
    for (expected, got) in [(in_len, input.values.len()), (out_len, values.len())] {
        if got != expected {
            return Err(Error::Core(sdrk_core::Error::LengthMismatch {
                expected,
                got,
            }));
        }
    }
    Ok(Some(FrameCall {
        x: input.values,
        y: values,
        meta,
    }))
}

/// One step per bin of a block with a state per bin: `out[k] = step(state[k], x[k])`, and the
/// state becomes the output. Both stores are unconditional, so a `step` that is a select
/// leaves no masked store and no branch per lane. On AArch64 the loop writes the output only
/// and the state is copied from it: a store into the state in the loop that loads it took the
/// address register of both with a post-increment, a chain from iteration to iteration in the
/// simulation. Elsewhere one loop stores both, which saves the second pass. The same values
/// either way.
#[allow(
    clippy::inline_always,
    reason = "the loop is the whole call; `step` has to be inlined into it to vectorise"
)]
#[inline(always)]
pub(crate) fn step_bins(
    state: &mut [f32],
    x: &[f32],
    out: &mut [f32],
    step: impl Fn(f32, f32) -> f32,
) {
    if cfg!(target_arch = "aarch64") {
        for ((&s, &v), o) in state.iter().zip(x).zip(out.iter_mut()) {
            *o = step(s, v);
        }
        let len = state.len().min(out.len());
        if let (Some(dst), Some(src)) = (state.get_mut(..len), out.get(..len)) {
            dst.copy_from_slice(src);
        }
    } else {
        for ((s, &v), o) in state.iter_mut().zip(x).zip(out.iter_mut()) {
            *o = step(*s, v);
            *s = *o;
        }
    }
}

/// The progress of a call of a block with a frame input and a frame output: one frame in and
/// one out, or nothing.
pub(crate) fn frame_progress(done: bool) -> sdrk_kernels::Progress {
    let n = usize::from(done);
    sdrk_kernels::Progress {
        consumed: n,
        produced: n,
    }
}

/// Timing of a block with a frame input and a frame output: one frame per frame, no delay.
pub(crate) fn frame_timing() -> BlockTiming {
    BlockTiming {
        ratio: Ratio::ONE,
        kind: RatioKind::Variable,
        delay: Delay::ZERO,
    }
}

/// Unknown parameter name.
pub(crate) fn unknown<T>() -> Result<T> {
    Err(Error::UnknownParameter)
}

/// The names of the `whitening` choice of `frame_encode` and `frame_decode`, in index order.
pub(crate) const WHITENING_OPTIONS: &[&str] = &["none", "pn9"];

/// The `whitening` choice index of a [`sdrk_proto::frame::Whitening`].
pub(crate) fn whitening_choice(w: sdrk_proto::frame::Whitening) -> u16 {
    match w {
        sdrk_proto::frame::Whitening::Pn9 => 1,
        _ => 0,
    }
}

/// The [`sdrk_proto::frame::Whitening`] of a `whitening` choice index (checked against
/// [`WHITENING_OPTIONS`] before).
pub(crate) fn whitening_from_choice(index: u16) -> sdrk_proto::frame::Whitening {
    match index {
        1 => sdrk_proto::frame::Whitening::Pn9,
        _ => sdrk_proto::frame::Whitening::None,
    }
}

/// The names of the PRBS polynomials of the choices `key` (`scramble`) and `code`
/// (`correlate`), in index order.
pub(crate) const PRBS_OPTIONS: &[&str] = &["prbs5", "prbs7", "prbs9", "prbs10", "prbs11", "prbs15"];

/// The polynomials of [`PRBS_OPTIONS`], in the same order.
pub(crate) const PRBS_POLYS: [sdrk_proto::prbs::Poly; 6] = [
    sdrk_proto::prbs::Poly::Prbs5,
    sdrk_proto::prbs::Poly::Prbs7,
    sdrk_proto::prbs::Poly::Prbs9,
    sdrk_proto::prbs::Poly::Prbs10,
    sdrk_proto::prbs::Poly::Prbs11,
    sdrk_proto::prbs::Poly::Prbs15,
];

/// The choice index of a PRBS polynomial in [`PRBS_OPTIONS`].
pub(crate) fn prbs_choice(poly: sdrk_proto::prbs::Poly) -> Option<u16> {
    PRBS_POLYS
        .iter()
        .position(|&p| p == poly)
        .and_then(|i| u16::try_from(i).ok())
}
