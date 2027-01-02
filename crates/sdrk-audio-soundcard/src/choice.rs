//! The configuration of a device that is nearest to the flow.

use cpal::{BufferSize, SampleFormat, StreamConfig, SupportedBufferSize};
use cpal::{SampleRate, SupportedStreamConfigRange};
use sdrk_audio::{AudioFormat, Error, Result};

/// The rates to take, in this order, where the device does not have that of the flow.
const USUAL: [SampleRate; 2] = [48_000, 44_100];

/// The choice for a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Choice {
    pub config: StreamConfig,
    pub sample: SampleFormat,
    /// The expected frames per call.
    pub block: usize,
}

/// The rank of a sample type, the best first; `None`: not supported here.
fn sample_rank(format: SampleFormat) -> Option<usize> {
    [SampleFormat::F32, SampleFormat::I32, SampleFormat::I16]
        .iter()
        .position(|f| *f == format)
}

/// The best configuration among `ranges`: first by the rate, then by the channels (those of the
/// flow, then two, then the fewest), then by the sample type.
///
/// # Errors
/// `UnsupportedFormat` if none has a sample type of this crate.
pub(crate) fn choose(
    ranges: impl Iterator<Item = SupportedStreamConfigRange>,
    flow: AudioFormat,
) -> Result<Choice> {
    let wanted = flow.rate.as_f64();
    let best = ranges
        .filter_map(|r| {
            let (low, high) = (r.min_sample_rate(), r.max_sample_rate());
            let sample = sample_rank(r.sample_format())?;
            let has = |rate: SampleRate| (low..=high).contains(&rate);
            let whole = wanted as SampleRate;
            let (rank, rate) = if f64::from(whole) == wanted && has(whole) {
                (0, whole)
            } else if let Some(i) = USUAL.iter().position(|u| has(*u)) {
                (1 + i, USUAL.get(i).copied()?)
            } else {
                (1 + USUAL.len(), whole.clamp(low, high))
            };
            let channels = match usize::from(r.channels()) {
                n if n == flow.channels.count() => 0,
                2 => 1,
                n => 2 + n,
            };
            Some(((rank, channels, sample), rate, r))
        })
        .min_by_key(|(key, ..)| *key);
    let (_, rate, range) = best.ok_or(Error::UnsupportedFormat(
        "the device has no 16-bit, 32-bit or float samples",
    ))?;
    let frames = rate / 100;
    let (buffer_size, block) = match *range.buffer_size() {
        SupportedBufferSize::Range { min, max } if min <= max && max > 0 => {
            let n = frames.clamp(min.max(1), max);
            (BufferSize::Fixed(n), n)
        }
        // The system decides; 20 ms leave room for that.
        _ => (BufferSize::Default, 2 * frames),
    };
    Ok(Choice {
        config: StreamConfig {
            channels: range.channels(),
            sample_rate: rate,
            buffer_size,
        },
        sample: range.sample_format(),
        block: block as usize,
    })
}
