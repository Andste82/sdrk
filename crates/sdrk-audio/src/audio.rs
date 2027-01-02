//! The traits of a source and a sink.

use core::time::Duration;

use sdrk_io::Rate;

use crate::error::{Error, Result};

/// The channels of a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Channels {
    /// One sample per frame.
    Mono,
    /// Left and right, one after the other.
    Stereo,
}

impl Channels {
    /// The samples of a frame.
    ///
    /// ```
    /// assert_eq!(sdrk_audio::Channels::Stereo.count(), 2);
    /// ```
    pub const fn count(self) -> usize {
        match self {
            Self::Mono => 1,
            Self::Stereo => 2,
        }
    }
}

/// The format of a source or a sink; the samples are `f32`, full scale is 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFormat {
    /// Frames per second.
    pub rate: Rate,
    /// The channels.
    pub channels: Channels,
}

impl AudioFormat {
    /// The frames in `samples` samples.
    ///
    /// # Errors
    /// `PartialFrame`.
    pub(crate) fn frames(&self, samples: usize) -> Result<usize> {
        let n = self.channels.count();
        if samples.is_multiple_of(n) {
            Ok(samples / n)
        } else {
            Err(Error::PartialFrame)
        }
    }
}

/// What happened to a source or a sink since the last question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AudioEvent {
    /// At least so many frames were missing; a sink played silence for them.
    Underrun {
        /// The frames, at the rate of the device.
        frames: u64,
    },
    /// At least so many frames had no room and are lost.
    Overrun {
        /// The frames, at the rate of the device.
        frames: u64,
    },
    /// The device is gone. It comes back only by opening it again.
    DeviceLost,
}

/// Takes audio: speakers, a file, a stream.
pub trait AudioSink {
    /// The format that [`write`](Self::write) takes.
    fn format(&self) -> AudioFormat;

    /// Takes interleaved frames and returns how many; it does not wait. Fewer than given: there
    /// is no room, the caller comes again with the rest.
    ///
    /// # Errors
    /// `PartialFrame`; an error of the sink.
    fn write(&mut self, samples: &[f32]) -> Result<usize>;

    /// Says that nothing follows. `true`: everything is played or written; before that the
    /// caller asks again.
    ///
    /// # Errors
    /// An error of the sink.
    fn finish(&mut self) -> Result<bool>;

    /// The time from writing a frame now to its playing, as far as it is known: the frames that
    /// wait and the latency of the device.
    fn latency(&self) -> Duration {
        Duration::ZERO
    }

    /// The next event.
    fn poll_event(&mut self) -> Option<AudioEvent>;
}

/// Gives audio: a microphone, a file, a stream.
pub trait AudioSource {
    /// The format that [`read`](Self::read) gives.
    fn format(&self) -> AudioFormat;

    /// Writes the frames that are ready into `samples` and returns how many; it does not wait.
    ///
    /// # Errors
    /// `PartialFrame`; an error of the source.
    fn read(&mut self, samples: &mut [f32]) -> Result<usize>;

    /// Whether nothing follows.
    fn is_ended(&self) -> bool;

    /// The time from the recording of a frame to its reading, as far as it is known: the frames
    /// that wait and the latency of the device.
    fn latency(&self) -> Duration {
        Duration::ZERO
    }

    /// The next event.
    fn poll_event(&mut self) -> Option<AudioEvent>;
}
