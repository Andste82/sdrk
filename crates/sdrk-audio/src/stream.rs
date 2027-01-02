//! The streams of `sdrk-io` as sources and sinks.

use sdrk_core::C32;
use sdrk_core::kernels::convert::{Convert, ConvertOut, ConvertOutReal, ConvertReal};
use sdrk_io::{
    BlockFlags, BlockMeta, Container, Layout, RxStream, SampleFormat, SampleIndex, SdrkError,
    TxStream,
};
use sdrk_kernels::Sdrk;

use crate::audio::{AudioEvent, AudioFormat, AudioSink, AudioSource, Channels};
use crate::error::{Error, Result};

/// Bytes converted at a time.
const CHUNK: usize = 512;

/// The audio format of a stream: real samples are mono, pairs are left and right.
fn audio_format(format: &SampleFormat, rate: sdrk_io::Rate) -> Result<AudioFormat> {
    let channels = match format.layout() {
        Layout::Real => Channels::Mono,
        Layout::Interleaved => Channels::Stereo,
        Layout::Planar => return Err(Error::UnsupportedFormat("a planar layout")),
    };
    if matches!(
        format.container(),
        Container::Packed10 | Container::Packed12 | Container::Bits1
    ) {
        return Err(Error::UnsupportedFormat("packed samples"));
    }
    Ok(AudioFormat { rate, channels })
}

fn stream_error<E: SdrkError>(e: &E) -> Error {
    Error::Stream(e.kind())
}

fn kernel_error(e: sdrk_core::Error) -> Error {
    Error::Block(e.into())
}

/// The frames that fit in [`CHUNK`] bytes.
fn chunk_frames(format: &SampleFormat) -> usize {
    format.samples_in_bytes(CHUNK).max(1)
}

/// An [`RxStream`] as a source: real samples are mono, I/Q pairs are left and right.
///
/// ```
/// use sdrk_audio::{AudioSource, StreamSource};
/// use sdrk_io::{Rate, SampleIndex, formats};
/// use sdrk_io_files::RawReader;
///
/// // Any `Read` will do: a file, standard input, a TCP connection.
/// let bytes: &[u8] = &[0x00, 0x40, 0x00, 0xC0];
/// let reader = RawReader::new(bytes, formats::RS16, Rate::hz(48_000)?, SampleIndex(0), 1024)?;
/// let mut source = StreamSource::new(reader)?;
/// let mut out = [0.0; 8];
/// assert_eq!(source.read(&mut out)?, 2);
/// assert_eq!(out[..2], [0.5, -0.5]);
/// assert_eq!((source.read(&mut out)?, source.is_ended()), (0, true));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct StreamSource<R> {
    stream: R,
    format: AudioFormat,
    raw: SampleFormat,
    bytes: [u8; CHUNK],
    ended: bool,
    /// An error behind samples that were given: for the next call.
    failed: Option<Error>,
}

impl<R: RxStream> StreamSource<R> {
    /// Wraps a stream.
    ///
    /// # Errors
    /// `UnsupportedFormat` for planar or packed samples.
    pub fn new(stream: R) -> Result<Self> {
        let raw = stream.format();
        Ok(Self {
            format: audio_format(&raw, stream.sample_rate())?,
            stream,
            raw,
            bytes: [0; CHUNK],
            ended: false,
            failed: None,
        })
    }

    /// The stream.
    pub fn into_inner(self) -> R {
        self.stream
    }
}

impl<R: RxStream> AudioSource for StreamSource<R> {
    fn format(&self) -> AudioFormat {
        self.format
    }

    fn read(&mut self, samples: &mut [f32]) -> Result<usize> {
        self.format.frames(samples.len())?;
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        let (mut done, channels) = (0, self.format.channels.count());
        for part in samples.chunks_mut(chunk_frames(&self.raw) * channels) {
            let want = self.raw.bytes_for_samples(part.len() / channels)?;
            let Some(bytes) = self.bytes.get_mut(..want) else {
                return Err(Error::UnsupportedFormat("samples of this size"));
            };
            let n = match self.stream.read(bytes) {
                Ok((n, _)) => n,
                Err(e) if done > 0 => {
                    self.failed = Some(stream_error(&e));
                    break;
                }
                Err(e) => return Err(stream_error(&e)),
            };
            let bytes = bytes.get(..n).unwrap_or_default();
            let frames = match self.format.channels {
                Channels::Mono => Sdrk.convert_real(&self.raw, bytes, part),
                Channels::Stereo => {
                    let pairs: &mut [C32] = bytemuck::cast_slice_mut(part);
                    Sdrk.convert(&self.raw, bytes, pairs)
                }
            }
            .map_err(kernel_error)?;
            done += frames;
            if n < want {
                self.ended |= n == 0;
                break;
            }
        }
        Ok(done)
    }

    fn is_ended(&self) -> bool {
        self.ended
    }

    fn poll_event(&mut self) -> Option<AudioEvent> {
        None
    }
}

/// A [`TxStream`] as a sink: mono into real samples, left and right into pairs.
///
/// ```
/// use sdrk_audio::{AudioSink, StreamSink};
/// use sdrk_io::{Rate, formats};
/// use sdrk_io_files::RawWriter;
///
/// // Any `Write` will do: a file, standard output, the input of another program.
/// let writer = RawWriter::new(Vec::new(), formats::RS16, Rate::hz(48_000)?);
/// let mut sink = StreamSink::new(writer)?;
/// assert_eq!(sink.write(&[0.5, -0.5])?, 2);
/// assert!(sink.finish()?);
/// assert_eq!(sink.into_inner().into_inner(), [0x00, 0x40, 0x00, 0xC0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct StreamSink<W> {
    stream: W,
    format: AudioFormat,
    raw: SampleFormat,
    bytes: [u8; CHUNK],
    written: u64,
    /// An error behind samples that were taken: for the next call.
    failed: Option<Error>,
}

impl<W: TxStream> StreamSink<W> {
    /// Wraps a stream.
    ///
    /// # Errors
    /// `UnsupportedFormat` for planar or packed samples.
    pub fn new(stream: W) -> Result<Self> {
        let raw = stream.format();
        Ok(Self {
            format: audio_format(&raw, stream.sample_rate())?,
            stream,
            raw,
            bytes: [0; CHUNK],
            written: 0,
            failed: None,
        })
    }

    /// The stream; a WAV writer needs its own `finish` for the lengths in the header.
    pub fn into_inner(self) -> W {
        self.stream
    }
}

impl<W: TxStream> AudioSink for StreamSink<W> {
    fn format(&self) -> AudioFormat {
        self.format
    }

    fn write(&mut self, samples: &[f32]) -> Result<usize> {
        self.format.frames(samples.len())?;
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        let (mut done, channels) = (0, self.format.channels.count());
        for part in samples.chunks(chunk_frames(&self.raw) * channels) {
            let n = match self.format.channels {
                Channels::Mono => Sdrk.convert_out_real(&self.raw, part, &mut self.bytes),
                Channels::Stereo => {
                    let pairs: &[C32] = bytemuck::cast_slice(part);
                    Sdrk.convert_out(&self.raw, pairs, &mut self.bytes)
                }
            }
            .map_err(kernel_error)?;
            let meta = BlockMeta {
                start: SampleIndex(self.written),
                ..BlockMeta::default()
            };
            let bytes = self.bytes.get(..n).unwrap_or_default();
            let taken = match self.stream.write(bytes, &meta) {
                Ok(n) => n,
                Err(e) if done > 0 => {
                    self.failed = Some(stream_error(&e));
                    break;
                }
                Err(e) => return Err(stream_error(&e)),
            };
            let frames = self.raw.samples_in_bytes(taken);
            self.written += frames as u64;
            done += frames;
            if taken < n {
                break;
            }
        }
        Ok(done)
    }

    /// The stream has every sample; whether it keeps them in a buffer of its own is its matter.
    fn finish(&mut self) -> Result<bool> {
        self.failed.take().map_or(Ok(true), Err)
    }

    fn poll_event(&mut self) -> Option<AudioEvent> {
        // The stream does not tell how many.
        let status = self.stream.poll_status().ok()??;
        (status.flags.contains(BlockFlags::UNDERRUN)).then_some(AudioEvent::Underrun { frames: 1 })
    }
}
