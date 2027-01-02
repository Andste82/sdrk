//! A stream of a device with the buffer of `sdrk-audio` in front of it.

use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{BufferSize, ErrorKind, FromSample, SampleFormat, SizedSample};
use sdrk_audio::{
    AudioEvent, AudioFormat, AudioSink, AudioSource, BufferConfig, BufferedSink, BufferedSource,
    CaptureEnd, DeviceFormat, DeviceStatus, Error, RenderEnd, Result,
};

use sdrk_io::Rate;

use crate::choice::{Choice, choose};

/// Samples converted at a time in the thread of the device.
const CHUNK: usize = 1024;

/// An error of `cpal` in the terms of `sdrk-audio`.
pub(crate) fn error(e: &cpal::Error) -> Error {
    match e.kind() {
        ErrorKind::DeviceBusy => Error::DeviceBusy,
        ErrorKind::DeviceNotAvailable => Error::DeviceNotFound,
        ErrorKind::HostUnavailable => Error::NoSoundSystem,
        ErrorKind::PermissionDenied => Error::PermissionDenied,
        ErrorKind::UnsupportedConfig => Error::UnsupportedFormat("the device refuses it"),
        ErrorKind::UnsupportedOperation => Error::Device("the device does not support this"),
        ErrorKind::ResourceExhausted => Error::Device("the system has no resources left"),
        _ => Error::Device("the driver reports a failure"),
    }
}

/// The error handler of a running stream. `cpal` may end its thread after an error, so that
/// every one that is not known to be harmless counts as the loss of the device.
fn on_error(status: DeviceStatus) -> impl FnMut(cpal::Error) + Send + 'static {
    move |e| match e.kind() {
        ErrorKind::Xrun => status.glitch(1),
        ErrorKind::DeviceChanged | ErrorKind::RealtimeDenied => {}
        _ => status.lost(),
    }
}

/// The block of a stream where it is larger than the buffer was made for.
fn larger_block(stream: &impl StreamTrait, choice: Choice) -> Option<usize> {
    let block = stream.buffer_size().ok()? as usize;
    (block > choice.block).then_some(block)
}

/// Opens with the block of the choice, then with that of the device if it takes a larger one: the
/// buffer is made for it. `open` returns the larger block instead of a stream.
fn with_real_block<T>(
    choice: Choice,
    open: impl Fn(Choice, bool) -> Result<std::result::Result<T, usize>>,
) -> Result<T> {
    with_fallback(choice, |c| match open(c, true)? {
        Ok(t) => Ok(t),
        Err(block) => {
            let again = open(Choice { block, ..c }, false)?;
            again.map_err(|_| Error::Device("the block size changes"))
        }
    })
}

/// Tries the block size of the choice, then that of the system.
fn with_fallback<T>(mut choice: Choice, open: impl Fn(Choice) -> Result<T>) -> Result<T> {
    match open(choice) {
        Err(Error::UnsupportedFormat(_)) if choice.config.buffer_size != BufferSize::Default => {
            choice.config.buffer_size = BufferSize::Default;
            choice.block = choice.block.max(choice.config.sample_rate as usize / 50);
            open(choice)
        }
        other => other,
    }
}

fn device_format(choice: Choice) -> Result<DeviceFormat> {
    Ok(DeviceFormat {
        rate: Rate::hz(choice.config.sample_rate.into())?,
        channels: choice.config.channels.into(),
        block: choice.block,
    })
}

/// The samples of a block, whole frames.
fn scratch(channels: usize) -> Vec<f32> {
    vec![0.0; CHUNK.next_multiple_of(channels.max(1))]
}

/// Fills the blocks of a device in its own sample type.
pub(crate) fn render<T: SizedSample + FromSample<f32>>(
    mut end: RenderEnd,
    channels: usize,
) -> impl FnMut(&mut [T]) + Send + 'static {
    let mut scratch = scratch(channels);
    move |out| {
        for part in out.chunks_mut(scratch.len()) {
            let samples = scratch.get_mut(..part.len()).unwrap_or_default();
            end.fill(samples);
            for (o, v) in part.iter_mut().zip(samples) {
                *o = T::from_sample_(*v);
            }
        }
    }
}

/// Takes the blocks of a device in its own sample type.
pub(crate) fn capture<T: SizedSample>(
    mut end: CaptureEnd,
    channels: usize,
) -> impl FnMut(&[T]) + Send + 'static
where
    f32: FromSample<T>,
{
    let mut scratch = scratch(channels);
    move |input| {
        for part in input.chunks(scratch.len()) {
            let samples = scratch.get_mut(..part.len()).unwrap_or_default();
            for (o, v) in samples.iter_mut().zip(part) {
                *o = f32::from_sample_(*v);
            }
            end.feed(samples);
        }
    }
}

fn output_stream<D: DeviceTrait, T: SizedSample + FromSample<f32>>(
    device: &D,
    choice: Choice,
    end: RenderEnd,
) -> Result<D::Stream> {
    let (status, latency) = (on_error(end.status()), end.status());
    let mut fill = render::<T>(end, choice.config.channels.into());
    let call = move |out: &mut [T], info: &cpal::OutputCallbackInfo| {
        let t = info.timestamp();
        latency.set_latency(t.playback.saturating_duration_since(t.callback));
        fill(out);
    };
    (device.build_output_stream(choice.config, call, status, None)).map_err(|e| error(&e))
}

fn input_stream<D: DeviceTrait, T: SizedSample>(
    device: &D,
    choice: Choice,
    end: CaptureEnd,
) -> Result<D::Stream>
where
    f32: FromSample<T>,
{
    let (status, latency) = (on_error(end.status()), end.status());
    let mut feed = capture::<T>(end, choice.config.channels.into());
    let call = move |input: &[T], info: &cpal::InputCallbackInfo| {
        let t = info.timestamp();
        latency.set_latency(t.callback.saturating_duration_since(t.capture));
        feed(input);
    };
    (device.build_input_stream(choice.config, call, status, None)).map_err(|e| error(&e))
}

/// A playing device.
struct Output<S> {
    buffer: BufferedSink,
    /// Plays until it is dropped.
    _stream: S,
    /// What the device itself still holds after the buffer is empty.
    rest: Duration,
    empty_since: Option<Instant>,
}

impl<S> AudioSink for Output<S> {
    fn format(&self) -> AudioFormat {
        self.buffer.format()
    }

    fn write(&mut self, samples: &[f32]) -> Result<usize> {
        self.buffer.write(samples)
    }

    fn latency(&self) -> Duration {
        self.buffer.latency()
    }

    fn finish(&mut self) -> Result<bool> {
        if !self.buffer.finish()? {
            return Ok(false);
        }
        let since = *self.empty_since.get_or_insert_with(Instant::now);
        Ok(since.elapsed() >= self.rest)
    }

    fn poll_event(&mut self) -> Option<AudioEvent> {
        self.buffer.poll_event()
    }
}

/// A recording device.
struct Input<S> {
    buffer: BufferedSource,
    /// Records until it is dropped.
    _stream: S,
}

impl<S> AudioSource for Input<S> {
    fn format(&self) -> AudioFormat {
        self.buffer.format()
    }

    fn read(&mut self, samples: &mut [f32]) -> Result<usize> {
        self.buffer.read(samples)
    }

    fn latency(&self) -> Duration {
        self.buffer.latency()
    }

    fn is_ended(&self) -> bool {
        self.buffer.is_ended()
    }

    fn poll_event(&mut self) -> Option<AudioEvent> {
        self.buffer.poll_event()
    }
}

/// Opens `device` as a sink and starts it.
pub(crate) fn sink<D: DeviceTrait>(
    device: &D,
    flow: AudioFormat,
    config: BufferConfig,
) -> Result<Box<dyn AudioSink + Send>>
where
    D::Stream: Send + 'static,
{
    let ranges = device.supported_output_configs().map_err(|e| error(&e))?;
    with_real_block(choose(ranges, flow)?, |choice, first| {
        let (buffer, end) = BufferedSink::new(flow, device_format(choice)?, config)?;
        let stream = match choice.sample {
            SampleFormat::I16 => output_stream::<D, i16>(device, choice, end),
            SampleFormat::I32 => output_stream::<D, i32>(device, choice, end),
            _ => output_stream::<D, f32>(device, choice, end),
        }?;
        if let Some(block) = larger_block(&stream, choice).filter(|_| first) {
            return Ok(Err(block));
        }
        stream.play().map_err(|e| error(&e))?;
        let held = stream.buffer_size().map_or(choice.block, |n| n as usize);
        let rest = 3.0 * held as f64 / f64::from(choice.config.sample_rate);
        let opened: Box<dyn AudioSink + Send> = Box::new(Output {
            buffer,
            _stream: stream,
            rest: Duration::from_secs_f64(rest),
            empty_since: None,
        });
        Ok(Ok(opened))
    })
}

/// Opens `device` as a source and starts it.
pub(crate) fn source<D: DeviceTrait>(
    device: &D,
    flow: AudioFormat,
    config: BufferConfig,
) -> Result<Box<dyn AudioSource + Send>>
where
    D::Stream: Send + 'static,
{
    let ranges = device.supported_input_configs().map_err(|e| error(&e))?;
    with_real_block(choose(ranges, flow)?, |choice, first| {
        let (buffer, end) = BufferedSource::new(flow, device_format(choice)?, config)?;
        let stream = match choice.sample {
            SampleFormat::I16 => input_stream::<D, i16>(device, choice, end),
            SampleFormat::I32 => input_stream::<D, i32>(device, choice, end),
            _ => input_stream::<D, f32>(device, choice, end),
        }?;
        if let Some(block) = larger_block(&stream, choice).filter(|_| first) {
            return Ok(Err(block));
        }
        stream.play().map_err(|e| error(&e))?;
        let opened: Box<dyn AudioSource + Send> = Box::new(Input {
            buffer,
            _stream: stream,
        });
        Ok(Ok(opened))
    })
}
