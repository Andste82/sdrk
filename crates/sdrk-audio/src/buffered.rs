//! A sink and a source over a device that runs on a thread and at a clock of its own.

use std::boxed::Box;
use std::sync::Arc;
use std::time::Duration;
use std::vec::Vec;

use sdrk_blocks::{
    Block, DriftConfig, DriftController, ParamValue, ResampleBlock, ResampleConfig,
    ResampleRealBlock, Storage,
};
use sdrk_core::{C32, Progress};
use sdrk_io::Rate;

use crate::audio::{AudioEvent, AudioFormat, AudioSink, AudioSource, Channels};
use crate::error::{Error, Result};
use crate::ring::{CaptureEnd, RenderEnd, Ring};

/// A piece of the flow counts for one to two of these.
const WINDOW_NS: u64 = 5_000_000_000;
/// Frames converted at a time.
const CHUNK: usize = 512;
/// Frames of silence written at a time at the end.
const TAIL: usize = 256;

/// The format of a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceFormat {
    /// Frames per second.
    pub rate: Rate,
    /// Samples per frame, 1 to 64.
    pub channels: usize,
    /// The frames that the device asks for or gives at a time.
    pub block: usize,
}

/// How the buffer of a device works.
///
/// ```
/// let c = sdrk_audio::BufferConfig::default();
/// assert_eq!((c.latency_ms, c.live), (100, true));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferConfig {
    /// The level at which the buffer is held, 20 to 2000 ms. At least two blocks of the device; a
    /// live source that is read in large pieces holds the piece and a reserve.
    pub latency_ms: u32,
    /// The flow has a clock of its own, such as that of an SDR: it is compensated, and where the
    /// buffer runs over, the oldest samples are dropped down to the latency. Pieces of up to half
    /// a second are buffered whole. Otherwise the flow waits for the device.
    pub live: bool,
}

impl Default for BufferConfig {
    fn default() -> Self {
        Self {
            latency_ms: 100,
            live: true,
        }
    }
}

/// Storage on the heap.
struct Heap;

impl Storage for Heap {
    type Buf<T: bytemuck::Pod + Default + Send> = Box<[T]>;

    fn alloc<T: bytemuck::Pod + Default + Send>(
        &mut self,
        len: usize,
    ) -> sdrk_blocks::Result<Box<[T]>> {
        let mut v = Vec::new();
        v.try_reserve_exact(len)
            .map_err(|_| sdrk_blocks::Error::Storage {
                needed: len.saturating_mul(size_of::<T>()),
                available: 0,
            })?;
        v.resize(len, T::default());
        Ok(v.into_boxed_slice())
    }
}

/// The change of the rate; interleaved samples on both sides.
enum Engine {
    /// The same rate and nothing to compensate.
    Copy(usize),
    Mono(Box<ResampleRealBlock<f32, Heap>>),
    Stereo(Box<ResampleBlock<C32, Heap>>),
}

impl Engine {
    fn new(channels: Channels, from: Rate, to: Rate, live: bool) -> Result<Self> {
        if from == to && !live {
            return Ok(Self::Copy(channels.count()));
        }
        let config = ResampleConfig {
            rate_out_hz: to.as_f64(),
            attenuation_db: 80.0,
            // Also without a correction: the fixed one is too long for 48 to 44.1 kHz.
            tunable: true,
            // Enough for 768 to 8 kHz.
            max_taps: 1 << 16,
            ..ResampleConfig::default()
        };
        Ok(match channels {
            Channels::Mono => {
                Self::Mono(Box::new(ResampleRealBlock::new(&config, from, &mut Heap)?))
            }
            Channels::Stereo => {
                Self::Stereo(Box::new(ResampleBlock::new(&config, from, &mut Heap)?))
            }
        })
    }

    /// The progress counts frames.
    fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<Progress> {
        match self {
            Self::Copy(channels) => {
                let n = input.len().min(output.len());
                output.iter_mut().zip(input).for_each(|(o, v)| *o = *v);
                let frames = n / *channels;
                Ok(Progress {
                    consumed: frames,
                    produced: frames,
                })
            }
            Self::Mono(b) => Ok(b.process(input, output)?),
            Self::Stereo(b) => Ok(b.process(
                bytemuck::cast_slice(input),
                bytemuck::cast_slice_mut(output),
            )?),
        }
    }

    /// The frames that carry the last samples through the filter: its whole length.
    fn tail(&self) -> usize {
        let delay = match self {
            Self::Copy(_) => return 0,
            Self::Mono(b) => b.timing().delay,
            Self::Stereo(b) => b.timing().delay,
        };
        (2.0 * delay.as_f64()).ceil() as usize + 8
    }

    fn set_ppm(&mut self, ppm: f64) -> Result<()> {
        let value = ParamValue::F64(ppm);
        match self {
            Self::Copy(_) => {}
            Self::Mono(b) => b.set_param("ppm", value)?,
            Self::Stereo(b) => b.set_param("ppm", value)?,
        }
        Ok(())
    }
}

/// What a sink and a source have in common.
struct Side {
    ring: Arc<Ring>,
    engine: Engine,
    format: AudioFormat,
    /// For a live flow, with the rate of the device. Its time stands still while the device
    /// waits for the latency.
    drift: Option<DriftController>,
    rate: f64,
    to_device: bool,
    time_s: f64,
    steered: Option<u64>,
    /// In frames of the device: the latency asked for, its block, the largest recent piece of the
    /// flow, and the level at which the buffer is held.
    latency: usize,
    block: usize,
    piece: usize,
    target: usize,
    /// The largest pieces of the window before and of this one, and its begin.
    pieces: [usize; 2],
    window: u64,
    scratch: Box<[f32]>,
    told: bool,
}

impl Side {
    fn new(
        flow: AudioFormat,
        device: DeviceFormat,
        config: BufferConfig,
        to_device: bool,
    ) -> Result<Self> {
        let range = |ok: bool, name, allowed| {
            if ok {
                Ok(())
            } else {
                Err(Error::OutOfRange { name, allowed })
            }
        };
        let (latency, rate) = (config.latency_ms, device.rate.as_f64());
        range((20..=2000).contains(&latency), "latency_ms", "20 to 2000")?;
        range((1..=64).contains(&device.channels), "channels", "1 to 64")?;
        range((1..=1 << 20).contains(&device.block), "block", "1 to 2^20")?;
        for r in [flow.rate.as_f64(), rate] {
            range((8_000.0..=768_000.0).contains(&r), "rate", "8 to 768 kHz")?;
        }
        let target = ((rate * f64::from(latency) / 1000.0) as usize).max(2 * device.block);
        let (from, to) = if to_device {
            (flow.rate, device.rate)
        } else {
            (device.rate, flow.rate)
        };
        let drift = (config.live)
            .then(|| DriftController::new(DriftConfig::new(rate, target as f64)))
            .transpose()?;
        let block = device.block;
        let (target, capacity) = if config.live {
            let piece = max_piece(rate);
            let most = held(target, block, piece, to_device);
            (target, limit(most, block, piece) + block)
        } else {
            (target, 2 * target + 2 * block)
        };
        let ring = Ring::new(capacity, flow.channels);
        let most = if config.live {
            limit(target, block, 0)
        } else {
            usize::MAX
        };
        ring.set_levels(target, target, most);
        Ok(Self {
            ring,
            engine: Engine::new(flow.channels, from, to, config.live)?,
            format: flow,
            drift,
            rate,
            to_device,
            time_s: 0.0,
            steered: None,
            latency: target,
            block,
            piece: 0,
            pieces: [0; 2],
            window: 0,
            target,
            scratch: (0..CHUNK * flow.channels.count()).map(|_| 0.0).collect(),
            told: false,
        })
    }

    /// Takes the largest recent piece of a live flow into the levels: a single large one must not
    /// raise the latency for good.
    fn take_piece(&mut self, frames: usize, now: u64) -> Result<()> {
        let Some(drift) = self.drift.as_mut() else {
            return Ok(());
        };
        let piece = frames as f64 * self.rate / self.format.rate.as_f64();
        let piece = (piece.ceil() as usize).min(max_piece(self.rate));
        let [before, recent] = &mut self.pieces;
        if now.saturating_sub(self.window) > WINDOW_NS {
            (*before, *recent, self.window) = (*recent, 0, now);
        }
        *recent = piece.max(*recent);
        let piece = (*before).max(*recent);
        if piece == self.piece {
            return Ok(());
        }
        self.piece = piece;
        let target = held(self.latency, self.block, piece, self.to_device);
        // A sink has the piece in front of the latency right after each write.
        let begin = if self.to_device {
            target + piece
        } else {
            target
        };
        self.ring
            .set_levels(target, begin, limit(target, self.block, piece));
        if target != self.target {
            let ppm = drift.ppm();
            *drift = DriftController::new(DriftConfig::new(self.rate, target as f64))?;
            drift.set_initial_ppm(ppm);
            self.target = target;
        }
        Ok(())
    }

    /// Steers the resampler by the level of the buffer. The device takes or gives a block at a
    /// time; between its calls the level is what it would be if the device went on evenly.
    /// Otherwise the level read here would jump by a block whenever the order of the two threads
    /// changes, and the controller would follow.
    ///
    /// `held`: frames taken out of the ring that the resampler has not had yet.
    fn steer(&mut self, now: u64, held: usize) -> Result<()> {
        let Some(drift) = self.drift.as_mut() else {
            return Ok(());
        };
        let Some(since) = self.ring.since_call(now) else {
            self.steered = None;
            return Ok(());
        };
        if let Some(before) = self.steered.replace(now) {
            self.time_s += now.saturating_sub(before) as f64 * 1e-9;
        }
        // A device that is late does not play on.
        let even = (since * self.rate).min(self.block as f64);
        let level = (self.ring.level() + held) as f64;
        let fill = if self.to_device {
            level - even
        } else {
            level + even
        };
        let ppm = drift.update(self.time_s, fill);
        self.engine.set_ppm(ppm)
    }
}

/// The largest piece of a live flow that is buffered whole.
fn max_piece(rate: f64) -> usize {
    (rate / 2.0) as usize
}

/// The level before each call of the flow. A source gives the whole piece and then still has the
/// reserve for the blocks of the device.
fn held(latency: usize, block: usize, piece: usize, to_device: bool) -> usize {
    if to_device {
        latency
    } else {
        latency.max(piece + (2 * block).max(latency / 2))
    }
}

/// The level beyond which the oldest frames are dropped. A sink may begin with two pieces.
fn limit(target: usize, block: usize, piece: usize) -> usize {
    2 * (target + block + piece)
}

/// Interleaved samples as frames of the ring.
fn frames_of(samples: &[f32], channels: usize) -> impl ExactSizeIterator<Item = [f32; 2]> + '_ {
    samples.chunks_exact(channels).map(|f| match f {
        [a, b, ..] => [*a, *b],
        [a] => [*a, 0.0],
        [] => [0.0; 2],
    })
}

/// A sink in front of a device; the other end of the buffer is a [`RenderEnd`].
pub struct BufferedSink {
    side: Side,
    /// Frames of the tail that are still to be written.
    tail: usize,
}

impl core::fmt::Debug for BufferedSink {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BufferedSink")
            .field("format", &self.side.format)
            .field("target", &self.side.target)
            .finish_non_exhaustive()
    }
}

impl BufferedSink {
    /// A sink for `flow` and the end for the device.
    ///
    /// # Errors
    /// `OutOfRange`; `Block` for rates that the resampler cannot convert.
    ///
    /// The README of the crate has an example.
    pub fn new(
        flow: AudioFormat,
        device: DeviceFormat,
        config: BufferConfig,
    ) -> Result<(Self, RenderEnd)> {
        let side = Side::new(flow, device, config, true)?;
        let end = RenderEnd::new(side.ring.clone(), flow.channels, device.channels);
        let tail = side.engine.tail();
        Ok((Self { side, tail }, end))
    }

    /// The correction of the rate in ppm.
    pub fn ppm(&self) -> f64 {
        self.side.drift.as_ref().map_or(0.0, DriftController::ppm)
    }

    /// The frames in the buffer, at the rate of the device.
    pub fn level(&self) -> usize {
        self.side.ring.level()
    }

    pub(crate) fn write_at(&mut self, samples: &[f32], now: u64) -> Result<usize> {
        self.side.format.frames(samples.len())?;
        if self.side.ring.is_lost() {
            return Err(Error::DeviceNotFound);
        }
        let frames = self.side.format.frames(samples.len())?;
        self.side.take_piece(frames, now)?;
        self.side.steer(now, 0)?;
        self.put(samples)
    }

    /// Without `samples` it writes what the resampler still holds, as far as there is room.
    fn put(&mut self, samples: &[f32]) -> Result<usize> {
        let s = &mut self.side;
        let (channels, live) = (s.format.channels.count(), s.drift.is_some());
        let mut at = 0;
        loop {
            let room = if live {
                CHUNK
            } else {
                s.ring.room().min(CHUNK)
            };
            let out = s.scratch.get_mut(..room * channels).unwrap_or_default();
            let rest = samples.get(at * channels..).unwrap_or_default();
            // Without samples: what the resampler still has.
            if out.is_empty() || (rest.is_empty() && !samples.is_empty()) {
                break;
            }
            let p = s.engine.process(rest, out)?;
            if p.consumed == 0 && p.produced == 0 {
                break;
            }
            at += p.consumed;
            let made = out.get(..p.produced * channels).unwrap_or_default();
            let n = s.ring.push(frames_of(made, channels));
            if n < p.produced {
                s.ring.count_dropped(p.produced - n);
            }
        }
        Ok(at)
    }
}

impl AudioSink for BufferedSink {
    fn format(&self) -> AudioFormat {
        self.side.format
    }

    fn write(&mut self, samples: &[f32]) -> Result<usize> {
        self.write_at(samples, self.side.ring.now())
    }

    /// After the loss of the device `DeviceNotFound`: the rest was not played.
    fn finish(&mut self) -> Result<bool> {
        if self.side.ring.is_lost() {
            return Err(Error::DeviceNotFound);
        }
        let silence = [0.0; 2 * TAIL];
        while self.tail > 0 {
            let samples = self.tail.min(TAIL) * self.side.format.channels.count();
            match self.put(silence.get(..samples).unwrap_or_default())? {
                0 => return Ok(false),
                n => self.tail -= n.min(self.tail),
            }
        }
        self.put(&[])?;
        if self.side.ring.room() == 0 {
            return Ok(false);
        }
        self.side.ring.close();
        Ok(self.side.ring.level() == 0)
    }

    fn latency(&self) -> Duration {
        self.side.ring.latency(0, self.side.rate)
    }

    fn poll_event(&mut self) -> Option<AudioEvent> {
        self.side.ring.event(&mut self.side.told)
    }
}

/// A source behind a device; the other end of the buffer is a [`CaptureEnd`].
pub struct BufferedSource {
    side: Side,
    /// The part of `scratch` that the resampler has not taken yet.
    begin: usize,
    end: usize,
    /// A live source begins at the level of its latency.
    running: bool,
}

impl core::fmt::Debug for BufferedSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BufferedSource")
            .field("format", &self.side.format)
            .field("target", &self.side.target)
            .finish_non_exhaustive()
    }
}

impl BufferedSource {
    /// A source for `flow` and the end for the device.
    ///
    /// # Errors
    /// As [`BufferedSink::new`].
    ///
    /// ```
    /// use sdrk_audio::{AudioFormat, AudioSource, BufferConfig, BufferedSource, Channels, DeviceFormat};
    /// use sdrk_io::Rate;
    ///
    /// let rate = Rate::hz(48_000)?;
    /// let config = BufferConfig { latency_ms: 20, live: false };
    /// let (mut source, mut capture) = BufferedSource::new(
    ///     AudioFormat { rate, channels: Channels::Mono },
    ///     DeviceFormat { rate, channels: 2, block: 480 },
    ///     config,
    /// )?;
    /// // The thread of the device:
    /// capture.feed(&[0.25, 0.75, 0.25, 0.75]);
    /// // The thread of the flow:
    /// let mut samples = [0.0; 8];
    /// assert_eq!(source.read(&mut samples)?, 2);
    /// assert_eq!(samples[..2], [0.5, 0.5]);
    /// # Ok::<(), sdrk_audio::Error>(())
    /// ```
    pub fn new(
        flow: AudioFormat,
        device: DeviceFormat,
        config: BufferConfig,
    ) -> Result<(Self, CaptureEnd)> {
        let side = Side::new(flow, device, config, false)?;
        let end = CaptureEnd::new(side.ring.clone(), flow.channels, device.channels);
        let source = Self {
            side,
            begin: 0,
            end: 0,
            running: !config.live,
        };
        Ok((source, end))
    }

    /// The correction of the rate in ppm.
    pub fn ppm(&self) -> f64 {
        self.side.drift.as_ref().map_or(0.0, DriftController::ppm)
    }

    /// The frames in the buffer, at the rate of the device.
    pub fn level(&self) -> usize {
        self.side.ring.level()
    }

    pub(crate) fn read_at(&mut self, samples: &mut [f32], now: u64) -> Result<usize> {
        let want = self.side.format.frames(samples.len())?;
        self.side.take_piece(want, now)?;
        self.side.ring.skip();
        self.running |= self.side.ring.is_lost() || self.side.ring.level() >= self.side.target;
        if !self.running {
            return Ok(0);
        }
        self.side.steer(now, self.end - self.begin)?;
        let s = &mut self.side;
        let (channels, mut done) = (s.format.channels.count(), 0);
        while done < want {
            if self.begin == self.end {
                let mut slots = s.scratch.chunks_exact_mut(channels);
                let n = s.ring.pull(CHUNK, |_, frame| {
                    let slot = slots.next().unwrap_or_default();
                    slot.iter_mut().zip(frame).for_each(|(o, v)| *o = v);
                });
                (self.begin, self.end) = (0, n);
            }
            let input = s.scratch.get(self.begin * channels..self.end * channels);
            let out = samples.get_mut(done * channels..).unwrap_or_default();
            let p = s.engine.process(input.unwrap_or_default(), out)?;
            self.begin += p.consumed;
            done += p.produced;
            if p.consumed == 0 && p.produced == 0 {
                break;
            }
        }
        if done < want && s.drift.is_some() && !s.ring.is_lost() {
            s.ring.count_missing(want - done);
            self.running = false;
        }
        Ok(done)
    }
}

impl AudioSource for BufferedSource {
    fn format(&self) -> AudioFormat {
        self.side.format
    }

    /// A live source gives nothing until the buffer is at its latency, at the start and after an
    /// underrun. Its flow asks for what it needs at its own rate: a longer `samples` than that
    /// counts as an underrun, and a longer piece than before may leave one gap.
    fn read(&mut self, samples: &mut [f32]) -> Result<usize> {
        self.read_at(samples, self.side.ring.now())
    }

    fn is_ended(&self) -> bool {
        self.side.ring.is_lost() && self.side.ring.level() == 0 && self.begin == self.end
    }

    fn latency(&self) -> Duration {
        let held = self.end - self.begin;
        self.side.ring.latency(held, self.side.rate)
    }

    fn poll_event(&mut self) -> Option<AudioEvent> {
        self.side.ring.event(&mut self.side.told)
    }
}
