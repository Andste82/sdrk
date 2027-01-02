//! The ring between the thread of the flow and the thread of the device, and the two ends that
//! the device gets. They do not allocate, lock or wait.

use std::boxed::Box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::audio::{AudioEvent, Channels};

/// Frames of `f32` samples for one writer and one reader. Each frame count is written by one
/// side only.
#[derive(Debug)]
pub(crate) struct Ring {
    samples: Box<[AtomicU32]>,
    channels: usize,
    written: AtomicU64,
    read: AtomicU64,
    /// Nothing follows.
    closed: AtomicBool,
    missing: AtomicU64,
    dropped: AtomicU64,
    lost: AtomicBool,
    /// The device plays or records, and the time of its last call in ns since `begin`.
    running: AtomicBool,
    called: AtomicU64,
    begin: Instant,
    /// The level at which the reader gets going, the one at which it gives the first frame, and
    /// the one beyond which it goes back to that.
    target: AtomicUsize,
    begin_level: AtomicUsize,
    limit: AtomicUsize,
    /// The latency of the device itself in ns.
    latency: AtomicU64,
}

impl Ring {
    pub(crate) fn new(frames: usize, channels: Channels) -> Arc<Self> {
        let n = frames * channels.count();
        Arc::new(Self {
            samples: (0..n).map(|_| AtomicU32::new(0)).collect(),
            channels: channels.count(),
            written: AtomicU64::new(0),
            read: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            missing: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            lost: AtomicBool::new(false),
            running: AtomicBool::new(false),
            called: AtomicU64::new(0),
            begin: Instant::now(),
            target: AtomicUsize::new(0),
            begin_level: AtomicUsize::new(0),
            limit: AtomicUsize::new(usize::MAX),
            latency: AtomicU64::new(0),
        })
    }

    pub(crate) fn set_levels(&self, target: usize, begin: usize, limit: usize) {
        self.begin_level.store(begin, Ordering::Relaxed);
        self.target.store(target, Ordering::Relaxed);
        self.limit.store(limit, Ordering::Relaxed);
    }

    pub(crate) fn target(&self) -> usize {
        self.target.load(Ordering::Relaxed)
    }

    /// The reader: beyond the limit drops the oldest frames down to the level of the begin, so that a stall
    /// of one side leaves no lasting delay.
    pub(crate) fn skip(&self) {
        let level = self.level();
        if level > self.limit.load(Ordering::Relaxed) {
            let n = level.saturating_sub(self.begin_level.load(Ordering::Relaxed));
            self.read.fetch_add(n as u64, Ordering::Release);
            self.count_dropped(n);
        }
    }

    /// The latency of the device and the frames that wait, at `rate`.
    pub(crate) fn latency(&self, held: usize, rate: f64) -> Duration {
        let device = Duration::from_nanos(self.latency.load(Ordering::Relaxed));
        device + Duration::from_secs_f64((self.level() + held) as f64 / rate)
    }

    /// The time in ns since the ring was made.
    pub(crate) fn now(&self) -> u64 {
        self.begin.elapsed().as_nanos() as u64
    }

    /// The device has called at `now`.
    fn call(&self, now: u64, running: bool) {
        self.called.store(now, Ordering::Release);
        self.running.store(running, Ordering::Release);
    }

    /// The seconds since the last call of the device; `None` while it does not play or record.
    pub(crate) fn since_call(&self, now: u64) -> Option<f64> {
        let ns = now.saturating_sub(self.called.load(Ordering::Acquire));
        (self.running.load(Ordering::Acquire)).then_some(ns as f64 * 1e-9)
    }

    fn capacity(&self) -> usize {
        self.samples.len() / self.channels
    }

    /// The frames that wait.
    pub(crate) fn level(&self) -> usize {
        let read = self.read.load(Ordering::Acquire);
        self.written.load(Ordering::Acquire).saturating_sub(read) as usize
    }

    pub(crate) fn room(&self) -> usize {
        self.capacity().saturating_sub(self.level())
    }

    fn slot(&self, frame: u64) -> &[AtomicU32] {
        let at = (frame % self.capacity().max(1) as u64) as usize * self.channels;
        self.samples.get(at..at + self.channels).unwrap_or_default()
    }

    /// The writer: puts whole frames in and returns how many had room.
    pub(crate) fn push<'a>(&self, frames: impl ExactSizeIterator<Item = [f32; 2]> + 'a) -> usize {
        let n = frames.len().min(self.room());
        let at = self.written.load(Ordering::Relaxed);
        for (i, frame) in (0..n as u64).zip(frames) {
            for (slot, v) in self.slot(at + i).iter().zip(frame) {
                slot.store(v.to_bits(), Ordering::Relaxed);
            }
        }
        self.written.store(at + n as u64, Ordering::Release);
        n
    }

    /// The reader: takes up to `n` frames out and returns how many there were.
    pub(crate) fn pull(&self, n: usize, mut put: impl FnMut(usize, [f32; 2])) -> usize {
        let n = n.min(self.level());
        let at = self.read.load(Ordering::Relaxed);
        for i in 0..n {
            let mut frame = [0.0; 2];
            for (v, slot) in frame.iter_mut().zip(self.slot(at + i as u64)) {
                *v = f32::from_bits(slot.load(Ordering::Relaxed));
            }
            put(i, frame);
        }
        self.read.store(at + n as u64, Ordering::Release);
        n
    }

    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }

    pub(crate) fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    pub(crate) fn count_missing(&self, frames: usize) {
        self.missing.fetch_add(frames as u64, Ordering::Relaxed);
    }

    pub(crate) fn count_dropped(&self, frames: usize) {
        self.dropped.fetch_add(frames as u64, Ordering::Relaxed);
    }

    /// The next event; `told`: the loss of the device has been reported.
    pub(crate) fn event(&self, told: &mut bool) -> Option<AudioEvent> {
        match self.missing.swap(0, Ordering::Relaxed) {
            0 => {}
            frames => return Some(AudioEvent::Underrun { frames }),
        }
        match self.dropped.swap(0, Ordering::Relaxed) {
            0 => {}
            frames => return Some(AudioEvent::Overrun { frames }),
        }
        if self.is_lost() && !core::mem::replace(told, true) {
            return Some(AudioEvent::DeviceLost);
        }
        None
    }
}

/// Lets the handlers of a device report its state, on any thread.
///
/// ```
/// use sdrk_audio::{AudioEvent, AudioFormat, AudioSink, BufferConfig, BufferedSink, Channels, DeviceFormat};
/// use sdrk_io::Rate;
///
/// let rate = Rate::hz(48_000)?;
/// let flow = AudioFormat { rate, channels: Channels::Mono };
/// let device = DeviceFormat { rate, channels: 2, block: 480 };
/// let (mut sink, render) = BufferedSink::new(flow, device, BufferConfig::default())?;
/// render.status().lost();
/// assert_eq!(sink.poll_event(), Some(AudioEvent::DeviceLost));
/// # Ok::<(), sdrk_audio::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct DeviceStatus {
    ring: Arc<Ring>,
    capture: bool,
}

impl DeviceStatus {
    /// The device is gone.
    pub fn lost(&self) {
        self.ring.lost.store(true, Ordering::Release);
    }

    /// The driver has missed `frames` frames by itself (at least one): an underrun of a sink, an
    /// overrun of a source.
    pub fn glitch(&self, frames: u64) {
        let count = if self.capture {
            &self.ring.dropped
        } else {
            &self.ring.missing
        };
        count.fetch_add(frames.max(1), Ordering::Relaxed);
    }

    /// The latency of the device itself, which comes on top of that of the buffer.
    pub fn set_latency(&self, latency: Duration) {
        let ns = u64::try_from(latency.as_nanos()).unwrap_or(u64::MAX);
        self.ring.latency.store(ns, Ordering::Relaxed);
    }
}

/// The end of a [`BufferedSink`](crate::BufferedSink) for the thread of the device.
#[derive(Debug)]
pub struct RenderEnd {
    ring: Arc<Ring>,
    flow: Channels,
    device: usize,
    playing: bool,
    /// Frames of silence before the first one.
    silence: usize,
}

impl RenderEnd {
    pub(crate) fn new(ring: Arc<Ring>, flow: Channels, device: usize) -> Self {
        Self {
            ring,
            flow,
            device,
            playing: false,
            silence: 0,
        }
    }

    /// Fills `out` with interleaved frames of the channels of the device: mono on the first two,
    /// stereo to a mono device as the mean, silence on further channels and where frames are
    /// missing.
    ///
    /// ```
    /// use sdrk_audio::{AudioFormat, AudioSink, BufferConfig, BufferedSink, Channels, DeviceFormat};
    /// use sdrk_io::Rate;
    ///
    /// let rate = Rate::hz(48_000)?;
    /// let config = BufferConfig { latency_ms: 20, live: false };
    /// let (mut sink, mut render) = BufferedSink::new(
    ///     AudioFormat { rate, channels: Channels::Mono },
    ///     DeviceFormat { rate, channels: 2, block: 480 },
    ///     config,
    /// )?;
    /// sink.write(&[0.5; 960])?;
    /// let mut out = [0.0; 4];
    /// render.fill(&mut out);
    /// assert_eq!(out, [0.5; 4]);
    /// # Ok::<(), sdrk_audio::Error>(())
    /// ```
    pub fn fill(&mut self, out: &mut [f32]) {
        self.fill_at(out, self.ring.now());
    }

    pub(crate) fn fill_at(&mut self, out: &mut [f32], now: u64) {
        self.play(out);
        self.ring.call(now, self.playing && self.silence == 0);
    }

    fn play(&mut self, out: &mut [f32]) {
        out.fill(0.0);
        self.ring.skip();
        let closed = self.ring.closed.load(Ordering::Acquire);
        let level = self.ring.level();
        if !self.playing && (closed || level >= self.ring.target()) {
            self.playing = true;
            // The piece that the flow writes next comes while this much is played.
            let begin = self.ring.begin_level.load(Ordering::Relaxed);
            self.silence = begin.saturating_sub(level);
        }
        if closed {
            self.silence = 0;
        }
        if !self.playing {
            return;
        }
        let (device, flow) = (self.device, self.flow);
        let silence = self.silence.min(out.len() / device);
        self.silence -= silence;
        let want = out.len() / device - silence;
        let mut frames = out.chunks_exact_mut(device).skip(silence);
        let n = self.ring.pull(want, |_, [left, right]| {
            let Some(frame) = frames.next() else { return };
            let right = if flow == Channels::Mono { left } else { right };
            match frame {
                [only] => *only = f32::midpoint(left, right),
                [a, b, ..] => (*a, *b) = (left, right),
                [] => {}
            }
        });
        if n < want && !closed {
            self.ring.count_missing(want - n);
            self.playing = false;
        }
    }

    /// For the error handler of the device.
    pub fn status(&self) -> DeviceStatus {
        DeviceStatus {
            ring: self.ring.clone(),
            capture: false,
        }
    }
}

/// The end of a [`BufferedSource`](crate::BufferedSource) for the thread of the device.
#[derive(Debug)]
pub struct CaptureEnd {
    ring: Arc<Ring>,
    flow: Channels,
    device: usize,
}

impl CaptureEnd {
    pub(crate) fn new(ring: Arc<Ring>, flow: Channels, device: usize) -> Self {
        Self { ring, flow, device }
    }

    /// Takes interleaved frames of the channels of the device: the first two are left and right,
    /// for a mono flow their mean; a mono device gives both. See [`BufferedSource::new`](crate::BufferedSource::new).
    pub fn feed(&mut self, samples: &[f32]) {
        self.feed_at(samples, self.ring.now());
    }

    pub(crate) fn feed_at(&mut self, samples: &[f32], now: u64) {
        self.record(samples);
        self.ring.call(now, true);
    }

    fn record(&mut self, samples: &[f32]) {
        // Some drivers go on after they have reported the loss.
        if self.ring.is_lost() {
            return;
        }
        let flow = self.flow;
        let frames = samples.chunks_exact(self.device).map(|frame| {
            let (left, right) = match frame {
                [a, b, ..] => (*a, *b),
                [only] => (*only, *only),
                [] => (0.0, 0.0),
            };
            match flow {
                Channels::Mono => [f32::midpoint(left, right), 0.0],
                Channels::Stereo => [left, right],
            }
        });
        let all = frames.len();
        let n = self.ring.push(frames);
        if n < all {
            self.ring.count_dropped(all - n);
        }
    }

    /// For the error handler of the device.
    pub fn status(&self) -> DeviceStatus {
        DeviceStatus {
            ring: self.ring.clone(),
            capture: true,
        }
    }
}
