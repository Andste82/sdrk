//! The choice of the configuration, the sample types, and sources and sinks over a device of the
//! test.
#![allow(clippy::unwrap_used, clippy::panic, clippy::indexing_slicing)]

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{
    BufferSize, Data, DeviceDescription, DeviceDescriptionBuilder, DeviceId, ErrorKind,
    InputCallbackInfo, OutputCallbackInfo, SampleFormat, StreamConfig, StreamInstant,
    SupportedBufferSize, SupportedStreamConfig, SupportedStreamConfigRange,
};
use sdrk_audio::{
    AudioEvent, AudioFormat, AudioSink, AudioSource, BufferConfig, BufferedSink, BufferedSource,
    Channels, DeviceFormat, Error,
};
use sdrk_io::Rate;

use crate::choice::choose;
use crate::device::{DeviceRange, find, info};
use crate::open::{capture, error, render, sink, source};

const WAITS: BufferConfig = BufferConfig {
    latency_ms: 20,
    live: false,
};

fn flow(rate: u64, channels: Channels) -> AudioFormat {
    AudioFormat {
        rate: Rate::hz(rate).unwrap(),
        channels,
    }
}

fn range(channels: u16, low: u32, high: u32, sample: SampleFormat) -> SupportedStreamConfigRange {
    let buffer = SupportedBufferSize::Range { min: 64, max: 8192 };
    SupportedStreamConfigRange::new(channels, low, high, buffer, sample)
}

type OnError = Box<dyn FnMut(cpal::Error) + Send>;

/// The stream that was built last.
struct Built {
    config: StreamConfig,
    sample: SampleFormat,
    on_error: OnError,
    playing: bool,
}

/// A device that the test drives.
#[derive(Clone)]
struct Fake {
    id: &'static str,
    ranges: Vec<SupportedStreamConfigRange>,
    refuses_fixed: bool,
    /// The block that it takes whatever it is asked for.
    block: u32,
    builds: Arc<AtomicUsize>,
    built: Arc<Mutex<Option<Built>>>,
}

impl Fake {
    fn new(id: &'static str, ranges: &[SupportedStreamConfigRange]) -> Self {
        Self {
            id,
            ranges: ranges.to_vec(),
            refuses_fixed: false,
            block: 480,
            builds: Arc::default(),
            built: Arc::default(),
        }
    }

    fn build(
        &self,
        config: StreamConfig,
        sample: SampleFormat,
        on_error: OnError,
    ) -> Result<FakeStream, cpal::Error> {
        if self.refuses_fixed && config.buffer_size != BufferSize::Default {
            return Err(ErrorKind::UnsupportedConfig.into());
        }
        self.builds.fetch_add(1, Ordering::Relaxed);
        *self.built.lock().unwrap() = Some(Built {
            config,
            sample,
            on_error,
            playing: false,
        });
        Ok(FakeStream(self.built.clone(), self.block))
    }

    fn with<R>(&self, f: impl FnOnce(&mut Built) -> R) -> R {
        f(self.built.lock().unwrap().as_mut().unwrap())
    }

    fn fail(&self, kind: ErrorKind) {
        self.with(|b| (b.on_error)(kind.into()));
    }
}

impl PartialEq for Fake {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Fake {}

impl Hash for Fake {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl fmt::Debug for Fake {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id)
    }
}

impl fmt::Display for Fake {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id)
    }
}

struct FakeStream(Arc<Mutex<Option<Built>>>, u32);

impl StreamTrait for FakeStream {
    fn play(&self) -> Result<(), cpal::Error> {
        self.0.lock().unwrap().as_mut().unwrap().playing = true;
        Ok(())
    }

    fn pause(&self) -> Result<(), cpal::Error> {
        Ok(())
    }

    fn buffer_size(&self) -> Result<cpal::FrameCount, cpal::Error> {
        Ok(self.1)
    }

    fn now(&self) -> StreamInstant {
        StreamInstant::ZERO
    }
}

impl DeviceTrait for Fake {
    type SupportedInputConfigs = std::vec::IntoIter<SupportedStreamConfigRange>;
    type SupportedOutputConfigs = std::vec::IntoIter<SupportedStreamConfigRange>;
    type Stream = FakeStream;

    fn description(&self) -> Result<DeviceDescription, cpal::Error> {
        Ok(DeviceDescriptionBuilder::new(format!("The {}", self.id)).build())
    }

    fn id(&self) -> Result<DeviceId, cpal::Error> {
        Ok(DeviceId::new(cpal::default_host().id(), self.id))
    }

    fn supported_input_configs(&self) -> Result<Self::SupportedInputConfigs, cpal::Error> {
        Ok(self.ranges.clone().into_iter())
    }

    fn supported_output_configs(&self) -> Result<Self::SupportedOutputConfigs, cpal::Error> {
        self.supported_input_configs()
    }

    fn default_input_config(&self) -> Result<SupportedStreamConfig, cpal::Error> {
        Err(ErrorKind::UnsupportedOperation.into())
    }

    fn default_output_config(&self) -> Result<SupportedStreamConfig, cpal::Error> {
        Err(ErrorKind::UnsupportedOperation.into())
    }

    fn build_input_stream_raw<D, E>(
        &self,
        config: StreamConfig,
        sample_format: SampleFormat,
        _data_callback: D,
        error_callback: E,
        _timeout: Option<Duration>,
    ) -> Result<Self::Stream, cpal::Error>
    where
        D: FnMut(&Data, &InputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        self.build(config, sample_format, Box::new(error_callback))
    }

    fn build_output_stream_raw<D, E>(
        &self,
        config: StreamConfig,
        sample_format: SampleFormat,
        _data_callback: D,
        error_callback: E,
        _timeout: Option<Duration>,
    ) -> Result<Self::Stream, cpal::Error>
    where
        D: FnMut(&mut Data, &OutputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        self.build(config, sample_format, Box::new(error_callback))
    }
}

#[test]
fn the_nearest_configuration_is_chosen() {
    use SampleFormat::{F32, I16, I32, U8};
    let mono = flow(48_000, Channels::Mono);
    let pick = |ranges: &[SupportedStreamConfigRange], flow| {
        let c = choose(ranges.iter().copied(), flow).unwrap();
        (c.config.channels, c.config.sample_rate, c.sample, c.block)
    };
    // The rate counts more than the channels, and these more than the sample type.
    let ranges = [
        range(1, 44_100, 44_100, F32),
        range(2, 8_000, 96_000, F32),
        range(1, 48_000, 48_000, I16),
        range(1, 48_000, 48_000, I32),
        range(1, 48_000, 48_000, U8),
    ];
    assert_eq!(pick(&ranges, mono), (1, 48_000, I32, 480));
    assert_eq!(
        pick(&ranges, flow(48_000, Channels::Stereo)),
        (2, 48_000, F32, 480)
    );
    assert_eq!(
        pick(&ranges, flow(32_000, Channels::Mono)),
        (2, 32_000, F32, 320)
    );
    // A rate that the device does not have: a usual one, or else the nearest.
    let high = [range(2, 44_100, 192_000, F32)];
    assert_eq!(
        pick(&high, flow(8_000, Channels::Mono)),
        (2, 48_000, F32, 480)
    );
    let odd = [range(2, 96_000, 192_000, F32)];
    assert_eq!(
        pick(&odd, flow(8_000, Channels::Mono)),
        (2, 96_000, F32, 960)
    );
    // Stereo rather than six channels, six rather than eight.
    let many = [range(8, 48_000, 48_000, F32), range(6, 48_000, 48_000, F32)];
    assert_eq!(pick(&many, mono).0, 6);
    let none = choose([range(1, 48_000, 48_000, U8)].into_iter(), mono);
    assert!(matches!(none, Err(Error::UnsupportedFormat(_))));
}

#[test]
fn the_block_is_10_ms_within_the_range_of_the_device() {
    let mono = flow(48_000, Channels::Mono);
    let pick = |buffer| {
        let r = SupportedStreamConfigRange::new(1, 48_000, 48_000, buffer, SampleFormat::F32);
        let c = choose([r].into_iter(), mono).unwrap();
        (c.config.buffer_size, c.block)
    };
    let range = |min, max| SupportedBufferSize::Range { min, max };
    assert_eq!(pick(range(64, 8192)), (BufferSize::Fixed(480), 480));
    assert_eq!(pick(range(1024, 8192)), (BufferSize::Fixed(1024), 1024));
    assert_eq!(pick(range(0, 256)), (BufferSize::Fixed(256), 256));
    assert_eq!(pick(range(0, 0)), (BufferSize::Default, 960));
    assert_eq!(
        pick(SupportedBufferSize::Unknown),
        (BufferSize::Default, 960)
    );
}

#[test]
fn a_sink_and_a_source_open_the_device_and_tell_its_errors() {
    let format = flow(48_000, Channels::Mono);
    let fake = Fake::new("card", &[range(2, 44_100, 48_000, SampleFormat::I16)]);
    let mut out = sink(&fake, format, WAITS).unwrap();
    fake.with(|b| {
        assert!(b.playing);
        assert_eq!((b.config.channels, b.config.sample_rate), (2, 48_000));
        assert_eq!(b.config.buffer_size, BufferSize::Fixed(480));
        assert_eq!(b.sample, SampleFormat::I16);
    });
    assert_eq!(out.format(), format);
    assert_eq!(out.write(&[0.0; 100]), Ok(100));
    assert_eq!(out.finish(), Ok(false));
    fake.fail(ErrorKind::RealtimeDenied);
    fake.fail(ErrorKind::DeviceChanged);
    assert_eq!(out.poll_event(), None);
    fake.fail(ErrorKind::Xrun);
    assert_eq!(out.poll_event(), Some(AudioEvent::Underrun { frames: 1 }));
    fake.fail(ErrorKind::DeviceNotAvailable);
    assert_eq!(out.poll_event(), Some(AudioEvent::DeviceLost));
    assert_eq!(out.write(&[0.0; 4]), Err(Error::DeviceNotFound));

    let mut input = source(&fake, format, WAITS).unwrap();
    assert_eq!(input.format(), format);
    assert_eq!(input.read(&mut [0.0; 4]), Ok(0));
    assert!(!input.is_ended());
    fake.fail(ErrorKind::Xrun);
    assert_eq!(input.poll_event(), Some(AudioEvent::Overrun { frames: 1 }));
    fake.fail(ErrorKind::StreamInvalidated);
    assert_eq!(input.poll_event(), Some(AudioEvent::DeviceLost));
    assert!(input.is_ended());
}

#[test]
fn a_device_that_refuses_the_block_gets_the_choice() {
    let mut fake = Fake::new("card", &[range(1, 48_000, 48_000, SampleFormat::F32)]);
    fake.refuses_fixed = true;
    let format = flow(48_000, Channels::Mono);
    assert!(sink(&fake, format, WAITS).is_ok());
    assert!(source(&fake, format, WAITS).is_ok());
    fake.with(|b| assert_eq!(b.config.buffer_size, BufferSize::Default));
    let none = Fake::new("none", &[]);
    assert!(sink(&none, format, WAITS).is_err());
}

#[test]
fn the_buffer_is_made_for_the_block_that_the_device_takes() {
    let mut fake = Fake::new("card", &[range(1, 48_000, 48_000, SampleFormat::F32)]);
    fake.block = 12_000;
    let format = flow(48_000, Channels::Mono);
    let mut out = sink(&fake, format, WAITS).unwrap();
    assert_eq!(fake.builds.load(Ordering::Relaxed), 2);
    // Two blocks at least.
    assert!(out.write(&vec![0.0; 100_000]).unwrap() >= 24_000);
    assert!(out.latency() >= Duration::from_millis(500));
    fake.with(|b| assert!(b.playing));
    assert!(source(&fake, format, WAITS).is_ok());
    assert_eq!(fake.builds.load(Ordering::Relaxed), 4);
}

#[test]
fn a_device_is_listed_with_its_rates_and_channels() {
    let fake = Fake::new(
        "card",
        &[
            range(1, 8_000, 48_000, SampleFormat::I16),
            range(1, 8_000, 48_000, SampleFormat::F32),
            range(2, 44_100, 44_100, SampleFormat::F32),
        ],
    );
    let i = info(&fake).unwrap();
    let want = [(1, 8_000, 48_000), (2, 44_100, 44_100)].map(|(channels, min_rate, max_rate)| {
        DeviceRange {
            channels,
            min_rate,
            max_rate,
        }
    });
    assert_eq!(
        (i.name.as_str(), i.output),
        ("The card", Some(want.to_vec()))
    );
    assert_eq!(i.input, Some(want.to_vec()));
    assert_eq!(info(&Fake::new("none", &[])).unwrap().output, None);
}

#[test]
fn the_types_go_to_other_threads() {
    fn both<T: Send + Sync>() {}
    both::<crate::Soundcard>();
    both::<crate::DeviceInfo>();
    both::<DeviceRange>();
}

#[test]
fn blocks_of_any_length_are_converted() {
    let format = flow(48_000, Channels::Stereo);
    for channels in [2, 3] {
        let device = DeviceFormat {
            rate: format.rate,
            channels,
            block: 480,
        };
        let config = BufferConfig {
            latency_ms: 200,
            live: false,
        };
        let (mut sink, end) = BufferedSink::new(format, device, config).unwrap();
        let frames = 9_600;
        let input: Vec<f32> = (0..frames)
            .flat_map(|i| [i as f32 / 32_768.0, -(i as f32) / 32_768.0])
            .collect();
        assert_eq!(sink.write(&input), Ok(frames));
        let mut out = vec![7i16; frames * channels];
        render::<i16>(end, channels)(&mut out);

        let (mut source, end) = BufferedSource::new(format, device, config).unwrap();
        capture::<i16>(end, channels)(&out);
        let mut back = vec![0.0; input.len()];
        assert_eq!(source.read(&mut back), Ok(frames));
        for (i, (a, b)) in input.iter().zip(&back).enumerate() {
            assert!((a - b).abs() < 1.1 / 32_768.0, "{channels}, {i}: {a} {b}");
        }
        assert!(channels == 2 || out.chunks(3).all(|f| f[2] == 0));
    }
}

#[test]
fn full_scale_is_held() {
    let format = flow(48_000, Channels::Mono);
    let device = DeviceFormat {
        rate: format.rate,
        channels: 1,
        block: 480,
    };
    let (mut sink, end) = BufferedSink::new(format, device, WAITS).unwrap();
    sink.write(&[3.0, -3.0, f32::NAN].repeat(320)).unwrap();
    let mut out = [1i16; 3];
    render::<i16>(end, 1)(&mut out);
    assert_eq!(out, [i16::MAX, i16::MIN, 0]);
}

#[test]
fn a_device_is_found_by_its_id_or_its_name() {
    let all = || ["a", "b"].map(|id| Fake::new(id, &[])).into_iter();
    let id = Fake::new("b", &[]).id().unwrap().to_string();
    assert_eq!(find(all(), &id).unwrap().id, "b");
    assert_eq!(find(all(), "The a").unwrap().id, "a");
    assert_eq!(find(all(), "c").err(), Some(Error::DeviceNotFound));
}

#[test]
fn errors_keep_their_meaning() {
    for (kind, want) in [
        (ErrorKind::DeviceBusy, Error::DeviceBusy),
        (ErrorKind::DeviceNotAvailable, Error::DeviceNotFound),
        (ErrorKind::HostUnavailable, Error::NoSoundSystem),
        (ErrorKind::PermissionDenied, Error::PermissionDenied),
    ] {
        assert_eq!(error(&kind.into()), want);
    }
}

/// Plays a second of a 440 Hz tone on the default device and records from it.
#[test]
#[cfg_attr(not(feature = "hw-tests"), ignore = "needs a sound card")]
#[cfg_attr(
    feature = "hw-tests",
    ignore = "needs a sound card; run with --ignored"
)]
fn the_sound_card_plays_and_records() {
    use sdrk_audio::Backends;
    let all = Backends::new().with(crate::Soundcard);
    let format = flow(48_000, Channels::Mono);
    let mut mic = all.open_source("system", format, WAITS).unwrap();
    let mut out = all.open_sink("system", format, WAITS).unwrap();
    let tone: Vec<f32> = (0..48_000u16)
        .map(|i| 0.1 * (f32::from(i) * std::f32::consts::TAU * 440.0 / 48_000.0).sin())
        .collect();
    let (mut at, mut heard, mut buf) = (0, 0, [0.0; 480]);
    let start = std::time::Instant::now();
    while at < tone.len() || !out.finish().unwrap() {
        at += out.write(&tone[at..]).unwrap();
        heard += mic.read(&mut buf).unwrap();
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(heard > 24_000, "{heard}");
    assert_eq!(out.poll_event(), None);
}
