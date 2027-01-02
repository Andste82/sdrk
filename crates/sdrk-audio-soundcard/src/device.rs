//! The devices of the system.

use cpal::SupportedStreamConfigRange;
use cpal::traits::{DeviceTrait, HostTrait};
use sdrk_audio::{AudioFormat, AudioSink, AudioSource, Backend, BufferConfig, Error, Result};

use crate::open::{error, sink, source};

/// A sound device of the system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// What `system:<id>` takes, such as `alsa:hw:CARD=0,DEV=0`; `alsa:hw:0,0` is the same.
    pub id: String,
    /// The name for a person; two devices may have the same.
    pub name: String,
    /// How it plays; `None` if it does not. Empty: it cannot be asked now, for example because
    /// another program uses it.
    pub output: Option<Vec<DeviceRange>>,
    /// How it records, as `output`.
    pub input: Option<Vec<DeviceRange>>,
}

/// Rates that a device has with a number of channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceRange {
    /// Samples per frame.
    pub channels: u16,
    /// The lowest rate in Hz.
    pub min_rate: u32,
    /// The highest rate in Hz.
    pub max_rate: u32,
}

/// The ranges without repetition: a device gives one for each sample type.
fn ranges(all: impl Iterator<Item = SupportedStreamConfigRange>) -> Vec<DeviceRange> {
    let mut out = Vec::new();
    for r in all {
        let range = DeviceRange {
            channels: r.channels(),
            min_rate: r.min_sample_rate(),
            max_rate: r.max_sample_rate(),
        };
        if !out.contains(&range) {
            out.push(range);
        }
    }
    out
}

pub(crate) fn info(device: &impl DeviceTrait) -> Option<DeviceInfo> {
    let id = device.id().ok()?.to_string();
    let name = (device.description()).map_or_else(|_| id.clone(), |d| d.name().to_string());
    Some(DeviceInfo {
        id,
        name,
        output: (device.supports_output())
            .then(|| (device.supported_output_configs()).map_or_else(|_| Vec::new(), ranges)),
        input: (device.supports_input())
            .then(|| (device.supported_input_configs()).map_or_else(|_| Vec::new(), ranges)),
    })
}

/// The sound devices of the system; those that cannot be asked are left out.
///
/// ```no_run
/// for d in sdrk_audio_soundcard::devices()? {
///     println!("system:{}  {}", d.id, d.name);
/// }
/// # Ok::<(), sdrk_audio::Error>(())
/// ```
///
/// # Errors
/// `NoSoundSystem`; `Device` if the system cannot list them.
pub fn devices() -> Result<Vec<DeviceInfo>> {
    let all = cpal::default_host().devices().map_err(|e| error(&e))?;
    Ok(all.filter_map(|d| info(&d)).collect())
}

/// The device that the host knows by the id `target`; it may be written in another way than in
/// the list.
fn by_id(host: &cpal::Host, target: &str) -> Option<cpal::Device> {
    host.device_by_id(&target.parse().ok()?)
}

/// The device with the id or else the first with the name `target`.
pub(crate) fn find<D: DeviceTrait>(devices: impl Iterator<Item = D>, target: &str) -> Result<D> {
    let mut named = None;
    for device in devices {
        if device.id().is_ok_and(|id| id.to_string() == target) {
            return Ok(device);
        }
        if named.is_none() && device.description().is_ok_and(|d| d.name() == target) {
            named = Some(device);
        }
    }
    named.ok_or(Error::DeviceNotFound)
}

/// The backend `system`: the sound devices of the system.
#[derive(Debug, Clone, Copy, Default)]
pub struct Soundcard;

impl Backend for Soundcard {
    fn name(&self) -> &'static str {
        "system"
    }

    fn open_sink(
        &self,
        target: &str,
        format: AudioFormat,
        config: BufferConfig,
    ) -> Result<Box<dyn AudioSink + Send>> {
        let host = cpal::default_host();
        let device = if target.is_empty() {
            host.default_output_device().ok_or(Error::DeviceNotFound)?
        } else if let Some(device) = by_id(&host, target) {
            device
        } else {
            find(host.output_devices().map_err(|e| error(&e))?, target)?
        };
        sink(&device, format, config)
    }

    fn open_source(
        &self,
        target: &str,
        format: AudioFormat,
        config: BufferConfig,
    ) -> Result<Box<dyn AudioSource + Send>> {
        let host = cpal::default_host();
        let device = if target.is_empty() {
            host.default_input_device().ok_or(Error::DeviceNotFound)?
        } else if let Some(device) = by_id(&host, target) {
            device
        } else {
            find(host.input_devices().map_err(|e| error(&e))?, target)?
        };
        source(&device, format, config)
    }
}
