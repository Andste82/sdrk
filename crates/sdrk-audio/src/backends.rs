//! Sources and sinks by name.

use std::boxed::Box;
use std::vec::Vec;

use crate::audio::{AudioFormat, AudioSink, AudioSource};
use crate::buffered::BufferConfig;
use crate::error::{Error, Result};

/// Opens the sources and sinks of one kind, such as the sound of the system.
pub trait Backend {
    /// The name before the colon, such as `system`.
    fn name(&self) -> &'static str;

    /// Opens a sink. `target` is the part of the name behind the colon, empty without one.
    ///
    /// # Errors
    /// An error of the backend.
    fn open_sink(
        &self,
        target: &str,
        format: AudioFormat,
        config: BufferConfig,
    ) -> Result<Box<dyn AudioSink + Send>>;

    /// Opens a source, as [`open_sink`](Self::open_sink).
    ///
    /// # Errors
    /// An error of the backend.
    fn open_source(
        &self,
        target: &str,
        format: AudioFormat,
        config: BufferConfig,
    ) -> Result<Box<dyn AudioSource + Send>>;
}

/// The backends that an application was built with.
///
/// ```
/// use sdrk_audio::{AudioFormat, Backends, BufferConfig, Channels, Error};
/// use sdrk_io::Rate;
///
/// let backends = Backends::new();
/// let format = AudioFormat { rate: Rate::hz(48_000)?, channels: Channels::Mono };
/// let sink = backends.open_sink("system", format, BufferConfig::default());
/// assert!(matches!(sink, Err(Error::UnknownName)));
/// assert_eq!(backends.names().count(), 0);
/// # Ok::<(), sdrk_io::Error>(())
/// ```
#[derive(Default)]
pub struct Backends {
    all: Vec<Box<dyn Backend + Send + Sync>>,
}

impl core::fmt::Debug for Backends {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.names()).finish()
    }
}

impl Backends {
    /// No backend.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a backend.
    #[must_use]
    pub fn with(mut self, backend: impl Backend + Send + Sync + 'static) -> Self {
        self.all.push(Box::new(backend));
        self
    }

    /// The names of the backends, for a message about an unknown one.
    pub fn names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.all.iter().map(|b| b.name())
    }

    fn find<'a>(&self, name: &'a str) -> Result<(&(dyn Backend + Send + Sync), &'a str)> {
        let (kind, target) = name.split_once(':').unwrap_or((name, ""));
        let backend = self.all.iter().find(|b| b.name() == kind);
        Ok((backend.ok_or(Error::UnknownName)?.as_ref(), target))
    }

    /// Opens the sink `name`: `<backend>` or `<backend>:<target>`.
    ///
    /// # Errors
    /// `UnknownName`; an error of the backend.
    pub fn open_sink(
        &self,
        name: &str,
        format: AudioFormat,
        config: BufferConfig,
    ) -> Result<Box<dyn AudioSink + Send>> {
        let (backend, target) = self.find(name)?;
        backend.open_sink(target, format, config)
    }

    /// Opens the source `name`, as [`open_sink`](Self::open_sink).
    ///
    /// # Errors
    /// `UnknownName`; an error of the backend.
    pub fn open_source(
        &self,
        name: &str,
        format: AudioFormat,
        config: BufferConfig,
    ) -> Result<Box<dyn AudioSource + Send>> {
        let (backend, target) = self.find(name)?;
        backend.open_source(target, format, config)
    }
}
