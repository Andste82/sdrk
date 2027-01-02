#![doc = include_str!("../README.md")]
#![no_std]
#![forbid(unsafe_code)]

pub use sdrk_kernels::*;

pub use sdrk_io as io;

#[cfg(feature = "blocks")]
pub use sdrk_blocks as blocks;
#[cfg(feature = "blocks")]
pub use sdrk_proto as proto;

#[cfg(feature = "pipeline")]
pub use sdrk_pipeline as pipeline;

#[cfg(feature = "audio")]
pub use sdrk_audio as audio;
#[cfg(feature = "soundcard")]
pub use sdrk_audio_soundcard as audio_soundcard;
#[cfg(feature = "espiq")]
pub use sdrk_io_espiq as io_espiq;
#[cfg(feature = "files")]
pub use sdrk_io_files as io_files;
#[cfg(feature = "hackrf")]
pub use sdrk_io_hackrf as io_hackrf;
#[cfg(feature = "rtlsdr")]
pub use sdrk_io_rtlsdr as io_rtlsdr;

#[cfg(feature = "virtual")]
pub use sdrk_io_virtual as io_virtual;
#[cfg(feature = "testkit")]
pub use sdrk_testkit as testkit;
