# sdrk-audio-soundcard

The sound devices of the system for `sdrk-audio`: ALSA on Linux, WASAPI on Windows, both through `cpal`. Building on Linux needs the ALSA headers (Debian and Ubuntu: `libasound2-dev`).

`Soundcard` is the backend `system`:

- `system` is the default device of the system.
- `system:<device>` is the device with this id or this name; `devices()` lists both.

The sample rate, the channels and the sample type of the device are chosen here, as near to the flow as the device has them. The flow keeps its own format, and `sdrk-audio` converts. The device is asked for blocks of 10 ms.

```rust,no_run
use sdrk_audio::{AudioFormat, Backends, BufferConfig, Channels};
use sdrk_audio_soundcard::Soundcard;
use sdrk_io::Rate;

let backends = Backends::new().with(Soundcard);
let format = AudioFormat { rate: Rate::hz(48_000)?, channels: Channels::Mono };
let mut speakers = backends.open_sink("system", format, BufferConfig::default())?;
speakers.write(&[0.0; 480])?;
# Ok::<(), Box<dyn std::error::Error>>(())
```
