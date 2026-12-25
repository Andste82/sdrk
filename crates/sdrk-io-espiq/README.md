# sdrk-io-espiq

The SDRk driver for ESP32 boards with the ESPIQ firmware: receive through the device traits of `sdrk-io`, over the ESPIQ protocol 1.0 on a serial port. `Espiq` implements `Device`, `Tuner`, `RateControl`, `BandwidthControl` and `GainControl`; `start_rx` gives an `EspiqRx`.

Connections: the USB Serial/JTAG controller of the chip (for example the ESP32-C5, USB id `303a`). Serial ports work on Linux (`x86_64` and `aarch64`); on other platforms the crate builds and opening a port returns `Unsupported`.

Everything about the device comes from what it reports when it is opened: rates, bandwidths, formats, gains and frequency ranges. The driver holds no table of boards. A rate picks one of the device's profiles; the profiles are never visible. Only one stream runs at a time.

Feature `hw-tests`: the tests that need a device on a serial port (also `#[ignore]`d).

```rust,no_run
use sdrk_io::{Direction, RateControl, RxStream, Tuner};
use sdrk_io_espiq::Espiq;

let mut sdr = Espiq::find()?;
// What the device offers, for example 78125 S/s and more.
for r in sdr.sample_rates(Direction::Rx, 0) {
    println!("{} S/s", r.min);
}
sdr.set_frequency(Direction::Rx, 0, 2.44e9)?;
let mut rx = sdr.start_rx()?;
let mut buf = vec![0u8; 16384];
let (n, meta) = rx.read(&mut buf)?;
println!("{n} bytes of {:?} from sample {}", rx.format(), meta.start.0);
# Ok::<(), sdrk_io_espiq::Error>(())
```

## Licence

`MIT OR Apache-2.0`. Parts are ported from libespiq, the host library of ESPIQ, by its author, who releases them under the licence of SDRk. The test vectors in `tests/vectors` are those of ESPIQ, in the public domain under CC0 1.0 (`tests/vectors/LICENSE`).
