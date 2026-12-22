# sdrk-io-rtlsdr

The SDRk driver for RTL-SDR dongles (RTL2832U with an R820T, R820T2 or R828D tuner): receive only, one channel `rx0` in the native format `cu8`, over the pure-Rust USB driver `rtl-sdr-rs` (no C library, no libusb). `RtlSdr` implements the device traits of `sdrk-io`. On Linux the user needs access to the dongle (a udev rule); on Windows the dongle needs the `WinUSB` driver (Zadig).

`rtl-sdr-rs` (0.4.3, over `nusb`) is MPL-2.0, used unmodified: `deny.toml` allows MPL-2.0 for this crate alone, and users only have to keep its files available under MPL-2.0. A setter works while the stream runs: the reading pauses, and the next block carries `GAP_BEFORE`. The driver detaches the kernel DVB driver `dvb_usb_rtl28xxu` itself when it opens a dongle, as librtlsdr does. Own methods: `set_ppm`, `set_bias_tee`, `set_direct_sampling`.

Feature `hw-tests`: the tests that need a dongle on the bus (also `#[ignore]`d).

```rust,no_run
use sdrk_io::{Direction, RxStream, Tuner};
use sdrk_io_rtlsdr::{Driver, RtlSdr, StreamOptions, UsbDriver};

let Some(info) = UsbDriver.list()?.into_iter().next() else { return Ok(()) };
let mut sdr = RtlSdr::open(&UsbDriver, &info, true, StreamOptions::default())?;
sdr.set_frequency(Direction::Rx, 0, 100.0e6)?;
let mut rx = sdr.start_rx()?;
let mut buf = vec![0u8; 16384];
let (n, meta) = rx.read(&mut buf)?;
println!("{n} bytes from sample {}", meta.start.0);
# Ok::<(), sdrk_io_rtlsdr::DriverError>(())
```
