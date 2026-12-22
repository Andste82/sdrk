# sdrk-io-hackrf

The SDRk driver for the HackRF One: half duplex, one channel `rx0` and one `tx0` in the native format `cs8`, speaking the USB protocol of the HackRF firmware directly over `nusb` (no libhackrf, no libusb). `HackRf` implements the device traits of `sdrk-io`. On Linux the user needs access to the board (a udev rule); on Windows the board needs the `WinUSB` driver (Zadig).

The driver speaks the vendor requests of the firmware itself instead of using the crate `hackrf-nusb`, which hands out normalised `Complex32` samples only, takes whole-hertz rates only, always sets the baseband filter to the rate and has neither the clock output nor the underrun counter of the firmware; switch when it offers these. The driver keeps the values of each channel and puts them on the hardware when the stream of the channel starts and at once while it runs; it switches the transmitter off when it is opened, stopped and dropped, switches to transmit only with the first samples written and switches the RF amplifier only through its own gain stage `amp` (the gain without a stage leaves it off). The TX stream reports each underrun of the firmware with `UNDERRUN` and a played-out burst with `BURST_END` from `poll_status`. Own methods: `set_bias_tee`, `set_clkout`, `tx_off`, `set_overall_db`.

Feature `hw-tests`: the tests that need a board on the bus (also `#[ignore]`d).

```rust,no_run
use sdrk_io::{Direction, RxStream, Tuner};
use sdrk_io_hackrf::{Driver, HackRf, StreamOptions, UsbDriver};

let Some(info) = UsbDriver.list()?.into_iter().next() else { return Ok(()) };
let mut sdr = HackRf::open(&UsbDriver, &info, StreamOptions::default())?;
sdr.set_frequency(Direction::Rx, 0, 433.92e6)?;
let mut rx = sdr.start_rx()?;
let mut buf = vec![0u8; 16384];
let (n, meta) = rx.read(&mut buf)?;
println!("{n} bytes from sample {}", meta.start.0);
sdr.stop()?;
# Ok::<(), sdrk_io_hackrf::DriverError>(())
```
