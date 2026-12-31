# sdrk-io-espiq

ESP32 boards with the [ESPIQ](https://github.com/Andste82/espiq) firmware in SDRk: receive and transmit through the device traits of `sdrk-io`. The driver itself is the crate `espiq` of the ESPIQ repository; this crate translates its types. `Espiq` implements `Device`, `Tuner`, `RateControl`, `BandwidthControl` and `GainControl`; `start_rx` gives an `EspiqRx`, `start_tx` an `EspiqTx`.

`ports` lists the ports, `Espiq::find` opens the first device, `Espiq::open` the one at a port: `usb:<serial number>` for High-Speed USB (feature `usb`, on by default; on Linux a udev rule for the vendor id `303a` gives the user access, on Windows the device needs the `WinUSB` driver) or the path of a serial port (Linux on `x86_64` and `aarch64`), the USB port of the chip or a UART behind a USB bridge. `Espiq::open_at` fixes the rate of a UART.

Everything about the device comes from what it reports: rates, bandwidths, formats, gains and frequency ranges. A rate or a bandwidth picks one of its continuous profiles. The samples come in the format of the profile with the most bits: `cs16`, else `PACKED10` (2 samples in 5 bytes), else `cs8`; with `PACKED10` reads and writes take whole groups of 2 samples. Only one stream runs at a time.

Transmitting: the gain stage `level` is 0 dB at the full scale and the lowest setting of the output stage. The transmitter switches on with the first samples written. A transmission ends with a write that carries `BURST_END` (`poll_status` reports `BURST_END` once the burst has played), or by itself once the writer has been silent for 50 ms and the samples have played. Underruns come out of `poll_status` as `UNDERRUN`; timed bursts (`tx_time_ns`) are `Unsupported`.

What `sdrk-io` does not have is at `Espiq::device`: snapshots and loops at rates above that of the link, every profile and format, the frequency correction, the log.

Feature `hw-tests`: the tests that need a device (also `#[ignore]`d), at the port `ESPIQ_PORT` or else the first one found. The TX tests transmit only with `ESPIQ_TX_HZ` (a frequency the device offers) and `ESPIQ_TX_DB` (the level) set.

```rust,no_run
use sdrk_io::{Direction, RateControl, RxStream, Tuner};
use sdrk_io_espiq::Espiq;

let mut sdr = Espiq::find()?;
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
