# sdrk-io-espiq

The SDRk driver for ESP32 boards with the ESPIQ firmware: receive and transmit through the device traits of `sdrk-io`, over the ESPIQ protocol 1.0 on a serial port. `Espiq` implements `Device`, `Tuner`, `RateControl`, `BandwidthControl` and `GainControl`; `start_rx` gives an `EspiqRx`, `start_tx` an `EspiqTx`.

Connections: the USB Serial/JTAG controller of the chip (for example the ESP32-C5, USB id `303a`), or a UART behind a USB bridge (for example the classic ESP32 behind a `CP210x` `10c4:ea60`, a WCH `CH34x` or `CH910x` `1a86`, an FTDI `FT232R` `0403:6001`). `Espiq::find` probes only ports with these USB ids; any other port works when it is named (`Espiq::open`). On a UART the driver finds the device at 921 600 baud or at the rate an earlier program left, then raises the line with `LINK_BAUD` to the best of 3 M, 2 M and 921 600 baud that bridge, line and device can do and checks it with long `PING`s; a rate the bridge cannot do falls back to the next. `Espiq::open_at` fixes the rate. When the port closes, the device goes back to 921 600 baud, where the next program looks for it; after a program that ended without closing it (a crash, Ctrl-C without a handler) or a failed connection it stays at its rate until this driver opens it again or it is reset (at a rate other than 3 M and 2 M only `Espiq::open_at` with that rate finds it). A `CP2102` does 921 600 baud at most. DTR and RTS stay equal, so that the board is not held in reset; an FTDI bridge is set to low latency. Serial ports work on Linux (`x86_64` and `aarch64`); on other platforms the crate builds and opening a port returns `Unsupported`.

Everything about the device comes from what it reports when it is opened: rates, bandwidths, formats, gains and frequency ranges. The driver holds no table of boards. A rate picks one of the device's profiles; the profiles are never visible. Only one stream runs at a time.

Transmitting: the transmitter switches on with the first samples written, never when the device is opened. A transmission ends with a write that carries `BURST_END` (`poll_status` reports `BURST_END` once the burst has played), or by itself once the writer has been silent for 50 ms and the samples have played; the next write starts a new one. Stopping or dropping the stream sends `STOP`. Underruns of the device come out of `poll_status` as `UNDERRUN`; timed bursts (`tx_time_ns`) are `Unsupported`.

A stream that sends no report for 1 s is asked with a `PING`: if the device does not answer, the connection fails with `Disconnected`; if it answers, the stream fails with `Device` ("the stream was lost"), for example after the board reset.

Feature `hw-tests`: the tests that need a device on a serial port (also `#[ignore]`d). The TX tests transmit only with `ESPIQ_TX_HZ` (a frequency in the 2.4 GHz band) and `ESPIQ_TX_DB` (the digital level) set.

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
