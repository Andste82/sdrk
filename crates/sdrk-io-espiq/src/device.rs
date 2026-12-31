//! [`Espiq`]: one open device with the traits of `sdrk-io`.

use crate::profiles::{Profile, Profiles};
use crate::{EspiqRx, EspiqTx, Result};
use espiq::transport::Transport;
use sdrk_io::{
    BandwidthControl, Capabilities, Direction, FullScale, GainControl, Range, Rate, RateControl,
    SampleFormat, Tuner, formats,
};

/// The name of the driver (`Device::driver`).
pub const DRIVER: &str = "espiq";

/// The gain stage of RX: the gain of the receiver.
pub const RX_STAGE: &str = "rf";
/// The gain stage of TX: the level. 0 dB is the full scale at the lowest
/// setting of the output stage; higher levels raise the output stage.
pub const TX_STAGE: &str = "level";

/// The formats with the most bits first, then again without `PACKED10`:
/// every choice of them is a slice.
static FORMATS: [SampleFormat; 5] = [
    formats::CS16,
    formats::PACKED10,
    formats::CS8,
    formats::CS16,
    formats::CS8,
];

fn direction(dir: Direction) -> espiq::Direction {
    match dir {
        Direction::Rx => espiq::Direction::Rx,
        Direction::Tx => espiq::Direction::Tx,
    }
}

fn invalid(text: String) -> crate::Error {
    espiq::Error::InvalidArgument(text).into()
}

fn unsupported(text: String) -> crate::Error {
    espiq::Error::Unsupported(text).into()
}

fn check_channel(ch: u8) -> Result<()> {
    if ch == 0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "an ESPIQ device has one channel per direction, not channel {ch}"
        )))
    }
}

/// The device's range of one direction, as `sdrk-io` describes it.
#[derive(Debug, Default)]
struct Offer {
    profiles: Profiles,
    bands: Vec<Range>,
    stages: Vec<(&'static str, Range)>,
}

impl Offer {
    fn new(c: &espiq::Capabilities, stage: &'static str) -> Result<Offer> {
        let mut all = Vec::new();
        for p in c.profiles.iter().filter(|p| p.is_continuous()) {
            all.push(Profile {
                id: p.id,
                rate: rate(p.rate)?,
                bandwidth: p.bandwidth,
            });
        }
        if all.is_empty() {
            return Ok(Offer::default());
        }
        let bands = c.bands.iter().map(|(lo, hi)| Range {
            min: *lo as f64,
            max: *hi as f64,
            step: 0.0,
        });
        let gain = c.gain.map(|g| Range {
            min: g.min,
            max: g.max,
            step: g.step,
        });
        Ok(Offer {
            profiles: Profiles::new(all),
            bands: bands.collect(),
            stages: gain.map(|g| (stage, g)).into_iter().collect(),
        })
    }
}

fn rate(r: espiq::Rate) -> Result<Rate> {
    Rate::new(u64::from(r.num()), u64::from(r.den()))
        .map_err(|e| espiq::Error::Device(format!("rate {r}: {e}")).into())
}

/// One ESPIQ device: one RX and, where the device has it, one TX channel;
/// one stream at a time.
///
/// Rates, bandwidths, formats, gains and frequency ranges come from what the
/// device offers. A rate or bandwidth picks one of its profiles.
#[derive(Debug)]
pub struct Espiq {
    device: espiq::Device,
    capabilities: Capabilities,
    offers: [Offer; 2],
}

impl Espiq {
    /// Opens the first device on the ports of [`ports`](crate::ports).
    ///
    /// # Errors
    /// `NotFound` if no device answers, `Busy` if the only ones are in use.
    pub fn find() -> Result<Espiq> {
        Espiq::new(espiq::Device::find()?)
    }

    /// Opens the device at a port: `usb:` and the serial number of a device
    /// on USB bulk, or the path of a serial port (Linux), also of one that
    /// [`ports`](crate::ports) does not name.
    ///
    /// # Errors
    /// `Unsupported` for a serial port on other platforms and for USB bulk
    /// without the feature `usb`; the errors of the port and the device.
    pub fn open(path: &str) -> Result<Espiq> {
        Espiq::new(espiq::Device::open(path)?)
    }

    /// The same with a line rate the user fixed for a UART (ignored on USB).
    ///
    /// # Errors
    /// As [`Espiq::open`]; `InvalidArgument` if the line, the port or the
    /// device cannot do the rate.
    pub fn open_at(path: &str, baud: Option<u32>) -> Result<Espiq> {
        Espiq::new(espiq::Device::open_at(path, baud)?)
    }

    /// Connects to the device behind `transport`; `port` names it for
    /// display.
    ///
    /// # Errors
    /// `Timeout` if the device does not answer, `Unsupported` for another
    /// major version of the protocol, the errors of the transport.
    pub fn with_transport(transport: Box<dyn Transport>, port: &str) -> Result<Espiq> {
        Espiq::new(espiq::Device::with_transport(transport, port)?)
    }

    /// Takes a device that is open.
    ///
    /// # Errors
    /// `Device` for a rate that is none.
    pub fn new(device: espiq::Device) -> Result<Espiq> {
        let rx = device.capabilities(espiq::Direction::Rx);
        let tx = device.capabilities(espiq::Direction::Tx);
        let offers = [Offer::new(rx, RX_STAGE)?, Offer::new(tx, TX_STAGE)?];
        let [r, t] = &offers;
        let capabilities = Capabilities {
            rx_channels: u8::from(!r.profiles.is_empty()),
            tx_channels: u8::from(!t.profiles.is_empty()),
            full_duplex: false,
            formats: used_formats([rx, tx]),
            hw_timestamps: false,
            timed_commands: false,
        };
        Ok(Espiq {
            device,
            capabilities,
            offers,
        })
    }

    /// The device, with all that `sdrk-io` does not have: snapshots, loops,
    /// every format, the frequency correction.
    pub fn device(&mut self) -> &mut espiq::Device {
        &mut self.device
    }

    /// What the device says about itself.
    pub fn info(&self) -> &espiq::DeviceInfo {
        self.device.info()
    }

    /// The direction whose stream runs.
    pub fn running(&self) -> Option<Direction> {
        self.device.running().map(|d| match d {
            espiq::Direction::Rx => Direction::Rx,
            espiq::Direction::Tx => Direction::Tx,
        })
    }

    fn offer(&self, dir: Direction) -> &Offer {
        let [rx, tx] = &self.offers;
        match dir {
            Direction::Rx => rx,
            Direction::Tx => tx,
        }
    }

    /// The same, if the direction exists.
    fn usable(&self, dir: Direction, ch: u8) -> Result<&Offer> {
        check_channel(ch)?;
        Some(self.offer(dir))
            .filter(|o| !o.profiles.is_empty())
            .ok_or_else(|| unsupported(format!("the device has no {} channel", direction(dir))))
    }

    fn settings(&self, dir: Direction) -> espiq::Settings {
        self.device.settings(direction(dir))
    }

    /// The profile in use, unless it is one of [`Espiq::device`] for a
    /// snapshot or a loop.
    fn profile(&self, dir: Direction) -> Option<Profile> {
        self.offer(dir).profiles.get(self.settings(dir).profile)
    }

    fn select(&mut self, dir: Direction, p: Profile) -> Result<()> {
        if self.settings(dir).profile != p.id {
            self.device.set_profile(direction(dir), p.id, None)?;
        }
        Ok(())
    }

    /// The format of a stream, with the full scale of the device.
    fn format(&self, dir: Direction) -> SampleFormat {
        let format = self.settings(dir).format;
        let base = sample_format(format);
        let scale = self.device.capabilities(direction(dir)).full_scale(format);
        u32::try_from(scale)
            .ok()
            .and_then(|fs| base.with_full_scale(FullScale::Explicit(fs)).ok())
            .unwrap_or(base)
    }

    /// Starts the RX stream with the current settings.
    ///
    /// # Errors
    /// `InvalidState` if a stream runs, the error of the device.
    pub fn start_rx(&mut self) -> Result<EspiqRx> {
        self.usable(Direction::Rx, 0)?;
        let inner = self.device.start_rx()?;
        Ok(EspiqRx {
            format: self.format(Direction::Rx),
            rate: rate(inner.rate())?,
            inner,
        })
    }

    /// Starts the TX stream with the current settings. The transmitter
    /// switches on with the first samples written, not before.
    ///
    /// # Errors
    /// `InvalidState` if a stream runs, `Unsupported` if the device cannot
    /// transmit.
    pub fn start_tx(&mut self) -> Result<EspiqTx> {
        self.usable(Direction::Tx, 0)?;
        let inner = self.device.start_tx()?;
        Ok(EspiqTx {
            format: self.format(Direction::Tx),
            rate: rate(inner.rate())?,
            inner,
        })
    }

    /// Stops the stream that runs.
    ///
    /// # Errors
    /// The error of a failed connection.
    pub fn stop(&mut self) -> Result<()> {
        Ok(self.device.stop()?)
    }
}

fn sample_format(format: espiq::Format) -> SampleFormat {
    match format {
        espiq::Format::Ci16 => formats::CS16,
        espiq::Format::Ci8 => formats::CS8,
        espiq::Format::Ci10 => formats::PACKED10,
    }
}

/// The formats the streams can have: of every continuous profile the one
/// with the most bits.
fn used_formats(directions: [&espiq::Capabilities; 2]) -> &'static [SampleFormat] {
    let used = |f| {
        let mut all = directions.iter().flat_map(|c| &c.profiles);
        all.any(|p| p.is_continuous() && p.formats().next() == Some(f))
    };
    let range = match (
        used(espiq::Format::Ci16),
        used(espiq::Format::Ci10),
        used(espiq::Format::Ci8),
    ) {
        (true, true, true) => 0..3,
        (true, true, false) => 0..2,
        (true, false, true) => 3..5,
        (true, false, false) => 0..1,
        (false, true, true) => 1..3,
        (false, true, false) => 1..2,
        (false, false, true) => 2..3,
        (false, false, false) => 0..0,
    };
    FORMATS.get(range).unwrap_or_default()
}

impl sdrk_io::Device for Espiq {
    type Error = crate::Error;

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn driver(&self) -> &str {
        DRIVER
    }

    fn serial(&self) -> Option<&str> {
        Some(self.info().serial.as_str()).filter(|s| !s.is_empty())
    }
}

impl Tuner for Espiq {
    type Error = crate::Error;

    fn set_frequency(&mut self, dir: Direction, ch: u8, hz: f64) -> Result<f64> {
        self.usable(dir, ch)?;
        if !hz.is_finite() || hz < 0.0 {
            return Err(invalid(format!("{hz} Hz is not a frequency")));
        }
        let set = self.device.set_frequency(direction(dir), hz.round() as u64);
        Ok(set? as f64)
    }

    fn frequency(&self, dir: Direction, ch: u8) -> Result<f64> {
        self.usable(dir, ch)?;
        Ok(self.settings(dir).frequency as f64)
    }

    fn frequency_ranges(&self, dir: Direction, ch: u8) -> &[Range] {
        if ch == 0 { &self.offer(dir).bands } else { &[] }
    }
}

impl RateControl for Espiq {
    type Error = crate::Error;

    fn set_sample_rate(&mut self, dir: Direction, ch: u8, rate: Rate) -> Result<Rate> {
        let profiles = &self.usable(dir, ch)?.profiles;
        let p = profiles.with_rate(self.profile(dir), rate.as_f64())?;
        self.select(dir, p)?;
        Ok(p.rate)
    }

    fn sample_rates(&self, dir: Direction, ch: u8) -> &[Range] {
        if ch == 0 {
            self.offer(dir).profiles.rates()
        } else {
            &[]
        }
    }
}

impl BandwidthControl for Espiq {
    type Error = crate::Error;

    fn set_bandwidth(&mut self, dir: Direction, ch: u8, hz: f64) -> Result<f64> {
        let profiles = &self.usable(dir, ch)?.profiles;
        let current = self
            .profile(dir)
            .ok_or_else(|| invalid("set a sample rate first".to_owned()))?;
        let p = profiles.with_bandwidth(current, hz)?;
        self.select(dir, p)?;
        Ok(f64::from(p.bandwidth))
    }

    fn bandwidths(&self, dir: Direction, ch: u8) -> &[Range] {
        if ch == 0 {
            let id = self.settings(dir).profile;
            self.offer(dir).profiles.bandwidths(id)
        } else {
            &[]
        }
    }
}

impl GainControl for Espiq {
    type Error = crate::Error;

    fn gain_stages(&self, dir: Direction, ch: u8) -> &[(&'static str, Range)] {
        if ch == 0 {
            &self.offer(dir).stages
        } else {
            &[]
        }
    }

    fn set_gain(&mut self, dir: Direction, ch: u8, stage: Option<&str>, db: f64) -> Result<f64> {
        let Some((own, range)) = self.usable(dir, ch)?.stages.first().copied() else {
            return Err(unsupported("the device has no gain".to_owned()));
        };
        if stage.is_some_and(|s| s != own) {
            return Err(invalid(format!("the only gain stage is {own}")));
        }
        if !db.is_finite() || db < range.min || db > range.max {
            return Err(invalid(format!(
                "{db} dB is outside {} to {} dB",
                range.min, range.max
            )));
        }
        Ok(self.device.set_gain(direction(dir), db)?)
    }

    fn set_agc(&mut self, dir: Direction, ch: u8, on: bool) -> Result<()> {
        self.usable(dir, ch)?;
        let gain = self.device.capabilities(direction(dir)).gain;
        if !gain.is_some_and(|g| g.agc) {
            return if on {
                Err(unsupported("the device has no automatic gain".to_owned()))
            } else {
                Ok(())
            };
        }
        let change = espiq::Change {
            agc: Some(on),
            ..espiq::Change::default()
        };
        self.device.set(direction(dir), &change)?;
        Ok(())
    }
}
