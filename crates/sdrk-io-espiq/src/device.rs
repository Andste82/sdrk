//! [`Espiq`]: one open device with the traits of `sdrk-io`.

use crate::caps::{Info, Profile, Settings, StreamCaps, take_settings};
use crate::connection::Connection;
use crate::rx::{EspiqRx, RxRun};
use crate::transport::Transport;
use crate::transport::serial::{self, SerialPort};
use crate::tx::{EspiqTx, TxRun};
use crate::wire::{self, key, op, put_item};
use crate::{Error, Result};
use sdrk_io::{
    BandwidthControl, Capabilities, Direction, GainControl, Range, Rate, RateControl, SampleFormat,
    Tuner, formats,
};
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

/// The name of the driver (`Device::driver`).
pub const DRIVER: &str = "espiq";

/// The gain stage of RX: the gain of the receiver.
pub const RX_STAGE: &str = "rf";
/// The gain stage of TX: the digital level, 0 dB is the full scale.
pub const TX_STAGE: &str = "digital";

static BOTH: [SampleFormat; 2] = [formats::CS16, formats::CS8];
static CS16_ONLY: [SampleFormat; 1] = [formats::CS16];
static CS8_ONLY: [SampleFormat; 1] = [formats::CS8];

/// What the device says about itself, for display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// The version of the protocol, major and minor.
    pub protocol: (u8, u8),
    /// `esp_chip_model_t` of ESP-IDF and the revision (major × 100 + minor).
    pub chip: Option<(u16, u16)>,
    /// The version of the firmware.
    pub firmware: String,
    /// Unique for every device.
    pub serial: String,
    /// The port, as it was opened.
    pub port: String,
    /// The rate of a UART, in baud; `None` on the chip's own USB port.
    pub line_rate: Option<u32>,
}

fn random() -> u64 {
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64),
    );
    h.finish()
}

fn sid(dir: Direction) -> u8 {
    match dir {
        Direction::Rx => 0,
        Direction::Tx => 1,
    }
}

fn name(dir: Direction) -> &'static str {
    match dir {
        Direction::Rx => "rx",
        Direction::Tx => "tx",
    }
}

fn check_channel(ch: u8) -> Result<()> {
    if ch == 0 {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "an ESPIQ device has one channel per direction, not channel {ch}"
        )))
    }
}

/// Ends the stream of `generation`: `STOP`, then the I/O thread gives the
/// transport back.
pub(crate) fn end_stream(conn: &Arc<Connection>, generation: u64) {
    {
        let mut st = conn.state();
        if st.generation != generation || (st.rx.is_none() && st.tx.is_none()) {
            return;
        }
        if let Some(tx) = &mut st.tx {
            tx.closed = true;
        }
    }
    // A device that does not answer has failed the connection already.
    drop(conn.ok(op::STOP, &[], "STOP"));
    conn.join();
    let mut st = conn.state();
    if st.generation == generation {
        st.rx = None;
        st.tx = None;
    }
    drop(st);
    conn.cond.notify_all();
}

/// One ESPIQ device: one RX and, where the device has it, one TX channel;
/// one stream at a time.
///
/// Rates, bandwidths, formats, gains and frequency ranges come from what the
/// device offers. A rate or bandwidth picks one of its profiles; the
/// profiles themselves are never visible.
pub struct Espiq {
    conn: Arc<Connection>,
    info: Box<Info>,
    device: DeviceInfo,
    capabilities: Capabilities,
    settings: [Settings; 2],
    rates: [Vec<Range>; 2],
    bandwidths: [Vec<Range>; 2],
    bands: [Vec<Range>; 2],
    stages: [Vec<(&'static str, Range)>; 2],
    tag: u32,
}

impl core::fmt::Debug for Espiq {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Espiq")
            .field("device", &self.device)
            .field("settings", &self.settings)
            .finish_non_exhaustive()
    }
}

impl Espiq {
    /// Opens the first device on the ports of [`serial::ports`].
    ///
    /// # Errors
    /// `NotFound` if no device answers, `Busy` if the only ones are in use.
    pub fn find() -> Result<Espiq> {
        let mut busy = None;
        for port in serial::ports() {
            match Espiq::open(&port.path) {
                Ok(d) => return Ok(d),
                Err(e @ Error::Busy(_)) => busy = Some(e),
                Err(_) => {}
            }
        }
        Err(busy.unwrap_or_else(|| Error::NotFound("no ESPIQ device answered".to_owned())))
    }

    /// Opens the device on a serial port (Linux).
    ///
    /// # Errors
    /// `Unsupported` on other platforms; the errors of the port and of
    /// [`Espiq::with_transport`].
    pub fn open(path: &str) -> Result<Espiq> {
        Espiq::open_at(path, None)
    }

    /// The same with a line rate the user fixed for a UART (ignored on the
    /// chip's own USB port).
    ///
    /// # Errors
    /// As [`Espiq::open`]; `InvalidArgument` if the line, the port or the
    /// device cannot do the rate.
    pub fn open_at(path: &str, baud: Option<u32>) -> Result<Espiq> {
        let port = SerialPort::open_at(path, baud)?;
        Espiq::with_transport(Box::new(port), path)
    }

    /// Connects to the device behind `transport` (2.3): `PING`, `GET_INFO`,
    /// `STOP`, and one `SET` with every setting the driver uses. On a line
    /// with a rate (a UART), first the device is found and the rate raised
    /// with `LINK_BAUD` (2.4). `port` names it for display.
    ///
    /// # Errors
    /// `Timeout` if the device does not answer, `Unsupported` for another
    /// major version of the protocol, the errors of the transport.
    pub fn with_transport(transport: Box<dyn Transport>, port: &str) -> Result<Espiq> {
        let r = random();
        let conn = Arc::new(Connection::new(transport, r as u16));
        conn.link(r)?;
        let info = handshake(&conn, port, r)?;
        let mut d = Espiq::new(conn, info, port, (r >> 32) as u32);
        d.device.line_rate = d.conn.line_rate();
        d.set(&d.initial_settings())?;
        Ok(d)
    }

    fn new(conn: Arc<Connection>, info: Box<Info>, port: &str, tag: u32) -> Espiq {
        let [rx, tx] = &info.streams;
        Espiq {
            conn,
            capabilities: capabilities(&info),
            bands: [bands(rx), bands(tx)],
            stages: [stages(rx, RX_STAGE), stages(tx, TX_STAGE)],
            rates: [rx.rates(), tx.rates()],
            bandwidths: [Vec::new(), Vec::new()],
            device: DeviceInfo {
                protocol: (info.major, info.minor),
                chip: info.chip,
                firmware: info.firmware.clone(),
                serial: info.serial.clone(),
                port: port.to_owned(),
                line_rate: None,
            },
            info,
            settings: [Settings::default(); 2],
            tag,
        }
    }

    /// Every setting the driver uses, from the capabilities: the first
    /// usable profile, its format, the middle of the first band, manual
    /// gain at its default, `FREQ_CORR` 0.
    fn initial_settings(&self) -> Vec<u8> {
        let mut items = Vec::new();
        put_item(
            &mut items,
            key::FREQ_CORR,
            wire::SCOPE_DEVICE,
            &0i32.to_le_bytes(),
        );
        for (sid, s) in (0u8..).zip(&self.info.streams) {
            let Some(p) = s.profiles.first() else {
                continue;
            };
            put_item(&mut items, key::PROFILE, sid, &p.id.to_le_bytes());
            put_item(&mut items, key::FORMAT, sid, &[p.format]);
            if let Some((lo, hi)) = s.bands.first() {
                let mid = lo + (hi - lo) / 2;
                put_item(&mut items, key::FREQ, sid, &mid.to_le_bytes());
            }
            if let Some(g) = s.gain {
                put_item(&mut items, key::GAIN_MODE, sid, &[0]);
                put_item(&mut items, key::GAIN, sid, &g.default.to_le_bytes());
            }
        }
        items
    }

    /// One `SET`; takes the settings of the answer.
    fn set(&mut self, items: &[u8]) -> Result<()> {
        let reply = self.conn.ok(op::SET, items, "SET")?;
        take_settings(&reply, &mut self.settings);
        for (i, s) in self.info.streams.iter().enumerate() {
            if let (Some(p), Some(b)) = (
                s.profile(self.settings.get(i).map_or(0, |s| s.profile)),
                self.bandwidths.get_mut(i),
            ) {
                *b = s.bandwidths(p);
            }
        }
        Ok(())
    }

    /// What the device says about itself.
    pub fn info(&self) -> &DeviceInfo {
        &self.device
    }

    /// The direction whose stream runs.
    pub fn running(&self) -> Option<Direction> {
        let st = self.conn.state();
        if st.rx.as_ref().is_some_and(RxRun::reporting) {
            Some(Direction::Rx)
        } else if st.tx.as_ref().is_some_and(|t| t.error.is_none()) {
            Some(Direction::Tx)
        } else {
            None
        }
    }

    fn caps(&self, dir: Direction) -> Result<&StreamCaps> {
        self.info
            .streams
            .get(usize::from(sid(dir)))
            .filter(|s| s.usable())
            .ok_or_else(|| {
                Error::Unsupported(format!("the device has no usable {} profile", name(dir)))
            })
    }

    fn settings(&self, dir: Direction) -> Settings {
        self.settings
            .get(usize::from(sid(dir)))
            .copied()
            .unwrap_or_default()
    }

    fn profile(&self, dir: Direction) -> Result<Profile> {
        let id = self.settings(dir).profile;
        self.caps(dir)?.profile(id).copied().ok_or_else(|| {
            Error::Device(format!(
                "the device uses profile {id}, which it does not offer"
            ))
        })
    }

    /// Refuses a setting while a stream runs, unless it is `live` for the
    /// direction that runs.
    fn check_idle(&self, dir: Direction, live: bool) -> Result<()> {
        match self.running() {
            Some(r) if !(live && r == dir) => Err(Error::InvalidState(format!(
                "{}0 runs; stop it first",
                name(r)
            ))),
            _ => Ok(()),
        }
    }

    /// Selects a profile of `dir` with `PROFILE` and `FORMAT` in one `SET`.
    fn select(&mut self, dir: Direction, p: Profile) -> Result<Profile> {
        if p.id == self.profile(dir)?.id {
            return Ok(p);
        }
        self.check_idle(dir, false)?;
        let mut items = Vec::new();
        put_item(&mut items, key::PROFILE, sid(dir), &p.id.to_le_bytes());
        put_item(&mut items, key::FORMAT, sid(dir), &[p.format]);
        self.set(&items)?;
        self.profile(dir)
    }

    /// The format and rate of a stream of `dir` with the current settings.
    fn stream_mode(&self, dir: Direction) -> Result<(SampleFormat, Rate)> {
        let p = self.profile(dir)?;
        let format = self.caps(dir)?.sample_format(self.settings(dir).format);
        Ok((format, p.rate()?))
    }

    fn prepare(&mut self) -> Result<u32> {
        if let Some(r) = self.running() {
            return Err(Error::InvalidState(format!(
                "{}0 runs; an ESPIQ device has one stream at a time",
                name(r)
            )));
        }
        // A stream that the device ended (or that failed) is cleaned up.
        let generation = self.conn.state().generation;
        end_stream(&self.conn, generation);
        self.tag = self.tag.wrapping_add(1);
        Ok(self.tag)
    }

    /// Starts the RX stream with the current settings.
    ///
    /// # Errors
    /// `InvalidState` if a stream runs, `Unsupported` without a usable RX
    /// profile, the error of the device.
    pub fn start_rx(&mut self) -> Result<EspiqRx> {
        let (format, rate) = self.stream_mode(Direction::Rx)?;
        let tag = self.prepare()?;
        let bytes = format.bytes_for_samples(1).unwrap_or(4);
        self.conn
            .with_io(|io| io.receiver.set_sample_bytes(bytes))?;
        let generation = {
            let mut st = self.conn.state();
            st.begin();
            st.rx = Some(RxRun::new(tag, rate, bytes));
            st.generation
        };
        let started = self
            .conn
            .ok(op::START, &wire::start_args(0, tag, 0), "START")
            .and_then(|_| self.conn.spawn(&format!("espiq-rx-{}", self.device.serial)));
        if let Err(e) = started {
            self.conn.state().rx = None;
            return Err(e);
        }
        Ok(EspiqRx {
            conn: Arc::clone(&self.conn),
            generation,
            format,
            rate,
        })
    }

    /// Starts the TX stream with the current settings. The transmitter
    /// switches on with the first samples written, not before.
    ///
    /// # Errors
    /// `InvalidState` if a stream runs, `Unsupported` without a usable TX
    /// profile.
    pub fn start_tx(&mut self) -> Result<EspiqTx> {
        let (format, rate) = self.stream_mode(Direction::Tx)?;
        let tag = self.prepare()?;
        let bytes = format.bytes_for_samples(1).unwrap_or(4);
        let checked = self.conn.with_io(|io| io.transport.properties().checked)?;
        let max_payload = usize::from(self.info.max_payload);
        let generation = {
            let mut st = self.conn.state();
            st.begin();
            st.tx = Some(TxRun::new(tag, rate, bytes, max_payload, checked));
            st.generation
        };
        if let Err(e) = self.conn.spawn(&format!("espiq-tx-{}", self.device.serial)) {
            self.conn.state().tx = None;
            return Err(e);
        }
        Ok(EspiqTx {
            conn: Arc::clone(&self.conn),
            generation,
            format,
            rate,
        })
    }

    /// Stops the stream that runs.
    ///
    /// # Errors
    /// The error of a failed connection.
    pub fn stop(&mut self) -> Result<()> {
        let generation = self.conn.state().generation;
        end_stream(&self.conn, generation);
        match &self.conn.state().failed {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }
}

impl Drop for Espiq {
    fn drop(&mut self) {
        let generation = self.conn.state().generation;
        end_stream(&self.conn, generation);
    }
}

/// `PING` with a random token, `GET_INFO`, `STOP` (2.3).
fn handshake(conn: &Connection, port: &str, r: u64) -> Result<Box<Info>> {
    let token = r.to_le_bytes();
    if conn.ok(op::PING, &token, "PING")? != token {
        return Err(Error::Device(format!("{port}: the PING came back changed")));
    }
    let info = Box::new(Info::parse(&conn.ok(op::GET_INFO, &[], "GET_INFO")?));
    if info.major != wire::PROTO_MAJOR {
        return Err(Error::Unsupported(format!(
            "{port}: the device speaks protocol {}.{}, the driver {}.x",
            info.major,
            info.minor,
            wire::PROTO_MAJOR
        )));
    }
    conn.ok(op::STOP, &[], "STOP")?;
    Ok(info)
}

fn capabilities(info: &Info) -> Capabilities {
    let used = |f: u8| {
        info.streams
            .iter()
            .any(|s| s.profiles.iter().any(|p| p.format == f))
    };
    let formats: &'static [SampleFormat] = match (used(crate::caps::CI16), used(crate::caps::CI8)) {
        (true, true) => &BOTH,
        (true, false) => &CS16_ONLY,
        (false, true) => &CS8_ONLY,
        (false, false) => &[],
    };
    Capabilities {
        rx_channels: u8::from(info.streams[0].usable()),
        tx_channels: u8::from(info.streams[1].usable()),
        full_duplex: false,
        formats,
        hw_timestamps: false,
        timed_commands: false,
    }
}

fn bands(s: &StreamCaps) -> Vec<Range> {
    if !s.usable() {
        return Vec::new();
    }
    s.bands
        .iter()
        .map(|(lo, hi)| Range {
            min: *lo as f64,
            max: *hi as f64,
            step: 0.0,
        })
        .collect()
}

fn stages(s: &StreamCaps, stage: &'static str) -> Vec<(&'static str, Range)> {
    match s.gain {
        Some(g) if s.usable() => vec![(
            stage,
            Range {
                min: f64::from(g.min) / 100.0,
                max: f64::from(g.max) / 100.0,
                step: f64::from(g.step.max(0)) / 100.0,
            },
        )],
        _ => Vec::new(),
    }
}

impl sdrk_io::Device for Espiq {
    type Error = Error;

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn driver(&self) -> &str {
        DRIVER
    }

    fn serial(&self) -> Option<&str> {
        Some(self.device.serial.as_str()).filter(|s| !s.is_empty())
    }
}

impl Tuner for Espiq {
    type Error = Error;

    fn set_frequency(&mut self, dir: Direction, ch: u8, hz: f64) -> Result<f64> {
        check_channel(ch)?;
        let caps = self.caps(dir)?;
        if !hz.is_finite() || hz < 0.0 || !caps.tunable(hz.round() as u64) {
            return Err(Error::InvalidArgument(format!(
                "{hz} Hz is outside the bands of {}0",
                name(dir)
            )));
        }
        self.check_idle(dir, dir == Direction::Rx)?;
        let mut items = Vec::new();
        put_item(
            &mut items,
            key::FREQ,
            sid(dir),
            &(hz.round() as u64).to_le_bytes(),
        );
        self.set(&items)?;
        Ok(self.settings(dir).freq as f64)
    }

    fn frequency(&self, dir: Direction, ch: u8) -> Result<f64> {
        check_channel(ch)?;
        self.caps(dir)?;
        Ok(self.settings(dir).freq as f64)
    }

    fn frequency_ranges(&self, dir: Direction, ch: u8) -> &[Range] {
        match self.bands.get(usize::from(sid(dir))) {
            Some(b) if ch == 0 => b,
            _ => &[],
        }
    }
}

impl RateControl for Espiq {
    type Error = Error;

    fn set_sample_rate(&mut self, dir: Direction, ch: u8, rate: Rate) -> Result<Rate> {
        check_channel(ch)?;
        let current = self.profile(dir)?;
        let p = *self.caps(dir)?.choose_rate(Some(&current), rate.as_f64())?;
        self.select(dir, p)?.rate()
    }

    fn sample_rates(&self, dir: Direction, ch: u8) -> &[Range] {
        match self.rates.get(usize::from(sid(dir))) {
            Some(r) if ch == 0 => r,
            _ => &[],
        }
    }
}

impl BandwidthControl for Espiq {
    type Error = Error;

    fn set_bandwidth(&mut self, dir: Direction, ch: u8, hz: f64) -> Result<f64> {
        check_channel(ch)?;
        let current = self.profile(dir)?;
        let p = self.caps(dir)?.choose_bandwidth(&current, hz)?;
        Ok(f64::from(self.select(dir, p)?.bw))
    }

    fn bandwidths(&self, dir: Direction, ch: u8) -> &[Range] {
        match self.bandwidths.get(usize::from(sid(dir))) {
            Some(b) if ch == 0 => b,
            _ => &[],
        }
    }
}

impl GainControl for Espiq {
    type Error = Error;

    fn gain_stages(&self, dir: Direction, ch: u8) -> &[(&'static str, Range)] {
        match self.stages.get(usize::from(sid(dir))) {
            Some(s) if ch == 0 => s,
            _ => &[],
        }
    }

    fn set_gain(&mut self, dir: Direction, ch: u8, stage: Option<&str>, db: f64) -> Result<f64> {
        check_channel(ch)?;
        let Some((own, range)) = self.gain_stages(dir, ch).first().copied() else {
            return Err(Error::Unsupported(format!("{}0 has no gain", name(dir))));
        };
        if stage.is_some_and(|s| s != own) {
            return Err(Error::InvalidArgument(format!(
                "{}0 has the gain stage {own} only",
                name(dir)
            )));
        }
        if !db.is_finite() || db < range.min || db > range.max {
            return Err(Error::InvalidArgument(format!(
                "{db} dB is outside {} to {} dB",
                range.min, range.max
            )));
        }
        self.check_idle(dir, true)?;
        let mut items = Vec::new();
        let cdb = (db * 100.0).round() as i32;
        put_item(&mut items, key::GAIN, sid(dir), &cdb.to_le_bytes());
        self.set(&items)?;
        Ok(f64::from(self.settings(dir).gain) / 100.0)
    }

    fn set_agc(&mut self, dir: Direction, ch: u8, on: bool) -> Result<()> {
        check_channel(ch)?;
        let agc = self.caps(dir)?.gain.is_some_and(|g| g.agc);
        if !agc {
            return if on {
                Err(Error::Unsupported(format!(
                    "{}0 has no automatic gain",
                    name(dir)
                )))
            } else {
                Ok(())
            };
        }
        self.check_idle(dir, true)?;
        let mut items = Vec::new();
        put_item(&mut items, key::GAIN_MODE, sid(dir), &[u8::from(on)]);
        self.set(&items)
    }
}
