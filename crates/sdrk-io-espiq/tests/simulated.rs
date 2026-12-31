//! The traits of `sdrk-io` over a device in memory that speaks the least of
//! the ESPIQ protocol the driver needs.

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use sdrk_io::{
    BandwidthControl, BlockFlags, BlockMeta, Device, Direction, ErrorKind, GainControl, Rate,
    RateControl, RxStream, SdrkError, Tuner, TxStream, formats,
};
use sdrk_io_espiq::espiq::Result;
use sdrk_io_espiq::espiq::transport::{Progress, Properties, Transport};
use sdrk_io_espiq::{Espiq, RX_STAGE, TX_STAGE};
use sdrk_testkit::conformance;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const RATES: [(u16, u32, u32); 3] = [
    (9, 100_000, 60_000),
    (4, 200_000, 80_000),
    (5, 200_000, 150_000),
];
/// Samples of a frame to the host.
const FRAME: u64 = 256;
/// Samples the device holds of a transmission.
const HOLDS: u64 = 40_000;

fn crc8(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0, |c, b| {
        (0..8).fold(
            c ^ b,
            |c, _| if c & 0x80 == 0 { c << 1 } else { c << 1 ^ 7 },
        )
    })
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |c, b| {
        (0..8).fold(c ^ u32::from(*b), |c, _| {
            if c & 1 == 0 {
                c >> 1
            } else {
                c >> 1 ^ 0xEDB8_8320
            }
        })
    })
}

fn item(out: &mut Vec<u8>, key: u16, scope: u8, value: &[u8]) {
    out.extend(key.to_le_bytes());
    out.extend([scope, value.len() as u8]);
    out.extend(value);
}

struct Simulated {
    input: Vec<u8>,
    out: VecDeque<u8>,
    /// The settings of `SET` by key and scope.
    settings: Vec<(u16, u8, Vec<u8>)>,
    tag: [u8; 4],
    /// The direction that runs, since when.
    running: Option<(u8, Instant)>,
    /// Samples sent or received.
    index: u64,
    reported: Instant,
}

impl Simulated {
    fn new() -> Simulated {
        Simulated {
            input: Vec::new(),
            out: VecDeque::new(),
            settings: Vec::new(),
            tag: [0; 4],
            running: None,
            index: 0,
            reported: Instant::now(),
        }
    }

    fn send(&mut self, kind: u8, sid: u8, aux: u64, payload: &[u8]) {
        let mut f = vec![0xA5, kind << 4 | sid << 1 | 1];
        f.extend((payload.len() as u16).to_le_bytes());
        f.extend(&aux.to_le_bytes()[..3]);
        f.push(crc8(&f));
        f.extend(payload);
        f.extend(crc32(payload).to_le_bytes());
        self.out.extend(f);
    }

    fn info() -> Vec<u8> {
        let mut b = Vec::new();
        item(&mut b, 0x01, 0xFF, &[1, 0]);
        item(&mut b, 0x04, 0xFF, b"simulated");
        item(&mut b, 0x05, 0xFF, &2048u16.to_le_bytes());
        for sid in 0..2 {
            let band = [2_400_000_000u64, 2_500_000_000].map(u64::to_le_bytes);
            item(&mut b, 0x10, sid, &band.concat());
            for (id, rate, width) in RATES {
                let mut p = id.to_le_bytes().to_vec();
                p.extend([rate, 1, width].map(u32::to_le_bytes).concat());
                p.push(0b11);
                p.extend([0; 4]);
                item(&mut b, 0x11, sid, &p);
            }
            let mut gain = [0, 6000, 100, 3000].map(i32::to_le_bytes).concat();
            gain.push(1 - sid);
            item(&mut b, 0x12, sid, &gain);
            item(&mut b, 0x13, sid, &[0, 0, 0x20, 0, 0]);
        }
        b
    }

    fn command(&mut self, seq: u64, p: &[u8]) {
        let (opcode, args) = (p[0], &p[2..]);
        let mut answer = vec![opcode, 0, 0, 0];
        match opcode {
            1 => answer.extend(args),
            2 => answer.extend(Simulated::info()),
            3 => {
                let mut rest = args;
                while let [k0, k1, scope, len, more @ ..] = rest {
                    let (value, next) = more.split_at(usize::from(*len));
                    let key = u16::from_le_bytes([*k0, *k1]);
                    self.settings.retain(|s| (s.0, s.1) != (key, *scope));
                    self.settings.push((key, *scope, value.to_vec()));
                    rest = next;
                }
                for (key, scope, value) in &self.settings {
                    item(&mut answer, *key, *scope, value);
                }
            }
            4 => {
                self.running = Some((args[0], Instant::now()));
                self.tag.copy_from_slice(&args[1..5]);
                self.index = 0;
            }
            _ => {}
        }
        self.send(2, 0, seq, &answer);
        match opcode {
            4 => self.report(2),
            5 => {
                self.report(0);
                self.running = None;
            }
            _ => {}
        }
    }

    fn rate(&self, sid: u8) -> f64 {
        let set = self.settings.iter().find(|s| (s.0, s.1) == (0x22, sid));
        let id = u16::from_le_bytes(set.unwrap().2[..].try_into().unwrap());
        f64::from(RATES.iter().find(|r| r.0 == id).unwrap().1)
    }

    fn report(&mut self, state: u8) {
        self.reported = Instant::now();
        let Some((sid, since)) = self.running else {
            return;
        };
        let mut p = self.tag.to_vec();
        p.extend([state, 0, 0, 0]);
        if sid == 0 {
            p.extend(self.index.to_le_bytes());
            p.extend([0; 12]);
        } else {
            let due = since.elapsed().as_secs_f64() * self.rate(1);
            let play = (due as u64).min(self.index);
            p.extend([play, play + HOLDS, 0, 0].map(u64::to_le_bytes).concat());
        }
        self.send(5 + sid, sid, 0, &p);
    }

    fn receive(&mut self) {
        while self.input.len() >= 8 {
            let len = usize::from(u16::from_le_bytes([self.input[2], self.input[3]]));
            let check = if self.input[1] & 1 == 0 { 0 } else { 4 };
            if self.input.len() < 8 + len + check {
                return;
            }
            let frame: Vec<u8> = self.input.drain(..8 + len + check).collect();
            let payload = &frame[8..8 + len];
            if frame[1] >> 4 == 1 {
                let seq = u16::from_le_bytes([frame[4], frame[5]]);
                self.command(u64::from(seq), payload);
            } else {
                self.index += len as u64 / 4;
            }
        }
    }

    fn run(&mut self) {
        let Some((sid, since)) = self.running else {
            return;
        };
        let due = since.elapsed().as_secs_f64() * self.rate(0);
        while sid == 0 && (self.index + FRAME) as f64 <= due {
            let samples: Vec<u8> = (self.index..self.index + FRAME)
                .flat_map(|n| (n as u32).to_le_bytes())
                .collect();
            self.send(4, 0, self.index, &samples);
            self.index += FRAME;
        }
        if self.reported.elapsed() >= Duration::from_millis(2) {
            self.report(2);
        }
    }
}

impl Transport for Simulated {
    fn properties(&self) -> Properties {
        Properties {
            max_write: 4096,
            checked: true,
            packet: None,
        }
    }

    fn exchange(&mut self, out: &[u8], input: &mut [u8], timeout: Duration) -> Result<Progress> {
        self.input.extend(out);
        self.receive();
        self.run();
        if out.is_empty() && self.out.is_empty() {
            std::thread::sleep(timeout.min(Duration::from_millis(1)));
        }
        let read = input.len().min(self.out.len());
        for (to, from) in input.iter_mut().zip(self.out.drain(..read)) {
            *to = from;
        }
        Ok(Progress {
            written: out.len(),
            read,
        })
    }
}

fn open() -> Espiq {
    Espiq::with_transport(Box::new(Simulated::new()), "simulated").unwrap()
}

#[test]
fn the_offer_and_the_settings_are_those_of_the_device() {
    let mut sdr = open();
    let c = *sdr.capabilities();
    assert_eq!((c.rx_channels, c.tx_channels, c.full_duplex), (1, 1, false));
    assert_eq!(c.formats, [formats::CS16]);
    assert_eq!((sdr.driver(), sdr.serial()), ("espiq", Some("simulated")));
    for (dir, stage) in [(Direction::Rx, RX_STAGE), (Direction::Tx, TX_STAGE)] {
        let rates: Vec<f64> = sdr.sample_rates(dir, 0).iter().map(|r| r.min).collect();
        assert_eq!(rates, [100_000.0, 200_000.0]);
        let rate = Rate::hz(200_000).unwrap();
        assert_eq!(sdr.set_sample_rate(dir, 0, rate).unwrap(), rate);
        assert_eq!(sdr.bandwidths(dir, 0).len(), 2);
        assert_eq!(sdr.set_bandwidth(dir, 0, 140_000.0).unwrap(), 150_000.0);
        assert_eq!(sdr.set_frequency(dir, 0, 2.45e9).unwrap(), 2.45e9);
        assert_eq!(sdr.frequency(dir, 0).unwrap(), 2.45e9);
        assert_eq!(sdr.frequency_ranges(dir, 0)[0].max, 2.5e9);
        assert_eq!(sdr.gain_stages(dir, 0)[0].0, stage);
        assert_eq!(sdr.set_gain(dir, 0, Some(stage), 12.0).unwrap(), 12.0);
        let e = sdr.set_gain(dir, 0, None, 61.0).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidArgument);
        assert!(sdr.set_frequency(dir, 1, 2.45e9).is_err());
    }
    sdr.set_agc(Direction::Rx, 0, true).unwrap();
    let e = sdr.set_agc(Direction::Tx, 0, true).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Unsupported);
}

#[test]
fn reception_meets_the_contract() {
    let mut sdr = open();
    let mut rx = sdr.start_rx().unwrap();
    assert_eq!(rx.format().full_scale_value(), 8192.0);
    assert_eq!(sdr.running(), Some(Direction::Rx));
    let e = sdr.start_tx().unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidState);
    let mut buf = vec![0; 1024];
    let report = conformance::check_rx_with(&mut rx, 40, &mut buf).unwrap();
    assert_eq!((report.gaps, report.anchors), (0, 1));
    let (n, meta) = rx.read(&mut buf).unwrap();
    let first = u32::from_le_bytes(buf[..4].try_into().unwrap());
    assert!(n > 0);
    assert_eq!(u64::from(first), meta.start.0);
    sdr.stop().unwrap();
    assert_eq!(rx.read(&mut buf).unwrap().0, 0);
}

#[test]
fn a_burst_plays_and_is_reported() {
    let mut sdr = open();
    let mut tx = sdr.start_tx().unwrap();
    conformance::check_tx(&mut tx, 4, 1000).unwrap();
    let end = BlockMeta {
        flags: BlockFlags::BURST_END,
        ..BlockMeta::default()
    };
    assert_eq!(tx.write(&[0; 4000], &end).unwrap(), 4000);
    let started = Instant::now();
    loop {
        match tx.poll_status().unwrap() {
            Some(m) => break assert_eq!(m.flags, BlockFlags::BURST_END),
            None => std::thread::sleep(Duration::from_millis(1)),
        }
        assert!(started.elapsed() < Duration::from_secs(5));
    }
    let timed = BlockMeta {
        tx_time_ns: Some(1),
        ..BlockMeta::default()
    };
    let e = tx.write(&[0; 4], &timed).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Unsupported);
    drop(tx);
    assert_eq!(sdr.running(), None);
}
