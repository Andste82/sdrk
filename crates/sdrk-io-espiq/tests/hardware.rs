//! Tests with an ESPIQ device on a serial port:
//! `cargo test -p sdrk-io-espiq --features hw-tests -- --ignored --test-threads 1`.
//! They iterate over what the device offers. The RX tests transmit nothing.

#![cfg(feature = "hw-tests")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout,
    clippy::indexing_slicing
)]

use sdrk_io::{BlockFlags, BlockMeta, Direction, RateControl, RxStream, Tuner, TxStream};
use sdrk_io_espiq::{Error, Espiq, Progress, Properties, SerialPort, Transport};
use sdrk_testkit::conformance;

fn device() -> Espiq {
    Espiq::find().expect("no ESPIQ device found")
}

#[test]
#[ignore = "needs an ESPIQ device on a serial port"]
fn every_offered_rate_receives_5_s_and_meets_the_rx_contract() {
    let mut sdr = device();
    println!("{:?}", sdr.info());
    let band = sdr.frequency_ranges(Direction::Rx, 0)[0];
    sdr.set_frequency(Direction::Rx, 0, f64::midpoint(band.min, band.max))
        .unwrap();
    let rates: Vec<f64> = sdr
        .sample_rates(Direction::Rx, 0)
        .iter()
        .map(|r| r.min)
        .collect();
    for hz in rates {
        let rate = sdr
            .set_sample_rate(
                Direction::Rx,
                0,
                sdrk_io::Rate::hz(hz.round() as u64).unwrap(),
            )
            .unwrap();
        let mut rx = sdr.start_rx().unwrap();
        let bytes = rx.format().bytes_for_samples(1).unwrap();
        // One frame per read: the reads cover 5 s.
        let mut buf = vec![0u8; 1024];
        let blocks = (rate.as_f64() * 5.0 * bytes as f64 / 1024.0).ceil() as usize;
        let report = conformance::check_rx_with(&mut rx, blocks, &mut buf).unwrap();
        println!(
            "{} S/s: {} samples, {} gaps, {} anchors",
            rate.as_f64(),
            report.samples,
            report.gaps,
            report.anchors
        );
        assert_eq!(report.anchors, 1);
        drop(rx);
    }
}

#[test]
#[ignore = "needs an ESPIQ device on a serial port"]
fn a_retune_while_receiving_is_marked() {
    let mut sdr = device();
    let band = sdr.frequency_ranges(Direction::Rx, 0)[0];
    sdr.set_frequency(Direction::Rx, 0, band.min).unwrap();
    let mut rx = sdr.start_rx().unwrap();
    let mut buf = vec![0u8; 1024];
    for _ in 0..50 {
        rx.read(&mut buf).unwrap();
    }
    // A second stream while one runs is refused.
    assert!(sdr.start_rx().is_err());
    let hz = sdr
        .set_frequency(Direction::Rx, 0, f64::midpoint(band.min, band.max))
        .unwrap();
    let mut seen = false;
    for _ in 0..2000 {
        let (_, meta) = rx.read(&mut buf).unwrap();
        if meta.flags.contains(BlockFlags::RETUNED) {
            seen = true;
            break;
        }
    }
    assert!(seen, "no block with RETUNED after the retune to {hz} Hz");
    sdr.stop().unwrap();
    let (n, _) = rx.read(&mut buf).unwrap();
    assert_eq!(n, 0);
}

/// TX only with `ESPIQ_TX_HZ` (a frequency in the 2.4 GHz band) and
/// `ESPIQ_TX_DB` (the digital level, as low as a nearby receiver still
/// sees). Watch with an independent receiver.
fn tx_setup() -> Option<(Espiq, f64)> {
    let hz: f64 = std::env::var("ESPIQ_TX_HZ").ok()?.parse().ok()?;
    let db: f64 = std::env::var("ESPIQ_TX_DB").ok()?.parse().ok()?;
    assert!((2.4e9..=2.5e9).contains(&hz), "TX only in the 2.4 GHz band");
    let mut sdr = device();
    sdr.set_frequency(Direction::Tx, 0, hz).unwrap();
    sdrk_io::GainControl::set_gain(&mut sdr, Direction::Tx, 0, None, db).unwrap();
    Some((sdr, hz))
}

/// A tone at 1/16 of the rate in the format of the stream.
fn tone(format: sdrk_io::SampleFormat, samples: usize) -> Vec<u8> {
    let bytes = format.bytes_for_samples(1).unwrap();
    let amp = format.full_scale_value() * 0.5;
    let mut out = Vec::with_capacity(samples * bytes);
    for n in 0..samples {
        let ph = n as f64 * std::f64::consts::TAU / 16.0;
        let (i, q) = (amp * ph.cos(), amp * ph.sin());
        if bytes == 2 {
            out.extend([(i as i8).to_le_bytes()[0], (q as i8).to_le_bytes()[0]]);
        } else {
            out.extend((i as i16).to_le_bytes());
            out.extend((q as i16).to_le_bytes());
        }
    }
    out
}

/// Writes `data` as one burst and waits until it has played; returns the
/// underruns.
fn burst(tx: &mut sdrk_io_espiq::EspiqTx, data: &[u8]) -> u32 {
    let mut off = 0;
    while off < data.len() {
        off += tx.write(&data[off..], &BlockMeta::default()).unwrap();
    }
    let end = BlockMeta {
        flags: BlockFlags::BURST_END,
        ..BlockMeta::default()
    };
    tx.write(&[], &end).unwrap();
    let mut underruns = 0;
    let started = std::time::Instant::now();
    loop {
        match tx.poll_status().unwrap() {
            Some(m) if m.flags.contains(BlockFlags::BURST_END) => return underruns,
            Some(m) if m.flags.contains(BlockFlags::UNDERRUN) => underruns += 1,
            _ => std::thread::sleep(std::time::Duration::from_millis(5)),
        }
        assert!(started.elapsed().as_secs() < 10, "the burst did not end");
    }
}

#[test]
#[ignore = "transmits: needs ESPIQ_TX_HZ, ESPIQ_TX_DB and an independent receiver"]
fn every_offered_rate_transmits_and_the_lowest_has_no_underrun() {
    let Some((mut sdr, hz)) = tx_setup() else {
        return;
    };
    let mut rates: Vec<f64> = sdr
        .sample_rates(Direction::Tx, 0)
        .iter()
        .map(|r| r.min)
        .collect();
    rates.sort_by(f64::total_cmp);
    let mut lowest = None;
    for r in rates {
        let rate = sdr
            .set_sample_rate(
                Direction::Tx,
                0,
                sdrk_io::Rate::hz(r.round() as u64).unwrap(),
            )
            .unwrap();
        let mut tx = sdr.start_tx().unwrap();
        let mut report = conformance::check_tx(&mut tx, 8, 2048).unwrap();
        let data = tone(tx.format(), (rate.as_f64() * 4.0) as usize);
        report.statuses += burst(&mut tx, &data);
        println!(
            "{hz} Hz, {} S/s: {} underrun reports",
            rate.as_f64(),
            report.statuses
        );
        lowest.get_or_insert(report.statuses);
        drop(tx);
        assert_eq!(sdr.running(), None, "the transmitter is off after the run");
    }
    assert_eq!(lowest, Some(0), "the lowest rate has underruns");
}

#[test]
#[ignore = "transmits: needs ESPIQ_TX_HZ, ESPIQ_TX_DB and an independent receiver"]
fn short_and_long_bursts_play_completely_and_a_pause_restarts_cleanly() {
    let Some((mut sdr, _)) = tx_setup() else {
        return;
    };
    let mut tx = sdr.start_tx().unwrap();
    let rate = tx.sample_rate().as_f64();
    let format = tx.format();
    // Shorter than the prebuffer: zeros start the output, the burst plays.
    burst(&mut tx, &tone(format, (rate * 0.01) as usize));
    // A long burst plays to its end.
    burst(&mut tx, &tone(format, (rate * 2.0) as usize));
    // Without BURST_END, a pause ends the transmission; the next write starts a new one.
    tx.write(&tone(format, (rate * 0.1) as usize), &BlockMeta::default())
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(600));
    burst(&mut tx, &tone(format, (rate * 0.5) as usize));
    drop(tx);
    assert_eq!(sdr.running(), None);
}

/// A UART that stays at the 921 600 baud it opens with: the driver neither
/// searches other rates nor raises it.
struct StartRate(SerialPort);

impl Transport for StartRate {
    fn properties(&self) -> Properties {
        self.0.properties()
    }

    fn exchange(
        &mut self,
        out: &[u8],
        input: &mut [u8],
        timeout: std::time::Duration,
    ) -> sdrk_io_espiq::Result<Progress> {
        self.0.exchange(out, input, timeout)
    }
}

/// The device answers a host that knows only 921 600 baud.
fn is_at_the_start_rate(port: &str) {
    let uart = Box::new(StartRate(SerialPort::open(port).unwrap()));
    Espiq::with_transport(uart, port).expect("the device is not at 921 600 baud");
}

#[test]
#[ignore = "needs an ESPIQ device behind a USB bridge"]
fn a_bridge_runs_at_a_rate_it_can_do_and_a_fixed_rate_is_kept() {
    let sdr = device();
    let info = sdr.info().clone();
    println!("{info:?}");
    let Some(rate) = info.line_rate else {
        return;
    };
    assert!([3_000_000, 2_000_000, 921_600].contains(&rate));
    drop(sdr);
    is_at_the_start_rate(&info.port);
    // Closed while a stream runs, whose handle goes last.
    let mut sdr = Espiq::open(&info.port).unwrap();
    let mut rx = sdr.start_rx().unwrap();
    rx.read(&mut [0u8; 1024]).unwrap();
    drop(sdr);
    drop(rx);
    is_at_the_start_rate(&info.port);
    // The rate the line was raised to again, fixed; and the start rate.
    for fixed in [rate, 921_600] {
        let sdr = Espiq::open_at(&info.port, Some(fixed)).unwrap();
        assert_eq!(sdr.info().line_rate, Some(fixed));
    }
    // A rate the driver does not choose itself. A CP2102 cannot do it.
    match Espiq::open_at(&info.port, Some(1_000_000)) {
        Ok(sdr) => assert_eq!(sdr.info().line_rate, Some(1_000_000)),
        Err(Error::InvalidArgument(e)) => println!("1 000 000 baud not tested: {e}"),
        Err(e) => panic!("1 000 000 baud: {e}"),
    }
    is_at_the_start_rate(&info.port);
    let sdr = Espiq::open(&info.port).unwrap();
    assert_eq!(sdr.info().line_rate, Some(rate));
}
