//! Tests with an ESPIQ device on USB or a serial port:
//! `cargo test -p sdrk-io-espiq --features hw-tests -- --ignored --test-threads 1`.
//! They iterate over what the device offers. The RX tests transmit nothing.
//! `ESPIQ_PORT` names the port (`usb:<serial>` or a path); without it the
//! first device found is used.

#![cfg(feature = "hw-tests")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout,
    clippy::indexing_slicing
)]

use sdrk_io::{
    BlockFlags, BlockMeta, Container, Direction, RateControl, RxStream, Tuner, TxStream,
};
use sdrk_io_espiq::Espiq;
use sdrk_testkit::conformance;

fn device() -> Espiq {
    match std::env::var("ESPIQ_PORT") {
        Ok(port) => Espiq::open(&port).expect("no ESPIQ device at ESPIQ_PORT"),
        Err(_) => Espiq::find().expect("no ESPIQ device found"),
    }
}

#[test]
#[ignore = "needs an ESPIQ device"]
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
        // One frame per read: the reads cover 5 s.
        let mut buf = vec![0u8; 1024];
        let samples = rx.format().samples_in_bytes(buf.len()) as f64;
        let blocks = (rate.as_f64() * 5.0 / samples).ceil() as usize;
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
#[ignore = "needs an ESPIQ device"]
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

/// TX only with `ESPIQ_TX_HZ` (a frequency the device offers) and
/// `ESPIQ_TX_DB` (the level, as low as a nearby receiver still sees; 0 dB is
/// the lowest setting of the output stage). Watch with an independent receiver.
fn tx_setup() -> Option<(Espiq, f64)> {
    let hz: f64 = std::env::var("ESPIQ_TX_HZ").ok()?.parse().ok()?;
    let db: f64 = std::env::var("ESPIQ_TX_DB").ok()?.parse().ok()?;
    let mut sdr = device();
    sdr.set_frequency(Direction::Tx, 0, hz).unwrap();
    sdrk_io::GainControl::set_gain(&mut sdr, Direction::Tx, 0, None, db).unwrap();
    Some((sdr, hz))
}

/// A tone at 1/16 of the rate in the format of the stream, for an even
/// number of samples.
fn tone(format: sdrk_io::SampleFormat, samples: usize) -> Vec<u8> {
    let amp = format.full_scale_value() * 0.5;
    let mut out = Vec::new();
    for n in (0..samples - samples % 2).step_by(2) {
        let ph = |n: usize| n as f64 * std::f64::consts::TAU / 16.0;
        let values = [
            amp * ph(n).cos(),
            amp * ph(n).sin(),
            amp * ph(n + 1).cos(),
            amp * ph(n + 1).sin(),
        ];
        match format.container() {
            Container::I8 => out.extend(values.map(|v| v as i8 as u8)),
            Container::Packed10 => {
                let bits = (0..).zip(values).fold(0u64, |w, (k, v)| {
                    w | ((v as i64 as u64) & 0x3FF) << (10 * k)
                });
                out.extend(&bits.to_le_bytes()[..5]);
            }
            _ => out.extend(values.iter().flat_map(|v| (*v as i16).to_le_bytes())),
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
