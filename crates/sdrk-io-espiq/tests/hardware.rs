//! Tests with an ESPIQ device on a serial port:
//! `cargo test -p sdrk-io-espiq --features hw-tests -- --ignored --test-threads 1`.
//! They iterate over what the device offers. The RX tests transmit nothing.

#![cfg(feature = "hw-tests")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]

use sdrk_io::{BlockFlags, Direction, RateControl, RxStream, Tuner};
use sdrk_io_espiq::Espiq;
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
