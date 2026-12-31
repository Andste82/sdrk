//! Tests with a real HackRF One on the USB bus:
//! `cargo test -p sdrk-io-hackrf --features hw-tests -- --ignored --test-threads 1`.
//! They receive only; nothing is transmitted.

#![cfg(feature = "hw-tests")]
#![allow(clippy::unwrap_used)]

use sdrk_io::{Direction, RxStream, Tuner};
use sdrk_io_hackrf::{Driver, HackRf, StreamOptions, UsbDriver};
use sdrk_testkit::conformance;
use std::time::{Duration, Instant};

#[test]
#[ignore = "needs a HackRF One on the USB bus"]
fn the_stream_starts_again_after_many_restarts() {
    let bus = UsbDriver;
    let info = bus.list().unwrap().remove(0);
    let mut sdr = HackRf::open(&bus, &info, StreamOptions::default()).unwrap();
    let mut buf = vec![0u8; 262_144];
    for _ in 0..60 {
        let mut rx = sdr.start_rx().unwrap();
        // The samples come at once, not only after the driver has noticed that
        // the board is silent (about 500 ms) and started the transfers again.
        let started = Instant::now();
        assert!(rx.read(&mut buf).unwrap().0 > 0);
        assert!(started.elapsed() < Duration::from_millis(400));
        for _ in 0..3 {
            assert!(rx.read(&mut buf).unwrap().0 > 0);
        }
        sdr.stop().unwrap();
    }
}

#[test]
#[ignore = "needs a HackRF One on the USB bus"]
fn the_first_board_streams_and_meets_the_rx_contract() {
    let bus = UsbDriver;
    let info = bus
        .list()
        .unwrap()
        .into_iter()
        .next()
        .expect("no HackRF found");
    let mut sdr = HackRf::open(&bus, &info, StreamOptions::default()).unwrap();
    assert_ne!(sdr.board().firmware, "");
    sdr.set_frequency(Direction::Rx, 0, 100e6).unwrap();
    let mut rx = sdr.start_rx().unwrap();
    let mut buf = vec![0u8; 65536];
    let report = conformance::check_rx_with(&mut rx, 200, &mut buf).unwrap();
    assert_eq!(report.blocks, 200);
    sdr.stop().unwrap();
}
