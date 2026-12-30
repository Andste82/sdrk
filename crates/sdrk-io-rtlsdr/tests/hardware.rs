//! Tests with a real dongle on the USB bus:
//! `cargo test -p sdrk-io-rtlsdr --features hw-tests -- --ignored`.

#![cfg(feature = "hw-tests")]
#![allow(clippy::unwrap_used)]

use sdrk_io::{BlockFlags, Direction, GainControl, RxStream, Tuner};
use sdrk_io_rtlsdr::{Driver, RtlSdr, StreamOptions, UsbDriver};
use sdrk_testkit::conformance;

#[test]
#[ignore = "needs an RTL-SDR on the USB bus"]
fn the_first_dongle_streams_and_meets_the_rx_contract() {
    let bus = UsbDriver;
    let info = bus
        .list()
        .unwrap()
        .into_iter()
        .next()
        .expect("no RTL-SDR found");
    let mut sdr = RtlSdr::open(&bus, &info, false, StreamOptions::default()).unwrap();
    sdr.set_frequency(Direction::Rx, 0, 100e6).unwrap();
    let mut rx = sdr.start_rx().unwrap();
    let mut buf = vec![0u8; 16384];
    let report = conformance::check_rx_with(&mut rx, 200, &mut buf).unwrap();
    assert_eq!(report.blocks, 200);
    sdr.stop_rx();
}

#[test]
#[ignore = "needs an RTL-SDR on the USB bus"]
fn the_stream_goes_on_over_many_changes() {
    let bus = UsbDriver;
    let info = bus
        .list()
        .unwrap()
        .into_iter()
        .next()
        .expect("no RTL-SDR found");
    let options = StreamOptions {
        buffer_bytes: 16384,
        queue_transfers: 256,
        ..StreamOptions::default()
    };
    let mut sdr = RtlSdr::open(&bus, &info, false, options).unwrap();
    let mut rx = sdr.start_rx().unwrap();
    let mut buf = vec![0u8; 16384];
    for k in 0..100 {
        sdr.set_frequency(Direction::Rx, 0, 88e6 + f64::from(k % 10) * 1.9e6)
            .unwrap();
        sdr.set_gain(Direction::Rx, 0, None, f64::from(k % 40))
            .unwrap();
        while !rx
            .read(&mut buf)
            .unwrap()
            .1
            .flags
            .contains(BlockFlags::GAP_BEFORE)
        {}
    }
}

#[test]
#[ignore = "needs an RTL-SDR on the USB bus"]
fn the_stream_starts_again_after_many_restarts() {
    let bus = UsbDriver;
    let info = bus
        .list()
        .unwrap()
        .into_iter()
        .next()
        .expect("no RTL-SDR found");
    // Small transfers: with them a cancelled one left the dongle without
    // samples after a few restarts.
    let options = StreamOptions {
        buffer_bytes: 16384,
        queue_transfers: 256,
        ..StreamOptions::default()
    };
    let mut sdr = RtlSdr::open(&bus, &info, false, options).unwrap();
    let mut buf = vec![0u8; 16384];
    for k in 0..60 {
        let mut rx = sdr.start_rx().unwrap();
        for _ in 0..=k % 5 {
            rx.read(&mut buf).unwrap();
        }
        sdr.stop_rx();
    }
}
