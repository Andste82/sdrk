//! The phase reference symbol `sdrk_proto::dab::PRS` against the golden case `dab/prs` (seed 993)
//! of the independent Python model, which has a transcription of the tables of EN 300 401,
//! clause 14.3.2, of its own.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use sdrk_proto::dab::{MODE_I, PRS, PhaseReference};
use sdrk_testkit::golden::{self, Array, Tolerance};

/// The compile-time use: the start step as a table.
static START: [[f32; 2]; MODE_I.fft_size] = {
    let mut step = [[0.0; 2]; MODE_I.fft_size];
    let mut lane = 0;
    while lane < step.len() {
        step[lane] = PRS.lane(lane);
        lane += 1;
    }
    step
};

#[test]
fn the_symbol_equals_the_python_model() {
    let c = golden::load("dab", "prs").unwrap();
    assert_eq!((c.seed, c.tolerance), (993, Tolerance::BitExact));
    let (Array::I32(carrier), Array::U8(turns), Array::CF32(lanes)) = (
        c.array("carrier").unwrap(),
        c.array("quarter_turns").unwrap(),
        c.array("lanes").unwrap(),
    ) else {
        panic!("carrier i32, quarter_turns u8, lanes cf32");
    };
    assert_eq!((carrier.len(), turns.len()), (1536, 1536));
    for (k, q) in carrier.iter().zip(turns) {
        assert_eq!(PRS.quarter_turns(*k), Some(*q), "carrier {k}");
    }
    assert_eq!(lanes.len(), START.len());
    for (lane, (got, want)) in START.iter().zip(lanes).enumerate() {
        assert_eq!(
            got.map(f32::to_bits),
            [want.re.to_bits(), want.im.to_bits()],
            "lane {lane}"
        );
    }
}

#[test]
fn every_carrier_but_the_centre_has_a_quarter_turn_of_modulus_1() {
    let half = MODE_I.carriers as i32 / 2;
    for k in -1100..=1100 {
        let sent = k != 0 && (-half..=half).contains(&k);
        assert_eq!(PRS.quarter_turns(k).is_some(), sent, "carrier {k}");
        let [re, im] = PRS.value(k);
        assert_eq!(re * re + im * im, f32::from(u8::from(sent)), "carrier {k}");
        if (-1024..1024).contains(&k) {
            assert_eq!(PRS.lane(k.rem_euclid(2048) as usize), PRS.value(k), "{k}");
        }
    }
    for k in [i32::MIN, i32::MIN + 1, i32::MAX] {
        assert_eq!((PRS.quarter_turns(k), PRS.value(k)), (None, [0.0, 0.0]));
    }
    for lane in [2048, 2049, usize::MAX] {
        assert_eq!(PRS.lane(lane), [0.0, 0.0]);
    }
}

#[test]
fn the_ends_of_the_ranges_follow_the_formula_of_the_clause() {
    // phi_k = pi / 2 (h_(i, k - k') + n), by hand from tables 23 and 24.
    for (k, h, n) in [
        (-768, 0, 1), // i = 0, j = 0
        (-737, 1, 1), // i = 0, j = 31
        (-736, 0, 2), // i = 1, j = 0
        (-1, 2, 2),   // i = 3, j = 31
        (1, 0, 3),    // i = 0, j = 0
        (2, 2, 3),    // i = 0, j = 1
        (64, 2, 1),   // i = 3, j = 31
        (768, 0, 1),  // i = 1, j = 31
    ] {
        assert_eq!(PRS.quarter_turns(k), Some((h + n) % 4), "carrier {k}");
    }
}

#[test]
fn the_type_is_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<PhaseReference>();
}
