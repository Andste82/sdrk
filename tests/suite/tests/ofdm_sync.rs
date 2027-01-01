//! `ofdm_sync` in DAB transmission mode I.
#![cfg(feature = "std")]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::print_stderr,
    dead_code
)]

#[path = "common/sync.rs"]
mod sync;

use sdrk_suite::dab::{self, FrameSource};
use sdrk_testkit::impair::{ChannelChain, ClockDrift, FrequencyOffset};
use sync::{FS, errors, receive, source_frame, synchronise, synchroniser, transmit};

#[test]
fn scratch_acquisition() {
    let mut source = FrameSource::new(942);
    let mut ch = ChannelChain::new()
        .with(ClockDrift::new(50.0).unwrap())
        .with(FrequencyOffset::new(7_500.0, FS).unwrap());
    let (x, bits) = transmit(&mut source, 6, &mut ch);
    let mut s = synchroniser(&dab::ofdm_sync());
    let (out, frames) = synchronise(&mut s, &x, 4096);
    for f in &frames {
        eprintln!("{f:?}");
    }
    for (start, soft) in receive(&out, &frames) {
        let k = source_frame(start);
        if k < bits.len() && soft.len() >= bits[k].len() {
            eprintln!("frame {k} start {start}: {} errors", errors(&soft, &bits[k]));
        } else {
            eprintln!("frame {k} start {start}: {} soft bits", soft.len());
        }
    }
}
