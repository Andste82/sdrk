//! The streams with the traits of `sdrk-io`.

use crate::{Error, Result};
use sdrk_io::{
    BlockFlags, BlockMeta, Rate, RxStream, SampleFormat, SampleIndex, TimeAnchor, TimeSource,
    TxStream,
};
use std::time::{SystemTime, UNIX_EPOCH};

/// The RX stream of an ESPIQ device. Dropping it stops the stream.
#[derive(Debug)]
pub struct EspiqRx {
    pub(crate) inner: espiq::RxStream,
    pub(crate) format: SampleFormat,
    pub(crate) rate: Rate,
}

fn unix_ns(t: SystemTime) -> i64 {
    t.duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_nanos()).ok())
        .unwrap_or(0)
}

fn flags(m: espiq::Marks) -> BlockFlags {
    let mut f = BlockFlags::empty();
    for (on, flag) in [
        (m.gap, BlockFlags::GAP_BEFORE),
        (m.overflow, BlockFlags::OVERFLOW),
        (m.retuned, BlockFlags::RETUNED),
    ] {
        if on {
            f.insert(flag);
        }
    }
    f
}

impl RxStream for EspiqRx {
    type Error = Error;

    fn format(&self) -> SampleFormat {
        self.format
    }

    fn sample_rate(&self) -> Rate {
        self.rate
    }

    fn read(&mut self, buf: &mut [u8]) -> Result<(usize, BlockMeta)> {
        let Some(b) = self.inner.read(buf)? else {
            return Ok((0, BlockMeta::default()));
        };
        let meta = BlockMeta {
            start: SampleIndex(b.index),
            flags: flags(b.marks),
            anchor: b.clock.map(|(time, index)| TimeAnchor {
                index: SampleIndex(index),
                unix_ns: unix_ns(time),
                source: TimeSource::Host,
            }),
            tx_time_ns: None,
        };
        Ok((b.bytes, meta))
    }
}

/// The TX stream of an ESPIQ device. Dropping it stops the transmission.
#[derive(Debug)]
pub struct EspiqTx {
    pub(crate) inner: espiq::TxStream,
    pub(crate) format: SampleFormat,
    pub(crate) rate: Rate,
}

impl TxStream for EspiqTx {
    type Error = Error;

    fn format(&self) -> SampleFormat {
        self.format
    }

    fn sample_rate(&self) -> Rate {
        self.rate
    }

    /// Queues whole samples; waits while the queue has no room. A
    /// `BURST_END` ends the transmission once the samples have played.
    fn write(&mut self, buf: &[u8], meta: &BlockMeta) -> Result<usize> {
        if meta.tx_time_ns.is_some() {
            return Err(Error(espiq::Error::Unsupported(
                "an ESPIQ device has no timed transmission".to_owned(),
            )));
        }
        let n = self.inner.write(buf)?;
        let all = buf.len() - n < self.inner.format().group_bytes();
        if all && meta.flags.contains(BlockFlags::BURST_END) {
            self.inner.finish()?;
        }
        Ok(n)
    }

    /// One event per call: `UNDERRUN` (the device sent zeros for missing
    /// samples), `BURST_END` (a burst has played and the transmitter is
    /// off).
    fn poll_status(&mut self) -> Result<Option<BlockMeta>> {
        let (index, flags) = match self.inner.event()? {
            None => return Ok(None),
            Some(espiq::TxEvent::Underrun { index }) => (index, BlockFlags::UNDERRUN),
            Some(espiq::TxEvent::Ended { index }) => (index, BlockFlags::BURST_END),
        };
        Ok(Some(BlockMeta {
            start: SampleIndex(index),
            flags,
            ..BlockMeta::default()
        }))
    }
}
