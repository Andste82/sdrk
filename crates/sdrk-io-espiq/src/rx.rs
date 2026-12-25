//! The RX stream: the index of the samples (6.2), the queue between the I/O
//! thread and the reader, and [`EspiqRx`].

use crate::connection::{Connection, LOST};
use crate::wire::{self, Report, state};
use crate::{Error, Result};
use sdrk_io::{
    BlockFlags, BlockMeta, Rate, RxStream, SampleFormat, SampleIndex, TimeAnchor, TimeSource,
};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The queue holds this much time of samples before it drops new ones.
const QUEUE_TIME: Duration = Duration::from_millis(500);
/// A read waits this long for samples before it fails with `Timeout`.
const READ_TIMEOUT: Duration = Duration::from_secs(3);

/// The index of the received samples, from the reports and the `aux` of the
/// frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RxIndex {
    tag: u32,
    /// A report with the own tag arrived: `DATA` counts.
    open: bool,
    /// The index after the last sample.
    expected: u64,
    /// Samples are missing before the next frame.
    gap: bool,
    freq: Option<u64>,
    /// The frequency changed: the next frame has the new one.
    retuned: bool,
    /// The state of the final report.
    pub end: Option<u8>,
}

impl RxIndex {
    pub(crate) fn new(tag: u32) -> RxIndex {
        RxIndex {
            tag,
            open: false,
            expected: 0,
            gap: false,
            freq: None,
            retuned: false,
            end: None,
        }
    }

    /// A `SINFO`; `false` if it belongs to another stream.
    pub(crate) fn report(&mut self, r: &Report) -> bool {
        if r.tag != self.tag || self.end.is_some() {
            return false;
        }
        if r.index > self.expected {
            self.expected = r.index;
            self.gap = true;
        }
        if self.freq.is_some_and(|f| f != r.second) {
            self.retuned = true;
        }
        self.freq = Some(r.second);
        self.open = matches!(r.state, state::RUNNING | state::PREBUF);
        if !self.open {
            self.end = Some(r.state);
        }
        true
    }

    /// A `DATA` frame of `samples` samples: its full index and the flags of
    /// its first sample, or `None` if it is discarded (before the first
    /// report, after the last one, below the expected index).
    pub(crate) fn data(&mut self, aux: u32, samples: u64) -> Option<(u64, BlockFlags)> {
        if !self.open {
            return None;
        }
        let index = wire::index_near(self.expected, aux)?;
        if index < self.expected {
            return None;
        }
        let mut flags = BlockFlags::empty();
        if index > self.expected || self.gap {
            flags.insert(BlockFlags::GAP_BEFORE);
        }
        if self.retuned {
            flags.insert(BlockFlags::RETUNED);
        }
        self.gap = false;
        self.retuned = false;
        self.expected = index + samples;
        Some((index, flags))
    }
}

struct Chunk {
    start: u64,
    flags: BlockFlags,
    data: Vec<u8>,
}

fn unix_ns() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_nanos()).ok())
        .unwrap_or(0)
}

/// A running RX stream in the shared state.
pub(crate) struct RxRun {
    pub index: RxIndex,
    sample_bytes: usize,
    chunks: VecDeque<Chunk>,
    /// Read position in the first chunk.
    offset: usize,
    queued: usize,
    capacity: usize,
    /// The queue dropped samples: the next chunk carries `OVERFLOW`.
    dropped: bool,
    /// When the first frame arrived, with the index after its last sample.
    first: Option<(i64, u64)>,
    anchored: bool,
    /// No report for 1 s, and the device answers: the stream is gone (6.2).
    lost: bool,
}

impl RxRun {
    pub(crate) fn new(tag: u32, rate: Rate, sample_bytes: usize) -> RxRun {
        let samples = rate
            .samples_in_ns(QUEUE_TIME.as_nanos() as u64)
            .unwrap_or(0);
        RxRun {
            index: RxIndex::new(tag),
            sample_bytes,
            chunks: VecDeque::new(),
            offset: 0,
            queued: 0,
            capacity: (samples as usize)
                .saturating_mul(sample_bytes)
                .max(wire::CONTROL_MAX),
            dropped: false,
            first: None,
            anchored: false,
            lost: false,
        }
    }

    /// Whether the device still streams.
    pub(crate) fn reporting(&self) -> bool {
        self.index.end.is_none() && !self.lost
    }

    /// The device answers but sent no report for 1 s: the stream is lost.
    pub(crate) fn lose(&mut self) {
        self.lost = true;
    }

    pub(crate) fn report(&mut self, r: &Report) -> bool {
        self.index.report(r)
    }

    pub(crate) fn data(&mut self, aux: u32, payload: &[u8]) {
        let samples = (payload.len() / self.sample_bytes) as u64;
        let Some((start, mut flags)) = self.index.data(aux, samples) else {
            return;
        };
        if self.first.is_none() {
            self.first = Some((unix_ns(), start + samples));
        }
        if self.queued + payload.len() > self.capacity {
            self.dropped = true;
            return;
        }
        if std::mem::take(&mut self.dropped) {
            flags.insert(BlockFlags::OVERFLOW.union(BlockFlags::GAP_BEFORE));
        }
        self.queued += payload.len();
        self.chunks.push_back(Chunk {
            start,
            flags,
            data: payload.to_vec(),
        });
    }

    /// Takes contiguous samples into `buf`; `None` if the queue is empty.
    fn take(&mut self, buf: &mut [u8]) -> Option<(usize, BlockMeta)> {
        let want = buf.len() - buf.len() % self.sample_bytes;
        let first = self.chunks.front()?;
        let skip = (self.offset / self.sample_bytes) as u64;
        let start = first.start + skip;
        let flags = if self.offset == 0 {
            first.flags
        } else {
            BlockFlags::empty()
        };
        let mut copied = 0;
        let mut next = start;
        while copied < want {
            let Some(c) = self.chunks.front() else {
                break;
            };
            let at = c.start + (self.offset / self.sample_bytes) as u64;
            if copied > 0 && (at != next || (self.offset == 0 && c.flags != BlockFlags::empty())) {
                break;
            }
            let src = c.data.get(self.offset..).unwrap_or_default();
            let n = src.len().min(want - copied);
            if let (Some(d), Some(s)) = (buf.get_mut(copied..copied + n), src.get(..n)) {
                d.copy_from_slice(s);
            }
            copied += n;
            next = at + (n / self.sample_bytes) as u64;
            self.queued -= n;
            if n == src.len() {
                self.chunks.pop_front();
                self.offset = 0;
            } else {
                self.offset += n;
            }
        }
        let anchor = if self.anchored {
            None
        } else {
            self.anchored = true;
            self.first.map(|(unix_ns, index)| TimeAnchor {
                index: SampleIndex(index),
                unix_ns,
                source: TimeSource::Host,
            })
        };
        Some((
            copied,
            BlockMeta {
                start: SampleIndex(start),
                flags,
                anchor,
                tx_time_ns: None,
            },
        ))
    }
}

/// The RX stream of an ESPIQ device. Dropping it stops the stream.
pub struct EspiqRx {
    pub(crate) conn: Arc<Connection>,
    pub(crate) generation: u64,
    pub(crate) format: SampleFormat,
    pub(crate) rate: Rate,
}

impl core::fmt::Debug for EspiqRx {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EspiqRx")
            .field("format", &self.format)
            .field("rate", &self.rate)
            .finish_non_exhaustive()
    }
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
        if buf.len() < self.format.bytes_for_samples(1).unwrap_or(1) {
            return Err(Error::InvalidArgument(
                "the buffer is smaller than one sample".to_owned(),
            ));
        }
        let started = std::time::Instant::now();
        let mut st = self.conn.state();
        loop {
            if let Some(e) = &st.failed {
                return Err(e.clone());
            }
            let generation = st.generation;
            let Some(rx) = st.rx.as_mut().filter(|_| generation == self.generation) else {
                return Ok((0, BlockMeta::default()));
            };
            if let Some(block) = rx.take(buf) {
                return Ok(block);
            }
            if rx.lost {
                return Err(Error::Device(LOST.to_owned()));
            }
            match rx.index.end {
                Some(state::FAULT) => {
                    return Err(Error::Device("the receiver failed".to_owned()));
                }
                Some(_) => return Ok((0, BlockMeta::default())),
                None => {}
            }
            if started.elapsed() >= READ_TIMEOUT {
                return Err(Error::Timeout(format!(
                    "no samples for {} s",
                    READ_TIMEOUT.as_secs()
                )));
            }
            st = self.conn.wait(st, Duration::from_millis(50));
        }
    }
}

impl Drop for EspiqRx {
    fn drop(&mut self) {
        crate::device::end_stream(&self.conn, self.generation);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn sinfo(tag: u32, st: u8, index: u64, freq: u64) -> Report {
        Report {
            tag,
            state: st,
            index,
            second: freq,
            ..Report::default()
        }
    }

    #[test]
    fn data_counts_only_after_the_first_own_report() {
        let mut x = RxIndex::new(7);
        assert_eq!(x.data(0, 256), None);
        assert!(!x.report(&sinfo(6, state::RUNNING, 0, 1)));
        assert_eq!(x.data(0, 256), None);
        assert!(x.report(&sinfo(7, state::RUNNING, 0, 1)));
        assert_eq!(x.data(0, 256), Some((0, BlockFlags::empty())));
        assert_eq!(x.data(256, 256), Some((256, BlockFlags::empty())));
        // A frame below the expected index is discarded.
        assert_eq!(x.data(0, 256), None);
        // The final report ends the stream; later frames are discarded.
        assert!(x.report(&sinfo(7, 0, 512, 1)));
        assert_eq!(x.end, Some(0));
        assert_eq!(x.data(512, 256), None);
    }

    #[test]
    fn gaps_and_retunes_are_flagged_across_the_wrap() {
        let mut x = RxIndex::new(1);
        let wrap = 1u64 << 24;
        x.report(&sinfo(1, state::RUNNING, wrap - 512, 100));
        // The report jumped ahead: the first frame has a gap before it.
        let aux = |i: u64| (i & 0xFF_FFFF) as u32;
        assert_eq!(
            x.data(aux(wrap - 512), 256),
            Some((wrap - 512, BlockFlags::GAP_BEFORE))
        );
        assert_eq!(
            x.data(aux(wrap - 256), 256),
            Some((wrap - 256, BlockFlags::empty()))
        );
        // Over the wrap, with 256 samples dropped by the device.
        assert_eq!(
            x.data(aux(wrap + 256), 256),
            Some((wrap + 256, BlockFlags::GAP_BEFORE))
        );
        // A retune that cost 1000 samples.
        x.report(&sinfo(1, state::RUNNING, wrap + 1512, 200));
        let both = BlockFlags::GAP_BEFORE.union(BlockFlags::RETUNED);
        assert_eq!(x.data(aux(wrap + 1512), 256), Some((wrap + 1512, both)));
        // A retune without a lost sample.
        x.report(&sinfo(1, state::RUNNING, wrap + 1768, 300));
        assert_eq!(
            x.data(aux(wrap + 1768), 256),
            Some((wrap + 1768, BlockFlags::RETUNED))
        );
        // A periodic report changes nothing.
        x.report(&sinfo(1, state::RUNNING, wrap + 2024, 300));
        assert_eq!(
            x.data(aux(wrap + 2024), 256),
            Some((wrap + 2024, BlockFlags::empty()))
        );
    }

    #[test]
    fn the_queue_is_sized_in_time_and_marks_what_it_dropped() {
        // 10 kS/s of CI16: 500 ms are 5000 samples, 20000 bytes.
        let mut run = RxRun::new(1, Rate::hz(10_000).unwrap(), 4);
        run.report(&sinfo(1, state::RUNNING, 0, 1));
        let frame = vec![0u8; 1024];
        for i in 0..25u32 {
            run.data(i * 256, &frame);
        }
        // 19 frames fit, the 20th to 25th are dropped.
        assert_eq!(run.chunks.len(), 19);
        let mut buf = vec![0u8; 19 * 1024];
        let (n, meta) = run.take(&mut buf).unwrap();
        assert_eq!((n, meta.start.0), (19 * 1024, 0));
        assert!(meta.anchor.is_some());
        run.data(25 * 256, &frame);
        let (n, meta) = run.take(&mut buf).unwrap();
        assert_eq!((n, meta.start.0), (1024, 25 * 256));
        assert!(meta.flags.contains(BlockFlags::OVERFLOW));
        assert!(meta.flags.contains(BlockFlags::GAP_BEFORE));
        assert!(meta.anchor.is_none());
        // A block ends before a gap, and continues across partial reads.
        run.data(26 * 256, &frame);
        run.data(28 * 256, &frame);
        let mut small = vec![0u8; 1000];
        let (n, meta) = run.take(&mut small).unwrap();
        assert_eq!((n, meta.start.0), (1000, 26 * 256));
        let (n, meta) = run.take(&mut buf).unwrap();
        assert_eq!((n, meta.start.0), (24, 26 * 256 + 250));
        let (_, meta) = run.take(&mut buf).unwrap();
        assert_eq!(meta.start.0, 28 * 256);
        assert!(meta.flags.contains(BlockFlags::GAP_BEFORE));
        assert!(run.take(&mut buf).is_none());
    }
}
