//! The packet type, its flags and long payloads as fragments.
//!
//! # Fragments
//!
//! A payload longer than [`MAX_PACKET_BYTES`] goes as several packets with the same
//! [`Packet::index`], in order; every packet but the last has the flag
//! [`PacketFlags::CONTINUED`]. [`fragments`] cuts a payload this way and [`Assembler`] joins the
//! packets again into caller storage; a packet with another index than the payload in progress
//! means that a fragment was lost, and the whole payload is dropped and counted. The packets carry
//! no sequence number, so a lost first or middle fragment shows only in the length of the joined
//! payload: an assembler given the expected length ([`Assembler::set_expected_len`], for payloads of
//! a fixed length) drops and counts a join of another length. A protocol whose
//! fragments repeat a header of their own (the pulse trains of [`crate::pulses`]) joins them with
//! [`Assembler::with_header`].
//!
//! ```
//! use sdrk_proto::packet::{fragments, Assembler};
//! use sdrk_proto::PacketFlags;
//!
//! let payload: Vec<u8> = (0..600u32).map(|i| i as u8).collect();
//! let parts: Vec<_> = fragments(42, PacketFlags::CORRECTED, &payload).collect::<Result<_, _>>()?;
//! assert_eq!(parts.len(), 3);
//! assert!(parts[0].flags.contains(PacketFlags::CONTINUED));
//! assert!(!parts[2].flags.contains(PacketFlags::CONTINUED));
//! let mut asm = Assembler::new(vec![0u8; 1152]);
//! let mut joined = None;
//! for p in &parts {
//!     if let Some(j) = asm.push(p) {
//!         joined = Some((j.index, j.flags, j.data.to_vec()));
//!     }
//! }
//! assert_eq!(joined, Some((42, PacketFlags::CORRECTED, payload)));
//! # Ok::<(), sdrk_proto::Error>(())
//! ```

use core::fmt;
use core::ops::{BitOr, BitOrAssign};

use crate::error::{Error, Result};

/// The largest payload of a [`Packet`], in bytes.
pub const MAX_PACKET_BYTES: usize = 256;

/// Flags of a [`Packet`].
///
/// Bits 0 to 3 and bit 16 are defined by SDRk (the constants below; bits 4 to 15 are
/// reserved). Bit 16 is [`CONTINUED`](Self::CONTINUED) on the streams of the producers that cut
/// long payloads into fragments (see the [module documentation](self)); bits 16 to 31 of every
/// other stream, and bits 17 to 31 of a fragmenting one, are free for a protocol and are
/// documented by the decoder that sets them.
///
/// ```
/// use sdrk_proto::PacketFlags;
///
/// let f = PacketFlags::CRC_OK | PacketFlags::CORRECTED;
/// assert!(f.contains(PacketFlags::CRC_OK));
/// assert!(!f.contains(PacketFlags::CRC_FAIL));
/// assert_eq!(f.bits(), 5);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PacketFlags(pub u32);

impl PacketFlags {
    /// No flag set.
    pub const NONE: Self = Self(0);
    /// The checksum of the packet matched.
    pub const CRC_OK: Self = Self(1);
    /// The checksum of the packet did not match (only delivered when the decoder is asked to).
    pub const CRC_FAIL: Self = Self(2);
    /// Bits of the packet were corrected (by forward error correction or a checksum repair).
    pub const CORRECTED: Self = Self(4);
    /// The packet was cut short.
    pub const TRUNCATED: Self = Self(8);
    /// The payload continues in the next packet of the same index: a fragment of a payload
    /// longer than [`MAX_PACKET_BYTES`], every one but the last (bit 16; see the
    /// [module documentation](self)).
    pub const CONTINUED: Self = Self(1 << 16);

    /// The raw bits.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// The flags with the raw bits `bits` (every bit is kept).
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Whether every bit of `other` is set in `self`.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether no bit is set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The flags without the bits of `other`.
    ///
    /// ```
    /// use sdrk_proto::PacketFlags;
    /// let f = PacketFlags::CRC_OK | PacketFlags::CONTINUED;
    /// assert_eq!(f.without(PacketFlags::CONTINUED), PacketFlags::CRC_OK);
    /// ```
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl BitOr for PacketFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for PacketFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl fmt::Debug for PacketFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PacketFlags({:#x})", self.0)
    }
}

/// A byte message with a sample index and flags.
///
/// The payload is stored inline (at most [`MAX_PACKET_BYTES`]), so a packet is `Copy` and
/// needs no heap. The bytes after the payload are always zero, so two packets compare equal
/// exactly when index, flags and payload are equal.
///
/// ```
/// use sdrk_proto::{Packet, PacketFlags};
///
/// let p = Packet::new(1200, PacketFlags::CRC_OK, b"hello")?;
/// assert_eq!(p.data(), b"hello");
/// assert_eq!(p.len(), 5);
/// assert_eq!(p.index, 1200);
/// assert!(Packet::new(0, PacketFlags::NONE, &[0u8; 257]).is_err());
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Packet {
    /// Sample index at the decoder's input where the packet starts (decoders), or 0 (sources);
    /// a transmitting encoder ignores it.
    pub index: u64,
    /// Flags of the packet.
    pub flags: PacketFlags,
    len: u16,
    data: [u8; MAX_PACKET_BYTES],
}

impl Packet {
    /// The empty packet: index 0, no flags, no payload.
    pub const EMPTY: Self = Self {
        index: 0,
        flags: PacketFlags::NONE,
        len: 0,
        data: [0; MAX_PACKET_BYTES],
    };

    /// A packet with a copy of `data`.
    ///
    /// # Errors
    /// [`Error::TooLong`] when `data` has more than [`MAX_PACKET_BYTES`] bytes.
    pub fn new(index: u64, flags: PacketFlags, data: &[u8]) -> Result<Self> {
        let mut p = Self::EMPTY;
        let len = u16::try_from(data.len()).map_err(|_| too_long(data.len()))?;
        p.data
            .get_mut(..data.len())
            .ok_or_else(|| too_long(data.len()))?
            .copy_from_slice(data);
        p.len = len;
        p.index = index;
        p.flags = flags;
        Ok(p)
    }

    /// The payload.
    pub fn data(&self) -> &[u8] {
        self.data.get(..usize::from(self.len)).unwrap_or(&[])
    }

    /// The payload length in bytes.
    pub fn len(&self) -> usize {
        usize::from(self.len)
    }

    /// Whether the payload is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Default for Packet {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl fmt::Debug for Packet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Packet")
            .field("index", &self.index)
            .field("flags", &self.flags)
            .field("data", &self.data())
            .finish_non_exhaustive()
    }
}

fn too_long(len: usize) -> Error {
    Error::TooLong {
        len,
        max: MAX_PACKET_BYTES,
    }
}

/// Cuts `payload` into packets of at most [`MAX_PACKET_BYTES`] bytes (see the
/// [module documentation](self)): every packet has `index` and `flags`, every one but the last
/// also [`PacketFlags::CONTINUED`]. An empty payload is one empty packet.
///
/// ```
/// use sdrk_proto::packet::fragments;
/// use sdrk_proto::{PacketFlags, MAX_PACKET_BYTES};
/// let parts: Vec<_> = fragments(7, PacketFlags::NONE, &[1u8; 512]).collect::<Result<_, _>>()?;
/// assert_eq!(parts.len(), 2);
/// assert_eq!(parts[1].len(), 512 - MAX_PACKET_BYTES);
/// assert_eq!(fragments(7, PacketFlags::NONE, &[]).count(), 1);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn fragments(index: u64, flags: PacketFlags, payload: &[u8]) -> Fragments<'_> {
    Fragments {
        index,
        flags: flags.without(PacketFlags::CONTINUED),
        rest: payload,
        first: true,
    }
}

/// The packets of a payload, from [`fragments`].
#[derive(Debug, Clone)]
pub struct Fragments<'a> {
    index: u64,
    flags: PacketFlags,
    rest: &'a [u8],
    first: bool,
}

impl Iterator for Fragments<'_> {
    type Item = Result<Packet>;

    fn next(&mut self) -> Option<Result<Packet>> {
        if self.rest.is_empty() && !self.first {
            return None;
        }
        self.first = false;
        let (part, rest) = self.rest.split_at(self.rest.len().min(MAX_PACKET_BYTES));
        self.rest = rest;
        let mut flags = self.flags;
        if !rest.is_empty() {
            flags |= PacketFlags::CONTINUED;
        }
        Some(Packet::new(self.index, flags, part))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = if self.first {
            self.rest.len().div_ceil(MAX_PACKET_BYTES).max(1)
        } else {
            self.rest.len().div_ceil(MAX_PACKET_BYTES)
        };
        (n, Some(n))
    }
}

impl ExactSizeIterator for Fragments<'_> {}

/// A payload joined from its fragments by an [`Assembler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Joined<'a> {
    /// The index of the fragments.
    pub index: u64,
    /// The flags of the last fragment without [`PacketFlags::CONTINUED`];
    /// [`PacketFlags::TRUNCATED`] is added when the storage was too small for the payload.
    pub flags: PacketFlags,
    /// The payload: the bytes of all fragments in order (with
    /// [`Assembler::with_header`]: the header once, then the bytes after the header of every
    /// fragment).
    pub data: &'a [u8],
}

/// Joins the fragments of [`fragments`] into whole payloads, in caller storage (no heap).
///
/// A packet with another index than the payload in progress (or, with
/// [`Assembler::with_header`], another header) means that a fragment was lost: the payload in
/// progress is dropped and counted in [`Assembler::dropped`], and the packet starts a new one.
/// Bytes beyond the storage are dropped and the payload is marked [`PacketFlags::TRUNCATED`].
///
/// The packets carry no sequence number: without more, a lost first or middle fragment gives a
/// payload that is too short. With an expected length ([`Assembler::set_expected_len`]) a joined
/// payload of another length is dropped and counted instead of returned.
///
/// ```
/// use sdrk_proto::packet::{fragments, Assembler};
/// use sdrk_proto::PacketFlags;
/// let mut asm = Assembler::new([0u8; 1024]);
/// let a: Vec<_> = fragments(1, PacketFlags::NONE, &[5u8; 300]).collect::<Result<_, _>>()?;
/// let b: Vec<_> = fragments(2, PacketFlags::NONE, &[6u8; 10]).collect::<Result<_, _>>()?;
/// assert!(asm.push(&a[0]).is_none()); // the last fragment of payload 1 is lost
/// let j = asm.push(&b[0]).map(|j| (j.index, j.data.len()));
/// assert_eq!(j, Some((2, 10)));
/// assert_eq!(asm.dropped(), 1);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Assembler<S> {
    storage: S,
    header: usize,
    len: usize,
    truncated: bool,
    open: Option<u64>,
    dropped: u64,
    /// The bytes of the payload in progress, those beyond the storage included.
    full: usize,
    expected: Option<usize>,
}

impl<S: AsRef<[u8]> + AsMut<[u8]>> Assembler<S> {
    /// An assembler that holds payloads of up to `storage.len()` bytes.
    pub fn new(storage: S) -> Self {
        Self::with_header(storage, 0)
    }

    /// An assembler for fragments that each start with the same header of `header` bytes: the
    /// payload keeps the header of the first fragment once and the bytes after the header of
    /// every fragment; a fragment with another header belongs to another payload.
    ///
    /// ```
    /// use sdrk_proto::packet::Assembler;
    /// use sdrk_proto::{Packet, PacketFlags};
    /// let mut asm = Assembler::with_header([0u8; 64], 2);
    /// assert!(asm.push(&Packet::new(3, PacketFlags::CONTINUED, &[9, 9, 1, 2])?).is_none());
    /// let j = asm.push(&Packet::new(3, PacketFlags::NONE, &[9, 9, 3])?).map(|j| j.data.to_vec());
    /// assert_eq!(j, Some(vec![9, 9, 1, 2, 3]));
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub fn with_header(storage: S, header: usize) -> Self {
        Self {
            storage,
            header,
            len: 0,
            truncated: false,
            open: None,
            dropped: 0,
            full: 0,
            expected: None,
        }
    }

    /// Sets the length of every payload, or `None` (the default) for payloads of any length.
    ///
    /// With a length, a joined payload of another length means a lost first or middle fragment:
    /// it is dropped and counted in [`Assembler::dropped`], not returned. The length counts the
    /// bytes as [`Joined::data`] holds them (with [`Assembler::with_header`] the header once) and
    /// those beyond the storage, so a payload of the expected length that the storage cannot hold
    /// is still returned, marked [`PacketFlags::TRUNCATED`]. A change takes effect from the next
    /// payload that ends, the one in progress included; it can follow a change of the frame size
    /// at run time.
    ///
    /// ```
    /// use sdrk_proto::packet::{fragments, Assembler};
    /// use sdrk_proto::PacketFlags;
    /// let mut asm = Assembler::new([0u8; 1024]);
    /// asm.set_expected_len(Some(600));
    /// let parts: Vec<_> = fragments(1, PacketFlags::NONE, &[5u8; 600]).collect::<Result<_, _>>()?;
    /// assert!(asm.push(&parts[1]).is_none()); // the first fragment is lost
    /// assert!(asm.push(&parts[2]).is_none()); // 344 bytes, not 600: dropped
    /// assert_eq!(asm.dropped(), 1);
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub fn set_expected_len(&mut self, len: Option<usize>) {
        self.expected = len;
    }

    /// The length of every payload, if set by [`Assembler::set_expected_len`].
    pub fn expected_len(&self) -> Option<usize> {
        self.expected
    }

    /// Drops a payload in progress (not counted in [`Assembler::dropped`]).
    pub fn reset(&mut self) {
        self.len = 0;
        self.full = 0;
        self.truncated = false;
        self.open = None;
    }

    /// The payloads dropped because a fragment was lost (or, with an expected length, joined
    /// with another length), since construction.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Whether a payload is in progress.
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// Takes the next packet; returns the whole payload when `packet` is its last fragment.
    ///
    /// A packet shorter than the header is dropped with the payload in progress, both counted.
    /// With an expected length, a payload of another length is dropped and counted, and `None`
    /// returned.
    pub fn push(&mut self, packet: &Packet) -> Option<Joined<'_>> {
        let data = packet.data();
        let Some(head) = data.get(..self.header) else {
            if self.open.is_some() {
                self.dropped = self.dropped.saturating_add(1);
            }
            self.reset();
            self.dropped = self.dropped.saturating_add(1);
            return None;
        };
        let same = self.open == Some(packet.index)
            && self.storage.as_ref().get(..self.header) == Some(head);
        if self.open.is_some() && !same {
            self.dropped = self.dropped.saturating_add(1);
            self.reset();
        }
        let body = if self.open.is_none() {
            self.open = Some(packet.index);
            data
        } else {
            data.get(self.header..).unwrap_or(&[])
        };
        let store = self.storage.as_mut();
        let room = store.len().saturating_sub(self.len);
        let take = body.len().min(room);
        if let (Some(dst), Some(src)) = (store.get_mut(self.len..self.len + take), body.get(..take))
        {
            dst.copy_from_slice(src);
        }
        self.len += take;
        self.full = self.full.saturating_add(body.len());
        if take < body.len() {
            self.truncated = true;
        }
        if packet.flags.contains(PacketFlags::CONTINUED) {
            return None;
        }
        let mut flags = packet.flags.without(PacketFlags::CONTINUED);
        if self.truncated {
            flags |= PacketFlags::TRUNCATED;
        }
        let len = self.len;
        let full = self.full;
        self.reset();
        if self.expected.is_some_and(|e| e != full) {
            self.dropped = self.dropped.saturating_add(1);
            return None;
        }
        Some(Joined {
            index: packet.index,
            flags,
            data: self.storage.as_ref().get(..len).unwrap_or(&[]),
        })
    }
}
