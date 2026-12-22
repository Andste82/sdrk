# sdrk-proto

The protocol logic of SDRk, without signal processing: digital modes end in bytes, and a decoder turns bits into `Packet`s, an encoder packets back into bits. The packet type, CRCs, a test framing, PN9 whitening, the PRBS generators of bit error rate tests, RDS, NRZI and HDLC with the AX.25 address header, Mode S (ADS-B), Morse code, and the pulse trains, slicers and sensor readings of short-range devices. `no_std`, heap-free; depends on `sdrk-io` only. No features.

```rust
use sdrk_proto::{crc, frame, Packet, PacketFlags, MAX_PACKET_BYTES};

let p = Packet::new(0, PacketFlags::NONE, b"123456789")?;
assert_eq!(crc::crc16_ccitt_false(p.data()), 0x29B1);
assert!(p.len() <= MAX_PACKET_BYTES);
assert_eq!(frame::frame_bits(p.len(), 4), 8 * (4 + 4 + 1 + 9 + 2));
# Ok::<(), sdrk_proto::Error>(())
```
