# sdrk-proto

The protocol logic of SDRk, without signal processing: digital modes end in bytes, and a decoder turns bits into `Packet`s, an encoder packets back into bits. The packet type, CRCs (table-driven per byte, and bit-serial over any number of bits with `crc_bits` and a `CrcSpec`; named by the CRC catalogue of Greg Cook, or by width and polynomial where the catalogue has none, never by a protocol), a test framing, PN9 whitening, the PRBS generators of bit error rate tests, RDS, NRZI and HDLC with the AX.25 address header, Mode S (ADS-B), Morse code, the bit helpers of forward error correction (a generic Fibonacci LFSR with the additive scrambler in `lfsr`, the multiplicative block interleaver and the index puncturing of a mother code in `fec`), and the pulse trains, slicers and sensor readings of short-range devices. `no_std`, heap-free; depends on `sdrk-io` only. No features.

```rust
use sdrk_proto::{crc, frame, Packet, PacketFlags, MAX_PACKET_BYTES};

let p = Packet::new(0, PacketFlags::NONE, b"123456789")?;
assert_eq!(crc::crc16_ibm_3740(p.data()), 0x29B1);
assert!(p.len() <= MAX_PACKET_BYTES);
assert_eq!(frame::frame_bits(p.len(), 4), 8 * (4 + 4 + 1 + 9 + 2));
# Ok::<(), sdrk_proto::Error>(())
```

The sensor protocols come from public descriptions and from a protocol fact document about the `rtl_433` decoders, written by a third party: only facts are used, nothing is copied, and every value is checked against what `rtl_433` prints for the trains of `sensor_iq generate`. The `model` of a reading is the string `rtl_433` prints; the decoder names (`wh2`, `nexus`, ...) are short and internal. Not decoded: `wh43`, `wh46` and `ws68` (`rtl_433` does not decode frames built from the fact document, so they cannot be checked), `wh52` and `wn20` (not in `rtl_433`), `wh31l` (its text `state` has no field in `Reading`).

The bit helpers of the convolutional codes (`lfsr`, `fec`, `crc_bits`) are written from the standards (EN 300 392-2: formula 8.41 of the LFSR, clauses 8.2.4.1 and 8.2.3.1.2 to 8.2.3.1.6 of the interleaver and the puncturing, clause 8.2.3.3 of the CRC); the decoder they serve is the kernel `viterbi` (`docs/kernels/viterbi.md`). The generic helpers and kernels name their presets by their mathematics; each protocol chooses its own in its module: `tetra` (the mother code of EN 300 392-2 clause 8.2.3.1.1 and the CRC, CRC-16/GENIBUS, of clause 8.2.3.3), `dab` (the mother code of EN 300 401 clause 11.1) and `adsb` (the parity of Mode S). The mother codes are a constraint length and generators for `ConvCode::new` of `sdrk-core`, on which this crate does not depend.

```rust
use sdrk_proto::crc::{crc_bits, CrcSpec};
use sdrk_proto::fec::{IndexPuncture, MultiplicativeInterleaver};
use sdrk_proto::lfsr::{Lfsr, additive_scramble_bits};

// The CRC of TETRA (CRC-16/GENIBUS) over 4 bits, highest coefficient first.
assert_eq!(sdrk_proto::tetra::CRC, CrcSpec::CRC16_GENIBUS);
let parity = crc_bits(&sdrk_proto::tetra::CRC, &[1, 0, 1, 1]);
assert!(parity <= 0xFFFF);
// TETRA rate 2/3: keep the mother bits 1, 2 and 5 of every 8.
let p = IndexPuncture::new(&[1, 2, 5], 8, None)?;
assert_eq!(p.mother_index(3), 8);
let il = MultiplicativeInterleaver::new(120, 11)?;
assert_eq!(il.k(), 120);
let mut bits = [0u8; 8];
additive_scramble_bits(&mut Lfsr::new(5, 1 << 5 | 1 << 3, 1)?, &mut bits);
# Ok::<(), sdrk_proto::Error>(())
```
