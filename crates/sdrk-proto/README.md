# sdrk-proto

The protocol logic of SDRk, without signal processing: digital modes end in bytes, and a decoder turns bits into `Packet`s, an encoder packets back into bits. The packet type, CRCs (table-driven per byte, and bit-serial over any number of bits with `crc_bits` and a `CrcSpec`; named by the CRC catalogue of Greg Cook, or by width and polynomial where the catalogue has none, never by a protocol), a test framing, PN9 whitening, the PRBS generators of bit error rate tests, RDS, NRZI and HDLC with the AX.25 address header, Mode S (ADS-B), Morse code, the bit helpers of forward error correction (a generic Fibonacci LFSR with the additive scrambler in `lfsr`, the multiplicative block interleaver and the index puncturing of a mother code in `fec`), the pulse trains, slicers and sensor readings of short-range devices, and the numbers and the phase reference symbol of DAB. `no_std`, heap-free; depends on `sdrk-io` only. No features.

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

`fec` also has the generic forms of channel coding part 2: the pattern puncturing `PatternPuncture` (segments of up to 32 bits applied `repeat` times, then padding; `PatternCursor` walks a stream block after block), the convolutional interleaver `DelayLineInterleaver` over `DelayLines` (`linear`, `bit_reverse` or a list; the deinterleaver takes `inverse`), and the block interleavers `RowColumnInterleaver` and `TableInterleaver`. The protocols choose their presets: `dab` (EN 300 401: the vectors `PI_1` to `PI_24` and `PI_X` of clause 11.1.2, the FIC profile of clause 11.2, the EEP profiles of clause 11.3.2 and the 64 UEP entries of clause 11.3.1, the time interleaving of clause 12, the energy dispersal of clause 10) and `dvb` (EN 300 744: the code rates of clause 4.3.3 on `K7_R2`, the outer interleaver of clause 4.3.2, the energy dispersal of clause 4.3.1). The generic kinds of `sdrk-blocks` take them as parameters (`PunctureConfig::set_profile`, `AdditiveScrambleConfig::set_register`) and name none of them.

`bit_fields` reads messages by description tables: a `Table` lists the elements of a message (numbers, flags, texts in a character set, lengths, repetitions, choices), `parse` writes one flat JSON object per element of the innermost repetition, and what a table does not know leaves as `raw`. `dab::FIB` is the table of the fast information blocks of DAB (EN 300 401 clauses 5.2, 6 and 8.1: FIG 0/0, 0/1, 0/2, 0/3, 0/10, 0/13, 0/17, 0/18, 0/19, 1 and 2) with the character sets of TS 101 756; the block `bitfield_parse` of `sdrk-blocks` runs it.

For the OFDM side `dab` has the numbers of transmission mode I (`MODE_I`, EN 300 401 clause 14.2 and the frequency interleaving of clause 14.6.1) and its phase reference symbol `PRS` (clause 14.3.2): the values per carrier (`value`, `quarter_turns`) and per lane of a step in the order of the FFT (`lane`), the step with which a differential modulator starts a frame.

```rust
use sdrk_proto::dab::{MODE_I, PRS};

// Carrier -1 lies on the last lane; a value is `[re, im]`.
assert_eq!(PRS.value(-1), [1.0, 0.0]);
assert_eq!(PRS.lane(MODE_I.fft_size - 1), PRS.value(-1));
```

A payload above `MAX_PACKET_BYTES` travels as fragments (R129): `packet::fragments` cuts it into packets of the same index, every one but the last flagged `PacketFlags::CONTINUED` (bit 4), and `packet::Assembler` joins them in caller storage; a fragment lost at the end of a payload drops the payload and is counted. A lost first or middle fragment shows only in the length: with `Assembler::set_expected_len` (payloads of a fixed length, such as the frames of a sub-channel) a join of another length is dropped and counted too. `pulses` uses them (`Assembler::with_header` keeps its header once).

```rust
use sdrk_proto::dab::{self, EepProfile};
use sdrk_proto::fec::DelayLines;
use sdrk_proto::packet::{fragments, Assembler};
use sdrk_proto::PacketFlags;

// EEP 3-A at 96 kbit/s: 72 capacity units of 64 bits per logical frame.
let p = dab::eep(EepProfile::A3, 72)?;
assert_eq!((p.mother_len(), p.coded_len()), (4 * (2304 + 6), 72 * 64));
assert_eq!(DelayLines::bit_reverse(16)?.delays()[..4], [0, 8, 4, 12]);
// A decoded logical frame of 288 bytes as two packets, joined again.
let mut asm = Assembler::new([0u8; 1152]);
let mut joined = 0;
for part in fragments(9, PacketFlags::CRC_OK, &[7u8; 288]) {
    if let Some(j) = asm.push(&part?) {
        joined = j.data.len();
    }
}
assert_eq!(joined, 288);
# Ok::<(), sdrk_proto::Error>(())
```
