# bit_scramble

`bit_scramble` and `bit_descramble` are a symmetric pair; what they share stands here.

## Contract

- No kernel. `f32` soft bits in and out, one per bit (above 0 is a 1): the self-synchronizing (multiplicative) scrambler of the polynomial `1 + x^-b + x^-a` of `polynomial`. With `m` the bits per symbol of `constellation`, the delays are `A = a m` and `B = b m` bits (`BitScrambleConfig::delays`); the scrambler sends `s[n] = x[n] ^ s[n - A] ^ s[n - B]`, its register holding the bits it sends. The registers of both blocks start at zero and after `reset`.
- The output sample is the input sample with its sign bit flipped where the parity of the register is 1, so the magnitude (the reliability of a soft bit) stays and no arithmetic is done; a 0 or NaN input stays 0 or NaN and counts as a 0 bit.
- The register is a ring of the last `A` soft bits from the storage (`A` `f32`, at most 580). Constant ratio 1, delay 0, `min_input` 1; the result does not depend on how the input is cut. `process_in_place(data)` does the same on one buffer.

## Decisions

- **B-bit_scramble-1 A self-synchronizing scrambler of established trinomials** over the whole bit stream (preamble, sync word, payload and idle signal): `x23_x18` (`1 + x^-18 + x^-23`, the call mode of ITU-T V.32, V.32bis and V.34, the default), `x23_x5` (their answer mode), `x17_x12` (the G3RUH 9600 bd packet radio scrambler), `x58_x39` (64b/66b of IEEE 802.3 clause 49). A scrambled stream gives a blind equalizer random symbols, on which it converges; a self-synchronizing scrambler needs no frame reference, and the trinomial of V.32 to V.34 is long and widely used. The whitening of `frame_encode` and `frame_decode` stays as it is.
- **B-bit_scramble-2 The delays count symbols of `constellation`** (`bpsk`: the plain bit scrambler): bit `k` of a symbol is scrambled with bit `k` of the symbols `a` and `b` before it. A quarter turn of a square Gray constellation is an affine map over GF(2) on the bits of each symbol (`rotate_group`); with delays in whole symbols it acts on each of the three terms alike and its constant cancels, so it commutes with the descrambler, and `frame_decode` with `rotations` `four` behind the descrambler finds the frames at every lock position of the carrier loop. `qam_frame_encode` and `qam_frame_decode` pass their `constellation` on unchanged.
- **B-bit_scramble-3 The element-wise form, chosen by cycles:** a call reads the ring for its first `A` bits and its own input after them, so the bulk is one loop over slices with the hard bits as sign bits (a comparison and two `xor` per bit), which the compiler vectorizes; the scrambler runs it in pieces of `B` bits rounded down to whole vectors of 8, as far as its feedback reaches. It keeps the soft values, and its result is that of the bit model on every level.
- **B-bit_scramble-4 The scrambler is on in the QAM flows:** `qam16_transmitter` runs the default `multiplicative` with `x23_x18`, as `qam_frame_encode` does by default.

## Forms tried

- The hard bits packed into 64-bit words, the parity of two words of a ring of 1024 bits (commit babcca2d): several times slower than the element-wise form.
- A scrambler that copied its input into the output before working in place (commit babcca2d, measured again with the vector copies of glibc in CI run 52154793484): 9 to 49 % slower at every level with vectors, the copy one more pass over the call.
- Pieces of 18 bits with a division per bit of the ring (commit babcca2d): slower than pieces of `B` bits.
