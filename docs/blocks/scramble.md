# scramble

## Contract

- `ScrambleBlock<T>` (`C32`, `CQ15`, output type = input type) runs the kernel `scramble` through `Sdrk` once per `process` on at most `SCRAMBLE_CHUNK` (256) samples, limited by the output room. Sample `n` (from construction or `reset`) is multiplied by `exp(j 2π p[n] / 2^bits)` (the conjugate for `inverse`); `p[n]` is made of the next `bits` bits of the PRBS key `sdrk_proto::prbs::Prbs::new(key, seed)`, the first bit as the most significant bit of `p[n]`. The key runs on across calls and restarts from `seed` at `reset`; the indices do not depend on the cut of the stream.
- A scrambler and a descrambler with the same `key`, `seed` and `bits` that start at the same sample return the input exactly at `bits` 1 and 2 (`CQ15`: a component −32768 returns as −32767) and within the round-trip bounds of the kernel at `bits` 3 to 8. A public key whitens the spectrum and separates signals; it gives no secrecy.
- Ratio 1, delay 0, no storage.

## Decisions

- **B-scramble-1 `ScrambleConfig { bits, inverse, key, seed }` with `key` a `Poly`:** the choice `key` lists `prbs5`, `prbs7`, `prbs9`, `prbs10`, `prbs11`, `prbs15` in that order, default `prbs15`; all parameters are build parameters. The simplest mapping, without an enum that repeats `Poly`.
- **B-scramble-2 A seed whose low `n` bits are all zero is `InvalidParameter` of `seed`** (`invalid_value` in a flow); 0 and 32768 are `OutOfRange`. The check is in `validate`, `new`, `storage_bytes` and `rate_out`, not in `set`, as the key may change after the seed in a sequence of `set` calls.
- **B-scramble-3 The phase bytes of a call are a `[u8; 256]` field,** so `storage_bytes` is 0 and a call takes at most 256 samples; the struct stays well within the size of a primitive block, and the kernel is stateless and element-wise.
- **B-scramble-4 The indices are produced word-parallel:** the key sequence of `x^n + x^t + 1` also satisfies `s[i] = s[i − 2^j n] ^ s[i − 2^j t]`, so with the last 64 key bits in a window (the register of `Prbs` extended backwards, `2^j n ≤ 64`) the next `min(2^j t, 32)` bits come from two shifts and one XOR, split into the indices of four samples at a time with constant shifts, one const-generic path per `bits`. The bits and indices a call does not use are kept for the next call (`reset` drops them), so the indices equal those of `Prbs::next_bit`.
- **B-scramble-5 No SIMD path for the index production:** the key bits come from a serial LFSR, one shift-XOR step per up to 32 bits, and at `bits` 8 the split is a byte swap.
- **B-scramble-6 The PRBS start value is `seed`,** the name it has in `correlate`: one name per meaning, renamed without an alias (R038).

## Forms tried

- A 32-bit draw of `Prbs::next_bits` per group of indices (commit 9eb81c71): several times the cost of the word-parallel form.
