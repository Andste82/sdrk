# correlate

## Contract

- `y[n] = sum_k conj(r[k]) x[n - L + 1 + k]` with the kernel `xcorr_fft`: a reference `r` of `L` samples that starts at input index `m` peaks at output `m + L - 1`, the delay `L - 1`.
- The reference of the configuration is one period of `Prbs::new(code, seed)` (`sdrk_proto::prbs`): chip `i` is the `i`-th `next_bit` `b` as `1 - 2b`, imaginary part 0, each chip repeated `samples_per_chip` times, so `L = (2^n - 1) samples_per_chip`. `CorrelateBlock::with_reference(&reference, fft_size, storage)` takes any `C32` reference (Rust API only); its `code`, `seed` and `samples_per_chip` read as `InvalidParameter`.
- A call runs the whole transform blocks of `B = N - L + 1` samples that fit the input and the output room; the rest of the input is not consumed, and an output room below `B` gives nothing. `min_input` is `B`.

## Decisions

- **B-correlate-1 The spectrum is built in the scratch.** The block writes the reference into the scratch of the kernel, the taps `h[k] = conj(r[L - 1 - k])` into its first `L` values, their spectrum with `xcorr_spectrum` over the FFT of `Sdrk` into the spectrum buffer, and builds the state with `XcorrFftState::from_spectrum`; it keeps no reference and no taps. The scratch has room for both (`N >= 2 L`), so the block needs no storage beyond the kernel's and equals the kernel built with `new` over `Sdrk` bit for bit; the conjugation is written for the PRBS reference too, so both constructors take one path. The parameter is `seed`, as in `scramble` (one name, one meaning).
- **B-correlate-2 The FFT size.** `fft_size` 0 is the smallest power of two of at least `4 L`, clamped to 16 … 65536; any other value must be a power of two from 16 to 65536 (`InvalidParameter`) and at least `2 L`. A size below `2 L`, and the automatic size of an `L` above 32768, is `OutOfRange` of `fft_size` with the required size (the smallest power of two of at least `2 L` and 16) as `min`, which a flow reports as `invalid_value` naming that size: `InvalidParameter` carries only a static text. The automatic `4 L` costs less per sample than `2 L` at about twice the memory, and a larger size saves little more at many times the memory.
- **B-correlate-3 No time-domain taps.** The kind reports 0 taps, so `max_taps_per_node` does not apply: the correlator runs in the frequency domain, its cost and memory are in the figures of the kind, and with `L` as taps the default limit would reject `prbs15`, and `prbs11` from 8 samples per chip.
