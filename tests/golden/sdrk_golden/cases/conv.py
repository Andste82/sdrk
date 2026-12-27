"""Cases of the convolutional codes: ``viterbi`` (with the encoder ``convolutional_encode``),
the generic Fibonacci register ``lfsr`` and the bit-serial CRC ``crc_bits``.

Written from the standards (R126), independently of the Rust code; exact integers throughout.

- **Code** (``docs/kernels/viterbi.md``): bit ``j`` of a generator is the coefficient of
  ``D^j``; the register after input ``u`` in state ``s`` is ``r = (s << 1) | u``, output ``i``
  the parity of ``g_i & r`` XOR bit ``i`` of ``inverted``; the encoder starts in state 0, the
  input carries the ``k - 1`` zero tail bits. TETRA: EN 300 392-2 V3.8.1, clause 8.2.3.1.1,
  ``G1 = 1 + D + D^4``, ``G2 = 1 + D^2 + D^3 + D^4``, ``G3 = 1 + D + D^2 + D^4``,
  ``G4 = 1 + D + D^3 + D^4``; ``K7_R2`` 171, 133 octal and the DAB mother code 133, 171, 145,
  133 octal (EN 300 401, clause 11.1), written with the current bit as the most significant
  tap.
- **Decoder**: the textbook exact-integer Viterbi decoder. The branch metric of a branch with
  the outputs ``c_i`` is ``sum (2 c_i - 1) q_i``; the start metrics are 0 for state 0 and
  ``-B``, ``B = 2 (k - 1) n 128 + 1``, for every other state; the predecessors of ``s'`` are
  ``p0 = s' >> 1`` and ``p1 = p0 | 2^(k-2)``, the decision bit 1 where the path through ``p1``
  is strictly better (a tie selects ``p0``), packed as bit ``s & 31`` of word ``s >> 5``; the
  traceback starts in state 0 after the last step, the decoded bit of a step is bit 0 of the
  state after it. ``margin`` is the metric of state 0 at the end minus the best other one.
- **Soft input**: ``amplitude (2 c - 1)`` plus Gaussian noise, rounded to the nearest integer
  (ties to even) and clamped to ``-128 ... 127``; 0 is an erasure.
- **Puncturing** (EN 300 392-2, clause 8.2.3.1.2, rate 2/3): ``k = 8 ((i - 1) div 3) +
  P(i - 3 ((i - 1) div 3))``, ``P = (1, 2, 5)``; the depunctured mother code carries the received
  values at their positions and 0 elsewhere.
- **LFSR** (EN 300 392-2, formula 8.41): ``p(k) = sum_{i=1..32} c_i p(k - i) mod 2`` from the
  history ``p(-1) ... p(-32)``.
- **CRC** (EN 300 392-2, clause 8.2.3.3, formulas 8.14 to 8.18) as polynomial arithmetic over
  GF(2): ``M(X) = sum b1(i) X^(K1 - i)``, ``F(X) = (X^16 M(X) + X^K1 sum_{i=0..15} X^i) mod
  G(X)``, ``G(X) = X^16 + X^12 + X^5 + 1``, the parity bits the complemented coefficients of
  ``F``, highest first.
"""

import numpy as np

from ..registry import Array, case

# Generators in the bit convention (bit j the coefficient of D^j).
TETRA = (5, [0b10011, 0b11101, 0b10111, 0b11011])


def reverse(g, k):
    """The ``k`` bits of the octal generator ``g`` reversed (current bit most significant)."""
    return int(format(g, f"0{k}b")[::-1], 2)


K7_R2 = (7, [reverse(0o171, 7), reverse(0o133, 7)])
DAB = (7, [reverse(0o133, 7), reverse(0o171, 7), reverse(0o145, 7), reverse(0o133, 7)])
K3_R2 = (3, [reverse(0o7, 3), reverse(0o5, 3)])
# A code of rate 1/4 with K = 9 (bits 0 and 8 set in every generator).
K9_R4 = (9, [0o463, 0o535, 0o733, 0o745])


def outputs(gens, r):
    """The output bits of the register ``r``."""
    return [bin(g & r).count("1") & 1 for g in gens]


def encode(k, gens, bits):
    """The encoder from state 0: ``n`` bits per input bit."""
    state, out = 0, []
    for u in bits:
        r = (state << 1) | int(u)
        out += outputs(gens, r)
        state = r & ((1 << (k - 1)) - 1)
    return out


def decode(k, gens, soft):
    """The exact-integer decoder: (output bits, packed decision words, margin)."""
    n = len(gens)
    states = 1 << (k - 1)
    half = states // 2
    words = (states + 31) // 32
    b = 2 * (k - 1) * n * 128 + 1
    metric = [0] + [-b] * (states - 1)
    steps = len(soft) // n
    dec = []
    for t in range(steps):
        q = [int(v) for v in soft[n * t:n * t + n]]
        new = [0] * states
        w = [0] * words
        for s in range(states):
            u = s & 1
            p0 = s >> 1
            p1 = p0 | half
            m = []
            for p in (p0, p1):
                c = outputs(gens, (p << 1) | u)
                m.append(metric[p] + sum((2 * ci - 1) * qi for ci, qi in zip(c, q)))
            if m[1] > m[0]:
                new[s] = m[1]
                w[s >> 5] |= 1 << (s & 31)
            else:
                new[s] = m[0]
        metric = new
        dec += w
    margin = metric[0] - max(metric[1:])
    out = [0] * steps
    state = 0
    for t in range(steps - 1, -1, -1):
        out[t] = state & 1
        d = (dec[t * words + (state >> 5)] >> (state & 31)) & 1
        state = (state >> 1) | (d << (k - 2))
    return out, dec, margin


def quantise(x):
    """Round to the nearest integer, ties to even, and clamp to ``-128 ... 127``."""
    return np.clip(np.rint(x), -128, 127).astype(np.int64)


def soft_of(code_bits, amplitude, sigma, rng):
    """The soft values of the code bits with Gaussian noise of ``sigma``."""
    c = np.array(code_bits, dtype=np.float64)
    x = amplitude * (2 * c - 1)
    if sigma:
        x = x + rng.normal(0.0, sigma, len(c))
    return quantise(x)


def puncture_mask(mother_len):
    """The kept positions (0-based) of the TETRA rate 2/3 rule over ``mother_len`` bits."""
    p = (1, 2, 5)
    kept = []
    i = 1
    while True:
        k = 8 * ((i - 1) // 3) + p[i - 3 * ((i - 1) // 3) - 1]
        if k > mother_len:
            break
        kept.append(k - 1)
        i += 1
    return kept


def make(code, steps, amplitude, sigma, rng, note, puncture=False, extremes=False):
    k, gens = code
    n = len(gens)
    bits = list(rng.integers(0, 2, steps - (k - 1))) + [0] * (k - 1)
    coded = encode(k, gens, bits)
    soft = soft_of(coded, amplitude, sigma, rng)
    if puncture:
        kept = set(puncture_mask(len(coded)))
        soft = np.array([v if i in kept else 0 for i, v in enumerate(soft)], dtype=np.int64)
    if extremes:
        pos = rng.choice(len(soft), 16, replace=False)
        soft[pos[:8]] = -128
        soft[pos[8:]] = 127
        assert (soft == -128).any() and (soft == 127).any()
    out, dec, margin = decode(k, gens, soft)
    if sigma == 0 and not puncture:
        assert out == [int(b) for b in bits]
    words = np.array(dec, dtype=np.uint32).view(np.int32)
    return dict(
        params={
            "k": k,
            "generators": [int(g) for g in gens],
            "inverted": 0,
            "steps": steps,
            "amplitude": amplitude,
            "sigma": sigma,
            "margin": int(margin),
            "erased": int((soft == 0).sum()),
        },
        arrays={
            "bits": Array("u8", np.array(bits, dtype=np.uint8)),
            "coded": Array("u8", np.array(coded, dtype=np.uint8)),
            "soft": Array("i8", soft),
            "decisions": Array("i32", words),
            "output": Array("u8", np.array(out, dtype=np.uint8)),
        },
        tolerance={"class": "bit_exact"},
        model="int",
        notes=f"viterbi_zero_tail: {note}; bits are the input with the k - 1 zero tail bits, "
        "coded the encoder output from state 0, soft the quantised received values (0 an "
        "erasure), decisions the packed decision words of every step (u32 bit patterns stored "
        "as i32), output the decoded bits of every step, margin in params; exact-integer "
        "textbook decoder with the start metrics and the tie rule of docs/kernels/viterbi.md",
    )


@case(kernel="viterbi", name="tetra_clean", seed=910)
def tetra_clean(rng):
    return make(TETRA, 80, 100, 0, rng, "TETRA (K = 5, rate 1/4), 80 steps, +-100, no noise")


@case(kernel="viterbi", name="tetra_noisy", seed=911)
def tetra_noisy(rng):
    return make(TETRA, 80, 32, 40, rng, "TETRA, 80 steps, +-32 plus noise sigma 40, clamped")


@case(kernel="viterbi", name="tetra_punctured", seed=912)
def tetra_punctured(rng):
    return make(
        TETRA,
        80,
        64,
        30,
        rng,
        "TETRA, 80 steps, +-64 plus noise sigma 30, the rate 2/3 puncturing of clause "
        "8.2.3.1.2 depunctured (200 of 320 erased)",
        puncture=True,
    )


@case(kernel="viterbi", name="k7_r2", seed=913)
def k7_r2(rng):
    return make(K7_R2, 512, 64, 50, rng, "K7_R2 (171, 133 octal), 512 steps, +-64, sigma 50")


@case(kernel="viterbi", name="k7_r4", seed=914)
def k7_r4(rng):
    return make(
        DAB,
        256,
        64,
        60,
        rng,
        "the DAB mother code (133, 171, 145, 133 octal), 256 steps, +-64, sigma 60",
    )


@case(kernel="viterbi", name="k3_r2", seed=915)
def k3_r2(rng):
    return make(
        K3_R2, 128, 100, 60, rng, "K = 3 (7, 5 octal), 128 steps, +-100, sigma 60, -128 and "
        "127 included", extremes=True
    )


@case(kernel="viterbi", name="k9_r4", seed=915)
def k9_r4(rng):
    return make(
        K9_R4, 128, 100, 60, rng, "K = 9, rate 1/4 (generators 463, 535, 733, 745 octal in the "
        "bit convention), 128 steps, +-100, sigma 60, -128 and 127 included", extremes=True
    )


# x^32 + x^26 + x^23 + x^22 + x^16 + x^12 + x^11 + x^10 + x^8 + x^7 + x^5 + x^4 + x^2 + x + 1
LFSR_TAPS = [1, 2, 4, 5, 7, 8, 10, 11, 12, 16, 22, 23, 26, 32]


@case(kernel="lfsr", name="degree32", seed=917)
def lfsr_degree32(rng):
    history = [int(b) for b in rng.integers(0, 2, 32)]  # p(-1) ... p(-32)
    p = {-(i + 1): history[i] for i in range(32)}
    seq = []
    for k in range(432):
        p[k] = sum(p[k - i] for i in LFSR_TAPS) % 2
        seq.append(p[k])
    taps = sum(1 << i for i in LFSR_TAPS)
    word = sum(b << i for i, b in enumerate(history))
    return dict(
        params={
            "degree": 32,
            "taps_hex": f"{taps:x}",
            "history_hex": f"{word:08x}",
        },
        arrays={"bits": Array("u8", np.array(seq, dtype=np.uint8))},
        tolerance={"class": "bit_exact"},
        model="int",
        notes="Lfsr: the first 432 bits p(0) ... p(431) of formula 8.41 of EN 300 392-2 with "
        "the connection polynomial of degree 32 of taps_hex (bit i the coefficient c_i) and the "
        "history of history_hex (bit i - 1 is p(-i)); exact",
    )


def crc_tetra_model(bits):
    """The parity bits of formulas 8.14 to 8.18, highest coefficient first."""
    k1 = len(bits)
    m = 0
    for i, b in enumerate(bits, start=1):
        m |= int(b) << (k1 - i)
    num = (m << 16) ^ (0xFFFF << k1)
    g = (1 << 16) | (1 << 12) | (1 << 5) | 1
    while num.bit_length() > 16:
        num ^= g << (num.bit_length() - 17)
    return [1 - ((num >> (15 - j)) & 1) for j in range(16)]


@case(kernel="crc_bits", name="tetra", seed=917)
def crc_tetra(rng):
    lengths = [1, 7, 8, 30, 60, 124, 268, 432]
    msgs = [list(rng.integers(0, 2, n)) for n in lengths]
    parity = [crc_tetra_model(m) for m in msgs]
    return dict(
        params={"lengths": lengths},
        arrays={
            "bits": Array("u8", np.array([b for m in msgs for b in m], dtype=np.uint8)),
            "parity": Array("u8", np.array([b for p in parity for b in p], dtype=np.uint8)),
        },
        tolerance={"class": "bit_exact"},
        model="int",
        notes="tetra::CRC (CRC-16/GENIBUS): messages of the lengths K1 of params one after another in bits, "
        "parity their 16 parity bits each, highest coefficient first, by formulas 8.14 to 8.18 "
        "of EN 300 392-2 as polynomial arithmetic over GF(2); exact",
    )
