"""Cases of channel coding part 2 (``fec``): the puncturing profiles of DAB and DVB-T, the
delay-line interleavers and the energy-dispersal sequences.

Written from the standards (R126), independently of the Rust code; exact integers throughout.

- **Puncturing vectors** (EN 300 401 V2.1.1, clause 11.1.2, table 29): ``PI_1`` to ``PI_24``
  of 32 bits, ``8 + i`` ones, the first bit applied to the first mother bit; ``PI_X``, the 24
  mother bits of the tail, 12 kept. A block of 128 mother bits applies its vector 4 times.
- **FIC** (clause 11.2, transmission mode I): 21 blocks with ``PI_16``, 3 with ``PI_15``, the
  tail with ``PI_X``: 3096 mother bits, 2304 coded bits.
- **EEP** (clause 11.3.2, tables 9 and 10): set A (``8n`` kbit/s) 1-A ``L1 = 6n - 3`` blocks
  with ``PI_24``, ``L2 = 3`` with ``PI_23`` (size ``12n``); 2-A ``2n - 3`` with ``PI_14``,
  ``4n + 3`` with ``PI_13`` (``8n``; for ``n = 1``: 5 with ``PI_13``, 1 with ``PI_12``); 3-A
  ``6n - 3`` with ``PI_8``, 3 with ``PI_7`` (``6n``); 4-A ``4n - 3`` with ``PI_3``, ``2n + 3``
  with ``PI_2`` (``4n``). Set B (``32n`` kbit/s) ``L1 = 24n - 3``, ``L2 = 3`` with ``PI_10``,
  ``PI_9`` (1-B, ``27n``), ``PI_6``, ``PI_5`` (2-B, ``21n``), ``PI_4``, ``PI_3`` (3-B, ``18n``),
  ``PI_2``, ``PI_1`` (4-B, ``15n``). Then the tail.
- **UEP** (clause 11.3.1, table 8): ``L1 ... L4`` blocks with ``PI1 ... PI4``, the tail and the
  padding bits after it.
- The generator checks every profile against the size tables: ``(L1 + ... + L4) 128 + 24`` mother
  bits are ``4 (24 R + 6)`` for the bit rate ``R`` in kbit/s, the coded bits with the padding
  are the size in capacity units times 64 (clause 6.2.1).
- **DVB-T** (EN 300 744 V1.6.1, clause 4.3.3, table 2) on the mother code 171, 133 octal (X, Y):
  1/2 ``X: 1, Y: 1``; 2/3 ``X: 10, Y: 11``; 3/4 ``X: 101, Y: 110``; 5/6 ``X: 10101, Y: 11010``;
  7/8 ``X: 1000101, Y: 1111010``, the pattern over the mother bits ``X1 Y1 X2 Y2 ...``.
- **Time interleaving** (EN 300 401, clause 12): bit ``i`` of logical frame ``r`` leaves in
  frame ``r + D(i mod 16)``, ``D(b)`` the 4 bits of ``b`` reversed; the deinterleaver delays by
  ``15 - D``, so every bit leaves 15 frames later; positions not yet filled are erasures (0).
- **Outer interleaver** (EN 300 744, clause 4.3.2, figure 4): 12 branches, branch ``j`` a FIFO of
  ``17 j`` bytes, the commutator one branch per byte: byte ``p`` leaves ``12 17 (p mod 12)``
  bytes later; the deinterleaver uses ``11 - j``, every byte leaves 2244 bytes later.
- **Energy dispersal**: DAB (EN 300 401, clause 10): the PRBS of ``x^9 + x^5 + 1``, the 9 stages
  all ones at the start, the output the XOR of stages 5 and 9, shifted into stage 1. DVB-T (EN
  300 744, clause 4.3.1): ``1 + x^14 + x^15``, the stages 1 to 15 loaded with
  ``100101010000000``, the output the XOR of stages 14 and 15, shifted into stage 1.
"""

import numpy as np

from ..registry import Array, case

# EN 300 401, table 29: PI_1 ... PI_24, the first bit applied first.
PI = [
    "1100 1000 1000 1000 1000 1000 1000 1000",
    "1100 1000 1000 1000 1100 1000 1000 1000",
    "1100 1000 1100 1000 1100 1000 1000 1000",
    "1100 1000 1100 1000 1100 1000 1100 1000",
    "1100 1100 1100 1000 1100 1000 1100 1000",
    "1100 1100 1100 1000 1100 1100 1100 1000",
    "1100 1100 1100 1100 1100 1100 1100 1000",
    "1100 1100 1100 1100 1100 1100 1100 1100",
    "1110 1100 1100 1100 1100 1100 1100 1100",
    "1110 1100 1100 1100 1110 1100 1100 1100",
    "1110 1100 1110 1100 1110 1100 1100 1100",
    "1110 1100 1110 1100 1110 1100 1110 1100",
    "1110 1110 1110 1100 1110 1100 1110 1100",
    "1110 1110 1110 1100 1110 1110 1110 1100",
    "1110 1110 1110 1110 1110 1110 1110 1100",
    "1110 1110 1110 1110 1110 1110 1110 1110",
    "1111 1110 1110 1110 1110 1110 1110 1110",
    "1111 1110 1110 1110 1111 1110 1110 1110",
    "1111 1110 1111 1110 1111 1110 1110 1110",
    "1111 1110 1111 1110 1111 1110 1111 1110",
    "1111 1111 1111 1110 1111 1110 1111 1110",
    "1111 1111 1111 1110 1111 1111 1111 1110",
    "1111 1111 1111 1111 1111 1111 1111 1110",
    "1111 1111 1111 1111 1111 1111 1111 1111",
]
PI_X = "1100 1100 1100 1100 1100 1100"

# EEP: name, capacity units per n, kbit/s per n, (L1, PI1, L2, PI2) as a function of n.
EEP = [
    ("1a", 12, 8, lambda n: (6 * n - 3, 24, 3, 23)),
    ("2a", 8, 8, lambda n: (5, 13, 1, 12) if n == 1 else (2 * n - 3, 14, 4 * n + 3, 13)),
    ("3a", 6, 8, lambda n: (6 * n - 3, 8, 3, 7)),
    ("4a", 4, 8, lambda n: (4 * n - 3, 3, 2 * n + 3, 2)),
    ("1b", 27, 32, lambda n: (24 * n - 3, 10, 3, 9)),
    ("2b", 21, 32, lambda n: (24 * n - 3, 6, 3, 5)),
    ("3b", 18, 32, lambda n: (24 * n - 3, 4, 3, 3)),
    ("4b", 15, 32, lambda n: (24 * n - 3, 2, 3, 1)),
]
# The sizes of every EEP profile: n = 1, 2 and the largest n of a sub-channel of 864 units at
# most (and 72 at most for set A, 1152 kbit/s at most for set B).
EEP_N = {"1a": (1, 2, 72), "2a": (1, 2, 108), "3a": (1, 2, 144), "4a": (1, 2, 216),
         "1b": (1, 2, 32), "2b": (1, 2, 36), "3b": (1, 2, 36), "4b": (1, 2, 36)}

# Ten entries of table 8 (index, size, level, kbit/s, L1..L4, PI1..PI4, padding bits).
UEP = [
    (0, 16, 5, 32, (3, 4, 17, 0), (5, 3, 2, 0), 0),
    (4, 35, 1, 32, (3, 5, 13, 3), (24, 17, 12, 17), 4),
    (13, 52, 2, 56, (6, 10, 23, 3), (23, 13, 8, 13), 8),
    (15, 42, 4, 64, (6, 9, 33, 0), (11, 6, 5, 0), 0),
    (26, 70, 3, 96, (6, 12, 51, 3), (16, 9, 6, 10), 4),
    (34, 84, 4, 128, (11, 21, 61, 3), (11, 6, 5, 7), 0),
    (47, 208, 1, 192, (11, 21, 109, 3), (24, 20, 13, 24), 0),
    (52, 232, 1, 224, (11, 24, 130, 3), (24, 20, 12, 20), 4),
    (60, 280, 2, 320, (11, 26, 200, 3), (24, 17, 9, 17), 0),
    (63, 416, 1, 384, (12, 28, 245, 3), (24, 20, 14, 23), 8),
]

# EN 300 744, table 2: (name, X, Y).
DVB = [
    ("1_2", "1", "1"),
    ("2_3", "10", "11"),
    ("3_4", "101", "110"),
    ("5_6", "10101", "11010"),
    ("7_8", "1000101", "1111010"),
]


def bits_of(s):
    return [int(c) for c in s.replace(" ", "")]


def keep_mask(parts, pad):
    """The kept mother bits of the profile ``[(L, i), ...]``: ``L`` blocks of 4 ``PI_i``, then
    the tail; and the coded length with ``pad`` padding bits."""
    mask = []
    for blocks, i in parts:
        mask += bits_of(PI[i - 1]) * (4 * blocks)
    mask += bits_of(PI_X)
    return np.array(mask, dtype=np.uint8), int(sum(mask)) + pad


def check_dab(mask, coded, kbps, size):
    assert len(mask) == 4 * (24 * kbps + 6), (len(mask), kbps)
    assert coded == 64 * size, (coded, size)


def profile_arrays():
    arrays = {}
    params = {}
    for i, s in enumerate(PI, start=1):
        assert sum(bits_of(s)) == 8 + i
    params["pi"] = [int(s.replace(" ", ""), 2) for s in PI]
    params["pi_x"] = int(PI_X.replace(" ", ""), 2)
    fic, coded = keep_mask([(21, 16), (3, 15)], 0)
    assert (len(fic), coded) == (3096, 2304)
    arrays["fic"] = Array("u8", np.packbits(fic))
    params["fic"] = [len(fic), coded]
    for name, per, kbps_per, rule in EEP:
        for n in EEP_N[name]:
            l1, p1, l2, p2 = rule(n)
            mask, coded = keep_mask([(l1, p1), (l2, p2)], 0)
            check_dab(mask, coded, kbps_per * n, per * n)
            key = f"eep_{name}_{per * n}"
            arrays[key] = Array("u8", np.packbits(mask))
            params[key] = [len(mask), coded]
    for index, size, level, kbps, ls, pis, pad in UEP:
        mask, coded = keep_mask([(l, p) for l, p in zip(ls, pis) if l > 0], pad)
        check_dab(mask, coded, kbps, size)
        key = f"uep_{index}"
        arrays[key] = Array("u8", np.packbits(mask))
        params[key] = [len(mask), coded, size, level, kbps]
    for name, x, y in DVB:
        pattern = [b for pair in zip(bits_of(x), bits_of(y)) for b in pair]
        k = len(x)
        # Rate k / (k + 1): k input bits, k + 1 bits sent.
        assert sum(pattern) == k + 1
        params[f"dvb_{name}"] = [int("".join(map(str, pattern)), 2), len(pattern)]
    return params, arrays


@case(kernel="fec", name="puncture_profiles", seed=950)
def puncture_profiles(rng):
    params, arrays = profile_arrays()
    return dict(
        params=params,
        arrays=arrays,
        tolerance={"class": "bit_exact"},
        model="int",
        notes="Puncturing profiles: params pi (PI_1 ... PI_24 of table 29 as 32-bit integers, "
        "the first bit the most significant), pi_x (24 bits), dvb_<rate> (the pattern over X1 Y1 "
        "X2 Y2 ... and its length, EN 300 744 table 2); the arrays are the kept mother bits "
        "(np.packbits, most significant first) of the FIC profile of mode I, of every EEP "
        "profile at three sizes (eep_<profile>_<capacity units>) and of ten UEP entries "
        "(uep_<table index>), with params [mother bits, coded bits (with the padding), ...]; "
        "each checked against the size tables (mother bits 4 (24 R + 6), coded bits 64 times "
        "the size); exact",
    )


def bit_reverse(b, bits):
    return int(format(b, f"0{bits}b")[::-1], 2)


def soft(rng, n):
    """``n`` soft bits of the values -3 ... 3 without 0 (exact in an i8 store at scale 32)."""
    v = rng.integers(1, 4, n) * np.where(rng.integers(0, 2, n) == 1, 1, -1)
    return v.astype(np.int8)


@case(kernel="fec", name="dab_time_interleaving", seed=951)
def dab_time_interleaving(rng):
    frame, frames = 384, 20
    x = soft(rng, frame * frames).reshape(frames, frame)
    d = [bit_reverse(b, 4) for b in range(16)]
    y = np.zeros_like(x)
    z = np.zeros_like(x)
    for r in range(frames):
        for i in range(frame):
            if r - d[i % 16] >= 0:
                y[r, i] = x[r - d[i % 16], i]
    for r in range(frames):
        for i in range(frame):
            if r - (15 - d[i % 16]) >= 0:
                z[r, i] = y[r - (15 - d[i % 16]), i]
    assert np.array_equal(z[15:], x[:5])
    assert not z[:15].any()
    return dict(
        params={"frame_bits": frame, "frames": frames, "unit": frame // 16, "delays": d},
        arrays={
            "input": Array("i8", x.reshape(-1)),
            "interleaved": Array("i8", y.reshape(-1)),
            "deinterleaved": Array("i8", z.reshape(-1)),
        },
        tolerance={"class": "bit_exact"},
        model="int",
        notes="DAB time interleaving over 20 logical frames of 384 bits (unit 24 rows of 16): "
        "input soft bits -3 ... 3 (no 0), interleaved y_r(i) = x_(r - D(i mod 16))(i) with D the "
        "bit-reversed branch (0 before the first frame), deinterleaved the interleaved stream "
        "through 15 - D: the input 15 frames later; exact",
    )


@case(kernel="fec", name="dvb_outer_interleaving", seed=951)
def dvb_outer_interleaving(rng):
    packets, size, branches, m = 21, 204, 12, 17
    data = rng.integers(0, 256, packets * size).astype(np.uint8)
    data[::size] = 0x47
    n = len(data)

    def run(x, depth):
        y = np.full(n, -1, dtype=np.int64)
        for p in range(n):
            q = p - branches * m * depth(p % branches)
            if q >= 0:
                y[p] = x[q]
        return y

    y = run(data.astype(np.int64), lambda j: j)
    z = run(y, lambda j: branches - 1 - j)
    delay = branches * m * (branches - 1)
    assert delay == 2244
    assert np.array_equal(z[delay:], data[: n - delay])

    def softs(v):
        """Bytes to soft bits MSB first (+1 for 1, -1 for 0); -1 entries (unfilled) to 0."""
        out = np.zeros(8 * n, dtype=np.int8)
        for p, b in enumerate(v):
            if b >= 0:
                for k in range(8):
                    out[8 * p + k] = 1 if (b >> (7 - k)) & 1 else -1
        return out

    return dict(
        params={"packets": packets, "packet_bytes": size, "branches": branches, "m": m},
        arrays={
            "input": Array("i8", softs(data.astype(np.int64))),
            "interleaved": Array("i8", softs(y)),
            "deinterleaved": Array("i8", softs(z)),
        },
        tolerance={"class": "bit_exact"},
        model="int",
        notes="DVB-T outer (Forney) interleaver, 12 branches of 17 j bytes, over 21 packets of "
        "204 bytes (the sync byte 0x47 first, the rest random) as soft bits most significant "
        "first (+1 a 1, -1 a 0, 0 not yet filled): interleaved byte p is input byte p - 204 "
        "(p mod 12); deinterleaved (11 - j) the input 2244 bytes (11 packets) later, so the "
        "last 10 packets come back; exact",
    )


def prbs(stages, taps, n):
    """``n`` bits of the register ``stages`` (stage 1 first) whose output is the XOR of the
    stages ``taps`` (1-based), shifted into stage 1."""
    s = list(stages)
    out = []
    for _ in range(n):
        b = 0
        for t in taps:
            b ^= s[t - 1]
        out.append(b)
        s = [b] + s[:-1]
    return np.array(out, dtype=np.uint8)


@case(kernel="fec", name="energy_dispersal", seed=952)
def energy_dispersal(rng):
    dab = prbs([1] * 9, (5, 9), 2304)
    assert "".join(map(str, dab[:16])) == "0000011110111110"
    # The period of 2^9 - 1.
    assert np.array_equal(dab[:511], dab[511:1022])
    dvb = prbs([int(c) for c in "100101010000000"], (14, 15), 1503 * 8)
    return dict(
        params={"dab_bits": len(dab), "dvb_bits": len(dvb)},
        arrays={"dab": Array("u8", dab), "dvb": Array("u8", dvb)},
        tolerance={"class": "bit_exact"},
        model="int",
        notes="Energy dispersal: dab the first 2304 bits (a logical frame at 96 kbit/s) of the "
        "PRBS x^9 + x^5 + 1 from all ones (EN 300 401 clause 10, it begins 0000 0111 1011 1110), "
        "dvb the 1503 8 bits of 1 + x^14 + x^15 from 100101010000000 (EN 300 744 clause 4.3.1) "
        "that scramble the bytes after the first sync byte of 8 packets; exact",
    )
