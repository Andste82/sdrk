"""Cases of the OFDM receive side: the kernels ``differential_detect`` and ``moving_sum`` and the
blocks ``subcarrier_demap``, ``ofdm_demod`` and ``symbol_demap`` (``planar``) with the numbers of DAB
transmission mode I.

The DAB facts are written from ETSI EN 300 401 V2.1.1 alone (R126), each named by its clause:
clause 14.2 with table 22 (the frame and symbol lengths), clause 14.3.2 with tables 23 and 24 (the
phase reference symbol), clause 14.5 (the QPSK mapper), clause 14.6.1 with table 25 (the frequency
interleaving) and clause 14.7 (the differential modulation).

The models of ``differential_detect``, ``moving_sum`` and ``symbol_demap`` are exact float32 models
(``"model": "float32"``, class ``bit_exact``): NumPy ``float32`` arithmetic on scalars or element by
element on real arrays, one rounded operation at a time, nothing fused and no reduction function.
Complex numbers are always computed by their parts, also in float64, because the complex product of
NumPy may fuse on some CPUs.

Layout of the cases. "Sample ``n``" counts from the state after ``new`` or ``reset``.

``differential_detect/stream_lag1``, ``/stream_lag2048``, ``/lanes_lag1``
    Parameters ``lag`` (D), ``width`` (W, 1 on a stream) and ``steps`` (``len / W``). Arrays
    ``input`` (``cf32``) and ``expected`` (``cf32``, bit-exact, the same length). With ``H = D W``
    and ``p = input[n - H]`` (``+0 + j0`` for ``n < H``, the state after ``new``)
    ``expected[n] = (xr pr + xi pi, xi pr - xr pi)``, the four products first. The products with the
    zero history give zeros of both signs, which count: the comparison is of raw bits. A lane case
    holds its steps one after the other, value ``k`` of step ``t`` at ``t W + k``. The history after
    the whole input is its last ``H`` samples.

``moving_sum/f32_l504``, ``/f32_l2656``, ``/c32_l504``
    Parameters ``length`` (L), ``samples`` (100 000), ``input_repeat`` (R), ``decimation`` (d = 5) and
    the drift. Array ``input`` (``f32`` or ``cf32``) holds ``samples / R`` values; the signal is
    ``input`` repeated R times without a gap (R = 1 for ``f32``, 4 for ``c32``: 100 000 ``cf32`` alone
    exceed the 512 KiB of R096). Array ``expected`` (the type of the input) holds ``samples / d`` sums:
    ``expected[j] = s[d j + d - 1]``, which is the output of the kernel with ``decimation`` d and every
    d-th output of the kernel with ``decimation`` 1. 5 has no common factor with L, so every position
    of a segment occurs. The sums are not divided by L (``output: sum``). The order of a segment start
    (``n = m L``): term ``i`` is ``x[n - i]``, ``i = 0 .. L - 1`` ascending (the newest sample first,
    the index of the sum of the contract), added to partial sum ``i mod 8``, each from ``+0.0``;
    then ``s[k] = acc[k] + acc[k + 4]``, ``t[k] = s[k] + s[k + 2]``, ``t[0] + t[1]``. Else
    ``s[n] = (s[n - 1] + x[n]) - x[n - L]``. Samples before the first one are ``+0.0``. ``c32`` does
    this per component. The drift compares all ``samples`` sums, not only the stored ones, with the
    exact sums rounded once to float64: ``drift_snr_db`` (rounded down to 0.1 dB) and
    ``drift_max_abs`` (the largest absolute error of a component, rounded to four digits).

``subcarrier_demap/dab_mode1``
    Parameters ``fft_size`` (N = 2048), ``carriers`` (K = 1536), ``steps`` (2) and the ``lcg`` numbers.
    Array ``carrier`` (``i32``, K values): the signed carrier ``F(n)`` of output ``n``. Array ``lane``
    (``i32``, K values): the lane it is read from, ``F(n) mod N``, the bin order of an ``fft`` without
    ``shift``. Arrays ``input`` (``cf32``, 2 steps of N lanes, one after the other) and ``expected``
    (``cf32``, 2 steps of K values, bit-exact): ``expected[t K + n] = input[t N + lane[n]]``.

``ofdm_demod/dab_mode1``
    Two transmission frames of 196 608 samples. In full they take more than 512 KiB in every dtype
    (R096), so the case stores the useful parts of ``pool_symbols`` (21) different OFDM symbols and the
    order in which the frames send them. Array ``symbols`` (``ci16``, value raw / 32768): 21 times
    2048 samples, symbol ``s`` at ``2048 s``; symbol 0 is the phase reference symbol. Array ``order``
    (``u8``, 152 values): entry ``76 f + i`` is the pool index of kept symbol ``i`` (0 .. 75) of frame
    ``f``; entry 0 of a frame is always 0. The input of the block is, per frame, ``null_len`` (2656)
    zeros, then for every kept symbol the last ``guard_len`` (504) samples of its useful part and the
    2048 samples of its useful part. Sample 0 is the first sample of the null symbol of frame 0.
    All 150 pairs of consecutive symbols are different, so every output symbol has bits of its own.
    Array ``bits`` (``u8``, 57 600 bytes): the 460 800 transmitted bits, packed with the first bit in
    the most significant position: per frame the kept symbols 1 .. 75, per symbol the 3072 bits
    ``p[0 .. 2 K - 1]`` of clause 14.5, the first K from the real parts, the last K from the imaginary
    parts. They equal the hard decisions (soft bit above 0 is a 1) of the output without exception.
    Array ``expected`` (``f64``): the soft bits ``soft_offset + soft_stride j`` (0 + 37 j) of the
    460 800 of the output; 37 has no common factor with 3072, so every place of the soft-bit block
    occurs. The soft bits are ``-scale sqrt(2) c`` (``invert``, ``scale`` 1) with ``c`` the real or
    imaginary part of ``Y_l conj(Y_(l-1))`` and ``Y`` the unnormalised FFT (``scale: none``); an ideal
    value is ``+-(2048 amplitude)^2`` with ``amplitude`` the amplitude of a carrier. The tolerance
    applies to the selected soft bits: 110 dB of the ``C32`` ``fft`` on each of the two factors, their
    errors added, is 107 dB, 1 dB below it for the products.

``symbol_demap/qpsk_planar``
    ``constellation: qpsk``, ``bit_order: planar``, ``planar_block`` (B) 1536, ``invert: true``,
    ``scale`` 2.5. Array ``input`` (``cf32``, 2 blocks of B symbols), array ``expected`` (``f32``, 2
    blocks of 2 B soft bits, bit-exact): in block ``b`` place ``i`` is ``-(scale (re q))`` and place
    ``B + i`` is ``-(scale (im q))`` of symbol ``b B + i``, ``q`` the float32 of ``sqrt(2)``. With
    ``invert: false`` the values have the other sign. No soft bit is zero.
"""

import math

import numpy as np

from ..registry import Array, case

F32 = np.float32

# EN 300 401, clause 14.2, table 22 (transmission mode I), in samples of T = 1 / 2 048 000 s.
FFT_SIZE = 2048  # T_U
GUARD_LEN = 504  # Delta
SYMBOL_LEN = 2552  # T_S = T_U + Delta
NULL_LEN = 2656  # T_NULL
SYMBOLS = 76  # L, the phase reference symbol included, the null symbol excluded
CARRIERS = 1536  # K, the carriers -K/2 .. K/2 without 0
FRAME_LEN = 196608  # T_F
assert SYMBOL_LEN == FFT_SIZE + GUARD_LEN
assert FRAME_LEN == NULL_LEN + SYMBOLS * SYMBOL_LEN

# Clause 14.6.1: PI(i) = 13 PI(i - 1) + 511 (mod 2048), PI(0) = 0; kept 256 <= PI <= 1792 without 1024.
LCG = {"a": 13, "c": 511, "modulus": 2048, "keep_min": 256, "keep_max": 1792, "skip": 1024}

# Clause 14.6.1, table 25: the printed rows (i, PI(i), n, k); n and k are None for a PI outside the range.
# Row 13 is printed with PI = 1 076 but d_n = 1 067 and k = 43; the relation gives 1067.
TABLE_25 = (
    (0, 0, None, None),
    (1, 511, 0, -513),
    (2, 1010, 1, -14),
    (3, 1353, 2, 329),
    (4, 1716, 3, 692),
    (5, 291, 4, -733),
    (6, 198, None, None),
    (7, 1037, 5, 13),
    (8, 1704, 6, 680),
    (9, 135, None, None),
    (10, 218, None, None),
    (11, 1297, 7, 273),
    (12, 988, 8, -36),
    (13, 1067, 9, 43),
    (14, 46, None, None),
    (15, 1109, 10, 85),
    (16, 592, 11, -432),
    (17, 15, None, None),
    (18, 706, 12, -318),
    (2044, 1676, 1533, 652),
    (2045, 1819, None, None),
    (2046, 1630, 1534, 606),
    (2047, 1221, 1535, 197),
)

# Clause 14.3.2, table 23: (i, n) of the 24 ranges of 32 carriers from k' = -768 (step 32) up to -32
# and of the 24 ranges from k' = 1 up to 737; k' is the first carrier of its range.
TABLE_23_NEGATIVE = (
    (0, 1), (1, 2), (2, 0), (3, 1), (0, 3), (1, 2), (2, 2), (3, 3),
    (0, 2), (1, 1), (2, 2), (3, 3), (0, 1), (1, 2), (2, 3), (3, 3),
    (0, 2), (1, 2), (2, 2), (3, 1), (0, 1), (1, 3), (2, 1), (3, 2),
)  # fmt: skip
TABLE_23_POSITIVE = (
    (0, 3), (3, 1), (2, 1), (1, 1), (0, 2), (3, 2), (2, 1), (1, 0),
    (0, 2), (3, 2), (2, 3), (1, 3), (0, 0), (3, 2), (2, 1), (1, 3),
    (0, 3), (3, 3), (2, 3), (1, 0), (0, 3), (3, 0), (2, 1), (1, 1),
)  # fmt: skip
# Clause 14.3.2, table 24: h_(i, j) for j = 0 .. 15; the printed columns 16 .. 31 repeat them.
TABLE_24 = (
    (0, 2, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 2, 2, 1, 1),
    (0, 3, 2, 3, 0, 1, 3, 0, 2, 1, 2, 3, 2, 3, 3, 0),
    (0, 0, 0, 2, 0, 2, 1, 3, 2, 2, 0, 2, 2, 0, 1, 3),
    (0, 1, 2, 1, 0, 3, 3, 2, 2, 3, 2, 1, 2, 1, 3, 2),
)

DECIMATION = 5
MOVING_SUM_SAMPLES = 100_000
SOFT_STRIDE = 37
POOL_ODD = 10
POOL_EVEN = 10
AMPLITUDE = 2.0**-8


# --------------------------------------------------------------------- DAB mode I


def interleaving():
    """``F(n)`` of clause 14.6.1 for ``n = 0 .. 1535``, checked against table 25."""
    pi = [0]
    for _ in range(1, LCG["modulus"]):
        pi.append((LCG["a"] * pi[-1] + LCG["c"]) % LCG["modulus"])
    assert sorted(pi) == list(range(LCG["modulus"]))
    kept = [i for i, p in enumerate(pi) if LCG["keep_min"] <= p <= LCG["keep_max"] and p != LCG["skip"]]
    carriers = [pi[i] - FFT_SIZE // 2 for i in kept]
    half = CARRIERS // 2
    assert sorted(carriers) == [k for k in range(-half, half + 1) if k != 0]
    for i, p, n, k in TABLE_25:
        assert pi[i] == p, (i, pi[i], p)
        if n is None:
            assert i not in kept, i
        else:
            assert kept[n] == i and carriers[n] == k, (i, n, k)
    return np.array(carriers, dtype=np.int64)


def phase_reference():
    """The phases of the phase reference symbol (clause 14.3.2) in eighths of a turn per FFT bin; -1 where
    nothing is sent. ``phi_k = pi / 2 (h_(i, k - k') + n)``."""
    eighths = np.full(FFT_SIZE, -1, dtype=np.int64)
    for table, first in ((TABLE_23_NEGATIVE, -768), (TABLE_23_POSITIVE, 1)):
        for r, (i, n) in enumerate(table):
            for j in range(32):
                k = first + 32 * r + j
                eighths[k % FFT_SIZE] = 2 * ((TABLE_24[i][j % 16] + n) % 4)
    assert int((eighths >= 0).sum()) == CARRIERS and eighths[0] == -1
    return eighths


def unit(eighths):
    """The float64 parts of ``exp(j pi / 4 e)`` per entry, 0 for an entry of -1."""
    h = math.sqrt(0.5)
    cos = np.array([1.0, h, 0.0, -h, -1.0, -h, 0.0, h, 0.0])
    sin = np.array([0.0, h, 1.0, h, 0.0, -h, -1.0, -h, 0.0])
    return cos[eighths], sin[eighths]


def ofdm_symbol(eighths):
    """The useful part of the symbol, ``AMPLITUDE sum_k z_k exp(j 2 pi k n / N)``, as Q15 raw pairs."""
    re, im = unit(eighths)
    x = np.fft.ifft(re + 1j * im) * (FFT_SIZE * AMPLITUDE)
    raw = np.stack([x.real, x.imag], axis=1) * 32768.0
    assert np.abs(raw).max() < 32000.0, "the symbol clips"
    return np.floor(raw + 0.5).astype(np.int64)


def symbol_order(rng):
    """The pool index of every kept symbol. After the phase reference symbol (even eighths) the symbols
    alternate between the odd and the even grid (the pi/4 shift of clause 14.7); no pair of consecutive
    symbols occurs twice."""
    odd = range(1, 1 + POOL_ODD)
    even = range(1 + POOL_ODD, 1 + POOL_ODD + POOL_EVEN)
    while True:
        order, used = [], set()
        for _ in range(2):
            last = 0
            order.append(last)
            for i in range(1, SYMBOLS):
                free = [s for s in (odd if i % 2 else even) if (last, s) not in used]
                if not free:
                    break
                s = free[int(rng.integers(len(free)))]
                used.add((last, s))
                order.append(s)
                last = s
        if len(order) == 2 * SYMBOLS and len(used) == 2 * (SYMBOLS - 1):
            return order


def transmitted_bits(before, after, carriers):
    """The 2 K bits of clause 14.5 that take the phases ``before`` to ``after`` (clause 14.7)."""
    turn = ((after - before) % 8)[carriers % FFT_SIZE]
    assert bool(np.all(turn % 2 == 1))
    # q = ((1 - 2 p_n) + j (1 - 2 p_(n + K))) / sqrt(2): 1, 3, 5, 7 eighths are (+,+), (-,+), (-,-), (+,-).
    return np.concatenate([(turn == 3) | (turn == 5), turn >= 5]).astype(np.uint8)


def receive(signal, carriers):
    """The soft bits of the synchronised signal in float64, one row per output symbol."""
    lanes = carriers % FFT_SIZE
    rows = []
    for start in range(0, len(signal), FRAME_LEN):
        before = None
        for i in range(SYMBOLS):
            at = start + NULL_LEN + i * SYMBOL_LEN + GUARD_LEN
            y = np.fft.fft(signal[at : at + FFT_SIZE])[lanes]
            if before is not None:
                re = y.real * before.real + y.imag * before.imag
                im = y.imag * before.real - y.real * before.imag
                rows.append(np.concatenate([re, im]) * -math.sqrt(2.0))
            before = y
    return np.concatenate(rows)


@case(kernel="ofdm_demod", name="dab_mode1", seed=933)
def ofdm_demod_dab_mode1(rng):
    carriers = interleaving()
    reference = phase_reference()
    pool = [reference]
    for grid, count in ((1, POOL_ODD), (0, POOL_EVEN)):
        for _ in range(count):
            phases = 2 * rng.integers(0, 4, FFT_SIZE) + grid
            pool.append(np.where(reference >= 0, phases, -1))
    order = symbol_order(rng)
    symbols = [ofdm_symbol(p) for p in pool]

    signal = np.zeros(2 * FRAME_LEN, dtype=np.complex128)
    bits = []
    for pos, s in enumerate(order):
        frame, i = divmod(pos, SYMBOLS)
        at = frame * FRAME_LEN + NULL_LEN + i * SYMBOL_LEN
        useful = (symbols[s][:, 0] + 1j * symbols[s][:, 1]) / 32768.0
        signal[at : at + GUARD_LEN] = useful[-GUARD_LEN:]
        signal[at + GUARD_LEN : at + SYMBOL_LEN] = useful
        if i > 0:
            bits.append(transmitted_bits(pool[order[pos - 1]], pool[s], carriers))
    bits = np.concatenate(bits)

    soft = receive(signal, carriers)
    assert soft.shape == bits.shape == (2 * (SYMBOLS - 1) * 2 * CARRIERS,)
    assert np.array_equal(soft > 0.0, bits == 1)
    # Far from the decision boundary: the quantisation of the input moves no soft bit by more than 10 %.
    ideal = (FFT_SIZE * AMPLITUDE) ** 2
    assert np.abs(np.abs(soft) / ideal - 1.0).max() < 0.1
    assert math.gcd(SOFT_STRIDE, 2 * CARRIERS) == 1
    return dict(
        params={
            "preset": "dab_mode1",
            "fft_size": FFT_SIZE,
            "guard_len": GUARD_LEN,
            "null_len": NULL_LEN,
            "symbols_per_frame": SYMBOLS,
            "carriers": CARRIERS,
            "frames": 2,
            "samples": len(signal),
            "pool_symbols": len(pool),
            "soft_bits": len(soft),
            "soft_offset": 0,
            "soft_stride": SOFT_STRIDE,
            "scale": 1.0,
            "amplitude": AMPLITUDE,
        },
        arrays={
            "symbols": Array("ci16", np.concatenate(symbols)),
            "order": Array("u8", np.array(order)),
            "bits": Array("u8", np.packbits(bits)),
            "expected": Array("f64", soft[::SOFT_STRIDE]),
        },
        tolerance={"class": "tolerance", "snr_db_min": 106.0, "skip": 0},
        notes="two DAB mode I frames (EN 300 401 clause 14): per frame 2656 zeros, then for each of the 76 "
        "entries of order the last 504 and all 2048 samples of that symbol of the pool (raw / 32768); "
        "symbol 0 is the phase reference symbol. bits: the transmitted bits, packed MSB first, equal to "
        "all hard decisions (soft bit > 0); expected: every 37th of the 460800 soft bits, "
        "-sqrt(2) re or im of Y_l conj(Y_(l-1)) in float64 from the quantized samples",
    )


@case(kernel="subcarrier_demap", name="dab_mode1", seed=932)
def subcarrier_demap_dab_mode1(rng):
    steps = 2
    carriers = interleaving()
    lanes = carriers % FFT_SIZE
    n = steps * FFT_SIZE
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    expected = np.concatenate([x[t * FFT_SIZE + lanes] for t in range(steps)])
    return dict(
        params={"preset": "dab_mode1", "fft_size": FFT_SIZE, "carriers": CARRIERS, "steps": steps, **LCG},
        arrays={
            "carrier": Array("i32", carriers),
            "lane": Array("i32", lanes),
            "input": Array("cf32", x),
            "expected": Array("cf32", expected),
        },
        tolerance={"class": "bit_exact"},
        notes="the frequency interleaving of EN 300 401 clause 14.6.1: carrier[n] = F(n), lane[n] = F(n) mod "
        "2048 (the bin order of an fft without shift), expected[1536 t + n] = input[2048 t + lane[n]]",
    )


# ------------------------------------------------------------- differential_detect


def differential_case(rng, n, lag, width):
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.3).astype(np.complex64)
    history = lag * width
    assert n % width == 0 and n > history
    xr, xi = x.real.astype(F32), x.imag.astype(F32)
    zero = np.zeros(history, dtype=F32)
    pr = np.concatenate([zero, xr[:-history]])
    pi = np.concatenate([zero, xi[:-history]])
    rr, ii, ir, ri = xr * pr, xi * pi, xi * pr, xr * pi
    y = np.empty(n, dtype=np.complex64)
    y.real = rr + ii
    y.imag = ir - ri
    return dict(
        params={"lag": lag, "width": width, "steps": n // width},
        arrays={"input": Array("cf32", x), "expected": Array("cf32", y)},
        tolerance={"class": "bit_exact"},
        model="float32",
        notes=f"y[n] = x[n] conj(p), p = x[n - {history}] (+0 + j0 for n < {history}): "
        "(xr pr + xi pi, xi pr - xr pi), the products first, no FMA; the signs of the zeros count; "
        "input complex normal 0.3 per component",
    )


@case(kernel="differential_detect", name="stream_lag1", seed=930)
def differential_stream_lag1(rng):
    return differential_case(rng, 4096, 1, 1)


@case(kernel="differential_detect", name="stream_lag2048", seed=930)
def differential_stream_lag2048(rng):
    return differential_case(rng, 3 * 2048, 2048, 1)


@case(kernel="differential_detect", name="lanes_lag1", seed=930)
def differential_lanes_lag1(rng):
    # The width is not 2048: with lag 1 that is the arithmetic of stream_lag2048.
    return differential_case(rng, 4 * CARRIERS, 1, CARRIERS)


# ---------------------------------------------------------------------- moving_sum


def segment_start(window):
    """The sum of the float32 terms ``window[i] = x[n - i]`` in the order of K-dot_complex-2."""
    acc = [F32(0.0)] * 8
    for i, v in enumerate(window):
        acc[i % 8] = acc[i % 8] + v
    s = [acc[k] + acc[k + 4] for k in range(4)]
    t = [s[k] + s[k + 2] for k in range(2)]
    return t[0] + t[1]


def moving_sum_f32(x, length):
    """Every sum of the float32 array ``x`` by the segment schedule."""
    padded = np.concatenate([np.zeros(length, dtype=F32), x])  # x[n] = padded[n + length]
    out = np.empty(len(x), dtype=F32)
    s = F32(0.0)
    for n in range(len(x)):
        if n % length == 0:
            s = segment_start(padded[n + 1 : n + length + 1][::-1])
        else:
            s = (s + padded[n + length]) - padded[n]
        assert type(s) is F32
        out[n] = s
    return out


def moving_sum_f64(x, length):
    """The exact sums, each rounded once to float64: integers in units of 2^-149."""
    unit_exp = 149
    prefix = [0]
    for v in x.tolist():
        num, den = v.as_integer_ratio()
        prefix.append(prefix[-1] + num * ((1 << unit_exp) // den))
    return [(prefix[n + 1] - prefix[max(0, n + 1 - length)]) / (1 << unit_exp) for n in range(len(x))]


def moving_sum_case(parts, length, repeat):
    """``parts``: the stored float32 arrays of the components."""
    assert math.gcd(DECIMATION, length) == 1
    sums, refs, errors = [], [], []
    for part in parts:
        x = np.tile(part, repeat)
        assert len(x) == MOVING_SUM_SAMPLES
        got = moving_sum_f32(x, length)
        ref = moving_sum_f64(x, length)
        sums.append(got)
        refs += ref
        errors += [g - r for g, r in zip(got.tolist(), ref)]
    snr = 10.0 * math.log10(math.fsum(r * r for r in refs) / math.fsum(e * e for e in errors))
    pick = slice(DECIMATION - 1, None, DECIMATION)
    if len(parts) == 1:
        dtype, stored, expected = "f32", parts[0], sums[0][pick]
    else:
        dtype = "cf32"
        stored = np.empty(len(parts[0]), dtype=np.complex64)
        stored.real, stored.imag = parts
        expected = np.empty(MOVING_SUM_SAMPLES // DECIMATION, dtype=np.complex64)
        expected.real, expected.imag = (s[pick] for s in sums)
    return dict(
        params={
            "length": length,
            "samples": MOVING_SUM_SAMPLES,
            "input_repeat": repeat,
            "decimation": DECIMATION,
            "partials": 8,
            "drift_snr_db": math.floor(snr * 10.0) / 10.0,
            "drift_max_abs": float(f"{max(abs(e) for e in errors):.3e}"),
        },
        arrays={"input": Array(dtype, stored), "expected": Array(dtype, expected)},
        tolerance={"class": "bit_exact"},
        model="float32",
        notes=f"the signal is input {repeat} times in a row; expected[j] = s[{DECIMATION} j + {DECIMATION - 1}], s[n] "
        f"the sum of the last {length} samples (0 before the first) by the segment schedule: at n = m {length} eight "
        "partial sums, term i = x[n - i] to partial sum i mod 8, and the tree of K-dot_complex-2, else "
        f"(s[n - 1] + x[n]) - x[n - {length}]; input normal 0.3 per component; the drift compares every sum "
        "with the exact one",
    )


def normal_f32(rng, n):
    return (rng.standard_normal(n) * 0.3).astype(F32)


@case(kernel="moving_sum", name="f32_l504", seed=931)
def moving_sum_f32_l504(rng):
    return moving_sum_case([normal_f32(rng, MOVING_SUM_SAMPLES)], 504, 1)


@case(kernel="moving_sum", name="f32_l2656", seed=931)
def moving_sum_f32_l2656(rng):
    return moving_sum_case([normal_f32(rng, MOVING_SUM_SAMPLES)], 2656, 1)


@case(kernel="moving_sum", name="c32_l504", seed=931)
def moving_sum_c32_l504(rng):
    n = MOVING_SUM_SAMPLES // 4
    return moving_sum_case([normal_f32(rng, n), normal_f32(rng, n)], 504, 4)


# -------------------------------------------------------------------- symbol_demap


@case(kernel="symbol_demap", name="qpsk_planar", seed=932)
def symbol_demap_qpsk_planar(rng):
    blocks, scale = 2, F32(2.5)
    n = blocks * CARRIERS
    # The points of clause 14.5 plus noise: the noise takes some of them across a boundary.
    parts = []
    for _ in range(2):
        level = rng.choice(np.array([-math.sqrt(0.5), math.sqrt(0.5)]), n)
        parts.append((level + rng.uniform(-0.9, 0.9, n)).astype(F32))
    x = np.empty(n, dtype=np.complex64)
    x.real, x.imag = parts
    q = F32(math.sqrt(2.0))
    re, im = (-(scale * (p * q)) for p in parts)
    assert re.dtype == im.dtype == F32 and np.all(re != 0.0) and np.all(im != 0.0)
    expected = np.concatenate(
        [half[b * CARRIERS : (b + 1) * CARRIERS] for b in range(blocks) for half in (re, im)]
    )
    return dict(
        params={
            "constellation": "qpsk",
            "bit_order": "planar",
            "planar_block": CARRIERS,
            "invert": True,
            "scale": float(scale),
            "blocks": blocks,
        },
        arrays={"input": Array("cf32", x), "expected": Array("f32", expected)},
        tolerance={"class": "bit_exact"},
        model="float32",
        notes="per block of 1536 symbols first the 1536 soft bits -(scale (re q)), then the 1536 soft bits "
        "-(scale (im q)), q = float32(sqrt(2)): the mapping of EN 300 401 clause 14.5 (bit 0 is +1, invert); "
        "without invert the signs are swapped",
    )
