"""Cases of OFDM with the numbers of DAB transmission mode I. The receive side: the kernels
``differential_detect`` and ``moving_sum`` and the blocks ``subcarrier_demap``, ``ofdm_demod`` and
``symbol_demap`` (``planar``); the synchroniser ``ofdm_sync`` on a small frame of its own. The transmit side: the kernel ``differential_encode``, the blocks
``subcarrier_map``, ``from_lanes`` and ``ofdm_mod``, and the phase reference symbol of DAB.

The DAB facts are written from ETSI EN 300 401 V2.1.1 alone (R126), each named by its clause:
clause 14.2 with table 22 (the frame and symbol lengths), clause 14.3.2 with tables 23 and 24 (the
phase reference symbol), clause 14.5 (the QPSK mapper), clause 14.6.1 with table 25 (the frequency
interleaving) and clause 14.7 (the differential modulation).

The models of ``differential_detect``, ``moving_sum``, ``symbol_demap``, ``differential_encode`` and
``from_lanes`` are exact float32 models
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

``differential_encode/lanes_ones``, ``/lanes_reference``
    Parameters ``width`` (W = 1536), ``frames`` (3), ``steps_per_frame`` (5) and ``start`` (``ones`` or
    ``reference``). Array ``input`` (``cf32``, 15 steps of W lanes, one after the other), array
    ``expected`` (``cf32``, bit-exact, the same length): the products alone, as the kernel gives them.
    Every 5th step, the first one included, begins a frame: there the state is the start step, ``1 + 0j``
    in every lane or the W values of the array ``reference`` (``cf32``, only in ``lanes_reference``).
    With ``p`` the state of the lane, ``expected = (pr xr - pi xi, pr xi + pi xr)``, the four products
    first, and the result is the next state. A block that writes the start step of a frame too gives
    ``reference`` in front of every 5 steps.

``subcarrier_map/dab_mode1``
    The mirror of ``subcarrier_demap/dab_mode1`` with its parameters and its arrays ``carrier`` and
    ``lane``. Arrays ``input`` (``cf32``, 2 steps of K values) and ``expected`` (``cf32``, 2 steps of N
    lanes, bit-exact): ``expected[t N + lane[n]] = input[t K + n]``, every other lane ``+0 + j0``.

``from_lanes/dab_mode1``, ``/dab_mode1_window32``
    The first ``steps`` (78) symbols of the DAB pattern: one frame and the null symbol and two symbols of
    the next, ``samples`` (204 368) samples of output, of which sections are stored (R096). Array
    ``symbols`` (``cf32``): the useful parts of ``pool_symbols`` (8) symbols of 2048 samples. Array
    ``order`` (``u8``, 78 values): the pool index of every step; no two consecutive ones are equal. Arrays
    ``section_start`` and ``section_len`` (``i32``) and ``expected`` (``cf32``, bit-exact): the output
    samples of the sections, one section after the other: the null symbol with the first four symbols, the
    first 40 samples of every symbol after them, and the last two symbols of the frame with all that
    follows. Without a window the output is, per frame, ``null_len`` (2656) times ``+0 + j0`` and then per
    step the last ``guard_len`` (504) and all 2048 samples of the useful part.
    With ``window_len`` W = 32 a symbol is ``guard_len + 2048 + W`` long, the last W samples being the
    first W of its useful part once more; its first W samples are multiplied by the array ``taper``
    (``f32``, W values), its last W by ``taper`` in reverse order, and these fall on the first W samples of
    the next segment and are added to them (at the end of the frame they lie alone at the start of the
    null symbol). ``taper[i]`` is the float32 of ``(1 - cos(pi (2 i + 1) / (2 W))) / 2``, computed in
    float64. So sample ``i < W`` of a symbol after a symbol is ``u[2048 - 504 + i] taper[i] + v[i]
    taper[W - 1 - i]``, ``u`` its useful part and ``v`` that of the symbol before, one product per
    component each and one sum. Every symbol keeps its 2552 samples of the timing.

``ofdm_mod/dab_mode1``
    Two transmission frames of 196 608 samples. Array ``bits`` (``u8``, 57 600 bytes): the 460 800 bits in
    the layout of ``ofdm_demod/dab_mode1``; the soft bits of the input are above 0 for a 1. Array
    ``expected`` (``cf64``): the output samples ``sample_offset + sample_stride j`` (0 + 37 j); 37 has no
    common factor with the length of a symbol. The carriers have the magnitude 1 and the transform is the
    inverse with the factor 1/N (``scale: inverse``). The phases of the model are whole eighths of a turn,
    so its symbols have no error that grows along the frame. The tolerance is the 110 dB of the ``C32``
    ``fft`` less 1 dB for the products along the 75 steps of a frame and the rounded points of ``qpsk``.

``dab/prs``
    The phase reference symbol of clause 14.3.2. Array ``carrier`` (``i32``, K values): the carriers -768 ..
    768 without 0, ascending. Array ``quarter_turns`` (``u8``, K values): ``h_(i, k - k') + n`` modulo 4.
    Array ``lanes`` (``cf32``, N values, bit-exact): ``exp(j pi / 2 quarter_turns)`` on the lane ``k mod N``
    and ``+0 + j0`` elsewhere, no zero with a sign.

``ofdm_sync/integer_offset``, ``/two_path``
    A small frame, not DAB: ``frames`` (4) frames of a null symbol of ``null_len`` (320) zeros and
    ``symbols_per_frame`` (4) symbols of ``fft_size`` (N = 256) with a cyclic prefix of ``guard_len``
    (64) at ``sample_rate_hz`` (256 000, a carrier spacing of 1 kHz). Array ``reference`` (``cf32``,
    N lanes): symbol 0 of every frame, QPSK of magnitude 1 on the carriers -64 .. 64 without 0 on
    the lanes ``k mod N``, zero elsewhere; the other symbols random QPSK on the same carriers. Array
    ``input`` (``cf32``): the frames behind whole-sample echoes, then ``exp(j 2 pi (shift +
    fraction) n / N)`` from sample 0 on. Parameters ``shift`` (integer carriers), ``fraction``,
    ``cfo_hz`` (their sum in Hz), ``guard_margin`` (32) and ``window``, the first sample of the
    window of the first reference symbol, ``guard_margin`` samples inside its guard interval. The
    generator checks in float64 that the integer search over -32 .. 32 of the differential products
    finds ``shift`` and that the impulse response of the window has its first path at
    ``guard_margin``. The tolerance (``max_abs_err``, a hundredth of a carrier in Hz) bounds the
    offset the block estimates against ``cfo_hz``; its shift and its window are exact. ``integer_offset`` (seed 940): ``shift`` -11, ``fraction`` 0.3125, no echo.
    ``two_path`` (seed 941): no offset, an echo 1.5 times the direct path 20 samples behind it.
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

# Clause 14.3.2, table 23 once more, row by row as it is printed: min, max, k', i, n of the negative and
# of the positive carriers. phase_reference_check holds the two transcriptions against each other.
TABLE_23_PRINTED = """
-768 -737 -768 0 1    1  32   1 0 3
-736 -705 -736 1 2   33  64  33 3 1
-704 -673 -704 2 0   65  96  65 2 1
-672 -641 -672 3 1   97 128  97 1 1
-640 -609 -640 0 3  129 160 129 0 2
-608 -577 -608 1 2  161 192 161 3 2
-576 -545 -576 2 2  193 224 193 2 1
-544 -513 -544 3 3  225 256 225 1 0
-512 -481 -512 0 2  257 288 257 0 2
-480 -449 -480 1 1  289 320 289 3 2
-448 -417 -448 2 2  321 352 321 2 3
-416 -385 -416 3 3  353 384 353 1 3
-384 -353 -384 0 1  385 416 385 0 0
-352 -321 -352 1 2  417 448 417 3 2
-320 -289 -320 2 3  449 480 449 2 1
-288 -257 -288 3 3  481 512 481 1 3
-256 -225 -256 0 2  513 544 513 0 3
-224 -193 -224 1 2  545 576 545 3 3
-192 -161 -192 2 2  577 608 577 2 3
-160 -129 -160 3 1  609 640 609 1 0
-128  -97 -128 0 1  641 672 641 0 3
 -96  -65  -96 1 3  673 704 673 3 0
 -64  -33  -64 2 1  705 736 705 2 1
 -32   -1  -32 3 2  737 768 737 1 1
"""

DECIMATION = 5
MOVING_SUM_SAMPLES = 100_000
SOFT_STRIDE = 37
SAMPLE_STRIDE = 37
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
        params={"fft_size": FFT_SIZE, "carriers": CARRIERS, "steps": steps, **LCG},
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


# ------------------------------------------------------------- differential_encode


def encode_case(rng, start):
    width, frames, steps = CARRIERS, 3, 5
    x = ((rng.standard_normal((frames * steps, width, 2))) * 0.7).astype(F32)
    if start == "reference":
        first = (rng.standard_normal((width, 2)) * 0.7).astype(F32)
    else:
        first = np.stack([np.ones(width, dtype=F32), np.zeros(width, dtype=F32)], axis=1)
    y = np.empty_like(x)
    for t in range(frames * steps):
        if t % steps == 0:
            pr, pi = first[:, 0], first[:, 1]
        xr, xi = x[t, :, 0], x[t, :, 1]
        rr, ii, ri, ir = pr * xr, pi * xi, pr * xi, pi * xr
        pr, pi = rr - ii, ri + ir
        assert pr.dtype == pi.dtype == F32
        y[t, :, 0], y[t, :, 1] = pr, pi
    arrays = {"input": Array("cf32", pairs(x)), "expected": Array("cf32", pairs(y))}
    if start == "reference":
        arrays["reference"] = Array("cf32", pairs(first))
    return dict(
        params={"width": width, "frames": frames, "steps_per_frame": steps, "start": start},
        arrays=arrays,
        tolerance={"class": "bit_exact"},
        model="float32",
        notes="y[t] = p x[t] per lane, p = y[t - 1], at t = 0, 5, 10 the start step ("
        + ("the array reference" if start == "reference" else "1 + j0 in every lane")
        + "): (pr xr - pi xi, pr xi + pi xr), the products first, no FMA; expected holds the products alone, "
        "without the start steps; input complex normal 0.7 per component",
    )


def pairs(x):
    """The complex64 array of the float32 pairs in the last axis of ``x``, flat."""
    out = np.empty(x.shape[:-1], dtype=np.complex64)
    out.real, out.imag = x[..., 0], x[..., 1]
    return out.reshape(-1)


@case(kernel="differential_encode", name="lanes_ones", seed=990)
def differential_encode_lanes_ones(rng):
    return encode_case(rng, "ones")


@case(kernel="differential_encode", name="lanes_reference", seed=990)
def differential_encode_lanes_reference(rng):
    return encode_case(rng, "reference")


# ------------------------------------------------------------------ subcarrier_map


@case(kernel="subcarrier_map", name="dab_mode1", seed=991)
def subcarrier_map_dab_mode1(rng):
    steps = 2
    carriers = interleaving()
    lanes = carriers % FFT_SIZE
    x = pairs(rng.standard_normal((steps * CARRIERS, 2)).astype(F32))
    expected = np.zeros(steps * FFT_SIZE, dtype=np.complex64)
    for t in range(steps):
        expected[t * FFT_SIZE + lanes] = x[t * CARRIERS : (t + 1) * CARRIERS]
    return dict(
        params={"fft_size": FFT_SIZE, "carriers": CARRIERS, "steps": steps, **LCG},
        arrays={
            "carrier": Array("i32", carriers),
            "lane": Array("i32", lanes),
            "input": Array("cf32", x),
            "expected": Array("cf32", expected),
        },
        tolerance={"class": "bit_exact"},
        notes="the frequency interleaving of EN 300 401 clause 14.6.1 as a scatter: carrier[n] = F(n), lane[n] = "
        "F(n) mod 2048 (the bin order of an ifft without shift), expected[2048 t + lane[n]] = "
        "input[1536 t + n], the other lanes +0 + j0",
    )


# ---------------------------------------------------------------------- from_lanes


def raised_cosine(length):
    """The rising taper, each value rounded once from float64; its reverse is the falling one."""
    w = np.array([(1.0 - math.cos(math.pi * (2 * i + 1) / (2 * length))) / 2.0 for i in range(length)])
    # Complementary: at every place the two edges add up to 1.
    assert np.abs(w + w[::-1] - 1.0).max() < 1e-15
    # No value lies so close to the middle of two float32 values that the last bits of cos decide.
    near = np.abs(w[:, None] * (1.0 + np.array([-1e-14, 1e-14])))
    assert np.array_equal(near[:, 0].astype(F32), near[:, 1].astype(F32))
    return w.astype(F32)


def from_lanes_case(rng, window):
    count, join = 8, 40
    symbols = (rng.standard_normal((count, FFT_SIZE, 2)) * 0.3).astype(F32)
    steps = SYMBOLS + 2
    order = [int(rng.integers(count))]
    while len(order) < steps:
        s = int(rng.integers(count - 1))
        order.append(s + (s >= order[-1]))
    samples = FRAME_LEN + NULL_LEN + 2 * SYMBOL_LEN
    out = np.zeros((samples, 2), dtype=F32)
    rise = raised_cosine(window)[:, None] if window else None
    starts = []
    for t, s in enumerate(order):
        frame, i = divmod(t, SYMBOLS)
        at = frame * FRAME_LEN + NULL_LEN + i * SYMBOL_LEN
        starts.append(at)
        useful = symbols[s]
        whole = np.concatenate([useful[-GUARD_LEN:], useful])
        if window:
            whole[:window] = whole[:window] * rise
            if i > 0:
                tail = symbols[order[t - 1]][:window] * rise[::-1]
                whole[:window] = tail + whole[:window]
            if i == SYMBOLS - 1:
                # The falling edge of the last symbol of the frame, in the null symbol of the next.
                out[at + SYMBOL_LEN : at + SYMBOL_LEN + window] = useful[:window] * rise[::-1]
        assert whole.dtype == F32
        out[at : at + SYMBOL_LEN] = whole
    head = NULL_LEN + 4 * SYMBOL_LEN
    end = FRAME_LEN - 2 * SYMBOL_LEN
    sections = [(0, head)] + [(at, join) for at in starts if head <= at < end] + [(end, samples - end)]
    assert window < join and len(sections) == SYMBOLS - 4
    arrays = {
        "symbols": Array("cf32", pairs(symbols)),
        "order": Array("u8", np.array(order)),
        "section_start": Array("i32", np.array([a for a, _ in sections])),
        "section_len": Array("i32", np.array([n for _, n in sections])),
        "expected": Array("cf32", pairs(np.concatenate([out[a : a + n] for a, n in sections]))),
    }
    edge = ""
    if window:
        arrays["taper"] = Array("f32", rise[:, 0])
        edge = (
            f"; with the edge window the first {window} samples of a symbol are multiplied by taper, the first "
            f"{window} of its useful part once more by the reverse of taper and added to the first {window} "
            "samples of the next segment, one float32 product per component and one sum"
        )
    return dict(
        params={
            "fft_size": FFT_SIZE,
            "guard": "cp",
            "guard_len": GUARD_LEN,
            "null_len": NULL_LEN,
            "symbols_per_frame": SYMBOLS,
            "window_len": window,
            "steps": steps,
            "pool_symbols": count,
            "samples": samples,
        },
        arrays=arrays,
        tolerance={"class": "bit_exact"},
        model="float32",
        notes="step t is the symbol order[t] of the pool; per frame 2656 zeros, then per symbol its last 504 and "
        "all 2048 samples; expected: the output samples section_start .. section_start + section_len of every "
        "section, one after the other" + edge,
    )


@case(kernel="from_lanes", name="dab_mode1", seed=992)
def from_lanes_dab_mode1(rng):
    return from_lanes_case(rng, 0)


@case(kernel="from_lanes", name="dab_mode1_window32", seed=992)
def from_lanes_dab_mode1_window32(rng):
    return from_lanes_case(rng, 32)


# ------------------------------------------------------------------------ ofdm_mod


def modulate(bits, carriers):
    """The frames of ``bits`` in float64: clauses 14.5 (mapper), 14.6.1 (interleaving), 14.7
    (differential modulation, in whole eighths of a turn) and 14.2 (the frame)."""
    lanes = carriers % FFT_SIZE
    reference = phase_reference()
    frames = bits.reshape(-1, SYMBOLS - 1, 2, CARRIERS)
    signal = np.zeros(len(frames) * FRAME_LEN, dtype=np.complex128)
    # (p_n, p_(n + K)) = (0, 0), (0, 1), (1, 0), (1, 1) are 1, 7, 3 and 5 eighths.
    mapper = np.array([[1, 7], [3, 5]])
    for f, frame in enumerate(frames):
        phases = reference.copy()
        for i in range(SYMBOLS):
            if i > 0:
                first, second = frame[i - 1]
                phases[lanes] = (phases[lanes] + mapper[first, second]) % 8
            re, im = unit(phases)
            useful = np.fft.ifft(re + 1j * im)
            at = f * FRAME_LEN + NULL_LEN + i * SYMBOL_LEN
            signal[at : at + GUARD_LEN] = useful[-GUARD_LEN:]
            signal[at + GUARD_LEN : at + SYMBOL_LEN] = useful
    return signal


@case(kernel="ofdm_mod", name="dab_mode1", seed=993)
def ofdm_mod_dab_mode1(rng):
    frames = 2
    carriers = interleaving()
    bits = rng.integers(0, 2, frames * (SYMBOLS - 1) * 2 * CARRIERS).astype(np.uint8)
    signal = modulate(bits, carriers)
    assert len(signal) == frames * FRAME_LEN
    # The receiver of the receive side gives the bits back, every soft bit at its ideal value +-1.
    soft = receive(signal, carriers)
    assert np.abs(soft - (2.0 * bits - 1.0)).max() < 1e-12
    assert math.gcd(SAMPLE_STRIDE, SYMBOL_LEN) == 1
    return dict(
        params={
            "fft_size": FFT_SIZE,
            "guard_len": GUARD_LEN,
            "null_len": NULL_LEN,
            "symbols_per_frame": SYMBOLS,
            "carriers": CARRIERS,
            "frames": frames,
            "samples": len(signal),
            "soft_bits": len(bits),
            "sample_offset": 0,
            "sample_stride": SAMPLE_STRIDE,
            "scale": "inverse",
            "window_len": 0,
        },
        arrays={
            "bits": Array("u8", np.packbits(bits)),
            "expected": Array("cf64", signal[::SAMPLE_STRIDE]),
        },
        tolerance={"class": "tolerance", "snr_db_min": 109.0, "skip": 0},
        notes="two DAB mode I frames (EN 300 401 clause 14) of the bits, packed MSB first, per symbol the 1536 bits of "
        "the real and the 1536 of the imaginary parts, bit 0 the positive level: per frame 2656 zeros, the phase "
        "reference symbol and 75 symbols with the last 504 of their 2048 samples in front; carriers of "
        "magnitude 1, inverse transform with 1/2048; expected: every 37th of the 393216 samples in float64",
    )


# --------------------------------------------------------- the phase reference symbol


def phase_reference_check():
    """Checks of tables 23 and 24 that do not go through ``phase_reference``."""
    rows = [[int(v) for v in line.split()] for line in TABLE_23_PRINTED.split("\n") if line]
    assert len(rows) == 24
    for r, row in enumerate(rows):
        assert row[:3] == [-768 + 32 * r, -737 + 32 * r, -768 + 32 * r], r
        assert row[5:8] == [1 + 32 * r, 32 + 32 * r, 1 + 32 * r], r
        assert (tuple(row[3:5]), tuple(row[8:10])) == (TABLE_23_NEGATIVE[r], TABLE_23_POSITIVE[r]), r
        # The rows of table 24 are taken in turn, upwards below the centre and downwards above it.
        assert (row[3], row[8]) == (r % 4, -r % 4), r
    # The rows of table 24 begin with 0 and are sequences with the correlations 16, 4, 0, 4, 0 ..
    # (magnitudes, cyclic, period 16), and any two of them are orthogonal: a changed value breaks this.
    turn = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def correlation(a, b, shift):
        d = [turn[(a[(j + shift) % 16] - b[j]) % 4] for j in range(16)]
        return sum(re for re, _ in d) ** 2 + sum(im for _, im in d) ** 2

    for i, a in enumerate(TABLE_24):
        assert a[0] == 0
        assert [correlation(a, a, s) for s in range(16)] == [256] + [16, 0] * 7 + [16], i
        assert all(correlation(a, b, 0) == 0 for b in TABLE_24[:i]), i


@case(kernel="dab", name="prs", seed=993)
def dab_prs(rng):
    phase_reference_check()
    eighths = phase_reference()
    half = CARRIERS // 2
    carriers = np.array([k for k in range(-half, half + 1) if k != 0])
    turns = eighths[carriers % FFT_SIZE]
    assert np.all((turns >= 0) & (turns % 2 == 0))
    turns //= 2
    # Values without a sign of a zero, on the lanes by a table of their own.
    lanes = np.zeros(FFT_SIZE, dtype=np.complex64)
    for k, q in zip(carriers.tolist(), turns.tolist()):
        lanes[k if k >= 0 else FFT_SIZE + k] = (1.0, 1.0j, complex(-1.0, 0.0), complex(0.0, -1.0))[q]
    # They are the phases of the modulator.
    re, im = unit(eighths)
    assert np.array_equal(lanes.real, re) and np.array_equal(lanes.imag, im)
    # Against itself displaced by whole carriers the symbol has one peak, K, at 0: the next 15 carriers on
    # both sides stay below a tenth of it. The turns are counted, so the sums are exact.
    spectrum = np.where(eighths >= 0, eighths // 2, -1).tolist()
    for shift in range(-15, 16):
        count = [0] * 4
        for lane, q in enumerate(spectrum):
            p = spectrum[(lane - shift) % FFT_SIZE]
            if q >= 0 and p >= 0:
                count[(q - p) % 4] += 1
        power = (count[0] - count[2]) ** 2 + (count[1] - count[3]) ** 2
        assert power == CARRIERS**2 if shift == 0 else 100 * power < CARRIERS**2, shift
    return dict(
        params={"fft_size": FFT_SIZE, "carriers": CARRIERS},
        arrays={
            "carrier": Array("i32", carriers),
            "quarter_turns": Array("u8", turns),
            "lanes": Array("cf32", lanes),
        },
        tolerance={"class": "bit_exact"},
        notes="the phase reference symbol of EN 300 401 clause 14.3.2, tables 23 and 24: phi_k = pi / 2 "
        "quarter_turns; lanes: exp(j phi_k) on lane k mod 2048, +0 + j0 on the others; nothing is random",
    )


# ----------------------------------------------------------------------- ofdm_sync

# A small OFDM frame of its own for the synchronisation: a null symbol and four symbols, the first
# the reference, no DAB numbers.
SYNC_N = 256
SYNC_G = 64
SYNC_NULL = 320
SYNC_SYMBOLS = 4
SYNC_HALF = 64  # the carriers -64 .. 64 without 0
SYNC_RATE = 256_000  # a carrier spacing of 1000 Hz
SYNC_FRAMES = 4
SYNC_MARGIN = 32  # the default guard_margin of the block
SYNC_SYMBOL = SYNC_N + SYNC_G
SYNC_FRAME = SYNC_NULL + SYNC_SYMBOLS * SYNC_SYMBOL


def sync_carriers():
    return np.array([k for k in range(-SYNC_HALF, SYNC_HALF + 1) if k != 0])


def sync_qpsk(rng):
    """A QPSK point of magnitude 1 per carrier on the lanes ``k mod N``, zeros elsewhere."""
    lanes = np.zeros(SYNC_N, dtype=np.complex128)
    q = rng.integers(0, 4, len(sync_carriers()))
    lanes[sync_carriers() % SYNC_N] = np.exp(0.5j * math.pi * q + 0.25j * math.pi)
    return lanes


def sync_signal(rng, reference):
    """``SYNC_FRAMES`` frames: per frame the null symbol (zeros), the reference symbol and random
    QPSK symbols, each with the last ``SYNC_G`` samples of its useful part in front."""
    frames = []
    for _ in range(SYNC_FRAMES):
        frame = [np.zeros(SYNC_NULL, dtype=np.complex128)]
        for s in range(SYNC_SYMBOLS):
            lanes = reference if s == 0 else sync_qpsk(rng)
            useful = np.fft.ifft(lanes)
            frame += [useful[-SYNC_G:], useful]
        frames.append(np.concatenate(frame))
    return np.concatenate(frames)


def sync_products(y):
    """``y[l + 1] conj(y[l])`` of the lanes, the last one wrapping to lane 0."""
    return np.roll(y, -1) * np.conj(y)


def sync_case(shift, fraction, echoes, rng):
    reference = sync_qpsk(rng)
    signal = sync_signal(rng, reference)
    # The channel: whole-sample echoes, then the frequency offset from sample 0 on.
    x = signal.copy()
    for delay, gain in echoes:
        x[delay:] += gain * signal[: len(signal) - delay]
    n = np.arange(len(x))
    x = x * np.exp(2j * math.pi * (shift + fraction) * n / SYNC_N)
    # The integer search of the block in float64: the differential products of the lanes of the
    # first reference symbol, its fraction taken out, against those of the reference, shifted by
    # -32 .. 32 lanes; the largest magnitude is at `shift`, far above the others.
    at = SYNC_NULL + SYNC_G - SYNC_MARGIN
    window = x[at : at + SYNC_N] * np.exp(-2j * math.pi * fraction * np.arange(SYNC_N) / SYNC_N)
    d_y = sync_products(np.fft.fft(window))
    d_p = sync_products(reference)
    metric = [abs(np.sum(np.roll(d_y, -m) * np.conj(d_p))) for m in range(-32, 33)]
    assert int(np.argmax(metric)) - 32 == shift
    assert sorted(metric)[-2] < 0.5 * max(metric)
    # The first path: the impulse response of the channel lies `SYNC_MARGIN` samples behind the
    # start of the window, its first path is the direct one at lag 0.
    y = np.fft.fft(window)
    h = np.roll(y, -shift) * np.conj(reference)
    ir = np.abs(np.fft.ifft(h)) ** 2
    assert int(np.argmax(ir)) == SYNC_MARGIN + max((d for d, g in echoes if abs(g) > 1), default=0)
    assert ir[SYNC_MARGIN] > 0.1 * ir.max()
    return dict(
        params={
            "fft_size": SYNC_N,
            "guard_len": SYNC_G,
            "null_len": SYNC_NULL,
            "symbols_per_frame": SYNC_SYMBOLS,
            "frames": SYNC_FRAMES,
            "sample_rate_hz": SYNC_RATE,
            "guard_margin": SYNC_MARGIN,
            "shift": shift,
            "fraction": fraction,
            "cfo_hz": (shift + fraction) * SYNC_RATE / SYNC_N,
            # The first sample of the window of the reference symbol of frame 0 in the input.
            "window": at,
        },
        arrays={
            "reference": Array("cf32", reference.astype(np.complex64)),
            "input": Array("cf32", x.astype(np.complex64)),
        },
        # The estimates of the block against the float64 model: the shift and the window exact,
        # the offset in Hz within a hundredth of a carrier (the fraction comes from the guard
        # intervals of two or three symbols of 64 samples, whose first samples hold the tail of
        # the resampler over the symbol before).
        tolerance={"class": "max_abs_err", "max_abs_err": 0.01 * SYNC_RATE / SYNC_N, "skip": 0},
        notes=f"{SYNC_FRAMES} frames of a null symbol of {SYNC_NULL} zeros and {SYNC_SYMBOLS} symbols "
        f"of N = {SYNC_N} with a cyclic prefix of {SYNC_G}, symbol 0 the reference (QPSK on the carriers "
        f"-{SYNC_HALF} .. {SYNC_HALF} without 0, magnitude 1, on the lanes k mod N), the others random "
        "QPSK; useful parts ifft(lanes); echoes "
        + (", ".join(f"{g} at {d} samples" for d, g in echoes) or "none")
        + f"; then exp(j 2 pi (shift + fraction) n / N). window: the first sample of the window of the "
        f"first reference symbol, guard_margin samples inside its guard interval; the integer "
        "search over -32 .. 32 in float64 finds shift, the impulse response has its first path at "
        "guard_margin",
    )


@case(kernel="ofdm_sync", name="integer_offset", seed=940)
def ofdm_sync_integer_offset(rng):
    return sync_case(shift=-11, fraction=0.3125, echoes=(), rng=rng)


@case(kernel="ofdm_sync", name="two_path", seed=941)
def ofdm_sync_two_path(rng):
    # The echo is stronger than the direct path: the window follows the first path, not the peak.
    return sync_case(shift=0, fraction=0.0, echoes=((20, 1.5),), rng=rng)
