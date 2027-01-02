"""Cases of the fast information channel of DAB (``dab``): the groups (FIGs) as JSON text, and
one frame of the channel from soft bits to its blocks.

Written from EN 300 401 V2.1.1 and TS 101 756 V2.4.1 (R126), independently of the Rust tables.

- ``fig`` (seed 960): data fields of 30 bytes (clause 5.2.1), ``fibs`` back to back, and for each
  one the list of its JSON texts in ``lines``. Every FIG of the tables is there with all fields at
  their minimum, at their maximum (the reserved bits set) and with random values; then the
  labels of every character set and every code of the EBU repertoire, FIGs of types and extensions
  without a table, and FIGs that end inside a field or go beyond the block.
- ``fic`` (seed 961): 12 blocks of 32 bytes (``fibs``) with their CRC (clause 5.2.1, annex E), 3 per
  FIC block, the energy dispersal (clause 10, the register restarted per FIC block), the mother code with 6 zero bits as tail (clause 11.1) and the puncturing of mode I (clause 11.2): ``soft``, 9216 values, +1 for the bit 1.

A text holds the fields in the order of the bits; a reserved field is left out while it is zero.
"""

import json

import numpy as np

from ..registry import Array, case
from .fec import keep_mask

DATA = 30

# TS 101 756, table C.1 by rows of the high nibble: the code points from -0 to -F, 0000 where the
# table is empty.
EBU = """
0000 0118 012E 0172 0102 0116 010E 0218 021A 010A 0000 0000 0120 0139 017B 0143
0105 0119 012F 0173 0103 0117 010F 0219 021B 010B 0147 011A 0121 013A 017C 0000
0020 0021 0022 0023 0142 0025 0026 0027 0028 0029 002A 002B 002C 002D 002E 002F
0030 0031 0032 0033 0034 0035 0036 0037 0038 0039 003A 003B 003C 003D 003E 003F
0040 0041 0042 0043 0044 0045 0046 0047 0048 0049 004A 004B 004C 004D 004E 004F
0050 0051 0052 0053 0054 0055 0056 0057 0058 0059 005A 005B 016E 005D 0141 005F
0104 0061 0062 0063 0064 0065 0066 0067 0068 0069 006A 006B 006C 006D 006E 006F
0070 0071 0072 0073 0074 0075 0076 0077 0078 0079 007A 00AB 016F 00BB 013D 0126
00E1 00E0 00E9 00E8 00ED 00EC 00F3 00F2 00FA 00F9 00D1 00C7 015E 00DF 00A1 0178
00E2 00E4 00EA 00EB 00EE 00EF 00F4 00F6 00FB 00FC 00F1 00E7 015F 011F 0131 00FF
0136 0145 00A9 0122 011E 011B 0148 0151 0150 20AC 00A3 0024 0100 0112 012A 016A
0137 0146 013B 0123 013C 0130 0144 0171 0170 00BF 013E 00B0 0101 0113 012B 016B
00C1 00C0 00C9 00C8 00CD 00CC 00D3 00D2 00DA 00D9 0158 010C 0160 017D 00D0 013F
00C2 00C4 00CA 00CB 00CE 00CF 00D4 00D6 00DB 00DC 0159 010D 0161 017E 0111 0140
00C3 00C5 00C6 0152 0177 00DD 00D5 00D8 00DE 014A 0154 0106 015A 0179 0164 00F0
00E3 00E5 00E6 0153 0175 00FD 00F5 00F8 00FE 014B 0155 0107 015B 017A 0165 0127
"""
EBU = [int(v, 16) for v in EBU.split()]


class Fig:
    """Writes the data field of a FIG bit by bit, and its texts beside it."""

    def __init__(self, pick):
        self.bits = []
        self.fields = {}
        self.lines = []
        self.pick = pick

    def put(self, name, width, value=None, flag=False, reserved=False):
        """A number: drawn by ``pick`` without a value."""
        value = self.pick(width) if value is None else value
        assert 0 <= value < 1 << width, (name, value)
        self.bits += [value >> (width - 1 - i) & 1 for i in range(width)]
        if not (reserved and value == 0):
            self.fields[name] = bool(value) if flag else value
        return value

    def raw(self, name, data):
        for b in data:
            self.bits += [b >> (7 - i) & 1 for i in range(8)]
        if name is not None:
            self.fields[name] = bytes(data).hex()

    def text(self, data, text):
        self.raw(None, data)
        self.fields["label"] = text

    def line(self):
        self.lines.append(dict(self.fields))

    def size(self):
        assert len(self.bits) % 8 == 0, len(self.bits)
        return len(self.bits) // 8


def finish(kind, fig):
    """The bytes of the FIG with its header, and its texts."""
    n = fig.size()
    body = np.packbits(np.array(fig.bits, dtype=np.uint8)).tobytes() if n else b""
    return bytes([kind << 5 | n]) + body, [{"type": kind, "len": n, **f} for f in fig.lines]


def header0(f, ext, pd=0):
    f.put("cn", 1, flag=True)
    f.put("oe", 1, flag=True)
    f.put("pd", 1, pd, flag=True)
    f.put("ext", 5, ext)


def items(f, count, write):
    """``count`` items behind the fields so far, a text each."""
    for i in range(count):
        before = dict(f.fields)
        write(f, i)
        f.line()
        f.fields = before


def sid(f, pd):
    f.put("sid", 32 if pd else 16)


def fig_0_0(f, change):
    """Clause 6.4.1."""
    header0(f, 0)
    f.put("eid", 16)
    f.put("change", 2, change)
    f.put("alarm", 1, flag=True)
    f.put("cif_high", 5, min(f.pick(5), 19))
    f.put("cif_low", 8, min(f.pick(8), 249))
    if change:
        f.put("occurrence", 8)
    f.line()


def fig_0_1(f, forms):
    """Clause 6.2.1; ``forms`` lists the long flags of the sub-channels."""
    header0(f, 1)

    def item(f, i):
        f.put("subchid", 6)
        f.put("start_cu", 10)
        f.put("long", 1, forms[i], flag=True)
        if forms[i]:
            f.put("option", 3)
            f.put("level", 2)
            f.put("size_cu", 10)
        else:
            f.put("table_switch", 1, reserved=True)
            f.put("table_index", 6)

    items(f, len(forms), item)


def fig_0_2(f, pd, services):
    """Clause 6.3.1; a service lists the transport mechanisms of its components."""
    header0(f, 2, pd)
    for tmids in services:
        outer = dict(f.fields)
        sid(f, pd)
        f.put("rfa", 1, reserved=True)
        f.put("caid", 3)
        f.put("components", 4, len(tmids))

        def item(f, i):
            t = tmids[i]
            f.put("tmid", 2, t)
            if t == 2:
                f.put("reserved", 14)
                return
            if t == 3:
                f.put("scid", 12)
            else:
                f.put("ascty" if t == 0 else "dscty", 6)
                f.put("subchid", 6)
            f.put("primary", 1, flag=True)
            f.put("ca", 1, flag=True)

        items(f, len(tmids), item)
        if not tmids:
            f.line()
        f.fields = outer


def fig_0_3(f, caorg):
    """Clause 6.3.2."""
    header0(f, 3)

    def item(f, i):
        f.put("scid", 12)
        f.put("rfa", 3, reserved=True)
        f.put("caorg_flag", 1, caorg[i], flag=True)
        f.put("dg", 1, flag=True)
        f.put("rfu", 1, reserved=True)
        f.put("dscty", 6)
        f.put("subchid", 6)
        f.put("address", 10)
        if caorg[i]:
            f.put("caorg", 16)

    items(f, len(caorg), item)


def fig_0_10(f, long):
    """Clause 8.1.3.1."""
    header0(f, 10)
    f.put("rfu", 1, reserved=True)
    f.put("mjd", 17)
    f.put("lsi", 1, flag=True)
    f.put("rfa", 1, reserved=True)
    f.put("long", 1, long, flag=True)
    f.put("hours", 5)
    f.put("minutes", 6)
    if long:
        f.put("seconds", 6)
        f.put("milliseconds", 10)
    f.line()


def fig_0_13(f, pd, services):
    """Clause 6.3.6; a service lists the lengths of the data of its applications."""
    header0(f, 13, pd)
    for lengths in services:
        outer = dict(f.fields)
        sid(f, pd)
        f.put("scids", 4)
        f.put("applications", 4, len(lengths))

        def item(f, i):
            f.put("application", 11)
            f.put("data_len", 5, lengths[i])
            f.raw("data", [f.pick(8) for _ in range(lengths[i])])

        items(f, len(lengths), item)
        if not lengths:
            f.line()
        f.fields = outer


def fig_0_17(f, count):
    """Clause 8.1.5."""
    header0(f, 17)

    def item(f, _):
        f.put("sid", 16)
        f.put("dynamic", 1, flag=True)
        f.put("rfa1", 1, reserved=True)
        f.put("rfu1", 2, reserved=True)
        f.put("rfa2", 6, reserved=True)
        f.put("rfu2", 1, reserved=True)
        f.put("pty", 5)

    items(f, count, item)


def fig_0_18(f, clusters):
    """Clause 8.1.6.1."""
    header0(f, 18)

    def item(f, i):
        f.put("sid", 16)
        f.put("asu", 16)
        f.put("rfa", 5, reserved=True)
        f.put("clusters", 3, clusters[i])
        f.raw("cluster_ids", [f.pick(8) for _ in range(clusters[i])])

    items(f, len(clusters), item)


def fig_0_19(f, count):
    """Clause 8.1.6.2."""
    header0(f, 19)

    def item(f, _):
        f.put("cluster", 8)
        f.put("asw", 16)
        f.put("new", 1, flag=True)
        f.put("rfa", 1, reserved=True)
        f.put("subchid", 6)

    items(f, count, item)


def identifier(f, ext, pd):
    """The identifier fields of the labels (clauses 8.1.13 and 8.1.14)."""
    if ext == 0:
        f.put("eid", 16)
    elif ext == 1:
        f.put("sid", 16)
    elif ext == 5:
        f.put("sid", 32)
    else:
        f.put("pd", 1, pd, flag=True)
        f.put("rfa", 3, reserved=True)
        f.put("scids", 4)
        sid(f, pd)
        if ext == 6:
            f.put("rfa2", 2, reserved=True)
            f.put("rfu2", 1, reserved=True)
            f.put("xpad", 5)


def ebu_text(data):
    return "".join(chr(EBU[b]) if EBU[b] else "\ufffd" for b in bytes(data).rstrip(b"\0"))


def fig_1(f, ext, charset, data, text, pd=0):
    """Clause 5.2.2.2."""
    assert len(data) == 16
    f.put("charset", 4, charset)
    f.put("rfu", 1, reserved=True)
    f.put("ext", 3, ext)
    identifier(f, ext, pd)
    if text is None:
        f.raw("label_raw", data)
    else:
        f.text(data, text)
    f.put("short_mask", 16)
    f.line()


def fig_2(f, ext, ucs2, text, segments, segment, pd=0):
    """Clause 5.2.2.3: the segment ``segment`` of ``segments``."""
    f.put("toggle", 1)
    f.put("segment", 3, segment)
    f.put("rfu", 1, reserved=True)
    f.put("ext", 3, ext)
    identifier(f, ext, pd)
    data = text.encode("utf-16-be" if ucs2 else "utf-8")
    half = len(data) // segments
    if segment == 0:
        f.put("ucs2", 1, int(ucs2), flag=True)
        f.put("last_segment", 3, segments - 1)
        f.put("rfa3", 4, reserved=True)
        f.put("short_mask", 16)
        if segments == 1:
            f.text(data, text)
        else:
            f.raw("part", data[:half])
    else:
        f.raw("part", data[half:])
    f.line()


def figs(pick, rng):
    """The FIGs of the tables with the values of ``pick``."""
    def make(kind, write, *args, **more):
        f = Fig(pick)
        write(f, *args, **more)
        return finish(kind, f)

    label = [int(v) for v in rng.integers(0x20, 0x100, 12)] + [0] * 4
    ucs = "Ω-Ж 7€ß"
    out = [
        make(0, fig_0_0, 0), make(0, fig_0_0, 3), make(0, fig_0_0, 1),
        make(0, fig_0_1, [0] * 9), make(0, fig_0_1, [1] * 7), make(0, fig_0_1, [0, 1, 0, 1, 1]),
        make(0, fig_0_2, 0, [[0], [0, 1, 2, 3], []]), make(0, fig_0_2, 1, [[1], [3, 3, 3]]),
        make(0, fig_0_2, 0, [[3] * 12]), make(0, fig_0_2, 1, [[3] * 11]),
        make(0, fig_0_3, [0, 1, 0, 1]),
        make(0, fig_0_10, 0), make(0, fig_0_10, 1),
        make(0, fig_0_13, 0, [[0, 2], []]), make(0, fig_0_13, 1, [[1, 1, 3]]),
        make(0, fig_0_13, 0, [[23]]),
        make(0, fig_0_17, 7), make(0, fig_0_18, [0, 7, 2]), make(0, fig_0_19, 7),
    ]
    for ext in (0, 1, 4, 5, 6):
        for pd in (0, 1) if ext in (4, 6) else (0,):
            out += [
                make(1, fig_1, ext, 0, label, ebu_text(label), pd=pd),
                make(2, fig_2, ext, False, "Größe \"1\" \\", 1, 0, pd=pd),
                make(2, fig_2, ext, True, "ŁΩ", 1, 0, pd=pd),
                make(2, fig_2, ext, False, "Übertragung €", 2, 0, pd=pd),
                make(2, fig_2, ext, False, "Übertragung €", 2, 1, pd=pd),
            ]
    out += [
        make(1, fig_1, 1, 6, ucs.encode("utf-16-be").ljust(16, b"\0"), ucs),
        make(1, fig_1, 0, 15, ucs.encode("utf-8").ljust(16, b"\0"), ucs),
        make(1, fig_1, 1, 1, label, None),
    ]
    return out


def unread():
    """FIGs without a table, and FIGs with an error: (bytes, texts, last of its block)."""
    flags = {"cn": False, "oe": False, "pd": False}
    one = {"subchid": 1, "start_cu": 2, "long": False, "table_index": 3}
    return [
        # Types 3 to 6 and the type 7 that is no end marker.
        (bytes([0x62, 0xAB, 0xCD]), [{"type": 3, "len": 2, "raw": "abcd"}], False),
        (bytes([0xC1, 0x01]), [{"type": 6, "len": 1, "raw": "01"}], False),
        (bytes([0xE1, 0xFF]), [{"type": 7, "len": 1, "raw": "ff"}], False),
        (bytes([0x80]), [{"type": 4, "len": 0, "raw": ""}], False),
        # Extensions without a table.
        (bytes([0x03, 0x05, 0x12, 0x34]), [{"type": 0, "len": 3, **flags, "ext": 5, "raw": "1234"}], False),
        (bytes([0x23, 0x02, 0x12, 0x34]), [{"type": 1, "len": 3, "charset": 0, "ext": 2, "raw": "1234"}], False),
        (bytes([0x42, 0x03, 0x12]), [{"type": 2, "len": 2, "toggle": 0, "segment": 0, "ext": 3, "raw": "12"}], False),
        # No data field where the type needs one.
        (bytes([0x00]), [{"type": 0, "len": 0, "raw": "", "error": "truncated"}], False),
        # A second sub-channel that ends inside its fields.
        (bytes([0x06, 0x01, 0x04, 0x02, 0x03, 0xAA, 0xBB]),
         [{"type": 0, "len": 6, **flags, "ext": 1, **one},
          {"type": 0, "len": 6, **flags, "ext": 1, "raw": "aabb", "error": "truncated"}], False),
        # Bytes behind the last field.
        (bytes([0x07, 0x00, 0x10, 0x01, 0x00, 0x05, 0x77, 0x88]),
         [{"type": 0, "len": 7, **flags, "ext": 0, "eid": 0x1001, "change": 0, "alarm": False,
           "cif_high": 0, "cif_low": 5, "raw": "7788"}], False),
        # A length beyond the block.
        (bytes([0x1D, 0x01, 0x04, 0x02]), [{"type": 0, "len": 29, "raw": "0104020000000000", "error": "length"}], True),
    ]


def dumps(fields):
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


def pack(entries):
    """The FIGs in order, as many per block as fit; an end marker and zeros behind them."""
    blocks = []
    data, lines = b"", []
    for raw, texts in entries:
        if len(data) + len(raw) > DATA:
            blocks.append((data, lines))
            data, lines = b"", []
        data += raw
        lines = lines + texts
    blocks.append((data, lines))
    return [((d + b"\xff").ljust(DATA, b"\0")[:DATA], ls) for d, ls in blocks]


@case("dab", "fig", 960)
def fig(rng):
    blocks = [(b"\xff".ljust(DATA, b"\0"), [])]
    blocks += pack(figs(lambda _: 0, rng))
    blocks += pack(figs(lambda w: (1 << w) - 1, rng))
    for _ in range(6):
        blocks += pack(figs(lambda w: int(rng.integers(0, 1 << w)), rng))
    # Every code of the EBU repertoire.
    every = []
    for start in range(0, 256, 16):
        data = list(range(start, start + 16))
        f = Fig(lambda _: 0)
        fig_1(f, 1, 0, data, ebu_text(data))
        every.append(finish(1, f))
    blocks += pack(every)
    errors = unread()
    blocks += pack([(b, t) for b, t, last in errors if not last])
    for b, t, last in errors:
        if last:
            # 8 bytes of the block are left behind its header.
            front = bytes([0x74]) + bytes(20)
            skip = [{"type": 3, "len": 20, "raw": "00" * 20}]
            blocks.append(((front + b).ljust(DATA, b"\0"), skip + t))
    params = {"lines": [[dumps(t) for t in ls] for _, ls in blocks]}
    assert max(len(t.encode()) for ls in params["lines"] for t in ls) <= 256
    return {
        "params": params,
        "arrays": {"fibs": Array("u8", np.frombuffer(b"".join(d for d, _ in blocks), dtype=np.uint8))},
        "tolerance": {"class": "bit_exact"},
        "notes": "the FIGs of EN 300 401 as JSON text, one list per block of 30 bytes",
    }


def crc16(data):
    """Annex E: ``x^16 + x^12 + x^5 + 1``, all ones at the start, complemented."""
    reg = 0xFFFF
    for b in data:
        for i in range(8):
            top = (reg >> 15 ^ b >> (7 - i)) & 1
            reg = (reg << 1 & 0xFFFF) ^ (0x1021 if top else 0)
    return reg ^ 0xFFFF


def dispersal(n):
    """Clause 10: ``x^9 + x^5 + 1``, all ones at the start."""
    reg = [1] * 9
    out = []
    for _ in range(n):
        bit = reg[4] ^ reg[8]
        reg = [bit] + reg[:8]
        out.append(bit)
    return out


def mother(bits):
    """Clause 11.1.1: the generators 133, 171, 145, 133 octal over ``a_i ... a_(i-6)``."""
    taps = [[0, 2, 3, 5, 6], [0, 1, 2, 3, 6], [0, 1, 4, 6], [0, 2, 3, 5, 6]]
    a = [0] * 6 + list(bits) + [0] * 6
    return [sum(a[i - d] for d in t) & 1 for i in range(6, len(a)) for t in taps]


@case("dab", "fic", 961)
def fic(rng):
    fibs = b""
    for _ in range(12):
        data = bytes(int(v) for v in rng.integers(0, 256, DATA))
        fibs += data + crc16(data).to_bytes(2, "big")
    keep, coded = keep_mask([(21, 16), (3, 15)], 0)
    soft = []
    for k in range(4):
        block = np.unpackbits(np.frombuffer(fibs[96 * k:96 * k + 96], dtype=np.uint8))
        bits = [int(b) ^ d for b, d in zip(block, dispersal(768))]
        sent = np.array(mother(bits))[keep == 1]
        assert len(sent) == coded == 2304
        soft.append(2 * sent - 1)
    return {
        "params": {"fic_bits": 9216},
        "arrays": {
            "fibs": Array("u8", np.frombuffer(fibs, dtype=np.uint8)),
            "soft": Array("i8", np.concatenate(soft)),
        },
        "tolerance": {"class": "bit_exact"},
        "notes": "the FIC of one transmission frame of mode I",
    }
