"""Writes the overview page of the kernel cycles: one self-contained HTML file.

Usage: python3 -I benches/cycles_page.py [--repo DIR] OUT.html

Reads the committed results of the repository DIR (default: the checkout of this script):
`benches/results/cycles/<platform>.json`, `benches/limits.json`, and
the VOLK dispatch tables of `tools/xtask/src/bench.rs` (which protokernel VOLK runs at a level), and
writes one HTML file with inline CSS and JavaScript and no external resource. Nothing is uploaded
and nothing is fetched. The header names the commit (from git, when DIR is a checkout) and the
tools that the results files record.

One block per kernel, sorted by name. A block has a header row with the kernel name and under it
the levels in a fixed order: first the microcontroller proxy `scalar-a72` of O6b, where the scalar
code is measured and reported (its speed judged only where it runs at every level, D3881, D3882; its
accuracy against a foreign opponent judged, D3886), as a row of
its own (D3671), then `sse2`, `sse4.2`, `avx2`, `avx2-runtime`, `avx512`,
`neon` and `simd128`, each followed by an indented row `↳ scalar` for the `_scalar` entry of that
level (information there).
An entry `<entry>_<suffix>` that is the code of `<entry>` measured against a second opponent (see
`second_opponents`) is a further row of its level in the block of `<entry>`.

Columns: Level | Status | Cycles ours | Cycles opponent (same CPUs) | Ratio | SNR delta |
Vectorisation gain | Opponent | Justification. A cell `a / b` holds the reference model and the counter-model of the level (the
legend maps the levels to their CPUs); `simd128` is in cycles like every level since round O4
(D3306): the wasm compiled ahead of time by Cranelift, on the models of `avx2`.

- Status: the entry of `benches/limits.json` (`release`, `dev`, `info`), marked `accuracy trade`
  (D2760) or `contract trade` (D3000), and `unequal` where a judged entry has no SIMD opponent of
  its level and the best available one judges it (the `unequal` text of the entry as its tooltip,
  D3690).
- Ratio: ours / opponent per model; its tooltip gives the SIMD entry against its own scalar of
  the level (information; `avx2-runtime`: against our own `avx2` build).
- SNR delta: ours minus the opponent in dB; the tooltip gives both SNR values.
- Vectorisation gain (O6b, D3404): for a row of scalar code at `avx2` and `neon` (the scalar rows
  and the entries without a SIMD backend, such as `squelch` and the CRCs), the cycles of the code
  built with LLVM's vectorizers off divided by those with them on (the records of `avx2-novec` and
  `neon-novec`, `gains`), per model; `–` elsewhere.
- Opponent: the library and function of `compared_with`, with the VOLK protokernel that runs at the
  level or the build level of the reference; the full text is the tooltip. Our own code is marked
  `own (information)`.
- Justification: why a row is light blue or why a red row is let through: the `slower_because`
  text with its kind as the label, then the `accuracy_trade`, `contract_trade`, `waiver`,
  `accuracy_waiver` and `cycle_waiver` texts of `benches/limits.json` for the entry and level, the
  head shown, the full text on a click. The `info_reason` of an `info` entry is not shown: the
  status says that the row is information (the maintainer's decision of 2026-12-14, D3671).

Colours (judged rows only: `release` or `dev` against a library; D2767): a ratio <= 1.00 green,
<= 1.10 yellow, above 1.10 red, and light blue for a ratio above 1.10 of an entry and level that
states why we are slower: a `slower_because` text (`more work: ...`, `more accurate: ...`,
`more robust: ...`), an `accuracy_trade` or a `contract_trade` (D3050); the caps decide the status,
not the colour. A `waiver` alone (not yet optimised, or the attempts failed) stays red. Rows that
are `info` or compare with our own code get no colour, except the SNR delta of an `info` entry whose
accuracy is judged (`"accuracy": "judged"`, the scalar rows on the proxy, D3886): it is coloured as
on a judged row.

`benches/verify_cycles_page.py` checks a written page against the same files.
"""
import html
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# The records of `benches/results/cycles`: loaded, judged by `benches/limits.json` and turned into
# the rows of the page, with the rules of the gates (a status needs a limit and a foreign opponent).
EXACT = 999.0
# Levels in the order of the page, with their platform.
LEVELS = [("x86_64", "sse2"), ("x86_64", "sse4.2"), ("x86_64", "avx2"), ("x86_64", "avx2-runtime"),
          ("x86_64-avx512", "avx512"), ("aarch64", "neon"), ("wasm32", "simd128"), ("aarch64", "scalar-a72")]
# The kernel prefixes that name the families of the page.
PREFIXES = ["convert", "rotate", "scramble", "fir", "resample", "mag", "quad_demod", "fm_mod", "squelch",
            "window", "power_db", "agc", "dc_block", "deemphasis", "biquad", "dot", "scale",
            "add", "mul", "interleave", "deinterleave", "oscillate", "fft", "rfft"]
# The level judged against the comparison of another level's record (R016), and that level.
RUNTIME, RUNTIME_LIBRARY = "avx2-runtime", "avx2"
# The comparison kinds of the records; every kind but `library` is our own code (R008).
LIBRARY = "library"
KINDS = {LIBRARY, "own_scalar", "own_build", "own_kernel"}
JUDGED = {"release", "dev"}


class TableError(Exception):
    """A row that the page refuses: no limit, no comparison kind, a status against our own code."""


def status_of(limits, name, level):
    """The status of `name` at `level` in `benches/limits.json`; a missing entry is an error."""
    entry = limits.get(name, {}).get(level)
    if not isinstance(entry, dict) or "status" not in entry:
        raise TableError(f"`{name}` at `{level}` has no entry in benches/limits.json")
    return entry["status"]


def kind_of(v, name, level):
    """The `comparison_kind` of a record; a missing or unknown kind is an error."""
    kind = v.get("comparison_kind")
    if kind not in KINDS:
        raise TableError(f"`{name}` at `{level}`: the record has no valid `comparison_kind` ({kind!r}, R008)")
    return kind


def judged_kind(status, kind, name, level):
    """The kind, after the rule that no status is decided by our own code (R008)."""
    if status in JUDGED and kind != LIBRARY:
        raise TableError(f"`{name}` at `{level}` is `{status}` against our own code (`{kind}`): "
                         f"a comparison with our own code is information only (R008)")
    return kind


# The levels with LLVM's vectorizers off (R002), by the level whose build they compare with:
# each record is the scalar code built without the vectorizers against the same entry with them, so
# its ratio is the gain of the vectorisation (cycles off / on). They are no rows of their own: the
# gain is a column of the scalar rows of the overview page (`gains`). The proxy `scalar-a72`
# (R009) is a level of the page like the others.
VECTORIZER_OFF = {"avx2-novec": "avx2", "neon-novec": "neon"}


def load(results_dir):
    """The results documents of the directory, by platform (without the levels with the vectorizers
    off, see `gains`)."""
    docs = {}
    for f in sorted(os.listdir(results_dir)):
        if f.endswith(".json"):
            with open(os.path.join(results_dir, f)) as fh:
                d = json.load(fh)
            d["levels"] = {k: v for k, v in d.get("levels", {}).items() if k not in VECTORIZER_OFF}
            docs[d["platform"]] = d
    return docs


def gains(results_dir):
    """The gain of the vectorisation of the scalar code (R002): {(level, entry): (reference,
    counter)}, cycles of the entry with LLVM's vectorizers off divided by those with them on, the
    ratios of the records of the levels of VECTORIZER_OFF, keyed by the level they compare with."""
    out = {}
    for f in sorted(os.listdir(results_dir)):
        if f.endswith(".json"):
            with open(os.path.join(results_dir, f)) as fh:
                d = json.load(fh)
            for level, base in VECTORIZER_OFF.items():
                for name, v in d.get("levels", {}).get(level, {}).get("entries", {}).items():
                    if "reference_model" in v:
                        out[(base, name)] = (v["reference_model"]["ratio"], v["counter_model"]["ratio"])
    return out


def scalar_opponent(entries, name, v):
    """The record of `<name>_scalar` in `entries` whose foreign opponent judges the SIMD record `v`
    (R007): where `v` compares with our own scalar and the `_scalar` record with a
    library (the measurement binary of the level runs that opponent on the same workload for both
    entries). None otherwise."""
    if name.endswith("_scalar") or v.get("comparison_kind") != "own_scalar":
        return None
    s = entries.get(name + "_scalar")
    if s and "reference_model" in s and s.get("comparison_kind") == LIBRARY:
        return s
    return None


def through_scalar(entries, name, v):
    """The record `v` of `name` as check B judges it (R007): our figures of `v` against the
    opponent's of its `_scalar` record where `scalar_opponent` gives one, else `v` itself. The
    comparison of `v` with our own scalar stays the side of R013 (the scalar's own figures)."""
    s = scalar_opponent(entries, name, v)
    if s is None:
        return v
    def m(key):
        if v[key]["cpu"] != s[key]["cpu"]:
            raise TableError(f"`{name}`: the `_scalar` record is simulated on `{s[key]['cpu']}`, "
                             f"the SIMD record on `{v[key]['cpu']}`")
        o, c = v[key]["ours"]["cycles_per_sample"], s[key]["comparison"]["cycles_per_sample"]
        return {"cpu": v[key]["cpu"], "ours": {"cycles_per_sample": o},
                "comparison": {"cycles_per_sample": c}, "ratio": o / c}
    out = {"compared_with": s.get("compared_with", ""), "comparison_kind": s.get("comparison_kind"),
           "reference_model": m("reference_model"), "counter_model": m("counter_model")}
    snr, ssnr = v.get("snr_db"), s.get("snr_db")
    if snr and ssnr:
        out["snr_db"] = {"ours": snr["ours"], "comparison": ssnr.get("comparison", ssnr.get("other"))}
    return out


def against_library(v, lib):
    """The record `v` of `avx2-runtime` against the comparison of the `avx2` record `lib` (R016):
    the models and the SNR with the comparison's figures of `lib`, the comparison's name, and the
    ratios to our own `avx2` build as information; None without `lib`."""
    if not lib or "reference_model" not in lib:
        return None
    def m(key):
        o, c = v[key]["ours"]["cycles_per_sample"], lib[key]["comparison"]["cycles_per_sample"]
        return {"cpu": v[key]["cpu"], "ours": {"cycles_per_sample": o},
                "comparison": {"cycles_per_sample": c}, "ratio": o / c}
    out = {"compared_with": lib.get("compared_with", ""), "comparison_kind": lib.get("comparison_kind"),
           "reference_model": m("reference_model"),
           "counter_model": m("counter_model"),
           "own": (v["reference_model"]["ratio"], v["counter_model"]["ratio"])}
    snr, lsnr = v.get("snr_db"), lib.get("snr_db")
    if snr and lsnr:
        out["snr_db"] = {"ours": snr["ours"], "comparison": lsnr.get("comparison", lsnr.get("other"))}
    return out


def trades_of(limits):
    """The (entry, level) pairs of `benches/limits.json` with an `accuracy_trade` (R023) or a
    `contract_trade` (R024), each with the kind of its trade."""
    out = {}
    for k, levels in limits.items():
        if k.startswith("_"):
            continue
        for l, e in levels.items():
            if not isinstance(e, dict):
                continue
            if "accuracy_trade" in e:
                out[(k, l)] = "accuracy trade"
            elif "contract_trade" in e:
                out[(k, l)] = "contract trade"
    return out


def page_rows(docs, limits):
    """The rows of the standalone page of the cycles, and the notes of the rows that have no
    numbers (nothing is dropped silently). A row: level, entry, status, comparison kind, `judged`
    (release or dev against a library), `accuracy_judged` (a judged entry, or an `info` entry with
    `"accuracy": "judged"`, R026), ours and the comparison on both models, the ratios, the
    comparison, the SNR, the accuracy trade, the ratios to our own `avx2` build at `avx2-runtime`
    and the cycles of the entry's scalar. A simulated row without a limit or a comparison kind,
    or with a status against our own code, raises TableError."""
    trades = trades_of(limits)
    rows, notes = [], []
    for platform, d in docs.items():
        levels = d.get("levels", {})
        for level, lv in levels.items():
            if level in VECTORIZER_OFF:
                continue
            ents = lv.get("entries", {})
            library = levels.get(RUNTIME_LIBRARY, {}).get("entries", {}) if level == RUNTIME else None
            for name, v in ents.items():
                if "reference_model" not in v:
                    notes.append((level, name, v.get("note") or "not simulated"))
                    continue
                own = None
                if library is not None:
                    lib = library.get(name)
                    judged = against_library(v, lib and "reference_model" in lib and through_scalar(library, name, lib))
                    if judged is None:
                        notes.append((level, name, f"no `{RUNTIME_LIBRARY}` record with the comparison"))
                        continue
                    own, v = judged["own"], judged
                else:
                    v = through_scalar(ents, name, v)
                status = status_of(limits, name, level)
                kind = judged_kind(status, kind_of(v, name, level), name, level)
                fb = None if name.endswith("_scalar") else ents.get(name + "_scalar")
                fb = fb if fb and "reference_model" in fb else None
                r, c = v["reference_model"], v["counter_model"]
                snr = v.get("snr_db") or {}
                rows.append({
                    "level": level, "name": name, "status": status, "kind": kind,
                    "judged": status in JUDGED,
                    # The accuracy of an `info` entry with `"accuracy": "judged"` stays judged
                    # (R026); that of every `release` and `dev` entry is.
                    "accuracy_judged": status in JUDGED
                    or limits.get(name, {}).get(level, {}).get("accuracy") == "judged",
                    "ours": (r["ours"]["cycles_per_sample"], c["ours"]["cycles_per_sample"]),
                    "comparison": (r["comparison"]["cycles_per_sample"], c["comparison"]["cycles_per_sample"]),
                    "ratio": (r["ratio"], c["ratio"]),
                    "compared_with": v.get("compared_with", ""),
                    "snr": (snr.get("ours"), snr.get("comparison", snr.get("other"))),
                    "trade": (name, level) in trades,
                    "own_build": own,
                    "scalar": (fb["reference_model"]["ours"]["cycles_per_sample"],
                                 fb["counter_model"]["ours"]["cycles_per_sample"]) if fb else None,
                })
    return rows, notes


SCALAR = "_scalar"
# The proxy `scalar-a72` comes first, a row of its own (D3671); it reports the speed of the scalar
# code (D3881) and judges its accuracy (D3886).
PROXY = "scalar-a72"
LEVEL_ORDER = [PROXY] + [lvl for _, lvl in LEVELS if lvl != PROXY]
# The texts of benches/limits.json that justify a row, in the order shown: why it is light blue or
# why a red row is let through. The `info_reason` of an `info` entry is not shown (D3671).
REASONS = [("accuracy_trade", "accuracy trade"), ("contract_trade", "contract trade"),
           ("waiver", "waiver"), ("accuracy_waiver", "accuracy waiver"), ("cycle_waiver", "cycle waiver")]
RELEASE, LITTLE = 1.10, 0.80
# The kinds of a `slower_because` text ("<kind>: <text>"): why we are slower than the opponent.
SLOWER_KINDS = ("more work", "more accurate", "more robust")
SHORT = 140
NOT_PLANNED = "not simulated: not measured at"
# The names of the core models of llvm-mca as the legend shows them.
CPU_NAMES = {"skylake": "Skylake", "znver2": "Zen 2", "znver3": "Zen 3", "znver4": "Zen 4",
             "alderlake": "Alder Lake", "sapphirerapids": "Sapphire Rapids",
             "cortex-a72": "Cortex-A72", "cortex-a76": "Cortex-A76"}
# Build levels as the references name them in `compared_with`.
BUILD_LEVELS = {"sse2": {"sse2"}, "sse4.2": {"sse4.2", "sse42", "sse4"}, "avx2": {"avx2"},
                "avx2-runtime": {"avx2"}, "avx512": {"avx512"}, "neon": {"neon", "neon64"},
                "simd128": {"simd128"}, "scalar-a72": {"scalar-a72"}}


def family(kernel):
    """The family chip of a kernel name: `blocks` for blocks, else the longest known prefix."""
    if kernel.endswith("_block"):
        return "blocks"
    m = [p for p in PREFIXES if kernel == p or kernel.startswith(p + "_")]
    return max(m, key=len) if m else kernel.split("_")[0]


def ours_of(level_entries, name):
    """Our figures of an entry on one level: (reference, counter) cycles, None without numbers."""
    v = level_entries.get(name)
    if not v:
        return None
    if "reference_model" not in v:
        return None
    return (v["reference_model"]["ours"]["cycles_per_sample"], v["counter_model"]["ours"]["cycles_per_sample"])


def second_opponents(levels):
    """{entry: base} for the entries `<base>_<suffix>` that are the code of `base` measured against
    a second opponent: the suffix is not `scalar`, and ours is the same as the base's on every
    level where both have numbers (at least one). `levels` is [entries]."""
    names = set()
    for ents in levels:
        names |= set(ents)
    out = {}
    for name in sorted(names):
        if name.endswith(SCALAR):
            continue
        parts = name.split("_")
        for i in range(len(parts) - 1, 0, -1):
            base = "_".join(parts[:i])
            if base not in names:
                continue
            common, same = 0, True
            for ents in levels:
                a, b = ours_of(ents, name), ours_of(ents, base)
                if a is None or b is None:
                    continue
                common += 1
                same &= all(abs(x - y) <= 1e-9 * max(1.0, abs(y)) for x, y in zip(a, b))
            if common and same:
                out[name] = out.get(base, base)
                break
    return out


def kernel_of(name, second):
    """The kernel of an entry (the base of a second opponent, without `_scalar`) and whether it
    is a scalar."""
    fb = name.endswith(SCALAR)
    simd = name[: -len(SCALAR)] if fb else name
    return second.get(simd, simd), fb


def cut(text, n=SHORT):
    """The visible head of a long text: the first clause (up to `; ` or `. `) when it is short
    enough, else the text cut at a word boundary near `n` characters. Returns (head, rest)."""
    if len(text) <= n + 20:
        return text, ""
    for sep in ("; ", ". "):
        i = text.find(sep)
        if 30 <= i <= n + 40:
            return text[: i + 1], text[i + 1:]
    i = text.rfind(" ", 0, n)
    i = n if i < 40 else i
    return text[:i], text[i:]


def ratio_class(x, judged, justified):
    """The colour class of one ratio: g, y, r, lb (justifiably slower) or "" for unjudged rows."""
    if not judged or x is None:
        return ""
    if x <= 1.0:
        return "g"
    if x <= RELEASE:
        return "y"
    return "lb" if justified else "r"


def band_of(classes):
    """The worst class of a row's ratios, for the filter and the counts."""
    rank = ["", "g", "y", "lb", "r"]
    return max(classes, key=rank.index) if classes else ""


def snr_class(ours, opp, judged):
    """SNR colour of judged rows: r more than 1 dB below the opponent, g at least 3 dB above."""
    if not judged or ours is None or opp is None:
        return ""
    if opp - ours > 1:
        return "r"
    if ours - opp >= 3:
        return "g"
    return ""


BIT_EXACT = "bit-exact: output identical to the f64 reference, no error"


def db(x):
    """An SNR for the tooltip: `∞` for a bit-exact result (999 in the records), else dB."""
    return "–" if x is None else ("∞" if x >= EXACT else f"{x:.1f} dB")


def snr_delta(ours, opp):
    """The SNR difference: (text, sort value, tooltip). Bit-exact is infinite: `+∞` when only ours
    is bit-exact, `−∞` when only the opponent is, `0` when both are."""
    if ours is None or opp is None:
        return "–", None, "no SNR"
    if ours >= EXACT and opp >= EXACT:
        return "0", 0.0, f"both bit-exact ({BIT_EXACT})"
    if ours >= EXACT:
        return "+∞", "Infinity", f"SNR ours ∞ ({BIT_EXACT}) / opponent {db(opp)}"
    if opp >= EXACT:
        return "−∞", "-Infinity", f"SNR ours {db(ours)} / opponent ∞ ({BIT_EXACT})"
    d = round(ours - opp, 1)
    return ("0.0" if d == 0 else f"{d:+.1f}"), d, f"SNR ours {db(ours)} / opponent {db(opp)}"


def slower_because(e):
    """(kind, text) of the `slower_because` text of a limits entry, or None; a text without one of
    the kinds keeps its whole text under the label `slower because`."""
    v = e.get("slower_because")
    if not isinstance(v, str) or not v.strip():
        return None
    kind, sep, text = v.partition(": ")
    return (kind, text) if sep and kind in SLOWER_KINDS else ("slower because", v)


def reasons_of(limits, name, level):
    """The justification texts of an entry and level: the reason why we are slower first."""
    e = limits.get(name, {}).get(level, {})
    out = [slower_because(e)] if slower_because(e) else []
    return out + [(label, e[key]) for key, label in REASONS if isinstance(e.get(key), str) and e[key]]


def justified(limits, name, level):
    """Whether a ratio above 1.10 of the entry and level is slower for a stated reason: a
    `slower_because` text, an `accuracy_trade` or a `contract_trade` (D3050)."""
    e = limits.get(name, {}).get(level, {})
    return bool(slower_because(e)) or any(isinstance(e.get(k), str) and e[k] for k in ("accuracy_trade", "contract_trade"))


def unequal_of(limits, name, level):
    """The `unequal` text of the entry and level (D3690): why its judged comparison is not like
    with like; empty when it is."""
    v = limits.get(name, {}).get(level, {}).get("unequal")
    return v if isinstance(v, str) else ""


def is_own(kind, compared_with):
    n = compared_with.lower()
    return kind != LIBRARY or n.startswith("sdrk") or n.startswith("ours")


# VOLK: which protokernel runs at a level.

def volk_tables(repo):
    """{level: {function: (aligned, unaligned)}} and the dispatch names of VOLK, from the tables of
    `tools/xtask/src/bench.rs` (the pinned `volk_config` of each level, VOLK's default dispatch at
    `avx512`, only `generic` at `simd128`); empty when the file is missing."""
    path = os.path.join(repo, "tools", "xtask", "src", "bench.rs")
    if not os.path.exists(path):
        return {}, []
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    consts = {}
    for name, body in re.findall(r'const (VOLK_[A-Z0-9_]+): &str = "\\\n(.*?)";', src, re.S):
        consts[name] = {f: (a, u) for f, a, u in re.findall(r"^(\S+) (\S+) (\S+)$", body, re.M)}
    pins = dict(re.findall(r"Self::(\w+) => (VOLK_[A-Z0-9_]+),", src))
    m = re.search(r"VolkPin::Default => (VOLK_[A-Z0-9_]+),", src)
    default = m.group(1) if m else None
    m = re.search(r"pub const VOLK_FUNCTIONS: \[&str; \d+\] = \[(.*?)\];", src, re.S)
    functions = re.findall(r'"([^"]+)"', m.group(1)) if m else []
    out = {}
    for level, refs, pin in re.findall(r'level: "([^"]+)",.*?refs: "([^"]+)",\s*volk_pin: VolkPin::(\w+),', src, re.S):
        if pin == "Default" and refs == "wasm32":
            out[level] = {f: ("generic", "generic") for f in functions}
        else:
            out[level] = consts.get(pins.get(pin) if pin != "Default" else default, {})
    return out, functions


def volk_calls(compared_with, functions):
    """The VOLK dispatch calls named in `compared_with`: [(function, aligned, as written)]; an
    explicit protokernel (`_u_avx`, `_generic`) is no dispatch."""
    out = []
    for f in functions:
        for m in re.finditer(re.escape(f) + r"(\w*)", compared_with):
            if m.group(1) in ("", "_a", "_u"):
                out.append((f, m.group(1) != "_u", m.group(0)))
    return sorted(set(out))


def strip_parens(s):
    """`s` without its parenthesised remarks (a group after a space); a call such as `real(x)`
    stays."""
    out, depth, keep = "", 0, []
    for ch in s:
        if ch == "(":
            keep.append(bool(keep[-1]) if keep else out[-1:].isalnum())
            depth += 1
            if keep[-1]:
                out += ch
        elif ch == ")" and depth:
            depth -= 1
            if keep.pop():
                out += ch
        elif depth == 0 or keep[-1]:
            out += ch
    return re.sub(r"\s+([,;:])", r"\1", re.sub(r"\s+", " ", out)).strip()


def first_clause(s):
    """`s` up to the first `, `, `; ` or `: ` outside brackets."""
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([<":
            depth += 1
        elif ch in ")]>" and depth:
            depth -= 1
        elif depth == 0 and ch in ",;:" and s[i + 1:i + 2] == " ":
            return s[:i]
    return s


def build_level(compared_with, level):
    """The build level of the reference at `level` as its parentheses name it (`avx2`, `neon64`,
    `sse42`), or "": a token of another level (a note on `simd128` in the text of every level) is
    no build level of this one."""
    names = BUILD_LEVELS.get(level, set())
    for group in re.findall(r"\(([^()]*)\)", compared_with):
        for tok in re.split(r"[,\s]+", group):
            if tok in names:
                return tok
    return ""


def short_opponent(compared_with, level, volk, functions):
    """The opponent as the column shows it: the library and function, cut at the first `, `, `; `
    or `: ` outside parentheses, with the protokernel of every VOLK dispatch call at the level, or
    else the build level of the reference."""
    s = first_clause(strip_parens(compared_with)).strip()
    calls = volk_calls(compared_with, functions)
    table = volk.get(level, {})
    marked = False
    for f, aligned, written in calls:
        pk = table.get(f)
        if pk and written in s:
            s = s.replace(written, f"{written} ({pk[0] if aligned else pk[1]})", 1)
            marked = True
    if s.startswith("volk_"):
        s = "VOLK " + s
    if not marked:
        b = build_level(compared_with, level)
        if b and f"({b})" not in s:
            s += f" ({b})"
    if len(s) > 110:
        i = s.rfind(" ", 0, 100)
        s = s[: i if i > 40 else 100] + " …"
    return s


def rows_of(docs, limits, volk=({}, []), gains=None):
    """The rows of the page in the block order and the notes of the real gaps. `gains` is the gain
    of the vectorisation of the scalar rows by (level, entry) (`gains`)."""
    gains = gains or {}
    levels = []
    for d in docs.values():
        for level, lv in d.get("levels", {}).items():
            levels.append(lv.get("entries", {}))
    second = second_opponents(levels)
    trades = trades_of(limits)
    page, notes = page_rows(docs, limits)
    rows = []
    for r in page:
        rows.append(dict(level=r["level"], name=r["name"], status=r["status"], kind=r["kind"],
                         judged=r["judged"], accuracy_judged=r["accuracy_judged"], ours=r["ours"], opp=r["comparison"],
                         ratio=r["ratio"], compared_with=r["compared_with"], snr=r["snr"],
                         own_build=r["own_build"]))
    by_key = {(r["level"], r["name"]): r for r in rows}
    for r in rows:
        r["kernel"], r["scalar"] = kernel_of(r["name"], second)
        r["second"] = (r["name"][: -len(SCALAR)] if r["scalar"] else r["name"]) in second
        r["family"] = family(r["kernel"])
        r["trade"] = trades.get((r["name"], r["level"]), "")
        r["unequal"] = unequal_of(limits, r["name"], r["level"])
        r["own"] = is_own(r["kind"], r["compared_with"])
        if r["judged"] and r["own"]:
            raise TableError(f"`{r['name']}` at `{r['level']}` is `{r['status']}` against our own code")
        judged = r["judged"] and not r["own"]
        r["classes"] = [ratio_class(x, judged, justified(limits, r["name"], r["level"])) for x in r["ratio"]]
        r["band"] = band_of(r["classes"])
        # The SNR of an `info` entry whose accuracy is judged is coloured too (D3886).
        r["snr_class"] = snr_class(r["snr"][0], r["snr"][1], r["accuracy_judged"] and not r["own"])
        r["reasons"] = reasons_of(limits, r["name"], r["level"])
        r["opponent"] = short_opponent(r["compared_with"], r["level"], *volk)
        r["vs_scalar"], r["little"] = None, False
        r["gain"] = gains.get((r["level"], r["name"]))
    for r in rows:
        fb = None if r["scalar"] else by_key.get((r["level"], r["name"] + SCALAR))
        if fb is not None:
            r["vs_scalar"] = tuple(a / b for a, b in zip(r["ours"], fb["ours"]))
            if any(round(x, 2) > LITTLE for x in r["vs_scalar"]):
                r["little"] = fb["little"] = True
        # The SIMD row of the same level that a scalar row hangs under in the block view.
        r["child"] = r["scalar"] and (r["level"], r["name"][: -len(SCALAR)]) in by_key
    lv_index = {lvl: i for i, lvl in enumerate(LEVEL_ORDER)}
    rows.sort(key=lambda r: (r["kernel"], lv_index.get(r["level"], 99), r["level"], r["scalar"],
                             r["second"], r["name"]))
    real = [n for n in notes if not n[2].startswith(NOT_PLANNED)]
    planned = len(notes) - len(real)
    real.sort(key=lambda n: (lv_index.get(n[0], 99), n[1]))
    return rows, real, planned


def git(repo, *args):
    try:
        out = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def run_ids(docs):
    """The CI run ids that the method of the results files records (keys with `run` in the name)."""
    found = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if re.search(r"(^|_)run(_|s?$)", k.lower()) and isinstance(v, (str, int)) and str(v) not in found:
                    found.append(str(v))
                elif isinstance(v, dict):
                    walk(v)
    for d in docs.values():
        walk(d.get("method", {}))
        walk(d.get("metadata", {}))
    return found


def header_of(repo, docs):
    """The parts of the header line: the commit and what the results files record."""
    parts = []
    commit = git(repo, "rev-parse", "--short=10", "HEAD")
    if commit:
        date = git(repo, "log", "-1", "--format=%cs")
        dirty = git(repo, "status", "--porcelain", "--", "benches/results", "benches/limits.json")
        parts.append(f"Commit <code>{esc(commit)}</code>" + (f" of {esc(date)}" if date else "")
                     + (" with local changes to the results" if dirty else ""))
    runs = run_ids(docs)
    if runs:
        parts.append("CI runs " + ", ".join(esc(r) for r in runs))
    mca = sorted({d.get("tools", {}).get("llvm-mca", "") for d in docs.values()} - {""})
    if mca:
        parts.append("llvm-mca: " + esc("; ".join(mca)))
    rustc = sorted({d.get("tools", {}).get("rustc", "") for d in docs.values()} - {""})
    if rustc:
        parts.append(esc("; ".join(rustc)))
    wasmtime = sorted({d.get("tools", {}).get("wasmtime", "") for d in docs.values()} - {""})
    if wasmtime:
        parts.append("simd128: " + esc("; ".join(wasmtime)) + " (Cranelift)")
    return " · ".join(parts)


def esc(s):
    return html.escape(str(s), quote=True)


def pair(values):
    return " / ".join(f"{x:.2f}" for x in values)


def ratio_text(x):
    return f"{x:.3f}"


def clip(text):
    """A cell text that shows its head and opens to the full text on a click."""
    head, rest = cut(text)
    if not rest:
        return f'<span class="h">{esc(head)}</span>'
    return f'<span class="h">{esc(head)}</span><span class="m">…</span><span class="t">{esc(rest)}</span>'


def cpus(level, models):
    m = models.get(level)
    return " / ".join(CPU_NAMES.get(x, x) for x in m) if m else "no CPU model"


def row_html(r, models):
    marks = [f'<span class="st">{esc(r["status"])}</span>']
    if r["trade"]:
        marks.append(f'<span class="st tr">{esc(r["trade"])}</span>')
    if r["unequal"]:
        marks.append(f'<span class="st uq" title="{esc(r["unequal"])}">unequal</span>')
    label = (f'↳ scalar<span class="lv"> ({esc(r["level"])})</span>' if r["scalar"] and r["level"] != PROXY
             else esc(r["level"]))
    level_title = f'entry {r["name"]} at {r["level"]}: {cpus(r["level"], models)}'
    ratios = " / ".join(f'<span class="v{" t-" + c if c else ""}">{ratio_text(x)}</span>'
                        for x, c in zip(r["ratio"], r["classes"]))
    info = ""
    if r["vs_scalar"]:
        info = "SIMD / own scalar " + " / ".join(f"{x:.2f}" for x in r["vs_scalar"]) + " (information)"
    elif r["own_build"]:
        info = "ours / own avx2 build " + " / ".join(f"{x:.2f}" for x in r["own_build"]) + " (information)"
    info_attr = f' title="{esc(info)}"' if info else ""
    dtext, dval, snr_title = snr_delta(*r["snr"])
    if r["gain"]:
        gain = (f'<td class="n c-gain" data-v="{min(r["gain"])!r}" title="{esc(gain_title(r["level"]))}">'
                f'{pair(r["gain"])}</td>')
    else:
        gain = '<td class="n c-gain" data-v="">–</td>'
    opp = ('<span class="st own">own (information)</span> ' if r["own"] else "") + esc(r["opponent"])
    why = "".join(f'<div class="why"><b>{esc(label_)}:</b> {clip(text)}</div>'
                  for label_, text in r["reasons"])
    attrs = {"data-level": r["level"], "data-variant": "scalar" if r["scalar"] else "simd",
             "data-status": r["status"], "data-trade": r["trade"], "data-band": r["band"],
             "data-unequal": "1" if r["unequal"] else "0",
             "data-family": r["family"], "data-entry": r["name"], "data-kernel": r["kernel"],
             "data-judged": "1" if r["judged"] and not r["own"] else "0",
             "data-little": "1" if r["little"] else "0"}
    cls = "row" + (" child" if r["child"] else "") + (" fb" if r["scalar"] else "")
    a = " ".join(f'{k}="{esc(v)}"' for k, v in attrs.items())
    cells = [
        f'<td class="l c-level" title="{esc(level_title)}"><span class="kn">{esc(r["kernel"])} </span>{label}</td>',
        f'<td class="l c-status">{" ".join(marks)}</td>',
        f'<td class="n c-ours" data-v="{r["ours"][0]!r}">{pair(r["ours"])}</td>',
        f'<td class="n c-opp" data-v="{r["opp"][0]!r}">{pair(r["opp"])}</td>',
        f'<td class="n c-ratio{" " + r["band"] if r["band"] else ""}" data-v="{max(r["ratio"])!r}"{info_attr}>{ratios}</td>',
        f'<td class="n c-delta{" " + r["snr_class"] if r["snr_class"] else ""}" data-v="{"" if dval is None else dval if isinstance(dval, str) else repr(dval)}" title="{esc(snr_title)}">{dtext}</td>',
        gain,
        f'<td class="l c-opponent" title="{esc(r["compared_with"])}">{opp}</td>',
        f'<td class="l c-why x">{why}</td>',
    ]
    return f'<tr class="{cls}" {a}>' + "".join(cells) + "</tr>"


def gain_title(level):
    """The tooltip of a gain cell."""
    return (f"cycles of the scalar code with LLVM's vectorizers off / on at {level} "
            f"(the record of {level}-novec), reference / counter model")


def models_of(docs):
    out = {}
    for d in docs.values():
        for level, lv in d.get("levels", {}).items():
            out[level] = (lv["reference_model"], lv["counter_model"])
    return out


def body_html(rows, models):
    out, kernel = [], None
    for r in rows:
        if r["kernel"] != kernel:
            kernel = r["kernel"]
            out.append(f'<tr class="kh" data-kernel="{esc(kernel)}"><th colspan="9" class="l">'
                       f'<code>{esc(kernel)}</code></th></tr>')
        out.append(row_html(r, models))
    return "\n".join(out)


def legend_cpus(models):
    seen, parts = {}, []
    for level in LEVEL_ORDER:
        if level in models:
            seen.setdefault(cpus(level, models), []).append(level)
    for text, lvls in seen.items():
        parts.append(f'<span><code>{" / ".join(esc(x) for x in lvls)}</code>: {esc(text)}</span>')
    return "".join(parts)


def page(repo):
    results = os.path.join(repo, "benches", "results", "cycles")
    docs = load(results)
    with open(os.path.join(repo, "benches", "limits.json")) as fh:
        limits = json.load(fh)
    rows, notes, planned = rows_of(docs, limits, volk_tables(repo), gains(results))
    models = models_of(docs)
    levels = [lvl for lvl in LEVEL_ORDER if any(r["level"] == lvl for r in rows)]
    levels += sorted({r["level"] for r in rows} - set(levels))
    fams = sorted({r["family"] for r in rows})
    note_html = "\n".join(f'<li data-level="{esc(lvl)}"><code>{esc(lvl)}</code> <code>{esc(n)}</code>: {esc(t)}</li>'
                          for lvl, n, t in notes) or "<li>none</li>"
    js = json.dumps({"levels": levels, "families": fams,
                     "cpus": {k: [CPU_NAMES.get(x, x) for x in v] for k, v in models.items()}},
                    separators=(",", ":")).replace("</", "<\\/")
    out = TEMPLATE
    for key, value in {"@@HEADER@@": header_of(repo, docs), "@@LEGEND@@": legend_cpus(models),
                       "@@ROWS@@": body_html(rows, models), "@@NOTES@@": note_html,
                       "@@PLANNED@@": str(planned), "@@DATA@@": js}.items():
        out = out.replace(key, value)
    return out, rows, notes


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    repo, out = os.path.dirname(HERE), None
    while args:
        a = args.pop(0)
        if a == "--repo" and args:
            repo = args.pop(0)
        elif out is None and not a.startswith("--"):
            out = a
        else:
            sys.exit(f"unknown argument {a!r}; usage: cycles_page.py [--repo DIR] OUT.html")
    if out is None:
        sys.exit("usage: cycles_page.py [--repo DIR] OUT.html")
    try:
        text, rows, notes = page(repo)
    except TableError as e:
        sys.exit(f"cycles page: {e}")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    blue = sum(1 for r in rows if r["band"] == "lb")
    kernels = len({r["kernel"] for r in rows})
    print(f"{out}: {kernels} kernels, {len(rows)} rows, {len(notes)} gaps, {blue} light blue", file=sys.stderr)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SDRk kernel cycles</title>
<style>
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mut:#6b6b66;--line:#e3e2dd;--card:#fff;--head:#f1f0ec;--g:#d8f0dc;--gf:#1f6b2e;--y:#fbefc5;--yf:#7a5a00;--r:#f8d7d4;--rf:#9b1c13;--lb:#d6ecfb;--lbf:#0b4f7c;--acc:#2f5d8a}
@media (prefers-color-scheme:dark){:root{--bg:#171716;--fg:#ecebe6;--mut:#a3a29c;--line:#34332f;--card:#1f1f1d;--head:#2a2a27;--g:#1d3a24;--gf:#9fe0ad;--y:#3d3315;--yf:#f1d27a;--r:#45201d;--rf:#f4a59d;--lb:#15344a;--lbf:#9fd4f7;--acc:#8fb8e0}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header,main,footer{padding:10px 16px}
h1{font-size:22px;margin:4px 0}
h2{font-size:15px;margin:18px 0 6px}
.meta,.explain{color:var(--mut);font-size:13px}
.explain{max-width:1400px;margin:6px 0}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end;margin:10px 0}
.controls label{display:flex;flex-direction:column;font-size:12px;color:var(--mut);gap:3px}
.controls label.cb{flex-direction:row;align-items:center;gap:6px;font-size:13px;color:var(--fg)}
select,input,button{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
button{cursor:pointer}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{border-radius:999px;padding:3px 10px;font-size:12px}
.chip[aria-pressed=true]{background:var(--acc);border-color:var(--acc);color:#fff}
.summary{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 12px;min-width:110px}
.tile b{display:block;font-size:19px;font-variant-numeric:tabular-nums}
.tile span{font-size:12px;color:var(--mut)}
.wrap{overflow:auto;max-height:calc(100vh - 30px);border:1px solid var(--line);border-radius:8px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:3px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;vertical-align:top}
thead th{position:sticky;top:0;z-index:2;background:var(--card);font-size:12px;color:var(--mut);font-weight:600;cursor:pointer;user-select:none;box-shadow:0 1px 0 var(--line)}
th.l,td.l{text-align:left}
tr.kh th{background:var(--head);font-size:13.5px;padding-top:6px;color:var(--fg);font-weight:600}
td.n{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
tr.fb td.c-level{padding-left:22px;color:var(--mut)}
tr.child .lv{display:none}
.kn{display:none}
.flat .kn{display:inline;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.flat tr.child .lv{display:inline}
.flat tr.kh{display:none}
td.c-opponent{white-space:normal;min-width:200px;max-width:28vw;font-size:12.5px}
td.x{white-space:normal;font-size:12px;color:var(--mut);cursor:pointer;min-width:240px;max-width:40vw}
td.x .t{display:none}td.x.open .t{display:inline}td.x.open .m{display:none}
.m{color:var(--acc)}
.why+.why{margin-top:3px}
.why b{color:var(--fg);font-weight:600}
th .sub{font-weight:400;font-size:11px}
.g{background:var(--g);color:var(--gf)}.y{background:var(--y);color:var(--yf)}.r{background:var(--r);color:var(--rf)}.lb{background:var(--lb);color:var(--lbf)}
.t-g{color:var(--gf)}.t-y{color:var(--yf)}.t-r{color:var(--rf)}.t-lb{color:var(--lbf)}
td.n .v{font-weight:600}
.st{font-size:11px;border:1px solid var(--line);border-radius:4px;padding:0 5px;color:var(--mut)}
.st.tr{border-color:var(--acc);color:var(--acc)}
.st.vd{border-color:var(--rf);color:var(--rf)}
.st.uq{border-color:var(--yf);color:var(--yf);cursor:help}
.legend{display:flex;gap:14px;font-size:12px;color:var(--mut);align-items:center;flex-wrap:wrap;margin:4px 0}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-2px;margin-right:4px;border:1px solid var(--line)}
footer{color:var(--mut);font-size:12px}
</style>
</head>
<body>
<header>
<h1>SDRk kernel cycles</h1>
<div class="meta">@@HEADER@@</div>
<p class="explain">Simulated cycles per sample of our entry and of its opponent (llvm-mca whole-loop on the execution counts of the counted calls). A cell <code>a / b</code> holds the two CPU models of the level, reference model / counter-model; ours and the opponent run on the same models. The ratio is ours / opponent, the SNR Δ ours minus the opponent in dB against the f64 reference (both values in the tooltip; <code>+∞</code> when only ours is bit-exact, <code>−∞</code> when only the opponent is, <code>0</code> when both are). The status is the entry of <code>benches/limits.json</code>: <code>release</code> at most 1.10 times the opponent on both models, <code>dev</code> at most 1.50, <code>info</code> not judged (every scalar row at a SIMD level, D3409: x86-64, AArch64 and wasm32 always run a SIMD path, so the scalar there is the gate of the SIMD paths, D321; and every scalar row on the microcontroller proxy <code>scalar-a72</code>, AArch64 without the vectorizers on Cortex-A72 / Cortex-A76 against its opponents built as plain scalar C, whose speed is measured and reported, not judged, D3881, except the code that runs at every level, the kernels without a SIMD path at any level, D3882, while its accuracy against a foreign opponent stays judged, its SNR Δ coloured, with its accuracy waiver or trade, D3886); an <span class="st tr">accuracy trade</span> (at least 3 dB more accurate than a library below 100 dB, D2760) or a <span class="st tr">contract trade</span> (the library provably does less work, D3000) keeps <code>release</code> up to 1.20. A comparison with our own code is marked <span class="st own">own (information)</span> and decides no status (D2767). Where a level has no SIMD opponent, the best available foreign one judges the SIMD entry even if it is scalar or portable C, and the status is marked <span class="st uq">unequal</span>, its reason in the tooltip (D3690). A SIMD entry whose measured comparison is our own scalar is shown and judged against the foreign opponent of its scalar entry at the level, with the figures of the scalar row (the same opponent on the same workload, D3720). The tooltip of the ratio of a SIMD row gives it against our own scalar of the level (information). The vectorisation gain of a scalar row at <code>avx2</code> and <code>neon</code> is its cycles with LLVM's vectorizers off divided by those with them on (D3404; below 1 the vectorised code is slower). Click a justification for its full text.</p>
<div class="legend"><span>CPUs:</span>@@LEGEND@@</div>
<div class="legend"><span>Ratio, judged rows only (<code>release</code>, <code>dev</code> against a library):</span><span><i class="g"></i>&le; 1.00</span><span><i class="y"></i>&le; 1.10</span><span><i class="lb"></i>light blue = slower for a stated reason (more work, more accurate, more robust, or a trade; D3050)</span><span><i class="r"></i>red = slower without such a reason (a waiver: not yet optimised or the attempts failed)</span><span>SNR Δ (judged rows and the rows whose accuracy is judged): <i class="r"></i>more than 1 dB below, <i class="g"></i>at least 3 dB above</span><span>A coloured cell has the colour of its worse number (red &gt; light blue &gt; yellow &gt; green); each number keeps its own colour as its text colour.</span><span>∞ = bit-exact: the output is bit-identical to the f64 reference, so the SNR is infinite.</span></div>
</header>
<main>
<div class="controls">
<label>Level<select id="level"></select></label>
<label>Variant<select id="variant"><option value="">all</option><option value="simd">SIMD entry</option><option value="scalar">scalar</option></select></label>
<label>Status<select id="status"><option value="">all</option><option>release</option><option>dev</option><option>info</option><option value="t:accuracy trade">accuracy trade</option><option value="t:contract trade">contract trade</option><option value="u:1">unequal</option></select></label>
<label>Ratio (judged rows)<select id="band"><option value="">all</option><option value="g">&le; 1.00 on every model</option><option value="y">worst in (1.00, 1.10]</option><option value="lb">justifiably slower</option><option value="r">above 1.10, not justified</option></select></label>
<label>Name<input id="q" type="search" placeholder="kernel or entry"></label>
<label class="cb"><input id="little" type="checkbox">SIMD brings little (&gt; 0.80 of its scalar)</label>
<button id="blocks" type="button">Block view</button>
</div>
<div class="chips" id="fams" aria-label="Family"></div>
<div class="summary" id="summary"></div>
<div class="wrap"><table id="t">
<thead><tr>
<th class="l" data-c="0">Level</th>
<th class="l" data-c="1">Status</th>
<th data-c="2" data-num="1">Cycles ours<br><span class="sub cpus">a / b: the CPUs of the level</span></th>
<th data-c="3" data-num="1">Cycles opponent (same CPUs)<br><span class="sub cpus">a / b: the CPUs of the level</span></th>
<th data-c="4" data-num="1">Ratio<br><span class="sub">ours / opponent</span></th>
<th data-c="5" data-num="1">SNR Δ (dB)<br><span class="sub">ours − opponent</span></th>
<th data-c="6" data-num="1">Vectorisation gain<br><span class="sub">scalar: vectorizers off / on</span></th>
<th class="l" data-c="7">Opponent</th>
<th class="l" data-c="8">Justification</th>
</tr></thead>
<tbody>
@@ROWS@@
</tbody></table></div>
<h2>Entries without numbers</h2>
<p class="explain">Entries with no result at a level where the measurement plan measures them. @@PLANNED@@ entries that the plan does not measure at a level (such as the scalars at <code>avx2-runtime</code>) are not listed.</p>
<ul id="notes" class="explain">
@@NOTES@@
</ul>
</main>
<footer>Generated by <code>python3 -I benches/cycles_page.py</code> from <code>benches/results</code> and <code>benches/limits.json</code> of the commit above; checked by <code>benches/verify_cycles_page.py</code>. Cycles are simulated, never wall-clock timings.</footer>
<script>
const D=@@DATA@@;
const el=id=>document.getElementById(id);
const table=el("t"),body=table.tBodies[0];
const all=Array.from(body.rows),data=all.filter(r=>r.classList.contains("row"));
const S={level:"",variant:"",status:"",band:"",q:"",little:false,fams:new Set(),sort:null,dir:1};
function init(){
  const ls=el("level");
  ls.innerHTML='<option value="">all levels</option>'+D.levels.map(l=>`<option>${l}</option>`).join("");
  let saved=null;try{saved=localStorage.getItem("sdrk-cycles-level")}catch(e){}
  if(saved&&D.levels.includes(saved)){S.level=saved;ls.value=saved}
  ls.onchange=()=>{S.level=ls.value;try{localStorage.setItem("sdrk-cycles-level",S.level)}catch(e){}render()};
  for(const k of ["variant","status","band"])el(k).onchange=e=>{S[k]=e.target.value;render()};
  el("q").oninput=e=>{S.q=e.target.value.trim().toLowerCase();render()};
  el("little").onchange=e=>{S.little=e.target.checked;render()};
  el("blocks").onclick=()=>{S.sort=null;render()};
  const fs=el("fams");
  fs.innerHTML=["all"].concat(D.families).map(f=>`<button class="chip" data-f="${f}" aria-pressed="${f==="all"}">${f}</button>`).join("");
  fs.onclick=e=>{const b=e.target.closest("button");if(!b)return;const f=b.dataset.f;
    if(f==="all")S.fams.clear();else{S.fams.has(f)?S.fams.delete(f):S.fams.add(f)}
    fs.querySelectorAll("button").forEach(x=>x.setAttribute("aria-pressed",x.dataset.f==="all"?S.fams.size===0:S.fams.has(x.dataset.f)));render()};
  table.tHead.onclick=e=>{const th=e.target.closest("th");if(!th)return;const c=+th.dataset.c;
    if(S.sort===c)S.dir=-S.dir;else{S.sort=c;S.dir=1}render()};
  body.onclick=e=>{const td=e.target.closest("td.x");if(td)td.classList.toggle("open")};
  render();
}
function keep(r){const d=r.dataset;
  return (!S.level||d.level===S.level)&&(!S.variant||d.variant===S.variant)&&
    (!S.status||(S.status.startsWith("t:")?d.trade===S.status.slice(2):S.status.startsWith("u:")?d.unequal===S.status.slice(2):d.status===S.status))&&
    (!S.band||d.band===S.band)&&(!S.little||d.little==="1")&&(S.fams.size===0||S.fams.has(d.family))&&
    (!S.q||d.kernel.includes(S.q)||d.entry.includes(S.q))}
function render(){
  const c=S.level&&D.cpus[S.level];
  document.querySelectorAll(".cpus").forEach(x=>x.textContent=c?c.join(" / "):"a / b: the CPUs of the level");
  table.tHead.querySelectorAll("th").forEach(th=>{th.querySelector(".arrow")?.remove();
    if(S.sort===+th.dataset.c)th.insertAdjacentHTML("beforeend",`<span class="arrow"> ${S.dir>0?"▲":"▼"}</span>`)});
  const shown=data.filter(keep),vis=new Set(shown),kern=new Set(shown.map(r=>r.dataset.kernel));
  table.classList.toggle("flat",S.sort!==null);
  let order=all;
  if(S.sort!==null){const i=S.sort,num=table.tHead.querySelector(`th[data-c="${i}"]`).dataset.num;
    const v=t=>t.dataset.v??t.textContent.trim();
    order=shown.slice().sort((a,b)=>{let x=v(a.cells[i]),y=v(b.cells[i]);
      if(x==="")return 1;if(y==="")return -1;if(num){x=+x;y=+y}return (x<y?-1:x>y?1:0)*S.dir})}
  all.forEach(r=>{r.hidden=r.classList.contains("kh")?(S.sort!==null||!kern.has(r.dataset.kernel)):!vis.has(r)});
  order.forEach(r=>body.appendChild(r));
  const judged=shown.filter(r=>r.dataset.judged==="1"),n=k=>judged.filter(r=>r.dataset.band===k).length;
  el("summary").innerHTML=[[kern.size,"kernels shown"],[shown.length,"rows shown"],[judged.length,"judged (release, dev)"],[n("g"),"at ≤ 1.00"],[n("y"),"in (1.00, 1.10]"],[n("lb"),"justifiably slower"],[n("r"),"above 1.10"],
    [shown.filter(r=>r.dataset.trade==="accuracy trade").length,"accuracy trades"],[shown.filter(r=>r.dataset.trade==="contract trade").length,"contract trades"],[judged.filter(r=>r.dataset.unequal==="1").length,"unequal"]]
    .map(([v,t])=>`<div class="tile"><b>${v}</b><span>${t}</span></div>`).join("");
  document.querySelectorAll("#notes li[data-level]").forEach(li=>{li.hidden=!!S.level&&li.dataset.level!==S.level});
}
init();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
