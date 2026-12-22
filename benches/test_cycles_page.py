"""Tests of benches/cycles_page.py and benches/verify_cycles_page.py: python3 -I benches/test_cycles_page.py"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cycles_page as cp  # noqa: E402
import verify_cycles_page as vp  # noqa: E402


def model(cpu, ours, other):
    return {"cpu": cpu, "ours": {"cycles_per_sample": ours}, "comparison": {"cycles_per_sample": other},
            "ratio": ours / other}


def record(ours, other, comparison="lib 1.0 kernel", snr=(120.04, 999.0), kind="library"):
    """A cycle record; `ours` and `other` are (reference, counter) or one number for both."""
    o = ours if isinstance(ours, tuple) else (ours, ours)
    c = other if isinstance(other, tuple) else (other, other)
    return {"compared_with": comparison, "comparison_kind": kind, "samples": 4096,
            "snr_db": {"ours": snr[0], "comparison": snr[1]},
            "reference_model": model("znver3", o[0], c[0]), "counter_model": model("alderlake", o[1], c[1])}


def level(entries):
    return {"reference_model": "znver3", "counter_model": "alderlake", "cycle_mode": "whole-loop",
            "block_counts": "callgrind", "entries": entries}


def fixture():
    """The cycle results of x86-64 and wasm32 and the limits of a small repository."""
    avx2 = {
        "mag": record(1.0, 2.0, "volk_32fc_magnitude_32f"),        # green
        "mag_scalar": record(2.1, 2.0),                          # yellow
        "mag_sq": record(1.15, 1.0, snr=(60.0, 50.0)),             # trade: light blue
        "mag_sq_scalar": record(1.15, 1.0),                      # no trade: red
        "scale": record(1.25, 1.0, snr=(60.0, 50.0)),              # trade above 1.20: still light blue
        "rotate": record(1.3, 1.0),                                # slower_because: light blue
        "add": record(1.2, 1.0),                                   # no text: red
        "scale_scalar": record(1.3, 1.0),                        # info: no colour
        "dot": record(1.0, 1.0, "sdrk scalar", kind="own_scalar"),
        "mod_block": record(4.0, 8.0, "GNU Radio mod"),
        "mod_block_liquid": record(4.0, 5.0, "liquid-dsp 1.8.3 mod"),
        "mul": {"note": "not simulated: the run failed"},
    }
    runtime = {"mag": {**record(1.1, 1.0), "comparison_kind": "own_build", "compared_with": "ours at avx2"},
               "mod_block": {**record(4.0, 4.0), "comparison_kind": "own_build", "compared_with": "ours at avx2"},
               "mag_scalar": {"note": "not simulated: not measured at the level avx2-runtime"}}
    sse2 = {"mag": record(1.0, 1.0), "mod_block": record(3.0, 1.0, "GNU Radio mod"),
            "mod_block_liquid": record(3.0, 6.0, "liquid-dsp 1.8.3 mod")}
    # The gain of the vectorisation (O6b, D3404): the scalar with the vectorizers off against itself
    # with them; no rows of their own.
    novec = {"mag_scalar": {**record((8.82, 6.615), (2.1, 2.1)), "comparison_kind": "own_build",
                            "compared_with": "ours at avx2"}}
    cycles = {"platform": "x86_64", "method": {"run_id": "123"}, "tools": {"llvm-mca": "LLVM 23.1.1 test"},
              "levels": {"sse2": level(sse2), "avx2": level(avx2), "avx2-runtime": level(runtime),
                         "avx2-novec": level(novec)}}
    wasm = {"platform": "wasm32", "tools": {"llvm-mca": "LLVM 23.1.1 test", "wasmtime": "wasmtime 50.0.1 (test)"},
            "levels": {"simd128": level({"mag": record(3.0, 2.5, "VOLK 3.3.0 generic", snr=(999.0, 999.0))})}}
    limits = {"_limits": {"release": 1.1, "dev": 1.5}}
    for lvl, ents in (("sse2", sse2), ("avx2", avx2), ("avx2-runtime", runtime)):
        for n, v in ents.items():
            own = v.get("comparison_kind", "library") != "library"
            limits.setdefault(n, {})[lvl] = {"status": "info" if own else "release"}
    limits["mag_sq"]["avx2"] = {"status": "release", "accuracy_trade": "SNR 60 dB against 50 dB; at 1.15 of its cycles"}
    limits["mag_sq_scalar"]["avx2"] = {"status": "dev", "waiver": "1.15 of the library; open item I1-1 " + "w " * 150}
    limits["scale"]["avx2"] = {"status": "dev", "contract_trade": "less work: x; gain: 1; attempts: y"}
    limits["scale_scalar"]["avx2"] = {"status": "info", "info_reason": "reference does different work " + "w " * 150}
    limits["mag"]["avx2-runtime"] = {"status": "info"}
    limits["rotate"]["avx2"] = {"status": "dev", "slower_because": "more robust: a NaN rule that the library lacks",
                                "waiver": "open item I1-3"}
    limits["add"]["avx2"] = {"status": "dev"}
    # No SIMD opponent at the level: VOLK's generic build judges, marked `unequal` (D3690).
    limits["mag"]["simd128"] = {"status": "dev", "waiver": "open item I1-2",
                                "unequal": "VOLK's wasm32 build is portable C"}
    return cycles, wasm, limits


# The VOLK tables of tools/xtask/src/bench.rs in the form of the real file.
BENCH_RS = r'''
        level: "avx2",
        refs: "x86_64",
        volk_pin: VolkPin::Avx2,
        level: "simd128",
        refs: "wasm32",
        volk_pin: VolkPin::Default,
            Self::Avx2 => VOLK_AVX2_CONFIG,
        VolkPin::Default => VOLK_AVX512_DISPATCH,
const VOLK_AVX2_CONFIG: &str = "\
volk_32fc_magnitude_32f a_avx2 u_avx2
";
pub const VOLK_AVX512_DISPATCH: &str = "\
volk_32fc_magnitude_32f a_avx512f u_avx512f
";
pub const VOLK_FUNCTIONS: [&str; 1] = [
    "volk_32fc_magnitude_32f",
];
'''


def write_repo(root, cycles, wasm, limits):
    """`wasm` is the cycle results document of wasm32 (`simd128`)."""
    os.makedirs(os.path.join(root, "benches", "results", "cycles"), exist_ok=True)
    os.makedirs(os.path.join(root, "tools", "xtask", "src"), exist_ok=True)
    with open(os.path.join(root, "tools", "xtask", "src", "bench.rs"), "w") as fh:
        fh.write(BENCH_RS)
    with open(os.path.join(root, "benches", "results", "cycles", "x86_64.json"), "w") as fh:
        json.dump(cycles, fh)
    with open(os.path.join(root, "benches", "results", "cycles", "wasm32.json"), "w") as fh:
        json.dump(wasm, fh)
    # The proxy `scalar-a72` (aarch64): the scalar code against plain scalar C, its speed reported, not
    # judged (D3881; its accuracy judged with `"accuracy": "judged"`, D3886).
    proxy = {"platform": "aarch64", "tools": {"llvm-mca": "LLVM 23.1.1 test"},
             "levels": {"scalar-a72": dict(level({"mag_scalar": record(1.5, 1.6, "CMSIS-DSP 1.0 arm_cmplx_mag_f32")}),
                                           reference_model="cortex-a72", counter_model="cortex-a76")}}
    with open(os.path.join(root, "benches", "results", "cycles", "aarch64.json"), "w") as fh:
        json.dump(proxy, fh)
    limits = dict(limits, mag_scalar=dict(limits.get("mag_scalar", {}), **{"scalar-a72": {"status": "info", "info_reason": "the proxy reports the scalar code (D3881)"}}))
    with open(os.path.join(root, "benches", "limits.json"), "w") as fh:
        json.dump(limits, fh)


def verify(repo, page):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = vp.main(["--repo", repo, page])
    return code, out.getvalue()


class PageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = os.path.join(self.tmp.name, "repo")
        self.page = os.path.join(self.tmp.name, "page.html")
        self.cycles, self.wasm, self.limits = fixture()
        write_repo(self.repo, self.cycles, self.wasm, self.limits)
        with contextlib.redirect_stderr(io.StringIO()):
            cp.main(["--repo", self.repo, self.page])
        with open(self.page, encoding="utf-8") as fh:
            self.html = fh.read()

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self):
        return {(r["level"], r["name"]): r for r in cp.rows_of(
            {"x86_64": self.cycles, "wasm32": self.wasm}, self.limits, cp.volk_tables(self.repo))[0]}

    def tr(self, level, entry):
        m = re.search(rf'<tr class="[^"]*" data-level="{re.escape(level)}"[^>]*data-entry="{re.escape(entry)}"[^>]*>.*?</tr>',
                      self.html)
        self.assertIsNotNone(m, (level, entry))
        return m.group(0)

    def cells(self, level, entry):
        return re.findall(r"<td[^>]*>(.*?)</td>", self.tr(level, entry))

    def test_the_checker_accepts_the_generated_page(self):
        code, out = verify(self.repo, self.page)
        self.assertEqual(code, 0, out)
        self.assertIn("differences: 0", out)

    def test_the_page_is_self_contained(self):
        self.assertNotRegex(self.html, r"<link|<script src|src=|@import|url\(")
        header = self.html.split("<header>")[1].split("</header>")[0]
        self.assertNotIn("unknown", header)
        self.assertIn("CI runs 123 · llvm-mca: LLVM 23.1.1 test · simd128: wasmtime 50.0.1 (test) (Cranelift)", header)
        self.assertIn("<code>sse2 / avx2 / avx2-runtime / simd128</code>: Zen 3 / Alder Lake", header)

    def test_the_proxy_is_a_level_of_its_own_before_sse2(self):
        # The scalar code is reported on the proxy `scalar-a72`: its row has no arrow and leads the
        # block (D3671); at the SIMD levels the scalar rows stay indented under their level.
        c = self.cells("scalar-a72", "mag_scalar")
        self.assertEqual(c[0], '<span class="kn">mag </span>scalar-a72')
        block = self.html[self.html.index('data-kernel="mag"'):]
        self.assertLess(block.index('data-level="scalar-a72"'), block.index('data-level="sse2"'))
        self.assertNotIn("child", self.tr("scalar-a72", "mag_scalar").split(">")[0])
        code, out = self.broken('<span class="kn">mag </span>scalar-a72', '<span class="kn">mag </span>↳ scalar<span class="lv"> (scalar-a72)</span>')
        self.assertEqual(code, 1)
        self.assertIn("page scalar-a72 mag_scalar: level", out)

    def test_the_snr_of_a_proxy_row_whose_accuracy_is_judged_is_coloured(self):
        # D3886: the speed of a scalar row on the proxy is reported, its accuracy stays judged:
        # `"accuracy": "judged"` colours its SNR delta (ours 120.0 dB against an exact opponent).
        delta = lambda: re.search(r'<td class="n c-delta([^"]*)"', self.tr("scalar-a72", "mag_scalar")).group(1)
        self.assertEqual(delta(), "")
        with open(os.path.join(self.repo, "benches", "limits.json")) as fh:
            limits = json.load(fh)
        limits["mag_scalar"]["scalar-a72"]["accuracy"] = "judged"
        with open(os.path.join(self.repo, "benches", "limits.json"), "w") as fh:
            json.dump(limits, fh)
        with contextlib.redirect_stderr(io.StringIO()):
            cp.main(["--repo", self.repo, self.page])
        with open(self.page, encoding="utf-8") as fh:
            self.html = fh.read()
        self.assertEqual(delta(), " r")
        self.assertIn('<span class="st">info</span>', self.tr("scalar-a72", "mag_scalar"))
        self.assertNotIn("t-r", self.tr("scalar-a72", "mag_scalar"))  # the ratio stays uncoloured
        code, out = verify(self.repo, self.page)
        self.assertEqual(code, 0, out)
        old = self.tr("scalar-a72", "mag_scalar")
        code, out = self.broken(old, old.replace('<td class="n c-delta r"', '<td class="n c-delta"'))
        self.assertEqual(code, 1)
        self.assertIn("page scalar-a72 mag_scalar: SNR colour", out)

    def test_columns_of_a_row(self):
        c = self.cells("avx2", "mag_scalar")
        self.assertEqual(len(c), 9)
        self.assertEqual(c[0], '<span class="kn">mag </span>↳ scalar<span class="lv"> (avx2)</span>')
        self.assertEqual(c[1], '<span class="st">release</span>')
        self.assertEqual(c[2], "2.10 / 2.10")
        self.assertEqual(c[3], "2.00 / 2.00")
        self.assertEqual(c[4], '<span class="v t-y">1.050</span> / <span class="v t-y">1.050</span>')
        self.assertEqual(c[5], "−∞")
        self.assertEqual(c[6], "4.20 / 3.15")
        self.assertEqual(c[7], "lib 1.0 kernel")
        row = self.tr("avx2", "mag_scalar")
        self.assertIn('title="SNR ours 120.0 dB / opponent ∞ (bit-exact: output identical to the f64 reference, '
                      'no error)"', row)
        self.assertIn('<td class="n c-ratio y"', row)
        self.assertIn('<td class="n c-delta r" data-v="-Infinity"', row)
        self.assertIn('title="entry mag_scalar at avx2: Zen 3 / Alder Lake"', row)
        simd = self.cells("simd128", "mag")
        self.assertEqual(simd[2], "3.00 / 3.00")
        self.assertEqual(simd[1], '<span class="st">dev</span> <span class="st uq" '
                                  'title="VOLK&#x27;s wasm32 build is portable C">unequal</span>')
        self.assertEqual(simd[4], '<span class="v t-r">1.200</span> / <span class="v t-r">1.200</span>')
        self.assertIn('<td class="n c-delta" data-v="0.0" title="both bit-exact', self.tr("simd128", "mag"))
        self.assertEqual(simd[5], "0")
        self.assertIn('title="entry mag at simd128: Zen 3 / Alder Lake"', self.tr("simd128", "mag"))

    def test_the_opponent_names_the_volk_protokernel_of_the_level(self):
        self.assertIn(">VOLK volk_32fc_magnitude_32f (a_avx2)</td>", self.tr("avx2", "mag"))
        self.assertIn('title="volk_32fc_magnitude_32f"', self.tr("avx2", "mag"))
        self.assertEqual(cp.short_opponent(
            "KFR 7.2.0 kfr::iir, iir_state<float, 2> (avx2, -ffp-contract=off), two calls", "avx2", {}, []),
            "KFR 7.2.0 kfr::iir (avx2)")
        self.assertEqual(cp.short_opponent(
            "liquid-dsp 1.8.3 m (x), dot products (the portable loop at simd128)", "sse2", {}, []),
            "liquid-dsp 1.8.3 m")
        self.assertEqual(cp.short_opponent("KFR 7.2.0 real(c) (benches/refs/kfr-ops.cpp, avx512)", "avx512", {}, []),
                         "KFR 7.2.0 real(c) (avx512)")
        self.assertEqual(cp.short_opponent("CMSIS-DSP 1.18.0 arm_clip_f32 to [-1, 1], generic C (-O3, sse2)",
                                           "sse2", {}, []), "CMSIS-DSP 1.18.0 arm_clip_f32 to [-1, 1] (sse2)")

    def test_blocks_by_kernel_with_levels_in_order(self):
        body = self.html.split("<tbody>")[1].split("</tbody>")[0]
        heads = re.findall(r'<tr class="kh" data-kernel="([^"]+)">', body)
        self.assertEqual(heads, ["add", "dot", "mag", "mag_sq", "mod_block", "rotate", "scale"])
        mag = body.split('<tr class="kh" data-kernel="mag">')[1].split('<tr class="kh"')[0]
        order = re.findall(r'data-level="([^"]+)" data-variant="(\w+)"', mag)
        self.assertEqual(order, [("scalar-a72", "scalar"), ("sse2", "simd"), ("avx2", "simd"), ("avx2", "scalar"),
                                 ("avx2-runtime", "simd"), ("simd128", "simd")])
        self.assertIn('<tr class="row child fb"', self.tr("avx2", "mag_scalar"))

    def test_simd_against_its_scalar_is_information(self):
        r = self.rows()
        self.assertEqual(r[("avx2", "mag")]["vs_scalar"], (1.0 / 2.1, 1.0 / 2.1))
        self.assertIn('title="SIMD / own scalar 0.48 / 0.48 (information)"', self.tr("avx2", "mag"))
        self.assertIn('data-little="0"', self.tr("avx2", "mag"))
        self.assertIn('data-little="1"', self.tr("avx2", "mag_sq"))  # 1.15 / 1.15 of its scalar
        self.assertIn('data-little="1"', self.tr("avx2", "mag_sq_scalar"))
        self.assertIn('title="ours / own avx2 build 1.10 / 1.10 (information)"', self.tr("avx2-runtime", "mag"))

    def test_light_blue_only_under_a_trade_up_to_1_20(self):
        r = self.rows()
        self.assertEqual(r[("avx2", "mag_sq")]["classes"], ["lb", "lb"])
        self.assertEqual(r[("avx2", "mag_sq_scalar")]["classes"], ["r", "r"])  # a waiver is no reason
        self.assertEqual(r[("avx2", "scale")]["classes"], ["lb", "lb"])  # the caps decide the status only
        self.assertEqual(r[("avx2", "rotate")]["classes"], ["lb", "lb"])  # slower_because
        self.assertEqual(r[("avx2", "add")]["classes"], ["r", "r"])  # no reason
        self.assertEqual(r[("avx2", "scale_scalar")]["classes"], ["", ""])  # info
        self.assertEqual(r[("avx2", "dot")]["classes"], ["", ""])  # own code
        self.assertEqual(r[("avx2", "mag")]["classes"], ["g", "g"])
        self.assertEqual(cp.ratio_class(1.10, True, False), "y")
        self.assertEqual(cp.ratio_class(1.1001, True, True), "lb")
        self.assertEqual(cp.ratio_class(1.4, True, True), "lb")
        self.assertEqual(cp.ratio_class(1.4, True, False), "r")
        self.assertEqual(cp.ratio_class(1.15, False, True), "")
        self.assertIn('data-band="lb"', self.tr("avx2", "mag_sq"))

    def test_a_second_opponent_is_a_further_row_of_its_entry(self):
        r = self.rows()
        self.assertEqual(r[("avx2", "mod_block_liquid")]["kernel"], "mod_block")
        self.assertTrue(r[("avx2", "mod_block_liquid")]["second"])
        self.assertEqual(r[("avx2", "mag_sq")]["kernel"], "mag_sq")  # ours differs from `mag`
        row = self.tr("avx2", "mod_block_liquid")
        self.assertIn('<span class="kn">mod_block </span>avx2</td>', row)
        self.assertIn(">liquid-dsp 1.8.3 mod</td>", row)
        self.assertNotIn('data-kernel="mod_block_liquid"', self.html)

    def test_the_gain_of_the_vectorisation_is_a_column_of_the_scalar_rows(self):
        # Only the scalar row of the level the record compares with; no row of `avx2-novec`.
        self.assertNotIn('data-level="avx2-novec"', self.html)
        self.assertEqual(self.cells("avx2", "mag")[6], "–")
        self.assertEqual(self.cells("avx2", "scale_scalar")[6], "–")
        self.assertIn("vectorizers off / on at avx2", self.tr("avx2", "mag_scalar"))
        # The checker finds a wrong gain.
        with open(self.page, encoding="utf-8") as fh:
            text = fh.read()
        with open(self.page, "w", encoding="utf-8") as fh:
            fh.write(text.replace(">4.20 / 3.15<", ">4.20 / 3.16<", 1))
        code, out = verify(self.repo, self.page)
        self.assertEqual(code, 1)
        self.assertIn("vectorisation gain", out)

    def test_the_reason_why_we_are_slower_leads_the_justification(self):
        why = self.cells("avx2", "rotate")[8]
        self.assertTrue(why.startswith('<div class="why"><b>more robust:</b> <span class="h">a NaN rule that the library '
                                       'lacks</span></div><div class="why"><b>waiver:</b>'), why)
        self.assertIn("light blue = slower for a stated reason (more work, more accurate, more robust, or a trade",
                      self.html)
        self.assertEqual(cp.slower_because({"slower_because": "faster soon"}), ("slower because", "faster soon"))

    def test_the_checker_finds_a_changed_reason_kind(self):
        code, out = self.broken("<b>more robust:</b>", "<b>more work:</b>")
        self.assertEqual(code, 1)
        self.assertIn("page avx2 rotate: justification", out)

    def test_own_code_and_justification(self):
        row = self.tr("avx2", "dot")
        self.assertIn('<span class="st own">own (information)</span> sdrk scalar', row)
        self.assertIn('data-judged="0"', row)
        why = self.tr("avx2", "scale_scalar")
        # The status says that an `info` entry is information: its `info_reason` is not repeated
        # as a justification (D3671).
        self.assertNotIn('class="why', why)
        self.assertNotIn("reference does different work", why)
        # A long justification shows its head, the full text on a click.
        waived = self.tr("avx2", "mag_sq_scalar")
        self.assertIn("<b>waiver:</b> <span class=\"h\">1.15 of the library; open item I1-1", waived)
        self.assertIn('<span class="m">…</span><span class="t">', waived)
        runtime = self.tr("avx2-runtime", "mod_block")
        self.assertIn("ours / own avx2 build 1.00 / 1.00 (information)", runtime)
        self.assertIn(">GNU Radio mod</td>", runtime)

    def test_an_unequal_comparison_is_marked_next_to_the_status_and_judged(self):
        # The mark of an unequal comparison (D3690) is a tag next to the status, with the reason as
        # its tooltip; the row is judged as usual: its ratio 1.20 above 1.10 with a waiver is red.
        c = self.cells("simd128", "mag")
        self.assertEqual(c[1], '<span class="st">dev</span> <span class="st uq" '
                               'title="VOLK&#x27;s wasm32 build is portable C">unequal</span>')
        row = self.tr("simd128", "mag")
        self.assertIn('data-unequal="1"', row)
        self.assertIn('data-judged="1"', row)
        self.assertIn('data-band="r"', row)
        self.assertEqual(self.rows()[("simd128", "mag")]["classes"], ["r", "r"])
        for level, entry in (("avx2", "mag"), ("avx2", "scale_scalar"), ("avx2", "mag_sq")):
            self.assertIn('data-unequal="0"', self.tr(level, entry))
            self.assertNotIn("unequal</span>", self.tr(level, entry))
        self.assertIn('<option value="u:1">unequal</option>', self.html)

    def test_the_checker_finds_a_missing_or_wrong_unequal_mark(self):
        tag = ' <span class="st uq" title="VOLK&#x27;s wasm32 build is portable C">unequal</span>'
        code, out = self.broken(tag, "")
        self.assertEqual(code, 1)
        self.assertIn("page simd128 mag: status", out)
        code, out = self.broken(tag, tag.replace("portable C", "SIMD"))
        self.assertEqual(code, 1)
        self.assertIn("page simd128 mag: unequal tooltip", out)
        old = self.tr("avx2", "mag")
        code, out = self.broken(old, old.replace('<span class="st">release</span>',
                                                 '<span class="st">release</span> <span class="st uq" title="x">unequal</span>'))
        self.assertEqual(code, 1)
        self.assertIn("page avx2 mag: status", out)
        code, out = self.broken('data-unequal="1"', 'data-unequal="0"')
        self.assertEqual(code, 1)
        self.assertIn("page simd128 mag: data-unequal", out)

    def test_check_b_shows_and_checks_the_opponent_of_the_scalar_entry(self):
        # D3720: `dot_cq15` compares with our scalar, `dot_cq15_scalar` with CMSIS-DSP: the row of
        # the SIMD entry shows CMSIS-DSP's cycles and SNR of the `_scalar` record, judged, and its
        # ratio's tooltip keeps the comparison with our own scalar (R013).
        cycles, wasm, limits = fixture()
        cycles["levels"]["avx2"]["entries"].update({
            "dot_cq15": record(0.5, 1.0, "sdrk scalar", snr=(82.0, 82.0), kind="own_scalar"),
            "dot_cq15_scalar": record(1.0, 4.0, "CMSIS-DSP 1.18.0 arm_dot_prod_q15, generic C (-O3, avx2)",
                                      snr=(82.0, 80.0))})
        limits["dot_cq15"] = {"avx2": {"status": "release", "unequal": "CMSIS-DSP's generic C"}}
        limits["dot_cq15_scalar"] = {"avx2": {"status": "info", "info_reason": "x"}}
        repo = os.path.join(self.tmp.name, "repo-b")
        page = os.path.join(self.tmp.name, "page-b.html")
        write_repo(repo, cycles, wasm, limits)
        with contextlib.redirect_stderr(io.StringIO()):
            cp.main(["--repo", repo, page])
        code, out = verify(repo, page)
        self.assertEqual(code, 0, out)
        with open(page, encoding="utf-8") as fh:
            html = fh.read()
        row = re.search(r'<tr class="[^"]*" data-level="avx2"[^>]*data-entry="dot_cq15"[^>]*>.*?</tr>', html).group(0)
        c = re.findall(r"<td[^>]*>(.*?)</td>", row)
        self.assertEqual(c[2], "0.50 / 0.50")
        self.assertEqual(c[3], "4.00 / 4.00")
        self.assertEqual(c[4], '<span class="v t-g">0.125</span> / <span class="v t-g">0.125</span>')
        self.assertEqual(c[7], "CMSIS-DSP 1.18.0 arm_dot_prod_q15 (avx2)")
        self.assertIn('data-judged="1"', row)
        self.assertIn('title="SIMD / own scalar 0.50 / 0.50 (information)"', row)
        # A page that shows our own scalar as the opponent of the row is a difference.
        with open(page, "w", encoding="utf-8") as fh:
            fh.write(html.replace(row, row.replace(">4.00 / 4.00<", ">1.00 / 1.00<")))
        code, out = verify(repo, page)
        self.assertEqual(code, 1)
        self.assertIn("page avx2 dot_cq15: cycles opponent", out)

    def test_the_notes_list_only_the_real_gaps(self):
        notes = self.html.split('<ul id="notes"')[1].split("</ul>")[0]
        self.assertIn("<code>avx2</code> <code>mul</code>: not simulated: the run failed", notes)
        self.assertNotIn("mag_scalar", notes)
        self.assertIn("1 entries that the plan does not measure", self.html)

    def broken(self, old, new, count=1):
        self.assertIn(old, self.html)
        with open(self.page, "w", encoding="utf-8") as fh:
            fh.write(self.html.replace(old, new, count))
        return verify(self.repo, self.page)

    def test_the_checker_finds_a_changed_number(self):
        code, out = self.broken(">2.10 / 2.10<", ">2.01 / 2.10<")
        self.assertEqual(code, 1)
        self.assertIn("page avx2 mag_scalar: cycles ours", out)

    def test_the_checker_finds_a_changed_status(self):
        old = self.tr("avx2", "mag")
        code, out = self.broken(old, old.replace('<span class="st">release</span>', '<span class="st">dev</span>'))
        self.assertEqual(code, 1)
        self.assertIn("page avx2 mag: status", out)

    def test_the_checker_finds_a_wrong_colour(self):
        old = self.tr("avx2", "mag_sq")
        code, out = self.broken(old, old.replace('class="v t-lb"', 'class="v t-r"'))
        self.assertEqual(code, 1)
        self.assertIn("page avx2 mag_sq: ratio colour", out)

    def test_a_cell_has_the_colour_of_its_worse_number(self):
        r = cp.rows_of({"x86_64": self.cycles, "wasm32": self.wasm}, self.limits)[0]
        self.assertEqual(cp.band_of(["g", "r"]), "r")
        self.assertEqual(cp.band_of(["lb", "y"]), "lb")
        self.assertEqual(cp.band_of(["g", "y"]), "y")
        self.assertTrue(all("c-ratio" in self.tr(x["level"], x["name"]) for x in r))
        self.assertNotRegex(self.html, r'class="v (g|y|r|lb)"')  # no inner background boxes
        self.assertEqual(cp.snr_delta(999.0, 50.0)[:2], ("+∞", "Infinity"))
        self.assertIn("∞ = bit-exact: the output is bit-identical to the f64 reference, so the SNR is infinite.",
                      self.html)

    def test_the_checker_finds_a_wrong_cell_colour(self):
        old = self.tr("avx2", "mag_sq_scalar")
        code, out = self.broken(old, old.replace('<td class="n c-ratio r"', '<td class="n c-ratio y"'))
        self.assertEqual(code, 1)
        self.assertIn("page avx2 mag_sq_scalar: ratio cell colour", out)

    def test_the_checker_finds_a_changed_justification(self):
        code, out = self.broken("open item I1-1", "accepted")
        self.assertEqual(code, 1)
        self.assertIn("page avx2 mag_sq_scalar: justification", out)

    def test_the_checker_finds_a_changed_snr_tooltip(self):
        code, out = self.broken("SNR ours 60.0 dB / opponent 50.0 dB", "SNR ours 61.0 dB / opponent 50.0 dB")
        self.assertEqual(code, 1)
        self.assertIn("SNR delta tooltip", out)

    def test_the_checker_finds_a_wrong_protokernel(self):
        code, out = self.broken("(a_avx2)</td>", "(u_avx2)</td>")
        self.assertEqual(code, 1)
        self.assertIn("page avx2 mag: protokernel of volk_32fc_magnitude_32f", out)

    def test_the_checker_finds_a_row_in_another_block(self):
        row = self.tr("avx2", "scale")
        html = self.html.replace(row + "\n", "", 1)
        html = html.replace('<tr class="kh" data-kernel="mag">', row + '\n<tr class="kh" data-kernel="mag">', 1)
        with open(self.page, "w", encoding="utf-8") as fh:
            fh.write(html)
        code, out = verify(self.repo, self.page)
        self.assertEqual(code, 1)
        self.assertIn("page avx2 scale: block", out)

    def test_the_checker_finds_a_listed_planned_entry(self):
        code, out = self.broken('<ul id="notes" class="explain">\n',
                                '<ul id="notes" class="explain">\n'
                                '<li><code>avx2-runtime</code> <code>mag_scalar</code>: x</li>\n')
        self.assertEqual(code, 1)
        self.assertIn("notes avx2-runtime mag_scalar: listed", out)

    def test_the_checker_finds_a_judged_row_with_own_code(self):
        limits = json.loads(json.dumps(self.limits))
        limits["dot"]["avx2"] = {"status": "release"}
        write_repo(self.repo, self.cycles, self.wasm, limits)
        code, out = verify(self.repo, self.page)
        self.assertEqual(code, 1)
        self.assertIn("results avx2 dot: judged against our own code", out)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cp.main(["--repo", self.repo, os.path.join(self.tmp.name, "other.html")])

    def test_the_checker_finds_a_missing_row(self):
        old = self.tr("sse2", "mag")
        code, out = self.broken(old, "")
        self.assertEqual(code, 1)
        self.assertIn("page sse2 mag: row: shown 'missing'", out)


def rec(ours, other, comparison="a library", snr=(120.04, 999.0), kind=None):
    """A cycle record on `znver4` / `sapphirerapids`; the kind follows the comparison."""
    if kind is None:
        kind = {"sdrk scalar": "own_scalar", "ours at avx2": "own_build"}.get(comparison, "library")
    return {"compared_with": comparison, "comparison_kind": kind, "samples": 4096, "cycle_mode": "whole-loop",
            "snr_db": {"ours": snr[0], "comparison": snr[1]},
            "reference_model": model("znver4", ours, other),
            "counter_model": model("sapphirerapids", ours, other)}


def results(entries, level="avx512", platform="x86_64-avx512"):
    return {"platform": platform, "levels": {level: {
        "reference_model": "znver4", "counter_model": "sapphirerapids", "cycle_mode": "whole-loop",
        "block_counts": "Intel SDE -dcfg", "entries": entries}}}


class RecordsTest(unittest.TestCase):
    """The rows that the records and benches/limits.json give the page (`cycles_page.page_rows`)."""

    def docs(self):
        avx2 = results({"agc": rec(13.0, 36.0, "GNU Radio agc_cc"), "agc_scalar": rec(20.0, 30.0),
                        "dot_cq15": rec(0.3, 1.0, "sdrk scalar"),
                        "gone": {"note": "not simulated: the run failed"}}, "avx2", "x86_64")
        avx2["levels"]["avx2-runtime"] = results({"agc": rec(16.0, 13.0, "ours at avx2"),
                                                  "lost": rec(1.0, 1.0, "ours at avx2")})["levels"]["avx512"]
        return {"x86_64": avx2}

    def limits(self):
        return {"agc": {"avx2": {"status": "release"}, "avx2-runtime": {"status": "dev"}},
                "agc_scalar": {"avx2": {"status": "release"}},
                "dot_cq15": {"avx2": {"status": "info"}}, "lost": {"avx2-runtime": {"status": "info"}}}

    def test_rows_take_the_status_of_the_limits_and_mark_own_comparisons(self):
        rows, notes = cp.page_rows(self.docs(), self.limits())
        by = {(r["level"], r["name"]): r for r in rows}
        self.assertEqual(by[("avx2", "dot_cq15")]["kind"], "own_scalar")
        self.assertFalse(by[("avx2", "dot_cq15")]["judged"])
        self.assertTrue(by[("avx2", "agc")]["judged"])
        self.assertEqual(by[("avx2", "agc")]["scalar"], (20.0, 20.0))
        rt = by[("avx2-runtime", "agc")]
        self.assertEqual((rt["status"], rt["compared_with"], rt["kind"]), ("dev", "GNU Radio agc_cc", "library"))
        self.assertAlmostEqual(rt["ratio"][0], 16.0 / 36.0)
        self.assertAlmostEqual(rt["own_build"][0], 16.0 / 13.0)
        # Nothing is dropped silently: the failed record and the run-time row without its avx2
        # record are notes.
        self.assertIn(("avx2", "gone", "not simulated: the run failed"), notes)
        self.assertTrue(any(n[:2] == ("avx2-runtime", "lost") for n in notes))

    def test_a_row_without_a_limit_or_judged_against_our_own_code_fails(self):
        lim = self.limits()
        del lim["agc_scalar"]
        with self.assertRaises(cp.TableError):
            cp.page_rows(self.docs(), lim)
        lim = self.limits()
        lim["dot_cq15"]["avx2"]["status"] = "release"
        with self.assertRaises(cp.TableError):
            cp.page_rows(self.docs(), lim)

    def test_an_own_comparison_is_never_release_or_dev(self):
        docs = {"x86_64-avx512": results({"rotate_cq15": rec(1.0, 1.0, "sdrk scalar")})}
        rows, _ = cp.page_rows(docs, {"rotate_cq15": {"avx512": {"status": "info"}}})
        self.assertEqual([(r["kind"], r["judged"]) for r in rows], [("own_scalar", False)])
        for status in ("release", "dev"):
            with self.assertRaises(cp.TableError) as e:
                cp.page_rows(docs, {"rotate_cq15": {"avx512": {"status": status}}})
            self.assertIn("against our own code", str(e.exception))

    def test_a_record_without_a_comparison_kind_fails(self):
        r = rec(1.0, 1.0)
        del r["comparison_kind"]
        with self.assertRaises(cp.TableError):
            cp.page_rows({"x86_64-avx512": results({"mag": r})}, {"mag": {"avx512": {"status": "info"}}})

    def test_the_run_time_level_takes_the_status_and_the_kind_of_its_judged_comparison(self):
        avx2 = results({"k": rec(1.0, 1.0, "sdrk scalar")}, "avx2", "x86_64")
        avx2["levels"]["avx2-runtime"] = results({"k": rec(1.0, 1.0, "ours at avx2")})["levels"]["avx512"]
        docs = {"x86_64": avx2}
        with self.assertRaises(cp.TableError):
            cp.page_rows(docs, {"k": {"avx2": {"status": "info"}, "avx2-runtime": {"status": "release"}}})

    def test_a_simd_entry_is_judged_against_the_opponent_of_its_scalar_entry(self):
        # R007: `dot_cq15` compares with our scalar, `dot_cq15_scalar` with CMSIS-DSP: the row of
        # the SIMD entry takes CMSIS-DSP's cycles and SNR of the `_scalar` record; an entry whose
        # `_scalar` has no library keeps its own comparison.
        avx2 = results({"dot_cq15": rec(0.3, 1.0, "sdrk scalar", (82.2, 82.2)),
                        "dot_cq15_scalar": rec(1.0, 2.0, "CMSIS-DSP arm_dot_prod_q15", (82.2, 80.0)),
                        "agc_cq15": rec(0.5, 1.0, "sdrk scalar"),
                        "agc_cq15_scalar": rec(1.0, 1.0, "sdrk scalar")}, "avx2", "x86_64")
        rt = results({"dot_cq15": rec(0.4, 0.3, "ours at avx2", (82.2, 82.2))}, "avx2", "x86_64")
        avx2["levels"]["avx2-runtime"] = rt["levels"]["avx2"]
        docs = {"x86_64": avx2}
        lim = {"dot_cq15": {"avx2": {"status": "release", "unequal": "portable C"},
                            "avx2-runtime": {"status": "release", "unequal": "portable C"}},
               "dot_cq15_scalar": {"avx2": {"status": "release"}},
               "agc_cq15": {"avx2": {"status": "info"}}, "agc_cq15_scalar": {"avx2": {"status": "info"}}}
        page, _ = cp.page_rows(docs, lim)
        by = {(r["level"], r["name"]): r for r in page}
        row = by[("avx2", "dot_cq15")]
        self.assertEqual((row["kind"], row["judged"], row["comparison"]), ("library", True, (2.0, 2.0)))
        self.assertEqual((row["compared_with"], row["snr"]), ("CMSIS-DSP arm_dot_prod_q15", (82.2, 80.0)))
        self.assertEqual(row["scalar"], (1.0, 1.0))
        # The run-time level through the `avx2` record judged so: 0.4 / 2.0, our avx2 build 1.33.
        rt_row = by[("avx2-runtime", "dot_cq15")]
        self.assertEqual((rt_row["kind"], rt_row["comparison"]), ("library", (2.0, 2.0)))
        self.assertAlmostEqual(rt_row["own_build"][0], 0.4 / 0.3)
        # The entry without a foreign opponent keeps its comparison with our own scalar.
        self.assertEqual(by[("avx2", "agc_cq15")]["kind"], "own_scalar")
        # A `_scalar` record on other models is refused.
        avx2["levels"]["avx2"]["entries"]["dot_cq15_scalar"]["counter_model"]["cpu"] = "znver2"
        with self.assertRaises(cp.TableError):
            cp.page_rows(docs, lim)


class RepositoryTest(unittest.TestCase):
    def test_the_committed_results_give_a_page_without_differences(self):
        with tempfile.TemporaryDirectory() as tmp:
            page = os.path.join(tmp, "page.html")
            with contextlib.redirect_stderr(io.StringIO()):
                cp.main([page])
            code, out = verify(os.path.dirname(HERE), page)
            self.assertEqual(code, 0, out[-3000:])


if __name__ == "__main__":
    unittest.main()
