"""Tests for website/systems_site/build.py (stdlib unittest; also runs under pytest).

    python -m unittest discover -s website/systems_site/tests -v
    python -m pytest website/systems_site/tests -q
"""
import html
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
REPO = SITE.parent.parent
sys.path.insert(0, str(SITE))

import build  # noqa: E402

RESULTS = REPO / "results"
LEADERBOARD = REPO / "shared" / "eval" / "reports" / "leaderboard.md"
CARD = re.compile(r'<div class="card" data-metric="(\w+)" data-value="([^"]*)"><span class="k">[^<]*</span>'
                  r'<span class="v">([^<]*)</span>')


def leaderboard_rows():
    rows = {}
    for line in LEADERBOARD.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| `([a-z0-9_]+)` \|(.*)\|\s*$", line)
        if m:
            rows[m.group(1)] = [c.strip() for c in m.group(2).split("|")][-1]  # Status column
    return rows


def sections(page):
    out = {}
    for chunk in page.split('<section class="system" id="sys-')[1:]:
        sid = chunk.split('"', 1)[0]
        out[sid] = chunk.split("</section>", 1)[0]
    return out


def strip_code(page):
    page = re.sub(r"<style>.*?</style>", "", page, flags=re.S)
    return re.sub(r"<script>.*?</script>", "", page, flags=re.S)


class RealResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.page = build.build(RESULTS, cls.tmp / "index.html")
        cls.secs = sections(cls.page)
        cls.lb = leaderboard_rows()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def metrics(self, sid):
        return json.loads((RESULTS / sid / "metrics.json").read_text(encoding="utf-8"))

    def test_file_written(self):
        self.assertTrue((self.tmp / "index.html").is_file())
        self.assertGreater(len(self.page), 20_000)

    def test_every_leaderboard_system_with_metrics_has_a_section(self):
        self.assertGreater(len(self.lb), 10)
        hidden = set(build.load_content().HIDDEN)
        with_metrics = {s for s, st in self.lb.items() if st != "no metrics"} - hidden
        self.assertEqual(with_metrics, set(self.secs), "sections must match the leaderboard rows that have metrics")
        self.assertNotIn("a_sanity_libri", self.secs)

    def test_hidden_systems_appear_nowhere(self):
        for sid in build.load_content().HIDDEN:
            self.assertNotIn(sid, self.page, f"{sid} is hidden but appears on the page")

    def test_every_section_says_what_data_it_uses(self):
        for sid, sec in self.secs.items():
            self.assertIn(f'data-data="{sid}"', sec, f"{sid}: no data box (add it to DATA in content.py)")
            self.assertIn("What we trained or chose", sec, sid)

    def test_track_b_types_tab_lists_every_track_b_system_once(self):
        c = build.load_content()
        self.assertEqual(len(c.TRACK_B_TYPES), 5)
        tab = re.search(r'<section id="track-b-types">.*?</section>\s*</div>', self.page, re.S).group(0)
        listed = re.findall(r'data-type-sys="([^"]+)"', tab)
        track_b = {s for s, sec in self.secs.items() if "track-b" in sec[:2000] and s.startswith("b_")}
        self.assertEqual(sorted(listed), sorted(set(listed)), "a system is listed under two types")
        self.assertEqual(set(listed), track_b, "every Track B system with results must be in exactly one type")
        for sid in listed:                       # each row links to the system's own section
            self.assertIn(f'href="#sys-{sid}"', tab)
            self.assertIn(f'id="sys-{sid}"', self.page)

    def test_every_section_has_a_diagram_and_text(self):
        for sid, sec in self.secs.items():
            self.assertIn('<svg class="diagram"', sec, sid)
            self.assertIn("How it works", sec, sid)
            self.assertIn("What happened on Khmer", sec, sid)

    def test_card_numbers_match_metrics_json(self):
        checked = 0
        for sid, sec in self.secs.items():
            m = self.metrics(sid)
            sysj = json.loads((RESULTS / sid / "system.json").read_text(encoding="utf-8"))
            cards = {k: (v, shown) for k, v, shown in CARD.findall(sec)}
            for key, *_ in build.METRICS:
                self.assertIn(key, cards, f"{sid}: card {key} missing")
                truth = sysj.get("rtf") if key == "rtf" else m.get(key)
                value, shown = cards[key]
                if truth is None:
                    self.assertEqual(value, "", f"{sid}.{key}")
                    self.assertEqual(shown.strip(), "–", f"{sid}.{key}: missing metric must show '–', not 0")
                else:
                    self.assertAlmostEqual(float(value), float(truth), places=9, msg=f"{sid}.{key}")
                    digits = build.DECIMALS.get(key, 2)
                    self.assertTrue(shown.startswith(f"{truth:.{digits}f}"), f"{sid}.{key}: shown {shown!r}")
                    checked += 1
            for key in ("eer_ignorant", "eer_lazy", "eer_semi"):
                ci = (m.get("eer_ci95") or {}).get(key)
                if ci and m.get(key) is not None:
                    self.assertIn(f"95 % CI [{ci[0]:.2f}, {ci[1]:.2f}]", sec, f"{sid}.{key} CI")
        self.assertGreater(checked, 100)

    def test_summary_table_matches_metrics_json(self):
        table = self.page.split('<table class="sortable" id="summary">', 1)[1].split("</table>", 1)[0]
        for row in table.split("<tr ")[2:]:
            sid = re.search(r'data-system="([a-z0-9_]+)"', row).group(1)
            m = self.metrics(sid)
            for key, val in re.findall(r'data-metric="(\w+)" data-sort="([^"]*)"', row):
                if m.get(key) is None:
                    self.assertEqual(val, "", f"{sid}.{key}")
                else:
                    self.assertAlmostEqual(float(val), m[key], places=9, msg=f"{sid}.{key}")

    def test_scatter_points_match_metrics_json(self):
        pts = re.findall(r'<g class="pt [^"]*" data-system="([a-z0-9_]+)" data-x="([^"]+)" data-y="([^"]+)" '
                         r'data-attacker="(\w+)"', self.page)
        self.assertEqual({p[0] for p in pts}, set(self.secs))
        for sid, x, y, att in pts:
            m = self.metrics(sid)
            self.assertAlmostEqual(float(x), m["cer"], places=9)
            expected_att = "semi" if m.get("eer_semi") is not None else "lazy"
            self.assertEqual(att, expected_att, sid)
            self.assertAlmostEqual(float(y), m["eer_semi" if att == "semi" else "eer_lazy"], places=9)

    def test_provisional_badges_match_leaderboard_and_metrics(self):
        for sid, sec in self.secs.items():
            badge = 'data-provisional="1"' in sec
            self.assertEqual(badge, self.lb[sid].startswith("provisional"), f"{sid}: leaderboard {self.lb[sid]!r}")
            self.assertEqual(badge, bool(self.metrics(sid).get("provisional")), sid)

    def test_flagship_marked(self):
        self.assertIn("Current flagship", self.secs[build.FLAGSHIP])
        self.assertIn('class="pt t-b att-semi flagship"', self.page)

    def test_each_track_shows_systems_as_tabs_in_page_order(self):
        for group in ["track-a", "track-b"]:
            block = self.page.split(f'<div class="systabs" data-group="{group}">', 1)[1]
            nav, panes = block.split("</nav>", 1)
            tabs = re.findall(r'class="sys-link" role="tab" href="#sys-([a-z0-9_]+)" data-sys="\1"', nav)
            secs = [c.split('"', 1)[0] for c in panes.split('<section class="system" id="sys-')[1:]]
            self.assertTrue(tabs, group)
            self.assertEqual(tabs, secs[:len(tabs)], f"{group}: one tab per section, same order")
            for i, sid in enumerate(tabs):  # pager: previous / next = neighbours in the list
                pager = self.secs[sid].split('<nav class="pager"', 1)[1].split("</nav>", 1)[0]
                self.assertEqual('class="prev"' in pager, i > 0, sid)
                self.assertEqual('class="next"' in pager, i + 1 < len(tabs), sid)
                if i > 0:
                    self.assertIn(f'class="prev" href="#sys-{tabs[i - 1]}"', pager, sid)
                if i + 1 < len(tabs):
                    self.assertIn(f'class="next" href="#sys-{tabs[i + 1]}"', pager, sid)
        self.assertIn(f'data-sys="{build.FLAGSHIP}"', self.page)
        self.assertNotIn('class="systabs" data-group="reference"', self.page)

    def test_all_placeholders_filled(self):
        text = strip_code(self.page)
        self.assertIsNone(build.PLACEHOLDER.search(text), "an unfilled {placeholder} is left in the page")

    def test_self_contained(self):
        self.assertNotRegex(self.page, r"<script[^>]+src=")
        self.assertNotRegex(self.page, r'<link[^>]+rel="stylesheet"')
        self.assertNotRegex(self.page, r"@import|url\(https?:")
        self.assertNotIn("<audio", self.page, "audio must be off by default")

    def test_not_tested_list_lists_only_systems_without_metrics(self):
        todo = self.page.split('<section id="todo">', 1)[1].split("</section>", 1)[0]
        ids = re.findall(r'<li data-system="([a-z0-9_]+)"', todo)
        self.assertNotIn("b_km_knnvc_vocft", ids)        # evaluated 2026-11-12: listed with the systems, not here
        for sid in ids:
            self.assertFalse((RESULTS / sid / "metrics.json").exists(), sid)

    def test_track_b_variants_mark_changed_blocks(self):
        for sid in ("b_km_knnvc_kmpool", "b_km_private_knnvc", "b_km_sslsas_multilan_kmpool"):
            self.assertIn("changed", self.secs[sid])
            self.assertIn('class="ring"', self.secs[sid], sid)
        self.assertNotIn('class="ring"', self.secs["a_en_knnvc"])


class SyntheticResults(unittest.TestCase):
    """A copy of the real results plus fake rows, to test what happens after a new run (e.g. B6)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.res = self.tmp / "results"
        for sid in ("original", "b_km_knnvc_kmpool", "a_en_mcadams"):
            shutil.copytree(RESULTS / sid, self.res / sid, ignore=shutil.ignore_patterns("*.wav"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fake(self, sid, drop=()):
        m = json.loads((RESULTS / "b_km_knnvc_kmpool" / "metrics.json").read_text(encoding="utf-8"))
        m["system_id"] = sid
        for k in drop:
            m.pop(k, None)
            (m.get("eer_ci95") or {}).pop(k, None)
        (self.res / sid).mkdir(parents=True)
        (self.res / sid / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
        (self.res / sid / "system.json").write_text(json.dumps({"id": sid, "name": "Fake system", "track": "B",
                                                                "how_it_works": "Fake text."}), encoding="utf-8")

    def test_new_run_moves_b6_from_todo_to_a_section(self):
        self._fake("b_km_knnvc_vocft")
        page = build.build(self.res, self.tmp / "out" / "index.html")
        self.assertIn("b_km_knnvc_vocft", sections(page))
        todo = page.split('<section id="todo">', 1)[1].split("</section>", 1)[0]
        self.assertNotIn('data-system="b_km_knnvc_vocft"', todo)

    def test_unknown_system_gets_fallback_section_and_missing_metrics_show_dash(self):
        self._fake("b_km_brand_new", drop=("eer_semi", "utmos"))
        page = build.build(self.res, self.tmp / "out" / "index.html")
        sec = sections(page)["b_km_brand_new"]
        self.assertIn("Fake text.", sec)
        self.assertIn("Diagram not written yet", sec)
        cards = {k: shown for k, _, shown in CARD.findall(sec)}
        self.assertEqual(cards["eer_semi"], "–")
        self.assertEqual(cards["utmos"], "–")
        self.assertIn('data-system="b_km_brand_new" data-x=', page)
        self.assertIn('data-attacker="lazy"', page)  # semi missing → lazy fallback in the scatter

    def test_with_audio_uses_relative_paths_that_exist(self):
        out = self.tmp / "out" / "index.html"
        page = build.build(RESULTS, out, with_audio=True)
        srcs = re.findall(r'<audio controls preload="none" src="([^"]+)"', page)
        self.assertGreater(len(srcs), 10)
        for s in srcs:
            self.assertFalse(s.startswith(("/", "file:", "http")), s)
            self.assertTrue((out.parent / html.unescape(s)).resolve().is_file(), s)


class Content(unittest.TestCase):
    def test_every_diagram_spec_resolves_and_has_known_languages(self):
        c = build.load_content()
        for sid, entry in c.SYSTEMS.items():
            d = build.resolve_diagram(entry["diagram"], c.DIAGRAMS)
            ids = {b["id"] for b in d["blocks"]}
            self.assertIn("in", ids, sid)
            self.assertIn("out", ids, sid)
            for s, t in d["edges"]:
                self.assertIn(s, ids, sid)
                self.assertIn(t, ids, sid)
            for b in d["blocks"]:
                if b.get("kind", "block") == "block":
                    self.assertIn(b.get("lang"), c.LANGS, f"{sid}.{b['id']}")
            self.assertIn(entry["family"], c.FAMILIES, sid)

    def test_content_has_no_typed_result_numbers_for_own_metrics(self):
        """Own metrics must come in through placeholders: no literal copy of this system's CER/EER in its prose."""
        c = build.load_content()
        for sid, entry in c.SYSTEMS.items():
            p = RESULTS / sid / "metrics.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text(encoding="utf-8"))
            prose = entry.get("how", "") + entry.get("khmer", "")
            for key in ("cer", "eer_ignorant", "eer_lazy", "eer_semi"):
                if m.get(key) is not None:
                    self.assertNotIn(f"{m[key]:.2f}", prose, f"{sid}: type {{{key}}} instead of the number")


if __name__ == "__main__":
    unittest.main()
