"""Small, offline regression checks. Run with unittest discover in this directory."""
from __future__ import annotations

import base64
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import charts, generate, measurements
else:
    import charts
    import generate
    import measurements


class Structure(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.targets = []
        self.resources = []
        self.scripts = 0
        self.h1s = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if "for" in a:
            self.targets.append(a["for"])
        if "aria-labelledby" in a:
            self.targets.extend(a["aria-labelledby"].split())
        if "href" in a and a["href"].startswith("#"):
            self.targets.append(a["href"][1:])
        elif "href" in a:
            self.resources.append(a["href"])
        if "src" in a:
            self.resources.append(a["src"])
        self.scripts += tag == "script"
        self.h1s += tag == "h1"


def metric(**kwargs):
    return {"name": "Case", "unit": "ms", **kwargs}


def page(doc):
    # No browser, real images or font files required for these unit tests.
    with patch.object(generate, "assets", return_value={"mark": "data:,", "fonts": "", "notices": ""}), \
         patch.object(generate, "image", return_value="data:image/png;base64,"):
        return generate.render(doc, Path("."))


class MeasurementTests(unittest.TestCase):
    def test_independent_samples(self):
        before = {"samples": [50, 0, 30, 10], "repeats": [1, 3]}
        result = measurements.side(before, "before")
        self.assertEqual(result["value"], 20)
        self.assertEqual(result["p95"], 47)
        self.assertEqual(result["n"], 4)
        self.assertNotIn("n", before)
        self.assertEqual(before["samples"][0], 50)
        self.assertEqual(measurements.sample_summary([0]), (0, 0))
        self.assertEqual(measurements.sample_summary([1, 2, 3]), (2, 2.9))

    def test_published_summary_wins(self):
        r = measurements.side({"samples": [3, 4], "value": 0, "p95": 12}, "before")
        self.assertEqual(r["value"], 0)
        self.assertEqual(r["p95"], 12)
        self.assertNotIn("derived_p95", r)

    def test_direction_and_p95(self):
        row = measurements.measurement(metric(before={"value": 4, "p95": 5},
                                              after={"value": 3, "p95": 6}), "test")
        self.assertEqual(measurements.outcome(row, "value"), "better")
        self.assertEqual(measurements.outcome(row, "p95"), "worse")
        self.assertIn("−25.0%", charts.delta(row, "value"))
        self.assertIn("+20.0%", charts.delta(row, "p95"))
        row["better"] = "higher"
        self.assertEqual(measurements.outcome(row, "value"), "worse")
        row["better"] = "neutral"
        self.assertEqual(measurements.outcome(row, "value"), "neutral")
        row["comparable"] = False
        self.assertNotIn("%", charts.delta(row, "p95"))
        self.assertNotIn("Better", charts.delta(row, "value"))

    def test_missing_and_zero_have_different_meanings(self):
        row = measurements.measurement(metric(before=0), "test")
        self.assertFalse(measurements.pair(row, "value"))
        self.assertIn("No pair", charts.delta(row, "value"))
        self.assertEqual(charts.scale([row], "value"), 1)
        row["after"] = {"value": 13}
        self.assertTrue(measurements.pair(row, "value"))
        self.assertIn("zero baseline", charts.delta(row, "value"))
        self.assertNotIn("%", charts.delta(row, "value"))
        self.assertIn("Added", charts.delta(row, "value", True))
        row["before"] = {"value": 15}
        self.assertIn("Saved", charts.delta(row, "value", True))
        self.assertIn("2 ms", charts.delta(row, "value", True))

    def test_fail_invalid_data(self):
        invalid = [False, float("inf"), float("nan"), -1, "7", {}, {"samples": []},
                   {"n": True, "value": 0}, {"n": 2, "samples": [1]},
                   {"value": 1, "repeats": [{}]}, {"value": 1, "repeats": [{"value": 0, "p95": -1}]}]
        for bad in invalid:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                measurements.validate({"metrics": [metric(before=bad)]})
        for doc in ({"version": True}, {"metrics": [metric()]}, {"passes": [{}]},
                    {"metrics": [metric(before=2, evidence="missing")]},
                    {"metrics": [metric(before={"samples": [1]}, stat="Mean")]},
                    {"evidence": [{"id": "x"}, {"id": "x"}]}, {"screenshots": [{"name": "bad"}]}):
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                measurements.validate(doc)

    def test_numeric_format(self):
        self.assertEqual(charts.number(12345678901), "12,345,678,901")
        self.assertEqual(charts.number(.000000004), "4e-09")
        self.assertEqual(charts.number(.003412), "0.003412")


class ReportTests(unittest.TestCase):
    def test_no_active_input(self):
        hostile = '</script><script>alert("no")</script><img src="https://invalid.example">'
        html = page({"title": hostile, "metrics": [metric(before=0, group=hostile)],
                     "evidence": [{"id": hostile, "raw": {"untrusted": hostile}}]})
        self.assertNotIn(hostile, html)
        self.assertNotIn('src="https:', html)
        self.assertIn("&lt;/script&gt;", html)
        self.assertIn("connect-src 'none'", html)
        js = re.search(r"<script>(.*?)</script>", html, flags=re.S)[1]
        digest = base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()
        self.assertIn(f"script-src 'sha256-{digest}'", html)

    def test_links_units_controls_and_raw_input(self):
        data = {"metrics": [metric(before={"samples": [1, 3], "repeats": [{"value": 2,
                 "label": "Cold", "at": "12:01"}]}, after=2, evidence=["A"]),
                 metric(before=0, after=8, better="higher", unit="FPS", evidence="A")],
                "changes": [{"title": "Change", "evidence": "A"}],
                "regressions": [{"title": "Issue"}], "security": [{"name": "Check", "status": "skipped"}],
                "timeline": [{"at": "01:01:01.456+00:00", "title": "Run"}],
                "passes": [metric(before={"p95": 6})], "storage": [metric(unit="bytes", before=20, after=5)],
                "evidence": [{"id": "A", "raw": "sensitive <markup>"}], "conditions": {"n": 0},
                "screenshots": [{"name": "Pair", "before": "b.png", "after": "a.png"},
                                {"name": "Single", "after": "a.png"}]}
        html = page(data)
        parser = Structure()
        parser.feed(html)
        self.assertEqual(parser.scripts, 1)
        self.assertEqual(parser.h1s, 1)
        self.assertEqual(len(parser.ids), len(set(parser.ids)))
        self.assertFalse(set(parser.targets) - set(parser.ids))
        self.assertTrue(all(url.startswith("data:") for url in parser.resources))
        self.assertIn('type="range"', html)
        self.assertEqual(html.count('<input id="divider-'), 1)
        self.assertIn("sensitive &lt;markup&gt;", html)
        self.assertIn("01:01:01.456+00:00", html)
        self.assertIn("Cold", html)
        self.assertIn("15 bytes", html)
        self.assertIn("8 FPS", html)
        self.assertIn('data-filter="stat"', html)
        self.assertIn('data-filter="unit"', html)
        self.assertIn('data-stat="p95"', html)
        self.assertIn("No pair", html)
        self.assertIn("ms", html)

    def test_partial(self):
        html = page({"metrics": [metric(after=2)]})
        self.assertNotIn('id="passes"', html)
        self.assertNotIn('id="captures"', html)
        self.assertNotIn('id="security"', html)
        self.assertNotIn(">Better<", html)
        self.assertIn("No value", html)
        self.assertIn("Report input · JSON", html)

    def test_local_images_only(self):
        for path in ("https://invalid.example/photo.png", "//server/photo.png", r"\\server\photo.png",
                     "file:///c:/test.png", "local.svg"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                generate.image(path, Path("."))
        with TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "photo.png"
            invalid.write_bytes(b"<html>")
            with self.assertRaises(ValueError):
                generate.image(invalid.name, invalid.parent)

    def test_duplicate_fields(self):
        with self.assertRaises(ValueError):
            json.loads('{"a":1, "a":2}', object_pairs_hook=generate.unique)


if __name__ == "__main__":
    unittest.main()
