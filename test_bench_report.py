import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evals.bench_report import write_report


class BenchReportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "out"

    def run_data(self, *grades):
        return dict(model="<script>|[x](javascript:1)", engine="mlx", protocol="demo",
                    rows=[dict(id=str(i), suite="sample", passed=g, seconds=i+1, generation_tokens=6,
                               finish_reason="length" if i == 0 else "stop", answer="SECRET")
                          for i, g in enumerate(grades)])

    def test_report(self):
        base = self.run_data(True, False, None)
        other = self.run_data(False, True, True)
        other["rows"].reverse()
        summary = write_report([base, other], self.out)
        self.assertEqual(summary, json.loads((self.out / "report.json").read_text()))
        self.assertEqual(summary["runs"][1]["vs_first"]["sample"],
                         dict(gains=["1"], regressions=["0"], paired=2))
        suite = summary["runs"][0]["suites"]["sample"]
        self.assertEqual(suite["accuracy"], .5)
        self.assertAlmostEqual(suite["wilson95"][0], .09453, places=4)
        self.assertEqual(suite["truncated"], 1)
        self.assertEqual(suite["seconds"], dict(n=3, p50=2, p95=3, p99=3))
        self.assertEqual(suite["tokens_per_second"], 3)
        self.assertIsNone(suite["ttft"]["p50"])
        for ext in ("md", "html", "json"):
            data = (self.out / f"report.{ext}").read_text()
            self.assertNotIn("SECRET", data)
            if ext != "json":
                self.assertNotIn("<script>", data)
                self.assertNotIn("[x](", data)
                self.assertIn("Diagnostic only", data)
        with self.assertRaises(FileExistsError):
            write_report([base], self.out)

    def test_ungraded(self):
        run = self.run_data(None)
        del run["rows"][0]["seconds"]
        suite = write_report([run], self.out)["runs"][0]["suites"]["sample"]
        for key in ("accuracy", "wilson95", "tokens_per_second"):
            self.assertIsNone(suite[key])

    def test_reject_bad_pairs(self):
        run = self.run_data(True)
        for other in (self.run_data(True, True), dict(run, protocol="other"),
                      dict(run, rows=run["rows"]*2), self.run_data("yes")):
            with self.assertRaises(ValueError):
                write_report([run, other], self.out)
            self.assertFalse(self.out.exists())
