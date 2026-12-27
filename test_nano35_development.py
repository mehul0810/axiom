"""Synthetic article, structured and missing-evidence comparisons. No live model calls."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import call, patch

from evals import nano35_development as dev


def _controls():
    return [dict(prompt=f"p{i}", control=f"c{i}", expected=f"v{i}", kind="direct") if i < 192
            else dict(prompt=f"p{i}", control=f"c{i}", expected=f"v{i}", kind="join", missing=f"m{i}")
            for i in range(384)]


def _fixture(rows, key):
    old = key == dev.BASE
    hits = (0, 1, 192, 193) if old else (0, 2, 192, 194, 195)
    values = [[" Jade " if i == (0 if old else 1) else "", True, 2] for i in range(128)]
    for i, row in enumerate(rows):
        values.append([row["expected"] if i in hits else "", True, 2])
        values.append([row["expected"] if not old and i == 2 else "", True, 2])
        if "missing" in row:
            values.append(["unknown" if old or i > 192 else "", True, 2])
    return values


class DevelopmentTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.articles = [("article", f"Jade story {i}", "Jade") for i in range(128)]
        cls.rows = _controls()
        cls.arms = {k: _fixture(cls.rows, k) for k in (dev.BASE, dev.KEY)}
        cls.archive = dev.prior.compare(cls.rows, {dev.prior.BASE: cls.arms[dev.KEY][128:],
                                                  dev.BASE: cls.arms[dev.BASE][128:]})

    def test_structured_scores_match_original_and_report_offsetting_losses(self):
        result = dev.compare(self.rows, self.articles, self.arms)
        self.assertEqual(result["scores"][dev.BASE], dict(self.archive[dev.BASE], article=1))
        self.assertEqual(result["scores"][dev.KEY], dict(self.archive[dev.prior.BASE], article=1))
        self.assertEqual(result["changes"]["article"], dict(gains=1, losses=1))
        self.assertEqual(result["changes"]["pairs"], dict(gains=1, losses=2))
        self.assertEqual(result["changes"]["missing"], dict(gains=0, losses=1))
        self.assertEqual(result["changes"]["without"], dict(gains=1, losses=0))
        self.assertEqual(result["changes"]["join"], dict(gains=2, losses=1))

    def test_rejects_duplicate_article_missing_answer_and_bad_budget(self):
        for row in (self.articles[0], ("article", "Wrong story", "Jade"), ("code", "Jade", "Jade")):
            data = {"articles": [*self.articles[:-1], row]}
            with patch.object(dev.prepare, "load", return_value=data), self.assertRaises(ValueError):
                dev.article_rows()
        for bad in (["", True, 0], ["", True, 33], ["", False, 31], ["", 1, 2]):
            with self.assertRaises(ValueError):
                dev.validate([bad], 1)
        with self.assertRaises(ValueError):
            dev.generate(dev.BASE, self.articles)
        with self.assertRaises(ValueError):
            dev.generate(dev.BASE, ["prompt"]*1088)

    def test_reuse_parent_article_and_archive_without_reinference(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = dict(RUN=root/"run", REPORT=root/"report.json",
                         ARTICLES=root/"articles.json", FIRST=root/"first.json")
            with (patch.multiple(dev, **paths),
                  patch.object(dev.prepare, "load", return_value=dict(articles=self.articles)),
                  patch.object(dev, "article_stamp", return_value={"model": "base"}),
                  patch.object(dev.prior, "packet", return_value=self.rows),
                  patch.object(dev, "earlier", return_value=(self.arms[dev.BASE][128:], self.archive[dev.BASE])),
                  patch.object(dev, "identity", return_value=dict(parent="base", model="candidate")),
                  patch.object(dev, "generate", side_effect=[self.arms[dev.BASE][:128], self.arms[dev.KEY]]) as run,
                  redirect_stdout(StringIO())):
                dev.run(articles=True)
                self.assertTrue(dev.ARTICLES.exists())
                self.assertFalse(dev.FIRST.exists())
                report = dev.run(collect=True)
                prompts = [q for _, q, _ in self.articles]
                old = [row[k] for row in self.rows for k in dev.FIELDS if k in row]
                self.assertEqual(run.call_args_list, [call(dev.BASE, prompts), call(dev.KEY, prompts+old)])
                run.reset_mock()
                self.assertEqual(report, dev.run())
                self.assertEqual(report["first"], dev.digest(dev.FIRST))
                for path in (dev.ARTICLES, dev.FIRST, dev.REPORT):
                    self.assertNotIn("Jade", path.read_text())
                with self.assertRaises(FileExistsError):
                    dev.run(collect=True)
                for path in (dev.RUN/(dev.KEY+".json"), dev.RUN/(dev.BASE+".json")):
                    original = path.read_bytes()
                    path.write_bytes(original+b" ")
                    with self.assertRaisesRegex(ValueError, "digest"):
                        dev.run()
                    path.write_bytes(original)
                run.assert_not_called()

    def test_archive_rejects_wrong_weights_or_prompt_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root/"private.json"
            first = root/"first.json"
            stamp = dict(inputs=dev.public.digest(self.rows), model="base", limit=32, decoding="greedy")
            raw.write_text(json.dumps(dict(identity=stamp, answers={dev.BASE: self.arms[dev.BASE][128:]})))
            first.write_text(json.dumps(dict(identity=stamp, answers=dev.digest(raw))))
            report = dict(first=dev.digest(first), scores=self.archive)
            with (patch.multiple(dev.prior, FIRST=first, PRIVATE=raw),
                  patch.object(dev.prior, "run", return_value=report)):
                self.assertEqual(dev.earlier(self.rows, "base")[0], self.arms[dev.BASE][128:])
                for rows, weight in ((self.rows[::-1], "base"), (self.rows, "wrong")):
                    with self.assertRaises(ValueError):
                        dev.earlier(rows, weight)
