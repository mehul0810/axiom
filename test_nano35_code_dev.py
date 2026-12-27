"""Synthetic first-response and paired execution checks, without models or execution."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import call, patch

from evals import nano35_code_dev as dev


def _stamp(cases):
    return {"cases": dev.public.digest(cases), "models": {
        dev.BASE: dict(weights="a", parent="older", format="roles"),
        dev.KEY: dict(weights="b", parent="a", format="roles"),
    }}


def _votes(rows, arms):
    # Equal counts per style can hide losses. The parent solves the first
    # pair. Its replacement solves different programs under the two styles.
    decisions = {}
    for key in arms:
        hit = 0 if key == dev.BASE else 1 if rows[0]["style"] == "email" else 2
        decisions[key] = {r["id"]: "passed" if i == hit else "failed" for i, r in enumerate(rows)}
    return dict(positive_controls=len(rows), decisions=decisions)


class PairedDevelopment(TestCase):
    def setUp(self):
        self.cases = dev.packet()
        self.stamp = _stamp(self.cases)
        self.prompts = [r["prompt"] for r in self.cases]

    def _generate(self, prompts, key):
        self.assertEqual(prompts, self.prompts)
        tok = dev.worker.nano.Tokenizer()
        rows = [dict(index=i, prompt_tokens=len(dev.worker.nano.prompt_ids(tok, q, dev.grader.CAP)),
                     answer="def process(values): return []", generation_tokens=12, stopped=True)
                for i, q in enumerate(prompts)]
        return dict(key=key, info=self.stamp["models"][key], rows=rows)

    def test_packet_rejects_swapped_and_repeated_rows(self):
        for rows in (self.cases[::-1], [*self.cases[:-1], self.cases[0]],
                     [self.cases[0], self.cases[3], self.cases[2], self.cases[1], *self.cases[4:]]):
            with patch.object(dev.coding, "development_cases", return_value=rows), self.assertRaises(ValueError):
                dev.packet()

    def test_unknown_parent_rejected(self):
        parent = SimpleNamespace(__file__="fixture.py", PIN=Path("fixture.json"))
        with (patch.object(dev.worker, "decoder", return_value=parent),
              patch.object(dev.worker, "sources", return_value={}),
              patch.object(dev.worker, "model", side_effect=lambda k: dict(weights=k, parent="unknown")),
              self.assertRaisesRegex(ValueError, "parent")):
            dev.identity(self.cases)

    def test_sealed_run_recounts_without_inference_or_code(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.multiple(dev, RUN=root/"raw", PIN=root/"first.json", REPORT=root/"scores.json"),
                  patch.object(dev, "identity", side_effect=_stamp),
                  patch.object(dev.worker, "run_prompts", side_effect=self._generate) as generate,
                  patch.object(dev.grader, "grade_code", side_effect=_votes) as grade,
                  redirect_stdout(StringIO())):
                result = dev.assess(collect=True)
                self.assertEqual(generate.call_args_list, [call(self.prompts, key=k) for k in dev.MODELS])
                self.assertEqual(grade.call_count, 2)
                self.assertEqual(result["positive_controls"], 48)
                self.assertEqual(result["scores"]["both"], dict(
                    total=24, counts={dev.BASE: 1, dev.KEY: 0}, gains=0, losses=1))
                self.assertEqual(result["scores"]["overall"], dict(
                    total=48, counts={dev.BASE: 2, dev.KEY: 2}, gains=2, losses=2))
                for path in (dev.REPORT, dev.PIN):
                    self.assertNotIn("def process", path.read_text())
                with self.assertRaises(FileExistsError):
                    dev.assess(collect=True)
                generate.reset_mock()
                grade.reset_mock()
                self.assertEqual(dev.assess(), result)
                for path in (dev.RUN/(dev.BASE+".json"), dev.RUN/"verdicts.json", dev.PIN, dev.REPORT):
                    original = path.read_bytes()
                    path.write_text("{}")
                    with self.assertRaises((ValueError, KeyError)):
                        dev.assess()
                    path.write_bytes(original)
                generate.assert_not_called()
                grade.assert_not_called()

    def test_partial_run_does_not_replace_saved_parent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.multiple(dev, RUN=root, PIN=root/"first.json"),
                  patch.object(dev.worker, "run_prompts", side_effect=self._generate) as generate,
                  redirect_stdout(StringIO())):
                arm = self._generate(self.prompts, dev.BASE)
                path = root/(dev.BASE+".json")
                path.write_text(json.dumps(dict(identity=self.stamp, arm=arm)))
                data = dev.responses(self.cases, self.stamp, True)
                self.assertEqual(data[dev.BASE], arm["rows"])
                generate.assert_called_once_with(self.prompts, key=dev.KEY)
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    dev.responses(self.cases, self.stamp, True)
                self.assertEqual(generate.call_count, 1)

    def test_rejects_invalid_admission_and_swapped_verdicts(self):
        outputs = {k: self._generate(self.prompts, k)["rows"] for k in dev.MODELS}
        batches = {name: _votes(self.cases[i::2], outputs) for i, name in enumerate(dev.STYLES)}
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            dev.summarize(self.cases, outputs, dict(batches, email=batches["specification"]))
        outputs[dev.KEY][0]["answer"] = "pass"
        with self.assertRaisesRegex(ValueError, "verdict"):
            dev.summarize(self.cases, outputs, batches)
