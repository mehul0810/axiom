"""CPU fixtures verify the new gates without reading private prompts, responses or weights."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from evals import nano34_report as report
from evals.nano34_report import BASE, KEY, MODELS, PAIRED, digest, save
from model import nano34
import test_nano33_report as fixtures


def example():
    """Upgrade the shared acceptance fixture with the new histories and controls."""
    mapping = {fixtures.BASE: BASE, fixtures.KEY: KEY}

    def rename(data):
        if isinstance(data, dict):
            return {mapping.get(k, k): rename(v) for k, v in data.items()}
        return data

    words, exercises, replay = map(rename, fixtures.example())
    words["retained"] = rename(fixtures.comparison(568))
    words["previous_both"] = rename(fixtures.comparison(80))
    for name in report.reading.REFERENCE:
        words["history"][name] = rename(fixtures.comparison(80))
    for k, row in words["fresh"]["results"].items():
        row["skill"] = {name: dict(total=20, exact=dict(correct=4 if name == "relation" and k == KEY else 0))
                        for name in (*report.REASONING, "literal")}
        row["no_passage"]["correct"] = 0
        row["passage"] = dict(gains=row["ranked"]["correct"], losses=0, delta_pp=5 if k == KEY else 0,
                              ci95_pp=[1, 10] if k == KEY else [0, 0])
    words["fresh"]["changes"]["exact"]["delta_pp"] = 5
    scores = {k: dict(total=96 if k == "overall" else 32, counts={m: 0 for m in PAIRED}, gains=0, losses=0)
              for k in ("style_0", "style_1", "style_2", "overall", "complete")}
    dev = dict(scores=scores, code_status={k: {"failed": 96} for k in PAIRED}, positive_controls=96)
    return words, exercises, replay, dev


class StudyTests(TestCase):
    def test_passage_and_free_answer_bounds_are_separate(self):
        args = example()
        result = report.summary(*args)
        self.assertTrue(result["eligible"])
        self.assertEqual(set(result["matrix"]), set(MODELS))
        self.assertEqual(result["matrix"][KEY]["reasoning"], 4)
        self.assertEqual(set(result["repeated"]), {*PAIRED, "gains", "losses"})
        fresh = args[0]["fresh"]
        fresh["results"][KEY]["passage"]["ci95_pp"][0] = 0
        self.assertFalse(report.summary(*args)["checks"]["passage"])
        fresh["changes"]["exact"]["ci95_pp"][0] = 0
        self.assertFalse(report.summary(*args)["checks"]["reading"])

    def test_literal_gains_cannot_satisfy_reasoning(self):
        args = example()
        skill = args[0]["fresh"]["results"][KEY]["skill"]
        skill["literal"]["exact"]["correct"] = 4
        skill["relation"]["exact"]["correct"] = 0
        self.assertFalse(report.summary(*args)["checks"]["reasoning"])
        skill["temporal"]["total"] = 21
        with self.assertRaises(ValueError):
            report.summary(*args)

    def test_historical_losses_and_overlapping_prompts(self):
        args = example()
        old = args[0]["history"]["crossover33_original"]
        old["results"][BASE]["ranked"]["correct"] = 1
        old["changes"]["ranked"]["losses"] = 1
        result = report.summary(*args)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["lost"]["crossover33_original_ranked"], 1)
        args = example()
        args[2]["retention"].update(gains=1, losses=1)
        self.assertFalse(report.summary(*args)["checks"]["no_losses"])
        args = example()
        args[0]["previous_both"]["results"][KEY]["exact"]["correct"] = 1
        args[0]["previous_both"]["changes"]["exact"]["gains"] = 1
        with self.assertRaises(ValueError):
            report.summary(*args)

    def test_reject_wrong_slots_and_development_counts(self):
        args = example()
        args[1]["scores"]["code"]["counts"][fixtures.BASE] = 4
        with self.assertRaises(ValueError):
            report.summary(*args)
        args = example()
        args[3]["positive_controls"] -= 24
        with self.assertRaises(ValueError):
            report.summary(*args)
        args = example()
        args[3]["scores"]["style_2"]["counts"][KEY] = args[3]["scores"]["style_2"]["gains"] = 1
        with self.assertRaises(ValueError):
            report.summary(*args)
        args = example()
        args[0]["fresh"]["results"][KEY]["passage"]["losses"] = 1
        with self.assertRaises(ValueError):
            report.summary(*args)

    def test_sealed_report_matches_the_checkpoint_and_recounts_once(self):
        words, tasks, replay, dev = example()
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            for module, name, pin in ((report.reading, "reading", "FIRST"), (report.history, "history", "PIN"),
                                      (report.tasks, "tasks", "PIN"), (report.dev, "code", "PIN")):
                stack.enter_context(patch.multiple(module, REPORT=root/name, **{pin: root/(name+"-first")}))
            stack.enter_context(patch.multiple(report.language, REPORT=root/"language", FIRST=root/"language-first"))
            stack.enter_context(patch.object(report, "PIN", root/"report"))
            stack.enter_context(patch("builtins.print"))
            runtime = SimpleNamespace(PIN=root/"model", verify=Mock())
            train = SimpleNamespace(PIN=root/"fit")
            prepare = SimpleNamespace(ROOT=root, PLAN=root/"plan", PIN=root/"data", training=Mock())
            stack.enter_context(patch.multiple(nano34, create=True, prepare=prepare, runtime=runtime, train=train))
            recounters = [stack.enter_context(patch.object(mod, attr)) for mod, attr in (
                (report.dev, "assess"), (report.reading, "run"), (report.tasks, "assess"),
                (report.history, "assess"), (report.language, "run"))]
            stamps = {BASE: dict(weights="old"), KEY: dict(weights="new", parent="old")}
            for path in (prepare.PIN, prepare.PLAN, runtime.PIN, train.PIN):
                save(path, stamps[KEY])
            save(report.reading.FIRST, dict(models=stamps))
            save(report.language.FIRST, dict(identity=dict(model="new",parent="old")))
            save(report.language.REPORT, dict(first=digest(report.language.FIRST),
                 scores={k:dict(correct=1,without=0) for k in (BASE, KEY)}))
            save(report.reading.REPORT, dict(words, models=stamps, first=digest(report.reading.FIRST)))
            save(report.tasks.PIN, dict(identity=dict(models=stamps)))
            save(report.tasks.REPORT, dict(tasks, first=digest(report.tasks.PIN), candidate=KEY, baseline=BASE))
            save(report.history.PIN, dict(identity=dict(model=stamps[KEY])))
            save(report.history.REPORT, dict(replay, candidate=KEY, baseline=BASE,
                                             files={report.history.PIN.name: digest(report.history.PIN)}))
            save(report.dev.PIN, dict(identity=dict(models=stamps)))
            save(report.dev.REPORT, dict(dev, first=digest(report.dev.PIN)))
            stack.enter_context(patch.object(report, "files", side_effect=lambda paths: {p.name:digest(p) for p in paths}))
            sealed = report.read(seal=True)
            self.assertEqual(sealed, report.read())
            for call in recounters:
                call.assert_called_once_with()
            with self.assertRaises(FileExistsError):
                report.read(seal=True)
            train.PIN.write_text('{"weights":"different"}')
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                report.read()
