"""Synthetic evidence only. No private model, benchmark or submission can be opened."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from evals import nano35_report as report
from evals.nano35_report import BASE, KEY, MODELS, PAIRED, digest, save
import test_nano34_report as fixture


def example():
    names = {fixture.BASE: BASE, fixture.KEY: KEY}

    def rename(value):
        return {names.get(k, k): rename(v) for k, v in value.items()} if isinstance(value, dict) else value

    words, exercises, replay, _ = map(rename, fixture.example())
    words["previous_both33"] = words["previous_both"]
    words["previous_both"] = rename(fixture.example()[0]["previous_both"])
    labels = {fixture.fixtures.BASE: BASE, fixture.fixtures.KEY: KEY}

    def group(n):
        row = fixture.fixtures.comparison(n)
        return dict(row, results={labels[k]: v for k, v in row["results"].items()})

    words["retained"] = group(728)
    for name in report.reading.REFERENCE:
        words["history"][name] = group(80)
    scores = {name: dict(total=24*n, counts={BASE: 0, KEY: n}, gains=n, losses=0)
              for name, n in zip((*report.STYLES, "both", "overall"), (1, 1, 1, 2), strict=True)}
    dev = dict(scores=scores, positive_controls=48, code_status={BASE: {"failed": 48}, KEY: {"passed": 2, "failed": 46}})
    return words, exercises, replay, dev


class StudyTests(TestCase):
    def test_joint_code_gain_required(self):
        args = example()
        result = report.summary(*args)
        self.assertTrue(result["eligible"])
        self.assertEqual(set(result["matrix"]), set(MODELS))
        self.assertEqual(result["matrix"][KEY]["reasoning"], 4)
        both = args[3]["scores"]["both"]
        both["counts"][KEY] = both["gains"] = 0
        self.assertFalse(report.summary(*args)["checks"]["coding_development"])
        both["counts"][KEY] = both["gains"] = 2
        self.assertRaises(ValueError, report.summary, *args)
        args = example()
        args[3]["code_status"][KEY] = {"failed": 48}
        self.assertRaises(ValueError, report.summary, *args)

    def test_neither_free_answers_nor_ranking_can_substitute_for_the_other(self):
        for name in ("reading", "passage"):
            args = example()
            fresh = args[0]["fresh"]
            delta = fresh["changes"]["exact"] if name == "reading" else fresh["results"][KEY]["passage"]
            delta["ci95_pp"][0] = 0
            result = report.summary(*args)
            self.assertEqual([k for k, passed in result["checks"].items() if not passed], [name])
            self.assertFalse(result["eligible"])
        args = example()
        skills = args[0]["fresh"]["results"][KEY]["skill"]
        skills["literal"]["exact"]["correct"], skills["relation"]["exact"]["correct"] = 4, 0
        self.assertFalse(report.summary(*args)["checks"]["reasoning"])

    def test_history_includes_both_earlier_panels(self):
        for year in ("33", "34"):
            args = example()
            old = args[0]["history"]["crossover" + year + "_original"]
            old["results"][BASE]["ranked"]["correct"] = old["changes"]["ranked"]["losses"] = 1
            self.assertFalse(report.summary(*args)["checks"]["no_losses"])
        for name in ("previous_both", "previous_both33"):
            args = example()
            both = args[0][name]
            both["results"][KEY]["exact"]["correct"] = both["changes"]["exact"]["gains"] = 1
            self.assertRaisesRegex(ValueError, "historical crossover", report.summary, *args)
        args = example()
        args[2]["retention"].update(gains=1, losses=1)
        self.assertFalse(report.summary(*args)["checks"]["no_losses"])
        args[2]["retention"]["prose"]["after"] += 1e-8
        self.assertFalse(report.summary(*args)["checks"]["prose"])

    def test_seal_once_and_verify_offline(self):
        words, tasks, replay, dev = example()
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            for module, name, pin in ((report.reading, "reading", "FIRST"), (report.history, "history", "PIN"),
                                      (report.tasks, "tasks", "PIN")):
                stack.enter_context(patch.multiple(module, REPORT=root/name, **{pin: root/(name+"-first")}))
            stack.enter_context(patch.object(report.reading, "CONTROLS", root/"controls"))
            stack.enter_context(patch.object(report, "PIN", root/"report"))
            stack.enter_context(patch("builtins.print"))
            development = SimpleNamespace(__file__=__file__, PIN=root/"df", REPORT=root/"dev", assess=Mock())
            language = SimpleNamespace(__file__=__file__, FIRST=root/"lf", REPORT=root/"text", run=Mock())
            runtime = SimpleNamespace(PIN=root/"model", verify=Mock())
            train = SimpleNamespace(PIN=root/"fit")
            prepare = SimpleNamespace(ROOT=root, PLAN=root/"plan", PIN=root/"data", load=Mock())
            stack.enter_context(patch.object(report, "dependencies",
                                             return_value=(development, language, prepare, runtime, train)))
            recount = [stack.enter_context(patch.object(m, a)) for m, a in (
                (report.reading, "run"), (report.tasks, "assess"), (report.history, "assess"))]
            stamps = {BASE: dict(weights="old"), KEY: dict(weights="new", parent="old")}
            models = {**stamps, **{peer: dict(revision=peer) for peer in MODELS[2:]}}
            for path in (prepare.PIN, prepare.PLAN, runtime.PIN, train.PIN):
                save(path, stamps[KEY])
            runs = {k: k for k in MODELS}
            save(report.reading.CONTROLS, dict(models={k: v for k, v in models.items() if k != KEY},
                                                runs={k: k for k in MODELS if k != KEY}))
            save(report.reading.FIRST, dict(models=models, runs=runs))
            save(report.reading.REPORT, dict(words, models=models, runs=runs, first=digest(report.reading.FIRST)))
            save(language.FIRST, dict(identity=dict(model="new", parent="old")))
            save(language.REPORT, dict(first=digest(language.FIRST),
                                       scores={k: dict(article=1, direct=2, join=1) for k in PAIRED}))
            save(report.tasks.PIN, dict(identity=dict(models=models)))
            save(report.tasks.REPORT, dict(tasks, first=digest(report.tasks.PIN), candidate=KEY, baseline=BASE))
            save(report.history.PIN, dict(identity=dict(model=stamps[KEY], candidate=KEY, baseline=BASE)))
            save(report.history.REPORT, dict(replay, candidate=KEY, baseline=BASE,
                                              files={report.history.PIN.name: digest(report.history.PIN)}))
            save(development.PIN, dict(identity=dict(models=stamps)))
            save(development.REPORT, dict(dev, first=digest(development.PIN)))
            stack.enter_context(patch.object(report, "files", side_effect=lambda paths: {p.name:digest(p) for p in paths}))
            sealed = report.read(seal=True)
            self.assertEqual(sealed, report.read())
            for call in [*recount, prepare.load, runtime.verify, development.assess, language.run]:
                call.assert_called_once_with()
            self.assertRaises(FileExistsError, report.read, seal=True)
            train.PIN.write_text('{"weights":"different"}')
            self.assertRaisesRegex(ValueError, "checkpoint", report.read)
