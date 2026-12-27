"""Exercise unchanged recovery gates with synthetic scores only."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from evals import nano34_recovery_report as report
from evals.nano34_recovery_report import BASE, KEY, MODELS, digest, save
from test_nano34_report import example


def recovery_example():
    return tuple(report.dev.restore(block) for block in example())


class RecoveryStudy(TestCase):
    def test_all_gates_match_and_labels_stay_separate(self):
        args = recovery_example()
        result = report.summary(*args)
        self.assertEqual(result, report.dev.restore(report.original.summary(*example())))
        self.assertTrue(result["eligible"])
        self.assertEqual(set(result["matrix"]), set(MODELS))
        self.assertEqual(set(result["code_development"]["overall"]["counts"]), {BASE, KEY})
        args[0]["fresh"]["results"][KEY]["passage"]["ci95_pp"][0] = 0
        args[2]["retention"].update(gains=1, losses=1)
        failed = report.summary(*args)
        self.assertEqual({k for k, v in failed["checks"].items() if not v}, {"no_losses", "passage"})
        with self.assertRaises(ValueError):
            report.summary(*example())

    def test_recovery_seal_recounts_then_rejects_weight_and_label_drift(self):
        words, tasks, replay, dev = recovery_example()
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            for module, name, pin in ((report.reading, "reading", "FIRST"), (report.history, "history", "PIN"),
                                      (report.tasks, "tasks", "PIN"), (report.dev, "code", "PIN")):
                stack.enter_context(patch.multiple(module, REPORT=root/name, **{pin: root/(name+"-first")}))
            language = SimpleNamespace(REPORT=root/"language", FIRST=root/"language-first", run=Mock())
            recovery = SimpleNamespace(PIN=root/"recovery", PLAN=root/"plan", verify=Mock())
            stack.enter_context(patch.object(report, "dependencies", return_value=(language, recovery)))
            stack.enter_context(patch.object(report, "PIN", root/"report"))
            stack.enter_context(patch("builtins.print"))
            prepare = SimpleNamespace(ROOT=root, PLAN=root/"original", PIN=root/"data", training=Mock())
            stack.enter_context(patch.object(report, "prepare", prepare))
            counters = [stack.enter_context(patch.object(mod, attr)) for mod, attr in (
                (report.dev, "assess"), (report.reading, "run"), (report.tasks, "assess"), (report.history, "assess"))]
            labels = dict(candidate=KEY, baseline=BASE)
            pair = {BASE: dict(weights="old"), KEY: dict(weights="new", parent="old")}
            models = {**pair, **{k: dict(weights=k) for k in MODELS if k not in pair}}
            for path in (prepare.PIN, prepare.PLAN, recovery.PIN, recovery.PLAN):
                save(path, pair[KEY])
            save(report.reading.FIRST, dict(models=models))
            save(language.FIRST, dict(identity=dict(model="new", parent="old")))
            save(language.REPORT, dict(first=digest(language.FIRST),
                                      scores={k: dict(correct=1, without=0) for k in pair}))
            save(report.reading.REPORT, dict(words, models=models, first=digest(report.reading.FIRST)))
            save(report.tasks.PIN, dict(identity=dict(models=models)))
            save(report.tasks.REPORT, dict(tasks, first=digest(report.tasks.PIN), **labels))
            save(report.history.PIN, dict(identity=dict(model=pair[KEY], **labels)))
            save(report.history.REPORT, dict(replay, files={report.history.PIN.name: digest(report.history.PIN)},
                                             **labels))
            save(report.dev.PIN, dict(identity=dict(models=pair)))
            save(report.dev.REPORT, dict(dev, first=digest(report.dev.PIN)))
            stack.enter_context(patch.object(report, "files", side_effect=lambda paths: {p.name: digest(p) for p in paths}))
            sealed = report.read(seal=True)
            self.assertEqual(report.read(), sealed)
            self.assertEqual(sealed["candidate"], KEY)
            for call in [*counters, prepare.training, recovery.verify, language.run]:
                call.assert_called_once_with()
            self.assertEqual(report.read(recount=True), sealed)
            with self.assertRaises(FileExistsError):
                report.read(seal=True)
            recovery.PIN.write_text('{"weights":"different","parent":"old"}')
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                report.read()
