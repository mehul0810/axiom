"""Exercise only synthetic responses and mocked verdicts on the CPU."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano32_tasks as tasks, nano32_code_cases
from evals.nano32_tasks import BASE, KEY, MODELS


def fixture():
    cases = {"fresh": nano32_code_cases.held(), "30": tasks.old.packet(), "31": tasks.prior.packet(),
             "wording": [r for rows in tasks.wording.variants().values() for r in rows]}
    return {name: (rows, {k: [dict(answer="") for _ in rows]
                          for k in (MODELS if name == "fresh" else (BASE, KEY))})
            for name, rows in cases.items()}


def decisions(rows, arms):
    return dict(positive_controls=24,
                decisions={k: {r["id"]: "rejected" for r in rows if r["suite"] == "code"} for k in arms})


def blank(packets):
    votes = {name: decisions(*data) for name, data in packets.items()}
    prior = {name: record["decisions"].pop(BASE) for name, record in votes.items()
             if name not in tasks.STYLES}
    return votes, prior


class Tasks(unittest.TestCase):
    def test_unlabeled_workers_only(self):
        prompts = ["a prompt"] * 48
        for bad in ([dict(prompt="q", expected="a")] * 48, prompts[:-1], [""] * 48):
            with self.assertRaises(ValueError):
                tasks.generate(KEY, bad)
        with self.assertRaises(ValueError):
            tasks.generate(tasks.old.KEY, prompts)
        with patch.object(tasks.prior, "generate", return_value="generated") as delegate:
            for name in MODELS:
                if name != KEY:
                    self.assertEqual(tasks.generate(name, prompts), "generated")
                    delegate.assert_called_with(name, prompts)

    def test_collect_once_with_no_labels_or_relabeling(self):
        rows = [dict(index=i, answer="", stopped=True, generation_tokens=1, prompt_tokens=2)
                for i in range(48)]
        info = dict(weights="fixture")
        pin = dict(identity=dict(models={KEY: info}), runs={})
        proc = SimpleNamespace(stdout=json.dumps(dict(key=KEY, info=info, rows=rows)))
        cases = nano32_code_cases.held()
        with TemporaryDirectory() as tmp, patch.object(tasks, "RUN", Path(tmp)), \
                patch.object(tasks.subprocess, "run", return_value=proc) as invoke, redirect_stdout(StringIO()):
            self.assertEqual(tasks.once(KEY, "fresh", cases, pin, True), rows)
            self.assertEqual(json.loads(invoke.call_args.kwargs["input"]), [r["prompt"] for r in cases])
            self.assertEqual(tasks.once(KEY, "fresh", cases, pin, False), rows)
            invoke.assert_called_once()
            with self.assertRaisesRegex(ValueError, "Different collection"):
                tasks.once(KEY, "fresh", cases[::-1], pin, False)
            (Path(tmp) / (KEY + ".json")).write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                tasks.once(KEY, "fresh", cases, pin, False)

    def test_both_means_same_function_and_all_losses_are_tracked(self):
        packets = tasks.suites(fixture())
        votes, prior = blank(packets)

        def mark(name, k, i):
            rows, arms = packets[name]
            arms[k][i]["answer"] = "def process(values): return values"
            table = prior[name] if name in prior and k == BASE else votes[name]["decisions"][k]
            table[rows[i]["id"]] = "passed"

        for name, indices in (("contract", (0, 1)), ("request", (1, 2))):
            mark(name, BASE, 3)
            for i in indices:
                mark(name, KEY, i)
        cases, answers = packets["31"]
        i = next(i for i, c in enumerate(cases) if c["suite"] == "two")
        answers[BASE][i]["answer"] = " " + cases[i]["expected"] + "\n"
        answers[KEY][i]["answer"] = "Answer " + cases[i]["expected"]
        for mode in tasks.wording.MODES:
            mark(mode, BASE, 0)
            mark(mode + "_extra", BASE, 0)
        fresh, retention = tasks.scores(packets, votes, prior)
        self.assertEqual(set(fresh["both"]["counts"]), set(MODELS))
        self.assertEqual([fresh[s]["counts"][KEY] for s in ("contract", "request", "both", "code")],
                         [2, 2, 1, 4])
        self.assertEqual(fresh["both"]["raw"]["gains"], 1)
        self.assertEqual(fresh["both"]["raw"]["losses"], 1)
        self.assertEqual(fresh["code"]["raw"]["unit_losses"], 1)
        self.assertEqual(retention["arithmetic31"]["raw"]["lost_ids"], [cases[i]["id"]])
        self.assertEqual(retention["two31"]["raw"]["losses"], 1)
        for name in tasks.wording.MODES:
            self.assertEqual(retention[name]["raw"]["losses"], 1)
            self.assertEqual(retention[name + "_extra"]["raw"]["losses"], 1)

    def test_fail_closed_on_changed_alignment_control_or_admissibility(self):
        data = fixture()
        packets = tasks.suites(data)
        votes, prior = blank(packets)
        cases = data["fresh"][0]
        cases[24], cases[25] = cases[25], cases[24]
        with self.assertRaisesRegex(ValueError, "function pairs"):
            tasks.suites(data)
        votes["31_extra"]["positive_controls"] = 23
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            tasks.scores(packets, votes, prior)
        votes["31_extra"]["positive_controls"] = 24
        votes["contract"]["decisions"][KEY][cases[0]["id"]] = "passed"
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            tasks.scores(packets, votes, prior)
        del votes["contract"]["decisions"][KEY][cases[0]["id"]]
        with self.assertRaisesRegex(ValueError, "Missing"):
            tasks.scores(packets, votes, prior)

    def test_reuse_only_verdicts_bound_to_original_seals_and_probes(self):
        prior, extra, wording = tasks.prior, tasks.extra, tasks.wording
        _, expected = blank(tasks.suites(fixture()))

        def control(name):
            return dict(positive_controls=24, decisions={BASE: expected[name]})

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.multiple(prior, PIN=root/"p", REPORT=root/"r", VERDICTS=root/"v"), \
                    patch.multiple(extra, REPORT=root/"rx", VERDICTS=root/"vx"), \
                    patch.multiple(wording, PIN=root/"pw", REPORT=root/"rw", VERDICTS=root/"vw"):
                tasks.save(prior.PIN, dict(sealed="primary"))
                tasks.save(wording.PIN, dict(sealed="diagnostic"))
                seal = tasks.digest(prior.PIN)
                tasks.save(prior.VERDICTS, dict(first=seal, past=control("30"), fresh=control("31")))
                tasks.save(prior.REPORT, dict(first=seal, verdicts=tasks.digest(prior.VERDICTS)))
                stamp = dict(first=seal, source=tasks.digest(Path(extra.__file__)),
                             primary=tasks.digest(prior.REPORT), verdicts=tasks.digest(prior.VERDICTS),
                             input_digest=tasks.public.digest(extra.lists()))
                tasks.save(extra.VERDICTS, dict(identity=stamp, **control("31_extra")))
                tasks.save(extra.REPORT, dict(**stamp, additional=tasks.digest(extra.VERDICTS)))
                modes = {n: [control(n), control(n+"_extra")] for n in wording.MODES}
                tasks.save(wording.VERDICTS, dict(first=tasks.digest(wording.PIN), votes=modes))
                tasks.save(wording.REPORT, dict(first=tasks.digest(wording.PIN),
                                                verdicts=tasks.digest(wording.VERDICTS)))
                self.assertEqual(tasks.historical_votes(), expected)
                with patch.object(extra, "lists", return_value=[]):
                    with self.assertRaisesRegex(ValueError, "independent"):
                        tasks.historical_votes()
                wording.PIN.write_text("{}")
                with self.assertRaisesRegex(ValueError, "historical"):
                    tasks.historical_votes()

    def test_recount_never_executes_and_preserves_all_probes(self):
        groups = fixture()
        packets = tasks.suites(groups)
        _, prior = blank(packets)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            with patch.multiple(tasks, PIN=root/"pin", REPORT=root/"report", VERDICTS=root/"votes"), \
                    patch.object(tasks, "identity", return_value={}), \
                    patch.object(tasks, "historical_votes", return_value=prior), \
                    patch.object(tasks, "read", return_value=groups), \
                    patch.object(tasks.old, "grade_code", side_effect=decisions) as grader:
                tasks.save(tasks.PIN, dict(identity={}))
                report = tasks.assess(True)
                self.assertEqual((report["positive_controls"], report["retention_controls"]), (48, 168))
                self.assertEqual(report, tasks.assess())
                self.assertEqual(grader.call_count, 9)
                for name, call in zip(packets, grader.call_args_list, strict=True):
                    rows, arms = call.args
                    self.assertEqual(set(arms), set(MODELS) if name in tasks.STYLES else {KEY})
                    if name.endswith("_extra"):
                        self.assertEqual([r["tests"].count("assert ") for r in rows], [64]*24)
                with self.assertRaises(FileExistsError):
                    tasks.assess(True)
                tasks.VERDICTS.write_text("{}")
                with self.assertRaises(ValueError):
                    tasks.assess()


if __name__ == "__main__":
    unittest.main()
