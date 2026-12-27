"""CPU-only regression checks for the standalone reading study."""
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest

import numpy as np

from evals import reading_audit as audit, reading_cases as data, reading_collect as study
from evals import reading_grades as grades, reading_scores as scores, reading_signal as signal
from evals import reading_learning as learning
from evals import reading_report
from evals import reading_worker as worker
from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER
from model.nano11.sources import digest
from model.nano_lab import reading_fit


TEXT = ("Indigo was the winner of the first race. Coral came in second. "
        "Ivory and Olive waited together for the rest of the team.")
REVERSE = TEXT.replace("Indigo", "X").replace("Coral", "Indigo").replace("X", "Coral")
QUESTION = "Which team won?"
OPTIONS = ["Olive", "Coral", "Ivory", "Indigo"]
PAIR = ("literal", TEXT, QUESTION, "Indigo", REVERSE, QUESTION, "Coral", OPTIONS)


def response(answer, probs):
    return dict(scores=probs, answer=answer, control=[-2, -1, -3, -4],
                rank=[2, 1, 3, 4], lengths=[1]*4)


class ReadingStudy(unittest.TestCase):
    def test_saved_report_identifies_denominators_and_replay_direction(self):
        out = StringIO()
        with redirect_stdout(out):
            reading_report.report()
        text = out.getvalue()
        self.assertIn("Saved aggregate scores only", text)
        self.assertIn("Ranked/120", text)
        self.assertIn("Public/143", text)
        self.assertRegex(text, r"Total\s+nano-2.9\s+copy\s+Gains\s+Losses")
        self.assertRegex(text, r"Teacher-forced\s+2176\s+1063\s+1059\s+30\s+34")

    def test_committed_packets_and_aggregate_decision_without_weights(self):
        packets = data.read()
        dev, train, blind = (json.loads(study.PINS[k].read_text())
                             for k in ("baseline", "training", "comparison"))
        fit = json.loads(reading_fit.PIN.read_text())
        replay = json.loads(grades.replay.PIN.read_text())["identity"]
        regression = json.loads(grades.REPORT.read_text())
        self.assertEqual(scores.decision(dev["results"][study.KEY]), fit["objective"])
        chosen = study.select(train["results"])
        for report in (train, blind, replay, regression):
            self.assertEqual(chosen, report["selected"])
        self.assertEqual(set(blind["results"]), set((*study.DEV, *study.TRIALS, *worker.PEERS)))
        for key in study.TRIALS:
            self.assertEqual(fit["arms"][key]["weights"], blind["models"][key]["weights"])
        self.assertEqual(replay["weights"], fit["arms"][chosen]["weights"])
        for target, source in ((blind, study.PINS["training"]), (regression, grades.replay.PIN)):
            self.assertEqual(target["files"]["evals/"+source.name], digest(source))
        for report in (dev, train, blind):
            for result in report["results"].values():
                self.assertEqual(result["total"], len(packets[report["split"]]))
                delta = result["passage"]
                self.assertEqual(result["ranked"]["correct"]-result["no_passage"]["correct"],
                                 delta["gains"]-delta["losses"])
        for row in regression["scores"].values():
            self.assertEqual(row["counts"][chosen]-row["counts"][study.KEY],
                             row["raw"]["gains"]-row["raw"]["losses"])
        history = regression["history"]
        self.assertEqual(history["after"]-history["before"], history["gains"]-history["losses"])
        for report, reference, field in ((learning.REPORT, reading_fit.PIN, "fit"),
                                         (signal.REPORT, study.PINS["comparison"], "comparison")):
            self.assertEqual(json.loads(report.read_text())[field], digest(reference))

    def test_only_unlabeled_alternatives_reach_worker(self):
        rows = data.pair(PAIR)
        messages = study.unlabeled(rows)
        for row in messages:
            self.assertEqual(set(row), {"choices", "prompt", "control"})
            self.assertEqual(row["choices"], sorted(OPTIONS))
            self.assertEqual(row["control"], data.prompt("", QUESTION))
            self.assertTrue(row["prompt"].endswith(row["control"]))
            self.assertFalse(any(word in row["control"] for word in OPTIONS))
        with self.assertRaises(ValueError):
            worker.run("unknown", rows)
        with self.assertRaises(ValueError):
            study.validate(study.KEY, dict(identity={}, model=study.KEY, rows=[dict(index=2)]), 1)

    def test_pair_rejects_other_edits_repeats_and_leaks(self):
        for index, edit in [(4, TEXT), (4, REVERSE+" Extra."), (6, "Indigo"),
                            (7, OPTIONS[:3]), (7, ["Indigo", "Coral", "Olive", "olive"]),
                            (1, TEXT+" Olive."), (2, "Did Olive win?")]:
            item = list(PAIR)
            item[index] = edit
            with self.subTest(index=index, edit=edit), self.assertRaises(ValueError):
                data.pair(item)
        changed = (*PAIR[:4], TEXT, "Which team came second?", *PAIR[6:])
        self.assertEqual(data.pair(changed)[0]["change"], "question")

    def test_log_likelihood_matches_scalar_autoregression(self):
        mx = SimpleNamespace(array=np.array, float32=np.float32, take_along_axis=np.take_along_axis,
                             logsumexp=lambda x, axis: np.logaddexp.reduce(x, axis=axis),
                             eval=lambda *args: None)
        table = np.random.default_rng(42).normal(size=(8, 8))
        prefix, choices = [1, 2, 5], [[7], [1, 2], [1, 6, 4], [0, 4, 4, 2]]
        means, ranks = worker.likelihood(mx, lambda x: table[x], prefix, choices)
        for choice, mean, rank in zip(choices, means, ranks, strict=True):
            terms = []
            for last, token in zip([prefix[-1]]+choice[:-1], choice, strict=True):
                terms.append(np.log(np.exp(table[last, token])/np.exp(table[last]).sum()))
            self.assertAlmostEqual(mean, np.mean(terms), places=5)
            self.assertEqual(rank, 1+sum(table[5] > table[5, choice[0]]))
        for invalid in (choices[:3], choices[:3]+[[]], choices[:3]+[[2]*33], [[1]]*4):
            with self.assertRaises(ValueError):
                worker.layout(prefix, invalid)

    def test_count_pairs_and_ties_without_credit_for_a_repeated_answer(self):
        rows = data.pair(PAIR)
        a = response(" Indigo\n", [-2, -1, -3, -4])
        b = response("Coral!", [-1, -2, -3, -4])
        first = scores.report(rows, [a, a])
        self.assertEqual(first["ranked"]["unchanged"], 1)
        self.assertEqual(first["ranked"]["both"], 0)
        self.assertEqual(first["ranked"]["ci95_pct"], [50, 50])
        self.assertEqual(first["adjusted"]["ties"], 2)
        final = scores.report(rows, [a, b])
        self.assertEqual(final["ranked"]["both"], 1)
        self.assertEqual(final["exact"]["correct"], 1)
        self.assertEqual(final["outside_options"], 1)
        self.assertEqual(final["passage"]["ci95_pp"], [50, 50])
        self.assertEqual(scores.compare(rows, [a, b], [a, a])["ranked"]["losses"], 1)
        self.assertIsNone(scores.choose(OPTIONS, [-1, -1, -3, -4]))
        with self.assertRaises(ValueError):
            scores.choose(OPTIONS, [np.nan, 1, 2, 3])

    def test_decision_and_selection_gates(self):
        def result(n=40, pairs=8, control=32, exact=0):
            return dict(total=80, ranked=dict(correct=n, both=pairs),
                        no_passage=dict(correct=control), exact=dict(correct=exact))
        self.assertEqual(scores.decision(result()), "copy")
        for row in [result(n=39), result(pairs=7), result(control=33)]:
            self.assertEqual(scores.decision(row), "contrast")
        for alternative in [result(pairs=9, n=30), result(n=41), result(exact=1)]:
            self.assertEqual(study.select(dict(copy=result(), contrast=alternative)), "contrast")
        self.assertEqual(study.select(dict(contrast=result(), copy=result())), "copy")

    def test_paired_signal_ignores_fixed_word_bias(self):
        rows = data.pair(PAIR)
        a = [-1, -4, -3, -4]
        b = [-1, -5, -3, -4]
        self.assertEqual(signal.direction(*rows, a, b), 1)
        self.assertEqual(signal.direction(*rows, b, a), -1)
        self.assertEqual(signal.direction(*rows, b, b), 0)
        self.assertEqual(signal.sign_test([1]*6+[0])["p_two_sided"], .03125)
        self.assertEqual(signal.sign_test([1]*60)["p_two_sided"], 2**-59)
        self.assertEqual(signal.sign_test([0])["p_two_sided"], 1)
        with self.assertRaises(ValueError):
            signal.analyze(rows, [])

    def test_raw_replay_pairing_and_historical_slots(self):
        good = dict(id="a", prompt_tokens=12, route="language")
        grades.matches([good], [good])
        for change in [dict(id="b"), dict(prompt_tokens=11), dict(route="reader")]:
            with self.assertRaises(ValueError):
                grades.matches([good], [dict(good, **change)])
        self.assertEqual(grades.names(dict(counts={grades.trial.BASE: 2, grades.trial.KEY: 1}), "copy"),
                         dict(counts={"nano-2.9": 2, "copy": 1}))

    def test_training_fit_does_not_credit_a_tie_or_reversed_preference(self):
        result = learning.summary([[1, 2, 2, 1], [2, 3, 2, 4], [1, 1, 4, 2]])
        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["ties"], 1)
        self.assertEqual(result["both"], 1)
        self.assertEqual(result["direction"], 1)
        self.assertAlmostEqual(learning.summary([[1, 1, 1, 1]])["mean_ranking_loss"], np.log(2), places=6)
        for bad in ([], [[1, 2]], [[0, np.inf, 1, 2]]):
            with self.assertRaises(ValueError):
                learning.summary(bad)

    def test_independent_frame_and_group_check(self):
        tok = SimpleNamespace(encode=lambda s: list(s.encode()))
        seq = np.array([BOS, USER, 81, ASSISTANT, 65, EOS])
        group = ("demo", [("Q", "A")]*4)
        self.assertEqual(audit.validate_batch(tok, [group], [[seq]*4]), (4, 4))
        for bad in (seq[1:], np.append(seq, 65), np.insert(seq, 4, 65)):
            with self.assertRaises(ValueError):
                audit.validate_batch(tok, [group], [[seq, seq, seq, bad]])
        with self.assertRaises(ValueError):
            audit.validate_batch(tok, [("x", [("Q", "A")]*n) for n in (3, 5)], [[seq]*4]*2)


if __name__ == "__main__":
    unittest.main()
