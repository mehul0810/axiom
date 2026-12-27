"""CPU-only regression cases for the Nano 3.0 replay boundary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from evals import nano30_replay as replay, nano30_replay_grades as grades
from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER


class Nano30Replay(unittest.TestCase):
    def test_full_decoder_with_prompt_and_padding_ignored_only(self):
        # Identical answer and EOS locations are required despite varying prompt lengths.
        rows = [(5, "x", 3, [BOS, USER, ASSISTANT, 8, EOS]),
                (1, "x", 4, [BOS, USER, 9, ASSISTANT, 9, 7, EOS]),
                (2, "x", 3, [BOS, USER, ASSISTANT, 9, EOS]),
                (4, "x", 3, [BOS, USER, ASSISTANT, 9, EOS])]

        def decoder(tokens):
            self.assertEqual(tokens.shape, (4, 31))
            predicted = np.zeros_like(tokens)
            predicted[0, 2:4] = [8, EOS]
            predicted[1, 3:6] = [9, 7, EOS]
            predicted[2, 2:4] = [9, 7]   # Wrong stop
            predicted[3, 2:4] = [8, EOS]  # Wrong first token
            return np.eye(260, dtype=np.float32)[predicted], None

        self.assertEqual(replay.exact_sequences(np, decoder, rows, Mock()), [1, 5])
        with self.assertRaisesRegex(ValueError, "Malformed"):
            replay.exact_sequences(np, decoder, [(0, "x", 2, [BOS, USER, 8, EOS])], Mock())
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            replay.exact_sequences(np, lambda tokens: (tokens[:, :1], None), rows, Mock())

    def test_prompt_only_and_unmodified_worker(self):
        row = dict(id="a", prompt="Example")
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            replay.worker.run([dict(row, expected="private")], replay.KEY)
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            replay.worker.run([row], "other")
        identity = dict(weights="w", parent="p")
        answer = dict(id="a", answer="ok", route="language", prompt_tokens=5,
                      generation_tokens=3, finish_reason="stop")
        metrics = dict(peak_mlx_bytes=1024, generation_seconds=1.2, tokens_including_stops=3)
        arm = dict(model=replay.KEY, identity=identity, cases=[answer], metrics=metrics)
        stamp = dict(model=identity)
        replay.validate([row], arm, stamp)
        for change in [dict(identity=dict(identity, parent="different")),
                       dict(cases=[dict(answer, route="reader")]),
                       dict(cases=[dict(answer, id="b")]),
                       dict(metrics=dict(metrics, generation_seconds=np.nan)),
                       dict(metrics=dict(metrics, tokens_including_stops=2))]:
            with self.assertRaises(ValueError):
                replay.validate([row], dict(arm, **change), stamp)

    def test_partial_collection_never_regenerates_completed_arm(self):
        with TemporaryDirectory() as root, patch.object(replay, "RUN", Path(root)):
            pin = dict(identity=dict(version=1), runs={})
            run = Mock(return_value={"x": 1})
            for collect in (True, True, False):
                self.assertEqual(replay.once("test", run, pin, collect), {"x": 1})
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                replay.once("test", run, dict(pin, identity=dict(version=2)), True)
            (Path(root) / "test.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                replay.once("test", run, pin, False)
            run.assert_called_once_with()

    def test_reuse_requires_exact_tests_and_answers_and_no_grading_on_recount(self):
        item = ("code", dict(tests=[1]), "answer")
        original = ({"left": item}, {"left": True})
        current = dict(same=item, other=("code", dict(tests=[2]), "answer"))
        with TemporaryDirectory() as root, patch.object(grades, "VERDICTS", Path(root) / "votes.json"):
            with patch.object(grades.trial.execution, "verdicts", return_value=dict(
                    answers=dict(other=False), distinct=1)) as isolated:
                votes, record = grades.decisions(current, original, {}, True, None)
                self.assertEqual(votes, dict(same=True, other=False))
                self.assertEqual((record["reused"], record["graded"]), (1, 1))
                self.assertEqual(grades.decisions(current, original, {}, False, record), (votes, record))
                with self.assertRaisesRegex(ValueError, "Different sandbox"):
                    grades.decisions(dict(current, same=("code", item[1], "changed")),
                                     original, {}, False, record)
                isolated.assert_called_once_with({"other": current["other"]})

    def test_protected_and_candidate_model_slots_are_distinct(self):
        slots = {grades.trial.BASE: 3, grades.trial.KEY: 8, "peer": 7}
        scores = dict(transfer=dict(counts=slots), categories={})
        history = dict(before=10, groups={"a": dict(before=10)}, prose=dict(before=4.1))
        published = dict(scores={"categories": {}}, retention=dict(
            after=10, groups={"a": dict(after=10)}, prose=dict(after=4.1)))
        report = dict(scores=scores, retention=history)
        prior = dict(scores=dict(counts={grades.prior.KEY: 3, "peer": 7}))
        with TemporaryDirectory() as root, patch.object(grades.prior, "CHECK", Path(root)/"prior.json"):
            grades.prior.CHECK.write_text(json.dumps(prior))
            grades.verify_prior(report, published)
            self.assertEqual(grades.shared.names(scores, replay.KEY)["transfer"]["counts"],
                             {"nano-2.9": 3, "nano-3.0": 8, "peer": 7})
            slots[grades.trial.BASE] = 8
            with self.assertRaisesRegex(ValueError, "Changed reference"):
                grades.verify_prior(report, published)


if __name__ == "__main__":
    unittest.main()
