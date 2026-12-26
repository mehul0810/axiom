"""CPU-only history checks. No model weights or current holdout required."""
import json
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import nano26_history as history


def reply(answer, count=3):
    return history.worker.completion(answer, True, count, "fallback")


def task(name, key, prompt="Which parcel?"):
    return name, dict(id=key, prompt=prompt, suite="instruction", form="literal", expected="red")


def change(item, before, after, index=0):
    name, c = item
    tokens = history.nano.prompt_ids(history.nano.Tokenizer(), c["prompt"], history.cap(c))
    row = dict(index=index, id=c["id"], prompt_tokens=len(tokens),
               before=reply(before), after=reply(after))
    return name, c, row


def baseline():
    return dict(pending=0, losses=0, lost_ids=[],
                suites={history.BASE: {"ifeval": 2}, history.trial.QWEN: {"ifeval": 3}})


class Replay(TestCase):
    def test_rejected_proposals_still_required(self):
        tasks = [task("reader-confirm", "same"), task("format", "same", "Only the color."),
                 task("extra", "rephrased-8", "Repeat the color.")]
        rows = [change(tasks[1], "blue", "red", 1)[2], change(tasks[2], "red", "red", 2)[2]]
        count = 3 + len(history.nano.Tokenizer().encode("red")) + 1
        rows[0]["after"] = history.worker.completion("red", True, count, "evidence")
        policy = Mock()
        policy.propose.side_effect = lambda text: None if text == tasks[0][1]["prompt"] else "red"
        policy.apply.side_effect = lambda tok, draft, choice, limit: (
            draft if draft[0] == choice else (choice, True, count, "evidence"))
        self.assertEqual(history.replay(tasks, rows, policy), [(*tasks[1], rows[0])])
        self.assertEqual([call.args[-1] for call in policy.apply.call_args_list], [384, 160])
        for broken in (rows[:1], rows[1:], rows[::-1], rows + rows[:1],
                       [dict(rows[0], after=reply("blue")), rows[1]],
                       [dict(rows[0], index=True), rows[1]],
                       [rows[0], dict(rows[1], before=reply("red", 161))]):
            with self.assertRaises(ValueError):
                history.replay(tasks, broken, policy)
        count -= 1
        rows[0]["after"]["generation_tokens"] = count
        with self.assertRaisesRegex(ValueError, "cumulative"):
            history.replay(tasks, rows, policy)

    def test_worker_rejects_grading_material(self):
        with self.assertRaises(ValueError):
            history.run([task("format", "case")[1]])

    def test_archived_draft_and_replacement_cost_survive_a_rejected_proposal(self):
        c = dict(id="test", group="retention", prompt="Which color?")
        earlier = {"extra": [dict(id=c["id"], route="inherit")]}
        action = dict(id=c["id"], before=reply("red", 7),
                      after=history.worker.completion("blue", True, 2, "grounded"))
        saved = json.dumps(dict(actions={"extra": [action]}))
        old = dict(action["after"], generation_tokens=9)
        attempt = ("extra", c, dict(before=old, after=old))
        with (patch.object(history.previous, "history", return_value=earlier),
              patch.object(history.public_worker, "verified", return_value=saved)):
            archive = history.prior_answers({"extra": [c]}, [attempt])
            self.assertEqual(archive["extra", "test"]["generation_tokens"], 9)
            old["route"] = "fallback"
            with self.assertRaisesRegex(ValueError, "Prior answer"):
                history.prior_answers({"extra": [c]}, [attempt])

    def test_recount_rejects_tampering_and_wrong_packet_before_replay(self):
        target = Mock()
        target.read_bytes.return_value = b'{"identity": {}, "packet": "other"}'
        with (patch.object(history, "path", return_value=target),
              patch.object(history, "inputs", return_value={}),
              patch.object(history, "replay") as replay):
            with self.assertRaisesRegex(ValueError, "digest"):
                history.recount({}, "wrong")
            with patch.object(history.public_worker, "verified", return_value=target.read_bytes()):
                with self.assertRaisesRegex(ValueError, "identity"):
                    history.recount({"model": "different"}, "sha")
                with self.assertRaisesRegex(ValueError, "tasks"):
                    history.recount({}, "sha")
            replay.assert_not_called()

    def test_collection_is_one_time_and_ungraded(self):
        groups = {"format": [task("format", "test")[1]]}
        target = Mock()
        target.exists.side_effect = [False, True]
        with (patch.object(history, "path", return_value=target),
              patch.object(history, "inputs", return_value=groups),
              patch.object(history.runner, "invoke", return_value=[]) as invoke,
              patch.object(history, "grade_one") as grade,
              patch.object(history, "save") as save):
            self.assertIs(history.collect({"model": "test"}), target)
            with self.assertRaises(FileExistsError):
                history.collect({"model": "test"})
            invoke.assert_called_once_with(history, groups["format"], "history")
            self.assertEqual(save.call_args.args[1]["packet"], history.public.digest(history.packet(groups)))
            grade.assert_not_called()


class Grades(TestCase):
    def test_new_and_historical_losses_are_not_offset(self):
        tasks = [task("reader-confirm", "same"), task("format", "same"),
                 ("extra", dict(id="earlier", group="retention", prompt="Color", expected="red"))]
        changes = [change(tasks[0], "red", "blue"), change(tasks[1], "blue", "red"),
                   change(tasks[2], "blue", "red")]
        old = dict(baseline(), losses=1, lost_ids=[["retention", "earlier"]])
        result = history.summarize(tasks, changes, old, {})
        self.assertEqual(result["lost_ids"], [["reader-confirm", "same"]])
        self.assertEqual((result["gains"], result["losses"]), (2, 1))
        self.assertEqual(result["inherited_lost_ids"], result["repaired_ids"])
        self.assertEqual(result, json.loads(json.dumps(result)))
        with self.assertRaises(ValueError):
            history.summarize(tasks, changes, dict(old, losses=0), {})

    def test_blind_reply_needs_review(self):
        case = ("extra", dict(id="1", prompt="Test", previous="A", passed=True, group="daily"))
        result = history.summarize([case], [change(case, "A", "B")], baseline(), {})
        self.assertEqual(result["pending_ids"], [["daily", "1"]])
        self.assertEqual((result["pending"], result["losses"], result["gains"]), (1, 0, 0))

    def test_public_delta_is_per_suite(self):
        case = ("holdout", dict(id="1", prompt="Test", suite="ifeval"))
        with patch.object(history.grades.previous.holdout18, "grade", side_effect=[True, False]):
            result = history.summarize([case], [change(case, "A", "B")], baseline(), {})
        self.assertEqual(result["suites"][history.KEY]["ifeval"], 1)
        self.assertEqual(result["public"][history.BASE], 2)
        self.assertEqual(result["public"][history.trial.QWEN], 3)

    def test_verified_code_recount_never_executes_submissions(self):
        case = ("new-broad", dict(id="1", prompt="Test", suite="implementation"))
        entry = change(case, "A", "B")
        votes = {history.public.digest(entry): [True, False]}
        saved = json.dumps(dict(history="first", votes=votes))
        with (patch.object(history, "path", return_value=Path("history.json")),
              patch.object(history.public_worker, "verified", return_value=saved) as read,
              patch.object(history, "grade_one") as run):
            result, sha = history.code_grades([entry], {}, "first", False, "saved")
            read.assert_called_once_with(Path("history-code.json"), "saved")
            self.assertEqual(sha, "saved")
            self.assertEqual(history.summarize([case], [entry], baseline(), result)["losses"], 1)
            with self.assertRaises(ValueError):
                history.code_grades([change(case, "A", "C")], {}, "first", False, "saved")
            run.assert_not_called()

    def test_grade_reuses_parent_code_verdict_and_cannot_overwrite(self):
        case = ("unseen", dict(id="1", prompt="Test", suite="implementation"))
        entry = change(case, "A", "B")
        archive = {("unseen", "1"): dict(passed=True)}
        target = Mock()
        target.with_name.return_value.exists.side_effect = [False, True]
        saved = {}
        with (patch.object(history, "path", return_value=target),
              patch.object(history, "grade_one", return_value=False) as run,
              patch.object(history, "save", side_effect=lambda _, record: saved.update(record)),
              patch.object(history, "digest", return_value="sha"),
              patch.object(history.public_worker, "verified", side_effect=lambda *_: json.dumps(saved))):
            votes, sha = history.code_grades([entry], archive, "first", True, None)
            self.assertEqual((list(votes.values()), sha), ([[True, False]], "sha"))
            with self.assertRaises(FileExistsError):
                history.code_grades([entry], archive, "first", True, None)
            run.assert_called_once_with("unseen", case[1], entry[2]["after"], {})
