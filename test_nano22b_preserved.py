"""Preserved preview uses the original generator unless a whole phrase chain fits."""
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from evals import nano22b_preserved as replay
from model.nano22 import __main__ as preview, preserved


class IsolatedChanges(unittest.TestCase):
    def test_unchanged_generator_and_mapping_integrity(self):
        net = SimpleNamespace(language=object(), previous=object())
        pin = json.loads(preserved.trial.PIN.read_text())
        parent = {"weights":pin["identity"]["parent"]}
        with (patch.object(preserved.runtime,"load",return_value=net),
              patch.object(preserved.runtime,"verify", return_value=parent),
              patch.object(Path,"read_text", side_effect=[json.dumps(pin), "{}", json.dumps(pin)]),
              patch.object(preserved,"digest",side_effect=[
                  pin["identity"]["sources"]["model/nano22/phrases.py"],pin["arms"]["balanced"]["phrases"]])):
            decoder = preserved.load()
            self.assertIs(decoder.language, net.language)
            self.assertIs(decoder.previous, net.previous)
        with (patch.object(preserved.runtime,"load",return_value=net),
              patch.object(preserved.runtime,"verify",return_value=parent),
              patch.object(Path,"read_text",side_effect=[json.dumps(pin), "{}"]),
              patch.object(preserved,"digest",side_effect=[
                  pin["identity"]["sources"]["model/nano22/phrases.py"],"different"])):
            with self.assertRaisesRegex(ValueError, "mapping"):
                preserved.load()

    def test_unexpected_old_route_fails_closed(self):
        net = Mock()
        net.decide.return_value = ("program", "new")
        with patch.object(replay.runtime.Decoder,"decide",return_value=("header","def f(x):")):
            with self.assertRaisesRegex(ValueError, "independent"):
                replay.unchanged(net, replay.nano.Tokenizer(), ["an earlier request"], Mock(), 384)

    def test_replayed_header_must_match_the_frozen_answer_and_limit(self):
        net, planner = Mock(), Mock()
        planner.return_value.check.return_value.max_tokens = 384
        net.decide.return_value = ("header", "def f(x):")
        request = dict(id="t",prompt="Some code")
        old = dict(id="t",route="header",answer="original",finish_reason="stop",generation_tokens=8)
        trial = dict(old,answer="changed")
        args = (None,net,replay.nano.Tokenizer(),[request],[old],[trial],planner)
        with patch.object(replay.runtime,"generate_counted") as run:
            run.return_value = ("original",True,8,"header")
            self.assertEqual(replay.compare(*args)["specialist"],0)
            for answer in (("changed",True,8,"header"),("original",True,9,"header")):
                run.return_value = answer
                with self.assertRaisesRegex(ValueError,"frozen"):
                    replay.compare(*args)
            net.decide.return_value = ("program","changed")
            trial["route"] = "phrases"
            run.return_value = ("changed",True,8,"program")
            self.assertEqual(replay.compare(*args)["specialist"],1)

    def test_preview_modes_are_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            preview.main(["--raw", "--trial", "x"])

    def test_only_explicit_modes_load_the_updated_generator(self):
        planner = Mock()
        planner.return_value.check.return_value.max_tokens = 384
        with (patch.object(preview,"Planner",return_value=planner),
              patch.object(preview,"model_session",return_value=contextlib.nullcontext()),
              patch.dict(sys.modules,{"mlx":Mock(),"mlx.core":Mock()}),
              patch.object(preview.preserved,"load") as retained,
              patch.object(preview.experiment,"load") as experiment,
              patch.object(preview.runtime,"generate_counted",return_value=("reply",True,2,"language")) as generate,
              contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO())):
            preview.main(["hello"])
            retained.assert_called_once_with()
            experiment.assert_not_called()
            self.assertIs(generate.call_args.args[1], retained.return_value)
            for option in ("--trial","--raw"):
                preview.main([option, "hello"])
                experiment.assert_called_with(raw=option=="--raw")
                self.assertEqual(generate.call_args.kwargs["raw"],option=="--raw")
                self.assertIs(generate.call_args.args[1],experiment.return_value)
            retained.assert_called_once_with()

    def test_no_previous_success_was_swapped_away(self):
        record = json.loads(replay.REPORT.read_text())
        self.assertEqual(record["files"],replay.evidence())
        self.assertEqual(record["inherited"],dict(retention=3992,rephrased=58,previous_dev=768,pilot_dev=240))
        self.assertEqual(record["losses"],0)
        results = json.loads(replay.review.grades.REPORT.read_text())
        self.assertEqual(set(record["groups"]),set(replay.review.grades.SIZES))
        for name, entry in record["groups"].items():
            self.assertEqual(entry["losses"],0)
            self.assertEqual(entry["total"],results[name]["total"])
            self.assertEqual(entry["passed"],results[name]["counts"][entry["matches"]])
            self.assertEqual(entry["passed"]-entry["gains"],results[name]["counts"][replay.collect.PARENT])
        self.assertEqual(record["groups"]["dev-program"]["specialist"],118)
        self.assertEqual(record["groups"]["dev-program"]["gains"],97)
