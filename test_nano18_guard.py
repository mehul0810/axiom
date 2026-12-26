"""The optional guard can only restore a frozen fallback, never introduce an answer."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import guard18_cases,nano18_guard
from model.nano11.sources import digest
from model.nano18 import guard,runtime


class GuardTests(unittest.TestCase):
    def test_reading_is_not_synthesis(self):
        trial = Mock()
        net = guard.Decoder(trial)
        single = "Write a function.\ndef alpha(n): return n + 1"
        multiple = ("Which function adds one?\n"+single.split("\n")[1]+
                    "\ndef beta(n): return n - 1\nReturn just the function name.")
        for route in ("lookup","parent","calls","language","programs"):
            choice = (route,"alpha" if route in runtime.READERS else None)
            trial.decide.return_value = choice
            self.assertEqual(net.decide(single),choice)
            expected = ("parent",None) if route in ("programs","language") else choice
            self.assertEqual(net.decide(multiple),expected)
        self.assertIs(net.parent,trial.parent)
        self.assertIs(net.language,trial.language)

    def test_replay_must_match_exact_path(self):
        case = {"id":"counter","prompt":"def a(): pass\ndef b(): pass"}
        original = {"id":"counter","route":"programs","prompt_tokens":12}
        row = dict(original,trial="programs",route="parent")
        self.assertTrue(nano18_guard.check_route(case,row,original))
        with self.assertRaises(ValueError):
            nano18_guard.check_route(case,dict(row,route="programs"),original)
        response = dict(answer="a",finish_reason="stop",generation_tokens=2)
        with self.assertRaises(ValueError):
            nano18_guard.check_answer({"guarded":response},dict(response,answer="b"))

    def test_independent_pairs_and_pins(self):
        rows = guard18_cases.cases()
        self.assertEqual(len({r["prompt"] for r in rows}),24)
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            names = runtime.lookup.DECL.findall(a["prompt"])
            self.assertEqual(names,runtime.lookup.DECL.findall(b["prompt"]))
            self.assertEqual(set(names),{a["expected"],b["expected"]})
            self.assertNotEqual(a["expected"],b["expected"])
        pin = json.loads(guard.PIN.read_text())
        self.assertEqual(pin,dict(source=digest(Path(guard.__file__)),trial=digest(runtime.PIN)))
