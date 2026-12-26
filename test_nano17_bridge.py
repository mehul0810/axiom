"""The additional trial may reuse only verified, policy-matched answers."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano17_bridge as recovery
from model.nano11.sources import digest
from model.nano17_bridge import runtime


class RecoveryTests(unittest.TestCase):
    def test_identity_and_question_pairs(self):
        data = json.loads(runtime.PIN.read_text())
        self.assertEqual(data["worker"],digest(Path(recovery.worker.__file__)))
        for name,value in data["package"]["code"].items():
            self.assertEqual(digest(runtime.HERE/name),value)
        cases = recovery.fresh17.cases()
        self.assertEqual(len({c["prompt"] for c in cases}),160)
        self.assertEqual(len({c["id"] for c in cases}),160)
        for a,b in zip(cases[::2],cases[1::2],strict=True):
            self.assertEqual(a["suite"],b["suite"])
            self.assertNotEqual(a["expected"],b["expected"])
        if runtime.EXPORT.exists():
            self.assertEqual(runtime.verify(),data)

    def test_deferrals_keep_each_policy(self):
        class Previous:
            mode = None
        actions = runtime.Actions(Previous(),None,None)
        for mode in runtime.trial.MODES:
            self.assertIsNone(actions.propose("What is 2 + 2?",mode))
            self.assertEqual(actions.previous.mode,mode)

    def test_replay_cannot_change_the_answer(self):
        from tempfile import TemporaryDirectory
        cases = [dict(id="x",suite="test",grade="exact",prompt="Who came?",expected="Maya")]
        models,arms = [],[]
        for key,mode,answer in zip(recovery.worker.KEYS,("fixed","adaptive"),("Maya","Lee"),strict=True):
            parent = dict(id="x",answer=answer,finish_reason="stop",generation_tokens=2,prompt_tokens=6)
            models.append(dict(cases=[parent]))
            arms.append(dict(model=key,provenance={"mlx":"test"},mlx="test",mode=mode,
                             cases=[dict(id="x",prompt_tokens=6,action=False)]))
        with TemporaryDirectory() as tmp, patch.object(recovery.worker,"checked",return_value={"mlx":"test"}), \
                patch.object(recovery,"earlier",return_value=models), \
                patch.object(recovery,"output",return_value=Path(tmp)/"test.json"):
            raw = recovery.output("test").with_suffix(".raw.json")
            record = dict(packet=recovery.protocol(cases),arms=arms)
            raw.write_text(json.dumps(record))
            scored = recovery.score("test",cases)
            self.assertEqual([m["passed"] for m in scored[-2:]],[1,0])
            for spoof in (dict(answer="Maya"),dict(prompt_tokens=1),dict(id="z")):
                changed = deepcopy(record)
                changed["arms"][1]["cases"][0].update(spoof)
                raw.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    recovery.score("test",cases)


if __name__=="__main__":
    unittest.main()
