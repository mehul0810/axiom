"""Offline guards for the two isolated continuation experiments."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano22 as review
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano22 import prepare,train


class DataContract(unittest.TestCase):
    def test_exact_uses_whole_pairs_once(self):
        tok = Tokenizer()
        units = [[("x",str(i),"a"),("x",str(i+1),"b")] for i in range(0,12,2)]
        result = prepare.exact(units,16,tok,42)
        self.assertEqual(len(result),8)
        self.assertEqual(len(set(result)),len(result))
        self.assertEqual(prepare.exact(units,16,tok,42),result)
        for pair in prepare.previous.units(result,2):
            self.assertIn(pair,units)
        for budget in (13,32):
            with self.assertRaises(ValueError):
                prepare.exact(units,budget,tok,42)

    def test_reserve_drops_whole_unit(self):
        held = prepare.previous.Filter({"give 12 values"})
        rows = [("family","Give 76 values","a"),("family","Give a list","b")]
        self.assertFalse(prepare.eligible(rows,"instruction",held,set()))
        with self.assertRaises(ValueError):
            prepare.eligible(rows[:1],"instruction",held,set())
        with self.assertRaises(ValueError):
            prepare.eligible([rows[0],rows[0]],"instruction",held,set())
        rows = [("family","Never train on this","a"),("family","Another","b")]
        self.assertFalse(prepare.eligible(rows,"instruction",held,{"never train on this"}))

    def test_structure_ignores_spelling_and_literals_only(self):
        a = prepare.structure("def f(x): return x+3")
        self.assertEqual(a,prepare.structure("def longer(number): return number+10"))
        self.assertNotEqual(a,prepare.structure("def g(x): return x*3"))

    def test_controls_and_records_are_pinned(self):
        self.assertIn("evals/nano22_controls.py",prepare.sources())
        with tempfile.TemporaryDirectory() as tmp,patch.object(prepare,"DATA",Path(tmp)):
            file = Path(tmp)/"records.json"
            file.write_text("{}")
            source = prepare.sources()
            source["evals/nano22_controls.py"] = "different"
            (Path(tmp)/"manifest.json").write_text(json.dumps(dict(source=source,records=digest(file))))
            with self.assertRaisesRegex(ValueError,"Changed pilot"):
                prepare.read()

    def test_fit_integrity(self):
        fit = json.loads(train.PIN.read_text())
        self.assertEqual(fit["data"]["source"],prepare.sources())
        for file,sha in fit["identity"]["implementation"].items():
            self.assertEqual(digest(prepare.ROOT/file),sha)
        self.assertEqual(len({fit["identity"]["parent"],*(r["sha256"] for r in fit["arms"].values())}),3)
        for arm in prepare.ARMS:
            rows = fit["data"]["summary"][arm]
            self.assertEqual({k:v["targets"] for k,v in rows.items()},prepare.BUDGET)
            self.assertEqual(fit["arms"][arm]["targets"],155648)
        self.assertEqual(fit["data"]["checks"]["checks"],35760)


class ExperimentChecks(unittest.TestCase):
    def test_frozen_counts_and_recommendation(self):
        saved = json.loads(review.REPORT.read_text())
        retention = json.loads(review.RETENTION.read_text())
        for path in (review.collect.PINS,review.GRADES,review.RETENTION,train.PIN,
                     review.controls.PINS,review.previous.RESULTS,Path(review.__file__)):
            self.assertEqual(saved["files"][path.name],digest(path))
        self.assertEqual(review.decide(saved,retention["retention"]),saved["decision"])
        verdicts = json.loads(review.GRADES.read_text())
        self.assertEqual(verdicts["count"],664)
        self.assertEqual(verdicts["first"],digest(review.collect.PINS))
        baseline = json.loads(review.previous.RESULTS.read_text())
        for k in review.HISTORY:
            self.assertEqual(saved[k]["counts"][review.BASE],baseline[k]["counts"][review.BASE])
        for key in review.collect.ARMS:
            self.assertGreaterEqual(saved["dev-program"]["function_names"][key],
                                    saved["dev-program"]["counts"][key])
        self.assertIn(review.previous.public_table(baseline),(prepare.HERE/"RESULTS.md").read_text())

    def test_frozen_mode(self):
        tok = Tokenizer()
        q = "List three cities."
        cases = [dict(id="one",prompt=q)]
        row = dict(id="one",answer="test",prompt_tokens=len(tok.encode(q))+3,
                   finish_reason="stop",generation_tokens=1)
        fit = dict(identity=dict(parent="one"))
        record = dict(model=review.BASE,weights="one",cases=[row])
        validate = review.collect.validate
        self.assertEqual(validate(review.BASE,record,cases,fit,tok),[row])
        for key,value in (("id","two"),("finish_reason","length"),("prompt_tokens",4),("generation_tokens",385)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate(review.BASE,dict(record,cases=[dict(row,**{key:value})]),cases,fit,tok)
        for other in (dict(cases=[]),dict(model="repeat"),dict(weights="two")):
            with self.assertRaises(ValueError):
                validate(review.BASE,dict(record,**other),cases,fit,tok)

    def test_json_order_and_types(self):
        same = review.same_values
        expected = [{"a":1,"b":[2,3]}]
        self.assertTrue(same(json.dumps([{"b":[2,3],"a":1}])+"\n",expected))
        for wrong in ([{"a":True,"b":[2,3]}],[{"a":1,"b":[3,2]}],[{"a":1.,"b":[2,3]}]):
            self.assertFalse(same(json.dumps(wrong)+"\n",expected))
        self.assertFalse(same("noise\n"+json.dumps(expected)+"\n",expected))
        self.assertFalse(same("malformed",expected))
        with patch.object(review,"run_isolated",side_effect=RuntimeError("No isolation")):
            with self.assertRaisesRegex(RuntimeError,"No isolation"):
                review.executed("pass","def f(s): pass",[([1],2)]*10)

    def test_syntax_analysis_only_parses_first_responses(self):
        from evals.nano22_syntax import analyze
        cases = [dict(id=i,suite="dev-program",expected="def f(x): return x") for i in range(3)]
        answers = [dict(id=i,answer=s,finish_reason="stop") for i,s in enumerate((
            "def f(x): raise RuntimeError()", "def f(x", "def g(y):\n    for i in y: pass"))]
        self.assertEqual(analyze(cases,answers),
                         dict(total=3,truncated=0,one_function=2,requested_name=1,same_parameters=1,loops=1))
        with self.assertRaises(ValueError):
            analyze(cases,answers[::-1])

    def test_name_is_separate_from_correctness(self):
        a = "def area(x): return x*x"
        self.assertTrue(review.exact_name("def area(y): return -1",a))
        self.assertFalse(review.exact_name("def square(x): return x*x",a))
        self.assertFalse(review.exact_name("def area(x",a))

    def test_loss_or_tie_vetoes_replication(self):
        record = {k:dict(total=n,versus_parent={"diverse":dict(losses=0)})
                  for k,n in zip(review.HISTORY,(57,16,70,48,60,40),strict=True)}
        record.update({k:dict(total=120) for k in review.collect.DEV})
        blind = record["blind"] = dict(total=40,complete={},suites={})
        for i,k in enumerate(review.collect.ARMS):
            blind["complete"][k] = i
            blind["suites"][k] = dict(instruction=i,implementation=i)
        retention = dict(diverse=dict(familiar=dict(losses=0),earlier=dict(losses=0)))
        def passed():
            return review.decide(record,retention)["eligible_to_repeat"]
        self.assertTrue(passed())
        for group in (record["new"]["versus_parent"]["diverse"],*retention["diverse"].values()):
            group["losses"] = 1
            self.assertFalse(passed())
            group["losses"] = 0
        for key in ("instruction","implementation"):
            blind["suites"]["diverse"][key] = 1
            self.assertFalse(passed())
            blind["suites"]["diverse"][key] = 2
        blind["complete"]["repeat"] = 2
        self.assertFalse(passed())
        record["unseen"]["total"] -= 1
        with self.assertRaises(ValueError):
            passed()
