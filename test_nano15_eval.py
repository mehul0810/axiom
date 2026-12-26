"""Synthetic Nano 1.5 gate checks. No benchmark packets, checkpoints or inference."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals import nano15 as bench


class Nano15Evaluation(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.temp = Path(stack.enter_context(TemporaryDirectory()))
        self.mock = lambda *a,**kw:stack.enter_context(patch.object(*a,**kw))
        self.mock(bench.public,"CACHE",self.temp)
        self.mock(bench.controls,"DIRECTORY",self.temp)
        self.mock(bench,"PINS",self.temp/"pins.json")
        self.mock(bench,"RESULTS",self.temp/"results.json")
        self.mock(bench.nano14,"RESULTS",self.temp/"prior.json")
        self.mock(bench,"PACKETS",{})
        self.mock(bench,"FAMILIAR",self.temp/"familiar.json")
        self.infer = self.mock(bench.controls,"infer",side_effect=AssertionError("Unexpected inference"))
        self.pin = dict(spec=dict(mlx="synthetic"),weights="synthetic")
        for module in (*bench.controls.WORKERS.values(),bench.worker):
            self.mock(module,"checked",return_value=self.pin)

    def test_resume_grading_and_bind_answers_to_controls(self):
        cases = [dict(id=i,prompt=f"synthetic {i}",suite=bench.blind15.SUITES[0],grade="exact",expected=str(i))
                 for i in range(2)]
        bench.PACKETS["blind15"] = lambda:cases
        rows = [dict(id=i,answer=str(i),finish_reason="stop",prompt_tokens=8,generation_tokens=1)
                for i in range(2)]
        weights = {k:v[1] for k,v in bench.public_worker.CHECKPOINTS.items()}
        weights.update(bench.base.WEIGHTS)
        self.mock(bench,"pinned_snapshot",return_value=("synthetic",{}))
        pins = {}
        for name in bench.controls.MODELS:
            info = dict(weights=weights[name]) if name in weights else dict(revision="synthetic")
            arm = dict(model=name,cases=rows,provenance=info)
            if name in bench.controls.WORKERS:
                arm.update(provenance=self.pin,parent_tensors=bench.PARENTS[name],mlx="synthetic")
            path = self.temp/f"{name}.json"
            bench.base.save(path,dict(packet=bench.base.protocol(cases),run=arm))
            pins[name] = bench.digest(path)
        bench.base.save(bench.PINS,pins)
        self.infer.side_effect = None
        self.infer.return_value = dict(model=bench.worker.KEY,cases=rows,provenance=self.pin,
                                       parent_tensors=bench.PARENTS[bench.worker.KEY],mlx="synthetic")
        with redirect_stdout(StringIO()) as out:
            with patch.object(bench.nano12,"grades",side_effect=RuntimeError), self.assertRaises(RuntimeError):
                bench.run("blind15")
            bench.run("blind15")
            with self.assertRaises(FileExistsError):
                bench.run("blind15")
        self.infer.assert_called_once_with(bench.worker,cases)
        path = bench.output("blind15")
        self.assertIn(bench.digest(path),out.getvalue())
        report = json.loads(path.read_text())
        report["models"][-1]["cases"][0]["answer"] += " "
        with self.assertRaisesRegex(ValueError,"Changed first response"):
            bench.check("blind15",cases,report)
        (self.temp/"axiom65.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"digest"):
            bench.baselines("blind15",cases)

    def test_previous_results_require_hash_and_prior_check(self):
        path = bench.nano14.output("expanded")
        bench.base.save(path,dict(models=[]))
        bench.base.save(bench.nano14.RESULTS,dict(expanded=bench.digest(path)))
        previous = self.mock(bench.nano14,"check")
        self.assertEqual(bench.baselines("expanded",[]),[])
        previous.assert_called_once_with("expanded",[],dict(models=[]))
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError,"digest"):
            bench.baselines("expanded",[])

    def test_reject_changed_first_inference_without_retry(self):
        cases = [dict(id=1,prompt="sample")]
        arm = dict(model=bench.worker.KEY,cases=[dict(id=1)],provenance=self.pin,
                   parent_tensors=bench.PARENTS[bench.worker.KEY],mlx="synthetic")
        for i,bad in enumerate((dict(parent_tensors=0),dict(mlx="wrong"),dict(provenance={}),
                                dict(model="other"),dict(cases=[dict(id=2)]))):
            with self.subTest(bad=bad):
                path = bench.output(str(i)).with_suffix(".raw.json")
                bench.base.save(path,dict(packet=bench.base.protocol(cases),candidate={**arm,**bad}))
                with self.assertRaisesRegex(ValueError,"Changed first inference"):
                    bench.raw(str(i),cases,collect=True)
        self.infer.assert_not_called()

    def familiar(self,loss=0):
        counts = dict(original=dict(total=1024,new_actions=4,changed=3,wins=2,losses=loss))
        counts.update({k:dict(total=128) for k in bench.REHEARSE})
        record = dict(weights=self.pin["weights"],counts=counts)
        bench.FAMILIAR.write_text(json.dumps(record))
        return record

    def test_familiar_requires_complete_matched_bounded_counts(self):
        record = self.familiar(1)
        self.assertEqual(bench.familiar(record),dict(total=1792,new_actions=4,changed=3,wins=2,losses=1))
        for field,value in (("total",1023),("losses",-1),("losses",False),("new_actions",1025),
                            ("wins",4),("changed",5),("extra",0)):
            with self.subTest(field=field,value=value):
                record = self.familiar()
                record["counts"]["original"][field] = value
                bench.FAMILIAR.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError,"Invalid familiar"):
                    bench.familiar(record)
        for missing in ("losses","math","weights"):
            record = self.familiar()
            if missing=="weights":
                record["weights"] = "changed"
            elif missing=="math":
                del record["counts"]["math"]
            else:
                del record["counts"]["original"]["losses"]
            bench.FAMILIAR.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                bench.familiar(record)

    def test_thresholds_require_paired_gains_and_no_loss(self):
        fresh = dict(wins=24,losses=0)
        complete = dict(wins=10,losses=0,improved_categories=2,p=.001953125)
        self.assertTrue(bench.eligible(fresh,complete,0))
        self.assertFalse(bench.eligible(fresh,complete,1))
        self.assertFalse(bench.eligible(dict(wins=25,losses=1),complete,0))
        self.assertFalse(bench.eligible(dict(fresh,wins=23),complete,0))
        for failure in (dict(wins=9),dict(losses=1),dict(p=.05),dict(improved_categories=1)):
            self.assertFalse(bench.eligible(fresh,dict(complete,**failure),0))

    def test_both_comparisons_and_separate_scale_criteria(self):
        def save(which,suites,old,rejected,new):
            cases = [dict(id=i,suite=s) for i,s in enumerate(suites)]
            bench.PACKETS[which] = lambda:cases
            arms = []
            for name,hits in ((bench.nano13_worker.KEY,old),(bench.nano14_worker.KEY,rejected),
                              (bench.worker.KEY,new)):
                rows = [dict(c,passed=c["id"] in hits,answer=str(c["id"] in hits)) for c in cases]
                scores = dict.fromkeys(suites,0)
                for row in rows:
                    scores[row["suite"]] += row["passed"]
                arms.append(dict(model=name,cases=rows,scores=scores,passed=len(hits)))
            path = bench.output(which)
            bench.base.save(path,dict(models=arms))
            return bench.digest(path)

        self.mock(bench,"check",side_effect=lambda _,cases,r:{a["model"]:a["passed"] for a in r["models"]})
        suites = [s for s in bench.blind15.SUITES for _ in range(40)]
        # Ten complete gains in two categories plus four singletons.
        fresh = set(range(10)) | set(range(40,50)) | {80,82,84,86}
        for failure in ("none","broad","public","old","fresh","familiar"):
            folder = self.temp/failure
            folder.mkdir()
            with self.subTest(failure=failure), patch.object(bench.public,"CACHE",folder), \
                    patch.object(bench,"RESULTS",folder/"pins.json"):
                self.familiar(int(failure=="familiar"))
                first = {90} if failure=="fresh" else set()
                broad = set(range(119 if failure=="broad" else 120))
                public = set(range(6 if failure=="public" else 7))
                retained = {1} if failure=="old" else {0,1}
                pins = dict(familiar=bench.digest(bench.FAMILIAR),
                            blind15=save("blind15",suites,first,{0,101},fresh),
                            expanded=save("expanded",["public"]*70,{0},{0},public),
                            blind14=save("blind14",["general"]*400,{0},{1},broad),
                            transfer=save("transfer",["previous"]*976,{0},{1,2},retained))
                bench.base.save(bench.RESULTS,pins)
                summary = bench.assess()
                current = summary["results"]["blind15"]
                previous = summary["results"]["transfer"]
                self.assertEqual(summary["pair_changes"]["p"],.001953125)
                self.assertEqual(current["pairs"][bench.worker.KEY],10)
                self.assertEqual(current["lost_ids"],[90] if failure=="fresh" else [])
                self.assertEqual(previous["lost_ids"],[0] if failure=="old" else [])
                self.assertEqual(previous["unchanged_correct"],int(failure!="old"))
                self.assertEqual(previous["vs14"]["unique_over_13"],2)
                self.assertEqual(previous["vs14"]["lost_unique_ids"],[2])
                self.assertEqual(current["vs14"]["wins"],23)
                self.assertEqual(current["vs14"]["lost_ids"],[101])
                self.assertEqual(summary["familiar"]["losses"],int(failure=="familiar"))
                self.assertEqual(summary["eligible"],failure in ("none","broad","public"))
                self.assertEqual(summary["scale_eligible"],failure=="none")
                recorded = bench.FAMILIAR.read_text()
                changed = json.loads(recorded)
                changed["counts"]["original"] = dict(total=1024)
                bench.FAMILIAR.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError,"digest"):
                    bench.assess()
                bench.FAMILIAR.write_text(recorded)
                bench.output("transfer").write_text("{}")
                with self.assertRaisesRegex(ValueError,"digest"):
                    bench.assess()
