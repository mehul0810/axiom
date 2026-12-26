"""Synthetic Nano 1.4 gate checks. No benchmark packets, checkpoints or inference."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals import nano14 as bench


class Nano14Evaluation(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.temp = Path(stack.enter_context(TemporaryDirectory()))
        self.mock = lambda *a,**kw:stack.enter_context(patch.object(*a,**kw))
        self.mock(bench.public,"CACHE",self.temp)
        self.mock(bench.controls,"DIRECTORY",self.temp)
        self.mock(bench,"PINS",self.temp/"pins.json")
        self.mock(bench,"RESULTS",self.temp/"results.json")
        self.mock(bench.nano13,"RESULTS",self.temp/"prior.json")
        self.mock(bench,"PACKETS",{})
        self.infer = self.mock(bench.controls,"infer",side_effect=AssertionError("Unexpected inference"))
        self.pin = dict(spec=dict(mlx="synthetic"))
        for module in (*bench.controls.WORKERS.values(),bench.worker):
            self.mock(module,"checked",return_value=self.pin)

    def test_resume_grading_and_bind_answers_to_controls(self):
        cases = [dict(id=i,prompt=f"synthetic {i}",suite="blind14-copy",grade="exact",expected=str(i))
                 for i in range(2)]
        bench.PACKETS["blind14"] = lambda:cases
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
                                       parent_tensors=154,mlx="synthetic")
        with redirect_stdout(StringIO()) as out:
            with patch.object(bench.nano12,"grades",side_effect=RuntimeError), self.assertRaises(RuntimeError):
                bench.run("blind14")
            bench.run("blind14")
            with self.assertRaises(FileExistsError):
                bench.run("blind14")
        self.infer.assert_called_once_with(bench.worker,cases)
        path = bench.output("blind14")
        self.assertIn(bench.digest(path),out.getvalue())
        report = json.loads(path.read_text())
        report["models"][-1]["cases"][0]["answer"] += " "
        with self.assertRaisesRegex(ValueError,"Changed first response"):
            bench.check("blind14",cases,report)
        (self.temp/"axiom65.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"digest"):
            bench.baselines("blind14",cases)

    def test_previous_results_require_hash_and_prior_check(self):
        path = bench.nano13.output("expanded")
        bench.base.save(path,dict(models=[]))
        bench.base.save(bench.nano13.RESULTS,dict(expanded=bench.digest(path)))
        previous = self.mock(bench.nano13,"check")
        self.assertEqual(bench.baselines("expanded",[]),[])
        previous.assert_called_once_with("expanded",[],dict(models=[]))
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError,"digest"):
            bench.baselines("expanded",[])

    def test_reject_changed_first_inference_without_retry(self):
        cases = [dict(id=1,prompt="sample")]
        arm = dict(model=bench.worker.KEY,cases=[dict(id=1)],provenance=self.pin,
                   parent_tensors=154,mlx="synthetic")
        for i,bad in enumerate((dict(parent_tensors=155),dict(mlx="wrong"),dict(provenance={}),
                                dict(model="other"),dict(cases=[dict(id=2)]))):
            with self.subTest(bad=bad):
                path = bench.output(str(i)).with_suffix(".raw.json")
                bench.base.save(path,dict(packet=bench.base.protocol(cases),candidate={**arm,**bad}))
                with self.assertRaisesRegex(ValueError,"Changed first inference"):
                    bench.raw(str(i),cases,collect=True)
        self.infer.assert_not_called()

    def test_joint_thresholds_and_target_categories(self):
        gains = dict.fromkeys(bench.blind14.SUITES,1)
        gains["blind14-output"] = 0
        changes = dict(wins=6,losses=0,p=.03125)
        good = dict(fresh=120,complete=50,expanded=7,gains=gains,changes=changes,regressions=0)
        self.assertTrue(bench.eligible(**good))
        for bad in (dict(fresh=119),dict(complete=49),dict(expanded=6),dict(regressions=1),
                    dict(changes=dict(changes,p=.05)),dict(changes=dict(changes,wins=0,losses=6)),
                    dict(gains={**gains,"blind14-reason":0})):
            with self.subTest(bad=bad):
                self.assertFalse(bench.eligible(**{**good,**bad}))

    def test_complete_pairs_and_losses_by_id(self):
        def save(which,suites,old,new):
            cases = [dict(id=i,suite=suite) for i,suite in enumerate(suites)]
            bench.PACKETS[which] = lambda:cases
            arms = []
            for name,hits in ((bench.nano13_worker.KEY,old),(bench.worker.KEY,new)):
                rows = [dict(c,passed=c["id"] in hits,answer=str(c["id"] in hits)) for c in cases]
                scores = dict.fromkeys(suites,0)
                for row in rows:
                    scores[row["suite"]] += row["passed"]
                arms.append(dict(model=name,cases=rows,scores=scores,passed=len(hits)))
            path = bench.output(which)
            bench.base.save(path,dict(models=arms))
            return bench.digest(path)

        self.mock(bench,"check",side_effect=lambda _,cases,r:{a["model"]:a["passed"] for a in r["models"]})
        suites = [s for s in bench.blind14.SUITES for _ in range(50)]
        # Six complete gains are significant. Twenty singletons add no complete pairs.
        fresh = set(range(88)) | set(range(250,256)) | set(range(300,306)) | set(range(350,390,2))
        for loss in ("none","fresh","previous"):
            folder = self.temp/loss
            folder.mkdir()
            with self.subTest(loss=loss), patch.object(bench.public,"CACHE",folder), \
                    patch.object(bench,"RESULTS",folder/"pins.json"):
                first = set(range(88)) | ({89} if loss=="fresh" else set())
                retained = set(range(1 if loss=="previous" else 0,72))
                pins = dict(blind14=save("blind14",suites,first,fresh),
                            expanded=save("expanded",["public"]*70,set(range(7)),set(range(7))),
                            transfer=save("transfer",["old"]*976,set(range(70)),retained))
                bench.base.save(bench.RESULTS,pins)
                summary = bench.assess()
                current = summary["results"]["blind14"]
                previous = summary["results"]["transfer"]
                self.assertEqual(current["pairs"][bench.worker.KEY],50)
                self.assertEqual(summary["pair_changes"]["p"],.03125)
                self.assertEqual(current["lost_ids"],[89] if loss=="fresh" else [])
                self.assertEqual(previous["lost_ids"],[0] if loss=="previous" else [])
                self.assertEqual(previous["wins"],2)
                self.assertEqual(summary["eligible"],loss=="none")
                bench.output("transfer").write_text("{}")
                with self.assertRaisesRegex(ValueError,"digest"):
                    bench.assess()
