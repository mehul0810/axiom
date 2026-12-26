"""Synthetic checks only. No model, public task or code submission is run."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano25_raw as raw


def hits():
    parent = {k:list(range(n)) for k,n in raw.retention.raw.BASELINE.items()}
    values = {arm:deepcopy(parent) for arm in ("parent",*raw.ARMS)}
    values["adapter"]["familiar"] = list(range(1,len(parent["familiar"])+1))
    values["full"]["earlier"].pop()
    return values,parent


class RawRetention(unittest.TestCase):
    def test_fit_paths_are_bound_to_their_own_digests(self):
        fit = dict(identity=dict(parent="original"),weights="selected",
                   arms={arm:dict(sha256=arm) for arm in ("adapter","full")})
        paths = raw.checkpoints(fit)
        self.assertEqual(paths["parent"],(raw.train.base.EXPORT/raw.train.WEIGHTS,"original"))
        self.assertEqual(paths["selected"],(raw.train.FIT/raw.train.WEIGHTS,"selected"))
        for arm in ("adapter","full"):
            self.assertEqual(paths[arm],(raw.train.FIT/(arm+".safetensors"),arm))

    def test_net_zero_still_records_loss(self):
        result = raw.retained(*hits())
        adapter = result["adapter"]
        self.assertEqual(adapter["total"],2176)
        self.assertEqual(adapter["before"],adapter["after"])
        self.assertEqual(adapter["groups"]["familiar"]["lost_ids"],[0])
        self.assertEqual((adapter["gains"],adapter["losses"]),(1,1))
        self.assertEqual(result["full"]["losses"],1)
        self.assertEqual(result["selected"]["losses"],0)

    def test_invalid_or_swapped_controls(self):
        values,parent = hits()
        for arm,replacement in [("parent",values["adapter"]),("selected",{}),
                                ("full",dict(parent,earlier=[0,0])),
                                ("adapter",dict(parent,familiar=[False]))]:
            with self.subTest(arm=arm),self.assertRaises(ValueError):
                raw.retained(dict(values,**{arm:replacement}),parent)
        del values["full"]
        with self.assertRaises(ValueError):
            raw.retained(values,parent)


class RawPublic(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(tmp)
        self.enterContext(patch.object(raw.public_worker,"ROOT",Path(root.anchor)))
        for module,names in ((raw,"PINS REPORT VERDICTS FIRST HITS"),
                             (raw.prior,"PINS REPORT VERDICTS"),
                             (raw.retention,"PINS FIRST"),(raw.train,"PIN")):
            self.enterContext(patch.multiple(module,**{k:root/(module.__name__+k) for k in names.split()}))
        self.enterContext(patch.object(raw.controls,"CACHE",root))
        self.cases = [dict(id=str(i),suite="mbppplus",prompt=f"example {i}") for i in range(46)]
        self.rows = [dict(id=c["id"],answer="old",route="language",prompt_tokens=5,
                          generation_tokens=3,finish_reason="stop") for c in self.cases]
        self.run = dict(model=raw.RAW,weights="choice",cases=deepcopy(self.rows))
        self.run["cases"][0]["answer"] = "new"
        self.groups = dict(code=self.cases)
        self.enterContext(patch.object(raw.nano,"Tokenizer")).return_value.encode.return_value = [3,4]

    def test_worker_greedy_generation_with_mock_backend(self):
        fake = MagicMock()
        with (patch.dict(sys.modules,{"mlx":fake,"mlx.core":fake.core}),
              patch.object(raw.worker,"model_session"),
              patch.object(raw.worker,"Planner") as planner,
              patch.object(raw.apple,"language") as load,
              patch.object(raw.nano,"generate_counted",return_value=("ok",True,3)) as generate):
            planner.return_value.return_value.check.return_value.max_tokens = 384
            run = raw.worker.run([dict(id="0",prompt="test")],"path","pin")
            load.assert_called_once_with(Path("path"),"pin")
            self.assertEqual(generate.call_args.args[1],load.return_value)
            self.assertEqual(generate.call_args.args[-1],384)
            self.assertEqual(run,dict(model=raw.RAW,weights="pin",cases=[dict(self.rows[0],answer="ok")]))
            planner.return_value.return_value.check.return_value.max_tokens = 383
            with self.assertRaises(ValueError):
                raw.worker.run([dict(id="0",prompt="test")],"path","pin")
            generate.assert_called_once()

    def test_strict_prompt_only_generation_and_matched_replies(self):
        with self.assertRaises(ValueError):
            raw.worker.run([dict(id="a",prompt="b",expected="c")],"path","sha")
        raw.validate(self.groups,self.run,"choice")
        for field,value in (("route","inherit"),("id","wrong"),("prompt_tokens",4),
                            ("generation_tokens",True),("finish_reason","length")):
            with self.subTest(field=field),self.assertRaises(ValueError):
                run = deepcopy(self.run)
                run["cases"][0][field] = value
                raw.validate(self.groups,run,"choice")
        with self.assertRaises(ValueError):
            raw.validate(self.groups,self.run,"different")

    def test_freeze_grade_and_recount_once(self):
        values,parent = hits()
        raw.save(raw.retention.FIRST,dict(raw=dict(before=parent)))
        raw.save(raw.retention.PINS,dict(first=raw.digest(raw.retention.FIRST),
                                         identity=dict(raw=raw.public.digest({}))))
        fit = dict(identity=dict(parent="base"),weights="choice",
                   arms={k:dict(sha256=k) for k in ("adapter","full")})
        raw.save(raw.train.PIN,fit)
        raw.save(raw.prior.PINS,dict(identity=fit["identity"]))
        old = dict(code=self.rows)
        raw.save(raw.prior.VERDICTS,dict.fromkeys(raw.submissions(self.groups,old,raw.OLD),False))
        parent_arm = raw.scoring.score("code",self.cases,raw.BASE,self.rows,
                        dict.fromkeys(raw.submissions(self.groups,old,raw.BASE),False))
        report = dict(verdicts=raw.digest(raw.prior.VERDICTS),
                      code=dict(counts={raw.BASE:0,raw.OLD:0},
                                suites={k:{"mbppplus":0} for k in (raw.BASE,raw.OLD)}))
        raw.save(raw.prior.REPORT,report)
        with (patch.object(raw.train,"verify",return_value=fit),
              patch.object(raw.prior,"read",return_value=(self.groups,old)),
              patch.object(raw.prior,"assess",return_value=report),
              patch.object(raw.prior,"baseline",return_value={"code":parent_arm}),
              patch.object(raw.retention.raw,"retention_rows",return_value={}),
              patch.object(raw.runner,"invoke",return_value=self.run) as worker,
              patch.object(raw,"measure",return_value=values) as measure,
              patch.object(raw.holdout18_code,"grade",side_effect=lambda c,a:a=="new") as grader):
            raw.read(collect=True)
            with self.assertRaises(FileExistsError):
                raw.read(collect=True)
            result = raw.assess(grade=True)
            self.assertEqual(result["public"],{raw.BASE:0,raw.OLD:0,raw.RAW:1})
            self.assertEqual(result["code"]["vs_24"]["gains"],1)
            self.assertEqual(raw.assess(),result)
            with self.assertRaises(FileExistsError):
                raw.assess(grade=True)
            for path in (raw.VERDICTS,raw.prior.VERDICTS,raw.HITS,raw.FIRST,raw.retention.FIRST):
                original = path.read_bytes()
                path.write_bytes(original+b" ")
                with self.subTest(path=path),self.assertRaises(ValueError):
                    raw.assess()
                path.write_bytes(original)
            self.assertEqual(grader.call_count,46)
            worker.assert_called_once()
            measure.assert_called_once()
