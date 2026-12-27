"""Check the historical boundaries with synthetic answers and no code execution."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from evals import nano37_history as history
from evals.nano37_history import BASE, KEY, MODELS, archive, tasks
from test_nano36_history import EXAMPLE, exercises, grade, historical


def candidate(rows):
    return dict(key=KEY, info=dict(weights="candidate",parent="trunk",format="roles"), rows=rows)


def fixture(root, bind):
    groups, earlier, peers, prior, rows = exercises(root)
    previous = dict(key=BASE, info=dict(weights="base",format="roles"), rows=deepcopy(rows))
    before = archive.split(groups,previous,previous["info"])
    older = tasks.controls.suites(groups)
    bind(patch.object(tasks,"VERDICTS",root/"archived"))
    bind(patch.object(tasks,"previous",return_value=earlier))
    bind(patch.object(tasks.peers,"previous",return_value=peers))
    bind(patch.object(archive,"RUN",root))
    bind(patch.object(archive,"previous",return_value=({},prior,None,None)))
    reference = archive.score_exercises(before,older,prior,"base",True,None)
    run = root/"trial"
    run.mkdir()
    bind(patch.multiple(history,RUN=run,PIN=root/"pin",REPORT=root/"report"))
    return ({},historical(),{},before,older),reference,rows


class HistoricalComparison(TestCase):
    def test_frozen_aggregate_and_lineage(self):
        replay, tasks36, identity, first = history.previous()
        self.assertEqual(MODELS,("nano-3.6","nano-3.7","pythia-70m","smollm2-135m","qwen35-4b"))
        self.assertEqual(first["identity"],identity)
        self.assertEqual(sum(replay["scores"][k]["counts"][BASE] for k in history.SETS),102)
        self.assertEqual(replay["retention"]["after"],1008)
        self.assertEqual(tasks36["scores"]["code"]["counts"][BASE],4)
        with patch.object(history,"PRIOR","0"*64), self.assertRaisesRegex(ValueError,"digest"):
            history.previous()

        import model.nano37 as package
        from model.nano31 import runtime as trunk
        model = dict(weights="current",parent="trunk",baseline=identity["model"]["weights"])
        runtime = SimpleNamespace(verify=lambda: model,__file__=__file__,PIN=Path(__file__))
        prepare = SimpleNamespace(PLAN=Path(__file__),PIN=Path(__file__))
        rows, prompts = [], []
        with (patch.multiple(package,runtime=runtime,prepare=prepare,create=True),
              patch.object(trunk,"verify",return_value=dict(weights="trunk")),
              patch.object(history.replay.baseline.old,"protocol",return_value=identity["packet"]),
              patch.object(history.public,"digest",side_effect=lambda v:identity["tasks" if v is rows else "prompts"])):
            stamp = history.identity(rows,prompts)
            self.assertEqual(stamp["model"],dict(weights="current",parent="trunk"))
            self.assertEqual(stamp["models"][BASE],identity["models"][BASE])
            self.assertRaisesRegex(ValueError,"prompts",history.identity,["swapped"],prompts)
            for key in ("baseline","parent"):
                with patch.dict(model,{key:"different"}), self.assertRaisesRegex(ValueError,"baseline"):
                    history.identity(rows,prompts)

    def test_worker_gets_only_prompts_and_rejects_reordered_results(self):
        for prompts in (["q"]*191,[" "]*192,[{"prompt":"x","expected":"label"}]*192,["q"*4097]*192):
            self.assertRaisesRegex(ValueError,"unlabeled",history.invoke,prompts)
        data = dict(model=KEY,identity={},rows=[dict(index=i) for i in range(1,193)])
        with patch.object(history.subprocess,"run",return_value=SimpleNamespace(stdout=json.dumps(data))) as run:
            result = history.invoke(["q"]*192)
            self.assertEqual([r["index"] for r in result["rows"]],list(range(48))*4)
            self.assertEqual(json.loads(run.call_args.kwargs["input"]),[dict(prompt="q")]*192)
            self.assertEqual(run.call_args.args[0][-2:],[KEY,"96"])
            data["rows"][0]["index"]=2
            run.return_value.stdout=json.dumps(data)
            self.assertRaisesRegex(ValueError,"Unmatched exercise",history.invoke,["q"]*192)

    def test_resume_reuses_complete_phases_and_rejects_changes(self):
        rows=[dict(id=str(i),prompt=str(i)) for i in range(743)]
        model=dict(weights="candidate",parent="trunk")
        cases=[dict(id=r["id"],answer="",route="language",prompt_tokens=5,finish_reason="stop",
                    generation_tokens=1) for r in rows]
        arm=dict(model=KEY,identity=model,cases=cases,
                 metrics=dict(tokens_including_stops=743,generation_seconds=1.,peak_mlx_bytes=1))
        with TemporaryDirectory() as name, ExitStack() as stack, redirect_stdout(StringIO()):
            bind=stack.enter_context
            baseline,_,outputs=fixture(Path(name),bind)
            reply=candidate(outputs)
            stamp=dict(candidate=KEY,baseline=BASE,model=model,models={KEY:reply["info"]})
            bind(patch.object(history,"identity",return_value=stamp))
            bind(patch.object(archive,"read",return_value=baseline))
            bind(patch.object(history.prior.repeat.original,"packets",return_value=({"old":rows[:663]},rows[:663])))
            bind(patch.object(history.prior.transfer,"cases",return_value=rows[663:]))
            replay=bind(patch.object(history.refs.previous.runner,"invoke",return_value=arm))
            seq=bind(patch.object(history,"retention",return_value=historical()))
            call=bind(patch.object(history,"invoke",side_effect=[TimeoutError,reply]))
            self.assertRaises(TimeoutError,history.read,True)
            self.assertFalse(history.PIN.exists())
            result=history.read(True)
            self.assertEqual(result,history.read())
            self.assertEqual([len(v) for v in result[0].values()],[663,80])
            self.assertEqual(len(result[3]),9)
            self.assertRaises(FileExistsError,history.read,True)
            replay.assert_called_once_with(history,rows,KEY)
            seq.assert_called_once()
            self.assertEqual(call.call_count,2)
            (history.RUN/"generation.json").write_text("{}")
            self.assertRaisesRegex(ValueError,"digest",history.read)

    def test_new_verdicts_only_for_changed_programs(self):
        with TemporaryDirectory() as name, ExitStack() as stack:
            bind=stack.enter_context
            baseline,published,rows=fixture(Path(name),bind)
            control=history.packets(baseline[3])
            reply=candidate(rows)
            rows[0]["prompt_tokens"]+=1
            self.assertRaisesRegex(ValueError,"tokenization",history.split,control,reply,reply["info"])
            rows[0]["prompt_tokens"]-=1
            rows[95]["answer"]=""
            rows[147]["answer"]=""
            for i in (144,168):
                rows[i]["answer"]=EXAMPLE
            groups=history.split(control,reply,reply["info"])
            execute=bind(patch.object(history.old,"execute",return_value=True))
            check=bind(patch.object(history.old,"grade_code",side_effect=grade))
            args=(groups,baseline,published,"new")
            result=history.score_exercises(*args,True,None)
            self.assertEqual((result["graded"],result["reused"]),(3,213))
            self.assertEqual(result["scores"]["both"]["counts"][KEY],1)
            self.assertEqual(result["scores"]["specification"]["raw"]["losses"],1)
            self.assertEqual(result["retention"]["arithmetic31"]["raw"]["losses"],1)
            self.assertEqual(result["scores"]["code"]["counts"][MODELS[-1]],1)
            self.assertEqual(result,history.score_exercises(*args,False,result))
            self.assertEqual((execute.call_count,check.call_count),(2,2))
            changed=deepcopy(groups)
            changed["email"][0][0]["tests"]="different"
            self.assertRaisesRegex(ValueError,"archived",history.score_exercises,
                                   changed,baseline,published,"new",False,result)
            (history.RUN/"exercise_verdicts.json").write_text("{}")
            self.assertRaisesRegex(ValueError,"digest",history.score_exercises,*args,False,result)

    def test_public_recount_preserves_complete_cases_and_never_executes_twice(self):
        # The text is the same for both prompts, but the second test changed.
        old = ("test", {"id":"a", "tests":[1]}, "same answer")
        new = ("test", {"id":"a", "tests":[2]}, "same answer")
        items = {"match":old, "new":new}
        values = {k:dict(total=0, counts={BASE:0, KEY:0}, raw=dict(gains=0,losses=0))
                  for k in history.SETS}
        result = dict(scores=values, checks=dict(no_lost_successes=True),
                      retention=dict(total=2176,before=1,after=1,gains=0,losses=0,prose={}))
        with TemporaryDirectory() as name, ExitStack() as stack, redirect_stdout(StringIO()) as log:
            bind = stack.enter_context
            baseline,published,outputs = fixture(Path(name),bind)
            baseline[0]["transfer"] = []
            reply = candidate(outputs)
            groups = history.split(history.packets(baseline[3]),reply,reply["info"])
            history.PIN.write_text("{}")
            bind(patch.object(history,"files",return_value={}))
            bind(patch.object(history,"previous",return_value=({},published,None,None)))
            bind(patch.object(history,"read",return_value=({"transfer":[]},historical(),{},groups,baseline)))
            bind(patch.object(history.prior.repeat.original,"read",return_value=({}, {}, None)))
            bind(patch.object(history.prior.transfer,"cases",return_value=[]))
            bind(patch.object(history,"public_controls",
                              return_value=({"old":old},{"old":True})))
            bind(patch.object(history.shared.trial,"submissions",return_value=items))
            bind(patch.object(history.shared.trial,"score",return_value=result))
            bind(patch.object(history.shared,"transfer",return_value=values["transfer"]))
            verify = bind(patch.object(history.shared,"verify_prior"))
            bind(patch.object(history.replay.archive,"recovery",return_value={}))
            runner = bind(patch.object(history.shared.trial.execution,"verdicts",
                                       return_value=dict(answers={"new":False},distinct=1)))
            first = history.assess(True)
            self.assertEqual((first["candidate"],first["baseline"]),(KEY,BASE))
            replay = first["replay"]
            self.assertEqual((replay["graded"], replay["reused"]),(1,1))
            self.assertEqual(first,history.assess())
            self.assertEqual(verify.call_args.kwargs,dict(earlier=archive.BASE,candidate=KEY))
            self.assertRaises(FileExistsError,history.assess,True)
            with patch("sys.argv",["history"]):
                history.main()
            self.assertIn("Set total nano-3.6 nano-3.7 gains losses",log.getvalue())
            runner.assert_called_once_with({"new":new})
            (history.RUN/"public_verdicts.json").write_text("{}")
            self.assertRaisesRegex(ValueError,"digest",history.assess)
