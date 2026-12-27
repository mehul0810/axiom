"""CPU-only recovery checks with synthetic controls and no access to study outcomes."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano34_recovery_reading as run
from evals.nano34_recovery_reading import BASE, KEY, original
from model import nano34
from test_nano32_reading import packet, responses
from test_nano34_reading import historical_report


def artificial(size, reverse=False):
    rows = packet(size)
    for i, row in enumerate(rows):
        row["style"] = original.STYLES[(int(reverse)+i//2) % 2]
        row["prompt"] = f"example {i} {row['style']}"
    return rows


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.fresh = artificial(80)+artificial(80, True)
        self.groups = {name: artificial(n, name == "crossover33") for name, n, _ in run.HISTORY}
        self.prompts = [f"other {i}" for i in range(80)]
        previous = responses(648, True, True, False)
        old = historical_report(self.groups, previous)
        self.pin = dict(weights="recovery", parent="base")
        recovery = SimpleNamespace(__file__=__file__, PIN=root/"candidate", verify=lambda:self.pin)
        run.save(recovery.PIN, self.pin)
        prepare = SimpleNamespace(files=lambda paths: {str(p): run.digest(p) for p in paths})
        stack.enter_context(patch.multiple(nano34, recovery=recovery, prepare=prepare, create=True))
        stack.enter_context(patch.multiple(run, RUN=root/"new", FIRST=root/"new-first", REPORT=root/"new-report"))
        stack.enter_context(patch.multiple(original, RUN=root/"initial", FIRST=root/"first", REPORT=root/"report"))
        stack.enter_context(patch.object(original.archive, "collect_arm", return_value=("hash",dict(rows=previous))))
        stack.enter_context(patch.object(run.study,"validate"))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.peers = stack.enter_context(patch.object(run.study,"invoke",side_effect=AssertionError("new peer")))
        identities = {k:dict(max_tokens=32,context=2048,decoding="greedy") for k in run.worker.PEERS}
        stamp = dict(candidate=original.KEY, weights="initial", parent="base", context=2048, cap=32,
                     decoding="greedy", peers=dict(identities), base=dict(weights="base",parent="older"), files={})
        identities.update({BASE:stamp["base"], original.KEY:dict(weights="initial",parent="base")})
        stack.enter_context(patch.object(original, "inputs",
                            return_value=(self.fresh,self.groups,self.prompts,stamp,old)))
        original.RUN.mkdir()
        hashes = {original.KEY:"not-needed"}
        for key in (BASE,*run.worker.PEERS):
            body = responses(160, True, True, False)
            arm = dict(model=key, identity=identities[key], rows=body if key==BASE else original.flatten(body,"spaced"))
            identity = dict(stamp=stamp,model=key,inputs=run.public.digest(run.study.unlabeled(self.fresh)))
            path = original.RUN/(key+".json")
            run.save(path,dict(arm=arm,identity=identity))
            hashes[key] = run.digest(path)
        seal = dict(identity=stamp, runs=hashes, models=identities)
        run.save(original.FIRST, seal)
        run.save(original.REPORT, dict(**seal, first=run.digest(original.FIRST)))

        def process(cmd, *, input, **kwargs):
            self.assertEqual(cmd[-1],"--worker")
            inputs = json.loads(input)
            run.reader.check(original.KEY, inputs)
            self.assertEqual(inputs,run.study.unlabeled(self.fresh+run.historical_rows(self.groups))
                             + [dict(prompt=q) for q in self.prompts])
            rows = responses(808,False,True,False)
            return SimpleNamespace(stdout=json.dumps(dict(model=KEY,identity=self.pin,rows=rows)))

        self.worker = stack.enter_context(patch.object(run.subprocess,"run",side_effect=process))

    def test_unchanged_controls_and_sealed_recount(self):
        self.assertRaises(FileNotFoundError,run.run)
        report = run.run(True)
        self.assertEqual(set(report["models"]),set(run.MODELS))
        self.assertEqual(set(report["fresh"]["results"]),set(run.MODELS))
        self.assertEqual(set(report["retained"]["results"]),{BASE,KEY})
        self.assertEqual(report["retained"]["changes"]["exact"]["losses"],568)
        self.assertEqual(report["phrasing"]["changes"]["exact"]["losses"],80)
        self.assertEqual(report["fresh"]["changes"]["exact"]["losses"],80)
        self.assertEqual(report,run.run())
        self.assertRaises(FileExistsError,run.run,True)
        original.REPORT.write_text(original.REPORT.read_text()+" ")
        self.assertRaisesRegex(ValueError,"first responses",run.run)
        self.worker.assert_called_once()
        self.peers.assert_not_called()

    def test_no_regeneration_when_control_changes(self):
        for key in (BASE,*run.worker.PEERS):
            path = original.RUN/(key+".json")
            original_data = path.read_bytes()
            path.write_bytes(original_data+b" ")
            with self.assertRaisesRegex(ValueError,"digest"):
                run.run(True)
            path.write_bytes(original_data)
        original.FIRST.write_text(original.FIRST.read_text()+" ")
        self.assertRaisesRegex(ValueError,"seal",run.run,True)
        self.worker.assert_not_called()
        self.peers.assert_not_called()

    def test_reject_labels_and_unrelated_model(self):
        with self.assertRaises(ValueError):
            run.generate(self.fresh)
        packet = run.study.unlabeled(self.fresh+run.historical_rows(self.groups))+[dict(prompt=p) for p in self.prompts]
        packet[0]["expected"] = "answer"
        self.assertRaises(ValueError,run.generate,packet)
        _,_,_,stamp,_ = run.inputs()
        bad = dict(model=KEY, identity=deepcopy(self.pin), rows=responses(2,True,True,False))
        run.validate(bad,2,stamp)
        bad["identity"]["weights"] = "initial"
        self.assertRaises(ValueError,run.validate,bad,2,stamp)
        self.pin["parent"] = "unrelated"
        self.assertRaisesRegex(ValueError,"parent",run.run,True)
        self.worker.assert_not_called()
