"""Admission, free response controls and integrity checks run without private artifacts."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from evals import nano34_development as dev
from model.nano34 import __main__ as cli,prepare,runtime


class Admission(TestCase):
    def test_missing_and_answerable_admitted_together(self):
        no = ("missing","The box was empty. If absent reply unknown.","unknown",None)
        yes = ("join","The box held a red ball and a blue cap.","red","blue")
        missing = ("join",yes[1],"red","green")
        rows,excluded = prepare.align([[no,yes],[no,missing]],screen=True)
        self.assertEqual(excluded,[1])
        self.assertEqual([r[3] for r in rows],[prepare.MISSING,prepare.READ])
        with self.assertRaises(ValueError):
            prepare.align([[no,missing]])
        with self.assertRaises(ValueError):
            prepare.align([[("prior","Write a letter.","Secret",None)]])

    def test_rare_start_and_ambiguity(self):
        rows,dropped = prepare.align([[("direct","The umbrella is by the mirror.","umbrella","mirror")],
                                        [("direct","An umbrella and another umbrella.","umbrella",None)]],True)
        self.assertEqual(dropped,[1])
        self.assertEqual(len(rows),1)
        seq,end,start,_,foil = rows[0]
        self.assertTrue(2<=start<foil<end)
        self.assertEqual(prepare.Tokenizer().decode(seq[end+1:-1].tolist())," umbrella")

    def test_free_answers_and_order(self):
        rows = dev.packet()
        self.assertEqual(len(rows),384)
        self.assertEqual(sum("missing" in r for r in rows),192)
        entries = [[row["expected"] if name=="prompt" else "unknown",True,2]
                   for row in rows for name in ("prompt","control","missing") if name in row]
        arms = {dev.BASE: entries,dev.KEY: [["wrong",True,2],*entries[1:]]}
        totals = dev.compare(rows,arms)
        self.assertEqual(totals[dev.KEY]["pairs"],191)
        self.assertEqual(totals[dev.BASE]["pairs"],192)
        self.assertEqual(totals[dev.KEY]["without"],0)
        self.assertEqual(totals[dev.KEY]["missing"],192)
        with self.assertRaises(ValueError):
            dev.compare(rows,dict(arms,**{dev.KEY:entries[:-1]}))
        entries[1][2] = 33
        with self.assertRaises(ValueError):
            dev.compare(rows,arms)

    def test_cli_rejects_invalid_inputs_before_generation(self):
        with patch.object(cli,"model_session") as sessions:
            for args in (["--ask"," "],["--ask","abc","--max-tokens","0"],
                         ["--check","--max-tokens","385"]):
                with self.assertRaises(SystemExit) as failure, redirect_stderr(StringIO()):
                    cli.main(args)
                self.assertEqual(failure.exception.code,2)
            sessions.assert_not_called()

    def test_mismatched_calibration_or_weights(self):
        with TemporaryDirectory() as tmp:
            pin = Path(tmp)/"record.json"
            value = dict(coefficients=[1.,0.,0.,1.,0.],weights="a")
            pin.write_text(json.dumps(value))
            with patch.object(runtime,"PIN",pin),patch.object(runtime,"identity",return_value=value):
                self.assertEqual(runtime.verify(),value)
                for invalid in (dict(value,weights="b"),dict(value,coefficients=[0.]*5)):
                    pin.write_text(json.dumps(invalid))
                    with self.assertRaises(ValueError):
                        runtime.verify()
