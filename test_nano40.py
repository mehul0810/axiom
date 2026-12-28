from unittest import TestCase
from evals.nano40_report import validate, verify_fit, read, HERE, prepare
from evals.nano40 import compare


class MatchedPilot(TestCase):
    def test_equal_totals_are_not_retention(self):
        delta = compare([True,False],[False,True])
        self.assertEqual(validate(delta,2),1)
        for bad in (dict(lost=[]),dict(lost=[0,0]),dict(lost=[2]),dict(gains=2)):
            self.assertRaises(ValueError,validate,{**delta,**bad},2)

    def test_mismatched_fit(self):
        fit = read(HERE/"75.json")
        ref = read(prepare.HERE/"fit.json")["arms"]["full"]
        verify_fit("75",fit,ref)
        for key in ("order","targets","steps","parameters","answer_targets"):
            self.assertRaises(ValueError,verify_fit,"75",dict(fit,**{key:None}),ref)

    def test_offline_comparison(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from evals.nano40_report import report
        stream = StringIO()
        with redirect_stdout(stream):
            report()
        self.assertEqual(stream.getvalue().count("Retention veto True"),2)

    def test_inconsistent_development_counts(self):
        from evals.nano40_report import check_development
        changes = read(prepare.ROOT/"evals/nano40_retention_75.json")["changes"]
        changes["base"]["article"].update(before=0,after=0,gains=0,lost=[])
        self.assertRaises(ValueError,check_development,read(HERE/"75.json"),changes)
