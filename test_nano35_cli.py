"""CLI labels must come from the selected experiment, including on a recount."""
from contextlib import redirect_stdout
from io import StringIO
import runpy
import sys
import unittest
from unittest.mock import Mock, patch


class ComparisonCLI(unittest.TestCase):
    def test_both_entry_points_use_the_35_presenter(self):
        from evals import nano35_cli
        for name in ("evals.nano35_tasks","evals.nano35_replay"):
            with patch.object(nano35_cli,"cli") as display, patch.dict(sys.modules):
                sys.modules.pop(name, None)
                runpy.run_module(name,run_name="__main__")
                self.assertEqual(display.call_args.args[-1],"nano-3.5")

    def test_display_uses_the_actual_candidate(self):
        from evals import nano35_cli as ui
        result = dict(baseline="parent",candidate="new",scores={
            "set":dict(total=10,counts={"parent":2,"new":4},raw=dict(gains=3,losses=1))})
        for args in ([],["--grade"],["--collect"]):
            output,read,assess = StringIO(),Mock(),Mock(return_value=result)
            with redirect_stdout(output), patch("sys.argv",["test",*args]), patch.object(ui,"digest",return_value="id"):
                ui.cli("fixture",None,read,assess,"new")
            if args == ["--collect"]:
                read.assert_called_once_with(True)
                assess.assert_not_called()
                self.assertEqual(output.getvalue(),"Sealed new id\n")
            else:
                read.assert_not_called()
                assess.assert_called_once_with(bool(args))
                self.assertIn("Set total parent new gains losses\nset 10 2 4 3 1",output.getvalue())

    def test_unexpected_label_is_rejected(self):
        from evals import nano35_cli as ui
        with patch("sys.argv",["test"]), self.assertRaises(ValueError):
            ui.cli("fixture",None,Mock(),Mock(return_value=dict(candidate="other")),"new")
