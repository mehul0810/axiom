"""The presentation fix must leave all evidence except timings and source identities intact."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class CheckRepeat(unittest.TestCase):
    def test_keep_exact_failure_even_with_equal_prose_means(self):
        from evals.nano35_repeat import compare_retention, require_match
        def sample(values, hits=(1,)):
            return dict(retention=dict(lengths=[1,1], updated=values, after=hits),
                        past=dict(retention=dict(prose=dict(rows=2, targets=2, after=1.))))
        original = sample([1., 1.])
        require_match(dict(matched=True, prose=compare_retention(original, original)))
        result = compare_retention(original, sample([1.-2**-23, 1.+2**-23]))
        self.assertEqual(result["changed"], 2)
        self.assertEqual(result["max_absolute"], 2**-23)
        with self.assertRaisesRegex(ValueError, "Exact prose"):
            require_match(dict(matched=True, prose=result))
        with self.assertRaisesRegex(ValueError, "Inconsistent prose"):
            compare_retention(original, sample([0., 1.]))
        with self.assertRaisesRegex(ValueError, "Different observations"):
            compare_retention(original, sample([1., 1.], hits=(0,)))

    def test_swapped_verdicts_do_not_pass_even_with_identical_totals(self):
        from evals.nano35_repeat import compare_votes
        first = dict(identity=dict(first="old",candidate="nano-3.5"),votes={"a":"passed","b":"failed"})
        other = dict(first,identity=dict(first="new",candidate="nano-3.5"))
        compare_votes(first,other,"first")
        with self.assertRaises(ValueError):
            compare_votes(first,dict(other,votes={"b":"passed","a":"failed"}),"first")

    def test_changing_predictions_or_counts_fails(self):
        from evals.nano35_repeat import equal
        equal(dict(answers=[1],seconds=1),dict(answers=[1],seconds=2),("seconds",))
        with self.assertRaises(ValueError):
            equal(dict(answers=[1]),dict(answers=[2]),("seconds",))
        with self.assertRaises(ValueError):
            equal(dict(answers=[1]),dict(answers=[1],gains=3),("seconds",))

    def test_only_the_cli_difference_is_permitted(self):
        from evals import nano35_repeat as repeat
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root/"stub.py"
            first = root/"first"
            first.mkdir()
            original = first/source.name
            original.write_text("work()\n    worker.actions.cli(__doc__, PIN, read, assess)\n")
            source.write_text("work()\n    from evals.nano35_cli import cli\n    cli(__doc__, PIN, read, assess, KEY)\n")
            def record(path):
                return dict(model="test",files={path.name:repeat.digest(path)})
            with patch.object(repeat.prepare,"ROOT",root), patch.object(repeat,"FIRST",first):
                repeat.verify_stamp(record(original),record(source),source)
                with self.assertRaises(ValueError):
                    repeat.verify_stamp(record(original),dict(record(source),model="changed"),source)
                source.write_text("changed()\n"+source.read_text())
                with self.assertRaises(ValueError):
                    repeat.verify_stamp(record(original),record(source),source)
