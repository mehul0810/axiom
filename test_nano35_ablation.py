"""Keep the control matched and count only article titles represented after filtering."""
import unittest

try:
    import numpy
except ImportError:
    numpy = None


@unittest.skipIf(numpy is None, "NumPy required")
class ControlTests(unittest.TestCase):
    def test_only_a_straightforward_comprehension_counts_as_a_filter(self):
        from evals.nano35_code_analysis import predicate
        prefix = "def process(values):\n    return "
        for condition,result in (("n % 6 == 0","includes_multiples"),
                                 ("n % 6 != 0","excludes_multiples"),
                                 ("n % 5 == 0","other")):
            self.assertEqual(predicate(prefix+"[n for n in values if "+condition+"]"), result)
        self.assertEqual(predicate(prefix+"[n if n % 6 == 0 else 0 for n in values]"), "other")
        self.assertEqual(predicate("unfinished"),"rejected")

    def test_represented_titles(self):
        from evals.nano35_ablation import coverage
        data = {"train":[("article","Read.\nAn orchard.\nWhat?","orchard")],
                "articles":[("article","Where?\nNew country.","country")]}
        inputs = [("train","orchard","An orchard.",[]),("dev","trip","New country.",[]),
                  ("dev","unselected","Another story.",[])]
        self.assertEqual(coverage(data,inputs),{"train":1,"dev":1})
        for broken in (inputs[:1], inputs+[("train","second","An orchard.",[])],
                       [inputs[0],("dev","orchard","New country.",[])],
                       [inputs[0],("train","trip","New country.",[])]):
            with self.assertRaises(ValueError):
                coverage(data,broken)

    def test_no_net_difference_can_hide_losses(self):
        from evals.nano35_ablation import compare
        self.assertEqual(compare([True,False],[False,True]),dict(gains=1,losses=1))
        with self.assertRaises(ValueError):
            compare([True],[])
