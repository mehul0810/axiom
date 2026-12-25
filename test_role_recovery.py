"""Recovery must preserve existing scores, including executable but incorrect plans."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from evals.workflow_cases import Case
from tuning import datasets, recovery, roles


class RecoveryTests(TestCase):
    def test_visible_relations_only(self):
        for text, answer in (
            ("D arrived after C. A precedes B. C follows B.", "ABCD"),
            ("A is placed before B. C is placed after B. D follows C.", "ABCD"),
            ("A=2 B=4 C=1 D=3. Lowest first. Write without spaces or punctuation.", "CADB"),
            ("A=2 B=4 C=1 D=3. Lowest first. Write without spaces or reverse the order.", ""),
            ("Q is ahead of M. X is behind M. X before F.", "QMXF"),
            ("E=3, G=1, Y=2, W=4. Highest score first.", "WEYG"),
            ("E=3, G=1, Y=2, W=4. Use ascending order.", "GYEW"),
            ("E=3, G=1, Y=2, W=4. Ascending or descending?", ""),
            ("E=3, G=1, Y=2, W=4. Highest first. Lowest first.", ""),
            ("A before B. B before C. D before C.", ""),
            ("A before B. B before C. C before D. List in descending order.", ""),
            ("A sometimes before B. B before C. C before D.", ""),
            ("A 9 B 2 C 6 D 8. Highest first but put the smallest at the front.", ""),
            ("A -9 B 2 C 6 D 8. Highest first.", ""),
            ("A before B. B before C. C before A.", ""),
            ("A before B. B before C. C not before D.", ""),
            ("A before B. B before C. C before D. Reverse the order.", ""),
            ("A before B. B before C. C before D. E also joined.", ""),
            ("A before B. B before C. C before D." + " " * 2048, ""),
        ):
            with self.subTest(text=text[:80]):
                self.assertEqual(recovery.recover(text), answer)

    def test_only_rejected_complete_replies_recover(self):
        text = "A before B. B before C. C before D."
        cases = [Case(f"control_{i}", "reasoning", text, "ABCD") for i in range(4)]
        rows = [
            dict(status="pass", answer="ABCD", finish="stop"),
            dict(status="fail", answer="DCBA", finish="stop"),
            dict(status="fail", answer="", finish="length"),
            dict(status="fail", answer="", finish="stop"),
        ]
        reports = {arm: dict(cases=rows) for arm in ("base", "adapter")}
        original = deepcopy(reports)
        result = recovery.replay(cases, reports)
        self.assertEqual(reports, original)
        self.assertEqual(result["base"], result["adapter"])
        self.assertEqual(result["base"]["families"]["control"],
                         dict(total=4, original=1, attempted=1, recovered=1, final=2))

    def test_reject_masked_reuse_from_first_packet(self):
        with patch.object(datasets, "COUNTS", {"holdout": 1}):
            rows = [dict(family="another", prompt="C 6 before D 5", answer="CD")]
            with self.assertRaisesRegex(ValueError, "template overlap"):
                datasets.check_splits({"holdout": rows}, [], held_out=["A 2 before B 3"])

    def test_confirmation_is_independent_and_frozen(self):
        _, summary = datasets.build(roles.PROFILE, extra="confirmation")
        self.assertEqual(summary["splits"]["holdout"]["sha256"],
                         "a02f17ad33e034eadf2865c4ea0de8e84bedbace65a1cb8beb20837e9e63fff2")
        _, audit = datasets.build(roles.PROFILE, extra="audit")
        self.assertEqual(audit["splits"]["holdout"]["sha256"],
                         "a3e6536c4ca0b5bbc6c3df6ad455a76b512969fd247be94741f284f72f45cc47")
        with self.assertRaisesRegex(ValueError, "roles-v1"):
            datasets.build(extra="confirmation")
