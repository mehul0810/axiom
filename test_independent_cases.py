"""Frozen evaluation invariants. Run executable controls separately via workflows.evaluate."""

from collections import Counter
from dataclasses import asdict
import hashlib
from itertools import combinations, permutations
import json
import math
import unittest

from evals import transfer_cases, workflow_cases, workflows
from evals.independent_cases import CASES


class IndependentCasesTests(unittest.TestCase):
    def test_packet_identity_and_disjointness(self):
        packet = json.dumps([asdict(c) for c in CASES], sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(packet).hexdigest(),
                         "69cc04b8890b5e0b36ff369fb009a053a24750b98ab9e6bdfa30c9c70905c99b")
        self.assertEqual(Counter(c.category for c in CASES),
                         {"reasoning": 20, "javascript": 20, "blender": 20})
        combined = [*workflow_cases.CASES, *transfer_cases.CASES, *CASES]
        self.assertEqual(len({c.id for c in combined}), len(combined))
        self.assertEqual(len({c.prompt for c in combined}), len(combined))

    def test_only_prompts_are_sent(self):
        for case in CASES:
            with self.subTest(case=case.id):
                self.assertIn("_independent_", case.id)
                self.assertEqual(workflows.messages(case), [{"role": "user", "content": case.prompt}])
                self.assertTrue(case.expected.strip())
                if case.category == "reasoning":
                    self.assertFalse(case.reference)
                    self.assertTrue(workflows.matches(case, case.expected))
                    self.assertFalse(workflows.matches(case, case.expected + " extra"))
                else:
                    self.assertTrue(case.reference.strip())
                    self.assertNotIn(case.reference, case.prompt)
                    self.assertNotIn(case.expected, case.prompt)
                    if case.category == "blender":
                        compile(case.reference + "\n" + workflows.SCENE + case.expected, case.id, "exec")

    def test_independently_derived_answers(self):
        cache, misses = [], 0
        for key in "ABACABB":
            if key in cache:
                cache.remove(key)
            else:
                misses += 1
            cache = (cache + [key])[-2:]

        stack, popped = [], []
        for op in "AB-CD--":
            if op == "-":
                popped.append(stack.pop())
            else:
                stack.append(op)

        parking = ["".join(p) for p in permutations("JKLM")
                   if p[-1] == "M" and p.index("L") < p.index("K") == p.index("J") - 1]
        self.assertEqual(len(parking), 1)
        failed = [f for f in "ABC" if sum((f == "A", f != "B", f == "C")) == 1]
        row, col = divmod(47 - 1, 9)
        routes = {"ABD": 6 + 4, "ACBD": 3 + 2 + 4, "ACD": 3 + 8}
        answers = {
            "mix": next(n for n in range(43) if 5*n + 2*(42-n) == 135),
            "sync": math.lcm(12, 18),
            "pairs": len(list(combinations(range(7), 2))) - 4,
            "cache": misses,
            "stack": "".join(popped),
            "parking": parking[0],
            "symmetry": 5*7 - 3*5,
            "ratio": 640*900 // 1600,
            "speed": 8*4 + 5*7,
            "seats": (12-3) // 2,
            "delta": 240*80*125 // 10000,
            "parity": "".join(str(i) for i in range(1, 6) if (1 + (i%2 == 0) + (i > 3)) % 2),
            "languages": next(n for n in range(3, 300, 3) if (n - n//3) / 2 == 28),
            "route": min(routes, key=routes.get),
            "binary": "".join(k for i, k in enumerate("ABCD") if 13 & (1 << i)),
            "storage": 45*100 // (60-45),
            "votes": next(n for n in range(11) if 3*(14+n) > 2*24),
            "drift": 5*60 // (60-58),
            "locator": f"{row+1},{col+1}",
            "deduction": "".join(failed) or "NONE",
        }
        self.assertEqual({c.id: c.expected for c in CASES if c.category == "reasoning"},
                         {"reason_independent_" + k: str(v) for k, v in answers.items()})


if __name__ == "__main__":
    unittest.main()
