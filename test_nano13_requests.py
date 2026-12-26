import json
import unittest
from itertools import islice

from model.nano12.spans import LIMIT, WORD
from model.nano13 import requests, values as v


class TypedRequests(unittest.TestCase):
    def test_seed_controls_complete_pairs(self):
        def sample(seed):
            return list(islice(requests.records(seed), 16))

        self.assertEqual(sample(24), sample(24))
        self.assertNotEqual(sample(24), sample(25))

    def test_counterfactuals_and_source_roles(self):
        roles, counts = set(), set()
        for i, pair in enumerate(islice(requests.records(19), 256)):
            self.assertNotEqual(pair[0][1], pair[1][1])
            outputs = []
            for kind, prompt, answer, tags in pair:
                self.assertEqual(kind, "call" if i % 2 else "request")
                words = list(WORD.finditer(prompt))
                self.assertEqual(len(tags), len(words))
                self.assertLessEqual(len(tags), LIMIT)
                self.assertEqual(v.decode(prompt, words, tags), answer)
                data = json.loads(answer)
                self.assertEqual(v.compact(data), answer)
                if kind == "call":
                    self.assertEqual(list(data), ["name", "arguments"])
                    self.assertIn(data["name"], prompt)
                    data = data["arguments"]
                outputs.append(data)
                roles.update(role for role, _ in tags)
                counts.add(len(data))
            first, second = outputs
            if i % 2:
                self.assertEqual(json.loads(pair[0][2])["name"], json.loads(pair[1][2])["name"])
            self.assertEqual(list(first), list(second))
            self.assertEqual(sum(v.compact(first[k]) != v.compact(second[k]) for k in first), 1)
        # These examples have an explicit key before each value. Only the
        # separate tabular lessons use COLUMN for a list of field names.
        self.assertEqual(roles, set(range(v.ROLES)) - {v.COLUMN})
        self.assertEqual(counts, {1, 2, 3, 4, 5})


if __name__ == "__main__":
    unittest.main()
