import unittest
from itertools import islice

from model.nano12.spans import LIMIT, WORD
from model.nano15 import bridges, links


class BridgeTests(unittest.TestCase):
    def test_teacher_and_parent_are_different_roles(self):
        facts = ("Ana is the parent of Hana. Finn is a student of Omar. "
                 "Raj teaches Ana, while Pia is Finn's child. ")
        self.assertEqual(bridges.solve(facts + "Who teaches Pia's parent?"), "Omar")
        self.assertEqual(bridges.solve(facts + "Whose parent does Raj teach?"), "Hana")
        swapped = facts.replace("of Omar", "of Raj").replace("Raj teaches", "Omar teaches")
        self.assertEqual(bridges.solve(swapped + "Who teaches Pia's parent?"), "Raj")

    def test_category_rule_in_both_directions(self):
        facts = ("Items marked with a heart go in the box. The dish is red. "
                 "Every blue item bears a heart, while there is a leaf on every red item. "
                 "The blue item is the cup. Everything with a leaf on it goes in the bin. ")
        self.assertEqual(bridges.solve(facts + "Where should the dish go?"), "bin")
        self.assertEqual(bridges.solve(facts + "Which object goes in the box?"), "cup")

    def test_reject_incomplete_ambiguous_or_misread_assignments(self):
        facts = "Lina owns the dish. Omar owns the jug. The jug is blue. "
        for extra in ("", "The dish is blue. ", "The dish is not red. ",
                      "The dish is red. The dish is green. "):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                bridges.solve(facts + extra + "Who owns the blue item?")

    def test_deterministic_pairs_with_a_single_change(self):
        groups = list(islice(bridges.groups(173), 500))
        self.assertEqual(groups, list(islice(bridges.groups(173), 500)))
        modes = set()
        for first, second in groups:
            self.assertNotEqual(first[1], second[1])
            self.assertNotEqual(first[2], second[2])
            a, b = links._split(first[0]), links._split(second[0])
            self.assertNotEqual(a[0] == b[0], a[1] == b[1])
            modes.add(a[0] == b[0])
            for prompt, answer, index in (first, second):
                words = WORD.findall(prompt)
                self.assertLessEqual(len(words), LIMIT)
                self.assertFalse(any(w.isdecimal() for w in words))
                self.assertTrue(answer.isalpha())
                self.assertEqual(prompt.count(answer), 1)
                self.assertEqual(index, words.index(answer))
        self.assertEqual(modes, {True, False})
