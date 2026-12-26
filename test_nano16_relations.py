"""CPU-only tests of role fitting and conservative evidence traversal."""
from copy import deepcopy
from random import Random
import unittest

from model.nano11.prepare import Screen
from model.nano11.sources import normal
from model.nano16 import facts, relations


class RelationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = facts.fit(Screen([]), set())

    def test_checked_pairs_and_filter(self):
        self.assertEqual(self.weights["training"]["rows"], facts.QUOTAS)
        first, second = facts._order(Random(facts.SEED))
        self.assertNotEqual(first[1], second[1])
        # Reject both variants even if only the second conflicts.
        held = Screen([normal(second[0])])
        result = facts.fit(held, set(), {"order": 2})
        self.assertEqual(result["training"]["rejected"], {"order": 2})
        self.assertEqual(result, facts.fit(held, set(), {"order": 2}))
        with self.assertRaises(ValueError):
            facts._check_state("Ali has the coin. Ali gives the book to Bo. Who has the coin?")

    def test_development(self):
        for kind, q, answer in facts.dev():
            with self.subTest(kind=kind, prompt=q):
                self.assertEqual(relations.predict(self.weights,q), answer)

    def test_order(self):
        q = "Mae is older than Cy but younger than Sol. Who is oldest?"
        self.assertEqual(relations.predict(self.weights,q), "Sol")
        self.assertEqual(relations.predict(self.weights,q.replace("oldest","in the middle")), "Mae")
        line = "Bea is shorter than Kit. Kit is shorter than Amy. Amy is shorter than Ken. "
        self.assertEqual(relations.predict(self.weights, line+"Who is second tallest?"), "Amy")
        self.assertEqual(relations.predict(self.weights, line+"Who is second shortest?"), "Kit")
        self.assertIsNone(relations.predict(self.weights, line+"Who is third tallest?"))
        self.assertIsNone(relations.predict(self.weights, line+"Who is tallest? Return JSON."))
        self.assertIsNone(relations.predict(self.weights, line+"Is Kit taller than Ken?"))
        for prompt in (
            "Mae is older than Cy. Cy is older than Mae. Who is oldest?",
            "Mae is older than Cy. Sol is older than Cy. Who is oldest?",
            "Mae is older than Cy. Cy is taller than Sol. Who is oldest?",
            "Mae is older than Cy. Cy is older than Sol. Who is tallest?",
            "Mae is not older than Cy. Cy is older than Sol. Who is oldest?",
            "Mae is older than Cy. Cy is older than Sol. Who is oldest and youngest?",
        ):
            self.assertIsNone(relations.predict(self.weights,prompt))
        # Suppress a learned cue. A template matcher would still return Sol.
        uncertain = deepcopy(self.weights)
        uncertain["edge"]["older"][1] = 1
        self.assertIsNone(relations.predict(uncertain,q))

    def test_state(self):
        p = "Vee takes the cup. Vee gives the cup to Bo. Next, Bo hands it to Guy. Who has the cup?"
        self.assertEqual(relations.predict(self.weights,p), "Guy")
        self.assertIsNone(relations.predict(self.weights,p.replace("Who has","Who initially held")))
        for bad in (p.replace("to Bo","to Vee"), p.replace("gives the cup","gives the lamp"),
                    p.replace("Bo hands","Vin hands"), p.replace("hands it","drops it")):
            self.assertIsNone(relations.predict(self.weights,bad))

    def test_link(self):
        p = "Kato owns the lamp. The lamp is made of wood. What material is Kato's item made of?"
        self.assertEqual(relations.predict(self.weights,p), "wood")
        self.assertIsNone(relations.predict(self.weights,p.split("What")[0]+"What does Kato own?"))
        teams = "Alex joined team Indigo. Team Indigo wears purple. "
        self.assertIsNone(relations.predict(self.weights,teams+"What team did Alex join?"))
        self.assertIsNone(relations.predict(self.weights,teams+"Where does Alex live?"))
        for bad in ("The lamp is made of glass. "+p, "Kato owns the lamp. "+p, "Kato owns the wood. "+p,
                    p + " What else?", "a "*257+p):
            self.assertIsNone(relations.predict(self.weights,bad))


if __name__ == "__main__":
    unittest.main()
