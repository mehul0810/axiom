"""Independent wording, changed constraints, abstention and training integrity."""
import json
import unittest

from model.nano23 import reading, reading_data


class FactReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = reading_data.training()
        cls.params = json.loads(json.dumps(reading.fit(cls.rows)))

    def check(self, question, expected):
        self.assertEqual(reading.predict(self.params, question), expected, question)

    def test_contrasts_and_label_integrity(self):
        self.assertEqual(len(self.rows),2160)
        self.assertEqual(len(set(q.casefold() for _,q,_ in self.rows)),len(self.rows))
        for left,right in zip(self.rows[::2],self.rows[1::2],strict=True):
            self.assertEqual(left[0],right[0])
            for (_,_,wrong),(k,q,a) in ((left,right),(right,left)):
                self.assertNotEqual(wrong,a)
                with self.assertRaises(ValueError):
                    reading_data.verify(k,q,wrong)
                with self.assertRaises(ValueError):
                    reading_data.verify(k,q,a+" extra")
                self.check(q,a)
        self.assertEqual(self.params,reading.fit(reversed(self.rows)))
        self.assertLess(len(json.dumps(self.params)),4000)

    def test_independent_legend_and_boundary(self):
        table = "Rey scored 24 points. Nao scored 12 points. Dale scored 15 points. "
        self.check(table + "Which players scored at least 15 points in alphabetical order as a JSON array?",
                   '["Dale","Rey"]')
        self.check(table + "Who scored over 15 points? Name only.", "Rey")
        self.check(table + "How many players scored fewer than 15 points? Answer with an integer.", "1")
        self.check(table + "How many players scored fewer than 15 points? Number only.", "1")
        self.check(table + "List players with 15 points or more as a JSON array.", '["Rey","Dale"]')
        self.check(table + "Does Dale have more than 15 points?", "no")
        self.check(table + "Does Dale have at least 15 points?", "yes")
        self.check(table + "What is the combined point count?", "51")
        self.check(table + "Name the players by decreasing score, separated by commas and spaces.",
                   "Rey, Dale, Nao")

    def test_new_structures_and_changed_rank(self):
        table = "Scores: Blue=17, Red=62, Gold=6 and Orange=43. "
        self.check(table+"Please return the name with the second highest score.", "Orange")
        self.check(table+"Which team has the second lowest score?", "Blue")
        self.check(table+"List all teams with 17 or fewer, one per line.", "Blue\nGold")
        self.check(table+"List all teams with 17 or fewer in descending order as a JSON array.", '["Blue","Gold"]')
        self.check(table+"Who has the highest score? Number only.", None)
        self.check(table+"Who has the highest score? Name only.", "Red")

    def test_transitive_direction_and_ambiguity(self):
        table = "Miko is older than Pat. Yen is younger than Pat. "
        self.check(table + "Which person is the youngest?", "Yen")
        self.check(table + "Who is oldest?", "Miko")
        self.check("Tia is older than Sam and Tia is older than Lux. Who is youngest?", None)
        self.check("Tia is older than Sam and Sam is older than Tia. Who is oldest?", None)
        self.check("A is shorter than b. b is shorter than a. Who is the tallest?", None)
        self.check("Tia is older than Sam and Sam is taller than Lux. Who is tallest?", None)

    def test_abstain_on_unsupported_or_conflicting_qualifiers(self):
        for q in ("Ana has 9 votes, Bea has 9 votes. Who has the most votes?",
                  "Ana has 3 votes, Bea has 9 coins. Who has the most votes?",
                  "Ana has 3 votes, Bea has 9 votes. Who has the most badges?",
                  "Ana has 3 votes, Bea has 9 votes. List the names with over 2 votes as a JSON array. Word only.",
                  "Ana has 3 votes, Bea has 9 votes. List the names by decreasing score.",
                  "Ana has 3 votes, Bea has 9 votes, Alec has 9 votes, Zara has 1 vote. Who has the second most votes?",
                  "Ana has 3 votes, Ana has 9 votes. Who has the most votes?",
                  "Ana has 3 votes, Bea has 9 votes. Who has at least 3 votes? Name only.",
                  "Ana has 3 votes, Bea has 9 votes. List the names with over 1 vote as a JSON object.",
                  "Ana has 3 votes, Bea has 9 votes. List names with over 2 votes except Ana.",
                  "Ana has 3 votes, Bea has 9 votes. Who has the most votes? Then print more.",
                  None, "", "y"*5000, "A has 3, B has 5. Who has the most?\x00"):
            self.check(q,None)

    def test_training_required_and_contradictions_rejected(self):
        family, prompt, answer = self.rows[0]
        self.assertIsNone(reading.predict(reading.fit([]),prompt))
        self.assertIsNone(reading.predict(reading.fit(self.rows[:1]),prompt))
        with self.assertRaises(ValueError):
            reading.fit([*self.rows,(family,prompt,self.rows[1][2])])
        with self.assertRaises(ValueError):
            reading.fit([(family,prompt,"not in source")])
