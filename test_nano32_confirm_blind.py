"""Review the second holdout directly from source without reading model or training artifacts."""
from collections import Counter
import re
import unittest

from evals import nano30_blind, nano31_blind, nano32_blind, nano32_confirm_blind as packet
from evals import reading_blind, reading_cases, reading_dev


def phrases(text):
    words = re.findall(r"\w+", text.casefold())
    return {tuple(words[i:i+7]) for i in range(len(words)-6)}


class ConfirmationReadingTests(unittest.TestCase):
    def test_new_stories_and_styles(self):
        earlier = set()
        for group in (reading_dev, reading_blind, nano30_blind, nano31_blind, nano32_blind):
            for pair in group.pairs():
                for text in (pair[1], pair[4]):
                    earlier.update(phrases(text))
        old_styles = {r["control"].replace(query, "")
                      for pair in nano32_blind.pairs()
                      for r, query in zip(reading_cases.pair(pair), (pair[2], pair[5]), strict=True)}
        for pair, first, second in zip(nano32_blind.pairs(), nano32_blind.rows()[::2],
                                       nano32_blind.rows()[1::2], strict=True):
            old_styles.update([first["control"].replace(pair[2], ""), second["control"].replace(pair[5], "")])
        rows = packet.rows()
        self.assertEqual(len(rows), 80)
        for field, total in (("prompt", 80), ("passage", 60), ("control", 60)):
            self.assertEqual(len({r[field] for r in rows}), total)
        styles = {}
        for entry, left, right in zip(packet.pairs(), rows[::2], rows[1::2], strict=True):
            self.assertEqual(left["style"], right["style"])
            self.assertEqual(left["control"] == right["control"], left["change"] == "facts")
            self.assertNotEqual(left["expected"], right["expected"])
            for row, source, query in zip((left, right), reading_cases.pair(entry),
                                          (entry[2], entry[5]), strict=True):
                for key in source.keys() - {"prompt", "control"}:
                    self.assertEqual(row[key], source[key])
                prompt, passage = row["prompt"], row["passage"]
                self.assertFalse(phrases(passage) & earlier)
                self.assertEqual(prompt.count(passage), 1)
                self.assertEqual(prompt.count(query), 1)
                self.assertEqual(prompt.index(query) < prompt.index(passage),
                                 row["style"] == "question_first")
                self.assertEqual(row["control"], prompt.replace(passage, ""))
                for word in row["choices"]:
                    self.assertNotRegex(row["control"], re.compile(r"\b" + word + r"\b", re.I))
                template = row["control"].replace(query, "")
                self.assertNotIn(template, old_styles)
                self.assertEqual(styles.setdefault(row["style"], template), template)
        self.assertEqual(len(set(styles.values())), 2)

    def test_balanced_pairs_and_answer_positions(self):
        rows = packet.rows()
        for key, levels in (("skill", reading_cases.SKILLS), ("change", ("question", "facts")),
                            ("style", ("question_first", "passage_first"))):
            self.assertEqual(Counter((r[key], r["position"]) for r in rows),
                             {(value, i): 20//len(levels) for value in levels for i in range(4)})
            if key != "skill":
                self.assertEqual(Counter((r[key], r["skill"]) for r in rows),
                                 {(value, skill): 10 for value in levels for skill in reading_cases.SKILLS})
        self.assertEqual(sorted(Counter((r["style"], r["change"]) for r in rows).values()), [20]*4)


if __name__ == "__main__":
    unittest.main()
