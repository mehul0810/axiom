"""Recover answers from rendered relation statements, independently of the labeller."""
from collections import Counter
import re
from unittest import TestCase
from unittest.mock import patch

from model.nano34 import lessons


def template(text):
    # Recover filled-in slots without using the generator's token search or resolve().
    pattern = re.escape(text)
    for key in "abcxy":
        pattern = pattern.replace(re.escape("{"+key+"}"), f"(?P<{key}>[A-Za-z]+)")
    return re.compile(pattern)


class RenderedRelations(TestCase):
    def test_joins_swaps_and_missing_evidence(self):
        for part, domains, n in (("train", lessons.WHICH, 192), ("calibration", lessons.CALIBRATE, 64),
                                 ("dev", lessons.DEVELOP, 48)):
            groups = iter(lessons.contrasts(part))
            for pool, links, objects, first, second, query in domains:
                words = [w.casefold() for s in (pool, links, objects) for w in s.split()]
                self.assertEqual(len(set(words)), len(words))
                left, right, question = map(template, (first, second, query))

                def parse(row):
                    kind, prompt, answer, _ = row
                    names = {m["b"]: m["a"] for m in left.finditer(prompt)}
                    topics = {m["c"]: m["b"] for m in right.finditer(prompt)}
                    (topic,) = question.findall(prompt)
                    self.assertEqual(len(topics), 4)
                    self.assertEqual(len(set(topics.values())), 4)
                    self.assertEqual(len(names), 3 if kind == "missing" else 4)
                    self.assertEqual(len(set(names.values())), len(names))
                    self.assertEqual(names.get(topics[topic], "unknown"), answer)
                    self.assertEqual(kind == "missing", topics[topic] not in names)
                    return names, topics, topic

                changed_question = 0
                for _ in range(n):
                    one, two = next(groups)
                    self.assertEqual((one[0], two[0]), ("join", "join"))
                    self.assertEqual(one[2:], two[2:][::-1])
                    self.assertNotEqual(one[2], one[3])
                    names, topics, target = parse(one)
                    other, bindings, asked = parse(two)
                    self.assertEqual(topics, bindings)
                    if target == asked:
                        self.assertEqual(set(names.values()), set(other.values()))
                        self.assertEqual(sum(names[k] != other[k] for k in names), 2)
                    else:
                        self.assertEqual(names, other)
                        changed_question += 1
                    if part == "train":
                        absent, full = next(groups)
                        self.assertEqual(absent[2:], ("unknown", None))
                        self.assertEqual(full[2:], one[2:])
                        self.assertEqual(parse(full), (names, topics, target))
                        self.assertIn("write unknown", full[1])
                        self.assertIn("write unknown", absent[1])
                        del names[topics[target]]
                        self.assertEqual(parse(absent), (names, topics, target))
                self.assertEqual(changed_question, n//2)
            self.assertIsNone(next(groups, None))

    def test_direct_bindings_and_balanced_positions(self):
        groups = iter(lessons.associations("train"))
        for names, topics, intro, statements, questions in lessons.DOMAINS:
            facts = list(map(template, statements))
            queries = list(map(template, questions))
            counts = Counter()
            for _ in range(128):
                first, second = next(groups)
                self.assertEqual(first[2:], second[2:][::-1])
                for kind, prompt, correct, other in (first, second):
                    self.assertEqual(kind, "direct")
                    self.assertIn(intro, prompt)
                    (wanted,) = [m["y"] for q in queries for m in q.finditer(prompt)]
                    self.assertIn(wanted, topics.split())
                    self.assertIn(correct, names.split())
                    matches = sorted((m.start(), m["y"], m["x"]) for p in facts for m in p.finditer(prompt))
                    self.assertEqual(len(matches), 4)
                    self.assertEqual([x for _, y, x in matches if y == wanted], [correct])
                    self.assertIn(other, [x for _, y, x in matches if y != wanted])
                    counts[next(i for i, (_, y, _) in enumerate(matches) if y == wanted)] += 1
            self.assertEqual(counts, {i: 64 for i in range(4)})
        self.assertIsNone(next(groups, None))

    def test_split_by_fact_text_and_instruction(self):
        prior, prompts = set(), set()
        for part, n in (("train", 9216), ("calibration", 512), ("dev", 384)):
            rows = [q for gen in (lessons.contrasts, lessons.associations) for g in gen(part) for _, q, _, _ in g]
            self.assertEqual(len(set(rows)), n)
            self.assertFalse(prompts.intersection(rows))
            prompts.update(rows)
            # The block with the facts is the only line containing four or more sentences.
            passages = {next(line for line in q.splitlines() if line.count(".") >= 4) for q in rows}
            self.assertFalse(prior.intersection(passages))
            prior.update(passages)
            if part != "train":
                self.assertFalse(any(i in q for i in lessons.earlier.INSTRUCTIONS for q in rows))

    def test_ambiguous_or_duplicate_relation_fails(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            lessons.edge("Tim and Ned share the blue bag.", ["Tim", "Ned"], ["blue"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            lessons.resolve(["Tim has blue.", "Ned has blue."], "Where?", ["Tim", "Ned"], ["blue"], [])
        with self.assertRaisesRegex(ValueError, "Invalid"):
            lessons.resolve(["Tim has blue."], "Where?", ["Tim"], ["blue"], [])

    def test_excerpts_are_exact_unique_continuations(self):
        sentence = "An old cottage stood beside a quiet valley where children crossed the water each summer evening."
        with patch.object(lessons, "read", return_value={"prose": [sentence, sentence, "Too short."]}):
            ((row,),) = lessons.excerpts()
        kind, prompt, answer, foil = row
        self.assertEqual((kind, foil), ("quote", None))
        clue = re.search(r'Which word follows "([^"]+)"', prompt)[1]
        self.assertIn(sentence, prompt)
        self.assertEqual(sentence.count(clue), 1)
        self.assertIn(clue+" "+answer, sentence)
