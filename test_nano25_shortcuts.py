"""Verify training splits and reader scoring without a fitted model or NumPy."""
from collections import Counter
import unittest
from unittest.mock import patch

from evals import nano25_shortcuts as shortcuts


class ShortcutTests(unittest.TestCase):
    def test_generated_splits_and_question_coverage(self):
        result = shortcuts.diagnostic()
        self.assertNotIn("reader", result)
        self.assertEqual([result[k] for k in ("rows", "templates", "distinct_instructions",
                                             "distinct_passages", "distinct_questions",
                                             "distinct_answers")], [4032, 48, 3, 2016, 210, 136])
        for name, expected in (("held_out_draws", (3072, 960, 954, 689)),
                               ("held_out_templates", (3024, 1008, 0, 0))):
            with self.subTest(split=name):
                split = result[name]
                self.assertEqual((split["train_rows"], split["dev_rows"],
                                  split["matched_question_rows"], split["correct"]), expected)

    def test_uses_training_position_only(self):
        train = [("note", "Copy.\n\nMeet at River Park.\n\nWhere?", "River Park")]
        dev = [("note", "Copy.\n\nGo to Lake View!\n\nWhere?", "Lake View"),
               ("note", "Copy.\n\nLake View is open.\n\nWhere?", "Lake View"),
               ("note", "Copy.\n\nGo to Lake View!\n\nWhich venue?", "Lake View"),
               ("note", "Copy.\n\nNo location given.\n\nWhere?", "unknown")]
        self.assertEqual(shortcuts.score(train, dev),
                         dict(train_rows=1, dev_rows=4, matched_question_rows=3, correct=1))
        with self.assertRaisesRegex(ValueError, "word position"):
            shortcuts.score([("note", train[0][1], "Elsewhere")], dev)

    def test_reject_changed_inputs_before_generation(self):
        original = shortcuts.Path.read_bytes
        for name in ("fits.json", "reader_fit.json", "passages.py", "reader.py"):
            def changed(path):
                return original(path) + (b" " if path.name == name else b"")

            with self.subTest(name=name), patch.object(shortcuts.Path, "read_bytes", changed), \
                    patch.object(shortcuts.passages, "training") as generate:
                with self.assertRaises(ValueError):
                    shortcuts.training_rows(verify_reader=True)
                generate.assert_not_called()

    def test_disjoint_template_folds_keep_both_questions_and_swaps_together(self):
        rows = shortcuts.training_rows()
        held = Counter()
        for fold in range(4):
            train, dev = shortcuts.split(rows, fold=fold)
            self.assertEqual(len(train), 3024)
            self.assertEqual(Counter(train + dev), Counter(rows))
            self.assertEqual(Counter(row[0] for row in dev),
                             {genre: 168 for genre in shortcuts.passages._GENRES})
            self.assertEqual(sum(a == "unknown" for _, _, a in dev), 84 if fold == 3 else 0)
            selected = set(dev)
            for i in range(0, len(rows), 4):
                self.assertIn(sum(row in selected for row in rows[i:i + 4]), (0, 4))
            held.update(dev)
        self.assertEqual(held, Counter(rows))

    def test_missing_facts_and_abstentions_do_not_inflate_exact_or_pair_scores(self):
        rows = [("note", str(i), a) for i, a in enumerate(
            ["a", "b", "c", "unknown", "d", "unknown", "e", "f"])]
        guesses = dict(zip(map(str, range(8)), ["a", "b", "c", None, "d", "x", None, "f"]))
        self.assertEqual(shortcuts.reader_counts(rows, guesses), dict(
            rows=8, answerable=6, exact=5, answerable_abstentions=1,
            answerable_pairs=2, complete_pairs=1, unknown=2, unknown_abstentions=1))

    def test_opt_in_refits_never_predict_training_prompts(self):
        def predict(seen, prompt):
            self.assertNotIn(prompt, seen)
            return None

        with patch("model.nano25.reader.fit", side_effect=lambda rows: {q for _, q, _ in rows}) as fit, \
                patch("model.nano25.reader.predict", new=predict):
            result = shortcuts.diagnostic(reader=True)["reader"]
        self.assertEqual(fit.call_count, 6)
        self.assertEqual(len(fit.call_args_list[1].args[0]), 3024)
        self.assertEqual(result["size_matched_draws"]["answerable_pairs"], 468)
        self.assertEqual(result["pooled_templates"]["answerable_abstentions"], 3948)
        self.assertEqual(result["templates_on_same_draws"]["answerable_abstentions"], 948)
        self.assertEqual(result["held_out_draws"]["answerable_pairs"], 468)


if __name__ == "__main__":
    unittest.main()
