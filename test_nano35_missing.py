"""The missing-evidence diagnostic counts only newly lost exact answers."""
import unittest

from evals.nano35_missing import count


class MissingAnswers(unittest.TestCase):
    def test_check_whole_words_only_on_prior_successes(self):
        prompts = [dict(prompt="a", missing="blue vases") for _ in range(5)]
        before = [("unknown", True, 2)]*9 + [("blue", True, 2)]
        after = [("blue", True, 2), ("blue", True, 2),
                 ("blue", True, 2), ("vase", True, 2),
                 ("blue", True, 2), ("", False, 12),
                 ("blue", True, 2), (" unknown ", True, 2),
                 ("blue", True, 2), ("blue", True, 2)]
        self.assertEqual(count(prompts, before, after),
                         dict(lost=3, stopped=2, empty=1, alphabetic=2, prompt_word=1))
        with self.assertRaises(ValueError):
            count(prompts, before, after[:-1])
