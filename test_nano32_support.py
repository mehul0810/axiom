"""CPU checks for the 3.2 retention curriculum and prompt-only support constraint."""
from collections import Counter
import json
import unittest
from unittest.mock import patch

import numpy as np

from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER
from model.nano32 import conservative as gate, prepare, recovery_data as data, train


def example(prompt, active=1, answer=()):
    ids = [BOS, USER, *prompt, ASSISTANT, *answer]
    return np.array(ids, dtype=np.uint16), 2 + len(prompt), -1, active


def votes(table):
    return set(map(int, table[table != 0]))


def key(a, b):
    return 1 + a * 16384 + b


class SupportTests(unittest.TestCase):
    def test_only_the_prompt_contributes_and_each_pair_counts_once_per_prompt(self):
        # The same pair appears many times, with all three supported distances.
        repeated = example([600] * 15, answer=[900, 901, EOS])
        self.assertFalse(gate.support([repeated] * 31).any())
        table = gate.support([repeated] * 32)
        self.assertEqual(table.dtype, np.int32)
        self.assertEqual(table.shape, (gate.BUCKETS,))
        self.assertEqual(votes(table), {key(600, 600)})
        other = example([600] * 15, answer=[1, 2, 3, EOS])
        np.testing.assert_array_equal(gate.support([other] * 32), table)
        # Even one contrary occurrence disqualifies the pair, at any allowed distance.
        for gap in range(4):
            negative = example([600] + [750] * gap + [600], active=0)
            actual = gate.support([repeated] * 32 + [negative])
            self.assertEqual(votes(actual), set() if gap < 3 else votes(table))

    def test_zero_tokens_and_collision_abstention(self):
        # Negative one is a real vote for token ID zero followed by itself.
        self.assertEqual(votes(gate.support([example([0, 0], active=0)] * 32)), {-1})
        # These two different pair IDs map to the same 19-bit table slot.
        left, right = example([300, 308]), example([548, 304], active=0)
        self.assertEqual(votes(gate.support([left] * 32)), {key(300, 308)})
        self.assertEqual(votes(gate.support([right] * 32)), {-key(548, 304)})
        self.assertFalse(gate.support([left, right] * 32).any())

    def test_two_distinct_end_positions_and_no_contrary_evidence(self):
        pairs = [example([900, 902]), example([901, 902]), example([902, 903]),
                 example([910, 911], active=0)]
        table = gate.support(pairs * 32)
        rows = [
            example([900, 901, 902]),                         # two matches at one position
            example([900, 901, 902, 903]),
            example([900, 901, 902], answer=[902, 903]),      # answer cannot activate
            example([900, 902, 903], answer=[910, 911]),      # or veto
            example([900, 902, 903, 910, 1, 2, 911]),        # veto at distance three
            example([900, 902, 903, 910, 1, 2, 3, 911]),     # no veto at distance four
            example([]),
        ]
        for dtype in (np.uint16, np.int32):
            ids = np.zeros((len(rows), 16), dtype=dtype)
            for i, (seq, _, _, _) in enumerate(rows):
                ids[i, :len(seq)] = seq
            boundary = np.array([r[1] for r in rows])
            actual = gate.qualified(np, ids, boundary, table)
            self.assertEqual(actual.tolist(), [False, True, False, True, False, True, False])
            self.assertFalse(gate.qualified(np, ids[:, :3], boundary, table).any())


class CurriculumTests(unittest.TestCase):
    def test_new_coding_prompts_reuse_only_verified_programs(self):
        allowed = {answer for _, _, answer in data.coding.training()}
        extra = list(data.paraphrases())
        self.assertEqual(len(allowed), 216)
        self.assertEqual({kind for kind, _, _ in extra}, {"code"})
        self.assertEqual(Counter(answer for _, _, answer in extra), {a: 16 for a in allowed})
        self.assertEqual(len({q for _, q, _ in extra}), len(extra))

    def test_reframed_older_programs_are_prompt_only(self):
        earlier = prepare.prior.coding.training()
        rows = list(data.legacy())
        self.assertEqual(len(rows), 768)
        self.assertEqual([a for _, _, a in earlier], [a for _, _, a in rows])
        self.assertEqual({k for k, _, _ in rows}, {"prior"})
        self.assertTrue({q for _, q, _ in earlier}.isdisjoint(q for _, q, _ in rows))
        examples = prepare.encoded(rows)
        for seq, boundary, source, update in examples:
            self.assertEqual((len(seq), seq[-1], source, update), (boundary+1, ASSISTANT, -1, 0))
        self.assertEqual(train.alphabet(examples), [EOS])
        _, _, _, mask, learn = train.batch(examples, [EOS])
        self.assertFalse(mask.any() or learn.any())

    def test_admission_preserves_reading_pairs_and_rejects_changed_training_rows(self):
        original = json.loads(prepare.PIN.read_text())["groups"]
        record = json.loads(data.PIN.read_text())
        self.assertEqual(data.sources(), record["sources"])
        indices = record["admitted"]
        accepted = set(indices)
        self.assertEqual(indices, sorted(accepted))
        self.assertEqual(sum(record["groups"].values()), sum(original.values()) + len(indices))
        # Each contrast contributes three framings per side, in the same order.
        end = (original["evidence"] + original["reading"]) // 8 * 6
        for i in range(0, end, 6):
            for j in range(i, i+3):
                self.assertEqual(j in accepted, j+3 in accepted)
        self.assertEqual(sum(i < end for i in accepted),
                         sum(record["groups"][k] - original[k] for k in ("evidence", "reading")))
        with patch.object(data, "proposals", return_value=([], [None] * (max(indices)+1))), \
                patch.object(prepare, "encoded") as encode:
            with self.assertRaisesRegex(ValueError, "Changed recovery curriculum"):
                data.training()
            encode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
