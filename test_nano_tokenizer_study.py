"""CPU checks for the Nano vocabulary comparison."""
import unittest
from unittest.mock import Mock, patch

from model.nano import tokenizer as nano
from model.nano_lab import tokenizer_study as study


class TokenizerStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = dict(prose=["river river 123456789"], train_code=[["tag", "question", "answer"]],
                        train_language=[["kind", "first", "second"]], text_dev=["uncounted"],
                        code_dev=[["dev", "different", "isolated"]])
        cls.tok = study.DigitTokenizer(cls.data, study.SIZES[0])

    def test_fit_reads_only_training_payloads(self):
        self.assertEqual(list(study.training_texts(self.data)),
                         ["river river 123456789", "question", "answer", "first", "second"])
        modified = dict(self.data, text_dev=["rivernevermore"] * 100, code_dev=[])
        other = study.DigitTokenizer(modified, study.SIZES[0])
        self.assertEqual(self.tok.bpe.to_str(), other.bpe.to_str())
        self.assertIsNotNone(self.tok.bpe.token_to_id("river"))
        self.assertIsNone(self.tok.bpe.token_to_id("rivernevermore"))

    def test_byte_coverage_round_trip_and_reserved_gaps(self):
        self.assertEqual(self.tok.ids[:257], [*range(256), 260])
        self.assertTrue(set(study.RESERVED).isdisjoint(self.tok.ids))
        text = "<USER>\n\t🙂 e\u0301 હું ０１２ 0007\r\n"
        ids = self.tok.encode(text)
        self.assertEqual(self.tok.decode(ids), text)
        self.assertEqual(self.tok.encode("0007"), [self.tok.encode(c)[0] for c in "0007"])

    def test_digit_probe_checks_full_range_and_detects_merges(self):
        stats = study.numbers(self.tok)
        self.assertEqual(stats["one_per_digit"], 9999)
        self.assertEqual(stats["tokens"], 38889)
        self.assertEqual(stats["exact_round_trips"], 9999)
        self.assertLess(study.numbers(nano.Tokenizer())["one_per_digit"], 9999)

    def test_content_metrics_weight_tokens_and_count_pair_framing_separately(self):
        rows = [("é 2", "3"), ("0" * 251, "1"), ("0" * 252, "2")]
        metrics = study.measure(self.tok, rows)
        tokens = sum(len(self.tok.encode(text)) for pair in rows for text in pair)
        self.assertEqual(metrics["bytes"], 510)
        self.assertEqual(metrics["bytes_per_token"], 510 / tokens)
        self.assertEqual(metrics["whitespace_fields"], 7)
        self.assertEqual(metrics["split_fraction"], 3 / 7)
        self.assertEqual(metrics["over_256_with_framing"], 1)
        self.assertEqual(metrics["exact_round_trips"], 3)
        self.assertEqual(study.measure(self.tok, [("1" * 254,)])["over_256_with_framing"], 0)

    def test_fragmentation_handles_shared_offsets_and_excludes_whitespace(self):
        self.assertEqual(study.field_counts(self.tok, "\t 🙂   1\n22  river \r"), (4, 2))
        self.assertEqual(study.field_counts(self.tok, "  \n"), (0, 0))

    def test_larger_cap_reports_only_realized_tokens_when_merges_run_out(self):
        # Keep the original vocabulary as a strict lower bound, scaled to this fixture.
        small = study.DigitTokenizer(self.data, 260)
        with patch.object(study, "SIZES", (260, 512)), patch.object(nano, "Tokenizer", return_value=small):
            arms = study.compare(self.data)["arms"]
        self.assertEqual(arms["digits_16k"]["unfilled_slots"], 0)
        large = arms["digits_32k"]
        self.assertEqual(large["requested_content_ids"], 512)
        self.assertEqual(large["content_ids"], len(self.tok.ids))
        self.assertEqual(large["unfilled_slots"], 512 - len(self.tok.ids))
        self.assertEqual(large["vocabulary_with_roles"], len(self.tok.ids) + 4)

    def test_invalid_results_are_never_accepted(self):
        with self.assertRaisesRegex(ValueError, "Empty"):
            study.measure(self.tok, [])
        for ids, decoded in (([nano.USER], "ok"), ([100], "corrupt"), ([], "ok")):
            tok = Mock()
            tok.encode.return_value = ids
            tok.decode.return_value = decoded
            with self.assertRaisesRegex(ValueError, "round trip"):
                study.measure(tok, [("ok",)])
        with self.assertRaisesRegex(ValueError, "vocabulary size"):
            study.compare(self.data)
