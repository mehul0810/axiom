"""Timing harness tests. No model loading, generation or network access."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import speed


class SpeedTests(unittest.TestCase):
    def test_packet_and_immutable_inputs(self):
        speed.verify_prompts()
        with patch.object(speed, "PROMPTS_SHA", "changed"), self.assertRaises(ValueError):
            speed.verify_prompts()
        with patch.object(speed.run, "packet", return_value=[speed.PROMPTS[0]]*24):
            with self.assertRaises(ValueError):
                speed.verify_prompts()

    def test_warmups_and_balanced_order(self):
        report = dict(warmups=[], samples=[], mlx_peak_bytes=1)
        record = Mock()
        def measure(row):
            return dict(id=row["id"], answer="dummy", seconds=1.25, ttft_seconds=.2,
                        first_text_seconds=None, decode_tokens_s=12,
                        prompt_ids_sha256=row["id"], mlx_peak_bytes=120,
                        process_peak_rss_bytes=500)
        speed.benchmark(report, measure, record)
        self.assertEqual(record.call_count, 12)
        self.assertEqual(len(report["warmups"]), 3)
        self.assertEqual(len(report["samples"]), 9)
        for position in range(3):
            self.assertEqual(len({s["id"] for s in report["samples"][position::3]}), 3)
        self.assertEqual(report["mlx_peak_bytes"], 120)
        self.assertNotIn("answer", report["samples"][0])
        self.assertEqual(report["per_prompt"]["chat"]["seconds"], dict(count=3,median=1.25))
        self.assertEqual(report["per_prompt"]["chat"]["first_text_seconds"], dict(count=0,median=None))
        with self.assertRaises(ValueError):
            speed.summarize(report["samples"][:-1])

    def test_shared_timing(self):
        tokenizer, mx = Mock(), Mock()
        tokenizer.apply_chat_template.return_value = [4,5]
        def fake_stream(model, tok, prompt, max_tokens):
            self.assertEqual(max_tokens, 128)
            for n in range(1,4):
                yield SimpleNamespace(text="a" if n < 3 else "", finish_reason="stop" if n==3 else None,
                                      prompt_tokens=2, generation_tokens=n, generation_tps=123, prompt_tps=10)
        with patch.object(speed.run.time, "perf_counter", side_effect=[0,.1,.5,.75,1,1.25]):
            sample = speed.run.measure(speed.PROMPTS[0], None, tokenizer, mx, fake_stream, speed.CAP)
        self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"])
        self.assertEqual(sample["ttft_seconds"], .5)
        self.assertEqual(sample["decode_tokens_s"], 4)
        self.assertEqual(sample["non_eos_tokens"], 2)

    def test_missing_offline_environment(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            log = Path(tmp)/"result.json"
            self.assertEqual(speed.worker("qwen3-4b",log), 1)
            self.assertIn("Missing offline settings", log.read_text())

    def test_model_hash_rejection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(speed, "LOCAL", Path(tmp).resolve()):
            model = speed.LOCAL / "qwen-models/qwen3-4b"
            model.mkdir(parents=True)
            (model/"config.json").write_text("{}")
            (model/"model.safetensors").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError,"Unexpected snapshot"):
                speed.verify_model("qwen3-4b")
