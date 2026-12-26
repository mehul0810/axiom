"""Synthetic CPU coverage for the base-model comparison, no downloads or Metal."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from evals import nano29_peers as peers


class BasePeers(unittest.TestCase):
    def test_only_pinned_base_models_and_prompt_only_packets(self):
        pins = json.loads(peers.PINS.read_text())
        self.assertEqual({k: v["repo"] for k, v in pins.items()}, {
            "pythia-70m": "EleutherAI/pythia-70m", "smollm2-135m": "HuggingFaceTB/SmolLM2-135M"})
        for spec in pins.values():
            self.assertEqual(set(spec["files"]), set(peers.FILES))
            self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$")
            for digest in spec["files"].values():
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
        row = dict(id="id", prompt="Text")
        with patch.object(peers, "model_session") as session:
            for packet in ([], [row, row], [dict(row, expected="secret")], [dict(row, prompt=None)]):
                with self.assertRaises(ValueError):
                    peers.run(packet, peers.PYTHIA)
            with self.assertRaises(ValueError):
                peers.run([row], "smollm2-135m-instruct")
            session.assert_not_called()

    def test_offline_verification_rejects_mutated_files_and_unlisted_paths(self):
        key = peers.SMOL
        spec = json.loads(peers.PINS.read_text())[key]
        with tempfile.TemporaryDirectory() as tmp, patch.object(peers, "CACHE", Path(tmp)), \
                patch.object(peers, "PINS", Path(tmp) / "pins.json"), \
                patch.object(peers, "version", return_value="test"):
            folder = peers.CACHE / key
            folder.mkdir()
            for name in peers.FILES:
                (folder / name).write_bytes(name.encode())
                spec["files"][name] = sha256(name.encode()).hexdigest()
            peers.PINS.write_text(json.dumps({key: spec}))
            info = peers.verify(key)
            self.assertEqual(info["weights"], spec["files"]["model.safetensors"])
            self.assertEqual((info["context"], info["max_tokens"]), (2048, 384))
            for name in peers.FILES:
                (folder / name).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "digest"):
                    peers.verify(key)
                (folder / name).write_bytes(name.encode())
            spec["files"]["../extra"] = "0" * 64
            peers.PINS.write_text(json.dumps({key: spec}))
            with self.assertRaisesRegex(ValueError, "pin"):
                peers.verify(key)

    def test_plain_prompt_reserves_entire_generation_budget(self):
        tok = Mock()
        tok.encode.return_value.ids = [9] * 1664
        self.assertEqual(len(peers._prompt(tok, "  Plain\n")), 1664)
        tok.encode.assert_called_once_with("  Plain\n", add_special_tokens=False)
        for count in (0, 1665):
            tok.encode.return_value.ids = [9] * count
            with self.assertRaises(ValueError):
                peers._prompt(tok, "test")

    def test_only_eos_stops_and_it_counts_but_is_not_decoded(self):
        tok = Mock()
        tok.decode.return_value = " raw\n"
        row = peers._completion(tok, 0, [(1, None), (2, None), (0, None), (3, None)])
        tok.decode.assert_called_once_with([1, 2], skip_special_tokens=False)
        self.assertEqual(row, dict(answer=" raw\n", route="language", generation_tokens=3,
                                   finish_reason="stop"))
        for n, end, reason in [(0, [0], "stop"), (383, [0], "stop"), (384, [0], "length")]:
            row = peers._completion(tok, 0, ((i, None) for i in [7] * n + end))
            self.assertEqual((row["finish_reason"], row["generation_tokens"]), (reason, min(n+1, 384)))
            tok.decode.assert_called_with([7] * n, skip_special_tokens=False)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            peers._completion(tok, 0, [(1, None)] * 383)


if __name__ == "__main__":
    unittest.main()
