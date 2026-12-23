import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import diverse_train


class InputChecks(unittest.TestCase):
    def test_manifest_must_match_requested_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "meta.json").write_text(json.dumps({
                "sha256": "model", "spec": {"hashes": {
                    name: "expected" for name in
                    ("model.py", "tokenizer.py", "vocab.json", "config.json", "engine.py")
                }}
            }))
            (root / "manifest.json").write_text("{}")
            args = SimpleNamespace(checkpoint=root, bridge=root, data=root,
                                   manifest_sha256="wrong")
            with patch.object(diverse_train, "verify"), \
                    self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
                diverse_train.manifest_and_checkpoint(args)

    def test_manifest_must_use_parent_vocabulary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "meta.json").write_text(json.dumps({
                "sha256": "model", "spec": {"hashes": {
                    name: "expected" for name in
                    ("model.py", "tokenizer.py", "vocab.json", "config.json", "engine.py")
                }}
            }))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"vocabulary_sha256": "different"}))
            args = SimpleNamespace(checkpoint=root, bridge=root, data=root,
                                   manifest_sha256=diverse_train.digest(manifest))
            with patch.object(diverse_train, "verify"), \
                    self.assertRaisesRegex(ValueError, "vocabulary differs"):
                diverse_train.manifest_and_checkpoint(args)


if __name__ == "__main__":
    unittest.main()
