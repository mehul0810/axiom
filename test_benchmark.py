import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals import benchmark as b


def sample(model="one", token="input"):
    settings = dict(items=[["ifeval", "a"]])
    manifest = dict(settings=settings, host="mac", revision="1", model=model, engine="native")
    rows = [dict(id="a", suite="ifeval", passed=None, prompt_ids_sha256=token)]
    return dict(manifest=manifest, protocol=b.digest(settings), model=model, engine="native",
                rows=rows, result_hash=b.digest(rows))


class BenchTests(unittest.TestCase):
    def test_scores(self):
        self.assertTrue(b.grade("gsm8k", "-1234", "reasoning\n#### -1,234"))
        for answer in ("#### 4 or 5", "#### 4\nmore", "#### 4,", "4"):
            self.assertFalse(b.grade("gsm8k", "4", answer))
        self.assertFalse(b.grade("mmlu_pro", "B", "A or B"))
        self.assertIsNone(b.grade("ifeval", None, "text"))

    def test_external(self):
        packet = dict(suite="ifeval", grader="tool", revision="v1",
                      result_hash=sample()["result_hash"], grades={"a": False})
        for change in (dict(grades={}), dict(grades={"a": 1}), dict(result_hash="stale")):
            with self.assertRaises(ValueError):
                b.score(sample(), dict(packet, **change))
        result = b.score(sample(), packet)
        b.validate(result)
        self.assertIs(result["rows"][0]["passed"], False)

    def test_resume(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            run = sample()
            manifest = run["manifest"]
            self.assertEqual(b.resume(path, manifest), [])
            row = run["rows"][0]
            checksum = b.digest([b.digest(manifest), row])
            b.save(path / "0.json", dict(row, checksum=checksum))
            self.assertEqual(b.resume(path, manifest), [row])
            with self.assertRaises(ValueError):
                b.resume(path, dict(manifest, revision="2"))
            b.save(path / "0.json", dict(row, passed=True, checksum=checksum))
            with self.assertRaises(ValueError):
                b.resume(path, manifest)

    def test_third_arm(self):
        with patch.object(b, "read", side_effect=[sample(), sample("two"), sample("two", "other")]):
            with self.assertRaisesRegex(ValueError, "input tokens"):
                b.compare([Path("a"), Path("b"), Path("c")], None)
