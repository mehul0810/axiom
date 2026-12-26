"""Public holdout integrity checks. Never load a model or run candidate code."""
from collections import Counter
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from evals import holdout18 as holdout


class HoldoutTests(unittest.TestCase):
    def test_frozen_manifest(self):
        data = holdout.PACKET.read_bytes()
        self.assertEqual(sha256(data).hexdigest(), holdout.SHA256)
        picks = json.loads(data)
        self.assertEqual(tuple(picks), holdout.SUITES)
        self.assertEqual({k: len(v) for k, v in picks.items()},
                         dict(repoqa=15, ifeval=16, bfcl=10, gsm8k=16))
        snippets = {(repo, index) for repo, *indices in picks["repoqa"] for index in indices}
        self.assertEqual(len(snippets), 45)
        for key in ("ifeval", "bfcl", "gsm8k"):
            self.assertEqual(len(picks[key]), len(set(picks[key])))
        with patch.object(holdout, "PACKET") as packet:
            packet.read_bytes.return_value = data + b" "
            with self.assertRaisesRegex(ValueError, "manifest hash"):
                holdout.cases()

    def test_strict_grading(self):
        call = dict(suite="bfcl", function="sample", params={"value": [2]})
        self.assertTrue(holdout.grade(call, "sample(value=2)"))
        for invalid in ("sample(2)", "sample(value=2, value=2)", "sample(value=2)\nextra"):
            self.assertFalse(holdout.grade(call, invalid))
        for suite, expected in (("repoqa", "identity"), ("gsm8k", "123")):
            case = dict(suite=suite, expected=expected)
            self.assertTrue(holdout.grade(case, " " + expected + "\n"))
            self.assertFalse(holdout.grade(case, expected + "."))
        with self.assertRaises(ValueError):
            holdout.grade(dict(suite="ifeval", rule="unsupported", params={}), "sample")

    @unittest.skipUnless((holdout.CACHE / holdout.public_repoqa.FILE).is_file(),
                         "Public data not prepared")
    def test_cached_holdout(self):
        from evals import public
        from model.nano.tokenizer import Tokenizer

        rows = holdout.cases()
        self.assertEqual(Counter(c["suite"] for c in rows),
                         dict(repoqa=15, ifeval=16, bfcl=10, gsm8k=16))
        self.assertEqual(public.digest(rows),
                         "383ed0dfcfc2b03dff8a95e4bc9c04d28f68d4e6ef735a23af3ae807da86f78d")
        old = public.packet(holdout.CACHE, expanded=True)
        for field in ("id", "prompt"):
            self.assertEqual(len({c[field] for c in old + rows}), 127)
        old_calls = {(c["function"], public.digest(c["params"])) for c in old if c["suite"] == "bfcl"}
        old_repo = [c["prompt"] for c in old if c["suite"] == "repoqa"]
        repos = holdout.public_repoqa._read((holdout.CACHE / holdout.public_repoqa.FILE).read_bytes())
        for index, *indices in json.loads(holdout.PACKET.read_bytes())["repoqa"]:
            repo = repos[index]
            for i in indices:
                fn = repo["needles"][i]
                code = repo["content"][fn["path"]].encode()[fn["start_byte"]:fn["end_byte"]].decode()
                self.assertFalse(any(code in prompt for prompt in old_repo))
        tokenizer = Tokenizer()
        for case in rows:
            self.assertLessEqual(len(tokenizer.encode(case["prompt"])), 1661)
            self.assertFalse(holdout.grade(case, ""))
            if case["suite"] == "bfcl":
                self.assertNotIn((case["function"], public.digest(case["params"])), old_calls)
                args = ", ".join(f"{k}={v[0]}" for k, v in case["params"].items())
                answer = f'{case["function"]}({args})'
            elif case["suite"] == "ifeval":
                params = case["params"]
                if case["rule"] == "startend:quotation":
                    answer = '"sample"'
                elif case["rule"] == "detectable_format:number_bullet_lists":
                    answer = "* item\n" * params["num_bullets"]
                else:
                    answer = (params["keyword"] + " ") * params["frequency"]
            else:
                answer = case["expected"]
            self.assertTrue(holdout.grade(case, answer))


if __name__ == "__main__":
    unittest.main()
