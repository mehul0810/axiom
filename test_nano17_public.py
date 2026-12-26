"""No model calls and no execution of generated code during the public audit."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))

from evals import nano17_public as audit, public, public_code


class Diagnostics(unittest.TestCase):
    def test_code_shape_only_and_last_fence(self):
        required = {"f": (ast.FunctionDef, {2})}
        for source, expected in (
            ("\x00", "rejected_source"),
            ("def f(", "parse_failed"),
            ("def g(x,y): pass", "missing_definition"),
            ("def f(x): pass", "incompatible_arity"),
            ("def f(x,y,*,z): pass", "incompatible_arity"),
            ("def f(x,/,y,z=0): pass", "definitions_present"),
            ("raise RuntimeError()\ndef f(*args): pass", "definitions_present"),
            ("```py\ndef g(): pass\n```\n```python\ndef f(a,b): pass\n```", "definitions_present"),
        ):
            self.assertEqual(audit._python(source, required), expected)

    def test_text_format_separate_from_wrong_value(self):
        case = dict(suite="bfcl", function="demo.f", params={"x": [2]})
        self.assertEqual(audit._failure(case, "demo.f(x=4)"), "wrong_argument_values")
        self.assertEqual(audit._failure(case, "demo.f(2)"), "invalid_call_or_signature")
        self.assertEqual(audit._failure(case, "f(x=2)"), "missing_function_name")
        self.assertEqual(audit._failure(case, "```py\ndemo.f(x=2)\n```"), "contains_valid_fenced_call")
        self.assertEqual(audit._failure(dict(suite="gsm8k"), "4"), "wrong_integer")
        self.assertEqual(audit._failure(dict(suite="gsm8k"), "4."), "not_bare_integer")
        self.assertEqual(audit._failure(dict(suite="repoqa", prompt="def other():"), "other"),
                         "wrong_listed_name")

    def test_recount_refuses_invalid_rows_and_never_exports_text(self):
        case = dict(id="private-id", prompt="private-prompt", suite="gsm8k", expected="8")
        row = dict(id=case["id"], suite=case["suite"], prompt_sha256=public.digest(case["prompt"]),
                   answer="private-answer", passed=False, finish_reason="stop", action=False,
                   generation_tokens=3, prompt_tokens=8)
        arm = dict(model="axiom-nano-1.7", scores={"gsm8k": 0}, passed=0, cases=[row])

        def check(**changes):
            return audit._summary([case], dict(arm, cases=[dict(row, **changes)]), [8], {}, {})

        self.assertNotIn("private", json.dumps(check()))
        self.assertEqual(check(answer=" ")["empty"], 1)
        for changes in (dict(prompt_tokens=7), dict(answer="8"), dict(action=1),
                        dict(finish_reason="length"), dict(prompt_sha256="x")):
            with self.assertRaises(ValueError):
                check(**changes)

    def test_exact_comparisons_preserve_whitespace(self):
        row = dict(id="a", suite="gsm8k", answer="5", passed=False)
        self.assertEqual(audit._compare([row], [dict(row, answer="5 ")]),
                         dict(same=0, changed=1, wins=0, losses=0))

    def test_require_trusted_hash(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audit._reports(Path("unused"), None)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                audit._read(path, "0"*64)


@unittest.skipUnless((public.CACHE / "nano16-expanded.json").is_file(), "Requires frozen private reports")
class FrozenReports(unittest.TestCase):
    def test_counts_and_optional_new_arm(self):
        # A synthetic 1.7 copy checks the extension path, never a measured result.
        source = json.loads((public.CACHE / "nano16-expanded.json").read_bytes())
        copy = deepcopy(source["models"][-2])
        copy["model"] = "axiom-nano-1.7"
        source["models"][-1] = copy
        with TemporaryDirectory() as folder, patch.object(public_code, "grade", side_effect=AssertionError), \
                patch.object(public, "infer", side_effect=AssertionError):
            path = Path(folder) / "synthetic.json"

            def save():
                data = json.dumps(source).encode()
                path.write_bytes(data)
                return hashlib.sha256(data).hexdigest()

            sha = save()
            result = audit.audit(path, sha)
            self.assertEqual(result["total"], 70)
            self.assertEqual(result["models"]["qwen35-4b"]["passed"], 38)
            nano = "axiom-nano-1.6"
            previous = result["models"][nano]
            self.assertEqual(previous["actions"], 0)
            self.assertEqual(previous["finish"], {"stop": 67, "length": 3})
            self.assertEqual(previous["scores"]["repoqa"], 1)
            self.assertEqual(previous["passed"], 1)
            self.assertEqual(result["comparisons"][nano]["axiom-nano-1.1"]["same"], 58)
            self.assertEqual(result["comparisons"][nano]["axiom-nano-1.3"]["same"], 70)
            self.assertEqual(result["comparisons"][copy["model"]][nano]["same"], 70)
            for arm in result["models"].values():
                for suite, data in arm["suites"].items():
                    self.assertEqual(sum(data["failures"].values()) + arm["scores"][suite], 10)
            source["models"][0]["cases"][0]["answer"] = "changed"
            with self.assertRaisesRegex(ValueError, "historical"):
                audit._reports(path, save())
            with self.assertRaisesRegex(ValueError, "digest"):
                audit._reports(path, sha)
