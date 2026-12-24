"""Check dataset structure without launching JavaScript or Blender."""

import ast
import re
import unittest

from tuning.code_data import examples


class CodeDataTests(unittest.TestCase):
    def test_splits_are_distinct_and_reproducible(self):
        for domain in ("javascript", "blender"):
            train = examples(domain, "train")
            valid = examples(domain, "valid")
            self.assertEqual((len(train), len(valid)), (64, 8))
            combined = train + valid
            self.assertEqual(len({q for q, _ in combined}), len(combined))
            self.assertEqual(len({a for _, a in combined}), len(combined))
            train.clear()
            self.assertEqual(examples(domain, "train"), combined[:64])

    def test_javascript_signatures_and_fences(self):
        for split in ("train", "valid"):
            for prompt, answer in examples("javascript", split):
                with self.subTest(prompt=prompt):
                    match = re.match(
                        r"Return only one fenced javascript code block\. "
                        r"Define (\w+\([\w, ]*\))\. ",
                        prompt,
                    )
                    self.assertIsNotNone(match)
                    self.assertTrue(answer.startswith(f"```javascript\nfunction {match[1]} {{\n"))
                    self.assertTrue(answer.endswith("\n}\n```"))
                    self.assertEqual(answer.count("```"), 2)

    def test_blender_entry_point_and_no_render(self):
        for split in ("train", "valid"):
            for prompt, answer in examples("blender", split):
                with self.subTest(prompt=prompt):
                    self.assertTrue(prompt.startswith("Return only one fenced python code block."))
                    self.assertTrue(prompt.endswith("Do not render."))
                    self.assertTrue(answer.startswith("```python\n"))
                    self.assertTrue(answer.endswith("\n```"))
                    self.assertEqual(answer.count("```"), 2)
                    tree = ast.parse(answer.split("\n", 1)[1].rsplit("\n", 1)[0])
                    imports, function = tree.body
                    self.assertIsInstance(imports, ast.Import)
                    self.assertEqual([a.name for a in imports.names], ["bpy"])
                    self.assertIsInstance(function, ast.FunctionDef)
                    self.assertEqual(function.name, "configure")
                    self.assertEqual([a.arg for a in function.args.args], ["scene", "obj"])
                    self.assertNotIn("bpy.ops.render", answer)

    def test_unknown_requests_do_not_silently_fall_back(self):
        with self.assertRaises(ValueError):
            examples("other", "train")
        with self.assertRaises(ValueError):
            examples("javascript", "test")
