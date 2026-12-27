"""Exercise development first-response and grading checks using CPU fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from evals import nano34_code_dev as study


class Development(TestCase):
    def setUp(self):
        self.cases = study.packet()
        self.stamp = dict(models={k: dict(weights=k) for k in study.MODELS})
        self.prompts = [c["prompt"] for c in self.cases]
        self.tok = study.nano.Tokenizer()

    def generate(self, key, prompts):
        self.assertEqual(prompts, self.prompts)
        rows = []
        for i, q in enumerate(prompts):
            n = len(study.nano.prompt_ids(self.tok, q, study.grader.CAP))
            # Baseline solves only the first program under all three instructions.
            # Candidate solves it in two styles and the next two in all styles.
            hit = i < 3 if key == study.BASE else 1 <= i <= 8
            answer = self.cases[i]["expected"] if hit else "not a function"
            rows.append(dict(index=i % 48, prompt_tokens=n, generation_tokens=27,
                             answer=answer, stopped=True))
        return dict(key=key, rows=rows, info=self.stamp["models"][key])

    def grade(self, packet, answers):
        self.assertEqual(len(packet), 24)
        self.assertTrue(all(r["tests"].count("assert ") == 10 for r in packet))
        votes = {k: {r["id"]: ("passed" if r["expected"] == answer["answer"] else "rejected")
                     for r, answer in zip(packet, values, strict=True)} for k, values in answers.items()}
        return dict(positive_controls=24, decisions=votes)

    def test_frozen_recount_requires_no_execution_or_generation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.multiple(study, PIN=root/"first", REPORT=root/"summary", RUN=root/"private",
                                 identity=lambda cases: self.stamp),
                  patch.object(study, "generate", side_effect=self.generate) as worker,
                  patch.object(study.grader, "grade_code", side_effect=self.grade) as grade,
                  patch("builtins.print")):
                expected = study.assess(True)
                self.assertEqual(expected["scores"]["overall"]["counts"], {study.BASE: 3, study.KEY: 8})
                self.assertEqual(expected["scores"]["style_0"]["counts"][study.KEY], 2)
                self.assertEqual(expected["scores"]["complete"],
                                 dict(total=32, counts={study.BASE: 1, study.KEY: 2}, gains=2, losses=1))
                self.assertEqual(study.assess(), expected)
                with self.assertRaises(FileExistsError):
                    study.assess(True)
                verdicts = study.RUN/"verdicts.json"
                content = verdicts.read_bytes()
                verdicts.write_bytes(content + b" ")
                with self.assertRaises(ValueError):
                    study.assess()
                verdicts.write_bytes(content)
                (study.RUN/(study.KEY+".json")).write_text("{}")
                with self.assertRaises(ValueError):
                    study.assess()
                self.assertEqual(worker.call_count, 2)
                self.assertEqual(grade.call_count, 4)

    def test_missing_or_inconsistent_decisions(self):
        rows = {k: self.generate(k, self.prompts)["rows"] for k in study.MODELS}
        votes = [self.grade(self.cases[i:i+24], {k: v[i:i+24] for k, v in rows.items()})
                 for i in range(0, 96, 24)]
        with self.assertRaises(ValueError):
            study.summarize(self.cases, rows, votes[1:])
        votes[0]["decisions"][study.KEY][self.cases[0]["id"]] = "passed"
        with self.assertRaises(ValueError):
            study.summarize(self.cases, rows, votes)

    def test_reject_changed_style_and_hidden_inputs(self):
        self.cases[0]["style"] = 2
        with patch.object(study.coding, "development_cases", return_value=self.cases):
            with self.assertRaises(ValueError):
                study.packet()
        with self.assertRaises(ValueError):
            study.generate(study.KEY, self.cases)
