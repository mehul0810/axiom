"""Synthetic CPU checks for independent development responses and real-label seals."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from evals import nano34_recovery_code_dev as study


class RecoveryDevelopment(TestCase):
    def setUp(self):
        self.cases = [dict(prompt=f"Synthetic exercise {i}", id=str(i)) for i in range(96)]
        self.stamp = dict(models={k: dict(weights=k) for k in study.MODELS})
        self.tok = study.nano.Tokenizer()

    def generate(self, key, prompts):
        self.assertEqual(prompts, [r["prompt"] for r in self.cases])
        rows = []
        for i, prompt in enumerate(prompts):
            n = len(study.nano.prompt_ids(self.tok, prompt, study.grader.CAP))
            hit = i < 3 if key == study.BASE else 1 <= i <= 8
            text = "def process(values):\n    return values" if hit else "no code"
            rows.append(dict(index=i % 48, prompt_tokens=n, generation_tokens=12, answer=text, stopped=True))
        return dict(key=key, info=self.stamp["models"][key], rows=rows)

    def grade(self, packet, answers):
        self.assertEqual(len(packet), 24)
        self.assertEqual(set(answers), set(study.MODELS))
        votes = {k: {r["id"]: ("passed" if a["answer"].startswith("def") else "rejected")
                     for r, a in zip(packet, values, strict=True)} for k, values in answers.items()}
        return dict(positive_controls=24, decisions=votes)

    def test_first_responses_have_own_identity_and_recount_without_execution(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.multiple(study, PIN=root/"first", REPORT=root/"summary", RUN=root/"private",
                                 identity=lambda cases: self.stamp),
                  patch.object(study.original, "packet", return_value=self.cases),
                  patch.object(study.original, "generate", side_effect=self.generate) as prior,
                  patch.object(study.worker, "run_prompts",
                               side_effect=lambda prompts: self.generate(study.KEY, prompts)) as recovery,
                  patch.object(study.grader, "grade_code", side_effect=self.grade) as grade,
                  patch("builtins.print")):
                report = study.assess(True)
                self.assertEqual(report["scores"]["overall"]["counts"], {study.BASE: 3, study.KEY: 8})
                self.assertEqual(report["scores"]["complete"],
                                 dict(total=32, counts={study.BASE: 1, study.KEY: 2}, gains=2, losses=1))
                self.assertEqual(set(report["code_status"]), set(study.MODELS))
                self.assertEqual(study.assess(), report)
                with self.assertRaises(FileExistsError):
                    study.assess(True)
                verdicts = study.RUN/"verdicts.json"
                original = verdicts.read_bytes()
                verdicts.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    study.assess()
                verdicts.write_bytes(original)
                (study.RUN/(study.KEY+".json")).write_text("{}")
                with self.assertRaises(ValueError):
                    study.assess()
                self.assertEqual((prior.call_count, recovery.call_count, grade.call_count), (1, 1, 4))

    def test_reject_unlabeled_mismatch_or_stale_models(self):
        with self.assertRaises(ValueError):
            study.generate(study.KEY, self.cases)
        with self.assertRaises(ValueError):
            study.generate(study.original.KEY, ["example"]*96)
        with self.assertRaises(ValueError):
            study.relabel([dict(decisions={study.KEY: {}, study.original.KEY: {}})])
        payload = {study.KEY: {"answer": study.KEY}}
        self.assertEqual(study.restore(study.relabel(payload)), payload)
