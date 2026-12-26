"""Synthetic checks only. No language checkpoint or evaluation fixtures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from model.nano17 import semantic, semantics_data


class _Empty:
    def matches(self, prompt):
        return False


class TestSemantic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cls.audit = semantics_data.train(_Empty(), folder)
            cls.weights = json.loads((folder/"semantic.json").read_text())

    def test_serialized_reader(self):
        self.assertEqual(self.audit["rows"], 2*self.audit["pairs"])
        self.assertGreater(self.audit["features"], 0)
        self.assertNotIn("prompts", self.weights)
        for text, answer in [
            ("Who leads Eli's team? Eli joined team Breeze. Breeze is led by Joe. Breeze wears pink.", "Joe"),
            ("Eli joined team Breeze. Breeze is led by Joe. Breeze wears pink. What color does Eli wear?", "pink"),
            ("Jo worked for Jasper. Who is taller?", None),
            ("Rina carries a ring. Rina walks to the lounge. Where is the ring?", "lounge"),
            ("What did Uma start with? Uma had a coin. Teo had a drum. Uma and Teo swapped items.", "coin"),
            ("Uma had a coin. Teo had a drum. Uma and Teo swapped items. Who now holds the coin?", "Teo"),
            ("Ari has a coin. Ari hands it to Bao. Bao passes it to Kim. Who previously held the coin?", "Bao"),
            ("Ari has a coin. Ari hands it to Bao. Bao passes it to Kim. Who has the coin now?", "Kim"),
            ("The stone is in the tin. The tin is in the shed. What room is the stone in?", "shed"),
            ("Luna is employed by Willow. Willow is based in Tove. Which company employs Luna?", "Willow"),
            ("Ari has the coin. Bao has the coin. Who has the coin?", None),
            ("Kai had a coin. Kai had a brush. Kai gave it to Joel. Who has the coin?", None),
            ("Kai never held the coin. Who has the coin?", None),
            ("Kai had the coin. Who has the coin? Reply in uppercase.", None),
            ("Ada lives in Orton. Where does Ada live? Explain.", None),
            ("Why? " * 400, None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(semantic.predict(self.weights,text),answer)

    def test_independent_verifier(self):
        evidence = ["Mira holds the badge", "Mira hands the badge to Zara"]
        question = "Who has the badge now?"
        def check(lines, expected):
            prompt = ". ".join([*lines, question])
            semantics_data._verify(prompt, "Who has the @ now", "badge", ("holder",), expected, lines)
        check(evidence, "Zara")
        with self.assertRaises(ValueError):
            check(evidence, "Mira")
        with self.assertRaises(ValueError):
            check(evidence[::-1], "Zara")


if __name__ == "__main__":
    unittest.main()
