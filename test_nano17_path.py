"""Synthetic prose only. No generator or external model is loaded."""
import json
from pathlib import Path
import unittest

from model.nano17_bridge.path import predict


class EvidencePathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        artifact = Path(__file__).parent / "local/nano/1.7/semantic.json"
        if not artifact.is_file():
            raise unittest.SkipTest("local 1.7 reader unavailable")
        cls.weights = json.loads(artifact.read_text())

    def check(self, scene, question, expected):
        text = f"{scene} {question}"
        result = predict(self.weights, text)
        self.assertEqual(result, expected, text)
        if result:
            self.assertIn(result, scene)

    def test_open_verbs_and_distractors(self):
        scene = "Tess restored the fresco. Oren restored the statue. Oren praised Tess."
        self.check(scene, "Who restored the fresco?", "Tess")
        self.check(scene, "What did Oren restore?", "statue")
        self.check(scene, "Who praised Tess?", "Oren")
        self.check(scene, "Who praised Oren?", None)

    def test_connected_reading(self):
        for a,b in [("Coralie","Hugo"), ("Hugo","Coralie")]:
            scene = f"{a} curates the mosaic. {b} curates the sculpture. The mosaic adorns the foyer."
            self.check(scene, "Who curates the mosaic?", a)
            self.check(scene, "Who curates the object that adorns the foyer?", a)
            self.check(scene, "Who adorns the object that curates the foyer?", None)
            self.check(scene, f"What does the mosaic curated by {a} adorn?", "foyer")

    def test_role_succession(self):
        scene = "Bela is the archivist of Juniper. Ross replaced Bela. Ross lives in New Bay."
        self.check(scene, "Who is the archivist of Juniper?", "Ross")
        self.check(scene, "Who was originally the archivist of Juniper?", "Bela")
        self.check(scene, "Where does Juniper's archivist live?", "New Bay")
        self.check(scene, "Who replaced Bela?", "Ross")

    def test_explicit_role_change_and_conflict(self):
        scene = "Irina is the registrar. Bianca became the registrar."
        self.check(scene, "Who is the registrar?", "Bianca")
        self.check(scene, "Who was the previous registrar?", "Irina")
        self.check(scene.replace("became", "is"), "Who is the registrar?", None)
        self.check(scene, "Who is currently the previous registrar?", None)

    def test_passive_and_multiple_names(self):
        scene = "The mosaic was restored by Amber Bay. The tapestry was restored by Inez."
        self.check(scene, "Who restored the mosaic?", "Amber Bay")
        self.check(scene, "What did Amber Bay restore?", "mosaic")

    def test_owner_movement(self):
        scene = ("Ayla carries the violin. Ayla hands it to Edison. "
                 "Edison moved from the plaza to the amphitheater.")
        self.check(scene, "Who currently holds the violin?", "Edison")
        self.check(scene, "Who initially carried the violin?", "Ayla")
        self.check(scene, "Where is the holder of the violin?", "amphitheater")

    def test_joint_evidence(self):
        scene = "Ewan restores murals. Tor restores murals. Ewan catalogs fossils."
        self.check(scene, "Who restores murals?", None)
        self.check(scene, "Who restores murals and catalogs fossils?", "Ewan")

    def test_abstain(self):
        scene = "Ursula paints the mural."
        for ask in ["Who funds the mural?", "Who paints the fountain?", "Why paint?",
                    "Who paints the mural? Return JSON.", "Who paints the mural? Who else?",
                    "Who previously painted the mural?"]:
            self.check(scene, ask, None)
        self.check("Dario does not paint the mural.", "Who paints the mural?", None)
        self.check("Dario paints the mural. Aria funds the library.",
                   "Who paints the mural and funds the library?", None)


if __name__ == "__main__":
    unittest.main()
