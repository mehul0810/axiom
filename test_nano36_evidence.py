"""Check the post-study evidence offline, including failed measurements."""
import json
import math
import unittest

from evals import nano36_diagnosis as diagnostic, nano36_reference as reference


class Evidence(unittest.TestCase):
    def read(self, path):
        record = json.loads(path.read_text())
        root = reference.history.shared.prepare.ROOT
        self.assertEqual(reference.files([root/name for name in record["files"]]),record["files"])
        return record

    def test_cpu_and_metal_are_separate_measurements(self):
        metal = self.read(reference.probe.REPORT)
        cpu = self.read(reference.REPORT)
        self.assertEqual(cpu["device"],"cpu")
        self.assertEqual(metal["paragraphs"],331)
        for record in (cpu,metal):
            rows = record["runs"]
            self.assertEqual([r["model"] for r in rows],[reference.BASE,reference.KEY,reference.KEY])
            for row in rows:
                host = row["host"]
                self.assertEqual(host["targets"],36217)
                self.assertTrue(math.isfinite(host["loss"]))
                self.assertRegex(host["token_digest"],r"^[0-9a-f]{64}$")
            self.assertEqual(record["unchanged"],rows[0]["host"] == rows[1]["host"])
        self.assertEqual(cpu["matched"],cpu["runs"][1] == cpu["runs"][2])
        self.assertEqual(metal["matched"],metal["runs"][1]["host"] == metal["runs"][2]["host"])
        self.assertFalse(metal["matched"])
        self.assertTrue(cpu["matched"] and cpu["unchanged"])

    def test_observer_agrees_with_original_results(self):
        detail = self.read(diagnostic.REPORT)
        study = self.read(diagnostic.report.PIN)
        observation = detail["primary"]
        self.assertEqual(sum(observation["decisions"].values()),80)
        self.assertEqual(observation["recorded"],study["matrix"][reference.KEY]["reading"])
        self.assertEqual(observation["raw_words"] - observation["recorded"],
                         observation["raw_only"] - observation["recorded_only"])
        self.assertEqual(detail["operators"]["lost"],study["lost"]["familiar_operations"])
