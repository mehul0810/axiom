import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from urllib.parse import unquote

AXIOM = Path(__file__).with_name("axiom")


class BriefCLI(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name)
        self.notes = self.workspace / "notes"
        self.notes.mkdir()
        self.output = self.workspace / "brief.md"

    def note(self, name, content):
        path = self.notes / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def run_cli(self, dialogue):
        return subprocess.run(
            [AXIOM, "brief", self.notes, "--output", self.output],
            input=dialogue, text=True, capture_output=True, timeout=10,
        )

    def test_change_focus_and_save_cited_passages(self):
        self.note("timing.md", "# Launch date\n\nThe pilot begins on 17 March.\n")
        vendor = self.note(
            "commercial/terms and fees.txt",
            "# Vendor subscription\n\nThe account costs €38 per month.\nThe invoice arrives on the fifth.\n",
        )
        self.note("unrelated.txt", "A vendor subscription was considered for another project.\n")
        self.note("privacy.md", "# Retention policy\n\nRaw events expire after 21 days.\n")
        result = self.run_cli(
            "launch date\nActually, focus on vendor subscription and retention policy instead\n/save\n"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("The pilot begins on 17 March.", result.stdout)

        draft = self.output.read_text(encoding="utf-8")
        self.assertIn("## vendor subscription", draft)
        self.assertIn("## retention policy", draft)
        self.assertIn("Raw events expire after 21 days.", draft)
        self.assertNotIn("17 March", draft)
        label = "commercial/terms and fees.txt#L3-L4"
        target = "notes/commercial/terms%20and%20fees.txt#L3-L4"
        self.assertIn(f"[{label}]({target})", draft)
        self.assertEqual(self.output.parent / unquote(target.split("#")[0]), vendor)
        for original in vendor.read_text(encoding="utf-8").splitlines()[2:4]:
            self.assertIn("> " + original, draft)

    def test_competing_passages_from_the_same_note_remain_visible(self):
        self.note(
            "owners.md",
            "# Shift plan\nOwner: Mira.\nOpen the gate at noon.\nRain is forecast.\n"
            "The new owner is Pablo.\n",
        )
        result = self.run_cli("owner\n/save\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        draft = self.output.read_text()
        self.assertIn("Owner: Mira.", draft)
        self.assertIn("The new owner is Pablo.", draft)
        self.assertIn("owners.md#L2-L4", draft)
        self.assertIn("owners.md#L5", draft)

    def test_body_phrase_and_nearby_terms_rank_before_scattered_or_heading_matches(self):
        self.note("a.md", "# Delivery date\nThe venue has a new address.\n")
        self.note("b.txt", "Delivery is free for all orders placed before the expiry date.\n")
        self.note("c.txt", "The date delivery starts is Monday.\n")
        self.note("d.md", "# Planning\nThe DELIVERY\ndate is Tuesday.\n")
        result = self.run_cli("delivery date\n/save\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        draft = self.output.read_text()
        self.assertLess(draft.index("d.md#L2-L3"), draft.index("c.txt#L1"))
        self.assertNotIn("a.md#", draft)
        self.assertNotIn("b.txt#", draft)

    def test_body_phrase_keeps_conflicting_heading_evidence(self):
        self.note("plan.md", "# Launch date\nMonday.\n\nThe launch date is Tuesday.\n")
        result = self.run_cli("launch date\n/save\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        draft = self.output.read_text()
        self.assertLess(draft.index("plan.md#L4"), draft.index("plan.md#L2"))

    def test_unknown_topic_does_not_use_unrelated_notes(self):
        self.note("crew.txt", "The forklift was collected on Monday.\n")
        result = self.run_cli("insurance premium\n/save\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        draft = self.output.read_text()
        self.assertIn("No matching evidence", draft)
        self.assertNotIn("forklift", draft)

    def test_existing_output_is_preserved(self):
        self.output.write_text("My original brief\n")
        result = self.run_cli("release criteria\n/save\n")
        self.assertEqual(result.returncode, 2)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(self.output.read_text(), "My original brief\n")

    def test_quit_does_not_create_output_or_read_symlinked_notes(self):
        self.note("scope.md", "# Operations\n\nKeep the loading bay open.\n")
        external = self.workspace / "outside.txt"
        external.write_text("Operations: a private detail.\n")
        os.symlink(external, self.notes / "shortcut.txt")
        result = self.run_cli("operations\n/quit\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Keep the loading bay open.", result.stdout)
        self.assertNotIn("private detail", result.stdout)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
