"""Regression checks for named schedules and the boundaries of elapsed time."""
from itertools import combinations, permutations
import unittest

from axiom_reason30 import decide
from evals import reason30_audit, reason31_cases, reason31_audit, reason31_holdout


class DurationGraphTests(unittest.TestCase):
    def test_diamond_under_relabeling_and_reordering(self):
        for a, b, c, d in permutations("ADQZ"):
            for x, y in ((12, 17), (24, 11), (16, 16)):
                text = (f"{d} takes 5 minutes. {c} takes {y} minutes. "
                        f"{b} takes {x} minutes. {a} takes 8 minutes. "
                        f"{d} needs both {b} and {c}. {b} and {c} depend on {a}. "
                        "What is the earliest finish in minutes?")
                self.assertEqual(decide(text), (str(13 + max(x, y)), "Reason"), text)

    def test_every_forward_graph_on_five_tasks(self):
        edges = list(combinations("ABCDE", 2))
        durations = dict(zip("ABCDE", (5, 13, 7, 20, 11)))
        facts = " ".join(f"{job} takes {n} minutes." for job, n in reversed(durations.items()))
        for mask in range(1 << len(edges)):
            selected = [edge for i, edge in enumerate(edges) if mask >> i & 1]
            # Simulate all runnable jobs one minute at a time, independently
            # of the production critical-path calculation.
            remaining = durations.copy()
            elapsed = 0
            while any(remaining.values()):
                ready = [job for job, n in remaining.items() if n and not any(
                    remaining[p] for p, child in selected if child == job)]
                for job in ready:
                    remaining[job] -= 1
                elapsed += 1
            links = " ".join(f"{b} follows {a}." for a, b in selected)
            question = f"Unlimited workers are available. {facts} {links} What is the earliest finish in minutes?"
            self.assertEqual(decide(question), (str(elapsed), "Reason"), mask)
            missing = question.replace("B takes 13 minutes.", "B takes an unknown time.")
            self.assertEqual(decide(missing)[1], "Clarification", mask)

    def test_dependency_scope(self):
        for relation in ("B depends on A.", "B can start only after completion of A.",
                         "A is a prerequisite for B.", "B cannot start until A finishes."):
            text = f"B takes 6 minutes. A takes 13 minutes. {relation} What is the earliest finish in minutes?"
            self.assertEqual(decide(text), ("19", "Reason"), text)
        text = ("A and B take 10 and 20 minutes respectively. A and B start together. "
                "C takes 6 minutes. C needs both A and B. Earliest finish in minutes?")
        self.assertEqual(decide(text), ("26", "Reason"))

    def test_reject_incomplete_conflicting_and_partial_schedules(self):
        prefix = "A takes 10 minutes. B takes 20 minutes. A and B start together. "
        for ending in ("How long do they overlap?", "How long until the first task ends?",
                       "What is the total work in minutes?", "Add a pause. What is the total elapsed time?",
                       "Their work is followed by cleanup. How long in total?",
                       "B follows A. Earliest finish in minutes?",
                       "C follows A. Earliest finish in minutes?",
                       "B takes 9 minutes. Earliest finish in minutes?",
                       "How soon can A finish?", "B waits until A ends. Earliest finish in minutes?"):
            self.assertEqual(decide(prefix + ending)[1], "Clarification", ending)

    def test_list_constraints_survive_binding(self):
        for verb in ("start together and take", "run in parallel for", "run concurrently for"):
            prefix = f"A and B {verb} 10 and 20 minutes respectively. "
            for ending in ("B follows A. What is the earliest completion time?",
                           "How long until one finishes?", "How long until the shorter one finishes?",
                           "How long are both jobs active?"):
                self.assertEqual(decide(prefix + ending)[1], "Clarification", prefix + ending)
            self.assertEqual(decide(prefix + "What is the earliest finish in minutes?"), ("20", "Reason"))

    def test_four_stage_order(self):
        for question in (
            "Three simultaneous jobs take 10 minutes, 20 minutes and 30 minutes. Then packing takes 5 minutes. How many minutes elapsed?",
            "Packing takes 5 minutes after all jobs finish. Three jobs start together and last 10 minutes, 20 minutes and 30 minutes. How long in total?",
        ):
            self.assertEqual(decide(question), ("35", "Reason"))

    def test_regression_packets(self):
        for packet, size in ((reason30_audit, 30), (reason31_cases, 60), (reason31_audit, 24),
                             (reason31_holdout, 18)):
            self.assertEqual(len(packet.CASES), size)
            self.assertEqual(len({k for k, _, _ in packet.CASES}), size)
            self.assertEqual(sum(v is None for _, _, v in packet.CASES), size // 3)
            for key, question, expected in packet.CASES:
                answer, source = decide(question)
                if source == "Reason":
                    self.assertEqual(answer, expected, key)
                if packet is reason30_audit or key.startswith("schedule_"):
                    self.assertEqual(answer, expected or "UNKNOWN", key)
