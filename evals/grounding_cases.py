"""Frozen Nano grounding tasks. Each adjacent a/b pair shares one scenario.

The prompts and synthetic records were written independently of the training
generators. Retrieval embeds 48 distinct Python functions from the 23 files
below. Each excerpt spans the AST function definition, dedented, without
trailing comments. The UTC timestamp helper appears in two files. Reserve
these files in full when sampling training sources. The revision identifies
the source snapshot. No snippet or proposed call is executed.
"""
from hashlib import sha256
import json
from pathlib import Path

from evals.public_transfer import grade

__all__ = ["cases", "grade"]

PACKET = Path(__file__).with_name("grounding_cases.json")
SHA256 = "0a68c1dd13ed0e7fe24f8ff988b8edaf215e8b49caa9c724fde635f542f8a976"
SUITES = ("copy", "retrieval", "json", "tool")
SOURCE_REVISION = "71e772263e9217c8c97de91e7122a513337c6da2"
SOURCE_FILES = (
    "axiom_agent.py", "axiom_assist.py", "axiom_brief.py", "axiom_cache.py",
    "axiom_chat.py", "axiom_code.py", "axiom_constraints.py", "axiom_daemon.py",
    "axiom_duration_graph.py", "axiom_edits.py", "axiom_import.py",
    "axiom_knowledge.py", "axiom_memory.py", "axiom_patch.py", "axiom_plans.py",
    "axiom_profiles.py", "axiom_project.py", "axiom_reason30.py",
    "axiom_reason_chat.py", "axiom_recovery.py", "axiom_resources.py",
    "axiom_tasks.py", "axiom_threads.py",
)


def cases():
    """Return fresh rows in stable suite and pair order, failing closed on drift."""
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Nano grounding packet hash mismatch")
    return json.loads(data)
