"""Keep the earlier review interventions out of either training arm."""
from hashlib import sha256
import json
from pathlib import Path

from model.nano11.sources import normal

REVIEW = frozenset(json.loads(Path(__file__).with_name("review_exclusions.json").read_text()))
if len(REVIEW) != 132:
    raise ValueError("Incomplete review reserve")


def reviewed(text):
    return sha256(normal(text).encode()).hexdigest() in REVIEW
