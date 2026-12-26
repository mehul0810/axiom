"""Reserve protected prompts solely for screening training data."""
import json
from pathlib import Path

from model.nano11.sources import normal
from model.nano16 import prepare as prior

HERE = Path(__file__).parent
RUN = prior.RUN.with_name("experiment17")


class Exclusions(prior.Exclusions):
    def matches(self, text):
        return super().matches(normal(text))


def screen():
    from evals import blind17, public_worker
    path = blind17.PACKET.with_name("nano16_inventory.json")
    inventory = json.loads(public_worker.verified(
        path, "ab5f02f4e047f22cc4937fd7812f1f48c2fd8e5cd4259232f6c4adaaed63192a"))
    held, familiar = prior.screen()
    new = {normal(c["prompt"]) for c in blind17.cases()}
    extra = {normal(c["prompt"]) for c in inventory}
    if len(extra)!=48 or len(new)!=160 or new & (extra | held.exact | familiar):
        raise ValueError("Incomplete or overlapping reserve")
    return Exclusions(new | extra | held.exact | familiar), familiar
