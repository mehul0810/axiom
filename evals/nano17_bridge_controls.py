"""Collect only responses and hashes before the separate recovery evaluation."""
import json
from pathlib import Path

from evals import fresh17,nano17_controls as controls,nano17_worker as previous,public
from model.nano11.sources import digest

DIRECTORY = public.CACHE/"fresh17"
PINS = Path(__file__).with_name("nano17_bridge_pins.json")


def collect():
    cases = fresh17.cases()
    controls.collect(cases,DIRECTORY)
    path = DIRECTORY/"trial.json"
    if not path.exists():
        arms = controls.infer(previous,cases)
        controls.base.save(path,dict(packet=controls.base.protocol(cases),arms=arms))
    pins = {key:digest(DIRECTORY/(key+".json")) for key in (*controls.MODELS,"trial")}
    if PINS.exists():
        if pins!=json.loads(PINS.read_text()):
            raise ValueError("Changed recovery controls")
    else:
        with PINS.open("x") as f:
            print(json.dumps(pins,indent=2,sort_keys=True),file=f)


if __name__=="__main__":
    collect()
