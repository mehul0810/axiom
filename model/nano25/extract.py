"""Return one literal span from a user-supplied passage, or abstain."""
import argparse
import json
import sys

from model.nano11.sources import digest
from . import reader,runtime


def load():
    report = json.loads((runtime.HERE/"reader_fit.json").read_text())
    pin = json.loads(runtime.PIN.read_text())
    if (digest(runtime.HERE/"reader_fit.json")!=pin["files"]["reader_fit.json"] or
            digest(runtime.HERE/"reader.py")!=report["source"] or
            digest(runtime.PARAMS)!=report["params"] or pin["reader"]!=report["params"]):
        raise ValueError("Reader identity mismatch")
    params = json.loads(runtime.PARAMS.read_text())
    if digest(runtime.PARAMS)!=report["params"]:
        raise ValueError("Reader changed during load")
    return params


def answer(params,text):
    result = reader.predict(params,text)
    if result is not None and (not result.strip() or result not in text or result=="unknown"):
        raise ValueError("Invalid source span")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",help="Short passage and one literal question")
    args = parser.parse_args()
    try:
        value = answer(load(),args.prompt)
    except (OSError,KeyError,ValueError,TypeError) as exc:
        parser.error(str(exc))
    if value is None:
        print("No span selected. Supply a short passage and one direct question.",file=sys.stderr)
        return 1
    print(value)
    return 0


if __name__=="__main__":
    sys.exit(main())
