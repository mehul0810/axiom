"""Replay potentially changed outputs on familiar turns or the 1.5 development split."""
import argparse
from collections import Counter
import json

from axiom_resources import Planner,model_session
from evals import nano13_retention as familiar,nano15_worker as worker
from model.nano.tokenizer import Tokenizer
from model.nano12.prepare import REHEARSE
from model.nano15 import development,runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development",action="store_true")
    args = parser.parse_args()
    pin = worker.checked()
    tok = Tokenizer()
    if args.development:
        data = list(development.cases())
        expected = dict(stories=40,expressions=40,code=40,order=40,state=20,reading=20)
    else:
        data = list(familiar.turns(tok))
        expected = dict(original=1024,**dict.fromkeys(REHEARSE,128))
    if Counter(k for k,_,_ in data)!=expected:
        raise ValueError("Incomplete development split")
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        net = runtime.load(runtime.EXPORT,runtime.verify())
        runtime.verify_parent(net)
        counts = familiar.inspect(mx,net,tok,data,planner)
    print(json.dumps(dict(weights=pin["weights"],counts=counts)))


if __name__=="__main__":
    main()
