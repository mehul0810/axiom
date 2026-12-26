"""Prompt-only worker for the compatibility replay. No answers or graders as input."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__=="__main__":
    sys.path[:0] = [str(ROOT),str(ROOT/"src")]

from axiom_resources import Planner,model_session
from evals import nano18_worker
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano18 import guard,runtime


def identity():
    if guard.verify()!=nano18_worker.checked():
        raise ValueError("Different parent")
    return dict(worker=digest(Path(__file__)),policy=digest(guard.PIN))


def run(prompts,mode):
    if mode not in ("fresh","public","retention"):
        raise ValueError("Unknown comparison")
    pin = identity()
    planner = Planner("eco")
    tok = nano.Tokenizer()
    rows = []
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        model = guard.Decoder(runtime.load())
        for i,prompt in enumerate(prompts):
            if set(prompt)!={"id","prompt"}:
                raise ValueError("Expected only a prompt")
            ids = nano.prompt_ids(tok,prompt["prompt"],384)
            text = tok.decode(ids[2:-1])
            if i%32==0:
                planner.before_load()
            trial = model.trial.decide(text)
            corrected = model.decide(text)
            row = dict(id=prompt["id"],trial=trial[0],route=corrected[0],prompt_tokens=len(ids))
            if trial!=corrected and corrected!=("parent",None):
                raise ValueError("Guard introduced a new action")
            # All public and new examples are decoded live. In retention,
            # decode any diverted answer and verify every other route.
            if mode!="retention" or trial!=corrected:
                if planner(384).check().max_tokens<384:
                    raise ValueError("Insufficient budget")
                for key,net in (("guarded",model),("original",model.trial)):
                    if key=="original" and mode!="fresh":
                        continue
                    answer,stop,count,route = runtime.generate_counted(mx,net,tok,ids,384)
                    if route!=(trial if key=="original" else corrected)[0]:
                        raise ValueError("Nondeterministic routing")
                    row[key] = dict(answer=answer,generation_tokens=count,
                                    finish_reason="stop" if stop else "length")
            rows.append(row)
    if identity()!=pin:
        raise ValueError("Different model after inference")
    return dict(identity=pin,rows=rows)


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin),sys.argv[1]),sys.stdout)
