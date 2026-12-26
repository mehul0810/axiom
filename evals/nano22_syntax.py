"""Post-hoc syntax counts on frozen development answers. Never execute submissions."""
import ast
from collections import Counter
import json

from evals import nano22_collect as collect
from model.nano22 import train


def analyze(cases,answers):
    counts = Counter()
    for case,row in zip(cases,answers,strict=True):
        if case["id"]!=row["id"]:
            raise ValueError("Wrong response")
        counts["total"]+=1
        counts["truncated"]+=row["finish_reason"]=="length"
        if case["suite"]!="dev-program":
            continue
        try:
            tree = ast.parse(row["answer"])
        except (SyntaxError,ValueError,RecursionError,OverflowError):
            continue
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
            continue
        fn = tree.body[0]
        ref = ast.parse(case["expected"]).body[0]
        counts["one_function"]+=1
        counts["requested_name"]+=fn.name==ref.name
        counts["same_parameters"]+=ast.dump(fn.args)==ast.dump(ref.args)
        counts["loops"]+=any(isinstance(n,(ast.For,ast.While)) for n in ast.walk(fn))
    return dict(counts)


def main():
    groups = dict(collect.packets())
    runs = collect.read(groups,train.audit())
    print(json.dumps({key:{r["model"]:analyze(groups[key],r["cases"]) for r in runs[key]}
                      for key in collect.DEV},indent=2))


if __name__=="__main__":
    main()
