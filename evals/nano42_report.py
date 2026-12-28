"""Audit first responses and distinguish syntax from argument binding."""
import ast
from evals.nano42 import (FIRST,OUTPUT,FIT,ROOT,prior,p,read,digest,h,Candidate,
                          nano41_report,routing,replay,Path)


def diagnostics():
    groups,_ = h.prior.repeat.original.packets()
    cases = [c for name in h.refs.OLD.PUBLIC for c in groups[name]]
    for root,pin in ((prior.ROOT,prior.FIRST),(ROOT,FIRST)):
        rows = h.verified(root/"public.json",read(pin)["answers"]["public"])["replies"]
        calls = named = values = 0
        for q,row in zip(cases,rows,strict=True):
            if q["suite"]!="bfcl" or prior.shape(row["answer"])!="call":
                continue
            calls += 1
            node = ast.parse(row["answer"].strip()).body[0].value
            named += ast.unparse(node.func)==q["function"]
            args = {k.arg:k.value for k in node.keywords}
            values += (not node.args and len(node.keywords)==len(args) and args.keys()==q["params"].keys()
                       and all(isinstance(v,ast.Constant) and type(v.value) is int
                               and v.value in q["params"][k] for k,v in args.items()))
        print(root.name,"calls",calls,"function",named,"arguments",values)


def report():
    first,result = read(FIRST),read(OUTPUT)
    if (first["model"]!=Candidate().verify() or result["first"]!=digest(FIRST)
            or first["routing"]!=routing() or any(x["adapted"] for x in first["routing"].values())):
        raise ValueError("Check identity and development routing")
    for k,v in first["files"].items():
        if digest(p.ROOT/k)!=v:
            raise ValueError(k)
    for k,v in first["answers"].items():
        if digest(ROOT/(k+".json"))!=v:
            raise ValueError(k)
    if digest(prior.ROOT/"nano42_transfer.json")!=first["baseline_transfer"]:
        raise ValueError("Transfer baseline changed")
    old,new = [nano41_report.metrics(read(path)) for path in (prior.OUTPUT,OUTPUT)]
    for label,total in dict(public=143,reading=80,code=48,transfer=64).items():
        change = result["changes"][label]
        prior.nano40_report.validate(change,total)
        if label!="transfer" and (change["before"],change["after"])!=(old[label],new[label]):
            raise ValueError(label)
    diagnostics()
    print(old,new)
    print("Public improvement with individual retention",
          new["public"]>old["public"] and not any(v["lost"] for v in result["changes"].values()))


if __name__=="__main__":
    report()
