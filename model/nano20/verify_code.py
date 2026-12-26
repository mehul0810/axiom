"""Execute only locally authored rendered lessons, inside the required sandbox."""
import json
from pathlib import Path
import sys
import tempfile

from axiom.tools.checks import run_isolated
from model.nano16.train import fingerprint

_RUN = """
import ast, json
with open("checks.json") as f:
    batch = json.load(f)
count = 0
for source, tests in batch:
    tree = ast.parse(source)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
        raise ValueError("One named function required")
    scope = {}
    exec(compile(tree, "<lesson>", "exec"),scope)
    fn = scope[tree.body[0].name]
    for args,expected in tests:
        actual = fn(*args)
        if json.dumps(actual,allow_nan=False)!=json.dumps(expected,allow_nan=False) or type(actual)!=type(expected):
            raise ValueError("Reference behavior mismatch")
        count+=1
print(count)
"""


def check(records):
    if not records or len(records)>6400 or any(len(tests)!=10 for _,tests in records):
        raise ValueError("Incomplete code supervision")
    # Invoke the interpreter once per bounded batch of trusted lessons. No
    # benchmark prompt, user-provided code or generated model answer enters here.
    for i in range(0,len(records),256):
        batch = records[i:i+256]
        with tempfile.TemporaryDirectory(prefix="nano20-oracle-") as tmp:
            folder = Path(tmp)
            (folder/"checks.json").write_text(json.dumps(batch,allow_nan=False))
            result = run_isolated([sys.executable,"-I","-B","-S","-c",_RUN],folder,timeout=12)
            if result.returncode or result.stdout!=str(10*len(batch))+"\n":
                raise ValueError(f"Lesson gate failed at batch {i}: {result.stdout[:300]}")
    return dict(functions=len(records),checks=10*len(records),reference=fingerprint(records))
