"""Fit source-span scores on the independently checked training portion only."""
import json
from pathlib import Path

from evals.nano12_controls import save
from model.nano11.sources import digest
from . import prepare,reader,runtime

REPORT = prepare.HERE/"reader_fit.json"


def main():
    if REPORT.exists() or runtime.PARAMS.exists():
        raise FileExistsError("Reader already fitted")
    pool,manifest = prepare.read()
    source = digest(Path(reader.__file__))
    params = reader.fit(pool["reading"])
    params = json.loads(json.dumps(params,allow_nan=False))
    ok = []
    proposed = 0
    for _,q,expected in pool["dev"]:
        value = reader.predict(params,q)
        if value is not None and (not value.strip() or value not in q or value=="unknown"):
            raise ValueError("Nonliteral development prediction")
        proposed += value is not None
        ok.append(value is not None and value==expected)
    if digest(Path(reader.__file__))!=source or prepare.read()[1]!=manifest:
        raise ValueError("Changed reader or training data")
    save(runtime.PARAMS,params)
    report = dict(data=manifest["sha256"],rows=len(pool["reading"]),source=source,
                  procedure=digest(Path(__file__)),params=digest(runtime.PARAMS),
                  development=dict(total=len(ok),proposed=proposed,correct=sum(ok),
                                   pairs=sum(a and b for a,b in zip(ok[::2],ok[1::2],strict=True))))
    save(REPORT,report)
    print(report)


if __name__=="__main__":
    main()
