"""Replay the fixed pair of descriptions using the original restricted grader."""
from pathlib import Path

from evals import nano39 as pilot, nano32_code_cases, nano32_tasks


def main():
    output = Path(__file__).with_suffix(".json")
    if output.exists():
        raise FileExistsError(output)
    rows = nano32_code_cases.held()
    nano32_tasks.check_pairs(rows)
    answers, sha = pilot.collect("code", rows, pilot.h.CAP)
    passes = []
    for start in (0,24):
        cases = rows[start:start+24]
        batch = [dict(answer=a) for a in answers[start:start+24]]
        grades = pilot.h.old.grade_code(cases,{"pilot":batch})
        outcomes = grades["decisions"]["pilot"]
        passes.append([outcomes[c["id"]]=="passed" for c in cases])
    first,second = passes
    result = dict(identity=pilot.verify(),answers=sha,packet=pilot.h.public.digest(rows),
                  specification=sum(first),email=sum(second),
                  both=sum(a and b for a,b in zip(first,second,strict=True)))
    pilot.train.save(output,result)
    print(result)


if __name__=="__main__":
    main()
