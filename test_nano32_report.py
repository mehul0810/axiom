"""CPU fixtures make regression and model-count checks independent of private weights."""
import unittest
from evals import nano32_report as report
from evals.nano32_report import BASE, KEY, MODELS, STYLES


def example():
    def delta(n):
        return dict(gains=n,losses=0,ci95_pp=[1,15])

    def outcome(n,inc=0,models=(BASE,KEY)):
        return dict(total=n,counts={k:inc if k==KEY else 0 for k in models},raw=delta(inc))

    def passage(n,inc=0,models=(BASE,KEY)):
        exact = dict(**delta(inc),pairs=delta(inc//2))
        group = {}
        for k in models:
            hits = inc if k==KEY else 0
            entry = dict(correct=hits,both=hits//2)
            group[k] = dict(total=n,exact=entry,ranked=entry,no_passage=entry)
        return dict(results=group,changes=dict(exact=exact,ranked=exact))

    fresh = passage(80,4,MODELS)
    styles = {k:passage(40,2,MODELS) for k in ("a","b")}
    fresh["changes"]["style"] = {k:s["changes"] for k,s in styles.items()}
    fresh["changes"]["change"] = {"facts":styles["a"]["changes"],"question":styles["b"]["changes"]}
    for k in MODELS:
        fresh["results"][k]["style"] = {t:s["results"][k] for t,s in styles.items()}
        fresh["results"][k]["change"] = {"facts":styles["a"]["results"][k],"question":styles["b"]["results"][k]}
    words = dict(fresh=fresh,original_boundary=passage(80,4),retained=passage(328),
                 history={field:passage(n) for name,n,other in report.reading.HISTORY
                          for field in (name,other) if field})
    scores = {style:outcome(24,2,MODELS) for style in STYLES}
    scores.update(code=outcome(48,4,MODELS),both=outcome(24,1,MODELS))
    tasks = dict(positive_controls=48,retention_controls=168,scores=scores,
                 retention={k:outcome(n) for k,n in report.SIZES.items()})
    rows = {k:outcome(n,0,MODELS) for k,n in zip(report.history.SETS,(143,80,80,160,80,120,80),strict=True)}
    replay = dict(scores=rows,retention=dict(before=100,after=100,total=2176,**delta(0),
                  prose=dict(rows=331,targets=36217,before=6.,after=6.)))
    return words,tasks,replay


class TestDecision(unittest.TestCase):
    def test_improvement_must_clear_interval(self):
        args = example()
        self.assertTrue(report.summary(*args)["eligible"])
        args[0]["fresh"]["changes"]["exact"]["ci95_pp"][0] = 0
        self.assertFalse(report.summary(*args)["checks"]["reading"])

    def test_losses_even_if_net_positive(self):
        args = example()
        args[2]["retention"].update(after=101,gains=2,losses=1)
        self.assertFalse(report.summary(*args)["eligible"])
        args = example()
        row = args[1]["retention"]["familiar_prompt_extra"]
        row["counts"][BASE] = 1
        row["raw"]["losses"] = 1
        self.assertFalse(report.summary(*args)["eligible"])
        args = example()
        earlier = args[0]["history"]["structured_original"]
        earlier["results"][BASE]["ranked"]["correct"] = 1
        earlier["changes"]["ranked"]["losses"] = 1
        self.assertFalse(report.summary(*args)["eligible"])

    def test_both_styles_and_prose(self):
        args = example()
        args[2]["retention"]["prose"]["after"] += 1e-9
        self.assertFalse(report.summary(*args)["eligible"])
        args = example()
        row = args[1]["scores"]["both"]
        row["raw"]["gains"] = row["counts"][KEY] = 0
        self.assertFalse(report.summary(*args)["eligible"])
        row["raw"]["gains"] = row["counts"][KEY] = 3
        with self.assertRaises(ValueError):
            report.summary(*args)

    def test_reject_incomplete_or_inconsistent(self):
        for field in ("ci","loss","total"):
            args = example()
            if field=="ci":
                args[0]["fresh"]["changes"]["exact"]["ci95_pp"][0] = float("inf")
            elif field=="loss":
                args[2]["retention"]["prose"]["after"] = -1
            else:
                args[0]["retained"]["changes"]["exact"]["losses"] = 1
                args[0]["retained"]["results"][BASE]["exact"]["correct"] = 1
            with self.assertRaises(ValueError):
                report.summary(*args)
        args = example()
        del args[0]["fresh"]["results"][MODELS[-1]]
        with self.assertRaises(ValueError):
            report.summary(*args)
        args = example()
        args[1]["retention_controls"] -= 24
        with self.assertRaises(ValueError):
            report.summary(*args)
        args = example()
        args[2]["retention"]["gains"] = 1
        with self.assertRaises(ValueError):
            report.summary(*args)
