"""Shared paired checks for studies with a growing set of archived controls."""
from evals import nano35_report as protocol
from evals.nano35_report import prior, transitions, reasoning, code_counts
from evals.nano36_report import program_transitions


def sequences(retention):
    groups = retention["groups"]
    required = dict(familiar=1792,earlier=384)
    if set(groups)!=set(required):
        raise ValueError("Missing sequence group")
    for name,n in required.items():
        row = groups[name]
        transitions(row["before"],row["after"],n,row)
        if (row["total"]!=n or len(row["lost_ids"])!=row["losses"]
                or len(set(row["lost_ids"]))!=row["losses"]):
            raise ValueError("Incorrect sequence loss identities")
    for field in ("before","after","gains","losses"):
        if retention[field]!=sum(r[field] for r in groups.values()):
            raise ValueError("Contradictory sequence totals")


class Study:
    def __init__(self,reading,history,coding):
        self.reading, self.history, self.coding = reading, history, coding
        self.MODELS = reading.MODELS
        self.BASE, self.KEY = self.PAIR = reading.PAIR
        if (tuple(history.MODELS) != tuple(self.MODELS) or tuple(coding.MODELS) != self.PAIR
                or tuple(self.MODELS[:2]) != self.PAIR or tuple(coding.ARCHIVE) != tuple(coding.PANELS[:-1])):
            raise ValueError("Mismatched study arms")

    def comparison(self, block,n,models=None,methods=("exact","ranked")):
        models = self.PAIR if models is None else models
        prior.comparison(dict(block,results=self.reading.slots(block["results"])),n,
                         self.reading.slots(dict.fromkeys(models)),methods)
        for method in methods:
            change = block["changes"][method]
            if any(change["pairs"][k]>change[k] for k in ("gains","losses")):
                raise ValueError("Contradictory story transitions")
        return block["results"]


    def earlier(self, words,record,dev,programs):
        lost = {}
        total = self.comparison(words["retained"],self.reading.PREVIOUS)
        names = {f:n for k,n,a in self.reading.HISTORY for f in (k,a) if f}
        if set(words["history"]) != set(names):
            raise ValueError("Incomplete history")
        for name,group in [*words["history"].items(),*((k,words[k]) for k,_ in self.reading.CROSSOVERS)]:
            self.comparison(group,names.get(name,80))
            for field in ("exact","ranked"):
                lost[name+"_"+field] = group["changes"][field]["losses"]
        self.comparison(words["phrasing"],80,methods=("exact",))
        lost["phrasing"] = words["phrasing"]["changes"]["exact"]["losses"]
        if words["lost"] != lost:
            raise ValueError("Changed individual reading losses")
        self.abstention(words["previous_abstention"],self.PAIR)
        for field in ("answerable","unknown","both"):
            lost["previous_abstention_"+field] = words["previous_abstention"]["changes"][field]["losses"]
        for method in ("exact","ranked"):
            rows = [words["history"][name] for name,_,_ in self.reading.HISTORY]
            if (any(sum(r["results"][m][method]["correct"] for r in rows) != total[m][method]["correct"]
                    for m in self.PAIR) or any(sum(r["changes"][method][k] for r in rows)
                    != words["retained"]["changes"][method][k] for k in ("gains","losses"))):
                raise ValueError("Inconsistent historical totals")
        for name,n in dict(article=128, correct=384, without=384, pairs=192, missing=192, direct=192, join=192).items():
            change = dev["changes"][name]
            transitions(*(dev["scores"][k][name] for k in self.PAIR),n,change)
            lost["development_"+name] = change["losses"]
        for name in self.coding.PANELS:
            group = programs[name]
            projected = {k:dict(v, counts=self.project(v["counts"])) for k,v in group["scores"].items()}
            protocol.development_gain(dict(group,scores=projected,code_status=self.project(group["code_status"])))
            program_transitions(group["scores"],"overall")
            if name in self.coding.ARCHIVE:
                lost[name+"_overall"] = group["scores"]["overall"]["losses"]
                lost[name+"_both"] = group["scores"]["both"]["losses"]

        # Translate the two variable model columns for existing frozen validators only.
        def remap(rows):
            return {k:dict(v,counts=self.project(v["counts"])) for k,v in rows.items()}
        tasks, past = record["exercises"],record["replay"]
        sequences(past["retention"])
        program_transitions(tasks["scores"],"code",raw=True)
        lost["fixed_python_both"] = tasks["scores"]["both"]["raw"]["losses"]
        scores = remap({k:past["scores"][k] for k in self.history.SETS})
        scores["categories"] = remap(past["scores"]["categories"])
        if set(scores["categories"]) != set(prior.PUBLIC) or any(
                sum(v["raw"][k] for v in scores["categories"].values()) != scores["public"]["raw"][k]
                for k in ("gains","losses")):
            raise ValueError("Inconsistent public transitions")
        repeated, prose = protocol.repeated_controls(
            dict(tasks,scores=remap(tasks["scores"]),retention=remap(tasks["retention"])),
            dict(past,scores=scores),lost)
        labels = dict(zip(protocol.PAIRED,self.PAIR,strict=True))
        return {labels.get(k,k):v for k,v in repeated.items()}, prose, lost


    def project(self, values):
        if set(values) not in (set(self.PAIR),set(self.MODELS)):
            raise ValueError("Invalid model columns")
        labels = dict(zip(self.PAIR,protocol.PAIRED,strict=True))
        return {labels.get(k,k):v for k,v in values.items()}


    def abstention(self, group,models):
        results = group["results"]
        if set(results) != set(models):
            raise ValueError("Incomplete abstention comparison")
        for row in results.values():
            a,b = row["answerable"],row["unknown"]
            if (row["total"] != 40 or any(type(row[k]) != int or not 0<=row[k]<=40
                                         for k in ("answerable","unknown","both"))
                    or not max(0,a+b-40) <= row["both"] <= min(a,b)):
                raise ValueError("Impossible abstention pairs")
        for field in ("answerable","unknown","both"):
            transitions(*(results[k][field] for k in self.PAIR),40,group["changes"][field])
        return results


    def summary(self, words,record,dev,programs):
        repeated, prose, lost = self.earlier(words,record,dev,programs)
        for name in ("original_boundary","crossover_original"):
            self.comparison(words[name],80)
        fresh, other, both = (self.comparison(words[k],80,self.MODELS) for k in ("fresh","crossover","both"))
        styles = [self.comparison(words["styles"][name],80,self.MODELS) for name in self.reading.STYLES]
        missing = self.abstention(words["abstention"],self.MODELS)
        matrix = {}
        for k in self.MODELS:
            r = fresh[k]
            for field in ("exact","ranked"):
                a,b = (s[k][field]["correct"] for s in styles)
                if (a+b != r[field]["correct"]+other[k][field]["correct"]
                        or not max(0,a+b-80) <= both[k][field]["correct"] <= min(a,b)):
                    raise ValueError("Inconsistent instruction pairs")
            transitions(r["no_passage"]["correct"],r["ranked"]["correct"],80,r["passage"])
            low, high = r["passage"]["ci95_pp"]
            if not -100 <= low <= high <= 100:
                raise ValueError("Invalid passage interval")
            spec,email,solved = code_counts(record["exercises"]["scores"],k,"code")
            matrix[k] = dict(public=record["replay"]["scores"]["public"]["counts"][k],
                             reading=r["exact"]["correct"], reasoning=reasoning(r), pairs=r["exact"]["both"],
                             alternate=other[k]["exact"]["correct"], both_styles=both[k]["exact"]["correct"],
                             ranked=r["ranked"]["correct"], without=r["no_passage"]["correct"],
                             answerable=missing[k]["answerable"], unknown=missing[k]["unknown"],
                             complete=missing[k]["both"], specification=spec, email=email, coding=solved)
        delta = {f:matrix[self.KEY][f]-matrix[self.BASE][f] for f in matrix[self.KEY]}
        exact, passage = words["fresh"]["changes"]["exact"],fresh[self.KEY]["passage"]
        scores = programs[self.coding.PANELS[-1]]["scores"]["both"]["counts"]
        checks = dict(reading=delta["reading"]>0 and exact["ci95_pp"][0]>0, reasoning=delta["reasoning"]>0,
                      story_pairs=delta["pairs"]>0, crossover=delta["both_styles"]>0,
                      styles=all(s[self.KEY]["exact"]["correct"]>=s[self.BASE]["exact"]["correct"] for s in styles),
                      passage=passage["ci95_pp"][0]>0 and matrix[self.KEY]["ranked"]>matrix[self.KEY]["without"],
                      abstention=delta["complete"]>0 and delta["unknown"]>=0 and delta["answerable"]>=0,
                      code=delta["coding"]>0, compositions=scores[self.KEY]>scores[self.BASE],
                      prose=prose["after"]<=prose["before"], no_losses=not any(lost.values()))
        return dict(matrix=matrix, checks=checks, eligible=all(checks.values()), exact=exact, passage=passage,
                    repeated=repeated, lost=lost)
