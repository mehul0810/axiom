"""Recombine independently checked instructions without changing their targets."""
from collections import Counter
import json
from pathlib import Path
from random import Random

from evals import public
from evals.nano12_controls import save
from model.nano11.sources import normal
from model.nano21.prepare import Filter
from . import coding, language, prepare

PIN = prepare.HERE/"recovery_inputs.json"
PLAN = prepare.HERE/"RECOVERY.md"
STYLES = (
    "{q}\n{p}\nUse exactly one word in your response.",
    "{p}\n{q}\nPlease answer in one word.",
    "Use a single word to answer. {q}\n\n{p}",
    "Answer briefly with one word from this story.\n{p}\n{q}",
    "Select just one word from the story as your answer.\n{q}\nStory: {p}",
    "{p}\n\nGive only one word for this question. {q}",
    "{q}\n\n{p}\n\nAnswer with a single word from the paragraph.",
    "Give a one word answer.\n\n{p}\n\n{q}",
)


def reading():
    """Change the framing alone. Every target is rechecked at the BPE span level."""
    import re
    form = language.FORMS[0]
    pattern = re.compile(re.escape(form).replace(r"\{p\}",r"(?P<p>.+)").replace(r"\{q\}",r"(?P<q>.+)"))
    rng = Random(3281)
    original = language.training()+list(prepare.passages(prepare.prior.prior.prior.read()["train_language"]))
    for i in range(0,len(original),8):
        styles = rng.sample(STYLES,3)
        for kind,prompt,a in (original[i],original[i+4]):
            parts = pattern.fullmatch(prompt).groupdict()
            for style in styles:
                yield kind,style.format(**parts),a


def paraphrases():
    """Sample syntax independently of scale, shift and aggregation."""
    rng = Random(3251)
    for s,d in coding.compositions():
        a = abs(d)
        plus = d>0
        op,prep,edit = ("add","to","increase") if plus else ("subtract","from","decrease")
        for mode in coding.MODES:
            order = coding.MODES.index(mode)
            outputs = (
                ("Keep the original order in the output list.", "Return a list in input order.",
                 "Give back the list of results in the same order."),
                ("Reverse the output list.", "Return a list in reverse order.",
                 "Give back the list from last to first."),
                ("Sort the output list from low to high.", "Return a list in ascending order.",
                 "Give back the sorted list of results, smallest first."),
                ("Sum the outputs, using zero for an empty list.", "Return the sum, or zero if empty.",
                 "Give back the total of the results, starting from zero."),
            )[order]
            operations = (
                f"Multiply each number by {s}, then {op} {a}.",
                f"For each value, {op} {a} {prep} the product of that value and {s}.",
                f"For every element, multiply by {s} and {op} {a} {prep} the result.",
                f"Take each integer times {s}. Then {edit} that product by {a}.",
                f"Scale each input by {s} and {edit} each scaled value by {a}.",
                f"First multiply each item by {s}. Next {op} {a} {prep} each product.",
                f"For an item x, use {s} * x {'+' if plus else '-'} {a}.",
                f"For each entry take {s} times the entry and then {op} {a}.",
            )
            openings = ("Python function process(values) receives a list of integers.",
                        "Write process(values) in Python for a list of integers.",
                        "I need a Python function called process(values) on an integer list.",
                        "Implement process(values) for integer lists in Python.")
            ends = ("Just code.", "Give the function only.", "Return code only.", "Python only.")
            seen = set()
            for _ in range(100):
                optext,goal = rng.choice(operations),rng.choice(outputs)
                request = [rng.choice(openings),optext,goal]
                rng.shuffle(request)
                prompt = rng.choice((" ","\n")).join([*request,rng.choice(ends)])
                if prompt not in seen:
                    yield "code",prompt,coding.reference(s,d,mode,"n")
                    seen.add(prompt)
                if len(seen)==16:
                    break


def legacy():
    # A distinct frame for each of the older verified program descriptions.
    for _,q,a in prepare.prior.coding.training():
        prefix = next(p for p in ("zero-indexed integer list. ","zero-based indices. ",
                                  "Indices start at zero. ") if p in q)
        prompt = q.split(prefix,1)[1]
        rule,goal = prompt.rsplit(" Return ",1)
        description = goal.split(".")[0]
        yield ("prior",f"Create only Python process(values). Its result should be {description}. "
               f"The input is a list of integers with index origin zero. {rule}",a)


def proposals():
    base = prepare.rows()
    if public.digest(base)!=json.loads(prepare.PIN.read_text())["train"]:
        raise ValueError("Different original training turns")
    extra = list(reading())+list(paraphrases())+list(legacy())
    allowed = {a for kind,q,a in base if kind=="code"}
    if (any(k=="code" and a not in allowed for k,q,a in extra)
            or len(extra)!=5760+3456+768):
        raise ValueError("Missing or unverified programs")
    return base,extra


def sources():
    return prepare.files([Path(__file__),PLAN,prepare.PIN,*[
        prepare.ROOT/"evals"/(name+".py") for name in ("nano32_confirm_blind","nano32_confirm_code")]])


def training():
    pin = json.loads(PIN.read_text())
    base,extra = proposals()
    turns = base+[extra[i] for i in pin["admitted"]]
    if sources()!=pin["sources"] or public.digest(turns)!=pin["train"]:
        raise ValueError("Changed recovery curriculum")
    return prepare.encoded(turns)


def freeze():
    from evals import nano32_confirm_blind as blind, nano32_confirm_code as code, nano31_wording
    stamp = sources()
    base,extra = proposals()
    packet = (blind.rows(),code.held())
    original = prepare.held()
    protected = [r for split in (*original,*packet,*prepare.prior.held(),*nano31_wording.variants().values())
                 for r in split]
    exclusion = Filter({normal(r[field]) for r in protected for field in ("prompt","passage") if field in r})
    seen = {normal(q) for _,q,_ in base}
    indices = []
    iterator = prepare.encode_pairs(prepare.Tokenizer(),((q,a) for _,q,a in extra))
    allowed = set()
    for i,((kind,q,_),seq) in enumerate(zip(extra,iterator,strict=True)):
        if kind in ("reading","evidence"):
            try:
                prepare.prior.lessons.span(seq,list(seq).index(prepare.ASSISTANT))
            except ValueError:
                continue
        if len(seq)<=256 and normal(q) not in seen and not exclusion.matches(q):
            allowed.add(i)
    for i,(_,q,_) in enumerate(extra):
        other = i+3 if i%6<3 else i-3
        if i in allowed and (i>=5760 or other in allowed) and normal(q) not in seen:
            indices.append(i)
            seen.add(normal(q))
    turns = base+[extra[i] for i in indices]
    groups = dict(Counter(k for k,_,_ in turns))
    print(groups,len(indices),flush=True)
    if (groups["prior"]<=5120 or groups["code"]<4000 or len(seen)!=len(turns)
            or [(r["expected"],r["tests"]) for r in packet[1]]!=
               [(r["expected"],r["tests"]) for r in original[1]]):
        raise ValueError("Missing controls or lessons")
    prepare.encoded(turns)
    screens = prepare.screen(turns,packet)
    first = Filter({normal(r[field]) for block in original for r in block
                    for field in ("prompt","passage") if field in r})
    if (any(first.matches(r["prompt"]) for block in packet for r in block)
            or any(first.matches(r["passage"]) for r in packet[0])):
        raise ValueError("Reuse of prior test content")
    record = dict(sources=stamp,groups=groups,train=public.digest(turns),held=public.digest(packet),
                  admitted=indices,screens=screens)
    if stamp!=sources():
        raise ValueError("Modified inputs")
    if not PIN.exists():
        save(PIN,record)
    if json.loads(PIN.read_text())!=record:
        raise ValueError("Changed admission")
    print("Verified",len(turns))


if __name__=="__main__":
    freeze()
