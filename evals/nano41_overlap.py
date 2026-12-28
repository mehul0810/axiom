"""Independent checks against fixed controls using the exact encoded training stream."""
from collections import Counter
from evals.nano32_code_cases import held
from model.nano41.train import dataset, p, PIN, read
from model.nano11.prepare import Screen


def check():
    rows = dataset()
    counts = Counter(r.tobytes() for r in rows)
    spec = read(PIN)
    if len(counts)!=spec["unique"] or max(counts.values())>2:
        raise ValueError("Unexpected repetition")
    dev = p.load()
    if any(r.tobytes() in counts for k in ("article","tasks","guard","text") for r in dev[k]):
        raise ValueError("Overlapping development row")
    cases = held()
    if len(cases)!=48:
        raise ValueError("Missing program controls")
    screen = Screen({p.normal(c["prompt"]) for c in cases})
    tok = p.Tokenizer()
    matches = 0
    for row in rows:
        ids = row.tolist()
        text = tok.decode(ids[2:ids.index(p.ASSISTANT)] if p.ASSISTANT in ids else ids[1:-1])
        matches += int(screen.matches(p.normal(text)))
    print("Fixed Python prompt matches",matches,"of",len(rows))
    if matches:
        raise ValueError("Review possible program prompt overlap")


if __name__=="__main__":
    check()
