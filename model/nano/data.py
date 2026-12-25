"""Generate original, single-turn tasks. No prompt files or model outputs as inputs."""
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "local/nano"
WINDOW = 128
WORDS = ("amber apple arrow atlas autumn badge berry birch blue boat book brass brook brown "
         "brush candle cedar cherry circle cloud coral crane dawn delta dune eagle earth elm "
         "fern field fire flame forest fox frost garden glass gold grape green hill ivory jade "
         "lake leaf lemon lime maple mint moon oak ocean olive orange paper peach pearl pine "
         "plum pond rain red river rose ruby sand silver sky snow spring star stone storm sun "
         "teal tree violet wave white willow wind winter wood yellow").split()
NAMES = "Sam Ada Maya Ava Lee Kim Noah Hugo Mina Zoe Max Leo Ana Theo Ben Ivy Priya Ali Kai Jay".split()
ITEMS = "books pens cards coins stamps apples pencils marbles tickets shells beads roses".split()


def normalized(prompt):
    return hashlib.sha256(" ".join(prompt.casefold().split()).encode()).hexdigest()


def compact(value):
    return json.dumps(value, separators=(",", ":"))


def code(r, lang, a, b, harder):
    # Only internal integer literals and fixed operators reach the interpreters.
    op, result = r.choice([("+", a+b), ("-", a-b), ("*", a*b), ("%", a % b)])
    expr = f"{a} {op} {b}"
    if harder:
        c = r.randint(2, 9)
        expr, result = f"({expr}) + {c}", result+c
    line = {"Python": f"print({expr})", "JavaScript": f"console.log({expr});",
            "PHP": f"<?php echo {expr};"}[lang]
    return line, str(result)


def sample(r, family, harder, checks):
    name, other, third = r.sample(NAMES, 3)
    item = r.choice(ITEMS)
    a, b = sorted(r.sample(range(1, 100 if harder else 31), 2), reverse=True)
    c = r.randint(2, 9)
    words = r.sample(WORDS, 5 if harder else 3)
    w, x, y = words[:3]
    only = r.choice(["Answer only.", "Return just the answer.", "No explanation.", "Give only the result."])
    if family == "arithmetic":
        expr, answer = r.choice([(f"{a} + {b}", a+b), (f"{a} - {b}", a-b),
                                 (f"{a} * {c}", a*c), (f"{a*c} / {c}", a)])
        if harder and r.randrange(2):
            expr, answer = f"({expr}) + {c}", answer+c
        return r.choice([f"What is {expr}?", f"Calculate {expr}.", f"Solve {expr}.",
                         f"Evaluate {expr}."]) + " " + only, str(answer)
    if family == "story":
        start = f"{name} has {a} {item}."
        if r.randrange(2):
            start += f" {other} gives {name} {b} more."
            total, expr = a+b, f"{a} + {b}"
        else:
            start += f" {name} gives {b} to {other}."
            total, expr = a-b, f"{a} - {b}"
        if harder:
            start += f" {name} finds {c} more."
            total, expr = total+c, f"{expr} + {c}"
        q = f"{start} How many {item} does {name} have now?"
        if r.randrange(2):
            return q + " Show the equation.", f"{expr} = {total}"
        return q + " " + only, str(total)
    if family == "logic":
        order = [name, other, third]
        facts = [f"{name} is taller than {other}.", f"{other} is taller than {third}."]
        if harder:
            r.shuffle(facts)
        degree, answer = r.choice([("tallest", order[0]), ("shortest", order[-1])])
        return f"{' '.join(facts)} Who is {degree}? {only}", answer
    if family == "reading":
        facts = [(name, a, w), (other, b, x), (third, c, y)][:3 if harder else 2]
        who, n, color = r.choice(facts)
        text = " ".join(f"{p} chose the box labeled {label} with the number {i}." for p,i,label in facts)
        q, answer = r.choice([(f"Which number did {who} choose?", str(n)),
                              (f"Who chose the box labeled {color}?", who),
                              (f"What was the label on the box {who} chose?", color)])
        return f"{text} {q} {only}", answer
    if family == "format":
        sep = r.choice([", ", " | ", " ", "-"])
        action, result = r.choice([("in reverse order", words[::-1]),
                                   ("in alphabetical order", sorted(words)),
                                   ("in the original order", words)])
        return (f"Write these words {action}, separated by {json.dumps(sep)}. "
                f"Output only the list.\n{', '.join(words)}"), sep.join(result)
    if family == "json":
        fields = {"name": name, "item": item, "count": a}
        if harder:
            fields["label"] = w
        keys = list(fields)
        r.shuffle(keys)
        desc = ", ".join(f"{k}={fields[k]}" for k in keys)
        return (f"Return only a JSON object for {desc}. Keep key order. Use a number for count.",
                compact({k: fields[k] for k in keys}))
    if family == "tool":
        tool, fields = r.choice([("search", {"query": w+" "+x, "limit": b}),
                                 ("stock", {"item": item, "quantity": a}),
                                 ("weather", {"city": r.choice(["Paris", "Tokyo", "Delhi", "Oslo", "Rome"]),
                                              "days": c})])
        if harder:
            fields["tag"] = y
        args = ", ".join(f"{k}={json.dumps(v)}" for k,v in fields.items())
        return (f"Encode {tool}({args}) as a tool call. Return only JSON with name and arguments.",
                compact({"name": tool, "arguments": fields}))
    lang = r.choice(["Python", "PHP", "JavaScript"])
    line, result = code(r, lang, a, b, harder)
    checks[lang][line] = result
    if family == "write":
        expr = line.split("echo ")[-1][:-1] if lang == "PHP" else line[line.index("(")+1:line.rindex(")")]
        return f"Write one line of {lang} to print {expr}. Code only." + (" Include <?php." if lang == "PHP" else ""), line
    return f"What does this {lang} code print? {only}\n{line}", result


def verify_code(checks):
    for lang, cases in checks.items():
        cmd, delim = {"Python": ([sys.executable, "-I", "-S", "-"], "\n"),
                      "JavaScript": (["node", "-"], "\n"),
                      "PHP": (["php", "-n"], ' echo "\\n";\n')}[lang]
        source = delim.join(cases)
        if lang == "PHP":
            source = "<?php\n" + source.replace("<?php ", "")
        output = subprocess.run(cmd, input=source, text=True, capture_output=True,
                                timeout=120, check=True).stdout.splitlines()
        if output != list(cases.values()):
            raise ValueError(f"{lang} answer verification failed")


def build(folder, count):
    folder.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer()
    seen = set()
    checks = {lang: {} for lang in ("Python", "JavaScript", "PHP")}
    stats = {}
    for split, n, hard in [("dev", 1024, True), ("basic", count//4, False), ("mixed", count, True)]:
        r = random.Random("nano1-" + split)
        families = ["arithmetic", "story", "logic", "reading", "format", "json", "tool", "write", "trace"]
        rows, lengths, counts = [], [], Counter()
        for _ in range(n*5):
            family = r.choice(families)
            q, a = sample(r, family, hard, checks)
            h = normalized(q)
            if h in seen:
                continue
            seen.add(h)
            qi, ai = tok.encode(q), tok.encode(a)
            if not q.strip() or not a.strip() or tok.decode(qi) != q or tok.decode(ai) != a:
                raise ValueError("Tokenizer round trip failed")
            row = [BOS, USER, *qi, ASSISTANT, *ai, EOS]
            if len(row) > WINDOW+1:
                raise ValueError("Would truncate an example")
            counts[family] += 1
            lengths.append(len(row))
            rows.append(row)
            if len(rows) == n:
                break
        if len(rows) != n:
            raise ValueError("Insufficient distinct prompts")
        # Pack complete turns. Pad only the unused suffix with BOS, masked in loss.
        packed = []
        for row in rows:
            if not packed or len(packed[-1])+len(row) > WINDOW+1:
                packed.append([])
            packed[-1].extend(row)
        data = np.full((len(packed), WINDOW+1), BOS, dtype=np.uint16)
        for i, row in enumerate(packed):
            data[i, :len(row)] = row
        np.save(folder / split, data)
        stats[split] = dict(examples=n, tasks=dict(counts), windows=len(packed),
                            targets=sum(lengths)-n, max_length=max(lengths),
                            sha256=hashlib.sha256(data.tobytes()).hexdigest())
        print(split, stats[split], flush=True)
    verify_code(checks)
    stats["executed"] = {k: len(v) for k,v in checks.items()}
    (folder/"prompts.bin").write_bytes(b"".join(bytes.fromhex(h) for h in sorted(seen)))
    (folder/"verified.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    build(BASE / "data", 160000)
