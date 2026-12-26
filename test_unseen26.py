"""Packet integrity, independent answer keys and isolated grader controls."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import unseen19, unseen20, unseen21, unseen22, unseen22b, unseen23, unseen24, unseen25
from evals.unseen26 import cases, comprehension, grade


# Hand-checked paired answers, in source order. Missing facts are explicit.
_READING_KEYS = """Wednesday|Friday
silk|leather
City Hall|Maple Park
apple pie|unknown
$2|$4
Annie|Rita
green|blue
bent hinge|loose wire
unknown|23
45 minutes|30 minutes
Rusty|Pepper
ten|eleven
closet|attic
soccer|unknown
writing|reading
bright white|pale pink
cheese|milk
ground floor|second floor
unknown|bus
3 cups|1 cup
eight|seven
35|48
Denver|Boston
October|unknown
rattles|drips
Vostin|Neral
unknown|VK-809
zinc ochre|opal ash
29.4 seconds|17.6 seconds
Tova Kelk|Anevo Li
81Q|unknown
0.121 kg|0.037 kg
violet lynx|copper ibis
+6.5 dB|-1.7 dB
B/191|K/211
unknown|4817
zelom|neqqu
L-8K|V-2R
7361 crowns|5194 crowns
Ormi No 4|Veyra No 6
04:38:11|unknown
Eb|F#
Kesh Ul Reef|Riva Ok Reef
$31.02|$412.08
8.042 s|7.913 s
unknown|JM73
Iqulo|Xalven
Odo Vaz|Ilsa Qon
26.25 L|81.75 L
r9-j.txt|s5-m.txt
Grace|Theo
6 pm|8 pm
12 miles|19 miles
scarves|mittens
unknown|windowsill
Saturday|Sunday
penny|key
Henry|Lucy
plain|striped
walnut|unknown
$15|$7
pie|soup
horse|fox
August|July
unknown|coffee
red|orange
chute|shelf
Clay|Benton
radio|clock
corner shop|unknown
Rose|Pat
07:40|09:15
today|tomorrow
piano|violin
unknown|Dad
Jolvik|Neuza
unknown|Silo Fen
F2-KZ|F7-KZ
Drel|Tiro
Ely-7|Zet-5
unknown|88.3 kg
Faro Drift|Nusu Walk
17.05 zeds|17.25 zeds
rylite|orven
Tim Ir|Paz Ki
Muvi 81|unknown
Z-044|P-410
Prel Uvo|Oru Venn
W7.13|H8.20
Hix|Daz
unknown|731 BCE
5.49 drams|3.71 drams
39.18 cm|41.57 cm
LA/07|AR/43
19:21|12:09
ZE.338|unknown
Ey9|Ix4
Zala Pru|Etto Niv
-6.2 C|-9.1 C
83m04s|87m32s"""


_INSTRUCTION_KEYS = (
    ({"children": 6-4, "adults": 9-2}, {"children": 6+4, "adults": 9+2}),
    (14*(6+2), 14*(6-2)), ("ZN495AU", "NZ495UA"), ("jack", "omar"),
    (9*4, 2*(9+4)), ([True, False, True], [True, True, False]), ("on", "off"),
    ("AvOcAdO", "xvxcxdx"), (32-9, 32-9-4), (["Tue", "Thu"], ["Wed"]), ("nege", "stbr"),
    tuple(sum(i % m == 0 for i in range(4, 21)) for m in (4, 5)),
    (["Bo", "Ed", "Vi", "Jo"], ["Jo", "Bo", "Ed", "Vi"]), ("coat", "umbrella"),
    (80*15//100, 80*85//100), ("7a7b7c", "A7B7C7"), (["Pat", "Ola", "Vic"], ["Vic", "Ola", "Pat"]),
    (15-6-1, 6-1), ("AX+BZ:CQ", "AX:BZ+CQ"), ({"mean": 24//4}, {"median": 7}),
    ("red", "blue"), ((3+4)*5, 3+4*5), (["noon", "tree"], ["map", "rain"]),
    ("0099", "0110"), (4*8, 6*8), ("fish", "moth"), ({"B": 34+3, "A": 28+6}, {"B": 34, "A": 28}),
    ("ABCDEFGH"[::3], "ABCDEFGH"[1::3]), (19//4*4, 19%4),
    (["X6", "Y20", "Z10"], ["X5", "Y12", "Z7"]), ("crop", "crow"),
    ((120-20)*9//10, 120*9//10-20), ("lane", "plan"),
    ({"Y": False, "X": True}, {"Y": True, "X": False}), ("Thursday", "Saturday"),
    (5+2*6, 2*(5+2*3)), ("OAGE", "ORNE"), ([5], [3, 4, 7, 9]), ("snap", "clap"),
    ("data/Logs/part.TXT", "data/logs/part.txt"),
    (sum("1" in str(i) for i in range(10, 30)), "".join(map(str, range(10, 30))).count("1")),
    ([2, 2], [5, -1]), ("03"+"29"+"47", "74"+"92"+"30"), (20-12//4, 20-8//4),
    ({"blue": 7, "red": 1}, {"blue": 3, "red": 3}), ("shell", "nut"),
    ("oak elm pine fir", "oak pine elm fir"), (13%5, 5-13%5), ([1, 3, 4, 5], [2, 6]),
    ("14:30", "13:20"),
)


# Independently expressed controls. Only the existing isolated grader executes these.
_EXPRESSIONS = {
    "vials": ("divmod(ml, 6)[0]", "divmod(ml, 6)[1]"),
    "hinge": ("''.join(reversed(s[:len(s)//2]))+s[len(s)//2:]",
              "s[:len(s)//2]+''.join(reversed(s[len(s)//2:]))"),
    "milestones": ("[x for i,x in enumerate(xs) if all(x>y for y in xs[:i])]",
                   "[x for i,x in enumerate(xs) if all(x<y for y in xs[:i])]"),
    "rail": ("n//4*4", "-(-n//4)*4"),
    "letterbox": ("''.join(w[:1] for w in line.split())", "''.join(w[-1:] for w in line.split())"),
    "spacers": ("sum(([i,0] for i in a), [])", "sum(([0,i] for i in a), [])"),
    "diagonal": ("sum(range(n))", "sum(range(1,n+1))"),
    "folio": ("'.'*(7-len(text))+text", "text+'.'*(7-len(text))"),
    "piles": ("[sum(sizes[i:i+2]) for i in range(0,len(sizes)-1,2)]",
              "[sizes[i]*sizes[i+1] for i in range(0,len(sizes)-1,2)]"),
    "stamps": ("n%10**(len(str(n))-1)", "int('0'+str(n)[:-1])"),
    "feather": ("s[len(s)-len(s.lstrip('.')):]", "s[:len(s.rstrip('.'))]"),
    "highway": ("3+2*len(range(5,miles+1,5))", "3+2*len(range(0,miles,5))"),
    "badge": ("[v for i,v in enumerate(tags) if v not in tags[:i]+tags[i+1:]]",
              "[v for i,v in enumerate(tags) if v in tags[:i]+tags[i+1:]]"),
    "trails": ("max(path[:i].count('U')*2-i for i in range(len(path)+1))",
               "max(path[:i].count('D')*2-i for i in range(len(path)+1))"),
    "keycaps": ("''.join(x+x if 'A'<=x<='Z' else x for x in s)",
                "''.join(x+x if 'a'<=x<='z' else x for x in s)"),
    "periphery": ("[x for i,x in enumerate(values) if i in (0,len(values)-1)]",
                  "[x for i,x in enumerate(values) if 0<i<len(values)-1]"),
    "currency": ("(coins//7+1)*7-coins", "(coins+6)//7*7-coins"),
    "filing": ("' '.join(sorted(s.split(),key=lambda w:len(w)))",
               "' '.join(sorted(s.split(),key=lambda w:-len(w)))"),
    "altitude": ("[data[i]-data[i-1] for i in range(1,len(data))]",
                 "[data[i-1]-data[i] for i in range(1,len(data))]"),
    "braces": ("'['+']['.join(s)+']' if s else ''", "'[%s]'%s"),
    "signpost": ("max(n-3,3-n)", "max(n+3,-n-3)"),
    "seating": ("[row[i] for i in sorted(range(len(row)),key=lambda i:i%2)]",
                "[row[i] for i in sorted(range(len(row)),key=lambda i:-(i%2))]"),
    "markers": ("sum(not x for x in s.split(','))", "len(list(filter(None,s.split(','))))"),
    "cobble": ("sum(range(1,n*2,2))", "sum(range(2,n*2+1,2))"),
    "painted": ("''.join(c if c.strip() else '_' for c in s)",
                "''.join(c if 'a'<=c.lower()<='z' else '_' for c in s)"),
    "split_bill": ("len(range(0,n,4))", "len(range(3,n,4))"),
    "buffer": ("xs+[0]*((len(xs)+3)//4*4-len(xs))", "[0]*((len(xs)+3)//4*4-len(xs))+xs"),
    "fingerprint": ("[ord(c) for c in s]", "[ord(c) for c in s[::-1]]"),
    "coupon": ("sum((n,-3))", "sum((n,3))"),
    "pivoted": ("[row[(i+1)%len(row)] for i in range(len(row))]",
                "[row[i-1] for i in range(len(row))]"),
    "tint": ("([w for w in s.split() if len(w)>1]+[''])[0]",
             "(['']+[w for w in s.split() if len(w)>1])[-1]"),
    "orbit": ("[int(x) for x in sorted(str(n))]", "[int(x) for x in sorted(str(n))[::-1]]"),
    "nearby": ("[abs(x-min(values)) for x in values]", "[abs(x-max(values)) for x in values]"),
    "catalog": ("''.join(dict.fromkeys(sorted(s)))", "''.join(dict.fromkeys(sorted(s)))[::-1]"),
    "windfall": ("sum(max(0,x) for x in vals)", "sum(max(0,-x) for x in vals)"),
    "stitch": ("' '.join(s.split()).replace(' ','++')", "' '.join(s.split()).replace(' ','/.')"),
    "distance_to": ("5+(5-x)", "0-x"),
    "zebra": ("[xs[i]-i for i in range(len(xs))]", "[xs[i]+i for i in range(len(xs))]"),
    "linker": ("text.partition('_')[0][-1:] if '_' in text else ''", "text.rpartition('_')[0][-1:]"),
    "prism": ("n*2*3", "2*(n*2+n*3+2*3)"),
    "splitter": ("[i for i in range(len(s)) if s[i].isalpha()]",
                 "[i for i in range(len(s)) if not s[i].isalpha()]"),
    "quartet": ("list(map(sum,zip(data,data[1:],data[2:])))",
                "list(map(max,zip(data,data[1:],data[2:])))"),
    "stacked": ("len(dict.fromkeys(s.upper().split()))", "len(dict.fromkeys(s.split()))"),
    "march": ("[i for i in range(n,0,-1) if i%3==0]", "[i for i in range(1,n+1) if i%3==0]"),
    "shavings": ("sorted(values,key=lambda x:x*x)", "sorted(values,key=lambda x:-x*x)"),
    "badge_text": ("''.join('*' if c==s[0] else c for c in s)",
                   "''.join('*' if c==s[-1] else c for c in s)"),
    "lanes": ("divmod(n,8)[0]", "divmod(n,8)[1]"),
    "gaps": ("min([abs(x-y) for i,x in enumerate(xs) for y in xs[i+1:]] or [0])",
             "max([sorted(xs)[i]-sorted(xs)[i-1] for i in range(1,len(xs))] or [0])"),
    "spokes": ("''.join(('-' if i else '')+x for i,x in enumerate(s))",
               "''.join(('..' if i else '')+x for i,x in enumerate(s))"),
    "scorecard": ("sum(sorted(points)[:-1])", "sum(sorted(points)[1:])"),
}


def _ngrams(rows):
    result = set()
    for row in rows:
        tokens = re.findall(r"\w+", row["prompt"].casefold())
        result.update(tuple(tokens[i:i+12]) for i in range(len(tokens)-11))
    return result


class Packet(unittest.TestCase):
    def test_structure(self):
        tasks, reading = cases(), comprehension()
        self.assertIs(grade, unseen22.grade)
        self.assertEqual(tasks, cases())
        self.assertEqual(reading, comprehension())
        self.assertEqual([t["suite"] for t in tasks], ["instruction"]*100 + ["implementation"]*100)
        self.assertEqual([t["suite"] for t in reading], ["instruction"]*200)
        for i, row in enumerate(tasks, 1):
            self.assertEqual(row["id"], f'u26-{row["suite"]}-{i:03d}')
        for i, row in enumerate(reading, 1):
            self.assertEqual(row["id"], f"u26-reading-{i:03d}")
        all_rows = tasks + reading
        self.assertEqual(len({t["id"] for t in all_rows}), 400)
        self.assertEqual(len({t["family"] for t in all_rows}), 200)
        self.assertEqual(len({t["pair"] for t in all_rows}), 200)
        for row in all_rows:
            self.assertNotIn("~", row["prompt"])
            self.assertLessEqual(len(row["prompt"]), 320)
        for a, b in zip(all_rows[::2], all_rows[1::2], strict=True):
            for field in ("cell", "pair", "suite", "family", "form", "inputs", "name", "param"):
                self.assertEqual(a.get(field), b.get(field))
            self.assertNotEqual(a["prompt"], b["prompt"])
            self.assertNotEqual(a["expected"], b["expected"])
            if a["suite"] == "implementation":
                self.assertIsNot(a["inputs"], b["inputs"])
                self.assertEqual(len(a["inputs"]), 10)
                self.assertEqual(len(set(map(json.dumps, a["inputs"]))), 10)
                self.assertEqual(len(a["expected"]), 10)
                self.assertGreaterEqual(sum(x != y for x, y in zip(
                    a["expected"], b["expected"], strict=True)), 4, a["pair"])

    def test_unique(self):
        rows = cases() + comprehension()

        def normalized(items):
            return {re.sub(r"\W+", "", t["prompt"].casefold()) for t in items}

        prompts = normalized(rows)
        self.assertEqual(len(prompts), 400)
        grams = _ngrams(rows)
        for previous in (unseen19, unseen20, unseen21, unseen22, unseen22b, unseen23, unseen24, unseen25):
            earlier = previous.cases()
            if hasattr(previous, "comprehension"):
                earlier += previous.comprehension()
            self.assertFalse(prompts & normalized(earlier))
            self.assertFalse(grams & _ngrams(earlier))

    def check_keys(self, rows, pairs):
        for i, (a, b) in enumerate(pairs):
            for j, answer in enumerate((a, b)):
                row = rows[2*i+j]
                other = a if j else b
                with self.subTest(task=row["id"]):
                    if row["form"] == "json":
                        answer, other = json.dumps(answer), json.dumps(other)
                    self.assertTrue(grade(row, str(answer)))
                    for wrong in (None, "", str(answer)+" extra", str(other)):
                        self.assertFalse(grade(row, wrong))
        self.assertEqual(len(pairs)*2, len(rows))

    def test_instruction(self):
        self.check_keys(cases()[:100], _INSTRUCTION_KEYS)
        by_pair = {r["pair"]: r for r in cases()[:100]}
        self.assertFalse(grade(by_pair["parents"], '{"X":0,"Y":1}'))
        self.assertFalse(grade(by_pair["parents"], '{"X":true,"X":false,"Y":true}'))
        self.assertFalse(grade(by_pair["slice"], "PLAN"))
        self.assertFalse(grade(by_pair["percent"], "68.0"))

    def test_reading(self):
        rows = comprehension()
        self.check_keys(rows, [p.split("|") for p in _READING_KEYS.splitlines()])
        cells = {"plain_everyday", "plain_unusual", "indirect_everyday", "indirect_unusual"}
        self.assertEqual(Counter(r["cell"] for r in rows), dict.fromkeys(cells, 50))
        missing = [r for r in rows if r["expected"] == "unknown"]
        self.assertEqual(Counter(r["cell"] for r in missing), dict.fromkeys(cells, 5))
        self.assertEqual(len({r["expected"] for r in rows}), 181)
        passages = set()
        for left, right in zip(rows[::2], rows[1::2], strict=True):
            p, q = left["prompt"].split("\n\n")
            p2, q2 = right["prompt"].split("\n\n")
            self.assertEqual(p, p2)
            self.assertNotEqual(q, q2)
            passages.add(p)
            for r, question in ((left, q), (right, q2)):
                answer = r["expected"]
                self.assertEqual(r["form"], "literal")
                self.assertIn(len(answer.split()), range(1, 5))
                self.assertIn("reply unknown", question)
                if answer == "unknown":
                    self.assertNotIn("unknown", p.casefold())
                else:
                    self.assertEqual(p.count(answer), 1, r["id"])
                    self.assertNotIn(answer, question)
                if answer.swapcase() != answer:
                    self.assertFalse(grade(r, answer.swapcase()))
        self.assertEqual(len(passages), 100)

    def test_python(self):
        tasks = cases()[100:]
        self.assertEqual(set(_EXPRESSIONS), {t["name"] for t in tasks})
        for i, row in enumerate(tasks):
            with self.subTest(task=row["id"]):
                expression = _EXPRESSIONS[row["name"]][i%2]
                code = f'def {row["name"]}({row["param"]}):\n    return {expression}'
                self.assertTrue(grade(row, code))
                self.assertFalse(grade(tasks[i ^ 1], code))


if __name__ == "__main__":
    unittest.main()
