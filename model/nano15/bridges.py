"""Paired reading lessons with a changed question or a changed piece of evidence."""
import re
from random import Random

from model.nano12.spans import WORD
from model.nano15 import links


# Avoid partial literal matches against Monday, Mona and Leon.
_NAMES = [name for name in links.PEOPLE if name not in ("Mo", "Leo")]
_THINGS = "cup plate bowl spoon fork vase lid mug dish jug pot lamp stool tray".split()
_MATERIALS = "wood clay glass stone plastic steel copper brass silver bamboo".split()
_COLORS = "green yellow red white blue black brown pink purple gray teal violet".split()
_MARKS = "star heart circle square triangle cross moon leaf diamond flower".split()
_BINS = "chest basket bin crate box drawer bag cart".split()
_PETS = "dog cat rabbit hamster parrot turtle pony canary ferret".split()
_SUBJECTS = "French Spanish German Latin English Italian Dutch Greek Hindi Korean Arabic".split()
_DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
_ROLES = "clerk guard manager cleaner cook cashier driver painter gardener".split()
_PLACES = "museum hotel theater station school hospital library market stadium".split()
_CITIES = "Boston Lisbon Atlanta Delhi Toronto Cairo London Tokyo Sydney Naples Prague Athens".split()

_OWNS = ("{a} owns the {b}", "The {b} belongs to {a}", "{a} is the owner of the {b}")
_COLOR = ("The {a} is {b}", "The {b} item is the {a}", "The color of the {a} is {b}")
_MARK = ("The {a} bears a {b}", "There is a {b} on the {a}", "The {a} is marked with a {b}")
_SORT = ("Items marked with a {a} go in the {b}", "The {b} is for items bearing a {a}",
         "Everything with a {a} on it goes in the {b}")

# Each scene gives the word pools, alternate readings of each edge, and
# questions from either end. Roles can share a pool, even within a single path.
_SCENES = (
    ((_NAMES, _THINGS, _MATERIALS),
     (_OWNS, ("The {a} is made of {b}", "The material of the {a} is {b}",
              "They used {b} to make the {a}")),
     (("What is {}'s item made of", "Which material was used to make the item owned by {}"),
      ("Who owns the item made of {}", "Whose item is made of {}"))),
    ((_NAMES, _THINGS, _COLORS),
     (_OWNS, _COLOR),
     (("What color is {}'s item", "Which color is the object that {} owns"),
      ("Who owns the {} item", "Who does the {} object belong to"))),
    ((_THINGS, _MARKS, _BINS),
     (_MARK, _SORT),
     (("Where does the {} go", "Which container is for the {}"),
      ("Which listed item goes in the {}", "Which item should go in the {}"))),
    ((_THINGS, _COLORS, _MARKS, _BINS),
     (_COLOR, ("Every {a} item bears a {b}", "All {a} objects are marked with a {b}",
               "There is a {b} on every {a} item"), _SORT),
     (("Where should the {} go", "Which container holds the {} after sorting"),
      ("Which object goes in the {}", "Which listed object belongs in the {}"))),
    ((_NAMES, _PETS, _NAMES),
     (_OWNS, ("The {a} is named {b}", "{b} is the name of the {a}", "The {a} is called {b}")),
     (("What is the name of {}'s pet", "What is the pet owned by {} called"),
      ("Who owns {}", "Who is the owner of {}"))),
    ((_NAMES, _NAMES, _NAMES),
     (("{a} teaches {b}", "{b} is a student of {a}", "{a} is the teacher of {b}"),
      ("{b} is the child of {a}", "{a} is the parent of {b}", "{b} is {a}'s child")),
     (("Who is the child of {}'s student", "Whose parent does {} teach"),
      ("Who teaches {}'s parent", "Who is the teacher of the parent of {}"))),
    ((_NAMES, _SUBJECTS, _DAYS),
     (("{a} takes {b} lessons", "{a} is in the {b} class", "The {b} class includes {a}"),
      ("The {a} class meets on {b}", "{a} lessons are on {b}", "{b} is the day for {a} lessons")),
     (("When is {}'s class", "What day does {} have lessons"),
      ("Who has a lesson on {}", "Whose class meets on {}"))),
    ((_NAMES, _ROLES, _PLACES, _CITIES),
     (("{a} is the {b}", "The {b} is {a}", "{a} works as the {b}"),
      ("The {a} works at the {b}", "The {b} is where the {a} works"),
      ("The {a} is in {b}", "{b} is home to the {a}", "The {a} is located in {b}")),
     (("In which city does {} work", "What city is {}'s workplace in"),
      ("Who works in {}", "What is the name of the person working in {}"))),
)


def _pattern(text):
    return re.compile(text.replace("{a}", r"(?P<a>[A-Za-z]+)").replace("{b}", r"(?P<b>[A-Za-z]+)"))


_RULES = [([[_pattern(t) for t in edge] for edge in edges],
           [[_pattern(t.replace("{}", "{a}")) for t in side] for side in questions])
          for _, edges, questions in _SCENES]


def _read(fields, rules, facts, source, reverse):
    # Recover one-to-one associations from the printed clauses. In particular,
    # names alone cannot distinguish a teacher from a student or a parent.
    maps = [{} for _ in rules]
    for sentence in facts:
        for clause in sentence.split(", while "):
            if not clause:
                raise ValueError("Missing clause")
            clause = clause[0].upper() + clause[1:]
            matches = [(i, m["a"], m["b"]) for i, edge in enumerate(rules) for pattern in edge
                       if (m := pattern.fullmatch(clause))]
            if len(matches) != 1:
                raise ValueError("Unrecognized or ambiguous fact")
            i, left, right = matches[0]
            if (left not in fields[i] or right not in fields[i+1]
                    or left in maps[i] or right in maps[i].values()):
                raise ValueError("Invalid or repeated assignment")
            maps[i][left] = right
    if len(maps[0]) < 2 or any(set(a.values()) != set(b) for a, b in zip(maps, maps[1:])):
        raise ValueError("Missing evidence")
    seen = set()
    for column in [*maps, maps[-1].values()]:
        if seen.intersection(column):
            raise ValueError("Entity used in multiple roles")
        seen.update(column)
    if reverse:
        maps = [{v: k for k, v in m.items()} for m in reversed(maps)]
    if source not in maps[0]:
        raise ValueError("Missing subject")
    for edge in maps:
        source = edge[source]
    return source


def solve(prompt):
    facts, question = links._split(prompt)
    for (fields, _, _), (rules, queries) in zip(_SCENES, _RULES, strict=True):
        for reverse, side in enumerate(queries):
            for pattern in side:
                if match := pattern.fullmatch(question):
                    return _read(fields, rules, facts, match["a"], reverse)
    raise ValueError("Unknown question")


def _facts(order, rows, swap):
    for sentence in order:
        clauses = []
        for i, j, template in sentence:
            other = 1 - j if swap == i and j < 2 else j
            clause = template.format(a=rows[j][i], b=rows[other][i+1])
            if clauses and not template.startswith("{"):
                clause = clause[0].lower() + clause[1:]
            clauses.append(clause)
        yield ", while ".join(clauses)


def groups(seed):
    rng = Random(seed)
    while True:
        fields, edges, questions = rng.choice(_SCENES)
        n = rng.choice((2, 2, 3))
        names = iter(rng.sample(_NAMES, n * fields.count(_NAMES)))
        columns = [[next(names) for _ in range(n)] if field is _NAMES else rng.sample(field, n)
                   for field in fields]
        rows = list(zip(*columns, strict=True))
        order = []
        for i, edge in enumerate(edges):
            clauses = [(i, j, rng.choice(edge)) for j in rng.sample(range(n), n)]
            if rng.random() < .25:
                order.append(clauses[:2])
                clauses = clauses[2:]
            order.extend([c] for c in clauses)
        rng.shuffle(order)
        render = links._layout(rng)
        reverse = rng.randrange(2)
        start, end = (-1, 0) if reverse else (0, -1)
        ask = rng.choice(questions[reverse])
        # Keep the answer-bearing clause fixed so the new answer always
        # occupies a different word position. Change an earlier link instead.
        change = reverse + rng.randrange(len(edges)-1) if rng.randrange(2) else None
        pair = []
        for k in range(2):
            subject = rows[k if change is None else 0][start]
            facts = _facts(order, rows, change if k else None)
            prompt = render(facts, ask.format(subject))
            answer = rows[k][end]
            if solve(prompt) != answer:
                raise ValueError("Rendered evidence does not support target")
            pair.append((prompt, answer, WORD.findall(prompt).index(answer)))
        yield tuple(pair)
