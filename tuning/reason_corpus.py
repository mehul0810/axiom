"""Original, deterministic Axiom Reason exercises. No network or external text."""

from functools import lru_cache
from itertools import combinations
from random import Random
from string import ascii_uppercase

_NUMBER = ("Reply with only the integer.", "Give just the number, without units.")
_LETTER = ("Reply with one uppercase letter.", "Give only the letter.")
_ORDER = ("Return the uppercase letters in order without spaces.",
          "Concatenate the letters in order, with no punctuation or spaces.")


def _fork_join(rng):
    setup, wrap = rng.randint(2, 20), rng.randint(2, 15)
    durations = [rng.randint(3, 48) for _ in range(rng.randint(2, 5))]
    times = ", ".join(map(str, durations))
    if rng.choice([True, False]):
        q = (f"Preparing the printers takes {setup} minutes. Then they run simultaneously "
             f"for {times} minutes respectively. After all finish, packing takes {wrap} minutes. "
             "How many minutes from the start of preparation to the end of packing?")
    else:
        q = (f"How many minutes does the entire build take? The final check takes {wrap} minutes "
             f"and waits for all parallel builds. They take {times} minutes respectively. "
             f"All builds begin together immediately after a {setup}-minute setup.")
    return q, setup + max(durations) + wrap, _NUMBER


def _critical_slack(rng):
    target, *others = rng.sample(range(2, 60), rng.randint(3, 6))
    times = ", ".join(map(str, others))
    if rng.choice([True, False]):
        q = (f"A {target}-minute test normally runs in parallel with tests taking {times} minutes. "
             "All start together. How many minutes can the first test start late at most "
             "without changing when the last test finishes?")
    else:
        q = (f"Several crews start together. The other crews need {times} minutes respectively. "
             f"My crew needs {target} minutes. What is the maximum delay in minutes to my "
             "crew's start that still lets everyone finish by the original overall finish time?")
    return q, max(0, max(others) - target), _NUMBER


def _worker_partition(rng):
    times = [rng.randint(2, 36) for _ in range(rng.randint(3, 7))]
    durations = ", ".join(map(str, times))
    worker, job = rng.choice([("printers", "print jobs"), ("editors", "edits"),
                              ("machines", "orders"), ("artists", "sketches")])
    q = (f"Two equally fast {worker} start together. Independent {job} take {durations} minutes. "
         f"Each of the two {worker} can handle one job at a time. No job can be split. "
         "Assign jobs freely. What is the minimum elapsed time in minutes to finish all jobs?")
    possible = {0}
    for t in times:
        possible |= {n + t for n in possible}
    total = sum(times)
    return q, min(n for n in possible if n * 2 >= total), _NUMBER


def _rules(rng, edges):
    clauses = [rng.choice([f"{a} must precede {b}", f"{b} comes after {a}",
                           f"{a} goes before {b}"]) for a, b in edges]
    rng.shuffle(clauses)
    return ". ".join(clauses) + "."


def _legal_orders(rng):
    labels = rng.sample(ascii_uppercase, rng.randint(4, 6))
    edges = rng.sample(list(combinations(labels, 2)), rng.randint(2, len(labels)))
    q = (f"Use each of {', '.join(sorted(labels))} exactly once. {_rules(rng, edges)} "
         "How many different linear orders meet all these requirements?")
    parents = {b: {x for x, y in edges if y == b} for b in labels}

    @lru_cache(None)
    def count(remaining):
        if not remaining:
            return 1
        return sum(count(remaining - {x}) for x in remaining if not parents[x] & remaining)

    return q, count(frozenset(labels)), _NUMBER


def _precedence_chain(rng):
    labels = rng.sample(ascii_uppercase, rng.randint(4, 6))
    edges = list(zip(labels, labels[1:]))
    if rng.choice([True, False]):
        edges.append((labels[0], labels[-1]))
    task = rng.choice(["Arrange the cards", "Order the deliveries", "Sequence the talks"])
    q = f"{task} {', '.join(sorted(labels))} from first to last. {_rules(rng, edges)}"
    return q, "".join(labels), _ORDER


def _rank_query(rng):
    labels = rng.sample(ascii_uppercase, rng.randint(4, 7))
    index = rng.randrange(len(labels))
    clues = []
    for i, label in enumerate(labels):
        if i == index:
            continue
        if rng.choice([True, False]):
            clues.append(f"{label} is number {i + 1} from the left")
        else:
            clues.append(f"{label} is number {len(labels) - i} from the right")
    rng.shuffle(clues)
    q = (f"The signs {', '.join(sorted(labels))} stand in one row. {'. '.join(clues)}. "
         f"Which sign occupies position {index + 1} counting from the left?")
    return q, labels[index], _LETTER


def _merge_queues(rng):
    letters = rng.sample(ascii_uppercase, rng.randint(5, 10))
    cut = rng.randint(2, len(letters) - 2)
    a, b = letters[:cut], letters[cut:]
    first = rng.choice(["left", "right"])
    q = (f"Left queue, front first: {','.join(a)}. Right queue, front first: {','.join(b)}. "
         f"Take one item at a time from the front, alternating queues starting on the {first}. "
         "When one empties, take all remaining items in queue order. What is the output?")
    queues = (a, b) if first == "left" else (b, a)
    result = "".join(queue[i] for i in range(max(len(a), len(b))) for queue in queues if i < len(queue))
    return q, result, _ORDER


def _score_tiebreak(rng):
    labels = rng.sample(ascii_uppercase, rng.randint(4, 7))
    scores = [rng.randint(1, 12) for _ in labels]
    scores[-1] = scores[0]
    rng.shuffle(scores)
    direction = rng.choice(["highest", "lowest"])
    entries = ", ".join(f"{k}={v}" for k, v in zip(labels, scores))
    q = (f"Points earned: {entries}. Rank every entry with the {direction} score first. "
         "Break ties in alphabetical order.")
    sign = 1 if direction == "lowest" else -1
    return q, "".join(k for _, k in sorted((sign * s, k) for s, k in zip(scores, labels))), _ORDER


def _weighted_packs(rng):
    a, b = rng.sample(range(2, 17), 2)
    x, y = rng.sample(range(3, 25), 2)
    q = (f"A store receives {a} cartons with {x} pens each and {b} boxes with {y} pens each. "
         "How many pens arrive altogether?")
    return q, a * x + b * y, _NUMBER


def _circular_seat(rng):
    seats = rng.sample(ascii_uppercase, rng.randint(5, 9))
    start = rng.randrange(len(seats))
    offset = rng.randint(2, len(seats) - 1)
    direction = rng.choice(["clockwise", "counterclockwise"])
    q = (f"Seats run clockwise around a circle in this order: {', '.join(seats)}. "
         f"From {seats[start]}, move {offset} seats {direction}. Which seat do you reach?")
    step = offset if direction == "clockwise" else -offset
    return q, seats[(start + step) % len(seats)], _LETTER


_TRAIN = (_fork_join, _critical_slack, _worker_partition, _legal_orders,
          _precedence_chain, _rank_query, _merge_queues, _score_tiebreak)
_VALID = (_weighted_packs, _circular_seat)


def rows(split):
    """Generate a fresh list with equal representation of each family."""
    if split not in ("train", "valid"):
        raise ValueError("Choose train or valid.")
    train = split == "train"
    rng = Random(29500 if train else 29501)
    result = []
    for _ in range(256 if train else 32):
        for generator in (_TRAIN if train else _VALID):
            q, answer, endings = generator(rng)
            result.append({"family": generator.__name__.lstrip("_"),
                           "prompt": f"{q} {rng.choice(endings)}", "answer": str(answer)})
    return result
