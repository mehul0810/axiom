"""Deterministic transfer questions with short exact answers."""

from random import Random
from string import ascii_uppercase


def _clock(rng, i):
    sign = (1, -1)[i % 2]
    offsets = [rng.randint(1, 99) for _ in range(1 + (i // 2) % 2)]
    distance = rng.randint(1, sum(offsets))
    start = 1440 - distance if sign > 0 else distance - 1
    end = (start + sign * sum(offsets)) % 1440
    clock = f"{start // 60:02}:{start % 60:02}"
    step = "forward" if sign > 0 else "back"
    op = "plus" if sign > 0 else "minus"
    moves = ", then ".join(f"{step} {n} min" for n in offsets)
    terms = " ".join(f"{op} {n} min" for n in offsets)
    prompt = (
        f"Start at {clock}. Move {moves}. What time is it?",
        f"What time is {clock} {terms}?",
        f"A watch reads {clock}. Adjust it {moves}. What does it show?",
        f"Find the clock reading for {clock} {terms}.",
        f"The original alarm is set for {clock}. Shift it {moves}. When will it ring?",
    )[i % 5]
    return prompt + " Reply with HH:MM only.", f"{end // 60:02}:{end % 60:02}"


def _parallel(rng, i):
    setup, wrap = rng.randint(1, 23), rng.randint(1, 22)
    durations = rng.sample(range(1, 55), 2 + i % 2)
    jobs = " and ".join(f"{n} min" for n in durations)
    prompt = (
        f"After {setup} min of setup, independent jobs start together. They take {jobs}. Once all finish, cleanup takes {wrap} min.",
        f"Preparation takes {setup} min. Then machines start at the same time and run for {jobs}. Packing takes {wrap} min after the last machine stops.",
        f"A build starts with {setup} min of configuration. Tests then run in parallel from the same start for {jobs}. After all tests finish, reporting takes {wrap} min.",
        f"Allow {setup} min to get ready. Next, tasks lasting {jobs} begin simultaneously. When every task is done, allow {wrap} min to close up.",
        f"Loading takes {setup} min. Workers then begin together and need {jobs} respectively. When everyone finishes, the final check takes {wrap} min.",
    )[i % 5]
    return prompt + " How many minutes elapse in total? Answer with the integer only.", str(setup + max(durations) + wrap)


def _scores(rng, i):
    labels = rng.sample(ascii_uppercase, 4 + i % 3)
    scores = rng.sample(range(1, 100), len(labels))
    pairs = list(zip(labels, scores))
    table = ", ".join(f"{label}={points}" for label, points in pairs)
    direction = "highest" if i % 2 else "lowest"
    task = (
        "Rank the labels by score",
        "Sort the players by points",
        "Order the entries by score",
        "Arrange the teams by points",
        "List the contestants by score",
    )[i % 5]
    order = sorted(pairs, key=lambda pair: pair[1], reverse=bool(i % 2))
    return f"{task}, {direction} first. {table}. Return only the labels joined without spaces.", "".join(label for label, _ in order)


def _precedence(rng, i):
    sequence = rng.sample(ascii_uppercase, 4 + i % 3)
    edges = list(zip(sequence, sequence[1:]))
    original = edges.copy()
    rng.shuffle(edges)
    if edges in (original, original[::-1]):
        edges[0], edges[1] = edges[1], edges[0]
    intro, verb = (
        ("Find the queue order from front to back.", "comes"),
        ("Determine the order of arrival from earliest to latest.", "arrives"),
        ("Reconstruct the schedule from first to last.", "runs"),
        ("List the finishers from first to last.", "finishes"),
        ("Find the speaking order from first to last.", "speaks"),
    )[i % 5]
    flips = [True, False] + [rng.choice((True, False)) for _ in edges[2:]]
    rng.shuffle(flips)
    hints = " ".join(
        f"{b} {verb} after {a}." if flip else f"{a} {verb} before {b}."
        for (a, b), flip in zip(edges, flips)
    )
    return f"{intro} {hints} Give only the labels joined without spaces.", "".join(sequence)


def rows():
    rng = Random(296)
    result = []
    for family, make in (
        ("transfer_clock", _clock),
        ("transfer_parallel", _parallel),
        ("transfer_scores", _scores),
        ("transfer_precedence", _precedence),
    ):
        for i in range(50):
            prompt, answer = make(rng, i)
            result.append(dict(prompt=prompt, answer=answer, family=family))
    return result
