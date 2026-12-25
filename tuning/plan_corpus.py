"""Generate Axiom Reason examples with compact plans as the assistant targets."""

from random import Random
from string import ascii_uppercase


def _minutes(n):
    return f"{n} minute" if n == 1 else f"{n} minutes"


def _clock(rng, valid, index):
    start = f"{rng.randrange(24):02}:{rng.randrange(60):02}"
    offsets = [rng.choice((-1, 1)) * rng.randint(1, 99) for _ in range(1 + index % 2)]
    if valid:
        changes = [f"shift {_minutes(abs(n))} {'later' if n > 0 else 'earlier'}" for n in offsets]
        template = "The original slot is {start}. Please {changes}. Give just the revised slot in HH:MM."
    else:
        changes = [f"{'add' if n > 0 else 'subtract'} {_minutes(abs(n))}" for n in offsets]
        template = rng.choice((
            "Start at {start} and {changes}. Reply only with the time in HH:MM.",
            "My watch shows {start}. I need to {changes}. What will it show? HH:MM only.",
            "From {start}, {changes}. Return only the resulting HH:MM.",
            "Adjust a departure time of {start}. First {changes}. Write just the new time as HH:MM.",
        ))
    prompt = template.format(start=start, changes=", then ".join(changes))
    return prompt, " ".join(["clock", start, *(f"{n:+d}" for n in offsets)])


def _join(rng, valid, index):
    times = [rng.randint(1, 99) for _ in range(4 + index % 2)]
    setup, *branches, final = map(_minutes, times)
    durations = " and ".join([", ".join(branches[:-1]), branches[-1]])
    if valid:
        template = ("A lab spends {setup} calibrating equipment. Tests lasting {jobs} begin together "
                    "right afterward. As soon as all finish, recording takes {final}. "
                    "How many minutes elapse overall? Output only an integer.")
    else:
        template = rng.choice((
            "Setup takes {setup}. Then run tasks of {jobs} in parallel. Once all finish, "
            "cleanup takes {final}. How many minutes in total? Reply with the integer only.",
            "A build starts with {setup} of preparation. Next, checks taking {jobs} start together. "
            "Packaging takes {final} after all checks pass. Return only the total elapsed minutes as an integer.",
            "Allow {setup} for loading, then start parallel jobs lasting {jobs}. Finish with {final} "
            "of unloading once every job ends. Give just the elapsed time in whole minutes.",
            "I spend {setup} preparing files, then launch simultaneous exports that take {jobs}. "
            "I need {final} to archive everything after the last export ends. Total minutes? Integer only.",
        ))
    return template.format(setup=setup, jobs=durations, final=final), "join " + " ".join(map(str, times))


def _sort(rng, valid, index):
    high = index % 2
    count = rng.randint(4, 6)
    labels = rng.sample(ascii_uppercase, count)
    scores = rng.sample(range(1, 100), count)
    if valid:
        item, template = ("{label} earned {score}",
                          "The judge reported {items}. List the entrants by points, {direction}. "
                          "Respond only with their uppercase letters joined without spaces.")
        direction = "largest first" if high else "smallest first"
    else:
        item, template = rng.choice((
            ("{label}={score}", "Scores are {items}. Rank the labels {direction}."),
            ("{label} has {score}", "Each card has a value. {items}. Arrange cards by value {direction}."),
            ("{label} scored {score}", "In a contest, {items}. List the players by score {direction}."),
            ("{label} ({score})", "Given labels and points {items}, sort by points {direction}."),
        ))
        direction = rng.choice(("from highest to lowest", "in descending order")) if high else rng.choice(
            ("from lowest to highest", "in ascending order"))
        template += " Return only the uppercase letters without spaces."
    items = ", ".join(item.format(label=k, score=v) for k, v in zip(labels, scores))
    plan = ["high" if high else "low", *(f"{k}{v}" for k, v in zip(labels, scores))]
    return template.format(items=items, direction=direction), " ".join(plan)


def _order(rng, valid, index):
    labels = rng.sample(ascii_uppercase, 4 + index % 3)
    pairs = [a + b for a, b in zip(labels, labels[1:])]
    rng.shuffle(pairs)
    # Always exercise both directions, including on the shortest chains.
    reverse = [False, True] + [rng.choice((True, False)) for _ in pairs[2:]]
    rng.shuffle(reverse)
    if valid:
        template = ("Recover the parade lineup. {facts} Give the marching order from front to back "
                    "using only concatenated uppercase letters.")
        verbs = ("marches ahead of", "marches behind")
    else:
        template, verbs = rng.choice((
            ("Arrange the tiles from left to right. {facts}", ("is left of", "is right of")),
            ("Find the order of the runners from first to last. {facts}", ("finished before", "finished after")),
            ("Which sequence satisfies all the clues? {facts}", ("comes before", "comes after")),
            ("Reconstruct the queue from front to back. {facts}", ("stands ahead of", "stands behind")),
        ))
        template += " Reply only with the uppercase letters in order, without spaces."
    facts = []
    for (a, b), flip in zip(pairs, reverse):
        facts.append(f"{b} {verbs[1]} {a}." if flip else f"{a} {verbs[0]} {b}.")
    return template.format(facts=" ".join(facts)), "order " + " ".join(pairs)


def rows(split):
    """Return a fresh, balanced split in deterministic mixed order."""
    if split not in ("train", "valid"):
        raise ValueError("Expected train or valid.")
    valid = split == "valid"
    rng = Random(29601 if valid else 29600)
    examples = []
    for name, generate in (("clock", _clock), ("join", _join), ("sort", _sort), ("order", _order)):
        for index in range(16 if valid else 512):
            prompt, answer = generate(rng, valid, index)
            examples.append(dict(prompt=prompt, answer=answer, family=f"{split}_{name}"))
    rng.shuffle(examples)
    return examples
