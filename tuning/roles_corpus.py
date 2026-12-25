"""Original Axiom Reason questions with operator-only assistant targets."""

from random import Random
from string import ascii_uppercase


# Clock entries give the starting point, then ways to move later and earlier.
_CLOCK = (
    ("The train is due at {}.", "delay it by {}", "advance it by {}"),
    ("The concert was set for {}.", "move it {} later", "move it {} earlier"),
    ("The display reads {}.", "add {}", "subtract {}"),
    ("The game starts at {}.", "delay kickoff by {}", "bring kickoff forward by {}"),
    ("Our arrival estimate is {}.", "increase it by {}", "decrease it by {}"),
    ("The museum opens at {}.", "postpone opening by {}", "open {} sooner"),
    ("The next broadcast is at {}.", "shift it later by {}", "shift it earlier by {}"),
    ("The station clock shows {}.", "move the hands forward by {}", "move the hands back by {}"),
)
_CLOCK_VALID = (
    ("The flight is booked for {}.", "reschedule it {} later", "reschedule it {} earlier"),
    ("The alarm is set to {}.", "let it ring {} later", "let it ring {} earlier"),
)

_PARALLEL = (
    "Spend {} mixing dough. Bake the batches together for {} respectively. After the last batch, allow {} for packing.",
    "Scanning begins with {} of alignment. Scans of {} start simultaneously. Filing takes {} once all scans end.",
    "The printer warms up for {}. Independent heads work in parallel for {}. After all heads stop, cooling lasts {}.",
    "Loading takes {}. Trucks then depart together on trips of {}. Unloading takes {} after the last truck arrives.",
    "Begin with {} of sound checks. Record tracks of {} starting together. Once every track ends, mixing takes {}.",
    "The server boots in {}, runs parallel queries lasting {}, then spends {} merging all results.",
    "After {} of preparation, experiments run concurrently for {}. The final report takes {} after all finish.",
    "Budget {} for a briefing. Teams then start together and work for {}. Debriefing lasts {} after everyone returns.",
)
_PARALLEL_VALID = (
    "Spend {} mounting cameras. Start all exposures at once for {} respectively. When the longest ends, dismantling takes {}.",
    "After {} of setup, simultaneous simulations take {}. As soon as all are done, validation requires {}.",
)

# Each sort entry supplies the label/score format and both possible ranking directions.
_SORT = (
    ("Quiz totals", "{} scored {}", "highest score first", "lowest score first"),
    ("Cards and values", "{}={}", "in descending order", "in ascending order"),
    ("Race distances in meters", "{} ran {}", "longest to shortest", "shortest to longest"),
    ("Auction bids", "{} bid {}", "from largest to smallest", "from smallest to largest"),
    ("Team points", "{} has {}", "most points first", "fewest points first"),
    ("Package weights in grams", "{} weighs {}", "heaviest first", "lightest first"),
    ("Poll results in votes", "{} got {}", "from most votes to fewest", "from fewest votes to most"),
    ("Tree heights in meters", "{} measures {}", "tallest first", "shortest first"),
)
_SORT_VALID = (
    ("Shelf prices", "{} costs {}", "most expensive first", "least expensive first"),
    ("Test marks", "{} received {}", "from best mark to worst", "from worst mark to best"),
)

_ORDER = (
    ("Line up the books from left to right.", "sits left of", "sits right of"),
    ("Reconstruct the finish order from first to last.", "beat", "lost to"),
    ("List the talks in chronological order.", "was before", "was after"),
    ("Read the stack from top to bottom.", "lies above", "lies below"),
    ("Find the train cars from front to rear.", "is ahead of", "is behind"),
    ("Put the steps in execution order.", "must precede", "must follow"),
    ("Give the arrivals from earliest to latest.", "arrived earlier than", "arrived later than"),
    ("Trace the route from start to finish.", "comes before", "comes after"),
)
_ORDER_VALID = (
    ("Report the publication sequence from oldest to newest.", "predates", "postdates"),
    ("Name the runners in order from leader to last.", "runs in front of", "runs behind"),
)

_LETTERS = " Return only the uppercase labels joined without spaces."


def _duration(n):
    return f"{n} minute" if n == 1 else f"{n} minutes"


def _clock(rng, style, index):
    intro, plus, minus = style
    start = f"{rng.randrange(24):02}:{rng.randrange(60):02}"
    signs = [rng.choice((True, False)) for _ in range(1 + index % 2)]
    actions = [(plus if sign else minus).format(_duration(rng.randint(1, 99))) for sign in signs]
    prompt = intro.format(start) + " Please " + ", then ".join(actions) + ". Give only the new time as HH:MM."
    return prompt, "clock " + " ".join("add" if sign else "subtract" for sign in signs)


def _parallel(rng, style, index):
    setup, *jobs, finish = [_duration(rng.randint(1, 99)) for _ in range(4 + index % 2)]
    tasks = ", ".join(jobs[:-1]) + " and " + jobs[-1]
    prompt = style.format(setup, tasks, finish)
    return prompt + " What is the total elapsed time in minutes? Reply only with an integer.", "parallel"


def _sort(rng, style, index):
    title, item, high, low = style
    labels = rng.sample(ascii_uppercase, rng.randint(4, 6))
    scores = rng.sample(range(1, 100), len(labels))
    entries = ", ".join(item.format(label, score) for label, score in zip(labels, scores))
    direction, target = (high, "highest") if index % 2 else (low, "lowest")
    return f"{title}: {entries}. Rank the labels {direction}." + _LETTERS, target


def _order(rng, style, index):
    instruction, before, after = style
    labels = rng.sample(ascii_uppercase, rng.randint(4, 6))
    edges = list(zip(labels, labels[1:]))
    rng.shuffle(edges)
    directions = [rng.choice((True, False)) for _ in edges]
    if index % 8 < 2:
        directions = [index % 8 == 0] * len(edges)
    clauses = []
    for (left, right), forward in zip(edges, directions):
        clauses.append(f"{left} {before} {right}." if forward else f"{right} {after} {left}.")
    prompt = " ".join([instruction, *clauses]) + _LETTERS
    return prompt, "order " + " ".join("before" if forward else "after" for forward in directions)


def rows(split):
    """Mix domains and balance the target variants independently of the wording."""
    if split not in ("train", "valid"):
        raise ValueError("Expected train or valid.")
    valid = split == "valid"
    rng = Random(29701 if valid else 29700)
    result = []
    for name, generate, training, validation in (
        ("clock", _clock, _CLOCK, _CLOCK_VALID),
        ("parallel", _parallel, _PARALLEL, _PARALLEL_VALID),
        ("sort", _sort, _SORT, _SORT_VALID),
        ("order", _order, _ORDER, _ORDER_VALID),
    ):
        styles = validation if valid else training
        for style in styles:
            for i in range((16 if valid else 512) // len(styles)):
                prompt, answer = generate(rng, style, i)
                result.append(dict(family=f"roles_{split}_{name}", prompt=prompt, answer=answer))
    rng.shuffle(result)
    return result
