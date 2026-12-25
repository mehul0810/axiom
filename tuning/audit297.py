"""Frozen, deterministic evaluation questions for audit 297."""

from random import Random

_LABELS = "BCDEFGHJKLMNPQRSTUVWXYZ"


def _clock(i, rng):
    start = rng.randrange(1440)
    if i % 5 == 0:
        start = 1439 - i % 7 if i % 2 == 0 else i % 7
    time = f"{start // 60:02d}:{start % 60:02d}"
    opening = (
        f"The station clock reads {time}.",
        f"Start at {time}.",
        f"The appointment is set for {time}.",
        f"The timer display shows {time}.",
        f"The scheduled arrival is {time}.",
    )[i % 5]
    steps = []
    end = start
    for j in range(1 + (i // 2) % 2):
        forward = (i + j * (i // 4 % 2)) % 2 == 0
        delta = rng.randint(10 if j == 0 and i % 5 == 0 else 2, 99)
        end += delta if forward else -delta
        motion = "forward" if forward else "back"
        steps.append((
            f"Shift the time {motion} by {delta} minutes.",
            f"Move it {delta} minutes {motion}.",
            f"Advance by {delta} minutes." if forward else f"Go back {delta} minutes.",
            f"Add {delta} minutes." if forward else f"Subtract {delta} minutes.",
        )[(i + j) % 4])
    prompt = " ".join([opening, *steps, "What time results? Reply with only HH:MM."])
    return prompt, f"{end // 60 % 24:02d}:{end % 60:02d}"


def _parallel(i, rng):
    setup, wrap, *durations = rng.sample(range(2, 100), 4 + i % 2)
    while setup + wrap + max(durations) > 99:
        setup, wrap, *durations = rng.sample(range(2, 100), 4 + i % 2)
    opening = (
        f"Setup takes {setup} minutes.",
        f"Allow {setup} minutes for preparation.",
        f"The crew spends {setup} minutes setting up.",
        f"First spend {setup} minutes on setup.",
    )[i % 4]
    launch = (
        "Then these jobs start together",
        "Immediately afterward, these tasks run in parallel from the same start time",
        "Next, the crew starts these jobs simultaneously",
        "As soon as setup ends, all these tasks begin together",
        "Then the following jobs begin at the same time",
    )[i % 5]
    tasks = ", ".join(f"{name} takes {d} minutes" for name, d in
                      zip(rng.sample(("printing", "cutting", "sorting", "packing", "labeling"), len(durations)), durations))
    ending = (
        f"Once all finish, cleanup takes {wrap} minutes.",
        f"After the last job ends, allow {wrap} minutes for wrap-up.",
        f"When everything finishes, spend {wrap} minutes cleaning up.",
    )[i % 3]
    prompt = (f"{opening} {launch}: {tasks}. {ending} "
              "How many minutes elapse in total? Reply with only the integer.")
    return prompt, str(setup + max(durations) + wrap)


def _scores(i, rng):
    names = rng.sample(_LABELS, 4 + i % 3)
    scores = dict(zip(names, rng.sample(range(1, 100), len(names))))
    stem = ("Scores", "Final marks", "Round results", "Points awarded", "Team scores")[i % 5]
    fmt = ("{} scored {}", "{} = {}", "{} earned {} points", "{}: {}")[(i // 2) % 4]
    results = ", ".join(fmt.format(k, v) for k, v in scores.items())
    direction = "highest to lowest" if i % 2 else "lowest to highest"
    request = ("Rank the labels", "Sort the labels", "List the labels")[i % 3]
    prompt = (f"{stem}: {results}. {request} by score from {direction}. "
              "Reply with only the concatenated labels.")
    return prompt, "".join(sorted(scores, key=scores.get, reverse=bool(i % 2)))


def _precedence(i, rng):
    names = rng.sample(_LABELS, 4 + i % 3)
    pairs = list(zip(names, names[1:]))
    shuffled = pairs.copy()
    while shuffled == pairs or shuffled == pairs[::-1]:
        rng.shuffle(shuffled)
    clues = []
    for j, (left, right) in enumerate(shuffled):
        verb = ("comes", "appears", "goes", "is")[(i + j) % 4]
        clues.append(f"{left} {verb} before {right}." if (i + j) % 2
                     else f"{right} {verb} after {left}.")
    request = (
        "What is the order from first to last?",
        "List the labels in order from earliest to latest.",
        "Arrange the labels from first to last.",
        "Which sequence puts the earliest label first and the latest last?",
        "Give the complete order from first to last.",
    )[i % 5]
    return " ".join([*clues, request, "Reply with only the concatenated labels."]), "".join(names)


def rows():
    rng = Random(297)
    result = []
    for make in (_clock, _parallel, _scores, _precedence):
        for i in range(50):
            prompt, answer = make(i, rng)
            result.append(dict(prompt=prompt, answer=answer, family="audit" + make.__name__))
    return result
