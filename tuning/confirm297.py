"""Frozen confirmation questions, generated without model access."""

from random import Random


def rows():
    rng = Random(297)
    result = []

    def add(group, question, answer):
        result.append(dict(prompt=question, answer=str(answer), family="confirm_" + group))

    for i in range(50):
        hour = [23, 0, rng.randrange(24), rng.randrange(24), rng.randrange(24)][i % 5]
        minute = rng.randrange(60)
        start = hour * 60 + minute
        time = f"{hour:02}:{minute:02}"
        intro = [
            f"The station clock reads {time}.",
            f"Set a digital watch to {time}.",
            f"The time on the wall clock is {time}.",
            f"Begin with the display at {time}.",
            f"Start the timer's clock at {time}.",
            f"The desk clock shows {time}.",
        ][i % 6]
        steps = []
        for j in range(1 + i % 2):
            sign = (1 if i % 5 == 0 else -1) if not j and i % 5 < 2 else rng.choice([-1, 1])
            amount = rng.randint(61 if not j and i % 5 < 2 else 2, 99)
            start += sign * amount
            direction = "forward" if sign > 0 else "backward"
            action = rng.choice(["Move it", "Shift the time", "Turn the clock", "Adjust it"])
            steps.append(f"{action} {direction} by {amount} minutes.")
        end = rng.choice(["What time does it show now?", "What is the final reading?",
                          "What time is displayed after these changes?"])
        add("clock", " ".join([intro, *steps, end, "Reply only with the time in HH:MM format using a twenty-four-hour clock."]),
            f"{start // 60 % 24:02}:{start % 60:02}")

    for i in range(50):
        setup, finish, *durations = rng.sample(range(2, 100), 4 + i % 2)
        phase = rng.choice(["Setup", "Preparation", "Initial staging", "The warmup", "Configuration"])
        closing = rng.choice(["cleanup", "final review", "packing", "shutdown", "the final check"])
        subject = rng.choice(["jobs", "tasks", "workshops", "checks", "processes"])
        times = " and ".join([", ".join(map(str, durations[:-1])), str(durations[-1])])
        launch = rng.choice(["Immediately afterward", "As soon as that ends", "Right after that"])
        wait = rng.choice(["As soon as all are done", "When the last one ends", "Immediately after all have finished"])
        question = rng.choice(["How many minutes elapse from start to finish?",
                               "What is the total elapsed time in minutes?",
                               "How many minutes does the entire sequence take?"])
        add("parallel", f"{phase} takes {setup} minutes. {launch}, the {subject} start together "
            f"and run in parallel for {times} minutes respectively. {wait}, {closing} takes "
            f"{finish} minutes. {question} Reply with the integer only.",
            setup + max(durations) + finish)

    for i in range(50):
        labels = rng.sample("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 4 + i % 3)
        values = rng.sample(range(1, 100), len(labels))
        scores = dict(zip(labels, values))
        verb = rng.choice(["scored", "earned", "received", "got"])
        listing = ", ".join(f"{label} {verb} {value}" for label, value in scores.items())
        direction = "highest to lowest" if i % 2 else "lowest to highest"
        title = rng.choice(["Contest results", "Final scores", "Round scores", "Tournament results"])
        request = rng.choice(["Rank the labels", "Arrange the contestants", "Order the labels"])
        add("scores", f"{title}: {listing}. {request} by score from {direction}. "
            "Return only the uppercase labels joined without spaces or punctuation.",
            "".join(sorted(labels, key=scores.get, reverse=bool(i % 2))))

    for i in range(50):
        labels = rng.sample("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 4 + i % 3)
        links = list(zip(labels, labels[1:]))
        shuffled = links.copy()
        while shuffled == links or shuffled == links[::-1]:
            rng.shuffle(shuffled)
        backward = rng.sample(shuffled, rng.randint(1, len(shuffled) - 1))
        statements = []
        for left, right in shuffled:
            verb = rng.choice(["comes", "appears", "goes", "is placed"])
            statements.append(f"{right} {verb} after {left}." if (left, right) in backward
                              else f"{left} {verb} before {right}.")
        intro = rng.choice(["Arrange these cards.", "Put the labels in order.", "Reconstruct the sequence.",
                            "Find the order of these tiles.", "Sort the lettered blocks."])
        add("precedence", " ".join([intro, *statements,
            "Reply only with the uppercase letters from first to last, joined without separators."]),
            "".join(labels))
    return result
