"""Frozen English transfer problems. No model or training data dependencies."""

from random import Random


def _clock(rng, index):
    setting, advance, rewind, question = (
        ("The ferry board shows {}.", "Move the departure forward by {} minutes to a later time.",
         "Move the departure back by {} minutes to an earlier time.", "When does the ferry leave now?"),
        ("The watch reads {}.", "Turn the hands ahead {} minutes.",
         "Turn the hands back {} minutes.", "What does the watch read now?"),
        ("The delivery slot starts at {}.", "Shift the start {} minutes later.",
         "Shift the start {} minutes earlier.", "When does the revised slot start?"),
        ("The studio display reads {}.", "Add {} minutes to the display.",
         "Subtract {} minutes from the display.", "What time appears?"),
        ("The original alarm is set for {}.", "Delay the alarm by {} minutes.",
         "Set the alarm {} minutes earlier.", "When will it ring?"),
    )[index % 5]
    count = 1 + index % 2
    sign = 1 if index % 4 < 2 else -1
    offsets = [sign * rng.randint(2, 99)]
    if count == 2:
        offsets.append(rng.choice((-1, 1)) * rng.randint(2, 99))
    start = rng.randrange(1440)
    if index % 3 == 0:
        start = (-sign * rng.randrange(1, abs(offsets[0]))) % 1440

    def display(minutes):
        hours, remainder = divmod(minutes % 1440, 60)
        return f"{hours:02d}:{remainder:02d}"

    instructions = [(advance if n > 0 else rewind).format(abs(n)) for n in offsets]
    prompt = " ".join([setting.format(display(start)), *instructions, question,
                       "Reply only with HH:MM."])
    return prompt, display(start + sum(offsets))


def _parallel(rng, index):
    intro, middle, ending, question = (
        ("Allow {} minutes to prepare the kitchen.", "The ovens then start together and run for {} minutes.",
         "Once all ovens finish, cleaning takes {} minutes.", "How many minutes pass from preparation through cleaning?"),
        ("The crew spends {} minutes setting up.", "Separate crews then work simultaneously for {} minutes.",
         "After the last crew finishes, packing takes {} minutes.", "How long is the whole session in minutes?"),
        ("Indexing takes {} minutes.", "Next, independent searches launch together and take {} minutes.",
         "When every search is done, merging takes {} minutes.", "How many minutes does the process take?"),
        ("Spend {} minutes on a briefing.", "The teams then set off at the same time on routes lasting {} minutes.",
         "After everyone returns, allow {} minutes for discussion.", "How many minutes elapse overall?"),
        ("Loading the machines takes {} minutes.", "They then start in parallel with run times of {} minutes.",
         "Unloading begins when all stop and takes {} minutes.", "What is the total elapsed time in minutes?"),
    )[index % 5]
    setup, wrap, *jobs = rng.sample(range(2, 100), 4 + index % 2)
    times = ", ".join(map(str, jobs[:-1])) + " and " + str(jobs[-1])
    return " ".join([intro.format(setup), middle.format(times), ending.format(wrap),
                     question, "Give only the integer."]), str(setup + max(jobs) + wrap)


def _scores(rng, index, labels):
    intro, pattern, request = (
        ("The judges posted these scores", "{} earned {}", "Rank the entries"),
        ("Here are the final point totals", "{}: {}", "List the contestants"),
        ("The scoreboard shows", "{} with {}", "Sort the players"),
        ("The panel recorded these ratings", "{} scored {}", "Order the submissions"),
        ("The teams finished with these scores", "{} = {}", "Arrange the teams"),
    )[index % 5]
    scores = dict(zip(labels, rng.sample(range(1, 100), len(labels))))
    pairs = ", ".join(pattern.format(k, v) for k, v in scores.items())
    descending = index % 2 == 0
    direction = "highest score first" if descending else "lowest score first"
    prompt = f"{intro}: {pairs}. {request}, {direction}. Return only the uppercase labels joined without spaces."
    return prompt, "".join(sorted(labels, key=scores.get, reverse=descending))


def _precedence(rng, index, labels):
    intro, verb, question = (
        ("At the finish line", "finished", "List the finishers from first to last."),
        ("In the dispatch log", "departed", "Give the departure order from earliest to latest."),
        ("During rehearsal", "performed", "List the performers in order of appearance, first to last."),
        ("At the depot", "arrived", "Give the arrival order from first to last."),
        ("In the print queue", "printed", "Order the jobs from earliest to latest."),
    )[index % 5]
    links = list(zip(labels, labels[1:]))
    order = list(range(len(links)))
    while order == list(range(len(links))):
        rng.shuffle(order)
    reversed_links = rng.sample(order, rng.randrange(1, len(order)))
    clues = []
    for i in order:
        first, last = links[i]
        if i in reversed_links:
            clues.append(f"{last} {verb} after {first}")
        else:
            clues.append(f"{first} {verb} before {last}")
    prompt = intro + ", " + ". ".join(clues) + ". " + question
    return prompt + " Return only the uppercase labels joined without spaces.", "".join(labels)


def rows():
    result = []
    for seed, (family, make) in enumerate((
        ("fresh_clock", _clock), ("fresh_parallel", _parallel),
        ("fresh_scores", _scores), ("fresh_precedence", _precedence),
    ), start=297):
        rng = Random(seed)
        for index in range(50):
            args = [rng.sample("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 4 + index % 3)] if make in (_scores, _precedence) else []
            prompt, answer = make(rng, index, *args)
            result.append(dict(prompt=prompt, answer=answer, family=family))
    return result
