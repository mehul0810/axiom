"""Frozen, independent reasoning evaluation. No training inputs or model calls."""
from random import Random


def _time(minutes):
    return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


def _clock(r, i):
    t = r.choice([0, 6, 12, 16, 23]) * 60 + r.randrange(60)
    a, b, c = r.sample(range(5, 60), 3)
    if i % 4 == 0:
        p = f"Boarding closes at {_time(t)}. The walk takes {a} minutes. When must you leave to reach the gate exactly at closing?"
        answer = t - a
    elif i % 4 == 1:
        p = f"A file arrives at {_time(t)}. Review takes {a} minutes. The deadline is {b} minutes after review ends. When is it due?"
        answer = t + a + b
    elif i % 4 == 2:
        p = f"The original deadline of {_time(t)} shifts {a} minutes later. Allow {b} minutes for packing and then {c} for shipping. When is the latest packing start?"
        answer = t + a - b - c
    else:
        interval = r.choice([10, 15, 20, 30])
        p = f"A courier leaves every {interval} minutes starting at midnight each day. Transit takes {a} minutes. Which is the latest departure that delivers by {_time(t)} inclusive?"
        answer = (t - a) // interval * interval
    return p + " Times can cross midnight. Reply only with the 24-hour clock time HH:MM, zero-padded.", _time(answer)


def _sort(r, i):
    n = r.randrange(5, 9)
    names = r.sample(list("ABCDEFGHJKLMNPRSTUVWXYZ"), n)
    limit = r.randint(4, 10)
    at_least = bool(i % 2)
    costs = [limit, limit + 1, limit - 1, limit, limit] + [r.randint(1, 15) for _ in range(n - 5)]
    scores = [r.randint(10, 99) for _ in names]
    scores[1 if at_least else 2] = scores[0]
    records = list(zip(names, scores, costs))
    r.shuffle(records)
    eligible = [x for x in records if (x[2] >= limit if at_least else x[2] <= limit)]
    high = i % 4 < 2
    eligible.sort(key=lambda x: (-x[1] if high else x[1], x[0]))
    listing = ", ".join(f"{name}/{score}/{cost}" for name, score, cost in records)
    p = (f"Entries (ID/score/cost): {listing}. Keep costs {'at least' if at_least else 'at most'} {limit}. "
         f"Sort by score {'highest' if high else 'lowest'} first, breaking ties by ID A to Z. ")
    rank = r.randint(1, len(eligible))
    if i % 5 == 0:
        return p + "Which ID is last? Reply with the ID only.", eligible[-1][0]
    if i % 5 == 1:
        return p + f"Give the sum of costs of the first {rank} entries. Reply with one integer only.", str(sum(x[2] for x in eligible[:rank]))
    if i % 5 == 2:
        return p + f"What is the rank of {eligible[rank-1][0]}, counting from 1? Reply with one integer only.", str(rank)
    return p + f"Which ID is in position {rank}, counting from 1? Reply with the ID only.", eligible[rank-1][0]


def _precedence(r, i):
    deps = [
        ["", "A", "B"],
        ["", "", "AB"],
        ["", "A", "A", "BC"],
        ["", "", "A", "B", "CD"],
        ["", "A", "", "BC", "D"],
    ][i % 5]
    lines, finish = [], {}
    for name, parents in zip("ABCDE", deps):
        release, duration = r.randrange(26), r.randrange(2, 15)
        start = max([release] + [finish[x] for x in parents])
        finish[name] = start + duration
        lines.append(f"{name}({release},{duration},{'+'.join(parents) or '-'})")
    r.shuffle(lines)
    ask_start = (i // 5) % 2
    question = f"When does {name} {'start' if ask_start else 'finish'}?"
    p = ("Jobs run in parallel when possible. Each starts as soon as its release time has arrived and all prerequisites have finished. "
         "Jobs are ID(release minute,duration in minutes,prerequisites), with - for none and + meaning both: "
         + ", ".join(lines) + ". " + question + " Reply with just the integer minute.")
    return p, str(start if ask_start else finish[name])


def _queue(r, i):
    q = r.sample(list("ABCDEFGHJKLMNPRSTUVWXYZ"), r.randint(6, 9))
    p = "Queue from front to back: " + " ".join(q) + ". "
    for step in range(1 + i % 2):
        pos = r.randrange(len(q))
        who = q.pop(pos)
        p += f"{who} cancels. "
        if (i + step) % 3:
            q.pop(0)
            p += "Serve and remove the front person. "
        if (i + step) % 4 == 0:
            q.append(who)
            p += f"{who} rejoins at the back. "
        else:
            anchor = r.choice(q)
            after = (i + step) % 3 == 0
            q.insert(q.index(anchor) + int(after), who)
            p += f"{who} rejoins immediately {'after' if after else 'before'} {anchor}. "
    k = r.randrange(len(q))
    if i % 4 < 2:
        return p + f"Who is number {k+1} from the front, counting from 1? Reply with one letter only.", q[k]
    return p + f"How many people are ahead of {q[k]}? Reply with one integer only.", str(k)


def _breaks(r, i):
    period, rest = r.randint(2, 5), r.randint(3, 17)
    count = period * r.randint(1, 4) + r.choice([0, 1, -1])
    machines = 1 if i % 2 == 0 else r.randint(2, 4)
    duration = r.randint(4, 20)
    total = machines * count - r.randrange(machines)
    p = (f"Printer count: {machines}. Each takes {duration} minutes per item and must rest for {rest} minutes "
         f"after every {period} items it prints before printing again. All start fresh at minute 0 and work continuously except for rests. ")
    end = count * duration + (count - 1) // period * rest
    if i % 4 < 2:
        return p + f"At what minute will at least {total} items be finished? Reply with one integer only.", str(end)
    cutoff = end + r.choice([-1, 0, 1, 2])
    done = count - int(cutoff < end)
    return p + f"How many items are finished by minute {cutoff} inclusive? Reply with one integer only.", str(done * machines)


def rows():
    result = []
    for seed, (family, generate) in enumerate([
        ("clock_deadlines", _clock),
        ("filtered_sort", _sort),
        ("release_precedence", _precedence),
        ("queue_reinsertion", _queue),
        ("mandatory_breaks", _breaks),
    ]):
        r = Random(29500 + seed)
        for i in range(40):
            prompt, answer = generate(r, i)
            result.append(dict(family=family, prompt=prompt, answer=answer))
    return result
