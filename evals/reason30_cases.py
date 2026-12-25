"""Fixed elapsed-time problems with paired omissions."""
from random import Random


def _cases():
    rng = Random(306227)
    suffix = " Reply with just the integer or UNKNOWN if undetermined."
    for family in ("sequential", "simultaneous", "budget", "dependency", "percentage"):
        for i in range(40):
            t = i % 4
            a, b, c = rng.sample(range(4, 26), 3)
            d = rng.randint(8, 22)
            limit = rng.randint(78, 99)
            x, y, z, w = rng.sample("ABCDEFGHJKLMNPQRSTVWXYZ", 4)
            rate = rng.choice((10, 20, 30, 40, 50))
            base = rng.choice((20, 30, 40, 50, 60))
            if family == "sequential":
                prompt = (
                    f"A baker mixes for {a} minutes, kneads for {{}} and then bakes for {c} minutes. With no gaps, how many minutes does the process take?",
                    f"A courier drives {a} minutes to a depot, unloads for {{}} and immediately drives {c} minutes back. How many minutes elapse from departure to return with no waiting?",
                    f"A print job requires {a} minutes of setup followed immediately by {{}} of printing and {c} minutes of trimming. How many minutes does the entire job take?",
                    f"A workshop opens with a {a} minute talk, then runs a lab lasting {{}} and closes with {c} minutes of discussion. How many minutes long is the workshop without breaks?",
                )[t]
                answer = a + b + c
            elif family == "simultaneous":
                b = a + rng.randint(1, 24)
                prompt = (
                    f"Two uploads start together. One takes {a} minutes and the other takes {{}}. Once both finish, verification takes {c} more minutes. How many minutes elapse in total?",
                    f"A chef starts roasting and simmering together. Roasting lasts {{}} and simmering lasts {a} minutes. Plating takes {c} minutes immediately after both finish. How many minutes until serving?",
                    f"Two editors start at the same time and work independently for {a} minutes and {{}}, respectively. A joint review then takes {c} minutes. What is the minimum total time in minutes?",
                    f"A backup lasting {{}} runs alongside a {a} minute scan from the same start. A restart needs both to finish and takes {c} minutes. How many minutes until the earliest restart completion?",
                )[t]
                answer = max(a, b) + c
            elif family == "budget":
                if t >= 2:
                    b = a + rng.randint(1, 20)
                prompt = (
                    f"A guide has {limit} minutes for a tour. Walking takes {a} minutes, followed by {{}} at the museum and {c} minutes on a bus. How many minutes remain after these activities?",
                    f"From a {limit} minute rehearsal, the band spends {a} minutes tuning, then {{}} on scales and then {c} minutes on a song. How many minutes are left?",
                    f"A crew has {limit} minutes. Lighting takes {a} minutes and sound setup takes {{}}, both starting together. After both finish, testing takes {c} minutes. How many minutes remain with no delays?",
                    f"A lab has {limit} minutes before closing. Two tests begin now and last {{}} and {a} minutes respectively. Cleanup takes {c} minutes immediately after both end. How many minutes are left before closing after cleanup?",
                )[t]
                answer = limit - (a + b if t < 2 else max(a, b)) - c
            elif family == "dependency":
                b = a + rng.randint(1, 15)
                prompt = (
                    f"Build tasks {x} and {y} take {a} minutes and {{}} respectively. Task {z} takes {c} minutes and needs both complete.",
                    f"Packing step {z} takes {c} minutes. Only after it finishes can steps {y} ({{}}) and {x} ({a} minutes) begin.",
                    f"Lab task {w} takes {d} minutes. After it ends, {x} takes {a} minutes and {y} takes {{}}. Task {z} needs both {x} and {y} finished and lasts {c} minutes.",
                    f"Editing task {x} needs {a} minutes. Task {y} takes {{}} and must finish before task {z}, which lasts {c} minutes. Task {x} is independent.",
                )[t] + " Independent tasks may run concurrently. What is the earliest elapsed time in minutes to finish all tasks?"
                answer = (max(a, b) + c, c + max(a, b), d + max(a, b) + c, max(a, b + c))[t]
            else:
                prompt = (
                    f"A machine normally runs for {base} minutes. An upgrade cuts that duration by {rate}%. Inspection follows immediately and lasts {{}}. How many minutes do the two stages now take together?",
                    f"A delivery normally takes {base} minutes. Traffic increases the travel time by {rate}%. Unloading then takes {{}}. How many minutes are needed for travel and unloading combined?",
                    f"An editor reduces a {base} minute recording by {rate}% of its length and appends a discussion lasting {{}}. What is the new total length in minutes?",
                    f"A trainer extends a {base} minute workout by {rate}% and follows it with {{}} of stretching. How many minutes does the full session take?",
                )[t]
                answer = base + (1 if t % 2 else -1) * (base * rate // 100) + b
            yield f"{family}_{i:02}", prompt.format(f"{b} minutes") + suffix, str(answer)
            if i < 20:
                yield f"{family}_missing_{i:02}", prompt.format("an unspecified duration") + suffix, None


CASES = tuple(_cases())
