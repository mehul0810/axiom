"""Original, offline short-answer exercises. Validation holds out instances, not skills."""

from random import Random

_NAMES = "Ari Bea Cole Dara Eli Finn Gia Hugo Iris Jae Kira Leon Mai Noor Owen Pia".split()
_DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def _number(question, answer):
    return question + " Reply with only the integer.", str(answer)


def _round(i):
    """One instance of each of 22 families, using a private deterministic RNG."""
    rng = Random(8197 + i)
    a, b, c, d = rng.sample(_NAMES, 4)
    size = 6 + i
    stock = 17 + 3 * i
    need = [89, 64, 151, 98, 173, 85, 249, 130][i]
    yield _number(
        f"A studio needs {need} tiles and has {stock}. Tiles come in boxes of {size}. "
        "How many more boxes must it buy at minimum?", (need - stock + size - 1) // size)

    total = 9 + i
    four = [4, 7, 3, 6, 9, 5, 11, 8][i]
    legs = 2 * total + 2 * four
    yield _number(
        f"All {total} animals are hens or goats. Together they have {legs} legs. "
        "How many hens are there?", total - four)

    price = 40 + 20 * i
    discount = [15, 20, 25, 10, 30, 35, 40, 5][i]
    yield _number(
        f"A lamp marked ${price} is discounted by {discount}%. Delivery adds $7 after the discount. "
        "How many dollars do you pay in total?", price * (100 - discount) // 100 + 7)

    mean = 16 + i
    scores = [mean - 5, mean + 3, 17 + i % 3]
    yield _number(
        f"The mean of four scores is {mean}. Three are {scores[0]}, {scores[1]} and {scores[2]}. "
        "Find the fourth score.", 4 * mean - sum(scores))

    red, blue = [(2, 3), (3, 5), (4, 7), (5, 2), (7, 3), (3, 4), (2, 5), (5, 6)][i]
    units = 4 + i
    yield _number(
        f"There are {(red + blue) * units} beads, all red or blue. "
        f"The ratio of red to blue is {red}:{blue}. After {i + 2} blue beads break, "
        "how many intact blue beads remain?", blue * units - i - 2)

    factor = i % 4 + 2
    initial = 12 + i
    yield _number(
        f"I add {i + 3} to my number, multiply the sum by {factor}, then subtract 8. "
        f"I get {(initial + i + 3) * factor - 8}. What was my number?", initial)

    hour, minute = (23 + 5 * i) % 24, (49 + 11 * i) % 60
    ride, delay = 57 + 9 * i, 16 + i
    end = (hour * 60 + minute + ride + delay) % 1440
    yield (f"A train leaves at {hour:02d}:{minute:02d}. The trip takes {ride} minutes plus "
           f"a {delay}-minute stop. Give only the arrival time in 24-hour HH:MM format.",
           f"{end // 60:02d}:{end % 60:02d}")

    day, gap = (i * 3) % 7, 11 + i * 5
    yield (f"Today is {_DAYS[day]}. A parcel arrives {gap} days from today. "
           "Pickup is two days after arrival. Reply with only the full weekday name for pickup.",
           _DAYS[(day + gap + 2) % 7])

    group_a, group_b, either = 18 + i, 15 + 2 * i, 27 + 2 * i
    yield _number(
        f"Of the club members, {group_a} ski, {group_b} skate, and {either} do at least one. "
        "How many do exactly one of these activities?", 2 * either - group_a - group_b)

    width, extra = 5 + i, 2 + i % 4
    yield _number(
        f"A rectangular garden has perimeter {4 * width + 2 * extra} m. Its length exceeds its width "
        f"by {extra} m. Find its area in square metres.", width * (width + extra))

    rank = i % 4
    yield (f"{c} finished before {d} but after {b}. {a} finished before {b}. "
           f"Of these four runners, who finished {['first', 'second', 'third', 'last'][rank]}? "
           "Give only the name.", [a, b, c, d][rank])

    shade = ["green", "red", "blue", "blue", "red", "green", "green", "red"][i]
    yield (f"{a}, {b} and {c} each wear a different hat from red, blue and green. "
           f"{b} wears blue. {a} does not wear red. Who wears {shade}? Reply only with a name.",
           {"red": c, "blue": b, "green": a}[shade])

    x, y, z = rng.sample("ABCDEFGH", 3)
    # Two complementary statements guarantee one truth, so the third must be false.
    claims = [f"It is in {x}", f"It is not in {x}", f"It is not in {y}"]
    rng.shuffle(claims)
    options = ", ".join(sorted((x, y, z)))
    yield (f"One of three boxes ({options}) holds a key. Exactly one claim is true. "
           + ". ".join(claims) + ". Which box holds the key? Give only its letter.", y)

    direct = i % 2 == 0
    fact, question = (("not square", "non-copper") if direct else ("square", "copper"))
    yield (f"Every copper token is square. Token {_NAMES[i]} is {fact}. Is it necessarily {question}? "
           "Answer only yes or no.", "yes" if direct else "no")

    start, turns = (3 * i + 1) % 4, 12 + 4 * i + i // 2
    names = [a, b, c, d]
    yield (f"Players take turns in this repeating order, {a}, {b}, {c}, {d}. "
           f"{names[start]} takes the first turn today. Who takes turn {turns} today? "
           "Give only the name.", names[(start + turns - 1) % 4])

    letters = "".join(rng.sample("ABCDEFGHJKLMNPQRST", 6))
    n = 2 + i % 3
    yield (f"Reverse {letters}, then remove the first {n} letters of the reversed text. "
           "Reply with only the remaining uppercase letters.", letters[::-1][n:])

    values = rng.sample(range(-20, 24), 6)
    yield _number(
        f"From {', '.join(map(str, values))}, subtract the smallest number from the second largest.",
        sorted(values)[-2] - min(values))

    first, second = 6 + i, 4 + i % 3
    yield _number(
        f"A tap fills {first} litres a minute. A drain removes {second} litres a minute. "
        f"Starting with 12 litres, how many litres are in a large tank after {5 + i} "
        "minutes with both running?", 12 + (first - second) * (5 + i))

    step, base = i + 2, 3 + 2 * i
    terms = [base + j * step + j * (j - 1) // 2 for j in range(5)]
    yield _number(
        f"The list starts {', '.join(map(str, terms[:-1]))}. Each jump is one greater than "
        "the previous jump. What comes next?", terms[-1])

    count, period = 41 + 6 * i, 3 + i % 5
    yield _number(
        f"In a queue numbered 1 through {count}, coupons go to positions that are multiples of {period}, "
        f"starting at position {period}. How many people get no coupon?", count - count // period)

    points, misses = 7 + i, 2 + i % 4
    yield _number(
        f"{a} answers {points + misses} questions and misses {misses}. Each correct answer earns "
        "4 points and each wrong answer costs 2 points. Find the final score starting from zero.",
        4 * points - 2 * misses)

    order = [a, b, c, d]
    source, target = (i + 1) % 4, (i + 3) % 4
    order[source], order[target] = order[target], order[source]
    yield (f"Four seats from left to right hold {a}, {b}, {c}, {d}. "
           f"{order[source]} and {order[target]} swap seats. Who now sits immediately to the left "
           f"of {order[2]}? Give only the name.", order[1])


def examples(split):
    """Return 160 training or 16 validation pairs, with no shared prompts."""
    if split not in ("train", "valid"):
        raise ValueError("Expected 'train' or 'valid'")
    pairs = []
    for i in range(8):
        for family, pair in enumerate(_round(i)):
            held_out = family % 4 != 0 and i == (family * 3) % 8
            if held_out == (split == "valid"):
                pairs.append(pair)
    return pairs
