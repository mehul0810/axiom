"""Original paired prompts for independent review of four skills."""


def cases() -> list[dict[str, str]]:
    """Return a fresh list. The last letter of each ID identifies the variant."""
    items = []

    def pair(suite, number, template, variants):
        for letter, (change, expected) in zip("ab", variants):
            items.append({
                "id": f"nano23-{suite}-{number}{letter}",
                "suite": suite,
                "prompt": template.replace("<change>", change),
                "expected": expected,
            })

    pair(
        "reading", 1,
        "Player | Darts | Bowling\n"
        "Imani | 28 | 81\n"
        "Ravi | 35 | 76\n"
        "Lena | 31 | 93\n"
        "How many points did <change> score in bowling? Give just the number.",
        [("Imani", "81"), ("Ravi", "76")],
    )
    pair(
        "reading", 2,
        "Nico is taller than Bess. Bess is taller than Theo. "
        "Who is the <change> of the three? Reply with just the name.",
        [("shortest", "Theo"), ("tallest", "Nico")],
    )
    pair(
        "reading", 3,
        "Here are the scores for two quiz rounds.\n"
        "Name | Round 1 | Round 2\n"
        "Jae | 14 | 18\n"
        "Omar | 19 | 12\n"
        "Tess | 16 | 15\n"
        "Who won round <change> by scoring the most points? Give only their name.",
        [("1", "Omar"), ("2", "Jae")],
    )

    pair(
        "transform", 1,
        'Reverse the order of ["elm", "pine", "ash", "oak"]. '
        "Then keep the <change> two words in that new order. "
        "Return only a JSON array.",
        [("first", '["oak", "ash"]'), ("last", '["pine", "elm"]')],
    )
    pair(
        "transform", 2,
        "From [7, 2, 6, 9, 4], select the <change> numbers in their original "
        "order. Add 1 to each selected number. Output just the JSON array.",
        [("even", "[3, 7, 5]"), ("odd", "[8, 10]")],
    )
    pair(
        "transform", 3,
        'Put ["Mint", "Sage", "Dill"] in alphabetical order, then convert '
        "all the words to <change>. Give the result as a JSON array only.",
        [
            ("lowercase", '["dill", "mint", "sage"]'),
            ("uppercase", '["DILL", "MINT", "SAGE"]'),
        ],
    )

    pair(
        "writing", 1,
        "Write a friendly one-sentence reminder to Priya that the pottery "
        "class starts at <change> on Saturday. Address her by name.",
        [
            (time, "One warm sentence addressing Priya by name and reminding "
             f"her that the pottery class starts on Saturday at {time}. "
             "Accept equivalent time formats. Do not add other plans or details.")
            for time in ("10 am", "2 pm")
        ],
    )
    pair(
        "writing", 2,
        "In one polite sentence, ask Felix to leave the spare key "
        "<change>. Include his name.",
        [
            (place, "One courteous sentence addressed to Felix by name "
             f"asking him to leave the spare key {place}. Accept natural "
             "paraphrases that retain the key and exact location. No extra tasks.")
            for place in ("at the front desk", "in the blue mailbox")
        ],
    )
    pair(
        "writing", 3,
        "Give me a single friendly sentence reminding the choir to bring "
        "<change> to Thursday's rehearsal.",
        [
            (thing, "One friendly sentence directed to the choir reminding "
             f"them to bring {thing} to rehearsal on Thursday. A collective "
             "greeting or direct second person is fine. Preserve the item, "
             "day and event without inventing other requirements.")
            for thing in ("their sheet music", "their water bottles")
        ],
    )

    pair(
        "program", 1,
        "Write a Python function label(text) that strips whitespace from "
        "both ends of a string and then replaces every internal space "
        "with <change>. Return the resulting string.",
        [
            (name, "Define label(text). Return text.strip().replace(' ', "
             f"'{symbol}') or its equivalent for any string. Replace each "
             "ordinary space individually. Preserve internal tabs and other "
             "characters, and return an empty string for blank input.")
            for name, symbol in (("a hyphen (-)", "-"), ("an underscore (_)", "_"))
        ],
    )
    pair(
        "program", 2,
        "Implement adjusted(n) in Python. Take the absolute value of the "
        "integer n, <change>, and return the result.",
        [
            ("add 5", "Define adjusted(n) returning abs(n) + 5 for every "
             "integer, including zero and negative inputs."),
            ("subtract 5", "Define adjusted(n) returning abs(n) - 5 for every "
             "integer, including when the result is negative."),
        ],
    )
    pair(
        "program", 3,
        "Create a Python function flipped(values) that keeps only the "
        "<change> integers from a list and returns them in reverse order. "
        "Leave the input unchanged.",
        [
            (sign, "Define flipped(values). Return a new list of all entries "
             f"where x {operator} 0 in reverse input order, preserving duplicates "
             "and excluding zero. Return [] when none qualify. Do not modify "
             "the original list.")
            for sign, operator in (("positive", ">"), ("negative", "<"))
        ],
    )
    return items
