"""Original paired transfer questions for Nano 2.0. Evaluation only."""

from copy import deepcopy

from evals.unseen19 import grade as grade  # Same exact text and isolated Python contracts.


# Vary either the question or one fact in the passage, keeping its counterpart fixed.
_COMPREHENSION = (
    ("The film club had booked the chapel. A leak forced a move to the bakery, "
     "and the chapel stayed closed until after the screening. Where was the screening "
     "{}? Give just the venue noun.",
     ("originally planned", "chapel"), ("held", "bakery")),
    ("At the print shop, red slips mean rush and blue ones mean routine. "
     "The printer clipped a {} slip to my order. Reply with just the priority word.",
     ("blue", "routine"), ("red", "rush")),
    ("Tess lent her spare key to Ravi, who passed it to Jen. "
     "Jen gave it straight back to its owner. Who had the key {} Jen? First name only.",
     ("immediately before", "Ravi"), ("immediately after", "Tess")),
    ("The overnight boat calls at Lark, then Bex, then Holt. "
     "No one can board at Bex, but passengers may leave there. "
     "After Lark, what is the first port where I can {}? Give only its name.",
     ("board", "Holt"), ("get off", "Bex")),
    ("Nico runs the stall unless he has a class, in which case Fran takes over. "
     "This morning Nico {}. Who runs the stall this morning? Answer with the name alone.",
     ("has a class", "Fran"), ("has no classes", "Nico")),
    ("Each room had one lamp. The one in the den was dimmer than the one in the hall "
     "but brighter than the one in the loft. Which room had the {} lamp? "
     "Answer with the room name alone.",
     ("brightest", "hall"), ("dimmest", "loft")),
    ("From the shift log by Mira, dated Friday, 'Owen finished the frame yesterday. "
     "I fitted the glass today.' Who {}? Write just the first name.",
     ("fitted the glass", "Mira"), ("finished the frame", "Owen")),
    ("The coach moved practice from Monday to Thursday. Later the team voted to {}. "
     "Which day is practice now? Give only the weekday.",
     ("keep the new date", "Thursday"), ("restore the original date", "Monday")),
    ("Two sacks arrived, one of oats and one of rice. The sack of {} was torn, "
     "so we sent it back and kept the other. Which grain did we keep? One word only.",
     ("oats", "rice"), ("rice", "oats")),
    ("Ari packed the violin before the trumpet. The flute went in after the violin "
     "but before the trumpet. What went in {} the flute? Give only the instrument name.",
     ("right before", "violin"), ("right after", "trumpet")),
)

_INSTRUCTION = (
    ("For a badge, take the {} letter of each word in 'Pearl Bay Crew'. "
     "Print only those letters in uppercase without spaces.",
     ("last", "LYW"), ("first", "PBC")),
    ("Edit 'bring tea and tea' by replacing just the {} occurrence of tea with ice. "
     "Return only the edited text without quotes.",
     ("first", "bring ice and tea"), ("second", "bring tea and ice")),
    ("Here are three orders in item/size format: cup/S, bowl/L, tin/M. "
     "Extract the {} in order, separated by commas without spaces. No other text.",
     ("sizes", "S,L,M"), ("items", "cup,bowl,tin")),
    ("The labels are 'dew oak dew ash oak'. Keep one copy of each word, in order of "
     "{} appearance. Return just the words separated by single spaces.",
     ("first", "dew oak ash"), ("last", "dew ash oak")),
    ("Format 'North Pier' as a file stem. Use all {} letters and replace the space "
     "with an underscore. Give only the stem.",
     ("lowercase", "north_pier"), ("uppercase", "NORTH_PIER")),
    ("Copy the words from 'fig plum nut date' that have {} letters. "
     "Use their original order and a single space between words. Only the matching words, please.",
     ("four", "plum date"), ("three", "fig nut")),
    ("Turn 'wren eel yak' into a label by reversing {}. "
     "Leave the spaces between words. Output only the label without quotes.",
     ("the order of the words, keeping each word intact", "yak eel wren"),
     ("the letters in each word, keeping the word order", "nerw lee kay")),
    ("The readings in time order are 6, 9, 2, 8, 5. "
     "Transcribe only readings {} 6 in time order, separated by a slash with no spaces.",
     ("at least", "6/9/8"), ("above", "9/8")),
    ("In 'the small boat sank', put square brackets around the {} only. "
     "Copy the entire line with that edit, without quotes or added punctuation.",
     ("verb", "the small boat [sank]"), ("adjective", "the [small] boat sank")),
    ("Start with 'lamp,desk,book'. Move the {}. "
     "Return only the updated comma-separated line with no spaces or quotes.",
     ("last entry to the front", "book,lamp,desk"), ("first entry to the end", "desk,book,lamp")),
)

# Within each pair the signature and all probes are identical. Only the requested
# behavior changes. Keep the expected results outside the isolated interpreter.
_IMPLEMENTATION = (
    ("section", "tag", ["", "A", "a/b/c", "/a", "b/", "A//Z", " Q /P "],
     "A string tag has fields separated by slashes. Return its {} field as a string, "
     "even if empty. Preserve spaces. A tag without a slash has one field.",
     ("last", ["", "A", "c", "a", "", "Z", "P "]),
     ("first", ["", "A", "a", "", "b", "A", " Q "])),
    ("cartons", "n", [0, 1, 5, 6, 7, 12, 20, 61],
     "We pack a nonnegative integer number n of jars into cartons of six. "
     "Return the integer number of {}.",
     ("completely filled cartons", [0, 0, 0, 1, 1, 2, 3, 10]),
     ("cartons needed to hold all jars, including any partial carton", [0, 1, 1, 1, 2, 2, 4, 11])),
    ("shift", "queue", [[], [2], [1, 2], [8, 5, 0], [4, 4, 3, 1], [-1, 2, 3, 4, -1]],
     "Given a list of integer ticket numbers, move the {}. Return the resulting list, "
     "keeping the other tickets in order. An empty queue gives an empty list.",
     ("first ticket to the back", [[], [2], [2, 1], [5, 0, 8], [4, 3, 1, 4], [2, 3, 4, -1, -1]]),
     ("last ticket to the front", [[], [2], [2, 1], [0, 8, 5], [1, 4, 4, 3], [-1, -1, 2, 3, 4]])),
    ("flags", "line", ["", "ok", "OK", "Ok ok OK", "book ok! OKAY", "ok  ok\tOk", " oK\nok "],
     "Return an integer count of whole words matching 'ok' in the string. "
     "Words are separated by whitespace. Keep punctuation attached. {}",
     ("Ignore letter case.", [0, 1, 1, 3, 0, 3, 2]),
     ("Match the lowercase spelling exactly.", [0, 1, 0, 1, 0, 2, 1])),
    ("limit", "levels", [[], [5], [0, 5, 8], [12, 9], [3, 3, -1, 7], [-5, 5, 6, 4]],
     "For each integer in a list of levels, replace values {} 5 with 5. "
     "Return the list in its original order with all other values unchanged.",
     ("above", [[], [5], [0, 5, 5], [5, 5], [3, 3, -1, 5], [-5, 5, 5, 4]]),
     ("below", [[], [5], [5, 5, 8], [12, 9], [5, 5, 5, 7], [5, 5, 6, 5]])),
    ("tally", "scores", [[], [3], [7, 4], [1, 3, 5], [7, 1, -7, 3], [0, 8, 2, 9, 4]],
     "Two teams alternate turns, starting with gold. The integer list gives each turn's points. "
     "Return the integer total for {} alone, or zero if it had no turns.",
     ("silver, the second team", [0, 0, 4, 3, 4, 17]),
     ("gold, the first team", [0, 3, 7, 6, 0, 6])),
    ("clean", "label", ["", "...", " a.b ", ".q.", "...m.n.", "v..", ". .", "  .s.  "],
     "Remove all dots from the {} edge of this string label only. "
     "Stop at any other character, including a space. Return the resulting string.",
     ("left", ["", "", " a.b ", "q.", "m.n.", "v..", " .", "  .s.  "]),
     ("right", ["", "", " a.b ", ".q", "...m.n", "v", ". ", "  .s.  "])),
    ("changes", "temps", [[], [3], [5, 5], [1, 2, 4], [5, 1, 0], [-1, 1, 1, 0, 2], [3, 2, 3, -1]],
     "Read the list of integer temperatures in order. Return the integer count of readings "
     "strictly {} the immediately preceding reading. The first reading never counts.",
     ("lower than", [0, 0, 0, 0, 2, 1, 2]),
     ("higher than", [0, 0, 0, 2, 0, 2, 1])),
    ("mask", "code", ["", "X", "xy", "Ax8", "book", " A B ", "9*2.1?"],
     "Return a masked copy of the string code. Leave the {} two characters visible and replace "
     "each other character with one asterisk. Leave shorter strings unchanged.",
     ("first", ["", "X", "xy", "Ax*", "bo**", " A***", "9*****"]),
     ("last", ["", "X", "xy", "*x8", "**ok", "***B ", "****1?"])),
    ("stock", "moves", [[], [0], [3, 4], [-6, -1], [9, -2, 0, 4, -2], [-9, -9, 3], [2, -2]],
     "The integer list records stock movements. Positive entries are deliveries and negatives "
     "are withdrawals. Return the nonnegative integer number of units {} in total.",
     ("withdrawn", [0, 0, 0, 7, 4, 18, 2]),
     ("delivered", [0, 0, 7, 0, 13, 3, 2])),
)


def cases():
    """Return 30 adjacent contrast pairs with stable IDs and independent probes."""
    rows = []
    for suite, pairs in (("comprehension", _COMPREHENSION), ("instruction", _INSTRUCTION)):
        for prompt, *variants in pairs:
            for phrase, expected in variants:
                rows.append(dict(suite=suite, prompt=prompt.format(phrase), expected=expected))
    for name, param, inputs, spec, *variants in _IMPLEMENTATION:
        for phrase, outputs in variants:
            prompt = (f"Write the Python function {name}({param}). {spec.format(phrase)} "
                      "Give only the complete function definition.")
            rows.append(dict(suite="implementation", prompt=prompt, name=name, param=param,
                             inputs=deepcopy(inputs), expected=deepcopy(outputs)))
    for index, row in enumerate(rows, 1):
        row["id"] = f"unseen20-{index:02d}"
    return rows
