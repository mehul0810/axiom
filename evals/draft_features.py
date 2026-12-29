"""Local training data for continuation ranking, separate from public evaluations."""
from itertools import permutations
import re

from axiom.runtime.draft import candidate_features

# Authored retrieval and code-completion examples. Each prefix specifies its
# own answer key. Vary recency, frequency and the number of alternatives.
_EXAMPLES = (
    (("Northbound", "Eastbound", "Coastal"), "trains arrive at platform", ("six", "two", "ten")),
    (("Red", "Green", "Blue"), "packages belong on shelf", ("oak", "ash", "elm")),
    (("Mira", "Duncan", "Helen"), "reserved the meeting room for", ("Tuesday", "Monday", "Friday")),
    (("The dog", "The cat", "The bird"), "likes to sleep in the", ("hall", "kitchen", "garden")),
    (("Port", "Starboard", "Deck"), "lights are normally switched", ("off", "on", "manually")),
    (("get_price", "get_tax", "get_id"), "(item): return item.", ("price", "tax", "identifier")),
    (("parseName", "parseColor", "parseCode"), "(row) { return row.", ("name", "color", "code")),
    (("city", "alias", "author"), "= record.get('", ("city", "alias", "author")),
    (("blue", "yellow", "white"), "items must be kept", ("indoors", "dry", "frozen")),
    (("Canvas", "Editor", "Toolbar"), "preferences are stored in", ("local", "global", "project")),
)


def training_pairs():
    """Yield (four normalized features, correctness) without a model download.

    Word and punctuation units stand in for subwords. Labels are exact next
    units of a repeated example, not predictions of Qwen's acceptance rate.
    """
    for names, shared, values in _EXAMPLES:
        starts = [re.findall(r"\w+|[^\s\w]", name + " " + shared) for name in names]
        for order in permutations(range(3)):
            for repeats in (1, 2, 4):
                sequence = (order[0],) * repeats + order[1:]
                history = []
                for index in sequence:
                    history.extend([*starts[index], values[index], "\n"])
                for index in order:
                    choices = candidate_features(history + starts[index])
                    if values[index] not in choices or len(choices) < 2:
                        raise ValueError("Ambiguous draft training example missing its target")
                    for token, row in choices.items():
                        yield row, int(token == values[index])

        # With no distinguishing subject, train a frequency prior on the
        # observed next units. Cover both recent and older majority choices.
        suffix = starts[0][-3:]
        for order in permutations(range(3)):
            majority, minority = order[:2]
            for repeats in (2, 3, 5):
                for position in range(repeats + 1):
                    history = []
                    sequence = [majority] * repeats
                    sequence.insert(position, minority)
                    for i, index in enumerate(sequence):
                        history.extend([names[i % 3], *suffix, values[index], "\n"])
                    choices = candidate_features(history + suffix)
                    if len(choices) != 2 or max(choices, key=lambda k: choices[k][2]) != values[majority]:
                        raise ValueError("Invalid continuation frequencies")
                    for token, row in choices.items():
                        yield row, int(token == values[majority])
