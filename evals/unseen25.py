"""Sealed English transfer cases for Nano 2.5. Supply only id and prompt to inference."""
from copy import deepcopy

from evals.unseen22 import grade as grade


_INSTRUCTIONS = (
    ("kiln", "json", "We fire pots in two kilns. The small kiln fits 12 pots, and the "
     "large one fits 18. The small kiln is half full. The large one has 5 empty spaces. "
     "How many {} are in each kiln? Give only a JSON object with the keys small and "
     "large and integer values.",
     ("pots", {"small": 6, "large": 13}), ("empty spaces", {"small": 6, "large": 5})),
    ("crossroads", "word", "Four lanes meet at right angles. From the crossroads, Ash "
     "runs north, Fir runs east, Yew runs south and Elm runs west. I walk toward the "
     "crossroads along Fir and turn {}. Which lane am I on now? Just give its name.",
     ("left", "Yew"), ("right", "Ash")),
    ("serial", "literal", "Please fix the serial number 43761. The digit 3 belongs "
     "immediately {} the 6. Move the 3 there and keep all the other digits in their "
     "original order. Reply with the corrected number alone.",
     ("after", "47631"), ("before", "47361")),
    ("teams", "json", "Choose a team for the puzzle round. Luz solved 6 puzzles in "
     "8 minutes, Rex solved 5 in 7 minutes, Ona solved 6 in 9 minutes and Kay solved "
     "7 in 10 minutes. Select everyone who solved at least 6 puzzles {} took at most "
     "8 minutes. Always include anyone meeting both conditions. Give only a JSON "
     "array of their names in the order listed.",
     ("and", ["Luz"]), ("or", ["Luz", "Rex", "Ona", "Kay"])),
    ("printing", "integer", "I need three copies of a 13-page booklet. Each copy "
     "starts on a fresh sheet. How many sheets do I need in total if I print {}? "
     "Each printed side holds one page. Give just the integer.",
     ("on both sides", 21), ("on one side only", 39)),
    ("shadows", "word", "Three poles stand on level ground. The white pole is 30 cm "
     "taller than the black one. The red one is 15 cm shorter than the white one. "
     "What color is the {} pole? Reply with one color word.",
     ("shortest", "black"), ("middle-sized", "red")),
    ("cuts", "json", "A carpenter cuts a 53 cm strip and a 36 cm strip into as many "
     "whole 8 cm pieces as possible. No material is lost in cutting and scraps cannot "
     "be joined. For each strip in the order given, report {}. Return only a JSON "
     "array of two integers.",
     ("the leftover length in cm", [5, 4]), ("the number of whole pieces", [6, 4])),
    ("notation", "literal", "A chessboard has columns a through h from left to right "
     "and rows 1 through 8 from bottom to top. Start at d5 and move two columns "
     "to the {} and one row down. Write only the final square, letter first.",
     ("right", "f4"), ("left", "b4")),
    ("lanyards", "integer", "Every guest at our workshop needs a lanyard. We have "
     "24 guests signed up and 9 of them will bring their own. A pack of 5 costs "
     "8 dollars. How many dollars will we spend if we buy just enough packs for "
     "{}? Give only the integer.",
     ("everyone who needs us to supply one", 24), ("all 24 guests", 40)),
    ("panel", "json", "A motion needs more yes votes than no votes {}. The first "
     "motion got 7 yes and 5 no, the second got 6 yes and 6 no. Both had 3 "
     "abstentions. Return only a JSON object with keys first and second and a "
     "boolean for each indicating whether it passed.",
     ("with abstentions ignored", {"first": True, "second": False}),
     ("with abstentions counted as no votes", {"first": False, "second": False})),
)


_PROGRAMS = (
    ("minute_hand", "ticks", [0, 1, 12, 15, 44, 45, 59, 60, 61, 130],
     "A clock's minute hand starts at minute 15. Move it {} by the given nonnegative "
     "integer number of minutes, wrapping around the dial as needed. Return its new "
     "minute as an integer from 0 to 59.",
     ("backward", [15, 14, 3, 0, 31, 30, 16, 15, 14, 5]),
     ("forward", [15, 16, 27, 30, 59, 0, 14, 15, 16, 25])),
    ("headlines", "line", ["", "A", "a a", "oak elm fig", "one  two  three", "B a B c",
                           "  red\tblue ", "first\nnext", "Hi, you!", "red red green red"],
     "Split the string into words at whitespace. Return a single string with the "
     "words {} joined by one space. Treat case and punctuation as significant.",
     ("in reverse order", ["", "A", "a a", "fig elm oak", "three two one", "c B a B",
                           "blue red", "next first", "you! Hi,", "red green red red"]),
     ("in sorted Python string order", ["", "A", "a a", "elm fig oak", "one three two",
                                        "B B a c", "blue red", "first next", "Hi, you!",
                                        "green red red red"])),
    ("backup", "bids", [[], [4], [7, 7], [8, 3], [0, 3, 7, 9], [3, 1, 4, 1, 5],
                        [-2, -9, -4, -3], [2, 2, 4, 6], [5, 0, -7, 9, 9], [1, 7, 2, 4, 3]],
     "From the list of integer bids, return the second {} distinct bid. If there "
     "are fewer than two distinct bids, return 0.",
     ("lowest", [0, 0, 0, 8, 3, 3, -4, 4, 0, 2]),
     ("highest", [0, 0, 0, 3, 7, 4, -3, 4, 5, 4])),
    ("digits", "number", [0, 5, 10, 11, 25, 303, 4045, 137, 999, 123456],
     "The input is a nonnegative integer. Return the sum of the {} of all its "
     "decimal digits as an integer.",
     ("squares", [0, 25, 1, 2, 29, 18, 57, 59, 243, 91]),
     ("values", [0, 5, 1, 2, 7, 6, 13, 11, 27, 21])),
    ("wave", "text", ["", "A", "ab", "ABC", "nOrA", "a b", "x-yZ", "9aB", "12!?", "a\tBbC"],
     "Change the case of letters in this ASCII string. Use uppercase at {} indices "
     "and lowercase at the other indices. Count indices from zero, including "
     "nonletters, which stay unchanged. Return the resulting string.",
     ("odd", ["", "a", "aB", "aBc", "nOrA", "a b", "x-yZ", "9Ab", "12!?", "a\tbBc"]),
     ("even", ["", "A", "Ab", "AbC", "NoRa", "A B", "X-Yz", "9aB", "12!?", "A\tBbC"])),
    ("replays", "events", [[], [1], [0, 0], [1, 3, 1], [2, 2, 2], [-1, -1, 3, 3, -1],
                            [7, 5, 5, 5, 0], [1, 1, 2, 1, 2, 2], [0, -4, -4], [4, 5, 6, 7]],
     "The list contains integer event codes. Group consecutive equal codes into "
     "runs. Return a list containing {} for each run, in run order.",
     ("the length", [[], [1], [2], [1, 1, 1], [3], [2, 2, 1], [1, 3, 1],
                     [2, 1, 1, 2], [1, 2], [1, 1, 1, 1]]),
     ("one copy of the code", [[], [1], [0], [1, 3, 1], [2], [-1, 3, -1], [7, 5, 0],
                               [1, 2, 1, 2], [0, -4], [4, 5, 6, 7]])),
    ("forecast", "temps", [[], [5], [2], [4, 6], [7, 5, 7], [-1, 6, 0], [4, 5, 6],
                            [1, 1, 2], [9, 6, 6, 5, 7], [10, -2, 5, 3]],
     "For each integer temperature, compute how many degrees it is {} 5. Use zero "
     "if it is on the other side of 5 or exactly 5. Return those nonnegative "
     "distances as a list in input order.",
     ("above", [[], [0], [0], [0, 1], [2, 0, 2], [0, 1, 0], [0, 0, 1],
                [0, 0, 0], [4, 1, 1, 0, 2], [5, 0, 0, 0]]),
     ("below", [[], [0], [3], [1, 0], [0, 0, 0], [6, 0, 5], [1, 0, 0],
                [4, 4, 3], [0, 0, 0, 0, 0], [0, 7, 0, 2]])),
    ("mirror", "word", ["", "a", "ab", "abc", "a b", "ABa", "###", "12", "noon", "a! "],
     "Return a string made by appending a reversed copy of the input string to "
     "itself. {} Preserve all spaces and punctuation.",
     ("Include every character in the copy.", ["", "aa", "abba", "abccba", "a bb a",
                                                "ABaaBA", "######", "1221", "noonnoon", "a!  !a"]),
     ("Omit the first character of the reversed copy if present.",
      ["", "a", "aba", "abcba", "a b a", "ABaBA", "#####", "121", "noonoon", "a! !a"])),
    ("sensors", "values", [[], [0], [2, 1], [3, 3], [3, 1, 3, 0], [0, 2, 3, 1],
                            [-3, -7, -3, -7], [4, 1, 1, 4, 4], [9, 0, 0], [5, 6, 0, 6]],
     "A sensor sends a list of integers. Return a list of all zero-based indices "
     "where the {} value of the entire list occurs, in increasing index order. "
     "Return [] for empty input.",
     ("smallest", [[], [0], [1], [0, 1], [3], [0], [1, 3], [1, 2], [1, 2], [2]]),
     ("largest", [[], [0], [0], [0, 1], [0, 2], [2], [0, 2], [0, 3, 4], [0], [1, 3]])),
    ("bookends", "message", ["", "ok", "hi!", "wow!!", "!", "!hi", "!!!", "a!b!", "!! ", " !!!"],
     "An editor wants to standardize final punctuation. If the string ends in "
     "one or more exclamation marks, {}. Return the edited string, preserving "
     "everything else, including whitespace. Leave other strings unchanged.",
     ("keep just one of those final marks",
      ["", "ok", "hi!", "wow!", "!", "!hi", "!", "a!b!", "!! ", " !"]),
     ("remove all those final marks", ["", "ok", "hi", "wow", "", "!hi", "", "a!b", "!! ", " "])),
)


def cases():
    """Return fresh instruction and implementation pairs in fixed order."""
    rows = []
    for pair, form, template, *variants in _INSTRUCTIONS:
        for change, expected in variants:
            rows.append(dict(suite="instruction", pair=pair, form=form,
                             prompt=template.format(change), expected=deepcopy(expected)))
    for name, param, inputs, template, *variants in _PROGRAMS:
        for change, expected in variants:
            prompt = (f"Write only the complete Python function def {name}({param}): "
                      "using this exact signature. " + template.format(change))
            rows.append(dict(suite="implementation", pair=name, name=name, param=param,
                             prompt=prompt, inputs=deepcopy(inputs), expected=deepcopy(expected)))
    for i, case in enumerate(rows, 1):
        case["id"] = f'u25-{case["suite"]}-{i:02d}'
    return rows


_READING = (
    # Historical exhibit labels
    ("timepiece", "This pocket watch once belonged to a station porter. His family "
     "bought it in 1876, the year the station opened. A date scratched inside the "
     "case records a repair in 1892. The museum acquired the watch in 1938.",
     ("In what year did the museum acquire the watch?", "1938"),
     ("Which year marks the repair?", "1892")),
    ("silversmith", "Look closely at the rim of this silver cup. The initials JH "
     "belong to the silversmith June Hart. Across from them, a tiny crest honors "
     "Felix Grey, the winner of the first county plowing match.",
     ("Who made the cup? Give the full name.", "June Hart"),
     ("Whose victory does the crest honor? Give the full name.", "Felix Grey")),
    ("press", "Only two parts of this hand press survive from the original print shop. "
     "The frame is made of English oak and the screw of cast iron. The brass plate "
     "bearing the printer's name is a modern addition.",
     ("What is the screw made of? Give both words.", "cast iron"),
     ("What material forms the frame? Give both words.", "English oak")),
    ("portrait", "For years this portrait hung in the dining room of Reed House. "
     "Cleaning it revealed the name of the ship behind the sitter, the Silver Gull. "
     "A letter in his hand names a second ship, the Rose of Kent.",
     ("Which ship appears in the background? Give the name without the article.", "Silver Gull"),
     ("Which ship does the letter mention? Give the name without the article.", "Rose of Kent")),
    # Nature documentaries
    ("hollow", "Listen closely. That soft tapping comes from a woodpecker working "
     "on a hollow in the trunk. Up in the canopy a squirrel is shaking the branches. "
     "The loud whistle you can hear now comes from a starling on the ground.",
     ("Which animal is making the whistle? Use one word.", "starling"),
     ("What is shaking the branches? Use one word.", "squirrel")),
    ("riverbank", "As the river drops, a family of otters comes into view. The mother "
     "carries a small crab to the bank. Her oldest pup has found a flat stone, "
     "which it turns over and over between its paws.",
     ("What did the pup find? Include the adjective and omit the article.", "flat stone"),
     ("What is the mother carrying? Include the adjective and omit the article.", "small crab")),
    ("diver", "A tiny recorder tells us where the seal goes when it vanishes below "
     "the ice. Its first dive takes it down to 36 meters. This time it plunges "
     "to 81 meters before turning back toward the light.",
     ("How deep was the first dive? Include the unit.", "36 meters"),
     ("How deep does the seal go on its second dive? Include the unit.", "81 meters")),
    ("display", "The bird steps out into the clearing. For most of the year he wears "
     "a plain brown coat. Watch as he fans his tail to reveal a band of bright yellow. "
     "When he lifts his chin, a patch of deep purple catches the sun.",
     ("What color is the patch under his chin? Give the full shade.", "deep purple"),
     ("What color is the band on his tail? Give the full shade.", "bright yellow")),
    # Radio reports
    ("detour", "You're listening to City FM. We've just heard that King Street has "
     "reopened after last night's burst pipe. Crews are still working on Bond Road, "
     "which remains closed. Drivers can get around the closure via Market Lane.",
     ("Which street has just reopened? Give its full name.", "King Street"),
     ("Which road is still closed? Give its full name.", "Bond Road")),
    ("airwaves", "Before we go back to the music, a quick reminder for our listeners "
     "in the hills. Our valley transmitter stays on 95.3 FM. The ridge transmitter "
     "moves from 92.6 FM to 96.2 FM at midnight.",
     ("Which frequency will the ridge use after midnight? Include FM.", "96.2 FM"),
     ("What is the valley frequency? Include FM.", "95.3 FM")),
    ("fundraiser", "We're live at the end of the harbor appeal. The final total is "
     "$8700. That includes $2100 from the dock workers and a surprise gift of "
     "$3400 from a listener who wants to remain anonymous.",
     ("How much came from the dock workers? Include the dollar sign.", "$2100"),
     ("How much did the anonymous listener give? Include the dollar sign.", "$3400")),
    ("ballots", "The last ballots are in, and the town has a name for its new plaza. "
     "With 418 votes, Sun Court has beaten out Lantern Square by a narrow margin. "
     "Our reporter says Cedar Yard came in third.",
     ("Which name took third place? Give the full name.", "Cedar Yard"),
     ("Which name won the vote? Give the full name.", "Sun Court")),
    # Sports commentary
    ("relay", "Here comes Alia around the bend. She passes the baton to Drew, "
     "who picks up two places on the straight. It's a clean handoff to Petra "
     "for the final leg, and she takes the team home in second place!",
     ("Who ran the final leg?", "Petra"),
     ("Who gained two places?", "Drew")),
    ("shootout", "The crowd falls silent as Blake steps up. His kick hits the "
     "post! Now it's Denny's turn, and the keeper dives to save it. Niko sends "
     "the next one straight down the middle and scores.",
     ("Whose kick hit the post? Give only the name.", "Blake"),
     ("Who scored down the middle?", "Niko")),
    ("long_jump", "What a comeback! Kato opened with a jump of 6.72 m and fouled "
     "on his next attempt. Here comes the mark for his third jump. It's 7.03 m, "
     "just shy of the stadium record of 7.06 m.",
     ("How far did Kato jump on his third attempt? Include the unit.", "7.03 m"),
     ("What distance did Kato open with? Include the unit.", "6.72 m")),
    ("regatta", "At the halfway buoy it's Northbank in the lead, with Dale just "
     "a length behind. Look at Westport making a move on the outside! They pull "
     "level and win by a nose.",
     ("Which crew led at halfway?", "Northbank"),
     ("Which crew won the race?", "Westport")),
    # Expedition diaries
    ("glacier", "Day nine. We roped up at dawn and crossed the glacier in single "
     "file. I had hoped to reach Swan Pass by noon, but a bank of fog held us "
     "at Echo Ridge until four. We pitched our tents at Moss Lake.",
     ("Where did the fog delay us? Give the full place name.", "Echo Ridge"),
     ("Where did we camp? Give the full place name.", "Moss Lake")),
    ("caves", "I thought we'd found the end of the cave on 6 April. On 8 April "
     "we squeezed through a gap behind the waterfall and found a second chamber. "
     "We finally finished mapping it on 11 April.",
     ("When did we finish the map? Give the day and month.", "11 April"),
     ("When did we discover the second chamber? Give the day and month.", "8 April")),
    ("canoes", "We left the bank in two canoes. My maps and compass went into the "
     "yellow one, and we loaded the green one with food. A snag tore a hole in "
     "its hull, so we spent the evening drying out our rice.",
     ("What color was the canoe carrying my maps? Give one word.", "yellow"),
     ("Which color identifies the canoe that carried food? Give one word.", "green")),
    ("desert", "Our water supply is holding up better than expected. We set out "
     "with 48 liters and used 9 liters on the first day. Yesterday the wind eased "
     "and we got by on just 6 liters. Today we rest in the shade.",
     ("How much water did we use yesterday? Include the unit.", "6 liters"),
     ("How much water did we start with? Include the unit.", "48 liters")),
)


def comprehension():
    """Each question has a literal, contiguous answer in the shared passage."""
    directions = (
        "Copy the answer exactly as it appears in the passage. Add nothing else.",
        "Reply with just the answer, copied word for word from the text.",
        "Use the exact wording in the paragraph. Skip quotation marks and explanations.",
        "Give only the relevant words or figures as printed above, without quotes.",
    )
    rows = []
    for i, (pair, paragraph, *questions) in enumerate(_READING):
        for question, expected in questions:
            prompt = f"{paragraph}\n\n{question} {directions[i % len(directions)]}"
            rows.append(dict(id=f"u25-reading-{len(rows) + 1:02d}", suite="instruction",
                             pair=pair, form="literal", prompt=prompt, expected=expected))
    return rows
