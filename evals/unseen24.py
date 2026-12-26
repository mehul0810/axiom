"""Paired Nano 2.4 holdouts. Expose only the prompt and id to inference."""
from copy import deepcopy

from evals.unseen22 import grade as grade


_INSTRUCTIONS = (
    ("gallery", "word", "I left my scarf at the gallery. Priya took it to the cafe "
     "and gave it to Sol. Back home Sol handed it to Hana. Who had it immediately {} "
     "the handoff at the cafe? Give just the name.",
     ("after", "Sol"), ("before", "Priya")),
    ("stock", "json", "A shop has 7 mugs in stock and 12 bowls. Today's orders call "
     "for 10 mugs and 8 bowls. After filling "
     "as much of each order as possible, how many units of each product {}? "
     "Return only a JSON object with integer values and the keys mugs and bowls.",
     ("are left in stock", {"mugs": 0, "bowls": 4}),
     ("are still owed to customers", {"mugs": 3, "bowls": 0})),
    ("screening", "literal", "A film screening on Saturday has a 15-minute introduction. "
     "The film itself lasts 80 minutes. The introduction starts at 18:50 and the film "
     "follows immediately. When does the film {}? Return only the time in 24-hour HH:MM format.",
     ("end", "20:25"), ("start", "19:05")),
    ("clubs", "json", "Art club members are Kai, Tess and Mel. Chess club members are "
     "Tess, Jo and Kai. Which students belong to {}? Give only a JSON array of names "
     "as written, in alphabetical order.",
     ("exactly one of the clubs", ["Jo", "Mel"]), ("both clubs", ["Kai", "Tess"])),
    ("quilt", "integer", "My quilt has 5 rows of 8 squares each. In each row, the first "
     "and last squares are blue and the rest are green. How many {} squares are in the "
     "quilt? Reply with the integer only.",
     ("green", 30), ("blue", 10)),
    ("library", "word", "Omar covers the library desk from 09:00 to noon, Nell from noon "
     "to 16:00, and Ian from 16:00 to 19:00. Omar and Ian swap shifts for Friday. Who is "
     "working at {} on Friday? Return only the name.",
     ("10:30", "Ian"), ("17:30", "Omar")),
    ("inventory", "literal", "Our inventory label is made of the warehouse code TX, "
     "the aisle number 6 and the bin number 23. Write the warehouse code first, "
     "then the {} number, then the other number. Use two digits for each number and "
     "a slash between fields. Give only the label.",
     ("bin", "TX/23/06"), ("aisle", "TX/06/23")),
    ("renewals", "json", "A pass is valid through its printed expiry date, including "
     "that date. Pass A expires on June 9 and pass B on June 11, both this year. "
     "On June {} this year, which passes are valid? Reply only with a JSON object "
     "using keys A and B and boolean values, true for valid.",
     ("9", {"A": True, "B": True}), ("10", {"A": False, "B": True})),
    ("savings", "integer", "For every 5 dollars I put into my savings account, the "
     "club adds 2 dollars. I put in 30 dollars this week. How many dollars {} "
     "this week? Reply with just the integer.",
     ("did the club add", 12), ("went into the account in total", 42)),
    ("departures", "json", "Trains arriving at Easton stop at Ada, Bee, Cliff and "
     "Dale in that order before reaching Easton. The express skips Bee. On the "
     "express, which stops come {} Cliff? Exclude Cliff and Easton. Reply only "
     "with a JSON array of stop names as written, in travel order.",
     ("before", ["Ada"]), ("after", ["Dale"])),
)


# These result tables are separate from the executable reference answers.
_PROGRAMS = (
    ("billable", "minutes", [0, 1, 14, 15, 16, 29, 30, 59, 60, 91],
     "The input is a nonnegative integer duration in minutes. We charge by the "
     "15-minute block. Return the integer number of blocks to bill, {}. "
     "Zero minutes costs zero blocks.",
     ("counting a partial block as a full block", [0, 1, 1, 1, 2, 2, 2, 4, 4, 7]),
     ("ignoring any partial block", [0, 0, 0, 1, 1, 1, 2, 3, 4, 6])),
    ("monogram", "name", ["", "   ", "al", "Lee Wu", " nOrA   reed ", "Ed\tLi",
                          "P Q R", "Tom\nHale", "alice de Bo", "Jay-Kay mo"],
     "Split this name on whitespace. Take the {} character of each word and "
     "return those characters in word order as one uppercase string with no "
     "separators. Return an empty string for no words.",
     ("last", ["", "", "L", "EU", "AD", "DI", "PQR", "ME", "EEO", "YO"]),
     ("first", ["", "", "A", "LW", "NR", "EL", "PQR", "TH", "ADB", "JM"])),
    ("playoffs", "scores", [[], [4], [1, 4], [4, 1], [8, 8], [0, 1, 7],
                            [3, 9, 4, 0], [-2, -5, -1, -3], [5, 3, 6, 7, 2],
                            [1, 2, 2, 2, 4, 3]],
     "Group this integer list into nonoverlapping pairs from the start. Keep "
     "the {} score from each pair, keeping one copy on a tie. If an unpaired "
     "score remains, keep it too. Return the list of kept scores in group order.",
     ("higher", [[], [4], [4], [4], [8], [1, 7], [9, 4], [-2, -1], [5, 7, 2], [2, 2, 4]]),
     ("lower", [[], [4], [1], [1], [8], [0, 7], [3, 0], [-5, -3], [3, 6, 2], [1, 2, 3]])),
    ("status_count", "line", ["", "OK", "ok", " OK ,ok,Ok ", "OKAY,not OK", ",OK,,",
                               "oK\t,NO, ok ", "ok;OK", "OK,OK,Ok,ok", "ok, o k,\nOK"],
     "Split the ASCII string at commas and strip whitespace around each field. "
     "Count the fields equal to 'OK', {}. Return the count as an integer.",
     ("ignoring case", [0, 1, 1, 3, 0, 1, 2, 0, 4, 2]),
     ("requiring exact case", [0, 1, 0, 1, 0, 1, 0, 0, 2, 1])),
    ("relative", "heights", [[], [3], [0, 0], [1, 4], [8, -2, 0], [-3, -5],
                             [5, 2, 5], [0, 4, 0, 1], [2, 3, 4, 5], [-2, -7, 3, 1]],
     "Given a list of integer heights, subtract the {} height in the entire list "
     "from each height. Return the resulting list in input order, or [] for no heights.",
     ("minimum", [[], [0], [0, 0], [0, 3], [10, 0, 2], [2, 0], [3, 0, 3],
                  [0, 4, 0, 1], [0, 1, 2, 3], [5, 0, 10, 8]]),
     ("maximum", [[], [0], [0, 0], [-3, 0], [0, -10, -8], [0, -2], [0, -3, 0],
                  [-4, 0, -4, -3], [-3, -2, -1, 0], [-5, -10, 0, -2]])),
    ("separator", "label", ["", "plain", "-", "--", "a-b-c", "ab---c", " -a- ", "x:y-z",
                            "North-East-6-B", "-x--"],
     "Replace {} hyphen in this string with a colon, leaving all other characters "
     "unchanged. Return the resulting string. With no hyphen, return the original.",
     ("only the first", ["", "plain", ":", ":-", "a:b-c", "ab:--c", " :a- ", "x:y:z",
                         "North:East-6-B", ":x--"]),
     ("every", ["", "plain", ":", "::", "a:b:c", "ab:::c", " :a: ", "x:y:z",
                "North:East:6:B", ":x::"])),
    ("weekend", "sales", [[], [3], [0, 2], [10, 0, 1], [1, 0, 9], [1, 2, 3, 4],
                          [-1, -5, -4], [5, 2, 5], [6, -3, 8, 1, 4], [8, 0, 10, 0, 9]],
     "The list contains integer net sales for consecutive days. Consider all "
     "windows of exactly two consecutive days. Return the {} two-day total. "
     "If there are fewer than two days, return 0.",
     ("smallest", [0, 0, 2, 1, 1, 3, -9, 7, 3, 8]),
     ("largest", [0, 0, 2, 10, 9, 7, -6, 7, 9, 10])),
    ("bin_label", "code", ["", "0", "ab", "X34", "12AB", "Z9Z9Z", "h ", "00", "123", "0000"],
     "Return the given string padded with the character '0' on the {} to a "
     "minimum length of four. Count spaces and leave longer strings unchanged.",
     ("right", ["0000", "0000", "ab00", "X340", "12AB", "Z9Z9Z", "h 00", "0000", "1230", "0000"]),
     ("left", ["0000", "0000", "00ab", "0X34", "12AB", "Z9Z9Z", "00h ", "0000", "0123", "0000"])),
    ("quality", "readings", [[], [0], [3, 7], [2, 8], [5, 5, 6], [9, 4, -1],
                             [7, 8, 7], [3, 1, 6, 4, 0], [-5, 3, 9, 7], [8, 8, 0, 2]],
     "A reading passes if it lies between 3 and 7 inclusive. From this list of "
     "integers return a list of the readings that {} the check. Preserve order "
     "and duplicates.",
     ("fail", [[], [0], [], [2, 8], [], [9, -1], [8], [1, 0], [-5, 9], [8, 8, 0, 2]]),
     ("pass", [[], [], [3, 7], [], [5, 5, 6], [4], [7, 7], [3, 6, 4], [3, 7], []])),
    ("motifs", "text", ["", "A", "AA", "AAA", "AAAAA", "ABAA", "BAAABAA", "aaAAA",
                        "AAAAA AAA", "A-A-A"],
     "Count occurrences of the exact substring 'AA' in the given string, {}. "
     "Scan left to right and return the count as an integer.",
     ("allowing overlaps", [0, 0, 1, 2, 4, 1, 3, 2, 6, 0]),
     ("using only nonoverlapping matches", [0, 0, 1, 1, 2, 1, 2, 1, 3, 0])),
)


def cases():
    """Produce fresh rows with adjacent contrast pairs in stable order."""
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
        case["id"] = f'u24-{case["suite"]}-{i:02d}'
    return rows


_READING = (
    ("recital", "My brother and I both played at the winter recital. I played the "
     "cello, and he played his old clarinet. Our piano teacher sat near "
     "the back so she could record us.",
     ("Which instrument did my brother play?", "clarinet"),
     ("Which instrument did I play?", "cello")),
    ("ferry", "The ferry company moved the morning sailing to Pier 12 while the old "
     "landing is being repaired. The afternoon sailing still leaves from Pier 7. "
     "You can buy tickets for either boat at the booth beside Pier 9.",
     ("Where does the morning sailing leave from?", "Pier 12"),
     ("Where can you board the afternoon ferry?", "Pier 7")),
    ("newsletter", "We're sending the spring newsletter to the printer on Friday. "
     "Please send photos to Mabel by Tuesday and short stories to Dev by Wednesday. "
     "Rina will check the proofs before lunch on Thursday.",
     ("Who should receive the short stories?", "Dev"),
     ("Who is checking the proofs?", "Rina")),
    ("seedlings", "For the classroom experiment, each team planted six beans. The "
     "plants near the window grew an average of 14 cm. The ones under a lamp grew "
     "11 cm on average, while the ones in the hall averaged just 6 cm.",
     ("How much did the plants under the lamp grow on average, including the unit?", "11 cm"),
     ("What was the average growth by the window, including the unit?", "14 cm")),
    ("parcel", "I split your order into two parcels so the ceramic bowl could travel "
     "in its own box. Its tracking code is BQ-729. The two linen towels went out "
     "yesterday under code BQ-792. Both parcels are on invoice 782.",
     ("What is the tracking code for the bowl?", "BQ-729"),
     ("Which code tracks the towels?", "BQ-792")),
    ("recipe", "I usually bake this cake with pears, but the market had none this "
     "week. I folded diced apples into the batter and scattered toasted almonds on "
     "top. A few raspberries went on each plate just before serving.",
     ("What did I scatter on top of the cake?", "toasted almonds"),
     ("What did I fold into the batter?", "diced apples")),
    ("studio", "For the rest of March, our pottery studio will open at 08:30 on "
     "weekdays. On Saturdays the doors open at 10:15. The first guided session "
     "starts at 11:00 every day except Sunday, when the studio is closed.",
     ("At what time does the first guided session start on Saturday?", "11:00"),
     ("What time does the studio open on weekdays?", "08:30")),
    ("field_trip", "Year Five will spend Friday at the Railway Museum. Meet outside "
     "the school library at eight for the coach ride. We'll have lunch at Willow "
     "Park and be back at the school gates by three.",
     ("Which park will the class visit for lunch?", "Willow Park"),
     ("What is the name of the museum on Friday's trip?", "Railway Museum")),
    ("pitch", "Our design team showed three cover ideas to the editor. She picked "
     "the lighthouse for the hardback and a sketch of the harbor for the paperback. "
     "We saved the sailboat for a poster to hang in the bookstore.",
     ("What did the editor choose for the hardback? Omit the article.", "lighthouse"),
     ("Which image did we save for the poster? Omit the article.", "sailboat")),
    ("hike", "At the fork, the trail marked with blue arrows climbs to Eagle Point. "
     "The path with yellow arrows follows the creek to Miller Falls. Both trails "
     "start at the visitor center and pass a picnic area before the fork.",
     ("Which destination is at the end of the yellow route?", "Miller Falls"),
     ("Where does the trail marked in blue lead?", "Eagle Point")),
    ("aquarium", "During the aquarium survey, Leila logged 27 seahorses in the "
     "main tank and 16 in the nursery. The staff had expected 20 in each tank, "
     "so she checked both counts again after lunch.",
     ("How many seahorses did Leila count in the nursery? Give the number.", "16"),
     ("How many did she record in the main tank? Give the number.", "27")),
    ("concert", "The town band will rehearse on 3 May in the church hall. Our "
     "first outdoor concert is set for 9 May, with 12 May reserved in case of "
     "rain. We'll announce any changes on the local radio station.",
     ("What date has been set aside for bad weather?", "12 May"),
     ("What is the date of the rehearsal?", "3 May")),
    ("bicycle", "I took my bike to Chen's shop after noticing a rattle. He "
     "tightened the rear rack and replaced the bell. The chain was in good shape, "
     "so he left it alone.",
     ("Which part did Chen replace? Omit the article.", "bell"),
     ("What did he tighten? Omit the article.", "rear rack")),
    ("library_sale", "At the library sale, cookbooks cost $4 each and travel guides "
     "were marked $2 each. I also saw a shelf of dictionaries for $5 apiece near "
     "the exit. The volunteers accepted cash only.",
     ("What was the price of one cookbook, including the currency symbol?", "$4"),
     ("How much was one dictionary, including the currency symbol?", "$5")),
    ("quilting", "Lucy's new quilt uses leftover fabric from three projects. The "
     "border is dark green, the center panel is pale yellow and the back is navy "
     "blue. She plans to give it to her aunt in June.",
     ("What color is the back of the quilt? Give the full shade.", "navy blue"),
     ("What color is the border? Give the full shade.", "dark green")),
    ("archive", "We moved the meeting notes from the blue binder to a folder "
     "called Team Decisions. The sketches are in Design Ideas, and the signed "
     "estimates are in a separate folder named Approved Project Costs.",
     ("Which folder contains the signed estimates?", "Approved Project Costs"),
     ("Which folder now holds the meeting notes?", "Team Decisions")),
    ("postcards", "On our train journey I bought postcards in Turin and wrote "
     "them during a long stop in Milan. We reached Verona just as the post office "
     "was closing, so I finally mailed the cards in Venice.",
     ("In which city did I buy the postcards?", "Turin"),
     ("Where did I mail the cards?", "Venice")),
    ("starwatch", "We watched the sky from the hill behind our school. Through "
     "the telescope I could see the rings of Saturn. My sister used binoculars to "
     "look at the Moon, and we both spotted Venus without any equipment.",
     ("What did we both see without equipment? Give its name.", "Venus"),
     ("Which planet did I observe through the telescope?", "Saturn")),
    ("robotics", "The robotics team built a cart for the science fair. Its "
     "wooden frame weighed 840 g, the battery weighed 320 g and the motor added "
     "another 180 g. We still had room for a small camera.",
     ("How much did the battery weigh? Include the unit.", "320 g"),
     ("What was the weight of the wooden frame? Include the unit.", "840 g")),
    ("book_club", "At our last book club meeting, we discussed The Clockmaker. "
     "Next month we'll read A Map of Winter. The librarian has also set aside "
     "copies of Across the Salt Flats for our summer break.",
     ("What is the full title of next month's book?", "A Map of Winter"),
     ("Which book did we discuss at the last meeting? Give the full title.", "The Clockmaker")),
)


def comprehension():
    """Return a separate paired reading set with one literal answer per question."""
    rows = []
    for pair, paragraph, *questions in _READING:
        for question, expected in questions:
            prompt = (f"{paragraph}\n\n{question} Copy only the exact answer from "
                      "the paragraph, without quotation marks or extra text.")
            rows.append(dict(id=f"u24-reading-{len(rows) + 1:02d}", suite="instruction",
                             pair=pair, form="literal", prompt=prompt, expected=expected))
    return rows
