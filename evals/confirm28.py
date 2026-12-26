"""Paired literal retrieval and calculation prompts for an independent assessment."""

# Each entry holds a shared passage, two question/answer pairs and a response rule.
_ITEMS = (
    (
        "A nursery has 14 maple seedlings and 9 pear seedlings ready to sell. There are also 6 empty pots.",
        "How many pear seedlings are ready to sell?", "9",
        "How many maple and pear seedlings are ready to sell altogether?", "23",
        "Reply with digits only.",
    ),
    (
        "The festival committee printed 48 posters. A group of 5 volunteers put up 17 of them downtown and kept the rest for later.",
        "How many posters did the committee print?", "48",
        "How many of the printed posters were still waiting to be put up after that?", "31",
        "Write only the number in digits.",
    ),
    (
        "At the library, each of 6 shelves holds 8 atlases. A nearby cart holds 11 dictionaries.",
        "How many shelves hold atlases?", "6",
        "How many atlases are on those shelves in total?", "48",
        "Give just the answer in digits.",
    ),
    (
        "Lina used all 56 of her wooden beads to make 7 bracelets with the same number of beads on each.",
        "How many wooden beads did Lina use?", "56",
        "How many beads went on each bracelet?", "8",
        "Return only the number.",
    ),
    (
        "The farm stand received a delivery of 4 crates of peaches. Each crate held 15 peaches. Mo set aside the 8 bruised peaches.",
        "How many peaches did Mo set aside?", "8",
        "How many unbruised peaches were in the delivery?", "52",
        "Answer in digits only.",
    ),
    (
        "For the concert, 2 conductors led a band of 21 students and a choir of 13 other students.",
        "How many students sang in the choir?", "13",
        "How many students performed in the band and choir combined?", "34",
        "Supply the number alone, using digits.",
    ),
    (
        "Ravi is cycling a route that covers 85 kilometers. By lunch he has ridden 32 kilometers and taken 3 breaks.",
        "How many kilometers has Ravi ridden by lunch?", "32",
        "When Ravi stops for lunch, how many kilometers of the route are left?", "53",
        "Respond with digits only.",
    ),
    (
        "A baker puts 9 muffins on each tray. She fills 5 trays and prices the muffins at 2 dollars apiece.",
        "How many dollars does a muffin cost?", "2",
        "How many muffins are on the filled trays altogether?", "45",
        "Give only the number.",
    ),
    (
        "The league formed 6 teams of equal size from all 78 registered players. It also hired 4 referees.",
        "How many referees did the league hire?", "4",
        "How many players were on each team?", "13",
        "Use only digits for your answer.",
    ),
    (
        "The hall already held 18 stools. Jo brought in 24 more from storage and arranged all the stools in 6 equal rows.",
        "How many stools did Jo bring in from storage?", "24",
        "How many stools did Jo put in each row?", "7",
        "Reply with the number only.",
    ),
    (
        "At the fair gate, staff collected 46 blue tickets before noon and 27 yellow tickets after noon. Those were all the tickets they collected that day.",
        "How many blue tickets did staff collect before noon?", "46",
        "How many tickets did staff collect that day?", "73",
        "Return only digits.",
    ),
    (
        "A seal and a penguin arrived at the aquarium 7 months ago. The seal weighs 92 kilograms and the penguin weighs 24 kilograms.",
        "How many months ago did the animals arrive?", "7",
        "How many kilograms heavier is the seal than the penguin?", "68",
        "Write the number only.",
    ),
    (
        "The costume crew needs 3 silver buttons per jacket for a school play. The cast will wear 14 jackets and 10 hats.",
        "How many hats will the cast wear?", "10",
        "How many silver buttons does the crew need for all the jackets?", "42",
        "Give the answer as digits only.",
    ),
    (
        "Nell read all 96 pages of a book over 8 evenings. She read the same number of pages each evening and spent 20 minutes on each session.",
        "How many pages were in the book?", "96",
        "How many pages did Nell read per evening?", "12",
        "Answer with just the number.",
    ),
    (
        "A potter fired 65 cups, but 5 cracked in the kiln. She packed all the unbroken cups into cartons of 6 cups each.",
        "How many cups cracked in the kiln?", "5",
        "How many cartons did the potter fill with unbroken cups?", "10",
        "Reply using digits alone.",
    ),
    (
        "The red trail runs for 850 meters to a bridge. The blue trail runs for 650 meters from the bridge to a waterfall.",
        "How many meters long is the blue trail?", "650",
        "How many meters will a hiker walk by following the entire red trail and then the entire blue trail?", "1500",
        "Write only digits, without commas.",
    ),
    (
        "The ferry has 120 passenger seats. On the morning crossing, 86 of those seats were occupied.",
        "How many passenger seats does the ferry have?", "120",
        "How many passenger seats were empty on the morning crossing?", "34",
        "Give just the number in digits.",
    ),
    (
        "Saul practiced the cello for 25 minutes a day for 8 days. His sister practiced piano for 12 minutes a day.",
        "For how many days did Saul practice the cello?", "8",
        "How many minutes did Saul spend practicing the cello over that period?", "200",
        "Respond with only the number.",
    ),
    (
        "A printer supplied 9 menus for a total of 63 dollars. Each menu cost the same amount.",
        "How many menus did the printer supply?", "9",
        "How many dollars did each menu cost?", "7",
        "Use digits only.",
    ),
    (
        "At noon a cafe had 17 clean mugs on the counter. A staff member then put 4 racks on the counter beside them, each holding 9 clean mugs.",
        "How many clean mugs were on the counter at noon?", "17",
        "How many clean mugs were then on the counter, including those in the racks?", "53",
        "Return just the number in digits.",
    ),
    (
        "On a mural, Inez painted 15 stars, 12 dots and 19 moons.",
        "How many dots did Inez paint?", "12",
        "How many stars and moons did Inez paint in all?", "34",
        "Answer in digits only.",
    ),
    (
        "Kai set a goal of scoring 64 points this season. So far Kai has scored 58 points and made 9 assists.",
        "How many points was Kai aiming for?", "64",
        "How many more points does Kai need to reach the goal?", "6",
        "Reply with the number alone.",
    ),
    (
        "A gardener bought 11 packets of basil seeds for 4 dollars per packet. Each packet contained 12 seeds.",
        "How many seeds were in each packet?", "12",
        "How many basil seeds did the gardener buy altogether?", "132",
        "Give only digits as your answer.",
    ),
    (
        "A tailor started with 45 meters of cloth and used it all to make 5 banners. Each banner took the same length of cloth.",
        "How many meters of cloth did the tailor start with?", "45",
        "How many meters of cloth went into each banner?", "9",
        "Write only the number.",
    ),
    (
        "A mountain lodge had 97 logs in its woodshed. For 7 nights the caretaker took 8 logs each night from the shed. No other logs went in or out.",
        "How many logs did the caretaker take each night?", "8",
        "How many logs were left in the shed after the last of those nights?", "41",
        "Respond in digits only.",
    ),
    (
        "A ranger counted 38 deer in a meadow and spotted 16 different deer near a creek.",
        "How many deer did the ranger spot near the creek?", "16",
        "How many deer did the ranger see across both locations?", "54",
        "Return the number only.",
    ),
    (
        "A spool held 74 meters of wire. An electrician cut off 28 meters to install 4 lamps.",
        "How many meters of wire did the electrician cut off?", "28",
        "How many meters of wire remained on the spool?", "46",
        "Use only digits in your reply.",
    ),
    (
        "Each car of a train has 18 windows on its left side. The train consists of 7 cars.",
        "How many cars make up the train?", "7",
        "How many windows are on the left side of all the cars combined?", "126",
        "Answer with the number only.",
    ),
    (
        "A photographer split 84 prints evenly among 4 albums. Each album had 30 blank pages before she started.",
        "How many blank pages did each album have at the start?", "30",
        "How many prints did the photographer put in each album?", "21",
        "Give your answer in digits only.",
    ),
    (
        "Mira bought 3 notebooks for 7 dollars each and 2 pens for 4 dollars each.",
        "How many dollars did a single pen cost?", "4",
        "How many dollars did Mira spend on notebooks and pens combined?", "29",
        "Reply with just the number.",
    ),
    (
        "An archive received 126 letters on Monday, 45 on Tuesday and 18 on Wednesday.",
        "How many letters arrived on Tuesday?", "45",
        "How many letters arrived from Monday through Wednesday in total?", "189",
        "Return digits only.",
    ),
    (
        "During a game, Del earned 112 tokens. He traded 37 of them for a puzzle.",
        "How many tokens did Del trade for the puzzle?", "37",
        "How many of the tokens he earned did Del have left after the trade?", "75",
        "Write just the number.",
    ),
    (
        "The theater has 13 rows of 16 seats each. Admission costs 9 dollars.",
        "How many rows of seats are in the theater?", "13",
        "How many seats are there in the theater altogether?", "208",
        "Answer using digits alone.",
    ),
    (
        "Omar planted all 88 of his tulip bulbs in straight rows, putting 8 bulbs in each row.",
        "How many tulip bulbs did Omar plant in all?", "88",
        "How many rows of tulips did Omar plant?", "11",
        "Give only the number in your reply.",
    ),
    (
        "A truck carried 114 bottles of juice, all packed in full boxes of 6 bottles each. At the first stop the driver unloaded 5 boxes.",
        "How many boxes did the driver unload at the first stop?", "5",
        "How many boxes of juice remained on the truck after the first stop?", "14",
        "Reply with digits only.",
    ),
    (
        "A cook used 275 grams of flour for pasta and 125 grams for bread. The bread took 40 minutes to bake.",
        "How many grams of flour did the cook use for pasta?", "275",
        "How many grams of flour did the cook use for pasta and bread together?", "400",
        "Provide only the number.",
    ),
    (
        "A charity hopes to collect 300 blankets by winter. It now has 234 blankets from 19 donors.",
        "How many donors have contributed blankets?", "19",
        "How many more blankets does the charity need to meet its goal?", "66",
        "Use digits only for the answer.",
    ),
    (
        "For a wildlife survey, 12 cameras each took 15 photographs. The crew worked at 3 lakes.",
        "How many photographs did each camera take?", "15",
        "How many photographs did all the cameras take in total?", "180",
        "Respond with the number alone.",
    ),
    (
        "At a workshop, 96 people sat at tables, with 6 people at each occupied table. Another 2 people stood by a screen.",
        "How many people sat at each occupied table?", "6",
        "How many tables had people seated at them?", "16",
        "Write your answer using digits only.",
    ),
    (
        "A bookshop sold 36 hardcovers in the morning. In the afternoon it sold 12 fewer hardcovers than it had sold that morning.",
        "How many hardcovers did the bookshop sell in the morning?", "36",
        "How many hardcovers did the bookshop sell over the morning and afternoon combined?", "60",
        "Give just the number.",
    ),
)


def cases():
    """Return a fresh ordered list with retrieval first in every pair."""
    result = []
    for index, (passage, lookup, fact, question, answer, instruction) in enumerate(_ITEMS, 1):
        pair = f"confirm28-{index:02d}"
        for task, ask, expected in (
            ("extraction", lookup, fact),
            ("calculation", question, answer),
        ):
            result.append({
                "id": f"{pair}-{task}",
                "pair": pair,
                "section": "mixed",
                "task": task,
                "suite": "instruction",
                "form": "literal",
                "prompt": f"{passage}\n{ask}\n{instruction}",
                "expected": expected,
            })
    return result
