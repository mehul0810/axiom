"""Frozen paired reading and arithmetic questions for Nano 2.8."""

# Passage, literal question, answer, calculation question, answer.
_MIXED = (
    (
        "The repair shop fixed 17 radios on Monday and 8 on Tuesday.",
        "How many radios did the shop fix on Tuesday?", "8",
        "How many radios did the shop fix over those two days?", "25",
    ),
    (
        "A shuttle left the station with 36 passengers. At the museum, 9 got off and nobody boarded.",
        "How many passengers left the station on the shuttle?", "36",
        "How many passengers stayed on the shuttle after the museum stop?", "27",
    ),
    (
        "Lea packed 6 seed trays with 8 pots in each tray. She also packed 5 empty watering cans.",
        "How many pots were in each tray?", "8",
        "How many pots did Lea pack altogether?", "48",
    ),
    (
        "For a tasting, each plate needs 4 slices of pear. Omar has 28 slices ready.",
        "How many slices does Omar have ready?", "28",
        "How many full plates can Omar make with these slices?", "7",
    ),
    (
        "Of the 45 seats in the hall, 12 were reserved for guests and another 7 for staff.",
        "How many seats were reserved for staff?", "7",
        "How many seats were left unreserved?", "26",
    ),
    (
        "The night shift logged 13 calls about deliveries, 6 about returns and 11 about billing. Each call had just one topic.",
        "How many calls concerned returns?", "6",
        "How many calls concerned either billing or deliveries?", "24",
    ),
    (
        "Each ticket costs 7 dollars. Finn bought 5 tickets and paid a single booking fee of 3 dollars.",
        "How many tickets did Finn buy?", "5",
        "How many dollars did Finn spend including the fee?", "38",
    ),
    (
        "There are 32 books on the top shelf and 19 books on the shelf below it.",
        "How many books are on the top shelf?", "32",
        "How many more books are on the top shelf than on the shelf below?", "13",
    ),
    (
        "A choir of 30 singers split into 6 equal groups for rehearsal. The pianist did not join a group.",
        "How many rehearsal groups were there?", "6",
        "How many singers were in each group?", "5",
    ),
    (
        "Ava walked the same 3 km trail every morning for 9 days.",
        "How many days did Ava walk the trail?", "9",
        "How many kilometres did Ava walk on the trail in all?", "27",
    ),
    (
        "The crew used 8 of the 44 tiles to patch the steps. They split all the remaining tiles equally among 4 landings.",
        "How many tiles did the crew have before patching the steps?", "44",
        "How many tiles went to each landing?", "9",
    ),
    (
        "In a survey, 21 people chose tea and 16 chose coffee. No one chose both.",
        "How many people chose coffee?", "16",
        "How many people chose one of these drinks?", "37",
    ),
    (
        "At dawn the tank held 68 litres of water. By noon it held 41 litres. The tank can hold 90 litres.",
        "How many litres were in the tank at noon?", "41",
        "How many fewer litres did the tank hold at noon than at dawn?", "27",
    ),
    (
        "A florist tied 36 stems into bunches of 9 stems apiece and put them in 2 buckets.",
        "How many stems did the florist use in all?", "36",
        "How many bunches did the florist tie?", "4",
    ),
    (
        "The recipe calls for 4 eggs per cake. Rina is making 7 cakes and has 10 eggs on hand.",
        "How many eggs does Rina have on hand?", "10",
        "How many more eggs must Rina get to make all the cakes?", "18",
    ),
    (
        "There are 11 rows of chairs in the balcony, with 6 chairs in every row.",
        "How many rows are in the balcony?", "11",
        "How many chairs are in the balcony?", "66",
    ),
    (
        "On the trip out, the ferry took 24 minutes. Coming back, it took 31 minutes. It waited at the dock for 15 minutes between crossings.",
        "How many minutes did the return crossing take?", "31",
        "How many minutes did the two crossings take together, excluding the wait?", "55",
    ),
    (
        "The club had 26 members at the end of May. During June, 9 joined and 4 left. There were no other changes.",
        "How many people joined during June?", "9",
        "How many members did the club have at the end of June?", "31",
    ),
    (
        "The red kite costs 15 dollars. The green one costs 23 dollars.",
        "How many dollars does the red kite cost?", "15",
        "How many dollars would I save by buying the red kite instead of the green one?", "8",
    ),
    (
        "At the pool, 5 lanes are open for lessons. The instructor assigned all 40 learners evenly across those lanes.",
        "How many lanes are open for lessons?", "5",
        "How many learners did the instructor assign to each lane?", "8",
    ),
    (
        "A tour guide carries 2 spare batteries for each of her 13 headsets. She also brings 4 maps.",
        "How many headsets does the guide have?", "13",
        "How many spare batteries does the guide carry?", "26",
    ),
    (
        "A school donated 18 blankets to the shelter and a hotel donated 30. The shelter divided them equally among 6 rooms.",
        "How many blankets did the hotel donate?", "30",
        "How many donated blankets went to each room?", "8",
    ),
    (
        "A printer finished 34 pages before lunch and another 27 after lunch.",
        "How many pages did the printer finish before lunch?", "34",
        "How many pages did the printer finish altogether?", "61",
    ),
    (
        "There are 3 pallets in the loading bay. Each carries 5 crates with 4 lamps in each crate.",
        "How many crates does each pallet carry?", "5",
        "How many lamps are on all the pallets combined?", "60",
    ),
    (
        "Nia needs 50 points to unlock a level. She has earned 38 points so far in 6 rounds.",
        "How many points has Nia earned so far?", "38",
        "How many more points does Nia need to unlock the level?", "12",
    ),
    (
        "One strip of ribbon is 72 cm long. Jo cut it into equal pieces 8 cm long without wasting any ribbon.",
        "How long in centimetres is each piece?", "8",
        "How many pieces did Jo cut from the strip?", "9",
    ),
    (
        "A coach ordered 12 shirts at 5 dollars each and got a discount of 8 dollars on the whole order.",
        "How many dollars did each shirt cost before the discount?", "5",
        "How many dollars did the shirts cost in total after the discount?", "52",
    ),
    (
        "On market day, Idris sold 9 baskets of peaches. Each basket weighed 4 kg including its contents.",
        "How many baskets did Idris sell?", "9",
        "What was the combined weight in kilograms of the filled baskets he sold?", "36",
    ),
    (
        "The mural uses 14 yellow squares, 18 blue squares and 7 black circles.",
        "How many yellow squares are in the mural?", "14",
        "How many squares are in the mural?", "32",
    ),
    (
        "The bakery made 48 rolls. It sold 3 bags of 8 rolls each and gave away 5 of the remaining rolls.",
        "How many rolls did the bakery give away?", "5",
        "How many of these rolls were neither sold nor given away?", "19",
    ),
    (
        "The trail sign lists Pine Lake at 7 km and Birch Pass at 22 km along the same path. Both distances are measured from the sign.",
        "How far in kilometres is Birch Pass from the sign?", "22",
        "How many kilometres farther along the path is Birch Pass than Pine Lake?", "15",
    ),
    (
        "A set of 6 matching mugs costs 54 dollars. The shop charges the same price for every mug, with no set discount.",
        "How many dollars does the set cost?", "54",
        "What is the price in dollars of a single mug?", "9",
    ),
    (
        "A park has 7 small picnic tables and 5 large ones. Each small table seats 4 people and each large table seats 6.",
        "How many people can sit at a large table?", "6",
        "How many people can sit at all the picnic tables at once?", "58",
    ),
    (
        "The bus runs 8 times each weekday. The route is 12 km long and the school week lasts 5 weekdays.",
        "How many times does the bus run each weekday?", "8",
        "How many runs does the bus make over the school week?", "40",
    ),
    (
        "Amina put 25 dollars in her travel fund in April and 19 dollars in May. She put a separate 6 dollars toward a gift.",
        "How many dollars did Amina put in her travel fund in May?", "19",
        "How many dollars did Amina put toward travel across both months?", "44",
    ),
    (
        "Each envelope holds 6 photos. Kai filled 8 envelopes and then took 2 photos out of every envelope.",
        "How many envelopes did Kai fill?", "8",
        "How many photos were still inside the envelopes altogether?", "32",
    ),
    (
        "A shipment was due to contain 75 bolts. The mechanic counted only 58 bolts when it arrived.",
        "How many bolts was the shipment supposed to contain?", "75",
        "How many bolts were missing from the shipment?", "17",
    ),
    (
        "The first 12 minutes of a 60-minute class are for warmup. The rest of the time is shared equally by 3 activities.",
        "How long in minutes is the warmup?", "12",
        "How many minutes does each activity get after the warmup?", "16",
    ),
    (
        "A hotel washes 84 towels in a day. A full load takes 14 towels and the washer has 3 settings.",
        "How many towels make up a full load?", "14",
        "How many full loads are needed to wash the day's towels?", "6",
    ),
    (
        "I bought 4 notebooks for 6 dollars each and a pen for 3 dollars. I paid with a 50-dollar bill.",
        "How many dollars did the pen cost?", "3",
        "How many dollars should I get back in change?", "23",
    ),
    (
        "A rectangular garden is 9 metres wide and 11 metres long.",
        "What is the length of the garden in metres?", "11",
        "What is the area of the garden in square metres?", "99",
    ),
    (
        "The morning train had 28 passengers in the front carriage, 15 in the middle and 20 in the rear.",
        "How many passengers were in the middle carriage?", "15",
        "How many passengers were in the front and rear carriages combined?", "48",
    ),
    (
        "In a relay, 4 runners each covered 6 laps. The team had a target of 35 laps.",
        "What was the team's target in laps?", "35",
        "How many laps short of the target did the team finish?", "11",
    ),
    (
        "A parcel weighs 46 grams on its own and 59 grams with the protective sleeve on.",
        "How many grams does the parcel weigh without the sleeve?", "46",
        "What does the sleeve alone weigh in grams?", "13",
    ),
    (
        "My sketchbook has 96 pages. I fill exactly 8 pages a week.",
        "How many pages does my sketchbook have?", "96",
        "At this pace, how many weeks does it take to fill the whole sketchbook from scratch?", "12",
    ),
    (
        "The theatre offered 3 shows on Saturday and 2 on Sunday. Each show had an audience of 17 people.",
        "How many shows were there on Sunday?", "2",
        "Counting each visit separately, how many audience visits were there over the weekend?", "85",
    ),
    (
        "A machine stamps 14 lids every minute. It ran for 5 minutes without a break.",
        "How many lids does the machine stamp in a minute?", "14",
        "How many lids did the machine stamp during the run?", "70",
    ),
    (
        "A jar started with 64 marbles. Leif shared them equally among 4 friends, then each friend gave 3 marbles back to Leif.",
        "How many marbles did each friend give back?", "3",
        "How many of the original marbles did each friend keep?", "13",
    ),
    (
        "There are 27 adult bicycles and 18 children's bicycles available for hire. The shed also holds 9 scooters.",
        "How many children's bicycles are available?", "18",
        "How many bicycles are available for hire in total?", "45",
    ),
    (
        "Drivers must return their vans with 40 litres of fuel. The gauge in Ben's van shows 16 litres. The tank has a capacity of 55 litres.",
        "How many litres of fuel must the van have on return?", "40",
        "How many litres should Ben add to reach the required amount exactly?", "24",
    ),
    (
        "Ren threaded 54 beads evenly onto 3 bracelets. She added 2 charms to each bracelet.",
        "How many beads did Ren use across all the bracelets?", "54",
        "How many beads and charms combined are on each finished bracelet?", "20",
    ),
    (
        "One roll of tape is enough to seal exactly 5 cartons. A packer needs to seal 65 cartons.",
        "How many cartons can a single roll seal?", "5",
        "How many rolls of tape will the packer need?", "13",
    ),
    (
        "The farm shop stocked 6 boxes of 9 apples each. After 14 apples sold, the rest went into bags of 5.",
        "How many apples were sold before bagging?", "14",
        "How many full bags did the shop make from the remaining apples?", "8",
    ),
    (
        "Each of the 8 dancers needs 3 costume changes during a show that lasts 75 minutes.",
        "How many dancers are in the show?", "8",
        "Counting every dancer's changes separately, how many costume changes are needed in all?", "24",
    ),
    (
        "Mira earned 36 tokens in the first game, spent 15 at the prize counter and earned 8 in the next game. She started with none.",
        "How many tokens did Mira spend?", "15",
        "How many tokens did Mira have after the second game?", "29",
    ),
    (
        "A reading room has space for 80 visitors. Right now 52 visitors are inside, including 13 students.",
        "How many visitors are inside the reading room now?", "52",
        "How many more visitors would it take to fill the room exactly?", "28",
    ),
    (
        "The kitchen has 33 plain buns and 27 sesame buns. The staff will pack all the buns with exactly 4 in each box. The types can be mixed.",
        "How many plain buns are there?", "33",
        "How many full boxes will the kitchen fill?", "15",
    ),
    (
        "A ladder has 12 rungs. A painter applies 3 strips of grip tape to every rung.",
        "How many strips go on a single rung?", "3",
        "How many strips does the painter use on the ladder?", "36",
    ),
    (
        "The book club has 55 copies of a novel to share equally among 5 branches. The novel has 18 chapters.",
        "How many branches will share the books?", "5",
        "How many copies will each branch receive?", "11",
    ),
    (
        "The hall has 10 rows of 8 seats. Organisers blocked off 6 seats for equipment and sold 59 tickets. Each ticket is for a different seat.",
        "How many seats did the organisers block off?", "6",
        "How many seats were still available to sell?", "15",
    ),
)

# Passage, first question, answer, second question, answer.
_LANGUAGE = (
    (
        "At the harbour office, ask for Priya. She keeps the spare keys in the blue drawer.",
        "Who should I ask for at the office?", "Priya",
        "What colour is the drawer holding the keys?", "blue",
    ),
    (
        "The west gate closes at dusk. Cyclists can still enter through the east gate until midnight.",
        "Which gate closes at dusk? Give its two-word name.", "west gate",
        "Until when can cyclists use the east gate?", "midnight",
    ),
    (
        "Our book for March is called Paper Moons. In April we will read Quiet Water.",
        "What is the title of the April book?", "Quiet Water",
        "What is the title of the March book?", "Paper Moons",
    ),
    (
        "The pottery class meets on Fridays at Linden Hall. Aprons are provided.",
        "On which day does the class meet?", "Fridays",
        "What is the instructor's name?", "unknown",
    ),
    (
        "The parcel was addressed to Sia but delivered to Noah. He signed for it at reception.",
        "What is the name of the person who signed for the parcel?", "Noah",
        "Who was the intended recipient?", "Sia",
    ),
    (
        "New volunteers should wear gloves when sorting donations and goggles when cutting wire.",
        "What should volunteers wear when cutting wire?", "goggles",
        "What should they wear when sorting donations?", "gloves",
    ),
    (
        "The noon train from Bristol to York will stop briefly at Derby.",
        "In which city does the train begin its journey?", "Bristol",
        "Where is the brief stop?", "Derby",
    ),
    (
        "The winning photograph shows a heron standing in fog. The judges praised its composition.",
        "Which bird appears in the photograph?", "heron",
        "Who took the photograph?", "unknown",
    ),
    (
        "A leak forced the library to move story hour from the basement to the courtyard.",
        "Where was story hour originally going to take place? Give one noun.", "basement",
        "Where will story hour take place now? Give one noun.", "courtyard",
    ),
    (
        "The weather log says Monday was windy, Tuesday was dry and Wednesday was foggy.",
        "Which day does the log describe as dry?", "Tuesday",
        "How does the log describe Wednesday?", "foggy",
    ),
    (
        "I ordered a jacket in navy, but the label on the one that arrived says olive.",
        "Which colour does the label name?", "olive",
        "Which colour did I request?", "navy",
    ),
    (
        "For help with invoices, contact the finance team. For account access, contact the support desk.",
        "Which two-word group name is given for help with account access?", "support desk",
        "Which two-word group name is given for help with invoices?", "finance team",
    ),
    (
        "Friday's concert has moved to Maple Park. Tickets bought for the original venue are still valid.",
        "What was the name of the original venue?", "unknown",
        "What is the new venue called?", "Maple Park",
    ),
    (
        "The keeper feeds the otters before breakfast and the penguins after lunch.",
        "Which animals eat after lunch?", "penguins",
        "Which animals eat before breakfast?", "otters",
    ),
    (
        "The old ferry was named Dawn. Its replacement, Aurora, made its first crossing in June.",
        "What is the replacement ferry called?", "Aurora",
        "In which month did the replacement first sail across?", "June",
    ),
    (
        "Please put the compass in the side pocket and the torch in the front pocket.",
        "Which item belongs in the front pocket?", "torch",
        "Which item belongs in the side pocket?", "compass",
    ),
    (
        "The first speaker, Marta, discussed housing. The next speaker, Luis, discussed transport.",
        "Which topic did Marta discuss?", "housing",
        "Who spoke about transport?", "Luis",
    ),
    (
        "The museum lends wheelchairs at the entrance. Lockers are beside the cafe.",
        "Where in the museum can visitors borrow a wheelchair? Give the location as one noun.", "entrance",
        "How much does a locker cost to rent?", "unknown",
    ),
    (
        "We used cedar for the frame and pine for the shelves. The handles are brass.",
        "What material are the handles made of?", "brass",
        "Which wood did we use for the frame?", "cedar",
    ),
    (
        "The visitor badge has a triangle on it. Staff wear badges with a circle, while contractors have a star.",
        "Which shape marks a staff badge?", "circle",
        "Which shape identifies a contractor?", "star",
    ),
)


def cases():
    """Return fresh records, keeping both questions about a passage adjacent."""
    records = []
    for section, rows, tasks, rule in (
        ("mixed", _MIXED, ("extraction", "calculation"), "Answer with digits only."),
        (
            "language", _LANGUAGE, ("language", "language"),
            "Copy the short answer exactly from the passage without quotation marks. Use one word or a full name or title. "
            "If the passage does not give the answer, reply unknown.",
        ),
    ):
        for number, (passage, question_a, answer_a, question_b, answer_b) in enumerate(rows, 1):
            pair = f"unseen28-{section}-{number:02d}"
            for suffix, task, question, answer in (
                ("a", tasks[0], question_a, answer_a),
                ("b", tasks[1], question_b, answer_b),
            ):
                records.append({
                    "id": f"{pair}-{suffix}",
                    "pair": pair,
                    "section": section,
                    "task": task,
                    "suite": "instruction",
                    "form": "literal",
                    "prompt": f"{passage}\n{question}\n{rule}",
                    "expected": answer,
                })
    return records
