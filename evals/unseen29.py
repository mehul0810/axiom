"""Two fixed, independently written packets. Each adjacent pair shares context."""


def _fresh(ask, numbers, python):
    ask(
        "The foyer clock is fast. The clock in the kitchen keeps good time.",
        "Where is the fast clock? Give only the room name.", "foyer",
        "Which room has the reliable clock? Give only the room name.", "kitchen",
    )
    ask(
        "Nora handed her spare key to Ivo. He took it straight to June.",
        "Who carried the key to June? Give just a name.", "Ivo",
        "Whose spare key was it? Give just a name.", "Nora",
    )
    ask(
        "We had booked the ferry for Friday. A storm pushed our crossing back to Sunday.",
        "Which day was the crossing originally booked for? Reply with the day alone.", "Friday",
        "When are we crossing now? Reply with the day alone.", "Sunday",
    )
    ask(
        "If the gate sticks, ring the bell. Otherwise, walk through and knock.",
        "The gate swings open. What should I do after walking through? One verb only.", "knock",
        "The gate is stuck. Copy the verb for my next action.", "ring",
    )
    ask(
        "On my way home I stopped at the bakery, then the bank, then the park.",
        "Which stop came immediately before the bank? Give the noun alone.", "bakery",
        "Which stop came immediately after the bank? Give the noun alone.", "park",
    )
    ask(
        "Ada ordered soup for lunch. The receipt gives no price. Use unknown for missing details.",
        "What did Ada order? Give one word.", "soup",
        "How much did Ada pay? Give one word.", "unknown",
    )
    ask(
        "Tariq kept the old suitcase but replaced the backpack. Both were blue.",
        "Which item did Tariq keep? Answer with just the noun.", "suitcase",
        "Which item got replaced? Answer with just the noun.", "backpack",
    )
    ask(
        "The desk drawer holds a map and a pen. The map is torn. The pen is dry.",
        "Copy only the adjective describing the pen.", "dry",
        "Copy only the adjective describing the map.", "torn",
    )
    ask(
        "Vik is taller than Mei. Sol is shorter than Mei.",
        "Who is tallest of the three? Name only.", "Vik",
        "Who is shortest of the three? Name only.", "Sol",
    )
    ask(
        "Packing list for camp: towel, socks, torch, mug.",
        "Copy only the second item.", "socks",
        "Copy only the last item.", "mug",
    )
    ask(
        "The coach leaves from Oak Square and ends its run at Harbor Road.",
        "Copy the full starting point without punctuation.", "Oak Square",
        "Copy the full end point without punctuation.", "Harbor Road",
    )
    ask(
        "Milo saw a fox at dusk. Nothing else is recorded. If the note doesn't say, reply unknown.",
        "What animal did Milo see? One word only.", "fox",
        "In what town did Milo see it? One word only.", "unknown",
    )
    ask(
        "Please leave clean cups upstairs and bring dirty ones downstairs.",
        "I have a washed cup. Which way should it go? Reply upstairs or downstairs.", "upstairs",
        "I have a used, unwashed cup. Which way should it go? Reply upstairs or downstairs.", "downstairs",
    )
    ask(
        "Luz said the attic was chilly. Ravi disagreed and called it warm.",
        "Who thought the attic was cold? Just the name.", "Luz",
        "Who described the attic as warm? Just the name.", "Ravi",
    )
    ask(
        "Our red kite snagged a branch. We flew the yellow kite instead.",
        "Which color kite got caught? Only the color.", "red",
        "Which color kite did we fly in its place? Only the color.", "yellow",
    )
    ask(
        "Bring a pencil to every class except art. For art bring charcoal instead.",
        "What do I bring to history? Use one word from the note.", "pencil",
        "What do I bring to art? Use one word from the note.", "charcoal",
    )
    ask(
        "The gardener planted mint beside the path and basil beside the fence.",
        "Which herb grows by the fence? One word.", "basil",
        "Which herb grows by the path? One word.", "mint",
    )
    ask(
        "A note on the parcel reads: From Sal, for Jo. Use unknown if the note doesn't tell you.",
        "Who should receive the parcel? Just the name.", "Jo",
        "Who delivered the parcel? Just the name.", "unknown",
    )
    ask(
        "Staff may use the lift. Visitors must take the stairs.",
        "Can a visiting tourist use the lift? Answer yes or no.", "no",
        "Can a staff member use the lift? Answer yes or no.", "yes",
    )
    ask(
        "The library lent us a globe. We lent the library a projector.",
        "What did we borrow? Copy one noun.", "globe",
        "What did the library borrow from us? Copy one noun.", "projector",
    )

    numbers(
        "The first bus carried 47 riders and the second carried 38.",
        "How many rode the first bus?", "47",
        "How many rode the two buses in total?", "85",
    )
    numbers(
        "A spool held 126 metres of wire before I cut off 49 metres.",
        "How many metres did I cut off?", "49",
        "How many metres remained on the spool?", "77",
    )
    numbers(
        "A tray has 14 rows of 12 muffins each.",
        "How many muffins are in each row?", "12",
        "How many muffins are on the tray?", "168",
    )
    numbers(
        "A club split 156 badges equally among 6 teams.",
        "How many badges did the club distribute in total?", "156",
        "How many badges did each team get?", "26",
    )
    numbers(
        "We shelved 238 books before lunch and 175 after lunch.",
        "How many books did we shelve after lunch?", "175",
        "How many books did we shelve altogether?", "413",
    )
    numbers(
        "The hall has 350 seats. There are 184 seats in use.",
        "How many seats does the hall have?", "350",
        "How many seats are empty?", "166",
    )
    numbers(
        "There are 23 cabins with 4 beds apiece.",
        "How many cabins are there?", "23",
        "How many beds are there in all?", "92",
    )
    numbers(
        "A potter packed 288 tiles into boxes of 12 with none left over.",
        "How many tiles go in a box?", "12",
        "How many boxes did the potter fill?", "24",
    )
    numbers(
        "We picked 96 pears on Monday and 87 pears on Tuesday.",
        "How many pears were picked on Monday?", "96",
        "How many pears were picked over both days?", "183",
    )
    numbers(
        "My camera had room for 203 photos. I took 68 photos without deleting any.",
        "How many photos did I take?", "68",
        "How many more photos can I take?", "135",
    )
    numbers(
        "It took 58 minutes to reach the lake and 64 minutes to get back.",
        "How many minutes did the return trip take?", "64",
        "How many minutes did the two journeys take combined?", "122",
    )
    numbers(
        "We printed 512 tickets and sold 267 of them.",
        "How many tickets were printed?", "512",
        "How many tickets went unsold?", "245",
    )

    python(
        "Printout only. What does this Python code print?",
        "word = 'planet'\nprint(word[:3])", "pla",
        "word = 'planet'\nprint(word[3:])", "net",
    )
    python(
        "What number does Python print? Give only that number.",
        "x = 17\nprint(x // 5)", "3",
        "x = 17\nprint(x % 5)", "2",
    )
    python(
        "Trace this Python loop. Return only the output.",
        "n = 0\nfor i in range(1, 5):\n    n += i\nprint(n)", "10",
        "n = 0\nfor i in range(1, 5, 2):\n    n += i\nprint(n)", "4",
    )
    python(
        "Give only the text printed by Python, without quotes.",
        "a = ['oak', 'elm']\na.append('ash')\nprint(a[-1])", "ash",
        "a = ['oak', 'elm']\na.append('ash')\nprint(a[-2])", "elm",
    )
    python(
        "Fill the Python blank with one of min, max, sum. Return only the missing name.",
        "print(___([8, 3, 6]))  # must print 3", "min",
        "print(___([8, 3, 6]))  # must print 17", "sum",
    )
    python(
        "Return just the single nonnegative digit that fills the Python blank.",
        "print('swift'[___])  # must print w", "1",
        "print('swift'[___])  # must print t", "4",
    )
    python(
        "Choose either upper or lower to fill the Python blank. Return the method name alone.",
        "print('TeA'.___())  # must print TEA in capitals", "upper",
        "print('TeA'.___())  # must print tea in small letters", "lower",
    )
    python(
        "Complete this Python line using +, - or *. Answer with the operator only.",
        "print(9 ___ 4)  # must print 5", "-",
        "print(9 ___ 4)  # must print 36", "*",
    )


def _confirm(ask, numbers, python):
    ask(
        "During rehearsal the violin drowned out the flute. The director asked the louder instrument to play softly.",
        "Which instrument was asked to play softly? One noun.", "violin",
        "Which instrument was hard to hear? One noun.", "flute",
    )
    ask(
        "Ari texted Bea, 'I left my scarf in your car.'",
        "Whose car is mentioned? Write only a name.", "Bea",
        "Who owns the scarf? Write only a name.", "Ari",
    )
    ask(
        "The studio moved from Mill Lane to Birch Row in April. The old sign still points to Mill Lane.",
        "Where should a new customer go? Copy the two-word street name.", "Birch Row",
        "Where does the outdated sign send customers? Copy the two-word street name.", "Mill Lane",
    )
    ask(
        "A steady lamp means ready, a blinking lamp means charging, and a dark lamp means off.",
        "My lamp keeps flashing. Give its status in one word from the guide.", "charging",
        "My lamp stays lit without flashing. Give its status in one word from the guide.", "ready",
    )
    ask(
        "The concert poster lists a harp solo by Nia. For any fact absent from the poster write unknown.",
        "Where is the performance? Respond in one word.", "unknown",
        "What instrument is featured? Respond in one word.", "harp",
    )
    ask(
        "The rack held a plain shirt, a spotted shirt and a striped shirt. All were cotton except the striped one, which was linen.",
        "What fabric was the plain shirt on the rack made of? Material only.", "cotton",
        "What fabric was the striped shirt made of? Material only.", "linen",
    )
    ask(
        "We ran out of butter, so Dad baked the cake with oil. He kept the sugar in the recipe.",
        "What ingredient did Dad use as a substitute? Give just its name.", "oil",
        "Which ingredient needed replacing? Give just its name.", "butter",
    )
    ask(
        "At dawn the tide covered the steps. By noon they were visible again.",
        "When were the steps underwater? Copy the time word.", "dawn",
        "By what time could we see the steps again? Copy the time word.", "noon",
    )
    ask(
        "Mara designed the cover for a book written by Ken and translated by Dev.",
        "Who wrote the original text? A single name, please.", "Ken",
        "Who put the text into another language? A single name, please.", "Dev",
    )
    ask(
        "A lost dog has a brass tag engraved Pip. Reply unknown when the description gives no answer.",
        "What breed is the dog? One word, please.", "unknown",
        "What is engraved on its tag? One word, please.", "Pip",
    )
    ask(
        "For a refund, show a receipt. For an exchange, show the item's label.",
        "I want a different size. Which proof do I show? Write one noun.", "label",
        "I want my money back. Which proof do I show? Write one noun.", "receipt",
    )
    ask(
        "Our cat hid under the sofa because the vacuum startled her. A treat coaxed her out.",
        "What scared the cat? Give the object in one word.", "vacuum",
        "What drew the cat out? Give the object in one word.", "treat",
    )
    ask(
        "The marina is north of the pier. The campsite is south of the pier.",
        "Starting at the pier, which direction leads to the marina? Direction only.", "north",
        "Starting at the pier, which direction leads to the campsite? Direction only.", "south",
    )
    ask(
        "In the minutes, a tick means approved and a cross means rejected. The garden got a cross and the pond got a tick.",
        "Give the garden decision as approved or rejected.", "rejected",
        "Give the pond decision as approved or rejected.", "approved",
    )
    ask(
        "Jules will host the picnic unless it rains. If it rains, Tess will host indoors.",
        "The forecast came true and it rained. Name the host only.", "Tess",
        "It stayed dry all day. Name the host only.", "Jules",
    )
    ask(
        "The label says this jam contains plums and ginger. Write unknown if a detail is missing.",
        "What fruit is in the jam? Copy the plural noun.", "plums",
        "Which company made the jam? Give a one-word answer.", "unknown",
    )
    ask(
        "The cheese is in the cooler. The cooler is in the van. The van is in the garage.",
        "What directly contains the cheese? Reply with one noun.", "cooler",
        "What directly contains the cooler? Reply with one noun.", "van",
    )
    ask(
        "The twins are Lin and Bo. Both can swim, but neither can skate.",
        "How many twins can skate? Reply zero, one or two.", "zero",
        "How many twins can swim? Reply zero, one or two.", "two",
    )
    ask(
        "Our plan was for me to wash the bowls and Uma to dry them. In the end we swapped jobs.",
        "Who actually washed the bowls? Reply I or Uma.", "Uma",
        "Who actually dried the bowls? Reply I or Uma.", "I",
    )
    ask(
        "As soon as the paint dries, sand it lightly. After sanding, polish the surface.",
        "The paint has just dried. Give the next verb in its base form.", "sand",
        "I just finished sanding. Give the next verb in its base form.", "polish",
    )

    numbers(
        "A hiking route begins at kilometre marker 58 and ends at marker 143 on the same road.",
        "What is the ending marker number?", "143",
        "What is the distance between those markers in kilometres?", "85",
    )
    numbers(
        "Every hour contains 60 minutes. The recording lasts 3 hours.",
        "How many minutes make an hour?", "60",
        "How many minutes long is the recording?", "180",
    )
    numbers(
        "A shop took 95 dollars after applying a discount of 37 dollars.",
        "How many dollars did the buyer actually pay?", "95",
        "What was the price in dollars before the discount?", "132",
    )
    numbers(
        "A cyclist travelled 144 kilometres in 8 hours at a constant speed.",
        "How many hours did the ride last?", "8",
        "How many kilometres did the cyclist cover per hour?", "18",
    )
    numbers(
        "A scale reads 725 grams with rice in a container that weighs 168 grams empty.",
        "How many grams does the empty container weigh?", "168",
        "How many grams does the rice alone weigh?", "557",
    )
    numbers(
        "A rectangular lawn measures 32 metres by 15 metres.",
        "How many metres long is the longer side?", "32",
        "What is the lawn's area in square metres?", "480",
    )
    numbers(
        "The winning score was 416 points. The runner-up trailed by 89 points.",
        "What was the winning margin in points?", "89",
        "How many points did the runner-up earn?", "327",
    )
    numbers(
        "A recipe needs 375 grams of flour to make 15 identical rolls.",
        "How many grams of flour does the whole recipe call for?", "375",
        "How many grams of flour go into each roll?", "25",
    )
    numbers(
        "The next train leaves 46 minutes after the previous one. The previous train left 19 minutes ago.",
        "How many minutes separate the departures?", "46",
        "How many minutes until the next departure?", "27",
    )
    numbers(
        "A tailor needs 28 centimetres of ribbon for each of 13 hats.",
        "How many hats is the tailor making?", "13",
        "How many centimetres of ribbon does the tailor need?", "364",
    )
    numbers(
        "An elevator can carry 640 kilograms. Each crate weighs 32 kilograms.",
        "What is the weight limit in kilograms?", "640",
        "What is the maximum number of crates it can carry with no other load?", "20",
    )
    numbers(
        "A seedling was 67 millimetres tall before growing another 56 millimetres.",
        "How many millimetres did it grow?", "56",
        "How tall is it now in millimetres?", "123",
    )

    python(
        "Read the Python dictionary lookup. Reply with the printed word alone.",
        "d = {'east': 'sea', 'west': 'hill'}\nprint(d.get('west', 'plain'))", "hill",
        "d = {'east': 'sea', 'west': 'hill'}\nprint(d.get('north', 'plain'))", "plain",
    )
    python(
        "What does this Python expression print? Write the digits alone.",
        "print(len('red red blue gold'.split()))", "4",
        "print(len(set('red red blue gold'.split())))", "3",
    )
    python(
        "Which word appears on screen when this Python runs? No quotes.",
        "n = 6\nprint('go' if n > 6 else 'wait')", "wait",
        "n = 6\nprint('go' if n >= 6 else 'wait')", "go",
    )
    python(
        "Read the Python function and return the printed integer alone.",
        "def scale(x, factor=3):\n    return x * factor\nprint(scale(7))", "21",
        "def scale(x, factor=3):\n    return x * factor\nprint(scale(7, 5))", "35",
    )
    python(
        "Supply only the missing Python keyword, either break or continue.",
        "for n in [1, 2, 3]:\n    if n == 2:\n        ___\n    print(n)\n# output is 1 only", "break",
        "for n in [1, 2, 3]:\n    if n == 2:\n        ___\n    print(n)\n# output is 1 then 3", "continue",
    )
    python(
        "Fill the Python gap with exactly one of and, or. Give only the keyword.",
        "print(True ___ False)  # target output: False", "and",
        "print(True ___ False)  # target output: True", "or",
    )
    python(
        "Which Python name goes in the gap? Reply with either a or b.",
        "a, b = 'rain', 'snow'\na, b = b, a\nprint(___)  # should show snow", "a",
        "a, b = 'rain', 'snow'\na, b = b, a\nprint(___)  # should show rain", "b",
    )
    python(
        "Complete the Python expression with exactly one of count, find. Only give the method name.",
        "print('pepper'.___('p'))  # required output: 3", "count",
        "print('pepper'.___('p'))  # required output: 0", "find",
    )


def cases(sample):
    """Return a new list with stable pair and item identifiers for this sample."""
    if sample not in ('fresh', 'confirm'):
        raise ValueError("sample must be 'fresh' or 'confirm'")
    packet = []

    def add(task, prompt, answer):
        index = len(packet)
        pair = f'{sample}-{index // 2 + 1:02d}'
        packet.append(dict(
            id=pair + ('a' if index % 2 == 0 else 'b'),
            pair=pair, prompt=prompt, expected=answer, task=task,
            suite='instruction', form='literal',
        ))

    def ask(context, first, answer, second, other):
        add('language', f'{context}\n{first}', answer)
        add('language', f'{context}\n{second}', other)

    def numbers(context, first, answer, second, other):
        add('extraction', f'{context}\n{first} Reply with digits only.', answer)
        add('calculation', f'{context}\n{second} Reply with digits only.', other)

    def python(request, first, answer, second, other):
        add('code', f'{request}\n{first}', answer)
        add('code', f'{request}\n{second}', other)

    (_fresh if sample == 'fresh' else _confirm)(ask, numbers, python)
    return packet
