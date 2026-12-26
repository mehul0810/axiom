"""Fresh English questions grouped in adjacent pairs. No model dependencies."""

_READING = (
    (
        "The sewing club has outgrown the library loft. Starting in March, classes "
        "will meet in the pottery studio. Leave finished quilts at the library desk as usual.",
        "What kind of studio will host classes? Give the full two-word name.", "pottery studio",
        "In which month does the move take effect?", "March",
    ),
    (
        "I took a canoe out before breakfast. A heron watched from the old pier while "
        "I used a soup ladle to bail out the rainwater. By noon I was back at camp.",
        "What kitchen utensil did the paddler use? Omit the article.", "soup ladle",
        "Which bird saw the paddler at work?", "heron",
    ),
    (
        "Lakeview beat Dorset in the final, but a spelling mistake on the cup gave "
        "the title to Lakeside. The engraver promises a replacement by Friday.",
        "Which team actually won the final?", "Lakeview",
        "Whose name appeared on the cup in error?", "Lakeside",
    ),
    (
        "Garden volunteers, please use the gate on Birch Lane this Saturday. "
        "The main entrance is closed while we mend the arch. Spare gloves are in the shed.",
        "What is the street name for Saturday's entrance?", "Birch Lane",
        "What time should volunteers arrive?", "unknown",
    ),
    (
        "Until 1912 the ferryman at Slate Crossing accepted eggs in place of cash. "
        "His successor insisted on coins, a change the island farmers bitterly resented.",
        "What food could farmers once trade for a ride?", "eggs",
        "Which year marks the end of the old payment arrangement?", "1912",
    ),
    (
        "Judges praised the apple pie for its crust. The plum tart took first prize "
        "for flavour, though, and the crowd chose the ginger cake for its looks.",
        "Which dessert won on taste? Give its two-word name.", "plum tart",
        "Which dessert did spectators find most attractive? Give its two-word name.", "ginger cake",
    ),
    (
        "Dear Jo, the red scarf in your parcel belongs to Priya. Mine is green. "
        "Could you send it along with the boots when you visit? Love, Nell",
        "Who owns the red scarf?", "Priya",
        "What colour is the writer's scarf?", "green",
    ),
    (
        "Service update. The 07:15 coach to Riverton will leave from bay 6. "
        "Passengers for Milton should board at bay 3 even if the display still says 6.",
        "For which town does the 07:15 depart?", "Riverton",
        "Give just the correct bay number for Milton.", "3",
    ),
    (
        "At the repair counter I handed in a brass clock with a cracked face. "
        "The clerk wrote Finch on a blue ticket and told me to keep it safe.",
        "How much will the clock repair cost?", "unknown",
        "Which word did the clerk write on the ticket?", "Finch",
    ),
    (
        "A hand-painted sign read KEEP LEFT, but a gust had twisted it round to face "
        "the hedge. We followed the chalk arrows to the mill instead.",
        "What did the sign say? Preserve the capitals.", "KEEP LEFT",
        "What material was used to draw the arrows?", "chalk",
    ),
    (
        "Correction to the walking guide. In the map key, a black triangle means a "
        "shelter. The text on page 14 wrongly identifies it as a summit.",
        "What single word describes the feature the triangle really marks?", "shelter",
        "On what page number is the misleading description?", "14",
    ),
    (
        "Under a thick coat of varnish, the conservator found a tiny signature, "
        "M. Vale, and a date, 1836. The frame was made much later, in 1904.",
        "Copy the signature, including the initial.", "M. Vale",
        "What year was written beneath the varnish?", "1836",
    ),
    (
        "My father swore the cellar was haunted. One wet night I caught the ghost "
        "in the beam of my torch. It was a hedgehog dragging a teaspoon across the tiles.",
        "Which animal was mistaken for a ghost?", "hedgehog",
        "Name the object being dragged.", "teaspoon",
    ),
    (
        "To clear a paper jam, lift the grey cover and turn the orange wheel towards "
        "you. Leave the black lever alone unless you need to replace the ink.",
        "Which colour identifies the wheel?", "orange",
        "What supply is changed using the lever?", "ink",
    ),
    (
        "When asked who taught her to carve, Dina laughed. 'My uncle gave me a knife, "
        "but I learnt by watching my grandmother make wooden spoons.'",
        "Where was Dina born?", "unknown",
        "Which relative did Dina learn from? Give the relationship in one word.", "grandmother",
    ),
    (
        "A note tucked into the atlas lists two purchases at the port. On Monday "
        "the captain bought rope. On Wednesday the cook picked up a sack of limes.",
        "On which day of the week was fruit bought?", "Wednesday",
        "What did the captain purchase?", "rope",
    ),
    (
        "Rain rattled the shutters all night. At dawn every tent stood firm, yet the "
        "heavy picnic table had floated down to the orchard.",
        "Where did the table end up? Give the place in one word.", "orchard",
        "What time of day was it when the tents were seen still standing? Use one word.", "dawn",
    ),
    (
        "The lost property office has a violin case lined with purple felt. "
        "Its only contents are a bus ticket and a folded paper crane. Our clerk Omar can assist with enquiries.",
        "What colour is the lining?", "purple",
        "What is the name of the owner of the case?", "unknown",
    ),
    (
        "Field notes, west pond. A pair of otters surfaced near the reeds at 08:40. "
        "At 09:05 a single otter came ashore with a crab.",
        "At what time did two otters appear together?", "08:40",
        "What did the lone otter carry onto land?", "crab",
    ),
    (
        "The council approved a skate park by a single vote. A proposal for a "
        "bandstand failed. Both plans had named Willow Square as the site.",
        "Give the two-word name of the project that won approval.", "skate park",
        "What is the name of the proposed location?", "Willow Square",
    ),
    (
        "The night train's last carriage held no seats. Instead it carried honeybees "
        "in wooden boxes bound for the pear orchards of Fenwick.",
        "What station did the train leave from?", "unknown",
        "Which insects were travelling in the rear carriage?", "honeybees",
    ),
    (
        "The king offered a pearl to anyone who could frighten the giant. "
        "A tailor earned it by popping a paper bag behind the giant's chair.",
        "What was the winner's occupation?", "tailor",
        "What jewel did the king give away?", "pearl",
    ),
    (
        "For years the radio show opened with a rooster crowing. The sound came "
        "from a record until June, when a producer named Kit began doing the call live.",
        "Who took over the opening sound effect?", "Kit",
        "What bird did the producer imitate?", "rooster",
    ),
    (
        "From the fountain, walk past the bakery and turn right at the pharmacy. "
        "The blue door opposite the cinema leads to our rehearsal room.",
        "At which business should a visitor change direction? Give one word.", "pharmacy",
        "What colour is the entrance to the rehearsal space?", "blue",
    ),
    (
        "In tonight's performance, Alice Park plays the queen and Rosa Bell plays "
        "the guard. For the Sunday matinee they will swap roles.",
        "Give the full name of tonight's guard.", "Rosa Bell",
        "Who will play the guard at the matinee? Use the full name.", "Alice Park",
    ),
    (
        "Born in Quito and raised in Lima, the violinist moved to Oslo in 1998. "
        "She still keeps her first concert poster, printed in Lima in 1989.",
        "In which city was the musician born?", "Quito",
        "In what year did she move to Oslo?", "1998",
    ),
    (
        "Return the survey in the yellow envelope. Put receipts in the white one. "
        "Both can be dropped through the office letterbox until midnight on Tuesday.",
        "Which colour goes with proof of purchase?", "white",
        "What is the office's postal code?", "unknown",
    ),
    (
        "Most of the house has oak floors. The nursery is the exception. Its "
        "floor is cork, salvaged from a dance hall that closed in the spring.",
        "Which room has the unusual flooring? Give one word.", "nursery",
        "What material covers the nursery floor?", "cork",
    ),
    (
        "The record sleeve credits Leon with the trumpet solo. In a later interview "
        "Leon said his sister Ada played it while he was stuck in traffic.",
        "Who played the solo according to Leon? Give only the first name.", "Ada",
        "Which instrument is mentioned on the sleeve?", "trumpet",
    ),
    (
        "A bakery in Marlow unveiled a loaf shaped like a submarine. It measured "
        "six metres from end to end and took five bakers to carry.",
        "In which town was the loaf unveiled?", "Marlow",
        "How many bakers carried it? Copy the number word.", "five",
    ),
    (
        "Our kitten ignores the expensive toys. Every evening she fishes a walnut "
        "out of a slipper and bats it under the sofa. We call this game indoor hockey.",
        "What serves as the puck?", "walnut",
        "Copy the household's two-word name for the game.", "indoor hockey",
    ),
    (
        "Interviewer: Was the summit the hardest part? Ren: No, the descent was worse. "
        "My left boot split and I had to tie it up with a shoelace from my pack.",
        "Which stage did Ren find harder? Give one word.", "descent",
        "Which boot broke? State the side only.", "left",
    ),
    (
        "A box marked FRAGILE arrived at the museum on 4 May. Inside, beneath a "
        "layer of wool, lay a perfectly intact glass hammer.",
        "Which word was printed on the box?", "FRAGILE",
        "What was the hammer made of?", "glass",
    ),
    (
        "Race bulletin. Car 12 crossed the line first but received a penalty for a "
        "missed checkpoint. Officials awarded the win to car 17 after the race.",
        "Give the number of the official winner.", "17",
        "How many seconds did the penalty add?", "unknown",
    ),
    (
        "Supper was lentil soup followed by pears. I had expected custard too, "
        "but the milk had gone sour. Aunt Beth offered us mint tea instead.",
        "Which fruit was served?", "pears",
        "Which dessert did the writer expect but miss?", "custard",
    ),
    (
        "A survey of the square found 31 bicycles before lunch and 19 after lunch. "
        "No count was taken during the evening concert.",
        "How many bicycles were recorded in the earlier count?", "31",
        "How many were recorded after the midday meal?", "19",
    ),
    (
        "In the first draft of the book, the detective had a dog called Captain. "
        "By the time it went to print, the pet was a parrot with a taste for olives.",
        "What kind of pet appears in the published version?", "parrot",
        "What was the pet called in the first draft?", "Captain",
    ),
    (
        "For sale, a folding desk with a chipped corner and a drawer that sticks. "
        "Collection only from Elm Road. Ask for Lila at the flower shop next door.",
        "How much is the seller asking for the desk?", "unknown",
        "Whom should a buyer ask for?", "Lila",
    ),
    (
        "The tunnel stayed dry through the flood of 1963. It was a burst water "
        "pipe in 1971 that finally forced the town to close it for a week.",
        "In what year did the tunnel have to close?", "1971",
        "Which year saw the flood that spared the tunnel?", "1963",
    ),
    (
        "Sam, I've moved your keys from the piano to the biscuit tin. The spare "
        "key is still with our neighbour Hugo. See you after work, Bea",
        "Give the two-word name of the container now holding Sam's keys.", "biscuit tin",
        "Who has the spare?", "Hugo",
    ),
)

# Only the fact marked {n} changes within each arithmetic pair.
_COMPUTATION = (
    (
        "The baker put 6 muffins on each of 7 trays. After selling {n} muffins, "
        "how many did the baker have left?",
        (5, 37), (9, 33),
    ),
    (
        "I bought {n} stamps and set aside 6 damaged ones. I spread the rest "
        "evenly over 4 album pages. How many stamps did I put on each page?",
        (54, 12), (66, 15),
    ),
    (
        "A shed holds {n} bicycles with 2 wheels each and 5 tricycles with "
        "3 wheels each. How many wheels are on these vehicles altogether?",
        (6, 27), (9, 33),
    ),
    (
        "A theatre has 11 rows of 8 seats. The crew reserves 4 seats and the box "
        "office sells {n} other seats. How many seats are still available?",
        (12, 72), (16, 68),
    ),
    (
        "Ada walked 4 laps of a trail that measures {n} kilometres per lap. "
        "She then walked 3 kilometres home. How many kilometres did she walk in all?",
        (6, 27), (9, 39),
    ),
    (
        "Each of 5 pies needs 9 apples. There are already {n} apples on the counter. "
        "How many more apples do I need for the pies?",
        (6, 39), (13, 32),
    ),
    (
        "A class has 3 boxes of 8 pencils each. A teacher adds {n} more pencils and "
        "shares the whole collection equally among 4 tables. How many pencils go to each table?",
        (4, 7), (12, 9),
    ),
    (
        "A cyclist sets out on an 80 km trail. She covers 12 km each morning "
        "for {n} days and rides another 7 km on the last evening. How many kilometres remain?",
        (4, 25), (5, 13),
    ),
    (
        "A farm has {n} adult rabbits and twice as many young rabbits as adults. "
        "How many rabbits live on the farm altogether?",
        (14, 42), (18, 54),
    ),
    (
        "At the fair, 4 adults each paid 5 coins to enter. Their {n} children each "
        "paid 2 coins. How many coins did the group pay in total?",
        (3, 26), (6, 32),
    ),
    (
        "Together, 5 identical jars filled with equal amounts of honey weigh {n} ounces. "
        "Each empty jar weighs 2 ounces. How many ounces of honey are in each jar?",
        (45, 7), (55, 9),
    ),
    (
        "Pavel owned 32 cards. He gave half to Tom, then traded {n} of his remaining "
        "cards for a marble. How many cards does Pavel still own?",
        (3, 13), (7, 9),
    ),
    (
        "A rectangular garden is {n} metres long and 6 metres wide. A gate spans "
        "2 metres of its boundary. How many metres of fence will enclose the rest of the boundary?",
        (11, 32), (14, 38),
    ),
    (
        "The kitchen receives 4 boxes of 15 eggs each. After discarding {n} broken "
        "eggs, the cook divides the rest equally among 5 bowls. How many eggs go in each bowl?",
        (25, 7), (20, 8),
    ),
    (
        "A concert opens with 35 minutes of music. A 10-minute break is followed by "
        "another {n} minutes of music. How many minutes does the concert take including the break?",
        (28, 73), (31, 76),
    ),
    (
        "Noor buys {n} notebooks at 8 dollars each and a pen for 7 dollars. "
        "How many dollars in change should she get from a 50 dollar bill?",
        (4, 11), (3, 19),
    ),
    (
        "Every folder needs 3 red labels and 4 green labels. How many labels "
        "altogether are needed for {n} folders?",
        (5, 35), (8, 56),
    ),
    (
        "Mara dealt tokens equally to {n} players. Each player spent 4 tokens and "
        "had 7 left. How many tokens did Mara deal in total?",
        (4, 44), (6, 66),
    ),
    (
        "The printer produces {n} pages a minute while running. It runs for 9 minutes, "
        "stops for 3 minutes, then runs for 5 more minutes. How many pages does it produce?",
        (5, 70), (7, 98),
    ),
    (
        "Milo turns {n} today. His aunt is exactly 23 years older than he is. "
        "How old in years will she be 4 years from today?",
        (8, 35), (11, 38),
    ),
)

_READING_INSTRUCTIONS = (
    "Copy the answer exactly. If absent, reply unknown.",
    "Use exact wording. If missing, reply unknown.",
    "Copy verbatim or reply unknown if unstated.",
    "Copy exactly or reply unknown if unspecified.",
    "Copy just the answer. If unstated, reply unknown.",
)

_NUMBER_INSTRUCTIONS = (
    "Reply with the final number in digits only.",
    "Give only the answer in digits.",
    "Use digits only for your final answer.",
    "Write just the final number, using digits.",
    "Return only the result in digits.",
)


def cases():
    """Return fresh dictionaries, with both questions in each pair together."""
    rows = []

    def add(section, index, member, prompt, expected):
        pair = f"fg26-{section}-{index:02d}"
        rows.append({
            "id": f"{pair}-{member}",
            "pair": pair,
            "suite": "instruction",
            "form": "literal",
            "section": section,
            "prompt": prompt,
            "expected": str(expected),
        })

    for i, (passage, first, answer, second, other) in enumerate(_READING, 1):
        instruction = _READING_INSTRUCTIONS[(i - 1) % len(_READING_INSTRUCTIONS)]
        add("reading", i, "a", f"{passage}\n{first}\n{instruction}", answer)
        add("reading", i, "b", f"{passage}\n{second}\n{instruction}", other)
    for i, (problem, first, second) in enumerate(_COMPUTATION, 1):
        instruction = _NUMBER_INSTRUCTIONS[(i - 1) % len(_NUMBER_INSTRUCTIONS)]
        for member, (value, answer) in zip("ab", (first, second)):
            add("computation", i, member, problem.format(n=value) + "\n" + instruction, answer)
    return rows
