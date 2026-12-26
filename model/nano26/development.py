"""Handwritten paired reading examples for model selection only.

Each pair shares a frame. A different clause or question changes the answer.
The two readings of a frame must stay together when sampling or reporting.
"""

# (frame, (first insertion, first answer), (second insertion, second answer))
_PAIRS = {
    "transport": (
        (
            "The airport shuttle skips {} on Sundays. Which stop loses Sunday service?",
            ("Maple Street but serves Linden", "Maple Street"),
            ("Linden but serves Maple Street", "Linden"),
        ),
        (
            "Harbor notice: Cars board at noon, bicycles at eleven. When do {}?",
            ("cars board", "noon"),
            ("bicycles board", "eleven"),
        ),
        (
            "Write unknown if omitted. A landslide closed the pass. {}?",
            ("How long did the closure last", "unknown"),
            ("What closed the pass", "A landslide"),
        ),
        (
            "Where should I change for the stadium? Travel via {} and switch trains at the latter station.",
            ("Pine Hill and South Park", "South Park"),
            ("South Park and Pine Hill", "Pine Hill"),
        ),
        (
            "From the driver's log, what delayed departure? {} If unspecified, say unknown.",
            ("A flat tire kept us at the depot until dawn.", "A flat tire"),
            ("We left the depot just after dawn, three hours late.", "unknown"),
        ),
        (
            "Rail update: {} now uses track seven. Which train moved to seven?",
            ("The express stays on track two. The sleeper", "The sleeper"),
            ("The sleeper stays on track two. The express", "The express"),
        ),
        (
            "Quote the notice or answer unknown. {}",
            ("Where can riders buy tickets? Buy tickets aboard the tram. Maps cost extra.", "aboard the tram"),
            ("When does the last tram depart? Buy tickets aboard the tram. Maps cost extra.", "unknown"),
        ),
        (
            "I paid six dollars for parking and nine for tolls. {}?",
            ("How much was parking, in dollars", "six"),
            ("How many dollars went toward tolls", "nine"),
        ),
    ),
    "kitchen": (
        (
            "Recipe correction: Fold {} on top. What belongs in the batter?",
            ("the chopped walnuts into the batter. Sprinkle coconut", "the chopped walnuts"),
            ("the coconut into the batter. Sprinkle chopped walnuts", "the coconut"),
        ),
        (
            "If missing, reply unknown. What temperature does the baker recommend? {}",
            ("Bake on the middle rack for twenty minutes.", "unknown"),
            ("Use the middle rack at 180 degrees for twenty minutes.", "180 degrees"),
        ),
        (
            "Our soup gets its smoky flavor from {}. Which ingredient adds smoke?",
            ("roasted peppers rather than bacon", "roasted peppers"),
            ("bacon rather than roasted peppers", "bacon"),
        ),
        (
            "Tuesday menu: Lentil stew with rice, pear tart for dessert. {}?",
            ("What accompanies the stew", "rice"),
            ("Which dessert is on offer", "pear tart"),
        ),
        (
            "Use unknown for unstated details. The jars cooled overnight. {}?",
            ("How long did the jars cool", "overnight"),
            ("How many jars were there", "unknown"),
        ),
        (
            "Which utensil did Flo borrow? Flo borrowed {}.",
            ("the whisk and left the ladle on my counter", "the whisk"),
            ("the ladle and left the whisk on my counter", "the ladle"),
        ),
        (
            "Read the pantry label and give the {} Say unknown if absent.",
            ("packing date. Contents: dried apricots. Origin: Malta.", "unknown"),
            ("country of origin. Contents: dried apricots. Origin: Malta.", "Malta"),
        ),
        (
            "What goes into the pot first? Before {}.",
            ("adding the beans, pour in the stock", "the stock"),
            ("pouring in the stock, put the beans in the pot", "the beans"),
        ),
    ),
    "arts": (
        (
            "The review praised the lighting but faulted the dialogue. {}?",
            ("Which aspect drew criticism", "the dialogue"),
            ("What did the reviewer praise", "the lighting"),
        ),
        (
            "Identify the portrait's subject, or write unknown. Studio note: {}.",
            ("I painted my older sister in the courtyard", "my older sister"),
            ("I finished the portrait in the courtyard last June", "unknown"),
        ),
        (
            "Who conducted on opening night? {} took over for the second performance.",
            ("Vera led the premiere. Joel", "Vera"),
            ("Joel led the premiere. Vera", "Joel"),
        ),
        (
            "Exhibit card: Clay bowl, maker unrecorded. Give its {} or say unknown.",
            ("maker's name", "unknown"),
            ("material", "Clay"),
        ),
        (
            "In the program, which act follows the interval? {}.",
            ("A puppet show precedes the break. A string quartet follows", "A string quartet"),
            ("A string quartet precedes the break. A puppet show follows", "A puppet show"),
        ),
        (
            "The mural spans two walls and took five days. {}?",
            ("In days, how long did painting take", "five"),
            ("How many walls does the painting cover", "two"),
        ),
        (
            "Answer unknown if the flyer leaves it out. {}",
            ("Where is the recital? Violin recital at Hill House. Admission free.", "Hill House"),
            ("When is the recital? Violin recital at Hill House. Admission free.", "unknown"),
        ),
        (
            "Which instrument changed hands? After rehearsal, Nina {}.",
            ("returned the flute to Gus and kept her oboe", "the flute"),
            ("kept her flute and returned the oboe to Gus", "the oboe"),
        ),
    ),
    "school": (
        (
            "Where is the chess club meeting today? {} is reserved for choir practice.",
            ("Chess has moved to Room Twelve. The library", "Room Twelve"),
            ("Chess has moved to the library. Room Twelve", "the library"),
        ),
        (
            "On the field trip, we counted gulls from a pier. {}? Answer unknown if omitted.",
            ("Who supervised us", "unknown"),
            ("What birds did we count", "gulls"),
        ),
        (
            "Bring a ruler on Monday and scissors on Friday. {}?",
            ("What should I pack for Friday", "scissors"),
            ("What will I need on Monday", "a ruler"),
        ),
        (
            "Who won the essay prize? Results: {}. Reply unknown if unclear.",
            ("Essay winner, Arun. Poetry winner, Lisa", "Arun"),
            ("Essay finalists, Arun and Lisa. Winner yet to be announced", "unknown"),
        ),
        (
            "Assignment: Read chapters {}. Which chapter requires a summary?",
            ("four through seven, then summarize chapter five", "five"),
            ("four through seven, then summarize chapter six", "six"),
        ),
        (
            "The bell rang at eight, ten minutes before assembly. {}?",
            ("At what hour did the bell ring", "eight"),
            ("How many minutes separated the bell and assembly", "ten"),
        ),
        (
            "Use unknown if omitted. {}",
            ("What color is the lost hat? A navy scarf was the only item turned in.", "unknown"),
            ("What color is the recovered scarf? A navy scarf was the only item turned in.", "navy"),
        ),
        (
            "Whose experiment involved salt? In our lab, {}.",
            ("Tara dissolved sugar while Ivo tested salt", "Ivo"),
            ("Ivo dissolved sugar while Tara tested salt", "Tara"),
        ),
    ),
    "outdoors": (
        (
            "Which route stays open in winter? Rangers close {}.",
            ("the ridge path each November but leave the valley trail open", "the valley trail"),
            ("the valley trail each November but leave the ridge path open", "the ridge path"),
        ),
        (
            "Journal: We camped beside a lake beneath silver birches. {}?",
            ("What trees sheltered the campsite", "silver birches"),
            ("What body of water was nearby", "a lake"),
        ),
        (
            "Weather log: {}. Report the wind direction or write unknown.",
            ("Wind from the west at sunrise", "west"),
            ("Light breeze at sunrise, calm by midday", "unknown"),
        ),
        (
            "Where were the otters spotted? The warden saw {}.",
            ("herons at the weir and otters near the bridge", "near the bridge"),
            ("otters at the weir and herons near the bridge", "at the weir"),
        ),
        (
            "Supply list: Two torches and a spare tent. {}? Answer unknown if missing.",
            ("How many blankets", "unknown"),
            ("How many torches", "Two"),
        ),
        (
            "Rain washed away {}. What was damaged by rain?",
            ("the trail sign. The footbridge survived", "the trail sign"),
            ("the footbridge. The sign survived", "the footbridge"),
        ),
        (
            "From the trail register, give the {}. Write unknown for blanks.",
            ("arrival time. Party size: four. Arrival time: blank", "unknown"),
            ("party size. Party size: four. Arrival time: blank", "four"),
        ),
        (
            "Our campsite lies {}. Which way to the spring from camp?",
            ("east of the spring. Head west for water", "west"),
            ("west of the spring. Head east for water", "east"),
        ),
    ),
    "repairs": (
        (
            "Invoice: New belt, forty dollars. Labor, sixty dollars. {}?",
            ("How many dollars did the belt cost", "forty"),
            ("How many dollars went to labor", "sixty"),
        ),
        (
            "Why did the clock stop? {}. If unstated, write unknown.",
            ("The clock stopped at midnight and resumed at dawn", "unknown"),
            ("A broken spring stopped the clock at midnight", "A broken spring"),
        ),
        (
            "What did the plumber replace? She {}.",
            ("cleaned the filter and fitted a new seal", "seal"),
            ("fitted a new filter and cleaned the seal", "filter"),
        ),
        (
            "Service memo: The lift will reopen on Thursday. {}? Say unknown if unspecified.",
            ("Which day will service resume", "Thursday"),
            ("Who serviced the lift", "unknown"),
        ),
        (
            "Which tool worked? After the {} finally freed the bolt.",
            ("pliers slipped, a wrench", "a wrench"),
            ("wrench slipped, a pair of pliers", "a pair of pliers"),
        ),
        (
            "The fan rattled before lunch and hummed afterward. {}?",
            ("What did it do after lunch", "hummed"),
            ("How did the fan sound before lunch", "rattled"),
        ),
        (
            "Name the technician or answer unknown. {}.",
            ("Called by Mae, Robin fixed the boiler", "Robin"),
            ("Mae called for repairs. The boiler was fixed by lunchtime", "unknown"),
        ),
        (
            "Which item still needs work? Maintenance checklist: {}",
            ("Door latch: pending. Window frame: checked.", "Door latch"),
            ("Door latch: checked. Window frame: pending.", "Window frame"),
        ),
    ),
    "sport": (
        (
            "Match report: The Reds beat the Blues by one goal. {}?",
            ("Who lost", "the Blues"),
            ("Who won", "The Reds"),
        ),
        (
            "Give the winning time in seconds, or answer unknown. {}",
            ("Omar finished in thirteen seconds, narrowly beating Ed.", "thirteen"),
            ("Omar edged out Ed by half a second.", "unknown"),
        ),
        (
            "Who brought the relay baton home? {} ran the anchor leg.",
            ("Rosa started, Dev ran second and Mei", "Mei"),
            ("Mei started, Dev ran second and Rosa", "Rosa"),
        ),
        (
            "Pool rules: Adults may swim until nine, children until seven. {}?",
            ("When must children stop swimming", "seven"),
            ("When does adult swimming end", "nine"),
        ),
        (
            "Which team wore green? Despite their name, the Goldfinches {}.",
            ("wore green against the Owls in white", "the Goldfinches"),
            ("wore white against the Owls in green", "the Owls"),
        ),
        (
            "Club register: Members, 80. Coaches, 3. {}? Use unknown if unlisted.",
            ("How many spectators", "unknown"),
            ("How many coaches", "3"),
        ),
        (
            "Where did practice end up? Heavy rain forced {}.",
            ("a move from the courts to the gym", "the gym"),
            ("the squad out of the park and into the field house", "the field house"),
        ),
        (
            "Finn led uphill. On the descent, Bea passed him. {}?",
            ("Who moved ahead downhill", "Bea"),
            ("Who was in front on the climb", "Finn"),
        ),
    ),
    "shipping": (
        (
            "Which parcel arrived intact? Of the two, {} arrived undamaged.",
            ("the small box was crushed. The large box", "The large box"),
            ("the large box was crushed. The small box", "The small box"),
        ),
        (
            "Dispatch note: Sent from Leeds to York by courier. {}?",
            ("Which city was the destination", "York"),
            ("Which city did the shipment leave", "Leeds"),
        ),
        (
            "Read the receipt. State the {} Reply unknown if missing.",
            ("tracking code. Postage: five euros. Weight: two kilos.", "unknown"),
            ("postage charge. Postage: five euros. Weight: two kilos.", "five euros"),
        ),
        (
            "Who signed for the parcel? {} was away at a conference.",
            ("Nell signed because Pat", "Nell"),
            ("Pat signed because Nell", "Pat"),
        ),
        (
            "Notice: Collect letters downstairs and packages upstairs. {}?",
            ("Where do I pick up a letter", "downstairs"),
            ("Where do I collect a package", "upstairs"),
        ),
        (
            "Which weekday was delivery promised for? {} Answer unknown if unavailable.",
            ("The shop promised Friday delivery when it shipped on Tuesday.", "Friday"),
            ("The shop shipped on Tuesday without promising a delivery date.", "unknown"),
        ),
        (
            "Customer email: I ordered {}. What arrived by mistake?",
            ("a blue mug but received a red bowl", "a red bowl"),
            ("a red bowl but received a blue mug", "a blue mug"),
        ),
        (
            "From the manifest, what traveled by air? {}.",
            ("Books went by sea. Flowers flew overnight", "Flowers"),
            ("Flowers went by sea. Books flew overnight", "Books"),
        ),
    ),
}


def development() -> list[tuple[str, str, str]]:
    """Return a fresh list of adjacent (family, prompt, answer) pairs."""
    return [
        (family, frame.format(insertion), answer)
        for family, pairs in _PAIRS.items()
        for frame, first, second in pairs
        for insertion, answer in (first, second)
    ]
