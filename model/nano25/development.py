"""Original paired reading questions for development only."""

# Both questions use the same source and reply instructions. In particular,
# the instruction to abstain must give no hint about which facts are missing.
_PASSAGES = (
    (
        "cafe",
        "Our breakfast deal pairs the rye toast with plum jam. Order the oat cakes "
        "instead and we'll bring you pear butter. Both come with coffee.",
        ("Which spread comes with the oat cakes?", "pear butter"),
        ("I picked the toast. What spread will I get?", "plum jam"),
    ),
    (
        "cafe",
        "Today's soup is roasted squash. A cup costs $3.50 and a bowl costs $5.75. "
        "Add a warm roll for $1.25.",
        ("How much is a bowl on its own?", "$5.75"),
        ("How much extra is a roll?", "$1.25"),
    ),
    (
        "cafe",
        "For the tart filling, combine 200 g of ricotta with 35 g of sugar. "
        "Fold in 90 g of berries just before baking.",
        ("How much flour goes in the crust? Include the unit.", "unknown"),
        ("Give me the weight of the cheese, including the unit.", "200 g"),
    ),
    (
        "cafe",
        "Sunbeam blends mango and lime. Canopy has kiwi and mint. "
        "Try Snowcap for kefir and vanilla.",
        ("Which drink would I order for mint?", "Canopy"),
        ("Name the drink with lime.", "Sunbeam"),
    ),
    (
        "cafe",
        "Simmer the lentils for 18 minutes, then stir in the spinach. "
        "Cook for another 2 minutes and let the pot stand for 5 minutes.",
        ("How long should the pot rest? Include the unit.", "5 minutes"),
        ("How long is the initial simmer? Keep the unit.", "18 minutes"),
    ),
    (
        "cafe",
        "Our counter opens at 7 am. We serve pancakes until 10 am on weekdays "
        "and until noon on weekends.",
        ("When do you stop serving pancakes on a Tuesday?", "10 am"),
        ("What time does the counter close on Sunday?", "unknown"),
    ),
    (
        "cafe",
        "Brush the flatbread with olive oil and scatter thyme over it. "
        "While it bakes, mix dill into the yogurt and slice the radishes.",
        ("Which herb flavours the yogurt?", "dill"),
        ("What herb goes on the bread before baking?", "thyme"),
    ),
    (
        "cafe",
        "Lunch boxes come with a side. We pack pickled onions with the falafel, "
        "carrot slaw with the tofu and lemon rice with the trout.",
        ("I'm having the fish. Name my side dish.", "lemon rice"),
        ("What side is packed in the tofu box?", "carrot slaw"),
    ),
    (
        "playbill",
        "In tonight's performance of Salt Wind, Kira Moss plays the captain, "
        "Ari Lane plays the cook and Bo Venn plays the stowaway.",
        ("Who plays the cook? Give the full name.", "Ari Lane"),
        ("Give the full name of the actor playing the captain.", "Kira Moss"),
    ),
    (
        "playbill",
        "Doors open at 6:45 pm for Grey Finch. The curtain rises at 7:30 pm. "
        "Join the cast for a discussion at 9:15 pm.",
        ("When does the audience discussion start?", "9:15 pm"),
        ("What time does the play itself begin?", "7:30 pm"),
    ),
    (
        "playbill",
        "Director Nisha Kale writes, 'The moving walls were designed "
        "by Rory Bell and painted by Gwen Pitt.'",
        ("Give the full name of the person who painted the walls.", "Gwen Pitt"),
        ("Who designed the costumes? Give the full name.", "unknown"),
    ),
    (
        "playbill",
        "Our double bill opens with Paper Wings by Tom Bass. "
        "After a short interval we present Small Hours by Liv West.",
        ("What's the full title of the second play?", "Small Hours"),
        ("Give the full title of the piece written by Tom Bass.", "Paper Wings"),
    ),
    (
        "playbill",
        "Act I takes place in a bakery in Turin. Act II opens in a courtyard in "
        "Genoa and ends on a train bound for Rome.",
        ("Name the city where the courtyard scene takes place.", "Genoa"),
        ("Which city is the train heading for?", "Rome"),
    ),
    (
        "playbill",
        "The house trio features Dee Hall on cello, Ivo Birch on flute and "
        "Paz Reid on piano. They perform live from the balcony.",
        ("What instrument does the guest soloist play?", "unknown"),
        ("What instrument is Ivo playing tonight?", "flute"),
    ),
    (
        "playbill",
        "Festival venues for Saturday. Catch Lantern Hill at East Wharf, "
        "a revival of Glass Roads at Oak Hall and Pluto Rising at Dock Nine.",
        ("Give the venue name for the revival.", "Oak Hall"),
        ("What is the venue name for Pluto Rising?", "Dock Nine"),
    ),
    (
        "classified",
        "Moving sale on Birch Lane. Asking $45 for my desk and $18 for the chair. "
        "Take both for $55 if you collect today.",
        ("What's the asking price for the chair alone?", "$18"),
        ("How much for the pair if I pick up today?", "$55"),
    ),
    (
        "classified",
        "Lost a navy scarf outside the florist on Friday. I found a green glove "
        "while looking for it and left that at the library.",
        ("What colour was the missing scarf?", "navy"),
        ("Give the colour of the item handed in at the library.", "green"),
    ),
    (
        "classified",
        "Selling my old canoe. The hull is 14 feet long and the paddle measures "
        "54 inches. I'll throw in two seat pads.",
        ("How wide is the hull? Keep the unit.", "unknown"),
        ("What is the length of the paddle, with the unit?", "54 inches"),
    ),
    (
        "classified",
        "I can walk dogs on Mondays and water plants on Thursdays. "
        "In exchange I need a lift to choir practice on Fridays.",
        ("Which day does the advertiser need a ride?", "Fridays"),
        ("What day can someone water my plants?", "Thursdays"),
    ),
    (
        "classified",
        "Three kittens need homes. Dune has a white tail, Moss has a black ear "
        "and Pip has a grey patch over one eye.",
        ("Which kitten has a patch over one eye?", "Pip"),
        ("Which kitten has the white tail?", "Dune"),
    ),
    (
        "classified",
        "I have spare tomato seedlings in red pots and basil in blue pots. "
        "Happy to swap either for parsley.",
        ("Which herb does the grower want in return?", "parsley"),
        ("What colour are the pots holding the basil?", "blue"),
    ),
    (
        "classified",
        "Upright piano free to a good home. It was built in 1968 and last "
        "tuned in 2023. You arrange the movers.",
        ("In which year was the instrument last tuned?", "2023"),
        ("What year did the current owner buy it?", "unknown"),
    ),
    (
        "classified",
        "Rummage sale volunteers needed. Call Tess about sorting books, "
        "ask Malik about driving the van or see Fran to help at the till.",
        ("Whom should I contact if I can drive?", "Malik"),
        ("I'm happy to take payments. Who do I see?", "Fran"),
    ),
    (
        "review",
        "We queued 25 minutes for the cable car but only 8 minutes for the ferry. "
        "The ferry crossing took 12 minutes. Lovely views!",
        ("How long was the ferry queue? Include the unit.", "8 minutes"),
        ("How long did the crossing itself take? Include the unit.", "12 minutes"),
    ),
    (
        "review",
        "I liked the pottery, but my favourite was the "
        "tapestry upstairs. My sister spent an hour admiring the mosaics.",
        ("What did my sister linger over? Give one word.", "mosaics"),
        ("What was my favourite exhibit? Give one word.", "tapestry"),
    ),
    (
        "review",
        "We paid $16 each for the tour and $4 for a map. The guide lent us "
        "binoculars and pointed out a nesting osprey.",
        ("How much was parking?", "unknown"),
        ("How much did one tour ticket cost?", "$16"),
    ),
    (
        "review",
        "A volunteer suggested Ridge Loop. We took "
        "Willow Trail instead and returned via Mill Path to avoid the mud.",
        ("Which route did we take back?", "Mill Path"),
        ("Name the route the volunteer recommended.", "Ridge Loop"),
    ),
    (
        "review",
        "At the glass studio, my son made a fish and I made a star. "
        "The instructor showed us how to make a swan. Much harder!",
        ("Which shape did the instructor demonstrate? Give one word.", "swan"),
        ("What did the child make? Use one word.", "fish"),
    ),
    (
        "review",
        "Last time I had room 214. This time they offered me "
        "room 308, then moved me to room 412 for some peace and quiet.",
        ("Which room did I end up in this time? Give the number.", "412"),
        ("What was my room number on the earlier visit?", "214"),
    ),
    (
        "review",
        "Our guide Jae knew every corner of the orchard. Bea ran the cider "
        "tasting and Omar helped us pack the apples for the drive home.",
        ("Who led the tasting?", "Bea"),
        ("What was the name of the orchard owner?", "unknown"),
    ),
)


def development() -> list[tuple[str, str, str]]:
    """Return consecutive question pairs, each grounded in one passage."""
    instruction = "Copy only the exact answer or reply unknown if missing."
    return [
        (family, f"{passage}\n{question} {instruction}", answer)
        for family, passage, first, second in _PASSAGES
        for question, answer in (first, second)
    ]
