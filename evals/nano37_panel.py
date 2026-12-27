"""Independent 3.7 stories with paired questions, fact swaps and missing evidence."""
import re

from evals import nano36_panel as protocol, reading_cases


def pairs():
    stories = []
    mark = re.compile(r"\[([A-Za-z]+)\]")

    def add(text, question, answer, other, followup=None):
        choices = tuple(mark.findall(text))
        passage = mark.sub(r"\1", text)
        exchange = {answer: other, other: answer}
        changed = passage if followup else mark.sub(lambda m: exchange.get(m[1], m[1]), text)
        stories.append((skill, passage, question, answer, changed, followup or question, other, choices))

    skill = "literal"
    add("At the repair cafe I stitched a hole in a [purse] and replaced the zip on a [jacket]. "
        "My uncle brought a [kettle] and a [radio] for the electrician.",
        "Which item got a new zip?", "jacket", "purse", "Which item had a hole?")
    add("My first sketch shows a [stork] by the reeds. In the next one a [swan] shelters "
        "three chicks while a [duck] dives beside a [goose].",
        "Which bird dives?", "duck", "swan", "Which bird shelters chicks?")
    add("Only [olive] trees grew on the hillside. A row of [cherry] trees lined the path "
        "past a stand of [pine] to the [pear] orchard.",
        "What kind of orchard did the path reach?", "pear", "cherry", "Which fruit trees lined the path?")
    add("We hired a [van] to move the furniture and a [crane] to lift the piano. "
        "Our neighbour lent us a [cart] and the caretaker found a [trolley].",
        "What did the caretaker find?", "trolley", "cart", "What did the neighbour lend us?")
    add("I left a [mug] and a [bowl] on the draining board. A [jug] stood beside "
        "the cooker and a [saucer] was still in the sink.",
        "What stood next to the cooker?", "jug", "saucer", "What was still in the sink?")
    add("The tailor lined my coat with [silk]. For the rest of the order he needed "
        "[linen] for shirts, [velvet] for hats and [cotton] for shorts.",
        "What fabric lined my coat?", "silk", "cotton")
    add("The first parcel went to [Bath] by courier. The parcels for [Derby] and "
        "[York] went by post, and a driver collected the one for [Dover].",
        "Where was the first parcel going?", "Bath", "Derby")
    add("I had planned to paint the fence [green]. I actually painted it [grey] "
        "and used [white] and [blue] paint for the shed.",
        "What colour did I actually paint the fence?", "grey", "green")
    add("The photographer asked [Greta] to sit and [Malik] to stand. She asked "
        "[Petra] to hold the puppy while [Felix] looked out of the window.",
        "Who was asked to hold the puppy?", "Petra", "Greta")
    add("At the food fair our visitors tasted the [bread] and [soup] before lunch. "
        "They tried the [cheese] next but nobody had tasted the [jam].",
        "Which food had nobody tasted?", "jam", "cheese")

    skill = "relation"
    add("The hotel keeps [paddles] in the boathouse and [boots] in the cellar. "
        "It stores [helmets] in the loft and [tents] in the garage. The cellar is the only locked room downstairs. Upstairs, the loft is locked.",
        "What equipment is kept in the locked room upstairs?", "helmets", "boots", "What equipment is kept in the locked room downstairs?")
    add("Our shelter kept two families of cats. The first kitten, [Nico], lived with "
        "his mother [Pearl]. The second kitten, [Wes], lived with his mother [Sylvie]. "
        "Ileana adopted the second kitten and Todd adopted its mother.",
        "Which cat did Todd adopt?", "Sylvie", "Wes", "Which cat did Ileana adopt?")
    add("Weaving lessons meet in [Hazel] Hall and pottery in [Alder] Hall. "
        "Dance and singing take place in [Willow] and [Birch] Halls respectively. The twins signed up for weaving and their cousin chose dance.",
        "Which hall do the twins attend?", "Hazel", "Willow", "Which hall does their cousin attend?")
    add("The silver lock opens with the [purple] key. The gold lock needs the [brown] one. "
        "The [yellow] key fits the iron lock and the [orange] key fits the copper lock. My locker has a silver lock and Ann has a copper lock on hers.",
        "What colour key fits my locker?", "purple", "orange", "What colour key fits Ann's locker?")
    add("The stalls sell [honey] in jars, [oats] in sacks, [eggs] in cartons and [dates] in boxes. "
        "Lena bought a box and her aunt took home a jar.",
        "What did Lena buy?", "dates", "honey", "What did her aunt buy?")
    add("Our guide took us into the cave with two entrances. The cave with one entrance was "
        "called [Amber], the one with two was [Coral], the one with three was [Jade] and the one with four was [Ruby].",
        "What was the name of the cave we entered?", "Coral", "Jade")
    add("The glassblower lives in [Bergen], the carpenter in [Oslo], the sailor in [Alta] "
        "and the teacher in [Arendal]. The carpenter is my only brother.",
        "Which city does my brother live in?", "Oslo", "Bergen")
    add("The lighthouse keeper reads a paper called [Beacon]. His neighbour reads [Echo]. "
        "The cook reads [Star] and the mechanic reads [Mirror]. The cook is the one who offered me a lift.",
        "Which paper does the person who offered me a lift read?", "Star", "Echo")
    add("The postman gave a package to the baker. In our village [Neil] is a doctor, "
        "[Uma] a nurse, [Eric] a driver and [Lou] the baker.",
        "Who received the package?", "Lou", "Neil")
    add("The sign on the pier says that [Opal] sails to the abbey, [Alba] to the beach, "
        "[Swift] to the harbour and [Comet] to the island. We bought tickets for the abbey.",
        "Which boat should we board?", "Opal", "Comet")

    skill = "temporal"
    add("The [fox] arrived at the clearing just before the [hare]. A [deer] arrived after both of them. "
        "A [badger] had already left before any of the others arrived.",
        "Which animal was there earliest?", "badger", "deer", "Which animal arrived last?")
    add("The choir sang [Winter] immediately after [Spring]. The concert had opened with [Summer] "
        "and ended with [Autumn]. Those were the only four songs.",
        "Which song came third?", "Winter", "Autumn", "Which song followed the third one?")
    add("In the relay [Heidi] handed the baton to [Dina]. The opening runner was [Aaron]. "
        "The final runner was [Keiko]. Each of the four ran once.",
        "Who ran the third leg?", "Dina", "Keiko", "Who ran immediately after the third leg?")
    add("We varnished the [desk] after the [stool] but before the [door]. "
        "The [bench] was finished before any of those three. Nothing else was varnished.",
        "What did we varnish second?", "stool", "desk", "What did we varnish third?")
    add("On our walk we made just four stops. We reached the [quarry] just before the [orchard]. "
        "We had already stopped at the [chapel]. The [pond] was our last stop.",
        "Which stop came immediately after the place of worship?", "quarry", "orchard",
        "Where did we stop just before our last stop?")
    add("Of the five courses the soup was served before the [fish] and the [pudding] came last. "
        "We ate the [salad] before the soup but after the [olives].",
        "Which food came immediately before the soup?", "salad", "fish")
    add("We rode to [Ravenhill] after [Stonegate] and before [Bayview]. "
        "Our ride had started in [Highwood] and we visited each of these four towns once.",
        "Which town did we reach last?", "Bayview", "Stonegate")
    add("The [pianist] went last and the [dancer] performed just before him. The [juggler] opened the show "
        "and the [singer] performed between the opening act and the last two. There were only four acts.",
        "Which performer went on second?", "singer", "pianist")
    add("The ferry loaded the [bus] just after the [lorry]. A [tractor] was already aboard when "
        "the first of those two vehicles arrived. The [taxi] was the fourth and last vehicle loaded.",
        "Which vehicle was loaded third?", "bus", "taxi")
    add("I did the [sweeping] just after the [dusting] and saved the [mopping] for last. "
        "I had begun with the [weeding]. There were only four chores.",
        "Which chore did I do second?", "dusting", "sweeping")

    skill = "inference"
    add("Our baskets contain [peaches], [walnuts], [berries] and [grapes]. Each basket holds just one kind of produce. "
        "They weigh nine, six, four and two kilos respectively. I can lift at most three kilos and a cart is required above eight.",
        "Which crop is in the basket that requires a cart?", "peaches", "grapes", "Which crop is in the basket I can lift by myself?")
    add("A pass covers any journey costing at most five coins. It costs five to go to "
        "[Westport], eight to [Hilltop], three to [Lakeside] and two to [Seaton].",
        "Which destination requires more than the pass covers?", "Hilltop", "Westport",
        "Which destination costs exactly the limit of the pass?")
    add("On today's menu [rice] is hot and plain, [toast] is hot and sweet, "
        "[melon] is cold and sweet and [yogurt] is cold and plain.",
        "Which sweet food is served cold?", "melon", "rice",
        "Which plain food is served hot?")
    add("The available rooms seat ten in [Garden], twelve in [Meadow], sixteen in [Forest] "
        "and twenty in [Grove]. Our hosts always choose the smallest room with enough seats.",
        "Which room should a group of fifteen use?", "Forest", "Meadow", "Which room will our hosts choose for eleven guests?")
    add("The schedule shows [flute] and [drum] lessons on Monday. Next on the list, [violin] and [harp] lessons "
        "are on Tuesday. Only the second and third instruments on this list have afternoon lessons.",
        "Which instrument has a Monday afternoon lesson?", "drum", "violin",
        "Which instrument has a Tuesday afternoon lesson?")
    add("A volunteer must be at least sixteen and free on Sunday. "
        "Among [Ada], [Ian], [Hugh] and [Jill], only the last two are old enough. Only the first and last are free that day.",
        "Who can volunteer?", "Jill", "Hugh")
    add("Our team needs a boat with a sail and exactly four seats. The [Ripple] has a sail and two seats. "
        "The [Leaf] has four seats and no sail. The [Wave] has six seats and a sail. The [Breeze] has a sail and four seats.",
        "Which boat can the team use?", "Breeze", "Leaf")
    add("At the market I have seven coins and need two for the ride home. "
        "The [plums] cost five, the [pears] six, the [apples] eight and the [mangoes] nine.",
        "Which fruit can I afford if I save my fare?", "plums", "pears")
    add("Each tray holds exactly one type of seed. We labelled the trays [carrot], [radish], "
        "[onion] and [beet] in that order. The middle two trays are the only ones with sprouts. The third tray alone is cracked.",
        "What has sprouted in an uncracked tray?", "radish", "beet")
    add("The lamps on display have [red], [indigo], [pink] and [silver] bulbs in that order. Only the first "
        "and third are dimmable, and only the last two can run on batteries.",
        "Which bulb colour supports both dimming and battery power?", "pink", "red")
    return stories


def rows():
    """Keep the wording and balanced presentation schedule of the prior study."""
    result = []
    stories = pairs()
    for crossover in (False, True):
        for i, entry in enumerate(stories):
            first = (i % 10 in protocol._FIRST[i // 10]) != crossover
            style = "question_first" if first else "passage_first"
            template = protocol._STYLES[style]
            for row, q in zip(reading_cases.pair(entry), (entry[2], entry[5]), strict=True):
                row.update(style=style, prompt=template.format(question=q, passage=row["passage"]),
                           control=template.format(question=q, passage=""))
                result.append(row)
    return result


# In half the insufficient stories the correct word still appears, but belongs
# to a different role. The other half omit it. Both prompt orders see each case.
_EVIDENCE = (
    ("The ceramics class meets twice a week. Mara and Len each made a gift.",
     "Mara made a vase.", "Len made a vase.",
     "What did Mara make?", "vase"),
    ("The band practised under the bandstand. Cleo and Vic were the last to arrive.",
     "Cleo played the harp.", "Cleo carried the chairs.",
     "Which instrument did Cleo play?", "harp"),
    ("Last month both engines went to the workshop for repairs.",
     "The smaller engine needed a pump.", "The larger engine needed a pump.",
     "Which part did the smaller engine need?", "pump"),
    ("My parents took separate flights home. One flight landed after dark.",
     "My father flew from Lisbon.", "My father arrived in Paris.",
     "Which city did my father fly from?", "Lisbon"),
    ("Pupils filled three jars with different kinds of shells. The largest jar cracked.",
     "The cracked jar held cowries.", "A smaller jar held cowries.",
     "What kind of shells did the largest jar hold?", "cowries"),
    ("Several birds had nests near the canal. The ranger took photographs.",
     "A finch nested in the hedge.", "A wren nested under the bridge.",
     "Which bird nested in the hedge?", "finch"),
    ("Our class collected old newspapers from shops along the high street.",
     "The florist donated a bundle.", "The butcher lent us a trolley.",
     "Who donated a bundle of newspapers?", "florist"),
    ("We tried two recipes for fruit cake. Only the second one won a prize.",
     "The winning cake contained raisins.", "The first cake contained raisins.",
     "Which dried fruit was in the prize cake?", "raisins"),
    ("The family went to a farm where the children fed several animals.",
     "Noor fed the goats.", "Noor washed her boots.",
     "Which animals did Noor feed?", "goats"),
    ("We had four days to explore the coast. We visited a different town each day.",
     "On the third day we visited Whitby.", "On the second day we visited Whitby.",
     "Which town did we visit on the third day?", "Whitby"),
    ("Aunt May took me to her allotment to plant vegetables. She handed me a spade.",
     "She planted beans.", "She watered the tomatoes.",
     "What did my aunt plant?", "beans"),
    ("Our apartment is on the top floor. The caretaker lives on the ground floor.",
     "Our door is navy.", "The caretaker's door is navy.",
     "What colour is our door?", "navy"),
    ("Of the two speakers at the library, only the evening speaker used a microphone.",
     "The speaker with the microphone discussed glaciers.", "The morning speaker discussed glaciers.",
     "What did the evening speaker discuss?", "glaciers"),
    ("We heard several instruments as we passed the music school. The curtains were drawn.",
     "A cello sounded from upstairs.", "A piano sounded from downstairs.",
     "Which instrument could we hear upstairs?", "cello"),
    ("Both girls brought their bicycles into the garage. Hana left hers by the side door.",
     "The bicycle by the side door had a bell.", "The other bicycle had a bell.",
     "What accessory was on Hana's bicycle?", "bell"),
    ("The annual fair lasted a week. A sudden storm forced us indoors one afternoon.",
     "The storm came on Wednesday.", "We saw a parade on Friday.",
     "On which day did the storm arrive?", "Wednesday"),
    ("Someone left a pair of gloves at the clinic. The receptionist put them away.",
     "The gloves belonged to Jaya.", "The receptionist worked until noon.",
     "Who owned the gloves?", "Jaya"),
    ("The cook made two sauces for dinner. One sauce was served hot.",
     "The hot sauce contained ginger.", "The cold sauce contained garlic.",
     "Which spice went into the hot sauce?", "ginger"),
    ("There was a delivery at the school gate before assembly. The caretaker signed for it.",
     "The delivery came from Bristol.", "The driver wore a badge.",
     "Which city did the delivery come from?", "Bristol"),
    ("All the children drew pictures after the trip. Miles handed his in last.",
     "The final picture showed a castle.", "The first picture showed a castle.",
     "Which building did Miles draw?", "castle"),
    ("The sports centre offers several classes for beginners. My brother joined one last autumn.",
     "He chose fencing.", "His friend chose archery.",
     "Which sport did my brother choose?", "fencing"),
    ("Two porters carried the luggage upstairs. The guest had tied ribbons to both suitcases.",
     "The heavier case had a lilac ribbon.", "The lighter case had a lilac ribbon.",
     "What colour ribbon was on the heavier suitcase?", "lilac"),
    ("The dealer sold three paintings at the exhibition. The largest was the most expensive.",
     "The cheapest one went to Milan.", "The largest one went to Rome.",
     "Where did the cheapest painting go?", "Milan"),
    ("After the flood several teams went to villages along the river.",
     "Team four went to Newton.", "Team two went to Newton.",
     "Which village did team four visit?", "Newton"),
    ("Each stall at the festival displayed a flag. The stall by the steps sold candles.",
     "A star appeared on the candle stall's flag.", "A star appeared on the fruit stall's flag.",
     "What symbol was on the flag by the steps?", "star"),
    ("The gardener ordered young trees for the park. She planted the first batch near the swings.",
     "That batch consisted of maples.", "The next batch consisted of oaks.",
     "What trees did she plant near the swings?", "maples"),
    ("The choir rehearsed in two churches this winter. The older church had a gallery.",
     "The gallery had a mural of angels.", "The newer church had a mural of angels.",
     "What did the mural in the older church depict?", "angels"),
    ("During the building work the museum moved its collection to temporary storage.",
     "The fossils went into a warehouse.", "The paintings went into a vault.",
     "Where did the museum store the fossils?", "warehouse"),
    ("In the courtyard Lars and Mina laid out their finds from the beach.",
     "Lars found a coin.", "Mina found a coin.",
     "What object did Lars find?", "coin"),
    ("The scouts pitched their tents by the stream. Their leader asked one scout to collect firewood.",
     "Zoe collected firewood.", "Zoe prepared breakfast.",
     "Who collected firewood?", "Zoe"),
    ("My grandfather had several jobs before he retired. He kept a diary throughout his working life.",
     "His first job was as a barber.", "He retired in June.",
     "What was his first occupation?", "barber"),
    ("We put two machines through a safety check. Only the first machine passed.",
     "The machine that passed was made in Dublin.", "The second machine was made in Dublin.",
     "Where was the first machine made?", "Dublin"),
    ("Three buses pulled up outside the station. My cousin boarded the last one.",
     "It was bound for Kendal.", "The first bus came from Durham.",
     "Where was my cousin's bus heading?", "Kendal"),
    ("For the play the costume designer made two cloaks and a belt.",
     "The longer cloak was made of wool.", "The shorter cloak was made of wool.",
     "What material was used for the longer cloak?", "wool"),
    ("Every table in the hall bore a card with a guest name. I sat near the stage.",
     "My card said Osman.", "The host wore a name badge.",
     "What name was on my card?", "Osman"),
    ("We found two abandoned nests in the orchard. Only the lower nest was damaged.",
     "The damaged nest contained feathers.", "The higher nest contained feathers.",
     "What did we find in the lower nest?", "feathers"),
    ("Each child brought a sandwich for the picnic. Inez chose a window seat on the bus.",
     "Her sandwich contained tuna.", "Her friend's sandwich contained tuna.",
     "What filling did Inez have in her sandwich?", "tuna"),
    ("The guide led us through the winding corridors. The second room held ancient tools.",
     "The tools were made of bronze.", "A nearby case held silver jewellery.",
     "Which metal were the tools made of?", "bronze"),
    ("I bought a ticket at the theatre and collected a programme on my way inside.",
     "The ticket cost twelve pounds.", "The programme cost twelve pounds.",
     "How many pounds did my ticket cost?", "twelve"),
    ("The fire station let several classes visit during the holidays. Our class went first.",
     "The chief showed us a ladder.", "The next class inspected a hose.",
     "Which piece of equipment did the chief show our class?", "ladder"),
)


def missing():
    result = []
    for i, (context, fact, distractor, question, answer) in enumerate(_EVIDENCE):
        def prompt(sentence):
            story = context + " " + sentence
            if i % 2:
                return (f"{question}\n\n{story}\n\nCopy one word from the story. "
                        "If the story does not tell you, reply unknown.")
            return (f"{story}\n\n{question}\nGive one word from the text. "
                    "If there is not enough information, answer unknown.")

        result.append(((prompt(fact), answer), (prompt(distractor), "unknown")))
    return result
