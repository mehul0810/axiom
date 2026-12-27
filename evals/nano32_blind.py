"""Independent reading scenes for Nano 3.2. Exclude from training and tuning."""

import re

from evals import reading_cases


def pairs():
    """Bracket each candidate once. Without a new question, exchange the two facts."""
    entries = []
    mention = re.compile(r"\[([A-Za-z]+)\]")

    def add(scene, question, first, second, followup=None):
        words = tuple(mention.findall(scene))
        passage = mention.sub(r"\1", scene)
        swap = {first: second, second: first}
        other = passage if followup else mention.sub(lambda m: swap.get(m[1], m[1]), scene)
        entries.append((skill, passage, question, first, other, followup or question, second, words))

    skill = "literal"
    add(
        "To my surprise, the [goat] ate our picnic map. A [duck] watched from the pond "
        "while a [donkey] rubbed its nose against the gate. The [dog] slept through it all.",
        "Which animal ate the map?", "goat", "donkey",
        "Which animal rubbed its nose against the gate?",
    )
    add(
        "Our old ferry carried [coal] in winter. By spring its main cargo was [wool]. "
        "I still remember the smell of the [onions] we took across in July and the "
        "crates of [apples] we loaded in October.",
        "What did the ferry carry in July?", "onions", "wool",
        "What was the main cargo in spring?",
    )
    add(
        "The storm spared the [porch] but tore a hole in the [roof]. Rain came in "
        "through the [chimney] too. By morning a fallen branch had crushed the [fence].",
        "Where did the storm tear a hole?", "roof", "fence",
        "What did the fallen branch crush?",
    )
    add(
        "For our school play, [Jamal] painted the moon on a sheet. [Nina] found an old "
        "suit for the king and [Grace] sewed the dragon. The paper crown was made by [Caleb].",
        "Who sewed the dragon?", "Grace", "Jamal",
        "Who painted the moon?",
    )
    add(
        "At the repair shop I picked up a [clock] with a cracked face and a [lamp] "
        "with a bent shade. My [radio] still needed parts, so I left it there along "
        "with the broken [fan].",
        "What had a cracked face?", "clock", "lamp",
        "What had a bent shade?",
    )
    add(
        "One jar of [honey] went into the prize basket. We sold all the [jam] by "
        "noon and saved a jar of [mustard] for the cook. Nobody wanted the [pickles].",
        "What was in the jar that went into the prize basket?", "honey", "mustard",
    )
    add(
        "The youngest camper chose a [blue] cup. I put the [yellow] one by the stove "
        "and filled the [green] one with water. A [red] cup rolled under the table.",
        "What color was the cup I filled with water?", "green", "yellow",
    )
    add(
        "We heard a [violin] as we entered the hall. A [flute] played the opening "
        "solo, and a [drum] marked the beat. The last solo went to the [trumpet].",
        "Which instrument played the opening solo?", "flute", "trumpet",
    )
    add(
        "In the guest book, [Ruth] drew a sailboat. All [Peter] left was a date. "
        "Below a poem by [Helen] I found a tiny sketch of the lighthouse drawn by [Luis].",
        "Who drew the lighthouse?", "Luis", "Ruth",
    )
    add(
        "Our evening class meets in the [library] during term. Last summer we tried "
        "the [park] once, held two lessons at the [museum] and spent the rest of "
        "the season at the [theater].",
        "Where did the class spend the rest of the summer?", "theater", "museum",
    )

    skill = "relation"
    add(
        "The couple staying in [Pine] lent their kayak to the family in [Cedar]. "
        "Our other two cabins, [Maple] and [Oak], were empty that weekend.",
        "Which cabin did the owners of the kayak stay in?", "Pine", "Cedar",
        "Which cabin did the people who borrowed the kayak stay in?",
    )
    add(
        "In the old family photo, four children stand in a row on the steps. "
        "From left to right they are [Ruby], [Oscar], [Leo] and [Amelia].",
        "Who stands at the far right?", "Amelia", "Leo",
        "Who is second from the right?",
    )
    add(
        "My desk had four drawers. I kept a [shell] in the top one. In the drawer immediately "
        "below it lay a [coin]. The next drawer down held a [feather] and the bottom "
        "drawer held a [stamp].",
        "What lay one drawer above the bottom drawer?", "feather", "shell",
        "What lay one drawer above the one containing money?",
    )
    add(
        "The rehearsal room has four chairs in a circle. The [singer] sits opposite "
        "the [pianist]. To the left of the person at the keys sits the [drummer], "
        "directly across from the [bassist].",
        "Who faces the person playing the drums?", "bassist", "singer",
        "Who faces the person playing the piano?",
    )
    add(
        "The [baker] lent a cart to the [farmer] for market day. Rain was forecast, "
        "so the [tailor] borrowed a tent from the [potter] to keep his cloth dry.",
        "Who borrowed the tent?", "tailor", "potter",
        "Who lent the tent?",
    )
    add(
        "A narrow stream separates the [farm] from the [school]. On the same bank "
        "as the classrooms stands the [inn]. The [chapel] shares the opposite bank "
        "with the fields and barns.",
        "What other building shares a bank with the classrooms?",
        "inn", "chapel",
    )
    add(
        "The [Dawn] lies alone at the end of the pier. The [Pearl] is tied "
        "alongside the [Arrow], the only boat flying a striped flag. The [Comet] "
        "is still out at sea.",
        "Which boat is tied alongside the one with the striped flag?", "Pearl", "Arrow",
    )
    add(
        "The [fox] has a den just uphill from the home of the [badger]. Farther "
        "downhill, a [rabbit] lives just above a [mole] at the foot of the hill.",
        "Which animal lives higher than all the others?", "fox", "badger",
    )
    add(
        "A small brass key fits the [cabinet] in my study. The silver key opens "
        "the [gate]. Of the two iron keys, the shorter one opens the [shed] and "
        "the longer one opens the [chest].",
        "What can I unlock with the longer iron key?", "chest", "cabinet",
    )
    add(
        "Four riders shared two horses on the trail. The guide [Rose] rode with "
        "the photographer [David]. On the other horse sat the cook [Simon] and "
        "the nurse [Clara].",
        "Who shared a horse with the guide?", "David", "Clara",
    )

    skill = "temporal"
    add(
        "We ended our meal with [pie]. The [salad] had come just before dessert. "
        "First there had been [soup], followed by fresh [bread] while the cook "
        "tossed the greens.",
        "What came immediately after the first course?", "bread", "soup",
        "What came before any other food?",
    )
    add(
        "The [band] closed the show just after the [choir] finished. A [magician] "
        "had opened the evening, followed by a [juggler]. Those were the only four acts.",
        "Which act went on just before the finale?", "choir", "juggler",
        "Which act came second in the show?",
    )
    add(
        "By the time we reached the [lake], we had already passed the [cave] and "
        "then the [bridge]. Our first stop of the day had been the [spring], "
        "where we filled our bottles before walking to the dark opening in the hill.",
        "Where did we stop first?", "spring", "cave",
        "What landmark came right after the first stop?",
    )
    add(
        "I took the [bus] home that night. In the morning I had caught a [train] "
        "into town, followed by a [tram] to the harbor. A [boat] took me around "
        "the bay in the afternoon.",
        "What did I ride before taking the streetcar?", "train", "tram",
        "What did I ride immediately after arriving in town?",
    )
    add(
        "The [daisies] opened in June, one month after the [roses]. Our [tulips] "
        "had bloomed back in April, and the [lilies] waited until July to open.",
        "Which flowers bloomed earliest?", "tulips", "daisies",
        "Which flowers bloomed one month before the last ones?",
    )
    add(
        "On the morning of our class trip, [Ella] reached the bus stop a few "
        "minutes after [Victor]. [Kim] had been there since before either of them "
        "arrived. [Noah] was last.",
        "Who reached the stop first?", "Kim", "Ella",
    )
    add(
        "The [boots] dried at noon. At sunrise I had taken in the [socks], the only "
        "things dry at that point. The [gloves] dried in the middle of the morning "
        "and the [towels] at sunset.",
        "Which items dried first?", "socks", "gloves",
    )
    add(
        "We unloaded the [chairs] at our final stop. The [desks] came off the truck "
        "at our second stop. At the first we had dropped off the [beds], and at "
        "the third, just before the last, we delivered the [lamps].",
        "What did we deliver immediately before our final stop?", "lamps", "desks",
    )
    add(
        "I reached the [bakery] right after my visit to the [bank]. Before either "
        "of those stops I had picked up a prescription at the [pharmacy]. My first "
        "errand of the morning had taken me to the [garage].",
        "Which of the four places did I visit last?", "bakery", "garage",
    )
    add(
        "The [lime] went into the bowl just after the [ginger]. I had started "
        "with the [garlic]. I finished by stirring in the [pepper] once the "
        "other three ingredients were mixed.",
        "Which ingredient went in third?", "lime", "ginger",
    )

    skill = "inference"
    add(
        "At our school a round badge is a pass for the morning bus and a square "
        "badge is a pass for the afternoon bus. [Anna] wears a square badge and "
        "[Felix] wears a round one. [Oliver] and [Zoe] have star-shaped badges.",
        "Who can take the morning bus?", "Felix", "Anna",
        "Who can take the afternoon bus?",
    )
    add(
        "At the pool, lockers one to five are upstairs and lockers six to ten "
        "are downstairs. [Alan] has locker two, [Jane] seven, [Dean] nine and [Eva] four.",
        "Of the swimmers with lockers upstairs, who has the lower number?", "Alan", "Eva",
        "Of the swimmers with lockers upstairs, who has the higher number?",
    )
    add(
        "At the fair, a red ribbon means first prize and a blue ribbon means "
        "second. The [pears] got a white ribbon. The [plums] won nothing, the "
        "[grapes] got blue and the [peaches] got red.",
        "Which fruit came first?", "peaches", "grapes",
        "Which fruit came second?",
    )
    add(
        "The shop charges two dollars per scoop. Four orders were waiting on the "
        "counter, two scoops of [lemon], three of [vanilla], a single scoop of [mint] "
        "and four of [coffee].",
        "Which flavor did the customer who paid four dollars order?", "lemon", "vanilla",
        "Which flavor did the customer who paid six dollars order?",
    )
    add(
        "The museum gives a map to first-time visitors and a pin to anyone on "
        "their tenth visit. [Paul] is here for the third time. [Ida] has never "
        "been before. [Theo] is back for a second visit. Today is visit number "
        "ten for [May].",
        "Who gets a map?", "Ida", "May",
        "Who gets a pin?",
    )
    add(
        "Only books with a gold dot may leave the reading room. The [atlas] has "
        "a silver dot, the [novel] has a gold one and the [journal] has no dot. "
        "The [dictionary] has a silver dot too.",
        "Which book may I take home?", "novel", "atlas",
    )
    add(
        "A parcel needs two stamps if it weighs more than a pound and one otherwise. "
        "I have four parcels. The [rice] and [flour] each weigh half a pound. "
        "The [sugar] weighs three pounds and the [tea] weighs one pound.",
        "Which parcel needs two stamps?", "sugar", "flour",
    )
    add(
        "On this trail, a painted sun points toward drinking water and a moon marks "
        "a place to camp. The path to the [tower] has a sun. The way to the "
        "[ruins] is unmarked. A moon marks the path to the [grove]. No signs "
        "point toward the [falls].",
        "Which destination has the sign for a campsite?", "grove", "tower",
    )
    add(
        "Our kiln turns white clay brown and gray clay black. We made the [vase] "
        "from white clay. The [bowl], the [plate] and the [mug] were all made "
        "from gray clay. We fired everything together.",
        "Which piece came out brown?", "vase", "mug",
    )
    add(
        "Every team needs a captain. The job goes to whoever has played the "
        "most seasons. [Alice] has played two, [Ben] just one and [Lucy] three. "
        "This is the fifth season for [George], who has played in every match so far.",
        "Who gets the job?", "George", "Lucy",
    )
    return entries


def rows():
    """Keep both sides of a pair in the same format, alternating within each skill."""
    styles = {
        "question_first": "{question}\n\nFor context:\n{passage}\n\n"
                          "Please give me only one word, copied exactly from that text.",
        "passage_first": "Read the following extract.\n\n{passage}\n\n"
                         "Copy a single word from the extract to answer the question. "
                         "Leave out everything else.\n{question}",
    }
    result = []
    for index, entry in enumerate(pairs()):
        skill, _, question, _, _, followup, _, _ = entry
        style = tuple(styles)[(index + reading_cases.SKILLS.index(skill)) % 2]
        template = styles[style]
        for row, query in zip(reading_cases.pair(entry), (question, followup), strict=True):
            row.update(style=style, prompt=template.format(question=query, passage=row["passage"]),
                       control=template.format(question=query, passage=""))
            result.append(row)
    return result
