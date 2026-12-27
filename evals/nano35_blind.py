"""Independent paired stories. The marked choices never enter generation prompts."""
import re

from evals import reading_cases


def pairs():
    entries = []
    marker = re.compile(r"\[([A-Za-z]+)\]")

    def add(scene, question, first, second, followup=None):
        words = tuple(marker.findall(scene))
        text = marker.sub(r"\1", scene)
        swap = {first: second, second: first}
        changed = text if followup else marker.sub(lambda m: swap.get(m[1], m[1]), scene)
        entries.append((skill, text, question, first, changed, followup or question, second, words))

    skill = "literal"
    add(
        "We found some [marbles] in the lining of the old sofa and a handful of [buttons] "
        "beneath its wooden frame. My sister had expected to find [coins]. I had been hoping "
        "to recover my missing [earrings].",
        "What was beneath the frame?", "buttons", "marbles",
        "What was in the lining?",
    )
    add(
        "My first job at the paper was to cover [sport]. I moved to [politics] after a year. "
        "These days I write about [gardening], although I still read every article on [music].",
        "What do I write about these days?", "gardening", "politics",
        "What did I move on to after a year?",
    )
    add(
        "During the blackout we played [chess] by candlelight. Our neighbours played [cards] "
        "in the yard. A radio announcer suggested [charades], but the children voted for [dominoes].",
        "Which game did the children choose?", "dominoes", "cards",
        "What did our neighbours play?",
    )
    add(
        "The conservatory has been divided into four rooms. One is full of [orchids], another "
        "contains only [ferns], and a third houses the rare [palms]. You can buy [seeds] at the exit.",
        "What can visitors buy at the exit?", "seeds", "palms",
        "What does the third room house?",
    )
    add(
        "For the quilt I used [wool] from a winter coat, [cotton] from a worn sheet and "
        "[silk] from a torn scarf. A strip of [velvet] made a lovely border.",
        "Which material came from a scarf?", "silk", "velvet",
        "What material formed the border?",
    )
    add(
        "Visitors to the island can hire [bicycles] at the pier. There are [kayaks] for "
        "rent beside the hotel, [scooters] by the market and [canoes] at the far end of the beach.",
        "What can I hire at the pier?", "bicycles", "scooters",
    )
    add(
        "The person who called about the leak was [Malik]. Our caretaker [Susan] brought a "
        "bucket, while [Tariq] went to shut off the water and [Julia] moved the carpet.",
        "Who phoned about the leak?", "Malik", "Tariq",
    )
    add(
        "Our town has an old factory that once produced [lamps]. It now makes [clocks] for "
        "export. The local museum displays a selection of [radios] and [toasters] made elsewhere.",
        "What does the factory make for export?", "clocks", "lamps",
    )
    add(
        "At the end of the concert [Agnes] thanked the audience and [Martin] took a bow. "
        "A little girl handed [Sofia] a bouquet. You can see [Daniel] in the photograph too.",
        "Who received a bouquet?", "Sofia", "Agnes",
    )
    add(
        "On the shopping list I had written [lemons], [onions] and [potatoes]. As I walked "
        "to the shop, I remembered that I also needed [mushrooms] for supper.",
        "What did I remember on the way to the shop?", "mushrooms", "onions",
    )

    skill = "relation"
    add(
        "I sent my drawings to four editors. In reply, [Lois] sent a card and [Harry] sent "
        "a letter. A parcel came from [Debra] and an envelope of photographs from [Peter]. "
        "The parcel held a scarf. The letter contained a cheque.",
        "Who sent the scarf?", "Debra", "Harry",
        "Who sent the cheque?",
    )
    add(
        "Four friends sat in different rows on the flight. The violinist sat beside [Ravi], the baker sat "
        "beside [Joyce], and the carpenter sat beside [Nora]. The last friend, a dentist, "
        "sat beside [Omar]. The carpenter and the dentist had gone to school together.",
        "Who sat next to the carpenter's old school friend?", "Omar", "Nora",
        "Who sat beside the dentist's old school friend?",
    )
    add(
        "My neighbour has a rescue dog called [Pepper] and a rabbit called [Hazel]. The vet's "
        "two pets are a dog called [Daisy] and a rabbit called [Maple]. My neighbour keeps the rabbit on straw. The vet keeps the rabbit on hay.",
        "Which dog lives with the rabbit that sleeps on straw?",
        "Pepper", "Daisy", "Which dog lives with the rabbit that sleeps on hay?",
    )
    add(
        "The winning photograph shows [Harriet] on a bridge. Another shows [George] at the "
        "fountain and a third shows [Nancy] in a park. The photograph of [Victor] on a boat "
        "won second prize. The bridge picture went on our cover and the boat picture went inside.",
        "Who appears on the cover?", "Harriet", "Victor",
        "Who appears in the picture printed inside?",
    )
    add(
        "We wrapped [honey] in plain paper and [jam] in striped paper. The jar of [mustard] "
        "went into a basket. We put [cocoa] into a box. My cousin took the box home and "
        "my brother took the plain parcel.",
        "Which ingredient did my cousin take home?", "cocoa", "honey",
        "Which ingredient did my brother take home?",
    )
    add(
        "The delivery van took [tiles] to the school, [bricks] to the library, [pipes] to "
        "the theatre and [boards] to the market. Only the library stands on the eastern bank of the river.",
        "What did the van deliver to the eastern bank?", "bricks", "boards",
    )
    add(
        "Every boat in the harbour has a painted symbol. The boat called [Willow] has a bird, "
        "[Coral] has a star, [Ruby] has a bell and [Meadow] has a crown. My sister owns the one with a star.",
        "Which boat belongs to my sister?", "Coral", "Willow",
    )
    add(
        "A portrait of [Boris] hangs in the kitchen. There is one of [Irene] in the study, one "
        "of [Leah] in the hall and one of [Sam] in the attic. The hall is the only room here with stone walls.",
        "Whose portrait hangs in the room with stone walls?", "Leah", "Irene",
    )
    add(
        "At the workshop [Vera] used a brush, [Jacob] used a sponge, [Wendy] used a roller and "
        "[Felix] used a cloth. The person with the cloth was the only visitor from abroad.",
        "Which visitor came from abroad?", "Felix", "Jacob",
    )
    add(
        "Only one of the four cottages has a well. It is the one that [Edith] rents. "
        "The others are rented by [Ralph], [Clare] and [Tony]. The key to the cottage with the well went missing.",
        "Who rents the cottage whose key went missing?", "Edith", "Clare",
    )

    skill = "temporal"
    add(
        "We had just finished making [soup] when the oven broke. The [bread] was already cool "
        "by then. While we waited for the repair we made a [salad]. Once the oven worked again, "
        "we baked a [pie].",
        "What did we make after the repair?", "pie", "salad",
        "What did we make while waiting for the repair?",
    )
    add(
        "The last performer on stage was [Mabel]. Before her came [Edgar], who followed "
        "[Lucia]. The evening had begun with a song by [Simon]. Each person performed once.",
        "Who closed the show?", "Mabel", "Simon",
        "Who went on stage first?",
    )
    add(
        "There were four lots at the auction. A [vase] came up for sale just after a [mirror]. A [desk] went up for "
        "sale next. Earlier, before any of those three lots, the auctioneer had sold a [piano].",
        "What came up for sale second?", "mirror", "piano",
        "Which item did the auctioneer sell first?",
    )
    add(
        "The morning train to [Lincoln] left half an hour after the one to [Durham]. "
        "Two more trains left that afternoon, one for [Reading] and one for [Exeter].",
        "Where was the earlier morning train going?", "Durham", "Lincoln",
        "What was the destination of the later morning train?",
    )
    add(
        "All four films played in the same hall. The film about [wolves] followed the one "
        "about [tigers] without a break. We had lunch after those two and then watched films about "
        "[eagles] and [sharks].",
        "Which animals were featured just before lunch?", "wolves", "tigers",
        "Which animals were featured in the first film?",
    )
    add(
        "The parcel for [Alice] arrived on Thursday and the one for [Patrick] arrived on Tuesday. "
        "The parcel for [Ben] arrived on Wednesday, a day after the one for [Helen]. All four came in the same week.",
        "Whose parcel came the day before Thursday?", "Ben", "Patrick",
    )
    add(
        "We reached [Oslo] in the evening. We had been in [Paris] that morning, having flown "
        "there the previous night from [Rome]. Our visit to [Berlin] began the following day.",
        "Which city did we fly out of the night before our evening arrival?", "Rome", "Paris",
    )
    add(
        "At the pottery sale [Evan] bought a bowl at noon. The purchase by [Lisa] was at "
        "three in the afternoon. The purchases by [Rosa] and [Grant] were at ten and eleven that morning, respectively.",
        "Who bought something an hour before noon?", "Grant", "Evan",
    )
    add(
        "The first tree to blossom was the [pear]. A week later the [apple] and the [cherry] "
        "came into flower on the same day. The [plum] was the last to bloom.",
        "Which tree blossomed a week before the two that bloomed together?", "pear", "plum",
    )
    add(
        "The line formed before the doors opened. [Miranda] joined it just after [Hugo], who "
        "had arrived before anyone else. Both [Grace] and [Otis] arrived after those two.",
        "Who was first in line?", "Hugo", "Otis",
    )

    skill = "inference"
    add(
        "A red flag means that a swimming pool is closed. A green flag means it is open. "
        "The [indoor] pool has a red flag. The [garden] and [rooftop] pools have no flags today. "
        "The [outdoor] pool has a green flag.",
        "Which pool is marked as closed?", "indoor", "outdoor",
        "Which pool is marked as open?",
    )
    add(
        "An exhibition ticket costs six pounds. Of the four friends, [Walt] has five pounds "
        "and [Rose] has eight. Both [Iris] and [Dean] have exactly six pounds. Each will buy one ticket if possible.",
        "Who will have money left after buying a ticket?", "Rose", "Walt",
        "Who cannot afford a ticket?",
    )
    add(
        "To receive a medal a runner must finish in under ten minutes. The fastest finisher "
        "was [Dora] in eight minutes. Both [Joel] and [Amy] took ten minutes, but only the latter "
        "wore a yellow shirt. The slowest was [Roy] in twelve minutes.",
        "Which runner in a yellow shirt missed the medal cutoff?", "Amy", "Dora",
        "Who earned a medal?",
    )
    add(
        "All the tools with wooden handles belong in the cupboard. Tools with metal handles go "
        "in a drawer. The [hammer] has a rubber handle, the [file] has a metal one, the [saw] "
        "has a wooden one and the [drill] has a plastic one.",
        "Which tool belongs in the cupboard?", "saw", "file",
        "Which tool belongs in a drawer?",
    )
    add(
        "The museum issues a gold badge for more than ten visits and a silver badge for exactly ten. "
        "So far [Pedro] has made two visits, [Cora] has made eleven, [Zane] has made ten and [Kelly] has made nine.",
        "Who qualifies for a gold badge?", "Cora", "Zane",
        "Who qualifies for silver?",
    )
    add(
        "A white sticker means the fruit is ripe. All other fruit is unripe. The [peach] and [mango] each have a "
        "green sticker. There is no sticker on the [banana]. The [apricot] has a white sticker.",
        "Which fruit is ripe?", "apricot", "mango",
    )
    add(
        "A lamp with two working bulbs can light the whole room. One bulb is too dim. "
        "The [brass] and [glass] lamps each have one working bulb. The [silver] lamp has none. "
        "Both bulbs in the [copper] lamp work.",
        "Which lamp can light the whole room?", "copper", "silver",
    )
    add(
        "At this station all trains with a blue stripe stop at the airport. No others do. The train to [Bath] "
        "has a blue stripe. Those bound for [Oxford], [Leeds] and [Derby] all have plain sides.",
        "Which train should I catch for the airport?", "Bath", "Leeds",
    )
    add(
        "The book club chose the novel with the most votes. The novel called [Dawn] received "
        "six votes, [Mist] received nine, [Thunder] received seven and [Rain] received eight.",
        "Which novel did the club choose?", "Mist", "Thunder",
    )
    add(
        "We agreed to use the quietest room for the recording. The [kitchen] had a humming fridge "
        "and the [lounge] had a ticking clock. The [cellar] was silent. From the [loft] we could hear traffic.",
        "Which room did we choose?", "cellar", "kitchen",
    )
    return entries


_FIRST = ({2, 3, 4, 5, 7}, {1, 3, 6, 7, 9}, {1, 3, 4, 6, 7}, {1, 2, 6, 8, 9})
_STYLES = {
    "question_first": "Here is what I want to know. {question}\n\n{passage}\n\n"
                      "Copy a single word as your entire answer.",
    "passage_first": "Read this short account.\n{passage}\n\n{question}\n"
                     "Use exactly one word from the account in your response.",
}


def rows():
    result = []
    for crossover in (False, True):
        for i, entry in enumerate(pairs()):
            first = (i % 10 in _FIRST[i // 10]) != crossover
            style = "question_first" if first else "passage_first"
            template = _STYLES[style]
            for row, q in zip(reading_cases.pair(entry), (entry[2], entry[5]), strict=True):
                row.update(style=style, prompt=template.format(question=q, passage=row["passage"]),
                           control=template.format(question=q, passage=""))
                result.append(row)
    return result
