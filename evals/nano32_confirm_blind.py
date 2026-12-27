"""Fresh reading scenes reserved for the second Nano 3.2 evaluation only."""
import re

from evals import reading_cases


def pairs():
    """Keep the annotations outside the passage shown to the model."""
    entries = []
    marker = re.compile(r"\[([A-Za-z]+)\]")

    def add(scene, question, first, second, followup=None):
        words = tuple(marker.findall(scene))
        passage = marker.sub(r"\1", scene)
        swap = {first: second, second: first}
        other = passage if followup else marker.sub(lambda m: swap.get(m[1], m[1]), scene)
        entries.append((skill, passage, question, first, other, followup or question, second, words))

    skill = "literal"
    add(
        "Our weather balloon carried a [camera] pointed straight down. A [mirror] "
        "caught the sun on the way up. We recovered the [battery] in a cornfield "
        "but never found the [antenna].",
        "What pointed straight down?", "camera", "mirror",
        "What caught the sun on the way up?",
    )
    add(
        "There was a [crab] hiding under my towel. Dad found a [pearl] inside an "
        "oyster and a bit of [coral] in the sand. I brought home a [starfish] made of wood.",
        "What did Dad find inside an oyster?", "pearl", "starfish",
        "What was made of wood?",
    )
    add(
        "In her translation of the poem, [Lena] kept the rhyme. [Ralph] dropped "
        "the last line entirely. Only [Mira] wrote her version in pencil. "
        "[Sid] used a typewriter.",
        "Who wrote in pencil?", "Mira", "Lena",
        "Who kept the rhyme?",
    )
    add(
        "The ice sculptures looked different by moonlight. A [bear] had lost one ear. "
        "The [seal] glowed from within and the [swan] was leaning to one side. "
        "The [wolf] still looked as good as new.",
        "Which animal glowed from within?", "seal", "swan",
        "Which animal was leaning to one side?",
    )
    add(
        "On our studio visit we learned that the scent of [pine] came from a candle. "
        "The [lemon] was in the tea. Someone had stuffed the cushions with "
        "[lavender] and left a sprig of [rosemary] on the windowsill.",
        "Which scent came from a candle?", "pine", "lavender",
        "What were the cushions stuffed with?",
    )
    add(
        "I copied the word [north] in green ink on the compass dial. The word "
        "[south] went on in black. My little brother traced [east] and [west] in chalk.",
        "Which word did I write in green ink?", "north", "south",
    )
    add(
        "Our crossword editor rang about [elephant] and asked for a shorter clue. "
        "She approved [ostrich] straight away, moved [leopard] into the bonus round "
        "and struck out [gorilla].",
        "Which word won immediate approval?", "ostrich", "gorilla",
    )
    add(
        "At the observatory, [Jill] set up the telescope while [Anton] opened the dome. "
        "It was [Farah] who spotted the comet. [Mike] wrote down the time.",
        "Who spotted the comet?", "Farah", "Jill",
    )
    add(
        "A smell of smoke drifted through the [kitchen]. We checked the [basement] "
        "and the [attic] without finding anything. In the [garage] we discovered a smoking motor.",
        "In which room did we find the smoking motor?", "garage", "basement",
    )
    add(
        "From the ridge we could see snow on [Birch] and [Copper]. The peak of "
        "[Beacon] was lost in cloud. A rainbow stretched across the summit of [Echo].",
        "Which mountain had a rainbow over its summit?", "Echo", "Copper",
    )

    skill = "relation"
    add(
        "My grandmother [Dora] had just one child, a daughter called [Irene]. "
        "That daughter had two sons. I am [Paul], the younger one. My big brother is called [Max].",
        "Who is my mother?", "Irene", "Paul",
        "Who is the younger grandson?",
    )
    add(
        "In my model village a road runs from the [mill] to the [castle]. Halfway "
        "along it stands the [smithy]. A separate path circles the [pond].",
        "What stands midway between the two ends of the road?", "smithy", "mill",
        "Starting from the royal residence, what is at the far end of the road?",
    )
    add(
        "For a dance with two couples we hired [Wes], [Jack], [Ivy] and [Tara]. "
        "The first person on that list danced with the last. The other two formed the second couple.",
        "Who danced with the first person listed?", "Tara", "Jack",
        "Who partnered the third person listed?",
    )
    add(
        "The [glass] bead is heavier than the [clay] one. Only the [steel] bead "
        "weighs more than the heavier of those two. The [wood] bead is lighter than all the rest.",
        "Which material makes the heaviest bead?", "steel", "wood",
        "Which material makes the lightest bead?",
    )
    add(
        "In the drawing, a [kite] floats above a [barn]. A [tractor] is parked "
        "beside that building, and a [rooster] perches on the roof of the building.",
        "What is the farm vehicle parked beside?", "barn", "rooster",
        "What animal is perched on the building?",
    )
    add(
        "We played chess in two rooms. Downstairs [Mona], the only player wearing "
        "glasses, played [Edgar]. The match upstairs was between [Fiona] and [Otis].",
        "Who played against the person wearing glasses?", "Edgar", "Fiona",
    )
    add(
        "Two girls share a bunk bed. [Elsa] sleeps above [Ruby]. Across the aisle, "
        "[Toby] sleeps directly above [Colin]. The child in the lower bunk across "
        "the aisle from the girls is my nephew.",
        "Who sleeps directly above my nephew?", "Toby", "Colin",
    )
    add(
        "I took a shortcut past the [meadow] to avoid crossing the [swamp]. A "
        "tunnel runs from the [orchard] by the river to the [vineyard] beyond the hill.",
        "If I leave the riverside through the tunnel, where do I arrive?", "vineyard", "orchard",
    )
    add(
        "The label on the [tin] identifies it as the container for the smallest "
        "of four nesting dolls. The biggest goes in the [crate]. The [basket] and "
        "[carton] hold the two middle sizes.",
        "Which container holds the doll that fits inside all the others?", "tin", "carton",
    )
    add(
        "The letter from [Hazel] was addressed to [Blake]. Underneath it lay "
        "a note to [Duncan] from [Violet]. The recipient of the letter is my cousin.",
        "Who sent a letter to my cousin?", "Hazel", "Violet",
    )


    skill = "temporal"
    add(
        "The report of [hail] arrived at eleven. A call about [fog] had come "
        "in at eight, one hour after the first report of [snow]. Our only other "
        "call was about [wind] at half past nine.",
        "Which weather condition was reported at seven?", "snow", "wind",
        "Which weather condition was reported between nine and ten?",
    )
    add(
        "My sister learned to write [Spanish] last. Before that she had studied "
        "[Arabic] for a year, starting the day after her final lesson in [French]. "
        "Her first writing lessons of all were in [Greek].",
        "In which language did she first learn to write?", "Greek", "Arabic",
        "Which language did she study for a year?",
    )
    add(
        "The last ingredient I poured into the blender was [milk]. I had begun with "
        "[berries], adding [yogurt] right after them. The only other ingredient was "
        "[honey], drizzled in just before the final pour.",
        "What went into the blender last?", "milk", "yogurt",
        "What went into the blender second?",
    )
    add(
        "The town got a [pool] in its first year. A [gym] came a decade later. "
        "The [rink] opened on the twentieth anniversary of the town, two years "
        "after the [arena].",
        "Which facility opened eighteen years after the town was founded?", "arena", "pool",
        "Which facility did the town get in its first year?",
    )
    add(
        "I wrote down the order in which four ships left port. The [Heron] sailed "
        "right after the [Finch]. The [Raven] was already at sea when the first "
        "of those two left. The [Wren] waited until all three had gone.",
        "Which ship left first?", "Raven", "Heron",
        "Which ship was third to leave?",
    )
    add(
        "Our local paper printed the [review] on Friday and the [interview] on "
        "Monday of the same week. The [correction] ran the day after the Friday piece. "
        "The [cartoon] was in the Sunday edition at the end of that week.",
        "What did the paper print on Saturday?", "correction", "cartoon",
    )
    add(
        "Grandfather built the [greenhouse] after he retired. The [fountain] and "
        "the [patio] date from his last year at work. The [gazebo] was standing "
        "when he first took the job.",
        "Which structure was already there at the start of his employment?", "gazebo", "fountain",
    )
    add(
        "I gave [Rita] a lift at seven in the morning. By the time I picked up [Omar] at noon, "
        "[Bess] had already ridden with me at ten. I drove [Henry] home at dusk.",
        "Who got a ride before ten in the morning?", "Rita", "Henry",
    )
    add(
        "It takes a week to make our paper lanterns. We do the [painting] on "
        "day four. The [cutting] takes up day two, just after a full day of "
        "[planning]. We save the [folding] for day seven.",
        "Which step comes immediately after the first day of work?", "cutting", "painting",
    )
    add(
        "Four tracks made it onto the album. We recorded [Midnight] on the final "
        "day, [Whisper] on the opening day and [Tango] halfway through. [Drift] "
        "was recorded the day before we wrapped up.",
        "Which track did the band record first?", "Whisper", "Drift",
    )

    skill = "inference"
    add(
        "Each boat has seats for two adults. [Tony] booked three boats, "
        "[Ava] booked one, [Owen] booked four and [Joan] booked two. Everyone "
        "used every seat in their booking.",
        "Who booked seats for four adults?", "Joan", "Tony",
        "Who booked seats for six adults?",
    )
    add(
        "In this card game a crown earns five points and a sword earns two. "
        "[Joy] has two swords. [Neil] has one crown. [Cora] has one of each "
        "and [Zane] has three swords.",
        "Who scored four points?", "Joy", "Cora",
        "Who scored seven points?",
    )
    add(
        "My knitted hats come in two sizes. The [purple] and [orange] hats are "
        "small and the [pink] and [white] ones are large. In each size, only the second color "
        "listed has ear flaps.",
        "Which color is the small hat with ear flaps?", "orange", "white",
        "Which color is the large hat with ear flaps?",
    )
    add(
        "Here the striped umbrellas rent for a dollar more than the plain ones. "
        "A plain one costs three dollars. [Bill] and [Sara] each rented one "
        "for four dollars. [June] and [Drew] paid three each. The first and last "
        "people listed paid by card, the other two in cash.",
        "Who rented a striped umbrella and paid by card?", "Bill", "Sara",
        "Who paid cash for a striped umbrella?",
    )
    add(
        "To tune the instrument, raise any note below its target and lower any note "
        "above it. The string marked [Ruby] is on target. [Gold] is too high. "
        "[Jet] is just right and [Pearl] too low.",
        "Which string should be raised?", "Pearl", "Gold",
        "Which string should be lowered?",
    )
    add(
        "At the rescue center, animals weighing under ten pounds get the smaller "
        "carrier. The [terrier] weighs twelve pounds, the [spaniel] fourteen, "
        "the [poodle] ten and the [beagle] eight.",
        "Which dog gets the smaller carrier?", "beagle", "spaniel",
    )
    add(
        "At the jazz club a triangle beside a name means the player will take a solo. "
        "The list shows [Vince] with a triangle, [Asha] with a circle and "
        "both [Rex] and [Lola] with squares. There is only one solo tonight.",
        "Who will play the solo?", "Vince", "Rex",
    )
    add(
        "Usually each batch of bread takes two bags of flour. At [Harbor] "
        "we have three bags. The bakers at [Forest] have six, the ones at [River] "
        "have five, and [Hill] has just one. All four shops use the usual recipe today.",
        "Which shop has enough flour for three batches?", "Forest", "River",
    )
    add(
        "At this costume party guests wearing both a cape and a mask receive "
        "a prize. [Nick] came without either. [Lou] wore a cape alone, [Fern] "
        "wore both and [Wade] came in just a mask.",
        "Who qualifies for a prize?", "Fern", "Nick",
    )
    add(
        "To keep the room quiet each desk has a lamp instead of a bell. A steady light "
        "means keep working, and a flashing one means take a break. The lamps "
        "over [Cara] and [Hugh] are steady. The lamp for [Seth] is flashing. "
        "The one above [Lynn] is steady too.",
        "Who should stop working for a break?", "Seth", "Lynn",
    )
    return entries


def rows():
    """Alternate two independent instructions, keeping the whole contrast together."""
    styles = {
        "question_first": "I have a question about the lines below. {question}\n\n{passage}\n\n"
                          "Give just the word in those lines that answers my question.",
        "passage_first": "{passage}\n\n{question}\nUse one word as it appears above. "
                         "No explanation, please.",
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
