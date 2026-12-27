"""Independent 3.6 stories and paired tests of when the evidence runs out."""
import re

from evals import reading_cases


def pairs():
    stories = []
    marker = re.compile(r"\[([A-Za-z]+)\]")

    def add(text, question, answer, other, second_question=None):
        choices = tuple(marker.findall(text))
        passage = marker.sub(r"\1", text)
        if second_question:
            changed = passage
        else:
            swap = {answer: other, other: answer}
            changed = marker.sub(lambda m: swap.get(m[1], m[1]), text)
        stories.append((skill, passage, question, answer, changed, second_question or question, other, choices))

    skill = "literal"
    add("A pot of [basil] stood on the kitchen sill. I grew [sage] in a cracked teapot on the balcony "
        "and planted [mint] and [dill] along the fence.",
        "What grew in the teapot?", "sage", "basil", "Which herb stood on the sill?")
    add("From the pocket of his coat he took a [compass] and a [whistle]. Inside his boot was a [key]. "
        "He had tied a [bell] to the laces.",
        "What was inside the boot?", "key", "whistle", "Which signalling instrument came from his pocket?")
    add("We painted the boathouse door [yellow] and the shutters [white]. The walls were already [blue]. "
        "Only the roof remained its original shade of [green].",
        "What colour was the roof?", "green", "white", "What colour did we paint the shutters?")
    add("At rehearsal, [Reuben] checked the microphones as [Ciara] straightened the rows of chairs. "
        "Our pianist [Alba] was warming up while [Fritz] tuned his violin.",
        "Who tuned a violin?", "Fritz", "Alba", "Who was our pianist?")
    add("The pantry order called for [barley] and [rice]. We found [millet] in the wooden bin "
        "and some [oats] in a sack behind it.",
        "What grain was in the bin?", "millet", "oats", "Which grain was in the sack?")
    add("Our first photograph showed a [pelican] with a fish in its bill. "
        "A [heron] stood by a post while a [gull] and a [tern] flew overhead.",
        "Which bird had a fish in its bill?", "pelican", "heron")
    add("According to the tour leaflet, [Dunlow] has a restored windmill. "
        "The other stops are [Belwick] for lunch, [Fenby] for the fair and [Orton] for tea.",
        "Where is the restored windmill?", "Dunlow", "Orton")
    add("Before the storm we brought the [hammock] into the hall and put the [lantern] in the cellar. "
        "A [bucket] and a [broom] stayed outdoors.",
        "What did we put in the cellar?", "lantern", "hammock")
    add("The canteen makes [soup] at noon and serves [pasta] at night. "
        "Today's special is [quiche] with a side of [salad].",
        "Which dish is the special today?", "quiche", "pasta")
    add("The musicians left a [cello] under the stairs. I spotted a [flute] and a [trumpet] in the van "
        "and a [guitar] on the step.",
        "Which instrument was on the step?", "guitar", "flute")

    skill = "relation"
    add("The ferry north stops at [Roth] before its final stop at [Cade]. "
        "The boat travelling south visits [Holt] before docking at [Alton]. We took the boat going south.",
        "Where did our boat stop first?", "Holt", "Cade",
        "Where does the ferry going the opposite way end its trip?")
    add("My cousin [Nadia] owns an oak cabinet and my neighbour [Drew] a pine one. "
        "The maker of the pine cabinet was [Otis]. The oak one was built by [Willa].",
        "Who made my cousin's cabinet?", "Willa", "Otis",
        "Who built my neighbour's cabinet?")
    add("The violin teacher is our neighbour [Bram] and the piano teacher is [Elsa]. "
        "My nephew [Luis] takes violin lessons, while [Dara] takes piano lessons.",
        "Who teaches my nephew?", "Bram", "Luis",
        "Who studies with our neighbour?")
    add("Our compost goes to the grower of [pumpkins]. The grower of [onions] takes our straw. "
        "We also supply twine for [peas] and crates for [plums].",
        "Which crop does the recipient of our compost grow?", "pumpkins", "plums",
        "Which crop is grown by the recipient of our crates?")
    add("Our aunt sent a leather [saddle] and our uncle a silver [bridle]. "
        "In return we sent a brown [coat] to our uncle and a red [hat] to our aunt.",
        "What did we send to the person who gave us the leather gift?", "hat", "saddle",
        "Which gift came from the person who received the red present?")
    add("The canvas bag holds a wooden case containing a [ruler]. The leather bag holds a tin case "
        "containing a [pencil]. I put the [eraser] and [brush] loose in my pocket.",
        "Which tool is inside the case carried in the leather bag?", "pencil", "ruler")
    add("Each committee has its own clerk. The gardens clerk is [Yuri], the roads clerk is [Mina], "
        "and the housing clerk is [Noel]. Their supervisor [Greta] assigned the bridge review to roads.",
        "Who is the clerk of the committee reviewing the bridge?", "Mina", "Noel")
    add("The smaller ship bringing [cotton] flies a striped flag. A plain flag marks the ship bringing [wool]. "
        "The striped flag is visible from [Glenport] alone and the plain one from [Daleport] alone.",
        "From which harbour can you see the flag on the smaller ship?", "Glenport", "Daleport")
    add("The steep trail to the spring starts at the [mill]. The flat trail to the cave starts at the [forge]. "
        "We reached the [orchard] by continuing beyond the cave and the [meadow] by continuing past the spring.",
        "What did we reach beyond the end of the steep trail?", "meadow", "orchard")
    add("The team wearing [scarlet] represents the island and the team wearing [ivory] represents the valley. "
        "The valley beat the coast in [rowing] in the morning while the island won at [fencing] in the afternoon.",
        "Which colour did the afternoon winners wear?", "scarlet", "ivory")

    skill = "temporal"
    add("I heard the [horn] just as the gate opened. The [drum] came next. "
        "The [chimes] followed, and just as they fell silent the [organ] began.",
        "Which sound began last?", "organ", "chimes", "Which sound had just ended when the final one began?")
    add("When the [parcel] arrived on Tuesday, we had already received the [letter]. "
        "The [postcard] came on Thursday, one morning after the [invoice].",
        "Which delivery came second?", "parcel", "invoice", "What arrived the day before the last delivery?")
    add("The last stall to close sold [honey]. The stall selling [bread] closed just after "
        "the one selling [cheese]. Only the vendor of [flowers] had closed before those two.",
        "What did the third stall to close sell?", "bread", "flowers",
        "What did the first stall to close sell?")
    add("The last runner to set off was [Ren]. The other three left in quick succession. "
        "[Omar] went before both [Anita] and [Colin], in that order.",
        "Who set off first?", "Omar", "Ren", "Who set off after all three others?")
    add("We visited the [aquarium] after the [observatory] but before the [museum]. "
        "Our only other stop, the [market], was earlier than any of these visits.",
        "Which attraction was our third stop?", "aquarium", "observatory", "What was our second stop?")
    add("The [fog] rolled in after the [rain] stopped. A spell of [sunshine] had ended "
        "just before the first drops fell. The [wind] came last.",
        "Which weather event came first?", "sunshine", "wind")
    add("Our closing act was [magic]. We had opened with [poetry]. "
        "Between those acts came [juggling] followed by [dance], with no interval in the show.",
        "What was the second act?", "juggling", "dance")
    add("The cook added [lentils] at seven and [garlic] ten minutes earlier. The [parsley] went in last. "
        "The [carrots] went in five minutes before seven.",
        "What did the cook add second?", "carrots", "garlic")
    add("A watchmaker unpacked the [gears] after the [hands] but before the [springs]. "
        "The only other parts, the [screws], were unpacked first.",
        "Which parts did the watchmaker unpack third?", "gears", "springs")
    add("At first I could see only the [pier]. The [lighthouse] came into view shortly before "
        "the [cliffs]. Those were the last two landmarks to appear, the [fort] having appeared earlier.",
        "Which landmark appeared third?", "lighthouse", "fort")

    skill = "inference"
    add("Only a tool with a rubber grip can be borrowed for the outdoor class. "
        "The [hammer] has one. The [saw] and [file] have wooden grips. The [wrench] has no grip at all.",
        "Which tool meets the requirement for the class?", "hammer", "wrench",
        "Which tool lacks any grip?")
    add("Only the country house has a well. Our guide said [Hugo] lives in the town house "
        "and [Faye] in the country house. Both [Paz] and [Zoe] live in flats.",
        "Who can draw water from a well at home?", "Faye", "Hugo",
        "Who lives in a house without a well?")
    add("For the tournament the inn needs a guest who can play both games. [Mae] knows only chess, [Ravi] only darts, "
        "[Lin] knows chess and darts, and [Bruno] plays neither.",
        "Who qualifies for the inn's request?", "Lin", "Mae", "Who knows chess but cannot play darts?")
    add("The narrowest canal admits boats under four metres wide. Of the four boats, [Finch] measures five, "
        "[Raven] exactly four, [Swift] three and [Crane] six metres across.",
        "Which boat can enter the narrowest canal?", "Swift", "Raven",
        "Which boat's width equals the cutoff?")
    add("Every item with a bead goes into the red box, and everything else goes into the black box. "
        "Only the long [scarf] and the short [cap] have beads. The short [belt] and the long [shawl] have tassels.",
        "Which short item belongs in the red box?", "cap", "belt",
        "Which short item belongs in the black box?")
    add("Anyone who finishes both walks earns a badge. [Edie] missed the first, [Niko] the second "
        "and [Lara] both. Only [Joss] finished both walks.",
        "Which hiker met the badge requirement?", "Joss", "Edie")
    add("From Monday through Thursday, one of our four bakers makes rolls each day. [Gill] takes Monday and [Neil] takes Tuesday. "
        "Wednesday is reserved for [June]. Nobody takes two days. The remaining baker is [Amir].",
        "Who makes rolls on Thursday?", "Amir", "Neil")
    add("The archive accepts only numbered items that are dry. Our [poster] has a number and is dry. "
        "The [map] has no number, the [chart] is damp and the [atlas] is soaked.",
        "Which item is eligible for the archive?", "poster", "atlas")
    add("A crate needs both a lid and a label for dispatch. The [peaches] lack a label, "
        "the [pears] lack nothing, and the [apples] lack a lid. The [oranges] lack both.",
        "Which fruit is ready for dispatch?", "pears", "apples")
    add("On the notice board, a star means free entry and a circle means an evening performance. "
        "The [opera] has a circle alone, the [ballet] a star alone, the [concert] both marks and the [play] neither.",
        "Which event is free and takes place in the evening?", "concert", "ballet")
    return stories


# Counterbalance instruction, story type and the position of each answer in the text.
_FIRST = ({2, 3, 4, 5, 7}, {1, 3, 6, 7, 9}, {1, 3, 4, 6, 7}, {1, 2, 6, 8, 9})
_STYLES = {
    "question_first": "{question}\n\n{passage}\n\nGive just one word from the story.",
    "passage_first": "{passage}\n\n{question}\nAnswer by copying one word from the text.",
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


# Each exchange preserves the context and question. The replacement sentence
# supplies another fact from the same scene without resolving the question.
_EVIDENCE = (
    ("We put on a puppet show in the village square. Two visitors helped backstage.",
     "Ari took the tickets.", "Ari made the scenery.",
     "Who took the tickets?", "Ari"),
    ("My sister and I ordered drinks after skating. Her mug was warm to the touch.",
     "She chose cocoa.", "I chose tea.",
     "What drink did my sister choose?", "cocoa"),
    ("There were three baskets beside the gate. Only the one in the middle had a lid.",
     "The covered basket contained plums.", "The open basket on the right contained plums.",
     "What fruit was in the middle basket?", "plums"),
    ("A reviewer spent the night at our guest house. The owner met her in the morning.",
     "She had travelled from Leeds.", "Her train left for York.",
     "Which city did the reviewer travel from?", "Leeds"),
    ("The coach gave each swimmer a bathing cap. Maeve and Rox were first in line.",
     "Maeve got a purple one.", "The spare one was white.",
     "What colour was the cap given to Maeve?", "purple"),
    ("Three sculptures stood in the courtyard. Our guide preferred the tallest one.",
     "The tallest was made of bronze.", "The smallest was made of stone.",
     "What material was the guide's favourite made of?", "bronze"),
    ("We entered the allotment through a gap in the hedge. It was our first visit that year.",
     "We planted radishes beside the shed.", "The gardener planted beans by the wall.",
     "What did we plant beside the shed?", "radishes"),
    ("Aunt Belle owns two cats and a dog. All three were fast asleep in the sun.",
     "The dog's name is Teddy.", "One cat is called Fern and the other is called Pip.",
     "What is the name of the dog?", "Teddy"),
    ("The library offers classes for adults and children. Both groups use the upstairs room.",
     "Children study weaving on Fridays.", "Adults study pottery on Mondays.",
     "What craft do the children study?", "weaving"),
    ("The package was a birthday present from my cousin. He ordered it last week.",
     "He mailed it on Monday.", "I opened it on Sunday.",
     "On what day was the present mailed?", "Monday"),

    ("Four rescue workers attended the meeting. The chair asked for a volunteer to take notes.",
     "Nell agreed to do it.", "Nell suggested using a laptop.",
     "Who volunteered to record the meeting?", "Nell"),
    ("Our hiking group crossed the stream at noon. The bridge was still being repaired.",
     "We crossed on a raft.", "A raft was tied to a tree nearby.",
     "What did the hikers use to cross the stream?", "raft"),
    ("The twins carried matching lunch bags. Tessa had packed a different snack for each of them.",
     "Moss found dates in his.", "Their mother bought dates yesterday.",
     "What snack did Moss find?", "dates"),
    ("Our new neighbours keep goats and chickens. There is a pond behind their house.",
     "The goats sleep in the shed.", "A shed stands at the far end of the pond.",
     "Where do the goats sleep?", "shed"),
    ("The school team travelled to the regional finals. A storm delayed the return journey.",
     "The team went there by train.", "Our captain chose a window seat.",
     "How did the team travel to the finals?", "train"),
    ("A couple bought matching rings from a local workshop. Each ring bore a different engraving.",
     "The larger one showed a fox.", "The smaller one showed a fox.",
     "Which animal was engraved on the larger ring?", "fox"),
    ("We had agreed to bring flowers for our host. We passed several gardens on the way.",
     "We gave her a bunch of roses.", "There were roses near the river.",
     "Which flowers did we give our host?", "roses"),
    ("Three volunteers each carried a box to the attic. All the boxes were the same size.",
     "Jade carried the heaviest box.", "Jade went up the stairs first.",
     "Who took the heaviest load?", "Jade"),
    ("My brother ordered a bicycle from the shop down the hill. He tried two sizes before deciding.",
     "He chose a frame made of steel.", "The display model had a steel frame.",
     "What was the frame of his chosen bicycle made of?", "steel"),
    ("A photographer took pictures at our wedding. Afterwards we walked down to the harbour.",
     "The photographer was called Ruth.", "One guest was called Ruth.",
     "What was the photographer's name?", "Ruth"),

    ("The northbound bus stops at two villages. A southbound bus serves a different route.",
     "The northbound service visits Tern before Holt.", "The southbound service visits Tern before Holt.",
     "Which village does the northbound bus visit last?", "Holt"),
    ("Our dentist and our baker work in neighbouring streets. Only one of them cycles to work.",
     "The dentist is named Ivo and rides a bike.", "The baker is named Cora and takes the bus.",
     "What is the name of the person who cycles?", "Ivo"),
    ("Every parcel bound for the island left on the early boat. All other parcels left by road.",
     "The harp went on the boat.", "The violin went by road.",
     "Which instrument was bound for the island?", "harp"),
    ("The person holding the flag leads the march. The drummer always walks at the rear.",
     "Marek played the drum today.", "Marek carried the flag today.",
     "Who walked at the rear today?", "Marek"),
    ("My parents bought a rug and a vase at auction. They paid for only one of them in cash.",
     "They paid for the rug by card.", "They paid for delivery by card.",
     "Which purchase was paid for in cash?", "vase"),
    ("Our two neighbours each grow a different fruit. The taller neighbour owns a green truck.",
     "The owner of the truck grows figs.", "The owner of the truck sells figs for a friend.",
     "What fruit does the taller neighbour grow?", "figs"),
    ("A storm blew a branch across the lane. Our first visitor arrived on foot that morning.",
     "Ada arrived before anyone else.", "Ada had helped clear the lane.",
     "Who was the first visitor to arrive that morning?", "Ada"),
    ("Only the winner of the junior race got a watch. The winner of the senior race got a medal.",
     "Olga won the watch.", "Olga won a medal.",
     "Who won the junior race?", "Olga"),
    ("A lantern in the window means that the shop is open. My walk home took me past several shops.",
     "I saw a lantern in the window of the bakery.", "I passed a bakery on the way.",
     "Which shop showed the signal for being open?", "bakery"),
    ("The guest who had travelled furthest was given the quiet room. All the other rooms faced the road.",
     "A guest called Rene had the quiet room.", "A guest called Rene stayed in a room facing the road.",
     "Who had made the longest journey?", "Rene"),

    ("The last ferry leaves soon after the harbour clock strikes. We watched two boats come in.",
     "The first carried coal and the second carried salt from Spain.", "The first carried coal and the second carried salt.",
     "Which country did the second cargo come from?", "Spain"),
    ("Every team was assigned a hut for the night. Only the hut beside the stream had a stove.",
     "The climbers stayed beside the stream.", "The climbers collected water at the stream.",
     "Which group had a stove in its hut?", "climbers"),
    ("The school was the first stop for the message, followed by the town hall and then the fire station.",
     "Ben received it at the town hall.", "Ben collected it at the school.",
     "Who received the message at its second stop?", "Ben"),
    ("One apprentice worked with wood and another with glass. Each spent the summer making gifts.",
     "The glassworker made bowls.", "The woodworker made bowls.",
     "What gifts did the apprentice who worked with glass make?", "bowls"),
    ("The only cottage with a porch belonged to the youngest of the three cousins.",
     "The youngest cousin was named Lara.", "The eldest cousin was named Lara.",
     "Who owned the cottage with the porch?", "Lara"),
    ("The morning shift begins as the night shift ends. The two shifts have different supervisors.",
     "Kai oversees the morning workers.", "Kai oversees the night workers.",
     "Who supervises the shift that starts at the handover?", "Kai"),
    ("Both runners finished before dusk. The faster one won a place in the final.",
     "Pia finished ahead of Leon.", "Pia wore red and Leon wore blue.",
     "Who qualified for the final?", "Pia"),
    ("One orchard supplies the stall beside the fountain. Another supplies the stall by the church.",
     "The fruit beside the fountain is grown in Kent.", "The fruit beside the church is grown in Kent.",
     "Where is the fruit sold by the fountain grown?", "Kent"),
    ("Only the person on the door has a list of names. Everyone else was setting up chairs.",
     "Dina was checking the list.", "Dina was arranging the chairs.",
     "Who was on the door?", "Dina"),
    ("The guide chose a different trail each afternoon. Only the final walk ended at a lake.",
     "The last trail was called Willow.", "The first trail was called Willow.",
     "What was the name of the trail to the lake?", "Willow"),
)


def missing():
    """Return matched (supported, insufficient) examples with identical instructions."""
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
