"""Reserved matched reading test. Exclude the passages, questions and styles from training."""
import re

from evals import reading_cases


def pairs():
    """Strip the four mention markers before rendering any prompt."""
    entries = []
    marker = re.compile(r"\[([A-Za-z]+)\]")

    def add(scene, question, first, second, followup=None):
        words = tuple(marker.findall(scene))
        text = marker.sub(r"\1", scene)
        swap = {first: second, second: first}
        alternate = text if followup else marker.sub(lambda match: swap.get(match[1], match[1]), scene)
        entries.append((skill, text, question, first, alternate, followup or question, second, words))

    skill = "literal"
    add(
        "Mum had packed [carrots] for the walk and a little bag of [raisins] for the train home. "
        "At the farm we bought [peaches] from the stall. Our guide gave us [walnuts] as a gift.",
        "What did the guide give us?", "walnuts", "peaches",
        "What did we buy at the farm stall?",
    )
    add(
        "I pinned the [map] above the radiator in my office. The [diploma] still hangs over "
        "the desk. There is a [calendar] by the window and a [poster] behind the door.",
        "What hangs above the radiator?", "map", "poster",
        "Which item is behind the door?",
    )
    add(
        "At the reunion everyone talked about travel. My aunt flew to [Dublin] on business. "
        "My brother took a ferry to [Calais]. My cousins drove to [Bristol] and my uncle "
        "went by rail to [York].",
        "Where did my brother go?", "Calais", "York",
        "Which city did my uncle visit by train?",
    )
    add(
        "At rehearsal the conductor asked the [horns] to play more softly. The [violins] were "
        "told to start again. The [drums] stayed silent and the [cellos] practiced a new tune.",
        "Which instruments were asked to start over?", "violins", "horns",
        "Which instruments did the conductor want to be quieter?",
    )
    add(
        "One display featured a [shell] from a beach on the western coast. There was a [fossil] "
        "from an old quarry and a [bone] from a cave. Our newest exhibit was a [tooth] from the riverbed.",
        "Which object had come from the beach?", "shell", "fossil",
        "What came from the quarry?",
    )
    add(
        "Four different patterns were printed on the new fabric. The cushions showed [leaves] "
        "and the curtains showed [stars]. We picked a pattern of [boats] for the quilt "
        "and one of [birds] for the rug.",
        "Which pattern was chosen for the quilt?", "boats", "leaves",
    )
    add(
        "There were four finalists in the youth talent show. The judges gave [Otis] a medal "
        "for singing and [Isla] a prize for dancing. The comedy award went to [Rosa] and "
        "the prize for magic went to [Jude].",
        "Who earned the award for comedy?", "Rosa", "Jude",
    )
    add(
        "Our street has several shops. A [bakery] occupies the corner. Between a [florist] "
        "and a [bookshop] is a courtyard with a fountain. The [pharmacy] has a clock above its sign.",
        "Which shop has a clock over its sign?", "pharmacy", "bakery",
    )
    add(
        "I found the [key] inside an old boot when we cleared the loft. A [penny] rolled out "
        "of a box of toys. There was a [button] behind the trunk and a [bead] under the carpet.",
        "What was inside the boot?", "key", "button",
    )
    add(
        "A visitor recorded four animals at the water hole. A [zebra] drank for several minutes. "
        "A [rhino] rolled in mud while a [giraffe] fed on leaves. A [lion] slept in the shade.",
        "Which animal rolled in the mud?", "rhino", "lion",
    )

    skill = "relation"
    add(
        "My desk faces a row of four lockers. The one at the far left belongs to [Hugo]. "
        "The next belongs to [Iris], then comes the one for [Gail]. The last is for [Ross].",
        "Whose locker is immediately to the left of the second locker?", "Hugo", "Ross",
        "Whose locker is just to the right of the third locker?",
    )
    add(
        "Our treasurer [Nora] reports to our president [Alan]. The two other club officers, "
        "[June] and [Mark], both report directly to the treasurer. Nobody reports to anyone else.",
        "Who has exactly one person reporting directly to them?", "Alan", "Nora",
        "Who has two people reporting directly to them?",
    )
    add(
        "The [lodge] where we spent the night is uphill from the [lake]. The [tower] is even higher "
        "than our overnight stop. The [gate] stands at an elevation below the water level.",
        "Which place is highest on the trail?", "tower", "lodge",
        "Which place is second highest?",
    )
    add(
        "Four different fruits entered the contest. The [apple] from our garden weighed less "
        "than the [mango]. The [pear] was the heaviest of all. Only the [plum] weighed less than our garden entry.",
        "Which fruit outweighed every other entry?", "pear", "mango",
        "Which fruit finished second by weight?",
    )
    add(
        "The shuttle makes four stops in a loop. Starting at the [mall] it goes to the [beach], "
        "then to the [park] and finally to the train [station] before returning to the starting point.",
        "What is the second stop after the train stop?", "beach", "park",
        "Where does the shuttle stop two stops after the starting point?",
    )
    add(
        "The shortest ribbon is [black]. The [red] one is longer than the shortest but shorter "
        "than the [gold] one. The [green] ribbon is longer than all three.",
        "What color is the longest ribbon?", "green", "red",
    )
    add(
        "During a relay [Fern] handed the baton to [Kate]. The next runner was [Seth]. "
        "The last handoff was to [Drew], who ran across the finish line.",
        "Who received the baton from the third runner?", "Drew", "Kate",
    )
    add(
        "The [bronze] box contains the [silver] box. Inside that box is a [wooden] one, "
        "which in turn holds a [paper] box. The boxes are all closed.",
        "Which box encloses the other three?", "bronze", "silver",
    )
    add(
        "In the garden a straight path runs from the [shed] past the [pond], then past "
        "the [bench], and ends at the [arch]. There are no other landmarks on it.",
        "Which landmark do I pass second on the return trip, excluding the two endpoints?", "pond", "bench",
    )
    add(
        "In the family tree [Betty] is the mother of [Philip]. His only child is [Lynn]. "
        "Her son is [Oscar], the youngest of the four people on the chart.",
        "Who is the grandchild of the oldest generation on this chart?", "Lynn", "Betty",
    )

    skill = "temporal"
    add(
        "The jazz festival opened on Friday with a performance by [Sasha]. On Sunday we saw "
        "[Adele] sing. The Saturday concert featured [Lola]. The closing act on Monday was [Jack].",
        "Who performed the day before the closing act?", "Adele", "Sasha",
        "Who performed the day before the Saturday concert?",
    )
    add(
        "The roofers installed the [tiles] in April, a month after fitting the [beams]. "
        "They had put up the [scaffolding] in February. The [gutters] were fitted in May.",
        "What went up first?", "scaffolding", "beams",
        "What did the roofers fit in the month immediately before April?",
    )
    add(
        "Our first class after lunch was [music]. We had [history] just before lunch. "
        "School ended with [science]. The morning had begun with [art]. We had only four classes.",
        "Which class came first in the morning?", "art", "history",
        "Which class came second that day?",
    )
    add(
        "Four ships passed through the lock on the same afternoon. The [Comet] arrived at four. "
        "The [Dawn] came at noon and the [Star] at three. The [Moon] arrived just after one.",
        "Which ship was the second to arrive?", "Moon", "Star",
        "Which ship arrived at three in the afternoon?",
    )
    add(
        "The weather log says [rain] started at eight in the morning. Before that we had seen "
        "[fog] at dawn. The sky cleared for [sunshine] at noon. The day ended with [snow].",
        "What did the log record next after the wet spell at eight?", "sunshine", "snow",
        "What came last in the log?",
    )
    add(
        "The [van] crossed the bridge directly after the [bus]. The [truck] had crossed "
        "before either of them, and the [car] was last. No other vehicle crossed.",
        "Which vehicle crossed third?", "van", "truck",
    )
    add(
        "By Wednesday the painters had finished the [kitchen]. They had painted the [bedroom] "
        "on Monday and the [hall] on Tuesday. The [study] was painted on Thursday. They finished one room each day.",
        "Which room did they finish immediately before Thursday?", "kitchen", "hall",
    )
    add(
        "The first train to leave the depot was bound for [Durham]. Two hours after that train "
        "a service left for [Leeds]. A train for [Hull] departed between them. The final departure was for [Bath].",
        "What was the destination of the third departure?", "Leeds", "Hull",
    )
    add(
        "A message from [Felix] arrived at midnight. During the previous evening I had already "
        "heard from [Mary] at nine and [Tess] at seven. At ten that evening [Dean] left a message too.",
        "Whose message came earliest?", "Tess", "Felix",
    )
    add(
        "At the fair we saw the [circus] in the big tent after the [parade]. We had visited the "
        "[market] before seeing either. After leaving the tent we went to the [concert].",
        "What did we attend last?", "concert", "market",
    )

    skill = "inference"
    add(
        "The only way to claim a free book is to collect at least four stamps. We counted "
        "two for [Ian], three for [Dora], five for [Sara] and one for [Bill].",
        "Who collected enough stamps to claim the book?", "Sara", "Dora",
        "Who fell just one stamp short?",
    )
    add(
        "The pots need water when the soil is dry and shade when the leaves curl. The [ivy] "
        "has neither problem. The [fern] has both. The [rose] has only dry soil and the [mint] "
        "has only curling leaves.",
        "Which plant needs shade but no water?", "mint", "rose",
        "Which plant needs water but no shade?",
    )
    add(
        "A blank square in the timetable means a day off. A cross stands for work at home. "
        "The square for [Eva] has a cross. For [Ted] there is a dot. The square for [Ruby] is blank "
        "and the one for [Sam] has a dot.",
        "Who works at home?", "Eva", "Ruby",
        "Who has the day off?",
    )
    add(
        "Each game starts with ten points. A correct guess adds two and a mistake costs one. "
        "[Ben] guessed correctly once. [Max] made one mistake. [Joy] had no turns. [Roy] made two mistakes.",
        "Who ended with twelve points?", "Ben", "Roy",
        "Who ended with eight points?",
    )
    add(
        "Only a sealed envelope bearing a number goes in the safe. The [purple] envelope "
        "has a number but is open. The [white] one is open and blank. The [gray] one is sealed "
        "but blank. The [pink] one is sealed and numbered.",
        "What color is the envelope that belongs in the safe?", "pink", "purple",
        "What color is the envelope that needs sealing but already has a number?",
    )
    add(
        "Members may use the darkroom if and only if they have both a key and a pass. [Noel] "
        "has just a key. [Jean] has both. [Carl] has no pass and [Fran] has only a pass.",
        "Who may use the darkroom?", "Jean", "Fran",
    )
    add(
        "We can take one of four paths to the lake and must arrive within ten minutes. The [north] "
        "path takes eleven minutes, [east] eight, [south] fifteen and [west] twelve.",
        "Which path will get us there in time?", "east", "north",
    )
    add(
        "Only the seed that floats should be discarded. The [bean] seed sank immediately. The [pea] seed "
        "also went to the bottom. The [pumpkin] seed stayed on the surface while the [melon] seed sank.",
        "Which seed should be discarded?", "pumpkin", "bean",
    )
    add(
        "At this cafe a red sticker indicates a hot drink. A yellow one indicates a cold drink. "
        "The [coffee], [cocoa] and [milk] all have red stickers. The [tea] has a yellow sticker.",
        "Which drink is served cold?", "tea", "milk",
    )
    add(
        "For our picnic we chose the only day with no rain forecast. The outlook for [Friday] "
        "was clear skies. The forecasts for [Monday] and [Saturday] predicted showers, and [Sunday] looked rainy.",
        "Which day did we choose?", "Friday", "Saturday",
    )
    return entries


_FIRST = ({2, 3, 4, 5, 7}, {1, 3, 6, 7, 9}, {1, 3, 4, 6, 7}, {1, 2, 6, 8, 9})
_STYLES = {
    "question_first": "I have a question about a short text. {question}\n\n{passage}\n\n"
                      "Give me the exact word from the text. Leave out all other words.",
    "passage_first": "Below is a paragraph to read.\n{passage}\n\n{question}\n"
                     "Your reply should consist of one word taken directly from the paragraph.",
}


def rows():
    """Keep the story order fixed and reverse the instruction layout on the second visit."""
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
