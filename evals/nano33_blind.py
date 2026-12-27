"""Author-reserved Nano 3.3 reading pairs. No prompt, passage or answer may be used for fitting."""
import re

from evals import reading_cases


def pairs():
    """Bracket mentions only in the annotated source. Swap facts or ask a new question."""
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
        "The family kept [rabbits] in the shed behind the house. Out on the hill [sheep] grazed "
        "among the stones. We could hear [geese] on the far side of the hedge and [horses] in the lane.",
        "What animals lived in the shed?", "rabbits", "sheep",
        "What animals were grazing on the hill?",
    )
    add(
        "A postcard from [Venice] arrived this morning. The envelope from [Brussels] held two "
        "tickets. My cousin who lives in [Lima] sent a photograph and her sister in [Oslo] wrote a long letter.",
        "Which city did the tickets come from?", "Brussels", "Lima",
        "In what city did the sender of the photograph live?",
    )
    add(
        "During the move I wrapped the [globe] in a blanket and slipped the [atlas] into my "
        "backpack. The [compass] went in my pocket. Somehow the [telescope] stayed behind.",
        "What did I put in my backpack?", "atlas", "telescope",
        "What did I leave behind in the move?",
    )
    add(
        "I used to admire the [tulips] outside the library. Now there are [roses] along that wall, "
        "[daisies] beside the steps and a row of [lilies] under the clock.",
        "Which flowers are by the steps?", "daisies", "lilies",
        "Which flowers grow under the clock?",
    )
    add(
        "By the time the crew arrived, [Juan] had put up a tent. [Elena] set out the cups. "
        "Someone had to fetch drinking water, so [Marie] went to the pump while [Owen] lit the stove.",
        "Who lit the stove?", "Owen", "Marie",
        "Who went to the pump?",
    )
    add(
        "The label inside the old [violin] bears a royal seal. A [cello] with a cracked neck "
        "stands near a small [harp]. In a separate case lies a silver [flute].",
        "Which instrument bears a royal seal inside?", "violin", "cello",
    )
    add(
        "At the crossing [Nora] flagged down a taxi for us. Despite the rain [Neil] wanted "
        "to walk. We waved to [Paula] at the bus stop and [Jon] on his bicycle.",
        "Who flagged down a taxi?", "Nora", "Paula",
    )
    add(
        "Several bolts of [silk] were stacked in the window. The merchant kept [velvet] in a "
        "locked cabinet but displayed [linen] and [cotton] on open shelves.",
        "Which fabric was in a locked cabinet?", "velvet", "cotton",
    )
    add(
        "A roll of [paper] fell off my desk. As I reached for it, I spilled [ink] across a "
        "square of [felt] and knocked some [chalk] onto the floor.",
        "What material was the square made of?", "felt", "paper",
    )
    add(
        "On the map, a broad [river] divides the county. South of the [forest] is a dry "
        "[lake]. The only landmark marked in red is a narrow [canyon].",
        "Which landmark is marked in red?", "canyon", "river",
    )

    skill = "relation"
    add(
        "I borrowed a paddle from [Leo]. His partner [Iris] borrowed a jacket from [Tess]. "
        "The fourth person in our boat, [Hugo], had lent me a dry bag.",
        "Who borrowed a jacket?", "Iris", "Tess",
        "Who lent a jacket to the partner of the person who lent me a paddle?",
    )
    add(
        "In our railway carriage [Ben] and [Zoe] shared the front bench. Behind the former sat [Grace]. "
        "The seat behind the latter was taken by [George].",
        "Who sat behind the first person named on the front bench?", "Grace", "George",
        "Who sat behind the second person named on the front bench?",
    )
    add(
        "The oldest sister, [June], owns a bakery. Her brother [Max] owns a dairy. "
        "Their younger sister [Clara] works for him. The bakery owner hired [Ray] to deliver bread.",
        "Which sister works for the owner of the dairy?", "Clara", "June",
        "Which sister employs the bread delivery worker?",
    )
    add(
        "At our reunion I learned that [Amber] is the mother of [Evan]. His daughter is called [Ella]. "
        "Her little brother [Sam] still has to stand on a stool to reach the tap.",
        "What is the name of the only grandson mentioned?", "Sam", "Amber",
        "What is the name of the grandmother in this family?",
    )
    add(
        "The jug of [lemonade] is on the tray with the honey cake. Next to the apple pie I "
        "put [tea]. The [water] stands beside the spoons. On the tray with the cheese there is [coffee].",
        "Which drink shares a tray with the cake?", "lemonade", "coffee",
        "Which drink shares a tray with the cheese?",
    )
    add(
        "The architect [Luis] drew a house for [Rita]. Her next-door neighbor [Sara] later asked "
        "the same architect to design a shop for [Eric].",
        "Who lives next door to the person who requested the shop design?", "Rita", "Sara",
    )
    add(
        "For the parade a [badger] walked directly ahead of a [panda]. A [zebra] followed "
        "the second animal closely, while a [camel] brought up the rear.",
        "Which animal walked directly behind the leader?", "panda", "camel",
    )
    add(
        "Last summer [Theo] founded a band with [Ruby]. The singer [Paul] joined the group with his "
        "brother [Luke], who plays bass at every show.",
        "What is the name of the bass player's brother?", "Paul", "Theo",
    )
    add(
        "I secured the [kite] to the [post] with one rope. I used a second rope to secure "
        "the [boat] to the [tree].",
        "What did I secure the second load to?", "tree", "post",
    )
    add(
        "The captain, [Ada], chose [Milo] as deputy. When the captain was away, the deputy "
        "picked [Tom] to help [Lucy] with the inventory.",
        "Who appointed the person who assigned help with the inventory?", "Ada", "Lucy",
    )

    skill = "temporal"
    add(
        "The lanterns were packed after the [flags] but before the [ropes]. We put away "
        "the [chairs] before we began packing anything else. The [tables] went last.",
        "What did we put away first?", "chairs", "tables",
        "What did we put away at the very end?",
    )
    add(
        "On Saturday [Mark] performed right after the opening act. [Jill] closed the show. "
        "Between those two performances came [Jack]. The opening act was [Alma].",
        "Who performed first?", "Alma", "Mark",
        "Who was second on stage?",
    )
    add(
        "The baker brought out the [pies] at noon. A quarter of an hour earlier she had "
        "set out the [rolls]. The [cakes] appeared at one, the [buns] at half past eleven that morning.",
        "Which goods appeared first that morning?", "buns", "rolls",
        "Which goods came out just before noon?",
    )
    add(
        "Once the [drums] fell silent, the [horns] began. The [bells] sounded only after "
        "these two groups had finished. The [pipes] had finished before anyone else played.",
        "Which instruments played second?", "drums", "horns",
        "Which instruments played third?",
    )
    add(
        "Our flight to [Delhi] came a day after our flight to [Rome]. The trip to [Tokyo] "
        "came the following week. We reached [Paris] even later.",
        "Which city did we fly to first?", "Rome", "Delhi",
        "Which city did we fly to second?",
    )
    add(
        "The parade took place in [Bristol]. The contest was moved to [York] and "
        "the speech to [Bath]. The picnic in [Leeds] was the final event. We gave the speech just before the picnic.",
        "In which city did the next to last event occur?", "Bath", "Bristol",
    )
    add(
        "One guest arrived each hour. [Beth] arrived immediately before [David], who was "
        "last. Before either of them came [Finn], an hour after [Sara].",
        "Who was the second guest to arrive?", "Finn", "Beth",
    )
    add(
        "The gallery added the [bust] in spring and the [mask] in summer. In early "
        "autumn it acquired the [vase] as well. The [coin] had been there since the previous winter.",
        "Which object was in the gallery before the spring acquisition?", "coin", "mask",
    )
    add(
        "We served [salad] just before the main course and [soup] just after the opening "
        "snack of [nuts]. The main course was [fish]. There were only four courses.",
        "Which course came third?", "salad", "soup",
    )
    add(
        "The theater played [Hamlet] at dusk. A showing of [Macbeth] followed at night. "
        "The same day, [Othello] had opened at noon after a morning performance of [Lear].",
        "Which play began latest that day?", "Macbeth", "Lear",
    )

    skill = "inference"
    add(
        "A blue ticket guarantees entry and no other ticket is accepted. [Rose] has a yellow one and "
        "[Alex] has a red one. [Emma] left hers at home. [Cole] has a blue one.",
        "Who has permission to enter?", "Cole", "Rose",
        "Who would be allowed in if only yellow tickets were accepted instead?",
    )
    add(
        "Each shelf can take exactly one basket. The [pear] basket needs a cold shelf. "
        "The [lime] basket needs a dry shelf. The [plum] and [fig] baskets need neither.",
        "Which fruit should go on the only chilled shelf?", "pear", "lime",
        "Which fruit needs the shelf farthest from moisture?",
    )
    add(
        "In our game a circle earns one point, a square earns two and a star earns three. "
        "[Meg] drew a circle, [Ian] drew a square, [Eli] drew a star and [Ava] drew nothing.",
        "Who finished with exactly one point?", "Meg", "Eli",
        "Who won by scoring the most points?",
    )
    add(
        "A parcel only moves if its seal is intact and its stamp is valid. The [white] parcel "
        "has a broken seal. The [black] one has a good seal and a current stamp. The [blue] one has an expired "
        "stamp and a good seal. The [pink] one lacks both.",
        "Which parcel meets both requirements for shipment?", "black", "blue",
        "Which parcel needs just a fresh stamp because its current one has expired?",
    )
    add(
        "On this island, shop signs show a leaf for food and a wheel for repairs. "
        "The [orchard] sign has neither, the [inn] has a leaf, the [mill] a wheel "
        "and the [castle] only a crown.",
        "Which place advertises repairs?", "mill", "inn",
        "Which place advertises food?",
    )
    add(
        "Every child who visited both museums earned a badge. [Sally] and [Beth] saw only the "
        "art museum. [Will] visited just the science museum. [James] saw both.",
        "Who qualified for the badge by visiting both museums?", "James", "Beth",
    )
    add(
        "A visitor may borrow a bicycle by leaving either a hat or a shoe. [Amy] left a "
        "glove, [Cal] left a scarf, [Jay] left nothing and [Lou] left a shoe.",
        "Who met the requirement to borrow a bicycle?", "Lou", "Amy",
    )
    add(
        "The winning jar holds an even number of marbles. The [red] jar holds six, the "
        "[tan] one five, the [gold] one nine and the [green] one three.",
        "Which jar wins?", "red", "green",
    )
    add(
        "The aquarium needs fish that prefer shade. The [minnows] swim only in sunlight. The "
        "[guppies] seek dark corners. The [carp] and [trout] both prefer bright light.",
        "Which group of fish would suit the aquarium?", "guppies", "trout",
    )
    add(
        "Each room with a skylight needs a blind. The [den] and the [hall] have no skylights. "
        "The [attic] has two skylights, while the [study] has no windows at all.",
        "Which room needs a blind?", "attic", "study",
    )
    return entries


# Each set selects five question-first stories per skill. Alternate the assignment
# for the crossover without splitting a pair or changing the order of the stories.
_FIRST = ({0, 1, 6, 8, 9}, {0, 2, 4, 5, 8}, {0, 2, 5, 8, 9}, {0, 3, 4, 5, 7})
_STYLES = {
    "question_first": "Could you answer this from the excerpt?\n{question}\n\n{passage}\n\n"
                      "Copy one word from the excerpt for your entire reply.",
    "passage_first": "Use this account to settle a question.\n\n{passage}\n\n{question}\n"
                     "Respond with just a single word exactly as written in the account.",
}


def rows():
    """One balanced 80-question comparison, then its order-matched crossover."""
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
