"""New reading pairs for the Nano 3.1 comparison. No training examples."""

import re


def pairs():
    """Mark four mentions per scene, changing either the question or two facts."""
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
        "The bookbinder used [linen] for the spine of my atlas. She covered the corners in "
        "[leather] and lined the inside with [silk]. A length of [cotton] tied the parcel shut.",
        "What material did the bookbinder use for the spine?", "linen", "cotton",
    )
    add(
        "For the radio play, [Hugo] read the stage directions aloud at rehearsal. "
        "[June] made the sound of thunder with a metal sheet. [Leon] played both brothers "
        "and [Vera] sang the opening tune.",
        "Who made the sound of thunder?", "June", "Leon",
    )
    add(
        "There was a dent in the [kettle] when we unpacked. The [pitcher] had lost its handle, "
        "the [bowl] had a crack right through the base and the [plate] was in six pieces.",
        "Which item had a crack through its base?", "bowl", "kettle",
    )
    add(
        "New signs at the junction give distances in miles. It is three miles to [Barton], "
        "six to [Marlow] and four to [Norton]. A wooden finger pointing up the hill says "
        "two miles to [Clifton].",
        "Which village is two miles away according to the sign?", "Clifton", "Marlow",
    )
    add(
        "On the new mural a [whale] carries the lighthouse on its back. A [seal] balances "
        "a beach ball nearby. A [gull] and a [puffin] share a red umbrella.",
        "Which animal carries the lighthouse in the mural?", "whale", "seal",
    )
    add(
        "Of the four boxes delivered to the bakery, the one marked [peaches] was empty. "
        "The box of [plums] was leaking. The [apples] and [pears] arrived in good condition.",
        "What fruit was named on the empty box?", "peaches", "plums",
        "What fruit was in the leaking box?",
    )
    add(
        "Our teacher put a compass in the [yellow] bag. The [green] one held a whistle "
        "and the [purple] one held a magnifying glass. She kept the [orange] bag for herself.",
        "What color was the bag with the magnifying glass?", "purple", "green",
        "What color was the bag with the whistle?",
    )
    add(
        "At the repair clinic, [Oscar] worked on a sewing machine while [Maya] fixed a fan. "
        "[Felix] brought a broken toaster from home and [Grace] took it apart for him.",
        "Who took the toaster apart?", "Grace", "Felix",
        "Who brought the toaster to the clinic?",
    )
    add(
        "For a sip of water there is a fountain in the [courtyard]. Inside the museum "
        "you can leave your coat in the [lobby], buy a postcard in the [shop] or have "
        "lunch on the [terrace].",
        "Where can visitors leave a coat?", "lobby", "terrace",
        "Where can visitors have lunch?",
    )
    add(
        "The gardener's notebook says the [mint] went into pots and the [thyme] stayed in "
        "the ground. She dried the [sage] in bunches and froze the [basil] in cubes of oil.",
        "Which herb did she dry?", "sage", "basil",
        "Which herb did she freeze?",
    )

    skill = "relation"
    add(
        "Four farms sell cheese at the market. The stall run by [Fern] stands next to "
        "the fountain. [Briar] has the stall beside the clock. [Heath] and [Brook] share "
        "a stall under the arch. I bought my cheese at the stall beside the clock.",
        "Which farm sold me my cheese?", "Briar", "Brook",
    )
    add(
        "Of our four cousins, [Nora] and [Ellis] went to see a puppet show. "
        "[Cora] lent her bicycle to [Joel]. On his way home he left the borrowed "
        "bicycle at our gate.",
        "Whose bicycle was left at the gate?", "Cora", "Nora",
    )
    add(
        "In the theater, [Iris] sits directly behind [Abel] on the left side of the aisle. "
        "On the right side, [Drew] sits directly behind [Tess]. Of these four people, the "
        "one farther forward on the right has a spare ticket.",
        "Who has a spare ticket?", "Tess", "Abel",
    )
    add(
        "The [willow] stands by the well, the [maple] by the shed, the [pine] by the "
        "footbridge and the [birch] by the wall. The tree by the well has a swing.",
        "What kind of tree holds the swing?", "willow", "pine",
    )
    add(
        "In our quilt each patch stands for a season. A snowflake means [winter], a kite "
        "means [spring], a sailboat means [summer] and a pumpkin means [autumn]. The kite "
        "patch has come loose.",
        "Which season does the loose patch represent?", "spring", "winter",
    )
    add(
        "The ferry from [Oakport] uses the west pier. Ferries from [Millbay] and [Stonehaven] "
        "use the east and north piers respectively. The ferry from [Seaton] uses the south pier. "
        "A wedding party landed at the east pier and a choir at the north pier.",
        "From which town did the wedding party sail?", "Millbay", "Stonehaven",
        "From which town did the choir sail?",
    )
    add(
        "The innkeeper gave the [attic] key to the painter and the [cellar] key to the plumber. "
        "The [pantry] key went to the cook and the [garage] key to the driver. "
        "The driver returned a key at noon and the cook returned one at dusk.",
        "Which room did the key returned at noon open?", "garage", "pantry",
        "Which room did the key returned at dusk open?",
    )
    add(
        "At the dog show [Bess] wore a striped collar, [Dash] wore a plain one, [Patch] wore "
        "a spotted one and [Rex] wore one with stars. The dog with stars won the sprint. "
        "The dog with stripes won the jumping contest.",
        "Which dog won the jumping contest?", "Bess", "Rex",
        "Which dog won the sprint?",
    )
    add(
        "A red thread runs from the photograph of [Helen] to the word violin. A blue one "
        "links [Sid] to the harp, a white one links [Zoe] to the flute and a black one "
        "links [Neil] to the cello. The flute is on loan from the school and the violin "
        "belongs to the music shop.",
        "Whose photograph is linked to the instrument on loan from the school?", "Zoe", "Helen",
        "Whose photograph is linked to the instrument belonging to the music shop?",
    )
    add(
        "In our relay team of four, [Amir] took the baton from [Dana] at the last exchange. "
        "At the first exchange, [Beth] had taken it from [Luis]. The runner who started "
        "the race and the runner who finished it posed for a picture.",
        "Which runner in the picture ran the first leg?", "Luis", "Amir",
        "Which runner in the picture ran the last leg?",
    )

    skill = "temporal"
    add(
        "The parade began with the [drummers]. The [dancers] came just before the [jugglers]. "
        "The [acrobats] closed the parade. The mayor waved from a window as the four groups passed.",
        "Which group passed immediately before the final group?", "jugglers", "drummers",
    )
    add(
        "Our tour had four stops and ended in the [chapel]. We had a snack in the "
        "[kitchen]. Our first stop was the [garden], and we visited the [library] on "
        "the way from there to our snack.",
        "Which place was the second stop on our tour?", "library", "kitchen",
    )
    add(
        "I sent the [invoice] on Thursday. The [receipt] went out the next morning, the "
        "[estimate] had gone out on Monday and the [contract] had gone out on Wednesday. "
        "Those were my only four mailings that week.",
        "Which document did I send immediately after the Wednesday mailing?", "invoice", "receipt",
    )
    add(
        "In May the club met at the [hotel]. We tried the [school] in March, the [mill] in "
        "February and the [theater] in April. We held one meeting a month that year.",
        "Where did the club meet two months before the May meeting?", "school", "theater",
    )
    add(
        "The [fox] came to the pond at midnight. My camera caught a [badger] just before "
        "dawn, a [deer] at eight in the evening and a [rabbit] an hour before midnight. "
        "All four visits took place between six one evening and sunrise the next morning.",
        "Which animal visited first that night?", "deer", "badger",
    )
    add(
        "At the start of the day the winning bid was from [Paula]. By the close of the sale "
        "[Robin] had won. In between, [Gina] outbid the opening leader and [Karl] outbid "
        "her. There were four bids in all.",
        "Who placed the second bid?", "Gina", "Karl",
        "Who placed the third bid?",
    )
    add(
        "The [printer] arrived on the afternoon train. The [potter] was already at the inn "
        "when the [baker] came in at noon. The [tailor] arrived an hour after the noon arrival "
        "and two hours before the train.",
        "Which visitor arrived last?", "printer", "tailor",
        "Which visitor arrived just before the last visitor?",
    )
    add(
        "I watered four flower beds, each just once. I watered the [roses] after lunch. "
        "The [lilies] got their water just before lunch. The [tulips] were the first "
        "flowers I watered that morning and the [daisies] were the last I watered that evening.",
        "Which flowers were second in the watering order?", "lilies", "roses",
        "Which flowers were third in the watering order?",
    )
    add(
        "We heard the [bell] at nine, the [whistle] ten minutes earlier and the [horn] "
        "at half past nine. The [siren] went off at a quarter past nine. I wrote down "
        "all four sounds in my notebook.",
        "What was the first sound we heard?", "whistle", "siren",
        "What was the third sound we heard?",
    )
    add(
        "A rehearsal for the [choir] followed the opening act. The [orchestra] rehearsed "
        "right after the singers. The [quartet] played the opening act and the [band] "
        "had the last slot. There were four slots that day.",
        "Which group took the slot immediately after the opening act?", "choir", "orchestra",
        "Which group took the slot immediately before the final slot?",
    )

    skill = "inference"
    add(
        "My locker takes a coin with a hole and a smooth edge. The [brass] coin has a "
        "hole and a ridged edge. The [silver] one is smooth but solid. The [iron] one "
        "is solid and ridged. The [copper] one is smooth with a hole.",
        "Which coin will work in my locker?", "copper", "silver",
    )
    add(
        "The path to [Hazel] is level and shaded. The one to [Rowan] climbs steeply in "
        "the shade. The paths to [Cedar] and [Laurel] are both in full sun. I need a "
        "shaded walk without a climb.",
        "Which destination suits my walk?", "Hazel", "Rowan",
    )
    add(
        "For a free repair, a radio must still be under warranty and its owner must bring "
        "the receipt. [Clive] forgot his receipt but still has a warranty. The other three "
        "owners all brought their receipts. [Mona] has a current warranty too. The warranties "
        "held by [Jonas] and [Lena] have expired.",
        "Who qualifies for a free repair?", "Mona", "Lena",
    )
    add(
        "A player needs at least eight points and no penalties to advance. [Sara] scored "
        "nine with one penalty. [Lucy] scored seven without a penalty. [Kate] scored eight "
        "with no penalties and [Nina] scored six with two penalties.",
        "Which player advances?", "Kate", "Sara",
    )
    add(
        "There are two doors to the yard. The [spaniel] and the [terrier] both used the "
        "front door. The [poodle] used the back door. Exactly two of the four dogs used "
        "each door, and the [collie] was the only dog I missed seeing.",
        "Which dog used the back door besides the one I saw?", "collie", "terrier",
    )
    add(
        "The [pink] candle has a scent and a single wick. The [gold] one is scented "
        "with two wicks. The [ivory] one has no scent and one wick. The [striped] one is "
        "unscented with two wicks.",
        "Which candle should I pick if I want two flames and no fragrance?", "striped", "pink",
        "Which candle should I pick if I want one flame and a fragrance?",
    )
    add(
        "The arts center charges four coins for [drawing], six for [weaving], eight for "
        "[sculpture] and nine for [printing]. I have seven coins. No other supplies or "
        "fees are required.",
        "Which class can I take and have exactly three coins left?", "drawing", "weaving",
        "Which class can I take and have exactly one coin left?",
    )
    add(
        "A [red] wool scarf hangs at one end of the rail. A [blue] wool scarf and a [white] "
        "silk scarf hang side by side in the middle. A [black] silk scarf hangs at the other "
        "end. Only the two in the middle have tassels.",
        "Which scarf is silk with tassels?", "white", "blue",
        "Which scarf is wool with tassels?",
    )
    add(
        "A parcel weighing up to one kilo travels by [bike]. Above one and up to five "
        "kilos it goes by [car]. Above five and up to ten kilos it goes by [van]. "
        "Heavier parcels go by [truck].",
        "How will a parcel weighing eight kilos travel?", "van", "bike",
        "How will a parcel weighing half a kilo travel?",
    )
    add(
        "The [anchor] stamp is round and costs a dollar. The [castle] stamp is square "
        "and costs a dollar. The [bridge] stamp is round and costs two dollars. The [tower] "
        "stamp is square and costs two dollars.",
        "Which stamp costs exactly one dollar and has straight sides?", "castle", "bridge",
        "Which stamp costs exactly two dollars and is round?",
    )
    return entries
