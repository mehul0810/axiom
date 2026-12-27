"""Independent paired reading questions for Nano 3.0."""

import re


def pairs():
    """Strip candidate markers and vary either the facts or the question."""
    items = []

    mentions = re.compile(r"\[([A-Za-z]+)\]")

    def add(scene, question, first, second, followup=None):
        words = tuple(mentions.findall(scene))
        passage = mentions.sub(r"\1", scene)
        swap = {first: second, second: first}
        other = passage if followup else mentions.sub(lambda m: swap.get(m[1], m[1]), scene)
        items.append((skill, passage, question, first, other, followup or question, second, words))

    skill = "literal"
    add(
        "The boatyard sent us a bill for repainting the hull of the [Kestrel]. "
        "A loose rail on the [Otter] is still awaiting repair. The [Gannet] and the "
        "[Darter] came out of the water for inspection only.",
        "Which boat had its hull repainted?", "Kestrel", "Otter",
    )
    add(
        "The weather log has a reading for [Delta] in the margin. A little star marks "
        "the reading from [Quarry]. The line for [Mason] is blank. Someone crossed out "
        "the figures for [Summit] in thick black ink.",
        "Which station has a star beside its reading?", "Quarry", "Mason",
    )
    add(
        "I nearly missed the basket of [lemon] soap under the counter. The shopkeeper "
        "let me try the [almond] soap at the sink. I bought a bar of [oat] soap for "
        "my sister and ordered a box of [rose] soap for the inn.",
        "What kind of soap did the writer buy for a sibling?", "oat", "rose",
    )
    add(
        "At our reunion, [Nell] brought out the old class photo. [Sanjay] could still "
        "name everyone in it. While [Carlos] scanned the picture, [Petra] wrote down "
        "the names on the back of a menu.",
        "Who wrote on the menu?", "Petra", "Nell",
    )
    add(
        "One page of the jeweler's ledger lists [garnets] by weight and [rubies] by "
        "size. The entry for [opals] includes a sketch of each stone. There is a note "
        "about a missing shipment of [emeralds] at the foot of the page.",
        "Which stones were individually sketched?", "opals", "garnets",
    )
    add(
        "Our seed order came in a battered parcel. The [beets] were in a yellow packet, "
        "the [turnips] in a plain brown one. A tear in the packet of [radishes] had "
        "been taped shut. The [carrots] came with a planting chart.",
        "Which seeds arrived in a brown packet?", "turnips",
        "carrots", "Which seeds came with a chart?",
    )
    add(
        "The railway notice promises extra trains to [York] for the fair. Trips to "
        "[Bath] require a change at the junction. Service to [Leeds] remains limited, "
        "and a strike has halted all trains to [Hull].",
        "Which city will get extra trains?", "York",
        "Bath", "For which destination must passengers change trains?",
    )
    add(
        "The office printer handles [envelopes] through a slot at the back. We feed "
        "the [labels] in by hand and keep the bottom tray full of blank [forms]. "
        "A smaller machine prints our [receipts].",
        "What does the staff feed in by hand?", "labels",
        "forms", "What goes in the bottom tray?",
    )
    add(
        "In the puppet show a [dragon] guards the orchard until a [rabbit] lures it "
        "away. A [goat] slips through the fence and eats all the flowers. An [owl] "
        "tells the whole story from a hollow tree.",
        "Which character guards the orchard?", "dragon",
        "owl", "Which character narrates the story?",
    )
    add(
        "On the old recording you can hear [Carmen] whistling in the background. "
        "[Henry] reads out the winning numbers while [Leon] bangs a spoon against "
        "a pot. That great burst of laughter at the end is [Doris].",
        "Who laughs at the end of the recording?", "Doris",
        "Carmen", "Who can be heard whistling?",
    )

    skill = "relation"
    add(
        "My cousin [Rina] is holding a rake in our family photo. Her sister [Tara] "
        "is sitting on the fence beside her. My other cousins, [Joy] and her "
        "sister [Faye], are up in the branches of the cherry tree.",
        "Who is the sister of the cousin holding the rake?", "Tara", "Faye",
    )
    add(
        "We gave each sewing circle a different ribbon. The dock workers took [indigo], "
        "the students took [saffron], the gardeners chose [ivory] and the singers "
        "picked [coral]. The only circle meeting in the chapel is the gardening group.",
        "What color ribbon belongs to the group that meets in the chapel?", "ivory", "indigo",
    )
    add(
        "The [Falcons] beat the [Hawks] in the northern semifinal. Down south the "
        "[Seals] lost to the [Foxes]. The southern winners will host the northern "
        "winners in the final next month.",
        "Which team will travel to play the final?", "Falcons", "Hawks",
    )
    add(
        "In the freight yard the wagon of [coal] is coupled to the engine. Beyond it "
        "are three wagons carrying [salt], [grain] and [timber], in that order. "
        "The conductor rides in a little cabin on the wagon farthest from the engine.",
        "What cargo shares a wagon with the conductor?", "timber", "grain",
    )
    add(
        "Each artist has a wall to themselves. The watercolor by [Inez] hangs over "
        "the sofa. A print by [Duncan] faces "
        "the window, and two charcoal sketches by [Adele] flank the door. The work "
        "of [Len] hangs above the piano. The sofa is on the wall opposite the piano.",
        "Whose work hangs on the wall opposite the piano?", "Inez", "Len",
    )
    add(
        "We named our four cabins after trees. On the east bank, [Willow] stands "
        "uphill from [Ash]. On the west bank, [Spruce] stands downhill from "
        "[Maple]. A footbridge connects the lower cabin on each bank.",
        "Which cabin is at the east end of the bridge?", "Ash",
        "Spruce", "Which cabin is at the west end of the bridge?",
    )
    add(
        "The repair order lists [Yuri] for the brakes and [Gita] for the steering. "
        "[Colin] is handling the exhaust and [Mae] the gearbox. The mechanic on "
        "steering will assist the one on the gearbox, and the brake specialist will "
        "help the one on exhaust.",
        "Who will get help from the brake specialist?", "Colin",
        "Mae", "Who will get help from the mechanic on steering?",
    )
    add(
        "At our table, the sailor ordered [cocoa] and the pianist asked for [tea]. "
        "The baker wanted [coffee] and the tailor chose [juice]. The sailor is "
        "the tailor's mother. The pianist is the baker's father.",
        "What did the tailor's mother order?", "cocoa",
        "tea", "What drink did the baker's father request?",
    )
    add(
        "At the kite festival, [Paolo] flies the striped kite and [Suki] flies "
        "the one with a forked tail. [Rex] made a kite shaped like a fish, which "
        "[Uma] is flying. The striped kite is chasing the forked tail, and the fish "
        "is following the striped kite.",
        "Who flies the kite just ahead of the striped one?", "Suki",
        "Uma", "Who flies the kite following the striped one?",
    )
    add(
        "Four farms share our lane. Walking away from town, you pass [Hazel] first, "
        "then [Fern] and [Ivy] in that order. The last farm is [Laurel]. The "
        "mail carrier visits each farm on the walk back toward town.",
        "Which farm does the carrier visit immediately before the third farm from town?", "Laurel",
        "Ivy", "Which farm does the carrier visit immediately before the second farm from town?",
    )

    skill = "inference"
    add(
        "To qualify for the night patrol, a volunteer must be free after dark "
        "and have a bicycle. [Simon] is free then but sold his only bike. [Harold] "
        "is free every night and owns a racing bike. [Kurt] and [Della] are "
        "available only in daylight.",
        "Who qualifies for the patrol?", "Harold", "Simon",
    )
    add(
        "A roll of film is missing from one of four parcels. We checked the contents "
        "of [Ruby] and [Amber] against their packing lists and found nothing missing. "
        "The seal on [Jade] is intact. Only a parcel with a broken seal could have "
        "lost the film. That leaves one unexamined parcel, [Pearl].",
        "Which parcel lost the film?", "Pearl", "Jade",
    )
    add(
        "We tested four tomato varieties on the roof. Both [Shimmer] and [Velvet] "
        "survived the wind, but the latter needed a deep pot. The other two, "
        "[Comet] and [Ember], snapped in the wind. All but the one needing a deep "
        "pot grew well in shallow soil.",
        "Which variety withstood the wind and grew well in shallow soil?", "Shimmer", "Comet",
    )
    add(
        "A shelf can take up to twelve pounds. The [globe] weighs thirteen pounds, "
        "the [vase] seven and the [clock] nine. The [bust] weighs five. We want "
        "to put one of them beside a six-pound box already on the shelf.",
        "Which object can we add without exceeding the limit?", "bust", "vase",
    )
    add(
        "Each story needed a pen name and a return address. The author of [Wren] "
        "used a real name. The authors of [Torch] and [Cloud] both used pen names, "
        "but only the latter supplied an address. The manuscript of [Flint] bore "
        "neither a name nor an address.",
        "Which story met both conditions?", "Cloud", "Torch",
    )
    add(
        "A crate gets a circle if it contains glass and a stripe if it needs to "
        "stay cold. The [melons] need chilling but contain no glass. Our [pickles] "
        "come in glass jars and must stay cold. The dried [beans] travel in cloth "
        "bags at room temperature. We pack [olives] in glass jars that can travel "
        "at room temperature.",
        "Which contents call for both marks?", "pickles",
        "beans", "Which contents can travel without either mark?",
    )
    add(
        "The tents come in four sizes. [Breeze] sleeps three, [Ridge] sleeps six, "
        "[Gale] sleeps five and [Mist] sleeps two. Our guide always takes the "
        "smallest tent that can fit the entire party, including the guide.",
        "Which tent will the guide take when leading four hikers?", "Gale",
        "Breeze", "Which tent will the guide take when leading two hikers?",
    )
    add(
        "We sort buttons by the number of holes and the finish. The [shell] and "
        "[bone] buttons have two holes each. The [wood] and [glass] ones have four. "
        "On the sample card the four materials appear in that order. The middle "
        "two samples have a dull finish and the outer two shine.",
        "Which material gives a shiny button with fewer holes?", "shell",
        "bone", "Which material gives a dull button with fewer holes?",
    )
    add(
        "The club gives a pin for exactly three wins and a cup for four. "
        "Each player bowled four games with no ties. [Nikhil] lost two and [Mona] "
        "lost all four. [Otis] was unbeaten, while [Esme] suffered a single loss.",
        "Who earned a pin?", "Esme",
        "Otis", "Who earned a cup?",
    )
    add(
        "Our garden plots get either morning or evening sun. [Poppy] and [Lark] "
        "get morning sun, while [Finch] and [Dove] get evening sun. In each pair "
        "the plot listed first is beside the well, the other beside the fence.",
        "Which plot gets morning sun and is away from the fence?", "Poppy",
        "Lark", "Which plot gets morning sun and is away from the well?",
    )

    skill = "temporal"
    add(
        "The tide turned as the [Orchid] left the lock. The [Marigold] had gone "
        "through an hour earlier. Ten minutes before the tide turned, the [Daisy] "
        "left the lock. The [Peony] went through half an hour after the tide turned.",
        "Which boat was the second to leave the lock?", "Daisy", "Peony",
    )
    add(
        "The press ran the [almanac] straight after the [gazette] on the late shift. "
        "A rush job for a [catalog] had taken the early shift. We squeezed the "
        "[brochure] in between those two shifts.",
        "What did the press print second?", "brochure", "almanac",
    )
    add(
        "At noon [Evie] found a shell on the beach. [Lola] had found one a quarter "
        "of an hour earlier. [Mabel] found hers at half past eleven that morning, "
        "and [Fiona] picked one up five minutes past noon.",
        "Who made the third find of the day?", "Evie", "Lola",
    )
    add(
        "Our village had a [forge] before it had a [mill]. A [brewery] opened "
        "between the two. The [dairy] is older than any of them, though its "
        "present building is the newest on the street.",
        "Which business was the last to open?", "mill", "brewery",
    )
    add(
        "The archivist unrolled the [charter] just after the [deed] to finish her "
        "morning. She had started with the [will], pausing for coffee before she "
        "unrolled the [lease]. She examined each document as she unrolled it.",
        "Which document did the archivist examine third?", "deed", "lease",
    )
    add(
        "The custodian heard a [crash] just after the lights went out. Earlier "
        "there had been a [buzz], then a [click] just before the lights failed. A distant "
        "[siren] was the last sound on the recording.",
        "Which sound came second on the recording?", "click",
        "siren", "Which sound followed the first noise after the blackout?",
    )
    add(
        "The library acquired the [atlas] in March. A donated [dictionary] arrived "
        "in May, a month after the gift of an [encyclopedia]. The [thesaurus] had been the "
        "first acquisition of that year, in February.",
        "Which book arrived two months before the April donation?", "thesaurus",
        "atlas", "Which book arrived two months before the May donation?",
    )
    add(
        "We brought the [roses] indoors just before the frost. The [lilies] came "
        "inside at sunset, hours earlier. We moved the [ferns] indoors halfway "
        "between those two trips. We brought the [palms] inside at dawn.",
        "Which plants did we bring in next after the trip at sunset?", "ferns",
        "palms", "Which plants were the last to come indoors?",
    )
    add(
        "The first keeper of the log was [Bert]. [Irene] took charge in the final "
        "year of the voyage. [Silas] kept the log for the two years immediately "
        "before that. [Dora] filled in for a month between the first keeper and "
        "the one who served for two years.",
        "Who kept the log just before the month of temporary cover?", "Bert",
        "Silas", "Who took over the log just after the month of temporary cover?",
    )
    add(
        "The [otters] came out at nine this morning. An hour earlier the [badgers] "
        "had appeared. The [deer] were already grazing by seven, and we saw the "
        "[hares] emerge at half past nine.",
        "Which animals appeared an hour before nine?", "badgers",
        "otters", "Which animals came out half an hour before the last group?",
    )

    return items
