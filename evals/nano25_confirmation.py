"""Independent short reading passages for literal answer extraction."""


# Each passage supports two different questions. Neither question needs its sibling.
_PASSAGES = (
    (
        "family-parcel",
        "Dear Maya,\nI sent the quilt by rail on Monday. The blue parcel that arrived "
        "on Friday held the curtains. I tucked the brass thimble into the pocket of "
        "your green apron.\nLove, Nell",
        ("On which day did Nell send the quilt?", "Monday"),
        ("What did Nell tuck into the apron pocket?", "the brass thimble"),
    ),
    (
        "tram-diversion",
        "Tram update | Eastbound trams will skip Linden Row until noon. "
        "Use Market Steps for the hospital and Fox Lane for the stadium. "
        "Westbound trams will call at every stop.",
        ("Which stop should eastbound passengers use for the hospital?", "Market Steps"),
        ("Which stop will eastbound trams skip?", "Linden Row"),
    ),
    (
        "satchel-listing",
        "Field satchel, small. The outer shell is waxed cotton with a linen lining. "
        "The small model weighs 460 g empty. Its larger counterpart weighs 710 g.",
        ("What is the outer shell made of?", "waxed cotton"),
        ("How much does the small satchel weigh empty?", "460 g"),
    ),
    (
        "festival-debut",
        "Festival spotlight\nAfter editing River Glass for Lila Ward, Omar Beck "
        "directed a first feature called Paper Birds. The film premiered in Porto "
        "and won the audience award in Riga.",
        ("Who edited River Glass?", "Omar Beck"),
        ("In which city did Paper Birds win the audience award?", "Riga"),
    ),
    (
        "property-register",
        "Found items, Tuesday\n08:15 | silver watch | bench by the fountain | locker 12\n"
        "09:40 | red wallet | ticket hall | locker 17\n"
        "11:05 | canvas bag | ticket hall | locker 22",
        ("At what time was the red wallet logged?", "09:40"),
        ("Which locker holds the silver watch?", "locker 12"),
    ),
    (
        "skipper-log",
        "We left Sandport under sail with six passengers. Off Gull Point, a torn "
        "mainsail forced us to start the engine. We dropped anchor in Bell Cove "
        "at dusk and radioed the harbor office at dawn.",
        ("Where did the crew drop anchor?", "Bell Cove"),
        ("What forced the crew to start the engine?", "a torn mainsail"),
    ),
    (
        "bakery-board",
        "Today's loaves\nRye with caraway, $6.50\nSpelt with walnuts, $8.25\n"
        "Barley with sesame, $5.75\nThe prices cover one loaf each.",
        ("How much does one loaf of spelt cost?", "$8.25"),
        ("What ingredient is listed after 'Barley with'?", "sesame"),
    ),
    (
        "museum-caption",
        "Harbor in Rain, 1938\nArtist: Ada Bell\nMedium: charcoal on paper\n"
        "The artist's son, Julian Bell, donated this drawing to the museum in 1974 "
        "along with two watercolors.",
        ("In what year did the museum receive the drawing?", "1974"),
        ("What medium is listed for Harbor in Rain?", "charcoal on paper"),
    ),
    (
        "radio-schedule",
        "At 7:30 pm, Mina Park hosts Night Garden. Stay tuned for a live concert "
        "from Birch Hall at 8:15 pm. A recording from Reed Theater follows at 9:45 pm.",
        ("From which venue will the concert air live?", "Birch Hall"),
        ("What time does the recording from Reed Theater start?", "9:45 pm"),
    ),
    (
        "orchard-postcard",
        "Hello from the hills! We picked pears in the lower orchard and plums "
        "up by the windmill. I traded a basket of pears for a jar of honey at "
        "the village market. See you Sunday!",
        ("Which fruit did the visitors pick by the windmill?", "plums"),
        ("What did the writer receive in exchange for the pears?", "a jar of honey"),
    ),
    (
        "theater-credits",
        "The Glass Door\nCast: June Fox as Nora, Tess May as Edith.\n"
        "Costumes by Saul King. Set design by Pippa Cole. "
        "Both designers worked on last season's production of Blue Ice.",
        ("Who plays Edith in The Glass Door?", "Tess May"),
        ("Who designed the set for The Glass Door?", "Pippa Cole"),
    ),
    (
        "inn-guestbook",
        "Room 3 had a fine view of the canal, but the street noise kept us awake. "
        "On the second night we moved to Room 8 overlooking the courtyard. "
        "Our host lent us binoculars for the morning bird walk.",
        ("Which room overlooked the courtyard?", "Room 8"),
        ("What did the host lend the guests for the walk?", "binoculars"),
    ),
    (
        "pottery-invoice",
        "Order JN-64\nDelivery: 14 May\n"
        "12 cereal bowls in sea green\n6 serving plates in slate blue\n"
        "4 milk jugs in chalk white\nPayment due: 28 May",
        ("What color are the serving plates?", "slate blue"),
        ("When is payment due for order JN-64?", "28 May"),
    ),
    (
        "relay-report",
        "The Falcons led after the first lap. On the final bend, Inez Silva "
        "overtook the Falcons to secure victory for the Kestrels. The Otters "
        "finished third despite a strong opening leg by Rosie Dean.",
        ("Which runner overtook the Falcons on the final bend?", "Inez Silva"),
        ("Which team finished third?", "Otters"),
    ),
    (
        "studio-handover",
        "Morning crew, the kiln key is in the yellow tin. The supply cupboard "
        "key is still with Ben. A spare wheel belt arrived yesterday, but the "
        "replacement pedal is due next Thursday.",
        ("Where is the kiln key?", "the yellow tin"),
        ("When is the replacement pedal due?", "next Thursday"),
    ),
    (
        "auction-catalog",
        "Lot 36 | Oak writing desk | Estimate £300 to £450\n"
        "Lot 37 | Pine linen chest | Estimate £120 to £160\n"
        "Lot 38 | Ash rocking chair | Estimate £210 to £260",
        ("Which lot is the pine linen chest?", "Lot 37"),
        ("What is the full estimate range for the oak writing desk?", "£300 to £450"),
    ),
    (
        "weather-diary",
        "At sunrise the thermometer on the porch read 11 degrees. By noon it "
        "read 19 degrees. A brief shower left 3 mm in the gauge near the shed, "
        "while the gauge at the far end of the field caught 5 mm.",
        ("What temperature did the porch thermometer show at noon?", "19 degrees"),
        ("How much rain did the gauge near the shed catch?", "3 mm"),
    ),
    (
        "book-club",
        "We chose Lantern Road for our April meeting and saved The Quiet Mill "
        "for June. In May, local poet Dev Shah will lead a workshop on sonnets. "
        "Nina Frost will chair the April discussion.",
        ("Which book will the club discuss in April?", "Lantern Road"),
        ("Who will lead the workshop in May?", "Dev Shah"),
    ),
    (
        "garden-map",
        "Visitor map\nNorth gate: bicycle racks and lockers\n"
        "South gate: picnic tables and drinking fountain\n"
        "East gate: ticket desk and wheelchair rental",
        ("Which gate has bicycle racks?", "North gate"),
        ("What other amenity is listed at the south gate along with picnic tables?", "drinking fountain"),
    ),
    (
        "repair-receipt",
        "Job 418, pocket radio. The owner reported a loose dial and a faint buzz. "
        "We tightened the dial and replaced the speaker. Parts came to $14 and "
        "labor came to $22. The owner collected the radio on Saturday.",
        ("Which part did the repair shop replace?", "the speaker"),
        ("How much did the shop charge for labor?", "$22"),
    ),
)


def cases():
    """Return fresh records, keeping both questions for each passage together."""
    rows = []
    for index, (pair, passage, first, second) in enumerate(_PASSAGES):
        for question, expected in (first, second):
            parts = (passage, question) if index % 2 == 0 else (question, passage)
            rows.append(
                dict(
                    id=f"confirm25-{len(rows) + 1:02d}",
                    suite="instruction",
                    pair=pair,
                    form="literal",
                    prompt="\n\n".join(parts),
                    expected=expected,
                )
            )
    return rows
