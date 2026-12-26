"""Paired reading questions with literal, passage-grounded answers."""

_INSTRUCTIONS = (
    "Copy only the requested name or phrase exactly as it appears in the passage. "
    "If the passage does not provide the answer, reply only with unknown."
)

# Each pair shares the passage, including its original wording and punctuation.
_READINGS = (
    (
        "At breakfast the crew agreed to meet at Elm Pier. By noon the river had "
        "risen over the steps, so the skipper moved the meeting to Fox Bridge.",
        ("Where should the crew meet now? Give the two-word place name.", "Fox Bridge"),
        ("Which meeting spot did the crew first agree on? Give the two-word place name.", "Elm Pier"),
    ),
    (
        "Leila gave her spare ticket to Bram, who passed it on to Iris when his "
        "shift ran late. Iris used the ticket to get into the show.",
        ("Who gave Bram the ticket? Give the first name.", "Leila"),
        ("Who used the spare ticket to attend the show? Give the first name.", "Iris"),
    ),
    (
        "The baker brushed the rolls with olive oil. He left the rye loaves "
        "plain and sprinkled the crackers with sesame seeds.",
        ("What went on the crackers? Copy the two-word ingredient.", "sesame seeds"),
        ("Which bread got no topping? Copy the two-word description.", "rye loaves"),
    ),
    (
        "One of the lighthouse windows rattled all night. In the morning, "
        "Eva wedged a folded map under the frame and the noise stopped.",
        ("Who built the lighthouse? Give the first name.", "unknown"),
        ("What did Eva use to silence the rattle? Copy the two-word object description.", "folded map"),
    ),
    (
        "Two carts waited outside the museum. The one with brass wheels carried "
        "the costumes. The one with rubber wheels held the scenery.",
        ("Which wheels were on the cart loaded with scenery? Copy the two-word phrase.", "rubber wheels"),
        ("What was in the cart with brass wheels? Copy the single noun.", "costumes"),
    ),
    (
        "When Joel visited his grandmother Ruth, she showed him how to mend a "
        "net. He spent the rest of the afternoon practicing on the porch.",
        ("Who spent the afternoon practicing? Give the first name.", "Joel"),
        ("Who taught the lesson? Give the first name.", "Ruth"),
    ),
    (
        "A blown fuse put the freezer out of action. The ice cream melted, "
        "but the cook saved the berries by packing them in snow.",
        ("What caused the freezer to stop working? Copy the two-word fault.", "blown fuse"),
        ("What thawed before it could be saved? Copy the two-word food name.", "ice cream"),
    ),
    (
        "The postcard from Niko reached Ada on Tuesday. It showed a row of "
        "little fishing boats tied up in a harbor at dusk.",
        ("Who received the card? Give the first name.", "Ada"),
        ("On which day of the week was the card mailed? Give the weekday.", "unknown"),
    ),
    (
        "The clinic used to take walk-ins on Fridays. Since the first of May, "
        "it has kept Wednesdays open for walk-ins and reserved Fridays for appointments.",
        ("Which day is now reserved for appointments? Copy the weekday as written.", "Fridays"),
        ("When can someone now drop in without booking? Copy the weekday as written.", "Wednesdays"),
    ),
    (
        "Neither Finn nor Max wanted to carry the drum. Suri carried it, "
        "and Finn took the flag instead. Max marched empty-handed.",
        ("Who ended up carrying the drum? Give the first name.", "Suri"),
        ("Who carried nothing in the parade? Give the first name.", "Max"),
    ),
    (
        "The key that opens the attic hangs beside the stove. The one that "
        "opens the cellar lies in a jar on the windowsill.",
        ("Where does the attic key hang? Copy the three-word phrase beginning with beside.", "beside the stove"),
        ("What container holds the cellar key? Copy the single noun.", "jar"),
    ),
    (
        "Clara read a story to Mateo about a fox that stole a crown. Afterward "
        "he drew the fox, and she cut a crown out of yellow paper.",
        ("Who made a paper crown? Give the first name.", "Clara"),
        ("Who drew the thief? Give the first name.", "Mateo"),
    ),
    (
        "A burst pipe flooded the costume room just before opening night. "
        "The players borrowed clothes from the audience and went on as planned.",
        ("What triggered the flood? Copy the two-word cause.", "burst pipe"),
        ("Who lent clothes to the players? Copy the single noun for the group.", "audience"),
    ),
    (
        "The parcel marked fragile went to West Hall. A porter took the "
        "other parcel, which contained sheet music, to North Lodge.",
        ("Where did the music go? Give the two-word building name.", "North Lodge"),
        ("Which building received the parcel marked fragile? Give its two-word name.", "West Hall"),
    ),
    (
        "Omar borrowed a tent from June for the trip to Silver Lake. He aired "
        "it out in the garden before returning it to her.",
        ("Who pitched the tent at the lake? Give the first name.", "unknown"),
        ("Who lent Omar the tent? Give the first name.", "June"),
    ),
    (
        "The first notice put the auction in March. A correction moved it to "
        "April, and a second correction pushed it back another month to May.",
        ("Which month did the first correction move the auction to? Give the month name.", "April"),
        ("Which month does the latest notice give for the auction? Give the month name.", "May"),
    ),
    (
        "In the glasshouse, Petra waters the orchids but leaves the cacti to "
        "Hugo. Neither of them tends the ferns. That job belongs to Lin.",
        ("Who cares for the ferns? Give the first name.", "Lin"),
        ("Who looks after the cacti? Give the first name.", "Hugo"),
    ),
    (
        "A courier brought the judge a velvet pouch from the jeweler. Inside "
        "lay a silver whistle wrapped in a scrap of silk.",
        ("What was wrapped in silk? Copy the two-word object description.", "silver whistle"),
        ("What color was the pouch? Give the color name.", "unknown"),
    ),
    (
        "Yara, who had designed the poster, sent it to Tomas for printing. "
        "Tomas delivered the finished copies to Bo at the theater.",
        ("Who received the printed posters at the theater? Give the first name.", "Bo"),
        ("Who created the design? Give the first name.", "Yara"),
    ),
    (
        "The horse shied at a clap of thunder and knocked over a bucket. "
        "The clatter woke the stable boy, who ran out in his socks.",
        ("What sound startled the horse? Copy the three-word sound description.", "clap of thunder"),
        ("Which person woke when the bucket fell? Copy the two-word role.", "stable boy"),
    ),
    (
        "Marta asked her brother Luis to fetch a ladder while she held the "
        "gate open. He came back dragging a long one across the lawn.",
        ("Who kept the gate open? Give the first name.", "Marta"),
        ("Who dragged the ladder across the lawn? Give the first name.", "Luis"),
    ),
    (
        "Eli took the morning ferry from Briar Bay to Pearl Island. He spent "
        "an hour sketching the cliffs before lunch.",
        ("Where did Eli stay overnight? Give the place name.", "unknown"),
        ("Where did Eli board the ferry? Give the two-word place name.", "Briar Bay"),
    ),
    (
        "The soup tasted flat until the cook added lemon juice. A pinch of "
        "smoked salt gave the mashed potatoes a hint of wood smoke.",
        ("What brightened the soup? Copy the two-word ingredient.", "lemon juice"),
        ("Which dish picked up a smoky flavor? Copy the two-word dish name.", "mashed potatoes"),
    ),
    (
        "During the storm the library sheltered families in the reading room. "
        "Once the roof there began to leak, everyone moved into the lecture hall.",
        ("Where did the families go after the leak started? Copy the two-word room name.", "lecture hall"),
        ("Which room developed a leak? Copy the two-word room name.", "reading room"),
    ),
    (
        "The sled that Jun built has red runners. The one that Mara repaired "
        "has blue runners and belongs to Kofi.",
        ("Who owns the sled with blue runners? Give the first name.", "Kofi"),
        ("Who fixed the sled with blue runners? Give the first name.", "Mara"),
    ),
    (
        "The council turned down the request for a skate park but approved "
        "a community garden. Work on the garden begins in June.",
        ("Which proposal got the go-ahead? Copy the two-word project name.", "community garden"),
        ("Which proposal did the council reject? Copy the two-word project name.", "skate park"),
    ),
    (
        "At the repair desk, Anya handed her watch to Vik. He replaced the "
        "battery while she filled in the warranty card.",
        ("Who installed a new battery? Give the first name.", "Vik"),
        ("Who completed the paperwork? Give the first name.", "Anya"),
    ),
    (
        "Heavy rain washed gravel onto the road. A loose stone cracked the "
        "bus windshield, and the driver pulled over to inspect the damage.",
        ("What struck the windshield? Copy the two-word object description.", "loose stone"),
        ("What swept gravel onto the road? Copy the two-word weather description.", "Heavy rain"),
    ),
    (
        "On Monday, Tessa found a violin case under a seat on the tram. "
        "She left it with the conductor before getting off.",
        ("Who owned the case? Give the first name.", "unknown"),
        ("Who took the case from Tessa? Copy the single noun for the job.", "conductor"),
    ),
    (
        "The trail with yellow markers winds past a waterfall. Hikers on "
        "the trail with white markers pass an abandoned quarry instead.",
        ("What landmark is on the yellow route? Copy the single noun.", "waterfall"),
        ("Which markers lead past the quarry? Copy the two-word description.", "white markers"),
    ),
    (
        "The tailor pinned the cuffs on Monday and shortened them on Tuesday. "
        "On Thursday the customer collected the trousers.",
        ("When were the cuffs actually shortened? Give the weekday.", "Tuesday"),
        ("When did the customer pick up the trousers? Give the weekday.", "Thursday"),
    ),
    (
        "Asha promised to lend Ben her compass for the hike. Before they "
        "left, he lent her his binoculars in return.",
        ("Who lent the binoculars? Give the first name.", "Ben"),
        ("Who offered the compass? Give the first name.", "Asha"),
    ),
    (
        "The dragon slept under a stone arch until a wandering minstrel "
        "struck a gong. The dragon opened one eye and sneezed.",
        ("Where was the dragon sleeping? Copy the two-word structure name.", "stone arch"),
        ("What tune did the minstrel sing? Give the song title.", "unknown"),
    ),
    (
        "The peaches bruised in transit, so Dina made them into jam. The "
        "pears arrived in perfect shape and went straight into the display basket.",
        ("Which fruit did Dina preserve? Copy the plural fruit name.", "peaches"),
        ("Which fruit went on display? Copy the plural fruit name.", "pears"),
    ),
    (
        "Nora interviewed the sailor who had rescued a puppy. The photographer "
        "who came with her took a picture of the puppy asleep in a boot.",
        ("Who saved the puppy? Copy the single noun for the occupation.", "sailor"),
        ("Who conducted the interview? Give the first name.", "Nora"),
    ),
    (
        "The old timetable listed the express at noon and the local at dusk. "
        "The new timetable keeps the local at dusk but moves the express to dawn.",
        ("When does the express leave under the new timetable? Copy one time word.", "dawn"),
        ("Which departure time stayed the same? Copy one time word.", "dusk"),
    ),
    (
        "A robin built a nest in the mailbox outside the bakery. For a week "
        "the carrier slipped letters through the slot in the side door instead.",
        ("Where did the robin build its nest? Copy the single noun for the container.", "mailbox"),
        ("Which door did the carrier use for the letters? Copy the two-word description.", "side door"),
    ),
    (
        "Samira sent the draft to Glen, who spotted a mistake in the map. "
        "She redrew the coastline, and he checked the new version.",
        ("Who corrected the drawing? Give the first name.", "Samira"),
        ("Who spotted an error in the draft Samira sent out? Give the first name.", "Glen"),
    ),
    (
        "The drummer missed the rehearsal because of a delayed train. The "
        "pianist arrived early but left before lunch to meet a friend.",
        ("Where did the pianist meet the friend? Give the place name.", "unknown"),
        ("What kept the drummer away? Copy the two-word reason.", "delayed train"),
    ),
    (
        "The twins packed for the picnic together. Luca brought cups but no "
        "plates. Pia brought plates but no cups. Both brought napkins.",
        ("Who supplied the plates? Give the first name.", "Pia"),
        ("What did both twins bring? Copy the plural noun.", "napkins"),
    ),
    (
        "A merchant paid the ferryman with a copper coin. The ferryman later "
        "traded the coin to a potter for a clay bowl.",
        ("Who received the coin from the ferryman? Copy the one-word occupation.", "potter"),
        ("What did the ferryman get from the potter? Copy the two-word object description.", "clay bowl"),
    ),
    (
        "The gardener tied a ribbon around the pear tree that had survived "
        "the frost. The apple tree beside it had lost all its blossoms.",
        ("Which tree did the gardener mark? Copy the two-word tree name.", "pear tree"),
        ("Which tree lost its flowers? Copy the two-word tree name.", "apple tree"),
    ),
    (
        "When the oven timer rang, Zane asked his aunt Bea to take out the "
        "bread. She set it on a rack while he found a clean towel.",
        ("Who located a towel? Give the first name.", "Zane"),
        ("Who placed the bread on the rack? Give the first name.", "Bea"),
    ),
    (
        "A handwritten sign sent visitors to Gate Seven. At midday a steward "
        "crossed that out and wrote Gate Nine underneath.",
        ("Which gate did the sign direct visitors to after midday? Give the two-word name.", "Gate Nine"),
        ("Who wrote the original sign? Give the first name.", "unknown"),
    ),
    (
        "The sun softened the wax that held the label in place. The label "
        "slid off the jar and landed in a bowl of flour.",
        ("What substance had kept the label attached? Copy one noun.", "wax"),
        ("What was already in the bowl before the label fell in? Copy one noun.", "flour"),
    ),
    (
        "Ravi took the painting out of the oak frame and fitted it into a "
        "pine frame. He hung the empty oak frame above his desk.",
        ("Which frame now holds the painting? Copy the two-word description.", "pine frame"),
        ("Which frame hangs empty? Copy the two-word description.", "oak frame"),
    ),
    (
        "The ranger heard a howl in the distance but saw no wolves. A little "
        "farther on, she spotted two badgers crossing the path.",
        ("Which animals did the ranger actually see? Copy the plural animal name.", "badgers"),
        ("Which animals did the ranger fail to spot? Copy the plural animal name.", "wolves"),
    ),
    (
        "The book that won the school prize was written by Mei and illustrated "
        "by Oscar. The librarian invited both of them to the ceremony.",
        ("Who drew the prizewinning book's pictures? Give the first name.", "Oscar"),
        ("Who wrote the text? Give the first name.", "Mei"),
    ),
    (
        "A gust of wind lifted the tent flap and let the rain in. The campers "
        "moved their bedding into the van to keep it dry.",
        ("What raised the flap? Copy the three-word weather description.", "gust of wind"),
        ("Where did the campers put the bedding? Copy the one-word vehicle name.", "van"),
    ),
    (
        "Lena mailed a scarf to Anton in November. He thanked her in a note "
        "that arrived just before the winter holidays.",
        ("What color was the scarf? Give the color name.", "unknown"),
        ("Who wrote the thank-you note? Give the first name.", "Anton"),
    ),
    (
        "The announcer initially credited the goal to Ivo. After watching "
        "the replay, she corrected herself and gave credit to Selma.",
        ("Who got the credit after the replay? Give the first name.", "Selma"),
        ("Who was named as the scorer by mistake? Give the first name.", "Ivo"),
    ),
    (
        "The van that delivers milk stops at Rose Court before it reaches "
        "Mill Lane. The van that brings bread visits only Mill Lane.",
        ("Which street gets both deliveries? Give the two-word street name.", "Mill Lane"),
        ("Where does the milk van stop before Mill Lane? Give the two-word street name.", "Rose Court"),
    ),
    (
        "While Mira practiced the flute, her father Arun tuned the piano. "
        "He then turned the pages of the score for her.",
        ("Who turned the pages? Give the first name.", "Arun"),
        ("Who was playing a wind instrument? Give the first name.", "Mira"),
    ),
    (
        "The observatory canceled its evening tour because of thick fog. The "
        "afternoon talk went ahead in the auditorium despite a power outage.",
        ("What caused the tour to be called off? Copy the two-word weather description.", "thick fog"),
        ("What disruption failed to stop the talk? Copy the two-word phrase.", "power outage"),
    ),
    (
        "The canoe drifted past a ruined mill before washing up on a sandbar. "
        "A fisherman found it there at sunrise.",
        ("Where did the canoe come to rest? Copy the single noun.", "sandbar"),
        ("Who had last paddled the canoe? Give the first name.", "unknown"),
    ),
    (
        "Sana left the envelopes on the counter for Will. Instead of picking "
        "them up himself, he sent Felix, who collected them that afternoon.",
        ("Who went to collect the envelopes? Give the first name.", "Felix"),
        ("Who was supposed to receive the envelopes from Sana? Give the first name.", "Will"),
    ),
    (
        "Of the three cakes, only the carrot cake contained nuts. The lemon "
        "cake had a sugar glaze, and the sponge cake was dusted with cocoa.",
        ("Which cake had nuts in it? Copy the two-word cake name.", "carrot cake"),
        ("Which cake had a coating of cocoa? Copy the two-word cake name.", "sponge cake"),
    ),
    (
        "The falcon that belonged to the queen perched on a fence. The "
        "king's hawk landed on the roof of the watchtower.",
        ("Who owned the bird on the fence? Copy the one-word title.", "queen"),
        ("Which bird landed on the watchtower? Copy the single bird name.", "hawk"),
    ),
    (
        "An apprentice scratched the tabletop while moving a lamp. A carpenter "
        "covered the mark with a strip of walnut and polished the surface.",
        ("Who repaired the damage? Copy the one-word occupation.", "carpenter"),
        ("What kind of wood was the original tabletop made of? Copy the one-word wood name.", "unknown"),
    ),
    (
        "The first version of the play ended with a wedding. In the rewrite, "
        "the wedding opens the second act and the play ends with a shipwreck.",
        ("What event closes the revised play? Copy the single noun.", "shipwreck"),
        ("What event used to close the play? Copy the single noun.", "wedding"),
    ),
)


def cases():
    """Return independent case dictionaries in stable passage and question order."""
    result = []
    for index, (passage, first, second) in enumerate(_READINGS, start=1):
        pair = f"transfer27-{index:02d}"
        for suffix, (question, answer) in zip("ab", (first, second)):
            result.append({
                "id": f"{pair}-{suffix}",
                "pair": pair,
                "section": "language",
                "task": "language",
                "suite": "instruction",
                "form": "literal",
                "prompt": f"{_INSTRUCTIONS}\n\n{passage}\n\n{question}",
                "expected": answer,
            })
    return result
