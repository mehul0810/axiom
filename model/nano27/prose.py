"""Original reading passages for training, grouped by situation.

Each situation has two tellings. Within each telling, exchange the details
in a pair without changing any other evidence. Keep both tellings and all
their variants together whenever grouping by family.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


_Four = Tuple[str, str, str, str]
_Pair = Tuple[str, str]


@dataclass(frozen=True)
class _Scene:
    family: str
    choices: _Four
    telling: _Pair
    first: _Pair
    second: _Pair
    # Each character identifies the answer to the corresponding question.
    # A question mark refers to the fact omitted in the original telling.
    key: str = "ab"
    extra: Optional[_Four] = None
    # Some situations have a second version with the missing fact supplied.
    resolved: Optional[_Pair] = None


def examples():
    """Return fresh, deterministic records ready for span-based instruction."""
    rows = []
    # Vary the pairings across tellings for direct comparisons.
    pairings = (((0, 1), (2, 3)), ((0, 2), (1, 3)))
    for scene in _SCENES:
        for style, pairs in enumerate(pairings):
            for reverse, (left, right) in enumerate(pairs):
                telling = scene.telling[style]
                if scene.resolved and reverse == style:
                    # Give the identical question a supported answer in the
                    # same situation, keeping the unresolved original alongside it.
                    resolved = scene.resolved[style]
                else:
                    resolved = None
                if scene.extra and not scene.resolved:
                    # Cross both assignments of the same names and details.
                    # A destination, for example, cannot identify a boat
                    # without reading this particular sailing notice.
                    left, right = pairings[0][style]
                for supplied, text in enumerate((telling, resolved)):
                    if text is None:
                        continue
                    for i, j in ((left, right), (right, left)):
                        slots = {"a": scene.choices[i], "b": scene.choices[j], "?": "unknown"}
                        if supplied:
                            slots["?"] = slots["fact"] = scene.extra[2 * style + int(i == right)]
                        elif scene.extra and not scene.resolved:
                            x, y = (j, i) if reverse else (i, j)
                            slots.update(c=scene.extra[x], d=scene.extra[y])
                        questions = [q[style].format(**slots) for q in (scene.first, scene.second)]
                        answers = [slots[k] for k in scene.key]
                        if reverse:
                            questions.reverse()
                            answers.reverse()
                        rows.append({
                            "family": scene.family,
                            "passage": text.format(**slots),
                            "questions": questions,
                            "answers": answers,
                        })
    return rows


_SCENES = (
    # Short narratives
    _Scene(
        "windbreak", ("Rina", "Caleb", "Vera", "Julian"),
        ("By noon the wind had carried half our picnic down the beach. {a} gathered the loose napkins while {b} found a hollow behind the dunes. We ate the rest of our lunch there, out of the wind.",
         "Our sandwiches were filling up with sand. It was {b} who spotted a sheltered patch on the far side of the dunes. Before we moved, {a} chased down the last of the flying napkins."),
        ("Who picked up the napkins?", "Who went after the paper that blew away?"),
        ("Who located a better place to eat?", "Whose discovery kept the wind off our lunch?"),
    ),
    _Scene(
        "platform", ("Linden", "Ashford", "Belmont", "Oak Hill"),
        ("A porter wheeled the blue trunk onto the train for {a}. The tag on its handle gave the destination as {b}. I caught him just before he shut the luggage van and showed him the mistake.",
         "According to the label, my trunk was bound for {b}. Through the window I saw it being loaded onto the {a} train instead. A shout from me brought the porter running back."),
        ("Where was the wrong train headed?", "Where was the train headed when the porter loaded the trunk?"),
        ("Which place did the luggage label name?", "Where was the trunk supposed to go?"),
    ),
    _Scene(
        "dress_rehearsal", ("silver crown", "gold crown", "jeweled crown", "brass crown"),
        ("The queen had left her {a} on the bus. Her brother lent her his {b} for the dress rehearsal. From the back row, nobody could tell that anything was missing.",
         "For the rehearsal, the queen borrowed a {b} from her brother. She had managed to leave her own {a} on the seat of a bus. Even the director failed to notice the change."),
        ("What had the queen forgotten on the bus?", "Which prop was still on the bus?"),
        ("What did the queen borrow?", "What did the queen use in place of the missing item?"),
    ),
    _Scene(
        "night_visitor", ("hedgehog", "badger", "raccoon", "field mouse"),
        ("Something had been raiding the fallen pears after dark. On Friday the trail camera caught a {a} eating one. The clock on the camera had stopped, so the hour of the visit remains a mystery.",
         "A {a} was halfway through a pear when the garden camera took its only picture that night. It was easy to identify the visitor. With the camera clock broken, we could only guess what time it came."),
        ("Which animal was photographed eating fruit?", "What kind of animal appeared in the picture?"),
        ("At what hour did the animal visit?", "What was the exact time of the visit?"),
        key="a?", extra=("midnight", "nine o'clock", "ten o'clock", "eleven o'clock"),
        resolved=("Something had been raiding the fallen pears after dark. On Friday the trail camera caught a {a} eating one. The clock in the corner of the picture read {fact}.",
                  "A {a} was halfway through a pear when the garden camera took its only picture that night. It was easy to identify the visitor. The camera recorded the visit at exactly {fact}."),
    ),
    _Scene(
        "snowbound", ("map room", "old chapel", "school gym", "village hall"),
        ("Snow closed the pass on the night of our concert. We had booked the {a}, but it was on the far side of the hill. The caretaker opened the {b} for us, and we performed there by candlelight.",
         "We played to a packed audience in the {b}. Nobody had expected a concert there until snow cut off the road to the {a}, our original venue. The caretaker even found us a piano."),
        ("Which venue had the musicians booked?", "Where had the concert been due to take place?"),
        ("Where did the concert actually take place?", "Which venue hosted the performance?"),
    ),
    _Scene(
        "lost_sketch", ("Nadia", "Francis", "Maya", "Leo"),
        ("A drawing of the harbor slipped from a library book into my lap. The artist, {a}, had signed it in pencil. When I asked at the desk, {b} recognized the signature and called the artist for me.",
         "The librarian, {b}, made a phone call on my behalf. I had found a harbor sketch tucked between the pages of a book. Its creator, {a}, was delighted to learn that it had turned up."),
        ("Who drew the picture?", "Who was the artist behind the sketch?"),
        ("Who phoned the artist?", "Who helped by making a call?"),
    ),
    _Scene(
        "wrong_turn", ("stone bridge", "water tower", "mill pond", "railway arch"),
        ("At the {a} we took the wrong fork. The sound of traffic grew fainter until we reached the {b} and realized we were walking away from town. We turned back there.",
         "The {b} was as far as we got before retracing our steps. We had meant to walk into town. Looking at the map again, we could see that our mistake went all the way back to the fork by the {a}."),
        ("Where did the walkers first go astray?", "Which landmark stood beside the misleading fork?"),
        ("Where did they reverse direction?", "At what landmark did the walkers turn around?"),
    ),
    _Scene(
        "sealed_envelope", ("train ticket", "lock of hair", "pressed fern", "brass key"),
        ("An envelope fell out of a tear in the lining of the old coat. Inside was a {b}, carefully wrapped in tissue. The flap bore no name, and nobody in the family knew who had put it there.",
         "The tailor found a {b} in a small envelope sewn into the coat. There was no writing on the paper. Whoever had hidden the little parcel left no clue to their identity."),
        ("Who hid the envelope in the coat?", "Who concealed the parcel?"),
        ("What was wrapped in tissue?", "What object did the envelope contain?"),
        key="?b", extra=("Ivor", "Emily", "Clara", "Edwin"),
        resolved=("An envelope fell out of a tear in the lining of the old coat. Inside was a {b}, carefully wrapped in tissue. My cousin {fact} admitted hiding the envelope there.",
                  "The tailor found a {b} in a small envelope sewn into the coat. We asked around the family. In the end, {fact} confessed to hiding the parcel."),
    ),
    _Scene(
        "late_delivery", ("Mina", "George", "Tessa", "Arun"),
        ("The parcel for {a} arrived while the shop was shut. A neighbor named {b} signed for it and tucked it under the {c} for safekeeping. I left a note on the shop door with directions.",
         "Look under the {c} for the missing delivery. It was addressed to {a}, but the shop had closed early. The neighbor who took it in, {b}, left it there."),
        ("Who was the intended recipient?", "Whose name was on the parcel?"),
        ("What did the neighbor put the parcel beneath?", "Under what object can the delivery be found?"),
        key="ac", extra=("porch bench", "garden table", "back stairs", "striped awning"),
    ),
    _Scene(
        "open_mic", ("poem", "ballad", "monologue", "comic sketch"),
        ("I had spent a week rehearsing a {a} for the open mic. Then the act before me performed exactly the same piece. I dug out an old {b} and went on with that instead.",
         "My old {b} got an unexpectedly warm reception at the open mic. It was a last-minute choice. The performer ahead of me had already done the {a} I had prepared."),
        ("Which kind of piece had the speaker rehearsed?", "What had the previous performer done?"),
        ("What did the speaker perform instead?", "Which kind of piece did the audience welcome warmly?"),
    ),
    _Scene(
        "first_flight", ("Mabel", "Pip", "Jasper", "Fern"),
        ("We watched the young owls from the kitchen window. {a} was the first to fly clear of the nest. Long after the others had reached the oak, {b} was still peering down from the rim.",
         "Only {b} remained in the nest by sunset. The other owls had made the short flight to the oak one at a time. The first to reach the tree was {a}, the smallest of the brood."),
        ("Which owl led the way out of the nest?", "Which owl reached the tree first?"),
        ("Which owl stayed behind?", "Who was still in the nest at sunset?"),
    ),
    _Scene(
        "washed_ashore", ("cork float", "toy boat", "rubber duck", "wooden crate"),
        ("After the storm we found a {a} tangled in the seaweed. A patch of blue paint had survived on its underside. There was no way to tell which port it had drifted from.",
         "A {a} washed up on our beach with the morning tide. We turned it over and found traces of blue paint. Its port of origin is still a puzzle."),
        ("What had become caught in the seaweed?", "What object came ashore?"),
        ("Which port did the object come from?", "What was the name of its port of origin?"),
        key="a?", extra=("Whitby", "Hull", "Dover", "Falmouth"),
        resolved=("After the storm we found a {a} tangled in the seaweed. A patch of blue paint had survived on its underside. A sailor recognized it and told us it had washed overboard in the port of {fact}.",
                  "A {a} washed up on our beach with the morning tide. We turned it over to read the writing on the base. It listed {fact} as the port of origin."),
    ),
    _Scene(
        "bakery_queue", ("sunflower loaf", "rye boule", "sesame roll", "plain baguette"),
        ("The customer ahead of me bought the last {a}. I was about to leave when the baker pulled a tray from the oven. I walked home with a warm {b} in a paper bag.",
         "I ate a piece of my {b} on the way home from the bakery. I had gone in hoping for a {a}, but the person just ahead of me had bought the last one. The fresh batch smelled too good to pass up."),
        ("What did the previous customer buy?", "What had the narrator intended to buy?"),
        ("Which item did the narrator take home?", "What did the narrator taste on the way home?"),
    ),
    _Scene(
        "pottery_fair", ("green jug", "speckled bowl", "tall vase", "blue mug"),
        ("Rain began just as we were packing up the stall. I wrapped the {a} in a towel, but the {b} slipped through my wet fingers. We swept up the pieces before loading the van.",
         "There were only shards of the {b} left to sweep up. It had slipped from my hands in the rain at the end of the fair. The {a} made it home safely, snug in a towel."),
        ("What did the stallholder wrap up?", "Which piece of pottery survived the journey?"),
        ("What broke while the stall was being packed away?", "Which item did the stallholder drop?"),
    ),
    _Scene(
        "relay", ("Fatima", "Will", "Sasha", "Dev"),
        ("We were running last when {a} handed the baton to {b}. Our new runner took the bend on the inside and passed the whole field. The crowd was on its feet for the finish.",
         "The crowd roared as {b} swept past every other runner on the bend. A moment earlier our team had been in last place. It was {a} who had just passed the baton to our hero."),
        ("Who gave up the baton?", "Which runner passed the baton?"),
        ("Who overtook the other teams?", "Which runner received the baton and took the lead?"),
    ),
    _Scene(
        "station_piano", ("Monday", "Wednesday", "Friday", "Sunday"),
        ("A piano appeared in the station hall on {b}. By evening the lid was covered with requests for songs. The station manager still has no idea who donated it.",
         "Someone gave the station a piano and asked to remain anonymous. It was delivered on {b}. That evening the first passengers gathered around to sing."),
        ("Who gave the station the piano?", "What was the donor's name?"),
        ("On which day did the instrument arrive?", "When was the piano delivered?"),
        key="?b", extra=("Elise Park", "David Bell", "Ben Walsh", "Sana Khan"),
        resolved=("A piano appeared in the station hall on {b}. By evening the lid was covered with requests for songs. A card beside the keys thanked {fact} for donating the instrument.",
                  "A local musician named {fact} gave the station a piano. It was delivered on {b}. That evening the first passengers gathered around to sing."),
    ),
    _Scene(
        "rooftop", ("copper dome", "bell tower", "church spire", "clock face"),
        ("I had always used the {a} to pick out our street from the hill. When the fog rolled in, it vanished. Only the {b} still caught the sun above the mist.",
         "The {b} shone in the last of the sunlight. Fog had swallowed the rest of the skyline, even the {a} that usually helped me find our street from a distance. I folded my map and waited."),
        ("What was the narrator's usual landmark?", "Which feature normally marked the way home?"),
        ("What remained visible in the sunlight?", "What could still be seen above the fog?"),
    ),
    _Scene(
        "torn_page", ("recipe", "shopping list", "poem", "sketch"),
        ("The date on the {a} made no sense until I turned it over. Someone had copied a {b} onto the back years later. The ink on that side was still bright blue.",
         "On one side of the paper was a faded {a}. A later hand had used the reverse for a {b} in vivid blue ink. That explained the two very different dates."),
        ("What was originally on the paper?", "What was on the faded side?"),
        ("What had been copied in blue ink?", "What was the later addition?"),
    ),
    _Scene(
        "night_train", ("Leah", "Samir", "Oscar", "Jane"),
        ("I slept through the border crossing and so did {a}. Across the aisle, {b} was wide awake and saw the guards change. We heard the whole story over breakfast.",
         "At breakfast {b} told me how the guards had changed at the border. Neither my bunkmate, {a}, nor I had seen a thing. We had both been fast asleep."),
        ("Who else slept through the crossing?", "What was the name of the narrator's sleeping companion?"),
        ("Who witnessed the change of guards?", "Who described the crossing at breakfast?"),
    ),
    _Scene(
        "first_prize", ("pear tart", "ginger cake", "lemon pie", "plum pudding"),
        ("A blue ribbon hung from the plate holding the {a}. The contest rules said blue meant first prize. The judges announced the result but kept the winning score to themselves.",
         "The judges gave first place to the {a} and pinned a blue ribbon beside it. They read out the names of the finalists. No scores were made public."),
        ("Which dessert won the contest?", "What was the prizewinning dessert?"),
        ("How many points did the winning dessert earn?", "What score did the judges give the winner?"),
        key="a?", extra=("sixty", "seventy", "eighty", "ninety"),
        resolved=("A blue ribbon hung from the plate holding the {a}. The contest rules said blue meant first prize. The judges announced that the winner had earned {fact} points.",
                  "The judges gave first place to the {a} and pinned a blue ribbon beside it. They read out the names of the finalists. The winning score was {fact}."),
    ),
    # Explanations and observations
    _Scene(
        "curtain_test", ("linen", "cotton", "silk", "wool"),
        ("The weaver held two cloth samples against the window. In the {a} sample the threads lay so close together that hardly any light got through. The open weave of the {b} sample let us see the trees outside.",
         "We could make out the garden through the {b} swatch because its threads were spaced far apart. The {a} swatch blocked the view. Under a lens, we saw how tightly its threads were packed."),
        ("Which sample blocked most of the light?", "Which fabric had the denser weave?"),
        ("Which cloth could the group see through?", "Which material gave a view of the garden?"),
    ),
    _Scene(
        "pond_shade", ("east pond", "west pond", "upper pond", "lower pond"),
        ("Both ponds were the same depth and just as cold at dawn. By noon the {a} was much warmer. The {b} lay in the shadow of a shed, which kept the sun off the water all morning.",
         "The shed shaded the {b} until lunchtime. Across the path, sunlight fell directly on the {a}. Although the ponds started the day at the same temperature, the sunny one was warmer by midday."),
        ("Which pond warmed up more by lunchtime?", "Which pond was warmer at noon?"),
        ("Which pond was sheltered from direct sunlight?", "Which pond stayed in the shade?"),
    ),
    _Scene(
        "echo_room", ("gallery", "vestibule", "ballroom", "corridor"),
        ("In the {a}, a clap came back to us as a sharp echo from the bare walls. Thick curtains hung in the {b}. The folds absorbed much of the sound, so a clap there died away quickly.",
         "A single clap faded almost at once in the {b}, thanks to the heavy drapes. Then we tried the {a}. With nothing on the stone walls to soften the sound, we heard a distinct echo."),
        ("Where was the echo easiest to hear?", "In which space did the walls reflect a distinct clap?"),
        ("Where did fabric absorb the sound?", "Where did the sound fade almost immediately?"),
    ),
    _Scene(
        "hollow_tree", ("woodpecker", "parakeet", "starling", "little owl"),
        ("A {b} kept bringing food to a hole in the trunk. The repeated trips were our first hint that there might be a nest inside. We could not see into the hollow, so the number of chicks remains uncertain.",
         "We suspected a nest when we saw a {b} carry insects into the tree again and again. Our view ended at the mouth of the hollow. We never found out how many young birds were inside."),
        ("How many chicks were in the tree?", "How many young birds did the nest hold?"),
        ("Which bird was carrying food?", "Which kind of bird led the observers to suspect a nest?"),
        key="?b", extra=("two", "three", "four", "five"),
        resolved=("A {b} kept bringing food to a hole in the trunk. The repeated trips were our first hint that there might be a nest inside. From the hillside we could see the entire brood of {fact} chicks.",
                  "We suspected a nest when we saw a {b} carry insects into the tree again and again. A camera inside the hollow gave us a clear view. We counted {fact} young birds in all."),
    ),
    _Scene(
        "map_symbols", ("dotted line", "double line", "broken curve", "chain of circles"),
        ("The surveyors used a {a} for the old coastline. A {b} traces the shore as it is today. The strip between the two marks shows how much land the harbor works added.",
         "To find today's waterline, follow the {b} on the plan. The {a} marks the water's edge before the harbor was built. All the ground between those marks was once under water."),
        ("How is the old coastline marked on the map?", "Which mark shows where the sea used to reach?"),
        ("What traces the present shore?", "How does the plan mark today's waterline?"),
    ),
    _Scene(
        "drying_rack", ("striped towel", "plain towel", "checked towel", "fringed towel"),
        ("We hung the {a} in a draft and the {b} in a still corner. Both were equally wet at first. Moving air carried moisture away from the fabric, so the towel in the draft dried sooner.",
         "The {b} stayed damp in the still air under the stairs. The {a} was already dry by then. A steady breeze at the open window had swept moist air away from its surface."),
        ("Which towel dried first?", "Which towel benefited from the breeze?"),
        ("Which towel took longer to dry?", "Which towel was under the stairs?"),
    ),
    _Scene(
        "seed_tray", ("clay pot", "tin cup", "wooden box", "stone bowl"),
        ("Only the seedlings in the {a} leaned sharply to one side. They got their light through a narrow gap in the blinds. A lamp directly above the {b} allowed the stems there to grow straight up.",
         "The stems in the {b} grew upright under an overhead lamp. Those in the {a} bent toward a slit of daylight. The young plants were growing toward the light available to them."),
        ("In which container did the stems bend?", "Which container held the leaning seedlings?"),
        ("Which container was lit from above?", "Where did the plants stand straight?"),
    ),
    _Scene(
        "archive_gap", ("April", "June", "August", "November"),
        ("The mill ledger ends in {a}, halfway down a page. A blank space follows the last delivery entry. That gap tells us when the entries stop, but the reason the clerk stopped writing is a mystery.",
         "The final entry in the mill ledger is dated {a}. Every page after it is blank. There is no surviving explanation for the abrupt end of the record."),
        ("When was the last entry written?", "In what month did the ledger entries end?"),
        ("Why did the clerk stop keeping the ledger?", "What caused the record to end?"),
        key="a?", extra=("a fire", "a flood", "a strike", "a landslide"),
        resolved=("The mill ledger ends in {a}, halfway down a page. A blank space follows the last delivery entry. The clerk stopped keeping the ledger because {fact} closed the mill for good.",
                  "The final entry in the mill ledger is dated {a}. Every page after it is blank. A letter from the clerk explains that {fact} put an end to the business and its records."),
    ),
    _Scene(
        "instrument_pitch", ("red cord", "green cord", "yellow cord", "blue cord"),
        ("We stretched two cords of equal length and thickness across a frame. The {a} was pulled tighter than the {b}. With the same length free to vibrate, the tighter one vibrated faster and gave a higher note.",
         "Plucking the {b} gave a lower note than plucking the {a}. The cords matched in length and thickness. The one that sounded higher had been pulled tighter."),
        ("Which cord produced the higher pitch?", "Which cord was under greater tension?"),
        ("Which cord was looser?", "Which cord sounded lower?"),
    ),
    _Scene(
        "silt_marks", ("ferry landing", "boat ramp", "footbridge", "sluice gate"),
        ("The river slowed as it spread into a wide pool near the {a}. Fine mud settled to the bottom there. At the {b}, a narrow channel kept the current fast enough to carry the mud along.",
         "Water rushed through a narrow passage beside the {b}, carrying fine particles downstream. It spread out and slowed near the {a}. That was where the silt began to collect."),
        ("Near which landmark did mud build up?", "Where did the river leave a deposit of silt?"),
        ("Which landmark stood by the narrow channel?", "Where was the channel narrow?"),
    ),
    _Scene(
        "print_margins", ("travel guide", "cookbook", "poetry collection", "field manual"),
        ("Open the {a} flat and the words disappear into the crease. Its designer left too little space along the inner edge. A generous margin in the {b} keeps every line clear of the binding.",
         "The {b} has plenty of blank space next to the spine, so even the ends of the lines are easy to read. The {a} is a different story. Its narrow inner margin leaves some letters hidden in the fold."),
        ("In which book does the binding obscure some words?", "Which book has less space beside the spine?"),
        ("Which book has the wider inner margin?", "Which book keeps its text clear of the fold?"),
    ),
    _Scene(
        "mystery_signal", ("bell", "whistle", "siren", "horn"),
        ("The recorder caught a sound like a {b} just before dawn. Its pitch and rhythm were easy to hear, even over the wind. A single microphone gave us no way to work out the direction it came from.",
         "We heard what sounded like a {b} on the recording. The microphone picked up the rhythm clearly. The direction of the sound was impossible to establish from that recording alone."),
        ("Which direction did the sound come from?", "From what direction did the noise reach the microphone?"),
        ("What did the recorded sound resemble?", "What did the sound on the recording remind the listeners of?"),
        key="?b", extra=("north", "south", "east", "west"),
        resolved=("The recorder caught a sound like a {b} just before dawn. Its pitch and rhythm were easy to hear, even over the wind. By comparing recordings from several microphones, we traced the sound to the {fact}.",
                  "We heard what sounded like a {b} on the recording. The microphones picked up the rhythm clearly. Their readings showed that the sound came from the {fact}."),
    ),
    _Scene(
        "wharf_tide", ("stone steps", "wooden pier", "sea wall", "ferry dock"),
        ("A chalk mark beside the {a} shows the highest reach of last night's tide. The mark by the {b} records the water level at dawn. The morning mark is lower because the tide went out overnight.",
         "At daybreak, a volunteer marked the water level near the {b}. The previous evening's high tide had left a line of weed by the {a}. As the water retreated, it left that line well above the morning mark."),
        ("Which landmark is beside the high tide mark?", "Where did the tide leave a line of weed?"),
        ("Which landmark is next to the lower mark?", "Where did the volunteer record the morning water level?"),
    ),
    _Scene(
        "museum_glass", ("portrait", "etching", "watercolor", "charcoal drawing"),
        ("Light from a ceiling lamp bounced off the glass over the {a} and shone straight into my eyes. The {b} was just as well lit, yet I could see every detail. Its frame was tilted enough to send the reflection toward the floor.",
         "The glass in front of the {b} was angled to reflect the ceiling light downward. I could examine it without glare. A bright reflection on the {a} beside it hid much of the picture."),
        ("Which work was difficult to see because of glare?", "Which picture was partly hidden by reflected light?"),
        ("Which work had a tilted frame?", "Which work could the visitor study without glare?"),
    ),
    _Scene(
        "bicycle_track", ("cargo bike", "racing bike", "touring bike", "folding bike"),
        ("In the soft sand the {a} left a wide, shallow trail. The {b} cut a narrow groove. Both carried the same load, but the wider tires spread that weight over more ground.",
         "The deep furrow in the sand came from the {b}. Beside it ran a broad, faint track from the {a}. With equal loads, the broader tires sank less because they spread the weight over a larger area."),
        ("Which bicycle spread its weight over more sand?", "Which bicycle had broader tires?"),
        ("Which bicycle made the narrow track?", "Which bicycle sank deeper?"),
    ),
    _Scene(
        "dialect", ("brook", "creek", "beck", "burn"),
        ("Around here, older residents call a small stream a {a}. The word turns up in several local place names as well. Nobody we interviewed could say when people first began using it in the valley.",
         "In the valley dialect, a {a} is a small stream. You can still hear the term in the names of nearby farms. Our records give no date for its arrival in local speech."),
        ("What local word do older residents use for a small stream?", "Which dialect word means a small stream?"),
        ("When was the word first used in the valley?", "When did the term enter the local dialect?"),
        key="a?", extra=("last winter", "last spring", "last summer", "last autumn"),
        resolved=("Around here, older residents call a small stream a {a}. The word is a recent addition to the valley dialect. Residents first used it here {fact}, when a family from the coast brought it with them.",
                  "In the valley dialect, a {a} is a small stream. The term came into local use only {fact}. Before that, residents used a much longer expression."),
    ),
    _Scene(
        "woven_pattern", ("navy", "gold", "violet", "scarlet"),
        ("The threads running the length of this scarf are {a}. The weaver passed {b} yarn across them from side to side. We call the lengthwise threads the warp and the crosswise ones the weft.",
         "On the loom, the weft runs across the warp. Look at the {b} threads going from edge to edge in this scarf. They cross the {a} threads stretched along its length."),
        ("What color is the warp?", "What color are the lengthwise threads?"),
        ("What color is the weft?", "Which color did the weaver use for the weft?"),
    ),
    _Scene(
        "orchard_count", ("Hill Farm", "Brook Farm", "Clover Farm", "Vale Farm"),
        ("The tally for {a} counts baskets of apples. At {b} the pickers counted individual apples instead. We would need to know how many apples went into each basket before comparing the two totals.",
         "The larger number in the log came from {b}, where workers counted every apple separately. At {a} each mark stood for a whole basket. The numbers alone cannot tell us which farm grew more fruit."),
        ("Which farm reported its harvest in baskets?", "Where did one mark represent a basketful?"),
        ("Which farm recorded the fruit one apple at a time?", "Where were individual apples counted?"),
    ),
    _Scene(
        "two_clocks", ("kitchen clock", "hall clock", "study clock", "parlor clock"),
        ("We set both clocks by the noon broadcast. By supper the {a} was ahead of the radio signal, while the {b} was behind it. One clock had gained time and the other had lost it.",
         "Compared with the radio signal, the {b} was running slow by evening. The {a} had gone the other way and was already showing a later time. Both had agreed with the signal at noon."),
        ("Which clock gained time?", "Which clock ran fast?"),
        ("Which clock lost time?", "Which clock lagged behind the signal?"),
    ),
    _Scene(
        "cave_tracks", ("fox", "deer", "goat", "wildcat"),
        ("The tracks in the cave floor matched those of a {b}. We could compare their shape with the prints in our field guide. The sheltered mud preserved them so well that we could not judge their age.",
         "Our field guide helped us identify the prints in the mud as those of a {b}. The tracks were protected from the weather deep inside the cave. How long ago the animal passed through remains uncertain."),
        ("How old were the tracks?", "How long ago did the animal enter the cave?"),
        ("What animal left the tracks?", "Whose prints did the group identify?"),
        key="?b", extra=("two days", "three days", "four days", "five days"),
        resolved=("The tracks in the cave floor matched those of a {b}. We compared their shape with the prints in our field guide. Footage of the animal making them showed that the tracks were exactly {fact} old.",
                  "Our field guide helped us identify the prints in the mud as those of a {b}. A wildlife camera recorded the animal entering the cave. We checked the date and found that it had entered {fact} ago."),
    ),
    # Practical instructions
    _Scene(
        "paper_folds", ("dotted edge", "striped edge", "scalloped edge", "shaded edge"),
        ("Lay the paper face up with the {a} nearest you. Fold the {b} back along the crease and press it flat. The side facing you should stay in place while you work.",
         "Begin with the {a} against the front of your desk, facing you. Lift the {b} and turn it under the sheet. Smooth the fold with the back of a spoon."),
        ("Which edge should be closest to you?", "Which edge goes at the front of the desk?"),
        ("Which part of the sheet do you fold back?", "Which edge should you tuck under?"),
    ),
    _Scene(
        "return_box", ("side door", "front gate", "bike rack", "ticket booth"),
        ("Bring your borrowed skates to the counter by the {a} during opening hours. Once the staff have gone home, use the return box beside the {b}. Tie the laces together so each pair stays together.",
         "If the rink has closed, drop the skates in the box near the {b}. Otherwise, look for the staffed counter by the {a}. Please tie the pair together before you leave."),
        ("Which landmark is near the daytime return counter?", "Where is the counter for returns while the rink is open?"),
        ("What is the after-hours box next to?", "What landmark should a late visitor look for?"),
    ),
    _Scene(
        "color_notes", ("blue pencil", "green pencil", "purple pencil", "brown pencil"),
        ("As you read the draft, circle any unfamiliar words with the {a}. Use the {b} to mark passages you want to discuss. Keeping the colors separate makes it easy to find questions for the group.",
         "Use the {b} to underline anything worth discussing at the meeting. Save the {a} for words whose meanings you need to look up. This way the vocabulary list will be easy to spot."),
        ("What should you use for new vocabulary?", "Which tool marks words to look up?"),
        ("Which tool marks material for discussion?", "What should you use for passages to raise at the meeting?"),
    ),
    _Scene(
        "jam_labels", ("plum", "quince", "peach", "apricot"),
        ("Write the fruit name across the top of each label. For the jars on the left, that name is {a}. Leave the picking date blank because the grower never recorded it.",
         "Label the jars on the left with the word {a} to show which fruit went into the jam. The day the fruit was picked is missing from the harvest notes. Leave that part of each label empty."),
        ("Which fruit name goes on the left batch?", "Which fruit did the cook use for the jars on the left?"),
        ("On what date was that fruit picked?", "What was the picking date for this batch?"),
        key="a?", extra=("the first of July", "the tenth of August", "the fifth of June", "the last day of May"),
        resolved=("Write the fruit name across the top of each label. For the jars on the left, that name is {a}. The grower picked the fruit on {fact}, so write that date underneath.",
                  "Label the jars on the left with the word {a} to show which fruit went into the jam. The harvest notes say the fruit was picked on {fact}. Include that date on the labels."),
    ),
    _Scene(
        "photo_sort", ("white envelope", "striped envelope", "brown envelope", "padded envelope"),
        ("Slip the original photographs into the {a}. Put the copies in the {b} and send only those to the printer. That way the family album can be put back together even if the mail goes astray.",
         "Only the {b} should go in the mail, with the duplicate prints inside. Keep the {a} at home for the originals. The printer can work from copies."),
        ("Which envelope holds the originals?", "Which envelope stays at home?"),
        ("Which envelope should go to the printer?", "Which envelope contains the copies?"),
    ),
    _Scene(
        "plant_tags", ("parsley", "basil", "dill", "thyme"),
        ("The seedlings look alike, so label the rows before you sow. Put the {a} seeds along the fence and the {b} seeds beside the path. Stick a matching tag at the start of each row.",
         "Mark the row next to the path for {b}. The row against the fence is for {a}. Put the labels in now, while you can still tell the seeds apart by their packets."),
        ("What should grow by the fence?", "Which herb belongs in the row by the fence?"),
        ("What should you plant next to the path?", "Which herb gets the row beside the path?"),
    ),
    _Scene(
        "packing_order", ("red pouch", "green pouch", "yellow pouch", "gray pouch"),
        ("Pack the {a} first, right at the bottom of the case. Lay your folded clothes over it. Your tickets are in the {b}, so keep it on top.",
         "Put the {b} on top because it holds the tickets you will need on the way. The {a} can go under all your clothes. You can leave it there until the end of the journey."),
        ("Which pouch goes below the clothes?", "Which pouch can stay at the bottom until arrival?"),
        ("Which pouch should be easiest to reach?", "Which pouch holds the tickets?"),
    ),
    _Scene(
        "studio_booking", ("Monday", "Tuesday", "Thursday", "Saturday"),
        ("To reserve a wheel, call the pottery studio on {b}. The coordinator will put your name on the list. The fee is still under discussion, so no price appears on the form.",
         "The studio takes bookings for pottery wheels by phone on {b}. Ask the coordinator for an open slot. The cost of a session has yet to be decided."),
        ("What is the fee for a pottery session?", "How much will a session cost?"),
        ("On which day should you call to reserve a wheel?", "When does the studio accept bookings?"),
        key="?b", extra=("five pounds", "seven pounds", "eight pounds", "ten pounds"),
        resolved=("To reserve a wheel, call the pottery studio on {b}. The coordinator will put your name on the list. A session costs {fact}, including the clay.",
                  "The studio takes bookings for pottery wheels by phone on {b}. Ask the coordinator for an open slot. The cost is {fact} per session."),
    ),
    _Scene(
        "picture_hanging", ("landscape", "seascape", "still life", "self-portrait"),
        ("Start by hanging the {a} above the mantel. Use the top of its frame as a guide when you hang the {b} beside the window. Check the pair from the doorway before you put your tools away.",
         "The {b} goes by the window, level with the picture over the fireplace. Hang the {a} over the fireplace first. Then you can use it to set the height of the other frame."),
        ("Which painting sets the height for the other one?", "Which painting should go up first?"),
        ("Which painting belongs by the window?", "Which painting goes next to the window?"),
    ),
    _Scene(
        "file_copy", ("Meadow", "Orchard", "Willow", "Harbor"),
        ("Leave the folder called {a} untouched. Copy its contents into {b} and make your changes there. If you want to compare versions later, the original files will still be available.",
         "Use {b} as your working folder. Fill it with copies from {a} before you begin editing. Keep the source folder as it is for future reference."),
        ("Which folder should contain the unedited originals?", "Where do the source files come from?"),
        ("In which folder should you edit the files?", "Which folder is meant for the working copies?"),
    ),
    _Scene(
        "costume_hooks", ("Nora", "Jamal", "Ben", "Yuki"),
        ("Each dancer has a hook backstage. {a} uses the hook marked with a {c}, and {b} uses the one marked with a {d}. Hang each dancer's jacket on the matching hook before the show.",
         "Find the row of costume hooks behind the stage. The {d} marks the place for the jacket belonging to {b}. Look for the {c} when you put away the jacket belonging to {a}."),
        ("Which symbol marks the hook for {a}?", "What marks the hook that {a} uses?"),
        ("Whose jacket goes on the hook with a {d}?", "Which dancer's hook bears the {d}?"),
        key="cb", extra=("star", "crescent", "flower", "heart"),
    ),
    _Scene(
        "tea_card", ("mint", "ginger", "lemon peel", "cinnamon"),
        ("The handwritten recipe says to add {a} to the pot before pouring in the water. Cover the pot and let the tea steep. A stain has made the steeping time unreadable, and no other copy survives.",
         "Put the {a} in the pot first, then add the water and cover the lid with a folded cloth. The next line once gave the number of minutes to wait. That part of the recipe has been torn away."),
        ("What goes into the pot before the water?", "What should you place in the pot first?"),
        ("How many minutes should the tea steep?", "How many minutes does the recipe say to wait?"),
        key="a?", extra=("four", "five", "six", "seven"),
        resolved=("The handwritten recipe says to add {a} to the pot before pouring in the water. Cover the pot and let the tea steep for {fact} minutes. Then pour it through a strainer.",
                  "Put the {a} in the pot first, then add the water and cover the lid with a folded cloth. The next line says to wait {fact} minutes. Pour the tea into warm cups."),
    ),
    _Scene(
        "orchard_route", ("willow tree", "cattle gate", "wooden sign", "pond"),
        ("Stay on the main trail until you reach the {a}. Turn left there and continue to the {b}. From that point the path curves right into the orchard.",
         "Leave the main path at the {a} and take the trail to your left. Follow it as far as the {b}. There the trail swings right and leads straight into the orchard."),
        ("Where should you turn left?", "Which landmark tells you to leave the main path?"),
        ("Where does the path start bending right?", "What marks the rightward curve into the orchard?"),
    ),
    _Scene(
        "pot_supplies", ("yellow cloth", "striped cloth", "square sponge", "round sponge"),
        ("Use the {a} to clear loose soil from the outside of the flowerpot. Dip the {b} in water and wipe the rim with it. Let the pot dry before you add a label.",
         "The rim needs a wipe with a damp {b}. For the loose dirt on the sides, use the {a} while it is still dry. Wait until all the moisture has gone before you label the pot."),
        ("What removes soil from the sides?", "Which tool should you keep dry for the loose dirt?"),
        ("What should you wet to clean the rim?", "What should you use on the rim?"),
    ),
    _Scene(
        "weaving_lesson", ("maple leaf", "pine cone", "sunburst", "swallow"),
        ("Begin the border with a row of diamonds. Work a {a} into the center panel, then add a {b} in each corner. Keep the corners small so the central design stands out.",
         "Place a small {b} at each corner of the square. For the main motif in the middle, weave a large {a}. Finish with a band of diamonds around the outside."),
        ("Which design belongs in the middle?", "What is the main motif?"),
        ("Which design should be repeated at the corners?", "What should appear in each corner?"),
    ),
    _Scene(
        "class_trip", ("notebook", "raincoat", "water bottle", "packed lunch"),
        ("Every pupil should bring a {b} for the field trip. Meet your teacher by the school gates before boarding the coach. The return time is still undecided and will be announced later.",
         "Pack a {b} for the school outing and wait with your class at the gate. Your teacher will check the group before you board. The school has yet to decide what time the coach will be back."),
        ("What time will the coach return?", "When will the coach be back at school?"),
        ("What must each pupil bring?", "What item should pupils pack?"),
        key="?b", extra=("noon", "four o'clock", "five o'clock", "half past three"),
        resolved=("Every pupil should bring a {b} for the field trip. Meet your teacher by the school gates before boarding the coach. The coach will be back at school at {fact}.",
                  "Pack a {b} for the school outing and wait with your class at the gate. Your teacher will check the group before you board. The coach is due back at school at {fact}."),
    ),
    _Scene(
        "sorting_beads", ("copper", "glass", "wooden", "stone"),
        ("Thread the {a} beads onto the long cord. Use the short cord for the {b} beads. Leave a little space at both ends of each cord for the knots.",
         "Set the {b} beads aside for the shorter strand. Make the longer strand with the {a} beads. Remember to leave enough room to tie off each end."),
        ("What kind of beads should you thread on the long cord?", "Which beads should you use for the longer strand?"),
        ("Which beads belong on the short cord?", "What kind of beads should you reserve for the shorter strand?"),
    ),
    _Scene(
        "music_rehearsal", ("flute", "violin", "clarinet", "cello"),
        ("The {a} should play the opening phrase alone. Bring in the {b} as soon as the melody repeats. From then on, listen for each other and keep the pulse steady.",
         "Wait until the tune comes around again before the {b} joins in. The opening belongs to the {a}, playing solo. Once both parts are in, neither player should rush."),
        ("Which instrument starts the piece?", "Which instrument has the opening solo?"),
        ("Which instrument joins on the repeat?", "Which instrument waits for the return of the tune?"),
    ),
    _Scene(
        "harbor_ferry", ("Pelican", "Osprey", "Kestrel", "Heron"),
        ("Look for the ferry named {a} if you are going to {c}. The {b} sails to {d} from the same pier. Read the vessel name carefully before you step aboard.",
         "Both boats leave from this pier, so check the name on the bow. Passengers for {d} should take the {b}. The {a} serves {c}."),
        ("Which ferry should a passenger for {c} board?", "Which boat goes to {c}?"),
        ("Where is the {b} headed?", "What is the destination of the {b}?"),
        key="ad", extra=("Pine Island", "Rock Bay", "Westport", "Sandy Cove"),
    ),
    _Scene(
        "parcel_window", ("courtyard", "bookshop", "bakery", "post office"),
        ("Take the signed slip to the collection window opposite the {a}. The clerk will match it to your parcel. The window is moving next month, but the new address has yet to be chosen.",
         "For now, collect your parcel across the street from the {a}. Hand the clerk your signed receipt. A move is planned for next month and the future location is still undecided."),
        ("What is across from the current collection window?", "Which landmark stands opposite the present collection point?"),
        ("What is the new address of the collection window?", "Where will the collection point be after the move?"),
        key="a?", extra=("Elm Court", "Market Square", "Stone Lane", "Park Street"),
        resolved=("Take the signed slip to the collection window opposite the {a}. The clerk will match it to your parcel. Next month the window will move to its new address on {fact}.",
                  "For now, collect your parcel across the street from the {a}. Hand the clerk your signed receipt. From next month, the collection point will be on {fact}."),
    ),
    # Notices, decisions and everyday reasoning
    _Scene(
        "garden_vote", ("pond", "pergola", "playground", "bandstand"),
        ("The committee considered a {a} and a {b} for the empty lot. The first proposal drew the most votes from residents. It also fit the budget, so the committee approved it and set the other one aside.",
         "Residents had to choose between a {b} and a {a} for the vacant land. The second suggestion won a clear majority. The committee agreed to build the winner and shelved the losing plan."),
        ("What did the committee agree to build?", "Which project won the vote?"),
        ("Which proposal was set aside?", "Which project did the committee shelve?"),
    ),
    _Scene(
        "factory_delay", ("a shortage of timber", "a late shipment of hinges", "a broken saw", "a power cut"),
        ("The workshop blamed the unfinished cabinets on {a}. Several customers had heard a different explanation involving {b}. The foreman checked the log and confirmed the workshop's account.",
         "A rumor blamed the delay in making the cabinets on {b}. The foreman looked up the day's entry in the workshop log. The real cause was {a}."),
        ("How did the workshop explain the delay?", "Why were the cabinets delayed?"),
        ("What explanation had customers heard instead?", "What did the rumor blame?"),
    ),
    _Scene(
        "branch_library", ("Cedar", "Laurel", "Maple", "Birch"),
        ("The {a} branch is having its roof replaced. While that building is closed, library members can collect their reservations at the {b} branch. The books will move back when the work is finished.",
         "For the duration of the repairs, the {b} branch will hold all reserved books. They usually go to the {a} branch. That building is shut until the new roof is in place."),
        ("Which library branch is closed for work?", "Which branch normally holds the reserved books?"),
        ("Which branch is handling collections during the closure?", "Where can members pick up their books during repairs?"),
    ),
    _Scene(
        "poster_credit", ("Marta Ruiz", "Joel Lane", "Asha Patel", "Simon Wood"),
        ("The exhibition poster carries an illustration by {b}. The lettering was added later by a different artist. The gallery has no record of that second artist's name.",
         "The gallery can credit {b} for drawing the picture on the poster. The person who painted the words never signed the work. The identity of the lettering artist remains a mystery."),
        ("Who added the lettering?", "What was the name of the artist who painted the words?"),
        ("Who drew the illustration?", "Who created the picture on the poster?"),
        key="?b", extra=("Alec Mills", "Diana King", "Clare Ward", "Ravi Shah"),
        resolved=("The exhibition poster carries an illustration by {b}. The lettering was added later by a different artist. The gallery credits {fact} for that work.",
                  "The gallery can credit {b} for drawing the picture on the poster. The person who painted the words signed the work on the back. The signature belongs to {fact}."),
    ),
    _Scene(
        "commuter", ("Mill Road", "King Street", "Bridge Lane", "Park Row"),
        ("The bus usually stops at {a} before crossing the river. Roadworks have moved that stop to {b} for the rest of the week. The timetable stays the same.",
         "Until the road crew finishes, catch your usual bus at {b}. The regular stop at {a} is out of use. Buses are still running at the advertised times."),
        ("Where does the bus normally stop?", "Which stop is temporarily out of service?"),
        ("Where should passengers wait this week?", "Which stop should passengers use during the work?"),
    ),
    _Scene(
        "grant", ("puppet theater", "community choir", "dance school", "ceramics club"),
        ("The two applicants for the grant were the {a} and the {b}. Only the latter included the required budget. The panel awarded the grant to the group with the complete application.",
         "The panel received a complete application from the {b} and an incomplete one from the {a}. A missing budget ruled one group out. The other received the grant."),
        ("Which group left out the budget?", "Which applicant was disqualified?"),
        ("Which group received the grant?", "Which group secured the funding?"),
    ),
    _Scene(
        "museum_guides", ("Ada", "Ethan", "Kiran", "Louis"),
        ("Our morning guide, {a}, specializes in {c}. After lunch, {b} takes over for a tour devoted to {d}. Each walk begins at the museum shop.",
         "The afternoon tour is all about {d} and is led by {b}. For a closer look at {c}, join the morning walk with {a}. Meet your guide outside the shop."),
        ("Who leads the walk before lunch?", "Who gives the tour about {c}?"),
        ("What is the subject of the tour led by {b}?", "Which subject does the afternoon walk cover?"),
        key="ad", extra=("Roman coins", "painted tiles", "steam engines", "ancient scripts"),
    ),
    _Scene(
        "railway_repair", ("Easton", "Northgate", "Glen Park", "Highfield"),
        ("Trains now turn back at {a} because of damage farther up the line. A bus meets each train for the rest of the journey. Engineers have yet to set a date for full rail service to resume.",
         "The last station still served by rail is {a}. From there, buses carry travelers past the damaged track. The railway has announced no date for restoring the full route."),
        ("At which station do trains turn around?", "Where must passengers switch from rail to bus?"),
        ("On what date will trains resume the full route?", "When exactly will the whole line reopen?"),
        key="a?", extra=("the first of May", "the tenth of June", "the third of August", "the last day of April"),
        resolved=("Trains now turn back at {a} because of damage farther up the line. A bus meets each train for the rest of the journey. Full rail service will resume on {fact}.",
                  "The last station still served by rail is {a}. From there, buses carry travelers past the damaged track. The railway says the whole line will reopen on {fact}."),
    ),
    _Scene(
        "rental_rooms", ("garden room", "loft", "front parlor", "terrace room"),
        ("The {a} seats more people than the {b}. Only the smaller room has a projector. Our film club needs to show a documentary, so we booked the room with the equipment.",
         "The {b} comes with a projector and a small set of chairs. The {a} has twice as many seats but no way to show a film. We chose the smaller space for our documentary screening."),
        ("Which room has the greater capacity?", "Which room has more seats?"),
        ("Which room did the film club book?", "Where will the documentary be shown?"),
    ),
    _Scene(
        "cloakroom", ("striped scarf", "felt hat", "wool coat", "silk tie"),
        ("After the dance, the caretaker found a {a} and a {b} in the cloakroom. The owner of the first item came back for it at dawn. The other is still waiting at the front desk.",
         "The item still waiting for its owner is a {b}. It was found alongside a {a} in the cloakroom after the dance. Someone collected the latter early this morning."),
        ("Which item did its owner reclaim?", "Which item was collected this morning?"),
        ("What is still at the front desk?", "Which item has yet to be claimed?"),
    ),
    _Scene(
        "lunch_cart", ("noodle soup", "bean stew", "corn chowder", "mushroom pie"),
        ("The cart serves {a} until the lunch bell. As soon as the bell rings, the cook clears that dish away and brings out {b}. By the time we arrived, the bell had just sounded.",
         "We reached the cart moments after the lunch bell. That was when the cook switched to serving {b}. We had just missed the morning special, {a}."),
        ("Which dish had the visitors just missed?", "What was the morning special?"),
        ("What was being served when the visitors arrived?", "Which dish replaced the earlier special?"),
    ),
    _Scene(
        "radio_repeat", ("Tuesday", "Wednesday", "Friday", "Sunday"),
        ("The station plans to repeat the interview on {b}. The first broadcast was cut short by a news bulletin. The producer has yet to settle on a time of day for the repeat.",
         "Listeners can hear the full interview on {b}. A breaking story interrupted the original broadcast before the final question. The station has confirmed the day of the repeat but left the hour open."),
        ("At what time of day will the repeat begin?", "At what hour will the interview be aired again?"),
        ("On which day will the interview be repeated?", "What day can listeners hear the full interview?"),
        key="?b", extra=("noon", "midnight", "eight in the morning", "six in the evening"),
        resolved=("The station plans to repeat the interview on {b}. The first broadcast was cut short by a news bulletin. The producer has scheduled the repeat for {fact}.",
                  "Listeners can hear the full interview on {b}. A breaking story interrupted the original broadcast before the final question. The station will air the repeat at {fact}."),
    ),
    _Scene(
        "newspaper_correction", ("Glass Street", "Queen Square", "Hope Avenue", "Market Lane"),
        ("Yesterday's paper placed the new fountain on {a}. A reader sent us a photograph of the street sign beside it. We checked with the council and can now confirm that the fountain stands on {b}.",
         "The new fountain is on {b}, according to the town council. An earlier edition of this paper gave the location as {a}. We regret the error."),
        ("Which location did the paper give in error?", "Which place did the earlier edition name?"),
        ("Where is the fountain actually located?", "Which location did the council confirm?"),
    ),
    _Scene(
        "workshop_roles", ("Bruno", "Rosa", "Ahmed", "Joy"),
        ("Bring questions about materials to {a}. For a change of session, speak to {b}, who looks after the timetable. The workshop leader cannot move anyone between groups.",
         "Only {b} can transfer a participant to a different session. The person responsible for supplies is {a}. Ask that person for extra clay or paint."),
        ("Who can answer questions about supplies?", "Who should you ask for extra paint?"),
        ("Who handles requests to move to another session?", "Who can arrange a transfer between sessions?"),
    ),
    _Scene(
        "sports_final", ("Falcons", "Lions", "Sharks", "Ravens"),
        ("The {a} led at halftime. After the break the {b} drew level, then scored again just before the final whistle. That last goal decided the match.",
         "A goal in the final minute gave the {b} a narrow victory. The {a} had been ahead at the interval. Their opponents caught up soon after play resumed."),
        ("Which team held the lead at the break?", "Which team was ahead at halftime?"),
        ("Who won the match?", "Which team scored the winning goal?"),
    ),
    _Scene(
        "empty_plinth", ("marble horse", "bronze lion", "stone eagle", "copper stag"),
        ("The empty plinth outside the courthouse once supported a {a}. The sculpture appears in several early photographs of the square. Where it went after the renovation is still a mystery.",
         "Early views of the square show a {a} on the courthouse plinth. Workers removed the sculpture during the renovation. No surviving record tells us where it is today."),
        ("What sculpture used to stand outside the courthouse?", "What did the plinth once hold?"),
        ("Where is the sculpture now?", "Where is the sculpture kept today?"),
        key="a?", extra=("the town museum", "the public garden", "the city archives", "the castle courtyard"),
        resolved=("The empty plinth outside the courthouse once supported a {a}. The sculpture appears in several early photographs of the square. It now stands in {fact}.",
                  "Early views of the square show a {a} on the courthouse plinth. Workers removed the sculpture during the renovation. It is now kept in {fact}."),
    ),
    _Scene(
        "auction", ("writing desk", "rocking chair", "china cabinet", "dining table"),
        ("The {a} attracted more bids than the {b}. Even so, the piece with fewer bids sold for the higher price. A late offer put it well ahead of the crowd favorite.",
         "The most expensive piece at the auction was the {b}. It beat the {a} on price even though the latter drew more bids. A single generous offer made the difference."),
        ("Which item drew more bids?", "Which piece received the greater number of bids?"),
        ("Which piece fetched more money?", "What was the most expensive item?"),
    ),
    _Scene(
        "book_review", ("River Road", "Quiet Hours", "Paper Boats", "Last Light"),
        ("The reviewer praised the ending of {a} but found its opening slow. With {b} the verdict was reversed. The first chapter was gripping, yet the final pages felt rushed.",
         "For a strong opening, the reviewer recommends {b}, despite its hurried ending. The other novel, {a}, takes a long time to get going. Its final chapter earned the warmest praise."),
        ("Which novel ended well according to the reviewer?", "Which book did the reviewer praise for its final chapter?"),
        ("Which novel had a more exciting beginning?", "Which book would the reviewer suggest for a strong start?"),
    ),
    _Scene(
        "outdoor_market", ("fountain", "clock tower", "bandstand", "war memorial"),
        ("At the Saturday market, the stall beside the {a} sells {c}. For {d}, head to the stall by the {b}. Both traders pack up at noon.",
         "Look for the {b} if you want to buy {d} on Saturday morning. The trader next to the {a} sells {c}. Both stalls close at midday."),
        ("What can you buy beside the {a}?", "What does the stall by the {a} sell?"),
        ("Which landmark is beside the stall selling {d}?", "What landmark should a shopper seeking {d} look for?"),
        key="cb", extra=("fresh bread", "cut flowers", "wool blankets", "clay pots"),
    ),
    _Scene(
        "council_minutes", ("reading room", "skate park", "cycle path", "orchard"),
        ("The council voted in favor of the new {b} at its spring meeting. The published minutes record the outcome in a single line. They give no count of the votes on either side.",
         "The plan for the {b} won council approval in the spring. The clerk wrote down the decision but left out the tally. Even the full minutes fail to say how many members voted in favor."),
        ("How many council members voted for the proposal?", "How many council members backed the plan?"),
        ("Which project did the council approve?", "What plan won approval?"),
        key="?b", extra=("six", "seven", "eight", "nine"),
        resolved=("The council voted in favor of the new {b} at its spring meeting. The published minutes record the outcome in a single line. According to that tally, {fact} members voted for the proposal.",
                  "The plan for the {b} won council approval in the spring. The clerk wrote down the decision and the tally. In all, {fact} council members backed the plan."),
    ),
)
