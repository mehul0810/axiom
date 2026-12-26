"""Original short readings with paired, text-grounded changes of circumstance."""

from dataclasses import dataclass


@dataclass(frozen=True)
class _Reading:
    family: str
    passage: str
    conditions: tuple[str, str]
    questions: tuple[str, str]
    choices: tuple[str, str, str, str]


# The first condition connects the first question to {a}. The second changes
# the facts so that the same question calls for {b}. Neither name is fixed to
# a role. The elements of each pair should be interchangeable in the prose.
_READINGS = (
    _Reading(
        "river_bus",
        "People on the river bus pay when they get off. On school trips, one age group gets to "
        "travel without paying a fare. {a} just turned eleven. {b} is thirteen. On our class "
        "trip today, the driver reads out the rule. Free rides are for {c} only. Both children "
        "get off at noon.",
        ("children under twelve", "children twelve and over"),
        ("Who rides for free today?", "Who has to pay at noon?"),
        ("Felix", "Mira", "Samir", "Ruth"),
    ),
    _Reading(
        "dry_laundry",
        "Two loads of washing had just dried on the line. The {a} hung under the porch roof "
        "and the {b} hung out in the garden. A sudden shower soaked everything in the garden. "
        "I took down just the things that were {c} and put them in a basket. The rest stayed "
        "on the line.",
        ("still dry", "wet again"),
        ("What did I put in the basket?", "What did I leave hanging?"),
        ("towels", "sheets", "shirts", "socks"),
    ),
    _Reading(
        "bakery_clock",
        "Our baker sets a little bell for each batch of bread. This morning the bell for the "
        "{a} rang at eight ten. The one for the {b} rang fifteen minutes later. Each batch "
        "came straight out of the oven at the sound of its bell. I bought the batch that came "
        "out at {c}.",
        ("ten past eight", "twenty-five past eight"),
        ("Which bread did I buy?", "Which bread did I pass up?"),
        ("rye loaves", "seed rolls", "oat rolls", "wheat buns"),
    ),
    _Reading(
        "row_of_trees",
        "Walk from the gate to the pond and you pass the {a}, a bench and then the {b}. The "
        "trees on either side of the bench look much the same in winter. We started at the {c} "
        "and followed the path all the way to the other end, stopping to rest on the bench.",
        ("gate", "pond"),
        (
            "Which trees did we pass before our rest?",
            "Which trees came after the bench on our walk?",
        ),
        ("birches", "maples", "elms", "pines"),
    ),
    _Reading(
        "last_slice",
        "At home we share the job of cutting the cake. One person cuts it into two pieces and "
        "the other gets first pick. That way there is a good reason to make the two pieces as "
        "even as possible. Today {a} held the knife while {b} got the plates. The pieces came "
        "out a little uneven. With a grin, the person with first pick took the {c} piece.",
        ("smaller", "larger"),
        ("Who ended up with more cake?", "Who got the smaller share?"),
        ("Dev", "Lily", "Iris", "Nico"),
    ),
    _Reading(
        "mixed_drawers",
        "The drawer on the left has a picture of a leaf. The drawer on the right has a picture "
        "of a bird. We put the {a} on the left and the {b} on the right. When the handle fell "
        "off the drawer with the {c}, we emptied that drawer into a box until we could fix it.",
        ("leaf", "bird"),
        ("What went into the box?", "What stayed in a drawer?"),
        ("buttons", "beads", "stamps", "ribbons"),
    ),
    _Reading(
        "garden_shade",
        "In our yard, the wall casts a long shadow in the morning. By noon the shadow is gone. "
        "The bed by the fence gets sun until lunch and shade all afternoon. I planted {a} by "
        "the wall and {b} by the fence. On the first sunny day of spring I made a little "
        "drawing of the yard in my notebook. At {c}, only one bed was in the sun.",
        ("two in the afternoon", "nine in the morning"),
        ("What was growing in the sunny bed then?", "Which plants were in the shade then?"),
        ("peas", "beans", "spinach", "mint"),
    ),
    _Reading(
        "lost_boot",
        "One of the boys who had been fishing left a muddy boot by the door of the boat shed. "
        "The owner was probably halfway home in a pair of dry shoes by now. There was no name "
        "inside, just a number on the sole. Of the two boys who had been out in the boat, {a} "
        "wore a size six and {b} wore a size eight. The number under the mud was {c}.",
        ("a six", "an eight"),
        ("Whose boot was at the shed?", "Which boy wore the other size?"),
        ("Jacob", "Oscar", "Ravi", "Bruno"),
    ),
    _Reading(
        "market_change",
        "I brought two coins to the market, each worth {c} cents. The price card at the fruit "
        "stall said ten cents for a bag of {a} and twenty cents for a bag of {b}. I handed "
        "over both coins for one bag. The seller counted them and said I had given her the "
        "exact price.",
        ("five", "ten"),
        ("What fruit did I take home?", "What fruit did I leave at the stall?"),
        ("plums", "pears", "grapes", "figs"),
    ),
    _Reading(
        "library_dates",
        "A book with a yellow slip can go home for a week. A book with a blue slip is due back "
        "the very next day. On Monday, {a} picked a book with a yellow slip and {b} picked one "
        "with a blue slip. I marked the book due {c} with a paper star.",
        ("next Monday", "on Tuesday"),
        ("Who took the book with the star?", "Whose book had no star?"),
        ("Grace", "Leon", "Amir", "Dora"),
    ),
    _Reading(
        "two_bridges",
        "There are two ways to get across the stream. The {a} leads to a stone bridge with "
        "steps. The {b} goes over a wooden bridge with a smooth ramp. Workers are replacing "
        "the {c}, so that crossing is closed. A sign at the fork sends walkers along the only "
        "open route.",
        ("ramp", "steps"),
        ("Which route does the sign recommend?", "Which way is closed to walkers?"),
        ("hill path", "mill trail", "farm road", "lake track"),
    ),
    _Reading(
        "pencil_marks",
        "We stood with our backs to the kitchen door while Grandpa marked our heights in "
        "pencil. He does this every year on the last day of school, using the same wooden "
        "ruler. The upper line belonged to {a} and the lower one to {b}. There were three "
        "inches between the lines. We rubbed out the mark for the {c} child by mistake and had "
        "to measure that child again.",
        ("taller", "shorter"),
        ("Who had to stand by the door again?", "Whose original mark was left on the door?"),
        ("Owen", "Tara", "Pavel", "Susan"),
    ),
    _Reading(
        "night_train",
        "The train reached the coast well after dark. From the engine back, the cars carried "
        "{a}, mail and {b}, in that order. A worker began unloading the train at the {c} car. "
        "He rolled his empty cart back for the mail and finished with the load at the opposite "
        "end.",
        ("front", "rear"),
        ("What did the worker unload first?", "What did the worker unload last?"),
        ("flour", "wool", "coal", "timber"),
    ),
    _Reading(
        "paper_kites",
        "In the kite contest, a long tail earns one point and each star earns two. Both "
        "children made long tails. {a} added three stars and {b} added two. The judge handed a "
        "green ticket to the child with {c} points. The other child got a blue ticket with a "
        "picture of a cloud.",
        ("seven", "five"),
        ("Who earned the green ticket?", "Who was given a blue ticket?"),
        ("Priya", "Adam", "Evan", "Lucy"),
    ),
    _Reading(
        "open_window",
        "We kept two little plants in our classroom over the winter. A pot of {a} stood on the "
        "sill of the east window. A pot of {b} stood at the west window. Cold air blew through "
        "the {c} window all night. Only the plant beside the open window lost its leaves.",
        ("east", "west"),
        ("Which plant lost its leaves?", "Which plant kept its leaves?"),
        ("basil", "sage", "thyme", "parsley"),
    ),
    _Reading(
        "choir_pairs",
        "For the concert, each singer needed a partner who sang a different part. I sing the "
        "{c} notes. I was late to practice and by the time I arrived almost everyone had "
        "paired up. Of the two singers still looking for partners, {a} sings the high notes "
        "and {b} sings the low ones. One joined me for a song while the other waited for a new "
        "partner.",
        ("low", "high"),
        ("Who joined me for the song?", "Who was still waiting for a partner?"),
        ("Vera", "Diego", "Anya", "James"),
    ),
    _Reading(
        "birthday_card",
        "The post came just as I was blowing out the candles. A thick envelope from {a} held a "
        "drawing of a whale. Inside a thin envelope from {b} I found a drawing of a fox. My "
        "little sister asked to keep the picture of the animal that lives {c}. I gave it to "
        "her and kept the other drawing.",
        ("in the ocean", "on land"),
        ("Whose drawing did my sister get?", "Whose picture did I keep for myself?"),
        ("June", "Caleb", "Pedro", "Alice"),
    ),
    _Reading(
        "rain_gauge",
        "A jar in the school yard catches the rain. We read the scale at sunset, empty the jar "
        "and set it out again. On {a} the water reached the fourth line. On {b} it barely "
        "reached the second. In my notebook I drew a cloud beside the date with {c} rain and "
        "left the other date plain.",
        ("more", "less"),
        ("Which day got a cloud in my notebook?", "Which day did I leave plain?"),
        ("Monday", "Friday", "Tuesday", "Saturday"),
    ),
    _Reading(
        "torn_map",
        "Only half the map survived the trip through the wash. It had torn along a fold that "
        "ran straight across the middle. I remembered how the map had looked before it tore. "
        "North was at the top. Above that fold had been the {a} and below it the {b}. I still "
        "had the {c} half of the map.",
        ("northern", "southern"),
        ("Which place could I still see on the map?", "Which place was on the missing half?"),
        ("windmill", "castle", "village", "quarry"),
    ),
    _Reading(
        "snail_race",
        "My brother said a snail race would take all day. I thought it would be over by lunch. "
        "At the start of the race we drew a circle in chalk and put two snails in the middle. "
        "We named the one with a pale shell {a} and the one with a dark shell {b}. The snail "
        "with the {c} shell was already outside the circle when its rival finally began to "
        "move.",
        ("pale", "dark"),
        ("Which snail crossed the line first?", "Which snail got off to a late start?"),
        ("Flash", "Rocket", "Dash", "Speedy"),
    ),
    _Reading(
        "school_lunch",
        "There are six seats at each lunch table. We take seats in the order we come through "
        "the door, filling one table before starting another. In the line for lunch, {a} was "
        "sixth and {b} was seventh. A teacher brought a jug of water to the {c} table. The "
        "other table had to wait until she could fill a second jug.",
        ("first", "second"),
        ("Who sat at the table that got water right away?", "Who had to wait for water?"),
        ("Helen", "Dylan", "Joseph", "Wendy"),
    ),
    _Reading(
        "nesting_bowls",
        "Grandma keeps a set of three bowls in a very small cupboard. The {a} holds the middle "
        "bowl, and the {b} fits inside the middle one. She lifted the bowls out, set them side "
        "by side and gave me the {c} of the three for my soup. She filled the middle bowl for "
        "herself and handed the last one to my brother.",
        ("largest", "smallest"),
        ("Which bowl did Grandma give me?", "Which bowl did my brother get?"),
        ("red bowl", "blue bowl", "striped bowl", "white bowl"),
    ),
    _Reading(
        "workshop_noise",
        "The hall was so noisy that we had to send signals through the glass. One raised "
        "finger meant stop. Two meant keep going. Out by the machines, {a} could see only my "
        "left hand and {b} could see only my right. I held up {c} and both workers followed my "
        "signals.",
        (
            "one finger on the left and two on the right",
            "two fingers on the left and one on the right",
        ),
        ("Who stopped working?", "Who kept going?"),
        ("Nell", "Mateo", "Gita", "John"),
    ),
    _Reading(
        "school_play",
        "Just before the curtain rose, the two actors traded hats for fun. The crown had been "
        "on the head of {a}. The tall black hat had belonged to {b}. They had just enough time "
        "to look in the mirror before they heard the opening notes of the play. They went on "
        "stage without changing back. A bright light followed the actor wearing the {c} while "
        "the other actor stood in shadow.",
        ("tall black hat", "crown"),
        ("Who stood in the bright light?", "Who was in shadow on stage?"),
        ("Cora", "Max", "Gus", "Lina"),
    ),
    _Reading(
        "fruit_ice",
        "We froze two trays of juice in different molds for the party. The frozen {a} came "
        "out as little moons. The frozen {b} came out as stars. I dropped all the {c} into a "
        "glass bowl of punch. The rest went back into the freezer in a bag for another day.",
        ("moons", "stars"),
        ("Which juice went into the punch?", "Which juice did I save for later?"),
        ("apple juice", "lemon juice", "lime juice", "cherry juice"),
    ),
    _Reading(
        "rare_stamp",
        "At the stamp club we trade only stamps we have more than one of. I started with just "
        "two stamps, a blue one showing a {a} and a red one showing a {b}. This morning a "
        "letter came with an exact copy of the {c} stamp. At last I have something to trade.",
        ("blue", "red"),
        (
            "Which animal is on the stamp I can trade?",
            "Which animal appears only once in my collection?",
        ),
        ("tiger", "zebra", "rabbit", "horse"),
    ),
    _Reading(
        "putting_up_tents",
        "Each tent takes four pegs. On one side of the field, the {a} had six pegs. Across the "
        "field, the {b} had just two. Before pitching their tents, the two groups decided to "
        "{c}. One group could now put up a tent and lend the spare pegs to the other.",
        ("keep their own bags of pegs", "swap their bags of pegs"),
        ("Which group could lend pegs?", "Which group needed to borrow pegs?"),
        ("Foxes", "Owls", "Bears", "Wolves"),
    ),
    _Reading(
        "seed_packets",
        "Some seeds in our shop come in paper packets and others come in little tins. A packet "
        "holds ten seeds and a tin holds twice as many. We sold two packets of {a} and one tin "
        "of {b}. Then a customer returned {c}. I counted up the seeds our customers had kept.",
        ("the tin", "one packet"),
        ("Which kind of seed did customers keep more of?", "Which kind did they keep fewer of?"),
        ("corn", "squash", "pumpkin", "melon"),
    ),
    _Reading(
        "making_a_quilt",
        "The quilt on my bed has a row of squares along each edge. My aunt used scraps from a "
        "{a} along the top and scraps from a {b} along the bottom. Last night I slept with the "
        "{c} edge under my chin. The opposite edge just barely covered the tips of my toes.",
        ("top", "bottom"),
        ("What had the cloth under my chin once been?", "What was the cloth at my feet made from?"),
        ("dress", "shirt", "skirt", "coat"),
    ),
    _Reading(
        "playground_whistle",
        "Every afternoon one team guards the fort and the other tries to get inside. At the "
        "whistle the teams switch jobs. The {a} started as guards and the {b} started outside. "
        "It began to rain after the teacher had blown the whistle {c}. We finished the game in "
        "the rain.",
        ("twice", "once"),
        (
            "Which team was guarding the fort when the rain began?",
            "Which team was trying to get in then?",
        ),
        ("Reds", "Blues", "Lions", "Hawks"),
    ),
    _Reading(
        "bakery_delivery",
        "We deliver orders of up to twelve rolls by bicycle. Larger orders go by van. This "
        "morning the {a} ordered a dozen rolls and the {b} ordered ten. Then the customer who "
        "had ordered {c} called back to add three more rolls to the order. Each place got its "
        "full order in a single delivery.",
        ("ten", "a dozen"),
        ("Which place got a delivery by bicycle?", "Which place needed the van?"),
        ("hotel", "cafe", "school", "inn"),
    ),
    _Reading(
        "river_stones",
        "My sister and I each picked a stone to take home from the river. Mine was a smooth "
        "{a}. Hers was a rough {b}. We carried them in separate pockets of the same coat. I "
        "swung the coat over my shoulder as we climbed the steep bank and set off across the "
        "fields. By the time we got home, a hole in one pocket had let the {c} stone slip out.",
        ("smooth", "rough"),
        ("Which stone did we lose?", "Which stone made it home?"),
        ("gray pebble", "pink pebble", "black rock", "white rock"),
    ),
    _Reading(
        "evening_bus",
        "The last two buses out of town leave at six and half past six. The early one goes to "
        "{a} and the late one goes to {b}. Starting tonight the bus that leaves at {c} will "
        "take a new route through the park. The other bus still goes past the docks.",
        ("six sharp", "six thirty"),
        ("Which town can I reach by way of the park?", "Where is the bus past the docks going?"),
        ("Oak Hill", "Pine Bay", "Bell Lake", "Rose Hill"),
    ),
    _Reading(
        "recipe_book",
        "To make a pot of soup, our family recipe calls for one cup of {a} and two cups of "
        "{b}. My father makes twice that much soup on Sundays. Last Sunday he began with just "
        "one kind of vegetable. He tipped a bowl holding {c} cups of it into the empty pot. It "
        "was the exact amount he needed for that ingredient.",
        ("two", "four"),
        ("Which vegetable filled the bowl?", "Which vegetable did he still need to add?"),
        ("onions", "carrots", "leeks", "potatoes"),
    ),
    _Reading(
        "street_numbers",
        "On our street the odd numbers run along the side with the big oak trees. The even "
        "numbers are across the road. Number fifteen is a {a} and number sixteen is a {b}. The "
        "city is laying a new pavement on the side {c} the trees. The opposite pavement is "
        "still open.",
        ("with", "across from"),
        (
            "Which business is getting a new pavement outside?",
            "Which business still has an open pavement?",
        ),
        ("bakery", "bookshop", "laundry", "cafe"),
    ),
    _Reading(
        "picture_frames",
        "In the front window of the frame shop, two pictures hang side by side. The {a} is "
        "twice as wide as it is tall. The {b} is twice as tall as it is wide. A crack runs "
        "down the glass over the picture that is {c}. Only that glass needs replacing.",
        ("wider than it is tall", "taller than it is wide"),
        ("Which picture needs new glass?", "Which picture is behind unbroken glass?"),
        ("forest scene", "winter scene", "watercolor", "pencil sketch"),
    ),
    _Reading(
        "parking_sign",
        "A sign at the entrance says that parking is free for the first hour. After that, "
        "drivers pay a small fee at the gate. The {a} arrived at noon and the {b} arrived at "
        "one. One driver stayed for half an hour and the other for two hours. The driver who "
        "arrived at {c} stayed longer.",
        ("twelve", "one"),
        (
            "Which vehicle cost money to park?",
            "Which vehicle was parked for free the whole time?",
        ),
        ("green car", "white van", "red truck", "blue bus"),
    ),
    _Reading(
        "museum_tickets",
        "Your museum ticket is good for a single visit to each room. A guide punches a hole "
        "beside the room name when you go in. If you want to see the same room twice, you need "
        "to come back with a fresh ticket. My ticket lists {a} beside a fish and {b} beside a "
        "boat. There is just one hole, next to the little picture of a {c}.",
        ("fish", "boat"),
        ("Which room have I visited?", "Which room can I still enter with this ticket?"),
        ("North Hall", "South Hall", "Upper Gallery", "Lower Gallery"),
    ),
    _Reading(
        "pool_lanes",
        "To keep swimmers apart, the pool has a rope down the middle. One lane is for lessons "
        "and the other is for people swimming laps. {a} is learning to float. {b} is halfway "
        "through a set of ten laps. This afternoon the sign for {c} hangs above the lane "
        "nearest the door.",
        ("lessons", "laps"),
        ("Who belongs in the lane by the door?", "Who should be in the farther lane?"),
        ("Paula", "Hugo", "Noah", "Kim"),
    ),
    _Reading(
        "clothes_labels",
        "Look for a little picture on the label before you wash these clothes. A hand in a tub "
        "means wash by hand. A plain tub means wash in the machine. The {a} shows a hand and the "
        "{b} shows a plain tub. I set aside the item to wash {c} and packed the other one.",
        ("by hand", "in the machine"),
        ("What did I set aside to wash?", "What did I pack?"),
        ("scarf", "cap", "sweater", "jacket"),
    ),
    _Reading(
        "tide_chart",
        "A strip of wet sand links the island to the shore at low tide. At high tide it lies "
        "under water. The chart by the pier gives low tide as nine and high tide as three. The "
        "{a} leaves at nine and the {b} at three. Both trips take the same route by boat. Our "
        "guide booked us for the trip when the sand is {c}.",
        ("visible", "under water"),
        ("Which trip did the guide book?", "Which trip did we skip?"),
        ("bird tour", "seal tour", "harbor cruise", "island cruise"),
    ),
    _Reading(
        "buying_ribbon",
        "The shop sells ribbon by the meter. A meter of {a} costs two coins and a meter of {b} "
        "costs three. Our class needs four meters, all of one kind, for a banner to hang above "
        "the school gate. The total on the receipt comes to {c} coins. Nothing else is on the "
        "bill.",
        ("eight", "twelve"),
        ("What kind of ribbon did the class buy?", "Which kind did the class leave in the shop?"),
        ("silk", "cotton", "satin", "velvet"),
    ),
    _Reading(
        "town_clock",
        "Two clocks hang above the door to the station. Local time is one hour ahead of the "
        "time in the capital. The clock marked {a} reads five. The one marked {b} reads four. "
        "A traveler wants to set a watch to the time {c}. Both station clocks are working "
        "well.",
        ("here in town", "in the capital"),
        ("Which clock should the traveler copy?", "Which clock should the traveler ignore?"),
        ("North", "South", "East", "West"),
    ),
    _Reading(
        "recycling_day",
        "Our building has a cart with a round opening for empty bottles and a cart with a slot "
        "for old papers. The {a} has the slot and the {b} has the round hole. This week a "
        "truck came to collect only the {c}. The other cart is still full.",
        ("papers", "bottles"),
        ("Which cart did the truck empty?", "Which cart is waiting to be emptied?"),
        ("yellow cart", "green cart", "small cart", "large cart"),
    ),
    _Reading(
        "camp_calendar",
        "Each camp runs for three days in a row, counting the day it starts. The {a} starts on "
        "Monday. The {b} starts on Wednesday. Both camps use the same big field for games and "
        "the same wooden hut for lunch. My cousin can join only a camp that ends on {c}, so we "
        "looked at the calendar together and put a ring around the one that would work.",
        ("Wednesday", "Friday"),
        ("Which camp did we circle?", "Which camp did we rule out?"),
        ("art camp", "music camp", "sports camp", "nature camp"),
    ),
    _Reading(
        "paint_mixing",
        "To make orange paint in class we mix red with yellow. For green we mix blue with "
        "yellow. Two jars on the shelf already hold yellow paint. I add red to the {a} and "
        "blue to the {b}. After mixing, I use the {c} paint for my poster and set the other "
        "jar aside.",
        ("orange", "green"),
        ("Which jar supplied the paint for my poster?", "Which jar did I set aside after mixing?"),
        ("short jar", "tall jar", "glass jar", "plastic jar"),
    ),
    _Reading(
        "parade_flags",
        "For the parade a long line of flags runs from the school to the square. The first "
        "flag by the school is {a}, the next is {b}, and the same two colors repeat all the "
        "way down the street. Count from the school and you will find a bell under the {c} "
        "flag.",
        ("ninth", "tenth"),
        ("What color is the flag over the bell?", "What color is the flag just before it?"),
        ("orange", "purple", "yellow", "green"),
    ),
    _Reading(
        "package_weight",
        "Our post office uses a small scale for parcels up to two kilos and a floor scale for "
        "heavier ones. A box of {a} weighs exactly two kilos. A box of {b} weighs half a kilo "
        "more. The clerk put one box on the {c} scale and asked me to carry the other to the "
        "next counter.",
        ("small", "floor"),
        ("What was in the box the clerk weighed?", "What was in the box I carried away?"),
        ("books", "toys", "tiles", "shells"),
    ),
    _Reading(
        "birthday_secret",
        "Nobody was supposed to tell Dad about the party. I hid the plans inside a {a} and "
        "tucked a shopping list inside a {b}. I stood the two books side by side on an empty "
        "shelf. After breakfast Dad picked up the book on the {c}. Out fell the party plans. "
        "So much for our surprise!",
        ("left", "right"),
        ("Which book was on the left?", "Which book was on the right?"),
        ("cookbook", "picture book", "comic book", "songbook"),
    ),
    _Reading(
        "hats_in_the_wind",
        "Our hats blew off on the way to the fair. The hat with the feather belonged to {a}. "
        "The one with the cord belonged to {b}. A dog ran after them, darting between the legs "
        "of the people in line for tickets. It came back wagging its tail with one hat in its "
        "mouth and the {c} sticking out. We found the other hat in a hedge.",
        ("feather", "cord"),
        ("Whose hat did the dog bring back?", "Whose hat landed in the hedge?"),
        ("Tom", "Rose", "Maya", "Henry"),
    ),
    _Reading(
        "spare_key",
        "Someone had to open the hall for the band at seven, but I would be at work until "
        "eight. I gave a spare key to the neighbor who lives {c} me. In our three flats, {a} "
        "lives on the top floor, I live in the middle and {b} lives on the ground floor.",
        ("above", "below"),
        ("Who got the spare key?", "Which neighbor did I pass over?"),
        ("Ben", "Elsa", "Arthur", "Jaya"),
    ),
    _Reading(
        "cracked_egg",
        "My aunt sent me to the yard to collect two eggs. Under the {a} I found a brown one, "
        "and under the {b} I found a white one. Back in the kitchen she held each egg up to "
        "the light. A fine crack ran across the {c} shell. The other egg was in perfect shape.",
        ("brown", "white"),
        ("Where did I find the cracked egg?", "Where did I find the egg with a whole shell?"),
        ("bench", "cart", "ladder", "bush"),
    ),
    _Reading(
        "street_music",
        "We could hear two tunes at once from the balcony. Down by the fountain, a woman was "
        "playing the {a}. At the foot of the steps a man was playing the {b}. As soon as the "
        "{c} stopped to take a bow, we could hear the other tune quite clearly.",
        ("man", "woman"),
        ("Which instrument could we hear clearly during the bow?", "Which instrument fell silent?"),
        ("flute", "violin", "guitar", "trumpet"),
    ),
    _Reading(
        "muddy_tracks",
        "After lunch there were muddy tracks all over the kitchen floor. My boots leave tiny "
        "stars in the mud, and my brother's leave rings. The trail from the {a} was a row of "
        "stars. Rings led from the {b}. Mum took one look at the floor and called us both back "
        "in. She handed the mop to {c} and the bucket to the other one.",
        ("me", "my brother"),
        (
            "Which door did the person with the mop track mud through?",
            "Which door did the person with the bucket track mud through?",
        ),
        ("back door", "front door", "garden door", "side door"),
    ),
    _Reading(
        "last_page",
        "The story ends with a child finding a {a} under the bed and a {b} in the attic. My "
        "little cousin wanted a different ending. In her version a talking dog carries away "
        "the thing from {c}, and the child takes the other treasure along on a trip around the "
        "world.",
        ("under the bed", "the attic"),
        ("What does the dog take in the new ending?", "What does the child take on the trip?"),
        ("gold coin", "silver spoon", "tiny drum", "wooden bird"),
    ),
    _Reading(
        "chess_match",
        "The final game lasted so long that the sun went down. Someone brought out a lamp so "
        "the players could see the board. Playing with the white pieces was {a}. Across the "
        "board sat {b} with the black pieces. With only a few seconds left on the clock, the "
        "player with the {c} pieces gave up. The crowd cheered for the winner.",
        ("black", "white"),
        ("Who won the game?", "Who gave up just before time ran out?"),
        ("Nina", "Victor", "Mary", "Carlos"),
    ),
    _Reading(
        "old_photo",
        "My grandfather held up a picture of himself as a boy with two dogs. One dog, {a}, was "
        "asleep with its eyes shut. The other, {b}, was watching him with wide eyes. He told "
        "me the dog with its eyes {c} used to follow him all the way to school. The other "
        "always stayed home.",
        ("closed", "open"),
        ("Which dog followed Grandpa to school?", "Which dog stayed home?"),
        ("Buster", "Patch", "Bingo", "Rover"),
    ),
    _Reading(
        "puppet_booth",
        "At the fair I put a puppet on each hand and hid behind a curtain. On my left hand was "
        "a {a}. On my right was a {b}. The little girl in front asked for a song, so I raised "
        "my {c} hand above the curtain and began to sing. I kept my other hand down.",
        ("left", "right"),
        ("Which puppet appeared to sing?", "Which puppet stayed out of sight?"),
        ("dragon", "clown", "pirate", "king"),
    ),
    _Reading(
        "sunken_treasure",
        "We buried two little boxes in the sand, each with a prize inside. We drew a map on "
        "the beach for our friends. A cross marked the spot where we had hidden a {a}. A "
        "circle marked the hiding place of "
        "a {b}. Our friends dug at the {c} and found one prize just before the tide washed the "
        "map away.",
        ("cross", "circle"),
        ("What prize did our friends find?", "What did we still have to dig up?"),
        ("glass marble", "toy boat", "silver ring", "brass key"),
    ),
    _Reading(
        "storm_lantern",
        "When the lights went out, there was just one lantern for the whole house. We agreed "
        "to give it to whoever still had homework to do. At the table, {a} was working on sums "
        "and {b} was writing a story. By the time we found the matches, only the {c} remained "
        "unfinished.",
        ("sums", "story"),
        ("Who got the lantern?", "Who had already finished the homework?"),
        ("Meera", "Boris", "Omar", "Sally"),
    ),
    _Reading(
        "repair_shop",
        "Two customers came in with broken watches. The watch from {a} needed a new spring and "
        "the one from {b} needed a new strap. We had plenty of {c} in the drawer but had to "
        "order the other part. I fixed one watch while its owner had a cup of tea.",
        ("springs", "straps"),
        ("Whose watch was ready after tea?", "Who had to wait for a part?"),
        ("Ella", "Paul", "Rina", "David"),
    ),
    _Reading(
        "beach_race",
        "My cousins raced from the pier to the rocks and back. On the way out {a} took the "
        "lead, with {b} a few steps behind. They rounded the rocks in that same order. On the "
        "way back the runner in second place {c}. They crossed the finish line only a second "
        "apart, both laughing too hard to speak.",
        ("never caught up", "passed the leader for good"),
        ("Who won the race?", "Who finished a second later?"),
        ("Finn", "Molly", "Luca", "Asha"),
    ),
    _Reading(
        "missing_page",
        "A loose page fell out of my notebook on the way to school. On page twelve I had "
        "written a poem about a {a}. On page thirteen was a poem about a {b}. They were on "
        "separate sheets. When I opened the book in class, the numbers jumped straight from "
        "{c}.",
        ("eleven to thirteen", "twelve to fourteen"),
        ("What was the missing poem about?", "What was the subject of the poem I kept?"),
        ("river", "mountain", "forest", "desert"),
    ),
    _Reading(
        "picnic_baskets",
        "My grandmother sets out two baskets before every picnic. The one with a lid is for "
        "hot food and the open one is for cold food. I packed the {a} under the lid and the "
        "{b} in the open basket. It took both of us to carry the baskets down the narrow path "
        "between the trees. When we reached the lake we ate the {c} food first and saved the "
        "rest for supper.",
        ("hot", "cold"),
        ("What did we eat by the lake first?", "What did we save for supper?"),
        ("potatoes", "pancakes", "pies", "sandwiches"),
    ),
)


def examples() -> list[dict]:
    """Return eight readings per family in deterministic, adjacent contrast pairs."""
    rows = []
    for reading in _READINGS:
        for pair in (0, 1):
            choices = reading.choices[2 * pair : 2 * pair + 2]
            questions = reading.questions[::-1] if pair else reading.questions
            for a, b in (choices, choices[::-1]):
                for change, condition in enumerate(reading.conditions):
                    answers = (b, a) if change else (a, b)
                    rows.append({
                        "family": reading.family,
                        "passage": reading.passage.format(a=a, b=b, c=condition),
                        "questions": list(questions),
                        "answers": list(answers[::-1] if pair else answers),
                    })
    return rows
