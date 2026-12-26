"""Independent paired transfer packet. Only id and prompt belong in inference."""

from copy import deepcopy

from evals.unseen22 import grade as grade


# The two substitutions ask about different referents in one account.
# Exactly five pairs per stratum have one missing fact.
_READING = {
    "plain_everyday": (
        ("pantry", "The pantry takes donations on Tuesday. Volunteers pack boxes on Wednesday "
         "and deliver them on Friday.", "On which day do volunteers ~?", "pack boxes",
         "Wednesday", "deliver boxes", "Friday"),
        ("coat", "My coat has wooden buttons and a silk lining. The belt is made of leather. "
         "I found the coat in a charity shop.", "What material is the ~ made of?",
         "lining", "silk", "belt", "leather"),
        ("shuttle", "The shuttle leaves from Maple Park, stops at East School and ends its "
         "run at City Hall.", "Where does the shuttle ~? Give the complete name.",
         "end its run", "City Hall", "begin its run", "Maple Park"),
        ("bakery", "Our daily specials are apple pie in the morning and lemon cake at lunch. "
         "We also take reservations.", "What is the ~ special? Give the two-word name.",
         "morning", "apple pie", "evening", "unknown"),
        ("laundry", "Laundry room prices went up. A wash now costs $4 and a drying cycle "
         "costs $2. Soap still costs $1.", "How much does ~ cost? Include the dollar sign.",
         "a drying cycle", "$2", "a wash", "$4"),
        ("casting", "In the school play Rita plays the queen, Tom plays the cook and "
         "Annie plays the doctor. Sam directs.", "Who plays the ~?", "doctor", "Annie",
         "queen", "Rita"),
        ("post", "The blue mailbox is for letters. Use the green box for cards and the "
         "gray one for parcels.", "Which color is used for ~?", "cards", "green",
         "letters", "blue"),
        ("repairs", "A loose wire caused the bell to fail. The gate jammed because of a "
         "bent hinge. The lock still works.", "What caused the ~ problem? Omit the article.",
         "gate", "bent hinge", "bell", "loose wire"),
        ("orchard", "Our first harvest yielded 16 baskets of pears and 23 baskets of apples. "
         "We picked the plums later that week.", "How many baskets of ~? Give digits only.",
         "plums did we pick", "unknown", "apples did we pick", "23"),
        ("kiosk", "You can rent a bike for 45 minutes or a scooter for 30 minutes. "
         "Helmets are included with both rentals.", "How long is the ~ rental? Include the unit.",
         "bike", "45 minutes", "scooter", "30 minutes"),
        ("puppies", "The black puppy answers to Pepper. Her brown brother is Rusty. "
         "Their mother, Daisy, loves the beach.", "What is the ~ puppy called?",
         "brown", "Rusty", "black", "Pepper"),
        ("parade", "The parade starts at noon. The band meets at ten and the dancers arrive "
         "at eleven. Everyone should bring water.", "What time ~? Use one word.",
         "does the band meet", "ten", "do the dancers arrive", "eleven"),
        ("boxes", "We kept the winter blankets in the attic, the extra towels in the closet "
         "and the spare pillows in the bedroom.", "Where did we keep the ~? Use one word.",
         "extra towels", "closet", "winter blankets", "attic"),
        ("practice", "June runs track in the spring and plays soccer in the fall. Her "
         "brother prefers swimming.", "What sport does June do in the ~?",
         "fall", "soccer", "winter", "unknown"),
        ("curriculum", "Year one focuses on reading. In year two the focus shifts to "
         "writing. The final year covers public speaking.", "What is the focus of year ~?",
         "two", "writing", "one", "reading"),
        ("paint", "We painted the porch pale pink, the shed dark brown and the fence "
         "bright white before moving in.", "What color did we paint the ~? Include the shade.",
         "fence", "bright white", "porch", "pale pink"),
        ("lunchbox", "The lunch bag contained a cheese sandwich, a ripe peach and a carton "
         "of milk. I saved the peach for later.", "What was in the ~? Name the food or drink.",
         "sandwich", "cheese", "carton", "milk"),
        ("choir", "We rehearse on the second floor and perform on the ground floor. "
         "The building has a lift near the stairs.", "On which floor do we ~? Include floor.",
         "perform", "ground floor", "rehearse", "second floor"),
        ("lost", "The office found a wallet on the bus and an umbrella at the station. "
         "Someone also turned in a scarf.", "Where was the ~ found? Give one word.",
         "scarf", "unknown", "wallet", "bus"),
        ("pot", "Add 3 cups of water to 1 cup of rice. Stir in 2 cups of beans once "
         "the rice is tender.", "How much ~ goes in? Include the unit.",
         "water", "3 cups", "rice", "1 cup"),
        ("radio_drama", "Episode six features a storm. Episode seven tells the story of a "
         "shipwreck and episode eight ends with a rescue.", "Which episode features a ~? "
         "Give only the number word.", "rescue", "eight", "shipwreck", "seven"),
        ("ferry", "The upper deck has seats for 35 passengers. The lower deck seats "
         "48 passengers and has room for bikes.", "How many passenger seats are on the "
         "~ deck? Give digits only.", "upper", "35", "lower", "48"),
        ("lodging", "I stayed with my aunt in Boston. In Denver I stayed with my cousin. "
         "I flew home from Seattle.", "In which city did I stay with my ~?",
         "cousin", "Denver", "aunt", "Boston"),
        ("journal", "I began this journal in March and finished it in October. I used a "
         "black pen for every entry.", "In which month did I ~ the journal?",
         "finish", "October", "buy", "unknown"),
        ("plumbing", "The kitchen tap drips. The bathroom sink is blocked and the laundry "
         "pipe rattles. Call the plumber tomorrow.", "What is wrong with the ~? Give only "
         "the verb.", "laundry pipe", "rattles", "kitchen tap", "drips"),
    ),
    "plain_unusual": (
        ("vineyard", "Plot T9b grows the Neral grape. Plot T9d grows the Vostin grape. "
         "Both plots overlook the Wek valley.", "Which grape grows on plot ~?",
         "T9d", "Vostin", "T9b", "Neral"),
        ("customs", "The entry permit bears stamp VK-809. The export permit bears stamp "
         "XV-913. No other stamps are valid.", "Which stamp is on the ~ permit?",
         "transit", "unknown", "entry", "VK-809"),
        ("glaze", "The first tile has a glaze of zinc ochre. The next has a glaze of "
         "opal ash. The last one is bare clay.", "What glaze is on the ~ tile? Use two words.",
         "first", "zinc ochre", "second", "opal ash"),
        ("telescope", "The comet was visible from site Qar-3 for 17.6 seconds and from "
         "site Uli-7 for 29.4 seconds. Both teams recorded it.", "How long was it visible "
         "from ~? Include the unit.", "Uli-7", "29.4 seconds", "Qar-3", "17.6 seconds"),
        ("mural", "The mural was designed by Anevo Li, painted by Tova Kelk and restored "
         "by Rulan Ote. It covers the entire stairwell.", "Who ~ the mural? Give both names.",
         "painted", "Tova Kelk", "designed", "Anevo Li"),
        ("telegraph", "The code for rough water is 81Q. The code for clear water is 18J. "
         "The crew also learned the fog signal.", "What is the code for ~?",
         "rough water", "81Q", "fog", "unknown"),
        ("parcel", "Parcel E7 weighed 0.037 kg before packing and 0.121 kg after packing. "
         "Parcel F2 weighed 0.309 kg on arrival.", "How much did parcel E7 weigh ~ packing? "
         "Include kg.", "after", "0.121 kg", "before", "0.037 kg"),
        ("clan", "House Zirin flies the banner of the copper ibis. House Avex flies the "
         "banner of the violet lynx. A silver toad marks the palace.", "Which animal marks "
         "the banner of House ~? Include its color.", "Avex", "violet lynx",
         "Zirin", "copper ibis"),
        ("mixing", "For track H the engineer set the gain to +6.5 dB and the peak limit to "
         "-1.7 dB. Track J was muted.", "What was the ~ on track H? Include sign and unit.",
         "gain", "+6.5 dB", "peak limit", "-1.7 dB"),
        ("archive", "The atlas is in drawer D/409. Drawer K/211 holds the plans. The "
         "index is in drawer B/191.", "Which drawer holds the ~? Return the code.",
         "index", "B/191", "plans", "K/211"),
        ("seedbank", "The vault holds 4817 samples of wild oats and 6209 samples of millet. "
         "Some rye has just arrived.", "How many samples of ~ are there? Use digits.",
         "rye", "unknown", "wild oats", "4817"),
        ("dialect", "In our invented language fezu means salt, neqqu means sugar and "
         "zelom means broth. Stress the second syllable.", "What word means ~?",
         "broth", "zelom", "sugar", "neqqu"),
        ("saddle", "The bridle is size V-2R. The saddle is size L-8K and the girth "
         "is size C-9F. All three are black.", "What size is the ~?",
         "saddle", "L-8K", "bridle", "V-2R"),
        ("bonds", "The fictional city of Ezo borrowed 7361 crowns from Pira and 5194 crowns "
         "from Teth. It repaid both loans.", "How much did Ezo borrow from ~? Include the "
         "currency.", "Pira", "7361 crowns", "Teth", "5194 crowns"),
        ("dyes", "The dyer named her red mixture Veyra No 6 and her yellow mixture "
         "Ormi No 4. Each jar is sealed with wax.", "What is the full name of the ~ mixture?",
         "yellow", "Ormi No 4", "red", "Veyra No 6"),
        ("circuit", "The north circuit was inspected at 04:38:11. The west circuit was "
         "inspected at 04:51:09. The east team lost its clock.", "When was the ~ circuit "
         "inspected? Give the timestamp.", "north", "04:38:11", "east", "unknown"),
        ("harmonica", "The harmonica plays in the key of F# while the whistle plays in "
         "Eb. The third musician plays a drum.", "What key does the ~ play in?",
         "whistle", "Eb", "harmonica", "F#"),
        ("reef", "At low tide we mapped Kesh Ul Reef and at high tide we mapped "
         "Riva Ok Reef. Our base was on Isla Yal.", "What reef did we map at ~ tide? "
         "Include Reef.", "low", "Kesh Ul Reef", "high", "Riva Ok Reef"),
        ("invoice", "Invoice 812 lists a subtotal of $412.08 and a delivery fee of "
         "$31.02. The total is $443.10.", "How much is the ~? Include the currency sign.",
         "delivery fee", "$31.02", "subtotal", "$412.08"),
        ("sonar", "Pulse A hit the target at 7.913 s. Pulse B hit at 8.042 s. "
         "The third pulse missed.", "When did pulse ~ hit? Include s.", "B", "8.042 s",
         "A", "7.913 s"),
        ("origami", "Pattern 9 calls for paper in shade QQ15. Pattern 4 requires shade "
         "JM73. Pattern 8 needs two sheets.", "What shade does pattern ~ require?",
         "8", "unknown", "4", "JM73"),
        ("edition", "The first edition was printed in Xalven and bound in Iqulo. The "
         "next edition was printed and bound in Fennix.", "Where was the first edition ~?",
         "bound", "Iqulo", "printed", "Xalven"),
        ("notary", "The charter was signed by Odo Vaz in 1148 and witnessed by "
         "Ilsa Qon. Nix Aro supplied the parchment.", "Who ~ the charter? Give the full name.",
         "signed", "Odo Vaz", "witnessed", "Ilsa Qon"),
        ("casks", "Barrel R contains 81.75 L of oil. Barrel S contains 26.25 L. "
         "Barrel T is empty.", "How much oil is in barrel ~? Include L.",
         "S", "26.25 L", "R", "81.75 L"),
        ("paperwork", "Our London file is named r9-j.txt and the Paris file is named "
         "s5-m.txt. Keep a copy of both.", "What is the exact filename for ~?",
         "London", "r9-j.txt", "Paris", "s5-m.txt"),
    ),
    "indirect_everyday": (
        ("umbrella", "Lisa stepped off the train carrying a yellow umbrella. She lent it to "
         "Grace on the platform. Theo gave them both a lift.", "Who ~? Give the first name.",
         "borrowed something", "Grace", "offered a ride", "Theo"),
        ("timetable", "The poster still says 8 pm for tonight's show. The director moved "
         "it to 6 pm to catch the last bus.", "Which time would I write to ~? Include pm.",
         "correct the poster", "6 pm", "quote the outdated notice", "8 pm"),
        ("distance", "One road takes us through the woods in 12 miles. Going by the coast "
         "adds beautiful views but takes 19 miles. We have plenty of fuel.", "Which distance "
         "goes with the route past the ~? Include miles.", "trees", "12 miles",
         "sea", "19 miles"),
        ("knitting", "I planned to knit mittens for the twins. The yarn ran out after a "
         "single pair, so I bought scarves for them instead.", "Which item ~? Use the plural.",
         "did the twins get from the shop", "scarves", "was my original gift idea", "mittens"),
        ("flowers", "There were lilies on the windowsill. The roses had been moved from "
         "the table to the porch. I saw tulips at the market.", "Where in the house did "
         "the ~ end up? Give one word.", "tulips", "unknown", "lilies", "windowsill"),
        ("arrival", "The twins met me at the airport. The flight was due on Saturday but "
         "we landed a day late, on Sunday. I unpacked on Monday.", "Which day belongs in "
         "the ~ arrival column?", "scheduled", "Saturday", "actual", "Sunday"),
        ("shoebox", "A penny fell out and rolled behind the bookcase as I opened the box. Two things "
         "stayed inside, a brass key and a glass marble.", "What ~? Give a one-word noun.",
         "escaped the box", "penny", "was the brass object", "key"),
        ("costumes", "At the costume party Henry wore a crown, Lucy had a wand and Nina "
         "wore a helmet. Only one of them came by taxi.", "Who brought ~? Give a name.",
         "the headgear fit for royalty", "Henry", "the prop for casting spells", "Lucy"),
        ("overnight", "There are two beds upstairs. The one near the door has a striped "
         "quilt. The bed across the room has a plain quilt.", "Which quilt covers the bed "
         "~? Use the adjective.", "farthest from the exit", "plain", "by the exit", "striped"),
        ("framing", "I left a photograph and a drawing at the frame shop. A week later "
         "the photograph came back in a walnut frame. The drawing is still there.", "What "
         "wood did the shop use for the piece ~? Give one word.", "I collected", "walnut",
         "awaiting collection", "unknown"),
        ("ticket", "Standard seats cost $15. Anyone under twelve pays $7 instead. Babies "
         "in arms pay nothing.", "How much is a standard seat for a ~? Include the dollar sign.",
         "teenager", "$15", "six-year-old", "$7"),
        ("kitchen", "The oven broke before dinner. We had soup from a pot on the stove "
         "and salad straight from the fridge. We skipped the pie.", "Which dish ~? One word.",
         "never made it to dinner", "pie", "needed the burner", "soup"),
        ("crew", "The editor cut the only scene involving a horse. She kept the one with the "
         "fox but moved it just ahead of the one with the cat.", "Which animal ~ in the final "
         "film?", "disappeared entirely", "horse", "appears immediately before the cat scene",
         "fox"),
        ("loan", "My cousin lent me her guitar in May. I gave it back in August. "
         "In July I took it on tour.", "In what month did the instrument ~?",
         "return to its owner", "August", "go on tour", "July"),
        ("brunch", "Everyone ordered a different drink. On the receipt I see tea for "
         "Alice and coffee for my brother Simon. Dad paid his own bill.", "What did ~ order? One word.",
         "the person who paid separately", "unknown", "my brother", "coffee"),
        ("sandbox", "Our red bucket has a crack in its base. The orange bucket is missing "
         "its handle. The purple one is brand new.", "Which color identifies the bucket "
         "that ~?", "would leak", "red", "lost its carrying grip", "orange"),
        ("library", "The desk accepts returns until closing. Late arrivals can use "
         "the chute outside. Pick up reserved books from the shelf indoors.", "What "
         "should I use ~? One noun.", "to return a book after hours", "chute",
         "to collect a book on hold", "shelf"),
        ("transit", "The bus goes from Ashford to Benton, then Clay and finally Dover. "
         "I rode the whole route without getting off.", "Where was I ~? Give the town name.",
         "one stop short of my destination", "Clay", "just before the stop in Clay", "Benton"),
        ("batteries", "The torch uses three cells. The radio uses twice that many, six "
         "in total. The clock needs only one.", "Which item uses the ~ number of cells?",
         "greatest", "radio", "smallest", "clock"),
        ("sewing", "I bought a spool of thread from the corner shop and buttons from the stall at "
         "the fair. My mother brought a zipper with her.", "Where did we buy the item "
         "that ~? Name the shop or stall.", "came on a spool", "corner shop",
         "my mother brought", "unknown"),
        ("gala", "The silver medal went to Rose. Noel took gold and Pat went home with "
         "bronze. There were no ties.", "Who finished ~? Give a name.",
         "just behind the winner", "Rose", "third", "Pat"),
        ("schedule", "Our first train is at 07:10. The next is at 07:40. The final "
         "morning service leaves at 09:15.", "Which is the earliest departure I can "
         "catch if I arrive at ~? Use the printed time.", "07:30", "07:40", "08:00", "09:15"),
        ("business", "Orders placed by noon ship today. Orders placed later ship tomorrow. "
         "Rush orders ship immediately at any hour.", "When will a regular order placed "
         "~ ship? Use the relative day.", "exactly at noon", "today",
         "at two this afternoon", "tomorrow"),
        ("bandstand", "Aunt Meg taught me the violin. Her brother Ben taught me the piano. "
         "Their friend Ray tuned both instruments.", "Which instrument did I learn from ~?",
         "Meg's sibling", "piano", "Ben's sister", "violin"),
        ("chores", "Dad swept the steps while I washed the car. The floor had already been "
         "mopped before we started.", "Who did the work ~? Use the person's "
         "designation in the account.", "completed first", "unknown", "on the steps", "Dad"),
    ),
    "indirect_unusual": (
        ("cargo", "At 03:17 the skiff left Vatru. It called at Neuza for fuel and tied "
         "up in Jolvik for the night.", "At which port did the crew ~?", "stop overnight", "Jolvik",
         "refill the tank", "Neuza"),
        ("apprentice", "Silo Fen taught Runi Maz to work glass. Runi Maz later trained "
         "the palace artisan Kyre Bos.", "Who ~? Give the full name.",
         "learned directly from the palace artisan", "unknown",
         "taught the palace artisan's teacher", "Silo Fen"),
        ("transcription", "I typed F7-KZ into the register. A closer look at the label "
         "showed F2-KZ, so I amended my entry. The box beside it read F2-KX.", "Which "
         "code belongs to the ~?", "entry after the correction", "F2-KZ",
         "original typing error", "F7-KZ"),
        ("union", "Guild Onka refused to sign. Guild Drel signed after a concession. "
         "Guild Tiro had signed the previous week.", "Which guild ~? Give only its name.",
         "needed a compromise", "Drel", "agreed first", "Tiro"),
        ("irrigation", "Gate M04 feeds trough Zet-5. From there water passes through "
         "trough Ely-7 before collecting in tank Uvu-8.", "What is the code for the trough "
         "that ~?", "empties into storage", "Ely-7", "receives water from the gate", "Zet-5"),
        ("oars", "We tested three oars. Taro X bent under 92.6 kg and Veli Q bent at "
         "88.3 kg. We forgot to note the load that bent Povo Z.", "Which load bent the "
         "~? Include kg.", "last oar tested, Povo Z", "unknown",
         "weaker of the two with recorded results", "88.3 kg"),
        ("promenade", "Before the flood, the quay was called Nusu Walk. The new name, "
         "Faro Drift, honors the builders. A plaque still reads Nusu.", "Which full "
         "name should appear on ~?", "a current map", "Faro Drift",
         "a map made before the disaster", "Nusu Walk"),
        ("prices", "Tour A costs 17.25 zeds per person, tour B costs 17.05 zeds and "
         "tour C costs 18.50 zeds. Lunch is included.", "What is the price of the ~ "
         "option? Include zeds.", "least expensive", "17.05 zeds",
         "middle-priced", "17.25 zeds"),
        ("inlay", "Of the three stones, only the orven can be scratched by a fingernail. "
         "Only the rylite scratches glass. The kefra does neither.", "Which stone would "
         "pass a test requiring it to ~?", "leave a mark on glass", "rylite",
         "take a scratch from a fingernail without scratching glass", "orven"),
        ("sprint", "Yas Om finished in 11.109 s. Tim Ir clocked 11.091 s. The remaining "
         "runner, Paz Ki, took 11.190 s.", "Who was ~? Give both names.",
         "quickest", "Tim Ir", "slowest", "Paz Ki"),
        ("brew", "We named the blend with mint Muvi 81 and the one with thyme Kaku 71. "
         "Our stickers picture each ingredient. The lemon blend is being tasted.", "Which blend gets the ~ sticker? "
         "Give its name and number.", "mint leaf", "Muvi 81", "lemon slice", "unknown"),
        ("mosaic", "Niru's mosaic had a border of Z-044 tiles. A ring of V-119 tiles "
         "enclosed the central panel of P-410 tiles.", "Which tiles were ~? Give the code.",
         "furthest from the center", "Z-044", "inside the ring", "P-410"),
        ("heirloom", "Oru Venn gave the compass to his son Jed Ral. Jed passed it down "
         "to his daughter Prel Uvo. She donated it to a school.", "What is the full name "
         "of the ~?", "school's donor", "Prel Uvo", "donor's grandfather", "Oru Venn"),
        ("voyage", "The liner shows B9.14 on tickets booked in advance. At the pier the "
         "fare code changes to W7.13. Staff travel under H8.20.", "What fare code would "
         "~ have?", "a passenger buying at the dock", "W7.13",
         "a crew member on duty", "H8.20"),
        ("maps", "On my map the path runs east from Orm to Daz, then south to Hix and "
         "finally east to Tuv.", "What village is directly ~? Use one name.",
         "west of Tuv", "Hix", "north of Hix", "Daz"),
        ("archives", "Scroll Yad was dated to 731 BCE. Scroll Nef dates from 703 BCE. "
         "Scroll Eon bears no legible date.", "What date belongs to the ~? Include BCE.",
         "scroll with unreadable markings", "unknown", "older of the dated scrolls", "731 BCE"),
        ("canal", "The toll is 3.71 drams for loads below 40 kg. Heavier loads and those "
         "right on the boundary cost 5.49 drams. Empty boats go free.", "What will a boat "
         "carrying ~ pay? Include drams.", "exactly 40 kg", "5.49 drams",
         "half the threshold weight", "3.71 drams"),
        ("timber", "At 34.82 cm the piece marked Biro was too short. We cut down the "
         "41.57 cm piece marked Vasa to fit the gap. Our target was 39.18 cm.",
         "Which length was ~? Include cm.", "left after trimming Vasa", "39.18 cm",
         "the untrimmed length of Vasa", "41.57 cm"),
        ("draw", "At the raffle ticket LA/07 won a vase and AQ/34 won a blanket. "
         "Ticket AR/43 won a candle.", "Which ticket won the item you might ~?",
         "put cut flowers in", "LA/07", "light during a blackout", "AR/43"),
        ("shifts", "The night watch hands over to Kivo at 05:47. Sera takes over at "
         "12:09. Olan relieves her at 19:21.", "When does Sera's shift ~? Copy the time.",
         "end", "19:21", "begin", "12:09"),
        ("fair", "The label on the woven mat reads XN.204. The clay jug bears code "
         "ZE.338. We added a carved spoon to the display later.", "What code identifies "
         "the piece made by the ~?", "potter", "ZE.338", "woodcarver", "unknown"),
        ("lighting", "Switch Rl2 controls both wings. Switch Ix4 lights only the stage "
         "and switch Ey9 darkens the entire theater.", "Which switch should I use to ~?",
         "start a blackout", "Ey9", "illuminate just the performance area", "Ix4"),
        ("roster", "The winner of heat one faces Etto Niv. The runner who places second "
         "faces Zala Pru. Sivo Gin runs in heat two.", "Who is the next opponent of the "
         "~ in heat one? Give both names.", "runner-up", "Zala Pru", "fastest runner", "Etto Niv"),
        ("frost", "At dawn the thermometers read -8.7 C in Gera, -6.2 C in Bavu and "
         "-9.1 C in Orlo. All were checked at once.", "What was the reading in the "
         "~ town? Include sign and unit.", "warmest", "-6.2 C", "coldest", "-9.1 C"),
        ("film", "The rough cut ran for 87m32s. We removed a dream sequence and got it "
         "down to 81m15s. A new ending brought the final cut up to 83m04s.", "Which "
         "runtime includes ~? Keep the original format.", "the new ending", "83m04s",
         "the dream sequence", "87m32s"),
    ),
}


def comprehension():
    """Return two dependent questions per passage in balanced, fixed strata."""
    rows = []
    for cell, records in _READING.items():
        for pair, passage, template, a, first, b, second in records:
            for change, answer in ((a, first), (b, second)):
                question = template.replace("~", change)
                prompt = f"{passage}\n\n{question} Copy the exact answer only. For missing facts, reply unknown."
                rows.append(dict(id=f"u26-reading-{len(rows) + 1:03d}", suite="instruction",
                                 pair=pair, family=pair, form="literal", prompt=prompt,
                                 expected=answer, cell=cell))
    return rows


_INSTRUCTIONS = (
    ("tally", "json", "At a gate, 9 adults and 6 children enter. Then 2 adults and 4 children "
     "exit. Give the ~ counts as a JSON object only, with integer values for keys adults and children.",
     "remaining", {"adults": 7, "children": 2}, "combined entry and exit", {"adults": 11, "children": 10}),
    ("radius", "integer", "A wheel travels 14 cm per turn. From zero, turn it forward 6 times, "
     "then back 2 times. Give the ~ in cm as an integer only.",
     "total distance traveled", 112, "final distance from zero", 56),
    ("postcards", "literal", "For NZ495AU, exchange the ~ two letters with each other. "
     "Keep every other position fixed. Return just the code.", "first", "ZN495AU", "last", "NZ495UA"),
    ("podium", "word", "Omar finished before Phil but behind Jack. Wes beat Jack. No ties. "
     "Who placed ~ among those four? Name only.", "second", "Jack", "third", "Omar"),
    ("rect", "integer", "A rectangular board measures 9 cm by 4 cm. Report its ~. "
     "Write the number alone.", "area in square cm", 36, "perimeter in cm", 26),
    ("supply", "json", "Stock counts for Red, Lime and Blue are 5, 0 and 8. "
     "Report whether each color is ~ using a JSON array of booleans in that order. Nothing else.",
     "in stock", [True, False, True], "below 6 units", [True, True, False]),
    ("switches", "word", "A lamp is on at 9. It switches state at 10, 11 and 12. "
     "Give just on or off for the instant ~ the switch at noon.",
     "before", "on", "after", "off"),
    ("octave", "literal", "Change each vowel in 'avocado' to ~. Leave all consonants "
     "alone. Output just the result.", "its uppercase form", "AvOcAdO", "x", "xvxcxdx"),
    ("rope", "integer", "A climber ascends 32 m then descends 9 m. After a rest she "
     "descends another 4 m. How high above her start is she ~? Only give the integer in meters.",
     "during the rest", 23, "at the end", 19),
    ("rain", "json", "Rainfall in mm for Mon to Thu was 1, 6, 0, 4. For each day ~, "
     "list its three-letter English abbreviation starting with a capital. Only a JSON array, "
     "in weekday order.", "with more than 3 mm", ["Tue", "Thu"],
     "without any rain", ["Wed"]),
    ("prefix", "literal", "Shorten 'stone bridge' to the ~ two letters of each word, "
     "concatenated in word order. Print the four letters only.",
     "last", "nege", "first", "stbr"),
    ("stalls", "integer", "A row of 17 stalls is numbered from 4 through 20. How many "
     "stalls have a number divisible by ~? Give just a number.", "4", 5, "5", 4),
    ("queue", "json", "Starting queue from front to back is Bo, Jo, Ed, Vi. Jo goes "
     "to the ~. Give only a JSON array of all four names from front to back.",
     "back", ["Bo", "Ed", "Vi", "Jo"], "front", ["Jo", "Bo", "Ed", "Vi"]),
    ("inherit", "word", "If cold, take a coat. Otherwise take a hat. On rainy days "
     "always take an umbrella instead. Today is cold and ~. Name the one item only.",
     "dry", "coat", "rainy", "umbrella"),
    ("percent", "integer", "A roll costs 80 coins before a 15 percent discount. "
     "How many coins ~? Output the integer alone.",
     "are saved", 12, "are paid after discount", 68),
    ("toggle", "literal", "In the string AaBbCc, replace all ~ letters with a digit 7. "
     "Send just the edited string.", "capital", "7a7b7c", "lowercase", "A7B7C7"),
    ("races", "json", "Ola took 51 seconds, Pat took 47 and Vic took 53. Sort these "
     "names ~. Send only a JSON array of the names.", "fastest first", ["Pat", "Ola", "Vic"],
     "slowest first", ["Vic", "Ola", "Pat"]),
    ("rings", "integer", "A chain has 21 links. I remove links 6 and 15, counting "
     "from one using original numbering. How many links are in the ~ remaining piece? "
     "Only the numeral.", "longest", 8, "shortest", 5),
    ("join", "literal", "In AX:BZ:CQ, replace the ~ colon with a plus sign. "
     "Write only the revised text.", "first", "AX+BZ:CQ", "second", "AX:BZ+CQ"),
    ("stat", "json", "Given 1, 7, 7, 9, return only a JSON object with one key, ~, "
     "and its numeric value as an integer.", "mean", {"mean": 6}, "median", {"median": 7}),
    ("cards", "word", "The blue card is in the red envelope. The red card is in the "
     "white envelope. The white card is in the blue envelope. Which color is the ~? "
     "Write only that color.", "card in the white envelope", "red",
     "envelope holding the white card", "blue"),
    ("subtotal_pos", "integer", "Evaluate 3 + 4 * 5. Give only the integer result when "
     "you carry out ~ first.", "addition", 35, "multiplication", 23),
    ("words", "json", "Consider noon, map, rain, tree, dusk. Select words containing ~. "
     "Output only a JSON array of those words in the original sequence.",
     "a repeated letter", ["noon", "tree"], "the letter a", ["map", "rain"]),
    ("dial", "literal", "A counter shows 0098. Add ~ to the count. Retain four digits "
     "with leading zeros. Return the display alone.", "1", "0099", "12", "0110"),
    ("museum", "integer", "A gallery opens at 9 and closes at 17 each day, except it "
     "stays shut all day Monday. How many hours is it open from ~ inclusive? Give digits only.",
     "Monday through Friday", 32, "Tuesday through Sunday", 48),
    ("animals", "word", "A turtle has 4 points, a fish 8 and a moth 7. A bonus of 2 points "
     "goes to the ~. Which animal wins with the most points? Animal name only.",
     "turtle", "fish", "moth", "moth"),
    ("track", "json", "Two freight cars weigh 28 and 34 tons before loading. Add 6 tons "
     "to the first and 3 to the second. Give only a JSON object recording the ~ weights "
     "as integers with keys A for first and B for second.", "loaded", {"A": 34, "B": 37},
     "empty", {"A": 28, "B": 34}),
    ("zig", "literal", "Read the letters in ABCDEFGH from left to right, taking every "
     "third letter starting with ~ itself. Only the joined letters.", "A", "ADG", "B", "BEH"),
    ("teamsize", "integer", "A club has 19 people. They form groups of 4, leaving anyone "
     "extra as a reserve. Use as many whole groups as possible. How many people are ~? "
     "Answer with a number only.", "in groups", 16, "reserves", 3),
    ("tiles", "json", "For tile labels X3, Y10, Z5, keep the letters in the same order "
     "and ~ each numeric part. Return only a JSON array of the resulting labels.",
     "double", ["X6", "Y20", "Z10"], "add two to", ["X5", "Y12", "Z7"]),
    ("alphabet", "word", "Three code words are crow, crab, crop. Which comes ~ in ordinary "
     "English alphabetical order? Output that word only.", "second", "crop", "last", "crow"),
    ("vouchers", "integer", "I owe 120 credits. I get 10 percent off the current balance "
     "and a 20 credit coupon. Apply the coupon ~ the percentage reduction. "
     "Give the final amount as an integer.", "before", 90, "after", 88),
    ("slice", "literal", "Change 'plane' into a four-letter word by dropping its ~ letter. "
     "Return just that word.", "first", "lane", "last", "plan"),
    ("parents", "json", "Let X be 4 and Y be 9. For keys X and Y, report whether each "
     "value is ~. Respond with a JSON object containing only those keys and boolean values.",
     "even", {"X": True, "Y": False}, "a multiple of 3", {"X": False, "Y": True}),
    ("timeline", "word", "The workshop is two days after Wednesday. Our team lunch is "
     "one day ~ the workshop. Give only the weekday of the lunch.", "before", "Thursday",
     "after", "Saturday"),
    ("fare", "integer", "A taxi charges 5 coins to start plus 2 coins per kilometer. "
     "We travel 3 km out and 3 km back as ~. Give only the total fare in coins.",
     "one ride", 17, "two separate rides", 22),
    ("stencil", "literal", "Remove the characters at positions 2 and 4 in ORANGE, counting "
     "from ~ starting at one. Use original positions. Keep the rest in order. Output only the result.",
     "the left", "OAGE", "the right", "ORNE"),
    ("two_sets", "json", "Card A shows 4, 5, 7. Card B shows 3, 5, 9. Give integers shown "
     "on ~ in ascending order as a JSON array only.", "both cards", [5],
     "exactly one card", [3, 4, 7, 9]),
    ("beats", "word", "Repeat the cycle clap, snap, tap, one action per beat "
     "starting with clap on beat 1. Which action falls on beat ~? Reply only with the action.",
     "14", "snap", "16", "clap"),
    ("folders", "literal", "Build a file path from data, Logs and part.TXT in that order. "
     "Separate components with forward slashes and ~. No leading slash or quotes. Only the path.",
     "keep case", "data/Logs/part.TXT", "use lowercase throughout", "data/logs/part.txt"),
    ("digit_test", "integer", "For all integers 10 through 29 inclusive, count the ~. Give "
     "only the count.", "numbers containing a 1", 11, "occurrences of the digit 1", 12),
    ("square", "json", "A square has vertices (0,0), (0,3), (3,3), (3,0). Move the square "
     "2 units right and 1 down. Report the new ~ corner as a JSON array [x,y] only. "
     "Right increases x and up increases y.", "top left", [2, 2], "bottom right", [5, -1]),
    ("blocks", "literal", "Split 472903 into pairs from the left. Reverse ~ then join with "
     "no separators. Output only the digits.", "the order of the pairs", "032947",
     "the two digits inside each pair", "749230"),
    ("cookies", "integer", "I have 12 plain and 8 iced cookies. I eat a quarter of the "
     "~ cookies. How many cookies of all kinds remain? Give digits only.", "plain", 17, "iced", 18),
    ("bags", "json", "Bag A has 3 red and 7 blue beads. Bag B has 9 red and 2 blue. "
     "Move ~ from A to B. Report remaining counts in A as JSON only with keys red "
     "and blue and integer values.", "two red beads", {"red": 1, "blue": 7},
     "four blue beads", {"red": 3, "blue": 3}),
    ("scale", "word", "A stone outweighs a shell. A nut is lighter than the shell but "
     "heavier than a leaf. Which object is second ~? Give the noun only.",
     "heaviest", "shell", "lightest", "nut"),
    ("phrase", "literal", "Start with 'oak elm fir'. Put the word pine immediately ~ "
     "elm using single spaces. Output the whole phrase without quotes.", "after", "oak elm pine fir",
     "before", "oak pine elm fir"),
    ("mailing", "integer", "A shipment of 13 books goes into boxes of at most 5. Use the "
     "fewest boxes and fill all except the last. How many ~ are there in the last box? "
     "Answer with the integer alone.", "books", 3, "unused spaces", 2),
    ("parking", "json", "Parking bays 1 to 6 are initially free. Cars take 2, 4 and 6, "
     "then the car in 4 leaves. Which bays are now ~? Give only a JSON array of integers "
     "in ascending order.", "free", [1, 3, 4, 5], "occupied", [2, 6]),
    ("switchback", "literal", "From 13:55 move ~ 35 minutes. Report the time alone in "
     "24-hour HH:MM format.", "forward", "14:30", "backward", "13:20"),
)


# Small families of probes include ties, sign changes, gaps and boundary values.
_NUMBERS = (0, 1, 2, 3, 8, 13, 26, 45, 100, 137)
_SIGNED = (-31, -12, -5, -1, 0, 1, 2, 6, 11, 34)
_LISTS = ([], [0], [-3], [2, 2], [5, -1, 3], [0, 3, -3, 0],
          [6, 1, 0, 2, 2], [-4, -2, -7, -1], [3, 3, 3, 5, 3], [1, 2, 1, 2, -6, 7])
_TEXTS = ("", "Z", "aB", "aaa", "A 1", "oNe!", "z zzz", "4A2?b6", "abC-defg", " a\tb\nD ")
_DIGITS = (0, 7, 10, 20, 41, 204, 555, 9987, 102030, 7001119)
_LINES = ("", " ", "red", "a b", "a BB cc", "  xy\tZ ", "c! 22 +DD", "x XXX z x",
          "alpha\nbeta gamma", "go GO Go go GO")


def _records(values, direction):
    records = []
    for value in values:
        if not records or direction * value > direction * records[-1]:
            records.append(value)
    return records


def _balance(sequence, opening):
    balance = peak = 0
    for symbol in sequence:
        balance += 1 if symbol == opening else -1
        peak = max(peak, balance)
    return peak


_PROGRAMS = (
    ("vials", "ml", _NUMBERS, "Portions of exactly 6 ml are poured from a nonnegative "
     "integer volume in ml. Return the integer ~.", "number of full portions",
     lambda n: n // 6, "volume in ml left over", lambda n: n % 6),
    ("hinge", "s", _TEXTS, "Split the string after its first len(s)//2 characters. "
     "Return the original string with only the ~ half reversed.", "left",
     lambda s: s[:len(s)//2][::-1] + s[len(s)//2:], "right",
     lambda s: s[:len(s)//2] + s[len(s)//2:][::-1]),
    ("milestones", "xs", _LISTS, "Scan the integer list in order. Return a list of strict "
     "record ~, counting the first element if present. Skip ties.", "highs",
     lambda a: _records(a, 1), "lows", lambda a: _records(a, -1)),
    ("rail", "n", _SIGNED, "For integer n return the ~.",
     "greatest multiple of 4 no larger than n", lambda n: n - n % 4,
     "least multiple of 4 no smaller than n", lambda n: n + (-n) % 4),
    ("letterbox", "line", _LINES, "Read words separated by arbitrary whitespace. Form a "
     "single string by joining each word's ~ character in word order, without separators. "
     "Keep case.", "first", lambda s: "".join(w[0] for w in s.split()),
     "last", lambda s: "".join(w[-1] for w in s.split())),
    ("spacers", "a", _LISTS, "Insert a zero immediately ~ each element in the given "
     "integer list. Return the expanded list.", "after", lambda a: [x for n in a for x in (n, 0)],
     "before", lambda a: [x for n in a for x in (0, n)]),
    ("diagonal", "n", _NUMBERS, "Number rows and columns starting at zero in an n by n "
     "square, with n nonnegative. Count the cells where ~. Return that integer.",
     "row is strictly greater than column", lambda n: n * (n - 1) // 2,
     "row is at most column", lambda n: n * (n + 1) // 2),
    ("folio", "text", _TEXTS, "The string represents a line of type. Return it padded "
     "with dots on the ~ to at least 7 characters. Never truncate.",
     "left", lambda s: s.rjust(7, "."), "right", lambda s: s.ljust(7, ".")),
    ("piles", "sizes", _LISTS, "For a list of integers, combine neighbors in separate "
     "pairs at indices (0,1), (2,3), etc. Ignore an unmatched last item. Return a list "
     "of pair ~.", "sums", lambda a: [x + y for x, y in zip(a[::2], a[1::2])],
     "products", lambda a: [x * y for x, y in zip(a[::2], a[1::2])]),
    ("stamps", "n", _DIGITS, "Take the decimal representation of a nonnegative integer. "
     "Return the integer formed by ~. An empty result counts as zero.",
     "dropping the leftmost digit", lambda n: int(str(n)[1:] or "0"),
     "dropping the rightmost digit", lambda n: n // 10),
    ("feather", "s", ("", ".", "...", "..x", "ab.", ".a.", "...b.c..", " .a...", "a.b", ".. ."),
     "Strip consecutive periods from just the ~ of this string. Keep every other character "
     "including spaces. Return a string.", "beginning", lambda s: s.lstrip("."),
     "end", lambda s: s.rstrip(".")),
    ("highway", "miles", _NUMBERS, "A toll costs 3 coins plus 2 coins for each ~ block "
     "of 5 miles. The base fee always applies. Return the integer total for a nonnegative "
     "whole number of miles.", "completed", lambda n: 3 + 2 * (n // 5),
     "started (including partial)", lambda n: 3 + 2 * ((n + 4) // 5)),
    ("badge", "tags", _LISTS, "Keep integer tags occurring ~ in the entire list. "
     "Return every qualifying occurrence in input order as a list.", "exactly once",
     lambda a: [n for n in a if a.count(n) == 1], "at least twice",
     lambda a: [n for n in a if a.count(n) >= 2]),
    ("trails", "path", ("", "U", "D", "UD", "DU", "UUDDD", "DDD", "DUUUUD", "DDUD", "UUUDDDU"),
     "In a string path, U steps up one unit and D steps down one unit. Start at height 0. "
     "Return the largest distance ever reached ~ zero, including the start.",
     "above", lambda s: _balance(s, "U"), "below", lambda s: _balance(s, "D")),
    ("keycaps", "s", _TEXTS, "Return a copy of this ASCII string with each ~ letter "
     "duplicated next to itself. Leave all other characters alone.", "uppercase",
     lambda s: "".join(c * (1 + c.isupper()) for c in s), "lowercase",
     lambda s: "".join(c * (1 + c.islower()) for c in s)),
    ("periphery", "values", _LISTS, "Return ~ of the integer list as a new list in "
     "original order. The endpoints are the first and last positions, which count once if they coincide. "
     "Handle empty input with [].", "just the endpoints",
     lambda a: a[:1] + a[1:][-1:], "everything except the endpoints", lambda a: a[1:-1]),
    ("currency", "coins", (0, 1, 6, 7, 8, 14, 20, 21, 57, 140), "One token is worth 7 coins. Given a nonnegative "
     "integer number of coins, return the fewest extra coins needed to get a total ~ "
     "divisible by 7.", "strictly larger and", lambda n: 7 - n % 7,
     "at least as large and", lambda n: (-n) % 7),
    ("filing", "s", _LINES, "Extract the words from a string by splitting at whitespace. "
     "Sort the list by word length, ~ first, keeping ties in input order. Join with a "
     "single space and return the string.", "shortest", lambda s: " ".join(sorted(s.split(), key=len)),
     "longest", lambda s: " ".join(sorted(s.split(), key=len, reverse=True))),
    ("altitude", "data", _LISTS, "Compute the integer difference for each adjacent pair "
     "in the list. Use ~. Return the list of results in pair order.",
     "later minus earlier", lambda a: [y - x for x, y in zip(a, a[1:])],
     "earlier minus later", lambda a: [x - y for x, y in zip(a, a[1:])]),
    ("braces", "s", _TEXTS, "Wrap ~ in square brackets and return the resulting string. "
     "Preserve all input characters exactly.", "each character separately",
     lambda s: "".join("[" + c + "]" for c in s), "the entire string once",
     lambda s: "[" + s + "]"),
    ("signpost", "n", _SIGNED, "Given an integer n on the number line, return the distance "
     "from n to ~. Return a nonnegative integer.", "3", lambda n: abs(n - 3),
     "minus 3", lambda n: abs(n + 3)),
    ("seating", "row", _LISTS, "Reorder a list of integers by taking all elements at ~ "
     "indices first, then all remaining elements. Start indices at zero. Keep the original "
     "order within each group and return the list.", "even", lambda a: a[::2] + a[1::2],
     "odd", lambda a: a[1::2] + a[::2]),
    ("markers", "s", ("", ",", "a", "ab,c", ",a,", ",,x", "x,,", " ,r,,q", "a,b,c", "a,,,b,c,"),
     "Split the string at commas. Count the ~ fields and return that integer. "
     "A space is content. Even an empty string contains one field.",
     "empty", lambda s: s.split(",").count(""),
     "nonempty", lambda s: sum(bool(t) for t in s.split(","))),
    ("cobble", "n", _NUMBERS, "Make a staircase of n levels, n a nonnegative integer. "
     "Level one uses ~ and each further level uses two more blocks than the last. "
     "Return the total block count.", "one block", lambda n: n * n,
     "two blocks", lambda n: n * (n + 1)),
    ("painted", "s", _TEXTS, "In an ASCII string replace every ~ with an underscore. "
     "Return all other characters unchanged in the same string.", "whitespace character",
     lambda s: "".join("_" if c.isspace() else c for c in s), "nonletter",
     lambda s: "".join("_" if not c.isalpha() else c for c in s)),
    ("split_bill", "n", _NUMBERS, "Divide n coins among four people in order, giving "
     "one coin at a time around the circle. n is a nonnegative integer. Return the "
     "integer share of the ~ person.", "first", lambda n: (n + 3) // 4,
     "fourth", lambda n: n // 4),
    ("buffer", "xs", _LISTS, "Pad the integer list with zeros on the ~ until the length "
     "is divisible by 4. Use the fewest zeros possible and return the new list.",
     "right", lambda a: a + [0] * (-len(a) % 4),
     "left", lambda a: [0] * (-len(a) % 4) + a),
    ("fingerprint", "s", _TEXTS, "Return the list of character codes using ord for "
     "the input string, ordered from ~. Include spaces and punctuation.",
     "left to right", lambda s: list(map(ord, s)), "right to left",
     lambda s: list(map(ord, reversed(s)))),
    ("coupon", "n", _SIGNED, "Treat integer n as an account balance. Return the new integer "
     "balance after a ~ of 3 units, even if it goes negative.", "debit", lambda n: n - 3,
     "credit", lambda n: n + 3),
    ("pivoted", "row", _LISTS, "Return a list formed by moving the ~ item of this "
     "integer list to the opposite end. Keep the rest in order. Empty input stays empty.",
     "front", lambda a: a[1:] + a[:1], "back", lambda a: a[-1:] + a[:-1]),
    ("tint", "s", _LINES, "The input is text. Separate words at whitespace. Return the "
     "~ word with at least two characters. Preserve its spelling. Return the empty string "
     "if no such word exists.", "first", lambda s: next((w for w in s.split() if len(w) >= 2), ""),
     "last", lambda s: next((w for w in reversed(s.split()) if len(w) >= 2), "")),
    ("orbit", "n", _DIGITS, "Return the decimal digits of this nonnegative integer as a "
     "list of integers, sorted from ~. Preserve repeats. Zero has one digit.",
     "low to high", lambda n: sorted(map(int, str(n))),
     "high to low", lambda n: sorted(map(int, str(n)), reverse=True)),
    ("nearby", "values", _LISTS, "Map each integer in the list to its distance from the "
     "list's ~ value. Return the list of distances in input order, or [] on empty input.",
     "minimum", lambda a: [n - min(a) for n in a],
     "maximum", lambda a: [max(a) - n for n in a]),
    ("catalog", "s", _TEXTS, "Collect the distinct characters of a string, counting spaces "
     "and treating case as significant. Return them as one string in ~ Python sort order.",
     "ascending", lambda s: "".join(sorted(set(s))),
     "descending", lambda s: "".join(sorted(set(s), reverse=True))),
    ("windfall", "vals", _LISTS, "An integer list gives changes in wealth. Select all "
     "changes that represent ~. Return their combined magnitude as a nonnegative integer, "
     "zero if none.", "gains", lambda a: sum(n for n in a if n > 0),
     "losses", lambda a: -sum(n for n in a if n < 0)),
    ("stitch", "s", _LINES, "Split text into whitespace-delimited words. Join them with "
     "the literal string ~ and return that one string, with no outer separator.",
     "++ (two plus signs)", lambda s: "++".join(s.split()),
     "/. (slash then dot)", lambda s: "/.".join(s.split())),
    ("distance_to", "x", _SIGNED, "An integer coordinate x lies on an infinite line. "
     "Reflect it across ~ and return the integer coordinate of its image.",
     "the point 5", lambda n: 10 - n, "the origin", lambda n: -n),
    ("zebra", "xs", _LISTS, "For each integer in the list compute the value ~ its "
     "zero-based index. Return the resulting list in order.", "minus",
     lambda a: [n - i for i, n in enumerate(a)], "plus", lambda a: [n + i for i, n in enumerate(a)]),
    ("linker", "text", ("", "_", "__", "a_b", "a__b", "_a__", "__a_", "a_b_c", "x_y_y_", "_b_a"),
     "Find the ~ underscore in the text and return its immediate left neighbor as a "
     "one-character string. If it or its neighbor is absent, return the empty string.",
     "first", lambda s: s[s.find("_") - 1] if s.find("_") > 0 else "",
     "last", lambda s: s[s.rfind("_") - 1] if s.rfind("_") > 0 else ""),
    ("prism", "n", _NUMBERS, "A solid rectangular prism has whole side lengths n, 2 and "
     "3. For nonnegative n, return its integer ~ by the usual formula, even at zero.",
     "volume", lambda n: n * 6, "total surface area", lambda n: 10 * n + 12),
    ("splitter", "s", _TEXTS, "Return a list of integer character offsets in an ASCII "
     "string where the character ~. Start at 0, scan from left to right.",
     "is a letter", lambda s: [i for i, c in enumerate(s) if c.isalpha()],
     "is not a letter", lambda s: [i for i, c in enumerate(s) if not c.isalpha()]),
    ("quartet", "data", _LISTS, "For every complete sliding window of three integers "
     "in the list, report its ~ as a list in start order. Slide by one, allowing overlaps.",
     "sum", lambda a: [sum(a[i:i+3]) for i in range(len(a)-2)],
     "maximum", lambda a: [max(a[i:i+3]) for i in range(len(a)-2)]),
    ("stacked", "s", ("", " a", "x Y", "a a", "a A", "Red rEd red", "Z z.",
                      "a\nA b B", "we We WE!", "GO go GO go"), "Return the count of distinct words in this string ~. "
     "Word boundaries are whitespace. Keep punctuation as part of each word.",
     "ignoring ASCII case", lambda s: len(set(s.lower().split())),
     "respecting case", lambda s: len(set(s.split()))),
    ("march", "n", _NUMBERS, "For nonnegative integer n return a list of all positive "
     "multiples of 3 up to and including n in ~ order.", "decreasing",
     lambda n: list(range(3, n + 1, 3))[::-1], "increasing", lambda n: list(range(3, n + 1, 3))),
    ("shavings", "values", _LISTS, "Return the integer list sorted by absolute value, "
     "~ first. Preserve input order for equal magnitudes.", "smallest",
     lambda a: sorted(a, key=abs), "largest", lambda a: sorted(a, key=abs, reverse=True)),
    ("badge_text", "s", _TEXTS, "Replace every occurrence of the ~ character of the string "
     "with a star (*). Match case exactly. Return a string. Leave empty input empty.",
     "first", lambda s: s.replace(s[0], "*") if s else "",
     "last", lambda s: s.replace(s[-1], "*") if s else ""),
    ("lanes", "n", _NUMBERS, "A bus has 8 seats per row. For a nonnegative zero-based "
     "seat number n, return its ~ as a zero-based integer. Seats run left to right row by row.",
     "row", lambda n: n // 8, "column", lambda n: n % 8),
    ("gaps", "xs", _LISTS, "Sort the integers, preserving duplicates. Find every gap "
     "between neighboring sorted values by subtracting the smaller from the larger. "
     "Return the ~ gap as an integer, or zero for fewer than two values.",
     "smallest", lambda a: min((b-x for x, b in zip(sorted(a), sorted(a)[1:])), default=0),
     "largest", lambda a: max((b-x for x, b in zip(sorted(a), sorted(a)[1:])), default=0)),
    ("spokes", "s", _TEXTS, "Return the input string with ~ inserted between adjacent "
     "characters. Add nothing at either end.", "one dash", lambda s: "-".join(s),
     "two dots", lambda s: "..".join(s)),
    ("scorecard", "points", _LISTS, "Drop one occurrence of the ~ score from a list "
     "of integer points, then return the sum left over. Return zero on empty input.",
     "highest", lambda a: sum(a) - max(a, default=0),
     "lowest", lambda a: sum(a) - min(a, default=0)),
)


def cases():
    """Return instruction pairs followed by pure Python pairs. Do not expose probes."""
    rows = []
    for pair, form, template, a, first, b, second in _INSTRUCTIONS:
        for edit, expected in ((a, first), (b, second)):
            rows.append(dict(suite="instruction", pair=pair, family=pair, form=form,
                             prompt=template.replace("~", edit), expected=deepcopy(expected)))
    for name, param, probes, template, a, first, b, second in _PROGRAMS:
        for edit, result in ((a, first), (b, second)):
            prompt = (f"Supply only one Python function with signature def {name}({param}): "
                      + template.replace("~", edit))
            rows.append(dict(suite="implementation", pair=name, family=name, name=name,
                             param=param, prompt=prompt, inputs=deepcopy(list(probes)),
                             expected=[result(value) for value in probes]))
    for i, row in enumerate(rows, 1):
        row["id"] = f'u26-{row["suite"]}-{i:03d}'
    return rows
