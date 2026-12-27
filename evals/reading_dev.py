"""Handwritten contrast pairs for reading development."""


def pairs():
    """Return two readings and their shared answer choices for each contrast."""
    items = []

    def ask_twice(skill, passage, q1, a1, q2, a2, choices):
        items.append((skill, passage, q1, a1, passage, q2, a2, choices))

    def change_facts(skill, question, p1, a1, p2, a2, choices):
        items.append((skill, p1, question, a1, p2, question, a2, choices))

    ask_twice(
        "literal",
        "At the repair cafe, Theo took in the broken lamps. June tested the plugs "
        "at a bench near the door. A visitor asked Priya for a receipt while "
        "Oscar was putting away the spare bulbs.",
        "Who tested the plugs?", "June",
        "Who did a visitor ask for a receipt?", "Priya",
        ("Priya", "Oscar", "June", "Theo"),
    )
    ask_twice(
        "literal",
        "The picnic basket held pears wrapped in newspaper and peaches in a paper "
        "bag. We left the grapes in the fridge for later. I carried the plums "
        "in my coat pockets so they would survive the bike ride.",
        "Which fruit did I carry in my pockets?", "plums",
        "Which fruit was wrapped in newspaper?", "pears",
        ("peaches", "plums", "pears", "grapes"),
    )
    ask_twice(
        "literal",
        "The council has picked Milton for its summer film festival. Both Ashford "
        "and Dale will host concerts in the park this year, and a street fair "
        "is coming back to Harrow after a long break.",
        "Which town will host the film festival?", "Milton",
        "Where is the street fair returning?", "Harrow",
        ("Dale", "Ashford", "Harrow", "Milton"),
    )
    ask_twice(
        "literal",
        "A note on the studio door says the sink is reserved for washing brushes. "
        "Please put any damp cloths in the bucket by the stairs and leave used "
        "aprons on the hooks. Clean towels are in the drawer.",
        "What should go on the hooks?", "aprons",
        "What belongs in the bucket by the stairs?", "cloths",
        ("aprons", "brushes", "towels", "cloths"),
    )
    ask_twice(
        "literal",
        "I almost bought the blue suitcase. The green one had better wheels, "
        "but the yellow one was on sale. In the end I chose the red one "
        "because it had a pocket big enough for my sketchbook.",
        "What color was the suitcase I chose?", "red",
        "What color was the suitcase with better wheels?", "green",
        ("yellow", "green", "red", "blue"),
    )

    change_facts(
        "literal", "Who designed the cover of the neighborhood cookbook?",
        "The cover of our neighborhood cookbook was designed by Helen. Inside, "
        "you will find sketches by Amal and a short introduction by Beth. "
        "Victor collected all the recipes during the winter.",
        "Helen",
        "The cover of our neighborhood cookbook was designed by Beth. Inside, "
        "you will find sketches by Amal and a short introduction by Helen. "
        "Victor collected all the recipes during the winter.",
        "Beth",
        ("Victor", "Helen", "Amal", "Beth"),
    )
    change_facts(
        "literal", "Which class meets in the library?",
        "The school has moved poetry to the library and drawing to the study hall "
        "while the arts building gets a new roof. The painting class will stay in "
        "the cafeteria. For drama, head to the music room.",
        "poetry",
        "The school has moved drawing to the library and poetry to the study hall "
        "while the arts building gets a new roof. The painting class will stay in "
        "the cafeteria. For drama, head to the music room.",
        "drawing",
        ("drawing", "drama", "painting", "poetry"),
    )
    change_facts(
        "literal", "Where did the cat hide during the storm?",
        "We checked the attic and the basement before we heard a faint meow. "
        "The cat had hidden in the pantry during the storm, although she "
        "usually slept in the kitchen.",
        "pantry",
        "We checked the attic and the basement before we heard a faint meow. "
        "The cat had hidden in the kitchen during the storm, although she "
        "usually slept in the pantry.",
        "kitchen",
        ("attic", "basement", "kitchen", "pantry"),
    )
    change_facts(
        "literal", "Which instrument did the school borrow?",
        "Our music teacher found a trumpet in the cupboard and had the old "
        "flute repaired. A family donated a violin, but the school had to "
        "borrow a cello for the spring concert.",
        "cello",
        "Our music teacher found a trumpet in the cupboard and had the old "
        "flute repaired. A family donated a cello, but the school had to "
        "borrow a violin for the spring concert.",
        "violin",
        ("cello", "violin", "trumpet", "flute"),
    )
    change_facts(
        "literal", "Which day did we settle on for the inspection?",
        "Monday was my first choice for the apartment inspection. The landlord "
        "could offer Tuesday at lunchtime, though, and we finally settled on "
        "Friday after ruling out Thursday as well.",
        "Friday",
        "Monday was my first choice for the apartment inspection. The landlord "
        "could offer Friday at lunchtime, though, and we finally settled on "
        "Tuesday after ruling out Thursday as well.",
        "Tuesday",
        ("Friday", "Thursday", "Monday", "Tuesday"),
    )

    ask_twice(
        "temporal",
        "The line for the ferry was already forming when Leah arrived. She stood "
        "behind Arun and ahead of Will. Just before boarding began, Grace joined "
        "the back of the line behind everyone else.",
        "Who joined the line last?", "Grace",
        "Which of these passengers was closest to the front?", "Arun",
        ("Grace", "Will", "Arun", "Leah"),
    )
    ask_twice(
        "temporal",
        "We served soup after the salad at the club supper. Then we stopped "
        "for the speeches. The pasta came next, and there was a long pause "
        "while we waited for the pie to cool.",
        "Which dish came immediately before the speeches?", "soup",
        "What did we serve right after the speeches?", "pasta",
        ("salad", "soup", "pie", "pasta"),
    )
    ask_twice(
        "temporal",
        "Our coach pulled into a rest area at dusk. Earlier that afternoon "
        "we had stopped at Milton and then at Norton. From the rest area "
        "we drove straight to Benton before continuing on to Oakley.",
        "Which town was our last stop before dusk?", "Norton",
        "Which town did we visit first after leaving the rest area?", "Benton",
        ("Milton", "Benton", "Norton", "Oakley"),
    )
    ask_twice(
        "temporal",
        "Before taking up swimming, I spent a summer learning tennis. I gave "
        "up the pool when I discovered climbing. A few years into that hobby "
        "I finally tried rowing with a friend from work.",
        "Which sport did I try first?", "tennis",
        "Which sport did I take up second?", "swimming",
        ("swimming", "tennis", "climbing", "rowing"),
    )
    ask_twice(
        "temporal",
        "The stage lights went out halfway through the evening. Maya had already "
        "finished her set, and her opening act Felix had gone home. On came Rosa "
        "when the lights returned, followed by Ian to close the show.",
        "Who performed first after the lights came back?", "Rosa",
        "Whose set followed the opening act?", "Maya",
        ("Maya", "Rosa", "Ian", "Felix"),
    )

    change_facts(
        "temporal", "Whose parcel arrived immediately after mine?",
        "The driver dropped off a parcel for Mina and then one for Ben. Mine "
        "came next. By the time I opened it, the driver had served Tess "
        "and was heading to the last stop to see Luke.",
        "Tess",
        "The driver dropped off a parcel for Mina and then one for Ben. Mine "
        "came next. By the time I opened it, the driver had served Luke "
        "and was heading to the last stop to see Tess.",
        "Luke",
        ("Ben", "Luke", "Mina", "Tess"),
    )
    change_facts(
        "temporal", "Which task did we finish first?",
        "We had to finish the sanding before we could start painting. After the "
        "paint dried we tackled the tiling. All that was left for the weekend "
        "was the polishing, which we finished on Sunday.",
        "sanding",
        "We had to finish the tiling before we could start painting. After the "
        "paint dried we tackled the sanding. All that was left for the weekend "
        "was the polishing, which we finished on Sunday.",
        "tiling",
        ("sanding", "painting", "tiling", "polishing"),
    )
    change_facts(
        "temporal", "Which animal appeared in the last clip before dawn?",
        "The garden camera caught a fox at dawn and a squirrel at noon. "
        "I went back through the overnight recordings and saw a badger near "
        "midnight, then a rabbit in the final clip before dawn.",
        "rabbit",
        "The garden camera caught a fox at dawn and a squirrel at noon. "
        "I went back through the overnight recordings and saw a rabbit near "
        "midnight, then a badger in the final clip before dawn.",
        "badger",
        ("squirrel", "rabbit", "fox", "badger"),
    )
    change_facts(
        "temporal", "Whose interview was latest in the day?",
        "Jasper met the panel at noon. They had already seen Kim over breakfast "
        "and Adele just before lunch. The only interview they scheduled for "
        "the afternoon was with Malik.",
        "Malik",
        "Jasper met the panel at noon. They had already seen Kim over breakfast "
        "and Malik just before lunch. The only interview they scheduled for "
        "the afternoon was with Adele.",
        "Adele",
        ("Malik", "Kim", "Adele", "Jasper"),
    )
    change_facts(
        "temporal", "What did I pack just before the phone rang?",
        "I put everything in the trunk one item at a time. First went the "
        "tent, then the stove. The phone rang, and after the call I packed "
        "the blanket. I almost shut the lid "
        "without putting in the lantern.",
        "stove",
        "I put everything in the trunk one item at a time. First went the "
        "stove, then the tent. The phone rang, and after the call I packed "
        "the blanket. I almost shut the lid "
        "without putting in the lantern.",
        "tent",
        ("lantern", "blanket", "stove", "tent"),
    )

    ask_twice(
        "relation",
        "The striped scarf belongs to Nadia and the silk one to Ruth. Joel left "
        "his wool scarf, and Peter claimed the checkered one. The silk scarf "
        "was on the piano and the wool one under a chair.",
        "Whose scarf was under a chair?", "Joel",
        "Who owns the scarf found on the piano?", "Ruth",
        ("Joel", "Peter", "Ruth", "Nadia"),
    )
    ask_twice(
        "relation",
        "The oak door opens into the workshop. For the gallery use the glass door, "
        "and for the office the metal one. A curtain separates the lounge from "
        "the hall. We taped a map to the glass and a warning to the oak.",
        "Which room is behind the door with the warning?", "workshop",
        "Which room do you enter through the door with the map?", "gallery",
        ("office", "lounge", "gallery", "workshop"),
    )
    ask_twice(
        "relation",
        "My brother Hugo coaches the local team, and my sister Clara owns the "
        "corner shop. At our family picnic, my brother brought his daughter "
        "Zoe and my sister brought her son Matt.",
        "Who is the child of the shop owner?", "Matt",
        "Who is the child of the coach?", "Zoe",
        ("Hugo", "Matt", "Clara", "Zoe"),
    )
    ask_twice(
        "relation",
        "The book club meets at the bakery, unlike the gardening group, which "
        "meets at the museum. The chess players gather at the hotel and the "
        "choir at the chapel. Our baker sponsors the gardeners, and the local "
        "bank sponsors the singers.",
        "Where does the group sponsored by the bank meet?", "chapel",
        "Where does the group sponsored by the baker meet?", "museum",
        ("museum", "hotel", "chapel", "bakery"),
    )
    ask_twice(
        "relation",
        "Dinner orders came in on colored slips. A pink slip meant noodles, "
        "a white one meant rice and a green one meant potatoes. Anyone wanting "
        "bread picked a brown slip. The drummer handed me white and the pianist green.",
        "Which food did the drummer order?", "rice",
        "What did the pianist order?", "potatoes",
        ("rice", "potatoes", "bread", "noodles"),
    )

    change_facts(
        "relation", "Who will be working with the new volunteer?",
        "The new volunteer will spend the day with whoever runs the coat check. "
        "Nancy runs the coat check and Sam handles tickets. Out by the entrance, "
        "Patrick greets visitors while Rose hands out maps.",
        "Nancy",
        "The new volunteer will spend the day with whoever runs the coat check. "
        "Rose runs the coat check and Sam handles tickets. Out by the entrance, "
        "Patrick greets visitors while Nancy hands out maps.",
        "Rose",
        ("Sam", "Nancy", "Rose", "Patrick"),
    )
    change_facts(
        "relation", "Which street is home to the building with the clock?",
        "A clock hangs from the front of the old courthouse. On our walk down "
        "Elm Street we passed the theater. The courthouse stands on Pine Street, "
        "the market on Cedar Street and the mill on Willow Street.",
        "Pine",
        "A clock hangs from the front of the old courthouse. On our walk down "
        "Elm Street we passed the theater. The courthouse stands on Cedar Street, "
        "the market on Pine Street and the mill on Willow Street.",
        "Cedar",
        ("Willow", "Elm", "Pine", "Cedar"),
    )
    change_facts(
        "relation", "Who sat directly across from the person wearing glasses?",
        "At our square table, Louis sat across from Nina, who had the seat by "
        "the window. Farah sat opposite David. Only the guest by the window wore "
        "glasses and could read the tiny print on the menu.",
        "Louis",
        "At our square table, David sat across from Nina, who had the seat by "
        "the window. Farah sat opposite Louis. Only the guest by the window wore "
        "glasses and could read the tiny print on the menu.",
        "David",
        ("David", "Farah", "Louis", "Nina"),
    )
    change_facts(
        "relation", "Which town can I reach on the bus with the bike rack?",
        "Only the bus at the far end of the station has a bike rack. The "
        "departures board lists buses for Dover and Wells by the ticket office, "
        "Frome by the fountain and Ripon at the far end.",
        "Ripon",
        "Only the bus at the far end of the station has a bike rack. The "
        "departures board lists buses for Ripon and Wells by the ticket office, "
        "Frome by the fountain and Dover at the far end.",
        "Dover",
        ("Wells", "Ripon", "Dover", "Frome"),
    )
    change_facts(
        "relation", "What did I take home after the swap?",
        "I brought a kettle to the swap and my neighbor brought a mixer. "
        "We traded with each other, while a couple from town exchanged "
        "a toaster for a blender. Everyone took home their new appliance.",
        "mixer",
        "I brought a kettle to the swap and my neighbor brought a blender. "
        "We traded with each other, while a couple from town exchanged "
        "a toaster for a mixer. Everyone took home their new appliance.",
        "blender",
        ("blender", "kettle", "toaster", "mixer"),
    )

    ask_twice(
        "inference",
        "Four neighbors came to dinner, each in a different way. Mei took the "
        "bus and Tom drove. That left walking and cycling for Lila and her "
        "brother Ray, who has never ridden a bike.",
        "Who cycled to dinner?", "Lila",
        "Who came on foot?", "Ray",
        ("Ray", "Tom", "Lila", "Mei"),
    )
    ask_twice(
        "inference",
        "Our rental cabins stand in a row. From left to right they are Birch, "
        "Fern, Maple and Hazel. Only the middle two overlook the lake, and "
        "only the first two from the left welcome dogs.",
        "Which cabin welcomes dogs and overlooks the lake?", "Fern",
        "Which cabin has a lake view but excludes dogs?", "Maple",
        ("Fern", "Birch", "Hazel", "Maple"),
    )
    ask_twice(
        "inference",
        "I planted basil in a pot outside and mint by the back fence. A tray "
        "of thyme sat on my desk, while the parsley grew indoors by the stove. "
        "I brought every outdoor herb indoors for the frost except the one by the fence.",
        "Which herb did I bring inside?", "basil",
        "Which herb spent the frosty night outside?", "mint",
        ("parsley", "thyme", "mint", "basil"),
    )
    ask_twice(
        "inference",
        "Only paid members can vote at our meeting. Guests may watch if invited. "
        "Tariq paid his dues, but our other member Ella still owes hers. Of our "
        "guests, Janet has an invitation and Leo is still waiting for one.",
        "Who is eligible to vote?", "Tariq",
        "Which guest is allowed to watch?", "Janet",
        ("Tariq", "Leo", "Janet", "Ella"),
    )
    ask_twice(
        "inference",
        "We each picked a different dessert. The pie went to my mother and "
        "the pudding to my father. My sister and I chose between cake and "
        "sorbet. I wanted something frozen, so she took the slice.",
        "What did my sister choose?", "cake",
        "What was my dessert?", "sorbet",
        ("pudding", "sorbet", "pie", "cake"),
    )

    change_facts(
        "inference", "Who can take the early shift alone?",
        "To cover the early shift alone you need a key and must be free at "
        "sunrise. Of the key holders, Mary is free all day and Alex works "
        "elsewhere until noon. Philip and Diana have no keys.",
        "Mary",
        "To cover the early shift alone you need a key and must be free at "
        "sunrise. Of the key holders, Philip is free all day and Alex works "
        "elsewhere until noon. Mary and Diana have no keys.",
        "Philip",
        ("Mary", "Philip", "Diana", "Alex"),
    )
    change_facts(
        "inference", "Which delivery still needs a signature?",
        "Each delivery requires one signature. We had already signed for the "
        "chairs and the desks. Of the two unsigned receipts, the driver put the "
        "one for the shelves on top of the one for the lamps. I signed only the top sheet.",
        "lamps",
        "Each delivery requires one signature. We had already signed for the "
        "chairs and the desks. Of the two unsigned receipts, the driver put the "
        "one for the lamps on top of the one for the shelves. I signed only the top sheet.",
        "shelves",
        ("desks", "lamps", "chairs", "shelves"),
    )
    change_facts(
        "inference", "Who will miss the outing because of the new date?",
        "The all-day outing moved from Saturday to Sunday. Pat and Bonnie could attend "
        "on either day. Glen works every Sunday but has Saturdays off, while "
        "Alice is free on Sundays and works every Saturday.",
        "Glen",
        "The all-day outing moved from Saturday to Sunday. Pat and Bonnie could attend "
        "on either day. Alice works every Sunday but has Saturdays off, while "
        "Glen is free on Sundays and works every Saturday.",
        "Alice",
        ("Bonnie", "Alice", "Pat", "Glen"),
    )
    change_facts(
        "inference", "Which item should still be dry?",
        "Rain soaked everything left on the line. The wind had blown the "
        "shirt onto the wet grass. The skirt and sweater were still hanging up, "
        "but I had already put the scarf in a dry cupboard.",
        "scarf",
        "Rain soaked everything left on the line. The wind had blown the "
        "scarf onto the wet grass. The skirt and sweater were still hanging up, "
        "but I had already put the shirt in a dry cupboard.",
        "shirt",
        ("sweater", "skirt", "shirt", "scarf"),
    )
    change_facts(
        "inference", "Where will the awards ceremony take place?",
        "If it rains, the awards will move from the lawn to the hall. The "
        "courtyard is for photos and the terrace for refreshments. It started "
        "raining at breakfast and has poured ever since.",
        "hall",
        "If it rains, the awards will move from the lawn to the terrace. The "
        "courtyard is for photos and the hall for refreshments. It started "
        "raining at breakfast and has poured ever since.",
        "terrace",
        ("hall", "lawn", "terrace", "courtyard"),
    )
    return items
