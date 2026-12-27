"""Handwritten paired reading assessment. Brackets mark the four candidate mentions."""

import re


def pairs():
    """Return paired items in mention order, with all annotation removed."""
    items = []

    def add(marked, question, answer, alternative, followup=None):
        choices = tuple(re.findall(r"\[([A-Za-z]+)\]", marked))
        passage = marked.replace("[", "").replace("]", "")
        if followup is None:
            # Swap the two roles simultaneously without introducing a placeholder.
            switch = {answer: alternative, alternative: answer}
            other = re.sub(r"\[([A-Za-z]+)\]", lambda m: switch.get(m[1], m[1]), marked)
        else:
            other = passage
        items.append((skill, passage, question, answer, other, followup or question, alternative, choices))

    skill = "literal"
    add(
        "The bike shop keeps its [helmets] by the register and its [gloves] on a pegboard "
        "behind the door. A handwritten sign asks customers to leave the [pumps] and "
        "[locks] in their original packaging.",
        "Which items are kept by the register?", "helmets",
        "gloves", "Which items hang on the pegboard?",
    )
    add(
        "At the open mic, [Wendy] brought a banjo and [Omar] read a poem about the night "
        "bus. The audience laughed when [Nina] imitated a parking meter. [Sam] sang "
        "a lullaby to close the show.",
        "Who imitated a parking meter?", "Nina",
        "Sam", "Who sang the closing lullaby?",
    )
    add(
        "A photo of [Lisbon] fills the cover of our travel journal. Inside are sketches "
        "of [Berlin] and a foldout map of [Vienna]. We saved the back page for a train "
        "ticket from [Prague].",
        "Which city did the train ticket come from?", "Prague",
        "Lisbon", "Which city appears in the cover photograph?",
    )
    add(
        "For the food drive we packed [rice] into paper sacks, poured [oil] into glass "
        "bottles and scooped [flour] into plastic tubs. A local beekeeper dropped off "
        "a carton of [honey] in small jars.",
        "What went into glass bottles?", "oil",
        "flour", "What did we put in plastic tubs?",
    )
    add(
        "The council voted to reopen the [pool] on weekends. Funding for the [rink] "
        "is still under discussion, but repairs to the [pier] have already begun. "
        "The [park] will stay open throughout the work.",
        "Which facility will reopen on weekends?", "pool",
        "pier", "Where have repairs already begun?",
    )
    add(
        "We spotted a [heron] near the reeds on our morning walk. A [gull] landed on "
        "the railing beside us, a [duck] paddled under the bridge and a [crow] pecked "
        "at a discarded sandwich.",
        "Which bird landed on the railing?", "gull",
        "crow", "Which bird pecked at a sandwich?",
    )
    add(
        "Our school radio station has a new schedule. On [Monday] we play jazz. "
        "Student interviews air on [Tuesday] and the science quiz runs on [Thursday]. "
        "We take requests all afternoon on [Friday].",
        "On which day does the science quiz air?", "Thursday",
        "Tuesday", "Which day features student interviews?",
    )
    add(
        "A narrow strip of [green] runs along the hem of the costume. The sleeves are "
        "[blue] with a [gold] band around each wrist. Only the collar is made of "
        "[red] velvet.",
        "What color is the velvet collar?", "red",
        "green", "What color is the strip along the hem?",
    )
    add(
        "While [Felix] adjusted the lights, [Anita] held a white sheet against the "
        "wall. The director asked [Cole] to check the sound and [Priya] to move "
        "the camera closer to the actors.",
        "Who was asked to move the camera?", "Priya", "Felix",
    )
    add(
        "There are spare keys to the [garage] in the kitchen and to the [shed] in the "
        "hallway. I keep the key to the [attic] in my wallet and the one for the "
        "[cellar] on a hook by the stairs.",
        "What does the key in the wallet unlock?", "attic", "cellar",
    )
    add(
        "The market stall sold out of [pears] by noon. We still had plenty of [plums] "
        "in the shade and some [apples] in a basket. A customer returned for another "
        "bag of [peaches].",
        "Which fruit sold out by noon?", "pears", "apples",
    )
    add(
        "The express bus serves [Riverside] and [Hillcrest] every half hour. It stops "
        "at [Fairview] only on request and skips [Oakdale] altogether while crews "
        "replace the water main along the highway.",
        "Which neighborhood does the bus skip during the work?", "Oakdale", "Fairview",
    )
    add(
        "Of the four workshops at the arts center, [pottery] includes a free lunch. "
        "The fee for [weaving] covers materials only. Both [drawing] and [painting] "
        "are open to visitors without a reservation.",
        "Which workshop includes lunch?", "pottery", "weaving",
    )
    add(
        "From my seat in the orchestra I could see a [violin] on a chair, a [flute] "
        "in an open case and a [trumpet] on a stand. Someone had left a [drum] "
        "beside the exit.",
        "Which instrument was in an open case?", "flute", "drum",
    )
    add(
        "The ferry crew will accept [cash] at the gate and [cards] at the ticket "
        "office. To pay with [vouchers], visit the information desk. The company "
        "stopped accepting [checks] last spring.",
        "Which form of payment requires a visit to the information desk?", "vouchers", "cash",
    )

    skill = "temporal"
    add(
        "We ended our day at the [aquarium]. The morning had begun at the [castle], "
        "followed by a long walk to the [market]. After that we squeezed in a quick "
        "visit to the [museum] before our final stop.",
        "Which place was the second stop of the day?", "market",
        "museum", "Which place did the group visit just before its final stop?",
    )
    add(
        "At rehearsal, [Maya] tried the solo just before the lunch break. [Jules] "
        "went first after lunch and [Grace] went next. The only other singer, [Hugo], "
        "had finished his turn before anyone else arrived.",
        "Who tried the solo first that day?", "Hugo",
        "Jules", "Who went immediately after the break?",
    )
    add(
        "The outdoor cinema opened with a [comedy]. A [western] followed the short "
        "intermission. Just before the intermission we saw a [cartoon], and the "
        "evening ended with a [thriller] filmed in our town.",
        "What kind of film played right after the intermission?", "western",
        "thriller", "What kind of film closed the evening?",
    )
    add(
        "The bakery makes [rolls] as soon as the ovens heat up. Its [pies] go in last. "
        "Between those batches, the staff bake [muffins] and then [cookies], letting "
        "each batch finish before starting another.",
        "What comes out of the ovens first?", "rolls",
        "muffins", "What comes out of the ovens second?",
    )
    add(
        "I had already tried [surfing] by the time I took up [climbing]. Only after "
        "those two adventures did I try [sailing]. My very first adventure sport, "
        "back in high school, was [skiing].",
        "Which sport did the writer try third?", "climbing",
        "skiing", "Which sport did the writer try earliest?",
    )
    add(
        "We finished the relay with [Tess] running the anchor leg. Earlier, [Noah] had "
        "received the baton from [Liv], who ran the opening leg. [Ben] covered the "
        "stretch between the second runner and the anchor.",
        "Who started the race for the team?", "Liv",
        "Noah", "Who ran the second leg?",
    )
    add(
        "The volunteers set up [tables] before unloading the [chairs]. Once both jobs "
        "were done they unpacked the [plates]. They had put up the [tents] at dawn, "
        "before bringing any furniture onto the lawn.",
        "What went up before any furniture arrived?", "tents",
        "tables", "Which pieces of furniture did the volunteers set up first?",
    )
    add(
        "Our first batch of postcards came from [Peru]. One from [Chile] had already "
        "arrived a week earlier, all by itself. A card from [Brazil] turned up the "
        "following month, then one from [Mexico].",
        "Where did the earliest postcard come from?", "Chile", "Peru",
    )
    add(
        "The concert ended with [Rosa] on stage. [Theo] played just before the break "
        "and [Iris] played just after it. The opening set belonged to [Dylan], who "
        "was performing in public for the first time.",
        "Who performed before all the other musicians?", "Dylan", "Theo",
    )
    add(
        "By the time we reached the [harbor], the sun was setting. We had left the "
        "[campsite] at noon and passed the [windmill] shortly afterward. We stopped at the "
        "[lighthouse] next, then headed straight to the waterfront.",
        "Which landmark did the travelers pass shortly after noon?", "windmill", "lighthouse",
    )
    add(
        "I took the [tram] to Central Square straight after crossing the bay by "
        "[ferry]. At the square I boarded a [bus] to my hotel. I rented a [bike] "
        "at the hotel the next morning to explore the coast.",
        "Which form of transport did the traveler take immediately after crossing the bay?", "tram", "bus",
    )
    add(
        "A local paper published a [review] the day after the premiere. The studio had "
        "posted its [trailer] in March, its [poster] in May and its [interview] in April, "
        "all before the film came out.",
        "What did the studio release between its March and May announcements?", "interview", "poster",
    )
    add(
        "On [Sunday] the grounds crew finish work at six in the evening. On [Friday] their shift "
        "ends at noon. On [Saturday] they finish at two in the afternoon. On "
        "[Thursday] they clock out at ten in the morning.",
        "Which day has the latest finishing time?", "Sunday", "Friday",
    )
    add(
        "After my final lesson in [French], I enrolled in [Arabic]. I later studied "
        "[Polish] at night school. A summer course in [Spanish] filled the gap between "
        "my second language course and night school.",
        "Which language was the subject of the second course?", "Arabic", "Spanish",
    )
    add(
        "The crew laid the [flooring] once the [wiring] was complete. They finished "
        "the [plumbing] after both of those jobs. The last task of the renovation "
        "was the [painting], which took all weekend.",
        "Which job did the crew finish just before the final task?", "plumbing", "flooring",
    )

    skill = "relation"
    add(
        "Each camper brought one snack to the lookout. [Elsa] shared her crackers "
        "with the group. [Ravi] packed grapes, [Jo] brought nuts and [Kim] carried "
        "bread. The crackers came in a tin and the grapes in a paper bag.",
        "Whose snack came in a tin?", "Elsa",
        "Ravi", "Who brought the snack in a paper bag?",
    )
    add(
        "On the trail map, [Elm] leads to the pond and [Birch] climbs toward the "
        "tower. [Pine] ends at the quarry. [Cedar] runs to the orchard. The ranger "
        "marked the quarry with a star and the orchard with a circle.",
        "Which trail ends at the star?", "Pine",
        "Cedar", "Which trail leads to the circle?",
    )
    add(
        "The captain of the [Lions] is a baker. A mechanic leads the [Tigers] and "
        "a pilot leads the [Bears]. The [Wolves] chose a teacher as captain. The "
        "teacher wore purple and the baker wore orange.",
        "Which team had a captain in purple?", "Wolves",
        "Lions", "Which team had a captain in orange?",
    )
    add(
        "The [van] was parked beside the fountain, the [taxi] beside the bank and "
        "the [truck] beside the hotel. A [scooter] stood outside the theater. The "
        "bank faces the library and the hotel faces the station.",
        "Which vehicle was parked at the building facing the library?", "taxi",
        "truck", "Which vehicle stood by the building facing the station?",
    )
    add(
        "Mum gave a scarf to [Eve] and a cap to [Tom]. [Asha] received a coat and "
        "[Ray] got a belt. The coat and scarf had matching stripes, but only the "
        "coat had pockets.",
        "Who received the striped gift without pockets?", "Eve",
        "Asha", "Who got the striped gift with pockets?",
    )
    add(
        "The school assigned [Rowan] to the kitchen, [Lee] to the garden, [Alma] "
        "to the library and [Owen] to the gym. The garden is behind the music "
        "room, while the gym shares a wall with the cafeteria.",
        "Who works behind the music room?", "Lee",
        "Owen", "Who works in the room adjoining the cafeteria?",
    )
    add(
        "The [soup] comes with a roll, the [pasta] with a salad and the [curry] with "
        "rice. We serve the [stew] with potatoes. The salad comes in a wooden bowl "
        "and the rice in a metal dish.",
        "Which main course comes with a side served in metal?", "curry",
        "pasta", "Which main course comes with a side served in wood?",
    )
    add(
        "The gallery paired [London] with a portrait and [Dublin] with a seascape. "
        "A landscape represents [Paris] and a still life represents [Rome]. The "
        "portrait hangs upstairs and the still life is in the lobby.",
        "Which city is represented in the lobby?", "Rome",
        "London", "Which city is represented upstairs?",
    )
    add(
        "My cousin [Lily] adopted a rabbit. [Amir] chose a kitten and [June] picked "
        "a puppy. [Scott] took home a parrot. The kitten sleeps in a laundry basket "
        "and the puppy sleeps under the desk.",
        "Whose pet sleeps in a laundry basket?", "Amir", "Lily",
    )
    add(
        "The pot of [mint] is on the porch. We grow [basil] by the sink and [dill] "
        "in the yard. The [sage] sits on the balcony. Only the pot on the balcony "
        "gets watered by a timer.",
        "Which herb gets water from the timer?", "sage", "basil",
    )
    add(
        "Our shuttle serves [Ashford] on the northern route and [Newport] on the "
        "southern one. The eastern route goes to [Milton] and the western one to "
        "[Dover]. Only the eastern route crosses the old stone bridge.",
        "Which destination requires crossing the old stone bridge?", "Milton", "Dover",
    )
    add(
        "Four friends sent postcards to their old teachers. [Joel] wrote to the "
        "geography teacher and [Lena] to the music teacher. [Mark] picked the "
        "art teacher and [Sara] the drama teacher. Only the geography teacher "
        "had moved to Madrid.",
        "Who sent a postcard to the teacher in Madrid?", "Joel", "Mark",
    )
    add(
        "We hung the [jacket] on a wooden hanger, the [shirt] on a silver one, "
        "the [skirt] on a plastic one and the [dress] on a velvet one. The wooden "
        "hanger was the only one with a price tag.",
        "Which garment was on the hanger with a price tag?", "jacket", "shirt",
    )
    add(
        "During the cooking contest, [Ruth] used the round pan, [Adam] the deep "
        "pot and [Zara] the flat tray. [Ivo] used the tall jug. The judges found "
        "a chip in the rim of the deep pot.",
        "Who used the vessel with the damaged rim?", "Adam", "Zara",
    )
    add(
        "The airport bookshop keeps [novels] on the top shelf. There are [maps] "
        "on the bottom shelf and [guides] on the middle shelf. The [comics] sit by "
        "the till. Only the middle shelf has a reading light.",
        "Which items are on the shelf with a reading light?", "guides", "novels",
    )

    skill = "inference"
    add(
        "At the hostel, [Beth] needs to be at the airport before sunrise. [Andre] "
        "wants to stay in bed until noon. [Kate] has a lunch reservation and [Phil] "
        "plans to attend an evening concert.",
        "Who has the strongest reason to set an alarm for the middle of the night?", "Beth",
        "Andre", "Who would most likely object to a morning wake-up call?",
    )
    add(
        "One pocket of my pack holds a [compass]. Another holds a [whistle]. "
        "There is a [towel] near the top and a [flashlight] under my spare clothes. "
        "The trail goes through a dark tunnel beyond the last signpost.",
        "What could help me see the tunnel floor?", "flashlight",
        "compass", "What could tell me which way is north?",
    )
    add(
        "At the beach [Rob] put on headphones. [Ella] spread sunscreen on her "
        "shoulders. [Jack] fastened a life jacket and [Meg] opened a paperback. "
        "A group of friends waved from a boat tied to the dock.",
        "Who took a precaution against sunburn?", "Ella",
        "Jack", "Who dressed to stay afloat in the water?",
    )
    add(
        "The hotel offers a [suite] with two separate bedrooms, a [studio] with a "
        "single bed, a [cottage] with a private fenced yard and a [loft] reached "
        "by a ladder. All four cost the same this weekend.",
        "Which option would let two guests sleep in separate rooms?", "suite",
        "cottage", "Which option would best suit a guest who wants an enclosed outdoor space?",
    )
    add(
        "The museum gives each visitor a [map], a [pencil], a souvenir [badge] and a "
        "[ticket]. At the entrance a guard scans the barcode on the proof of "
        "admission. Children can sketch the exhibits on scrap paper.",
        "What could a child use to draw a statue?", "pencil",
        "ticket", "Which item would the guard most likely scan?",
    )
    add(
        "We left a [cushion] on the bench, a [bucket] beside the well, a [ladder] "
        "against the wall and a [rake] under the tree. The apples on the highest "
        "branches were far beyond our reach.",
        "Which item would let us climb up to the fruit?", "ladder",
        "bucket", "Which item could hold water drawn from the well?",
    )
    add(
        "At the station [Nora] carried a violin case, [Chris] wore muddy football "
        "boots and [Bea] held a bunch of flowers. [Gus] had a suitcase with an "
        "airline tag and a boarding pass in his hand.",
        "Who had the clearest sign of a flight reservation?", "Gus",
        "Nora", "Who was most likely carrying a musical instrument?",
    )
    add(
        "Our neighbors are packing for different trips. [Robin] has a beach umbrella, "
        "[Dana] has thick mittens and snow goggles, [Jesse] has a fishing rod "
        "and [Morgan] has a lightweight suit for a business conference.",
        "Who seems best prepared for a day on the ski slopes?", "Dana", "Robin",
    )
    add(
        "The community center offers four spaces for rent. The [hall] has a stage, "
        "the [study] has a small desk and the [studio] has mirrors. The [lounge] "
        "has a piano and a full set of sheet music.",
        "Which space already has an instrument for a keyboard recital?", "lounge", "study",
    )
    add(
        "The lost property desk had several callers. [Casey] described a canvas "
        "bag. [Alex] was looking for a camera. [Jamie] could no longer open the "
        "front door at home. [Taylor] was missing a pair of sunglasses.",
        "Who most likely lost a house key?", "Jamie", "Taylor",
    )
    add(
        "Four volunteers offered to help at the festival. [Mira] speaks both of "
        "the visiting groups' languages. [Jake] can repair bicycles. [Anna] plays "
        "the piano and [Max] knows how to build a stage.",
        "Who is best qualified to interpret a conversation between the visitors?", "Mira", "Anna",
    )
    add(
        "At the cafe the [sandwich] comes wrapped in paper and the [burger] comes "
        "in a small box. The [pasta] is served with a fork and the [rice] comes "
        "in a wide bowl with a spoon.",
        "Which order comes with a utensil suited to scooping up liquid?", "rice", "pasta",
    )
    add(
        "In the workshop [Quinn] wore ear protectors and carried an electric saw. "
        "[Drew] spread newspapers out and opened a tin of blue paint. [Pat] "
        "sorted screws into boxes while [Blair] swept the floor.",
        "Who was most likely about to cut a plank?", "Quinn", "Drew",
    )
    add(
        "The exhibition features a [portrait] behind glass, a [sculpture] in the "
        "open courtyard, a [mural] in the entrance hall and a [fountain] in the "
        "covered garden. The weather forecast calls for heavy rain.",
        "Which exhibit is most exposed to the approaching storm?", "sculpture", "fountain",
    )
    add(
        "At the neighborhood fair, [Ali] had a camera ready. [Jean] was tuning "
        "a guitar. [Terry] had a stack of paper cups and a large jug of lemonade. "
        "[Cleo] sat behind a table covered with handmade jewelry.",
        "Who was most likely preparing to serve drinks?", "Terry", "Ali",
    )
    return items
