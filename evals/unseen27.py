"""Paired reading probes for Axiom Nano 2.7. Keep out of development data."""

# Passage, first question and answer, second question and answer. All answers
# are fixed labels so scoring never depends on a calculator or a second model.
_MIXED = (
    (
        "The booth sold 36 maps on Saturday and 28 on Sunday. A local shop donated the table.",
        "How many maps did the booth sell on Sunday?", "28",
        "How many maps did the booth sell over the weekend?", "64",
    ),
    (
        "At dawn the north pond held 73 ducks. By noon 19 of them had flown away. No others arrived or left.",
        "How many ducks took flight?", "19",
        "How many ducks were on the pond at noon?", "54",
    ),
    (
        "Rita tied 7 identical bundles for the florist. Each one held 12 stems and had a blue ribbon.",
        "How many bundles did Rita tie?", "7",
        "How many stems went into those bundles altogether?", "84",
    ),
    (
        "The archive put 96 negatives into 8 sleeves, with the same number in each. It kept the 3 contact sheets in a drawer.",
        "How many negatives did the archive file?", "96",
        "How many negatives did a single sleeve hold?", "12",
    ),
    (
        "A ferry left the pier carrying 58 passengers. At Bell Bay, 14 got off and 9 boarded. The crew stayed on board.",
        "How many passengers boarded at Bell Bay?", "9",
        "What was the passenger count leaving Bell Bay?", "53",
    ),
    (
        "Jo ordered 5 trays of 16 rolls apiece. The baker added 6 loose rolls as a gift and charged for 2 bags.",
        "How many rolls were on each tray in this order?", "16",
        "Including the gift, how many rolls did the baker send Jo?", "86",
    ),
    (
        "The workshop had 90 blank badges. It set aside 18 for guests, then split the rest evenly among 6 teams.",
        "How many badges were reserved for guests?", "18",
        "What was each team's share of badges?", "12",
    ),
    (
        "For the first print run, 4 cartons each held 25 booklets. Of those booklets, 12 had smudges. A later run used thicker paper.",
        "What was the booklet count per carton in the first run?", "25",
        "How many booklets from that first run were free of smudges?", "88",
    ),
    (
        "Pax walked 3 laps of a 400 meter track, then took a 150 meter path home. The walk took 22 minutes.",
        "How long in meters was the path home?", "150",
        "How far did Pax walk in meters, from the start of the laps to home?", "1350",
    ),
    (
        "The club collected 27 tins from Elm Street and 33 from Pine Street. It packed all of them equally into 5 crates.",
        "How many tins did Pine Street contribute?", "33",
        "How many tins ended up in each crate?", "12",
    ),
    (
        "On the first night, 124 seats were occupied at the Rook. The following night, 98 were occupied. Capacity was 160.",
        "How many seats were occupied on opening night?", "124",
        "By how many seats did occupancy fall from the first night to the next?", "26",
    ),
    (
        "The dairy filled 9 coolers with 8 bottles each. It sent 20 bottles to the school and divided the remaining bottles equally between 4 cafes.",
        "How many bottles went to the school?", "20",
        "How many bottles did each cafe receive?", "13",
    ),
    (
        "Of the 60 meters of rope in the shed, 15 went to the dock. Lin cut all the rest into 5 equal pieces. She joined 2 of those pieces end to end without overlap.",
        "How many equal pieces did Lin cut?", "5",
        "In meters, how long was the joined length?", "18",
    ),
    (
        "A spring survey found 45 nests in bare trees and 26 in leafy ones. In autumn the combined count was 63.",
        "What was the combined autumn count?", "63",
        "How many more nests were counted in spring than in autumn?", "8",
    ),
    (
        "The blue shuttle runs 6 times daily. Its red counterpart runs 4 times daily. Both keep that schedule for all 7 days of the festival.",
        "How many daily runs does the red shuttle make?", "4",
        "How many runs do the two shuttles make in all during the festival?", "70",
    ),
    (
        "A gardener planted 48 bulbs in 6 equal rows by the wall. She put 11 more bulbs in a separate row by the gate.",
        "How many bulbs were planted by the wall?", "48",
        "How many more bulbs were in the gate row than in a single wall row?", "3",
    ),
    (
        "The kitchen received 36 white plates and 24 blue ones. After 4 chipped plates were discarded, the rest were stacked evenly on 7 shelves.",
        "How many plates were blue on arrival?", "24",
        "What was the final plate count on each shelf?", "8",
    ),
    (
        "At the market, Sam paid 3 dollars each for 4 jars of honey and 7 dollars for a loaf. The prices included tax. He handed over 50 dollars.",
        "How many dollars did Sam hand over?", "50",
        "What change was Sam owed, in dollars?", "31",
    ),
    (
        "A crane lifted a load weighing 215 kilograms. The empty pallet accounted for 35 kilograms of that weight. The rest came from the tiles.",
        "What did the empty pallet weigh in kilograms?", "35",
        "How much did the tiles alone weigh in kilograms?", "180",
    ),
    (
        "Mina made 84 copies of a flyer, split them evenly among 7 volunteers and took none herself. One volunteer handed out 3 of his copies.",
        "How many copies did Mina make at the start?", "84",
        "How many of his original copies did that volunteer still have?", "9",
    ),
    (
        "The mill ran for 32 minutes, paused for 8 minutes, then ran for 19 minutes. The evening shift started later.",
        "How many minutes did the pause last?", "8",
        "How many minutes was the mill actually running across the two runs?", "51",
    ),
    (
        "For a parade, 8 floats each used 14 paper stars. A separate arch used 18. The organizers had bought 150 stars in total.",
        "How many stars decorated the arch?", "18",
        "How many of the purchased stars went unused after decorating the floats and arch?", "20",
    ),
    (
        "A potter opened the kiln to find 62 cups. She packed 24 for an order, then sold 17 of the unpacked cups at a stall.",
        "How many cups did she pack for the order?", "24",
        "How many of those kiln cups were still unpacked and unsold?", "21",
    ),
    (
        "The trail guide lists 11 kilometers from Oak to Ridge and 7 from Ridge to Lake. Our group went from Oak to Lake via Ridge and returned by the same route.",
        "How many kilometers separate Ridge and Lake along the trail?", "7",
        "How long was our entire round trip in kilometers?", "36",
    ),
    (
        "The school has 3 music rooms. The choir rehearsed for 45 minutes on Monday and twice that long on Tuesday.",
        "How long was Monday's rehearsal in minutes?", "45",
        "How many minutes of rehearsal were there across both days?", "135",
    ),
    (
        "The repair shop started with 41 bikes awaiting service. Another 13 came in. The mechanics finished 6 bikes each day for 4 days, with no other changes.",
        "How many bikes came in after the initial count?", "13",
        "How many bikes were still waiting at the end of those days?", "30",
    ),
    (
        "Tess had 72 square tiles. She used equal numbers on 9 coasters, leaving none loose. She gave 3 of the finished coasters to a neighbor.",
        "How many coasters did Tess make?", "9",
        "How many tiles were on the coasters the neighbor received?", "24",
    ),
    (
        "A team recorded 28 moths at the old lamp and 4 times as many at the new one. The count took 15 minutes.",
        "What was the moth count at the old lamp?", "28",
        "How many more moths were recorded at the new lamp than at the old one?", "84",
    ),
    (
        "The pantry stored 132 cans. A delivery added 48. Staff divided the whole stock evenly among 9 cupboards and emptied 2 of those cupboards for a food drive.",
        "How many cans did the delivery add?", "48",
        "How many cans did staff take out for the drive?", "40",
    ),
    (
        "Niko set a goal of reading 200 pages. He read 37 pages before lunch and 46 after lunch, all distinct. The book has 310 pages.",
        "How many pages did he read before lunch?", "37",
        "How many more pages would bring him to his goal?", "117",
    ),
    (
        "When full, the old tank held 18 liters. A new tank holds 5 times that volume. The caretaker poured 26 liters into the empty new tank.",
        "What was the old tank's capacity in liters?", "18",
        "How many more liters would fill the new tank?", "64",
    ),
    (
        "A puzzle contest offered 96 points in equal amounts across 12 rounds. Mai earned full points in 9 rounds and zero in the others.",
        "How many rounds were on the schedule?", "12",
        "What was Mai's total score?", "72",
    ),
    (
        "A band booked a studio for 120 minutes. Setup took 15 minutes and packing up took 9. The musicians used all remaining time for 4 equally long takes.",
        "How many minutes went into setup?", "15",
        "What was the length of a single take in minutes?", "24",
    ),
    (
        "Each of 6 sample boxes held 4 red beads and 7 yellow beads. The display case next to them held 35 glass marbles.",
        "How many yellow beads were in a sample box?", "7",
        "How many beads were in all the sample boxes combined?", "66",
    ),
    (
        "Of 56 runners who registered, 8 stayed home. All the others competed in relay teams of 4. Every team had a different captain.",
        "What was the number of registered runners?", "56",
        "How many relay teams competed?", "12",
    ),
    (
        "The orchestra had 23 string players, 12 wind players and 4 percussionists, each counted only once. The conductor was separate.",
        "How many percussionists were there?", "4",
        "How many players were there across the three groups, excluding the conductor?", "39",
    ),
    (
        "A wall measures 9 meters across and 4 meters high. A single mural covers 21 square meters of the wall. The wall is rectangular.",
        "What is the mural's area in square meters?", "21",
        "How many square meters of the wall lie outside the mural?", "15",
    ),
    (
        "Luz prints labels in sheets of 15. She used 3 full sheets on jam jars and another 11 labels on pickles. A roll of twine cost 8 dollars.",
        "How many labels did Luz put on pickles?", "11",
        "How many labels did she use on jam and pickles together?", "56",
    ),
    (
        "Before the concert, a vendor filled 12 bins with 10 ice packs each. By the end, 38 packs had melted and all the others were still frozen.",
        "How many bins did the vendor fill?", "12",
        "How many ice packs were still frozen at the end?", "82",
    ),
    (
        "The hotel set out 75 towels for 5 floors, allotting the same number to each. Later the desk sent 8 extra towels to the top floor only.",
        "How many towels did the desk add later?", "8",
        "What was the top floor's total allotment after the addition?", "23",
    ),
    (
        "A baker's log shows 144 muffins cooled on racks. The staff put 6 muffins in each box, using the whole batch. A diner bought 10 of the boxes.",
        "How many muffins went into a box?", "6",
        "How many boxes from this batch were left after the diner's purchase?", "14",
    ),
    (
        "A crate of peaches weighed 31 kilograms including its wooden frame. The frame alone weighed 3 kilograms. Each of 5 identical loaded crates had the same breakdown.",
        "How heavy was a loaded crate in kilograms?", "31",
        "How many kilograms of fruit were in the five crates together?", "140",
    ),
    (
        "Ravi sorted 96 screws into 8 equal piles. He used 3 screws from every pile to attach brackets. The remaining screws stayed in their piles.",
        "How many screws did Ravi take from each pile?", "3",
        "How many screws remained in a single pile?", "9",
    ),
    (
        "A seamstress had 6 lengths of ribbon, each 80 centimeters long. She trimmed 5 centimeters off each length. She kept all the long pieces.",
        "In centimeters, how much did she trim from each length?", "5",
        "What was the combined length of the long pieces in centimeters after trimming?", "450",
    ),
    (
        "A council vote drew 106 ballots. Of these, 8 were blank. The others split evenly between the only two proposals, Grove and Mill.",
        "What was the blank ballot count?", "8",
        "How many votes did Grove receive?", "49",
    ),
    (
        "The clock shop had 18 brass clocks in its window. Inside, there were 6 fewer brass clocks than in the window and 14 wooden clocks.",
        "How many wooden clocks were inside?", "14",
        "How many clocks of both kinds were inside, excluding the window?", "26",
    ),
    (
        "At the youth center, 7 classes raised 45 dollars apiece for a trip. A donor added 85 dollars to the fund. The bus alone cost 260 dollars.",
        "How many dollars did the donor give?", "85",
        "How many dollars remained from those contributions after paying for the bus?", "140",
    ),
    (
        "A cold room had 16 trays of berries. Each tray held 9 punnets. The cook took 5 entire trays for dessert and left the rest untouched.",
        "How many full trays did the cook take?", "5",
        "How many punnets stayed in the cold room?", "99",
    ),
    (
        "The express train takes 42 minutes each way. The local takes 55 minutes each way. Ana rode the express out and the local back. Exactly 30 minutes elapsed between rides, all spent visiting.",
        "How many minutes did Ana spend visiting?", "30",
        "How many minutes passed from her outward departure until her return, including the visit?", "127",
    ),
    (
        "For each of 3 shows, the troupe reserved 12 seats for students and 8 for staff. The hall seats 90 per show. The two reserved groups never overlap.",
        "How many seats does the hall have?", "90",
        "Across all shows, how many seats in total were left unreserved?", "210",
    ),
    (
        "A display used 4 rows of 9 framed photos and a separate row of 7 sketches. The curator removed 5 of the photos for repairs.",
        "What was the number of sketches on display?", "7",
        "Counting photos and sketches together, how many pictures stayed on display?", "38",
    ),
    (
        "The library ordered 84 hardbacks and 36 paperbacks. They arrived in 10 boxes of equal book count. Staff opened 4 boxes for cataloging.",
        "How many of the books ordered were hardbacks?", "84",
        "How many books were in the boxes staff opened?", "48",
    ),
    (
        "A lab booked 8 hours on a machine. A power cut cost it 2 hours. The machine completed 13 scans per hour during the rest of the booking.",
        "How many hours did the power cut cost the lab?", "2",
        "How many scans did the machine complete during this booking?", "78",
    ),
    (
        "A scout troop brought 65 tent pegs. Each tent needed 8 pegs. After pitching 6 tents, the scouts gave 4 spare pegs to the next camp.",
        "How many pegs did the scouts bring?", "65",
        "How many unused pegs did the troop still have after the gift?", "13",
    ),
    (
        "In the first week, a newsletter gained 43 subscribers and lost 12. The next week it gained 29 and lost none. It started with 305 subscribers.",
        "How many subscribers joined in the second week?", "29",
        "What was the subscriber count at the end of the second week?", "365",
    ),
    (
        "The ferry fare is 8 dollars per adult and 5 per child. A group bought tickets for 4 adults and 6 children. No fees or discounts applied.",
        "What was the dollar fare for a child?", "5",
        "How many dollars did the group pay altogether?", "62",
    ),
    (
        "A spool contained 240 meters of wire. Dev used 55 meters for a fence and 65 for a trellis. He wound what remained evenly onto 3 reels.",
        "How many meters of wire went to the trellis?", "65",
        "How many meters of wire did Dev wind onto each reel?", "40",
    ),
    (
        "A paddler covered 9 kilometers per hour for 3 hours, rested on shore for 1 hour, then paddled another 14 kilometers before stopping.",
        "How many kilometers did the paddler cover after the rest?", "14",
        "What distance in kilometers did the paddler cover that day?", "41",
    ),
    (
        "The aquarium has 6 small tanks with 18 fish apiece and 2 large tanks with 35 fish apiece. A separate pool holds turtles.",
        "How many fish live in each large tank?", "35",
        "How many more fish live in the small tanks combined than in the large tanks combined?", "38",
    ),
    (
        "A calendar printer produced 360 copies. It set aside 24 proofs, then wrapped the rest in packs of 12. A shop took 9 of the packs.",
        "How many copies were kept as proofs?", "24",
        "How many wrapped packs remained with the printer after the shop took its order?", "19",
    ),
)

_LANGUAGE = (
    (
        "Travel alert. Trains for Northwick used to leave from Alder Gate. Until repairs finish they will start at Finch Square instead. The ticket desk stays at Alder Gate.",
        "Where should a passenger board for Northwick during repairs?", "Finch Square",
        "At which stop can a passenger still buy a ticket at the desk?", "Alder Gate",
    ),
    (
        "Mara handed the parcel to Ivo just before he boarded the coach. He slipped it under his seat and waved until the depot was out of sight.",
        "Who was carrying the parcel onto the coach?", "Ivo",
        "Which three words say where he put it?", "under his seat",
    ),
    (
        "Gallery label. Leena Moss carved Tidal Pool from a fallen elm. The bronze figures beside it belong to a later series by Nadir Lau.",
        "Who made the work in wood?", "Leena Moss",
        "In what year did the gallery acquire the bronze figures?", "unknown",
    ),
    (
        "Recipe note. Fold in the lemon zest after the batter thickens. Leave the toasted almonds on the counter until the cake has cooled, then scatter them over the top.",
        "Which two-word ingredient goes into the thickened batter?", "lemon zest",
        "Which two-word topping is added only after cooling?", "toasted almonds",
    ),
    (
        "The weekly market moved from Pier Lane to Glass Yard in April. By July, foot traffic there had doubled, so the council renewed the lease.",
        "What is the name of the site whose lease was renewed?", "Glass Yard",
        "Name the month when the traders changed sites.", "April",
    ),
    (
        "From the minutes. Oren suggested moving the bike racks. Jun asked for a cost estimate before the vote. The chair assigned that task to Petra.",
        "Who was asked to price the move?", "Petra",
        "Whose suggestion prompted the request for a figure?", "Oren",
    ),
    (
        "Field journal. I heard a lapwing at sunrise and saw a curlew near dusk. Only the latter stayed long enough for a sketch.",
        "Which species appears in the sketch?", "curlew",
        "What color was the observer's notebook?", "unknown",
    ),
    (
        "The envelope bore the address of Birch House, yet the signed letter inside came from Reed Farm. A faded stamp showed a fox.",
        "Where did the enclosed letter originate?", "Reed Farm",
        "What animal appeared on the stamp? Give one word.", "fox",
    ),
    (
        "Seat assignments changed after rehearsal. The violas now sit behind the flutes, where the cellos used to be. The cellos have moved beside the harp.",
        "In one word, which section took the cellos' old place?", "violas",
        "In one word, what instrument is next to the cellos now?", "harp",
    ),
    (
        "Producers called the film Quiet Water while shooting in Dover. When it premiered in Leeds, audiences saw the title Low Tide on the screen.",
        "What was the film called during production?", "Quiet Water",
        "In which city did the public premiere take place?", "Leeds",
    ),
    (
        "The return slip belongs in the gray pouch. If the handle is broken, leave the pouch with a supervisor. For a torn strap, send it to the sewing room.",
        "Which two words name the destination for a strap repair?", "sewing room",
        "Give the job title of the person who receives it when the handle breaks.", "supervisor",
    ),
    (
        "During the storm, Wren carried the lantern while Sol checked the ropes. When the rain eased, they traded jobs and kept walking.",
        "Who looked after the ropes once the weather improved?", "Wren",
        "Who carried the light after the swap?", "Sol",
    ),
    (
        "Classified ad. Brass telescope with a cracked eyepiece. Collect from Marlow Quay on Saturday. The tripod in the photo has already sold.",
        "What kind of metal is named in the ad?", "Brass",
        "In one word, which item in the picture is no longer available?", "tripod",
    ),
    (
        "In the paperback, the map faces the acknowledgments. The hardback keeps it inside the back cover. Both editions carry a foreword by Sue Lin.",
        "What is the publisher's name?", "unknown",
        "Who wrote the text introducing both editions?", "Sue Lin",
    ),
    (
        "At the end of the ferry line lies Moss Island. From there, a footbridge leads to Raven Point. Cyclists must dismount before crossing it.",
        "Where does the boat portion of the journey end?", "Moss Island",
        "Which single verb states what riders must do before using the bridge?", "dismount",
    ),
    (
        "Dispatch log. Van Otter left for West Field before van Kite left for South Dock. Despite its later departure, Kite made the first delivery.",
        "Which van made the first delivery?", "Kite",
        "Where was the earlier departure headed?", "West Field",
    ),
    (
        "The children named the stray Fig after its favorite fruit. Their neighbor Arun built a shelter for it out of an old packing case.",
        "What name did the children give the animal?", "Fig",
        "In which town did the children find the animal?", "unknown",
    ),
    (
        "Town notice. Water service will resume in Brook Ward by midday. In Lime Ward it will remain off until sunset. The road closure ends at dawn.",
        "Which ward faces the longer wait for water if both supplies stopped together?", "Lime Ward",
        "What time of day marks the end of the traffic restriction?", "dawn",
    ),
    (
        "The cafe served plum jam with bread in winter. In spring the owner replaced the jam with orange curd but kept the same bread.",
        "Which two-word spread was served in the colder season?", "plum jam",
        "Which two-word spread replaced the winter offering?", "orange curd",
    ),
    (
        "Tara first met Olive at a pottery class in Bristol. Years later, they opened a studio in Bath and named it Soft Clay.",
        "In which city did the partners first cross paths?", "Bristol",
        "What did they call their business?", "Soft Clay",
    ),
    (
        "The review praised the crisp dialogue but called the ending predictable. Its author, Nina Vale, saved her strongest praise for the lighting.",
        "What single adjective expressed the complaint about the finale?", "predictable",
        "In one word, which aspect impressed the reviewer most?", "lighting",
    ),
    (
        "To renew a pass, bring a utility bill to the kiosk. To replace a lost pass, take a signed declaration to the main office. Copies are fine in both cases.",
        "Which two-word document does someone need if their pass went missing?", "signed declaration",
        "Where should a holder go to extend a pass? Give one word.", "kiosk",
    ),
    (
        "At first the colony nested on a cliff called White Spur. After a rockfall the birds settled on Beacon Rock, where the survey team found them in May.",
        "What species of bird formed the colony?", "unknown",
        "What was the name of the site where the survey team located the colony?", "Beacon Rock",
    ),
    (
        "Email to Len. Please leave the spare key with Mira, who opens the shop on Friday. I'll pick it up from her on Sunday. Thanks, Noel.",
        "Who is due to collect the spare key?", "Noel",
        "On which day does the person keeping the key for Noel open the shop?", "Friday",
    ),
    (
        "Concert program. Eda Reed plays a piano solo immediately after the string quartet. After the solo, Amos King closes the show with a ballad.",
        "Who performs immediately after the quartet?", "Eda Reed",
        "What type of piece ends the concert? Give one word.", "ballad",
    ),
    (
        "Archive note. The green ledger lists outgoing payments. Its red companion records receipts. Both were hidden beneath the floorboards when the office closed.",
        "What color ledger would show money coming in?", "red",
        "Which three words describe where the books were concealed?", "beneath the floorboards",
    ),
    (
        "Kavi's postcard reads, 'We missed the bus to Dale and rented bicycles instead. A broken chain forced us to walk the final mile.'",
        "What did the travelers rent when their original plan fell through?", "bicycles",
        "Which two words describe the fault that ended their ride?", "broken chain",
    ),
    (
        "The nursery grows basil in the warm tunnel and mint beside the pond. On windy days the staff close both ends of the tunnel.",
        "Which herb is planted at the water's edge?", "mint",
        "How tall is the tunnel?", "unknown",
    ),
    (
        "Festival results. Moss won the audience vote. The judges initially picked Pine, then corrected a tally error and awarded their prize to Cedar.",
        "Which entry ultimately received the jury's award?", "Cedar",
        "What was the crowd's favorite entry?", "Moss",
    ),
    (
        "After the flood the clinic borrowed a generator from Glen School. The bakery supplied fuel for it until mains power returned on Tuesday.",
        "What is the name of the lender of the equipment?", "Glen School",
        "On which day did the clinic get its usual electricity supply back?", "Tuesday",
    ),
    (
        "The winning entry was a photograph of a lighthouse by Pia Stone. Her brother Ellis framed it using timber from a demolished barn.",
        "In what year did Pia win the competition?", "unknown",
        "Who turned the salvaged wood into a frame?", "Ellis",
    ),
    (
        "Maintenance record. A new belt silenced the squeal, but the smell persisted. Replacing the filter finally cleared the odor.",
        "In one word, which part solved the noise problem?", "belt",
        "In one word, which part had to be changed to fix the remaining problem?", "filter",
    ),
    (
        "The Monday edition listed the wrong venue for the chess final. Wednesday's correction gave Cedar Hall in place of Ash Lodge.",
        "Where should the finalists go according to the correction?", "Cedar Hall",
        "Which venue had the newspaper named by mistake?", "Ash Lodge",
    ),
    (
        "As a child, Una lived in Lima. Her daughter Rosa grew up in Quito. They now share an apartment in Cusco.",
        "In which city did the younger woman spend her childhood?", "Quito",
        "Where do mother and daughter live together today?", "Cusco",
    ),
    (
        "From a ranger's report. Because of fallen branches, the east trail is closed. Visitors can still reach the summit by following the copper markers from Deer Camp.",
        "From what named place does the open route start?", "Deer Camp",
        "Which two words identify the obstruction on the closed trail?", "fallen branches",
    ),
    (
        "On the old plans the room beside the stairs was a pantry. Later the tenants made it a study. The room across the hall remains a laundry.",
        "What is the current use of the room next to the stairs? Give one word.", "study",
        "What was the room beside the stairs labeled before the tenants changed it? Give one word.", "pantry",
    ),
    (
        "The station plays jazz before the news and folk music after it. On Sundays a poetry reading replaces the folk slot, leaving the earlier music unchanged.",
        "Which genre of music still airs before the Sunday bulletin?", "jazz",
        "What two-word feature takes over after the Sunday bulletin?", "poetry reading",
    ),
    (
        "In a race between just two runners, Lark overtook Swift on the last bend. Swift pulled even on the straight, but Lark crossed the line a stride ahead.",
        "Who won the race?", "Lark",
        "Who drew level after losing the lead?", "Swift",
    ),
    (
        "The cooperative elected Noor as treasurer in March. She succeeded Anil, who stayed on as an adviser through June.",
        "Who held the treasury post just before the election?", "Anil",
        "How many members voted in the election?", "unknown",
    ),
    (
        "A chalk arrow points to the shed, while a painted arrow points to the jetty. Rain erased the former overnight and left the latter intact.",
        "In one word, which destination did the missing arrow indicate?", "shed",
        "In one word, where does the surviving arrow direct a visitor?", "jetty",
    ),
)

_DIGITS = (
    "Reply with digits only.",
    "Give only the final number in digits.",
    "Use digits alone for your answer.",
    "Return just the answer in digits.",
    "Write only digits, without units.",
    "Use only digits in the final answer.",
)

_COPY = (
    "Copy the exact answer only. If absent, write unknown.",
    "Quote the answer exactly without quotation marks. If unstated, reply unknown.",
    "Give the exact words only. If missing, answer unknown.",
    "Copy just the answer verbatim. Use unknown if unspecified.",
    "Return only the answer as written, or unknown if missing.",
    "Use the passage's exact wording. Write unknown for missing information.",
)


def cases():
    """Build fresh records in stable pair order, with no scoring metadata."""
    records = []
    for section, rows, instructions, tasks in (
        ("mixed", _MIXED, _DIGITS, ("extraction", "calculation")),
        ("language", _LANGUAGE, _COPY, ("language", "language")),
    ):
        for index, (passage, q1, a1, q2, a2) in enumerate(rows):
            pair = f"u27-{section[0]}{index + 1:02d}"
            instruction = instructions[index % len(instructions)]
            for suffix, task, question, answer in (
                ("a", tasks[0], q1, a1),
                ("b", tasks[1], q2, a2),
            ):
                records.append({
                    "id": pair + suffix,
                    "suite": "instruction",
                    "form": "literal",
                    "section": section,
                    "task": task,
                    "pair": pair,
                    "prompt": f"{passage}\n{question} {instruction}",
                    "expected": answer,
                })
    return records
