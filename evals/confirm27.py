"""Paired literal-answer questions on 50 independent passages."""

# Each row contains a passage followed by two (question, answer) tuples.
# The answers are literal reference strings. The arithmetic is checked separately.
_MIXED = (
    (
        "On her morning round, the baker left 8 rolls at the cafe. She dropped "
        "off another 5 rolls at the library on her way home.",
        ("How many rolls went to the library?", "5"),
        ("How many rolls did the baker deliver to the two stops in all?", "13"),
    ),
    (
        "The ferry has room for 24 bikes. When the crew closed the gate, "
        "17 bike spaces were occupied.",
        ("What is the ferry's capacity for bikes?", "24"),
        ("How many bike spaces were empty when the gate closed?", "7"),
    ),
    (
        "For the open house, Leo arranged 4 chairs at each of 6 tables. "
        "A stack of 3 spare chairs stayed in the hall.",
        ("How many chairs did Leo set at each table?", "4"),
        ("How many chairs did Leo put at the tables altogether?", "24"),
    ),
    (
        "At the orchard, the volunteers divided 18 pears evenly among 3 baskets. "
        "They kept the apples in a crate by the gate.",
        ("How many baskets received pears?", "3"),
        ("How many pears went into each basket?", "6"),
    ),
    (
        "A repair shop had 15 radios waiting for service at opening time. "
        "By noon the staff had fixed 6 of them and accepted 4 more for repair.",
        ("How many radios did the staff finish repairing by noon?", "6"),
        ("How many radios still needed repair at noon?", "13"),
    ),
    (
        "The nature club counted 9 herons along the east bank and 12 along "
        "the west bank. The tally also lists 7 ducks.",
        ("What was the heron count on the west bank?", "12"),
        ("By how many did the west bank's heron count exceed the east bank's?", "3"),
    ),
    (
        "Mara filled 5 envelopes with 3 postcards apiece. She left 2 more "
        "postcards loose in the drawer.",
        ("How many envelopes did Mara fill?", "5"),
        ("Counting the loose ones too, how many postcards are described?", "17"),
    ),
    (
        "After setting aside 5 of the 29 seedlings for a display, the gardener "
        "planted the rest in 6 rows with the same number in each.",
        ("How many seedlings were reserved for the display?", "5"),
        ("How many seedlings did the gardener plant in each row?", "4"),
    ),
    (
        "The museum borrowed 11 prints from a school and 6 from a gallery. "
        "All the prints arrived in 2 shipping cases.",
        ("How many prints came from the school?", "11"),
        ("What was the total number of prints in the shipment?", "17"),
    ),
    (
        "For each of 3 performances, a drummer played the same 8-minute solo. "
        "The show opened each night with a 5-minute speech.",
        ("How many minutes did a single solo last?", "8"),
        ("How many minutes did the drummer spend playing solos across all performances?", "24"),
    ),
    (
        "A village shop received 20 bars of soap packed evenly into 5 boxes. "
        "The invoice listed a separate order for 9 towels.",
        ("How many bars of soap did the shop receive?", "20"),
        ("How many bars of soap were in a box?", "4"),
    ),
    (
        "The choir needed 30 copies of a song. Dina printed 12 copies at home "
        "and another 7 at school.",
        ("How many copies did Dina print at school?", "7"),
        ("How many more copies must Dina print to reach the choir's target?", "11"),
    ),
    (
        "The first train brought 13 guests to the retreat. The next train "
        "brought 8 guests. The hosts had booked 25 beds.",
        ("How many beds had the hosts booked?", "25"),
        ("How many guests arrived on the two trains combined?", "21"),
    ),
    (
        "During rehearsal, Jo wound 21 metres of cable onto a reel. She later "
        "unwound 9 metres to connect a speaker near the stage.",
        ("How many metres did Jo unwind?", "9"),
        ("How many metres of that cable remained on the reel?", "12"),
    ),
    (
        "The art teacher split 20 brushes equally among 4 teams. Each team "
        "also received 3 jars of paint.",
        ("How many paint jars did each team receive?", "3"),
        ("How many brushes did each team get?", "5"),
    ),
    (
        "It took 2 vans to carry the racing crew. Each van carried 7 riders "
        "and 1 mechanic in addition to its driver.",
        ("How many riders travelled in each van?", "7"),
        ("Excluding drivers, how many riders and mechanics travelled in the vans in total?", "16"),
    ),
    (
        "At the end of the shift, Arun had checked 14 meters, Sal had checked "
        "9 and Bea had checked 5. Each meter was checked once.",
        ("How many meters did Arun check?", "14"),
        ("How many meters did the three workers check altogether?", "28"),
    ),
    (
        "The costume room held 6 matching sets of buttons. Each set contained "
        "4 buttons. A tailor used 7 of the buttons to finish a coat.",
        ("How many buttons did the tailor use?", "7"),
        ("How many of the original buttons were left unused?", "17"),
    ),
    (
        "The first 15 kilometres of the trail follow the river. After that, "
        "the path climbs for 4 kilometres and descends for 3 before it ends.",
        ("For how many kilometres does the trail follow the river?", "15"),
        ("How many kilometres long is the entire trail?", "22"),
    ),
    (
        "The puzzle club collected 27 entry slips. The judges rejected 3 incomplete "
        "slips and split the valid slips evenly among 4 readers.",
        ("How many slips did the judges reject?", "3"),
        ("How many valid slips did each reader receive?", "6"),
    ),
    (
        "A photo booth charges 6 tokens for a strip of pictures. Jules bought "
        "3 strips and handed the attendant 20 tokens.",
        ("How many tokens did Jules hand over?", "20"),
        ("How many tokens should Jules get back in change?", "2"),
    ),
    (
        "The harbour log lists 18 fishing boats and 7 sailing boats at anchor. "
        "Farther out, 4 ferries were under way.",
        ("How many sailing boats were at anchor?", "7"),
        ("How many more fishing boats than sailing boats were at anchor?", "11"),
    ),
    (
        "The labelling machine prints 5 stickers per sheet. The clerk ran "
        "4 full sheets for the red folders and 2 full sheets for the blue folders.",
        ("How many sheets did the clerk run for the blue folders?", "2"),
        ("How many stickers did the clerk print for both colours combined?", "30"),
    ),
    (
        "Nia brought 10 blank notebooks to the workshop. Omar added 14 more. "
        "They gave every notebook away, sharing them equally among 8 guests.",
        ("How many notebooks did Omar contribute?", "14"),
        ("How many notebooks did each guest receive?", "3"),
    ),
    (
        "The bakery's display had 26 tarts when the doors opened. Before lunch, "
        "customers bought 8 lemon tarts and 5 berry tarts. Nobody refilled the display.",
        ("How many lemon tarts did customers buy?", "8"),
        ("How many tarts remained after those sales?", "13"),
    ),
    (
        "A cycling team booked 3 cabins for 2 nights. Each cabin has 5 beds, "
        "and the team filled every bed on the first night.",
        ("For how many nights were the cabins booked?", "2"),
        ("How many beds did the team occupy on the first night?", "15"),
    ),
    (
        "The press turns out 6 leaflets a minute. It ran for 4 minutes before "
        "the operator stopped it and discarded 2 smudged leaflets.",
        ("How many leaflets does the press produce in a minute?", "6"),
        ("How many leaflets from that run did the operator keep?", "22"),
    ),
    (
        "Kofi had 12 tokens left when he reached the arcade. After winning "
        "9 extra tokens, he spent 5 on a racing game and 3 on pinball.",
        ("How many tokens did Kofi win?", "9"),
        ("How many tokens did Kofi have after both games?", "13"),
    ),
    (
        "A courier packed 30 tiles into cartons of 5 tiles each. To protect "
        "the shipment, she lined each carton with 2 sheets of foam.",
        ("How many tiles were packed in each carton?", "5"),
        ("How many sheets of foam did the courier use in all?", "12"),
    ),
    (
        "On Monday the box office sold 16 balcony tickets and 7 floor tickets. "
        "On Tuesday it sold 9 balcony tickets and 4 floor tickets.",
        ("How many floor tickets sold on Tuesday?", "4"),
        ("How many more tickets were sold on Monday than on Tuesday across both sections?", "10"),
    ),
)

_LANGUAGE = (
    (
        "Mina Shah sent a sketch to the printer. In her note she asked for a "
        "proof before the full run.",
        ("Who does 'she' refer to? Give the full name.", "Mina Shah"),
        ("What did Mina ask for before the full run? Include the article.", "a proof"),
    ),
    (
        "An early poster put the recital at Flint Hall. A burst pipe forced "
        "the organisers to move it to Pine Chapel, where the audience gathered.",
        ("Where did the audience gather? Give the full venue name.", "Pine Chapel"),
        ("Which venue did the early poster name? Give its full name.", "Flint Hall"),
    ),
    (
        "The editor thanked Ben Orr for the maps and Ada West for the captions. "
        "The cover photograph came from Lila Park.",
        ("Who supplied the captions? Give the full name.", "Ada West"),
        ("Who supplied the cover photograph? Give the full name.", "Lila Park"),
    ),
    (
        "When the canoe scraped the rocks, the guide pulled it onto the beach. "
        "The paddlers stayed on shore until the tide turned.",
        ("What does 'it' refer to? Include the article.", "the canoe"),
        ("What colour was the canoe? Give the colour word.", "unknown"),
    ),
    (
        "The final rota gives the opening shift to Noor Ali. An earlier draft "
        "had put Raj Bose on that shift, but he now closes the shop.",
        ("Who opens the shop under the final rota? Give the full name.", "Noor Ali"),
        ("Who does 'he' refer to? Give the full name.", "Raj Bose"),
    ),
    (
        "From Copper Point the survey boat sailed to Otter Bay. Its crew "
        "spent the night there before returning to port.",
        ("Where did the survey boat set out from? Give the full place name.", "Copper Point"),
        ("Which place does 'there' mean? Give the full place name.", "Otter Bay"),
    ),
    (
        "A parcel addressed to Tess Reed was signed for by the caretaker, "
        "Paul Kent. The sender was Vera Bell.",
        ("Who signed for the parcel? Give the full name.", "Paul Kent"),
        ("Who was meant to receive the parcel? Give the full name.", "Tess Reed"),
    ),
    (
        "The stage manager moved the dress rehearsal from Friday to Sunday. "
        "The cast will still meet on Thursday to try on costumes.",
        ("What day of the week is the dress rehearsal now scheduled for?", "Sunday"),
        ("On what day of the week will the cast try on costumes?", "Thursday"),
    ),
    (
        "In the closing scene, the twins find a brass key beneath the rug. "
        "They use it to open a cabinet beside the stove.",
        ("Which people does 'They' refer to? Include the article.", "the twins"),
        ("What does 'it' refer to? Include the article and material.", "a brass key"),
    ),
    (
        "Jin Ho recorded the interview in a quiet studio. The producer, "
        "Rosa Day, later cut the recording down for radio.",
        ("Who was interviewed? Give the full name.", "unknown"),
        ("Who shortened the recording? Give the full name.", "Rosa Day"),
    ),
    (
        "For years the local paper called the footbridge River Walk. "
        "The council has since named it Alder Crossing. The new signs use the name "
        "chosen by the council.",
        ("Which name appears on the new signs? Give the full name.", "Alder Crossing"),
        ("What did the paper call the bridge? Give the full name.", "River Walk"),
    ),
    (
        "Eli Frost lent a violin to the school for its winter concert. "
        "After the concert, the school returned the instrument to him.",
        ("Who does 'him' refer to? Give the full name.", "Eli Frost"),
        ("Which instrument did the school borrow? Give the single noun.", "violin"),
    ),
    (
        "Sana Gill designed the garden, but the stone path was laid by "
        "Finn Dale. Hugo Lin planted the hedge.",
        ("Who laid the stone path? Give the full name.", "Finn Dale"),
        ("Who drew up the garden design? Give the full name.", "Sana Gill"),
    ),
    (
        "The shipment was first marked urgent. After speaking to the buyer, "
        "the clerk lowered its priority to normal and chose the coastal route.",
        ("What is the shipment's current priority? Give the single word.", "normal"),
        ("Which route did the clerk choose? Give the single word.", "coastal"),
    ),
    (
        "In the orchard, a robin landed on a wooden post. It sang until "
        "the tractor started up in the next field.",
        ("What does 'It' refer to? Include the article.", "a robin"),
        ("What crop was growing in the next field? Give the crop name.", "unknown"),
    ),
    (
        "At the handover, Inez Wood gave the gate key to Tom Vale. "
        "The office key stayed with Ruth Cole.",
        ("Who kept the office key? Give the full name.", "Ruth Cole"),
        ("Who received the gate key? Give the full name.", "Tom Vale"),
    ),
    (
        "Visitors should enter through the west gate today. Yesterday's "
        "notice directed them to the north gate, which is now closed for repairs.",
        ("Which entrance is closed? Give the gate name with its direction, without the article.", "north gate"),
        ("Which entrance should visitors use today? Give the gate name with its direction, without the article.", "west gate"),
    ),
    (
        "Owen Lake translated the play from Italian into English. "
        "He kept the original title at the author's request.",
        ("What was the source language? Give the language name.", "Italian"),
        ("Who does 'He' refer to? Give the full name.", "Owen Lake"),
    ),
    (
        "The judges awarded the silver medal to June Ward and the bronze "
        "medal to Max Fox. The awards were presented at City Hall.",
        ("Who won the gold medal? Give the full name.", "unknown"),
        ("Who won the silver medal? Give the full name.", "June Ward"),
    ),
    (
        "After a trial at Lake School, the reading club settled at Cedar Library. "
        "It now meets there every Saturday.",
        ("Which place does 'there' refer to? Give the full venue name.", "Cedar Library"),
        ("Which group does 'It' refer to? Include the article and both words of the group name.", "the reading club"),
    ),
)


def cases():
    """Return fresh dictionaries in passage order, with paired items adjacent."""
    rows = []
    for number, (passage, first, second) in enumerate(_MIXED + _LANGUAGE, 1):
        pair = f"confirm27-{number:02d}"
        if number <= len(_MIXED):
            section = "mixed"
            tasks = ("extraction", "calculation")
            rule = "Reply in digits only, with no units or punctuation."
        else:
            section = "language"
            tasks = ("language", "language")
            rule = (
                "Copy just the exact words from the passage, without punctuation. "
                "If the answer is missing, reply only with unknown."
            )
        for suffix, task, (question, expected) in zip("ab", tasks, (first, second)):
            request = f"{question}\n{rule}" if number % 2 else f"{rule}\n{question}"
            rows.append({
                "id": f"{pair}-{suffix}",
                "pair": pair,
                "suite": "instruction",
                "form": "literal",
                "section": section,
                "task": task,
                "prompt": f"{passage}\n\n{request}",
                "expected": expected,
            })
    return rows
