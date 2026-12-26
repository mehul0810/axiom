"""Independent paired reading questions for Nano 24 confirmation."""


# Each pair changes the question while holding the full passage fixed.
_PAIRS = (
    (
        "ferry",
        "The 8:10 ferry leaves from Pier Six. The 8:40 ferry uses Pier Three. "
        "Foot passengers for both sailings check in at the blue booth.",
        ("Which pier does the 8:10 ferry leave from?", "Pier Six"),
        ("Which pier does the 8:40 ferry leave from?", "Pier Three"),
    ),
    (
        "swap",
        "Lina brought basil seeds to the garden swap. Felix brought pea shoots "
        "and went home with mint cuttings from Joy.",
        ("Who brought pea shoots to the swap?", "Felix"),
        ("Who brought basil seeds to the swap?", "Lina"),
    ),
    (
        "library",
        "The library has moved its help desk to the lobby. To borrow a laptop, "
        "go to Room 14. To return one, go to Room 12.",
        ("Where should I go to return a laptop?", "Room 12"),
        ("Where should I go to borrow a laptop?", "Room 14"),
    ),
    (
        "bakery",
        "Our bakery packs six rolls in a paper bag and twelve in a small box. "
        "The large box holds twenty rolls and comes with a free loaf.",
        ("How many rolls come in a large box?", "twenty"),
        ("How many rolls come in a paper bag?", "six"),
    ),
    (
        "repairs",
        "On Monday the crew repaired the roof. A storm on Tuesday delayed "
        "the rest of the work. They painted the gates on Friday.",
        ("On what day did the crew repair the roof?", "Monday"),
        ("On what day did the crew paint the gates?", "Friday"),
    ),
    (
        "luggage",
        "Iris bought a pack of ribbons to help spot her bags. She tied a green "
        "one to the suitcase, a white one to the backpack and a purple one to "
        "the guitar case.",
        ("What color was the ribbon on the backpack?", "white"),
        ("What color was the ribbon on the guitar case?", "purple"),
    ),
    (
        "rehearsal",
        "The choir still rehearses in Maple Hall. The brass band used to meet "
        "there too, but now it rehearses in Grove House near the station.",
        ("Which building does the brass band rehearse in now?", "Grove House"),
        ("Which building does the choir rehearse in now?", "Maple Hall"),
    ),
    (
        "pottery",
        "At the pottery studio, a trial class costs $18. Clay is included in "
        "the class fee. Firing a pot costs an extra $6.",
        ("What is the price of a trial class?", "$18"),
        ("What is the price of firing a pot?", "$6"),
    ),
    (
        "map",
        "Look for a square on the map to find the old mill. A triangle marks "
        "the picnic area. The lookout is easy to spot because its symbol is a star.",
        ("What symbol marks the picnic area?", "triangle"),
        ("What symbol marks the old mill?", "square"),
    ),
    (
        "post",
        "Please send receipts to Accounts and complaints to Customer Care. "
        "The mailroom will take any damaged parcels straight to Returns.",
        ("Which department should I send complaints to?", "Customer Care"),
        ("Which department should I send receipts to?", "Accounts"),
    ),
    (
        "weather",
        "We woke up to fog at the campsite. By noon we had heavy rain, "
        "but by sunset we had clear skies and could finally dry the tent.",
        ("What weather did the campers have by sunset?", "clear skies"),
        ("What weather did the campers have by noon?", "heavy rain"),
    ),
    (
        "route",
        "Bus 16 takes you to the museum. For the courthouse, catch bus 24 "
        "outside the bank. Bus 32 goes to the zoo from the same stop.",
        ("What bus number do I need for the museum?", "16"),
        ("What bus number do I need for the courthouse?", "24"),
    ),
    (
        "show",
        "Theo printed the guest list for Rob before the show. After the last "
        "song he handed the ticket totals to Mei and the spare keys to Nia.",
        ("Who did Theo hand the spare keys to?", "Nia"),
        ("Who did Theo hand the ticket totals to?", "Mei"),
    ),
    (
        "relay",
        "The final relay began at 9:00. The team from Lille finished at 9:17, "
        "followed by the team from Lyon at 9:22.",
        ("What time did the team from Lille finish?", "9:17"),
        ("What time did the team from Lyon finish?", "9:22"),
    ),
    (
        "orchard",
        "The pears were too hard to eat, so we left them on the trees. "
        "We used the apples for pies and turned the plums into jam.",
        ("Which fruit did they use for the jam?", "plums"),
        ("Which fruit did they use for the pies?", "apples"),
    ),
    (
        "reading",
        "Our book club picked The Long Walk Home for April. We saved The Last "
        "Orchard for May because the author is visiting then.",
        ("What is the title of the April book?", "The Long Walk Home"),
        ("What is the title of the May book?", "The Last Orchard"),
    ),
    (
        "laundry",
        "The washing machine takes forty minutes on the cotton setting. "
        "The quick wash takes fifteen minutes. Both cycles use cold water.",
        ("How long does the quick wash take?", "fifteen minutes"),
        ("How long does the cotton cycle take?", "forty minutes"),
    ),
    (
        "workshop",
        "The workbench faces the window. I put the screws in the top drawer "
        "and the nails in the middle drawer. The bottom drawer is empty.",
        ("What did the writer put in the top drawer?", "screws"),
        ("What did the writer put in the middle drawer?", "nails"),
    ),
    (
        "trip",
        "We flew into Lisbon and took a train north. We spent our first night "
        "in Coimbra and our second night in Porto before heading home.",
        ("In which city did the travelers spend their second night?", "Porto"),
        ("In which city did the travelers spend their first night?", "Coimbra"),
    ),
    (
        "stall",
        "Before the fair opened, Ava counted 35 jars of honey on the stall. "
        "She sold 19 jars during the morning and 12 during the afternoon.",
        ("How many jars did Ava sell in the morning?", "19"),
        ("How many jars did Ava sell in the afternoon?", "12"),
    ),
)


_FORMATS = (
    "Answer with only the exact words from the passage.\n"
    "Passage: {passage}\nQuestion: {question}\nAnswer:",
    "{passage}\n\n{question} Copy just the answer from the text, word for word.",
    "{question}\n\n{passage}\n\nReply with the exact answer from the text and nothing else.",
    "Read this and give only the answer, copied exactly as written.\n\n"
    "{passage}\n\n{question}",
    '“{passage}”\n\n{question}\nUse only the exact phrase from the quote. No explanation.',
)


def cases() -> list[dict[str, str]]:
    """Return fresh records in stable pair and question order."""
    records = []
    for index, (name, passage, first, second) in enumerate(_PAIRS):
        pair = f"nano24-confirmation-{name}"
        template = _FORMATS[index % len(_FORMATS)]
        for suffix, (question, answer) in zip(("a", "b"), (first, second)):
            records.append(
                {
                    "id": f"{pair}-{suffix}",
                    "pair": pair,
                    "suite": "instruction",
                    "form": "literal",
                    "prompt": template.format(passage=passage, question=question),
                    "expected": answer,
                }
            )
    return records
