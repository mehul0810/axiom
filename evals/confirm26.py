"""Independently written English reading pairs for a single confirmation run."""

_DIRECTIONS = (
    "Copy only the answer from above. If missing, reply unknown.",
    "Use the exact word or phrase. If unstated, answer unknown.",
    "Quote only the answer without quotation marks. Write unknown if absent.",
    "Give only the words as written. If missing, reply unknown.",
    "Copy the shortest exact answer. Write unknown if unspecified.",
    "Return just the original wording, or unknown if missing.",
    "Use only the passage's exact answer. If unstated, write unknown.",
    "Copy the answer exactly, without explanation. If absent, reply unknown.",
)

# The two questions always share the same passage and response instructions.
_PAIRS = (
    (
        "Lydia, leave your gloves on the piano after the matinee. Hang your scarf "
        "on the brass hook behind the dressing room door.",
        ("Which item of clothing belongs on the piano? Give just the noun.", "gloves"),
        ("What metal is the hook made of?", "brass"),
    ),
    (
        "Today's buns have a plum filling. We used oats instead of sugar for "
        "the topping. Each paper bag holds six.",
        ("Which fruit is inside the buns?", "plum"),
        ("How many buns fit in one bag?", "six"),
    ),
    (
        "Once the rain let up, Amara drew a fox in the damp sand. A gull walked "
        "right across its tail before I could take a picture.",
        ("Which animal did Amara draw? Name the animal only.", "fox"),
        ("What part of the drawing did the gull step on? Give one noun.", "tail"),
    ),
    (
        "Bench test complete. The radio picked up stations again after Pavel "
        "replaced a cracked dial. The carton is going back to Dover by rail.",
        ("Who fitted the new dial?", "Pavel"),
        ("What is the carton's return destination?", "Dover"),
    ),
    (
        "This little bowl came out of a well near Orvieto. Fine scratches on "
        "the base spell the name Livia.",
        ("Which name is scratched into the bowl?", "Livia"),
        ("What color is the bowl?", "unknown"),
    ),
    (
        "Of the three acts, the duo from Cork got the longest ovation. Their "
        "last tune featured a guest on clarinet.",
        ("Where was the duo from?", "Cork"),
        ("Which instrument did the guest play?", "clarinet"),
    ),
    (
        "Kayaks may land at Elm Point while our slipway is being rebuilt. "
        "Larger boats must use the landing at Reed Bend.",
        ("What is the place name for the temporary kayak landing?", "Elm Point"),
        ("Which place is designated for larger boats? Give its name.", "Reed Bend"),
    ),
    (
        "A bundle marked fragile arrived half open. Juno found a small dent "
        "in the lid, but the contents were dry. I sent the seller a photo.",
        ("What warning word was written on the bundle?", "fragile"),
        ("Who spotted the damage?", "Juno"),
    ),
    (
        "We misted the ferns at dawn and moved the orchids into shade. By noon "
        "there was a tiny green frog inside the empty watering can.",
        ("Which plants did we move? Give just the plant name.", "orchids"),
        ("What two words name the container the frog was in?", "watering can"),
    ),
    (
        "The club vote was a draw, so we settled the matter by tossing a coin. "
        "Say hello to Pepper, our new mascot!",
        ("How many votes did each side get?", "unknown"),
        ("What is the winning mascot's name?", "Pepper"),
    ),
    (
        "Grandma called the battered green teapot Admiral. She insisted it had "
        "crossed the Atlantic twice and deserved a title.",
        ("What title did Grandma give the teapot?", "Admiral"),
        ("Which ocean did it cross? Give the name without the article.", "Atlantic"),
    ),
    (
        "On our cave survey map, triangles mark air vents and circles mark "
        "pools. The dashed line shows the route we took back out.",
        ("What shapes indicate air vents?", "triangles"),
        ("What do the circles stand for?", "pools"),
    ),
    (
        "Seen near the library this morning, a tabby with one white paw. His "
        "tag says Finch. He came running when I shook a tin of biscuits.",
        ("What name is on the cat's tag?", "Finch"),
        ("What was in the tin?", "biscuits"),
    ),
    (
        "I left the revised budget with Farah. We used to file these expenses "
        "under travel, but the new heading is outreach.",
        ("Who received the updated budget?", "Farah"),
        ("Which filing heading should we use now?", "outreach"),
    ),
    (
        "Offering two folding chairs in exchange for a birdhouse. Pickup in "
        "Millbrook. Both hinges have just been oiled.",
        ("What does the seller want in trade? Give one noun.", "birdhouse"),
        ("What material are the chair seats made of?", "unknown"),
    ),
    (
        "With one lap left, Hector was still in front. Then Mina slipped past "
        "on the final bend and won by a metre.",
        ("Who was leading at the start of the last lap?", "Hector"),
        ("Who finished first?", "Mina"),
    ),
    (
        "In the word hunt, mark the letter Q with a magnet. Next, trace the "
        "little kite in violet and turn the page.",
        ("Which single letter goes under the magnet?", "Q"),
        ("What color should the outline of the kite be?", "violet"),
    ),
    (
        "I took the overnight ferry to Bari. By some miracle I slept through "
        "a thunderstorm, but a sneeze from the next bunk woke me.",
        ("What was the ferry's destination?", "Bari"),
        ("What sound woke the writer? Give just the noun.", "sneeze"),
    ),
    (
        "A clump of reeds hid the entrance to the otter den. The only sign of "
        "activity this morning was a trail of bubbles moving upstream.",
        ("Which plants concealed the entrance? Name the plants only.", "reeds"),
        ("In which direction were the bubbles moving?", "upstream"),
    ),
    (
        "The outdoor cinema has moved to the courtyard of the old foundry. "
        "Bring a cushion for the wooden benches and a blanket in case it gets cold.",
        ("How much does a ticket cost?", "unknown"),
        ("What should you bring to sit on? Give just the item name.", "cushion"),
    ),
    (
        "My first sale at the fair was a portrait of a badger. A visitor from "
        "Leeds bought it for her nephew.",
        ("Which animal was in the portrait? Use one word.", "badger"),
        ("Where did the buyer come from?", "Leeds"),
    ),
    (
        "Fold the grated pears into the batter. Save a spoonful of batter for "
        "the tiny pan and scatter almonds over the rest.",
        ("Which fruit is grated? Use the plural form in the recipe.", "pears"),
        ("What gets scattered over the remaining batter?", "almonds"),
    ),
    (
        "Our chess final took place in a bakery during a blackout. Nisha "
        "recorded each move in chalk on the counter.",
        ("Who kept a record of the moves?", "Nisha"),
        ("What did the recorder use to write with?", "chalk"),
    ),
    (
        "Blue thread binds the town ledgers. For the harbor records we use "
        "flax cord. The oldest volume still smells of cloves.",
        ("What color is the thread on the town ledgers?", "Blue"),
        ("What does the oldest volume smell of?", "cloves"),
    ),
    (
        "I rode my bicycle along the towpath all the way to Solva, stopping "
        "just once to tighten the bell. My jacket was caked with mud by then.",
        ("What brand was the bicycle?", "unknown"),
        ("What is the name of the place the cyclist reached?", "Solva"),
    ),
    (
        "In the school play the moon was a lampshade and the ocean was a "
        "bedsheet. The audience gasped when the whale appeared.",
        ("Which object stood in for the moon? Use one word.", "lampshade"),
        ("Which object represented the ocean? Use one word.", "bedsheet"),
    ),
    (
        "Please change comet to meteor in the headline before we go to press. "
        "The photographer's surname is Dube, with no accent.",
        ("What word should replace comet?", "meteor"),
        ("How is the photographer's last name spelled?", "Dube"),
    ),
    (
        "The old inn on Crane Street has become a puppet theater. A carved owl "
        "still hangs above the entrance.",
        ("What is the full street name?", "Crane Street"),
        ("What kind of bird is carved above the door? Use one word.", "owl"),
    ),
    (
        "Starting in April, the reading room will stay open late on Thursdays. "
        "During exams the quiet desks are reserved for students.",
        ("In what month do the new hours begin?", "April"),
        ("On which days will the reading room close late?", "Thursdays"),
    ),
    (
        "For the lantern walk, follow the silver footprints to the arch. "
        "Volunteers with spare batteries will be waiting there.",
        ("What color are the footprints?", "silver"),
        ("What time does the walk start?", "unknown"),
    ),
    (
        "We found a brass compass sewn into the lining of a blue coat. The "
        "needle pointed west no matter where I stood.",
        ("What instrument was in the lining? Give just the noun.", "compass"),
        ("Which direction did its needle point?", "west"),
    ),
    (
        "Moonlight turned the dunes pale as flour. We followed a line of "
        "beetle tracks until it ended at a nutshell.",
        ("What are the pale dunes compared to?", "flour"),
        ("Where did the tracks end? Name the object in one word.", "nutshell"),
    ),
    (
        "Tess handles the pottery orders from Spain. Send any questions about "
        "freight to Omar, even if they concern just one crate.",
        ("Which country are the orders from?", "Spain"),
        ("Who should receive questions about shipping?", "Omar"),
    ),
    (
        "If you are scanning slides, set the background to black. Save each "
        "scan as a TIFF before making smaller copies for email.",
        ("Which color should the background be?", "black"),
        ("Which file format should you save first? Give just its abbreviation.", "TIFF"),
    ),
    (
        "The string quartet has agreed to play at our wedding. They need four "
        "chairs without arms and a dry spot under the awning.",
        ("What is the date of the wedding?", "unknown"),
        ("How many chairs do the musicians need?", "four"),
    ),
    (
        "The trout at Table Eight came with dill instead of parsley. The chef "
        "sent a complimentary sorbet to make up for the mix-up.",
        ("Which herb actually came with the fish?", "dill"),
        ("What dessert did the chef send? Give just the noun.", "sorbet"),
    ),
    (
        "Dad always spun the globe with his left hand. This time his finger "
        "landed on Peru and he spent the afternoon drawing llamas.",
        ("Which hand did Dad use? Give only the side.", "left"),
        ("Which country did he land on?", "Peru"),
    ),
    (
        "What a find at the flea market! A packet of old stamps fell out of "
        "the atlas. The seller wrapped the book in newspaper for me.",
        ("What was in the packet? Give the plural noun.", "stamps"),
        ("What did the seller wrap the book in?", "newspaper"),
    ),
    (
        "At the ridge, our guide tapped a stone with her hammer. A stripe of "
        "quartz shone through the dust. She tucked the sample into a canvas pouch.",
        ("What mineral made the stripe?", "quartz"),
        ("What fabric was the pouch made of?", "canvas"),
    ),
    (
        "The village bell fell silent on Saturday. A swarm of bees had settled "
        "inside the tower, and a local beekeeper came to collect them.",
        ("What day did the bell stop ringing?", "Saturday"),
        ("What was the beekeeper's name?", "unknown"),
    ),
)


def cases():
    """Return fresh dictionaries in stable passage order, with neighbors paired."""
    rows = []
    for index, (passage, first, second) in enumerate(_PAIRS):
        pair = f"confirm26-{index + 1:02d}"
        direction = _DIRECTIONS[index % len(_DIRECTIONS)]
        for suffix, (question, expected) in zip(("a", "b"), (first, second)):
            rows.append({
                "id": f"{pair}-{suffix}",
                "pair": pair,
                "suite": "instruction",
                "form": "literal",
                "prompt": f"{passage}\n\n{question}\n{direction}",
                "expected": expected,
            })
    return rows
