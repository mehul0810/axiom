"""Everyday requests for a single round of human review."""


def cases():
    return [
        {
            "id": "daily23-01",
            "suite": "writing",
            "prompt": (
                "Can you make this a friendly one-sentence notice for our building chat? "
                "Lift out of service Tuesday 9 to 11 am. Use the stairs by the mailboxes."
            ),
            "expected": (
                "One friendly sentence gives the Tuesday 9–11 am lift outage and "
                "directs neighbors to the stairs by the mailboxes."
            ),
        },
        {
            "id": "daily23-02",
            "suite": "writing",
            "prompt": (
                "Write a quick text to Dev. My bus is running late so I'll get to the "
                "cafe at 6:20 instead of 6. Ask if that still works for him."
            ),
            "expected": (
                "A brief text to Dev explains the bus delay, changes the cafe arrival "
                "from 6 to 6:20 and asks if the new time works."
            ),
        },
        {
            "id": "daily23-03",
            "suite": "writing",
            "prompt": (
                "This sounds a bit sharp. Could you soften it but keep the deadline? "
                "'You forgot the attachment again. Send me the signed quote by noon today.'"
            ),
            "expected": (
                "Politely asks for the missing signed quote by noon today without "
                "blaming the recipient or suggesting the deadline is flexible."
            ),
        },
        {
            "id": "daily23-04",
            "suite": "facts",
            "prompt": (
                "I'm picking a train for a meeting. The local leaves at 8:05 and arrives "
                "at 9:15. The express leaves at 8:20 and arrives at 9:05. The direct "
                "leaves at 8:35 and arrives at 9:25. Which is the latest I can leave "
                "and still get there by 9:20?"
            ),
            "expected": "The 8:20 express, which arrives at 9:05.",
        },
        {
            "id": "daily23-05",
            "suite": "facts",
            "prompt": (
                "The print shop quoted me $18 plus $6 delivery. The copy center wants "
                "$22 with delivery included. Which one costs less delivered, and by how much?"
            ),
            "expected": "The copy center is $2 cheaper delivered ($22 versus $24).",
        },
        {
            "id": "daily23-06",
            "suite": "facts",
            "prompt": (
                "I need a room for six people and we'll be showing slides on a projector. "
                "Oak seats eight but has only a whiteboard. Pine and Elm both have "
                "projectors. Pine seats four and Elm seats six. Which room should I book?"
            ),
            "expected": "Selects Elm, the only room with a projector and at least six seats.",
        },
        {
            "id": "daily23-07",
            "suite": "lists",
            "prompt": (
                "Clean up my shopping list by dropping repeats and keeping the order "
                "I first wrote things in. Put one item per line with no bullets. "
                "I have oats, tea, oats, rice, tea, soap."
            ),
            "expected": "Exactly four plain lines in order: oats, tea, rice, soap.",
        },
        {
            "id": "daily23-08",
            "suite": "lists",
            "prompt": (
                "My file sizes in MB are 12, 5, 30, 9, 14, 10. I need just the ones "
                "over 10, smallest first. Give me the numbers on one line separated "
                "by commas and spaces, without units."
            ),
            "expected": "Only the line '12, 14, 30'.",
        },
        {
            "id": "daily23-09",
            "suite": "lists",
            "prompt": (
                "For a menu heading, put these flavors in alphabetical order and make "
                "them all uppercase: peach, lemon, cherry, mint. Return just the heading "
                "with a space on each side of each slash between flavors."
            ),
            "expected": "Only the heading 'CHERRY / LEMON / MINT / PEACH'.",
        },
        {
            "id": "daily23-10",
            "suite": "python",
            "prompt": (
                "I have a list of names from a signup form. Write a Python function "
                "clean_names(names) that trims whitespace around each name and skips "
                "any that turn out blank. Return the cleaned list in the original order."
            ),
            "expected": (
                "Defines clean_names(names) and trims before filtering out blanks. "
                "clean_names([' Ana ', '  ', 'Jo Lee']) returns ['Ana', 'Jo Lee']. "
                "clean_names([]) returns []."
            ),
        },
        {
            "id": "daily23-11",
            "suite": "python",
            "prompt": (
                "We pack six mugs per box. Can you write a Python function "
                "boxes_needed(orders, spares) that adds the two mug counts and returns "
                "how many whole boxes to get, including one for any leftovers? "
                "Both counts are nonnegative integers."
            ),
            "expected": (
                "Defines boxes_needed(orders, spares) and rounds the combined count "
                "divided by six up to an integer. boxes_needed(10, 3) returns 3, "
                "boxes_needed(5, 1) returns 1 and boxes_needed(0, 0) returns 0."
            ),
        },
        {
            "id": "daily23-12",
            "suite": "python",
            "prompt": (
                "For a little leaderboard, write a Python function top_two(scores) "
                "that returns the two highest scores as a list, highest first. "
                "Keep ties. If there are fewer than two scores, return what's there."
            ),
            "expected": (
                "Defines top_two(scores) and returns up to two scores in descending "
                "order. top_two([4, 9, 7]) returns [9, 7], top_two([6, 3, 6]) "
                "returns [6, 6] and top_two([5]) returns [5]."
            ),
        },
    ]
