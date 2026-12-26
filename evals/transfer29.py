"""Paired English comprehension questions for a blind transfer check."""


_READINGS = (
    (
        "At the library sale, Petra put price stickers on the books. "
        "Omar collected payments while Fran packed the bags.",
        ("Who attached the price labels?", "Petra"),
        ("Who took money from customers?", "Omar"),
    ),
    (
        "A hailstorm forced the musicians to leave the park. "
        "They finished their concert inside City Hall.",
        ("What is the full name of the building where the concert ended?", "City Hall"),
        ("What kind of storm interrupted the outdoor performance?", "hailstorm"),
    ),
    (
        "The skateboard belongs to Ellis. He lent it to Luca for the weekend. "
        "Luca left it beside the sofa.",
        ("Which piece of furniture is next to the borrowed item?", "sofa"),
        ("Who owns the skateboard?", "Ellis"),
    ),
    (
        "The original invitation listed Monday for the rehearsal and Friday for the show. "
        "A revised invitation moved only the rehearsal to Wednesday.",
        ("On what day will the show take place?", "Friday"),
        ("What is the new rehearsal day?", "Wednesday"),
    ),
    (
        "For parcel pickup, enter through the side gate. "
        "Show your receipt at the counter and collect your parcel from a locker.",
        ("Which gate should you use? Give its full two-word description.", "side gate"),
        ("What document must you show?", "receipt"),
    ),
    (
        "Ben handed the camera to his sister June before the parade. "
        "She used it to photograph the dancers.",
        ("Who does the pronoun 'She' refer to?", "June"),
        ("Which device does the word 'it' refer to?", "camera"),
    ),
    (
        "The orange suitcase has wheels but no handle. "
        "The purple one has a handle but no wheels.",
        ("What color is the suitcase you can carry by its handle?", "purple"),
        ("What color is the suitcase you can roll?", "orange"),
    ),
    (
        "Before breakfast, Lila went swimming. After breakfast she went shopping. "
        "She spent the evening reading.",
        ("What activity did Lila do before eating?", "swimming"),
        ("Which activity occupied her evening?", "reading"),
    ),
    (
        "The recipe called for walnuts. Since the shop had sold out, "
        "Ari used pecans and topped the cake with cherries.",
        ("Which nuts did the recipe specify?", "walnuts"),
        ("What fruit did Ari put on the cake?", "cherries"),
    ),
    (
        "The team planned to meet in the lounge. A leak made that room unusable, "
        "so the meeting took place in the cafeteria.",
        ("In which room did the team actually meet?", "cafeteria"),
        ("What problem made the original room unusable?", "leak"),
    ),
    (
        "On the school paper, Rosa writes the articles and Finn draws the cartoons. "
        "The editor, Deepa, checks every page before printing.",
        ("Who reviews every page?", "Deepa"),
        ("Who illustrates the cartoons?", "Finn"),
    ),
    (
        "Maya keeps a spare key in a tin on the porch. "
        "Her neighbor has permission to use it to unlock the shed.",
        ("What is the key stored in?", "tin"),
        ("Which building can the neighbor unlock?", "shed"),
    ),
    (
        "Only visitors wearing a green badge may enter the studio. "
        "A silver badge gives access to the workshop instead.",
        ("What badge color is required for the studio?", "green"),
        ("Which room is open to silver badge holders?", "workshop"),
    ),
    (
        "The tour guide dropped her scarf near the fountain. "
        "A cyclist found it and took it to reception.",
        ("Who found the missing item? Give the person's role.", "cyclist"),
        ("Which item does the first 'it' refer to?", "scarf"),
    ),
    (
        "Thick fog kept the ferry in port all morning. In the afternoon, "
        "the travelers crossed the bay by helicopter.",
        ("How did the travelers get across the bay? Name the vehicle.", "helicopter"),
        ("What kept the ferry in port? Give the two-word weather description.", "Thick fog"),
    ),
    (
        "At sunrise the bakery opens for bread sales. "
        "The cafe next door starts serving lunch at noon and closes at sunset.",
        ("When does the bakery open?", "sunrise"),
        ("When does the cafe stop doing business for the day?", "sunset"),
    ),
    (
        "The invoice names Kiran as the buyer and Salma as the seller. "
        "A courier called Hugo delivered the desk.",
        ("Who purchased the desk?", "Kiran"),
        ("Who brought the desk to its destination?", "Hugo"),
    ),
    (
        "A broken zipper sent Jo to the tailor with a coat. "
        "The tailor fixed it and wrapped the coat in tissue paper.",
        ("What was the two-word name of the wrapping material?", "tissue paper"),
        ("Which part of the coat was broken?", "zipper"),
    ),
    (
        "Jules donated a violin to the school. The school still owns it, "
        "but a student named Kay takes it home to practice.",
        ("Which student practices at home?", "Kay"),
        ("Who donated the instrument?", "Jules"),
    ),
    (
        "The train display first showed Bristol as the final stop. "
        "The corrected display shows Cardiff as the final stop and Bath as the next stop.",
        ("Where does the corrected route end?", "Cardiff"),
        ("Which city will the train reach next?", "Bath"),
    ),
    (
        "To return a rented bicycle, slide its front wheel into the dock. "
        "Wait for a beep before removing your card.",
        ("Which wheel should go into the dock? Give both words.", "front wheel"),
        ("What sound signals that you can take your card?", "beep"),
    ),
    (
        "The oak towers over the cabin. A robin built a nest in its branches "
        "and lined the nest with moss.",
        ("What did the bird use to line the nest?", "moss"),
        ("Which tree does the word 'its' refer to?", "oak"),
    ),
    (
        "The hotel includes breakfast in the room price. "
        "Parking costs extra, and guests can rent umbrellas at the desk.",
        ("What can guests rent at the desk?", "umbrellas"),
        ("Which meal is included in the room price?", "breakfast"),
    ),
    (
        "Nora went to the pharmacy immediately before visiting the bank. "
        "Her first stop after the bank was the florist.",
        ("Which business did Nora visit just before the bank?", "pharmacy"),
        ("Which business did Nora visit immediately after the bank?", "florist"),
    ),
    (
        "A theater hired Zane to design the costumes and Eva to arrange the lighting. "
        "The director asked Mo to handle ticket sales.",
        ("Who was hired to plan what the actors would wear?", "Zane"),
        ("Who was assigned to sell tickets?", "Mo"),
    ),
    (
        "The picnic was delayed because the van had a flat tire. "
        "While waiting, the children played chess under a tree.",
        ("Which game did the children play?", "chess"),
        ("What delayed the picnic? Give the two-word vehicle problem.", "flat tire"),
    ),
    (
        "The garden behind the house belongs to Vera. She lets her nephew "
        "Anton grow pumpkins there in exchange for mowing the lawn.",
        ("Who has permission to grow pumpkins in the garden?", "Anton"),
        ("Who owns the garden?", "Vera"),
    ),
    (
        "The bakery used to sell pies on Saturdays. It now sells them on Sundays "
        "and reserves Saturdays for baking cookies.",
        ("On which days can customers now buy pies?", "Sundays"),
        ("What does the bakery bake on Saturdays now?", "cookies"),
    ),
    (
        "For the cold drink, pour lemonade over ice. "
        "Stir in honey and finish with a sprig of mint.",
        ("Which liquid should you pour over the ice?", "lemonade"),
        ("Which herb goes in last?", "mint"),
    ),
    (
        "Ruth sent her brother Isaac an envelope from Lisbon. "
        "He opened it in his apartment in Paris.",
        ("In which city did Isaac open the envelope?", "Paris"),
        ("Which person does the pronoun 'He' refer to?", "Isaac"),
    ),
    (
        "The cotton blanket is light enough for summer. "
        "The wool blanket is warmer and comes with a matching pillow.",
        ("Which fabric is used for the warmer blanket?", "wool"),
        ("For which season is the cotton blanket light enough?", "summer"),
    ),
    (
        "On the hike the group passed a waterfall, then stopped at a cave for lunch. "
        "Their next stop was a lookout above the valley.",
        ("Which landmark did the hikers pass before lunch?", "waterfall"),
        ("What was the next stop after lunch? Give the single word for the viewpoint.", "lookout"),
    ),
    (
        "For the podcast, Daria interviews the guests. "
        "Enzo edits the recordings and Bea writes the episode summaries.",
        ("Who asks the guests questions?", "Daria"),
        ("Who writes about each episode?", "Bea"),
    ),
    (
        "A power outage shut down the supermarket checkout. "
        "The staff used flashlights to guide customers toward the exit.",
        ("Which devices helped staff see in the dark?", "flashlights"),
        ("What stopped the checkout from working? Give the two-word cause.", "power outage"),
    ),
    (
        "Nico borrowed a tent from its owner, Fern. "
        "He pitched it beside a stream and hung a lantern at the entrance.",
        ("What did Nico hang by the entrance?", "lantern"),
        ("Who owns the tent?", "Fern"),
    ),
    (
        "The printer used to sit on a bench in the hallway. "
        "It now sits on a cabinet in the office.",
        ("Which piece of furniture used to support the printer?", "bench"),
        ("In which room is the printer now?", "office"),
    ),
    (
        "To join the video call, open the invitation and click the link. "
        "Keep your microphone muted until the host calls your name.",
        ("What should you click after opening the invitation?", "link"),
        ("Which device should stay muted while you wait?", "microphone"),
    ),
    (
        "A potter sold a vase to a baker. The buyer displayed it in the window "
        "beside a tray of muffins.",
        ("Which item did the buyer display beside the tray?", "vase"),
        ("What is the buyer's occupation?", "baker"),
    ),
    (
        "The express bus skips the museum and stops at the stadium. "
        "The local bus serves the museum but skips the stadium.",
        ("Which bus serves the museum? Give its two-word name.", "local bus"),
        ("Which stop does the express bus serve?", "stadium"),
    ),
    (
        "Before the film began, Malik bought popcorn. "
        "During the credits he put on his jacket. After leaving the cinema he called a taxi.",
        ("What did Malik buy before the screening?", "popcorn"),
        ("What did he put on while the credits were showing?", "jacket"),
    ),
)


def cases() -> list[dict[str, str]]:
    """Return each pair together, varying only the question within its prompts."""
    rows = []
    for number, (passage, first, second) in enumerate(_READINGS, start=1):
        pair = f"x29-p{number:02d}"
        for letter, (question, expected) in zip("ab", (first, second)):
            rows.append({
                "id": f"{pair}-{letter}",
                "pair": pair,
                "suite": "instruction",
                "task": "language",
                "form": "literal",
                "prompt": (
                    f"{passage}\n\n{question}\n"
                    "Reply with only the exact word or phrase from the passage."
                ),
                "expected": expected,
            })
    return rows
