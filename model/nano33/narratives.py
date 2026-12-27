"""Question changes and fact swaps from independently authored miniature worlds.

Each line after the introduction binds one unambiguous clue to two alternative
statements and two questions. Text in a line must remain true under either
rendering, any order of the four statements and any assignment of the names.
"""
from random import Random
import re
from typing import NamedTuple


class Scene(NamedTuple):
    candidates: str
    lead: str
    roles: tuple


_PEOPLE = ("Abel Ada Aisha Alec Alex Amy Amos Ana Andy Arun Ava Ben Beth Bill Bob Carl Carmen Clara "
           "Dana Dan David Dora Eli Erin Eve Finn Fran Gus Harry Hugo Ian Jack James Jay Jane Joel "
           "John Julia Kate Ken Kim Leah Leo Lisa Lucy Luis Mark Mary Maya Mia Milo Nora Oscar Paul "
           "Pia Raj Rosa Sam Sara Simon Sue Ted Tina Tom Tony Vera Zoe")
_COLORS = "red blue yellow green white black gray brown purple pink silver violet gold turquoise"
_ANIMALS = "fox horse elephant bear rabbit owl deer lion frog turtle tiger mouse cat goat sheep dragon"
_PLACES = "Ash Bell Cedar Dale East Fox Green Hill Lake Mill Oak Park Pine Queen Reed Rose Stone West Wood"
_INSTRUMENTS = "cello violin guitar piano flute trumpet drum harp clarinet organ banjo saxophone"
_FRUIT = "apples pears peaches grapes plums lemons oranges cherries bananas berries melons limes dates"
_TOOLS = "saw drill hammer ruler level brush file clamp wrench knife ladder shovel broom"


_TRAIN = (
    # Literal retrieval. Clues occur in different grammatical positions.
    Scene(_PEOPLE, "Our little theater had four helpers tonight, each with a different job.", (
        ("curtain", "{x} worked the heavy curtain by hand.", "We put {x} in charge of the curtain.",
         "Who handled the curtain?", "Who had to raise the curtain at the start of the show?"),
        ("tickets", "It was {x} who sold tickets at the door.", "People bought their tickets from {x}.",
         "Who sold the tickets?", "Who took payment for tickets at the theater?"),
        ("programs", "Before the show, {x} handed out programs.", "We asked {x} to give everyone programs.",
         "Who distributed the programs?", "Who gave the audience their programs?"),
        ("lights", "{x} took care of the stage lights.", "We left the stage lights to {x}.",
         "Who operated the stage lights?", "Who was responsible for the lights?"),
    )),
    Scene(_FRUIT, "Our neighbors left us four kinds of fruit. Each kind came in a different container.", (
        ("basket", "A wicker basket held the {x}.", "I found the {x} in a basket by the sink.",
         "Which fruit was in the basket?", "What did the wicker basket contain?"),
        ("bag", "The {x} were in a paper bag.", "Inside the brown paper bag were the {x}.",
         "Which fruit did we get in a bag?", "What was in the paper bag?"),
        ("crate", "They brought the {x} in a wooden crate.", "We had a whole crate of {x}.",
         "Which fruit filled the crate?", "What came in the wooden crate?"),
        ("bowl", "We got a glass bowl full of {x}.", "A clear glass bowl held the {x}.",
         "Which fruit arrived in the bowl?", "What was inside the glass bowl?"),
    )),
    Scene(_COLORS, "At the harbor, I sketched four boats and noted the color of each hull.", (
        ("ferry", "The ferry had a {x} hull.", "I used {x} for the hull of the ferry.",
         "What color was the ferry hull?", "What color did I use for the hull of the ferry?"),
        ("tug", "I painted the hull of the tug {x}.", "The little tug had a {x} hull.",
         "Which color did I give the tug?", "What color was the hull of the tug?"),
        ("canoe", "The canoe was {x} on the outside.", "I drew the canoe with a {x} hull.",
         "What color was the canoe?", "Which color did I use for the outside of the canoe?"),
        ("yacht", "The only yacht there had a {x} hull.", "For the hull of the yacht I chose {x}.",
         "What color was the hull of the yacht?", "Which color did I use for the yacht hull?"),
    )),
    # Relational retrieval. The question supplies one endpoint of a two-part link.
    Scene(_PLACES, "It took two buses to reach each place. The zoo shuttle left from the "
          "pier and the museum shuttle from the station. The school bus met us at the bridge and the "
          "beach bus at the market.", (
        ("pier", "The {x} line went to the pier.", "For the pier, we took the {x} line.",
         "Which line connected with the zoo shuttle?", "Which line took us to the stop for the zoo?"),
        ("station", "The {x} line served the station.", "Our ride to the station was on the {x} line.",
         "Which line connected with the museum shuttle?", "Which line did we need to catch the shuttle to the museum?"),
        ("bridge", "Only the {x} line stopped at the bridge.", "The bridge was on the {x} line.",
         "Which line met the school bus?", "Which line went to the stop for the school bus?"),
        ("market", "We could reach the market on the {x} line.", "The {x} line stopped by the market.",
         "Which line connected with the beach bus?", "Which line stopped where we could catch the beach bus?"),
    )),
    Scene(_PEOPLE, "Each of us looked after a different visitor. The dancer came from Rome, the singer from Paris, "
          "the poet from Boston and the painter from Lima.", (
        ("dancer", "{x} drove the dancer around.", "The dancer spent the day with {x}.",
         "Who looked after the visitor from Rome?", "Who was assigned to the guest from Rome?"),
        ("singer", "Our singer was in the care of {x}.", "We asked {x} to look after the singer.",
         "Who took care of the guest from Paris?", "Who was assigned to the visitor from Paris?"),
        ("poet", "{x} accompanied the poet.", "The poet went everywhere with {x}.",
         "Who accompanied the visitor from Boston?", "Who was in charge of the guest from Boston?"),
        ("painter", "The painter had {x} as a guide.", "{x} showed the painter around town.",
         "Who guided the visitor from Lima?", "Who was assigned to the guest from Lima?"),
    )),
    Scene(_ANIMALS, "The four tents had flags with different animals on them. The round tent stored maps, "
          "the tall one held food, the striped one housed tools and the tiny one kept our books dry.", (
        ("round", "We painted a picture of the {x} on the flag of the round tent.",
         "The round tent flew the flag with the {x}.",
         "Which animal marked the tent with maps?", "Which animal was on the flag above the maps?"),
        ("tall", "The flag over the tall tent showed the {x}.", "I saw the {x} on the flag of the tall tent.",
         "Which animal marked the food tent?", "What animal was on the flag above the food?"),
        ("striped", "The striped tent flew the flag with the {x}.", "The flag above the striped tent showed the {x}.",
         "Which animal marked the tent with tools?", "What animal should I look for to find the tools?"),
        ("tiny", "There was a picture of the {x} on the flag of the tiny tent.",
         "Above the tiny tent flew the flag with the {x}.",
         "Which animal marked the tent with books?", "What animal was on the flag where we stored the books?"),
    )),
    # Time is explicit in the story, never determined by the order of the sentences.
    Scene(_INSTRUMENTS, "The concert had two solos before the break and two after it. I remember the running order.", (
        ("opening", "The opening solo featured the {x}.", "We heard the {x} in the opening solo.",
         "Which instrument began the concert?", "Which instrument played the first solo before the break?"),
        ("second", "The {x} played the second solo.", "For the second solo we heard the {x}.",
         "Which instrument did we hear immediately before the break?", "Which instrument closed the first half?"),
        ("third", "The third solo was on the {x}.", "The {x} was the third instrument to play.",
         "Which instrument came on just after the break?", "Which instrument opened the second half?"),
        ("final", "They saved the {x} for the final solo.", "The final solo featured the {x}.",
         "Which instrument ended the concert?", "Which instrument played the second solo after the break?"),
    )),
    Scene(_PEOPLE, "Four runners crossed the finish line a minute apart. I wrote down their times in no particular order.", (
        ("noon", "{x} arrived at noon.", "It was exactly noon when {x} finished.",
         "Who finished first?", "Who was already across the line when the second runner finished?"),
        ("one", "{x} finished at one minute past twelve.", "At one minute past twelve, {x} crossed the line.",
         "Who finished second?", "Who came in one minute after noon?"),
        ("two", "The runner at two minutes past twelve was {x}.", "{x} arrived two minutes past twelve.",
         "Who finished third?", "Who finished one minute before the last runner?"),
        ("three", "At three minutes past twelve I recorded {x}.", "{x} came in three minutes past twelve.",
         "Who finished last?", "Who crossed the line three minutes after the winner?"),
    )),
    Scene(_TOOLS, "My workshop lends one tool each day from Monday to Thursday. These are the loans for this week.", (
        ("Monday", "On Monday I lent the {x}.", "The {x} went out on Monday.",
         "What did I lend the day before Tuesday?", "Which tool was the first loan of the week?"),
        ("Tuesday", "The Tuesday loan was the {x}.", "I signed out the {x} on Tuesday.",
         "Which tool went out the day after Monday?", "Which tool was the second loan of the week?"),
        ("Wednesday", "The {x} was borrowed on Wednesday.", "On Wednesday someone took the {x}.",
         "What was borrowed the day before Thursday?", "Which tool went out on the third day of lending?"),
        ("Thursday", "Thursday was the day I lent the {x}.", "The {x} left my shop on Thursday.",
         "What did I lend the day after Wednesday?", "Which tool was the last loan of the week?"),
    )),
    # Explicit rules for simple inference, including conjunctions and excluding foils.
    Scene(_COLORS, "I sorted four parcels by size and weight. Every large parcel needs a cart, every heavy parcel "
          "needs two people, and no other help is required.", (
        ("crate", "The {x} crate was large and heavy.", "Our large heavy crate was {x}.",
         "Which color needs both a cart and two people?", "What color is the parcel that needs both kinds of help?"),
        ("case", "The {x} case was large but light.", "Our large lightweight case was {x}.",
         "Which color needs a cart but only one person?", "What color is the parcel that needs a cart but no second person?"),
        ("box", "The small box was heavy and {x}.", "The {x} box was heavy but small.",
         "Which color needs two people but no cart?", "What color is the only heavy parcel that needs no cart?"),
        ("bag", "The {x} bag was small and light.", "Our small lightweight bag was {x}.",
         "Which color needs neither a cart nor a second person?", "What color is the parcel one person can carry without a cart?"),
    )),
    Scene(_PEOPLE, "At our puzzle club, a badge requires more than five points, and a ribbon requires solving "
          "the bonus puzzle. Everyone who qualifies gets the prize.", (
        ("eight", "{x} earned eight points and solved the bonus puzzle.", "The player with eight points, {x}, solved the bonus puzzle.",
         "Who earned both prizes?", "Who gets a badge as well as a ribbon?"),
        ("seven", "{x} had seven points but missed the bonus puzzle.", "The player with seven points, {x}, missed the bonus puzzle.",
         "Who earned a badge but no ribbon?", "Who receives only a badge?"),
        ("five", "{x} earned five points and solved the bonus puzzle.", "With five points, {x} solved the bonus puzzle.",
         "Who earned a ribbon but no badge?", "Who gets just a ribbon?"),
        ("four", "With four points, {x} missed the bonus puzzle.", "{x} earned four points without solving the bonus puzzle.",
         "Who earned neither prize?", "Who leaves without a badge or a ribbon?"),
    )),
    Scene(_ANIMALS, "Four animal figures stood on the shelf. We used wood for the two tall ones and clay for "
          "the two short ones. We painted every figure on the right and no others.", (
        ("upper", "On the upper stand, the tall {x} stood to the right.",
         "The tall figure on the upper right was the {x}.",
         "Which animal was made of painted wood?", "Which wooden animal was painted?"),
        ("lower", "The short figure on the lower right was the {x}.",
         "On the lower stand to the right was the short {x}.",
         "Which animal was made of painted clay?", "Which clay animal was painted?"),
        ("wide", "The tall {x} was on a wide stand on the left.",
         "On the left stood the tall {x} on a wide stand.",
         "Which wooden animal was left unpainted?", "Which animal was made of bare wood?"),
        ("narrow", "The short {x} stood on a narrow stand on the left.",
         "On the left was the short {x} on a narrow stand.",
         "Which clay animal was left unpainted?", "Which animal was made of unpainted clay?"),
    )),
)

_DEVELOPMENT = (
    Scene("mint basil parsley dill sage thyme rosemary lavender coriander fennel oregano",
          "Our kitchen garden has four pots. When we moved house, I drew a plan of the new garden.", (
        ("steps", "Beside the steps I planted {x}.", "I put the {x} by the steps.",
         "Which herb grows beside the steps?", "What did I plant by the steps?"),
        ("bench", "The pot of {x} went under the bench.", "I placed {x} under the bench.",
         "What grows under the bench?", "Which herb is beneath the bench?"),
        ("gate", "Against the garden gate grows {x}.", "The gate is where I planted {x}.",
         "What grows by the garden gate?", "Which herb did I place at the gate?"),
        ("wall", "The pot by the stone wall holds {x}.", "I planted {x} along the wall.",
         "Which herb is next to the wall?", "What grows beside the wall?"),
    )),
    Scene("Anne Barry Colin Derek Elsa Felix Gwen Hank Ingrid Judy Lara Luke Mona Nick Olivia Rudy Zoe",
          "During an eclipse we took turns at the telescope. There were four ten-minute turns with no gaps, beginning at six.", (
        ("six", "{x} looked through the lens at six.", "At six it was the turn of {x}.",
         "Whose turn was first?", "Who had the telescope at five minutes past six?"),
        ("ten", "{x} started ten minutes past the hour.", "Ten minutes past the hour marked the start for {x}.",
         "Whose turn was second?", "Who looked through the telescope at a quarter past six?"),
        ("twenty", "{x} took over twenty minutes past the hour.", "At twenty past the hour, {x} stepped up.",
         "Who went third?", "Who was looking through the lens at twenty-five past six?"),
        ("half", "At half past the hour, {x} took over.", "{x} started at half past the hour.",
         "Who had the last turn?", "Who used the telescope at thirty-five past six?"),
    )),
    Scene("marble granite slate sandstone limestone brick concrete quartz glass copper steel",
          "The students displayed four samples. The label below each sample gave its origin. The sample from "
          "the pier was polished, the one from the fort was carved, the one from the inn was broken and "
          "the one from the cave was untouched.", (
        ("pier", "They found the {x} at the pier.", "The pier had yielded a piece of {x}.",
         "Which material was polished?", "What was the polished sample made of?"),
        ("fort", "The old fort supplied the {x}.", "They had brought {x} back from the fort.",
         "What was the carved piece made of?", "Which material had a carving?"),
        ("inn", "The piece of {x} came from the inn.", "They collected {x} from the inn.",
         "What was the broken piece made of?", "Which material was broken?"),
        ("cave", "Inside the cave they found the {x}.", "The {x} came from a cave.",
         "What was the untouched sample made of?", "Which material was untouched?"),
    )),
)


def _words(text):
    return re.findall(r"[a-z]+", text.lower())


def _read(scene, facts, names):
    """Recover the binding in each sentence independently of its position."""
    recovered = {}
    candidates = {name.lower(): name for name in names}
    for fact in facts:
        words = _words(fact)
        clues = [i for i, role in enumerate(scene.roles) if role[0].lower() in words]
        people = [candidates[word] for word in words if word in candidates]
        if len(people) != 1 or len(clues) != 1 or clues[0] in recovered:
            raise ValueError("Ambiguous narrative")
        recovered[clues[0]] = people[0]
    if len(recovered) != 4 or set(recovered.values()) != set(names):
        raise ValueError("Missing narrative role")
    return recovered


def _contrasts(scene, rng, variants, develop):
    options = scene.candidates.split()
    text = " ".join([scene.lead, *(s for role in scene.roles for s in role)])
    if set(map(str.lower, options)).intersection(_words(text)):
        raise ValueError("A candidate appears in a question or unrelated statement")
    seen = set()
    for first in range(4):
        partners = [(first+1)%4] if develop else [i for i in range(4) if i!=first]
        for second in partners:
            for swap in (False, True):
                for style in range(variants):
                    order = rng.sample(range(4), 4)
                    for offset in range(4):
                        # Rotate the same arrangement to balance each role and contrast.
                        layout = order[offset:] + order[:offset]
                        for _ in range(50):
                            names = rng.sample(options, 4)
                            forms = [rng.choice(role[1:3]) for role in scene.roles]

                            # Sometimes couple two statements. Keep that decision fixed across a swap.
                            join = rng.choice((None, 0, 1, 2))

                            def render(values):
                                facts = [forms[i].format(x=values[i]) for i in layout]
                                source = _read(scene, facts, values)
                                if [source[i] for i in range(4)] != values:
                                    raise ValueError("Wrong narrative binding")
                                if join is not None:
                                    right = facts.pop(join+1)
                                    if right.split()[0] not in {"I", *values}:
                                        right = right[0].lower()+right[1:]
                                    facts[join] = facts[join][:-1]+", and "+right
                                return " ".join([scene.lead, *facts])

                            a,b = names[first], names[second]
                            wording = style if not develop else (first+int(swap))%2
                            question = scene.roles[first][3+wording]
                            original = render(names)
                            if swap:
                                names[first],names[second] = b,a
                                alternate = render(names)
                                followup = question
                            else:
                                alternate = original
                                followup = scene.roles[second][3+wording]
                            if original not in seen and alternate not in seen:
                                seen.update((original,alternate))
                                yield original,question,a,b
                                yield alternate,followup,b,a
                                break
                        else:
                            raise ValueError("Repeated narrative")


def _build(scenes, seed, variants, develop):
    rng = Random(seed)
    rows = [row for scene in scenes for row in _contrasts(scene,rng,variants,develop)]
    if (len(rows) != len(scenes)*(64 if develop else 384)
            or len({(p.lower(),q.lower()) for p,q,_,_ in rows})!=len(rows)):
        raise ValueError("Missing or repeated narrative")
    return rows


def training():
    return _build(_TRAIN,3331,2,False)


def development():
    return _build(_DEVELOPMENT,3349,1,True)
