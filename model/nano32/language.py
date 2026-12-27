"""Authored contrasts. Vary facts, clause order and wording independently of answer position."""
from collections import Counter
from random import Random
import re

from model.nano11.sources import normal

PEOPLE = ("Adam Alice Amit Anna Ben Beth Bruno Carol Casey Chloe Claire Dan Dawn David Ella Emma Eric "
          "Evan Eva Frank Gail Grace Harry Helen Ian Jack Janet Jane Jason Jim Jo Jordan Josh Kate Kim "
          "Laura Leo Liam Lily Lucy Luis Luke Maria Mark Maya Max Mia Nina Noah Nora Omar Pam Paul Peter "
          "Priya Rachel Ravi Rita Rob Rosa Sam Sara Sean Simon Susan Tara Ted Tina Tom Uma Vera Will Zoe")
COLORS = "red orange yellow green blue purple white black brown gray pink violet silver gold turquoise navy"
PLACES = "Brook Hill Pine Lake Rose Harbor Castle Beach River Market Valley Green East West Temple Station"
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday"
# Each question is checked against the sentence containing the unique anchor.
DOMAINS = (
    (PEOPLE, "lamp sofa kettle piano bicycle door radio clock chair camera watch desk car truck fan stove",
     "The repair shop recorded four completed jobs.",
     ("{x} repaired the {y}.", "The {y} was fixed by {x}.", "It was {x} who got the {y} working again."),
     ("Who repaired the {y}?", "Who worked on the {y}?", "Which person fixed the {y}?", "Who handled the {y} repair?")),
    (PEOPLE, "key scarf bag umbrella watch ring phone wallet ticket coat bicycle jacket",
     "Four lost items have now been claimed by their owners.",
     ("The {y} belongs to {x}.", "{x} owns the {y}.", "It was {x} who claimed the {y}."),
     ("Who owns the {y}?", "Whose {y} was it?", "Who claimed the {y}?", "To whom does the {y} belong?")),
    (PEOPLE, "soup salad bread cake tea rice pasta coffee juice pie vegetables potatoes",
     "Everyone contributed one thing to the community supper.",
     ("{x} brought the {y}.", "The {y} came from {x}.", "We can thank {x} for bringing the {y}."),
     ("Who brought the {y}?", "Who supplied the {y}?", "Whose contribution was the {y}?", "Who provided the {y}?")),
    (PEOPLE, "violin guitar piano trumpet flute drum cello clarinet harp bass saxophone organ",
     "The performers each played one instrument at the concert.",
     ("{x} played the {y}.", "We heard {x} on the {y}.", "The {y} was played by {x}."),
     ("Who played the {y}?", "Who was on the {y}?", "Which performer played the {y}?", "Who did we hear on the {y}?")),
    (COLORS, "box cup door jacket bag umbrella shirt vase pen suitcase bench car boat lamp wall bicycle",
     "The inspector noted the color of each object before the sale.",
     ("The {y} was {x}.", "She described the {y} as {x}.", "Her report listed the {y} as {x}."),
     ("What color was the {y}?", "Which color describes the {y}?", "What was the color of the {y}?", "What shade was the {y}?")),
    (DAYS, "rehearsal workshop party concert festival meeting interview match tour race picnic dinner",
     "The events this week all start at noon.",
     ("The {y} takes place on {x}.", "On {x} we have the {y}.", "We scheduled the {y} for {x}."),
     ("When is the {y}?", "On which day is the {y}?", "What day was chosen for the {y}?", "Which day has the {y}?")),
    (PLACES, "airport stadium library theater museum zoo college gallery hospital factory university school",
     "Each bus makes exactly one stop on this express service.",
     ("Take the {x} bus to the {y}.", "The {y} is served by the {x} bus.", "The {x} bus stops at the {y}."),
     ("Which bus goes to the {y}?", "Which bus serves the {y}?", "What bus should I take to the {y}?", "Which bus stops at the {y}?")),
    ("linen wool cotton silk leather wood glass paper steel clay copper stone",
     "bird horse monkey tiger fox rabbit duck mouse bear sheep wolf fish",
     "Each animal in the art show was made of a different material.",
     ("The {y} was made from {x}.", "The artist used {x} for the {y}.", "We saw a {y} made of {x}."),
     ("What was the {y} made of?", "Which material was used for the {y}?", "What did the artist use for the {y}?", "What material formed the {y}?")),
    (PEOPLE, "first second third fourth fifth sixth seventh eighth ninth tenth",
     "Here are four confirmed places from the final race.",
     ("{x} came {y}.", "In {y} place was {x}.", "The runner in {y} place was {x}."),
     ("Who finished {y}?", "Who came in {y}?", "Which runner took {y} place?", "Who placed {y}?")),
    (PEOPLE, "window door gate stairs fireplace piano stage counter table desk fountain entrance",
     "The guests stayed in their seats during the performance.",
     ("{x} sat by the {y}.", "Beside the {y} was {x}.", "We seated {x} next to the {y}."),
     ("Who sat by the {y}?", "Who was next to the {y}?", "Which guest sat beside the {y}?", "Who was seated near the {y}?")),
    (PEOPLE, "rain forest sun ocean snow market bridge castle tower river park city",
     "In the gallery each artist exhibited exactly one painting.",
     ("{x} painted the {y}.", "The painting of the {y} was by {x}.", "We saw a picture of the {y} by {x}."),
     ("Who painted the {y}?", "Whose painting showed the {y}?", "Which artist depicted the {y}?", "Who made the picture of the {y}?")),
    ("safe basket drawer cupboard box trunk bag cabinet locker suitcase closet chest",
     "camera letter diary notebook watch key map receipt card scarf ring medal",
     "The list records where the missing items were found.",
     ("The {y} was in the {x}.", "Inside the {x} was the {y}.", "They found the {y} in the {x}."),
     ("Where was the {y}?", "Which place held the {y}?", "Where did they find the {y}?", "What contained the {y}?")),
)
FORMS = (
    "Here is a short account. {p}\n{q} Give the single word from the text.",
    "{q} Answer using one word from these notes.\nNotes: {p}",
    "Read the following and use just one word in your reply.\nText: {p}\nQuestion: {q}",
    "Find the answer to this question in the paragraph below. {q}\nParagraph: {p}\nOne word only.",
)


def check(facts, names, topic, answer, question):
    def present(word, text):
        return bool(re.search(r"\b"+re.escape(word)+r"\b",text,re.I))
    supporting = [s for s in facts if present(topic,s)]
    if (len(supporting)!=1 or not present(topic,question)
            or [name for name in names if present(name,supporting[0])] != [answer]
            or any(present(name,question) for name in names)):
        raise ValueError("Ambiguous or exposed source")


def associations():
    rng = Random(3211)
    for group,(people,objects,intro,clauses,questions) in enumerate(DOMAINS):
        for i in range(48):
            names = rng.sample(people.split(),4)
            topics = rng.sample(objects.split(),4)
            patterns = rng.choices(clauses,k=4)
            slot, swap = i%4, (i//4)%2
            other = (slot+1+i//8%3)%4
            # Exchanges preserve every non-target word. Question changes leave the passage intact.
            for changed in (False, True):
                values = names.copy()
                if changed and swap:
                    values[slot],values[other] = values[other],values[slot]
                facts = [fmt.format(x=x,y=y) for fmt,x,y in zip(patterns,values,topics,strict=True)]
                index = other if changed and not swap else slot
                target = names[other if changed else slot]
                topic = topics[index]
                paragraph = " ".join([intro,*facts])
                for j,fmt in enumerate(FORMS):
                    q = questions[(i//4+j+group)%4].format(y=topic)
                    check(facts,names,topic,target,q)
                    yield "evidence",fmt.format(p=paragraph,q=q)," "+target


def training():
    result = list(associations())
    if (len(result)!=4608 or len({normal(q) for _,q,a in result})!=4608
            or set(Counter(k for k,_,_ in result))!={"evidence"}):
        raise ValueError("Missing or repeated association")
    return result
