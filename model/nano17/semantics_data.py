"""Generate paired, independently replayed scenes and fit a sparse evidence reader."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from random import Random
import re

from . import semantic

SEED = 1719
# Each noun inventory is disjoint. The checker recognizes only these literal
# rendered spans, never an unlabeled extraction from arbitrary prose.
_BANK = {
    "p": "Davin Keziah Mira Nigel Lenora Joel Kenji Beth Ezra Paolo Yasmin Fern Linus Zara Jaya Malik",
    "g": "Osprey Falcon Titan Orchid Arrow Nightingale Diamond Tulip Topaz Quartz",
    "c": "Torvessa Brinwick Glissora Cinderton Hedrelle Poldon Flarick Welvoria Bellinor Keldham",
    "n": "Kedria Olana Westra Norvia Ardenia Galden Belis Carova Antria Darvia",
    "l": "Kedric Olani Westran Norvic Ardenish Galdeni Belian Carovan Antric Darvic",
    "j": "cook pilot singer carpenter soldier weaver accountant nurse actor gardener",
    "i": "wallet compass flute kettle scarf badge book umbrella necklace suitcase",
    "k": "locker drawer chest bag safe cabinet basket crate cupboard box",
    "r": "lounge pantry workshop attic office library cellar kitchen bedroom hallway",
    "f": "red grey amber brown yellow black white orange violet silver",
    "b": "Aster Inland Brightwater Starling Vanguard Solace Westfield Thistle Evermore Glade",
    "s": "science geography history literature design mathematics economics music art physics",
    "o": "Sundial Alden Summit Paragon Minerva Horizon Pinnacle Beacon Alpine Linden",
    "d": "Pepper Puddle Toto Pip Ginger Rex Spots Rusty Bingo Snowy",
}
# Predicate orientation is relative to the canonical edge in a semantic scene.
_PRED = {
    "member": "joins|joined|joined team|is on|is on team|is a member of|plays for|plays for team|represents",
    "leader": "is led by|is captained by|is managed by|is coached by|is headed by",
    "-leader": "leads|manages|coaches|captains|is the captain of|is captain of|is the leader of|is the manager of",
    "work": "works for|works at|is employed by|is employed at|is an employee of",
    "place": "is in|was in|lives in|resides in|is based in|is located in|is headquartered in|has its headquarters in|operates in|is inside|lies in|is kept in|is stored in|is found in|stays in|sleeps in|starts in|begins in|started in|began in|is from|comes from|is placed in",
    "-place": "contains|houses",
    "country": "is in the country of|is a city in|is a town in|is part of the country of|is the capital of|lies within|belongs to the country of",
    "-country": "has its capital in",
    "color": "is|wears|wears the color|uses the color|wears the colour|is colored|is coloured|plays in|dresses in",
    "job": "is a|is an|works as a|works as an|is employed as a|is employed as an|serves as a|serves as an",
    "language": "speaks|has the official language",
    "writer": "was written by|was authored by|was created by",
    "-writer": "wrote|authored|created|designed|is the author of",
    "mentor": "studies under|is taught by|is mentored by|reports to",
    "-mentor": "mentors|is the teacher of|is the mentor of",
    "subject": "teaches|is a teacher of|studies|enjoys|likes|prefers|loves",
    "pet": "has a dog named|has a cat named|has a pet named|owns a dog called|owns a cat called|has a dog called|has a cat called|owns a pet called|owns a pet named|owns a dog named|owns a cat named",
    "own": "has|had|holds|held|carries|carried|owns|starts with|begins with|started with|began with|is holding|is carrying|was holding|was carrying",
    "give": "gives|gave|passes|passed|hands|handed|transfers|transferred|passes on|passed on|hands over|handed over",
    "receive": "receives|received|accepts|accepted",
    "swap": "swap|trade|exchange|switch|swapped|traded|exchanged|switched",
    "move": "moves|moved|goes|went|walks|walked|travels|traveled|heads|headed|enters|entered",
}
_FORMS = {role: phrases.split("|") for role, phrases in _PRED.items()}
_LEX = {word: role for role, phrases in _FORMS.items() for word in phrases}
if sum(map(len, _FORMS.values())) != len(_LEX):
    raise ValueError("Ambiguous predicate supervision")

# Paths with a leading minus traverse the printed relation in reverse.
_SCENES = [
    ("pgfp", "0 member 1,1 color 2,1 leader 3",
     [(0,"member",1,"Which team is @ on|Which team did @ join|Which team does @ play for"),
      (1,"-member",0,"Who joined @|Who plays for @|Who is a member of @"),
      (1,"leader",3,"Who leads @|Who is the captain of @|Who manages @"),
      (1,"color",2,"What color does @ wear|What is the colour of @|Which color does @ use"),
      (0,"member/color",2,"What color does @ wear|Which colour does @'s team use|What color is @'s team|What color is worn by @"),
      (0,"member/leader",3,"Who leads @'s team|Who is the captain of @'s team|Who coaches @|Who is @'s manager"),
      (2,"-color/-member",0,"Who wears @|Who plays on the @ team"),
      (3,"-leader/color",2,"What color does the team led by @ wear")]),
    ("pocn", "0 work 1,1 place 2,2 country 3",
     [(0,"work",1,"Where does @ work|Which company employs @|Who does @ work for|What is @'s employer"),
      (1,"-work",0,"Who works for @|Who is employed by @"),
      (1,"place",2,"Where is @ based|In which city is @ located|Which city is home to @|Where is @"),
      (0,"work/place",2,"In which city is @'s company located|Where is @'s employer based|What city is @'s company in|Where is the company that employs @ located"),
      (0,"work/place/country",3,"Which country is home to @'s employer|In what country is @'s employer based"),
      (2,"-place/-work",0,"Who works for the company in @|Who works for the firm based in @")]),
    ("pcnl", "0 place 1,1 country 2,2 language 3",
     [(0,"place",1,"Where does @ live|What city does @ live in|Where is @ from|Which town is @ in"),
      (1,"-place",0,"Who lives in @|Who comes from @|Who lives in the city of @"),
      (1,"country",2,"What country is @ in|Where is @ located|Which country contains @"),
      (0,"place/country",2,"Which country does @ live in|What country is @ in|In which country does @ reside"),
      (2,"language",3,"Which language is spoken in @|What language does @ speak"),
      (0,"place/country/language",3,"What language is spoken in @'s country"),
      (1,"country/language",3,"What language is spoken in the country containing @")]),
    ("pifj", "0 own 1,1 color 2,0 job 3",
     [(0,"-holder",1,"What does @ have|What does @ hold|Which item belongs to @|What is @ carrying"),
      (1,"holder",0,"Who owns the @|Who holds the @|Who has the @|Who is carrying the @"),
      (0,"job",3,"What is @'s job|What is @'s profession|What does @ do for work|What does @ work as"),
      (3,"-job",0,"Who is the @|Who works as a @"),
      (1,"holder/job",3,"What is the job of the person holding the @|What does the owner of the @ do for work"),
      (0,"-holder/color",2,"What color is @'s item|Which colour is the object held by @"),
      (2,"-color/holder",0,"Who has the @ item|Who holds the @ object"),
      (3,"-job/-holder",1,"What does the @ own|Which item is held by the @")]),
    ("ikrf", "0 place 1,1 place 2,1 color 3",
     [(0,"place",1,"What contains the @|Which container is the @ in|Where is the @ kept|What holds the @"),
      (1,"place",2,"Which room contains the @|Where is the @|What room is the @ in"),
      (0,"place/place",2,"What room is the @ in|Which room is the @ in|Which room contains the @|Where is the container holding the @"),
      (1,"-place",0,"What is inside the @|What does the @ contain|What is in the @"),
      (0,"place/color",3,"What color is the container holding the @|What is the colour of the container with the @"),
      (3,"-color/-place",0,"What is inside the @ container")]),
    ("bpc", "0 writer 1,1 place 2",
     [(0,"writer",1,"Who wrote @|Who is the author of @|Who created @|Who designed @"),
      (1,"-writer",0,"What did @ write|What did @ create|Which book was written by @"),
      (0,"writer/place",2,"Where does the author of @ live|Which city is the writer of @ from|Where is @'s creator based"),
      (2,"-place/-writer",0,"Which book was written by the person living in @")]),
    ("ppsc", "0 mentor 1,1 subject 2,1 place 3",
     [(0,"mentor",1,"Who teaches @|Who taught @|Who is @'s teacher|Who mentors @|Who does @ report to"),
      (1,"-mentor",0,"Who studies under @|Who reports to @"),
      (1,"subject",2,"What does @ teach|Which subject does @ study|What does @ like|What does @ enjoy|What is @'s favorite subject"),
      (0,"mentor/subject",2,"What subject does @'s teacher teach|What does @'s mentor like|Which subject is taught by the teacher of @"),
      (0,"mentor/place",3,"Where does @'s teacher live|What city is @'s mentor in"),
      (2,"-subject",1,"Who teaches @|Who likes @"),
      (2,"-subject/-mentor",0,"Who studies under the teacher of @")]),
    ("pdfr", "0 pet 1,1 color 2,1 place 3",
     [(0,"pet",1,"What is the name of @'s pet|What is @'s dog called|What is @'s cat named"),
      (1,"-pet",0,"Who owns @|Whose pet is @"),
      (0,"pet/color",2,"What color is @'s dog|Which colour is @'s cat"),
      (0,"pet/place",3,"Where is @'s pet|Where does @'s dog sleep|Which room is @'s cat in"),
      (2,"-color/-pet",0,"Who owns the @ pet")]),
]

_ACTIONS = [
    ("piipp", "0 own 1,3 own 2,0 swap 3,3 give 4 1",
     [(1,"holder",4,"Who has the @ now|Who holds the @ at the end"),
      (4,"-holder",1,"What is @ carrying|Which item does @ hold now"),
      (0,"-holder",2,"What does @ have at the end|What item did @ end up with"),
      (0,"-holder",1,"What did @ start with|Which item did @ originally have"),
      (2,"holder",0,"Who ended up with the @|Who holds the @ now")]),
    ("pir", "0 own 1,0 place 2",
     [(1,"holder/place",2,"Where is the @|Which room is the @ in|Where is the person carrying the @"),
      (0,"place",2,"Where is @ now|Which room is @ in"),
      (0,"-holder",1,"What is @ carrying|What does @ hold")]),
    ("pcn", "0 place 1,1 place 2",
     [(0,"place/place",2,"What country does @ live in|Which country is @ in"),
      (1,"place",2,"What country is @ in|Which country contains @"),
      (0,"place",1,"Which city does @ live in|Where does @ live")]),
    ("pipp", "0 own 1,0 give 2 1,3 receive 2 1",
     [(1,"holder",3,"Who has the @ now|Who is holding the @|Who ended up with the @"),
      (3,"-holder",1,"What does @ hold|What item does @ have now"),
      (1,"holder",0,"Who originally had the @|Who held the @ first"),
      (1,"holder",2,"Who previously held the @|Who was the previous holder of the @")]),
    ("prrr", "0 place 1,0 move 2 1,0 move 3 2",
     [(0,"place",3,"Where is @ now|Where did @ end up|Which room is @ in now"),
      (0,"place",1,"Where was @ originally|Where did @ start"),
      (0,"place",2,"Where was @ previously|What was @'s previous location")]),
]
_WORDS = {k: v.split() for k,v in _BANK.items()}
_NOUNS = {name for values in _WORDS.values() for name in values}
_VOCAB = "|".join(sorted(_NOUNS, key=len, reverse=True))
_CLAUSE = re.compile(rf"({_VOCAB}) (.+?) (?:the )?({_VOCAB})(?: (to|from) ({_VOCAB}))?")
_SWAP = re.compile(rf"({_VOCAB}) and ({_VOCAB}) (.+?) items")
_MOTION = re.compile(rf"({_VOCAB}) (.+?) (?:from the ({_VOCAB}) to the |to the |the )({_VOCAB})")
_INITIAL = {"first","start","originally"}
_PREVIOUS = {"previously","previous"}


def _options(role, kind, question):
    """Respect noun types and verb senses when selecting a surface form."""
    sense = question.casefold()
    if role == "place":
        if kind in ("prrr","pir"):
            return ["is in"] if kind == "pir" else ["is in","starts in","begins in"]
        if kind == "ikrf":
            return ["is in","is inside","is kept in","is placed in","is found in","-contains","-houses"]
        if kind == "pdfr":
            return ["sleeps in"] if "sleep" in sense else ["is in","stays in","sleeps in"]
        if kind == "pocn":
            return ["is based in","is located in","is headquartered in","has its headquarters in","is in"]
        if "from" in sense:
            return ["is from","comes from"]
        return ["lives in","resides in"]
    if role == "job":
        return ["is a","works as a","is employed as a","serves as a"]
    if role == "color":
        if kind == "pgfp":
            return ["wears","wears the color","wears the colour","uses the color","plays in","dresses in"]
        return ["is","is colored","is coloured"]
    if role == "language":
        return ["has the official language","speaks"]
    if role == "work":
        return ["works at","works for","is employed by","is employed at","is an employee of"]
    if role == "leader":
        if "coach" in sense:
            return ["-coaches","is coached by"]
        if "manager" in sense or "manages" in sense:
            return ["-manages","-is the manager of","is managed by"]
        if "captain" in sense:
            return ["-captains","-is the captain of","-is captain of","is captained by"]
        return ["is led by","-leads","-is the leader of","is headed by"]
    if role == "mentor":
        if "report" in sense:
            return ["reports to"]
        if "mentor" in sense:
            return ["is mentored by","-mentors","-is the mentor of"]
        return ["is taught by","studies under","-is the teacher of"]
    if role == "writer":
        if "design" in sense:
            return ["-designed"]
        if "creat" in sense:
            return ["-created","was created by"]
        return ["was written by","was authored by","-is the author of","-wrote","-authored"]
    if role == "subject":
        if any(w in sense for w in ("like","enjoy","favorite")):
            if "favorite" in sense:
                return ["prefers"]
            return ["enjoys","likes","loves"]
        if "study" in sense:
            return ["studies"]
        return ["teaches","is a teacher of"]
    if role == "pet":
        return [v for v in _FORMS[role] if all(w not in sense or w in v for w in ("cat","dog"))]
    if role == "move":
        return ["moves","goes","walks","travels","enters","heads"]
    if role == "give":
        return ["gives","passes","hands","transfers","passes on","hands over"]
    if role == "receive":
        return ["receives","accepts"]
    if role == "member":
        if "join" in sense:
            return ["joined","joined team"]
        return ["plays for","plays for team"] if "play" in sense else ["joins","is on","is on team","is a member of","plays for","plays for team","represents"]
    if role == "own":
        if kind == "pir":
            return ["holds","carries","is holding","is carrying"]
        if kind == "pifj":
            if "own" in sense or "belongs" in sense:
                return ["owns"]
            if "carr" in sense:
                return ["carries","is carrying"]
            return ["holds","is holding"]
        return ["has","holds","starts with","begins with","is holding","carries","is carrying"]
    if role == "swap":
        return ["swap","exchange","trade","switch"]
    return _FORMS[role] + ["-"+v for v in _FORMS.get("-"+role, ())]


def _read(fact):
    """Extract actors, predicate span and any event argument from printed evidence."""
    fact = fact.removeprefix("The ")
    if match := _SWAP.fullmatch(fact):
        a,b,v = match.groups()
        if _LEX[v] != "swap":
            raise ValueError("Incorrect exchange")
        return a, v, b, None
    if match := _MOTION.fullmatch(fact):
        a,v,origin,b = match.groups()
        if _LEX.get(v) == "move":
            return a, v, b, origin
    a, v, noun, prep, recipient = _CLAUSE.fullmatch(fact).groups()
    if prep:
        if _LEX[v] != {"to":"give", "from":"receive"}[prep]:
            raise ValueError("Wrong transfer direction")
        return a, v, recipient, noun
    return a, v, noun, None


def _verify(prompt, form, anchor, route, expected, evidence):
    """Recover answers independently via inventory sets and relational projection."""
    pieces = [p.strip() for p in re.split(r"[.;?\n]",prompt) if p.strip()]
    question = form.replace("@", anchor)
    pieces.remove(question)
    # Complete, ordered evidence and no unknown extra sentences.
    facts = [s for s in pieces if s not in ("Answer briefly", "Return only the answer")]
    if facts != evidence or prompt.count(question+"?") != 1:
        raise ValueError("Unverifiable printed query or evidence")
    inventories = defaultdict(set)
    history, edges, labels = defaultdict(list), set(), []
    for fact in facts:
        a, verb, b, obj = _read(fact)
        role = _LEX[verb]
        labels.append((verb, role))
        if role.startswith("-"):
            a,role,b = b,role[1:],a
        if role == "own":
            if history[b]:
                raise ValueError("Duplicated object")
            inventories[a].add(b)
            history[b].append(a)
        elif role == "swap":
            if a == b or not inventories[a] or not inventories[b]:
                raise ValueError("Invalid exchange")
            inventories[a],inventories[b] = inventories[b],inventories[a]
            for person in (a,b):
                for item in inventories[person]:
                    history[item].append(person)
        elif role in ("give","receive"):
            sender,recipient = (a,b) if role == "give" else (b,a)
            if sender == recipient or obj not in inventories[sender]:
                raise ValueError("Incorrect transfer")
            inventories[sender].remove(obj)
            inventories[recipient].add(obj)
            history[obj].append(recipient)
        elif role == "move":
            if not history[a] or b == history[a][-1] or obj and history[a][-1] != obj:
                raise ValueError("Impossible movement")
            history[a].append(b)
        elif role == "place":
            history[a].append(b)
        else:
            edges.add((a,role,b))
    terms = set(question.casefold().split())
    for key, trace in history.items():
        index = 0 if terms & _INITIAL else (-2 if terms & _PREVIOUS and len(trace)>1 else -1)
        role = "holder" if key in _WORDS["i"] and trace[-1] in _WORDS["p"] else "place"
        edges.add((key,role,trace[index]))
    answers = {anchor}
    for step in route:
        answers = {target for x,r,y in edges for source,rel,target in ((x,r,y),(y,"-"+r,x))
                   if rel == step and source in answers}
        if len(answers) != 1:
            raise ValueError("Ambiguous evidence path")
    if answers != {expected}:
        raise ValueError("Projected evidence does not entail the label")
    query = semantic._WORD.findall(form.replace("@","").casefold())
    return query, edges, labels


_PAST = dict(zip(
    "has|holds|carries|starts with|begins with|is holding|is carrying|swap|exchange|trade|switch|gives|passes|hands|transfers|passes on|hands over|receives|accepts|is in|starts in|begins in|moves|goes|walks|travels|enters|heads".split("|"),
    "had|held|carried|started with|began with|was holding|was carrying|swapped|exchanged|traded|switched|gave|passed|handed|transferred|passed on|handed over|received|accepted|was in|started in|began in|moved|went|walked|traveled|entered|headed".split("|"),
    strict=True))


def _pair(rng, scene):
    kind, program, choices = scene
    source, path, destination, forms = rng.choice(choices)
    form = rng.choice(forms.split("|"))
    route = tuple(path.split("/"))
    available = {k:rng.sample(v,len(v)) for k,v in _WORDS.items()}
    names = [available[k].pop() for k in kind]
    operations = []
    past = kind in {"pipp","piipp","prrr"} and rng.randrange(2)
    for statement in program.split(","):
        a, role, b, *extra = statement.split()
        v = rng.choice(_options(role, kind, form))
        if kind == "pcn" and a == "1":
            v = rng.choice(["is in","is located in","lies in"])
        if past:
            v = _PAST[v]
        if v.startswith("-"):
            a,b,v = b,a,v[1:]
        operations.append((int(a),v,int(b),int(extra[0]) if extra else None))
    if scene in _SCENES:
        rng.shuffle(operations)
    first = rng.randrange(2)
    sep = rng.choice([". ",". ",".\n","\n"])
    for i in range(2):
        if i:
            names[destination] = available[kind[destination]].pop()
        facts = []
        for left,v,right,idx in operations:
            a,b = names[left], names[right]
            role = _LEX[v]
            if role == "swap":
                s = f"{a} and {b} {v} items"
            elif role in ("give","receive"):
                prep = "to" if role == "give" else "from"
                s = f"{a} {v} the {names[idx]} {prep} {b}"
            elif role == "move":
                prep = " " if v in ("enters","entered") else " to "
                s = f"{a} {v}{prep}the {b}"
                if v in {"walks","walked","moves","moved","goes","went"} and left == 0:
                    s = f"{a} {v} from the {names[idx]} to the {b}"
            else:
                article = "the " if kind[right] in "ikr" else ""
                if role == "job" and b[0] in "aeiou":
                    v += "n"
                s = f"{a} {v} {article}{b}"
                if kind[left] in "ikr":
                    s = "The "+s
            facts.append(s)
        anchor, answer = names[source], names[destination]
        text = sep.join(facts)+"."
        question = form.replace("@",anchor)+"?"
        prompt = ("Answer briefly. "+question+" "+text if first
                  else text+" "+question+" Return only the answer.")
        query,edges,labels = _verify(prompt, form, anchor, route, answer, facts)
        yield prompt, answer, query, anchor, route, edges, labels


def _development():
    # Novel names, arrangements and paraphrases. No generated prompts are read
    # back at inference. Report misses separately from false assertions.
    return [
        ("Tuli joined team River. River wears lilac. River is led by Sage. What color does Tuli's team wear?", "lilac"),
        ("Liza holds the cap. Liza gave it to Allen. Allen handed it to Delia. Who now holds the cap?", "Delia"),
        ("What did Tess start with? Tess had a cup. Emma had a bowl. Tess and Emma swapped items.", "cup"),
        ("Ross is employed by Sandal. Sandal is based in Lerick. What city does Ross work in?", "Lerick"),
        ("Who taught Hugo? Hugo is taught by Naya. Naya teaches botany.", "Naya"),
        ("Where is Alice now? Alice walked from the garage to the porch.", "porch"),
        ("Who has the violin? Lee has the flute. Lee passed the violin to Kai. Kai handed it to Uma.", "Uma"),
        ("Pax wrote Windward. Pax lives in Keldon. In which city does the author of Windward live?", "Keldon"),
        ("The spoon is in the trunk. The trunk is inside the cabin. Which room is the spoon in?", "cabin"),
        ("Who has the coin? Otto held the coin. Otto passed the coin to Lea. Lea gave it to Leni.", "Leni"),
        ("What item does Hugh have? Hugh holds a pen. Hugh holds a brush.", None),
        ("Aldo lives in Orin. Who wrote Orin?", None),
        ("Greer had the comb. Greer never passed the comb to Sal. Who has it?", None),
        ("Mila joined Opal. Opal wears white. What country does Mila live in?", None),
    ]


def _normal(s):
    return " ".join(s.casefold().split())


def _fit(rows, rng):
    emissions = defaultdict(Counter)
    positives = defaultdict(set)
    training = set()
    for _, _, query, anchor, target, edges, labels in rows:
        for verb, role in labels:
            emissions[verb][role] += 1
        cues = tuple(sorted(set(query) - semantic._NOISE))
        positives[cues].add(target)
        choices = tuple(sorted({p for p,_ in semantic.paths(edges,anchor)}))
        if target not in choices:
            raise ValueError("Missing verified target")
        training.add((cues,target,choices))
    routes = sorted(set.union(*positives.values()))
    # Deduplicate identical feature vectors across counterfactual twins.
    # Add cross-scene negatives to teach the model when no answer is present.
    examples = []
    comparisons = []
    allowed = defaultdict(set)
    for cues,target,choices in sorted(training):
        for word in cues:
            allowed["/".join(target)].add(word)
        for p in choices:
            if p != target:
                comparisons.append((tuple(semantic.features(cues,target)), tuple(semantic.features(cues,p))))
        negatives = sorted(set(choices).union(rng.sample(routes,8)) - positives[cues])
        for sign,route in [(1,target)]+[(-1,p) for p in negatives]:
            examples.append((sign,tuple(semantic.features(cues,route))))
    weights = Counter()
    averaged = Counter()
    for _ in range(12):
        rng.shuffle(examples)
        for sign,features in examples:
            if sign*sum(weights[w] for w in features) < 2:
                for key in features:
                    weights[key] += sign
        rng.shuffle(comparisons)
        for correct,other in comparisons:
            if sum(weights[w] for w in correct) - sum(weights[w] for w in other) < 4:
                weights.update(correct)
                weights.subtract(other)
        averaged.update(weights)
    return {
        "rank": {k:round(v/12,5) for k,v in averaged.items() if v},
        "verbs": {v:[next(iter(c)),sum(c.values())] for v,c in emissions.items() if len(c)==1 and sum(c.values())>=2},
        "routes": {p:sorted(cues) for p,cues in allowed.items()},
    }


def train(held, folder):
    rng = Random(SEED)
    development = _development()
    seen = {_normal(q) for q,_ in development}
    digest = sha256()
    rows = []
    counts = Counter()
    rejected = 0
    for scene in _SCENES+_ACTIONS:
        goal = 320
        for _ in range(4*goal):
            pair = list(_pair(rng,scene))
            keys = {_normal(p) for p,*_ in pair}
            if len(keys) != 2 or pair[0][1] == pair[1][1]:
                raise ValueError("Unchanged pair")
            if keys & seen or any(held.matches(k) for k in sorted(keys|{_normal(row[1]) for row in pair})):
                rejected += 1
                continue
            seen.update(keys)
            for prompt,answer,q,anchor,route,edges,labels in pair:
                payload = [prompt,answer,q,anchor,route,sorted(edges),labels]
                digest.update(json.dumps(payload,sort_keys=True).encode()+b"\n")
            rows.extend(pair)
            counts[scene[0]] += 2
            if counts[scene[0]] == 2*goal:
                break
        else:
            raise ValueError("Insufficient verified pairs")
    model = _fit(rows,rng)
    dest = folder / "semantic.json"
    with dest.open("x") as f:
        json.dump(model,f,sort_keys=True,separators=(",",":"))
    model = json.loads(dest.read_text())
    dev = Counter(total=0,correct=0,wrong=0,abstained=0,excluded=0)
    devhash = sha256()
    for prompt,expected in development:
        if held.matches(_normal(prompt)):
            dev["excluded"] += 1
            continue
        answer = semantic.predict(model,prompt)
        devhash.update(json.dumps([prompt,expected,answer]).encode()+b"\n")
        dev["total"] += 1
        dev["correct" if answer==expected else "abstained" if answer is None else "wrong"] += 1
    return dict(seed=SEED, rows=len(rows), pairs=len(rows)//2, counts=dict(counts),
                rejected_pairs=rejected, sha256=digest.hexdigest(), dev=dict(dev),
                dev_sha256=devhash.hexdigest(), weights_sha256=sha256(dest.read_bytes()).hexdigest(),
                verbs=len(model["verbs"]), routes=len(model["routes"]), features=len(model["rank"]))
