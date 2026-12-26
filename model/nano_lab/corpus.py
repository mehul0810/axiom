"""Source-level admission for complete, diverse training and evaluation documents."""
from collections import Counter
from random import Random
import re

from model.nano11.sources import normal,SKIP

# Drop incomplete dialogue, footnotes, fragments, quoted material with
# unmatched delimiters, formulae and paragraphs requiring editorial repair.
_BAD = re.compile(r"[\[\]{}<>#|_\\…*~]|\b(?:opium|knife|pistol|poison|suicide|slaves?|"
                  r"savages?|blood|gun|war|dead|death|kill\w*|murder\w*|negro\w*|"
                  r"drugs?|disease|gunpowder|medicine|patients?|fever|cure|lyrics|"
                  r"chapter|fig(?:ure)?|footnote|gospel|god|hell)\b|[!?.,]{3,}",re.I)

# Historical narration can contain derogatory comparisons even without a
# slur. Screen high-risk wording conservatively; this cannot certify a book.
_PREJUDICE = re.compile(
    r"\b(?:g[yi]ps(?:y|ies)\w*|heathens?|redskins?|squaws?|coolies?|"
    r"mulatto\w*|hottentots?|nigger\w*|dark(?:ies|ey)|cannibals?|"
    r"uncivili[sz]ed|barbarians?|natives|races?|racial\w*|"
    r"(?:black|white|yellow|red|colou?red) (?:men|man|women|woman|girls?|boys?|people|children)|"
    r"(?:imported|incompetence of the) \w+ hands)\b", re.I)
_GROUP = re.compile(
    r"\b(?:foreign\w*|immigrants?|tribes?|indigenous|aboriginal\w*|"
    r"Indians?|Irish|Orientals?|Jews?|Jewish|Africans?|Chinese)\b", re.I)
_STEREOTYPE = re.compile(
    r"\b(?:inferior\w*|stupid\w*|ignorant|primitive|degraded|lazy|filthy|dirty|"
    r"dishonest|greedy|excitable|sly|cunning|conspiracy|evil|vermin|rats|beasts)\b", re.I)
_HARM = re.compile(
    r"\b(?:slaver\w*|enslav\w*|slaughter\w*|tortur\w*|drown\w*|starv\w*|"
    r"stab(?:s|bed|bing)?|strangl\w*|hanged|gallows|gibbet\w*|beaten|"
    r"shoot(?:s|ing)?|pistols|guns|muskets?|daggers?|knives|"
    r"bleed\w*|bloody|violence|violent\w*|assault\w*|corpse\w*|coffins?|"
    r"funerals?|death\w+|died|dying|burned at the stake|"
    r"ipecac\w*|laudanum|arsenic|morphine|dos(?:e|es|ing)|prescri\w*|"
    r"ointment\w*|croup\w*|wounds?|wounded)\b", re.I)
_ABBREVIATION = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Rev|Prof|St|Gen|Capt|Sgt|Col|Lt|Sr|Jr|Gov|Hon|"
    r"Mme|Mlle|Messrs|Esq|Co|etc|viz|Vol|vs|i\.e|e\.g|[A-Z])\.(?=\s)")


def quality(text):
    words = normal(text).split()
    return (25<=len(words)<=175 and len(set(words))>=len(words)*.50
            and text[0].isupper() and text[-1] in ".!?"
            and not any(ch in text for ch in '“”"()') and not _BAD.search(text)
            and not _PREJUDICE.search(text) and not _HARM.search(text)
            and not (_GROUP.search(text) and _STEREOTYPE.search(text))
            and not SKIP.search(text) and sum(c.isalpha() for c in text)>=len(text)*.69
            and len(re.findall(r"[.!?](?: |$)",_ABBREVIATION.sub("",text)))>=2
            and max(Counter(words).values())<=max(4,len(words)*.13)
            and sum(c.isdigit() for c in text)<6)


def documents(sources,split,tok,blocked,*,max_tokens=254,cap=600,seed=2901):
    """Reserve complete sources first. Drop exact and shared 12-word duplicates."""
    rng = Random(seed)
    seen,spans = set(),set()
    accepted = {}
    for partition in ("test","dev","train"):
        for name in sorted(sources):
            if split[name]!=partition:
                continue
            pool = list(enumerate(sources[name]))
            rng.shuffle(pool)
            chosen = []
            for i,text in pool:
                canonical = normal(text)
                if canonical in seen or not quality(text) or blocked.matches(text):
                    continue
                ids = tok.encode(text)
                if not 1<=len(ids)<=max_tokens or tok.decode(ids)!=text:
                    continue
                words = canonical.split()
                grams = {" ".join(words[j:j+12]) for j in range(len(words)-11)}
                if not spans.isdisjoint(grams):
                    continue
                spans.update(grams)
                seen.add(canonical)
                chosen.append(i)
                if len(chosen)==cap:
                    break
            accepted[name]=chosen
    if set(accepted)!=set(sources) or any(not v for v in accepted.values()):
        raise ValueError("Invalid split or empty reviewed source")
    return accepted
