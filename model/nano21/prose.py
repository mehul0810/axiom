"""Additional precision filters on the verified 2.0 article training split."""
import json
import re
from urllib.parse import unquote

from model.nano20 import corpus


_CONTEXT = re.compile(
    r"^(?:he|she|it|his|her|hers|him|its|their|they|these|those|this|that|"
    r"we|you|our|there|here|some|most|another|others|many|both|such|"
    r"the (?:final|tournament|competition|event|show|movie|match|group|company|song|episode|"
    r"team|club|series|game|album|film)|"
    r"however|afterwards|then|also|later|prior|since then|in (?:his|her|their)|"
    r"when (?:he|she|they|it comes to)|the (?:first|next|last|second|other|same))\b",re.I)
_BAD = re.compile(
    r"[,;:]\s*[),;:]|\(\s*[,;:)]|\s[.,]|[()]\s*\(|\[[^]]*\]|"
    r"\b(?:according to|recently|this year|last year|next year|yesterday|tomorrow|"
    r"first person|secretary-general|click|read more|I|my|ours|we|you|your|see also|"
    r"voiced by|among others|guest starred|season finale|premiered|sponsored|market leader|"
    r"advertising|official site|on sale|music video|born|died|award|awards|album|"
    r"footballer|actor|actress|singer|career)\b|"
    r"^.{0,45}\b(?:he|she|his|her|him)\b",re.I)
_LINK = re.compile(r"\b(?:is|are|was|were|has|have|can|means|contains|uses|includes|"
                   r"comes|used|makes|made|called|known|lives|lived|found|became|"
                   r"started|began|built|located|created|formed|plays|wrote)\b",re.I)
_WORD = re.compile(r"[^\W_]+",re.UNICODE)


def eligible(url, text):
    if (not text or not text[0].isupper() or _CONTEXT.search(text) or _BAD.search(text)
            or not _LINK.search(text) or text.count('"')%2 or text.count("(")!=text.count(")")):
        return False
    if re.search(r"\ba (?:[aei]|o(?!ne\b))[a-z]+\b|\ban [bcdfgjklmnpqrstvwxyz][a-z]+",text):
        return False
    if text.count("“")!=text.count("”") or "''" in text:
        return False
    sentences = re.split(r"\. (?=[A-Z])", text)
    seen = []
    for sentence in sentences:
        if len(sentence.split())>47 or sentence.count(",")>=8:
            return False
        current = set(_WORD.findall(sentence.casefold()))
        if len(current) >= 6:
            if any(len(current & old) >= .8 * min(len(current),len(old)) for old in seen):
                return False
            seen.append(current)
    title = unquote(url.rsplit("/",1)[-1]).split("(")[0].casefold()
    words = set(_WORD.findall(title))-{"a","an","of","on","in","de","the","and","to","for","at","list"}
    # Require an article subject in the opening sentence. Skip fragments
    # which become intelligible only with the previous paragraph.
    opening = sentences[0]
    overlap = words.intersection(_WORD.findall(opening.casefold()))
    return any(word.isalpha() and len(word)>1 for word in overlap)


def approved(tok):
    with (corpus.DATA/corpus.FILES[0]).open() as f:
        for i,line in enumerate(f):
            url,ids = json.loads(line)
            if eligible(url,tok.decode(ids)):
                yield i
