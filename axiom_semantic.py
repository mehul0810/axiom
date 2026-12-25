"""Bounded local schedule proposals. Model replies are data, never expressions."""
import re

from axiom_plans import schedule

LIMIT = 64
_SYSTEM = """Extract a whole-project earliest-finish schedule. Output only one row per task as LETTER:MINUTES:PARENTS. PARENTS is the uppercase letters of direct prerequisites concatenated, or - for no prerequisites. Use the stated duration, never a finish time. If any task lacks a duration or the question is not a complete finish-to-start schedule with unlimited workers, output UNKNOWN. No commentary.
Example: P takes 8 minutes. Q lasts 7 minutes. R runs for 2 minutes once both finish.
P:8:-
Q:7:-
R:2:PQ"""


def propose(model, tokenizer, generate, planner, text):
    from axiom.runtime.backend import encode_chat
    plan = planner(LIMIT)
    plan.check()
    ids = encode_chat(tokenizer, [dict(role="system", content=_SYSTEM),
                                  dict(role="user", content=text)], enable_thinking=False)
    if len(ids) + LIMIT > 2048:
        return ""
    stream = generate(model, tokenizer, prompt=ids, max_tokens=LIMIT,
                      prefill_step_size=min(128, plan.prefill_step_size))
    reply, finish = "", None
    try:
        for event in stream:
            reply += event.text
            finish = event.finish_reason
            if len(reply) > 128:
                return ""
    finally:
        stream.close()
    return reply.strip() if finish == "stop" else ""


_LABEL = re.compile(r"\b[A-Z]\b")
_RELATION = re.compile(
    r"\b(?:(?P<forward>before|precedes?|unlocks?|enables?|prerequisite for|followed by|then|"
    r"gives? way to|must be complete for)|"
    r"(?P<reverse>after|until|once|when|upon|depends? (?:on|upon)|follows?|awaits?|waits? for|"
    r"requires?|needs?|blocked by|contingent on|following|on completion of|as soon as))\b", re.I)
_EXCLUDED = re.compile(
    r"\b(?:or|either|unless|except|if|skip|optional|only one|one (?:worker|machine|person)|single|"
    r"latest|deadline|remaining|left|shorter|longer|shortest task|difference|sum|labor|total work|"
    r"overhead|break|delay|pause|gap|lag|staggered|setup|cleanup|extra|additional|partly|"
    r"partial\w*|halfway|midway|midpoint|fraction|percent|quarter|in series|succeed\w*|"
    r"same (?:person|worker|machine|operator|crew|team|equipment|station)|resource conflict|"
    r"sequential\w*|serial\w*|without|not|never|repeat\w*|twice|half|each time|"
    r"forbidden|indeterminate|unrecorded|unlisted|omitted|unspecified|unknown|noted later|instead|unavailable|no overlap|next|subsequent\w*|subsequently|later|"
    r"right afterwards?|before starting the project|one at a time|at most|at least|not enough)\b", re.I)


def _bindings(text, slots):
    """Require one locally attributable duration for every named task."""
    durations = {}
    for slot in slots:
        prefix = text[:slot.start()]
        left = re.search(r"\b([A-Z])\b[ (:,]*(?:[a-z]+[ ,]+){0,5}$", prefix)
        right = re.match(r" (?:[a-z]+ ){0,2}([A-Z])\b", text[slot.end():])
        if not left and not right:
            return None
        if left and _RELATION.search(re.sub(r"\b(?:needs|requires)\s*$", "", left[0])):
            return None
        name = (left or right)[1]
        if name in durations:
            return None
        durations[name] = int(slot[1])
    return durations if set(_LABEL.findall(text)) == durations.keys() else None


def _evidence(text):
    """Check direction and coverage against explicit relations, independent of model output."""
    edges, roots = set(), set()
    # Strip duration declarations before checking relationship scope.
    text = re.sub(r"\b([A-Z]) (?:needs|requires|takes|lasts|runs for) \d+[- ](?:minutes?|mins?)\b", r"\1", text)
    text = re.sub(r"\b(?:to be finished|complete) before (?:it starts|starting)\b", "complete", text)
    text = re.sub(r"\bat once\b", "together", text, flags=re.I)
    text = re.sub(r"\b(?:and|but) (?=[A-Z] (?:depends|waits|follows|requires|needs|must)\b)", ". ", text)
    text = re.sub(r"\b(?:and|but) (?=[A-Z] (?:can|may) (?:start|begin) (?:only )?(?:after|when|once))", ". ", text)
    previous = set()
    for clause in re.split(r"[.;?!]", text):
        if not clause.strip():
            continue
        if len(previous) == 1:
            clause = re.sub(r"^\s*Then (?=[A-Z]\b)", next(iter(previous)) + " before ", clause)
            clause = re.sub(r"^(\s*(?:After|When|Once) )it (?=ends|finishes)", r"\1" + next(iter(previous)) + " ", clause)
        if len(previous) == 2:
            clause = re.sub(r"\bboth (?=(?:to )?(?:finish|end|complete)\b)", " and ".join(sorted(previous)) + " ", clause)
        labels = set(_LABEL.findall(clause))
        previous = labels
        relations = list(_RELATION.finditer(clause))
        if not relations:
            # Do not silently discard a second relation written with an
            # unfamiliar verb. Plain declarations may enumerate several jobs.
            if len(labels) > 1:
                span = list(_LABEL.finditer(clause))
                between = clause[span[0].end():span[-1].start()]
                if not re.fullmatch(r"(?:[ ,]|and |[A-Z]\b)+", between):
                    return None
            if re.search(r"\b(?:start\w*|begin\w*|ready|run\w*)\b.*\b(?:now|together|immediately|zero|at once|in parallel|simultaneously)\b", clause, re.I):
                roots.update(labels)
            if re.search(r"\b(?:prerequisite|blocks?|wait|precedence|must|dependent|cannot|only (?!\w+ rules)|"
                         r"predecessor|successor|prior|order|follow\w*|precedes?|last|finally)\b", clause, re.I):
                return None
            continue
        if len(relations) != 1:
            return None
        cue = relations[0]
        # A shared start, shared finish or lag is not a finish-to-start edge.
        if cue[0].lower() in ("when", "once", "after", "until", "upon", "as soon as", "following"):
            antecedent = clause[cue.end():].split(",")[0]
            if (re.search(r"\b(?:start\w*|begin\w*|launch\w*|running)\b", antecedent, re.I)
                    or re.search(r"\b(?:ends?|finishes?|completes?)\s*$", clause[:cue.start()], re.I)):
                return None
            if cue[0].lower() != "after" and not re.search(
                    r"\b(?:finish\w*|end\w*|complet\w*|done|over|wraps? up)\b", antecedent, re.I):
                return None
        if re.search(r"\b(?:together|simultaneously|at the same time|in parallel)\b", clause, re.I):
            return None
        if cue[0].lower() == "before" and (
                re.search(r"\b(?:begin\w*|start\w*)\s*$", clause[:cue.start()], re.I)
                or re.search(r"\b(?:ends?|finishes?|completes?)\b", clause[cue.end():], re.I)):
            return None
        left = set(_LABEL.findall(clause[:cue.start()]))
        right = set(_LABEL.findall(clause[cue.end():]))
        if not left and cue[0].lower() in ("once", "after", "when", "upon", "as soon as"):
            start, comma, end = clause[cue.end():].partition(",")
            if not comma:
                return None
            left, right = set(_LABEL.findall(end)), set(_LABEL.findall(start))
        if not left or not right or left & right:
            return None
        if cue["forward"]:
            left, right = right, left
        edges.update((child, parent) for child in left for parent in right)
    names = set(_LABEL.findall(text))
    if re.search(r"\b(?:all|both) (?:are ready|can start|begin|start) now\b", text, re.I):
        if len(names) == 2 or re.search(r"\ball (?:are ready|can start|begin|start) now\b", text, re.I):
            roots.update(names)
    if any(child in roots for child, _ in edges):
        return None
    return edges if edges or roots == names else None


def _verify(reply, durations, evidence):
    if not isinstance(reply, str) or len(reply) > 128:
        return None
    needs = {}
    for line in reply.splitlines():
        row = re.fullmatch(r"([A-Z]):([1-9][0-9]{0,2}):(-|[A-Z]{1,4})", line)
        if not row or row[1] in needs or durations.get(row[1]) != int(row[2]):
            return None
        parents = row[3].strip("-")
        if len(set(parents)) != len(parents):
            return None
        needs[row[1]] = set(parents)
    if needs.keys() != durations.keys() or evidence != {(c, p) for c in needs for p in needs[c]}:
        return None
    try:
        value = schedule(durations, needs).value
    except ValueError:
        return None
    # Independently advance to the next completion event with unlimited workers.
    remaining = durations.copy()
    elapsed = 0
    while remaining:
        running = [job for job in remaining if needs[job].isdisjoint(remaining)]
        if not running:
            return None
        step = min(remaining[job] for job in running)
        elapsed += step
        for job in running:
            remaining[job] -= step
            if not remaining[job]:
                del remaining[job]
    return value if str(elapsed) == value else None


def solve(text, slots, parse):
    """Attempt at most one proposal, only for explicit whole-project questions."""
    # Preserve offsets into the original text when removing a leading article.
    source = re.sub(r"^A (?=(?:team|crew|project|build|workshop|company|factory|manager) )", "  ", text)
    # Keep the question out of the relationship evidence. The request can
    # precede or follow the facts but must ask for the complete makespan.
    parts = re.split(r"[.;?!]", source)
    requests = [i for i, part in enumerate(parts) if re.search(
        r"(?:\b(?:how|what|find|give|at which minute)\b|^\s*(?:when can|earliest|minimum)\b)", part, re.I)
        and re.search(r"\b(?:minutes?|time|duration|earliest|finish\w*|complete\w*)\b", part, re.I)]
    if len(requests) != 1:
        return None
    query = parts.pop(requests[0])
    if (_EXCLUDED.search(text) or _LABEL.search(query)
            or not re.search(r"\b(?:earliest|minimum|fastest|shortest|unlimited|parallel\w*|independent|concurrent\w*|how soon|optimal)\b", text, re.I)
            or not re.search(r"\b(?:finish\w*|complet\w*|elapsed|project|entire|all|everything|makespan|done|whole|wrap|both|overall|build time)\b", query, re.I)
            or re.search(r"\b(?:first (?:job|task|stage)|last task|start time|earliest start|overlap|one|between|alone|just|active|"
                         r"before|after|save\w*|saving\w*|fewer|reduc\w*|faster|how many (?!minutes?\b)|"
                         r"how much (?!time\b)|cost|idle|earlier|sooner|remaining|slack|longest|shortest job)\b", query, re.I)):
        return None
    # A separate, unmeasured stage or resource cap would invalidate the graph.
    if re.search(r"\b(?:two|three|four|five|six) (?:workers|people|machines|crews) (?:only|available)|"
                 r"\b(?:share a|shared (?:worker|machine|person|crew|team)|prior to|one by one|"
                 r"one at a time|time saved|at different times|runs? last)\b", text, re.I):
        return None
    durations = _bindings(source, slots)
    if not durations:
        return None
    evidence = _evidence(".".join(parts))
    if evidence is None:
        return None
    return _verify(parse(text), durations, evidence)
