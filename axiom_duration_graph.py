"""Checked finish-to-start scheduling for opt-in Reason questions."""
import re

from axiom_plans import schedule


def _ancestors(job, needs):
    seen = set()
    pending = [job]
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(needs.get(current, ()))
    return seen


def _declarations(text):
    """Reduce declarations to labels without crossing sentence or relation boundaries."""
    # Only remove a scenario prefix when it has no timing or dependency cues.
    def context(match):
        if re.search(r"\b(?:before|after|once|if|unless|until|delay|when|while|then|during|wait|single|one)\b",
                     match[1], re.I):
            return match[0]
        return match[2]

    text = re.sub(r"\b((?:At|In|On|For|With) [a-z -]{1,55}, )([A-Z]\b)", context, text)
    text = re.sub(r"\b(?:[Tt]he (?:last|final|first) |First comes )(?=[A-Z]\b)", "", text)
    text = re.sub(r"\b([A-Z]) (?:runs |lasts )?for (@\d)", r"\1 takes \2", text)
    text = re.sub(r"(@\d),? and then ([A-Z]) (?=(?:takes|needs|lasts) @)", r"\1 before \2 ", text)
    text = re.sub(r"(@\d), (?:and )?(?=[A-Z] (?:takes|needs|lasts) @)", r"\1 and ", text)
    text = re.sub(r"\b([A-Z]) (?:can |may )?(?:begin|start) only (?:when|once|after) ([A-Z]) "
                  r"(?:is done|ends|finishes) and (?:takes|lasts|needs) (@\d)", r"\1 takes \3 after \2", text)
    text = re.sub(r"\b([A-Z]) (?:has to|must) wait (?:only )?for ", r"\1 needs ", text)
    text = re.sub(r"\b(?:and )?(?:has to|must) wait (?:only )?for ", "needs ", text)
    text = re.sub(r"\b(needs|requires) only (?=[A-Z]\b)", r"\1 ", text)
    text = re.sub(r"\b(?:to be finished|complete) before (?:it starts|starting)\b", "complete", text)
    text = re.sub(r"\b([A-Z]) and ([A-Z]) (?:can |may )?both (?:begin|start) (?:as soon as|once|when) "
                  r"([A-Z]) (?:is over|ends|finishes)", r"\1 and \2 follow \3", text)
    text = re.sub(r"\b([A-Z]) and ([A-Z]) (?:can |may )?(?:start|begin) independently", r"\1 and \2", text)
    text = re.sub(r"\b([A-Z]) and ([A-Z]) (?:can |may )?(?:begin|start) (?:now|straight away|immediately)", r"\1 and \2 start together", text)
    text = re.sub(r"\b([A-Z]) and ([A-Z]) are ready (?:first|now)", r"\1 and \2 start together", text)
    text = re.sub(r"\b(?:and )?(?:can |may )?(?:start|begin) (?:once|when|as soon as) (?=[A-Z]\b)", "after ", text)
    text = re.sub(r"\b([A-Z]) and ([A-Z]) (?:have (?:both )?ended|are (?:both )?complete)", r"\1 and \2 finish", text)
    text = re.sub(r", while (?=[A-Z] (?:needs|depends|requires|waits|follows))", ". ", text)
    text = re.sub(r"\b([A-Z]) is ready to start", r"\1 starts now", text)
    text = re.sub(r"\b(?:There are|We have) (?:plenty of|enough|unlimited) (?:people|workers|crews) and (?=[A-Z]\b)", "", text)
    return text


def _normalize(text):
    """Reduce wording variants after numeric spans have been bound."""
    text = re.sub(r"\bA (?:project|schedule|job|build) (?:starts|begins) at (?:time|minute) zero\.", "", text)
    # Drop an introductory article, but preserve a task named A.
    text = re.sub(r"^A (?=[a-z]+(?: [a-z]+){0,5} (?:can|will|has|needs|must) )", "", text)
    text = re.sub(r"\b(?:[Tt]asks?|[Ss]teps?|[Jj]obs?|[Cc]ues?) (?=[A-Z]\b)", "", text)
    text = _declarations(text)
    text = re.sub(r"\b([A-Z]) (?:needs|requires) both to finish before it can (?:begin|start)", r"\1 needs both complete", text)
    text = re.sub(r"\b([A-Z]),? (?:lasting|running for) ", r"\1 takes ", text)
    text = re.sub(r"\b([A-Z]) (?:can|may|must) (?:start|begin) only after ", r"\1 after ", text)
    text = re.sub(r"\b([A-Z]) (?:can|may) overlap ([A-Z])\b", r"\1 independent of \2", text)
    text = re.sub(r"\b([A-Z]) (?:is a prerequisite for|must precede) ", r"\1 precedes ", text)
    text = re.sub(r"\b([A-Z]) (?:must finish|must end|must be done|ends|finishes) before ", r"\1 before ", text)
    text = re.sub(r"\b([A-Z]) (?:has a duration of|is scheduled for|will take|runs|takes exactly) (?=@)", r"\1 takes ", text)
    text = re.sub(r"\b([A-Z]) (?:can |may |must )?(?:begin|start|run)s? (?:when|once|as soon as) ", r"\1 after ", text)
    text = re.sub(r"\b([A-Z]) (?:must be completed|has to finish) before ", r"\1 before ", text)
    text = re.sub(r"\b([A-Z]) (?:is dependent on|depends upon|can only start after|must wait for) ", r"\1 after ", text)
    text = re.sub(r"\b([A-Z]) (?:and|&) ([A-Z]) (?:can |may )?(?:start|begin) (?:at once|at the same time|together)\b",
                  r"\1 and \2 start together", text)
    text = re.sub(r"\b([A-Z]) (?:can |may |must )?(?:begin|start)s? after ([A-Z]) and ([A-Z]) (?:are done|are complete|have finished)",
                  r"\1 after \2 and \3", text)
    text = re.sub(r"(@\d) (?:of work|to complete|to finish)\b", r"\1", text)
    text = re.sub(r"\b(?:after|waits for|requires) (?:the )?completion of ", "after ", text)
    text = re.sub(r"\b([A-Z]) finishing(?: first)?\b", r"\1 finish", text)
    text = re.sub(r"\b([A-Z]) (?:can |may )?(?:start|begin)s? (?:at (?:time |minute )?zero|immediately|right away)\b",
                  r"\1 starts now", text)
    text = re.sub(r"\b([A-Z]) (?:must |can |may )?(?:only )?(?:begin|start)s? after (?:both )?([A-Z]) (?:has finished|is finished|is done)",
                  r"\1 after \2", text)
    text = re.sub(r"\b([A-Z]) (?:runs for|takes|lasts) (@\d) (?:and |but )?(?:can |may |must )?only after ", r"\1 takes \2 after ", text)
    text = re.sub(r"\b([A-Z]) (?:can |may )?(?:start|begin) only (?:once|when) ", r"\1 after ", text)
    text = re.sub(r"\b([A-Z]) (?:and )?cannot (?:start|begin) until both are (?:finished|done|complete)", r"\1 needs both complete", text)
    text = re.sub(r"(@\d) (?:and )?cannot (?:start|begin) until both are (?:finished|done|complete)", r"\1 needs both complete", text)
    text = re.sub(r"\bfollowing completion of ([A-Z])(?: alone)?", r"after \1", text)
    text = re.sub(r"\b(?:and )?(?:can |may )?(?:start|begin) only when ([A-Z]) and ([A-Z]) are both done", r"after \1 and \2", text)
    text = re.sub(r"(@\d) once both ([A-Z]) and ([A-Z]) (?:are complete|finish)", r"\1 after \2 and \3", text)
    text = re.sub(r"(@\d), both available to run concurrently at time zero", r"\1 start together", text)
    # Attach a leading duration to its subject before resolving clauses.
    text = re.sub(r"\b(?:[Aa]n? |[Tt]he )?(@\d) ([A-Z])\b", r"\2 takes \1", text)
    text = re.sub(r"\b([A-Z]) is a[n]? (@\d) (?:operation|task|job) that ", r"\1 takes \2 and ", text)
    text = re.sub(r"\b([A-Z]) then (needs|takes|lasts) (@\d) after ", r"\1 \2 \3 after ", text)
    text = re.sub(r"\bbefore either ([A-Z]) or ([A-Z]) starts", r"before \1 and \2", text)
    text = re.sub(r"\bafter both ([A-Z]) and ([A-Z]) have finished", r"after \1 and \2", text)
    text = re.sub(r"\b(?:[Oo]nly )?([A-Z]) is ready at the (?:outset|start)\. Its (@\d) (?:unlock|enable)s? "
                  r"both ([A-Z]) and ([A-Z]), which (?:may|can) then run in parallel for ",
                  r"\1 takes \2. Once \1 ends, \3 and \4 take ", text)
    return text


def project_duration(text, facts):
    """Resolve named durations, then consume each dependency clause once."""
    # Replace durations with inert markers so numbers cannot be mistaken for names.
    for i, fact in reversed(list(enumerate(facts))):
        text = text[:fact.start()] + f"@{i}" + text[fact.end():]
    text = re.sub(r"\bwithout prerequisites\b", "with no prerequisites", text, flags=re.I)
    text = re.sub(r"\bunless a dependency (?:below )?prevents it\b", "subject to dependencies", text, flags=re.I)
    text = re.sub(r"\bno resource (?:limits|conflicts) or (?:other constraints|further dependencies)", "unlimited resources", text, flags=re.I)
    text = re.sub(r"\b(?:before the earliest|until the earliest)\b", "until the earliest", text, flags=re.I)
    text = re.sub(r"\bif both start immediately\b", "with both starting immediately", text, flags=re.I)
    text = re.sub(r"\bwithout (?:limits|resource constraints)\b", "with unlimited resources", text, flags=re.I)
    text = re.sub(r"\b[Ee]ach (?:job|task) has its own (?:machine|crew|worker)", "independent resources", text)
    text = _normalize(text)
    text = re.sub(r"\b([A-Z]) (?:cannot|can't) (?:start|begin) until ", r"\1 after ", text)
    if not re.search(r"\b(?:earliest|minimum|concurrent\w*|parallel|unlimited|independent\w*|how soon|"
                     r"simultaneously|together|as soon as|fastest|quickest|shortest (?:possible|total|time|elapsed)|least elapsed|at once|same time|no resource limits)\b", text, re.I):
        return None
    if re.search(r"\b(?:or|except|unless|single worker|one worker|cannot|not|only one|delay|slack|idle|latest|"
                 r"remaining|left|shortest(?! possible| total| time| elapsed)|longest|difference|twice|repeats?|skip|optional|instead|"
                 r"cancel\w*|each|exclude|excluding|minus|plus|later|staggered|gap|lags?|without|either|"
                 r"one at a time|sequential\w*|serial\w*|no overlap|one person|single machine|one machine)\b",
                 text, re.I):
        return None
    query = re.split(r"[.;!]", text.rstrip(".!?"))[-1].strip()
    if (not re.search(r"\b(?:finish\w*|complet\w*|done|elapsed|earliest|minimum|makespan|how long|total time|when can)\b",
                      query, re.I)
            or re.search(r"\b(?:overlap\w*|first (?:task|job|step)|total work|work hours|labor|"
                         r"shorter|longer|earlier|sooner|active|one (?:ends|finishes|completes)|"
                         r"sum|duration of|combined|alone|individual|only|earliest start|start time|"
                         r"between|before|after|until (?:the )?first)\b", query, re.I)
            or re.search(r"\b(?:pauses?|breaks?|rest|a wait|setup|cleanup|buffer|overhead|handoff|"
                         r"additional|extra|unavailable|then|subsequently|followed by)\b", text, re.I)):
        return None
    count = re.search(r"\b(two|three|four|five) (?:jobs|tasks|steps)\b", text, re.I)
    if count and len(facts) != {"two": 2, "three": 3, "four": 4, "five": 5}[count[1].lower()]:
        return None
    durations = {}

    def bind(name, index):
        if name in durations:
            raise ValueError
        durations[name] = int(facts[int(index)][1])

    def bind_list(match):
        names = re.findall(r"\b[A-Z]\b", match[1])
        slots = re.findall(r"@(\d)", match[3])
        for name, slot in zip(names, slots, strict=True):
            bind(name, slot)
        suffix = " start together" if re.search(r"zero|starts now|outset|free to start|start together|parallel|concurrently", match[2]) else ""
        return " and ".join(names) + suffix

    text = re.sub(r"\b([A-Z]) and ([A-Z]) (?:can |may )?run in parallel after ([A-Z]) ends, taking "
                  r"@(\d) and @(\d) respectively", r"Once \3 ends, \1 and \2 take @\4 and @\5 respectively", text)
    text = re.sub(
        r"\b([A-Z](?:, [A-Z]){0,3},? and [A-Z]) "
        r"((?:can |may )?(?:start together and |run (?:in parallel|concurrently) for |"
        r"starts now and |are ready at time zero, |are free to start together and |"
        r"can all begin at the outset and run independently for )?"
        r"(?:take |last |need |needing )?)(@\d(?:, @\d){0,3},? and @\d),? respectively",
        bind_list, text)
    for match in re.finditer(r"@(\d)", text):
        prefix = text[:match.start()]
        left = re.search(r"\b([A-Z])\b\s*(?:[(:=]|,? (?:which )?(?:takes|lasts|needs|runs for|requires|is))?\s*$", prefix)
        if not left:
            left = re.search(r"\b([A-Z]) (?:needs|requires|waits for) (?:both )?[A-Z](?: and [A-Z])?"
                             r"(?: finished| complete| done| to finish)? and (?:takes|lasts) $", prefix)
        if not left:
            left = re.search(r"\b([A-Z]) (?:needs both complete|follows [A-Z]) and (?:takes|lasts) $", prefix)
        if not left:
            return None
        bind(left[1], match[1])
    if len(durations) != len(facts) or not set(re.findall(r"\b[A-Z]\b", text)) <= durations.keys():
        return None
    text = re.sub(r"\s*(?:\(@\d\)|(?:takes|lasts|needs|runs for|requires|is|:) @\d|@\d)", "", text)
    text = re.sub(r"\b([A-Z]) and requires all (three|four) to be complete(?: before it starts)?",
                  r"\1 requires all \2", text)
    if re.search(r"\b(?:can [A-Z] (?:begin|start)|how long (?:is|does) [A-Z]|(?:start|begin) [A-Z])\b", query):
        return None
    if re.search(r"\b(?:if|assuming|provided|depends|unless|requires|waits|follows|precedes|once)\b", query, re.I):
        return None
    target = re.search(r"\b(?i:what|how|when)\b[^?!.]*\b([A-Z])\b", text)
    if target and re.search(r"\b(?:all tasks|whole project)\b", text[target.start():], re.I):
        text = text[:target.start()]
        target = None
    if target:
        if not re.search(r"\b(?:finish\w*|complete\w*|done)\b", query, re.I):
            return None
        text = text[:target.start()]
    return _resolve(text, query, durations, target[1] if target else None)


def _resolve(text, query, durations, target):
    # Separate independent edge assertions before extracting their subjects.
    text = re.sub(r" and (?=[A-Z] (?:after|follows|depends on|requires|waits for|must follow) )", ". ", text)
    text = text.replace("must follow ", "follows ")
    needs = {}
    previous = []
    independent = []
    roots = set()
    free_start = bool(re.search(r"\b(?:as soon as|no prerequisites|independent tasks|unlimited|"
                                r"as many tasks (?:in parallel|at once))\b", text, re.I))
    for clause in re.split(r"[.;?!]", text):
        labels = re.findall(r"\b[A-Z]\b", clause)
        if not labels:
            group = re.fullmatch(r"\s*(Both|All (?:two|three|four|five)) (?:can )?"
                                 r"(?:start|begin|are ready) (?:now|at the outset)", clause)
            if group:
                count = {"Both": 2, "All two": 2, "All three": 3, "All four": 4, "All five": 5}
                if len(previous) != count[group[1]]:
                    return None
                roots.update(previous)
            if re.search(r"\b(?:pause|wait|blocking|blocked|must|overhead|extra|cleanup|break|delay|another|additional)\b", clause, re.I):
                return None
            continue
        clause = clause.strip()
        start = re.fullmatch(r"([A-Z]) (?:and )?(?:starts now|has no prerequisites|is independent)", clause)
        if start:
            roots.add(start[1])
            previous = labels
            continue
        clause = clause.replace("independently of ", "independent of ")
        # Preserve explicit independence as a constraint on the final graph.
        unrelated = re.fullmatch(r"(.+?),? independent of ([A-Z])", clause)
        if unrelated:
            independent.append((labels[0], unrelated[2]))
            clause = unrelated[1]
            labels = labels[:-1]
        if re.fullmatch(r"[A-Z](?: and [A-Z]){1,4} start together", clause):
            roots.update(labels)
            previous = labels
            continue
        if re.fullmatch(r"(?:Two|Both) independent (?:jobs|tasks), [A-Z] and [A-Z], are ready at (?:time|minute) zero(?: and have separate (?:crews|workers))?", clause):
            roots.update(labels)
            previous = labels
            continue
        together = re.fullmatch(r"(?:[A-Za-z ,]* )?([A-Z]) and ([A-Z]) (?:start |begin )?(?:together|simultaneously)", clause)
        if together and len(labels) == 2 and not re.search(r"\b(?:after|before|once|when|until)\b", clause, re.I):
            roots.update(labels)
            previous = labels
            continue
        fork = re.fullmatch(r"(?:Once|After|When) ([A-Z])(?: (?:ends|finishes|is complete))?, "
                            r"(?:[a-z ]+ )?([A-Z])(?: and ([A-Z]))?(?: simultaneously| (?:start )?together| in parallel)?", clause)
        if fork:
            for job in labels[1:]:
                needs.setdefault(job, set()).add(fork[1])
            previous = labels[1:]
            continue
        shared = re.fullmatch(r"([A-Z]) and ([A-Z]) (?:both )?(?:follow|depend on|start after|begin after|require) ([A-Z])", clause)
        if shared:
            for job in labels[:2]:
                needs.setdefault(job, set()).add(shared[3])
            previous = labels[:2]
            continue
        # Each relation must account for the entire clause. Silently dropping
        # an unrecognized edge can shorten the critical path.
        clause = re.sub(r"(?: and|, which)$", "", clause)
        prior = re.fullmatch(r"(?:Only |only )?[Aa]fter it (?:ends|finishes)(?:,| can) "
                             r"[A-Z](?: and [A-Z])?(?: begin| start)?", clause)
        before = re.fullmatch(r"([A-Z](?: and [A-Z]){0,3}) (?:and )?(?:must (?:finish|end) )?(?:before|precedes) ([A-Z])"
                              r"(?: starts| begins)?", clause)
        join = re.fullmatch(r"([A-Z]) (?:and )?(?:needs|requires|waits for) both(?: complete| done| to finish)?", clause)
        edge = re.fullmatch(
            r"([A-Z]) (?:and )?(?:(?:can |must |may )?(?:starts?|begins?|runs?) )?"
            r"(?:depends on|requires|needs|waits for|follows|after) (both )?([A-Z](?: and [A-Z]){0,3})"
            r"(?: (?:to )?(?:end|finish|complete|done|finished|is complete|is done|ends|finishes)(?: first)?)?", clause)
        split = re.fullmatch(r"([A-Z]) before ([A-Z]) and ([A-Z])", clause)
        all_prior = re.fullmatch(r"([A-Z]) requires all (three|four)", clause)
        if split:
            for job in labels[1:]:
                needs.setdefault(job, set()).add(split[1])
        elif all_prior:
            if len(previous) != {"three": 3, "four": 4}[all_prior[2]]:
                return None
            needs.setdefault(all_prior[1], set()).update(previous)
        elif prior:
            if len(previous) != 1:
                return None
            for job in labels:
                needs.setdefault(job, set()).add(previous[0])
        elif before:
            needs.setdefault(before[2], set()).update(labels[:-1])
        elif join and len(previous) == 2:
            needs.setdefault(join[1], set()).update(previous)
        elif edge and (not edge[2] or len(labels) == 3):
            needs.setdefault(edge[1], set()).update(labels[1:])
        elif not re.fullmatch(
                r"(?:[A-Z][a-z]+[a-z ,]* )?[A-Z](?: and [A-Z]){0,4}"
                r"(?: and (?:can|may) run (?:alongside them|in parallel with that chain))?", clause):
            return None
        previous = labels if not (before or edge or join or split or all_prior) else []
    if not needs and roots != set(durations) and not free_start:
        return None
    if any(needs.get(job) for job in roots):
        return None
    origin = re.search(r"\bfrom (?:the )?(?:start of|starting) ([A-Z])\b", query)
    if origin and needs.get(origin[1]):
        return None
    for left, right in independent:
        for job, other in ((left, right), (right, left)):
            if other in _ancestors(job, needs):
                return None
    if target:
        # Only answer a named target if the target requires every other job.
        if _ancestors(target, needs) != set(durations):
            return None
    return schedule(durations, needs).value
