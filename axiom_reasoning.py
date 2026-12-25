"""Reasoning cues and bounded, optional arithmetic checks for local chat."""

import re
from typing import NamedTuple

from axiom_calculator import calculate
from axiom_plans import solve


_QUANTITY = re.compile(
    r"\b(?:how (?:many|much|long|far)|calculate|compute|total|average|mean|count|remaining|"
    r"minimum|maximum|smallest|largest|percent|ratio|integer|capacity|costs?|times|each|per)\b", re.I)
_SEQUENCE = re.compile(
    r"\b(?:order|ordered|priority|queue|stack|earliest|latest|first|last|retained|"
    r"before|after|sequence|concatenate|respectively|rollback|revert|instead|"
    r"decode|replace|substitutions?|append|remove|final state)\b", re.I)
_ARITHMETIC = re.compile(
    r"\s*(?:(?:what is|calculate|compute|evaluate)\s+)?([0-9(.-][0-9.+*/%() \t-]{1,255})"
    r"[?=]?\s*", re.I)
_FORMULA_PROMPT = (
    "Translate the quantitative question into ONE unevaluated arithmetic expression. "
    "Use the original numbers and parentheses. Operators: + - * / // % (remainder). "
    "Functions: ceil(x), floor(x), abs(x), min(x,y), max(x,y). Convert percentages to fractions. "
    "For a strict inequality check the next integer. If no single number answers it, output NONE. "
    "Return only the expression, no units, prose, equals sign or code fence."
)


def quantitative(text):
    query = text[:8192]
    numbers = re.findall(r"\d+|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|dozen|hundred)\b",
                         query, re.I)
    return bool((_QUANTITY.search(query) and len(numbers) >= 2)
                or re.search(r"\d\s*[+*]\s*[\d(]|\d\s+[-/]\s+[\d(]", query))


_TOPIC_RESET = re.compile(r"\b(?:new topic|unrelated|start over|forget that)\b", re.I)


def _edit_guidance(text, history):
    """Use prior user turns to select fixed hints, never to supply prompt text."""
    current = text[:2048]
    if _TOPIC_RESET.search(current):
        return ""
    turns = []
    for message in reversed(history[-6:]):
        if message["role"] != "user":
            continue
        previous = message["content"][:1024]
        if previous.startswith("Tool result"):
            break
        turns.append(previous)
        if _TOPIC_RESET.search(previous):
            break
    if not turns:
        return ""
    prior = " ".join(reversed(turns))
    hints = []
    if (re.search(r"^\s*decode\b", current, re.I)
            and re.search(r"\b(?:means|mapping|codes)\b", prior, re.I)
            and "`" not in current):
        hints.append("Apply the earlier substitutions literally outside protected spans. "
                     "Example: if oak means tree and koi means fish, decoding koi, oak gives fish, tree. "
                     "Format the translated values. When only the result is requested, output the "
                     "decoded answer once. Omit the original input and any intermediate steps.")
    retain = re.search(r"\b(?:append|add|(?:keep|retain|preserve) (?:the )?(?:original|both|old))\b",
                       current, re.I)
    if not retain and re.search(r"\b(?:corrected|revised|undo|retry|revert|final state)\b", current, re.I):
        hints.append("Use the corrected value from the most recent applicable message. "
                     "Overwrite the old value in its original slot. Never append revisions.")
    if re.search(r"\b(?:list|order|route|sequence|queue)\b", prior, re.I) and re.search(
            r"\b(?:move|append|drop|remove|insert|swap)\b", current, re.I):
        hints.append("Privately reconstruct the sequence after each change, including previous edits. "
                     "Keep untouched elements in relative order. Apply the requested formatting last.")
    if hints and re.search(r"\b(?:no|without) spaces\b[.!?]?\s*$", current, re.I):
        hints.append("Use compact output. No whitespace anywhere. For N items use N-1 separators.")
    if not hints and not retain and _SEQUENCE.search(current):
        return ("Apply the user's earlier rules to the latest data. Update existing items in place "
                "before formatting. Check the number and order of results, literal text and separators.")
    return " ".join(hints)


def reasoning_guidance(text, *, history=()):
    match = _ARITHMETIC.fullmatch(text)
    if match and re.search(r"[+*/%-]", match[1]):
        try:
            return "The exact value of the supplied expression is " + calculate(match[1]) + "."
        except ValueError:
            pass
    if quantitative(text):
        return ("Check units and constraints. Distinguish totals from rates and inclusive from "
                "exclusive bounds. Test the result against the original quantities.")
    return _edit_guidance(text, history) if history else ""


class CalculationCheck(NamedTuple):
    hint: str = ""
    prompt_tokens: int = 0
    generated_tokens: int = 0


_DURATION_PROMPT = (
    "Convert this schedule into ONE arithmetic expression for the total elapsed minutes. "
    "Ignore the starting clock time. Add consecutive stages. For simultaneous branches use "
    "max(a,b) to wait for both. Example: prep 8, parallel 7 and 4, then clean 2 gives 8+max(7,4)+2. "
    "Use each original minute duration once. Output only the expression or NONE."
)


def _clock_schedule(text):
    """Extract an anchor for parallel work, without giving the model a clock to add."""
    clocks = re.findall(r"\b\d{1,2}:\d\d\b", text)
    if (len(clocks) != 1 or not re.search(r"\b(?:earliest|finish|complete|end time)\b", text, re.I)
            or not re.search(r"\b(?:both|overlap|parallel|simultaneously|concurrently|independent)\b", text, re.I)
            or re.search(r"\b(?:am|pm|seconds?|deadline|latest|delay\w*|slack|how many|before noon|time zone|hours)\b", text, re.I)):
        return None
    stem = re.sub(r"\b(?:12|24)[- ]hour\b", "", text.replace(clocks[0], "the start"))
    values = re.findall(r"\b\d+\b", stem)
    if 2 <= len(values) <= 12 and all(0 < int(n) <= 1440 for n in values):
        return clocks[0], stem, sorted(map(int, values))


def _duration_hint(anchor, expression):
    from axiom_plans import _clock, _display

    clock, _, durations = anchor
    if (len(expression) > 256 or not re.fullmatch(r"(?:max|[0-9+(), \t])+", expression)
            or "max(" not in expression or sorted(map(int, re.findall(r"\d+", expression))) != durations):
        return ""
    try:
        elapsed = int(calculate(expression))
        end = _display(_clock(clock) + elapsed)
    except ValueError:
        return ""
    if not max(durations) <= elapsed <= sum(durations):
        return ""
    return (f"Possible critical path: {expression} = {elapsed} minutes from {clock}. "
            f"Check concurrency assumptions. If they match, the finish time is {end}.")


_GRAPH_PROMPT = (
    "Extract a finish-to-start dependency graph. Each job takes an integer number of minutes. "
    "Write one record per job as NAME:DURATION>PARENTS. Use original job names, comma-separated "
    "parents, no > for independent jobs. Separate records by semicolons. Example: "
    "Paint:12;Cut:7;Pack:4>Paint,Cut. Don't calculate. If impossible return NONE. Only records."
)


def _graph_question(text):
    return (bool(re.search(r"\b(?:dependency|depends?|parallel|prerequisites?|simultaneously|concurrently|"
                           r"after both|once both|waits? for)\b", text, re.I))
            and len(re.findall(r"\b\d+\b", text)) >= 2 and "minute" in text.lower()
            and bool(re.search(r"\b(?:earliest|how long|minimum|total|finish|makespan|completion)\b", text, re.I))
            and not re.search(r"\d:|\b(?:workers?|hours?|seconds?|delay|slack|latest|not|except|"
                              r"earliest start|when can \w+ start)\b", text, re.I))


def _graph_hint(text, expression):
    """Accept only named jobs and the exact duration multiset in the question."""
    from axiom_plans import schedule

    if len(expression) > 512:
        return ""
    source = text.casefold()
    names = set(re.findall(r"\b[a-z]\w*\b", source))
    durations, parents = {}, {}
    for record in re.split(r"[;\n]", expression.casefold()):
        match = re.fullmatch(r"\s*([a-z]\w{0,30})\s*:\s*(\d{1,6})(?:\s*>\s*([a-z]\w*(?:,\s*[a-z]\w*)*))?\s*", record)
        if not match or match[1] not in names or match[1] in durations:
            return ""
        name = match[1]
        durations[name] = int(match[2])
        parents[name] = re.split(r",\s*", match[3]) if match[3] else []
    if not any(parents.values()) or sorted(durations.values()) != sorted(map(int, re.findall(r"\b\d{1,6}\b", source))):
        return ""
    for name, n in re.findall(r"\b(\w+) (?:takes?|lasts?|needs?|requires?) (\d+) minutes?\b", source):
        if durations.get(name) != int(n):
            return ""
    # Do not invent a dependency simply because two tasks have durations.
    for job, deps in parents.items():
        if not deps:
            continue
        clauses = re.findall(
            rf"\b{re.escape(job)}\b[^.;?!]*?\b(?:after|depends? on|waits? for|needs?|requires?)\s+([^.;?!]+)",
            source)
        if not any(set(deps) == (set(re.findall(r"\b\w+\b", clause)) & durations.keys())
                   for clause in clauses):
            return ""
    try:
        result = schedule(durations, parents)
    except ValueError:
        return ""
    return (f"Possible schedule assuming unlimited parallelism. {result.check} "
            f"Minimum elapsed time: {result.value} minutes. Check dependencies against the question.")


def check_calculation(text, tokenizer, generate, cap, context, *, thinking=False):
    """Use only the visible question, with a share of the existing reply budget.

    A formula can misinterpret the question. Only its arithmetic is verified.
    No free-form model text is passed to the answer prompt.
    """
    from axiom.runtime.backend import encode_chat

    if cap < 128:
        return CalculationCheck()
    plan = solve(text)
    if plan:
        return CalculationCheck(
            f"Local calculation: {plan.check} Check that these assumptions match the request. "
            "If they do, use the computed result below. For answer-only requests copy the result "
            f"in the requested format, without explanation.\nComputed result: {plan.value}")
    if thinking or len(text) > 2048 or _ARITHMETIC.fullmatch(text):
        return CalculationCheck()
    anchor = _clock_schedule(text)
    graph = _graph_question(text)
    if not anchor and not graph and not quantitative(text):
        return CalculationCheck()
    limit = min(96, cap // 4)
    instruction = _DURATION_PROMPT if anchor else _GRAPH_PROMPT if graph else _FORMULA_PROMPT
    messages = [{"role": "system", "content": instruction},
                {"role": "user", "content": anchor[1] if anchor else text}]
    ids = encode_chat(tokenizer, messages)
    if len(ids) + limit > context:
        return CalculationCheck()
    stream = generate(ids, limit)
    pieces, finish = [], None
    try:
        for item in stream:
            pieces.append(item.text)
            finish = item.finish_reason
    finally:
        stream.close()
    if finish not in ("stop", "length"):
        raise ValueError("Incomplete calculation request.")
    used = item.generation_tokens
    expression = "".join(pieces).strip()
    if anchor:
        hint = _duration_hint(anchor, expression) if finish == "stop" else ""
        return CalculationCheck(hint, len(ids), used)
    if graph:
        hint = _graph_hint(text, expression) if finish == "stop" else ""
        return CalculationCheck(hint, len(ids), used)
    hint = ""
    if finish == "stop" and re.search(r"[-+*/%(]", expression):
        # One local repair for an omitted closing parenthesis. Never run generated code.
        candidates = [expression]
        if expression.count("(") == expression.count(")") + 1:
            candidates.append(expression + ")")
        for expression in candidates:
            try:
                value = calculate(expression)
            except ValueError:
                continue
            hint = (f"Possible calculation: {expression} = {value}. The arithmetic is exact. "
                    "Use it only if the formula matches the question.")
            break
    return CalculationCheck(hint, len(ids), used)


_THINK = re.compile(
    r"\b(?:debug(?:ging)?|root cause|architecture|design|trade-?offs?|prove|step by step|"
    r"optimi[sz](?:e|ing|ation)|refactor(?:ing)?|prerequisites?|depend(?:s|ent|ence|encies|ency)?|"
    r"earliest|minimum time|schedul(?:e|ing)|arrange|ordering)\b", re.I)
_RELATION = re.compile(r"\b(?:order|before|after)\b", re.I)


def choose_thinking(text, mode="off"):
    if mode in ("on", "off"):
        return mode == "on"
    if mode != "auto":
        raise ValueError(f"Unknown thinking mode '{mode}'. Choose off, on, or auto.")
    query = text or ""
    return bool(_THINK.search(query) or (_RELATION.search(query) and (
        re.search(r"\d|\b(?:first|last|second|third|time|date|letter|tasks?|sequence)\b", query, re.I)
        or len(re.findall(r"\b[A-Z]\b", query)) >= 2)))


class VisibleAnswer:
    """Qwen templates may open a thinking block inside the encoded prompt."""

    def __init__(self, tokenizer, ids, thinking):
        from axiom.runtime.backend import opens_thinking

        self.pending = ""
        self.hidden = thinking and opens_thinking(tokenizer, ids)
        self.detect = thinking and not self.hidden

    def feed(self, piece):
        if self.detect:
            self.pending += piece
            start = self.pending.lstrip()
            if "<think>".startswith(start) and len(start) < 7 and len(self.pending) < 64:
                return ""
            self.detect = False
            self.hidden = start.startswith("<think>")
            piece, self.pending = self.pending, ""
        if not self.hidden:
            return piece
        marker = "</think>"
        self.pending += piece
        if marker not in self.pending:
            self.pending = self.pending[-(len(marker) - 1):]
            return ""
        self.hidden = False
        return self.pending.split(marker, 1)[1]

    def finish(self):
        if self.hidden:
            raise ValueError("Thinking ended without an answer. Try --thinking off or increase --max-tokens.")
        return self.pending if self.detect else ""
