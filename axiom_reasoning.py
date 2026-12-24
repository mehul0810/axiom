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


def check_calculation(text, tokenizer, generate, cap, context):
    """Use only the visible question, with a share of the existing reply budget.

    A formula can misinterpret the question. Only its arithmetic is verified.
    No free-form model text is passed to the answer prompt.
    """
    from axiom.runtime.backend import encode_chat

    if cap < 128:
        return CalculationCheck()
    plan = solve(text)
    if plan:
        return CalculationCheck(f"Local calculation: {plan.check} Result: {plan.value}. "
                                "Use only if the assumptions match. Respect the requested answer format.")
    if len(text) > 2048 or not quantitative(text) or _ARITHMETIC.fullmatch(text):
        return CalculationCheck()
    limit = min(96, cap // 4)
    messages = [{"role": "system", "content": _FORMULA_PROMPT}, {"role": "user", "content": text}]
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


THINK_TRIGGERS = (
    "debug",
    "root cause",
    "architecture",
    "design ",
    "trade-off",
    "tradeoff",
    "prove",
    "step by step",
    "optimize",
    "refactor",
    "order ",
    "arrange ",
    "before ",
    "after ",
    "prerequisite",
    "depend",
    "earliest",
    "minimum time",
    "schedule",
)


def choose_thinking(text, mode="off"):
    """Return True/False for enable_thinking based on mode ('off', 'on', 'auto')."""
    if mode == "on":
        return True
    if mode == "off":
        return False
    if mode != "auto":
        raise ValueError(f"Unknown thinking mode '{mode}'. Choose off, on, or auto.")
    lower = (text or "").casefold()
    return any(trigger in lower for trigger in THINK_TRIGGERS)
