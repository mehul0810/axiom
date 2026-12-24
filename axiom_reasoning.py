"""Reasoning cues and bounded, optional arithmetic checks for local chat."""

import re
from typing import NamedTuple

from axiom_calculator import calculate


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


def reasoning_guidance(text, *, followup=False):
    match = _ARITHMETIC.fullmatch(text)
    if match and re.search(r"[+*/%-]", match[1]):
        try:
            return "The exact value of the supplied expression is " + calculate(match[1]) + "."
        except ValueError:
            pass
    if quantitative(text):
        return ("Check units and constraints. Distinguish totals from rates and inclusive from "
                "exclusive bounds. Test the result against the original quantities.")
    if followup and _SEQUENCE.search(text[:8192]):
        return ("Apply the user's earlier rules to the latest data. Update existing items in place "
                "before formatting. Check the number and order of results, literal text and separators.")
    return ""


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

    if cap < 128 or len(text) > 2048 or not quantitative(text) or _ARITHMETIC.fullmatch(text):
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
        try:
            value = calculate(expression)
        except ValueError:
            pass
        else:
            hint = (f"Possible calculation: {expression} = {value}. The arithmetic is exact. "
                    "Use it only if the formula matches the question.")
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
