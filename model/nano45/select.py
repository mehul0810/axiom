"""Additional conservative control. Only explicit numeric output contracts."""
import re
from .runtime import numeric


def explicit(text):
    if not numeric(text) or re.search(r"\b(?:code|python|function|program|list|implement|explain|describe|json|class|array)\b",text,re.I):
        return False
    return bool(re.search(r"\b(?:reply|answer|respond|output|return|give|provide|print)\b[^.?!\n]{0,55}\b(?:integer|number only|numeric answer)\b",text,re.I))
