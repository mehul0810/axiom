"""Lightweight adaptive reasoning effort selector (thinking on/off)."""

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
