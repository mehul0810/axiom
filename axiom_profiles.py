"""Validated context ceiling profiles for Apple Silicon."""

PROFILES = {
    "low": {"context": 4096, "prefill_step_size": 128},
    "normal": {"context": 8192, "prefill_step_size": 2048},
    "high": {"context": 16384, "prefill_step_size": 1024},
}


def preferred_profile(mode):
    return {"eco": "low", "balanced": "normal", "performance": "high"}[mode]


def session_ceiling(requested, power, model_max_context):
    """Maximum cache capacity for a session, before a turn's pressure adjustment."""
    profile = preferred_profile(power) if requested == "auto" or power == "eco" else requested
    return select_context_profile(profile, model_max_context=model_max_context)["context"]


def select_context_profile(requested="auto", resource_plan=None, model_max_context=16384):
    """Choose a validated context profile name, token ceiling, and prefill step."""
    if requested != "auto":
        if requested not in PROFILES:
            raise ValueError(f"Unknown context profile '{requested}'. Choose auto, low, normal, or high.")
        chosen = "low" if getattr(resource_plan, "profile", None) == "low" else requested
    elif resource_plan is not None and getattr(resource_plan, "reason", ""):
        chosen = "low"
    else:
        chosen = getattr(resource_plan, "profile", "normal")
    spec = PROFILES[chosen]
    ceiling = min(spec["context"], int(model_max_context))
    step = spec["prefill_step_size"]
    if resource_plan is not None:
        step = min(step, getattr(resource_plan, "prefill_step_size", step))
    return {"profile": chosen, "context": ceiling, "prefill_step_size": step}


def prefill_size(token_count, ceiling, *, preserve_chunks=False):
    """Limit scratch memory on long prompts. Never raise the planner's limit."""
    if type(ceiling) is not int or not 1 <= ceiling <= 2048:
        raise ValueError("Invalid prefill step size.")
    return min(512, ceiling) if token_count > 1024 and not preserve_chunks else ceiling
