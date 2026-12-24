"""Validated context ceiling profiles for Apple Silicon."""

PROFILES = {
    "low": {"context": 4096, "prefill_step_size": 128},
    "normal": {"context": 8192, "prefill_step_size": 2048},
    "high": {"context": 16384, "prefill_step_size": 1024},
}


def select_context_profile(requested="auto", resource_plan=None, model_max_context=16384):
    """Choose a validated context profile name, token ceiling, and prefill step."""
    if requested != "auto":
        if requested not in PROFILES:
            raise ValueError(f"Unknown context profile '{requested}'. Choose auto, low, normal, or high.")
        chosen = requested
    elif resource_plan is not None and getattr(resource_plan, "reason", ""):
        chosen = "low"
    else:
        chosen = "normal"
    spec = PROFILES[chosen]
    ceiling = min(spec["context"], int(model_max_context))
    step = spec["prefill_step_size"]
    if resource_plan is not None and getattr(resource_plan, "reason", ""):
        step = min(step, getattr(resource_plan, "prefill_step_size", step))
    return {"profile": chosen, "context": ceiling, "prefill_step_size": step}
