"""Closed set of opt-in plan formats. Direct answer runs have no plan format."""
from tuning import plans, roles

PROFILES = {module.PROFILE: module for module in (plans, roles)}
