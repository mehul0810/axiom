"""Registry lookup and validation for local MLX models."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REGISTRY_PATH = ROOT / "models.json"
MODELS_DIR = ROOT / "local" / "qwen-models"


def load_registry(path=REGISTRY_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "default" not in data or "models" not in data or not isinstance(data["models"], dict):
        raise ValueError("Invalid models.json registry format.")
    if data["default"] not in data["models"]:
        raise ValueError(f"Default model '{data['default']}' is not in models.json.")
    return data


def list_models(path=REGISTRY_PATH):
    reg = load_registry(path)
    items = []
    for key, spec in reg["models"].items():
        local_dir = MODELS_DIR / key
        items.append({
            "key": key,
            "default": key == reg["default"],
            "installed": local_dir.is_dir() and any(local_dir.glob("*.safetensors")),
            **spec,
        })
    return items


def get_model(key=None, path=REGISTRY_PATH):
    reg = load_registry(path)
    chosen = key or reg["default"]
    if chosen not in reg["models"]:
        available = ", ".join(sorted(reg["models"]))
        raise ValueError(f"Unknown model '{chosen}'. Available: {available}")
    return chosen, reg["models"][chosen]


def resolve_model_path(key=None, path=REGISTRY_PATH):
    """Return a verified local model directory for the given registry key."""
    chosen, spec = get_model(key, path=path)
    local_dir = MODELS_DIR / chosen
    if spec.get("pinned_eval"):
        qwen_eval = str(ROOT / "model" / "qwen_eval")
        if qwen_eval not in sys.path:
            sys.path.insert(0, qwen_eval)
        from speed import verify_model
        folder, _ = verify_model(chosen)
        return chosen, folder, spec
    if not local_dir.is_dir() or local_dir.is_symlink():
        raise ValueError(f"Model '{chosen}' is not installed at {local_dir} ({spec['repo']}).")
    if not (local_dir / "config.json").is_file() or not any(local_dir.glob("*.safetensors")):
        raise ValueError(f"Model '{chosen}' at {local_dir} is incomplete (missing config.json or weights).")
    return chosen, local_dir, spec
