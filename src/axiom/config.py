"""Single source of truth for Axiom repository paths and defaults."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = ROOT / "skills"
LOCAL_DIR = ROOT / "local"
MODELS_DIR = LOCAL_DIR / "qwen-models"
THREADS_DB = LOCAL_DIR / "threads.db"
DEFAULT_SOCKET = LOCAL_DIR / "axiom.sock"
REGISTRY_PATH = ROOT / "models.json"
DEFAULT_IDLE_TIMEOUT = 120
