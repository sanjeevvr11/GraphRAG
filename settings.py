"""Load config.yaml once and resolve paths relative to the repo root."""
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_from_root(relative: str) -> Path:
    """Turn a path from config.yaml into an absolute path inside the repo."""
    return ROOT / relative
