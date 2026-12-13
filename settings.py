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


DATASETS = ("hotpotqa", "musique")


def dataset_dir(dataset: str) -> Path:
    """Folder holding questions.jsonl and corpus.jsonl for one dataset."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from {DATASETS}.")
    return path_from_root(load_config()["data"]["processed_dir"]) / dataset
