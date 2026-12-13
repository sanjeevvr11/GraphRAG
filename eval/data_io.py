"""Read and write the shared dataset format in data/processed/<dataset>/.

questions.jsonl: id, question, answer, answer_aliases, type, num_hops,
                 supporting_titles, supporting_doc_ids
corpus.jsonl:    doc_id, title, text

Every dataset (HotpotQA, MuSiQue, ...) is converted to this format once, so the
indexer, pipeline and evaluation never need to know where the data came from.
"""
import json
from pathlib import Path

from settings import dataset_dir


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_dataset(dataset: str, questions: list[dict], corpus: list[dict]) -> Path:
    out_dir = dataset_dir(dataset)
    write_jsonl(out_dir / "questions.jsonl", questions)
    write_jsonl(out_dir / "corpus.jsonl", corpus)
    return out_dir


def _require(path: Path, dataset: str) -> Path:
    if not path.exists():
        script = "download_data" if dataset == "hotpotqa" else f"download_{dataset}"
        raise SystemExit(f"{path} not found. Run: python -m eval.{script}")
    return path


def load_questions(dataset: str) -> list[dict]:
    return read_jsonl(_require(dataset_dir(dataset) / "questions.jsonl", dataset))


def load_corpus(dataset: str) -> list[dict]:
    return read_jsonl(_require(dataset_dir(dataset) / "corpus.jsonl", dataset))
