"""Download MuSiQue-Ans dev, keep a hop-stratified sample, and save it in the shared format.

Source: musique_ans_v1.0_dev.jsonl. The official release (github.com/StonyBrookNLP/musique)
is hosted on Google Drive; we fetch the identical file from a Hugging Face mirror (repo in
config.yaml). Each question carries `question_decomposition` (one entry per hop), which we
use as the hop count, and 20 paragraphs, some marked `is_supporting`.

Outputs (shared format, see eval/data_io.py):
  data/raw/musique/                         downloaded jsonl (gitignored)
  data/processed/musique/questions.jsonl    stratified sample, hops interleaved 2,3,4,2,3,4,...
  data/processed/musique/corpus.jsonl       unique paragraphs of the sampled questions

Run: python -m eval.download_musique
"""
import json
import random
from pathlib import Path

from eval.data_io import save_dataset
from settings import load_config, path_from_root


def download(cfg: dict, raw_dir: str) -> Path:
    from huggingface_hub import hf_hub_download  # installed with sentence-transformers

    print(f"Downloading {cfg['hf_file']} from {cfg['hf_repo']} ...")
    return Path(hf_hub_download(
        repo_id=cfg["hf_repo"],
        filename=cfg["hf_file"],
        repo_type="dataset",
        local_dir=str(path_from_root(raw_dir) / "musique"),
    ))


def num_hops(example: dict) -> int:
    """Hop count = number of sub-questions. The id prefix (e.g. '3hop1__...') must agree."""
    decomposition = example.get("question_decomposition")
    if not decomposition:
        raise ValueError(f"{example.get('id')}: no question_decomposition, cannot count hops")
    hops = len(decomposition)
    prefix = example["id"].split("__")[0]          # "2hop", "3hop1", "4hop3", ...
    if not prefix.startswith(f"{hops}hop"):
        raise ValueError(f"{example['id']}: id prefix disagrees with {hops} sub-questions")
    return hops


def stratified_sample(examples: list[dict], per_hop: dict[int, int], seed: int) -> list[dict]:
    """Pick per_hop[h] answerable questions for each hop count h, then interleave the hops.

    Interleaving (2,3,4,2,3,4,...) means any prefix (e.g. --n 50) stays balanced.
    """
    rng = random.Random(seed)
    groups: dict[int, list[dict]] = {}
    for ex in sorted(examples, key=lambda e: e["id"]):   # sort first: same input -> same sample
        if ex.get("answerable", True):
            groups.setdefault(num_hops(ex), []).append(ex)
    picked = {}
    for hops, n in sorted(per_hop.items()):
        available = groups.get(int(hops), [])
        if len(available) < n:
            raise ValueError(f"only {len(available)} answerable {hops}-hop questions, need {n}")
        picked[int(hops)] = rng.sample(available, n)
    out = []
    for i in range(max(len(v) for v in picked.values())):
        for hops in sorted(picked):
            if i < len(picked[hops]):
                out.append(picked[hops][i])
    return out


def build_corpus(examples: list[dict]) -> tuple[list[dict], list[dict]]:
    """Convert MuSiQue examples to the shared format.

    The same paragraph appears under several questions, so paragraphs are de-duplicated
    by (title, text) and get stable ids (m00000, ...). Titles alone are not unique in
    MuSiQue (different paragraphs can share a title), so gold paragraphs are tracked by
    doc_id as well as by title.
    """
    corpus: dict[tuple[str, str], dict] = {}
    questions = []
    for ex in examples:
        gold_ids = []
        for p in ex["paragraphs"]:
            key = (p["title"], p["paragraph_text"].strip())
            if key not in corpus:
                corpus[key] = {"doc_id": f"m{len(corpus):05d}", "title": key[0], "text": key[1]}
            if p.get("is_supporting"):
                gold_ids.append(corpus[key]["doc_id"])
        gold_titles = sorted({p["title"] for p in ex["paragraphs"] if p.get("is_supporting")})
        questions.append({
            "id": ex["id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "answer_aliases": ex.get("answer_aliases", []),
            "type": ex["id"].split("__")[0],    # composition pattern, e.g. "3hop1"
            "num_hops": num_hops(ex),
            "supporting_titles": gold_titles,
            "supporting_doc_ids": sorted(set(gold_ids)),
        })
    return questions, list(corpus.values())


def main() -> None:
    data_cfg = load_config()["data"]
    cfg = data_cfg["musique"]
    path = download(cfg, data_cfg["raw_dir"])
    with open(path, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(examples)} MuSiQue-Ans dev questions")

    per_hop = {int(h): n for h, n in cfg["per_hop"].items()}
    sample = stratified_sample(examples, per_hop, data_cfg["seed"])
    questions, corpus = build_corpus(sample)
    out_dir = save_dataset("musique", questions, corpus)

    counts = {h: sum(q["num_hops"] == h for q in questions) for h in sorted(per_hop)}
    print(f"Saved {len(questions)} questions {counts} and {len(corpus)} unique paragraphs to {out_dir}")


if __name__ == "__main__":
    main()
