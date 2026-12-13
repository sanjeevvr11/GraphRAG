"""Download HotpotQA dev (distractor) and save the first N questions as our corpus.

Source: the Hugging Face dataset hotpotqa/hotpot_qa (config "distractor", split
"validation"), which is the same dev set as the original hotpot_dev_distractor_v1.json.
The original CMU download host no longer resolves.

Outputs (shared format, see eval/data_io.py):
  data/raw/hf_cache/                       Hugging Face download cache, gitignored
  data/processed/hotpotqa/questions.jsonl  question, answer, type, gold supporting titles
  data/processed/hotpotqa/corpus.jsonl     unique context paragraphs, one per title

Run: python -m eval.download_data
"""
from eval.data_io import save_dataset
from settings import load_config, path_from_root


def download(cfg: dict, raw_dir: str) -> list[dict]:
    """Fetch the first N dev questions from Hugging Face (cached under data/raw/)."""
    from datasets import load_dataset  # heavy import, only needed when downloading

    split = f"{cfg['hf_split']}[:{cfg['num_questions']}]"
    print(f"Loading {cfg['hf_dataset']} ({cfg['hf_config']}, {split}) ...")
    rows = load_dataset(
        cfg["hf_dataset"],
        cfg["hf_config"],
        split=split,
        cache_dir=str(path_from_root(raw_dir) / "hf_cache"),
    )
    return [to_original_format(row) for row in rows]


def to_original_format(row: dict) -> dict:
    """Hugging Face stores context and supporting_facts as columns of parallel lists.

    Convert back to the original HotpotQA JSON shape, so build_corpus works on either:
      context:          [[title, [sentence, ...]], ...]
      supporting_facts: [[title, sent_id], ...]
    """
    ctx = row["context"]
    sf = row["supporting_facts"]
    return {
        "_id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "type": row.get("type"),
        "level": row.get("level"),
        "context": [[t, list(sents)] for t, sents in zip(ctx["title"], ctx["sentences"])],
        "supporting_facts": [[t, int(i)] for t, i in zip(sf["title"], sf["sent_id"])],
    }


def build_corpus(examples: list[dict]) -> tuple[list[dict], list[dict]]:
    """Each HotpotQA example has `context`: a list of [title, [sentence, ...]].

    The same Wikipedia title can appear under several questions, so we keep one
    paragraph per title and give it a stable id (p00000, p00001, ...).
    Every HotpotQA question needs exactly 2 supporting paragraphs, so num_hops = 2.
    """
    corpus: dict[str, dict] = {}
    questions = []
    for ex in examples:
        for title, sentences in ex["context"]:
            if title not in corpus:
                corpus[title] = {
                    "doc_id": f"p{len(corpus):05d}",
                    "title": title,
                    "text": " ".join(s.strip() for s in sentences if s.strip()),
                }
        gold_titles = sorted({t for t, _ in ex["supporting_facts"]})
        questions.append({
            "id": ex["_id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "answer_aliases": [],          # HotpotQA has one gold answer
            "type": ex.get("type"),        # "bridge" or "comparison"
            "num_hops": 2,
            "supporting_titles": gold_titles,
            "supporting_doc_ids": [corpus[t]["doc_id"] for t in gold_titles],
        })
    return questions, list(corpus.values())


def main() -> None:
    cfg = load_config()["data"]
    examples = download(cfg["hotpotqa"], cfg["raw_dir"])
    questions, corpus = build_corpus(examples)
    out_dir = save_dataset("hotpotqa", questions, corpus)
    print(f"Saved {len(questions)} questions and {len(corpus)} unique paragraphs to {out_dir}")


if __name__ == "__main__":
    main()
