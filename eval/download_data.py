"""Download HotpotQA dev (distractor) and save the first N questions as our corpus.

Source: the Hugging Face dataset hotpotqa/hotpot_qa (config "distractor", split
"validation"), which is the same dev set as the original hotpot_dev_distractor_v1.json.
The original CMU download host no longer resolves.

Outputs (paths from config.yaml):
  data/raw/hf_cache/                       Hugging Face download cache, gitignored
  data/corpus/questions.json               question, answer, gold supporting facts
  data/corpus/paragraphs.json              unique context paragraphs, one per title

Run: python -m eval.download_data
"""
import json

from datasets import load_dataset

from settings import load_config, path_from_root


def download(cfg: dict) -> list[dict]:
    """Fetch the first N dev questions from Hugging Face (cached under data/raw/)."""
    split = f"{cfg['hf_split']}[:{cfg['num_questions']}]"
    print(f"Loading {cfg['hf_dataset']} ({cfg['hf_config']}, {split}) ...")
    rows = load_dataset(
        cfg["hf_dataset"],
        cfg["hf_config"],
        split=split,
        cache_dir=str(path_from_root(cfg["raw_dir"]) / "hf_cache"),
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
    """
    paragraphs: dict[str, dict] = {}
    questions = []
    for ex in examples:
        titles = []
        for title, sentences in ex["context"]:
            if title not in paragraphs:
                paragraphs[title] = {
                    "paragraph_id": f"p{len(paragraphs):05d}",
                    "title": title,
                    "text": " ".join(s.strip() for s in sentences if s.strip()),
                }
            titles.append(title)
        questions.append({
            "id": ex["_id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "type": ex.get("type"),        # "bridge" or "comparison"
            "level": ex.get("level"),
            "supporting_titles": sorted({t for t, _ in ex["supporting_facts"]}),
            "supporting_facts": ex["supporting_facts"],
            "context_titles": titles,
        })
    return questions, list(paragraphs.values())


def main() -> None:
    cfg = load_config()["data"]
    examples = download(cfg)

    questions, paragraphs = build_corpus(examples)

    out_dir = path_from_root(cfg["corpus_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "questions.json", "w", encoding="utf-8") as f:
        json.dump(questions, f, indent=2, ensure_ascii=False)
    with open(out_dir / "paragraphs.json", "w", encoding="utf-8") as f:
        json.dump(paragraphs, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(questions)} questions and {len(paragraphs)} unique paragraphs to {out_dir}")


if __name__ == "__main__":
    main()
