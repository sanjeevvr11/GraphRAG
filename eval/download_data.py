"""Download HotpotQA dev (distractor) and save the first N questions as our corpus.

Outputs (paths from config.yaml):
  data/raw/hotpot_dev_distractor_v1.json   full file, gitignored
  data/corpus/questions.json               question, answer, gold supporting facts
  data/corpus/paragraphs.json              unique context paragraphs, one per title

Run: python -m eval.download_data
"""
import json

import requests

from settings import load_config, path_from_root


def download(url: str, dest) -> None:
    if dest.exists():
        print(f"Already downloaded: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} ...")
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk_size=1 << 20):
                f.write(block)
    tmp.rename(dest)
    print(f"Saved {dest}")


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
    raw_file = path_from_root(cfg["raw_dir"]) / "hotpot_dev_distractor_v1.json"
    download(cfg["hotpotqa_url"], raw_file)

    with open(raw_file, encoding="utf-8") as f:
        examples = json.load(f)[: cfg["num_questions"]]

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
