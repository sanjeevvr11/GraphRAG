"""Label wrong answers by where the pipeline failed: retrieval or generation.

Run: python -m eval.analyze_failures eval/results/baseline_hotpotqa_details.jsonl

For each wrong answer (EM = 0, abstentions included) we compare the gold paragraphs
with the passages the LLM actually saw:
  retrieval_miss     none of the gold paragraphs were retrieved
  partial_retrieval  some, but not all, gold paragraphs were retrieved
  generation_error   all gold paragraphs were retrieved and the answer is still wrong
A sample of N (config eval.failure_sample, seeded) is printed with examples; counts
are also shown for all wrong answers so the sample can be sanity-checked.
"""
import argparse
import random
from collections import Counter
from pathlib import Path

from eval.data_io import read_jsonl
from settings import load_config

LABELS = ("retrieval_miss", "partial_retrieval", "generation_error")


def label_failure(row: dict) -> str:
    seen = set(row["retrieved_doc_ids"])
    found = sum(g in seen for g in row["gold_doc_ids"])
    if found == 0:
        return "retrieval_miss"
    if found < len(row["gold_doc_ids"]):
        return "partial_retrieval"
    return "generation_error"


def sample_failures(rows: list[dict], n: int, seed: int) -> list[dict]:
    wrong = [r for r in rows if not r["correct"]]
    return random.Random(seed).sample(wrong, min(n, len(wrong)))


def format_counts(rows: list[dict]) -> str:
    counts = Counter(label_failure(r) for r in rows)
    total = len(rows) or 1
    return "\n".join(f"  {label:<18} {counts[label]:>4}  ({counts[label] / total:.0%})" for label in LABELS)


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Classify wrong answers")
    parser.add_argument("details", type=Path, help="eval/results/<name>_details.jsonl")
    parser.add_argument("--n", type=int, default=cfg["eval"]["failure_sample"])
    args = parser.parse_args()

    rows = read_jsonl(args.details)
    if rows and rows[0]["correct"] is None:
        raise SystemExit("This run used --retrieval-only (no answers), so there are no wrong answers to label.")
    wrong = [r for r in rows if not r["correct"]]
    sample = sample_failures(rows, args.n, cfg["data"]["seed"])
    print(f"{args.details.name}: {len(wrong)} wrong of {len(rows)} questions\n")

    for i, r in enumerate(sample, 1):
        print(f"{i:>2}. [{label_failure(r)}] ({r['type']}, {r['num_hops']} hops) {r['question']}")
        print(f"    gold: {r['gold']!r}   predicted: {r['predicted']!r}")
        print(f"    gold titles: {r['gold_titles']}")
        print(f"    retrieved:   {r['retrieved_titles']}\n")

    print(f"Sample of {len(sample)} wrong answers:\n{format_counts(sample)}")
    print(f"\nAll {len(wrong)} wrong answers:\n{format_counts(wrong)}")


if __name__ == "__main__":
    main()
